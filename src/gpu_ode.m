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
// AUTO crossovers, one per integrator, from paired interleaved CPU/GPU runs (the
// branch report has the tables). rk45 is latency-bound on the GPU, its crossover in
// batch barely moves with dim or horizon, so it cuts on batch. The stiff and
// adjoint arms cost the GPU a factor of dim more per trajectory than the CPU does,
// so their crossovers are work cuts on batch*dim; sde's crossover moves with the
// step count in the other direction and cuts on paths.
//
// Every one of these CPU arms is a bm_sme_pool_run with 2-10 threads, so each cut is
// also held down to what still wins with the machine saturated: with 12 foreign
// spinners on the 10 P-cores those arms lose 2-9x while the GPU arm stays flat, and a
// route only survives that when its normal-load margin exceeds the collapse. Pulling
// the cuts in until every moved row keeps a saturated margin is what set these
// numbers: rk45 batch 512 is a 1.07x saturated tie, so the cut is 256; stiff work 2000
// is 1.4x behind the GPU when saturated, so it is 1024; sde 1024 paths is 1.9x behind,
// so it is 512.
#define ODE_AUTO_GPU_MIN_BATCH_RK45 256u
#define ODE_AUTO_GPU_MIN_BATCH_SDE 512u
#define ODE_AUTO_GPU_MIN_WORK_STIFF 1024u
#define ODE_AUTO_GPU_MIN_WORK_ADJOINT 4096u
// Dim floor on the adjoint work cut. That integrator's GPU arm is not monotone in dim:
// batch 128 with 64 steps costs 3.9 ms on the GPU at dim 16 and at dim 24 but 98 ms at
// dim 20, 134 ms at dim 26 and 155 ms at dim 30, so the CPU arm is 3.5x behind where the
// GPU is fast and 5-17x ahead where it is slow. ODE_AUTO_ADJOINT_CPU_MIN_DIM is the
// smallest dim above which every dim measured holds its margin under saturation.
//
// Stiff gets no dim condition: with the work cut at 1024 a dim >= 32 row needs
// batch < 32, and the batch floor below keeps every batch < 128 on the CPU arm, so such
// a condition could never fire. The one row a dim >= 32 exclusion would have changed,
// batch 32 / dim 32 (a 1.0x tie on the GPU at normal load and 1.7x when saturated),
// would come with batch 64 / dim 32, which is 1.16x on the CPU at normal load - moving
// that to the GPU would cost 16% against base, so the tie stays where it is.
#define ODE_AUTO_ADJOINT_CPU_MIN_DIM 26u
// The batch the old single cut used. It is kept as a floor under the work cuts so no
// shape that used to run on the CPU arm moves to the GPU arm.
#define ODE_AUTO_GPU_MIN_BATCH_FLOOR 128u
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
    uint32_t n_loss_tgs;
    uint32_t d_pad;
    uint32_t h_pad;
    uint32_t w2_off;
} gpu_ode_adj_p;

typedef struct gpu_ode_adj_stage_p {
    uint32_t b_start;
    uint32_t chunk_b;
    uint32_t total_batch;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t stage_flags;
    uint32_t sk;
    uint32_t n_params;
    uint32_t slot_id;   // 0 or 1 in 2-stage dW batch ring
    uint32_t dw_k_rows; // chunk_b or 2 * chunk_b
    uint32_t stride_z;  // floats per [chunk_b, D] slab (64-aligned)
    uint32_t stride_h;  // floats per [chunk_b, H] slab (64-aligned)
    float t_s;
    float c_s;
    float w_rk;
    float mult;
    float w_scale; // 1.0f or 2.0f scale applied when writing zs/as
    float w0;
    float w1;
    float t_s0;
    float t_s1;
    float pad0;
} gpu_ode_adj_stage_p;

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
        "    float t0; float t1; float dt; uint n_loss_tgs;\n"
        "    uint d_pad; uint h_pad; uint w2_off;\n"
        "};\n"
        "struct AdjStageP {\n"
        "    uint b_start; uint chunk_b; uint total_batch; uint dim;\n"
        "    uint hidden_dim; uint stage_flags; uint sk; uint n_params;\n"
        "    uint slot_id; uint dw_k_rows; uint stride_z; uint stride_h;\n"
        "    float t_s; float c_s; float w_rk; float mult;\n"
        "    float w_scale; float w0; float w1; float t_s0; float t_s1; float pad0;\n"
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
        "// 100% register-resident Robertson ROS4 specialization (0 stack arrays, 0 spills).\n"
        "kernel void ode_stiff_robertson_ros4_f32(\n"
        "    device const float *y0_buf [[buffer(0)]], device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]], device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]], device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]], device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant StiffP &P [[buffer(8)]], uint gid [[thread_position_in_grid]]) {\n"
        "    uint n_acc = 0u, n_rej = 0u, stat = ODE_STAT_NF;\n"
        "    bool active = (gid < P.b_count);\n"
        "    if (active) {\n"
        "        uint b = P.b_start + gid;\n"
        "        uint sp_i = P.shared_p ? 0u : (b * 4u);\n"
        "        float4 p = float4(sp_buf[sp_i], sp_buf[sp_i+1u], sp_buf[sp_i+2u], sp_buf[sp_i+3u]);\n"
        "        uint init_bad = check_stiff_sys_p(0u, p);\n"
        "        ulong yo = ulong(b) * 3ul;\n"
        "        float y0 = y0_buf[yo], y1 = y0_buf[yo + 1ul], y2 = y0_buf[yo + 2ul];\n"
        "        if (init_bad == 0u && (!isfinite(y0) || !isfinite(y1) || !isfinite(y2))) init_bad = 1u;\n"
        "        if (init_bad == 0u && (fabs(y0) > ODE_MAX_STATE_VAL || fabs(y1) > ODE_MAX_STATE_VAL || fabs(y2) > ODE_MAX_STATE_VAL)) init_bad = 2u;\n"
        "        if (init_bad != 0u) {\n"
        "            record_err(err_buf, init_bad);\n"
        "            stat = (init_bad == 1u) ? ODE_STAT_NF : ODE_STAT_SING;\n"
        "            if (P.has_steps) steps_buf[b] = 0u;\n"
        "            if (P.has_rej) rej_buf[b] = 0u;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        } else {\n"
        "            float k1 = p.x, k2 = p.y, k3 = p.z;\n"
        "            float dir = (P.t1 >= P.t0) ? 1.0f : -1.0f;\n"
        "            float t = P.t0;\n"
        "            float h = choose_h0(P.t0, P.t1, P.h_init, P.h_min, P.h_max);\n"
        "            bool prev_rej = false;\n"
        "            stat = ODE_STAT_OK;\n"
        "            while (dir * (P.t1 - t) > 0.0f) {\n"
        "                if (n_acc + n_rej >= P.max_steps) { stat = ODE_STAT_MAX; break; }\n"
        "                float rem = dir * (P.t1 - t);\n"
        "                bool last = (h >= rem);\n"
        "                float hs = last ? rem : h;\n"
        "                float dh = dir * hs;\n"
        "                float gh = ROS4_GAM * dh;\n"
        "                float gh_k1 = gh * k1;\n"
        "                float gh_k3_y2 = gh * k3 * y2;\n"
        "                float gh_k3_y1 = gh * k3 * y1;\n"
        "                float gh_2k2_y1 = gh * 2.0f * k2 * y1;\n"
        "                float w00 = 1.0f + gh_k1, w01 = -gh_k3_y2, w02 = -gh_k3_y1;\n"
        "                float w10 = -gh_k1, w11 = 1.0f + gh_k3_y2 + gh_2k2_y1, w12 = gh_k3_y1;\n"
        "                float w21 = -gh_2k2_y1;\n"
        "                float c00 = w11 - w12 * w21;\n"
        "                float c01 = w02 * w21 - w01;\n"
        "                float c02 = w01 * w12 - w02 * w11;\n"
        "                float c10 = -w10, c11 = w00, c12 = w02 * w10 - w00 * w12;\n"
        "                float c20 = w10 * w21, c21 = -w00 * w21, c22 = w00 * w11 - w01 * w10;\n"
        "                float det = fma(w00, c00, w10 * c01);\n"
        "                if (!isfinite(det) || !isfinite(c02) || !isfinite(c22)) {\n"
        "                    stat = ODE_STAT_NF; record_err(err_buf, 1u); break;\n"
        "                }\n"
        "                if (fabs(det) <= ODE_MIN_PIVOT) {\n"
        "                    n_rej++; float hn = hs * 0.5f;\n"
        "                    if (hn < P.h_min) { stat = ODE_STAT_SING; record_err(err_buf, 2u); break; }\n"
        "                    h = hn; prev_rej = true; continue;\n"
        "                }\n"
        "                float idet = 1.0f / det;\n"
        "                float r1 = k1 * y0, r2 = k2 * y1 * y1, r3 = k3 * y1 * y2;\n"
        "                float b0 = gh * (-r1 + r3), b1 = gh * (r1 - r3 - r2), b2 = gh * r2;\n"
        "                float u00 = idet * fma(c00, b0, fma(c01, b1, c02 * b2));\n"
        "                float u01 = idet * fma(c10, b0, fma(c11, b1, c12 * b2));\n"
        "                float u02 = idet * fma(c20, b0, fma(c21, b1, c22 * b2));\n"
        "                float s0 = fma(ROS4_A21, u00, y0), s1 = fma(ROS4_A21, u01, y1), s2 = fma(ROS4_A21, u02, y2);\n"
        "                r1 = k1 * s0; r2 = k2 * s1 * s1; r3 = k3 * s1 * s2;\n"
        "                b0 = fma(ROS4_GC21, u00, gh * (-r1 + r3));\n"
        "                b1 = fma(ROS4_GC21, u01, gh * (r1 - r3 - r2));\n"
        "                b2 = fma(ROS4_GC21, u02, gh * r2);\n"
        "                float u10 = idet * fma(c00, b0, fma(c01, b1, c02 * b2));\n"
        "                float u11 = idet * fma(c10, b0, fma(c11, b1, c12 * b2));\n"
        "                float u12 = idet * fma(c20, b0, fma(c21, b1, c22 * b2));\n"
        "                s0 = fma(ROS4_A32, u10, fma(ROS4_A31, u00, y0));\n"
        "                s1 = fma(ROS4_A32, u11, fma(ROS4_A31, u01, y1));\n"
        "                s2 = fma(ROS4_A32, u12, fma(ROS4_A31, u02, y2));\n"
        "                r1 = k1 * s0; r2 = k2 * s1 * s1; r3 = k3 * s1 * s2;\n"
        "                float gf0 = gh * (-r1 + r3), gf1 = gh * (r1 - r3 - r2), gf2 = gh * r2;\n"
        "                b0 = fma(ROS4_GC32, u10, fma(ROS4_GC31, u00, gf0));\n"
        "                b1 = fma(ROS4_GC32, u11, fma(ROS4_GC31, u01, gf1));\n"
        "                b2 = fma(ROS4_GC32, u12, fma(ROS4_GC31, u02, gf2));\n"
        "                float u20 = idet * fma(c00, b0, fma(c01, b1, c02 * b2));\n"
        "                float u21 = idet * fma(c10, b0, fma(c11, b1, c12 * b2));\n"
        "                float u22 = idet * fma(c20, b0, fma(c21, b1, c22 * b2));\n"
        "                b0 = fma(ROS4_GC43, u20, fma(ROS4_GC42, u10, fma(ROS4_GC41, u00, gf0)));\n"
        "                b1 = fma(ROS4_GC43, u21, fma(ROS4_GC42, u11, fma(ROS4_GC41, u01, gf1)));\n"
        "                b2 = fma(ROS4_GC43, u22, fma(ROS4_GC42, u12, fma(ROS4_GC41, u02, gf2)));\n"
        "                float u30 = idet * fma(c00, b0, fma(c01, b1, c02 * b2));\n"
        "                float u31 = idet * fma(c10, b0, fma(c11, b1, c12 * b2));\n"
        "                float u32 = idet * fma(c20, b0, fma(c21, b1, c22 * b2));\n"
        "                float yn0 = y0 + fma(ROS4_M[3], u30, fma(ROS4_M[2], u20, fma(ROS4_M[1], u10, ROS4_M[0] * u00)));\n"
        "                float yn1 = y1 + fma(ROS4_M[3], u31, fma(ROS4_M[2], u21, fma(ROS4_M[1], u11, ROS4_M[0] * u01)));\n"
        "                float yn2 = y2 + fma(ROS4_M[3], u32, fma(ROS4_M[2], u22, fma(ROS4_M[1], u12, ROS4_M[0] * u02)));\n"
        "                float e0 = fma(ROS4_E[3], u30, fma(ROS4_E[2], u20, fma(ROS4_E[1], u10, ROS4_E[0] * u00)));\n"
        "                float e1 = fma(ROS4_E[3], u31, fma(ROS4_E[2], u21, fma(ROS4_E[1], u11, ROS4_E[0] * u01)));\n"
        "                float e2 = fma(ROS4_E[3], u32, fma(ROS4_E[2], u22, fma(ROS4_E[1], u12, ROS4_E[0] * u02)));\n"
        "                if (!isfinite(yn0) || !isfinite(yn1) || !isfinite(yn2) || !isfinite(e0) || !isfinite(e1) || !isfinite(e2)) {\n"
        "                    stat = ODE_STAT_NF; record_err(err_buf, 1u); break;\n"
        "                }\n"
        "                if (fabs(yn0) > ODE_MAX_STATE_VAL || fabs(yn1) > ODE_MAX_STATE_VAL || fabs(yn2) > ODE_MAX_STATE_VAL) {\n"
        "                    n_rej++; float hn = hs * 0.5f;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; record_err(err_buf, 2u); break; }\n"
        "                    h = max(hn, P.h_min); prev_rej = true; continue;\n"
        "                }\n"
        "                float sc0 = fma(P.rtol, max(fabs(y0), fabs(yn0)), P.atol);\n"
        "                float sc1 = fma(P.rtol, max(fabs(y1), fabs(yn1)), P.atol);\n"
        "                float sc2 = fma(P.rtol, max(fabs(y2), fabs(yn2)), P.atol);\n"
        "                float q0 = e0 / sc0, q1 = e1 / sc1, q2 = e2 / sc2;\n"
        "                float err = precise::sqrt((q0 * q0 + q1 * q1 + q2 * q2) * (1.0f / 3.0f));\n"
        "                if (!isfinite(err)) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                if (err <= 1.0f) {\n"
        "                    t = last ? P.t1 : (t + dh);\n"
        "                    y0 = yn0; y1 = yn1; y2 = yn2; n_acc++;\n"
        "                    if (last) break;\n"
        "                    float em = max(err, 1.0e-4f);\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(em, -0.25f), 0.2f, 5.0f);\n"
        "                    if (prev_rej && fac > 1.0f) fac = 1.0f;\n"
        "                    h = clamp(hs * fac, P.h_min, P.h_max);\n"
        "                    prev_rej = false;\n"
        "                } else {\n"
        "                    n_rej++;\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(err, -0.25f), 0.2f, 0.8f);\n"
        "                    float hn = hs * fac;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; record_err(err_buf, 2u); break; }\n"
        "                    h = max(hn, P.h_min); prev_rej = true;\n"
        "                }\n"
        "            }\n"
        "            y1_buf[yo] = y0; y1_buf[yo + 1ul] = y1; y1_buf[yo + 2ul] = y2;\n"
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
        "// Bank-conflict-free TG-SRAM simdgroup-parallel stiff CHAIN solver (0 stack spills).\n"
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
        "    uint sg_global, uint sgid, uint sgl,\n"
        "    threadgroup float *tg_M) {\n"
        "    const uint base = HALF16 ? (sgl & 16u) : 0u;\n"
        "    const uint r = HALF16 ? (sgl & 15u) : sgl;\n"
        "    // Column-major M[c * 32u + sgl]: stride-1 128B coalesced across all 32 threads,\n"
        "    // 0 cross-thread TG reads, 0 simdgroup_barriers, 4 KiB/TG (7-8 TGs/core!).\n"
        "    threadgroup float *M = tg_M + sgid * (MAXD * 32u);\n"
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
        "        if (P.use_fd == 0u) {\n"
        "            float ad = p.x, lam = p.y, bnl = p.z;\n"
        "            float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;\n"
        "            float rr = float(r + 1u) * inv_d;\n"
        "            float di = lam * rr * rr;\n"
        "            float diag_v = 1.0f + gh * (di + 2.0f * ad + 3.0f * bnl * yr * yr + gmf);\n"
        "            float off_v  = gh * gmf;\n"
        "            float adj_v  = gh * (gmf - ad);\n"
        "            for (uint c = 0u; c < D; c++) {\n"
        "                float v = off_v;\n"
        "                if (c == r) v = diag_v;\n"
        "                else if (c + 1u == r || c == r + 1u) v = adj_v;\n"
        "                M[c * 32u + sgl] = v;\n"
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
        "                M[c * 32u + sgl] = (c == r ? 1.0f : 0.0f) - gh * jrc;\n"
        "            }\n"
        "        }\n"
        "        bool row_used = false;\n"
        "        uint my_rank = MAXD;\n"
        "        uint piv_for_k = 0u;\n"
        "        float my_inv_u = 0.0f;\n"
        "        uint lu_err = 0u;\n"
        "        for (uint k = 0u; k < D; k++) {\n"
        "            float rk = (r < D) ? M[k * 32u + sgl] : 0.0f;\n"
        "            uint nf_k = sub_sg_ballot(traj_active && r < D && !isfinite(rk), base, HALF16);\n"
        "            float cand = (traj_active && r < D && !row_used && isfinite(rk)) ? fabs(rk) : -1.0f;\n"
        "            float mx = sub_sg_max(cand, HALF16);\n"
        "            uint m_piv = sub_sg_ballot(traj_active && r < D && !row_used && cand == mx && mx >= 0.0f, base, HALF16);\n"
        "            uint pv = (m_piv != 0u) ? ctz(m_piv) : 0u;\n"
        "            if (r == k) piv_for_k = pv;\n"
        "            float piv_v = simd_shuffle(rk, base + pv);\n"
        "            if (traj_active && lu_err == 0u) {\n"
        "                if (nf_k != 0u || !isfinite(piv_v)) lu_err = 1u;\n"
        "                else if (fabs(piv_v) <= ODE_MIN_PIVOT) lu_err = 2u;\n"
        "            }\n"
        "            float inv_p = (traj_active && lu_err == 0u) ? (1.0f / piv_v) : 0.0f;\n"
        "            if (traj_active && lu_err == 0u && !isfinite(inv_p)) lu_err = 1u;\n"
        "            if (r == pv) { row_used = true; my_rank = k; my_inv_u = inv_p; }\n"
        "            bool elim = (traj_active && lu_err == 0u && r < D && !row_used);\n"
        "            float lrk = elim ? (rk * inv_p) : 0.0f;\n"
        "            if (elim) M[k * 32u + sgl] = lrk;\n"
        "            uint c = k + 1u;\n"
        "            for (; c + 3u < D; c += 4u) {\n"
        "                float m0 = M[c * 32u + sgl];\n"
        "                float m1 = M[(c + 1u) * 32u + sgl];\n"
        "                float m2 = M[(c + 2u) * 32u + sgl];\n"
        "                float m3 = M[(c + 3u) * 32u + sgl];\n"
        "                float p0 = simd_shuffle(m0, base + pv);\n"
        "                float p1 = simd_shuffle(m1, base + pv);\n"
        "                float p2 = simd_shuffle(m2, base + pv);\n"
        "                float p3 = simd_shuffle(m3, base + pv);\n"
        "                if (elim) {\n"
        "                    M[c * 32u + sgl]        = fma(-lrk, p0, m0);\n"
        "                    M[(c + 1u) * 32u + sgl] = fma(-lrk, p1, m1);\n"
        "                    M[(c + 2u) * 32u + sgl] = fma(-lrk, p2, m2);\n"
        "                    M[(c + 3u) * 32u + sgl] = fma(-lrk, p3, m3);\n"
        "                }\n"
        "            }\n"
        "            for (; c < D; c++) {\n"
        "                float mc = M[c * 32u + sgl];\n"
        "                float pc = simd_shuffle(mc, base + pv);\n"
        "                if (elim) M[c * 32u + sgl] = fma(-lrk, pc, mc);\n"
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
        "            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;\n"
        "            float f_st = chain_rhs_row(r, D, yr, p, base, HALF16);\n"
        "            for (uint st = 0u; st < 4u; st++) {\n"
        "                if (st == 1u) f_st = chain_rhs_row(r, D, fma(ROS4_A21, u0, yr), p, base, HALF16);\n"
        "                else if (st == 2u) f_st = chain_rhs_row(r, D, fma(ROS4_A32, u1, fma(ROS4_A31, u0, yr)), p, base, HALF16);\n"
        "                float val = gh * f_st;\n"
        "                if (st == 1u) val = fma(ROS4_GC21, u0, val);\n"
        "                else if (st == 2u) val = fma(ROS4_GC32, u1, fma(ROS4_GC31, u0, val));\n"
        "                else if (st == 3u) val = fma(ROS4_GC43, u2, fma(ROS4_GC42, u1, fma(ROS4_GC41, u0, val)));\n"
        "                for (uint k = 0u; k < D; k++) {\n"
        "                    uint pv = simd_shuffle(piv_for_k, base + k);\n"
        "                    float yp = simd_shuffle(val, base + pv);\n"
        "                    float lk = M[k * 32u + sgl];\n"
        "                    if (step_ok && r < D && my_rank > k) val = fma(-lk, yp, val);\n"
        "                }\n"
        "                float xr = 0.0f;\n"
        "                for (int k = int(D) - 1; k >= 0; k--) {\n"
        "                    uint pv = simd_shuffle(piv_for_k, base + uint(k));\n"
        "                    float yp = simd_shuffle(val, base + pv);\n"
        "                    float up_inv = simd_shuffle(my_inv_u, base + pv);\n"
        "                    float uk = M[uint(k) * 32u + sgl];\n"
        "                    float xk = step_ok ? (yp * up_inv) : 0.0f;\n"
        "                    if (r == uint(k)) xr = xk;\n"
        "                    if (step_ok && r < D && my_rank < uint(k)) val = fma(-uk, xk, val);\n"
        "                }\n"
        "                if (st == 0u) u0 = xr; else if (st == 1u) u1 = xr;\n"
        "                else if (st == 2u) u2 = xr; else u3 = xr;\n"
        "            }\n"
        "            float dy = fma(ROS4_M[3], u3, fma(ROS4_M[2], u2, fma(ROS4_M[1], u1, ROS4_M[0] * u0)));\n"
        "            err_r    = fma(ROS4_E[3], u3, fma(ROS4_E[2], u2, fma(ROS4_E[1], u1, ROS4_E[0] * u0)));\n"
        "            ynew_r   = yr + dy;\n"
        "        } else {\n"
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
        "                        uint pv = simd_shuffle(piv_for_k, base + k);\n"
        "                        float yp = simd_shuffle(val, base + pv);\n"
        "                        float lk = M[k * 32u + sgl];\n"
        "                        if (nw_ok && !conv && r < D && my_rank > k) val = fma(-lk, yp, val);\n"
        "                    }\n"
        "                    float dz_r = 0.0f;\n"
        "                    for (int k = int(D) - 1; k >= 0; k--) {\n"
        "                        uint pv = simd_shuffle(piv_for_k, base + uint(k));\n"
        "                        float yp = simd_shuffle(val, base + pv);\n"
        "                        float up_inv = simd_shuffle(my_inv_u, base + pv);\n"
        "                        float uk = M[uint(k) * 32u + sgl];\n"
        "                        float xk = (nw_ok && !conv) ? (yp * up_inv) : 0.0f;\n"
        "                        if (r == uint(k)) dz_r = xk;\n"
        "                        if (nw_ok && !conv && r < D && my_rank < uint(k)) val = fma(-uk, xk, val);\n"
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
        "    threadgroup float tg_M[2 * 16 * 32];\n"
        "    stiff_chain_sg_impl<16u, true>(y0_buf, sp_buf, y1_buf, steps_buf, rej_buf, stat_buf,\n"
        "                                   err_buf, cnt_buf, P, tgid * nsg + sgid, sgid, sgl,\n"
        "                                   tg_M);\n"
        "}\n"
        "kernel void ode_stiff_sg32_f32(\n"
        "    device const float *y0_buf [[buffer(0)]], device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]], device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]], device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]], device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant StiffP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float tg_M[32 * 32];\n"
        "    stiff_chain_sg_impl<32u, false>(y0_buf, sp_buf, y1_buf, steps_buf, rej_buf, stat_buf,\n"
        "                                    err_buf, cnt_buf, P, tgid * nsg + sgid, sgid, sgl,\n"
        "                                    tg_M);\n"
        "}\n"
        "\n"
        "// ---- Zero-TG-SRAM Named-Register Dense Pivoted LU ROS4 Kernels (D=16 & D=32) ----\n"
        "#define S16_J(I) c##I = (r == I##u) ? diag_v : ((I##u + 1u == r || I##u == r + 1u) ? adj_v : off_v);\n"
        "#define S16_E(I) do { float _p = simd_shuffle(c##I, base + pv); if (elim) c##I = fma(-lrk, _p, c##I); } while (0)\n"
        "#define S16_P(K) do { \\\n"
        "    float _rk = c##K; \\\n"
        "    uint _nf = sub_sg_ballot(traj_active && !isfinite(_rk), base, true); \\\n"
        "    float _cd = (traj_active && !row_used && isfinite(_rk)) ? fabs(_rk) : -1.0f; \\\n"
        "    float _mx = sub_sg_max(_cd, true); \\\n"
        "    uint _mp = sub_sg_ballot(traj_active && !row_used && _cd == _mx && _mx >= 0.0f, base, true); \\\n"
        "    pv = (_mp != 0u) ? ctz(_mp) : 0u; \\\n"
        "    if (r == K##u) piv_for_k = pv; \\\n"
        "    float _pv = simd_shuffle(_rk, base + pv); \\\n"
        "    if (traj_active && lu_err == 0u) { \\\n"
        "        if (_nf != 0u || !isfinite(_pv)) lu_err = 1u; \\\n"
        "        else if (fabs(_pv) <= ODE_MIN_PIVOT) lu_err = 2u; \\\n"
        "    } \\\n"
        "    float _ip = (traj_active && lu_err == 0u) ? (1.0f / _pv) : 0.0f; \\\n"
        "    if (traj_active && lu_err == 0u && !isfinite(_ip)) lu_err = 1u; \\\n"
        "    if (r == pv) { row_used = true; my_rank = K##u; my_inv_u = _ip; } \\\n"
        "    elim = (traj_active && lu_err == 0u && !row_used); \\\n"
        "    lrk = elim ? (_rk * _ip) : 0.0f; \\\n"
        "    if (elim) c##K = lrk; \\\n"
        "} while (0)\n"
        "#define S16_R15 S16_E(15)\n"
        "#define S16_R14 S16_E(14); S16_R15\n"
        "#define S16_R13 S16_E(13); S16_R14\n"
        "#define S16_R12 S16_E(12); S16_R13\n"
        "#define S16_R11 S16_E(11); S16_R12\n"
        "#define S16_R10 S16_E(10); S16_R11\n"
        "#define S16_R9  S16_E(9);  S16_R10\n"
        "#define S16_R8  S16_E(8);  S16_R9\n"
        "#define S16_R7  S16_E(7);  S16_R8\n"
        "#define S16_R6  S16_E(6);  S16_R7\n"
        "#define S16_R5  S16_E(5);  S16_R6\n"
        "#define S16_R4  S16_E(4);  S16_R5\n"
        "#define S16_R3  S16_E(3);  S16_R4\n"
        "#define S16_R2  S16_E(2);  S16_R3\n"
        "#define S16_R1  S16_E(1);  S16_R2\n"
        "#define S16_FWD(K) do { \\\n"
        "    uint _pv = simd_shuffle(piv_for_k, base + K##u); \\\n"
        "    float _yp = simd_shuffle(val, base + _pv); \\\n"
        "    if (step_ok && my_rank > K##u) val = fma(-c##K, _yp, val); \\\n"
        "} while (0)\n"
        "#define S16_BWD(K) do { \\\n"
        "    uint _pv = simd_shuffle(piv_for_k, base + K##u); \\\n"
        "    float _yp = simd_shuffle(val, base + _pv); \\\n"
        "    float _ui = simd_shuffle(my_inv_u, base + _pv); \\\n"
        "    float _xk = step_ok ? (_yp * _ui) : 0.0f; \\\n"
        "    if (r == K##u) xr = _xk; \\\n"
        "    if (step_ok && my_rank < K##u) val = fma(-c##K, _xk, val); \\\n"
        "} while (0)\n"
        "kernel void ode_stiff_d16_ros4_f32(\n"
        "    device const float *y0_buf [[buffer(0)]], device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]], device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]], device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]], device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant StiffP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    const uint base = sgl & 16u;\n"
        "    const uint r = sgl & 15u;\n"
        "    const uint local_t = (tgid * nsg + sgid) * 2u + (sgl >> 4);\n"
        "    const bool valid_t = (local_t < P.b_count);\n"
        "    const uint b = P.b_start + (valid_t ? local_t : 0u);\n"
        "    const ulong yo = ulong(b) * 16ul;\n"
        "    const uint sp_i = P.shared_p ? 0u : (b * 4u);\n"
        "    float4 p = valid_t ? float4(sp_buf[sp_i], sp_buf[sp_i+1u], sp_buf[sp_i+2u], sp_buf[sp_i+3u]) : float4(0.0f);\n"
        "    uint init_bad = valid_t ? check_stiff_sys_p(3u, p) : 0u;\n"
        "    float yr = valid_t ? y0_buf[yo + r] : 0.0f;\n"
        "    uint nf_y0 = sub_sg_ballot(valid_t && !isfinite(yr), base, true);\n"
        "    uint ov_y0 = sub_sg_ballot(valid_t && fabs(yr) > ODE_MAX_STATE_VAL, base, true);\n"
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
        "    const float dir = (P.t1 >= P.t0) ? 1.0f : -1.0f;\n"
        "    float t = P.t0;\n"
        "    float h = choose_h0(P.t0, P.t1, P.h_init, P.h_min, P.h_max);\n"
        "    bool prev_rej = false;\n"
        "    const float rr = float(r + 1u) * (1.0f / 16.0f);\n"
        "    const float di = p.y * rr * rr;\n"
        "    const float gmf = 0.25f * p.x * (1.0f / 16.0f);\n"
        "    const float base_diag = di + 2.0f * p.x + gmf;\n"
        "    while (simd_any(traj_active)) {\n"
        "        if (traj_active && (dir * (P.t1 - t) <= 0.0f)) traj_active = false;\n"
        "        if (traj_active && (n_acc + n_rej >= P.max_steps)) { stat = ODE_STAT_MAX; traj_active = false; }\n"
        "        if (!simd_any(traj_active)) break;\n"
        "        float rem = traj_active ? (dir * (P.t1 - t)) : 0.0f;\n"
        "        bool last = traj_active && (h >= rem);\n"
        "        float hs = last ? rem : h;\n"
        "        float dh = traj_active ? (dir * hs) : 0.0f;\n"
        "        float gh = ROS4_GAM * dh;\n"
        "        float diag_v = 1.0f + gh * (base_diag + 3.0f * p.z * yr * yr);\n"
        "        float off_v  = gh * gmf;\n"
        "        float adj_v  = gh * (gmf - p.x);\n"
        "        float c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15;\n"
        "        S16_J(0) S16_J(1) S16_J(2) S16_J(3) S16_J(4) S16_J(5) S16_J(6) S16_J(7)\n"
        "        S16_J(8) S16_J(9) S16_J(10) S16_J(11) S16_J(12) S16_J(13) S16_J(14) S16_J(15)\n"
        "        bool row_used = false, elim = false;\n"
        "        uint my_rank = 16u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "        float my_inv_u = 0.0f, lrk = 0.0f;\n"
        "        S16_P(0);  S16_R1;  S16_P(1);  S16_R2;  S16_P(2);  S16_R3;  S16_P(3);  S16_R4;\n"
        "        S16_P(4);  S16_R5;  S16_P(5);  S16_R6;  S16_P(6);  S16_R7;  S16_P(7);  S16_R8;\n"
        "        S16_P(8);  S16_R9;  S16_P(9);  S16_R10; S16_P(10); S16_R11; S16_P(11); S16_R12;\n"
        "        S16_P(12); S16_R13; S16_P(13); S16_R14; S16_P(14); S16_R15; S16_P(15);\n"
        "        if (traj_active && lu_err == 1u) {\n"
        "            stat = ODE_STAT_NF; if (r == 0u) record_err(err_buf, 1u); traj_active = false;\n"
        "        } else if (traj_active && lu_err == 2u) {\n"
        "            n_rej++; float hn = hs * 0.5f;\n"
        "            if (hn < P.h_min) { stat = ODE_STAT_SING; if (r == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "            else { h = hn; prev_rej = true; }\n"
        "        }\n"
        "        bool step_ok = traj_active && (lu_err == 0u);\n"
        "        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;\n"
        "        float f_st = chain_rhs_row(r, 16u, yr, p, base, true);\n"
        "        for (uint st = 0u; st < 4u; st++) {\n"
        "            if (st == 1u) f_st = chain_rhs_row(r, 16u, fma(ROS4_A21, u0, yr), p, base, true);\n"
        "            else if (st == 2u) f_st = chain_rhs_row(r, 16u, fma(ROS4_A32, u1, fma(ROS4_A31, u0, yr)), p, base, true);\n"
        "            float val = gh * f_st;\n"
        "            if (st == 1u) val = fma(ROS4_GC21, u0, val);\n"
        "            else if (st == 2u) val = fma(ROS4_GC32, u1, fma(ROS4_GC31, u0, val));\n"
        "            else if (st == 3u) val = fma(ROS4_GC43, u2, fma(ROS4_GC42, u1, fma(ROS4_GC41, u0, val)));\n"
        "            S16_FWD(0); S16_FWD(1); S16_FWD(2); S16_FWD(3); S16_FWD(4); S16_FWD(5); S16_FWD(6); S16_FWD(7);\n"
        "            S16_FWD(8); S16_FWD(9); S16_FWD(10); S16_FWD(11); S16_FWD(12); S16_FWD(13); S16_FWD(14); S16_FWD(15);\n"
        "            float xr = 0.0f;\n"
        "            S16_BWD(15); S16_BWD(14); S16_BWD(13); S16_BWD(12); S16_BWD(11); S16_BWD(10); S16_BWD(9); S16_BWD(8);\n"
        "            S16_BWD(7);  S16_BWD(6);  S16_BWD(5);  S16_BWD(4);  S16_BWD(3);  S16_BWD(2);  S16_BWD(1); S16_BWD(0);\n"
        "            if (st == 0u) u0 = xr; else if (st == 1u) u1 = xr;\n"
        "            else if (st == 2u) u2 = xr; else u3 = xr;\n"
        "        }\n"
        "        float dy = fma(ROS4_M[3], u3, fma(ROS4_M[2], u2, fma(ROS4_M[1], u1, ROS4_M[0] * u0)));\n"
        "        float err_r = fma(ROS4_E[3], u3, fma(ROS4_E[2], u2, fma(ROS4_E[1], u1, ROS4_E[0] * u0)));\n"
        "        float ynew_r = yr + dy;\n"
        "        uint nf_yn = sub_sg_ballot(step_ok && (!isfinite(ynew_r) || !isfinite(err_r)), base, true);\n"
        "        uint ov_yn = sub_sg_ballot(step_ok && fabs(ynew_r) > ODE_MAX_STATE_VAL, base, true);\n"
        "        float sc = fma(P.rtol, max(fabs(yr), fabs(ynew_r)), P.atol);\n"
        "        float dr = step_ok ? (err_r / sc) : 0.0f;\n"
        "        float err2 = sub_sg_sum(dr * dr, true);\n"
        "        if (step_ok) {\n"
        "            if (nf_yn != 0u || !isfinite(err2)) {\n"
        "                stat = ODE_STAT_NF; if (r == 0u) record_err(err_buf, 1u); traj_active = false;\n"
        "            } else if (ov_yn != 0u) {\n"
        "                n_rej++; float hn = hs * 0.5f;\n"
        "                if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; if (r == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "                else { h = max(hn, P.h_min); prev_rej = true; }\n"
        "            } else {\n"
        "                float err = precise::sqrt(err2 * (1.0f / 16.0f));\n"
        "                if (err <= 1.0f) {\n"
        "                    t = last ? P.t1 : (t + dh);\n"
        "                    yr = ynew_r; n_acc++;\n"
        "                    if (last) traj_active = false;\n"
        "                    else {\n"
        "                        float em = max(err, 1.0e-4f);\n"
        "                        float fac = clamp(0.9f * ode_pow_pos(em, -0.25f), 0.2f, 5.0f);\n"
        "                        if (prev_rej && fac > 1.0f) fac = 1.0f;\n"
        "                        h = clamp(hs * fac, P.h_min, P.h_max);\n"
        "                        prev_rej = false;\n"
        "                    }\n"
        "                } else {\n"
        "                    n_rej++;\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(err, -0.25f), 0.2f, 0.8f);\n"
        "                    float hn = hs * fac;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; if (r == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "                    else { h = max(hn, P.h_min); prev_rej = true; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (valid_t && init_bad == 0u) {\n"
        "        y1_buf[yo + r] = yr;\n"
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
        "#define S32_J(I) c##I = (sgl == I##u) ? diag_v : ((I##u + 1u == sgl || I##u == sgl + 1u) ? adj_v : off_v);\n"
        "#define S32_E(I) do { float _p = simd_broadcast(c##I, pv); if (elim) c##I = fma(-lrk, _p, c##I); } while (0)\n"
        "#define S32_P(K) do { \\\n"
        "    float _rk = c##K; \\\n"
        "    uint _nf = uint(simd_vote::vote_t(simd_ballot(traj_active && !isfinite(_rk)))); \\\n"
        "    float _cd = (traj_active && !row_used && isfinite(_rk)) ? fabs(_rk) : -1.0f; \\\n"
        "    float _mx = simd_max(_cd); \\\n"
        "    uint _mp = uint(simd_vote::vote_t(simd_ballot(traj_active && !row_used && _cd == _mx && _mx >= 0.0f))); \\\n"
        "    pv = (_mp != 0u) ? ctz(_mp) : 0u; \\\n"
        "    if (sgl == K##u) piv_for_k = pv; \\\n"
        "    float _pv = simd_broadcast(_rk, pv); \\\n"
        "    if (traj_active && lu_err == 0u) { \\\n"
        "        if (_nf != 0u || !isfinite(_pv)) lu_err = 1u; \\\n"
        "        else if (fabs(_pv) <= ODE_MIN_PIVOT) lu_err = 2u; \\\n"
        "    } \\\n"
        "    float _ip = (traj_active && lu_err == 0u) ? (1.0f / _pv) : 0.0f; \\\n"
        "    if (traj_active && lu_err == 0u && !isfinite(_ip)) lu_err = 1u; \\\n"
        "    if (sgl == pv) { row_used = true; my_rank = K##u; my_inv_u = _ip; } \\\n"
        "    elim = (traj_active && lu_err == 0u && !row_used); \\\n"
        "    lrk = elim ? (_rk * _ip) : 0.0f; \\\n"
        "    if (elim) c##K = lrk; \\\n"
        "} while (0)\n"
        "#define S32_R31 S32_E(31)\n"
        "#define S32_R30 S32_E(30); S32_R31\n"
        "#define S32_R29 S32_E(29); S32_R30\n"
        "#define S32_R28 S32_E(28); S32_R29\n"
        "#define S32_R27 S32_E(27); S32_R28\n"
        "#define S32_R26 S32_E(26); S32_R27\n"
        "#define S32_R25 S32_E(25); S32_R26\n"
        "#define S32_R24 S32_E(24); S32_R25\n"
        "#define S32_R23 S32_E(23); S32_R24\n"
        "#define S32_R22 S32_E(22); S32_R23\n"
        "#define S32_R21 S32_E(21); S32_R22\n"
        "#define S32_R20 S32_E(20); S32_R21\n"
        "#define S32_R19 S32_E(19); S32_R20\n"
        "#define S32_R18 S32_E(18); S32_R19\n"
        "#define S32_R17 S32_E(17); S32_R18\n"
        "#define S32_R16 S32_E(16); S32_R17\n"
        "#define S32_R15 S32_E(15); S32_R16\n"
        "#define S32_R14 S32_E(14); S32_R15\n"
        "#define S32_R13 S32_E(13); S32_R14\n"
        "#define S32_R12 S32_E(12); S32_R13\n"
        "#define S32_R11 S32_E(11); S32_R12\n"
        "#define S32_R10 S32_E(10); S32_R11\n"
        "#define S32_R9  S32_E(9);  S32_R10\n"
        "#define S32_R8  S32_E(8);  S32_R9\n"
        "#define S32_R7  S32_E(7);  S32_R8\n"
        "#define S32_R6  S32_E(6);  S32_R7\n"
        "#define S32_R5  S32_E(5);  S32_R6\n"
        "#define S32_R4  S32_E(4);  S32_R5\n"
        "#define S32_R3  S32_E(3);  S32_R4\n"
        "#define S32_R2  S32_E(2);  S32_R3\n"
        "#define S32_R1  S32_E(1);  S32_R2\n"
        "#define S32_FWD(K) do { \\\n"
        "    uint _pv = simd_broadcast(piv_for_k, K##u); \\\n"
        "    float _yp = simd_broadcast(val, _pv); \\\n"
        "    if (step_ok && my_rank > K##u) val = fma(-c##K, _yp, val); \\\n"
        "} while (0)\n"
        "#define S32_BWD(K) do { \\\n"
        "    uint _pv = simd_broadcast(piv_for_k, K##u); \\\n"
        "    float _yp = simd_broadcast(val, _pv); \\\n"
        "    float _ui = simd_broadcast(my_inv_u, _pv); \\\n"
        "    float _xk = step_ok ? (_yp * _ui) : 0.0f; \\\n"
        "    if (sgl == K##u) xr = _xk; \\\n"
        "    if (step_ok && my_rank < K##u) val = fma(-c##K, _xk, val); \\\n"
        "} while (0)\n"
        "kernel void ode_stiff_d32_ros4_f32(\n"
        "    device const float *y0_buf [[buffer(0)]], device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]], device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]], device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]], device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant StiffP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    const uint local_t = tgid * nsg + sgid;\n"
        "    const bool valid_t = (local_t < P.b_count);\n"
        "    const uint b = P.b_start + (valid_t ? local_t : 0u);\n"
        "    const ulong yo = ulong(b) * 32ul;\n"
        "    const uint sp_i = P.shared_p ? 0u : (b * 4u);\n"
        "    float4 p = valid_t ? float4(sp_buf[sp_i], sp_buf[sp_i+1u], sp_buf[sp_i+2u], sp_buf[sp_i+3u]) : float4(0.0f);\n"
        "    uint init_bad = valid_t ? check_stiff_sys_p(3u, p) : 0u;\n"
        "    float yr = valid_t ? y0_buf[yo + sgl] : 0.0f;\n"
        "    uint nf_y0 = uint(simd_vote::vote_t(simd_ballot(valid_t && !isfinite(yr))));\n"
        "    uint ov_y0 = uint(simd_vote::vote_t(simd_ballot(valid_t && fabs(yr) > ODE_MAX_STATE_VAL)));\n"
        "    if (nf_y0 != 0u) init_bad = 1u;\n"
        "    else if (ov_y0 != 0u && init_bad == 0u) init_bad = 2u;\n"
        "    bool traj_active = valid_t && (init_bad == 0u);\n"
        "    uint n_acc = 0u, n_rej = 0u;\n"
        "    uint stat = (init_bad == 1u) ? ODE_STAT_NF : ((init_bad == 2u) ? ODE_STAT_SING : ODE_STAT_OK);\n"
        "    if (valid_t && init_bad != 0u && sgl == 0u) {\n"
        "        record_err(err_buf, init_bad);\n"
        "        if (P.has_steps) steps_buf[b] = 0u;\n"
        "        if (P.has_rej) rej_buf[b] = 0u;\n"
        "        if (P.has_stat) stat_buf[b] = stat;\n"
        "    }\n"
        "    const float dir = (P.t1 >= P.t0) ? 1.0f : -1.0f;\n"
        "    float t = P.t0;\n"
        "    float h = choose_h0(P.t0, P.t1, P.h_init, P.h_min, P.h_max);\n"
        "    bool prev_rej = false;\n"
        "    const float rr = float(sgl + 1u) * (1.0f / 32.0f);\n"
        "    const float di = p.y * rr * rr;\n"
        "    const float gmf = 0.25f * p.x * (1.0f / 32.0f);\n"
        "    const float base_diag = di + 2.0f * p.x + gmf;\n"
        "    while (simd_any(traj_active)) {\n"
        "        if (traj_active && (dir * (P.t1 - t) <= 0.0f)) traj_active = false;\n"
        "        if (traj_active && (n_acc + n_rej >= P.max_steps)) { stat = ODE_STAT_MAX; traj_active = false; }\n"
        "        if (!simd_any(traj_active)) break;\n"
        "        float rem = traj_active ? (dir * (P.t1 - t)) : 0.0f;\n"
        "        bool last = traj_active && (h >= rem);\n"
        "        float hs = last ? rem : h;\n"
        "        float dh = traj_active ? (dir * hs) : 0.0f;\n"
        "        float gh = ROS4_GAM * dh;\n"
        "        float diag_v = 1.0f + gh * (base_diag + 3.0f * p.z * yr * yr);\n"
        "        float off_v  = gh * gmf;\n"
        "        float adj_v  = gh * (gmf - p.x);\n"
        "        float c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15;\n"
        "        float c16, c17, c18, c19, c20, c21, c22, c23, c24, c25, c26, c27, c28, c29, c30, c31;\n"
        "        S32_J(0)  S32_J(1)  S32_J(2)  S32_J(3)  S32_J(4)  S32_J(5)  S32_J(6)  S32_J(7)\n"
        "        S32_J(8)  S32_J(9)  S32_J(10) S32_J(11) S32_J(12) S32_J(13) S32_J(14) S32_J(15)\n"
        "        S32_J(16) S32_J(17) S32_J(18) S32_J(19) S32_J(20) S32_J(21) S32_J(22) S32_J(23)\n"
        "        S32_J(24) S32_J(25) S32_J(26) S32_J(27) S32_J(28) S32_J(29) S32_J(30) S32_J(31)\n"
        "        bool row_used = false, elim = false;\n"
        "        uint my_rank = 32u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "        float my_inv_u = 0.0f, lrk = 0.0f;\n"
        "        S32_P(0);  S32_R1;  S32_P(1);  S32_R2;  S32_P(2);  S32_R3;  S32_P(3);  S32_R4;\n"
        "        S32_P(4);  S32_R5;  S32_P(5);  S32_R6;  S32_P(6);  S32_R7;  S32_P(7);  S32_R8;\n"
        "        S32_P(8);  S32_R9;  S32_P(9);  S32_R10; S32_P(10); S32_R11; S32_P(11); S32_R12;\n"
        "        S32_P(12); S32_R13; S32_P(13); S32_R14; S32_P(14); S32_R15; S32_P(15); S32_R16;\n"
        "        S32_P(16); S32_R17; S32_P(17); S32_R18; S32_P(18); S32_R19; S32_P(19); S32_R20;\n"
        "        S32_P(20); S32_R21; S32_P(21); S32_R22; S32_P(22); S32_R23; S32_P(23); S32_R24;\n"
        "        S32_P(24); S32_R25; S32_P(25); S32_R26; S32_P(26); S32_R27; S32_P(27); S32_R28;\n"
        "        S32_P(28); S32_R29; S32_P(29); S32_R30; S32_P(30); S32_R31; S32_P(31);\n"
        "        if (traj_active && lu_err == 1u) {\n"
        "            stat = ODE_STAT_NF; if (sgl == 0u) record_err(err_buf, 1u); traj_active = false;\n"
        "        } else if (traj_active && lu_err == 2u) {\n"
        "            n_rej++; float hn = hs * 0.5f;\n"
        "            if (hn < P.h_min) { stat = ODE_STAT_SING; if (sgl == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "            else { h = hn; prev_rej = true; }\n"
        "        }\n"
        "        bool step_ok = traj_active && (lu_err == 0u);\n"
        "        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;\n"
        "        float f_st = chain_rhs_row(sgl, 32u, yr, p, 0u, false);\n"
        "        for (uint st = 0u; st < 4u; st++) {\n"
        "            if (st == 1u) f_st = chain_rhs_row(sgl, 32u, fma(ROS4_A21, u0, yr), p, 0u, false);\n"
        "            else if (st == 2u) f_st = chain_rhs_row(sgl, 32u, fma(ROS4_A32, u1, fma(ROS4_A31, u0, yr)), p, 0u, false);\n"
        "            float val = gh * f_st;\n"
        "            if (st == 1u) val = fma(ROS4_GC21, u0, val);\n"
        "            else if (st == 2u) val = fma(ROS4_GC32, u1, fma(ROS4_GC31, u0, val));\n"
        "            else if (st == 3u) val = fma(ROS4_GC43, u2, fma(ROS4_GC42, u1, fma(ROS4_GC41, u0, val)));\n"
        "            S32_FWD(0);  S32_FWD(1);  S32_FWD(2);  S32_FWD(3);  S32_FWD(4);  S32_FWD(5);  S32_FWD(6);  S32_FWD(7);\n"
        "            S32_FWD(8);  S32_FWD(9);  S32_FWD(10); S32_FWD(11); S32_FWD(12); S32_FWD(13); S32_FWD(14); S32_FWD(15);\n"
        "            S32_FWD(16); S32_FWD(17); S32_FWD(18); S32_FWD(19); S32_FWD(20); S32_FWD(21); S32_FWD(22); S32_FWD(23);\n"
        "            S32_FWD(24); S32_FWD(25); S32_FWD(26); S32_FWD(27); S32_FWD(28); S32_FWD(29); S32_FWD(30); S32_FWD(31);\n"
        "            float xr = 0.0f;\n"
        "            S32_BWD(31); S32_BWD(30); S32_BWD(29); S32_BWD(28); S32_BWD(27); S32_BWD(26); S32_BWD(25); S32_BWD(24);\n"
        "            S32_BWD(23); S32_BWD(22); S32_BWD(21); S32_BWD(20); S32_BWD(19); S32_BWD(18); S32_BWD(17); S32_BWD(16);\n"
        "            S32_BWD(15); S32_BWD(14); S32_BWD(13); S32_BWD(12); S32_BWD(11); S32_BWD(10); S32_BWD(9);  S32_BWD(8);\n"
        "            S32_BWD(7);  S32_BWD(6);  S32_BWD(5);  S32_BWD(4);  S32_BWD(3);  S32_BWD(2);  S32_BWD(1);  S32_BWD(0);\n"
        "            if (st == 0u) u0 = xr; else if (st == 1u) u1 = xr;\n"
        "            else if (st == 2u) u2 = xr; else u3 = xr;\n"
        "        }\n"
        "        float dy = fma(ROS4_M[3], u3, fma(ROS4_M[2], u2, fma(ROS4_M[1], u1, ROS4_M[0] * u0)));\n"
        "        float err_r = fma(ROS4_E[3], u3, fma(ROS4_E[2], u2, fma(ROS4_E[1], u1, ROS4_E[0] * u0)));\n"
        "        float ynew_r = yr + dy;\n"
        "        uint nf_yn = uint(simd_vote::vote_t(simd_ballot(step_ok && (!isfinite(ynew_r) || !isfinite(err_r)))));\n"
        "        uint ov_yn = uint(simd_vote::vote_t(simd_ballot(step_ok && fabs(ynew_r) > ODE_MAX_STATE_VAL)));\n"
        "        float sc = fma(P.rtol, max(fabs(yr), fabs(ynew_r)), P.atol);\n"
        "        float dr = step_ok ? (err_r / sc) : 0.0f;\n"
        "        float err2 = simd_sum(dr * dr);\n"
        "        if (step_ok) {\n"
        "            if (nf_yn != 0u || !isfinite(err2)) {\n"
        "                stat = ODE_STAT_NF; if (sgl == 0u) record_err(err_buf, 1u); traj_active = false;\n"
        "            } else if (ov_yn != 0u) {\n"
        "                n_rej++; float hn = hs * 0.5f;\n"
        "                if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; if (sgl == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "                else { h = max(hn, P.h_min); prev_rej = true; }\n"
        "            } else {\n"
        "                float err = precise::sqrt(err2 * (1.0f / 32.0f));\n"
        "                if (err <= 1.0f) {\n"
        "                    t = last ? P.t1 : (t + dh);\n"
        "                    yr = ynew_r; n_acc++;\n"
        "                    if (last) traj_active = false;\n"
        "                    else {\n"
        "                        float em = max(err, 1.0e-4f);\n"
        "                        float fac = clamp(0.9f * ode_pow_pos(em, -0.25f), 0.2f, 5.0f);\n"
        "                        if (prev_rej && fac > 1.0f) fac = 1.0f;\n"
        "                        h = clamp(hs * fac, P.h_min, P.h_max);\n"
        "                        prev_rej = false;\n"
        "                    }\n"
        "                } else {\n"
        "                    n_rej++;\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(err, -0.25f), 0.2f, 0.8f);\n"
        "                    float hn = hs * fac;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; if (sgl == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "                    else { h = max(hn, P.h_min); prev_rej = true; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (valid_t && init_bad == 0u) {\n"
        "        y1_buf[yo + sgl] = yr;\n"
        "        if (sgl == 0u) {\n"
        "            if (P.has_steps) steps_buf[b] = n_acc;\n"
        "            if (P.has_rej) rej_buf[b] = n_rej;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "            atomic_fetch_add_explicit(&cnt_buf[0], n_acc, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&cnt_buf[1], n_rej, memory_order_relaxed);\n"
        "            if (stat == ODE_STAT_OK) atomic_fetch_add_explicit(&cnt_buf[2], 1u, memory_order_relaxed);\n"
        "            else if (stat == ODE_STAT_MAX) atomic_fetch_add_explicit(&cnt_buf[3], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n";
}

static NSString *ode_metal_source_part3(void)
{
    return @
        "\n"
        "// ---- Pillar 3: Spill-Free Named-Scalar 4x4-MMA 1-Dispatch O(1)-Memory Neural-ODE Adjoint Kernels ----\n"
        "// Same as ode_ld_p4 but lanes past *avail* read as zero, so a vector whose\n"
        "// length is not a multiple of 4 stays inside its own row.\n"
        "static inline float4 ode_ld_p4m(device const float *p, ulong off, uint avail) {\n"
        "    float4 v = float4(0.0f);\n"
        "    if (avail > 0u) v.x = p[off];\n"
        "    if (avail > 1u) v.y = p[off + 1ul];\n"
        "    if (avail > 2u) v.z = p[off + 2ul];\n"
        "    if (avail > 3u) v.w = p[off + 3ul];\n"
        "    return v;\n"
        "}\n"
        "static inline float4 ode_ld_p4(device const float *p, ulong off) {\n"
        "    packed_float4 v = *(device const packed_float4 *)(p + off);\n"
        "    return float4(v.x, v.y, v.z, v.w);\n"
        "}\n"
        "static inline void ode_st_p4(device float *p, ulong off, float4 v) {\n"
        "    *(device packed_float4 *)(p + off) = packed_float4(v.x, v.y, v.z, v.w);\n"
        "}\n"
        "// Same as ode_st_p4 but writes only the first *avail* lanes, so a vector\n"
        "// shorter than 4 does not spill into the next row.\n"
        "static inline void ode_st_p4m(device float *p, ulong off, float4 v, uint avail) {\n"
        "    if (avail >= 4u) {\n"
        "        *(device packed_float4 *)(p + off) = packed_float4(v.x, v.y, v.z, v.w);\n"
        "        return;\n"
        "    }\n"
        "    if (avail > 0u) p[off] = v.x;\n"
        "    if (avail > 1u) p[off + 1ul] = v.y;\n"
        "    if (avail > 2u) p[off + 2ul] = v.z;\n"
        "}\n"
        "#define S44_DECL(P) \\\n"
        "    simdgroup_float8x8 P##00(0.0f), P##01(0.0f), P##02(0.0f), P##03(0.0f); \\\n"
        "    simdgroup_float8x8 P##10(0.0f), P##11(0.0f), P##12(0.0f), P##13(0.0f); \\\n"
        "    simdgroup_float8x8 P##20(0.0f), P##21(0.0f), P##22(0.0f), P##23(0.0f); \\\n"
        "    simdgroup_float8x8 P##30(0.0f), P##31(0.0f), P##32(0.0f), P##33(0.0f);\n"
        "#define S44_COL(B, C0, C1, C2, C3) \\\n"
        "    simdgroup_multiply_accumulate(C0, a0, B, C0); \\\n"
        "    simdgroup_multiply_accumulate(C1, a1, B, C1); \\\n"
        "    simdgroup_multiply_accumulate(C2, a2, B, C2); \\\n"
        "    simdgroup_multiply_accumulate(C3, a3, B, C3);\n"
        "#define S44_STORE(DST, LD, RM, CN, P) do { \\\n"
        "    simdgroup_store(P##00, (DST) + ((RM) + 0u)  * (LD) + ((CN) + 0u),  (LD)); \\\n"
        "    simdgroup_store(P##10, (DST) + ((RM) + 8u)  * (LD) + ((CN) + 0u),  (LD)); \\\n"
        "    simdgroup_store(P##20, (DST) + ((RM) + 16u) * (LD) + ((CN) + 0u),  (LD)); \\\n"
        "    simdgroup_store(P##30, (DST) + ((RM) + 24u) * (LD) + ((CN) + 0u),  (LD)); \\\n"
        "    if ((CN) + 8u < N_LIM) { \\\n"
        "        simdgroup_store(P##01, (DST) + ((RM) + 0u)  * (LD) + ((CN) + 8u),  (LD)); \\\n"
        "        simdgroup_store(P##11, (DST) + ((RM) + 8u)  * (LD) + ((CN) + 8u),  (LD)); \\\n"
        "        simdgroup_store(P##21, (DST) + ((RM) + 16u) * (LD) + ((CN) + 8u),  (LD)); \\\n"
        "        simdgroup_store(P##31, (DST) + ((RM) + 24u) * (LD) + ((CN) + 8u),  (LD)); \\\n"
        "    } \\\n"
        "    if ((CN) + 16u < N_LIM) { \\\n"
        "        simdgroup_store(P##02, (DST) + ((RM) + 0u)  * (LD) + ((CN) + 16u), (LD)); \\\n"
        "        simdgroup_store(P##12, (DST) + ((RM) + 8u)  * (LD) + ((CN) + 16u), (LD)); \\\n"
        "        simdgroup_store(P##22, (DST) + ((RM) + 16u) * (LD) + ((CN) + 16u), (LD)); \\\n"
        "        simdgroup_store(P##32, (DST) + ((RM) + 24u) * (LD) + ((CN) + 16u), (LD)); \\\n"
        "    } \\\n"
        "    if ((CN) + 24u < N_LIM) { \\\n"
        "        simdgroup_store(P##03, (DST) + ((RM) + 0u)  * (LD) + ((CN) + 24u), (LD)); \\\n"
        "        simdgroup_store(P##13, (DST) + ((RM) + 8u)  * (LD) + ((CN) + 24u), (LD)); \\\n"
        "        simdgroup_store(P##23, (DST) + ((RM) + 16u) * (LD) + ((CN) + 24u), (LD)); \\\n"
        "        simdgroup_store(P##33, (DST) + ((RM) + 24u) * (LD) + ((CN) + 24u), (LD)); \\\n"
        "    } \\\n"
        "} while (0)\n"
        "template <uint STR, bool SPLIT_M>\n"
        "static inline void sgm_mm_4x4_nt(threadgroup const float *X, device const float *W,\n"
        "                                 threadgroup float *Y, uint K, uint N, uint sgid) {\n"
        "    const uint sg_m = SPLIT_M ? ((sgid >> 1) * 32u) : 0u;\n"
        "    const uint sg_n = SPLIT_M ? ((sgid & 1u) * 32u) : (sgid * 32u);\n"
        "    if (sg_n >= N) return;\n"
        "    const uint N_LIM = N;\n"
        "    const bool n1 = (sg_n + 8u < N), n2 = (sg_n + 16u < N), n3 = (sg_n + 24u < N);\n"
        "    S44_DECL(s)\n"
        "    for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "        simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
        "        simdgroup_load(a0, X + (sg_m + 0u)  * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(a1, X + (sg_m + 8u)  * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(a2, X + (sg_m + 16u) * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(a3, X + (sg_m + 24u) * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(b0, W + ulong(sg_n + 0u) * K + k0, K, ulong2(0, 0), true);\n"
        "        if (n1) simdgroup_load(b1, W + ulong(sg_n + 8u) * K + k0, K, ulong2(0, 0), true);\n"
        "        S44_COL(b0, s00, s10, s20, s30);\n"
        "        if (n2) simdgroup_load(b0, W + ulong(sg_n + 16u) * K + k0, K, ulong2(0, 0), true);\n"
        "        if (n1) { S44_COL(b1, s01, s11, s21, s31); }\n"
        "        if (n3) simdgroup_load(b1, W + ulong(sg_n + 24u) * K + k0, K, ulong2(0, 0), true);\n"
        "        if (n2) { S44_COL(b0, s02, s12, s22, s32); }\n"
        "        if (n3) { S44_COL(b1, s03, s13, s23, s33); }\n"
        "    }\n"
        "    S44_STORE(Y, STR, sg_m, sg_n, s);\n"
        "}\n"
        "template <uint STR, bool SPLIT_M>\n"
        "static inline void sgm_mm_4x4_nn(threadgroup const float *X, device const float *W,\n"
        "                                 threadgroup float *Y, uint K, uint N, uint sgid) {\n"
        "    const uint sg_m = SPLIT_M ? ((sgid >> 1) * 32u) : 0u;\n"
        "    const uint sg_n = SPLIT_M ? ((sgid & 1u) * 32u) : (sgid * 32u);\n"
        "    if (sg_n >= N) return;\n"
        "    const uint N_LIM = N;\n"
        "    const bool n1 = (sg_n + 8u < N), n2 = (sg_n + 16u < N), n3 = (sg_n + 24u < N);\n"
        "    S44_DECL(s)\n"
        "    for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "        simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
        "        simdgroup_load(a0, X + (sg_m + 0u)  * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(a1, X + (sg_m + 8u)  * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(a2, X + (sg_m + 16u) * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(a3, X + (sg_m + 24u) * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(b0, W + ulong(k0) * N + sg_n + 0u, N, ulong2(0, 0), false);\n"
        "        if (n1) simdgroup_load(b1, W + ulong(k0) * N + sg_n + 8u, N, ulong2(0, 0), false);\n"
        "        S44_COL(b0, s00, s10, s20, s30);\n"
        "        if (n2) simdgroup_load(b0, W + ulong(k0) * N + sg_n + 16u, N, ulong2(0, 0), false);\n"
        "        if (n1) { S44_COL(b1, s01, s11, s21, s31); }\n"
        "        if (n3) simdgroup_load(b1, W + ulong(k0) * N + sg_n + 24u, N, ulong2(0, 0), false);\n"
        "        if (n2) { S44_COL(b0, s02, s12, s22, s32); }\n"
        "        if (n3) { S44_COL(b1, s03, s13, s23, s33); }\n"
        "    }\n"
        "    S44_STORE(Y, STR, sg_m, sg_n, s);\n"
        "}\n"
        "#define S44_DW_ACCUM(A_TG, B_TG, STR, BM_K, DM, DN, M_O, N_O, P) do { \\\n"
        "    if ((DM) < (M_O) && (DN) < (N_O)) { \\\n"
        "        const bool _m1 = ((DM) + 8u < (M_O)), _m2 = ((DM) + 16u < (M_O)), _m3 = ((DM) + 24u < (M_O)); \\\n"
        "        const bool _n1 = ((DN) + 8u < (N_O)), _n2 = ((DN) + 16u < (N_O)), _n3 = ((DN) + 24u < (N_O)); \\\n"
        "        for (uint _kk = 0u; _kk < (BM_K); _kk += 8u) { \\\n"
        "            simdgroup_float8x8 a0, a1, a2, a3, b0, b1; \\\n"
        "            simdgroup_load(a0, (A_TG) + _kk * (STR) + (DM) + 0u, (STR), ulong2(0, 0), true); \\\n"
        "            if (_m1) simdgroup_load(a1, (A_TG) + _kk * (STR) + (DM) + 8u,  (STR), ulong2(0, 0), true); \\\n"
        "            if (_m2) simdgroup_load(a2, (A_TG) + _kk * (STR) + (DM) + 16u, (STR), ulong2(0, 0), true); \\\n"
        "            if (_m3) simdgroup_load(a3, (A_TG) + _kk * (STR) + (DM) + 24u, (STR), ulong2(0, 0), true); \\\n"
        "            simdgroup_load(b0, (B_TG) + _kk * (STR) + (DN) + 0u, (STR), ulong2(0, 0), false); \\\n"
        "            if (_n1) simdgroup_load(b1, (B_TG) + _kk * (STR) + (DN) + 8u, (STR), ulong2(0, 0), false); \\\n"
        "            simdgroup_multiply_accumulate(P##00, a0, b0, P##00); \\\n"
        "            if (_m1) simdgroup_multiply_accumulate(P##10, a1, b0, P##10); \\\n"
        "            if (_m2) simdgroup_multiply_accumulate(P##20, a2, b0, P##20); \\\n"
        "            if (_m3) simdgroup_multiply_accumulate(P##30, a3, b0, P##30); \\\n"
        "            if (_n2) simdgroup_load(b0, (B_TG) + _kk * (STR) + (DN) + 16u, (STR), ulong2(0, 0), false); \\\n"
        "            if (_n1) { \\\n"
        "                simdgroup_multiply_accumulate(P##01, a0, b1, P##01); \\\n"
        "                if (_m1) simdgroup_multiply_accumulate(P##11, a1, b1, P##11); \\\n"
        "                if (_m2) simdgroup_multiply_accumulate(P##21, a2, b1, P##21); \\\n"
        "                if (_m3) simdgroup_multiply_accumulate(P##31, a3, b1, P##31); \\\n"
        "            } \\\n"
        "            if (_n3) simdgroup_load(b1, (B_TG) + _kk * (STR) + (DN) + 24u, (STR), ulong2(0, 0), false); \\\n"
        "            if (_n2) { \\\n"
        "                simdgroup_multiply_accumulate(P##02, a0, b0, P##02); \\\n"
        "                if (_m1) simdgroup_multiply_accumulate(P##12, a1, b0, P##12); \\\n"
        "                if (_m2) simdgroup_multiply_accumulate(P##22, a2, b0, P##22); \\\n"
        "                if (_m3) simdgroup_multiply_accumulate(P##32, a3, b0, P##32); \\\n"
        "            } \\\n"
        "            if (_n3) { \\\n"
        "                simdgroup_multiply_accumulate(P##03, a0, b1, P##03); \\\n"
        "                if (_m1) simdgroup_multiply_accumulate(P##13, a1, b1, P##13); \\\n"
        "                if (_m2) simdgroup_multiply_accumulate(P##23, a2, b1, P##23); \\\n"
        "                if (_m3) simdgroup_multiply_accumulate(P##33, a3, b1, P##33); \\\n"
        "            } \\\n"
        "        } \\\n"
        "    } \\\n"
        "} while (0)\n"
        "template <uint STR, uint N_SHIFT>\n"
        "static inline void sgm_mm_2x2_nt(threadgroup const float *X, device const float *W,\n"
        "                                 threadgroup float *Y, uint K, uint N, uint sgid) {\n"
        "    const uint sg_m = (sgid >> N_SHIFT) * 16u;\n"
        "    const uint sg_n = (sgid & ((1u << N_SHIFT) - 1u)) * 16u;\n"
        "    if (sg_n >= N) return;\n"
        "    const bool has1 = (sg_n + 8u < N);\n"
        "    simdgroup_float8x8 s00(0.0f), s01(0.0f), s10(0.0f), s11(0.0f);\n"
        "    for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "        simdgroup_float8x8 a0, a1, b0, b1;\n"
        "        simdgroup_load(a0, X + (sg_m + 0u) * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(a1, X + (sg_m + 8u) * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(b0, W + ulong(sg_n) * K + k0, K, ulong2(0, 0), true);\n"
        "        if (has1) simdgroup_load(b1, W + ulong(sg_n + 8u) * K + k0, K, ulong2(0, 0), true);\n"
        "        simdgroup_multiply_accumulate(s00, a0, b0, s00);\n"
        "        simdgroup_multiply_accumulate(s10, a1, b0, s10);\n"
        "        if (has1) {\n"
        "            simdgroup_multiply_accumulate(s01, a0, b1, s01);\n"
        "            simdgroup_multiply_accumulate(s11, a1, b1, s11);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_store(s00, Y + (sg_m + 0u) * STR + sg_n, STR);\n"
        "    simdgroup_store(s10, Y + (sg_m + 8u) * STR + sg_n, STR);\n"
        "    if (has1) {\n"
        "        simdgroup_store(s01, Y + (sg_m + 0u) * STR + sg_n + 8u, STR);\n"
        "        simdgroup_store(s11, Y + (sg_m + 8u) * STR + sg_n + 8u, STR);\n"
        "    }\n"
        "}\n"
        "template <uint STR, uint N_SHIFT>\n"
        "static inline void sgm_mm_2x2_nn(threadgroup const float *X, device const float *W,\n"
        "                                 threadgroup float *Y, uint K, uint N, uint sgid) {\n"
        "    const uint sg_m = (sgid >> N_SHIFT) * 16u;\n"
        "    const uint sg_n = (sgid & ((1u << N_SHIFT) - 1u)) * 16u;\n"
        "    if (sg_n >= N) return;\n"
        "    const bool has1 = (sg_n + 8u < N);\n"
        "    simdgroup_float8x8 s00(0.0f), s01(0.0f), s10(0.0f), s11(0.0f);\n"
        "    for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "        simdgroup_float8x8 a0, a1, b0, b1;\n"
        "        simdgroup_load(a0, X + (sg_m + 0u) * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(a1, X + (sg_m + 8u) * STR + k0, STR, ulong2(0, 0), false);\n"
        "        simdgroup_load(b0, W + ulong(k0) * N + sg_n, N, ulong2(0, 0), false);\n"
        "        if (has1) simdgroup_load(b1, W + ulong(k0) * N + sg_n + 8u, N, ulong2(0, 0), false);\n"
        "        simdgroup_multiply_accumulate(s00, a0, b0, s00);\n"
        "        simdgroup_multiply_accumulate(s10, a1, b0, s10);\n"
        "        if (has1) {\n"
        "            simdgroup_multiply_accumulate(s01, a0, b1, s01);\n"
        "            simdgroup_multiply_accumulate(s11, a1, b1, s11);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_store(s00, Y + (sg_m + 0u) * STR + sg_n, STR);\n"
        "    simdgroup_store(s10, Y + (sg_m + 8u) * STR + sg_n, STR);\n"
        "    if (has1) {\n"
        "        simdgroup_store(s01, Y + (sg_m + 0u) * STR + sg_n + 8u, STR);\n"
        "        simdgroup_store(s11, Y + (sg_m + 8u) * STR + sg_n + 8u, STR);\n"
        "    }\n"
        "}\n"
        "#define SGM_DW_4x2(A_TG, B_TG, STR, M_O, N_O, C00, C01, C10, C11, C20, C21, C30, C31) do { \\\n"
        "    if (dw_m < (M_O) && dw_n < (N_O)) { \\\n"
        "        const bool _m1 = (dw_m + 8u < (M_O)), _m2 = (dw_m + 16u < (M_O)), _m3 = (dw_m + 24u < (M_O)); \\\n"
        "        const bool _n1 = (dw_n + 8u < (N_O)); \\\n"
        "        for (uint _kk = 0u; _kk < 32u; _kk += 8u) { \\\n"
        "            simdgroup_float8x8 _a0, _a1, _a2, _a3, _b0, _b1; \\\n"
        "            simdgroup_load(_a0, (A_TG) + _kk * (STR) + dw_m, (STR), ulong2(0, 0), true); \\\n"
        "            if (_m1) simdgroup_load(_a1, (A_TG) + _kk * (STR) + dw_m + 8u,  (STR), ulong2(0, 0), true); \\\n"
        "            if (_m2) simdgroup_load(_a2, (A_TG) + _kk * (STR) + dw_m + 16u, (STR), ulong2(0, 0), true); \\\n"
        "            if (_m3) simdgroup_load(_a3, (A_TG) + _kk * (STR) + dw_m + 24u, (STR), ulong2(0, 0), true); \\\n"
        "            simdgroup_load(_b0, (B_TG) + _kk * (STR) + dw_n, (STR), ulong2(0, 0), false); \\\n"
        "            if (_n1) simdgroup_load(_b1, (B_TG) + _kk * (STR) + dw_n + 8u, (STR), ulong2(0, 0), false); \\\n"
        "            simdgroup_multiply_accumulate(C00, _a0, _b0, C00); \\\n"
        "            if (_m1) simdgroup_multiply_accumulate(C10, _a1, _b0, C10); \\\n"
        "            if (_m2) simdgroup_multiply_accumulate(C20, _a2, _b0, C20); \\\n"
        "            if (_m3) simdgroup_multiply_accumulate(C30, _a3, _b0, C30); \\\n"
        "            if (_n1) { \\\n"
        "                simdgroup_multiply_accumulate(C01, _a0, _b1, C01); \\\n"
        "                if (_m1) simdgroup_multiply_accumulate(C11, _a1, _b1, C11); \\\n"
        "                if (_m2) simdgroup_multiply_accumulate(C21, _a2, _b1, C21); \\\n"
        "                if (_m3) simdgroup_multiply_accumulate(C31, _a3, _b1, C31); \\\n"
        "            } \\\n"
        "        } \\\n"
        "    } \\\n"
        "} while (0)\n"
        "// D,H <= 64 (multiple of 8): BM=32, NT=256 (8 SGs), 2 TG buffers = 16 KiB (2 TGs/core!), 0 spills.\n"
        "kernel void ode_adjoint_sgm64_f32(\n"
        "    device const float *z0_buf [[buffer(0)]], device const float *tgt_buf [[buffer(1)]],\n"
        "    device const float *w_buf [[buffer(2)]], device float *z1_buf [[buffer(3)]],\n"
        "    device float *dz0_buf [[buffer(4)]], device float2 *part_dw [[buffer(5)]],\n"
        "    device float2 *part_loss [[buffer(6)]], device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant AdjP &P [[buffer(8)]], device const float *wp_buf [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float4 tg_vec[1024];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    threadgroup float *tg_0 = tg_buf;\n"
        "    threadgroup float *tg_1 = tg_buf + 2048u;\n"
        "    const uint D = P.dim, H = P.hidden_dim, N = P.n_steps, np = P.n_params;\n"
        "    const float dt = P.dt, h_bwd = -dt;\n"
        "    const float inv_bd = 1.0f / (float(P.total_batch) * float(D));\n"
        "    const uint DP = P.d_pad, HP = P.h_pad;\n"
        "    device const float *w1 = wp_buf;\n"
        "    device const float *w2 = wp_buf + ulong(P.w2_off);\n"
        "    device const float *wt = w_buf + ulong(H) * D;\n"
        "    device const float *b1 = wt + H;\n"
        "    device const float *b2 = w_buf + ulong(H) * D + 2ul * ulong(H) + ulong(D) * H;\n"
        "    device float2 *my_dw = part_dw + ulong(tgid) * ulong(np);\n"
        "    device float2 *dw1 = my_dw;\n"
        "    device float2 *dwt = dw1 + ulong(H) * D;\n"
        "    device float2 *db1 = dwt + H;\n"
        "    device float2 *dw2 = db1 + H;\n"
        "    device float2 *db2 = dw2 + ulong(D) * H;\n"
        "    for (uint i = lid; i < np; i += 256u) {\n"
        "        float wi = w_buf[i];\n"
        "        if (!isfinite(wi)) record_err(err_buf, 1u);\n"
        "        else if (fabs(wi) > ODE_MAX_PARAM_VAL) record_err(err_buf, 2u);\n"
        "    }\n"
        "    simdgroup_float8x8 d1_00(0.0f), d1_01(0.0f), d1_10(0.0f), d1_11(0.0f);\n"
        "    simdgroup_float8x8 d1_20(0.0f), d1_21(0.0f), d1_30(0.0f), d1_31(0.0f);\n"
        "    simdgroup_float8x8 d2_00(0.0f), d2_01(0.0f), d2_10(0.0f), d2_11(0.0f);\n"
        "    simdgroup_float8x8 d2_20(0.0f), d2_21(0.0f), d2_30(0.0f), d2_31(0.0f);\n"
        "    float db1_acc = 0.0f, dwt_acc = 0.0f, db2_acc = 0.0f;\n"
        "    float2 loss_acc = float2(0.0f, 0.0f);\n"
        "    const uint m0 = lid >> 4, m1 = m0 + 16u, c0 = (lid & 15u) * 4u;\n"
        "    const bool in_d = (c0 < D), in_h = (c0 < H);\n"
        "    const uint a_d = (c0 < D) ? (D - c0) : 0u, a_h = (c0 < H) ? (H - c0) : 0u;\n"
        "    const float4 b2_v = in_d ? ode_ld_p4m(b2, c0, a_d) : float4(0.0f);\n"
        "    const float4 wt_v = in_h ? ode_ld_p4m(wt, c0, a_h) : float4(0.0f);\n"
        "    const float4 b1_v = in_h ? ode_ld_p4m(b1, c0, a_h) : float4(0.0f);\n"
        "    const uint dw_m = (sgid >> 2) * 32u, dw_n = (sgid & 3u) * 16u;\n"
        "    const uint n_tiles = (P.b_count + 31u) / 32u;\n"
        "    const uint n_stg = (P.scheme == 0u) ? 4u : 2u;\n"
        "    for (uint tile = tgid; tile < n_tiles; tile += P.n_tgs) {\n"
        "        const uint b0 = P.b_start + tile * 32u;\n"
        "        const uint valid_m = min(32u, P.b_start + P.b_count - b0);\n"
        "        const bool vm0 = (m0 < valid_m), vm1 = (m1 < valid_m);\n"
        "        float4 zc0 = float4(0.0f), zc1 = float4(0.0f);\n"
        "        if (in_d && vm0) {\n"
        "            ulong go = ulong(b0 + m0) * D + c0;\n"
        "            zc0 = ode_ld_p4m(z0_buf, go, a_d);\n"
        "            float4 tv = ode_ld_p4m(tgt_buf, go, a_d);\n"
        "            if (!all(isfinite(zc0)) || !all(isfinite(tv))) record_err(err_buf, 1u);\n"
        "            else if (any(fabs(zc0) > ODE_MAX_STATE_VAL) || any(fabs(tv) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "        }\n"
        "        if (in_d && vm1) {\n"
        "            ulong go = ulong(b0 + m1) * D + c0;\n"
        "            zc1 = ode_ld_p4m(z0_buf, go, a_d);\n"
        "            float4 tv = ode_ld_p4m(tgt_buf, go, a_d);\n"
        "            if (!all(isfinite(zc1)) || !all(isfinite(tv))) record_err(err_buf, 1u);\n"
        "            else if (any(fabs(zc1) > ODE_MAX_STATE_VAL) || any(fabs(tv) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "        }\n"
        "        float4 fp0 = float4(0.0f), fp1 = float4(0.0f);\n"
        "        for (uint st = 0u; st < N; st++) {\n"
        "            float t_base = fma(float(st), dt, P.t0);\n"
        "            float4 za0 = float4(0.0f), za1 = float4(0.0f);\n"
        "            for (uint s = 0u; s < n_stg; s++) {\n"
        "                float t_s = (s == 0u) ? t_base : ((s == 3u) ? (t_base + dt) : (t_base + 0.5f * dt));\n"
        "                float cs  = (s == 0u) ? 0.0f : ((s == 3u) ? dt : 0.5f * dt);\n"
        "                float w_rk = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? (dt / 6.0f) : (dt / 3.0f))\n"
        "                                              : ((s == 1u) ? dt : 0.0f);\n"
        "                float4 z0s = (s == 0u) ? zc0 : fma(cs, fp0, zc0);\n"
        "                float4 z1s = (s == 0u) ? zc1 : fma(cs, fp1, zc1);\n"
        "                *(threadgroup float4 *)(tg_0 + m0 * 64u + c0) = in_d ? z0s : float4(0.0f);\n"
        "                *(threadgroup float4 *)(tg_0 + m1 * 64u + c0) = in_d ? z1s : float4(0.0f);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_2x2_nt<64u, 2u>(tg_0, w1, tg_1, DP, HP, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_h) {\n"
        "                    float4 tb = fma(wt_v, t_s, b1_v);\n"
        "                    float4 h0 = *(threadgroup const float4 *)(tg_1 + m0 * 64u + c0) + tb;\n"
        "                    float4 h1 = *(threadgroup const float4 *)(tg_1 + m1 * 64u + c0) + tb;\n"
        "                    *(threadgroup float4 *)(tg_1 + m0 * 64u + c0) = float4(ode_tanh(h0.x), ode_tanh(h0.y), ode_tanh(h0.z), ode_tanh(h0.w));\n"
        "                    *(threadgroup float4 *)(tg_1 + m1 * 64u + c0) = float4(ode_tanh(h1.x), ode_tanh(h1.y), ode_tanh(h1.z), ode_tanh(h1.w));\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_2x2_nt<64u, 2u>(tg_1, w2, tg_0, HP, DP, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_d) {\n"
        "                    fp0 = *(threadgroup const float4 *)(tg_0 + m0 * 64u + c0) + b2_v;\n"
        "                    fp1 = *(threadgroup const float4 *)(tg_0 + m1 * 64u + c0) + b2_v;\n"
        "                    if (w_rk != 0.0f) { za0 = fma(w_rk, fp0, za0); za1 = fma(w_rk, fp1, za1); }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            zc0 += za0; zc1 += za1;\n"
        "        }\n"
        "        float4 ac0 = float4(0.0f), ac1 = float4(0.0f);\n"
        "        if (in_d && vm0) {\n"
        "            if (!all(isfinite(zc0))) record_err(err_buf, 1u);\n"
        "            else if (any(fabs(zc0) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "            ulong go = ulong(b0 + m0) * D + c0;\n"
        "            ode_st_p4m(z1_buf, go, zc0, a_d);\n"
        "            float4 diff = zc0 - ode_ld_p4m(tgt_buf, go, a_d);\n"
        "            ac0 = diff * inv_bd;\n"
        "            for (uint u = 0u; u < 4u; u++) loss_acc = df_two_sum(loss_acc, float2(0.5f * diff[u] * diff[u], 0.0f));\n"
        "        }\n"
        "        if (in_d && vm1) {\n"
        "            if (!all(isfinite(zc1))) record_err(err_buf, 1u);\n"
        "            else if (any(fabs(zc1) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "            ulong go = ulong(b0 + m1) * D + c0;\n"
        "            ode_st_p4m(z1_buf, go, zc1, a_d);\n"
        "            float4 diff = zc1 - ode_ld_p4m(tgt_buf, go, a_d);\n"
        "            ac1 = diff * inv_bd;\n"
        "            for (uint u = 0u; u < 4u; u++) loss_acc = df_two_sum(loss_acc, float2(0.5f * diff[u] * diff[u], 0.0f));\n"
        "        }\n"
        "        float4 ap0 = float4(0.0f), ap1 = float4(0.0f);\n"
        "        for (int st = int(N) - 1; st >= 0; st--) {\n"
        "            float t_hi  = fma(float(st + 1), dt, P.t0);\n"
        "            float t_mid = fma(float(st) + 0.5f, dt, P.t0);\n"
        "            float t_lo  = fma(float(st), dt, P.t0);\n"
        "            float4 za0 = float4(0.0f), za1 = float4(0.0f);\n"
        "            float4 aa0 = float4(0.0f), aa1 = float4(0.0f);\n"
        "            for (uint s = 0u; s < n_stg; s++) {\n"
        "                float t_s = (s == 0u) ? t_hi : ((s == 3u) ? t_lo : t_mid);\n"
        "                float cs  = (s == 0u) ? 0.0f : ((s == 3u) ? h_bwd : 0.5f * h_bwd);\n"
        "                float mult = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? 1.0f : 2.0f)\n"
        "                                              : ((s == 1u) ? 1.0f : 0.0f);\n"
        "                float w_rk = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? (h_bwd / 6.0f) : (h_bwd / 3.0f))\n"
        "                                              : ((s == 1u) ? h_bwd : 0.0f);\n"
        "                float a_sc = (mult == 2.0f) ? 2.0f : 1.0f;\n"
        "                float inv_as = (mult == 2.0f) ? 0.5f : 1.0f;\n"
        "                float4 zs0 = (s == 0u) ? zc0 : fma(cs, fp0, zc0);\n"
        "                float4 zs1 = (s == 0u) ? zc1 : fma(cs, fp1, zc1);\n"
        "                *(threadgroup float4 *)(tg_0 + m0 * 64u + c0) = (in_d && vm0) ? zs0 : float4(0.0f);\n"
        "                *(threadgroup float4 *)(tg_0 + m1 * 64u + c0) = (in_d && vm1) ? zs1 : float4(0.0f);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_2x2_nt<64u, 2u>(tg_0, w1, tg_1, DP, HP, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_h) {\n"
        "                    float4 tb = fma(wt_v, t_s, b1_v);\n"
        "                    float4 h0 = *(threadgroup const float4 *)(tg_1 + m0 * 64u + c0) + tb;\n"
        "                    float4 h1 = *(threadgroup const float4 *)(tg_1 + m1 * 64u + c0) + tb;\n"
        "                    *(threadgroup float4 *)(tg_1 + m0 * 64u + c0) = vm0 ? float4(ode_tanh(h0.x), ode_tanh(h0.y), ode_tanh(h0.z), ode_tanh(h0.w)) : float4(0.0f);\n"
        "                    *(threadgroup float4 *)(tg_1 + m1 * 64u + c0) = vm1 ? float4(ode_tanh(h1.x), ode_tanh(h1.y), ode_tanh(h1.z), ode_tanh(h1.w)) : float4(0.0f);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_2x2_nt<64u, 2u>(tg_1, w2, tg_0, HP, DP, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_d) {\n"
        "                    fp0 = *(threadgroup const float4 *)(tg_0 + m0 * 64u + c0) + b2_v;\n"
        "                    fp1 = *(threadgroup const float4 *)(tg_0 + m1 * 64u + c0) + b2_v;\n"
        "                    if (w_rk != 0.0f) { za0 = fma(w_rk, fp0, za0); za1 = fma(w_rk, fp1, za1); }\n"
        "                    float4 as0 = (s == 0u) ? ac0 : fma(cs, ap0, ac0);\n"
        "                    float4 as1 = (s == 0u) ? ac1 : fma(cs, ap1, ac1);\n"
        "                    *(threadgroup float4 *)(tg_0 + m0 * 64u + c0) = vm0 ? (a_sc * as0) : float4(0.0f);\n"
        "                    *(threadgroup float4 *)(tg_0 + m1 * 64u + c0) = vm1 ? (a_sc * as1) : float4(0.0f);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float4 dh0 = float4(0.0f), dh1 = float4(0.0f);\n"
        "                if (in_h) {\n"
        "                    float4 hv0 = *(threadgroup const float4 *)(tg_1 + m0 * 64u + c0);\n"
        "                    float4 hv1 = *(threadgroup const float4 *)(tg_1 + m1 * 64u + c0);\n"
        "                    dh0 = vm0 ? ((1.0f - hv0 * hv0) * inv_as) : float4(0.0f);\n"
        "                    dh1 = vm1 ? ((1.0f - hv1 * hv1) * inv_as) : float4(0.0f);\n"
        "                }\n"
        "                if (mult != 0.0f) {\n"
        "                    SGM_DW_4x2(tg_0, tg_1, 64u, D, H, d2_00, d2_01, d2_10, d2_11, d2_20, d2_21, d2_30, d2_31);\n"
        "                    if (lid < D) {\n"
        "                        float s_a = 0.0f;\n"
        "                        for (uint m = 0u; m < valid_m; m++) s_a += tg_0[m * 64u + lid];\n"
        "                        db2_acc += s_a;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_2x2_nn<64u, 2u>(tg_0, w2, tg_1, DP, HP, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_h) {\n"
        "                    *(threadgroup float4 *)(tg_1 + m0 * 64u + c0) = *(threadgroup const float4 *)(tg_1 + m0 * 64u + c0) * dh0;\n"
        "                    *(threadgroup float4 *)(tg_1 + m1 * 64u + c0) = *(threadgroup const float4 *)(tg_1 + m1 * 64u + c0) * dh1;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_2x2_nn<64u, 2u>(tg_1, w1, tg_0, HP, DP, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_d) {\n"
        "                    ap0 = -(*(threadgroup const float4 *)(tg_0 + m0 * 64u + c0));\n"
        "                    ap1 = -(*(threadgroup const float4 *)(tg_0 + m1 * 64u + c0));\n"
        "                    if (w_rk != 0.0f) { aa0 = fma(w_rk, ap0, aa0); aa1 = fma(w_rk, ap1, aa1); }\n"
        "                    *(threadgroup float4 *)(tg_0 + m0 * 64u + c0) = vm0 ? (a_sc * zs0) : float4(0.0f);\n"
        "                    *(threadgroup float4 *)(tg_0 + m1 * 64u + c0) = vm1 ? (a_sc * zs1) : float4(0.0f);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (mult != 0.0f) {\n"
        "                    SGM_DW_4x2(tg_1, tg_0, 64u, H, D, d1_00, d1_01, d1_10, d1_11, d1_20, d1_21, d1_30, d1_31);\n"
        "                    if (lid < H) {\n"
        "                        float s_u = 0.0f;\n"
        "                        for (uint m = 0u; m < valid_m; m++) s_u += tg_1[m * 64u + lid];\n"
        "                        db1_acc = fma(mult, s_u, db1_acc);\n"
        "                        dwt_acc = fma(mult * t_s, s_u, dwt_acc);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            zc0 += za0; zc1 += za1;\n"
        "            ac0 += aa0; ac1 += aa1;\n"
        "        }\n"
        "        if (in_d && vm0) {\n"
        "            if (!all(isfinite(ac0))) record_err(err_buf, 1u);\n"
        "            if (P.has_dz0) ode_st_p4m(dz0_buf, ulong(b0 + m0) * D + c0, ac0, a_d);\n"
        "        }\n"
        "        if (in_d && vm1) {\n"
        "            if (!all(isfinite(ac1))) record_err(err_buf, 1u);\n"
        "            if (P.has_dz0) ode_st_p4m(dz0_buf, ulong(b0 + m1) * D + c0, ac1, a_d);\n"
        "        }\n"
        "    }\n"
        "    const float base_w = (P.scheme == 0u) ? (dt / 6.0f) : dt;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_store(d1_00, tg_buf + (dw_m + 0u)  * 64u + (dw_n + 0u), 64u);\n"
        "    simdgroup_store(d1_01, tg_buf + (dw_m + 0u)  * 64u + (dw_n + 8u), 64u);\n"
        "    simdgroup_store(d1_10, tg_buf + (dw_m + 8u)  * 64u + (dw_n + 0u), 64u);\n"
        "    simdgroup_store(d1_11, tg_buf + (dw_m + 8u)  * 64u + (dw_n + 8u), 64u);\n"
        "    simdgroup_store(d1_20, tg_buf + (dw_m + 16u) * 64u + (dw_n + 0u), 64u);\n"
        "    simdgroup_store(d1_21, tg_buf + (dw_m + 16u) * 64u + (dw_n + 8u), 64u);\n"
        "    simdgroup_store(d1_30, tg_buf + (dw_m + 24u) * 64u + (dw_n + 0u), 64u);\n"
        "    simdgroup_store(d1_31, tg_buf + (dw_m + 24u) * 64u + (dw_n + 8u), 64u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint e = lid; e < H * D; e += 256u) {\n"
        "        uint rr = e / D, cc = e % D;\n"
        "        dw1[e] = float2(tg_buf[rr * 64u + cc] * base_w, 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_store(d2_00, tg_buf + (dw_m + 0u)  * 64u + (dw_n + 0u), 64u);\n"
        "    simdgroup_store(d2_01, tg_buf + (dw_m + 0u)  * 64u + (dw_n + 8u), 64u);\n"
        "    simdgroup_store(d2_10, tg_buf + (dw_m + 8u)  * 64u + (dw_n + 0u), 64u);\n"
        "    simdgroup_store(d2_11, tg_buf + (dw_m + 8u)  * 64u + (dw_n + 8u), 64u);\n"
        "    simdgroup_store(d2_20, tg_buf + (dw_m + 16u) * 64u + (dw_n + 0u), 64u);\n"
        "    simdgroup_store(d2_21, tg_buf + (dw_m + 16u) * 64u + (dw_n + 8u), 64u);\n"
        "    simdgroup_store(d2_30, tg_buf + (dw_m + 24u) * 64u + (dw_n + 0u), 64u);\n"
        "    simdgroup_store(d2_31, tg_buf + (dw_m + 24u) * 64u + (dw_n + 8u), 64u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint e = lid; e < D * H; e += 256u) {\n"
        "        uint rr = e / H, cc = e % H;\n"
        "        dw2[e] = float2(tg_buf[rr * 64u + cc] * base_w, 0.0f);\n"
        "    }\n"
        "    if (lid < H) {\n"
        "        db1[lid] = float2(db1_acc * base_w, 0.0f);\n"
        "        dwt[lid] = float2(dwt_acc * base_w, 0.0f);\n"
        "    }\n"
        "    if (lid < D) db2[lid] = float2(db2_acc * base_w, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float2 *tg_l = (threadgroup float2 *)tg_buf;\n"
        "    if (lid < 8u) tg_l[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 sl = simd_two_sum(loss_acc);\n"
        "    if (sgl == 0u) tg_l[sgid] = sl;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f, 0.0f);\n"
        "        for (uint q = 0u; q < 8u; q++) tot = df_two_sum(tot, tg_l[q]);\n"
        "        part_loss[tgid] = tot;\n"
        "    }\n"
        "}\n"
        "// Zero-padded copies of w1 ([H][D]) and w2 ([D][H]) with row lengths rounded up\n"
        "// to a multiple of 8, so the 8x8 simdgroup loads in sgm64 never cross a row. The\n"
        "// pad lanes are zeros and contribute exactly 0.0f to every accumulation.\n"
        "kernel void ode_adjoint_padw_f32(device const float *w_buf [[buffer(0)]],\n"
        "    device float *wp_buf [[buffer(1)]], constant AdjP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const uint D = P.dim, H = P.hidden_dim, DP = P.d_pad, HP = P.h_pad;\n"
        "    const uint n1 = HP * DP, n2 = DP * HP;\n"
        "    const ulong w2_off = ulong(H) * D + 2ul * ulong(H);\n"
        "    for (uint i = gid; i < n1; i += 256u) {\n"
        "        const uint r = i / DP, c = i - r * DP;\n"
        "        wp_buf[i] = (r < H && c < D) ? w_buf[ulong(r) * D + c] : 0.0f;\n"
        "    }\n"
        "    for (uint i = gid; i < n2; i += 256u) {\n"
        "        const uint r = i / HP, c = i - r * HP;\n"
        "        wp_buf[n1 + i] = (r < D && c < H) ? w_buf[w2_off + ulong(r) * H + c] : 0.0f;\n"
        "    }\n"
        "}\n"
        "// D,H <= 128 (multiple of 8): BM=32, NT=128 (4 SGs, 1x4), ALL 8 GEMMs are 4x4 (32x32) MMA, ~56 regs/thread!\n"
        "#define S44_DEV_LOAD(SRC, RM, CN, P) do { \\\n"
        "    simdgroup_load(P##00, (SRC) + ((RM) + 0u)  * 128u + ((CN) + 0u),  128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##01, (SRC) + ((RM) + 0u)  * 128u + ((CN) + 8u),  128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##02, (SRC) + ((RM) + 0u)  * 128u + ((CN) + 16u), 128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##03, (SRC) + ((RM) + 0u)  * 128u + ((CN) + 24u), 128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##10, (SRC) + ((RM) + 8u)  * 128u + ((CN) + 0u),  128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##11, (SRC) + ((RM) + 8u)  * 128u + ((CN) + 8u),  128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##12, (SRC) + ((RM) + 8u)  * 128u + ((CN) + 16u), 128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##13, (SRC) + ((RM) + 8u)  * 128u + ((CN) + 24u), 128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##20, (SRC) + ((RM) + 16u) * 128u + ((CN) + 0u),  128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##21, (SRC) + ((RM) + 16u) * 128u + ((CN) + 8u),  128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##22, (SRC) + ((RM) + 16u) * 128u + ((CN) + 16u), 128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##23, (SRC) + ((RM) + 16u) * 128u + ((CN) + 24u), 128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##30, (SRC) + ((RM) + 24u) * 128u + ((CN) + 0u),  128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##31, (SRC) + ((RM) + 24u) * 128u + ((CN) + 8u),  128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##32, (SRC) + ((RM) + 24u) * 128u + ((CN) + 16u), 128u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(P##33, (SRC) + ((RM) + 24u) * 128u + ((CN) + 24u), 128u, ulong2(0, 0), false); \\\n"
        "} while (0)\n"
        "kernel void ode_adjoint_sgm128_f32(\n"
        "    device const float *z0_buf [[buffer(0)]], device const float *tgt_buf [[buffer(1)]],\n"
        "    device const float *w_buf [[buffer(2)]], device float *z1_buf [[buffer(3)]],\n"
        "    device float *dz0_buf [[buffer(4)]], device float2 *part_dw [[buffer(5)]],\n"
        "    device float2 *part_loss [[buffer(6)]], device atomic_uint *err_buf [[buffer(7)]],\n"
        "    device float4 *work_buf [[buffer(8)]], constant AdjP &P [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float4 tg_vec[2048];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    threadgroup float *tg_0 = tg_buf;\n"
        "    threadgroup float *tg_1 = tg_buf + 4096u;\n"
        "    const uint D = P.dim, H = P.hidden_dim, N = P.n_steps, np = P.n_params;\n"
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
        "    // Per-TG L2-hot state (7*1024 float4) + L2 dW1/dW2 accumulators (2*4096 float4)\n"
        "    device float4 *mw = work_buf + ulong(tgid) * 15360ul;\n"
        "    device float4 *w_zc = mw + 0u,    *w_za = mw + 1024u, *w_fp = mw + 2048u;\n"
        "    device float4 *w_zs = mw + 3072u, *w_ac = mw + 4096u, *w_aa = mw + 5120u;\n"
        "    device float4 *w_ap = mw + 6144u;\n"
        "    device float *dw1_l2 = (device float *)(mw + 7168u);\n"
        "    device float *dw2_l2 = (device float *)(mw + 11264u);\n"
        "    for (uint i = lid; i < 8192u; i += 128u) mw[7168u + i] = float4(0.0f);\n"
        "    for (uint i = lid; i < np; i += 128u) {\n"
        "        float wi = w_buf[i];\n"
        "        if (!isfinite(wi)) record_err(err_buf, 1u);\n"
        "        else if (fabs(wi) > ODE_MAX_PARAM_VAL) record_err(err_buf, 2u);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    float db1_acc = 0.0f, dwt_acc = 0.0f, db2_acc = 0.0f;\n"
        "    float2 loss_acc = float2(0.0f, 0.0f);\n"
        "    const uint r0 = lid >> 5, c0 = (lid & 31u) * 4u;\n"
        "    const bool in_d = (c0 < D), in_h = (c0 < H);\n"
        "    const float4 b2_v = in_d ? ode_ld_p4(b2, c0) : float4(0.0f);\n"
        "    const float4 wt_v = in_h ? ode_ld_p4(wt, c0) : float4(0.0f);\n"
        "    const float4 b1_v = in_h ? ode_ld_p4(b1, c0) : float4(0.0f);\n"
        "    const uint dw_n = sgid * 32u;\n"
        "    const uint n_tiles = (P.b_count + 31u) / 32u;\n"
        "    const uint n_stg = (P.scheme == 0u) ? 4u : 2u;\n"
        "    for (uint tile = tgid; tile < n_tiles; tile += P.n_tgs) {\n"
        "        const uint b0 = P.b_start + tile * 32u;\n"
        "        const uint valid_m = min(32u, P.b_start + P.b_count - b0);\n"
        "        for (uint it = 0u; it < 8u; it++) {\n"
        "            uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "            float4 zv = float4(0.0f);\n"
        "            if (in_d && m < valid_m) {\n"
        "                ulong go = ulong(b0 + m) * D + c0;\n"
        "                zv = ode_ld_p4(z0_buf, go);\n"
        "                float4 tv = ode_ld_p4(tgt_buf, go);\n"
        "                if (!all(isfinite(zv)) || !all(isfinite(tv))) record_err(err_buf, 1u);\n"
        "                else if (any(fabs(zv) > ODE_MAX_STATE_VAL) || any(fabs(tv) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "            }\n"
        "            w_zc[wi] = zv;\n"
        "        }\n"
        "        for (uint st = 0u; st < N; st++) {\n"
        "            float t_base = fma(float(st), dt, P.t0);\n"
        "            for (uint it = 0u; it < 8u; it++) w_za[it * 128u + lid] = float4(0.0f);\n"
        "            for (uint s = 0u; s < n_stg; s++) {\n"
        "                float t_s = (s == 0u) ? t_base : ((s == 3u) ? (t_base + dt) : (t_base + 0.5f * dt));\n"
        "                float cs  = (s == 0u) ? 0.0f : ((s == 3u) ? dt : 0.5f * dt);\n"
        "                float w_rk = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? (dt / 6.0f) : (dt / 3.0f))\n"
        "                                              : ((s == 1u) ? dt : 0.0f);\n"
        "                for (uint it = 0u; it < 8u; it++) {\n"
        "                    uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "                    float4 zs = (s == 0u) ? w_zc[wi] : fma(cs, w_fp[wi], w_zc[wi]);\n"
        "                    *(threadgroup float4 *)(tg_0 + m * 128u + c0) = in_d ? zs : float4(0.0f);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_4x4_nt<128u, false>(tg_0, w1, tg_1, D, H, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_h) {\n"
        "                    float4 tb = fma(wt_v, t_s, b1_v);\n"
        "                    for (uint it = 0u; it < 8u; it++) {\n"
        "                        uint m = r0 + it * 4u;\n"
        "                        float4 hv = *(threadgroup const float4 *)(tg_1 + m * 128u + c0) + tb;\n"
        "                        *(threadgroup float4 *)(tg_1 + m * 128u + c0) = float4(ode_tanh(hv.x), ode_tanh(hv.y), ode_tanh(hv.z), ode_tanh(hv.w));\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_4x4_nt<128u, false>(tg_1, w2, tg_0, H, D, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_d) {\n"
        "                    for (uint it = 0u; it < 8u; it++) {\n"
        "                        uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "                        float4 fz = *(threadgroup const float4 *)(tg_0 + m * 128u + c0) + b2_v;\n"
        "                        w_fp[wi] = fz;\n"
        "                        if (w_rk != 0.0f) w_za[wi] = fma(w_rk, fz, w_za[wi]);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint it = 0u; it < 8u; it++) { uint wi = it * 128u + lid; w_zc[wi] += w_za[wi]; }\n"
        "        }\n"
        "        for (uint it = 0u; it < 8u; it++) {\n"
        "            uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "            float4 av = float4(0.0f);\n"
        "            if (in_d && m < valid_m) {\n"
        "                float4 zf = w_zc[wi];\n"
        "                if (!all(isfinite(zf))) record_err(err_buf, 1u);\n"
        "                else if (any(fabs(zf) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "                ulong go = ulong(b0 + m) * D + c0;\n"
        "                ode_st_p4(z1_buf, go, zf);\n"
        "                float4 diff = zf - ode_ld_p4(tgt_buf, go);\n"
        "                av = diff * inv_bd;\n"
        "                for (uint u = 0u; u < 4u; u++) loss_acc = df_two_sum(loss_acc, float2(0.5f * diff[u] * diff[u], 0.0f));\n"
        "            }\n"
        "            w_ac[wi] = av;\n"
        "        }\n"
        "        for (int st = int(N) - 1; st >= 0; st--) {\n"
        "            float t_hi  = fma(float(st + 1), dt, P.t0);\n"
        "            float t_mid = fma(float(st) + 0.5f, dt, P.t0);\n"
        "            float t_lo  = fma(float(st), dt, P.t0);\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint wi = it * 128u + lid;\n"
        "                w_za[wi] = float4(0.0f); w_aa[wi] = float4(0.0f);\n"
        "            }\n"
        "            for (uint s = 0u; s < n_stg; s++) {\n"
        "                float t_s = (s == 0u) ? t_hi : ((s == 3u) ? t_lo : t_mid);\n"
        "                float cs  = (s == 0u) ? 0.0f : ((s == 3u) ? h_bwd : 0.5f * h_bwd);\n"
        "                float mult = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? 1.0f : 2.0f)\n"
        "                                              : ((s == 1u) ? 1.0f : 0.0f);\n"
        "                float w_rk = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? (h_bwd / 6.0f) : (h_bwd / 3.0f))\n"
        "                                              : ((s == 1u) ? h_bwd : 0.0f);\n"
        "                float a_sc = (mult == 2.0f) ? 2.0f : 1.0f;\n"
        "                float inv_as = (mult == 2.0f) ? 0.5f : 1.0f;\n"
        "                for (uint it = 0u; it < 8u; it++) {\n"
        "                    uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "                    float4 zs = (s == 0u) ? w_zc[wi] : fma(cs, w_fp[wi], w_zc[wi]);\n"
        "                    w_zs[wi] = zs;\n"
        "                    *(threadgroup float4 *)(tg_0 + m * 128u + c0) = (in_d && m < valid_m) ? zs : float4(0.0f);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_4x4_nt<128u, false>(tg_0, w1, tg_1, D, H, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_h) {\n"
        "                    float4 tb = fma(wt_v, t_s, b1_v);\n"
        "                    for (uint it = 0u; it < 8u; it++) {\n"
        "                        uint m = r0 + it * 4u;\n"
        "                        float4 hv = *(threadgroup const float4 *)(tg_1 + m * 128u + c0) + tb;\n"
        "                        *(threadgroup float4 *)(tg_1 + m * 128u + c0) = (m < valid_m) ? float4(ode_tanh(hv.x), ode_tanh(hv.y), ode_tanh(hv.z), ode_tanh(hv.w)) : float4(0.0f);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_4x4_nt<128u, false>(tg_1, w2, tg_0, H, D, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_d) {\n"
        "                    for (uint it = 0u; it < 8u; it++) {\n"
        "                        uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "                        float4 fz = *(threadgroup const float4 *)(tg_0 + m * 128u + c0) + b2_v;\n"
        "                        w_fp[wi] = fz;\n"
        "                        if (w_rk != 0.0f) w_za[wi] = fma(w_rk, fz, w_za[wi]);\n"
        "                        float4 as = (s == 0u) ? w_ac[wi] : fma(cs, w_ap[wi], w_ac[wi]);\n"
        "                        *(threadgroup float4 *)(tg_0 + m * 128u + c0) = (m < valid_m) ? (a_sc * as) : float4(0.0f);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_h) {\n"
        "                    for (uint it = 0u; it < 8u; it++) {\n"
        "                        uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "                        float4 hv = *(threadgroup const float4 *)(tg_1 + m * 128u + c0);\n"
        "                        w_ap[wi] = (m < valid_m) ? ((1.0f - hv * hv) * inv_as) : float4(0.0f);\n"
        "                    }\n"
        "                }\n"
        "                if (mult != 0.0f) {\n"
        "                    if (dw_n < H) {\n"
        "                        const uint N_LIM = 128u;\n"
        "                        for (uint mb = 0u; mb < D; mb += 32u) {\n"
        "                            S44_DECL(t)\n"
        "                            S44_DEV_LOAD(dw2_l2, mb, dw_n, t);\n"
        "                            S44_DW_ACCUM(tg_0, tg_1, 128u, 32u, mb, dw_n, D, H, t);\n"
        "                            S44_STORE(dw2_l2, 128u, mb, dw_n, t);\n"
        "                        }\n"
        "                    }\n"
        "                    if (lid < D) {\n"
        "                        float s_a = 0.0f;\n"
        "                        for (uint m = 0u; m < valid_m; m++) s_a += tg_0[m * 128u + lid];\n"
        "                        db2_acc += s_a;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_4x4_nn<128u, false>(tg_0, w2, tg_1, D, H, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_h) {\n"
        "                    for (uint it = 0u; it < 8u; it++) {\n"
        "                        uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "                        *(threadgroup float4 *)(tg_1 + m * 128u + c0) = *(threadgroup const float4 *)(tg_1 + m * 128u + c0) * w_ap[wi];\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_4x4_nn<128u, false>(tg_1, w1, tg_0, H, D, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (in_d) {\n"
        "                    for (uint it = 0u; it < 8u; it++) {\n"
        "                        uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "                        float4 fa = -(*(threadgroup const float4 *)(tg_0 + m * 128u + c0));\n"
        "                        w_ap[wi] = fa;\n"
        "                        if (w_rk != 0.0f) w_aa[wi] = fma(w_rk, fa, w_aa[wi]);\n"
        "                        *(threadgroup float4 *)(tg_0 + m * 128u + c0) = (m < valid_m) ? (a_sc * w_zs[wi]) : float4(0.0f);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (mult != 0.0f) {\n"
        "                    if (dw_n < D) {\n"
        "                        const uint N_LIM = 128u;\n"
        "                        for (uint mb = 0u; mb < H; mb += 32u) {\n"
        "                            S44_DECL(t)\n"
        "                            S44_DEV_LOAD(dw1_l2, mb, dw_n, t);\n"
        "                            S44_DW_ACCUM(tg_1, tg_0, 128u, 32u, mb, dw_n, H, D, t);\n"
        "                            S44_STORE(dw1_l2, 128u, mb, dw_n, t);\n"
        "                        }\n"
        "                    }\n"
        "                    if (lid < H) {\n"
        "                        float s_u = 0.0f;\n"
        "                        for (uint m = 0u; m < valid_m; m++) s_u += tg_1[m * 128u + lid];\n"
        "                        db1_acc = fma(mult, s_u, db1_acc);\n"
        "                        dwt_acc = fma(mult * t_s, s_u, dwt_acc);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint wi = it * 128u + lid;\n"
        "                w_zc[wi] += w_za[wi]; w_ac[wi] += w_aa[wi];\n"
        "            }\n"
        "        }\n"
        "        for (uint it = 0u; it < 8u; it++) {\n"
        "            uint m = r0 + it * 4u, wi = it * 128u + lid;\n"
        "            if (in_d && m < valid_m) {\n"
        "                float4 af = w_ac[wi];\n"
        "                if (!all(isfinite(af))) record_err(err_buf, 1u);\n"
        "                if (P.has_dz0) ode_st_p4(dz0_buf, ulong(b0 + m) * D + c0, af);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    const float base_w = (P.scheme == 0u) ? (dt / 6.0f) : dt;\n"
        "    for (uint e = lid; e < H * D; e += 128u) {\n"
        "        uint rr = e / D, cc = e % D;\n"
        "        dw1[e] = float2(dw1_l2[rr * 128u + cc] * base_w, 0.0f);\n"
        "    }\n"
        "    for (uint e = lid; e < D * H; e += 128u) {\n"
        "        uint rr = e / H, cc = e % H;\n"
        "        dw2[e] = float2(dw2_l2[rr * 128u + cc] * base_w, 0.0f);\n"
        "    }\n"
        "    if (lid < H) {\n"
        "        db1[lid] = float2(db1_acc * base_w, 0.0f);\n"
        "        dwt[lid] = float2(dwt_acc * base_w, 0.0f);\n"
        "    }\n"
        "    if (lid < D) db2[lid] = float2(db2_acc * base_w, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float2 *tg_l = (threadgroup float2 *)tg_buf;\n"
        "    if (lid < 4u) tg_l[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 sl = simd_two_sum(loss_acc);\n"
        "    if (sgl == 0u) tg_l[sgid] = sl;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f, 0.0f);\n"
        "        for (uint q = 0u; q < 4u; q++) tot = df_two_sum(tot, tg_l[q]);\n"
        "        part_loss[tgid] = tot;\n"
        "    }\n"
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
        "// ---- Fixed-Slot 4x4-MMA 2-Stage-Batched-dW L2-Hot Adjoint Kernels (16 KiB TG -> 2 TGs/core) ----\n"
        "static inline float4 ode_ld_p4b(device const float *p, uint row, uint rows,\n"
        "                                uint col, uint cols, uint ld) {\n"
        "    if (row >= rows || col >= cols) return float4(0.0f);\n"
        "    device const float *r = p + ulong(row) * ld + col;\n"
        "    if (col + 4u <= cols) {\n"
        "        packed_float4 v = *(device const packed_float4 *)r;\n"
        "        return float4(v.x, v.y, v.z, v.w);\n"
        "    }\n"
        "    float4 o = float4(0.0f);\n"
        "    for (uint e = 0u; e < 4u; e++) if (col + e < cols) o[e] = r[e];\n"
        "    return o;\n"
        "}\n"
        "static inline void ode_st_p4b(device float *p, uint row, uint col, uint cols,\n"
        "                              uint ld, float4 v) {\n"
        "    device float *r = p + ulong(row) * ld + col;\n"
        "    if (col + 4u <= cols) {\n"
        "        *(device packed_float4 *)r = packed_float4(v.x, v.y, v.z, v.w);\n"
        "        return;\n"
        "    }\n"
        "    for (uint e = 0u; e < 4u; e++) if (col + e < cols) r[e] = v[e];\n"
        "}\n"
        "#define ADJ_STEP_NT(KK) do { \\\n"
        "    simdgroup_float8x8 a0, a1, a2, a3, b0, b1; \\\n"
        "    simdgroup_load(a0, tg_A + (sg_m + 0u)  * 32u + (KK), 32u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a1, tg_A + (sg_m + 8u)  * 32u + (KK), 32u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a2, tg_A + (sg_m + 16u) * 32u + (KK), 32u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a3, tg_A + (sg_m + 24u) * 32u + (KK), 32u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(b0, tg_B + (sg_n + 0u)  * 32u + (KK), 32u, ulong2(0, 0), true); \\\n"
        "    simdgroup_load(b1, tg_B + (sg_n + 8u)  * 32u + (KK), 32u, ulong2(0, 0), true); \\\n"
        "    S44_COL(b0, s00, s10, s20, s30); \\\n"
        "    simdgroup_load(b0, tg_B + (sg_n + 16u) * 32u + (KK), 32u, ulong2(0, 0), true); \\\n"
        "    S44_COL(b1, s01, s11, s21, s31); \\\n"
        "    simdgroup_load(b1, tg_B + (sg_n + 24u) * 32u + (KK), 32u, ulong2(0, 0), true); \\\n"
        "    S44_COL(b0, s02, s12, s22, s32); \\\n"
        "    S44_COL(b1, s03, s13, s23, s33); \\\n"
        "} while (0)\n"
        "#define ADJ_STEP_NN(KK) do { \\\n"
        "    simdgroup_float8x8 a0, a1, a2, a3, b0, b1; \\\n"
        "    simdgroup_load(a0, tg_A + (sg_m + 0u)  * 32u + (KK), 32u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a1, tg_A + (sg_m + 8u)  * 32u + (KK), 32u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a2, tg_A + (sg_m + 16u) * 32u + (KK), 32u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a3, tg_A + (sg_m + 24u) * 32u + (KK), 32u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(b0, tg_B + (KK) * 64u + (sg_n + 0u),  64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(b1, tg_B + (KK) * 64u + (sg_n + 8u),  64u, ulong2(0, 0), false); \\\n"
        "    S44_COL(b0, s00, s10, s20, s30); \\\n"
        "    simdgroup_load(b0, tg_B + (KK) * 64u + (sg_n + 16u), 64u, ulong2(0, 0), false); \\\n"
        "    S44_COL(b1, s01, s11, s21, s31); \\\n"
        "    simdgroup_load(b1, tg_B + (KK) * 64u + (sg_n + 24u), 64u, ulong2(0, 0), false); \\\n"
        "    S44_COL(b0, s02, s12, s22, s32); \\\n"
        "    S44_COL(b1, s03, s13, s23, s33); \\\n"
        "} while (0)\n"
        "#define ADJ_STEP_TN(KK) do { \\\n"
        "    simdgroup_float8x8 a0, a1, a2, a3, b0, b1; \\\n"
        "    simdgroup_load(a0, tg_A + (KK) * 64u + (sg_m + 0u),  64u, ulong2(0, 0), true); \\\n"
        "    simdgroup_load(a1, tg_A + (KK) * 64u + (sg_m + 8u),  64u, ulong2(0, 0), true); \\\n"
        "    simdgroup_load(a2, tg_A + (KK) * 64u + (sg_m + 16u), 64u, ulong2(0, 0), true); \\\n"
        "    simdgroup_load(a3, tg_A + (KK) * 64u + (sg_m + 24u), 64u, ulong2(0, 0), true); \\\n"
        "    simdgroup_load(b0, tg_B + (KK) * 64u + (sg_n + 0u),  64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(b1, tg_B + (KK) * 64u + (sg_n + 8u),  64u, ulong2(0, 0), false); \\\n"
        "    S44_COL(b0, s00, s10, s20, s30); \\\n"
        "    simdgroup_load(b0, tg_B + (KK) * 64u + (sg_n + 16u), 64u, ulong2(0, 0), false); \\\n"
        "    S44_COL(b1, s01, s11, s21, s31); \\\n"
        "    simdgroup_load(b1, tg_B + (KK) * 64u + (sg_n + 24u), 64u, ulong2(0, 0), false); \\\n"
        "    S44_COL(b0, s02, s12, s22, s32); \\\n"
        "    S44_COL(b1, s03, s13, s23, s33); \\\n"
        "} while (0)\n"
        "#define ADJ_STEP_NT_D64(W_PTR, LD_W, K0, KK) do { \\\n"
        "    simdgroup_float8x8 a0, a1, a2, a3, b0, b1; \\\n"
        "    simdgroup_load(a0, tg_buf + (sg_m + 0u)  * 64u + (KK), 64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a1, tg_buf + (sg_m + 8u)  * 64u + (KK), 64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a2, tg_buf + (sg_m + 16u) * 64u + (KK), 64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a3, tg_buf + (sg_m + 24u) * 64u + (KK), 64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(b0, (W_PTR) + ulong(n0 + sg_n + 0u)  * (LD_W) + ((K0) + (KK)), (LD_W), ulong2(0, 0), true); \\\n"
        "    simdgroup_load(b1, (W_PTR) + ulong(n0 + sg_n + 8u)  * (LD_W) + ((K0) + (KK)), (LD_W), ulong2(0, 0), true); \\\n"
        "    S44_COL(b0, s00, s10, s20, s30); \\\n"
        "    simdgroup_load(b0, (W_PTR) + ulong(n0 + sg_n + 16u) * (LD_W) + ((K0) + (KK)), (LD_W), ulong2(0, 0), true); \\\n"
        "    S44_COL(b1, s01, s11, s21, s31); \\\n"
        "    simdgroup_load(b1, (W_PTR) + ulong(n0 + sg_n + 24u) * (LD_W) + ((K0) + (KK)), (LD_W), ulong2(0, 0), true); \\\n"
        "    S44_COL(b0, s02, s12, s22, s32); \\\n"
        "    S44_COL(b1, s03, s13, s23, s33); \\\n"
        "} while (0)\n"
        "#define ADJ_STEP_NN_D64(W_PTR, LD_W, K0, KK) do { \\\n"
        "    simdgroup_float8x8 a0, a1, a2, a3, b0, b1; \\\n"
        "    simdgroup_load(a0, tg_buf + (sg_m + 0u)  * 64u + (KK), 64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a1, tg_buf + (sg_m + 8u)  * 64u + (KK), 64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a2, tg_buf + (sg_m + 16u) * 64u + (KK), 64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(a3, tg_buf + (sg_m + 24u) * 64u + (KK), 64u, ulong2(0, 0), false); \\\n"
        "    simdgroup_load(b0, (W_PTR) + ulong((K0) + (KK)) * (LD_W) + (n0 + sg_n + 0u),  (LD_W), ulong2(0, 0), false); \\\n"
        "    simdgroup_load(b1, (W_PTR) + ulong((K0) + (KK)) * (LD_W) + (n0 + sg_n + 8u),  (LD_W), ulong2(0, 0), false); \\\n"
        "    S44_COL(b0, s00, s10, s20, s30); \\\n"
        "    simdgroup_load(b0, (W_PTR) + ulong((K0) + (KK)) * (LD_W) + (n0 + sg_n + 16u), (LD_W), ulong2(0, 0), false); \\\n"
        "    S44_COL(b1, s01, s11, s21, s31); \\\n"
        "    simdgroup_load(b1, (W_PTR) + ulong((K0) + (KK)) * (LD_W) + (n0 + sg_n + 24u), (LD_W), ulong2(0, 0), false); \\\n"
        "    S44_COL(b0, s02, s12, s22, s32); \\\n"
        "    S44_COL(b1, s03, s13, s23, s33); \\\n"
        "} while (0)\n"
        "// Fixed buffer slots 0..8 bound ONCE per encoder: 0=work,1=z0,2=tgt,3=w,4=z1,5=dz0,6=part_dw,7=part_loss,8=err,9=P\n"
        "kernel void ode_adj_mm_z2h_f32(\n"
        "    device float *work [[buffer(0)]], device const float *z0_buf [[buffer(1)]],\n"
        "    device const float *tgt_buf [[buffer(2)]], device const float *w_buf [[buffer(3)]],\n"
        "    device atomic_uint *err_buf [[buffer(8)]], constant AdjStageP &P [[buffer(9)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float4 tg_vec[1024];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    threadgroup float *tg_A = tg_buf;\n"
        "    threadgroup float *tg_B = tg_buf + 2048u;\n"
        "    const uint D = P.dim, H = P.hidden_dim, CB = P.chunk_b;\n"
        "    const ulong sz = ulong(P.stride_z), sh = ulong(P.stride_h);\n"
        "    device float *z_cur  = work;\n"
        "    device float *fz_buf = work + 2ul * sz;\n"
        "    device float *zs_buf = work + (6ul + ulong(P.slot_id)) * sz;\n"
        "    device float *h_buf  = work + 10ul * sz + ulong(P.slot_id) * sh;\n"
        "    const uint bx = tgid.x, by = tgid.y;\n"
        "    const uint m0 = by * 64u, n0 = bx * 64u;\n"
        "    const bool is_init_fwd = (P.stage_flags & 2u) != 0u;\n"
        "    const bool is_bwd      = (P.stage_flags & 16u) != 0u;\n"
        "    const bool check_w     = (P.stage_flags & 128u) != 0u;\n"
        "    if (check_w && bx == 0u && by == 0u) {\n"
        "        for (uint i = lid; i < P.n_params; i += 128u) {\n"
        "            float wi = w_buf[i];\n"
        "            if (!isfinite(wi)) record_err(err_buf, 1u);\n"
        "            else if (fabs(wi) > ODE_MAX_PARAM_VAL) record_err(err_buf, 2u);\n"
        "        }\n"
        "    }\n"
        "    device const float *w1 = w_buf;\n"
        "    device const float *wt = w1 + ulong(H) * D;\n"
        "    device const float *b1 = wt + H;\n"
        "    const uint sg_m = (sgid >> 1) * 32u, sg_n = (sgid & 1u) * 32u;\n"
        "    S44_DECL(s)\n"
        "    const uint er0 = lid >> 4, ec0 = (lid & 15u) * 4u;\n"
        "    if ((D & 63u) == 0u && (H & 63u) == 0u) {\n"
        "        for (uint k0 = 0u; k0 < D; k0 += 64u) {\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint lm = er0 + it * 8u, m = m0 + lm, kc = k0 + ec0;\n"
        "                float4 zv = float4(0.0f);\n"
        "                if (m < CB) {\n"
        "                    if (is_init_fwd) {\n"
        "                        zv = ode_ld_p4b(z0_buf, P.b_start + m, P.b_start + CB, kc, D, D);\n"
        "                        if (bx == 0u) {\n"
        "                            float4 tv = ode_ld_p4b(tgt_buf, P.b_start + m, P.b_start + CB, kc, D, D);\n"
        "                            if (!all(isfinite(zv)) || !all(isfinite(tv))) record_err(err_buf, 1u);\n"
        "                            else if (any(fabs(zv) > ODE_MAX_STATE_VAL) || any(fabs(tv) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "                            ode_st_p4b(z_cur, m, kc, D, D, zv);\n"
        "                        }\n"
        "                    } else {\n"
        "                        float4 zc = ode_ld_p4b(z_cur, m, CB, kc, D, D);\n"
        "                        zv = (P.c_s == 0.0f) ? zc : fma(P.c_s, ode_ld_p4b(fz_buf, m, CB, kc, D, D), zc);\n"
        "                        if (is_bwd && bx == 0u) ode_st_p4b(zs_buf, m, kc, D, D, zv * P.w_scale);\n"
        "                    }\n"
        "                }\n"
        "                *(threadgroup float4 *)(tg_buf + lm * 64u + ec0) = zv;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ADJ_STEP_NT_D64(w1, D, k0, 0u);  ADJ_STEP_NT_D64(w1, D, k0, 8u);\n"
        "            ADJ_STEP_NT_D64(w1, D, k0, 16u); ADJ_STEP_NT_D64(w1, D, k0, 24u);\n"
        "            ADJ_STEP_NT_D64(w1, D, k0, 32u); ADJ_STEP_NT_D64(w1, D, k0, 40u);\n"
        "            ADJ_STEP_NT_D64(w1, D, k0, 48u); ADJ_STEP_NT_D64(w1, D, k0, 56u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        const uint lr0 = lid >> 3, lc0 = (lid & 7u) * 4u;\n"
        "        for (uint k0 = 0u; k0 < D; k0 += 32u) {\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                uint lm = lr0 + it * 16u, m = m0 + lm, kc = k0 + lc0;\n"
        "                float4 zv = float4(0.0f);\n"
        "                if (m < CB && kc < D) {\n"
        "                    if (is_init_fwd) {\n"
        "                        zv = ode_ld_p4b(z0_buf, P.b_start + m, P.b_start + CB, kc, D, D);\n"
        "                        if (bx == 0u) {\n"
        "                            float4 tv = ode_ld_p4b(tgt_buf, P.b_start + m, P.b_start + CB, kc, D, D);\n"
        "                            if (!all(isfinite(zv)) || !all(isfinite(tv))) record_err(err_buf, 1u);\n"
        "                            else if (any(fabs(zv) > ODE_MAX_STATE_VAL) || any(fabs(tv) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "                            ode_st_p4b(z_cur, m, kc, D, D, zv);\n"
        "                        }\n"
        "                    } else {\n"
        "                        float4 zc = ode_ld_p4b(z_cur, m, CB, kc, D, D);\n"
        "                        zv = (P.c_s == 0.0f) ? zc : fma(P.c_s, ode_ld_p4b(fz_buf, m, CB, kc, D, D), zc);\n"
        "                        if (is_bwd && bx == 0u) ode_st_p4b(zs_buf, m, kc, D, D, zv * P.w_scale);\n"
        "                    }\n"
        "                }\n"
        "                *(threadgroup float4 *)(tg_A + lm * 32u + lc0) = zv;\n"
        "            }\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                uint ln = lr0 + it * 16u;\n"
        "                *(threadgroup float4 *)(tg_B + ln * 32u + lc0) = ode_ld_p4b(w1, n0 + ln, H, k0 + lc0, D, D);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ADJ_STEP_NT(0u); ADJ_STEP_NT(8u); ADJ_STEP_NT(16u); ADJ_STEP_NT(24u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    { const uint N_LIM = 64u; S44_STORE(tg_buf, 64u, sg_m, sg_n, s); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint n_col = n0 + ec0;\n"
        "    float4 bias4 = float4(0.0f);\n"
        "    for (uint u = 0u; u < 4u; u++) if (n_col + u < H) bias4[u] = fma(wt[n_col + u], P.t_s, b1[n_col + u]);\n"
        "    for (uint it = 0u; it < 8u; it++) {\n"
        "        uint lm = er0 + it * 8u, m = m0 + lm;\n"
        "        if (m < CB && n_col < H) {\n"
        "            float4 v = *(threadgroup const float4 *)(tg_buf + lm * 64u + ec0) + bias4;\n"
        "            ode_st_p4b(h_buf, m, n_col, H, H, float4(ode_tanh(v.x), ode_tanh(v.y), ode_tanh(v.z), ode_tanh(v.w)));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void ode_adj_mm_h2fz_f32(\n"
        "    device float *work [[buffer(0)]], device const float *tgt_buf [[buffer(2)]],\n"
        "    device const float *w_buf [[buffer(3)]], device float *z1_buf [[buffer(4)]],\n"
        "    device float2 *part_loss [[buffer(7)]], device atomic_uint *err_buf [[buffer(8)]],\n"
        "    constant AdjStageP &P [[buffer(9)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float4 tg_vec[1024];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    threadgroup float *tg_A = tg_buf;\n"
        "    threadgroup float *tg_B = tg_buf + 2048u;\n"
        "    const uint D = P.dim, H = P.hidden_dim, CB = P.chunk_b;\n"
        "    const ulong sz = ulong(P.stride_z), sh = ulong(P.stride_h);\n"
        "    device float *z_cur  = work;\n"
        "    device float *z_acc  = work + 1ul * sz;\n"
        "    device float *fz_buf = work + 2ul * sz;\n"
        "    device float *a_cur  = work + 3ul * sz;\n"
        "    device const float *h_buf = work + 10ul * sz + ulong(P.slot_id) * sh;\n"
        "    const uint bx = tgid.x, by = tgid.y, m0 = by * 64u, n0 = bx * 64u;\n"
        "    device const float *w2 = w_buf + ulong(H) * D + 2ul * H;\n"
        "    device const float *b2 = w2 + ulong(D) * H;\n"
        "    const uint sg_m = (sgid >> 1) * 32u, sg_n = (sgid & 1u) * 32u;\n"
        "    S44_DECL(s)\n"
        "    const uint er0 = lid >> 4, ec0 = (lid & 15u) * 4u;\n"
        "    if ((D & 63u) == 0u && (H & 63u) == 0u) {\n"
        "        for (uint k0 = 0u; k0 < H; k0 += 64u) {\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint lm = er0 + it * 8u;\n"
        "                *(threadgroup float4 *)(tg_buf + lm * 64u + ec0) = ode_ld_p4b(h_buf, m0 + lm, CB, k0 + ec0, H, H);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ADJ_STEP_NT_D64(w2, H, k0, 0u);  ADJ_STEP_NT_D64(w2, H, k0, 8u);\n"
        "            ADJ_STEP_NT_D64(w2, H, k0, 16u); ADJ_STEP_NT_D64(w2, H, k0, 24u);\n"
        "            ADJ_STEP_NT_D64(w2, H, k0, 32u); ADJ_STEP_NT_D64(w2, H, k0, 40u);\n"
        "            ADJ_STEP_NT_D64(w2, H, k0, 48u); ADJ_STEP_NT_D64(w2, H, k0, 56u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        const uint lr0 = lid >> 3, lc0 = (lid & 7u) * 4u;\n"
        "        for (uint k0 = 0u; k0 < H; k0 += 32u) {\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                uint lm = lr0 + it * 16u;\n"
        "                *(threadgroup float4 *)(tg_A + lm * 32u + lc0) = ode_ld_p4b(h_buf, m0 + lm, CB, k0 + lc0, H, H);\n"
        "            }\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                uint ln = lr0 + it * 16u;\n"
        "                *(threadgroup float4 *)(tg_B + ln * 32u + lc0) = ode_ld_p4b(w2, n0 + ln, D, k0 + lc0, H, H);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ADJ_STEP_NT(0u); ADJ_STEP_NT(8u); ADJ_STEP_NT(16u); ADJ_STEP_NT(24u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    { const uint N_LIM = 64u; S44_STORE(tg_buf, 64u, sg_m, sg_n, s); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const bool is_first = (P.stage_flags & 1u) != 0u;\n"
        "    const bool is_last = (P.stage_flags & 4u) != 0u;\n"
        "    const bool is_last_fwd = (P.stage_flags & 8u) != 0u;\n"
        "    const float inv_bd = 1.0f / (float(P.total_batch) * float(D));\n"
        "    float2 loss_t = float2(0.0f, 0.0f);\n"
        "    const uint n_col = n0 + ec0;\n"
        "    float4 b2v = float4(0.0f);\n"
        "    for (uint u = 0u; u < 4u; u++) if (n_col + u < D) b2v[u] = b2[n_col + u];\n"
        "    for (uint it = 0u; it < 8u; it++) {\n"
        "        uint lm = er0 + it * 8u, m = m0 + lm;\n"
        "        if (m < CB && n_col < D) {\n"
        "            float4 fz = *(threadgroup const float4 *)(tg_buf + lm * 64u + ec0) + b2v;\n"
        "            if (!is_last) ode_st_p4b(fz_buf, m, n_col, D, D, fz);\n"
        "            float4 za = is_first ? (P.w_rk * fz) : fma(P.w_rk, fz, ode_ld_p4b(z_acc, m, CB, n_col, D, D));\n"
        "            if (!is_last) ode_st_p4b(z_acc, m, n_col, D, D, za);\n"
        "            else {\n"
        "                float4 zn = ode_ld_p4b(z_cur, m, CB, n_col, D, D) + za;\n"
        "                ode_st_p4b(z_cur, m, n_col, D, D, zn);\n"
        "                if (is_last_fwd) {\n"
        "                    ode_st_p4b(z1_buf, P.b_start + m, n_col, D, D, zn);\n"
        "                    float4 diff = zn - ode_ld_p4b(tgt_buf, P.b_start + m, P.b_start + CB, n_col, D, D);\n"
        "                    ode_st_p4b(a_cur, m, n_col, D, D, diff * inv_bd);\n"
        "                    for (uint u = 0u; u < 4u; u++) if (n_col + u < D) {\n"
        "                        if (!isfinite(zn[u])) record_err(err_buf, 1u);\n"
        "                        else if (fabs(zn[u]) > ODE_MAX_STATE_VAL) record_err(err_buf, 2u);\n"
        "                        loss_t = df_two_sum(loss_t, float2(0.5f * diff[u] * diff[u], 0.0f));\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (is_last_fwd) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup float2 *tg_l = (threadgroup float2 *)tg_buf;\n"
        "        if (lid < 4u) tg_l[lid] = float2(0.0f, 0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 sl = simd_two_sum(loss_t);\n"
        "        if (sgl == 0u) tg_l[sgid] = sl;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float2 tot = float2(0.0f, 0.0f);\n"
        "            for (uint q = 0u; q < 4u; q++) tot = df_two_sum(tot, tg_l[q]);\n"
        "            uint tidx = by * ((D + 63u) / 64u) + bx;\n"
        "            part_loss[tidx] = df_two_sum(part_loss[tidx], tot);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void ode_adj_mm_a2du_f32(\n"
        "    device float *work [[buffer(0)]], device const float *w_buf [[buffer(3)]],\n"
        "    constant AdjStageP &P [[buffer(9)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float4 tg_vec[1024];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    threadgroup float *tg_A = tg_buf;\n"
        "    threadgroup float *tg_B = tg_buf + 2048u;\n"
        "    const uint D = P.dim, H = P.hidden_dim, CB = P.chunk_b;\n"
        "    const ulong sz = ulong(P.stride_z), sh = ulong(P.stride_h);\n"
        "    device const float *a_cur  = work + 3ul * sz;\n"
        "    device const float *fa_buf = work + 5ul * sz;\n"
        "    device float *as_buf       = work + (8ul + ulong(P.slot_id)) * sz;\n"
        "    device const float *h_buf  = work + 10ul * sz + ulong(P.slot_id) * sh;\n"
        "    device float *du_buf       = work + 10ul * sz + (2ul + ulong(P.slot_id)) * sh;\n"
        "    const uint bx = tgid.x, by = tgid.y, m0 = by * 64u, n0 = bx * 64u;\n"
        "    device const float *w2 = w_buf + ulong(H) * D + 2ul * H;\n"
        "    const uint sg_m = (sgid >> 1) * 32u, sg_n = (sgid & 1u) * 32u;\n"
        "    S44_DECL(s)\n"
        "    const uint br0 = lid >> 4, bc0 = (lid & 15u) * 4u;\n"
        "    if ((D & 63u) == 0u && (H & 63u) == 0u) {\n"
        "        for (uint k0 = 0u; k0 < D; k0 += 64u) {\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint lm = br0 + it * 8u, m = m0 + lm, kc = k0 + bc0;\n"
        "                float4 av = float4(0.0f);\n"
        "                if (m < CB) {\n"
        "                    float4 ac = ode_ld_p4b(a_cur, m, CB, kc, D, D);\n"
        "                    av = (P.c_s == 0.0f) ? ac : fma(P.c_s, ode_ld_p4b(fa_buf, m, CB, kc, D, D), ac);\n"
        "                    if (bx == 0u) ode_st_p4b(as_buf, m, kc, D, D, av * P.w_scale);\n"
        "                }\n"
        "                *(threadgroup float4 *)(tg_buf + lm * 64u + bc0) = av;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ADJ_STEP_NN_D64(w2, H, k0, 0u);  ADJ_STEP_NN_D64(w2, H, k0, 8u);\n"
        "            ADJ_STEP_NN_D64(w2, H, k0, 16u); ADJ_STEP_NN_D64(w2, H, k0, 24u);\n"
        "            ADJ_STEP_NN_D64(w2, H, k0, 32u); ADJ_STEP_NN_D64(w2, H, k0, 40u);\n"
        "            ADJ_STEP_NN_D64(w2, H, k0, 48u); ADJ_STEP_NN_D64(w2, H, k0, 56u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        const uint lr0 = lid >> 3, lc0 = (lid & 7u) * 4u;\n"
        "        for (uint k0 = 0u; k0 < D; k0 += 32u) {\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                uint lm = lr0 + it * 16u, m = m0 + lm, kc = k0 + lc0;\n"
        "                float4 av = float4(0.0f);\n"
        "                if (m < CB && kc < D) {\n"
        "                    float4 ac = ode_ld_p4b(a_cur, m, CB, kc, D, D);\n"
        "                    av = (P.c_s == 0.0f) ? ac : fma(P.c_s, ode_ld_p4b(fa_buf, m, CB, kc, D, D), ac);\n"
        "                    if (bx == 0u) ode_st_p4b(as_buf, m, kc, D, D, av * P.w_scale);\n"
        "                }\n"
        "                *(threadgroup float4 *)(tg_A + lm * 32u + lc0) = av;\n"
        "            }\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                uint lk = br0 + it * 8u;\n"
        "                *(threadgroup float4 *)(tg_B + lk * 64u + bc0) = ode_ld_p4b(w2, k0 + lk, D, n0 + bc0, H, H);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ADJ_STEP_NN(0u); ADJ_STEP_NN(8u); ADJ_STEP_NN(16u); ADJ_STEP_NN(24u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    { const uint N_LIM = 64u; S44_STORE(tg_buf, 64u, sg_m, sg_n, s); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint n_col = n0 + bc0;\n"
        "    for (uint it = 0u; it < 8u; it++) {\n"
        "        uint lm = br0 + it * 8u, m = m0 + lm;\n"
        "        if (m < CB && n_col < H) {\n"
        "            float4 hv = ode_ld_p4b(h_buf, m, CB, n_col, H, H);\n"
        "            ode_st_p4b(du_buf, m, n_col, H, H, *(threadgroup const float4 *)(tg_buf + lm * 64u + bc0) * (1.0f - hv * hv));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void ode_adj_mm_du2fa_f32(\n"
        "    device float *work [[buffer(0)]], device const float *w_buf [[buffer(3)]],\n"
        "    device float *dz0_buf [[buffer(5)]], device atomic_uint *err_buf [[buffer(8)]],\n"
        "    constant AdjStageP &P [[buffer(9)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float4 tg_vec[1024];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    threadgroup float *tg_A = tg_buf;\n"
        "    threadgroup float *tg_B = tg_buf + 2048u;\n"
        "    const uint D = P.dim, H = P.hidden_dim, CB = P.chunk_b;\n"
        "    const ulong sz = ulong(P.stride_z), sh = ulong(P.stride_h);\n"
        "    device float *a_cur        = work + 3ul * sz;\n"
        "    device float *a_acc        = work + 4ul * sz;\n"
        "    device float *fa_buf       = work + 5ul * sz;\n"
        "    device const float *du_buf = work + 10ul * sz + (2ul + ulong(P.slot_id)) * sh;\n"
        "    const uint m0 = tgid.y * 64u, n0 = tgid.x * 64u;\n"
        "    const uint sg_m = (sgid >> 1) * 32u, sg_n = (sgid & 1u) * 32u;\n"
        "    S44_DECL(s)\n"
        "    const uint br0 = lid >> 4, bc0 = (lid & 15u) * 4u;\n"
        "    if ((D & 63u) == 0u && (H & 63u) == 0u) {\n"
        "        for (uint k0 = 0u; k0 < H; k0 += 64u) {\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint lm = br0 + it * 8u;\n"
        "                *(threadgroup float4 *)(tg_buf + lm * 64u + bc0) = ode_ld_p4b(du_buf, m0 + lm, CB, k0 + bc0, H, H);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ADJ_STEP_NN_D64(w_buf, D, k0, 0u);  ADJ_STEP_NN_D64(w_buf, D, k0, 8u);\n"
        "            ADJ_STEP_NN_D64(w_buf, D, k0, 16u); ADJ_STEP_NN_D64(w_buf, D, k0, 24u);\n"
        "            ADJ_STEP_NN_D64(w_buf, D, k0, 32u); ADJ_STEP_NN_D64(w_buf, D, k0, 40u);\n"
        "            ADJ_STEP_NN_D64(w_buf, D, k0, 48u); ADJ_STEP_NN_D64(w_buf, D, k0, 56u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        const uint lr0 = lid >> 3, lc0 = (lid & 7u) * 4u;\n"
        "        for (uint k0 = 0u; k0 < H; k0 += 32u) {\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                uint lm = lr0 + it * 16u;\n"
        "                *(threadgroup float4 *)(tg_A + lm * 32u + lc0) = ode_ld_p4b(du_buf, m0 + lm, CB, k0 + lc0, H, H);\n"
        "            }\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                uint lk = br0 + it * 8u;\n"
        "                *(threadgroup float4 *)(tg_B + lk * 64u + bc0) = ode_ld_p4b(w_buf, k0 + lk, H, n0 + bc0, D, D);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ADJ_STEP_NN(0u); ADJ_STEP_NN(8u); ADJ_STEP_NN(16u); ADJ_STEP_NN(24u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    { const uint N_LIM = 64u; S44_STORE(tg_buf, 64u, sg_m, sg_n, s); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const bool is_first = (P.stage_flags & 1u) != 0u;\n"
        "    const bool is_last = (P.stage_flags & 4u) != 0u;\n"
        "    const bool is_last_bwd = (P.stage_flags & 32u) != 0u;\n"
        "    const bool has_dz0 = (P.stage_flags & 64u) != 0u;\n"
        "    const uint n_col = n0 + bc0;\n"
        "    for (uint it = 0u; it < 8u; it++) {\n"
        "        uint lm = br0 + it * 8u, m = m0 + lm;\n"
        "        if (m < CB && n_col < D) {\n"
        "            float4 fa = -(*(threadgroup const float4 *)(tg_buf + lm * 64u + bc0));\n"
        "            if (!is_last) ode_st_p4b(fa_buf, m, n_col, D, D, fa);\n"
        "            float4 aa = is_first ? (P.w_rk * fa) : fma(P.w_rk, fa, ode_ld_p4b(a_acc, m, CB, n_col, D, D));\n"
        "            if (!is_last) ode_st_p4b(a_acc, m, n_col, D, D, aa);\n"
        "            else {\n"
        "                float4 an = ode_ld_p4b(a_cur, m, CB, n_col, D, D) + aa;\n"
        "                ode_st_p4b(a_cur, m, n_col, D, D, an);\n"
        "                if (is_last_bwd) {\n"
        "                    for (uint u = 0u; u < 4u; u++) if (n_col + u < D && !isfinite(an[u])) record_err(err_buf, 1u);\n"
        "                    if (has_dz0) ode_st_p4b(dz0_buf, P.b_start + m, n_col, D, D, an);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void ode_adj_mm_dw_accum_f32(\n"
        "    device const float *work [[buffer(0)]], device float2 *part_dw [[buffer(6)]],\n"
        "    constant AdjStageP &P [[buffer(9)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float4 tg_vec[1024];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    threadgroup float *tg_A = tg_buf;\n"
        "    threadgroup float *tg_B = tg_buf + 2048u;\n"
        "    const uint D = P.dim, H = P.hidden_dim, CB = P.chunk_b, KR = P.dw_k_rows;\n"
        "    const ulong sz = ulong(P.stride_z), sh = ulong(P.stride_h);\n"
        "    const uint which = tgid.z & 1u, sk_id = tgid.z >> 1;\n"
        "    const uint M_out = (which == 0u) ? D : H;\n"
        "    const uint N_out = (which == 0u) ? H : D;\n"
        "    const uint m0 = tgid.y * 64u, n0 = tgid.x * 64u;\n"
        "    if (m0 >= M_out || n0 >= N_out) return;\n"
        "    device const float *A_mat = (which == 0u) ? (work + 8ul * sz) : (work + 10ul * sz + 2ul * sh);\n"
        "    device const float *B_mat = (which == 0u) ? (work + 10ul * sz) : (work + 6ul * sz);\n"
        "    const uint k_beg = (KR * sk_id) / P.sk;\n"
        "    const uint k_end = (KR * (sk_id + 1u)) / P.sk;\n"
        "    const uint sg_m = (sgid >> 1) * 32u, sg_n = (sgid & 1u) * 32u;\n"
        "    S44_DECL(s)\n"
        "    float bias_acc = 0.0f, t_acc = 0.0f;\n"
        "    const uint br0 = lid >> 4, bc0 = (lid & 15u) * 4u;\n"
        "    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {\n"
        "        for (uint it = 0u; it < 4u; it++) {\n"
        "            uint lk = br0 + it * 8u;\n"
        "            *(threadgroup float4 *)(tg_A + lk * 64u + bc0) = ode_ld_p4b(A_mat, k0 + lk, k_end, m0 + bc0, M_out, M_out);\n"
        "        }\n"
        "        for (uint it = 0u; it < 4u; it++) {\n"
        "            uint lk = br0 + it * 8u;\n"
        "            *(threadgroup float4 *)(tg_B + lk * 64u + bc0) = ode_ld_p4b(B_mat, k0 + lk, k_end, n0 + bc0, N_out, N_out);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (n0 == 0u && lid < 64u) {\n"
        "            if (which == 0u) {\n"
        "                for (uint lk = 0u; lk < 32u; lk++) bias_acc += tg_A[lk * 64u + lid];\n"
        "            } else {\n"
        "                for (uint lk = 0u; lk < 32u; lk++) {\n"
        "                    uint k = k0 + lk;\n"
        "                    if (k < k_end) {\n"
        "                        float wk = (k < CB) ? P.w0 : P.w1;\n"
        "                        float tk = (k < CB) ? P.t_s0 : P.t_s1;\n"
        "                        float v = tg_A[lk * 64u + lid] * wk;\n"
        "                        bias_acc += v;\n"
        "                        t_acc = fma(tk, v, t_acc);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        ADJ_STEP_TN(0u); ADJ_STEP_TN(8u); ADJ_STEP_TN(16u); ADJ_STEP_TN(24u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    { const uint N_LIM = 64u; S44_STORE(tg_buf, 64u, sg_m, sg_n, s); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float2 *my_dw = part_dw + ulong(sk_id) * P.n_params;\n"
        "    device float2 *dw1 = my_dw;\n"
        "    device float2 *dwt = dw1 + ulong(H) * D;\n"
        "    device float2 *db1 = dwt + H;\n"
        "    device float2 *dw2 = db1 + H;\n"
        "    device float2 *db2 = dw2 + ulong(D) * H;\n"
        "    device float2 *dst_W = (which == 0u) ? dw2 : dw1;\n"
        "    for (uint it = 0u; it < 8u; it++) {\n"
        "        uint lm = br0 + it * 8u, m = m0 + lm;\n"
        "        if (m < M_out) {\n"
        "            float4 vv = *(threadgroup const float4 *)(tg_buf + lm * 64u + bc0) * P.mult;\n"
        "            for (uint u = 0u; u < 4u; u++) {\n"
        "                uint n = n0 + bc0 + u;\n"
        "                if (n < N_out) {\n"
        "                    ulong idx = ulong(m) * N_out + n;\n"
        "                    dst_W[idx] = df_two_sum(dst_W[idx], float2(vv[u], 0.0f));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (n0 == 0u && lid < 64u && m0 + lid < M_out) {\n"
        "        if (which == 0u) {\n"
        "            db2[m0 + lid] = df_two_sum(db2[m0 + lid], float2(bias_acc * P.mult, 0.0f));\n"
        "        } else {\n"
        "            db1[m0 + lid] = df_two_sum(db1[m0 + lid], float2(bias_acc * P.mult, 0.0f));\n"
        "            dwt[m0 + lid] = df_two_sum(dwt[m0 + lid], float2(t_acc * P.mult, 0.0f));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// ---- 16 KiB Single-TG-Buffer Fused 4x4-MMA Adjoint Kernels (D,H <= 128 mult-of-8, NT=128 -> 2 TGs/core!) ----\n"
        "static inline void sgm_mm_4x4_nt_1buf(threadgroup float *T, device const float *W,\n"
        "                                      uint K, uint N, uint sgid) {\n"
        "    const uint sg_n = sgid * 32u;\n"
        "    const bool h0 = (sg_n < N), h1 = (sg_n + 8u < N);\n"
        "    const bool h2 = (sg_n + 16u < N), h3 = (sg_n + 24u < N);\n"
        "    S44_DECL(s)\n"
        "    if (h3) {\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
        "            simdgroup_load(a0, T + 0u  * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a1, T + 8u  * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a2, T + 16u * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a3, T + 24u * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(b0, W + ulong(sg_n + 0u)  * K + k0, K, ulong2(0, 0), true);\n"
        "            simdgroup_load(b1, W + ulong(sg_n + 8u)  * K + k0, K, ulong2(0, 0), true);\n"
        "            S44_COL(b0, s00, s10, s20, s30);\n"
        "            simdgroup_load(b0, W + ulong(sg_n + 16u) * K + k0, K, ulong2(0, 0), true);\n"
        "            S44_COL(b1, s01, s11, s21, s31);\n"
        "            simdgroup_load(b1, W + ulong(sg_n + 24u) * K + k0, K, ulong2(0, 0), true);\n"
        "            S44_COL(b0, s02, s12, s22, s32);\n"
        "            S44_COL(b1, s03, s13, s23, s33);\n"
        "        }\n"
        "    } else if (h0) {\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
        "            simdgroup_load(a0, T + 0u  * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a1, T + 8u  * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a2, T + 16u * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a3, T + 24u * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(b0, W + ulong(sg_n + 0u) * K + k0, K, ulong2(0, 0), true);\n"
        "            if (h1) simdgroup_load(b1, W + ulong(sg_n + 8u) * K + k0, K, ulong2(0, 0), true);\n"
        "            S44_COL(b0, s00, s10, s20, s30);\n"
        "            if (h2) simdgroup_load(b0, W + ulong(sg_n + 16u) * K + k0, K, ulong2(0, 0), true);\n"
        "            if (h1) { S44_COL(b1, s01, s11, s21, s31); }\n"
        "            if (h2) { S44_COL(b0, s02, s12, s22, s32); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (h0) { const uint N_LIM = N; S44_STORE(T, 128u, 0u, sg_n, s); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void sgm_mm_4x4_nn_1buf(threadgroup float *T, device const float *W,\n"
        "                                      uint K, uint N, uint sgid) {\n"
        "    const uint sg_n = sgid * 32u;\n"
        "    const bool h0 = (sg_n < N), h1 = (sg_n + 8u < N);\n"
        "    const bool h2 = (sg_n + 16u < N), h3 = (sg_n + 24u < N);\n"
        "    S44_DECL(s)\n"
        "    if (h3) {\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
        "            simdgroup_load(a0, T + 0u  * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a1, T + 8u  * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a2, T + 16u * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a3, T + 24u * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(b0, W + ulong(k0) * N + (sg_n + 0u),  N, ulong2(0, 0), false);\n"
        "            simdgroup_load(b1, W + ulong(k0) * N + (sg_n + 8u),  N, ulong2(0, 0), false);\n"
        "            S44_COL(b0, s00, s10, s20, s30);\n"
        "            simdgroup_load(b0, W + ulong(k0) * N + (sg_n + 16u), N, ulong2(0, 0), false);\n"
        "            S44_COL(b1, s01, s11, s21, s31);\n"
        "            simdgroup_load(b1, W + ulong(k0) * N + (sg_n + 24u), N, ulong2(0, 0), false);\n"
        "            S44_COL(b0, s02, s12, s22, s32);\n"
        "            S44_COL(b1, s03, s13, s23, s33);\n"
        "        }\n"
        "    } else if (h0) {\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
        "            simdgroup_load(a0, T + 0u  * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a1, T + 8u  * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a2, T + 16u * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(a3, T + 24u * 128u + k0, 128u, ulong2(0, 0), false);\n"
        "            simdgroup_load(b0, W + ulong(k0) * N + (sg_n + 0u), N, ulong2(0, 0), false);\n"
        "            if (h1) simdgroup_load(b1, W + ulong(k0) * N + (sg_n + 8u), N, ulong2(0, 0), false);\n"
        "            S44_COL(b0, s00, s10, s20, s30);\n"
        "            if (h2) simdgroup_load(b0, W + ulong(k0) * N + (sg_n + 16u), N, ulong2(0, 0), false);\n"
        "            if (h1) { S44_COL(b1, s01, s11, s21, s31); }\n"
        "            if (h2) { S44_COL(b0, s02, s12, s22, s32); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (h0) { const uint N_LIM = N; S44_STORE(T, 128u, 0u, sg_n, s); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "kernel void ode_adj_f128_fwd_f32(\n"
        "    device float *work [[buffer(0)]], device const float *z0_buf [[buffer(1)]],\n"
        "    device const float *tgt_buf [[buffer(2)]], device const float *w_buf [[buffer(3)]],\n"
        "    device float *z1_buf [[buffer(4)]], device float2 *part_loss [[buffer(7)]],\n"
        "    device atomic_uint *err_buf [[buffer(8)]], constant AdjStageP &P [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float4 tg_vec[1024];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    const uint D = P.dim, H = P.hidden_dim, CB = P.chunk_b, N = P.sk;\n"
        "    const bool is_rk4 = (P.stage_flags & 1u) != 0u;\n"
        "    const uint n_stg = is_rk4 ? 4u : 2u;\n"
        "    const float t0 = P.t_s, dt = P.c_s;\n"
        "    const float inv_bd = 1.0f / (float(P.total_batch) * float(D));\n"
        "    const ulong sz = ulong(P.stride_z);\n"
        "    device float *z_cur  = work;\n"
        "    device float *z_acc  = work + 1ul * sz;\n"
        "    device float *fz_buf = work + 2ul * sz;\n"
        "    device float *a_cur  = work + 3ul * sz;\n"
        "    if ((P.stage_flags & 128u) != 0u && tgid == 0u) {\n"
        "        for (uint i = lid; i < P.n_params; i += 128u) {\n"
        "            float wi = w_buf[i];\n"
        "            if (!isfinite(wi)) record_err(err_buf, 1u);\n"
        "            else if (fabs(wi) > ODE_MAX_PARAM_VAL) record_err(err_buf, 2u);\n"
        "        }\n"
        "    }\n"
        "    device const float *w1 = w_buf;\n"
        "    device const float *wt = w1 + ulong(H) * D;\n"
        "    device const float *b1 = wt + H;\n"
        "    device const float *w2 = b1 + H;\n"
        "    device const float *b2 = w2 + ulong(D) * H;\n"
        "    const uint r0 = lid >> 5, c0 = (lid & 31u) * 4u;\n"
        "    const bool in_d = (c0 < D), in_h = (c0 < H);\n"
        "    const float4 b2_v = in_d ? ode_ld_p4(b2, c0) : float4(0.0f);\n"
        "    const float4 wt_v = in_h ? ode_ld_p4(wt, c0) : float4(0.0f);\n"
        "    const float4 b1_v = in_h ? ode_ld_p4(b1, c0) : float4(0.0f);\n"
        "    const uint b_tile = tgid * 32u;\n"
        "    if (in_d) {\n"
        "        for (uint it = 0u; it < 8u; it++) {\n"
        "            uint m = b_tile + r0 + it * 4u;\n"
        "            if (m < CB) {\n"
        "                ulong go = ulong(P.b_start + m) * D + c0;\n"
        "                float4 zv = ode_ld_p4(z0_buf, go);\n"
        "                float4 tv = ode_ld_p4(tgt_buf, go);\n"
        "                if (!all(isfinite(zv)) || !all(isfinite(tv))) record_err(err_buf, 1u);\n"
        "                else if (any(fabs(zv) > ODE_MAX_STATE_VAL) || any(fabs(tv) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "                ode_st_p4(z_cur, ulong(m) * D + c0, zv);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint st = 0u; st < N; st++) {\n"
        "        float t_base = fma(float(st), dt, t0);\n"
        "        for (uint s = 0u; s < n_stg; s++) {\n"
        "            float t_s = (s == 0u) ? t_base : ((s == 3u) ? (t_base + dt) : (t_base + 0.5f * dt));\n"
        "            float cs = (s == 0u) ? 0.0f : ((s == 3u) ? dt : 0.5f * dt);\n"
        "            float w_rk = is_rk4 ? ((s == 0u || s == 3u) ? (dt / 6.0f) : (dt / 3.0f)) : ((s == 1u) ? dt : 0.0f);\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint lm = r0 + it * 4u, m = b_tile + lm;\n"
        "                float4 zs = float4(0.0f);\n"
        "                if (in_d && m < CB) {\n"
        "                    ulong lo = ulong(m) * D + c0;\n"
        "                    float4 zc = ode_ld_p4(z_cur, lo);\n"
        "                    zs = (s == 0u) ? zc : fma(cs, ode_ld_p4(fz_buf, lo), zc);\n"
        "                }\n"
        "                *(threadgroup float4 *)(tg_buf + lm * 128u + c0) = zs;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sgm_mm_4x4_nt_1buf(tg_buf, w1, D, H, sgid);\n"
        "            if (in_h) {\n"
        "                float4 tb = fma(wt_v, t_s, b1_v);\n"
        "                for (uint it = 0u; it < 8u; it++) {\n"
        "                    uint lm = r0 + it * 4u;\n"
        "                    float4 v = *(threadgroup const float4 *)(tg_buf + lm * 128u + c0) + tb;\n"
        "                    *(threadgroup float4 *)(tg_buf + lm * 128u + c0) = float4(ode_tanh(v.x), ode_tanh(v.y), ode_tanh(v.z), ode_tanh(v.w));\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sgm_mm_4x4_nt_1buf(tg_buf, w2, H, D, sgid);\n"
        "            bool last_s = (s == n_stg - 1u);\n"
        "            if (in_d) {\n"
        "                for (uint it = 0u; it < 8u; it++) {\n"
        "                    uint lm = r0 + it * 4u, m = b_tile + lm;\n"
        "                    if (m < CB) {\n"
        "                        ulong lo = ulong(m) * D + c0;\n"
        "                        float4 fz = *(threadgroup const float4 *)(tg_buf + lm * 128u + c0) + b2_v;\n"
        "                        if (!last_s) ode_st_p4(fz_buf, lo, fz);\n"
        "                        float4 za = (s == 0u) ? (w_rk * fz) : fma(w_rk, fz, ode_ld_p4(z_acc, lo));\n"
        "                        if (!last_s) ode_st_p4(z_acc, lo, za);\n"
        "                        else ode_st_p4(z_cur, lo, ode_ld_p4(z_cur, lo) + za);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    float2 loss_t = float2(0.0f, 0.0f);\n"
        "    if (in_d) {\n"
        "        for (uint it = 0u; it < 8u; it++) {\n"
        "            uint m = b_tile + r0 + it * 4u;\n"
        "            if (m < CB) {\n"
        "                ulong lo = ulong(m) * D + c0, go = ulong(P.b_start + m) * D + c0;\n"
        "                float4 zn = ode_ld_p4(z_cur, lo);\n"
        "                if (!all(isfinite(zn))) record_err(err_buf, 1u);\n"
        "                else if (any(fabs(zn) > ODE_MAX_STATE_VAL)) record_err(err_buf, 2u);\n"
        "                ode_st_p4(z1_buf, go, zn);\n"
        "                float4 df = zn - ode_ld_p4(tgt_buf, go);\n"
        "                ode_st_p4(a_cur, lo, df * inv_bd);\n"
        "                for (uint u = 0u; u < 4u; u++) loss_t = df_two_sum(loss_t, float2(0.5f * df[u] * df[u], 0.0f));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float2 *tg_l = (threadgroup float2 *)tg_buf;\n"
        "    if (lid < 4u) tg_l[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 sl = simd_two_sum(loss_t);\n"
        "    if (sgl == 0u) tg_l[sgid] = sl;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f, 0.0f);\n"
        "        for (uint q = 0u; q < 4u; q++) tot = df_two_sum(tot, tg_l[q]);\n"
        "        part_loss[tgid] = df_two_sum(part_loss[tgid], tot);\n"
        "    }\n"
        "}\n"
        "kernel void ode_adj_f128_bwd2_f32(\n"
        "    device float *work [[buffer(0)]], device const float *w_buf [[buffer(3)]],\n"
        "    device float *dz0_buf [[buffer(5)]], device atomic_uint *err_buf [[buffer(8)]],\n"
        "    constant AdjStageP &P [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float4 tg_vec[1024];\n"
        "    threadgroup float *tg_buf = (threadgroup float *)tg_vec;\n"
        "    const uint D = P.dim, H = P.hidden_dim, CB = P.chunk_b;\n"
        "    const bool is_rk4 = (P.stage_flags & 1u) != 0u;\n"
        "    const bool is_last_bwd = (P.stage_flags & 32u) != 0u;\n"
        "    const bool has_dz0 = (P.stage_flags & 64u) != 0u;\n"
        "    const uint s_pair = P.slot_id;\n"
        "    const float h_bwd = P.c_s;\n"
        "    const ulong sz = ulong(P.stride_z), sh = ulong(P.stride_h);\n"
        "    device float *z_cur  = work;\n"
        "    device float *z_acc  = work + 1ul * sz;\n"
        "    device float *fz_buf = work + 2ul * sz;\n"
        "    device float *a_cur  = work + 3ul * sz;\n"
        "    device float *a_acc  = work + 4ul * sz;\n"
        "    device float *fa_buf = work + 5ul * sz;\n"
        "    device const float *w1 = w_buf;\n"
        "    device const float *wt = w1 + ulong(H) * D;\n"
        "    device const float *b1 = wt + H;\n"
        "    device const float *w2 = b1 + H;\n"
        "    device const float *b2 = w2 + ulong(D) * H;\n"
        "    const uint r0 = lid >> 5, c0 = (lid & 31u) * 4u;\n"
        "    const bool in_d = (c0 < D), in_h = (c0 < H);\n"
        "    const float4 b2_v = in_d ? ode_ld_p4(b2, c0) : float4(0.0f);\n"
        "    const float4 wt_v = in_h ? ode_ld_p4(wt, c0) : float4(0.0f);\n"
        "    const float4 b1_v = in_h ? ode_ld_p4(b1, c0) : float4(0.0f);\n"
        "    const uint b_tile = tgid * 32u;\n"
        "    for (uint loc = 0u; loc < 2u; loc++) {\n"
        "        uint s = s_pair * 2u + loc;\n"
        "        float t_s = (loc == 0u) ? P.t_s0 : P.t_s1;\n"
        "        float cs  = (s == 0u) ? 0.0f : ((s == 3u) ? h_bwd : 0.5f * h_bwd);\n"
        "        float w_rk = is_rk4 ? ((s == 0u || s == 3u) ? (h_bwd / 6.0f) : (h_bwd / 3.0f)) : ((s == 1u) ? h_bwd : 0.0f);\n"
        "        float w_sc = (loc == 0u) ? P.w0 : P.w1;\n"
        "        bool save_dw = is_rk4 || (loc == 1u);\n"
        "        uint dws = is_rk4 ? loc : 0u;\n"
        "        device float *zs_dst = work + (6ul + ulong(dws)) * sz;\n"
        "        device float *as_dst = work + (8ul + ulong(dws)) * sz;\n"
        "        device float *h_dst  = work + 10ul * sz + ulong(dws) * sh;\n"
        "        device float *du_dst = work + 10ul * sz + (2ul + ulong(dws)) * sh;\n"
        "        for (uint it = 0u; it < 8u; it++) {\n"
        "            uint lm = r0 + it * 4u, m = b_tile + lm;\n"
        "            float4 zs = float4(0.0f);\n"
        "            if (in_d && m < CB) {\n"
        "                ulong lo = ulong(m) * D + c0;\n"
        "                float4 zc = ode_ld_p4(z_cur, lo);\n"
        "                zs = (s == 0u) ? zc : fma(cs, ode_ld_p4(fz_buf, lo), zc);\n"
        "                if (save_dw) ode_st_p4(zs_dst, lo, zs * w_sc);\n"
        "            }\n"
        "            *(threadgroup float4 *)(tg_buf + lm * 128u + c0) = zs;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sgm_mm_4x4_nt_1buf(tg_buf, w1, D, H, sgid);\n"
        "        if (in_h) {\n"
        "            float4 tb = fma(wt_v, t_s, b1_v);\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint lm = r0 + it * 4u, m = b_tile + lm;\n"
        "                float4 v = *(threadgroup const float4 *)(tg_buf + lm * 128u + c0) + tb;\n"
        "                float4 hv = (m < CB) ? float4(ode_tanh(v.x), ode_tanh(v.y), ode_tanh(v.z), ode_tanh(v.w)) : float4(0.0f);\n"
        "                *(threadgroup float4 *)(tg_buf + lm * 128u + c0) = hv;\n"
        "                if (m < CB) ode_st_p4(h_dst, ulong(m) * H + c0, hv);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sgm_mm_4x4_nt_1buf(tg_buf, w2, H, D, sgid);\n"
        "        bool last_s = is_rk4 ? (s == 3u) : (s == 1u);\n"
        "        for (uint it = 0u; it < 8u; it++) {\n"
        "            uint lm = r0 + it * 4u, m = b_tile + lm;\n"
        "            float4 as_v = float4(0.0f);\n"
        "            if (in_d && m < CB) {\n"
        "                ulong lo = ulong(m) * D + c0;\n"
        "                float4 fz = *(threadgroup const float4 *)(tg_buf + lm * 128u + c0) + b2_v;\n"
        "                if (!last_s) ode_st_p4(fz_buf, lo, fz);\n"
        "                float4 za = (s == 0u) ? (w_rk * fz) : fma(w_rk, fz, ode_ld_p4(z_acc, lo));\n"
        "                if (!last_s) ode_st_p4(z_acc, lo, za);\n"
        "                else ode_st_p4(z_cur, lo, ode_ld_p4(z_cur, lo) + za);\n"
        "                float4 ac = ode_ld_p4(a_cur, lo);\n"
        "                as_v = (s == 0u) ? ac : fma(cs, ode_ld_p4(fa_buf, lo), ac);\n"
        "                if (save_dw) ode_st_p4(as_dst, lo, as_v * w_sc);\n"
        "            }\n"
        "            *(threadgroup float4 *)(tg_buf + lm * 128u + c0) = as_v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sgm_mm_4x4_nn_1buf(tg_buf, w2, D, H, sgid);\n"
        "        if (in_h) {\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint lm = r0 + it * 4u, m = b_tile + lm;\n"
        "                float4 du = float4(0.0f);\n"
        "                if (m < CB) {\n"
        "                    ulong ho = ulong(m) * H + c0;\n"
        "                    float4 hv = ode_ld_p4(h_dst, ho);\n"
        "                    du = *(threadgroup const float4 *)(tg_buf + lm * 128u + c0) * (1.0f - hv * hv);\n"
        "                    if (save_dw) ode_st_p4(du_dst, ho, du);\n"
        "                }\n"
        "                *(threadgroup float4 *)(tg_buf + lm * 128u + c0) = du;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sgm_mm_4x4_nn_1buf(tg_buf, w1, H, D, sgid);\n"
        "        if (in_d) {\n"
        "            for (uint it = 0u; it < 8u; it++) {\n"
        "                uint lm = r0 + it * 4u, m = b_tile + lm;\n"
        "                if (m < CB) {\n"
        "                    ulong lo = ulong(m) * D + c0;\n"
        "                    float4 fa = -(*(threadgroup const float4 *)(tg_buf + lm * 128u + c0));\n"
        "                    if (!last_s) ode_st_p4(fa_buf, lo, fa);\n"
        "                    float4 aa = (s == 0u) ? (w_rk * fa) : fma(w_rk, fa, ode_ld_p4(a_acc, lo));\n"
        "                    if (!last_s) ode_st_p4(a_acc, lo, aa);\n"
        "                    else {\n"
        "                        float4 an = ode_ld_p4(a_cur, lo) + aa;\n"
        "                        ode_st_p4(a_cur, lo, an);\n"
        "                        if (is_last_bwd) {\n"
        "                            if (!all(isfinite(an))) record_err(err_buf, 1u);\n"
        "                            if (has_dz0) ode_st_p4(dz0_buf, ulong(P.b_start + m) * D + c0, an);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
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
        "        uint n_lt = (P.n_loss_tgs > 0u) ? P.n_loss_tgs : P.n_tgs;\n"
        "        for (uint t = 0u; t < n_lt; t++) lsum = df_two_sum(lsum, part_loss[t]);\n"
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
    id<MTLComputePipelineState> stiff_rob;
    id<MTLComputePipelineState> stiff_small;
    id<MTLComputePipelineState> stiff_d16;
    id<MTLComputePipelineState> stiff_d32;
    id<MTLComputePipelineState> stiff_sg16;
    id<MTLComputePipelineState> stiff_sg32;
    id<MTLComputePipelineState> adj_sgm64;
    id<MTLComputePipelineState> adj_padw;
    id<MTLComputePipelineState> adj_sgm128;
    id<MTLComputePipelineState> adj_mm_z2h;
    id<MTLComputePipelineState> adj_mm_h2fz;
    id<MTLComputePipelineState> adj_mm_a2du;
    id<MTLComputePipelineState> adj_mm_du2fa;
    id<MTLComputePipelineState> adj_mm_dw;
    id<MTLComputePipelineState> adj_f128_fwd;
    id<MTLComputePipelineState> adj_f128_bwd2;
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
    n->stiff_rob = nil;
    n->stiff_small = nil;
    n->stiff_d16 = nil;
    n->stiff_d32 = nil;
    n->stiff_sg16 = nil;
    n->stiff_sg32 = nil;
    n->adj_sgm64 = nil;
    n->adj_padw = nil;
    n->adj_sgm128 = nil;
    n->adj_mm_z2h = nil;
    n->adj_mm_h2fz = nil;
    n->adj_mm_a2du = nil;
    n->adj_mm_du2fa = nil;
    n->adj_mm_dw = nil;
    n->adj_f128_fwd = nil;
    n->adj_f128_bwd2 = nil;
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
    n->stiff_rob =
        make_pso(dev, lib, @"ode_stiff_robertson_ros4_f32", msg, msz);
    n->stiff_small = make_pso(dev, lib, @"ode_stiff_small_f32", msg, msz);
    n->stiff_d16 = make_pso(dev, lib, @"ode_stiff_d16_ros4_f32", msg, msz);
    n->stiff_d32 = make_pso(dev, lib, @"ode_stiff_d32_ros4_f32", msg, msz);
    n->stiff_sg16 = make_pso(dev, lib, @"ode_stiff_sg16_f32", msg, msz);
    n->stiff_sg32 = make_pso(dev, lib, @"ode_stiff_sg32_f32", msg, msz);
    n->adj_sgm64 = make_pso(dev, lib, @"ode_adjoint_sgm64_f32", msg, msz);
    n->adj_padw = make_pso(dev, lib, @"ode_adjoint_padw_f32", msg, msz);
    n->adj_sgm128 = make_pso(dev, lib, @"ode_adjoint_sgm128_f32", msg, msz);
    n->adj_mm_z2h = make_pso(dev, lib, @"ode_adj_mm_z2h_f32", msg, msz);
    n->adj_mm_h2fz = make_pso(dev, lib, @"ode_adj_mm_h2fz_f32", msg, msz);
    n->adj_mm_a2du = make_pso(dev, lib, @"ode_adj_mm_a2du_f32", msg, msz);
    n->adj_mm_du2fa = make_pso(dev, lib, @"ode_adj_mm_du2fa_f32", msg, msz);
    n->adj_mm_dw = make_pso(dev, lib, @"ode_adj_mm_dw_accum_f32", msg, msz);
    n->adj_f128_fwd = make_pso(dev, lib, @"ode_adj_f128_fwd_f32", msg, msz);
    n->adj_f128_bwd2 = make_pso(dev, lib, @"ode_adj_f128_bwd2_f32", msg, msz);
    n->adj_gen = make_pso(dev, lib, @"ode_adjoint_gen_f32", msg, msz);
    n->adj_reduce = make_pso(dev, lib, @"ode_adjoint_reduce_f32", msg, msz);
    n->sde_d4 = make_pso(dev, lib, @"ode_sde_d4_f32", msg, msz);
    n->sde_gen = make_pso(dev, lib, @"ode_sde_f32", msg, msz);
    n->sde_reduce = make_pso(dev, lib, @"ode_sde_reduce_f32", msg, msz);

    const int ok = (n->ro_dummy != nil && n->zero_u32 != nil &&
                    n->finalize_summary != nil && n->rk45_kepler4 != nil &&
                    n->rk45_lorenz3 != nil && n->rk45_gen != nil &&
                    n->stiff_rob != nil && n->stiff_small != nil &&
                    n->stiff_d16 != nil && n->stiff_d32 != nil &&
                    n->stiff_sg16 != nil && n->stiff_sg32 != nil &&
                    n->adj_sgm64 != nil && n->adj_padw != nil &&
                    n->adj_sgm128 != nil &&
                    n->adj_mm_z2h != nil && n->adj_mm_h2fz != nil &&
                    n->adj_mm_a2du != nil && n->adj_mm_du2fa != nil &&
                    n->adj_mm_dw != nil && n->adj_f128_fwd != nil &&
                    n->adj_f128_bwd2 != nil && n->adj_gen != nil &&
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
    ODE_SC_PRIV_WORK = 5,  // O(1)-in-N_steps L2-hot adjoint working activations
    ODE_SC_PRIV_PADW = 6,  // 8-aligned copies of the adjoint's w1 and w2
    ODE_SC_PRIV_COUNT = 7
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
    double *het_dw64;
    size_t het_dw64_cap;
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
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    ode_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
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

// Work for the integrators whose crossover is batch*dim, floored at the old batch
// cut: below ODE_AUTO_GPU_MIN_BATCH_FLOOR the result is 0, which always takes the
// CPU arm. A dim below dim_cpu_min forces the GPU arm instead whatever the batch:
// UINT32_MAX is above every cut, so resolve_mode returns BM_ODE_GPU for it.
static inline uint32_t auto_work_with_floor(uint32_t batch, uint32_t dim,
                                            uint32_t dim_cpu_min)
{
    if (batch < ODE_AUTO_GPU_MIN_BATCH_FLOOR) return 0u;
    if (dim != 0u && dim < dim_cpu_min) return UINT32_MAX;
    return batch * (dim == 0u ? 1u : dim);
}

static bm_ode_mode resolve_mode(bm_gpu_ode *eng, int any_priv, uint32_t work,
                                uint32_t gpu_min_batch)
{
    if (eng->mode == BM_ODE_CPU) return BM_ODE_CPU;
    if (eng->mode == BM_ODE_GPU) return BM_ODE_GPU;
    if (eng->mode == BM_ODE_HETERO) return BM_ODE_HETERO;
    // BM_ODE_AUTO: private buffers ALWAYS run on GPU (including work = 1!).
    if (any_priv) return BM_ODE_GPU;
    if (work < gpu_min_batch) return BM_ODE_CPU;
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
        free(ctx->het_dw64);
        ctx->het_dw64 = NULL;
        ctx->het_dw64_cap = 0u;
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
    if (enc == nil) return BM_ERR_METAL;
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
    const int is_rob = (params->system == BM_ODE_STIFF_ROBERTSON &&
                        params->method == BM_ODE_STIFF_ROS4 &&
                        (params->flags & BM_ODE_FLAG_FD_JACOBIAN) == 0u);
    const int is_d16 = (params->system == BM_ODE_STIFF_CHAIN &&
                        params->method == BM_ODE_STIFF_ROS4 &&
                        params->dim == 16u &&
                        (params->flags & BM_ODE_FLAG_FD_JACOBIAN) == 0u);
    const int is_d32 = (params->system == BM_ODE_STIFF_CHAIN &&
                        params->method == BM_ODE_STIFF_ROS4 &&
                        params->dim == 32u &&
                        (params->flags & BM_ODE_FLAG_FD_JACOBIAN) == 0u);
    const int is_small = (!is_rob && params->dim <= 4u);
    const int is_sg16 =
        (!is_rob && !is_d16 && !is_d32 && !is_small && params->dim <= 16u);
    id<MTLComputePipelineState> pso =
        is_rob
            ? c->stiff_rob
            : (is_d16
                   ? c->stiff_d16
                   : (is_d32
                          ? c->stiff_d32
                          : (is_small
                                 ? c->stiff_small
                                 : (is_sg16 ? c->stiff_sg16 : c->stiff_sg32))));
    const uint32_t tg =
        (is_rob || is_d16 || is_d32) ? 128u
                                     : (is_small ? 64u : (is_sg16 ? 64u : 32u));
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
    if (enc == nil) return BM_ERR_METAL;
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
    uint32_t tgs =
        (is_rob || is_small)
            ? ((b_count + tg - 1u) / tg)
            : (is_d16 ? ((b_count + 7u) / 8u)
                      : (is_d32 ? ((b_count + 3u) / 4u)
                                : (is_sg16 ? ((b_count + 3u) / 4u) : b_count)));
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

    const int use_l2_mm =
        (b_count >= 256u && (D > 64u || H > 64u) && D <= 256u && H <= 256u &&
         check_tg_fit(c->zero_u32, 64u) &&
         check_tg_fit(c->adj_mm_z2h, 128u) &&
         check_tg_fit(c->adj_mm_h2fz, 128u) &&
         check_tg_fit(c->adj_mm_a2du, 128u) &&
         check_tg_fit(c->adj_mm_du2fa, 128u) &&
         check_tg_fit(c->adj_mm_dw, 128u) &&
         check_tg_fit(c->adj_reduce, 64u));
    if (use_l2_mm) {
        const int use_f128 =
            ((D & 7u) == 0u && (H & 7u) == 0u && D <= 128u && H <= 128u &&
             check_tg_fit(c->adj_f128_fwd, 128u) &&
             check_tg_fit(c->adj_f128_bwd2, 128u));
        const uint32_t max_dim = D > H ? D : H;
        const uint32_t chunk_cap = (max_dim > 128u) ? 2048u : 4096u;
        const uint32_t max_cb = b_count < chunk_cap ? b_count : chunk_cap;
        const uint32_t t_d = (D + 63u) / 64u;
        const uint32_t t_h = (H + 63u) / 64u;
        const uint32_t max_tn = t_d > t_h ? t_d : t_h;
        const uint32_t base_dw = 2u * t_d * t_h;
        uint32_t sk = (40u + base_dw - 1u) / base_dw;
        const uint32_t max_sk = (max_cb + 63u) / 64u;
        if (sk > max_sk) sk = max_sk;
        if (sk > 16u) sk = 16u;
        if (sk == 0u) sk = 1u;
        const uint32_t max_loss_tgs =
            use_f128 ? ((max_cb + 31u) / 32u) : (t_d * ((max_cb + 63u) / 64u));

        size_t sz_f = 0u, sh_f = 0u, work_bytes = 0u;
        size_t part_dw_bytes = 0u, part_l_bytes = 0u;
        if (mul_ov_sz((size_t)max_cb, (size_t)D, &sz_f) ||
            mul_ov_sz((size_t)max_cb, (size_t)H, &sh_f) ||
            sz_f > UINT32_MAX / 16u || sh_f > UINT32_MAX / 8u ||
            mul_ov_sz(10u * sz_f + 4u * sh_f, sizeof(float), &work_bytes) ||
            mul_ov_sz((size_t)sk * np, 2u * sizeof(float), &part_dw_bytes) ||
            mul_ov_sz((size_t)max_loss_tgs, 2u * sizeof(float),
                      &part_l_bytes)) {
            return BM_ERR_RANGE;
        }
        if (!ensure_priv(sc, eng->dev, ODE_SC_PRIV_ERR, 16u) ||
            !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PART1, part_dw_bytes) ||
            !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PART2, part_l_bytes) ||
            !ensure_priv(sc, eng->dev, ODE_SC_PRIV_SINK, 64u) ||
            !ensure_priv(sc, eng->dev, ODE_SC_PRIV_WORK, work_bytes)) {
            return BM_ERR_MEMORY;
        }

        id<MTLBuffer> work = sc->_priv[ODE_SC_PRIV_WORK];
        id<MTLBuffer> part1 = sc->_priv[ODE_SC_PRIV_PART1];
        id<MTLBuffer> part2 = sc->_priv[ODE_SC_PRIV_PART2];
        id<MTLBuffer> err_b = sc->_priv[ODE_SC_PRIV_ERR];
        id<MTLBuffer> sink = sc->_priv[ODE_SC_PRIV_SINK];
        id<MTLBuffer> dz0_b = (dz0_buf != nil) ? dz0_buf : sink;
        const size_t dz0_o = (dz0_buf != nil) ? dz0_off : 0u;

        const uint32_t N = params->n_steps;
        const uint32_t is_rk4 = (params->scheme == BM_ODE_ADJOINT_RK4) ? 1u : 0u;
        const uint32_t n_stg = is_rk4 ? 4u : 2u;
        const float dt = (params->t1 - params->t0) / (float)N;
        const float h_bwd = -dt;
        const MTLSize tg128 = MTLSizeMake(128u, 1u, 1u);

        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) return BM_ERR_METAL;
        encode_zero_u32_in(enc, c, err_b, 1u);
        encode_zero_u32_in(enc, c, part1, (uint32_t)(sk * np * 2u));
        encode_zero_u32_in(enc, c, part2, max_loss_tgs * 2u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Bind ALL 9 fixed buffer slots ONCE before the N_steps loop (0 setBuffer inside loop!)
        [enc setBuffer:work offset:0u atIndex:0u];
        [enc setBuffer:z0_buf offset:z0_off atIndex:1u];
        [enc setBuffer:tgt_buf offset:tgt_off atIndex:2u];
        [enc setBuffer:w_buf offset:w_off atIndex:3u];
        [enc setBuffer:z1_buf offset:z1_off atIndex:4u];
        [enc setBuffer:dz0_b offset:dz0_o atIndex:5u];
        [enc setBuffer:part1 offset:0u atIndex:6u];
        [enc setBuffer:part2 offset:0u atIndex:7u];
        [enc setBuffer:err_b offset:0u atIndex:8u];

        for (uint32_t c_off = 0u; c_off < b_count; c_off += max_cb) {
            const uint32_t cb_n =
                (b_count - c_off < max_cb) ? (b_count - c_off) : max_cb;
            const uint32_t t_cb = (cb_n + 63u) / 64u;
            const uint32_t str_z = cb_n * D;
            const uint32_t str_h = cb_n * H;
            const MTLSize g_h = MTLSizeMake(t_h, t_cb, 1u);
            const MTLSize g_d = MTLSizeMake(t_d, t_cb, 1u);
            const MTLSize g_dw = MTLSizeMake(max_tn, max_tn, 2u * sk);

            if (use_f128) {
                const MTLSize g_f128 = MTLSizeMake((cb_n + 31u) / 32u, 1u, 1u);
                const uint32_t fwd_fl =
                    (is_rk4 ? 1u : 0u) | (c_off == 0u ? 128u : 0u);
                gpu_ode_adj_stage_p sp_f = {b_start + c_off,
                                            cb_n,
                                            params->batch,
                                            D,
                                            H,
                                            fwd_fl,
                                            N,
                                            (uint32_t)np,
                                            0u,
                                            cb_n,
                                            str_z,
                                            str_h,
                                            params->t0,
                                            dt,
                                            0.0f,
                                            0.0f,
                                            1.0f,
                                            1.0f,
                                            1.0f,
                                            0.0f,
                                            0.0f,
                                            0.0f};
                [enc setBytes:&sp_f length:sizeof sp_f atIndex:9u];
                [enc setComputePipelineState:c->adj_f128_fwd];
                [enc dispatchThreadgroups:g_f128 threadsPerThreadgroup:tg128];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                const uint32_t n_pairs = is_rk4 ? 2u : 1u;
                const float mult = is_rk4 ? (dt / 6.0f) : dt;
                const uint32_t dw_kr = is_rk4 ? (2u * cb_n) : cb_n;
                for (int st = (int)N - 1; st >= 0; st--) {
                    const float t_hi = params->t0 + (float)(st + 1) * dt;
                    const float t_mid = params->t0 + ((float)st + 0.5f) * dt;
                    const float t_lo = params->t0 + (float)st * dt;
                    for (uint32_t spair = 0u; spair < n_pairs; spair++) {
                        uint32_t fl = is_rk4 ? 1u : 0u;
                        if (st == 0 && spair == n_pairs - 1u) fl |= 32u;
                        if (dz0_buf != nil) fl |= 64u;
                        const float ts0 = (spair == 0u) ? t_hi : t_mid;
                        const float ts1 = (spair == 0u) ? t_mid : t_lo;
                        const float w0 =
                            is_rk4 ? ((spair == 0u) ? 1.0f : 2.0f) : 0.0f;
                        const float w1 =
                            is_rk4 ? ((spair == 0u) ? 2.0f : 1.0f) : 1.0f;
                        gpu_ode_adj_stage_p sp_b = {b_start + c_off,
                                                    cb_n,
                                                    params->batch,
                                                    D,
                                                    H,
                                                    fl,
                                                    sk,
                                                    (uint32_t)np,
                                                    spair,
                                                    dw_kr,
                                                    str_z,
                                                    str_h,
                                                    ts0,
                                                    h_bwd,
                                                    0.0f,
                                                    mult,
                                                    1.0f,
                                                    w0,
                                                    w1,
                                                    ts0,
                                                    ts1,
                                                    0.0f};
                        [enc setBytes:&sp_b length:sizeof sp_b atIndex:9u];
                        [enc setComputePipelineState:c->adj_f128_bwd2];
                        [enc dispatchThreadgroups:g_f128
                            threadsPerThreadgroup:tg128];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        if (!is_rk4) {
                            sp_b.w0 = 1.0f;
                            sp_b.t_s0 = t_mid;
                            [enc setBytes:&sp_b length:sizeof sp_b atIndex:9u];
                        }
                        [enc setComputePipelineState:c->adj_mm_dw];
                        [enc dispatchThreadgroups:g_dw
                            threadsPerThreadgroup:tg128];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }
                continue;
            }

            for (uint32_t st = 0u; st < N; st++) {
                const float t_base = params->t0 + (float)st * dt;
                for (uint32_t s = 0u; s < n_stg; s++) {
                    const float c_s = (s == 0u) ? 0.0f
                                                : ((s == 3u) ? dt : 0.5f * dt);
                    const float t_s = (s == 0u)
                                          ? t_base
                                          : ((s == 3u) ? (t_base + dt)
                                                       : (t_base + 0.5f * dt));
                    const float w_rk =
                        is_rk4 ? ((s == 0u || s == 3u) ? (dt / 6.0f)
                                                       : (dt / 3.0f))
                               : ((s == 1u) ? dt : 0.0f);
                    uint32_t fl = 0u;
                    if (s == 0u) fl |= 1u;
                    if (st == 0u && s == 0u) fl |= 2u;
                    if (s == n_stg - 1u) fl |= 4u;
                    if (st == N - 1u && s == n_stg - 1u) fl |= 8u;
                    if (c_off == 0u && st == 0u && s == 0u) fl |= 128u;
                    gpu_ode_adj_stage_p sp = {b_start + c_off,
                                              cb_n,
                                              params->batch,
                                              D,
                                              H,
                                              fl,
                                              sk,
                                              (uint32_t)np,
                                              0u,
                                              cb_n,
                                              str_z,
                                              str_h,
                                              t_s,
                                              c_s,
                                              w_rk,
                                              0.0f,
                                              1.0f,
                                              1.0f,
                                              1.0f,
                                              0.0f,
                                              0.0f,
                                              0.0f};
                    [enc setBytes:&sp length:sizeof sp atIndex:9u];
                    [enc setComputePipelineState:c->adj_mm_z2h];
                    [enc dispatchThreadgroups:g_h threadsPerThreadgroup:tg128];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:c->adj_mm_h2fz];
                    [enc dispatchThreadgroups:g_d threadsPerThreadgroup:tg128];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }

            for (int st = (int)N - 1; st >= 0; st--) {
                const float t_hi = params->t0 + (float)(st + 1) * dt;
                const float t_mid = params->t0 + ((float)st + 0.5f) * dt;
                const float t_lo = params->t0 + (float)st * dt;
                for (uint32_t s = 0u; s < n_stg; s++) {
                    const float c_s = (s == 0u)
                                          ? 0.0f
                                          : ((s == 3u) ? h_bwd : 0.5f * h_bwd);
                    const float t_s = (s == 0u) ? t_hi
                                                : ((s == 3u) ? t_lo : t_mid);
                    const float w_rk =
                        is_rk4 ? ((s == 0u || s == 3u) ? (h_bwd / 6.0f)
                                                       : (h_bwd / 3.0f))
                               : ((s == 1u) ? h_bwd : 0.0f);
                    const uint32_t slot = is_rk4 ? (s & 1u) : 0u;
                    const float w_sc =
                        is_rk4 ? ((s == 1u || s == 2u) ? 2.0f : 1.0f) : 1.0f;
                    const int flush_dw =
                        is_rk4 ? (s == 1u || s == 3u) : (s == 1u);
                    const float mult = is_rk4 ? (dt / 6.0f) : dt;
                    const uint32_t dw_kr = is_rk4 ? (2u * cb_n) : cb_n;
                    const float w0 = (s == 1u) ? 1.0f : 2.0f;
                    const float w1 = (s == 1u) ? 2.0f : 1.0f;
                    const float ts0 = (s == 1u) ? t_hi : t_mid;
                    const float ts1 = (s == 1u) ? t_mid : t_lo;
                    uint32_t fl = 16u;
                    if (s == 0u) fl |= 1u;
                    if (s == n_stg - 1u) fl |= 4u;
                    if (st == 0 && s == n_stg - 1u) fl |= 32u;
                    if (dz0_buf != nil) fl |= 64u;
                    gpu_ode_adj_stage_p sp = {b_start + c_off,
                                              cb_n,
                                              params->batch,
                                              D,
                                              H,
                                              fl,
                                              sk,
                                              (uint32_t)np,
                                              slot,
                                              dw_kr,
                                              str_z,
                                              str_h,
                                              t_s,
                                              c_s,
                                              w_rk,
                                              mult,
                                              w_sc,
                                              is_rk4 ? w0 : 1.0f,
                                              is_rk4 ? w1 : 0.0f,
                                              is_rk4 ? ts0 : t_mid,
                                              is_rk4 ? ts1 : 0.0f,
                                              0.0f};
                    [enc setBytes:&sp length:sizeof sp atIndex:9u];
                    [enc setComputePipelineState:c->adj_mm_z2h];
                    [enc dispatchThreadgroups:g_h threadsPerThreadgroup:tg128];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:c->adj_mm_h2fz];
                    [enc dispatchThreadgroups:g_d threadsPerThreadgroup:tg128];
                    [enc setComputePipelineState:c->adj_mm_a2du];
                    [enc dispatchThreadgroups:g_h threadsPerThreadgroup:tg128];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:c->adj_mm_du2fa];
                    [enc dispatchThreadgroups:g_d threadsPerThreadgroup:tg128];
                    if (flush_dw) {
                        [enc setComputePipelineState:c->adj_mm_dw];
                        [enc dispatchThreadgroups:g_dw
                            threadsPerThreadgroup:tg128];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
        }

        gpu_ode_adj_p ap = {b_start,
                            b_count,
                            params->batch,
                            D,
                            H,
                            N,
                            (uint32_t)params->scheme,
                            dz0_buf != nil ? 1u : 0u,
                            sk,
                            (uint32_t)np,
                            loss_buf != nil ? 1u : 0u,
                            sum_buf != nil ? 1u : 0u,
                            params->t0,
                            params->t1,
                            dt,
                            max_loss_tgs,
                            D,
                            H,
                            0u};
        const uint32_t red_tg = 64u;
        [enc setComputePipelineState:c->adj_reduce];
        [enc setBuffer:part1 offset:0u atIndex:0u];
        [enc setBuffer:part2 offset:0u atIndex:1u];
        [enc setBuffer:err_b offset:0u atIndex:2u];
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

    // The 8x8 simdgroup tiles in sgm64 load 8 columns of a weight row at a time, so the
    // row length has to be a multiple of 8. Rather than restrict the kernel to shapes
    // that already are, round dim and hidden_dim up and hand it zero-padded copies of w1
    // and w2 (ode_adjoint_padw_f32); the pad lanes contribute exactly 0.0f. When both are
    // already multiples of 8 the host binds w_buf straight in, so those shapes take the
    // same code path, byte for byte, that they took before.
    const uint32_t DP = (D + 7u) & ~7u;
    const uint32_t HP = (H + 7u) & ~7u;
    const int need_pad = (DP != D || HP != H) ? 1 : 0;
    const int use_sgm64 =
        (D <= 64u && H <= 64u && check_tg_fit(c->adj_sgm64, 256u) &&
         (!need_pad || check_tg_fit(c->adj_padw, 256u)));
    const int use_sgm128 =
        (!use_sgm64 && (D & 7u) == 0u && (H & 7u) == 0u && D <= 128u &&
         H <= 128u && check_tg_fit(c->adj_sgm128, 128u));
    id<MTLComputePipelineState> pso =
        use_sgm64 ? c->adj_sgm64 : (use_sgm128 ? c->adj_sgm128 : c->adj_gen);
    const uint32_t tg = use_sgm64 ? 256u : (use_sgm128 ? 128u : 32u);
    const uint32_t red_tg = 64u;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(pso, tg) ||
        !check_tg_fit(c->adj_reduce, red_tg)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (use_sgm64 && need_pad &&
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PADW,
                     2u * (size_t)HP * (size_t)DP * sizeof(float))) {
        return BM_ERR_MEMORY;
    }

    uint32_t n_tgs = 1u;
    if (use_sgm64 || use_sgm128) {
        uint32_t nt = (b_count + 31u) / 32u;
        n_tgs = nt < 64u ? nt : 64u;
    } else {
        n_tgs = b_count < 64u ? b_count : 64u;
    }
    if (n_tgs == 0u) n_tgs = 1u;

    size_t part_dw_bytes = 0u, part_l_bytes = 0u, work_bytes = 64u;
    if (mul_ov_sz((size_t)n_tgs * np, 2u * sizeof(float), &part_dw_bytes) ||
        mul_ov_sz((size_t)n_tgs, 2u * sizeof(float), &part_l_bytes) ||
        (use_sgm128 &&
         mul_ov_sz((size_t)n_tgs * 15360u, 4u * sizeof(float), &work_bytes))) {
        return BM_ERR_RANGE;
    }
    if (!ensure_priv(sc, eng->dev, ODE_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PART1, part_dw_bytes) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PART2, part_l_bytes) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_SINK, 64u) ||
        (use_sgm128 &&
         !ensure_priv(sc, eng->dev, ODE_SC_PRIV_WORK, work_bytes))) {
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
        0u,
        DP,
        HP,
        (uint32_t)(need_pad ? (size_t)HP * DP : (size_t)H * D + 2u * (size_t)H)};
    id<MTLBuffer> sink = sc->_priv[ODE_SC_PRIV_SINK];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32_in(enc, c, sc->_priv[ODE_SC_PRIV_ERR], 1u);
    if (use_sgm64 && need_pad) {
        [enc setComputePipelineState:c->adj_padw];
        [enc setBuffer:w_buf offset:w_off atIndex:0u];
        [enc setBuffer:sc->_priv[ODE_SC_PRIV_PADW] offset:0u atIndex:1u];
        [enc setBytes:&ap length:sizeof ap atIndex:2u];
        const uint32_t pad_n = 2u * HP * DP;
        [enc dispatchThreadgroups:MTLSizeMake((pad_n + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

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
    if (use_sgm128) {
        [enc setBuffer:sc->_priv[ODE_SC_PRIV_WORK] offset:0u atIndex:8u];
        [enc setBytes:&ap length:sizeof ap atIndex:9u];
    } else {
        [enc setBytes:&ap length:sizeof ap atIndex:8u];
    }
    if (use_sgm64) {
        [enc setBuffer:(need_pad ? sc->_priv[ODE_SC_PRIV_PADW] : w_buf)
                offset:(need_pad ? 0u : w_off)
               atIndex:10u];
    }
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
    if (enc == nil) return BM_ERR_METAL;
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

        const bm_ode_mode eff = resolve_mode(ctx, any_priv, params->batch,
                                             ODE_AUTO_GPU_MIN_BATCH_RK45);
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
                if (fst == BM_OK) {
                    const int used_wait_ts = (sig == 0ull);
                    uint64_t lns =
                        (used_wait_ts && gpu_ns > 0.0)
                            ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns,
                                                    cpu_ns)
                            : 0ull;
                    hetero_record(ctx, ODE_OP_RK45, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns, used_wait_ts);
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

        const bm_ode_mode eff = resolve_mode(
            ctx, any_priv,
            auto_work_with_floor(params->batch, params->dim, 0u),
            ODE_AUTO_GPU_MIN_WORK_STIFF);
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
                if (fst == BM_OK) {
                    const int used_wait_ts = (sig == 0ull);
                    uint64_t lns =
                        (used_wait_ts && gpu_ns > 0.0)
                            ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns,
                                                    cpu_ns)
                            : 0ull;
                    hetero_record(ctx, ODE_OP_STIFF, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns, used_wait_ts);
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

        const bm_ode_mode eff = resolve_mode(
            ctx, any_priv,
            auto_work_with_floor(params->batch, params->dim,
                                 ODE_AUTO_ADJOINT_CPU_MIN_DIM),
            ODE_AUTO_GPU_MIN_WORK_ADJOINT);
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
                // Pre-allocate cached host scratch BEFORE creating/encoding CB!
                if (ctx->het_dw64_cap < np) {
                    double *nd = (double *)realloc(ctx->het_dw64,
                                                   np * sizeof(double));
                    if (nd == NULL) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                    ctx->het_dw64 = nd;
                    ctx->het_dw64_cap = np;
                }
                double *cpu_dw64 = ctx->het_dw64;
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_adjoint_sc(
                    ctx, cb, sc, z0_buf, 0u, tgt_buf, 0u, w_buf, 0u, z1_buf,
                    0u, dz0_buf, 0u, dw_buf, 0u, nil, 0u,
                    sc->_sh[ODE_SC_SH_STAT], 0u, params, 0u, g);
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
                    int nonfin = 0;
                    for (size_t k = 0u; k < np; k++) {
                        float v = (float)((double)dw_out[k] + cpu_dw64[k]);
                        dw_out[k] = v;
                        if (!isfinite(v)) nonfin = 1;
                    }
                    double tot_l = gpu_mean_l + cpu_lsum;
                    float tot_lf = (float)tot_l;
                    if (!isfinite(tot_l) || !isfinite(tot_lf)) nonfin = 1;
                    if (loss_buf != nil) {
                        *((float *)loss_buf.contents) = tot_lf;
                    }
                    if (nonfin) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        const int used_wait_ts = (sig == 0ull);
                        uint64_t lns =
                            (used_wait_ts && gpu_ns > 0.0)
                                ? measure_gpu_launch_ns(
                                      cb, wall, (uint64_t)gpu_ns, cpu_ns)
                                : 0ull;
                        hetero_record(ctx, ODE_OP_ADJOINT, key, (double)g,
                                      (double)(params->batch - g),
                                      (uint64_t)gpu_ns, cpu_ns, lns,
                                      used_wait_ts);
                        if (info != NULL) {
                            memset(info, 0, sizeof *info);
                            info->gpu_batch = g;
                            info->cpu_batch = params->batch - g;
                            info->mean_loss = tot_l;
                            info->gpu_ns = gpu_ns;
                        }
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

        const bm_ode_mode eff = resolve_mode(ctx, any_priv, params->n_paths,
                                             ODE_AUTO_GPU_MIN_BATCH_SDE);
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
                    int nonfin = 0;
                    for (uint32_t d = 0u; d < params->dim; d++) {
                        double tot = (double)hdx[2u * d] +
                                     (double)hdx[2u * d + 1u] + cpu_dx[d];
                        mdx[d] = tot * inv_n;
                        float mv = (float)((double)x0[d] + mdx[d]);
                        mean_out[d] = mv;
                        if (!isfinite(mv)) nonfin = 1;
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
                                float cvf = (float)cv;
                                cov_out[k] = cvf;
                                if (!isfinite(cvf)) nonfin = 1;
                            }
                        }
                    }
                    if (nonfin) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        const int used_wait_ts = (sig == 0ull);
                        uint64_t lns =
                            (used_wait_ts && gpu_ns > 0.0)
                                ? measure_gpu_launch_ns(
                                      cb, wall, (uint64_t)gpu_ns, cpu_ns)
                                : 0ull;
                        hetero_record(ctx, ODE_OP_SDE, key, (double)g,
                                      (double)(params->n_paths - g),
                                      (uint64_t)gpu_ns, cpu_ns, lns,
                                      used_wait_ts);
                        if (info != NULL) {
                            memset(info, 0, sizeof *info);
                            info->gpu_batch = g;
                            info->cpu_batch = params->n_paths - g;
                            info->gpu_ns = gpu_ns;
                        }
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
