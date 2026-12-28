// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/mcmc.h>
#include <baremetal/timing.h>

#include "gpu_gemm.h"

// Hidden CPU range-slice helpers defined in src/cpu_mcmc.c for whole-machine
// unified-memory execution.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_hmc_range(const bm_mcmc_model_desc *model,
                      const bm_mcmc_cpu_model *data, const float *inv_mass,
                      const float *q_init, float *q_final, float *draws_out,
                      float *accept_out, const bm_mcmc_hmc_params *params,
                      uint32_t c_start, uint32_t c_end, double *acc_sum_out,
                      double *step_sum_out, double *dh_sum_out,
                      uint32_t *div_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_nuts_range(const bm_mcmc_model_desc *model,
                       const bm_mcmc_cpu_model *data, const float *inv_mass,
                       const float *q_init, float *q_final, float *draws_out,
                       float *accept_out, uint32_t *depth_out,
                       const bm_mcmc_nuts_params *params, uint32_t c_start,
                       uint32_t c_end, double *acc_sum_out,
                       double *depth_sum_out, double *steps_sum_out,
                       double *eps_sum_out, uint32_t *div_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_svgd_iter_range(const float *X, const float *V, float *X_next,
                            float *acc_buf, uint32_t M, uint32_t D,
                            uint32_t i_start, uint32_t i_end, float h,
                            const bm_mcmc_svgd_params *params,
                            uint32_t iter_idx, double *phi2_out,
                            uint32_t *nf_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_pt_mala_range(const bm_mcmc_model_desc *model,
                          const bm_mcmc_cpu_model *data, const float *betas,
                          const float *steps, const float *q_init,
                          float *q_final, float *cold_draws_out,
                          float *accept_out, const bm_mcmc_pt_mala_params *p,
                          uint32_t e_start, uint32_t e_end, double *swap_acc,
                          double *swap_att, double *cold_acc_out,
                          double *cold_u_out, uint32_t *nf_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mcmc_diagnostics_range(const float *draws, float *rhat_out,
                              float *ess_out, float *mean_out, float *var_out,
                              const bm_mcmc_diag_params *params,
                              uint32_t d_start, uint32_t d_end,
                              double *max_rhat_out, double *min_ess_out,
                              uint32_t *nf_out);

#define MCMC_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define MCMC_HETERO_CAL_CALLS 7u
#define MCMC_HETERO_WINDOW 64u
#define MCMC_HETERO_SPLIT_TOL 1.25
#define MCMC_HETERO_STALE_RATIO 1.15
#define MCMC_HETERO_STALE_SAMPLES 3u
#define MCMC_HETERO_LIVE_SAMPLES 5u
// Below this whole-input time a call is cheap enough that the ladder's repeat
// samples cost more than the cold start they correct.
#define MCMC_HETERO_CHEAP_NS 1000000.0
#define MCMC_HETERO_RATE_WEIGHT 0.5
#define MCMC_HETERO_SNAP_RATIO 1.15
#define MCMC_HETERO_OH_CAP_NS 80000ull
#define MCMC_HETERO_HYSTERESIS 0.02
#define MCMC_HETERO_MIN_FRAC 0.0625
#define MCMC_HETERO_MAX_FRAC 0.96
#define MCMC_MAX_ELEMS ((size_t)1u << 30)
#define MCMC_SVGD_MED_SUB 128u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_mcmc_mode m)
{
    return m >= BM_MCMC_AUTO && m <= BM_MCMC_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int mul_overflow_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t a = stride_bytes & 127ull;
    uint64_t b = 128ull;
    while (a != 0ull) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 128ull / b;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return 1ull;
    uint64_t x = a, y = b;
    while (y != 0ull) {
        uint64_t t = x % y;
        x = y;
        y = t;
    }
    return (a / x) * b;
}

static inline uint64_t shape_key_mcmc(uint32_t a, uint32_t b, uint32_t c,
                                      uint32_t d)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs (100% Layout-Matched)
// ---------------------------------------------------------------------------

typedef struct gpu_mcmc_model_p {
    uint32_t kind;
    uint32_t dim;
    uint32_t n_data;
    uint32_t n_components;
    float prior_prec;
    float param_a;
    float param_b;
    float param_c;
    uint32_t flags; // bit0=has_mu, bit1=has_prec, bit2=has_gmm_iv, bit3=has_gmm_lw
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_mcmc_model_p;

typedef struct gpu_mcmc_hmc_p {
    gpu_mcmc_model_p m;
    uint32_t n_chains;
    uint32_t c_offset;
    uint32_t n_draws;
    uint32_t n_warmup;
    uint32_t n_leapfrog;
    float step_size;
    float target_accept;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t hflags; // bit0=adapt, bit1=no_mh, bit2=has_im, bit3=has_draws, bit4=has_accept, bit5=has_summary
    uint32_t total_chains;
    uint32_t step_idx;
} gpu_mcmc_hmc_p;

typedef struct gpu_mcmc_logreg_p {
    uint32_t n_chains;
    uint32_t dim;
    uint32_t n_data;
    uint32_t n_splits;
    float prior_prec;
    uint32_t add_prior;
    uint32_t pad0;
    uint32_t pad1;
} gpu_mcmc_logreg_p;

typedef struct gpu_mcmc_nuts_p {
    gpu_mcmc_model_p m;
    uint32_t n_chains;
    uint32_t c_offset;
    uint32_t n_draws;
    uint32_t n_warmup;
    uint32_t max_depth;
    float step_size;
    float target_accept;
    float max_delta_h;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t nflags; // bit0=adapt, bit1=has_im, bit2=has_draws, bit3=has_accept, bit4=has_depth, bit5=has_summary
    uint32_t total_chains;
} gpu_mcmc_nuts_p;

typedef struct gpu_mcmc_svgd_p {
    gpu_mcmc_model_p m;
    uint32_t n_particles;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t opt;
    float step_size;
    float fixed_h;
    float rms_alpha;
    float rms_eps;
    uint32_t iter_idx;
    uint32_t sflags; // bit0=has_acc, bit1=last_iter, bit2=has_summary
    uint32_t pad0;
    uint32_t pad1;
} gpu_mcmc_svgd_p;

typedef struct gpu_mcmc_pt_p {
    gpu_mcmc_model_p m;
    uint32_t n_ensembles;
    uint32_t e_offset;
    uint32_t n_replicas;
    uint32_t n_steps;
    uint32_t n_warmup;
    uint32_t swap_interval;
    float step_size;
    float min_beta;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t pflags; // bit0=has_betas, bit1=has_steps, bit2=has_cold, bit3=has_accept, bit4=has_swap, bit5=has_summary
    uint32_t step_idx;
    uint32_t swap_parity;
    uint32_t total_ensembles;
} gpu_mcmc_pt_p;

typedef struct gpu_mcmc_diag_p {
    uint32_t n_chains;
    uint32_t n_draws;
    uint32_t dim;
    uint32_t half_n;
    uint32_t fft_len;
    uint32_t d_start;
    uint32_t d_count;
    uint32_t dflags; // bit0=has_mean, bit1=has_var, bit2=has_summary
    uint32_t stage_m;
    uint32_t inv_flag;
    uint32_t pad0;
    uint32_t pad1;
} gpu_mcmc_diag_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal 3.1 Shaders (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *mcmc_metal_source(void)
{
    NSMutableString *src = [NSMutableString stringWithCapacity:96000];
    [src appendString:@
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "struct ModelP {\n"
        "    uint kind; uint dim; uint n_data; uint n_components;\n"
        "    float prior_prec; float param_a; float param_b; float param_c;\n"
        "    uint flags; uint pad0; uint pad1; uint pad2;\n"
        "};\n"
        "struct HmcP {\n"
        "    ModelP m;\n"
        "    uint n_chains; uint c_offset; uint n_draws; uint n_warmup;\n"
        "    uint n_leapfrog; float step_size; float target_accept;\n"
        "    uint seed_lo; uint seed_hi; uint hflags;\n"
        "    uint total_chains; uint step_idx;\n"
        "};\n"
        "struct LogRegP {\n"
        "    uint n_chains; uint dim; uint n_data; uint n_splits;\n"
        "    float prior_prec; uint add_prior; uint pad0; uint pad1;\n"
        "};\n"
        "struct NutsP {\n"
        "    ModelP m;\n"
        "    uint n_chains; uint c_offset; uint n_draws; uint n_warmup;\n"
        "    uint max_depth; float step_size; float target_accept; float max_delta_h;\n"
        "    uint seed_lo; uint seed_hi; uint nflags; uint total_chains;\n"
        "};\n"
        "struct SvgdP {\n"
        "    ModelP m;\n"
        "    uint n_particles; uint i_start; uint i_end; uint opt;\n"
        "    float step_size; float fixed_h; float rms_alpha; float rms_eps;\n"
        "    uint iter_idx; uint sflags; uint pad0; uint pad1;\n"
        "};\n"
        "struct PtP {\n"
        "    ModelP m;\n"
        "    uint n_ensembles; uint e_offset; uint n_replicas; uint n_steps;\n"
        "    uint n_warmup; uint swap_interval; float step_size; float min_beta;\n"
        "    uint seed_lo; uint seed_hi; uint pflags;\n"
        "    uint step_idx; uint swap_parity; uint total_ensembles;\n"
        "};\n"
        "struct DiagP {\n"
        "    uint n_chains; uint n_draws; uint dim; uint half_n;\n"
        "    uint fft_len; uint d_start; uint d_count; uint dflags;\n"
        "    uint stage_m; uint inv_flag; uint pad0; uint pad1;\n"
        "};\n"
        "\n"
        "static inline float mcmc_exp(float x) {\n"
        "    if (!(x == x)) return x;\n"
        "    if (x >= 88.72283935546875f) return INFINITY;\n"
        "    if (x <= -87.3365478515625f) return 0.0f;\n"
        "    return exp2(x * 1.4426950408889634f);\n"
        "}\n"
        "static inline float mcmc_log(float x) {\n"
        "    if (!(x == x) || x < 0.0f) return NAN;\n"
        "    if (x == 0.0f) return -INFINITY;\n"
        "    if (!isfinite(x)) return INFINITY;\n"
        "    return log2(x) * 0.6931471805599453f;\n"
        "}\n"
        "static inline float mcmc_log1p_pos(float e) {\n"
        "    if (e < 1e-3f) {\n"
        "        return e * fma(e, fma(e, 0.3333333333f, -0.5f), 1.0f);\n"
        "    }\n"
        "    return log2(1.0f + e) * 0.6931471805599453f;\n"
        "}\n"
        "static inline void mcmc_softplus_sigmoid(float z, thread float &sp, thread float &sig) {\n"
        "    float az = fabs(z);\n"
        "    float e = exp2(-az * 1.4426950408889634f);\n"
        "    float inv1pe = 1.0f / (1.0f + e);\n"
        "    sig = (z >= 0.0f) ? inv1pe : (e * inv1pe);\n"
        "    sp = max(z, 0.0f) + mcmc_log1p_pos(e);\n"
        "}\n"
        "static inline void mcmc_sincos_2pi(float u, thread float &so, thread float &co) {\n"
        "    float u4 = u * 4.0f;\n"
        "    float qf = rint(u4);\n"
        "    float r = (u4 - qf) * 1.5707963267948966f;\n"
        "    float c;\n"
        "    float s = sincos(r, c);\n"
        "    uint qq = uint(int(qf)) & 3u;\n"
        "    if (qq == 0u) { so = s; co = c; }\n"
        "    else if (qq == 1u) { so = c; co = -s; }\n"
        "    else if (qq == 2u) { so = -s; co = -c; }\n"
        "    else { so = -c; co = s; }\n"
        "}\n"
        "static inline float mcmc_log_add_exp(float a, float b) {\n"
        "    if (a == -INFINITY) return b;\n"
        "    if (b == -INFINITY) return a;\n"
        "    float hi = max(a, b);\n"
        "    float d = fabs(a - b);\n"
        "    return hi + mcmc_log1p_pos(mcmc_exp(-d));\n"
        "}\n"
        "static inline uint4 philox4x32_10(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {\n"
        "    for (uint s = 0u; s < 10u; s++) {\n"
        "        ulong p0 = ulong(0xD2511F53u) * ulong(c0);\n"
        "        ulong p1 = ulong(0xCD9E8D57u) * ulong(c2);\n"
        "        uint hi0 = uint(p0 >> 32u); uint lo0 = uint(p0);\n"
        "        uint hi1 = uint(p1 >> 32u); uint lo1 = uint(p1);\n"
        "        c0 = hi1 ^ c1 ^ k0; c1 = lo1;\n"
        "        c2 = hi0 ^ c3 ^ k1; c3 = lo0;\n"
        "        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "static inline float u32_to_u01_open(uint r) {\n"
        "    return fma(float(r >> 9u), 1.1920928955078125e-7f, 5.9604644775390625e-8f);\n"
        "}\n"
        "static inline float4 box_muller_4(uint4 r) {\n"
        "    float u0 = u32_to_u01_open(r.x);\n"
        "    float u1 = u32_to_u01_open(r.y);\n"
        "    float u2 = u32_to_u01_open(r.z);\n"
        "    float u3 = u32_to_u01_open(r.w);\n"
        "    float rad0 = precise::sqrt(-2.0f * mcmc_log(u0));\n"
        "    float rad1 = precise::sqrt(-2.0f * mcmc_log(u2));\n"
        "    float s0, c0, s1, c1;\n"
        "    mcmc_sincos_2pi(u1, s0, c0);\n"
        "    mcmc_sincos_2pi(u3, s1, c1);\n"
        "    return float4(rad0 * c0, rad0 * s0, rad1 * c1, rad1 * s1);\n"
        "}\n"
        "static inline float2 two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 dd_add(float2 a, float b) {\n"
        "    float2 s = two_sum(a.x, b);\n"
        "    return two_sum(s.x, a.y + s.y);\n"
        "}\n"
        "static inline float2 dd_add2(float2 a, float2 b) {\n"
        "    float2 s = two_sum(a.x, b.x);\n"
        "    return two_sum(s.x, (a.y + b.y) + s.y);\n"
        "}\n"
        "static inline float2 simd_dd_sum(float2 v) {\n"
        "    for (ushort d = 16; d > 0; d >>= 1) {\n"
        "        float2 o = float2(simd_shuffle_down(v.x, d), simd_shuffle_down(v.y, d));\n"
        "        v = dd_add2(v, o);\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "static inline float sg_eval_potential(\n"
        "    constant ModelP &M, device const float *mu, device const float *prec,\n"
        "    device const float *x_data, device const float *y_data,\n"
        "    device const float *gmm_means, device const float *gmm_iv,\n"
        "    device const float *gmm_lw, device const float *q, device float *g,\n"
        "    uint sg_i) {\n"
        "    uint D = M.dim;\n"
        "    if (M.kind == 0u) {\n"
        "        float acc = 0.0f;\n"
        "        for (uint j = sg_i; j < D; j += 32u) {\n"
        "            float r = ((M.flags & 1u) != 0u) ? (q[j] - mu[j]) : q[j];\n"
        "            float pr = ((M.flags & 2u) != 0u) ? prec[j] : 1.0f;\n"
        "            float gj = pr * r;\n"
        "            g[j] = gj;\n"
        "            acc = fma(r, gj, acc);\n"
        "        }\n"
        "        return 0.5f * simd_sum(acc);\n"
        "    } else if (M.kind == 1u) {\n"
        "        float u_acc = 0.0f;\n"
        "        for (uint row = sg_i; row < D; row += 32u) {\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < D; k++) {\n"
        "                float rk = ((M.flags & 1u) != 0u) ? (q[k] - mu[k]) : q[k];\n"
        "                s = fma(prec[ulong(k) * ulong(D) + row], rk, s);\n"
        "            }\n"
        "            g[row] = s;\n"
        "            float rrow = ((M.flags & 1u) != 0u) ? (q[row] - mu[row]) : q[row];\n"
        "            u_acc = fma(rrow, s, u_acc);\n"
        "        }\n"
        "        return 0.5f * simd_sum(u_acc);\n"
        "    } else if (M.kind == 2u) {\n"
        "        float pp = M.prior_prec;\n"
        "        float q2 = 0.0f;\n"
        "        for (uint j = sg_i; j < D; j += 32u) {\n"
        "            float qj = q[j];\n"
        "            g[j] = pp * qj;\n"
        "            q2 = fma(qj, qj, q2);\n"
        "        }\n"
        "        float u_sum = 0.5f * pp * simd_sum(q2);\n"
        "        for (uint i = 0u; i < M.n_data; i++) {\n"
        "            ulong xb = ulong(i) * ulong(D);\n"
        "            float z_part = 0.0f;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                z_part = fma(x_data[xb + j], q[j], z_part);\n"
        "            }\n"
        "            float z = simd_sum(z_part);\n"
        "            float sp, sig;\n"
        "            mcmc_softplus_sigmoid(z, sp, sig);\n"
        "            float yi = y_data[i];\n"
        "            u_sum += (sp - yi * z);\n"
        "            float r = sig - yi;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                g[j] = fma(r, x_data[xb + j], g[j]);\n"
        "            }\n"
        "        }\n"
        "        return u_sum;\n"
        "    } else if (M.kind == 3u) {\n"
        "        float a = M.param_a == 0.0f ? 1.0f : M.param_a;\n"
        "        float b = M.param_b == 0.0f ? 10.0f : M.param_b;\n"
        "        float c = M.param_c;\n"
        "        uint pairs = D >> 1u;\n"
        "        float u_part = 0.0f;\n"
        "        for (uint k = sg_i; k < pairs; k += 32u) {\n"
        "            float x = q[2u * k]; float y = q[2u * k + 1u];\n"
        "            float dx = x - c; float dy = y - x * x;\n"
        "            u_part += 0.5f * a * dx * dx + 0.5f * b * dy * dy;\n"
        "            g[2u * k] = a * dx - 2.0f * b * x * dy;\n"
        "            g[2u * k + 1u] = b * dy;\n"
        "        }\n"
        "        if ((D & 1u) != 0u && sg_i == 0u) {\n"
        "            float x = q[D - 1u];\n"
        "            u_part += 0.5f * a * x * x;\n"
        "            g[D - 1u] = a * x;\n"
        "        }\n"
        "        return simd_sum(u_part);\n"
        "    } else if (M.kind == 4u) {\n"
        "        float sv = M.param_a == 0.0f ? 3.0f : M.param_a;\n"
        "        float inv_sv2 = 1.0f / (sv * sv);\n"
        "        float v = q[0];\n"
        "        float ev = mcmc_exp(-v);\n"
        "        float sx2 = 0.0f;\n"
        "        for (uint j = 1u + sg_i; j < D; j += 32u) {\n"
        "            float x = q[j];\n"
        "            sx2 = fma(x, x, sx2);\n"
        "            g[j] = ev * x;\n"
        "        }\n"
        "        float sum_x2 = simd_sum(sx2);\n"
        "        float quad = sum_x2 == 0.0f ? 0.0f : 0.5f * ev * sum_x2;\n"
        "        float dm1 = float(D - 1u);\n"
        "        if (sg_i == 0u) g[0] = v * inv_sv2 + 0.5f * dm1 - quad;\n"
        "        return 0.5f * v * v * inv_sv2 + 0.5f * dm1 * v + quad;\n"
        "    } else {\n"
        "        uint K = M.n_components;\n"
        "        float half_d = 0.5f * float(D);\n"
        "        float max_ell = -INFINITY;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            ulong mb = ulong(k) * ulong(D);\n"
        "            float d2p = 0.0f;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                float diff = q[j] - gmm_means[mb + j];\n"
        "                d2p = fma(diff, diff, d2p);\n"
        "            }\n"
        "            float d2 = simd_sum(d2p);\n"
        "            float tau = ((M.flags & 4u) != 0u) ? gmm_iv[k] : 1.0f;\n"
        "            float lw0 = ((M.flags & 8u) != 0u) ? gmm_lw[k] : 0.0f;\n"
        "            float ek = lw0 + half_d * mcmc_log(tau) - 0.5f * tau * d2;\n"
        "            max_ell = max(max_ell, ek);\n"
        "        }\n"
        "        float sum_e = 0.0f;\n"
        "        for (uint j = sg_i; j < D; j += 32u) g[j] = 0.0f;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            ulong mb = ulong(k) * ulong(D);\n"
        "            float d2p = 0.0f;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                float diff = q[j] - gmm_means[mb + j];\n"
        "                d2p = fma(diff, diff, d2p);\n"
        "            }\n"
        "            float d2 = simd_sum(d2p);\n"
        "            float tau = ((M.flags & 4u) != 0u) ? gmm_iv[k] : 1.0f;\n"
        "            float lw0 = ((M.flags & 8u) != 0u) ? gmm_lw[k] : 0.0f;\n"
        "            float ek = lw0 + half_d * mcmc_log(tau) - 0.5f * tau * d2;\n"
        "            float w = mcmc_exp(ek - max_ell);\n"
        "            sum_e += w;\n"
        "            float coeff = w * tau;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                g[j] = fma(coeff, q[j] - gmm_means[mb + j], g[j]);\n"
        "            }\n"
        "        }\n"
        "        float inv_s = 1.0f / sum_e;\n"
        "        for (uint j = sg_i; j < D; j += 32u) g[j] *= inv_s;\n"
        "        return -(max_ell + mcmc_log(sum_e));\n"
        "    }\n"
        "}\n"
        "static inline float sg_sample_momentum(uint cid, uint step_idx, uint k0, uint k1,\n"
        "                                       uint D, bool has_im, device const float *im,\n"
        "                                       device float *p, uint sg_i) {\n"
        "    uint n_blocks = (D + 3u) >> 2u;\n"
        "    float ke_part = 0.0f;\n"
        "    for (uint b = sg_i; b < n_blocks; b += 32u) {\n"
        "        float4 z = box_muller_4(philox4x32_10(cid, step_idx, 0u, b, k0, k1));\n"
        "        uint base = b << 2u;\n"
        "        float zv[4] = {z.x, z.y, z.z, z.w};\n"
        "        for (uint t = 0u; t < 4u && base + t < D; t++) {\n"
        "            uint j = base + t;\n"
        "            float x = zv[t];\n"
        "            p[j] = has_im ? (x * (1.0f / precise::sqrt(im[j]))) : x;\n"
        "            ke_part = fma(0.5f * x, x, ke_part);\n"
        "        }\n"
        "    }\n"
        "    return simd_sum(ke_part);\n"
        "}\n"
    ];
    [src appendString:@
        "kernel void mcmc_zero_f32(device float *buf [[buffer(0)]],\n"
        "                          constant uint &n [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0.0f;\n"
        "}\n"
        "kernel void mcmc_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                          constant uint &n [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        // Fused single-dispatch simdgroup_matrix HMC for MVN_PREC (D <= 64).
        // 32 chains / TG, 128 threads (4 simdgroups), 4 threads per chain.
        "kernel void mcmc_hmc_mvn64_sg_f32(\n"
        "    constant HmcP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *inv_mass [[buffer(3)]],\n"
        "    device const float *q_init [[buffer(4)]],\n"
        "    device float *q_final [[buffer(5)]],\n"
        "    device float *draws_out [[buffer(6)]],\n"
        "    device float *accept_out [[buffer(7)]],\n"
        "    device float *stat_out [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float smP[64 * 68];\n"
        "    threadgroup float smR[32 * 68];\n"
        "    threadgroup float smMu[64];\n"
        "    threadgroup float smIM[64];\n"
        "    threadgroup float smInvSqrtIM[64];\n"
        "    uint D = P.m.dim;\n"
        "    bool has_mu = (P.m.flags & 1u) != 0u;\n"
        "    bool adapt = (P.hflags & 1u) != 0u;\n"
        "    bool no_mh = (P.hflags & 2u) != 0u;\n"
        "    bool has_im = (P.hflags & 4u) != 0u;\n"
        "    bool has_draws = (P.hflags & 8u) != 0u;\n"
        "    bool has_acc = (P.hflags & 16u) != 0u;\n"
        "    for (uint idx = lid; idx < 64u * 64u; idx += 128u) {\n"
        "        uint k = idx >> 6u;\n"
        "        uint j = idx & 63u;\n"
        "        smP[k * 68u + j] = (j < D && k < D) ? prec[k * D + j] : 0.0f;\n"
        "    }\n"
        "    if (lid < 64u) {\n"
        "        bool vj = lid < D;\n"
        "        smMu[lid] = (vj && has_mu) ? mu[lid] : 0.0f;\n"
        "        float imv = (vj && has_im) ? inv_mass[lid] : 1.0f;\n"
        "        smIM[lid] = imv;\n"
        "        smInvSqrtIM[lid] = 1.0f / precise::sqrt(imv);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint row = lid >> 2u;\n"
        "    uint col4 = lid & 3u;\n"
        "    uint cbase = col4 * 16u;\n"
        "    uint c_local = tgid * 32u + row;\n"
        "    bool valid_c = c_local < P.n_chains;\n"
        "    uint cid = P.c_offset + c_local;\n"
        "    float q_cur[16], g_cur[16], q_prop[16], p_mom[16];\n"
        "    for (uint t = 0u; t < 16u; t++) {\n"
        "        uint j = cbase + t;\n"
        "        bool vj = j < D;\n"
        "        q_cur[t] = (valid_c && vj) ? q_init[ulong(cid) * ulong(D) + j] : 0.0f;\n"
        "        smR[row * 68u + j] = (valid_c && vj) ? (q_cur[t] - smMu[j]) : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint k_tiles = (D + 7u) >> 3u;\n"
        "    {\n"
        "        simdgroup_float8x8 acc[8];\n"
        "        for (uint nb = 0u; nb < 8u; nb++) acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        for (uint kt = 0u; kt < k_tiles; kt++) {\n"
        "            simdgroup_float8x8 a;\n"
        "            simdgroup_load(a, smR + sg_id * 8u * 68u + kt * 8u, 68u);\n"
        "            for (uint nb = 0u; nb < 8u; nb++) {\n"
        "                simdgroup_float8x8 b;\n"
        "                simdgroup_load(b, smP + kt * 8u * 68u + nb * 8u, 68u);\n"
        "                simdgroup_multiply_accumulate(acc[nb], a, b, acc[nb]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint nb = 0u; nb < 8u; nb++) {\n"
        "            simdgroup_store(acc[nb], smR + sg_id * 8u * 68u + nb * 8u, 68u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float u_part = 0.0f;\n"
        "    for (uint t = 0u; t < 16u; t++) {\n"
        "        uint j = cbase + t;\n"
        "        float gv = (j < D) ? smR[row * 68u + j] : 0.0f;\n"
        "        g_cur[t] = gv;\n"
        "        if (j < D) u_part = fma(q_cur[t] - smMu[j], gv, u_part);\n"
        "    }\n"
        "    u_part += simd_shuffle_xor(u_part, 1);\n"
        "    u_part += simd_shuffle_xor(u_part, 2);\n"
        "    float u_cur = 0.5f * u_part;\n"
        "\n"
        "    float dt = P.step_size;\n"
        "    float mu_da = mcmc_log(10.0f * dt);\n"
        "    float log_eps_bar = mcmc_log(dt);\n"
        "    float h_bar = 0.0f;\n"
        "    float chain_acc = 0.0f;\n"
        "    float chain_dh = 0.0f;\n"
        "    uint chain_div = 0u;\n"
        "    uint total_steps = P.n_warmup + P.n_draws;\n"
        "    for (uint s = 0u; s < total_steps; s++) {\n"
        "        float ke0_p = 0.0f;\n"
        "        for (uint b4 = 0u; b4 < 4u; b4++) {\n"
        "            uint blk = col4 * 4u + b4;\n"
        "            float4 z = box_muller_4(philox4x32_10(cid, s, 0u, blk, P.seed_lo, P.seed_hi));\n"
        "            float zv[4] = {z.x, z.y, z.z, z.w};\n"
        "            for (uint w = 0u; w < 4u; w++) {\n"
        "                uint t = b4 * 4u + w;\n"
        "                uint j = cbase + t;\n"
        "                if (j < D) {\n"
        "                    float x = zv[w];\n"
        "                    p_mom[t] = x * smInvSqrtIM[j];\n"
        "                    ke0_p = fma(0.5f * x, x, ke0_p);\n"
        "                } else {\n"
        "                    p_mom[t] = 0.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        ke0_p += simd_shuffle_xor(ke0_p, 1);\n"
        "        ke0_p += simd_shuffle_xor(ke0_p, 2);\n"
        "        float h0 = u_cur + ke0_p;\n"
        "        float half_dt = 0.5f * dt;\n"
        "        for (uint t = 0u; t < 16u; t++) {\n"
        "            q_prop[t] = q_cur[t];\n"
        "            p_mom[t] = fma(-half_dt, g_cur[t], p_mom[t]);\n"
        "        }\n"
        "        float u_prop = u_cur;\n"
        "        for (uint lf = 0u; lf < P.n_leapfrog; lf++) {\n"
        "            for (uint t = 0u; t < 16u; t++) {\n"
        "                uint j = cbase + t;\n"
        "                if (j < D) {\n"
        "                    q_prop[t] = fma(dt, smIM[j] * p_mom[t], q_prop[t]);\n"
        "                    smR[row * 68u + j] = valid_c ? (q_prop[t] - smMu[j]) : 0.0f;\n"
        "                } else {\n"
        "                    smR[row * 68u + j] = 0.0f;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            simdgroup_float8x8 acc[8];\n"
        "            for (uint nb = 0u; nb < 8u; nb++) acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            for (uint kt = 0u; kt < k_tiles; kt++) {\n"
        "                simdgroup_float8x8 a;\n"
        "                simdgroup_load(a, smR + sg_id * 8u * 68u + kt * 8u, 68u);\n"
        "                for (uint nb = 0u; nb < 8u; nb++) {\n"
        "                    simdgroup_float8x8 b;\n"
        "                    simdgroup_load(b, smP + kt * 8u * 68u + nb * 8u, 68u);\n"
        "                    simdgroup_multiply_accumulate(acc[nb], a, b, acc[nb]);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint nb = 0u; nb < 8u; nb++) {\n"
        "                simdgroup_store(acc[nb], smR + sg_id * 8u * 68u + nb * 8u, 68u);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float kick = (lf + 1u < P.n_leapfrog) ? -dt : -half_dt;\n"
        "            float up_p = 0.0f;\n"
        "            for (uint t = 0u; t < 16u; t++) {\n"
        "                uint j = cbase + t;\n"
        "                float gv = (j < D) ? smR[row * 68u + j] : 0.0f;\n"
        "                p_mom[t] = fma(kick, gv, p_mom[t]);\n"
        "                if (lf + 1u == P.n_leapfrog && j < D) {\n"
        "                    up_p = fma(q_prop[t] - smMu[j], gv, up_p);\n"
        "                }\n"
        "            }\n"
        "            if (lf + 1u == P.n_leapfrog) {\n"
        "                up_p += simd_shuffle_xor(up_p, 1);\n"
        "                up_p += simd_shuffle_xor(up_p, 2);\n"
        "                u_prop = 0.5f * up_p;\n"
        "            }\n"
        "        }\n"
        "        float ke1_p = 0.0f;\n"
        "        for (uint t = 0u; t < 16u; t++) {\n"
        "            uint j = cbase + t;\n"
        "            if (j < D) ke1_p = fma(0.5f * smIM[j] * p_mom[t], p_mom[t], ke1_p);\n"
        "        }\n"
        "        ke1_p += simd_shuffle_xor(ke1_p, 1);\n"
        "        ke1_p += simd_shuffle_xor(ke1_p, 2);\n"
        "        float h1 = u_prop + ke1_p;\n"
        "        float dh = h1 - h0;\n"
        "        bool is_div = (!isfinite(h1) || !isfinite(dh) || dh > 1000.0f);\n"
        "        float alpha = is_div ? 0.0f : (dh <= 0.0f ? 1.0f : mcmc_exp(-dh));\n"
        "        bool accept = false;\n"
        "        if (no_mh) {\n"
        "            accept = isfinite(h1);\n"
        "        } else if (!is_div) {\n"
        "            uint4 ur = philox4x32_10(cid, s, 1u, 0u, P.seed_lo, P.seed_hi);\n"
        "            float u_mh = u32_to_u01_open(ur.x);\n"
        "            accept = (dh <= 0.0f || mcmc_log(u_mh) < -dh);\n"
        "        }\n"
        "        if (accept) {\n"
        "            for (uint t = 0u; t < 16u; t++) {\n"
        "                uint j = cbase + t;\n"
        "                q_cur[t] = q_prop[t];\n"
        "                g_cur[t] = (j < D) ? smR[row * 68u + j] : 0.0f;\n"
        "            }\n"
        "            u_cur = u_prop;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (s < P.n_warmup) {\n"
        "            if (adapt) {\n"
        "                float m_it = float(s + 1u);\n"
        "                float w = 1.0f / (m_it + 10.0f);\n"
        "                h_bar = (1.0f - w) * h_bar + w * (P.target_accept - alpha);\n"
        "                float log_eps = mu_da - (precise::sqrt(m_it) / 0.05f) * h_bar;\n"
        "                float eta = mcmc_exp(-0.75f * mcmc_log(m_it));\n"
        "                log_eps_bar = eta * log_eps + (1.0f - eta) * log_eps_bar;\n"
        "                dt = mcmc_exp(clamp(log_eps, -12.0f, 4.0f));\n"
        "                if (s + 1u == P.n_warmup) dt = mcmc_exp(clamp(log_eps_bar, -12.0f, 4.0f));\n"
        "            }\n"
        "        } else {\n"
        "            uint di = s - P.n_warmup;\n"
        "            chain_acc += alpha;\n"
        "            if (isfinite(dh)) chain_dh += fabs(dh);\n"
        "            if (is_div) chain_div++;\n"
        "            if (has_draws && valid_c) {\n"
        "                ulong db = (ulong(cid) * ulong(P.n_draws) + ulong(di)) * ulong(D);\n"
        "                for (uint t = 0u; t < 16u; t++) {\n"
        "                    uint j = cbase + t;\n"
        "                    if (j < D) draws_out[db + j] = q_cur[t];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (valid_c) {\n"
        "        ulong qb = ulong(cid) * ulong(D);\n"
        "        for (uint t = 0u; t < 16u; t++) {\n"
        "            uint j = cbase + t;\n"
        "            if (j < D) q_final[qb + j] = q_cur[t];\n"
        "        }\n"
        "        if (col4 == 0u) {\n"
        "            float ma = chain_acc / float(P.n_draws);\n"
        "            if (has_acc) accept_out[cid] = ma;\n"
        "            stat_out[ulong(c_local) * 4ul + 0ul] = ma;\n"
        "            stat_out[ulong(c_local) * 4ul + 1ul] = dt;\n"
        "            stat_out[ulong(c_local) * 4ul + 2ul] = chain_dh;\n"
        "            stat_out[ulong(c_local) * 4ul + 3ul] = float(chain_div);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        // Fused single-dispatch simdgroup_matrix HMC for MVN_PREC (64 < D <= 128).
        // 64 chains / TG, 512 threads (16 simdgroups = 4x4), K=32 tiling, exact 32 KiB TG SRAM.
        "kernel void mcmc_hmc_mvn128_sg_f32(\n"
        "    constant HmcP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *inv_mass [[buffer(3)]],\n"
        "    device const float *q_init [[buffer(4)]],\n"
        "    device float *q_final [[buffer(5)]],\n"
        "    device float *draws_out [[buffer(6)]],\n"
        "    device float *accept_out [[buffer(7)]],\n"
        "    device float *stat_out [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float smBuf[64 * 128];\n"
        "    threadgroup float *smA = smBuf;\n"
        "    threadgroup float *smB = smBuf + 64u * 36u;\n"
        "    uint D = P.m.dim;\n"
        "    bool has_mu = (P.m.flags & 1u) != 0u;\n"
        "    bool adapt = (P.hflags & 1u) != 0u;\n"
        "    bool no_mh = (P.hflags & 2u) != 0u;\n"
        "    bool has_im = (P.hflags & 4u) != 0u;\n"
        "    bool has_draws = (P.hflags & 8u) != 0u;\n"
        "    bool has_acc = (P.hflags & 16u) != 0u;\n"
        "    uint row = lid >> 3u;\n"
        "    uint col8 = lid & 7u;\n"
        "    uint cbase = col8 * 16u;\n"
        "    uint c_local = tgid * 64u + row;\n"
        "    bool valid_c = c_local < P.n_chains;\n"
        "    uint cid = P.c_offset + c_local;\n"
        "    uint sg_row = (sg_id >> 2u) * 16u;\n"
        "    uint sg_col = (sg_id & 3u) * 32u;\n"
        "    float q_cur[16], g_cur[16], q_prop[16], p_mom[16];\n"
        "    for (uint t = 0u; t < 16u; t++) {\n"
        "        uint j = cbase + t;\n"
        "        q_cur[t] = (valid_c && j < D) ? q_init[ulong(cid) * ulong(D) + j] : 0.0f;\n"
        "    }\n"
        "    // Initial gradient g_cur = (q_cur - mu) * P.\n"
        "    {\n"
        "        simdgroup_float8x8 acc0[4], acc1[4];\n"
        "        for (uint nb = 0u; nb < 4u; nb++) {\n"
        "            acc0[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            acc1[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        }\n"
        "        for (uint kk = 0u; kk < D; kk += 32u) {\n"
        "            uint kk16 = kk >> 4u;\n"
        "            if (col8 >= kk16 && col8 < kk16 + 2u) {\n"
        "                uint loff = (col8 - kk16) * 16u;\n"
        "                for (uint t = 0u; t < 16u; t++) {\n"
        "                    uint j = cbase + t;\n"
        "                    float mv = (j < D && has_mu) ? mu[j] : 0.0f;\n"
        "                    smA[row * 36u + loff + t] = (valid_c && j < D) ? (q_cur[t] - mv) : 0.0f;\n"
        "                }\n"
        "            }\n"
        "            for (uint idx = lid; idx < 32u * 128u; idx += 512u) {\n"
        "                uint kl = idx >> 7u;\n"
        "                uint j = idx & 127u;\n"
        "                uint kg = kk + kl;\n"
        "                smB[kl * 132u + j] = (kg < D && j < D) ? prec[kg * D + j] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint ks = min(32u, D - kk);\n"
        "            for (uint k8 = 0u; k8 < ks; k8 += 8u) {\n"
        "                simdgroup_float8x8 a0, a1;\n"
        "                simdgroup_load(a0, smA + sg_row * 36u + k8, 36u);\n"
        "                simdgroup_load(a1, smA + (sg_row + 8u) * 36u + k8, 36u);\n"
        "                for (uint nb = 0u; nb < 4u; nb++) {\n"
        "                    simdgroup_float8x8 b;\n"
        "                    simdgroup_load(b, smB + k8 * 132u + sg_col + nb * 8u, 132u);\n"
        "                    simdgroup_multiply_accumulate(acc0[nb], a0, b, acc0[nb]);\n"
        "                    simdgroup_multiply_accumulate(acc1[nb], a1, b, acc1[nb]);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint nb = 0u; nb < 4u; nb++) {\n"
        "            simdgroup_store(acc0[nb], smBuf + sg_row * 128u + sg_col + nb * 8u, 128u);\n"
        "            simdgroup_store(acc1[nb], smBuf + (sg_row + 8u) * 128u + sg_col + nb * 8u, 128u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float u_part = 0.0f;\n"
        "    for (uint t = 0u; t < 16u; t++) {\n"
        "        uint j = cbase + t;\n"
        "        float gv = (j < D) ? smBuf[row * 128u + j] : 0.0f;\n"
        "        g_cur[t] = gv;\n"
        "        if (j < D) {\n"
        "            float mv = has_mu ? mu[j] : 0.0f;\n"
        "            u_part = fma(q_cur[t] - mv, gv, u_part);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    u_part += simd_shuffle_xor(u_part, 1);\n"
        "    u_part += simd_shuffle_xor(u_part, 2);\n"
        "    u_part += simd_shuffle_xor(u_part, 4);\n"
        "    float u_cur = 0.5f * u_part;\n"
        "\n"
        "    float dt = P.step_size;\n"
        "    float mu_da = mcmc_log(10.0f * dt);\n"
        "    float log_eps_bar = mcmc_log(dt);\n"
        "    float h_bar = 0.0f;\n"
        "    float chain_acc = 0.0f;\n"
        "    float chain_dh = 0.0f;\n"
        "    uint chain_div = 0u;\n"
        "    uint total_steps = P.n_warmup + P.n_draws;\n"
        "    for (uint s = 0u; s < total_steps; s++) {\n"
        "        float ke0_p = 0.0f;\n"
        "        for (uint b4 = 0u; b4 < 4u; b4++) {\n"
        "            uint blk = col8 * 4u + b4;\n"
        "            float4 z = box_muller_4(philox4x32_10(cid, s, 0u, blk, P.seed_lo, P.seed_hi));\n"
        "            float zv[4] = {z.x, z.y, z.z, z.w};\n"
        "            for (uint w = 0u; w < 4u; w++) {\n"
        "                uint t = b4 * 4u + w;\n"
        "                uint j = cbase + t;\n"
        "                if (j < D) {\n"
        "                    float x = zv[w];\n"
        "                    float isq = has_im ? (1.0f / precise::sqrt(inv_mass[j])) : 1.0f;\n"
        "                    p_mom[t] = x * isq;\n"
        "                    ke0_p = fma(0.5f * x, x, ke0_p);\n"
        "                } else {\n"
        "                    p_mom[t] = 0.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        ke0_p += simd_shuffle_xor(ke0_p, 1);\n"
        "        ke0_p += simd_shuffle_xor(ke0_p, 2);\n"
        "        ke0_p += simd_shuffle_xor(ke0_p, 4);\n"
        "        float h0 = u_cur + ke0_p;\n"
        "        float half_dt = 0.5f * dt;\n"
        "        for (uint t = 0u; t < 16u; t++) {\n"
        "            q_prop[t] = q_cur[t];\n"
        "            p_mom[t] = fma(-half_dt, g_cur[t], p_mom[t]);\n"
        "        }\n"
        "        float u_prop = u_cur;\n"
        "        for (uint lf = 0u; lf < P.n_leapfrog; lf++) {\n"
        "            for (uint t = 0u; t < 16u; t++) {\n"
        "                uint j = cbase + t;\n"
        "                if (j < D) {\n"
        "                    float imv = has_im ? inv_mass[j] : 1.0f;\n"
        "                    q_prop[t] = fma(dt, imv * p_mom[t], q_prop[t]);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_float8x8 acc0[4], acc1[4];\n"
        "            for (uint nb = 0u; nb < 4u; nb++) {\n"
        "                acc0[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                acc1[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            }\n"
        "            for (uint kk = 0u; kk < D; kk += 32u) {\n"
        "                uint kk16 = kk >> 4u;\n"
        "                if (col8 >= kk16 && col8 < kk16 + 2u) {\n"
        "                    uint loff = (col8 - kk16) * 16u;\n"
        "                    for (uint t = 0u; t < 16u; t++) {\n"
        "                        uint j = cbase + t;\n"
        "                        float mv = (j < D && has_mu) ? mu[j] : 0.0f;\n"
        "                        smA[row * 36u + loff + t] = (valid_c && j < D) ? (q_prop[t] - mv) : 0.0f;\n"
        "                    }\n"
        "                }\n"
        "                for (uint idx = lid; idx < 32u * 128u; idx += 512u) {\n"
        "                    uint kl = idx >> 7u;\n"
        "                    uint j = idx & 127u;\n"
        "                    uint kg = kk + kl;\n"
        "                    smB[kl * 132u + j] = (kg < D && j < D) ? prec[kg * D + j] : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint ks = min(32u, D - kk);\n"
        "                for (uint k8 = 0u; k8 < ks; k8 += 8u) {\n"
        "                    simdgroup_float8x8 a0, a1;\n"
        "                    simdgroup_load(a0, smA + sg_row * 36u + k8, 36u);\n"
        "                    simdgroup_load(a1, smA + (sg_row + 8u) * 36u + k8, 36u);\n"
        "                    #pragma unroll\n"
        "                    for (uint nb = 0u; nb < 4u; nb++) {\n"
        "                        simdgroup_float8x8 b;\n"
        "                        simdgroup_load(b, smB + k8 * 132u + sg_col + nb * 8u, 132u);\n"
        "                        simdgroup_multiply_accumulate(acc0[nb], a0, b, acc0[nb]);\n"
        "                        simdgroup_multiply_accumulate(acc1[nb], a1, b, acc1[nb]);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            #pragma unroll\n"
        "            for (uint nb = 0u; nb < 4u; nb++) {\n"
        "                simdgroup_store(acc0[nb], smBuf + sg_row * 128u + sg_col + nb * 8u, 128u);\n"
        "                simdgroup_store(acc1[nb], smBuf + (sg_row + 8u) * 128u + sg_col + nb * 8u, 128u);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float kick = (lf + 1u < P.n_leapfrog) ? -dt : -half_dt;\n"
        "            float up_p = 0.0f;\n"
        "            for (uint t = 0u; t < 16u; t++) {\n"
        "                uint j = cbase + t;\n"
        "                float gv = (j < D) ? smBuf[row * 128u + j] : 0.0f;\n"
        "                p_mom[t] = fma(kick, gv, p_mom[t]);\n"
        "                if (lf + 1u == P.n_leapfrog && j < D) {\n"
        "                    float mv = has_mu ? mu[j] : 0.0f;\n"
        "                    up_p = fma(q_prop[t] - mv, gv, up_p);\n"
        "                }\n"
        "            }\n"
        "            if (lf + 1u < P.n_leapfrog) {\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            } else {\n"
        "                up_p += simd_shuffle_xor(up_p, 1);\n"
        "                up_p += simd_shuffle_xor(up_p, 2);\n"
        "                up_p += simd_shuffle_xor(up_p, 4);\n"
        "                u_prop = 0.5f * up_p;\n"
        "            }\n"
        "        }\n"
        "        float ke1_p = 0.0f;\n"
        "        for (uint t = 0u; t < 16u; t++) {\n"
        "            uint j = cbase + t;\n"
        "            if (j < D) {\n"
        "                float imv = has_im ? inv_mass[j] : 1.0f;\n"
        "                ke1_p = fma(0.5f * imv * p_mom[t], p_mom[t], ke1_p);\n"
        "            }\n"
        "        }\n"
        "        ke1_p += simd_shuffle_xor(ke1_p, 1);\n"
        "        ke1_p += simd_shuffle_xor(ke1_p, 2);\n"
        "        ke1_p += simd_shuffle_xor(ke1_p, 4);\n"
        "        float h1 = u_prop + ke1_p;\n"
        "        float dh = h1 - h0;\n"
        "        bool is_div = (!isfinite(h1) || !isfinite(dh) || dh > 1000.0f);\n"
        "        float alpha = is_div ? 0.0f : (dh <= 0.0f ? 1.0f : mcmc_exp(-dh));\n"
        "        bool accept = false;\n"
        "        if (no_mh) {\n"
        "            accept = isfinite(h1);\n"
        "        } else if (!is_div) {\n"
        "            uint4 ur = philox4x32_10(cid, s, 1u, 0u, P.seed_lo, P.seed_hi);\n"
        "            float u_mh = u32_to_u01_open(ur.x);\n"
        "            accept = (dh <= 0.0f || mcmc_log(u_mh) < -dh);\n"
        "        }\n"
        "        if (accept) {\n"
        "            for (uint t = 0u; t < 16u; t++) {\n"
        "                uint j = cbase + t;\n"
        "                q_cur[t] = q_prop[t];\n"
        "                g_cur[t] = (j < D) ? smBuf[row * 128u + j] : 0.0f;\n"
        "            }\n"
        "            u_cur = u_prop;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (s < P.n_warmup) {\n"
        "            if (adapt) {\n"
        "                float m_it = float(s + 1u);\n"
        "                float w = 1.0f / (m_it + 10.0f);\n"
        "                h_bar = (1.0f - w) * h_bar + w * (P.target_accept - alpha);\n"
        "                float log_eps = mu_da - (precise::sqrt(m_it) / 0.05f) * h_bar;\n"
        "                float eta = mcmc_exp(-0.75f * mcmc_log(m_it));\n"
        "                log_eps_bar = eta * log_eps + (1.0f - eta) * log_eps_bar;\n"
        "                dt = mcmc_exp(clamp(log_eps, -12.0f, 4.0f));\n"
        "                if (s + 1u == P.n_warmup) dt = mcmc_exp(clamp(log_eps_bar, -12.0f, 4.0f));\n"
        "            }\n"
        "        } else {\n"
        "            uint di = s - P.n_warmup;\n"
        "            chain_acc += alpha;\n"
        "            if (isfinite(dh)) chain_dh += fabs(dh);\n"
        "            if (is_div) chain_div++;\n"
        "            if (has_draws && valid_c) {\n"
        "                ulong db = (ulong(cid) * ulong(P.n_draws) + ulong(di)) * ulong(D);\n"
        "                for (uint t = 0u; t < 16u; t++) {\n"
        "                    uint j = cbase + t;\n"
        "                    if (j < D) draws_out[db + j] = q_cur[t];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (valid_c) {\n"
        "        ulong qb = ulong(cid) * ulong(D);\n"
        "        for (uint t = 0u; t < 16u; t++) {\n"
        "            uint j = cbase + t;\n"
        "            if (j < D) q_final[qb + j] = q_cur[t];\n"
        "        }\n"
        "        if (col8 == 0u) {\n"
        "            float ma = chain_acc / float(P.n_draws);\n"
        "            if (has_acc) accept_out[cid] = ma;\n"
        "            stat_out[ulong(c_local) * 4ul + 0ul] = ma;\n"
        "            stat_out[ulong(c_local) * 4ul + 1ul] = dt;\n"
        "            stat_out[ulong(c_local) * 4ul + 2ul] = chain_dh;\n"
        "            stat_out[ulong(c_local) * 4ul + 3ul] = float(chain_div);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        // Zero-materialization Flash-LogReg potential + gradient (D <= 64).
        // 64 chains x 32 rows, 128 threads (4 simdgroups = 2x2), exact 16 KiB TG SRAM
        // (2 TGs/core on Apple G16!), 4x4 simdgroup GEMM (2.0 MACs/load), 48-bit dd_add U.
        "kernel void mcmc_logreg_flash64_f32(\n"
        "    constant LogRegP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const float *Q [[buffer(3)]],\n"
        "    device float *U_out [[buffer(4)]],\n"
        "    device atomic<float> *G_out [[buffer(5)]],\n"
        "    device float2 *U_split [[buffer(6)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float smX[32 * 64];\n"
        "    threadgroup float smZ[64 * 32];\n"
        "    uint C = P.n_chains;\n"
        "    uint D = P.dim;\n"
        "    uint N = P.n_data;\n"
        "    uint c0 = tgid.x * 64u;\n"
        "    uint sp_idx = tgid.y;\n"
        "    uint n0 = uint((ulong(N) * ulong(sp_idx)) / ulong(P.n_splits));\n"
        "    uint n1 = uint((ulong(N) * ulong(sp_idx + 1u)) / ulong(P.n_splits));\n"
        "    uint sg_r = (sg_id >> 1u) * 32u;\n"
        "    uint sg_c = sg_id & 1u;\n"
        "    uint sg_d0 = sg_c * 32u;\n"
        "    uint my_dtiles = (sg_d0 < D) ? ((min(32u, D - sg_d0) + 7u) >> 3u) : 0u;\n"
        "    simdgroup_float8x8 g_acc[4][4];\n"
        "    for (uint m = 0u; m < 4u; m++)\n"
        "        for (uint n = 0u; n < 4u; n++)\n"
        "            g_acc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    uint row = lid >> 1u;\n"
        "    uint col2 = lid & 1u;\n"
        "    uint c_g = c0 + row;\n"
        "    float2 u_chain = float2(0.0f, 0.0f);\n"
        "    for (uint i0 = n0; i0 < n1; i0 += 32u) {\n"
        "        uint cur_n = min(32u, n1 - i0);\n"
        "        for (uint idx = lid; idx < 32u * 64u; idx += 128u) {\n"
        "            uint nr = idx >> 6u;\n"
        "            uint k = idx & 63u;\n"
        "            smX[idx] = (nr < cur_n && k < D) ? X[ulong(i0 + nr) * ulong(D) + k] : 0.0f;\n"
        "        }\n"
        "        simdgroup_float8x8 z_acc[4][2];\n"
        "        for (uint m = 0u; m < 4u; m++) {\n"
        "            z_acc[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            z_acc[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        }\n"
        "        for (uint kk = 0u; kk < D; kk += 32u) {\n"
        "            for (uint idx = lid; idx < 64u * 32u; idx += 128u) {\n"
        "                uint r = idx >> 5u;\n"
        "                uint k = idx & 31u;\n"
        "                uint cg = c0 + r;\n"
        "                uint kg = kk + k;\n"
        "                smZ[idx] = (cg < C && kg < D) ? Q[ulong(cg) * ulong(D) + kg] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint ks = min(32u, D - kk);\n"
        "            for (uint k8 = 0u; k8 < ks; k8 += 8u) {\n"
        "                simdgroup_float8x8 a[4], b[2];\n"
        "                for (uint m = 0u; m < 4u; m++)\n"
        "                    simdgroup_load(a[m], smZ + (sg_r + m * 8u) * 32u + k8, 32u);\n"
        "                simdgroup_load(b[0], smX + (sg_c * 16u + 0u) * 64u + kk + k8, 64u, ulong2(0), true);\n"
        "                simdgroup_load(b[1], smX + (sg_c * 16u + 8u) * 64u + kk + k8, 64u, ulong2(0), true);\n"
        "                for (uint m = 0u; m < 4u; m++) {\n"
        "                    simdgroup_multiply_accumulate(z_acc[m][0], a[m], b[0], z_acc[m][0]);\n"
        "                    simdgroup_multiply_accumulate(z_acc[m][1], a[m], b[1], z_acc[m][1]);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint m = 0u; m < 4u; m++) {\n"
        "            simdgroup_store(z_acc[m][0], smZ + (sg_r + m * 8u) * 32u + sg_c * 16u, 32u);\n"
        "            simdgroup_store(z_acc[m][1], smZ + (sg_r + m * 8u) * 32u + sg_c * 16u + 8u, 32u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 u_loc = float2(0.0f, 0.0f);\n"
        "        for (uint t = 0u; t < 16u; t++) {\n"
        "            uint nr = col2 * 16u + t;\n"
        "            if (nr < cur_n && c_g < C) {\n"
        "                float z = smZ[row * 32u + nr];\n"
        "                float sp, sig;\n"
        "                mcmc_softplus_sigmoid(z, sp, sig);\n"
        "                float yr = y[i0 + nr];\n"
        "                u_loc = dd_add(u_loc, sp - yr * z);\n"
        "                smZ[row * 32u + nr] = sig - yr;\n"
        "            } else {\n"
        "                smZ[row * 32u + nr] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        float2 o1 = float2(simd_shuffle_xor(u_loc.x, 1), simd_shuffle_xor(u_loc.y, 1));\n"
        "        u_loc = dd_add2(u_loc, o1);\n"
        "        u_chain = dd_add2(u_chain, u_loc);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint n8 = 0u; n8 < cur_n; n8 += 8u) {\n"
        "            simdgroup_float8x8 rm[4], xm[4];\n"
        "            for (uint m = 0u; m < 4u; m++)\n"
        "                simdgroup_load(rm[m], smZ + (sg_r + m * 8u) * 32u + n8, 32u);\n"
        "            for (uint nb = 0u; nb < my_dtiles; nb++)\n"
        "                simdgroup_load(xm[nb], smX + n8 * 64u + sg_d0 + nb * 8u, 64u);\n"
        "            for (uint m = 0u; m < 4u; m++)\n"
        "                for (uint nb = 0u; nb < my_dtiles; nb++)\n"
        "                    simdgroup_multiply_accumulate(g_acc[m][nb], rm[m], xm[nb], g_acc[m][nb]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    bool do_prior = (sp_idx == 0u && P.add_prior != 0u);\n"
        "    float q2_loc = 0.0f;\n"
        "    for (uint h = 0u; h < 2u; h++) {\n"
        "        if (sg_c == h) {\n"
        "            for (uint m = 0u; m < 4u; m++)\n"
        "                for (uint nb = 0u; nb < my_dtiles; nb++)\n"
        "                    simdgroup_store(g_acc[m][nb], smX + (sg_r + m * 8u) * 32u + nb * 8u, 32u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint t = 0u; t < 16u; t++) {\n"
        "            uint dk = col2 * 16u + t;\n"
        "            uint dg = h * 32u + dk;\n"
        "            if (c_g < C && dg < D) {\n"
        "                float gv = smX[row * 32u + dk];\n"
        "                if (do_prior) {\n"
        "                    float qv = Q[ulong(c_g) * ulong(D) + dg];\n"
        "                    gv = fma(P.prior_prec, qv, gv);\n"
        "                    q2_loc = fma(qv, qv, q2_loc);\n"
        "                }\n"
        "                if (P.n_splits == 1u) {\n"
        "                    atomic_store_explicit(&G_out[ulong(c_g) * ulong(D) + dg], gv, memory_order_relaxed);\n"
        "                } else {\n"
        "                    atomic_fetch_add_explicit(&G_out[ulong(c_g) * ulong(D) + dg], gv, memory_order_relaxed);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    q2_loc += simd_shuffle_xor(q2_loc, 1);\n"
        "    if (do_prior) u_chain = dd_add(u_chain, 0.5f * P.prior_prec * q2_loc);\n"
        "    if (col2 == 0u && c_g < C) {\n"
        "        if (P.n_splits == 1u) {\n"
        "            if (P.pad0 != 0u) U_split[c_g] = u_chain;\n"
        "            else U_out[c_g] = u_chain.x + u_chain.y;\n"
        "        } else {\n"
        "            U_split[ulong(sp_idx) * ulong(C) + c_g] = u_chain;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        // Zero-materialization Flash-LogReg potential + gradient (64 < D <= 128).
        // 64 chains x 32 rows, 256 threads (8 simdgroups = 2x4), exact 16 KiB TG SRAM
        // (2 TGs/core on Apple G16!), 4x4 simdgroup GEMM (2.0 MACs/load), 48-bit dd_add U.
        "kernel void mcmc_logreg_flash128_f32(\n"
        "    constant LogRegP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const float *Q [[buffer(3)]],\n"
        "    device float *U_out [[buffer(4)]],\n"
        "    device atomic<float> *G_out [[buffer(5)]],\n"
        "    device float2 *U_split [[buffer(6)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float smZ[64 * 32];\n"
        "    threadgroup float smX[16 * 128];\n"
        "    uint C = P.n_chains;\n"
        "    uint D = P.dim;\n"
        "    uint N = P.n_data;\n"
        "    uint c0 = tgid.x * 64u;\n"
        "    uint sp_idx = tgid.y;\n"
        "    uint n0 = uint((ulong(N) * ulong(sp_idx)) / ulong(P.n_splits));\n"
        "    uint n1 = uint((ulong(N) * ulong(sp_idx + 1u)) / ulong(P.n_splits));\n"
        "    uint p1_r = (sg_id >> 1u) * 16u;\n"
        "    uint p1_c = (sg_id & 1u) * 16u;\n"
        "    uint p3_r = (sg_id >> 2u) * 32u;\n"
        "    uint p3_q = sg_id & 3u;\n"
        "    uint d_off = p3_q * 32u;\n"
        "    uint my_dtiles = (d_off < D) ? ((min(32u, D - d_off) + 7u) >> 3u) : 0u;\n"
        "    simdgroup_float8x8 g_acc[4][4];\n"
        "    for (uint m = 0u; m < 4u; m++)\n"
        "        for (uint n = 0u; n < 4u; n++)\n"
        "            g_acc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    uint row = lid >> 2u;\n"
        "    uint col4 = lid & 3u;\n"
        "    uint c_g = c0 + row;\n"
        "    float2 u_chain = float2(0.0f, 0.0f);\n"
        "    for (uint i0 = n0; i0 < n1; i0 += 32u) {\n"
        "        uint cur_n = min(32u, n1 - i0);\n"
        "        simdgroup_float8x8 z_acc[2][2];\n"
        "        for (uint m = 0u; m < 2u; m++) {\n"
        "            z_acc[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            z_acc[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        }\n"
        "        for (uint kk = 0u; kk < D; kk += 64u) {\n"
        "            for (uint idx = lid; idx < 32u * 64u; idx += 256u) {\n"
        "                uint nr = idx >> 6u;\n"
        "                uint k = idx & 63u;\n"
        "                uint kg = kk + k;\n"
        "                smX[idx] = (nr < cur_n && kg < D) ? X[ulong(i0 + nr) * ulong(D) + kg] : 0.0f;\n"
        "            }\n"
        "            uint k_rem = min(64u, D - kk);\n"
        "            for (uint ks0 = 0u; ks0 < k_rem; ks0 += 32u) {\n"
        "                for (uint idx = lid; idx < 64u * 32u; idx += 256u) {\n"
        "                    uint r = idx >> 5u;\n"
        "                    uint k = idx & 31u;\n"
        "                    uint cg = c0 + r;\n"
        "                    uint kg = kk + ks0 + k;\n"
        "                    smZ[idx] = (cg < C && kg < D) ? Q[ulong(cg) * ulong(D) + kg] : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint ks = min(32u, k_rem - ks0);\n"
        "                for (uint k8 = 0u; k8 < ks; k8 += 8u) {\n"
        "                    simdgroup_float8x8 a[2], b[2];\n"
        "                    simdgroup_load(a[0], smZ + (p1_r + 0u) * 32u + k8, 32u);\n"
        "                    simdgroup_load(a[1], smZ + (p1_r + 8u) * 32u + k8, 32u);\n"
        "                    simdgroup_load(b[0], smX + (p1_c + 0u) * 64u + ks0 + k8, 64u, ulong2(0), true);\n"
        "                    simdgroup_load(b[1], smX + (p1_c + 8u) * 64u + ks0 + k8, 64u, ulong2(0), true);\n"
        "                    simdgroup_multiply_accumulate(z_acc[0][0], a[0], b[0], z_acc[0][0]);\n"
        "                    simdgroup_multiply_accumulate(z_acc[0][1], a[0], b[1], z_acc[0][1]);\n"
        "                    simdgroup_multiply_accumulate(z_acc[1][0], a[1], b[0], z_acc[1][0]);\n"
        "                    simdgroup_multiply_accumulate(z_acc[1][1], a[1], b[1], z_acc[1][1]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_store(z_acc[0][0], smZ + (p1_r + 0u) * 32u + p1_c, 32u);\n"
        "        simdgroup_store(z_acc[0][1], smZ + (p1_r + 0u) * 32u + p1_c + 8u, 32u);\n"
        "        simdgroup_store(z_acc[1][0], smZ + (p1_r + 8u) * 32u + p1_c, 32u);\n"
        "        simdgroup_store(z_acc[1][1], smZ + (p1_r + 8u) * 32u + p1_c + 8u, 32u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 u_loc = float2(0.0f, 0.0f);\n"
        "        for (uint t = 0u; t < 8u; t++) {\n"
        "            uint nr = col4 * 8u + t;\n"
        "            if (nr < cur_n && c_g < C) {\n"
        "                float z = smZ[row * 32u + nr];\n"
        "                float sp, sig;\n"
        "                mcmc_softplus_sigmoid(z, sp, sig);\n"
        "                float yr = y[i0 + nr];\n"
        "                u_loc = dd_add(u_loc, sp - yr * z);\n"
        "                smZ[row * 32u + nr] = sig - yr;\n"
        "            } else {\n"
        "                smZ[row * 32u + nr] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        float2 o1 = float2(simd_shuffle_xor(u_loc.x, 1), simd_shuffle_xor(u_loc.y, 1));\n"
        "        u_loc = dd_add2(u_loc, o1);\n"
        "        float2 o2 = float2(simd_shuffle_xor(u_loc.x, 2), simd_shuffle_xor(u_loc.y, 2));\n"
        "        u_loc = dd_add2(u_loc, o2);\n"
        "        u_chain = dd_add2(u_chain, u_loc);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint n16 = 0u; n16 < cur_n; n16 += 16u) {\n"
        "            uint cur_n16 = min(16u, cur_n - n16);\n"
        "            for (uint idx = lid; idx < 16u * 128u; idx += 256u) {\n"
        "                uint nr = idx >> 7u;\n"
        "                uint k = idx & 127u;\n"
        "                smX[idx] = (nr < cur_n16 && k < D) ? X[ulong(i0 + n16 + nr) * ulong(D) + k] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint n8 = 0u; n8 < cur_n16; n8 += 8u) {\n"
        "                simdgroup_float8x8 rm[4], xm[4];\n"
        "                for (uint m = 0u; m < 4u; m++)\n"
        "                    simdgroup_load(rm[m], smZ + (p3_r + m * 8u) * 32u + n16 + n8, 32u);\n"
        "                for (uint nb = 0u; nb < my_dtiles; nb++)\n"
        "                    simdgroup_load(xm[nb], smX + n8 * 128u + d_off + nb * 8u, 128u);\n"
        "                for (uint m = 0u; m < 4u; m++)\n"
        "                    for (uint nb = 0u; nb < my_dtiles; nb++)\n"
        "                        simdgroup_multiply_accumulate(g_acc[m][nb], rm[m], xm[nb], g_acc[m][nb]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    bool do_prior = (sp_idx == 0u && P.add_prior != 0u);\n"
        "    float q2_loc = 0.0f;\n"
        "    for (uint q = 0u; q < 4u; q++) {\n"
        "        if (p3_q == q) {\n"
        "            for (uint m = 0u; m < 4u; m++)\n"
        "                for (uint nb = 0u; nb < my_dtiles; nb++)\n"
        "                    simdgroup_store(g_acc[m][nb], smX + (p3_r + m * 8u) * 32u + nb * 8u, 32u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint t = 0u; t < 8u; t++) {\n"
        "            uint dk = col4 * 8u + t;\n"
        "            uint dg = q * 32u + dk;\n"
        "            if (c_g < C && dg < D) {\n"
        "                float gv = smX[row * 32u + dk];\n"
        "                if (do_prior) {\n"
        "                    float qv = Q[ulong(c_g) * ulong(D) + dg];\n"
        "                    gv = fma(P.prior_prec, qv, gv);\n"
        "                    q2_loc = fma(qv, qv, q2_loc);\n"
        "                }\n"
        "                if (P.n_splits == 1u) {\n"
        "                    atomic_store_explicit(&G_out[ulong(c_g) * ulong(D) + dg], gv, memory_order_relaxed);\n"
        "                } else {\n"
        "                    atomic_fetch_add_explicit(&G_out[ulong(c_g) * ulong(D) + dg], gv, memory_order_relaxed);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    q2_loc += simd_shuffle_xor(q2_loc, 1);\n"
        "    q2_loc += simd_shuffle_xor(q2_loc, 2);\n"
        "    if (do_prior) u_chain = dd_add(u_chain, 0.5f * P.prior_prec * q2_loc);\n"
        "    if (col4 == 0u && c_g < C) {\n"
        "        if (P.n_splits == 1u) {\n"
        "            if (P.pad0 != 0u) U_split[c_g] = u_chain;\n"
        "            else U_out[c_g] = u_chain.x + u_chain.y;\n"
        "        } else {\n"
        "            U_split[ulong(sp_idx) * ulong(C) + c_g] = u_chain;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void mcmc_logreg_reduce_u_f32(\n"
        "    constant LogRegP &P [[buffer(0)]],\n"
        "    device const float2 *U_split [[buffer(1)]],\n"
        "    device float *U_out [[buffer(2)]],\n"
        "    device float2 *U_out_f2 [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint C = P.n_chains;\n"
        "    if (gid >= C) return;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint s = 0u; s < P.n_splits; s++) {\n"
        "        acc = dd_add2(acc, U_split[ulong(s) * ulong(C) + gid]);\n"
        "    }\n"
        "    if (P.pad0 != 0u) U_out_f2[gid] = acc;\n"
        "    else U_out[gid] = acc.x + acc.y;\n"
        "}\n"
        "\n"
        // Coalesced 32x32 padded transpose X[N, D] -> X_T[D, N] for GEMM-backed LogReg.
        "kernel void mcmc_logreg_transpose_x_f32(\n"
        "    constant LogRegP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device float *X_T [[buffer(2)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float tile[32 * 33];\n"
        "    uint N = P.n_data;\n"
        "    uint D = P.dim;\n"
        "    uint d0 = tgid.x * 32u;\n"
        "    uint n0 = tgid.y * 32u;\n"
        "    uint lx = lid & 31u;\n"
        "    uint ly = lid >> 5u;\n"
        "    uint dg = d0 + lx;\n"
        "    for (uint u = 0u; u < 4u; u++) {\n"
        "        uint nr = ly + u * 8u;\n"
        "        tile[nr * 33u + lx] = (n0 + nr < N && dg < D) ? X[ulong(n0 + nr) * ulong(D) + dg] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ng = n0 + lx;\n"
        "    for (uint u = 0u; u < 4u; u++) {\n"
        "        uint dr = ly + u * 8u;\n"
        "        if (d0 + dr < D && ng < N) {\n"
        "            X_T[ulong(d0 + dr) * ulong(N) + ng] = tile[lx * 33u + dr];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        // In-place coalesced LogReg activation on Z[C, N] -> R = sig(Z) - y,
        // with optional 48-bit dd_add U_f2[c] (when P.add_prior != 0u).
        "kernel void mcmc_logreg_act_inplace_f32(\n"
        "    constant LogRegP &P [[buffer(0)]],\n"
        "    device float *Z [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device float2 *U_f2 [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint c = tgid;\n"
        "    if (c >= P.n_chains) return;\n"
        "    uint N = P.n_data;\n"
        "    device float *zrow = Z + ulong(c) * ulong(N);\n"
        "    bool vec4_ok = ((N & 3u) == 0u) && ((P.pad1 & 1u) != 0u);\n"
        "    if (P.add_prior == 0u) {\n"
        "        // Intermediate leapfrog step: U not needed, compute sig(z) - y at full bandwidth!\n"
        "        if (vec4_ok) {\n"
        "            uint n4 = N >> 2u;\n"
        "            device float4 *z4 = (device float4 *)zrow;\n"
        "            device const float4 *y4 = (device const float4 *)y;\n"
        "            for (uint i = lid; i < n4; i += 256u) {\n"
        "                float4 zv = z4[i];\n"
        "                float4 yv = y4[i];\n"
        "                float4 az = fabs(zv);\n"
        "                float4 arg = az * (-1.4426950408889634f);\n"
        "                float4 e = select(exp2(arg), float4(0.0f), arg <= float4(-126.0f));\n"
        "                float4 inv = 1.0f / (1.0f + e);\n"
        "                float4 sig = select(e * inv, inv, zv >= float4(0.0f));\n"
        "                z4[i] = sig - yv;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint i = lid; i < N; i += 256u) {\n"
        "                float zv = zrow[i];\n"
        "                float sp, sig;\n"
        "                mcmc_softplus_sigmoid(zv, sp, sig);\n"
        "                zrow[i] = sig - y[i];\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    threadgroup float2 sm_u[8];\n"
        "    float2 u_loc = float2(0.0f, 0.0f);\n"
        "    if (vec4_ok) {\n"
        "        uint n4 = N >> 2u;\n"
        "        device float4 *z4 = (device float4 *)zrow;\n"
        "        device const float4 *y4 = (device const float4 *)y;\n"
        "        for (uint i = lid; i < n4; i += 256u) {\n"
        "            float4 zv = z4[i];\n"
        "            float4 yv = y4[i];\n"
        "            float sp0, sg0, sp1, sg1, sp2, sg2, sp3, sg3;\n"
        "            mcmc_softplus_sigmoid(zv.x, sp0, sg0);\n"
        "            mcmc_softplus_sigmoid(zv.y, sp1, sg1);\n"
        "            mcmc_softplus_sigmoid(zv.z, sp2, sg2);\n"
        "            mcmc_softplus_sigmoid(zv.w, sp3, sg3);\n"
        "            u_loc = dd_add(u_loc, sp0 - yv.x * zv.x);\n"
        "            u_loc = dd_add(u_loc, sp1 - yv.y * zv.y);\n"
        "            u_loc = dd_add(u_loc, sp2 - yv.z * zv.z);\n"
        "            u_loc = dd_add(u_loc, sp3 - yv.w * zv.w);\n"
        "            z4[i] = float4(sg0, sg1, sg2, sg3) - yv;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = lid; i < N; i += 256u) {\n"
        "            float zv = zrow[i];\n"
        "            float sp, sig;\n"
        "            mcmc_softplus_sigmoid(zv, sp, sig);\n"
        "            float yv = y[i];\n"
        "            u_loc = dd_add(u_loc, sp - yv * zv);\n"
        "            zrow[i] = sig - yv;\n"
        "        }\n"
        "    }\n"
        "    u_loc = simd_dd_sum(u_loc);\n"
        "    if (sg_i == 0u) sm_u[sg_id] = u_loc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg_id == 0u) {\n"
        "        float2 t = (sg_i < 8u) ? sm_u[sg_i] : float2(0.0f, 0.0f);\n"
        "        t = simd_dd_sum(t);\n"
        "        if (sg_i == 0u) U_f2[c] = t;\n"
        "    }\n"
        "}\n"
        "\n"
        // Adds L2 prior precision to G[C, D] and optionally U_f2[C].
        "kernel void mcmc_logreg_add_prior_f32(\n"
        "    constant LogRegP &P [[buffer(0)]],\n"
        "    device const float *Q [[buffer(1)]],\n"
        "    device float *G [[buffer(2)]],\n"
        "    device float2 *U_f2 [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint c = tgid * 4u + sg_id;\n"
        "    if (c >= P.n_chains) return;\n"
        "    uint D = P.dim;\n"
        "    ulong base = ulong(c) * ulong(D);\n"
        "    float pp = P.prior_prec;\n"
        "    float q2_p = 0.0f;\n"
        "    for (uint j = sg_i; j < D; j += 32u) {\n"
        "        float qv = Q[base + j];\n"
        "        G[base + j] = fma(pp, qv, G[base + j]);\n"
        "        q2_p = fma(qv, qv, q2_p);\n"
        "    }\n"
        "    if (P.add_prior != 0u) {\n"
        "        float q2 = simd_sum(q2_p);\n"
        "        if (sg_i == 0u) U_f2[c] = dd_add(U_f2[c], 0.5f * pp * q2);\n"
        "    }\n"
        "}\n"
        "\n"
        // Fused L2 prior gradient + leapfrog kick/drift for intermediate GEMM-LogReg steps.
        "kernel void mcmc_logreg_prior_lf_f32(\n"
        "    constant HmcP &P [[buffer(0)]],\n"
        "    device const float *inv_mass [[buffer(1)]],\n"
        "    device const float *g_raw [[buffer(2)]],\n"
        "    device float *q_prop [[buffer(3)]],\n"
        "    device float *p_mom [[buffer(4)]],\n"
        "    device const float *state [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint C = P.n_chains;\n"
        "    uint D = P.m.dim;\n"
        "    if (gid >= C * D) return;\n"
        "    uint c_loc = gid / D;\n"
        "    uint j = gid - c_loc * D;\n"
        "    bool has_im = (P.hflags & 4u) != 0u;\n"
        "    float dt = state[ulong(c_loc) * 8ul + 0ul];\n"
        "    float im = has_im ? inv_mass[j] : 1.0f;\n"
        "    float qv = q_prop[gid];\n"
        "    float gv = fma(P.m.prior_prec, qv, g_raw[gid]);\n"
        "    float pm = fma(-dt, gv, p_mom[gid]);\n"
        "    p_mom[gid] = pm;\n"
        "    q_prop[gid] = fma(dt, im * pm, qv);\n"
        "}\n"
        "\n"
        // Batched HMC helpers for Flash-LogReg single-CB stepping.
        "kernel void mcmc_hmc_batch_prep_f32(\n"
        "    constant HmcP &P [[buffer(0)]],\n"
        "    device const float *q_init [[buffer(1)]],\n"
        "    device float *q_cur [[buffer(2)]],\n"
        "    device float *state [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint C = P.n_chains;\n"
        "    uint D = P.m.dim;\n"
        "    uint tot = C * D;\n"
        "    if (gid < tot) {\n"
        "        uint c_loc = gid / D;\n"
        "        uint j = gid - c_loc * D;\n"
        "        uint cid = P.c_offset + c_loc;\n"
        "        q_cur[gid] = q_init[ulong(cid) * ulong(D) + j];\n"
        "    }\n"
        "    if (gid < C) {\n"
        "        float dt = P.step_size;\n"
        "        state[ulong(gid) * 8ul + 0ul] = dt;\n"
        "        state[ulong(gid) * 8ul + 1ul] = mcmc_log(dt);\n"
        "        state[ulong(gid) * 8ul + 2ul] = 0.0f;\n"
        "        state[ulong(gid) * 8ul + 3ul] = 0.0f;\n"
        "        state[ulong(gid) * 8ul + 4ul] = 0.0f;\n"
        "        state[ulong(gid) * 8ul + 5ul] = 0.0f;\n"
        "        state[ulong(gid) * 8ul + 6ul] = 0.0f;\n"
        "        state[ulong(gid) * 8ul + 7ul] = 0.0f;\n"
        "    }\n"
        "}\n"
        "kernel void mcmc_hmc_batch_draw_start_f32(\n"
        "    constant HmcP &P [[buffer(0)]],\n"
        "    device const float *inv_mass [[buffer(1)]],\n"
        "    device const float *q_cur [[buffer(2)]],\n"
        "    device const float *g_cur [[buffer(3)]],\n"
        "    device float *q_prop [[buffer(4)]],\n"
        "    device float *p_mom [[buffer(5)]],\n"
        "    device float *state [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    uint c_loc = tgid;\n"
        "    if (c_loc >= P.n_chains) return;\n"
        "    uint cid = P.c_offset + c_loc;\n"
        "    uint D = P.m.dim;\n"
        "    bool has_im = (P.hflags & 4u) != 0u;\n"
        "    float dt = state[ulong(c_loc) * 8ul + 0ul];\n"
        "    float half_dt = 0.5f * dt;\n"
        "    ulong base = ulong(c_loc) * ulong(D);\n"
        "    float ke0 = sg_sample_momentum(cid, P.step_idx, P.seed_lo, P.seed_hi, D,\n"
        "                                   has_im, inv_mass, p_mom + base, sg_i);\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint j = sg_i; j < D; j += 32u) {\n"
        "        float im = has_im ? inv_mass[j] : 1.0f;\n"
        "        float pm = fma(-half_dt, g_cur[base + j], p_mom[base + j]);\n"
        "        p_mom[base + j] = pm;\n"
        "        q_prop[base + j] = fma(dt, im * pm, q_cur[base + j]);\n"
        "    }\n"
        "    if (sg_i == 0u) state[ulong(c_loc) * 8ul + 6ul] = ke0;\n"
        "}\n"
        "kernel void mcmc_hmc_batch_lf_step_f32(\n"
        "    constant HmcP &P [[buffer(0)]],\n"
        "    device const float *inv_mass [[buffer(1)]],\n"
        "    device const float *g_prop [[buffer(2)]],\n"
        "    device float *q_prop [[buffer(3)]],\n"
        "    device float *p_mom [[buffer(4)]],\n"
        "    device const float *state [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint C = P.n_chains;\n"
        "    uint D = P.m.dim;\n"
        "    if (gid >= C * D) return;\n"
        "    uint c_loc = gid / D;\n"
        "    uint j = gid - c_loc * D;\n"
        "    bool has_im = (P.hflags & 4u) != 0u;\n"
        "    float dt = state[ulong(c_loc) * 8ul + 0ul];\n"
        "    float im = has_im ? inv_mass[j] : 1.0f;\n"
        "    float pm = fma(-dt, g_prop[gid], p_mom[gid]);\n"
        "    p_mom[gid] = pm;\n"
        "    q_prop[gid] = fma(dt, im * pm, q_prop[gid]);\n"
        "}\n"
        "kernel void mcmc_hmc_batch_mh_f32(\n"
        "    constant HmcP &P [[buffer(0)]],\n"
        "    device const float *inv_mass [[buffer(1)]],\n"
        "    device float *q_cur [[buffer(2)]],\n"
        "    device float *g_cur [[buffer(3)]],\n"
        "    device float2 *u_cur [[buffer(4)]],\n"
        "    device const float *q_prop [[buffer(5)]],\n"
        "    device const float *g_prop [[buffer(6)]],\n"
        "    device const float2 *u_prop [[buffer(7)]],\n"
        "    device float *p_mom [[buffer(8)]],\n"
        "    device float *state [[buffer(9)]],\n"
        "    device float *draws_out [[buffer(10)]],\n"
        "    device float *q_final [[buffer(11)]],\n"
        "    device float *accept_out [[buffer(12)]],\n"
        "    device float *stat_out [[buffer(13)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    uint c_loc = tgid;\n"
        "    if (c_loc >= P.n_chains) return;\n"
        "    uint cid = P.c_offset + c_loc;\n"
        "    uint D = P.m.dim;\n"
        "    bool adapt = (P.hflags & 1u) != 0u;\n"
        "    bool no_mh = (P.hflags & 2u) != 0u;\n"
        "    bool has_im = (P.hflags & 4u) != 0u;\n"
        "    bool has_draws = (P.hflags & 8u) != 0u;\n"
        "    bool has_acc = (P.hflags & 16u) != 0u;\n"
        "    float dt = state[ulong(c_loc) * 8ul + 0ul];\n"
        "    float half_dt = 0.5f * dt;\n"
        "    ulong base = ulong(c_loc) * ulong(D);\n"
        "    float ke1_p = 0.0f;\n"
        "    for (uint j = sg_i; j < D; j += 32u) {\n"
        "        float im = has_im ? inv_mass[j] : 1.0f;\n"
        "        float pm = fma(-half_dt, g_prop[base + j], p_mom[base + j]);\n"
        "        p_mom[base + j] = pm;\n"
        "        ke1_p = fma(0.5f * im * pm, pm, ke1_p);\n"
        "    }\n"
        "    float ke1 = simd_sum(ke1_p);\n"
        "    float ke0 = state[ulong(c_loc) * 8ul + 6ul];\n"
        "    float2 uc = u_cur[c_loc];\n"
        "    float2 up = u_prop[c_loc];\n"
        "    float h1 = (up.x + up.y) + ke1;\n"
        "    float dh = ((up.x - uc.x) + (up.y - uc.y)) + (ke1 - ke0);\n"
        "    bool is_div = (!isfinite(h1) || !isfinite(dh) || dh > 1000.0f);\n"
        "    float alpha = is_div ? 0.0f : (dh <= 0.0f ? 1.0f : mcmc_exp(-dh));\n"
        "    bool accept = false;\n"
        "    if (no_mh) {\n"
        "        accept = isfinite(h1);\n"
        "    } else if (!is_div) {\n"
        "        uint4 ur = philox4x32_10(cid, P.step_idx, 1u, 0u, P.seed_lo, P.seed_hi);\n"
        "        float u_mh = u32_to_u01_open(ur.x);\n"
        "        accept = (dh <= 0.0f || mcmc_log(u_mh) < -dh);\n"
        "    }\n"
        "    if (accept) {\n"
        "        for (uint j = sg_i; j < D; j += 32u) {\n"
        "            q_cur[base + j] = q_prop[base + j];\n"
        "            g_cur[base + j] = g_prop[base + j];\n"
        "        }\n"
        "        if (sg_i == 0u) u_cur[c_loc] = up;\n"
        "    }\n"
        "    uint s = P.step_idx;\n"
        "    if (s < P.n_warmup) {\n"
        "        if (adapt && sg_i == 0u) {\n"
        "            float m_it = float(s + 1u);\n"
        "            float w = 1.0f / (m_it + 10.0f);\n"
        "            float h_bar = state[ulong(c_loc) * 8ul + 2ul];\n"
        "            float log_eps_bar = state[ulong(c_loc) * 8ul + 1ul];\n"
        "            h_bar = (1.0f - w) * h_bar + w * (P.target_accept - alpha);\n"
        "            float mu_da = mcmc_log(10.0f * P.step_size);\n"
        "            float log_eps = mu_da - (precise::sqrt(m_it) / 0.05f) * h_bar;\n"
        "            float eta = mcmc_exp(-0.75f * mcmc_log(m_it));\n"
        "            log_eps_bar = eta * log_eps + (1.0f - eta) * log_eps_bar;\n"
        "            float ndt = mcmc_exp(clamp(log_eps, -12.0f, 4.0f));\n"
        "            if (s + 1u == P.n_warmup) ndt = mcmc_exp(clamp(log_eps_bar, -12.0f, 4.0f));\n"
        "            state[ulong(c_loc) * 8ul + 0ul] = ndt;\n"
        "            state[ulong(c_loc) * 8ul + 1ul] = log_eps_bar;\n"
        "            state[ulong(c_loc) * 8ul + 2ul] = h_bar;\n"
        "        }\n"
        "    } else {\n"
        "        uint di = s - P.n_warmup;\n"
        "        if (has_draws) {\n"
        "            ulong db = (ulong(cid) * ulong(P.n_draws) + ulong(di)) * ulong(D);\n"
        "            for (uint j = sg_i; j < D; j += 32u) draws_out[db + j] = q_cur[base + j];\n"
        "        }\n"
        "        if (sg_i == 0u) {\n"
        "            state[ulong(c_loc) * 8ul + 3ul] += alpha;\n"
        "            if (isfinite(dh)) state[ulong(c_loc) * 8ul + 4ul] += fabs(dh);\n"
        "            if (is_div) state[ulong(c_loc) * 8ul + 5ul] += 1.0f;\n"
        "        }\n"
        "    }\n"
        "    if (s + 1u == P.n_warmup + P.n_draws) {\n"
        "        ulong qb = ulong(cid) * ulong(D);\n"
        "        for (uint j = sg_i; j < D; j += 32u) q_final[qb + j] = q_cur[base + j];\n"
        "        if (sg_i == 0u) {\n"
        "            float ma = state[ulong(c_loc) * 8ul + 3ul] / float(P.n_draws);\n"
        "            if (has_acc) accept_out[cid] = ma;\n"
        "            stat_out[ulong(c_loc) * 4ul + 0ul] = ma;\n"
        "            stat_out[ulong(c_loc) * 4ul + 1ul] = state[ulong(c_loc) * 8ul + 0ul];\n"
        "            stat_out[ulong(c_loc) * 4ul + 2ul] = state[ulong(c_loc) * 8ul + 4ul];\n"
        "            stat_out[ulong(c_loc) * 4ul + 3ul] = state[ulong(c_loc) * 8ul + 5ul];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        // General 1-simdgroup-per-chain HMC supporting all 6 models and any D >= 1.
        "kernel void mcmc_hmc_generic_f32(\n"
        "    constant HmcP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *x_data [[buffer(3)]],\n"
        "    device const float *y_data [[buffer(4)]],\n"
        "    device const float *gmm_means [[buffer(5)]],\n"
        "    device const float *gmm_iv [[buffer(6)]],\n"
        "    device const float *gmm_lw [[buffer(7)]],\n"
        "    device const float *inv_mass [[buffer(8)]],\n"
        "    device const float *q_init [[buffer(9)]],\n"
        "    device float *q_final [[buffer(10)]],\n"
        "    device float *draws_out [[buffer(11)]],\n"
        "    device float *accept_out [[buffer(12)]],\n"
        "    device float *ws [[buffer(13)]],\n"
        "    device float *stat_out [[buffer(14)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    uint c_loc = tgid;\n"
        "    if (c_loc >= P.n_chains) return;\n"
        "    uint cid = P.c_offset + c_loc;\n"
        "    uint D = P.m.dim;\n"
        "    bool adapt = (P.hflags & 1u) != 0u;\n"
        "    bool no_mh = (P.hflags & 2u) != 0u;\n"
        "    bool has_im = (P.hflags & 4u) != 0u;\n"
        "    bool has_draws = (P.hflags & 8u) != 0u;\n"
        "    bool has_acc = (P.hflags & 16u) != 0u;\n"
        "    ulong wb = ulong(c_loc) * ulong(D) * 5ul;\n"
        "    device float *q_cur = ws + wb;\n"
        "    device float *g_cur = q_cur + D;\n"
        "    device float *q_prop = g_cur + D;\n"
        "    device float *p_mom = q_prop + D;\n"
        "    device float *g_prop = p_mom + D;\n"
        "    ulong qb = ulong(cid) * ulong(D);\n"
        "    for (uint j = sg_i; j < D; j += 32u) q_cur[j] = q_init[qb + j];\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float u_cur = sg_eval_potential(P.m, mu, prec, x_data, y_data,\n"
        "                                    gmm_means, gmm_iv, gmm_lw, q_cur, g_cur, sg_i);\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float dt = P.step_size;\n"
        "    float mu_da = mcmc_log(10.0f * dt);\n"
        "    float log_eps_bar = mcmc_log(dt);\n"
        "    float h_bar = 0.0f;\n"
        "    float chain_acc = 0.0f;\n"
        "    float chain_dh = 0.0f;\n"
        "    uint chain_div = 0u;\n"
        "    uint total_steps = P.n_warmup + P.n_draws;\n"
        "    for (uint s = 0u; s < total_steps; s++) {\n"
        "        float ke0 = sg_sample_momentum(cid, s, P.seed_lo, P.seed_hi, D,\n"
        "                                       has_im, inv_mass, p_mom, sg_i);\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "        float h0 = u_cur + ke0;\n"
        "        float half_dt = 0.5f * dt;\n"
        "        for (uint j = sg_i; j < D; j += 32u) {\n"
        "            q_prop[j] = q_cur[j];\n"
        "            p_mom[j] = fma(-half_dt, g_cur[j], p_mom[j]);\n"
        "        }\n"
        "        float u_prop = u_cur;\n"
        "        for (uint lf = 0u; lf < P.n_leapfrog; lf++) {\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                float im = has_im ? inv_mass[j] : 1.0f;\n"
        "                q_prop[j] = fma(dt, im * p_mom[j], q_prop[j]);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            u_prop = sg_eval_potential(P.m, mu, prec, x_data, y_data,\n"
        "                                       gmm_means, gmm_iv, gmm_lw, q_prop, g_prop, sg_i);\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            float kick = (lf + 1u < P.n_leapfrog) ? -dt : -half_dt;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                p_mom[j] = fma(kick, g_prop[j], p_mom[j]);\n"
        "            }\n"
        "        }\n"
        "        float ke1_p = 0.0f;\n"
        "        for (uint j = sg_i; j < D; j += 32u) {\n"
        "            float im = has_im ? inv_mass[j] : 1.0f;\n"
        "            ke1_p = fma(0.5f * im * p_mom[j], p_mom[j], ke1_p);\n"
        "        }\n"
        "        float ke1 = simd_sum(ke1_p);\n"
        "        float h1 = u_prop + ke1;\n"
        "        float dh = h1 - h0;\n"
        "        bool is_div = (!isfinite(h1) || !isfinite(dh) || dh > 1000.0f);\n"
        "        float alpha = is_div ? 0.0f : (dh <= 0.0f ? 1.0f : mcmc_exp(-dh));\n"
        "        bool accept = false;\n"
        "        if (no_mh) {\n"
        "            accept = isfinite(h1);\n"
        "        } else if (!is_div) {\n"
        "            uint4 ur = philox4x32_10(cid, s, 1u, 0u, P.seed_lo, P.seed_hi);\n"
        "            float u_mh = u32_to_u01_open(ur.x);\n"
        "            accept = (dh <= 0.0f || mcmc_log(u_mh) < -dh);\n"
        "        }\n"
        "        if (accept) {\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                q_cur[j] = q_prop[j];\n"
        "                g_cur[j] = g_prop[j];\n"
        "            }\n"
        "            u_cur = u_prop;\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "        if (s < P.n_warmup) {\n"
        "            if (adapt) {\n"
        "                float m_it = float(s + 1u);\n"
        "                float w = 1.0f / (m_it + 10.0f);\n"
        "                h_bar = (1.0f - w) * h_bar + w * (P.target_accept - alpha);\n"
        "                float log_eps = mu_da - (precise::sqrt(m_it) / 0.05f) * h_bar;\n"
        "                float eta = mcmc_exp(-0.75f * mcmc_log(m_it));\n"
        "                log_eps_bar = eta * log_eps + (1.0f - eta) * log_eps_bar;\n"
        "                dt = mcmc_exp(clamp(log_eps, -12.0f, 4.0f));\n"
        "                if (s + 1u == P.n_warmup) dt = mcmc_exp(clamp(log_eps_bar, -12.0f, 4.0f));\n"
        "            }\n"
        "        } else {\n"
        "            uint di = s - P.n_warmup;\n"
        "            chain_acc += alpha;\n"
        "            if (isfinite(dh)) chain_dh += fabs(dh);\n"
        "            if (is_div) chain_div++;\n"
        "            if (has_draws) {\n"
        "                ulong db = (ulong(cid) * ulong(P.n_draws) + ulong(di)) * ulong(D);\n"
        "                for (uint j = sg_i; j < D; j += 32u) draws_out[db + j] = q_cur[j];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint j = sg_i; j < D; j += 32u) q_final[qb + j] = q_cur[j];\n"
        "    if (sg_i == 0u) {\n"
        "        float ma = chain_acc / float(P.n_draws);\n"
        "        if (has_acc) accept_out[cid] = ma;\n"
        "        stat_out[ulong(c_loc) * 4ul + 0ul] = ma;\n"
        "        stat_out[ulong(c_loc) * 4ul + 1ul] = dt;\n"
        "        stat_out[ulong(c_loc) * 4ul + 2ul] = chain_dh;\n"
        "        stat_out[ulong(c_loc) * 4ul + 3ul] = float(chain_div);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mcmc_hmc_summary_f32(\n"
        "    device const float *stat [[buffer(0)]],\n"
        "    device float *summary_out [[buffer(1)]],\n"
        "    constant uint2 &cd [[buffer(2)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[256], s1[256], s2[256], s3[256];\n"
        "    uint C = cd.x; uint n_draws = cd.y;\n"
        "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
        "    for (uint i = lid; i < C; i += 256u) {\n"
        "        a0 += stat[ulong(i) * 4ul + 0ul];\n"
        "        a1 += stat[ulong(i) * 4ul + 1ul];\n"
        "        a2 += stat[ulong(i) * 4ul + 2ul];\n"
        "        a3 += stat[ulong(i) * 4ul + 3ul];\n"
        "    }\n"
        "    s0[lid] = a0; s1[lid] = a1; s2[lid] = a2; s3[lid] = a3;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) {\n"
        "            s0[lid] += s0[lid + st]; s1[lid] += s1[lid + st];\n"
        "            s2[lid] += s2[lid + st]; s3[lid] += s3[lid + st];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float inv_c = 1.0f / float(C);\n"
        "        float inv_tot = 1.0f / (float(C) * float(n_draws));\n"
        "        summary_out[0] = s0[0] * inv_c;\n"
        "        summary_out[1] = s1[0] * inv_c;\n"
        "        summary_out[2] = s2[0] * inv_tot;\n"
        "        summary_out[3] = s3[0] * inv_tot;\n"
        "    }\n"
        "}\n"
        "\n"
        // Stack-free iterative multi-chain NUTS (1 simdgroup = 32 threads / chain).
        // Zero recursion, zero intra-simdgroup divergence, all 6 models, any D >= 1.
        "kernel void mcmc_nuts_gen_f32(\n"
        "    constant NutsP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *x_data [[buffer(3)]],\n"
        "    device const float *y_data [[buffer(4)]],\n"
        "    device const float *gmm_means [[buffer(5)]],\n"
        "    device const float *gmm_iv [[buffer(6)]],\n"
        "    device const float *gmm_lw [[buffer(7)]],\n"
        "    device const float *inv_mass [[buffer(8)]],\n"
        "    device const float *q_init [[buffer(9)]],\n"
        "    device float *q_final [[buffer(10)]],\n"
        "    device float *draws_out [[buffer(11)]],\n"
        "    device float *accept_out [[buffer(12)]],\n"
        "    device uint *depth_out [[buffer(13)]],\n"
        "    device float *ws [[buffer(14)]],\n"
        "    device float *stat_out [[buffer(15)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    uint c_loc = tgid;\n"
        "    if (c_loc >= P.n_chains) return;\n"
        "    uint cid = P.c_offset + c_loc;\n"
        "    uint D = P.m.dim;\n"
        "    uint max_d = P.max_depth;\n"
        "    bool adapt = (P.nflags & 1u) != 0u;\n"
        "    bool has_im = (P.nflags & 2u) != 0u;\n"
        "    bool has_draws = (P.nflags & 4u) != 0u;\n"
        "    bool has_acc = (P.nflags & 8u) != 0u;\n"
        "    bool has_dep = (P.nflags & 16u) != 0u;\n"
        "    ulong stride_v = ulong(15u + 2u * max_d) * ulong(D);\n"
        "    device float *base_w = ws + ulong(c_loc) * stride_v;\n"
        "    device float *q_cur = base_w + 0ul * D;\n"
        "    device float *g_cur = base_w + 1ul * D;\n"
        "    device float *q_m   = base_w + 2ul * D;\n"
        "    device float *p_m   = base_w + 3ul * D;\n"
        "    device float *g_m   = base_w + 4ul * D;\n"
        "    device float *q_p   = base_w + 5ul * D;\n"
        "    device float *p_p   = base_w + 6ul * D;\n"
        "    device float *g_p   = base_w + 7ul * D;\n"
        "    device float *q_pr  = base_w + 8ul * D;\n"
        "    device float *g_pr  = base_w + 9ul * D;\n"
        "    device float *sub_q = base_w + 10ul * D;\n"
        "    device float *sub_g = base_w + 11ul * D;\n"
        "    device float *cur_q = base_w + 12ul * D;\n"
        "    device float *cur_p = base_w + 13ul * D;\n"
        "    device float *cur_g = base_w + 14ul * D;\n"
        "    device float *ckpt_q = base_w + 15ul * D;\n"
        "    device float *ckpt_p = ckpt_q + ulong(max_d) * ulong(D);\n"
        "\n"
        "    ulong qb = ulong(cid) * ulong(D);\n"
        "    for (uint j = sg_i; j < D; j += 32u) q_cur[j] = q_init[qb + j];\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float u_cur = sg_eval_potential(P.m, mu, prec, x_data, y_data,\n"
        "                                    gmm_means, gmm_iv, gmm_lw, q_cur, g_cur, sg_i);\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float dt = P.step_size;\n"
        "    float mu_da = mcmc_log(10.0f * dt);\n"
        "    float log_eps_bar = mcmc_log(dt);\n"
        "    float h_bar = 0.0f;\n"
        "    float chain_acc = 0.0f;\n"
        "    float chain_dep = 0.0f;\n"
        "    float chain_stp = 0.0f;\n"
        "    uint chain_div = 0u;\n"
        "    uint last_dep = 0u;\n"
        "    uint total_draws = P.n_warmup + P.n_draws;\n"
        "\n"
        "    for (uint s = 0u; s < total_draws; s++) {\n"
        "        float ke0 = sg_sample_momentum(cid, s, P.seed_lo, P.seed_hi, D,\n"
        "                                       has_im, inv_mass, p_m, sg_i);\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "        float h0 = u_cur + ke0;\n"
        "        for (uint j = sg_i; j < D; j += 32u) {\n"
        "            float qv = q_cur[j]; float gv = g_cur[j]; float pv = p_m[j];\n"
        "            q_m[j] = qv; g_m[j] = gv;\n"
        "            q_p[j] = qv; p_p[j] = pv; g_p[j] = gv;\n"
        "            q_pr[j] = qv; g_pr[j] = gv;\n"
        "        }\n"
        "        float u_pr = u_cur;\n"
        "        float log_sum_w = 0.0f;\n"
        "        float alpha_sum = 0.0f;\n"
        "        uint n_alpha = 0u;\n"
        "        uint tree_depth = 0u;\n"
        "        uint total_lf = 0u;\n"
        "        bool divergent = false;\n"
        "        for (uint depth = 0u; depth < max_d; depth++) {\n"
        "            uint4 dir_r = philox4x32_10(cid, s, 2u, depth, P.seed_lo, P.seed_hi);\n"
        "            int dir = (dir_r.x & 1u) != 0u ? 1 : -1;\n"
        "            float sdt = dir > 0 ? dt : -dt;\n"
        "            float hsdt = 0.5f * sdt;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                cur_q[j] = dir > 0 ? q_p[j] : q_m[j];\n"
        "                cur_p[j] = dir > 0 ? p_p[j] : p_m[j];\n"
        "                cur_g[j] = dir > 0 ? g_p[j] : g_m[j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            float sub_lw = -INFINITY;\n"
        "            float sub_u = u_cur;\n"
        "            bool sub_turn = false;\n"
        "            bool sub_div = false;\n"
        "            uint n_sub = 1u << depth;\n"
        "            for (uint k = 0u; k < n_sub; k++) {\n"
        "                for (uint j = sg_i; j < D; j += 32u) {\n"
        "                    float im = has_im ? inv_mass[j] : 1.0f;\n"
        "                    float pv = fma(-hsdt, cur_g[j], cur_p[j]);\n"
        "                    cur_p[j] = pv;\n"
        "                    cur_q[j] = fma(sdt, im * pv, cur_q[j]);\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_device);\n"
        "                float u_new = sg_eval_potential(P.m, mu, prec, x_data, y_data,\n"
        "                                                gmm_means, gmm_iv, gmm_lw, cur_q, cur_g, sg_i);\n"
        "                simdgroup_barrier(mem_flags::mem_device);\n"
        "                float ke_p = 0.0f;\n"
        "                for (uint j = sg_i; j < D; j += 32u) {\n"
        "                    float im = has_im ? inv_mass[j] : 1.0f;\n"
        "                    float pv = fma(-hsdt, cur_g[j], cur_p[j]);\n"
        "                    cur_p[j] = pv;\n"
        "                    ke_p = fma(0.5f * im * pv, pv, ke_p);\n"
        "                }\n"
        "                total_lf++;\n"
        "                float ke_new = simd_sum(ke_p);\n"
        "                float h_new = u_new + ke_new;\n"
        "                float dh = h_new - h0;\n"
        "                if (!isfinite(h_new) || !isfinite(dh) || dh > P.max_delta_h) {\n"
        "                    sub_div = true;\n"
        "                    divergent = true;\n"
        "                    break;\n"
        "                }\n"
        "                alpha_sum += (dh <= 0.0f) ? 1.0f : mcmc_exp(-dh);\n"
        "                n_alpha++;\n"
        "                float lw = -dh;\n"
        "                float new_sub_lw = mcmc_log_add_exp(sub_lw, lw);\n"
        "                bool pick = (k == 0u);\n"
        "                if (!pick) {\n"
        "                    uint4 lr = philox4x32_10(cid, s, 3u, (1u << depth) + k, P.seed_lo, P.seed_hi);\n"
        "                    pick = (u32_to_u01_open(lr.x) < mcmc_exp(lw - new_sub_lw));\n"
        "                }\n"
        "                if (pick) {\n"
        "                    for (uint j = sg_i; j < D; j += 32u) {\n"
        "                        sub_q[j] = cur_q[j]; sub_g[j] = cur_g[j];\n"
        "                    }\n"
        "                    sub_u = u_new;\n"
        "                }\n"
        "                sub_lw = new_sub_lw;\n"
        "                if ((k & 1u) == 0u) {\n"
        "                    uint slot = popcount(k);\n"
        "                    ulong cb = ulong(slot) * ulong(D);\n"
        "                    for (uint j = sg_i; j < D; j += 32u) {\n"
        "                        ckpt_q[cb + j] = cur_q[j]; ckpt_p[cb + j] = cur_p[j];\n"
        "                    }\n"
        "                } else {\n"
        "                    uint pop = popcount(k);\n"
        "                    uint invk = ~k;\n"
        "                    uint trailing = (invk != 0u) ? ctz(invk) : 32u;\n"
        "                    for (uint ml = 1u; ml <= trailing && ml <= pop; ml++) {\n"
        "                        uint slot = pop - ml;\n"
        "                        ulong cb = ulong(slot) * ulong(D);\n"
        "                        float d0_p = 0.0f, d1_p = 0.0f;\n"
        "                        for (uint j = sg_i; j < D; j += 32u) {\n"
        "                            float im = has_im ? inv_mass[j] : 1.0f;\n"
        "                            float cq = ckpt_q[cb + j]; float cp = ckpt_p[cb + j];\n"
        "                            float qv = cur_q[j]; float pv = cur_p[j];\n"
        "                            float dq = dir > 0 ? (qv - cq) : (cq - qv);\n"
        "                            float pmin = dir > 0 ? cp : pv;\n"
        "                            float ppls = dir > 0 ? pv : cp;\n"
        "                            d0_p = fma(dq, im * pmin, d0_p);\n"
        "                            d1_p = fma(dq, im * ppls, d1_p);\n"
        "                        }\n"
        "                        float d0 = simd_sum(d0_p);\n"
        "                        float d1 = simd_sum(d1_p);\n"
        "                        if (d0 < 0.0f || d1 < 0.0f) { sub_turn = true; break; }\n"
        "                    }\n"
        "                    if (sub_turn) break;\n"
        "                }\n"
        "            }\n"
        "            tree_depth = depth + 1u;\n"
        "            if (sub_div || sub_turn) break;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                if (dir > 0) { q_p[j] = cur_q[j]; p_p[j] = cur_p[j]; g_p[j] = cur_g[j]; }\n"
        "                else { q_m[j] = cur_q[j]; p_m[j] = cur_p[j]; g_m[j] = cur_g[j]; }\n"
        "            }\n"
        "            float acc_sub = (sub_lw >= log_sum_w) ? 1.0f : mcmc_exp(sub_lw - log_sum_w);\n"
        "            if (u32_to_u01_open(dir_r.y) < acc_sub) {\n"
        "                for (uint j = sg_i; j < D; j += 32u) {\n"
        "                    q_pr[j] = sub_q[j]; g_pr[j] = sub_g[j];\n"
        "                }\n"
        "                u_pr = sub_u;\n"
        "            }\n"
        "            log_sum_w = mcmc_log_add_exp(log_sum_w, sub_lw);\n"
        "            float fd0_p = 0.0f, fd1_p = 0.0f;\n"
        "            for (uint j = sg_i; j < D; j += 32u) {\n"
        "                float im = has_im ? inv_mass[j] : 1.0f;\n"
        "                float dq = q_p[j] - q_m[j];\n"
        "                fd0_p = fma(dq, im * p_m[j], fd0_p);\n"
        "                fd1_p = fma(dq, im * p_p[j], fd1_p);\n"
        "            }\n"
        "            if (simd_sum(fd0_p) < 0.0f || simd_sum(fd1_p) < 0.0f) break;\n"
        "        }\n"
        "        for (uint j = sg_i; j < D; j += 32u) {\n"
        "            q_cur[j] = q_pr[j]; g_cur[j] = g_pr[j];\n"
        "        }\n"
        "        u_cur = u_pr;\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "        float alpha_draw = n_alpha > 0u ? (alpha_sum / float(n_alpha)) : 0.0f;\n"
        "        if (s < P.n_warmup) {\n"
        "            if (adapt) {\n"
        "                float m_it = float(s + 1u);\n"
        "                float w = 1.0f / (m_it + 10.0f);\n"
        "                h_bar = (1.0f - w) * h_bar + w * (P.target_accept - alpha_draw);\n"
        "                float log_eps = mu_da - (precise::sqrt(m_it) / 0.05f) * h_bar;\n"
        "                float eta = mcmc_exp(-0.75f * mcmc_log(m_it));\n"
        "                log_eps_bar = eta * log_eps + (1.0f - eta) * log_eps_bar;\n"
        "                dt = mcmc_exp(clamp(log_eps, -12.0f, 4.0f));\n"
        "                if (s + 1u == P.n_warmup) dt = mcmc_exp(clamp(log_eps_bar, -12.0f, 4.0f));\n"
        "            }\n"
        "        } else {\n"
        "            uint di = s - P.n_warmup;\n"
        "            chain_acc += alpha_draw;\n"
        "            chain_dep += float(tree_depth);\n"
        "            chain_stp += float(total_lf);\n"
        "            last_dep = tree_depth;\n"
        "            if (divergent) chain_div++;\n"
        "            if (has_draws) {\n"
        "                ulong db = (ulong(cid) * ulong(P.n_draws) + ulong(di)) * ulong(D);\n"
        "                for (uint j = sg_i; j < D; j += 32u) draws_out[db + j] = q_cur[j];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint j = sg_i; j < D; j += 32u) q_final[qb + j] = q_cur[j];\n"
        "    if (sg_i == 0u) {\n"
        "        float ma = chain_acc / float(P.n_draws);\n"
        "        if (has_acc) accept_out[cid] = ma;\n"
        "        if (has_dep) depth_out[cid] = last_dep;\n"
        "        stat_out[ulong(c_loc) * 5ul + 0ul] = ma;\n"
        "        stat_out[ulong(c_loc) * 5ul + 1ul] = chain_dep;\n"
        "        stat_out[ulong(c_loc) * 5ul + 2ul] = chain_stp;\n"
        "        stat_out[ulong(c_loc) * 5ul + 3ul] = float(chain_div);\n"
        "        stat_out[ulong(c_loc) * 5ul + 4ul] = dt;\n"
        "    }\n"
        "}\n"
        "\n"
        // Register-resident NUTS fast path for D <= 128, max_depth <= 6 on
        // MVN_DIAG, MVN_PREC, ROSENBROCK, FUNNEL (zero device scratch!).
        "static inline float nuts_reg_eval(\n"
        "    constant ModelP &M, device const float *mu, device const float *prec,\n"
        "    const thread float q[4], thread float g[4], uint D, uint sg_i) {\n"
        "    if (M.kind == 0u) {\n"
        "        float acc = 0.0f;\n"
        "        uint nchunks = (D + 31u) >> 5u;\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            uint j = sg_i + t * 32u;\n"
        "            if (j < D) {\n"
        "                float r = ((M.flags & 1u) != 0u) ? (q[t] - mu[j]) : q[t];\n"
        "                float pr = ((M.flags & 2u) != 0u) ? prec[j] : 1.0f;\n"
        "                float gj = pr * r;\n"
        "                g[t] = gj;\n"
        "                acc = fma(r, gj, acc);\n"
        "            } else { g[t] = 0.0f; }\n"
        "        }\n"
        "        return 0.5f * simd_sum(acc);\n"
        "    } else if (M.kind == 1u) {\n"
        "        uint nchunks = (D + 31u) >> 5u;\n"
        "        float rloc[4];\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            uint j = sg_i + t * 32u;\n"
        "            rloc[t] = (j < D) ? (((M.flags & 1u) != 0u) ? (q[t] - mu[j]) : q[t]) : 0.0f;\n"
        "            g[t] = 0.0f;\n"
        "        }\n"
        "        for (uint ch = 0u; ch < nchunks; ch++) {\n"
        "            float rv = rloc[ch];\n"
        "            uint kmax = min(32u, D - ch * 32u);\n"
        "            uint kbase_i = ch * 32u;\n"
        "            for (uint sl = 0u; sl < kmax; sl++) {\n"
        "                float rk = simd_broadcast(rv, ushort(sl));\n"
        "                ulong kbase = ulong(kbase_i + sl) * ulong(D);\n"
        "                for (uint t = 0u; t < nchunks; t++) {\n"
        "                    uint row = sg_i + t * 32u;\n"
        "                    if (row < D) g[t] = fma(prec[kbase + row], rk, g[t]);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float u_acc = 0.0f;\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            if (sg_i + t * 32u < D) u_acc = fma(rloc[t], g[t], u_acc);\n"
        "        }\n"
        "        return 0.5f * simd_sum(u_acc);\n"
        "    } else if (M.kind == 3u) {\n"
        "        float a = M.param_a == 0.0f ? 1.0f : M.param_a;\n"
        "        float b = M.param_b == 0.0f ? 10.0f : M.param_b;\n"
        "        float c = M.param_c;\n"
        "        float u_p = 0.0f;\n"
        "        uint nchunks = (D + 31u) >> 5u;\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            uint j = sg_i + t * 32u;\n"
        "            float qv = q[t];\n"
        "            float pair_v = simd_shuffle_xor(qv, 1);\n"
        "            if (j < D) {\n"
        "                if ((j & 1u) == 0u && j + 1u < D) {\n"
        "                    float dx = qv - c; float dy = pair_v - qv * qv;\n"
        "                    u_p += 0.5f * a * dx * dx + 0.5f * b * dy * dy;\n"
        "                    g[t] = a * dx - 2.0f * b * qv * dy;\n"
        "                } else if ((j & 1u) == 1u) {\n"
        "                    float dy = qv - pair_v * pair_v;\n"
        "                    g[t] = b * dy;\n"
        "                } else {\n"
        "                    u_p += 0.5f * a * qv * qv;\n"
        "                    g[t] = a * qv;\n"
        "                }\n"
        "            } else { g[t] = 0.0f; }\n"
        "        }\n"
        "        return simd_sum(u_p);\n"
        "    } else {\n"
        "        float sv = M.param_a == 0.0f ? 3.0f : M.param_a;\n"
        "        float inv_sv2 = 1.0f / (sv * sv);\n"
        "        float v = simd_broadcast(q[0], 0);\n"
        "        float ev = mcmc_exp(-v);\n"
        "        float sx2 = 0.0f;\n"
        "        uint nchunks = (D + 31u) >> 5u;\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            uint j = sg_i + t * 32u;\n"
        "            if (j > 0u && j < D) {\n"
        "                float x = q[t];\n"
        "                sx2 = fma(x, x, sx2);\n"
        "                g[t] = ev * x;\n"
        "            } else { g[t] = 0.0f; }\n"
        "        }\n"
        "        float sum_x2 = simd_sum(sx2);\n"
        "        float quad = sum_x2 == 0.0f ? 0.0f : 0.5f * ev * sum_x2;\n"
        "        float dm1 = float(D - 1u);\n"
        "        if (sg_i == 0u) g[0] = v * inv_sv2 + 0.5f * dm1 - quad;\n"
        "        return 0.5f * v * v * inv_sv2 + 0.5f * dm1 * v + quad;\n"
        "    }\n"
        "}\n"
        "kernel void mcmc_nuts_reg_f32(\n"
        "    constant NutsP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *inv_mass [[buffer(3)]],\n"
        "    device const float *q_init [[buffer(4)]],\n"
        "    device float *q_final [[buffer(5)]],\n"
        "    device float *draws_out [[buffer(6)]],\n"
        "    device float *accept_out [[buffer(7)]],\n"
        "    device uint *depth_out [[buffer(8)]],\n"
        "    device float *stat_out [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    // 4 chains per threadgroup (128 threads = 4 simdgroups), 24 KiB TG checkpoint SRAM.\n"
        "    threadgroup float sm_ckpt[4u * 12u * 128u];\n"
        "    uint c_loc = tgid * 4u + sg_id;\n"
        "    if (c_loc >= P.n_chains) return;\n"
        "    uint cid = P.c_offset + c_loc;\n"
        "    uint D = P.m.dim;\n"
        "    uint nchunks = (D + 31u) >> 5u;\n"
        "    uint max_d = P.max_depth;\n"
        "    bool adapt = (P.nflags & 1u) != 0u;\n"
        "    bool has_im = (P.nflags & 2u) != 0u;\n"
        "    bool has_draws = (P.nflags & 4u) != 0u;\n"
        "    bool has_acc = (P.nflags & 8u) != 0u;\n"
        "    bool has_dep = (P.nflags & 16u) != 0u;\n"
        "    float im[4], inv_sqrt_im[4];\n"
        "    float q_cur[4], g_cur[4], q_m[4], p_m[4], g_m[4];\n"
        "    float q_p[4], p_p[4], g_p[4], q_pr[4], g_pr[4];\n"
        "    float sub_q[4], sub_g[4], cur_q[4], cur_p[4], cur_g[4];\n"
        "    uint ck_base = sg_id * (12u * 128u);\n"
        "    ulong qb = ulong(cid) * ulong(D);\n"
        "    for (uint t = 0u; t < 4u; t++) {\n"
        "        uint j = sg_i + t * 32u;\n"
        "        bool vj = j < D;\n"
        "        im[t] = (vj && has_im) ? inv_mass[j] : 1.0f;\n"
        "        inv_sqrt_im[t] = 1.0f / precise::sqrt(im[t]);\n"
        "        q_cur[t] = vj ? q_init[qb + j] : 0.0f;\n"
        "        g_cur[t] = 0.0f;\n"
        "    }\n"
        "    float u_cur = nuts_reg_eval(P.m, mu, prec, q_cur, g_cur, D, sg_i);\n"
        "    float dt = P.step_size;\n"
        "    float mu_da = mcmc_log(10.0f * dt);\n"
        "    float log_eps_bar = mcmc_log(dt);\n"
        "    float h_bar = 0.0f;\n"
        "    float chain_acc = 0.0f, chain_dep = 0.0f, chain_stp = 0.0f;\n"
        "    uint chain_div = 0u, last_dep = 0u;\n"
        "    uint total_draws = P.n_warmup + P.n_draws;\n"
        "    for (uint s = 0u; s < total_draws; s++) {\n"
        "        // Single uniform Philox+Box-Muller per simd thread -> 4x less PRNG work, bit-identical!\n"
        "        float4 z4 = box_muller_4(philox4x32_10(cid, s, 0u, sg_i, P.seed_lo, P.seed_hi));\n"
        "        uint w = sg_i & 3u;\n"
        "        float ke0_p = 0.0f;\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            ushort src = ushort(t * 8u + (sg_i >> 2u));\n"
        "            float zx = simd_shuffle(z4.x, src);\n"
        "            float zy = simd_shuffle(z4.y, src);\n"
        "            float zz = simd_shuffle(z4.z, src);\n"
        "            float zw = simd_shuffle(z4.w, src);\n"
        "            float zv = (w == 0u) ? zx : ((w == 1u) ? zy : ((w == 2u) ? zz : zw));\n"
        "            uint j = sg_i + t * 32u;\n"
        "            if (j < D) {\n"
        "                p_m[t] = zv * inv_sqrt_im[t];\n"
        "                ke0_p = fma(0.5f * zv, zv, ke0_p);\n"
        "            } else { p_m[t] = 0.0f; }\n"
        "        }\n"
        "        float h0 = u_cur + simd_sum(ke0_p);\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            q_m[t] = q_cur[t]; g_m[t] = g_cur[t];\n"
        "            q_p[t] = q_cur[t]; p_p[t] = p_m[t]; g_p[t] = g_cur[t];\n"
        "            q_pr[t] = q_cur[t]; g_pr[t] = g_cur[t];\n"
        "        }\n"
        "        float u_pr = u_cur, log_sum_w = 0.0f, alpha_sum = 0.0f;\n"
        "        uint n_alpha = 0u, tree_depth = 0u, total_lf = 0u;\n"
        "        bool divergent = false;\n"
        "        for (uint depth = 0u; depth < max_d; depth++) {\n"
        "            uint4 dir_r = philox4x32_10(cid, s, 2u, depth, P.seed_lo, P.seed_hi);\n"
        "            int dir = (dir_r.x & 1u) != 0u ? 1 : -1;\n"
        "            float sdt = dir > 0 ? dt : -dt;\n"
        "            float hsdt = 0.5f * sdt;\n"
        "            for (uint t = 0u; t < nchunks; t++) {\n"
        "                cur_q[t] = dir > 0 ? q_p[t] : q_m[t];\n"
        "                cur_p[t] = dir > 0 ? p_p[t] : p_m[t];\n"
        "                cur_g[t] = dir > 0 ? g_p[t] : g_m[t];\n"
        "            }\n"
        "            float sub_lw = -INFINITY, sub_u = u_cur;\n"
        "            bool sub_turn = false, sub_div = false;\n"
        "            uint n_sub = 1u << depth;\n"
        "            for (uint k = 0u; k < n_sub; k++) {\n"
        "                for (uint t = 0u; t < nchunks; t++) {\n"
        "                    cur_p[t] = fma(-hsdt, cur_g[t], cur_p[t]);\n"
        "                    cur_q[t] = fma(sdt, im[t] * cur_p[t], cur_q[t]);\n"
        "                }\n"
        "                float u_new = nuts_reg_eval(P.m, mu, prec, cur_q, cur_g, D, sg_i);\n"
        "                float ke_p = 0.0f;\n"
        "                for (uint t = 0u; t < nchunks; t++) {\n"
        "                    cur_p[t] = fma(-hsdt, cur_g[t], cur_p[t]);\n"
        "                    if (sg_i + t * 32u < D) ke_p = fma(0.5f * im[t] * cur_p[t], cur_p[t], ke_p);\n"
        "                }\n"
        "                total_lf++;\n"
        "                float h_new = u_new + simd_sum(ke_p);\n"
        "                float dh = h_new - h0;\n"
        "                if (!isfinite(h_new) || !isfinite(dh) || dh > P.max_delta_h) {\n"
        "                    sub_div = true; divergent = true; break;\n"
        "                }\n"
        "                alpha_sum += (dh <= 0.0f) ? 1.0f : mcmc_exp(-dh);\n"
        "                n_alpha++;\n"
        "                float lw = -dh;\n"
        "                float new_sub_lw = mcmc_log_add_exp(sub_lw, lw);\n"
        "                bool pick = (k == 0u);\n"
        "                if (!pick) {\n"
        "                    uint4 lr = philox4x32_10(cid, s, 3u, (1u << depth) + k, P.seed_lo, P.seed_hi);\n"
        "                    pick = (u32_to_u01_open(lr.x) < mcmc_exp(lw - new_sub_lw));\n"
        "                }\n"
        "                if (pick) {\n"
        "                    for (uint t = 0u; t < nchunks; t++) { sub_q[t] = cur_q[t]; sub_g[t] = cur_g[t]; }\n"
        "                    sub_u = u_new;\n"
        "                }\n"
        "                sub_lw = new_sub_lw;\n"
        "                if ((k & 1u) == 0u) {\n"
        "                    uint slot = popcount(k);\n"
        "                    uint sb = ck_base + slot * 256u;\n"
        "                    for (uint t = 0u; t < nchunks; t++) {\n"
        "                        uint off = t * 32u + sg_i;\n"
        "                        sm_ckpt[sb + off] = cur_q[t];\n"
        "                        sm_ckpt[sb + 128u + off] = cur_p[t];\n"
        "                    }\n"
        "                } else {\n"
        "                    uint pop = popcount(k);\n"
        "                    uint invk = ~k;\n"
        "                    uint trailing = (invk != 0u) ? ctz(invk) : 32u;\n"
        "                    for (uint ml = 1u; ml <= trailing && ml <= pop; ml++) {\n"
        "                        uint slot = pop - ml;\n"
        "                        uint sb = ck_base + slot * 256u;\n"
        "                        float d0_p = 0.0f, d1_p = 0.0f;\n"
        "                        for (uint t = 0u; t < nchunks; t++) {\n"
        "                            if (sg_i + t * 32u < D) {\n"
        "                                uint off = t * 32u + sg_i;\n"
        "                                float cq = sm_ckpt[sb + off];\n"
        "                                float cp = sm_ckpt[sb + 128u + off];\n"
        "                                float dq = dir > 0 ? (cur_q[t] - cq) : (cq - cur_q[t]);\n"
        "                                float pmin = dir > 0 ? cp : cur_p[t];\n"
        "                                float ppls = dir > 0 ? cur_p[t] : cp;\n"
        "                                d0_p = fma(dq, im[t] * pmin, d0_p);\n"
        "                                d1_p = fma(dq, im[t] * ppls, d1_p);\n"
        "                            }\n"
        "                        }\n"
        "                        if (simd_sum(d0_p) < 0.0f || simd_sum(d1_p) < 0.0f) { sub_turn = true; break; }\n"
        "                    }\n"
        "                    if (sub_turn) break;\n"
        "                }\n"
        "            }\n"
        "            tree_depth = depth + 1u;\n"
        "            if (sub_div || sub_turn) break;\n"
        "            for (uint t = 0u; t < nchunks; t++) {\n"
        "                if (dir > 0) { q_p[t] = cur_q[t]; p_p[t] = cur_p[t]; g_p[t] = cur_g[t]; }\n"
        "                else { q_m[t] = cur_q[t]; p_m[t] = cur_p[t]; g_m[t] = cur_g[t]; }\n"
        "            }\n"
        "            float acc_sub = (sub_lw >= log_sum_w) ? 1.0f : mcmc_exp(sub_lw - log_sum_w);\n"
        "            if (u32_to_u01_open(dir_r.y) < acc_sub) {\n"
        "                for (uint t = 0u; t < nchunks; t++) { q_pr[t] = sub_q[t]; g_pr[t] = sub_g[t]; }\n"
        "                u_pr = sub_u;\n"
        "            }\n"
        "            log_sum_w = mcmc_log_add_exp(log_sum_w, sub_lw);\n"
        "            float fd0_p = 0.0f, fd1_p = 0.0f;\n"
        "            for (uint t = 0u; t < nchunks; t++) {\n"
        "                if (sg_i + t * 32u < D) {\n"
        "                    float dq = q_p[t] - q_m[t];\n"
        "                    fd0_p = fma(dq, im[t] * p_m[t], fd0_p);\n"
        "                    fd1_p = fma(dq, im[t] * p_p[t], fd1_p);\n"
        "                }\n"
        "            }\n"
        "            if (simd_sum(fd0_p) < 0.0f || simd_sum(fd1_p) < 0.0f) break;\n"
        "        }\n"
        "        for (uint t = 0u; t < nchunks; t++) { q_cur[t] = q_pr[t]; g_cur[t] = g_pr[t]; }\n"
        "        u_cur = u_pr;\n"
        "        float alpha_draw = n_alpha > 0u ? (alpha_sum / float(n_alpha)) : 0.0f;\n"
        "        if (s < P.n_warmup) {\n"
        "            if (adapt) {\n"
        "                float m_it = float(s + 1u);\n"
        "                float w = 1.0f / (m_it + 10.0f);\n"
        "                h_bar = (1.0f - w) * h_bar + w * (P.target_accept - alpha_draw);\n"
        "                float log_eps = mu_da - (precise::sqrt(m_it) / 0.05f) * h_bar;\n"
        "                float eta = mcmc_exp(-0.75f * mcmc_log(m_it));\n"
        "                log_eps_bar = eta * log_eps + (1.0f - eta) * log_eps_bar;\n"
        "                dt = mcmc_exp(clamp(log_eps, -12.0f, 4.0f));\n"
        "                if (s + 1u == P.n_warmup) dt = mcmc_exp(clamp(log_eps_bar, -12.0f, 4.0f));\n"
        "            }\n"
        "        } else {\n"
        "            uint di = s - P.n_warmup;\n"
        "            chain_acc += alpha_draw;\n"
        "            chain_dep += float(tree_depth);\n"
        "            chain_stp += float(total_lf);\n"
        "            last_dep = tree_depth;\n"
        "            if (divergent) chain_div++;\n"
        "            if (has_draws) {\n"
        "                ulong db = (ulong(cid) * ulong(P.n_draws) + ulong(di)) * ulong(D);\n"
        "                for (uint t = 0u; t < 4u; t++) {\n"
        "                    uint j = sg_i + t * 32u;\n"
        "                    if (j < D) draws_out[db + j] = q_cur[t];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint t = 0u; t < 4u; t++) {\n"
        "        uint j = sg_i + t * 32u;\n"
        "        if (j < D) q_final[qb + j] = q_cur[t];\n"
        "    }\n"
        "    if (sg_i == 0u) {\n"
        "        float ma = chain_acc / float(P.n_draws);\n"
        "        if (has_acc) accept_out[cid] = ma;\n"
        "        if (has_dep) depth_out[cid] = last_dep;\n"
        "        stat_out[ulong(c_loc) * 5ul + 0ul] = ma;\n"
        "        stat_out[ulong(c_loc) * 5ul + 1ul] = chain_dep;\n"
        "        stat_out[ulong(c_loc) * 5ul + 2ul] = chain_stp;\n"
        "        stat_out[ulong(c_loc) * 5ul + 3ul] = float(chain_div);\n"
        "        stat_out[ulong(c_loc) * 5ul + 4ul] = dt;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mcmc_nuts_summary_f32(\n"
        "    device const float *stat [[buffer(0)]],\n"
        "    device float *summary_out [[buffer(1)]],\n"
        "    constant uint2 &cd [[buffer(2)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[256], s1[256], s2[256], s3[256];\n"
        "    uint C = cd.x; uint n_draws = cd.y;\n"
        "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
        "    for (uint i = lid; i < C; i += 256u) {\n"
        "        a0 += stat[ulong(i) * 5ul + 0ul];\n"
        "        a1 += stat[ulong(i) * 5ul + 1ul];\n"
        "        a2 += stat[ulong(i) * 5ul + 2ul];\n"
        "        a3 += stat[ulong(i) * 5ul + 3ul];\n"
        "    }\n"
        "    s0[lid] = a0; s1[lid] = a1; s2[lid] = a2; s3[lid] = a3;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) {\n"
        "            s0[lid] += s0[lid + st]; s1[lid] += s1[lid + st];\n"
        "            s2[lid] += s2[lid + st]; s3[lid] += s3[lid + st];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float inv_c = 1.0f / float(C);\n"
        "        float inv_tot = 1.0f / (float(C) * float(n_draws));\n"
        "        summary_out[0] = s0[0] * inv_c;\n"
        "        summary_out[1] = s1[0] * inv_tot;\n"
        "        summary_out[2] = s2[0] * inv_tot;\n"
        "        summary_out[3] = s3[0] * inv_tot;\n"
        "    }\n"
        "}\n"
    ];
    [src appendString:@
        // -------------------------------------------------------------------
        // SVGD Kernels (Zero-Materialization Flash-SVGD + Generic Fallback)
        // -------------------------------------------------------------------
        "kernel void mcmc_svgd_eval_f32(\n"
        "    constant SvgdP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *x_data [[buffer(3)]],\n"
        "    device const float *y_data [[buffer(4)]],\n"
        "    device const float *gmm_means [[buffer(5)]],\n"
        "    device const float *gmm_iv [[buffer(6)]],\n"
        "    device const float *gmm_lw [[buffer(7)]],\n"
        "    device const float *X [[buffer(8)]],\n"
        "    device float *U_out [[buffer(9)]],\n"
        "    device float *G_out [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint idx = tgid * 4u + sg_id;\n"
        "    if (idx >= P.n_particles) return;\n"
        "    uint D = P.m.dim;\n"
        "    ulong off = ulong(idx) * ulong(D);\n"
        "    float u = sg_eval_potential(P.m, mu, prec, x_data, y_data,\n"
        "                                gmm_means, gmm_iv, gmm_lw, X + off, G_out + off, sg_i);\n"
        "    if (sg_i == 0u) U_out[idx] = u;\n"
        "}\n"
        "\n"
        // Simdgroup-tiled MVN_PREC evaluator for SVGD (D <= 128):
        // 32 particles/TG, 8 simdgroups = 4x2 (256T), 25,344 B TG SRAM.
        "kernel void mcmc_svgd_eval_mvn_f32(\n"
        "    constant SvgdP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *X [[buffer(3)]],\n"
        "    device float *U_out [[buffer(4)]],\n"
        "    device float *G_out [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    constexpr uint LD = 132u;\n"
        "    threadgroup float smR[32u * LD];\n"
        "    threadgroup float smP[16u * LD];\n"
        "    uint M = P.n_particles;\n"
        "    uint D = P.m.dim;\n"
        "    uint i0 = tgid * 32u;\n"
        "    if (i0 >= M) return;\n"
        "    uint cur_m = min(32u, M - i0);\n"
        "    bool has_mu = (P.m.flags & 1u) != 0u;\n"
        "    for (uint idx = lid; idx < 32u * 128u; idx += 256u) {\n"
        "        uint r = idx >> 7u;\n"
        "        uint c = idx & 127u;\n"
        "        float v = 0.0f;\n"
        "        if (r < cur_m && c < D) {\n"
        "            v = X[ulong(i0 + r) * ulong(D) + c] - (has_mu ? mu[c] : 0.0f);\n"
        "        }\n"
        "        smR[r * LD + c] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint sg_r = (sg_id >> 1u) * 8u;\n"
        "    uint sg_h = sg_id & 1u;\n"
        "    uint sg_c = sg_h * 64u;\n"
        "    simdgroup_float8x8 acc[8];\n"
        "    #pragma unroll\n"
        "    for (uint td = 0u; td < 8u; td++) {\n"
        "        acc[td] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    }\n"
        "    for (uint k0 = 0u; k0 < D; k0 += 16u) {\n"
        "        for (uint idx = lid; idx < 16u * 128u; idx += 256u) {\n"
        "            uint kr = idx >> 7u;\n"
        "            uint c = idx & 127u;\n"
        "            uint kg = k0 + kr;\n"
        "            smP[kr * LD + c] = (kg < D && c < D) ? prec[ulong(kg) * ulong(D) + c] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg_c < D) {\n"
        "            uint ks = min(16u, D - k0);\n"
        "            for (uint k8 = 0u; k8 < ks; k8 += 8u) {\n"
        "                simdgroup_float8x8 a;\n"
        "                simdgroup_load(a, smR + sg_r * LD + k0 + k8, LD);\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    simdgroup_float8x8 b;\n"
        "                    simdgroup_load(b, smP + k8 * LD + sg_c + td * 8u, LD);\n"
        "                    simdgroup_multiply_accumulate(acc[td], a, b, acc[td]);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint row = lid >> 3u;\n"
        "    uint col8 = lid & 7u;\n"
        "    float u_p = 0.0f;\n"
        "    for (uint h2 = 0u; h2 < 2u; h2++) {\n"
        "        if (h2 * 64u >= D) break;\n"
        "        if (sg_h == h2) {\n"
        "            #pragma unroll\n"
        "            for (uint td = 0u; td < 8u; td++) {\n"
        "                simdgroup_store(acc[td], smP + sg_r * 64u + td * 8u, 64u);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (row < cur_m) {\n"
        "            ulong gb = ulong(i0 + row) * ulong(D);\n"
        "            for (uint t = 0u; t < 8u; t++) {\n"
        "                uint dk = col8 * 8u + t;\n"
        "                uint dg = h2 * 64u + dk;\n"
        "                if (dg < D) {\n"
        "                    float gv = smP[row * 64u + dk];\n"
        "                    G_out[gb + dg] = gv;\n"
        "                    u_p = fma(smR[row * LD + dg], gv, u_p);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    u_p += simd_shuffle_xor(u_p, 1);\n"
        "    u_p += simd_shuffle_xor(u_p, 2);\n"
        "    u_p += simd_shuffle_xor(u_p, 4);\n"
        "    if (col8 == 0u && row < cur_m) U_out[i0 + row] = 0.5f * u_p;\n"
        "}\n"
        "\n"
        // Multi-TG pairwise distance kernel for SVGD median heuristic (Pn <= 128 -> <= 8128 pairs).
        // 1 thread per pair across all GPU cores -> zero stack arrays, ~3 us!
        "kernel void mcmc_svgd_med_d2_f32(\n"
        "    constant SvgdP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device uint *keys_out [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint M = P.n_particles;\n"
        "    uint D = P.m.dim;\n"
        "    uint Pn = min(M, 128u);\n"
        "    uint n_pairs = (Pn * (Pn - 1u)) >> 1u;\n"
        "    if (gid >= n_pairs) return;\n"
        "    float t_tri = float(2u * Pn - 1u);\n"
        "    uint a = uint(0.5f * (t_tri - precise::sqrt(max(t_tri * t_tri - 8.0f * float(gid), 0.0f))));\n"
        "    while (a > 0u && ((a * (2u * Pn - 1u - a)) >> 1u) > gid) a--;\n"
        "    while (a + 1u < Pn && (((a + 1u) * (2u * Pn - 2u - a)) >> 1u) <= gid) a++;\n"
        "    uint b = a + 1u + (gid - ((a * (2u * Pn - 1u - a)) >> 1u));\n"
        "    uint ia = uint((ulong(a) * ulong(M)) / ulong(Pn));\n"
        "    uint ib = uint((ulong(b) * ulong(M)) / ulong(Pn));\n"
        "    device const float *xa = X + ulong(ia) * ulong(D);\n"
        "    device const float *xb = X + ulong(ib) * ulong(D);\n"
        "    float d2 = 0.0f;\n"
        "    for (uint j = 0u; j < D; j++) {\n"
        "        float df = xa[j] - xb[j];\n"
        "        d2 = fma(df, df, d2);\n"
        "    }\n"
        "    keys_out[gid] = isnan(d2) ? 0xFFFFFFFFu : ((d2 <= 0.0f) ? 0u : as_type<uint>(d2));\n"
        "}\n"
        "\n"
        // Computes deterministic median-heuristic h (or stores fixed_h) and mean_u
        // via ZERO-ATOMIC, ZERO-SPILL 2-bit simd_sum radix select over L2-cached keys.
        "kernel void mcmc_svgd_h_and_mean_f32(\n"
        "    constant SvgdP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *U [[buffer(2)]],\n"
        "    device float *meta [[buffer(3)]],\n"
        "    device float *x_mean [[buffer(4)]],\n"
        "    device const uint *keys [[buffer(5)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_x[256u];\n"
        "    threadgroup uint sm_c0[32u];\n"
        "    threadgroup uint sm_c1[32u];\n"
        "    threadgroup uint sm_st[4u];\n"
        "    uint M = P.n_particles;\n"
        "    uint D = P.m.dim;\n"
        "    float inv_m = 1.0f / float(M);\n"
        "    // 1. Mean potential & nonfinite flag.\n"
        "    float us = 0.0f; uint nf = 0u;\n"
        "    for (uint i = lid; i < M; i += 256u) {\n"
        "        float uv = U[i];\n"
        "        if (!isfinite(uv)) nf = 1u;\n"
        "        us += uv;\n"
        "    }\n"
        "    us = simd_sum(us);\n"
        "    bool nf_any = simd_any(nf != 0u);\n"
        "    if (sg_i == 0u) {\n"
        "        sm_x[sg_id] = us;\n"
        "        sm_x[8u + sg_id] = nf_any ? 1.0f : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float tot_u = 0.0f; float tot_nf = 0.0f;\n"
        "        for (uint s = 0u; s < 8u; s++) { tot_u += sm_x[s]; tot_nf += sm_x[8u + s]; }\n"
        "        meta[1] = tot_u * inv_m;\n"
        "        if (tot_nf != 0.0f) meta[3] = 1.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // 2. Fast parallel x_mean[D] (centering shift cancels identically in ||x_i - x_j||^2).\n"
        "    if (D <= 128u) {\n"
        "        uint b = (D <= 64u) ? 64u : 128u;\n"
        "        uint chunks = 256u / b;\n"
        "        uint j = lid & (b - 1u);\n"
        "        uint ch = lid / b;\n"
        "        float acc = 0.0f;\n"
        "        if (j < D) {\n"
        "            for (uint i = ch; i < M; i += chunks) acc += X[ulong(i) * ulong(D) + j];\n"
        "            sm_x[ch * b + j] = acc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < D) {\n"
        "            float tot = 0.0f;\n"
        "            for (uint c = 0u; c < chunks; c++) tot += sm_x[c * b + lid];\n"
        "            x_mean[lid] = tot * inv_m;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        for (uint j = lid; j < D; j += 256u) {\n"
        "            float acc = 0.0f;\n"
        "            for (uint i = 0u; i < M; i++) acc += X[ulong(i) * ulong(D) + j];\n"
        "            x_mean[j] = acc * inv_m;\n"
        "        }\n"
        "    }\n"
        "    if (P.fixed_h > 0.0f) {\n"
        "        if (lid == 0u) meta[0] = P.fixed_h;\n"
        "        return;\n"
        "    }\n"
        "    if (M <= 1u) {\n"
        "        if (lid == 0u) meta[0] = 1.0f;\n"
        "        return;\n"
        "    }\n"
        "    uint Pn = min(M, 128u);\n"
        "    uint n_pairs = (Pn * (Pn - 1u)) >> 1u;\n"
        "    // Zero-atomic, zero-spill 2-bit (4-bin) MSB radix select over all 32 bits.\n"
        "    uint pref0 = 0u, pref1 = 0u, mask = 0u;\n"
        "    uint rem0 = (n_pairs - 1u) >> 1u;\n"
        "    uint rem1 = n_pairs >> 1u;\n"
        "    for (uint pass = 0u; pass < 16u; pass++) {\n"
        "        uint shift = 30u - (pass << 1u);\n"
        "        bool same = (pref0 == pref1);\n"
        "        uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;\n"
        "        uint b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;\n"
        "        for (uint p = lid; p < n_pairs; p += 256u) {\n"
        "            uint k = keys[p];\n"
        "            uint km = k & mask;\n"
        "            uint dig = (k >> shift) & 3u;\n"
        "            if (km == pref0) {\n"
        "                a0 += uint(dig == 0u); a1 += uint(dig == 1u);\n"
        "                a2 += uint(dig == 2u); a3 += uint(dig == 3u);\n"
        "            }\n"
        "            if (!same && km == pref1) {\n"
        "                b0 += uint(dig == 0u); b1 += uint(dig == 1u);\n"
        "                b2 += uint(dig == 2u); b3 += uint(dig == 3u);\n"
        "            }\n"
        "        }\n"
        "        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);\n"
        "        b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);\n"
        "        if (sg_i == 0u) {\n"
        "            sm_c0[sg_id * 4u + 0u] = a0; sm_c0[sg_id * 4u + 1u] = a1;\n"
        "            sm_c0[sg_id * 4u + 2u] = a2; sm_c0[sg_id * 4u + 3u] = a3;\n"
        "            sm_c1[sg_id * 4u + 0u] = b0; sm_c1[sg_id * 4u + 1u] = b1;\n"
        "            sm_c1[sg_id * 4u + 2u] = b2; sm_c1[sg_id * 4u + 3u] = b3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            uint h0[4] = {0u, 0u, 0u, 0u};\n"
        "            uint h1[4] = {0u, 0u, 0u, 0u};\n"
        "            for (uint s = 0u; s < 8u; s++) {\n"
        "                h0[0] += sm_c0[s * 4u + 0u]; h0[1] += sm_c0[s * 4u + 1u];\n"
        "                h0[2] += sm_c0[s * 4u + 2u]; h0[3] += sm_c0[s * 4u + 3u];\n"
        "                if (!same) {\n"
        "                    h1[0] += sm_c1[s * 4u + 0u]; h1[1] += sm_c1[s * 4u + 1u];\n"
        "                    h1[2] += sm_c1[s * 4u + 2u]; h1[3] += sm_c1[s * 4u + 3u];\n"
        "                }\n"
        "            }\n"
        "            uint c0 = 0u, d0 = 0u;\n"
        "            for (uint d = 0u; d < 4u; d++) {\n"
        "                if (c0 + h0[d] > rem0) { d0 = d; rem0 -= c0; break; }\n"
        "                c0 += h0[d];\n"
        "            }\n"
        "            uint np0 = pref0 | (d0 << shift);\n"
        "            uint c1 = 0u, d1 = 0u;\n"
        "            for (uint d = 0u; d < 4u; d++) {\n"
        "                uint hd = same ? h0[d] : h1[d];\n"
        "                if (c1 + hd > rem1) { d1 = d; rem1 -= c1; break; }\n"
        "                c1 += hd;\n"
        "            }\n"
        "            uint np1 = pref1 | (d1 << shift);\n"
        "            sm_st[0] = np0; sm_st[1] = rem0;\n"
        "            sm_st[2] = np1; sm_st[3] = rem1;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        pref0 = sm_st[0]; rem0 = sm_st[1];\n"
        "        pref1 = sm_st[2]; rem1 = sm_st[3];\n"
        "        mask |= (3u << shift);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float med = 0.5f * (as_type<float>(pref0) + as_type<float>(pref1));\n"
        "        float denom = mcmc_log(float(M) + 1.0f);\n"
        "        float h = denom > 0.0f ? (med / denom) : med;\n"
        "        if (!isfinite(h) || h < 1e-6f) h = 1e-6f;\n"
        "        meta[0] = h;\n"
        "    }\n"
        "}\n"
        "\n"
        // Prepares x_hat = X - x_mean, norm2[i] = ||x_hat_i||^2, V = -G - (2/h) * X.
        "kernel void mcmc_svgd_prep_xv_f32(\n"
        "    constant SvgdP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *G [[buffer(2)]],\n"
        "    device const float *x_mean [[buffer(3)]],\n"
        "    device const float *meta [[buffer(4)]],\n"
        "    device float *X_hat [[buffer(5)]],\n"
        "    device float *V [[buffer(6)]],\n"
        "    device float *norm2 [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint i = tgid * 4u + sg_id;\n"
        "    if (i >= P.n_particles) return;\n"
        "    uint D = P.m.dim;\n"
        "    float h = meta[0];\n"
        "    float neg_two_h = -2.0f / h;\n"
        "    ulong base = ulong(i) * ulong(D);\n"
        "    float n2_p = 0.0f;\n"
        "    for (uint j = sg_i; j < D; j += 32u) {\n"
        "        float xv = X[base + j];\n"
        "        float xh = xv - x_mean[j];\n"
        "        X_hat[base + j] = xh;\n"
        "        V[base + j] = fma(neg_two_h, xv, -G[base + j]);\n"
        "        n2_p = fma(xh, xh, n2_p);\n"
        "    }\n"
        "    float n2 = simd_sum(n2_p);\n"
        "    if (sg_i == 0u) norm2[i] = n2;\n"
        "}\n"
        "\n"
        // Zero-materialization Flash-SVGD v4 (D <= 64):
        // BM=32, BN=16, NSG=2 (64T), TM=2 (WM=16/SG), TD=8 compile-time unrolled.
        // Direct L1 simdgroup_load from X_hat/V on interior tiles -> ZERO sm_kv,
        // ZERO threadgroup_barrier inside the entire kernel, 4,224 B TG SRAM!
        "kernel void mcmc_svgd_flash64_f32(\n"
        "    constant SvgdP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *X_hat [[buffer(2)]],\n"
        "    device const float *V [[buffer(3)]],\n"
        "    device const float *norm2 [[buffer(4)]],\n"
        "    device const float *meta [[buffer(5)]],\n"
        "    device float *X_next [[buffer(6)]],\n"
        "    device float *acc_buf [[buffer(7)]],\n"
        "    device atomic<float> *phi2_sum [[buffer(8)]],\n"
        "    device atomic<uint> *nf_out [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    constexpr uint LDS_T = 10u;\n"
        "    constexpr uint LDP = 16u;\n"
        "    constexpr uint SG_FLOATS = 512u;\n"
        "    threadgroup float smem_s[2u * SG_FLOATS];\n"
        "    threadgroup float smem_sc[2u * 16u];\n"
        "    uint M = P.n_particles;\n"
        "    uint D = P.m.dim;\n"
        "    uint i0 = P.i_start + tgid * 32u;\n"
        "    if (i0 >= P.i_end) return;\n"
        "    uint sg_i = lid & 31u;\n"
        "    uint q_in_8 = sg_i & 7u;\n"
        "    uint grp = sg_i >> 3u;\n"
        "    uint sg_i0 = i0 + sg_id * 16u;\n"
        "    if (sg_i0 >= P.i_end) return;\n"
        "    threadgroup float *my_s = smem_s + sg_id * SG_FLOATS;\n"
        "    threadgroup float *my_tile = my_s + 384u;\n"
        "    threadgroup float *my_sc = smem_sc + sg_id * 16u;\n"
        "    float h = meta[0];\n"
        "    float neg_inv_h_l2e = -1.4426950408889634f / h;\n"
        "    float two_h = 2.0f / h;\n"
        "    float inv_m = 1.0f / float(M);\n"
        "    simdgroup_float8x8 q_reg_T[2][8];\n"
        "    if (D == 64u && sg_i0 + 16u <= P.i_end) {\n"
        "        #pragma unroll\n"
        "        for (uint tm = 0u; tm < 2u; tm++) {\n"
        "            device const float *qr = X_hat + ulong(sg_i0 + tm * 8u) * 64ul;\n"
        "            #pragma unroll\n"
        "            for (uint td = 0u; td < 8u; td++) {\n"
        "                simdgroup_load(q_reg_T[tm][td], qr + td * 8u, 64u, ulong2(0, 0), true);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        #pragma unroll\n"
        "        for (uint tm = 0u; tm < 2u; tm++) {\n"
        "            uint r0 = sg_i0 + tm * 8u;\n"
        "            #pragma unroll\n"
        "            for (uint td = 0u; td < 8u; td++) {\n"
        "                for (uint e = sg_i; e < 64u; e += 32u) {\n"
        "                    uint r = e >> 3u;\n"
        "                    uint c = e & 7u;\n"
        "                    uint col = td * 8u + c;\n"
        "                    my_tile[e] = (r0 + r < P.i_end && col < D)\n"
        "                                     ? X_hat[ulong(r0 + r) * ulong(D) + col]\n"
        "                                     : 0.0f;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                simdgroup_load(q_reg_T[tm][td], my_tile, 8u, ulong2(0, 0), true);\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_float8x8 o_acc[2][8];\n"
        "    #pragma unroll\n"
        "    for (uint tm = 0u; tm < 2u; tm++) {\n"
        "        #pragma unroll\n"
        "        for (uint td = 0u; td < 8u; td++) {\n"
        "            o_acc[tm][td] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        }\n"
        "    }\n"
        "    uint gi0 = sg_i0 + q_in_8;\n"
        "    uint gi1 = sg_i0 + 8u + q_in_8;\n"
        "    float ni0 = (gi0 < P.i_end) ? norm2[gi0] : 0.0f;\n"
        "    float ni1 = (gi1 < P.i_end) ? norm2[gi1] : 0.0f;\n"
        "    float ksum0 = 0.0f;\n"
        "    float ksum1 = 0.0f;\n"
        "    bool sg_full_i = (sg_i0 + 16u <= P.i_end);\n"
        "    uint jr0 = grp * 4u;\n"
        "    for (uint j0 = 0u; j0 < M; j0 += 16u) {\n"
        "        bool full_j = (j0 + 16u <= M);\n"
        "        bool fast_tile = full_j && (D == 64u);\n"
        "        if (fast_tile) {\n"
        "            device const float *kb = X_hat + ulong(j0) * 64ul;\n"
        "            simdgroup_float8x8 k_cur, k_nxt;\n"
        "            simdgroup_load(k_cur, kb, 64u);\n"
        "            #pragma unroll\n"
        "            for (uint tc = 0u; tc < 2u; tc++) {\n"
        "                simdgroup_float8x8 s_T0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                simdgroup_float8x8 s_T1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    uint nxt_td = td + 1u;\n"
        "                    uint nxt_tc = tc;\n"
        "                    if (nxt_td == 8u) { nxt_td = 0u; nxt_tc = tc + 1u; }\n"
        "                    if (nxt_tc < 2u) {\n"
        "                        simdgroup_load(k_nxt, kb + (nxt_tc * 8u) * 64u + nxt_td * 8u, 64u);\n"
        "                    }\n"
        "                    simdgroup_multiply_accumulate(s_T0, k_cur, q_reg_T[0][td], s_T0);\n"
        "                    simdgroup_multiply_accumulate(s_T1, k_cur, q_reg_T[1][td], s_T1);\n"
        "                    k_cur = k_nxt;\n"
        "                }\n"
        "                simdgroup_store(s_T0, my_s + (tc * 8u) * LDS_T, LDS_T);\n"
        "                simdgroup_store(s_T1, my_s + 16u * LDS_T + (tc * 8u) * LDS_T, LDS_T);\n"
        "            }\n"
        "        } else {\n"
        "            #pragma unroll\n"
        "            for (uint tc = 0u; tc < 2u; tc++) {\n"
        "                simdgroup_float8x8 s_T0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                simdgroup_float8x8 s_T1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                uint r0 = j0 + tc * 8u;\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    for (uint e = sg_i; e < 64u; e += 32u) {\n"
        "                        uint r = e >> 3u;\n"
        "                        uint c = e & 7u;\n"
        "                        uint col = td * 8u + c;\n"
        "                        my_tile[e] = (r0 + r < M && col < D)\n"
        "                                         ? X_hat[ulong(r0 + r) * ulong(D) + col]\n"
        "                                         : 0.0f;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    simdgroup_float8x8 kf;\n"
        "                    simdgroup_load(kf, my_tile, 8u);\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    simdgroup_multiply_accumulate(s_T0, kf, q_reg_T[0][td], s_T0);\n"
        "                    simdgroup_multiply_accumulate(s_T1, kf, q_reg_T[1][td], s_T1);\n"
        "                }\n"
        "                simdgroup_store(s_T0, my_s + (tc * 8u) * LDS_T, LDS_T);\n"
        "                simdgroup_store(s_T1, my_s + 16u * LDS_T + (tc * 8u) * LDS_T, LDS_T);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup const float *st0 = my_s + jr0 * LDS_T + q_in_8;\n"
        "        threadgroup const float *st1 = my_s + 16u * LDS_T + jr0 * LDS_T + q_in_8;\n"
        "        float d00 = st0[0u * LDS_T], d01 = st0[1u * LDS_T], d02 = st0[2u * LDS_T], d03 = st0[3u * LDS_T];\n"
        "        float d10 = st1[0u * LDS_T], d11 = st1[1u * LDS_T], d12 = st1[2u * LDS_T], d13 = st1[3u * LDS_T];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint gj0 = j0 + jr0;\n"
        "        float4 p0v, p1v;\n"
        "        bool off_diag_fast = full_j && sg_full_i && (j0 + 16u <= sg_i0 || j0 >= sg_i0 + 16u);\n"
        "        if (off_diag_fast) {\n"
        "            float4 njv = float4(norm2[gj0 + 0u], norm2[gj0 + 1u], norm2[gj0 + 2u], norm2[gj0 + 3u]);\n"
        "            float4 a0 = max(float4(ni0) + njv - 2.0f * float4(d00, d01, d02, d03), float4(0.0f)) * neg_inv_h_l2e;\n"
        "            p0v = select(exp2(a0), float4(0.0f), a0 <= float4(-126.0f));\n"
        "            float4 a1 = max(float4(ni1) + njv - 2.0f * float4(d10, d11, d12, d13), float4(0.0f)) * neg_inv_h_l2e;\n"
        "            p1v = select(exp2(a1), float4(0.0f), a1 <= float4(-126.0f));\n"
        "        } else {\n"
        "            float d0a[4] = {d00, d01, d02, d03};\n"
        "            float d1a[4] = {d10, d11, d12, d13};\n"
        "            float r0[4], r1[4];\n"
        "            #pragma unroll\n"
        "            for (uint e = 0u; e < 4u; e++) {\n"
        "                uint gj = gj0 + e;\n"
        "                float nj = (gj < M) ? norm2[gj] : 0.0f;\n"
        "                if (gi0 < P.i_end && gj < M) {\n"
        "                    if (gi0 == gj) r0[e] = 1.0f;\n"
        "                    else {\n"
        "                        float a = max(ni0 + nj - 2.0f * d0a[e], 0.0f) * neg_inv_h_l2e;\n"
        "                        r0[e] = (a <= -126.0f) ? 0.0f : exp2(a);\n"
        "                    }\n"
        "                } else r0[e] = 0.0f;\n"
        "                if (gi1 < P.i_end && gj < M) {\n"
        "                    if (gi1 == gj) r1[e] = 1.0f;\n"
        "                    else {\n"
        "                        float a = max(ni1 + nj - 2.0f * d1a[e], 0.0f) * neg_inv_h_l2e;\n"
        "                        r1[e] = (a <= -126.0f) ? 0.0f : exp2(a);\n"
        "                    }\n"
        "                } else r1[e] = 0.0f;\n"
        "            }\n"
        "            p0v = float4(r0[0], r0[1], r0[2], r0[3]);\n"
        "            p1v = float4(r1[0], r1[1], r1[2], r1[3]);\n"
        "        }\n"
        "        ksum0 += (p0v.x + p0v.y) + (p0v.z + p0v.w);\n"
        "        ksum1 += (p1v.x + p1v.y) + (p1v.z + p1v.w);\n"
        "        *(threadgroup float4 *)(my_s + q_in_8 * LDP + jr0) = p0v;\n"
        "        *(threadgroup float4 *)(my_s + (8u + q_in_8) * LDP + jr0) = p1v;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (fast_tile) {\n"
        "            device const float *vb = V + ulong(j0) * 64ul;\n"
        "            simdgroup_float8x8 v_cur, v_nxt;\n"
        "            simdgroup_load(v_cur, vb, 64u);\n"
        "            #pragma unroll\n"
        "            for (uint tc = 0u; tc < 2u; tc++) {\n"
        "                simdgroup_float8x8 pf0, pf1;\n"
        "                simdgroup_load(pf0, my_s + tc * 8u, LDP);\n"
        "                simdgroup_load(pf1, my_s + 8u * LDP + tc * 8u, LDP);\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    uint nxt_td = td + 1u;\n"
        "                    uint nxt_tc = tc;\n"
        "                    if (nxt_td == 8u) { nxt_td = 0u; nxt_tc = tc + 1u; }\n"
        "                    if (nxt_tc < 2u) {\n"
        "                        simdgroup_load(v_nxt, vb + (nxt_tc * 8u) * 64u + nxt_td * 8u, 64u);\n"
        "                    }\n"
        "                    simdgroup_multiply_accumulate(o_acc[0][td], pf0, v_cur, o_acc[0][td]);\n"
        "                    simdgroup_multiply_accumulate(o_acc[1][td], pf1, v_cur, o_acc[1][td]);\n"
        "                    v_cur = v_nxt;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            #pragma unroll\n"
        "            for (uint tc = 0u; tc < 2u; tc++) {\n"
        "                simdgroup_float8x8 pf0, pf1;\n"
        "                simdgroup_load(pf0, my_s + tc * 8u, LDP);\n"
        "                simdgroup_load(pf1, my_s + 8u * LDP + tc * 8u, LDP);\n"
        "                uint r0 = j0 + tc * 8u;\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    for (uint e = sg_i; e < 64u; e += 32u) {\n"
        "                        uint r = e >> 3u;\n"
        "                        uint c = e & 7u;\n"
        "                        uint col = td * 8u + c;\n"
        "                        my_tile[e] = (r0 + r < M && col < D)\n"
        "                                         ? V[ulong(r0 + r) * ulong(D) + col]\n"
        "                                         : 0.0f;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    simdgroup_float8x8 vf;\n"
        "                    simdgroup_load(vf, my_tile, 8u);\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    simdgroup_multiply_accumulate(o_acc[0][td], pf0, vf, o_acc[0][td]);\n"
        "                    simdgroup_multiply_accumulate(o_acc[1][td], pf1, vf, o_acc[1][td]);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    ksum0 += simd_shuffle_xor(ksum0, 8);\n"
        "    ksum0 += simd_shuffle_xor(ksum0, 16);\n"
        "    ksum1 += simd_shuffle_xor(ksum1, 8);\n"
        "    ksum1 += simd_shuffle_xor(ksum1, 16);\n"
        "    if (grp == 0u) {\n"
        "        my_sc[q_in_8] = two_h * ksum0;\n"
        "        my_sc[8u + q_in_8] = two_h * ksum1;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float p2_loc = 0.0f;\n"
        "    uint nf_loc = 0u;\n"
        "    bool last_it = (P.sflags & 2u) != 0u;\n"
        "    #pragma unroll\n"
        "    for (uint tm = 0u; tm < 2u; tm++) {\n"
        "        #pragma unroll\n"
        "        for (uint td = 0u; td < 8u; td++) {\n"
        "            simdgroup_store(o_acc[tm][td], my_s + td * 8u, 64u);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint r0 = sg_i0 + tm * 8u;\n"
        "        for (uint e = sg_i; e < 8u * 64u; e += 32u) {\n"
        "            uint r = e >> 6u;\n"
        "            uint dg = e & 63u;\n"
        "            uint gi = r0 + r;\n"
        "            if (gi < P.i_end && dg < D) {\n"
        "                ulong idx = ulong(gi) * ulong(D) + dg;\n"
        "                float xv = X[idx];\n"
        "                float ph = fma(my_sc[tm * 8u + r], xv, my_s[r * 64u + dg]) * inv_m;\n"
        "                if (!isfinite(ph)) nf_loc = 1u;\n"
        "                if (last_it) p2_loc = fma(ph, ph, p2_loc);\n"
        "                float step_v = ph;\n"
        "                if (P.opt == 1u) {\n"
        "                    float a = acc_buf[idx] + ph * ph;\n"
        "                    acc_buf[idx] = a;\n"
        "                    step_v = ph / (precise::sqrt(a) + P.rms_eps);\n"
        "                } else if (P.opt == 2u) {\n"
        "                    float a = (P.iter_idx == 0u) ? (ph * ph)\n"
        "                                                 : fma(P.rms_alpha, acc_buf[idx],\n"
        "                                                       (1.0f - P.rms_alpha) * ph * ph);\n"
        "                    acc_buf[idx] = a;\n"
        "                    step_v = ph / (precise::sqrt(a) + P.rms_eps);\n"
        "                }\n"
        "                X_next[idx] = fma(P.step_size, step_v, xv);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (last_it) {\n"
        "        float sg_p2 = simd_sum(p2_loc);\n"
        "        if (sg_i == 0u && sg_p2 != 0.0f) {\n"
        "            atomic_fetch_add_explicit(phi2_sum, sg_p2, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    bool sg_nf = simd_any(nf_loc != 0u);\n"
        "    if (sg_i == 0u && sg_nf) atomic_fetch_or_explicit(nf_out, 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        // Zero-materialization Flash-SVGD v6 (64 < D <= 128):
        // BM=64, BN=32 (TC=4, half the barriers!), NSG=8 = 4x2 (256T), TM=2, SG_D=2.
        // Direct L1 simdgroup_load from X_hat/V -> ZERO sm_kv, 28,672 B < 32 KiB SRAM!
        "kernel void mcmc_svgd_flash128_f32(\n"
        "    constant SvgdP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *X_hat [[buffer(2)]],\n"
        "    device const float *V [[buffer(3)]],\n"
        "    device const float *norm2 [[buffer(4)]],\n"
        "    device const float *meta [[buffer(5)]],\n"
        "    device float *X_next [[buffer(6)]],\n"
        "    device float *acc_buf [[buffer(7)]],\n"
        "    device atomic<float> *phi2_sum [[buffer(8)]],\n"
        "    device atomic<uint> *nf_out [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    constexpr uint LDS_T = 10u;\n"
        "    constexpr uint LDP = 32u;\n"
        "    constexpr uint SG_FLOATS = 640u;\n"
        "    threadgroup float smem_s[8u * SG_FLOATS];\n"
        "    threadgroup float smem_p[4u * 512u];\n"
        "    uint M = P.n_particles;\n"
        "    uint D = P.m.dim;\n"
        "    uint i0 = P.i_start + tgid * 64u;\n"
        "    if (i0 >= P.i_end) return;\n"
        "    uint sg_i = lid & 31u;\n"
        "    uint q_in_8 = sg_i & 7u;\n"
        "    uint grp = sg_i >> 3u;\n"
        "    uint sg_m = sg_id >> 1u;\n"
        "    uint sg_d = sg_id & 1u;\n"
        "    uint d_off = sg_d * 64u;\n"
        "    uint sg_i0 = i0 + sg_m * 16u;\n"
        "    threadgroup float *my_s = smem_s + sg_id * SG_FLOATS;\n"
        "    threadgroup float *rg_s0 = smem_s + (sg_m * 2u) * SG_FLOATS;\n"
        "    threadgroup float *rg_s1 = rg_s0 + SG_FLOATS;\n"
        "    threadgroup float *my_p = smem_p + sg_m * 512u;\n"
        "    float h = meta[0];\n"
        "    float neg_inv_h_l2e = -1.4426950408889634f / h;\n"
        "    float two_h = 2.0f / h;\n"
        "    float inv_m = 1.0f / float(M);\n"
        "    simdgroup_float8x8 q_reg_T[2][8];\n"
        "    if (D == 128u && sg_i0 + 16u <= P.i_end) {\n"
        "        #pragma unroll\n"
        "        for (uint tm = 0u; tm < 2u; tm++) {\n"
        "            device const float *qr = X_hat + ulong(sg_i0 + tm * 8u) * 128ul + d_off;\n"
        "            #pragma unroll\n"
        "            for (uint td = 0u; td < 8u; td++) {\n"
        "                simdgroup_load(q_reg_T[tm][td], qr + td * 8u, 128u, ulong2(0, 0), true);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        #pragma unroll\n"
        "        for (uint tm = 0u; tm < 2u; tm++) {\n"
        "            uint r0 = sg_i0 + tm * 8u;\n"
        "            #pragma unroll\n"
        "            for (uint td = 0u; td < 8u; td++) {\n"
        "                for (uint e = sg_i; e < 64u; e += 32u) {\n"
        "                    uint r = e >> 3u;\n"
        "                    uint c = e & 7u;\n"
        "                    uint col = d_off + td * 8u + c;\n"
        "                    my_s[e] = (r0 + r < P.i_end && col < D)\n"
        "                                  ? X_hat[ulong(r0 + r) * ulong(D) + col]\n"
        "                                  : 0.0f;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                simdgroup_load(q_reg_T[tm][td], my_s, 8u, ulong2(0, 0), true);\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_float8x8 o_acc[2][8];\n"
        "    #pragma unroll\n"
        "    for (uint tm = 0u; tm < 2u; tm++) {\n"
        "        #pragma unroll\n"
        "        for (uint td = 0u; td < 8u; td++) {\n"
        "            o_acc[tm][td] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        }\n"
        "    }\n"
        "    uint my_gi = sg_i0 + sg_d * 8u + q_in_8;\n"
        "    float my_ni = (my_gi < P.i_end) ? norm2[my_gi] : 0.0f;\n"
        "    float ksum = 0.0f;\n"
        "    bool sg_full_i = (sg_i0 + 16u <= P.i_end);\n"
        "    uint jr0 = grp * 8u;\n"
        "    for (uint j0 = 0u; j0 < M; j0 += 32u) {\n"
        "        bool full_j = (j0 + 32u <= M);\n"
        "        bool fast_tile = full_j && (D == 128u);\n"
        "        if (fast_tile) {\n"
        "            device const float *kb = X_hat + ulong(j0) * 128ul + d_off;\n"
        "            simdgroup_float8x8 k_cur, k_nxt;\n"
        "            simdgroup_load(k_cur, kb, 128u);\n"
        "            #pragma unroll\n"
        "            for (uint tc = 0u; tc < 4u; tc++) {\n"
        "                simdgroup_float8x8 s_T0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                simdgroup_float8x8 s_T1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    uint nxt_td = td + 1u;\n"
        "                    uint nxt_tc = tc;\n"
        "                    if (nxt_td == 8u) { nxt_td = 0u; nxt_tc = tc + 1u; }\n"
        "                    if (nxt_tc < 4u) {\n"
        "                        simdgroup_load(k_nxt, kb + (nxt_tc * 8u) * 128u + nxt_td * 8u, 128u);\n"
        "                    }\n"
        "                    simdgroup_multiply_accumulate(s_T0, k_cur, q_reg_T[0][td], s_T0);\n"
        "                    simdgroup_multiply_accumulate(s_T1, k_cur, q_reg_T[1][td], s_T1);\n"
        "                    k_cur = k_nxt;\n"
        "                }\n"
        "                simdgroup_store(s_T0, my_s + (tc * 8u) * LDS_T, LDS_T);\n"
        "                simdgroup_store(s_T1, my_s + 32u * LDS_T + (tc * 8u) * LDS_T, LDS_T);\n"
        "            }\n"
        "        } else {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            threadgroup float *kt = my_p + sg_d * 64u;\n"
        "            #pragma unroll\n"
        "            for (uint tc = 0u; tc < 4u; tc++) {\n"
        "                simdgroup_float8x8 s_T0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                simdgroup_float8x8 s_T1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                uint r0 = j0 + tc * 8u;\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    for (uint e = sg_i; e < 64u; e += 32u) {\n"
        "                        uint r = e >> 3u;\n"
        "                        uint c = e & 7u;\n"
        "                        uint col = d_off + td * 8u + c;\n"
        "                        kt[e] = (r0 + r < M && col < D)\n"
        "                                    ? X_hat[ulong(r0 + r) * ulong(D) + col]\n"
        "                                    : 0.0f;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    simdgroup_float8x8 kf;\n"
        "                    simdgroup_load(kf, kt, 8u);\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    simdgroup_multiply_accumulate(s_T0, kf, q_reg_T[0][td], s_T0);\n"
        "                    simdgroup_multiply_accumulate(s_T1, kf, q_reg_T[1][td], s_T1);\n"
        "                }\n"
        "                simdgroup_store(s_T0, my_s + (tc * 8u) * LDS_T, LDS_T);\n"
        "                simdgroup_store(s_T1, my_s + 32u * LDS_T + (tc * 8u) * LDS_T, LDS_T);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool off_diag_fast = full_j && sg_full_i && (j0 + 32u <= sg_i0 || j0 >= sg_i0 + 16u);\n"
        "        #pragma unroll\n"
        "        for (uint h4 = 0u; h4 < 2u; h4++) {\n"
        "            uint jrb = jr0 + h4 * 4u;\n"
        "            uint tm_off = sg_d * (32u * LDS_T) + jrb * LDS_T + q_in_8;\n"
        "            float d0 = rg_s0[tm_off + 0u * LDS_T] + rg_s1[tm_off + 0u * LDS_T];\n"
        "            float d1 = rg_s0[tm_off + 1u * LDS_T] + rg_s1[tm_off + 1u * LDS_T];\n"
        "            float d2 = rg_s0[tm_off + 2u * LDS_T] + rg_s1[tm_off + 2u * LDS_T];\n"
        "            float d3 = rg_s0[tm_off + 3u * LDS_T] + rg_s1[tm_off + 3u * LDS_T];\n"
        "            uint gj0 = j0 + jrb;\n"
        "            float4 pv;\n"
        "            if (off_diag_fast) {\n"
        "                float4 njv = float4(norm2[gj0 + 0u], norm2[gj0 + 1u], norm2[gj0 + 2u], norm2[gj0 + 3u]);\n"
        "                float4 a = max(float4(my_ni) + njv - 2.0f * float4(d0, d1, d2, d3), float4(0.0f)) * neg_inv_h_l2e;\n"
        "                pv = select(exp2(a), float4(0.0f), a <= float4(-126.0f));\n"
        "            } else {\n"
        "                float da[4] = {d0, d1, d2, d3};\n"
        "                float r0[4];\n"
        "                #pragma unroll\n"
        "                for (uint e = 0u; e < 4u; e++) {\n"
        "                    uint gj = gj0 + e;\n"
        "                    float nj = (gj < M) ? norm2[gj] : 0.0f;\n"
        "                    if (my_gi < P.i_end && gj < M) {\n"
        "                        if (my_gi == gj) r0[e] = 1.0f;\n"
        "                        else {\n"
        "                            float a = max(my_ni + nj - 2.0f * da[e], 0.0f) * neg_inv_h_l2e;\n"
        "                            r0[e] = (a <= -126.0f) ? 0.0f : exp2(a);\n"
        "                        }\n"
        "                    } else r0[e] = 0.0f;\n"
        "                }\n"
        "                pv = float4(r0[0], r0[1], r0[2], r0[3]);\n"
        "            }\n"
        "            ksum += (pv.x + pv.y) + (pv.z + pv.w);\n"
        "            *(threadgroup float4 *)(my_p + (sg_d * 8u + q_in_8) * LDP + jrb) = pv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (fast_tile) {\n"
        "            device const float *vb = V + ulong(j0) * 128ul + d_off;\n"
        "            simdgroup_float8x8 v_cur, v_nxt;\n"
        "            simdgroup_load(v_cur, vb, 128u);\n"
        "            #pragma unroll\n"
        "            for (uint tc = 0u; tc < 4u; tc++) {\n"
        "                simdgroup_float8x8 pf0, pf1;\n"
        "                simdgroup_load(pf0, my_p + tc * 8u, LDP);\n"
        "                simdgroup_load(pf1, my_p + 8u * LDP + tc * 8u, LDP);\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    uint nxt_td = td + 1u;\n"
        "                    uint nxt_tc = tc;\n"
        "                    if (nxt_td == 8u) { nxt_td = 0u; nxt_tc = tc + 1u; }\n"
        "                    if (nxt_tc < 4u) {\n"
        "                        simdgroup_load(v_nxt, vb + (nxt_tc * 8u) * 128u + nxt_td * 8u, 128u);\n"
        "                    }\n"
        "                    simdgroup_multiply_accumulate(o_acc[0][td], pf0, v_cur, o_acc[0][td]);\n"
        "                    simdgroup_multiply_accumulate(o_acc[1][td], pf1, v_cur, o_acc[1][td]);\n"
        "                    v_cur = v_nxt;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            #pragma unroll\n"
        "            for (uint tc = 0u; tc < 4u; tc++) {\n"
        "                simdgroup_float8x8 pf0, pf1;\n"
        "                simdgroup_load(pf0, my_p + tc * 8u, LDP);\n"
        "                simdgroup_load(pf1, my_p + 8u * LDP + tc * 8u, LDP);\n"
        "                uint r0 = j0 + tc * 8u;\n"
        "                #pragma unroll\n"
        "                for (uint td = 0u; td < 8u; td++) {\n"
        "                    for (uint e = sg_i; e < 64u; e += 32u) {\n"
        "                        uint r = e >> 3u;\n"
        "                        uint c = e & 7u;\n"
        "                        uint col = d_off + td * 8u + c;\n"
        "                        my_s[e] = (r0 + r < M && col < D)\n"
        "                                      ? V[ulong(r0 + r) * ulong(D) + col]\n"
        "                                      : 0.0f;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    simdgroup_float8x8 vf;\n"
        "                    simdgroup_load(vf, my_s, 8u);\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    simdgroup_multiply_accumulate(o_acc[0][td], pf0, vf, o_acc[0][td]);\n"
        "                    simdgroup_multiply_accumulate(o_acc[1][td], pf1, vf, o_acc[1][td]);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    ksum += simd_shuffle_xor(ksum, 8);\n"
        "    ksum += simd_shuffle_xor(ksum, 16);\n"
        "    if (grp == 0u) my_p[sg_d * 8u + q_in_8] = two_h * ksum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float p2_loc = 0.0f;\n"
        "    uint nf_loc = 0u;\n"
        "    bool last_it = (P.sflags & 2u) != 0u;\n"
        "    threadgroup float *my_out = smem_s + sg_id * 512u;\n"
        "    #pragma unroll\n"
        "    for (uint tm = 0u; tm < 2u; tm++) {\n"
        "        #pragma unroll\n"
        "        for (uint td = 0u; td < 8u; td++) {\n"
        "            simdgroup_store(o_acc[tm][td], my_out + td * 8u, 64u);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint r0 = sg_i0 + tm * 8u;\n"
        "        for (uint e = sg_i; e < 8u * 64u; e += 32u) {\n"
        "            uint r = e >> 6u;\n"
        "            uint dk = e & 63u;\n"
        "            uint dg = d_off + dk;\n"
        "            uint gri = r0 + r;\n"
        "            if (gri < P.i_end && dg < D) {\n"
        "                ulong idx = ulong(gri) * ulong(D) + dg;\n"
        "                float xv = X[idx];\n"
        "                float ph = fma(my_p[tm * 8u + r], xv, my_out[r * 64u + dk]) * inv_m;\n"
        "                if (!isfinite(ph)) nf_loc = 1u;\n"
        "                if (last_it) p2_loc = fma(ph, ph, p2_loc);\n"
        "                float step_v = ph;\n"
        "                if (P.opt == 1u) {\n"
        "                    float a = acc_buf[idx] + ph * ph;\n"
        "                    acc_buf[idx] = a;\n"
        "                    step_v = ph / (precise::sqrt(a) + P.rms_eps);\n"
        "                } else if (P.opt == 2u) {\n"
        "                    float a = (P.iter_idx == 0u) ? (ph * ph)\n"
        "                                                 : fma(P.rms_alpha, acc_buf[idx],\n"
        "                                                       (1.0f - P.rms_alpha) * ph * ph);\n"
        "                    acc_buf[idx] = a;\n"
        "                    step_v = ph / (precise::sqrt(a) + P.rms_eps);\n"
        "                }\n"
        "                X_next[idx] = fma(P.step_size, step_v, xv);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (last_it) {\n"
        "        float sg_p2 = simd_sum(p2_loc);\n"
        "        if (sg_i == 0u && sg_p2 != 0.0f) {\n"
        "            atomic_fetch_add_explicit(phi2_sum, sg_p2, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    bool sg_nf = simd_any(nf_loc != 0u);\n"
        "    if (sg_i == 0u && sg_nf) atomic_fetch_or_explicit(nf_out, 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        // General zero-materialization SVGD for any M >= 1 and any D >= 1 (including D > 128).
        "kernel void mcmc_svgd_generic_f32(\n"
        "    constant SvgdP &P [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *V [[buffer(2)]],\n"
        "    device const float *meta [[buffer(3)]],\n"
        "    device float *X_next [[buffer(4)]],\n"
        "    device float *acc_buf [[buffer(5)]],\n"
        "    device atomic<float> *phi2_sum [[buffer(6)]],\n"
        "    device atomic<uint> *nf_out [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    uint i = P.i_start + tgid * 4u + sg_id;\n"
        "    if (i >= P.i_end) return;\n"
        "    uint M = P.n_particles;\n"
        "    uint D = P.m.dim;\n"
        "    float h = meta[0];\n"
        "    float inv_h = 1.0f / h;\n"
        "    float two_h = 2.0f / h;\n"
        "    float inv_m = 1.0f / float(M);\n"
        "    bool last_it = (P.sflags & 2u) != 0u;\n"
        "    ulong bi = ulong(i) * ulong(D);\n"
        "    float p2_loc = 0.0f;\n"
        "    uint nf_loc = 0u;\n"
        "    for (uint d_blk = 0u; d_blk < D; d_blk += 32u) {\n"
        "        uint j = d_blk + sg_i;\n"
        "        float acc_v = 0.0f;\n"
        "        float ksum = 0.0f;\n"
        "        for (uint p = 0u; p < M; p++) {\n"
        "            ulong bp = ulong(p) * ulong(D);\n"
        "            float d2_p = 0.0f;\n"
        "            if (p != i) {\n"
        "                for (uint dd = sg_i; dd < D; dd += 32u) {\n"
        "                    float df = X[bi + dd] - X[bp + dd];\n"
        "                    d2_p = fma(df, df, d2_p);\n"
        "                }\n"
        "            }\n"
        "            float d2 = simd_sum(d2_p);\n"
        "            float kij = (p == i) ? 1.0f : mcmc_exp(-d2 * inv_h);\n"
        "            ksum += kij;\n"
        "            if (j < D) acc_v = fma(kij, V[bp + j], acc_v);\n"
        "        }\n"
        "        if (j < D) {\n"
        "            ulong idx = bi + j;\n"
        "            float xv = X[idx];\n"
        "            float ph = fma(two_h * ksum, xv, acc_v) * inv_m;\n"
        "            if (!isfinite(ph)) nf_loc = 1u;\n"
        "            if (last_it) p2_loc = fma(ph, ph, p2_loc);\n"
        "            float step_v = ph;\n"
        "            if (P.opt == 1u) {\n"
        "                float a = acc_buf[idx] + ph * ph;\n"
        "                acc_buf[idx] = a;\n"
        "                step_v = ph / (precise::sqrt(a) + P.rms_eps);\n"
        "            } else if (P.opt == 2u) {\n"
        "                float a = (P.iter_idx == 0u) ? (ph * ph)\n"
        "                                             : fma(P.rms_alpha, acc_buf[idx],\n"
        "                                                   (1.0f - P.rms_alpha) * ph * ph);\n"
        "                acc_buf[idx] = a;\n"
        "                step_v = ph / (precise::sqrt(a) + P.rms_eps);\n"
        "            }\n"
        "            X_next[idx] = fma(P.step_size, step_v, xv);\n"
        "        }\n"
        "    }\n"
        "    if (last_it) {\n"
        "        float sg_p2 = simd_sum(p2_loc);\n"
        "        if (sg_i == 0u && sg_p2 != 0.0f) {\n"
        "            atomic_fetch_add_explicit(phi2_sum, sg_p2, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    if (nf_loc != 0u) atomic_fetch_or_explicit(nf_out, 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void mcmc_svgd_summary_f32(\n"
        "    device const float *meta [[buffer(0)]],\n"
        "    device const float *phi2_sum [[buffer(1)]],\n"
        "    device const uint *nf_buf [[buffer(2)]],\n"
        "    device float *summary_out [[buffer(3)]],\n"
        "    constant uint2 &md [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid == 0u) {\n"
        "        float denom = float(md.x) * float(md.y);\n"
        "        summary_out[0] = meta[0];\n"
        "        summary_out[1] = precise::sqrt(phi2_sum[0] / denom);\n"
        "        summary_out[2] = meta[1];\n"
        "        bool bad = (nf_buf[0] != 0u) || (meta[3] != 0.0f) || !isfinite(summary_out[1]);\n"
        "        summary_out[3] = bad ? 2.0f : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        // -------------------------------------------------------------------
        // PT-MALA Kernels (Fused Single-TG Temperature-Label-Swap + General)
        // -------------------------------------------------------------------
        "kernel void mcmc_pt_build_ladders_f32(\n"
        "    constant PtP &P [[buffer(0)]],\n"
        "    device const float *betas_in [[buffer(1)]],\n"
        "    device const float *steps_in [[buffer(2)]],\n"
        "    device float *betas_out [[buffer(3)]],\n"
        "    device float *steps_out [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint R = P.n_replicas;\n"
        "    if (gid >= R) return;\n"
        "    bool has_b = (P.pflags & 1u) != 0u;\n"
        "    bool has_s = (P.pflags & 2u) != 0u;\n"
        "    float b = 1.0f;\n"
        "    if (has_b) {\n"
        "        b = betas_in[gid];\n"
        "    } else if (gid > 0u && R > 1u) {\n"
        "        float log_mb = mcmc_log(P.min_beta);\n"
        "        b = mcmc_exp(log_mb * (float(gid) / float(R - 1u)));\n"
        "    }\n"
        "    betas_out[gid] = b;\n"
        "    steps_out[gid] = has_s ? steps_in[gid] : (P.step_size / precise::sqrt(b));\n"
        "}\n"
        "\n"
        // Fused Single-TG PT-MALA (1 TG = 1 ensemble, R simdgroups = R*32 threads,
        // R <= 32, D <= 128, zero vector swap via temperature-label indirection!).
        "static inline float pt_reg_eval_gmm_cached(\n"
        "    constant ModelP &M, threadgroup const float *tg_means,\n"
        "    device const float *gmm_means, bool use_tg,\n"
        "    device const float *gmm_iv, device const float *gmm_lw,\n"
        "    const thread float q[4], thread float g[4], uint D, uint sg_i) {\n"
        "    uint K = M.n_components;\n"
        "    uint nchunks = (D + 31u) >> 5u;\n"
        "    float half_d = 0.5f * float(D);\n"
        "    for (uint t = 0u; t < nchunks; t++) g[t] = 0.0f;\n"
        "    if (K <= 16u) {\n"
        "        float ek_arr[16];\n"
        "        float tau_arr[16];\n"
        "        float max_ell = -INFINITY;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            ulong mb = ulong(k) * ulong(D);\n"
        "            float d2p = 0.0f;\n"
        "            for (uint t = 0u; t < nchunks; t++) {\n"
        "                uint j = sg_i + t * 32u;\n"
        "                if (j < D) {\n"
        "                    float mv = use_tg ? tg_means[uint(mb) + j] : gmm_means[mb + j];\n"
        "                    float df = q[t] - mv;\n"
        "                    d2p = fma(df, df, d2p);\n"
        "                }\n"
        "            }\n"
        "            float d2 = simd_sum(d2p);\n"
        "            float tau = ((M.flags & 4u) != 0u) ? gmm_iv[k] : 1.0f;\n"
        "            float lw0 = ((M.flags & 8u) != 0u) ? gmm_lw[k] : 0.0f;\n"
        "            float ek = lw0 + half_d * mcmc_log(tau) - 0.5f * tau * d2;\n"
        "            ek_arr[k] = ek;\n"
        "            tau_arr[k] = tau;\n"
        "            max_ell = max(max_ell, ek);\n"
        "        }\n"
        "        float sum_e = 0.0f;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float w = mcmc_exp(ek_arr[k] - max_ell);\n"
        "            sum_e += w;\n"
        "            float coeff = w * tau_arr[k];\n"
        "            ulong mb = ulong(k) * ulong(D);\n"
        "            for (uint t = 0u; t < nchunks; t++) {\n"
        "                uint j = sg_i + t * 32u;\n"
        "                if (j < D) {\n"
        "                    float mv = use_tg ? tg_means[uint(mb) + j] : gmm_means[mb + j];\n"
        "                    g[t] = fma(coeff, q[t] - mv, g[t]);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float inv_s = 1.0f / sum_e;\n"
        "        for (uint t = 0u; t < nchunks; t++) g[t] *= inv_s;\n"
        "        return -(max_ell + mcmc_log(sum_e));\n"
        "    }\n"
        "    float max_ell = -INFINITY;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        ulong mb = ulong(k) * ulong(D);\n"
        "        float d2p = 0.0f;\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            uint j = sg_i + t * 32u;\n"
        "            if (j < D) {\n"
        "                float mv = use_tg ? tg_means[uint(mb) + j] : gmm_means[mb + j];\n"
        "                float df = q[t] - mv;\n"
        "                d2p = fma(df, df, d2p);\n"
        "            }\n"
        "        }\n"
        "        float d2 = simd_sum(d2p);\n"
        "        float tau = ((M.flags & 4u) != 0u) ? gmm_iv[k] : 1.0f;\n"
        "        float lw0 = ((M.flags & 8u) != 0u) ? gmm_lw[k] : 0.0f;\n"
        "        float ek = lw0 + half_d * mcmc_log(tau) - 0.5f * tau * d2;\n"
        "        max_ell = max(max_ell, ek);\n"
        "    }\n"
        "    float sum_e = 0.0f;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        ulong mb = ulong(k) * ulong(D);\n"
        "        float d2p = 0.0f;\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            uint j = sg_i + t * 32u;\n"
        "            if (j < D) {\n"
        "                float mv = use_tg ? tg_means[uint(mb) + j] : gmm_means[mb + j];\n"
        "                float df = q[t] - mv;\n"
        "                d2p = fma(df, df, d2p);\n"
        "            }\n"
        "        }\n"
        "        float d2 = simd_sum(d2p);\n"
        "        float tau = ((M.flags & 4u) != 0u) ? gmm_iv[k] : 1.0f;\n"
        "        float lw0 = ((M.flags & 8u) != 0u) ? gmm_lw[k] : 0.0f;\n"
        "        float ek = lw0 + half_d * mcmc_log(tau) - 0.5f * tau * d2;\n"
        "        float w = mcmc_exp(ek - max_ell);\n"
        "        sum_e += w;\n"
        "        float coeff = w * tau;\n"
        "        for (uint t = 0u; t < nchunks; t++) {\n"
        "            uint j = sg_i + t * 32u;\n"
        "            if (j < D) {\n"
        "                float mv = use_tg ? tg_means[uint(mb) + j] : gmm_means[mb + j];\n"
        "                g[t] = fma(coeff, q[t] - mv, g[t]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float inv_s = 1.0f / sum_e;\n"
        "    for (uint t = 0u; t < nchunks; t++) g[t] *= inv_s;\n"
        "    return -(max_ell + mcmc_log(sum_e));\n"
        "}\n"
        "kernel void mcmc_pt_mala_fused_f32(\n"
        "    constant PtP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *gmm_means [[buffer(3)]],\n"
        "    device const float *gmm_iv [[buffer(4)]],\n"
        "    device const float *gmm_lw [[buffer(5)]],\n"
        "    device const float *betas [[buffer(6)]],\n"
        "    device const float *steps [[buffer(7)]],\n"
        "    device const float *q_init [[buffer(8)]],\n"
        "    device float *q_final [[buffer(9)]],\n"
        "    device float *cold_draws [[buffer(10)]],\n"
        "    device float *accept_out [[buffer(11)]],\n"
        "    device atomic<uint> *swap_acc [[buffer(12)]],\n"
        "    device atomic<uint> *swap_att [[buffer(13)]],\n"
        "    device float *ens_stat [[buffer(14)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float tg_means[2048];\n"
        "    threadgroup float tg_u[32];\n"
        "    threadgroup uint tg_s2t[32];\n"
        "    threadgroup uint tg_t2s[32];\n"
        "    threadgroup float tg_betas[32];\n"
        "    threadgroup float tg_steps[32];\n"
        "    threadgroup float tg_acc[32];\n"
        "    uint e_loc = tgid;\n"
        "    if (e_loc >= P.n_ensembles) return;\n"
        "    uint e = P.e_offset + e_loc;\n"
        "    uint R = P.n_replicas;\n"
        "    uint D = P.m.dim;\n"
        "    uint nchunks = (D + 31u) >> 5u;\n"
        "    bool use_tg_gmm = (P.m.kind == 5u && P.m.n_components * D <= 2048u);\n"
        "    uint tg_threads = R * 32u;\n"
        "    if (use_tg_gmm) {\n"
        "        uint kd = P.m.n_components * D;\n"
        "        for (uint i = lid; i < kd; i += tg_threads) tg_means[i] = gmm_means[i];\n"
        "    }\n"
        "    if (lid < R) {\n"
        "        tg_s2t[lid] = lid;\n"
        "        tg_t2s[lid] = lid;\n"
        "        tg_betas[lid] = betas[lid];\n"
        "        tg_steps[lid] = steps[lid];\n"
        "        tg_acc[lid] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint sl = sg_id;\n"
        "    ulong qbase = (ulong(e) * ulong(R) + ulong(sl)) * ulong(D);\n"
        "    float q[4], g[4], qp[4], gp[4], zv[4];\n"
        "    for (uint t = 0u; t < 4u; t++) {\n"
        "        uint j = sg_i + t * 32u;\n"
        "        q[t] = (j < D) ? q_init[qbase + j] : 0.0f;\n"
        "        g[t] = 0.0f;\n"
        "    }\n"
        "    float uc = (P.m.kind == 5u)\n"
        "                   ? pt_reg_eval_gmm_cached(P.m, tg_means, gmm_means, use_tg_gmm, gmm_iv, gmm_lw, q, g, D, sg_i)\n"
        "                   : nuts_reg_eval(P.m, mu, prec, q, g, D, sg_i);\n"
        "    if (sg_i == 0u) tg_u[sl] = uc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint total_steps = P.n_warmup + P.n_steps;\n"
        "    uint swap_int = P.swap_interval == 0u ? 1u : P.swap_interval;\n"
        "    bool has_cold = (P.pflags & 4u) != 0u;\n"
        "    bool has_acc = (P.pflags & 8u) != 0u;\n"
        "    uint swap_cycle = 0u;\n"
        "    uint any_nf = 0u;\n"
        "    uint slot_w = sg_i & 3u;\n"
        "    for (uint t = 0u; t < total_steps; t++) {\n"
        "        bool post_warm = (t >= P.n_warmup);\n"
        "        uint my_r = tg_s2t[sl];\n"
        "        uint cid = e * R + my_r;\n"
        "        float beta = tg_betas[my_r];\n"
        "        float eps = tg_steps[my_r];\n"
        "        float eps2 = eps * eps;\n"
        "        float drift_c = -0.5f * eps2 * beta;\n"
        "        float inv_2eps2 = 0.5f / eps2;\n"
        "        // Single uniform Philox+Box-Muller per simd thread + uniform simd_shuffle -> 4x less PRNG!\n"
        "        float4 z4 = box_muller_4(philox4x32_10(cid, t, 0u, sg_i, P.seed_lo, P.seed_hi));\n"
        "        float z2_p = 0.0f;\n"
        "        for (uint u = 0u; u < nchunks; u++) {\n"
        "            ushort src = ushort(u * 8u + (sg_i >> 2u));\n"
        "            float zx = simd_shuffle(z4.x, src);\n"
        "            float zy = simd_shuffle(z4.y, src);\n"
        "            float zz = simd_shuffle(z4.z, src);\n"
        "            float zw = simd_shuffle(z4.w, src);\n"
        "            float z = (slot_w == 0u) ? zx : ((slot_w == 1u) ? zy : ((slot_w == 2u) ? zz : zw));\n"
        "            uint j = sg_i + u * 32u;\n"
        "            if (j < D) {\n"
        "                zv[u] = z;\n"
        "                z2_p = fma(z, z, z2_p);\n"
        "                qp[u] = fma(eps, z, fma(drift_c, g[u], q[u]));\n"
        "            } else { zv[u] = 0.0f; qp[u] = 0.0f; }\n"
        "        }\n"
        "        float z2 = simd_sum(z2_p);\n"
        "        float up = (P.m.kind == 5u)\n"
        "                       ? pt_reg_eval_gmm_cached(P.m, tg_means, gmm_means, use_tg_gmm, gmm_iv, gmm_lw, qp, gp, D, sg_i)\n"
        "                       : nuts_reg_eval(P.m, mu, prec, qp, gp, D, sg_i);\n"
        "        float rev_p = 0.0f;\n"
        "        float half_e2b = 0.5f * eps2 * beta;\n"
        "        for (uint u = 0u; u < nchunks; u++) {\n"
        "            if (sg_i + u * 32u < D) {\n"
        "                float df = fma(half_e2b, g[u] + gp[u], -eps * zv[u]);\n"
        "                rev_p = fma(df, df, rev_p);\n"
        "            }\n"
        "        }\n"
        "        float rev_d2 = simd_sum(rev_p);\n"
        "        float log_alpha = beta * (uc - up) + 0.5f * z2 - rev_d2 * inv_2eps2;\n"
        "        float acc_p = 0.0f;\n"
        "        bool accept = false;\n"
        "        if (isfinite(up) && isfinite(log_alpha)) {\n"
        "            acc_p = (log_alpha >= 0.0f) ? 1.0f : mcmc_exp(log_alpha);\n"
        "            uint4 ur = philox4x32_10(cid, t, 1u, 0u, P.seed_lo, P.seed_hi);\n"
        "            float u_mh = u32_to_u01_open(ur.x);\n"
        "            accept = (log_alpha >= 0.0f || mcmc_log(u_mh) < log_alpha);\n"
        "        } else {\n"
        "            any_nf = 1u;\n"
        "        }\n"
        "        if (accept) {\n"
        "            for (uint u = 0u; u < nchunks; u++) { q[u] = qp[u]; g[u] = gp[u]; }\n"
        "            uc = up;\n"
        "        }\n"
        "        if (sg_i == 0u) {\n"
        "            tg_u[sl] = uc;\n"
        "            if (post_warm) tg_acc[my_r] += acc_p;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (R >= 2u && ((t + 1u) % swap_int) == 0u) {\n"
        "            uint par = swap_cycle & 1u;\n"
        "            swap_cycle++;\n"
        "            if (sg_i == 0u && my_r + 1u < R && ((my_r & 1u) == par)) {\n"
        "                uint r = my_r;\n"
        "                uint s0 = tg_t2s[r];\n"
        "                uint s1 = tg_t2s[r + 1u];\n"
        "                float log_as = (tg_betas[r] - tg_betas[r + 1u]) * (tg_u[s0] - tg_u[s1]);\n"
        "                bool do_sw = false;\n"
        "                if (isfinite(log_as)) {\n"
        "                    uint4 sr = philox4x32_10(e * R + r, t, 3u, 0u, P.seed_lo, P.seed_hi);\n"
        "                    float u_sw = u32_to_u01_open(sr.x);\n"
        "                    do_sw = (log_as >= 0.0f || mcmc_log(u_sw) < log_as);\n"
        "                }\n"
        "                if (do_sw) {\n"
        "                    tg_t2s[r] = s1; tg_t2s[r + 1u] = s0;\n"
        "                    tg_s2t[s1] = r; tg_s2t[s0] = r + 1u;\n"
        "                }\n"
        "                if (post_warm) {\n"
        "                    atomic_fetch_add_explicit(&swap_att[r], 1u, memory_order_relaxed);\n"
        "                    if (do_sw) atomic_fetch_add_explicit(&swap_acc[r], 1u, memory_order_relaxed);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (post_warm) {\n"
        "            uint di = t - P.n_warmup;\n"
        "            if (has_cold && tg_s2t[sl] == 0u) {\n"
        "                ulong cb = (ulong(e) * ulong(P.n_steps) + ulong(di)) * ulong(D);\n"
        "                for (uint u = 0u; u < nchunks; u++) {\n"
        "                    uint j = sg_i + u * 32u;\n"
        "                    if (j < D) cold_draws[cb + j] = q[u];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint final_r = tg_s2t[sl];\n"
        "    ulong ob = (ulong(e) * ulong(R) + ulong(final_r)) * ulong(D);\n"
        "    for (uint u = 0u; u < nchunks; u++) {\n"
        "        uint j = sg_i + u * 32u;\n"
        "        if (j < D) q_final[ob + j] = q[u];\n"
        "    }\n"
        "    float inv_s = 1.0f / float(P.n_steps);\n"
        "    if (sg_i == 0u) {\n"
        "        float ma = tg_acc[final_r] * inv_s;\n"
        "        if (has_acc) accept_out[ulong(e) * ulong(R) + final_r] = ma;\n"
        "        if (final_r == 0u) {\n"
        "            ens_stat[ulong(e_loc) * 3ul + 0ul] = ma;\n"
        "            ens_stat[ulong(e_loc) * 3ul + 1ul] = uc;\n"
        "            ens_stat[ulong(e_loc) * 3ul + 2ul] = float(any_nf);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        // General multi-dispatch PT-MALA (supports R > 32, D > 128, and all 6 models).
        "kernel void mcmc_pt_gen_init_f32(\n"
        "    constant PtP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *x_data [[buffer(3)]],\n"
        "    device const float *y_data [[buffer(4)]],\n"
        "    device const float *gmm_means [[buffer(5)]],\n"
        "    device const float *gmm_iv [[buffer(6)]],\n"
        "    device const float *gmm_lw [[buffer(7)]],\n"
        "    device const float *q_init [[buffer(8)]],\n"
        "    device float *q_work [[buffer(9)]],\n"
        "    device float *g_work [[buffer(10)]],\n"
        "    device float *u_work [[buffer(11)]],\n"
        "    device uint *s2t [[buffer(12)]],\n"
        "    device uint *t2s [[buffer(13)]],\n"
        "    device float *rep_acc [[buffer(14)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    uint total_cr = P.n_ensembles * P.n_replicas;\n"
        "    if (tgid >= total_cr) return;\n"
        "    uint e_loc = tgid / P.n_replicas;\n"
        "    uint r = tgid - e_loc * P.n_replicas;\n"
        "    uint e = P.e_offset + e_loc;\n"
        "    uint D = P.m.dim;\n"
        "    ulong src_b = (ulong(e) * ulong(P.n_replicas) + ulong(r)) * ulong(D);\n"
        "    ulong dst_b = ulong(tgid) * ulong(D);\n"
        "    for (uint j = sg_i; j < D; j += 32u) q_work[dst_b + j] = q_init[src_b + j];\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float u = sg_eval_potential(P.m, mu, prec, x_data, y_data,\n"
        "                                gmm_means, gmm_iv, gmm_lw, q_work + dst_b, g_work + dst_b, sg_i);\n"
        "    if (sg_i == 0u) {\n"
        "        u_work[tgid] = u;\n"
        "        s2t[tgid] = r;\n"
        "        t2s[tgid] = r;\n"
        "        rep_acc[tgid] = 0.0f;\n"
        "    }\n"
        "}\n"
        "kernel void mcmc_pt_gen_step_f32(\n"
        "    constant PtP &P [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *prec [[buffer(2)]],\n"
        "    device const float *x_data [[buffer(3)]],\n"
        "    device const float *y_data [[buffer(4)]],\n"
        "    device const float *gmm_means [[buffer(5)]],\n"
        "    device const float *gmm_iv [[buffer(6)]],\n"
        "    device const float *gmm_lw [[buffer(7)]],\n"
        "    device const float *betas [[buffer(8)]],\n"
        "    device const float *steps [[buffer(9)]],\n"
        "    device float *q_work [[buffer(10)]],\n"
        "    device float *g_work [[buffer(11)]],\n"
        "    device float *u_work [[buffer(12)]],\n"
        "    device float *q_tmp [[buffer(13)]],\n"
        "    device float *g_tmp [[buffer(14)]],\n"
        "    device float *z_tmp [[buffer(15)]],\n"
        "    device const uint *s2t [[buffer(16)]],\n"
        "    device float *rep_acc [[buffer(17)]],\n"
        "    device atomic<uint> *nf_flag [[buffer(18)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    uint total_cr = P.n_ensembles * P.n_replicas;\n"
        "    if (tgid >= total_cr) return;\n"
        "    uint e_loc = tgid / P.n_replicas;\n"
        "    uint e = P.e_offset + e_loc;\n"
        "    uint R = P.n_replicas;\n"
        "    uint D = P.m.dim;\n"
        "    uint my_r = s2t[tgid];\n"
        "    uint cid = e * R + my_r;\n"
        "    float beta = betas[my_r];\n"
        "    float eps = steps[my_r];\n"
        "    float eps2 = eps * eps;\n"
        "    float drift_c = -0.5f * eps2 * beta;\n"
        "    float inv_2eps2 = 0.5f / eps2;\n"
        "    ulong wb = ulong(tgid) * ulong(D);\n"
        "    device float *qc = q_work + wb;\n"
        "    device float *gc = g_work + wb;\n"
        "    device float *qp = q_tmp + wb;\n"
        "    device float *gp = g_tmp + wb;\n"
        "    device float *zt = z_tmp + wb;\n"
        "    uint n_blocks = (D + 3u) >> 2u;\n"
        "    float z2_p = 0.0f;\n"
        "    for (uint b = sg_i; b < n_blocks; b += 32u) {\n"
        "        float4 z4 = box_muller_4(philox4x32_10(cid, P.step_idx, 0u, b, P.seed_lo, P.seed_hi));\n"
        "        float za[4] = {z4.x, z4.y, z4.z, z4.w};\n"
        "        uint d0 = b << 2u;\n"
        "        for (uint w = 0u; w < 4u && d0 + w < D; w++) {\n"
        "            uint j = d0 + w;\n"
        "            float zv = za[w];\n"
        "            zt[j] = zv;\n"
        "            z2_p = fma(zv, zv, z2_p);\n"
        "            qp[j] = fma(eps, zv, fma(drift_c, gc[j], qc[j]));\n"
        "        }\n"
        "    }\n"
        "    float z2 = simd_sum(z2_p);\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float up = sg_eval_potential(P.m, mu, prec, x_data, y_data,\n"
        "                                 gmm_means, gmm_iv, gmm_lw, qp, gp, sg_i);\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float rev_p = 0.0f;\n"
        "    float half_e2b = 0.5f * eps2 * beta;\n"
        "    for (uint j = sg_i; j < D; j += 32u) {\n"
        "        float df = fma(half_e2b, gc[j] + gp[j], -eps * zt[j]);\n"
        "        rev_p = fma(df, df, rev_p);\n"
        "    }\n"
        "    float rev_d2 = simd_sum(rev_p);\n"
        "    float uc = u_work[tgid];\n"
        "    float log_alpha = beta * (uc - up) + 0.5f * z2 - rev_d2 * inv_2eps2;\n"
        "    float acc_p = 0.0f;\n"
        "    bool accept = false;\n"
        "    if (isfinite(up) && isfinite(log_alpha)) {\n"
        "        acc_p = (log_alpha >= 0.0f) ? 1.0f : mcmc_exp(log_alpha);\n"
        "        uint4 ur = philox4x32_10(cid, P.step_idx, 1u, 0u, P.seed_lo, P.seed_hi);\n"
        "        float u_mh = u32_to_u01_open(ur.x);\n"
        "        accept = (log_alpha >= 0.0f || mcmc_log(u_mh) < log_alpha);\n"
        "    } else if (sg_i == 0u) {\n"
        "        atomic_fetch_or_explicit(nf_flag, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    if (accept) {\n"
        "        for (uint j = sg_i; j < D; j += 32u) { qc[j] = qp[j]; gc[j] = gp[j]; }\n"
        "        if (sg_i == 0u) u_work[tgid] = up;\n"
        "    }\n"
        "    if (sg_i == 0u && P.step_idx >= P.n_warmup) {\n"
        "        rep_acc[ulong(e_loc) * ulong(R) + my_r] += acc_p;\n"
        "    }\n"
        "}\n"
        "kernel void mcmc_pt_gen_swap_f32(\n"
        "    constant PtP &P [[buffer(0)]],\n"
        "    device const float *betas [[buffer(1)]],\n"
        "    device const float *u_work [[buffer(2)]],\n"
        "    device uint *s2t [[buffer(3)]],\n"
        "    device uint *t2s [[buffer(4)]],\n"
        "    device atomic<uint> *swap_acc [[buffer(5)]],\n"
        "    device atomic<uint> *swap_att [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint R = P.n_replicas;\n"
        "    if (R < 2u) return;\n"
        "    uint pairs_per_e = (R - P.swap_parity) >> 1u;\n"
        "    uint total = P.n_ensembles * pairs_per_e;\n"
        "    if (gid >= total) return;\n"
        "    uint e_loc = gid / pairs_per_e;\n"
        "    uint pk = gid - e_loc * pairs_per_e;\n"
        "    uint r = P.swap_parity + pk * 2u;\n"
        "    uint e = P.e_offset + e_loc;\n"
        "    ulong eb = ulong(e_loc) * ulong(R);\n"
        "    uint s0 = t2s[eb + r];\n"
        "    uint s1 = t2s[eb + r + 1u];\n"
        "    float log_as = (betas[r] - betas[r + 1u]) * (u_work[eb + s0] - u_work[eb + s1]);\n"
        "    bool do_sw = false;\n"
        "    if (isfinite(log_as)) {\n"
        "        uint4 sr = philox4x32_10(e * R + r, P.step_idx, 3u, 0u, P.seed_lo, P.seed_hi);\n"
        "        float u_sw = u32_to_u01_open(sr.x);\n"
        "        do_sw = (log_as >= 0.0f || mcmc_log(u_sw) < log_as);\n"
        "    }\n"
        "    if (do_sw) {\n"
        "        t2s[eb + r] = s1; t2s[eb + r + 1u] = s0;\n"
        "        s2t[eb + s1] = r; s2t[eb + s0] = r + 1u;\n"
        "    }\n"
        "    if (P.step_idx >= P.n_warmup) {\n"
        "        atomic_fetch_add_explicit(&swap_att[r], 1u, memory_order_relaxed);\n"
        "        if (do_sw) atomic_fetch_add_explicit(&swap_acc[r], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "kernel void mcmc_pt_gen_record_cold_f32(\n"
        "    constant PtP &P [[buffer(0)]],\n"
        "    device const float *q_work [[buffer(1)]],\n"
        "    device const uint *t2s [[buffer(2)]],\n"
        "    device float *cold_draws [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint D = P.m.dim;\n"
        "    if (gid >= P.n_ensembles * D) return;\n"
        "    uint e_loc = gid / D;\n"
        "    uint j = gid - e_loc * D;\n"
        "    uint e = P.e_offset + e_loc;\n"
        "    uint sl0 = t2s[ulong(e_loc) * ulong(P.n_replicas)];\n"
        "    uint di = P.step_idx - P.n_warmup;\n"
        "    ulong src = (ulong(e_loc) * ulong(P.n_replicas) + ulong(sl0)) * ulong(D) + j;\n"
        "    ulong dst = (ulong(e) * ulong(P.n_steps) + ulong(di)) * ulong(D) + j;\n"
        "    cold_draws[dst] = q_work[src];\n"
        "}\n"
        "kernel void mcmc_pt_gen_finish_f32(\n"
        "    constant PtP &P [[buffer(0)]],\n"
        "    device const float *q_work [[buffer(1)]],\n"
        "    device const float *u_work [[buffer(2)]],\n"
        "    device const uint *t2s [[buffer(3)]],\n"
        "    device const float *rep_acc [[buffer(4)]],\n"
        "    device const uint *nf_flag [[buffer(5)]],\n"
        "    device float *q_final [[buffer(6)]],\n"
        "    device float *accept_out [[buffer(7)]],\n"
        "    device float *ens_stat [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint R = P.n_replicas;\n"
        "    uint D = P.m.dim;\n"
        "    uint tot = P.n_ensembles * R * D;\n"
        "    if (gid < tot) {\n"
        "        uint cr = gid / D;\n"
        "        uint j = gid - cr * D;\n"
        "        uint e_loc = cr / R;\n"
        "        uint r = cr - e_loc * R;\n"
        "        uint e = P.e_offset + e_loc;\n"
        "        uint sl = t2s[ulong(e_loc) * ulong(R) + r];\n"
        "        q_final[(ulong(e) * ulong(R) + r) * ulong(D) + j] =\n"
        "            q_work[(ulong(e_loc) * ulong(R) + sl) * ulong(D) + j];\n"
        "    }\n"
        "    if (gid < P.n_ensembles * R) {\n"
        "        uint e_loc = gid / R;\n"
        "        uint r = gid - e_loc * R;\n"
        "        uint e = P.e_offset + e_loc;\n"
        "        float ma = rep_acc[gid] / float(P.n_steps);\n"
        "        if ((P.pflags & 8u) != 0u) accept_out[ulong(e) * ulong(R) + r] = ma;\n"
        "        if (r == 0u) {\n"
        "            uint sl0 = t2s[ulong(e_loc) * ulong(R)];\n"
        "            ens_stat[ulong(e_loc) * 3ul + 0ul] = ma;\n"
        "            ens_stat[ulong(e_loc) * 3ul + 1ul] = u_work[ulong(e_loc) * ulong(R) + sl0];\n"
        "            ens_stat[ulong(e_loc) * 3ul + 2ul] = float(nf_flag[0]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void mcmc_pt_summary_f32(\n"
        "    constant PtP &P [[buffer(0)]],\n"
        "    device const float *ens_stat [[buffer(1)]],\n"
        "    device const uint *swap_acc [[buffer(2)]],\n"
        "    device const uint *swap_att [[buffer(3)]],\n"
        "    device float *swap_rate_out [[buffer(4)]],\n"
        "    device float *summary_out [[buffer(5)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint C = P.n_ensembles;\n"
        "    uint R = P.n_replicas;\n"
        "    bool has_sw = (P.pflags & 16u) != 0u;\n"
        "    bool has_sum = (P.pflags & 32u) != 0u;\n"
        "    if (has_sw && R >= 2u) {\n"
        "        for (uint r = lid; r + 1u < R; r += 256u) {\n"
        "            uint att = swap_att[r];\n"
        "            swap_rate_out[r] = att > 0u ? (float(swap_acc[r]) / float(att)) : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (!has_sum) return;\n"
        "    threadgroup float s0[256], s1[256];\n"
        "    threadgroup uint snf[256];\n"
        "    float a0 = 0.0f, a1 = 0.0f; uint nf = 0u;\n"
        "    for (uint i = lid; i < C; i += 256u) {\n"
        "        a0 += ens_stat[ulong(i) * 3ul + 0ul];\n"
        "        a1 += ens_stat[ulong(i) * 3ul + 1ul];\n"
        "        if (ens_stat[ulong(i) * 3ul + 2ul] != 0.0f) nf = 1u;\n"
        "    }\n"
        "    s0[lid] = a0; s1[lid] = a1; snf[lid] = nf;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) {\n"
        "            s0[lid] += s0[lid + st]; s1[lid] += s1[lid + st]; snf[lid] |= snf[lid + st];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint sa = 0u, st_tot = 0u;\n"
        "        for (uint r = 0u; r + 1u < R; r++) { sa += swap_acc[r]; st_tot += swap_att[r]; }\n"
        "        summary_out[0] = s0[0] / float(C);\n"
        "        summary_out[1] = st_tot > 0u ? (float(sa) / float(st_tot)) : 0.0f;\n"
        "        summary_out[2] = s1[0] / float(C);\n"
        "        summary_out[3] = (snf[0] != 0u || !isfinite(summary_out[2])) ? 2.0f : 0.0f;\n"
        "    }\n"
        "}\n"
    ];
    [src appendString:@
        // -------------------------------------------------------------------
        // Multi-Chain Convergence Diagnostics Kernels (Split-R_hat & IPS ESS)
        // -------------------------------------------------------------------
        // Radix-4 DIT threadgroup FFT (half the barriers & 4x fewer sincos vs radix-2).
        "static inline void tg_fft_complex(threadgroup float *re, threadgroup float *im,\n"
        "                                  uint L, bool inv, uint lid) {\n"
        "    if (L <= 1u) return;\n"
        "    uint log2_l = ctz(L);\n"
        "    uint shift = 32u - log2_l;\n"
        "    for (uint i = lid; i < L; i += 256u) {\n"
        "        uint r = reverse_bits(i) >> shift;\n"
        "        if (i < r) {\n"
        "            float tr = re[i]; re[i] = re[r]; re[r] = tr;\n"
        "            float ti = im[i]; im[i] = im[r]; im[r] = ti;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint st = 0u;\n"
        "    if ((log2_l & 1u) != 0u) {\n"
        "        uint half_l = L >> 1u;\n"
        "        for (uint b = lid; b < half_l; b += 256u) {\n"
        "            uint i0 = b << 1u;\n"
        "            uint i1 = i0 + 1u;\n"
        "            float ur = re[i0], ui = im[i0];\n"
        "            float vr = re[i1], vi = im[i1];\n"
        "            re[i0] = ur + vr; im[i0] = ui + vi;\n"
        "            re[i1] = ur - vr; im[i1] = ui - vi;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        st = 1u;\n"
        "    }\n"
        "    uint q_l = L >> 2u;\n"
        "    for (; st < log2_l; st += 2u) {\n"
        "        uint s = 1u << st;\n"
        "        float inv_4s = 1.0f / float(s << 2u);\n"
        "        for (uint q = lid; q < q_l; q += 256u) {\n"
        "            uint grp = q >> st;\n"
        "            uint j = q & (s - 1u);\n"
        "            uint i0 = (grp << (st + 2u)) + j;\n"
        "            uint i1 = i0 + s;\n"
        "            uint i2 = i1 + s;\n"
        "            uint i3 = i2 + s;\n"
        "            float a_r = re[i0], a_i = im[i0];\n"
        "            float x1_r = re[i1], x1_i = im[i1];\n"
        "            float x2_r = re[i2], x2_i = im[i2];\n"
        "            float x3_r = re[i3], x3_i = im[i3];\n"
        "            float b_r, b_i, c_r, c_i, d_r, d_i;\n"
        "            if (j == 0u) {\n"
        "                b_r = x1_r; b_i = x1_i;\n"
        "                c_r = x2_r; c_i = x2_i;\n"
        "                d_r = x3_r; d_i = x3_i;\n"
        "            } else {\n"
        "                float sn, cs;\n"
        "                mcmc_sincos_2pi(float(j) * inv_4s, sn, cs);\n"
        "                float w1_r = cs, w1_i = inv ? sn : -sn;\n"
        "                float w2_r = fma(w1_r, w1_r, -w1_i * w1_i);\n"
        "                float w2_i = 2.0f * w1_r * w1_i;\n"
        "                float w3_r = fma(w2_r, w1_r, -w2_i * w1_i);\n"
        "                float w3_i = fma(w2_r, w1_i, w2_i * w1_r);\n"
        "                b_r = fma(w2_r, x1_r, -w2_i * x1_i);\n"
        "                b_i = fma(w2_r, x1_i,  w2_i * x1_r);\n"
        "                c_r = fma(w1_r, x2_r, -w1_i * x2_i);\n"
        "                c_i = fma(w1_r, x2_i,  w1_i * x2_r);\n"
        "                d_r = fma(w3_r, x3_r, -w3_i * x3_i);\n"
        "                d_i = fma(w3_r, x3_i,  w3_i * x3_r);\n"
        "            }\n"
        "            float p0_r = a_r + b_r, p0_i = a_i + b_i;\n"
        "            float m0_r = a_r - b_r, m0_i = a_i - b_i;\n"
        "            float p1_r = c_r + d_r, p1_i = c_i + d_i;\n"
        "            float m1_r = c_r - d_r, m1_i = c_i - d_i;\n"
        "            float t1_r = inv ? -m1_i :  m1_i;\n"
        "            float t1_i = inv ?  m1_r : -m1_r;\n"
        "            re[i0] = p0_r + p1_r; im[i0] = p0_i + p1_i;\n"
        "            re[i2] = p0_r - p1_r; im[i2] = p0_i - p1_i;\n"
        "            re[i1] = m0_r + t1_r; im[i1] = m0_i + t1_i;\n"
        "            re[i3] = m0_r - t1_r; im[i3] = m0_i - t1_i;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        // Coalesced 32x32 padded transpose: draws[C, S, D] -> tr_buf[d_count, C, S].
        "kernel void mcmc_diag_transpose_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device const float *draws [[buffer(1)]],\n"
        "    device float *tr_buf [[buffer(2)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float tile[32 * 33];\n"
        "    uint C = P.n_chains;\n"
        "    uint S = P.n_draws;\n"
        "    uint D = P.dim;\n"
        "    uint n_dblk = (P.d_count + 31u) >> 5u;\n"
        "    uint s0 = tgid.x * 32u;\n"
        "    uint c = tgid.y / n_dblk;\n"
        "    uint d_sub0 = (tgid.y - c * n_dblk) * 32u;\n"
        "    if (c >= C || s0 >= S || d_sub0 >= P.d_count) return;\n"
        "    uint lx = lid & 31u;\n"
        "    uint ly = lid >> 5u;\n"
        "    ulong c_base = ulong(c) * ulong(S) * ulong(D);\n"
        "    uint dg = P.d_start + d_sub0 + lx;\n"
        "    bool vd = (d_sub0 + lx < P.d_count && dg < D);\n"
        "    for (uint u = 0u; u < 4u; u++) {\n"
        "        uint sr = ly + u * 8u;\n"
        "        tile[sr * 33u + lx] = (vd && s0 + sr < S)\n"
        "                                  ? draws[c_base + ulong(s0 + sr) * ulong(D) + dg]\n"
        "                                  : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint sg = s0 + lx;\n"
        "    bool vs = (sg < S);\n"
        "    for (uint u = 0u; u < 4u; u++) {\n"
        "        uint dr = ly + u * 8u;\n"
        "        uint d_sub = d_sub0 + dr;\n"
        "        if (vs && d_sub < P.d_count) {\n"
        "            tr_buf[(ulong(d_sub) * ulong(C) + ulong(c)) * ulong(S) + sg] = tile[lx * 33u + dr];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        // Pass 1 for L_fft <= 4096: 1 TG per (d_loc, chain c), 256 threads, <= 32 KiB TG.
        // Packs both real split halves into one complex FFT (2-for-1 real FFT identity).
        "kernel void mcmc_diag_pass1_4k_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device const float *draws [[buffer(1)]],\n"
        "    device float *chain_mv [[buffer(2)]],\n"
        "    device atomic<float> *qsum [[buffer(3)]],\n"
        "    device atomic<uint> *dim_nf [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_re[4096];\n"
        "    threadgroup float sm_im[4096];\n"
        "    uint d_loc = tgid.x;\n"
        "    uint c = tgid.y;\n"
        "    if (d_loc >= P.d_count || c >= P.n_chains) return;\n"
        "    uint d = P.d_start + d_loc;\n"
        "    uint S = P.n_draws;\n"
        "    uint D = P.dim;\n"
        "    uint N = P.half_n;\n"
        "    uint L = P.fft_len;\n"
        "    uint h1_off = S - N;\n"
        "    bool is_tr = (P.dflags & 8u) != 0u;\n"
        "    ulong c_base = is_tr ? ((ulong(d_loc) * ulong(P.n_chains) + ulong(c)) * ulong(S))\n"
        "                         : (ulong(c) * ulong(S) * ulong(D) + ulong(d));\n"
        "    float2 s0 = float2(0.0f, 0.0f);\n"
        "    float2 s1 = float2(0.0f, 0.0f);\n"
        "    uint nf = 0u;\n"
        "    if (is_tr) {\n"
        "        for (uint n = lid; n < N; n += 256u) {\n"
        "            float v0 = draws[c_base + n];\n"
        "            float v1 = draws[c_base + h1_off + n];\n"
        "            if (!isfinite(v0) || !isfinite(v1)) nf = 1u;\n"
        "            sm_re[n] = v0;\n"
        "            sm_im[n] = v1;\n"
        "            s0 = dd_add(s0, v0);\n"
        "            s1 = dd_add(s1, v1);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint n = lid; n < N; n += 256u) {\n"
        "            float v0 = draws[c_base + ulong(n) * ulong(D)];\n"
        "            float v1 = draws[c_base + ulong(h1_off + n) * ulong(D)];\n"
        "            if (!isfinite(v0) || !isfinite(v1)) nf = 1u;\n"
        "            sm_re[n] = v0;\n"
        "            sm_im[n] = v1;\n"
        "            s0 = dd_add(s0, v0);\n"
        "            s1 = dd_add(s1, v1);\n"
        "        }\n"
        "    }\n"
        "    if (nf != 0u) atomic_fetch_or_explicit(&dim_nf[d_loc], 1u, memory_order_relaxed);\n"
        "    s0 = simd_dd_sum(s0); s1 = simd_dd_sum(s1);\n"
        "    // N <= 2048 here, so [4064..4079] is disjoint from [0..N-1] and cleared on zero-pad.\n"
        "    if (sg_i == 0u) {\n"
        "        sm_re[4064u + sg_id * 2u + 0u] = s0.x;\n"
        "        sm_re[4064u + sg_id * 2u + 1u] = s0.y;\n"
        "        sm_im[4064u + sg_id * 2u + 0u] = s1.x;\n"
        "        sm_im[4064u + sg_id * 2u + 1u] = s1.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 t0 = (sg_i < 8u) ? float2(sm_re[4064u + sg_i * 2u], sm_re[4064u + sg_i * 2u + 1u]) : float2(0.0f, 0.0f);\n"
        "    float2 t1 = (sg_i < 8u) ? float2(sm_im[4064u + sg_i * 2u], sm_im[4064u + sg_i * 2u + 1u]) : float2(0.0f, 0.0f);\n"
        "    t0 = simd_dd_sum(t0); t1 = simd_dd_sum(t1);\n"
        "    float inv_n = 1.0f / float(N);\n"
        "    float m0 = simd_broadcast(t0.x + t0.y, 0) * inv_n;\n"
        "    float m1 = simd_broadcast(t1.x + t1.y, 0) * inv_n;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 ss0 = float2(0.0f, 0.0f);\n"
        "    float2 ss1 = float2(0.0f, 0.0f);\n"
        "    for (uint n = lid; n < N; n += 256u) {\n"
        "        float d0 = sm_re[n] - m0;\n"
        "        float d1 = sm_im[n] - m1;\n"
        "        sm_re[n] = d0;\n"
        "        sm_im[n] = d1;\n"
        "        ss0 = dd_add(ss0, d0 * d0);\n"
        "        ss1 = dd_add(ss1, d1 * d1);\n"
        "    }\n"
        "    ss0 = simd_dd_sum(ss0); ss1 = simd_dd_sum(ss1);\n"
        "    if (sg_i == 0u) {\n"
        "        sm_re[4064u + sg_id * 2u + 0u] = ss0.x;\n"
        "        sm_re[4064u + sg_id * 2u + 1u] = ss0.y;\n"
        "        sm_im[4064u + sg_id * 2u + 0u] = ss1.x;\n"
        "        sm_im[4064u + sg_id * 2u + 1u] = ss1.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 v0 = (sg_i < 8u) ? float2(sm_re[4064u + sg_i * 2u], sm_re[4064u + sg_i * 2u + 1u]) : float2(0.0f, 0.0f);\n"
        "    float2 v1 = (sg_i < 8u) ? float2(sm_im[4064u + sg_i * 2u], sm_im[4064u + sg_i * 2u + 1u]) : float2(0.0f, 0.0f);\n"
        "    v0 = simd_dd_sum(v0); v1 = simd_dd_sum(v1);\n"
        "    if (lid == 0u) {\n"
        "        float inv_nm1 = 1.0f / float(N - 1u);\n"
        "        ulong mv_b = (ulong(d_loc) * ulong(P.n_chains) + ulong(c)) * 4ul;\n"
        "        chain_mv[mv_b + 0ul] = m0;\n"
        "        chain_mv[mv_b + 1ul] = (v0.x + v0.y) * inv_nm1;\n"
        "        chain_mv[mv_b + 2ul] = m1;\n"
        "        chain_mv[mv_b + 3ul] = (v1.x + v1.y) * inv_nm1;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint n = N + lid; n < L; n += 256u) { sm_re[n] = 0.0f; sm_im[n] = 0.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_complex(sm_re, sm_im, L, false, lid);\n"
        "    ulong qb = ulong(d_loc) * ulong(L);\n"
        "    for (uint k = lid; k < L; k += 256u) {\n"
        "        float rv = sm_re[k], iv = sm_im[k];\n"
        "        float pw = fma(rv, rv, iv * iv);\n"
        "        atomic_fetch_add_explicit(&qsum[qb + k], pw, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        // Pass 2 for L_fft <= 4096: 1 TG per d_loc, 256 threads.
        "kernel void mcmc_diag_pass2_4k_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device const float *chain_mv [[buffer(1)]],\n"
        "    device const float *qsum [[buffer(2)]],\n"
        "    device const uint *dim_nf [[buffer(3)]],\n"
        "    device float *rhat_out [[buffer(4)]],\n"
        "    device float *ess_out [[buffer(5)]],\n"
        "    device float *mean_out [[buffer(6)]],\n"
        "    device float *var_out [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_re[4096];\n"
        "    threadgroup float sm_im[4096];\n"
        "    uint d_loc = tgid;\n"
        "    if (d_loc >= P.d_count) return;\n"
        "    uint d = P.d_start + d_loc;\n"
        "    uint C = P.n_chains;\n"
        "    uint M = 2u * C;\n"
        "    uint N = P.half_n;\n"
        "    uint L = P.fft_len;\n"
        "    bool has_mean = (P.dflags & 1u) != 0u;\n"
        "    bool has_var = (P.dflags & 2u) != 0u;\n"
        "    if (dim_nf[d_loc] != 0u) {\n"
        "        if (lid == 0u) {\n"
        "            rhat_out[d] = NAN; ess_out[d] = NAN;\n"
        "            if (has_mean) mean_out[d] = NAN;\n"
        "            if (has_var) var_out[d] = NAN;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    ulong qb = ulong(d_loc) * ulong(L);\n"
        "    for (uint k = lid; k < L; k += 256u) {\n"
        "        uint km = (L - k) & (L - 1u);\n"
        "        sm_re[k] = 0.5f * (qsum[qb + k] + qsum[qb + km]);\n"
        "        sm_im[k] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_complex(sm_re, sm_im, L, true, lid);\n"
        "    if (lid == 0u) {\n"
        "        ulong mvb = ulong(d_loc) * ulong(C) * 4ul;\n"
        "        float2 gm_s = float2(0.0f, 0.0f);\n"
        "        float2 w_s = float2(0.0f, 0.0f);\n"
        "        for (uint c = 0u; c < C; c++) {\n"
        "            gm_s = dd_add(gm_s, chain_mv[mvb + ulong(c) * 4ul + 0ul]);\n"
        "            w_s = dd_add(w_s, chain_mv[mvb + ulong(c) * 4ul + 1ul]);\n"
        "            gm_s = dd_add(gm_s, chain_mv[mvb + ulong(c) * 4ul + 2ul]);\n"
        "            w_s = dd_add(w_s, chain_mv[mvb + ulong(c) * 4ul + 3ul]);\n"
        "        }\n"
        "        float inv_m = 1.0f / float(M);\n"
        "        float gm = (gm_s.x + gm_s.y) * inv_m;\n"
        "        float W = (w_s.x + w_s.y) * inv_m;\n"
        "        float2 b_s = float2(0.0f, 0.0f);\n"
        "        for (uint c = 0u; c < C; c++) {\n"
        "            float d0 = chain_mv[mvb + ulong(c) * 4ul + 0ul] - gm;\n"
        "            float d1 = chain_mv[mvb + ulong(c) * 4ul + 2ul] - gm;\n"
        "            b_s = dd_add(b_s, d0 * d0);\n"
        "            b_s = dd_add(b_s, d1 * d1);\n"
        "        }\n"
        "        float B = (float(N) / float(M - 1u)) * (b_s.x + b_s.y);\n"
        "        float var_plus = (float(N - 1u) / float(N)) * W + B / float(N);\n"
        "        if (has_mean) mean_out[d] = gm;\n"
        "        if (has_var) var_out[d] = var_plus;\n"
        "        float rhat = 1.0f, ess = 0.0f;\n"
        "        if (W > 0.0f && var_plus > 0.0f) {\n"
        "            rhat = precise::sqrt(var_plus / W);\n"
        "            float inv_scale = 1.0f / (float(L) * float(M) * float(N - 1u));\n"
        "            uint max_p = N >> 1u;\n"
        "            float2 sum_p = float2(0.0f, 0.0f);\n"
        "            uint acc_p = 0u;\n"
        "            float rho1 = 0.0f;\n"
        "            for (uint k = 0u; k < max_p; k++) {\n"
        "                uint l0 = k << 1u;\n"
        "                uint l1 = l0 + 1u;\n"
        "                float ac0 = (l0 == 0u) ? W : (sm_re[l0] * inv_scale);\n"
        "                float ac1 = sm_re[l1] * inv_scale;\n"
        "                float r0 = 1.0f - (W - ac0) / var_plus;\n"
        "                float r1 = 1.0f - (W - ac1) / var_plus;\n"
        "                if (k == 0u) rho1 = r1;\n"
        "                float pk = r0 + r1;\n"
        "                if (pk <= 0.0f) break;\n"
        "                sum_p = dd_add(sum_p, pk);\n"
        "                acc_p++;\n"
        "            }\n"
        "            float tau = (acc_p > 0u) ? (-1.0f + 2.0f * (sum_p.x + sum_p.y))\n"
        "                                     : (1.0f + 2.0f * rho1);\n"
        "            if (tau < 1e-6f) tau = 1e-6f;\n"
        "            ess = (float(M) * float(N)) / tau;\n"
        "        } else if (W == 0.0f && B > 0.0f) {\n"
        "            rhat = INFINITY; ess = 0.0f;\n"
        "        }\n"
        "        rhat_out[d] = rhat;\n"
        "        ess_out[d] = ess;\n"
        "    }\n"
        "}\n"
        "\n"
        // Pass 1 for L_fft == 8192 (S = 4098..8192): R2C-packed 4096-complex in 32 KiB TG SRAM!
        "kernel void mcmc_diag_pass1_8k_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device const float *draws [[buffer(1)]],\n"
        "    device float *chain_mv [[buffer(2)]],\n"
        "    device atomic<float> *qsum [[buffer(3)]],\n"
        "    device atomic<uint> *dim_nf [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_re[4096];\n"
        "    threadgroup float sm_im[4096];\n"
        "    uint d_loc = tgid.x;\n"
        "    uint c = tgid.y;\n"
        "    if (d_loc >= P.d_count || c >= P.n_chains) return;\n"
        "    uint d = P.d_start + d_loc;\n"
        "    uint S = P.n_draws;\n"
        "    uint D = P.dim;\n"
        "    uint N = P.half_n;\n"
        "    uint h_off[2] = {0u, S - N};\n"
        "    bool is_tr = (P.dflags & 8u) != 0u;\n"
        "    ulong c_base = is_tr ? ((ulong(d_loc) * ulong(P.n_chains) + ulong(c)) * ulong(S))\n"
        "                         : (ulong(c) * ulong(S) * ulong(D) + ulong(d));\n"
        "    ulong qb = ulong(d_loc) * 4097ul;\n"
        "    for (uint h = 0u; h < 2u; h++) {\n"
        "        float2 sm = float2(0.0f, 0.0f);\n"
        "        uint nf = 0u;\n"
        "        if (is_tr) {\n"
        "            ulong hb = c_base + ulong(h_off[h]);\n"
        "            for (uint n = lid; n < N; n += 256u) {\n"
        "                float v = draws[hb + n];\n"
        "                if (!isfinite(v)) nf = 1u;\n"
        "                sm = dd_add(sm, v);\n"
        "                uint half_idx = n >> 1u;\n"
        "                if ((n & 1u) == 0u) sm_re[half_idx] = v;\n"
        "                else sm_im[half_idx] = v;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint n = lid; n < N; n += 256u) {\n"
        "                float v = draws[c_base + ulong(h_off[h] + n) * ulong(D)];\n"
        "                if (!isfinite(v)) nf = 1u;\n"
        "                sm = dd_add(sm, v);\n"
        "                uint half_idx = n >> 1u;\n"
        "                if ((n & 1u) == 0u) sm_re[half_idx] = v;\n"
        "                else sm_im[half_idx] = v;\n"
        "            }\n"
        "        }\n"
        "        if (nf != 0u) atomic_fetch_or_explicit(&dim_nf[d_loc], 1u, memory_order_relaxed);\n"
        "        sm = simd_dd_sum(sm);\n"
        "        // half_idx <= 2047 (since N <= 4096), so [4064..4079] is unused until zero-pad.\n"
        "        if (sg_i == 0u) {\n"
        "            sm_re[4064u + sg_id * 2u + 0u] = sm.x;\n"
        "            sm_re[4064u + sg_id * 2u + 1u] = sm.y;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tm = (sg_i < 8u) ? float2(sm_re[4064u + sg_i * 2u], sm_re[4064u + sg_i * 2u + 1u]) : float2(0.0f, 0.0f);\n"
        "        tm = simd_dd_sum(tm);\n"
        "        float mean_h = simd_broadcast(tm.x + tm.y, 0) / float(N);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 ss = float2(0.0f, 0.0f);\n"
        "        for (uint idx = lid; idx < 4096u; idx += 256u) {\n"
        "            uint n0 = idx << 1u;\n"
        "            uint n1 = n0 + 1u;\n"
        "            float x0 = (n0 < N) ? (sm_re[idx] - mean_h) : 0.0f;\n"
        "            float x1 = (n1 < N) ? (sm_im[idx] - mean_h) : 0.0f;\n"
        "            sm_re[idx] = x0;\n"
        "            sm_im[idx] = x1;\n"
        "            if (n0 < N) ss = dd_add(ss, x0 * x0);\n"
        "            if (n1 < N) ss = dd_add(ss, x1 * x1);\n"
        "        }\n"
        "        ss = simd_dd_sum(ss);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg_i == 0u) {\n"
        "            sm_re[4064u + sg_id * 2u + 0u] = ss.x;\n"
        "            sm_re[4064u + sg_id * 2u + 1u] = ss.y;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tv = (sg_i < 8u) ? float2(sm_re[4064u + sg_i * 2u], sm_re[4064u + sg_i * 2u + 1u]) : float2(0.0f, 0.0f);\n"
        "        tv = simd_dd_sum(tv);\n"
        "        if (lid == 0u) {\n"
        "            ulong mv_b = (ulong(d_loc) * ulong(P.n_chains) + ulong(c)) * 4ul + ulong(h) * 2ul;\n"
        "            chain_mv[mv_b + 0ul] = mean_h;\n"
        "            chain_mv[mv_b + 1ul] = (tv.x + tv.y) / float(N - 1u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < 16u) sm_re[4064u + lid] = 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_fft_complex(sm_re, sm_im, 4096u, false, lid);\n"
        "        if (lid == 0u) {\n"
        "            float zr = sm_re[0], zi = sm_im[0];\n"
        "            float x0 = zr + zi;\n"
        "            float x4 = zr - zi;\n"
        "            atomic_fetch_add_explicit(&qsum[qb + 0ul], x0 * x0, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&qsum[qb + 4096ul], x4 * x4, memory_order_relaxed);\n"
        "        }\n"
        "        for (uint k = 1u + lid; k < 4096u; k += 256u) {\n"
        "            uint km = 4096u - k;\n"
        "            float ar = sm_re[k], ai = sm_im[k];\n"
        "            float br = sm_re[km], bi = sm_im[km];\n"
        "            float zer = 0.5f * (ar + br), zei = 0.5f * (ai - bi);\n"
        "            float zor = 0.5f * (ai + bi), zoi = 0.5f * (br - ar);\n"
        "            float wi, wr;\n"
        "            mcmc_sincos_2pi(float(k) * (1.0f / 8192.0f), wi, wr);\n"
        "            float xr = zer + fma(wr, zor, wi * zoi);\n"
        "            float xi = zei + fma(wr, zoi, -wi * zor);\n"
        "            atomic_fetch_add_explicit(&qsum[qb + k], fma(xr, xr, xi * xi), memory_order_relaxed);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        // Pass 2 for L_fft == 8192: inverse R2C 4096-complex IFFT in 32 KiB TG SRAM!
        "kernel void mcmc_diag_pass2_8k_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device const float *chain_mv [[buffer(1)]],\n"
        "    device const float *qsum [[buffer(2)]],\n"
        "    device const uint *dim_nf [[buffer(3)]],\n"
        "    device float *rhat_out [[buffer(4)]],\n"
        "    device float *ess_out [[buffer(5)]],\n"
        "    device float *mean_out [[buffer(6)]],\n"
        "    device float *var_out [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_re[4096];\n"
        "    threadgroup float sm_im[4096];\n"
        "    uint d_loc = tgid;\n"
        "    if (d_loc >= P.d_count) return;\n"
        "    uint d = P.d_start + d_loc;\n"
        "    uint C = P.n_chains;\n"
        "    uint M = 2u * C;\n"
        "    uint N = P.half_n;\n"
        "    bool has_mean = (P.dflags & 1u) != 0u;\n"
        "    bool has_var = (P.dflags & 2u) != 0u;\n"
        "    if (dim_nf[d_loc] != 0u) {\n"
        "        if (lid == 0u) {\n"
        "            rhat_out[d] = NAN; ess_out[d] = NAN;\n"
        "            if (has_mean) mean_out[d] = NAN;\n"
        "            if (has_var) var_out[d] = NAN;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    ulong qb = ulong(d_loc) * 4097ul;\n"
        "    for (uint k = lid; k < 4096u; k += 256u) {\n"
        "        float pa = qsum[qb + k];\n"
        "        float pb = qsum[qb + (4096u - k)];\n"
        "        float wi, wr;\n"
        "        mcmc_sincos_2pi(float(k) * (1.0f / 8192.0f), wi, wr);\n"
        "        float diff = pa - pb;\n"
        "        sm_re[k] = 0.5f * (pa + pb) - 0.5f * wi * diff;\n"
        "        sm_im[k] = 0.5f * wr * diff;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_complex(sm_re, sm_im, 4096u, true, lid);\n"
        "    if (lid == 0u) {\n"
        "        ulong mvb = ulong(d_loc) * ulong(C) * 4ul;\n"
        "        float2 gm_s = float2(0.0f, 0.0f);\n"
        "        float2 w_s = float2(0.0f, 0.0f);\n"
        "        for (uint c = 0u; c < C; c++) {\n"
        "            gm_s = dd_add(gm_s, chain_mv[mvb + ulong(c) * 4ul + 0ul]);\n"
        "            w_s = dd_add(w_s, chain_mv[mvb + ulong(c) * 4ul + 1ul]);\n"
        "            gm_s = dd_add(gm_s, chain_mv[mvb + ulong(c) * 4ul + 2ul]);\n"
        "            w_s = dd_add(w_s, chain_mv[mvb + ulong(c) * 4ul + 3ul]);\n"
        "        }\n"
        "        float inv_m = 1.0f / float(M);\n"
        "        float gm = (gm_s.x + gm_s.y) * inv_m;\n"
        "        float W = (w_s.x + w_s.y) * inv_m;\n"
        "        float2 b_s = float2(0.0f, 0.0f);\n"
        "        for (uint c = 0u; c < C; c++) {\n"
        "            float d0 = chain_mv[mvb + ulong(c) * 4ul + 0ul] - gm;\n"
        "            float d1 = chain_mv[mvb + ulong(c) * 4ul + 2ul] - gm;\n"
        "            b_s = dd_add(b_s, d0 * d0);\n"
        "            b_s = dd_add(b_s, d1 * d1);\n"
        "        }\n"
        "        float B = (float(N) / float(M - 1u)) * (b_s.x + b_s.y);\n"
        "        float var_plus = (float(N - 1u) / float(N)) * W + B / float(N);\n"
        "        if (has_mean) mean_out[d] = gm;\n"
        "        if (has_var) var_out[d] = var_plus;\n"
        "        float rhat = 1.0f, ess = 0.0f;\n"
        "        if (W > 0.0f && var_plus > 0.0f) {\n"
        "            rhat = precise::sqrt(var_plus / W);\n"
        "            float inv_scale = 1.0f / (4096.0f * float(M) * float(N - 1u));\n"
        "            uint max_p = N >> 1u;\n"
        "            float2 sum_p = float2(0.0f, 0.0f);\n"
        "            uint acc_p = 0u;\n"
        "            float rho1 = 0.0f;\n"
        "            for (uint k = 0u; k < max_p; k++) {\n"
        "                float ac0 = (k == 0u) ? W : (sm_re[k] * inv_scale);\n"
        "                float ac1 = sm_im[k] * inv_scale;\n"
        "                float r0 = 1.0f - (W - ac0) / var_plus;\n"
        "                float r1 = 1.0f - (W - ac1) / var_plus;\n"
        "                if (k == 0u) rho1 = r1;\n"
        "                float pk = r0 + r1;\n"
        "                if (pk <= 0.0f) break;\n"
        "                sum_p = dd_add(sum_p, pk);\n"
        "                acc_p++;\n"
        "            }\n"
        "            float tau = (acc_p > 0u) ? (-1.0f + 2.0f * (sum_p.x + sum_p.y))\n"
        "                                     : (1.0f + 2.0f * rho1);\n"
        "            if (tau < 1e-6f) tau = 1e-6f;\n"
        "            ess = (float(M) * float(N)) / tau;\n"
        "        } else if (W == 0.0f && B > 0.0f) {\n"
        "            rhat = INFINITY; ess = 0.0f;\n"
        "        }\n"
        "        rhat_out[d] = rhat;\n"
        "        ess_out[d] = ess;\n"
        "    }\n"
        "}\n"
        "\n"
        // General global-memory radix-2 FFT diagnostics for L_fft > 8192.
        "kernel void mcmc_diag_big_prep_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device const float *draws [[buffer(1)]],\n"
        "    device float *chain_mv [[buffer(2)]],\n"
        "    device float2 *fft_buf [[buffer(3)]],\n"
        "    device atomic<uint> *dim_nf [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 rd0[256], rd1[256];\n"
        "    uint d_loc = tgid.x; uint c = tgid.y;\n"
        "    if (d_loc >= P.d_count || c >= P.n_chains) return;\n"
        "    uint d = P.d_start + d_loc;\n"
        "    uint S = P.n_draws, D = P.dim, N = P.half_n, L = P.fft_len;\n"
        "    uint h1_off = S - N;\n"
        "    ulong c_base = ulong(c) * ulong(S) * ulong(D) + ulong(d);\n"
        "    float2 s0 = float2(0.0f, 0.0f), s1 = float2(0.0f, 0.0f);\n"
        "    uint nf = 0u;\n"
        "    for (uint n = lid; n < N; n += 256u) {\n"
        "        float v0 = draws[c_base + ulong(n) * ulong(D)];\n"
        "        float v1 = draws[c_base + ulong(h1_off + n) * ulong(D)];\n"
        "        if (!isfinite(v0) || !isfinite(v1)) nf = 1u;\n"
        "        s0 = dd_add(s0, v0); s1 = dd_add(s1, v1);\n"
        "    }\n"
        "    if (nf != 0u) atomic_fetch_or_explicit(&dim_nf[d_loc], 1u, memory_order_relaxed);\n"
        "    rd0[lid] = s0; rd1[lid] = s1;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) {\n"
        "            rd0[lid] = dd_add2(rd0[lid], rd0[lid + st]);\n"
        "            rd1[lid] = dd_add2(rd1[lid], rd1[lid + st]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float m0 = (rd0[0].x + rd0[0].y) / float(N);\n"
        "    float m1 = (rd1[0].x + rd1[0].y) / float(N);\n"
        "    ulong fb = (ulong(d_loc) * ulong(P.n_chains) + ulong(c)) * ulong(L);\n"
        "    uint log2_l = (L != 0u) ? ctz(L) : 0u;\n"
        "    uint shift = 32u - log2_l;\n"
        "    float2 ss0 = float2(0.0f, 0.0f), ss1 = float2(0.0f, 0.0f);\n"
        "    for (uint n = lid; n < L; n += 256u) {\n"
        "        float x0 = 0.0f, x1 = 0.0f;\n"
        "        if (n < N) {\n"
        "            x0 = draws[c_base + ulong(n) * ulong(D)] - m0;\n"
        "            x1 = draws[c_base + ulong(h1_off + n) * ulong(D)] - m1;\n"
        "            ss0 = dd_add(ss0, x0 * x0);\n"
        "            ss1 = dd_add(ss1, x1 * x1);\n"
        "        }\n"
        "        uint rev = reverse_bits(n) >> shift;\n"
        "        fft_buf[fb + rev] = float2(x0, x1);\n"
        "    }\n"
        "    rd0[lid] = ss0; rd1[lid] = ss1;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) {\n"
        "            rd0[lid] = dd_add2(rd0[lid], rd0[lid + st]);\n"
        "            rd1[lid] = dd_add2(rd1[lid], rd1[lid + st]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        ulong mv_b = (ulong(d_loc) * ulong(P.n_chains) + ulong(c)) * 4ul;\n"
        "        chain_mv[mv_b + 0ul] = m0;\n"
        "        chain_mv[mv_b + 1ul] = (rd0[0].x + rd0[0].y) / float(N - 1u);\n"
        "        chain_mv[mv_b + 2ul] = m1;\n"
        "        chain_mv[mv_b + 3ul] = (rd1[0].x + rd1[0].y) / float(N - 1u);\n"
        "    }\n"
        "}\n"
        "kernel void mcmc_diag_big_stage_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device float2 *fft_buf [[buffer(1)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint L = P.fft_len;\n"
        "    uint half_l = L >> 1u;\n"
        "    uint b = gid.x;\n"
        "    uint batch = gid.y;\n"
        "    if (b >= half_l) return;\n"
        "    uint m = P.stage_m;\n"
        "    uint half_m = m >> 1u;\n"
        "    uint grp = b / half_m;\n"
        "    uint j = b - grp * half_m;\n"
        "    ulong base = ulong(batch) * ulong(L);\n"
        "    ulong i0 = base + ulong(grp * m + j);\n"
        "    ulong i1 = i0 + ulong(half_m);\n"
        "    float s, c;\n"
        "    mcmc_sincos_2pi(float(j) / float(m), s, c);\n"
        "    float wr = c, wi = (P.inv_flag != 0u) ? s : -s;\n"
        "    float2 u = fft_buf[i0]; float2 v = fft_buf[i1];\n"
        "    float2 t = float2(fma(wr, v.x, -wi * v.y), fma(wr, v.y, wi * v.x));\n"
        "    fft_buf[i0] = u + t;\n"
        "    fft_buf[i1] = u - t;\n"
        "}\n"
        "kernel void mcmc_diag_big_sym_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device const float2 *fft_in [[buffer(1)]],\n"
        "    device float2 *fft_out [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint L = P.fft_len;\n"
        "    uint k = gid.x; uint d_loc = gid.y;\n"
        "    if (k >= L || d_loc >= P.d_count) return;\n"
        "    uint km = (L - k) & (L - 1u);\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint c = 0u; c < P.n_chains; c++) {\n"
        "        ulong fb = (ulong(d_loc) * ulong(P.n_chains) + ulong(c)) * ulong(L);\n"
        "        float2 a = fft_in[fb + k];\n"
        "        float2 b = fft_in[fb + km];\n"
        "        float p = 0.5f * (fma(a.x, a.x, a.y * a.y) + fma(b.x, b.x, b.y * b.y));\n"
        "        acc = dd_add(acc, p);\n"
        "    }\n"
        "    uint log2_l = (L != 0u) ? ctz(L) : 0u;\n"
        "    uint rev = reverse_bits(k) >> (32u - log2_l);\n"
        "    fft_out[ulong(d_loc) * ulong(L) + rev] = float2(acc.x + acc.y, 0.0f);\n"
        "}\n"
        "kernel void mcmc_diag_big_finish_f32(\n"
        "    constant DiagP &P [[buffer(0)]],\n"
        "    device const float *chain_mv [[buffer(1)]],\n"
        "    device const float2 *ifft_buf [[buffer(2)]],\n"
        "    device const uint *dim_nf [[buffer(3)]],\n"
        "    device float *rhat_out [[buffer(4)]],\n"
        "    device float *ess_out [[buffer(5)]],\n"
        "    device float *mean_out [[buffer(6)]],\n"
        "    device float *var_out [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint d_loc = gid;\n"
        "    if (d_loc >= P.d_count) return;\n"
        "    uint d = P.d_start + d_loc;\n"
        "    uint C = P.n_chains, M = 2u * C, N = P.half_n, L = P.fft_len;\n"
        "    bool has_mean = (P.dflags & 1u) != 0u;\n"
        "    bool has_var = (P.dflags & 2u) != 0u;\n"
        "    if (dim_nf[d_loc] != 0u) {\n"
        "        rhat_out[d] = NAN; ess_out[d] = NAN;\n"
        "        if (has_mean) mean_out[d] = NAN;\n"
        "        if (has_var) var_out[d] = NAN;\n"
        "        return;\n"
        "    }\n"
        "    ulong mvb = ulong(d_loc) * ulong(C) * 4ul;\n"
        "    float2 gm_s = float2(0.0f, 0.0f), w_s = float2(0.0f, 0.0f);\n"
        "    for (uint c = 0u; c < C; c++) {\n"
        "        gm_s = dd_add(gm_s, chain_mv[mvb + ulong(c) * 4ul + 0ul]);\n"
        "        w_s = dd_add(w_s, chain_mv[mvb + ulong(c) * 4ul + 1ul]);\n"
        "        gm_s = dd_add(gm_s, chain_mv[mvb + ulong(c) * 4ul + 2ul]);\n"
        "        w_s = dd_add(w_s, chain_mv[mvb + ulong(c) * 4ul + 3ul]);\n"
        "    }\n"
        "    float gm = (gm_s.x + gm_s.y) / float(M);\n"
        "    float W = (w_s.x + w_s.y) / float(M);\n"
        "    float2 b_s = float2(0.0f, 0.0f);\n"
        "    for (uint c = 0u; c < C; c++) {\n"
        "        float d0 = chain_mv[mvb + ulong(c) * 4ul + 0ul] - gm;\n"
        "        float d1 = chain_mv[mvb + ulong(c) * 4ul + 2ul] - gm;\n"
        "        b_s = dd_add(b_s, d0 * d0); b_s = dd_add(b_s, d1 * d1);\n"
        "    }\n"
        "    float B = (float(N) / float(M - 1u)) * (b_s.x + b_s.y);\n"
        "    float var_plus = (float(N - 1u) / float(N)) * W + B / float(N);\n"
        "    if (has_mean) mean_out[d] = gm;\n"
        "    if (has_var) var_out[d] = var_plus;\n"
        "    float rhat = 1.0f, ess = 0.0f;\n"
        "    if (W > 0.0f && var_plus > 0.0f) {\n"
        "        rhat = precise::sqrt(var_plus / W);\n"
        "        float inv_scale = 1.0f / (float(L) * float(M) * float(N - 1u));\n"
        "        ulong ib = ulong(d_loc) * ulong(L);\n"
        "        uint max_p = N >> 1u;\n"
        "        float2 sum_p = float2(0.0f, 0.0f);\n"
        "        uint acc_p = 0u; float rho1 = 0.0f;\n"
        "        for (uint k = 0u; k < max_p; k++) {\n"
        "            uint l0 = k << 1u; uint l1 = l0 + 1u;\n"
        "            float ac0 = (l0 == 0u) ? W : (ifft_buf[ib + l0].x * inv_scale);\n"
        "            float ac1 = ifft_buf[ib + l1].x * inv_scale;\n"
        "            float r0 = 1.0f - (W - ac0) / var_plus;\n"
        "            float r1 = 1.0f - (W - ac1) / var_plus;\n"
        "            if (k == 0u) rho1 = r1;\n"
        "            float pk = r0 + r1;\n"
        "            if (pk <= 0.0f) break;\n"
        "            sum_p = dd_add(sum_p, pk); acc_p++;\n"
        "        }\n"
        "        float tau = (acc_p > 0u) ? (-1.0f + 2.0f * (sum_p.x + sum_p.y))\n"
        "                                 : (1.0f + 2.0f * rho1);\n"
        "        if (tau < 1e-6f) tau = 1e-6f;\n"
        "        ess = (float(M) * float(N)) / tau;\n"
        "    } else if (W == 0.0f && B > 0.0f) {\n"
        "        rhat = INFINITY; ess = 0.0f;\n"
        "    }\n"
        "    rhat_out[d] = rhat; ess_out[d] = ess;\n"
        "}\n"
        "kernel void mcmc_diag_summary_u32(\n"
        "    device const float *rhat [[buffer(0)]],\n"
        "    device const float *ess [[buffer(1)]],\n"
        "    device uint *summary_out [[buffer(2)]],\n"
        "    constant uint2 &dc [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint s0[256], s1[256], s2[256];\n"
        "    uint D = dc.x;\n"
        "    float min_ess_thresh = float(dc.y) * 100.0f;\n"
        "    uint a0 = 0u, a1 = 0u, a2 = 0u;\n"
        "    for (uint i = lid; i < D; i += 256u) {\n"
        "        float rh = rhat[i], es = ess[i];\n"
        "        if (!isfinite(rh) || !isfinite(es)) a0++;\n"
        "        else {\n"
        "            if (rh > 1.05f) a1++;\n"
        "            if (es < min_ess_thresh) a2++;\n"
        "        }\n"
        "    }\n"
        "    s0[lid] = a0; s1[lid] = a1; s2[lid] = a2;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) {\n"
        "            s0[lid] += s0[lid + st]; s1[lid] += s1[lid + st]; s2[lid] += s2[lid + st];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        summary_out[0] = s0[0];\n"
        "        summary_out[1] = s1[0];\n"
        "        summary_out[2] = s2[0];\n"
        "        summary_out[3] = (s0[0] != 0u) ? 2u : ((s1[0] == 0u) ? 1u : 0u);\n"
        "    }\n"
        "}\n"
    ];
    return src;
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Compute Pipelines (ARC-Clean Error Recovery)
// ---------------------------------------------------------------------------

typedef struct mcmc_gemm_pso_node {
    bm_gemm_tile tile;
    unsigned variant;
    id<MTLComputePipelineState> pso;
    struct mcmc_gemm_pso_node *next;
} mcmc_gemm_pso_node;

typedef struct mcmc_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_f32;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> hmc_mvn64_sg;
    id<MTLComputePipelineState> hmc_mvn128_sg;
    id<MTLComputePipelineState> logreg_flash64;
    id<MTLComputePipelineState> logreg_flash128;
    id<MTLComputePipelineState> logreg_reduce_u;
    id<MTLComputePipelineState> logreg_x_tr;
    id<MTLComputePipelineState> logreg_act_inplace;
    id<MTLComputePipelineState> logreg_add_prior;
    id<MTLComputePipelineState> logreg_prior_lf;
    id<MTLComputePipelineState> hmc_batch_prep;
    id<MTLComputePipelineState> hmc_batch_draw_start;
    id<MTLComputePipelineState> hmc_batch_lf_step;
    id<MTLComputePipelineState> hmc_batch_mh;
    id<MTLComputePipelineState> hmc_generic;
    id<MTLComputePipelineState> hmc_summary;
    id<MTLComputePipelineState> nuts_gen;
    id<MTLComputePipelineState> nuts_reg;
    id<MTLComputePipelineState> nuts_summary;
    id<MTLComputePipelineState> svgd_eval;
    id<MTLComputePipelineState> svgd_eval_mvn;
    id<MTLComputePipelineState> svgd_med_d2;
    id<MTLComputePipelineState> svgd_h_mean;
    id<MTLComputePipelineState> svgd_prep_xv;
    id<MTLComputePipelineState> svgd_flash64;
    id<MTLComputePipelineState> svgd_flash128;
    id<MTLComputePipelineState> svgd_generic;
    id<MTLComputePipelineState> svgd_summary;
    id<MTLComputePipelineState> pt_ladders;
    id<MTLComputePipelineState> pt_fused;
    id<MTLComputePipelineState> pt_gen_init;
    id<MTLComputePipelineState> pt_gen_step;
    id<MTLComputePipelineState> pt_gen_swap;
    id<MTLComputePipelineState> pt_gen_cold;
    id<MTLComputePipelineState> pt_gen_finish;
    id<MTLComputePipelineState> pt_summary;
    id<MTLComputePipelineState> diag_transpose;
    id<MTLComputePipelineState> diag_p1_4k;
    id<MTLComputePipelineState> diag_p2_4k;
    id<MTLComputePipelineState> diag_p1_8k;
    id<MTLComputePipelineState> diag_p2_8k;
    id<MTLComputePipelineState> diag_big_prep;
    id<MTLComputePipelineState> diag_big_stage;
    id<MTLComputePipelineState> diag_big_sym;
    id<MTLComputePipelineState> diag_big_finish;
    id<MTLComputePipelineState> diag_summary;
    id<MTLComputePipelineState> gemm_small_f32;
    id<MTLComputePipelineState> gemm_reduce_f32;
    mcmc_gemm_pso_node *gemm_psos;
    struct mcmc_gpu_cache *next;
} mcmc_gpu_cache;

static pthread_mutex_t g_mcmc_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static mcmc_gpu_cache *g_mcmc_cache_head = NULL;

static void clear_mcmc_cache(mcmc_gpu_cache *n)
{
    if (n == NULL) return;
    n->dev = nil;
    n->lib = nil;
    n->ro_dummy = nil;
    n->zero_f32 = nil;
    n->zero_u32 = nil;
    n->hmc_mvn64_sg = nil;
    n->hmc_mvn128_sg = nil;
    n->logreg_flash64 = nil;
    n->logreg_flash128 = nil;
    n->logreg_reduce_u = nil;
    n->logreg_x_tr = nil;
    n->logreg_act_inplace = nil;
    n->logreg_add_prior = nil;
    n->logreg_prior_lf = nil;
    n->hmc_batch_prep = nil;
    n->hmc_batch_draw_start = nil;
    n->hmc_batch_lf_step = nil;
    n->hmc_batch_mh = nil;
    n->hmc_generic = nil;
    n->hmc_summary = nil;
    n->nuts_gen = nil;
    n->nuts_reg = nil;
    n->nuts_summary = nil;
    n->svgd_eval = nil;
    n->svgd_eval_mvn = nil;
    n->svgd_med_d2 = nil;
    n->svgd_h_mean = nil;
    n->svgd_prep_xv = nil;
    n->svgd_flash64 = nil;
    n->svgd_flash128 = nil;
    n->svgd_generic = nil;
    n->svgd_summary = nil;
    n->pt_ladders = nil;
    n->pt_fused = nil;
    n->pt_gen_init = nil;
    n->pt_gen_step = nil;
    n->pt_gen_swap = nil;
    n->pt_gen_cold = nil;
    n->pt_gen_finish = nil;
    n->pt_summary = nil;
    n->diag_transpose = nil;
    n->diag_p1_4k = nil;
    n->diag_p2_4k = nil;
    n->diag_p1_8k = nil;
    n->diag_p2_8k = nil;
    n->diag_big_prep = nil;
    n->diag_big_stage = nil;
    n->diag_big_sym = nil;
    n->diag_big_finish = nil;
    n->diag_summary = nil;
    n->gemm_small_f32 = nil;
    n->gemm_reduce_f32 = nil;
    mcmc_gemm_pso_node *gp = n->gemm_psos;
    n->gemm_psos = NULL;
    while (gp != NULL) {
        mcmc_gemm_pso_node *nxt = gp->next;
        gp->pso = nil;
        free(gp);
        gp = nxt;
    }
}

static int get_mcmc_gemm_plan_psos(
    mcmc_gpu_cache *cache, const bm_gemm_plan *plan,
    id<MTLComputePipelineState> __strong *psos_out,
    id<MTLComputePipelineState> __strong *reduce_out)
{
    if (cache == NULL || plan == NULL || plan->pass_count == 0u ||
        plan->pass_count > BM_GEMM_PASS_MAX) {
        return 0;
    }
    char gmsg[256];
    pthread_mutex_lock(&g_mcmc_cache_lock);
    if (plan->small) {
        if (cache->gemm_small_f32 == nil) {
            gmsg[0] = '\0';
            cache->gemm_small_f32 =
                bm_gemm_small_pipeline(cache->dev, gmsg, sizeof gmsg);
        }
        if (cache->gemm_small_f32 == nil) {
            pthread_mutex_unlock(&g_mcmc_cache_lock);
            return 0;
        }
        psos_out[0] = cache->gemm_small_f32;
    } else {
        for (uint32_t p = 0u; p < plan->pass_count; p++) {
            const bm_gemm_tile *tile = &plan->passes[p].tile;
            const unsigned variant =
                bm_gemm_pass_variant(plan, &plan->passes[p]);
            id<MTLComputePipelineState> found = nil;
            for (mcmc_gemm_pso_node *nd = cache->gemm_psos; nd != NULL;
                 nd = nd->next) {
                if (nd->variant == variant &&
                    memcmp(&nd->tile, tile, sizeof(bm_gemm_tile)) == 0) {
                    found = nd->pso;
                    break;
                }
            }
            if (found == nil) {
                gmsg[0] = '\0';
                found = bm_gemm_pipeline(cache->dev, tile, 4u, variant, gmsg,
                                         sizeof gmsg);
                if (found == nil) {
                    pthread_mutex_unlock(&g_mcmc_cache_lock);
                    return 0;
                }
                mcmc_gemm_pso_node *nd = (mcmc_gemm_pso_node *)calloc(
                    1u, sizeof(mcmc_gemm_pso_node));
                if (nd != NULL) {
                    nd->tile = *tile;
                    nd->variant = variant;
                    nd->pso = found;
                    nd->next = cache->gemm_psos;
                    cache->gemm_psos = nd;
                }
            }
            psos_out[p] = found;
        }
    }
    if (plan->splits > 1u) {
        if (cache->gemm_reduce_f32 == nil) {
            gmsg[0] = '\0';
            cache->gemm_reduce_f32 =
                bm_gemm_reduce_pipeline(cache->dev, 4u, gmsg, sizeof gmsg);
        }
        if (cache->gemm_reduce_f32 == nil) {
            pthread_mutex_unlock(&g_mcmc_cache_lock);
            return 0;
        }
        *reduce_out = cache->gemm_reduce_f32;
    } else {
        *reduce_out = nil;
    }
    pthread_mutex_unlock(&g_mcmc_cache_lock);
    return 1;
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

static mcmc_gpu_cache *get_mcmc_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_mcmc_cache_lock);
    for (mcmc_gpu_cache *c = g_mcmc_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_mcmc_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:mcmc_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_mcmc_cache_lock);
        return NULL;
    }
    mcmc_gpu_cache *n = (mcmc_gpu_cache *)calloc(1u, sizeof(mcmc_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating MCMC GPU cache");
        pthread_mutex_unlock(&g_mcmc_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) {
        memset(n->ro_dummy.contents, 0, 256u);
    }
    n->zero_f32 = make_pso(dev, lib, @"mcmc_zero_f32", msg, msz);
    n->zero_u32 = make_pso(dev, lib, @"mcmc_zero_u32", msg, msz);
    n->hmc_mvn64_sg = make_pso(dev, lib, @"mcmc_hmc_mvn64_sg_f32", msg, msz);
    n->hmc_mvn128_sg = make_pso(dev, lib, @"mcmc_hmc_mvn128_sg_f32", msg, msz);
    n->logreg_flash64 =
        make_pso(dev, lib, @"mcmc_logreg_flash64_f32", msg, msz);
    n->logreg_flash128 =
        make_pso(dev, lib, @"mcmc_logreg_flash128_f32", msg, msz);
    n->logreg_reduce_u =
        make_pso(dev, lib, @"mcmc_logreg_reduce_u_f32", msg, msz);
    n->logreg_x_tr =
        make_pso(dev, lib, @"mcmc_logreg_transpose_x_f32", msg, msz);
    n->logreg_act_inplace =
        make_pso(dev, lib, @"mcmc_logreg_act_inplace_f32", msg, msz);
    n->logreg_add_prior =
        make_pso(dev, lib, @"mcmc_logreg_add_prior_f32", msg, msz);
    n->logreg_prior_lf =
        make_pso(dev, lib, @"mcmc_logreg_prior_lf_f32", msg, msz);
    n->hmc_batch_prep =
        make_pso(dev, lib, @"mcmc_hmc_batch_prep_f32", msg, msz);
    n->hmc_batch_draw_start =
        make_pso(dev, lib, @"mcmc_hmc_batch_draw_start_f32", msg, msz);
    n->hmc_batch_lf_step =
        make_pso(dev, lib, @"mcmc_hmc_batch_lf_step_f32", msg, msz);
    n->hmc_batch_mh = make_pso(dev, lib, @"mcmc_hmc_batch_mh_f32", msg, msz);
    n->hmc_generic = make_pso(dev, lib, @"mcmc_hmc_generic_f32", msg, msz);
    n->hmc_summary = make_pso(dev, lib, @"mcmc_hmc_summary_f32", msg, msz);
    n->nuts_gen = make_pso(dev, lib, @"mcmc_nuts_gen_f32", msg, msz);
    n->nuts_reg = make_pso(dev, lib, @"mcmc_nuts_reg_f32", msg, msz);
    n->nuts_summary = make_pso(dev, lib, @"mcmc_nuts_summary_f32", msg, msz);
    n->svgd_eval = make_pso(dev, lib, @"mcmc_svgd_eval_f32", msg, msz);
    n->svgd_eval_mvn = make_pso(dev, lib, @"mcmc_svgd_eval_mvn_f32", msg, msz);
    n->svgd_med_d2 = make_pso(dev, lib, @"mcmc_svgd_med_d2_f32", msg, msz);
    n->svgd_h_mean = make_pso(dev, lib, @"mcmc_svgd_h_and_mean_f32", msg, msz);
    n->svgd_prep_xv = make_pso(dev, lib, @"mcmc_svgd_prep_xv_f32", msg, msz);
    n->svgd_flash64 = make_pso(dev, lib, @"mcmc_svgd_flash64_f32", msg, msz);
    n->svgd_flash128 = make_pso(dev, lib, @"mcmc_svgd_flash128_f32", msg, msz);
    n->svgd_generic = make_pso(dev, lib, @"mcmc_svgd_generic_f32", msg, msz);
    n->svgd_summary = make_pso(dev, lib, @"mcmc_svgd_summary_f32", msg, msz);
    n->pt_ladders =
        make_pso(dev, lib, @"mcmc_pt_build_ladders_f32", msg, msz);
    n->pt_fused = make_pso(dev, lib, @"mcmc_pt_mala_fused_f32", msg, msz);
    n->pt_gen_init = make_pso(dev, lib, @"mcmc_pt_gen_init_f32", msg, msz);
    n->pt_gen_step = make_pso(dev, lib, @"mcmc_pt_gen_step_f32", msg, msz);
    n->pt_gen_swap = make_pso(dev, lib, @"mcmc_pt_gen_swap_f32", msg, msz);
    n->pt_gen_cold =
        make_pso(dev, lib, @"mcmc_pt_gen_record_cold_f32", msg, msz);
    n->pt_gen_finish = make_pso(dev, lib, @"mcmc_pt_gen_finish_f32", msg, msz);
    n->pt_summary = make_pso(dev, lib, @"mcmc_pt_summary_f32", msg, msz);
    n->diag_transpose =
        make_pso(dev, lib, @"mcmc_diag_transpose_f32", msg, msz);
    n->diag_p1_4k = make_pso(dev, lib, @"mcmc_diag_pass1_4k_f32", msg, msz);
    n->diag_p2_4k = make_pso(dev, lib, @"mcmc_diag_pass2_4k_f32", msg, msz);
    n->diag_p1_8k = make_pso(dev, lib, @"mcmc_diag_pass1_8k_f32", msg, msz);
    n->diag_p2_8k = make_pso(dev, lib, @"mcmc_diag_pass2_8k_f32", msg, msz);
    n->diag_big_prep = make_pso(dev, lib, @"mcmc_diag_big_prep_f32", msg, msz);
    n->diag_big_stage =
        make_pso(dev, lib, @"mcmc_diag_big_stage_f32", msg, msz);
    n->diag_big_sym = make_pso(dev, lib, @"mcmc_diag_big_sym_f32", msg, msz);
    n->diag_big_finish =
        make_pso(dev, lib, @"mcmc_diag_big_finish_f32", msg, msz);
    n->diag_summary = make_pso(dev, lib, @"mcmc_diag_summary_u32", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->zero_f32 != nil && n->zero_u32 != nil &&
         n->hmc_mvn64_sg != nil && n->hmc_mvn128_sg != nil &&
         n->logreg_flash64 != nil && n->logreg_flash128 != nil &&
         n->logreg_reduce_u != nil && n->logreg_x_tr != nil &&
         n->logreg_act_inplace != nil && n->logreg_add_prior != nil &&
         n->logreg_prior_lf != nil && n->hmc_batch_prep != nil &&
         n->hmc_batch_draw_start != nil && n->hmc_batch_lf_step != nil &&
         n->hmc_batch_mh != nil && n->hmc_generic != nil &&
         n->hmc_summary != nil && n->nuts_gen != nil && n->nuts_reg != nil &&
         n->nuts_summary != nil && n->svgd_eval != nil &&
         n->svgd_eval_mvn != nil && n->svgd_med_d2 != nil &&
         n->svgd_h_mean != nil && n->svgd_prep_xv != nil &&
         n->svgd_flash64 != nil && n->svgd_flash128 != nil &&
         n->svgd_generic != nil && n->svgd_summary != nil &&
         n->pt_ladders != nil && n->pt_fused != nil &&
         n->pt_gen_init != nil && n->pt_gen_step != nil &&
         n->pt_gen_swap != nil && n->pt_gen_cold != nil &&
         n->pt_gen_finish != nil && n->pt_summary != nil &&
         n->diag_transpose != nil && n->diag_p1_4k != nil &&
         n->diag_p2_4k != nil && n->diag_p1_8k != nil && n->diag_p2_8k != nil &&
         n->diag_big_prep != nil && n->diag_big_stage != nil &&
         n->diag_big_sym != nil && n->diag_big_finish != nil &&
         n->diag_summary != nil);
    if (!ok) {
        clear_mcmc_cache(n);
        free(n);
        pthread_mutex_unlock(&g_mcmc_cache_lock);
        return NULL;
    }
    n->next = g_mcmc_cache_head;
    g_mcmc_cache_head = n;
    pthread_mutex_unlock(&g_mcmc_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    MCMC_SC_PRIV_0 = 0,
    MCMC_SC_PRIV_1 = 1,
    MCMC_SC_PRIV_2 = 2,
    MCMC_SC_PRIV_3 = 3,
    MCMC_SC_PRIV_4 = 4,
    MCMC_SC_PRIV_5 = 5,
    MCMC_SC_PRIV_6 = 6,
    MCMC_SC_PRIV_7 = 7,
    MCMC_SC_PRIV_8 = 8,
    MCMC_SC_PRIV_9 = 9,
    MCMC_SC_PRIV_10 = 10,
    MCMC_SC_PRIV_11 = 11,
    MCMC_SC_PRIV_12 = 12,
    MCMC_SC_PRIV_COUNT = 13
};

enum {
    MCMC_SC_SH_STAT = 0,
    MCMC_SC_SH_META = 1,
    MCMC_SC_SH_EXTRA = 2,
    MCMC_SC_SH_COUNT = 3
};

@interface BmMcmcScratch : NSObject {
  @public
    id<MTLBuffer> _priv[MCMC_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[MCMC_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmMcmcScratch
- (void)dealloc
{
    for (int i = 0; i < MCMC_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < MCMC_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmMcmcScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmMcmcScratch *sc, id<MTLDevice> dev, int slot,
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

@interface BmMcmcScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmMcmcScratch *> *_slots;
}
- (BmMcmcScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmMcmcScratch *)sc;
@end

@implementation BmMcmcScratchPool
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
- (BmMcmcScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmMcmcScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmMcmcScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmMcmcScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmMcmcScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine Handle, Sync, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    MCMC_OP_HMC = 0,
    MCMC_OP_NUTS = 1,
    MCMC_OP_SVGD = 2,
    MCMC_OP_PT = 3,
    MCMC_OP_DIAG = 4,
    MCMC_OP_COUNT = 5
};

typedef struct mcmc_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t recal_done;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    // Whole-input wall time of each route, and of the last split, kept as the
    // better of the samples taken. These, not the per-item rates, decide the
    // fraction: a route whose whole run is slower than another route's cannot
    // win whatever its per-item rate says.
    double cpu_alone_ns;
    double gpu_alone_ns;
    double split_wall_ns;
    // The fraction the best split sample was taken at, and the fraction of the
    // call in flight. A kept split is placed at the fraction that measured
    // fastest rather than at a rate extrapolation.
    double split_frac;
    double probe_frac;
    // Consecutive split samples seen well above the recorded best. A best that
    // no longer reproduces is not what a split costs, and the fraction has to
    // move.
    uint32_t split_stale;
    // The last few whole-input samples of each route as they actually ran,
    // probes and committed calls alike. A route's best sample says what it can
    // do on a quiet machine, which is the wrong number to judge a split
    // against: the median of these says what the route costs under the load the
    // machine is under now.
    double cpu_live[MCMC_HETERO_LIVE_SAMPLES];
    double gpu_live[MCMC_HETERO_LIVE_SAMPLES];
    uint32_t cpu_live_n;
    uint32_t gpu_live_n;
    uint32_t cpu_live_i;
    uint32_t gpu_live_i;
} mcmc_hetero_state;

struct bm_gpu_mcmc {
    bm_mcmc_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    mcmc_gpu_cache *cache;
    BmMcmcScratch *sync_scratch;
    BmMcmcScratchPool *encode_pool;
    float user_split_frac;
    mcmc_hetero_state hetero[MCMC_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_mcmc *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + MCMC_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_mcmc *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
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
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * MCMC_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = MCMC_HETERO_RATE_WEIGHT * cur +
                (1.0 - MCMC_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > MCMC_HETERO_OH_CAP_NS) ns = MCMC_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

// One more whole-input sample of a route as it actually ran.
static void hetero_live_push(double *ring, uint32_t *n, uint32_t *at, double v)
{
    if (v <= 0.0) return;
    ring[*at] = v;
    *at = (*at + 1u) % MCMC_HETERO_LIVE_SAMPLES;
    if (*n < MCMC_HETERO_LIVE_SAMPLES) (*n)++;
}

// The median of those samples, or 0 when there are none yet. A median and not a
// mean: one call that caught the GPU, or one that caught a spinner, must not
// move the number the decision turns on.
static double hetero_live_median(const double *ring, uint32_t n)
{
    if (n == 0u) return 0.0;
    double v[MCMC_HETERO_LIVE_SAMPLES];
    for (uint32_t i = 0u; i < n; i++) {
        double x = ring[i];
        uint32_t j = i;
        while (j > 0u && v[j - 1u] > x) {
            v[j] = v[j - 1u];
            j--;
        }
        v[j] = x;
    }
    if ((n & 1u) != 0u) return v[n / 2u];
    return 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

// What a route costs now: its live median when calls have run on it, and its
// best sample while it has not.
static double hetero_arm_cost(const mcmc_hetero_state *tr, int arm)
{
    // Two samples, not one: a single call is as likely to be a quiet moment as
    // the best sample was, and a route that displaces a kept split on one lucky
    // call takes the rest of the run with it.
    if (arm == 1) {
        if (tr->cpu_live_n >= 2u) {
            const double m = hetero_live_median(tr->cpu_live, tr->cpu_live_n);
            if (m > 0.0) return m;
        }
        return tr->cpu_alone_ns;
    }
    if (tr->gpu_live_n >= 2u) {
        const double m = hetero_live_median(tr->gpu_live, tr->gpu_live_n);
        if (m > 0.0) return m;
    }
    return tr->gpu_alone_ns;
}

// The cheaper of the two whole-input routes, or 0 when neither has been
// measured. A route whose whole run is slower than this cannot help any split
// of the two.
static double hetero_best_arm_ns(const mcmc_hetero_state *tr)
{
    double best = 0.0;
    if (tr->cpu_alone_ns > 0.0) best = tr->cpu_alone_ns;
    if (tr->gpu_alone_ns > 0.0 && (best <= 0.0 || tr->gpu_alone_ns < best)) {
        best = tr->gpu_alone_ns;
    }
    return best;
}

// The split that makes the two routes finish together, from the whole-input
// times already measured. A split can only beat the faster route near the point
// where both finish at the same moment, so that is the one split worth
// measuring.
static double hetero_equal_frac(const mcmc_hetero_state *tr, double fallback)
{
    if (tr->cpu_alone_ns <= 0.0 || tr->gpu_alone_ns <= 0.0) return fallback;
    double f = tr->cpu_alone_ns / (tr->cpu_alone_ns + tr->gpu_alone_ns);
    if (f <= 0.0) return fallback;
    if (f > MCMC_HETERO_MAX_FRAC) f = MCMC_HETERO_MAX_FRAC;
    return f;
}

// The fraction the split is measured at. The balance point above assumes both
// routes cost the same per item at every share, and they do not: the CPU's
// partial-range path is slower per chain than its whole-input path, so on a
// shape where the GPU wins, a split at the balance point can cost more than the
// GPU alone. hmc 512x128x4096 is the measured case (frac 0.80 -> 12.1 ms, frac
// 0.90 -> 7.66 ms, GPU alone 8.30 ms). So probe halfway from the balance point
// toward the faster route, which is where overlap can still pay.
// The floor under the fraction has to sit below the balance point of the
// shapes that have one: on nuts 64x32x256 the CPU is 5x cheaper per chain
// than the GPU, so the balance is frac 0.16, and a floor at 0.25 pins the
// split at 16 chains and a 2.8 ms GPU tail -- more than the CPU alone, so
// the split loses and the row falls back to the CPU (measured on that row:
// 10 chains 1.80 ms, 16 chains 2.65-2.96 ms, 46 chains 8.12 ms). One chain
// in sixteen is the smallest share still worth planning.
static double hetero_split_probe_frac(const mcmc_hetero_state *tr, double from,
                                      double fallback)
{
    const double bal = hetero_equal_frac(tr, fallback);
    const double f = (bal >= 0.5) ? 0.5 * (from + 1.0) : 0.5 * from;
    if (f < MCMC_HETERO_MIN_FRAC) return MCMC_HETERO_MIN_FRAC;
    if (f > MCMC_HETERO_MAX_FRAC) return MCMC_HETERO_MAX_FRAC;
    return f;
}

// Take one whole-input sample of a split: keep the better of the samples, and
// forget a best that stops reproducing. A split's first sample of a shape is
// cold in the same way the routes' samples are, so the better one is kept; but
// a best is only useful while it still reproduces. When the machine gets
// busier, or another process takes the GPU, every later split call costs more
// than the number the decision holds, and the only other re-check is the
// 64-call window tick, which a 35-call run never reaches. After a few samples
// well above the best, that best is not what a split costs any more -- and
// neither are the two routes' bests, which were taken before the machine
// changed, so falling back to them trades a stale split for a stale route
// (nuts 64x32x256 read 1.396 under 12 spinners that way). All three records are
// dropped and the ladder re-measures both routes and one split under the load
// the machine is under now.
static void hetero_split_sample(mcmc_hetero_state *tr, double wall_ns)
{
    if (wall_ns <= 0.0 || tr->split_wall_ns <= 0.0) {
        tr->split_wall_ns = wall_ns;
        tr->split_stale = 0u;
        if (tr->probe_frac > 0.0 && tr->probe_frac < 1.0) {
            tr->split_frac = tr->probe_frac;
        }
        return;
    }
    if (wall_ns < tr->split_wall_ns) {
        tr->split_wall_ns = wall_ns;
        tr->split_stale = 0u;
        if (tr->probe_frac > 0.0 && tr->probe_frac < 1.0) {
            tr->split_frac = tr->probe_frac;
        }
        return;
    }
    if (wall_ns > tr->split_wall_ns * MCMC_HETERO_STALE_RATIO) {
        if (++tr->split_stale >= MCMC_HETERO_STALE_SAMPLES) {
            tr->split_wall_ns = 0.0;
            tr->split_frac = 0.0;
            tr->probe_frac = 0.0;
            tr->split_stale = 0u;
            tr->cpu_alone_ns = 0.0;
            tr->gpu_alone_ns = 0.0;
            tr->cpu_live_n = 0u;
            tr->gpu_live_n = 0u;
            tr->cpu_live_i = 0u;
            tr->gpu_live_i = 0u;
            tr->calls = 1u;
        }
        return;
    }
    tr->split_stale = 0u;
}

// Place the fraction from what was actually measured: the cheapest of the two
// whole-input routes and the split. A route that wins sets the fraction to
// exactly 0 or 1 so the clamp cannot pin the answer; a split within
// MCMC_HETERO_SPLIT_TOL of the winner keeps the call and the rate estimate
// places it, because overlap is worth more than the raw comparison shows.
static void hetero_decide(mcmc_hetero_state *tr)
{
    // The route is chosen, and the split is judged, on what each route costs
    // now rather than on the best sample either has ever managed. A route whose
    // best was taken in a quiet moment and whose live calls cost 40% more would
    // otherwise keep the call away from a split that is cheaper on average --
    // diag 7x500x64 read 1.09-1.29 that way.
    const double cpu_now = hetero_arm_cost(tr, 1);
    const double gpu_now = hetero_arm_cost(tr, 2);
    if (cpu_now <= 0.0 && gpu_now <= 0.0) return;
    int best_arm = 0;   // 0 = split, 1 = CPU alone, 2 = GPU alone
    if (cpu_now > 0.0 && (gpu_now <= 0.0 || cpu_now <= gpu_now)) {
        best_arm = 1;
    } else if (gpu_now > 0.0) {
        best_arm = 2;
    }
    const double now = (best_arm == 1) ? cpu_now : gpu_now;
    if (tr->split_wall_ns > 0.0 && now > 0.0 &&
        tr->split_wall_ns <= now * MCMC_HETERO_SPLIT_TOL) {
        best_arm = 0;
    }
    if (best_arm == 1) {
        tr->gpu_frac = 0.0;
        return;
    }
    if (best_arm == 2) {
        tr->gpu_frac = 1.0;
        return;
    }
    // A split is kept: place it at the fraction that measured fastest, which is
    // a measurement, not an extrapolation from two whole-input rates.
    if (tr->split_frac > 0.0 && tr->split_frac < 1.0) {
        tr->gpu_frac = tr->split_frac;
        return;
    }
    double nf = tr->gpu_frac;
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
    }
    if (nf < MCMC_HETERO_MIN_FRAC) {
        // Past the floor the estimate is dominated by the CPU, so do not park
        // at MIN_FRAC: hand the whole call to the CPU.
        tr->gpu_frac = (nf < 0.5 * MCMC_HETERO_MIN_FRAC) ? 0.0
                                                        : MCMC_HETERO_MIN_FRAC;
    } else if (nf > MCMC_HETERO_MAX_FRAC) {
        tr->gpu_frac = (nf > 0.5 * (1.0 + MCMC_HETERO_MAX_FRAC))
                           ? 1.0
                           : MCMC_HETERO_MAX_FRAC;
    } else if (fabs(nf - tr->gpu_frac) >= MCMC_HETERO_HYSTERESIS) {
        tr->gpu_frac = nf;
    }
}

static int want_hetero_cal_wait(bm_gpu_mcmc *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    mcmc_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < MCMC_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_mcmc *eng, int op, uint64_t key,
                                 double total_work, double init_frac,
                                 int *route_out, int *probe_out)
{
    // route_out: 0 = split at the returned fraction, 1 = the CPU alone,
    // 2 = the GPU alone. probe_out says whether this call is a rung of the
    // ladder, i.e. whether its whole-input time is worth recording.
    *route_out = 0;
    *probe_out = 0;
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    mcmc_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->recal_done = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
        tr->cpu_alone_ns = 0.0;
        tr->gpu_alone_ns = 0.0;
        tr->split_wall_ns = 0.0;
        tr->split_frac = 0.0;
        tr->probe_frac = 0.0;
        tr->split_stale = 0u;
        tr->cpu_live_n = 0u;
        tr->gpu_live_n = 0u;
        tr->cpu_live_i = 0u;
        tr->gpu_live_i = 0u;
    }
    if (tr->split_frac <= 0.0 && tr->gpu_frac > 0.0 && tr->gpu_frac < 1.0 &&
        tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f < MCMC_HETERO_MIN_FRAC) f = MCMC_HETERO_MIN_FRAC;
        if (f > MCMC_HETERO_MAX_FRAC) f = MCMC_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > MCMC_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    // Measure both routes and one split before trusting any of them, and keep
    // the better of two samples of each so no route is judged by its cold start:
    // the first GPU call of a shape compiles its pipeline, the first CPU call
    // spins the pool up. Call 0 is the split at the default fraction, which is
    // what the caller paid for the first call before, so the ladder does not
    // move a large shape's first call onto the slow route: hmc 512x128x4096
    // would pay the 32 ms CPU alone on call 0 instead of the 9.7 ms split.
    const uint32_t c = tr->calls++;
    // A shape whose whole CPU call is under a millisecond gets one sample per
    // route and two split samples instead of two of each: the repeats of the
    // routes go, because a cold route sample is most of the measurement at this
    // size, and the split keeps both of its samples, because the split is what
    // the decision has to be able to justify keeping. The repeats exist so a
    // cold start is not counted, but at this size the cold sample is most of the
    // measurement and the ladder itself is a large share of the run: on diag
    // 7x500x64 (0.55 ms a call) seven rungs cost 660 us a call against 554 for
    // the base's own calibration, which was the whole of that row's 7% on a
    // 35-call median, while its steady calls were already at parity (520 against
    // 518). Every route's record still improves from the calls the decision
    // makes afterwards.
    const int cheap = (tr->cpu_alone_ns > 0.0 &&
                       tr->cpu_alone_ns < MCMC_HETERO_CHEAP_NS);
    double f = tr->gpu_frac;
    if (c == 0u) {
        *probe_out = 1;
        tr->probe_frac = init_frac;
        return init_frac;
    }
    if (c == 1u) {
        *route_out = 1;
        *probe_out = 1;
        return tr->gpu_frac;
    }
    // The cheap ladder's split samples: the split is the plan that needs a
    // record before a route may displace it, so its samples are the ones worth
    // paying for when the repeats have to go.
    if (cheap && (c == 3u || c == 4u)) {
        *probe_out = 1;
        f = hetero_split_probe_frac(tr, hetero_equal_frac(tr, init_frac), init_frac);
        tr->probe_frac = f;
        return f;
    }
    if (c == 2u || (c == 3u && !cheap)) {
        *route_out = 2;
        *probe_out = 1;
        return tr->gpu_frac;
    }
    if (c == 4u && !cheap) {
        *route_out = 1;
        *probe_out = 1;
        return tr->gpu_frac;
    }
    if (c == 5u && !cheap) {
        *probe_out = 1;
        f = hetero_split_probe_frac(tr, hetero_equal_frac(tr, init_frac),
                                    init_frac);
        tr->probe_frac = f;
        return f;
    }
    if (c == 6u && !cheap) {
        // The split pays the same cold-start penalty the routes do: its first
        // run of a shape warms the CPU pool's partial-range path, so it reads
        // far worse than it settles at. Sample it twice while it is still close
        // enough to the winning route to matter.
        const double best = hetero_best_arm_ns(tr);
        if (tr->split_wall_ns > 0.0 && best > 0.0 &&
            tr->split_wall_ns < 2.0 * best) {
            *probe_out = 1;
            f = (tr->probe_frac > 0.0) ? tr->probe_frac
                                       : hetero_split_probe_frac(
                                             tr, hetero_equal_frac(tr, init_frac),
                                             init_frac);
            tr->probe_frac = f;
            return f;
        }
        if (tr->gpu_frac >= 1.0) {
            *route_out = 2;
        } else if (tr->gpu_frac <= 0.0) {
            *route_out = 1;
        } else {
            *probe_out = 1;
            f = (tr->split_frac > 0.0) ? tr->split_frac
                                       : hetero_equal_frac(tr, init_frac);
            tr->probe_frac = f;
            return f;
        }
        return tr->gpu_frac;
    }
    if ((c & (MCMC_HETERO_WINDOW - 1u)) == 0u) {
        // Re-measure the route this fraction committed to, so a machine that
        // got busier can move the fraction to the other one. A committed split
        // is re-probed one step further toward the faster route, so a split that
        // was placed by a cold sample can still move.
        *probe_out = 1;
        if (tr->gpu_frac >= 1.0) {
            *route_out = 2;
            return tr->gpu_frac;
        }
        if (tr->gpu_frac <= 0.0) {
            *route_out = 1;
            return tr->gpu_frac;
        }
        f = hetero_split_probe_frac(tr, tr->gpu_frac, init_frac);
        tr->probe_frac = f;
        return f;
    }
    if (tr->gpu_frac >= 1.0) {
        *route_out = 2;
        return tr->gpu_frac;
    }
    if (tr->gpu_frac <= 0.0) {
        *route_out = 1;
        return tr->gpu_frac;
    }
    tr->probe_frac = f;
    return f;
}

static void hetero_record(bm_gpu_mcmc *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) return;
    mcmc_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    // The split's whole-input cost, which is what the decision compares against
    // the two routes.
    if (gpu_wall_ns > 0ull) hetero_split_sample(tr, (double)gpu_wall_ns);
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            update_rate(&tr->gpu_rate, gpu_work, ge - gs);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < MCMC_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u && tr->early_streak >= 2u) {
                tr->recal = 1u;
                tr->recal_done = 1u;
                tr->early_streak = 0u;
                double nf = tr->gpu_frac + 0.06;
                if (nf > MCMC_HETERO_MAX_FRAC) nf = MCMC_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
            } else if (tr->early_streak >= 2u) {
                double nf = tr->gpu_frac + 0.03;
                if (nf > MCMC_HETERO_MAX_FRAC) nf = MCMC_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
    }
    hetero_decide(tr);
}

// Record a whole-input sample of one route. arm: 1 = the CPU alone, 2 = the GPU
// alone. Keeps the better of the samples so a route is not judged by its cold
// start, then re-places the fraction: this is what lets a route that wins move
// the fraction to exactly 0 or 1.
// arm: 1 = the CPU alone, 2 = the GPU alone. is_probe says whether this call was
// a rung of the ladder: every call on a route is a live sample of what that
// route costs now, but only a rung is allowed to move the best the route has
// managed, because a committed call is measured against a different plan.
static void hetero_record_arm(bm_gpu_mcmc *eng, int op, uint64_t key, int arm,
                              double work, double wall_ns, int is_probe)
{
    if (eng->user_split_frac > 0.0f) return;
    if (wall_ns <= 0.0) return;
    mcmc_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (arm == 1) {
        hetero_live_push(tr->cpu_live, &tr->cpu_live_n, &tr->cpu_live_i, wall_ns);
        if (is_probe != 0) {
            if (tr->cpu_alone_ns <= 0.0 || wall_ns < tr->cpu_alone_ns) {
                tr->cpu_alone_ns = wall_ns;
            }
            update_rate(&tr->cpu_rate, work, (uint64_t)wall_ns);
        }
    } else {
        hetero_live_push(tr->gpu_live, &tr->gpu_live_n, &tr->gpu_live_i, wall_ns);
        if (is_probe != 0) {
            if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns) {
                tr->gpu_alone_ns = wall_ns;
            }
            update_rate(&tr->gpu_rate, work, (uint64_t)wall_ns);
        }
    }
    hetero_decide(tr);
}

// Record the wall time of a whole split call, for the one path whose own
// record runs once per iteration (svgd): an iteration is not the call, and
// comparing an iteration against a whole-input route sample would always prefer
// the split.
static void hetero_record_split_wall(bm_gpu_mcmc *eng, int op, uint64_t key,
                                     double wall_ns)
{
    if (eng->user_split_frac > 0.0f || wall_ns <= 0.0) return;
    mcmc_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    hetero_split_sample(tr, wall_ns);
    hetero_decide(tr);
}

// The whole input on the GPU. When this call is the GPU-alone rung of the
// ladder, its wall time is recorded so the record can compare the two routes.
static bm_status commit_whole_gpu_locked(bm_gpu_mcmc *eng, id<MTLCommandBuffer> cb,
                                         double *gpu_ns_out, int op, uint64_t key,
                                         double work, int is_probe)
{
    const uint64_t t0 = bm_cpu_now_ns();
    bm_status st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
    if (st == BM_OK) {
        hetero_record_arm(eng, op, key, 2, work,
                          (double)(bm_cpu_now_ns() - t0), is_probe);
    }
    return st;
}

static uint32_t plan_aligned_split(uint32_t total, uint64_t step, double frac)
{
    if (frac <= 0.0 || frac >= 1.0 || step == 0ull ||
        (uint64_t)total < 2ull * step) {
        return 0u;
    }
    const uint64_t max_gpu = (((uint64_t)total - step) / step) * step;
    if (max_gpu < step) {
        return 0u;
    }
    uint64_t raw = (uint64_t)llround(frac * (double)total);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

// ---------------------------------------------------------------------------
// AUTO CPU / GPU Cut
// ---------------------------------------------------------------------------
// Both engines are exact on the same seed - the Philox-4x32-10 counters match
// and only float32 reduction order differs by ~1e-7 - so AUTO is free to place
// a call on whichever engine is faster. The GPU engine pays a fixed floor per
// call (one command buffer, one dispatch round per draw, one wait) that the
// CPU engine does not, so the crossing sits well inside the shape range the API
// accepts and moves with the dim width as well as with the number of chains,
// particles or draw rows in flight. Each table below is that measured crossing:
// the CPU wins at or below the tabulated count for the tabulated dim, the GPU
// above it.
//
// The tables are the measured grid, not a fit. The GPU engine's efficiency per
// dim is not monotone - it changes shape with the kernel the dim selects - so
// the rows are not required to be monotone either, and a dim that lands exactly
// on a row uses that row's count. A dim between two rows takes the lower of the
// two counts and a dim outside the table clamps to its ends, so a shape the
// measurement never covered only reaches the CPU when both of its neighbours
// did. A caller that pins `threads` narrows the cut linearly in the threads it
// left the CPU engine.
//
// The work per call (draws, leapfrog steps, iterations, replicas) is not a
// factor: on the held-out grid it predicted the crossing worse than the count
// alone, because both engines scale with it and the GPU floor does not.
//
// Measured on M4 Pro (10-core NEON CPU, 20-core Metal GPU): one engine per
// process, two discarded warm-up calls, median of four, interleaved rounds, on
// the shapes below plus 135 shapes held out of the fitting and every API model
// kind, under the lane lock. Each entry is the last count at which the CPU
// engine won by more than the run-to-run spread; the next count up in the
// measurement went to the GPU.

typedef struct mcmc_cut_row {
    uint32_t dim;
    uint32_t count;
} mcmc_cut_row;

// HMC: chains.
static const mcmc_cut_row g_mcmc_cut_hmc[] = {
    {1u, 512u}, {8u, 384u}, {96u, 256u}, {512u, 64u}, {1024u, 64u}, {4096u, 64u},
};

// NUTS: chains. The dip at dim 64 is measured: 128 chains there already favour
// the GPU, while 126 chains at dim 90 (a deeper tree) still favour the CPU.
static const mcmc_cut_row g_mcmc_cut_nuts[] = {
    {1u, 128u},   {40u, 128u},  {64u, 64u},   {90u, 128u},
    {192u, 128u}, {256u, 128u}, {1024u, 128u}, {4096u, 128u},
};

// PT-MALA: ensembles. The two rows above dim 1024 are narrow on purpose: 4
// ensembles at dim 3000 favour the GPU when the caller spreads 16 replicas over
// it and the CPU by 2.7x when there are only 2, and replicas are not a factor
// this table carries, so the tail keeps the shapes whose outcome did not flip.
static const mcmc_cut_row g_mcmc_cut_pt[] = {
    {1u, 256u},   {40u, 256u}, {56u, 64u},   {64u, 128u}, {192u, 64u}, {640u, 64u},
    {1024u, 16u}, {2500u, 8u}, {3000u, 3u},  {4096u, 3u},
};

// SVGD: particles. The GPU engine is slower than the CPU engine at every
// measured shape below 1024 particles, by 3x to 100x.
static const mcmc_cut_row g_mcmc_cut_svgd[] = {
    {1u, 256u}, {64u, 128u}, {256u, 64u}, {512u, 64u}, {1024u, 64u},
    {4096u, 64u},
};

// Diagnostics: chains x draws. The crossing in that product moves by less than
// the run-to-run spread between dim 3 and dim 3730, so one row covers the range.
// It stops exactly at the split threshold below: above it the hetero split beat
// both single engines (39 ms against 71 on the CPU and 78 on the GPU at dim
// 2228, 350 chains x 256 draws), so that range stays with the split.
static const mcmc_cut_row g_mcmc_cut_diag[] = {
    {1u, 65535u},
};

#define MCMC_CUT_N(t) (sizeof(t) / sizeof((t)[0]))

static pthread_once_t g_mcmc_cut_once = PTHREAD_ONCE_INIT;
static uint32_t g_mcmc_cut_width = 10u;

static void detect_mcmc_cut_width(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 10u;
    }
    if (cores > BM_MCMC_MAX_THREADS) {
        cores = BM_MCMC_MAX_THREADS;
    }
    g_mcmc_cut_width = cores;
}

// The crossing is measured at the tabulated dims and nowhere else, so a dim
// exactly on a row takes that row and a dim between two rows takes the lower of
// the two counts: a shape the grid never covered only reaches the CPU engine
// when both of its neighbours did.
static double mcmc_cut_at(const mcmc_cut_row *tab, size_t n, uint32_t dim)
{
    if (dim <= tab[0].dim) {
        return (double)tab[0].count;
    }
    if (dim >= tab[n - 1u].dim) {
        return (double)tab[n - 1u].count;
    }
    for (size_t i = 0u; i + 1u < n; i++) {
        if (dim == tab[i].dim) {
            return (double)tab[i].count;
        }
        if ((uint64_t)dim < (uint64_t)tab[i + 1u].dim) {
            const uint32_t lo = tab[i].count < tab[i + 1u].count
                                    ? tab[i].count
                                    : tab[i + 1u].count;
            return (double)lo;
        }
    }
    return (double)tab[n - 1u].count;
}

// 1 => the CPU engine answers this shared-buffer call faster than the GPU.
static int mcmc_auto_cpu_wins(const mcmc_cut_row *tab, size_t n, uint32_t dim,
                              uint32_t threads, double count)
{
    double cut = mcmc_cut_at(tab, n, dim);
    if (count < 1.0) {
        count = 1.0;
    }
    if (threads != 0u) {
        pthread_once(&g_mcmc_cut_once, detect_mcmc_cut_width);
        double f = (double)threads / (double)g_mcmc_cut_width;
        if (f > 1.0) {
            f = 1.0;
        }
        cut *= f;
    }
    return (double)count <= cut;
}
// ---------------------------------------------------------------------------
// Handle Lifecycle & Unified Buffer Validation / Model Binding Helpers
// ---------------------------------------------------------------------------

bm_status bm_gpu_mcmc_create(void *device, void *queue, bm_mcmc_mode mode,
                             bm_gpu_mcmc **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_mcmc_create");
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
        if (dev == nil && q != nil) {
            dev = q.device;
        }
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
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        mcmc_gpu_cache *cache = get_mcmc_gpu_cache(dev, message, message_size);
        if (cache == NULL) {
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmMcmcScratch *sync_sc = [[BmMcmcScratch alloc] init];
        BmMcmcScratchPool *pool = [[BmMcmcScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal synchronization resources");
            return BM_ERR_METAL;
        }
        bm_gpu_mcmc *eng = (bm_gpu_mcmc *)calloc(1u, sizeof(bm_gpu_mcmc));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory allocating handle");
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

void bm_gpu_mcmc_free(bm_gpu_mcmc *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->dev = nil;
        ctx->queue = nil;
        ctx->event = nil;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        free(ctx);
    }
}

bm_status bm_gpu_mcmc_set_split(bm_gpu_mcmc *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac)) {
        return BM_ERR_ARG;
    }
    if (gpu_frac != 0.0f && !(gpu_frac > 0.0f && gpu_frac < 1.0f)) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

typedef struct resolved_gpu_model {
    gpu_mcmc_model_p mp;
    id<MTLBuffer> mu;
    size_t mu_off;
    id<MTLBuffer> prec;
    size_t prec_off;
    id<MTLBuffer> x_data;
    size_t x_off;
    id<MTLBuffer> y_data;
    size_t y_off;
    id<MTLBuffer> gmm_means;
    size_t gm_off;
    id<MTLBuffer> gmm_iv;
    size_t giv_off;
    id<MTLBuffer> gmm_lw;
    size_t glw_off;
    int any_private;
} resolved_gpu_model;

static bm_status resolve_gpu_model(const bm_mcmc_model_desc *m,
                                   const bm_mcmc_gpu_model *d,
                                   id<MTLBuffer> dummy,
                                   resolved_gpu_model *out,
                                   bm_mcmc_cpu_model *cpu_out)
{
    memset(&out->mp, 0, sizeof out->mp);
    out->mu = dummy;
    out->mu_off = 0u;
    out->prec = dummy;
    out->prec_off = 0u;
    out->x_data = dummy;
    out->x_off = 0u;
    out->y_data = dummy;
    out->y_off = 0u;
    out->gmm_means = dummy;
    out->gm_off = 0u;
    out->gmm_iv = dummy;
    out->giv_off = 0u;
    out->gmm_lw = dummy;
    out->glw_off = 0u;
    out->any_private = 0;
    if (cpu_out != NULL) {
        memset(cpu_out, 0, sizeof *cpu_out);
    }

    bm_status st = bm_mcmc_model_desc_check(m);
    if (st != BM_OK) return st;

    out->mp.kind = (uint32_t)m->kind;
    out->mp.dim = m->dim;
    out->mp.n_data = m->n_data;
    out->mp.n_components = m->n_components;
    out->mp.prior_prec = m->prior_prec;
    out->mp.param_a = m->param_a;
    out->mp.param_b = m->param_b;
    out->mp.param_c = m->param_c;

    const size_t db = (size_t)m->dim * sizeof(float);
    switch (m->kind) {
    case BM_MCMC_MODEL_MVN_DIAG:
        if (d != NULL && d->mu_buf != NULL) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)d->mu_buf;
            if (!check_range(b, d->mu_off, db, 4u)) return BM_ERR_ARG;
            out->mu = b;
            out->mu_off = d->mu_off;
            out->mp.flags |= 1u;
            if (is_private_buf(b)) out->any_private = 1;
            else if (cpu_out != NULL)
                cpu_out->mu = (const float *)((const uint8_t *)b.contents + d->mu_off);
        }
        if (d != NULL && d->prec_buf != NULL) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)d->prec_buf;
            if (!check_range(b, d->prec_off, db, 4u)) return BM_ERR_ARG;
            out->prec = b;
            out->prec_off = d->prec_off;
            out->mp.flags |= 2u;
            if (is_private_buf(b)) out->any_private = 1;
            else {
                const float *pr =
                    (const float *)((const uint8_t *)b.contents + d->prec_off);
                for (uint32_t j = 0u; j < m->dim; j++) {
                    if (!isfinite(pr[j]) || !(pr[j] > 0.0f)) return BM_ERR_ARG;
                }
                if (cpu_out != NULL) cpu_out->prec = pr;
            }
        }
        return BM_OK;

    case BM_MCMC_MODEL_MVN_PREC: {
        if (d == NULL || d->prec_buf == NULL) return BM_ERR_ARG;
        if (d->mu_buf != NULL) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)d->mu_buf;
            if (!check_range(b, d->mu_off, db, 4u)) return BM_ERR_ARG;
            out->mu = b;
            out->mu_off = d->mu_off;
            out->mp.flags |= 1u;
            if (is_private_buf(b)) out->any_private = 1;
            else if (cpu_out != NULL)
                cpu_out->mu = (const float *)((const uint8_t *)b.contents + d->mu_off);
        }
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)d->prec_buf;
        const size_t pbytes = (size_t)m->dim * db;
        if (!check_range(pb, d->prec_off, pbytes, 4u)) return BM_ERR_ARG;
        out->prec = pb;
        out->prec_off = d->prec_off;
        out->mp.flags |= 2u;
        if (is_private_buf(pb)) out->any_private = 1;
        else if (cpu_out != NULL)
            cpu_out->prec = (const float *)((const uint8_t *)pb.contents + d->prec_off);
        return BM_OK;
    }

    case BM_MCMC_MODEL_BAYES_LOGREG: {
        if (d == NULL || d->x_data_buf == NULL || d->y_data_buf == NULL)
            return BM_ERR_ARG;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)d->x_data_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)d->y_data_buf;
        const size_t xbytes = (size_t)m->n_data * db;
        const size_t ybytes = (size_t)m->n_data * sizeof(float);
        if (!check_range(xb, d->x_data_off, xbytes, 4u) ||
            !check_range(yb, d->y_data_off, ybytes, 4u)) {
            return BM_ERR_ARG;
        }
        out->x_data = xb;
        out->x_off = d->x_data_off;
        out->y_data = yb;
        out->y_off = d->y_data_off;
        if (is_private_buf(xb) || is_private_buf(yb)) {
            out->any_private = 1;
        } else if (cpu_out != NULL) {
            cpu_out->x_data =
                (const float *)((const uint8_t *)xb.contents + d->x_data_off);
            cpu_out->y_data =
                (const float *)((const uint8_t *)yb.contents + d->y_data_off);
        }
        return BM_OK;
    }

    case BM_MCMC_MODEL_ROSENBROCK:
    case BM_MCMC_MODEL_FUNNEL:
        return BM_OK;

    case BM_MCMC_MODEL_GMM: {
        if (d == NULL || d->gmm_means_buf == NULL) return BM_ERR_ARG;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)d->gmm_means_buf;
        const size_t mbytes = (size_t)m->n_components * db;
        const size_t kbytes = (size_t)m->n_components * sizeof(float);
        if (!check_range(mb, d->gmm_means_off, mbytes, 4u)) return BM_ERR_ARG;
        out->gmm_means = mb;
        out->gm_off = d->gmm_means_off;
        if (is_private_buf(mb)) out->any_private = 1;
        else if (cpu_out != NULL)
            cpu_out->gmm_means =
                (const float *)((const uint8_t *)mb.contents + d->gmm_means_off);
        if (d->gmm_inv_vars_buf != NULL) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)d->gmm_inv_vars_buf;
            if (!check_range(b, d->gmm_inv_vars_off, kbytes, 4u))
                return BM_ERR_ARG;
            out->gmm_iv = b;
            out->giv_off = d->gmm_inv_vars_off;
            out->mp.flags |= 4u;
            if (is_private_buf(b)) out->any_private = 1;
            else {
                const float *iv = (const float *)((const uint8_t *)b.contents +
                                                  d->gmm_inv_vars_off);
                for (uint32_t k = 0u; k < m->n_components; k++) {
                    if (!isfinite(iv[k]) || !(iv[k] > 0.0f)) return BM_ERR_ARG;
                }
                if (cpu_out != NULL) cpu_out->gmm_inv_vars = iv;
            }
        }
        if (d->gmm_log_weights_buf != NULL) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)d->gmm_log_weights_buf;
            if (!check_range(b, d->gmm_log_weights_off, kbytes, 4u))
                return BM_ERR_ARG;
            out->gmm_lw = b;
            out->glw_off = d->gmm_log_weights_off;
            out->mp.flags |= 8u;
            if (is_private_buf(b)) out->any_private = 1;
            else if (cpu_out != NULL)
                cpu_out->gmm_log_weights =
                    (const float *)((const uint8_t *)b.contents +
                                    d->gmm_log_weights_off);
        }
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

static int gpu_model_overlaps(const bm_mcmc_model_desc *m,
                              const resolved_gpu_model *rm, id<MTLBuffer> ob,
                              size_t ooff, size_t olen)
{
    if (ob == nil || olen == 0u) return 0;
    const size_t db = (size_t)m->dim * sizeof(float);
    switch (m->kind) {
    case BM_MCMC_MODEL_MVN_DIAG:
        if ((rm->mp.flags & 1u) != 0u &&
            bufs_overlap(rm->mu, rm->mu_off, db, ob, ooff, olen))
            return 1;
        if ((rm->mp.flags & 2u) != 0u &&
            bufs_overlap(rm->prec, rm->prec_off, db, ob, ooff, olen))
            return 1;
        return 0;
    case BM_MCMC_MODEL_MVN_PREC:
        if ((rm->mp.flags & 1u) != 0u &&
            bufs_overlap(rm->mu, rm->mu_off, db, ob, ooff, olen))
            return 1;
        if (bufs_overlap(rm->prec, rm->prec_off, (size_t)m->dim * db, ob, ooff,
                         olen))
            return 1;
        return 0;
    case BM_MCMC_MODEL_BAYES_LOGREG:
        if (bufs_overlap(rm->x_data, rm->x_off, (size_t)m->n_data * db, ob,
                         ooff, olen))
            return 1;
        if (bufs_overlap(rm->y_data, rm->y_off,
                         (size_t)m->n_data * sizeof(float), ob, ooff, olen))
            return 1;
        return 0;
    case BM_MCMC_MODEL_GMM: {
        const size_t kb = (size_t)m->n_components * sizeof(float);
        if (bufs_overlap(rm->gmm_means, rm->gm_off,
                         (size_t)m->n_components * db, ob, ooff, olen))
            return 1;
        if ((rm->mp.flags & 4u) != 0u &&
            bufs_overlap(rm->gmm_iv, rm->giv_off, kb, ob, ooff, olen))
            return 1;
        if ((rm->mp.flags & 8u) != 0u &&
            bufs_overlap(rm->gmm_lw, rm->glw_off, kb, ob, ooff, olen))
            return 1;
        return 0;
    }
    case BM_MCMC_MODEL_ROSENBROCK:
    case BM_MCMC_MODEL_FUNNEL:
        return 0;
    }
    return 0;
}

static int check_tg_fit(id<MTLComputePipelineState> pso, NSUInteger want)
{
    return pso != nil && pso.maxTotalThreadsPerThreadgroup >= want;
}

static void encode_zero_f32(id<MTLComputeCommandEncoder> enc,
                            mcmc_gpu_cache *cache, id<MTLBuffer> buf,
                            uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:cache->zero_f32];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    const NSUInteger tg = 256u;
    [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_zero_u32(id<MTLComputeCommandEncoder> enc,
                            mcmc_gpu_cache *cache, id<MTLBuffer> buf,
                            uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:cache->zero_u32];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    const NSUInteger tg = 256u;
    [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// 1. Batched Multi-Chain HMC (_encode + Sync GPU/AUTO/CPU/HETERO)
// ---------------------------------------------------------------------------

static bm_status encode_hmc_range_internal(
    bm_gpu_mcmc *eng, id<MTLCommandBuffer> cb, BmMcmcScratch *sc,
    const bm_mcmc_model_desc *m, const resolved_gpu_model *rm,
    id<MTLBuffer> im_buf, size_t im_off, id<MTLBuffer> q_init, size_t qi_off,
    id<MTLBuffer> q_final, size_t qf_off, id<MTLBuffer> draws_buf,
    size_t dr_off, id<MTLBuffer> acc_buf, size_t ac_off, id<MTLBuffer> sum_buf,
    size_t sum_off, const bm_mcmc_hmc_params *p, uint32_t c_offset,
    uint32_t n_chains, int stat_to_shared)
{
    mcmc_gpu_cache *cache = eng->cache;
    const uint32_t D = m->dim;
    const int use_mvn64 = (m->kind == BM_MCMC_MODEL_MVN_PREC && D <= 64u);
    const int use_mvn128 =
        (m->kind == BM_MCMC_MODEL_MVN_PREC && D > 64u && D <= 128u);
    int use_gemm_lr = 0;
    bm_gemm_plan lr_plan1;
    bm_gemm_plan lr_plan2;
    id<MTLComputePipelineState> lr_psos1[BM_GEMM_PASS_MAX] = {nil};
    id<MTLComputePipelineState> lr_psos2[BM_GEMM_PASS_MAX] = {nil};
    id<MTLComputePipelineState> lr_red1 = nil;
    id<MTLComputePipelineState> lr_red2 = nil;
    if (m->kind == BM_MCMC_MODEL_BAYES_LOGREG && n_chains >= 32u &&
        m->n_data >= 128u && D >= 16u && rm->x_off == 0u &&
        (uint64_t)n_chains * (uint64_t)m->n_data * sizeof(float) <=
            (64ull << 20) &&
        check_tg_fit(cache->hmc_batch_prep, 256u) &&
        check_tg_fit(cache->logreg_x_tr, 256u) &&
        check_tg_fit(cache->logreg_act_inplace, 256u) &&
        check_tg_fit(cache->logreg_add_prior, 128u) &&
        check_tg_fit(cache->logreg_prior_lf, 256u) &&
        check_tg_fit(cache->hmc_batch_draw_start, 32u) &&
        check_tg_fit(cache->hmc_batch_mh, 32u)) {
        const bm_gemm_tile t1 = bm_gemm_choose(n_chains, m->n_data, D, 4u);
        const bm_gemm_tile t2 = bm_gemm_choose(n_chains, D, m->n_data, 4u);
        if (bm_gemm_plan_make(n_chains, m->n_data, D, &t1, 4u, &lr_plan1) ==
                BM_OK &&
            bm_gemm_plan_make(n_chains, D, m->n_data, &t2, 4u, &lr_plan2) ==
                BM_OK &&
            get_mcmc_gemm_plan_psos(cache, &lr_plan1, lr_psos1, &lr_red1) &&
            get_mcmc_gemm_plan_psos(cache, &lr_plan2, lr_psos2, &lr_red2)) {
            use_gemm_lr = 1;
        }
    }
    const int use_flash_lr =
        (!use_gemm_lr && m->kind == BM_MCMC_MODEL_BAYES_LOGREG && D <= 128u &&
         n_chains >= 16u && m->n_data >= 32u);
    const int lr_is_64 = (D <= 64u);

    // Pre-validate PSO threadgroup sizes BEFORE allocating or encoding.
    if (use_mvn64 && !check_tg_fit(cache->hmc_mvn64_sg, 128u))
        return BM_ERR_UNSUPPORTED;
    if (use_mvn128 && !check_tg_fit(cache->hmc_mvn128_sg, 512u))
        return BM_ERR_UNSUPPORTED;
    if (use_flash_lr &&
        ((lr_is_64 && !check_tg_fit(cache->logreg_flash64, 128u)) ||
         (!lr_is_64 && !check_tg_fit(cache->logreg_flash128, 256u)) ||
         !check_tg_fit(cache->zero_f32, 256u) ||
         !check_tg_fit(cache->logreg_reduce_u, 256u) ||
         !check_tg_fit(cache->hmc_batch_prep, 256u) ||
         !check_tg_fit(cache->hmc_batch_draw_start, 32u) ||
         !check_tg_fit(cache->hmc_batch_lf_step, 256u) ||
         !check_tg_fit(cache->hmc_batch_mh, 32u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!use_mvn64 && !use_mvn128 && !use_gemm_lr && !use_flash_lr &&
        !check_tg_fit(cache->hmc_generic, 32u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (sum_buf != nil && !check_tg_fit(cache->hmc_summary, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    // Pre-allocate ALL scratch BEFORE opening any compute encoder!
    const size_t stat_bytes = (size_t)n_chains * 4u * sizeof(float);
    id<MTLBuffer> stat_b = nil;
    if (stat_to_shared) {
        if (!ensure_sh(sc, eng->dev, MCMC_SC_SH_STAT, stat_bytes))
            return BM_ERR_MEMORY;
        stat_b = sc->_sh[MCMC_SC_SH_STAT];
    } else {
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_0, stat_bytes))
            return BM_ERR_MEMORY;
        stat_b = sc->_priv[MCMC_SC_PRIV_0];
    }

    const size_t cd_bytes = (size_t)n_chains * (size_t)D * sizeof(float);
    const uint32_t lr_c_tgs = (n_chains + 63u) / 64u;
    uint32_t lr_n_splits = 1u;
    if (use_flash_lr && lr_c_tgs < 40u && m->n_data >= 256u) {
        lr_n_splits = (40u + lr_c_tgs - 1u) / lr_c_tgs;
        uint32_t max_sp = m->n_data / 128u;
        if (max_sp < 1u) max_sp = 1u;
        if (lr_n_splits > max_sp) lr_n_splits = max_sp;
        if (lr_n_splits > 8u) lr_n_splits = 8u;
    }
    if (use_gemm_lr) {
        const size_t xt_bytes = (size_t)D * (size_t)m->n_data * sizeof(float);
        const size_t z_bytes =
            (size_t)n_chains * (size_t)m->n_data * sizeof(float);
        const size_t sc1 = bm_gemm_scratch_bytes(&lr_plan1);
        const size_t sc2 = bm_gemm_scratch_bytes(&lr_plan2);
        const size_t gsc_bytes = sc1 > sc2 ? sc1 : sc2;
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_1, cd_bytes) || // q_cur
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_2, cd_bytes) || // g_cur
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_3, cd_bytes) || // q_prop
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_4, cd_bytes) || // g_prop
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_5, cd_bytes) || // p_mom
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_6,
                         (size_t)n_chains * 2u * sizeof(float)) || // u_cur (float2)
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_7,
                         (size_t)n_chains * 2u * sizeof(float)) || // u_prop (float2)
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_8,
                         (size_t)n_chains * 8u * sizeof(float)) || // state
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_10, xt_bytes) || // X_T
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_11, z_bytes) ||  // Z
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_12, gsc_bytes)) {
            return BM_ERR_MEMORY;
        }
    } else if (use_flash_lr) {
        const size_t usplit_bytes =
            (size_t)lr_n_splits * (size_t)n_chains * 2u * sizeof(float);
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_1, cd_bytes) || // q_cur
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_2, cd_bytes) || // g_cur
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_3, cd_bytes) || // q_prop
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_4, cd_bytes) || // g_prop
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_5, cd_bytes) || // p_mom
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_6,
                         (size_t)n_chains * 2u * sizeof(float)) || // u_cur (float2)
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_7,
                         (size_t)n_chains * 2u * sizeof(float)) || // u_prop (float2)
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_8,
                         (size_t)n_chains * 8u * sizeof(float)) || // state
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_10, usplit_bytes)) {
            return BM_ERR_MEMORY;
        }
    } else if (!use_mvn64 && !use_mvn128) {
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_1, 5u * cd_bytes)) {
            return BM_ERR_MEMORY;
        }
    }

    // Never bind ro_dummy as writable output: redirect unused outputs to priv_9.
    id<MTLBuffer> dummy_w = nil;
    if (draws_buf == nil || acc_buf == nil) {
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_9, 256u))
            return BM_ERR_MEMORY;
        dummy_w = sc->_priv[MCMC_SC_PRIV_9];
    }

    gpu_mcmc_hmc_p hp;
    memset(&hp, 0, sizeof hp);
    hp.m = rm->mp;
    hp.n_chains = n_chains;
    hp.c_offset = c_offset;
    hp.n_draws = p->n_draws;
    hp.n_warmup = p->n_warmup;
    hp.n_leapfrog = p->n_leapfrog;
    hp.step_size = p->step_size;
    hp.target_accept = p->target_accept == 0.0f ? 0.65f : p->target_accept;
    hp.seed_lo = (uint32_t)p->seed;
    hp.seed_hi = (uint32_t)(p->seed >> 32);
    hp.total_chains = p->n_chains;
    if ((p->flags & BM_MCMC_FLAG_ADAPT_STEP) != 0u) hp.hflags |= 1u;
    if ((p->flags & BM_MCMC_FLAG_NO_MH) != 0u) hp.hflags |= 2u;
    if (im_buf != nil) hp.hflags |= 4u;
    if (draws_buf != nil) hp.hflags |= 8u;
    if (acc_buf != nil) hp.hflags |= 16u;
    if (sum_buf != nil) hp.hflags |= 32u;

    id<MTLBuffer> im_bind = im_buf != nil ? im_buf : cache->ro_dummy;
    size_t im_o = im_buf != nil ? im_off : 0u;
    id<MTLBuffer> dr_bind = draws_buf != nil ? draws_buf : dummy_w;
    size_t dr_o = draws_buf != nil ? dr_off : 0u;
    id<MTLBuffer> ac_bind = acc_buf != nil ? acc_buf : dummy_w;
    size_t ac_o = acc_buf != nil ? ac_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (use_mvn64 || use_mvn128) {
        [enc setComputePipelineState:use_mvn64 ? cache->hmc_mvn64_sg
                                               : cache->hmc_mvn128_sg];
        [enc setBytes:&hp length:sizeof hp atIndex:0u];
        [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
        [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
        [enc setBuffer:im_bind offset:im_o atIndex:3u];
        [enc setBuffer:q_init offset:qi_off atIndex:4u];
        [enc setBuffer:q_final offset:qf_off atIndex:5u];
        [enc setBuffer:dr_bind offset:dr_o atIndex:6u];
        [enc setBuffer:ac_bind offset:ac_o atIndex:7u];
        [enc setBuffer:stat_b offset:0u atIndex:8u];
        const NSUInteger ntg =
            use_mvn64 ? ((n_chains + 31u) / 32u) : ((n_chains + 63u) / 64u);
        const NSUInteger tg = use_mvn64 ? 128u : 512u;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else if (use_gemm_lr) {
        id<MTLBuffer> q_cur = sc->_priv[MCMC_SC_PRIV_1];
        id<MTLBuffer> g_cur = sc->_priv[MCMC_SC_PRIV_2];
        id<MTLBuffer> q_prop = sc->_priv[MCMC_SC_PRIV_3];
        id<MTLBuffer> g_prop = sc->_priv[MCMC_SC_PRIV_4];
        id<MTLBuffer> p_mom = sc->_priv[MCMC_SC_PRIV_5];
        id<MTLBuffer> u_cur = sc->_priv[MCMC_SC_PRIV_6];
        id<MTLBuffer> u_prop = sc->_priv[MCMC_SC_PRIV_7];
        id<MTLBuffer> st_buf = sc->_priv[MCMC_SC_PRIV_8];
        id<MTLBuffer> xt_buf = sc->_priv[MCMC_SC_PRIV_10];
        id<MTLBuffer> z_buf = sc->_priv[MCMC_SC_PRIV_11];
        id<MTLBuffer> gsc_buf = sc->_priv[MCMC_SC_PRIV_12];

        const uint32_t y_vec4_ok = ((rm->y_off & 15u) == 0u) ? 1u : 0u;
        gpu_mcmc_logreg_p lp_u = {n_chains,      D,  m->n_data, 1u,
                                  m->prior_prec, 1u, 1u,        y_vec4_ok};
        gpu_mcmc_logreg_p lp_g = {n_chains,      D,  m->n_data, 1u,
                                  m->prior_prec, 0u, 1u,        y_vec4_ok};
        const uint32_t cd_elems = n_chains * D;
        const NSUInteger prior_tgs = (n_chains + 3u) / 4u;

        // Prep q_cur and state.
        [enc setComputePipelineState:cache->hmc_batch_prep];
        [enc setBytes:&hp length:sizeof hp atIndex:0u];
        [enc setBuffer:q_init offset:qi_off atIndex:1u];
        [enc setBuffer:q_cur offset:0u atIndex:2u];
        [enc setBuffer:st_buf offset:0u atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(cd_elems > n_chains ? cd_elems
                                                             : n_chains,
                                         1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Transpose X[N, D] -> X_T[D, N] once for the entire HMC trajectory.
        [enc setComputePipelineState:cache->logreg_x_tr];
        [enc setBytes:&lp_u length:sizeof lp_u atIndex:0u];
        [enc setBuffer:rm->x_data offset:0u atIndex:1u];
        [enc setBuffer:xt_buf offset:0u atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u,
                                              (m->n_data + 31u) / 32u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Initial eval for q_cur -> (u_cur [48-bit float2], g_cur).
        bm_gemm_encode_split(enc, lr_psos1, lr_red1, &lr_plan1, q_cur, xt_buf,
                             z_buf, gsc_buf);
        [enc setComputePipelineState:cache->logreg_act_inplace];
        [enc setBytes:&lp_u length:sizeof lp_u atIndex:0u];
        [enc setBuffer:z_buf offset:0u atIndex:1u];
        [enc setBuffer:rm->y_data offset:rm->y_off atIndex:2u];
        [enc setBuffer:u_cur offset:0u atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(n_chains, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        bm_gemm_encode_split(enc, lr_psos2, lr_red2, &lr_plan2, z_buf,
                             rm->x_data, g_cur, gsc_buf);
        [enc setComputePipelineState:cache->logreg_add_prior];
        [enc setBytes:&lp_u length:sizeof lp_u atIndex:0u];
        [enc setBuffer:q_cur offset:0u atIndex:1u];
        [enc setBuffer:g_cur offset:0u atIndex:2u];
        [enc setBuffer:u_cur offset:0u atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(prior_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        const uint32_t total_steps = p->n_warmup + p->n_draws;
        for (uint32_t s = 0u; s < total_steps; s++) {
            hp.step_idx = s;
            [enc setComputePipelineState:cache->hmc_batch_draw_start];
            [enc setBytes:&hp length:sizeof hp atIndex:0u];
            [enc setBuffer:im_bind offset:im_o atIndex:1u];
            [enc setBuffer:q_cur offset:0u atIndex:2u];
            [enc setBuffer:g_cur offset:0u atIndex:3u];
            [enc setBuffer:q_prop offset:0u atIndex:4u];
            [enc setBuffer:p_mom offset:0u atIndex:5u];
            [enc setBuffer:st_buf offset:0u atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(n_chains, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

            for (uint32_t lf = 0u; lf < p->n_leapfrog; lf++) {
                const int need_u = (lf + 1u == p->n_leapfrog);
                const gpu_mcmc_logreg_p *lpp = need_u ? &lp_u : &lp_g;

                bm_gemm_encode_split(enc, lr_psos1, lr_red1, &lr_plan1, q_prop,
                                     xt_buf, z_buf, gsc_buf);
                [enc setComputePipelineState:cache->logreg_act_inplace];
                [enc setBytes:lpp length:sizeof *lpp atIndex:0u];
                [enc setBuffer:z_buf offset:0u atIndex:1u];
                [enc setBuffer:rm->y_data offset:rm->y_off atIndex:2u];
                [enc setBuffer:u_prop offset:0u atIndex:3u];
                [enc dispatchThreadgroups:MTLSizeMake(n_chains, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                bm_gemm_encode_split(enc, lr_psos2, lr_red2, &lr_plan2, z_buf,
                                     rm->x_data, g_prop, gsc_buf);
                if (!need_u) {
                    [enc setComputePipelineState:cache->logreg_prior_lf];
                    [enc setBytes:&hp length:sizeof hp atIndex:0u];
                    [enc setBuffer:im_bind offset:im_o atIndex:1u];
                    [enc setBuffer:g_prop offset:0u atIndex:2u];
                    [enc setBuffer:q_prop offset:0u atIndex:3u];
                    [enc setBuffer:p_mom offset:0u atIndex:4u];
                    [enc setBuffer:st_buf offset:0u atIndex:5u];
                    [enc dispatchThreads:MTLSizeMake(cd_elems, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                } else {
                    [enc setComputePipelineState:cache->logreg_add_prior];
                    [enc setBytes:lpp length:sizeof *lpp atIndex:0u];
                    [enc setBuffer:q_prop offset:0u atIndex:1u];
                    [enc setBuffer:g_prop offset:0u atIndex:2u];
                    [enc setBuffer:u_prop offset:0u atIndex:3u];
                    [enc dispatchThreadgroups:MTLSizeMake(prior_tgs, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }
            }

            [enc setComputePipelineState:cache->hmc_batch_mh];
            [enc setBytes:&hp length:sizeof hp atIndex:0u];
            [enc setBuffer:im_bind offset:im_o atIndex:1u];
            [enc setBuffer:q_cur offset:0u atIndex:2u];
            [enc setBuffer:g_cur offset:0u atIndex:3u];
            [enc setBuffer:u_cur offset:0u atIndex:4u];
            [enc setBuffer:q_prop offset:0u atIndex:5u];
            [enc setBuffer:g_prop offset:0u atIndex:6u];
            [enc setBuffer:u_prop offset:0u atIndex:7u];
            [enc setBuffer:p_mom offset:0u atIndex:8u];
            [enc setBuffer:st_buf offset:0u atIndex:9u];
            [enc setBuffer:dr_bind offset:dr_o atIndex:10u];
            [enc setBuffer:q_final offset:qf_off atIndex:11u];
            [enc setBuffer:ac_bind offset:ac_o atIndex:12u];
            [enc setBuffer:stat_b offset:0u atIndex:13u];
            [enc dispatchThreadgroups:MTLSizeMake(n_chains, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }
    } else if (use_flash_lr) {
        id<MTLBuffer> q_cur = sc->_priv[MCMC_SC_PRIV_1];
        id<MTLBuffer> g_cur = sc->_priv[MCMC_SC_PRIV_2];
        id<MTLBuffer> q_prop = sc->_priv[MCMC_SC_PRIV_3];
        id<MTLBuffer> g_prop = sc->_priv[MCMC_SC_PRIV_4];
        id<MTLBuffer> p_mom = sc->_priv[MCMC_SC_PRIV_5];
        id<MTLBuffer> u_cur = sc->_priv[MCMC_SC_PRIV_6];
        id<MTLBuffer> u_prop = sc->_priv[MCMC_SC_PRIV_7];
        id<MTLBuffer> st_buf = sc->_priv[MCMC_SC_PRIV_8];
        id<MTLBuffer> u_sp_buf = sc->_priv[MCMC_SC_PRIV_10];
        id<MTLComputePipelineState> lr_pso =
            lr_is_64 ? cache->logreg_flash64 : cache->logreg_flash128;
        const NSUInteger lr_tg = lr_is_64 ? 128u : 256u;

        // pad0 = 1u requests exact 48-bit float2 U output into u_cur / u_prop.
        gpu_mcmc_logreg_p lp = {n_chains, D,  m->n_data, lr_n_splits,
                                m->prior_prec, 1u, 1u, 0u};
        const uint32_t cd_elems = n_chains * D;

        // Prep q_cur and state.
        [enc setComputePipelineState:cache->hmc_batch_prep];
        [enc setBytes:&hp length:sizeof hp atIndex:0u];
        [enc setBuffer:q_init offset:qi_off atIndex:1u];
        [enc setBuffer:q_cur offset:0u atIndex:2u];
        [enc setBuffer:st_buf offset:0u atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(cd_elems > n_chains ? cd_elems : n_chains,
                                         1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Initial Flash-LogReg eval for q_cur -> (u_cur [float2], g_cur).
        if (lr_n_splits > 1u) {
            encode_zero_f32(enc, cache, g_cur, cd_elems);
        }
        [enc setComputePipelineState:lr_pso];
        [enc setBytes:&lp length:sizeof lp atIndex:0u];
        [enc setBuffer:rm->x_data offset:rm->x_off atIndex:1u];
        [enc setBuffer:rm->y_data offset:rm->y_off atIndex:2u];
        [enc setBuffer:q_cur offset:0u atIndex:3u];
        [enc setBuffer:u_sp_buf offset:0u atIndex:4u];
        [enc setBuffer:g_cur offset:0u atIndex:5u];
        [enc setBuffer:lr_n_splits == 1u ? u_cur : u_sp_buf
                offset:0u
               atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(lr_c_tgs, lr_n_splits, 1u)
            threadsPerThreadgroup:MTLSizeMake(lr_tg, 1u, 1u)];
        if (lr_n_splits > 1u) {
            [enc setComputePipelineState:cache->logreg_reduce_u];
            [enc setBytes:&lp length:sizeof lp atIndex:0u];
            [enc setBuffer:u_sp_buf offset:0u atIndex:1u];
            [enc setBuffer:u_cur offset:0u atIndex:2u];
            [enc setBuffer:u_cur offset:0u atIndex:3u];
            [enc dispatchThreads:MTLSizeMake(n_chains, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(
                                          n_chains < 256u ? n_chains : 256u,
                                          1u, 1u)];
        }

        const uint32_t total_steps = p->n_warmup + p->n_draws;
        for (uint32_t s = 0u; s < total_steps; s++) {
            hp.step_idx = s;
            [enc setComputePipelineState:cache->hmc_batch_draw_start];
            [enc setBytes:&hp length:sizeof hp atIndex:0u];
            [enc setBuffer:im_bind offset:im_o atIndex:1u];
            [enc setBuffer:q_cur offset:0u atIndex:2u];
            [enc setBuffer:g_cur offset:0u atIndex:3u];
            [enc setBuffer:q_prop offset:0u atIndex:4u];
            [enc setBuffer:p_mom offset:0u atIndex:5u];
            [enc setBuffer:st_buf offset:0u atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(n_chains, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

            for (uint32_t lf = 0u; lf < p->n_leapfrog; lf++) {
                if (lr_n_splits > 1u) {
                    encode_zero_f32(enc, cache, g_prop, cd_elems);
                }
                [enc setComputePipelineState:lr_pso];
                [enc setBytes:&lp length:sizeof lp atIndex:0u];
                [enc setBuffer:rm->x_data offset:rm->x_off atIndex:1u];
                [enc setBuffer:rm->y_data offset:rm->y_off atIndex:2u];
                [enc setBuffer:q_prop offset:0u atIndex:3u];
                [enc setBuffer:u_sp_buf offset:0u atIndex:4u];
                [enc setBuffer:g_prop offset:0u atIndex:5u];
                [enc setBuffer:lr_n_splits == 1u ? u_prop : u_sp_buf
                        offset:0u
                       atIndex:6u];
                [enc dispatchThreadgroups:MTLSizeMake(lr_c_tgs, lr_n_splits, 1u)
                    threadsPerThreadgroup:MTLSizeMake(lr_tg, 1u, 1u)];
                if (lr_n_splits > 1u && lf + 1u == p->n_leapfrog) {
                    [enc setComputePipelineState:cache->logreg_reduce_u];
                    [enc setBytes:&lp length:sizeof lp atIndex:0u];
                    [enc setBuffer:u_sp_buf offset:0u atIndex:1u];
                    [enc setBuffer:u_prop offset:0u atIndex:2u];
                    [enc setBuffer:u_prop offset:0u atIndex:3u];
                    [enc dispatchThreads:MTLSizeMake(n_chains, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(n_chains < 256u
                                                              ? n_chains
                                                              : 256u,
                                                          1u, 1u)];
                }

                if (lf + 1u < p->n_leapfrog) {
                    [enc setComputePipelineState:cache->hmc_batch_lf_step];
                    [enc setBytes:&hp length:sizeof hp atIndex:0u];
                    [enc setBuffer:im_bind offset:im_o atIndex:1u];
                    [enc setBuffer:g_prop offset:0u atIndex:2u];
                    [enc setBuffer:q_prop offset:0u atIndex:3u];
                    [enc setBuffer:p_mom offset:0u atIndex:4u];
                    [enc setBuffer:st_buf offset:0u atIndex:5u];
                    [enc dispatchThreads:MTLSizeMake(cd_elems, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
            }

            [enc setComputePipelineState:cache->hmc_batch_mh];
            [enc setBytes:&hp length:sizeof hp atIndex:0u];
            [enc setBuffer:im_bind offset:im_o atIndex:1u];
            [enc setBuffer:q_cur offset:0u atIndex:2u];
            [enc setBuffer:g_cur offset:0u atIndex:3u];
            [enc setBuffer:u_cur offset:0u atIndex:4u];
            [enc setBuffer:q_prop offset:0u atIndex:5u];
            [enc setBuffer:g_prop offset:0u atIndex:6u];
            [enc setBuffer:u_prop offset:0u atIndex:7u];
            [enc setBuffer:p_mom offset:0u atIndex:8u];
            [enc setBuffer:st_buf offset:0u atIndex:9u];
            [enc setBuffer:dr_bind offset:dr_o atIndex:10u];
            [enc setBuffer:q_final offset:qf_off atIndex:11u];
            [enc setBuffer:ac_bind offset:ac_o atIndex:12u];
            [enc setBuffer:stat_b offset:0u atIndex:13u];
            [enc dispatchThreadgroups:MTLSizeMake(n_chains, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }
    } else {
        [enc setComputePipelineState:cache->hmc_generic];
        [enc setBytes:&hp length:sizeof hp atIndex:0u];
        [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
        [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
        [enc setBuffer:rm->x_data offset:rm->x_off atIndex:3u];
        [enc setBuffer:rm->y_data offset:rm->y_off atIndex:4u];
        [enc setBuffer:rm->gmm_means offset:rm->gm_off atIndex:5u];
        [enc setBuffer:rm->gmm_iv offset:rm->giv_off atIndex:6u];
        [enc setBuffer:rm->gmm_lw offset:rm->glw_off atIndex:7u];
        [enc setBuffer:im_bind offset:im_o atIndex:8u];
        [enc setBuffer:q_init offset:qi_off atIndex:9u];
        [enc setBuffer:q_final offset:qf_off atIndex:10u];
        [enc setBuffer:dr_bind offset:dr_o atIndex:11u];
        [enc setBuffer:ac_bind offset:ac_o atIndex:12u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:13u];
        [enc setBuffer:stat_b offset:0u atIndex:14u];
        [enc dispatchThreadgroups:MTLSizeMake(n_chains, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    if (sum_buf != nil) {
        uint32_t cd[2] = {n_chains, p->n_draws};
        [enc setComputePipelineState:cache->hmc_summary];
        [enc setBuffer:stat_b offset:0u atIndex:0u];
        [enc setBuffer:sum_buf offset:sum_off atIndex:1u];
        [enc setBytes:cd length:sizeof cd atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status validate_hmc_buffers(
    const bm_mcmc_model_desc *m, const resolved_gpu_model *rm,
    const bm_mcmc_hmc_params *p, id<MTLBuffer> im_buf, size_t im_off,
    id<MTLBuffer> qi_buf, size_t qi_off, id<MTLBuffer> qf_buf, size_t qf_off,
    id<MTLBuffer> dr_buf, size_t dr_off, id<MTLBuffer> ac_buf, size_t ac_off,
    id<MTLBuffer> sm_buf, size_t sm_off, int *any_priv_out)
{
    size_t cd = 0u, csd = 0u;
    if (mul_overflow_sz((size_t)p->n_chains, (size_t)m->dim, &cd) ||
        cd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    if (dr_buf != nil &&
        (mul_overflow_sz(cd, (size_t)p->n_draws, &csd) ||
         csd > MCMC_MAX_ELEMS)) {
        return BM_ERR_RANGE;
    }
    const size_t qb = cd * sizeof(float);
    const size_t db = csd * sizeof(float);
    const size_t ab = (size_t)p->n_chains * sizeof(float);
    const size_t mb = (size_t)m->dim * sizeof(float);
    const size_t sb = BM_MCMC_HMC_SUMMARY_FLOATS * sizeof(float);

    if (!check_range(qi_buf, qi_off, qb, 4u) ||
        !check_range(qf_buf, qf_off, qb, 4u)) {
        return BM_ERR_ARG;
    }
    if (im_buf != nil) {
        if (!check_range(im_buf, im_off, mb, 4u)) return BM_ERR_ARG;
        if (!is_private_buf(im_buf)) {
            const float *im =
                (const float *)((const uint8_t *)im_buf.contents + im_off);
            for (uint32_t j = 0u; j < m->dim; j++) {
                if (!isfinite(im[j]) || !(im[j] > 0.0f)) return BM_ERR_ARG;
            }
        }
    }
    if (dr_buf != nil && !check_range(dr_buf, dr_off, db, 4u))
        return BM_ERR_ARG;
    if (ac_buf != nil && !check_range(ac_buf, ac_off, ab, 4u))
        return BM_ERR_ARG;
    if (sm_buf != nil && !check_range(sm_buf, sm_off, sb, 4u))
        return BM_ERR_ARG;

    // Full M x M output-output and M x N output-input aliasing checks.
    id<MTLBuffer> outs[4] = {qf_buf, dr_buf, ac_buf, sm_buf};
    size_t ooffs[4] = {qf_off, dr_off, ac_off, sm_off};
    size_t olens[4] = {qb, dr_buf != nil ? db : 0u, ac_buf != nil ? ab : 0u,
                       sm_buf != nil ? sb : 0u};
    for (int i = 0; i < 4; i++) {
        if (outs[i] == nil) continue;
        if (bufs_overlap(outs[i], ooffs[i], olens[i], qi_buf, qi_off, qb) ||
            (im_buf != nil &&
             bufs_overlap(outs[i], ooffs[i], olens[i], im_buf, im_off, mb)) ||
            gpu_model_overlaps(m, rm, outs[i], ooffs[i], olens[i])) {
            return BM_ERR_ARG;
        }
        for (int k = i + 1; k < 4; k++) {
            if (outs[k] != nil &&
                bufs_overlap(outs[i], ooffs[i], olens[i], outs[k], ooffs[k],
                             olens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    int priv = rm->any_private || is_private_buf(qi_buf) ||
               is_private_buf(qf_buf) || is_private_buf(im_buf) ||
               is_private_buf(dr_buf) || is_private_buf(ac_buf) ||
               is_private_buf(sm_buf);
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

bm_status bm_gpu_mcmc_hmc_f32_encode(
    bm_gpu_mcmc *ctx, void *cb_ptr, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *inv_mass_buf, size_t inv_mass_off,
    void *q_init_buf, size_t q_init_off, void *q_final_buf, size_t q_final_off,
    void *draws_buf, size_t draws_off, void *accept_buf, size_t accept_off,
    void *summary_buf, size_t summary_off, const bm_mcmc_hmc_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_hmc_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        resolved_gpu_model rm;
        st = resolve_gpu_model(model, data, ctx->cache->ro_dummy, &rm, NULL);
        if (st != BM_OK) return st;
        id<MTLBuffer> im = (__bridge id<MTLBuffer>)inv_mass_buf;
        id<MTLBuffer> qi = (__bridge id<MTLBuffer>)q_init_buf;
        id<MTLBuffer> qf = (__bridge id<MTLBuffer>)q_final_buf;
        id<MTLBuffer> dr = (__bridge id<MTLBuffer>)draws_buf;
        id<MTLBuffer> ac = (__bridge id<MTLBuffer>)accept_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;
        st = validate_hmc_buffers(model, &rm, params, im, inv_mass_off, qi,
                                  q_init_off, qf, q_final_off, dr, draws_off,
                                  ac, accept_off, sm, summary_off, NULL);
        if (st != BM_OK) return st;

        BmMcmcScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_hmc_range_internal(
            ctx, cb, sc, model, &rm, im, inv_mass_off, qi, q_init_off, qf,
            q_final_off, dr, draws_off, ac, accept_off, sm, summary_off, params,
            0u, params->n_chains, 0);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mcmc_hmc_f32(bm_gpu_mcmc *ctx, const bm_mcmc_model_desc *model,
                              const bm_mcmc_gpu_model *data, void *inv_mass_buf,
                              void *q_init_buf, void *q_final_buf,
                              void *draws_buf, void *accept_buf,
                              const bm_mcmc_hmc_params *params,
                              bm_mcmc_hmc_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_hmc_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        resolved_gpu_model rm;
        bm_mcmc_cpu_model cm;
        st = resolve_gpu_model(model, data, ctx->cache->ro_dummy, &rm, &cm);
        if (st != BM_OK) return st;
        id<MTLBuffer> im = (__bridge id<MTLBuffer>)inv_mass_buf;
        id<MTLBuffer> qi = (__bridge id<MTLBuffer>)q_init_buf;
        id<MTLBuffer> qf = (__bridge id<MTLBuffer>)q_final_buf;
        id<MTLBuffer> dr = (__bridge id<MTLBuffer>)draws_buf;
        id<MTLBuffer> ac = (__bridge id<MTLBuffer>)accept_buf;
        int any_priv = 0;
        st = validate_hmc_buffers(model, &rm, params, im, 0u, qi, 0u, qf, 0u,
                                  dr, 0u, ac, 0u, nil, 0u, &any_priv);
        if (st != BM_OK) return st;

        if ((ctx->mode == BM_MCMC_CPU || ctx->mode == BM_MCMC_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        bm_mcmc_mode eff = ctx->mode;
        if (eff == BM_MCMC_AUTO) {
            if (any_priv) {
                eff = BM_MCMC_GPU;
            } else if (model->kind == BM_MCMC_MODEL_BAYES_LOGREG &&
                       params->n_chains >= 256u && model->n_data >= 1024u) {
                eff = BM_MCMC_HETERO;
            } else if (mcmc_auto_cpu_wins(
                           g_mcmc_cut_hmc, MCMC_CUT_N(g_mcmc_cut_hmc),
                           model->dim, params->threads,
                           (double)params->n_chains)) {
                eff = BM_MCMC_CPU;
            } else {
                eff = BM_MCMC_GPU;
            }
        }
        if (eff == BM_MCMC_CPU) {
            return bm_cpu_mcmc_hmc_f32(
                model, &cm, im != nil ? (const float *)im.contents : NULL,
                (const float *)qi.contents, (float *)qf.contents,
                dr != nil ? (float *)dr.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        const uint32_t C = params->n_chains;
        const uint32_t D = model->dim;
        uint32_t g_chains = C;
        int route = 0, probe = 0;
        const uint64_t skey = shape_key_mcmc(
            (uint32_t)model->kind, C, D,
            model->kind == BM_MCMC_MODEL_BAYES_LOGREG ? model->n_data
                                                      : params->n_leapfrog);
        if (eff == BM_MCMC_HETERO) {
            uint64_t step = cacheline_step_u64((uint64_t)D * sizeof(float));
            if (dr != nil) {
                step = lcm_u64(step,
                               cacheline_step_u64((uint64_t)params->n_draws *
                                                  (uint64_t)D * sizeof(float)));
            }
            if (ac != nil) {
                step = lcm_u64(step, cacheline_step_u64(sizeof(float)));
            }
            if (model->kind == BM_MCMC_MODEL_BAYES_LOGREG && C >= 128u) {
                step = lcm_u64(step, 64ull);
            }
            const double init_f =
                model->kind == BM_MCMC_MODEL_BAYES_LOGREG ? 0.85 : 0.72;
            const double frac = hetero_choose_frac(
                ctx, MCMC_OP_HMC, skey, (double)C * (double)D, init_f, &route,
                &probe);
            if (route == 1) {
                // The CPU alone won the whole-input comparison. That is a route
                // of its own: a fraction of zero cannot express it here, because
                // a zero split means the whole input on the GPU.
                eff = BM_MCMC_CPU;
            } else if (route == 2) {
                // The GPU alone. Forcing it here matters: planning it from the
                // fraction would run a split whenever the fraction is still the
                // default, which leaves the GPU-alone rung unmeasured and the
                // decision comparing the split against the CPU alone.
                g_chains = C;
                eff = BM_MCMC_GPU;
            } else {
                g_chains = plan_aligned_split(C, step, frac);
                if (g_chains == 0u || g_chains >= C) {
                    // Fallback to GPU if shape cannot be split 128B-disjointly.
                    g_chains = C;
                    eff = BM_MCMC_GPU;
                }
            }
        }

        if (eff == BM_MCMC_CPU) {
            const uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_mcmc_hmc_f32(
                model, &cm, im != nil ? (const float *)im.contents : NULL,
                (const float *)qi.contents, (float *)qf.contents,
                dr != nil ? (float *)dr.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL, params, info);
            if (st == BM_OK) {
                hetero_record_arm(ctx, MCMC_OP_HMC, skey, 1,
                                  (double)C * (double)D,
                                  (double)(bm_cpu_now_ns() - t0), probe);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const int want_stat = (info != NULL);
        st = encode_hmc_range_internal(
            ctx, cb, ctx->sync_scratch, model, &rm, im, 0u, qi, 0u, qf, 0u, dr,
            0u, ac, 0u, nil, 0u, params, 0u, g_chains, want_stat);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        double gpu_ns = 0.0;
        double cpu_acc = 0.0, cpu_step = 0.0, cpu_dh = 0.0;
        uint32_t cpu_div = 0u;
        if (eff == BM_MCMC_HETERO && g_chains < C) {
            const int cal_wait =
                want_hetero_cal_wait(ctx, MCMC_OP_HMC, skey) || info != NULL;
            uint64_t sig = 0ull;
            if (!cal_wait) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t commit_ns =
                host_sec_ns(NSProcessInfo.processInfo.systemUptime);
            const uint64_t t_start = bm_cpu_now_ns();
            [cb commit];
            bm_status cst = bm_cpu_mcmc_hmc_range(
                model, &cm, im != nil ? (const float *)im.contents : NULL,
                (const float *)qi.contents, (float *)qf.contents,
                dr != nil ? (float *)dr.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL, params, g_chains, C,
                &cpu_acc, &cpu_step, &cpu_dh, &cpu_div);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_start;
            int gpu_early = 0;
            bm_status gst = BM_OK;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                                   : BM_ERR_GPU;
                if (info != NULL && gst == BM_OK) {
                    const CFTimeInterval gs = cb.GPUStartTime;
                    const CFTimeInterval ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t_start;
            if (gst == BM_OK && cst == BM_OK) {
                hetero_record(ctx, MCMC_OP_HMC, skey,
                              (double)g_chains * (double)D,
                              (double)(C - g_chains) * (double)D, commit_ns, cb,
                              cpu_dur, gpu_wall, cal_wait, gpu_early);
            }
            st = (gst != BM_OK) ? gst : cst;
        } else {
            st = commit_whole_gpu_locked(ctx, cb,
                                         info != NULL ? &gpu_ns : NULL,
                                         MCMC_OP_HMC, skey,
                                         (double)C * (double)D, probe);
        }

        if (st == BM_OK && info != NULL) {
            const float *st_ptr =
                (const float *)ctx->sync_scratch->_sh[MCMC_SC_SH_STAT].contents;
            double acc_s = cpu_acc, step_s = cpu_step, dh_s = cpu_dh;
            uint32_t div_s = cpu_div;
            for (uint32_t i = 0u; i < g_chains; i++) {
                acc_s += (double)st_ptr[(size_t)i * 4u + 0u];
                step_s += (double)st_ptr[(size_t)i * 4u + 1u];
                dh_s += (double)st_ptr[(size_t)i * 4u + 2u];
                const double dv = (double)st_ptr[(size_t)i * 4u + 3u];
                if (isfinite(dv) && dv > 0.0 && dv < 4.2e9) {
                    div_s += (uint32_t)llround(dv);
                }
            }
            const uint64_t total_draws_u64 =
                (uint64_t)C * (uint64_t)params->n_draws;
            const double total_draws = (double)total_draws_u64;
            info->mean_accept_prob = acc_s / (double)C;
            info->mean_step_size = step_s / (double)C;
            info->mean_abs_energy_err =
                total_draws > 0.0 ? (dh_s / total_draws) : 0.0;
            info->divergent_transitions = div_s;
            info->status_flag = ((uint64_t)div_s >= total_draws_u64)
                                    ? BM_MCMC_STATUS_BREAKDOWN
                                    : BM_MCMC_STATUS_OK;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 2. Stack-Free Iterative Multi-Chain NUTS (_encode + Sync GPU/AUTO/CPU/HETERO)
// ---------------------------------------------------------------------------

static bm_status validate_nuts_buffers(
    const bm_mcmc_model_desc *m, const resolved_gpu_model *rm,
    const bm_mcmc_nuts_params *p, id<MTLBuffer> im_buf, size_t im_off,
    id<MTLBuffer> qi_buf, size_t qi_off, id<MTLBuffer> qf_buf, size_t qf_off,
    id<MTLBuffer> dr_buf, size_t dr_off, id<MTLBuffer> ac_buf, size_t ac_off,
    id<MTLBuffer> dp_buf, size_t dp_off, id<MTLBuffer> sm_buf, size_t sm_off,
    int *any_priv_out)
{
    size_t cd = 0u, csd = 0u;
    if (mul_overflow_sz((size_t)p->n_chains, (size_t)m->dim, &cd) ||
        cd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    if (dr_buf != nil &&
        (mul_overflow_sz(cd, (size_t)p->n_draws, &csd) ||
         csd > MCMC_MAX_ELEMS)) {
        return BM_ERR_RANGE;
    }
    const size_t qb = cd * sizeof(float);
    const size_t db = csd * sizeof(float);
    const size_t ab = (size_t)p->n_chains * sizeof(float);
    const size_t dpb = (size_t)p->n_chains * sizeof(uint32_t);
    const size_t mb = (size_t)m->dim * sizeof(float);
    const size_t sb = BM_MCMC_NUTS_SUMMARY_FLOATS * sizeof(float);

    if (!check_range(qi_buf, qi_off, qb, 4u) ||
        !check_range(qf_buf, qf_off, qb, 4u)) {
        return BM_ERR_ARG;
    }
    if (im_buf != nil) {
        if (!check_range(im_buf, im_off, mb, 4u)) return BM_ERR_ARG;
        if (!is_private_buf(im_buf)) {
            const float *im =
                (const float *)((const uint8_t *)im_buf.contents + im_off);
            for (uint32_t j = 0u; j < m->dim; j++) {
                if (!isfinite(im[j]) || !(im[j] > 0.0f)) return BM_ERR_ARG;
            }
        }
    }
    if (dr_buf != nil && !check_range(dr_buf, dr_off, db, 4u))
        return BM_ERR_ARG;
    if (ac_buf != nil && !check_range(ac_buf, ac_off, ab, 4u))
        return BM_ERR_ARG;
    if (dp_buf != nil && !check_range(dp_buf, dp_off, dpb, 4u))
        return BM_ERR_ARG;
    if (sm_buf != nil && !check_range(sm_buf, sm_off, sb, 4u))
        return BM_ERR_ARG;

    id<MTLBuffer> outs[5] = {qf_buf, dr_buf, ac_buf, dp_buf, sm_buf};
    size_t ooffs[5] = {qf_off, dr_off, ac_off, dp_off, sm_off};
    size_t olens[5] = {qb, dr_buf != nil ? db : 0u, ac_buf != nil ? ab : 0u,
                       dp_buf != nil ? dpb : 0u, sm_buf != nil ? sb : 0u};
    for (int i = 0; i < 5; i++) {
        if (outs[i] == nil) continue;
        if (bufs_overlap(outs[i], ooffs[i], olens[i], qi_buf, qi_off, qb) ||
            (im_buf != nil &&
             bufs_overlap(outs[i], ooffs[i], olens[i], im_buf, im_off, mb)) ||
            gpu_model_overlaps(m, rm, outs[i], ooffs[i], olens[i])) {
            return BM_ERR_ARG;
        }
        for (int k = i + 1; k < 5; k++) {
            if (outs[k] != nil &&
                bufs_overlap(outs[i], ooffs[i], olens[i], outs[k], ooffs[k],
                             olens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    int priv = rm->any_private || is_private_buf(qi_buf) ||
               is_private_buf(qf_buf) || is_private_buf(im_buf) ||
               is_private_buf(dr_buf) || is_private_buf(ac_buf) ||
               is_private_buf(dp_buf) || is_private_buf(sm_buf);
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

static bm_status encode_nuts_range_internal(
    bm_gpu_mcmc *eng, id<MTLCommandBuffer> cb, BmMcmcScratch *sc,
    const bm_mcmc_model_desc *m, const resolved_gpu_model *rm,
    id<MTLBuffer> im_buf, size_t im_off, id<MTLBuffer> q_init, size_t qi_off,
    id<MTLBuffer> q_final, size_t qf_off, id<MTLBuffer> draws_buf,
    size_t dr_off, id<MTLBuffer> acc_buf, size_t ac_off, id<MTLBuffer> dep_buf,
    size_t dp_off, id<MTLBuffer> sum_buf, size_t sum_off,
    const bm_mcmc_nuts_params *p, uint32_t c_offset, uint32_t n_chains,
    int stat_to_shared)
{
    mcmc_gpu_cache *cache = eng->cache;
    const uint32_t D = m->dim;
    const int use_reg =
        (D <= 128u && p->max_depth <= 6u &&
         (m->kind == BM_MCMC_MODEL_MVN_DIAG ||
          m->kind == BM_MCMC_MODEL_MVN_PREC ||
          m->kind == BM_MCMC_MODEL_ROSENBROCK ||
          m->kind == BM_MCMC_MODEL_FUNNEL));

    if (use_reg && !check_tg_fit(cache->nuts_reg, 128u))
        return BM_ERR_UNSUPPORTED;
    if (!use_reg && !check_tg_fit(cache->nuts_gen, 32u))
        return BM_ERR_UNSUPPORTED;
    if (sum_buf != nil && !check_tg_fit(cache->nuts_summary, 256u))
        return BM_ERR_UNSUPPORTED;

    const size_t stat_bytes = (size_t)n_chains * 5u * sizeof(float);
    id<MTLBuffer> stat_b = nil;
    if (stat_to_shared) {
        if (!ensure_sh(sc, eng->dev, MCMC_SC_SH_STAT, stat_bytes))
            return BM_ERR_MEMORY;
        stat_b = sc->_sh[MCMC_SC_SH_STAT];
    } else {
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_0, stat_bytes))
            return BM_ERR_MEMORY;
        stat_b = sc->_priv[MCMC_SC_PRIV_0];
    }

    if (!use_reg) {
        const size_t ws_bytes = (size_t)n_chains *
                                (size_t)(15u + 2u * p->max_depth) *
                                (size_t)D * sizeof(float);
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_1, ws_bytes))
            return BM_ERR_MEMORY;
    }

    id<MTLBuffer> dummy_w = nil;
    if (draws_buf == nil || acc_buf == nil || dep_buf == nil) {
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_9, 256u))
            return BM_ERR_MEMORY;
        dummy_w = sc->_priv[MCMC_SC_PRIV_9];
    }

    gpu_mcmc_nuts_p np;
    memset(&np, 0, sizeof np);
    np.m = rm->mp;
    np.n_chains = n_chains;
    np.c_offset = c_offset;
    np.n_draws = p->n_draws;
    np.n_warmup = p->n_warmup;
    np.max_depth = p->max_depth;
    np.step_size = p->step_size;
    np.target_accept = p->target_accept == 0.0f ? 0.80f : p->target_accept;
    np.max_delta_h = p->max_delta_h == 0.0f ? 1000.0f : p->max_delta_h;
    np.seed_lo = (uint32_t)p->seed;
    np.seed_hi = (uint32_t)(p->seed >> 32);
    np.total_chains = p->n_chains;
    if ((p->flags & BM_MCMC_FLAG_ADAPT_STEP) != 0u) np.nflags |= 1u;
    if (im_buf != nil) np.nflags |= 2u;
    if (draws_buf != nil) np.nflags |= 4u;
    if (acc_buf != nil) np.nflags |= 8u;
    if (dep_buf != nil) np.nflags |= 16u;
    if (sum_buf != nil) np.nflags |= 32u;

    id<MTLBuffer> im_bind = im_buf != nil ? im_buf : cache->ro_dummy;
    size_t im_o = im_buf != nil ? im_off : 0u;
    id<MTLBuffer> dr_bind = draws_buf != nil ? draws_buf : dummy_w;
    size_t dr_o = draws_buf != nil ? dr_off : 0u;
    id<MTLBuffer> ac_bind = acc_buf != nil ? acc_buf : dummy_w;
    size_t ac_o = acc_buf != nil ? ac_off : 0u;
    id<MTLBuffer> dp_bind = dep_buf != nil ? dep_buf : dummy_w;
    size_t dp_o = dep_buf != nil ? dp_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (use_reg) {
        [enc setComputePipelineState:cache->nuts_reg];
        [enc setBytes:&np length:sizeof np atIndex:0u];
        [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
        [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
        [enc setBuffer:im_bind offset:im_o atIndex:3u];
        [enc setBuffer:q_init offset:qi_off atIndex:4u];
        [enc setBuffer:q_final offset:qf_off atIndex:5u];
        [enc setBuffer:dr_bind offset:dr_o atIndex:6u];
        [enc setBuffer:ac_bind offset:ac_o atIndex:7u];
        [enc setBuffer:dp_bind offset:dp_o atIndex:8u];
        [enc setBuffer:stat_b offset:0u atIndex:9u];
        const NSUInteger ntg = (n_chains + 3u) / 4u;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:cache->nuts_gen];
        [enc setBytes:&np length:sizeof np atIndex:0u];
        [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
        [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
        [enc setBuffer:rm->x_data offset:rm->x_off atIndex:3u];
        [enc setBuffer:rm->y_data offset:rm->y_off atIndex:4u];
        [enc setBuffer:rm->gmm_means offset:rm->gm_off atIndex:5u];
        [enc setBuffer:rm->gmm_iv offset:rm->giv_off atIndex:6u];
        [enc setBuffer:rm->gmm_lw offset:rm->glw_off atIndex:7u];
        [enc setBuffer:im_bind offset:im_o atIndex:8u];
        [enc setBuffer:q_init offset:qi_off atIndex:9u];
        [enc setBuffer:q_final offset:qf_off atIndex:10u];
        [enc setBuffer:dr_bind offset:dr_o atIndex:11u];
        [enc setBuffer:ac_bind offset:ac_o atIndex:12u];
        [enc setBuffer:dp_bind offset:dp_o atIndex:13u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:14u];
        [enc setBuffer:stat_b offset:0u atIndex:15u];
        [enc dispatchThreadgroups:MTLSizeMake(n_chains, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    if (sum_buf != nil) {
        uint32_t cd[2] = {n_chains, p->n_draws};
        [enc setComputePipelineState:cache->nuts_summary];
        [enc setBuffer:stat_b offset:0u atIndex:0u];
        [enc setBuffer:sum_buf offset:sum_off atIndex:1u];
        [enc setBytes:cd length:sizeof cd atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mcmc_nuts_f32_encode(
    bm_gpu_mcmc *ctx, void *cb_ptr, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *inv_mass_buf, size_t inv_mass_off,
    void *q_init_buf, size_t q_init_off, void *q_final_buf, size_t q_final_off,
    void *draws_buf, size_t draws_off, void *accept_buf, size_t accept_off,
    void *depth_buf, size_t depth_off, void *summary_buf, size_t summary_off,
    const bm_mcmc_nuts_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_nuts_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        resolved_gpu_model rm;
        st = resolve_gpu_model(model, data, ctx->cache->ro_dummy, &rm, NULL);
        if (st != BM_OK) return st;
        id<MTLBuffer> im = (__bridge id<MTLBuffer>)inv_mass_buf;
        id<MTLBuffer> qi = (__bridge id<MTLBuffer>)q_init_buf;
        id<MTLBuffer> qf = (__bridge id<MTLBuffer>)q_final_buf;
        id<MTLBuffer> dr = (__bridge id<MTLBuffer>)draws_buf;
        id<MTLBuffer> ac = (__bridge id<MTLBuffer>)accept_buf;
        id<MTLBuffer> dp = (__bridge id<MTLBuffer>)depth_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;
        st = validate_nuts_buffers(model, &rm, params, im, inv_mass_off, qi,
                                   q_init_off, qf, q_final_off, dr, draws_off,
                                   ac, accept_off, dp, depth_off, sm,
                                   summary_off, NULL);
        if (st != BM_OK) return st;

        BmMcmcScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_nuts_range_internal(
            ctx, cb, sc, model, &rm, im, inv_mass_off, qi, q_init_off, qf,
            q_final_off, dr, draws_off, ac, accept_off, dp, depth_off, sm,
            summary_off, params, 0u, params->n_chains, 0);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mcmc_nuts_f32(bm_gpu_mcmc *ctx,
                               const bm_mcmc_model_desc *model,
                               const bm_mcmc_gpu_model *data,
                               void *inv_mass_buf, void *q_init_buf,
                               void *q_final_buf, void *draws_buf,
                               void *accept_buf, void *depth_buf,
                               const bm_mcmc_nuts_params *params,
                               bm_mcmc_nuts_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_nuts_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        resolved_gpu_model rm;
        bm_mcmc_cpu_model cm;
        st = resolve_gpu_model(model, data, ctx->cache->ro_dummy, &rm, &cm);
        if (st != BM_OK) return st;
        id<MTLBuffer> im = (__bridge id<MTLBuffer>)inv_mass_buf;
        id<MTLBuffer> qi = (__bridge id<MTLBuffer>)q_init_buf;
        id<MTLBuffer> qf = (__bridge id<MTLBuffer>)q_final_buf;
        id<MTLBuffer> dr = (__bridge id<MTLBuffer>)draws_buf;
        id<MTLBuffer> ac = (__bridge id<MTLBuffer>)accept_buf;
        id<MTLBuffer> dp = (__bridge id<MTLBuffer>)depth_buf;
        int any_priv = 0;
        st = validate_nuts_buffers(model, &rm, params, im, 0u, qi, 0u, qf, 0u,
                                   dr, 0u, ac, 0u, dp, 0u, nil, 0u, &any_priv);
        if (st != BM_OK) return st;

        if ((ctx->mode == BM_MCMC_CPU || ctx->mode == BM_MCMC_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        bm_mcmc_mode eff = ctx->mode;
        if (eff == BM_MCMC_AUTO) {
            if (any_priv) {
                eff = BM_MCMC_GPU;
            } else if (mcmc_auto_cpu_wins(
                           g_mcmc_cut_nuts, MCMC_CUT_N(g_mcmc_cut_nuts),
                           model->dim, params->threads,
                           (double)params->n_chains)) {
                eff = BM_MCMC_CPU;
            } else if (params->n_chains >= 256u) {
                eff = BM_MCMC_HETERO;
            } else {
                eff = BM_MCMC_GPU;
            }
        }
        if (eff == BM_MCMC_CPU) {
            return bm_cpu_mcmc_nuts_f32(
                model, &cm, im != nil ? (const float *)im.contents : NULL,
                (const float *)qi.contents, (float *)qf.contents,
                dr != nil ? (float *)dr.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL,
                dp != nil ? (uint32_t *)dp.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        const uint32_t C = params->n_chains;
        const uint32_t D = model->dim;
        uint32_t g_chains = C;
        int route = 0, probe = 0;
        const uint64_t skey =
            shape_key_mcmc((uint32_t)model->kind, C, D, params->max_depth);
        if (eff == BM_MCMC_HETERO) {
            uint64_t step = cacheline_step_u64((uint64_t)D * sizeof(float));
            if (dr != nil) {
                step = lcm_u64(step,
                               cacheline_step_u64((uint64_t)params->n_draws *
                                                  (uint64_t)D * sizeof(float)));
            }
            if (ac != nil || dp != nil) {
                step = lcm_u64(step, cacheline_step_u64(sizeof(float)));
            }
            const double frac = hetero_choose_frac(
                ctx, MCMC_OP_NUTS, skey, (double)C * (double)D, 0.72, &route,
                &probe);
            if (route == 1) {
                eff = BM_MCMC_CPU;
            } else if (route == 2) {
                g_chains = C;
                eff = BM_MCMC_GPU;
            } else {
                g_chains = plan_aligned_split(C, step, frac);
                if (g_chains == 0u || g_chains >= C) {
                    g_chains = C;
                    eff = BM_MCMC_GPU;
                }
            }
        }

        if (eff == BM_MCMC_CPU) {
            const uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_mcmc_nuts_f32(
                model, &cm, im != nil ? (const float *)im.contents : NULL,
                (const float *)qi.contents, (float *)qf.contents,
                dr != nil ? (float *)dr.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL,
                dp != nil ? (uint32_t *)dp.contents : NULL, params, info);
            if (st == BM_OK) {
                hetero_record_arm(ctx, MCMC_OP_NUTS, skey, 1,
                                  (double)C * (double)D,
                                  (double)(bm_cpu_now_ns() - t0), probe);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const int want_stat = (info != NULL);
        st = encode_nuts_range_internal(
            ctx, cb, ctx->sync_scratch, model, &rm, im, 0u, qi, 0u, qf, 0u, dr,
            0u, ac, 0u, dp, 0u, nil, 0u, params, 0u, g_chains, want_stat);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        double gpu_ns = 0.0;
        double cpu_acc = 0.0, cpu_dep = 0.0, cpu_stp = 0.0, cpu_eps = 0.0;
        uint32_t cpu_div = 0u;
        if (eff == BM_MCMC_HETERO && g_chains < C) {
            const int cal_wait =
                want_hetero_cal_wait(ctx, MCMC_OP_NUTS, skey) || info != NULL;
            uint64_t sig = 0ull;
            if (!cal_wait) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t commit_ns =
                host_sec_ns(NSProcessInfo.processInfo.systemUptime);
            const uint64_t t_start = bm_cpu_now_ns();
            [cb commit];
            bm_status cst = bm_cpu_mcmc_nuts_range(
                model, &cm, im != nil ? (const float *)im.contents : NULL,
                (const float *)qi.contents, (float *)qf.contents,
                dr != nil ? (float *)dr.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL,
                dp != nil ? (uint32_t *)dp.contents : NULL, params, g_chains, C,
                &cpu_acc, &cpu_dep, &cpu_stp, &cpu_eps, &cpu_div);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_start;
            int gpu_early = 0;
            bm_status gst = BM_OK;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                                   : BM_ERR_GPU;
                if (info != NULL && gst == BM_OK) {
                    const CFTimeInterval gs = cb.GPUStartTime;
                    const CFTimeInterval ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t_start;
            if (gst == BM_OK && cst == BM_OK) {
                hetero_record(ctx, MCMC_OP_NUTS, skey,
                              (double)g_chains * (double)D,
                              (double)(C - g_chains) * (double)D, commit_ns, cb,
                              cpu_dur, gpu_wall, cal_wait, gpu_early);
            }
            st = (gst != BM_OK) ? gst : cst;
        } else {
            st = commit_whole_gpu_locked(ctx, cb,
                                         info != NULL ? &gpu_ns : NULL,
                                         MCMC_OP_NUTS, skey,
                                         (double)C * (double)D, probe);
        }

        if (st == BM_OK && info != NULL) {
            const float *st_ptr =
                (const float *)ctx->sync_scratch->_sh[MCMC_SC_SH_STAT].contents;
            double acc_s = cpu_acc, dep_s = cpu_dep, stp_s = cpu_stp,
                   eps_s = cpu_eps;
            uint32_t div_s = cpu_div;
            for (uint32_t i = 0u; i < g_chains; i++) {
                acc_s += (double)st_ptr[(size_t)i * 5u + 0u];
                dep_s += (double)st_ptr[(size_t)i * 5u + 1u];
                stp_s += (double)st_ptr[(size_t)i * 5u + 2u];
                const double dv = (double)st_ptr[(size_t)i * 5u + 3u];
                if (isfinite(dv) && dv > 0.0 && dv < 4.2e9) {
                    div_s += (uint32_t)llround(dv);
                }
                eps_s += (double)st_ptr[(size_t)i * 5u + 4u];
            }
            const uint64_t total_draws_u64 =
                (uint64_t)C * (uint64_t)params->n_draws;
            const double total_draws = (double)total_draws_u64;
            info->mean_accept_prob = acc_s / (double)C;
            info->mean_tree_depth =
                total_draws > 0.0 ? (dep_s / total_draws) : 0.0;
            info->mean_leapfrog_steps =
                total_draws > 0.0 ? (stp_s / total_draws) : 0.0;
            info->mean_step_size = eps_s / (double)C;
            info->divergent_transitions = div_s;
            info->status_flag = ((uint64_t)div_s >= total_draws_u64)
                                    ? BM_MCMC_STATUS_BREAKDOWN
                                    : BM_MCMC_STATUS_OK;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
// ---------------------------------------------------------------------------
// 3. Zero-Materialization SVGD (_encode + Sync GPU/AUTO/CPU/HETERO)
// ---------------------------------------------------------------------------

static bm_status validate_svgd_buffers(
    const bm_mcmc_model_desc *m, const resolved_gpu_model *rm,
    const bm_mcmc_svgd_params *p, id<MTLBuffer> xi_buf, size_t xi_off,
    id<MTLBuffer> xf_buf, size_t xf_off, id<MTLBuffer> acc_buf, size_t acc_off,
    id<MTLBuffer> sm_buf, size_t sm_off, int *any_priv_out)
{
    size_t md = 0u;
    if (mul_overflow_sz((size_t)p->n_particles, (size_t)m->dim, &md) ||
        md > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    const size_t xb = md * sizeof(float);
    const size_t sb = BM_MCMC_SVGD_SUMMARY_FLOATS * sizeof(float);
    if (!check_range(xi_buf, xi_off, xb, 4u) ||
        !check_range(xf_buf, xf_off, xb, 4u)) {
        return BM_ERR_ARG;
    }
    if (acc_buf != nil && !check_range(acc_buf, acc_off, xb, 4u))
        return BM_ERR_ARG;
    if (sm_buf != nil && !check_range(sm_buf, sm_off, sb, 4u))
        return BM_ERR_ARG;

    id<MTLBuffer> outs[3] = {xf_buf, acc_buf, sm_buf};
    size_t ooffs[3] = {xf_off, acc_off, sm_off};
    size_t olens[3] = {xb, acc_buf != nil ? xb : 0u, sm_buf != nil ? sb : 0u};
    for (int i = 0; i < 3; i++) {
        if (outs[i] == nil) continue;
        if (bufs_overlap(outs[i], ooffs[i], olens[i], xi_buf, xi_off, xb) ||
            gpu_model_overlaps(m, rm, outs[i], ooffs[i], olens[i])) {
            return BM_ERR_ARG;
        }
        for (int k = i + 1; k < 3; k++) {
            if (outs[k] != nil &&
                bufs_overlap(outs[i], ooffs[i], olens[i], outs[k], ooffs[k],
                             olens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    int priv = rm->any_private || is_private_buf(xi_buf) ||
               is_private_buf(xf_buf) || is_private_buf(acc_buf) ||
               is_private_buf(sm_buf);
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

static bm_status encode_svgd_internal(
    bm_gpu_mcmc *eng, id<MTLCommandBuffer> cb, BmMcmcScratch *sc,
    const bm_mcmc_model_desc *m, const resolved_gpu_model *rm,
    id<MTLBuffer> xi_buf, size_t xi_off, id<MTLBuffer> xf_buf, size_t xf_off,
    id<MTLBuffer> acc_buf, size_t acc_off, id<MTLBuffer> sm_buf, size_t sm_off,
    const bm_mcmc_svgd_params *p, int meta_to_shared)
{
    mcmc_gpu_cache *cache = eng->cache;
    const uint32_t M = p->n_particles;
    const uint32_t D = m->dim;
    const int use_flash64 = (D <= 64u && M >= 32u);
    const int use_flash128 = (D > 64u && D <= 128u && M >= 32u);
    const int use_flash = use_flash64 || use_flash128;
    const int use_flash_lr =
        (m->kind == BM_MCMC_MODEL_BAYES_LOGREG && D <= 128u && M >= 16u &&
         m->n_data >= 32u);
    const int use_mvn_eval =
        (m->kind == BM_MCMC_MODEL_MVN_PREC && D <= 128u && M >= 32u);
    const int lr_is_64 = (D <= 64u);

    if (!check_tg_fit(cache->zero_f32, 256u) ||
        !check_tg_fit(cache->zero_u32, 256u) ||
        !check_tg_fit(cache->svgd_eval, 128u) ||
        (use_mvn_eval && !check_tg_fit(cache->svgd_eval_mvn, 256u)) ||
        (p->bandwidth == 0.0f && M >= 2u &&
         !check_tg_fit(cache->svgd_med_d2, 256u)) ||
        !check_tg_fit(cache->svgd_h_mean, 256u) ||
        !check_tg_fit(cache->svgd_prep_xv, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (use_flash64 && !check_tg_fit(cache->svgd_flash64, 64u))
        return BM_ERR_UNSUPPORTED;
    if (use_flash128 && !check_tg_fit(cache->svgd_flash128, 256u))
        return BM_ERR_UNSUPPORTED;
    if (!use_flash && !check_tg_fit(cache->svgd_generic, 128u))
        return BM_ERR_UNSUPPORTED;
    if (use_flash_lr &&
        ((lr_is_64 && !check_tg_fit(cache->logreg_flash64, 128u)) ||
         (!lr_is_64 && !check_tg_fit(cache->logreg_flash128, 256u))))
        return BM_ERR_UNSUPPORTED;

    // Pre-allocate ALL scratch BEFORE opening any encoder!
    const size_t md_bytes = (size_t)M * (size_t)D * sizeof(float);
    const size_t m_bytes = (size_t)M * sizeof(float);
    const size_t d_bytes = (size_t)D * sizeof(float);
    const size_t d2_bytes = 8192u * sizeof(uint32_t);

    if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_0, md_bytes) || // G / V
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_1, md_bytes) || // X_hat
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_2, m_bytes) ||  // U
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_3, m_bytes) ||  // norm2
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_4, d_bytes) ||  // x_mean
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_5, d2_bytes) || // dummy/d2
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_6,
                     p->n_iters > 1u ? md_bytes : 64u) || // X ping-pong A
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_7,
                     (p->opt != BM_MCMC_SVGD_OPT_SGD && acc_buf == nil)
                         ? md_bytes
                         : 64u) || // internal acc_buf
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_8,
                     p->n_iters > 2u ? md_bytes : 64u) || // X ping-pong B
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_10, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> meta_b = nil;
    id<MTLBuffer> phi2_b = nil;
    id<MTLBuffer> nf_b = nil;
    if (meta_to_shared) {
        if (!ensure_sh(sc, eng->dev, MCMC_SC_SH_META, 64u) ||
            !ensure_sh(sc, eng->dev, MCMC_SC_SH_STAT, 64u) ||
            !ensure_sh(sc, eng->dev, MCMC_SC_SH_EXTRA, 64u)) {
            return BM_ERR_MEMORY;
        }
        meta_b = sc->_sh[MCMC_SC_SH_META];
        phi2_b = sc->_sh[MCMC_SC_SH_STAT];
        nf_b = sc->_sh[MCMC_SC_SH_EXTRA];
    } else {
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_9, 256u))
            return BM_ERR_MEMORY;
        meta_b = sc->_priv[MCMC_SC_PRIV_9]; // [0..15] meta, [64..67] phi2, [128..131] nf
        phi2_b = sc->_priv[MCMC_SC_PRIV_9];
        nf_b = sc->_priv[MCMC_SC_PRIV_9];
    }
    const size_t phi2_off = meta_to_shared ? 0u : 64u;
    const size_t nf_off = meta_to_shared ? 0u : 128u;

    id<MTLBuffer> acc_use = acc_buf != nil ? acc_buf : sc->_priv[MCMC_SC_PRIV_7];
    const size_t acc_use_off = acc_buf != nil ? acc_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    // Zero meta / phi2 / nf / internal acc_buf on GPU.
    encode_zero_f32(enc, cache, meta_b, meta_to_shared ? 4u : 64u);
    if (meta_to_shared) {
        encode_zero_f32(enc, cache, phi2_b, 1u);
        encode_zero_u32(enc, cache, nf_b, 1u);
    }
    if (p->opt != BM_MCMC_SVGD_OPT_SGD && acc_buf == nil) {
        encode_zero_f32(enc, cache, sc->_priv[MCMC_SC_PRIV_7], M * D);
    }

    gpu_mcmc_svgd_p sp;
    memset(&sp, 0, sizeof sp);
    sp.m = rm->mp;
    sp.n_particles = M;
    sp.i_start = 0u;
    sp.i_end = M;
    sp.opt = (uint32_t)p->opt;
    sp.step_size = p->step_size;
    sp.fixed_h = p->bandwidth;
    sp.rms_alpha = p->rms_alpha == 0.0f ? 0.9f : p->rms_alpha;
    sp.rms_eps = p->rms_eps == 0.0f ? 1e-6f : p->rms_eps;
    if (acc_buf != nil) sp.sflags |= 1u;
    if (sm_buf != nil) sp.sflags |= 4u;

    const NSUInteger eval_tgs = (M + 3u) / 4u;
    const NSUInteger flash_tgs =
        use_flash64 ? ((M + 31u) / 32u) : ((M + 63u) / 64u);
    const NSUInteger flash_tg = use_flash64 ? 64u : 256u;

    for (uint32_t it = 0u; it < p->n_iters; it++) {
        sp.iter_idx = it;
        if (it + 1u == p->n_iters) sp.sflags |= 2u;
        else sp.sflags &= ~2u;

        id<MTLBuffer> x_in = nil;
        size_t x_in_off = 0u;
        id<MTLBuffer> x_out = nil;
        size_t x_out_off = 0u;
        if (it == 0u) {
            x_in = xi_buf;
            x_in_off = xi_off;
        } else {
            x_in = ((it & 1u) == 1u) ? sc->_priv[MCMC_SC_PRIV_6]
                                     : sc->_priv[MCMC_SC_PRIV_8];
        }
        if (it + 1u == p->n_iters) {
            x_out = xf_buf;
            x_out_off = xf_off;
        } else {
            x_out = ((it & 1u) == 0u) ? sc->_priv[MCMC_SC_PRIV_6]
                                      : sc->_priv[MCMC_SC_PRIV_8];
        }

        // 1. Evaluate potential U and grad U -> priv_2, priv_0.
        if (use_flash_lr) {
            const uint32_t c_tgs = (M + 63u) / 64u;
            gpu_mcmc_logreg_p lp = {M, D, m->n_data, 1u, m->prior_prec, 1u, 0u,
                                    0u};
            [enc setComputePipelineState:lr_is_64 ? cache->logreg_flash64
                                                  : cache->logreg_flash128];
            [enc setBytes:&lp length:sizeof lp atIndex:0u];
            [enc setBuffer:rm->x_data offset:rm->x_off atIndex:1u];
            [enc setBuffer:rm->y_data offset:rm->y_off atIndex:2u];
            [enc setBuffer:x_in offset:x_in_off atIndex:3u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:5u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_10] offset:0u atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(c_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(lr_is_64 ? 128u : 256u, 1u,
                                                  1u)];
        } else if (use_mvn_eval) {
            [enc setComputePipelineState:cache->svgd_eval_mvn];
            [enc setBytes:&sp length:sizeof sp atIndex:0u];
            [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
            [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
            [enc setBuffer:x_in offset:x_in_off atIndex:3u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:5u];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:cache->svgd_eval];
            [enc setBytes:&sp length:sizeof sp atIndex:0u];
            [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
            [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
            [enc setBuffer:rm->x_data offset:rm->x_off atIndex:3u];
            [enc setBuffer:rm->y_data offset:rm->y_off atIndex:4u];
            [enc setBuffer:rm->gmm_means offset:rm->gm_off atIndex:5u];
            [enc setBuffer:rm->gmm_iv offset:rm->giv_off atIndex:6u];
            [enc setBuffer:rm->gmm_lw offset:rm->glw_off atIndex:7u];
            [enc setBuffer:x_in offset:x_in_off atIndex:8u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:9u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:10u];
            [enc dispatchThreadgroups:MTLSizeMake(eval_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }

        // 2. Bandwidth h, particle mean x_mean, and mean_u.
        if (p->bandwidth == 0.0f && M >= 2u) {
            const uint32_t pn = M < 128u ? M : 128u;
            const uint32_t n_pairs = (pn * (pn - 1u)) >> 1u;
            [enc setComputePipelineState:cache->svgd_med_d2];
            [enc setBytes:&sp length:sizeof sp atIndex:0u];
            [enc setBuffer:x_in offset:x_in_off atIndex:1u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_5] offset:0u atIndex:2u];
            [enc dispatchThreads:MTLSizeMake(n_pairs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(
                                          n_pairs < 256u ? n_pairs : 256u, 1u,
                                          1u)];
        }
        [enc setComputePipelineState:cache->svgd_h_mean];
        [enc setBytes:&sp length:sizeof sp atIndex:0u];
        [enc setBuffer:x_in offset:x_in_off atIndex:1u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:2u];
        [enc setBuffer:meta_b offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_4] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_5] offset:0u atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 3. Prep X_hat, norm2, V = -G - (2/h) * X.
        [enc setComputePipelineState:cache->svgd_prep_xv];
        [enc setBytes:&sp length:sizeof sp atIndex:0u];
        [enc setBuffer:x_in offset:x_in_off atIndex:1u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_4] offset:0u atIndex:3u];
        [enc setBuffer:meta_b offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_3] offset:0u atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(eval_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        // 4. Online zero-materialization SVGD step.
        if (use_flash) {
            [enc setComputePipelineState:use_flash64 ? cache->svgd_flash64
                                                     : cache->svgd_flash128];
            [enc setBytes:&sp length:sizeof sp atIndex:0u];
            [enc setBuffer:x_in offset:x_in_off atIndex:1u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_3] offset:0u atIndex:4u];
            [enc setBuffer:meta_b offset:0u atIndex:5u];
            [enc setBuffer:x_out offset:x_out_off atIndex:6u];
            [enc setBuffer:acc_use offset:acc_use_off atIndex:7u];
            [enc setBuffer:phi2_b offset:phi2_off atIndex:8u];
            [enc setBuffer:nf_b offset:nf_off atIndex:9u];
            [enc dispatchThreadgroups:MTLSizeMake(flash_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(flash_tg, 1u, 1u)];
        } else {
            [enc setComputePipelineState:cache->svgd_generic];
            [enc setBytes:&sp length:sizeof sp atIndex:0u];
            [enc setBuffer:x_in offset:x_in_off atIndex:1u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:2u];
            [enc setBuffer:meta_b offset:0u atIndex:3u];
            [enc setBuffer:x_out offset:x_out_off atIndex:4u];
            [enc setBuffer:acc_use offset:acc_use_off atIndex:5u];
            [enc setBuffer:phi2_b offset:phi2_off atIndex:6u];
            [enc setBuffer:nf_b offset:nf_off atIndex:7u];
            [enc dispatchThreadgroups:MTLSizeMake(eval_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    }

    if (sm_buf != nil) {
        uint32_t md_u[2] = {M, D};
        [enc setComputePipelineState:cache->svgd_summary];
        [enc setBuffer:meta_b offset:0u atIndex:0u];
        [enc setBuffer:phi2_b offset:phi2_off atIndex:1u];
        [enc setBuffer:nf_b offset:nf_off atIndex:2u];
        [enc setBuffer:sm_buf offset:sm_off atIndex:3u];
        [enc setBytes:md_u length:sizeof md_u atIndex:4u];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mcmc_svgd_f32_encode(
    bm_gpu_mcmc *ctx, void *cb_ptr, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *x_init_buf, size_t x_init_off,
    void *x_final_buf, size_t x_final_off, void *acc_io_buf, size_t acc_io_off,
    void *summary_buf, size_t summary_off, const bm_mcmc_svgd_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_svgd_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        resolved_gpu_model rm;
        st = resolve_gpu_model(model, data, ctx->cache->ro_dummy, &rm, NULL);
        if (st != BM_OK) return st;
        id<MTLBuffer> xi = (__bridge id<MTLBuffer>)x_init_buf;
        id<MTLBuffer> xf = (__bridge id<MTLBuffer>)x_final_buf;
        id<MTLBuffer> ac = (__bridge id<MTLBuffer>)acc_io_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;
        st = validate_svgd_buffers(model, &rm, params, xi, x_init_off, xf,
                                   x_final_off, ac, acc_io_off, sm, summary_off,
                                   NULL);
        if (st != BM_OK) return st;

        BmMcmcScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_svgd_internal(ctx, cb, sc, model, &rm, xi, x_init_off, xf,
                                  x_final_off, ac, acc_io_off, sm, summary_off,
                                  params, 0);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mcmc_svgd_f32(bm_gpu_mcmc *ctx,
                               const bm_mcmc_model_desc *model,
                               const bm_mcmc_gpu_model *data, void *x_init_buf,
                               void *x_final_buf, void *acc_io_buf,
                               const bm_mcmc_svgd_params *params,
                               bm_mcmc_svgd_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_svgd_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        resolved_gpu_model rm;
        bm_mcmc_cpu_model cm;
        st = resolve_gpu_model(model, data, ctx->cache->ro_dummy, &rm, &cm);
        if (st != BM_OK) return st;
        id<MTLBuffer> xi = (__bridge id<MTLBuffer>)x_init_buf;
        id<MTLBuffer> xf = (__bridge id<MTLBuffer>)x_final_buf;
        id<MTLBuffer> ac = (__bridge id<MTLBuffer>)acc_io_buf;
        int any_priv = 0;
        st = validate_svgd_buffers(model, &rm, params, xi, 0u, xf, 0u, ac, 0u,
                                   nil, 0u, &any_priv);
        if (st != BM_OK) return st;

        if ((ctx->mode == BM_MCMC_CPU || ctx->mode == BM_MCMC_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        bm_mcmc_mode eff = ctx->mode;
        if (eff == BM_MCMC_AUTO) {
            if (any_priv) {
                eff = BM_MCMC_GPU;
            } else if (mcmc_auto_cpu_wins(
                           g_mcmc_cut_svgd, MCMC_CUT_N(g_mcmc_cut_svgd),
                           model->dim, params->threads,
                           (double)params->n_particles)) {
                eff = BM_MCMC_CPU;
            } else {
                eff = BM_MCMC_GPU;
            }
        }
        if (eff == BM_MCMC_CPU) {
            return bm_cpu_mcmc_svgd_f32(
                model, &cm, (const float *)xi.contents, (float *)xf.contents,
                ac != nil ? (float *)ac.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        const uint32_t M = params->n_particles;
        const uint32_t D = model->dim;
        const uint64_t step = cacheline_step_u64((uint64_t)D * sizeof(float));
        const uint64_t skey = shape_key_mcmc((uint32_t)model->kind, M, D,
                                             params->n_iters);
        int route = 0, probe = 0;

        const uint64_t t_call0 = bm_cpu_now_ns();
        if (eff == BM_MCMC_HETERO && (uint64_t)M >= 2ull * step) {
            const double frac = hetero_choose_frac(
                ctx, MCMC_OP_SVGD, skey, (double)M * (double)M * (double)D,
                0.85, &route, &probe);
            if (route == 1) {
                const uint64_t t0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_mcmc_svgd_f32(
                    model, &cm, (const float *)xi.contents,
                    (float *)xf.contents,
                    ac != nil ? (float *)ac.contents : NULL, params, info);
                if (cst == BM_OK) {
                    hetero_record_arm(ctx, MCMC_OP_SVGD, skey, 1,
                                      (double)M * (double)M * (double)D,
                                      (double)(bm_cpu_now_ns() - t0), probe);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }
            const uint32_t g_m = (route == 0)
                                     ? plan_aligned_split(M, step, frac)
                                     : 0u;
            if (g_m > 0u && g_m < M) {
                BmMcmcScratch *sc = ctx->sync_scratch;
                const size_t md_bytes = (size_t)M * (size_t)D * sizeof(float);
                const size_t md_aligned = (md_bytes + 127u) & ~(size_t)127u;
                const size_t m_bytes = (size_t)M * sizeof(float);
                const size_t d_bytes = (size_t)D * sizeof(float);
                const int use_flash64 = (D <= 64u && M >= 32u);
                const int use_flash128 = (D > 64u && D <= 128u && M >= 32u);
                const int use_flash = use_flash64 || use_flash128;
                if (!check_tg_fit(ctx->cache->svgd_eval, 128u) ||
                    (params->bandwidth == 0.0f && M >= 2u &&
                     !check_tg_fit(ctx->cache->svgd_med_d2, 256u)) ||
                    !check_tg_fit(ctx->cache->svgd_h_mean, 256u) ||
                    !check_tg_fit(ctx->cache->svgd_prep_xv, 128u) ||
                    (use_flash64 &&
                     !check_tg_fit(ctx->cache->svgd_flash64, 64u)) ||
                    (use_flash128 &&
                     !check_tg_fit(ctx->cache->svgd_flash128, 256u)) ||
                    (!use_flash &&
                     !check_tg_fit(ctx->cache->svgd_generic, 128u))) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_UNSUPPORTED;
                }
                if (!ensure_sh(sc, ctx->dev, MCMC_SC_SH_STAT,
                               md_aligned + md_bytes + 128u) || // V_cur + X_ping (128B aligned)
                    !ensure_sh(sc, ctx->dev, MCMC_SC_SH_META,
                               128u + (ac == nil &&
                                               params->opt != BM_MCMC_SVGD_OPT_SGD
                                           ? md_bytes
                                           : 128u)) ||
                    !ensure_sh(sc, ctx->dev, MCMC_SC_SH_EXTRA, md_bytes) ||
                    !ensure_priv(sc, ctx->dev, MCMC_SC_PRIV_1, md_bytes) ||
                    !ensure_priv(sc, ctx->dev, MCMC_SC_PRIV_2, m_bytes) ||
                    !ensure_priv(sc, ctx->dev, MCMC_SC_PRIV_3, m_bytes) ||
                    !ensure_priv(sc, ctx->dev, MCMC_SC_PRIV_4, d_bytes) ||
                    !ensure_priv(sc, ctx->dev, MCMC_SC_PRIV_5,
                                 8192u * sizeof(float))) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                // Shared buffers (strictly 128-byte cache-line separated):
                // sh[0]: [0..md_bytes) = V_buf, [md_aligned..] = X_ping
                // sh[1]: [0..15] meta, [16..19] phi2, [32..35] nf, [128..] acc
                // sh[2]: X_pong
                id<MTLBuffer> v_sh = sc->_sh[MCMC_SC_SH_STAT];
                id<MTLBuffer> meta_sh = sc->_sh[MCMC_SC_SH_META];
                id<MTLBuffer> xpong_sh = sc->_sh[MCMC_SC_SH_EXTRA];
                id<MTLBuffer> acc_use = ac != nil ? ac : meta_sh;
                const size_t acc_off_use = ac != nil ? 0u : 128u;
                memset(meta_sh.contents, 0, 128u);
                if (ac == nil && params->opt != BM_MCMC_SVGD_OPT_SGD) {
                    memset((uint8_t *)meta_sh.contents + 128u, 0, md_bytes);
                }
                double total_gpu_ns = 0.0;
                double last_cpu_phi2 = 0.0;
                uint32_t any_cpu_nf = 0u;
                gpu_mcmc_svgd_p sp;
                memset(&sp, 0, sizeof sp);
                sp.m = rm.mp;
                sp.n_particles = M;
                sp.opt = (uint32_t)params->opt;
                sp.step_size = params->step_size;
                sp.fixed_h = params->bandwidth;
                sp.rms_alpha =
                    params->rms_alpha == 0.0f ? 0.9f : params->rms_alpha;
                sp.rms_eps = params->rms_eps == 0.0f ? 1e-6f : params->rms_eps;
                const NSUInteger eval_tgs = (M + 3u) / 4u;

                for (uint32_t it = 0u; it < params->n_iters; it++) {
                    id<MTLBuffer> x_in = nil;
                    size_t x_in_off = 0u;
                    id<MTLBuffer> x_out = nil;
                    size_t x_out_off = 0u;
                    if (it == 0u) {
                        x_in = xi;
                        x_in_off = 0u;
                    } else if ((it & 1u) == 1u) {
                        x_in = v_sh;
                        x_in_off = md_aligned;
                    } else {
                        x_in = xpong_sh;
                        x_in_off = 0u;
                    }
                    if (it + 1u == params->n_iters) {
                        x_out = xf;
                        x_out_off = 0u;
                    } else if ((it & 1u) == 0u) {
                        x_out = v_sh;
                        x_out_off = md_aligned;
                    } else {
                        x_out = xpong_sh;
                        x_out_off = 0u;
                    }

                    sp.iter_idx = it;
                    sp.i_start = 0u;
                    sp.i_end = g_m;
                    if (it + 1u == params->n_iters) sp.sflags |= 2u;
                    else sp.sflags &= ~2u;

                    // Phase A: GPU computes U, G, h, X_hat, V, norm2.
                    id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                    if (cb1 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    id<MTLComputeCommandEncoder> e1 =
                        [cb1 computeCommandEncoder];
                    if (e1 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    [e1 setComputePipelineState:ctx->cache->svgd_eval];
                    [e1 setBytes:&sp length:sizeof sp atIndex:0u];
                    [e1 setBuffer:rm.mu offset:rm.mu_off atIndex:1u];
                    [e1 setBuffer:rm.prec offset:rm.prec_off atIndex:2u];
                    [e1 setBuffer:rm.x_data offset:rm.x_off atIndex:3u];
                    [e1 setBuffer:rm.y_data offset:rm.y_off atIndex:4u];
                    [e1 setBuffer:rm.gmm_means offset:rm.gm_off atIndex:5u];
                    [e1 setBuffer:rm.gmm_iv offset:rm.giv_off atIndex:6u];
                    [e1 setBuffer:rm.gmm_lw offset:rm.glw_off atIndex:7u];
                    [e1 setBuffer:x_in offset:x_in_off atIndex:8u];
                    [e1 setBuffer:sc->_priv[MCMC_SC_PRIV_2]
                           offset:0u
                          atIndex:9u];
                    [e1 setBuffer:v_sh offset:0u atIndex:10u];
                    [e1 dispatchThreadgroups:MTLSizeMake(eval_tgs, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                    if (params->bandwidth == 0.0f && M >= 2u) {
                        const uint32_t pn = M < 128u ? M : 128u;
                        const uint32_t n_pairs = (pn * (pn - 1u)) >> 1u;
                        [e1 setComputePipelineState:ctx->cache->svgd_med_d2];
                        [e1 setBytes:&sp length:sizeof sp atIndex:0u];
                        [e1 setBuffer:x_in offset:x_in_off atIndex:1u];
                        [e1 setBuffer:sc->_priv[MCMC_SC_PRIV_5]
                               offset:0u
                              atIndex:2u];
                        [e1 dispatchThreads:MTLSizeMake(n_pairs, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(n_pairs < 256u
                                                                  ? n_pairs
                                                                  : 256u,
                                                              1u, 1u)];
                    }
                    [e1 setComputePipelineState:ctx->cache->svgd_h_mean];
                    [e1 setBytes:&sp length:sizeof sp atIndex:0u];
                    [e1 setBuffer:x_in offset:x_in_off atIndex:1u];
                    [e1 setBuffer:sc->_priv[MCMC_SC_PRIV_2]
                           offset:0u
                          atIndex:2u];
                    [e1 setBuffer:meta_sh offset:0u atIndex:3u];
                    [e1 setBuffer:sc->_priv[MCMC_SC_PRIV_4]
                           offset:0u
                          atIndex:4u];
                    [e1 setBuffer:sc->_priv[MCMC_SC_PRIV_5]
                           offset:0u
                          atIndex:5u];
                    [e1 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                    [e1 setComputePipelineState:ctx->cache->svgd_prep_xv];
                    [e1 setBytes:&sp length:sizeof sp atIndex:0u];
                    [e1 setBuffer:x_in offset:x_in_off atIndex:1u];
                    [e1 setBuffer:v_sh offset:0u atIndex:2u];
                    [e1 setBuffer:sc->_priv[MCMC_SC_PRIV_4]
                           offset:0u
                          atIndex:3u];
                    [e1 setBuffer:meta_sh offset:0u atIndex:4u];
                    [e1 setBuffer:sc->_priv[MCMC_SC_PRIV_1]
                           offset:0u
                          atIndex:5u];
                    [e1 setBuffer:v_sh offset:0u atIndex:6u];
                    [e1 setBuffer:sc->_priv[MCMC_SC_PRIV_3]
                           offset:0u
                          atIndex:7u];
                    [e1 dispatchThreadgroups:MTLSizeMake(eval_tgs, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [e1 endEncoding];
                    st = commit_and_wait_locked(
                        ctx, cb1, 0, info != NULL ? &total_gpu_ns : NULL);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                    const float cur_h = ((const float *)meta_sh.contents)[0];

                    // Phase B: GPU updates [0, g_m) concurrently with CPU [g_m, M).
                    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                    if (cb2 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    id<MTLComputeCommandEncoder> e2 =
                        [cb2 computeCommandEncoder];
                    if (e2 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    if (use_flash) {
                        [e2 setComputePipelineState:use_flash64
                                                        ? ctx->cache->svgd_flash64
                                                        : ctx->cache->svgd_flash128];
                        [e2 setBytes:&sp length:sizeof sp atIndex:0u];
                        [e2 setBuffer:x_in offset:x_in_off atIndex:1u];
                        [e2 setBuffer:sc->_priv[MCMC_SC_PRIV_1]
                               offset:0u
                              atIndex:2u];
                        [e2 setBuffer:v_sh offset:0u atIndex:3u];
                        [e2 setBuffer:sc->_priv[MCMC_SC_PRIV_3]
                               offset:0u
                              atIndex:4u];
                        [e2 setBuffer:meta_sh offset:0u atIndex:5u];
                        [e2 setBuffer:x_out offset:x_out_off atIndex:6u];
                        [e2 setBuffer:acc_use offset:acc_off_use atIndex:7u];
                        [e2 setBuffer:meta_sh offset:16u atIndex:8u];
                        [e2 setBuffer:meta_sh offset:32u atIndex:9u];
                        [e2 dispatchThreadgroups:MTLSizeMake(
                                                     use_flash64
                                                         ? ((g_m + 31u) / 32u)
                                                         : ((g_m + 63u) / 64u),
                                                     1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(
                                                      use_flash64 ? 64u : 256u,
                                                      1u, 1u)];
                    } else {
                        [e2 setComputePipelineState:ctx->cache->svgd_generic];
                        [e2 setBytes:&sp length:sizeof sp atIndex:0u];
                        [e2 setBuffer:x_in offset:x_in_off atIndex:1u];
                        [e2 setBuffer:v_sh offset:0u atIndex:2u];
                        [e2 setBuffer:meta_sh offset:0u atIndex:3u];
                        [e2 setBuffer:x_out offset:x_out_off atIndex:4u];
                        [e2 setBuffer:acc_use offset:acc_off_use atIndex:5u];
                        [e2 setBuffer:meta_sh offset:16u atIndex:6u];
                        [e2 setBuffer:meta_sh offset:32u atIndex:7u];
                        [e2 dispatchThreadgroups:MTLSizeMake((g_m + 3u) / 4u,
                                                             1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    }
                    [e2 endEncoding];
                    const int cal_wait =
                        want_hetero_cal_wait(ctx, MCMC_OP_SVGD, skey) ||
                        info != NULL;
                    uint64_t sig = 0ull;
                    if (!cal_wait) {
                        sig = ++ctx->signal;
                        [cb2 encodeSignalEvent:ctx->event value:sig];
                    }
                    const uint64_t commit_ns =
                        host_sec_ns(NSProcessInfo.processInfo.systemUptime);
                    const uint64_t t_start = bm_cpu_now_ns();
                    [cb2 commit];
                    const float *x_in_ptr =
                        (const float *)((const uint8_t *)x_in.contents +
                                        x_in_off);
                    float *x_out_ptr =
                        (float *)((uint8_t *)x_out.contents + x_out_off);
                    float *acc_ptr =
                        params->opt != BM_MCMC_SVGD_OPT_SGD
                            ? (float *)((uint8_t *)acc_use.contents +
                                        acc_off_use)
                            : NULL;
                    double c_phi2 = 0.0;
                    uint32_t c_nf = 0u;
                    bm_status cst = bm_cpu_mcmc_svgd_iter_range(
                        x_in_ptr, (const float *)v_sh.contents, x_out_ptr,
                        acc_ptr, M, D, g_m, M, cur_h, params, it, &c_phi2,
                        &c_nf);
                    const uint64_t cpu_dur = bm_cpu_now_ns() - t_start;
                    any_cpu_nf |= c_nf;
                    if (it + 1u == params->n_iters) last_cpu_phi2 = c_phi2;
                    int gpu_early = 0;
                    bm_status gst = BM_OK;
                    if (cal_wait) {
                        [cb2 waitUntilCompleted];
                        gst = cb2.status == MTLCommandBufferStatusCompleted
                                  ? BM_OK
                                  : BM_ERR_GPU;
                        if (info != NULL && gst == BM_OK) {
                            const CFTimeInterval gs = cb2.GPUStartTime;
                            const CFTimeInterval ge = cb2.GPUEndTime;
                            if (ge > gs && gs > 0.0)
                                total_gpu_ns += (ge - gs) * 1e9;
                        }
                    } else {
                        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                        gst = wait_event_spin(ctx, sig);
                        if (gst == BM_OK &&
                            cb2.status == MTLCommandBufferStatusError)
                            gst = BM_ERR_GPU;
                    }
                    // gpu_wall_ns is 0 on purpose: this runs once per
                    // iteration, so it is not the call's wall and must not
                    // become the split's sample (see below).
                    if (gst == BM_OK && cst == BM_OK) {
                        hetero_record(ctx, MCMC_OP_SVGD, skey,
                                      (double)g_m * (double)M * (double)D,
                                      (double)(M - g_m) * (double)M * (double)D,
                                      commit_ns, cb2, cpu_dur, 0ull, cal_wait,
                                      gpu_early);
                    }
                    st = gst != BM_OK ? gst : cst;
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                }
                if (info != NULL) {
                    const float *mp = (const float *)meta_sh.contents;
                    const uint32_t gpu_nf =
                        *(const uint32_t *)((const uint8_t *)meta_sh.contents +
                                            32u);
                    const double tot_p2 = (double)mp[4] + last_cpu_phi2;
                    info->final_bandwidth = (double)mp[0];
                    info->final_grad_rms =
                        sqrt(tot_p2 / ((double)M * (double)D));
                    info->mean_potential = (double)mp[1];
                    info->status_flag =
                        (gpu_nf != 0u || any_cpu_nf != 0u || mp[3] != 0.0f ||
                         !isfinite(info->final_grad_rms))
                            ? BM_MCMC_STATUS_BREAKDOWN
                            : BM_MCMC_STATUS_OK;
                    info->gpu_ns = total_gpu_ns;
                }
                hetero_record_split_wall(ctx, MCMC_OP_SVGD, skey,
                                         (double)(bm_cpu_now_ns() - t_call0));
                pthread_mutex_unlock(&ctx->lock);
                return BM_OK;
            }
        }

        // Pure GPU single-command-buffer SVGD.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const int want_meta = (info != NULL);
        st = encode_svgd_internal(ctx, cb, ctx->sync_scratch, model, &rm, xi,
                                  0u, xf, 0u, ac, 0u, nil, 0u, params,
                                  want_meta);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_whole_gpu_locked(
            ctx, cb, info != NULL ? &gpu_ns : NULL, MCMC_OP_SVGD, skey,
            (double)M * (double)M * (double)D, probe);
        if (st == BM_OK && info != NULL) {
            const float *mp =
                (const float *)ctx->sync_scratch->_sh[MCMC_SC_SH_META].contents;
            const float p2 =
                ((const float *)ctx->sync_scratch->_sh[MCMC_SC_SH_STAT]
                     .contents)[0];
            const uint32_t nf =
                ((const uint32_t *)ctx->sync_scratch->_sh[MCMC_SC_SH_EXTRA]
                     .contents)[0];
            info->final_bandwidth = (double)mp[0];
            info->final_grad_rms =
                sqrt((double)p2 / ((double)M * (double)D));
            info->mean_potential = (double)mp[1];
            info->status_flag =
                (nf != 0u || mp[3] != 0.0f || !isfinite(info->final_grad_rms))
                    ? BM_MCMC_STATUS_BREAKDOWN
                    : BM_MCMC_STATUS_OK;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 4. Parallel-Tempering Replica-Exchange MALA (_encode + Sync GPU/AUTO/CPU/HETERO)
// ---------------------------------------------------------------------------

static bm_status validate_pt_buffers(
    const bm_mcmc_model_desc *m, const resolved_gpu_model *rm,
    const bm_mcmc_pt_mala_params *p, id<MTLBuffer> b_buf, size_t b_off,
    id<MTLBuffer> st_buf, size_t st_off, id<MTLBuffer> qi_buf, size_t qi_off,
    id<MTLBuffer> qf_buf, size_t qf_off, id<MTLBuffer> cd_buf, size_t cd_off,
    id<MTLBuffer> ac_buf, size_t ac_off, id<MTLBuffer> sw_buf, size_t sw_off,
    id<MTLBuffer> sm_buf, size_t sm_off, int *any_priv_out)
{
    const uint32_t C = p->n_ensembles;
    const uint32_t R = p->n_replicas;
    const uint32_t D = m->dim;
    size_t cr = 0u, crd = 0u, csd = 0u;
    if (mul_overflow_sz((size_t)C, (size_t)R, &cr) ||
        mul_overflow_sz(cr, (size_t)D, &crd) || crd > MCMC_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    if (cd_buf != nil) {
        size_t cs = 0u;
        if (mul_overflow_sz((size_t)C, (size_t)p->n_steps, &cs) ||
            mul_overflow_sz(cs, (size_t)D, &csd) || csd > MCMC_MAX_ELEMS) {
            return BM_ERR_RANGE;
        }
    }
    const size_t qb = crd * sizeof(float);
    const size_t cb = csd * sizeof(float);
    const size_t ab = cr * sizeof(float);
    const size_t rb = (size_t)R * sizeof(float);
    const size_t swb = R > 1u ? (size_t)(R - 1u) * sizeof(float) : 0u;
    const size_t sb = BM_MCMC_PT_SUMMARY_FLOATS * sizeof(float);

    if (!check_range(qi_buf, qi_off, qb, 4u) ||
        !check_range(qf_buf, qf_off, qb, 4u)) {
        return BM_ERR_ARG;
    }
    if (b_buf != nil) {
        if (!check_range(b_buf, b_off, rb, 4u)) return BM_ERR_ARG;
        if (!is_private_buf(b_buf)) {
            const float *bv =
                (const float *)((const uint8_t *)b_buf.contents + b_off);
            if (!isfinite(bv[0]) || fabsf(bv[0] - 1.0f) > 1e-5f)
                return BM_ERR_ARG;
            for (uint32_t r = 1u; r < R; r++) {
                if (!isfinite(bv[r]) || !(bv[r] > 0.0f) ||
                    !(bv[r] < bv[r - 1u])) {
                    return BM_ERR_ARG;
                }
            }
        }
    }
    if (st_buf != nil) {
        if (!check_range(st_buf, st_off, rb, 4u)) return BM_ERR_ARG;
        if (!is_private_buf(st_buf)) {
            const float *sv =
                (const float *)((const uint8_t *)st_buf.contents + st_off);
            for (uint32_t r = 0u; r < R; r++) {
                if (!isfinite(sv[r]) || !(sv[r] > 0.0f)) return BM_ERR_ARG;
                const float s2 = sv[r] * sv[r];
                if (!isfinite(s2) || !(s2 > 0.0f) || !isfinite(0.5f / s2)) {
                    return BM_ERR_RANGE;
                }
            }
        }
    } else if (b_buf != nil && !is_private_buf(b_buf)) {
        const float *bv =
            (const float *)((const uint8_t *)b_buf.contents + b_off);
        for (uint32_t r = 0u; r < R; r++) {
            const float s = p->step_size / sqrtf(bv[r]);
            const float s2 = s * s;
            if (!isfinite(s2) || !(s2 > 0.0f) || !isfinite(0.5f / s2)) {
                return BM_ERR_RANGE;
            }
        }
    }
    if (cd_buf != nil && !check_range(cd_buf, cd_off, cb, 4u))
        return BM_ERR_ARG;
    if (ac_buf != nil && !check_range(ac_buf, ac_off, ab, 4u))
        return BM_ERR_ARG;
    if (sw_buf != nil && swb > 0u && !check_range(sw_buf, sw_off, swb, 4u))
        return BM_ERR_ARG;
    if (sm_buf != nil && !check_range(sm_buf, sm_off, sb, 4u))
        return BM_ERR_ARG;

    id<MTLBuffer> outs[5] = {qf_buf, cd_buf, ac_buf, swb > 0u ? sw_buf : nil,
                             sm_buf};
    size_t ooffs[5] = {qf_off, cd_off, ac_off, sw_off, sm_off};
    size_t olens[5] = {qb, cd_buf != nil ? cb : 0u, ac_buf != nil ? ab : 0u,
                       sw_buf != nil ? swb : 0u, sm_buf != nil ? sb : 0u};
    for (int i = 0; i < 5; i++) {
        if (outs[i] == nil || olens[i] == 0u) continue;
        if (bufs_overlap(outs[i], ooffs[i], olens[i], qi_buf, qi_off, qb) ||
            (b_buf != nil &&
             bufs_overlap(outs[i], ooffs[i], olens[i], b_buf, b_off, rb)) ||
            (st_buf != nil &&
             bufs_overlap(outs[i], ooffs[i], olens[i], st_buf, st_off, rb)) ||
            gpu_model_overlaps(m, rm, outs[i], ooffs[i], olens[i])) {
            return BM_ERR_ARG;
        }
        for (int k = i + 1; k < 5; k++) {
            if (outs[k] != nil && olens[k] > 0u &&
                bufs_overlap(outs[i], ooffs[i], olens[i], outs[k], ooffs[k],
                             olens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    int priv = rm->any_private || is_private_buf(b_buf) ||
               is_private_buf(st_buf) || is_private_buf(qi_buf) ||
               is_private_buf(qf_buf) || is_private_buf(cd_buf) ||
               is_private_buf(ac_buf) || is_private_buf(sw_buf) ||
               is_private_buf(sm_buf);
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

static bm_status encode_pt_range_internal(
    bm_gpu_mcmc *eng, id<MTLCommandBuffer> cb, BmMcmcScratch *sc,
    const bm_mcmc_model_desc *m, const resolved_gpu_model *rm,
    id<MTLBuffer> b_buf, size_t b_off, id<MTLBuffer> st_buf, size_t st_off,
    id<MTLBuffer> qi_buf, size_t qi_off, id<MTLBuffer> qf_buf, size_t qf_off,
    id<MTLBuffer> cd_buf, size_t cd_off, id<MTLBuffer> ac_buf, size_t ac_off,
    id<MTLBuffer> sw_buf, size_t sw_off, id<MTLBuffer> sm_buf, size_t sm_off,
    const bm_mcmc_pt_mala_params *p, uint32_t e_offset, uint32_t n_ensembles,
    int stat_to_shared)
{
    mcmc_gpu_cache *cache = eng->cache;
    const uint32_t R = p->n_replicas;
    const uint32_t D = m->dim;
    const int can_fuse =
        (R <= 32u && D <= 128u && m->kind != BM_MCMC_MODEL_BAYES_LOGREG &&
         check_tg_fit(cache->pt_fused, (NSUInteger)R * 32u));

    if (!check_tg_fit(cache->pt_ladders, 64u) ||
        !check_tg_fit(cache->zero_u32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!can_fuse && (!check_tg_fit(cache->pt_gen_init, 32u) ||
                      !check_tg_fit(cache->pt_gen_step, 32u) ||
                      !check_tg_fit(cache->pt_gen_swap, 128u) ||
                      !check_tg_fit(cache->pt_gen_cold, 256u) ||
                      !check_tg_fit(cache->pt_gen_finish, 256u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if ((sm_buf != nil || (sw_buf != nil && R > 1u)) &&
        !check_tg_fit(cache->pt_summary, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    // Pre-allocate ALL scratch BEFORE opening any encoder!
    const size_t r_bytes = (size_t)R * sizeof(float);
    const size_t sw_u32_bytes = (size_t)(R > 1u ? R : 1u) * sizeof(uint32_t);
    const size_t ens_bytes = (size_t)n_ensembles * 3u * sizeof(float);

    if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_0, r_bytes) ||      // betas
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_1, r_bytes) ||      // steps
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_9, 256u)) {         // dummy_w
        return BM_ERR_MEMORY;
    }
    id<MTLBuffer> ens_stat_b = nil;
    id<MTLBuffer> sw_acc_b = nil;
    id<MTLBuffer> sw_att_b = nil;
    if (stat_to_shared) {
        if (!ensure_sh(sc, eng->dev, MCMC_SC_SH_STAT, ens_bytes) ||
            !ensure_sh(sc, eng->dev, MCMC_SC_SH_META, sw_u32_bytes) ||
            !ensure_sh(sc, eng->dev, MCMC_SC_SH_EXTRA, sw_u32_bytes)) {
            return BM_ERR_MEMORY;
        }
        ens_stat_b = sc->_sh[MCMC_SC_SH_STAT];
        sw_acc_b = sc->_sh[MCMC_SC_SH_META];
        sw_att_b = sc->_sh[MCMC_SC_SH_EXTRA];
    } else {
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_2, ens_bytes) ||
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_3, sw_u32_bytes) ||
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_4, sw_u32_bytes)) {
            return BM_ERR_MEMORY;
        }
        ens_stat_b = sc->_priv[MCMC_SC_PRIV_2];
        sw_acc_b = sc->_priv[MCMC_SC_PRIV_3];
        sw_att_b = sc->_priv[MCMC_SC_PRIV_4];
    }

    if (!can_fuse) {
        const size_t cr = (size_t)n_ensembles * (size_t)R;
        const size_t crd_b = cr * (size_t)D * sizeof(float);
        const size_t cr_b = cr * sizeof(float);
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_5, 2u * crd_b) || // q_work, g_work
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_6, 3u * crd_b) || // q_tmp, g_tmp, z_tmp
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_7, 2u * cr_b) ||  // u_work, rep_acc
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_8,
                         2u * cr * sizeof(uint32_t) + 64u)) { // s2t, t2s, nf
            return BM_ERR_MEMORY;
        }
    }

    gpu_mcmc_pt_p pp;
    memset(&pp, 0, sizeof pp);
    pp.m = rm->mp;
    pp.n_ensembles = n_ensembles;
    pp.e_offset = e_offset;
    pp.n_replicas = R;
    pp.n_steps = p->n_steps;
    pp.n_warmup = p->n_warmup;
    pp.swap_interval = p->swap_interval == 0u ? 1u : p->swap_interval;
    pp.step_size = p->step_size;
    pp.min_beta = p->min_beta == 0.0f ? 0.05f : p->min_beta;
    pp.seed_lo = (uint32_t)p->seed;
    pp.seed_hi = (uint32_t)(p->seed >> 32);
    pp.total_ensembles = p->n_ensembles;
    if (b_buf != nil) pp.pflags |= 1u;
    if (st_buf != nil) pp.pflags |= 2u;
    if (cd_buf != nil) pp.pflags |= 4u;
    if (ac_buf != nil) pp.pflags |= 8u;
    if (sw_buf != nil && R > 1u) pp.pflags |= 16u;
    if (sm_buf != nil) pp.pflags |= 32u;

    id<MTLBuffer> dummy_w = sc->_priv[MCMC_SC_PRIV_9];
    id<MTLBuffer> cd_bind = cd_buf != nil ? cd_buf : dummy_w;
    size_t cd_o = cd_buf != nil ? cd_off : 0u;
    id<MTLBuffer> ac_bind = ac_buf != nil ? ac_buf : dummy_w;
    size_t ac_o = ac_buf != nil ? ac_off : 0u;
    id<MTLBuffer> sw_bind = (sw_buf != nil && R > 1u) ? sw_buf : dummy_w;
    size_t sw_o = (sw_buf != nil && R > 1u) ? sw_off : 0u;
    id<MTLBuffer> sm_bind = sm_buf != nil ? sm_buf : dummy_w;
    size_t sm_o = sm_buf != nil ? sm_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    // 1. Build betas and step_sizes ladders + zero swap counters.
    [enc setComputePipelineState:cache->pt_ladders];
    [enc setBytes:&pp length:sizeof pp atIndex:0u];
    [enc setBuffer:b_buf != nil ? b_buf : cache->ro_dummy
            offset:b_buf != nil ? b_off : 0u
           atIndex:1u];
    [enc setBuffer:st_buf != nil ? st_buf : cache->ro_dummy
            offset:st_buf != nil ? st_off : 0u
           atIndex:2u];
    [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(R, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(R < 64u ? R : 64u, 1u, 1u)];

    encode_zero_u32(enc, cache, sw_acc_b, R > 1u ? R : 1u);
    encode_zero_u32(enc, cache, sw_att_b, R > 1u ? R : 1u);

    if (can_fuse) {
        [enc setComputePipelineState:cache->pt_fused];
        [enc setBytes:&pp length:sizeof pp atIndex:0u];
        [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
        [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
        [enc setBuffer:rm->gmm_means offset:rm->gm_off atIndex:3u];
        [enc setBuffer:rm->gmm_iv offset:rm->giv_off atIndex:4u];
        [enc setBuffer:rm->gmm_lw offset:rm->glw_off atIndex:5u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:7u];
        [enc setBuffer:qi_buf offset:qi_off atIndex:8u];
        [enc setBuffer:qf_buf offset:qf_off atIndex:9u];
        [enc setBuffer:cd_bind offset:cd_o atIndex:10u];
        [enc setBuffer:ac_bind offset:ac_o atIndex:11u];
        [enc setBuffer:sw_acc_b offset:0u atIndex:12u];
        [enc setBuffer:sw_att_b offset:0u atIndex:13u];
        [enc setBuffer:ens_stat_b offset:0u atIndex:14u];
        [enc dispatchThreadgroups:MTLSizeMake(n_ensembles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)R * 32u, 1u, 1u)];
    } else {
        const size_t cr = (size_t)n_ensembles * (size_t)R;
        const size_t crd_b = cr * (size_t)D * sizeof(float);
        const size_t cr_b = cr * sizeof(float);
        const size_t cr_u32 = cr * sizeof(uint32_t);
        id<MTLBuffer> qg_w = sc->_priv[MCMC_SC_PRIV_5];
        id<MTLBuffer> tmp_w = sc->_priv[MCMC_SC_PRIV_6];
        id<MTLBuffer> ua_w = sc->_priv[MCMC_SC_PRIV_7];
        id<MTLBuffer> idx_w = sc->_priv[MCMC_SC_PRIV_8];

        encode_zero_u32(enc, cache, idx_w, (uint32_t)(2u * cr + 16u));

        [enc setComputePipelineState:cache->pt_gen_init];
        [enc setBytes:&pp length:sizeof pp atIndex:0u];
        [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
        [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
        [enc setBuffer:rm->x_data offset:rm->x_off atIndex:3u];
        [enc setBuffer:rm->y_data offset:rm->y_off atIndex:4u];
        [enc setBuffer:rm->gmm_means offset:rm->gm_off atIndex:5u];
        [enc setBuffer:rm->gmm_iv offset:rm->giv_off atIndex:6u];
        [enc setBuffer:rm->gmm_lw offset:rm->glw_off atIndex:7u];
        [enc setBuffer:qi_buf offset:qi_off atIndex:8u];
        [enc setBuffer:qg_w offset:0u atIndex:9u];
        [enc setBuffer:qg_w offset:crd_b atIndex:10u];
        [enc setBuffer:ua_w offset:0u atIndex:11u];
        [enc setBuffer:idx_w offset:0u atIndex:12u];
        [enc setBuffer:idx_w offset:cr_u32 atIndex:13u];
        [enc setBuffer:ua_w offset:cr_b atIndex:14u];
        [enc dispatchThreadgroups:MTLSizeMake(cr, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        const uint32_t total_steps = p->n_warmup + p->n_steps;
        uint32_t swap_cycle = 0u;
        for (uint32_t t = 0u; t < total_steps; t++) {
            pp.step_idx = t;
            [enc setComputePipelineState:cache->pt_gen_step];
            [enc setBytes:&pp length:sizeof pp atIndex:0u];
            [enc setBuffer:rm->mu offset:rm->mu_off atIndex:1u];
            [enc setBuffer:rm->prec offset:rm->prec_off atIndex:2u];
            [enc setBuffer:rm->x_data offset:rm->x_off atIndex:3u];
            [enc setBuffer:rm->y_data offset:rm->y_off atIndex:4u];
            [enc setBuffer:rm->gmm_means offset:rm->gm_off atIndex:5u];
            [enc setBuffer:rm->gmm_iv offset:rm->giv_off atIndex:6u];
            [enc setBuffer:rm->gmm_lw offset:rm->glw_off atIndex:7u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:8u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:9u];
            [enc setBuffer:qg_w offset:0u atIndex:10u];
            [enc setBuffer:qg_w offset:crd_b atIndex:11u];
            [enc setBuffer:ua_w offset:0u atIndex:12u];
            [enc setBuffer:tmp_w offset:0u atIndex:13u];
            [enc setBuffer:tmp_w offset:crd_b atIndex:14u];
            [enc setBuffer:tmp_w offset:2u * crd_b atIndex:15u];
            [enc setBuffer:idx_w offset:0u atIndex:16u];
            [enc setBuffer:ua_w offset:cr_b atIndex:17u];
            [enc setBuffer:idx_w offset:2u * cr_u32 atIndex:18u];
            [enc dispatchThreadgroups:MTLSizeMake(cr, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

            if (R >= 2u && ((t + 1u) % pp.swap_interval) == 0u) {
                pp.swap_parity = swap_cycle & 1u;
                swap_cycle++;
                const uint32_t pairs_per_e = (R - pp.swap_parity) >> 1u;
                if (pairs_per_e > 0u) {
                    const uint32_t tot_p = n_ensembles * pairs_per_e;
                    [enc setComputePipelineState:cache->pt_gen_swap];
                    [enc setBytes:&pp length:sizeof pp atIndex:0u];
                    [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0]
                            offset:0u
                           atIndex:1u];
                    [enc setBuffer:ua_w offset:0u atIndex:2u];
                    [enc setBuffer:idx_w offset:0u atIndex:3u];
                    [enc setBuffer:idx_w offset:cr_u32 atIndex:4u];
                    [enc setBuffer:sw_acc_b offset:0u atIndex:5u];
                    [enc setBuffer:sw_att_b offset:0u atIndex:6u];
                    [enc dispatchThreads:MTLSizeMake(tot_p, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(
                                                  tot_p < 128u ? tot_p : 128u,
                                                  1u, 1u)];
                }
            }
            if (cd_buf != nil && t >= p->n_warmup) {
                const uint32_t ed = n_ensembles * D;
                [enc setComputePipelineState:cache->pt_gen_cold];
                [enc setBytes:&pp length:sizeof pp atIndex:0u];
                [enc setBuffer:qg_w offset:0u atIndex:1u];
                [enc setBuffer:idx_w offset:cr_u32 atIndex:2u];
                [enc setBuffer:cd_buf offset:cd_off atIndex:3u];
                [enc dispatchThreads:MTLSizeMake(ed, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(ed < 256u ? ed : 256u,
                                                      1u, 1u)];
            }
        }
        const uint32_t tot_fin = (uint32_t)(cr * (size_t)D);
        [enc setComputePipelineState:cache->pt_gen_finish];
        [enc setBytes:&pp length:sizeof pp atIndex:0u];
        [enc setBuffer:qg_w offset:0u atIndex:1u];
        [enc setBuffer:ua_w offset:0u atIndex:2u];
        [enc setBuffer:idx_w offset:cr_u32 atIndex:3u];
        [enc setBuffer:ua_w offset:cr_b atIndex:4u];
        [enc setBuffer:idx_w offset:2u * cr_u32 atIndex:5u];
        [enc setBuffer:qf_buf offset:qf_off atIndex:6u];
        [enc setBuffer:ac_bind offset:ac_o atIndex:7u];
        [enc setBuffer:ens_stat_b offset:0u atIndex:8u];
        [enc dispatchThreads:MTLSizeMake(tot_fin, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tot_fin < 256u ? tot_fin : 256u,
                                              1u, 1u)];
    }

    if ((sw_buf != nil && R > 1u) || sm_buf != nil) {
        [enc setComputePipelineState:cache->pt_summary];
        [enc setBytes:&pp length:sizeof pp atIndex:0u];
        [enc setBuffer:ens_stat_b offset:0u atIndex:1u];
        [enc setBuffer:sw_acc_b offset:0u atIndex:2u];
        [enc setBuffer:sw_att_b offset:0u atIndex:3u];
        [enc setBuffer:sw_bind offset:sw_o atIndex:4u];
        [enc setBuffer:sm_bind offset:sm_o atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mcmc_pt_mala_f32_encode(
    bm_gpu_mcmc *ctx, void *cb_ptr, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *betas_buf, size_t betas_off,
    void *step_sizes_buf, size_t step_sizes_off, void *q_init_buf,
    size_t q_init_off, void *q_final_buf, size_t q_final_off,
    void *cold_draws_buf, size_t cold_draws_off, void *accept_buf,
    size_t accept_off, void *swap_rate_buf, size_t swap_rate_off,
    void *summary_buf, size_t summary_off,
    const bm_mcmc_pt_mala_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_pt_mala_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        resolved_gpu_model rm;
        st = resolve_gpu_model(model, data, ctx->cache->ro_dummy, &rm, NULL);
        if (st != BM_OK) return st;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)betas_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)step_sizes_buf;
        id<MTLBuffer> qi = (__bridge id<MTLBuffer>)q_init_buf;
        id<MTLBuffer> qf = (__bridge id<MTLBuffer>)q_final_buf;
        id<MTLBuffer> cd = (__bridge id<MTLBuffer>)cold_draws_buf;
        id<MTLBuffer> ac = (__bridge id<MTLBuffer>)accept_buf;
        id<MTLBuffer> sw = (__bridge id<MTLBuffer>)swap_rate_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;
        st = validate_pt_buffers(model, &rm, params, bb, betas_off, sb,
                                 step_sizes_off, qi, q_init_off, qf,
                                 q_final_off, cd, cold_draws_off, ac,
                                 accept_off, sw, swap_rate_off, sm, summary_off,
                                 NULL);
        if (st != BM_OK) return st;

        BmMcmcScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_pt_range_internal(
            ctx, cb, sc, model, &rm, bb, betas_off, sb, step_sizes_off, qi,
            q_init_off, qf, q_final_off, cd, cold_draws_off, ac, accept_off, sw,
            swap_rate_off, sm, summary_off, params, 0u, params->n_ensembles, 0);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mcmc_pt_mala_f32(
    bm_gpu_mcmc *ctx, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *betas_buf, void *step_sizes_buf,
    void *q_init_buf, void *q_final_buf, void *cold_draws_buf, void *accept_buf,
    void *swap_rate_buf, const bm_mcmc_pt_mala_params *params,
    bm_mcmc_pt_mala_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_pt_mala_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        resolved_gpu_model rm;
        bm_mcmc_cpu_model cm;
        st = resolve_gpu_model(model, data, ctx->cache->ro_dummy, &rm, &cm);
        if (st != BM_OK) return st;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)betas_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)step_sizes_buf;
        id<MTLBuffer> qi = (__bridge id<MTLBuffer>)q_init_buf;
        id<MTLBuffer> qf = (__bridge id<MTLBuffer>)q_final_buf;
        id<MTLBuffer> cd = (__bridge id<MTLBuffer>)cold_draws_buf;
        id<MTLBuffer> ac = (__bridge id<MTLBuffer>)accept_buf;
        id<MTLBuffer> sw = (__bridge id<MTLBuffer>)swap_rate_buf;
        int any_priv = 0;
        st = validate_pt_buffers(model, &rm, params, bb, 0u, sb, 0u, qi, 0u, qf,
                                 0u, cd, 0u, ac, 0u, sw, 0u, nil, 0u,
                                 &any_priv);
        if (st != BM_OK) return st;

        if ((ctx->mode == BM_MCMC_CPU || ctx->mode == BM_MCMC_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        bm_mcmc_mode eff = ctx->mode;
        if (eff == BM_MCMC_AUTO) {
            if (any_priv) {
                eff = BM_MCMC_GPU;
            } else if (mcmc_auto_cpu_wins(
                           g_mcmc_cut_pt, MCMC_CUT_N(g_mcmc_cut_pt),
                           model->dim, params->threads,
                           (double)params->n_ensembles)) {
                eff = BM_MCMC_CPU;
            } else {
                eff = BM_MCMC_GPU;
            }
        }
        if (eff == BM_MCMC_CPU) {
            return bm_cpu_mcmc_pt_mala_f32(
                model, &cm, bb != nil ? (const float *)bb.contents : NULL,
                sb != nil ? (const float *)sb.contents : NULL,
                (const float *)qi.contents, (float *)qf.contents,
                cd != nil ? (float *)cd.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL,
                sw != nil ? (float *)sw.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        const uint32_t C = params->n_ensembles;
        const uint32_t R = params->n_replicas;
        const uint32_t D = model->dim;
        uint32_t g_ens = C;
        int route = 0, probe = 0;
        const uint64_t skey = shape_key_mcmc((uint32_t)model->kind, C, R, D);
        if (eff == BM_MCMC_HETERO) {
            uint64_t step =
                cacheline_step_u64((uint64_t)R * (uint64_t)D * sizeof(float));
            if (cd != nil) {
                step = lcm_u64(step,
                               cacheline_step_u64((uint64_t)params->n_steps *
                                                  (uint64_t)D * sizeof(float)));
            }
            if (ac != nil) {
                step = lcm_u64(step,
                               cacheline_step_u64((uint64_t)R * sizeof(float)));
            }
            const double frac = hetero_choose_frac(
                ctx, MCMC_OP_PT, skey, (double)C * (double)R * (double)D, 0.80,
                &route, &probe);
            if (route == 1) {
                eff = BM_MCMC_CPU;
            } else if (route == 2) {
                g_ens = C;
                eff = BM_MCMC_GPU;
            } else {
                g_ens = plan_aligned_split(C, step, frac);
                if (g_ens == 0u || g_ens >= C) {
                    g_ens = C;
                    eff = BM_MCMC_GPU;
                }
            }
        }

        if (eff == BM_MCMC_CPU) {
            const uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_mcmc_pt_mala_f32(
                model, &cm, bb != nil ? (const float *)bb.contents : NULL,
                sb != nil ? (const float *)sb.contents : NULL,
                (const float *)qi.contents, (float *)qf.contents,
                cd != nil ? (float *)cd.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL,
                sw != nil ? (float *)sw.contents : NULL, params, info);
            if (st == BM_OK) {
                hetero_record_arm(
                    ctx, MCMC_OP_PT, skey, 1,
                    (double)C * (double)R * (double)D,
                    (double)(bm_cpu_now_ns() - t0), probe);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        float *b_arr = NULL;
        double *cpu_sw_acc = NULL;
        double *cpu_sw_att = NULL;
        if (eff == BM_MCMC_HETERO && g_ens < C) {
            b_arr = (float *)malloc(2u * (size_t)R * sizeof(float));
            if (R > 1u) {
                cpu_sw_acc = (double *)calloc((size_t)(R - 1u), sizeof(double));
                cpu_sw_att = (double *)calloc((size_t)(R - 1u), sizeof(double));
            }
            if (b_arr == NULL ||
                (R > 1u && (cpu_sw_acc == NULL || cpu_sw_att == NULL))) {
                free(b_arr);
                free(cpu_sw_acc);
                free(cpu_sw_att);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            free(b_arr);
            free(cpu_sw_acc);
            free(cpu_sw_att);
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const int want_stat = (info != NULL || (eff == BM_MCMC_HETERO &&
                                                g_ens < C && sw != nil));
        // When HETERO runs on both devices, combine swap rates on host instead
        // of writing GPU-only swap rates to sw_buf.
        id<MTLBuffer> gpu_sw_out =
            (eff == BM_MCMC_HETERO && g_ens < C) ? nil : sw;
        st = encode_pt_range_internal(ctx, cb, ctx->sync_scratch, model, &rm,
                                      bb, 0u, sb, 0u, qi, 0u, qf, 0u, cd, 0u,
                                      ac, 0u, gpu_sw_out, 0u, nil, 0u, params,
                                      0u, g_ens, want_stat);
        if (st != BM_OK) {
            free(b_arr);
            free(cpu_sw_acc);
            free(cpu_sw_att);
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        double gpu_ns = 0.0;
        double cpu_cold_acc = 0.0, cpu_cold_u = 0.0;
        uint32_t cpu_nf = 0u;
        if (eff == BM_MCMC_HETERO && g_ens < C) {
            float *s_arr = b_arr + R;
            const float mb = params->min_beta == 0.0f ? 0.05f : params->min_beta;
            if (bb != nil) {
                memcpy(b_arr, bb.contents, (size_t)R * sizeof(float));
            } else {
                b_arr[0] = 1.0f;
                if (R > 1u) {
                    const float lmb = logf(mb);
                    for (uint32_t r = 1u; r < R; r++) {
                        b_arr[r] = expf(lmb * ((float)r / (float)(R - 1u)));
                    }
                }
            }
            if (sb != nil) {
                memcpy(s_arr, sb.contents, (size_t)R * sizeof(float));
            } else {
                for (uint32_t r = 0u; r < R; r++) {
                    s_arr[r] = params->step_size / sqrtf(b_arr[r]);
                }
            }

            const int cal_wait =
                want_hetero_cal_wait(ctx, MCMC_OP_PT, skey) || info != NULL;
            uint64_t sig = 0ull;
            if (!cal_wait) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t commit_ns =
                host_sec_ns(NSProcessInfo.processInfo.systemUptime);
            const uint64_t t_start = bm_cpu_now_ns();
            [cb commit];
            bm_status cst = bm_cpu_mcmc_pt_mala_range(
                model, &cm, b_arr, s_arr, (const float *)qi.contents,
                (float *)qf.contents, cd != nil ? (float *)cd.contents : NULL,
                ac != nil ? (float *)ac.contents : NULL, params, g_ens, C,
                cpu_sw_acc, cpu_sw_att, &cpu_cold_acc, &cpu_cold_u, &cpu_nf);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_start;
            free(b_arr);

            int gpu_early = 0;
            bm_status gst = BM_OK;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                                   : BM_ERR_GPU;
                if (info != NULL && gst == BM_OK) {
                    const CFTimeInterval gs = cb.GPUStartTime;
                    const CFTimeInterval ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError)
                    gst = BM_ERR_GPU;
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t_start;
            if (gst == BM_OK && cst == BM_OK) {
                hetero_record(ctx, MCMC_OP_PT, skey,
                              (double)g_ens * (double)R * (double)D,
                              (double)(C - g_ens) * (double)R * (double)D,
                              commit_ns, cb, cpu_dur, gpu_wall, cal_wait,
                              gpu_early);
            }
            st = gst != BM_OK ? gst : cst;
            if (st == BM_OK && R > 1u && sw != nil) {
                const uint32_t *ga =
                    (const uint32_t *)ctx->sync_scratch->_sh[MCMC_SC_SH_META]
                        .contents;
                const uint32_t *gt =
                    (const uint32_t *)ctx->sync_scratch->_sh[MCMC_SC_SH_EXTRA]
                        .contents;
                float *sw_out = (float *)sw.contents;
                for (uint32_t r = 0u; r + 1u < R; r++) {
                    const double a = (double)ga[r] + cpu_sw_acc[r];
                    const double t = (double)gt[r] + cpu_sw_att[r];
                    sw_out[r] = t > 0.0 ? (float)(a / t) : 0.0f;
                }
            }
        } else {
            st = commit_whole_gpu_locked(
                ctx, cb, info != NULL ? &gpu_ns : NULL, MCMC_OP_PT, skey,
                (double)C * (double)R * (double)D, probe);
        }

        if (st == BM_OK && info != NULL) {
            const float *es =
                (const float *)ctx->sync_scratch->_sh[MCMC_SC_SH_STAT].contents;
            const uint32_t *ga =
                (const uint32_t *)ctx->sync_scratch->_sh[MCMC_SC_SH_META]
                    .contents;
            const uint32_t *gt =
                (const uint32_t *)ctx->sync_scratch->_sh[MCMC_SC_SH_EXTRA]
                    .contents;
            double ca = cpu_cold_acc, cu = cpu_cold_u;
            uint32_t nf = cpu_nf;
            for (uint32_t i = 0u; i < g_ens; i++) {
                ca += (double)es[(size_t)i * 3u + 0u];
                cu += (double)es[(size_t)i * 3u + 1u];
                if (es[(size_t)i * 3u + 2u] != 0.0f) nf = 1u;
            }
            double sa = 0.0, st_tot = 0.0;
            if (R > 1u) {
                for (uint32_t r = 0u; r + 1u < R; r++) {
                    sa += (double)ga[r] +
                          (cpu_sw_acc != NULL ? cpu_sw_acc[r] : 0.0);
                    st_tot += (double)gt[r] +
                              (cpu_sw_att != NULL ? cpu_sw_att[r] : 0.0);
                }
            }
            info->cold_accept_prob = ca / (double)C;
            info->mean_swap_rate = st_tot > 0.0 ? (sa / st_tot) : 0.0;
            info->cold_mean_potential = cu / (double)C;
            info->status_flag =
                (nf != 0u || !isfinite(info->cold_mean_potential))
                    ? BM_MCMC_STATUS_BREAKDOWN
                    : BM_MCMC_STATUS_OK;
            info->gpu_ns = gpu_ns;
        }
        free(cpu_sw_acc);
        free(cpu_sw_att);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 5. Multi-Chain Convergence Diagnostics (_encode + Sync GPU/AUTO/CPU/HETERO)
// ---------------------------------------------------------------------------

static bm_status validate_diag_buffers(
    const bm_mcmc_diag_params *p, id<MTLBuffer> dr_buf, size_t dr_off,
    id<MTLBuffer> rh_buf, size_t rh_off, id<MTLBuffer> es_buf, size_t es_off,
    id<MTLBuffer> mn_buf, size_t mn_off, id<MTLBuffer> vr_buf, size_t vr_off,
    id<MTLBuffer> sm_buf, size_t sm_off, int *any_priv_out)
{
    const size_t dr_bytes = (size_t)p->n_chains * (size_t)p->n_draws *
                            (size_t)p->dim * sizeof(float);
    const size_t d_bytes = (size_t)p->dim * sizeof(float);
    const size_t sm_bytes = BM_MCMC_DIAG_SUMMARY_U32 * sizeof(uint32_t);

    if (!check_range(dr_buf, dr_off, dr_bytes, 4u) ||
        !check_range(rh_buf, rh_off, d_bytes, 4u) ||
        !check_range(es_buf, es_off, d_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (mn_buf != nil && !check_range(mn_buf, mn_off, d_bytes, 4u))
        return BM_ERR_ARG;
    if (vr_buf != nil && !check_range(vr_buf, vr_off, d_bytes, 4u))
        return BM_ERR_ARG;
    if (sm_buf != nil && !check_range(sm_buf, sm_off, sm_bytes, 4u))
        return BM_ERR_ARG;

    id<MTLBuffer> outs[5] = {rh_buf, es_buf, mn_buf, vr_buf, sm_buf};
    size_t ooffs[5] = {rh_off, es_off, mn_off, vr_off, sm_off};
    size_t olens[5] = {d_bytes, d_bytes, mn_buf != nil ? d_bytes : 0u,
                       vr_buf != nil ? d_bytes : 0u,
                       sm_buf != nil ? sm_bytes : 0u};
    for (int i = 0; i < 5; i++) {
        if (outs[i] == nil) continue;
        if (bufs_overlap(outs[i], ooffs[i], olens[i], dr_buf, dr_off, dr_bytes))
            return BM_ERR_ARG;
        for (int k = i + 1; k < 5; k++) {
            if (outs[k] != nil &&
                bufs_overlap(outs[i], ooffs[i], olens[i], outs[k], ooffs[k],
                             olens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    int priv = is_private_buf(dr_buf) || is_private_buf(rh_buf) ||
               is_private_buf(es_buf) || is_private_buf(mn_buf) ||
               is_private_buf(vr_buf) || is_private_buf(sm_buf);
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

static bm_status encode_diag_range_internal(
    bm_gpu_mcmc *eng, id<MTLCommandBuffer> cb, BmMcmcScratch *sc,
    id<MTLBuffer> dr_buf, size_t dr_off, id<MTLBuffer> rh_buf, size_t rh_off,
    id<MTLBuffer> es_buf, size_t es_off, id<MTLBuffer> mn_buf, size_t mn_off,
    id<MTLBuffer> vr_buf, size_t vr_off, id<MTLBuffer> sm_buf, size_t sm_off,
    const bm_mcmc_diag_params *p, uint32_t d_start, uint32_t d_count)
{
    mcmc_gpu_cache *cache = eng->cache;
    const uint32_t C = p->n_chains;
    const uint32_t N = p->n_draws / 2u;
    const uint32_t L = next_pow2_u32(2u * N);

    const size_t cs_bytes = (size_t)C * (size_t)p->n_draws * sizeof(float);
    uint32_t tr_chunk = 0u;
    if (L <= 8192u && p->dim > 4u && d_count >= 4u && cs_bytes > 0u) {
        size_t max_d = (128u * 1024u * 1024u) / cs_bytes;
        if (max_d > 32u) max_d = 32u;
        if (max_d > d_count) max_d = d_count;
        if (max_d >= 4u) tr_chunk = (uint32_t)max_d;
    }
    uint32_t big_chunk = d_count;
    size_t big_per_d_fwd = 0u;
    size_t big_per_d_inv = 0u;
    if (L > 8192u) {
        size_t cl = 0u;
        if (mul_overflow_sz((size_t)C, (size_t)L, &cl) ||
            mul_overflow_sz(cl, 2u * sizeof(float), &big_per_d_fwd) ||
            mul_overflow_sz((size_t)L, 2u * sizeof(float), &big_per_d_inv)) {
            return BM_ERR_RANGE;
        }
        size_t max_d = (64u * 1024u * 1024u) / big_per_d_fwd;
        if (max_d < 1u) max_d = 1u;
        if (max_d > d_count) max_d = d_count;
        big_chunk = (uint32_t)max_d;
    }

    if (!check_tg_fit(cache->zero_f32, 256u) ||
        !check_tg_fit(cache->zero_u32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (L <= 4096u) {
        if (!check_tg_fit(cache->diag_p1_4k, 256u) ||
            !check_tg_fit(cache->diag_p2_4k, 256u))
            return BM_ERR_UNSUPPORTED;
    } else if (L == 8192u) {
        if (!check_tg_fit(cache->diag_p1_8k, 256u) ||
            !check_tg_fit(cache->diag_p2_8k, 256u))
            return BM_ERR_UNSUPPORTED;
    } else {
        if (!check_tg_fit(cache->diag_big_prep, 256u) ||
            !check_tg_fit(cache->diag_big_stage, 256u) ||
            !check_tg_fit(cache->diag_big_sym, 256u) ||
            !check_tg_fit(cache->diag_big_finish, 64u))
            return BM_ERR_UNSUPPORTED;
    }
    if (tr_chunk >= 4u && !check_tg_fit(cache->diag_transpose, 256u))
        return BM_ERR_UNSUPPORTED;
    if (sm_buf != nil && !check_tg_fit(cache->diag_summary, 256u))
        return BM_ERR_UNSUPPORTED;

    // Pre-allocate ALL scratch BEFORE opening any encoder!
    const uint32_t work_d =
        (L > 8192u) ? big_chunk : ((tr_chunk >= 4u) ? tr_chunk : d_count);
    const size_t mv_bytes = (size_t)work_d * (size_t)C * 4u * sizeof(float);
    const size_t nf_bytes = (size_t)work_d * sizeof(uint32_t);
    if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_0, mv_bytes) ||
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_1, nf_bytes) ||
        !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_9, 256u)) {
        return BM_ERR_MEMORY;
    }
    if (tr_chunk >= 4u) {
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_4,
                         (size_t)tr_chunk * cs_bytes)) {
            return BM_ERR_MEMORY;
        }
    }
    if (L <= 4096u) {
        const size_t qs_bytes = (size_t)work_d * (size_t)L * sizeof(float);
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_2, qs_bytes))
            return BM_ERR_MEMORY;
    } else if (L == 8192u) {
        const size_t qs_bytes = (size_t)work_d * 4097u * sizeof(float);
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_2, qs_bytes))
            return BM_ERR_MEMORY;
    } else {
        size_t fwd_bytes = 0u, inv_bytes = 0u;
        if (mul_overflow_sz((size_t)big_chunk, big_per_d_fwd, &fwd_bytes) ||
            mul_overflow_sz((size_t)big_chunk, big_per_d_inv, &inv_bytes)) {
            return BM_ERR_RANGE;
        }
        if (!ensure_priv(sc, eng->dev, MCMC_SC_PRIV_2, fwd_bytes) ||
            !ensure_priv(sc, eng->dev, MCMC_SC_PRIV_3, inv_bytes)) {
            return BM_ERR_MEMORY;
        }
    }

    gpu_mcmc_diag_p dp;
    memset(&dp, 0, sizeof dp);
    dp.n_chains = C;
    dp.n_draws = p->n_draws;
    dp.dim = p->dim;
    dp.half_n = N;
    dp.fft_len = L;
    dp.d_start = d_start;
    dp.d_count = d_count;
    if (mn_buf != nil) dp.dflags |= 1u;
    if (vr_buf != nil) dp.dflags |= 2u;
    if (sm_buf != nil) dp.dflags |= 4u;
    const uint32_t base_dflags = dp.dflags;

    id<MTLBuffer> dummy_w = sc->_priv[MCMC_SC_PRIV_9];
    id<MTLBuffer> mn_bind = mn_buf != nil ? mn_buf : dummy_w;
    size_t mn_o = mn_buf != nil ? mn_off : 0u;
    id<MTLBuffer> vr_bind = vr_buf != nil ? vr_buf : dummy_w;
    size_t vr_o = vr_buf != nil ? vr_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (L <= 8192u && tr_chunk >= 4u) {
        id<MTLBuffer> tr_buf = sc->_priv[MCMC_SC_PRIV_4];
        id<MTLComputePipelineState> p1_pso =
            (L <= 4096u) ? cache->diag_p1_4k : cache->diag_p1_8k;
        id<MTLComputePipelineState> p2_pso =
            (L <= 4096u) ? cache->diag_p2_4k : cache->diag_p2_8k;
        const uint32_t qs_stride = (L <= 4096u) ? L : 4097u;
        const NSUInteger s_tgs = (p->n_draws + 31u) / 32u;

        for (uint32_t d_off = 0u; d_off < d_count; d_off += tr_chunk) {
            const uint32_t cur_dc =
                (d_count - d_off < tr_chunk) ? (d_count - d_off) : tr_chunk;
            dp.d_start = d_start + d_off;
            dp.d_count = cur_dc;
            dp.dflags = base_dflags | 8u;

            encode_zero_u32(enc, cache, sc->_priv[MCMC_SC_PRIV_1], cur_dc);
            encode_zero_f32(enc, cache, sc->_priv[MCMC_SC_PRIV_2],
                            cur_dc * qs_stride);

            [enc setComputePipelineState:cache->diag_transpose];
            [enc setBytes:&dp length:sizeof dp atIndex:0u];
            [enc setBuffer:dr_buf offset:dr_off atIndex:1u];
            [enc setBuffer:tr_buf offset:0u atIndex:2u];
            [enc dispatchThreadgroups:MTLSizeMake(s_tgs,
                                                  (NSUInteger)C *
                                                      ((cur_dc + 31u) / 32u),
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:p1_pso];
            [enc setBytes:&dp length:sizeof dp atIndex:0u];
            [enc setBuffer:tr_buf offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(cur_dc, C, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:p2_pso];
            [enc setBytes:&dp length:sizeof dp atIndex:0u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:3u];
            [enc setBuffer:rh_buf offset:rh_off atIndex:4u];
            [enc setBuffer:es_buf offset:es_off atIndex:5u];
            [enc setBuffer:mn_bind offset:mn_o atIndex:6u];
            [enc setBuffer:vr_bind offset:vr_o atIndex:7u];
            [enc dispatchThreadgroups:MTLSizeMake(cur_dc, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    } else if (L <= 4096u) {
        encode_zero_u32(enc, cache, sc->_priv[MCMC_SC_PRIV_1], d_count);
        encode_zero_f32(enc, cache, sc->_priv[MCMC_SC_PRIV_2], d_count * L);

        [enc setComputePipelineState:cache->diag_p1_4k];
        [enc setBytes:&dp length:sizeof dp atIndex:0u];
        [enc setBuffer:dr_buf offset:dr_off atIndex:1u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(d_count, C, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->diag_p2_4k];
        [enc setBytes:&dp length:sizeof dp atIndex:0u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:3u];
        [enc setBuffer:rh_buf offset:rh_off atIndex:4u];
        [enc setBuffer:es_buf offset:es_off atIndex:5u];
        [enc setBuffer:mn_bind offset:mn_o atIndex:6u];
        [enc setBuffer:vr_bind offset:vr_o atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(d_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else if (L == 8192u) {
        encode_zero_u32(enc, cache, sc->_priv[MCMC_SC_PRIV_1], d_count);
        encode_zero_f32(enc, cache, sc->_priv[MCMC_SC_PRIV_2], d_count * 4097u);

        [enc setComputePipelineState:cache->diag_p1_8k];
        [enc setBytes:&dp length:sizeof dp atIndex:0u];
        [enc setBuffer:dr_buf offset:dr_off atIndex:1u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(d_count, C, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->diag_p2_8k];
        [enc setBytes:&dp length:sizeof dp atIndex:0u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:3u];
        [enc setBuffer:rh_buf offset:rh_off atIndex:4u];
        [enc setBuffer:es_buf offset:es_off atIndex:5u];
        [enc setBuffer:mn_bind offset:mn_o atIndex:6u];
        [enc setBuffer:vr_bind offset:vr_o atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(d_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        const uint32_t half_l = L >> 1u;
        for (uint32_t d_off = 0u; d_off < d_count; d_off += big_chunk) {
            const uint32_t cur_dc =
                (d_count - d_off < big_chunk) ? (d_count - d_off) : big_chunk;
            dp.d_start = d_start + d_off;
            dp.d_count = cur_dc;
            dp.dflags = base_dflags;

            encode_zero_u32(enc, cache, sc->_priv[MCMC_SC_PRIV_1], cur_dc);
            [enc setComputePipelineState:cache->diag_big_prep];
            [enc setBytes:&dp length:sizeof dp atIndex:0u];
            [enc setBuffer:dr_buf offset:dr_off atIndex:1u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(cur_dc, C, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            dp.inv_flag = 0u;
            const uint32_t fwd_batches = cur_dc * C;
            [enc setComputePipelineState:cache->diag_big_stage];
            for (uint32_t m_st = 2u; m_st <= L; m_st <<= 1u) {
                dp.stage_m = m_st;
                [enc setBytes:&dp length:sizeof dp atIndex:0u];
                [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:1u];
                [enc dispatchThreads:MTLSizeMake(half_l, fwd_batches, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }

            [enc setComputePipelineState:cache->diag_big_sym];
            [enc setBytes:&dp length:sizeof dp atIndex:0u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_2] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_3] offset:0u atIndex:2u];
            [enc dispatchThreads:MTLSizeMake(L, cur_dc, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            dp.inv_flag = 1u;
            [enc setComputePipelineState:cache->diag_big_stage];
            for (uint32_t m_st = 2u; m_st <= L; m_st <<= 1u) {
                dp.stage_m = m_st;
                [enc setBytes:&dp length:sizeof dp atIndex:0u];
                [enc setBuffer:sc->_priv[MCMC_SC_PRIV_3] offset:0u atIndex:1u];
                [enc dispatchThreads:MTLSizeMake(half_l, cur_dc, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }

            [enc setComputePipelineState:cache->diag_big_finish];
            [enc setBytes:&dp length:sizeof dp atIndex:0u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_0] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_3] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[MCMC_SC_PRIV_1] offset:0u atIndex:3u];
            [enc setBuffer:rh_buf offset:rh_off atIndex:4u];
            [enc setBuffer:es_buf offset:es_off atIndex:5u];
            [enc setBuffer:mn_bind offset:mn_o atIndex:6u];
            [enc setBuffer:vr_bind offset:vr_o atIndex:7u];
            [enc dispatchThreads:MTLSizeMake(cur_dc, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(cur_dc < 64u ? cur_dc : 64u,
                                                  1u, 1u)];
        }
    }

    if (sm_buf != nil) {
        uint32_t dc[2] = {p->dim, C};
        [enc setComputePipelineState:cache->diag_summary];
        [enc setBuffer:rh_buf offset:rh_off atIndex:0u];
        [enc setBuffer:es_buf offset:es_off atIndex:1u];
        [enc setBuffer:sm_buf offset:sm_off atIndex:2u];
        [enc setBytes:dc length:sizeof dc atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mcmc_diagnostics_f32_encode(
    bm_gpu_mcmc *ctx, void *cb_ptr, void *draws_buf, size_t draws_off,
    void *rhat_buf, size_t rhat_off, void *ess_buf, size_t ess_off,
    void *mean_buf, size_t mean_off, void *var_buf, size_t var_off,
    void *summary_buf, size_t summary_off, const bm_mcmc_diag_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_diag_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> dr = (__bridge id<MTLBuffer>)draws_buf;
        id<MTLBuffer> rh = (__bridge id<MTLBuffer>)rhat_buf;
        id<MTLBuffer> es = (__bridge id<MTLBuffer>)ess_buf;
        id<MTLBuffer> mn = (__bridge id<MTLBuffer>)mean_buf;
        id<MTLBuffer> vr = (__bridge id<MTLBuffer>)var_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;
        st = validate_diag_buffers(params, dr, draws_off, rh, rhat_off, es,
                                   ess_off, mn, mean_off, vr, var_off, sm,
                                   summary_off, NULL);
        if (st != BM_OK) return st;

        BmMcmcScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_diag_range_internal(ctx, cb, sc, dr, draws_off, rh,
                                        rhat_off, es, ess_off, mn, mean_off, vr,
                                        var_off, sm, summary_off, params, 0u,
                                        params->dim);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mcmc_diagnostics_f32(bm_gpu_mcmc *ctx, void *draws_buf,
                                      void *rhat_buf, void *ess_buf,
                                      void *mean_buf, void *var_buf,
                                      const bm_mcmc_diag_params *params,
                                      bm_mcmc_diag_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mcmc_diag_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> dr = (__bridge id<MTLBuffer>)draws_buf;
        id<MTLBuffer> rh = (__bridge id<MTLBuffer>)rhat_buf;
        id<MTLBuffer> es = (__bridge id<MTLBuffer>)ess_buf;
        id<MTLBuffer> mn = (__bridge id<MTLBuffer>)mean_buf;
        id<MTLBuffer> vr = (__bridge id<MTLBuffer>)var_buf;
        int any_priv = 0;
        st = validate_diag_buffers(params, dr, 0u, rh, 0u, es, 0u, mn, 0u, vr,
                                   0u, nil, 0u, &any_priv);
        if (st != BM_OK) return st;

        if ((ctx->mode == BM_MCMC_CPU || ctx->mode == BM_MCMC_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        bm_mcmc_mode eff = ctx->mode;
        if (eff == BM_MCMC_AUTO) {
            if (any_priv) {
                eff = BM_MCMC_GPU;
            } else if (mcmc_auto_cpu_wins(
                           g_mcmc_cut_diag, MCMC_CUT_N(g_mcmc_cut_diag),
                           params->dim, params->threads,
                           (double)params->n_chains * (double)params->n_draws)) {
                eff = BM_MCMC_CPU;
            } else if (params->dim >= 64u &&
                       (uint64_t)params->n_chains * (uint64_t)params->n_draws >=
                           65536ull) {
                eff = BM_MCMC_HETERO;
            } else {
                eff = BM_MCMC_GPU;
            }
        }
        if (eff == BM_MCMC_CPU) {
            return bm_cpu_mcmc_diagnostics_f32(
                (const float *)dr.contents, (float *)rh.contents,
                (float *)es.contents, mn != nil ? (float *)mn.contents : NULL,
                vr != nil ? (float *)vr.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        const uint32_t D = params->dim;
        uint32_t g_d = D;
        int route = 0, probe = 0;
        const uint64_t skey =
            shape_key_mcmc(params->n_chains, params->n_draws, D, 0u);
        if (eff == BM_MCMC_HETERO) {
            const uint64_t step = cacheline_step_u64(sizeof(float)); // 32
            const double frac = hetero_choose_frac(
                ctx, MCMC_OP_DIAG, skey,
                (double)params->n_chains * (double)params->n_draws * (double)D,
                0.70, &route, &probe);
            if (route == 1) {
                eff = BM_MCMC_CPU;
            } else if (route == 2) {
                g_d = D;
                eff = BM_MCMC_GPU;
            } else {
                g_d = plan_aligned_split(D, step, frac);
                if (g_d == 0u || g_d >= D) {
                    g_d = D;
                    eff = BM_MCMC_GPU;
                }
            }
        }

        if (eff == BM_MCMC_CPU) {
            const uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_mcmc_diagnostics_f32(
                (const float *)dr.contents, (float *)rh.contents,
                (float *)es.contents, mn != nil ? (float *)mn.contents : NULL,
                vr != nil ? (float *)vr.contents : NULL, params, info);
            if (st == BM_OK) {
                hetero_record_arm(ctx, MCMC_OP_DIAG, skey, 1,
                                  (double)params->n_chains *
                                      (double)params->n_draws * (double)D,
                                  (double)(bm_cpu_now_ns() - t0), probe);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const int need_priv_sum =
            (info != NULL && (is_private_buf(rh) || is_private_buf(es)));
        id<MTLBuffer> sum_sh = nil;
        if (need_priv_sum) {
            if (!ensure_sh(ctx->sync_scratch, ctx->dev, MCMC_SC_SH_META, 64u)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            sum_sh = ctx->sync_scratch->_sh[MCMC_SC_SH_META];
        }
        st = encode_diag_range_internal(ctx, cb, ctx->sync_scratch, dr, 0u, rh,
                                        0u, es, 0u, mn, 0u, vr, 0u, sum_sh, 0u,
                                        params, 0u, g_d);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        double gpu_ns = 0.0;
        if (eff == BM_MCMC_HETERO && g_d < D) {
            const int cal_wait =
                want_hetero_cal_wait(ctx, MCMC_OP_DIAG, skey) || info != NULL;
            uint64_t sig = 0ull;
            if (!cal_wait) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t commit_ns =
                host_sec_ns(NSProcessInfo.processInfo.systemUptime);
            const uint64_t t_start = bm_cpu_now_ns();
            [cb commit];
            double cmr = 0.0, cme = INFINITY;
            uint32_t cnf = 0u;
            bm_status cst = bm_cpu_mcmc_diagnostics_range(
                (const float *)dr.contents, (float *)rh.contents,
                (float *)es.contents, mn != nil ? (float *)mn.contents : NULL,
                vr != nil ? (float *)vr.contents : NULL, params, g_d, D, &cmr,
                &cme, &cnf);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_start;
            int gpu_early = 0;
            bm_status gst = BM_OK;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                                   : BM_ERR_GPU;
                if (info != NULL && gst == BM_OK) {
                    const CFTimeInterval gs = cb.GPUStartTime;
                    const CFTimeInterval ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError)
                    gst = BM_ERR_GPU;
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t_start;
            if (gst == BM_OK && cst == BM_OK) {
                hetero_record(
                    ctx, MCMC_OP_DIAG, skey,
                    (double)params->n_chains * (double)params->n_draws *
                        (double)g_d,
                    (double)params->n_chains * (double)params->n_draws *
                        (double)(D - g_d),
                    commit_ns, cb, cpu_dur, gpu_wall, cal_wait, gpu_early);
            }
            st = gst != BM_OK ? gst : cst;
        } else {
            st = commit_whole_gpu_locked(
                ctx, cb, info != NULL ? &gpu_ns : NULL, MCMC_OP_DIAG, skey,
                (double)params->n_chains * (double)params->n_draws * (double)D,
                probe);
        }

        if (st == BM_OK && info != NULL) {
            double mr = 0.0, me = INFINITY;
            uint32_t nf = 0u;
            uint32_t sflag = BM_MCMC_STATUS_OK;
            if (!need_priv_sum) {
                const float *rp = (const float *)rh.contents;
                const float *ep = (const float *)es.contents;
                for (uint32_t d = 0u; d < D; d++) {
                    if (!isfinite(rp[d]) || !isfinite(ep[d])) {
                        nf++;
                    } else {
                        if ((double)rp[d] > mr) mr = (double)rp[d];
                        if ((double)ep[d] < me) me = (double)ep[d];
                    }
                }
                sflag = nf != 0u
                            ? BM_MCMC_STATUS_BREAKDOWN
                            : (mr > 0.0 && mr <= 1.05
                                   ? BM_MCMC_STATUS_CONVERGED
                                   : BM_MCMC_STATUS_OK);
            } else {
                const uint32_t *su = (const uint32_t *)sum_sh.contents;
                nf = su[0];
                sflag = su[3];
            }
            info->max_rhat = mr;
            info->min_ess = isfinite(me) ? me : 0.0;
            info->n_nonfinite = nf;
            info->status_flag = sflag;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
