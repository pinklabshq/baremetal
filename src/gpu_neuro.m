// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/neuro.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU validators and range workers from src/cpu_neuro.c.
HIDDEN bm_status bm_neuro_validate_snn(
    const bm_neuro_snn_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight, const uint32_t *is_inhib,
    const float *i_ext, const float *v_in, const float *m_in, const float *h_in,
    const float *n_in, const float *w_in, const float *g_e_in,
    const float *g_i_in, uint32_t threads);
HIDDEN bm_status bm_neuro_validate_hines(
    const bm_neuro_hines_desc *desc, const int32_t *parent, const float *g_ax,
    const float *c_m, const float *g_l, const float *e_l, const float *g_syn,
    const float *e_syn, const float *i_inj, const float *v_init,
    uint32_t threads);
HIDDEN bm_status bm_neuro_cpu_hines_range(
    const bm_neuro_hines_desc *desc, const int32_t *parent, const float *g_ax,
    const float *c_m, const float *g_l, const float *e_l, const float *g_syn,
    const float *e_syn, const float *i_inj, const float *v_init, uint32_t b_lo,
    uint32_t b_hi, float *v_out, float *v_traj_out, uint32_t threads);
HIDDEN bm_status bm_neuro_validate_stdp(
    const bm_neuro_stdp_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight_in, const float *tm_u_in,
    const float *tm_x_in, const float *x_pre_in, const float *y_post_in,
    uint32_t threads);
HIDDEN bm_status bm_neuro_stdp_build_traces_cpu(
    const bm_neuro_stdp_desc *desc, const uint32_t *pre_spikes,
    const uint32_t *post_spikes, const float *x_pre_in, const float *y_post_in,
    float *x_pre_out, float *y_post_out, float *x_hist, float *y_hist,
    uint32_t *pre_mask32, uint32_t *post_mask32, uint32_t threads);
HIDDEN bm_status bm_neuro_cpu_stdp_edge_range(
    const bm_neuro_stdp_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight_in, const float *tm_u_in,
    const float *tm_x_in, const uint32_t *pre_spikes,
    const uint32_t *post_spikes, const float *x_hist, const float *y_hist,
    const uint32_t *pre_mask32, const uint32_t *post_mask32, uint32_t e_lo,
    uint32_t e_hi, float *weight_out, float *tm_u_out, float *tm_x_out,
    uint32_t threads);
HIDDEN bm_status bm_neuro_validate_templates_cpu(
    const bm_neuro_spike_match_desc *desc, const float *templates,
    float *tpl_norms_out, uint32_t threads);
HIDDEN bm_status bm_neuro_validate_spike_match(
    const bm_neuro_spike_match_desc *desc, const float *recording,
    const float *templates, float *tpl_norms_out, uint32_t threads);
HIDDEN bm_status bm_neuro_cpu_spike_match_range(
    const bm_neuro_spike_match_desc *desc, const float *recording,
    const float *templates, const float *tpl_norms, uint32_t t_lo,
    uint32_t t_hi, float *score_out, uint32_t threads);
HIDDEN bm_status bm_neuro_spike_match_nms_cpu(
    const bm_neuro_spike_match_desc *desc, const float *score_out,
    const float *tpl_norms, uint32_t *spike_count_out, uint32_t *spike_time_out,
    uint32_t *spike_tpl_out, float *spike_amp_out, double *max_score_out,
    uint32_t threads);
HIDDEN bm_status bm_neuro_validate_source_loc(
    const bm_neuro_source_loc_desc *desc, const float *lead_field,
    const float *cov, const float *sensor_data, uint32_t threads);
HIDDEN bm_status bm_neuro_source_loc_prep_cpu(
    const bm_neuro_source_loc_desc *desc, const float *lead_field,
    const float *cov, const float *sensor_data, float *norm_mat_out,
    float *x_mat_out, uint32_t threads);
HIDDEN bm_status bm_neuro_source_loc_chol_c_cpu(
    const bm_neuro_source_loc_desc *desc, const float *cov,
    const float *sensor_data, double *c_chol_out, uint32_t threads);
HIDDEN bm_status bm_neuro_source_loc_prep_from_gram_cpu(
    const bm_neuro_source_loc_desc *desc, const float *gram_in,
    const double *c_chol_in, const float *sensor_data, float *norm_mat_out,
    float *x_mat_out, uint32_t threads);
HIDDEN bm_status bm_neuro_cpu_source_loc_range(
    const bm_neuro_source_loc_desc *desc, const float *lead_field,
    const float *norm_mat, const float *x_mat, uint32_t d_lo, uint32_t d_hi,
    float *source_out, float *norm_out, uint32_t threads);
HIDDEN bm_status bm_neuro_validate_connectome(
    const bm_neuro_connectome_desc *desc, const float *weights,
    const float *state0_in, const float *state1_in, const float *ext_e_in,
    const float *ext_i_in, uint32_t threads);
HIDDEN bm_status bm_neuro_cpu_connectome_range(
    const bm_neuro_connectome_desc *desc, const float *weights,
    const float *state0_in, const float *state1_in, const float *ext_e_in,
    const float *ext_i_in, uint32_t b_lo, uint32_t b_hi, float *state0_out,
    float *state1_out, float *order_param_out, float *bold_out,
    float *traj_out, uint32_t threads);

// ---------------------------------------------------------------------------
// Constants, Validation Helpers, and Parameter Structs
// ---------------------------------------------------------------------------

#define NEURO_SPIN_TIMEOUT_NS 60000000000ull
#define NEURO_TG 256u
#define NEURO_ST_RANGE 1u
#define NEURO_ST_NONFIN 2u
#define NEURO_MAX_SCRATCH_TOTAL ((uint64_t)4u << 30)

#define NEURO_HETERO_CAL_CALLS 8u
#define NEURO_HETERO_RATE_WEIGHT 0.40
#define NEURO_HETERO_SNAP_RATIO 1.35
#define NEURO_HETERO_OH_CAP_NS 200000ull
#define NEURO_HETERO_MIN_FRAC 0.08
#define NEURO_HETERO_MAX_FRAC 0.992
#define NEURO_HETERO_HYSTERESIS 0.015
#define NEURO_HETERO_INIT_FRAC 0.78
#define NEURO_HETERO_RECAL_CALLS 64u
#define NEURO_HETERO_PROBE_SHIFT_MAX 6u
#define NEURO_HETERO_WALL_CREEP 1.03

enum {
    NEURO_OP_SNN = 0,
    NEURO_OP_HINES = 1,
    NEURO_OP_STDP = 2,
    NEURO_OP_SMATCH = 3,
    NEURO_OP_SLOC = 4,
    NEURO_OP_CONN = 5,
    NEURO_OP_COUNT = 6
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_neuro_mode m)
{
    return m >= BM_NEURO_AUTO && m <= BM_NEURO_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off,
                              uint64_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > (uint64_t)(buf.length - off)) return 0;
    if (need > (uint64_t)UINT32_MAX || off > (uint64_t)UINT32_MAX - need) {
        return 0;
    }
    return 1;
}

typedef struct neuro_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    uint64_t len;
} neuro_mtl_range;

static inline int mtl_ranges_overlap(neuro_mtl_range a, neuro_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0ull || b.len == 0ull ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (uint64_t)(b.off - a.off) < a.len;
    return (uint64_t)(a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const neuro_mtl_range *outs, size_t n_outs,
                              const neuro_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0ull) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t div_up_u32(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static inline uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0ull ? 1ull : a;
}

static inline uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    return (a / gcd_u64(a, b)) * b;
}

// Minimum item stride so item_idx * stride_bytes is a multiple of 128 bytes.
static inline uint64_t align128_step(uint64_t stride_bytes)
{
    if (stride_bytes == 0ull) return 1ull;
    return 128ull / gcd_u64(128ull, stride_bytes);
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
    return h == 0ull ? 1ull : h;
}

static uint32_t resolve_threads(const bm_neuro_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap =
        work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_NEURO_MAX_THREADS) nt = BM_NEURO_MAX_THREADS;
    return nt;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_GPU || b == BM_ERR_GPU) return BM_ERR_GPU;
    if (a == BM_ERR_METAL || b == BM_ERR_METAL) return BM_ERR_METAL;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_status(uint32_t f)
{
    if ((f & NEURO_ST_NONFIN) != 0u) return BM_ERR_NONFINITE;
    if ((f & NEURO_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static void host_vec_stats(const float *a, size_t n, double *rms_out,
                           double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct neuro_snn_p {
    uint32_t n_neurons;
    uint32_t n_synapses;
    uint32_t n_steps;
    uint32_t model;
    uint32_t refrac_steps;
    uint32_t cur_step;
    uint32_t mask; // 1=has_bits
    uint32_t words;
    float dt, c_m, g_l, e_l;
    float g_na, e_na, g_k, e_k;
    float e_exc, e_inh, dec_e, dec_i;
    float v_thresh, v_reset, v_t, delta_t;
    float dec_w, a_adapt, b_adapt, pad0;
} neuro_snn_p;

typedef struct neuro_hines_p {
    uint32_t n_trees;
    uint32_t n_comp;
    uint32_t n_steps;
    uint32_t scheme;
    uint32_t b_lo;
    uint32_t b_hi;
    uint32_t mask; // 1=has_gsyn, 2=has_iinj, 4=has_traj
    float th_dt;
} neuro_hines_p;

typedef struct neuro_stdp_p {
    uint32_t n_neurons;
    uint32_t n_synapses;
    uint32_t n_steps;
    uint32_t words;
    uint32_t e_lo;
    uint32_t e_hi;
    uint32_t mask; // 1=do_tm, 2=has_fac, 4=fast32
    uint32_t pad0;
    float dp, dm, a_plus, a_minus;
    float w_min, w_max, u0, d_rec;
    float d_fac, d_rec_all, d_fac_all, pad1;
} neuro_stdp_p;

typedef struct neuro_sm_p {
    uint32_t C, T, K, W;
    uint32_t t_out, t_lo, t_hi, nms_radius;
    uint32_t max_spikes, mask, pad0, pad1; // mask: 1=norm, 2=want_peaks
    float threshold, pad2, pad3, pad4;
} neuro_sm_p;

typedef struct neuro_sloc_p {
    uint32_t M, D, B, method;
    uint32_t d_lo, d_hi, mask, pad0; // mask: 1=has_norm_out
    float lambda, pad1, pad2, pad3;
} neuro_sloc_p;

typedef struct neuro_conn_p {
    uint32_t B, N, T, model;
    uint32_t b_lo, b_hi, mask, pad0; // mask: 1=ext_e, 2=ext_i, 4=bold, 8=traj
    float dt, coupling_k, tau_e, tau_i;
    float c_ee, c_ei, c_ie, c_ii;
    float sig_a, sig_theta, pad1, pad2;
} neuro_conn_p;

typedef struct neuro_sum_p {
    uint32_t n0;
    uint32_t n1;
    uint32_t kind; // 0=single f32, 1=u32 count primary
    uint32_t pad0;
} neuro_sum_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal 3.1 Shaders (MTLMathModeSafe, Zero Apple Compute)
// ---------------------------------------------------------------------------

static NSString *neuro_msl_part1(void)
{
    return @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "#define NEURO_TG 256u\n"
    "#define NEURO_ST_RANGE 1u\n"
    "#define NEURO_ST_NONFIN 2u\n"
    "#define BW_KAPPA 0.65f\n"
    "#define BW_GAMMA 0.41f\n"
    "#define BW_TAU0 0.98f\n"
    "#define BW_INV_ALPHA 3.125f\n"
    "#define BW_E0 0.34f\n"
    "#define BW_V0 0.02f\n"
    "#define BW_K1 (7.0f * BW_E0)\n"
    "#define BW_K2 2.0f\n"
    "#define BW_K3 (2.0f * BW_E0 - 0.2f)\n"
    "\n"
    "struct SnnP {\n"
    "    uint n_neurons, n_synapses, n_steps, model, refrac_steps, cur_step, mask, words;\n"
    "    float dt, c_m, g_l, e_l, g_na, e_na, g_k, e_k;\n"
    "    float e_exc, e_inh, dec_e, dec_i, v_thresh, v_reset, v_t, delta_t;\n"
    "    float dec_w, a_adapt, b_adapt, pad0;\n"
    "};\n"
    "struct HinesP {\n"
    "    uint n_trees, n_comp, n_steps, scheme, b_lo, b_hi, mask;\n"
    "    float th_dt;\n"
    "};\n"
    "struct StdpP {\n"
    "    uint n_neurons, n_synapses, n_steps, words, e_lo, e_hi, mask, pad0;\n"
    "    float dp, dm, a_plus, a_minus, w_min, w_max, u0, d_rec, d_fac, d_rec_all, d_fac_all, pad1;\n"
    "};\n"
    "struct SmP {\n"
    "    uint C, T, K, W, t_out, t_lo, t_hi, nms_radius, max_spikes, mask, pad0, pad1;\n"
    "    float threshold, pad2, pad3, pad4;\n"
    "};\n"
    "struct SlocP {\n"
    "    uint M, D, B, method, d_lo, d_hi, mask, pad0;\n"
    "    float lambda, pad1, pad2, pad3;\n"
    "};\n"
    "struct ConnP {\n"
    "    uint B, N, T, model, b_lo, b_hi, mask, pad0;\n"
    "    float dt, coupling_k, tau_e, tau_i, c_ee, c_ei, c_ie, c_ii, sig_a, sig_theta, pad1, pad2;\n"
    "};\n"
    "struct SumP { uint n0, n1, kind, pad0; };\n"
    "\n"
    "static inline void st_or(device atomic_uint *st, uint bit) {\n"
    "    atomic_fetch_or_explicit(st, bit, memory_order_relaxed);\n"
    "}\n"
    "static inline float exprel_inv(float u) {\n"
    "    if (!isfinite(u)) return NAN;\n"
    "    if (fabs(u) < 1e-2f) {\n"
    "        float u2 = u * u;\n"
    "        return 1.0f + u * (0.5f + u * ((1.0f / 12.0f) - u2 * (1.0f / 720.0f)));\n"
    "    }\n"
    "    if (u < -80.0f) return 0.0f;\n"
    "    if (u > 80.0f) return u;\n"
    "    return u / (1.0f - exp(-u));\n"
    "}\n"
    "static inline float wc_sig(float x, float a, float th) {\n"
    "    float z = a * (x - th);\n"
    "    if (isnan(z)) return NAN;\n"
    "    if (z > 40.0f) return 1.0f;\n"
    "    if (z < -40.0f) return 0.0f;\n"
    "    return 1.0f / (1.0f + exp(-z));\n"
    "}\n"
    "static inline float2 ssq_add(float2 acc, float x) {\n"
    "    float ax = fabs(x);\n"
    "    if (ax == 0.0f) return acc;\n"
    "    if (acc.x == 0.0f) return float2(ax, 1.0f);\n"
    "    if (ax > acc.x) {\n"
    "        float r = acc.x / ax;\n"
    "        return float2(ax, acc.y * r * r + 1.0f);\n"
    "    }\n"
    "    float r = ax / acc.x;\n"
    "    return float2(acc.x, acc.y + r * r);\n"
    "}\n"
    "static inline float2 ssq_merge(float2 a, float2 b) {\n"
    "    if (b.x == 0.0f) return a;\n"
    "    if (a.x == 0.0f) return b;\n"
    "    if (b.x > a.x) {\n"
    "        float r = a.x / b.x;\n"
    "        return float2(b.x, b.y + a.y * r * r);\n"
    "    }\n"
    "    float r = b.x / a.x;\n"
    "    return float2(a.x, a.y + b.y * r * r);\n"
    "}\n"
    "kernel void k_zero_u32(device uint *dst [[buffer(0)]],\n"
    "                       constant uint &n [[buffer(1)]],\n"
    "                       uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < n) dst[gid] = 0u;\n"
    "}\n"
    "// Summary kernel: strictly checks status BEFORE reading outputs (NONFINITE > RANGE).\n"
    "kernel void k_summary(device const float *a [[buffer(0)]],\n"
    "                      device const float *pri [[buffer(1)]],\n"
    "                      device const uint *st [[buffer(2)]],\n"
    "                      device float *out [[buffer(3)]],\n"
    "                      constant SumP &sp [[buffer(4)]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint s_id [[thread_index_in_simdgroup]],\n"
    "                      uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint sv = st[0];\n"
    "    if (sv != 0u) {\n"
    "        if (tid == 0u) {\n"
    "            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;\n"
    "            out[3] = (sv & NEURO_ST_NONFIN) != 0u ? 1.0f : 2.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    float2 acc = float2(0.0f, 0.0f);\n"
    "    float pk = 0.0f;\n"
    "    uint nf = 0u;\n"
    "    for (uint i = tid; i < sp.n0; i += NEURO_TG) {\n"
    "        float v = a[i];\n"
    "        if (!isfinite(v)) { nf = 1u; }\n"
    "        else { float av = fabs(v); if (av > pk) pk = av; acc = ssq_add(acc, v); }\n"
    "    }\n"
    "    float pval = 0.0f;\n"
    "    if (sp.kind == 0u) {\n"
    "        for (uint i = tid; i < sp.n1; i += NEURO_TG) {\n"
    "            float v = pri[i];\n"
    "            if (!isfinite(v)) nf = 1u;\n"
    "            else if (fabs(v) > pval) pval = fabs(v);\n"
    "        }\n"
    "    }\n"
    "    threadgroup float2 s_ssq[8];\n"
    "    threadgroup float s_pk[8], s_pr[8];\n"
    "    threadgroup uint s_nf[8];\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "        float2 o = float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off));\n"
    "        acc = ssq_merge(acc, o);\n"
    "    }\n"
    "    pk = simd_max(pk); pval = simd_max(pval); nf = simd_max(nf);\n"
    "    if (s_id == 0u) { s_ssq[sg] = acc; s_pk[sg] = pk; s_pr[sg] = pval; s_nf[sg] = nf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 ga = float2(0.0f, 0.0f); float gp = 0.0f, gpr = 0.0f; uint gnf = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            ga = ssq_merge(ga, s_ssq[k]);\n"
    "            if (s_pk[k] > gp) gp = s_pk[k];\n"
    "            if (s_pr[k] > gpr) gpr = s_pr[k];\n"
    "            gnf |= s_nf[k];\n"
    "        }\n"
    "        if (gnf != 0u) {\n"
    "            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;\n"
    "        } else {\n"
    "            float rms = (sp.n0 > 0u && ga.x > 0.0f) ? (ga.x * sqrt(ga.y / float(sp.n0))) : 0.0f;\n"
    "            out[0] = rms; out[1] = gp;\n"
    "            out[2] = (sp.kind == 1u) ? float(((device const uint *)pri)[0]) : gpr;\n"
    "            out[3] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 1: Biophysical SNN (HH & AdEx) ----------------\n"
    "kernel void k_val_snn(device const uint *rp [[buffer(0)]],\n"
    "                      device const uint *ci [[buffer(1)]],\n"
    "                      device const float *wt [[buffer(2)]],\n"
    "                      device const uint *inh [[buffer(3)]],\n"
    "                      device const float *iext [[buffer(4)]],\n"
    "                      device const float *vin [[buffer(5)]],\n"
    "                      device const float *minp [[buffer(6)]],\n"
    "                      device const float *hinp [[buffer(7)]],\n"
    "                      device const float *ninp [[buffer(8)]],\n"
    "                      device const float *winp [[buffer(9)]],\n"
    "                      device const float *gein [[buffer(10)]],\n"
    "                      device const float *giin [[buffer(11)]],\n"
    "                      device atomic_uint *st [[buffer(12)]],\n"
    "                      constant SnnP &p [[buffer(13)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    if (gid == 0u) {\n"
    "        if (rp[0] != 0u || rp[p.n_neurons] != p.n_synapses) st_or(st, NEURO_ST_RANGE);\n"
    "    }\n"
    "    for (uint i = gid; i < p.n_neurons; i += gsz) {\n"
    "        if (rp[i] > rp[i + 1u]) st_or(st, NEURO_ST_RANGE);\n"
    "        float ie = iext[i], vv = vin[i], ge = gein[i], gi = giin[i];\n"
    "        if (!isfinite(ie) || !isfinite(vv) || !isfinite(ge) || !isfinite(gi)) st_or(st, NEURO_ST_NONFIN);\n"
    "        else if (ge < 0.0f || gi < 0.0f) st_or(st, NEURO_ST_RANGE);\n"
    "        if (p.model == 0u) {\n"
    "            float mm = minp[i], hh = hinp[i], nn = ninp[i];\n"
    "            if (!isfinite(mm) || !isfinite(hh) || !isfinite(nn)) st_or(st, NEURO_ST_NONFIN);\n"
    "            else if (mm < 0.0f || mm > 1.0f || hh < 0.0f || hh > 1.0f || nn < 0.0f || nn > 1.0f) st_or(st, NEURO_ST_RANGE);\n"
    "        } else {\n"
    "            if (!isfinite(winp[i])) st_or(st, NEURO_ST_NONFIN);\n"
    "        }\n"
    "    }\n"
    "    for (uint e = gid; e < p.n_synapses; e += gsz) {\n"
    "        float w = wt[e];\n"
    "        if (!isfinite(w)) st_or(st, NEURO_ST_NONFIN);\n"
    "        else if (w < 0.0f) st_or(st, NEURO_ST_RANGE);\n"
    "        if (ci[e] >= p.n_neurons || inh[e] > 1u) st_or(st, NEURO_ST_RANGE);\n"
    "    }\n"
    "}\n"
    "kernel void k_snn_init(device const float *vin [[buffer(0)]],\n"
    "                       device const float *minp [[buffer(1)]],\n"
    "                       device const float *hinp [[buffer(2)]],\n"
    "                       device const float *ninp [[buffer(3)]],\n"
    "                       device const float *winp [[buffer(4)]],\n"
    "                       device const float *gein [[buffer(5)]],\n"
    "                       device const float *giin [[buffer(6)]],\n"
    "                       device const uint *rin [[buffer(7)]],\n"
    "                       device float *vout [[buffer(8)]],\n"
    "                       device float *mout [[buffer(9)]],\n"
    "                       device float *hout [[buffer(10)]],\n"
    "                       device float *nout [[buffer(11)]],\n"
    "                       device float *wout [[buffer(12)]],\n"
    "                       device float *geout [[buffer(13)]],\n"
    "                       device float *giout [[buffer(14)]],\n"
    "                       device uint *rout [[buffer(15)]],\n"
    "                       device uint *scnt [[buffer(16)]],\n"
    "                       device uint *sp_tot [[buffer(17)]],\n"
    "                       device atomic_uint *st [[buffer(18)]],\n"
    "                       constant SnnP &p [[buffer(19)]],\n"
    "                       uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    if (gid == 0u) sp_tot[0] = 0u;\n"
    "    if (gid >= p.n_neurons) return;\n"
    "    vout[gid] = vin[gid];\n"
    "    if (p.model == 0u) { mout[gid] = minp[gid]; hout[gid] = hinp[gid]; nout[gid] = ninp[gid]; }\n"
    "    else { wout[gid] = winp[gid]; }\n"
    "    geout[gid] = gein[gid]; giout[gid] = giin[gid];\n"
    "    rout[gid] = rin[gid]; scnt[gid] = 0u;\n"
    "}\n"
    "kernel void k_snn_hh_step(device const float *iext [[buffer(0)]],\n"
    "                          device float *v [[buffer(1)]],\n"
    "                          device float *m [[buffer(2)]],\n"
    "                          device float *h [[buffer(3)]],\n"
    "                          device float *n [[buffer(4)]],\n"
    "                          device float *ge [[buffer(5)]],\n"
    "                          device float *gi [[buffer(6)]],\n"
    "                          device uint *refr [[buffer(7)]],\n"
    "                          device uint *scnt [[buffer(8)]],\n"
    "                          device uint *sbits [[buffer(9)]],\n"
    "                          device uint *slist [[buffer(10)]],\n"
    "                          device atomic_uint *stot [[buffer(11)]],\n"
    "                          device atomic_uint *st [[buffer(12)]],\n"
    "                          constant SnnP &p [[buffer(13)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint s_id [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    bool live = (gid < p.n_neurons);\n"
    "    bool spiked = false;\n"
    "    if (live) {\n"
    "        float vv = v[gid], vm = m[gid], vh = h[gid], vn = n[gid];\n"
    "        float vge = ge[gid], vgi = gi[gid], vie = iext[gid];\n"
    "        float gna_eff = p.g_na * vm * vm * vm * vh;\n"
    "        float gk_eff = p.g_k * vn * vn * vn * vn;\n"
    "        float gtot = p.g_l + gna_eff + gk_eff + vge + vgi;\n"
    "        float idrv = vie + p.g_l * p.e_l + gna_eff * p.e_na + gk_eff * p.e_k + vge * p.e_exc + vgi * p.e_inh;\n"
    "        float dt_cm = p.dt / p.c_m;\n"
    "        float x = gtot * dt_cm;\n"
    "        float vnew;\n"
    "        if (x < 1e-4f) {\n"
    "            vnew = vv + (idrv - gtot * vv) * dt_cm * (1.0f - 0.5f * x + (1.0f / 6.0f) * x * x);\n"
    "        } else {\n"
    "            float vinf = idrv / gtot;\n"
    "            vnew = vinf + (vv - vinf) * exp(-x);\n"
    "        }\n"
    "        float am = exprel_inv((vv + 40.0f) * 0.1f);\n"
    "        float vp65 = vv + 65.0f;\n"
    "        float bm = 4.0f * exp(min(-vp65 / 18.0f, 40.0f));\n"
    "        float ah = 0.07f * exp(min(-vp65 * 0.05f, 40.0f));\n"
    "        float bh = 1.0f / (1.0f + exp(min(-(vv + 35.0f) * 0.1f, 40.0f)));\n"
    "        float an = 0.1f * exprel_inv((vv + 55.0f) * 0.1f);\n"
    "        float bn = 0.125f * exp(min(-vp65 * 0.0125f, 40.0f));\n"
    "        float sm = am + bm, sh = ah + bh, sn = an + bn;\n"
    "        float minf = am / max(sm, 1e-30f);\n"
    "        float hinf = ah / max(sh, 1e-30f);\n"
    "        float ninf = an / max(sn, 1e-30f);\n"
    "        float mnew = minf + (vm - minf) * exp(-sm * p.dt);\n"
    "        float hnew = hinf + (vh - hinf) * exp(-sh * p.dt);\n"
    "        float nnew = ninf + (vn - ninf) * exp(-sn * p.dt);\n"
    "        if (!isfinite(vnew) || !isfinite(mnew) || !isfinite(hnew) || !isfinite(nnew)) {\n"
    "            st_or(st, NEURO_ST_NONFIN);\n"
    "        } else {\n"
    "            mnew = clamp(mnew, 0.0f, 1.0f);\n"
    "            hnew = clamp(hnew, 0.0f, 1.0f);\n"
    "            nnew = clamp(nnew, 0.0f, 1.0f);\n"
    "        }\n"
    "        v[gid] = vnew; m[gid] = mnew; h[gid] = hnew; n[gid] = nnew;\n"
    "        ge[gid] = vge * p.dec_e; gi[gid] = vgi * p.dec_i;\n"
    "        uint rc = refr[gid];\n"
    "        if (rc > 0u) {\n"
    "            refr[gid] = rc - 1u;\n"
    "        } else if (vv < p.v_thresh && vnew >= p.v_thresh) {\n"
    "            scnt[gid] += 1u;\n"
    "            refr[gid] = p.refrac_steps;\n"
    "            spiked = true;\n"
    "        }\n"
    "    }\n"
    "    simd_vote vote = simd_ballot(spiked);\n"
    "    uint bmask = uint(((simd_vote::vote_t)vote) & 0xFFFFFFFFull);\n"
    "    if ((p.mask & 1u) != 0u && s_id == 0u && (gid >> 5u) < p.words) {\n"
    "        sbits[(ulong)p.cur_step * p.words + (gid >> 5u)] = bmask;\n"
    "    }\n"
    "    uint cnt = popcount(bmask);\n"
    "    uint base = 0u;\n"
    "    if (cnt > 0u && s_id == 0u) {\n"
    "        base = atomic_fetch_add_explicit(stot, cnt, memory_order_relaxed);\n"
    "    }\n"
    "    base = simd_broadcast_first(base);\n"
    "    if (spiked) {\n"
    "        uint rank = popcount(bmask & ((1u << s_id) - 1u));\n"
    "        slist[base + rank] = gid;\n"
    "    }\n"
    "}\n"
    "kernel void k_snn_adex_step(device const float *iext [[buffer(0)]],\n"
    "                            device float *v [[buffer(1)]],\n"
    "                            device float *w [[buffer(2)]],\n"
    "                            device float *ge [[buffer(3)]],\n"
    "                            device float *gi [[buffer(4)]],\n"
    "                            device uint *refr [[buffer(5)]],\n"
    "                            device uint *scnt [[buffer(6)]],\n"
    "                            device uint *sbits [[buffer(7)]],\n"
    "                            device uint *slist [[buffer(8)]],\n"
    "                            device atomic_uint *stot [[buffer(9)]],\n"
    "                            device atomic_uint *st [[buffer(10)]],\n"
    "                            constant SnnP &p [[buffer(11)]],\n"
    "                            uint gid [[thread_position_in_grid]],\n"
    "                            uint s_id [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    bool live = (gid < p.n_neurons);\n"
    "    bool spiked = false;\n"
    "    if (live) {\n"
    "        float vv = v[gid], ww = w[gid], vge = ge[gid], vgi = gi[gid], vie = iext[gid];\n"
    "        float winf = p.a_adapt * (vv - p.e_l);\n"
    "        float wnew = winf + (ww - winf) * p.dec_w;\n"
    "        float vnew;\n"
    "        uint rc = refr[gid];\n"
    "        if (rc > 0u) {\n"
    "            vnew = p.v_reset;\n"
    "            refr[gid] = rc - 1u;\n"
    "        } else {\n"
    "            float earg = min((vv - p.v_t) / p.delta_t, 20.0f);\n"
    "            float iexp = p.g_l * p.delta_t * exp(earg);\n"
    "            float gtot = p.g_l + vge + vgi;\n"
    "            float idrv = vie + p.g_l * p.e_l + iexp - ww + vge * p.e_exc + vgi * p.e_inh;\n"
    "            float dt_cm = p.dt / p.c_m;\n"
    "            float x = gtot * dt_cm;\n"
    "            if (x < 1e-4f) {\n"
    "                vnew = vv + (idrv - gtot * vv) * dt_cm * (1.0f - 0.5f * x + (1.0f / 6.0f) * x * x);\n"
    "            } else {\n"
    "                float vinf = idrv / gtot;\n"
    "                vnew = vinf + (vv - vinf) * exp(-x);\n"
    "            }\n"
    "            if (!isfinite(vnew) || !isfinite(wnew)) {\n"
    "                st_or(st, NEURO_ST_NONFIN);\n"
    "            } else if (vnew >= p.v_thresh) {\n"
    "                scnt[gid] += 1u;\n"
    "                vnew = p.v_reset;\n"
    "                wnew += p.b_adapt;\n"
    "                refr[gid] = p.refrac_steps;\n"
    "                spiked = true;\n"
    "            }\n"
    "        }\n"
    "        if (!isfinite(vnew) || !isfinite(wnew)) st_or(st, NEURO_ST_NONFIN);\n"
    "        v[gid] = vnew; w[gid] = wnew;\n"
    "        ge[gid] = vge * p.dec_e; gi[gid] = vgi * p.dec_i;\n"
    "    }\n"
    "    simd_vote vote = simd_ballot(spiked);\n"
    "    uint bmask = uint(((simd_vote::vote_t)vote) & 0xFFFFFFFFull);\n"
    "    if ((p.mask & 1u) != 0u && s_id == 0u && (gid >> 5u) < p.words) {\n"
    "        sbits[(ulong)p.cur_step * p.words + (gid >> 5u)] = bmask;\n"
    "    }\n"
    "    uint cnt = popcount(bmask);\n"
    "    uint base = 0u;\n"
    "    if (cnt > 0u && s_id == 0u) {\n"
    "        base = atomic_fetch_add_explicit(stot, cnt, memory_order_relaxed);\n"
    "    }\n"
    "    base = simd_broadcast_first(base);\n"
    "    if (spiked) {\n"
    "        uint rank = popcount(bmask & ((1u << s_id) - 1u));\n"
    "        slist[base + rank] = gid;\n"
    "    }\n"
    "}\n"
    "kernel void k_snn_prep_ind(device uint *stot [[buffer(0)]],\n"
    "                           device uint *ind [[buffer(1)]],\n"
    "                           device uint *scnt_snap [[buffer(2)]],\n"
    "                           device atomic_uint *st [[buffer(3)]]) {\n"
    "    uint ns = (atomic_load_explicit(st, memory_order_relaxed) != 0u) ? 0u : stot[0];\n"
    "    scnt_snap[0] = ns;\n"
    "    stot[0] = 0u;\n"
    "    // 8 simdgroups per 256-thread TG -> 1 simdgroup per spiking neuron.\n"
    "    ind[0] = (ns + 7u) >> 3u;\n"
    "    ind[1] = 1u;\n"
    "    ind[2] = 1u;\n"
    "}\n"
    "kernel void k_snn_scatter_sg(device const uint *slist [[buffer(0)]],\n"
    "                             device const uint *scnt_snap [[buffer(1)]],\n"
    "                             device const uint *rp [[buffer(2)]],\n"
    "                             device const uint *ci [[buffer(3)]],\n"
    "                             device const float *wt [[buffer(4)]],\n"
    "                             device const uint *inh [[buffer(5)]],\n"
    "                             device atomic_float *ge [[buffer(6)]],\n"
    "                             device atomic_float *gi [[buffer(7)]],\n"
    "                             device atomic_uint *st [[buffer(8)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                             uint s_id [[thread_index_in_simdgroup]]) {\n"
    "    uint idx = tgid * 8u + sg;\n"
    "    uint ns = scnt_snap[0];\n"
    "    if (idx >= ns) return;\n"
    "    uint pre = slist[idx];\n"
    "    uint e0 = rp[pre], e1 = rp[pre + 1u];\n"
    "    for (uint e = e0 + s_id; e < e1; e += 32u) {\n"
    "        uint post = ci[e];\n"
    "        float w = wt[e];\n"
    "        float prev;\n"
    "        if (inh[e] != 0u) {\n"
    "            prev = atomic_fetch_add_explicit(&gi[post], w, memory_order_relaxed);\n"
    "        } else {\n"
    "            prev = atomic_fetch_add_explicit(&ge[post], w, memory_order_relaxed);\n"
    "        }\n"
    "        if (!isfinite(prev + w)) st_or(st, NEURO_ST_NONFIN);\n"
    "    }\n"
    "}\n";
}

static NSString *neuro_msl_part2(void)
{
    return @
    "// ---------------- Pillar 2: Batched Branched-Tree Hines Cable Solver ----------------\n"
    "kernel void k_val_hines(device const int *par [[buffer(0)]],\n"
    "                        device const float *gax [[buffer(1)]],\n"
    "                        device const float *cm [[buffer(2)]],\n"
    "                        device const float *gl [[buffer(3)]],\n"
    "                        device const float *el [[buffer(4)]],\n"
    "                        device const float *gsyn [[buffer(5)]],\n"
    "                        device const float *esyn [[buffer(6)]],\n"
    "                        device const float *iinj [[buffer(7)]],\n"
    "                        device const float *v0 [[buffer(8)]],\n"
    "                        device atomic_uint *st [[buffer(9)]],\n"
    "                        constant HinesP &p [[buffer(10)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint gsz [[threads_per_grid]]) {\n"
    "    uint C = p.n_comp;\n"
    "    ulong bc = (ulong)p.n_trees * C;\n"
    "    for (uint i = gid; i < C; i += gsz) {\n"
    "        int pi = par[i];\n"
    "        if (i == 0u) { if (pi != -1) st_or(st, NEURO_ST_RANGE); }\n"
    "        else { if (pi < 0 || uint(pi) >= i) st_or(st, NEURO_ST_RANGE); }\n"
    "    }\n"
    "    bool hgs = (p.mask & 1u) != 0u, hinj = (p.mask & 2u) != 0u;\n"
    "    for (ulong k = gid; k < bc; k += gsz) {\n"
    "        float ga = gax[k], c = cm[k], g = gl[k], e = el[k], vv = v0[k];\n"
    "        if (!isfinite(ga) || !isfinite(c) || !isfinite(g) || !isfinite(e) || !isfinite(vv)) st_or(st, NEURO_ST_NONFIN);\n"
    "        else if (ga < 0.0f || !(c > 0.0f) || g < 0.0f) st_or(st, NEURO_ST_RANGE);\n"
    "        if (hgs) {\n"
    "            float gs = gsyn[k], es = esyn[k];\n"
    "            if (!isfinite(gs) || !isfinite(es)) st_or(st, NEURO_ST_NONFIN);\n"
    "            else if (gs < 0.0f) st_or(st, NEURO_ST_RANGE);\n"
    "        }\n"
    "        if (hinj) {\n"
    "            if (!isfinite(iinj[k])) st_or(st, NEURO_ST_NONFIN);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// 32 trees per simdgroup (1 thread per tree) with coalesced AoSoA-32 scratch.\n"
    "// When C <= 32, v and rhs live in TG SRAM; when 32 < C <= 64, v lives in TG SRAM.\n"
    "kernel void k_hines_sg32(device const int *par [[buffer(0)]],\n"
    "                         device const float *gax_in [[buffer(1)]],\n"
    "                         device const float *cm_in [[buffer(2)]],\n"
    "                         device const float *gl_in [[buffer(3)]],\n"
    "                         device const float *el_in [[buffer(4)]],\n"
    "                         device const float *gsyn_in [[buffer(5)]],\n"
    "                         device const float *esyn_in [[buffer(6)]],\n"
    "                         device const float *iinj_in [[buffer(7)]],\n"
    "                         device const float *v0_in [[buffer(8)]],\n"
    "                         device float *v_out [[buffer(9)]],\n"
    "                         device float *traj_out [[buffer(10)]],\n"
    "                         device float *work [[buffer(11)]],\n"
    "                         device atomic_uint *st [[buffer(12)]],\n"
    "                         constant HinesP &p [[buffer(13)]],\n"
    "                         threadgroup float *tg_mem [[threadgroup(0)]],\n"
    "                         uint tgid [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint b = p.b_lo + tgid * 32u + tid;\n"
    "    bool live = (b < p.b_hi);\n"
    "    uint C = p.n_comp;\n"
    "    uint T = p.n_steps;\n"
    "    bool is_cn = (p.scheme == 1u);\n"
    "    bool hgs = (p.mask & 1u) != 0u, hinj = (p.mask & 2u) != 0u, htr = (p.mask & 4u) != 0u;\n"
    "    bool v_in_tg = (C <= 64u);\n"
    "    bool r_in_tg = (C <= 32u);\n"
    "    // Per-TG coalesced AoSoA-32 scratch: 8 slots x C x 32 floats.\n"
    "    ulong tg_stride = (ulong)C * 32ull;\n"
    "    device float *wb = work + (ulong)tgid * tg_stride * 8ull;\n"
    "    device float *d_arr = wb;\n"
    "    device float *id_arr = wb + tg_stride;\n"
    "    device float *fc_arr = wb + tg_stride * 2ull;\n"
    "    device float *ga_arr = wb + tg_stride * 3ull;\n"
    "    device float *ff_arr = wb + tg_stride * 4ull;\n"
    "    device float *cm_arr = wb + tg_stride * 5ull;\n"
    "    device float *v_dev = wb + tg_stride * 6ull;\n"
    "    device float *r_dev = wb + tg_stride * 7ull;\n"
    "    threadgroup float *v_tg = tg_mem;\n"
    "    threadgroup float *r_tg = tg_mem + (ulong)C * 32u;\n"
    "    if (!live) return;\n"
    "    ulong base = (ulong)b * C;\n"
    "    for (uint i = 0u; i < C; i++) {\n"
    "        uint s = i * 32u + tid;\n"
    "        float ga = (i > 0u) ? gax_in[base + i] : 0.0f;\n"
    "        float cmi = cm_in[base + i] / p.th_dt;\n"
    "        float gli = gl_in[base + i];\n"
    "        float eli = el_in[base + i];\n"
    "        float gsi = hgs ? gsyn_in[base + i] : 0.0f;\n"
    "        float esi = hgs ? esyn_in[base + i] : 0.0f;\n"
    "        float inj = hinj ? iinj_in[base + i] : 0.0f;\n"
    "        if (v_in_tg) v_tg[s] = v0_in[base + i]; else v_dev[s] = v0_in[base + i];\n"
    "        ga_arr[s] = ga;\n"
    "        cm_arr[s] = cmi;\n"
    "        d_arr[s] = cmi + gli + gsi + ga;\n"
    "        ff_arr[s] = fma(gli, eli, fma(gsi, esi, inj));\n"
    "    }\n"
    "    for (uint i = 1u; i < C; i++) {\n"
    "        uint sp = uint(par[i]) * 32u + tid;\n"
    "        d_arr[sp] += ga_arr[i * 32u + tid];\n"
    "    }\n"
    "    for (uint i = C - 1u; i >= 1u; i--) {\n"
    "        uint si = i * 32u + tid;\n"
    "        uint sp = uint(par[i]) * 32u + tid;\n"
    "        float di = d_arr[si];\n"
    "        float gi = ga_arr[si];\n"
    "        fc_arr[si] = gi / di;\n"
    "        float dp = d_arr[sp];\n"
    "        d_arr[sp] = fma(gi, (di - gi) / di, dp - gi);\n"
    "    }\n"
    "    bool fast_inv = true, has_nf = false, has_rng = false;\n"
    "    for (uint i = 0u; i < C; i++) {\n"
    "        uint s = i * 32u + tid;\n"
    "        float dv = d_arr[s];\n"
    "        if (!isfinite(dv)) has_nf = true;\n"
    "        else if (!(dv > 0.0f)) has_rng = true;\n"
    "        else if (dv < 1e-18f || dv > 1e18f) fast_inv = false;\n"
    "    }\n"
    "    if (has_nf) { st_or(st, NEURO_ST_NONFIN); return; }\n"
    "    if (has_rng) { st_or(st, NEURO_ST_RANGE); return; }\n"
    "    if (fast_inv) {\n"
    "        for (uint i = 0u; i < C; i++) {\n"
    "            uint s = i * 32u + tid;\n"
    "            id_arr[s] = 1.0f / d_arr[s];\n"
    "        }\n"
    "    }\n"
    "    for (uint t = 0u; t < T; t++) {\n"
    "        if (r_in_tg) {\n"
    "            for (uint i = 0u; i < C; i++) {\n"
    "                uint s = i * 32u + tid;\n"
    "                r_tg[s] = fma(cm_arr[s], v_tg[s], ff_arr[s]);\n"
    "            }\n"
    "            for (uint i = C - 1u; i >= 1u; i--) {\n"
    "                uint si = i * 32u + tid;\n"
    "                uint sp = uint(par[i]) * 32u + tid;\n"
    "                r_tg[sp] = fma(fc_arr[si], r_tg[si], r_tg[sp]);\n"
    "            }\n"
    "            {\n"
    "                float sol0 = fast_inv ? (r_tg[tid] * id_arr[tid]) : (r_tg[tid] / d_arr[tid]);\n"
    "                r_tg[tid] = sol0;\n"
    "                float vn0 = is_cn ? fma(2.0f, sol0, -v_tg[tid]) : sol0;\n"
    "                v_tg[tid] = vn0;\n"
    "                if (htr) traj_out[((ulong)b * T + t) * C] = vn0;\n"
    "            }\n"
    "            for (uint i = 1u; i < C; i++) {\n"
    "                uint si = i * 32u + tid;\n"
    "                uint sp = uint(par[i]) * 32u + tid;\n"
    "                float num = fma(ga_arr[si], r_tg[sp], r_tg[si]);\n"
    "                float sol = fast_inv ? (num * id_arr[si]) : (num / d_arr[si]);\n"
    "                r_tg[si] = sol;\n"
    "                float vn = is_cn ? fma(2.0f, sol, -v_tg[si]) : sol;\n"
    "                v_tg[si] = vn;\n"
    "                if (htr) traj_out[((ulong)b * T + t) * C + i] = vn;\n"
    "            }\n"
    "        } else if (v_in_tg) {\n"
    "            for (uint i = 0u; i < C; i++) {\n"
    "                uint s = i * 32u + tid;\n"
    "                r_dev[s] = fma(cm_arr[s], v_tg[s], ff_arr[s]);\n"
    "            }\n"
    "            for (uint i = C - 1u; i >= 1u; i--) {\n"
    "                uint si = i * 32u + tid;\n"
    "                uint sp = uint(par[i]) * 32u + tid;\n"
    "                r_dev[sp] = fma(fc_arr[si], r_dev[si], r_dev[sp]);\n"
    "            }\n"
    "            {\n"
    "                float sol0 = fast_inv ? (r_dev[tid] * id_arr[tid]) : (r_dev[tid] / d_arr[tid]);\n"
    "                r_dev[tid] = sol0;\n"
    "                float vn0 = is_cn ? fma(2.0f, sol0, -v_tg[tid]) : sol0;\n"
    "                v_tg[tid] = vn0;\n"
    "                if (htr) traj_out[((ulong)b * T + t) * C] = vn0;\n"
    "            }\n"
    "            for (uint i = 1u; i < C; i++) {\n"
    "                uint si = i * 32u + tid;\n"
    "                uint sp = uint(par[i]) * 32u + tid;\n"
    "                float num = fma(ga_arr[si], r_dev[sp], r_dev[si]);\n"
    "                float sol = fast_inv ? (num * id_arr[si]) : (num / d_arr[si]);\n"
    "                r_dev[si] = sol;\n"
    "                float vn = is_cn ? fma(2.0f, sol, -v_tg[si]) : sol;\n"
    "                v_tg[si] = vn;\n"
    "                if (htr) traj_out[((ulong)b * T + t) * C + i] = vn;\n"
    "            }\n"
    "        } else {\n"
    "            for (uint i = 0u; i < C; i++) {\n"
    "                uint s = i * 32u + tid;\n"
    "                r_dev[s] = fma(cm_arr[s], v_dev[s], ff_arr[s]);\n"
    "            }\n"
    "            for (uint i = C - 1u; i >= 1u; i--) {\n"
    "                uint si = i * 32u + tid;\n"
    "                uint sp = uint(par[i]) * 32u + tid;\n"
    "                r_dev[sp] = fma(fc_arr[si], r_dev[si], r_dev[sp]);\n"
    "            }\n"
    "            {\n"
    "                float sol0 = fast_inv ? (r_dev[tid] * id_arr[tid]) : (r_dev[tid] / d_arr[tid]);\n"
    "                r_dev[tid] = sol0;\n"
    "                float vn0 = is_cn ? fma(2.0f, sol0, -v_dev[tid]) : sol0;\n"
    "                v_dev[tid] = vn0;\n"
    "                if (htr) traj_out[((ulong)b * T + t) * C] = vn0;\n"
    "            }\n"
    "            for (uint i = 1u; i < C; i++) {\n"
    "                uint si = i * 32u + tid;\n"
    "                uint sp = uint(par[i]) * 32u + tid;\n"
    "                float num = fma(ga_arr[si], r_dev[sp], r_dev[si]);\n"
    "                float sol = fast_inv ? (num * id_arr[si]) : (num / d_arr[si]);\n"
    "                r_dev[si] = sol;\n"
    "                float vn = is_cn ? fma(2.0f, sol, -v_dev[si]) : sol;\n"
    "                v_dev[si] = vn;\n"
    "                if (htr) traj_out[((ulong)b * T + t) * C + i] = vn;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint i = 0u; i < C; i++) {\n"
    "        uint s = i * 32u + tid;\n"
    "        float vf = v_in_tg ? v_tg[s] : v_dev[s];\n"
    "        if (!isfinite(vf)) st_or(st, NEURO_ST_NONFIN);\n"
    "        v_out[base + i] = vf;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 3: Pair-Based STDP & Tsodyks-Markram ----------------\n"
    "kernel void k_val_stdp(device const uint *rp [[buffer(0)]],\n"
    "                       device const uint *ci [[buffer(1)]],\n"
    "                       device const float *win [[buffer(2)]],\n"
    "                       device const float *uin [[buffer(3)]],\n"
    "                       device const float *xin [[buffer(4)]],\n"
    "                       device const float *xpin [[buffer(5)]],\n"
    "                       device const float *ypin [[buffer(6)]],\n"
    "                       device atomic_uint *st [[buffer(7)]],\n"
    "                       constant StdpP &p [[buffer(8)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    if (gid == 0u) {\n"
    "        if (rp[0] != 0u || rp[p.n_neurons] != p.n_synapses) st_or(st, NEURO_ST_RANGE);\n"
    "    }\n"
    "    for (uint i = gid; i < p.n_neurons; i += gsz) {\n"
    "        if (rp[i] > rp[i + 1u]) st_or(st, NEURO_ST_RANGE);\n"
    "        float xp = xpin[i], yp = ypin[i];\n"
    "        if (!isfinite(xp) || !isfinite(yp)) st_or(st, NEURO_ST_NONFIN);\n"
    "        else if (xp < 0.0f || yp < 0.0f) st_or(st, NEURO_ST_RANGE);\n"
    "    }\n"
    "    bool do_tm = (p.mask & 1u) != 0u;\n"
    "    for (uint e = gid; e < p.n_synapses; e += gsz) {\n"
    "        if (ci[e] >= p.n_neurons) st_or(st, NEURO_ST_RANGE);\n"
    "        if (!isfinite(win[e])) st_or(st, NEURO_ST_NONFIN);\n"
    "        if (do_tm) {\n"
    "            float u = uin[e], x = xin[e];\n"
    "            if (!isfinite(u) || !isfinite(x)) st_or(st, NEURO_ST_NONFIN);\n"
    "            else if (u < 0.0f || u > 1.0f || x < 0.0f || x > 1.0f) st_or(st, NEURO_ST_RANGE);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void k_stdp_traces(device const uint *pre_sp [[buffer(0)]],\n"
    "                          device const uint *post_sp [[buffer(1)]],\n"
    "                          device const float *xpin [[buffer(2)]],\n"
    "                          device const float *ypin [[buffer(3)]],\n"
    "                          device float *xpout [[buffer(4)]],\n"
    "                          device float *ypout [[buffer(5)]],\n"
    "                          device float *xhist [[buffer(6)]],\n"
    "                          device float *yhist [[buffer(7)]],\n"
    "                          device uint *pm32 [[buffer(8)]],\n"
    "                          device uint *qm32 [[buffer(9)]],\n"
    "                          device atomic_uint *st [[buffer(10)]],\n"
    "                          constant StdpP &p [[buffer(11)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    if (gid >= p.n_neurons) return;\n"
    "    uint N = p.n_neurons, T = p.n_steps, words = p.words;\n"
    "    uint wi = gid >> 5u, bi = 1u << (gid & 31u);\n"
    "    float x = xpin[gid], y = ypin[gid];\n"
    "    uint pm = 0u, qm = 0u;\n"
    "    bool f32 = (p.mask & 4u) != 0u;\n"
    "    for (uint t = 0u; t < T; t++) {\n"
    "        x *= p.dp; y *= p.dm;\n"
    "        xhist[(ulong)t * N + gid] = x;\n"
    "        yhist[(ulong)t * N + gid] = y;\n"
    "        bool sp = (pre_sp[(ulong)t * words + wi] & bi) != 0u;\n"
    "        bool sq = (post_sp[(ulong)t * words + wi] & bi) != 0u;\n"
    "        if (sp) { x += 1.0f; if (f32) pm |= (1u << t); }\n"
    "        if (sq) { y += 1.0f; if (f32) qm |= (1u << t); }\n"
    "    }\n"
    "    if (!isfinite(x) || !isfinite(y)) st_or(st, NEURO_ST_NONFIN);\n"
    "    xpout[gid] = x; ypout[gid] = y;\n"
    "    if (f32) { pm32[gid] = pm; qm32[gid] = qm; }\n"
    "}\n"
    "static inline uint csr_find_row_range(device const uint *rp, uint lo, uint hi, uint e) {\n"
    "    while (lo + 1u < hi) {\n"
    "        uint mid = lo + ((hi - lo) >> 1u);\n"
    "        if (rp[mid] <= e) lo = mid; else hi = mid;\n"
    "    }\n"
    "    return lo;\n"
    "}\n"
    "kernel void k_stdp_edges(device const uint *rp [[buffer(0)]],\n"
    "                         device const uint *ci [[buffer(1)]],\n"
    "                         device const float *win [[buffer(2)]],\n"
    "                         device const float *uin [[buffer(3)]],\n"
    "                         device const float *xin [[buffer(4)]],\n"
    "                         device const uint *pre_sp [[buffer(5)]],\n"
    "                         device const uint *post_sp [[buffer(6)]],\n"
    "                         device const float *xhist [[buffer(7)]],\n"
    "                         device const float *yhist [[buffer(8)]],\n"
    "                         device const uint *pm32 [[buffer(9)]],\n"
    "                         device const uint *qm32 [[buffer(10)]],\n"
    "                         device float *wout [[buffer(11)]],\n"
    "                         device float *uout [[buffer(12)]],\n"
    "                         device float *xout [[buffer(13)]],\n"
    "                         device atomic_uint *st [[buffer(14)]],\n"
    "                         constant StdpP &p [[buffer(15)]],\n"
    "                         uint tgid [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint N = p.n_neurons, T = p.n_steps;\n"
    "    uint e_tg0 = p.e_lo + tgid * NEURO_TG;\n"
    "    threadgroup uint s_rlo, s_rhi;\n"
    "    if (tid == 0u && e_tg0 < p.e_hi) s_rlo = csr_find_row_range(rp, 0u, N, e_tg0);\n"
    "    if (tid == 1u && e_tg0 < p.e_hi) {\n"
    "        uint e_last = min(e_tg0 + NEURO_TG - 1u, p.e_hi - 1u);\n"
    "        s_rhi = csr_find_row_range(rp, 0u, N, e_last);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint e = e_tg0 + tid;\n"
    "    if (e >= p.e_hi) return;\n"
    "    uint row = (s_rlo == s_rhi) ? s_rlo : csr_find_row_range(rp, s_rlo, s_rhi + 1u, e);\n"
    "    uint col = ci[e];\n"
    "    bool do_tm = (p.mask & 1u) != 0u;\n"
    "    bool has_fac = (p.mask & 2u) != 0u;\n"
    "    bool f32 = (p.mask & 4u) != 0u;\n"
    "    float w = win[e];\n"
    "    if (f32) {\n"
    "        uint pm = pm32[row], qm = qm32[col];\n"
    "        uint act = pm | qm;\n"
    "        if (act == 0u) {\n"
    "            if (!isfinite(w)) st_or(st, NEURO_ST_NONFIN);\n"
    "            else w = clamp(w, p.w_min, p.w_max);\n"
    "        } else {\n"
    "            while (act != 0u) {\n"
    "                uint t = ctz(act);\n"
    "                act &= act - 1u;\n"
    "                uint bit = 1u << t;\n"
    "                if ((pm & bit) != 0u) w -= p.a_minus * yhist[(ulong)t * N + col];\n"
    "                if ((qm & bit) != 0u) w += p.a_plus * xhist[(ulong)t * N + row];\n"
    "                if (!isfinite(w)) { st_or(st, NEURO_ST_NONFIN); break; }\n"
    "                w = clamp(w, p.w_min, p.w_max);\n"
    "            }\n"
    "        }\n"
    "        wout[e] = w;\n"
    "        if (do_tm) {\n"
    "            float u = uin[e], x = xin[e];\n"
    "            if (pm == 0u) {\n"
    "                u = has_fac ? fma(u - p.u0, p.d_fac_all, p.u0) : p.u0;\n"
    "                x = fma(x - 1.0f, p.d_rec_all, 1.0f);\n"
    "            } else {\n"
    "                for (uint t = 0u; t < T; t++) {\n"
    "                    u = has_fac ? fma(u - p.u0, p.d_fac, p.u0) : p.u0;\n"
    "                    x = fma(x - 1.0f, p.d_rec, 1.0f);\n"
    "                    if ((pm & (1u << t)) != 0u) {\n"
    "                        u = has_fac ? (u + p.u0 * (1.0f - u)) : p.u0;\n"
    "                        x = x * (1.0f - u);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (!isfinite(u) || !isfinite(x)) st_or(st, NEURO_ST_NONFIN);\n"
    "            uout[e] = u; xout[e] = x;\n"
    "        }\n"
    "    } else {\n"
    "        uint rw = row >> 5u, rb = 1u << (row & 31u);\n"
    "        uint cw = col >> 5u, cb = 1u << (col & 31u);\n"
    "        float u = do_tm ? uin[e] : 0.0f;\n"
    "        float x = do_tm ? xin[e] : 0.0f;\n"
    "        for (uint t = 0u; t < T; t++) {\n"
    "            bool sp = (pre_sp[(ulong)t * p.words + rw] & rb) != 0u;\n"
    "            bool sq = (post_sp[(ulong)t * p.words + cw] & cb) != 0u;\n"
    "            if (sp) w -= p.a_minus * yhist[(ulong)t * N + col];\n"
    "            if (sq) w += p.a_plus * xhist[(ulong)t * N + row];\n"
    "            if (!isfinite(w)) { st_or(st, NEURO_ST_NONFIN); break; }\n"
    "            w = clamp(w, p.w_min, p.w_max);\n"
    "            if (do_tm) {\n"
    "                u = has_fac ? fma(u - p.u0, p.d_fac, p.u0) : p.u0;\n"
    "                x = fma(x - 1.0f, p.d_rec, 1.0f);\n"
    "                if (sp) {\n"
    "                    u = has_fac ? (u + p.u0 * (1.0f - u)) : p.u0;\n"
    "                    x = x * (1.0f - u);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (!isfinite(w)) st_or(st, NEURO_ST_NONFIN);\n"
    "        else w = clamp(w, p.w_min, p.w_max);\n"
    "        wout[e] = w;\n"
    "        if (do_tm) {\n"
    "            if (!isfinite(u) || !isfinite(x)) st_or(st, NEURO_ST_NONFIN);\n"
    "            uout[e] = u; xout[e] = x;\n"
    "        }\n"
    "    }\n"
    "}\n";
}

static NSString *neuro_msl_part3(void)
{
    return @
    "// ---------------- Pillar 4: Multi-Channel Spike Template Matching ----------------\n"
    "kernel void k_val_sm(device const float *rec [[buffer(0)]],\n"
    "                     device const float *tpl [[buffer(1)]],\n"
    "                     device atomic_uint *st [[buffer(2)]],\n"
    "                     constant SmP &p [[buffer(3)]],\n"
    "                     uint gid [[thread_position_in_grid]],\n"
    "                     uint gsz [[threads_per_grid]]) {\n"
    "    ulong ct = (ulong)p.C * p.T;\n"
    "    ulong kcw = (ulong)p.K * p.C * p.W;\n"
    "    for (ulong i = gid; i < ct; i += gsz) {\n"
    "        if (!isfinite(rec[i])) st_or(st, NEURO_ST_NONFIN);\n"
    "    }\n"
    "    for (ulong i = gid; i < kcw; i += gsz) {\n"
    "        if (!isfinite(tpl[i])) st_or(st, NEURO_ST_NONFIN);\n"
    "    }\n"
    "}\n"
    "kernel void k_sm_norms(device const float *tpl [[buffer(0)]],\n"
    "                       device float *norms [[buffer(1)]],\n"
    "                       device atomic_uint *st [[buffer(2)]],\n"
    "                       constant SmP &p [[buffer(3)]],\n"
    "                       uint tgid [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint s_id [[thread_index_in_simdgroup]],\n"
    "                       uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (tgid >= p.K) return;\n"
    "    uint cw = p.C * p.W;\n"
    "    ulong base = (ulong)tgid * cw;\n"
    "    float2 acc = float2(0.0f, 0.0f);\n"
    "    for (uint i = tid; i < cw; i += NEURO_TG) {\n"
    "        float v = tpl[base + i];\n"
    "        if (!isfinite(v)) st_or(st, NEURO_ST_NONFIN);\n"
    "        else acc = ssq_add(acc, v);\n"
    "    }\n"
    "    threadgroup float2 s_a[8];\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "        float2 o = float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off));\n"
    "        acc = ssq_merge(acc, o);\n"
    "    }\n"
    "    if (s_id == 0u) s_a[sg] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 ga = float2(0.0f, 0.0f);\n"
    "        for (uint k = 0u; k < 8u; k++) ga = ssq_merge(ga, s_a[k]);\n"
    "        float nrm = ga.x * sqrt(ga.y);\n"
    "        if (!isfinite(nrm)) st_or(st, NEURO_ST_NONFIN);\n"
    "        else if ((p.mask & 1u) != 0u && !(nrm > 0.0f)) st_or(st, NEURO_ST_RANGE);\n"
    "        norms[tgid] = nrm;\n"
    "    }\n"
    "}\n"
    "// Coalesced 32x32 tiled transpose rec[C][t_lo..t_hi+W-1) -> x_tc[win_len][C] with inline !isfinite check.\n"
    "kernel void k_sm_trans_x(device const float *rec [[buffer(0)]],\n"
    "                         device float *x_tc [[buffer(1)]],\n"
    "                         device atomic_uint *st [[buffer(2)]],\n"
    "                         constant SmP &p [[buffer(3)]],\n"
    "                         uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                         uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint win_len = (p.t_hi - p.t_lo) + p.W - 1u;\n"
    "    uint lt0 = tgid.x * 32u, c0 = tgid.y * 32u;\n"
    "    threadgroup float tile[32][33];\n"
    "    for (uint dr = 0u; dr < 32u; dr += 8u) {\n"
    "        uint r = tid2.y + dr;\n"
    "        uint c = c0 + r;\n"
    "        uint lt = lt0 + tid2.x;\n"
    "        float v = 0.0f;\n"
    "        if (c < p.C && lt < win_len) {\n"
    "            v = rec[(ulong)c * p.T + (p.t_lo + lt)];\n"
    "            if (!isfinite(v)) st_or(st, NEURO_ST_NONFIN);\n"
    "        }\n"
    "        tile[r][tid2.x] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint dr = 0u; dr < 32u; dr += 8u) {\n"
    "        uint r = tid2.y + dr;\n"
    "        uint lt = lt0 + r;\n"
    "        uint c = c0 + tid2.x;\n"
    "        if (lt < win_len && c < p.C) {\n"
    "            x_tc[(ulong)lt * p.C + c] = tile[tid2.x][r];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Pack templates [K][C][W] into [C_blk][W][16][k_pad] for double-buffered 64x64x16 MMA.\n"
    "kernel void k_sm_pack_tpl(device const float *tpl [[buffer(0)]],\n"
    "                          device const float *norms [[buffer(1)]],\n"
    "                          device float *pack [[buffer(2)]],\n"
    "                          device atomic_uint *st [[buffer(3)]],\n"
    "                          constant SmP &p [[buffer(4)]],\n"
    "                          uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint k_pad = ((p.K + 63u) & ~63u);\n"
    "    uint c_pad = ((p.C + 15u) & ~15u);\n"
    "    uint k = gid.x, tau = gid.y, c = gid.z;\n"
    "    if (k >= k_pad || tau >= p.W || c >= c_pad) return;\n"
    "    float val = 0.0f;\n"
    "    if (k < p.K && c < p.C) {\n"
    "        val = tpl[((ulong)k * p.C + c) * p.W + tau];\n"
    "        if ((p.mask & 1u) != 0u) {\n"
    "            float nrm = norms[k];\n"
    "            if (nrm >= 1e-18f && nrm <= 1e18f) val /= nrm;\n"
    "        }\n"
    "    }\n"
    "    uint cb = c >> 4u, cl = c & 15u;\n"
    "    ulong dst = (((ulong)cb * p.W + tau) * 16ull + cl) * k_pad + k;\n"
    "    pack[dst] = val;\n"
    "}\n"
    "// 256-thread (SGM=4, SGN=2) receptive-field-tiled 64x64x16 double-buffered simdgroup_float8x8 1D conv.\n"
    "// tau chunk = 32 -> smA[96][20] (7.5 KB) + smB[2][16][68] (8.5 KB) = 16 KB, HALF the pack bandwidth!\n"
    "kernel void k_sm_mma(device const float *x_tc [[buffer(0)]],\n"
    "                     device const float *pack [[buffer(1)]],\n"
    "                     device const float *norms [[buffer(2)]],\n"
    "                     device float *score [[buffer(3)]],\n"
    "                     device atomic_uint *st [[buffer(4)]],\n"
    "                     constant SmP &p [[buffer(5)]],\n"
    "                     uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                     uint tid [[thread_index_in_threadgroup]],\n"
    "                     uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint span = p.t_hi - p.t_lo;\n"
    "    uint lt0 = tgid.y * 64u;\n"
    "    uint k0_n = tgid.x * 64u;\n"
    "    if (lt0 >= span || k0_n >= p.K) return;\n"
    "    uint win_tot = span + p.W - 1u;\n"
    "    uint k_pad = ((p.K + 63u) & ~63u);\n"
    "    uint sg_r = sg >> 1u, sg_c = sg & 1u;\n"
    "    alignas(16) threadgroup float smA[96][20];\n"
    "    alignas(16) threadgroup float smB[2][16][68];\n"
    "    simdgroup_float8x8 acc[2][4];\n"
    "    for (uint i = 0u; i < 2u; i++)\n"
    "        for (uint j = 0u; j < 4u; j++)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint ar = tid >> 2u, ac = (tid & 3u) << 2u;\n"
    "    uint br = tid >> 4u, bc = (tid & 15u) << 2u;\n"
    "    bool al_c = ((p.C & 3u) == 0u);\n"
    "    uint n_cb = (p.C + 15u) >> 4u;\n"
    "    for (uint cb = 0u; cb < n_cb; cb++) {\n"
    "        uint c0 = cb << 4u;\n"
    "        bool full_c = (c0 + 16u <= p.C) && al_c;\n"
    "        ulong b_cb = ((ulong)cb * p.W) * 16ull * k_pad;\n"
    "        for (uint tau0 = 0u; tau0 < p.W; tau0 += 32u) {\n"
    "            uint t_len = min(32u, p.W - tau0);\n"
    "            uint win_c = 64u + t_len - 1u;\n"
    "            for (uint r = ar; r < win_c; r += 64u) {\n"
    "                uint lt = lt0 + tau0 + r;\n"
    "                if (lt < win_tot && full_c) {\n"
    "                    *(threadgroup float4 *)(&smA[r][ac]) = *(device const float4 *)(x_tc + (ulong)lt * p.C + c0 + ac);\n"
    "                } else {\n"
    "                    float4 v = float4(0.0f);\n"
    "                    if (lt < win_tot) {\n"
    "                        for (uint u = 0u; u < 4u; u++) {\n"
    "                            if (c0 + ac + u < p.C) v[u] = x_tc[(ulong)lt * p.C + c0 + ac + u];\n"
    "                        }\n"
    "                    }\n"
    "                    *(threadgroup float4 *)(&smA[r][ac]) = v;\n"
    "                }\n"
    "            }\n"
    "            float4 rb = *(device const float4 *)(pack + b_cb + ((ulong)tau0 * 16u + br) * k_pad + k0_n + bc);\n"
    "            *(threadgroup float4 *)(&smB[0][br][bc]) = rb;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint cur = 0u;\n"
    "            for (uint tl = 0u; tl < t_len; tl++) {\n"
    "                if (tl + 1u < t_len) {\n"
    "                    rb = *(device const float4 *)(pack + b_cb + ((ulong)(tau0 + tl + 1u) * 16u + br) * k_pad + k0_n + bc);\n"
    "                }\n"
    "                simdgroup_float8x8 am0, am1, bm[4];\n"
    "                simdgroup_load(am0, &smA[sg_r * 16u + tl][0], 20u);\n"
    "                simdgroup_load(am1, &smA[sg_r * 16u + 8u + tl][0], 20u);\n"
    "                for (uint j = 0u; j < 4u; j++) simdgroup_load(bm[j], &smB[cur][0][sg_c * 32u + j * 8u], 68u);\n"
    "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[0][j], am0, bm[j], acc[0][j]);\n"
    "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[1][j], am1, bm[j], acc[1][j]);\n"
    "                simdgroup_load(am0, &smA[sg_r * 16u + tl][8], 20u);\n"
    "                simdgroup_load(am1, &smA[sg_r * 16u + 8u + tl][8], 20u);\n"
    "                for (uint j = 0u; j < 4u; j++) simdgroup_load(bm[j], &smB[cur][8][sg_c * 32u + j * 8u], 68u);\n"
    "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[0][j], am0, bm[j], acc[0][j]);\n"
    "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[1][j], am1, bm[j], acc[1][j]);\n"
    "                if (tl + 1u < t_len) {\n"
    "                    cur ^= 1u;\n"
    "                    *(threadgroup float4 *)(&smB[cur][br][bc]) = rb;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    bool do_norm = (p.mask & 1u) != 0u;\n"
    "    threadgroup float *cblk = &smB[0][0][0];\n"
    "    threadgroup float *s_rn = &smA[0][0];\n"
    "    if (do_norm) {\n"
    "        uint r_flag = 0u;\n"
    "        if (tid < 64u) {\n"
    "            float nrm = (k0_n + tid < p.K) ? norms[k0_n + tid] : 1.0f;\n"
    "            bool rare = (nrm < 1e-18f || nrm > 1e18f);\n"
    "            s_rn[tid] = rare ? nrm : 0.0f;\n"
    "            r_flag = rare ? 1u : 0u;\n"
    "        }\n"
    "        uint any_r = simd_or(r_flag);\n"
    "        if (sg < 2u && (tid & 31u) == 0u) s_rn[64u + sg] = float(any_r);\n"
    "    }\n"
    "    for (uint half_r = 0u; half_r < 2u; half_r++) {\n"
    "        if ((sg_r >> 1u) == half_r) {\n"
    "            uint lr0 = (sg_r & 1u) * 16u;\n"
    "            for (uint i = 0u; i < 2u; i++)\n"
    "                for (uint j = 0u; j < 4u; j++)\n"
    "                    simdgroup_store(acc[i][j], cblk + (lr0 + i * 8u) * 68u + sg_c * 32u + j * 8u, 68u);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        bool no_rare = (!do_norm) || (s_rn[64] == 0.0f && s_rn[65] == 0.0f);\n"
    "        if (no_rare && ((p.mask & 4u) != 0u) && ((p.K & 3u) == 0u) && (lt0 + half_r * 32u + 32u <= span) && (k0_n + 64u <= p.K)) {\n"
    "            for (uint idx = tid; idx < 32u * 16u; idx += 256u) {\n"
    "                uint lr = idx >> 4u, lc = (idx & 15u) << 2u;\n"
    "                float4 v = *(threadgroup float4 *)(cblk + lr * 68u + lc);\n"
    "                if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) st_or(st, NEURO_ST_NONFIN);\n"
    "                *(device float4 *)(score + (ulong)(p.t_lo + lt0 + half_r * 32u + lr) * p.K + k0_n + lc) = v;\n"
    "            }\n"
    "        } else {\n"
    "            for (uint idx = tid; idx < 32u * 64u; idx += 256u) {\n"
    "                uint lr = idx >> 6u, lc = idx & 63u;\n"
    "                uint gt = p.t_lo + lt0 + half_r * 32u + lr;\n"
    "                uint gk = k0_n + lc;\n"
    "                if (gt < p.t_hi && gk < p.K) {\n"
    "                    float val = cblk[lr * 68u + lc];\n"
    "                    if (do_norm && s_rn[lc] != 0.0f) val /= s_rn[lc];\n"
    "                    if (!isfinite(val)) st_or(st, NEURO_ST_NONFIN);\n"
    "                    score[(ulong)gt * p.K + gk] = val;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (half_r == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "kernel void k_sm_argmax(device const float *score [[buffer(0)]],\n"
    "                        device float *best_sc [[buffer(1)]],\n"
    "                        device uint *best_k [[buffer(2)]],\n"
    "                        device atomic_uint *st [[buffer(3)]],\n"
    "                        constant SmP &p [[buffer(4)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    if (gid >= p.t_out) return;\n"
    "    ulong base = (ulong)gid * p.K;\n"
    "    float mx = score[base];\n"
    "    if (!isfinite(mx)) { st_or(st, NEURO_ST_NONFIN); return; }\n"
    "    uint mk = 0u;\n"
    "    for (uint k = 1u; k < p.K; k++) {\n"
    "        float v = score[base + k];\n"
    "        if (!isfinite(v)) { st_or(st, NEURO_ST_NONFIN); return; }\n"
    "        if (v > mx) { mx = v; mk = k; }\n"
    "    }\n"
    "    best_sc[gid] = mx; best_k[gid] = mk;\n"
    "}\n"
    "kernel void k_sm_nms_mark(device const float *best_sc [[buffer(0)]],\n"
    "                          device uint *is_pk [[buffer(1)]],\n"
    "                          device uint *blk_cnt [[buffer(2)]],\n"
    "                          device atomic_uint *st [[buffer(3)]],\n"
    "                          constant SmP &p [[buffer(4)]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_position_in_threadgroup]],\n"
    "                          uint s_id [[thread_index_in_simdgroup]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint t = tgid * NEURO_TG + tid;\n"
    "    uint pk = 0u;\n"
    "    if (t < p.t_out) {\n"
    "        float s = best_sc[t];\n"
    "        if (s >= p.threshold) {\n"
    "            uint R = p.nms_radius;\n"
    "            uint lo = t > R ? (t - R) : 0u;\n"
    "            uint hi = (t + R < p.t_out) ? (t + R) : (p.t_out - 1u);\n"
    "            pk = 1u;\n"
    "            for (uint j = lo; j < t; j++) { if (best_sc[j] >= s) { pk = 0u; break; } }\n"
    "            for (uint j = t + 1u; j <= hi && pk != 0u; j++) { if (best_sc[j] > s) { pk = 0u; break; } }\n"
    "        }\n"
    "        is_pk[t] = pk;\n"
    "    }\n"
    "    threadgroup uint s_sg[8];\n"
    "    uint sum = simd_sum(pk);\n"
    "    if (s_id == 0u) s_sg[sg] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint tot = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) tot += s_sg[k];\n"
    "        blk_cnt[tgid] = tot;\n"
    "    }\n"
    "}\n"
    "kernel void k_sm_nms_prefix(device const uint *blk_cnt [[buffer(0)]],\n"
    "                            device uint *blk_off [[buffer(1)]],\n"
    "                            device uint *sp_cnt [[buffer(2)]],\n"
    "                            device atomic_uint *st [[buffer(3)]],\n"
    "                            constant uint &n_blk [[buffer(4)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (tid != 0u) return;\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) { sp_cnt[0] = 0u; return; }\n"
    "    uint acc = 0u;\n"
    "    for (uint b = 0u; b < n_blk; b++) {\n"
    "        blk_off[b] = acc;\n"
    "        acc += blk_cnt[b];\n"
    "    }\n"
    "    sp_cnt[0] = acc;\n"
    "}\n"
    "kernel void k_sm_nms_compact(device const float *best_sc [[buffer(0)]],\n"
    "                             device const uint *best_k [[buffer(1)]],\n"
    "                             device const float *norms [[buffer(2)]],\n"
    "                             device const uint *is_pk [[buffer(3)]],\n"
    "                             device const uint *blk_off [[buffer(4)]],\n"
    "                             device uint *sp_t [[buffer(5)]],\n"
    "                             device uint *sp_k [[buffer(6)]],\n"
    "                             device float *sp_a [[buffer(7)]],\n"
    "                             device atomic_uint *st [[buffer(8)]],\n"
    "                             constant SmP &p [[buffer(9)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_position_in_threadgroup]],\n"
    "                             uint s_id [[thread_index_in_simdgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint t = tgid * NEURO_TG + tid;\n"
    "    uint pk = (t < p.t_out) ? is_pk[t] : 0u;\n"
    "    uint loc = simd_prefix_exclusive_sum(pk);\n"
    "    uint sg_sum = simd_sum(pk);\n"
    "    threadgroup uint s_off[8];\n"
    "    if (s_id == 0u) s_off[sg] = sg_sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg_base = 0u;\n"
    "    for (uint k = 0u; k < sg; k++) sg_base += s_off[k];\n"
    "    if (pk != 0u) {\n"
    "        uint pos = blk_off[tgid] + sg_base + loc;\n"
    "        if (pos < p.max_spikes) {\n"
    "            uint k = best_k[t];\n"
    "            float amp = ((p.mask & 1u) != 0u) ? (best_sc[t] / norms[k]) : best_sc[t];\n"
    "            if (!isfinite(amp)) st_or(st, NEURO_ST_NONFIN);\n"
    "            sp_t[pos] = t; sp_k[pos] = k;\n"
    "            sp_a[pos] = amp;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 5: EEG/MEG Inverse Source Localization ----------------\n"
    "kernel void k_val_sloc(device const float *L [[buffer(0)]],\n"
    "                       device const float *C [[buffer(1)]],\n"
    "                       device const float *Y [[buffer(2)]],\n"
    "                       device atomic_uint *st [[buffer(3)]],\n"
    "                       constant SlocP &p [[buffer(4)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    ulong md = (ulong)p.M * p.D, mm = (ulong)p.M * p.M, mb = (ulong)p.M * p.B;\n"
    "    for (ulong i = gid; i < md; i += gsz) { if (!isfinite(L[i])) st_or(st, NEURO_ST_NONFIN); }\n"
    "    for (ulong i = gid; i < mm; i += gsz) { if (!isfinite(C[i])) st_or(st, NEURO_ST_NONFIN); }\n"
    "    for (ulong i = gid; i < mb; i += gsz) { if (!isfinite(Y[i])) st_or(st, NEURO_ST_NONFIN); }\n"
    "}\n"
    "static inline float4 sloc_ld4(device const float *buf, uint row, uint rows, uint col, uint cols, uint ld, uint base_c, bool al) {\n"
    "    if (row < rows && col + 3u < cols && al) {\n"
    "        return *(device const float4 *)(buf + (ulong)row * ld + base_c + col);\n"
    "    }\n"
    "    float4 v = float4(0.0f);\n"
    "    if (row < rows) {\n"
    "        for (uint u = 0u; u < 4u; u++) if (col + u < cols) v[u] = buf[(ulong)row * ld + base_c + col + u];\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "// Split-K lower-triangle Gram partial: Gpart[sp][r][c] = sum_{d in split sp} L[r,d] * L[c,d] (r0 >= c0).\n"
    "// 256-thread double-buffered 64x64x16 MMA (acc[2][4]) with inline !isfinite check on L.\n"
    "kernel void k_sloc_gram_part(device const float *L [[buffer(0)]],\n"
    "                             device float *Gpart [[buffer(1)]],\n"
    "                             device atomic_uint *st [[buffer(2)]],\n"
    "                             constant SlocP &p [[buffer(3)]],\n"
    "                             uint3 tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint r0 = tgid.y * 64u, c0 = tgid.x * 64u, sp = tgid.z;\n"
    "    if (r0 >= p.M || c0 >= p.M || r0 < c0) return;\n"
    "    uint n_sp = (p.pad0 > 0u) ? p.pad0 : 1u;\n"
    "    uint d_chunks = (p.D + 15u) >> 4u;\n"
    "    uint d_lo = ((sp * d_chunks) / n_sp) << 4u;\n"
    "    uint d_hi = (((sp + 1u) * d_chunks) / n_sp) << 4u;\n"
    "    if (d_hi > p.D) d_hi = p.D;\n"
    "    alignas(16) threadgroup float smA[2][64][20], smB[2][64][20];\n"
    "    uint sg_r = sg >> 1u, sg_c = sg & 1u;\n"
    "    simdgroup_float8x8 acc[2][4];\n"
    "    for (uint i = 0u; i < 2u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint ar = tid >> 2u, ac = (tid & 3u) << 2u;\n"
    "    bool al_d = ((p.D & 3u) == 0u) && ((p.mask & 2u) != 0u);\n"
    "    if (d_lo < d_hi) {\n"
    "        float4 ra = sloc_ld4(L, r0 + ar, p.M, d_lo + ac, d_hi, p.D, 0u, al_d);\n"
    "        float4 rb = sloc_ld4(L, c0 + ar, p.M, d_lo + ac, d_hi, p.D, 0u, al_d);\n"
    "        if (!isfinite(ra.x) || !isfinite(ra.y) || !isfinite(ra.z) || !isfinite(ra.w)) st_or(st, NEURO_ST_NONFIN);\n"
    "        *(threadgroup float4 *)(&smA[0][ar][ac]) = ra;\n"
    "        *(threadgroup float4 *)(&smB[0][ar][ac]) = rb;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint cur = 0u;\n"
    "        for (uint d0 = d_lo; d0 < d_hi; d0 += 16u) {\n"
    "            if (d0 + 16u < d_hi) {\n"
    "                ra = sloc_ld4(L, r0 + ar, p.M, d0 + 16u + ac, d_hi, p.D, 0u, al_d);\n"
    "                rb = sloc_ld4(L, c0 + ar, p.M, d0 + 16u + ac, d_hi, p.D, 0u, al_d);\n"
    "                if (!isfinite(ra.x) || !isfinite(ra.y) || !isfinite(ra.z) || !isfinite(ra.w)) st_or(st, NEURO_ST_NONFIN);\n"
    "            }\n"
    "            simdgroup_float8x8 am0, am1, bm[4];\n"
    "            simdgroup_load(am0, &smA[cur][sg_r * 16u][0], 20u);\n"
    "            simdgroup_load(am1, &smA[cur][sg_r * 16u + 8u][0], 20u);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_load(bm[j], &smB[cur][sg_c * 32u + j * 8u][0], 20u, ulong2(0u), true);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[0][j], am0, bm[j], acc[0][j]);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[1][j], am1, bm[j], acc[1][j]);\n"
    "            simdgroup_load(am0, &smA[cur][sg_r * 16u][8], 20u);\n"
    "            simdgroup_load(am1, &smA[cur][sg_r * 16u + 8u][8], 20u);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_load(bm[j], &smB[cur][sg_c * 32u + j * 8u][8], 20u, ulong2(0u), true);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[0][j], am0, bm[j], acc[0][j]);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[1][j], am1, bm[j], acc[1][j]);\n"
    "            if (d0 + 16u < d_hi) {\n"
    "                cur ^= 1u;\n"
    "                *(threadgroup float4 *)(&smA[cur][ar][ac]) = ra;\n"
    "                *(threadgroup float4 *)(&smB[cur][ar][ac]) = rb;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    ulong sp_off = (ulong)sp * p.M * p.M;\n"
    "    threadgroup float *cblk = &smA[0][0][0];\n"
    "    for (uint half_r = 0u; half_r < 2u; half_r++) {\n"
    "        if ((sg_r >> 1u) == half_r) {\n"
    "            uint lr0 = (sg_r & 1u) * 16u;\n"
    "            for (uint i = 0u; i < 2u; i++)\n"
    "                for (uint j = 0u; j < 4u; j++)\n"
    "                    simdgroup_store(acc[i][j], cblk + (lr0 + i * 8u) * 68u + sg_c * 32u + j * 8u, 68u);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < 32u * 64u; idx += 256u) {\n"
    "            uint rr = idx >> 6u, cc = idx & 63u;\n"
    "            uint r = r0 + half_r * 32u + rr, c = c0 + cc;\n"
    "            if (r < p.M && c < p.M) {\n"
    "                Gpart[sp_off + (ulong)r * p.M + c] = cblk[rr * 68u + cc];\n"
    "            }\n"
    "        }\n"
    "        if (half_r == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "// Deterministically reduce Split-K lower-triangle Gpart into symmetric G = L L^T + lambda * sym(C).\n"
    "kernel void k_sloc_gram_reduce(device const float *Gpart [[buffer(0)]],\n"
    "                               device const float *C [[buffer(1)]],\n"
    "                               device float *G [[buffer(2)]],\n"
    "                               device atomic_uint *st [[buffer(3)]],\n"
    "                               constant SlocP &p [[buffer(4)]],\n"
    "                               uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint M = p.M, mm = M * M;\n"
    "    if (gid >= mm) return;\n"
    "    uint r = gid / M, c = gid - r * M;\n"
    "    float c1 = C[(ulong)r * M + c], c2 = C[(ulong)c * M + r];\n"
    "    if (!isfinite(c1) || !isfinite(c2)) { st_or(st, NEURO_ST_NONFIN); return; }\n"
    "    float cv = 0.5f * c1 + 0.5f * c2;\n"
    "    float gv;\n"
    "    if (p.method == 3u) {\n"
    "        gv = cv + ((r == c) ? p.lambda : 0.0f);\n"
    "    } else {\n"
    "        uint lr = (r >= c) ? r : c, lc = (r >= c) ? c : r;\n"
    "        uint n_sp = (p.pad0 > 0u) ? p.pad0 : 1u;\n"
    "        float acc = 0.0f;\n"
    "        ulong idx = (ulong)lr * M + lc;\n"
    "        for (uint sp = 0u; sp < n_sp; sp++) acc += Gpart[(ulong)sp * mm + idx];\n"
    "        gv = acc + p.lambda * cv;\n"
    "    }\n"
    "    if (!isfinite(gv)) st_or(st, NEURO_ST_NONFIN);\n"
    "    G[gid] = gv;\n"
    "}\n"
    "// Single-TG Cholesky of sym(C) and G, plus lower inverse R^{-1}.\n"
    "kernel void k_sloc_chol(device const float *C [[buffer(0)]],\n"
    "                        device float *G [[buffer(1)]],\n"
    "                        device float *Lc [[buffer(2)]],\n"
    "                        device float *Rinv [[buffer(3)]],\n"
    "                        device atomic_uint *st [[buffer(4)]],\n"
    "                        constant SlocP &p [[buffer(5)]],\n"
    "                        uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint M = p.M;\n"
    "    uint mm = M * M;\n"
    "    for (uint idx = tid; idx < mm; idx += NEURO_TG) {\n"
    "        uint r = idx / M, c = idx - r * M;\n"
    "        Lc[idx] = 0.5f * C[idx] + 0.5f * C[(ulong)c * M + r];\n"
    "        Rinv[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    // Factor Lc (validate C is SPD) and G = R R^T.\n"
    "    for (uint j = 0u; j < M; j++) {\n"
    "        if (tid == 0u) {\n"
    "            float sc = Lc[(ulong)j * M + j], sgv = G[(ulong)j * M + j];\n"
    "            for (uint k = 0u; k < j; k++) {\n"
    "                float vc = Lc[(ulong)j * M + k], vg = G[(ulong)j * M + k];\n"
    "                sc -= vc * vc; sgv -= vg * vg;\n"
    "            }\n"
    "            if (!isfinite(sc) || !isfinite(sgv)) st_or(st, NEURO_ST_NONFIN);\n"
    "            else if (!(sc > 0.0f) || !(sgv > 0.0f)) st_or(st, NEURO_ST_RANGE);\n"
    "            Lc[(ulong)j * M + j] = (sc > 0.0f) ? sqrt(sc) : 1.0f;\n"
    "            G[(ulong)j * M + j] = (sgv > 0.0f) ? sqrt(sgv) : 1.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "        float dc = Lc[(ulong)j * M + j], dg = G[(ulong)j * M + j];\n"
    "        for (uint i = j + 1u + tid; i < M; i += NEURO_TG) {\n"
    "            float tc = Lc[(ulong)i * M + j], tg = G[(ulong)i * M + j];\n"
    "            for (uint k = 0u; k < j; k++) {\n"
    "                tc -= Lc[(ulong)i * M + k] * Lc[(ulong)j * M + k];\n"
    "                tg -= G[(ulong)i * M + k] * G[(ulong)j * M + k];\n"
    "            }\n"
    "            float vc_o = tc / dc, vg_o = tg / dg;\n"
    "            if (!isfinite(vc_o) || !isfinite(vg_o)) st_or(st, NEURO_ST_NONFIN);\n"
    "            Lc[(ulong)i * M + j] = vc_o;\n"
    "            G[(ulong)i * M + j] = vg_o;\n"
    "        }\n"
    "        for (uint i = tid; i < j; i += NEURO_TG) {\n"
    "            Lc[(ulong)i * M + j] = 0.0f; G[(ulong)i * M + j] = 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    // Compute Rinv = R^{-1} (solve R * Rinv = I across columns in parallel).\n"
    "    for (uint col = tid; col < M; col += NEURO_TG) {\n"
    "        for (uint i = col; i < M; i++) {\n"
    "            float s = (i == col) ? 1.0f : 0.0f;\n"
    "            for (uint k = col; k < i; k++) s -= G[(ulong)i * M + k] * Rinv[(ulong)k * M + col];\n"
    "            float v = s / G[(ulong)i * M + i];\n"
    "            if (!isfinite(v)) st_or(st, NEURO_ST_NONFIN);\n"
    "            Rinv[(ulong)i * M + col] = v;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Solve G * X = Y (for X [M x B]) OR build dSPM norm_mat = Lc^T G^{-1} (when mode == 1).\n"
    "kernel void k_sloc_trsm(device const float *R [[buffer(0)]],\n"
    "                        device const float *rhs [[buffer(1)]],\n"
    "                        device float *out [[buffer(2)]],\n"
    "                        device atomic_uint *st [[buffer(3)]],\n"
    "                        constant uint &M [[buffer(4)]],\n"
    "                        constant uint &cols [[buffer(5)]],\n"
    "                        constant uint &transpose_out [[buffer(6)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    if (gid >= cols) return;\n"
    "    float tmp[512];\n"
    "    for (uint i = 0u; i < M; i++) {\n"
    "        float s = rhs[(ulong)i * cols + gid];\n"
    "        for (uint k = 0u; k < i; k++) s -= R[(ulong)i * M + k] * tmp[k];\n"
    "        float vf = s / R[(ulong)i * M + i];\n"
    "        if (!isfinite(vf)) st_or(st, NEURO_ST_NONFIN);\n"
    "        tmp[i] = vf;\n"
    "    }\n"
    "    for (uint ii = M; ii > 0u; ii--) {\n"
    "        uint i = ii - 1u;\n"
    "        float s = tmp[i];\n"
    "        for (uint k = i + 1u; k < M; k++) s -= R[(ulong)k * M + i] * tmp[k];\n"
    "        float v = s / R[(ulong)i * M + i];\n"
    "        if (!isfinite(v)) st_or(st, NEURO_ST_NONFIN);\n"
    "        tmp[i] = v;\n"
    "        if (transpose_out != 0u) out[(ulong)gid * M + i] = v;\n"
    "        else out[(ulong)i * cols + gid] = v;\n"
    "    }\n"
    "}\n"
    "// Fused zero-DRAM-V column norm: denom[d] = ||(norm_mat @ L)[:, d]||_2 (or squared for LCMV, 1 for MNE).\n"
    "// Loops over all m0 tiles in-register/TG SRAM -> zero 16 MB V traffic and zero cache-set conflicts!\n"
    "kernel void k_sloc_vnorm_mma(device const float *nmat [[buffer(0)]],\n"
    "                             device const float *L [[buffer(1)]],\n"
    "                             device float *denom [[buffer(2)]],\n"
    "                             device float *norm_out [[buffer(3)]],\n"
    "                             device atomic_uint *st [[buffer(4)]],\n"
    "                             constant SlocP &p [[buffer(5)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint d_span = p.d_hi - p.d_lo;\n"
    "    uint d0 = tgid * 64u;\n"
    "    if (d0 >= d_span) return;\n"
    "    if (p.method == 0u) {\n"
    "        if (tid < 64u && d0 + tid < d_span) {\n"
    "            denom[d0 + tid] = 1.0f;\n"
    "            if ((p.mask & 1u) != 0u) norm_out[p.d_lo + d0 + tid] = 1.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    alignas(16) threadgroup float smA[2][64][20], smB[2][16][68];\n"
    "    threadgroup float s_ssq[64], s_mx[64];\n"
    "    threadgroup float p_ssq[4][64], p_mx[4][64];\n"
    "    if (tid < 64u) { s_ssq[tid] = 0.0f; s_mx[tid] = 0.0f; }\n"
    "    uint sg_r = sg >> 1u, sg_c = sg & 1u;\n"
    "    uint ar = tid >> 2u, ac = (tid & 3u) << 2u;\n"
    "    uint br = tid >> 4u, bc = (tid & 15u) << 2u;\n"
    "    bool al_m = ((p.M & 3u) == 0u);\n"
    "    bool al_l = (((p.D | p.d_lo) & 3u) == 0u) && ((p.mask & 2u) != 0u);\n"
    "    for (uint m0 = 0u; m0 < p.M; m0 += 64u) {\n"
    "        simdgroup_float8x8 acc[2][4];\n"
    "        for (uint i = 0u; i < 2u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        float4 ra = sloc_ld4(nmat, m0 + ar, p.M, ac, p.M, p.M, 0u, al_m);\n"
    "        float4 rb = sloc_ld4(L, br, p.M, d0 + bc, d_span, p.D, p.d_lo, al_l);\n"
    "        *(threadgroup float4 *)(&smA[0][ar][ac]) = ra;\n"
    "        *(threadgroup float4 *)(&smB[0][br][bc]) = rb;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint cur = 0u;\n"
    "        for (uint k0 = 0u; k0 < p.M; k0 += 16u) {\n"
    "            if (k0 + 16u < p.M) {\n"
    "                ra = sloc_ld4(nmat, m0 + ar, p.M, k0 + 16u + ac, p.M, p.M, 0u, al_m);\n"
    "                rb = sloc_ld4(L, k0 + 16u + br, p.M, d0 + bc, d_span, p.D, p.d_lo, al_l);\n"
    "            }\n"
    "            simdgroup_float8x8 am0, am1, bm[4];\n"
    "            simdgroup_load(am0, &smA[cur][sg_r * 16u][0], 20u);\n"
    "            simdgroup_load(am1, &smA[cur][sg_r * 16u + 8u][0], 20u);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_load(bm[j], &smB[cur][0][sg_c * 32u + j * 8u], 68u);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[0][j], am0, bm[j], acc[0][j]);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[1][j], am1, bm[j], acc[1][j]);\n"
    "            simdgroup_load(am0, &smA[cur][sg_r * 16u][8], 20u);\n"
    "            simdgroup_load(am1, &smA[cur][sg_r * 16u + 8u][8], 20u);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_load(bm[j], &smB[cur][8][sg_c * 32u + j * 8u], 68u);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[0][j], am0, bm[j], acc[0][j]);\n"
    "            for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[1][j], am1, bm[j], acc[1][j]);\n"
    "            if (k0 + 16u < p.M) {\n"
    "                cur ^= 1u;\n"
    "                *(threadgroup float4 *)(&smA[cur][ar][ac]) = ra;\n"
    "                *(threadgroup float4 *)(&smB[cur][br][bc]) = rb;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        threadgroup float *cblk = &smB[0][0][0];\n"
    "        for (uint half_r = 0u; half_r < 2u; half_r++) {\n"
    "            if ((sg_r >> 1u) == half_r) {\n"
    "                uint lr0 = (sg_r & 1u) * 16u;\n"
    "                for (uint i = 0u; i < 2u; i++)\n"
    "                    for (uint j = 0u; j < 4u; j++)\n"
    "                        simdgroup_store(acc[i][j], cblk + (lr0 + i * 8u) * 68u + sg_c * 32u + j * 8u, 68u);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint col = tid & 63u, grp = tid >> 6u;\n"
    "            uint rm0 = m0 + half_r * 32u + grp * 8u;\n"
    "            float lssq = 0.0f, lmx = 0.0f;\n"
    "            if (d0 + col < d_span) {\n"
    "                for (uint r = 0u; r < 8u; r++) {\n"
    "                    if (rm0 + r < p.M) {\n"
    "                        float v = cblk[(grp * 8u + r) * 68u + col];\n"
    "                        if (!isfinite(v)) { st_or(st, NEURO_ST_NONFIN); }\n"
    "                        else {\n"
    "                            float av = fabs(v);\n"
    "                            lmx = (av > lmx) ? av : lmx;\n"
    "                            lssq = fma(v, v, lssq);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            p_ssq[grp][col] = lssq;\n"
    "            p_mx[grp][col] = lmx;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid < 64u) {\n"
    "                s_ssq[tid] += (p_ssq[0][tid] + p_ssq[1][tid]) + (p_ssq[2][tid] + p_ssq[3][tid]);\n"
    "                float m01 = (p_mx[0][tid] > p_mx[1][tid]) ? p_mx[0][tid] : p_mx[1][tid];\n"
    "                float m23 = (p_mx[2][tid] > p_mx[3][tid]) ? p_mx[2][tid] : p_mx[3][tid];\n"
    "                float mb = (m01 > m23) ? m01 : m23;\n"
    "                if (mb > s_mx[tid]) s_mx[tid] = mb;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (tid < 64u && d0 + tid < d_span) {\n"
    "        float mx = s_mx[tid], ssq = s_ssq[tid], l2;\n"
    "        if (mx == 0.0f) {\n"
    "            l2 = 0.0f;\n"
    "        } else if (isfinite(ssq) && ssq > 1e-30f && ssq < 1e30f) {\n"
    "            l2 = sqrt(ssq);\n"
    "        } else {\n"
    "            float s2 = 0.0f;\n"
    "            uint gd = p.d_lo + d0 + tid;\n"
    "            for (uint m = 0u; m < p.M; m++) {\n"
    "                float vm = 0.0f;\n"
    "                for (uint k = 0u; k < p.M; k++) vm = fma(nmat[(ulong)m * p.M + k], L[(ulong)k * p.D + gd], vm);\n"
    "                if (!isfinite(vm)) { st_or(st, NEURO_ST_NONFIN); return; }\n"
    "                float u = vm / mx;\n"
    "                s2 = fma(u, u, s2);\n"
    "            }\n"
    "            l2 = mx * sqrt(s2);\n"
    "        }\n"
    "        float val = (p.method == 3u) ? (l2 * l2) : l2;\n"
    "        if (!isfinite(val)) { st_or(st, NEURO_ST_NONFIN); return; }\n"
    "        denom[d0 + tid] = val;\n"
    "        if ((p.mask & 1u) != 0u) norm_out[p.d_lo + d0 + tid] = val;\n"
    "    }\n"
    "}\n"
    "// Compute J[d_lo..d_hi, 0..B) = diag(denom)^{-1} * L^T @ X via 256-thread double-buffered 64x64x16 MMA.\n"
    "kernel void k_sloc_gemm_j(device const float *L [[buffer(0)]],\n"
    "                          device const float *X [[buffer(1)]],\n"
    "                          device const float *denom [[buffer(2)]],\n"
    "                          device float *J [[buffer(3)]],\n"
    "                          device atomic_uint *st [[buffer(4)]],\n"
    "                          constant SlocP &p [[buffer(5)]],\n"
    "                          uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint d_span = p.d_hi - p.d_lo;\n"
    "    uint d0 = tgid.y * 64u, b0 = tgid.x * 64u;\n"
    "    if (d0 >= d_span || b0 >= p.B) return;\n"
    "    alignas(16) threadgroup float smA[2][16][68], smB[2][16][68];\n"
    "    uint sg_r = sg >> 1u, sg_c = sg & 1u;\n"
    "    simdgroup_float8x8 acc[2][4];\n"
    "    for (uint i = 0u; i < 2u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint lr = tid >> 4u, lc = (tid & 15u) << 2u;\n"
    "    bool al_l = (((p.D | p.d_lo) & 3u) == 0u) && ((p.mask & 2u) != 0u);\n"
    "    bool al_x = ((p.B & 3u) == 0u);\n"
    "    float4 ra = sloc_ld4(L, lr, p.M, d0 + lc, d_span, p.D, p.d_lo, al_l);\n"
    "    float4 rb = sloc_ld4(X, lr, p.M, b0 + lc, p.B, p.B, 0u, al_x);\n"
    "    *(threadgroup float4 *)(&smA[0][lr][lc]) = ra;\n"
    "    *(threadgroup float4 *)(&smB[0][lr][lc]) = rb;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint cur = 0u;\n"
    "    for (uint k0 = 0u; k0 < p.M; k0 += 16u) {\n"
    "        if (k0 + 16u < p.M) {\n"
    "            ra = sloc_ld4(L, k0 + 16u + lr, p.M, d0 + lc, d_span, p.D, p.d_lo, al_l);\n"
    "            rb = sloc_ld4(X, k0 + 16u + lr, p.M, b0 + lc, p.B, p.B, 0u, al_x);\n"
    "        }\n"
    "        simdgroup_float8x8 am0, am1, bm[4];\n"
    "        simdgroup_load(am0, &smA[cur][0][sg_r * 16u], 68u, ulong2(0u), true);\n"
    "        simdgroup_load(am1, &smA[cur][0][sg_r * 16u + 8u], 68u, ulong2(0u), true);\n"
    "        for (uint j = 0u; j < 4u; j++) simdgroup_load(bm[j], &smB[cur][0][sg_c * 32u + j * 8u], 68u);\n"
    "        for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[0][j], am0, bm[j], acc[0][j]);\n"
    "        for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[1][j], am1, bm[j], acc[1][j]);\n"
    "        simdgroup_load(am0, &smA[cur][8][sg_r * 16u], 68u, ulong2(0u), true);\n"
    "        simdgroup_load(am1, &smA[cur][8][sg_r * 16u + 8u], 68u, ulong2(0u), true);\n"
    "        for (uint j = 0u; j < 4u; j++) simdgroup_load(bm[j], &smB[cur][8][sg_c * 32u + j * 8u], 68u);\n"
    "        for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[0][j], am0, bm[j], acc[0][j]);\n"
    "        for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[1][j], am1, bm[j], acc[1][j]);\n"
    "        if (k0 + 16u < p.M) {\n"
    "            cur ^= 1u;\n"
    "            *(threadgroup float4 *)(&smA[cur][lr][lc]) = ra;\n"
    "            *(threadgroup float4 *)(&smB[cur][lr][lc]) = rb;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    // Reuse smA (2*16*68 = 32*68 floats) to stage 32 rows at a time + s_inv/s_sc in smB for float4 stores!\n"
    "    threadgroup float *cblk = &smA[0][0][0];\n"
    "    threadgroup float *s_inv = &smB[0][0][0];\n"
    "    threadgroup float *s_sc = &smB[0][1][0];\n"
    "    for (uint half_r = 0u; half_r < 2u; half_r++) {\n"
    "        if ((sg_r >> 1u) == half_r) {\n"
    "            uint lr0 = (sg_r & 1u) * 16u;\n"
    "            for (uint i = 0u; i < 2u; i++)\n"
    "                for (uint j = 0u; j < 4u; j++)\n"
    "                    simdgroup_store(acc[i][j], cblk + (lr0 + i * 8u) * 68u + sg_c * 32u + j * 8u, 68u);\n"
    "        }\n"
    "        if (tid < 32u) {\n"
    "            uint ld = d0 + half_r * 32u + tid;\n"
    "            float sc = (ld < d_span) ? denom[ld] : 1.0f;\n"
    "            s_sc[tid] = sc;\n"
    "            s_inv[tid] = (sc == 0.0f) ? 0.0f : (1.0f / sc);\n"
    "            uint bad_inv = (sc != 0.0f && (fabs(sc) < 1e-18f || fabs(sc) > 1e18f)) ? 1u : 0u;\n"
    "            uint any_bad = simd_or(bad_inv);\n"
    "            if (tid == 0u) s_sc[32u] = float(any_bad);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        bool fast4 = (s_sc[32u] == 0.0f) && ((p.B & 3u) == 0u) && ((p.mask & 4u) != 0u) && (d0 + half_r * 32u + 32u <= d_span) && (b0 + 64u <= p.B);\n"
    "        if (fast4) {\n"
    "            for (uint idx = tid; idx < 32u * 16u; idx += 256u) {\n"
    "                uint rr = idx >> 4u, cc = (idx & 15u) << 2u;\n"
    "                float4 v = (*(threadgroup float4 *)(cblk + rr * 68u + cc)) * s_inv[rr];\n"
    "                if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) st_or(st, NEURO_ST_NONFIN);\n"
    "                *(device float4 *)(J + (ulong)(p.d_lo + d0 + half_r * 32u + rr) * p.B + b0 + cc) = v;\n"
    "            }\n"
    "        } else {\n"
    "            for (uint idx = tid; idx < 32u * 64u; idx += 256u) {\n"
    "                uint rr = idx >> 6u, cc = idx & 63u;\n"
    "                uint ld = d0 + half_r * 32u + rr, lb = b0 + cc;\n"
    "                if (ld < d_span && lb < p.B) {\n"
    "                    float sc = s_sc[rr];\n"
    "                    float v = (sc == 0.0f) ? 0.0f : (cblk[rr * 68u + cc] / sc);\n"
    "                    if (!isfinite(v)) st_or(st, NEURO_ST_NONFIN);\n"
    "                    J[(ulong)(p.d_lo + ld) * p.B + lb] = v;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (half_r == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 6: Whole-Brain Connectome (Kuramoto & Wilson-Cowan) ----------------\n"
    "kernel void k_val_conn(device const float *W [[buffer(0)]],\n"
    "                       device const float *s0 [[buffer(1)]],\n"
    "                       device const float *s1 [[buffer(2)]],\n"
    "                       device const float *ee [[buffer(3)]],\n"
    "                       device const float *ei [[buffer(4)]],\n"
    "                       device atomic_uint *st [[buffer(5)]],\n"
    "                       constant ConnP &p [[buffer(6)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    ulong nn = (ulong)p.N * p.N, bn = (ulong)p.B * p.N;\n"
    "    for (ulong i = gid; i < nn; i += gsz) { if (!isfinite(W[i])) st_or(st, NEURO_ST_NONFIN); }\n"
    "    bool he = (p.model == 1u) && ((p.mask & 1u) != 0u);\n"
    "    bool hi = (p.model == 1u) && ((p.mask & 2u) != 0u);\n"
    "    for (ulong i = gid; i < bn; i += gsz) {\n"
    "        if (!isfinite(s0[i]) || !isfinite(s1[i])) st_or(st, NEURO_ST_NONFIN);\n"
    "        if (he && !isfinite(ee[i])) st_or(st, NEURO_ST_NONFIN);\n"
    "        if (hi && !isfinite(ei[i])) st_or(st, NEURO_ST_NONFIN);\n"
    "    }\n"
    "}\n"
    "kernel void k_conn_trans_w(device const float *W [[buffer(0)]],\n"
    "                           device float *WT [[buffer(1)]],\n"
    "                           device atomic_uint *st [[buffer(2)]],\n"
    "                           constant uint &N [[buffer(3)]],\n"
    "                           uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    if (gid.x < N && gid.y < N) WT[(ulong)gid.x * N + gid.y] = W[(ulong)gid.y * N + gid.x];\n"
    "}\n"
    "// 4 realizations in float4 registers per TG for Kuramoto (N <= 256).\n"
    "kernel void k_conn_kura_tg4(device const float *WT [[buffer(0)]],\n"
    "                            device const float *s0_in [[buffer(1)]],\n"
    "                            device const float *s1_in [[buffer(2)]],\n"
    "                            device float *s0_out [[buffer(3)]],\n"
    "                            device float *ord_out [[buffer(4)]],\n"
    "                            device float *traj_out [[buffer(5)]],\n"
    "                            device atomic_uint *st [[buffer(6)]],\n"
    "                            constant ConnP &p [[buffer(7)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint tgsz [[threads_per_threadgroup]],\n"
    "                            uint s_id [[thread_index_in_simdgroup]],\n"
    "                            uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint b0 = p.b_lo + tgid * 4u;\n"
    "    if (b0 >= p.b_hi) return;\n"
    "    uint cnt = min(4u, p.b_hi - b0);\n"
    "    uint N = p.N, T = p.T;\n"
    "    bool live = (tid < N);\n"
    "    float4 th = float4(0.0f), om = float4(0.0f);\n"
    "    if (live) {\n"
    "        for (uint k = 0u; k < cnt; k++) {\n"
    "            th[k] = s0_in[(ulong)(b0 + k) * N + tid];\n"
    "            om[k] = s1_in[(ulong)(b0 + k) * N + tid];\n"
    "        }\n"
    "    }\n"
    "    threadgroup float4 s_c0[256], s_s0[256], s_c1[256], s_s1[256];\n"
    "    threadgroup float4 r_c[8], r_s[8];\n"
    "    float kn = p.coupling_k / float(N);\n"
    "    float dt = p.dt, hh = 0.5f * dt, h6 = dt / 6.0f;\n"
    "    uint nsg = (tgsz + 31u) >> 5u;\n"
    "    device const float *wcol = WT + (live ? tid : 0u);\n"
    "    bool htr = (p.mask & 8u) != 0u;\n"
    "    for (uint step = 0u; step < T; step++) {\n"
    "        float4 ca, sa;\n"
    "        // Stage 1 -> buf 0\n"
    "        sa = sincos(th, ca);\n"
    "        if (live) { s_c0[tid] = ca; s_s0[tid] = sa; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float4 ws = float4(0.0f), wc = float4(0.0f);\n"
    "        if (live) {\n"
    "            uint j = 0u;\n"
    "            for (; j + 4u <= N; j += 4u) {\n"
    "                float4 w0 = float4(wcol[(j + 0u) * N]), w1 = float4(wcol[(j + 1u) * N]);\n"
    "                float4 w2 = float4(wcol[(j + 2u) * N]), w3 = float4(wcol[(j + 3u) * N]);\n"
    "                ws = fma(w0, s_s0[j+0u], fma(w1, s_s0[j+1u], fma(w2, s_s0[j+2u], fma(w3, s_s0[j+3u], ws))));\n"
    "                wc = fma(w0, s_c0[j+0u], fma(w1, s_c0[j+1u], fma(w2, s_c0[j+2u], fma(w3, s_c0[j+3u], wc))));\n"
    "            }\n"
    "            for (; j < N; j++) { float4 w = float4(wcol[j * N]); ws = fma(w, s_s0[j], ws); wc = fma(w, s_c0[j], wc); }\n"
    "        }\n"
    "        float4 k1 = fma(float4(kn), fma(ca, ws, -sa * wc), om);\n"
    "        float4 td = fma(float4(hh), k1, th);\n"
    "        // Stage 2 -> buf 1\n"
    "        sa = sincos(td, ca);\n"
    "        if (live) { s_c1[tid] = ca; s_s1[tid] = sa; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ws = float4(0.0f); wc = float4(0.0f);\n"
    "        if (live) {\n"
    "            uint j = 0u;\n"
    "            for (; j + 4u <= N; j += 4u) {\n"
    "                float4 w0 = float4(wcol[(j + 0u) * N]), w1 = float4(wcol[(j + 1u) * N]);\n"
    "                float4 w2 = float4(wcol[(j + 2u) * N]), w3 = float4(wcol[(j + 3u) * N]);\n"
    "                ws = fma(w0, s_s1[j+0u], fma(w1, s_s1[j+1u], fma(w2, s_s1[j+2u], fma(w3, s_s1[j+3u], ws))));\n"
    "                wc = fma(w0, s_c1[j+0u], fma(w1, s_c1[j+1u], fma(w2, s_c1[j+2u], fma(w3, s_c1[j+3u], wc))));\n"
    "            }\n"
    "            for (; j < N; j++) { float4 w = float4(wcol[j * N]); ws = fma(w, s_s1[j], ws); wc = fma(w, s_c1[j], wc); }\n"
    "        }\n"
    "        float4 k2 = fma(float4(kn), fma(ca, ws, -sa * wc), om);\n"
    "        td = fma(float4(hh), k2, th);\n"
    "        // Stage 3 -> buf 0\n"
    "        sa = sincos(td, ca);\n"
    "        if (live) { s_c0[tid] = ca; s_s0[tid] = sa; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ws = float4(0.0f); wc = float4(0.0f);\n"
    "        if (live) {\n"
    "            uint j = 0u;\n"
    "            for (; j + 4u <= N; j += 4u) {\n"
    "                float4 w0 = float4(wcol[(j + 0u) * N]), w1 = float4(wcol[(j + 1u) * N]);\n"
    "                float4 w2 = float4(wcol[(j + 2u) * N]), w3 = float4(wcol[(j + 3u) * N]);\n"
    "                ws = fma(w0, s_s0[j+0u], fma(w1, s_s0[j+1u], fma(w2, s_s0[j+2u], fma(w3, s_s0[j+3u], ws))));\n"
    "                wc = fma(w0, s_c0[j+0u], fma(w1, s_c0[j+1u], fma(w2, s_c0[j+2u], fma(w3, s_c0[j+3u], wc))));\n"
    "            }\n"
    "            for (; j < N; j++) { float4 w = float4(wcol[j * N]); ws = fma(w, s_s0[j], ws); wc = fma(w, s_c0[j], wc); }\n"
    "        }\n"
    "        float4 k3 = fma(float4(kn), fma(ca, ws, -sa * wc), om);\n"
    "        td = fma(float4(dt), k3, th);\n"
    "        // Stage 4 -> buf 1\n"
    "        sa = sincos(td, ca);\n"
    "        if (live) { s_c1[tid] = ca; s_s1[tid] = sa; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ws = float4(0.0f); wc = float4(0.0f);\n"
    "        if (live) {\n"
    "            uint j = 0u;\n"
    "            for (; j + 4u <= N; j += 4u) {\n"
    "                float4 w0 = float4(wcol[(j + 0u) * N]), w1 = float4(wcol[(j + 1u) * N]);\n"
    "                float4 w2 = float4(wcol[(j + 2u) * N]), w3 = float4(wcol[(j + 3u) * N]);\n"
    "                ws = fma(w0, s_s1[j+0u], fma(w1, s_s1[j+1u], fma(w2, s_s1[j+2u], fma(w3, s_s1[j+3u], ws))));\n"
    "                wc = fma(w0, s_c1[j+0u], fma(w1, s_c1[j+1u], fma(w2, s_c1[j+2u], fma(w3, s_c1[j+3u], wc))));\n"
    "            }\n"
    "            for (; j < N; j++) { float4 w = float4(wcol[j * N]); ws = fma(w, s_s1[j], ws); wc = fma(w, s_c1[j], wc); }\n"
    "        }\n"
    "        float4 k4 = fma(float4(kn), fma(ca, ws, -sa * wc), om);\n"
    "        th = fma(float4(h6), k1 + 2.0f * k2 + 2.0f * k3 + k4, th);\n"
    "        float4 nca = float4(0.0f), nsa = float4(0.0f);\n"
    "        if (live) {\n"
    "            nsa = sincos(th, nca);\n"
    "            for (uint k = 0u; k < cnt; k++) {\n"
    "                if (!isfinite(th[k])) st_or(st, NEURO_ST_NONFIN);\n"
    "                if (htr) traj_out[((ulong)(b0 + k) * T + step) * N + tid] = th[k];\n"
    "            }\n"
    "        }\n"
    "        float4 sc_sg = float4(simd_sum(nca.x), simd_sum(nca.y), simd_sum(nca.z), simd_sum(nca.w));\n"
    "        float4 ss_sg = float4(simd_sum(nsa.x), simd_sum(nsa.y), simd_sum(nsa.z), simd_sum(nsa.w));\n"
    "        if (s_id == 0u) { r_c[sg] = sc_sg; r_s[sg] = ss_sg; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float4 tc = float4(0.0f), ts = float4(0.0f);\n"
    "            for (uint m = 0u; m < nsg; m++) { tc += r_c[m]; ts += r_s[m]; }\n"
    "            for (uint k = 0u; k < cnt; k++) {\n"
    "                float r = length(float2(tc[k], ts[k])) / float(N);\n"
    "                if (!isfinite(r)) { st_or(st, NEURO_ST_NONFIN); ord_out[(ulong)(b0 + k) * T + step] = NAN; }\n"
    "                else { ord_out[(ulong)(b0 + k) * T + step] = clamp(r, 0.0f, 1.0f); }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (live) {\n"
    "        for (uint k = 0u; k < cnt; k++) s0_out[(ulong)(b0 + k) * N + tid] = th[k];\n"
    "    }\n"
    "}\n"
    "// General Kuramoto fallback for N > 256 (up to 2048).\n"
    "kernel void k_conn_kura_large(device const float *W [[buffer(0)]],\n"
    "                              device const float *s0_in [[buffer(1)]],\n"
    "                              device const float *s1_in [[buffer(2)]],\n"
    "                              device float *s0_out [[buffer(3)]],\n"
    "                              device float *ord_out [[buffer(4)]],\n"
    "                              device float *traj_out [[buffer(5)]],\n"
    "                              device float *work [[buffer(6)]],\n"
    "                              device atomic_uint *st [[buffer(7)]],\n"
    "                              constant ConnP &p [[buffer(8)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_position_in_threadgroup]],\n"
    "                              uint s_id [[thread_index_in_simdgroup]],\n"
    "                              uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint b = p.b_lo + tgid;\n"
    "    if (b >= p.b_hi) return;\n"
    "    uint N = p.N, T = p.T;\n"
    "    ulong base = (ulong)b * N;\n"
    "    device float *wb = work + (ulong)tgid * N * 7ull;\n"
    "    device float *cs = wb, *sn = wb + N, *k1 = wb + 2u * N, *k2 = wb + 3u * N;\n"
    "    device float *k3 = wb + 4u * N, *td = wb + 5u * N, *th = wb + 6u * N;\n"
    "    for (uint i = tid; i < N; i += NEURO_TG) th[i] = s0_in[base + i];\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    float kn = p.coupling_k / float(N), dt = p.dt, hh = 0.5f * dt, h6 = dt / 6.0f;\n"
    "    bool htr = (p.mask & 8u) != 0u;\n"
    "    threadgroup float rc[8], rs[8];\n"
    "    for (uint step = 0u; step < T; step++) {\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) { float c; sn[i] = sincos(th[i], c); cs[i] = c; }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "            float ws = 0.0f, wc = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) { float w = W[(ulong)i * N + j]; ws = fma(w, sn[j], ws); wc = fma(w, cs[j], wc); }\n"
    "            k1[i] = fma(kn, fma(cs[i], ws, -sn[i] * wc), s1_in[base + i]);\n"
    "            td[i] = fma(hh, k1[i], th[i]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) { float c; sn[i] = sincos(td[i], c); cs[i] = c; }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "            float ws = 0.0f, wc = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) { float w = W[(ulong)i * N + j]; ws = fma(w, sn[j], ws); wc = fma(w, cs[j], wc); }\n"
    "            k2[i] = fma(kn, fma(cs[i], ws, -sn[i] * wc), s1_in[base + i]);\n"
    "            td[i] = fma(hh, k2[i], th[i]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) { float c; sn[i] = sincos(td[i], c); cs[i] = c; }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "            float ws = 0.0f, wc = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) { float w = W[(ulong)i * N + j]; ws = fma(w, sn[j], ws); wc = fma(w, cs[j], wc); }\n"
    "            k3[i] = fma(kn, fma(cs[i], ws, -sn[i] * wc), s1_in[base + i]);\n"
    "            td[i] = fma(dt, k3[i], th[i]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) { float c; sn[i] = sincos(td[i], c); cs[i] = c; }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        float lc = 0.0f, ls = 0.0f;\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "            float ws = 0.0f, wc = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) { float w = W[(ulong)i * N + j]; ws = fma(w, sn[j], ws); wc = fma(w, cs[j], wc); }\n"
    "            float k4 = fma(kn, fma(cs[i], ws, -sn[i] * wc), s1_in[base + i]);\n"
    "            float tv = fma(h6, k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4, th[i]);\n"
    "            if (!isfinite(tv)) st_or(st, NEURO_ST_NONFIN);\n"
    "            th[i] = tv;\n"
    "            if (htr) traj_out[((ulong)b * T + step) * N + i] = tv;\n"
    "            float c; ls += sincos(tv, c); lc += c;\n"
    "        }\n"
    "        lc = simd_sum(lc); ls = simd_sum(ls);\n"
    "        if (s_id == 0u) { rc[sg] = lc; rs[sg] = ls; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float tc = 0.0f, ts = 0.0f;\n"
    "            for (uint m = 0u; m < 8u; m++) { tc += rc[m]; ts += rs[m]; }\n"
    "            float r = length(float2(tc, ts)) / float(N);\n"
    "            if (!isfinite(r)) { st_or(st, NEURO_ST_NONFIN); ord_out[(ulong)b * T + step] = NAN; }\n"
    "            else ord_out[(ulong)b * T + step] = clamp(r, 0.0f, 1.0f);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    for (uint i = tid; i < N; i += NEURO_TG) s0_out[base + i] = th[i];\n"
    "}\n"
    "// Wilson-Cowan neural-mass + Balloon-Windkessel BOLD RK4 (1 TG per realization).\n"
    "static inline void bw_deriv(float e_d, float s, float f, float v, float q,\n"
    "                            thread float &ds, thread float &df, thread float &dv, thread float &dq) {\n"
    "    float fs = (isfinite(f) && f > 1e-4f) ? f : 1e-4f;\n"
    "    float vs = (isfinite(v) && v > 1e-4f) ? v : 1e-4f;\n"
    "    float via = pow(vs, BW_INV_ALPHA);\n"
    "    float ef = 1.0f - pow(1.0f - BW_E0, 1.0f / fs);\n"
    "    ds = e_d - BW_KAPPA * s - BW_GAMMA * (f - 1.0f);\n"
    "    df = s;\n"
    "    dv = (f - via) / BW_TAU0;\n"
    "    dq = (f * (ef / BW_E0) - (via / vs) * q) / BW_TAU0;\n"
    "}\n"
    "kernel void k_conn_wc(device const float *W [[buffer(0)]],\n"
    "                      device const float *e0_in [[buffer(1)]],\n"
    "                      device const float *i0_in [[buffer(2)]],\n"
    "                      device const float *ext_e [[buffer(3)]],\n"
    "                      device const float *ext_i [[buffer(4)]],\n"
    "                      device float *e_out [[buffer(5)]],\n"
    "                      device float *i_out [[buffer(6)]],\n"
    "                      device float *ord_out [[buffer(7)]],\n"
    "                      device float *bold_out [[buffer(8)]],\n"
    "                      device float *traj_out [[buffer(9)]],\n"
    "                      device float *work [[buffer(10)]],\n"
    "                      device atomic_uint *st [[buffer(11)]],\n"
    "                      constant ConnP &p [[buffer(12)]],\n"
    "                      uint tgid [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint s_id [[thread_index_in_simdgroup]],\n"
    "                      uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint b = p.b_lo + tgid;\n"
    "    if (b >= p.b_hi) return;\n"
    "    uint N = p.N, T = p.T;\n"
    "    ulong base = (ulong)b * N;\n"
    "    device float *wb = work + (ulong)tgid * N * 14ull;\n"
    "    device float *E = wb, *I = wb + N, *k1e = wb + 2u * N, *k1i = wb + 3u * N;\n"
    "    device float *k2e = wb + 4u * N, *k2i = wb + 5u * N, *k3e = wb + 6u * N;\n"
    "    device float *k3i = wb + 7u * N, *te = wb + 8u * N, *ti = wb + 9u * N;\n"
    "    device float *bs = wb + 10u * N, *bf = wb + 11u * N, *bv = wb + 12u * N, *bq = wb + 13u * N;\n"
    "    bool he = (p.mask & 1u) != 0u, hi = (p.mask & 2u) != 0u;\n"
    "    bool do_bold = (p.mask & 4u) != 0u, htr = (p.mask & 8u) != 0u;\n"
    "    for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "        E[i] = e0_in[base + i]; I[i] = i0_in[base + i];\n"
    "        if (do_bold) { bs[i] = 0.0f; bf[i] = 1.0f; bv[i] = 1.0f; bq[i] = 1.0f; }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    float gn = p.coupling_k / float(N), dt = p.dt, hh = 0.5f * dt, h6 = dt / 6.0f;\n"
    "    float inv_te = 1.0f / p.tau_e, inv_ti = 1.0f / p.tau_i;\n"
    "    threadgroup float red[8];\n"
    "    for (uint step = 0u; step < T; step++) {\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "            float we = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) we = fma(W[(ulong)i * N + j], E[j], we);\n"
    "            float pe = he ? ext_e[base + i] : 0.0f, qi = hi ? ext_i[base + i] : 0.0f;\n"
    "            k1e[i] = (-E[i] + wc_sig(p.c_ee * E[i] - p.c_ei * I[i] + gn * we + pe, p.sig_a, p.sig_theta)) * inv_te;\n"
    "            k1i[i] = (-I[i] + wc_sig(p.c_ie * E[i] - p.c_ii * I[i] + qi, p.sig_a, p.sig_theta)) * inv_ti;\n"
    "            te[i] = E[i] + hh * k1e[i]; ti[i] = I[i] + hh * k1i[i];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "            float we = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) we = fma(W[(ulong)i * N + j], te[j], we);\n"
    "            float pe = he ? ext_e[base + i] : 0.0f, qi = hi ? ext_i[base + i] : 0.0f;\n"
    "            k2e[i] = (-te[i] + wc_sig(p.c_ee * te[i] - p.c_ei * ti[i] + gn * we + pe, p.sig_a, p.sig_theta)) * inv_te;\n"
    "            k2i[i] = (-ti[i] + wc_sig(p.c_ie * te[i] - p.c_ii * ti[i] + qi, p.sig_a, p.sig_theta)) * inv_ti;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) { te[i] = E[i] + hh * k2e[i]; ti[i] = I[i] + hh * k2i[i]; }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "            float we = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) we = fma(W[(ulong)i * N + j], te[j], we);\n"
    "            float pe = he ? ext_e[base + i] : 0.0f, qi = hi ? ext_i[base + i] : 0.0f;\n"
    "            k3e[i] = (-te[i] + wc_sig(p.c_ee * te[i] - p.c_ei * ti[i] + gn * we + pe, p.sig_a, p.sig_theta)) * inv_te;\n"
    "            k3i[i] = (-ti[i] + wc_sig(p.c_ie * te[i] - p.c_ii * ti[i] + qi, p.sig_a, p.sig_theta)) * inv_ti;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) { te[i] = E[i] + dt * k3e[i]; ti[i] = I[i] + dt * k3i[i]; }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        float me = 0.0f;\n"
    "        for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "            float we = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) we = fma(W[(ulong)i * N + j], te[j], we);\n"
    "            float pe = he ? ext_e[base + i] : 0.0f, qi = hi ? ext_i[base + i] : 0.0f;\n"
    "            float k4e = (-te[i] + wc_sig(p.c_ee * te[i] - p.c_ei * ti[i] + gn * we + pe, p.sig_a, p.sig_theta)) * inv_te;\n"
    "            float k4i = (-ti[i] + wc_sig(p.c_ie * te[i] - p.c_ii * ti[i] + qi, p.sig_a, p.sig_theta)) * inv_ti;\n"
    "            float ev0 = E[i], emid = ev0 + hh * k2e[i];\n"
    "            float en = ev0 + h6 * (k1e[i] + 2.0f * k2e[i] + 2.0f * k3e[i] + k4e);\n"
    "            float in_v = I[i] + h6 * (k1i[i] + 2.0f * k2i[i] + 2.0f * k3i[i] + k4i);\n"
    "            if (!isfinite(en) || !isfinite(in_v)) st_or(st, NEURO_ST_NONFIN);\n"
    "            E[i] = en; I[i] = in_v;\n"
    "            me += en;\n"
    "            if (htr) traj_out[((ulong)b * T + step) * N + i] = en;\n"
    "            if (do_bold) {\n"
    "                float ds1, df1, dv1, dq1, ds2, df2, dv2, dq2, ds3, df3, dv3, dq3, ds4, df4, dv4, dq4;\n"
    "                float s0 = bs[i], f0 = bf[i], v0 = bv[i], q0 = bq[i];\n"
    "                bw_deriv(ev0, s0, f0, v0, q0, ds1, df1, dv1, dq1);\n"
    "                bw_deriv(emid, s0 + hh * ds1, f0 + hh * df1, v0 + hh * dv1, q0 + hh * dq1, ds2, df2, dv2, dq2);\n"
    "                bw_deriv(emid, s0 + hh * ds2, f0 + hh * df2, v0 + hh * dv2, q0 + hh * dq2, ds3, df3, dv3, dq3);\n"
    "                bw_deriv(en, s0 + dt * ds3, f0 + dt * df3, v0 + dt * dv3, q0 + dt * dq3, ds4, df4, dv4, dq4);\n"
    "                bs[i] = s0 + h6 * (ds1 + 2.0f * ds2 + 2.0f * ds3 + ds4);\n"
    "                bf[i] = f0 + h6 * (df1 + 2.0f * df2 + 2.0f * df3 + df4);\n"
    "                bv[i] = v0 + h6 * (dv1 + 2.0f * dv2 + 2.0f * dv3 + dv4);\n"
    "                bq[i] = q0 + h6 * (dq1 + 2.0f * dq2 + 2.0f * dq3 + dq4);\n"
    "                if (!isfinite(bs[i]) || !isfinite(bf[i]) || !isfinite(bv[i]) || !isfinite(bq[i])) st_or(st, NEURO_ST_NONFIN);\n"
    "            }\n"
    "        }\n"
    "        me = simd_sum(me);\n"
    "        if (s_id == 0u) red[sg] = me;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float s = 0.0f;\n"
    "            for (uint m = 0u; m < 8u; m++) s += red[m];\n"
    "            ord_out[(ulong)b * T + step] = s / float(N);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    for (uint i = tid; i < N; i += NEURO_TG) {\n"
    "        e_out[base + i] = E[i]; i_out[base + i] = I[i];\n"
    "        if (do_bold) {\n"
    "            float vs = (isfinite(bv[i]) && bv[i] > 1e-4f) ? bv[i] : 1e-4f;\n"
    "            float bv_val = BW_V0 * (BW_K1 * (1.0f - bq[i]) + BW_K2 * (1.0f - bq[i] / vs) + BW_K3 * (1.0f - bv[i]));\n"
    "            if (!isfinite(bv_val)) st_or(st, NEURO_ST_NONFIN);\n"
    "            bold_out[base + i] = bv_val;\n"
    "        }\n"
    "    }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Pipeline Cache (MTLMathModeSafe, threadExecutionWidth == 32u guards)
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY,
    K_VAL_SNN,
    K_SNN_INIT,
    K_SNN_HH_STEP,
    K_SNN_ADEX_STEP,
    K_SNN_PREP_IND,
    K_SNN_SCATTER_SG,
    K_VAL_HINES,
    K_HINES_SG32,
    K_VAL_STDP,
    K_STDP_TRACES,
    K_STDP_EDGES,
    K_VAL_SM,
    K_SM_NORMS,
    K_SM_TRANS_X,
    K_SM_PACK_TPL,
    K_SM_MMA,
    K_SM_ARGMAX,
    K_SM_NMS_MARK,
    K_SM_NMS_PREFIX,
    K_SM_NMS_COMPACT,
    K_VAL_SLOC,
    K_SLOC_GRAM_PART,
    K_SLOC_GRAM_REDUCE,
    K_SLOC_CHOL,
    K_SLOC_TRSM,
    K_SLOC_VNORM_MMA,
    K_SLOC_GEMM_J,
    K_VAL_CONN,
    K_CONN_TRANS_W,
    K_CONN_KURA_TG4,
    K_CONN_KURA_LARGE,
    K_CONN_WC,
    K_NEURO_COUNT
};

static const char *const k_neuro_names[K_NEURO_COUNT] = {
    "k_zero_u32",       "k_summary",        "k_val_snn",
    "k_snn_init",       "k_snn_hh_step",    "k_snn_adex_step",
    "k_snn_prep_ind",   "k_snn_scatter_sg", "k_val_hines",
    "k_hines_sg32",     "k_val_stdp",       "k_stdp_traces",
    "k_stdp_edges",     "k_val_sm",         "k_sm_norms",
    "k_sm_trans_x",     "k_sm_pack_tpl",    "k_sm_mma",         "k_sm_argmax",
    "k_sm_nms_mark",    "k_sm_nms_prefix",  "k_sm_nms_compact",
    "k_val_sloc",       "k_sloc_gram_part", "k_sloc_gram_reduce",
    "k_sloc_chol",      "k_sloc_trsm",      "k_sloc_vnorm_mma",
    "k_sloc_gemm_j",    "k_val_conn",       "k_conn_trans_w",
    "k_conn_kura_tg4",  "k_conn_kura_large","k_conn_wc",
};

static const uint8_t k_neuro_need_simd32[K_NEURO_COUNT] = {
    0, 1, 0,
    0, 1, 1,
    0, 1, 0,
    1, 0, 0,
    0, 0, 1,
    0, 0, 1, 0,
    1, 0, 1,
    0, 1, 0,
    0, 0, 1,
    1, 0, 0,
    1, 1, 1,
};

typedef struct neuro_gpu_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_NEURO_COUNT];
} neuro_gpu_cache;

static pthread_mutex_t g_neuro_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static neuro_gpu_cache *g_neuro_caches[8];
static size_t g_neuro_cache_count = 0u;

static void free_neuro_cache(neuro_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_NEURO_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    free(c);
}

static neuro_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                           size_t msz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_neuro_cache_lock);
    for (size_t i = 0u; i < g_neuro_cache_count; i++) {
        if (g_neuro_caches[i]->registry_id == rid) {
            neuro_gpu_cache *c = g_neuro_caches[i];
            pthread_mutex_unlock(&g_neuro_cache_lock);
            return c;
        }
    }
    if (g_neuro_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices in neuro pipeline cache");
        pthread_mutex_unlock(&g_neuro_cache_lock);
        return NULL;
    }

    NSString *src = [NSString
        stringWithFormat:@"%@\n%@\n%@", neuro_msl_part1(), neuro_msl_part2(),
                         neuro_msl_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "neuro Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_neuro_cache_lock);
        return NULL;
    }

    neuro_gpu_cache *c = (neuro_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory");
        pthread_mutex_unlock(&g_neuro_cache_lock);
        return NULL;
    }
    c->registry_id = rid;
    c->lib = lib;

    for (int i = 0; i < K_NEURO_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_neuro_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        id<MTLComputePipelineState> pso = nil;
        if (fn != nil) {
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        }
        if (pso == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s unavailable: %s",
                         k_neuro_names[i],
                         err ? err.localizedDescription.UTF8String : "none");
            }
            free_neuro_cache(c);
            pthread_mutex_unlock(&g_neuro_cache_lock);
            return NULL;
        }
        if (k_neuro_need_simd32[i] && pso.threadExecutionWidth != 32u) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s requires 32-wide simdgroups",
                         k_neuro_names[i]);
            }
            free_neuro_cache(c);
            pthread_mutex_unlock(&g_neuro_cache_lock);
            return NULL;
        }
        const NSUInteger req_tg = (i == K_HINES_SG32) ? 32u : NEURO_TG;
        if (pso.maxTotalThreadsPerThreadgroup < req_tg) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s max TG too small",
                         k_neuro_names[i]);
            }
            free_neuro_cache(c);
            pthread_mutex_unlock(&g_neuro_cache_lock);
            return NULL;
        }
        c->pso[i] = pso;
    }
    g_neuro_caches[g_neuro_cache_count++] = c;
    pthread_mutex_unlock(&g_neuro_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    NSC_P_0 = 0,
    NSC_P_1,
    NSC_P_2,
    NSC_P_3,
    NSC_P_4,
    NSC_P_5,
    NSC_P_6,
    NSC_P_7,
    NSC_P_CNT
};

enum {
    NSC_S_STATUS = 0,
    NSC_S_DUMMY,
    NSC_S_0,
    NSC_S_1,
    NSC_S_2,
    NSC_S_3,
    NSC_S_CNT
};

@interface BmNeuroScratch : NSObject {
@public
    id<MTLBuffer> _priv[NSC_P_CNT];
    id<MTLBuffer> _sh[NSC_S_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmNeuroScratch
@end

static inline int scratch_add(uint64_t *tot, uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX || *tot > NEURO_MAX_SCRATCH_TOTAL - bytes) {
        return 0;
    }
    *tot += bytes;
    return 1;
}

static id<MTLBuffer> ensure_priv(BmNeuroScratch *sc, id<MTLDevice> dev, int idx,
                                 uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX) return nil;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) {
        return sc->_priv[idx];
    }
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:(NSUInteger)bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx];
}

static id<MTLBuffer> ensure_sh(BmNeuroScratch *sc, id<MTLDevice> dev, int idx,
                               uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX) return nil;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) {
        return sc->_sh[idx];
    }
    sc->_sh[idx] = nil;
    sc->_sh[idx] = [dev newBufferWithLength:(NSUInteger)bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx];
}

@interface BmNeuroScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmNeuroScratch *> *_slots;
}
- (BmNeuroScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmNeuroScratch *)sc;
@end

@implementation BmNeuroScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:16u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmNeuroScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmNeuroScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmNeuroScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmNeuroScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmNeuroScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 16u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle & Adaptive Warm-Clock EMA HETERO Tracker
// ---------------------------------------------------------------------------

typedef struct neuro_hetero_tr {
    uint64_t key;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_oh_ns;
    double cpu_alone_ns;
    double gpu_alone_ns;
    double split_wall_ns;
    uint32_t calls;
    uint32_t probe_shift;
    uint32_t next_probe_call;
    int cpu_only;
    int gpu_only;
} neuro_hetero_tr;

struct bm_gpu_neuro {
    bm_neuro_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    neuro_gpu_cache *cache;
    BmNeuroScratch *sync_sc;
    BmNeuroScratchPool *enc_pool;
    float user_split_frac;
    neuro_hetero_tr hetero[NEURO_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_neuro_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static neuro_gpu_cache *lazy_cache_build(bm_gpu_neuro *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    neuro_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_neuro_build_lock);
    if (c->cache == NULL) {
        neuro_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    neuro_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_neuro_build_lock);
    return out;
}

static neuro_gpu_cache *lazy_cache_get(const bm_gpu_neuro *ctx_in)
{
    return lazy_cache_build((bm_gpu_neuro *)ctx_in, NULL, 0u);
}

static uint64_t choose_gpu_items(uint64_t items, double frac, uint64_t step)
{
    if (step == 0ull || items <= step || frac <= 0.0) return 0ull;
    const uint64_t max_g = ((items - 1ull) / step) * step;
    if (max_g < step) return 0ull;
    uint64_t g =
        (uint64_t)floor(frac * (double)items / (double)step + 0.5) * step;
    if (g < step) g = step;
    if (g > max_g) g = max_g;
    return g;
}

static const double k_neuro_init_frac[NEURO_OP_COUNT] = {
    0.85, // NEURO_OP_SNN
    0.25, // NEURO_OP_HINES
    0.62, // NEURO_OP_STDP
    0.76, // NEURO_OP_SMATCH
    0.78, // NEURO_OP_SLOC
    0.95, // NEURO_OP_CONN
};

static inline double hetero_init_frac(uint32_t op)
{
    return op < NEURO_OP_COUNT ? k_neuro_init_frac[op] : NEURO_HETERO_INIT_FRAC;
}

static void hetero_reset_if_key(neuro_hetero_tr *tr, uint32_t op, uint64_t key)
{
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = hetero_init_frac(op);
    }
}

static int hetero_want_cal_wait(bm_gpu_neuro *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    neuro_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls >= 1u && tr->calls <= 5u) return 1;
    if ((tr->cpu_only || tr->gpu_only) && tr->calls >= tr->next_probe_call) {
        return 1;
    }
    if (tr->calls >= NEURO_HETERO_RECAL_CALLS &&
        (tr->calls & (NEURO_HETERO_RECAL_CALLS - 1u)) == 0u) {
        return 1;
    }
    return 0;
}

// Returns: 0 = run split, 1 = run CPU-alone, 2 = run GPU-alone
static int hetero_select_path(bm_gpu_neuro *ctx, uint32_t op, uint64_t key,
                              double *frac_out)
{
    if (ctx->user_split_frac > 0.0f) {
        *frac_out = (double)ctx->user_split_frac;
        return 0;
    }
    neuro_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls <= 5u) {
        *frac_out = tr->gpu_frac;
        return 0;
    }
    if (tr->cpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > NEURO_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : hetero_init_frac(op);
            return 0;
        }
        *frac_out = 0.0;
        return 1;
    }
    if (tr->gpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > NEURO_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : hetero_init_frac(op);
            return 0;
        }
        *frac_out = 1.0;
        return 2;
    }
    if (tr->calls >= NEURO_HETERO_RECAL_CALLS / 2u) {
        const uint32_t rem = tr->calls & (NEURO_HETERO_RECAL_CALLS - 1u);
        if (rem == 32u) {
            const int want_gpu_probe =
                (((tr->calls / NEURO_HETERO_RECAL_CALLS) & 1u) == 0u);
            if (want_gpu_probe && tr->gpu_frac > 0.30) {
                *frac_out = 1.0;
                return 2;
            }
            if (!want_gpu_probe && tr->gpu_frac < 0.70) {
                *frac_out = 0.0;
                return 1;
            }
        }
    }
    *frac_out = tr->gpu_frac;
    return 0;
}

static void hetero_record_cpu_only(bm_gpu_neuro *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t cpu_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    neuro_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) {
        tr->calls++;
        return;
    }
    const double t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    tr->cpu_alone_ns =
        tr->cpu_alone_ns <= 0.0 ? t : (0.5 * tr->cpu_alone_ns + 0.5 * t);
    tr->cpu_rate = work / tr->cpu_alone_ns;
    tr->calls++;
}

static void hetero_record_gpu_only(bm_gpu_neuro *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t wall_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    neuro_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) {
        tr->calls++;
        return;
    }
    const double t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    tr->gpu_alone_ns =
        tr->gpu_alone_ns <= 0.0 ? t : (0.5 * tr->gpu_alone_ns + 0.5 * t);
    tr->gpu_rate = work / tr->gpu_alone_ns;
    tr->calls++;
}

static void hetero_record_split(bm_gpu_neuro *ctx, uint32_t op, uint64_t key,
                                double work, uint64_t split, uint64_t items,
                                uint64_t gpu_ns, uint64_t cpu_ns,
                                uint64_t wall_ns, int has_gpu_ts)
{
    if (ctx->user_split_frac > 0.0f) return;
    neuro_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) {
        tr->calls++;
        return;
    }
    const double f_used = (double)split / (double)items;
    const double w_g = work * f_used;
    const double w_c = work * (1.0 - f_used);
    const double c_t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    const double w_t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    tr->split_wall_ns =
        tr->split_wall_ns <= 0.0 ? w_t : (0.5 * tr->split_wall_ns + 0.5 * w_t);

    // Only update split rates & gpu_frac when BOTH gpu_ns and cpu_ns are freshly measured
    // on the same call (prevents one-sided cpu_rate drift while gpu_rate is frozen).
    if (has_gpu_ts && gpu_ns > 0ull) {
        const double cr_new = w_c / c_t;
        tr->cpu_rate =
            tr->cpu_rate <= 0.0
                ? cr_new
                : ((cr_new > tr->cpu_rate * NEURO_HETERO_SNAP_RATIO ||
                    tr->cpu_rate > cr_new * NEURO_HETERO_SNAP_RATIO)
                       ? cr_new
                       : (1.0 - NEURO_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                             NEURO_HETERO_RATE_WEIGHT * cr_new);
        const double gr_new = w_g / (double)gpu_ns;
        tr->gpu_rate =
            tr->gpu_rate <= 0.0
                ? gr_new
                : ((gr_new > tr->gpu_rate * NEURO_HETERO_SNAP_RATIO ||
                    tr->gpu_rate > gr_new * NEURO_HETERO_SNAP_RATIO)
                       ? gr_new
                       : (1.0 - NEURO_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                             NEURO_HETERO_RATE_WEIGHT * gr_new);
        if (w_t > c_t + 5e4 && w_t > (double)gpu_ns) {
            double oh = w_t - (double)gpu_ns;
            if (oh > (double)NEURO_HETERO_OH_CAP_NS) {
                oh = (double)NEURO_HETERO_OH_CAP_NS;
            }
            tr->gpu_oh_ns =
                tr->gpu_oh_ns <= 0.0 ? oh : (0.5 * tr->gpu_oh_ns + 0.5 * oh);
        }
        if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
            const double num = work / tr->cpu_rate - tr->gpu_oh_ns;
            const double den = work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
            double nf = den > 0.0 ? num / den : hetero_init_frac(op);
            if (nf > NEURO_HETERO_MAX_FRAC) nf = NEURO_HETERO_MAX_FRAC;
            if (nf >= NEURO_HETERO_MIN_FRAC &&
                (tr->calls <= 5u || fabs(nf - tr->gpu_frac) > NEURO_HETERO_HYSTERESIS)) {
                tr->gpu_frac = nf;
            }
            if (tr->calls >= 5u) {
                const int want_cpu =
                    (nf < NEURO_HETERO_MIN_FRAC) ||
                    (split * 8ull <= items && (double)gpu_ns > c_t * 1.20) ||
                    (tr->cpu_alone_ns > 0.0 &&
                     w_t >= tr->cpu_alone_ns * NEURO_HETERO_WALL_CREEP &&
                     (tr->gpu_alone_ns <= 0.0 ||
                      tr->cpu_alone_ns <= tr->gpu_alone_ns));
                const int want_gpu =
                    !want_cpu &&
                    ((nf >= NEURO_HETERO_MAX_FRAC) ||
                     ((items - split) * 8ull <= items &&
                      c_t > (double)gpu_ns * 1.20) ||
                     (tr->gpu_alone_ns > 0.0 &&
                      w_t >= tr->gpu_alone_ns * NEURO_HETERO_WALL_CREEP));
                if (want_cpu) {
                    tr->cpu_only = 1;
                    tr->gpu_only = 0;
                    tr->next_probe_call =
                        tr->calls + (NEURO_HETERO_RECAL_CALLS << tr->probe_shift);
                    if (tr->probe_shift < NEURO_HETERO_PROBE_SHIFT_MAX) {
                        tr->probe_shift++;
                    }
                } else if (want_gpu) {
                    tr->gpu_only = 1;
                    tr->cpu_only = 0;
                    tr->next_probe_call =
                        tr->calls + (NEURO_HETERO_RECAL_CALLS << tr->probe_shift);
                    if (tr->probe_shift < NEURO_HETERO_PROBE_SHIFT_MAX) {
                        tr->probe_shift++;
                    }
                } else {
                    tr->cpu_only = 0;
                    tr->gpu_only = 0;
                    tr->probe_shift = 0u;
                }
            }
        }
    }
    tr->calls++;
}

bm_status bm_gpu_neuro_create(void *device, void *queue, bm_neuro_mode mode,
                              bm_gpu_neuro **out, char *message,
                              size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_neuro_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "command queue device mismatch");
            return BM_ERR_ARG;
        }
        if (dev == nil) {
            dev = q != nil ? q.device : MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Metal refused a command queue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmNeuroScratch *sc = [[BmNeuroScratch alloc] init];
        BmNeuroScratchPool *pool = [[BmNeuroScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_neuro *ctx = (bm_gpu_neuro *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->sync_sc = sc;
        ctx->enc_pool = pool;
        pthread_mutex_init(&ctx->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_NEURO_CPU && mode != BM_NEURO_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_neuro_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_neuro_free(bm_gpu_neuro *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->enc_pool = nil;
        ctx->sync_sc = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_neuro_set_split(bm_gpu_neuro *ctx, float gpu_frac)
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

static bm_status wait_event_spin(bm_gpu_neuro *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + NEURO_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_neuro *ctx,
                                        id<MTLCommandBuffer> cb, int need_ts,
                                        double *gpu_ns_out)
{
    if (need_ts) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++ctx->signal;
    [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(ctx, sig);
    if (st != BM_OK) {
        [cb waitUntilCompleted];
        return BM_ERR_GPU;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, neuro_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(n, NEURO_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, neuro_gpu_cache *c,
                        id<MTLBuffer> dummy, id<MTLBuffer> a, size_t a_off,
                        id<MTLBuffer> pri, size_t pri_off, id<MTLBuffer> st_buf,
                        id<MTLBuffer> sum_out, size_t sum_off, neuro_sum_p sp)
{
    [enc setComputePipelineState:c->pso[K_SUMMARY]];
    [enc setBuffer:(a ? a : dummy) offset:(a ? a_off : 0u) atIndex:0];
    [enc setBuffer:(pri ? pri : dummy) offset:(pri ? pri_off : 0u) atIndex:1];
    [enc setBuffer:st_buf offset:0u atIndex:2];
    [enc setBuffer:sum_out offset:sum_off atIndex:3];
    [enc setBytes:&sp length:sizeof sp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Pillar 1: Biophysical Hodgkin-Huxley & AdEx SNN Stepper
// ---------------------------------------------------------------------------

typedef struct snn_sc_b {
    id<MTLBuffer> st_buf, dummy, slist, stot, scnt_snap, ind_buf;
} snn_sc_b;

static int snn_prep_scratch(BmNeuroScratch *sc, id<MTLDevice> dev,
                            const bm_neuro_snn_desc *desc, snn_sc_b *out)
{
    uint64_t tot = 0ull;
    const uint64_t sl_b = (uint64_t)desc->n_neurons * 4ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, sl_b) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, NSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, NSC_S_DUMMY, 64ull);
    out->slist = ensure_priv(sc, dev, NSC_P_0, sl_b);
    out->stot = ensure_priv(sc, dev, NSC_P_1, 64ull);
    out->scnt_snap = ensure_priv(sc, dev, NSC_P_2, 64ull);
    out->ind_buf = ensure_priv(sc, dev, NSC_P_3, 64ull);
    return out->st_buf != nil && out->dummy != nil && out->slist != nil &&
           out->stot != nil && out->scnt_snap != nil && out->ind_buf != nil;
}

static void snn_encode_core(
    id<MTLComputeCommandEncoder> enc, neuro_gpu_cache *c, const snn_sc_b *sb,
    const bm_neuro_snn_desc *desc, int do_val, id<MTLBuffer> rp_b, size_t rp_o,
    id<MTLBuffer> ci_b, size_t ci_o, id<MTLBuffer> wt_b, size_t wt_o,
    id<MTLBuffer> inh_b, size_t inh_o, id<MTLBuffer> ie_b, size_t ie_o,
    id<MTLBuffer> vi_b, size_t vi_o, id<MTLBuffer> mi_b, size_t mi_o,
    id<MTLBuffer> hi_b, size_t hi_o, id<MTLBuffer> ni_b, size_t ni_o,
    id<MTLBuffer> wi_b, size_t wi_o, id<MTLBuffer> gei_b, size_t gei_o,
    id<MTLBuffer> gii_b, size_t gii_o, id<MTLBuffer> ri_b, size_t ri_o,
    id<MTLBuffer> vo_b, size_t vo_o, id<MTLBuffer> mo_b, size_t mo_o,
    id<MTLBuffer> ho_b, size_t ho_o, id<MTLBuffer> no_b, size_t no_o,
    id<MTLBuffer> wo_b, size_t wo_o, id<MTLBuffer> geo_b, size_t geo_o,
    id<MTLBuffer> gio_b, size_t gio_o, id<MTLBuffer> ro_b, size_t ro_o,
    id<MTLBuffer> sc_b, size_t sc_o, id<MTLBuffer> sb_b, size_t sb_o,
    id<MTLBuffer> sum_b, size_t sum_o)
{
    const int is_hh = (desc->model == BM_NEURO_SNN_HH);
    const uint32_t N = desc->n_neurons;
    const uint32_t E = desc->n_synapses;
    const uint32_t T = desc->n_steps;
    const uint32_t words = (N + 31u) >> 5u;

    neuro_snn_p p;
    memset(&p, 0, sizeof p);
    p.n_neurons = N;
    p.n_synapses = E;
    p.n_steps = T;
    p.model = (uint32_t)desc->model;
    p.refrac_steps = desc->refrac_steps;
    p.mask = sb_b != nil ? 1u : 0u;
    p.words = words;
    p.dt = desc->dt;
    p.c_m = desc->c_m;
    p.g_l = desc->g_l;
    p.e_l = desc->e_l;
    p.g_na = desc->g_na;
    p.e_na = desc->e_na;
    p.g_k = desc->g_k;
    p.e_k = desc->e_k;
    p.e_exc = desc->e_exc;
    p.e_inh = desc->e_inh;
    p.dec_e = expf(-desc->dt / desc->tau_exc);
    p.dec_i = expf(-desc->dt / desc->tau_inh);
    p.v_thresh = desc->v_thresh;
    p.v_reset = desc->v_reset;
    p.v_t = desc->v_t;
    p.delta_t = desc->delta_t;
    p.dec_w = is_hh ? 1.0f : expf(-desc->dt / desc->tau_w);
    p.a_adapt = desc->a_adapt;
    p.b_adapt = desc->b_adapt;

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    if (do_val) {
        const uint32_t mx = N > E ? N : E;
        uint32_t tg = div_up_u32(mx, NEURO_TG);
        if (tg > 65536u) tg = 65536u;
        [enc setComputePipelineState:c->pso[K_VAL_SNN]];
        [enc setBuffer:rp_b offset:rp_o atIndex:0];
        [enc setBuffer:(E > 0u ? ci_b : sb->dummy) offset:(E > 0u ? ci_o : 0u) atIndex:1];
        [enc setBuffer:(E > 0u ? wt_b : sb->dummy) offset:(E > 0u ? wt_o : 0u) atIndex:2];
        [enc setBuffer:(E > 0u ? inh_b : sb->dummy) offset:(E > 0u ? inh_o : 0u) atIndex:3];
        [enc setBuffer:ie_b offset:ie_o atIndex:4];
        [enc setBuffer:vi_b offset:vi_o atIndex:5];
        [enc setBuffer:(is_hh ? mi_b : sb->dummy) offset:(is_hh ? mi_o : 0u) atIndex:6];
        [enc setBuffer:(is_hh ? hi_b : sb->dummy) offset:(is_hh ? hi_o : 0u) atIndex:7];
        [enc setBuffer:(is_hh ? ni_b : sb->dummy) offset:(is_hh ? ni_o : 0u) atIndex:8];
        [enc setBuffer:(is_hh ? sb->dummy : wi_b) offset:(is_hh ? 0u : wi_o) atIndex:9];
        [enc setBuffer:gei_b offset:gei_o atIndex:10];
        [enc setBuffer:gii_b offset:gii_o atIndex:11];
        [enc setBuffer:sb->st_buf offset:0u atIndex:12];
        [enc setBytes:&p length:sizeof p atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    const uint32_t n_tgs = div_up_u32(N, NEURO_TG);
    [enc setComputePipelineState:c->pso[K_SNN_INIT]];
    [enc setBuffer:vi_b offset:vi_o atIndex:0];
    [enc setBuffer:(is_hh ? mi_b : sb->dummy) offset:(is_hh ? mi_o : 0u) atIndex:1];
    [enc setBuffer:(is_hh ? hi_b : sb->dummy) offset:(is_hh ? hi_o : 0u) atIndex:2];
    [enc setBuffer:(is_hh ? ni_b : sb->dummy) offset:(is_hh ? ni_o : 0u) atIndex:3];
    [enc setBuffer:(is_hh ? sb->dummy : wi_b) offset:(is_hh ? 0u : wi_o) atIndex:4];
    [enc setBuffer:gei_b offset:gei_o atIndex:5];
    [enc setBuffer:gii_b offset:gii_o atIndex:6];
    [enc setBuffer:ri_b offset:ri_o atIndex:7];
    [enc setBuffer:vo_b offset:vo_o atIndex:8];
    [enc setBuffer:(is_hh ? mo_b : sb->dummy) offset:(is_hh ? mo_o : 0u) atIndex:9];
    [enc setBuffer:(is_hh ? ho_b : sb->dummy) offset:(is_hh ? ho_o : 0u) atIndex:10];
    [enc setBuffer:(is_hh ? no_b : sb->dummy) offset:(is_hh ? no_o : 0u) atIndex:11];
    [enc setBuffer:(is_hh ? sb->dummy : wo_b) offset:(is_hh ? 0u : wo_o) atIndex:12];
    [enc setBuffer:geo_b offset:geo_o atIndex:13];
    [enc setBuffer:gio_b offset:gio_o atIndex:14];
    [enc setBuffer:ro_b offset:ro_o atIndex:15];
    [enc setBuffer:sc_b offset:sc_o atIndex:16];
    [enc setBuffer:sb->stot offset:0u atIndex:17];
    [enc setBuffer:sb->st_buf offset:0u atIndex:18];
    [enc setBytes:&p length:sizeof p atIndex:19];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];

    for (uint32_t t = 0u; t < T; t++) {
        p.cur_step = t;
        if (is_hh) {
            [enc setComputePipelineState:c->pso[K_SNN_HH_STEP]];
            [enc setBuffer:ie_b offset:ie_o atIndex:0];
            [enc setBuffer:vo_b offset:vo_o atIndex:1];
            [enc setBuffer:mo_b offset:mo_o atIndex:2];
            [enc setBuffer:ho_b offset:ho_o atIndex:3];
            [enc setBuffer:no_b offset:no_o atIndex:4];
            [enc setBuffer:geo_b offset:geo_o atIndex:5];
            [enc setBuffer:gio_b offset:gio_o atIndex:6];
            [enc setBuffer:ro_b offset:ro_o atIndex:7];
            [enc setBuffer:sc_b offset:sc_o atIndex:8];
            [enc setBuffer:(sb_b ? sb_b : sb->dummy) offset:(sb_b ? sb_o : 0u) atIndex:9];
            [enc setBuffer:sb->slist offset:0u atIndex:10];
            [enc setBuffer:sb->stot offset:0u atIndex:11];
            [enc setBuffer:sb->st_buf offset:0u atIndex:12];
            [enc setBytes:&p length:sizeof p atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[K_SNN_ADEX_STEP]];
            [enc setBuffer:ie_b offset:ie_o atIndex:0];
            [enc setBuffer:vo_b offset:vo_o atIndex:1];
            [enc setBuffer:wo_b offset:wo_o atIndex:2];
            [enc setBuffer:geo_b offset:geo_o atIndex:3];
            [enc setBuffer:gio_b offset:gio_o atIndex:4];
            [enc setBuffer:ro_b offset:ro_o atIndex:5];
            [enc setBuffer:sc_b offset:sc_o atIndex:6];
            [enc setBuffer:(sb_b ? sb_b : sb->dummy) offset:(sb_b ? sb_o : 0u) atIndex:7];
            [enc setBuffer:sb->slist offset:0u atIndex:8];
            [enc setBuffer:sb->stot offset:0u atIndex:9];
            [enc setBuffer:sb->st_buf offset:0u atIndex:10];
            [enc setBytes:&p length:sizeof p atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
        }

        [enc setComputePipelineState:c->pso[K_SNN_PREP_IND]];
        [enc setBuffer:sb->stot offset:0u atIndex:0];
        [enc setBuffer:sb->ind_buf offset:0u atIndex:1];
        [enc setBuffer:sb->scnt_snap offset:0u atIndex:2];
        [enc setBuffer:sb->st_buf offset:0u atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        if (E > 0u) {
            [enc setComputePipelineState:c->pso[K_SNN_SCATTER_SG]];
            [enc setBuffer:sb->slist offset:0u atIndex:0];
            [enc setBuffer:sb->scnt_snap offset:0u atIndex:1];
            [enc setBuffer:rp_b offset:rp_o atIndex:2];
            [enc setBuffer:ci_b offset:ci_o atIndex:3];
            [enc setBuffer:wt_b offset:wt_o atIndex:4];
            [enc setBuffer:inh_b offset:inh_o atIndex:5];
            [enc setBuffer:geo_b offset:geo_o atIndex:6];
            [enc setBuffer:gio_b offset:gio_o atIndex:7];
            [enc setBuffer:sb->st_buf offset:0u atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind_buf
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
        }
    }

    if (sum_b != nil) {
        neuro_sum_p sp = {N, N, 0u, 0u};
        enc_summary(enc, c, sb->dummy, vo_b, vo_o, geo_b, geo_o, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

static int snn_check_bufs(
    id<MTLDevice> dev, const bm_neuro_snn_desc *desc,
    id<MTLBuffer> rp_b, size_t rp_o, id<MTLBuffer> ci_b, size_t ci_o,
    id<MTLBuffer> wt_b, size_t wt_o, id<MTLBuffer> inh_b, size_t inh_o,
    id<MTLBuffer> ie_b, size_t ie_o, id<MTLBuffer> vi_b, size_t vi_o,
    id<MTLBuffer> mi_b, size_t mi_o, id<MTLBuffer> hi_b, size_t hi_o,
    id<MTLBuffer> ni_b, size_t ni_o, id<MTLBuffer> wi_b, size_t wi_o,
    id<MTLBuffer> gei_b, size_t gei_o, id<MTLBuffer> gii_b, size_t gii_o,
    id<MTLBuffer> ri_b, size_t ri_o, id<MTLBuffer> vo_b, size_t vo_o,
    id<MTLBuffer> mo_b, size_t mo_o, id<MTLBuffer> ho_b, size_t ho_o,
    id<MTLBuffer> no_b, size_t no_o, id<MTLBuffer> wo_b, size_t wo_o,
    id<MTLBuffer> geo_b, size_t geo_o, id<MTLBuffer> gio_b, size_t gio_o,
    id<MTLBuffer> ro_b, size_t ro_o, id<MTLBuffer> sc_b, size_t sc_o,
    id<MTLBuffer> sb_b, size_t sb_o, id<MTLBuffer> sum_b, size_t sum_o,
    int *any_priv_out)
{
    const int is_hh = (desc->model == BM_NEURO_SNN_HH);
    const uint64_t n4 = (uint64_t)desc->n_neurons * 4ull;
    const uint64_t rp4 = (uint64_t)(desc->n_neurons + 1u) * 4ull;
    const uint64_t e4 = (uint64_t)desc->n_synapses * 4ull;
    const uint64_t words = ((uint64_t)desc->n_neurons + 31ull) >> 5u;
    const uint64_t sb4 = (uint64_t)desc->n_steps * words * 4ull;

    if (!check_range(rp_b, dev, rp_o, rp4) ||
        !check_range(ie_b, dev, ie_o, n4) ||
        !check_range(vi_b, dev, vi_o, n4) ||
        !check_range(gei_b, dev, gei_o, n4) ||
        !check_range(gii_b, dev, gii_o, n4) ||
        !check_range(ri_b, dev, ri_o, n4) ||
        !check_range(vo_b, dev, vo_o, n4) ||
        !check_range(geo_b, dev, geo_o, n4) ||
        !check_range(gio_b, dev, gio_o, n4) ||
        !check_range(ro_b, dev, ro_o, n4) ||
        !check_range(sc_b, dev, sc_o, n4)) {
        return 0;
    }
    if (desc->n_synapses > 0u) {
        if (!check_range(ci_b, dev, ci_o, e4) ||
            !check_range(wt_b, dev, wt_o, e4) ||
            !check_range(inh_b, dev, inh_o, e4)) {
            return 0;
        }
    }
    if (is_hh) {
        if (!check_range(mi_b, dev, mi_o, n4) ||
            !check_range(hi_b, dev, hi_o, n4) ||
            !check_range(ni_b, dev, ni_o, n4) ||
            !check_range(mo_b, dev, mo_o, n4) ||
            !check_range(ho_b, dev, ho_o, n4) ||
            !check_range(no_b, dev, no_o, n4)) {
            return 0;
        }
    } else {
        if (!check_range(wi_b, dev, wi_o, n4) ||
            !check_range(wo_b, dev, wo_o, n4)) {
            return 0;
        }
    }
    if (sb_b != nil && !check_range(sb_b, dev, sb_o, sb4)) return 0;
    if (sum_b != nil && !check_range(sum_b, dev, sum_o, 16ull)) return 0;

    const neuro_mtl_range outs[10] = {
        {vo_b, vo_o, n4},
        {is_hh ? mo_b : nil, is_hh ? mo_o : 0u, is_hh ? n4 : 0ull},
        {is_hh ? ho_b : nil, is_hh ? ho_o : 0u, is_hh ? n4 : 0ull},
        {is_hh ? no_b : nil, is_hh ? no_o : 0u, is_hh ? n4 : 0ull},
        {is_hh ? nil : wo_b, is_hh ? 0u : wo_o, is_hh ? 0ull : n4},
        {geo_b, geo_o, n4},
        {gio_b, gio_o, n4},
        {ro_b, ro_o, n4},
        {sc_b, sc_o, n4},
        {sb_b, sb_o, sb_b != nil ? sb4 : 0ull},
    };
    const neuro_mtl_range outs_s[1] = {{sum_b, sum_o, sum_b != nil ? 16ull : 0ull}};
    const neuro_mtl_range ins[13] = {
        {rp_b, rp_o, rp4},
        {e4 ? ci_b : nil, e4 ? ci_o : 0u, e4},
        {e4 ? wt_b : nil, e4 ? wt_o : 0u, e4},
        {e4 ? inh_b : nil, e4 ? inh_o : 0u, e4},
        {ie_b, ie_o, n4},
        {vi_b, vi_o, n4},
        {is_hh ? mi_b : nil, is_hh ? mi_o : 0u, is_hh ? n4 : 0ull},
        {is_hh ? hi_b : nil, is_hh ? hi_o : 0u, is_hh ? n4 : 0ull},
        {is_hh ? ni_b : nil, is_hh ? ni_o : 0u, is_hh ? n4 : 0ull},
        {is_hh ? nil : wi_b, is_hh ? 0u : wi_o, is_hh ? 0ull : n4},
        {gei_b, gei_o, n4},
        {gii_b, gii_o, n4},
        {ri_b, ri_o, n4},
    };
    if (check_mtl_overlaps(outs, 10u, ins, 13u) ||
        check_mtl_overlaps(outs_s, 1u, outs, 10u) ||
        check_mtl_overlaps(outs_s, 1u, ins, 13u)) {
        return 0;
    }

    if (any_priv_out != NULL) {
        int ap = is_private_buf(rp_b) || is_private_buf(ie_b) ||
                 is_private_buf(vi_b) || is_private_buf(gei_b) ||
                 is_private_buf(gii_b) || is_private_buf(ri_b) ||
                 is_private_buf(vo_b) || is_private_buf(geo_b) ||
                 is_private_buf(gio_b) || is_private_buf(ro_b) ||
                 is_private_buf(sc_b) || is_private_buf(sb_b) ||
                 is_private_buf(sum_b);
        if (e4 > 0ull) {
            ap = ap || is_private_buf(ci_b) || is_private_buf(wt_b) ||
                 is_private_buf(inh_b);
        }
        if (is_hh) {
            ap = ap || is_private_buf(mi_b) || is_private_buf(hi_b) ||
                 is_private_buf(ni_b) || is_private_buf(mo_b) ||
                 is_private_buf(ho_b) || is_private_buf(no_b);
        } else {
            ap = ap || is_private_buf(wi_b) || is_private_buf(wo_b);
        }
        *any_priv_out = ap;
    }
    return 1;
}

bm_status bm_gpu_neuro_snn_step_f32_encode(
    bm_gpu_neuro *ctx, void *cb_ptr, const bm_neuro_snn_desc *desc,
    void *rp_ptr, size_t rp_off, void *ci_ptr, size_t ci_off, void *wt_ptr,
    size_t wt_off, void *inh_ptr, size_t inh_off, void *ie_ptr, size_t ie_off,
    void *vi_ptr, size_t vi_off, void *mi_ptr, size_t mi_off, void *hi_ptr,
    size_t hi_off, void *ni_ptr, size_t ni_off, void *wi_ptr, size_t wi_off,
    void *gei_ptr, size_t gei_off, void *gii_ptr, size_t gii_off, void *ri_ptr,
    size_t ri_off, void *vo_ptr, size_t vo_off, void *mo_ptr, size_t mo_off,
    void *ho_ptr, size_t ho_off, void *no_ptr, size_t no_off, void *wo_ptr,
    size_t wo_off, void *geo_ptr, size_t geo_off, void *gio_ptr, size_t gio_off,
    void *ro_ptr, size_t ro_off, void *sc_ptr, size_t sc_off, void *sb_ptr,
    size_t sb_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_snn_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> rp_b = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> wt_b = (__bridge id<MTLBuffer>)wt_ptr;
        id<MTLBuffer> inh_b = (__bridge id<MTLBuffer>)inh_ptr;
        id<MTLBuffer> ie_b = (__bridge id<MTLBuffer>)ie_ptr;
        id<MTLBuffer> vi_b = (__bridge id<MTLBuffer>)vi_ptr;
        id<MTLBuffer> mi_b = (__bridge id<MTLBuffer>)mi_ptr;
        id<MTLBuffer> hi_b = (__bridge id<MTLBuffer>)hi_ptr;
        id<MTLBuffer> ni_b = (__bridge id<MTLBuffer>)ni_ptr;
        id<MTLBuffer> wi_b = (__bridge id<MTLBuffer>)wi_ptr;
        id<MTLBuffer> gei_b = (__bridge id<MTLBuffer>)gei_ptr;
        id<MTLBuffer> gii_b = (__bridge id<MTLBuffer>)gii_ptr;
        id<MTLBuffer> ri_b = (__bridge id<MTLBuffer>)ri_ptr;
        id<MTLBuffer> vo_b = (__bridge id<MTLBuffer>)vo_ptr;
        id<MTLBuffer> mo_b = (__bridge id<MTLBuffer>)mo_ptr;
        id<MTLBuffer> ho_b = (__bridge id<MTLBuffer>)ho_ptr;
        id<MTLBuffer> no_b = (__bridge id<MTLBuffer>)no_ptr;
        id<MTLBuffer> wo_b = (__bridge id<MTLBuffer>)wo_ptr;
        id<MTLBuffer> geo_b = (__bridge id<MTLBuffer>)geo_ptr;
        id<MTLBuffer> gio_b = (__bridge id<MTLBuffer>)gio_ptr;
        id<MTLBuffer> ro_b = (__bridge id<MTLBuffer>)ro_ptr;
        id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)sc_ptr;
        id<MTLBuffer> sb_b = (__bridge id<MTLBuffer>)sb_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        if (!snn_check_bufs(ctx->dev, desc, rp_b, rp_off, ci_b, ci_off, wt_b,
                            wt_off, inh_b, inh_off, ie_b, ie_off, vi_b, vi_off,
                            mi_b, mi_off, hi_b, hi_off, ni_b, ni_off, wi_b,
                            wi_off, gei_b, gei_off, gii_b, gii_off, ri_b,
                            ri_off, vo_b, vo_off, mo_b, mo_off, ho_b, ho_off,
                            no_b, no_off, wo_b, wo_off, geo_b, geo_off, gio_b,
                            gio_off, ro_b, ro_off, sc_b, sc_off, sb_b, sb_off,
                            sum_b, sum_off, NULL)) {
            return BM_ERR_ARG;
        }
        // Pre-encoder scratch reservation (atomic on failure!).
        BmNeuroScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        snn_sc_b sb;
        if (!snn_prep_scratch(sc, ctx->dev, desc, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        snn_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 1, rp_b, rp_off, ci_b,
                        ci_off, wt_b, wt_off, inh_b, inh_off, ie_b, ie_off,
                        vi_b, vi_off, mi_b, mi_off, hi_b, hi_off, ni_b, ni_off,
                        wi_b, wi_off, gei_b, gei_off, gii_b, gii_off, ri_b,
                        ri_off, vo_b, vo_off, mo_b, mo_off, ho_b, ho_off, no_b,
                        no_off, wo_b, wo_off, geo_b, geo_off, gio_b, gio_off,
                        ro_b, ro_off, sc_b, sc_off, sb_b, sb_off, sum_b,
                        sum_off);
        [enc endEncoding];
        sc.doneSig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_neuro_snn_step_f32(
    bm_gpu_neuro *ctx, const bm_neuro_snn_desc *desc, void *rp_ptr,
    void *ci_ptr, void *wt_ptr, void *inh_ptr, void *ie_ptr, void *vi_ptr,
    void *mi_ptr, void *hi_ptr, void *ni_ptr, void *wi_ptr, void *gei_ptr,
    void *gii_ptr, void *ri_ptr, void *vo_ptr, void *mo_ptr, void *ho_ptr,
    void *no_ptr, void *wo_ptr, void *geo_ptr, void *gio_ptr, void *ro_ptr,
    void *sc_ptr, void *sb_ptr, const bm_neuro_params *params,
    bm_neuro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_snn_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> rp_b = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> wt_b = (__bridge id<MTLBuffer>)wt_ptr;
        id<MTLBuffer> inh_b = (__bridge id<MTLBuffer>)inh_ptr;
        id<MTLBuffer> ie_b = (__bridge id<MTLBuffer>)ie_ptr;
        id<MTLBuffer> vi_b = (__bridge id<MTLBuffer>)vi_ptr;
        id<MTLBuffer> mi_b = (__bridge id<MTLBuffer>)mi_ptr;
        id<MTLBuffer> hi_b = (__bridge id<MTLBuffer>)hi_ptr;
        id<MTLBuffer> ni_b = (__bridge id<MTLBuffer>)ni_ptr;
        id<MTLBuffer> wi_b = (__bridge id<MTLBuffer>)wi_ptr;
        id<MTLBuffer> gei_b = (__bridge id<MTLBuffer>)gei_ptr;
        id<MTLBuffer> gii_b = (__bridge id<MTLBuffer>)gii_ptr;
        id<MTLBuffer> ri_b = (__bridge id<MTLBuffer>)ri_ptr;
        id<MTLBuffer> vo_b = (__bridge id<MTLBuffer>)vo_ptr;
        id<MTLBuffer> mo_b = (__bridge id<MTLBuffer>)mo_ptr;
        id<MTLBuffer> ho_b = (__bridge id<MTLBuffer>)ho_ptr;
        id<MTLBuffer> no_b = (__bridge id<MTLBuffer>)no_ptr;
        id<MTLBuffer> wo_b = (__bridge id<MTLBuffer>)wo_ptr;
        id<MTLBuffer> geo_b = (__bridge id<MTLBuffer>)geo_ptr;
        id<MTLBuffer> gio_b = (__bridge id<MTLBuffer>)gio_ptr;
        id<MTLBuffer> ro_b = (__bridge id<MTLBuffer>)ro_ptr;
        id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)sc_ptr;
        id<MTLBuffer> sb_b = (__bridge id<MTLBuffer>)sb_ptr;

        int any_priv = 0;
        if (!snn_check_bufs(ctx->dev, desc, rp_b, 0u, ci_b, 0u, wt_b, 0u, inh_b,
                            0u, ie_b, 0u, vi_b, 0u, mi_b, 0u, hi_b, 0u, ni_b,
                            0u, wi_b, 0u, gei_b, 0u, gii_b, 0u, ri_b, 0u, vo_b,
                            0u, mo_b, 0u, ho_b, 0u, no_b, 0u, wo_b, 0u, geo_b,
                            0u, gio_b, 0u, ro_b, 0u, sc_b, 0u, sb_b, 0u, nil,
                            0u, &any_priv)) {
            return BM_ERR_ARG;
        }
        if (any_priv && (ctx->mode == BM_NEURO_CPU || ctx->mode == BM_NEURO_HETERO)) {
            return BM_ERR_ARG;
        }
        bm_neuro_mode eff = ctx->mode;
        if (eff == BM_NEURO_AUTO) {
            eff = (!any_priv &&
                   (uint64_t)desc->n_neurons * desc->n_steps < 16384ull)
                      ? BM_NEURO_CPU
                      : BM_NEURO_GPU;
        }
        if (eff == BM_NEURO_CPU) {
            const int is_hh = (desc->model == BM_NEURO_SNN_HH);
            return bm_cpu_neuro_snn_step_f32(
                desc, (const uint32_t *)rp_b.contents,
                desc->n_synapses ? (const uint32_t *)ci_b.contents : NULL,
                desc->n_synapses ? (const float *)wt_b.contents : NULL,
                desc->n_synapses ? (const uint32_t *)inh_b.contents : NULL,
                (const float *)ie_b.contents, (const float *)vi_b.contents,
                is_hh ? (const float *)mi_b.contents : NULL,
                is_hh ? (const float *)hi_b.contents : NULL,
                is_hh ? (const float *)ni_b.contents : NULL,
                is_hh ? NULL : (const float *)wi_b.contents,
                (const float *)gei_b.contents, (const float *)gii_b.contents,
                (const uint32_t *)ri_b.contents, (float *)vo_b.contents,
                is_hh ? (float *)mo_b.contents : NULL,
                is_hh ? (float *)ho_b.contents : NULL,
                is_hh ? (float *)no_b.contents : NULL,
                is_hh ? NULL : (float *)wo_b.contents, (float *)geo_b.contents,
                (float *)gio_b.contents, (uint32_t *)ro_b.contents,
                (uint32_t *)sc_b.contents,
                sb_b != nil ? (uint32_t *)sb_b.contents : NULL, params, info);
        }

        // Single-CB GPU path (used for GPU, AUTO-large, and coupled HETERO).
        pthread_mutex_lock(&ctx->lock);
        snn_sc_b sb;
        if (!snn_prep_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            (info != NULL && any_priv)
                ? ensure_sh(ctx->sync_sc, ctx->dev, NSC_S_0, 64ull)
                : nil;
        if (info != NULL && any_priv && sum_sc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        snn_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 1, rp_b, 0u, ci_b, 0u,
                        wt_b, 0u, inh_b, 0u, ie_b, 0u, vi_b, 0u, mi_b, 0u,
                        hi_b, 0u, ni_b, 0u, wi_b, 0u, gei_b, 0u, gii_b, 0u,
                        ri_b, 0u, vo_b, 0u, mo_b, 0u, ho_b, 0u, no_b, 0u, wo_b,
                        0u, geo_b, 0u, gio_b, 0u, ro_b, 0u, sc_b, 0u, sb_b, 0u,
                        sum_sc, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status cst = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
        float sum4[4] = {0, 0, 0, 0};
        if (sum_sc != nil) memcpy(sum4, sum_sc.contents, sizeof sum4);
        pthread_mutex_unlock(&ctx->lock);

        if (cst != BM_OK) return cst;
        bm_status fst = flags_status(sf);
        if (fst != BM_OK) return fst;

        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = desc->n_neurons;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                const float *vo = (const float *)vo_b.contents;
                const uint32_t *sc = (const uint32_t *)sc_b.contents;
                host_vec_stats(vo, desc->n_neurons, &info->output_rms,
                               &info->output_peak);
                uint64_t tot = 0ull;
                double vmin = (double)vo[0], vmax = (double)vo[0];
                for (uint32_t i = 0u; i < desc->n_neurons; i++) {
                    tot += sc[i];
                    if ((double)vo[i] < vmin) vmin = (double)vo[i];
                    if ((double)vo[i] > vmax) vmax = (double)vo[i];
                }
                info->total_spikes = tot;
                const double dur_s = (double)desc->n_steps * (double)desc->dt * 1e-3;
                info->mean_firing_rate =
                    dur_s > 0.0 ? (double)tot / ((double)desc->n_neurons * dur_s) : 0.0;
                info->min_voltage = vmin;
                info->max_voltage = vmax;
            } else {
                info->output_rms = (double)sum4[0];
                info->output_peak = (double)sum4[1];
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Branched-Tree Hines Dendritic Cable Solver
// ---------------------------------------------------------------------------

typedef struct hines_sc_b {
    id<MTLBuffer> st_buf, dummy, work;
} hines_sc_b;

static int hines_prep_scratch(BmNeuroScratch *sc, id<MTLDevice> dev,
                              const bm_neuro_hines_desc *desc, uint32_t span,
                              hines_sc_b *out)
{
    uint64_t tot = 0ull;
    const uint32_t n_tg = div_up_u32(span, 32u);
    const uint64_t work_b =
        (uint64_t)n_tg * (uint64_t)desc->n_compartments * 32ull * 8ull * 4ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, work_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, NSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, NSC_S_DUMMY, 64ull);
    out->work = ensure_priv(sc, dev, NSC_P_0, work_b);
    return out->st_buf != nil && out->dummy != nil && out->work != nil;
}

static void hines_encode_core(
    id<MTLComputeCommandEncoder> enc, neuro_gpu_cache *c, const hines_sc_b *sb,
    const bm_neuro_hines_desc *desc, uint32_t b_lo, uint32_t b_hi, int do_val,
    id<MTLBuffer> par_b, size_t par_o, id<MTLBuffer> gax_b, size_t gax_o,
    id<MTLBuffer> cm_b, size_t cm_o, id<MTLBuffer> gl_b, size_t gl_o,
    id<MTLBuffer> el_b, size_t el_o, id<MTLBuffer> gsyn_b, size_t gsyn_o,
    id<MTLBuffer> esyn_b, size_t esyn_o, id<MTLBuffer> iinj_b, size_t iinj_o,
    id<MTLBuffer> v0_b, size_t v0_o, id<MTLBuffer> vo_b, size_t vo_o,
    id<MTLBuffer> tr_b, size_t tr_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t C = desc->n_compartments;
    const float theta = desc->scheme == BM_NEURO_HINES_CN ? 0.5f : 1.0f;
    uint32_t mask = 0u;
    if (gsyn_b != nil) mask |= 1u;
    if (iinj_b != nil) mask |= 2u;
    if (tr_b != nil) mask |= 4u;
    neuro_hines_p p = {desc->n_trees, C, desc->n_steps, (uint32_t)desc->scheme,
                       b_lo, b_hi, mask, theta * desc->dt};

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    if (do_val) {
        const uint64_t bc = (uint64_t)desc->n_trees * C;
        uint32_t tg = (uint32_t)div_up_u32(bc > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)bc, NEURO_TG);
        if (tg > 65536u) tg = 65536u;
        [enc setComputePipelineState:c->pso[K_VAL_HINES]];
        [enc setBuffer:par_b offset:par_o atIndex:0];
        [enc setBuffer:gax_b offset:gax_o atIndex:1];
        [enc setBuffer:cm_b offset:cm_o atIndex:2];
        [enc setBuffer:gl_b offset:gl_o atIndex:3];
        [enc setBuffer:el_b offset:el_o atIndex:4];
        [enc setBuffer:(gsyn_b ? gsyn_b : sb->dummy) offset:(gsyn_b ? gsyn_o : 0u) atIndex:5];
        [enc setBuffer:(gsyn_b ? esyn_b : sb->dummy) offset:(gsyn_b ? esyn_o : 0u) atIndex:6];
        [enc setBuffer:(iinj_b ? iinj_b : sb->dummy) offset:(iinj_b ? iinj_o : 0u) atIndex:7];
        [enc setBuffer:v0_b offset:v0_o atIndex:8];
        [enc setBuffer:sb->st_buf offset:0u atIndex:9];
        [enc setBytes:&p length:sizeof p atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    const uint32_t span = b_hi - b_lo;
    const uint32_t n_tg = div_up_u32(span, 32u);
    const NSUInteger tg_bytes =
        C <= 32u ? ((NSUInteger)C * 32u * 8u)
                 : (C <= 64u ? ((NSUInteger)C * 32u * 4u) : 64u);
    [enc setComputePipelineState:c->pso[K_HINES_SG32]];
    [enc setBuffer:par_b offset:par_o atIndex:0];
    [enc setBuffer:gax_b offset:gax_o atIndex:1];
    [enc setBuffer:cm_b offset:cm_o atIndex:2];
    [enc setBuffer:gl_b offset:gl_o atIndex:3];
    [enc setBuffer:el_b offset:el_o atIndex:4];
    [enc setBuffer:(gsyn_b ? gsyn_b : sb->dummy) offset:(gsyn_b ? gsyn_o : 0u) atIndex:5];
    [enc setBuffer:(gsyn_b ? esyn_b : sb->dummy) offset:(gsyn_b ? esyn_o : 0u) atIndex:6];
    [enc setBuffer:(iinj_b ? iinj_b : sb->dummy) offset:(iinj_b ? iinj_o : 0u) atIndex:7];
    [enc setBuffer:v0_b offset:v0_o atIndex:8];
    [enc setBuffer:vo_b offset:vo_o atIndex:9];
    [enc setBuffer:(tr_b ? tr_b : sb->dummy) offset:(tr_b ? tr_o : 0u) atIndex:10];
    [enc setBuffer:sb->work offset:0u atIndex:11];
    [enc setBuffer:sb->st_buf offset:0u atIndex:12];
    [enc setBytes:&p length:sizeof p atIndex:13];
    [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (sum_b != nil) {
        neuro_sum_p sp = {desc->n_trees * C, desc->n_trees * C, 0u, 0u};
        enc_summary(enc, c, sb->dummy, vo_b, vo_o, vo_b, vo_o, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

static int hines_check_bufs(
    id<MTLDevice> dev, const bm_neuro_hines_desc *desc, id<MTLBuffer> par_b,
    size_t par_o, id<MTLBuffer> gax_b, size_t gax_o, id<MTLBuffer> cm_b,
    size_t cm_o, id<MTLBuffer> gl_b, size_t gl_o, id<MTLBuffer> el_b,
    size_t el_o, id<MTLBuffer> gsyn_b, size_t gsyn_o, id<MTLBuffer> esyn_b,
    size_t esyn_o, id<MTLBuffer> iinj_b, size_t iinj_o, id<MTLBuffer> v0_b,
    size_t v0_o, id<MTLBuffer> vo_b, size_t vo_o, id<MTLBuffer> tr_b,
    size_t tr_o, id<MTLBuffer> sum_b, size_t sum_o, int *any_priv_out)
{
    const uint64_t c4 = (uint64_t)desc->n_compartments * 4ull;
    const uint64_t bc4 = (uint64_t)desc->n_trees * c4;
    const uint64_t tr4 = (uint64_t)desc->n_steps * bc4;
    if (!check_range(par_b, dev, par_o, c4) ||
        !check_range(gax_b, dev, gax_o, bc4) ||
        !check_range(cm_b, dev, cm_o, bc4) ||
        !check_range(gl_b, dev, gl_o, bc4) ||
        !check_range(el_b, dev, el_o, bc4) ||
        !check_range(v0_b, dev, v0_o, bc4) ||
        !check_range(vo_b, dev, vo_o, bc4)) {
        return 0;
    }
    if (gsyn_b != nil) {
        if (!check_range(gsyn_b, dev, gsyn_o, bc4) ||
            !check_range(esyn_b, dev, esyn_o, bc4)) {
            return 0;
        }
    }
    if (iinj_b != nil && !check_range(iinj_b, dev, iinj_o, bc4)) return 0;
    if (tr_b != nil && !check_range(tr_b, dev, tr_o, tr4)) return 0;
    if (sum_b != nil && !check_range(sum_b, dev, sum_o, 16ull)) return 0;

    const neuro_mtl_range outs[3] = {
        {vo_b, vo_o, bc4},
        {tr_b, tr_o, tr_b != nil ? tr4 : 0ull},
        {sum_b, sum_o, sum_b != nil ? 16ull : 0ull},
    };
    const neuro_mtl_range ins[9] = {
        {par_b, par_o, c4},
        {gax_b, gax_o, bc4},
        {cm_b, cm_o, bc4},
        {gl_b, gl_o, bc4},
        {el_b, el_o, bc4},
        {gsyn_b, gsyn_o, gsyn_b != nil ? bc4 : 0ull},
        {gsyn_b != nil ? esyn_b : nil, gsyn_b != nil ? esyn_o : 0u,
         gsyn_b != nil ? bc4 : 0ull},
        {iinj_b, iinj_o, iinj_b != nil ? bc4 : 0ull},
        {v0_b, v0_o, bc4},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 9u)) return 0;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(par_b) || is_private_buf(gax_b) ||
            is_private_buf(cm_b) || is_private_buf(gl_b) ||
            is_private_buf(el_b) || is_private_buf(gsyn_b) ||
            (gsyn_b != nil && is_private_buf(esyn_b)) ||
            is_private_buf(iinj_b) || is_private_buf(v0_b) ||
            is_private_buf(vo_b) || is_private_buf(tr_b) ||
            is_private_buf(sum_b);
    }
    return 1;
}

bm_status bm_gpu_neuro_hines_f32_encode(
    bm_gpu_neuro *ctx, void *cb_ptr, const bm_neuro_hines_desc *desc,
    void *par_ptr, size_t par_off, void *gax_ptr, size_t gax_off, void *cm_ptr,
    size_t cm_off, void *gl_ptr, size_t gl_off, void *el_ptr, size_t el_off,
    void *gsyn_ptr, size_t gsyn_off, void *esyn_ptr, size_t esyn_off,
    void *iinj_ptr, size_t iinj_off, void *v0_ptr, size_t v0_off, void *vo_ptr,
    size_t vo_off, void *tr_ptr, size_t tr_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_hines_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> par_b = (__bridge id<MTLBuffer>)par_ptr;
        id<MTLBuffer> gax_b = (__bridge id<MTLBuffer>)gax_ptr;
        id<MTLBuffer> cm_b = (__bridge id<MTLBuffer>)cm_ptr;
        id<MTLBuffer> gl_b = (__bridge id<MTLBuffer>)gl_ptr;
        id<MTLBuffer> el_b = (__bridge id<MTLBuffer>)el_ptr;
        id<MTLBuffer> gsyn_b = (__bridge id<MTLBuffer>)gsyn_ptr;
        id<MTLBuffer> esyn_b = (__bridge id<MTLBuffer>)esyn_ptr;
        id<MTLBuffer> iinj_b = (__bridge id<MTLBuffer>)iinj_ptr;
        id<MTLBuffer> v0_b = (__bridge id<MTLBuffer>)v0_ptr;
        id<MTLBuffer> vo_b = (__bridge id<MTLBuffer>)vo_ptr;
        id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)tr_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        if (!hines_check_bufs(ctx->dev, desc, par_b, par_off, gax_b, gax_off,
                              cm_b, cm_off, gl_b, gl_off, el_b, el_off, gsyn_b,
                              gsyn_off, esyn_b, esyn_off, iinj_b, iinj_off,
                              v0_b, v0_off, vo_b, vo_off, tr_b, tr_off, sum_b,
                              sum_off, NULL)) {
            return BM_ERR_ARG;
        }
        BmNeuroScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hines_sc_b sb;
        if (!hines_prep_scratch(sc, ctx->dev, desc, desc->n_trees, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        hines_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_trees, 1,
                          par_b, par_off, gax_b, gax_off, cm_b, cm_off, gl_b,
                          gl_off, el_b, el_off, gsyn_b, gsyn_off, esyn_b,
                          esyn_off, iinj_b, iinj_off, v0_b, v0_off, vo_b,
                          vo_off, tr_b, tr_off, sum_b, sum_off);
        [enc endEncoding];
        sc.doneSig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_neuro_hines_f32(
    bm_gpu_neuro *ctx, const bm_neuro_hines_desc *desc, void *par_ptr,
    void *gax_ptr, void *cm_ptr, void *gl_ptr, void *el_ptr, void *gsyn_ptr,
    void *esyn_ptr, void *iinj_ptr, void *v0_ptr, void *vo_ptr, void *tr_ptr,
    const bm_neuro_params *params, bm_neuro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_hines_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> par_b = (__bridge id<MTLBuffer>)par_ptr;
        id<MTLBuffer> gax_b = (__bridge id<MTLBuffer>)gax_ptr;
        id<MTLBuffer> cm_b = (__bridge id<MTLBuffer>)cm_ptr;
        id<MTLBuffer> gl_b = (__bridge id<MTLBuffer>)gl_ptr;
        id<MTLBuffer> el_b = (__bridge id<MTLBuffer>)el_ptr;
        id<MTLBuffer> gsyn_b = (__bridge id<MTLBuffer>)gsyn_ptr;
        id<MTLBuffer> esyn_b = (__bridge id<MTLBuffer>)esyn_ptr;
        id<MTLBuffer> iinj_b = (__bridge id<MTLBuffer>)iinj_ptr;
        id<MTLBuffer> v0_b = (__bridge id<MTLBuffer>)v0_ptr;
        id<MTLBuffer> vo_b = (__bridge id<MTLBuffer>)vo_ptr;
        id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)tr_ptr;

        int any_priv = 0;
        if (!hines_check_bufs(ctx->dev, desc, par_b, 0u, gax_b, 0u, cm_b, 0u,
                              gl_b, 0u, el_b, 0u, gsyn_b, 0u, esyn_b, 0u,
                              iinj_b, 0u, v0_b, 0u, vo_b, 0u, tr_b, 0u, nil, 0u,
                              &any_priv)) {
            return BM_ERR_ARG;
        }
        if (any_priv && (ctx->mode == BM_NEURO_CPU || ctx->mode == BM_NEURO_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t B = desc->n_trees, C = desc->n_compartments;
        const uint32_t T = desc->n_steps;
        bm_neuro_mode eff = ctx->mode;
        if (eff == BM_NEURO_AUTO) {
            eff = (!any_priv && (uint64_t)B * C * T < 262144ull) ? BM_NEURO_CPU
                                                                 : BM_NEURO_GPU;
        }
        if (eff == BM_NEURO_CPU) {
            return bm_cpu_neuro_hines_f32(
                desc, (const int32_t *)par_b.contents,
                (const float *)gax_b.contents, (const float *)cm_b.contents,
                (const float *)gl_b.contents, (const float *)el_b.contents,
                gsyn_b ? (const float *)gsyn_b.contents : NULL,
                gsyn_b ? (const float *)esyn_b.contents : NULL,
                iinj_b ? (const float *)iinj_b.contents : NULL,
                (const float *)v0_b.contents, (float *)vo_b.contents,
                tr_b ? (float *)tr_b.contents : NULL, params, info);
        }

        const uint32_t threads = resolve_threads(params, (uint64_t)B * C * T * 16ull);
        if (eff == BM_NEURO_HETERO) {
            st = bm_neuro_validate_hines(
                desc, (const int32_t *)par_b.contents,
                (const float *)gax_b.contents, (const float *)cm_b.contents,
                (const float *)gl_b.contents, (const float *)el_b.contents,
                gsyn_b ? (const float *)gsyn_b.contents : NULL,
                gsyn_b ? (const float *)esyn_b.contents : NULL,
                iinj_b ? (const float *)iinj_b.contents : NULL,
                (const float *)v0_b.contents, threads);
            if (st != BM_OK) return st;

            uint64_t step = align128_step((uint64_t)C * 4ull);
            if (tr_b != nil) {
                step = lcm_u64(step, align128_step((uint64_t)T * C * 4ull));
            }
            const uint64_t key = mix_key(B, C, T,
                                         ((uint64_t)desc->scheme << 8) |
                                             (tr_b != nil ? 2ull : 0ull) |
                                             (info != NULL ? 1ull : 0ull));
            const double work = (double)B * (double)C * (double)T;

            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, NEURO_OP_HINES, key, &frac);
            const uint64_t g_items =
                path == 0 ? choose_gpu_items(B, frac, step)
                          : (path == 2 ? (uint64_t)B : 0ull);
            const int need_ts =
                (info != NULL) ||
                (path == 0 && g_items > 0ull &&
                 hetero_want_cal_wait(ctx, NEURO_OP_HINES, key));

            if (g_items == 0ull) {
                const uint64_t t0 = bm_cpu_now_ns();
                bm_status cst = bm_neuro_cpu_hines_range(
                    desc, (const int32_t *)par_b.contents,
                    (const float *)gax_b.contents, (const float *)cm_b.contents,
                    (const float *)gl_b.contents, (const float *)el_b.contents,
                    gsyn_b ? (const float *)gsyn_b.contents : NULL,
                    gsyn_b ? (const float *)esyn_b.contents : NULL,
                    iinj_b ? (const float *)iinj_b.contents : NULL,
                    (const float *)v0_b.contents, 0u, B, (float *)vo_b.contents,
                    tr_b ? (float *)tr_b.contents : NULL, threads);
                const uint64_t t1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, NEURO_OP_HINES, key, work,
                                           t1 - t0);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = B;
                    const float *vo = (const float *)vo_b.contents;
                    host_vec_stats(vo, (size_t)B * C, &info->output_rms,
                                   &info->output_peak);
                    double vmin = vo[0], vmax = vo[0];
                    for (size_t i = 0u; i < (size_t)B * C; i++) {
                        if (vo[i] < vmin) vmin = vo[i];
                        if (vo[i] > vmax) vmax = vo[i];
                    }
                    info->min_voltage = vmin;
                    info->max_voltage = vmax;
                }
                return BM_OK;
            }

            hines_sc_b sb;
            if (!hines_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                    (uint32_t)g_items, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            hines_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, (uint32_t)g_items,
                              0, par_b, 0u, gax_b, 0u, cm_b, 0u, gl_b, 0u,
                              el_b, 0u, gsyn_b, 0u, esyn_b, 0u, iinj_b, 0u,
                              v0_b, 0u, vo_b, 0u, tr_b, 0u, nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            bm_status cpu_st = BM_OK;
            uint64_t cpu_ns = 0ull;
            if (g_items < B) {
                const uint64_t tc0 = bm_cpu_now_ns();
                cpu_st = bm_neuro_cpu_hines_range(
                    desc, (const int32_t *)par_b.contents,
                    (const float *)gax_b.contents, (const float *)cm_b.contents,
                    (const float *)gl_b.contents, (const float *)el_b.contents,
                    gsyn_b ? (const float *)gsyn_b.contents : NULL,
                    gsyn_b ? (const float *)esyn_b.contents : NULL,
                    iinj_b ? (const float *)iinj_b.contents : NULL,
                    (const float *)v0_b.contents, (uint32_t)g_items, B,
                    (float *)vo_b.contents,
                    tr_b ? (float *)tr_b.contents : NULL, threads);
                cpu_ns = bm_cpu_now_ns() - tc0;
            }
            double gpu_ns = 0.0;
            bm_status gpu_st = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gpu_st = BM_ERR_GPU;
                } else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                if (wait_event_spin(ctx, sig) != BM_OK) {
                    [cb waitUntilCompleted];
                    gpu_st = BM_ERR_GPU;
                } else if (cb.status == MTLCommandBufferStatusError) {
                    gpu_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
            bm_status comb = merge_err(merge_err(gpu_st, flags_status(sf)), cpu_st);
            if (comb == BM_OK) {
                if (g_items == B) {
                    hetero_record_gpu_only(ctx, NEURO_OP_HINES, key, work, wall_ns);
                } else {
                    hetero_record_split(ctx, NEURO_OP_HINES, key, work, g_items,
                                        B, (uint64_t)gpu_ns, cpu_ns, wall_ns,
                                        need_ts);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            if (comb != BM_OK) return comb;

            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = g_items;
                info->cpu_items = B - g_items;
                info->gpu_ns = gpu_ns;
                const float *vo = (const float *)vo_b.contents;
                host_vec_stats(vo, (size_t)B * C, &info->output_rms,
                               &info->output_peak);
                double vmin = vo[0], vmax = vo[0];
                for (size_t i = 0u; i < (size_t)B * C; i++) {
                    if (vo[i] < vmin) vmin = vo[i];
                    if (vo[i] > vmax) vmax = vo[i];
                }
                info->min_voltage = vmin;
                info->max_voltage = vmax;
            }
            return BM_OK;
        }

        // Pure GPU path.
        pthread_mutex_lock(&ctx->lock);
        hines_sc_b sb;
        if (!hines_prep_scratch(ctx->sync_sc, ctx->dev, desc, B, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            (info != NULL && any_priv)
                ? ensure_sh(ctx->sync_sc, ctx->dev, NSC_S_0, 64ull)
                : nil;
        if (info != NULL && any_priv && sum_sc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        hines_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, B, 1, par_b, 0u,
                          gax_b, 0u, cm_b, 0u, gl_b, 0u, el_b, 0u, gsyn_b, 0u,
                          esyn_b, 0u, iinj_b, 0u, v0_b, 0u, vo_b, 0u, tr_b, 0u,
                          sum_sc, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status cst = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
        float sum4[4] = {0, 0, 0, 0};
        if (sum_sc != nil) memcpy(sum4, sum_sc.contents, sizeof sum4);
        pthread_mutex_unlock(&ctx->lock);

        if (cst != BM_OK) return cst;
        bm_status fst = flags_status(sf);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = B;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                const float *vo = (const float *)vo_b.contents;
                host_vec_stats(vo, (size_t)B * C, &info->output_rms,
                               &info->output_peak);
                double vmin = vo[0], vmax = vo[0];
                for (size_t i = 0u; i < (size_t)B * C; i++) {
                    if (vo[i] < vmin) vmin = vo[i];
                    if (vo[i] > vmax) vmax = vo[i];
                }
                info->min_voltage = vmin;
                info->max_voltage = vmax;
            } else {
                info->output_rms = (double)sum4[0];
                info->output_peak = (double)sum4[1];
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Pair-Based STDP & Tsodyks-Markram Synaptic Plasticity
// ---------------------------------------------------------------------------

typedef struct stdp_sc_b {
    id<MTLBuffer> st_buf, dummy, xhist, yhist, pm32, qm32;
} stdp_sc_b;

static int stdp_prep_scratch(BmNeuroScratch *sc, id<MTLDevice> dev,
                             const bm_neuro_stdp_desc *desc, int shared_traces,
                             stdp_sc_b *out)
{
    uint64_t tot = 0ull;
    const uint64_t hist_b =
        (uint64_t)desc->n_steps * (uint64_t)desc->n_neurons * 4ull;
    const uint64_t m32_b =
        desc->n_steps <= 32u ? (uint64_t)desc->n_neurons * 4ull : 64ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, hist_b) || !scratch_add(&tot, hist_b) ||
        !scratch_add(&tot, m32_b) || !scratch_add(&tot, m32_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, NSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, NSC_S_DUMMY, 64ull);
    if (shared_traces) {
        out->xhist = ensure_sh(sc, dev, NSC_S_0, hist_b);
        out->yhist = ensure_sh(sc, dev, NSC_S_1, hist_b);
        out->pm32 = ensure_sh(sc, dev, NSC_S_2, m32_b);
        out->qm32 = ensure_sh(sc, dev, NSC_S_3, m32_b);
    } else {
        out->xhist = ensure_priv(sc, dev, NSC_P_0, hist_b);
        out->yhist = ensure_priv(sc, dev, NSC_P_1, hist_b);
        out->pm32 = ensure_priv(sc, dev, NSC_P_2, m32_b);
        out->qm32 = ensure_priv(sc, dev, NSC_P_3, m32_b);
    }
    return out->st_buf != nil && out->dummy != nil && out->xhist != nil &&
           out->yhist != nil && out->pm32 != nil && out->qm32 != nil;
}

static void stdp_encode_core(
    id<MTLComputeCommandEncoder> enc, neuro_gpu_cache *c, const stdp_sc_b *sb,
    const bm_neuro_stdp_desc *desc, uint32_t e_lo, uint32_t e_hi, int do_val,
    int do_traces, id<MTLBuffer> rp_b, size_t rp_o, id<MTLBuffer> ci_b,
    size_t ci_o, id<MTLBuffer> wi_b, size_t wi_o, id<MTLBuffer> ui_b,
    size_t ui_o, id<MTLBuffer> xi_b, size_t xi_o, id<MTLBuffer> pre_b,
    size_t pre_o, id<MTLBuffer> post_b, size_t post_o, id<MTLBuffer> xpi_b,
    size_t xpi_o, id<MTLBuffer> ypi_b, size_t ypi_o, id<MTLBuffer> wo_b,
    size_t wo_o, id<MTLBuffer> uo_b, size_t uo_o, id<MTLBuffer> xo_b,
    size_t xo_o, id<MTLBuffer> xpo_b, size_t xpo_o, id<MTLBuffer> ypo_b,
    size_t ypo_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t N = desc->n_neurons;
    const uint32_t E = desc->n_synapses;
    const uint32_t T = desc->n_steps;
    const int do_tm = (desc->flags & BM_NEURO_STDP_TM) != 0u;
    const int has_fac = do_tm && (desc->tm_tau_fac > 0.0f);
    uint32_t mask = 0u;
    if (do_tm) mask |= 1u;
    if (has_fac) mask |= 2u;
    if (T <= 32u) mask |= 4u;

    neuro_stdp_p p;
    memset(&p, 0, sizeof p);
    p.n_neurons = N;
    p.n_synapses = E;
    p.n_steps = T;
    p.words = (N + 31u) >> 5u;
    p.e_lo = e_lo;
    p.e_hi = e_hi;
    p.mask = mask;
    p.dp = expf(-desc->dt / desc->tau_plus);
    p.dm = expf(-desc->dt / desc->tau_minus);
    p.a_plus = desc->a_plus;
    p.a_minus = desc->a_minus;
    p.w_min = desc->w_min;
    p.w_max = desc->w_max;
    p.u0 = desc->tm_u0;
    p.d_rec = do_tm ? expf(-desc->dt / desc->tm_tau_rec) : 1.0f;
    p.d_fac = has_fac ? expf(-desc->dt / desc->tm_tau_fac) : 0.0f;
    p.d_rec_all = do_tm ? expf(-(float)T * desc->dt / desc->tm_tau_rec) : 1.0f;
    p.d_fac_all = has_fac ? expf(-(float)T * desc->dt / desc->tm_tau_fac) : 0.0f;

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    if (do_val) {
        const uint32_t mx = N > E ? N : E;
        uint32_t tg = div_up_u32(mx, NEURO_TG);
        if (tg > 65536u) tg = 65536u;
        [enc setComputePipelineState:c->pso[K_VAL_STDP]];
        [enc setBuffer:rp_b offset:rp_o atIndex:0];
        [enc setBuffer:ci_b offset:ci_o atIndex:1];
        [enc setBuffer:wi_b offset:wi_o atIndex:2];
        [enc setBuffer:(do_tm ? ui_b : sb->dummy) offset:(do_tm ? ui_o : 0u) atIndex:3];
        [enc setBuffer:(do_tm ? xi_b : sb->dummy) offset:(do_tm ? xi_o : 0u) atIndex:4];
        [enc setBuffer:xpi_b offset:xpi_o atIndex:5];
        [enc setBuffer:ypi_b offset:ypi_o atIndex:6];
        [enc setBuffer:sb->st_buf offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    if (do_traces) {
        [enc setComputePipelineState:c->pso[K_STDP_TRACES]];
        [enc setBuffer:pre_b offset:pre_o atIndex:0];
        [enc setBuffer:post_b offset:post_o atIndex:1];
        [enc setBuffer:xpi_b offset:xpi_o atIndex:2];
        [enc setBuffer:ypi_b offset:ypi_o atIndex:3];
        [enc setBuffer:xpo_b offset:xpo_o atIndex:4];
        [enc setBuffer:ypo_b offset:ypo_o atIndex:5];
        [enc setBuffer:sb->xhist offset:0u atIndex:6];
        [enc setBuffer:sb->yhist offset:0u atIndex:7];
        [enc setBuffer:sb->pm32 offset:0u atIndex:8];
        [enc setBuffer:sb->qm32 offset:0u atIndex:9];
        [enc setBuffer:sb->st_buf offset:0u atIndex:10];
        [enc setBytes:&p length:sizeof p atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(N, NEURO_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    const uint32_t span = e_hi - e_lo;
    if (span > 0u) {
        [enc setComputePipelineState:c->pso[K_STDP_EDGES]];
        [enc setBuffer:rp_b offset:rp_o atIndex:0];
        [enc setBuffer:ci_b offset:ci_o atIndex:1];
        [enc setBuffer:wi_b offset:wi_o atIndex:2];
        [enc setBuffer:(do_tm ? ui_b : sb->dummy) offset:(do_tm ? ui_o : 0u) atIndex:3];
        [enc setBuffer:(do_tm ? xi_b : sb->dummy) offset:(do_tm ? xi_o : 0u) atIndex:4];
        [enc setBuffer:pre_b offset:pre_o atIndex:5];
        [enc setBuffer:post_b offset:post_o atIndex:6];
        [enc setBuffer:sb->xhist offset:0u atIndex:7];
        [enc setBuffer:sb->yhist offset:0u atIndex:8];
        [enc setBuffer:sb->pm32 offset:0u atIndex:9];
        [enc setBuffer:sb->qm32 offset:0u atIndex:10];
        [enc setBuffer:wo_b offset:wo_o atIndex:11];
        [enc setBuffer:(do_tm ? uo_b : sb->dummy) offset:(do_tm ? uo_o : 0u) atIndex:12];
        [enc setBuffer:(do_tm ? xo_b : sb->dummy) offset:(do_tm ? xo_o : 0u) atIndex:13];
        [enc setBuffer:sb->st_buf offset:0u atIndex:14];
        [enc setBytes:&p length:sizeof p atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(span, NEURO_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        neuro_sum_p sp = {E, N, 0u, 0u};
        enc_summary(enc, c, sb->dummy, wo_b, wo_o, xpo_b, xpo_o, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

static int stdp_check_bufs(
    id<MTLDevice> dev, const bm_neuro_stdp_desc *desc, id<MTLBuffer> rp_b,
    size_t rp_o, id<MTLBuffer> ci_b, size_t ci_o, id<MTLBuffer> wi_b,
    size_t wi_o, id<MTLBuffer> ui_b, size_t ui_o, id<MTLBuffer> xi_b,
    size_t xi_o, id<MTLBuffer> pre_b, size_t pre_o, id<MTLBuffer> post_b,
    size_t post_o, id<MTLBuffer> xpi_b, size_t xpi_o, id<MTLBuffer> ypi_b,
    size_t ypi_o, id<MTLBuffer> wo_b, size_t wo_o, id<MTLBuffer> uo_b,
    size_t uo_o, id<MTLBuffer> xo_b, size_t xo_o, id<MTLBuffer> xpo_b,
    size_t xpo_o, id<MTLBuffer> ypo_b, size_t ypo_o, id<MTLBuffer> sum_b,
    size_t sum_o, int *any_priv_out)
{
    const int do_tm = (desc->flags & BM_NEURO_STDP_TM) != 0u;
    const uint64_t n4 = (uint64_t)desc->n_neurons * 4ull;
    const uint64_t rp4 = (uint64_t)(desc->n_neurons + 1u) * 4ull;
    const uint64_t e4 = (uint64_t)desc->n_synapses * 4ull;
    const uint64_t words = ((uint64_t)desc->n_neurons + 31ull) >> 5u;
    const uint64_t sp4 = (uint64_t)desc->n_steps * words * 4ull;

    if (!check_range(rp_b, dev, rp_o, rp4) ||
        !check_range(ci_b, dev, ci_o, e4) ||
        !check_range(wi_b, dev, wi_o, e4) ||
        !check_range(pre_b, dev, pre_o, sp4) ||
        !check_range(post_b, dev, post_o, sp4) ||
        !check_range(xpi_b, dev, xpi_o, n4) ||
        !check_range(ypi_b, dev, ypi_o, n4) ||
        !check_range(wo_b, dev, wo_o, e4) ||
        !check_range(xpo_b, dev, xpo_o, n4) ||
        !check_range(ypo_b, dev, ypo_o, n4)) {
        return 0;
    }
    if (do_tm) {
        if (!check_range(ui_b, dev, ui_o, e4) ||
            !check_range(xi_b, dev, xi_o, e4) ||
            !check_range(uo_b, dev, uo_o, e4) ||
            !check_range(xo_b, dev, xo_o, e4)) {
            return 0;
        }
    }
    if (sum_b != nil && !check_range(sum_b, dev, sum_o, 16ull)) return 0;

    const neuro_mtl_range outs[6] = {
        {wo_b, wo_o, e4},
        {do_tm ? uo_b : nil, do_tm ? uo_o : 0u, do_tm ? e4 : 0ull},
        {do_tm ? xo_b : nil, do_tm ? xo_o : 0u, do_tm ? e4 : 0ull},
        {xpo_b, xpo_o, n4},
        {ypo_b, ypo_o, n4},
        {sum_b, sum_o, sum_b != nil ? 16ull : 0ull},
    };
    const neuro_mtl_range ins[9] = {
        {rp_b, rp_o, rp4},
        {ci_b, ci_o, e4},
        {wi_b, wi_o, e4},
        {do_tm ? ui_b : nil, do_tm ? ui_o : 0u, do_tm ? e4 : 0ull},
        {do_tm ? xi_b : nil, do_tm ? xi_o : 0u, do_tm ? e4 : 0ull},
        {pre_b, pre_o, sp4},
        {post_b, post_o, sp4},
        {xpi_b, xpi_o, n4},
        {ypi_b, ypi_o, n4},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 9u)) return 0;

    if (any_priv_out != NULL) {
        int ap = is_private_buf(rp_b) || is_private_buf(ci_b) ||
                 is_private_buf(wi_b) || is_private_buf(pre_b) ||
                 is_private_buf(post_b) || is_private_buf(xpi_b) ||
                 is_private_buf(ypi_b) || is_private_buf(wo_b) ||
                 is_private_buf(xpo_b) || is_private_buf(ypo_b) ||
                 is_private_buf(sum_b);
        if (do_tm) {
            ap = ap || is_private_buf(ui_b) || is_private_buf(xi_b) ||
                 is_private_buf(uo_b) || is_private_buf(xo_b);
        }
        *any_priv_out = ap;
    }
    return 1;
}

bm_status bm_gpu_neuro_stdp_f32_encode(
    bm_gpu_neuro *ctx, void *cb_ptr, const bm_neuro_stdp_desc *desc,
    void *rp_ptr, size_t rp_off, void *ci_ptr, size_t ci_off, void *wi_ptr,
    size_t wi_off, void *ui_ptr, size_t ui_off, void *xi_ptr, size_t xi_off,
    void *pre_ptr, size_t pre_off, void *post_ptr, size_t post_off,
    void *xpi_ptr, size_t xpi_off, void *ypi_ptr, size_t ypi_off, void *wo_ptr,
    size_t wo_off, void *uo_ptr, size_t uo_off, void *xo_ptr, size_t xo_off,
    void *xpo_ptr, size_t xpo_off, void *ypo_ptr, size_t ypo_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_stdp_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> rp_b = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> wi_b = (__bridge id<MTLBuffer>)wi_ptr;
        id<MTLBuffer> ui_b = (__bridge id<MTLBuffer>)ui_ptr;
        id<MTLBuffer> xi_b = (__bridge id<MTLBuffer>)xi_ptr;
        id<MTLBuffer> pre_b = (__bridge id<MTLBuffer>)pre_ptr;
        id<MTLBuffer> post_b = (__bridge id<MTLBuffer>)post_ptr;
        id<MTLBuffer> xpi_b = (__bridge id<MTLBuffer>)xpi_ptr;
        id<MTLBuffer> ypi_b = (__bridge id<MTLBuffer>)ypi_ptr;
        id<MTLBuffer> wo_b = (__bridge id<MTLBuffer>)wo_ptr;
        id<MTLBuffer> uo_b = (__bridge id<MTLBuffer>)uo_ptr;
        id<MTLBuffer> xo_b = (__bridge id<MTLBuffer>)xo_ptr;
        id<MTLBuffer> xpo_b = (__bridge id<MTLBuffer>)xpo_ptr;
        id<MTLBuffer> ypo_b = (__bridge id<MTLBuffer>)ypo_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        if (!stdp_check_bufs(ctx->dev, desc, rp_b, rp_off, ci_b, ci_off, wi_b,
                             wi_off, ui_b, ui_off, xi_b, xi_off, pre_b, pre_off,
                             post_b, post_off, xpi_b, xpi_off, ypi_b, ypi_off,
                             wo_b, wo_off, uo_b, uo_off, xo_b, xo_off, xpo_b,
                             xpo_off, ypo_b, ypo_off, sum_b, sum_off, NULL)) {
            return BM_ERR_ARG;
        }
        BmNeuroScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        stdp_sc_b sb;
        if (!stdp_prep_scratch(sc, ctx->dev, desc, 0, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        stdp_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_synapses, 1, 1,
                         rp_b, rp_off, ci_b, ci_off, wi_b, wi_off, ui_b, ui_off,
                         xi_b, xi_off, pre_b, pre_off, post_b, post_off, xpi_b,
                         xpi_off, ypi_b, ypi_off, wo_b, wo_off, uo_b, uo_off,
                         xo_b, xo_off, xpo_b, xpo_off, ypo_b, ypo_off, sum_b,
                         sum_off);
        [enc endEncoding];
        sc.doneSig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_neuro_stdp_f32(
    bm_gpu_neuro *ctx, const bm_neuro_stdp_desc *desc, void *rp_ptr,
    void *ci_ptr, void *wi_ptr, void *ui_ptr, void *xi_ptr, void *pre_ptr,
    void *post_ptr, void *xpi_ptr, void *ypi_ptr, void *wo_ptr, void *uo_ptr,
    void *xo_ptr, void *xpo_ptr, void *ypo_ptr, const bm_neuro_params *params,
    bm_neuro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_stdp_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> rp_b = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> wi_b = (__bridge id<MTLBuffer>)wi_ptr;
        id<MTLBuffer> ui_b = (__bridge id<MTLBuffer>)ui_ptr;
        id<MTLBuffer> xi_b = (__bridge id<MTLBuffer>)xi_ptr;
        id<MTLBuffer> pre_b = (__bridge id<MTLBuffer>)pre_ptr;
        id<MTLBuffer> post_b = (__bridge id<MTLBuffer>)post_ptr;
        id<MTLBuffer> xpi_b = (__bridge id<MTLBuffer>)xpi_ptr;
        id<MTLBuffer> ypi_b = (__bridge id<MTLBuffer>)ypi_ptr;
        id<MTLBuffer> wo_b = (__bridge id<MTLBuffer>)wo_ptr;
        id<MTLBuffer> uo_b = (__bridge id<MTLBuffer>)uo_ptr;
        id<MTLBuffer> xo_b = (__bridge id<MTLBuffer>)xo_ptr;
        id<MTLBuffer> xpo_b = (__bridge id<MTLBuffer>)xpo_ptr;
        id<MTLBuffer> ypo_b = (__bridge id<MTLBuffer>)ypo_ptr;

        int any_priv = 0;
        if (!stdp_check_bufs(ctx->dev, desc, rp_b, 0u, ci_b, 0u, wi_b, 0u, ui_b,
                             0u, xi_b, 0u, pre_b, 0u, post_b, 0u, xpi_b, 0u,
                             ypi_b, 0u, wo_b, 0u, uo_b, 0u, xo_b, 0u, xpo_b, 0u,
                             ypo_b, 0u, nil, 0u, &any_priv)) {
            return BM_ERR_ARG;
        }
        if (any_priv && (ctx->mode == BM_NEURO_CPU || ctx->mode == BM_NEURO_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t N = desc->n_neurons, E = desc->n_synapses;
        const uint32_t T = desc->n_steps;
        const int do_tm = (desc->flags & BM_NEURO_STDP_TM) != 0u;
        bm_neuro_mode eff = ctx->mode;
        if (eff == BM_NEURO_AUTO) {
            eff = (!any_priv && E < 65536u) ? BM_NEURO_CPU : BM_NEURO_GPU;
        }
        if (eff == BM_NEURO_CPU) {
            return bm_cpu_neuro_stdp_f32(
                desc, (const uint32_t *)rp_b.contents,
                (const uint32_t *)ci_b.contents, (const float *)wi_b.contents,
                do_tm ? (const float *)ui_b.contents : NULL,
                do_tm ? (const float *)xi_b.contents : NULL,
                (const uint32_t *)pre_b.contents,
                (const uint32_t *)post_b.contents,
                (const float *)xpi_b.contents, (const float *)ypi_b.contents,
                (float *)wo_b.contents, do_tm ? (float *)uo_b.contents : NULL,
                do_tm ? (float *)xo_b.contents : NULL, (float *)xpo_b.contents,
                (float *)ypo_b.contents, params, info);
        }

        const uint32_t threads = resolve_threads(params, (uint64_t)E * 28ull);
        if (eff == BM_NEURO_HETERO) {
            st = bm_neuro_validate_stdp(
                desc, (const uint32_t *)rp_b.contents,
                (const uint32_t *)ci_b.contents, (const float *)wi_b.contents,
                do_tm ? (const float *)ui_b.contents : NULL,
                do_tm ? (const float *)xi_b.contents : NULL,
                (const float *)xpi_b.contents, (const float *)ypi_b.contents,
                threads);
            if (st != BM_OK) return st;

            const uint64_t key =
                mix_key(N, E, T,
                        ((uint64_t)desc->flags << 4) | (info != NULL ? 1ull : 0ull));
            const double work = (double)E * (double)(do_tm ? 2 : 1);

            pthread_mutex_lock(&ctx->lock);
            stdp_sc_b sb;
            if (!stdp_prep_scratch(ctx->sync_sc, ctx->dev, desc, 1, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status tst = bm_neuro_stdp_build_traces_cpu(
                desc, (const uint32_t *)pre_b.contents,
                (const uint32_t *)post_b.contents,
                (const float *)xpi_b.contents, (const float *)ypi_b.contents,
                (float *)xpo_b.contents, (float *)ypo_b.contents,
                (float *)sb.xhist.contents, (float *)sb.yhist.contents,
                T <= 32u ? (uint32_t *)sb.pm32.contents : NULL,
                T <= 32u ? (uint32_t *)sb.qm32.contents : NULL, threads);
            if (tst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return tst;
            }

            double frac = 0.0;
            const int path = hetero_select_path(ctx, NEURO_OP_STDP, key, &frac);
            const uint64_t g_items =
                path == 0 ? choose_gpu_items(E, frac, 32ull)
                          : (path == 2 ? (uint64_t)E : 0ull);
            const int need_ts =
                (info != NULL) ||
                (path == 0 && g_items > 0ull &&
                 hetero_want_cal_wait(ctx, NEURO_OP_STDP, key));

            if (g_items == 0ull) {
                const uint64_t t0 = bm_cpu_now_ns();
                bm_status cst = bm_neuro_cpu_stdp_edge_range(
                    desc, (const uint32_t *)rp_b.contents,
                    (const uint32_t *)ci_b.contents,
                    (const float *)wi_b.contents,
                    do_tm ? (const float *)ui_b.contents : NULL,
                    do_tm ? (const float *)xi_b.contents : NULL,
                    (const uint32_t *)pre_b.contents,
                    (const uint32_t *)post_b.contents,
                    (const float *)sb.xhist.contents,
                    (const float *)sb.yhist.contents,
                    T <= 32u ? (const uint32_t *)sb.pm32.contents : NULL,
                    T <= 32u ? (const uint32_t *)sb.qm32.contents : NULL, 0u, E,
                    (float *)wo_b.contents,
                    do_tm ? (float *)uo_b.contents : NULL,
                    do_tm ? (float *)xo_b.contents : NULL, threads);
                const uint64_t t1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, NEURO_OP_STDP, key, work,
                                           t1 - t0);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = E;
                    const float *wo = (const float *)wo_b.contents;
                    host_vec_stats(wo, E, &info->output_rms, &info->output_peak);
                    double sw = 0.0;
                    for (uint32_t e = 0u; e < E; e++) sw += (double)wo[e];
                    info->mean_weight = sw / (double)E;
                }
                return BM_OK;
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            stdp_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, (uint32_t)g_items,
                             0, 0, rp_b, 0u, ci_b, 0u, wi_b, 0u, ui_b, 0u,
                             xi_b, 0u, pre_b, 0u, post_b, 0u, xpi_b, 0u, ypi_b,
                             0u, wo_b, 0u, uo_b, 0u, xo_b, 0u, xpo_b, 0u, ypo_b,
                             0u, nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            bm_status cpu_st = BM_OK;
            uint64_t cpu_ns = 0ull;
            if (g_items < E) {
                const uint64_t tc0 = bm_cpu_now_ns();
                cpu_st = bm_neuro_cpu_stdp_edge_range(
                    desc, (const uint32_t *)rp_b.contents,
                    (const uint32_t *)ci_b.contents,
                    (const float *)wi_b.contents,
                    do_tm ? (const float *)ui_b.contents : NULL,
                    do_tm ? (const float *)xi_b.contents : NULL,
                    (const uint32_t *)pre_b.contents,
                    (const uint32_t *)post_b.contents,
                    (const float *)sb.xhist.contents,
                    (const float *)sb.yhist.contents,
                    T <= 32u ? (const uint32_t *)sb.pm32.contents : NULL,
                    T <= 32u ? (const uint32_t *)sb.qm32.contents : NULL,
                    (uint32_t)g_items, E, (float *)wo_b.contents,
                    do_tm ? (float *)uo_b.contents : NULL,
                    do_tm ? (float *)xo_b.contents : NULL, threads);
                cpu_ns = bm_cpu_now_ns() - tc0;
            }
            double gpu_ns = 0.0;
            bm_status gpu_st = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gpu_st = BM_ERR_GPU;
                } else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                if (wait_event_spin(ctx, sig) != BM_OK) {
                    [cb waitUntilCompleted];
                    gpu_st = BM_ERR_GPU;
                } else if (cb.status == MTLCommandBufferStatusError) {
                    gpu_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
            bm_status comb = merge_err(merge_err(gpu_st, flags_status(sf)), cpu_st);
            if (comb == BM_OK) {
                if (g_items == E) {
                    hetero_record_gpu_only(ctx, NEURO_OP_STDP, key, work, wall_ns);
                } else {
                    hetero_record_split(ctx, NEURO_OP_STDP, key, work, g_items,
                                        E, (uint64_t)gpu_ns, cpu_ns, wall_ns,
                                        need_ts);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            if (comb != BM_OK) return comb;

            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = g_items;
                info->cpu_items = E - g_items;
                info->gpu_ns = gpu_ns;
                const float *wo = (const float *)wo_b.contents;
                host_vec_stats(wo, E, &info->output_rms, &info->output_peak);
                double sw = 0.0;
                for (uint32_t e = 0u; e < E; e++) sw += (double)wo[e];
                info->mean_weight = sw / (double)E;
            }
            return BM_OK;
        }

        // Pure GPU path.
        pthread_mutex_lock(&ctx->lock);
        stdp_sc_b sb;
        if (!stdp_prep_scratch(ctx->sync_sc, ctx->dev, desc, 0, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            (info != NULL && any_priv)
                ? ensure_sh(ctx->sync_sc, ctx->dev, NSC_S_0, 64ull)
                : nil;
        if (info != NULL && any_priv && sum_sc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        stdp_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, E, 1, 1, rp_b, 0u,
                         ci_b, 0u, wi_b, 0u, ui_b, 0u, xi_b, 0u, pre_b, 0u,
                         post_b, 0u, xpi_b, 0u, ypi_b, 0u, wo_b, 0u, uo_b, 0u,
                         xo_b, 0u, xpo_b, 0u, ypo_b, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status cst = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
        float sum4[4] = {0, 0, 0, 0};
        if (sum_sc != nil) memcpy(sum4, sum_sc.contents, sizeof sum4);
        pthread_mutex_unlock(&ctx->lock);

        if (cst != BM_OK) return cst;
        bm_status fst = flags_status(sf);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = E;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                const float *wo = (const float *)wo_b.contents;
                host_vec_stats(wo, E, &info->output_rms, &info->output_peak);
                double sw = 0.0;
                for (uint32_t e = 0u; e < E; e++) sw += (double)wo[e];
                info->mean_weight = sw / (double)E;
            } else {
                info->output_rms = (double)sum4[0];
                info->output_peak = (double)sum4[1];
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 4: Multi-Channel Neural Probe Spike Template Matching
// ---------------------------------------------------------------------------

typedef struct sm_sc_b {
    id<MTLBuffer> st_buf, dummy, norms, pack, x_tc, best_sc, best_k, is_pk, blk_cnt, blk_off;
} sm_sc_b;

static int sm_prep_scratch(BmNeuroScratch *sc, id<MTLDevice> dev,
                           const bm_neuro_spike_match_desc *desc, uint32_t span,
                           int need_nms, int shared_norms, sm_sc_b *out)
{
    uint64_t tot = 0ull;
    const uint32_t t_out = desc->n_samples - desc->width + 1u;
    const uint32_t k_pad = (desc->n_templates + 63u) & ~63u;
    const uint32_t c_pad = (desc->n_channels + 15u) & ~15u;
    const uint64_t norm_b = (uint64_t)desc->n_templates * 4ull;
    const uint64_t pack_b = (uint64_t)c_pad * desc->width * k_pad * 4ull;
    const uint64_t xtc_b =
        span > 0u ? (uint64_t)(span + desc->width - 1u) * desc->n_channels * 4ull : 64ull;
    const uint64_t to4 = need_nms ? (uint64_t)t_out * 4ull : 64ull;
    const uint64_t nb4 = need_nms ? (uint64_t)div_up_u32(t_out, NEURO_TG) * 4ull : 64ull;

    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, norm_b) || !scratch_add(&tot, pack_b) ||
        !scratch_add(&tot, xtc_b) || !scratch_add(&tot, to4) ||
        !scratch_add(&tot, to4) || !scratch_add(&tot, to4) ||
        !scratch_add(&tot, nb4) || !scratch_add(&tot, nb4)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, NSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, NSC_S_DUMMY, 64ull);
    out->norms = shared_norms ? ensure_sh(sc, dev, NSC_S_0, norm_b)
                              : ensure_priv(sc, dev, NSC_P_0, norm_b);
    out->pack = ensure_priv(sc, dev, NSC_P_1, pack_b);
    out->x_tc = ensure_priv(sc, dev, NSC_P_7, xtc_b);
    out->best_sc = ensure_priv(sc, dev, NSC_P_2, to4);
    out->best_k = ensure_priv(sc, dev, NSC_P_3, to4);
    out->is_pk = ensure_priv(sc, dev, NSC_P_4, to4);
    out->blk_cnt = ensure_priv(sc, dev, NSC_P_5, nb4);
    out->blk_off = ensure_priv(sc, dev, NSC_P_6, nb4);
    return out->st_buf != nil && out->dummy != nil && out->norms != nil &&
           out->pack != nil && out->x_tc != nil && out->best_sc != nil &&
           out->best_k != nil && out->is_pk != nil && out->blk_cnt != nil &&
           out->blk_off != nil;
}

static void sm_encode_core(
    id<MTLComputeCommandEncoder> enc, neuro_gpu_cache *c, const sm_sc_b *sb,
    const bm_neuro_spike_match_desc *desc, uint32_t t_lo, uint32_t t_hi,
    int do_val, int do_norms, int do_nms, id<MTLBuffer> rec_b, size_t rec_o,
    id<MTLBuffer> tpl_b, size_t tpl_o, id<MTLBuffer> sc_b, size_t sc_o,
    id<MTLBuffer> spc_b, size_t spc_o, id<MTLBuffer> spt_b, size_t spt_o,
    id<MTLBuffer> spk_b, size_t spk_o, id<MTLBuffer> spa_b, size_t spa_o,
    id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t C = desc->n_channels, T = desc->n_samples;
    const uint32_t K = desc->n_templates, W = desc->width;
    const uint32_t t_out = T - W + 1u;
    const int do_norm = (desc->flags & BM_NEURO_MATCH_NORMALIZE) != 0u;
    neuro_sm_p p;
    memset(&p, 0, sizeof p);
    p.C = C;
    p.T = T;
    p.K = K;
    p.W = W;
    p.t_out = t_out;
    p.t_lo = t_lo;
    p.t_hi = t_hi;
    p.nms_radius = desc->nms_radius;
    p.max_spikes = desc->max_spikes;
    p.mask = (do_norm ? 1u : 0u) | (spc_b != nil ? 2u : 0u) |
             (((sc_o & 15u) == 0u) ? 4u : 0u);
    p.threshold = desc->threshold;

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    if (do_val) {
        const uint64_t mx =
            (uint64_t)C * T > (uint64_t)K * C * W ? (uint64_t)C * T : (uint64_t)K * C * W;
        uint32_t tg = div_up_u32(mx > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)mx, NEURO_TG);
        if (tg > 65536u) tg = 65536u;
        [enc setComputePipelineState:c->pso[K_VAL_SM]];
        [enc setBuffer:rec_b offset:rec_o atIndex:0];
        [enc setBuffer:tpl_b offset:tpl_o atIndex:1];
        [enc setBuffer:sb->st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    if (do_norms) {
        [enc setComputePipelineState:c->pso[K_SM_NORMS]];
        [enc setBuffer:tpl_b offset:tpl_o atIndex:0];
        [enc setBuffer:sb->norms offset:0u atIndex:1];
        [enc setBuffer:sb->st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(K, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    const uint32_t k_pad = (K + 63u) & ~63u;
    const uint32_t c_pad = (C + 15u) & ~15u;
    [enc setComputePipelineState:c->pso[K_SM_PACK_TPL]];
    [enc setBuffer:tpl_b offset:tpl_o atIndex:0];
    [enc setBuffer:sb->norms offset:0u atIndex:1];
    [enc setBuffer:sb->pack offset:0u atIndex:2];
    [enc setBuffer:sb->st_buf offset:0u atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreads:MTLSizeMake(k_pad, W, c_pad)
        threadsPerThreadgroup:MTLSizeMake(16u, 4u, 4u)];

    const uint32_t span = t_hi - t_lo;
    if (span > 0u) {
        const uint32_t win_len = span + W - 1u;
        [enc setComputePipelineState:c->pso[K_SM_TRANS_X]];
        [enc setBuffer:rec_b offset:rec_o atIndex:0];
        [enc setBuffer:sb->x_tc offset:0u atIndex:1];
        [enc setBuffer:sb->st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(win_len, 32u),
                                              div_up_u32(C, 32u), 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];

        [enc setComputePipelineState:c->pso[K_SM_MMA]];
        [enc setBuffer:sb->x_tc offset:0u atIndex:0];
        [enc setBuffer:sb->pack offset:0u atIndex:1];
        [enc setBuffer:sb->norms offset:0u atIndex:2];
        [enc setBuffer:sc_b offset:sc_o atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(K, 64u),
                                              div_up_u32(span, 64u), 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    if (do_nms && spc_b != nil) {
        const uint32_t n_blk = div_up_u32(t_out, NEURO_TG);
        [enc setComputePipelineState:c->pso[K_SM_ARGMAX]];
        [enc setBuffer:sc_b offset:sc_o atIndex:0];
        [enc setBuffer:sb->best_sc offset:0u atIndex:1];
        [enc setBuffer:sb->best_k offset:0u atIndex:2];
        [enc setBuffer:sb->st_buf offset:0u atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_SM_NMS_MARK]];
        [enc setBuffer:sb->best_sc offset:0u atIndex:0];
        [enc setBuffer:sb->is_pk offset:0u atIndex:1];
        [enc setBuffer:sb->blk_cnt offset:0u atIndex:2];
        [enc setBuffer:sb->st_buf offset:0u atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_SM_NMS_PREFIX]];
        [enc setBuffer:sb->blk_cnt offset:0u atIndex:0];
        [enc setBuffer:sb->blk_off offset:0u atIndex:1];
        [enc setBuffer:spc_b offset:spc_o atIndex:2];
        [enc setBuffer:sb->st_buf offset:0u atIndex:3];
        [enc setBytes:&n_blk length:sizeof n_blk atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        if (desc->max_spikes > 0u) {
            [enc setComputePipelineState:c->pso[K_SM_NMS_COMPACT]];
            [enc setBuffer:sb->best_sc offset:0u atIndex:0];
            [enc setBuffer:sb->best_k offset:0u atIndex:1];
            [enc setBuffer:sb->norms offset:0u atIndex:2];
            [enc setBuffer:sb->is_pk offset:0u atIndex:3];
            [enc setBuffer:sb->blk_off offset:0u atIndex:4];
            [enc setBuffer:spt_b offset:spt_o atIndex:5];
            [enc setBuffer:spk_b offset:spk_o atIndex:6];
            [enc setBuffer:spa_b offset:spa_o atIndex:7];
            [enc setBuffer:sb->st_buf offset:0u atIndex:8];
            [enc setBytes:&p length:sizeof p atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
        }
    }

    if (sum_b != nil) {
        neuro_sum_p sp = {t_out * K, spc_b ? 1u : (t_out * K),
                          spc_b ? 1u : 0u, 0u};
        enc_summary(enc, c, sb->dummy, sc_b, sc_o, spc_b ? spc_b : sc_b,
                    spc_b ? spc_o : sc_o, sb->st_buf, sum_b, sum_o, sp);
    }
}

static int sm_check_bufs(
    id<MTLDevice> dev, const bm_neuro_spike_match_desc *desc,
    id<MTLBuffer> rec_b, size_t rec_o, id<MTLBuffer> tpl_b, size_t tpl_o,
    id<MTLBuffer> sc_b, size_t sc_o, id<MTLBuffer> spc_b, size_t spc_o,
    id<MTLBuffer> spt_b, size_t spt_o, id<MTLBuffer> spk_b, size_t spk_o,
    id<MTLBuffer> spa_b, size_t spa_o, id<MTLBuffer> sum_b, size_t sum_o,
    int *any_priv_out)
{
    const uint32_t t_out = desc->n_samples - desc->width + 1u;
    const uint64_t rec4 = (uint64_t)desc->n_channels * desc->n_samples * 4ull;
    const uint64_t tpl4 =
        (uint64_t)desc->n_templates * desc->n_channels * desc->width * 4ull;
    const uint64_t sc4 = (uint64_t)t_out * desc->n_templates * 4ull;
    const int want_peaks = (spc_b != nil);
    const int want_arrs = want_peaks && (desc->max_spikes > 0u);
    const uint64_t ms4 = want_arrs ? (uint64_t)desc->max_spikes * 4ull : 0ull;

    if (!check_range(rec_b, dev, rec_o, rec4) ||
        !check_range(tpl_b, dev, tpl_o, tpl4) ||
        !check_range(sc_b, dev, sc_o, sc4)) {
        return 0;
    }
    if (want_peaks && !check_range(spc_b, dev, spc_o, 4ull)) return 0;
    if (want_arrs) {
        if (!check_range(spt_b, dev, spt_o, ms4) ||
            !check_range(spk_b, dev, spk_o, ms4) ||
            !check_range(spa_b, dev, spa_o, ms4)) {
            return 0;
        }
    }
    if (sum_b != nil && !check_range(sum_b, dev, sum_o, 16ull)) return 0;

    const neuro_mtl_range outs[6] = {
        {sc_b, sc_o, sc4},
        {spc_b, spc_o, want_peaks ? 4ull : 0ull},
        {want_arrs ? spt_b : nil, want_arrs ? spt_o : 0u, ms4},
        {want_arrs ? spk_b : nil, want_arrs ? spk_o : 0u, ms4},
        {want_arrs ? spa_b : nil, want_arrs ? spa_o : 0u, ms4},
        {sum_b, sum_o, sum_b != nil ? 16ull : 0ull},
    };
    const neuro_mtl_range ins[2] = {{rec_b, rec_o, rec4}, {tpl_b, tpl_o, tpl4}};
    if (check_mtl_overlaps(outs, 6u, ins, 2u)) return 0;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(rec_b) || is_private_buf(tpl_b) ||
                        is_private_buf(sc_b) || is_private_buf(spc_b) ||
                        (want_arrs && (is_private_buf(spt_b) ||
                                       is_private_buf(spk_b) ||
                                       is_private_buf(spa_b))) ||
                        is_private_buf(sum_b);
    }
    return 1;
}

bm_status bm_gpu_neuro_spike_match_f32_encode(
    bm_gpu_neuro *ctx, void *cb_ptr, const bm_neuro_spike_match_desc *desc,
    void *rec_ptr, size_t rec_off, void *tpl_ptr, size_t tpl_off, void *sc_ptr,
    size_t sc_off, void *spc_ptr, size_t spc_off, void *spt_ptr, size_t spt_off,
    void *spk_ptr, size_t spk_off, void *spa_ptr, size_t spa_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_spike_match_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> rec_b = (__bridge id<MTLBuffer>)rec_ptr;
        id<MTLBuffer> tpl_b = (__bridge id<MTLBuffer>)tpl_ptr;
        id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)sc_ptr;
        id<MTLBuffer> spc_b = (__bridge id<MTLBuffer>)spc_ptr;
        id<MTLBuffer> spt_b = (__bridge id<MTLBuffer>)spt_ptr;
        id<MTLBuffer> spk_b = (__bridge id<MTLBuffer>)spk_ptr;
        id<MTLBuffer> spa_b = (__bridge id<MTLBuffer>)spa_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        if (!sm_check_bufs(ctx->dev, desc, rec_b, rec_off, tpl_b, tpl_off, sc_b,
                           sc_off, spc_b, spc_off, spt_b, spt_off, spk_b,
                           spk_off, spa_b, spa_off, sum_b, sum_off, NULL)) {
            return BM_ERR_ARG;
        }
        BmNeuroScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        sm_sc_b sb;
        const uint32_t t_out = desc->n_samples - desc->width + 1u;
        if (!sm_prep_scratch(sc, ctx->dev, desc, t_out, spc_b != nil, 0, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        sm_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, t_out, 1, 1,
                       spc_b != nil, rec_b, rec_off, tpl_b, tpl_off, sc_b,
                       sc_off, spc_b, spc_off, spt_b, spt_off, spk_b, spk_off,
                       spa_b, spa_off, sum_b, sum_off);
        [enc endEncoding];
        sc.doneSig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_neuro_spike_match_f32(
    bm_gpu_neuro *ctx, const bm_neuro_spike_match_desc *desc, void *rec_ptr,
    void *tpl_ptr, void *sc_ptr, void *spc_ptr, void *spt_ptr, void *spk_ptr,
    void *spa_ptr, const bm_neuro_params *params, bm_neuro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_spike_match_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> rec_b = (__bridge id<MTLBuffer>)rec_ptr;
        id<MTLBuffer> tpl_b = (__bridge id<MTLBuffer>)tpl_ptr;
        id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)sc_ptr;
        id<MTLBuffer> spc_b = (__bridge id<MTLBuffer>)spc_ptr;
        id<MTLBuffer> spt_b = (__bridge id<MTLBuffer>)spt_ptr;
        id<MTLBuffer> spk_b = (__bridge id<MTLBuffer>)spk_ptr;
        id<MTLBuffer> spa_b = (__bridge id<MTLBuffer>)spa_ptr;

        int any_priv = 0;
        if (!sm_check_bufs(ctx->dev, desc, rec_b, 0u, tpl_b, 0u, sc_b, 0u,
                           spc_b, 0u, spt_b, 0u, spk_b, 0u, spa_b, 0u, nil, 0u,
                           &any_priv)) {
            return BM_ERR_ARG;
        }
        if (any_priv && (ctx->mode == BM_NEURO_CPU || ctx->mode == BM_NEURO_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t C = desc->n_channels, T = desc->n_samples;
        const uint32_t K = desc->n_templates, W = desc->width;
        const uint32_t t_out = T - W + 1u;
        const int want_peaks = (spc_b != nil);
        const int want_arrs = want_peaks && (desc->max_spikes > 0u);

        bm_neuro_mode eff = ctx->mode;
        if (eff == BM_NEURO_AUTO) {
            eff = (!any_priv && (uint64_t)t_out * K * C * W < 8000000ull)
                      ? BM_NEURO_CPU
                      : BM_NEURO_GPU;
        }
        if (eff == BM_NEURO_CPU) {
            return bm_cpu_neuro_spike_match_f32(
                desc, (const float *)rec_b.contents,
                (const float *)tpl_b.contents, (float *)sc_b.contents,
                want_peaks ? (uint32_t *)spc_b.contents : NULL,
                want_arrs ? (uint32_t *)spt_b.contents : NULL,
                want_arrs ? (uint32_t *)spk_b.contents : NULL,
                want_arrs ? (float *)spa_b.contents : NULL, params, info);
        }

        const uint32_t threads =
            resolve_threads(params, (uint64_t)t_out * K * C * W * 2ull);
        if (eff == BM_NEURO_HETERO) {
            float norms[BM_NEURO_MAX_TEMPLATES];
            st = bm_neuro_validate_templates_cpu(
                desc, (const float *)tpl_b.contents, norms, threads);
            if (st == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
            if (st != BM_OK) {
                // Preserve strict NONFINITE > RANGE if recording also has NaN/Inf.
                return bm_neuro_validate_spike_match(
                    desc, (const float *)rec_b.contents,
                    (const float *)tpl_b.contents, norms, threads);
            }

            const uint64_t step = align128_step((uint64_t)K * 4ull);
            const uint64_t key = mix_key(
                ((uint64_t)C << 16) | W, T, K,
                ((uint64_t)desc->flags << 4) | (want_peaks ? 2ull : 0ull) |
                    (info != NULL ? 1ull : 0ull));
            const double work = (double)t_out * (double)K * (double)C * (double)W;

            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, NEURO_OP_SMATCH, key, &frac);
            const uint64_t g_items =
                path == 0 ? choose_gpu_items(t_out, frac, step)
                          : (path == 2 ? (uint64_t)t_out : 0ull);
            const int need_ts =
                (info != NULL) ||
                (path == 0 && g_items > 0ull &&
                 hetero_want_cal_wait(ctx, NEURO_OP_SMATCH, key));

            if (g_items == 0ull) {
                const uint64_t t0 = bm_cpu_now_ns();
                bm_status cst = bm_neuro_cpu_spike_match_range(
                    desc, (const float *)rec_b.contents,
                    (const float *)tpl_b.contents, norms, 0u, t_out,
                    (float *)sc_b.contents, threads);
                double max_sc = 0.0;
                if (cst == BM_OK && (want_peaks || info != NULL)) {
                    cst = bm_neuro_spike_match_nms_cpu(
                        desc, (const float *)sc_b.contents, norms,
                        want_peaks ? (uint32_t *)spc_b.contents : NULL,
                        want_arrs ? (uint32_t *)spt_b.contents : NULL,
                        want_arrs ? (uint32_t *)spk_b.contents : NULL,
                        want_arrs ? (float *)spa_b.contents : NULL, &max_sc,
                        threads);
                }
                const uint64_t t1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, NEURO_OP_SMATCH, key, work,
                                           t1 - t0);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = t_out;
                    host_vec_stats((const float *)sc_b.contents,
                                   (size_t)t_out * K, &info->output_rms,
                                   &info->output_peak);
                    info->detected_spikes =
                        want_peaks ? *(const uint32_t *)spc_b.contents : 0u;
                    info->max_score = max_sc;
                }
                return BM_OK;
            }

            const int gpu_all = (g_items == t_out);
            sm_sc_b sb;
            if (!sm_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                 (uint32_t)g_items, gpu_all && want_peaks, 1,
                                 &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            memcpy(sb.norms.contents, norms, (size_t)K * sizeof(float));

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            sm_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, (uint32_t)g_items, 0,
                           0, gpu_all && want_peaks, rec_b, 0u, tpl_b, 0u, sc_b,
                           0u, spc_b, 0u, spt_b, 0u, spk_b, 0u, spa_b, 0u, nil,
                           0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            bm_status cpu_st = BM_OK;
            uint64_t cpu_ns = 0ull;
            if (!gpu_all) {
                const uint64_t tc0 = bm_cpu_now_ns();
                cpu_st = bm_neuro_cpu_spike_match_range(
                    desc, (const float *)rec_b.contents,
                    (const float *)tpl_b.contents, norms, (uint32_t)g_items,
                    t_out, (float *)sc_b.contents, threads);
                cpu_ns = bm_cpu_now_ns() - tc0;
            }
            double gpu_ns = 0.0;
            bm_status gpu_st = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gpu_st = BM_ERR_GPU;
                } else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                if (wait_event_spin(ctx, sig) != BM_OK) {
                    [cb waitUntilCompleted];
                    gpu_st = BM_ERR_GPU;
                } else if (cb.status == MTLCommandBufferStatusError) {
                    gpu_st = BM_ERR_GPU;
                }
            }
            const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
            bm_status comb = merge_err(merge_err(gpu_st, flags_status(sf)), cpu_st);
            double max_sc = 0.0;
            if (comb == BM_OK && ((!gpu_all && want_peaks) || info != NULL)) {
                comb = bm_neuro_spike_match_nms_cpu(
                    desc, (const float *)sc_b.contents, norms,
                    (!gpu_all && want_peaks) ? (uint32_t *)spc_b.contents : NULL,
                    (!gpu_all && want_arrs) ? (uint32_t *)spt_b.contents : NULL,
                    (!gpu_all && want_arrs) ? (uint32_t *)spk_b.contents : NULL,
                    (!gpu_all && want_arrs) ? (float *)spa_b.contents : NULL,
                    &max_sc, threads);
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            if (comb == BM_OK) {
                if (gpu_all) {
                    hetero_record_gpu_only(ctx, NEURO_OP_SMATCH, key, work,
                                           wall_ns);
                } else {
                    hetero_record_split(ctx, NEURO_OP_SMATCH, key, work,
                                        g_items, t_out, (uint64_t)gpu_ns,
                                        cpu_ns, wall_ns, need_ts);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            if (comb != BM_OK) return comb;

            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = g_items;
                info->cpu_items = t_out - g_items;
                info->gpu_ns = gpu_ns;
                host_vec_stats((const float *)sc_b.contents, (size_t)t_out * K,
                               &info->output_rms, &info->output_peak);
                info->detected_spikes =
                    want_peaks ? *(const uint32_t *)spc_b.contents : 0u;
                info->max_score = max_sc;
            }
            return BM_OK;
        }

        // Pure GPU path (handles both Shared and Private buffers).
        pthread_mutex_lock(&ctx->lock);
        sm_sc_b sb;
        if (!sm_prep_scratch(ctx->sync_sc, ctx->dev, desc, t_out, want_peaks, 0,
                             &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            (info != NULL && any_priv)
                ? ensure_sh(ctx->sync_sc, ctx->dev, NSC_S_1, 64ull)
                : nil;
        if (info != NULL && any_priv && sum_sc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        sm_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, t_out, 1, 1, want_peaks,
                       rec_b, 0u, tpl_b, 0u, sc_b, 0u, spc_b, 0u, spt_b, 0u,
                       spk_b, 0u, spa_b, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status cst = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
        float sum4[4] = {0, 0, 0, 0};
        if (sum_sc != nil) memcpy(sum4, sum_sc.contents, sizeof sum4);
        pthread_mutex_unlock(&ctx->lock);

        if (cst != BM_OK) return cst;
        bm_status fst = flags_status(sf);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = t_out;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                const float *sc = (const float *)sc_b.contents;
                host_vec_stats(sc, (size_t)t_out * K, &info->output_rms,
                               &info->output_peak);
                double mx = sc[0];
                for (size_t i = 0u; i < (size_t)t_out * K; i++) {
                    if (sc[i] > mx) mx = sc[i];
                }
                info->max_score = mx;
                info->detected_spikes =
                    want_peaks ? *(const uint32_t *)spc_b.contents : 0u;
            } else {
                info->output_rms = (double)sum4[0];
                info->output_peak = (double)sum4[1];
                info->detected_spikes = want_peaks ? (uint32_t)sum4[2] : 0u;
                info->max_score = want_peaks ? 0.0 : (double)sum4[2];
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 5: EEG/MEG Inverse Source Localization (MNE/dSPM/sLORETA/LCMV)
// ---------------------------------------------------------------------------

typedef struct sloc_sc_b {
    id<MTLBuffer> st_buf, dummy, G, Lc, Rinv, nmat, X, Gpart, denom;
} sloc_sc_b;

static inline uint32_t sloc_gram_splits(const bm_neuro_source_loc_desc *desc)
{
    if (desc->method == BM_NEURO_SOURCE_LCMV || desc->n_dipoles < 2048u) return 1u;
    return desc->n_dipoles >= 8192u ? 16u : 8u;
}

static int sloc_prep_scratch(BmNeuroScratch *sc, id<MTLDevice> dev,
                             const bm_neuro_source_loc_desc *desc,
                             uint32_t d_span, int host_prep, sloc_sc_b *out)
{
    uint64_t tot = 0ull;
    const uint64_t mm4 = (uint64_t)desc->n_sensors * desc->n_sensors * 4ull;
    const uint64_t mb4 = (uint64_t)desc->n_sensors * desc->n_timepoints * 4ull;
    const uint32_t gsp = sloc_gram_splits(desc);
    const uint64_t gp4 = (uint64_t)gsp * mm4;
    const uint64_t d4 = (uint64_t)d_span * 4ull;

    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, mm4) ||
        (!host_prep && !scratch_add(&tot, mm4)) ||
        (!host_prep && !scratch_add(&tot, mm4)) ||
        !scratch_add(&tot, mm4) || !scratch_add(&tot, mb4) ||
        !scratch_add(&tot, gp4) || !scratch_add(&tot, d4)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, NSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, NSC_S_DUMMY, 64ull);
    if (host_prep) {
        out->G = ensure_sh(sc, dev, NSC_S_2, mm4);
        out->Lc = nil;
        out->Rinv = nil;
        out->nmat = ensure_sh(sc, dev, NSC_S_0, mm4);
        out->X = ensure_sh(sc, dev, NSC_S_1, mb4);
    } else {
        out->G = ensure_priv(sc, dev, NSC_P_0, mm4);
        out->Lc = ensure_priv(sc, dev, NSC_P_1, mm4);
        out->Rinv = ensure_priv(sc, dev, NSC_P_2, mm4);
        out->nmat = ensure_priv(sc, dev, NSC_P_3, mm4);
        out->X = ensure_priv(sc, dev, NSC_P_4, mb4);
    }
    out->Gpart = ensure_priv(sc, dev, NSC_P_5, gp4);
    out->denom = ensure_priv(sc, dev, NSC_P_6, d4);
    return out->st_buf != nil && out->dummy != nil && out->G != nil &&
           out->nmat != nil && out->X != nil && out->Gpart != nil &&
           out->denom != nil &&
           (host_prep || (out->Lc != nil && out->Rinv != nil));
}

static void sloc_encode_gram(id<MTLComputeCommandEncoder> enc,
                             neuro_gpu_cache *c, const sloc_sc_b *sb,
                             const bm_neuro_source_loc_desc *desc,
                             id<MTLBuffer> L_b, size_t L_o, id<MTLBuffer> C_b,
                             size_t C_o)
{
    const uint32_t M = desc->n_sensors, D = desc->n_dipoles;
    const uint32_t B = desc->n_timepoints;
    const uint32_t gsp = sloc_gram_splits(desc);
    neuro_sloc_p p;
    memset(&p, 0, sizeof p);
    p.M = M;
    p.D = D;
    p.B = B;
    p.method = (uint32_t)desc->method;
    p.mask = ((L_o & 15u) == 0u) ? 2u : 0u;
    p.pad0 = gsp;
    p.lambda = desc->lambda;

    if (desc->method != BM_NEURO_SOURCE_LCMV) {
        const uint32_t mt = div_up_u32(M, 64u);
        [enc setComputePipelineState:c->pso[K_SLOC_GRAM_PART]];
        [enc setBuffer:L_b offset:L_o atIndex:0];
        [enc setBuffer:sb->Gpart offset:0u atIndex:1];
        [enc setBuffer:sb->st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(mt, mt, gsp)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }
    [enc setComputePipelineState:c->pso[K_SLOC_GRAM_REDUCE]];
    [enc setBuffer:sb->Gpart offset:0u atIndex:0];
    [enc setBuffer:C_b offset:C_o atIndex:1];
    [enc setBuffer:sb->G offset:0u atIndex:2];
    [enc setBuffer:sb->st_buf offset:0u atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(M * M, NEURO_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
}

static void sloc_encode_core(
    id<MTLComputeCommandEncoder> enc, neuro_gpu_cache *c, const sloc_sc_b *sb,
    const bm_neuro_source_loc_desc *desc, uint32_t d_lo, uint32_t d_hi,
    int do_device_prep, id<MTLBuffer> L_b, size_t L_o, id<MTLBuffer> C_b,
    size_t C_o, id<MTLBuffer> Y_b, size_t Y_o, id<MTLBuffer> J_b, size_t J_o,
    id<MTLBuffer> nrm_b, size_t nrm_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t M = desc->n_sensors, D = desc->n_dipoles;
    const uint32_t B = desc->n_timepoints;
    const uint32_t d_span = d_hi - d_lo;
    neuro_sloc_p p;
    memset(&p, 0, sizeof p);
    p.M = M;
    p.D = D;
    p.B = B;
    p.method = (uint32_t)desc->method;
    p.d_lo = d_lo;
    p.d_hi = d_hi;
    p.mask = (nrm_b != nil ? 1u : 0u) | (((L_o & 15u) == 0u) ? 2u : 0u) |
             (((J_o & 15u) == 0u) ? 4u : 0u);
    p.lambda = desc->lambda;

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    id<MTLBuffer> nmat_use = sb->nmat;
    if (do_device_prep) {
        const uint64_t mx =
            (uint64_t)M * D > (uint64_t)M * B ? (uint64_t)M * D : (uint64_t)M * B;
        const uint64_t mx2 = mx > (uint64_t)M * M ? mx : (uint64_t)M * M;
        uint32_t tg = div_up_u32(mx2 > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)mx2, NEURO_TG);
        if (tg > 65536u) tg = 65536u;
        [enc setComputePipelineState:c->pso[K_VAL_SLOC]];
        [enc setBuffer:L_b offset:L_o atIndex:0];
        [enc setBuffer:C_b offset:C_o atIndex:1];
        [enc setBuffer:Y_b offset:Y_o atIndex:2];
        [enc setBuffer:sb->st_buf offset:0u atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];

        sloc_encode_gram(enc, c, sb, desc, L_b, L_o, C_b, C_o);

        [enc setComputePipelineState:c->pso[K_SLOC_CHOL]];
        [enc setBuffer:C_b offset:C_o atIndex:0];
        [enc setBuffer:sb->G offset:0u atIndex:1];
        [enc setBuffer:sb->Lc offset:0u atIndex:2];
        [enc setBuffer:sb->Rinv offset:0u atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];

        // Solve G * X = Y
        uint32_t tr_no = 0u;
        [enc setComputePipelineState:c->pso[K_SLOC_TRSM]];
        [enc setBuffer:sb->G offset:0u atIndex:0];
        [enc setBuffer:Y_b offset:Y_o atIndex:1];
        [enc setBuffer:sb->X offset:0u atIndex:2];
        [enc setBuffer:sb->st_buf offset:0u atIndex:3];
        [enc setBytes:&M length:sizeof M atIndex:4];
        [enc setBytes:&B length:sizeof B atIndex:5];
        [enc setBytes:&tr_no length:sizeof tr_no atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(B, NEURO_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];

        if (desc->method == BM_NEURO_SOURCE_DSPM) {
            uint32_t tr_yes = 1u;
            [enc setComputePipelineState:c->pso[K_SLOC_TRSM]];
            [enc setBuffer:sb->G offset:0u atIndex:0];
            [enc setBuffer:sb->Lc offset:0u atIndex:1];
            [enc setBuffer:sb->nmat offset:0u atIndex:2];
            [enc setBuffer:sb->st_buf offset:0u atIndex:3];
            [enc setBytes:&M length:sizeof M atIndex:4];
            [enc setBytes:&M length:sizeof M atIndex:5];
            [enc setBytes:&tr_yes length:sizeof tr_yes atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(M, NEURO_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
        } else {
            nmat_use = sb->Rinv;
        }
    }

    if (d_span > 0u) {
        [enc setComputePipelineState:c->pso[K_SLOC_VNORM_MMA]];
        [enc setBuffer:nmat_use offset:0u atIndex:0];
        [enc setBuffer:L_b offset:L_o atIndex:1];
        [enc setBuffer:sb->denom offset:0u atIndex:2];
        [enc setBuffer:(nrm_b ? nrm_b : sb->dummy) offset:(nrm_b ? nrm_o : 0u) atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(d_span, 64u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_SLOC_GEMM_J]];
        [enc setBuffer:L_b offset:L_o atIndex:0];
        [enc setBuffer:sb->X offset:0u atIndex:1];
        [enc setBuffer:sb->denom offset:0u atIndex:2];
        [enc setBuffer:J_b offset:J_o atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(B, 64u),
                                              div_up_u32(d_span, 64u), 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        neuro_sum_p sp = {D * B, D * B, 0u, 0u};
        enc_summary(enc, c, sb->dummy, J_b, J_o, J_b, J_o, sb->st_buf, sum_b,
                    sum_o, sp);
    }
}

static int sloc_check_bufs(
    id<MTLDevice> dev, const bm_neuro_source_loc_desc *desc, id<MTLBuffer> L_b,
    size_t L_o, id<MTLBuffer> C_b, size_t C_o, id<MTLBuffer> Y_b, size_t Y_o,
    id<MTLBuffer> J_b, size_t J_o, id<MTLBuffer> nrm_b, size_t nrm_o,
    id<MTLBuffer> sum_b, size_t sum_o, int *any_priv_out)
{
    const uint64_t l4 = (uint64_t)desc->n_sensors * desc->n_dipoles * 4ull;
    const uint64_t c4 = (uint64_t)desc->n_sensors * desc->n_sensors * 4ull;
    const uint64_t y4 = (uint64_t)desc->n_sensors * desc->n_timepoints * 4ull;
    const uint64_t j4 = (uint64_t)desc->n_dipoles * desc->n_timepoints * 4ull;
    const uint64_t d4 = (uint64_t)desc->n_dipoles * 4ull;

    if (!check_range(L_b, dev, L_o, l4) || !check_range(C_b, dev, C_o, c4) ||
        !check_range(Y_b, dev, Y_o, y4) || !check_range(J_b, dev, J_o, j4)) {
        return 0;
    }
    if (nrm_b != nil && !check_range(nrm_b, dev, nrm_o, d4)) return 0;
    if (sum_b != nil && !check_range(sum_b, dev, sum_o, 16ull)) return 0;

    const neuro_mtl_range outs[3] = {
        {J_b, J_o, j4},
        {nrm_b, nrm_o, nrm_b != nil ? d4 : 0ull},
        {sum_b, sum_o, sum_b != nil ? 16ull : 0ull},
    };
    const neuro_mtl_range ins[3] = {
        {L_b, L_o, l4},
        {C_b, C_o, c4},
        {Y_b, Y_o, y4},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 3u)) return 0;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(L_b) || is_private_buf(C_b) ||
                        is_private_buf(Y_b) || is_private_buf(J_b) ||
                        is_private_buf(nrm_b) || is_private_buf(sum_b);
    }
    return 1;
}

bm_status bm_gpu_neuro_source_loc_f32_encode(
    bm_gpu_neuro *ctx, void *cb_ptr, const bm_neuro_source_loc_desc *desc,
    void *L_ptr, size_t L_off, void *C_ptr, size_t C_off, void *Y_ptr,
    size_t Y_off, void *J_ptr, size_t J_off, void *nrm_ptr, size_t nrm_off,
    void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_source_loc_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> L_b = (__bridge id<MTLBuffer>)L_ptr;
        id<MTLBuffer> C_b = (__bridge id<MTLBuffer>)C_ptr;
        id<MTLBuffer> Y_b = (__bridge id<MTLBuffer>)Y_ptr;
        id<MTLBuffer> J_b = (__bridge id<MTLBuffer>)J_ptr;
        id<MTLBuffer> nrm_b = (__bridge id<MTLBuffer>)nrm_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        if (!sloc_check_bufs(ctx->dev, desc, L_b, L_off, C_b, C_off, Y_b, Y_off,
                             J_b, J_off, nrm_b, nrm_off, sum_b, sum_off, NULL)) {
            return BM_ERR_ARG;
        }
        BmNeuroScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        sloc_sc_b sb;
        if (!sloc_prep_scratch(sc, ctx->dev, desc, desc->n_dipoles, 0, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        sloc_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_dipoles, 1,
                         L_b, L_off, C_b, C_off, Y_b, Y_off, J_b, J_off, nrm_b,
                         nrm_off, sum_b, sum_off);
        [enc endEncoding];
        sc.doneSig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_neuro_source_loc_f32(
    bm_gpu_neuro *ctx, const bm_neuro_source_loc_desc *desc, void *L_ptr,
    void *C_ptr, void *Y_ptr, void *J_ptr, void *nrm_ptr,
    const bm_neuro_params *params, bm_neuro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_source_loc_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> L_b = (__bridge id<MTLBuffer>)L_ptr;
        id<MTLBuffer> C_b = (__bridge id<MTLBuffer>)C_ptr;
        id<MTLBuffer> Y_b = (__bridge id<MTLBuffer>)Y_ptr;
        id<MTLBuffer> J_b = (__bridge id<MTLBuffer>)J_ptr;
        id<MTLBuffer> nrm_b = (__bridge id<MTLBuffer>)nrm_ptr;

        int any_priv = 0;
        if (!sloc_check_bufs(ctx->dev, desc, L_b, 0u, C_b, 0u, Y_b, 0u, J_b, 0u,
                             nrm_b, 0u, nil, 0u, &any_priv)) {
            return BM_ERR_ARG;
        }
        if (any_priv && (ctx->mode == BM_NEURO_CPU || ctx->mode == BM_NEURO_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t M = desc->n_sensors, D = desc->n_dipoles;
        const uint32_t B = desc->n_timepoints;

        bm_neuro_mode eff = ctx->mode;
        if (eff == BM_NEURO_AUTO) {
            eff = (!any_priv && (uint64_t)M * D * B < 4000000ull) ? BM_NEURO_CPU
                                                                  : BM_NEURO_GPU;
        }
        if (eff == BM_NEURO_CPU) {
            return bm_cpu_neuro_source_loc_f32(
                desc, (const float *)L_b.contents, (const float *)C_b.contents,
                (const float *)Y_b.contents, (float *)J_b.contents,
                nrm_b ? (float *)nrm_b.contents : NULL, params, info);
        }

        const uint32_t threads =
            resolve_threads(params, (uint64_t)M * D * (M + B) * 2ull);
        if (eff == BM_NEURO_HETERO) {
            const int use_gpu_gram =
                (desc->method != BM_NEURO_SOURCE_LCMV) && (M >= 96u) &&
                ((uint64_t)M * M * D >= 33554432ull);
            if (!use_gpu_gram) {
                st = bm_neuro_validate_source_loc(
                    desc, (const float *)L_b.contents,
                    (const float *)C_b.contents, (const float *)Y_b.contents,
                    threads);
                if (st != BM_OK) return st;
            }

            uint64_t step = align128_step((uint64_t)B * 4ull);
            if (nrm_b != nil) step = lcm_u64(step, 32ull);
            const uint64_t key = mix_key(
                M, D, B,
                ((uint64_t)desc->method << 4) | (nrm_b != nil ? 2ull : 0ull) |
                    (info != NULL ? 1ull : 0ull));
            const double work = (double)M * (double)D * (double)(M + B);

            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, NEURO_OP_SLOC, key, &frac);
            const uint64_t g_items =
                path == 0 ? choose_gpu_items(D, frac, step)
                          : (path == 2 ? (uint64_t)D : 0ull);
            const int need_ts =
                (info != NULL) ||
                (path == 0 && g_items > 0ull &&
                 hetero_want_cal_wait(ctx, NEURO_OP_SLOC, key));

            sloc_sc_b sb;
            if (!sloc_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                   g_items > 0ull ? (uint32_t)g_items : 1u, 1,
                                   &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status pst = BM_OK;
            if (use_gpu_gram) {
                // Overlap GPU Split-K Gram (validates L & C) with CPU chol(C) + validate(Y)!
                id<MTLCommandBuffer> gcb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> genc =
                    gcb ? [gcb computeCommandEncoder] : nil;
                if (genc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_zero_u32(genc, lazy_cache_get(ctx), sb.st_buf, 0u, 4u);
                sloc_encode_gram(genc, lazy_cache_get(ctx), &sb, desc, L_b, 0u, C_b, 0u);
                [genc endEncoding];
                const uint64_t gsig = ++ctx->signal;
                [gcb encodeSignalEvent:ctx->event value:gsig];
                [gcb commit];

                id<MTLBuffer> c_buf =
                    ensure_sh(ctx->sync_sc, ctx->dev, NSC_S_3,
                              (uint64_t)M * M * sizeof(double));
                double *c_chol = c_buf != nil ? (double *)c_buf.contents : NULL;
                bm_status c_st = BM_ERR_MEMORY;
                if (c_chol != NULL) {
                    c_st = bm_neuro_source_loc_chol_c_cpu(
                        desc, (const float *)C_b.contents,
                        (const float *)Y_b.contents, c_chol, threads);
                }
                bm_status gcst = wait_event_spin(ctx, gsig);
                if (gcst != BM_OK) {
                    [gcb waitUntilCompleted];
                    gcst = BM_ERR_GPU;
                } else if (gcb.status == MTLCommandBufferStatusError) {
                    gcst = BM_ERR_GPU;
                }
                const uint32_t gsf = *(const uint32_t *)sb.st_buf.contents;
                pst = merge_err(merge_err(gcst, flags_status(gsf)), c_st);
                if (pst == BM_OK) {
                    pst = bm_neuro_source_loc_prep_from_gram_cpu(
                        desc, (const float *)sb.G.contents, c_chol,
                        (const float *)Y_b.contents,
                        (float *)sb.nmat.contents, (float *)sb.X.contents,
                        threads);
                }
            } else {
                pst = bm_neuro_source_loc_prep_cpu(
                    desc, (const float *)L_b.contents,
                    (const float *)C_b.contents, (const float *)Y_b.contents,
                    (float *)sb.nmat.contents, (float *)sb.X.contents, threads);
            }
            if (pst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return pst;
            }
            const uint64_t tw0 = bm_cpu_now_ns();

            if (g_items == 0ull) {
                bm_status cst = bm_neuro_cpu_source_loc_range(
                    desc, (const float *)L_b.contents,
                    (const float *)sb.nmat.contents,
                    (const float *)sb.X.contents, 0u, D, (float *)J_b.contents,
                    nrm_b ? (float *)nrm_b.contents : NULL, threads);
                const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, NEURO_OP_SLOC, key, work,
                                           wall_ns);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = D;
                    host_vec_stats((const float *)J_b.contents, (size_t)D * B,
                                   &info->output_rms, &info->output_peak);
                }
                return BM_OK;
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            sloc_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, (uint32_t)g_items,
                             0, L_b, 0u, C_b, 0u, Y_b, 0u, J_b, 0u, nrm_b, 0u,
                             nil, 0u);
            [enc endEncoding];

            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            bm_status cpu_st = BM_OK;
            uint64_t cpu_ns = 0ull;
            if (g_items < D) {
                const uint64_t tc0 = bm_cpu_now_ns();
                cpu_st = bm_neuro_cpu_source_loc_range(
                    desc, (const float *)L_b.contents,
                    (const float *)sb.nmat.contents,
                    (const float *)sb.X.contents, (uint32_t)g_items, D,
                    (float *)J_b.contents,
                    nrm_b ? (float *)nrm_b.contents : NULL, threads);
                cpu_ns = bm_cpu_now_ns() - tc0;
            }
            double gpu_ns = 0.0;
            bm_status gpu_st = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gpu_st = BM_ERR_GPU;
                } else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                if (wait_event_spin(ctx, sig) != BM_OK) {
                    [cb waitUntilCompleted];
                    gpu_st = BM_ERR_GPU;
                } else if (cb.status == MTLCommandBufferStatusError) {
                    gpu_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
            bm_status comb = merge_err(merge_err(gpu_st, flags_status(sf)), cpu_st);
            if (comb == BM_OK) {
                if (g_items == D) {
                    hetero_record_gpu_only(ctx, NEURO_OP_SLOC, key, work,
                                           wall_ns);
                } else {
                    hetero_record_split(ctx, NEURO_OP_SLOC, key, work, g_items,
                                        D, (uint64_t)gpu_ns, cpu_ns, wall_ns,
                                        need_ts);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            if (comb != BM_OK) return comb;

            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = g_items;
                info->cpu_items = D - g_items;
                info->gpu_ns = gpu_ns;
                host_vec_stats((const float *)J_b.contents, (size_t)D * B,
                               &info->output_rms, &info->output_peak);
            }
            return BM_OK;
        }

        // Pure GPU path (handles both Shared and Private buffers).
        pthread_mutex_lock(&ctx->lock);
        sloc_sc_b sb;
        if (!sloc_prep_scratch(ctx->sync_sc, ctx->dev, desc, D, 0, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            (info != NULL && any_priv)
                ? ensure_sh(ctx->sync_sc, ctx->dev, NSC_S_2, 64ull)
                : nil;
        if (info != NULL && any_priv && sum_sc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        sloc_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, D, 1, L_b, 0u, C_b, 0u,
                         Y_b, 0u, J_b, 0u, nrm_b, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status cst = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
        float sum4[4] = {0, 0, 0, 0};
        if (sum_sc != nil) memcpy(sum4, sum_sc.contents, sizeof sum4);
        pthread_mutex_unlock(&ctx->lock);

        if (cst != BM_OK) return cst;
        bm_status fst = flags_status(sf);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = D;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                host_vec_stats((const float *)J_b.contents, (size_t)D * B,
                               &info->output_rms, &info->output_peak);
            } else {
                info->output_rms = (double)sum4[0];
                info->output_peak = (double)sum4[1];
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 6: Whole-Brain Coupled Kuramoto & Wilson-Cowan Connectome
// ---------------------------------------------------------------------------

typedef struct conn_sc_b {
    id<MTLBuffer> st_buf, dummy, wt_buf, work;
} conn_sc_b;

static int conn_prep_scratch(BmNeuroScratch *sc, id<MTLDevice> dev,
                             const bm_neuro_connectome_desc *desc,
                             uint32_t span, conn_sc_b *out)
{
    uint64_t tot = 0ull;
    const uint32_t N = desc->n_regions;
    const int is_kura_fast =
        (desc->model == BM_NEURO_CONN_KURAMOTO) && (N <= 256u);
    const uint64_t wt_b =
        is_kura_fast ? (uint64_t)N * N * 4ull : 64ull;
    const uint64_t work_b =
        is_kura_fast
            ? 64ull
            : (uint64_t)span * N *
                  (desc->model == BM_NEURO_CONN_KURAMOTO ? 7ull : 14ull) * 4ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, wt_b) || !scratch_add(&tot, work_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, NSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, NSC_S_DUMMY, 64ull);
    out->wt_buf = ensure_priv(sc, dev, NSC_P_0, wt_b);
    out->work = ensure_priv(sc, dev, NSC_P_1, work_b);
    return out->st_buf != nil && out->dummy != nil && out->wt_buf != nil &&
           out->work != nil;
}

static void conn_encode_core(
    id<MTLComputeCommandEncoder> enc, neuro_gpu_cache *c, const conn_sc_b *sb,
    const bm_neuro_connectome_desc *desc, uint32_t b_lo, uint32_t b_hi,
    int do_val, id<MTLBuffer> W_b, size_t W_o, id<MTLBuffer> s0i_b,
    size_t s0i_o, id<MTLBuffer> s1i_b, size_t s1i_o, id<MTLBuffer> ee_b,
    size_t ee_o, id<MTLBuffer> ei_b, size_t ei_o, id<MTLBuffer> s0o_b,
    size_t s0o_o, id<MTLBuffer> s1o_b, size_t s1o_o, id<MTLBuffer> ord_b,
    size_t ord_o, id<MTLBuffer> bld_b, size_t bld_o, id<MTLBuffer> trj_b,
    size_t trj_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t B = desc->n_realizations, N = desc->n_regions;
    const uint32_t T = desc->n_steps;
    const int is_wc = (desc->model == BM_NEURO_CONN_WILSON_COWAN);
    const int do_bold = is_wc && ((desc->flags & BM_NEURO_CONN_BOLD) != 0u);

    uint32_t mask = 0u;
    if (is_wc && ee_b != nil) mask |= 1u;
    if (is_wc && ei_b != nil) mask |= 2u;
    if (do_bold) mask |= 4u;
    if (trj_b != nil) mask |= 8u;

    neuro_conn_p p;
    memset(&p, 0, sizeof p);
    p.B = B;
    p.N = N;
    p.T = T;
    p.model = (uint32_t)desc->model;
    p.b_lo = b_lo;
    p.b_hi = b_hi;
    p.mask = mask;
    p.dt = desc->dt;
    p.coupling_k = desc->coupling_k;
    p.tau_e = desc->tau_e;
    p.tau_i = desc->tau_i;
    p.c_ee = desc->c_ee;
    p.c_ei = desc->c_ei;
    p.c_ie = desc->c_ie;
    p.c_ii = desc->c_ii;
    p.sig_a = desc->sig_a;
    p.sig_theta = desc->sig_theta;

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    if (do_val) {
        const uint64_t mx =
            (uint64_t)N * N > (uint64_t)B * N ? (uint64_t)N * N : (uint64_t)B * N;
        uint32_t tg = div_up_u32(mx > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)mx, NEURO_TG);
        if (tg > 65536u) tg = 65536u;
        [enc setComputePipelineState:c->pso[K_VAL_CONN]];
        [enc setBuffer:W_b offset:W_o atIndex:0];
        [enc setBuffer:s0i_b offset:s0i_o atIndex:1];
        [enc setBuffer:s1i_b offset:s1i_o atIndex:2];
        [enc setBuffer:(is_wc && ee_b ? ee_b : sb->dummy) offset:(is_wc && ee_b ? ee_o : 0u) atIndex:3];
        [enc setBuffer:(is_wc && ei_b ? ei_b : sb->dummy) offset:(is_wc && ei_b ? ei_o : 0u) atIndex:4];
        [enc setBuffer:sb->st_buf offset:0u atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
    }

    const uint32_t span = b_hi - b_lo;
    if (span > 0u) {
        if (!is_wc && N <= 256u) {
            [enc setComputePipelineState:c->pso[K_CONN_TRANS_W]];
            [enc setBuffer:W_b offset:W_o atIndex:0];
            [enc setBuffer:sb->wt_buf offset:0u atIndex:1];
            [enc setBuffer:sb->st_buf offset:0u atIndex:2];
            [enc setBytes:&N length:sizeof N atIndex:3];
            [enc dispatchThreads:MTLSizeMake(N, N, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

            const uint32_t tgsz = (N + 31u) & ~31u;
            [enc setComputePipelineState:c->pso[K_CONN_KURA_TG4]];
            [enc setBuffer:sb->wt_buf offset:0u atIndex:0];
            [enc setBuffer:s0i_b offset:s0i_o atIndex:1];
            [enc setBuffer:s1i_b offset:s1i_o atIndex:2];
            [enc setBuffer:s0o_b offset:s0o_o atIndex:3];
            [enc setBuffer:ord_b offset:ord_o atIndex:4];
            [enc setBuffer:(trj_b ? trj_b : sb->dummy) offset:(trj_b ? trj_o : 0u) atIndex:5];
            [enc setBuffer:sb->st_buf offset:0u atIndex:6];
            [enc setBytes:&p length:sizeof p atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(span, 4u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgsz, 1u, 1u)];
        } else if (!is_wc) {
            [enc setComputePipelineState:c->pso[K_CONN_KURA_LARGE]];
            [enc setBuffer:W_b offset:W_o atIndex:0];
            [enc setBuffer:s0i_b offset:s0i_o atIndex:1];
            [enc setBuffer:s1i_b offset:s1i_o atIndex:2];
            [enc setBuffer:s0o_b offset:s0o_o atIndex:3];
            [enc setBuffer:ord_b offset:ord_o atIndex:4];
            [enc setBuffer:(trj_b ? trj_b : sb->dummy) offset:(trj_b ? trj_o : 0u) atIndex:5];
            [enc setBuffer:sb->work offset:0u atIndex:6];
            [enc setBuffer:sb->st_buf offset:0u atIndex:7];
            [enc setBytes:&p length:sizeof p atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[K_CONN_WC]];
            [enc setBuffer:W_b offset:W_o atIndex:0];
            [enc setBuffer:s0i_b offset:s0i_o atIndex:1];
            [enc setBuffer:s1i_b offset:s1i_o atIndex:2];
            [enc setBuffer:(ee_b ? ee_b : sb->dummy) offset:(ee_b ? ee_o : 0u) atIndex:3];
            [enc setBuffer:(ei_b ? ei_b : sb->dummy) offset:(ei_b ? ei_o : 0u) atIndex:4];
            [enc setBuffer:s0o_b offset:s0o_o atIndex:5];
            [enc setBuffer:s1o_b offset:s1o_o atIndex:6];
            [enc setBuffer:ord_b offset:ord_o atIndex:7];
            [enc setBuffer:(do_bold ? bld_b : sb->dummy) offset:(do_bold ? bld_o : 0u) atIndex:8];
            [enc setBuffer:(trj_b ? trj_b : sb->dummy) offset:(trj_b ? trj_o : 0u) atIndex:9];
            [enc setBuffer:sb->work offset:0u atIndex:10];
            [enc setBuffer:sb->st_buf offset:0u atIndex:11];
            [enc setBytes:&p length:sizeof p atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(NEURO_TG, 1u, 1u)];
        }
    }

    if (sum_b != nil) {
        neuro_sum_p sp = {B * N, B * T, 0u, 0u};
        enc_summary(enc, c, sb->dummy, s0o_b, s0o_o, ord_b, ord_o, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

static int conn_check_bufs(
    id<MTLDevice> dev, const bm_neuro_connectome_desc *desc, id<MTLBuffer> W_b,
    size_t W_o, id<MTLBuffer> s0i_b, size_t s0i_o, id<MTLBuffer> s1i_b,
    size_t s1i_o, id<MTLBuffer> ee_b, size_t ee_o, id<MTLBuffer> ei_b,
    size_t ei_o, id<MTLBuffer> s0o_b, size_t s0o_o, id<MTLBuffer> s1o_b,
    size_t s1o_o, id<MTLBuffer> ord_b, size_t ord_o, id<MTLBuffer> bld_b,
    size_t bld_o, id<MTLBuffer> trj_b, size_t trj_o, id<MTLBuffer> sum_b,
    size_t sum_o, int *any_priv_out)
{
    const int is_wc = (desc->model == BM_NEURO_CONN_WILSON_COWAN);
    const int do_bold = is_wc && ((desc->flags & BM_NEURO_CONN_BOLD) != 0u);
    const uint64_t nn4 = (uint64_t)desc->n_regions * desc->n_regions * 4ull;
    const uint64_t bn4 = (uint64_t)desc->n_realizations * desc->n_regions * 4ull;
    const uint64_t bt4 = (uint64_t)desc->n_realizations * desc->n_steps * 4ull;
    const uint64_t tr4 =
        (uint64_t)desc->n_realizations * desc->n_steps * desc->n_regions * 4ull;

    if (!check_range(W_b, dev, W_o, nn4) ||
        !check_range(s0i_b, dev, s0i_o, bn4) ||
        !check_range(s1i_b, dev, s1i_o, bn4) ||
        !check_range(s0o_b, dev, s0o_o, bn4) ||
        !check_range(ord_b, dev, ord_o, bt4)) {
        return 0;
    }
    if (is_wc) {
        if (!check_range(s1o_b, dev, s1o_o, bn4)) return 0;
        if (ee_b != nil && !check_range(ee_b, dev, ee_o, bn4)) return 0;
        if (ei_b != nil && !check_range(ei_b, dev, ei_o, bn4)) return 0;
    }
    if (do_bold && !check_range(bld_b, dev, bld_o, bn4)) return 0;
    if (trj_b != nil && !check_range(trj_b, dev, trj_o, tr4)) return 0;
    if (sum_b != nil && !check_range(sum_b, dev, sum_o, 16ull)) return 0;

    const neuro_mtl_range outs[6] = {
        {s0o_b, s0o_o, bn4},
        {is_wc ? s1o_b : nil, is_wc ? s1o_o : 0u, is_wc ? bn4 : 0ull},
        {ord_b, ord_o, bt4},
        {do_bold ? bld_b : nil, do_bold ? bld_o : 0u, do_bold ? bn4 : 0ull},
        {trj_b, trj_o, trj_b != nil ? tr4 : 0ull},
        {sum_b, sum_o, sum_b != nil ? 16ull : 0ull},
    };
    const neuro_mtl_range ins[5] = {
        {W_b, W_o, nn4},
        {s0i_b, s0i_o, bn4},
        {s1i_b, s1i_o, bn4},
        {(is_wc && ee_b != nil) ? ee_b : nil, (is_wc && ee_b != nil) ? ee_o : 0u,
         (is_wc && ee_b != nil) ? bn4 : 0ull},
        {(is_wc && ei_b != nil) ? ei_b : nil, (is_wc && ei_b != nil) ? ei_o : 0u,
         (is_wc && ei_b != nil) ? bn4 : 0ull},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return 0;

    if (any_priv_out != NULL) {
        int ap = is_private_buf(W_b) || is_private_buf(s0i_b) ||
                 is_private_buf(s1i_b) || is_private_buf(s0o_b) ||
                 is_private_buf(ord_b) || is_private_buf(trj_b) ||
                 is_private_buf(sum_b);
        if (is_wc) {
            ap = ap || is_private_buf(s1o_b) || is_private_buf(ee_b) ||
                 is_private_buf(ei_b);
        }
        if (do_bold) ap = ap || is_private_buf(bld_b);
        *any_priv_out = ap;
    }
    return 1;
}

bm_status bm_gpu_neuro_connectome_f32_encode(
    bm_gpu_neuro *ctx, void *cb_ptr, const bm_neuro_connectome_desc *desc,
    void *W_ptr, size_t W_off, void *s0i_ptr, size_t s0i_off, void *s1i_ptr,
    size_t s1i_off, void *ee_ptr, size_t ee_off, void *ei_ptr, size_t ei_off,
    void *s0o_ptr, size_t s0o_off, void *s1o_ptr, size_t s1o_off, void *ord_ptr,
    size_t ord_off, void *bld_ptr, size_t bld_off, void *trj_ptr,
    size_t trj_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_connectome_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> W_b = (__bridge id<MTLBuffer>)W_ptr;
        id<MTLBuffer> s0i_b = (__bridge id<MTLBuffer>)s0i_ptr;
        id<MTLBuffer> s1i_b = (__bridge id<MTLBuffer>)s1i_ptr;
        id<MTLBuffer> ee_b = (__bridge id<MTLBuffer>)ee_ptr;
        id<MTLBuffer> ei_b = (__bridge id<MTLBuffer>)ei_ptr;
        id<MTLBuffer> s0o_b = (__bridge id<MTLBuffer>)s0o_ptr;
        id<MTLBuffer> s1o_b = (__bridge id<MTLBuffer>)s1o_ptr;
        id<MTLBuffer> ord_b = (__bridge id<MTLBuffer>)ord_ptr;
        id<MTLBuffer> bld_b = (__bridge id<MTLBuffer>)bld_ptr;
        id<MTLBuffer> trj_b = (__bridge id<MTLBuffer>)trj_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        if (!conn_check_bufs(ctx->dev, desc, W_b, W_off, s0i_b, s0i_off, s1i_b,
                             s1i_off, ee_b, ee_off, ei_b, ei_off, s0o_b,
                             s0o_off, s1o_b, s1o_off, ord_b, ord_off, bld_b,
                             bld_off, trj_b, trj_off, sum_b, sum_off, NULL)) {
            return BM_ERR_ARG;
        }
        BmNeuroScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        conn_sc_b sb;
        if (!conn_prep_scratch(sc, ctx->dev, desc, desc->n_realizations, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        conn_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_realizations,
                         1, W_b, W_off, s0i_b, s0i_off, s1i_b, s1i_off, ee_b,
                         ee_off, ei_b, ei_off, s0o_b, s0o_off, s1o_b, s1o_off,
                         ord_b, ord_off, bld_b, bld_off, trj_b, trj_off, sum_b,
                         sum_off);
        [enc endEncoding];
        sc.doneSig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_neuro_connectome_f32(
    bm_gpu_neuro *ctx, const bm_neuro_connectome_desc *desc, void *W_ptr,
    void *s0i_ptr, void *s1i_ptr, void *ee_ptr, void *ei_ptr, void *s0o_ptr,
    void *s1o_ptr, void *ord_ptr, void *bld_ptr, void *trj_ptr,
    const bm_neuro_params *params, bm_neuro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_connectome_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> W_b = (__bridge id<MTLBuffer>)W_ptr;
        id<MTLBuffer> s0i_b = (__bridge id<MTLBuffer>)s0i_ptr;
        id<MTLBuffer> s1i_b = (__bridge id<MTLBuffer>)s1i_ptr;
        id<MTLBuffer> ee_b = (__bridge id<MTLBuffer>)ee_ptr;
        id<MTLBuffer> ei_b = (__bridge id<MTLBuffer>)ei_ptr;
        id<MTLBuffer> s0o_b = (__bridge id<MTLBuffer>)s0o_ptr;
        id<MTLBuffer> s1o_b = (__bridge id<MTLBuffer>)s1o_ptr;
        id<MTLBuffer> ord_b = (__bridge id<MTLBuffer>)ord_ptr;
        id<MTLBuffer> bld_b = (__bridge id<MTLBuffer>)bld_ptr;
        id<MTLBuffer> trj_b = (__bridge id<MTLBuffer>)trj_ptr;

        int any_priv = 0;
        if (!conn_check_bufs(ctx->dev, desc, W_b, 0u, s0i_b, 0u, s1i_b, 0u,
                             ee_b, 0u, ei_b, 0u, s0o_b, 0u, s1o_b, 0u, ord_b,
                             0u, bld_b, 0u, trj_b, 0u, nil, 0u, &any_priv)) {
            return BM_ERR_ARG;
        }
        if (any_priv && (ctx->mode == BM_NEURO_CPU || ctx->mode == BM_NEURO_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t B = desc->n_realizations, N = desc->n_regions;
        const uint32_t T = desc->n_steps;
        const int is_wc = (desc->model == BM_NEURO_CONN_WILSON_COWAN);
        const int do_bold = is_wc && ((desc->flags & BM_NEURO_CONN_BOLD) != 0u);

        bm_neuro_mode eff = ctx->mode;
        if (eff == BM_NEURO_AUTO) {
            eff = (!any_priv && (uint64_t)B * N * N * T < 2000000ull)
                      ? BM_NEURO_CPU
                      : BM_NEURO_GPU;
        }
        if (eff == BM_NEURO_CPU) {
            return bm_cpu_neuro_connectome_f32(
                desc, (const float *)W_b.contents, (const float *)s0i_b.contents,
                (const float *)s1i_b.contents,
                (is_wc && ee_b) ? (const float *)ee_b.contents : NULL,
                (is_wc && ei_b) ? (const float *)ei_b.contents : NULL,
                (float *)s0o_b.contents, is_wc ? (float *)s1o_b.contents : NULL,
                (float *)ord_b.contents, do_bold ? (float *)bld_b.contents : NULL,
                trj_b ? (float *)trj_b.contents : NULL, params, info);
        }

        const uint32_t threads =
            resolve_threads(params, (uint64_t)B * N * N * T * 8ull);
        if (eff == BM_NEURO_HETERO) {
            st = bm_neuro_validate_connectome(
                desc, (const float *)W_b.contents,
                (const float *)s0i_b.contents, (const float *)s1i_b.contents,
                (is_wc && ee_b) ? (const float *)ee_b.contents : NULL,
                (is_wc && ei_b) ? (const float *)ei_b.contents : NULL, threads);
            if (st != BM_OK) return st;

            uint64_t step = lcm_u64(align128_step((uint64_t)N * 4ull),
                                    align128_step((uint64_t)T * 4ull));
            if (trj_b != nil) {
                step = lcm_u64(step, align128_step((uint64_t)T * N * 4ull));
            }
            const uint64_t key = mix_key(
                B, N, T,
                ((uint64_t)desc->model << 8) | ((uint64_t)desc->flags << 4) |
                    (trj_b != nil ? 2ull : 0ull) | (info != NULL ? 1ull : 0ull));
            const double work = (double)B * (double)N * (double)N * (double)T;

            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, NEURO_OP_CONN, key, &frac);
            const uint64_t g_items =
                path == 0 ? choose_gpu_items(B, frac, step)
                          : (path == 2 ? (uint64_t)B : 0ull);
            const int need_ts =
                (info != NULL) ||
                (path == 0 && g_items > 0ull &&
                 hetero_want_cal_wait(ctx, NEURO_OP_CONN, key));

            if (g_items == 0ull) {
                const uint64_t t0 = bm_cpu_now_ns();
                bm_status cst = bm_neuro_cpu_connectome_range(
                    desc, (const float *)W_b.contents,
                    (const float *)s0i_b.contents, (const float *)s1i_b.contents,
                    (is_wc && ee_b) ? (const float *)ee_b.contents : NULL,
                    (is_wc && ei_b) ? (const float *)ei_b.contents : NULL, 0u,
                    B, (float *)s0o_b.contents,
                    is_wc ? (float *)s1o_b.contents : NULL,
                    (float *)ord_b.contents,
                    do_bold ? (float *)bld_b.contents : NULL,
                    trj_b ? (float *)trj_b.contents : NULL, threads);
                const uint64_t t1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, NEURO_OP_CONN, key, work,
                                           t1 - t0);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = B;
                    host_vec_stats((const float *)s0o_b.contents, (size_t)B * N,
                                   &info->output_rms, &info->output_peak);
                    const float *op = (const float *)ord_b.contents;
                    double mo = 0.0, fo = 0.0;
                    for (uint32_t b = 0u; b < B; b++) {
                        for (uint32_t t = 0u; t < T; t++) mo += op[(size_t)b * T + t];
                        fo += op[(size_t)b * T + (T - 1u)];
                    }
                    info->mean_order_param = mo / ((double)B * (double)T);
                    info->final_order_param = fo / (double)B;
                }
                return BM_OK;
            }

            conn_sc_b sb;
            if (!conn_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                   (uint32_t)g_items, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            conn_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, (uint32_t)g_items,
                             0, W_b, 0u, s0i_b, 0u, s1i_b, 0u, ee_b, 0u, ei_b,
                             0u, s0o_b, 0u, s1o_b, 0u, ord_b, 0u, bld_b, 0u,
                             trj_b, 0u, nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            bm_status cpu_st = BM_OK;
            uint64_t cpu_ns = 0ull;
            if (g_items < B) {
                const uint64_t tc0 = bm_cpu_now_ns();
                cpu_st = bm_neuro_cpu_connectome_range(
                    desc, (const float *)W_b.contents,
                    (const float *)s0i_b.contents, (const float *)s1i_b.contents,
                    (is_wc && ee_b) ? (const float *)ee_b.contents : NULL,
                    (is_wc && ei_b) ? (const float *)ei_b.contents : NULL,
                    (uint32_t)g_items, B, (float *)s0o_b.contents,
                    is_wc ? (float *)s1o_b.contents : NULL,
                    (float *)ord_b.contents,
                    do_bold ? (float *)bld_b.contents : NULL,
                    trj_b ? (float *)trj_b.contents : NULL, threads);
                cpu_ns = bm_cpu_now_ns() - tc0;
            }
            double gpu_ns = 0.0;
            bm_status gpu_st = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gpu_st = BM_ERR_GPU;
                } else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                if (wait_event_spin(ctx, sig) != BM_OK) {
                    [cb waitUntilCompleted];
                    gpu_st = BM_ERR_GPU;
                } else if (cb.status == MTLCommandBufferStatusError) {
                    gpu_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
            bm_status comb = merge_err(merge_err(gpu_st, flags_status(sf)), cpu_st);
            if (comb == BM_OK) {
                if (g_items == B) {
                    hetero_record_gpu_only(ctx, NEURO_OP_CONN, key, work,
                                           wall_ns);
                } else {
                    hetero_record_split(ctx, NEURO_OP_CONN, key, work, g_items,
                                        B, (uint64_t)gpu_ns, cpu_ns, wall_ns,
                                        need_ts);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            if (comb != BM_OK) return comb;

            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = g_items;
                info->cpu_items = B - g_items;
                info->gpu_ns = gpu_ns;
                host_vec_stats((const float *)s0o_b.contents, (size_t)B * N,
                               &info->output_rms, &info->output_peak);
                const float *op = (const float *)ord_b.contents;
                double mo = 0.0, fo = 0.0;
                for (uint32_t b = 0u; b < B; b++) {
                    for (uint32_t t = 0u; t < T; t++) mo += op[(size_t)b * T + t];
                    fo += op[(size_t)b * T + (T - 1u)];
                }
                info->mean_order_param = mo / ((double)B * (double)T);
                info->final_order_param = fo / (double)B;
            }
            return BM_OK;
        }

        // Pure GPU path.
        pthread_mutex_lock(&ctx->lock);
        conn_sc_b sb;
        if (!conn_prep_scratch(ctx->sync_sc, ctx->dev, desc, B, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            (info != NULL && any_priv)
                ? ensure_sh(ctx->sync_sc, ctx->dev, NSC_S_0, 64ull)
                : nil;
        if (info != NULL && any_priv && sum_sc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        conn_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, B, 1, W_b, 0u, s0i_b,
                         0u, s1i_b, 0u, ee_b, 0u, ei_b, 0u, s0o_b, 0u, s1o_b,
                         0u, ord_b, 0u, bld_b, 0u, trj_b, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status cst = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        const uint32_t sf = *(const uint32_t *)sb.st_buf.contents;
        float sum4[4] = {0, 0, 0, 0};
        if (sum_sc != nil) memcpy(sum4, sum_sc.contents, sizeof sum4);
        pthread_mutex_unlock(&ctx->lock);

        if (cst != BM_OK) return cst;
        bm_status fst = flags_status(sf);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = B;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                host_vec_stats((const float *)s0o_b.contents, (size_t)B * N,
                               &info->output_rms, &info->output_peak);
                const float *op = (const float *)ord_b.contents;
                double mo = 0.0, fo = 0.0;
                for (uint32_t b = 0u; b < B; b++) {
                    for (uint32_t t = 0u; t < T; t++) mo += op[(size_t)b * T + t];
                    fo += op[(size_t)b * T + (T - 1u)];
                }
                info->mean_order_param = mo / ((double)B * (double)T);
                info->final_order_param = fo / (double)B;
            } else {
                info->output_rms = (double)sum4[0];
                info->output_peak = (double)sum4[1];
                info->mean_order_param = (double)sum4[2];
            }
        }
        return BM_OK;
    }
}
