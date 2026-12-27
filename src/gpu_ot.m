// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/ot.h>
#include <baremetal/timing.h>

// Hidden CPU slice entry points defined in src/cpu_ot.c for BM_OT_HETERO.
__attribute__((visibility("hidden"))) void
bm_cpu_ot_prepare_norms_pack_f32(const float *mat, uint32_t rows, uint32_t d,
                                 bm_ot_metric metric, float *norms, float *pack,
                                 uint32_t do_pack, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_ot_flash_lse_slice_f32(
    const float *p_row, const float *p_col, const float *row_pack,
    const float *col_pack, const float *row_norm, const float *col_norm,
    const float *col_vec, const float *row_w, const float *old_u, float *out_u,
    uint32_t r_start, uint32_t r_count, uint32_t r_total, uint32_t c_count,
    uint32_t d, bm_ot_metric metric, float eps, float rho, int compute_err,
    double *err_l1_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_ot_flash_cost_slice_f32(
    const float *x, const float *y, const float *x_pack, const float *y_pack,
    const float *x_norm, const float *y_norm, const float *log2_a,
    const float *log2_b, const float *a, const float *f, const float *g,
    uint32_t r_start, uint32_t r_count, uint32_t n_total, uint32_t m,
    uint32_t d, bm_ot_metric metric, float eps, float rho,
    double *transport_cost_out, double *marginal_l1_out, double *mass_out,
    uint32_t threads);

__attribute__((visibility("hidden"))) void bm_cpu_ot_dense_lse_row_slice_f32(
    const float *c, const float *col_vec, const float *a, const float *old_f,
    float *out_f, uint32_t r_start, uint32_t r_count, uint32_t m, float eps,
    float rho, int compute_err, double *err_l1_out, uint32_t threads);

__attribute__((visibility("hidden"))) void bm_cpu_ot_dense_lse_col_slice_f32(
    const float *c, const float *row_vec, float *out_g, uint32_t n, uint32_t m,
    uint32_t c_start, uint32_t c_count, float eps, float rho, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_ot_barycentric_slice_f32(
    uint32_t r_start, uint32_t r_count, uint32_t n_total, uint32_t m,
    uint32_t d, uint32_t k, const float *x, const float *y, const float *b,
    const float *g, const float *v, float *t_out, bm_ot_metric metric,
    float eps, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_ot_sw_generate_theta_f32(uint32_t n_proj, uint32_t d, uint64_t seed,
                                uint32_t flags, float *theta_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_ot_sw_slice_f32(
    uint32_t n, uint32_t m, uint32_t d, uint32_t l_start, uint32_t l_count,
    const float *x, const float *y, const float *a, const float *b,
    double sum_a, double sum_b, const float *theta, float *proj_out, uint32_t p,
    double *wp_sum_out, uint32_t threads);

#define OT_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define OT_HETERO_RATE_WEIGHT 0.5
#define OT_HETERO_SNAP_RATIO 1.35
#define OT_HETERO_OH_CAP_NS 2000000ull
#define OT_HETERO_HYSTERESIS 0.015
#define OT_HETERO_MIN_FRAC 0.10
#define OT_HETERO_MAX_FRAC 0.94
#define OT_HETERO_CAL_CALLS 4u
#define OT_LN2 0.693147180559945309417232121458176568
#define OT_LOG2E 1.442695040888963407359924681001892137
#define OT_AUC_SWEEPS_PER_CB 64u
#define OT_AUC_ENCODE_SWEEPS 128u
#define OT_SK_SEG_MAX 512u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_buf_range(id<MTLBuffer> buf, id<MTLDevice> dev,
                                  size_t off, size_t need, size_t align)
{
    if (buf == nil || buf.device != dev || (off % align) != 0u) {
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

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int pso_supports_tg(id<MTLComputePipelineState> pso,
                                  uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
}

static inline uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)floor(s * 1e9 + 0.5) : 0ull;
}

static inline uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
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

static inline uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    const uint64_t r = row_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    return 128ull / gcd_u64(r, 128ull);
}

static inline uint64_t hetero_aligned_split_u64(uint64_t total, uint64_t align,
                                                double frac)
{
    if (frac <= 0.0) {
        return 0ull;
    }
    if (align == 0ull) {
        align = 1ull;
    }
    if (total < 2ull * align) {
        return 0ull;
    }
    const uint64_t max_gpu = ((total - align) / align) * align;
    if (max_gpu < align) {
        return 0ull;
    }
    double raw = floor((double)total * frac + 0.5);
    if (raw < (double)align) {
        raw = (double)align;
    }
    uint64_t g = (uint64_t)raw;
    g = ((g + align / 2ull) / align) * align;
    if (g < align) {
        g = align;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    return g;
}

typedef struct ot_gpu_sk_cfg {
    bm_ot_metric metric;
    float eps;
    float eps_init;
    float eps_decay;
    float rho;
    uint32_t max_iters;
    uint32_t check_every;
    double tol;
    uint32_t threads;
    uint32_t flags;
} ot_gpu_sk_cfg;

static ot_gpu_sk_cfg gpu_resolve_sk_cfg(const bm_ot_sinkhorn_params *p)
{
    ot_gpu_sk_cfg c;
    c.metric = (p != NULL) ? p->metric : BM_OT_METRIC_L2_SQ;
    c.eps = (p != NULL && p->eps > 0.0f) ? p->eps : 0.1f;
    c.eps_init = (p != NULL && p->eps_init > c.eps) ? p->eps_init : c.eps;
    c.max_iters = (p != NULL && p->max_iters > 0u) ? p->max_iters : 100u;
    c.check_every = (p != NULL && p->check_every > 0u) ? p->check_every : 5u;
    c.rho = (p != NULL) ? p->rho : 0.0f;
    c.tol = (p != NULL && p->tol > 0.0) ? p->tol : 1e-4;
    c.threads = (p != NULL) ? p->threads : 0u;
    c.flags = (p != NULL) ? p->flags : 0u;
    if (c.eps_init > c.eps) {
        if (p != NULL && p->eps_decay > 0.0f) {
            c.eps_decay = p->eps_decay;
        } else {
            double half = (double)(c.max_iters > 1u ? (c.max_iters / 2u) : 1u);
            c.eps_decay =
                (float)pow((double)c.eps / (double)c.eps_init, 1.0 / half);
            if (!(c.eps_decay > 0.0f && c.eps_decay < 1.0f)) {
                c.eps_decay = 0.85f;
            }
        }
    } else {
        c.eps_decay = 1.0f;
    }
    return c;
}

static inline float gpu_eps_at_iter(const ot_gpu_sk_cfg *c, uint32_t iter)
{
    if (c->eps_init <= c->eps) {
        return c->eps;
    }
    double v = (double)c->eps_init * pow((double)c->eps_decay, (double)iter);
    if (v < (double)c->eps) {
        v = (double)c->eps;
    }
    return (float)v;
}

static inline float gpu_tau_for_eps(float rho, float eps)
{
    return (rho > 0.0f) ? (float)((double)rho / ((double)rho + (double)eps))
                        : 1.0f;
}

// ---------------------------------------------------------------------------
// Shared Host / Metal Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_ot_sk_state {
    uint32_t converged;
    uint32_t iters_done;
    uint32_t bad_weights;
    uint32_t pad0;
    float err_l1;
    float transport_cost_hi;
    float transport_cost_lo;
    float plan_mass_hi;
    float plan_mass_lo;
    float entropic_cost_hi;
    float entropic_cost_lo;
    float sum_a;
    float sum_b;
    float pad1[3];
} gpu_ot_sk_state;

typedef struct gpu_ot_flash_p {
    uint32_t r_start;
    uint32_t r_count;
    uint32_t c_count;
    uint32_t d;
    uint32_t metric;
    uint32_t compute_err;
    uint32_t check_conv;
    uint32_t iter_idx;
    float inv_eps_l2;
    float scale_out;
    float eps;
    float rho;
} gpu_ot_flash_p;

typedef struct gpu_ot_dense_p {
    uint32_t r_start;
    uint32_t r_count;
    uint32_t n;
    uint32_t m;
    uint32_t c_start;
    uint32_t c_count;
    uint32_t n_chunks;
    uint32_t compute_err;
    uint32_t check_conv;
    uint32_t write_p;
    float inv_eps_l2;
    float scale_out;
    float eps;
    float rho;
    uint32_t pad0;
    uint32_t pad1;
} gpu_ot_dense_p;

typedef struct gpu_ot_bary_p {
    uint32_t r_start;
    uint32_t r_count;
    uint32_t m;
    uint32_t d;
    uint32_t k;
    uint32_t metric;
    float inv_eps_l2;
    uint32_t pad0;
} gpu_ot_bary_p;

typedef struct gpu_ot_sw_p {
    uint32_t n;
    uint32_t m;
    uint32_t d;
    uint32_t l_start;
    uint32_t l_count;
    uint32_t l_total;
    uint32_t p_exp;
    uint32_t num_tiles;
    uint32_t tile_sz;
    uint32_t shift;
    uint32_t is_kv;
    uint32_t first_pass;
    uint32_t last_pass;
    uint32_t write_proj;
    uint32_t ortho;
    uint32_t pad0;
    uint64_t seed;
} gpu_ot_sw_p;

// Indirect dispatch args at exact 16-byte offsets:
//   off 0:  ind_bid[3]   (12 B)
//   off 16: ind_rows[3]  (12 B)
//   off 32: ind_reset[3] (12 B)
typedef struct gpu_ot_auc_state {
    uint32_t ind_bid[4];
    uint32_t ind_rows[4];
    uint32_t ind_reset[4];
    uint32_t active_cnt;
    uint32_t next_cnt;
    uint32_t parity;
    uint32_t done;
    uint32_t converged;
    uint32_t iters_done;
    uint32_t eps_stages;
    uint32_t bad_input;
    float eps;
    float eps_final;
    float eps_factor;
    float c_max_red;
    float total_cost_hi;
    float total_cost_lo;
    uint32_t max_iters;
    uint32_t tail_thresh;
} gpu_ot_auc_state;

typedef struct gpu_ot_auc_p {
    uint32_t n;
    uint32_t max_iters;
    uint32_t summary_mode;
    uint32_t pad0;
    float eps_init_req;
    float eps_final_req;
    float eps_factor;
    float pad1;
} gpu_ot_auc_p;

// ---------------------------------------------------------------------------
// Metal Shader Library 1: Flash-Sinkhorn, Dense Sinkhorn & Flash Barycentric
// (Zero indexed simdgroup_matrix arrays! Explicit c00..c13 & o0..o7 scalars!)
// ---------------------------------------------------------------------------

static NSString *ot_sinkhorn_bary_metal_source(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "struct SkState {\n"
        "    uint converged;\n"
        "    uint iters_done;\n"
        "    uint bad_weights;\n"
        "    uint pad0;\n"
        "    float err_l1;\n"
        "    float transport_cost_hi;\n"
        "    float transport_cost_lo;\n"
        "    float plan_mass_hi;\n"
        "    float plan_mass_lo;\n"
        "    float entropic_cost_hi;\n"
        "    float entropic_cost_lo;\n"
        "    float sum_a;\n"
        "    float sum_b;\n"
        "    float pad1[3];\n"
        "};\n"
        "\n"
        "struct FlashP {\n"
        "    uint r_start;\n"
        "    uint r_count;\n"
        "    uint c_count;\n"
        "    uint d;\n"
        "    uint metric;\n"
        "    uint compute_err;\n"
        "    uint check_conv;\n"
        "    uint iter_idx;\n"
        "    float inv_eps_l2;\n"
        "    float scale_out;\n"
        "    float eps;\n"
        "    float rho;\n"
        "};\n"
        "\n"
        "struct DenseP {\n"
        "    uint r_start;\n"
        "    uint r_count;\n"
        "    uint n;\n"
        "    uint m;\n"
        "    uint c_start;\n"
        "    uint c_count;\n"
        "    uint n_chunks;\n"
        "    uint compute_err;\n"
        "    uint check_conv;\n"
        "    uint write_p;\n"
        "    float inv_eps_l2;\n"
        "    float scale_out;\n"
        "    float eps;\n"
        "    float rho;\n"
        "    uint pad0;\n"
        "    uint pad1;\n"
        "};\n"
        "\n"
        "struct BaryP {\n"
        "    uint r_start;\n"
        "    uint r_count;\n"
        "    uint m;\n"
        "    uint d;\n"
        "    uint k;\n"
        "    uint metric;\n"
        "    float inv_eps_l2;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "static inline float2 twosum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "\n"
        "static inline float2 dd_add(float2 a, float b) {\n"
        "    float2 s = twosum(a.x, b);\n"
        "    return twosum(s.x, a.y + s.y);\n"
        "}\n"
        "\n"
        "static inline float2 dd_add2(float2 a, float2 b) {\n"
        "    float2 s = twosum(a.x, b.x);\n"
        "    return twosum(s.x, a.y + b.y + s.y);\n"
        "}\n"
        "\n"
        "static inline float ot_cost_val(float dp, float rn, float cn, uint metric) {\n"
        "    if (metric == 0u) {\n"
        "        return max(0.0f, fma(-2.0f, dp, rn + cn));\n"
        "    } else if (metric == 1u) {\n"
        "        return sqrt(max(0.0f, fma(-2.0f, dp, rn + cn)));\n"
        "    } else {\n"
        "        float cs = clamp(dp * rn * cn, -1.0f, 1.0f);\n"
        "        return 1.0f - cs;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 4 rows per 128-thread TG (1 simdgroup/row, zero TG barrier).\n"
        "kernel void ot_norm_f32(\n"
        "    const device float *M [[buffer(0)]],\n"
        "    device float *out_n [[buffer(1)]],\n"
        "    constant uint4 &info [[buffer(2)]], // x=row_start, y=row_count, z=d, w=metric\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint lr = tgid * 4u + sg;\n"
        "    if (lr >= info.y) return;\n"
        "    const uint gr = info.x + lr;\n"
        "    const uint d = info.z;\n"
        "    const device float *row = M + (ulong)gr * d;\n"
        "    float acc = 0.0f;\n"
        "    if ((d & 3u) == 0u) {\n"
        "        for (uint q = sgl * 4u; q + 4u <= d; q += 128u) {\n"
        "            float4 v = *reinterpret_cast<const device float4 *>(row + q);\n"
        "            acc = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, acc))));\n"
        "        }\n"
        "    } else {\n"
        "        for (uint t = sgl; t < d; t += 32u) {\n"
        "            float v = row[t];\n"
        "            acc = fma(v, v, acc);\n"
        "        }\n"
        "    }\n"
        "    acc = simd_sum(acc);\n"
        "    if (sgl == 0u) {\n"
        "        out_n[gr] = (info.w == 2u) ? (acc > 0.0f ? rsqrt(acc) : 0.0f) : acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ot_sk_init_f32(\n"
        "    const device float *a [[buffer(0)]],\n"
        "    const device float *b [[buffer(1)]],\n"
        "    device float *log2_a [[buffer(2)]],\n"
        "    device float *log2_b [[buffer(3)]],\n"
        "    device float *f_out [[buffer(4)]],\n"
        "    device float *g_out [[buffer(5)]],\n"
        "    device SkState *st [[buffer(6)]],\n"
        "    constant uint4 &info [[buffer(7)]], // x=n, y=m, z=zero_fg, w=check_simplex\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_bad[8];\n"
        "    threadgroup float tg_sa[8], tg_sb[8];\n"
        "    if (lid == 0u) {\n"
        "        st->converged = 0u;\n"
        "        st->iters_done = 0u;\n"
        "        st->bad_weights = 0u;\n"
        "        st->err_l1 = 0.0f;\n"
        "        st->transport_cost_hi = 0.0f;\n"
        "        st->transport_cost_lo = 0.0f;\n"
        "        st->plan_mass_hi = 0.0f;\n"
        "        st->plan_mass_lo = 0.0f;\n"
        "        st->entropic_cost_hi = 0.0f;\n"
        "        st->entropic_cost_lo = 0.0f;\n"
        "    }\n"
        "    uint bad = 0u;\n"
        "    float sa = 0.0f, sb = 0.0f;\n"
        "    for (uint i = lid; i < info.x; i += 256u) {\n"
        "        float av = a[i];\n"
        "        if (av > 0.0f && isfinite(av)) {\n"
        "            log2_a[i] = log2(av);\n"
        "            sa += av;\n"
        "        } else {\n"
        "            log2_a[i] = -1000.0f;\n"
        "            bad = 1u;\n"
        "        }\n"
        "        if (info.z != 0u) f_out[i] = 0.0f;\n"
        "    }\n"
        "    for (uint j = lid; j < info.y; j += 256u) {\n"
        "        float bv = b[j];\n"
        "        if (bv > 0.0f && isfinite(bv)) {\n"
        "            log2_b[j] = log2(bv);\n"
        "            sb += bv;\n"
        "        } else {\n"
        "            log2_b[j] = -1000.0f;\n"
        "            bad = 1u;\n"
        "        }\n"
        "        if (info.z != 0u) g_out[j] = 0.0f;\n"
        "    }\n"
        "    uint sg_b = simd_any(bad != 0u) ? 1u : 0u;\n"
        "    float sg_sa = simd_sum(sa);\n"
        "    float sg_sb = simd_sum(sb);\n"
        "    if (sgl == 0u) { tg_bad[sg] = sg_b; tg_sa[sg] = sg_sa; tg_sb[sg] = sg_sb; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        uint any_b = 0u;\n"
        "        float ta = 0.0f, tb = 0.0f;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            any_b |= tg_bad[s];\n"
        "            ta += tg_sa[s];\n"
        "            tb += tg_sb[s];\n"
        "        }\n"
        "        if (!isfinite(ta) || ta <= 0.0f || !isfinite(tb) || tb <= 0.0f) any_b = 1u;\n"
        "        if (info.w != 0u && (fabs(ta - 1.0f) > 1e-2f || fabs(tb - 1.0f) > 1e-2f)) any_b = 1u;\n"
        "        st->bad_weights = any_b;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ot_prep_colvec_f32(\n"
        "    const device float *pot [[buffer(0)]],\n"
        "    const device float *log2_w [[buffer(1)]],\n"
        "    device float *out_vec [[buffer(2)]],\n"
        "    const device SkState *st [[buffer(3)]],\n"
        "    constant uint4 &info [[buffer(4)]], // x=count, y=check_conv\n"
        "    constant float &inv_eps_l2 [[buffer(5)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    if (info.y != 0u && st->converged != 0u) return;\n"
        "    if (tid < info.x) {\n"
        "        out_vec[tid] = fma(pot[tid], inv_eps_l2, log2_w[tid]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-materialization 64x64x16 Flash-Sinkhorn LSE half-step (row-major float4 + HW transpose).\n"
        "// 256 threads (8 simdgroups = 4x2 of 16x32), explicit named scalar\n"
        "// accumulators c00..c13 (ZERO indexed arrays), 11.0 KiB TG SRAM (2-3 TGs/core).\n"
        "kernel void ot_flash_lse_64x64_f32(\n"
        "    const device float *P_row [[buffer(0)]],\n"
        "    const device float *P_col [[buffer(1)]],\n"
        "    const device float *row_norm [[buffer(2)]],\n"
        "    const device float *col_norm [[buffer(3)]],\n"
        "    const device float *col_vec [[buffer(4)]],\n"
        "    const device float *row_w [[buffer(5)]],\n"
        "    device float *out_u [[buffer(6)]],\n"
        "    device float *err_part [[buffer(7)]],\n"
        "    const device SkState *st [[buffer(8)]],\n"
        "    constant FlashP &P [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (P.check_conv != 0u && st->converged != 0u) return;\n"
        "\n"
        "    threadgroup float smem[2560]; // [64*20] + [64*20] aliased as [8*8*33]\n"
        "    threadgroup float tg_rn[64];\n"
        "    threadgroup float tg_cn[64];\n"
        "    threadgroup float tg_cv[64];\n"
        "\n"
        "    const uint r_base = tgid * 64u;\n"
        "    if (r_base >= P.r_count) return;\n"
        "    const uint d = P.d;\n"
        "    const uint c_cnt = P.c_count;\n"
        "    const uint sg_r = (sg >> 1) * 16u;\n"
        "    const uint sg_c = (sg & 1u) * 32u;\n"
        "    const uint r8 = sgl >> 2;          // 0..7\n"
        "    const uint c_grp = (sgl & 3u) * 8u; // 0,8,16,24\n"
        "    const bool d_aligned4 = ((d & 3u) == 0u);\n"
        "    const bool d_aligned16 = ((d & 15u) == 0u);\n"
        "    const bool full_r = (r_base + 64u <= P.r_count);\n"
        "    const uint metric = P.metric;\n"
        "    const float ie = P.inv_eps_l2;\n"
        "\n"
        "    if (lid < 64u) {\n"
        "        uint lr = r_base + lid;\n"
        "        tg_rn[lid] = (lr < P.r_count) ? row_norm[P.r_start + lr] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const float rn0 = tg_rn[sg_r + r8];\n"
        "    const float rn1 = tg_rn[sg_r + 8u + r8];\n"
        "    float m0 = -INFINITY, l0 = 0.0f;\n"
        "    float m1 = -INFINITY, l1 = 0.0f;\n"
        "\n"
        "    threadgroup float *smem_a = smem;\n"
        "    threadgroup float *smem_b = smem + 1280u;\n"
        "    threadgroup float *smem_s = smem + sg * 264u; // 8 * 33\n"
        "    const uint r_l = lid >> 2;         // 0..63\n"
        "    const uint d4 = (lid & 3u) << 2;   // 0,4,8,12\n"
        "    const uint lr = r_base + r_l;\n"
        "    const device float *xr = (lr < P.r_count) ? (P_row + (ulong)(P.r_start + lr) * d) : nullptr;\n"
        "\n"
        "    for (uint c0 = 0u; c0 < c_cnt; c0 += 64u) {\n"
        "        const bool full_c = (c0 + 64u <= c_cnt);\n"
        "        if (lid < 64u) {\n"
        "            uint cc = c0 + lid;\n"
        "            tg_cn[lid] = (cc < c_cnt) ? col_norm[cc] : 0.0f;\n"
        "            tg_cv[lid] = (cc < c_cnt) ? col_vec[cc] : -1e30f;\n"
        "        }\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
        "        simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
        "\n"
        "        const uint cc_l = c0 + r_l;\n"
        "        const device float *yr = (cc_l < c_cnt) ? (P_col + (ulong)cc_l * d) : nullptr;\n"
        "\n"
        "        for (uint d0 = 0u; d0 < d; d0 += 16u) {\n"
        "            const uint gd = d0 + d4;\n"
        "            float4 xv = float4(0.0f);\n"
        "            float4 yv = float4(0.0f);\n"
        "            if (full_r && full_c && d_aligned16) {\n"
        "                xv = *reinterpret_cast<const device float4 *>(xr + gd);\n"
        "                yv = *reinterpret_cast<const device float4 *>(yr + gd);\n"
        "            } else {\n"
        "                if (lr < P.r_count) {\n"
        "                    if (d_aligned4 && gd + 4u <= d) {\n"
        "                        xv = *reinterpret_cast<const device float4 *>(xr + gd);\n"
        "                    } else {\n"
        "                        if (gd + 0u < d) xv.x = xr[gd + 0u];\n"
        "                        if (gd + 1u < d) xv.y = xr[gd + 1u];\n"
        "                        if (gd + 2u < d) xv.z = xr[gd + 2u];\n"
        "                        if (gd + 3u < d) xv.w = xr[gd + 3u];\n"
        "                    }\n"
        "                }\n"
        "                if (cc_l < c_cnt) {\n"
        "                    if (d_aligned4 && gd + 4u <= d) {\n"
        "                        yv = *reinterpret_cast<const device float4 *>(yr + gd);\n"
        "                    } else {\n"
        "                        if (gd + 0u < d) yv.x = yr[gd + 0u];\n"
        "                        if (gd + 1u < d) yv.y = yr[gd + 1u];\n"
        "                        if (gd + 2u < d) yv.z = yr[gd + 2u];\n"
        "                        if (gd + 3u < d) yv.w = yr[gd + 3u];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            *reinterpret_cast<threadgroup float4 *>(smem_a + r_l * 20u + d4) = xv;\n"
        "            *reinterpret_cast<threadgroup float4 *>(smem_b + r_l * 20u + d4) = yv;\n"
        "\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                simdgroup_load(a0, smem_a + (sg_r + 0u) * 20u + kk, 20u);\n"
        "                simdgroup_load(a1, smem_a + (sg_r + 8u) * 20u + kk, 20u);\n"
        "                simdgroup_load(b0, smem_b + (sg_c + 0u) * 20u + kk, 20u, ulong2(0, 0), true);\n"
        "                simdgroup_load(b1, smem_b + (sg_c + 8u) * 20u + kk, 20u, ulong2(0, 0), true);\n"
        "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "                simdgroup_load(b0, smem_b + (sg_c + 16u) * 20u + kk, 20u, ulong2(0, 0), true);\n"
        "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "                simdgroup_load(b1, smem_b + (sg_c + 24u) * 20u + kk, 20u, ulong2(0, 0), true);\n"
        "                simdgroup_multiply_accumulate(c02, a0, b0, c02);\n"
        "                simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
        "                simdgroup_multiply_accumulate(c03, a0, b1, c03);\n"
        "                simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        const uint col_base = c0 + sg_c + c_grp;\n"
        "        // Half 0: rows sg_r + 0..7\n"
        "        simdgroup_store(c00, smem_s +  0u, 33u);\n"
        "        simdgroup_store(c01, smem_s +  8u, 33u);\n"
        "        simdgroup_store(c02, smem_s + 16u, 33u);\n"
        "        simdgroup_store(c03, smem_s + 24u, 33u);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        {\n"
        "            const threadgroup float *dr = smem_s + r8 * 33u + c_grp;\n"
        "            float zv[8];\n"
        "            float tm = -INFINITY;\n"
        "            if (full_c && metric == 0u) {\n"
        "                for (uint u = 0u; u < 8u; u++) {\n"
        "                    float cv = max(0.0f, fma(-2.0f, dr[u], rn0 + tg_cn[sg_c + c_grp + u]));\n"
        "                    float z = fma(-cv, ie, tg_cv[sg_c + c_grp + u]);\n"
        "                    zv[u] = z;\n"
        "                    tm = max(tm, z);\n"
        "                }\n"
        "            } else {\n"
        "                for (uint u = 0u; u < 8u; u++) {\n"
        "                    uint gj = col_base + u;\n"
        "                    if (gj < c_cnt) {\n"
        "                        float cv = ot_cost_val(dr[u], rn0, tg_cn[sg_c + c_grp + u], metric);\n"
        "                        float z = fma(-cv, ie, tg_cv[sg_c + c_grp + u]);\n"
        "                        zv[u] = z;\n"
        "                        tm = max(tm, z);\n"
        "                    } else {\n"
        "                        zv[u] = -INFINITY;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            tm = max(tm, simd_shuffle_xor(tm, 1u));\n"
        "            tm = max(tm, simd_shuffle_xor(tm, 2u));\n"
        "            float nm = max(m0, tm);\n"
        "            if (l0 > 0.0f && nm > m0) l0 *= exp2(m0 - nm);\n"
        "            float ts = 0.0f;\n"
        "            if (full_c) {\n"
        "                ts = (exp2(zv[0] - nm) + exp2(zv[1] - nm)) +\n"
        "                     (exp2(zv[2] - nm) + exp2(zv[3] - nm)) +\n"
        "                     (exp2(zv[4] - nm) + exp2(zv[5] - nm)) +\n"
        "                     (exp2(zv[6] - nm) + exp2(zv[7] - nm));\n"
        "            } else if (isfinite(nm)) {\n"
        "                for (uint u = 0u; u < 8u; u++) {\n"
        "                    if (col_base + u < c_cnt) ts += exp2(zv[u] - nm);\n"
        "                }\n"
        "            }\n"
        "            ts += simd_shuffle_xor(ts, 1u);\n"
        "            ts += simd_shuffle_xor(ts, 2u);\n"
        "            m0 = nm;\n"
        "            l0 += ts;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Half 1: rows sg_r + 8..15\n"
        "        simdgroup_store(c10, smem_s +  0u, 33u);\n"
        "        simdgroup_store(c11, smem_s +  8u, 33u);\n"
        "        simdgroup_store(c12, smem_s + 16u, 33u);\n"
        "        simdgroup_store(c13, smem_s + 24u, 33u);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        {\n"
        "            const threadgroup float *dr = smem_s + r8 * 33u + c_grp;\n"
        "            float zv[8];\n"
        "            float tm = -INFINITY;\n"
        "            if (full_c && metric == 0u) {\n"
        "                for (uint u = 0u; u < 8u; u++) {\n"
        "                    float cv = max(0.0f, fma(-2.0f, dr[u], rn1 + tg_cn[sg_c + c_grp + u]));\n"
        "                    float z = fma(-cv, ie, tg_cv[sg_c + c_grp + u]);\n"
        "                    zv[u] = z;\n"
        "                    tm = max(tm, z);\n"
        "                }\n"
        "            } else {\n"
        "                for (uint u = 0u; u < 8u; u++) {\n"
        "                    uint gj = col_base + u;\n"
        "                    if (gj < c_cnt) {\n"
        "                        float cv = ot_cost_val(dr[u], rn1, tg_cn[sg_c + c_grp + u], metric);\n"
        "                        float z = fma(-cv, ie, tg_cv[sg_c + c_grp + u]);\n"
        "                        zv[u] = z;\n"
        "                        tm = max(tm, z);\n"
        "                    } else {\n"
        "                        zv[u] = -INFINITY;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            tm = max(tm, simd_shuffle_xor(tm, 1u));\n"
        "            tm = max(tm, simd_shuffle_xor(tm, 2u));\n"
        "            float nm = max(m1, tm);\n"
        "            if (l1 > 0.0f && nm > m1) l1 *= exp2(m1 - nm);\n"
        "            float ts = 0.0f;\n"
        "            if (full_c) {\n"
        "                ts = (exp2(zv[0] - nm) + exp2(zv[1] - nm)) +\n"
        "                     (exp2(zv[2] - nm) + exp2(zv[3] - nm)) +\n"
        "                     (exp2(zv[4] - nm) + exp2(zv[5] - nm)) +\n"
        "                     (exp2(zv[6] - nm) + exp2(zv[7] - nm));\n"
        "            } else if (isfinite(nm)) {\n"
        "                for (uint u = 0u; u < 8u; u++) {\n"
        "                    if (col_base + u < c_cnt) ts += exp2(zv[u] - nm);\n"
        "                }\n"
        "            }\n"
        "            ts += simd_shuffle_xor(ts, 1u);\n"
        "            ts += simd_shuffle_xor(ts, 2u);\n"
        "            m1 = nm;\n"
        "            l1 += ts;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Cross-simdgroup merge (odd sg -> even sg) for each row.\n"
        "    if ((sg & 1u) != 0u && (sgl & 3u) == 0u) {\n"
        "        uint r0_idx = sg_r + r8;\n"
        "        uint r1_idx = sg_r + 8u + r8;\n"
        "        smem[r0_idx * 2u + 0u] = m0;\n"
        "        smem[r0_idx * 2u + 1u] = l0;\n"
        "        smem[r1_idx * 2u + 0u] = m1;\n"
        "        smem[r1_idx * 2u + 1u] = l1;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float my_err = 0.0f;\n"
        "    if ((sg & 1u) == 0u && (sgl & 3u) == 0u) {\n"
        "        uint rows_idx[2] = { sg_r + r8, sg_r + 8u + r8 };\n"
        "        float ms[2] = { m0, m1 };\n"
        "        float ls[2] = { l0, l1 };\n"
        "        for (uint h = 0u; h < 2u; h++) {\n"
        "            uint lr = r_base + rows_idx[h];\n"
        "            if (lr >= P.r_count) continue;\n"
        "            float ma = ms[h], la = ls[h];\n"
        "            float mb = smem[rows_idx[h] * 2u + 0u];\n"
        "            float lb = smem[rows_idx[h] * 2u + 1u];\n"
        "            float mf = max(ma, mb);\n"
        "            float lf = 0.0f;\n"
        "            if (la > 0.0f) lf += la * exp2(ma - mf);\n"
        "            if (lb > 0.0f) lf += lb * exp2(mb - mf);\n"
        "            float lse2 = mf + log2(lf);\n"
        "            uint gi = P.r_start + lr;\n"
        "            if (P.compute_err != 0u) {\n"
        "                float old_u = out_u[gi];\n"
        "                float w = row_w[gi];\n"
        "                float rsum = w * exp2(fma(old_u, P.inv_eps_l2, lse2));\n"
        "                float tgt = (P.rho > 0.0f) ? (w * exp(-old_u / P.rho)) : w;\n"
        "                my_err += fabs(rsum - tgt);\n"
        "            }\n"
        "            out_u[gi] = P.scale_out * lse2;\n"
        "        }\n"
        "    }\n"
        "    if (P.compute_err != 0u) {\n"
        "        float sg_e = simd_sum(my_err);\n"
        "        if (sgl == 0u) smem[256u + sg] = sg_e;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float tot = 0.0f;\n"
        "            for (uint s = 0u; s < 8u; s++) tot += smem[256u + s];\n"
        "            err_part[tgid] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// High-occupancy register-resident Flash-Sinkhorn for d <= 64:\n"
        "// 128 threads = 4 SGs x 8 rows = 32 rows/TG, X loaded ONCE into q0..q7,\n"
        "// BC = 32, 13.7 KiB TG SRAM (2+ TGs/core!), ONLY 2 TG barriers per tile!\n"
        "kernel void ot_flash_lse_d64_f32(\n"
        "    const device float *P_row [[buffer(0)]],\n"
        "    const device float *P_col [[buffer(1)]],\n"
        "    const device float *row_norm [[buffer(2)]],\n"
        "    const device float *col_norm [[buffer(3)]],\n"
        "    const device float *col_vec [[buffer(4)]],\n"
        "    const device float *row_w [[buffer(5)]],\n"
        "    device float *out_u [[buffer(6)]],\n"
        "    device float *err_part [[buffer(7)]],\n"
        "    const device SkState *st [[buffer(8)]],\n"
        "    constant FlashP &P [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (P.check_conv != 0u && st->converged != 0u) return;\n"
        "    const uint r_base = tgid * 32u;\n"
        "    if (r_base >= P.r_count) return;\n"
        "    threadgroup float smem_y[32 * 68];\n"
        "    threadgroup float smem_s[4 * 32 * 9];\n"
        "    threadgroup float tg_rn[32], tg_cn[32], tg_cv[32], tg_err[4];\n"
        "\n"
        "    const uint d = P.d;\n"
        "    const uint c_cnt = P.c_count;\n"
        "    const uint sg_r = sg * 8u;\n"
        "    const uint r8 = sgl & 7u;\n"
        "    const uint grp = sgl >> 3;\n"
        "    const uint c_grp = grp * 8u;\n"
        "    const bool d_eq64 = (d == 64u);\n"
        "    const bool d_al4 = ((d & 3u) == 0u);\n"
        "    const uint r_l = lid >> 2;\n"
        "    const uint d4_base = (lid & 3u) << 2;\n"
        "\n"
        "    if (lid < 32u) {\n"
        "        uint lr = r_base + lid;\n"
        "        tg_rn[lid] = (lr < P.r_count) ? row_norm[P.r_start + lr] : 0.0f;\n"
        "    }\n"
        "    // Stage X[r_base..r_base+31, 0..d) ONCE into smem_y -> q0..q7 (transposed!).\n"
        "    {\n"
        "        uint lr = r_base + r_l;\n"
        "        threadgroup float *dst = smem_y + r_l * 68u;\n"
        "        if (lr < P.r_count) {\n"
        "            const device float *xr = P_row + (ulong)(P.r_start + lr) * d;\n"
        "            if (d_eq64) {\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base +  0u) = *reinterpret_cast<const device float4 *>(xr + d4_base +  0u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 16u) = *reinterpret_cast<const device float4 *>(xr + d4_base + 16u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 32u) = *reinterpret_cast<const device float4 *>(xr + d4_base + 32u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 48u) = *reinterpret_cast<const device float4 *>(xr + d4_base + 48u);\n"
        "            } else {\n"
        "                for (uint q = d4_base; q < 64u; q += 16u) {\n"
        "                    float4 v = float4(0.0f);\n"
        "                    if (d_al4 && q + 4u <= d) v = *reinterpret_cast<const device float4 *>(xr + q);\n"
        "                    else {\n"
        "                        if (q + 0u < d) v.x = xr[q + 0u];\n"
        "                        if (q + 1u < d) v.y = xr[q + 1u];\n"
        "                        if (q + 2u < d) v.z = xr[q + 2u];\n"
        "                        if (q + 3u < d) v.w = xr[q + 3u];\n"
        "                    }\n"
        "                    *reinterpret_cast<threadgroup float4 *>(dst + q) = v;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            *reinterpret_cast<threadgroup float4 *>(dst + d4_base +  0u) = float4(0.0f);\n"
        "            *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 16u) = float4(0.0f);\n"
        "            *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 32u) = float4(0.0f);\n"
        "            *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 48u) = float4(0.0f);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    simdgroup_float8x8 q0, q1, q2, q3, q4, q5, q6, q7;\n"
        "    simdgroup_load(q0, smem_y + sg_r * 68u +  0u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q1, smem_y + sg_r * 68u +  8u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q2, smem_y + sg_r * 68u + 16u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q3, smem_y + sg_r * 68u + 24u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q4, smem_y + sg_r * 68u + 32u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q5, smem_y + sg_r * 68u + 40u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q6, smem_y + sg_r * 68u + 48u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q7, smem_y + sg_r * 68u + 56u, 68u, ulong2(0, 0), true);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const float my_rn = tg_rn[sg_r + r8];\n"
        "    const float ie = P.inv_eps_l2;\n"
        "    const uint metric = P.metric;\n"
        "    float mv = -INFINITY, lv = 0.0f;\n"
        "    threadgroup float *my_s = smem_s + sg * (32u * 9u);\n"
        "\n"
        "    for (uint c0 = 0u; c0 < c_cnt; c0 += 32u) {\n"
        "        const bool full_c = (c0 + 32u <= c_cnt);\n"
        "        if (lid < 32u) {\n"
        "            uint cc = c0 + lid;\n"
        "            tg_cn[lid] = (cc < c_cnt) ? col_norm[cc] : 0.0f;\n"
        "            tg_cv[lid] = (cc < c_cnt) ? col_vec[cc] : -1e30f;\n"
        "        }\n"
        "        {\n"
        "            uint cc = c0 + r_l;\n"
        "            threadgroup float *dst = smem_y + r_l * 68u;\n"
        "            if (full_c && d_eq64) {\n"
        "                const device float *yr = P_col + (ulong)cc * 64u;\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base +  0u) = *reinterpret_cast<const device float4 *>(yr + d4_base +  0u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 16u) = *reinterpret_cast<const device float4 *>(yr + d4_base + 16u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 32u) = *reinterpret_cast<const device float4 *>(yr + d4_base + 32u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 48u) = *reinterpret_cast<const device float4 *>(yr + d4_base + 48u);\n"
        "            } else if (cc < c_cnt) {\n"
        "                const device float *yr = P_col + (ulong)cc * d;\n"
        "                for (uint q = d4_base; q < 64u; q += 16u) {\n"
        "                    float4 v = float4(0.0f);\n"
        "                    if (d_al4 && q + 4u <= d) v = *reinterpret_cast<const device float4 *>(yr + q);\n"
        "                    else {\n"
        "                        if (q + 0u < d) v.x = yr[q + 0u];\n"
        "                        if (q + 1u < d) v.y = yr[q + 1u];\n"
        "                        if (q + 2u < d) v.z = yr[q + 2u];\n"
        "                        if (q + 3u < d) v.w = yr[q + 3u];\n"
        "                    }\n"
        "                    *reinterpret_cast<threadgroup float4 *>(dst + q) = v;\n"
        "                }\n"
        "            } else {\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base +  0u) = float4(0.0f);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 16u) = float4(0.0f);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 32u) = float4(0.0f);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 48u) = float4(0.0f);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);\n"
        "        simdgroup_float8x8 y0, y1, y2, y3;\n"
        "        #define OT_D64_KSTEP(OFF, QMAT) \\\n"
        "            simdgroup_load(y0, smem_y +  0u * 68u + (OFF), 68u); \\\n"
        "            simdgroup_load(y1, smem_y +  8u * 68u + (OFF), 68u); \\\n"
        "            simdgroup_multiply_accumulate(s0, y0, (QMAT), s0); \\\n"
        "            simdgroup_load(y2, smem_y + 16u * 68u + (OFF), 68u); \\\n"
        "            simdgroup_multiply_accumulate(s1, y1, (QMAT), s1); \\\n"
        "            simdgroup_load(y3, smem_y + 24u * 68u + (OFF), 68u); \\\n"
        "            simdgroup_multiply_accumulate(s2, y2, (QMAT), s2); \\\n"
        "            simdgroup_multiply_accumulate(s3, y3, (QMAT), s3)\n"
        "        OT_D64_KSTEP( 0u, q0);\n"
        "        if (d >  8u) { OT_D64_KSTEP( 8u, q1); }\n"
        "        if (d > 16u) { OT_D64_KSTEP(16u, q2); }\n"
        "        if (d > 24u) { OT_D64_KSTEP(24u, q3); }\n"
        "        if (d > 32u) { OT_D64_KSTEP(32u, q4); }\n"
        "        if (d > 40u) { OT_D64_KSTEP(40u, q5); }\n"
        "        if (d > 48u) { OT_D64_KSTEP(48u, q6); }\n"
        "        if (d > 56u) { OT_D64_KSTEP(56u, q7); }\n"
        "        #undef OT_D64_KSTEP\n"
        "\n"
        "        simdgroup_store(s0, my_s +  0u * 9u, 9u);\n"
        "        simdgroup_store(s1, my_s +  8u * 9u, 9u);\n"
        "        simdgroup_store(s2, my_s + 16u * 9u, 9u);\n"
        "        simdgroup_store(s3, my_s + 24u * 9u, 9u);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        float zv[8];\n"
        "        float tm = -INFINITY;\n"
        "        if (full_c && metric == 0u) {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float dp = my_s[(c_grp + u) * 9u + r8];\n"
        "                float cv = max(0.0f, fma(-2.0f, dp, my_rn + tg_cn[c_grp + u]));\n"
        "                float z = fma(-cv, ie, tg_cv[c_grp + u]);\n"
        "                zv[u] = z;\n"
        "                tm = max(tm, z);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                if (c0 + c_grp + u < c_cnt) {\n"
        "                    float dp = my_s[(c_grp + u) * 9u + r8];\n"
        "                    float cv = ot_cost_val(dp, my_rn, tg_cn[c_grp + u], metric);\n"
        "                    float z = fma(-cv, ie, tg_cv[c_grp + u]);\n"
        "                    zv[u] = z;\n"
        "                    tm = max(tm, z);\n"
        "                } else {\n"
        "                    zv[u] = -INFINITY;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        tm = max(tm, simd_shuffle_xor(tm, 8u));\n"
        "        tm = max(tm, simd_shuffle_xor(tm, 16u));\n"
        "        float nm = max(mv, tm);\n"
        "        if (lv > 0.0f && nm > mv) lv *= exp2(mv - nm);\n"
        "        float ts = 0.0f;\n"
        "        if (full_c) {\n"
        "            ts = (exp2(zv[0] - nm) + exp2(zv[1] - nm)) +\n"
        "                 (exp2(zv[2] - nm) + exp2(zv[3] - nm)) +\n"
        "                 (exp2(zv[4] - nm) + exp2(zv[5] - nm)) +\n"
        "                 (exp2(zv[6] - nm) + exp2(zv[7] - nm));\n"
        "        } else if (isfinite(nm)) {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                if (c0 + c_grp + u < c_cnt) ts += exp2(zv[u] - nm);\n"
        "            }\n"
        "        }\n"
        "        ts += simd_shuffle_xor(ts, 8u);\n"
        "        ts += simd_shuffle_xor(ts, 16u);\n"
        "        mv = nm;\n"
        "        lv += ts;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float my_err = 0.0f;\n"
        "    if (grp == 0u) {\n"
        "        uint lr = r_base + sg_r + r8;\n"
        "        if (lr < P.r_count) {\n"
        "            float lse2 = mv + log2(lv);\n"
        "            uint gi = P.r_start + lr;\n"
        "            if (P.compute_err != 0u) {\n"
        "                float old_u = out_u[gi];\n"
        "                float w = row_w[gi];\n"
        "                float rsum = w * exp2(fma(old_u, ie, lse2));\n"
        "                float tgt = (P.rho > 0.0f) ? (w * exp(-old_u / P.rho)) : w;\n"
        "                my_err = fabs(rsum - tgt);\n"
        "            }\n"
        "            out_u[gi] = P.scale_out * lse2;\n"
        "        }\n"
        "    }\n"
        "    if (P.compute_err != 0u) {\n"
        "        float sg_e = simd_sum(my_err);\n"
        "        if (sgl == 0u) tg_err[sg] = sg_e;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            err_part[tgid] = tg_err[0] + tg_err[1] + tg_err[2] + tg_err[3];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// One-pass Flash <P, C> + marginal L1 + total mass reduction.\n"
        "kernel void ot_flash_cost_64x64_f32(\n"
        "    const device float *X [[buffer(0)]],\n"
        "    const device float *Y [[buffer(1)]],\n"
        "    const device float *x_norm [[buffer(2)]],\n"
        "    const device float *y_norm [[buffer(3)]],\n"
        "    const device float *log2_a [[buffer(4)]],\n"
        "    const device float *log2_b [[buffer(5)]],\n"
        "    const device float *a_w [[buffer(6)]],\n"
        "    const device float *f_pot [[buffer(7)]],\n"
        "    const device float *g_pot [[buffer(8)]],\n"
        "    device float *part_out [[buffer(9)]], // [ntg * 6]: tc(hi,lo), err(hi,lo), mass(hi,lo)\n"
        "    constant FlashP &P [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float smem[2128];\n"
        "    threadgroup float tg_rn[64], tg_cn[64], tg_gv[64], tg_bi[64];\n"
        "    const uint r_base = tgid * 64u;\n"
        "    if (r_base >= P.r_count) return;\n"
        "    const uint d = P.d;\n"
        "    const uint c_cnt = P.c_count;\n"
        "    const uint sg_r = (sg >> 1) * 16u;\n"
        "    const uint sg_c = (sg & 1u) * 32u;\n"
        "    const uint r8 = sgl >> 2;\n"
        "    const uint c_grp = (sgl & 3u) * 8u;\n"
        "    const bool d_aligned4 = ((d & 3u) == 0u);\n"
        "\n"
        "    if (lid < 64u) {\n"
        "        uint lr = r_base + lid;\n"
        "        if (lr < P.r_count) {\n"
        "            uint gi = P.r_start + lr;\n"
        "            tg_rn[lid] = x_norm[gi];\n"
        "            tg_bi[lid] = fma(f_pot[gi], P.inv_eps_l2, log2_a[gi]);\n"
        "        } else {\n"
        "            tg_rn[lid] = 0.0f;\n"
        "            tg_bi[lid] = -1e30f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const float rn0 = tg_rn[sg_r + r8], bi0 = tg_bi[sg_r + r8];\n"
        "    const float rn1 = tg_rn[sg_r + 8u + r8], bi1 = tg_bi[sg_r + 8u + r8];\n"
        "    float2 tc_acc = float2(0.0f), rs0 = float2(0.0f), rs1 = float2(0.0f);\n"
        "    threadgroup float *smem_a = smem;\n"
        "    threadgroup float *smem_b = smem + 1088u;\n"
        "    threadgroup float *smem_s = smem + sg * 264u;\n"
        "\n"
        "    for (uint c0 = 0u; c0 < c_cnt; c0 += 64u) {\n"
        "        if (lid < 64u) {\n"
        "            uint cc = c0 + lid;\n"
        "            tg_cn[lid] = (cc < c_cnt) ? y_norm[cc] : 0.0f;\n"
        "            tg_gv[lid] = (cc < c_cnt) ? fma(g_pot[cc], P.inv_eps_l2, log2_b[cc]) : -1e30f;\n"
        "        }\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
        "        simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
        "        const uint r_l = lid >> 2;\n"
        "        const uint d4 = (lid & 3u) << 2;\n"
        "        const uint lr = r_base + r_l;\n"
        "        const uint cc_l = c0 + r_l;\n"
        "        for (uint d0 = 0u; d0 < d; d0 += 16u) {\n"
        "            const uint gd = d0 + d4;\n"
        "            float4 xv = float4(0.0f);\n"
        "            if (lr < P.r_count) {\n"
        "                const device float *xr = X + (ulong)(P.r_start + lr) * d;\n"
        "                if (d_aligned4 && gd + 4u <= d) {\n"
        "                    xv = *reinterpret_cast<const device float4 *>(xr + gd);\n"
        "                } else {\n"
        "                    if (gd + 0u < d) xv.x = xr[gd + 0u];\n"
        "                    if (gd + 1u < d) xv.y = xr[gd + 1u];\n"
        "                    if (gd + 2u < d) xv.z = xr[gd + 2u];\n"
        "                    if (gd + 3u < d) xv.w = xr[gd + 3u];\n"
        "                }\n"
        "            }\n"
        "            threadgroup float *da = smem_a + r_l * 17u + d4;\n"
        "            da[0] = xv.x; da[1] = xv.y; da[2] = xv.z; da[3] = xv.w;\n"
        "            float4 yv = float4(0.0f);\n"
        "            if (cc_l < c_cnt) {\n"
        "                const device float *yr = Y + (ulong)cc_l * d;\n"
        "                if (d_aligned4 && gd + 4u <= d) {\n"
        "                    yv = *reinterpret_cast<const device float4 *>(yr + gd);\n"
        "                } else {\n"
        "                    if (gd + 0u < d) yv.x = yr[gd + 0u];\n"
        "                    if (gd + 1u < d) yv.y = yr[gd + 1u];\n"
        "                    if (gd + 2u < d) yv.z = yr[gd + 2u];\n"
        "                    if (gd + 3u < d) yv.w = yr[gd + 3u];\n"
        "                }\n"
        "            }\n"
        "            smem_b[(d4 + 0u) * 65u + r_l] = yv.x;\n"
        "            smem_b[(d4 + 1u) * 65u + r_l] = yv.y;\n"
        "            smem_b[(d4 + 2u) * 65u + r_l] = yv.z;\n"
        "            smem_b[(d4 + 3u) * 65u + r_l] = yv.w;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                simdgroup_load(a0, smem_a + (sg_r + 0u) * 17u + kk, 17u);\n"
        "                simdgroup_load(a1, smem_a + (sg_r + 8u) * 17u + kk, 17u);\n"
        "                simdgroup_load(b0, smem_b + kk * 65u + sg_c + 0u, 65u);\n"
        "                simdgroup_load(b1, smem_b + kk * 65u + sg_c + 8u, 65u);\n"
        "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "                simdgroup_load(b0, smem_b + kk * 65u + sg_c + 16u, 65u);\n"
        "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "                simdgroup_load(b1, smem_b + kk * 65u + sg_c + 24u, 65u);\n"
        "                simdgroup_multiply_accumulate(c02, a0, b0, c02);\n"
        "                simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
        "                simdgroup_multiply_accumulate(c03, a0, b1, c03);\n"
        "                simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        const uint col_base = c0 + sg_c + c_grp;\n"
        "        simdgroup_store(c00, smem_s + 0u, 33u);\n"
        "        simdgroup_store(c01, smem_s + 8u, 33u);\n"
        "        simdgroup_store(c02, smem_s + 16u, 33u);\n"
        "        simdgroup_store(c03, smem_s + 24u, 33u);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (r_base + sg_r + r8 < P.r_count) {\n"
        "            const threadgroup float *dr = smem_s + r8 * 33u + c_grp;\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                if (col_base + u < c_cnt) {\n"
        "                    float cv = ot_cost_val(dr[u], rn0, tg_cn[sg_c + c_grp + u], P.metric);\n"
        "                    float ex = bi0 + tg_gv[sg_c + c_grp + u] - cv * P.inv_eps_l2;\n"
        "                    if (ex > -126.0f) {\n"
        "                        float pij = exp2(ex);\n"
        "                        rs0 = dd_add(rs0, pij);\n"
        "                        tc_acc = dd_add(tc_acc, pij * cv);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        simdgroup_store(c10, smem_s + 0u, 33u);\n"
        "        simdgroup_store(c11, smem_s + 8u, 33u);\n"
        "        simdgroup_store(c12, smem_s + 16u, 33u);\n"
        "        simdgroup_store(c13, smem_s + 24u, 33u);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (r_base + sg_r + 8u + r8 < P.r_count) {\n"
        "            const threadgroup float *dr = smem_s + r8 * 33u + c_grp;\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                if (col_base + u < c_cnt) {\n"
        "                    float cv = ot_cost_val(dr[u], rn1, tg_cn[sg_c + c_grp + u], P.metric);\n"
        "                    float ex = bi1 + tg_gv[sg_c + c_grp + u] - cv * P.inv_eps_l2;\n"
        "                    if (ex > -126.0f) {\n"
        "                        float pij = exp2(ex);\n"
        "                        rs1 = dd_add(rs1, pij);\n"
        "                        tc_acc = dd_add(tc_acc, pij * cv);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Sum row masses across 4 partner threads, then across even/odd sg.\n"
        "    float r0_s = rs0.x + simd_shuffle_xor(rs0.x, 1u);\n"
        "    r0_s += simd_shuffle_xor(r0_s, 2u);\n"
        "    float r1_s = rs1.x + simd_shuffle_xor(rs1.x, 1u);\n"
        "    r1_s += simd_shuffle_xor(r1_s, 2u);\n"
        "    if ((sg & 1u) != 0u && (sgl & 3u) == 0u) {\n"
        "        smem[sg_r + r8] = r0_s;\n"
        "        smem[sg_r + 8u + r8] = r1_s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float my_err = 0.0f, my_mass = 0.0f;\n"
        "    if ((sg & 1u) == 0u && (sgl & 3u) == 0u) {\n"
        "        uint lr0 = r_base + sg_r + r8;\n"
        "        if (lr0 < P.r_count) {\n"
        "            float tot0 = r0_s + smem[sg_r + r8];\n"
        "            uint gi = P.r_start + lr0;\n"
        "            float tgt = (P.rho > 0.0f) ? (a_w[gi] * exp(-f_pot[gi] / P.rho)) : a_w[gi];\n"
        "            my_err += fabs(tot0 - tgt);\n"
        "            my_mass += tot0;\n"
        "        }\n"
        "        uint lr1 = r_base + sg_r + 8u + r8;\n"
        "        if (lr1 < P.r_count) {\n"
        "            float tot1 = r1_s + smem[sg_r + 8u + r8];\n"
        "            uint gi = P.r_start + lr1;\n"
        "            float tgt = (P.rho > 0.0f) ? (a_w[gi] * exp(-f_pot[gi] / P.rho)) : a_w[gi];\n"
        "            my_err += fabs(tot1 - tgt);\n"
        "            my_mass += tot1;\n"
        "        }\n"
        "    }\n"
        "    float s_tc_hi = simd_sum(tc_acc.x), s_tc_lo = simd_sum(tc_acc.y);\n"
        "    float s_er = simd_sum(my_err), s_ms = simd_sum(my_mass);\n"
        "    if (sgl == 0u) {\n"
        "        smem[128u + sg * 4u + 0u] = s_tc_hi;\n"
        "        smem[128u + sg * 4u + 1u] = s_tc_lo;\n"
        "        smem[128u + sg * 4u + 2u] = s_er;\n"
        "        smem[128u + sg * 4u + 3u] = s_ms;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tc = float2(0.0f), er = float2(0.0f), ms = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            tc = dd_add2(tc, float2(smem[128u + s * 4u + 0u], smem[128u + s * 4u + 1u]));\n"
        "            er = dd_add(er, smem[128u + s * 4u + 2u]);\n"
        "            ms = dd_add(ms, smem[128u + s * 4u + 3u]);\n"
        "        }\n"
        "        part_out[tgid * 6u + 0u] = tc.x;\n"
        "        part_out[tgid * 6u + 1u] = tc.y;\n"
        "        part_out[tgid * 6u + 2u] = er.x;\n"
        "        part_out[tgid * 6u + 3u] = er.y;\n"
        "        part_out[tgid * 6u + 4u] = ms.x;\n"
        "        part_out[tgid * 6u + 5u] = ms.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ot_sk_err_reduce_f32(\n"
        "    const device float *err_part [[buffer(0)]],\n"
        "    device SkState *st [[buffer(1)]],\n"
        "    constant uint4 &info [[buffer(2)]], // x=n_part, y=iter_idx, z=fixed\n"
        "    constant float &tol [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    threadgroup float red[8];\n"
        "    float acc = 0.0f;\n"
        "    for (uint i = lid; i < info.x; i += 256u) acc += err_part[i];\n"
        "    acc = simd_sum(acc);\n"
        "    if ((lid & 31u) == 0u) red[lid >> 5] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float tot = 0.0f;\n"
        "        for (uint s = 0u; s < 8u; s++) tot += red[s];\n"
        "        st->err_l1 = tot;\n"
        "        st->iters_done = info.y;\n"
        "        if (info.z == 0u && tot <= tol) {\n"
        "            st->converged = 1u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ot_sk_finalize_f32(\n"
        "    const device float *part_in [[buffer(0)]],\n"
        "    const device float *a [[buffer(1)]],\n"
        "    const device float *b [[buffer(2)]],\n"
        "    const device float *f [[buffer(3)]],\n"
        "    const device float *g [[buffer(4)]],\n"
        "    device SkState *st [[buffer(5)]],\n"
        "    device float *summary_out [[buffer(6)]],\n"
        "    constant uint4 &info [[buffer(7)]], // x=n_part, y=n, z=m, w=summary_mode\n"
        "    constant float4 &fp [[buffer(8)]],  // x=eps, y=rho, z=max_iters, w=0\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sh[8 * 8];\n"
        "    float2 tc = float2(0.0f), er = float2(0.0f), ms = float2(0.0f);\n"
        "    for (uint i = lid; i < info.x; i += 256u) {\n"
        "        tc = dd_add2(tc, float2(part_in[i * 6u + 0u], part_in[i * 6u + 1u]));\n"
        "        er = dd_add2(er, float2(part_in[i * 6u + 2u], part_in[i * 6u + 3u]));\n"
        "        ms = dd_add2(ms, float2(part_in[i * 6u + 4u], part_in[i * 6u + 5u]));\n"
        "    }\n"
        "    float2 da = float2(0.0f), db = float2(0.0f), sa = float2(0.0f), sb = float2(0.0f);\n"
        "    const float rho = fp.y;\n"
        "    for (uint i = lid; i < info.y; i += 256u) {\n"
        "        float av = a[i];\n"
        "        sa = dd_add(sa, av);\n"
        "        if (rho > 0.0f) da = dd_add(da, -rho * av * (exp(-f[i] / rho) - 1.0f));\n"
        "        else da = dd_add(da, av * f[i]);\n"
        "    }\n"
        "    for (uint j = lid; j < info.z; j += 256u) {\n"
        "        float bv = b[j];\n"
        "        sb = dd_add(sb, bv);\n"
        "        if (rho > 0.0f) db = dd_add(db, -rho * bv * (exp(-g[j] / rho) - 1.0f));\n"
        "        else db = dd_add(db, bv * g[j]);\n"
        "    }\n"
        "    float s0 = simd_sum(tc.x), s1 = simd_sum(tc.y);\n"
        "    float s2 = simd_sum(er.x), s3 = simd_sum(ms.x);\n"
        "    float s4 = simd_sum(da.x), s5 = simd_sum(db.x);\n"
        "    float s6 = simd_sum(sa.x), s7 = simd_sum(sb.x);\n"
        "    uint sg = lid >> 5;\n"
        "    if ((lid & 31u) == 0u) {\n"
        "        sh[sg * 8u + 0u] = s0; sh[sg * 8u + 1u] = s1;\n"
        "        sh[sg * 8u + 2u] = s2; sh[sg * 8u + 3u] = s3;\n"
        "        sh[sg * 8u + 4u] = s4; sh[sg * 8u + 5u] = s5;\n"
        "        sh[sg * 8u + 6u] = s6; sh[sg * 8u + 7u] = s7;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 t_tc = float2(0.0f), t_er = float2(0.0f), t_ms = float2(0.0f);\n"
        "        float2 t_da = float2(0.0f), t_db = float2(0.0f);\n"
        "        float t_sa = 0.0f, t_sb = 0.0f;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            t_tc = dd_add2(t_tc, float2(sh[s * 8u + 0u], sh[s * 8u + 1u]));\n"
        "            t_er = dd_add(t_er, sh[s * 8u + 2u]);\n"
        "            t_ms = dd_add(t_ms, sh[s * 8u + 3u]);\n"
        "            t_da = dd_add(t_da, sh[s * 8u + 4u]);\n"
        "            t_db = dd_add(t_db, sh[s * 8u + 5u]);\n"
        "            t_sa += sh[s * 8u + 6u];\n"
        "            t_sb += sh[s * 8u + 7u];\n"
        "        }\n"
        "        float2 ent = dd_add2(t_da, t_db);\n"
        "        if (rho > 0.0f) {\n"
        "            ent = dd_add(ent, -fp.x * (t_ms.x - t_sa * t_sb));\n"
        "        }\n"
        "        st->transport_cost_hi = t_tc.x;\n"
        "        st->transport_cost_lo = t_tc.y;\n"
        "        st->plan_mass_hi = t_ms.x;\n"
        "        st->plan_mass_lo = t_ms.y;\n"
        "        st->entropic_cost_hi = ent.x;\n"
        "        st->entropic_cost_lo = ent.y;\n"
        "        st->err_l1 = t_er.x;\n"
        "        st->sum_a = t_sa;\n"
        "        st->sum_b = t_sb;\n"
        "        if (st->iters_done == 0u) st->iters_done = (uint)fp.z;\n"
        "        if (info.w != 0u) {\n"
        "            summary_out[0] = t_tc.x + t_tc.y;\n"
        "            summary_out[1] = ent.x + ent.y;\n"
        "            summary_out[2] = t_er.x;\n"
        "            summary_out[3] = (float)st->iters_done;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Dense-Cost Matrix Sinkhorn: 100% Coalesced Row & Row-Chunked Col LSE\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void ot_dense_lse_row_f32(\n"
        "    const device float *C [[buffer(0)]],\n"
        "    const device float *col_vec [[buffer(1)]],\n"
        "    const device float *a_w [[buffer(2)]],\n"
        "    device float *out_f [[buffer(3)]],\n"
        "    device float *err_part [[buffer(4)]],\n"
        "    const device SkState *st [[buffer(5)]],\n"
        "    constant DenseP &P [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (P.check_conv != 0u && st->converged != 0u) return;\n"
        "    threadgroup float tg_err[4];\n"
        "    const uint lr = tgid * 4u + sg;\n"
        "    float my_err = 0.0f;\n"
        "    if (lr < P.r_count) {\n"
        "        const uint gi = P.r_start + lr;\n"
        "        const uint m = P.m;\n"
        "        const device float *row = C + (ulong)gi * m;\n"
        "        const float ie = P.inv_eps_l2;\n"
        "        float mv = -INFINITY, lv = 0.0f;\n"
        "        if ((m & 3u) == 0u) {\n"
        "            for (uint j = sgl * 4u; j + 4u <= m; j += 128u) {\n"
        "                float4 cv = *reinterpret_cast<const device float4 *>(row + j);\n"
        "                float4 gv = *reinterpret_cast<const device float4 *>(col_vec + j);\n"
        "                float4 z = fma(-cv, float4(ie), gv);\n"
        "                float tm = max(max(z.x, z.y), max(z.z, z.w));\n"
        "                float nm = max(mv, tm);\n"
        "                if (lv > 0.0f && nm > mv) lv *= exp2(mv - nm);\n"
        "                float4 d = z - float4(nm);\n"
        "                lv += (d.x > -126.0f ? exp2(d.x) : 0.0f) +\n"
        "                      (d.y > -126.0f ? exp2(d.y) : 0.0f) +\n"
        "                      (d.z > -126.0f ? exp2(d.z) : 0.0f) +\n"
        "                      (d.w > -126.0f ? exp2(d.w) : 0.0f);\n"
        "                mv = nm;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint j = sgl; j < m; j += 32u) {\n"
        "                float z = fma(-row[j], ie, col_vec[j]);\n"
        "                float nm = max(mv, z);\n"
        "                if (lv > 0.0f && nm > mv) lv *= exp2(mv - nm);\n"
        "                float d = z - nm;\n"
        "                if (d > -126.0f) lv += exp2(d);\n"
        "                mv = nm;\n"
        "            }\n"
        "        }\n"
        "        float gm = simd_max(mv);\n"
        "        float gl = simd_sum(lv > 0.0f ? lv * exp2(mv - gm) : 0.0f);\n"
        "        if (sgl == 0u) {\n"
        "            float lse2 = gm + log2(gl);\n"
        "            if (P.compute_err != 0u) {\n"
        "                float old_f = out_f[gi];\n"
        "                float w = a_w[gi];\n"
        "                float rsum = w * exp2(fma(old_f, ie, lse2));\n"
        "                float tgt = (P.rho > 0.0f) ? (w * exp(-old_f / P.rho)) : w;\n"
        "                my_err = fabs(rsum - tgt);\n"
        "            }\n"
        "            out_f[gi] = P.scale_out * lse2;\n"
        "        }\n"
        "    }\n"
        "    if (P.compute_err != 0u) {\n"
        "        if (sgl == 0u) tg_err[sg] = my_err;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u && sgl == 0u) {\n"
        "            err_part[tgid] = tg_err[0] + tg_err[1] + tg_err[2] + tg_err[3];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 128 threads/TG: consecutive threads own consecutive columns -> 100% 128B coalesced!\n"
        "kernel void ot_dense_lse_col_chunk_f32(\n"
        "    const device float *C [[buffer(0)]],\n"
        "    const device float *row_vec [[buffer(1)]],\n"
        "    device float *out_g [[buffer(2)]],\n"
        "    device float2 *chunk_ml [[buffer(3)]],\n"
        "    const device SkState *st [[buffer(4)]],\n"
        "    constant DenseP &P [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (P.check_conv != 0u && st->converged != 0u) return;\n"
        "    const uint lc = tgid.x * 128u + lid;\n"
        "    if (lc >= P.c_count) return;\n"
        "    const uint gj = P.c_start + lc;\n"
        "    const uint chk = tgid.y;\n"
        "    const uint n = P.n;\n"
        "    const uint m = P.m;\n"
        "    const uint r0 = (uint)(((ulong)chk * n) / P.n_chunks);\n"
        "    const uint r1 = (uint)(((ulong)(chk + 1u) * n) / P.n_chunks);\n"
        "    const float ie = P.inv_eps_l2;\n"
        "    float mv = -INFINITY, lv = 0.0f;\n"
        "    uint i = r0;\n"
        "    for (; i + 4u <= r1; i += 4u) {\n"
        "        float z0 = fma(-C[(ulong)(i + 0u) * m + gj], ie, row_vec[i + 0u]);\n"
        "        float z1 = fma(-C[(ulong)(i + 1u) * m + gj], ie, row_vec[i + 1u]);\n"
        "        float z2 = fma(-C[(ulong)(i + 2u) * m + gj], ie, row_vec[i + 2u]);\n"
        "        float z3 = fma(-C[(ulong)(i + 3u) * m + gj], ie, row_vec[i + 3u]);\n"
        "        float tm = max(max(z0, z1), max(z2, z3));\n"
        "        float nm = max(mv, tm);\n"
        "        if (lv > 0.0f && nm > mv) lv *= exp2(mv - nm);\n"
        "        float d0 = z0 - nm, d1 = z1 - nm, d2 = z2 - nm, d3 = z3 - nm;\n"
        "        lv += (d0 > -126.0f ? exp2(d0) : 0.0f) +\n"
        "              (d1 > -126.0f ? exp2(d1) : 0.0f) +\n"
        "              (d2 > -126.0f ? exp2(d2) : 0.0f) +\n"
        "              (d3 > -126.0f ? exp2(d3) : 0.0f);\n"
        "        mv = nm;\n"
        "    }\n"
        "    for (; i < r1; i++) {\n"
        "        float z = fma(-C[(ulong)i * m + gj], ie, row_vec[i]);\n"
        "        float nm = max(mv, z);\n"
        "        if (lv > 0.0f && nm > mv) lv *= exp2(mv - nm);\n"
        "        float d = z - nm;\n"
        "        if (d > -126.0f) lv += exp2(d);\n"
        "        mv = nm;\n"
        "    }\n"
        "    if (P.n_chunks == 1u) {\n"
        "        out_g[gj] = P.scale_out * (mv + log2(lv));\n"
        "    } else {\n"
        "        chunk_ml[(ulong)chk * P.c_count + lc] = float2(mv, lv);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ot_dense_lse_col_merge_f32(\n"
        "    const device float2 *chunk_ml [[buffer(0)]],\n"
        "    device float *out_g [[buffer(1)]],\n"
        "    const device SkState *st [[buffer(2)]],\n"
        "    constant DenseP &P [[buffer(3)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    if (P.check_conv != 0u && st->converged != 0u) return;\n"
        "    if (tid >= P.c_count) return;\n"
        "    float mv = -INFINITY, lv = 0.0f;\n"
        "    for (uint chk = 0u; chk < P.n_chunks; chk++) {\n"
        "        float2 p = chunk_ml[(ulong)chk * P.c_count + tid];\n"
        "        float nm = max(mv, p.x);\n"
        "        float nl = 0.0f;\n"
        "        if (lv > 0.0f) nl += lv * exp2(mv - nm);\n"
        "        if (p.y > 0.0f) nl += p.y * exp2(p.x - nm);\n"
        "        mv = nm;\n"
        "        lv = nl;\n"
        "    }\n"
        "    out_g[P.c_start + tid] = P.scale_out * (mv + log2(lv));\n"
        "}\n"
        "\n"
        "kernel void ot_dense_plan_cost_f32(\n"
        "    const device float *C [[buffer(0)]],\n"
        "    const device float *a [[buffer(1)]],\n"
        "    const device float *log2_a [[buffer(2)]],\n"
        "    const device float *log2_b [[buffer(3)]],\n"
        "    const device float *f [[buffer(4)]],\n"
        "    const device float *g [[buffer(5)]],\n"
        "    device float *P_out [[buffer(6)]],\n"
        "    device float *part_out [[buffer(7)]],\n"
        "    constant DenseP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float sh[4 * 4];\n"
        "    const uint i = tgid * 4u + sg;\n"
        "    float2 tc = float2(0.0f), rs = float2(0.0f);\n"
        "    float my_err = 0.0f, my_ms = 0.0f;\n"
        "    if (i < P.n) {\n"
        "        const uint m = P.m;\n"
        "        const device float *cr = C + (ulong)i * m;\n"
        "        device float *pr = (P.write_p != 0u) ? (P_out + (ulong)i * m) : nullptr;\n"
        "        const float ie = P.inv_eps_l2;\n"
        "        const float bi = fma(f[i], ie, log2_a[i]);\n"
        "        for (uint j = sgl; j < m; j += 32u) {\n"
        "            float cv = cr[j];\n"
        "            float ex = bi + fma(g[j] - cv, ie, log2_b[j]);\n"
        "            float pij = (ex > -126.0f) ? exp2(ex) : 0.0f;\n"
        "            if (P.write_p != 0u) pr[j] = pij;\n"
        "            rs = dd_add(rs, pij);\n"
        "            tc = dd_add(tc, pij * cv);\n"
        "        }\n"
        "        float row_mass = simd_sum(rs.x) + simd_sum(rs.y);\n"
        "        if (sgl == 0u) {\n"
        "            float tgt = (P.rho > 0.0f) ? (a[i] * exp(-f[i] / P.rho)) : a[i];\n"
        "            my_err = fabs(row_mass - tgt);\n"
        "            my_ms = row_mass;\n"
        "        }\n"
        "    }\n"
        "    float t0 = simd_sum(tc.x), t1 = simd_sum(tc.y);\n"
        "    if (sgl == 0u) {\n"
        "        sh[sg * 4u + 0u] = t0; sh[sg * 4u + 1u] = t1;\n"
        "        sh[sg * 4u + 2u] = my_err; sh[sg * 4u + 3u] = my_ms;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u && sgl == 0u) {\n"
        "        float2 t_tc = float2(0.0f), t_er = float2(0.0f), t_ms = float2(0.0f);\n"
        "        for (uint s = 0u; s < 4u; s++) {\n"
        "            t_tc = dd_add2(t_tc, float2(sh[s * 4u + 0u], sh[s * 4u + 1u]));\n"
        "            t_er = dd_add(t_er, sh[s * 4u + 2u]);\n"
        "            t_ms = dd_add(t_ms, sh[s * 4u + 3u]);\n"
        "        }\n"
        "        part_out[tgid * 6u + 0u] = t_tc.x;\n"
        "        part_out[tgid * 6u + 1u] = t_tc.y;\n"
        "        part_out[tgid * 6u + 2u] = t_er.x;\n"
        "        part_out[tgid * 6u + 3u] = t_er.y;\n"
        "        part_out[tgid * 6u + 4u] = t_ms.x;\n"
        "        part_out[tgid * 6u + 5u] = t_ms.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Zero-Materialization Flash Barycentric Map (32x64 Output Tile)\n"
        "// 128 threads (4 simdgroups, each 8 rows x 64 K-cols in named o0..o7)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void ot_bary_flash_32x64_f32(\n"
        "    const device float *X [[buffer(0)]],\n"
        "    const device float *Y [[buffer(1)]],\n"
        "    const device float *x_norm [[buffer(2)]],\n"
        "    const device float *y_norm [[buffer(3)]],\n"
        "    const device float *col_vec [[buffer(4)]],\n"
        "    const device float *V [[buffer(5)]],\n"
        "    device float *T_out [[buffer(6)]],\n"
        "    constant BaryP &P [[buffer(7)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    // smem_a[32*17] + smem_b[16*33] = 1072 floats (4.3 KiB)\n"
        "    // smem_v[32*65] = 2080 floats (8.3 KiB), aliased with smem_a/b!\n"
        "    // smem_w[4 * 8 * 33] = 1056 floats (4.2 KiB)\n"
        "    // Total TG SRAM: ~13.5 KiB (high occupancy!)\n"
        "    threadgroup float smem_main[2080];\n"
        "    threadgroup float smem_w[1056];\n"
        "    threadgroup float smem_dm[4 * 64];\n"
        "    threadgroup float tg_rn[32], tg_cn[32], tg_cv[32];\n"
        "\n"
        "    const uint r_base = tgid.x * 32u;\n"
        "    const uint k_base = tgid.y * 64u;\n"
        "    if (r_base >= P.r_count || k_base >= P.k) return;\n"
        "    const uint d = P.d;\n"
        "    const uint m = P.m;\n"
        "    const uint k = P.k;\n"
        "    const uint sg_r = sg * 8u;\n"
        "    const uint r8 = sgl >> 2;          // 0..7\n"
        "    const uint c_grp = (sgl & 3u) * 8u; // 0,8,16,24\n"
        "    const bool d_aligned4 = ((d & 3u) == 0u);\n"
        "    const bool k_aligned4 = ((k & 3u) == 0u);\n"
        "\n"
        "    if (lid < 32u) {\n"
        "        uint lr = r_base + lid;\n"
        "        tg_rn[lid] = (lr < P.r_count) ? x_norm[P.r_start + lr] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float my_rn = tg_rn[sg_r + r8];\n"
        "    float mv = -INFINITY, lv = 0.0f;\n"
        "\n"
        "    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);\n"
        "    simdgroup_float8x8 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);\n"
        "\n"
        "    threadgroup float *smem_a = smem_main;\n"
        "    threadgroup float *smem_b = smem_main + 544u;\n"
        "    threadgroup float *my_w = smem_w + sg * 264u; // 8 * 33\n"
        "    threadgroup float *my_dm = smem_dm + sg * 64u;\n"
        "\n"
        "    for (uint c0 = 0u; c0 < m; c0 += 32u) {\n"
        "        if (lid < 32u) {\n"
        "            uint cc = c0 + lid;\n"
        "            tg_cn[lid] = (cc < m) ? y_norm[cc] : 0.0f;\n"
        "            tg_cv[lid] = (cc < m) ? col_vec[cc] : -1e30f;\n"
        "        }\n"
        "        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);\n"
        "        const uint r_l = lid >> 2;       // 0..31\n"
        "        const uint d4 = (lid & 3u) << 2; // 0,4,8,12\n"
        "        const uint lr = r_base + r_l;\n"
        "        const uint cc_l = c0 + r_l;\n"
        "        for (uint d0 = 0u; d0 < d; d0 += 16u) {\n"
        "            const uint gd = d0 + d4;\n"
        "            float4 xv = float4(0.0f);\n"
        "            if (lr < P.r_count) {\n"
        "                const device float *xr = X + (ulong)(P.r_start + lr) * d;\n"
        "                if (d_aligned4 && gd + 4u <= d) {\n"
        "                    xv = *reinterpret_cast<const device float4 *>(xr + gd);\n"
        "                } else {\n"
        "                    if (gd + 0u < d) xv.x = xr[gd + 0u];\n"
        "                    if (gd + 1u < d) xv.y = xr[gd + 1u];\n"
        "                    if (gd + 2u < d) xv.z = xr[gd + 2u];\n"
        "                    if (gd + 3u < d) xv.w = xr[gd + 3u];\n"
        "                }\n"
        "            }\n"
        "            threadgroup float *da = smem_a + r_l * 17u + d4;\n"
        "            da[0] = xv.x; da[1] = xv.y; da[2] = xv.z; da[3] = xv.w;\n"
        "\n"
        "            float4 yv = float4(0.0f);\n"
        "            if (cc_l < m) {\n"
        "                const device float *yr = Y + (ulong)cc_l * d;\n"
        "                if (d_aligned4 && gd + 4u <= d) {\n"
        "                    yv = *reinterpret_cast<const device float4 *>(yr + gd);\n"
        "                } else {\n"
        "                    if (gd + 0u < d) yv.x = yr[gd + 0u];\n"
        "                    if (gd + 1u < d) yv.y = yr[gd + 1u];\n"
        "                    if (gd + 2u < d) yv.z = yr[gd + 2u];\n"
        "                    if (gd + 3u < d) yv.w = yr[gd + 3u];\n"
        "                }\n"
        "            }\n"
        "            smem_b[(d4 + 0u) * 33u + r_l] = yv.x;\n"
        "            smem_b[(d4 + 1u) * 33u + r_l] = yv.y;\n"
        "            smem_b[(d4 + 2u) * 33u + r_l] = yv.z;\n"
        "            smem_b[(d4 + 3u) * 33u + r_l] = yv.w;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                simdgroup_float8x8 a0, b0, b1;\n"
        "                simdgroup_load(a0, smem_a + sg_r * 17u + kk, 17u);\n"
        "                simdgroup_load(b0, smem_b + kk * 33u +  0u, 33u);\n"
        "                simdgroup_load(b1, smem_b + kk * 33u +  8u, 33u);\n"
        "                simdgroup_multiply_accumulate(s0, a0, b0, s0);\n"
        "                simdgroup_load(b0, smem_b + kk * 33u + 16u, 33u);\n"
        "                simdgroup_multiply_accumulate(s1, a0, b1, s1);\n"
        "                simdgroup_load(b1, smem_b + kk * 33u + 24u, 33u);\n"
        "                simdgroup_multiply_accumulate(s2, a0, b0, s2);\n"
        "                simdgroup_multiply_accumulate(s3, a0, b1, s3);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        simdgroup_store(s0, my_w +  0u, 33u);\n"
        "        simdgroup_store(s1, my_w +  8u, 33u);\n"
        "        simdgroup_store(s2, my_w + 16u, 33u);\n"
        "        simdgroup_store(s3, my_w + 24u, 33u);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        float zv[8];\n"
        "        float tm = -INFINITY;\n"
        "        threadgroup float *wr = my_w + r8 * 33u + c_grp;\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint gj = c0 + c_grp + u;\n"
        "            if (gj < m) {\n"
        "                float cv = ot_cost_val(wr[u], my_rn, tg_cn[c_grp + u], P.metric);\n"
        "                float z = fma(-cv, P.inv_eps_l2, tg_cv[c_grp + u]);\n"
        "                zv[u] = z;\n"
        "                tm = max(tm, z);\n"
        "            } else {\n"
        "                zv[u] = -INFINITY;\n"
        "            }\n"
        "        }\n"
        "        tm = max(tm, simd_shuffle_xor(tm, 1u));\n"
        "        tm = max(tm, simd_shuffle_xor(tm, 2u));\n"
        "        float nm = max(mv, tm);\n"
        "        float alpha = (lv > 0.0f && nm > mv) ? exp2(mv - nm) : 1.0f;\n"
        "        if (simd_any(alpha != 1.0f)) {\n"
        "            my_dm[sgl] = 0.0f;\n"
        "            my_dm[sgl + 32u] = 0.0f;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if ((sgl & 3u) == 0u) my_dm[r8 * 8u + r8] = alpha;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            simdgroup_float8x8 dm, tmp;\n"
        "            simdgroup_load(dm, my_dm, 8u);\n"
        "            simdgroup_multiply(tmp, dm, o0); o0 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o1); o1 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o2); o2 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o3); o3 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o4); o4 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o5); o5 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o6); o6 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o7); o7 = tmp;\n"
        "        }\n"
        "        lv *= alpha;\n"
        "        float ts = 0.0f;\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            float wv = 0.0f;\n"
        "            if (c0 + c_grp + u < m && isfinite(nm)) {\n"
        "                float dv = zv[u] - nm;\n"
        "                if (dv > -126.0f) wv = exp2(dv);\n"
        "            }\n"
        "            wr[u] = wv;\n"
        "            ts += wv;\n"
        "        }\n"
        "        ts += simd_shuffle_xor(ts, 1u);\n"
        "        ts += simd_shuffle_xor(ts, 2u);\n"
        "        mv = nm;\n"
        "        lv += ts;\n"
        "\n"
        "        // Stage V[c0..c0+31, k_base..k_base+63] -> smem_main[32][65]\n"
        "        // 128 threads x 4 iterations of float4 = 32 * 64 floats.\n"
        "        const uint vr_l = lid >> 4;         // 0..7\n"
        "        const uint vk4 = (lid & 15u) << 2;  // 0,4..60\n"
        "        const uint gk = k_base + vk4;\n"
        "        for (uint rep = 0u; rep < 4u; rep++) {\n"
        "            uint row_v = vr_l + rep * 8u;\n"
        "            uint gv = c0 + row_v;\n"
        "            float4 vv = float4(0.0f);\n"
        "            if (gv < m) {\n"
        "                const device float *vrow = V + (ulong)gv * k;\n"
        "                if (k_aligned4 && gk + 4u <= k) {\n"
        "                    vv = *reinterpret_cast<const device float4 *>(vrow + gk);\n"
        "                } else {\n"
        "                    if (gk + 0u < k) vv.x = vrow[gk + 0u];\n"
        "                    if (gk + 1u < k) vv.y = vrow[gk + 1u];\n"
        "                    if (gk + 2u < k) vv.z = vrow[gk + 2u];\n"
        "                    if (gk + 3u < k) vv.w = vrow[gk + 3u];\n"
        "                }\n"
        "            }\n"
        "            threadgroup float *dv = smem_main + row_v * 65u + vk4;\n"
        "            dv[0] = vv.x; dv[1] = vv.y; dv[2] = vv.z; dv[3] = vv.w;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "            simdgroup_float8x8 w0, v0, v1;\n"
        "            simdgroup_load(w0, my_w + kk, 33u);\n"
        "            simdgroup_load(v0, smem_main + kk * 65u +  0u, 65u);\n"
        "            simdgroup_load(v1, smem_main + kk * 65u +  8u, 65u);\n"
        "            simdgroup_multiply_accumulate(o0, w0, v0, o0);\n"
        "            simdgroup_load(v0, smem_main + kk * 65u + 16u, 65u);\n"
        "            simdgroup_multiply_accumulate(o1, w0, v1, o1);\n"
        "            simdgroup_load(v1, smem_main + kk * 65u + 24u, 65u);\n"
        "            simdgroup_multiply_accumulate(o2, w0, v0, o2);\n"
        "            simdgroup_load(v0, smem_main + kk * 65u + 32u, 65u);\n"
        "            simdgroup_multiply_accumulate(o3, w0, v1, o3);\n"
        "            simdgroup_load(v1, smem_main + kk * 65u + 40u, 65u);\n"
        "            simdgroup_multiply_accumulate(o4, w0, v0, o4);\n"
        "            simdgroup_load(v0, smem_main + kk * 65u + 48u, 65u);\n"
        "            simdgroup_multiply_accumulate(o5, w0, v1, o5);\n"
        "            simdgroup_load(v1, smem_main + kk * 65u + 56u, 65u);\n"
        "            simdgroup_multiply_accumulate(o6, w0, v0, o6);\n"
        "            simdgroup_multiply_accumulate(o7, w0, v1, o7);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Normalize by 1 / lv and store T_out[r_base..r_base+31, k_base..k_base+63].\n"
        "    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;\n"
        "    // Store first 32 K-cols via my_w[8 * 33], then next 32 K-cols.\n"
        "    simdgroup_store(o0, my_w +  0u, 33u);\n"
        "    simdgroup_store(o1, my_w +  8u, 33u);\n"
        "    simdgroup_store(o2, my_w + 16u, 33u);\n"
        "    simdgroup_store(o3, my_w + 24u, 33u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    {\n"
        "        const uint lr = r_base + sg_r + r8;\n"
        "        if (lr < P.r_count) {\n"
        "            device float *tr = T_out + (ulong)(P.r_start + lr) * k;\n"
        "            const threadgroup float *sr = my_w + r8 * 33u + c_grp;\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                uint gk = k_base + c_grp + u;\n"
        "                if (gk < k) tr[gk] = sr[u] * inv_l;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_store(o4, my_w +  0u, 33u);\n"
        "    simdgroup_store(o5, my_w +  8u, 33u);\n"
        "    simdgroup_store(o6, my_w + 16u, 33u);\n"
        "    simdgroup_store(o7, my_w + 24u, 33u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    {\n"
        "        const uint lr = r_base + sg_r + r8;\n"
        "        if (lr < P.r_count) {\n"
        "            device float *tr = T_out + (ulong)(P.r_start + lr) * k;\n"
        "            const threadgroup float *sr = my_w + r8 * 33u + c_grp;\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                uint gk = k_base + 32u + c_grp + u;\n"
        "                if (gk < k) tr[gk] = sr[u] * inv_l;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Register-resident Flash Barycentric Map for d <= 64, k <= 64 (128 threads):\n"
        "// X loaded ONCE into q0..q7, ZERO X reloads, 19.5 KiB TG SRAM.\n"
        "kernel void ot_bary_flash_d64_f32(\n"
        "    const device float *X [[buffer(0)]],\n"
        "    const device float *Y [[buffer(1)]],\n"
        "    const device float *x_norm [[buffer(2)]],\n"
        "    const device float *y_norm [[buffer(3)]],\n"
        "    const device float *col_vec [[buffer(4)]],\n"
        "    const device float *V [[buffer(5)]],\n"
        "    device float *T_out [[buffer(6)]],\n"
        "    constant BaryP &P [[buffer(7)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint r_base = tgid.x * 32u;\n"
        "    const uint k_base = tgid.y * 64u;\n"
        "    if (r_base >= P.r_count || k_base >= P.k) return;\n"
        "    threadgroup float smem_yv[32 * 68];\n"
        "    threadgroup float smem_s[4 * 32 * 9];\n"
        "    threadgroup float smem_w[4 * 8 * 33];\n"
        "    threadgroup float smem_dm[4 * 64];\n"
        "    threadgroup float tg_rn[32], tg_cn[32], tg_cv[32];\n"
        "\n"
        "    const uint d = P.d, m = P.m, k = P.k;\n"
        "    const uint sg_r = sg * 8u;\n"
        "    const uint r8 = sgl & 7u, grp = sgl >> 3, c_grp = grp * 8u;\n"
        "    const bool d_eq64 = (d == 64u), d_al4 = ((d & 3u) == 0u);\n"
        "    const bool k_eq64 = (k == 64u), k_al4 = ((k & 3u) == 0u);\n"
        "    const uint r_l = lid >> 2, d4_base = (lid & 3u) << 2;\n"
        "\n"
        "    if (lid < 32u) {\n"
        "        uint lr = r_base + lid;\n"
        "        tg_rn[lid] = (lr < P.r_count) ? x_norm[P.r_start + lr] : 0.0f;\n"
        "    }\n"
        "    {\n"
        "        uint lr = r_base + r_l;\n"
        "        threadgroup float *dst = smem_yv + r_l * 68u;\n"
        "        if (lr < P.r_count) {\n"
        "            const device float *xr = X + (ulong)(P.r_start + lr) * d;\n"
        "            for (uint q = d4_base; q < 64u; q += 16u) {\n"
        "                float4 v = float4(0.0f);\n"
        "                if (d_eq64 || (d_al4 && q + 4u <= d)) v = *reinterpret_cast<const device float4 *>(xr + q);\n"
        "                else {\n"
        "                    if (q + 0u < d) v.x = xr[q + 0u];\n"
        "                    if (q + 1u < d) v.y = xr[q + 1u];\n"
        "                    if (q + 2u < d) v.z = xr[q + 2u];\n"
        "                    if (q + 3u < d) v.w = xr[q + 3u];\n"
        "                }\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + q) = v;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint q = d4_base; q < 64u; q += 16u) *reinterpret_cast<threadgroup float4 *>(dst + q) = float4(0.0f);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    simdgroup_float8x8 q0, q1, q2, q3, q4, q5, q6, q7;\n"
        "    simdgroup_load(q0, smem_yv + sg_r * 68u +  0u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q1, smem_yv + sg_r * 68u +  8u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q2, smem_yv + sg_r * 68u + 16u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q3, smem_yv + sg_r * 68u + 24u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q4, smem_yv + sg_r * 68u + 32u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q5, smem_yv + sg_r * 68u + 40u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q6, smem_yv + sg_r * 68u + 48u, 68u, ulong2(0, 0), true);\n"
        "    simdgroup_load(q7, smem_yv + sg_r * 68u + 56u, 68u, ulong2(0, 0), true);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const float my_rn = tg_rn[sg_r + r8];\n"
        "    const float ie = P.inv_eps_l2;\n"
        "    const uint metric = P.metric;\n"
        "    float mv = -INFINITY, lv = 0.0f;\n"
        "    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);\n"
        "    simdgroup_float8x8 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);\n"
        "    threadgroup float *my_s = smem_s + sg * (32u * 9u);\n"
        "    threadgroup float *my_w = smem_w + sg * (8u * 33u);\n"
        "    threadgroup float *my_dm = smem_dm + sg * 64u;\n"
        "\n"
        "    for (uint c0 = 0u; c0 < m; c0 += 32u) {\n"
        "        const bool full_c = (c0 + 32u <= m);\n"
        "        if (lid < 32u) {\n"
        "            uint cc = c0 + lid;\n"
        "            tg_cn[lid] = (cc < m) ? y_norm[cc] : 0.0f;\n"
        "            tg_cv[lid] = (cc < m) ? col_vec[cc] : -1e30f;\n"
        "        }\n"
        "        {\n"
        "            uint cc = c0 + r_l;\n"
        "            threadgroup float *dst = smem_yv + r_l * 68u;\n"
        "            if (full_c && d_eq64) {\n"
        "                const device float *yr = Y + (ulong)cc * 64u;\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base +  0u) = *reinterpret_cast<const device float4 *>(yr + d4_base +  0u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 16u) = *reinterpret_cast<const device float4 *>(yr + d4_base + 16u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 32u) = *reinterpret_cast<const device float4 *>(yr + d4_base + 32u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 48u) = *reinterpret_cast<const device float4 *>(yr + d4_base + 48u);\n"
        "            } else if (cc < m) {\n"
        "                const device float *yr = Y + (ulong)cc * d;\n"
        "                for (uint q = d4_base; q < 64u; q += 16u) {\n"
        "                    float4 v = float4(0.0f);\n"
        "                    if (d_al4 && q + 4u <= d) v = *reinterpret_cast<const device float4 *>(yr + q);\n"
        "                    else {\n"
        "                        if (q + 0u < d) v.x = yr[q + 0u];\n"
        "                        if (q + 1u < d) v.y = yr[q + 1u];\n"
        "                        if (q + 2u < d) v.z = yr[q + 2u];\n"
        "                        if (q + 3u < d) v.w = yr[q + 3u];\n"
        "                    }\n"
        "                    *reinterpret_cast<threadgroup float4 *>(dst + q) = v;\n"
        "                }\n"
        "            } else {\n"
        "                for (uint q = d4_base; q < 64u; q += 16u) *reinterpret_cast<threadgroup float4 *>(dst + q) = float4(0.0f);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);\n"
        "        simdgroup_float8x8 y0, y1, y2, y3;\n"
        "        #define OT_B64_KSTEP(OFF, QMAT) \\\n"
        "            simdgroup_load(y0, smem_yv +  0u * 68u + (OFF), 68u); \\\n"
        "            simdgroup_load(y1, smem_yv +  8u * 68u + (OFF), 68u); \\\n"
        "            simdgroup_multiply_accumulate(s0, y0, (QMAT), s0); \\\n"
        "            simdgroup_load(y2, smem_yv + 16u * 68u + (OFF), 68u); \\\n"
        "            simdgroup_multiply_accumulate(s1, y1, (QMAT), s1); \\\n"
        "            simdgroup_load(y3, smem_yv + 24u * 68u + (OFF), 68u); \\\n"
        "            simdgroup_multiply_accumulate(s2, y2, (QMAT), s2); \\\n"
        "            simdgroup_multiply_accumulate(s3, y3, (QMAT), s3)\n"
        "        OT_B64_KSTEP( 0u, q0);\n"
        "        if (d >  8u) { OT_B64_KSTEP( 8u, q1); }\n"
        "        if (d > 16u) { OT_B64_KSTEP(16u, q2); }\n"
        "        if (d > 24u) { OT_B64_KSTEP(24u, q3); }\n"
        "        if (d > 32u) { OT_B64_KSTEP(32u, q4); }\n"
        "        if (d > 40u) { OT_B64_KSTEP(40u, q5); }\n"
        "        if (d > 48u) { OT_B64_KSTEP(48u, q6); }\n"
        "        if (d > 56u) { OT_B64_KSTEP(56u, q7); }\n"
        "        #undef OT_B64_KSTEP\n"
        "\n"
        "        simdgroup_store(s0, my_s +  0u * 9u, 9u);\n"
        "        simdgroup_store(s1, my_s +  8u * 9u, 9u);\n"
        "        simdgroup_store(s2, my_s + 16u * 9u, 9u);\n"
        "        simdgroup_store(s3, my_s + 24u * 9u, 9u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Load V[c0..c0+31, k_base..k_base+63] into smem_yv concurrently with softmax.\n"
        "        {\n"
        "            uint gv = c0 + r_l;\n"
        "            threadgroup float *dst = smem_yv + r_l * 68u;\n"
        "            if (full_c && k_eq64 && k_base == 0u) {\n"
        "                const device float *vr = V + (ulong)gv * 64u;\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base +  0u) = *reinterpret_cast<const device float4 *>(vr + d4_base +  0u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 16u) = *reinterpret_cast<const device float4 *>(vr + d4_base + 16u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 32u) = *reinterpret_cast<const device float4 *>(vr + d4_base + 32u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + d4_base + 48u) = *reinterpret_cast<const device float4 *>(vr + d4_base + 48u);\n"
        "            } else if (gv < m) {\n"
        "                const device float *vr = V + (ulong)gv * k;\n"
        "                for (uint q = d4_base; q < 64u; q += 16u) {\n"
        "                    uint gk = k_base + q;\n"
        "                    float4 vv = float4(0.0f);\n"
        "                    if (k_al4 && gk + 4u <= k) vv = *reinterpret_cast<const device float4 *>(vr + gk);\n"
        "                    else {\n"
        "                        if (gk + 0u < k) vv.x = vr[gk + 0u];\n"
        "                        if (gk + 1u < k) vv.y = vr[gk + 1u];\n"
        "                        if (gk + 2u < k) vv.z = vr[gk + 2u];\n"
        "                        if (gk + 3u < k) vv.w = vr[gk + 3u];\n"
        "                    }\n"
        "                    *reinterpret_cast<threadgroup float4 *>(dst + q) = vv;\n"
        "                }\n"
        "            } else {\n"
        "                for (uint q = d4_base; q < 64u; q += 16u) *reinterpret_cast<threadgroup float4 *>(dst + q) = float4(0.0f);\n"
        "            }\n"
        "        }\n"
        "\n"
        "        float zv[8];\n"
        "        float tm = -INFINITY;\n"
        "        if (full_c && metric == 0u) {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float dp = my_s[(c_grp + u) * 9u + r8];\n"
        "                float cv = max(0.0f, fma(-2.0f, dp, my_rn + tg_cn[c_grp + u]));\n"
        "                float z = fma(-cv, ie, tg_cv[c_grp + u]);\n"
        "                zv[u] = z;\n"
        "                tm = max(tm, z);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                if (c0 + c_grp + u < m) {\n"
        "                    float dp = my_s[(c_grp + u) * 9u + r8];\n"
        "                    float cv = ot_cost_val(dp, my_rn, tg_cn[c_grp + u], metric);\n"
        "                    float z = fma(-cv, ie, tg_cv[c_grp + u]);\n"
        "                    zv[u] = z;\n"
        "                    tm = max(tm, z);\n"
        "                } else {\n"
        "                    zv[u] = -INFINITY;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        tm = max(tm, simd_shuffle_xor(tm, 8u));\n"
        "        tm = max(tm, simd_shuffle_xor(tm, 16u));\n"
        "        float nm = max(mv, tm);\n"
        "        float alpha = (lv > 0.0f && nm > mv) ? exp2(mv - nm) : 1.0f;\n"
        "        if (simd_any(alpha != 1.0f)) {\n"
        "            my_dm[sgl] = 0.0f; my_dm[sgl + 32u] = 0.0f;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (grp == 0u) my_dm[r8 * 8u + r8] = alpha;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            simdgroup_float8x8 dm, tmp;\n"
        "            simdgroup_load(dm, my_dm, 8u);\n"
        "            simdgroup_multiply(tmp, dm, o0); o0 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o1); o1 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o2); o2 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o3); o3 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o4); o4 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o5); o5 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o6); o6 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o7); o7 = tmp;\n"
        "        }\n"
        "        lv *= alpha;\n"
        "        float ts = 0.0f;\n"
        "        threadgroup float *wr = my_w + r8 * 33u + c_grp;\n"
        "        if (full_c) {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float wv = exp2(zv[u] - nm);\n"
        "                wr[u] = wv;\n"
        "                ts += wv;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float wv = (c0 + c_grp + u < m && isfinite(nm)) ? exp2(zv[u] - nm) : 0.0f;\n"
        "                wr[u] = wv;\n"
        "                ts += wv;\n"
        "            }\n"
        "        }\n"
        "        ts += simd_shuffle_xor(ts, 8u);\n"
        "        ts += simd_shuffle_xor(ts, 16u);\n"
        "        mv = nm;\n"
        "        lv += ts;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "            simdgroup_float8x8 w0, v0, v1;\n"
        "            simdgroup_load(w0, my_w + kk, 33u);\n"
        "            simdgroup_load(v0, smem_yv + kk * 68u +  0u, 68u);\n"
        "            simdgroup_load(v1, smem_yv + kk * 68u +  8u, 68u);\n"
        "            simdgroup_multiply_accumulate(o0, w0, v0, o0);\n"
        "            simdgroup_load(v0, smem_yv + kk * 68u + 16u, 68u);\n"
        "            simdgroup_multiply_accumulate(o1, w0, v1, o1);\n"
        "            simdgroup_load(v1, smem_yv + kk * 68u + 24u, 68u);\n"
        "            simdgroup_multiply_accumulate(o2, w0, v0, o2);\n"
        "            simdgroup_load(v0, smem_yv + kk * 68u + 32u, 68u);\n"
        "            simdgroup_multiply_accumulate(o3, w0, v1, o3);\n"
        "            simdgroup_load(v1, smem_yv + kk * 68u + 40u, 68u);\n"
        "            simdgroup_multiply_accumulate(o4, w0, v0, o4);\n"
        "            simdgroup_load(v0, smem_yv + kk * 68u + 48u, 68u);\n"
        "            simdgroup_multiply_accumulate(o5, w0, v1, o5);\n"
        "            simdgroup_load(v1, smem_yv + kk * 68u + 56u, 68u);\n"
        "            simdgroup_multiply_accumulate(o6, w0, v0, o6);\n"
        "            simdgroup_multiply_accumulate(o7, w0, v1, o7);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;\n"
        "    simdgroup_store(o0, my_w +  0u, 33u);\n"
        "    simdgroup_store(o1, my_w +  8u, 33u);\n"
        "    simdgroup_store(o2, my_w + 16u, 33u);\n"
        "    simdgroup_store(o3, my_w + 24u, 33u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    {\n"
        "        uint lr = r_base + sg_r + r8;\n"
        "        if (lr < P.r_count) {\n"
        "            device float *tr = T_out + (ulong)(P.r_start + lr) * k;\n"
        "            const threadgroup float *sr = my_w + r8 * 33u + c_grp;\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                uint gk = k_base + c_grp + u;\n"
        "                if (gk < k) tr[gk] = sr[u] * inv_l;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_store(o4, my_w +  0u, 33u);\n"
        "    simdgroup_store(o5, my_w +  8u, 33u);\n"
        "    simdgroup_store(o6, my_w + 16u, 33u);\n"
        "    simdgroup_store(o7, my_w + 24u, 33u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    {\n"
        "        uint lr = r_base + sg_r + r8;\n"
        "        if (lr < P.r_count) {\n"
        "            device float *tr = T_out + (ulong)(P.r_start + lr) * k;\n"
        "            const threadgroup float *sr = my_w + r8 * 33u + c_grp;\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                uint gk = k_base + 32u + c_grp + u;\n"
        "                if (gk < k) tr[gk] = sr[u] * inv_l;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-pass 32x128 Flash Barycentric Map for k > 64 (zero-spill K=32 streaming).\n"
        "// 256 threads = 4 row-groups x 2 K-groups (64 K-cols each) -> computes\n"
        "// X*Y^T and exp2 ONCE per 128 K-cols with ZERO q0..q15 register spilling!\n"
        "kernel void ot_bary_flash_32x128_f32(\n"
        "    const device float *X [[buffer(0)]],\n"
        "    const device float *Y [[buffer(1)]],\n"
        "    const device float *x_norm [[buffer(2)]],\n"
        "    const device float *y_norm [[buffer(3)]],\n"
        "    const device float *col_vec [[buffer(4)]],\n"
        "    const device float *V [[buffer(5)]],\n"
        "    device float *T_out [[buffer(6)]],\n"
        "    constant BaryP &P [[buffer(7)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint r_base = tgid.x * 32u;\n"
        "    const uint k_base = tgid.y * 128u;\n"
        "    if (r_base >= P.r_count || k_base >= P.k) return;\n"
        "    threadgroup float smem_yv[32 * 132]; // aliased as smem_x[32*36] + smem_y[32*36]\n"
        "    threadgroup float smem_s[4 * 32 * 9];\n"
        "    threadgroup float smem_w[4 * 8 * 33];\n"
        "    threadgroup float smem_dm[8 * 64];\n"
        "    threadgroup float tg_rn[32], tg_cn[32], tg_cv[32];\n"
        "\n"
        "    const uint d = P.d, m = P.m, k = P.k;\n"
        "    const uint rg = sg >> 1;      // 0..3 -> rows rg*8..rg*8+7\n"
        "    const uint kg = sg & 1u;      // 0..1 -> K cols kg*64..kg*64+63\n"
        "    const uint sg_r = rg * 8u;\n"
        "    const uint r8 = sgl & 7u, grp = sgl >> 3, c_grp = grp * 8u;\n"
        "    const bool d_al32 = ((d & 31u) == 0u), d_al4 = ((d & 3u) == 0u);\n"
        "    const bool k_eq128 = (k == 128u), k_al4 = ((k & 3u) == 0u);\n"
        "    const bool full_r = (r_base + 32u <= P.r_count);\n"
        "    const uint r_l = lid >> 3;\n"
        "    const uint q_base = (lid & 7u) << 2; // 0,4,8,...,28 (1 float4 per thread for K=32!)\n"
        "    const uint lr_l = r_base + r_l;\n"
        "    const device float *xr = (lr_l < P.r_count) ? (X + (ulong)(P.r_start + lr_l) * d) : nullptr;\n"
        "\n"
        "    if (lid < 32u) {\n"
        "        uint lr = r_base + lid;\n"
        "        tg_rn[lid] = (lr < P.r_count) ? x_norm[P.r_start + lr] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const float my_rn = tg_rn[sg_r + r8];\n"
        "    const float ie = P.inv_eps_l2;\n"
        "    const uint metric = P.metric;\n"
        "    float mv = -INFINITY, lv = 0.0f;\n"
        "    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);\n"
        "    simdgroup_float8x8 o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);\n"
        "    threadgroup float *smem_x = smem_yv;\n"
        "    threadgroup float *smem_y = smem_yv + 32u * 36u;\n"
        "    threadgroup float *rg_s = smem_s + rg * (32u * 9u);\n"
        "    threadgroup float *rg_w = smem_w + rg * (8u * 33u);\n"
        "    threadgroup float *my_dm = smem_dm + sg * 64u;\n"
        "    const uint y_row_off = kg * 16u;\n"
        "\n"
        "    for (uint c0 = 0u; c0 < m; c0 += 32u) {\n"
        "        const bool full_c = (c0 + 32u <= m);\n"
        "        if (lid < 32u) {\n"
        "            uint cc = c0 + lid;\n"
        "            tg_cn[lid] = (cc < m) ? y_norm[cc] : 0.0f;\n"
        "            tg_cv[lid] = (cc < m) ? col_vec[cc] : -1e30f;\n"
        "        }\n"
        "        const uint cc_l = c0 + r_l;\n"
        "        const device float *yr = (cc_l < m) ? (Y + (ulong)cc_l * d) : nullptr;\n"
        "        simdgroup_float8x8 s0(0.0f), s1(0.0f);\n"
        "\n"
        "        for (uint d0 = 0u; d0 < d; d0 += 32u) {\n"
        "            const uint gd = d0 + q_base;\n"
        "            float4 xv = float4(0.0f);\n"
        "            float4 yv = float4(0.0f);\n"
        "            if (full_r && full_c && d_al32) {\n"
        "                xv = *reinterpret_cast<const device float4 *>(xr + gd);\n"
        "                yv = *reinterpret_cast<const device float4 *>(yr + gd);\n"
        "            } else {\n"
        "                if (lr_l < P.r_count) {\n"
        "                    if (d_al4 && gd + 4u <= d) xv = *reinterpret_cast<const device float4 *>(xr + gd);\n"
        "                    else {\n"
        "                        if (gd + 0u < d) xv.x = xr[gd + 0u];\n"
        "                        if (gd + 1u < d) xv.y = xr[gd + 1u];\n"
        "                        if (gd + 2u < d) xv.z = xr[gd + 2u];\n"
        "                        if (gd + 3u < d) xv.w = xr[gd + 3u];\n"
        "                    }\n"
        "                }\n"
        "                if (cc_l < m) {\n"
        "                    if (d_al4 && gd + 4u <= d) yv = *reinterpret_cast<const device float4 *>(yr + gd);\n"
        "                    else {\n"
        "                        if (gd + 0u < d) yv.x = yr[gd + 0u];\n"
        "                        if (gd + 1u < d) yv.y = yr[gd + 1u];\n"
        "                        if (gd + 2u < d) yv.z = yr[gd + 2u];\n"
        "                        if (gd + 3u < d) yv.w = yr[gd + 3u];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            *reinterpret_cast<threadgroup float4 *>(smem_x + r_l * 36u + q_base) = xv;\n"
        "            *reinterpret_cast<threadgroup float4 *>(smem_y + r_l * 36u + q_base) = yv;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "                simdgroup_float8x8 qm, y0, y1;\n"
        "                simdgroup_load(qm, smem_x + sg_r * 36u + kk, 36u, ulong2(0, 0), true);\n"
        "                simdgroup_load(y0, smem_y + (y_row_off + 0u) * 36u + kk, 36u);\n"
        "                simdgroup_load(y1, smem_y + (y_row_off + 8u) * 36u + kk, 36u);\n"
        "                simdgroup_multiply_accumulate(s0, y0, qm, s0);\n"
        "                simdgroup_multiply_accumulate(s1, y1, qm, s1);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        simdgroup_store(s0, rg_s + (y_row_off + 0u) * 9u, 9u);\n"
        "        simdgroup_store(s1, rg_s + (y_row_off + 8u) * 9u, 9u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Stage V[c0..c0+31, k_base..k_base+127] into smem_yv.\n"
        "        {\n"
        "            uint gv = c0 + r_l;\n"
        "            threadgroup float *dst = smem_yv + r_l * 132u;\n"
        "            if (full_c && k_eq128 && k_base == 0u) {\n"
        "                const device float *vr = V + (ulong)gv * 128u;\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + q_base +  0u) = *reinterpret_cast<const device float4 *>(vr + q_base +  0u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + q_base + 32u) = *reinterpret_cast<const device float4 *>(vr + q_base + 32u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + q_base + 64u) = *reinterpret_cast<const device float4 *>(vr + q_base + 64u);\n"
        "                *reinterpret_cast<threadgroup float4 *>(dst + q_base + 96u) = *reinterpret_cast<const device float4 *>(vr + q_base + 96u);\n"
        "            } else if (gv < m) {\n"
        "                const device float *vr = V + (ulong)gv * k;\n"
        "                for (uint q = q_base; q < 128u; q += 32u) {\n"
        "                    uint gk = k_base + q;\n"
        "                    float4 vv = float4(0.0f);\n"
        "                    if (k_al4 && gk + 4u <= k) vv = *reinterpret_cast<const device float4 *>(vr + gk);\n"
        "                    else {\n"
        "                        if (gk + 0u < k) vv.x = vr[gk + 0u];\n"
        "                        if (gk + 1u < k) vv.y = vr[gk + 1u];\n"
        "                        if (gk + 2u < k) vv.z = vr[gk + 2u];\n"
        "                        if (gk + 3u < k) vv.w = vr[gk + 3u];\n"
        "                    }\n"
        "                    *reinterpret_cast<threadgroup float4 *>(dst + q) = vv;\n"
        "                }\n"
        "            } else {\n"
        "                for (uint q = q_base; q < 128u; q += 32u) *reinterpret_cast<threadgroup float4 *>(dst + q) = float4(0.0f);\n"
        "            }\n"
        "        }\n"
        "\n"
        "        float zv[8];\n"
        "        float tm = -INFINITY;\n"
        "        if (full_c && metric == 0u) {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float dp = rg_s[(c_grp + u) * 9u + r8];\n"
        "                float cv = max(0.0f, fma(-2.0f, dp, my_rn + tg_cn[c_grp + u]));\n"
        "                float z = fma(-cv, ie, tg_cv[c_grp + u]);\n"
        "                zv[u] = z;\n"
        "                tm = max(tm, z);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                if (c0 + c_grp + u < m) {\n"
        "                    float dp = rg_s[(c_grp + u) * 9u + r8];\n"
        "                    float cv = ot_cost_val(dp, my_rn, tg_cn[c_grp + u], metric);\n"
        "                    float z = fma(-cv, ie, tg_cv[c_grp + u]);\n"
        "                    zv[u] = z;\n"
        "                    tm = max(tm, z);\n"
        "                } else {\n"
        "                    zv[u] = -INFINITY;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        tm = max(tm, simd_shuffle_xor(tm, 8u));\n"
        "        tm = max(tm, simd_shuffle_xor(tm, 16u));\n"
        "        float nm = max(mv, tm);\n"
        "        float alpha = (lv > 0.0f && nm > mv) ? exp2(mv - nm) : 1.0f;\n"
        "        if (simd_any(alpha != 1.0f)) {\n"
        "            my_dm[sgl] = 0.0f; my_dm[sgl + 32u] = 0.0f;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (grp == 0u) my_dm[r8 * 8u + r8] = alpha;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            simdgroup_float8x8 dm, tmp;\n"
        "            simdgroup_load(dm, my_dm, 8u);\n"
        "            simdgroup_multiply(tmp, dm, o0); o0 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o1); o1 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o2); o2 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o3); o3 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o4); o4 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o5); o5 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o6); o6 = tmp;\n"
        "            simdgroup_multiply(tmp, dm, o7); o7 = tmp;\n"
        "        }\n"
        "        lv *= alpha;\n"
        "        float ts = 0.0f;\n"
        "        threadgroup float *wr = rg_w + r8 * 33u + c_grp;\n"
        "        if (full_c) {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float wv = exp2(zv[u] - nm);\n"
        "                if (kg == 0u) wr[u] = wv;\n"
        "                ts += wv;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float wv = (c0 + c_grp + u < m && isfinite(nm)) ? exp2(zv[u] - nm) : 0.0f;\n"
        "                if (kg == 0u) wr[u] = wv;\n"
        "                ts += wv;\n"
        "            }\n"
        "        }\n"
        "        ts += simd_shuffle_xor(ts, 8u);\n"
        "        ts += simd_shuffle_xor(ts, 16u);\n"
        "        mv = nm;\n"
        "        lv += ts;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        const uint k_col_off = kg * 64u;\n"
        "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "            simdgroup_float8x8 w0, v0, v1;\n"
        "            simdgroup_load(w0, rg_w + kk, 33u);\n"
        "            simdgroup_load(v0, smem_yv + kk * 132u + k_col_off +  0u, 132u);\n"
        "            simdgroup_load(v1, smem_yv + kk * 132u + k_col_off +  8u, 132u);\n"
        "            simdgroup_multiply_accumulate(o0, w0, v0, o0);\n"
        "            simdgroup_load(v0, smem_yv + kk * 132u + k_col_off + 16u, 132u);\n"
        "            simdgroup_multiply_accumulate(o1, w0, v1, o1);\n"
        "            simdgroup_load(v1, smem_yv + kk * 132u + k_col_off + 24u, 132u);\n"
        "            simdgroup_multiply_accumulate(o2, w0, v0, o2);\n"
        "            simdgroup_load(v0, smem_yv + kk * 132u + k_col_off + 32u, 132u);\n"
        "            simdgroup_multiply_accumulate(o3, w0, v1, o3);\n"
        "            simdgroup_load(v1, smem_yv + kk * 132u + k_col_off + 40u, 132u);\n"
        "            simdgroup_multiply_accumulate(o4, w0, v0, o4);\n"
        "            simdgroup_load(v0, smem_yv + kk * 132u + k_col_off + 48u, 132u);\n"
        "            simdgroup_multiply_accumulate(o5, w0, v1, o5);\n"
        "            simdgroup_load(v1, smem_yv + kk * 132u + k_col_off + 56u, 132u);\n"
        "            simdgroup_multiply_accumulate(o6, w0, v0, o6);\n"
        "            simdgroup_multiply_accumulate(o7, w0, v1, o7);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Each of the 8 SGs uses its own disjoint 8*33 slice of smem_yv for output!\n"
        "    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;\n"
        "    threadgroup float *my_out = smem_yv + sg * (8u * 33u);\n"
        "    const uint kb = k_base + kg * 64u;\n"
        "    simdgroup_store(o0, my_out +  0u, 33u);\n"
        "    simdgroup_store(o1, my_out +  8u, 33u);\n"
        "    simdgroup_store(o2, my_out + 16u, 33u);\n"
        "    simdgroup_store(o3, my_out + 24u, 33u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    {\n"
        "        uint lr = r_base + sg_r + r8;\n"
        "        if (lr < P.r_count) {\n"
        "            device float *tr = T_out + (ulong)(P.r_start + lr) * k;\n"
        "            const threadgroup float *sr = my_out + r8 * 33u + c_grp;\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                uint gk = kb + c_grp + u;\n"
        "                if (gk < k) tr[gk] = sr[u] * inv_l;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_store(o4, my_out +  0u, 33u);\n"
        "    simdgroup_store(o5, my_out +  8u, 33u);\n"
        "    simdgroup_store(o6, my_out + 16u, 33u);\n"
        "    simdgroup_store(o7, my_out + 24u, 33u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    {\n"
        "        uint lr = r_base + sg_r + r8;\n"
        "        if (lr < P.r_count) {\n"
        "            device float *tr = T_out + (ulong)(P.r_start + lr) * k;\n"
        "            const threadgroup float *sr = my_out + r8 * 33u + c_grp;\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                uint gk = kb + 32u + c_grp + u;\n"
        "                if (gk < k) tr[gk] = sr[u] * inv_l;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Metal Shader Library 2: Sliced Wasserstein-p (Philox, GEMM, 2D Radix Sort,
//                         Exact Quantile & Merge-Path Weighted CDF Merge)
// ---------------------------------------------------------------------------

static NSString *ot_sw_metal_source(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "struct SwP {\n"
        "    uint n;\n"
        "    uint m;\n"
        "    uint d;\n"
        "    uint l_start;\n"
        "    uint l_count;\n"
        "    uint l_total;\n"
        "    uint p_exp;\n"
        "    uint num_tiles;\n"
        "    uint tile_sz;\n"
        "    uint shift;\n"
        "    uint is_kv;\n"
        "    uint first_pass;\n"
        "    uint last_pass;\n"
        "    uint write_proj;\n"
        "    uint ortho;\n"
        "    uint pad0;\n"
        "    ulong seed;\n"
        "};\n"
        "\n"
        "static inline uint f32_to_ord(uint bits) {\n"
        "    uint mask = (0u - (bits >> 31)) | 0x80000000u;\n"
        "    return bits ^ mask;\n"
        "}\n"
        "\n"
        "static inline uint ord_to_f32(uint u) {\n"
        "    uint mask = ((u >> 31) - 1u) | 0x80000000u;\n"
        "    return u ^ mask;\n"
        "}\n"
        "\n"
        "static inline float2 twosum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "\n"
        "static inline float2 dd_add(float2 a, float b) {\n"
        "    float2 s = twosum(a.x, b);\n"
        "    return twosum(s.x, a.y + s.y);\n"
        "}\n"
        "\n"
        "static inline float2 dd_add2(float2 a, float2 b) {\n"
        "    float2 s = twosum(a.x, b.x);\n"
        "    return twosum(s.x, a.y + b.y + s.y);\n"
        "}\n"
        "\n"
        "static inline uint4 philox4x32(uint c0, uint c1, uint c2, uint c3, ulong seed) {\n"
        "    uint k0 = (uint)seed;\n"
        "    uint k1 = (uint)(seed >> 32);\n"
        "    for (int st = 0; st < 10; st++) {\n"
        "        ulong p0 = (ulong)0xD2511F53u * (ulong)c0;\n"
        "        ulong p1 = (ulong)0xCD9E8D57u * (ulong)c2;\n"
        "        uint n0 = (uint)(p1 >> 32) ^ c1 ^ k0;\n"
        "        uint n1 = (uint)p1;\n"
        "        uint n2 = (uint)(p0 >> 32) ^ c3 ^ k1;\n"
        "        uint n3 = (uint)p0;\n"
        "        c0 = n0; c1 = n1; c2 = n2; c3 = n3;\n"
        "        k0 += 0x9E3779B9u;\n"
        "        k1 += 0xBB67AE85u;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per projection direction l.\n"
        "kernel void ot_sw_gen_theta_f32(\n"
        "    device float *theta [[buffer(0)]],\n"
        "    constant SwP &P [[buffer(1)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint l = tgid;\n"
        "    if (l >= P.l_total) return;\n"
        "    const uint d = P.d;\n"
        "    device float *row = theta + (ulong)l * d;\n"
        "    if (d == 1u && P.l_total == 1u) {\n"
        "        if (sgl == 0u) row[0] = 1.0f;\n"
        "        return;\n"
        "    }\n"
        "    const uint nblk = (d + 3u) >> 2;\n"
        "    float n2 = 0.0f;\n"
        "    for (uint blk = sgl; blk < nblk; blk += 32u) {\n"
        "        uint4 r = philox4x32(blk, l, 0x53574F54u, 0u, P.seed);\n"
        "        uint q = blk * 4u;\n"
        "        for (uint pair = 0u; pair < 2u && q < d; pair++) {\n"
        "            uint u0i = (pair == 0u) ? r.x : r.z;\n"
        "            uint u1i = (pair == 0u) ? r.y : r.w;\n"
        "            float u1 = fma((float)(u0i >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "            float u2 = fma((float)(u1i >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "            float rad = sqrt(-2.0f * log(u1));\n"
        "            float ang = 6.283185307179586f * u2;\n"
        "            float z0 = rad * cos(ang);\n"
        "            row[q++] = z0;\n"
        "            n2 = fma(z0, z0, n2);\n"
        "            if (q < d) {\n"
        "                float z1 = rad * sin(ang);\n"
        "                row[q++] = z1;\n"
        "                n2 = fma(z1, z1, n2);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    n2 = simd_sum(n2);\n"
        "    float inv = (n2 > 0.0f) ? rsqrt(n2) : 0.0f;\n"
        "    if (n2 > 0.0f) {\n"
        "        for (uint q = sgl; q < d; q += 32u) row[q] *= inv;\n"
        "    } else if (sgl == 0u) {\n"
        "        row[0] = 1.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Block modified Gram-Schmidt on GPU (1 TG per block of min(d, rem) dirs).\n"
        "kernel void ot_sw_ortho_theta_f32(\n"
        "    device float *theta [[buffer(0)]],\n"
        "    constant SwP &P [[buffer(1)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    const uint d = P.d;\n"
        "    const uint b0 = tgid * d;\n"
        "    if (b0 >= P.l_total || d <= 1u) return;\n"
        "    const uint bcnt = min(d, P.l_total - b0);\n"
        "    threadgroup float red[8];\n"
        "    for (uint i = 0u; i < bcnt; i++) {\n"
        "        device float *vi = theta + (ulong)(b0 + i) * d;\n"
        "        for (uint prev = 0u; prev < i; prev++) {\n"
        "            const device float *vp = theta + (ulong)(b0 + prev) * d;\n"
        "            float acc = 0.0f;\n"
        "            for (uint q = lid; q < d; q += 256u) acc = fma(vi[q], vp[q], acc);\n"
        "            acc = simd_sum(acc);\n"
        "            if ((lid & 31u) == 0u) red[lid >> 5] = acc;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float dot = 0.0f;\n"
        "            for (uint s = 0u; s < 8u; s++) dot += red[s];\n"
        "            for (uint q = lid; q < d; q += 256u) vi[q] = fma(-dot, vp[q], vi[q]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float n2 = 0.0f;\n"
        "        for (uint q = lid; q < d; q += 256u) n2 = fma(vi[q], vi[q], n2);\n"
        "        n2 = simd_sum(n2);\n"
        "        if ((lid & 31u) == 0u) red[lid >> 5] = n2;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float tot = 0.0f;\n"
        "        for (uint s = 0u; s < 8u; s++) tot += red[s];\n"
        "        if (tot > 1e-12f) {\n"
        "            float inv = rsqrt(tot);\n"
        "            for (uint q = lid; q < d; q += 256u) vi[q] *= inv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-transpose projection U[l_count, n] = theta[l_start.., d] * X[n, d]^T.\n"
        "// Named-scalar c00..c13 (256 threads = 4x2 simdgroups of 16x32).\n"
        "kernel void ot_sw_proj_64x64_f32(\n"
        "    const device float *theta [[buffer(0)]],\n"
        "    const device float *pts [[buffer(1)]],\n"
        "    device float *out [[buffer(2)]],\n"
        "    constant SwP &P [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float smem[2128];\n"
        "    const uint l_base = tgid.y * 64u;\n"
        "    const uint c_base = tgid.x * 64u;\n"
        "    if (l_base >= P.l_count || c_base >= P.n) return;\n"
        "    const uint d = P.d;\n"
        "    const uint n = P.n;\n"
        "    const uint sg_r = (sg >> 1) * 16u;\n"
        "    const uint sg_c = (sg & 1u) * 32u;\n"
        "    const bool d_aligned4 = ((d & 3u) == 0u);\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
        "    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
        "    threadgroup float *smem_a = smem;\n"
        "    threadgroup float *smem_b = smem + 1088u;\n"
        "    const uint r_l = lid >> 2;\n"
        "    const uint d4 = (lid & 3u) << 2;\n"
        "    const uint gl = l_base + r_l;\n"
        "    const uint gc = c_base + r_l;\n"
        "    for (uint d0 = 0u; d0 < d; d0 += 16u) {\n"
        "        const uint gd = d0 + d4;\n"
        "        float4 av = float4(0.0f);\n"
        "        if (gl < P.l_count) {\n"
        "            const device float *tr = theta + (ulong)(P.l_start + gl) * d;\n"
        "            if (d_aligned4 && gd + 4u <= d) {\n"
        "                av = *reinterpret_cast<const device float4 *>(tr + gd);\n"
        "            } else {\n"
        "                if (gd + 0u < d) av.x = tr[gd + 0u];\n"
        "                if (gd + 1u < d) av.y = tr[gd + 1u];\n"
        "                if (gd + 2u < d) av.z = tr[gd + 2u];\n"
        "                if (gd + 3u < d) av.w = tr[gd + 3u];\n"
        "            }\n"
        "        }\n"
        "        threadgroup float *da = smem_a + r_l * 17u + d4;\n"
        "        da[0] = av.x; da[1] = av.y; da[2] = av.z; da[3] = av.w;\n"
        "        float4 bv = float4(0.0f);\n"
        "        if (gc < n) {\n"
        "            const device float *pr = pts + (ulong)gc * d;\n"
        "            if (d_aligned4 && gd + 4u <= d) {\n"
        "                bv = *reinterpret_cast<const device float4 *>(pr + gd);\n"
        "            } else {\n"
        "                if (gd + 0u < d) bv.x = pr[gd + 0u];\n"
        "                if (gd + 1u < d) bv.y = pr[gd + 1u];\n"
        "                if (gd + 2u < d) bv.z = pr[gd + 2u];\n"
        "                if (gd + 3u < d) bv.w = pr[gd + 3u];\n"
        "            }\n"
        "        }\n"
        "        smem_b[(d4 + 0u) * 65u + r_l] = bv.x;\n"
        "        smem_b[(d4 + 1u) * 65u + r_l] = bv.y;\n"
        "        smem_b[(d4 + 2u) * 65u + r_l] = bv.z;\n"
        "        smem_b[(d4 + 3u) * 65u + r_l] = bv.w;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, b0, b1;\n"
        "            simdgroup_load(a0, smem_a + (sg_r + 0u) * 17u + kk, 17u);\n"
        "            simdgroup_load(a1, smem_a + (sg_r + 8u) * 17u + kk, 17u);\n"
        "            simdgroup_load(b0, smem_b + kk * 65u + sg_c + 0u, 65u);\n"
        "            simdgroup_load(b1, smem_b + kk * 65u + sg_c + 8u, 65u);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_load(b0, smem_b + kk * 65u + sg_c + 16u, 65u);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "            simdgroup_load(b1, smem_b + kk * 65u + sg_c + 24u, 65u);\n"
        "            simdgroup_multiply_accumulate(c02, a0, b0, c02);\n"
        "            simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
        "            simdgroup_multiply_accumulate(c03, a0, b1, c03);\n"
        "            simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float *smem_s = smem + sg * 264u;\n"
        "    const uint r8 = sgl >> 2;\n"
        "    const uint cg = (sgl & 3u) * 8u;\n"
        "    simdgroup_store(c00, smem_s +  0u, 33u);\n"
        "    simdgroup_store(c01, smem_s +  8u, 33u);\n"
        "    simdgroup_store(c02, smem_s + 16u, 33u);\n"
        "    simdgroup_store(c03, smem_s + 24u, 33u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (l_base + sg_r + r8 < P.l_count) {\n"
        "        device float *dr = out + (ulong)(l_base + sg_r + r8) * n;\n"
        "        const threadgroup float *sr = smem_s + r8 * 33u + cg;\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint col = c_base + sg_c + cg + u;\n"
        "            if (col < n) dr[col] = sr[u];\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_store(c10, smem_s +  0u, 33u);\n"
        "    simdgroup_store(c11, smem_s +  8u, 33u);\n"
        "    simdgroup_store(c12, smem_s + 16u, 33u);\n"
        "    simdgroup_store(c13, smem_s + 24u, 33u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (l_base + sg_r + 8u + r8 < P.l_count) {\n"
        "        device float *dr = out + (ulong)(l_base + sg_r + 8u + r8) * n;\n"
        "        const threadgroup float *sr = smem_s + r8 * 33u + cg;\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint col = c_base + sg_c + cg + u;\n"
        "            if (col < n) dr[col] = sr[u];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// True 2D Batched Acyclic 8-Bit LSD Radix Sort (grid.y = l_count)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "// Fast 1-TG 2D batched radix sort for small rows n <= 1024.\n"
        "kernel void ot_sw_radix_single_2d(\n"
        "    const device uint *in_k [[buffer(0)]],\n"
        "    const device uint *in_v [[buffer(1)]],\n"
        "    device uint *out_k [[buffer(2)]],\n"
        "    device uint *out_v [[buffer(3)]],\n"
        "    constant SwP &P [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= P.l_count) return;\n"
        "    const uint n = P.n;\n"
        "    threadgroup uint tk[1024];\n"
        "    threadgroup uint tv[1024];\n"
        "    threadgroup uint rk[1024];\n"
        "    threadgroup uint rv[1024];\n"
        "    threadgroup atomic_uint hist[256];\n"
        "    threadgroup uint sg_off[8];\n"
        "    const device uint *sk = in_k + (ulong)tgid * n;\n"
        "    for (uint i = lid; i < n; i += 256u) {\n"
        "        tk[i] = f32_to_ord(sk[i]);\n"
        "        if (P.is_kv != 0u) tv[i] = in_v[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint pass = 0u; pass < 4u; pass++) {\n"
        "        const uint sh = pass * 8u;\n"
        "        threadgroup uint *src_k = (pass & 1u) ? rk : tk;\n"
        "        threadgroup uint *dst_k = (pass & 1u) ? tk : rk;\n"
        "        threadgroup uint *src_v = (pass & 1u) ? rv : tv;\n"
        "        threadgroup uint *dst_v = (pass & 1u) ? tv : rv;\n"
        "        atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint b0 = 0u; b0 < n; b0 += 256u) {\n"
        "            uint idx = b0 + lid;\n"
        "            if (idx < n) {\n"
        "                uint d = (src_k[idx] >> sh) & 0xFFu;\n"
        "                atomic_fetch_add_explicit(&hist[d], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint c = atomic_load_explicit(&hist[lid], memory_order_relaxed);\n"
        "        uint sc = simd_prefix_exclusive_sum(c);\n"
        "        if (sgl == 31u) sg_off[sg] = sc + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint sv = (sgl < 8u) ? sg_off[sgl] : 0u;\n"
        "            uint ps = simd_prefix_exclusive_sum(sv);\n"
        "            if (sgl < 8u) sg_off[sgl] = ps;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        atomic_store_explicit(&hist[lid], sc + sg_off[sg], memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint b0 = 0u; b0 < n; b0 += 256u) {\n"
        "            uint idx = b0 + lid;\n"
        "            bool valid = (idx < n);\n"
        "            uint key = valid ? src_k[idx] : 0u;\n"
        "            uint val = (valid && P.is_kv != 0u) ? src_v[idx] : 0u;\n"
        "            uint d = valid ? ((key >> sh) & 0xFFu) : 0u;\n"
        "            uint vmask = uint((simd_vote::vote_t)simd_ballot(valid));\n"
        "            uint mask = vmask;\n"
        "            for (uint bit = 0u; bit < 8u; bit++) {\n"
        "                bool b = ((d >> bit) & 1u) != 0u;\n"
        "                uint bm = uint((simd_vote::vote_t)simd_ballot(b));\n"
        "                mask &= (b ? bm : ~bm);\n"
        "            }\n"
        "            uint below = (sgl == 0u) ? 0u : ((1u << sgl) - 1u);\n"
        "            uint w_rank = valid ? popcount(mask & below) : 1u;\n"
        "            uint w_cnt = valid ? popcount(mask) : 0u;\n"
        "            uint leader = valid ? ctz(mask) : 0u;\n"
        "            uint base_off = 0u;\n"
        "            for (uint w = 0u; w < 8u; w++) {\n"
        "                if (sg == w && valid && w_rank == 0u) {\n"
        "                    base_off = atomic_fetch_add_explicit(&hist[d], w_cnt, memory_order_relaxed);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            uint b_off = simd_shuffle(base_off, leader);\n"
        "            if (valid) {\n"
        "                uint pos = b_off + w_rank;\n"
        "                dst_k[pos] = key;\n"
        "                if (P.is_kv != 0u) dst_v[pos] = val;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    device uint *dk = out_k + (ulong)tgid * n;\n"
        "    device uint *dv = out_v + (ulong)tgid * n;\n"
        "    for (uint i = lid; i < n; i += 256u) {\n"
        "        dk[i] = ord_to_f32(tk[i]);\n"
        "        if (P.is_kv != 0u) dv[i] = tv[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2D batched tile-major 8-bit histogram (grid = (num_tiles, l_count)).\n"
        "kernel void ot_sw_radix_hist_2d(\n"
        "    const device uint *in_k [[buffer(0)]],\n"
        "    device uint *th [[buffer(1)]], // [l_count * num_tiles * 256]\n"
        "    constant SwP &P [[buffer(2)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid.y >= P.l_count || tgid.x >= P.num_tiles) return;\n"
        "    threadgroup atomic_uint hist[512];\n"
        "    atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&hist[256u + lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint bank = (lid & 1u) * 256u;\n"
        "    const uint base = tgid.x * P.tile_sz;\n"
        "    const uint end = min(base + P.tile_sz, P.n);\n"
        "    const device uint *row = in_k + (ulong)tgid.y * P.n;\n"
        "    for (uint i = base + lid; i < end; i += 256u) {\n"
        "        uint k = row[i];\n"
        "        if (P.first_pass != 0u) k = f32_to_ord(k);\n"
        "        atomic_fetch_add_explicit(&hist[bank + ((k >> P.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint tot = atomic_load_explicit(&hist[lid], memory_order_relaxed) +\n"
        "               atomic_load_explicit(&hist[256u + lid], memory_order_relaxed);\n"
        "    th[((ulong)tgid.y * P.num_tiles + tgid.x) * 256u + lid] = tot;\n"
        "}\n"
        "\n"
        "// 1 TG (256 threads) per projection: scans all num_tiles x 256 entries.\n"
        "kernel void ot_sw_radix_scan_2d(\n"
        "    device uint *th [[buffer(0)]],\n"
        "    constant SwP &P [[buffer(1)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= P.l_count) return;\n"
        "    threadgroup uint sg_off[8];\n"
        "    device uint *base = th + (ulong)tgid * P.num_tiles * 256u;\n"
        "    uint d_sum = 0u;\n"
        "    for (uint t = 0u; t < P.num_tiles; t++) {\n"
        "        uint c = base[(ulong)t * 256u + lid];\n"
        "        base[(ulong)t * 256u + lid] = d_sum;\n"
        "        d_sum += c;\n"
        "    }\n"
        "    uint sc = simd_prefix_exclusive_sum(d_sum);\n"
        "    if (sgl == 31u) sg_off[sg] = sc + d_sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint sv = (sgl < 8u) ? sg_off[sgl] : 0u;\n"
        "        uint ps = simd_prefix_exclusive_sum(sv);\n"
        "        if (sgl < 8u) sg_off[sgl] = ps;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint g_off = sc + sg_off[sg];\n"
        "    for (uint t = 0u; t < P.num_tiles; t++) {\n"
        "        base[(ulong)t * 256u + lid] += g_off;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2D batched stable scatter with simd_ballot warp-rank (grid = (num_tiles, l_count)).\n"
        "kernel void ot_sw_radix_scatter_2d(\n"
        "    const device uint *in_k [[buffer(0)]],\n"
        "    const device uint *in_v [[buffer(1)]],\n"
        "    const device uint *th [[buffer(2)]],\n"
        "    device uint *out_k [[buffer(3)]],\n"
        "    device uint *out_v [[buffer(4)]],\n"
        "    constant SwP &P [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid.y >= P.l_count || tgid.x >= P.num_tiles) return;\n"
        "    threadgroup atomic_uint d_off[256];\n"
        "    const ulong th_base = ((ulong)tgid.y * P.num_tiles + tgid.x) * 256u;\n"
        "    atomic_store_explicit(&d_off[lid], th[th_base + lid], memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const uint base = tgid.x * P.tile_sz;\n"
        "    const uint end = min(base + P.tile_sz, P.n);\n"
        "    const device uint *sk = in_k + (ulong)tgid.y * P.n;\n"
        "    const device uint *sv = (P.is_kv != 0u) ? ((P.first_pass != 0u) ? in_v : (in_v + (ulong)tgid.y * P.n)) : nullptr;\n"
        "    device uint *dk = out_k + (ulong)tgid.y * P.n;\n"
        "    device uint *dv = (P.is_kv != 0u) ? (out_v + (ulong)tgid.y * P.n) : nullptr;\n"
        "\n"
        "    for (uint b0 = base; b0 < end; b0 += 256u) {\n"
        "        uint idx = b0 + lid;\n"
        "        bool valid = (idx < end);\n"
        "        uint key = valid ? sk[idx] : 0u;\n"
        "        if (valid && P.first_pass != 0u) key = f32_to_ord(key);\n"
        "        uint val = (valid && P.is_kv != 0u) ? sv[idx] : 0u;\n"
        "        uint d = valid ? ((key >> P.shift) & 0xFFu) : 0u;\n"
        "        uint vmask = uint((simd_vote::vote_t)simd_ballot(valid));\n"
        "        uint mask = vmask;\n"
        "        for (uint bit = 0u; bit < 8u; bit++) {\n"
        "            bool b = ((d >> bit) & 1u) != 0u;\n"
        "            uint bm = uint((simd_vote::vote_t)simd_ballot(b));\n"
        "            mask &= (b ? bm : ~bm);\n"
        "        }\n"
        "        uint below = (sgl == 0u) ? 0u : ((1u << sgl) - 1u);\n"
        "        uint w_rank = valid ? popcount(mask & below) : 1u;\n"
        "        uint w_cnt = valid ? popcount(mask) : 0u;\n"
        "        uint leader = valid ? ctz(mask) : 0u;\n"
        "        uint base_pos = 0u;\n"
        "        for (uint w = 0u; w < 8u; w++) {\n"
        "            if (sg == w && valid && w_rank == 0u) {\n"
        "                base_pos = atomic_fetch_add_explicit(&d_off[d], w_cnt, memory_order_relaxed);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        uint b_pos = simd_shuffle(base_pos, leader);\n"
        "        if (valid) {\n"
        "            uint pos = b_pos + w_rank;\n"
        "            dk[pos] = (P.last_pass != 0u) ? ord_to_f32(key) : key;\n"
        "            if (P.is_kv != 0u) dv[pos] = val;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 TG (256 threads) per projection for uniform n == m W_p^p reduction.\n"
        "kernel void ot_sw_wp_uniform_eq_2d(\n"
        "    const device float *U [[buffer(0)]],\n"
        "    const device float *V [[buffer(1)]],\n"
        "    device float *proj_part [[buffer(2)]], // [l_total]\n"
        "    constant SwP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= P.l_count) return;\n"
        "    threadgroup float sh_hi[8], sh_lo[8];\n"
        "    const uint n = P.n;\n"
        "    const device float *u = U + (ulong)tgid * n;\n"
        "    const device float *v = V + (ulong)tgid * n;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = lid; i < n; i += 256u) {\n"
        "        float diff = fabs(u[i] - v[i]);\n"
        "        float term = (P.p_exp == 2u) ? (diff * diff) : diff;\n"
        "        acc = dd_add(acc, term);\n"
        "    }\n"
        "    float s_hi = simd_sum(acc.x), s_lo = simd_sum(acc.y);\n"
        "    if (sgl == 0u) { sh_hi[sg] = s_hi; sh_lo[sg] = s_lo; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, float2(sh_hi[s], sh_lo[s]));\n"
        "        proj_part[P.l_start + tgid] = (tot.x + tot.y) / (float)n;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 TG (256 threads) per projection: parallel normalized inclusive prefix CDF.\n"
        "kernel void ot_sw_prefix_cdf_2d(\n"
        "    const device float *wts [[buffer(0)]],\n"
        "    device float *cdf [[buffer(1)]],\n"
        "    constant uint4 &info [[buffer(2)]], // x=len, y=l_count, z=has_wts\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= info.y) return;\n"
        "    const uint n = info.x;\n"
        "    device float *out = cdf + (ulong)tgid * n;\n"
        "    if (info.z == 0u) {\n"
        "        float inv = 1.0f / (float)n;\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            out[i] = (i + 1u == n) ? 1.0f : ((float)(i + 1u) * inv);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    const device float *w = wts + (ulong)tgid * n;\n"
        "    threadgroup float sg_sum[8];\n"
        "    threadgroup float2 run_carry;\n"
        "    threadgroup float tg_tot;\n"
        "    if (lid == 0u) {\n"
        "        run_carry = float2(0.0f);\n"
        "        tg_tot = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint b0 = 0u; b0 < n; b0 += 256u) {\n"
        "        uint idx = b0 + lid;\n"
        "        float v = (idx < n) ? w[idx] : 0.0f;\n"
        "        float ps = simd_prefix_inclusive_sum(v);\n"
        "        if (sgl == 31u) sg_sum[sg] = ps;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            float sv = (sgl < 8u) ? sg_sum[sgl] : 0.0f;\n"
        "            float ex = simd_prefix_exclusive_sum(sv);\n"
        "            if (sgl < 8u) sg_sum[sgl] = ex;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float blk_sum = sg_sum[sg] + ps;\n"
        "        float2 cur = dd_add(run_carry, blk_sum);\n"
        "        float val = cur.x + cur.y;\n"
        "        if (idx < n) out[idx] = val;\n"
        "        if (idx + 1u == n) tg_tot = val;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 255u) run_carry = cur;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float tot = tg_tot;\n"
        "    float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;\n"
        "    for (uint i = lid; i < n; i += 256u) {\n"
        "        out[i] = (i + 1u == n) ? 1.0f : (out[i] * inv);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void sw_find_diag(const device float *ca, uint n,\n"
        "                                const device float *cb, uint m,\n"
        "                                uint diag, thread uint &i_out,\n"
        "                                thread uint &j_out) {\n"
        "    uint lo = (diag > m) ? (diag - m) : 0u;\n"
        "    uint hi = min(diag, n);\n"
        "    while (lo < hi) {\n"
        "        uint mid = (lo + hi) >> 1;\n"
        "        uint j = diag - mid;\n"
        "        float a_prev = (mid > 0u) ? ca[mid - 1u] : -1.0f;\n"
        "        float b_cur = (j < m) ? cb[j] : 2.0f;\n"
        "        if (a_prev > b_cur) {\n"
        "            hi = mid;\n"
        "        } else {\n"
        "            float a_cur = (mid < n) ? ca[mid] : 2.0f;\n"
        "            float b_prev = (j > 0u) ? cb[j - 1u] : -1.0f;\n"
        "            if (a_cur <= b_prev) lo = mid + 1u;\n"
        "            else { lo = mid; break; }\n"
        "        }\n"
        "    }\n"
        "    uint i = lo;\n"
        "    uint j = diag - i;\n"
        "    while (i < n && j > 0u && ca[i] <= cb[j - 1u]) { i++; j--; }\n"
        "    while (i > 0u && j < m && ca[i - 1u] > cb[j]) { i--; j++; }\n"
        "    i_out = i;\n"
        "    j_out = j;\n"
        "}\n"
        "\n"
        "// 1 TG (256 threads) per projection: Merge-Path O((n+m)/256) CDF quantile merge.\n"
        "kernel void ot_sw_wp_mergepath_2d(\n"
        "    const device float *U [[buffer(0)]],\n"
        "    const device float *cdf_a [[buffer(1)]],\n"
        "    const device float *V [[buffer(2)]],\n"
        "    const device float *cdf_b [[buffer(3)]],\n"
        "    device float *proj_part [[buffer(4)]],\n"
        "    constant SwP &P [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= P.l_count) return;\n"
        "    threadgroup float sh_hi[8], sh_lo[8];\n"
        "    const uint n = P.n;\n"
        "    const uint m = P.m;\n"
        "    const device float *u = U + (ulong)tgid * n;\n"
        "    const device float *ca = cdf_a + (ulong)tgid * n;\n"
        "    const device float *v = V + (ulong)tgid * m;\n"
        "    const device float *cb = cdf_b + (ulong)tgid * m;\n"
        "    const uint total = n + m;\n"
        "    const uint diag0 = (uint)(((ulong)lid * total) / 256u);\n"
        "    const uint diag1 = (uint)(((ulong)(lid + 1u) * total) / 256u);\n"
        "\n"
        "    uint i0 = 0u, j0 = 0u, i1 = 0u, j1 = 0u;\n"
        "    sw_find_diag(ca, n, cb, m, diag0, i0, j0);\n"
        "    sw_find_diag(ca, n, cb, m, diag1, i1, j1);\n"
        "\n"
        "    float t = 0.0f;\n"
        "    if (i0 > 0u) t = max(t, ca[i0 - 1u]);\n"
        "    if (j0 > 0u) t = max(t, cb[j0 - 1u]);\n"
        "    float2 acc = float2(0.0f);\n"
        "    uint i = i0, j = j0;\n"
        "    while (i + j < diag1 && i < n && j < m) {\n"
        "        float a_c = ca[i];\n"
        "        float b_c = cb[j];\n"
        "        float tn = min(a_c, b_c);\n"
        "        if (tn > t) {\n"
        "            float diff = fabs(u[i] - v[j]);\n"
        "            float term = (tn - t) * ((P.p_exp == 2u) ? (diff * diff) : diff);\n"
        "            acc = dd_add(acc, term);\n"
        "            t = tn;\n"
        "        }\n"
        "        if (a_c <= b_c) i++; else j++;\n"
        "    }\n"
        "    float s_hi = simd_sum(acc.x), s_lo = simd_sum(acc.y);\n"
        "    if (sgl == 0u) { sh_hi[sg] = s_hi; sh_lo[sg] = s_lo; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, float2(sh_hi[s], sh_lo[s]));\n"
        "        proj_part[P.l_start + tgid] = tot.x + tot.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ot_sw_reduce_final_f32(\n"
        "    const device float *proj_part [[buffer(0)]],\n"
        "    device float *proj_out [[buffer(1)]],\n"
        "    device float *dist_out [[buffer(2)]],\n"
        "    constant SwP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float sh_hi[8], sh_lo[8];\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint l = lid; l < P.l_total; l += 256u) {\n"
        "        float v = proj_part[l];\n"
        "        if (P.write_proj != 0u) proj_out[l] = v;\n"
        "        acc = dd_add(acc, v);\n"
        "    }\n"
        "    float s_hi = simd_sum(acc.x), s_lo = simd_sum(acc.y);\n"
        "    if (sgl == 0u) { sh_hi[sg] = s_hi; sh_lo[sg] = s_lo; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, float2(sh_hi[s], sh_lo[s]));\n"
        "        float mean = (tot.x + tot.y) / (float)P.l_total;\n"
        "        dist_out[0] = (P.p_exp == 2u) ? sqrt(max(0.0f, mean)) : mean;\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Metal Shader Library 3: Indirect-Dispatch Active-Queue Bertsekas Auction
// ---------------------------------------------------------------------------

static NSString *ot_auction_metal_source(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint AUC_UNASSIGNED = 0xFFFFFFFFu;\n"
        "\n"
        "struct AucState {\n"
        "    uint ind_bid[4];\n"
        "    uint ind_rows[4];\n"
        "    uint ind_reset[4];\n"
        "    uint active_cnt;\n"
        "    atomic_uint next_cnt;\n"
        "    uint parity;\n"
        "    uint done;\n"
        "    uint converged;\n"
        "    uint iters_done;\n"
        "    uint eps_stages;\n"
        "    uint bad_input;\n"
        "    float eps;\n"
        "    float eps_final;\n"
        "    float eps_factor;\n"
        "    float c_max_red;\n"
        "    float total_cost_hi;\n"
        "    float total_cost_lo;\n"
        "    uint max_iters;\n"
        "    uint tail_thresh;\n"
        "};\n"
        "\n"
        "struct AucP {\n"
        "    uint n;\n"
        "    uint max_iters;\n"
        "    uint summary_mode;\n"
        "    uint pad0;\n"
        "    float eps_init_req;\n"
        "    float eps_final_req;\n"
        "    float eps_factor;\n"
        "    float pad1;\n"
        "};\n"
        "\n"
        "static inline float2 twosum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "\n"
        "static inline float2 dd_add(float2 a, float b) {\n"
        "    float2 s = twosum(a.x, b);\n"
        "    return twosum(s.x, a.y + s.y);\n"
        "}\n"
        "\n"
        "static inline float2 dd_add2(float2 a, float2 b) {\n"
        "    float2 s = twosum(a.x, b.x);\n"
        "    return twosum(s.x, a.y + b.y + s.y);\n"
        "}\n"
        "\n"
        "// Pass 1: Row-min subtraction C_red[i, j] = max(0, C[i, j] - min_j C[i, j]).\n"
        "kernel void ot_auc_row_min_f32(\n"
        "    const device float *C [[buffer(0)]],\n"
        "    device float *C_red [[buffer(1)]],\n"
        "    device uint *row_bad [[buffer(2)]],\n"
        "    constant AucP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= P.n) return;\n"
        "    threadgroup float sh[8];\n"
        "    threadgroup uint sh_bad[8];\n"
        "    const uint n = P.n;\n"
        "    const device float *sr = C + (ulong)tgid * n;\n"
        "    float rmin = INFINITY;\n"
        "    uint bad = 0u;\n"
        "    for (uint j = lid; j < n; j += 256u) {\n"
        "        float v = sr[j];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "        else rmin = min(rmin, v);\n"
        "    }\n"
        "    uint sg_bad = simd_any(bad != 0u) ? 1u : 0u;\n"
        "    rmin = simd_min(rmin);\n"
        "    if (sgl == 0u) { sh[sg] = rmin; sh_bad[sg] = sg_bad; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float g_rmin = sh[0];\n"
        "    uint g_bad = sh_bad[0];\n"
        "    for (uint s = 1u; s < 8u; s++) {\n"
        "        g_rmin = min(g_rmin, sh[s]);\n"
        "        g_bad |= sh_bad[s];\n"
        "    }\n"
        "    if (lid == 0u) row_bad[tgid] = g_bad;\n"
        "    device float *dr = C_red + (ulong)tgid * n;\n"
        "    for (uint j = lid; j < n; j += 256u) {\n"
        "        float v = sr[j] - g_rmin;\n"
        "        dr[j] = (v > 0.0f) ? v : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 2: Coalesced column-min over C_red.\n"
        "kernel void ot_auc_col_min_f32(\n"
        "    const device float *C_red [[buffer(0)]],\n"
        "    device float *col_min [[buffer(1)]],\n"
        "    constant AucP &P [[buffer(2)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    if (tid >= P.n) return;\n"
        "    const uint n = P.n;\n"
        "    float qm = INFINITY;\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        qm = min(qm, C_red[(ulong)i * n + tid]);\n"
        "    }\n"
        "    col_min[tid] = isfinite(qm) ? qm : 0.0f;\n"
        "}\n"
        "\n"
        "// Pass 3: Subtract col_min, measure per-row gap & max reduced cost.\n"
        "kernel void ot_auc_col_sub_f32(\n"
        "    device float *C_red [[buffer(0)]],\n"
        "    const device float *col_min [[buffer(1)]],\n"
        "    device float *row_gap [[buffer(2)]],\n"
        "    device float *row_max [[buffer(3)]],\n"
        "    constant AucP &P [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= P.n) return;\n"
        "    threadgroup float sh_m1[8], sh_m2[8], sh_mx[8];\n"
        "    const uint n = P.n;\n"
        "    device float *dr = C_red + (ulong)tgid * n;\n"
        "    float m1 = INFINITY, m2 = INFINITY, mx = 0.0f;\n"
        "    for (uint j = lid; j < n; j += 256u) {\n"
        "        float v = dr[j] - col_min[j];\n"
        "        if (v < 0.0f) v = 0.0f;\n"
        "        dr[j] = v;\n"
        "        if (v > mx) mx = v;\n"
        "        if (v < m1) { m2 = m1; m1 = v; }\n"
        "        else if (v < m2) { m2 = v; }\n"
        "    }\n"
        "    // Reduce (m1, m2) inside simdgroup.\n"
        "    for (uint off = 16u; off > 0u; off >>= 1) {\n"
        "        float om1 = simd_shuffle_xor(m1, off);\n"
        "        float om2 = simd_shuffle_xor(m2, off);\n"
        "        if (om1 < m1) { m2 = min(m1, om2); m1 = om1; }\n"
        "        else { m2 = min(m2, om1); }\n"
        "    }\n"
        "    mx = simd_max(mx);\n"
        "    if (sgl == 0u) { sh_m1[sg] = m1; sh_m2[sg] = m2; sh_mx[sg] = mx; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float g1 = INFINITY, g2 = INFINITY, gmx = 0.0f;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            float a = sh_m1[s], b = sh_m2[s];\n"
        "            if (a < g1) { g2 = min(g1, b); g1 = a; }\n"
        "            else { g2 = min(g2, a); }\n"
        "            gmx = max(gmx, sh_mx[s]);\n"
        "        }\n"
        "        row_gap[tgid] = isfinite(g2) ? (g2 - g1) : 0.0f;\n"
        "        row_max[tgid] = gmx;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 4: Initialize Auction state, epsilon schedule, prices, and active queue.\n"
        "kernel void ot_auc_init_state_f32(\n"
        "    const device float *row_gap [[buffer(0)]],\n"
        "    const device float *row_max [[buffer(1)]],\n"
        "    device float *price [[buffer(2)]],\n"
        "    device uint *assign_out [[buffer(3)]],\n"
        "    device uint *col_owner [[buffer(4)]],\n"
        "    device uint *col_max_bid [[buffer(5)]],\n"
        "    device uint *col_winner [[buffer(6)]],\n"
        "    device uint *active0 [[buffer(7)]],\n"
        "    device AucState *st [[buffer(8)]],\n"
        "    constant AucP &P [[buffer(9)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float sh_gap[8], sh_mx[8];\n"
        "    threadgroup uint sh_bad[8];\n"
        "    const uint n = P.n;\n"
        "    float gap = 0.0f, mx = 0.0f;\n"
        "    uint lbad = 0u;\n"
        "    for (uint i = lid; i < n; i += 256u) {\n"
        "        if (col_owner[i] != 0u) lbad = 1u;\n"
        "        gap += row_gap[i];\n"
        "        mx = max(mx, row_max[i]);\n"
        "        price[i] = 0.0f;\n"
        "        assign_out[i] = AUC_UNASSIGNED;\n"
        "        col_owner[i] = AUC_UNASSIGNED;\n"
        "        col_max_bid[i] = 0u;\n"
        "        col_winner[i] = AUC_UNASSIGNED;\n"
        "        active0[i] = i;\n"
        "    }\n"
        "    gap = simd_sum(gap);\n"
        "    mx = simd_max(mx);\n"
        "    uint sg_bad = simd_any(lbad != 0u) ? 1u : 0u;\n"
        "    if (sgl == 0u) { sh_gap[sg] = gap; sh_mx[sg] = mx; sh_bad[sg] = sg_bad; }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float tot_gap = 0.0f, gmx = 0.0f;\n"
        "        uint bad = 0u;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            tot_gap += sh_gap[s];\n"
        "            gmx = max(gmx, sh_mx[s]);\n"
        "            bad |= sh_bad[s];\n"
        "        }\n"
        "        st->bad_input = bad;\n"
        "        st->parity = 0u;\n"
        "        st->iters_done = 0u;\n"
        "        st->eps_stages = 1u;\n"
        "        st->eps_factor = P.eps_factor;\n"
        "        st->c_max_red = gmx;\n"
        "        st->max_iters = P.max_iters;\n"
        "        uint tth = (n <= 64u) ? n : ((n <= 2048u) ? 32u : 0u);\n"
        "        st->tail_thresh = tth;\n"
        "        atomic_store_explicit(&st->next_cnt, 0u, memory_order_relaxed);\n"
        "        st->ind_reset[0] = 0u; st->ind_reset[1] = 1u; st->ind_reset[2] = 1u;\n"
        "        if (bad != 0u || n <= 1u || gmx == 0.0f) {\n"
        "            st->done = 1u;\n"
        "            st->converged = (bad == 0u) ? 1u : 0u;\n"
        "            st->active_cnt = 0u;\n"
        "            st->eps = 0.0f;\n"
        "            st->eps_final = 0.0f;\n"
        "            st->ind_bid[0] = 0u; st->ind_bid[1] = 1u; st->ind_bid[2] = 1u;\n"
        "            st->ind_rows[0] = 0u; st->ind_rows[1] = 1u; st->ind_rows[2] = 1u;\n"
        "            if (bad == 0u) {\n"
        "                st->iters_done = 1u;\n"
        "                for (uint i = 0u; i < n; i++) { assign_out[i] = i; col_owner[i] = i; }\n"
        "            }\n"
        "        } else {\n"
        "            float mean_gap = tot_gap / (float)n;\n"
        "            float e0 = (P.eps_init_req > 0.0f) ? P.eps_init_req\n"
        "                                               : (mean_gap > 0.0f ? mean_gap * 2.0f : gmx * 0.1f);\n"
        "            if (e0 < gmx * 1e-6f) e0 = gmx * 0.05f;\n"
        "            float ef = (P.eps_final_req > 0.0f) ? P.eps_final_req\n"
        "                                                : ((mean_gap > 0.0f ? mean_gap : gmx) / ((float)n * 8.0f));\n"
        "            if (P.eps_final_req == 0.0f && ef < gmx * 1e-7f) ef = gmx * 1e-7f;\n"
        "            if (ef > e0) e0 = ef;\n"
        "            st->eps = e0;\n"
        "            st->eps_final = ef;\n"
        "            st->done = 0u;\n"
        "            st->converged = 0u;\n"
        "            st->active_cnt = n;\n"
        "            st->ind_bid[0] = (n > tth) ? n : 0u; st->ind_bid[1] = 1u; st->ind_bid[2] = 1u;\n"
        "            st->ind_rows[0] = 1u; st->ind_rows[1] = 1u; st->ind_rows[2] = 1u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Indirect-dispatched Bid Phase: 1 TG (256 threads) per active row.\n"
        "kernel void ot_auc_bid_f32(\n"
        "    const device float *C_red [[buffer(0)]],\n"
        "    const device float *price [[buffer(1)]],\n"
        "    const device uint *active0 [[buffer(2)]],\n"
        "    const device uint *active1 [[buffer(3)]],\n"
        "    device uint *row_target [[buffer(4)]],\n"
        "    device uint *row_bid_bits [[buffer(5)]],\n"
        "    device atomic_uint *col_max_bid [[buffer(6)]],\n"
        "    const device AucState *st [[buffer(7)]],\n"
        "    constant AucP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= st->active_cnt) return;\n"
        "    threadgroup float sh_v1[8], sh_v2[8];\n"
        "    threadgroup uint sh_j1[8];\n"
        "    const uint n = P.n;\n"
        "    const uint i = (st->parity == 0u) ? active0[tgid] : active1[tgid];\n"
        "    const device float *row = C_red + (ulong)i * n;\n"
        "    float v1 = INFINITY, v2 = INFINITY;\n"
        "    uint j1 = 0xFFFFFFFFu;\n"
        "    if ((n & 3u) == 0u && n >= 1024u) {\n"
        "        for (uint j = lid * 4u; j < n; j += 1024u) {\n"
        "            float4 cv = *reinterpret_cast<const device float4 *>(row + j);\n"
        "            float4 pv = *reinterpret_cast<const device float4 *>(price + j);\n"
        "            float4 vv = cv + pv;\n"
        "            float arr[4] = { vv.x, vv.y, vv.z, vv.w };\n"
        "            for (uint q = 0u; q < 4u; q++) {\n"
        "                float a = arr[q];\n"
        "                uint jj = j + q;\n"
        "                if (a < v1 || (a == v1 && jj < j1)) { v2 = v1; v1 = a; j1 = jj; }\n"
        "                else if (a < v2) { v2 = a; }\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = lid; j < n; j += 256u) {\n"
        "            float a = row[j] + price[j];\n"
        "            if (a < v1 || (a == v1 && j < j1)) { v2 = v1; v1 = a; j1 = j; }\n"
        "            else if (a < v2) { v2 = a; }\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1) {\n"
        "        float ov1 = simd_shuffle_xor(v1, off);\n"
        "        float ov2 = simd_shuffle_xor(v2, off);\n"
        "        uint oj1 = simd_shuffle_xor(j1, off);\n"
        "        if (ov1 < v1 || (ov1 == v1 && oj1 < j1)) {\n"
        "            v2 = min(v1, ov2);\n"
        "            v1 = ov1;\n"
        "            j1 = oj1;\n"
        "        } else {\n"
        "            v2 = min(v2, ov1);\n"
        "        }\n"
        "    }\n"
        "    if (sgl == 0u) { sh_v1[sg] = v1; sh_v2[sg] = v2; sh_j1[sg] = j1; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float bv1 = INFINITY, bv2 = INFINITY;\n"
        "        uint bj1 = 0u;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            float a = sh_v1[s], b = sh_v2[s];\n"
        "            uint ja = sh_j1[s];\n"
        "            if (ja == 0xFFFFFFFFu) continue;\n"
        "            if (a < bv1 || (a == bv1 && ja < bj1)) {\n"
        "                bv2 = min(bv1, b);\n"
        "                bv1 = a;\n"
        "                bj1 = ja;\n"
        "            } else {\n"
        "                bv2 = min(bv2, a);\n"
        "            }\n"
        "        }\n"
        "        float p_old = price[bj1];\n"
        "        float next_p = p_old + (bv2 - bv1) + st->eps;\n"
        "        if (!isfinite(next_p)) next_p = FLT_MAX;\n"
        "        uint bits = as_type<uint>(next_p);\n"
        "        if (!(next_p > p_old)) {\n"
        "            uint ob = as_type<uint>(p_old);\n"
        "            bits = (ob < 0x7F7FFFFFu) ? (ob + 1u) : 0x7F7FFFFFu;\n"
        "        }\n"
        "        row_target[tgid] = bj1;\n"
        "        row_bid_bits[tgid] = bits;\n"
        "        atomic_fetch_max_explicit(&col_max_bid[bj1], bits, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused single-TG Bulk Claim+Commit+Ctrl + In-SRAM Gauss-Seidel Tail Solver.\n"
        "// Eliminates 3 dispatches/sweep and runs active <= tail_thresh (and full\n"
        "// n <= 64) inside 24.2 KiB TG SRAM at ~100 ns per row bid.\n"
        "kernel void ot_auc_resolve_and_tail_f32(\n"
        "    const device float *C_red [[buffer(0)]],\n"
        "    device float *price [[buffer(1)]],\n"
        "    device uint *assign_out [[buffer(2)]],\n"
        "    device uint *col_owner [[buffer(3)]],\n"
        "    device atomic_uint *col_max_bid [[buffer(4)]],\n"
        "    device atomic_uint *col_winner [[buffer(5)]],\n"
        "    device uint *active0 [[buffer(6)]],\n"
        "    device uint *active1 [[buffer(7)]],\n"
        "    const device uint *row_target [[buffer(8)]],\n"
        "    const device uint *row_bid_bits [[buffer(9)]],\n"
        "    device AucState *st [[buffer(10)]],\n"
        "    constant AucP &P [[buffer(11)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->done != 0u) return;\n"
        "    threadgroup float tg_p[2048];\n"
        "    threadgroup uint tg_own[2048];\n"
        "    threadgroup uint tg_q[2048];\n"
        "    threadgroup float sh_v1[8], sh_v2[8];\n"
        "    threadgroup uint sh_j1[8];\n"
        "    threadgroup uint tg_need_reset;\n"
        "    threadgroup uint tg_head, tg_tail, tg_qcnt, tg_done, tg_wave, tg_bulk_exit;\n"
        "    threadgroup float tg_eps;\n"
        "\n"
        "    const uint n = P.n;\n"
        "    const uint tth = st->tail_thresh;\n"
        "\n"
        "    // Phase 1: Resolve bulk parallel bid wave (when active_cnt > tail_thresh).\n"
        "    if (st->active_cnt > tth) {\n"
        "        const uint ac = st->active_cnt;\n"
        "        const uint par = st->parity;\n"
        "        device uint *cur_q = (par == 0u) ? active0 : active1;\n"
        "        device uint *nxt_q = (par == 0u) ? active1 : active0;\n"
        "        for (uint t = lid; t < ac; t += 256u) {\n"
        "            uint i = cur_q[t];\n"
        "            uint j1 = row_target[t];\n"
        "            uint mb = atomic_load_explicit(&col_max_bid[j1], memory_order_relaxed);\n"
        "            if (row_bid_bits[t] == mb) {\n"
        "                atomic_fetch_min_explicit(&col_winner[j1], i, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint t = lid; t < ac; t += 256u) {\n"
        "            uint i = cur_q[t];\n"
        "            uint j1 = row_target[t];\n"
        "            uint win = atomic_load_explicit(&col_winner[j1], memory_order_relaxed);\n"
        "            if (win == i) {\n"
        "                uint mb = atomic_load_explicit(&col_max_bid[j1], memory_order_relaxed);\n"
        "                price[j1] = as_type<float>(mb);\n"
        "                uint prev = col_owner[j1];\n"
        "                col_owner[j1] = i;\n"
        "                assign_out[i] = j1;\n"
        "                atomic_store_explicit(&col_max_bid[j1], 0u, memory_order_relaxed);\n"
        "                atomic_store_explicit(&col_winner[j1], AUC_UNASSIGNED, memory_order_relaxed);\n"
        "                if (prev != AUC_UNASSIGNED) {\n"
        "                    assign_out[prev] = AUC_UNASSIGNED;\n"
        "                    uint pos = atomic_fetch_add_explicit(&st->next_cnt, 1u, memory_order_relaxed);\n"
        "                    nxt_q[pos] = prev;\n"
        "                }\n"
        "            } else {\n"
        "                uint pos = atomic_fetch_add_explicit(&st->next_cnt, 1u, memory_order_relaxed);\n"
        "                nxt_q[pos] = i;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            tg_need_reset = 0u;\n"
        "            uint nc = atomic_load_explicit(&st->next_cnt, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->next_cnt, 0u, memory_order_relaxed);\n"
        "            st->iters_done += 1u;\n"
        "            if (nc > 0u) {\n"
        "                st->parity ^= 1u;\n"
        "                st->active_cnt = nc;\n"
        "                if (st->iters_done >= st->max_iters) {\n"
        "                    st->done = 1u;\n"
        "                    st->converged = 0u;\n"
        "                }\n"
        "            } else {\n"
        "                if (st->eps <= st->eps_final * 1.0001f || st->iters_done >= st->max_iters) {\n"
        "                    st->done = 1u;\n"
        "                    st->converged = (st->eps <= st->eps_final * 1.0001f) ? 1u : 0u;\n"
        "                    st->active_cnt = 0u;\n"
        "                } else {\n"
        "                    float ne = st->eps / st->eps_factor;\n"
        "                    if (ne < st->eps_final) ne = st->eps_final;\n"
        "                    st->eps = ne;\n"
        "                    st->eps_stages += 1u;\n"
        "                    tg_need_reset = 1u;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (tg_need_reset != 0u) {\n"
        "            float pm = INFINITY;\n"
        "            for (uint j = lid; j < n; j += 256u) pm = min(pm, price[j]);\n"
        "            pm = simd_min(pm);\n"
        "            if (sgl == 0u) sh_v1[sg] = pm;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float gmin = sh_v1[0];\n"
        "            for (uint s = 1u; s < 8u; s++) gmin = min(gmin, sh_v1[s]);\n"
        "            for (uint i = lid; i < n; i += 256u) {\n"
        "                float np = price[i] - gmin;\n"
        "                price[i] = (np > 0.0f) ? np : 0.0f;\n"
        "                assign_out[i] = AUC_UNASSIGNED;\n"
        "                col_owner[i] = AUC_UNASSIGNED;\n"
        "                atomic_store_explicit(&col_max_bid[i], 0u, memory_order_relaxed);\n"
        "                atomic_store_explicit(&col_winner[i], AUC_UNASSIGNED, memory_order_relaxed);\n"
        "                active0[i] = i;\n"
        "            }\n"
        "            if (lid == 0u) { st->parity = 0u; st->active_cnt = n; }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Phase 2: In-SRAM Gauss-Seidel Tail (and full solve for n <= 256!).\n"
        "    if (st->done == 0u && st->active_cnt > 0u && st->active_cnt <= tth && n <= 2048u) {\n"
        "        const uint ac = st->active_cnt;\n"
        "        device uint *cur_q = (st->parity == 0u) ? active0 : active1;\n"
        "        for (uint j = lid; j < n; j += 256u) {\n"
        "            tg_p[j] = price[j];\n"
        "            tg_own[j] = col_owner[j];\n"
        "        }\n"
        "        for (uint t = lid; t < ac; t += 256u) tg_q[t] = cur_q[t];\n"
        "        if (lid == 0u) {\n"
        "            tg_head = 0u;\n"
        "            tg_tail = ac & 2047u;\n"
        "            tg_qcnt = ac;\n"
        "            tg_wave = ac;\n"
        "            tg_eps = st->eps;\n"
        "            tg_done = 0u;\n"
        "            tg_bulk_exit = 0u;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        const bool n_al4 = ((n & 3u) == 0u && n >= 1024u);\n"
        "        for (uint step = 0u; step < 32768u; step++) {\n"
        "            if (tg_done != 0u) break;\n"
        "            if (tg_qcnt == 0u) {\n"
        "                if (lid == 0u) {\n"
        "                    st->iters_done += 1u;\n"
        "                    if (tg_eps <= st->eps_final * 1.0001f || st->iters_done >= st->max_iters) {\n"
        "                        st->done = 1u;\n"
        "                        st->converged = (tg_eps <= st->eps_final * 1.0001f) ? 1u : 0u;\n"
        "                        st->active_cnt = 0u;\n"
        "                        tg_done = 1u;\n"
        "                    } else {\n"
        "                        float ne = tg_eps / st->eps_factor;\n"
        "                        if (ne < st->eps_final) ne = st->eps_final;\n"
        "                        tg_eps = ne;\n"
        "                        st->eps = ne;\n"
        "                        st->eps_stages += 1u;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tg_done != 0u) break;\n"
        "                float pm = INFINITY;\n"
        "                for (uint j = lid; j < n; j += 256u) pm = min(pm, tg_p[j]);\n"
        "                pm = simd_min(pm);\n"
        "                if (sgl == 0u) sh_v1[sg] = pm;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float gmin = sh_v1[0];\n"
        "                for (uint s = 1u; s < 8u; s++) gmin = min(gmin, sh_v1[s]);\n"
        "                for (uint i = lid; i < n; i += 256u) {\n"
        "                    float np = tg_p[i] - gmin;\n"
        "                    tg_p[i] = (np > 0.0f) ? np : 0.0f;\n"
        "                    tg_own[i] = AUC_UNASSIGNED;\n"
        "                    assign_out[i] = AUC_UNASSIGNED;\n"
        "                    atomic_store_explicit(&col_max_bid[i], 0u, memory_order_relaxed);\n"
        "                    atomic_store_explicit(&col_winner[i], AUC_UNASSIGNED, memory_order_relaxed);\n"
        "                    active0[i] = i;\n"
        "                    if (n <= tth) tg_q[i] = i;\n"
        "                }\n"
        "                if (lid == 0u) {\n"
        "                    st->parity = 0u;\n"
        "                    st->active_cnt = n;\n"
        "                    if (n <= tth) {\n"
        "                        tg_head = 0u; tg_tail = n & 2047u; tg_qcnt = n; tg_wave = n;\n"
        "                    } else {\n"
        "                        tg_done = 1u; // exit to 20-core bulk parallel phase!\n"
        "                        tg_bulk_exit = 1u;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                if (tg_done != 0u) break;\n"
        "            }\n"
        "\n"
        "            const uint row_i = tg_q[tg_head];\n"
        "            const device float *row = C_red + (ulong)row_i * n;\n"
        "            float v1 = INFINITY, v2 = INFINITY;\n"
        "            uint j1 = 0xFFFFFFFFu;\n"
        "            if (n_al4) {\n"
        "                for (uint j = lid * 4u; j < n; j += 1024u) {\n"
        "                    float4 cv = *reinterpret_cast<const device float4 *>(row + j);\n"
        "                    float4 pv = *reinterpret_cast<const threadgroup float4 *>(tg_p + j);\n"
        "                    float4 vv = cv + pv;\n"
        "                    float a0 = vv.x, a1 = vv.y, a2 = vv.z, a3 = vv.w;\n"
        "                    if (a0 < v1 || (a0 == v1 && (j+0u) < j1)) { v2 = v1; v1 = a0; j1 = j+0u; } else if (a0 < v2) v2 = a0;\n"
        "                    if (a1 < v1 || (a1 == v1 && (j+1u) < j1)) { v2 = v1; v1 = a1; j1 = j+1u; } else if (a1 < v2) v2 = a1;\n"
        "                    if (a2 < v1 || (a2 == v1 && (j+2u) < j1)) { v2 = v1; v1 = a2; j1 = j+2u; } else if (a2 < v2) v2 = a2;\n"
        "                    if (a3 < v1 || (a3 == v1 && (j+3u) < j1)) { v2 = v1; v1 = a3; j1 = j+3u; } else if (a3 < v2) v2 = a3;\n"
        "                }\n"
        "            } else {\n"
        "                for (uint j = lid; j < n; j += 256u) {\n"
        "                    float a = row[j] + tg_p[j];\n"
        "                    if (a < v1 || (a == v1 && j < j1)) { v2 = v1; v1 = a; j1 = j; }\n"
        "                    else if (a < v2) { v2 = a; }\n"
        "                }\n"
        "            }\n"
        "            for (uint off = 16u; off > 0u; off >>= 1) {\n"
        "                float ov1 = simd_shuffle_xor(v1, off);\n"
        "                float ov2 = simd_shuffle_xor(v2, off);\n"
        "                uint oj1 = simd_shuffle_xor(j1, off);\n"
        "                if (ov1 < v1 || (ov1 == v1 && oj1 < j1)) {\n"
        "                    v2 = min(v1, ov2); v1 = ov1; j1 = oj1;\n"
        "                } else {\n"
        "                    v2 = min(v2, ov1);\n"
        "                }\n"
        "            }\n"
        "            if (sgl == 0u) { sh_v1[sg] = v1; sh_v2[sg] = v2; sh_j1[sg] = j1; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == 0u) {\n"
        "                float bv1 = INFINITY, bv2 = INFINITY;\n"
        "                uint bj1 = 0u;\n"
        "                for (uint s = 0u; s < 8u; s++) {\n"
        "                    float a = sh_v1[s], b = sh_v2[s];\n"
        "                    uint ja = sh_j1[s];\n"
        "                    if (ja == 0xFFFFFFFFu) continue;\n"
        "                    if (a < bv1 || (a == bv1 && ja < bj1)) {\n"
        "                        bv2 = min(bv1, b); bv1 = a; bj1 = ja;\n"
        "                    } else {\n"
        "                        bv2 = min(bv2, a);\n"
        "                    }\n"
        "                }\n"
        "                float p_old = tg_p[bj1];\n"
        "                float np = p_old + (bv2 - bv1) + tg_eps;\n"
        "                if (!isfinite(np)) np = FLT_MAX;\n"
        "                if (!(np > p_old)) {\n"
        "                    uint ob = as_type<uint>(p_old);\n"
        "                    np = as_type<float>((ob < 0x7F7FFFFFu) ? (ob + 1u) : 0x7F7FFFFFu);\n"
        "                }\n"
        "                tg_p[bj1] = np;\n"
        "                uint prev = tg_own[bj1];\n"
        "                tg_own[bj1] = row_i;\n"
        "                assign_out[row_i] = bj1;\n"
        "                tg_head = (tg_head + 1u) & 2047u;\n"
        "                tg_qcnt -= 1u;\n"
        "                if (prev != AUC_UNASSIGNED) {\n"
        "                    assign_out[prev] = AUC_UNASSIGNED;\n"
        "                    tg_q[tg_tail] = prev;\n"
        "                    tg_tail = (tg_tail + 1u) & 2047u;\n"
        "                    tg_qcnt += 1u;\n"
        "                }\n"
        "                if (tg_wave > 0u) tg_wave -= 1u;\n"
        "                if (tg_wave == 0u) {\n"
        "                    st->iters_done += 1u;\n"
        "                    tg_wave = (tg_qcnt > 0u) ? tg_qcnt : 1u;\n"
        "                    if (st->iters_done >= st->max_iters && tg_qcnt > 0u) {\n"
        "                        st->done = 1u;\n"
        "                        st->converged = 0u;\n"
        "                        tg_done = 1u;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        for (uint j = lid; j < n; j += 256u) {\n"
        "            price[j] = tg_p[j];\n"
        "            col_owner[j] = tg_own[j];\n"
        "        }\n"
        "        if (st->done == 0u && tg_bulk_exit == 0u && tg_qcnt > 0u) {\n"
        "            device uint *wq = (st->parity == 0u) ? active0 : active1;\n"
        "            for (uint t = lid; t < tg_qcnt; t += 256u) {\n"
        "                wq[t] = tg_q[(tg_head + t) & 2047u];\n"
        "            }\n"
        "            if (lid == 0u) st->active_cnt = tg_qcnt;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (lid == 0u) {\n"
        "        if (st->done != 0u) {\n"
        "            st->ind_bid[0] = 0u;\n"
        "            st->ind_rows[0] = 0u;\n"
        "        } else {\n"
        "            st->ind_bid[0] = (st->active_cnt > tth) ? st->active_cnt : 0u;\n"
        "            st->ind_rows[0] = 1u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Finalize: complete any unassigned rows into free cols (guaranteed bijection!),\n"
        "// compute exact total cost in float2 TwoSum, and write optional 4-float summary.\n"
        "kernel void ot_auc_finalize_f32(\n"
        "    const device float *C [[buffer(0)]],\n"
        "    device uint *assign_out [[buffer(1)]],\n"
        "    const device uint *col_owner [[buffer(2)]],\n"
        "    device uint *active0 [[buffer(3)]],\n"
        "    device uint *active1 [[buffer(4)]],\n"
        "    device AucState *st [[buffer(5)]],\n"
        "    device float *summary_out [[buffer(6)]],\n"
        "    constant AucP &P [[buffer(7)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float sh_hi[8], sh_lo[8];\n"
        "    const uint n = P.n;\n"
        "    if (lid == 0u && st->bad_input == 0u) {\n"
        "        if (st->converged == 0u) {\n"
        "            uint free_j = 0u;\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                if (assign_out[i] == AUC_UNASSIGNED) {\n"
        "                    while (free_j < n && col_owner[free_j] != AUC_UNASSIGNED) free_j++;\n"
        "                    if (free_j < n) assign_out[i] = free_j++;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    float2 tc = float2(0.0f);\n"
        "    if (st->bad_input == 0u) {\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            uint j = assign_out[i];\n"
        "            if (j < n) tc = dd_add(tc, C[(ulong)i * n + j]);\n"
        "        }\n"
        "    }\n"
        "    float s_hi = simd_sum(tc.x), s_lo = simd_sum(tc.y);\n"
        "    if (sgl == 0u) { sh_hi[sg] = s_hi; sh_lo[sg] = s_lo; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, float2(sh_hi[s], sh_lo[s]));\n"
        "        st->total_cost_hi = tot.x;\n"
        "        st->total_cost_lo = tot.y;\n"
        "        if (P.summary_mode != 0u) {\n"
        "            summary_out[0] = tot.x + tot.y;\n"
        "            summary_out[1] = (float)st->iters_done;\n"
        "            summary_out[2] = (float)st->eps_stages;\n"
        "            summary_out[3] = (float)st->converged;\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Metal Pipeline Cache (MTLMathModeSafe + Partial-Init ARC Cleanup)
// ---------------------------------------------------------------------------

typedef struct ot_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib_sk;
    id<MTLLibrary> lib_sw;
    id<MTLLibrary> lib_auc;
    // Library 1: Sinkhorn + Barycentric
    id<MTLComputePipelineState> norm;
    id<MTLComputePipelineState> sk_init;
    id<MTLComputePipelineState> prep_colvec;
    id<MTLComputePipelineState> flash_lse;
    id<MTLComputePipelineState> flash_lse_d64;
    id<MTLComputePipelineState> flash_cost;
    id<MTLComputePipelineState> sk_err_reduce;
    id<MTLComputePipelineState> sk_finalize;
    id<MTLComputePipelineState> dense_lse_row;
    id<MTLComputePipelineState> dense_lse_col_chunk;
    id<MTLComputePipelineState> dense_lse_col_merge;
    id<MTLComputePipelineState> dense_plan_cost;
    id<MTLComputePipelineState> bary_flash;
    id<MTLComputePipelineState> bary_flash_d64;
    id<MTLComputePipelineState> bary_flash_32x128;
    // Library 2: Sliced Wasserstein
    id<MTLComputePipelineState> sw_gen_theta;
    id<MTLComputePipelineState> sw_ortho_theta;
    id<MTLComputePipelineState> sw_proj;
    id<MTLComputePipelineState> sw_radix_single;
    id<MTLComputePipelineState> sw_radix_hist;
    id<MTLComputePipelineState> sw_radix_scan;
    id<MTLComputePipelineState> sw_radix_scatter;
    id<MTLComputePipelineState> sw_wp_eq;
    id<MTLComputePipelineState> sw_prefix_cdf;
    id<MTLComputePipelineState> sw_wp_mp;
    id<MTLComputePipelineState> sw_reduce_final;
    // Library 3: Auction
    id<MTLComputePipelineState> auc_row_min;
    id<MTLComputePipelineState> auc_col_min;
    id<MTLComputePipelineState> auc_col_sub;
    id<MTLComputePipelineState> auc_init_state;
    id<MTLComputePipelineState> auc_bid;
    id<MTLComputePipelineState> auc_resolve_tail;
    id<MTLComputePipelineState> auc_finalize;
} ot_gpu_cache;

#define OT_GPU_CACHE_MAX 4
static pthread_mutex_t g_ot_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ot_gpu_cache g_ot_caches[OT_GPU_CACHE_MAX];
static int g_ot_cache_count = 0;

static void clear_ot_cache(ot_gpu_cache *c)
{
    c->dev = nil;
    c->lib_sk = nil;
    c->lib_sw = nil;
    c->lib_auc = nil;
    c->norm = nil;
    c->sk_init = nil;
    c->prep_colvec = nil;
    c->flash_lse = nil;
    c->flash_lse_d64 = nil;
    c->flash_cost = nil;
    c->sk_err_reduce = nil;
    c->sk_finalize = nil;
    c->dense_lse_row = nil;
    c->dense_lse_col_chunk = nil;
    c->dense_lse_col_merge = nil;
    c->dense_plan_cost = nil;
    c->bary_flash = nil;
    c->bary_flash_d64 = nil;
    c->bary_flash_32x128 = nil;
    c->sw_gen_theta = nil;
    c->sw_ortho_theta = nil;
    c->sw_proj = nil;
    c->sw_radix_single = nil;
    c->sw_radix_hist = nil;
    c->sw_radix_scan = nil;
    c->sw_radix_scatter = nil;
    c->sw_wp_eq = nil;
    c->sw_prefix_cdf = nil;
    c->sw_wp_mp = nil;
    c->sw_reduce_final = nil;
    c->auc_row_min = nil;
    c->auc_col_min = nil;
    c->auc_col_sub = nil;
    c->auc_init_state = nil;
    c->auc_bid = nil;
    c->auc_resolve_tail = nil;
    c->auc_finalize = nil;
}

static id<MTLComputePipelineState>
make_ot_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name,
            char *message, size_t message_size)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (message != NULL && message_size > 0u) {
            snprintf(message, message_size, "missing Metal function %s",
                     name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && message != NULL && message_size > 0u) {
        snprintf(message, message_size, "PSO failed for %s: %s",
                 name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static id<MTLLibrary> compile_ot_lib(id<MTLDevice> dev, NSString *src,
                                     const char *tag, char *message,
                                     size_t message_size)
{
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil && message != NULL && message_size > 0u) {
        snprintf(message, message_size, "Metal compile failed (%s): %s", tag,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return lib;
}

static ot_gpu_cache *get_ot_gpu_cache(id<MTLDevice> dev, char *message,
                                      size_t message_size)
{
    pthread_mutex_lock(&g_ot_cache_mu);
    for (int i = 0; i < g_ot_cache_count; i++) {
        if (g_ot_caches[i].dev == dev) {
            pthread_mutex_unlock(&g_ot_cache_mu);
            return &g_ot_caches[i];
        }
    }
    if (g_ot_cache_count >= OT_GPU_CACHE_MAX) {
        pthread_mutex_unlock(&g_ot_cache_mu);
        set_msg(message, message_size, "too many Metal devices for ot cache");
        return NULL;
    }

    ot_gpu_cache *c = &g_ot_caches[g_ot_cache_count];
    clear_ot_cache(c);
    c->dev = dev;

    @autoreleasepool {
        c->lib_sk = compile_ot_lib(dev, ot_sinkhorn_bary_metal_source(),
                                   "sinkhorn_bary", message, message_size);
        c->lib_sw = compile_ot_lib(dev, ot_sw_metal_source(), "sliced_w",
                                   message, message_size);
        c->lib_auc = compile_ot_lib(dev, ot_auction_metal_source(), "auction",
                                    message, message_size);
        if (c->lib_sk == nil || c->lib_sw == nil || c->lib_auc == nil) {
            clear_ot_cache(c);
            pthread_mutex_unlock(&g_ot_cache_mu);
            return NULL;
        }
        c->norm = make_ot_pso(dev, c->lib_sk, @"ot_norm_f32", message,
                              message_size);
        c->sk_init = make_ot_pso(dev, c->lib_sk, @"ot_sk_init_f32", message,
                                 message_size);
        c->prep_colvec = make_ot_pso(dev, c->lib_sk, @"ot_prep_colvec_f32",
                                     message, message_size);
        c->flash_lse = make_ot_pso(dev, c->lib_sk, @"ot_flash_lse_64x64_f32",
                                   message, message_size);
        c->flash_lse_d64 = make_ot_pso(dev, c->lib_sk, @"ot_flash_lse_d64_f32",
                                       message, message_size);
        c->flash_cost = make_ot_pso(dev, c->lib_sk, @"ot_flash_cost_64x64_f32",
                                    message, message_size);
        c->sk_err_reduce = make_ot_pso(dev, c->lib_sk, @"ot_sk_err_reduce_f32",
                                       message, message_size);
        c->sk_finalize = make_ot_pso(dev, c->lib_sk, @"ot_sk_finalize_f32",
                                     message, message_size);
        c->dense_lse_row = make_ot_pso(dev, c->lib_sk, @"ot_dense_lse_row_f32",
                                       message, message_size);
        c->dense_lse_col_chunk = make_ot_pso(
            dev, c->lib_sk, @"ot_dense_lse_col_chunk_f32", message,
            message_size);
        c->dense_lse_col_merge = make_ot_pso(
            dev, c->lib_sk, @"ot_dense_lse_col_merge_f32", message,
            message_size);
        c->dense_plan_cost = make_ot_pso(
            dev, c->lib_sk, @"ot_dense_plan_cost_f32", message, message_size);
        c->bary_flash = make_ot_pso(dev, c->lib_sk, @"ot_bary_flash_32x64_f32",
                                    message, message_size);
        c->bary_flash_d64 = make_ot_pso(
            dev, c->lib_sk, @"ot_bary_flash_d64_f32", message, message_size);
        c->bary_flash_32x128 = make_ot_pso(
            dev, c->lib_sk, @"ot_bary_flash_32x128_f32", message, message_size);

        c->sw_gen_theta = make_ot_pso(dev, c->lib_sw, @"ot_sw_gen_theta_f32",
                                      message, message_size);
        c->sw_ortho_theta = make_ot_pso(
            dev, c->lib_sw, @"ot_sw_ortho_theta_f32", message, message_size);
        c->sw_proj = make_ot_pso(dev, c->lib_sw, @"ot_sw_proj_64x64_f32",
                                 message, message_size);
        c->sw_radix_single = make_ot_pso(
            dev, c->lib_sw, @"ot_sw_radix_single_2d", message, message_size);
        c->sw_radix_hist = make_ot_pso(dev, c->lib_sw, @"ot_sw_radix_hist_2d",
                                       message, message_size);
        c->sw_radix_scan = make_ot_pso(dev, c->lib_sw, @"ot_sw_radix_scan_2d",
                                       message, message_size);
        c->sw_radix_scatter = make_ot_pso(
            dev, c->lib_sw, @"ot_sw_radix_scatter_2d", message, message_size);
        c->sw_wp_eq = make_ot_pso(dev, c->lib_sw, @"ot_sw_wp_uniform_eq_2d",
                                  message, message_size);
        c->sw_prefix_cdf = make_ot_pso(dev, c->lib_sw, @"ot_sw_prefix_cdf_2d",
                                       message, message_size);
        c->sw_wp_mp = make_ot_pso(dev, c->lib_sw, @"ot_sw_wp_mergepath_2d",
                                  message, message_size);
        c->sw_reduce_final = make_ot_pso(
            dev, c->lib_sw, @"ot_sw_reduce_final_f32", message, message_size);

        c->auc_row_min = make_ot_pso(dev, c->lib_auc, @"ot_auc_row_min_f32",
                                     message, message_size);
        c->auc_col_min = make_ot_pso(dev, c->lib_auc, @"ot_auc_col_min_f32",
                                     message, message_size);
        c->auc_col_sub = make_ot_pso(dev, c->lib_auc, @"ot_auc_col_sub_f32",
                                     message, message_size);
        c->auc_init_state = make_ot_pso(
            dev, c->lib_auc, @"ot_auc_init_state_f32", message, message_size);
        c->auc_bid = make_ot_pso(dev, c->lib_auc, @"ot_auc_bid_f32", message,
                                 message_size);
        c->auc_resolve_tail = make_ot_pso(
            dev, c->lib_auc, @"ot_auc_resolve_and_tail_f32", message,
            message_size);
        c->auc_finalize = make_ot_pso(dev, c->lib_auc, @"ot_auc_finalize_f32",
                                      message, message_size);
    }

    if (c->norm == nil || c->sk_init == nil || c->prep_colvec == nil ||
        c->flash_lse == nil || c->flash_lse_d64 == nil ||
        c->flash_cost == nil ||
        c->sk_err_reduce == nil || c->sk_finalize == nil ||
        c->dense_lse_row == nil || c->dense_lse_col_chunk == nil ||
        c->dense_lse_col_merge == nil || c->dense_plan_cost == nil ||
        c->bary_flash == nil || c->bary_flash_d64 == nil ||
        c->bary_flash_32x128 == nil || c->sw_gen_theta == nil ||
        c->sw_ortho_theta == nil || c->sw_proj == nil ||
        c->sw_radix_single == nil || c->sw_radix_hist == nil ||
        c->sw_radix_scan == nil || c->sw_radix_scatter == nil ||
        c->sw_wp_eq == nil || c->sw_prefix_cdf == nil || c->sw_wp_mp == nil ||
        c->sw_reduce_final == nil || c->auc_row_min == nil ||
        c->auc_col_min == nil || c->auc_col_sub == nil ||
        c->auc_init_state == nil || c->auc_bid == nil ||
        c->auc_resolve_tail == nil || c->auc_finalize == nil) {
        clear_ot_cache(c);
        pthread_mutex_unlock(&g_ot_cache_mu);
        return NULL;
    }

    g_ot_cache_count++;
    pthread_mutex_unlock(&g_ot_cache_mu);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (ZERO addCompletedHandler!)
// ---------------------------------------------------------------------------

enum {
    OSC_PRIV_0 = 0, // x_norm / c_red / u_buf
    OSC_PRIV_1 = 1, // y_norm / col_min / v_buf
    OSC_PRIV_2 = 2, // log2_a / row_gap / ping_k
    OSC_PRIV_3 = 3, // log2_b / row_max / th_hist
    OSC_PRIV_4 = 4, // col_vec / price / u_wts
    OSC_PRIV_5 = 5, // err_part / col_owner / v_wts
    OSC_PRIV_6 = 6, // cost_part / col_max_bid / ping_v
    OSC_PRIV_7 = 7, // chunk_ml / col_winner / cdf_a
    OSC_PRIV_8 = 8, // active0 / cdf_b
    OSC_PRIV_9 = 9, // active1 / theta_gen
    OSC_PRIV_10 = 10, // row_target / proj_part
    OSC_PRIV_11 = 11, // row_bid_bits / scratch_summary
    OSC_PRIV_12 = 12, // scratch_p_unused / extra
    OSC_PRIV_COUNT = 13
};

enum {
    OSC_SH_STATE = 0, // SkState / AucState / scalar output
    OSC_SH_AUX = 1,   // shared helper (e.g. col_vec / proj_part / self-OT)
    OSC_SH_AUX2 = 2,
    OSC_SH_COUNT = 3
};

@interface BmOtScratch : NSObject {
@public
    id<MTLBuffer> _priv[OSC_PRIV_COUNT];
    id<MTLBuffer> _sh[OSC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmOtScratch
- (void)dealloc
{
    for (int i = 0; i < OSC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < OSC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_ot_priv(BmOtScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_ot_sh(BmOtScratch *sc, id<MTLDevice> dev, int slot,
                        size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmOtScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmOtScratch *> *_slots;
}
- (BmOtScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmOtScratch *)sc;
@end

@implementation BmOtScratchPool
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
- (BmOtScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmOtScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmOtScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmOtScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmOtScratch *)sc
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
// Engine Handle, Synchronization, & Shape-Key-Aware Adaptive Hetero State
// ---------------------------------------------------------------------------

enum {
    OT_OP_FLASH_SINKHORN = 0,
    OT_OP_DENSE_SINKHORN = 1,
    OT_OP_BARYCENTRIC = 2,
    OT_OP_SLICED_W = 3,
    OT_OP_AUCTION = 4,
    OT_OP_COUNT = 5
};

typedef struct ot_hetero_state {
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
} ot_hetero_state;

struct bm_gpu_ot {
    bm_ot_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    ot_gpu_cache *cache;
    BmOtScratch *sync_scratch;
    BmOtScratchPool *encode_pool;
    float user_split_frac;
    ot_hetero_state hetero[OT_OP_COUNT];
    float *hetero_pack_buf;
    size_t hetero_pack_cap;
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_ot *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + OT_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_ot *eng, id<MTLCommandBuffer> cb,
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
    if (*slot <= 0.0 || cur > (*slot) * OT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = OT_HETERO_RATE_WEIGHT * cur +
                (1.0 - OT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > OT_HETERO_OH_CAP_NS) return;
    if (*slot <= 0.0 || (double)ns * OT_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = OT_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - OT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_ot *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    ot_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < OT_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_ot *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    ot_hetero_state *tr = &eng->hetero[op];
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
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f < OT_HETERO_MIN_FRAC) f = OT_HETERO_MIN_FRAC;
        if (f > OT_HETERO_MAX_FRAC) f = OT_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > OT_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_ot *eng, int op, uint64_t key, double gpu_work,
                          double cpu_work, uint64_t commit_uptime_ns,
                          id<MTLCommandBuffer> cb, uint64_t cpu_dur_ns,
                          uint64_t gpu_wall_ns, int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) return;
    ot_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) return;
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    if (used_wait_ts && cb != nil) {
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
        if (tr->gpu_frac < OT_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u) {
                double nf = tr->gpu_frac + 0.03;
                if (nf > OT_HETERO_MAX_FRAC) nf = OT_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
            } else if (tr->early_streak >= 3u) {
                double nf = tr->gpu_frac + 0.008;
                if (nf > OT_HETERO_MAX_FRAC) nf = OT_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.20 * (diff / scale);
            if (step < -0.08) step = -0.08;
            double nf = tr->gpu_frac + step;
            if (nf < OT_HETERO_MIN_FRAC) nf = OT_HETERO_MIN_FRAC;
            tr->gpu_frac = nf;
        }
    }
}

static inline bm_ot_mode resolve_mode(bm_ot_mode req, int any_priv,
                                      uint64_t work, uint64_t gpu_min,
                                      uint64_t hetero_min)
{
    if (req != BM_OT_AUTO) {
        return req;
    }
    if (any_priv) {
        return BM_OT_GPU;
    }
    if (work >= hetero_min) {
        return BM_OT_HETERO;
    }
    if (work >= gpu_min) {
        return BM_OT_GPU;
    }
    return BM_OT_CPU;
}

bm_status bm_gpu_ot_create(void *device, void *queue, bm_ot_mode mode,
                           bm_gpu_ot **out, char *message, size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    if (mode != BM_OT_AUTO && mode != BM_OT_GPU && mode != BM_OT_CPU &&
        mode != BM_OT_HETERO) {
        set_msg(message, message_size, "invalid bm_ot_mode");
        return BM_ERR_ARG;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "queue device does not match device");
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
            set_msg(message, message_size, "failed to create command queue");
            return BM_ERR_METAL;
        }
    }
    ot_gpu_cache *cache = get_ot_gpu_cache(dev, message, message_size);
    if (cache == NULL) {
        return BM_ERR_METAL;
    }
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    BmOtScratch *sc = [[BmOtScratch alloc] init];
    BmOtScratchPool *pool = [[BmOtScratchPool alloc] init];
    if (ev == nil || sc == nil || pool == nil) {
        set_msg(message, message_size, "failed to allocate ot Metal sync");
        return BM_ERR_MEMORY;
    }
    bm_gpu_ot *eng = (bm_gpu_ot *)calloc(1u, sizeof(bm_gpu_ot));
    if (eng == NULL) {
        set_msg(message, message_size, "out of memory allocating ot ctx");
        return BM_ERR_MEMORY;
    }
    eng->mode = mode;
    eng->dev = dev;
    eng->queue = q;
    eng->event = ev;
    eng->cache = cache;
    eng->sync_scratch = sc;
    eng->encode_pool = pool;
    pthread_mutex_init(&eng->lock, NULL);
    *out = eng;
    return BM_OK;
}

void bm_gpu_ot_free(bm_gpu_ot *ctx)
{
    if (ctx == NULL) {
        return;
    }
    pthread_mutex_destroy(&ctx->lock);
    free(ctx->hetero_pack_buf);
    ctx->hetero_pack_buf = NULL;
    ctx->hetero_pack_cap = 0u;
    ctx->encode_pool = nil;
    ctx->sync_scratch = nil;
    ctx->event = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_ot_set_split(bm_gpu_ot *ctx, float gpu_frac)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    if (isnan(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_RANGE;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = (gpu_frac <= 0.0f) ? 0.0f : gpu_frac;
    if (ctx->user_split_frac == 0.0f) {
        memset(ctx->hetero, 0, sizeof ctx->hetero);
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Composable Zero-Wait GPU Encoders (Pre-Validate + Pre-Alloc First!)
// ---------------------------------------------------------------------------

static bm_status encode_flash_sinkhorn_core(
    bm_gpu_ot *ctx, id<MTLCommandBuffer> cb, BmOtScratch *sc, uint32_t n,
    uint32_t m, uint32_t d, id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> yb,
    size_t y_off, id<MTLBuffer> ab, size_t a_off, id<MTLBuffer> bb,
    size_t b_off, id<MTLBuffer> fb, size_t f_off, id<MTLBuffer> gb,
    size_t g_off, id<MTLBuffer> sum_b, size_t sum_off, int compute_summary,
    const ot_gpu_sk_cfg *cfg)
{
    ot_gpu_cache *c = ctx->cache;
    id<MTLComputePipelineState> lse_pso =
        (d <= 64u) ? c->flash_lse_d64 : c->flash_lse;
    const uint32_t lse_tg = (d <= 64u) ? 128u : 256u;
    const uint32_t lse_br = (d <= 64u) ? 32u : 64u;
    if (!pso_supports_tg(c->norm, 128u) || !pso_supports_tg(c->sk_init, 256u) ||
        !pso_supports_tg(c->prep_colvec, 256u) ||
        !pso_supports_tg(lse_pso, lse_tg) ||
        !pso_supports_tg(c->flash_cost, 256u) ||
        !pso_supports_tg(c->sk_err_reduce, 256u) ||
        !pso_supports_tg(c->sk_finalize, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t ntg_n = (n + 63u) >> 6;
    const uint32_t ntg_lse_n = (n + lse_br - 1u) / lse_br;
    const uint32_t ntg_lse_m = (m + lse_br - 1u) / lse_br;
    const uint32_t max_nm = n > m ? n : m;
    const uint32_t max_ntg = ntg_lse_n > ntg_lse_m ? ntg_lse_n : ntg_lse_m;
    const uint32_t need_sum = (sum_b != nil || compute_summary) ? 1u : 0u;

    // Pre-allocate ALL scratch buffers BEFORE opening any compute encoder!
    if (!ensure_ot_priv(sc, ctx->dev, OSC_PRIV_0, (size_t)n * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_1, (size_t)m * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_2, (size_t)n * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_3, (size_t)m * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_4, (size_t)max_nm * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_5, (size_t)max_ntg * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_6, (size_t)max_ntg * 24u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_11, 64u) ||
        !ensure_ot_sh(sc, ctx->dev, OSC_SH_STATE, sizeof(gpu_ot_sk_state))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    // 1. Precompute norms and log2 weights + zero potentials.
    {
        uint32_t info[4] = {0u, n, d, (uint32_t)cfg->metric};
        [enc setComputePipelineState:c->norm];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:1];
        [enc setBytes:info length:sizeof info atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 3u) >> 2, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    {
        uint32_t info[4] = {0u, m, d, (uint32_t)cfg->metric};
        [enc setComputePipelineState:c->norm];
        [enc setBuffer:yb offset:y_off atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:1];
        [enc setBytes:info length:sizeof info atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((m + 3u) >> 2, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    {
        uint32_t info[4] = {n, m, 1u, (cfg->rho == 0.0f) ? 1u : 0u};
        [enc setComputePipelineState:c->sk_init];
        [enc setBuffer:ab offset:a_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:3];
        [enc setBuffer:fb offset:f_off atIndex:4];
        [enc setBuffer:gb offset:g_off atIndex:5];
        [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:6];
        [enc setBytes:info length:sizeof info atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    const int fixed = (cfg->flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;
    for (uint32_t it = 0u; it < cfg->max_iters; it++) {
        const float eps_t = gpu_eps_at_iter(cfg, it);
        const float tau_t = gpu_tau_for_eps(cfg->rho, eps_t);
        const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps_t);
        const float scale_out = (float)(-(double)tau_t * (double)eps_t * OT_LN2);
        const uint32_t check_conv = (!fixed && it > 0u) ? 1u : 0u;
        const uint32_t do_chk =
            (!fixed && eps_t <= cfg->eps * 1.0001f &&
             (((it + 1u) % cfg->check_every) == 0u ||
              (it + 1u) == cfg->max_iters))
                ? 1u
                : 0u;

        // Prep g_vec -> update f
        {
            uint32_t info[4] = {m, check_conv, 0u, 0u};
            [enc setComputePipelineState:c->prep_colvec];
            [enc setBuffer:gb offset:g_off atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:2];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:3];
            [enc setBytes:info length:sizeof info atIndex:4];
            [enc setBytes:&inv_eps_l2 length:sizeof inv_eps_l2 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((m + 255u) >> 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            gpu_ot_flash_p fp = {.r_start = 0u,
                                 .r_count = n,
                                 .c_count = m,
                                 .d = d,
                                 .metric = (uint32_t)cfg->metric,
                                 .compute_err = do_chk,
                                 .check_conv = check_conv,
                                 .iter_idx = it + 1u,
                                 .inv_eps_l2 = inv_eps_l2,
                                 .scale_out = scale_out,
                                 .eps = eps_t,
                                 .rho = cfg->rho};
            [enc setComputePipelineState:lse_pso];
            [enc setBuffer:xb offset:x_off atIndex:0];
            [enc setBuffer:yb offset:y_off atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:4];
            [enc setBuffer:ab offset:a_off atIndex:5];
            [enc setBuffer:fb offset:f_off atIndex:6];
            [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:7];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:8];
            [enc setBytes:&fp length:sizeof fp atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ntg_lse_n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(lse_tg, 1, 1)];
        }
        // Prep f_vec -> update g
        {
            uint32_t info[4] = {n, check_conv, 0u, 0u};
            [enc setComputePipelineState:c->prep_colvec];
            [enc setBuffer:fb offset:f_off atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:2];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:3];
            [enc setBytes:info length:sizeof info atIndex:4];
            [enc setBytes:&inv_eps_l2 length:sizeof inv_eps_l2 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) >> 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            gpu_ot_flash_p fp = {.r_start = 0u,
                                 .r_count = m,
                                 .c_count = n,
                                 .d = d,
                                 .metric = (uint32_t)cfg->metric,
                                 .compute_err = 0u,
                                 .check_conv = check_conv,
                                 .iter_idx = it + 1u,
                                 .inv_eps_l2 = inv_eps_l2,
                                 .scale_out = scale_out,
                                 .eps = eps_t,
                                 .rho = cfg->rho};
            [enc setComputePipelineState:lse_pso];
            [enc setBuffer:yb offset:y_off atIndex:0];
            [enc setBuffer:xb offset:x_off atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:4];
            [enc setBuffer:bb offset:b_off atIndex:5];
            [enc setBuffer:gb offset:g_off atIndex:6];
            [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:7];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:8];
            [enc setBytes:&fp length:sizeof fp atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ntg_lse_m, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(lse_tg, 1, 1)];
        }
        if (do_chk != 0u) {
            uint32_t info[4] = {ntg_lse_n, it + 1u, 0u, 0u};
            float tol_f = (float)cfg->tol;
            [enc setComputePipelineState:c->sk_err_reduce];
            [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:0];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:1];
            [enc setBytes:info length:sizeof info atIndex:2];
            [enc setBytes:&tol_f length:sizeof tol_f atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    if (need_sum != 0u) {
        const float inv_eps_l2 = (float)(OT_LOG2E / (double)cfg->eps);
        gpu_ot_flash_p fp = {.r_start = 0u,
                             .r_count = n,
                             .c_count = m,
                             .d = d,
                             .metric = (uint32_t)cfg->metric,
                             .compute_err = 0u,
                             .check_conv = 0u,
                             .iter_idx = cfg->max_iters,
                             .inv_eps_l2 = inv_eps_l2,
                             .scale_out = 0.0f,
                             .eps = cfg->eps,
                             .rho = cfg->rho};
        [enc setComputePipelineState:c->flash_cost];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:yb offset:y_off atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:5];
        [enc setBuffer:ab offset:a_off atIndex:6];
        [enc setBuffer:fb offset:f_off atIndex:7];
        [enc setBuffer:gb offset:g_off atIndex:8];
        [enc setBuffer:sc->_priv[OSC_PRIV_6] offset:0 atIndex:9];
        [enc setBytes:&fp length:sizeof fp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(ntg_n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t fin_info[4] = {ntg_n, n, m, (sum_b != nil) ? 1u : 0u};
        float fin_fp[4] = {cfg->eps, cfg->rho, (float)cfg->max_iters, 0.0f};
        [enc setComputePipelineState:c->sk_finalize];
        [enc setBuffer:sc->_priv[OSC_PRIV_6] offset:0 atIndex:0];
        [enc setBuffer:ab offset:a_off atIndex:1];
        [enc setBuffer:bb offset:b_off atIndex:2];
        [enc setBuffer:fb offset:f_off atIndex:3];
        [enc setBuffer:gb offset:g_off atIndex:4];
        [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:5];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[OSC_PRIV_11])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:6];
        [enc setBytes:fin_info length:sizeof fin_info atIndex:7];
        [enc setBytes:fin_fp length:sizeof fin_fp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static uint32_t choose_dense_col_chunks(uint32_t n, uint32_t c_count)
{
    if (n <= 256u) return 1u;
    uint32_t tg_x = (c_count + 127u) >> 7;
    uint32_t want = (tg_x < 160u) ? ((160u + tg_x - 1u) / tg_x) : 1u;
    uint32_t max_by_n = n / 128u;
    if (max_by_n < 1u) max_by_n = 1u;
    if (want > max_by_n) want = max_by_n;
    if (want > 32u) want = 32u;
    if (want < 1u) want = 1u;
    return want;
}

// Encodes iterations [it_begin, it_end) of dense Sinkhorn into one command
// buffer, plus the state init when do_init is set and the plan/summary when
// do_finish is set, so a caller can spread one solve over several buffers.
static bm_status encode_dense_sinkhorn_range(
    bm_gpu_ot *ctx, id<MTLCommandBuffer> cb, BmOtScratch *sc, uint32_t n,
    uint32_t m, id<MTLBuffer> cb_mat, size_t c_off, id<MTLBuffer> ab,
    size_t a_off, id<MTLBuffer> bb, size_t b_off, id<MTLBuffer> fb,
    size_t f_off, id<MTLBuffer> gb, size_t g_off, id<MTLBuffer> pb,
    size_t p_off, id<MTLBuffer> sum_b, size_t sum_off, int compute_summary,
    uint32_t it_begin, uint32_t it_end, int do_init, int do_finish,
    const ot_gpu_sk_cfg *cfg)
{
    ot_gpu_cache *c = ctx->cache;
    if (!pso_supports_tg(c->sk_init, 256u) ||
        !pso_supports_tg(c->prep_colvec, 256u) ||
        !pso_supports_tg(c->dense_lse_row, 128u) ||
        !pso_supports_tg(c->dense_lse_col_chunk, 128u) ||
        !pso_supports_tg(c->dense_lse_col_merge, 256u) ||
        !pso_supports_tg(c->dense_plan_cost, 128u) ||
        !pso_supports_tg(c->sk_err_reduce, 256u) ||
        !pso_supports_tg(c->sk_finalize, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t max_nm = n > m ? n : m;
    const uint32_t ntg_row = (n + 3u) >> 2;
    const uint32_t n_chunks = choose_dense_col_chunks(n, m);
    const uint32_t need_plan = (pb != nil || sum_b != nil || compute_summary)
                                   ? 1u
                                   : 0u;
    size_t chunk_bytes = (size_t)n_chunks * (size_t)m * 8u;

    if (!ensure_ot_priv(sc, ctx->dev, OSC_PRIV_2, (size_t)n * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_3, (size_t)m * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_4, (size_t)max_nm * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_5, (size_t)ntg_row * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_6, (size_t)ntg_row * 24u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_7, chunk_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_11, 64u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_12, 64u) ||
        !ensure_ot_sh(sc, ctx->dev, OSC_SH_STATE, sizeof(gpu_ot_sk_state))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (do_init != 0) {
        uint32_t info[4] = {n, m, 1u, (cfg->rho == 0.0f) ? 1u : 0u};
        [enc setComputePipelineState:c->sk_init];
        [enc setBuffer:ab offset:a_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:3];
        [enc setBuffer:fb offset:f_off atIndex:4];
        [enc setBuffer:gb offset:g_off atIndex:5];
        [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:6];
        [enc setBytes:info length:sizeof info atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    const int fixed = (cfg->flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;
    for (uint32_t it = it_begin; it < it_end; it++) {
        const float eps_t = gpu_eps_at_iter(cfg, it);
        const float tau_t = gpu_tau_for_eps(cfg->rho, eps_t);
        const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps_t);
        const float scale_out = (float)(-(double)tau_t * (double)eps_t * OT_LN2);
        const uint32_t check_conv = (!fixed && it > 0u) ? 1u : 0u;
        const uint32_t do_chk =
            (!fixed && eps_t <= cfg->eps * 1.0001f &&
             (((it + 1u) % cfg->check_every) == 0u ||
              (it + 1u) == cfg->max_iters))
                ? 1u
                : 0u;

        // f-update
        {
            uint32_t info[4] = {m, check_conv, 0u, 0u};
            [enc setComputePipelineState:c->prep_colvec];
            [enc setBuffer:gb offset:g_off atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:2];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:3];
            [enc setBytes:info length:sizeof info atIndex:4];
            [enc setBytes:&inv_eps_l2 length:sizeof inv_eps_l2 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((m + 255u) >> 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            gpu_ot_dense_p dp = {.r_start = 0u,
                                 .r_count = n,
                                 .n = n,
                                 .m = m,
                                 .c_start = 0u,
                                 .c_count = m,
                                 .n_chunks = n_chunks,
                                 .compute_err = do_chk,
                                 .check_conv = check_conv,
                                 .write_p = 0u,
                                 .inv_eps_l2 = inv_eps_l2,
                                 .scale_out = scale_out,
                                 .eps = eps_t,
                                 .rho = cfg->rho,
                                 .pad0 = 0u,
                                 .pad1 = 0u};
            [enc setComputePipelineState:c->dense_lse_row];
            [enc setBuffer:cb_mat offset:c_off atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:1];
            [enc setBuffer:ab offset:a_off atIndex:2];
            [enc setBuffer:fb offset:f_off atIndex:3];
            [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:4];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof dp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ntg_row, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        // g-update
        {
            uint32_t info[4] = {n, check_conv, 0u, 0u};
            [enc setComputePipelineState:c->prep_colvec];
            [enc setBuffer:fb offset:f_off atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:2];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:3];
            [enc setBytes:info length:sizeof info atIndex:4];
            [enc setBytes:&inv_eps_l2 length:sizeof inv_eps_l2 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255u) >> 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            gpu_ot_dense_p dp = {.r_start = 0u,
                                 .r_count = n,
                                 .n = n,
                                 .m = m,
                                 .c_start = 0u,
                                 .c_count = m,
                                 .n_chunks = n_chunks,
                                 .compute_err = 0u,
                                 .check_conv = check_conv,
                                 .write_p = 0u,
                                 .inv_eps_l2 = inv_eps_l2,
                                 .scale_out = scale_out,
                                 .eps = eps_t,
                                 .rho = cfg->rho,
                                 .pad0 = 0u,
                                 .pad1 = 0u};
            [enc setComputePipelineState:c->dense_lse_col_chunk];
            [enc setBuffer:cb_mat offset:c_off atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:1];
            [enc setBuffer:gb offset:g_off atIndex:2];
            [enc setBuffer:sc->_priv[OSC_PRIV_7] offset:0 atIndex:3];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof dp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((m + 127u) >> 7, n_chunks, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (n_chunks > 1u) {
                [enc setComputePipelineState:c->dense_lse_col_merge];
                [enc setBuffer:sc->_priv[OSC_PRIV_7] offset:0 atIndex:0];
                [enc setBuffer:gb offset:g_off atIndex:1];
                [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:2];
                [enc setBytes:&dp length:sizeof dp atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m + 255u) >> 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        if (do_chk != 0u) {
            uint32_t info[4] = {ntg_row, it + 1u, 0u, 0u};
            float tol_f = (float)cfg->tol;
            [enc setComputePipelineState:c->sk_err_reduce];
            [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:0];
            [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:1];
            [enc setBytes:info length:sizeof info atIndex:2];
            [enc setBytes:&tol_f length:sizeof tol_f atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    if (do_finish != 0 && need_plan != 0u) {
        const float inv_eps_l2 = (float)(OT_LOG2E / (double)cfg->eps);
        gpu_ot_dense_p dp = {.r_start = 0u,
                             .r_count = n,
                             .n = n,
                             .m = m,
                             .c_start = 0u,
                             .c_count = m,
                             .n_chunks = 1u,
                             .compute_err = 0u,
                             .check_conv = 0u,
                             .write_p = (pb != nil) ? 1u : 0u,
                             .inv_eps_l2 = inv_eps_l2,
                             .scale_out = 0.0f,
                             .eps = cfg->eps,
                             .rho = cfg->rho,
                             .pad0 = 0u,
                             .pad1 = 0u};
        [enc setComputePipelineState:c->dense_plan_cost];
        [enc setBuffer:cb_mat offset:c_off atIndex:0];
        [enc setBuffer:ab offset:a_off atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:3];
        [enc setBuffer:fb offset:f_off atIndex:4];
        [enc setBuffer:gb offset:g_off atIndex:5];
        [enc setBuffer:(pb != nil ? pb : sc->_priv[OSC_PRIV_12])
                offset:(pb != nil ? p_off : 0u)
               atIndex:6];
        [enc setBuffer:sc->_priv[OSC_PRIV_6] offset:0 atIndex:7];
        [enc setBytes:&dp length:sizeof dp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ntg_row, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t fin_info[4] = {ntg_row, n, m, (sum_b != nil) ? 1u : 0u};
        float fin_fp[4] = {cfg->eps, cfg->rho, (float)cfg->max_iters, 0.0f};
        [enc setComputePipelineState:c->sk_finalize];
        [enc setBuffer:sc->_priv[OSC_PRIV_6] offset:0 atIndex:0];
        [enc setBuffer:ab offset:a_off atIndex:1];
        [enc setBuffer:bb offset:b_off atIndex:2];
        [enc setBuffer:fb offset:f_off atIndex:3];
        [enc setBuffer:gb offset:g_off atIndex:4];
        [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:5];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[OSC_PRIV_11])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:6];
        [enc setBytes:fin_info length:sizeof fin_info atIndex:7];
        [enc setBytes:fin_fp length:sizeof fin_fp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_dense_sinkhorn_core(
    bm_gpu_ot *ctx, id<MTLCommandBuffer> cb, BmOtScratch *sc, uint32_t n,
    uint32_t m, id<MTLBuffer> cb_mat, size_t c_off, id<MTLBuffer> ab,
    size_t a_off, id<MTLBuffer> bb, size_t b_off, id<MTLBuffer> fb,
    size_t f_off, id<MTLBuffer> gb, size_t g_off, id<MTLBuffer> pb,
    size_t p_off, id<MTLBuffer> sum_b, size_t sum_off, int compute_summary,
    const ot_gpu_sk_cfg *cfg)
{
    return encode_dense_sinkhorn_range(
        ctx, cb, sc, n, m, cb_mat, c_off, ab, a_off, bb, b_off, fb, f_off, gb,
        g_off, pb, p_off, sum_b, sum_off, compute_summary, 0u, cfg->max_iters,
        1, 1, cfg);
}

static bm_status encode_barycentric_core(
    bm_gpu_ot *ctx, id<MTLCommandBuffer> cb, BmOtScratch *sc, uint32_t r_start,
    uint32_t r_count, uint32_t n_total, uint32_t m, uint32_t d, uint32_t k,
    id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> yb, size_t y_off,
    id<MTLBuffer> ab, size_t a_off, id<MTLBuffer> bb, size_t b_off,
    id<MTLBuffer> fb, size_t f_off, id<MTLBuffer> gb, size_t g_off,
    id<MTLBuffer> vb, size_t v_off, id<MTLBuffer> tb, size_t t_off,
    bm_ot_metric metric, float eps)
{
    ot_gpu_cache *c = ctx->cache;
    id<MTLComputePipelineState> bary_pso = c->bary_flash;
    uint32_t bary_tg = 128u;
    uint32_t bary_bk = 64u;
    if (d <= 64u && k <= 64u) {
        bary_pso = c->bary_flash_d64;
        bary_tg = 128u;
        bary_bk = 64u;
    } else if (k > 64u) {
        bary_pso = c->bary_flash_32x128;
        bary_tg = 256u;
        bary_bk = 128u;
    }
    if (!pso_supports_tg(c->norm, 128u) || !pso_supports_tg(c->sk_init, 256u) ||
        !pso_supports_tg(c->prep_colvec, 256u) ||
        !pso_supports_tg(bary_pso, bary_tg)) {
        return BM_ERR_UNSUPPORTED;
    }

    if (!ensure_ot_priv(sc, ctx->dev, OSC_PRIV_0, (size_t)n_total * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_1, (size_t)m * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_2, (size_t)n_total * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_3, (size_t)m * 4u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_4, (size_t)m * 4u) ||
        !ensure_ot_sh(sc, ctx->dev, OSC_SH_STATE, sizeof(gpu_ot_sk_state))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    {
        uint32_t info[4] = {r_start, r_count, d, (uint32_t)metric};
        [enc setComputePipelineState:c->norm];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:1];
        [enc setBytes:info length:sizeof info atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((r_count + 3u) >> 2, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    {
        uint32_t info[4] = {0u, m, d, (uint32_t)metric};
        [enc setComputePipelineState:c->norm];
        [enc setBuffer:yb offset:y_off atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:1];
        [enc setBytes:info length:sizeof info atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((m + 3u) >> 2, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    {
        uint32_t info[4] = {n_total, m, 0u, 0u};
        [enc setComputePipelineState:c->sk_init];
        [enc setBuffer:ab offset:a_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:3];
        [enc setBuffer:fb offset:f_off atIndex:4];
        [enc setBuffer:gb offset:g_off atIndex:5];
        [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:6];
        [enc setBytes:info length:sizeof info atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps);
    {
        uint32_t info[4] = {m, 0u, 0u, 0u};
        [enc setComputePipelineState:c->prep_colvec];
        [enc setBuffer:gb offset:g_off atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:2];
        [enc setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:3];
        [enc setBytes:info length:sizeof info atIndex:4];
        [enc setBytes:&inv_eps_l2 length:sizeof inv_eps_l2 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((m + 255u) >> 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    {
        gpu_ot_bary_p bp = {.r_start = r_start,
                            .r_count = r_count,
                            .m = m,
                            .d = d,
                            .k = k,
                            .metric = (uint32_t)metric,
                            .inv_eps_l2 = inv_eps_l2,
                            .pad0 = 0u};
        [enc setComputePipelineState:bary_pso];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:yb offset:y_off atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:4];
        [enc setBuffer:vb offset:v_off atIndex:5];
        [enc setBuffer:tb offset:t_off atIndex:6];
        [enc setBytes:&bp length:sizeof bp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((r_count + 31u) >> 5,
                                              (k + bary_bk - 1u) / bary_bk, 1)
            threadsPerThreadgroup:MTLSizeMake(bary_tg, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static void encode_sw_sort_2d_array(
    ot_gpu_cache *c, id<MTLComputeCommandEncoder> enc, BmOtScratch *sc,
    id<MTLBuffer> buf_k, id<MTLBuffer> wt_src, size_t wt_off,
    id<MTLBuffer> wt_dst, uint32_t len, uint32_t l_chunk, uint32_t is_kv)
{
    if (len <= 1024u) {
        gpu_ot_sw_p sp = {.n = len,
                          .l_count = l_chunk,
                          .is_kv = is_kv};
        [enc setComputePipelineState:c->sw_radix_single];
        [enc setBuffer:buf_k offset:0 atIndex:0];
        [enc setBuffer:(is_kv ? wt_src : sc->_priv[OSC_PRIV_12])
                offset:(is_kv ? wt_off : 0u)
               atIndex:1];
        [enc setBuffer:buf_k offset:0 atIndex:2];
        [enc setBuffer:(is_kv ? wt_dst : sc->_priv[OSC_PRIV_12])
                offset:0
               atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(l_chunk, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    const uint32_t tile_sz = (len <= 32768u) ? 2048u : 4096u;
    const uint32_t num_tiles = (len + tile_sz - 1u) / tile_sz;
    id<MTLBuffer> ping_k = sc->_priv[OSC_PRIV_2];
    id<MTLBuffer> th = sc->_priv[OSC_PRIV_3];
    id<MTLBuffer> ping_v = sc->_priv[OSC_PRIV_6];

    for (uint32_t pass = 0u; pass < 4u; pass++) {
        id<MTLBuffer> sk = (pass & 1u) ? ping_k : buf_k;
        id<MTLBuffer> dk = (pass & 1u) ? buf_k : ping_k;
        id<MTLBuffer> sv =
            is_kv ? ((pass == 0u) ? wt_src : ((pass & 1u) ? ping_v : wt_dst))
                  : sc->_priv[OSC_PRIV_12];
        size_t sv_off = (is_kv && pass == 0u) ? wt_off : 0u;
        id<MTLBuffer> dv =
            is_kv ? ((pass & 1u) ? wt_dst : ping_v) : sc->_priv[OSC_PRIV_12];

        gpu_ot_sw_p sp = {.n = len,
                          .l_count = l_chunk,
                          .num_tiles = num_tiles,
                          .tile_sz = tile_sz,
                          .shift = pass * 8u,
                          .is_kv = is_kv,
                          .first_pass = (pass == 0u) ? 1u : 0u,
                          .last_pass = (pass == 3u) ? 1u : 0u};
        [enc setComputePipelineState:c->sw_radix_hist];
        [enc setBuffer:sk offset:0 atIndex:0];
        [enc setBuffer:th offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof sp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, l_chunk, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:c->sw_radix_scan];
        [enc setBuffer:th offset:0 atIndex:0];
        [enc setBytes:&sp length:sizeof sp atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(l_chunk, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:c->sw_radix_scatter];
        [enc setBuffer:sk offset:0 atIndex:0];
        [enc setBuffer:sv offset:sv_off atIndex:1];
        [enc setBuffer:th offset:0 atIndex:2];
        [enc setBuffer:dk offset:0 atIndex:3];
        [enc setBuffer:dv offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof sp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, l_chunk, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static bm_status encode_sw_core(
    bm_gpu_ot *ctx, id<MTLCommandBuffer> cb, BmOtScratch *sc, uint32_t n,
    uint32_t m, uint32_t d, uint32_t l_start, uint32_t l_count,
    uint32_t l_total, id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> yb,
    size_t y_off, id<MTLBuffer> ab, size_t a_off, id<MTLBuffer> bb,
    size_t b_off, id<MTLBuffer> th_b, size_t th_off, id<MTLBuffer> proj_b,
    size_t proj_off, id<MTLBuffer> dist_b, size_t dist_off, int finalize_dist,
    uint32_t p_exp, uint64_t seed, uint32_t flags)
{
    ot_gpu_cache *c = ctx->cache;
    if (!pso_supports_tg(c->sw_gen_theta, 32u) ||
        !pso_supports_tg(c->sw_ortho_theta, 256u) ||
        !pso_supports_tg(c->sw_proj, 256u) ||
        !pso_supports_tg(c->sw_radix_single, 256u) ||
        !pso_supports_tg(c->sw_radix_hist, 256u) ||
        !pso_supports_tg(c->sw_radix_scan, 256u) ||
        !pso_supports_tg(c->sw_radix_scatter, 256u) ||
        !pso_supports_tg(c->sw_wp_eq, 256u) ||
        !pso_supports_tg(c->sw_prefix_cdf, 256u) ||
        !pso_supports_tg(c->sw_wp_mp, 256u) ||
        !pso_supports_tg(c->sw_reduce_final, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t max_nm = n > m ? n : m;
    const uint32_t is_kv = (ab != nil && bb != nil) ? 1u : 0u;
    const int use_eq_fast = (!is_kv && n == m);

    // Projection chunking keeps scratch SLC-warm (<= 16 MiB per array) while
    // keeping >= 512 TGs active across all 20 GPU cores!
    uint32_t l_chunk = (uint32_t)(((size_t)16u << 20) / ((size_t)max_nm * 4u));
    if (l_chunk < 1u) l_chunk = 1u;
    if (l_chunk > l_count) l_chunk = l_count;
    if (l_chunk > 128u) l_chunk = 128u;

    const uint32_t tile_n = (n <= 32768u) ? 2048u : 4096u;
    const uint32_t tile_m = (m <= 32768u) ? 2048u : 4096u;
    const uint32_t nt_n = (n + tile_n - 1u) / tile_n;
    const uint32_t nt_m = (m + tile_m - 1u) / tile_m;
    const uint32_t max_nt = nt_n > nt_m ? nt_n : nt_m;

    size_t u_bytes = (size_t)l_chunk * (size_t)n * 4u;
    size_t v_bytes = (size_t)l_chunk * (size_t)m * 4u;
    size_t ping_bytes = (size_t)l_chunk * (size_t)max_nm * 4u;
    size_t hist_bytes = (size_t)l_chunk * (size_t)max_nt * 256u * 4u;
    size_t th_gen_bytes = (th_b == nil) ? ((size_t)l_total * (size_t)d * 4u) : 64u;
    size_t proj_part_bytes = (size_t)l_total * 4u;

    // Pre-allocate ALL scratch BEFORE opening encoder!
    if (!ensure_ot_priv(sc, ctx->dev, OSC_PRIV_0, u_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_1, v_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_2, ping_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_3, hist_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_4, is_kv ? u_bytes : 64u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_5, is_kv ? v_bytes : 64u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_6, is_kv ? ping_bytes : 64u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_7, use_eq_fast ? 64u : u_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_8, use_eq_fast ? 64u : v_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_9, th_gen_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_10, proj_part_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_11, 64u) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_12, 64u) ||
        !ensure_ot_sh(sc, ctx->dev, OSC_SH_STATE, proj_part_bytes)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    id<MTLBuffer> th_use = th_b;
    size_t th_use_off = th_off;
    if (th_use == nil) {
        th_use = sc->_priv[OSC_PRIV_9];
        th_use_off = 0u;
        gpu_ot_sw_p sp = {.d = d,
                          .l_total = l_total,
                          .ortho = (flags & BM_OT_SW_ORTHOGONAL) ? 1u : 0u,
                          .seed = seed};
        [enc setComputePipelineState:c->sw_gen_theta];
        [enc setBuffer:th_use offset:0 atIndex:0];
        [enc setBytes:&sp length:sizeof sp atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(l_total, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if ((flags & BM_OT_SW_ORTHOGONAL) != 0u && d > 1u) {
            uint32_t nblk = (l_total + d - 1u) / d;
            [enc setComputePipelineState:c->sw_ortho_theta];
            [enc setBuffer:th_use offset:0 atIndex:0];
            [enc setBytes:&sp length:sizeof sp atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(nblk, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    id<MTLBuffer> proj_part =
        finalize_dist ? sc->_priv[OSC_PRIV_10] : sc->_sh[OSC_SH_STATE];

    for (uint32_t lo = 0u; lo < l_count; lo += l_chunk) {
        const uint32_t lc = l_count - lo < l_chunk ? (l_count - lo) : l_chunk;
        // Project X -> U[lc, n] and Y -> V[lc, m]
        {
            gpu_ot_sw_p sp = {.n = n,
                              .d = d,
                              .l_start = l_start + lo,
                              .l_count = lc};
            [enc setComputePipelineState:c->sw_proj];
            [enc setBuffer:th_use offset:th_use_off atIndex:0];
            [enc setBuffer:xb offset:x_off atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof sp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n + 63u) >> 6,
                                                  (lc + 63u) >> 6, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            gpu_ot_sw_p sp = {.n = m,
                              .d = d,
                              .l_start = l_start + lo,
                              .l_count = lc};
            [enc setComputePipelineState:c->sw_proj];
            [enc setBuffer:th_use offset:th_use_off atIndex:0];
            [enc setBuffer:yb offset:y_off atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof sp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((m + 63u) >> 6,
                                                  (lc + 63u) >> 6, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2D batched radix sort U and V
        encode_sw_sort_2d_array(c, enc, sc, sc->_priv[OSC_PRIV_0], ab, a_off,
                                sc->_priv[OSC_PRIV_4], n, lc, is_kv);
        encode_sw_sort_2d_array(c, enc, sc, sc->_priv[OSC_PRIV_1], bb, b_off,
                                sc->_priv[OSC_PRIV_5], m, lc, is_kv);

        // Compute per-projection W_p^p into proj_part[l_start + lo .. + lc)
        if (use_eq_fast) {
            gpu_ot_sw_p sp = {.n = n,
                              .l_start = l_start + lo,
                              .l_count = lc,
                              .p_exp = p_exp};
            [enc setComputePipelineState:c->sw_wp_eq];
            [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:1];
            [enc setBuffer:proj_part offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof sp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(lc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            uint32_t ia[4] = {n, lc, is_kv, 0u};
            [enc setComputePipelineState:c->sw_prefix_cdf];
            [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_7] offset:0 atIndex:1];
            [enc setBytes:ia length:sizeof ia atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(lc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t ib[4] = {m, lc, is_kv, 0u};
            [enc setComputePipelineState:c->sw_prefix_cdf];
            [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_8] offset:0 atIndex:1];
            [enc setBytes:ib length:sizeof ib atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(lc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            gpu_ot_sw_p sp = {.n = n,
                              .m = m,
                              .l_start = l_start + lo,
                              .l_count = lc,
                              .p_exp = p_exp};
            [enc setComputePipelineState:c->sw_wp_mp];
            [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[OSC_PRIV_7] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[OSC_PRIV_8] offset:0 atIndex:3];
            [enc setBuffer:proj_part offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof sp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(lc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    if (finalize_dist) {
        gpu_ot_sw_p sp = {.l_total = l_total,
                          .p_exp = p_exp,
                          .write_proj = (proj_b != nil) ? 1u : 0u};
        [enc setComputePipelineState:c->sw_reduce_final];
        [enc setBuffer:proj_part offset:0 atIndex:0];
        [enc setBuffer:(proj_b != nil ? proj_b : sc->_priv[OSC_PRIV_11])
                offset:(proj_b != nil ? proj_off : 0u)
               atIndex:1];
        [enc setBuffer:(dist_b != nil ? dist_b : sc->_sh[OSC_SH_STATE])
                offset:(dist_b != nil ? dist_off : 0u)
               atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_auction_prep_and_sweeps(
    bm_gpu_ot *ctx, id<MTLCommandBuffer> cb, BmOtScratch *sc, uint32_t n,
    id<MTLBuffer> cb_mat, size_t c_off, id<MTLBuffer> assign_b,
    size_t assign_off, id<MTLBuffer> sum_b, size_t sum_off, int do_prep,
    uint32_t sweeps, int do_finalize, const bm_ot_auction_params *params)
{
    ot_gpu_cache *c = ctx->cache;
    if (!pso_supports_tg(c->auc_row_min, 256u) ||
        !pso_supports_tg(c->auc_col_min, 256u) ||
        !pso_supports_tg(c->auc_col_sub, 256u) ||
        !pso_supports_tg(c->auc_init_state, 256u) ||
        !pso_supports_tg(c->auc_bid, 256u) ||
        !pso_supports_tg(c->auc_resolve_tail, 256u) ||
        !pso_supports_tg(c->auc_finalize, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    size_t nn = 0u, c_bytes = 0u;
    if (mul_sz_ovf(n, n, &nn) || mul_sz_ovf(nn, 4u, &c_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;

    if (!ensure_ot_priv(sc, ctx->dev, OSC_PRIV_0, c_bytes) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_1, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_2, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_3, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_4, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_5, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_6, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_7, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_8, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_9, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_10, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_11, n4) ||
        !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_12, 64u) ||
        !ensure_ot_sh(sc, ctx->dev, OSC_SH_STATE, sizeof(gpu_ot_auc_state))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 20000u;
    const float eps_factor =
        (params != NULL && params->eps_factor > 1.0f) ? params->eps_factor
                                                      : 7.0f;
    gpu_ot_auc_p ap = {
        .n = n,
        .max_iters = max_iters,
        .summary_mode = (sum_b != nil) ? 1u : 0u,
        .pad0 = 0u,
        .eps_init_req = (params != NULL) ? params->eps_init : 0.0f,
        .eps_final_req = (params != NULL) ? params->eps_final : 0.0f,
        .eps_factor = eps_factor,
        .pad1 = 0.0f};

    id<MTLBuffer> st_buf = sc->_sh[OSC_SH_STATE];

    if (do_prep) {
        [enc setComputePipelineState:c->auc_row_min];
        [enc setBuffer:cb_mat offset:c_off atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof ap atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:c->auc_col_min];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:1];
        [enc setBytes:&ap length:sizeof ap atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) >> 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:c->auc_col_sub];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof ap atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:c->auc_init_state];
        [enc setBuffer:sc->_priv[OSC_PRIV_2] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_3] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:2];
        [enc setBuffer:assign_b offset:assign_off atIndex:3];
        [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[OSC_PRIV_6] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[OSC_PRIV_7] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[OSC_PRIV_8] offset:0 atIndex:7];
        [enc setBuffer:st_buf offset:0 atIndex:8];
        [enc setBytes:&ap length:sizeof ap atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    for (uint32_t sw = 0u; sw < sweeps; sw++) {
        // Bid (indirect: off 0 = ind_bid)
        [enc setComputePipelineState:c->auc_bid];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_8] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_9] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[OSC_PRIV_10] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[OSC_PRIV_11] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[OSC_PRIV_6] offset:0 atIndex:6];
        [enc setBuffer:st_buf offset:0 atIndex:7];
        [enc setBytes:&ap length:sizeof ap atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_buf
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Fused claim + commit + step_ctrl + stage_reset + in-SRAM GS tail (off 16)
        [enc setComputePipelineState:c->auc_resolve_tail];
        [enc setBuffer:sc->_priv[OSC_PRIV_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[OSC_PRIV_4] offset:0 atIndex:1];
        [enc setBuffer:assign_b offset:assign_off atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[OSC_PRIV_6] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[OSC_PRIV_7] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[OSC_PRIV_8] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[OSC_PRIV_9] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[OSC_PRIV_10] offset:0 atIndex:8];
        [enc setBuffer:sc->_priv[OSC_PRIV_11] offset:0 atIndex:9];
        [enc setBuffer:st_buf offset:0 atIndex:10];
        [enc setBytes:&ap length:sizeof ap atIndex:11];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_buf
                               indirectBufferOffset:16
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (do_finalize) {
        [enc setComputePipelineState:c->auc_finalize];
        [enc setBuffer:cb_mat offset:c_off atIndex:0];
        [enc setBuffer:assign_b offset:assign_off atIndex:1];
        [enc setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[OSC_PRIV_8] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[OSC_PRIV_9] offset:0 atIndex:4];
        [enc setBuffer:st_buf offset:0 atIndex:5];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[OSC_PRIV_12])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:6];
        [enc setBytes:&ap length:sizeof ap atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool!)
// ---------------------------------------------------------------------------

bm_status bm_gpu_ot_sinkhorn_encode(
    bm_gpu_ot *ctx, void *cb_ptr, uint32_t n, uint32_t m, uint32_t d,
    void *x_buf, size_t x_off, void *y_buf, size_t y_off, void *a_buf,
    size_t a_off, void *b_buf, size_t b_off, void *f_buf, size_t f_off,
    void *g_buf, size_t g_off, void *summary_buf, size_t summary_off,
    const bm_ot_sinkhorn_params *params)
{
    bm_status st = bm_ot_sinkhorn_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || n == 0u || m == 0u || d == 0u) {
        return BM_ERR_ARG;
    }
    const ot_gpu_sk_cfg cfg = gpu_resolve_sk_cfg(params);
    if ((cfg.flags & BM_OT_SINKHORN_COMPUTE_DIVERGENCE) != 0u) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_buf;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_buf;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

    size_t x_bytes = 0u, y_bytes = 0u;
    if (mul_sz_ovf(n, d, &x_bytes) || mul_sz_ovf(x_bytes, 4u, &x_bytes) ||
        mul_sz_ovf(m, d, &y_bytes) || mul_sz_ovf(y_bytes, 4u, &y_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t m4 = (size_t)m * 4u;
    const size_t s4 = (size_t)BM_OT_SINKHORN_SUMMARY_FLOATS * 4u;

    if (!check_buf_range(xb, ctx->dev, x_off, x_bytes, 4u) ||
        !check_buf_range(yb, ctx->dev, y_off, y_bytes, 4u) ||
        !check_buf_range(ab, ctx->dev, a_off, n4, 4u) ||
        !check_buf_range(bb, ctx->dev, b_off, m4, 4u) ||
        !check_buf_range(fb, ctx->dev, f_off, n4, 4u) ||
        !check_buf_range(gb, ctx->dev, g_off, m4, 4u)) {
        return BM_ERR_ARG;
    }
    if (sb != nil && !check_buf_range(sb, ctx->dev, summary_off, s4, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(fb, f_off, n4, gb, g_off, m4) ||
        bufs_overlap(fb, f_off, n4, xb, x_off, x_bytes) ||
        bufs_overlap(fb, f_off, n4, yb, y_off, y_bytes) ||
        bufs_overlap(fb, f_off, n4, ab, a_off, n4) ||
        bufs_overlap(fb, f_off, n4, bb, b_off, m4) ||
        bufs_overlap(gb, g_off, m4, xb, x_off, x_bytes) ||
        bufs_overlap(gb, g_off, m4, yb, y_off, y_bytes) ||
        bufs_overlap(gb, g_off, m4, ab, a_off, n4) ||
        bufs_overlap(gb, g_off, m4, bb, b_off, m4)) {
        return BM_ERR_ARG;
    }
    if (sb != nil && (bufs_overlap(sb, summary_off, s4, fb, f_off, n4) ||
                      bufs_overlap(sb, summary_off, s4, gb, g_off, m4) ||
                      bufs_overlap(sb, summary_off, s4, xb, x_off, x_bytes) ||
                      bufs_overlap(sb, summary_off, s4, yb, y_off, y_bytes) ||
                      bufs_overlap(sb, summary_off, s4, ab, a_off, n4) ||
                      bufs_overlap(sb, summary_off, s4, bb, b_off, m4))) {
        return BM_ERR_ARG;
    }

    BmOtScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_flash_sinkhorn_core(ctx, cb, sc, n, m, d, xb, x_off, yb, y_off,
                                    ab, a_off, bb, b_off, fb, f_off, gb, g_off,
                                    sb, summary_off, sb != nil, &cfg);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_ot_sinkhorn_dense_encode(
    bm_gpu_ot *ctx, void *cb_ptr, uint32_t n, uint32_t m, void *c_buf,
    size_t c_off, void *a_buf, size_t a_off, void *b_buf, size_t b_off,
    void *f_buf, size_t f_off, void *g_buf, size_t g_off, void *p_buf,
    size_t p_off, void *summary_buf, size_t summary_off,
    const bm_ot_sinkhorn_params *params)
{
    bm_status st = bm_ot_sinkhorn_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || n == 0u || m == 0u) {
        return BM_ERR_ARG;
    }
    const ot_gpu_sk_cfg cfg = gpu_resolve_sk_cfg(params);
    if ((cfg.flags & BM_OT_SINKHORN_COMPUTE_DIVERGENCE) != 0u) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    id<MTLBuffer> cm = (__bridge id<MTLBuffer>)c_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_buf;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)p_buf;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

    size_t c_bytes = 0u;
    if (mul_sz_ovf(n, m, &c_bytes) || mul_sz_ovf(c_bytes, 4u, &c_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t m4 = (size_t)m * 4u;
    const size_t s4 = (size_t)BM_OT_SINKHORN_SUMMARY_FLOATS * 4u;

    if (!check_buf_range(cm, ctx->dev, c_off, c_bytes, 4u) ||
        !check_buf_range(ab, ctx->dev, a_off, n4, 4u) ||
        !check_buf_range(bb, ctx->dev, b_off, m4, 4u) ||
        !check_buf_range(fb, ctx->dev, f_off, n4, 4u) ||
        !check_buf_range(gb, ctx->dev, g_off, m4, 4u)) {
        return BM_ERR_ARG;
    }
    if (pb != nil && !check_buf_range(pb, ctx->dev, p_off, c_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (sb != nil && !check_buf_range(sb, ctx->dev, summary_off, s4, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(fb, f_off, n4, gb, g_off, m4) ||
        bufs_overlap(fb, f_off, n4, cm, c_off, c_bytes) ||
        bufs_overlap(fb, f_off, n4, ab, a_off, n4) ||
        bufs_overlap(fb, f_off, n4, bb, b_off, m4) ||
        bufs_overlap(gb, g_off, m4, cm, c_off, c_bytes) ||
        bufs_overlap(gb, g_off, m4, ab, a_off, n4) ||
        bufs_overlap(gb, g_off, m4, bb, b_off, m4)) {
        return BM_ERR_ARG;
    }
    if (pb != nil && (bufs_overlap(pb, p_off, c_bytes, cm, c_off, c_bytes) ||
                      bufs_overlap(pb, p_off, c_bytes, ab, a_off, n4) ||
                      bufs_overlap(pb, p_off, c_bytes, bb, b_off, m4) ||
                      bufs_overlap(pb, p_off, c_bytes, fb, f_off, n4) ||
                      bufs_overlap(pb, p_off, c_bytes, gb, g_off, m4))) {
        return BM_ERR_ARG;
    }
    if (sb != nil && (bufs_overlap(sb, summary_off, s4, fb, f_off, n4) ||
                      bufs_overlap(sb, summary_off, s4, gb, g_off, m4) ||
                      bufs_overlap(sb, summary_off, s4, cm, c_off, c_bytes) ||
                      bufs_overlap(sb, summary_off, s4, ab, a_off, n4) ||
                      bufs_overlap(sb, summary_off, s4, bb, b_off, m4) ||
                      (pb != nil &&
                       bufs_overlap(sb, summary_off, s4, pb, p_off, c_bytes)))) {
        return BM_ERR_ARG;
    }

    BmOtScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_dense_sinkhorn_core(ctx, cb, sc, n, m, cm, c_off, ab, a_off, bb,
                                    b_off, fb, f_off, gb, g_off, pb, p_off, sb,
                                    summary_off, sb != nil, &cfg);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_ot_barycentric_map_encode(
    bm_gpu_ot *ctx, void *cb_ptr, uint32_t n, uint32_t m, uint32_t d,
    uint32_t k, void *x_buf, size_t x_off, void *y_buf, size_t y_off,
    void *a_buf, size_t a_off, void *b_buf, size_t b_off, void *f_buf,
    size_t f_off, void *g_buf, size_t g_off, void *v_buf, size_t v_off,
    void *t_buf, size_t t_off, const bm_ot_bary_params *params)
{
    bm_status st = bm_ot_bary_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || n == 0u || m == 0u || d == 0u ||
        k == 0u) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_buf;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
    id<MTLBuffer> tb = (__bridge id<MTLBuffer>)t_buf;

    size_t x_bytes = 0u, y_bytes = 0u, v_bytes = 0u, t_bytes = 0u;
    if (mul_sz_ovf(n, d, &x_bytes) || mul_sz_ovf(x_bytes, 4u, &x_bytes) ||
        mul_sz_ovf(m, d, &y_bytes) || mul_sz_ovf(y_bytes, 4u, &y_bytes) ||
        mul_sz_ovf(m, k, &v_bytes) || mul_sz_ovf(v_bytes, 4u, &v_bytes) ||
        mul_sz_ovf(n, k, &t_bytes) || mul_sz_ovf(t_bytes, 4u, &t_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t m4 = (size_t)m * 4u;

    if (!check_buf_range(xb, ctx->dev, x_off, x_bytes, 4u) ||
        !check_buf_range(yb, ctx->dev, y_off, y_bytes, 4u) ||
        !check_buf_range(ab, ctx->dev, a_off, n4, 4u) ||
        !check_buf_range(bb, ctx->dev, b_off, m4, 4u) ||
        !check_buf_range(fb, ctx->dev, f_off, n4, 4u) ||
        !check_buf_range(gb, ctx->dev, g_off, m4, 4u) ||
        !check_buf_range(vb, ctx->dev, v_off, v_bytes, 4u) ||
        !check_buf_range(tb, ctx->dev, t_off, t_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(tb, t_off, t_bytes, xb, x_off, x_bytes) ||
        bufs_overlap(tb, t_off, t_bytes, yb, y_off, y_bytes) ||
        bufs_overlap(tb, t_off, t_bytes, ab, a_off, n4) ||
        bufs_overlap(tb, t_off, t_bytes, bb, b_off, m4) ||
        bufs_overlap(tb, t_off, t_bytes, fb, f_off, n4) ||
        bufs_overlap(tb, t_off, t_bytes, gb, g_off, m4) ||
        bufs_overlap(tb, t_off, t_bytes, vb, v_off, v_bytes)) {
        return BM_ERR_ARG;
    }

    const bm_ot_metric metric =
        (params != NULL) ? params->metric : BM_OT_METRIC_L2_SQ;
    const float eps =
        (params != NULL && params->eps > 0.0f) ? params->eps : 0.1f;

    BmOtScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_barycentric_core(ctx, cb, sc, 0u, n, n, m, d, k, xb, x_off, yb,
                                 y_off, ab, a_off, bb, b_off, fb, f_off, gb,
                                 g_off, vb, v_off, tb, t_off, metric, eps);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_ot_sliced_wasserstein_encode(
    bm_gpu_ot *ctx, void *cb_ptr, uint32_t n, uint32_t m, uint32_t d,
    uint32_t n_proj, void *x_buf, size_t x_off, void *y_buf, size_t y_off,
    void *a_buf, size_t a_off, void *b_buf, size_t b_off, void *theta_buf,
    size_t theta_off, void *proj_buf, size_t proj_off, void *dist_buf,
    size_t dist_off, const bm_ot_sw_params *params)
{
    bm_status st = bm_ot_sw_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || n == 0u || m == 0u || d == 0u ||
        n_proj == 0u || dist_buf == NULL) {
        return BM_ERR_ARG;
    }
    if ((a_buf == NULL) != (b_buf == NULL)) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> thb = (__bridge id<MTLBuffer>)theta_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)proj_buf;
    id<MTLBuffer> db = (__bridge id<MTLBuffer>)dist_buf;

    size_t x_bytes = 0u, y_bytes = 0u, th_bytes = 0u;
    if (mul_sz_ovf(n, d, &x_bytes) || mul_sz_ovf(x_bytes, 4u, &x_bytes) ||
        mul_sz_ovf(m, d, &y_bytes) || mul_sz_ovf(y_bytes, 4u, &y_bytes) ||
        mul_sz_ovf(n_proj, d, &th_bytes) ||
        mul_sz_ovf(th_bytes, 4u, &th_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t m4 = (size_t)m * 4u;
    const size_t p4 = (size_t)n_proj * 4u;
    const size_t d4 = (size_t)BM_OT_SW_OUT_FLOATS * 4u;

    if (!check_buf_range(xb, ctx->dev, x_off, x_bytes, 4u) ||
        !check_buf_range(yb, ctx->dev, y_off, y_bytes, 4u) ||
        !check_buf_range(db, ctx->dev, dist_off, d4, 4u)) {
        return BM_ERR_ARG;
    }
    if (ab != nil && (!check_buf_range(ab, ctx->dev, a_off, n4, 4u) ||
                      !check_buf_range(bb, ctx->dev, b_off, m4, 4u))) {
        return BM_ERR_ARG;
    }
    if (thb != nil && !check_buf_range(thb, ctx->dev, theta_off, th_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (pb != nil && !check_buf_range(pb, ctx->dev, proj_off, p4, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(db, dist_off, d4, xb, x_off, x_bytes) ||
        bufs_overlap(db, dist_off, d4, yb, y_off, y_bytes) ||
        (ab != nil && bufs_overlap(db, dist_off, d4, ab, a_off, n4)) ||
        (bb != nil && bufs_overlap(db, dist_off, d4, bb, b_off, m4)) ||
        (thb != nil && bufs_overlap(db, dist_off, d4, thb, theta_off, th_bytes)) ||
        (pb != nil && bufs_overlap(db, dist_off, d4, pb, proj_off, p4))) {
        return BM_ERR_ARG;
    }
    if (pb != nil &&
        (bufs_overlap(pb, proj_off, p4, xb, x_off, x_bytes) ||
         bufs_overlap(pb, proj_off, p4, yb, y_off, y_bytes) ||
         (ab != nil && bufs_overlap(pb, proj_off, p4, ab, a_off, n4)) ||
         (bb != nil && bufs_overlap(pb, proj_off, p4, bb, b_off, m4)) ||
         (thb != nil &&
          bufs_overlap(pb, proj_off, p4, thb, theta_off, th_bytes)))) {
        return BM_ERR_ARG;
    }

    const uint32_t p_exp =
        (params != NULL && params->p != 0u) ? params->p : 2u;
    const uint64_t seed =
        (params != NULL && params->seed != 0ull) ? params->seed : 0x57533131ull;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;

    BmOtScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_sw_core(ctx, cb, sc, n, m, d, 0u, n_proj, n_proj, xb, x_off, yb,
                        y_off, ab, a_off, bb, b_off, thb, theta_off, pb,
                        proj_off, db, dist_off, 1, p_exp, seed, flags);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_ot_auction_encode(bm_gpu_ot *ctx, void *cb_ptr, uint32_t n,
                                   void *c_buf, size_t c_off, void *assign_buf,
                                   size_t assign_off, void *summary_buf,
                                   size_t summary_off,
                                   const bm_ot_auction_params *params)
{
    bm_status st = bm_ot_auction_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || n == 0u) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    id<MTLBuffer> cm = (__bridge id<MTLBuffer>)c_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)assign_buf;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

    size_t c_bytes = 0u;
    if (mul_sz_ovf(n, n, &c_bytes) || mul_sz_ovf(c_bytes, 4u, &c_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t s4 = (size_t)BM_OT_AUCTION_SUMMARY_FLOATS * 4u;

    if (!check_buf_range(cm, ctx->dev, c_off, c_bytes, 4u) ||
        !check_buf_range(ab, ctx->dev, assign_off, n4, 4u)) {
        return BM_ERR_ARG;
    }
    if (sb != nil && !check_buf_range(sb, ctx->dev, summary_off, s4, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ab, assign_off, n4, cm, c_off, c_bytes)) {
        return BM_ERR_ARG;
    }
    if (sb != nil && (bufs_overlap(sb, summary_off, s4, cm, c_off, c_bytes) ||
                      bufs_overlap(sb, summary_off, s4, ab, assign_off, n4))) {
        return BM_ERR_ARG;
    }

    uint32_t sweeps = OT_AUC_ENCODE_SWEEPS;
    if (params != NULL && params->max_iters > 0u && params->max_iters < sweeps) {
        sweeps = params->max_iters;
    }

    BmOtScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_auction_prep_and_sweeps(ctx, cb, sc, n, cm, c_off, ab,
                                        assign_off, sb, summary_off, 1, sweeps,
                                        1, params);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Synchronous GPU / CPU / Whole-Machine HETERO / AUTO Public APIs
// ---------------------------------------------------------------------------

static bm_status validate_shared_weights_host(const float *w, uint32_t n,
                                              int simplex, double *sum_out)
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        float v = w[i];
        if (!isfinite(v)) return BM_ERR_NONFINITE;
        if (v <= 0.0f) return BM_ERR_ARG;
        sum += (double)v;
    }
    if (!isfinite(sum) || sum <= 0.0) return BM_ERR_ARG;
    if (simplex && fabs(sum - 1.0) > 1e-2) return BM_ERR_ARG;
    if (sum_out != NULL) *sum_out = sum;
    return BM_OK;
}

static bm_status gpu_self_ot_locked(bm_gpu_ot *ctx, uint32_t n, uint32_t d,
                                    id<MTLBuffer> xb, id<MTLBuffer> ab,
                                    const ot_gpu_sk_cfg *cfg,
                                    double *ot_self_out, double *gpu_ns_io)
{
    const size_t n4 = (size_t)n * 4u;
    id<MTLBuffer> f_tmp =
        [ctx->dev newBufferWithLength:(n4 > 64u ? n4 : 64u)
                              options:MTLResourceStorageModePrivate];
    id<MTLBuffer> g_tmp =
        [ctx->dev newBufferWithLength:(n4 > 64u ? n4 : 64u)
                              options:MTLResourceStorageModePrivate];
    if (f_tmp == nil || g_tmp == nil) return BM_ERR_MEMORY;

    ot_gpu_sk_cfg scfg = *cfg;
    scfg.flags &= ~BM_OT_SINKHORN_COMPUTE_DIVERGENCE;

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    bm_status st = encode_flash_sinkhorn_core(
        ctx, cb, ctx->sync_scratch, n, n, d, xb, 0u, xb, 0u, ab, 0u, ab, 0u,
        f_tmp, 0u, g_tmp, 0u, nil, 0u, 1, &scfg);
    if (st != BM_OK) return st;
    st = commit_and_wait_locked(ctx, cb, 1, gpu_ns_io);
    if (st != BM_OK) return st;
    const gpu_ot_sk_state *hst =
        (const gpu_ot_sk_state *)ctx->sync_scratch->_sh[OSC_SH_STATE].contents;
    *ot_self_out = (double)hst->entropic_cost_hi + (double)hst->entropic_cost_lo;
    return BM_OK;
}

bm_status bm_gpu_ot_sinkhorn_f32(bm_gpu_ot *ctx, uint32_t n, uint32_t m,
                                 uint32_t d, void *x_buf, void *y_buf,
                                 void *a_buf, void *b_buf, void *f_buf,
                                 void *g_buf,
                                 const bm_ot_sinkhorn_params *params,
                                 bm_ot_sinkhorn_info *info)
{
    bm_status st = bm_ot_sinkhorn_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || n == 0u || m == 0u || d == 0u) return BM_ERR_ARG;

    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_buf;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_buf;

    size_t x_bytes = 0u, y_bytes = 0u;
    if (mul_sz_ovf(n, d, &x_bytes) || mul_sz_ovf(x_bytes, 4u, &x_bytes) ||
        mul_sz_ovf(m, d, &y_bytes) || mul_sz_ovf(y_bytes, 4u, &y_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t m4 = (size_t)m * 4u;
    if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, 4u) ||
        !check_buf_range(yb, ctx->dev, 0u, y_bytes, 4u) ||
        !check_buf_range(ab, ctx->dev, 0u, n4, 4u) ||
        !check_buf_range(bb, ctx->dev, 0u, m4, 4u) ||
        !check_buf_range(fb, ctx->dev, 0u, n4, 4u) ||
        !check_buf_range(gb, ctx->dev, 0u, m4, 4u)) {
        return BM_ERR_ARG;
    }
    if (fb == gb || fb == xb || fb == yb || fb == ab || fb == bb || gb == xb ||
        gb == yb || gb == ab || gb == bb) {
        return BM_ERR_ARG;
    }

    const int any_priv = is_private_buf(xb) || is_private_buf(yb) ||
                         is_private_buf(ab) || is_private_buf(bb) ||
                         is_private_buf(fb) || is_private_buf(gb);
    if ((ctx->mode == BM_OT_CPU || ctx->mode == BM_OT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const ot_gpu_sk_cfg cfg = gpu_resolve_sk_cfg(params);
    const uint64_t flops_half = 2ull * (uint64_t)n * (uint64_t)m * (uint64_t)d;
    const bm_ot_mode eff = resolve_mode(ctx->mode, any_priv, flops_half,
                                        16000000ull, 1000000000ull);

    if (eff == BM_OT_CPU) {
        return bm_cpu_ot_sinkhorn_f32(
            n, m, d, (const float *)xb.contents, (const float *)yb.contents,
            (const float *)ab.contents, (const float *)bb.contents,
            (float *)fb.contents, (float *)gb.contents, params, info);
    }

    // Check shared weights on host when shared buffers are accessible.
    double sum_a = 1.0, sum_b = 1.0;
    if (!any_priv) {
        st = validate_shared_weights_host((const float *)ab.contents, n,
                                          cfg.rho == 0.0f, &sum_a);
        if (st == BM_OK) {
            st = validate_shared_weights_host((const float *)bb.contents, m,
                                              cfg.rho == 0.0f, &sum_b);
        }
        if (st != BM_OK) return st;
    }

    // Whole-machine HETERO Flash-Sinkhorn: 128B-disjoint GPU + Dual-SME2 CPU!
    const uint64_t align_f = cacheline_step_u64(4u); // 32 floats = 128 B
    if (eff == BM_OT_HETERO && n >= 2u * align_f && m >= 2u * align_f) {
        pthread_mutex_lock(&ctx->lock);
        const uint64_t key =
            hash_u64(hash_u64(hash_u64(n, m), d),
                     ((uint64_t)cfg.metric << 32) | cfg.max_iters);
        const double frac = hetero_choose_frac(ctx, OT_OP_FLASH_SINKHORN, key,
                                               (double)flops_half, 0.85);
        uint32_t g_n =
            (uint32_t)hetero_aligned_split_u64(n, align_f, frac);
        uint32_t g_m =
            (uint32_t)hetero_aligned_split_u64(m, align_f, frac);
        if (g_n >= align_f && g_n < n && g_m >= align_f && g_m < m) {
            const int cal_wait =
                want_hetero_cal_wait(ctx, OT_OP_FLASH_SINKHORN, key) ||
                (info != NULL);
            const float *xp = (const float *)xb.contents;
            const float *yp = (const float *)yb.contents;
            const float *ap = (const float *)ab.contents;
            const float *bp = (const float *)bb.contents;
            float *fp_h = (float *)fb.contents;
            float *gp_h = (float *)gb.contents;

            ot_gpu_cache *c = ctx->cache;
            id<MTLComputePipelineState> lse_pso =
                (d <= 64u) ? c->flash_lse_d64 : c->flash_lse;
            const uint32_t lse_tg = (d <= 64u) ? 128u : 256u;
            const uint32_t lse_br = (d <= 64u) ? 32u : 64u;
            if (!pso_supports_tg(lse_pso, lse_tg) ||
                !pso_supports_tg(c->flash_cost, 256u) ||
                !pso_supports_tg(c->sk_err_reduce, 256u)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_UNSUPPORTED;
            }

            const uint32_t max_nm = n > m ? n : m;
            const uint32_t n_pad = (n + 31u) & ~31u;
            const uint32_t m_pad = (m + 31u) & ~31u;
            const uint32_t max_ntg = (max_nm + lse_br - 1u) / lse_br;

            // Pre-allocate shared norms/log2/col_vec & CPU packed panels ONCE.
            BmOtScratch *sc = ctx->sync_scratch;
            size_t sh_meta_bytes =
                ((size_t)n * 2u + (size_t)m * 2u + (size_t)max_nm + 32u) * 4u;
            size_t pack_bytes =
                ((size_t)n_pad * d + (size_t)m_pad * d + 64u) * 4u;
            if (!ensure_ot_sh(sc, ctx->dev, OSC_SH_STATE,
                              sizeof(gpu_ot_sk_state)) ||
                !ensure_ot_sh(sc, ctx->dev, OSC_SH_AUX, sh_meta_bytes) ||
                !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_5, (size_t)max_ntg * 4u) ||
                !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_6,
                                (size_t)max_ntg * 24u)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            if (ctx->hetero_pack_cap < pack_bytes) {
                float *nb = NULL;
                if (posix_memalign((void **)&nb, 128u, pack_bytes) != 0) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                free(ctx->hetero_pack_buf);
                ctx->hetero_pack_buf = nb;
                ctx->hetero_pack_cap = pack_bytes;
            }
            float *x_pack = ctx->hetero_pack_buf;
            float *y_pack = x_pack + (size_t)n_pad * d;

            float *sh_base = (float *)sc->_sh[OSC_SH_AUX].contents;
            const size_t x_norm_off = 0u;
            const size_t y_norm_off = (size_t)n * 4u;
            const size_t log2_a_off = y_norm_off + (size_t)m * 4u;
            const size_t log2_b_off = log2_a_off + (size_t)n * 4u;
            const size_t cvec_off = log2_b_off + (size_t)m * 4u;

            float *x_norm = sh_base;
            float *y_norm = x_norm + n;
            float *log2_a = y_norm + m;
            float *log2_b = log2_a + n;
            float *cvec = log2_b + m;

            for (uint32_t i = 0u; i < n; i++) log2_a[i] = log2f(ap[i]);
            for (uint32_t j = 0u; j < m; j++) log2_b[j] = log2f(bp[j]);
            memset(fp_h, 0, n4);
            memset(gp_h, 0, m4);

            // Prepare norms & SME2 packed panels once across 10 P-cores.
            bm_cpu_ot_prepare_norms_pack_f32(xp, n, d, cfg.metric, x_norm,
                                             x_pack, 1u, cfg.threads);
            bm_cpu_ot_prepare_norms_pack_f32(yp, m, d, cfg.metric, y_norm,
                                             y_pack, 1u, cfg.threads);

            gpu_ot_sk_state *hst =
                (gpu_ot_sk_state *)sc->_sh[OSC_SH_STATE].contents;
            memset(hst, 0, sizeof *hst);

            const int fixed = (cfg.flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;
            double gpu_ns_tot = 0.0;
            uint32_t iters_done = 0u;
            int converged = 0;
            id<MTLBuffer> sh_aux = sc->_sh[OSC_SH_AUX];

            for (uint32_t it = 0u; it < cfg.max_iters; it++) {
                if (it == 3u && cal_wait && ctx->user_split_frac <= 0.0f) {
                    const double nf = hetero_choose_frac(
                        ctx, OT_OP_FLASH_SINKHORN, key, (double)flops_half,
                        0.85);
                    const uint32_t ng_n =
                        (uint32_t)hetero_aligned_split_u64(n, align_f, nf);
                    const uint32_t ng_m =
                        (uint32_t)hetero_aligned_split_u64(m, align_f, nf);
                    if (ng_n >= align_f && ng_n < n && ng_m >= align_f &&
                        ng_m < m) {
                        g_n = ng_n;
                        g_m = ng_m;
                    }
                }
                const uint32_t ntg_gn = (g_n + lse_br - 1u) / lse_br;
                const uint32_t ntg_gm = (g_m + lse_br - 1u) / lse_br;
                const float eps_t = gpu_eps_at_iter(&cfg, it);
                const float tau_t = gpu_tau_for_eps(cfg.rho, eps_t);
                const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps_t);
                const float scale_out =
                    (float)(-(double)tau_t * (double)eps_t * OT_LN2);
                const int do_chk =
                    (!fixed && eps_t <= cfg.eps * 1.0001f &&
                     (((it + 1u) % cfg.check_every) == 0u ||
                      (it + 1u) == cfg.max_iters));

                // ---- Half-step 1: f[0..g_n) on GPU || f[g_n..n) on CPU ----
                for (uint32_t j = 0u; j < m; j++) {
                    cvec[j] = fmaf(gp_h[j], inv_eps_l2, log2_b[j]);
                }
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                if (cb1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                if (enc1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                gpu_ot_flash_p fp1 = {.r_start = 0u,
                                      .r_count = g_n,
                                      .c_count = m,
                                      .d = d,
                                      .metric = (uint32_t)cfg.metric,
                                      .compute_err = do_chk ? 1u : 0u,
                                      .check_conv = 0u,
                                      .iter_idx = it + 1u,
                                      .inv_eps_l2 = inv_eps_l2,
                                      .scale_out = scale_out,
                                      .eps = eps_t,
                                      .rho = cfg.rho};
                [enc1 setComputePipelineState:lse_pso];
                [enc1 setBuffer:xb offset:0 atIndex:0];
                [enc1 setBuffer:yb offset:0 atIndex:1];
                [enc1 setBuffer:sh_aux offset:x_norm_off atIndex:2];
                [enc1 setBuffer:sh_aux offset:y_norm_off atIndex:3];
                [enc1 setBuffer:sh_aux offset:cvec_off atIndex:4];
                [enc1 setBuffer:ab offset:0 atIndex:5];
                [enc1 setBuffer:fb offset:0 atIndex:6];
                [enc1 setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:7];
                [enc1 setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:8];
                [enc1 setBytes:&fp1 length:sizeof fp1 atIndex:9];
                [enc1 dispatchThreadgroups:MTLSizeMake(ntg_gn, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(lse_tg, 1, 1)];
                if (do_chk) {
                    uint32_t ei[4] = {ntg_gn, it + 1u, 1u, 0u};
                    float tf = (float)cfg.tol;
                    [enc1 setComputePipelineState:c->sk_err_reduce];
                    [enc1 setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:0];
                    [enc1 setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:1];
                    [enc1 setBytes:ei length:sizeof ei atIndex:2];
                    [enc1 setBytes:&tf length:sizeof tf atIndex:3];
                    [enc1 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc1 endEncoding];

                const int rec_this = (it == 1u || (it == 2u && cal_wait));
                const int wait_ts1 = (cal_wait && rec_this) || (info != NULL);
                uint64_t sig1 = 0ull;
                const uint64_t t_commit = host_uptime_ns();
                const uint64_t t0_cpu = bm_cpu_now_ns();
                if (!wait_ts1) {
                    sig1 = ++ctx->signal;
                    [cb1 encodeSignalEvent:ctx->event value:sig1];
                }
                [cb1 commit];

                double cpu_err = 0.0;
                st = bm_cpu_ot_flash_lse_slice_f32(
                    xp, yp, x_pack, y_pack, x_norm, y_norm, cvec, ap, fp_h,
                    fp_h, g_n, n - g_n, n, m, d, cfg.metric, eps_t, cfg.rho,
                    do_chk, &cpu_err, cfg.threads);
                const uint64_t t1_cpu = bm_cpu_now_ns();
                int gpu_early = 0;
                if (wait_ts1) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else if (info != NULL) {
                        CFTimeInterval gs = cb1.GPUStartTime,
                                       ge = cb1.GPUEndTime;
                        if (ge > gs && gs > 0.0) gpu_ns_tot += (ge - gs) * 1e9;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig1) ? 1 : 0;
                    bm_status wst = wait_event_spin(ctx, sig1);
                    if (wst != BM_OK || cb1.status == MTLCommandBufferStatusError)
                        st = BM_ERR_GPU;
                }
                const uint64_t t_join = bm_cpu_now_ns();
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                if (rec_this) {
                    const double gw =
                        2.0 * (double)g_n * (double)m * (double)d;
                    const double cw =
                        2.0 * (double)(n - g_n) * (double)m * (double)d;
                    hetero_record(ctx, OT_OP_FLASH_SINKHORN, key, gw, cw,
                                  t_commit, cb1, t1_cpu - t0_cpu,
                                  t_join - t0_cpu, wait_ts1, gpu_early);
                }

                // ---- Half-step 2: g[0..g_m) on GPU || g[g_m..m) on CPU ----
                for (uint32_t i = 0u; i < n; i++) {
                    cvec[i] = fmaf(fp_h[i], inv_eps_l2, log2_a[i]);
                }
                id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                if (cb2 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                if (enc2 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                gpu_ot_flash_p fp2 = {.r_start = 0u,
                                      .r_count = g_m,
                                      .c_count = n,
                                      .d = d,
                                      .metric = (uint32_t)cfg.metric,
                                      .compute_err = 0u,
                                      .check_conv = 0u,
                                      .iter_idx = it + 1u,
                                      .inv_eps_l2 = inv_eps_l2,
                                      .scale_out = scale_out,
                                      .eps = eps_t,
                                      .rho = cfg.rho};
                [enc2 setComputePipelineState:lse_pso];
                [enc2 setBuffer:yb offset:0 atIndex:0];
                [enc2 setBuffer:xb offset:0 atIndex:1];
                [enc2 setBuffer:sh_aux offset:y_norm_off atIndex:2];
                [enc2 setBuffer:sh_aux offset:x_norm_off atIndex:3];
                [enc2 setBuffer:sh_aux offset:cvec_off atIndex:4];
                [enc2 setBuffer:bb offset:0 atIndex:5];
                [enc2 setBuffer:gb offset:0 atIndex:6];
                [enc2 setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:7];
                [enc2 setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:8];
                [enc2 setBytes:&fp2 length:sizeof fp2 atIndex:9];
                [enc2 dispatchThreadgroups:MTLSizeMake(ntg_gm, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(lse_tg, 1, 1)];
                [enc2 endEncoding];

                const int wait_ts2 = (info != NULL);
                uint64_t sig2 = 0ull;
                if (!wait_ts2) {
                    sig2 = ++ctx->signal;
                    [cb2 encodeSignalEvent:ctx->event value:sig2];
                }
                [cb2 commit];

                st = bm_cpu_ot_flash_lse_slice_f32(
                    yp, xp, y_pack, x_pack, y_norm, x_norm, cvec, bp, gp_h,
                    gp_h, g_m, m - g_m, m, n, d, cfg.metric, eps_t, cfg.rho, 0,
                    NULL, cfg.threads);
                if (wait_ts2) {
                    [cb2 waitUntilCompleted];
                    if (cb2.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb2.GPUStartTime,
                                       ge = cb2.GPUEndTime;
                        if (ge > gs && gs > 0.0) gpu_ns_tot += (ge - gs) * 1e9;
                    }
                } else {
                    bm_status wst = wait_event_spin(ctx, sig2);
                    if (wst != BM_OK || cb2.status == MTLCommandBufferStatusError)
                        st = BM_ERR_GPU;
                }
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }

                iters_done = it + 1u;
                if (do_chk) {
                    double tot_err = (double)hst->err_l1 + cpu_err;
                    if (tot_err <= cfg.tol) {
                        converged = 1;
                        break;
                    }
                }
            }

            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->iters = iters_done;
                info->gpu_ns = gpu_ns_tot;
                double tc = 0.0, ml1 = 0.0, pmass = 0.0;
                st = bm_cpu_ot_flash_cost_slice_f32(
                    xp, yp, x_pack, y_pack, x_norm, y_norm, log2_a, log2_b, ap,
                    fp_h, gp_h, 0u, n, n, m, d, cfg.metric, cfg.eps, cfg.rho,
                    &tc, &ml1, &pmass, cfg.threads);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                info->transport_cost = tc;
                info->marginal_l1 = ml1;
                if (cfg.rho <= 0.0f) {
                    double da = 0.0, db = 0.0;
                    for (uint32_t i = 0u; i < n; i++)
                        da += (double)ap[i] * (double)fp_h[i];
                    for (uint32_t j = 0u; j < m; j++)
                        db += (double)bp[j] * (double)gp_h[j];
                    info->entropic_cost = da + db;
                } else {
                    double ta = 0.0, tb = 0.0;
                    for (uint32_t i = 0u; i < n; i++)
                        ta += (double)ap[i] *
                              (exp(-(double)fp_h[i] / (double)cfg.rho) - 1.0);
                    for (uint32_t j = 0u; j < m; j++)
                        tb += (double)bp[j] *
                              (exp(-(double)gp_h[j] / (double)cfg.rho) - 1.0);
                    info->entropic_cost = -(double)cfg.rho * (ta + tb) -
                                          (double)cfg.eps *
                                              (pmass - sum_a * sum_b);
                }
                info->converged =
                    (!fixed && converged) ? 1 : ((ml1 <= cfg.tol) ? 1 : 0);
                if ((cfg.flags & BM_OT_SINKHORN_COMPUTE_DIVERGENCE) != 0u) {
                    double ot_aa = 0.0, ot_bb = 0.0;
                    st = gpu_self_ot_locked(ctx, n, d, xb, ab, &cfg, &ot_aa,
                                            &info->gpu_ns);
                    if (st == BM_OK) {
                        if (xb == yb && ab == bb && n == m) {
                            ot_bb = ot_aa;
                        } else {
                            st = gpu_self_ot_locked(ctx, m, d, yb, bb, &cfg,
                                                    &ot_bb, &info->gpu_ns);
                        }
                    }
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                    info->sinkhorn_div =
                        info->entropic_cost - 0.5 * ot_aa - 0.5 * ot_bb;
                }
            }

            pthread_mutex_unlock(&ctx->lock);
            return BM_OK;
        }
        pthread_mutex_unlock(&ctx->lock);
    }

    // Pure Metal GPU Single-CB Execution (also fallback when HETERO too small).
    pthread_mutex_lock(&ctx->lock);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    const int need_sum =
        (info != NULL) || ((cfg.flags & BM_OT_SINKHORN_COMPUTE_COST) != 0u);
    st = encode_flash_sinkhorn_core(ctx, cb, ctx->sync_scratch, n, m, d, xb, 0u,
                                    yb, 0u, ab, 0u, bb, 0u, fb, 0u, gb, 0u, nil,
                                    0u, need_sum, &cfg);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    double gpu_ns = 0.0;
    st = commit_and_wait_locked(ctx, cb, info != NULL,
                                info != NULL ? &gpu_ns : NULL);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    const gpu_ot_sk_state *hst_chk =
        (const gpu_ot_sk_state *)ctx->sync_scratch->_sh[OSC_SH_STATE].contents;
    if (any_priv && hst_chk->bad_weights != 0u) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        const gpu_ot_sk_state *hst =
            (const gpu_ot_sk_state *)ctx->sync_scratch->_sh[OSC_SH_STATE]
                .contents;
        memset(info, 0, sizeof *info);
        info->iters = hst->iters_done;
        info->transport_cost =
            (double)hst->transport_cost_hi + (double)hst->transport_cost_lo;
        info->entropic_cost =
            (double)hst->entropic_cost_hi + (double)hst->entropic_cost_lo;
        info->marginal_l1 = (double)hst->err_l1;
        info->converged =
            (hst->converged != 0u || (double)hst->err_l1 <= cfg.tol) ? 1 : 0;
        info->gpu_ns = gpu_ns;

        if ((cfg.flags & BM_OT_SINKHORN_COMPUTE_DIVERGENCE) != 0u) {
            double ot_aa = 0.0, ot_bb = 0.0;
            st = gpu_self_ot_locked(ctx, n, d, xb, ab, &cfg, &ot_aa,
                                    &info->gpu_ns);
            if (st == BM_OK) {
                if (xb == yb && ab == bb && n == m) {
                    ot_bb = ot_aa;
                } else {
                    st = gpu_self_ot_locked(ctx, m, d, yb, bb, &cfg, &ot_bb,
                                            &info->gpu_ns);
                }
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            info->sinkhorn_div =
                info->entropic_cost - 0.5 * ot_aa - 0.5 * ot_bb;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

bm_status bm_gpu_ot_sinkhorn_dense_f32(bm_gpu_ot *ctx, uint32_t n, uint32_t m,
                                       void *c_buf, void *a_buf, void *b_buf,
                                       void *f_buf, void *g_buf, void *p_buf,
                                       const bm_ot_sinkhorn_params *params,
                                       bm_ot_sinkhorn_info *info)
{
    bm_status st = bm_ot_sinkhorn_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || n == 0u || m == 0u) return BM_ERR_ARG;

    const ot_gpu_sk_cfg cfg = gpu_resolve_sk_cfg(params);
    if ((cfg.flags & BM_OT_SINKHORN_COMPUTE_DIVERGENCE) != 0u) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLBuffer> cm = (__bridge id<MTLBuffer>)c_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_buf;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)p_buf;

    size_t c_bytes = 0u;
    if (mul_sz_ovf(n, m, &c_bytes) || mul_sz_ovf(c_bytes, 4u, &c_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t m4 = (size_t)m * 4u;
    if (!check_buf_range(cm, ctx->dev, 0u, c_bytes, 4u) ||
        !check_buf_range(ab, ctx->dev, 0u, n4, 4u) ||
        !check_buf_range(bb, ctx->dev, 0u, m4, 4u) ||
        !check_buf_range(fb, ctx->dev, 0u, n4, 4u) ||
        !check_buf_range(gb, ctx->dev, 0u, m4, 4u)) {
        return BM_ERR_ARG;
    }
    if (pb != nil && !check_buf_range(pb, ctx->dev, 0u, c_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (fb == gb || fb == cm || fb == ab || fb == bb || gb == cm || gb == ab ||
        gb == bb) {
        return BM_ERR_ARG;
    }
    if (pb != nil &&
        (pb == cm || pb == ab || pb == bb || pb == fb || pb == gb)) {
        return BM_ERR_ARG;
    }

    const int any_priv = is_private_buf(cm) || is_private_buf(ab) ||
                         is_private_buf(bb) || is_private_buf(fb) ||
                         is_private_buf(gb) ||
                         (pb != nil && is_private_buf(pb));
    if ((ctx->mode == BM_OT_CPU || ctx->mode == BM_OT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint64_t work = (uint64_t)n * (uint64_t)m;
    // The GPU engine pays a fixed command-buffer round trip and ~6 us per
    // iteration no matter how small the matrix, while the CPU engine's cost per
    // iteration grows with n*m and is 14-30x cheaper below ~256x256 cells. AUTO
    // keeps the CPU engine up to 131072 cells (362 per side) and the GPU above.
    const bm_ot_mode eff =
        resolve_mode(ctx->mode, any_priv, work, 131072ull, UINT64_MAX);

    if (eff == BM_OT_CPU) {
        return bm_cpu_ot_sinkhorn_dense_f32(
            n, m, (const float *)cm.contents, (const float *)ab.contents,
            (const float *)bb.contents, (float *)fb.contents,
            (float *)gb.contents, pb != nil ? (float *)pb.contents : NULL,
            params, info);
    }

    double sum_a = 1.0, sum_b = 1.0;
    if (!any_priv) {
        st = validate_shared_weights_host((const float *)ab.contents, n,
                                          cfg.rho == 0.0f, &sum_a);
        if (st == BM_OK) {
            st = validate_shared_weights_host((const float *)bb.contents, m,
                                              cfg.rho == 0.0f, &sum_b);
        }
        if (st != BM_OK) return st;
    }

    // Explicit BM_OT_HETERO Dense Sinkhorn: 128B-disjoint row & col splits.
    const uint64_t align_f = cacheline_step_u64(4u);
    if (eff == BM_OT_HETERO && n >= 2u * align_f && m >= 2u * align_f) {
        pthread_mutex_lock(&ctx->lock);
        const uint64_t key = hash_u64(hash_u64(n, m), cfg.max_iters);
        const double frac = hetero_choose_frac(ctx, OT_OP_DENSE_SINKHORN, key,
                                               (double)work, 0.70);
        const uint32_t g_n =
            (uint32_t)hetero_aligned_split_u64(n, align_f, frac);
        const uint32_t g_m =
            (uint32_t)hetero_aligned_split_u64(m, align_f, frac);
        if (g_n >= align_f && g_n < n && g_m >= align_f && g_m < m) {
            const int cal_wait =
                want_hetero_cal_wait(ctx, OT_OP_DENSE_SINKHORN, key) ||
                (info != NULL);
            const float *cp = (const float *)cm.contents;
            const float *ap = (const float *)ab.contents;
            const float *bp = (const float *)bb.contents;
            float *fp_h = (float *)fb.contents;
            float *gp_h = (float *)gb.contents;

            BmOtScratch *sc = ctx->sync_scratch;
            const uint32_t max_nm = n > m ? n : m;
            const uint32_t ntg_gn = (g_n + 3u) >> 2;
            const uint32_t n_chunks = choose_dense_col_chunks(n, g_m);
            const size_t sh_bytes =
                ((size_t)n + (size_t)m + (size_t)max_nm + 16u) * 4u;
            if (!ensure_ot_sh(sc, ctx->dev, OSC_SH_STATE,
                              sizeof(gpu_ot_sk_state)) ||
                !ensure_ot_sh(sc, ctx->dev, OSC_SH_AUX, sh_bytes) ||
                !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_5, (size_t)ntg_gn * 4u) ||
                !ensure_ot_priv(sc, ctx->dev, OSC_PRIV_7,
                                (size_t)n_chunks * (size_t)g_m * 8u)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            ot_gpu_cache *c = ctx->cache;
            if (!pso_supports_tg(c->dense_lse_row, 128u) ||
                !pso_supports_tg(c->dense_lse_col_chunk, 128u) ||
                !pso_supports_tg(c->dense_lse_col_merge, 256u) ||
                !pso_supports_tg(c->sk_err_reduce, 256u)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_UNSUPPORTED;
            }

            float *sh_base = (float *)sc->_sh[OSC_SH_AUX].contents;
            float *log2_a = sh_base;
            float *log2_b = log2_a + n;
            float *cvec = log2_b + m;
            const size_t cvec_off = ((size_t)n + (size_t)m) * 4u;
            for (uint32_t i = 0u; i < n; i++) log2_a[i] = log2f(ap[i]);
            for (uint32_t j = 0u; j < m; j++) log2_b[j] = log2f(bp[j]);
            memset(fp_h, 0, n4);
            memset(gp_h, 0, m4);

            gpu_ot_sk_state *hst =
                (gpu_ot_sk_state *)sc->_sh[OSC_SH_STATE].contents;
            memset(hst, 0, sizeof *hst);
            const int fixed = (cfg.flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;
            double gpu_ns_tot = 0.0;
            uint32_t iters_done = 0u;
            int converged = 0;

            for (uint32_t it = 0u; it < cfg.max_iters; it++) {
                const float eps_t = gpu_eps_at_iter(&cfg, it);
                const float tau_t = gpu_tau_for_eps(cfg.rho, eps_t);
                const float inv_eps_l2 = (float)(OT_LOG2E / (double)eps_t);
                const float scale_out =
                    (float)(-(double)tau_t * (double)eps_t * OT_LN2);
                const int do_chk =
                    (!fixed && eps_t <= cfg.eps * 1.0001f &&
                     (((it + 1u) % cfg.check_every) == 0u ||
                      (it + 1u) == cfg.max_iters));

                // Row half-step
                for (uint32_t j = 0u; j < m; j++)
                    cvec[j] = fmaf(gp_h[j], inv_eps_l2, log2_b[j]);
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                if (cb1 == nil || enc1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                gpu_ot_dense_p dp1 = {.r_start = 0u,
                                      .r_count = g_n,
                                      .n = n,
                                      .m = m,
                                      .c_start = 0u,
                                      .c_count = g_m,
                                      .n_chunks = n_chunks,
                                      .compute_err = do_chk ? 1u : 0u,
                                      .check_conv = 0u,
                                      .write_p = 0u,
                                      .inv_eps_l2 = inv_eps_l2,
                                      .scale_out = scale_out,
                                      .eps = eps_t,
                                      .rho = cfg.rho};
                [enc1 setComputePipelineState:c->dense_lse_row];
                [enc1 setBuffer:cm offset:0 atIndex:0];
                [enc1 setBuffer:sc->_sh[OSC_SH_AUX] offset:cvec_off atIndex:1];
                [enc1 setBuffer:ab offset:0 atIndex:2];
                [enc1 setBuffer:fb offset:0 atIndex:3];
                [enc1 setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:4];
                [enc1 setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:5];
                [enc1 setBytes:&dp1 length:sizeof dp1 atIndex:6];
                [enc1 dispatchThreadgroups:MTLSizeMake(ntg_gn, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (do_chk) {
                    uint32_t ei[4] = {ntg_gn, it + 1u, 1u, 0u};
                    float tf = (float)cfg.tol;
                    [enc1 setComputePipelineState:c->sk_err_reduce];
                    [enc1 setBuffer:sc->_priv[OSC_PRIV_5] offset:0 atIndex:0];
                    [enc1 setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:1];
                    [enc1 setBytes:ei length:sizeof ei atIndex:2];
                    [enc1 setBytes:&tf length:sizeof tf atIndex:3];
                    [enc1 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc1 endEncoding];

                const int rec_this = (it == 0u);
                const int wait_ts1 = (cal_wait && rec_this) || (info != NULL);
                uint64_t sig1 = 0ull;
                const uint64_t t_commit = host_uptime_ns();
                const uint64_t t0_cpu = bm_cpu_now_ns();
                if (!wait_ts1) {
                    sig1 = ++ctx->signal;
                    [cb1 encodeSignalEvent:ctx->event value:sig1];
                }
                [cb1 commit];

                double cpu_err = 0.0;
                bm_cpu_ot_dense_lse_row_slice_f32(
                    cp, cvec, ap, fp_h, fp_h, g_n, n - g_n, m, eps_t, cfg.rho,
                    do_chk, &cpu_err, cfg.threads);
                const uint64_t t1_cpu = bm_cpu_now_ns();
                int gpu_early = 0;
                if (wait_ts1) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted)
                        st = BM_ERR_GPU;
                    else if (info != NULL) {
                        CFTimeInterval gs = cb1.GPUStartTime,
                                       ge = cb1.GPUEndTime;
                        if (ge > gs && gs > 0.0) gpu_ns_tot += (ge - gs) * 1e9;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig1) ? 1 : 0;
                    if (wait_event_spin(ctx, sig1) != BM_OK ||
                        cb1.status == MTLCommandBufferStatusError)
                        st = BM_ERR_GPU;
                }
                const uint64_t t_join = bm_cpu_now_ns();
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                if (rec_this) {
                    hetero_record(ctx, OT_OP_DENSE_SINKHORN, key,
                                  (double)g_n * m, (double)(n - g_n) * m,
                                  t_commit, cb1, t1_cpu - t0_cpu,
                                  t_join - t0_cpu, wait_ts1, gpu_early);
                }

                // Column half-step
                for (uint32_t i = 0u; i < n; i++)
                    cvec[i] = fmaf(fp_h[i], inv_eps_l2, log2_a[i]);
                id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                if (cb2 == nil || enc2 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                [enc2 setComputePipelineState:c->dense_lse_col_chunk];
                [enc2 setBuffer:cm offset:0 atIndex:0];
                [enc2 setBuffer:sc->_sh[OSC_SH_AUX] offset:cvec_off atIndex:1];
                [enc2 setBuffer:gb offset:0 atIndex:2];
                [enc2 setBuffer:sc->_priv[OSC_PRIV_7] offset:0 atIndex:3];
                [enc2 setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:4];
                [enc2 setBytes:&dp1 length:sizeof dp1 atIndex:5];
                [enc2 dispatchThreadgroups:MTLSizeMake((g_m + 127u) >> 7,
                                                       n_chunks, 1)
                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (n_chunks > 1u) {
                    [enc2 setComputePipelineState:c->dense_lse_col_merge];
                    [enc2 setBuffer:sc->_priv[OSC_PRIV_7] offset:0 atIndex:0];
                    [enc2 setBuffer:gb offset:0 atIndex:1];
                    [enc2 setBuffer:sc->_sh[OSC_SH_STATE] offset:0 atIndex:2];
                    [enc2 setBytes:&dp1 length:sizeof dp1 atIndex:3];
                    [enc2 dispatchThreadgroups:MTLSizeMake((g_m + 255u) >> 8, 1,
                                                           1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc2 endEncoding];
                const int wait_ts2 = (info != NULL);
                uint64_t sig2 = 0ull;
                if (!wait_ts2) {
                    sig2 = ++ctx->signal;
                    [cb2 encodeSignalEvent:ctx->event value:sig2];
                }
                [cb2 commit];

                bm_cpu_ot_dense_lse_col_slice_f32(cp, cvec, gp_h, n, m, g_m,
                                                  m - g_m, eps_t, cfg.rho,
                                                  cfg.threads);
                if (wait_ts2) {
                    [cb2 waitUntilCompleted];
                    if (cb2.status != MTLCommandBufferStatusCompleted)
                        st = BM_ERR_GPU;
                    else {
                        CFTimeInterval gs = cb2.GPUStartTime,
                                       ge = cb2.GPUEndTime;
                        if (ge > gs && gs > 0.0) gpu_ns_tot += (ge - gs) * 1e9;
                    }
                } else {
                    if (wait_event_spin(ctx, sig2) != BM_OK ||
                        cb2.status == MTLCommandBufferStatusError)
                        st = BM_ERR_GPU;
                }
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }

                iters_done = it + 1u;
                if (do_chk && ((double)hst->err_l1 + cpu_err) <= cfg.tol) {
                    converged = 1;
                    break;
                }
            }

            if (pb != nil || info != NULL) {
                float *p_out = pb != nil ? (float *)pb.contents : NULL;
                const float inv_eps_l2 = (float)(OT_LOG2E / (double)cfg.eps);
                double tc = 0.0, ml1 = 0.0, pmass = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    const float *cr = cp + (size_t)i * m;
                    float *pr = p_out != NULL ? (p_out + (size_t)i * m) : NULL;
                    const double bi = (double)fp_h[i] * (double)inv_eps_l2 +
                                      (double)log2_a[i];
                    double rsum = 0.0;
                    for (uint32_t j = 0u; j < m; j++) {
                        double ex = bi +
                                    ((double)gp_h[j] - (double)cr[j]) *
                                        (double)inv_eps_l2 +
                                    (double)log2_b[j];
                        float pv = (ex > -126.0) ? (float)exp2(ex) : 0.0f;
                        if (pr != NULL) pr[j] = pv;
                        rsum += (double)pv;
                        tc += (double)pv * (double)cr[j];
                    }
                    double tgt =
                        (cfg.rho > 0.0f)
                            ? ((double)ap[i] *
                               exp(-(double)fp_h[i] / (double)cfg.rho))
                            : (double)ap[i];
                    ml1 += fabs(rsum - tgt);
                    pmass += rsum;
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->iters = iters_done;
                    info->transport_cost = tc;
                    info->marginal_l1 = ml1;
                    info->gpu_ns = gpu_ns_tot;
                    if (cfg.rho <= 0.0f) {
                        double da = 0.0, db = 0.0;
                        for (uint32_t i = 0u; i < n; i++)
                            da += (double)ap[i] * (double)fp_h[i];
                        for (uint32_t j = 0u; j < m; j++)
                            db += (double)bp[j] * (double)gp_h[j];
                        info->entropic_cost = da + db;
                    } else {
                        double ta = 0.0, tb = 0.0;
                        for (uint32_t i = 0u; i < n; i++)
                            ta += (double)ap[i] *
                                  (exp(-(double)fp_h[i] / (double)cfg.rho) - 1.0);
                        for (uint32_t j = 0u; j < m; j++)
                            tb += (double)bp[j] *
                                  (exp(-(double)gp_h[j] / (double)cfg.rho) - 1.0);
                        info->entropic_cost = -(double)cfg.rho * (ta + tb) -
                                              (double)cfg.eps *
                                                  (pmass - sum_a * sum_b);
                    }
                    info->converged =
                        (!fixed && converged) ? 1 : ((ml1 <= cfg.tol) ? 1 : 0);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return BM_OK;
        }
        pthread_mutex_unlock(&ctx->lock);
    }

    // Pure GPU Dense Sinkhorn, one command buffer per segment of iterations, so
    // the host can read the divergence check back and stop encoding the rest of
    // max_iters once the solve has converged. The kernels are no-ops past
    // convergence, so the potentials, the cost and the reported iteration count
    // stay the same as encoding every iteration.
    pthread_mutex_lock(&ctx->lock);
    const int need_sum =
        (info != NULL) || ((cfg.flags & BM_OT_SINKHORN_COMPUTE_COST) != 0u);
    const int fixed = (cfg.flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;
    const uint32_t chk = (cfg.check_every > 0u) ? cfg.check_every : 1u;
    double gpu_ns = 0.0;
    uint32_t it_begin = 0u;
    uint32_t seg = fixed ? cfg.max_iters : chk;
    int finished = 0;
    while (it_begin < cfg.max_iters) {
        uint32_t it_end = it_begin + seg;
        if (it_end < it_begin || it_end > cfg.max_iters) it_end = cfg.max_iters;
        const int last = (it_end == cfg.max_iters) ? 1 : 0;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_dense_sinkhorn_range(
            ctx, cb, ctx->sync_scratch, n, m, cm, 0u, ab, 0u, bb, 0u, fb, 0u,
            gb, 0u, pb, 0u, nil, 0u, need_sum, it_begin, it_end,
            (it_begin == 0u) ? 1 : 0, last, &cfg);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        finished = last;
        it_begin = it_end;
        if (last) break;
        if (((const gpu_ot_sk_state *)ctx->sync_scratch->_sh[OSC_SH_STATE]
                 .contents)
                ->converged != 0u) {
            break;
        }
        seg *= 2u;
        if (seg > OT_SK_SEG_MAX) seg = OT_SK_SEG_MAX;
    }
    if (!finished) {
        // Converged inside a segment: the plan and the summary still have to run.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_dense_sinkhorn_range(
            ctx, cb, ctx->sync_scratch, n, m, cm, 0u, ab, 0u, bb, 0u, fb, 0u,
            gb, 0u, pb, 0u, nil, 0u, need_sum, it_begin, it_begin, 0, 1, &cfg);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
    }
    const gpu_ot_sk_state *hst_chk =
        (const gpu_ot_sk_state *)ctx->sync_scratch->_sh[OSC_SH_STATE].contents;
    if (any_priv && hst_chk->bad_weights != 0u) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        const gpu_ot_sk_state *hst =
            (const gpu_ot_sk_state *)ctx->sync_scratch->_sh[OSC_SH_STATE]
                .contents;
        memset(info, 0, sizeof *info);
        info->iters = hst->iters_done;
        info->transport_cost =
            (double)hst->transport_cost_hi + (double)hst->transport_cost_lo;
        info->entropic_cost =
            (double)hst->entropic_cost_hi + (double)hst->entropic_cost_lo;
        info->marginal_l1 = (double)hst->err_l1;
        info->converged =
            (hst->converged != 0u || (double)hst->err_l1 <= cfg.tol) ? 1 : 0;
        info->gpu_ns = gpu_ns;
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

bm_status bm_gpu_ot_barycentric_map_f32(
    bm_gpu_ot *ctx, uint32_t n, uint32_t m, uint32_t d, uint32_t k, void *x_buf,
    void *y_buf, void *a_buf, void *b_buf, void *f_buf, void *g_buf,
    void *v_buf, void *t_buf, const bm_ot_bary_params *params,
    bm_ot_bary_info *info)
{
    bm_status st = bm_ot_bary_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || n == 0u || m == 0u || d == 0u || k == 0u) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_buf;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
    id<MTLBuffer> tb = (__bridge id<MTLBuffer>)t_buf;

    size_t x_bytes = 0u, y_bytes = 0u, v_bytes = 0u, t_bytes = 0u;
    if (mul_sz_ovf(n, d, &x_bytes) || mul_sz_ovf(x_bytes, 4u, &x_bytes) ||
        mul_sz_ovf(m, d, &y_bytes) || mul_sz_ovf(y_bytes, 4u, &y_bytes) ||
        mul_sz_ovf(m, k, &v_bytes) || mul_sz_ovf(v_bytes, 4u, &v_bytes) ||
        mul_sz_ovf(n, k, &t_bytes) || mul_sz_ovf(t_bytes, 4u, &t_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t m4 = (size_t)m * 4u;
    if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, 4u) ||
        !check_buf_range(yb, ctx->dev, 0u, y_bytes, 4u) ||
        !check_buf_range(ab, ctx->dev, 0u, n4, 4u) ||
        !check_buf_range(bb, ctx->dev, 0u, m4, 4u) ||
        !check_buf_range(fb, ctx->dev, 0u, n4, 4u) ||
        !check_buf_range(gb, ctx->dev, 0u, m4, 4u) ||
        !check_buf_range(vb, ctx->dev, 0u, v_bytes, 4u) ||
        !check_buf_range(tb, ctx->dev, 0u, t_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (tb == xb || tb == yb || tb == ab || tb == bb || tb == fb || tb == gb ||
        tb == vb) {
        return BM_ERR_ARG;
    }

    const int any_priv = is_private_buf(xb) || is_private_buf(yb) ||
                         is_private_buf(ab) || is_private_buf(bb) ||
                         is_private_buf(fb) || is_private_buf(gb) ||
                         is_private_buf(vb) || is_private_buf(tb);
    if ((ctx->mode == BM_OT_CPU || ctx->mode == BM_OT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const bm_ot_metric metric =
        (params != NULL) ? params->metric : BM_OT_METRIC_L2_SQ;
    const float eps =
        (params != NULL && params->eps > 0.0f) ? params->eps : 0.1f;
    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    const uint64_t flops =
        2ull * (uint64_t)n * (uint64_t)m * ((uint64_t)d + (uint64_t)k);
    const bm_ot_mode eff = resolve_mode(ctx->mode, any_priv, flops, 32000000ull,
                                        4000000000ull);

    if (eff == BM_OT_CPU) {
        return bm_cpu_ot_barycentric_map_f32(
            n, m, d, k, (const float *)xb.contents, (const float *)yb.contents,
            (const float *)ab.contents, (const float *)bb.contents,
            (const float *)fb.contents, (const float *)gb.contents,
            (const float *)vb.contents, (float *)tb.contents, params, info);
    }

    if (!any_priv) {
        st = validate_shared_weights_host((const float *)ab.contents, n, 0, NULL);
        if (st == BM_OK) {
            st = validate_shared_weights_host((const float *)bb.contents, m, 0,
                                              NULL);
        }
        if (st != BM_OK) return st;
    }

    const uint64_t align_r = cacheline_step_u64((uint64_t)k * 4u);
    if (eff == BM_OT_HETERO && n >= 2u * align_r) {
        pthread_mutex_lock(&ctx->lock);
        const uint64_t key =
            hash_u64(hash_u64(hash_u64(n, m), d),
                     ((uint64_t)k << 16) | (uint64_t)metric);
        const double frac = hetero_choose_frac(ctx, OT_OP_BARYCENTRIC, key,
                                               (double)flops, 0.70);
        const uint32_t g_n =
            (uint32_t)hetero_aligned_split_u64(n, align_r, frac);
        if (g_n >= align_r && g_n < n) {
            const int cal_wait =
                want_hetero_cal_wait(ctx, OT_OP_BARYCENTRIC, key) ||
                (info != NULL);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_barycentric_core(
                ctx, cb, ctx->sync_scratch, 0u, g_n, n, m, d, k, xb, 0u, yb, 0u,
                ab, 0u, bb, 0u, fb, 0u, gb, 0u, vb, 0u, tb, 0u, metric, eps);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            uint64_t sig = 0ull;
            const uint64_t t_commit = host_uptime_ns();
            const uint64_t t0_cpu = bm_cpu_now_ns();
            if (!cal_wait) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            st = bm_cpu_ot_barycentric_slice_f32(
                g_n, n - g_n, n, m, d, k, (const float *)xb.contents,
                (const float *)yb.contents, (const float *)bb.contents,
                (const float *)gb.contents, (const float *)vb.contents,
                (float *)tb.contents, metric, eps, threads);
            const uint64_t t1_cpu = bm_cpu_now_ns();
            double gpu_ns = 0.0;
            int gpu_early = 0;
            if (cal_wait) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                } else {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    if (ge > gs && gs > 0.0) gpu_ns = (ge - gs) * 1e9;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                if (wait_event_spin(ctx, sig) != BM_OK ||
                    cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
            const uint64_t t_join = bm_cpu_now_ns();
            if (st == BM_OK) {
                const double gw =
                    2.0 * (double)g_n * (double)m * ((double)d + (double)k);
                const double cw = 2.0 * (double)(n - g_n) * (double)m *
                                  ((double)d + (double)k);
                hetero_record(ctx, OT_OP_BARYCENTRIC, key, gw, cw, t_commit, cb,
                              t1_cpu - t0_cpu, t_join - t0_cpu, cal_wait,
                              gpu_early);
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_ns = gpu_ns;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        pthread_mutex_unlock(&ctx->lock);
    }

    // Pure GPU Barycentric Map
    pthread_mutex_lock(&ctx->lock);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_barycentric_core(ctx, cb, ctx->sync_scratch, 0u, n, n, m, d, k,
                                 xb, 0u, yb, 0u, ab, 0u, bb, 0u, fb, 0u, gb, 0u,
                                 vb, 0u, tb, 0u, metric, eps);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    double gpu_ns = 0.0;
    st = commit_and_wait_locked(ctx, cb, info != NULL,
                                info != NULL ? &gpu_ns : NULL);
    if (st == BM_OK && any_priv) {
        const gpu_ot_sk_state *hst_chk =
            (const gpu_ot_sk_state *)ctx->sync_scratch->_sh[OSC_SH_STATE]
                .contents;
        if (hst_chk->bad_weights != 0u) {
            st = BM_ERR_ARG;
        }
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_ns = gpu_ns;
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_ot_sliced_wasserstein_f32(
    bm_gpu_ot *ctx, uint32_t n, uint32_t m, uint32_t d, uint32_t n_proj,
    void *x_buf, void *y_buf, void *a_buf, void *b_buf, void *theta_buf,
    void *proj_buf, double *dist_out, const bm_ot_sw_params *params,
    bm_ot_sw_info *info)
{
    bm_status st = bm_ot_sw_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || n == 0u || m == 0u || d == 0u || n_proj == 0u) {
        return BM_ERR_ARG;
    }
    if ((a_buf == NULL) != (b_buf == NULL)) {
        return BM_ERR_ARG;
    }

    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> thb = (__bridge id<MTLBuffer>)theta_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)proj_buf;

    size_t x_bytes = 0u, y_bytes = 0u, th_bytes = 0u;
    if (mul_sz_ovf(n, d, &x_bytes) || mul_sz_ovf(x_bytes, 4u, &x_bytes) ||
        mul_sz_ovf(m, d, &y_bytes) || mul_sz_ovf(y_bytes, 4u, &y_bytes) ||
        mul_sz_ovf(n_proj, d, &th_bytes) ||
        mul_sz_ovf(th_bytes, 4u, &th_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    const size_t m4 = (size_t)m * 4u;
    const size_t p4 = (size_t)n_proj * 4u;

    if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, 4u) ||
        !check_buf_range(yb, ctx->dev, 0u, y_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (ab != nil && (!check_buf_range(ab, ctx->dev, 0u, n4, 4u) ||
                      !check_buf_range(bb, ctx->dev, 0u, m4, 4u))) {
        return BM_ERR_ARG;
    }
    if (thb != nil && !check_buf_range(thb, ctx->dev, 0u, th_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (pb != nil && !check_buf_range(pb, ctx->dev, 0u, p4, 4u)) {
        return BM_ERR_ARG;
    }
    if (pb != nil &&
        (pb == xb || pb == yb || pb == ab || pb == bb || pb == thb)) {
        return BM_ERR_ARG;
    }

    const int any_priv = is_private_buf(xb) || is_private_buf(yb) ||
                         (ab != nil && is_private_buf(ab)) ||
                         (bb != nil && is_private_buf(bb)) ||
                         (thb != nil && is_private_buf(thb)) ||
                         (pb != nil && is_private_buf(pb));
    if ((ctx->mode == BM_OT_CPU || ctx->mode == BM_OT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t p_exp =
        (params != NULL && params->p != 0u) ? params->p : 2u;
    const uint64_t seed =
        (params != NULL && params->seed != 0ull) ? params->seed : 0x57533131ull;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    const uint64_t work = (uint64_t)n_proj * ((uint64_t)n + (uint64_t)m);
    const bm_ot_mode eff =
        resolve_mode(ctx->mode, any_priv, work, 262144ull, 2097152ull);

    if (eff == BM_OT_CPU) {
        return bm_cpu_ot_sliced_wasserstein_f32(
            n, m, d, n_proj, (const float *)xb.contents,
            (const float *)yb.contents,
            ab != nil ? (const float *)ab.contents : NULL,
            bb != nil ? (const float *)bb.contents : NULL,
            thb != nil ? (const float *)thb.contents : NULL,
            pb != nil ? (float *)pb.contents : NULL, dist_out, params, info);
    }

    double sum_a = (double)n, sum_b = (double)m;
    if (!any_priv && ab != nil) {
        st = validate_shared_weights_host((const float *)ab.contents, n, 0,
                                          &sum_a);
        if (st == BM_OK) {
            st = validate_shared_weights_host((const float *)bb.contents, m, 0,
                                              &sum_b);
        }
        if (st != BM_OK) return st;
    }

    // Whole-machine HETERO Sliced Wasserstein: disjoint projection-batch split!
    const uint64_t align_l = (pb != nil) ? cacheline_step_u64(4u) : 1u;
    if (eff == BM_OT_HETERO && n_proj >= 2u * align_l) {
        pthread_mutex_lock(&ctx->lock);
        const uint64_t key =
            hash_u64(hash_u64(hash_u64(n, m), d),
                     ((uint64_t)n_proj << 8) | ((uint64_t)p_exp << 1) |
                         (ab != nil ? 1ull : 0ull));
        const double frac =
            hetero_choose_frac(ctx, OT_OP_SLICED_W, key, (double)work, 0.62);
        const uint32_t g_l =
            (uint32_t)hetero_aligned_split_u64(n_proj, align_l, frac);
        if (g_l >= align_l && g_l < n_proj) {
            const int cal_wait =
                want_hetero_cal_wait(ctx, OT_OP_SLICED_W, key) || (info != NULL);
            BmOtScratch *sc = ctx->sync_scratch;
            id<MTLBuffer> th_use = thb;
            const float *th_ptr = thb != nil ? (const float *)thb.contents : NULL;
            if (th_use == nil) {
                if (!ensure_ot_sh(sc, ctx->dev, OSC_SH_AUX, th_bytes)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                th_use = sc->_sh[OSC_SH_AUX];
                th_ptr = (const float *)th_use.contents;
                bm_cpu_ot_sw_generate_theta_f32(n_proj, d, seed, flags,
                                                (float *)th_use.contents);
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_sw_core(ctx, cb, sc, n, m, d, 0u, g_l, n_proj, xb, 0u,
                                yb, 0u, ab, 0u, bb, 0u, th_use, 0u, nil, 0u,
                                nil, 0u, 0, p_exp, seed, flags);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            uint64_t sig = 0ull;
            const uint64_t t_commit = host_uptime_ns();
            const uint64_t t0_cpu = bm_cpu_now_ns();
            if (!cal_wait) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            double cpu_wp_sum = 0.0;
            st = bm_cpu_ot_sw_slice_f32(
                n, m, d, g_l, n_proj - g_l, (const float *)xb.contents,
                (const float *)yb.contents,
                ab != nil ? (const float *)ab.contents : NULL,
                bb != nil ? (const float *)bb.contents : NULL, sum_a, sum_b,
                th_ptr, pb != nil ? (float *)pb.contents : NULL, p_exp,
                &cpu_wp_sum, threads);
            const uint64_t t1_cpu = bm_cpu_now_ns();
            double gpu_ns = 0.0;
            int gpu_early = 0;
            if (cal_wait) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                } else {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    if (ge > gs && gs > 0.0) gpu_ns = (ge - gs) * 1e9;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                if (wait_event_spin(ctx, sig) != BM_OK ||
                    cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
            const uint64_t t_join = bm_cpu_now_ns();
            if (st == BM_OK) {
                const float *gpu_proj =
                    (const float *)sc->_sh[OSC_SH_STATE].contents;
                float *p_out = pb != nil ? (float *)pb.contents : NULL;
                double gpu_wp_sum = 0.0;
                for (uint32_t l = 0u; l < g_l; l++) {
                    if (p_out != NULL) p_out[l] = gpu_proj[l];
                    gpu_wp_sum += (double)gpu_proj[l];
                }
                const double mean_wp = (gpu_wp_sum + cpu_wp_sum) / (double)n_proj;
                const double dist = (p_exp == 2u)
                                        ? sqrt(mean_wp > 0.0 ? mean_wp : 0.0)
                                        : mean_wp;
                if (dist_out != NULL) *dist_out = dist;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->distance = dist;
                    info->gpu_ns = gpu_ns;
                }
                const double gw = (double)g_l * ((double)n + (double)m);
                const double cw =
                    (double)(n_proj - g_l) * ((double)n + (double)m);
                hetero_record(ctx, OT_OP_SLICED_W, key, gw, cw, t_commit, cb,
                              t1_cpu - t0_cpu, t_join - t0_cpu, cal_wait,
                              gpu_early);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        pthread_mutex_unlock(&ctx->lock);
    }

    // Pure GPU Sliced Wasserstein-p
    pthread_mutex_lock(&ctx->lock);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_sw_core(ctx, cb, ctx->sync_scratch, n, m, d, 0u, n_proj, n_proj,
                        xb, 0u, yb, 0u, ab, 0u, bb, 0u, thb, 0u, pb, 0u, nil,
                        0u, 1, p_exp, seed, flags);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    double gpu_ns = 0.0;
    st = commit_and_wait_locked(ctx, cb, info != NULL,
                                info != NULL ? &gpu_ns : NULL);
    if (st == BM_OK) {
        const float d_val =
            *(const float *)ctx->sync_scratch->_sh[OSC_SH_STATE].contents;
        if (dist_out != NULL) *dist_out = (double)d_val;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->distance = (double)d_val;
            info->gpu_ns = gpu_ns;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_ot_auction_f32(bm_gpu_ot *ctx, uint32_t n, void *c_buf,
                                void *assign_buf,
                                const bm_ot_auction_params *params,
                                bm_ot_auction_info *info)
{
    bm_status st = bm_ot_auction_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || n == 0u) return BM_ERR_ARG;

    id<MTLBuffer> cm = (__bridge id<MTLBuffer>)c_buf;
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)assign_buf;

    size_t c_bytes = 0u;
    if (mul_sz_ovf(n, n, &c_bytes) || mul_sz_ovf(c_bytes, 4u, &c_bytes)) {
        return BM_ERR_RANGE;
    }
    const size_t n4 = (size_t)n * 4u;
    if (!check_buf_range(cm, ctx->dev, 0u, c_bytes, 4u) ||
        !check_buf_range(ab, ctx->dev, 0u, n4, 4u) || cm == ab) {
        return BM_ERR_ARG;
    }

    const int any_priv = is_private_buf(cm) || is_private_buf(ab);
    if ((ctx->mode == BM_OT_CPU || ctx->mode == BM_OT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    // Auction uses global price coupling across columns; AUTO routes small
    // L2-resident matrices to CPU (Gauss-Seidel) and large matrices (or any
    // private buffer, including n == 1!) to GPU indirect-queue Jacobi Auction.
    const bm_ot_mode eff =
        resolve_mode(ctx->mode, any_priv, (uint64_t)n, 512ull, UINT64_MAX);

    if (eff == BM_OT_CPU) {
        return bm_cpu_ot_auction_f32(n, (const float *)cm.contents,
                                     (uint32_t *)ab.contents, params, info);
    }

    // Explicit BM_OT_HETERO on Auction: run CPU Gauss-Seidel on tiny n < 256,
    // otherwise GPU indirect-queue Auction (both validated non-private above).
    if (eff == BM_OT_HETERO && n < 256u) {
        return bm_cpu_ot_auction_f32(n, (const float *)cm.contents,
                                     (uint32_t *)ab.contents, params, info);
    }

    pthread_mutex_lock(&ctx->lock);
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 20000u;
    double gpu_ns_tot = 0.0;
    uint32_t sweeps_sent = 0u;
    int first = 1;

    for (;;) {
        uint32_t rem = (max_iters > sweeps_sent) ? (max_iters - sweeps_sent) : 0u;
        uint32_t batch = rem < OT_AUC_SWEEPS_PER_CB ? rem : OT_AUC_SWEEPS_PER_CB;
        if (batch == 0u && !first) break;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_auction_prep_and_sweeps(ctx, cb, ctx->sync_scratch, n, cm,
                                            0u, ab, 0u, nil, 0u, first, batch,
                                            0, params);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        first = 0;
        sweeps_sent += batch;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns_tot : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const gpu_ot_auc_state *hst =
            (const gpu_ot_auc_state *)ctx->sync_scratch->_sh[OSC_SH_STATE]
                .contents;
        if (hst->bad_input != 0u) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_NONFINITE;
        }
        if (hst->done != 0u || sweeps_sent >= max_iters) {
            break;
        }
    }

    // Finalize (guarantee valid bijection if max_iters hit, and compute exact
    // total cost when info != NULL).
    const gpu_ot_auc_state *hst0 =
        (const gpu_ot_auc_state *)ctx->sync_scratch->_sh[OSC_SH_STATE].contents;
    if (info != NULL || hst0->converged == 0u) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_auction_prep_and_sweeps(ctx, cb, ctx->sync_scratch, n, cm,
                                            0u, ab, 0u, nil, 0u, 0, 0u, 1,
                                            params);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns_tot : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
    }

    if (info != NULL) {
        const gpu_ot_auc_state *hst =
            (const gpu_ot_auc_state *)ctx->sync_scratch->_sh[OSC_SH_STATE]
                .contents;
        memset(info, 0, sizeof *info);
        info->iters = hst->iters_done;
        info->eps_stages = hst->eps_stages;
        info->converged = hst->converged != 0u ? 1 : 0;
        info->total_cost =
            (double)hst->total_cost_hi + (double)hst->total_cost_lo;
        info->final_eps = (double)hst->eps;
        info->gpu_ns = gpu_ns_tot;
    }

    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}
