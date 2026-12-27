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

#include <baremetal/semi.h>
#include <baremetal/timing.h>

#define SEMI_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_semi.c
SEMI_HIDDEN uint32_t bm_semi_pcores(void);
SEMI_HIDDEN bm_status bm_semi_cpu_sp_range(
    const float *v0_in, const float *doping_in, const float *bc_psi_in,
    float *eigvals_out, float *eigvecs_out, float *psi_out, float *density_out,
    float *subband_n_out, float *res_out, const bm_semi_sp_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, uint32_t *iters_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
SEMI_HIDDEN bm_status bm_semi_cpu_negf_range(
    const float *u_in, const float *e_grid, const float *e_weights,
    const float *mu_lr, float *trans_out, float *ldos_out, float *density_out,
    float *current_out, const bm_semi_negf_params *params, uint32_t b0,
    uint32_t b1, double *tot_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
SEMI_HIDDEN bm_status bm_semi_cpu_emc_range(
    const float *pos_in, const float *k_in, const float *field_tab,
    float *pos_out, float *k_out, float *vel_out, float *energy_out,
    uint32_t *scatter_out, const bm_semi_emc_params *params, uint32_t p0,
    uint32_t p1, double *e_sum_out, double *vx_sum_out, uint64_t *scat_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out);

#define SEMI_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SEMI_POOL_KEEP 8u
#define SEMI_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define SEMI_SUM_BYTES ((size_t)BM_SEMI_SUMMARY_WORDS * sizeof(uint32_t))
#define SEMI_ST_NONFINITE 1u
#define SEMI_ST_RANGE 2u

#define SEMI_HETERO_CAL_CALLS 3u
#define SEMI_HETERO_WINDOW 64u
#define SEMI_HETERO_ALONE_TICK 32u
#define SEMI_HETERO_MIN_FRAC 0.05
#define SEMI_HETERO_MAX_FRAC 0.97
#define SEMI_HETERO_HYSTERESIS 0.02
#define SEMI_HETERO_RATE_ALPHA 0.50
#define SEMI_HETERO_SNAP_RATIO 1.25
#define SEMI_HETERO_OH_CAP_NS 80000ull

#define SEMI_PI 3.14159265358979323846264338327950288
#define SEMI_TWO_PI 6.28318530717958647692528676655900577
#define SEMI_SQRT_2PI 2.50662827463100050241576528481104525
#define SEMI_Q_E 1.602176634e-19
#define SEMI_KB_EV 8.617333262145179e-5
#define SEMI_EPS0_CM 8.8541878128e-14
#define SEMI_HBAR_EV_FS 0.6582119569509066
#define SEMI_HBAR2_OVER_2M0_NM2 0.03809982120877613
#define SEMI_Q2_OVER_H_EV 3.874045864931825e-5
#define SEMI_DOS2D_CM2_EV 4.177316025702375e14

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_semi_mode m)
{
    return m >= BM_SEMI_AUTO && m <= BM_SEMI_HETERO;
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

typedef struct semi_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} semi_mtl_range;

static inline int mtl_ranges_overlap(semi_mtl_range a, semi_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const semi_mtl_range *outs, size_t n_outs,
                              const semi_mtl_range *ins, size_t n_ins)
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
    if ((f & SEMI_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & SEMI_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

static inline uint32_t log2_exact_u32(uint32_t x)
{
    uint32_t r = 0u;
    while ((x >> r) > 1u) r++;
    return r;
}

// ---------------------------------------------------------------------------
// Shared Host/Device Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct SemiStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t pad0;
    float total_val;
    float aux_val;
    float ssq_sc;
    float ssq_ss;
    float peak_val;
    float pad1;
    uint32_t pad2;
    uint32_t pad3;
} SemiStatHost;

typedef struct SemiDdP {
    uint32_t nx, ny, color, const_mob;
    uint32_t mask, n_gummel, pad0, pad1;
    // mask bits: 1=psi_init, 2=n_init, 4=p_init, 8=eps_r, 16=bc_mask,
    //            32=jn_out, 64=jp_out, 128=term_j_out
    float wx, wy, kappa_p, omega_p;
    float omega_c, damp_max, vt, n_scale;
    float ni_n, ni2_n, v_left, v_right;
    float cen_x, cen_y, cep_x, cep_y;
    float tau_n, tau_p, ca_n, ca_p;
    float r_scale_n, r_scale_p, jn_fx, jn_fy;
    float jp_fx, jp_fy, dy, pad2;
} SemiDdP;

typedef struct SemiSpP {
    uint32_t b_start, b_end, nz, K;
    uint32_t n_iters, mask, pad0, pad1;
    // mask bits: 1=has_dop, 2=has_bc, 4=has_subn, 8=has_res
    float t0, inv_t0, kbt, ef;
    float alpha, tol, n2d_pref, dz_cm;
    float pois_c, pois_c_lo, t0_lo, inv_t0_lo;
    float kbt_lo, n2d_pref_lo, dz_cm_lo, pad2;
} SemiSpP;

typedef struct SemiNegfP {
    uint32_t b_start, b_end, ne, nz;
    uint32_t mask, pad0, pad1, pad2;
    // mask bits: 1=has_weights, 2=has_ldos
    float inv_t0, inv_kbt, eta_t, i_pref;
    float n_pref, ldos_pref, pad3, pad4;
} SemiNegfP;

typedef struct SemiDiffP {
    uint32_t nx, ny, nz, n_implants;
    uint32_t bc_mode, n_steps, mask, pad0;
    float dx, dy, dz, rx;
    float ry, rz, d0, beta;
    float gamma, ni, seg_fac, seg_eq;
    float c_surf, dvol, pad1, pad2;
} SemiDiffP;

typedef struct SemiEmcP {
    uint32_t p_start, p_end, n_steps, n_field_bins;
    uint32_t seed_lo, seed_hi, mask, pad0;
    // mask bits: 1=has_vel, 2=has_en, 4=has_scat
    float dt_fs, alpha, g0, ck;
    float vel_pref, dk_pref, ex_u, ey_u;
    float ez_u, flen, c_ac_t, cop1_a;
    float cop1_e, hw1, cop2_a, cop2_e;
    float hw2, c_imp, beta2, pad1;
} SemiEmcP;

typedef struct SemiLithoP {
    uint32_t N, K, step_idx, n_steps;
    uint32_t rows_per_tg, tw_off, mask, batch;
    // mask bits: 1=unclamped, 2=has_grad, 4=has_loss
    float alpha, thresh, eta, lam;
    float inv_n2, pad0, pad1, pad2;
} SemiLithoP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Utilities, df2 Arithmetic, Summary & Pillar 1 (2D DD)
// ---------------------------------------------------------------------------

static NSString *semi_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define ST_NONFINITE 1u\n"
        "#define ST_RANGE 2u\n"
        "\n"
        "struct SemiStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint pad0;\n"
        "    float total_val;\n"
        "    float aux_val;\n"
        "    float ssq_sc;\n"
        "    float ssq_ss;\n"
        "    float peak_val;\n"
        "    float pad1;\n"
        "    uint pad2;\n"
        "    uint pad3;\n"
        "};\n"
        "\n"
        "static inline void set_st(device SemiStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline void max_it(device SemiStat *st, uint v) {\n"
        "    atomic_fetch_max_explicit(&st->max_iters, v, memory_order_relaxed);\n"
        "}\n"
        "static inline bool st_failed(device SemiStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (ST_NONFINITE | ST_RANGE)) != 0u;\n"
        "}\n"
        "\n"
        "// Double-float (df2) arithmetic (48-bit significand under MTLMathModeSafe)\n"
        "struct df2 { float hi; float lo; };\n"
        "static inline df2 df_make(float a) { return df2{a, 0.0f}; }\n"
        "static inline df2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return df2{s, e};\n"
        "}\n"
        "static inline df2 df_quick_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float e = b - (s - a);\n"
        "    return df2{s, e};\n"
        "}\n"
        "static inline df2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return df2{p, e};\n"
        "}\n"
        "static inline df2 df_add(df2 a, df2 b) {\n"
        "    df2 s = df_two_sum(a.hi, b.hi);\n"
        "    df2 t = df_two_sum(a.lo, b.lo);\n"
        "    s.lo += t.hi;\n"
        "    s = df_quick_two_sum(s.hi, s.lo);\n"
        "    s.lo += t.lo;\n"
        "    return df_quick_two_sum(s.hi, s.lo);\n"
        "}\n"
        "static inline df2 df_sub(df2 a, df2 b) {\n"
        "    return df_add(a, df2{-b.hi, -b.lo});\n"
        "}\n"
        "static inline df2 df_mul(df2 a, df2 b) {\n"
        "    df2 p = df_two_prod(a.hi, b.hi);\n"
        "    p.lo = fma(a.hi, b.lo, fma(a.lo, b.hi, p.lo));\n"
        "    return df_quick_two_sum(p.hi, p.lo);\n"
        "}\n"
        "static inline df2 df_mul_f(df2 a, float b) {\n"
        "    df2 p = df_two_prod(a.hi, b);\n"
        "    p.lo = fma(a.lo, b, p.lo);\n"
        "    return df_quick_two_sum(p.hi, p.lo);\n"
        "}\n"
        "static inline df2 df_div(df2 a, df2 b) {\n"
        "    float q1 = a.hi / b.hi;\n"
        "    df2 r = df_sub(a, df_mul_f(b, q1));\n"
        "    float q2 = r.hi / b.hi;\n"
        "    r = df_sub(r, df_mul_f(b, q2));\n"
        "    float q3 = r.hi / b.hi;\n"
        "    df2 q = df_quick_two_sum(q1, q2);\n"
        "    return df_add(q, df_make(q3));\n"
        "}\n"
        "static inline df2 df_sqrt(df2 a) {\n"
        "    if (!(a.hi > 0.0f)) return df2{0.0f, 0.0f};\n"
        "    float x = sqrt(a.hi);\n"
        "    df2 x2 = df_two_prod(x, x);\n"
        "    float dx = ((a.hi - x2.hi) + (a.lo - x2.lo)) / (2.0f * x);\n"
        "    return df_quick_two_sum(x, dx);\n"
        "}\n"
        "\n"
        "static inline float2 ssq_add(float2 acc, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return acc;\n"
        "    if (acc.x == 0.0f) return float2(ax, 1.0f);\n"
        "    if (ax > acc.x) {\n"
        "        float r = acc.x / ax;\n"
        "        return float2(ax, fma(acc.y, r * r, 1.0f));\n"
        "    }\n"
        "    float r = ax / acc.x;\n"
        "    return float2(acc.x, fma(r, r, acc.y));\n"
        "}\n"
        "static inline float2 ssq_merge(float2 a, float2 b) {\n"
        "    if (b.x == 0.0f) return a;\n"
        "    if (a.x == 0.0f) return b;\n"
        "    if (b.x > a.x) {\n"
        "        float r = a.x / b.x;\n"
        "        return float2(b.x, fma(a.y, r * r, b.y));\n"
        "    }\n"
        "    float r = b.x / a.x;\n"
        "    return float2(a.x, fma(b.y, r * r, a.y));\n"
        "}\n"
        "\n"
        "kernel void semi_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                          constant uint &n [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint gs [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < n; i += gs) dst[i] = 0u;\n"
        "}\n"
        "\n"
        "// Summary kernel: checks st->status_flags FIRST (NONFINITE > RANGE).\n"
        "kernel void semi_summary_f32(device const float *vals [[buffer(0)]],\n"
        "                             device SemiStat *st [[buffer(1)]],\n"
        "                             device uint *sum_out [[buffer(2)]],\n"
        "                             constant uint4 &cfg [[buffer(3)]],\n"
        "                             uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_ssq[256];\n"
        "    threadgroup float s_pk[256];\n"
        "    threadgroup uint s_nf[256];\n"
        "    uint start = cfg.x, cnt = cfg.y, stride = cfg.z, write_sum = cfg.w;\n"
        "    uint flags = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    if ((flags & (ST_NONFINITE | ST_RANGE)) != 0u) {\n"
        "        if (tid == 0u) {\n"
        "            st->ssq_sc = 0.0f; st->ssq_ss = 0.0f; st->peak_val = 0.0f;\n"
        "            if (write_sum != 0u) {\n"
        "                float code = ((flags & ST_NONFINITE) != 0u) ? 1.0f : 2.0f;\n"
        "                sum_out[0] = as_type<uint>(0.0f);\n"
        "                sum_out[1] = as_type<uint>(0.0f);\n"
        "                sum_out[2] = as_type<uint>(0.0f);\n"
        "                sum_out[3] = as_type<uint>(code);\n"
        "                sum_out[4] = cnt;\n"
        "                sum_out[5] = flags;\n"
        "                sum_out[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "                sum_out[7] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float2 acc = float2(0.0f);\n"
        "    float pk = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < cnt; i += 256u) {\n"
        "        float v = vals[ulong(start + i) * ulong(stride)];\n"
        "        if (!isfinite(v)) { nf = 1u; } else {\n"
        "            float av = fabs(v);\n"
        "            if (av > pk) pk = av;\n"
        "            acc = ssq_add(acc, v);\n"
        "        }\n"
        "    }\n"
        "    s_ssq[tid] = acc; s_pk[tid] = pk; s_nf[tid] = nf;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_ssq[tid] = ssq_merge(s_ssq[tid], s_ssq[tid + off]);\n"
        "            if (s_pk[tid + off] > s_pk[tid]) s_pk[tid] = s_pk[tid + off];\n"
        "            s_nf[tid] |= s_nf[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (s_nf[0] != 0u) {\n"
        "            set_st(st, ST_NONFINITE);\n"
        "            flags |= ST_NONFINITE;\n"
        "        }\n"
        "        st->ssq_sc = s_ssq[0].x;\n"
        "        st->ssq_ss = s_ssq[0].y;\n"
        "        st->peak_val = s_pk[0];\n"
        "        if (write_sum != 0u) {\n"
        "            float code = ((flags & ST_NONFINITE) != 0u) ? 1.0f : 0.0f;\n"
        "            float rms = (cnt > 0u && s_ssq[0].x > 0.0f && code == 0.0f)\n"
        "                            ? (s_ssq[0].x * sqrt(s_ssq[0].y / float(cnt)))\n"
        "                            : 0.0f;\n"
        "            sum_out[0] = as_type<uint>(code == 0.0f ? st->total_val : 0.0f);\n"
        "            sum_out[1] = as_type<uint>(rms);\n"
        "            sum_out[2] = as_type<uint>(code == 0.0f ? s_pk[0] : 0.0f);\n"
        "            sum_out[3] = as_type<uint>(code);\n"
        "            sum_out[4] = cnt;\n"
        "            sum_out[5] = flags;\n"
        "            sum_out[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "            sum_out[7] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 1: 2D Scharfetter-Gummel Nonlinear Drift-Diffusion\n"
        "// -------------------------------------------------------------------\n"
        "struct SemiDdP {\n"
        "    uint nx, ny, color, const_mob;\n"
        "    uint mask, n_gummel, pad0, pad1;\n"
        "    float wx, wy, kappa_p, omega_p;\n"
        "    float omega_c, damp_max, vt, n_scale;\n"
        "    float ni_n, ni2_n, v_left, v_right;\n"
        "    float cen_x, cen_y, cep_x, cep_y;\n"
        "    float tau_n, tau_p, ca_n, ca_p;\n"
        "    float r_scale_n, r_scale_p, jn_fx, jn_fy;\n"
        "    float jp_fx, jp_fy, dy, pad2;\n"
        "};\n"
        "\n"
        "static inline float gpu_expm1(float x) {\n"
        "    if (fabs(x) < 1.0e-3f) {\n"
        "        return x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f))));\n"
        "    }\n"
        "    return exp(x) - 1.0f;\n"
        "}\n"
        "static inline float gpu_bernoulli(float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax < 1.0e-3f) {\n"
        "        float x2 = x * x;\n"
        "        return 1.0f - 0.5f * x + x2 * (1.0f / 12.0f - x2 * (1.0f / 720.0f));\n"
        "    }\n"
        "    if (x > 80.0f) return 0.0f;\n"
        "    if (x < -80.0f) return -x;\n"
        "    return x / gpu_expm1(x);\n"
        "}\n"
        "static inline float gpu_mob_n(float dpsi, float cen_h, uint const_mob) {\n"
        "    if (const_mob != 0u) return 1.0f;\n"
        "    float s = fabs(dpsi) * cen_h;\n"
        "    if (s > 1.0e18f) return 1.0f / s;\n"
        "    return 1.0f / sqrt(fma(s, s, 1.0f));\n"
        "}\n"
        "static inline float gpu_mob_p(float dpsi, float cep_h, uint const_mob) {\n"
        "    if (const_mob != 0u) return 1.0f;\n"
        "    return 1.0f / (1.0f + fabs(dpsi) * cep_h);\n"
        "}\n"
        "static inline float gpu_hypot2(float a, float b) {\n"
        "    float aa = fabs(a), bb = fabs(b);\n"
        "    float m = aa > bb ? aa : bb;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float ra = aa / m, rb = bb / m;\n"
        "    return m * sqrt(fma(ra, ra, rb * rb));\n"
        "}\n"
        "static inline float gpu_asinh(float x) {\n"
        "    float ax = fabs(x);\n"
        "    float res;\n"
        "    if (ax > 1.0e18f) res = log(ax) + 0.69314718f;\n"
        "    else res = log(ax + sqrt(fma(ax, ax, 1.0f)));\n"
        "    return x < 0.0f ? -res : res;\n"
        "}\n"
        "\n"
        "kernel void semi_dd_val_init(\n"
        "    device const float *doping [[buffer(0)]],\n"
        "    device const float *psi_in [[buffer(1)]],\n"
        "    device const float *n_in [[buffer(2)]],\n"
        "    device const float *p_in [[buffer(3)]],\n"
        "    device const float *eps_r [[buffer(4)]],\n"
        "    device const uint *bc_mask [[buffer(5)]],\n"
        "    device const float *bc_volt [[buffer(6)]],\n"
        "    device float *psi_out [[buffer(7)]],\n"
        "    device float *n_out [[buffer(8)]],\n"
        "    device float *p_out [[buffer(9)]],\n"
        "    device SemiStat *st [[buffer(10)]],\n"
        "    constant SemiDdP &p [[buffer(11)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint cells = p.nx * p.ny;\n"
        "    uint loc = 0u;\n"
        "    for (uint id = gid; id < cells; id += gsz) {\n"
        "        float dop = doping[id];\n"
        "        if (!isfinite(dop)) loc |= ST_NONFINITE;\n"
        "        float pi_v = 0.0f, ni_v = 1.0f, pri_v = 1.0f, bv = 0.0f;\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            pi_v = psi_in[id];\n"
        "            if (!isfinite(pi_v)) loc |= ST_NONFINITE;\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            ni_v = n_in[id];\n"
        "            if (!isfinite(ni_v)) loc |= ST_NONFINITE;\n"
        "            else if (!(ni_v > 0.0f)) loc |= ST_RANGE;\n"
        "        }\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            pri_v = p_in[id];\n"
        "            if (!isfinite(pri_v)) loc |= ST_NONFINITE;\n"
        "            else if (!(pri_v > 0.0f)) loc |= ST_RANGE;\n"
        "        }\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            float er = eps_r[id];\n"
        "            if (!isfinite(er)) loc |= ST_NONFINITE;\n"
        "            else if (!(er > 0.0f)) loc |= ST_RANGE;\n"
        "        }\n"
        "        uint bc = 0u;\n"
        "        uint x = id % p.nx;\n"
        "        if ((p.mask & 16u) != 0u) {\n"
        "            bc = bc_mask[id];\n"
        "            bv = bc_volt[id];\n"
        "            if (!isfinite(bv)) loc |= ST_NONFINITE;\n"
        "            if (bc > 2u) loc |= ST_RANGE;\n"
        "        } else {\n"
        "            bc = (x == 0u || x + 1u == p.nx) ? 1u : 0u;\n"
        "            if (x == 0u) bv = p.v_left;\n"
        "            else if (x + 1u == p.nx) bv = p.v_right;\n"
        "            else {\n"
        "                float frac = float(x) / float(p.nx - 1u);\n"
        "                bv = fma(frac, p.v_right - p.v_left, p.v_left);\n"
        "            }\n"
        "        }\n"
        "        if (loc != 0u) continue;\n"
        "        float dop_n = dop / p.n_scale;\n"
        "        float two_ni = 2.0f * p.ni_n;\n"
        "        float s = gpu_hypot2(dop_n, two_ni);\n"
        "        float neq, peq;\n"
        "        if (dop_n >= 0.0f) {\n"
        "            neq = 0.5f * (dop_n + s);\n"
        "            peq = p.ni2_n / neq;\n"
        "        } else {\n"
        "            peq = 0.5f * (-dop_n + s);\n"
        "            neq = p.ni2_n / peq;\n"
        "        }\n"
        "        float pbi = gpu_asinh(dop_n / two_ni);\n"
        "        if (bc == 1u) {\n"
        "            psi_out[id] = pbi + bv / p.vt;\n"
        "            n_out[id] = neq;\n"
        "            p_out[id] = peq;\n"
        "        } else if (bc == 2u) {\n"
        "            psi_out[id] = bv / p.vt;\n"
        "            n_out[id] = ((p.mask & 2u) != 0u) ? (ni_v / p.n_scale) : neq;\n"
        "            p_out[id] = ((p.mask & 4u) != 0u) ? (pri_v / p.n_scale) : peq;\n"
        "        } else {\n"
        "            psi_out[id] = ((p.mask & 1u) != 0u) ? (pi_v / p.vt) : (pbi + bv / p.vt);\n"
        "            n_out[id] = ((p.mask & 2u) != 0u) ? (ni_v / p.n_scale) : neq;\n"
        "            p_out[id] = ((p.mask & 4u) != 0u) ? (pri_v / p.n_scale) : peq;\n"
        "        }\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "kernel void semi_dd_poisson_rb(\n"
        "    device const float *doping [[buffer(0)]],\n"
        "    device const float *eps_r [[buffer(1)]],\n"
        "    device const uint *bc_mask [[buffer(2)]],\n"
        "    device float *psi [[buffer(3)]],\n"
        "    device float *n_arr [[buffer(4)]],\n"
        "    device float *p_arr [[buffer(5)]],\n"
        "    device SemiStat *st [[buffer(6)]],\n"
        "    constant SemiDdP &p [[buffer(7)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint y = gid.y;\n"
        "    if (y >= p.ny) return;\n"
        "    uint x = (gid.x << 1u) + (((y & 1u) == p.color) ? 0u : 1u);\n"
        "    if (x >= p.nx) return;\n"
        "    uint id = y * p.nx + x;\n"
        "    uint bc = ((p.mask & 16u) != 0u) ? bc_mask[id]\n"
        "                                     : ((x == 0u || x + 1u == p.nx) ? 1u : 0u);\n"
        "    if (bc != 0u) return;\n"
        "    float pc = psi[id], nc = n_arr[id], p_c = p_arr[id];\n"
        "    bool has_e = (p.mask & 8u) != 0u;\n"
        "    float ec = has_e ? eps_r[id] : 1.0f;\n"
        "    float lap = 0.0f, wsum = 0.0f;\n"
        "    if (x > 0u) {\n"
        "        float w = p.wx * (has_e ? 0.5f * (ec + eps_r[id - 1u]) : 1.0f);\n"
        "        lap = fma(w, psi[id - 1u] - pc, lap); wsum += w;\n"
        "    }\n"
        "    if (x + 1u < p.nx) {\n"
        "        float w = p.wx * (has_e ? 0.5f * (ec + eps_r[id + 1u]) : 1.0f);\n"
        "        lap = fma(w, psi[id + 1u] - pc, lap); wsum += w;\n"
        "    }\n"
        "    if (y > 0u) {\n"
        "        float w = p.wy * (has_e ? 0.5f * (ec + eps_r[id - p.nx]) : 1.0f);\n"
        "        lap = fma(w, psi[id - p.nx] - pc, lap); wsum += w;\n"
        "    }\n"
        "    if (y + 1u < p.ny) {\n"
        "        float w = p.wy * (has_e ? 0.5f * (ec + eps_r[id + p.nx]) : 1.0f);\n"
        "        lap = fma(w, psi[id + p.nx] - pc, lap); wsum += w;\n"
        "    }\n"
        "    float dop_n = doping[id] / p.n_scale;\n"
        "    float res = fma(p.kappa_p, p_c - nc + dop_n, lap);\n"
        "    float diag = fma(p.kappa_p, nc + p_c, wsum);\n"
        "    if (!isfinite(res) || !isfinite(diag) || !(diag > 0.0f)) {\n"
        "        set_st(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float dpsi = p.omega_p * (res / diag);\n"
        "    if (!isfinite(dpsi)) { set_st(st, ST_NONFINITE); return; }\n"
        "    dpsi = clamp(dpsi, -p.damp_max, p.damp_max);\n"
        "    float nn = nc * exp(dpsi);\n"
        "    float pp = p_c * exp(-dpsi);\n"
        "    if (!isfinite(nn) || !isfinite(pp)) { set_st(st, ST_NONFINITE); return; }\n"
        "    psi[id] = pc + dpsi;\n"
        "    n_arr[id] = nn > 1.0e-30f ? nn : 1.0e-30f;\n"
        "    p_arr[id] = pp > 1.0e-30f ? pp : 1.0e-30f;\n"
        "}\n"
        "\n"
        "kernel void semi_dd_cont_rb(\n"
        "    device const uint *bc_mask [[buffer(0)]],\n"
        "    device const float *psi [[buffer(1)]],\n"
        "    device float *n_arr [[buffer(2)]],\n"
        "    device float *p_arr [[buffer(3)]],\n"
        "    device SemiStat *st [[buffer(4)]],\n"
        "    constant SemiDdP &p [[buffer(5)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint y = gid.y;\n"
        "    if (y >= p.ny) return;\n"
        "    uint x = (gid.x << 1u) + (((y & 1u) == p.color) ? 0u : 1u);\n"
        "    if (x >= p.nx) return;\n"
        "    uint id = y * p.nx + x;\n"
        "    uint bc = ((p.mask & 16u) != 0u) ? bc_mask[id]\n"
        "                                     : ((x == 0u || x + 1u == p.nx) ? 1u : 0u);\n"
        "    if (bc == 1u) return;\n"
        "    float pc = psi[id], nc = n_arr[id], p_c = p_arr[id];\n"
        "    float num_n = 0.0f, den_n = 0.0f, num_p = 0.0f, den_p = 0.0f;\n"
        "    if (x > 0u) {\n"
        "        uint nb = id - 1u;\n"
        "        float d = psi[nb] - pc;\n"
        "        float bp = gpu_bernoulli(d), bm = gpu_bernoulli(-d);\n"
        "        float gn = p.wx * gpu_mob_n(d, p.cen_x, p.const_mob);\n"
        "        float gp = p.wx * gpu_mob_p(d, p.cep_x, p.const_mob);\n"
        "        num_n = fma(gn * bp, n_arr[nb], num_n); den_n = fma(gn, bm, den_n);\n"
        "        num_p = fma(gp * bm, p_arr[nb], num_p); den_p = fma(gp, bp, den_p);\n"
        "    }\n"
        "    if (x + 1u < p.nx) {\n"
        "        uint nb = id + 1u;\n"
        "        float d = psi[nb] - pc;\n"
        "        float bp = gpu_bernoulli(d), bm = gpu_bernoulli(-d);\n"
        "        float gn = p.wx * gpu_mob_n(d, p.cen_x, p.const_mob);\n"
        "        float gp = p.wx * gpu_mob_p(d, p.cep_x, p.const_mob);\n"
        "        num_n = fma(gn * bp, n_arr[nb], num_n); den_n = fma(gn, bm, den_n);\n"
        "        num_p = fma(gp * bm, p_arr[nb], num_p); den_p = fma(gp, bp, den_p);\n"
        "    }\n"
        "    if (y > 0u) {\n"
        "        uint nb = id - p.nx;\n"
        "        float d = psi[nb] - pc;\n"
        "        float bp = gpu_bernoulli(d), bm = gpu_bernoulli(-d);\n"
        "        float gn = p.wy * gpu_mob_n(d, p.cen_y, p.const_mob);\n"
        "        float gp = p.wy * gpu_mob_p(d, p.cep_y, p.const_mob);\n"
        "        num_n = fma(gn * bp, n_arr[nb], num_n); den_n = fma(gn, bm, den_n);\n"
        "        num_p = fma(gp * bm, p_arr[nb], num_p); den_p = fma(gp, bp, den_p);\n"
        "    }\n"
        "    if (y + 1u < p.ny) {\n"
        "        uint nb = id + p.nx;\n"
        "        float d = psi[nb] - pc;\n"
        "        float bp = gpu_bernoulli(d), bm = gpu_bernoulli(-d);\n"
        "        float gn = p.wy * gpu_mob_n(d, p.cen_y, p.const_mob);\n"
        "        float gp = p.wy * gpu_mob_p(d, p.cep_y, p.const_mob);\n"
        "        num_n = fma(gn * bp, n_arr[nb], num_n); den_n = fma(gn, bm, den_n);\n"
        "        num_p = fma(gp * bm, p_arr[nb], num_p); den_p = fma(gp, bp, den_p);\n"
        "    }\n"
        "    float r_rate = fma(p.ca_n, nc, p.ca_p * p_c);\n"
        "    if (p.tau_n > 0.0f || p.tau_p > 0.0f) {\n"
        "        float sden = fma(p.tau_p, nc + p.ni_n, p.tau_n * (p_c + p.ni_n));\n"
        "        if (sden > 0.0f) r_rate += 1.0f / sden;\n"
        "    }\n"
        "    num_n = fma(p.r_scale_n * r_rate, p.ni2_n, num_n);\n"
        "    den_n = fma(p.r_scale_n * r_rate, p_c, den_n);\n"
        "    num_p = fma(p.r_scale_p * r_rate, p.ni2_n, num_p);\n"
        "    den_p = fma(p.r_scale_p * r_rate, nc, den_p);\n"
        "    if (!isfinite(num_n) || !isfinite(den_n) || !(den_n > 0.0f) ||\n"
        "        !isfinite(num_p) || !isfinite(den_p) || !(den_p > 0.0f)) {\n"
        "        set_st(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float n_gs = num_n / den_n, p_gs = num_p / den_p;\n"
        "    float nn = fma(p.omega_c, n_gs, (1.0f - p.omega_c) * nc);\n"
        "    float pp = fma(p.omega_c, p_gs, (1.0f - p.omega_c) * p_c);\n"
        "    if (nn <= 0.0f) nn = n_gs;\n"
        "    if (pp <= 0.0f) pp = p_gs;\n"
        "    if (!isfinite(nn) || !isfinite(pp)) { set_st(st, ST_NONFINITE); return; }\n"
        "    n_arr[id] = nn > 1.0e-30f ? nn : 1.0e-30f;\n"
        "    p_arr[id] = pp > 1.0e-30f ? pp : 1.0e-30f;\n"
        "}\n"
        "\n"
        "kernel void semi_dd_currents(\n"
        "    device const float *psi [[buffer(0)]],\n"
        "    device const float *n_arr [[buffer(1)]],\n"
        "    device const float *p_arr [[buffer(2)]],\n"
        "    device float *jn_out [[buffer(3)]],\n"
        "    device float *jp_out [[buffer(4)]],\n"
        "    device SemiStat *st [[buffer(5)]],\n"
        "    constant SemiDdP &p [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint x = gid.x, y = gid.y;\n"
        "    if (x >= p.nx || y >= p.ny) return;\n"
        "    uint id = y * p.nx + x;\n"
        "    float pc = psi[id], nc = n_arr[id], p_c = p_arr[id];\n"
        "    float jnx = 0.0f, jny = 0.0f, jpx = 0.0f, jpy = 0.0f;\n"
        "    int cx = 0, cy = 0;\n"
        "    if (x + 1u < p.nx) {\n"
        "        float d = psi[id + 1u] - pc;\n"
        "        float bp = gpu_bernoulli(d), bm = gpu_bernoulli(-d);\n"
        "        jnx += p.jn_fx * gpu_mob_n(d, p.cen_x, p.const_mob) * (bp * n_arr[id + 1u] - bm * nc);\n"
        "        jpx -= p.jp_fx * gpu_mob_p(d, p.cep_x, p.const_mob) * (bm * p_arr[id + 1u] - bp * p_c);\n"
        "        cx++;\n"
        "    }\n"
        "    if (x > 0u) {\n"
        "        float d = pc - psi[id - 1u];\n"
        "        float bp = gpu_bernoulli(d), bm = gpu_bernoulli(-d);\n"
        "        jnx += p.jn_fx * gpu_mob_n(d, p.cen_x, p.const_mob) * (bp * nc - bm * n_arr[id - 1u]);\n"
        "        jpx -= p.jp_fx * gpu_mob_p(d, p.cep_x, p.const_mob) * (bm * p_c - bp * p_arr[id - 1u]);\n"
        "        cx++;\n"
        "    }\n"
        "    if (cx == 2) { jnx *= 0.5f; jpx *= 0.5f; }\n"
        "    if (y + 1u < p.ny) {\n"
        "        float d = psi[id + p.nx] - pc;\n"
        "        float bp = gpu_bernoulli(d), bm = gpu_bernoulli(-d);\n"
        "        jny += p.jn_fy * gpu_mob_n(d, p.cen_y, p.const_mob) * (bp * n_arr[id + p.nx] - bm * nc);\n"
        "        jpy -= p.jp_fy * gpu_mob_p(d, p.cep_y, p.const_mob) * (bm * p_arr[id + p.nx] - bp * p_c);\n"
        "        cy++;\n"
        "    }\n"
        "    if (y > 0u) {\n"
        "        float d = pc - psi[id - p.nx];\n"
        "        float bp = gpu_bernoulli(d), bm = gpu_bernoulli(-d);\n"
        "        jny += p.jn_fy * gpu_mob_n(d, p.cen_y, p.const_mob) * (bp * nc - bm * n_arr[id - p.nx]);\n"
        "        jpy -= p.jp_fy * gpu_mob_p(d, p.cep_y, p.const_mob) * (bm * p_c - bp * p_arr[id - p.nx]);\n"
        "        cy++;\n"
        "    }\n"
        "    if (cy == 2) { jny *= 0.5f; jpy *= 0.5f; }\n"
        "    if ((p.mask & 32u) != 0u) { jn_out[id * 2u] = jnx; jn_out[id * 2u + 1u] = jny; }\n"
        "    if ((p.mask & 64u) != 0u) { jp_out[id * 2u] = jpx; jp_out[id * 2u + 1u] = jpy; }\n"
        "}\n"
        "\n"
        "kernel void semi_dd_term_denorm(\n"
        "    device float *psi [[buffer(0)]],\n"
        "    device float *n_arr [[buffer(1)]],\n"
        "    device float *p_arr [[buffer(2)]],\n"
        "    device float *term_j [[buffer(3)]],\n"
        "    device SemiStat *st [[buffer(4)]],\n"
        "    constant SemiDdP &p [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    threadgroup float sl[256], sr[256];\n"
        "    float jl = 0.0f, jr = 0.0f;\n"
        "    for (uint y = tid; y < p.ny; y += 256u) {\n"
        "        uint id0 = y * p.nx;\n"
        "        float d0 = psi[id0 + 1u] - psi[id0];\n"
        "        float bp0 = gpu_bernoulli(d0), bm0 = gpu_bernoulli(-d0);\n"
        "        float fn0 = p.jn_fx * gpu_mob_n(d0, p.cen_x, p.const_mob) * (bp0 * n_arr[id0 + 1u] - bm0 * n_arr[id0]);\n"
        "        float fp0 = -p.jp_fx * gpu_mob_p(d0, p.cep_x, p.const_mob) * (bm0 * p_arr[id0 + 1u] - bp0 * p_arr[id0]);\n"
        "        jl += (fn0 + fp0) * p.dy;\n"
        "        uint id1 = id0 + (p.nx - 1u);\n"
        "        float d1 = psi[id1] - psi[id1 - 1u];\n"
        "        float bp1 = gpu_bernoulli(d1), bm1 = gpu_bernoulli(-d1);\n"
        "        float fn1 = p.jn_fx * gpu_mob_n(d1, p.cen_x, p.const_mob) * (bp1 * n_arr[id1] - bm1 * n_arr[id1 - 1u]);\n"
        "        float fp1 = -p.jp_fx * gpu_mob_p(d1, p.cep_x, p.const_mob) * (bm1 * p_arr[id1] - bp1 * p_arr[id1 - 1u]);\n"
        "        jr += (fn1 + fp1) * p.dy;\n"
        "    }\n"
        "    sl[tid] = jl; sr[tid] = jr;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) { sl[tid] += sl[tid + off]; sr[tid] += sr[tid + off]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (!isfinite(sl[0]) || !isfinite(sr[0])) set_st(st, ST_NONFINITE);\n"
        "        st->aux_val = sl[0];\n"
        "        st->total_val = sr[0];\n"
        "        max_it(st, p.n_gummel);\n"
        "        if ((p.mask & 128u) != 0u) {\n"
        "            term_j[0] = sl[0];\n"
        "            term_j[1] = sr[0];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void semi_dd_scale_out(\n"
        "    device float *psi [[buffer(0)]],\n"
        "    device float *n_arr [[buffer(1)]],\n"
        "    device float *p_arr [[buffer(2)]],\n"
        "    device SemiStat *st [[buffer(3)]],\n"
        "    constant SemiDdP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint cells = p.nx * p.ny;\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < cells; i += gsz) {\n"
        "        float pv = psi[i] * p.vt;\n"
        "        float nv = n_arr[i] * p.n_scale;\n"
        "        float pp = p_arr[i] * p.n_scale;\n"
        "        if (!isfinite(pv) || !isfinite(nv) || !isfinite(pp)) bad = true;\n"
        "        psi[i] = pv; n_arr[i] = nv; p_arr[i] = pp;\n"
        "    }\n"
        "    if (bad) set_st(st, ST_NONFINITE);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 2 (1D Schrodinger-Poisson) & Pillar 3 (NEGF RGF)
// ---------------------------------------------------------------------------

static NSString *semi_metal_source_part2(void)
{
    static const char src[] =
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 2: Batched Self-Consistent 1D Schrodinger-Poisson\n"
        "// -------------------------------------------------------------------\n"
        "struct SemiSpP {\n"
        "    uint b_start, b_end, nz, K;\n"
        "    uint n_iters, mask, pad0, pad1;\n"
        "    float t0, inv_t0, kbt, ef;\n"
        "    float alpha, tol, n2d_pref, dz_cm;\n"
        "    float pois_c, pois_c_lo, t0_lo, inv_t0_lo;\n"
        "    float kbt_lo, n2d_pref_lo, dz_cm_lo, pad2;\n"
        "};\n"
        "\n"
        "kernel void semi_sp_val(\n"
        "    device const float *v0_in [[buffer(0)]],\n"
        "    device const float *dop_in [[buffer(1)]],\n"
        "    device const float *bc_in [[buffer(2)]],\n"
        "    device SemiStat *st [[buffer(3)]],\n"
        "    constant SemiSpP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    uint cnt = p.b_end - p.b_start;\n"
        "    uint ntot = cnt * p.nz;\n"
        "    uint base = p.b_start * p.nz;\n"
        "    for (uint i = gid; i < ntot; i += gsz) {\n"
        "        if (!isfinite(v0_in[ulong(base) + i])) loc |= ST_NONFINITE;\n"
        "        if ((p.mask & 1u) != 0u && !isfinite(dop_in[ulong(base) + i])) loc |= ST_NONFINITE;\n"
        "    }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        for (uint i = gid; i < cnt * 2u; i += gsz) {\n"
        "            if (!isfinite(bc_in[ulong(p.b_start) * 2u + i])) loc |= ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "static inline float gpu_softplus(float x) {\n"
        "    if (x > 35.0f) return x;\n"
        "    if (x < -35.0f) return exp(x);\n"
        "    if (x > 0.0f) return x + log(1.0f + exp(-x));\n"
        "    return log(1.0f + exp(x));\n"
        "}\n"
        "\n"
        "static inline uint sp_sturm_f32(threadgroup const float *dt, uint nz, float lam) {\n"
        "    uint cnt = 0u;\n"
        "    float q = dt[0] - lam;\n"
        "    if (q < 0.0f) cnt++;\n"
        "    for (uint j = 1u; j < nz; j++) {\n"
        "        if (fabs(q) < 1.0e-30f) q = (q < 0.0f) ? -1.0e-30f : 1.0e-30f;\n"
        "        q = (dt[j] - lam) - (1.0f / q);\n"
        "        if (q < 0.0f) cnt++;\n"
        "    }\n"
        "    return cnt;\n"
        "}\n"
        "\n"
        "static inline uint sp_sturm_df2(threadgroup const float *dt_hi,\n"
        "                                threadgroup const float *dt_lo, uint nz, df2 lam) {\n"
        "    uint cnt = 0u;\n"
        "    df2 q = df_sub(df2{dt_hi[0], dt_lo[0]}, lam);\n"
        "    if (q.hi < 0.0f) cnt++;\n"
        "    for (uint j = 1u; j < nz; j++) {\n"
        "        if (fabs(q.hi) < 1.0e-30f) q = df_make(q.hi < 0.0f ? -1.0e-30f : 1.0e-30f);\n"
        "        df2 inv_q = df_div(df_make(1.0f), q);\n"
        "        q = df_sub(df_sub(df2{dt_hi[j], dt_lo[j]}, lam), inv_q);\n"
        "        if (q.hi < 0.0f) cnt++;\n"
        "    }\n"
        "    return cnt;\n"
        "}\n"
        "\n"
        "kernel void semi_sp_solve(\n"
        "    device const float *v0_in [[buffer(0)]],\n"
        "    device const float *dop_in [[buffer(1)]],\n"
        "    device const float *bc_in [[buffer(2)]],\n"
        "    device float *eigvals_out [[buffer(3)]],\n"
        "    device float *eigvecs_out [[buffer(4)]],\n"
        "    device float *psi_out [[buffer(5)]],\n"
        "    device float *dens_out [[buffer(6)]],\n"
        "    device float *subn_out [[buffer(7)]],\n"
        "    device float *res_out [[buffer(8)]],\n"
        "    device SemiStat *st [[buffer(9)]],\n"
        "    constant SemiSpP &p [[buffer(10)]],\n"
        "    threadgroup float *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[thread_index_in_simdgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint b = p.b_start + tgid;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint nz = p.nz, K = p.K;\n"
        "    uint tile_k = (nz <= 64u) ? min(K, 4u) : ((nz <= 128u) ? min(K, 2u) : 1u);\n"
        "    threadgroup float *dt_hi = sm;\n"
        "    threadgroup float *dt_lo = dt_hi + nz;\n"
        "    threadgroup float *psi_hi = dt_lo + nz;\n"
        "    threadgroup float *psi_lo = psi_hi + nz;\n"
        "    threadgroup float *wk_hi = psi_lo + nz;\n"
        "    threadgroup float *wk_lo = wk_hi + nz;\n"
        "    threadgroup float *dens = wk_lo + nz;\n"
        "    threadgroup float *eigs_hi = dens + nz;\n"
        "    threadgroup float *eigs_lo = eigs_hi + 32u;\n"
        "    threadgroup float *nk = eigs_lo + 32u;\n"
        "    threadgroup float *lu_pool = nk + 32u;\n"
        "    device const float *v0 = v0_in + ulong(b) * nz;\n"
        "    device const float *dop = dop_in + ulong(b) * nz;\n"
        "    device float *vo = eigvecs_out + ulong(b) * K * nz;\n"
        "    float psi_0 = ((p.mask & 2u) != 0u) ? bc_in[ulong(b) * 2u + 0u] : 0.0f;\n"
        "    float psi_l = ((p.mask & 2u) != 0u) ? bc_in[ulong(b) * 2u + 1u] : 0.0f;\n"
        "\n"
        "    for (uint j = sgid; j < nz; j += 32u) {\n"
        "        df2 frac = df_div(df_make(float(j + 1u)), df_make(float(nz + 1u)));\n"
        "        df2 p0 = df_add(df_make(psi_0), df_mul(frac, df_sub(df_make(psi_l), df_make(psi_0))));\n"
        "        psi_hi[j] = p0.hi;\n"
        "        psi_lo[j] = p0.lo;\n"
        "        dens[j] = 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint n_lim = p.n_iters == 0u ? 1u : p.n_iters;\n"
        "    uint used_it = 0u;\n"
        "    float final_res = 0.0f;\n"
        "\n"
        "    for (uint it = 0u; it < n_lim; it++) {\n"
        "        used_it = it + 1u;\n"
        "        float lmin = FLT_MAX, lmax = -FLT_MAX;\n"
        "        for (uint j = sgid; j < nz; j += 32u) {\n"
        "            float ve = v0[j] - (psi_hi[j] + psi_lo[j]);\n"
        "            if (ve < lmin) lmin = ve;\n"
        "            if (ve > lmax) lmax = ve;\n"
        "        }\n"
        "        float vmin = simd_min(lmin);\n"
        "        float vmax = simd_max(lmax);\n"
        "        df2 df_vmin = df_make(vmin);\n"
        "        df2 df_inv_t0 = df2{p.inv_t0, p.inv_t0_lo};\n"
        "        for (uint j = sgid; j < nz; j += 32u) {\n"
        "            df2 ve = df_sub(df_make(v0[j]), df2{psi_hi[j], psi_lo[j]});\n"
        "            df2 dtv = df_add(df_make(2.0f), df_mul(df_sub(ve, df_vmin), df_inv_t0));\n"
        "            dt_hi[j] = dtv.hi;\n"
        "            dt_lo[j] = dtv.lo;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Parallel Sturm bisection across all K <= 32 SIMD threads (20 float + guarded 18 df2 refine)\n"
        "        float glo_f = -1.0e-3f;\n"
        "        float ghi_f = 4.001f + (vmax - vmin) * p.inv_t0;\n"
        "        if (sgid < K) {\n"
        "            float lo_f = glo_f, hi_f = ghi_f;\n"
        "            for (int bs = 0; bs < 20; bs++) {\n"
        "                float mid = 0.5f * (lo_f + hi_f);\n"
        "                if (sp_sturm_f32(dt_hi, nz, mid) <= sgid) lo_f = mid;\n"
        "                else hi_f = mid;\n"
        "            }\n"
        "            df2 lo_d = df_make(lo_f - 1.0e-3f > glo_f ? lo_f - 1.0e-3f : glo_f);\n"
        "            df2 hi_d = df_make(hi_f + 1.0e-3f);\n"
        "            int n_df = 18;\n"
        "            if (sp_sturm_df2(dt_hi, dt_lo, nz, lo_d) > sgid) { lo_d = df_make(glo_f); n_df = 38; }\n"
        "            if (sp_sturm_df2(dt_hi, dt_lo, nz, hi_d) <= sgid) { hi_d = df_make(ghi_f); n_df = 38; }\n"
        "            for (int bs = 0; bs < n_df; bs++) {\n"
        "                df2 mid = df_mul_f(df_add(lo_d, hi_d), 0.5f);\n"
        "                if (sp_sturm_df2(dt_hi, dt_lo, nz, mid) <= sgid) lo_d = mid;\n"
        "                else hi_d = mid;\n"
        "            }\n"
        "            df2 lam_d = df_mul_f(df_add(lo_d, hi_d), 0.5f);\n"
        "            eigs_hi[sgid] = lam_d.hi;\n"
        "            eigs_lo[sgid] = lam_d.lo;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Parallel tiled K-way df2 shifted tridiagonal LU inverse iteration + MGS\n"
        "        for (uint k0 = 0u; k0 < K; k0 += tile_k) {\n"
        "            uint n_tk = min(tile_k, K - k0);\n"
        "            if (sgid < n_tk) {\n"
        "                uint kk = k0 + sgid;\n"
        "                df2 lam = df2{eigs_hi[kk], eigs_lo[kk]};\n"
        "                threadgroup float *ud_h = lu_pool + sgid * (8u * nz);\n"
        "                threadgroup float *ud_l = ud_h + nz;\n"
        "                threadgroup float *u1_h = ud_l + nz;\n"
        "                threadgroup float *u1_l = u1_h + nz;\n"
        "                threadgroup float *lm_h = u1_l + nz;\n"
        "                threadgroup float *lm_l = lm_h + nz;\n"
        "                threadgroup float *xv_h = lm_l + nz;\n"
        "                threadgroup float *xv_l = xv_h + nz;\n"
        "                uint piv_b[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};\n"
        "                df2 a_diag = df_sub(df2{dt_hi[0], dt_lo[0]}, lam);\n"
        "                df2 a_sup = df_make(-1.0f);\n"
        "                for (uint j = 0u; j + 1u < nz; j++) {\n"
        "                    df2 b_diag = df_sub(df2{dt_hi[j + 1u], dt_lo[j + 1u]}, lam);\n"
        "                    df2 b_sup = (j + 2u < nz) ? df_make(-1.0f) : df_make(0.0f);\n"
        "                    if (fabs(a_diag.hi) >= 1.0f) {\n"
        "                        df2 d0 = fabs(a_diag.hi) < 1.0e-18f\n"
        "                                     ? df_make(a_diag.hi < 0.0f ? -1.0e-18f : 1.0e-18f)\n"
        "                                     : a_diag;\n"
        "                        df2 m = df_div(df_make(-1.0f), d0);\n"
        "                        ud_h[j] = d0.hi; ud_l[j] = d0.lo;\n"
        "                        u1_h[j] = a_sup.hi; u1_l[j] = a_sup.lo;\n"
        "                        lm_h[j] = m.hi; lm_l[j] = m.lo;\n"
        "                        a_diag = df_sub(b_diag, df_mul(m, a_sup));\n"
        "                        a_sup = b_sup;\n"
        "                    } else {\n"
        "                        piv_b[j >> 5u] |= (1u << (j & 31u));\n"
        "                        df2 m = df2{-a_diag.hi, -a_diag.lo};\n"
        "                        ud_h[j] = -1.0f; ud_l[j] = 0.0f;\n"
        "                        u1_h[j] = b_diag.hi; u1_l[j] = b_diag.lo;\n"
        "                        lm_h[j] = m.hi; lm_l[j] = m.lo;\n"
        "                        a_diag = df_sub(a_sup, df_mul(m, b_diag));\n"
        "                        a_sup = df_mul(df2{-m.hi, -m.lo}, b_sup);\n"
        "                    }\n"
        "                }\n"
        "                df2 dlast = fabs(a_diag.hi) < 1.0e-18f\n"
        "                                ? df_make(a_diag.hi < 0.0f ? -1.0e-18f : 1.0e-18f)\n"
        "                                : a_diag;\n"
        "                ud_h[nz - 1u] = dlast.hi; ud_l[nz - 1u] = dlast.lo;\n"
        "                u1_h[nz - 1u] = 0.0f; u1_l[nz - 1u] = 0.0f;\n"
        "                lm_h[nz - 1u] = 0.0f; lm_l[nz - 1u] = 0.0f;\n"
        "                float inv_np1 = 3.14159265f / float(nz + 1u);\n"
        "                for (uint j = 0u; j < nz; j++) {\n"
        "                    float fj = float(j + 1u) * inv_np1;\n"
        "                    xv_h[j] = sin(float(kk + 1u) * fj) + 0.1f * cos(float(kk + 2u) * fj);\n"
        "                    xv_l[j] = 0.0f;\n"
        "                }\n"
        "                for (int inv_s = 0; inv_s < 2; inv_s++) {\n"
        "                    for (uint j = 0u; j + 1u < nz; j++) {\n"
        "                        if ((piv_b[j >> 5u] & (1u << (j & 31u))) != 0u) {\n"
        "                            float th = xv_h[j], tl = xv_l[j];\n"
        "                            xv_h[j] = xv_h[j + 1u]; xv_l[j] = xv_l[j + 1u];\n"
        "                            xv_h[j + 1u] = th; xv_l[j + 1u] = tl;\n"
        "                        }\n"
        "                        df2 xj = df2{xv_h[j], xv_l[j]};\n"
        "                        df2 x1 = df_sub(df2{xv_h[j + 1u], xv_l[j + 1u]},\n"
        "                                        df_mul(df2{lm_h[j], lm_l[j]}, xj));\n"
        "                        xv_h[j + 1u] = x1.hi; xv_l[j + 1u] = x1.lo;\n"
        "                    }\n"
        "                    df2 n2 = df_make(0.0f);\n"
        "                    for (int j = int(nz) - 1; j >= 0; j--) {\n"
        "                        df2 s = df2{xv_h[j], xv_l[j]};\n"
        "                        if (uint(j) + 1u < nz) {\n"
        "                            s = df_sub(s, df_mul(df2{u1_h[j], u1_l[j]},\n"
        "                                                 df2{xv_h[j + 1], xv_l[j + 1]}));\n"
        "                        }\n"
        "                        if (uint(j) + 2u < nz &&\n"
        "                            (piv_b[uint(j) >> 5u] & (1u << (uint(j) & 31u))) != 0u) {\n"
        "                            s = df_add(s, df2{xv_h[j + 2], xv_l[j + 2]});\n"
        "                        }\n"
        "                        df2 v = df_div(s, df2{ud_h[j], ud_l[j]});\n"
        "                        xv_h[j] = v.hi; xv_l[j] = v.lo;\n"
        "                        n2 = df_add(n2, df_mul(v, v));\n"
        "                    }\n"
        "                    float nrm = sqrt(n2.hi + n2.lo);\n"
        "                    float inv_n = (nrm > 0.0f) ? (1.0f / nrm) : 0.0f;\n"
        "                    for (uint j = 0u; j < nz; j++) {\n"
        "                        df2 v = df_mul_f(df2{xv_h[j], xv_l[j]}, inv_n);\n"
        "                        xv_h[j] = v.hi; xv_l[j] = v.lo;\n"
        "                    }\n"
        "                }\n"
        "                for (uint j = 0u; j < nz; j++) xv_h[j] = xv_h[j] + xv_l[j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            // Parallel MGS, canonical sign, and df2 Rayleigh quotient per subband in tile\n"
        "            for (uint lk = 0u; lk < n_tk; lk++) {\n"
        "                uint k = k0 + lk;\n"
        "                threadgroup float *xv = lu_pool + lk * (8u * nz) + 6u * nz;\n"
        "                for (uint prev = 0u; prev < k; prev++) {\n"
        "                    device const float *vp = vo + ulong(prev) * nz;\n"
        "                    float dot_p = 0.0f;\n"
        "                    for (uint j = sgid; j < nz; j += 32u) dot_p = fma(xv[j], vp[j], dot_p);\n"
        "                    float dot = simd_sum(dot_p);\n"
        "                    for (uint j = sgid; j < nz; j += 32u) xv[j] = fma(-dot, vp[j], xv[j]);\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                float n2_p = 0.0f;\n"
        "                for (uint j = sgid; j < nz; j += 32u) { float wv = xv[j]; n2_p = fma(wv, wv, n2_p); }\n"
        "                float n2 = simd_sum(n2_p);\n"
        "                float inv_n = (n2 > 0.0f) ? (1.0f / sqrt(n2)) : 0.0f;\n"
        "                float amax_p = 0.0f;\n"
        "                for (uint j = sgid; j < nz; j += 32u) {\n"
        "                    float wv = xv[j] * inv_n;\n"
        "                    xv[j] = wv;\n"
        "                    float av = fabs(wv);\n"
        "                    if (av > amax_p) amax_p = av;\n"
        "                }\n"
        "                float amax = simd_max(amax_p);\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint first_j = nz;\n"
        "                for (uint j = sgid; j < nz; j += 32u) {\n"
        "                    if (fabs(xv[j]) >= 0.5f * amax && j < first_j) first_j = j;\n"
        "                }\n"
        "                uint idx_s = simd_min(first_j);\n"
        "                float sgn = (idx_s < nz && xv[idx_s] < 0.0f) ? -1.0f : 1.0f;\n"
        "                device float *vk = vo + ulong(k) * nz;\n"
        "                for (uint j = sgid; j < nz; j += 32u) {\n"
        "                    float wv = xv[j] * sgn;\n"
        "                    xv[j] = wv;\n"
        "                    vk[j] = wv;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                df2 rq_acc = df_make(0.0f);\n"
        "                for (uint j = sgid; j < nz; j += 32u) {\n"
        "                    df2 wj = df_make(xv[j]);\n"
        "                    df2 hv = df_mul(df2{dt_hi[j], dt_lo[j]}, wj);\n"
        "                    if (j > 0u) hv = df_sub(hv, df_make(xv[j - 1u]));\n"
        "                    if (j + 1u < nz) hv = df_sub(hv, df_make(xv[j + 1u]));\n"
        "                    rq_acc = df_add(rq_acc, df_mul(wj, hv));\n"
        "                }\n"
        "                for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "                    df2 o = df2{simd_shuffle_xor(rq_acc.hi, off), simd_shuffle_xor(rq_acc.lo, off)};\n"
        "                    rq_acc = df_add(rq_acc, o);\n"
        "                }\n"
        "                if (sgid == 0u) {\n"
        "                    df2 df_t0 = df2{p.t0, p.t0_lo};\n"
        "                    df2 ev_df = df_add(df_vmin, df_mul(df_t0, rq_acc));\n"
        "                    float ev = ev_df.hi + ev_df.lo;\n"
        "                    eigs_hi[k] = ev;\n"
        "                    df2 x_fd = df_div(df_sub(df_make(p.ef), ev_df), df2{p.kbt, p.kbt_lo});\n"
        "                    df2 n_sh = df_mul(df2{p.n2d_pref, p.n2d_pref_lo}, df_make(gpu_softplus(x_fd.hi + x_fd.lo)));\n"
        "                    nk[k] = n_sh.hi;\n"
        "                    eigs_lo[k] = n_sh.lo;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "\n"
        "        df2 df_dz = df2{p.dz_cm, p.dz_cm_lo};\n"
        "        for (uint j = sgid; j < nz; j += 32u) {\n"
        "            df2 d_acc = df_make(0.0f);\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                float vv = vo[ulong(k) * nz + j];\n"
        "                df2 fac = df_div(df2{nk[k], eigs_lo[k]}, df_dz);\n"
        "                d_acc = df_add(d_acc, df_mul(fac, df_two_prod(vv, vv)));\n"
        "            }\n"
        "            dens[j] = d_acc.hi + d_acc.lo;\n"
        "            wk_hi[j] = d_acc.hi;\n"
        "            wk_lo[j] = d_acc.lo;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (p.n_iters == 0u) { final_res = 0.0f; break; }\n"
        "\n"
        "        // Exact O(Nz) closed-form Thomas 1D Poisson solve in df2\n"
        "        if (sgid == 0u) {\n"
        "            df2 df_pc = df2{p.pois_c, p.pois_c_lo};\n"
        "            df2 prev = df_make(0.0f);\n"
        "            for (uint j = 0u; j < nz; j++) {\n"
        "                float nd = ((p.mask & 1u) != 0u) ? dop[j] : 0.0f;\n"
        "                df2 rhs = df_mul(df_pc, df_sub(df_make(nd), df2{wk_hi[j], wk_lo[j]}));\n"
        "                if (j == 0u) rhs = df_add(rhs, df_make(psi_0));\n"
        "                if (j + 1u == nz) rhs = df_add(rhs, df_make(psi_l));\n"
        "                prev = df_div(df_mul_f(df_add(rhs, prev), float(j + 1u)),\n"
        "                              df_make(float(j + 2u)));\n"
        "                wk_hi[j] = prev.hi;\n"
        "                wk_lo[j] = prev.lo;\n"
        "            }\n"
        "            df2 nxt = prev;\n"
        "            for (int j = int(nz) - 2; j >= 0; j--) {\n"
        "                df2 w = df_div(df_make(float(j + 1)), df_make(float(j + 2)));\n"
        "                nxt = df_add(df2{wk_hi[j], wk_lo[j]}, df_mul(w, nxt));\n"
        "                wk_hi[j] = nxt.hi;\n"
        "                wk_lo[j] = nxt.lo;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        float lres = 0.0f;\n"
        "        bool lbad = false;\n"
        "        for (uint j = sgid; j < nz; j += 32u) {\n"
        "            df2 pv = df2{psi_hi[j], psi_lo[j]};\n"
        "            df2 diff = df_sub(df2{wk_hi[j], wk_lo[j]}, pv);\n"
        "            if (!isfinite(diff.hi)) { lbad = true; } else {\n"
        "                float ad = fabs(diff.hi);\n"
        "                if (ad > lres) lres = ad;\n"
        "                pv = df_add(pv, df_mul_f(diff, p.alpha));\n"
        "                psi_hi[j] = pv.hi;\n"
        "                psi_lo[j] = pv.lo;\n"
        "            }\n"
        "        }\n"
        "        if (simd_any(lbad)) { if (sgid == 0u) set_st(st, ST_NONFINITE); return; }\n"
        "        final_res = simd_max(lres);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (final_res <= p.tol) break;\n"
        "    }\n"
        "\n"
        "    if (sgid == 0u) max_it(st, used_it);\n"
        "    bool obad = false;\n"
        "    if (sgid < K) {\n"
        "        float ev = eigs_hi[sgid], nkv = nk[sgid] + eigs_lo[sgid];\n"
        "        if (!isfinite(ev) || !isfinite(nkv)) obad = true;\n"
        "        eigvals_out[ulong(b) * K + sgid] = ev;\n"
        "        if ((p.mask & 4u) != 0u) subn_out[ulong(b) * K + sgid] = nkv;\n"
        "    }\n"
        "    for (uint j = sgid; j < nz; j += 32u) {\n"
        "        float pf = psi_hi[j] + psi_lo[j];\n"
        "        float df = dens[j];\n"
        "        if (!isfinite(pf) || !isfinite(df)) obad = true;\n"
        "        psi_out[ulong(b) * nz + j] = pf;\n"
        "        dens_out[ulong(b) * nz + j] = df;\n"
        "    }\n"
        "    if (sgid == 0u && (p.mask & 8u) != 0u) res_out[b] = final_res;\n"
        "    if (simd_any(obad) && sgid == 0u) set_st(st, ST_NONFINITE);\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 3: Batched NEGF Ballistic Quantum Transport (Checkpointed RGF)\n"
        "// -------------------------------------------------------------------\n"
        "struct SemiNegfP {\n"
        "    uint b_start, b_end, ne, nz;\n"
        "    uint mask, pad0, pad1, pad2;\n"
        "    float inv_t0, inv_kbt, eta_t, i_pref;\n"
        "    float n_pref, ldos_pref, pad3, pad4;\n"
        "};\n"
        "\n"
        "kernel void semi_negf_val(\n"
        "    device const float *u_in [[buffer(0)]],\n"
        "    device const float *e_grid [[buffer(1)]],\n"
        "    device const float *e_w [[buffer(2)]],\n"
        "    device const float *mu_lr [[buffer(3)]],\n"
        "    device SemiStat *st [[buffer(4)]],\n"
        "    constant SemiNegfP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    for (uint m = gid; m < p.ne; m += gsz) {\n"
        "        if (!isfinite(e_grid[m])) loc |= ST_NONFINITE;\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            float w = e_w[m];\n"
        "            if (!isfinite(w)) loc |= ST_NONFINITE;\n"
        "            else if (!(w > 0.0f)) loc |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    uint cnt = p.b_end - p.b_start;\n"
        "    uint nu = cnt * p.nz;\n"
        "    ulong ubase = ulong(p.b_start) * p.nz;\n"
        "    for (uint i = gid; i < nu; i += gsz) {\n"
        "        if (!isfinite(u_in[ubase + i])) loc |= ST_NONFINITE;\n"
        "    }\n"
        "    for (uint i = gid; i < cnt * 2u; i += gsz) {\n"
        "        if (!isfinite(mu_lr[ulong(p.b_start) * 2u + i])) loc |= ST_NONFINITE;\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "static inline float2 c32_inv(float ar, float ai) {\n"
        "    float far = fabs(ar), fai = fabs(ai);\n"
        "    if (far >= fai) {\n"
        "        if (far == 0.0f) return float2(0.0f);\n"
        "        float r = ai / ar;\n"
        "        float den = fma(ai, r, ar);\n"
        "        return float2(1.0f / den, -r / den);\n"
        "    }\n"
        "    float r = ar / ai;\n"
        "    float den = fma(ar, r, ai);\n"
        "    return float2(r / den, -1.0f / den);\n"
        "}\n"
        "static inline float2 c32_div(float nr, float ni, float dr, float di) {\n"
        "    float fdr = fabs(dr), fdi = fabs(di);\n"
        "    if (fdr >= fdi) {\n"
        "        if (fdr == 0.0f) return float2(0.0f);\n"
        "        float r = di / dr;\n"
        "        float den = fma(di, r, dr);\n"
        "        return float2(fma(ni, r, nr) / den, fma(-nr, r, ni) / den);\n"
        "    }\n"
        "    float r = dr / di;\n"
        "    float den = fma(dr, r, di);\n"
        "    return float2(fma(nr, r, ni) / den, fma(ni, r, -nr) / den);\n"
        "}\n"
        "static inline float2 negf_lead_sigma_t(float dr, float di) {\n"
        "    if (di == 0.0f) {\n"
        "        if (fabs(dr) < 2.0f) return float2(0.5f * dr, -0.5f * sqrt(fma(-dr, dr, 4.0f)));\n"
        "        float s = sqrt(fma(dr, dr, -4.0f));\n"
        "        if (dr >= 0.0f) return float2(2.0f / (dr + s), 0.0f);\n"
        "        return float2(-2.0f / (-dr + s), 0.0f);\n"
        "    }\n"
        "    float Dre = fma(dr, dr, -fma(di, di, 4.0f));\n"
        "    float Dim = 2.0f * dr * di;\n"
        "    float rad = gpu_hypot2(Dre, Dim);\n"
        "    float sr, si;\n"
        "    if (Dre >= 0.0f) {\n"
        "        sr = sqrt(0.5f * (rad + Dre));\n"
        "        si = (sr > 0.0f) ? (0.5f * Dim / sr) : 0.0f;\n"
        "    } else {\n"
        "        si = (Dim >= 0.0f ? 1.0f : -1.0f) * sqrt(0.5f * (rad - Dre));\n"
        "        sr = (fabs(si) > 0.0f) ? (0.5f * Dim / si) : 0.0f;\n"
        "    }\n"
        "    float pr = dr + sr, pi = di + si;\n"
        "    float mr = dr - sr, mi = di - si;\n"
        "    float p2 = fma(pr, pr, pi * pi), m2 = fma(mr, mr, mi * mi);\n"
        "    float2 sig = (p2 >= m2) ? c32_div(2.0f, 0.0f, pr, pi) : c32_div(2.0f, 0.0f, mr, mi);\n"
        "    if (sig.y > 0.0f) sig.y = -sig.y;\n"
        "    return sig;\n"
        "}\n"
        "static inline float gpu_fermi(float ev, float mu, float inv_kbt) {\n"
        "    float x = (ev - mu) * inv_kbt;\n"
        "    if (x > 40.0f) return 0.0f;\n"
        "    if (x < -40.0f) return 1.0f;\n"
        "    return 1.0f / (1.0f + exp(x));\n"
        "}\n"
        "\n"
        "// 1 simdgroup (TG=32) processes 32 energies of one device b using 8-site\n"
        "// periodic checkpoints (10 KiB TG SRAM total, zero DRAM spill).\n"
        "kernel void semi_negf_rgf_tile(\n"
        "    device const float *u_in [[buffer(0)]],\n"
        "    device const float *e_grid [[buffer(1)]],\n"
        "    device const float *e_w [[buffer(2)]],\n"
        "    device const float *mu_lr [[buffer(3)]],\n"
        "    device float *trans_out [[buffer(4)]],\n"
        "    device float *ldos_out [[buffer(5)]],\n"
        "    device float *part_dens [[buffer(6)]],\n"
        "    device float *part_curr [[buffer(7)]],\n"
        "    device SemiStat *st [[buffer(8)]],\n"
        "    constant SemiNegfP &p [[buffer(9)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[thread_index_in_simdgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint b_loc = tgid.y;\n"
        "    uint b = p.b_start + b_loc;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint e_tile = tgid.x;\n"
        "    uint m = e_tile * 32u + sgid;\n"
        "    uint nz = p.nz, ne = p.ne;\n"
        "    uint n_tiles = (ne + 31u) >> 5u;\n"
        "\n"
        "    threadgroup float sm_u[256];\n"
        "    threadgroup float2 ckpt[32][32]; // [block <= 32][sgid 0..31]\n"
        "    threadgroup float sm_dens[256];\n"
        "\n"
        "    for (uint j = sgid; j < nz; j += 32u) {\n"
        "        sm_u[j] = u_in[ulong(b) * nz + j] * p.inv_t0;\n"
        "        sm_dens[j] = 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    bool act = (m < ne);\n"
        "    float ev = act ? e_grid[m] : 0.0f;\n"
        "    float w_e = 0.0f;\n"
        "    if (act) {\n"
        "        if ((p.mask & 1u) != 0u) w_e = e_w[m];\n"
        "        else if (ne < 2u) w_e = 1.0f;\n"
        "        else if (m == 0u) w_e = 0.5f * fabs(e_grid[1] - ev);\n"
        "        else if (m + 1u == ne) w_e = 0.5f * fabs(ev - e_grid[m - 1u]);\n"
        "        else w_e = 0.5f * fabs(e_grid[m + 1u] - e_grid[m - 1u]);\n"
        "    }\n"
        "    float mu_l = mu_lr[ulong(b) * 2u + 0u];\n"
        "    float mu_r = mu_lr[ulong(b) * 2u + 1u];\n"
        "    float et = ev * p.inv_t0;\n"
        "    float2 sig_l = act ? negf_lead_sigma_t(et - sm_u[0] - 2.0f, p.eta_t) : float2(0.0f);\n"
        "    float2 sig_r = act ? negf_lead_sigma_t(et - sm_u[nz - 1u] - 2.0f, p.eta_t) : float2(0.0f);\n"
        "    float gam_l = (act && -2.0f * sig_l.y > 0.0f) ? (-2.0f * sig_l.y) : 0.0f;\n"
        "    float gam_r = (act && -2.0f * sig_r.y > 0.0f) ? (-2.0f * sig_r.y) : 0.0f;\n"
        "    float fl = act ? gpu_fermi(ev, mu_l, p.inv_kbt) : 0.0f;\n"
        "    float fr = act ? gpu_fermi(ev, mu_r, p.inv_kbt) : 0.0f;\n"
        "\n"
        "    // Pass 1: forward gL sweep, saving checkpoint gL_{blk*8 - 1} every 8 sites\n"
        "    float2 gL_prev = float2(0.0f);\n"
        "    float log_prod = 0.0f;\n"
        "    float2 gL_last = float2(0.0f);\n"
        "    if (act) {\n"
        "        for (uint j = 0u; j < nz; j++) {\n"
        "            if ((j & 7u) == 0u) ckpt[j >> 3u][sgid] = gL_prev;\n"
        "            float ar = et - sm_u[j] - 2.0f - gL_prev.x;\n"
        "            float ai = p.eta_t - gL_prev.y;\n"
        "            if (j == 0u) { ar -= sig_l.x; ai -= sig_l.y; }\n"
        "            if (j + 1u == nz) { ar -= sig_r.x; ai -= sig_r.y; }\n"
        "            float2 gL = c32_inv(ar, ai);\n"
        "            float m2 = fma(gL.x, gL.x, gL.y * gL.y);\n"
        "            log_prod += (m2 > 0.0f) ? log(m2) : -85.0f;\n"
        "            gL_prev = gL;\n"
        "        }\n"
        "        gL_last = gL_prev;\n"
        "    }\n"
        "    float trans_m = 0.0f;\n"
        "    if (act && gam_l > 0.0f && gam_r > 0.0f && log_prod > -85.0f) {\n"
        "        trans_m = gam_l * gam_r * exp(log_prod);\n"
        "    }\n"
        "    if (act) {\n"
        "        if (!isfinite(trans_m)) set_st(st, ST_NONFINITE);\n"
        "        trans_out[ulong(b) * ne + m] = trans_m;\n"
        "    }\n"
        "    float curr_p = act ? (w_e * trans_m * (fl - fr)) : 0.0f;\n"
        "    float curr_sum = simd_sum(curr_p);\n"
        "    if (sgid == 0u) part_curr[ulong(b_loc) * n_tiles + e_tile] = curr_sum;\n"
        "\n"
        "    // Pass 2: backward gR sweep by 8-site blocks (replays gL, overwrites ckpt with gR)\n"
        "    uint n_blks = (nz + 7u) >> 3u;\n"
        "    float2 gR_next = float2(0.0f);\n"
        "    float log_gr_r = 0.0f;\n"
        "    bool want_ldos = (p.mask & 2u) != 0u;\n"
        "    for (int blk = int(n_blks) - 1; blk >= 0; blk--) {\n"
        "        uint j0 = uint(blk) << 3u;\n"
        "        uint j1 = min(j0 + 8u, nz);\n"
        "        uint len = j1 - j0;\n"
        "        float2 gL_loc[8];\n"
        "        float2 gL_in = act ? ckpt[blk][sgid] : float2(0.0f);\n"
        "        if (act) {\n"
        "            float2 cur = gL_in;\n"
        "            for (uint k = 0u; k < len; k++) {\n"
        "                uint j = j0 + k;\n"
        "                float ar = et - sm_u[j] - 2.0f - cur.x;\n"
        "                float ai = p.eta_t - cur.y;\n"
        "                if (j == 0u) { ar -= sig_l.x; ai -= sig_l.y; }\n"
        "                if (j + 1u == nz) { ar -= sig_r.x; ai -= sig_r.y; }\n"
        "                cur = c32_inv(ar, ai);\n"
        "                gL_loc[k] = cur;\n"
        "            }\n"
        "            // Save gR entering from right edge of block for Pass 3\n"
        "            ckpt[blk][sgid] = gR_next;\n"
        "        }\n"
        "        for (int k = int(len) - 1; k >= 0; k--) {\n"
        "            uint j = j0 + uint(k);\n"
        "            float d_contrib = 0.0f;\n"
        "            if (act) {\n"
        "                float ar0 = et - sm_u[j] - 2.0f;\n"
        "                float ai0 = p.eta_t;\n"
        "                if (j == 0u) { ar0 -= sig_l.x; ai0 -= sig_l.y; }\n"
        "                if (j + 1u == nz) { ar0 -= sig_r.x; ai0 -= sig_r.y; }\n"
        "                float ar_r = ar0 - gR_next.x, ai_r = ai0 - gR_next.y;\n"
        "                float2 gR = c32_inv(ar_r, ai_r);\n"
        "                if (want_ldos) {\n"
        "                    float2 gLm1 = (k > 0) ? gL_loc[k - 1] : gL_in;\n"
        "                    float2 gjj = c32_inv(ar_r - gLm1.x, ai_r - gLm1.y);\n"
        "                    float ld = -p.ldos_pref * gjj.y;\n"
        "                    ldos_out[(ulong(b) * ne + m) * nz + j] = ld > 0.0f ? ld : 0.0f;\n"
        "                }\n"
        "                float2 gLj = gL_loc[k];\n"
        "                float m2 = fma(gLj.x, gLj.x, gLj.y * gLj.y);\n"
        "                float lm2 = (m2 > 0.0f) ? log(m2) : -85.0f;\n"
        "                log_gr_r = (j + 1u == nz) ? lm2 : (log_gr_r + lm2);\n"
        "                if (gam_r > 0.0f && fr > 0.0f && log_gr_r > -85.0f) {\n"
        "                    d_contrib = w_e * fr * gam_r * exp(log_gr_r);\n"
        "                }\n"
        "                gR_next = gR;\n"
        "            }\n"
        "            float dsum = simd_sum(d_contrib);\n"
        "            if (sgid == 0u) sm_dens[j] += dsum;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Pass 3: forward A_L sweep by 8-site blocks using saved gR checkpoints\n"
        "    float log_gr_l = 0.0f;\n"
        "    for (uint blk = 0u; blk < n_blks; blk++) {\n"
        "        uint j0 = blk << 3u;\n"
        "        uint j1 = min(j0 + 8u, nz);\n"
        "        uint len = j1 - j0;\n"
        "        float2 gR_loc[8];\n"
        "        if (act && gam_l > 0.0f && fl > 0.0f) {\n"
        "            float2 cur = ckpt[blk][sgid];\n"
        "            for (int k = int(len) - 1; k >= 0; k--) {\n"
        "                uint j = j0 + uint(k);\n"
        "                float ar = et - sm_u[j] - 2.0f - cur.x;\n"
        "                float ai = p.eta_t - cur.y;\n"
        "                if (j == 0u) { ar -= sig_l.x; ai -= sig_l.y; }\n"
        "                if (j + 1u == nz) { ar -= sig_r.x; ai -= sig_r.y; }\n"
        "                cur = c32_inv(ar, ai);\n"
        "                gR_loc[k] = cur;\n"
        "            }\n"
        "        }\n"
        "        for (uint k = 0u; k < len; k++) {\n"
        "            uint j = j0 + k;\n"
        "            float d_contrib = 0.0f;\n"
        "            if (act && gam_l > 0.0f && fl > 0.0f) {\n"
        "                float2 gRj = gR_loc[k];\n"
        "                float m2 = fma(gRj.x, gRj.x, gRj.y * gRj.y);\n"
        "                float lm2 = (m2 > 0.0f) ? log(m2) : -85.0f;\n"
        "                log_gr_l = (j == 0u) ? lm2 : (log_gr_l + lm2);\n"
        "                if (log_gr_l > -85.0f) d_contrib = w_e * fl * gam_l * exp(log_gr_l);\n"
        "            }\n"
        "            float dsum = simd_sum(d_contrib);\n"
        "            if (sgid == 0u) sm_dens[j] += dsum;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *pd = part_dens + (ulong(b_loc) * n_tiles + e_tile) * nz;\n"
        "    for (uint j = sgid; j < nz; j += 32u) pd[j] = sm_dens[j];\n"
        "    (void)gL_last;\n"
        "}\n"
        "\n"
        "kernel void semi_negf_reduce(\n"
        "    device const float *part_dens [[buffer(0)]],\n"
        "    device const float *part_curr [[buffer(1)]],\n"
        "    device float *dens_out [[buffer(2)]],\n"
        "    device float *curr_out [[buffer(3)]],\n"
        "    device SemiStat *st [[buffer(4)]],\n"
        "    constant SemiNegfP &p [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint b_loc = tgid;\n"
        "    uint b = p.b_start + b_loc;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint n_tiles = (p.ne + 31u) >> 5u;\n"
        "    uint nz = p.nz;\n"
        "    for (uint j = tid; j < nz; j += 128u) {\n"
        "        float s = 0.0f;\n"
        "        for (uint t = 0u; t < n_tiles; t++) {\n"
        "            s += part_dens[(ulong(b_loc) * n_tiles + t) * nz + j];\n"
        "        }\n"
        "        float v = p.n_pref * s;\n"
        "        if (!isfinite(v)) set_st(st, ST_NONFINITE);\n"
        "        dens_out[ulong(b) * nz + j] = v;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float cs = 0.0f;\n"
        "        for (uint t = 0u; t < n_tiles; t++) {\n"
        "            cs += part_curr[ulong(b_loc) * n_tiles + t];\n"
        "        }\n"
        "        float ia = p.i_pref * cs;\n"
        "        if (!isfinite(ia)) set_st(st, ST_NONFINITE);\n"
        "        curr_out[b] = ia;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 4 (Dopant Diff), Pillar 5 (EMC) & Pillar 6 (Litho OPC)
// ---------------------------------------------------------------------------

static NSString *semi_metal_source_part3(void)
{
    static const char src[] =
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 4: 2D/3D Nonlinear Fickian Dopant Diffusion & Ion Implantation\n"
        "// -------------------------------------------------------------------\n"
        "struct SemiDiffP {\n"
        "    uint nx, ny, nz, n_implants;\n"
        "    uint bc_mode, n_steps, mask, pad0;\n"
        "    float dx, dy, dz, rx;\n"
        "    float ry, rz, d0, beta;\n"
        "    float gamma, ni, seg_fac, seg_eq;\n"
        "    float c_surf, dvol, pad1, pad2;\n"
        "};\n"
        "\n"
        "static inline float gpu_dopant_d(float c, float d0, float beta, float gamma, float ni) {\n"
        "    float u = c / ni;\n"
        "    return d0 * fma(u, fma(gamma, u, beta), 1.0f);\n"
        "}\n"
        "\n"
        "kernel void semi_diff_val_implant(\n"
        "    device const float *c_in [[buffer(0)]],\n"
        "    device const float *imp_in [[buffer(1)]],\n"
        "    device float *buf_a [[buffer(2)]],\n"
        "    device SemiStat *st [[buffer(3)]],\n"
        "    constant SemiDiffP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    if (gid < p.n_implants) {\n"
        "        device const float *im = imp_in + ulong(gid) * 8u;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            if (!isfinite(im[k])) loc |= ST_NONFINITE;\n"
        "        }\n"
        "        if (im[0] < 0.0f || !(im[2] > 0.0f) || !(im[3] > 0.0f)) loc |= ST_RANGE;\n"
        "    }\n"
        "    uint vox = p.nx * p.ny * p.nz;\n"
        "    uint plane = p.nx * p.ny;\n"
        "    bool is_3d = p.nz > 1u;\n"
        "    for (uint id = gid; id < vox; id += gsz) {\n"
        "        float v = c_in[id];\n"
        "        if (!isfinite(v)) { loc |= ST_NONFINITE; continue; }\n"
        "        if (v < 0.0f) { loc |= ST_RANGE; continue; }\n"
        "        float add = 0.0f;\n"
        "        if (p.n_implants > 0u) {\n"
        "            uint z = id / plane;\n"
        "            uint rem = id - z * plane;\n"
        "            uint y = rem / p.nx;\n"
        "            uint x = rem - y * p.nx;\n"
        "            float xp = (float(x) + 0.5f) * p.dx;\n"
        "            float yp = (float(y) + 0.5f) * p.dy;\n"
        "            float zp = (float(z) + 0.5f) * p.dz;\n"
        "            float depth = is_3d ? zp : yp;\n"
        "            for (uint m = 0u; m < p.n_implants; m++) {\n"
        "                device const float *im = imp_in + ulong(m) * 8u;\n"
        "                if (!isfinite(im[0]) || !(im[2] > 0.0f) || !(im[3] > 0.0f)) continue;\n"
        "                if (im[5] > im[4] && (xp < im[4] || xp > im[5])) continue;\n"
        "                if (is_3d && im[7] > im[6] && (yp < im[6] || yp > im[7])) continue;\n"
        "                float sig = (depth <= im[1]) ? im[2] : im[3];\n"
        "                float zn = (depth - im[1]) / sig;\n"
        "                float pref = (2.0f * im[0]) / (2.50662827f * (im[2] + im[3]));\n"
        "                add += pref * exp(-0.5f * zn * zn);\n"
        "            }\n"
        "        }\n"
        "        float out_v = v + add;\n"
        "        if (!isfinite(out_v)) loc |= ST_NONFINITE;\n"
        "        buf_a[id] = out_v;\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "// 2.5D Z-streaming halo-tiled nonlinear Fickian diffusion step.\n"
        "kernel void semi_diff_step(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device SemiStat *st [[buffer(2)]],\n"
        "    constant SemiDiffP &p [[buffer(3)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 ltid [[thread_position_in_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    threadgroup float sm[18][18];\n"
        "    threadgroup float sm_d[18][18];\n"
        "    uint x = tgid.x * 16u + ltid.x;\n"
        "    uint y = tgid.y * 16u + ltid.y;\n"
        "    uint z_chunk = (p.nz > 1u) ? ((p.nz <= 32u) ? 4u : 8u) : 1u;\n"
        "    uint z0 = tgid.z * z_chunk;\n"
        "    uint z1 = min(z0 + z_chunk, p.nz);\n"
        "    bool in_xy = (x < p.nx && y < p.ny);\n"
        "    bool is_3d = p.nz > 1u;\n"
        "    ulong plane = ulong(p.nx) * ulong(p.ny);\n"
        "    uint lx = ltid.x + 1u, ly = ltid.y + 1u;\n"
        "    float hrx = 0.5f * p.rx, hry = 0.5f * p.ry, hrz = 0.5f * p.rz;\n"
        "\n"
        "    float c_zm = (in_xy && is_3d && z0 > 0u) ? src[ulong(z0 - 1u) * plane + ulong(y) * p.nx + x] : 0.0f;\n"
        "    float d_zm = (in_xy && is_3d && z0 > 0u) ? gpu_dopant_d(c_zm, p.d0, p.beta, p.gamma, p.ni) : 0.0f;\n"
        "    float c_cur = (in_xy && z0 < z1) ? src[ulong(z0) * plane + ulong(y) * p.nx + x] : 0.0f;\n"
        "    float d_cur = (in_xy && z0 < z1) ? gpu_dopant_d(c_cur, p.d0, p.beta, p.gamma, p.ni) : 0.0f;\n"
        "    bool bad = false;\n"
        "\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        ulong zbase = ulong(z) * plane;\n"
        "        float c_zp = (in_xy && is_3d && z + 1u < p.nz)\n"
        "                         ? src[ulong(z + 1u) * plane + ulong(y) * p.nx + x]\n"
        "                         : 0.0f;\n"
        "        float d_zp = (in_xy && is_3d && z + 1u < p.nz)\n"
        "                         ? gpu_dopant_d(c_zp, p.d0, p.beta, p.gamma, p.ni)\n"
        "                         : 0.0f;\n"
        "        sm[ly][lx] = in_xy ? c_cur : 0.0f;\n"
        "        sm_d[ly][lx] = in_xy ? d_cur : 0.0f;\n"
        "        if (ltid.x == 0u) {\n"
        "            float cv = (in_xy && x > 0u) ? src[zbase + ulong(y) * p.nx + (x - 1u)] : 0.0f;\n"
        "            sm[ly][0] = cv;\n"
        "            sm_d[ly][0] = (in_xy && x > 0u) ? gpu_dopant_d(cv, p.d0, p.beta, p.gamma, p.ni) : 0.0f;\n"
        "        }\n"
        "        if (ltid.x == 15u || x + 1u == p.nx) {\n"
        "            float cv = (in_xy && x + 1u < p.nx) ? src[zbase + ulong(y) * p.nx + (x + 1u)] : 0.0f;\n"
        "            sm[ly][lx + 1u] = cv;\n"
        "            sm_d[ly][lx + 1u] = (in_xy && x + 1u < p.nx) ? gpu_dopant_d(cv, p.d0, p.beta, p.gamma, p.ni) : 0.0f;\n"
        "        }\n"
        "        if (ltid.y == 0u) {\n"
        "            float cv = (in_xy && y > 0u) ? src[zbase + ulong(y - 1u) * p.nx + x] : 0.0f;\n"
        "            sm[0][lx] = cv;\n"
        "            sm_d[0][lx] = (in_xy && y > 0u) ? gpu_dopant_d(cv, p.d0, p.beta, p.gamma, p.ni) : 0.0f;\n"
        "        }\n"
        "        if (ltid.y == 15u || y + 1u == p.ny) {\n"
        "            float cv = (in_xy && y + 1u < p.ny) ? src[zbase + ulong(y + 1u) * p.nx + x] : 0.0f;\n"
        "            sm[ly + 1u][lx] = cv;\n"
        "            sm_d[ly + 1u][lx] = (in_xy && y + 1u < p.ny) ? gpu_dopant_d(cv, p.d0, p.beta, p.gamma, p.ni) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (in_xy) {\n"
        "            bool is_surf = is_3d ? (z == 0u) : (y == 0u);\n"
        "            float out_v;\n"
        "            if (is_surf && p.bc_mode == 2u) {\n"
        "                out_v = p.c_surf;\n"
        "            } else {\n"
        "                float fl = 0.0f;\n"
        "                if (x > 0u) fl = fma(hrx * (d_cur + sm_d[ly][lx - 1u]), sm[ly][lx - 1u] - c_cur, fl);\n"
        "                if (x + 1u < p.nx) fl = fma(hrx * (d_cur + sm_d[ly][lx + 1u]), sm[ly][lx + 1u] - c_cur, fl);\n"
        "                if (y > 0u) fl = fma(hry * (d_cur + sm_d[ly - 1u][lx]), sm[ly - 1u][lx] - c_cur, fl);\n"
        "                if (y + 1u < p.ny) fl = fma(hry * (d_cur + sm_d[ly + 1u][lx]), sm[ly + 1u][lx] - c_cur, fl);\n"
        "                if (is_3d) {\n"
        "                    if (z > 0u) fl = fma(hrz * (d_cur + d_zm), c_zm - c_cur, fl);\n"
        "                    if (z + 1u < p.nz) fl = fma(hrz * (d_cur + d_zp), c_zp - c_cur, fl);\n"
        "                }\n"
        "                if (is_surf && p.bc_mode == 1u) {\n"
        "                    fl = fma(-p.seg_fac, c_cur - p.seg_eq, fl);\n"
        "                }\n"
        "                out_v = c_cur + fl;\n"
        "                if (!isfinite(out_v)) bad = true;\n"
        "                else if (out_v < 0.0f) out_v = 0.0f;\n"
        "            }\n"
        "            dst[zbase + ulong(y) * p.nx + x] = out_v;\n"
        "        }\n"
        "        c_zm = c_cur; d_zm = d_cur;\n"
        "        c_cur = c_zp; d_cur = d_zp;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad) set_st(st, ST_NONFINITE);\n"
        "}\n"
        "\n"
        "kernel void semi_diff_dose_red(\n"
        "    device const float *arr [[buffer(0)]],\n"
        "    device float *dose_out [[buffer(1)]],\n"
        "    device SemiStat *st [[buffer(2)]],\n"
        "    constant SemiDiffP &p [[buffer(3)]],\n"
        "    constant uint &slot_idx [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    threadgroup df2 sm[256];\n"
        "    uint vox = p.nx * p.ny * p.nz;\n"
        "    df2 acc = df_make(0.0f);\n"
        "    for (uint i = tid; i < vox; i += 256u) acc = df_add(acc, df_make(arr[i]));\n"
        "    sm[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) sm[tid] = df_add(sm[tid], sm[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float dose = (sm[0].hi + sm[0].lo) * p.dvol;\n"
        "        if (slot_idx == 0u) st->aux_val = dose;\n"
        "        else { st->total_val = dose; max_it(st, p.n_steps); }\n"
        "        if ((p.mask & 1u) != 0u) dose_out[slot_idx] = dose;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 5: Bit-Identical Philox4x32-10 Ensemble Monte Carlo (EMC)\n"
        "// -------------------------------------------------------------------\n"
        "struct SemiEmcP {\n"
        "    uint p_start, p_end, n_steps, n_field_bins;\n"
        "    uint seed_lo, seed_hi, mask, pad0;\n"
        "    float dt_fs, alpha, g0, ck;\n"
        "    float vel_pref, dk_pref, ex_u, ey_u;\n"
        "    float ez_u, flen, c_ac_t, cop1_a;\n"
        "    float cop1_e, hw1, cop2_a, cop2_e;\n"
        "    float hw2, c_imp, beta2, pad1;\n"
        "};\n"
        "\n"
        "static inline uint4 philox4x32_10(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {\n"
        "    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;\n"
        "    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;\n"
        "    for (int r = 0; r < 10; r++) {\n"
        "        uint hi0 = mulhi(M0, c0), lo0 = M0 * c0;\n"
        "        uint hi1 = mulhi(M1, c2), lo1 = M1 * c2;\n"
        "        uint n0 = hi1 ^ c1 ^ k0, n1 = lo1;\n"
        "        uint n2 = hi0 ^ c3 ^ k1, n3 = lo0;\n"
        "        c0 = n0; c1 = n1; c2 = n2; c3 = n3;\n"
        "        k0 += W0; k1 += W1;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "static inline float gpu_u01_bits(uint w) { return float(w >> 8u) * (1.0f / 16777216.0f); }\n"
        "static inline float gpu_upos_bits(uint w) { return (float(w >> 8u) + 0.5f) * (1.0f / 16777216.0f); }\n"
        "static inline float gpu_div_det(float a, float b) {\n"
        "    uint ub = as_type<uint>(b);\n"
        "    uint sign = ub & 0x80000000u;\n"
        "    int eb = int((ub >> 23u) & 0xFFu) - 127;\n"
        "    uint um = (ub & 0x007FFFFFu) | 0x3F800000u;\n"
        "    float m = as_type<float>(um);\n"
        "    float y = fma(m, fma(0.33333334f, m, -1.5f), 2.1666667f);\n"
        "    y = fma(y, fma(-m, y, 1.0f), y);\n"
        "    y = fma(y, fma(-m, y, 1.0f), y);\n"
        "    y = fma(y, fma(-m, y, 1.0f), y);\n"
        "    uint uy = as_type<uint>(y);\n"
        "    int ey = int((uy >> 23u) & 0xFFu) - eb;\n"
        "    if (ey <= 0) return 0.0f;\n"
        "    if (ey >= 255) return sign != 0u ? -INFINITY : INFINITY;\n"
        "    uy = sign | (uint(ey) << 23u) | (uy & 0x007FFFFFu);\n"
        "    y = as_type<float>(uy);\n"
        "    float q = a * y;\n"
        "    return fma(fma(-b, q, a), y, q);\n"
        "}\n"
        "static inline float gpu_sqrt_det(float x) {\n"
        "    if (!(x > 0.0f)) return 0.0f;\n"
        "    uint ux = as_type<uint>(x);\n"
        "    int e = int((ux >> 23u) & 0xFFu) - 127;\n"
        "    int e_half = (e >= 0) ? (e >> 1) : -((1 - e) >> 1);\n"
        "    int e_rem = e - 2 * e_half;\n"
        "    uint um = (ux & 0x007FFFFFu) | (uint(127 + e_rem) << 23u);\n"
        "    float m = as_type<float>(um);\n"
        "    float r = fma(m, fma(0.0558f, m, -0.4408f), 1.3850f);\n"
        "    r = r * fma(-0.5f * m, r * r, 1.5f);\n"
        "    r = r * fma(-0.5f * m, r * r, 1.5f);\n"
        "    r = r * fma(-0.5f * m, r * r, 1.5f);\n"
        "    r = r * fma(-0.5f * m, r * r, 1.5f);\n"
        "    float s = m * r;\n"
        "    s = fma(0.5f * r, fma(-s, s, m), s);\n"
        "    uint us = as_type<uint>(s);\n"
        "    int es = int((us >> 23u) & 0xFFu) + e_half;\n"
        "    us = (uint(es) << 23u) | (us & 0x007FFFFFu);\n"
        "    return as_type<float>(us);\n"
        "}\n"
        "static inline float gpu_logf_det(float x) {\n"
        "    uint u = as_type<uint>(x);\n"
        "    int e = int((u >> 23u) & 0xFFu) - 127;\n"
        "    uint mu = (u & 0x007FFFFFu) | 0x3F800000u;\n"
        "    float m = as_type<float>(mu);\n"
        "    if (m > 1.4142135623730951f) { m *= 0.5f; e += 1; }\n"
        "    float t = gpu_div_det(m - 1.0f, m + 1.0f);\n"
        "    float t2 = t * t;\n"
        "    float p = fma(t2, 0.11111111f, 0.14285714f);\n"
        "    p = fma(t2, p, 0.20000000f);\n"
        "    p = fma(t2, p, 0.33333334f);\n"
        "    p = fma(t2, p, 1.0f);\n"
        "    float r = 2.0f * t * p;\n"
        "    return fma(float(e), 0.69314718f, r);\n"
        "}\n"
        "static inline float2 gpu_sincos_u01_det(float u01) {\n"
        "    float qf = u01 * 4.0f;\n"
        "    uint qi = uint(qf);\n"
        "    uint q = qi & 3u;\n"
        "    float r = qf - float(qi);\n"
        "    float x = (r - 0.5f) * 1.57079637f;\n"
        "    float x2 = x * x;\n"
        "    float sp = fma(x2, 2.7557319e-6f, -1.9841270e-4f);\n"
        "    sp = fma(x2, sp, 8.3333338e-3f);\n"
        "    sp = fma(x2, sp, -1.6666667e-1f);\n"
        "    float sx = fma(x * x2, sp, x);\n"
        "    float cp = fma(x2, -2.7557319e-7f, 2.4801588e-5f);\n"
        "    cp = fma(x2, cp, -1.3888889e-3f);\n"
        "    cp = fma(x2, cp, 4.1666668e-2f);\n"
        "    cp = fma(x2, cp, -0.5f);\n"
        "    float cx = fma(x2, cp, 1.0f);\n"
        "    const float inv_s2 = 0.70710678f;\n"
        "    float s0 = (sx + cx) * inv_s2;\n"
        "    float c0 = (cx - sx) * inv_s2;\n"
        "    if (q == 0u) return float2(s0, c0);\n"
        "    if (q == 1u) return float2(c0, -s0);\n"
        "    if (q == 2u) return float2(-s0, -c0);\n"
        "    return float2(-c0, s0);\n"
        "}\n"
        "static inline float gpu_emc_eval_ex(float px, float ex_u, device const float *ftab,\n"
        "                                    uint nbins, float flen) {\n"
        "    if (nbins == 0u) return ex_u;\n"
        "    float s = gpu_div_det(px, flen) * float(nbins - 1u);\n"
        "    if (s <= 0.0f) return ftab[0];\n"
        "    if (s >= float(nbins - 1u)) return ftab[nbins - 1u];\n"
        "    uint i0 = uint(s);\n"
        "    float frac = s - float(i0);\n"
        "    return fma(frac, ftab[i0 + 1u] - ftab[i0], ftab[i0]);\n"
        "}\n"
        "\n"
        "kernel void semi_emc_val(\n"
        "    device const float *pos_in [[buffer(0)]],\n"
        "    device const float *k_in [[buffer(1)]],\n"
        "    device const float *ftab [[buffer(2)]],\n"
        "    device SemiStat *st [[buffer(3)]],\n"
        "    constant SemiEmcP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    if (p.n_field_bins > 0u) {\n"
        "        for (uint i = gid; i < p.n_field_bins; i += gsz) {\n"
        "            if (!isfinite(ftab[i])) loc |= ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    uint n3 = (p.p_end - p.p_start) * 3u;\n"
        "    ulong b3 = ulong(p.p_start) * 3u;\n"
        "    for (uint i = gid; i < n3; i += gsz) {\n"
        "        if (!isfinite(pos_in[b3 + i]) || !isfinite(k_in[b3 + i])) loc |= ST_NONFINITE;\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "kernel void semi_emc_solve(\n"
        "    device const float *pos_in [[buffer(0)]],\n"
        "    device const float *k_in [[buffer(1)]],\n"
        "    device const float *ftab [[buffer(2)]],\n"
        "    device float *pos_out [[buffer(3)]],\n"
        "    device float *k_out [[buffer(4)]],\n"
        "    device float *vel_out [[buffer(5)]],\n"
        "    device float *en_out [[buffer(6)]],\n"
        "    device uint *scat_out [[buffer(7)]],\n"
        "    device SemiStat *st [[buffer(8)]],\n"
        "    constant SemiEmcP &p [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint pid = p.p_start + gid;\n"
        "    if (pid >= p.p_end) return;\n"
        "    ulong i3 = ulong(pid) * 3u;\n"
        "    float px = pos_in[i3 + 0u], py = pos_in[i3 + 1u], pz = pos_in[i3 + 2u];\n"
        "    float kx = k_in[i3 + 0u], ky = k_in[i3 + 1u], kz = k_in[i3 + 2u];\n"
        "    uint n_scat = 0u;\n"
        "\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        float t_rem = p.dt_fs;\n"
        "        for (uint sub = 0u; sub < 16u && t_rem > 0.0f; sub++) {\n"
        "            uint4 rw = philox4x32_10(pid, step, sub, 0u, p.seed_lo, p.seed_hi);\n"
        "            float dt_f = gpu_div_det(-gpu_logf_det(gpu_upos_bits(rw.x)), p.g0);\n"
        "            bool do_scat = (dt_f < t_rem);\n"
        "            float dt = do_scat ? dt_f : t_rem;\n"
        "            float ex = gpu_emc_eval_ex(px, p.ex_u, ftab, p.n_field_bins, p.flen);\n"
        "            float dkx = -(ex * p.dk_pref) * dt;\n"
        "            float dky = -(p.ey_u * p.dk_pref) * dt;\n"
        "            float dkz = -(p.ez_u * p.dk_pref) * dt;\n"
        "            float kmx = fma(0.5f, dkx, kx);\n"
        "            float kmy = fma(0.5f, dky, ky);\n"
        "            float kmz = fma(0.5f, dkz, kz);\n"
        "            float km2 = fma(kmx, kmx, fma(kmy, kmy, kmz * kmz));\n"
        "            float gm = p.ck * km2;\n"
        "            float d_mid = gpu_sqrt_det(fma(4.0f * p.alpha, gm, 1.0f));\n"
        "            float v_fac = gpu_div_det(p.vel_pref * dt, d_mid);\n"
        "            px = fma(kmx, v_fac, px); py = fma(kmy, v_fac, py); pz = fma(kmz, v_fac, pz);\n"
        "            kx += dkx; ky += dky; kz += dkz;\n"
        "            t_rem = do_scat ? (t_rem - dt) : 0.0f;\n"
        "\n"
        "            if (do_scat) {\n"
        "                float k2 = fma(kx, kx, fma(ky, ky, kz * kz));\n"
        "                float gam = p.ck * k2;\n"
        "                float disc = gpu_sqrt_det(fma(4.0f * p.alpha, gam, 1.0f));\n"
        "                float en = gpu_div_det(2.0f * gam, 1.0f + disc);\n"
        "                float dos0 = gpu_sqrt_det(gam) * disc;\n"
        "                float g_ac = p.c_ac_t * dos0;\n"
        "                float g_o1a = 0.0f, g_o1e = 0.0f;\n"
        "                if (p.cop1_a > 0.0f) {\n"
        "                    float ea = en + p.hw1;\n"
        "                    float ga = ea * fma(p.alpha, ea, 1.0f);\n"
        "                    g_o1a = p.cop1_a * gpu_sqrt_det(ga) * fma(2.0f * p.alpha, ea, 1.0f);\n"
        "                }\n"
        "                if (p.cop1_e > 0.0f && en > p.hw1) {\n"
        "                    float ee = en - p.hw1;\n"
        "                    float ge = ee * fma(p.alpha, ee, 1.0f);\n"
        "                    g_o1e = p.cop1_e * gpu_sqrt_det(ge) * fma(2.0f * p.alpha, ee, 1.0f);\n"
        "                }\n"
        "                float g_o2a = 0.0f, g_o2e = 0.0f;\n"
        "                if (p.cop2_a > 0.0f) {\n"
        "                    float ea = en + p.hw2;\n"
        "                    float ga = ea * fma(p.alpha, ea, 1.0f);\n"
        "                    g_o2a = p.cop2_a * gpu_sqrt_det(ga) * fma(2.0f * p.alpha, ea, 1.0f);\n"
        "                }\n"
        "                if (p.cop2_e > 0.0f && en > p.hw2) {\n"
        "                    float ee = en - p.hw2;\n"
        "                    float ge = ee * fma(p.alpha, ee, 1.0f);\n"
        "                    g_o2e = p.cop2_e * gpu_sqrt_det(ge) * fma(2.0f * p.alpha, ee, 1.0f);\n"
        "                }\n"
        "                float g_imp = 0.0f;\n"
        "                if (p.c_imp > 0.0f) {\n"
        "                    g_imp = gpu_div_det(p.c_imp * dos0, p.beta2 * fma(4.0f, k2, p.beta2));\n"
        "                }\n"
        "                float g_tot = g_ac + g_o1a + g_o1e + g_o2a + g_o2e + g_imp;\n"
        "                float g_cap = (g_tot > p.g0) ? g_tot : p.g0;\n"
        "                float r_pick = gpu_u01_bits(rw.y) * g_cap;\n"
        "                if (r_pick < g_tot) {\n"
        "                    n_scat++;\n"
        "                    float u_th = gpu_u01_bits(rw.z);\n"
        "                    float2 sc_p = gpu_sincos_u01_det(gpu_u01_bits(rw.w));\n"
        "                    float s_phi = sc_p.x, c_phi = sc_p.y;\n"
        "                    float t1 = g_ac, t2 = t1 + g_o1a, t3 = t2 + g_o1e;\n"
        "                    float t4 = t3 + g_o2a, t5 = t4 + g_o2e;\n"
        "                    if (r_pick >= t5) {\n"
        "                        float kmag = gpu_sqrt_det(k2);\n"
        "                        if (kmag > 1.0e-12f) {\n"
        "                            float den_bh = fma(gpu_div_det(4.0f * k2, p.beta2), u_th, 1.0f);\n"
        "                            float cth = 1.0f - gpu_div_det(2.0f * (1.0f - u_th), den_bh);\n"
        "                            if (cth > 1.0f) cth = 1.0f;\n"
        "                            if (cth < -1.0f) cth = -1.0f;\n"
        "                            float sth = gpu_sqrt_det(fma(-cth, cth, 1.0f));\n"
        "                            float ux = gpu_div_det(kx, kmag);\n"
        "                            float uy = gpu_div_det(ky, kmag);\n"
        "                            float uz = gpu_div_det(kz, kmag);\n"
        "                            float p1x, p1y, p1z;\n"
        "                            if (fabs(uz) < 0.9f) {\n"
        "                                float pn = gpu_sqrt_det(fma(ux, ux, uy * uy));\n"
        "                                p1x = gpu_div_det(-uy, pn); p1y = gpu_div_det(ux, pn); p1z = 0.0f;\n"
        "                            } else {\n"
        "                                float pn = gpu_sqrt_det(fma(uy, uy, uz * uz));\n"
        "                                p1x = 0.0f; p1y = gpu_div_det(-uz, pn); p1z = gpu_div_det(uy, pn);\n"
        "                            }\n"
        "                            float p2x = fma(uy, p1z, -uz * p1y);\n"
        "                            float p2y = fma(uz, p1x, -ux * p1z);\n"
        "                            float p2z = fma(ux, p1y, -uy * p1x);\n"
        "                            float a1 = sth * c_phi, a2 = sth * s_phi;\n"
        "                            kx = kmag * fma(cth, ux, fma(a1, p1x, a2 * p2x));\n"
        "                            ky = kmag * fma(cth, uy, fma(a1, p1y, a2 * p2y));\n"
        "                            kz = kmag * fma(cth, uz, fma(a1, p1z, a2 * p2z));\n"
        "                        }\n"
        "                    } else {\n"
        "                        float en_new = en;\n"
        "                        if (r_pick < t1) en_new = en;\n"
        "                        else if (r_pick < t2) en_new = en + p.hw1;\n"
        "                        else if (r_pick < t3) en_new = en - p.hw1;\n"
        "                        else if (r_pick < t4) en_new = en + p.hw2;\n"
        "                        else en_new = en - p.hw2;\n"
        "                        if (en_new < 0.0f) en_new = 0.0f;\n"
        "                        float gam_n = en_new * fma(p.alpha, en_new, 1.0f);\n"
        "                        float kmag_n = gpu_sqrt_det(gpu_div_det(gam_n, p.ck));\n"
        "                        float cth = fma(2.0f, u_th, -1.0f);\n"
        "                        float sth = gpu_sqrt_det(fma(-cth, cth, 1.0f));\n"
        "                        kx = kmag_n * sth * c_phi;\n"
        "                        ky = kmag_n * sth * s_phi;\n"
        "                        kz = kmag_n * cth;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (t_rem > 0.0f) {\n"
        "            float ex = gpu_emc_eval_ex(px, p.ex_u, ftab, p.n_field_bins, p.flen);\n"
        "            float dkx = -(ex * p.dk_pref) * t_rem;\n"
        "            float dky = -(p.ey_u * p.dk_pref) * t_rem;\n"
        "            float dkz = -(p.ez_u * p.dk_pref) * t_rem;\n"
        "            float kmx = fma(0.5f, dkx, kx), kmy = fma(0.5f, dky, ky), kmz = fma(0.5f, dkz, kz);\n"
        "            float km2 = fma(kmx, kmx, fma(kmy, kmy, kmz * kmz));\n"
        "            float gm = p.ck * km2;\n"
        "            float d_mid = gpu_sqrt_det(fma(4.0f * p.alpha, gm, 1.0f));\n"
        "            float v_fac = gpu_div_det(p.vel_pref * t_rem, d_mid);\n"
        "            px = fma(kmx, v_fac, px); py = fma(kmy, v_fac, py); pz = fma(kmz, v_fac, pz);\n"
        "            kx += dkx; ky += dky; kz += dkz;\n"
        "        }\n"
        "    }\n"
        "    float k2f = fma(kx, kx, fma(ky, ky, kz * kz));\n"
        "    float gamf = p.ck * k2f;\n"
        "    float discf = gpu_sqrt_det(fma(4.0f * p.alpha, gamf, 1.0f));\n"
        "    float enf = gpu_div_det(2.0f * gamf, 1.0f + discf);\n"
        "    float vx = gpu_div_det(kx * p.vel_pref, discf);\n"
        "    float vy = gpu_div_det(ky * p.vel_pref, discf);\n"
        "    float vz = gpu_div_det(kz * p.vel_pref, discf);\n"
        "    if (!isfinite(px) || !isfinite(py) || !isfinite(pz) ||\n"
        "        !isfinite(kx) || !isfinite(ky) || !isfinite(kz) ||\n"
        "        !isfinite(enf) || !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {\n"
        "        set_st(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    pos_out[i3 + 0u] = px; pos_out[i3 + 1u] = py; pos_out[i3 + 2u] = pz;\n"
        "    k_out[i3 + 0u] = kx; k_out[i3 + 1u] = ky; k_out[i3 + 2u] = kz;\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        vel_out[i3 + 0u] = vx; vel_out[i3 + 1u] = vy; vel_out[i3 + 2u] = vz;\n"
        "    }\n"
        "    if ((p.mask & 2u) != 0u) en_out[pid] = enf;\n"
        "    if ((p.mask & 4u) != 0u) scat_out[pid] = n_scat;\n"
        "    if ((p.mask & 8u) != 0u && n_scat != 0u) {\n"
        "        atomic_fetch_add_explicit(&st->aux_count, n_scat, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 6: Hopkins SOCS EUV/DUV Photolithography & Adjoint OPC\n"
        "// -------------------------------------------------------------------\n"
        "struct SemiLithoP {\n"
        "    uint N, K, step_idx, n_steps;\n"
        "    uint rows_per_tg, tw_off, mask, batch;\n"
        "    float alpha, thresh, eta, lam;\n"
        "    float inv_n2, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "static inline uint swz16(uint i) { return i ^ (((i >> 4) ^ (i >> 8)) & 15u); }\n"
        "static inline float2 cmul2(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_tw(float2 a, float2 w, bool inv) {\n"
        "    float wi = inv ? -w.y : w.y;\n"
        "    return float2(fma(a.x, w.x, -a.y * wi), fma(a.x, wi, a.y * w.x));\n"
        "}\n"
        "static inline void r4_bf(thread float2 &x0, thread float2 &x1,\n"
        "                         thread float2 &x2, thread float2 &x3, bool inv) {\n"
        "    float2 a0 = x0 + x2, a1 = x0 - x2, a2 = x1 + x3, a3 = x1 - x3;\n"
        "    x0 = a0 + a2; x2 = a0 - a2;\n"
        "    if (!inv) { x1 = float2(a1.x + a3.y, a1.y - a3.x); x3 = float2(a1.x - a3.y, a1.y + a3.x); }\n"
        "    else { x1 = float2(a1.x - a3.y, a1.y + a3.x); x3 = float2(a1.x + a3.y, a1.y - a3.x); }\n"
        "}\n"
        "static inline void r8_bf(thread float2 &x0, thread float2 &x1, thread float2 &x2, thread float2 &x3,\n"
        "                         thread float2 &x4, thread float2 &x5, thread float2 &x6, thread float2 &x7, bool inv) {\n"
        "    const float c8 = 0.7071067811865475f;\n"
        "    float2 a0 = x0, a1 = x2, a2 = x4, a3 = x6; r4_bf(a0, a1, a2, a3, inv);\n"
        "    float2 b0 = x1, b1 = x3, b2 = x5, b3 = x7; r4_bf(b0, b1, b2, b3, inv);\n"
        "    x0 = a0 + b0; x4 = a0 - b0;\n"
        "    float2 t1, t2, t3;\n"
        "    if (!inv) {\n"
        "        t1 = float2((b1.x + b1.y) * c8, (b1.y - b1.x) * c8);\n"
        "        t2 = float2(b2.y, -b2.x);\n"
        "        t3 = float2((b3.y - b3.x) * c8, -(b3.x + b3.y) * c8);\n"
        "    } else {\n"
        "        t1 = float2((b1.x - b1.y) * c8, (b1.x + b1.y) * c8);\n"
        "        t2 = float2(-b2.y, b2.x);\n"
        "        t3 = float2(-(b3.x + b3.y) * c8, (b3.x - b3.y) * c8);\n"
        "    }\n"
        "    x1 = a1 + t1; x5 = a1 - t1; x2 = a2 + t2; x6 = a2 - t2; x3 = a3 + t3; x7 = a3 - t3;\n"
        "}\n"
        "static inline void r16_bf(\n"
        "    thread float2 &x0, thread float2 &x1, thread float2 &x2, thread float2 &x3,\n"
        "    thread float2 &x4, thread float2 &x5, thread float2 &x6, thread float2 &x7,\n"
        "    thread float2 &x8, thread float2 &x9, thread float2 &x10, thread float2 &x11,\n"
        "    thread float2 &x12, thread float2 &x13, thread float2 &x14, thread float2 &x15, bool inv) {\n"
        "    r4_bf(x0, x4, x8, x12, inv); r4_bf(x1, x5, x9, x13, inv);\n"
        "    r4_bf(x2, x6, x10, x14, inv); r4_bf(x3, x7, x11, x15, inv);\n"
        "    const float c1 = 0.9238795325112867f, c2 = 0.7071067811865475f;\n"
        "    if (!inv) {\n"
        "        const float s1 = -0.3826834323650898f;\n"
        "        x5 = cmul2(x5, float2(c1, s1)); x6 = float2((x6.x + x6.y) * c2, (x6.y - x6.x) * c2);\n"
        "        x7 = cmul2(x7, float2(-s1, -c1)); x9 = float2((x9.x + x9.y) * c2, (x9.y - x9.x) * c2);\n"
        "        x10 = float2(x10.y, -x10.x); x11 = float2((x11.y - x11.x) * c2, -(x11.x + x11.y) * c2);\n"
        "        x13 = cmul2(x13, float2(-s1, -c1)); x14 = float2((x14.y - x14.x) * c2, -(x14.x + x14.y) * c2);\n"
        "        x15 = cmul2(x15, float2(-c1, -s1));\n"
        "    } else {\n"
        "        const float s1 = 0.3826834323650898f;\n"
        "        x5 = cmul2(x5, float2(c1, s1)); x6 = float2((x6.x - x6.y) * c2, (x6.x + x6.y) * c2);\n"
        "        x7 = cmul2(x7, float2(s1, c1)); x9 = float2((x9.x - x9.y) * c2, (x9.x + x9.y) * c2);\n"
        "        x10 = float2(-x10.y, x10.x); x11 = float2(-(x11.x + x11.y) * c2, (x11.x - x11.y) * c2);\n"
        "        x13 = cmul2(x13, float2(s1, c1)); x14 = float2(-(x14.x + x14.y) * c2, (x14.x - x14.y) * c2);\n"
        "        x15 = cmul2(x15, float2(-c1, -s1));\n"
        "    }\n"
        "    r4_bf(x0, x1, x2, x3, inv); r4_bf(x4, x5, x6, x7, inv);\n"
        "    r4_bf(x8, x9, x10, x11, inv); r4_bf(x12, x13, x14, x15, inv);\n"
        "    float2 t;\n"
        "    t=x1;x1=x4;x4=t; t=x2;x2=x8;x8=t; t=x3;x3=x12;x12=t;\n"
        "    t=x6;x6=x9;x9=t; t=x7;x7=x13;x13=t; t=x11;x11=x14;x14=t;\n"
        "}\n"
        "static inline void st_r4(threadgroup float2 *sm, uint base, uint N, uint M, uint S,\n"
        "                         uint t, constant float2 *tw, bool inv) {\n"
        "    uint nbf = N >> 2u, mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M, r = t & (M - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M + r)];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M + r)];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M + r)];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M + r)];\n"
        "        if (M > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1 = cmul_tw(v1, tw[(1u * step) & mask], inv);\n"
        "            v2 = cmul_tw(v2, tw[(2u * step) & mask], inv);\n"
        "            v3 = cmul_tw(v3, tw[(3u * step) & mask], inv);\n"
        "        }\n"
        "        r4_bf(v0, v1, v2, v3, inv);\n"
        "        ob = j * (4u * M) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M)] = v0; sm[base + swz16(ob + 1u * M)] = v1;\n"
        "        sm[base + swz16(ob + 2u * M)] = v2; sm[base + swz16(ob + 3u * M)] = v3;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void st_r8(threadgroup float2 *sm, uint base, uint N, uint M, uint S,\n"
        "                         uint t, constant float2 *tw, bool inv) {\n"
        "    uint nbf = N >> 3u, mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M, r = t & (M - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M + r)]; v1 = sm[base + swz16((j + 1u * S) * M + r)];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M + r)]; v3 = sm[base + swz16((j + 3u * S) * M + r)];\n"
        "        v4 = sm[base + swz16((j + 4u * S) * M + r)]; v5 = sm[base + swz16((j + 5u * S) * M + r)];\n"
        "        v6 = sm[base + swz16((j + 6u * S) * M + r)]; v7 = sm[base + swz16((j + 7u * S) * M + r)];\n"
        "        if (M > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1 = cmul_tw(v1, tw[(1u * step) & mask], inv); v2 = cmul_tw(v2, tw[(2u * step) & mask], inv);\n"
        "            v3 = cmul_tw(v3, tw[(3u * step) & mask], inv); v4 = cmul_tw(v4, tw[(4u * step) & mask], inv);\n"
        "            v5 = cmul_tw(v5, tw[(5u * step) & mask], inv); v6 = cmul_tw(v6, tw[(6u * step) & mask], inv);\n"
        "            v7 = cmul_tw(v7, tw[(7u * step) & mask], inv);\n"
        "        }\n"
        "        r8_bf(v0,v1,v2,v3,v4,v5,v6,v7,inv);\n"
        "        ob = j * (8u * M) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M)] = v0; sm[base + swz16(ob + 1u * M)] = v1;\n"
        "        sm[base + swz16(ob + 2u * M)] = v2; sm[base + swz16(ob + 3u * M)] = v3;\n"
        "        sm[base + swz16(ob + 4u * M)] = v4; sm[base + swz16(ob + 5u * M)] = v5;\n"
        "        sm[base + swz16(ob + 6u * M)] = v6; sm[base + swz16(ob + 7u * M)] = v7;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void st_r16(threadgroup float2 *sm, uint base, uint N, uint M, uint S,\n"
        "                          uint t, constant float2 *tw, bool inv) {\n"
        "    uint nbf = N >> 4u, mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M, r = t & (M - 1u);\n"
        "        v0=sm[base+swz16((j+0u*S)*M+r)]; v1=sm[base+swz16((j+1u*S)*M+r)];\n"
        "        v2=sm[base+swz16((j+2u*S)*M+r)]; v3=sm[base+swz16((j+3u*S)*M+r)];\n"
        "        v4=sm[base+swz16((j+4u*S)*M+r)]; v5=sm[base+swz16((j+5u*S)*M+r)];\n"
        "        v6=sm[base+swz16((j+6u*S)*M+r)]; v7=sm[base+swz16((j+7u*S)*M+r)];\n"
        "        v8=sm[base+swz16((j+8u*S)*M+r)]; v9=sm[base+swz16((j+9u*S)*M+r)];\n"
        "        v10=sm[base+swz16((j+10u*S)*M+r)]; v11=sm[base+swz16((j+11u*S)*M+r)];\n"
        "        v12=sm[base+swz16((j+12u*S)*M+r)]; v13=sm[base+swz16((j+13u*S)*M+r)];\n"
        "        v14=sm[base+swz16((j+14u*S)*M+r)]; v15=sm[base+swz16((j+15u*S)*M+r)];\n"
        "        if (M > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1=cmul_tw(v1,tw[(1u*step)&mask],inv); v2=cmul_tw(v2,tw[(2u*step)&mask],inv);\n"
        "            v3=cmul_tw(v3,tw[(3u*step)&mask],inv); v4=cmul_tw(v4,tw[(4u*step)&mask],inv);\n"
        "            v5=cmul_tw(v5,tw[(5u*step)&mask],inv); v6=cmul_tw(v6,tw[(6u*step)&mask],inv);\n"
        "            v7=cmul_tw(v7,tw[(7u*step)&mask],inv); v8=cmul_tw(v8,tw[(8u*step)&mask],inv);\n"
        "            v9=cmul_tw(v9,tw[(9u*step)&mask],inv); v10=cmul_tw(v10,tw[(10u*step)&mask],inv);\n"
        "            v11=cmul_tw(v11,tw[(11u*step)&mask],inv); v12=cmul_tw(v12,tw[(12u*step)&mask],inv);\n"
        "            v13=cmul_tw(v13,tw[(13u*step)&mask],inv); v14=cmul_tw(v14,tw[(14u*step)&mask],inv);\n"
        "            v15=cmul_tw(v15,tw[(15u*step)&mask],inv);\n"
        "        }\n"
        "        r16_bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,inv);\n"
        "        ob = j * (16u * M) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base+swz16(ob+0u*M)]=v0; sm[base+swz16(ob+1u*M)]=v1;\n"
        "        sm[base+swz16(ob+2u*M)]=v2; sm[base+swz16(ob+3u*M)]=v3;\n"
        "        sm[base+swz16(ob+4u*M)]=v4; sm[base+swz16(ob+5u*M)]=v5;\n"
        "        sm[base+swz16(ob+6u*M)]=v6; sm[base+swz16(ob+7u*M)]=v7;\n"
        "        sm[base+swz16(ob+8u*M)]=v8; sm[base+swz16(ob+9u*M)]=v9;\n"
        "        sm[base+swz16(ob+10u*M)]=v10; sm[base+swz16(ob+11u*M)]=v11;\n"
        "        sm[base+swz16(ob+12u*M)]=v12; sm[base+swz16(ob+13u*M)]=v13;\n"
        "        sm[base+swz16(ob+14u*M)]=v14; sm[base+swz16(ob+15u*M)]=v15;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void fft_c2c_sm(threadgroup float2 *sm, uint base, uint N,\n"
        "                              uint t, constant float2 *tw, bool inv) {\n"
        "    if (N == 16u) { st_r16(sm, base, 16u, 1u, 1u, t, tw, inv); }\n"
        "    else if (N == 32u) { st_r8(sm, base, 32u, 1u, 4u, t, tw, inv); st_r4(sm, base, 32u, 8u, 1u, t, tw, inv); }\n"
        "    else if (N == 64u) { st_r8(sm, base, 64u, 1u, 8u, t, tw, inv); st_r8(sm, base, 64u, 8u, 1u, t, tw, inv); }\n"
        "    else if (N == 128u) { st_r16(sm, base, 128u, 1u, 8u, t, tw, inv); st_r8(sm, base, 128u, 16u, 1u, t, tw, inv); }\n"
        "    else if (N == 256u) { st_r16(sm, base, 256u, 1u, 16u, t, tw, inv); st_r16(sm, base, 256u, 16u, 1u, t, tw, inv); }\n"
        "    else if (N == 512u) { st_r8(sm, base, 512u, 1u, 64u, t, tw, inv); st_r8(sm, base, 512u, 8u, 8u, t, tw, inv); st_r8(sm, base, 512u, 64u, 1u, t, tw, inv); }\n"
        "    else if (N == 1024u) { st_r8(sm, base, 1024u, 1u, 128u, t, tw, inv); st_r8(sm, base, 1024u, 8u, 16u, t, tw, inv); st_r16(sm, base, 1024u, 64u, 1u, t, tw, inv); }\n"
        "    else { st_r8(sm, base, 2048u, 1u, 256u, t, tw, inv); st_r16(sm, base, 2048u, 8u, 16u, t, tw, inv); st_r16(sm, base, 2048u, 128u, 1u, t, tw, inv); }\n"
        "}\n"
        "\n"
        "kernel void semi_litho_val(\n"
        "    device const float *mask_in [[buffer(0)]],\n"
        "    device const float *target_in [[buffer(1)]],\n"
        "    device const float *kern_in [[buffer(2)]],\n"
        "    device const float *w_in [[buffer(3)]],\n"
        "    device float *mask_out [[buffer(4)]],\n"
        "    device SemiStat *st [[buffer(5)]],\n"
        "    constant SemiLithoP &p [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    uint pix = p.N * p.N;\n"
        "    for (uint i = gid; i < pix; i += gsz) {\n"
        "        float m = mask_in[i], t = target_in[i];\n"
        "        if (!isfinite(m) || !isfinite(t)) loc |= ST_NONFINITE;\n"
        "        mask_out[i] = m;\n"
        "    }\n"
        "    uint kn = p.K * pix * 2u;\n"
        "    for (uint i = gid; i < kn; i += gsz) {\n"
        "        if (!isfinite(kern_in[i])) loc |= ST_NONFINITE;\n"
        "    }\n"
        "    for (uint k = gid; k < p.K; k += gsz) {\n"
        "        float w = w_in[k];\n"
        "        if (!isfinite(w)) loc |= ST_NONFINITE;\n"
        "        else if (w < 0.0f) loc |= ST_RANGE;\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "// Pass 1: Real-to-complex row forward FFT of mask M -> buf_mh.\n"
        "kernel void semi_litho_r_row_fft(\n"
        "    device const float *in_r [[buffer(0)]],\n"
        "    device float2 *out_c [[buffer(1)]],\n"
        "    constant float2 *tw_all [[buffer(2)]],\n"
        "    device SemiStat *st [[buffer(3)]],\n"
        "    constant SemiLithoP &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row = tgid * R + rl;\n"
        "    uint N = P.N, base = rl * N;\n"
        "    bool act = (row < N);\n"
        "    if (act) {\n"
        "        device const float *xi = in_r + ulong(row) * N;\n"
        "        for (uint j = t; j < N; j += t_row) sm[base + swz16(j)] = float2(xi[j], 0.0f);\n"
        "    } else {\n"
        "        for (uint j = t; j < N; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, N, t, tw_all + P.tw_off, false);\n"
        "    if (act) {\n"
        "        device float2 *xo = out_c + ulong(row) * N;\n"
        "        for (uint j = t; j < N; j += t_row) xo[j] = sm[base + swz16(j)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 2: Zero-transpose coalesced K_cols column forward FFT of buf_mh in-place.\n"
        "kernel void semi_litho_col_fft_1(\n"
        "    device float2 *buf [[buffer(0)]],\n"
        "    constant float2 *tw_all [[buffer(1)]],\n"
        "    device SemiStat *st [[buffer(2)]],\n"
        "    constant SemiLithoP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint Kc = P.batch, t_col = T / Kc;\n"
        "    uint cl = tid & (Kc - 1u), t = tid / Kc;\n"
        "    uint col = tgid * Kc + cl, N = P.N, base = cl * N;\n"
        "    bool act = (col < N);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < N; y += t_col) sm[base + swz16(y)] = buf[ulong(y) * N + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < N; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, N, t, tw_all + P.tw_off, false);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < N; y += t_col) buf[ulong(y) * N + col] = sm[base + swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 3: Batched all-K H_k * M_hat + Row IFFT -> buf_ek.\n"
        "kernel void semi_litho_mul_hk_row_ifft(\n"
        "    device const float2 *m_hat [[buffer(0)]],\n"
        "    device const float2 *hk_all [[buffer(1)]],\n"
        "    device float2 *out_c [[buffer(2)]],\n"
        "    constant float2 *tw_all [[buffer(3)]],\n"
        "    device SemiStat *st [[buffer(4)]],\n"
        "    constant SemiLithoP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row = tgid * R + rl;\n"
        "    uint N = P.N, total_rows = P.K * N, base = rl * N;\n"
        "    bool act = (row < total_rows);\n"
        "    if (act) {\n"
        "        uint y = row & (N - 1u);\n"
        "        device const float2 *mh = m_hat + ulong(y) * N;\n"
        "        device const float2 *hk = hk_all + ulong(row) * N;\n"
        "        for (uint j = t; j < N; j += t_row) sm[base + swz16(j)] = cmul2(hk[j], mh[j]);\n"
        "    } else {\n"
        "        for (uint j = t; j < N; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, N, t, tw_all + P.tw_off, true);\n"
        "    if (act) {\n"
        "        device float2 *xo = out_c + ulong(row) * N;\n"
        "        for (uint j = t; j < N; j += t_row) xo[j] = sm[base + swz16(j)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 4: Zero-transpose fused all-K Col IFFT (1/N^2) + Aerial I + Resist R + g_I + Col FFT(g_I * E_k).\n"
        "kernel void semi_litho_col_ifft_aer_gi_col_fft(\n"
        "    device float2 *ek_all [[buffer(0)]],\n"
        "    device const float *w_in [[buffer(1)]],\n"
        "    device const float *tgt_in [[buffer(2)]],\n"
        "    device float *aer_out [[buffer(3)]],\n"
        "    device float *res_out [[buffer(4)]],\n"
        "    constant float2 *tw_all [[buffer(5)]],\n"
        "    device SemiStat *st [[buffer(6)]],\n"
        "    constant SemiLithoP &P [[buffer(7)]],\n"
        "    constant uint &need_grad [[buffer(8)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint Kc = P.batch, t_col = T / Kc;\n"
        "    uint cl = tid & (Kc - 1u), t = tid / Kc;\n"
        "    uint col = tgid * Kc + cl, N = P.N, base = cl * N;\n"
        "    ulong pix = ulong(N) * ulong(N);\n"
        "    bool act = (col < N);\n"
        "    float aer_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
        "    float sc = P.inv_n2;\n"
        "    for (uint k = 0u; k < P.K; k++) {\n"
        "        device float2 *ek = ek_all + ulong(k) * pix + col;\n"
        "        if (act) {\n"
        "            for (uint y = t; y < N; y += t_col) sm[base + swz16(y)] = ek[ulong(y) * N];\n"
        "        } else {\n"
        "            for (uint y = t; y < N; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm, base, N, t, tw_all + P.tw_off, true);\n"
        "        if (act) {\n"
        "            float wk = w_in[k];\n"
        "            uint ri = 0u;\n"
        "            for (uint y = t; y < N; y += t_col, ri++) {\n"
        "                float2 e = sm[base + swz16(y)] * sc;\n"
        "                if (need_grad != 0u) ek[ulong(y) * N] = e;\n"
        "                aer_r[ri] = fma(wk, fma(e.x, e.x, e.y * e.y), aer_r[ri]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (act) {\n"
        "        bool bad = false;\n"
        "        uint ri = 0u;\n"
        "        for (uint y = t; y < N; y += t_col, ri++) {\n"
        "            ulong id = ulong(y) * N + col;\n"
        "            float iv = aer_r[ri];\n"
        "            if (!isfinite(iv)) { bad = true; continue; }\n"
        "            aer_out[id] = iv;\n"
        "            float z = P.alpha * (iv - P.thresh);\n"
        "            float rv = (z >= 0.0f) ? (1.0f / (1.0f + exp(-z))) : (exp(z) / (1.0f + exp(z)));\n"
        "            res_out[id] = rv;\n"
        "            float diff = rv - tgt_in[id];\n"
        "            aer_r[ri] = P.alpha * diff * rv * (1.0f - rv);\n"
        "        }\n"
        "        if (bad) set_st(st, ST_NONFINITE);\n"
        "    }\n"
        "    if (need_grad == 0u) return;\n"
        "    for (uint k = 0u; k < P.K; k++) {\n"
        "        device float2 *ek = ek_all + ulong(k) * pix + col;\n"
        "        if (act) {\n"
        "            uint ri = 0u;\n"
        "            for (uint y = t; y < N; y += t_col, ri++) {\n"
        "                sm[base + swz16(y)] = ek[ulong(y) * N] * aer_r[ri];\n"
        "            }\n"
        "        } else {\n"
        "            for (uint y = t; y < N; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm, base, N, t, tw_all + P.tw_off, false);\n"
        "        if (act) {\n"
        "            for (uint y = t; y < N; y += t_col) ek[ulong(y) * N] = sm[base + swz16(y)];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 5: 100% row-coalesced fused all-K Row FFT(V_k) + sum_k mu_k conj(H_k) G_k + Row IFFT(A_hat) * inv_n2.\n"
        "kernel void semi_litho_row_adjoint_fused(\n"
        "    device const float2 *vk_all [[buffer(0)]],\n"
        "    device const float2 *hk_all [[buffer(1)]],\n"
        "    device const float *w_in [[buffer(2)]],\n"
        "    device float2 *a_row [[buffer(3)]],\n"
        "    constant float2 *tw_all [[buffer(4)]],\n"
        "    device SemiStat *st [[buffer(5)]],\n"
        "    constant SemiLithoP &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint fy = tgid * R + rl, N = P.N, base = rl * N;\n"
        "    ulong pix = ulong(N) * ulong(N);\n"
        "    bool act = (fy < N);\n"
        "    float2 acc[8];\n"
        "    for (uint i = 0u; i < 8u; i++) acc[i] = float2(0.0f);\n"
        "    for (uint k = 0u; k < P.K; k++) {\n"
        "        ulong row_off = ulong(k) * pix + ulong(fy) * N;\n"
        "        if (act) {\n"
        "            device const float2 *vk = vk_all + row_off;\n"
        "            for (uint x = t; x < N; x += t_row) sm[base + swz16(x)] = vk[x];\n"
        "        } else {\n"
        "            for (uint x = t; x < N; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm, base, N, t, tw_all + P.tw_off, false);\n"
        "        if (act) {\n"
        "            float wk = w_in[k];\n"
        "            device const float2 *hk = hk_all + row_off;\n"
        "            uint ri = 0u;\n"
        "            for (uint x = t; x < N; x += t_row, ri++) {\n"
        "                float2 g = sm[base + swz16(x)];\n"
        "                float2 h = hk[x];\n"
        "                float pr = fma(h.x, g.x, h.y * g.y);\n"
        "                float pi = fma(h.x, g.y, -h.y * g.x);\n"
        "                acc[ri].x = fma(wk, pr, acc[ri].x);\n"
        "                acc[ri].y = fma(wk, pi, acc[ri].y);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (act) {\n"
        "        uint ri = 0u;\n"
        "        for (uint x = t; x < N; x += t_row, ri++) sm[base + swz16(x)] = acc[ri];\n"
        "    } else {\n"
        "        for (uint x = t; x < N; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, N, t, tw_all + P.tw_off, true);\n"
        "    if (act) {\n"
        "        float sc = P.inv_n2;\n"
        "        device float2 *ao = a_row + ulong(fy) * N;\n"
        "        for (uint x = t; x < N; x += t_row) ao[x] = sm[base + swz16(x)] * sc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 6: Fused Col IFFT(A_row) + Tikhonov Laplacian + Mask update / grad_out.\n"
        "kernel void semi_litho_col_ifft_mask_step(\n"
        "    device const float2 *a_row [[buffer(0)]],\n"
        "    device const float *m_cur [[buffer(1)]],\n"
        "    device float *m_nxt [[buffer(2)]],\n"
        "    device float *grad_out [[buffer(3)]],\n"
        "    constant float2 *tw_all [[buffer(4)]],\n"
        "    device SemiStat *st [[buffer(5)]],\n"
        "    constant SemiLithoP &P [[buffer(6)]],\n"
        "    constant uint &write_grad_only [[buffer(7)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    uint Kc = P.batch, t_col = T / Kc;\n"
        "    uint cl = tid & (Kc - 1u), t = tid / Kc;\n"
        "    uint col = tgid * Kc + cl, N = P.N, mn = N - 1u, base = cl * N;\n"
        "    bool act = (col < N);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < N; y += t_col) sm[base + swz16(y)] = a_row[ulong(y) * N + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < N; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, N, t, tw_all + P.tw_off, true);\n"
        "    if (act) {\n"
        "        uint xm = (col - 1u) & mn, xp = (col + 1u) & mn;\n"
        "        bool bad = false;\n"
        "        for (uint y = t; y < N; y += t_col) {\n"
        "            ulong r0 = ulong(y) * N;\n"
        "            ulong id = r0 + col;\n"
        "            float g = 2.0f * sm[base + swz16(y)].x;\n"
        "            if (P.lam > 0.0f) {\n"
        "                ulong rm = ulong((y - 1u) & mn) * N;\n"
        "                ulong rp = ulong((y + 1u) & mn) * N;\n"
        "                float mc = m_cur[id];\n"
        "                float lap = m_cur[r0 + xm] + m_cur[r0 + xp] +\n"
        "                            m_cur[rm + col] + m_cur[rp + col] - 4.0f * mc;\n"
        "                g = fma(-P.lam, lap, g);\n"
        "            }\n"
        "            if (!isfinite(g)) { bad = true; continue; }\n"
        "            if (write_grad_only != 0u) {\n"
        "                grad_out[id] = g;\n"
        "            } else {\n"
        "                float mv = fma(-P.eta, g, m_cur[id]);\n"
        "                if (!isfinite(mv)) { bad = true; continue; }\n"
        "                if ((P.mask & 1u) == 0u) mv = clamp(mv, 0.0f, 1.0f);\n"
        "                m_nxt[id] = mv;\n"
        "            }\n"
        "        }\n"
        "        if (bad) set_st(st, ST_NONFINITE);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void semi_litho_loss_red(\n"
        "    device const float *res_t [[buffer(0)]],\n"
        "    device const float *tgt_t [[buffer(1)]],\n"
        "    device const float *m_cur [[buffer(2)]],\n"
        "    device const float *aer_t [[buffer(3)]],\n"
        "    device float *loss_out [[buffer(4)]],\n"
        "    device SemiStat *st [[buffer(5)]],\n"
        "    constant SemiLithoP &P [[buffer(6)]],\n"
        "    constant uint &step_s [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st_failed(st)) return;\n"
        "    threadgroup df2 sm_l[256], sm_i[256];\n"
        "    uint N = P.N, pix = N * N, mn = N - 1u;\n"
        "    df2 acc_l = df_make(0.0f), acc_i = df_make(0.0f);\n"
        "    for (uint id = tid; id < pix; id += 256u) {\n"
        "        float d = res_t[id] - tgt_t[id];\n"
        "        acc_l = df_add(acc_l, df_make(0.5f * d * d));\n"
        "        if (step_s == P.n_steps) acc_i = df_add(acc_i, df_make(aer_t[id]));\n"
        "        if (P.lam > 0.0f) {\n"
        "            uint y = id / N, x = id - y * N;\n"
        "            float mc = m_cur[id];\n"
        "            float dxm = m_cur[y * N + ((x + 1u) & mn)] - mc;\n"
        "            float dym = m_cur[((y + 1u) & mn) * N + x] - mc;\n"
        "            acc_l = df_add(acc_l, df_make(0.5f * P.lam * fma(dxm, dxm, dym * dym)));\n"
        "        }\n"
        "    }\n"
        "    sm_l[tid] = acc_l; sm_i[tid] = acc_i;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_l[tid] = df_add(sm_l[tid], sm_l[tid + off]);\n"
        "            sm_i[tid] = df_add(sm_i[tid], sm_i[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float lv = sm_l[0].hi + sm_l[0].lo;\n"
        "        if ((P.mask & 4u) != 0u) loss_out[step_s] = lv;\n"
        "        if (step_s == P.n_steps) {\n"
        "            st->total_val = lv;\n"
        "            st->aux_val = sm_i[0].hi + sm_i[0].lo;\n"
        "            max_it(st, P.n_steps);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Pipeline Cache, Twiddle Table, Scratch Pool & HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY_F32,
    K_DD_VAL_INIT,
    K_DD_POISSON_RB,
    K_DD_CONT_RB,
    K_DD_CURRENTS,
    K_DD_TERM_DENORM,
    K_DD_SCALE_OUT,
    K_SP_VAL,
    K_SP_SOLVE,
    K_NEGF_VAL,
    K_NEGF_RGF_TILE,
    K_NEGF_REDUCE,
    K_DIFF_VAL_IMP,
    K_DIFF_STEP,
    K_DIFF_DOSE_RED,
    K_EMC_VAL,
    K_EMC_SOLVE,
    K_LITHO_VAL,
    K_LITHO_R_ROW_FFT,
    K_LITHO_COL_FFT_1,
    K_LITHO_MUL_HK_IFFT,
    K_LITHO_COL_IFFT_AER_GI_FFT,
    K_LITHO_ROW_ADJOINT,
    K_LITHO_COL_MASK_STEP,
    K_LITHO_LOSS_RED,
    K_COUNT
};

static const char *const k_semi_names[K_COUNT] = {
    "semi_zero_u32",                      "semi_summary_f32",
    "semi_dd_val_init",                   "semi_dd_poisson_rb",
    "semi_dd_cont_rb",                    "semi_dd_currents",
    "semi_dd_term_denorm",                "semi_dd_scale_out",
    "semi_sp_val",                        "semi_sp_solve",
    "semi_negf_val",                      "semi_negf_rgf_tile",
    "semi_negf_reduce",                   "semi_diff_val_implant",
    "semi_diff_step",                     "semi_diff_dose_red",
    "semi_emc_val",                       "semi_emc_solve",
    "semi_litho_val",                     "semi_litho_r_row_fft",
    "semi_litho_col_fft_1",               "semi_litho_mul_hk_row_ifft",
    "semi_litho_col_ifft_aer_gi_col_fft", "semi_litho_row_adjoint_fused",
    "semi_litho_col_ifft_mask_step",      "semi_litho_loss_red",
};

typedef struct semi_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    id<MTLBuffer> tw_buf;
    uint32_t tw_off[12]; // lg in [4..11] -> N in [16..2048]
    struct semi_gpu_cache *next;
} semi_gpu_cache;

static pthread_mutex_t g_semi_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static semi_gpu_cache *g_semi_cache_head = NULL;

static void clear_semi_cache(semi_gpu_cache *c)
{
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->tw_buf = nil;
    c->lib = nil;
    c->dev = nil;
}

static semi_gpu_cache *get_semi_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_semi_cache_lock);
    for (semi_gpu_cache *c = g_semi_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_semi_cache_lock);
            return c;
        }
    }
    NSString *src = [NSString stringWithFormat:@"%@%@%@",
                                               semi_metal_source_part1(),
                                               semi_metal_source_part2(),
                                               semi_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile semi Metal library");
        pthread_mutex_unlock(&g_semi_cache_lock);
        return NULL;
    }
    semi_gpu_cache *node = (semi_gpu_cache *)calloc(1u, sizeof(semi_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating semi GPU cache");
        pthread_mutex_unlock(&g_semi_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_semi_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing semi Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build semi compute pipeline");
            ok = 0;
            break;
        }
    }
    // Precompute FFT twiddle table for N = 16 .. 2048 (sum = 4080 float2 = 32640 B)
    uint32_t total_tw = 0u;
    for (uint32_t lg = 4u; lg <= 11u; lg++) {
        node->tw_off[lg] = total_tw;
        total_tw += (1u << lg);
    }
    if (ok) {
        node->tw_buf = [dev newBufferWithLength:(size_t)total_tw * 2u * sizeof(float)
                                        options:MTLResourceStorageModeShared];
        if (node->tw_buf == nil) {
            set_msg(msg, msz, "failed to allocate semi FFT twiddle table");
            ok = 0;
        } else {
            float *tw = (float *)node->tw_buf.contents;
            for (uint32_t lg = 4u; lg <= 11u; lg++) {
                uint32_t N = 1u << lg;
                float *dst = tw + (size_t)node->tw_off[lg] * 2u;
                for (uint32_t k = 0u; k < N; k++) {
                    double ang = -SEMI_TWO_PI * (double)k / (double)N;
                    dst[k * 2u + 0u] = (float)cos(ang);
                    dst[k * 2u + 1u] = (float)sin(ang);
                }
            }
        }
    }
    if (!ok) {
        clear_semi_cache(node);
        free(node);
        pthread_mutex_unlock(&g_semi_cache_lock);
        return NULL;
    }
    node->next = g_semi_cache_head;
    g_semi_cache_head = node;
    pthread_mutex_unlock(&g_semi_cache_lock);
    return node;
}

static inline int pso_fits(const semi_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const semi_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

enum { SC_0 = 0, SC_1, SC_2, SC_3, SC_4, SC_5, SC_6, SC_DUMMY, SC_PRIV_COUNT };
enum { SH_STAT = 0, SH_COUNT };

typedef struct semi_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} semi_need;

@interface BmSemiScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmSemiScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmSemiScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSemiScratch *> *_free;
}
- (BmSemiScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmSemiScratch *)sc;
@end

@implementation BmSemiScratchPool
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
- (BmSemiScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmSemiScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmSemiScratch *cand = _free[i];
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
    BmSemiScratch *sc = [[BmSemiScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmSemiScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < SEMI_POOL_KEEP) {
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

static int sc_prepare(BmSemiScratch *sc, id<MTLDevice> dev,
                      const semi_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > SEMI_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > SEMI_SCRATCH_MAX_TOTAL - total) return 0;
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
    SEMIOP_SP = 0,
    SEMIOP_NEGF = 1,
    SEMIOP_EMC = 2,
    SEMIOP_COUNT = 3
};

#define SEMI_HETERO_SLOTS 8u

typedef struct semi_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} semi_hetero_track;

struct bm_gpu_semi {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    semi_gpu_cache *cache;
    BmSemiScratchPool *pool;
    bm_semi_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    semi_hetero_track tracks[SEMIOP_COUNT][SEMI_HETERO_SLOTS];
    uint32_t next_evict[SEMIOP_COUNT];
};

static pthread_mutex_t g_semi_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static semi_gpu_cache *lazy_cache_build(bm_gpu_semi *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    semi_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_semi_build_lock);
    if (c->cache == NULL) {
        semi_gpu_cache *built = get_semi_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    semi_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_semi_build_lock);
    return out;
}

static semi_gpu_cache *lazy_cache_get(const bm_gpu_semi *ctx_in)
{
    return lazy_cache_build((bm_gpu_semi *)ctx_in, NULL, 0u);
}

static inline uint64_t semi_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static semi_hetero_track *hetero_find_locked(bm_gpu_semi *ctx, uint32_t op,
                                             uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < SEMI_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % SEMI_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    semi_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

// Mutex-locked split_override read + rate-gated HETERO solo probes.
static double hetero_choose_frac(bm_gpu_semi *ctx, uint32_t op, uint64_t key,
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
    semi_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
    } else if (tr->calls == 2u && f > 0.0 && f < 1.0) {
        *is_probe_out = 1;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0) f = SEMI_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == SEMI_HETERO_ALONE_TICK && f >= 0.30 && f < 1.0) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_semi *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac,
                          int gpu_shadowed)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    semi_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (SEMI_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = (tr->calls <= SEMI_HETERO_CAL_CALLS ||
                            tr->gpu_rate <= 0.0)
                               ? r
                               : (1.0 - SEMI_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     SEMI_HETERO_RATE_ALPHA * r;
            if (tr->cpu_rate > 0.0 && tr->calls <= SEMI_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < SEMI_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > SEMI_HETERO_MAX_FRAC) nf = 1.0;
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
            tr->cpu_rate = (tr->calls <= SEMI_HETERO_CAL_CALLS ||
                            tr->cpu_rate <= 0.0)
                               ? r
                               : (1.0 - SEMI_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     SEMI_HETERO_RATE_ALPHA * r;
            if (tr->gpu_rate > 0.0 && tr->calls <= SEMI_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < SEMI_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > SEMI_HETERO_MAX_FRAC) nf = 1.0;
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
    double oh = (double)SEMI_HETERO_OH_CAP_NS;
    int shadowed = gpu_shadowed || (g_items > 0u && c_items > 0u && g_ns <= c_ns * 1.15);
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (shadowed && tr->gpu_rate > 0.0) {
            if (gr > tr->gpu_rate) tr->gpu_rate = gr;
        } else if (tr->calls <= SEMI_HETERO_CAL_CALLS || tr->gpu_rate <= 0.0 ||
                   gr > tr->gpu_rate * SEMI_HETERO_SNAP_RATIO ||
                   tr->gpu_rate > gr * SEMI_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - SEMI_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           SEMI_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->calls <= SEMI_HETERO_CAL_CALLS || tr->cpu_rate <= 0.0 ||
            cr > tr->cpu_rate * SEMI_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * SEMI_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - SEMI_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           SEMI_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < SEMI_HETERO_MIN_FRAC) {
            nf = (tr->calls <= 1u) ? SEMI_HETERO_MIN_FRAC : 0.0;
        } else if (nf > SEMI_HETERO_MAX_FRAC) {
            nf = 1.0;
        }
        if (tr->gpu_alone_ns > 0.0 &&
            wall_ns > tr->gpu_alone_ns * 1.02 &&
            (tr->cpu_alone_ns <= 0.0 || tr->gpu_alone_ns < tr->cpu_alone_ns)) {
            nf = 1.0;
        }
        if (tr->cpu_alone_ns > 0.0 && wall_ns > tr->cpu_alone_ns * 1.02 &&
            (tr->gpu_alone_ns <= 0.0 || tr->cpu_alone_ns <= tr->gpu_alone_ns)) {
            nf = 0.0;
        }
        if (tr->calls <= SEMI_HETERO_CAL_CALLS ||
            fabs(nf - tr->frac) >= SEMI_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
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

bm_status bm_gpu_semi_create(void *device, void *queue, bm_semi_mode mode,
                             bm_gpu_semi **out, char *message,
                             size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_semi_mode");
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
        BmSemiScratchPool *pool = [[BmSemiScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_semi *ctx = (bm_gpu_semi *)calloc(1u, sizeof(bm_gpu_semi));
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
    if (mode != BM_SEMI_CPU && mode != BM_SEMI_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_semi_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_semi_free(bm_gpu_semi *ctx)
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

bm_status bm_gpu_semi_set_split(bm_gpu_semi *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_unaligned128_out(const bm_semi_buf *outs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (outs[i].buf != NULL && (outs[i].off & 127u) != 0u) return 1;
    }
    return 0;
}

static inline int any_private_bufs(const bm_semi_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline bm_status validate_sync_mode_bufs(bm_gpu_semi *ctx,
                                                const bm_semi_buf *all,
                                                size_t count, int *has_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    int hp = any_private_bufs(all, count);
    if (hp && (ctx->mode == BM_SEMI_CPU || ctx->mode == BM_SEMI_HETERO)) {
        return BM_ERR_ARG;
    }
    if (has_priv_out != NULL) *has_priv_out = hp;
    return BM_OK;
}

static inline void *shared_ptr(bm_semi_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmSemiScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out,
                            int *gpu_early_out)
{
    int early = (sc.doneEvent.signaledValue >= sc.doneSig);
    if (gpu_early_out != NULL) *gpu_early_out = early;
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > SEMI_GPU_SPIN_TIMEOUT_NS) {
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
                                 const semi_gpu_cache *c, id<MTLBuffer> st_b)
{
    uint32_t words = (uint32_t)(sizeof(SemiStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&words length:sizeof(words) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static inline void enc_summary(id<MTLComputeCommandEncoder> enc,
                               const semi_gpu_cache *c, id<MTLBuffer> vals,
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

// ---------------------------------------------------------------------------
// Pillar 1: 2D Scharfetter-Gummel Nonlinear Drift-Diffusion (Encode + Sync)
// ---------------------------------------------------------------------------

static bm_status dd_build_params(const bm_semi_dd_params *params, uint32_t mask,
                                 SemiDdP *out)
{
    memset(out, 0, sizeof *out);
    const double vt = params->v_thermal > 0.0f ? (double)params->v_thermal : 0.02585199;
    const double ni = (double)params->ni;
    const double n_scale = params->n_ref > 0.0f ? (double)params->n_ref : ni;
    const double eps_si = params->eps_si > 0.0f ? (double)params->eps_si : 1.03594e-12;
    const double q_chg = params->q_charge > 0.0f ? (double)params->q_charge : SEMI_Q_E;
    const double mu_n0 = (double)params->mu_n0;
    const double mu_p0 = (double)params->mu_p0;
    const double vs_n = params->v_sat_n > 0.0f ? (double)params->v_sat_n : 1.07e7;
    const double vs_p = params->v_sat_p > 0.0f ? (double)params->v_sat_p : 8.37e6;
    const double dx = (double)params->dx;
    const double dy = (double)params->dy;
    const double inv_dx2 = 1.0 / (dx * dx);
    const double inv_dy2 = 1.0 / (dy * dy);
    const double a0 = inv_dx2 > inv_dy2 ? inv_dx2 : inv_dy2;
    const double ni_n = ni / n_scale;
    const double kappa_p = (q_chg * n_scale) / (eps_si * vt * a0);
    const double r_scale_n = 1.0 / (vt * mu_n0 * a0);
    const double r_scale_p = 1.0 / (vt * mu_p0 * a0);
    const double ca_n = (double)params->c_auger_n * n_scale * n_scale;
    const double ca_p = (double)params->c_auger_p * n_scale * n_scale;
    const double cen_x = (mu_n0 * vt) / (dx * vs_n);
    const double cen_y = (mu_n0 * vt) / (dy * vs_n);
    const double cep_x = (mu_p0 * vt) / (dx * vs_p);
    const double cep_y = (mu_p0 * vt) / (dy * vs_p);
    const double jn_fx = (q_chg * vt * mu_n0 * n_scale) / dx;
    const double jn_fy = (q_chg * vt * mu_n0 * n_scale) / dy;
    const double jp_fx = (q_chg * vt * mu_p0 * n_scale) / dx;
    const double jp_fy = (q_chg * vt * mu_p0 * n_scale) / dy;
    if (!isfinite(kappa_p) || !isfinite((float)kappa_p) ||
        !isfinite((float)ni_n) || !((float)ni_n > 0.0f) ||
        !isfinite((float)(ni_n * ni_n)) || !((float)(ni_n * ni_n) > 0.0f) ||
        !isfinite((float)r_scale_n) || !isfinite((float)r_scale_p) ||
        !isfinite((float)ca_n) || !isfinite((float)ca_p) ||
        !isfinite((float)cen_x) || !isfinite((float)cen_y) ||
        !isfinite((float)cep_x) || !isfinite((float)cep_y) ||
        !isfinite((float)jn_fx) || !isfinite((float)jn_fy) ||
        !isfinite((float)jp_fx) || !isfinite((float)jp_fy)) {
        return BM_ERR_RANGE;
    }
    out->nx = params->nx;
    out->ny = params->ny;
    out->const_mob = (params->flags & BM_SEMI_DD_FLAG_CONST_MOB) != 0u ? 1u : 0u;
    out->mask = mask;
    out->n_gummel = params->n_gummel;
    out->wx = (float)(inv_dx2 / a0);
    out->wy = (float)(inv_dy2 / a0);
    out->kappa_p = (float)kappa_p;
    out->omega_p = params->omega_p > 0.0f ? params->omega_p : 1.5f;
    out->omega_c = params->omega_c > 0.0f ? params->omega_c : 1.0f;
    out->damp_max = params->damp_max_vt > 0.0f ? params->damp_max_vt : 2.0f;
    out->vt = (float)vt;
    out->n_scale = (float)n_scale;
    out->ni_n = (float)ni_n;
    out->ni2_n = (float)(ni_n * ni_n);
    out->v_left = params->v_left;
    out->v_right = params->v_right;
    out->cen_x = (float)((mu_n0 * vt) / (dx * vs_n));
    out->cen_y = (float)((mu_n0 * vt) / (dy * vs_n));
    out->cep_x = (float)((mu_p0 * vt) / (dx * vs_p));
    out->cep_y = (float)((mu_p0 * vt) / (dy * vs_p));
    out->tau_n = params->tau_n;
    out->tau_p = params->tau_p;
    out->ca_n = (float)((double)params->c_auger_n * n_scale * n_scale);
    out->ca_p = (float)((double)params->c_auger_p * n_scale * n_scale);
    out->r_scale_n = (float)r_scale_n;
    out->r_scale_p = (float)r_scale_p;
    out->jn_fx = (float)((q_chg * vt * mu_n0 * n_scale) / dx);
    out->jn_fy = (float)((q_chg * vt * mu_n0 * n_scale) / dy);
    out->jp_fx = (float)((q_chg * vt * mu_p0 * n_scale) / dx);
    out->jp_fy = (float)((q_chg * vt * mu_p0 * n_scale) / dy);
    out->dy = params->dy;
    return BM_OK;
}

static bm_status dd_encode_core(
    bm_gpu_semi *ctx, id<MTLCommandBuffer> cb, bm_semi_buf doping_in,
    bm_semi_buf psi_init, bm_semi_buf n_init, bm_semi_buf p_init,
    bm_semi_buf eps_r_in, bm_semi_buf bc_mask, bm_semi_buf bc_volt,
    bm_semi_buf psi_out, bm_semi_buf n_out, bm_semi_buf p_out,
    bm_semi_buf jn_out, bm_semi_buf jp_out, bm_semi_buf term_j_out,
    bm_semi_buf summary, const bm_semi_dd_params *params, int want_sum,
    BmSemiScratch **sc_out)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_semi_dd_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    if ((bc_mask.buf != NULL && bc_volt.buf == NULL) ||
        (bc_mask.buf == NULL && bc_volt.buf != NULL)) {
        return BM_ERR_ARG;
    }

    const uint32_t nx = params->nx, ny = params->ny;
    const size_t cells = (size_t)nx * (size_t)ny;
    const size_t fb = cells * sizeof(float);
    const size_t ub = cells * sizeof(uint32_t);

    id<MTLBuffer> b_dop = (__bridge id<MTLBuffer>)doping_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)psi_init.buf;
    id<MTLBuffer> b_ni = (__bridge id<MTLBuffer>)n_init.buf;
    id<MTLBuffer> b_pri = (__bridge id<MTLBuffer>)p_init.buf;
    id<MTLBuffer> b_er = (__bridge id<MTLBuffer>)eps_r_in.buf;
    id<MTLBuffer> b_bm = (__bridge id<MTLBuffer>)bc_mask.buf;
    id<MTLBuffer> b_bv = (__bridge id<MTLBuffer>)bc_volt.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)psi_out.buf;
    id<MTLBuffer> b_no = (__bridge id<MTLBuffer>)n_out.buf;
    id<MTLBuffer> b_pro = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_jn = (__bridge id<MTLBuffer>)jn_out.buf;
    id<MTLBuffer> b_jp = (__bridge id<MTLBuffer>)jp_out.buf;
    id<MTLBuffer> b_tj = (__bridge id<MTLBuffer>)term_j_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, b_dop, doping_in.off, fb) ||
        !check_range(ctx->dev, b_po, psi_out.off, fb) ||
        !check_range(ctx->dev, b_no, n_out.off, fb) ||
        !check_range(ctx->dev, b_pro, p_out.off, fb)) {
        return BM_ERR_ARG;
    }
    if (b_pi != nil && !check_range(ctx->dev, b_pi, psi_init.off, fb)) return BM_ERR_ARG;
    if (b_ni != nil && !check_range(ctx->dev, b_ni, n_init.off, fb)) return BM_ERR_ARG;
    if (b_pri != nil && !check_range(ctx->dev, b_pri, p_init.off, fb)) return BM_ERR_ARG;
    if (b_er != nil && !check_range(ctx->dev, b_er, eps_r_in.off, fb)) return BM_ERR_ARG;
    if (b_bm != nil && !check_range(ctx->dev, b_bm, bc_mask.off, ub)) return BM_ERR_ARG;
    if (b_bv != nil && !check_range(ctx->dev, b_bv, bc_volt.off, fb)) return BM_ERR_ARG;
    if (b_jn != nil && !check_range(ctx->dev, b_jn, jn_out.off, fb * 2u)) return BM_ERR_ARG;
    if (b_jp != nil && !check_range(ctx->dev, b_jp, jp_out.off, fb * 2u)) return BM_ERR_ARG;
    if (b_tj != nil && !check_range(ctx->dev, b_tj, term_j_out.off, 8u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(ctx->dev, b_sm, summary.off, SEMI_SUM_BYTES)) return BM_ERR_ARG;

    const semi_mtl_range outs[] = {
        {b_po, psi_out.off, fb},
        {b_no, n_out.off, fb},
        {b_pro, p_out.off, fb},
        {b_jn, jn_out.off, b_jn != nil ? fb * 2u : 0u},
        {b_jp, jp_out.off, b_jp != nil ? fb * 2u : 0u},
        {b_tj, term_j_out.off, b_tj != nil ? 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? SEMI_SUM_BYTES : 0u},
    };
    const semi_mtl_range ins[] = {
        {b_dop, doping_in.off, fb},
        {b_pi, psi_init.off, b_pi != nil ? fb : 0u},
        {b_ni, n_init.off, b_ni != nil ? fb : 0u},
        {b_pri, p_init.off, b_pri != nil ? fb : 0u},
        {b_er, eps_r_in.off, b_er != nil ? fb : 0u},
        {b_bm, bc_mask.off, b_bm != nil ? ub : 0u},
        {b_bv, bc_volt.off, b_bv != nil ? fb : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 7u)) return BM_ERR_ARG;

    const semi_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_SUMMARY_F32, 256u) ||
        !pso_fits(c, K_DD_VAL_INIT, 256u) || !pso_fits(c, K_DD_POISSON_RB, 256u) ||
        !pso_fits(c, K_DD_CONT_RB, 256u) || !pso_fits(c, K_DD_CURRENTS, 256u) ||
        !pso_fits(c, K_DD_TERM_DENORM, 256u) || !pso_fits(c, K_DD_SCALE_OUT, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    uint32_t mask = 0u;
    if (b_pi != nil) mask |= 1u;
    if (b_ni != nil) mask |= 2u;
    if (b_pri != nil) mask |= 4u;
    if (b_er != nil) mask |= 8u;
    if (b_bm != nil) mask |= 16u;
    if (b_jn != nil) mask |= 32u;
    if (b_jp != nil) mask |= 64u;
    if (b_tj != nil) mask |= 128u;
    SemiDdP dp;
    st = dd_build_params(params, mask, &dp);
    if (st != BM_OK) return st;

    semi_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(SemiStatHost);
    BmSemiScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    enc_zero_stat(enc, c, st_b);

    uint32_t n_grid = (uint32_t)cells < 65536u ? (uint32_t)cells : 65536u;
    [enc setComputePipelineState:c->pso[K_DD_VAL_INIT]];
    [enc setBuffer:b_dop offset:doping_in.off atIndex:0];
    [enc setBuffer:b_pi != nil ? b_pi : dum offset:b_pi != nil ? psi_init.off : 0u atIndex:1];
    [enc setBuffer:b_ni != nil ? b_ni : dum offset:b_ni != nil ? n_init.off : 0u atIndex:2];
    [enc setBuffer:b_pri != nil ? b_pri : dum offset:b_pri != nil ? p_init.off : 0u atIndex:3];
    [enc setBuffer:b_er != nil ? b_er : dum offset:b_er != nil ? eps_r_in.off : 0u atIndex:4];
    [enc setBuffer:b_bm != nil ? b_bm : dum offset:b_bm != nil ? bc_mask.off : 0u atIndex:5];
    [enc setBuffer:b_bv != nil ? b_bv : dum offset:b_bv != nil ? bc_volt.off : 0u atIndex:6];
    [enc setBuffer:b_po offset:psi_out.off atIndex:7];
    [enc setBuffer:b_no offset:n_out.off atIndex:8];
    [enc setBuffer:b_pro offset:p_out.off atIndex:9];
    [enc setBuffer:st_b offset:0u atIndex:10];
    [enc setBytes:&dp length:sizeof(dp) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_grid, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    const uint32_t np_sw = params->n_poisson_sweeps > 0u ? params->n_poisson_sweeps : 8u;
    const uint32_t nc_sw = params->n_cont_sweeps > 0u ? params->n_cont_sweeps : 4u;
    const uint32_t hx = div_up(nx, 2u);
    const MTLSize rb_grid = MTLSizeMake(div_up(hx, 16u), div_up(ny, 16u), 1u);
    const MTLSize tg16 = MTLSizeMake(16u, 16u, 1u);

    for (uint32_t g = 0u; g < params->n_gummel; g++) {
        [enc setComputePipelineState:c->pso[K_DD_POISSON_RB]];
        [enc setBuffer:b_dop offset:doping_in.off atIndex:0];
        [enc setBuffer:b_er != nil ? b_er : dum offset:b_er != nil ? eps_r_in.off : 0u atIndex:1];
        [enc setBuffer:b_bm != nil ? b_bm : dum offset:b_bm != nil ? bc_mask.off : 0u atIndex:2];
        [enc setBuffer:b_po offset:psi_out.off atIndex:3];
        [enc setBuffer:b_no offset:n_out.off atIndex:4];
        [enc setBuffer:b_pro offset:p_out.off atIndex:5];
        [enc setBuffer:st_b offset:0u atIndex:6];
        for (uint32_t s = 0u; s < np_sw; s++) {
            dp.color = 0u;
            [enc setBytes:&dp length:sizeof(dp) atIndex:7];
            [enc dispatchThreadgroups:rb_grid threadsPerThreadgroup:tg16];
            dp.color = 1u;
            [enc setBytes:&dp length:sizeof(dp) atIndex:7];
            [enc dispatchThreadgroups:rb_grid threadsPerThreadgroup:tg16];
        }
        [enc setComputePipelineState:c->pso[K_DD_CONT_RB]];
        [enc setBuffer:b_bm != nil ? b_bm : dum offset:b_bm != nil ? bc_mask.off : 0u atIndex:0];
        [enc setBuffer:b_po offset:psi_out.off atIndex:1];
        [enc setBuffer:b_no offset:n_out.off atIndex:2];
        [enc setBuffer:b_pro offset:p_out.off atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        for (uint32_t s = 0u; s < nc_sw; s++) {
            dp.color = 0u;
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:rb_grid threadsPerThreadgroup:tg16];
            dp.color = 1u;
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:rb_grid threadsPerThreadgroup:tg16];
        }
    }

    if (b_jn != nil || b_jp != nil) {
        [enc setComputePipelineState:c->pso[K_DD_CURRENTS]];
        [enc setBuffer:b_po offset:psi_out.off atIndex:0];
        [enc setBuffer:b_no offset:n_out.off atIndex:1];
        [enc setBuffer:b_pro offset:p_out.off atIndex:2];
        [enc setBuffer:b_jn != nil ? b_jn : dum offset:b_jn != nil ? jn_out.off : 0u atIndex:3];
        [enc setBuffer:b_jp != nil ? b_jp : dum offset:b_jp != nil ? jp_out.off : 0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&dp length:sizeof(dp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), 1u)
            threadsPerThreadgroup:tg16];
    }

    if (b_tj != nil || b_sm != nil || want_sum) {
        [enc setComputePipelineState:c->pso[K_DD_TERM_DENORM]];
        [enc setBuffer:b_po offset:psi_out.off atIndex:0];
        [enc setBuffer:b_no offset:n_out.off atIndex:1];
        [enc setBuffer:b_pro offset:p_out.off atIndex:2];
        [enc setBuffer:b_tj != nil ? b_tj : dum offset:b_tj != nil ? term_j_out.off : 0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&dp length:sizeof(dp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_DD_SCALE_OUT]];
    [enc setBuffer:b_po offset:psi_out.off atIndex:0];
    [enc setBuffer:b_no offset:n_out.off atIndex:1];
    [enc setBuffer:b_pro offset:p_out.off atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_grid, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (b_sm != nil || want_sum) {
        enc_summary(enc, c, b_po, psi_out.off, st_b, b_sm, summary.off, dum, 0u,
                    (uint32_t)cells, 1u);
    }
    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_out != NULL) {
        *sc_out = sc;
    } else {
        [ctx->pool recycle:sc];
    }
    return BM_OK;
}

bm_status bm_gpu_semi_drift_diff_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf doping_in, bm_semi_buf psi_init,
    bm_semi_buf n_init, bm_semi_buf p_init, bm_semi_buf eps_r_in,
    bm_semi_buf bc_mask, bm_semi_buf bc_volt, bm_semi_buf psi_out,
    bm_semi_buf n_out, bm_semi_buf p_out, bm_semi_buf jn_out,
    bm_semi_buf jp_out, bm_semi_buf term_j_out, bm_semi_buf summary,
    const bm_semi_dd_params *params)
{
    @autoreleasepool {
        return dd_encode_core(ctx, (__bridge id<MTLCommandBuffer>)cb, doping_in,
                              psi_init, n_init, p_init, eps_r_in, bc_mask,
                              bc_volt, psi_out, n_out, p_out, jn_out, jp_out,
                              term_j_out, summary, params, 0, NULL);
    }
}

bm_status bm_gpu_semi_drift_diff_f32(
    bm_gpu_semi *ctx, bm_semi_buf doping_in, bm_semi_buf psi_init,
    bm_semi_buf n_init, bm_semi_buf p_init, bm_semi_buf eps_r_in,
    bm_semi_buf bc_mask, bm_semi_buf bc_volt, bm_semi_buf psi_out,
    bm_semi_buf n_out, bm_semi_buf p_out, bm_semi_buf jn_out,
    bm_semi_buf jp_out, bm_semi_buf term_j_out,
    const bm_semi_dd_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_dd_params_check(params);
    if (st != BM_OK) return st;
    const bm_semi_buf all[] = {doping_in, psi_init, n_init, p_init, eps_r_in,
                               bc_mask,   bc_volt,  psi_out, n_out, p_out,
                               jn_out,    jp_out,   term_j_out};
    int has_priv = 0;
    st = validate_sync_mode_bufs(ctx, all, 13u, &has_priv);
    if (st != BM_OK) return st;
    if ((bc_mask.buf != NULL && bc_volt.buf == NULL) ||
        (bc_mask.buf == NULL && bc_volt.buf != NULL)) {
        return BM_ERR_ARG;
    }
    const size_t cells = (size_t)params->nx * (size_t)params->ny;
    const size_t fb = cells * sizeof(float);
    const size_t ub = cells * sizeof(uint32_t);
    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)doping_in.buf, doping_in.off, fb) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)psi_out.buf, psi_out.off, fb) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)n_out.buf, n_out.off, fb) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)p_out.buf, p_out.off, fb) ||
        (psi_init.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)psi_init.buf, psi_init.off, fb)) ||
        (n_init.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)n_init.buf, n_init.off, fb)) ||
        (p_init.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)p_init.buf, p_init.off, fb)) ||
        (eps_r_in.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)eps_r_in.buf, eps_r_in.off, fb)) ||
        (bc_mask.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)bc_mask.buf, bc_mask.off, ub)) ||
        (bc_volt.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)bc_volt.buf, bc_volt.off, fb)) ||
        (jn_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)jn_out.buf, jn_out.off, fb * 2u)) ||
        (jp_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)jp_out.buf, jp_out.off, fb * 2u)) ||
        (term_j_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)term_j_out.buf, term_j_out.off, 8u))) {
        return BM_ERR_ARG;
    }

    bm_semi_mode eff = ctx->mode;
    if (eff == BM_SEMI_AUTO) {
        eff = (!has_priv && cells <= 512u) ? BM_SEMI_CPU : BM_SEMI_GPU;
    }
    if (eff == BM_SEMI_CPU) {
        return bm_cpu_semi_drift_diff_f32(
            (const float *)shared_ptr(doping_in),
            (const float *)shared_ptr(psi_init),
            (const float *)shared_ptr(n_init),
            (const float *)shared_ptr(p_init),
            (const float *)shared_ptr(eps_r_in),
            (const uint32_t *)shared_ptr(bc_mask),
            (const float *)shared_ptr(bc_volt),
            (float *)shared_ptr(psi_out), (float *)shared_ptr(n_out),
            (float *)shared_ptr(p_out), (float *)shared_ptr(jn_out),
            (float *)shared_ptr(jp_out), (float *)shared_ptr(term_j_out),
            params, info);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) return BM_ERR_METAL;
        BmSemiScratch *sc = nil;
        bm_semi_buf null_s = {NULL, 0u};
        st = dd_encode_core(ctx, cb, doping_in, psi_init, n_init, p_init,
                            eps_r_in, bc_mask, bc_volt, psi_out, n_out, p_out,
                            jn_out, jp_out, term_j_out, null_s, params,
                            info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL ? 1 : 0, &gns, NULL);
        const SemiStatHost hst = *(const SemiStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        if (wst != BM_OK) return wst;
        st = flags_to_status(hst.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)cells;
            info->iters_used = hst.max_iters;
            info->total_value = (double)hst.total_val;
            info->aux_value = (double)hst.aux_val;
            info->output_rms =
                (cells > 0u && hst.ssq_sc > 0.0f)
                    ? (double)hst.ssq_sc * sqrt((double)hst.ssq_ss / (double)cells)
                    : 0.0;
            info->output_peak = (double)hst.peak_val;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Self-Consistent 1D Schrodinger-Poisson (Encode + Sync/HETERO)
// ---------------------------------------------------------------------------

static bm_status sp_encode_range(
    bm_gpu_semi *ctx, id<MTLCommandBuffer> cb, bm_semi_buf v0_in,
    bm_semi_buf doping_in, bm_semi_buf bc_psi_in, bm_semi_buf eigvals_out,
    bm_semi_buf eigvecs_out, bm_semi_buf psi_out, bm_semi_buf density_out,
    bm_semi_buf subband_n_out, bm_semi_buf res_out, bm_semi_buf summary,
    const bm_semi_sp_params *params, uint32_t b0, uint32_t b1, int want_sum,
    BmSemiScratch **sc_out)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_semi_sp_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;

    const size_t B = params->batch, nz = params->nz, K = params->n_subbands;
    id<MTLBuffer> b_v0 = (__bridge id<MTLBuffer>)v0_in.buf;
    id<MTLBuffer> b_dp = (__bridge id<MTLBuffer>)doping_in.buf;
    id<MTLBuffer> b_bc = (__bridge id<MTLBuffer>)bc_psi_in.buf;
    id<MTLBuffer> b_ev = (__bridge id<MTLBuffer>)eigvals_out.buf;
    id<MTLBuffer> b_ec = (__bridge id<MTLBuffer>)eigvecs_out.buf;
    id<MTLBuffer> b_ps = (__bridge id<MTLBuffer>)psi_out.buf;
    id<MTLBuffer> b_dn = (__bridge id<MTLBuffer>)density_out.buf;
    id<MTLBuffer> b_sn = (__bridge id<MTLBuffer>)subband_n_out.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)res_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, b_v0, v0_in.off, B * nz * sizeof(float)) ||
        !check_range(ctx->dev, b_ev, eigvals_out.off, B * K * sizeof(float)) ||
        !check_range(ctx->dev, b_ec, eigvecs_out.off, B * K * nz * sizeof(float)) ||
        !check_range(ctx->dev, b_ps, psi_out.off, B * nz * sizeof(float)) ||
        !check_range(ctx->dev, b_dn, density_out.off, B * nz * sizeof(float))) {
        return BM_ERR_ARG;
    }
    if (b_dp != nil && !check_range(ctx->dev, b_dp, doping_in.off, B * nz * sizeof(float))) return BM_ERR_ARG;
    if (b_bc != nil && !check_range(ctx->dev, b_bc, bc_psi_in.off, B * 2u * sizeof(float))) return BM_ERR_ARG;
    if (b_sn != nil && !check_range(ctx->dev, b_sn, subband_n_out.off, B * K * sizeof(float))) return BM_ERR_ARG;
    if (b_rs != nil && !check_range(ctx->dev, b_rs, res_out.off, B * sizeof(float))) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(ctx->dev, b_sm, summary.off, SEMI_SUM_BYTES)) return BM_ERR_ARG;

    const semi_mtl_range outs[] = {
        {b_ev, eigvals_out.off, B * K * sizeof(float)},
        {b_ec, eigvecs_out.off, B * K * nz * sizeof(float)},
        {b_ps, psi_out.off, B * nz * sizeof(float)},
        {b_dn, density_out.off, B * nz * sizeof(float)},
        {b_sn, subband_n_out.off, b_sn != nil ? B * K * sizeof(float) : 0u},
        {b_rs, res_out.off, b_rs != nil ? B * sizeof(float) : 0u},
        {b_sm, summary.off, b_sm != nil ? SEMI_SUM_BYTES : 0u},
    };
    const semi_mtl_range ins[] = {
        {b_v0, v0_in.off, B * nz * sizeof(float)},
        {b_dp, doping_in.off, b_dp != nil ? B * nz * sizeof(float) : 0u},
        {b_bc, bc_psi_in.off, b_bc != nil ? B * 2u * sizeof(float) : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 3u)) return BM_ERR_ARG;

    const semi_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_SUMMARY_F32, 256u) ||
        !pso_fits(c, K_SP_VAL, 256u) || !pso_fits_sg32(c, K_SP_SOLVE, 32u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const double dz_nm = (double)params->dz_nm;
    const double dz_cm = dz_nm * 1.0e-7;
    const double t0 = SEMI_HBAR2_OVER_2M0_NM2 / ((double)params->m_eff * dz_nm * dz_nm);
    const double m_dos = params->m_dos > 0.0f ? (double)params->m_dos : (double)params->m_eff;
    const double g_val = params->g_valley > 0.0f ? (double)params->g_valley : 1.0;
    const double eps_r = params->eps_r > 0.0f ? (double)params->eps_r : 11.7;
    const double temp_k = params->temp_k > 0.0f ? (double)params->temp_k : 300.0;
    const double kbt = SEMI_KB_EV * temp_k;
    const double n2d_pref = g_val * m_dos * SEMI_DOS2D_CM2_EV * kbt;
    const double pois_c = (SEMI_Q_E * dz_cm * dz_cm) / (SEMI_EPS0_CM * eps_r);
    if (!isfinite((float)t0) || !((float)t0 > 0.0f) ||
        !isfinite((float)(1.0 / t0)) || !((float)(1.0 / t0) > 0.0f) ||
        !isfinite((float)kbt) || !((float)kbt > 0.0f) ||
        !isfinite((float)dz_cm) || !((float)dz_cm > 0.0f) ||
        !isfinite((float)n2d_pref) || !isfinite((float)pois_c)) {
        return BM_ERR_RANGE;
    }

    SemiSpP sp;
    memset(&sp, 0, sizeof sp);
    sp.b_start = b0;
    sp.b_end = b1;
    sp.nz = params->nz;
    sp.K = params->n_subbands;
    sp.n_iters = params->n_iters;
    if (b_dp != nil) sp.mask |= 1u;
    if (b_bc != nil) sp.mask |= 2u;
    if (b_sn != nil) sp.mask |= 4u;
    if (b_rs != nil) sp.mask |= 8u;
    sp.t0 = (float)t0;
    sp.t0_lo = (float)(t0 - (double)sp.t0);
    sp.inv_t0 = (float)(1.0 / t0);
    sp.inv_t0_lo = (float)((1.0 / t0) - (double)sp.inv_t0);
    sp.kbt = (float)kbt;
    sp.kbt_lo = (float)(kbt - (double)sp.kbt);
    sp.ef = params->e_fermi_ev;
    sp.alpha = params->mix_alpha > 0.0f ? params->mix_alpha : 0.35f;
    sp.tol = params->tol_ev > 0.0f ? params->tol_ev : 1.0e-6f;
    sp.n2d_pref = (float)n2d_pref;
    sp.n2d_pref_lo = (float)(n2d_pref - (double)sp.n2d_pref);
    sp.dz_cm = (float)dz_cm;
    sp.dz_cm_lo = (float)(dz_cm - (double)sp.dz_cm);
    sp.pois_c = (float)pois_c;
    sp.pois_c_lo = (float)(pois_c - (double)sp.pois_c);

    semi_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(SemiStatHost);
    BmSemiScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    enc_zero_stat(enc, c, st_b);

    uint32_t cnt = b1 - b0;
    uint32_t vgrid = (cnt * params->nz) < 65536u ? (cnt * params->nz) : 65536u;
    [enc setComputePipelineState:c->pso[K_SP_VAL]];
    [enc setBuffer:b_v0 offset:v0_in.off atIndex:0];
    [enc setBuffer:b_dp != nil ? b_dp : dum offset:b_dp != nil ? doping_in.off : 0u atIndex:1];
    [enc setBuffer:b_bc != nil ? b_bc : dum offset:b_bc != nil ? bc_psi_in.off : 0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vgrid, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    const uint32_t tile_k = (params->nz <= 64u)
                                ? (params->n_subbands < 4u ? params->n_subbands : 4u)
                                : ((params->nz <= 128u)
                                       ? (params->n_subbands < 2u ? params->n_subbands : 2u)
                                       : 1u);
    const size_t sp_smem = (((size_t)(7u * params->nz + 96u + tile_k * 8u * params->nz) *
                             sizeof(float)) + 15u) & ~(size_t)15u;
    [enc setComputePipelineState:c->pso[K_SP_SOLVE]];
    [enc setThreadgroupMemoryLength:sp_smem atIndex:0];
    [enc setBuffer:b_v0 offset:v0_in.off atIndex:0];
    [enc setBuffer:b_dp != nil ? b_dp : dum offset:b_dp != nil ? doping_in.off : 0u atIndex:1];
    [enc setBuffer:b_bc != nil ? b_bc : dum offset:b_bc != nil ? bc_psi_in.off : 0u atIndex:2];
    [enc setBuffer:b_ev offset:eigvals_out.off atIndex:3];
    [enc setBuffer:b_ec offset:eigvecs_out.off atIndex:4];
    [enc setBuffer:b_ps offset:psi_out.off atIndex:5];
    [enc setBuffer:b_dn offset:density_out.off atIndex:6];
    [enc setBuffer:b_sn != nil ? b_sn : dum offset:b_sn != nil ? subband_n_out.off : 0u atIndex:7];
    [enc setBuffer:b_rs != nil ? b_rs : dum offset:b_rs != nil ? res_out.off : 0u atIndex:8];
    [enc setBuffer:st_b offset:0u atIndex:9];
    [enc setBytes:&sp length:sizeof(sp) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (b_sm != nil || want_sum) {
        enc_summary(enc, c, b_ev, eigvals_out.off, st_b, b_sm, summary.off, dum,
                    b0 * params->n_subbands, cnt * params->n_subbands, 1u);
    }
    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_out != NULL) *sc_out = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_semi_schrodinger_poisson_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf v0_in, bm_semi_buf doping_in,
    bm_semi_buf bc_psi_in, bm_semi_buf eigvals_out, bm_semi_buf eigvecs_out,
    bm_semi_buf psi_out, bm_semi_buf density_out, bm_semi_buf subband_n_out,
    bm_semi_buf res_out, bm_semi_buf summary, const bm_semi_sp_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        return sp_encode_range(ctx, (__bridge id<MTLCommandBuffer>)cb, v0_in,
                               doping_in, bc_psi_in, eigvals_out, eigvecs_out,
                               psi_out, density_out, subband_n_out, res_out,
                               summary, params, 0u, params->batch, 0, NULL);
    }
}

bm_status bm_gpu_semi_schrodinger_poisson_f32(
    bm_gpu_semi *ctx, bm_semi_buf v0_in, bm_semi_buf doping_in,
    bm_semi_buf bc_psi_in, bm_semi_buf eigvals_out, bm_semi_buf eigvecs_out,
    bm_semi_buf psi_out, bm_semi_buf density_out, bm_semi_buf subband_n_out,
    bm_semi_buf res_out, const bm_semi_sp_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_sp_params_check(params);
    if (st != BM_OK) return st;
    const bm_semi_buf all[] = {v0_in,      doping_in,     bc_psi_in,
                               eigvals_out, eigvecs_out,  psi_out,
                               density_out, subband_n_out, res_out};
    int has_priv = 0;
    st = validate_sync_mode_bufs(ctx, all, 9u, &has_priv);
    if (st != BM_OK) return st;

    const size_t B = params->batch, nz = params->nz, K = params->n_subbands;
    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)v0_in.buf, v0_in.off, B * nz * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)eigvals_out.buf, eigvals_out.off, B * K * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)eigvecs_out.buf, eigvecs_out.off, B * K * nz * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)psi_out.buf, psi_out.off, B * nz * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)density_out.buf, density_out.off, B * nz * sizeof(float)) ||
        (doping_in.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)doping_in.buf, doping_in.off, B * nz * sizeof(float))) ||
        (bc_psi_in.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)bc_psi_in.buf, bc_psi_in.off, B * 2u * sizeof(float))) ||
        (subband_n_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)subband_n_out.buf, subband_n_out.off, B * K * sizeof(float))) ||
        (res_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)res_out.buf, res_out.off, B * sizeof(float)))) {
        return BM_ERR_ARG;
    }

    bm_semi_mode eff = ctx->mode;
    if (eff == BM_SEMI_AUTO) {
        if (has_priv) eff = BM_SEMI_GPU;
        else eff = (params->batch >= 64u) ? BM_SEMI_HETERO : BM_SEMI_CPU;
    }
    if (eff == BM_SEMI_CPU) {
        return bm_cpu_semi_schrodinger_poisson_f32(
            (const float *)shared_ptr(v0_in), (const float *)shared_ptr(doping_in),
            (const float *)shared_ptr(bc_psi_in),
            (float *)shared_ptr(eigvals_out), (float *)shared_ptr(eigvecs_out),
            (float *)shared_ptr(psi_out), (float *)shared_ptr(density_out),
            (float *)shared_ptr(subband_n_out), (float *)shared_ptr(res_out),
            params, info);
    }

    const bm_semi_buf outs_chk[] = {eigvals_out, eigvecs_out, psi_out,
                                    density_out, subband_n_out, res_out};
    uint64_t step = cacheline_step_u64((uint64_t)K * sizeof(float));
    step = lcm_u64(step, cacheline_step_u64((uint64_t)K * nz * sizeof(float)));
    step = lcm_u64(step, cacheline_step_u64((uint64_t)nz * sizeof(float)));
    if (res_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64(sizeof(float)));

    uint32_t g_cnt = params->batch;
    uint64_t key = semi_shape_key(SEMIOP_SP, params->batch, params->nz,
                                  params->n_subbands, params->n_iters);
    const double init_frac = 0.78;
    int is_probe = 0, force_int = 0, do_hetero = 0;
    if (eff == BM_SEMI_HETERO && !has_priv && !any_unaligned128_out(outs_chk, 6u) &&
        step < (uint64_t)params->batch) {
        do_hetero = 1;
        double f = hetero_choose_frac(ctx, SEMIOP_SP, key, init_frac, &is_probe,
                                      &force_int);
        g_cnt = choose_aligned_split(params->batch, f, step, force_int);
    }

    if (g_cnt == 0u) {
        const uint64_t t0 = bm_cpu_now_ns();
        st = bm_cpu_semi_schrodinger_poisson_f32(
            (const float *)shared_ptr(v0_in), (const float *)shared_ptr(doping_in),
            (const float *)shared_ptr(bc_psi_in),
            (float *)shared_ptr(eigvals_out), (float *)shared_ptr(eigvecs_out),
            (float *)shared_ptr(psi_out), (float *)shared_ptr(density_out),
            (float *)shared_ptr(subband_n_out), (float *)shared_ptr(res_out),
            params, info);
        const double w_ns = (double)(bm_cpu_now_ns() - t0);
        if (st == BM_OK && do_hetero) {
            hetero_record(ctx, SEMIOP_SP, key, 0u, params->batch, 0.0, w_ns,
                          w_ns, init_frac, 0);
        }
        return st;
    }

    @autoreleasepool {
        const uint64_t t_wall0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) return BM_ERR_METAL;
        BmSemiScratch *sc = nil;
        bm_semi_buf null_s = {NULL, 0u};
        st = sp_encode_range(ctx, cb, v0_in, doping_in, bc_psi_in, eigvals_out,
                             eigvecs_out, psi_out, density_out, subband_n_out,
                             res_out, null_s, params, 0u, g_cnt,
                             info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, c_ns = 0.0;
        uint32_t c_it = 0u;
        const uint32_t c_cnt = params->batch - g_cnt;
        if (c_cnt > 0u) {
            const uint64_t tc0 = bm_cpu_now_ns();
            cst = bm_semi_cpu_sp_range(
                (const float *)shared_ptr(v0_in),
                (const float *)shared_ptr(doping_in),
                (const float *)shared_ptr(bc_psi_in),
                (float *)shared_ptr(eigvals_out),
                (float *)shared_ptr(eigvecs_out), (float *)shared_ptr(psi_out),
                (float *)shared_ptr(density_out),
                (float *)shared_ptr(subband_n_out),
                (float *)shared_ptr(res_out), params, g_cnt, params->batch,
                &c_tot, &c_it, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double g_ts = 0.0;
        int g_early = 0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0) ? 1 : 0,
                                   &g_ts, &g_early);
        const double wall_ns = (double)(bm_cpu_now_ns() - t_wall0);
        const SemiStatHost hst = *(const SemiStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];

        bm_status gst = wst != BM_OK ? wst : flags_to_status(hst.status_flags);
        st = merge_err(gst, cst);
        if (st != BM_OK) return st;

        if (do_hetero) {
            double g_ns_m = g_ts > 0.0 ? g_ts : wall_ns;
            hetero_record(ctx, SEMIOP_SP, key, g_cnt, c_cnt, g_ns_m, c_ns,
                          wall_ns, init_frac, g_early);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            double msc = 0.0, mss = 0.0;
            merge_ssq_host((double)hst.ssq_sc, (double)hst.ssq_ss, c_sc, c_ss,
                           &msc, &mss);
            double pk = (double)hst.peak_val > c_pk ? (double)hst.peak_val : c_pk;
            double g_tot = 0.0;
            if (!has_priv) {
                if (subband_n_out.buf != NULL) {
                    const float *sn = (const float *)shared_ptr(subband_n_out);
                    const size_t gn = (size_t)g_cnt * K;
                    for (size_t i = 0u; i < gn; i++) g_tot += (double)sn[i];
                } else {
                    const float *dn = (const float *)shared_ptr(density_out);
                    const double dz_cm = (double)params->dz_nm * 1.0e-7;
                    const size_t gn = (size_t)g_cnt * nz;
                    for (size_t i = 0u; i < gn; i++) g_tot += (double)dn[i] * dz_cm;
                }
            }
            info->gpu_items = g_cnt;
            info->cpu_items = c_cnt;
            info->iters_used = hst.max_iters > c_it ? hst.max_iters : c_it;
            info->total_value = g_tot + c_tot;
            info->output_rms =
                (B * K > 0u && msc > 0.0) ? msc * sqrt(mss / (double)(B * K)) : 0.0;
            info->output_peak = pk;
            info->gpu_ns = g_ts;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Batched NEGF Ballistic Quantum Transport (Encode + Sync/HETERO)
// ---------------------------------------------------------------------------

static bm_status negf_encode_range(
    bm_gpu_semi *ctx, id<MTLCommandBuffer> cb, bm_semi_buf u_in,
    bm_semi_buf e_grid, bm_semi_buf e_weights, bm_semi_buf mu_lr,
    bm_semi_buf trans_out, bm_semi_buf ldos_out, bm_semi_buf density_out,
    bm_semi_buf current_out, bm_semi_buf summary,
    const bm_semi_negf_params *params, uint32_t b0, uint32_t b1, int want_sum,
    BmSemiScratch **sc_out)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_semi_negf_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;

    const size_t B = params->batch, ne = params->n_e, nz = params->nz;
    id<MTLBuffer> b_u = (__bridge id<MTLBuffer>)u_in.buf;
    id<MTLBuffer> b_eg = (__bridge id<MTLBuffer>)e_grid.buf;
    id<MTLBuffer> b_ew = (__bridge id<MTLBuffer>)e_weights.buf;
    id<MTLBuffer> b_mu = (__bridge id<MTLBuffer>)mu_lr.buf;
    id<MTLBuffer> b_tr = (__bridge id<MTLBuffer>)trans_out.buf;
    id<MTLBuffer> b_ld = (__bridge id<MTLBuffer>)ldos_out.buf;
    id<MTLBuffer> b_dn = (__bridge id<MTLBuffer>)density_out.buf;
    id<MTLBuffer> b_cu = (__bridge id<MTLBuffer>)current_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, b_u, u_in.off, B * nz * sizeof(float)) ||
        !check_range(ctx->dev, b_eg, e_grid.off, ne * sizeof(float)) ||
        !check_range(ctx->dev, b_mu, mu_lr.off, B * 2u * sizeof(float)) ||
        !check_range(ctx->dev, b_tr, trans_out.off, B * ne * sizeof(float)) ||
        !check_range(ctx->dev, b_dn, density_out.off, B * nz * sizeof(float)) ||
        !check_range(ctx->dev, b_cu, current_out.off, B * sizeof(float))) {
        return BM_ERR_ARG;
    }
    if (b_ew != nil && !check_range(ctx->dev, b_ew, e_weights.off, ne * sizeof(float))) return BM_ERR_ARG;
    if (b_ld != nil && !check_range(ctx->dev, b_ld, ldos_out.off, B * ne * nz * sizeof(float))) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(ctx->dev, b_sm, summary.off, SEMI_SUM_BYTES)) return BM_ERR_ARG;

    const semi_mtl_range outs[] = {
        {b_tr, trans_out.off, B * ne * sizeof(float)},
        {b_ld, ldos_out.off, b_ld != nil ? B * ne * nz * sizeof(float) : 0u},
        {b_dn, density_out.off, B * nz * sizeof(float)},
        {b_cu, current_out.off, B * sizeof(float)},
        {b_sm, summary.off, b_sm != nil ? SEMI_SUM_BYTES : 0u},
    };
    const semi_mtl_range ins[] = {
        {b_u, u_in.off, B * nz * sizeof(float)},
        {b_eg, e_grid.off, ne * sizeof(float)},
        {b_ew, e_weights.off, b_ew != nil ? ne * sizeof(float) : 0u},
        {b_mu, mu_lr.off, B * 2u * sizeof(float)},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

    const semi_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_SUMMARY_F32, 256u) ||
        !pso_fits(c, K_NEGF_VAL, 256u) || !pso_fits_sg32(c, K_NEGF_RGF_TILE, 32u) ||
        !pso_fits(c, K_NEGF_REDUCE, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const double dz_nm = (double)params->dz_nm;
    const double t0 = SEMI_HBAR2_OVER_2M0_NM2 / ((double)params->m_eff * dz_nm * dz_nm);
    const double temp_k = params->temp_k > 0.0f ? (double)params->temp_k : 300.0;
    const double inv_kbt = 1.0 / (SEMI_KB_EV * temp_k);
    const double g_spin = params->g_spin > 0.0f ? (double)params->g_spin : 2.0;
    const double i_pref = g_spin * SEMI_Q2_OVER_H_EV;
    const double n_pref = g_spin / (SEMI_TWO_PI * dz_nm * t0);
    const double ldos_pref = 1.0 / (SEMI_PI * t0);
    if (!isfinite((float)t0) || !((float)t0 > 0.0f) ||
        !isfinite((float)(1.0 / t0)) || !((float)(1.0 / t0) > 0.0f) ||
        !isfinite((float)inv_kbt) ||
        !isfinite((float)((double)params->eta_ev / t0)) ||
        !isfinite((float)i_pref) || !isfinite((float)n_pref) ||
        !isfinite((float)ldos_pref)) {
        return BM_ERR_RANGE;
    }

    const uint32_t cnt = b1 - b0;
    const uint32_t n_tiles = div_up(params->n_e, 32u);
    SemiNegfP np;
    memset(&np, 0, sizeof np);
    np.b_start = b0;
    np.b_end = b1;
    np.ne = params->n_e;
    np.nz = params->nz;
    if (b_ew != nil) np.mask |= 1u;
    if (b_ld != nil) np.mask |= 2u;
    np.inv_t0 = (float)(1.0 / t0);
    np.inv_kbt = (float)inv_kbt;
    np.eta_t = (float)((double)params->eta_ev / t0);
    np.i_pref = (float)i_pref;
    np.n_pref = (float)n_pref;
    np.ldos_pref = (float)ldos_pref;

    semi_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)cnt * n_tiles * nz * sizeof(float);
    need.priv[SC_1] = (size_t)cnt * n_tiles * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(SemiStatHost);
    BmSemiScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    enc_zero_stat(enc, c, st_b);

    uint32_t vn = cnt * params->nz;
    if (params->n_e > vn) vn = params->n_e;
    if (vn > 65536u) vn = 65536u;
    [enc setComputePipelineState:c->pso[K_NEGF_VAL]];
    [enc setBuffer:b_u offset:u_in.off atIndex:0];
    [enc setBuffer:b_eg offset:e_grid.off atIndex:1];
    [enc setBuffer:b_ew != nil ? b_ew : dum offset:b_ew != nil ? e_weights.off : 0u atIndex:2];
    [enc setBuffer:b_mu offset:mu_lr.off atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&np length:sizeof(np) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vn, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_NEGF_RGF_TILE]];
    [enc setBuffer:b_u offset:u_in.off atIndex:0];
    [enc setBuffer:b_eg offset:e_grid.off atIndex:1];
    [enc setBuffer:b_ew != nil ? b_ew : dum offset:b_ew != nil ? e_weights.off : 0u atIndex:2];
    [enc setBuffer:b_mu offset:mu_lr.off atIndex:3];
    [enc setBuffer:b_tr offset:trans_out.off atIndex:4];
    [enc setBuffer:b_ld != nil ? b_ld : dum offset:b_ld != nil ? ldos_out.off : 0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:7];
    [enc setBuffer:st_b offset:0u atIndex:8];
    [enc setBytes:&np length:sizeof(np) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(n_tiles, cnt, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_NEGF_REDUCE]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
    [enc setBuffer:b_dn offset:density_out.off atIndex:2];
    [enc setBuffer:b_cu offset:current_out.off atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&np length:sizeof(np) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (b_sm != nil || want_sum) {
        enc_summary(enc, c, b_tr, trans_out.off, st_b, b_sm, summary.off, dum,
                    b0 * params->n_e, cnt * params->n_e, 1u);
    }
    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_out != NULL) *sc_out = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_semi_negf_rgf_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf u_in, bm_semi_buf e_grid,
    bm_semi_buf e_weights, bm_semi_buf mu_lr, bm_semi_buf trans_out,
    bm_semi_buf ldos_out, bm_semi_buf density_out, bm_semi_buf current_out,
    bm_semi_buf summary, const bm_semi_negf_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        return negf_encode_range(ctx, (__bridge id<MTLCommandBuffer>)cb, u_in,
                                 e_grid, e_weights, mu_lr, trans_out, ldos_out,
                                 density_out, current_out, summary, params, 0u,
                                 params->batch, 0, NULL);
    }
}

bm_status bm_gpu_semi_negf_rgf_f32(
    bm_gpu_semi *ctx, bm_semi_buf u_in, bm_semi_buf e_grid,
    bm_semi_buf e_weights, bm_semi_buf mu_lr, bm_semi_buf trans_out,
    bm_semi_buf ldos_out, bm_semi_buf density_out, bm_semi_buf current_out,
    const bm_semi_negf_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_negf_params_check(params);
    if (st != BM_OK) return st;
    const bm_semi_buf all[] = {u_in,     e_grid,   e_weights,   mu_lr,
                               trans_out, ldos_out, density_out, current_out};
    int has_priv = 0;
    st = validate_sync_mode_bufs(ctx, all, 8u, &has_priv);
    if (st != BM_OK) return st;

    const size_t B = params->batch, ne = params->n_e, nz = params->nz;
    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)u_in.buf, u_in.off, B * nz * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)e_grid.buf, e_grid.off, ne * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)mu_lr.buf, mu_lr.off, B * 2u * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)trans_out.buf, trans_out.off, B * ne * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)density_out.buf, density_out.off, B * nz * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)current_out.buf, current_out.off, B * sizeof(float)) ||
        (e_weights.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)e_weights.buf, e_weights.off, ne * sizeof(float))) ||
        (ldos_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)ldos_out.buf, ldos_out.off, B * ne * nz * sizeof(float)))) {
        return BM_ERR_ARG;
    }

    bm_semi_mode eff = ctx->mode;
    if (eff == BM_SEMI_AUTO) {
        if (has_priv) eff = BM_SEMI_GPU;
        else eff = (B * ne >= 2048u) ? BM_SEMI_HETERO : BM_SEMI_CPU;
    }
    if (eff == BM_SEMI_CPU) {
        return bm_cpu_semi_negf_rgf_f32(
            (const float *)shared_ptr(u_in), (const float *)shared_ptr(e_grid),
            (const float *)shared_ptr(e_weights), (const float *)shared_ptr(mu_lr),
            (float *)shared_ptr(trans_out), (float *)shared_ptr(ldos_out),
            (float *)shared_ptr(density_out), (float *)shared_ptr(current_out),
            params, info);
    }

    const bm_semi_buf outs_chk[] = {trans_out, ldos_out, density_out, current_out};
    uint64_t step = cacheline_step_u64((uint64_t)ne * sizeof(float));
    step = lcm_u64(step, cacheline_step_u64((uint64_t)nz * sizeof(float)));
    step = lcm_u64(step, cacheline_step_u64(sizeof(float)));
    if (ldos_out.buf != NULL) {
        step = lcm_u64(step, cacheline_step_u64((uint64_t)ne * nz * sizeof(float)));
    }

    uint32_t g_cnt = params->batch;
    uint64_t key = semi_shape_key(SEMIOP_NEGF, params->batch, params->n_e,
                                  params->nz, ldos_out.buf != NULL ? 1ull : 0ull);
    const double init_frac = 0.72;
    int is_probe = 0, force_int = 0, do_hetero = 0;
    if (eff == BM_SEMI_HETERO && !has_priv && !any_unaligned128_out(outs_chk, 4u) &&
        step < (uint64_t)params->batch) {
        do_hetero = 1;
        double f = hetero_choose_frac(ctx, SEMIOP_NEGF, key, init_frac,
                                      &is_probe, &force_int);
        g_cnt = choose_aligned_split(params->batch, f, step, force_int);
    }

    if (g_cnt == 0u) {
        const uint64_t t0 = bm_cpu_now_ns();
        st = bm_cpu_semi_negf_rgf_f32(
            (const float *)shared_ptr(u_in), (const float *)shared_ptr(e_grid),
            (const float *)shared_ptr(e_weights), (const float *)shared_ptr(mu_lr),
            (float *)shared_ptr(trans_out), (float *)shared_ptr(ldos_out),
            (float *)shared_ptr(density_out), (float *)shared_ptr(current_out),
            params, info);
        const double w_ns = (double)(bm_cpu_now_ns() - t0);
        if (st == BM_OK && do_hetero) {
            hetero_record(ctx, SEMIOP_NEGF, key, 0u, params->batch, 0.0, w_ns,
                          w_ns, init_frac, 0);
        }
        return st;
    }

    @autoreleasepool {
        const uint64_t t_wall0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) return BM_ERR_METAL;
        BmSemiScratch *sc = nil;
        bm_semi_buf null_s = {NULL, 0u};
        st = negf_encode_range(ctx, cb, u_in, e_grid, e_weights, mu_lr,
                               trans_out, ldos_out, density_out, current_out,
                               null_s, params, 0u, g_cnt, info != NULL ? 1 : 0,
                               &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, c_ns = 0.0;
        const uint32_t c_cnt = params->batch - g_cnt;
        if (c_cnt > 0u) {
            const uint64_t tc0 = bm_cpu_now_ns();
            cst = bm_semi_cpu_negf_range(
                (const float *)shared_ptr(u_in),
                (const float *)shared_ptr(e_grid),
                (const float *)shared_ptr(e_weights),
                (const float *)shared_ptr(mu_lr),
                (float *)shared_ptr(trans_out), (float *)shared_ptr(ldos_out),
                (float *)shared_ptr(density_out),
                (float *)shared_ptr(current_out), params, g_cnt, params->batch,
                &c_tot, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double g_ts = 0.0;
        int g_early = 0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0) ? 1 : 0,
                                   &g_ts, &g_early);
        const double wall_ns = (double)(bm_cpu_now_ns() - t_wall0);
        const SemiStatHost hst = *(const SemiStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];

        bm_status gst = wst != BM_OK ? wst : flags_to_status(hst.status_flags);
        st = merge_err(gst, cst);
        if (st != BM_OK) return st;

        if (do_hetero) {
            double g_ns_m = g_ts > 0.0 ? g_ts : wall_ns;
            hetero_record(ctx, SEMIOP_NEGF, key, g_cnt, c_cnt, g_ns_m, c_ns,
                          wall_ns, init_frac, g_early);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            double msc = 0.0, mss = 0.0;
            merge_ssq_host((double)hst.ssq_sc, (double)hst.ssq_ss, c_sc, c_ss,
                           &msc, &mss);
            double pk = (double)hst.peak_val > c_pk ? (double)hst.peak_val : c_pk;
            double g_i = 0.0;
            if (!has_priv) {
                const float *cu = (const float *)shared_ptr(current_out);
                for (uint32_t i = 0u; i < g_cnt; i++) g_i += (double)cu[i];
            }
            info->gpu_items = g_cnt;
            info->cpu_items = c_cnt;
            info->total_value = g_i + c_tot;
            info->output_rms =
                (B * ne > 0u && msc > 0.0) ? msc * sqrt(mss / (double)(B * ne)) : 0.0;
            info->output_peak = pk;
            info->gpu_ns = g_ts;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 4: 2D/3D Nonlinear Fickian Dopant Diffusion & Ion Implantation
// ---------------------------------------------------------------------------

static bm_status diff_encode_core(
    bm_gpu_semi *ctx, id<MTLCommandBuffer> cb, bm_semi_buf c_in,
    bm_semi_buf implants_in, bm_semi_buf c_out, bm_semi_buf dose_out,
    bm_semi_buf summary, const bm_semi_dopant_params *params, int want_sum,
    BmSemiScratch **sc_out)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_semi_dopant_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    if (params->n_implants > 0u && implants_in.buf == NULL) return BM_ERR_ARG;

    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t vox = (size_t)nx * (size_t)ny * (size_t)nz;
    const size_t fb = vox * sizeof(float);
    const size_t imp_b = (size_t)params->n_implants * BM_SEMI_IMPLANT_STRIDE * sizeof(float);

    id<MTLBuffer> b_ci = (__bridge id<MTLBuffer>)c_in.buf;
    id<MTLBuffer> b_im = (__bridge id<MTLBuffer>)implants_in.buf;
    id<MTLBuffer> b_co = (__bridge id<MTLBuffer>)c_out.buf;
    id<MTLBuffer> b_ds = (__bridge id<MTLBuffer>)dose_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, b_ci, c_in.off, fb) ||
        !check_range(ctx->dev, b_co, c_out.off, fb)) {
        return BM_ERR_ARG;
    }
    if (params->n_implants > 0u && !check_range(ctx->dev, b_im, implants_in.off, imp_b)) {
        return BM_ERR_ARG;
    }
    if (b_ds != nil && !check_range(ctx->dev, b_ds, dose_out.off, 8u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(ctx->dev, b_sm, summary.off, SEMI_SUM_BYTES)) return BM_ERR_ARG;

    const semi_mtl_range outs[] = {
        {b_co, c_out.off, fb},
        {b_ds, dose_out.off, b_ds != nil ? 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? SEMI_SUM_BYTES : 0u},
    };
    const semi_mtl_range ins[] = {
        {b_ci, c_in.off, fb},
        {b_im, implants_in.off, params->n_implants > 0u ? imp_b : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    const semi_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_SUMMARY_F32, 256u) ||
        !pso_fits(c, K_DIFF_VAL_IMP, 256u) || !pso_fits(c, K_DIFF_STEP, 256u) ||
        !pso_fits(c, K_DIFF_DOSE_RED, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const int is_3d = nz > 1u;
    const float seg_m = params->seg_m > 0.0f ? params->seg_m : 1.0f;
    const float h_surf = is_3d ? params->dz : params->dy;
    SemiDiffP dp;
    memset(&dp, 0, sizeof dp);
    dp.nx = nx;
    dp.ny = ny;
    dp.nz = nz;
    dp.n_implants = params->n_implants;
    dp.bc_mode = (uint32_t)params->bc_mode;
    dp.n_steps = params->n_steps;
    dp.mask = b_ds != nil ? 1u : 0u;
    dp.dx = params->dx;
    dp.dy = params->dy;
    dp.dz = params->dz;
    dp.rx = (float)((double)params->dt / ((double)params->dx * (double)params->dx));
    dp.ry = (float)((double)params->dt / ((double)params->dy * (double)params->dy));
    dp.rz = is_3d ? (float)((double)params->dt / ((double)params->dz * (double)params->dz)) : 0.0f;
    dp.d0 = params->d0;
    dp.beta = params->beta;
    dp.gamma = params->gamma;
    dp.ni = params->ni;
    dp.seg_fac = params->dt * (params->seg_h / h_surf);
    dp.seg_eq = params->c_surface / seg_m;
    dp.c_surf = params->c_surface;
    dp.dvol = (float)((double)params->dx * (double)params->dy * (is_3d ? (double)params->dz : 1.0));
    if (!isfinite(dp.rx) || !isfinite(dp.ry) || !isfinite(dp.rz) ||
        !isfinite(dp.seg_fac) || !isfinite(dp.seg_eq) ||
        !isfinite(dp.dvol) || !isfinite(1.0f / dp.ni)) {
        return BM_ERR_RANGE;
    }

    semi_need need;
    memset(&need, 0, sizeof need);
    if (params->n_steps > 0u) need.priv[SC_0] = fb;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(SemiStatHost);
    BmSemiScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    enc_zero_stat(enc, c, st_b);

    // Choose starting buffer so final output after n_steps lands directly in c_out
    id<MTLBuffer> buf0 = ((params->n_steps & 1u) == 0u) ? b_co : sc->_priv[SC_0];
    size_t off0 = ((params->n_steps & 1u) == 0u) ? c_out.off : 0u;
    id<MTLBuffer> buf1 = ((params->n_steps & 1u) == 0u) ? sc->_priv[SC_0] : b_co;
    size_t off1 = ((params->n_steps & 1u) == 0u) ? 0u : c_out.off;

    uint32_t vgrid = (uint32_t)vox < 65536u ? (uint32_t)vox : 65536u;
    [enc setComputePipelineState:c->pso[K_DIFF_VAL_IMP]];
    [enc setBuffer:b_ci offset:c_in.off atIndex:0];
    [enc setBuffer:params->n_implants > 0u ? b_im : dum
            offset:params->n_implants > 0u ? implants_in.off : 0u
           atIndex:1];
    [enc setBuffer:buf0 offset:off0 atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vgrid, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (b_ds != nil || b_sm != nil || want_sum) {
        uint32_t slot0 = 0u;
        [enc setComputePipelineState:c->pso[K_DIFF_DOSE_RED]];
        [enc setBuffer:buf0 offset:off0 atIndex:0];
        [enc setBuffer:b_ds != nil ? b_ds : dum offset:b_ds != nil ? dose_out.off : 0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc setBytes:&slot0 length:sizeof(slot0) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (params->n_steps > 0u) {
        const uint32_t z_chunk = is_3d ? (nz <= 32u ? 4u : 8u) : 1u;
        const uint32_t z_tgs = is_3d ? div_up(nz, z_chunk) : 1u;
        const MTLSize grid = MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), z_tgs);
        const MTLSize tg = MTLSizeMake(16u, 16u, 1u);
        [enc setComputePipelineState:c->pso[K_DIFF_STEP]];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        id<MTLBuffer> cur_b = buf0, nxt_b = buf1;
        size_t cur_o = off0, nxt_o = off1;
        for (uint32_t s = 0u; s < params->n_steps; s++) {
            [enc setBuffer:cur_b offset:cur_o atIndex:0];
            [enc setBuffer:nxt_b offset:nxt_o atIndex:1];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            id<MTLBuffer> tb = cur_b; cur_b = nxt_b; nxt_b = tb;
            size_t to = cur_o; cur_o = nxt_o; nxt_o = to;
        }
    }

    if (b_ds != nil || b_sm != nil || want_sum) {
        uint32_t slot1 = 1u;
        [enc setComputePipelineState:c->pso[K_DIFF_DOSE_RED]];
        [enc setBuffer:b_co offset:c_out.off atIndex:0];
        [enc setBuffer:b_ds != nil ? b_ds : dum offset:b_ds != nil ? dose_out.off : 0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc setBytes:&slot1 length:sizeof(slot1) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (b_sm != nil || want_sum) {
        enc_summary(enc, c, b_co, c_out.off, st_b, b_sm, summary.off, dum, 0u,
                    (uint32_t)vox, 1u);
    }
    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_out != NULL) *sc_out = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_semi_dopant_diff_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf c_in, bm_semi_buf implants_in,
    bm_semi_buf c_out, bm_semi_buf dose_out, bm_semi_buf summary,
    const bm_semi_dopant_params *params)
{
    @autoreleasepool {
        return diff_encode_core(ctx, (__bridge id<MTLCommandBuffer>)cb, c_in,
                                implants_in, c_out, dose_out, summary, params,
                                0, NULL);
    }
}

bm_status bm_gpu_semi_dopant_diff_f32(
    bm_gpu_semi *ctx, bm_semi_buf c_in, bm_semi_buf implants_in,
    bm_semi_buf c_out, bm_semi_buf dose_out,
    const bm_semi_dopant_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_dopant_params_check(params);
    if (st != BM_OK) return st;
    const bm_semi_buf all[] = {c_in, implants_in, c_out, dose_out};
    int has_priv = 0;
    st = validate_sync_mode_bufs(ctx, all, 4u, &has_priv);
    if (st != BM_OK) return st;
    if (params->n_implants > 0u && implants_in.buf == NULL) return BM_ERR_ARG;

    const size_t vox = (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    const size_t fb = vox * sizeof(float);
    const size_t imp_b = (size_t)params->n_implants * BM_SEMI_IMPLANT_STRIDE * sizeof(float);
    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)c_in.buf, c_in.off, fb) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)c_out.buf, c_out.off, fb) ||
        (params->n_implants > 0u && !check_range(ctx->dev, (__bridge id<MTLBuffer>)implants_in.buf, implants_in.off, imp_b)) ||
        (dose_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)dose_out.buf, dose_out.off, 8u))) {
        return BM_ERR_ARG;
    }

    bm_semi_mode eff = ctx->mode;
    if (eff == BM_SEMI_AUTO) {
        eff = (!has_priv && vox <= 2048u) ? BM_SEMI_CPU : BM_SEMI_GPU;
    }
    if (eff == BM_SEMI_CPU) {
        return bm_cpu_semi_dopant_diff_f32(
            (const float *)shared_ptr(c_in),
            params->n_implants > 0u ? (const float *)shared_ptr(implants_in) : NULL,
            (float *)shared_ptr(c_out), (float *)shared_ptr(dose_out), params,
            info);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) return BM_ERR_METAL;
        BmSemiScratch *sc = nil;
        bm_semi_buf null_s = {NULL, 0u};
        st = diff_encode_core(ctx, cb, c_in, implants_in, c_out, dose_out,
                              null_s, params, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL ? 1 : 0, &gns, NULL);
        const SemiStatHost hst = *(const SemiStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        if (wst != BM_OK) return wst;
        st = flags_to_status(hst.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)vox;
            info->iters_used = hst.max_iters;
            info->total_value = (double)hst.total_val;
            info->aux_value = (double)hst.aux_val;
            info->output_rms =
                (vox > 0u && hst.ssq_sc > 0.0f)
                    ? (double)hst.ssq_sc * sqrt((double)hst.ssq_ss / (double)vox)
                    : 0.0;
            info->output_peak = (double)hst.peak_val;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 5: Bit-Identical Philox4x32-10 Ensemble Monte Carlo (Encode + Sync/HETERO)
// ---------------------------------------------------------------------------

static bm_status emc_build_params(const bm_semi_emc_params *params, uint32_t p0,
                                  uint32_t p1, uint32_t mask, SemiEmcP *out)
{
    memset(out, 0, sizeof *out);
    const double kbt = SEMI_KB_EV * (double)params->temp_k;
    const double ck = SEMI_HBAR2_OVER_2M0_NM2 / (double)params->m_eff;
    const double vel_pref = (2.0 * ck) / SEMI_HBAR_EV_FS;
    const double dk_pref = 1.0 / SEMI_HBAR_EV_FS;
    double nq1 = 0.0, nq2 = 0.0;
    if (params->c_op1 > 0.0f) {
        double x = (double)params->hw_op1_ev / kbt;
        nq1 = (x < 60.0) ? (1.0 / expm1(x)) : 0.0;
    }
    if (params->c_op2 > 0.0f) {
        double x = (double)params->hw_op2_ev / kbt;
        nq2 = (x < 60.0) ? (1.0 / expm1(x)) : 0.0;
    }
    const double cop1_a = (double)params->c_op1 * nq1;
    const double cop1_e = (double)params->c_op1 * (nq1 + 1.0);
    const double cop2_a = (double)params->c_op2 * nq2;
    const double cop2_e = (double)params->c_op2 * (nq2 + 1.0);
    const double c_ac_t = (double)params->c_ac * (double)params->temp_k;
    const double beta2 = (double)params->beta_bh_nm * (double)params->beta_bh_nm;
    if (!isfinite((float)ck) || !((float)ck > 0.0f) ||
        !isfinite((float)vel_pref) || !isfinite((float)c_ac_t) ||
        !isfinite((float)cop1_a) || !isfinite((float)cop1_e) ||
        !isfinite((float)cop2_a) || !isfinite((float)cop2_e) ||
        (params->c_imp > 0.0f &&
         (!((float)beta2 > 0.0f) || !((float)(beta2 * beta2) > 0.0f) ||
          !isfinite((float)((double)params->c_imp / (beta2 * beta2)))))) {
        return BM_ERR_RANGE;
    }
    out->p_start = p0;
    out->p_end = p1;
    out->n_steps = params->n_steps;
    out->n_field_bins = params->n_field_bins;
    out->seed_lo = params->seed_lo;
    out->seed_hi = params->seed_hi;
    out->mask = mask;
    out->dt_fs = params->dt_fs;
    out->alpha = params->alpha_kane;
    out->g0 = params->gamma0_fs;
    out->ck = (float)ck;
    out->vel_pref = (float)vel_pref;
    out->dk_pref = (float)dk_pref;
    out->ex_u = params->efield_x;
    out->ey_u = params->efield_y;
    out->ez_u = params->efield_z;
    out->flen = params->field_len_nm;
    out->c_ac_t = (float)((double)params->c_ac * (double)params->temp_k);
    out->cop1_a = (float)cop1_a;
    out->cop1_e = (float)cop1_e;
    out->hw1 = params->hw_op1_ev;
    out->cop2_a = (float)cop2_a;
    out->cop2_e = (float)cop2_e;
    out->hw2 = params->hw_op2_ev;
    out->c_imp = params->c_imp;
    out->beta2 = (float)beta2;
    return BM_OK;
}

static bm_status emc_encode_range(
    bm_gpu_semi *ctx, id<MTLCommandBuffer> cb, bm_semi_buf pos_in,
    bm_semi_buf k_in, bm_semi_buf field_tab, bm_semi_buf pos_out,
    bm_semi_buf k_out, bm_semi_buf vel_out, bm_semi_buf energy_out,
    bm_semi_buf scatter_out, bm_semi_buf summary,
    const bm_semi_emc_params *params, uint32_t p0, uint32_t p1, int want_sum,
    BmSemiScratch **sc_out)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_semi_emc_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    if (params->n_field_bins > 0u && field_tab.buf == NULL) return BM_ERR_ARG;

    const size_t Np = params->n_particles;
    const size_t b3 = Np * 3u * sizeof(float);
    const size_t b1 = Np * sizeof(float);
    const size_t fb = (size_t)params->n_field_bins * sizeof(float);

    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)pos_in.buf;
    id<MTLBuffer> b_ki = (__bridge id<MTLBuffer>)k_in.buf;
    id<MTLBuffer> b_ft = (__bridge id<MTLBuffer>)field_tab.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)pos_out.buf;
    id<MTLBuffer> b_ko = (__bridge id<MTLBuffer>)k_out.buf;
    id<MTLBuffer> b_vo = (__bridge id<MTLBuffer>)vel_out.buf;
    id<MTLBuffer> b_eo = (__bridge id<MTLBuffer>)energy_out.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)scatter_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, b_pi, pos_in.off, b3) ||
        !check_range(ctx->dev, b_ki, k_in.off, b3) ||
        !check_range(ctx->dev, b_po, pos_out.off, b3) ||
        !check_range(ctx->dev, b_ko, k_out.off, b3)) {
        return BM_ERR_ARG;
    }
    if (params->n_field_bins > 0u && !check_range(ctx->dev, b_ft, field_tab.off, fb)) return BM_ERR_ARG;
    if (b_vo != nil && !check_range(ctx->dev, b_vo, vel_out.off, b3)) return BM_ERR_ARG;
    if (b_eo != nil && !check_range(ctx->dev, b_eo, energy_out.off, b1)) return BM_ERR_ARG;
    if (b_so != nil && !check_range(ctx->dev, b_so, scatter_out.off, Np * sizeof(uint32_t))) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(ctx->dev, b_sm, summary.off, SEMI_SUM_BYTES)) return BM_ERR_ARG;

    const semi_mtl_range outs[] = {
        {b_po, pos_out.off, b3},
        {b_ko, k_out.off, b3},
        {b_vo, vel_out.off, b_vo != nil ? b3 : 0u},
        {b_eo, energy_out.off, b_eo != nil ? b1 : 0u},
        {b_so, scatter_out.off, b_so != nil ? Np * sizeof(uint32_t) : 0u},
        {b_sm, summary.off, b_sm != nil ? SEMI_SUM_BYTES : 0u},
    };
    const semi_mtl_range ins[] = {
        {b_pi, pos_in.off, b3},
        {b_ki, k_in.off, b3},
        {b_ft, field_tab.off, params->n_field_bins > 0u ? fb : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    const semi_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_SUMMARY_F32, 256u) ||
        !pso_fits(c, K_EMC_VAL, 256u) || !pso_fits(c, K_EMC_SOLVE, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    uint32_t mask = 0u;
    if (b_vo != nil) mask |= 1u;
    if (b_eo != nil) mask |= 2u;
    if (b_so != nil) mask |= 4u;
    if ((want_sum != 0 || b_sm != nil) && b_so == nil) mask |= 8u;
    SemiEmcP ep;
    st = emc_build_params(params, p0, p1, mask, &ep);
    if (st != BM_OK) return st;

    semi_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(SemiStatHost);
    BmSemiScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    enc_zero_stat(enc, c, st_b);

    uint32_t cnt = p1 - p0;
    uint32_t vn = cnt * 3u;
    if (params->n_field_bins > vn) vn = params->n_field_bins;
    if (vn > 65536u) vn = 65536u;
    [enc setComputePipelineState:c->pso[K_EMC_VAL]];
    [enc setBuffer:b_pi offset:pos_in.off atIndex:0];
    [enc setBuffer:b_ki offset:k_in.off atIndex:1];
    [enc setBuffer:params->n_field_bins > 0u ? b_ft : dum
            offset:params->n_field_bins > 0u ? field_tab.off : 0u
           atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vn, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_EMC_SOLVE]];
    [enc setBuffer:b_pi offset:pos_in.off atIndex:0];
    [enc setBuffer:b_ki offset:k_in.off atIndex:1];
    [enc setBuffer:params->n_field_bins > 0u ? b_ft : dum
            offset:params->n_field_bins > 0u ? field_tab.off : 0u
           atIndex:2];
    [enc setBuffer:b_po offset:pos_out.off atIndex:3];
    [enc setBuffer:b_ko offset:k_out.off atIndex:4];
    [enc setBuffer:b_vo != nil ? b_vo : dum offset:b_vo != nil ? vel_out.off : 0u atIndex:5];
    [enc setBuffer:b_eo != nil ? b_eo : dum offset:b_eo != nil ? energy_out.off : 0u atIndex:6];
    [enc setBuffer:b_so != nil ? b_so : dum offset:b_so != nil ? scatter_out.off : 0u atIndex:7];
    [enc setBuffer:st_b offset:0u atIndex:8];
    [enc setBytes:&ep length:sizeof(ep) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (b_sm != nil || want_sum) {
        id<MTLBuffer> sv = b_vo != nil ? b_vo : b_ko;
        size_t svo = b_vo != nil ? vel_out.off : k_out.off;
        enc_summary(enc, c, sv, svo, st_b, b_sm, summary.off, dum, p0, cnt, 3u);
    }
    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_out != NULL) *sc_out = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_semi_emc_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf pos_in, bm_semi_buf k_in,
    bm_semi_buf field_tab, bm_semi_buf pos_out, bm_semi_buf k_out,
    bm_semi_buf vel_out, bm_semi_buf energy_out, bm_semi_buf scatter_out,
    bm_semi_buf summary, const bm_semi_emc_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        return emc_encode_range(ctx, (__bridge id<MTLCommandBuffer>)cb, pos_in,
                                k_in, field_tab, pos_out, k_out, vel_out,
                                energy_out, scatter_out, summary, params, 0u,
                                params->n_particles, 0, NULL);
    }
}

bm_status bm_gpu_semi_emc_f32(
    bm_gpu_semi *ctx, bm_semi_buf pos_in, bm_semi_buf k_in,
    bm_semi_buf field_tab, bm_semi_buf pos_out, bm_semi_buf k_out,
    bm_semi_buf vel_out, bm_semi_buf energy_out, bm_semi_buf scatter_out,
    const bm_semi_emc_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_emc_params_check(params);
    if (st != BM_OK) return st;
    const bm_semi_buf all[] = {pos_in,  k_in,       field_tab,  pos_out,
                               k_out,   vel_out,    energy_out, scatter_out};
    int has_priv = 0;
    st = validate_sync_mode_bufs(ctx, all, 8u, &has_priv);
    if (st != BM_OK) return st;
    if (params->n_field_bins > 0u && field_tab.buf == NULL) return BM_ERR_ARG;

    const size_t Np = params->n_particles;
    const size_t b3 = Np * 3u * sizeof(float);
    const size_t b1 = Np * sizeof(float);
    const size_t fb = (size_t)params->n_field_bins * sizeof(float);
    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)pos_in.buf, pos_in.off, b3) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)k_in.buf, k_in.off, b3) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)pos_out.buf, pos_out.off, b3) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)k_out.buf, k_out.off, b3) ||
        (params->n_field_bins > 0u && !check_range(ctx->dev, (__bridge id<MTLBuffer>)field_tab.buf, field_tab.off, fb)) ||
        (vel_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)vel_out.buf, vel_out.off, b3)) ||
        (energy_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)energy_out.buf, energy_out.off, b1)) ||
        (scatter_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)scatter_out.buf, scatter_out.off, Np * sizeof(uint32_t)))) {
        return BM_ERR_ARG;
    }

    bm_semi_mode eff = ctx->mode;
    if (eff == BM_SEMI_AUTO) {
        if (has_priv) eff = BM_SEMI_GPU;
        else eff = (Np >= 4096u) ? BM_SEMI_HETERO : BM_SEMI_CPU;
    }
    if (eff == BM_SEMI_CPU) {
        return bm_cpu_semi_emc_f32(
            (const float *)shared_ptr(pos_in), (const float *)shared_ptr(k_in),
            params->n_field_bins > 0u ? (const float *)shared_ptr(field_tab) : NULL,
            (float *)shared_ptr(pos_out), (float *)shared_ptr(k_out),
            (float *)shared_ptr(vel_out), (float *)shared_ptr(energy_out),
            (uint32_t *)shared_ptr(scatter_out), params, info);
    }

    const bm_semi_buf outs_chk[] = {pos_out, k_out, vel_out, energy_out, scatter_out};
    uint64_t step = cacheline_step_u64(3u * sizeof(float));
    step = lcm_u64(step, cacheline_step_u64(sizeof(float)));

    uint32_t g_cnt = params->n_particles;
    uint64_t key = semi_shape_key(SEMIOP_EMC, params->n_particles,
                                  params->n_steps, params->n_field_bins,
                                  (vel_out.buf != NULL ? 1ull : 0ull) |
                                      (energy_out.buf != NULL ? 2ull : 0ull));
    const double init_frac = 0.78;
    int is_probe = 0, force_int = 0, do_hetero = 0;
    if (eff == BM_SEMI_HETERO && !has_priv && !any_unaligned128_out(outs_chk, 5u) &&
        step < (uint64_t)params->n_particles) {
        do_hetero = 1;
        double f = hetero_choose_frac(ctx, SEMIOP_EMC, key, init_frac, &is_probe,
                                      &force_int);
        g_cnt = choose_aligned_split(params->n_particles, f, step, force_int);
    }

    if (g_cnt == 0u) {
        const uint64_t t0 = bm_cpu_now_ns();
        st = bm_cpu_semi_emc_f32(
            (const float *)shared_ptr(pos_in), (const float *)shared_ptr(k_in),
            params->n_field_bins > 0u ? (const float *)shared_ptr(field_tab) : NULL,
            (float *)shared_ptr(pos_out), (float *)shared_ptr(k_out),
            (float *)shared_ptr(vel_out), (float *)shared_ptr(energy_out),
            (uint32_t *)shared_ptr(scatter_out), params, info);
        const double w_ns = (double)(bm_cpu_now_ns() - t0);
        if (st == BM_OK && do_hetero) {
            hetero_record(ctx, SEMIOP_EMC, key, 0u, params->n_particles, 0.0,
                          w_ns, w_ns, init_frac, 0);
        }
        return st;
    }

    @autoreleasepool {
        const uint64_t t_wall0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) return BM_ERR_METAL;
        BmSemiScratch *sc = nil;
        bm_semi_buf null_s = {NULL, 0u};
        st = emc_encode_range(ctx, cb, pos_in, k_in, field_tab, pos_out, k_out,
                              vel_out, energy_out, scatter_out, null_s, params,
                              0u, g_cnt, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_e = 0.0, c_vx = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, c_ns = 0.0;
        uint64_t c_scat = 0ull;
        const uint32_t c_cnt = params->n_particles - g_cnt;
        if (c_cnt > 0u) {
            const uint64_t tc0 = bm_cpu_now_ns();
            cst = bm_semi_cpu_emc_range(
                (const float *)shared_ptr(pos_in),
                (const float *)shared_ptr(k_in),
                params->n_field_bins > 0u ? (const float *)shared_ptr(field_tab) : NULL,
                (float *)shared_ptr(pos_out), (float *)shared_ptr(k_out),
                (float *)shared_ptr(vel_out), (float *)shared_ptr(energy_out),
                (uint32_t *)shared_ptr(scatter_out), params, g_cnt,
                params->n_particles, &c_e, &c_vx, &c_scat, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double g_ts = 0.0;
        int g_early = 0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0) ? 1 : 0,
                                   &g_ts, &g_early);
        const double wall_ns = (double)(bm_cpu_now_ns() - t_wall0);
        const SemiStatHost hst = *(const SemiStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];

        bm_status gst = wst != BM_OK ? wst : flags_to_status(hst.status_flags);
        st = merge_err(gst, cst);
        if (st != BM_OK) return st;

        if (do_hetero) {
            double g_ns_m = g_ts > 0.0 ? g_ts : wall_ns;
            hetero_record(ctx, SEMIOP_EMC, key, g_cnt, c_cnt, g_ns_m, c_ns,
                          wall_ns, init_frac, g_early);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            double g_sc = (double)hst.ssq_sc;
            double g_ss = (double)hst.ssq_ss;
            double g_pk = (double)hst.peak_val;
            double g_e = 0.0, g_vx = 0.0;
            uint64_t g_scat = 0ull;
            if (!has_priv) {
                const float *ko = (const float *)shared_ptr(k_out);
                const double ck = SEMI_HBAR2_OVER_2M0_NM2 / (double)params->m_eff;
                const double vel_pref = (2.0 * ck) / SEMI_HBAR_EV_FS;
                const double alpha = (double)params->alpha_kane;
                if (energy_out.buf != NULL) {
                    const float *eo = (const float *)shared_ptr(energy_out);
                    for (uint32_t i = 0u; i < g_cnt; i++) g_e += (double)eo[i];
                } else {
                    for (uint32_t i = 0u; i < g_cnt; i++) {
                        const double kx = (double)ko[(size_t)i * 3u + 0u];
                        const double ky = (double)ko[(size_t)i * 3u + 1u];
                        const double kz = (double)ko[(size_t)i * 3u + 2u];
                        const double gam = ck * (kx * kx + ky * ky + kz * kz);
                        const double disc = sqrt(1.0 + 4.0 * alpha * gam);
                        g_e += (2.0 * gam) / (1.0 + disc);
                    }
                }
                if (vel_out.buf != NULL) {
                    const float *vo = (const float *)shared_ptr(vel_out);
                    for (uint32_t i = 0u; i < g_cnt; i++) g_vx += (double)vo[(size_t)i * 3u];
                } else {
                    g_sc = 0.0;
                    g_ss = 0.0;
                    g_pk = 0.0;
                    for (uint32_t i = 0u; i < g_cnt; i++) {
                        const double kx = (double)ko[(size_t)i * 3u + 0u];
                        const double ky = (double)ko[(size_t)i * 3u + 1u];
                        const double kz = (double)ko[(size_t)i * 3u + 2u];
                        const double gam = ck * (kx * kx + ky * ky + kz * kz);
                        const double disc = sqrt(1.0 + 4.0 * alpha * gam);
                        const double vx = (kx * vel_pref) / disc;
                        g_vx += vx;
                        const double av = fabs(vx);
                        if (av > g_pk) g_pk = av;
                        if (av > 0.0) {
                            if (g_sc == 0.0) {
                                g_sc = av;
                                g_ss = 1.0;
                            } else if (av > g_sc) {
                                const double r = g_sc / av;
                                g_ss = g_ss * r * r + 1.0;
                                g_sc = av;
                            } else {
                                const double r = av / g_sc;
                                g_ss += r * r;
                            }
                        }
                    }
                }
                if (scatter_out.buf != NULL) {
                    const uint32_t *so = (const uint32_t *)shared_ptr(scatter_out);
                    for (uint32_t i = 0u; i < g_cnt; i++) g_scat += (uint64_t)so[i];
                } else {
                    g_scat = (uint64_t)hst.aux_count;
                }
            } else {
                g_scat = (uint64_t)hst.aux_count;
            }
            double msc = 0.0, mss = 0.0;
            merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &msc, &mss);
            double pk = g_pk > c_pk ? g_pk : c_pk;
            uint64_t tot_scat = g_scat + c_scat;
            info->gpu_items = g_cnt;
            info->cpu_items = c_cnt;
            info->iters_used = params->n_steps;
            info->aux_count = (uint32_t)(tot_scat > UINT32_MAX ? UINT32_MAX : tot_scat);
            info->total_value = (g_e + c_e) / (double)Np;
            info->aux_value = (g_vx + c_vx) / (double)Np;
            info->output_rms =
                (Np > 0u && msc > 0.0) ? msc * sqrt(mss / (double)Np) : 0.0;
            info->output_peak = pk;
            info->gpu_ns = g_ts;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 6: Hopkins SOCS EUV/DUV Photolithography & Adjoint OPC (Encode + Sync)
// ---------------------------------------------------------------------------

static void litho_row_geom(uint32_t N, uint32_t *rows_per_tg, uint32_t *tg_sz)
{
    if (N <= 128u) {
        *rows_per_tg = 4u;
        *tg_sz = 128u;
    } else if (N == 256u) {
        *rows_per_tg = 1u;
        *tg_sz = 32u;
    } else if (N == 512u) {
        *rows_per_tg = 2u;
        *tg_sz = 128u;
    } else if (N == 1024u) {
        *rows_per_tg = 1u;
        *tg_sz = 128u;
    } else {
        *rows_per_tg = 1u;
        *tg_sz = 256u;
    }
}

static void litho_col_geom(const semi_gpu_cache *c, uint32_t N,
                           uint32_t *k_cols, uint32_t *tg_sz)
{
    (void)c;
    if (N <= 32u) {
        *k_cols = 8u;
        *tg_sz = 128u;
    } else if (N <= 128u) {
        *k_cols = 8u;
        *tg_sz = 256u;
    } else if (N == 256u) {
        *k_cols = 4u;
        *tg_sz = 128u;
    } else if (N == 512u) {
        *k_cols = 4u;
        *tg_sz = 256u;
    } else if (N == 1024u) {
        *k_cols = 2u;
        *tg_sz = 256u;
    } else {
        *k_cols = 1u;
        *tg_sz = 256u;
    }
}

static bm_status litho_encode_core(
    bm_gpu_semi *ctx, id<MTLCommandBuffer> cb, bm_semi_buf mask_in,
    bm_semi_buf target_in, bm_semi_buf kernels_in, bm_semi_buf weights_in,
    bm_semi_buf mask_out, bm_semi_buf aerial_out, bm_semi_buf resist_out,
    bm_semi_buf grad_out, bm_semi_buf loss_out, bm_semi_buf summary,
    const bm_semi_litho_params *params, int want_sum, BmSemiScratch **sc_out)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_semi_litho_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;

    const uint32_t N = params->n, K = params->n_modes, S = params->n_steps;
    const size_t pix = (size_t)N * (size_t)N;
    const size_t fb = pix * sizeof(float);
    const size_t cb_one = pix * 2u * sizeof(float);
    const size_t cb_k = (size_t)K * cb_one;

    id<MTLBuffer> b_mi = (__bridge id<MTLBuffer>)mask_in.buf;
    id<MTLBuffer> b_ti = (__bridge id<MTLBuffer>)target_in.buf;
    id<MTLBuffer> b_ki = (__bridge id<MTLBuffer>)kernels_in.buf;
    id<MTLBuffer> b_wi = (__bridge id<MTLBuffer>)weights_in.buf;
    id<MTLBuffer> b_mo = (__bridge id<MTLBuffer>)mask_out.buf;
    id<MTLBuffer> b_ao = (__bridge id<MTLBuffer>)aerial_out.buf;
    id<MTLBuffer> b_ro = (__bridge id<MTLBuffer>)resist_out.buf;
    id<MTLBuffer> b_go = (__bridge id<MTLBuffer>)grad_out.buf;
    id<MTLBuffer> b_lo = (__bridge id<MTLBuffer>)loss_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, b_mi, mask_in.off, fb) ||
        !check_range(ctx->dev, b_ti, target_in.off, fb) ||
        !check_range(ctx->dev, b_ki, kernels_in.off, cb_k) ||
        !check_range(ctx->dev, b_wi, weights_in.off, (size_t)K * sizeof(float)) ||
        !check_range(ctx->dev, b_mo, mask_out.off, fb) ||
        !check_range(ctx->dev, b_ao, aerial_out.off, fb) ||
        !check_range(ctx->dev, b_ro, resist_out.off, fb)) {
        return BM_ERR_ARG;
    }
    if (b_go != nil && !check_range(ctx->dev, b_go, grad_out.off, fb)) return BM_ERR_ARG;
    if (b_lo != nil && !check_range(ctx->dev, b_lo, loss_out.off, (size_t)(S + 1u) * sizeof(float))) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(ctx->dev, b_sm, summary.off, SEMI_SUM_BYTES)) return BM_ERR_ARG;

    const semi_mtl_range outs[] = {
        {b_mo, mask_out.off, fb},
        {b_ao, aerial_out.off, fb},
        {b_ro, resist_out.off, fb},
        {b_go, grad_out.off, b_go != nil ? fb : 0u},
        {b_lo, loss_out.off, b_lo != nil ? (size_t)(S + 1u) * sizeof(float) : 0u},
        {b_sm, summary.off, b_sm != nil ? SEMI_SUM_BYTES : 0u},
    };
    const semi_mtl_range ins[] = {
        {b_mi, mask_in.off, fb},
        {b_ti, target_in.off, fb},
        {b_ki, kernels_in.off, cb_k},
        {b_wi, weights_in.off, (size_t)K * sizeof(float)},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 4u)) return BM_ERR_ARG;

    uint32_t rpt = 1u, tgs_r = 128u, k_cols = 2u, tgs_c = 256u;
    const semi_gpu_cache *c = lazy_cache_get(ctx);
    litho_row_geom(N, &rpt, &tgs_r);
    litho_col_geom(c, N, &k_cols, &tgs_c);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_SUMMARY_F32, 256u) ||
        !pso_fits(c, K_LITHO_VAL, 256u) || !pso_fits(c, K_LITHO_R_ROW_FFT, tgs_r) ||
        !pso_fits(c, K_LITHO_COL_FFT_1, tgs_c) || !pso_fits(c, K_LITHO_MUL_HK_IFFT, tgs_r) ||
        !pso_fits(c, K_LITHO_COL_IFFT_AER_GI_FFT, tgs_c) ||
        !pso_fits(c, K_LITHO_ROW_ADJOINT, tgs_r) ||
        !pso_fits(c, K_LITHO_COL_MASK_STEP, tgs_c) ||
        !pso_fits(c, K_LITHO_LOSS_RED, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    // Zero-transpose 6-dispatch scratch layout:
    //   SC_0: E_k / V_k batch K complex [K * N * N * 2]
    //   SC_1: M_hat / A_row 1 complex [N * N * 2]
    //   SC_2: m_tmp ping-pong real frame [N * N]
    semi_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = cb_k;
    need.priv[SC_1] = cb_one;
    need.priv[SC_2] = fb;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(SemiStatHost);
    BmSemiScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    id<MTLBuffer> buf_ek = sc->_priv[SC_0];
    id<MTLBuffer> buf_mh = sc->_priv[SC_1];
    id<MTLBuffer> buf_mtmp = sc->_priv[SC_2];
    enc_zero_stat(enc, c, st_b);

    SemiLithoP lp;
    memset(&lp, 0, sizeof lp);
    lp.N = N;
    lp.K = K;
    lp.n_steps = S;
    lp.rows_per_tg = rpt;
    lp.batch = k_cols;
    lp.tw_off = c->tw_off[log2_exact_u32(N)];
    if ((params->flags & BM_SEMI_LITHO_FLAG_UNCLAMPED) != 0u) lp.mask |= 1u;
    if (b_go != nil) lp.mask |= 2u;
    if (b_lo != nil) lp.mask |= 4u;
    lp.alpha = params->resist_alpha;
    lp.thresh = params->resist_thresh;
    lp.eta = params->step_size;
    lp.lam = params->reg_lambda;
    lp.inv_n2 = 1.0f / ((float)N * (float)N);

    // Ping-pong mask so step S finishes directly in mask_out
    id<MTLBuffer> m_cur = ((S & 1u) == 0u) ? b_mo : buf_mtmp;
    size_t m_cur_off = ((S & 1u) == 0u) ? mask_out.off : 0u;
    id<MTLBuffer> m_nxt = ((S & 1u) == 0u) ? buf_mtmp : b_mo;
    size_t m_nxt_off = ((S & 1u) == 0u) ? 0u : mask_out.off;

    uint32_t vn = (uint32_t)pix < 65536u ? (uint32_t)pix : 65536u;
    [enc setComputePipelineState:c->pso[K_LITHO_VAL]];
    [enc setBuffer:b_mi offset:mask_in.off atIndex:0];
    [enc setBuffer:b_ti offset:target_in.off atIndex:1];
    [enc setBuffer:b_ki offset:kernels_in.off atIndex:2];
    [enc setBuffer:b_wi offset:weights_in.off atIndex:3];
    [enc setBuffer:m_cur offset:m_cur_off atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&lp length:sizeof(lp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vn, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    const size_t smem_r = (size_t)rpt * (size_t)N * 2u * sizeof(float);
    const size_t smem_c = (size_t)k_cols * (size_t)N * 2u * sizeof(float);
    const MTLSize g_r1 = MTLSizeMake(div_up(N, rpt), 1u, 1u);
    const MTLSize g_rk = MTLSizeMake(div_up(K * N, rpt), 1u, 1u);
    const MTLSize g_c1 = MTLSizeMake(div_up(N, k_cols), 1u, 1u);
    const MTLSize tg_r = MTLSizeMake(tgs_r, 1u, 1u);
    const MTLSize tg_c = MTLSizeMake(tgs_c, 1u, 1u);

    for (uint32_t step = 0u; step <= S; step++) {
        lp.step_idx = step;
        const uint32_t need_grad = (step < S || b_go != nil) ? 1u : 0u;

        // Pass 1: Row forward FFT of mask M -> buf_mh
        [enc setComputePipelineState:c->pso[K_LITHO_R_ROW_FFT]];
        [enc setThreadgroupMemoryLength:smem_r atIndex:0];
        [enc setBuffer:m_cur offset:m_cur_off atIndex:0];
        [enc setBuffer:buf_mh offset:0u atIndex:1];
        [enc setBuffer:c->tw_buf offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:g_r1 threadsPerThreadgroup:tg_r];

        // Pass 2: Zero-transpose coalesced Col forward FFT of buf_mh in-place
        [enc setComputePipelineState:c->pso[K_LITHO_COL_FFT_1]];
        [enc setThreadgroupMemoryLength:smem_c atIndex:0];
        [enc setBuffer:buf_mh offset:0u atIndex:0];
        [enc setBuffer:c->tw_buf offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&lp length:sizeof(lp) atIndex:3];
        [enc dispatchThreadgroups:g_c1 threadsPerThreadgroup:tg_c];

        // Pass 3: All-K batched H_k * M_hat + Row IFFT -> buf_ek
        [enc setComputePipelineState:c->pso[K_LITHO_MUL_HK_IFFT]];
        [enc setThreadgroupMemoryLength:smem_r atIndex:0];
        [enc setBuffer:buf_mh offset:0u atIndex:0];
        [enc setBuffer:b_ki offset:kernels_in.off atIndex:1];
        [enc setBuffer:buf_ek offset:0u atIndex:2];
        [enc setBuffer:c->tw_buf offset:0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&lp length:sizeof(lp) atIndex:5];
        [enc dispatchThreadgroups:g_rk threadsPerThreadgroup:tg_r];

        // Pass 4: Zero-transpose fused all-K Col IFFT + Aerial + Resist + g_I + Col FFT(g_I * E_k)
        [enc setComputePipelineState:c->pso[K_LITHO_COL_IFFT_AER_GI_FFT]];
        [enc setThreadgroupMemoryLength:smem_c atIndex:0];
        [enc setBuffer:buf_ek offset:0u atIndex:0];
        [enc setBuffer:b_wi offset:weights_in.off atIndex:1];
        [enc setBuffer:b_ti offset:target_in.off atIndex:2];
        [enc setBuffer:b_ao offset:aerial_out.off atIndex:3];
        [enc setBuffer:b_ro offset:resist_out.off atIndex:4];
        [enc setBuffer:c->tw_buf offset:0u atIndex:5];
        [enc setBuffer:st_b offset:0u atIndex:6];
        [enc setBytes:&lp length:sizeof(lp) atIndex:7];
        [enc setBytes:&need_grad length:sizeof(need_grad) atIndex:8];
        [enc dispatchThreadgroups:g_c1 threadsPerThreadgroup:tg_c];

        if (b_lo != nil || (step == S && (b_sm != nil || want_sum))) {
            [enc setComputePipelineState:c->pso[K_LITHO_LOSS_RED]];
            [enc setBuffer:b_ro offset:resist_out.off atIndex:0];
            [enc setBuffer:b_ti offset:target_in.off atIndex:1];
            [enc setBuffer:m_cur offset:m_cur_off atIndex:2];
            [enc setBuffer:b_ao offset:aerial_out.off atIndex:3];
            [enc setBuffer:b_lo != nil ? b_lo : dum offset:b_lo != nil ? loss_out.off : 0u atIndex:4];
            [enc setBuffer:st_b offset:0u atIndex:5];
            [enc setBytes:&lp length:sizeof(lp) atIndex:6];
            [enc setBytes:&step length:sizeof(step) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        if (!need_grad) break;

        // Pass 5: 100% row-coalesced fused all-K Row FFT(V_k) + sum_k mu_k conj(H_k) G_k + Row IFFT(A_hat) -> buf_mh
        [enc setComputePipelineState:c->pso[K_LITHO_ROW_ADJOINT]];
        [enc setThreadgroupMemoryLength:smem_r atIndex:0];
        [enc setBuffer:buf_ek offset:0u atIndex:0];
        [enc setBuffer:b_ki offset:kernels_in.off atIndex:1];
        [enc setBuffer:b_wi offset:weights_in.off atIndex:2];
        [enc setBuffer:buf_mh offset:0u atIndex:3];
        [enc setBuffer:c->tw_buf offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc dispatchThreadgroups:g_r1 threadsPerThreadgroup:tg_r];

        // Pass 6: Fused Col IFFT(A_row) + Tikhonov Laplacian + Mask update / grad_out
        uint32_t w_grad_only = (step == S) ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_LITHO_COL_MASK_STEP]];
        [enc setThreadgroupMemoryLength:smem_c atIndex:0];
        [enc setBuffer:buf_mh offset:0u atIndex:0];
        [enc setBuffer:m_cur offset:m_cur_off atIndex:1];
        [enc setBuffer:m_nxt offset:m_nxt_off atIndex:2];
        [enc setBuffer:b_go != nil ? b_go : dum offset:b_go != nil ? grad_out.off : 0u atIndex:3];
        [enc setBuffer:c->tw_buf offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc setBytes:&w_grad_only length:sizeof(w_grad_only) atIndex:7];
        [enc dispatchThreadgroups:g_c1 threadsPerThreadgroup:tg_c];

        if (step < S) {
            id<MTLBuffer> tb = m_cur; m_cur = m_nxt; m_nxt = tb;
            size_t to = m_cur_off; m_cur_off = m_nxt_off; m_nxt_off = to;
        }
    }

    if (b_sm != nil || want_sum) {
        enc_summary(enc, c, b_ao, aerial_out.off, st_b, b_sm, summary.off, dum,
                    0u, (uint32_t)pix, 1u);
    }
    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_out != NULL) *sc_out = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_semi_litho_opc_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf mask_in, bm_semi_buf target_in,
    bm_semi_buf kernels_in, bm_semi_buf weights_in, bm_semi_buf mask_out,
    bm_semi_buf aerial_out, bm_semi_buf resist_out, bm_semi_buf grad_out,
    bm_semi_buf loss_out, bm_semi_buf summary,
    const bm_semi_litho_params *params)
{
    @autoreleasepool {
        return litho_encode_core(ctx, (__bridge id<MTLCommandBuffer>)cb,
                                 mask_in, target_in, kernels_in, weights_in,
                                 mask_out, aerial_out, resist_out, grad_out,
                                 loss_out, summary, params, 0, NULL);
    }
}

bm_status bm_gpu_semi_litho_opc_f32(
    bm_gpu_semi *ctx, bm_semi_buf mask_in, bm_semi_buf target_in,
    bm_semi_buf kernels_in, bm_semi_buf weights_in, bm_semi_buf mask_out,
    bm_semi_buf aerial_out, bm_semi_buf resist_out, bm_semi_buf grad_out,
    bm_semi_buf loss_out, const bm_semi_litho_params *params,
    bm_semi_info *info)
{
    bm_status st = bm_semi_litho_params_check(params);
    if (st != BM_OK) return st;
    const bm_semi_buf all[] = {mask_in,  target_in,  kernels_in,
                               weights_in, mask_out, aerial_out,
                               resist_out, grad_out, loss_out};
    int has_priv = 0;
    st = validate_sync_mode_bufs(ctx, all, 9u, &has_priv);
    if (st != BM_OK) return st;

    const size_t pix = (size_t)params->n * (size_t)params->n;
    const size_t fb = pix * sizeof(float);
    const size_t cb_k = (size_t)params->n_modes * pix * 2u * sizeof(float);
    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)mask_in.buf, mask_in.off, fb) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)target_in.buf, target_in.off, fb) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)kernels_in.buf, kernels_in.off, cb_k) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)weights_in.buf, weights_in.off, (size_t)params->n_modes * sizeof(float)) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)mask_out.buf, mask_out.off, fb) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)aerial_out.buf, aerial_out.off, fb) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)resist_out.buf, resist_out.off, fb) ||
        (grad_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)grad_out.buf, grad_out.off, fb)) ||
        (loss_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)loss_out.buf, loss_out.off, (size_t)(params->n_steps + 1u) * sizeof(float)))) {
        return BM_ERR_ARG;
    }

    bm_semi_mode eff = ctx->mode;
    if (eff == BM_SEMI_AUTO) {
        eff = (!has_priv && params->n <= 32u && params->n_modes <= 2u)
                  ? BM_SEMI_CPU
                  : BM_SEMI_GPU;
    }
    if (eff == BM_SEMI_CPU) {
        return bm_cpu_semi_litho_opc_f32(
            (const float *)shared_ptr(mask_in),
            (const float *)shared_ptr(target_in),
            (const float *)shared_ptr(kernels_in),
            (const float *)shared_ptr(weights_in),
            (float *)shared_ptr(mask_out), (float *)shared_ptr(aerial_out),
            (float *)shared_ptr(resist_out), (float *)shared_ptr(grad_out),
            (float *)shared_ptr(loss_out), params, info);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) return BM_ERR_METAL;
        BmSemiScratch *sc = nil;
        bm_semi_buf null_s = {NULL, 0u};
        st = litho_encode_core(ctx, cb, mask_in, target_in, kernels_in,
                               weights_in, mask_out, aerial_out, resist_out,
                               grad_out, loss_out, null_s, params,
                               info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL ? 1 : 0, &gns, NULL);
        const SemiStatHost hst = *(const SemiStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        if (wst != BM_OK) return wst;
        st = flags_to_status(hst.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)pix;
            info->iters_used = hst.max_iters;
            info->total_value = (double)hst.total_val;
            info->aux_value = (double)hst.aux_val;
            info->output_rms =
                (pix > 0u && hst.ssq_sc > 0.0f)
                    ? (double)hst.ssq_sc * sqrt((double)hst.ssq_ss / (double)pix)
                    : 0.0;
            info->output_peak = (double)hst.peak_val;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}
