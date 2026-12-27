// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/polymer.h>
#include <baremetal/timing.h>

#define BM_POLYMER_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers and range workers from src/cpu_polymer.c
BM_POLYMER_HIDDEN uint32_t bm_polymer_pcores(void);
BM_POLYMER_HIDDEN void bm_polymer_scft_split_ns(uint32_t n_s, float f_a,
                                                uint32_t *na_out,
                                                uint32_t *nb_out);
BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_beadspring_range(
    const float *pos_in, const float *vel_in, float *pos_out, float *vel_out,
    float *obs_out, float *stress_out,
    const bm_polymer_beadspring_params *params, uint32_t c0, uint32_t c1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_flory_range(
    const float *phi_in, const float *n_chain_in, const float *chi_in,
    float *thermo_out, float *mu_out, float *phi_alpha_out, float *phi_beta_out,
    float *hess_out, const bm_polymer_flory_params *params, uint32_t b0,
    uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *c2_out, uint32_t *cspin_out);
BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_rheology_range(
    const float *samples_in, const float *omega_in, const float *time_in,
    float *gp_out, float *gpp_out, float *gt_out, float *eta_star_out,
    float *props_out, const bm_polymer_rheology_params *params, uint32_t s0,
    uint32_t s1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_wlc_range(
    const float *query_x_in, const float *query_f_in,
    const float *point_params_in, float *force_out, float *ext_inv_out,
    float *compliance_out, float *work_out, float *lp_eff_out,
    const bm_polymer_wlc_params *params, uint32_t i0, uint32_t i1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
BM_POLYMER_HIDDEN bm_status bm_polymer_cpu_constitutive_range(
    const float *a_init_in, const float *flow_in, const float *mat_in,
    float *a_out, float *stress_out, float *obs_out, float *history_out,
    const bm_polymer_constitutive_params *params, uint32_t t0, uint32_t t1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);

#define PL_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define PL_POOL_KEEP 8u
#define PL_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define PL_SUM_BYTES ((size_t)BM_POLYMER_SUMMARY_WORDS * sizeof(uint32_t))
#define PL_ST_NONFINITE 1u
#define PL_ST_RANGE 2u
#define PL_ST_MEMORY 4u
#define PL_PI 3.14159265358979323846264338327950288
#define PL_TWO_PI 6.28318530717958647692528676655900577
#define PL_WCA_RC_MUL 1.1224620483093729814335330496792

#define PL_HETERO_SLOTS 32u
#define PL_HETERO_WINDOW 64u
#define PL_HETERO_ALONE_TICK 32u
#define PL_HETERO_MIN_FRAC 0.12
#define PL_HETERO_MAX_FRAC 0.98
#define PL_HETERO_HYSTERESIS 0.03
#define PL_HETERO_RATE_ALPHA 0.50
#define PL_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_polymer_mode m)
{
    return m >= BM_POLYMER_AUTO && m <= BM_POLYMER_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct pl_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} pl_mtl_range;

static inline int mtl_ranges_overlap(pl_mtl_range a, pl_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const pl_mtl_range *outs, size_t n_outs,
                              const pl_mtl_range *ins, size_t n_ins)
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

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_GPU || b == BM_ERR_GPU) return BM_ERR_GPU;
    if (a == BM_ERR_METAL || b == BM_ERR_METAL) return BM_ERR_METAL;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & PL_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & PL_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & PL_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline double merge_ssq_rms(float g_sc, float g_ss, double c_sc,
                                   double c_ss, size_t total_n)
{
    if (total_n == 0u) return 0.0;
    double a_sc = (double)g_sc, a_ss = (double)g_ss;
    if (!isfinite(a_sc) || !isfinite(a_ss) || !isfinite(c_sc) ||
        !isfinite(c_ss)) {
        return 0.0;
    }
    if (a_sc == 0.0) {
        return c_sc > 0.0 ? c_sc * sqrt(c_ss / (double)total_n) : 0.0;
    }
    if (c_sc == 0.0) return a_sc * sqrt(a_ss / (double)total_n);
    if (a_sc >= c_sc) {
        double r = c_sc / a_sc;
        return a_sc * sqrt((a_ss + c_ss * (r * r)) / (double)total_n);
    }
    double r = a_sc / c_sc;
    return c_sc * sqrt((c_ss + a_ss * (r * r)) / (double)total_n);
}

typedef struct pl_out_stride {
    bm_polymer_buf buf;
    uint64_t item_bytes;
} pl_out_stride;

// Strictly verifies ((buf.off & 127u) == 0u) and cache-line-disjoint 128B
// boundary across EVERY active writable output buffer simultaneously.
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const pl_out_stride *outs,
                                           size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    for (size_t k = 0u; k < n_outs; k++) {
        if (outs[k].buf.buf != NULL && outs[k].item_bytes > 0ull) {
            if ((outs[k].buf.off & 127u) != 0u) return 0u;
        }
    }
    uint32_t target = (uint32_t)(frac * (double)total + 0.5);
    if (target < 1u) target = 1u;
    if (target >= total) target = total - 1u;
    for (uint32_t dist = 0u; dist < total; dist++) {
        uint32_t cands[2];
        uint32_t nc = 0u;
        if (dist == 0u) {
            cands[nc++] = target;
        } else {
            if (target + dist < total) cands[nc++] = target + dist;
            if (target > dist) cands[nc++] = target - dist;
        }
        for (uint32_t ci = 0u; ci < nc; ci++) {
            uint32_t s = cands[ci];
            int ok = 1;
            for (size_t k = 0u; k < n_outs; k++) {
                if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) {
                    continue;
                }
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)outs[k].buf.buf;
                uintptr_t addr = (uintptr_t)mb.contents + outs[k].buf.off +
                                 (uintptr_t)((uint64_t)s * outs[k].item_bytes);
                if ((addr & 127u) != 0u) {
                    ok = 0;
                    break;
                }
            }
            if (ok) return s;
        }
    }
    return 0u;
}

static inline const float *shared_f32_ro(bm_polymer_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_polymer_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// Host/device shared structs (16B-aligned)
typedef struct PlSsq {
    float sc;
    float ss;
} PlSsq;

typedef struct PlStatHost {
    uint32_t status_flags;
    uint32_t iters_done;
    uint32_t counts[4];
    float total;
    float aux;
    float peak;
    PlSsq ssq;
    uint32_t scft_converged;
    float scft_mean_wp;
    float scft_q_eff;
    float scft_f_int;
    float scft_max_inc;
    float scft_sum_r2;
    float scft_mean_a;
    float scft_mean_b;
    float scft_max_adj;
    float scft_last_Q;
    float scft_last_F;
    float scft_last_rms;
    uint32_t scft_hist_cnt;
    float scft_new_mean_wp;
    float scft_prev_rms;
    uint32_t pad[2];
} PlStatHost;

typedef struct PlBsP {
    uint32_t n_chains, n_beads, n_steps, c0;
    uint32_t c1, mask, want_stats, mc;
    float dt, half_dt, half_dt_m, mass;
    float k_fene, r02_fene, k_harm, r0_harm;
    float eps_wca, sig2_wca, rc2_wca, kappa_bend;
    float gamma_lang, c1_ou, c2_ou, box_len;
    float inv_box, inv_vol, cell_scale, pad0;
    uint32_t seed_lo, seed_hi, step_cur, pad1;
} PlBsP;

typedef struct PlScftP {
    uint32_t nx, ny, nz, nh;
    uint32_t n_s, na, nb, n_iters;
    uint32_t anderson_m, iter_cur, step_cur, mode;
    uint32_t rows_per_tg, want_stats, mask, pad0;
    float f_a, chi_n, rg2, dsa;
    float dsb, lx, ly, lz;
    float mix_plus, mix_minus, tol, w_a_cur;
    float w_b_cur, inv_ngrid, f_hom, pad1;
} PlScftP;

typedef struct PlFloryP {
    uint32_t n_batches, n_comp, max_iters, b0;
    uint32_t b1, mask, want_stats, stride_sm;
    float tol, pad0, pad1, pad2;
} PlFloryP;

typedef struct PlRheoP {
    uint32_t n_samples, n_freqs, n_modes, s0;
    uint32_t s1, mask, want_stats, pad0;
} PlRheoP;

typedef struct PlWlcP {
    uint32_t n_points, model, i0, i1;
    uint32_t mask, want_stats, pad0, pad1;
    float kbt, l_p0, contour_len, k_stretch;
    float l_bjerrum, charge_spacing, kappa_debye, pad2;
} PlWlcP;

typedef struct PlConstP {
    uint32_t n_traj, n_steps, t0, t1;
    uint32_t mask, want_stats, pad0, pad1;
    float dt, pad2, pad3, pad4;
} PlConstP;

#define PL_RED_MAX_TG 64u
#define PL_STAT_SH_BYTES 4096u

typedef struct PlRedP {
    uint32_t count, n_tg, pad1, pad2;
} PlRedP;

typedef struct PlSumP {
    uint32_t iterations, div_tot, div_aux, use_counts;
    uint32_t c0, c1, c2, c3;
    float fixed_aux;
    uint32_t use_fixed_aux, pad0, pad1;
} PlSumP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Types, Atomics, Subnormal Guards, TG FFT, Stats & Summary
// ---------------------------------------------------------------------------

static NSString *polymer_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define PL_ST_NONFINITE 1u\n"
        "#define PL_ST_RANGE 2u\n"
        "#define PL_ST_MEMORY 4u\n"
        "#define PL_PI 3.14159265358979323846f\n"
        "#define PL_TWO_PI 6.28318530717958647693f\n"
        "#define PL_FLT_MIN 1.17549435e-38f\n"
        "\n"
        "struct PlSsq { float sc; float ss; };\n"
        "struct PlStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint iters_done;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint total_u;\n"
        "    atomic_uint aux_u;\n"
        "    atomic_uint peak_u;\n"
        "    PlSsq ssq;\n"
        "    uint scft_converged;\n"
        "    atomic_uint scft_mean_wp_u;\n"
        "    atomic_uint scft_q_eff_u;\n"
        "    atomic_uint scft_f_int_u;\n"
        "    atomic_uint scft_max_inc_u;\n"
        "    atomic_uint scft_sum_r2_u;\n"
        "    atomic_uint scft_mean_a_u;\n"
        "    atomic_uint scft_mean_b_u;\n"
        "    atomic_uint scft_max_adj_u;\n"
        "    float scft_last_Q;\n"
        "    float scft_last_F;\n"
        "    float scft_last_rms;\n"
        "    uint scft_hist_cnt;\n"
        "    atomic_uint scft_new_mean_wp_u;\n"
        "    float scft_prev_rms;\n"
        "    uint pad[2];\n"
        "};\n"
        "struct PlBsP {\n"
        "    uint n_chains, n_beads, n_steps, c0;\n"
        "    uint c1, mask, want_stats, mc;\n"
        "    float dt, half_dt, half_dt_m, mass;\n"
        "    float k_fene, r02_fene, k_harm, r0_harm;\n"
        "    float eps_wca, sig2_wca, rc2_wca, kappa_bend;\n"
        "    float gamma_lang, c1_ou, c2_ou, box_len;\n"
        "    float inv_box, inv_vol, cell_scale, pad0;\n"
        "    uint seed_lo, seed_hi, step_cur, pad1;\n"
        "};\n"
        "struct PlScftP {\n"
        "    uint nx, ny, nz, nh;\n"
        "    uint n_s, na, nb, n_iters;\n"
        "    uint anderson_m, iter_cur, step_cur, mode;\n"
        "    uint rows_per_tg, want_stats, mask, pad0;\n"
        "    float f_a, chi_n, rg2, dsa;\n"
        "    float dsb, lx, ly, lz;\n"
        "    float mix_plus, mix_minus, tol, w_a_cur;\n"
        "    float w_b_cur, inv_ngrid, f_hom, pad1;\n"
        "};\n"
        "struct PlFloryP {\n"
        "    uint n_batches, n_comp, max_iters, b0;\n"
        "    uint b1, mask, want_stats, stride_sm;\n"
        "    float tol, pad0, pad1, pad2;\n"
        "};\n"
        "struct PlRheoP {\n"
        "    uint n_samples, n_freqs, n_modes, s0;\n"
        "    uint s1, mask, want_stats, pad0;\n"
        "};\n"
        "struct PlWlcP {\n"
        "    uint n_points, model, i0, i1;\n"
        "    uint mask, want_stats, pad0, pad1;\n"
        "    float kbt, l_p0, contour_len, k_stretch;\n"
        "    float l_bjerrum, charge_spacing, kappa_debye, pad2;\n"
        "};\n"
        "struct PlConstP {\n"
        "    uint n_traj, n_steps, t0, t1;\n"
        "    uint mask, want_stats, pad0, pad1;\n"
        "    float dt, pad2, pad3, pad4;\n"
        "};\n"
        "struct PlRedP { uint count, n_tg, pad1, pad2; };\n"
        "struct PlSumP {\n"
        "    uint iterations, div_tot, div_aux, use_counts;\n"
        "    uint c0, c1, c2, c3;\n"
        "    float fixed_aux;\n"
        "    uint use_fixed_aux, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline void pl_set_flag(device PlStat *st, uint fl) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "static inline bool pl_has_err(device const PlStat *st) {\n"
        "    return atomic_load_explicit((device atomic_uint *)&st->status_flags, memory_order_relaxed) != 0u;\n"
        "}\n"
        "static inline void pl_atomic_add_f(device atomic_uint *addr, float val) {\n"
        "    if (val == 0.0f) return;\n"
        "    uint old = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    while (true) {\n"
        "        uint nv = as_type<uint>(as_type<float>(old) + val);\n"
        "        if (atomic_compare_exchange_weak_explicit(addr, &old, nv,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline void pl_atomic_max_f(device atomic_uint *addr, float val) {\n"
        "    if (val <= 0.0f) return;\n"
        "    uint old = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    while (val > as_type<float>(old)) {\n"
        "        uint nv = as_type<uint>(val);\n"
        "        if (atomic_compare_exchange_weak_explicit(addr, &old, nv,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline bool pl_pos_ok(float v) {\n"
        "    if (!isfinite(v) || !(v >= PL_FLT_MIN)) return false;\n"
        "    float inv = 1.0f / v;\n"
        "    return isfinite(inv) && inv >= PL_FLT_MIN;\n"
        "}\n"
        "static inline PlSsq ssq_add(PlSsq s, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return s;\n"
        "    if (!isfinite(ax)) return PlSsq{ax, 1.0f};\n"
        "    if (!isfinite(s.sc)) return s;\n"
        "    if (s.sc == 0.0f) return PlSsq{ax, 1.0f};\n"
        "    if (ax <= s.sc) {\n"
        "        float r = ax / s.sc;\n"
        "        return PlSsq{s.sc, s.ss + r * r};\n"
        "    }\n"
        "    float r = s.sc / ax;\n"
        "    return PlSsq{ax, 1.0f + s.ss * (r * r)};\n"
        "}\n"
        "static inline PlSsq ssq_merge(PlSsq a, PlSsq b) {\n"
        "    if (b.sc == 0.0f) return a;\n"
        "    if (a.sc == 0.0f) return b;\n"
        "    if (!isfinite(a.sc) || !isfinite(a.ss)) return a;\n"
        "    if (!isfinite(b.sc) || !isfinite(b.ss)) return b;\n"
        "    if (a.sc >= b.sc) {\n"
        "        float r = b.sc / a.sc;\n"
        "        return PlSsq{a.sc, a.ss + b.ss * (r * r)};\n"
        "    }\n"
        "    float r = a.sc / b.sc;\n"
        "    return PlSsq{b.sc, b.ss + a.ss * (r * r)};\n"
        "}\n"
        "static inline uint swz16(uint i) { return i + (i >> 4); }\n"
        "\n"
        "static inline void tg_fft_c2c(threadgroup float2 *buf, uint n, bool inv,\n"
        "                              uint lid, uint stride_t, device const float2 *tw) {\n"
        "    // Bit-reversal permutation\n"
        "    uint logn = ctz(n);\n"
        "    for (uint i = lid; i < n; i += stride_t) {\n"
        "        uint j = reverse_bits(i) >> (32u - logn);\n"
        "        if (i < j) {\n"
        "            float2 tmp = buf[swz16(i)];\n"
        "            buf[swz16(i)] = buf[swz16(j)];\n"
        "            buf[swz16(j)] = tmp;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sgn = inv ? 1.0f : -1.0f;\n"
        "    uint half_n = n >> 1;\n"
        "    for (uint log_h = 0u; (1u << log_h) < n; log_h++) {\n"
        "        uint half_len = 1u << log_h;\n"
        "        uint mask_h = half_len - 1u;\n"
        "        uint step = n >> (log_h + 1u);\n"
        "        for (uint b = lid; b < half_n; b += stride_t) {\n"
        "            uint blk = b >> log_h;\n"
        "            uint k = b & mask_h;\n"
        "            uint u = (blk << (log_h + 1u)) + k;\n"
        "            uint v = u + half_len;\n"
        "            float2 w = tw[k * step];\n"
        "            float wr = w.x, wi = sgn * w.y;\n"
        "            float2 a = buf[swz16(u)];\n"
        "            float2 c = buf[swz16(v)];\n"
        "            float2 t = float2(c.x * wr - c.y * wi, c.x * wi + c.y * wr);\n"
        "            buf[swz16(u)] = a + t;\n"
        "            buf[swz16(v)] = a - t;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (inv) {\n"
        "        float sc = 1.0f / (float)n;\n"
        "        for (uint i = lid; i < n; i += stride_t) buf[swz16(i)] *= sc;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Strided TG-SRAM C2C FFT for full-2D SRAM SCFT (100% uniform barriers)\n"
        "static inline void tg_fft_strided(threadgroup float2 *buf, uint stride,\n"
        "                                  uint n, bool inv, uint lid, uint stride_t,\n"
        "                                  device const float2 *tw, bool active) {\n"
        "    uint logn = ctz(n);\n"
        "    if (active) {\n"
        "        for (uint i = lid; i < n; i += stride_t) {\n"
        "            uint j = reverse_bits(i) >> (32u - logn);\n"
        "            if (i < j) {\n"
        "                float2 tmp = buf[i * stride];\n"
        "                buf[i * stride] = buf[j * stride];\n"
        "                buf[j * stride] = tmp;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sgn = inv ? 1.0f : -1.0f;\n"
        "    uint half_n = n >> 1;\n"
        "    for (uint log_h = 0u; (1u << log_h) < n; log_h++) {\n"
        "        uint half_len = 1u << log_h;\n"
        "        uint mask_h = half_len - 1u;\n"
        "        uint step = n >> (log_h + 1u);\n"
        "        if (active) {\n"
        "            for (uint b = lid; b < half_n; b += stride_t) {\n"
        "                uint blk = b >> log_h;\n"
        "                uint k = b & mask_h;\n"
        "                uint u = ((blk << (log_h + 1u)) + k) * stride;\n"
        "                uint v = u + half_len * stride;\n"
        "                float2 w = tw[k * step];\n"
        "                float wr = w.x, wi = sgn * w.y;\n"
        "                float2 a = buf[u];\n"
        "                float2 c = buf[v];\n"
        "                float2 t = float2(c.x * wr - c.y * wi, c.x * wi + c.y * wr);\n"
        "                buf[u] = a + t;\n"
        "                buf[v] = a - t;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (inv) {\n"
        "        if (active) {\n"
        "            float sc = 1.0f / (float)n;\n"
        "            for (uint i = lid; i < n; i += stride_t) buf[i * stride] *= sc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Double-float (48-bit / ~14.5-digit) arithmetic for Anderson Gram & solve\n"
        "static inline float2 df2_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df2_qts(float a, float b) {\n"
        "    float s = a + b;\n"
        "    return float2(s, b - (s - a));\n"
        "}\n"
        "static inline float2 df2_add(float2 a, float2 b) {\n"
        "    float2 s = df2_two_sum(a.x, b.x);\n"
        "    float2 t = df2_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df2_qts(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df2_qts(s.x, s.y);\n"
        "}\n"
        "static inline float2 df2_sub(float2 a, float2 b) {\n"
        "    return df2_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 df2_mul(float2 a, float2 b) {\n"
        "    float p = a.x * b.x;\n"
        "    float e = fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x);\n"
        "    return df2_qts(p, e);\n"
        "}\n"
        "static inline float2 df2_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df2_sub(a, df2_mul(b, float2(q1, 0.0f)));\n"
        "    float q2 = r.x / b.x;\n"
        "    r = df2_sub(r, df2_mul(b, float2(q2, 0.0f)));\n"
        "    float q3 = r.x / b.x;\n"
        "    return df2_add(df2_qts(q1, q2), float2(q3, 0.0f));\n"
        "}\n"
        "\n"
        "kernel void k_init_stat(device PlStat *st [[buffer(0)]]) {\n"
        "    atomic_store_explicit(&st->status_flags, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->iters_done, 0u, memory_order_relaxed);\n"
        "    for (uint i = 0u; i < 4u; i++) atomic_store_explicit(&st->counts[i], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->total_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->aux_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->peak_u, 0u, memory_order_relaxed);\n"
        "    st->ssq = PlSsq{0.0f, 0.0f};\n"
        "    st->scft_converged = 0u;\n"
        "    atomic_store_explicit(&st->scft_mean_wp_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->scft_q_eff_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->scft_f_int_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->scft_max_inc_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->scft_sum_r2_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->scft_mean_a_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->scft_mean_b_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->scft_max_adj_u, 0u, memory_order_relaxed);\n"
        "    st->scft_last_Q = 1.0f;\n"
        "    st->scft_last_F = 0.0f;\n"
        "    st->scft_last_rms = 0.0f;\n"
        "    st->scft_hist_cnt = 0u;\n"
        "    atomic_store_explicit(&st->scft_new_mean_wp_u, 0u, memory_order_relaxed);\n"
        "    st->scft_prev_rms = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void k_reduce_stats(device const float *arr [[buffer(0)]],\n"
        "                           device PlStat *st [[buffer(1)]],\n"
        "                           device float4 *part [[buffer(2)]],\n"
        "                           constant PlRedP &rp [[buffer(3)]],\n"
        "                           uint tid [[thread_index_in_threadgroup]],\n"
        "                           uint gid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = pl_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    PlSsq s = PlSsq{0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    uint step = rp.n_tg * 256u;\n"
        "    for (uint i = gid * 256u + tid; i < rp.count; i += step) {\n"
        "        float v = arr[i];\n"
        "        if (!isfinite(v)) { pl_set_flag(st, PL_ST_NONFINITE); }\n"
        "        else {\n"
        "            float av = fabs(v);\n"
        "            if (av > pk) pk = av;\n"
        "            s = ssq_add(s, v);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float s_sc[256], s_ss[256], s_pk[256];\n"
        "    s_sc[tid] = s.sc; s_ss[tid] = s.ss; s_pk[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1) {\n"
        "        if (tid < off) {\n"
        "            PlSsq m = ssq_merge(PlSsq{s_sc[tid], s_ss[tid]}, PlSsq{s_sc[tid + off], s_ss[tid + off]});\n"
        "            s_sc[tid] = m.sc; s_ss[tid] = m.ss;\n"
        "            s_pk[tid] = fmax(s_pk[tid], s_pk[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) part[gid] = float4(s_sc[0], s_ss[0], s_pk[0], 0.0f);\n"
        "}\n"
        "\n"
        "kernel void k_reduce_merge(device const float4 *part [[buffer(0)]],\n"
        "                           device PlStat *st [[buffer(1)]],\n"
        "                           constant PlRedP &rp [[buffer(2)]],\n"
        "                           uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = pl_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    PlSsq s = PlSsq{0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    if (tid < rp.n_tg) {\n"
        "        float4 v = part[tid];\n"
        "        s = PlSsq{v.x, v.y}; pk = v.z;\n"
        "    }\n"
        "    threadgroup float s_sc[64], s_ss[64], s_pk[64];\n"
        "    s_sc[tid] = s.sc; s_ss[tid] = s.ss; s_pk[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 32u; off > 0u; off >>= 1) {\n"
        "        if (tid < off) {\n"
        "            PlSsq m = ssq_merge(PlSsq{s_sc[tid], s_ss[tid]}, PlSsq{s_sc[tid + off], s_ss[tid + off]});\n"
        "            s_sc[tid] = m.sc; s_ss[tid] = m.ss;\n"
        "            s_pk[tid] = fmax(s_pk[tid], s_pk[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->ssq = PlSsq{s_sc[0], s_ss[0]};\n"
        "        atomic_store_explicit(&st->peak_u, as_type<uint>(s_pk[0]), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(device const PlStat *st [[buffer(0)]],\n"
        "                            device uint *summary [[buffer(1)]],\n"
        "                            constant PlSumP &sp [[buffer(2)]]) {\n"
        "    uint sf = atomic_load_explicit((device atomic_uint *)&st->status_flags, memory_order_relaxed);\n"
        "    float code = 0.0f;\n"
        "    if ((sf & PL_ST_MEMORY) != 0u) code = 3.0f;\n"
        "    else if ((sf & PL_ST_NONFINITE) != 0u) code = 1.0f;\n"
        "    else if ((sf & PL_ST_RANGE) != 0u) code = 2.0f;\n"
        "    float tot = as_type<float>(atomic_load_explicit((device atomic_uint *)&st->total_u, memory_order_relaxed));\n"
        "    float aux = as_type<float>(atomic_load_explicit((device atomic_uint *)&st->aux_u, memory_order_relaxed));\n"
        "    float pk  = as_type<float>(atomic_load_explicit((device atomic_uint *)&st->peak_u, memory_order_relaxed));\n"
        "    if (sp.div_tot > 0u) tot /= (float)sp.div_tot;\n"
        "    if (sp.use_fixed_aux != 0u) aux = sp.fixed_aux;\n"
        "    else if (sp.div_aux > 0u) aux /= (float)sp.div_aux;\n"
        "    summary[0] = as_type<uint>(tot);\n"
        "    summary[1] = as_type<uint>(aux);\n"
        "    summary[2] = as_type<uint>(pk);\n"
        "    summary[3] = as_type<uint>(code);\n"
        "    if (sp.use_counts != 0u) {\n"
        "        for (uint i = 0u; i < 4u; i++)\n"
        "            summary[4u + i] = atomic_load_explicit((device atomic_uint *)&st->counts[i], memory_order_relaxed);\n"
        "    } else {\n"
        "        summary[4] = sp.c0; summary[5] = sp.c1; summary[6] = sp.c2; summary[7] = sp.c3;\n"
        "    }\n"
        "    uint iters = atomic_load_explicit((device atomic_uint *)&st->iters_done, memory_order_relaxed);\n"
        "    summary[8] = iters > 0u ? iters : sp.iterations;\n"
        "    summary[9] = as_type<uint>(st->ssq.sc);\n"
        "    summary[10] = as_type<uint>(st->ssq.ss);\n"
        "    summary[11] = sf;\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (Bead-Spring MD) & Pillar 2 (SCFT 2D/3D Single-CB)
// ---------------------------------------------------------------------------

static NSString *polymer_msl_part2(void)
{
    static const char s[] =
        "static inline void pl_philox_gauss3(uint c0, uint c1, uint c2, uint k0, uint k1,\n"
        "                                    thread float &g0, thread float &g1, thread float &g2) {\n"
        "    uint c3 = 0u;\n"
        "    for (int it = 0; it < 10; it++) {\n"
        "        uint hi0 = mulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;\n"
        "        uint hi1 = mulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;\n"
        "        c0 = hi1 ^ c1 ^ k0; c1 = lo1;\n"
        "        c2 = hi0 ^ c3 ^ k1; c3 = lo0;\n"
        "        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;\n"
        "    }\n"
        "    const float sc = 5.9604644775390625e-8f;\n"
        "    float u0 = ((float)(c0 >> 8) + 0.5f) * sc;\n"
        "    float u1 = ((float)(c1 >> 8) + 0.5f) * sc;\n"
        "    float u2 = ((float)(c2 >> 8) + 0.5f) * sc;\n"
        "    float u3 = ((float)(c3 >> 8) + 0.5f) * sc;\n"
        "    float rad0 = sqrt(-2.0f * log(u0));\n"
        "    float rad1 = sqrt(-2.0f * log(u2));\n"
        "    float s0, co0;\n"
        "    s0 = sincos(PL_TWO_PI * u1, co0);\n"
        "    g0 = rad0 * co0;\n"
        "    g1 = rad0 * s0;\n"
        "    g2 = rad1 * cos(PL_TWO_PI * u3);\n"
        "}\n"
        "\n"
        "static inline float pl_mic(float d, float box, float inv_box) {\n"
        "    if (box > 0.0f) d -= box * rint(d * inv_box);\n"
        "    return d;\n"
        "}\n"
        "\n"
        "// Pillar 1 fast TG-SRAM kernel (1 TG = 128 threads = 1 polymer chain, nb <= 512)\n"
        "// Dynamic TG memory layout (floats):\n"
        "//   px[nb], py[nb], pz[nb], vx[nb], vy[nb], vz[nb], fx[nb], fy[nb], fz[nb]\n"
        "//   followed by int cell_head[ncells], int cell_next[nb]\n"
        "kernel void k_bs_sram(device const float *pos_in [[buffer(0)]],\n"
        "                      device const float *vel_in [[buffer(1)]],\n"
        "                      device float *pos_out [[buffer(2)]],\n"
        "                      device float *vel_out [[buffer(3)]],\n"
        "                      device float *obs_out [[buffer(4)]],\n"
        "                      device float *stress_out [[buffer(5)]],\n"
        "                      device PlStat *st [[buffer(6)]],\n"
        "                      constant PlBsP &p [[buffer(7)]],\n"
        "                      threadgroup float *sm [[threadgroup(0)]],\n"
        "                      uint tid [[thread_index_in_threadgroup]],\n"
        "                      uint gid [[threadgroup_position_in_grid]]) {\n"
        "    const uint ch = p.c0 + gid;\n"
        "    if (ch >= p.c1) return;\n"
        "    const uint nb = p.n_beads;\n"
        "    const uint mc = p.mc;\n"
        "    const uint ncells = mc * mc * mc;\n"
        "    threadgroup float *px = sm;\n"
        "    threadgroup float *py = px + nb;\n"
        "    threadgroup float *pz = py + nb;\n"
        "    threadgroup float *vx = pz + nb;\n"
        "    threadgroup float *vy = vx + nb;\n"
        "    threadgroup float *vz = vy + nb;\n"
        "    threadgroup float *fx = vz + nb;\n"
        "    threadgroup float *fy = fx + nb;\n"
        "    threadgroup float *fz = fy + nb;\n"
        "    threadgroup atomic_int *chead = (threadgroup atomic_int *)(fz + nb);\n"
        "    threadgroup int *cnext = (threadgroup int *)(chead + ncells);\n"
        "    threadgroup atomic_uint tg_err[1];\n"
        "    threadgroup float red[16];\n"
        "\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_err[0], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const uint base = ch * nb * 3u;\n"
        "    uint lerr = 0u;\n"
        "    for (uint i = tid; i < nb; i += 128u) {\n"
        "        float x0 = pos_in[base + i * 3u + 0u];\n"
        "        float y0 = pos_in[base + i * 3u + 1u];\n"
        "        float z0 = pos_in[base + i * 3u + 2u];\n"
        "        float u0 = vel_in[base + i * 3u + 0u];\n"
        "        float v0 = vel_in[base + i * 3u + 1u];\n"
        "        float w0 = vel_in[base + i * 3u + 2u];\n"
        "        if (!isfinite(x0) || !isfinite(y0) || !isfinite(z0) ||\n"
        "            !isfinite(u0) || !isfinite(v0) || !isfinite(w0)) lerr |= PL_ST_NONFINITE;\n"
        "        px[i] = x0; py[i] = y0; pz[i] = z0;\n"
        "        vx[i] = u0; vy[i] = v0; vz[i] = w0;\n"
        "    }\n"
        "    if (lerr != 0u) atomic_fetch_or_explicit(&tg_err[0], lerr, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint e0 = atomic_load_explicit(&tg_err[0], memory_order_relaxed);\n"
        "    if (e0 != 0u) { if (tid == 0u) pl_set_flag(st, e0); return; }\n"
        "\n"
        "    const int d_lo = (mc >= 3u) ? -1 : 0;\n"
        "    const int d_hi = (mc == 1u) ? 0 : 1;\n"
        "    float u_pot_loc = 0.0f, u_bond_loc = 0.0f;\n"
        "    float v00 = 0.0f, v11 = 0.0f, v22 = 0.0f, v01 = 0.0f, v02 = 0.0f, v12 = 0.0f;\n"
        "\n"
        "    for (uint step = 0u; step <= p.n_steps; step++) {\n"
        "        // Build periodic cell list in TG-SRAM when WCA + periodic box active\n"
        "        if (p.eps_wca > 0.0f && p.box_len > 0.0f) {\n"
        "            for (uint c = tid; c < ncells; c += 128u)\n"
        "                atomic_store_explicit(&chead[c], -1, memory_order_relaxed);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint i = tid; i < nb; i += 128u) {\n"
        "                float wx = px[i] - p.box_len * floor(px[i] * p.inv_box);\n"
        "                float wy = py[i] - p.box_len * floor(py[i] * p.inv_box);\n"
        "                float wz = pz[i] - p.box_len * floor(pz[i] * p.inv_box);\n"
        "                if (!isfinite(wx) || !isfinite(wy) || !isfinite(wz)) {\n"
        "                    atomic_fetch_or_explicit(&tg_err[0], PL_ST_NONFINITE, memory_order_relaxed);\n"
        "                    continue;\n"
        "                }\n"
        "                int cx = clamp((int)floor(wx * p.cell_scale), 0, (int)mc - 1);\n"
        "                int cy = clamp((int)floor(wy * p.cell_scale), 0, (int)mc - 1);\n"
        "                int cz = clamp((int)floor(wz * p.cell_scale), 0, (int)mc - 1);\n"
        "                uint cid = ((uint)cz * mc + (uint)cy) * mc + (uint)cx;\n"
        "                cnext[i] = atomic_exchange_explicit(&chead[cid], (int)i, memory_order_relaxed);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint ew = atomic_load_explicit(&tg_err[0], memory_order_relaxed);\n"
        "            if (ew != 0u) { if (tid == 0u) pl_set_flag(st, ew); return; }\n"
        "        }\n"
        "\n"
        "        const bool is_last = (step == p.n_steps);\n"
        "        u_pot_loc = 0.0f; u_bond_loc = 0.0f;\n"
        "        v00 = 0.0f; v11 = 0.0f; v22 = 0.0f; v01 = 0.0f; v02 = 0.0f; v12 = 0.0f;\n"
        "        uint serr = 0u;\n"
        "\n"
        "        for (uint i = tid; i < nb; i += 128u) {\n"
        "            float xi = px[i], yi = py[i], zi = pz[i];\n"
        "            float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;\n"
        "            // Bonded FENE + harmonic (left i-1 and right i+1; only right adds energy/virial)\n"
        "            if (p.k_fene > 0.0f || p.k_harm > 0.0f) {\n"
        "                for (int dir = 0; dir < 2; dir++) {\n"
        "                    if ((dir == 0 && i == 0u) || (dir == 1 && i + 1u >= nb)) continue;\n"
        "                    uint j = (dir == 0) ? (i - 1u) : (i + 1u);\n"
        "                    float dx = xi - px[j], dy = yi - py[j], dz = zi - pz[j];\n"
        "                    float r2 = dx * dx + dy * dy + dz * dz;\n"
        "                    if (!isfinite(r2)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    float fsc = 0.0f;\n"
        "                    if (p.k_fene > 0.0f) {\n"
        "                        float denom = 1.0f - r2 / p.r02_fene;\n"
        "                        if (!isfinite(denom)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                        if (!(denom >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; continue; }\n"
        "                        float lnd = log(denom);\n"
        "                        if (!isfinite(lnd)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                        if (dir == 1 && is_last) u_bond_loc += -0.5f * p.k_fene * p.r02_fene * lnd;\n"
        "                        fsc += -p.k_fene / denom;\n"
        "                    }\n"
        "                    if (p.k_harm > 0.0f) {\n"
        "                        if (p.r0_harm == 0.0f) {\n"
        "                            if (dir == 1 && is_last) u_bond_loc += 0.5f * p.k_harm * r2;\n"
        "                            fsc += -p.k_harm;\n"
        "                        } else {\n"
        "                            float r = sqrt(r2);\n"
        "                            if (!(r >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; continue; }\n"
        "                            float dr = r - p.r0_harm;\n"
        "                            if (dir == 1 && is_last) u_bond_loc += 0.5f * p.k_harm * dr * dr;\n"
        "                            fsc += (-p.k_harm * dr) / r;\n"
        "                        }\n"
        "                    }\n"
        "                    float bx = fsc * dx, by = fsc * dy, bz = fsc * dz;\n"
        "                    if (!isfinite(bx) || !isfinite(by) || !isfinite(bz)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    fxi += bx; fyi += by; fzi += bz;\n"
        "                    if (dir == 1 && is_last) {\n"
        "                        v00 += dx * bx; v11 += dy * by; v22 += dz * bz;\n"
        "                        v01 += dx * by; v02 += dx * bz; v12 += dy * bz;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            // Kratky-Porod 3-bead bending for triplets centered at i-1, i, i+1\n"
        "            if (p.kappa_bend > 0.0f && nb >= 3u) {\n"
        "                for (int off = -1; off <= 1; off++) {\n"
        "                    int ic = (int)i + off;\n"
        "                    if (ic < 1 || ic >= (int)nb - 1) continue;\n"
        "                    uint c = (uint)ic;\n"
        "                    float ux = px[c] - px[c - 1u], uy = py[c] - py[c - 1u], uz = pz[c] - pz[c - 1u];\n"
        "                    float vx_ = px[c + 1u] - px[c], vy_ = py[c + 1u] - py[c], vz_ = pz[c + 1u] - pz[c];\n"
        "                    float a = sqrt(ux * ux + uy * uy + uz * uz);\n"
        "                    float b = sqrt(vx_ * vx_ + vy_ * vy_ + vz_ * vz_);\n"
        "                    if (!isfinite(a) || !isfinite(b)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    if (!(a >= PL_FLT_MIN) || !(b >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; continue; }\n"
        "                    float uhx = ux / a, uhy = uy / a, uhz = uz / a;\n"
        "                    float vhx = vx_ / b, vhy = vy_ / b, vhz = vz_ / b;\n"
        "                    float ct = uhx * vhx + uhy * vhy + uhz * vhz;\n"
        "                    if (!isfinite(ct)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    ct = clamp(ct, -1.0f, 1.0f);\n"
        "                    float ka = p.kappa_bend / a, kb = p.kappa_bend / b;\n"
        "                    float gux = ka * (vhx - ct * uhx), guy = ka * (vhy - ct * uhy), guz = ka * (vhz - ct * uhz);\n"
        "                    float gvx = kb * (uhx - ct * vhx), gvy = kb * (uhy - ct * vhy), gvz = kb * (uhz - ct * vhz);\n"
        "                    if (!isfinite(gux) || !isfinite(guy) || !isfinite(guz) ||\n"
        "                        !isfinite(gvx) || !isfinite(gvy) || !isfinite(gvz)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    if (off == 1) { fxi -= gux; fyi -= guy; fzi -= guz; }\n"
        "                    else if (off == 0) {\n"
        "                        fxi += gux - gvx; fyi += guy - gvy; fzi += guz - gvz;\n"
        "                        if (is_last) {\n"
        "                            u_bond_loc += p.kappa_bend * (1.0f - ct);\n"
        "                            v00 += ux * gux + vx_ * gvx; v11 += uy * guy + vy_ * gvy; v22 += uz * guz + vz_ * gvz;\n"
        "                            v01 += ux * guy + vx_ * gvy; v02 += ux * guz + vx_ * gvz; v12 += uy * guz + vy_ * gvz;\n"
        "                        }\n"
        "                    } else { fxi += gvx; fyi += gvy; fzi += gvz; }\n"
        "                }\n"
        "            }\n"
        "            // WCA Excluded Volume\n"
        "            if (p.eps_wca > 0.0f) {\n"
        "                if (p.box_len > 0.0f) {\n"
        "                    float wx = xi - p.box_len * floor(xi * p.inv_box);\n"
        "                    float wy = yi - p.box_len * floor(yi * p.inv_box);\n"
        "                    float wz = zi - p.box_len * floor(zi * p.inv_box);\n"
        "                    if (!isfinite(wx) || !isfinite(wy) || !isfinite(wz)) { serr |= PL_ST_NONFINITE; }\n"
        "                    else {\n"
        "                    int cx = clamp((int)floor(wx * p.cell_scale), 0, (int)mc - 1);\n"
        "                    int cy = clamp((int)floor(wy * p.cell_scale), 0, (int)mc - 1);\n"
        "                    int cz = clamp((int)floor(wz * p.cell_scale), 0, (int)mc - 1);\n"
        "                    for (int dz = d_lo; dz <= d_hi; dz++) {\n"
        "                        int nz = cz + dz; if (nz < 0) nz += (int)mc; else if (nz >= (int)mc) nz -= (int)mc;\n"
        "                        for (int dy = d_lo; dy <= d_hi; dy++) {\n"
        "                            int ny = cy + dy; if (ny < 0) ny += (int)mc; else if (ny >= (int)mc) ny -= (int)mc;\n"
        "                            for (int dx = d_lo; dx <= d_hi; dx++) {\n"
        "                                int nx = cx + dx; if (nx < 0) nx += (int)mc; else if (nx >= (int)mc) nx -= (int)mc;\n"
        "                                uint cid = ((uint)nz * mc + (uint)ny) * mc + (uint)nx;\n"
        "                                int j = atomic_load_explicit(&chead[cid], memory_order_relaxed);\n"
        "                                while (j >= 0) {\n"
        "                                    if ((uint)j != i) {\n"
        "                                        float rx = pl_mic(xi - px[j], p.box_len, p.inv_box);\n"
        "                                        float ry = pl_mic(yi - py[j], p.box_len, p.inv_box);\n"
        "                                        float rz = pl_mic(zi - pz[j], p.box_len, p.inv_box);\n"
        "                                        float r2 = rx * rx + ry * ry + rz * rz;\n"
        "                                        if (!isfinite(r2)) { serr |= PL_ST_NONFINITE; }\n"
        "                                        else if (r2 < p.rc2_wca) {\n"
        "                                            if (!(r2 >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; }\n"
        "                                            else {\n"
        "                                                float sr2 = p.sig2_wca / r2;\n"
        "                                                float sr6 = sr2 * sr2 * sr2;\n"
        "                                                float sr12 = sr6 * sr6;\n"
        "                                                float fsc = (24.0f * p.eps_wca * (2.0f * sr12 - sr6)) / r2;\n"
        "                                                float ue = 4.0f * p.eps_wca * (sr12 - sr6 + 0.25f);\n"
        "                                                if (!isfinite(fsc) || !isfinite(ue)) { serr |= PL_ST_NONFINITE; }\n"
        "                                                else {\n"
        "                                                    float bx = fsc * rx, by = fsc * ry, bz = fsc * rz;\n"
        "                                                    fxi += bx; fyi += by; fzi += bz;\n"
        "                                                    if (is_last) {\n"
        "                                                        u_pot_loc += 0.5f * ue;\n"
        "                                                        v00 += 0.5f * rx * bx; v11 += 0.5f * ry * by; v22 += 0.5f * rz * bz;\n"
        "                                                        v01 += 0.5f * rx * by; v02 += 0.5f * rx * bz; v12 += 0.5f * ry * bz;\n"
        "                                                    }\n"
        "                                                }\n"
        "                                            }\n"
        "                                        }\n"
        "                                    }\n"
        "                                    j = cnext[j];\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    }\n"
        "                } else {\n"
        "                    for (uint j = 0u; j < nb; j++) {\n"
        "                        if (j == i) continue;\n"
        "                        float rx = xi - px[j], ry = yi - py[j], rz = zi - pz[j];\n"
        "                        float r2 = rx * rx + ry * ry + rz * rz;\n"
        "                        if (!isfinite(r2)) { serr |= PL_ST_NONFINITE; }\n"
        "                        else if (r2 < p.rc2_wca) {\n"
        "                            if (!(r2 >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; }\n"
        "                            else {\n"
        "                                float sr2 = p.sig2_wca / r2;\n"
        "                                float sr6 = sr2 * sr2 * sr2;\n"
        "                                float sr12 = sr6 * sr6;\n"
        "                                float fsc = (24.0f * p.eps_wca * (2.0f * sr12 - sr6)) / r2;\n"
        "                                float ue = 4.0f * p.eps_wca * (sr12 - sr6 + 0.25f);\n"
        "                                if (!isfinite(fsc) || !isfinite(ue)) { serr |= PL_ST_NONFINITE; }\n"
        "                                else {\n"
        "                                    float bx = fsc * rx, by = fsc * ry, bz = fsc * rz;\n"
        "                                    fxi += bx; fyi += by; fzi += bz;\n"
        "                                    if (is_last) {\n"
        "                                        u_pot_loc += 0.5f * ue;\n"
        "                                        v00 += 0.5f * rx * bx; v11 += 0.5f * ry * by; v22 += 0.5f * rz * bz;\n"
        "                                        v01 += 0.5f * rx * by; v02 += 0.5f * rx * bz; v12 += 0.5f * ry * bz;\n"
        "                                    }\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            fx[i] = fxi; fy[i] = fyi; fz[i] = fzi;\n"
        "        }\n"
        "        if (serr != 0u) atomic_fetch_or_explicit(&tg_err[0], serr, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint ec = atomic_load_explicit(&tg_err[0], memory_order_relaxed);\n"
        "        if (ec != 0u) { if (tid == 0u) pl_set_flag(st, ec); return; }\n"
        "\n"
        "        if (step > 0u) {\n"
        "            // Finish previous step's second B (half kick)\n"
        "            for (uint i = tid; i < nb; i += 128u) {\n"
        "                vx[i] += p.half_dt_m * fx[i];\n"
        "                vy[i] += p.half_dt_m * fy[i];\n"
        "                vz[i] += p.half_dt_m * fz[i];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (is_last) break;\n"
        "        // Advance step: B (half kick) + A (half drift) + O (Philox OU) + A (half drift)\n"
        "        for (uint i = tid; i < nb; i += 128u) {\n"
        "            float u = vx[i] + p.half_dt_m * fx[i];\n"
        "            float v = vy[i] + p.half_dt_m * fy[i];\n"
        "            float w = vz[i] + p.half_dt_m * fz[i];\n"
        "            float x = px[i] + p.half_dt * u;\n"
        "            float y = py[i] + p.half_dt * v;\n"
        "            float z = pz[i] + p.half_dt * w;\n"
        "            if (p.gamma_lang > 0.0f) {\n"
        "                if (p.c2_ou > 0.0f) {\n"
        "                    float g0, g1, g2;\n"
        "                    pl_philox_gauss3(ch, i, step, p.seed_lo, p.seed_hi, g0, g1, g2);\n"
        "                    u = p.c1_ou * u + p.c2_ou * g0;\n"
        "                    v = p.c1_ou * v + p.c2_ou * g1;\n"
        "                    w = p.c1_ou * w + p.c2_ou * g2;\n"
        "                } else {\n"
        "                    u *= p.c1_ou; v *= p.c1_ou; w *= p.c1_ou;\n"
        "                }\n"
        "            }\n"
        "            px[i] = x + p.half_dt * u;\n"
        "            py[i] = y + p.half_dt * v;\n"
        "            pz[i] = z + p.half_dt * w;\n"
        "            vx[i] = u; vy[i] = v; vz[i] = w;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Write positions/velocities & reduce exact observables across 4 simdgroups\n"
        "    float cmx_l = 0.0f, cmy_l = 0.0f, cmz_l = 0.0f;\n"
        "    float kxx = 0.0f, kyy = 0.0f, kzz = 0.0f, kxy = 0.0f, kxz = 0.0f, kyz = 0.0f;\n"
        "    uint ferr = 0u;\n"
        "    for (uint i = tid; i < nb; i += 128u) {\n"
        "        float x = px[i], y = py[i], z = pz[i];\n"
        "        float u = vx[i], v = vy[i], w = vz[i];\n"
        "        if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||\n"
        "            !isfinite(u) || !isfinite(v) || !isfinite(w)) ferr |= PL_ST_NONFINITE;\n"
        "        pos_out[base + i * 3u + 0u] = x;\n"
        "        pos_out[base + i * 3u + 1u] = y;\n"
        "        pos_out[base + i * 3u + 2u] = z;\n"
        "        vel_out[base + i * 3u + 0u] = u;\n"
        "        vel_out[base + i * 3u + 1u] = v;\n"
        "        vel_out[base + i * 3u + 2u] = w;\n"
        "        cmx_l += x; cmy_l += y; cmz_l += z;\n"
        "        kxx += p.mass * u * u; kyy += p.mass * v * v; kzz += p.mass * w * w;\n"
        "        kxy += p.mass * u * v; kxz += p.mass * u * w; kyz += p.mass * v * w;\n"
        "    }\n"
        "    if (ferr != 0u) atomic_fetch_or_explicit(&tg_err[0], ferr, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ef = atomic_load_explicit(&tg_err[0], memory_order_relaxed);\n"
        "    if (ef != 0u) { if (tid == 0u) pl_set_flag(st, ef); return; }\n"
        "\n"
        "    uint sg = tid >> 5, sl = tid & 31u;\n"
        "    float scx = simd_sum(cmx_l), scy = simd_sum(cmy_l), scz = simd_sum(cmz_l);\n"
        "    if (sl == 0u) { red[sg] = scx; red[4u + sg] = scy; red[8u + sg] = scz; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float cmx = (red[0] + red[1] + red[2] + red[3]) / (float)nb;\n"
        "    float cmy = (red[4] + red[5] + red[6] + red[7]) / (float)nb;\n"
        "    float cmz = (red[8] + red[9] + red[10] + red[11]) / (float)nb;\n"
        "    float rg2_l = 0.0f;\n"
        "    for (uint i = tid; i < nb; i += 128u) {\n"
        "        float dx = px[i] - cmx, dy = py[i] - cmy, dz = pz[i] - cmz;\n"
        "        rg2_l += dx * dx + dy * dy + dz * dz;\n"
        "    }\n"
        "    // Reduce 9 scalars sequentially through red[0..15]\n"
        "    float s_rg = simd_sum(rg2_l);\n"
        "    float s_up = simd_sum(u_pot_loc + u_bond_loc);\n"
        "    float s_ub = simd_sum(u_bond_loc);\n"
        "    float s_sxx = simd_sum(kxx + v00);\n"
        "    if (sl == 0u) { red[sg] = s_rg; red[4u + sg] = s_up; red[8u + sg] = s_ub; red[12u + sg] = s_sxx; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float rg2 = (red[0] + red[1] + red[2] + red[3]) / (float)nb;\n"
        "    float u_pot = red[4] + red[5] + red[6] + red[7];\n"
        "    float u_bond = red[8] + red[9] + red[10] + red[11];\n"
        "    float sxx = (red[12] + red[13] + red[14] + red[15]) * p.inv_vol;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float s_syy = simd_sum(kyy + v11), s_szz = simd_sum(kzz + v22);\n"
        "    float s_sxy = simd_sum(kxy + v01), s_sxz = simd_sum(kxz + v02);\n"
        "    if (sl == 0u) { red[sg] = s_syy; red[4u + sg] = s_szz; red[8u + sg] = s_sxy; red[12u + sg] = s_sxz; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float syy = (red[0] + red[1] + red[2] + red[3]) * p.inv_vol;\n"
        "    float szz = (red[4] + red[5] + red[6] + red[7]) * p.inv_vol;\n"
        "    float sxy = (red[8] + red[9] + red[10] + red[11]) * p.inv_vol;\n"
        "    float sxz = (red[12] + red[13] + red[14] + red[15]) * p.inv_vol;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float s_syz = simd_sum(kyz + v12);\n"
        "    float s_kin = simd_sum(0.5f * (kxx + kyy + kzz));\n"
        "    if (sl == 0u) { red[sg] = s_syz; red[4u + sg] = s_kin; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float syz = (red[0] + red[1] + red[2] + red[3]) * p.inv_vol;\n"
        "        float kin = red[4] + red[5] + red[6] + red[7];\n"
        "        float ex = px[nb - 1u] - px[0], ey = py[nb - 1u] - py[0], ez = pz[nb - 1u] - pz[0];\n"
        "        float re2 = ex * ex + ey * ey + ez * ez;\n"
        "        float t_kin = (2.0f * kin) / (3.0f * (float)nb);\n"
        "        float e_tot = kin + u_pot;\n"
        "        float p_vir = (sxx + syy + szz) * (1.0f / 3.0f);\n"
        "        device float *oo = obs_out + ch * 8u;\n"
        "        oo[0] = re2; oo[1] = rg2; oo[2] = t_kin; oo[3] = u_pot;\n"
        "        oo[4] = e_tot; oo[5] = p_vir; oo[6] = sxy; oo[7] = u_bond;\n"
        "        bool bad = !isfinite(re2) || !isfinite(rg2) || !isfinite(t_kin) || !isfinite(u_pot) ||\n"
        "                   !isfinite(e_tot) || !isfinite(p_vir) || !isfinite(sxy) || !isfinite(u_bond);\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *so = stress_out + ch * 6u;\n"
        "            so[0] = sxx; so[1] = syy; so[2] = szz; so[3] = sxy; so[4] = sxz; so[5] = syz;\n"
        "            bad = bad || !isfinite(sxx) || !isfinite(syy) || !isfinite(szz) ||\n"
        "                  !isfinite(sxy) || !isfinite(sxz) || !isfinite(syz);\n"
        "        }\n"
        "        if (bad) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "        else if (p.want_stats != 0u) {\n"
        "            pl_atomic_add_f(&st->total_u, re2);\n"
        "            pl_atomic_add_f(&st->aux_u, rg2);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Device-memory Bead-Spring fallback for nb > 512 (up to 2048)\n"
        "kernel void k_bs_dev_init(device const float *pos_in [[buffer(0)]],\n"
        "                          device const float *vel_in [[buffer(1)]],\n"
        "                          device float *pos_out [[buffer(2)]],\n"
        "                          device float *vel_out [[buffer(3)]],\n"
        "                          device PlStat *st [[buffer(4)]],\n"
        "                          constant PlBsP &p [[buffer(5)]],\n"
        "                          uint idx [[thread_position_in_grid]]) {\n"
        "    uint total = (p.c1 - p.c0) * p.n_beads * 3u;\n"
        "    if (idx >= total) return;\n"
        "    uint g = p.c0 * p.n_beads * 3u + idx;\n"
        "    float pv = pos_in[g], vv = vel_in[g];\n"
        "    if (!isfinite(pv) || !isfinite(vv)) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "    pos_out[g] = pv; vel_out[g] = vv;\n"
        "}\n"
        "\n"
        "kernel void k_bs_dev_force_step(device float *pos [[buffer(0)]],\n"
        "                                device float *vel [[buffer(1)]],\n"
        "                                device float *frc [[buffer(2)]],\n"
        "                                device float *obs_out [[buffer(3)]],\n"
        "                                device float *stress_out [[buffer(4)]],\n"
        "                                device PlStat *st [[buffer(5)]],\n"
        "                                constant PlBsP &p [[buffer(6)]],\n"
        "                                uint tid [[thread_index_in_threadgroup]],\n"
        "                                uint gid [[threadgroup_position_in_grid]]) {\n"
        "    const uint ch = p.c0 + gid;\n"
        "    if (ch >= p.c1) return;\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = pl_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const uint nb = p.n_beads;\n"
        "    const uint base = ch * nb * 3u;\n"
        "    const uint fbase = gid * nb * 3u;\n"
        "    device float *P = pos + base;\n"
        "    device float *V = vel + base;\n"
        "    device float *F = frc + fbase;\n"
        "    threadgroup atomic_uint tg_err[1];\n"
        "    threadgroup float red[16];\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_err[0], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float u_pot_loc = 0.0f, u_bond_loc = 0.0f;\n"
        "    float v00 = 0.0f, v11 = 0.0f, v22 = 0.0f, v01 = 0.0f, v02 = 0.0f, v12 = 0.0f;\n"
        "    for (uint step = 0u; step <= p.n_steps; step++) {\n"
        "        const bool is_last = (step == p.n_steps);\n"
        "        u_pot_loc = 0.0f; u_bond_loc = 0.0f;\n"
        "        v00 = 0.0f; v11 = 0.0f; v22 = 0.0f; v01 = 0.0f; v02 = 0.0f; v12 = 0.0f;\n"
        "        uint serr = 0u;\n"
        "        for (uint i = tid; i < nb; i += 128u) {\n"
        "            float xi = P[i * 3u + 0u], yi = P[i * 3u + 1u], zi = P[i * 3u + 2u];\n"
        "            float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;\n"
        "            if (p.k_fene > 0.0f || p.k_harm > 0.0f) {\n"
        "                for (int dir = 0; dir < 2; dir++) {\n"
        "                    if ((dir == 0 && i == 0u) || (dir == 1 && i + 1u >= nb)) continue;\n"
        "                    uint j = (dir == 0) ? (i - 1u) : (i + 1u);\n"
        "                    float dx = xi - P[j * 3u + 0u], dy = yi - P[j * 3u + 1u], dz = zi - P[j * 3u + 2u];\n"
        "                    float r2 = dx * dx + dy * dy + dz * dz;\n"
        "                    if (!isfinite(r2)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    float fsc = 0.0f;\n"
        "                    if (p.k_fene > 0.0f) {\n"
        "                        float denom = 1.0f - r2 / p.r02_fene;\n"
        "                        if (!isfinite(denom)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                        if (!(denom >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; continue; }\n"
        "                        float lnd = log(denom);\n"
        "                        if (!isfinite(lnd)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                        if (dir == 1 && is_last) u_bond_loc += -0.5f * p.k_fene * p.r02_fene * lnd;\n"
        "                        fsc += -p.k_fene / denom;\n"
        "                    }\n"
        "                    if (p.k_harm > 0.0f) {\n"
        "                        if (p.r0_harm == 0.0f) {\n"
        "                            if (dir == 1 && is_last) u_bond_loc += 0.5f * p.k_harm * r2;\n"
        "                            fsc += -p.k_harm;\n"
        "                        } else {\n"
        "                            float r = sqrt(r2);\n"
        "                            if (!(r >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; continue; }\n"
        "                            float dr = r - p.r0_harm;\n"
        "                            if (dir == 1 && is_last) u_bond_loc += 0.5f * p.k_harm * dr * dr;\n"
        "                            fsc += (-p.k_harm * dr) / r;\n"
        "                        }\n"
        "                    }\n"
        "                    float bx = fsc * dx, by = fsc * dy, bz = fsc * dz;\n"
        "                    if (!isfinite(bx) || !isfinite(by) || !isfinite(bz)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    fxi += bx; fyi += by; fzi += bz;\n"
        "                    if (dir == 1 && is_last) {\n"
        "                        v00 += dx * bx; v11 += dy * by; v22 += dz * bz;\n"
        "                        v01 += dx * by; v02 += dx * bz; v12 += dy * bz;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (p.kappa_bend > 0.0f && nb >= 3u) {\n"
        "                for (int off = -1; off <= 1; off++) {\n"
        "                    int ic = (int)i + off;\n"
        "                    if (ic < 1 || ic >= (int)nb - 1) continue;\n"
        "                    uint c = (uint)ic;\n"
        "                    float ux = P[c * 3u + 0u] - P[(c - 1u) * 3u + 0u];\n"
        "                    float uy = P[c * 3u + 1u] - P[(c - 1u) * 3u + 1u];\n"
        "                    float uz = P[c * 3u + 2u] - P[(c - 1u) * 3u + 2u];\n"
        "                    float vx_ = P[(c + 1u) * 3u + 0u] - P[c * 3u + 0u];\n"
        "                    float vy_ = P[(c + 1u) * 3u + 1u] - P[c * 3u + 1u];\n"
        "                    float vz_ = P[(c + 1u) * 3u + 2u] - P[c * 3u + 2u];\n"
        "                    float a = sqrt(ux * ux + uy * uy + uz * uz);\n"
        "                    float b = sqrt(vx_ * vx_ + vy_ * vy_ + vz_ * vz_);\n"
        "                    if (!isfinite(a) || !isfinite(b)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    if (!(a >= PL_FLT_MIN) || !(b >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; continue; }\n"
        "                    float uhx = ux / a, uhy = uy / a, uhz = uz / a;\n"
        "                    float vhx = vx_ / b, vhy = vy_ / b, vhz = vz_ / b;\n"
        "                    float ct = uhx * vhx + uhy * vhy + uhz * vhz;\n"
        "                    if (!isfinite(ct)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    ct = clamp(ct, -1.0f, 1.0f);\n"
        "                    float ka = p.kappa_bend / a, kb = p.kappa_bend / b;\n"
        "                    float gux = ka * (vhx - ct * uhx), guy = ka * (vhy - ct * uhy), guz = ka * (vhz - ct * uhz);\n"
        "                    float gvx = kb * (uhx - ct * vhx), gvy = kb * (uhy - ct * vhy), gvz = kb * (uhz - ct * vhz);\n"
        "                    if (!isfinite(gux) || !isfinite(guy) || !isfinite(guz) ||\n"
        "                        !isfinite(gvx) || !isfinite(gvy) || !isfinite(gvz)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    if (off == 1) { fxi -= gux; fyi -= guy; fzi -= guz; }\n"
        "                    else if (off == 0) {\n"
        "                        fxi += gux - gvx; fyi += guy - gvy; fzi += guz - gvz;\n"
        "                        if (is_last) {\n"
        "                            u_bond_loc += p.kappa_bend * (1.0f - ct);\n"
        "                            v00 += ux * gux + vx_ * gvx; v11 += uy * guy + vy_ * gvy; v22 += uz * guz + vz_ * gvz;\n"
        "                            v01 += ux * guy + vx_ * gvy; v02 += ux * guz + vx_ * gvz; v12 += uy * guz + vy_ * gvz;\n"
        "                        }\n"
        "                    } else { fxi += gvx; fyi += gvy; fzi += gvz; }\n"
        "                }\n"
        "            }\n"
        "            if (p.eps_wca > 0.0f) {\n"
        "                for (uint j = 0u; j < nb; j++) {\n"
        "                    if (j == i) continue;\n"
        "                    float rx = pl_mic(xi - P[j * 3u + 0u], p.box_len, p.inv_box);\n"
        "                    float ry = pl_mic(yi - P[j * 3u + 1u], p.box_len, p.inv_box);\n"
        "                    float rz = pl_mic(zi - P[j * 3u + 2u], p.box_len, p.inv_box);\n"
        "                    float r2 = rx * rx + ry * ry + rz * rz;\n"
        "                    if (!isfinite(r2)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                    if (r2 < p.rc2_wca) {\n"
        "                        if (!(r2 >= PL_FLT_MIN)) { serr |= PL_ST_RANGE; continue; }\n"
        "                        float sr2 = p.sig2_wca / r2;\n"
        "                        float sr6 = sr2 * sr2 * sr2;\n"
        "                        float sr12 = sr6 * sr6;\n"
        "                        float fsc = (24.0f * p.eps_wca * (2.0f * sr12 - sr6)) / r2;\n"
        "                        float ue = 4.0f * p.eps_wca * (sr12 - sr6 + 0.25f);\n"
        "                        if (!isfinite(fsc) || !isfinite(ue)) { serr |= PL_ST_NONFINITE; continue; }\n"
        "                        float bx = fsc * rx, by = fsc * ry, bz = fsc * rz;\n"
        "                        fxi += bx; fyi += by; fzi += bz;\n"
        "                        if (is_last) {\n"
        "                            u_pot_loc += 0.5f * ue;\n"
        "                            v00 += 0.5f * rx * bx; v11 += 0.5f * ry * by; v22 += 0.5f * rz * bz;\n"
        "                            v01 += 0.5f * rx * by; v02 += 0.5f * rx * bz; v12 += 0.5f * ry * bz;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            F[i * 3u + 0u] = fxi; F[i * 3u + 1u] = fyi; F[i * 3u + 2u] = fzi;\n"
        "        }\n"
        "        if (serr != 0u) atomic_fetch_or_explicit(&tg_err[0], serr, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        uint ec = atomic_load_explicit(&tg_err[0], memory_order_relaxed);\n"
        "        if (ec != 0u) { if (tid == 0u) pl_set_flag(st, ec); return; }\n"
        "        if (step > 0u) {\n"
        "            for (uint i = tid; i < nb * 3u; i += 128u) V[i] += p.half_dt_m * F[i];\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (is_last) break;\n"
        "        for (uint i = tid; i < nb; i += 128u) {\n"
        "            float u = V[i * 3u + 0u] + p.half_dt_m * F[i * 3u + 0u];\n"
        "            float v = V[i * 3u + 1u] + p.half_dt_m * F[i * 3u + 1u];\n"
        "            float w = V[i * 3u + 2u] + p.half_dt_m * F[i * 3u + 2u];\n"
        "            float x = P[i * 3u + 0u] + p.half_dt * u;\n"
        "            float y = P[i * 3u + 1u] + p.half_dt * v;\n"
        "            float z = P[i * 3u + 2u] + p.half_dt * w;\n"
        "            if (p.gamma_lang > 0.0f) {\n"
        "                if (p.c2_ou > 0.0f) {\n"
        "                    float g0, g1, g2;\n"
        "                    pl_philox_gauss3(ch, i, step, p.seed_lo, p.seed_hi, g0, g1, g2);\n"
        "                    u = p.c1_ou * u + p.c2_ou * g0; v = p.c1_ou * v + p.c2_ou * g1; w = p.c1_ou * w + p.c2_ou * g2;\n"
        "                } else { u *= p.c1_ou; v *= p.c1_ou; w *= p.c1_ou; }\n"
        "            }\n"
        "            P[i * 3u + 0u] = x + p.half_dt * u; P[i * 3u + 1u] = y + p.half_dt * v; P[i * 3u + 2u] = z + p.half_dt * w;\n"
        "            V[i * 3u + 0u] = u; V[i * 3u + 1u] = v; V[i * 3u + 2u] = w;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float cmx_l = 0.0f, cmy_l = 0.0f, cmz_l = 0.0f;\n"
        "    float kxx = 0.0f, kyy = 0.0f, kzz = 0.0f, kxy = 0.0f, kxz = 0.0f, kyz = 0.0f;\n"
        "    uint ferr = 0u;\n"
        "    for (uint i = tid; i < nb; i += 128u) {\n"
        "        float x = P[i * 3u + 0u], y = P[i * 3u + 1u], z = P[i * 3u + 2u];\n"
        "        float u = V[i * 3u + 0u], v = V[i * 3u + 1u], w = V[i * 3u + 2u];\n"
        "        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(u) || !isfinite(v) || !isfinite(w)) ferr |= PL_ST_NONFINITE;\n"
        "        cmx_l += x; cmy_l += y; cmz_l += z;\n"
        "        kxx += p.mass * u * u; kyy += p.mass * v * v; kzz += p.mass * w * w;\n"
        "        kxy += p.mass * u * v; kxz += p.mass * u * w; kyz += p.mass * v * w;\n"
        "    }\n"
        "    if (ferr != 0u) atomic_fetch_or_explicit(&tg_err[0], ferr, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_err[0], memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    uint sg = tid >> 5, sl = tid & 31u;\n"
        "    float scx = simd_sum(cmx_l), scy = simd_sum(cmy_l), scz = simd_sum(cmz_l);\n"
        "    if (sl == 0u) { red[sg] = scx; red[4u + sg] = scy; red[8u + sg] = scz; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float cmx = (red[0] + red[1] + red[2] + red[3]) / (float)nb;\n"
        "    float cmy = (red[4] + red[5] + red[6] + red[7]) / (float)nb;\n"
        "    float cmz = (red[8] + red[9] + red[10] + red[11]) / (float)nb;\n"
        "    float rg2_l = 0.0f;\n"
        "    for (uint i = tid; i < nb; i += 128u) {\n"
        "        float dx = P[i * 3u + 0u] - cmx, dy = P[i * 3u + 1u] - cmy, dz = P[i * 3u + 2u] - cmz;\n"
        "        rg2_l += dx * dx + dy * dy + dz * dz;\n"
        "    }\n"
        "    float s_rg = simd_sum(rg2_l), s_up = simd_sum(u_pot_loc + u_bond_loc);\n"
        "    float s_ub = simd_sum(u_bond_loc), s_sxx = simd_sum(kxx + v00);\n"
        "    if (sl == 0u) { red[sg] = s_rg; red[4u + sg] = s_up; red[8u + sg] = s_ub; red[12u + sg] = s_sxx; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float rg2 = (red[0] + red[1] + red[2] + red[3]) / (float)nb;\n"
        "    float u_pot = red[4] + red[5] + red[6] + red[7];\n"
        "    float u_bond = red[8] + red[9] + red[10] + red[11];\n"
        "    float sxx = (red[12] + red[13] + red[14] + red[15]) * p.inv_vol;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float s_syy = simd_sum(kyy + v11), s_szz = simd_sum(kzz + v22);\n"
        "    float s_sxy = simd_sum(kxy + v01), s_sxz = simd_sum(kxz + v02);\n"
        "    if (sl == 0u) { red[sg] = s_syy; red[4u + sg] = s_szz; red[8u + sg] = s_sxy; red[12u + sg] = s_sxz; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float syy = (red[0] + red[1] + red[2] + red[3]) * p.inv_vol;\n"
        "    float szz = (red[4] + red[5] + red[6] + red[7]) * p.inv_vol;\n"
        "    float sxy = (red[8] + red[9] + red[10] + red[11]) * p.inv_vol;\n"
        "    float sxz = (red[12] + red[13] + red[14] + red[15]) * p.inv_vol;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float s_syz = simd_sum(kyz + v12), s_kin = simd_sum(0.5f * (kxx + kyy + kzz));\n"
        "    if (sl == 0u) { red[sg] = s_syz; red[4u + sg] = s_kin; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float syz = (red[0] + red[1] + red[2] + red[3]) * p.inv_vol;\n"
        "        float kin = red[4] + red[5] + red[6] + red[7];\n"
        "        float ex = P[(nb - 1u) * 3u + 0u] - P[0], ey = P[(nb - 1u) * 3u + 1u] - P[1], ez = P[(nb - 1u) * 3u + 2u] - P[2];\n"
        "        float re2 = ex * ex + ey * ey + ez * ez;\n"
        "        device float *oo = obs_out + ch * 8u;\n"
        "        oo[0] = re2; oo[1] = rg2; oo[2] = (2.0f * kin) / (3.0f * (float)nb); oo[3] = u_pot;\n"
        "        oo[4] = kin + u_pot; oo[5] = (sxx + syy + szz) * (1.0f / 3.0f); oo[6] = sxy; oo[7] = u_bond;\n"
        "        bool bad = !isfinite(oo[0]) || !isfinite(oo[1]) || !isfinite(oo[2]) || !isfinite(oo[3]) ||\n"
        "                   !isfinite(oo[4]) || !isfinite(oo[5]) || !isfinite(oo[6]) || !isfinite(oo[7]) ||\n"
        "                   !isfinite(sxx) || !isfinite(syy) || !isfinite(szz) ||\n"
        "                   !isfinite(sxy) || !isfinite(sxz) || !isfinite(syz);\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *so = stress_out + ch * 6u;\n"
        "            so[0] = sxx; so[1] = syy; so[2] = szz; so[3] = sxy; so[4] = sxz; so[5] = syz;\n"
        "        }\n"
        "        if (bad) { pl_set_flag(st, PL_ST_NONFINITE); }\n"
        "        else if (p.want_stats != 0u) { pl_atomic_add_f(&st->total_u, re2); pl_atomic_add_f(&st->aux_u, rg2); }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 2: Single-CB 2D/3D SCFT Kernels (Fused Y-Diff-Y & C2R+R2C)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void k_scft_init_fields(device const float *wa_in [[buffer(0)]],\n"
        "                               device const float *wb_in [[buffer(1)]],\n"
        "                               device float *wp [[buffer(2)]],\n"
        "                               device float *wm [[buffer(3)]],\n"
        "                               device float *kern_a [[buffer(4)]],\n"
        "                               device float *kern_b [[buffer(5)]],\n"
        "                               device PlStat *st [[buffer(6)]],\n"
        "                               constant PlScftP &p [[buffer(7)]],\n"
        "                               uint tid [[thread_index_in_threadgroup]],\n"
        "                               uint gid [[threadgroup_position_in_grid]]) {\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    uint idx = gid * 256u + tid;\n"
        "    float lwp = 0.0f;\n"
        "    if (idx < ngrid) {\n"
        "        float a = wa_in[idx], b = wb_in[idx];\n"
        "        if (!isfinite(a) || !isfinite(b)) { pl_set_flag(st, PL_ST_NONFINITE); }\n"
        "        else {\n"
        "            float vp = 0.5f * (a + b), vm = 0.5f * (b - a);\n"
        "            wp[idx] = vp; wm[idx] = vm; lwp = vp;\n"
        "        }\n"
        "    }\n"
        "    uint nhat = p.nz * p.ny * p.nh;\n"
        "    if (idx < nhat) {\n"
        "        uint kx = idx % p.nh;\n"
        "        uint rem = idx / p.nh;\n"
        "        uint ky = rem % p.ny;\n"
        "        uint kz = rem / p.ny;\n"
        "        int iy = (ky <= (p.ny >> 1)) ? (int)ky : (int)ky - (int)p.ny;\n"
        "        int iz = (kz <= (p.nz >> 1)) ? (int)kz : (int)kz - (int)p.nz;\n"
        "        float fx = (PL_TWO_PI / p.lx) * (float)kx;\n"
        "        float fy = (PL_TWO_PI / p.ly) * (float)iy;\n"
        "        float fz = (p.nz > 1u) ? ((PL_TWO_PI / p.lz) * (float)iz) : 0.0f;\n"
        "        float k2 = fx * fx + fy * fy + fz * fz;\n"
        "        float aa = p.dsa * p.rg2 * k2;\n"
        "        float ab = p.dsb * p.rg2 * k2;\n"
        "        kern_a[idx] = (aa > 88.0f) ? 0.0f : exp(-aa);\n"
        "        kern_b[idx] = (ab > 88.0f) ? 0.0f : exp(-ab);\n"
        "    }\n"
        "    float sw = simd_sum(lwp);\n"
        "    if ((tid & 31u) == 0u && sw != 0.0f) pl_atomic_add_f(&st->scft_mean_wp_u, sw * p.inv_ngrid);\n"
        "}\n"
        "\n"
        "kernel void k_scft_iter_begin(device const float *wp [[buffer(0)]],\n"
        "                              device const float *wm [[buffer(1)]],\n"
        "                              device float *exp_wa [[buffer(2)]],\n"
        "                              device float *exp_wb [[buffer(3)]],\n"
        "                              device float *q0 [[buffer(4)]],\n"
        "                              device atomic_uint *q_adj [[buffer(5)]],\n"
        "                              device PlStat *st [[buffer(6)]],\n"
        "                              constant PlScftP &p [[buffer(7)]],\n"
        "                              uint tid [[thread_index_in_threadgroup]],\n"
        "                              uint gid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) {\n"
        "        tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "        if (gid == 0u && tg_skip[0] == 0u) {\n"
        "            atomic_store_explicit(&st->iters_done, p.iter_cur + 1u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->scft_q_eff_u, 0u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->scft_f_int_u, 0u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->scft_max_inc_u, 0u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->scft_sum_r2_u, 0u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->scft_mean_a_u, 0u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->scft_mean_b_u, 0u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->scft_max_adj_u, 0u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->scft_new_mean_wp_u, 0u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    if (gid == 0u && (p.mask & 1u) != 0u) {\n"
        "        for (uint k = tid; k <= p.n_s; k += 256u) {\n"
        "            atomic_store_explicit(&q_adj[k], 0u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    uint idx = gid * 256u + tid;\n"
        "    if (idx >= ngrid) return;\n"
        "    float mwp = (p.iter_cur == 0u) ? as_type<float>(atomic_load_explicit(&st->scft_mean_wp_u, memory_order_relaxed)) : 0.0f;\n"
        "    float wa_e = (wp[idx] - mwp) - wm[idx];\n"
        "    float wb_e = (wp[idx] - mwp) + wm[idx];\n"
        "    float ea = -0.5f * p.dsa * wa_e;\n"
        "    float eb = -0.5f * p.dsb * wb_e;\n"
        "    if (!isfinite(ea) || !isfinite(eb) || ea > 85.0f || eb > 85.0f) {\n"
        "        pl_set_flag(st, PL_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    exp_wa[idx] = (ea < -88.0f) ? 0.0f : exp(ea);\n"
        "    exp_wb[idx] = (eb < -88.0f) ? 0.0f : exp(eb);\n"
        "    q0[idx] = 1.0f;\n"
        "}\n"
        "\n"
        "// 1D R2C along X of (in_buf) -> q_hat_x (multi-row TG, 100% uniform barriers)\n"
        "kernel void k_scft_x_r2c(device const float *in_buf [[buffer(0)]],\n"
        "                         device float2 *q_hat [[buffer(1)]],\n"
        "                         device const float2 *tw_m [[buffer(2)]],\n"
        "                         device const float2 *tw_h [[buffer(3)]],\n"
        "                         device PlStat *st [[buffer(4)]],\n"
        "                         constant PlScftP &p [[buffer(5)]],\n"
        "                         threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint gid [[threadgroup_position_in_grid]],\n"
        "                         uint tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint m = p.nx >> 1;\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint row = gid * R + loc;\n"
        "    uint nrows = p.ny * p.nz;\n"
        "    uint slot_stride = swz16(m) + 1u;\n"
        "    threadgroup float2 *row_sm = sm + loc * slot_stride;\n"
        "    for (uint k = lid; k < m; k += tpr) {\n"
        "        if (row < nrows) {\n"
        "            float a = in_buf[row * p.nx + 2u * k + 0u];\n"
        "            float b = in_buf[row * p.nx + 2u * k + 1u];\n"
        "            row_sm[swz16(k)] = float2(a, b);\n"
        "        } else { row_sm[swz16(k)] = float2(0.0f); }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(row_sm, m, false, lid, tpr, tw_m);\n"
        "    if (row < nrows) {\n"
        "        device float2 *dst = q_hat + row * p.nh;\n"
        "        if (lid == 0u) {\n"
        "            float2 z0 = row_sm[swz16(0u)];\n"
        "            dst[0] = float2(z0.x + z0.y, 0.0f);\n"
        "            dst[m] = float2(z0.x - z0.y, 0.0f);\n"
        "        }\n"
        "        for (uint k = lid + 1u; k < m; k += tpr) {\n"
        "            float2 zk = row_sm[swz16(k)];\n"
        "            float2 zm = row_sm[swz16(m - k)];\n"
        "            float2 A = 0.5f * float2(zk.x + zm.x, zk.y - zm.y);\n"
        "            float2 B = 0.5f * float2(zk.y + zm.y, -(zk.x - zm.x));\n"
        "            float2 w = tw_h[k];\n"
        "            float2 wb = float2(w.x * B.x + w.y * B.y, -w.y * B.x + w.x * B.y);\n"
        "            dst[k] = A + wb;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused 2D Y-FFT + spectral diffusion K(kx, ky) + Y-IFFT in ONE dispatch!\n"
        "kernel void k_scft_y_diff_y_2d(device float2 *q_hat [[buffer(0)]],\n"
        "                               device const float *kern_k [[buffer(1)]],\n"
        "                               device const float2 *tw_y [[buffer(2)]],\n"
        "                               device PlStat *st [[buffer(3)]],\n"
        "                               constant PlScftP &p [[buffer(4)]],\n"
        "                               threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                               uint tid [[thread_index_in_threadgroup]],\n"
        "                               uint gid [[threadgroup_position_in_grid]],\n"
        "                               uint tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint kx = gid * R + loc;\n"
        "    uint slot_stride = swz16(p.ny) + 1u;\n"
        "    threadgroup float2 *col_sm = sm + loc * slot_stride;\n"
        "    for (uint y = lid; y < p.ny; y += tpr) {\n"
        "        col_sm[swz16(y)] = (kx < p.nh) ? q_hat[y * p.nh + kx] : float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(col_sm, p.ny, false, lid, tpr, tw_y);\n"
        "    if (kx < p.nh) {\n"
        "        for (uint ky = lid; ky < p.ny; ky += tpr) {\n"
        "            col_sm[swz16(ky)] *= kern_k[ky * p.nh + kx];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(col_sm, p.ny, true, lid, tpr, tw_y);\n"
        "    if (kx < p.nh) {\n"
        "        for (uint y = lid; y < p.ny; y += tpr) q_hat[y * p.nh + kx] = col_sm[swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 3D helpers: Y-FFT (mode 0 = fwd, 1 = inv) and fused Z-FFT * K * Z-IFFT\n"
        "kernel void k_scft_y_fft_3d(device float2 *q_hat [[buffer(0)]],\n"
        "                            device const float2 *tw_y [[buffer(1)]],\n"
        "                            device PlStat *st [[buffer(2)]],\n"
        "                            constant PlScftP &p [[buffer(3)]],\n"
        "                            threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint2 gid [[threadgroup_position_in_grid]],\n"
        "                            uint2 tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg.x / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint kx = gid.x * R + loc;\n"
        "    uint z = gid.y;\n"
        "    uint slot_stride = swz16(p.ny) + 1u;\n"
        "    threadgroup float2 *col_sm = sm + loc * slot_stride;\n"
        "    uint base = z * p.ny * p.nh + kx;\n"
        "    for (uint y = lid; y < p.ny; y += tpr) {\n"
        "        col_sm[swz16(y)] = (kx < p.nh) ? q_hat[base + y * p.nh] : float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(col_sm, p.ny, p.mode != 0u, lid, tpr, tw_y);\n"
        "    if (kx < p.nh) {\n"
        "        for (uint y = lid; y < p.ny; y += tpr) q_hat[base + y * p.nh] = col_sm[swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_scft_z_diff_z_3d(device float2 *q_hat [[buffer(0)]],\n"
        "                               device const float *kern_k [[buffer(1)]],\n"
        "                               device const float2 *tw_z [[buffer(2)]],\n"
        "                               device PlStat *st [[buffer(3)]],\n"
        "                               constant PlScftP &p [[buffer(4)]],\n"
        "                               threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                               uint tid [[thread_index_in_threadgroup]],\n"
        "                               uint gid [[threadgroup_position_in_grid]],\n"
        "                               uint tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint xy = gid * R + loc;\n"
        "    uint np = p.ny * p.nh;\n"
        "    uint slot_stride = swz16(p.nz) + 1u;\n"
        "    threadgroup float2 *z_sm = sm + loc * slot_stride;\n"
        "    for (uint z = lid; z < p.nz; z += tpr) {\n"
        "        z_sm[swz16(z)] = (xy < np) ? q_hat[z * np + xy] : float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(z_sm, p.nz, false, lid, tpr, tw_z);\n"
        "    if (xy < np) {\n"
        "        for (uint kz = lid; kz < p.nz; kz += tpr) z_sm[swz16(kz)] *= kern_k[kz * np + xy];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(z_sm, p.nz, true, lid, tpr, tw_z);\n"
        "    if (xy < np) {\n"
        "        for (uint z = lid; z < p.nz; z += tpr) q_hat[z * np + xy] = z_sm[swz16(z)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Forward X-C2R + exp_cur + store q_{k+1} + (optional exp_next + X-R2C)!\n"
        "// mode == 0: store + transform for next step; mode == 1: final step (store + reduce Q_eff)\n"
        "kernel void k_scft_c2r_fwd_r2c(device float2 *q_hat [[buffer(0)]],\n"
        "                               device const float *exp_cur [[buffer(1)]],\n"
        "                               device const float *exp_nxt [[buffer(2)]],\n"
        "                               device float *q_dst [[buffer(3)]],\n"
        "                               device const float2 *tw_m [[buffer(4)]],\n"
        "                               device const float2 *tw_h [[buffer(5)]],\n"
        "                               device PlStat *st [[buffer(6)]],\n"
        "                               constant PlScftP &p [[buffer(7)]],\n"
        "                               threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                               uint tid [[thread_index_in_threadgroup]],\n"
        "                               uint gid [[threadgroup_position_in_grid]],\n"
        "                               uint tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint m = p.nx >> 1;\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint row = gid * R + loc;\n"
        "    uint nrows = p.ny * p.nz;\n"
        "    uint slot_stride = swz16(m) + 1u;\n"
        "    threadgroup float2 *row_sm = sm + loc * slot_stride;\n"
        "    if (row < nrows) {\n"
        "        device const float2 *src = q_hat + row * p.nh;\n"
        "        if (lid == 0u) {\n"
        "            float a = src[0].x, b = src[m].x;\n"
        "            row_sm[swz16(0u)] = 0.5f * float2(a + b, a - b);\n"
        "        }\n"
        "        for (uint k = lid + 1u; k < m; k += tpr) {\n"
        "            float2 xk = src[k], xm = src[m - k];\n"
        "            float2 yr = float2(xm.x, -xm.y);\n"
        "            float2 E = 0.5f * (xk + yr);\n"
        "            float2 D = 0.5f * (xk - yr);\n"
        "            float2 w = tw_h[k];\n"
        "            float2 O = float2(w.x * D.x - w.y * D.y, w.x * D.y + w.y * D.x);\n"
        "            row_sm[swz16(k)] = float2(E.x - O.y, E.y + O.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint k = lid; k < m; k += tpr) row_sm[swz16(k)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(row_sm, m, true, lid, tpr, tw_m);\n"
        "    float lsum = 0.0f;\n"
        "    for (uint k = lid; k < m; k += tpr) {\n"
        "        if (row < nrows) {\n"
        "            uint base = row * p.nx + 2u * k;\n"
        "            float2 v = row_sm[swz16(k)];\n"
        "            float q0 = v.x * exp_cur[base + 0u];\n"
        "            float q1 = v.y * exp_cur[base + 1u];\n"
        "            if (!isfinite(q0) || !isfinite(q1)) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "            q_dst[base + 0u] = q0;\n"
        "            q_dst[base + 1u] = q1;\n"
        "            if (p.mode == 0u) {\n"
        "                row_sm[swz16(k)] = float2(q0 * exp_nxt[base + 0u], q1 * exp_nxt[base + 1u]);\n"
        "            } else {\n"
        "                lsum += q0 + q1;\n"
        "            }\n"
        "        } else { row_sm[swz16(k)] = float2(0.0f); }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.mode == 0u) {\n"
        "        tg_fft_c2c(row_sm, m, false, lid, tpr, tw_m);\n"
        "        if (row < nrows) {\n"
        "            device float2 *dst = q_hat + row * p.nh;\n"
        "            if (lid == 0u) {\n"
        "                float2 z0 = row_sm[swz16(0u)];\n"
        "                dst[0] = float2(z0.x + z0.y, 0.0f);\n"
        "                dst[m] = float2(z0.x - z0.y, 0.0f);\n"
        "            }\n"
        "            for (uint k = lid + 1u; k < m; k += tpr) {\n"
        "                float2 zk = row_sm[swz16(k)];\n"
        "                float2 zm = row_sm[swz16(m - k)];\n"
        "                float2 A = 0.5f * float2(zk.x + zm.x, zk.y - zm.y);\n"
        "                float2 B = 0.5f * float2(zk.y + zm.y, -(zk.x - zm.x));\n"
        "                float2 w = tw_h[k];\n"
        "                float2 wb = float2(w.x * B.x + w.y * B.y, -w.y * B.x + w.x * B.y);\n"
        "                dst[k] = A + wb;\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        float sw = simd_sum(lsum);\n"
        "        if ((tid & 31u) == 0u && sw != 0.0f) pl_atomic_add_f(&st->scft_q_eff_u, sw * p.inv_ngrid);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Initialize phi_a = 0, phi_b = (dsb/3) * q_end, zero adjoint sums, check Q_eff\n"
        "kernel void k_scft_bwd_init(device const float *q_end [[buffer(0)]],\n"
        "                            device float *phi_a [[buffer(1)]],\n"
        "                            device float *phi_b [[buffer(2)]],\n"
        "                            device atomic_uint *q_adj [[buffer(3)]],\n"
        "                            device PlStat *st [[buffer(4)]],\n"
        "                            constant PlScftP &p [[buffer(5)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint gid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) {\n"
        "        bool sk = (pl_has_err(st) || st->scft_converged != 0u);\n"
        "        if (!sk && gid == 0u) {\n"
        "            float qe = as_type<float>(atomic_load_explicit(&st->scft_q_eff_u, memory_order_relaxed));\n"
        "            if (!isfinite(qe)) { pl_set_flag(st, PL_ST_NONFINITE); sk = true; }\n"
        "            else if (!(qe >= PL_FLT_MIN)) { pl_set_flag(st, PL_ST_RANGE); sk = true; }\n"
        "        }\n"
        "        tg_skip[0] = sk ? 1u : 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint idx = gid * 256u + tid;\n"
        "    if (idx <= p.n_s) atomic_store_explicit(&q_adj[idx], 0u, memory_order_relaxed);\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    if (idx < ngrid) {\n"
        "        phi_a[idx] = 0.0f;\n"
        "        phi_b[idx] = (p.dsb / 3.0f) * q_end[idx];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Backward X-C2R + exp_cur + Simpson accum into phi_a/phi_b + adjoint + next X-R2C\n"
        "kernel void k_scft_c2r_bwd_r2c(device float2 *q_hat [[buffer(0)]],\n"
        "                               device const float *exp_cur [[buffer(1)]],\n"
        "                               device const float *exp_nxt [[buffer(2)]],\n"
        "                               device const float *q_fwd_k [[buffer(3)]],\n"
        "                               device float *phi_a [[buffer(4)]],\n"
        "                               device float *phi_b [[buffer(5)]],\n"
        "                               device atomic_uint *q_adj [[buffer(6)]],\n"
        "                               device const float2 *tw_m [[buffer(7)]],\n"
        "                               device const float2 *tw_h [[buffer(8)]],\n"
        "                               device PlStat *st [[buffer(9)]],\n"
        "                               constant PlScftP &p [[buffer(10)]],\n"
        "                               threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                               uint tid [[thread_index_in_threadgroup]],\n"
        "                               uint gid [[threadgroup_position_in_grid]],\n"
        "                               uint tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint m = p.nx >> 1;\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint row = gid * R + loc;\n"
        "    uint nrows = p.ny * p.nz;\n"
        "    uint slot_stride = swz16(m) + 1u;\n"
        "    threadgroup float2 *row_sm = sm + loc * slot_stride;\n"
        "    if (row < nrows) {\n"
        "        device const float2 *src = q_hat + row * p.nh;\n"
        "        if (lid == 0u) {\n"
        "            float a = src[0].x, b = src[m].x;\n"
        "            row_sm[swz16(0u)] = 0.5f * float2(a + b, a - b);\n"
        "        }\n"
        "        for (uint k = lid + 1u; k < m; k += tpr) {\n"
        "            float2 xk = src[k], xm = src[m - k];\n"
        "            float2 yr = float2(xm.x, -xm.y);\n"
        "            float2 E = 0.5f * (xk + yr);\n"
        "            float2 D = 0.5f * (xk - yr);\n"
        "            float2 w = tw_h[k];\n"
        "            float2 O = float2(w.x * D.x - w.y * D.y, w.x * D.y + w.y * D.x);\n"
        "            row_sm[swz16(k)] = float2(E.x - O.y, E.y + O.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint k = lid; k < m; k += tpr) row_sm[swz16(k)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(row_sm, m, true, lid, tpr, tw_m);\n"
        "    float lprod = 0.0f;\n"
        "    for (uint k = lid; k < m; k += tpr) {\n"
        "        if (row < nrows) {\n"
        "            uint base = row * p.nx + 2u * k;\n"
        "            float2 v = row_sm[swz16(k)];\n"
        "            float d0 = v.x * exp_cur[base + 0u];\n"
        "            float d1 = v.y * exp_cur[base + 1u];\n"
        "            float pr0 = q_fwd_k[base + 0u] * d0;\n"
        "            float pr1 = q_fwd_k[base + 1u] * d1;\n"
        "            if (p.w_a_cur > 0.0f) {\n"
        "                phi_a[base + 0u] += p.w_a_cur * pr0;\n"
        "                phi_a[base + 1u] += p.w_a_cur * pr1;\n"
        "            }\n"
        "            if (p.w_b_cur > 0.0f) {\n"
        "                phi_b[base + 0u] += p.w_b_cur * pr0;\n"
        "                phi_b[base + 1u] += p.w_b_cur * pr1;\n"
        "            }\n"
        "            lprod += pr0 + pr1;\n"
        "            if (p.mode == 0u) {\n"
        "                row_sm[swz16(k)] = float2(d0 * exp_nxt[base + 0u], d1 * exp_nxt[base + 1u]);\n"
        "            }\n"
        "        } else { row_sm[swz16(k)] = float2(0.0f); }\n"
        "    }\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        float sp = simd_sum(lprod);\n"
        "        if ((tid & 31u) == 0u && sp != 0.0f) pl_atomic_add_f(&q_adj[p.step_cur], sp * p.inv_ngrid);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.mode == 0u) {\n"
        "        tg_fft_c2c(row_sm, m, false, lid, tpr, tw_m);\n"
        "        if (row < nrows) {\n"
        "            device float2 *dst = q_hat + row * p.nh;\n"
        "            if (lid == 0u) {\n"
        "                float2 z0 = row_sm[swz16(0u)];\n"
        "                dst[0] = float2(z0.x + z0.y, 0.0f);\n"
        "                dst[m] = float2(z0.x - z0.y, 0.0f);\n"
        "            }\n"
        "            for (uint k = lid + 1u; k < m; k += tpr) {\n"
        "                float2 zk = row_sm[swz16(k)];\n"
        "                float2 zm = row_sm[swz16(m - k)];\n"
        "                float2 A = 0.5f * float2(zk.x + zm.x, zk.y - zm.y);\n"
        "                float2 B = 0.5f * float2(zk.y + zm.y, -(zk.x - zm.x));\n"
        "                float2 w = tw_h[k];\n"
        "                float2 wb = float2(w.x * B.x + w.y * B.y, -w.y * B.x + w.x * B.y);\n"
        "                dst[k] = A + wb;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_scft_norm_res(device const float *wp [[buffer(0)]],\n"
        "                            device const float *wm [[buffer(1)]],\n"
        "                            device float *phi_a [[buffer(2)]],\n"
        "                            device float *phi_b [[buffer(3)]],\n"
        "                            device float *dp_cur [[buffer(4)]],\n"
        "                            device float *dm_cur [[buffer(5)]],\n"
        "                            device const uint *q_adj [[buffer(6)]],\n"
        "                            device PlStat *st [[buffer(7)]],\n"
        "                            constant PlScftP &p [[buffer(8)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint gid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    float qe = as_type<float>(atomic_load_explicit(&st->scft_q_eff_u, memory_order_relaxed));\n"
        "    float inv_q = 1.0f / qe;\n"
        "    float mwp = (p.iter_cur == 0u) ? as_type<float>(atomic_load_explicit(&st->scft_mean_wp_u, memory_order_relaxed)) : 0.0f;\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    uint idx = gid * 256u + tid;\n"
        "    float l_f = 0.0f, l_ma = 0.0f, l_mb = 0.0f, l_inc = 0.0f, l_r2 = 0.0f;\n"
        "    if (idx < ngrid) {\n"
        "        float pa = phi_a[idx] * inv_q;\n"
        "        float pb = phi_b[idx] * inv_q;\n"
        "        if (!isfinite(pa) || !isfinite(pb)) { pl_set_flag(st, PL_ST_NONFINITE); }\n"
        "        else {\n"
        "            phi_a[idx] = pa; phi_b[idx] = pb;\n"
        "            float wa_e = (wp[idx] - mwp) - wm[idx];\n"
        "            float wb_e = (wp[idx] - mwp) + wm[idx];\n"
        "            l_f = p.chi_n * pa * pb - wa_e * pa - wb_e * pb;\n"
        "            l_ma = pa; l_mb = pb;\n"
        "            float dp = pa + pb - 1.0f;\n"
        "            float dm = 0.5f * p.chi_n * (pa - pb) - wm[idx];\n"
        "            l_inc = fabs(dp);\n"
        "            l_r2 = dp * dp + dm * dm;\n"
        "            if (!isfinite(l_f) || !isfinite(dp) || !isfinite(dm) || !isfinite(l_r2)) {\n"
        "                pl_set_flag(st, PL_ST_NONFINITE);\n"
        "                l_f = 0.0f; l_ma = 0.0f; l_mb = 0.0f; l_inc = 0.0f; l_r2 = 0.0f;\n"
        "            } else {\n"
        "                dp_cur[idx] = dp; dm_cur[idx] = dm;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if ((p.mask & 1u) != 0u && idx < p.n_s) {\n"
        "        float qk = as_type<float>(q_adj[idx]);\n"
        "        float ae = fabs(qk - qe) * inv_q;\n"
        "        if (isfinite(ae)) pl_atomic_max_f(&st->scft_max_adj_u, ae);\n"
        "    }\n"
        "    float sf = simd_sum(l_f), sma = simd_sum(l_ma), smb = simd_sum(l_mb);\n"
        "    float sr2 = simd_sum(l_r2), smx = simd_max(l_inc);\n"
        "    if ((tid & 31u) == 0u) {\n"
        "        if (sf != 0.0f) pl_atomic_add_f(&st->scft_f_int_u, sf * p.inv_ngrid);\n"
        "        if (sma != 0.0f) pl_atomic_add_f(&st->scft_mean_a_u, sma * p.inv_ngrid);\n"
        "        if (smb != 0.0f) pl_atomic_add_f(&st->scft_mean_b_u, smb * p.inv_ngrid);\n"
        "        if (sr2 != 0.0f) pl_atomic_add_f(&st->scft_sum_r2_u, sr2 * (0.5f * p.inv_ngrid));\n"
        "        if (smx > 0.0f) pl_atomic_max_f(&st->scft_max_inc_u, smx);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Register-only SIMD-shuffle DIT+DIF 64x64 2D SCFT propagator (2 barriers/step!)\n"
        "static inline float2 simd_dit32(float2 x, uint sl, threadgroup const float2 *tw32, float sgn) {\n"
        "    for (uint s = 0u; s < 5u; s++) {\n"
        "        uint hl = 1u << s;\n"
        "        uint k = sl & (hl - 1u);\n"
        "        uint stp = 32u >> (s + 1u);\n"
        "        bool up = ((sl & hl) != 0u);\n"
        "        float2 t = x;\n"
        "        if (up) {\n"
        "            float2 w = tw32[k * stp];\n"
        "            float wi = sgn * w.y;\n"
        "            t = float2(x.x * w.x - x.y * wi, x.x * wi + x.y * w.x);\n"
        "        }\n"
        "        float2 p = simd_shuffle_xor(t, (ushort)hl);\n"
        "        x = up ? (p - t) : (t + p);\n"
        "    }\n"
        "    return x;\n"
        "}\n"
        "\n"
        "static inline float2 simd_dif32(float2 x, uint sl, threadgroup const float2 *tw32, float sgn) {\n"
        "    for (int s = 4; s >= 0; s--) {\n"
        "        uint hl = 1u << (uint)s;\n"
        "        uint k = sl & (hl - 1u);\n"
        "        uint stp = 32u >> ((uint)s + 1u);\n"
        "        bool up = ((sl & hl) != 0u);\n"
        "        float2 p = simd_shuffle_xor(x, (ushort)hl);\n"
        "        if (!up) {\n"
        "            x = x + p;\n"
        "        } else {\n"
        "            float2 d = p - x;\n"
        "            float2 w = tw32[k * stp];\n"
        "            float wi = sgn * w.y;\n"
        "            x = float2(d.x * w.x - d.y * wi, d.x * wi + d.y * w.x);\n"
        "        }\n"
        "    }\n"
        "    return x;\n"
        "}\n"
        "\n"
        "kernel void k_scft_prop_64x64_simd(device const float *exp_ab [[buffer(0)]],\n"
        "                                   device const float *kern_ab [[buffer(1)]],\n"
        "                                   device float *q_fwd_traj [[buffer(2)]],\n"
        "                                   device float *q_bwd_traj [[buffer(3)]],\n"
        "                                   device const float2 *tw_32 [[buffer(4)]],\n"
        "                                   device const float2 *tw_h64 [[buffer(5)]],\n"
        "                                   device const float2 *tw_64 [[buffer(6)]],\n"
        "                                   device PlStat *st [[buffer(7)]],\n"
        "                                   constant PlScftP &p [[buffer(8)]],\n"
        "                                   uint tid [[thread_index_in_threadgroup]],\n"
        "                                   uint gid [[threadgroup_position_in_grid]],\n"
        "                                   uint tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    threadgroup float2 plane[64 * 33];\n"
        "    threadgroup float2 s_tw32[32], s_twh[32], s_tw64[64];\n"
        "    if (tid < 32u) { s_tw32[tid] = tw_32[tid]; s_twh[tid] = tw_h64[tid]; }\n"
        "    if (tid < 64u) { s_tw64[tid] = tw_64[tid]; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint dir = gid;\n"
        "    uint sg = tid >> 5;\n"
        "    uint n_sg = tpg >> 5;\n"
        "    uint sl = tid & 31u;\n"
        "    uint br5 = reverse_bits(sl) >> 27;\n"
        "    uint br6_0 = reverse_bits(sl) >> 26;\n"
        "    uint br6_1 = reverse_bits(sl + 32u) >> 26;\n"
        "    ushort sym_sl = (ushort)((32u - sl) & 31u);\n"
        "    float2 wh_k = s_twh[sl];\n"
        "    float2 w64_k = s_tw64[sl];\n"
        "    device float *q_traj = (dir == 0u) ? q_fwd_traj : q_bwd_traj;\n"
        "    device const float *exp_a = exp_ab;\n"
        "    device const float *exp_b = exp_ab + 4096u;\n"
        "    device const float *kern_a = kern_ab;\n"
        "    device const float *kern_b = kern_ab + 2112u;\n"
        "    device const float *exp0 = (dir == 0u) ? exp_a : exp_b;\n"
        "    // Initial X-R2C on exp0 (q_0 = 1)\n"
        "    for (uint row = sg; row < 64u; row += n_sg) {\n"
        "        uint base = row * 64u + 2u * br5;\n"
        "        q_traj[base] = 1.0f; q_traj[base + 1u] = 1.0f;\n"
        "        float2 z = simd_dit32(float2(exp0[base], exp0[base + 1u]), sl, s_tw32, -1.0f);\n"
        "        float2 zm = simd_shuffle(z, sym_sl);\n"
        "        if (sl == 0u) {\n"
        "            plane[row * 33u + 0u] = float2(z.x + z.y, 0.0f);\n"
        "            plane[row * 33u + 32u] = float2(z.x - z.y, 0.0f);\n"
        "        } else {\n"
        "            float2 A = 0.5f * float2(z.x + zm.x, z.y - zm.y);\n"
        "            float2 B = 0.5f * float2(z.y + zm.y, -(z.x - zm.x));\n"
        "            plane[row * 33u + sl] = A + float2(wh_k.x * B.x + wh_k.y * B.y, -wh_k.y * B.x + wh_k.x * B.y);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint n_first = (dir == 0u) ? p.na : p.nb;\n"
        "    for (uint step = 0u; step < p.n_s; step++) {\n"
        "        bool cur_a = (dir == 0u) ? (step < n_first) : (step >= n_first);\n"
        "        bool nxt_a = (dir == 0u) ? ((step + 1u) < n_first) : ((step + 1u) >= n_first);\n"
        "        device const float *kk = cur_a ? kern_a : kern_b;\n"
        "        device const float *ec = cur_a ? exp_a : exp_b;\n"
        "        device const float *en = nxt_a ? exp_a : exp_b;\n"
        "        // Y-DIT64 -> * kern -> Y-DIF64 in pure registers (ZERO barriers inside!)\n"
        "        for (uint col = sg; col < 33u; col += n_sg) {\n"
        "            float2 x0 = plane[br6_0 * 33u + col];\n"
        "            float2 x1 = plane[br6_1 * 33u + col];\n"
        "            x0 = simd_dit32(x0, sl, s_tw32, -1.0f);\n"
        "            x1 = simd_dit32(x1, sl, s_tw32, -1.0f);\n"
        "            float2 t = float2(x1.x * w64_k.x + x1.y * w64_k.y, -x1.x * w64_k.y + x1.y * w64_k.x);\n"
        "            float2 y0 = (x0 + t) * kk[sl * 33u + col];\n"
        "            float2 y1 = (x0 - t) * kk[(sl + 32u) * 33u + col];\n"
        "            // DIF stage 5 + 32-pt DIF IFFT (sgn = +1)\n"
        "            float2 u = y0 + y1;\n"
        "            float2 d = y0 - y1;\n"
        "            float2 v = float2(d.x * w64_k.x - d.y * w64_k.y, d.x * w64_k.y + d.y * w64_k.x);\n"
        "            u = simd_dif32(u, sl, s_tw32, 1.0f) * (1.0f / 64.0f);\n"
        "            v = simd_dif32(v, sl, s_tw32, 1.0f) * (1.0f / 64.0f);\n"
        "            plane[br6_0 * 33u + col] = u;\n"
        "            plane[br6_1 * 33u + col] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // X-C2R (DIF32 -> bitrev) + *ec + store + *en + X-R2C (DIT32 -> natural) in pure registers!\n"
        "        device float *q_dst = q_traj + (step + 1u) * 4096u;\n"
        "        bool last = (step + 1u == p.n_s);\n"
        "        float lsum = 0.0f;\n"
        "        for (uint row = sg; row < 64u; row += n_sg) {\n"
        "            float2 xk = plane[row * 33u + sl];\n"
        "            float2 xm = simd_shuffle(xk, sym_sl);\n"
        "            float2 c_in;\n"
        "            if (sl == 0u) {\n"
        "                float a = xk.x, b = plane[row * 33u + 32u].x;\n"
        "                c_in = 0.5f * float2(a + b, a - b);\n"
        "            } else {\n"
        "                float2 yr = float2(xm.x, -xm.y);\n"
        "                float2 E = 0.5f * (xk + yr), D = 0.5f * (xk - yr);\n"
        "                float2 O = float2(wh_k.x * D.x - wh_k.y * D.y, wh_k.x * D.y + wh_k.y * D.x);\n"
        "                c_in = float2(E.x - O.y, E.y + O.x);\n"
        "            }\n"
        "            float2 vr = simd_dif32(c_in, sl, s_tw32, 1.0f) * (1.0f / 32.0f);\n"
        "            uint base = row * 64u + 2u * br5;\n"
        "            float q0 = vr.x * ec[base], q1 = vr.y * ec[base + 1u];\n"
        "            if (!isfinite(q0) || !isfinite(q1)) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "            q_dst[base] = q0; q_dst[base + 1u] = q1;\n"
        "            if (!last) {\n"
        "                float2 z = simd_dit32(float2(q0 * en[base], q1 * en[base + 1u]), sl, s_tw32, -1.0f);\n"
        "                float2 zm = simd_shuffle(z, sym_sl);\n"
        "                if (sl == 0u) {\n"
        "                    plane[row * 33u + 0u] = float2(z.x + z.y, 0.0f);\n"
        "                    plane[row * 33u + 32u] = float2(z.x - z.y, 0.0f);\n"
        "                } else {\n"
        "                    float2 A = 0.5f * float2(z.x + zm.x, z.y - zm.y);\n"
        "                    float2 B = 0.5f * float2(z.y + zm.y, -(z.x - zm.x));\n"
        "                    plane[row * 33u + sl] = A + float2(wh_k.x * B.x + wh_k.y * B.y, -wh_k.y * B.x + wh_k.x * B.y);\n"
        "                }\n"
        "            } else if (dir == 0u) {\n"
        "                lsum += q0 + q1;\n"
        "            }\n"
        "        }\n"
        "        if (!last) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        else if (dir == 0u) {\n"
        "            float sw = simd_sum(lsum);\n"
        "            if (sl == 0u && sw != 0.0f) pl_atomic_add_f(&st->scft_q_eff_u, sw * p.inv_ngrid);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-dispatch full-2D TG-SRAM propagator for nz==1, nx<=64, ny<=64!\n"
        "// gid == 0: q_fwd -> q_fwd_traj[0..ns]; gid == 1: q_bwd -> q_bwd_traj[0..ns]\n"
        "kernel void k_scft_prop_2d_sram(device const float *exp_ab [[buffer(0)]],\n"
        "                                device const float *kern_ab [[buffer(1)]],\n"
        "                                device float *q_fwd_traj [[buffer(2)]],\n"
        "                                device float *q_bwd_traj [[buffer(3)]],\n"
        "                                device const float2 *tw_xm [[buffer(4)]],\n"
        "                                device const float2 *tw_xh [[buffer(5)]],\n"
        "                                device const float2 *tw_y [[buffer(6)]],\n"
        "                                device PlStat *st [[buffer(7)]],\n"
        "                                constant PlScftP &p [[buffer(8)]],\n"
        "                                threadgroup float2 *plane [[threadgroup(0)]],\n"
        "                                uint tid [[thread_index_in_threadgroup]],\n"
        "                                uint gid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint dir = gid;\n"
        "    uint m = p.nx >> 1;\n"
        "    uint nh = p.nh;\n"
        "    uint ny = p.ny;\n"
        "    uint ngrid = p.nx * ny;\n"
        "    uint nhat = ny * nh;\n"
        "    uint tpr_x = 256u / ny;\n"
        "    uint row = tid / tpr_x;\n"
        "    uint lid_x = tid - row * tpr_x;\n"
        "    uint col = tid >> 2;\n"
        "    uint lid_y = tid & 3u;\n"
        "    bool c_act = (col < nh);\n"
        "    device float *q_traj = (dir == 0u) ? q_fwd_traj : q_bwd_traj;\n"
        "    device const float *exp_a = exp_ab;\n"
        "    device const float *exp_b = exp_ab + ngrid;\n"
        "    device const float *kern_a = kern_ab;\n"
        "    device const float *kern_b = kern_ab + nhat;\n"
        "    device const float *exp0 = (dir == 0u) ? exp_a : exp_b;\n"
        "    threadgroup float2 *row_p = plane + row * nh;\n"
        "    for (uint k = lid_x; k < m; k += tpr_x) {\n"
        "        uint base = row * p.nx + 2u * k;\n"
        "        row_p[k] = float2(exp0[base], exp0[base + 1u]);\n"
        "        q_traj[base] = 1.0f;\n"
        "        q_traj[base + 1u] = 1.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Initial X-R2C\n"
        "    tg_fft_strided(row_p, 1u, m, false, lid_x, tpr_x, tw_xm, true);\n"
        "    if (lid_x == 0u) {\n"
        "        float2 z0 = row_p[0];\n"
        "        row_p[0] = float2(z0.x + z0.y, 0.0f);\n"
        "        row_p[m] = float2(z0.x - z0.y, 0.0f);\n"
        "    }\n"
        "    for (uint k = lid_x + 1u; k <= (m >> 1); k += tpr_x) {\n"
        "        uint mk = m - k;\n"
        "        float2 zk = row_p[k], zm = row_p[mk];\n"
        "        float2 A = 0.5f * float2(zk.x + zm.x, zk.y - zm.y);\n"
        "        float2 B = 0.5f * float2(zk.y + zm.y, -(zk.x - zm.x));\n"
        "        float2 w = tw_xh[k];\n"
        "        row_p[k] = A + float2(w.x * B.x + w.y * B.y, -w.y * B.x + w.x * B.y);\n"
        "        if (mk != k) {\n"
        "            float2 A2 = 0.5f * float2(zm.x + zk.x, zm.y - zk.y);\n"
        "            float2 B2 = 0.5f * float2(zm.y + zk.y, -(zm.x - zk.x));\n"
        "            float2 w2 = tw_xh[mk];\n"
        "            row_p[mk] = A2 + float2(w2.x * B2.x + w2.y * B2.y, -w2.y * B2.x + w2.x * B2.y);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint n_first = (dir == 0u) ? p.na : p.nb;\n"
        "    for (uint step = 0u; step < p.n_s; step++) {\n"
        "        bool cur_a = (dir == 0u) ? (step < n_first) : (step >= n_first);\n"
        "        bool nxt_a = (dir == 0u) ? ((step + 1u) < n_first) : ((step + 1u) >= n_first);\n"
        "        device const float *kk = cur_a ? kern_a : kern_b;\n"
        "        device const float *ec = cur_a ? exp_a : exp_b;\n"
        "        device const float *en = nxt_a ? exp_a : exp_b;\n"
        "        // Y-FFT -> * kern -> Y-IFFT\n"
        "        tg_fft_strided(plane + col, nh, ny, false, lid_y, 4u, tw_y, c_act);\n"
        "        if (c_act) {\n"
        "            for (uint ky = lid_y; ky < ny; ky += 4u) plane[ky * nh + col] *= kk[ky * nh + col];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_fft_strided(plane + col, nh, ny, true, lid_y, 4u, tw_y, c_act);\n"
        "        // X-C2R pack (in-place per disjoint pair)\n"
        "        if (lid_x == 0u) {\n"
        "            float a = row_p[0].x, b = row_p[m].x;\n"
        "            row_p[0] = 0.5f * float2(a + b, a - b);\n"
        "        }\n"
        "        for (uint k = lid_x + 1u; k <= (m >> 1); k += tpr_x) {\n"
        "            uint mk = m - k;\n"
        "            float2 xk = row_p[k], xm = row_p[mk];\n"
        "            float2 yr = float2(xm.x, -xm.y);\n"
        "            float2 E = 0.5f * (xk + yr), D = 0.5f * (xk - yr);\n"
        "            float2 w = tw_xh[k];\n"
        "            float2 O = float2(w.x * D.x - w.y * D.y, w.x * D.y + w.y * D.x);\n"
        "            row_p[k] = float2(E.x - O.y, E.y + O.x);\n"
        "            if (mk != k) {\n"
        "                float2 yr2 = float2(xk.x, -xk.y);\n"
        "                float2 E2 = 0.5f * (xm + yr2), D2 = 0.5f * (xm - yr2);\n"
        "                float2 w2 = tw_xh[mk];\n"
        "                float2 O2 = float2(w2.x * D2.x - w2.y * D2.y, w2.x * D2.y + w2.y * D2.x);\n"
        "                row_p[mk] = float2(E2.x - O2.y, E2.y + O2.x);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_fft_strided(row_p, 1u, m, true, lid_x, tpr_x, tw_xm, true);\n"
        "        device float *q_dst = q_traj + (step + 1u) * ngrid;\n"
        "        float lsum = 0.0f;\n"
        "        bool last = (step + 1u == p.n_s);\n"
        "        for (uint k = lid_x; k < m; k += tpr_x) {\n"
        "            uint base = row * p.nx + 2u * k;\n"
        "            float2 v = row_p[k];\n"
        "            float q0 = v.x * ec[base], q1 = v.y * ec[base + 1u];\n"
        "            if (!isfinite(q0) || !isfinite(q1)) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "            q_dst[base] = q0; q_dst[base + 1u] = q1;\n"
        "            if (!last) row_p[k] = float2(q0 * en[base], q1 * en[base + 1u]);\n"
        "            else if (dir == 0u) lsum += q0 + q1;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (!last) {\n"
        "            tg_fft_strided(row_p, 1u, m, false, lid_x, tpr_x, tw_xm, true);\n"
        "            if (lid_x == 0u) {\n"
        "                float2 z0 = row_p[0];\n"
        "                row_p[0] = float2(z0.x + z0.y, 0.0f);\n"
        "                row_p[m] = float2(z0.x - z0.y, 0.0f);\n"
        "            }\n"
        "            for (uint k = lid_x + 1u; k <= (m >> 1); k += tpr_x) {\n"
        "                uint mk = m - k;\n"
        "                float2 zk = row_p[k], zm = row_p[mk];\n"
        "                float2 A = 0.5f * float2(zk.x + zm.x, zk.y - zm.y);\n"
        "                float2 B = 0.5f * float2(zk.y + zm.y, -(zk.x - zm.x));\n"
        "                float2 w = tw_xh[k];\n"
        "                row_p[k] = A + float2(w.x * B.x + w.y * B.y, -w.y * B.x + w.x * B.y);\n"
        "                if (mk != k) {\n"
        "                    float2 A2 = 0.5f * float2(zm.x + zk.x, zm.y - zk.y);\n"
        "                    float2 B2 = 0.5f * float2(zm.y + zk.y, -(zm.x - zk.x));\n"
        "                    float2 w2 = tw_xh[mk];\n"
        "                    row_p[mk] = A2 + float2(w2.x * B2.x + w2.y * B2.y, -w2.y * B2.x + w2.x * B2.y);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        } else if (dir == 0u) {\n"
        "            float sw = simd_sum(lsum);\n"
        "            if ((tid & 31u) == 0u && sw != 0.0f) pl_atomic_add_f(&st->scft_q_eff_u, sw * p.inv_ngrid);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Dual-direction (gid.y = 0 fwd, 1 bwd) 2D FFT propagator for 128x128 / 256x256!\n"
        "kernel void k_scft_x_r2c_dual(device const float *exp_ab [[buffer(0)]],\n"
        "                              device float2 *q_hat_ab [[buffer(1)]],\n"
        "                              device float *q_bwd0 [[buffer(2)]],\n"
        "                              device const float2 *tw_m [[buffer(3)]],\n"
        "                              device const float2 *tw_h [[buffer(4)]],\n"
        "                              device PlStat *st [[buffer(5)]],\n"
        "                              constant PlScftP &p [[buffer(6)]],\n"
        "                              threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                              uint tid [[thread_index_in_threadgroup]],\n"
        "                              uint2 gid [[threadgroup_position_in_grid]],\n"
        "                              uint2 tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint dir = gid.y;\n"
        "    uint m = p.nx >> 1;\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg.x / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint row = gid.x * R + loc;\n"
        "    uint nrows = p.ny;\n"
        "    uint ngrid = p.nx * p.ny;\n"
        "    uint nhat = p.ny * p.nh;\n"
        "    device const float *in_buf = exp_ab + dir * ngrid;\n"
        "    device float2 *q_hat = q_hat_ab + dir * nhat;\n"
        "    uint slot_stride = swz16(m) + 1u;\n"
        "    threadgroup float2 *row_sm = sm + loc * slot_stride;\n"
        "    for (uint k = lid; k < m; k += tpr) {\n"
        "        if (row < nrows) {\n"
        "            uint base = row * p.nx + 2u * k;\n"
        "            row_sm[swz16(k)] = float2(in_buf[base], in_buf[base + 1u]);\n"
        "            if (dir == 1u) { q_bwd0[base] = 1.0f; q_bwd0[base + 1u] = 1.0f; }\n"
        "        } else { row_sm[swz16(k)] = float2(0.0f); }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(row_sm, m, false, lid, tpr, tw_m);\n"
        "    if (row < nrows) {\n"
        "        device float2 *dst = q_hat + row * p.nh;\n"
        "        if (lid == 0u) {\n"
        "            float2 z0 = row_sm[swz16(0u)];\n"
        "            dst[0] = float2(z0.x + z0.y, 0.0f);\n"
        "            dst[m] = float2(z0.x - z0.y, 0.0f);\n"
        "        }\n"
        "        for (uint k = lid + 1u; k < m; k += tpr) {\n"
        "            float2 zk = row_sm[swz16(k)];\n"
        "            float2 zm = row_sm[swz16(m - k)];\n"
        "            float2 A = 0.5f * float2(zk.x + zm.x, zk.y - zm.y);\n"
        "            float2 B = 0.5f * float2(zk.y + zm.y, -(zk.x - zm.x));\n"
        "            float2 w = tw_h[k];\n"
        "            dst[k] = A + float2(w.x * B.x + w.y * B.y, -w.y * B.x + w.x * B.y);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_scft_y_diff_2d_dual(device float2 *q_hat_ab [[buffer(0)]],\n"
        "                                  device const float *kern_ab [[buffer(1)]],\n"
        "                                  device const float2 *tw_y [[buffer(2)]],\n"
        "                                  device PlStat *st [[buffer(3)]],\n"
        "                                  constant PlScftP &p [[buffer(4)]],\n"
        "                                  threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                                  uint tid [[thread_index_in_threadgroup]],\n"
        "                                  uint2 gid [[threadgroup_position_in_grid]],\n"
        "                                  uint2 tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint dir = gid.y;\n"
        "    uint nhat = p.ny * p.nh;\n"
        "    device float2 *q_hat = q_hat_ab + dir * nhat;\n"
        "    bool cur_a = (dir == 0u) ? (p.step_cur < p.na) : (p.step_cur >= p.nb);\n"
        "    device const float *kern_k = kern_ab + (cur_a ? 0u : nhat);\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg.x / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint kx = gid.x * R + loc;\n"
        "    uint slot_stride = swz16(p.ny) + 1u;\n"
        "    threadgroup float2 *col_sm = sm + loc * slot_stride;\n"
        "    for (uint y = lid; y < p.ny; y += tpr) {\n"
        "        col_sm[swz16(y)] = (kx < p.nh) ? q_hat[y * p.nh + kx] : float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(col_sm, p.ny, false, lid, tpr, tw_y);\n"
        "    if (kx < p.nh) {\n"
        "        for (uint ky = lid; ky < p.ny; ky += tpr) col_sm[swz16(ky)] *= kern_k[ky * p.nh + kx];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(col_sm, p.ny, true, lid, tpr, tw_y);\n"
        "    if (kx < p.nh) {\n"
        "        for (uint y = lid; y < p.ny; y += tpr) q_hat[y * p.nh + kx] = col_sm[swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_scft_c2r_dual(device float2 *q_hat_ab [[buffer(0)]],\n"
        "                            device const float *exp_ab [[buffer(1)]],\n"
        "                            device float *q_fwd_dst [[buffer(2)]],\n"
        "                            device float *q_bwd_dst [[buffer(3)]],\n"
        "                            device const float2 *tw_m [[buffer(4)]],\n"
        "                            device const float2 *tw_h [[buffer(5)]],\n"
        "                            device PlStat *st [[buffer(6)]],\n"
        "                            constant PlScftP &p [[buffer(7)]],\n"
        "                            threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint2 gid [[threadgroup_position_in_grid]],\n"
        "                            uint2 tpg [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint dir = gid.y;\n"
        "    uint ngrid = p.nx * p.ny;\n"
        "    uint nhat = p.ny * p.nh;\n"
        "    device float2 *q_hat = q_hat_ab + dir * nhat;\n"
        "    bool cur_a = (dir == 0u) ? (p.step_cur < p.na) : (p.step_cur >= p.nb);\n"
        "    bool nxt_a = (dir == 0u) ? ((p.step_cur + 1u) < p.na) : ((p.step_cur + 1u) >= p.nb);\n"
        "    device const float *exp_cur = exp_ab + (cur_a ? 0u : ngrid);\n"
        "    device const float *exp_nxt = exp_ab + (nxt_a ? 0u : ngrid);\n"
        "    device float *q_dst = (dir == 0u) ? q_fwd_dst : q_bwd_dst;\n"
        "    uint m = p.nx >> 1;\n"
        "    uint R = p.rows_per_tg;\n"
        "    uint tpr = tpg.x / R;\n"
        "    uint loc = tid / tpr;\n"
        "    uint lid = tid - loc * tpr;\n"
        "    uint row = gid.x * R + loc;\n"
        "    uint nrows = p.ny;\n"
        "    uint slot_stride = swz16(m) + 1u;\n"
        "    threadgroup float2 *row_sm = sm + loc * slot_stride;\n"
        "    if (row < nrows) {\n"
        "        device const float2 *src = q_hat + row * p.nh;\n"
        "        if (lid == 0u) {\n"
        "            float a = src[0].x, b = src[m].x;\n"
        "            row_sm[swz16(0u)] = 0.5f * float2(a + b, a - b);\n"
        "        }\n"
        "        for (uint k = lid + 1u; k < m; k += tpr) {\n"
        "            float2 xk = src[k], xm = src[m - k];\n"
        "            float2 yr = float2(xm.x, -xm.y);\n"
        "            float2 E = 0.5f * (xk + yr), D = 0.5f * (xk - yr);\n"
        "            float2 w = tw_h[k];\n"
        "            float2 O = float2(w.x * D.x - w.y * D.y, w.x * D.y + w.y * D.x);\n"
        "            row_sm[swz16(k)] = float2(E.x - O.y, E.y + O.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint k = lid; k < m; k += tpr) row_sm[swz16(k)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_c2c(row_sm, m, true, lid, tpr, tw_m);\n"
        "    float lsum = 0.0f;\n"
        "    for (uint k = lid; k < m; k += tpr) {\n"
        "        if (row < nrows) {\n"
        "            uint base = row * p.nx + 2u * k;\n"
        "            float2 v = row_sm[swz16(k)];\n"
        "            float q0 = v.x * exp_cur[base], q1 = v.y * exp_cur[base + 1u];\n"
        "            if (!isfinite(q0) || !isfinite(q1)) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "            q_dst[base] = q0; q_dst[base + 1u] = q1;\n"
        "            if (p.mode == 0u) {\n"
        "                row_sm[swz16(k)] = float2(q0 * exp_nxt[base], q1 * exp_nxt[base + 1u]);\n"
        "            } else if (dir == 0u) {\n"
        "                lsum += q0 + q1;\n"
        "            }\n"
        "        } else { row_sm[swz16(k)] = float2(0.0f); }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.mode == 0u) {\n"
        "        tg_fft_c2c(row_sm, m, false, lid, tpr, tw_m);\n"
        "        if (row < nrows) {\n"
        "            device float2 *dst = q_hat + row * p.nh;\n"
        "            if (lid == 0u) {\n"
        "                float2 z0 = row_sm[swz16(0u)];\n"
        "                dst[0] = float2(z0.x + z0.y, 0.0f);\n"
        "                dst[m] = float2(z0.x - z0.y, 0.0f);\n"
        "            }\n"
        "            for (uint k = lid + 1u; k < m; k += tpr) {\n"
        "                float2 zk = row_sm[swz16(k)], zm = row_sm[swz16(m - k)];\n"
        "                float2 A = 0.5f * float2(zk.x + zm.x, zk.y - zm.y);\n"
        "                float2 B = 0.5f * float2(zk.y + zm.y, -(zk.x - zm.x));\n"
        "                float2 w = tw_h[k];\n"
        "                dst[k] = A + float2(w.x * B.x + w.y * B.y, -w.y * B.x + w.x * B.y);\n"
        "            }\n"
        "        }\n"
        "    } else if (dir == 0u) {\n"
        "        float sw = simd_sum(lsum);\n"
        "        if ((tid & 31u) == 0u && sw != 0.0f) pl_atomic_add_f(&st->scft_q_eff_u, sw * p.inv_ngrid);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-pass Simpson density + norm + F + residuals from q_fwd[0..ns] & q_bwd[0..ns]\n"
        "kernel void k_scft_combine_dens(device const float *q_fwd [[buffer(0)]],\n"
        "                                device const float *q_bwd [[buffer(1)]],\n"
        "                                device const float *wp [[buffer(2)]],\n"
        "                                device const float *wm [[buffer(3)]],\n"
        "                                device float *phi_a [[buffer(4)]],\n"
        "                                device float *phi_b [[buffer(5)]],\n"
        "                                device float *dp_cur [[buffer(6)]],\n"
        "                                device float *dm_cur [[buffer(7)]],\n"
        "                                device atomic_uint *q_adj [[buffer(8)]],\n"
        "                                device PlStat *st [[buffer(9)]],\n"
        "                                constant PlScftP &p [[buffer(10)]],\n"
        "                                uint tid [[thread_index_in_threadgroup]],\n"
        "                                uint gid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) {\n"
        "        bool sk = (pl_has_err(st) || st->scft_converged != 0u);\n"
        "        if (!sk && gid == 0u) {\n"
        "            float qe = as_type<float>(atomic_load_explicit(&st->scft_q_eff_u, memory_order_relaxed));\n"
        "            if (!isfinite(qe)) { pl_set_flag(st, PL_ST_NONFINITE); sk = true; }\n"
        "            else if (!(qe >= PL_FLT_MIN)) { pl_set_flag(st, PL_ST_RANGE); sk = true; }\n"
        "        }\n"
        "        tg_skip[0] = sk ? 1u : 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    float qe = as_type<float>(atomic_load_explicit(&st->scft_q_eff_u, memory_order_relaxed));\n"
        "    if (!isfinite(qe) || !(qe >= PL_FLT_MIN)) return;\n"
        "    float inv_q = 1.0f / qe;\n"
        "    float mwp = (p.iter_cur == 0u) ? as_type<float>(atomic_load_explicit(&st->scft_mean_wp_u, memory_order_relaxed)) : 0.0f;\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    uint idx = gid * 256u + tid;\n"
        "    uint ns = p.n_s, na = p.na, nb = p.nb;\n"
        "    bool do_adj = ((p.mask & 1u) != 0u);\n"
        "    float pa_sum = 0.0f, pb_sum = 0.0f;\n"
        "    for (uint k = 0u; k <= ns; k++) {\n"
        "        float pr = (idx < ngrid) ? (q_fwd[k * ngrid + idx] * q_bwd[(ns - k) * ngrid + idx]) : 0.0f;\n"
        "        if (k <= na) {\n"
        "            float mult = (k == 0u || k == na) ? 1.0f : ((k & 1u) ? 4.0f : 2.0f);\n"
        "            pa_sum += mult * pr;\n"
        "        }\n"
        "        if (k >= na) {\n"
        "            uint kb = k - na;\n"
        "            float mult = (kb == 0u || kb == nb) ? 1.0f : ((kb & 1u) ? 4.0f : 2.0f);\n"
        "            pb_sum += mult * pr;\n"
        "        }\n"
        "        if (do_adj) {\n"
        "            float sp = simd_sum(pr);\n"
        "            if ((tid & 31u) == 0u && sp != 0.0f) pl_atomic_add_f(&q_adj[k], sp * p.inv_ngrid);\n"
        "        }\n"
        "    }\n"
        "    float l_f = 0.0f, l_ma = 0.0f, l_mb = 0.0f, l_inc = 0.0f, l_r2 = 0.0f;\n"
        "    if (idx < ngrid) {\n"
        "        float pa = pa_sum * (p.dsa / 3.0f) * inv_q;\n"
        "        float pb = pb_sum * (p.dsb / 3.0f) * inv_q;\n"
        "        if (!isfinite(pa) || !isfinite(pb)) { pl_set_flag(st, PL_ST_NONFINITE); }\n"
        "        else {\n"
        "            phi_a[idx] = pa; phi_b[idx] = pb;\n"
        "            float wa_e = (wp[idx] - mwp) - wm[idx];\n"
        "            float wb_e = (wp[idx] - mwp) + wm[idx];\n"
        "            l_f = p.chi_n * pa * pb - wa_e * pa - wb_e * pb;\n"
        "            l_ma = pa; l_mb = pb;\n"
        "            float dp = pa + pb - 1.0f;\n"
        "            float dm = 0.5f * p.chi_n * (pa - pb) - wm[idx];\n"
        "            l_inc = fabs(dp);\n"
        "            l_r2 = dp * dp + dm * dm;\n"
        "            if (!isfinite(l_f) || !isfinite(dp) || !isfinite(dm) || !isfinite(l_r2)) {\n"
        "                pl_set_flag(st, PL_ST_NONFINITE);\n"
        "                l_f = 0.0f; l_ma = 0.0f; l_mb = 0.0f; l_inc = 0.0f; l_r2 = 0.0f;\n"
        "            } else {\n"
        "                dp_cur[idx] = dp; dm_cur[idx] = dm;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float sf = simd_sum(l_f), sma = simd_sum(l_ma), smb = simd_sum(l_mb);\n"
        "    float sr2 = simd_sum(l_r2), smx = simd_max(l_inc);\n"
        "    if ((tid & 31u) == 0u) {\n"
        "        if (sf != 0.0f) pl_atomic_add_f(&st->scft_f_int_u, sf * p.inv_ngrid);\n"
        "        if (sma != 0.0f) pl_atomic_add_f(&st->scft_mean_a_u, sma * p.inv_ngrid);\n"
        "        if (smb != 0.0f) pl_atomic_add_f(&st->scft_mean_b_u, smb * p.inv_ngrid);\n"
        "        if (sr2 != 0.0f) pl_atomic_add_f(&st->scft_sum_r2_u, sr2 * (0.5f * p.inv_ngrid));\n"
        "        if (smx > 0.0f) pl_atomic_max_f(&st->scft_max_inc_u, smx);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Finish metrics for current iteration, check convergence\n"
        "kernel void k_scft_iter_stats(device PlStat *st [[buffer(0)]],\n"
        "                              device const uint *q_adj [[buffer(1)]],\n"
        "                              constant PlScftP &p [[buffer(2)]]) {\n"
        "    if (pl_has_err(st) || st->scft_converged != 0u) return;\n"
        "    float qe = as_type<float>(atomic_load_explicit(&st->scft_q_eff_u, memory_order_relaxed));\n"
        "    if ((p.mask & 1u) != 0u && qe >= PL_FLT_MIN) {\n"
        "        float inv_q = 1.0f / qe;\n"
        "        float madj = as_type<float>(atomic_load_explicit(&st->scft_max_adj_u, memory_order_relaxed));\n"
        "        for (uint k = 0u; k <= p.n_s; k++) {\n"
        "            float qk = as_type<float>(q_adj[k]);\n"
        "            if (qk > 0.0f) {\n"
        "                float ae = fabs(qk - qe) * inv_q;\n"
        "                if (isfinite(ae) && ae > madj) madj = ae;\n"
        "            }\n"
        "        }\n"
        "        atomic_store_explicit(&st->scft_max_adj_u, as_type<uint>(madj), memory_order_relaxed);\n"
        "    }\n"
        "    float mwp = (p.iter_cur == 0u) ? as_type<float>(atomic_load_explicit(&st->scft_mean_wp_u, memory_order_relaxed)) : 0.0f;\n"
        "    float fi = as_type<float>(atomic_load_explicit(&st->scft_f_int_u, memory_order_relaxed));\n"
        "    float sr2 = as_type<float>(atomic_load_explicit(&st->scft_sum_r2_u, memory_order_relaxed));\n"
        "    float inc = as_type<float>(atomic_load_explicit(&st->scft_max_inc_u, memory_order_relaxed));\n"
        "    float ln_q = log(qe) - mwp;\n"
        "    if (!isfinite(fi) || !isfinite(sr2) || !isfinite(inc) || !isfinite(ln_q)) {\n"
        "        pl_set_flag(st, PL_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    st->scft_last_Q = (ln_q < -88.0f) ? 0.0f : ((ln_q > 88.0f) ? 3.4e38f : exp(ln_q));\n"
        "    st->scft_last_F = -log(qe) + fi;\n"
        "    float cur_rms = sqrt(fmax(sr2, 0.0f));\n"
        "    if (p.anderson_m > 0u && p.iter_cur > 0u && cur_rms > st->scft_prev_rms) {\n"
        "        st->scft_hist_cnt = 0u;\n"
        "    }\n"
        "    st->scft_prev_rms = cur_rms;\n"
        "    st->scft_last_rms = cur_rms;\n"
        "    if (p.tol > 0.0f && st->scft_last_rms <= p.tol && inc <= p.tol) {\n"
        "        st->scft_converged = 1u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Deterministic 48-bit (Df2) 64-TG Gram reduction (ZERO atomics, ZERO thread arrays)\n"
        "// and_buf layout: [0..7] float coeffs; [8..8+64*44-1] float2 partials (stride 44 per TG)\n"
        "kernel void k_scft_and_gram(device const float *dp_cur [[buffer(0)]],\n"
        "                            device const float *dm_cur [[buffer(1)]],\n"
        "                            device const float *hist [[buffer(2)]],\n"
        "                            device float2 *and_parts [[buffer(3)]],\n"
        "                            device PlStat *st [[buffer(4)]],\n"
        "                            constant PlScftP &p [[buffer(5)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint gid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u || st->scft_hist_cnt == 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    threadgroup float2 sm_df[256];\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    uint am = p.anderson_m;\n"
        "    uint hc = st->scft_hist_cnt;\n"
        "    uint m = hc < am ? hc : am;\n"
        "    uint stride = p.rows_per_tg * 256u;\n"
        "    device float2 *out_tg = and_parts + 8u + gid * 44u;\n"
        "    uint uslot = 0u;\n"
        "    for (uint a = 0u; a < m; a++) {\n"
        "        uint sa = (hc - 1u - a) % am;\n"
        "        float2 acc_r = float2(0.0f, 0.0f);\n"
        "        for (uint idx = gid * 256u + tid; idx < ngrid; idx += stride) {\n"
        "            float dpc = dp_cur[idx], dmc = dm_cur[idx];\n"
        "            float dpa = dpc - hist[(sa * 4u + 2u) * ngrid + idx];\n"
        "            float dma = dmc - hist[(sa * 4u + 3u) * ngrid + idx];\n"
        "            float2 term = df2_add(df2_mul(float2(dpa, 0.0f), float2(dpc, 0.0f)),\n"
        "                                  df2_mul(float2(dma, 0.0f), float2(dmc, 0.0f)));\n"
        "            acc_r = df2_add(acc_r, term);\n"
        "        }\n"
        "        sm_df[tid] = acc_r;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "            if (tid < s) sm_df[tid] = df2_add(sm_df[tid], sm_df[tid + s]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u) out_tg[a] = sm_df[0];\n"
        "        for (uint b = a; b < m; b++) {\n"
        "            uint sb = (hc - 1u - b) % am;\n"
        "            float2 acc_u = float2(0.0f, 0.0f);\n"
        "            for (uint idx = gid * 256u + tid; idx < ngrid; idx += stride) {\n"
        "                float dpc = dp_cur[idx], dmc = dm_cur[idx];\n"
        "                float dpa = dpc - hist[(sa * 4u + 2u) * ngrid + idx];\n"
        "                float dma = dmc - hist[(sa * 4u + 3u) * ngrid + idx];\n"
        "                float dpb = dpc - hist[(sb * 4u + 2u) * ngrid + idx];\n"
        "                float dmb = dmc - hist[(sb * 4u + 3u) * ngrid + idx];\n"
        "                float2 term = df2_add(df2_mul(float2(dpa, 0.0f), float2(dpb, 0.0f)),\n"
        "                                      df2_mul(float2(dma, 0.0f), float2(dmb, 0.0f)));\n"
        "                acc_u = df2_add(acc_u, term);\n"
        "            }\n"
        "            sm_df[tid] = acc_u;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "                if (tid < s) sm_df[tid] = df2_add(sm_df[tid], sm_df[tid + s]);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid == 0u) out_tg[8u + uslot] = sm_df[0];\n"
        "            uslot++;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-thread 48-bit (Df2) m x m (m <= 8) Gram solve inside TG-SRAM\n"
        "kernel void k_scft_and_solve(device float *and_buf [[buffer(0)]],\n"
        "                             device PlStat *st [[buffer(1)]],\n"
        "                             constant PlScftP &p [[buffer(2)]]) {\n"
        "    if (pl_has_err(st) || st->scft_converged != 0u || st->scft_hist_cnt == 0u) return;\n"
        "    uint am = p.anderson_m;\n"
        "    uint m = st->scft_hist_cnt < am ? st->scft_hist_cnt : am;\n"
        "    device const float2 *parts = (device const float2 *)and_buf + 8u;\n"
        "    threadgroup float2 A[64], b[8], x[8];\n"
        "    uint uslot = 0u;\n"
        "    float tr = 0.0f;\n"
        "    uint n_and_tg = p.rows_per_tg;\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        float2 sb = float2(0.0f, 0.0f);\n"
        "        for (uint g = 0u; g < n_and_tg; g++) sb = df2_add(sb, parts[g * 44u + i]);\n"
        "        b[i] = sb;\n"
        "        for (uint j = i; j < m; j++) {\n"
        "            float2 su = float2(0.0f, 0.0f);\n"
        "            for (uint g = 0u; g < n_and_tg; g++) su = df2_add(su, parts[g * 44u + 8u + uslot]);\n"
        "            A[i * 8u + j] = su; A[j * 8u + i] = su;\n"
        "            uslot++;\n"
        "        }\n"
        "        tr += fabs(A[i * 8u + i].x);\n"
        "    }\n"
        "    float reg = 1e-6f * fmax(tr / (float)m, 1e-12f);\n"
        "    for (uint i = 0u; i < m; i++) A[i * 8u + i] = df2_add(A[i * 8u + i], float2(reg, 0.0f));\n"
        "    bool ok = true;\n"
        "    for (uint k = 0u; k < m; k++) {\n"
        "        uint piv = k; float mx = fabs(A[k * 8u + k].x);\n"
        "        for (uint i = k + 1u; i < m; i++) {\n"
        "            float v = fabs(A[i * 8u + k].x);\n"
        "            if (v > mx) { mx = v; piv = i; }\n"
        "        }\n"
        "        if (!(mx > 1e-24f) || !isfinite(mx)) { ok = false; break; }\n"
        "        if (piv != k) {\n"
        "            for (uint j = k; j < m; j++) { float2 t = A[k * 8u + j]; A[k * 8u + j] = A[piv * 8u + j]; A[piv * 8u + j] = t; }\n"
        "            float2 tb = b[k]; b[k] = b[piv]; b[piv] = tb;\n"
        "        }\n"
        "        float2 akk = A[k * 8u + k];\n"
        "        for (uint i = k + 1u; i < m; i++) {\n"
        "            float2 f = df2_div(A[i * 8u + k], akk);\n"
        "            for (uint j = k + 1u; j < m; j++) A[i * 8u + j] = df2_sub(A[i * 8u + j], df2_mul(f, A[k * 8u + j]));\n"
        "            b[i] = df2_sub(b[i], df2_mul(f, b[k]));\n"
        "        }\n"
        "    }\n"
        "    if (ok) {\n"
        "        float sum_x = 0.0f;\n"
        "        for (int i = (int)m - 1; i >= 0; i--) {\n"
        "            float2 s = b[i];\n"
        "            for (uint j = (uint)i + 1u; j < m; j++) s = df2_sub(s, df2_mul(A[i * 8u + j], x[j]));\n"
        "            x[i] = df2_div(s, A[i * 8u + i]);\n"
        "            if (!isfinite(x[i].x) || fabs(x[i].x) > 200.0f) { ok = false; break; }\n"
        "            sum_x += x[i].x;\n"
        "        }\n"
        "        if (sum_x > 0.95f) ok = false;\n"
        "    }\n"
        "    for (uint i = 0u; i < 8u; i++) and_buf[i] = (ok && i < m) ? x[i].x : 0.0f;\n"
        "}\n"
        "\n"
        "kernel void k_scft_field_update(device float *wp [[buffer(0)]],\n"
        "                                device float *wm [[buffer(1)]],\n"
        "                                device const float *dp_cur [[buffer(2)]],\n"
        "                                device const float *dm_cur [[buffer(3)]],\n"
        "                                device float *hist [[buffer(4)]],\n"
        "                                device const float *and_buf [[buffer(5)]],\n"
        "                                device PlStat *st [[buffer(6)]],\n"
        "                                constant PlScftP &p [[buffer(7)]],\n"
        "                                uint tid [[thread_index_in_threadgroup]],\n"
        "                                uint gid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = (pl_has_err(st) || st->scft_converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    uint idx = gid * 256u + tid;\n"
        "    float lwp = 0.0f;\n"
        "    if (idx < ngrid) {\n"
        "        float mwp = (p.iter_cur == 0u) ? as_type<float>(atomic_load_explicit(&st->scft_mean_wp_u, memory_order_relaxed)) : 0.0f;\n"
        "        float wpc = wp[idx] - mwp;\n"
        "        float wmc = wm[idx];\n"
        "        float dpc = dp_cur[idx];\n"
        "        float dmc = dm_cur[idx];\n"
        "        float wp_bar = wpc, wm_bar = wmc, dp_bar = dpc, dm_bar = dmc;\n"
        "        uint am = p.anderson_m;\n"
        "        uint hc = st->scft_hist_cnt;\n"
        "        if (am > 0u && hc > 0u) {\n"
        "            uint m = hc < am ? hc : am;\n"
        "            for (uint a = 0u; a < m; a++) {\n"
        "                float ca = and_buf[a];\n"
        "                uint sa = (hc - 1u - a) % am;\n"
        "                wp_bar += ca * (hist[(sa * 4u + 0u) * ngrid + idx] - wpc);\n"
        "                wm_bar += ca * (hist[(sa * 4u + 1u) * ngrid + idx] - wmc);\n"
        "                dp_bar += ca * (hist[(sa * 4u + 2u) * ngrid + idx] - dpc);\n"
        "                dm_bar += ca * (hist[(sa * 4u + 3u) * ngrid + idx] - dmc);\n"
        "            }\n"
        "        }\n"
        "        if (am > 0u) {\n"
        "            uint slot = hc % am;\n"
        "            hist[(slot * 4u + 0u) * ngrid + idx] = wpc;\n"
        "            hist[(slot * 4u + 1u) * ngrid + idx] = wmc;\n"
        "            hist[(slot * 4u + 2u) * ngrid + idx] = dpc;\n"
        "            hist[(slot * 4u + 3u) * ngrid + idx] = dmc;\n"
        "        }\n"
        "        float wpn = wp_bar + p.mix_plus * dp_bar;\n"
        "        float wmn = wm_bar + p.mix_minus * dm_bar;\n"
        "        if (!isfinite(wpn) || !isfinite(wmn)) {\n"
        "            pl_set_flag(st, PL_ST_NONFINITE);\n"
        "            wpn = 0.0f; wmn = 0.0f;\n"
        "        }\n"
        "        wp[idx] = wpn; wm[idx] = wmn;\n"
        "        lwp = wpn;\n"
        "    }\n"
        "    float sw = simd_sum(lwp);\n"
        "    if ((tid & 31u) == 0u && sw != 0.0f) pl_atomic_add_f(&st->scft_new_mean_wp_u, sw * p.inv_ngrid);\n"
        "}\n"
        "\n"
        "kernel void k_scft_center_wp(device float *wp [[buffer(0)]],\n"
        "                             device PlStat *st [[buffer(1)]],\n"
        "                             constant PlScftP &p [[buffer(2)]],\n"
        "                             uint idx [[thread_position_in_grid]]) {\n"
        "    if (pl_has_err(st) || st->scft_converged != 0u) return;\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    if (idx == 0u && p.anderson_m > 0u) st->scft_hist_cnt++;\n"
        "    if (idx >= ngrid) return;\n"
        "    float sh = as_type<float>(atomic_load_explicit(&st->scft_new_mean_wp_u, memory_order_relaxed));\n"
        "    if (!isfinite(sh)) { pl_set_flag(st, PL_ST_NONFINITE); return; }\n"
        "    wp[idx] -= sh;\n"
        "}\n"
        "\n"
        "kernel void k_scft_finalize(device const float *wp [[buffer(0)]],\n"
        "                            device const float *wm [[buffer(1)]],\n"
        "                            device const float *phi_a [[buffer(2)]],\n"
        "                            device const float *phi_b [[buffer(3)]],\n"
        "                            device float *wa_out [[buffer(4)]],\n"
        "                            device float *wb_out [[buffer(5)]],\n"
        "                            device float *metrics_out [[buffer(6)]],\n"
        "                            device PlStat *st [[buffer(7)]],\n"
        "                            constant PlScftP &p [[buffer(8)]],\n"
        "                            uint idx [[thread_position_in_grid]]) {\n"
        "    if (pl_has_err(st)) return;\n"
        "    uint ngrid = p.nx * p.ny * p.nz;\n"
        "    if (idx < ngrid) {\n"
        "        float wa = wp[idx] - wm[idx];\n"
        "        float wb = wp[idx] + wm[idx];\n"
        "        if (!isfinite(wa) || !isfinite(wb) || !isfinite(phi_a[idx]) || !isfinite(phi_b[idx])) {\n"
        "            pl_set_flag(st, PL_ST_NONFINITE);\n"
        "        }\n"
        "        wa_out[idx] = wa;\n"
        "        wb_out[idx] = wb;\n"
        "    }\n"
        "    if (idx == 0u) {\n"
        "        float inc = as_type<float>(atomic_load_explicit(&st->scft_max_inc_u, memory_order_relaxed));\n"
        "        float ma  = as_type<float>(atomic_load_explicit(&st->scft_mean_a_u, memory_order_relaxed));\n"
        "        float mb  = as_type<float>(atomic_load_explicit(&st->scft_mean_b_u, memory_order_relaxed));\n"
        "        float adj = as_type<float>(atomic_load_explicit(&st->scft_max_adj_u, memory_order_relaxed));\n"
        "        atomic_store_explicit(&st->total_u, as_type<uint>(st->scft_last_F), memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->aux_u, as_type<uint>(inc), memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[0], p.na, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[1], p.nb, memory_order_relaxed);\n"
        "        if (!isfinite(st->scft_last_Q) || !isfinite(st->scft_last_F) || !isfinite(inc) ||\n"
        "            !isfinite(st->scft_last_rms) || !isfinite(ma) || !isfinite(mb) ||\n"
        "            !isfinite(adj) || !isfinite(p.f_hom)) {\n"
        "            pl_set_flag(st, PL_ST_NONFINITE);\n"
        "        }\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            metrics_out[0] = st->scft_last_Q;\n"
        "            metrics_out[1] = st->scft_last_F;\n"
        "            metrics_out[2] = inc;\n"
        "            metrics_out[3] = st->scft_last_rms;\n"
        "            metrics_out[4] = ma;\n"
        "            metrics_out[5] = mb;\n"
        "            metrics_out[6] = adj;\n"
        "            metrics_out[7] = p.f_hom;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillars 3 (Flory), 4 (Rheology), 5 (WLC) & 6 (Constitutive)
// ---------------------------------------------------------------------------

static NSString *polymer_msl_part3(void)
{
    static const char s[] =
        "// Pillar 3: Flory-Huggins TG-SRAM kernel (ZERO dynamic thread arrays)\n"
        "// Per-thread TG-SRAM layout (stride = p.stride_sm floats, odd -> bank-free):\n"
        "//   [0..m-1]       phi0\n"
        "//   [m..2m-1]      nch\n"
        "//   [2m..3m-1]     x (best_x during init)\n"
        "//   [3m..4m-1]     pa (y during chol)\n"
        "//   [4m..5m-1]     pb (diag scale D during chol)\n"
        "//   [5m..6m-1]     mua (g during Newton before line search)\n"
        "//   [6m..7m-1]     mub\n"
        "//   [7m..7m+m*m-1]       H (m*m; also holds vfull in init & step in line search)\n"
        "//   [7m+m*m..7m+2m*m-1]  V_or_L (m*m; also holds Fp in fh_add_M_tg)\n"
        "static inline void fh_eval_tg(uint m, threadgroup const float *phi,\n"
        "                              threadgroup const float *nch,\n"
        "                              device const float *chi,\n"
        "                              threadgroup const float *chi_sm,\n"
        "                              bool use_sm,\n"
        "                              thread float &f_out,\n"
        "                              threadgroup float *mu_out,\n"
        "                              thread float &pi_osm_out) {\n"
        "    float f_ent = 0.0f, f_int = 0.0f, pi_lat = 0.0f;\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        float pi = phi[i];\n"
        "        float lp = log(pi);\n"
        "        float inv_n = 1.0f / nch[i];\n"
        "        f_ent += pi * inv_n * lp;\n"
        "        float cp = 0.0f;\n"
        "        if (use_sm) {\n"
        "            for (uint j = 0u; j < m; j++) cp += chi_sm[i * m + j] * phi[j];\n"
        "        } else {\n"
        "            for (uint j = 0u; j < m; j++) cp += chi[i * m + j] * phi[j];\n"
        "        }\n"
        "        f_int += 0.5f * pi * cp;\n"
        "        mu_out[i] = (1.0f + lp) * inv_n + cp;\n"
        "        pi_lat += pi * inv_n;\n"
        "    }\n"
        "    pi_lat += f_int;\n"
        "    f_out = f_ent + f_int;\n"
        "    for (uint i = 0u; i < m; i++) mu_out[i] -= pi_lat;\n"
        "    pi_osm_out = -mu_out[m - 1u];\n"
        "}\n"
        "\n"
        "static inline float fh_jacobi_tg(uint d, threadgroup float *A,\n"
        "                                 threadgroup float *V,\n"
        "                                 threadgroup float *vmin_out) {\n"
        "    for (uint i = 0u; i < d; i++) {\n"
        "        for (uint j = 0u; j < d; j++) V[i * d + j] = (i == j) ? 1.0f : 0.0f;\n"
        "    }\n"
        "    if (d == 1u) { vmin_out[0] = 1.0f; return A[0]; }\n"
        "    for (int sw = 0; sw < 20; sw++) {\n"
        "        float off = 0.0f;\n"
        "        for (uint p = 0u; p < d; p++)\n"
        "            for (uint q = p + 1u; q < d; q++) off += fabs(A[p * d + q]);\n"
        "        if (off < 1e-7f) break;\n"
        "        for (uint p = 0u; p < d; p++) {\n"
        "            for (uint q = p + 1u; q < d; q++) {\n"
        "                float apq = A[p * d + q];\n"
        "                if (fabs(apq) < 1e-12f) continue;\n"
        "                float app = A[p * d + p], aqq = A[q * d + q];\n"
        "                float tau = 0.5f * (aqq - app) / apq;\n"
        "                float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                        : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "                float c = rsqrt(1.0f + t * t), sn = t * c;\n"
        "                A[p * d + p] = app - t * apq;\n"
        "                A[q * d + q] = aqq + t * apq;\n"
        "                A[p * d + q] = 0.0f; A[q * d + p] = 0.0f;\n"
        "                for (uint k = 0u; k < d; k++) {\n"
        "                    if (k == p || k == q) continue;\n"
        "                    float akp = A[k * d + p], akq = A[k * d + q];\n"
        "                    float np = c * akp - sn * akq, nq = sn * akp + c * akq;\n"
        "                    A[k * d + p] = np; A[p * d + k] = np;\n"
        "                    A[k * d + q] = nq; A[q * d + k] = nq;\n"
        "                }\n"
        "                for (uint k = 0u; k < d; k++) {\n"
        "                    float vkp = V[k * d + p], vkq = V[k * d + q];\n"
        "                    V[k * d + p] = c * vkp - sn * vkq;\n"
        "                    V[k * d + q] = sn * vkp + c * vkq;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint best = 0u; float lmin = A[0];\n"
        "    for (uint i = 1u; i < d; i++) {\n"
        "        if (A[i * d + i] < lmin) { lmin = A[i * d + i]; best = i; }\n"
        "    }\n"
        "    for (uint i = 0u; i < d; i++) vmin_out[i] = V[i * d + best];\n"
        "    return lmin;\n"
        "}\n"
        "\n"
        "static inline bool fh_chol_tg(uint m, threadgroup const float *H,\n"
        "                              threadgroup const float *g,\n"
        "                              threadgroup float *L,\n"
        "                              threadgroup float *step,\n"
        "                              threadgroup float *y,\n"
        "                              threadgroup float *D) {\n"
        "    // Symmetric diagonal equilibration: H_tilde_ij = D_i H_ij D_j has |diag| <= 1\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        float hii = fabs(H[i * m + i]);\n"
        "        D[i] = rsqrt(fmax(hii, 1e-12f));\n"
        "    }\n"
        "    float shift = 0.0f;\n"
        "    bool ok = false;\n"
        "    for (int att = 0; att < 16; att++) {\n"
        "        ok = true;\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float di = D[i];\n"
        "            for (uint j = 0u; j <= i; j++) {\n"
        "                float s = H[i * m + j] * di * D[j] + ((i == j) ? shift : 0.0f);\n"
        "                for (uint k = 0u; k < j; k++) s -= L[i * m + k] * L[j * m + k];\n"
        "                if (i == j) {\n"
        "                    if (!(s > 1e-10f) || !isfinite(s)) { ok = false; break; }\n"
        "                    L[i * m + i] = sqrt(s);\n"
        "                } else {\n"
        "                    L[i * m + j] = s / L[j * m + j];\n"
        "                }\n"
        "            }\n"
        "            if (!ok) break;\n"
        "        }\n"
        "        if (ok) break;\n"
        "        shift = (shift == 0.0f) ? 1e-6f : shift * 8.0f;\n"
        "    }\n"
        "    if (!ok) return false;\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        float s = -g[i] * D[i];\n"
        "        for (uint k = 0u; k < i; k++) s -= L[i * m + k] * y[k];\n"
        "        y[i] = s / L[i * m + i];\n"
        "    }\n"
        "    for (int i = (int)m - 1; i >= 0; i--) {\n"
        "        float s = y[i];\n"
        "        for (uint k = (uint)i + 1u; k < m; k++) s -= L[k * m + (uint)i] * step[k];\n"
        "        step[i] = s / L[(uint)i * m + (uint)i];\n"
        "        if (!isfinite(step[i])) return false;\n"
        "    }\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        step[i] *= D[i];\n"
        "        if (!isfinite(step[i])) return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline void fh_add_M_tg(uint m, threadgroup const float *phi,\n"
        "                               threadgroup const float *nch,\n"
        "                               device const float *chi,\n"
        "                               threadgroup const float *chi_sm,\n"
        "                               bool use_sm, float scale,\n"
        "                               threadgroup float *H, threadgroup float *Fp) {\n"
        "    float pFp = 0.0f;\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        float s = 1.0f / nch[i];\n"
        "        if (use_sm) {\n"
        "            for (uint j = 0u; j < m; j++) s += chi_sm[i * m + j] * phi[j];\n"
        "        } else {\n"
        "            for (uint j = 0u; j < m; j++) s += chi[i * m + j] * phi[j];\n"
        "        }\n"
        "        Fp[i] = s;\n"
        "        pFp += phi[i] * s;\n"
        "    }\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        for (uint j = 0u; j < m; j++) {\n"
        "            float cij = use_sm ? chi_sm[i * m + j] : chi[i * m + j];\n"
        "            float fij = ((i == j) ? (1.0f / (nch[i] * phi[i])) : 0.0f) + cij;\n"
        "            H[i * m + j] += scale * (fij - Fp[i] - Fp[j] + pFp);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Register-only 4-component Flory-Huggins (ZERO TG-SRAM, float4 hardware dot!)\n"
        "static inline void fh_eval_m4(float4 p, float4 inv_n, float4 c0, float4 c1,\n"
        "                              float4 c2, float4 c3, thread float &f_out,\n"
        "                              thread float4 &mu_out, thread float &pi_out) {\n"
        "    float4 lp = log(p);\n"
        "    float4 cp = float4(dot(c0, p), dot(c1, p), dot(c2, p), dot(c3, p));\n"
        "    float f_ent = dot(p * inv_n, lp);\n"
        "    float f_int = 0.5f * dot(p, cp);\n"
        "    float pi_lat = dot(p, inv_n) + f_int;\n"
        "    f_out = f_ent + f_int;\n"
        "    mu_out = (1.0f + lp) * inv_n + cp - pi_lat;\n"
        "    pi_out = -mu_out.w;\n"
        "}\n"
        "\n"
        "static inline float fh_sym3_min_eig(float a00, float a11, float a22,\n"
        "                                    float a01, float a02, float a12,\n"
        "                                    thread float3 &vmin_out) {\n"
        "    float m00 = a00, m11 = a11, m22 = a22, m01 = a01, m02 = a02, m12 = a12;\n"
        "    float3 q0 = float3(1.0f, 0.0f, 0.0f), q1 = float3(0.0f, 1.0f, 0.0f), q2 = float3(0.0f, 0.0f, 1.0f);\n"
        "    for (int sw = 0; sw < 10; sw++) {\n"
        "        if (fabs(m01) + fabs(m02) + fabs(m12) < 1e-7f) break;\n"
        "        if (fabs(m01) > 1e-12f) {\n"
        "            float tau = 0.5f * (m11 - m00) / m01;\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "            m00 -= t * m01; m11 += t * m01; m01 = 0.0f;\n"
        "            float n02 = c * m02 - s * m12, n12 = s * m02 + c * m12; m02 = n02; m12 = n12;\n"
        "            float3 t0 = c * q0 - s * q1, t1 = s * q0 + c * q1; q0 = t0; q1 = t1;\n"
        "        }\n"
        "        if (fabs(m02) > 1e-12f) {\n"
        "            float tau = 0.5f * (m22 - m00) / m02;\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "            m00 -= t * m02; m22 += t * m02; m02 = 0.0f;\n"
        "            float n01 = c * m01 - s * m12, n12 = s * m01 + c * m12; m01 = n01; m12 = n12;\n"
        "            float3 t0 = c * q0 - s * q2, t2 = s * q0 + c * q2; q0 = t0; q2 = t2;\n"
        "        }\n"
        "        if (fabs(m12) > 1e-12f) {\n"
        "            float tau = 0.5f * (m22 - m11) / m12;\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau))) : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "            m11 -= t * m12; m22 += t * m12; m12 = 0.0f;\n"
        "            float n01 = c * m01 - s * m02, n02 = s * m01 + c * m02; m01 = n01; m02 = n02;\n"
        "            float3 t1 = c * q1 - s * q2, t2 = s * q1 + c * q2; q1 = t1; q2 = t2;\n"
        "        }\n"
        "    }\n"
        "    if (m00 <= m11 && m00 <= m22) { vmin_out = q0; return m00; }\n"
        "    if (m11 <= m22) { vmin_out = q1; return m11; }\n"
        "    vmin_out = q2; return m22;\n"
        "}\n"
        "\n"
        "static inline bool fh_chol_m4(float h00, float h10, float h11, float h20, float h21,\n"
        "                              float h22, float h30, float h31, float h32, float h33,\n"
        "                              float4 g, thread float4 &step_out) {\n"
        "    float4 D = rsqrt(fmax(fabs(float4(h00, h11, h22, h33)), float4(1e-12f)));\n"
        "    float s00 = h00 * D.x * D.x;\n"
        "    float s10 = h10 * D.y * D.x, s11 = h11 * D.y * D.y;\n"
        "    float s20 = h20 * D.z * D.x, s21 = h21 * D.z * D.y, s22 = h22 * D.z * D.z;\n"
        "    float s30 = h30 * D.w * D.x, s31 = h31 * D.w * D.y, s32 = h32 * D.w * D.z, s33 = h33 * D.w * D.w;\n"
        "    float l00 = 0.0f, l10 = 0.0f, l11 = 0.0f, l20 = 0.0f, l21 = 0.0f, l22 = 0.0f;\n"
        "    float l30 = 0.0f, l31 = 0.0f, l32 = 0.0f, l33 = 0.0f;\n"
        "    float shift = 0.0f;\n"
        "    bool ok = false;\n"
        "    for (int att = 0; att < 16; att++) {\n"
        "        float d0 = s00 + shift;\n"
        "        if (d0 > 1e-10f && isfinite(d0)) {\n"
        "            l00 = sqrt(d0); l10 = s10 / l00;\n"
        "            float d1 = s11 + shift - l10 * l10;\n"
        "            if (d1 > 1e-10f && isfinite(d1)) {\n"
        "                l11 = sqrt(d1); l20 = s20 / l00; l21 = (s21 - l20 * l10) / l11;\n"
        "                float d2 = s22 + shift - l20 * l20 - l21 * l21;\n"
        "                if (d2 > 1e-10f && isfinite(d2)) {\n"
        "                    l22 = sqrt(d2); l30 = s30 / l00;\n"
        "                    l31 = (s31 - l30 * l10) / l11;\n"
        "                    l32 = (s32 - l30 * l20 - l31 * l21) / l22;\n"
        "                    float d3 = s33 + shift - l30 * l30 - l31 * l31 - l32 * l32;\n"
        "                    if (d3 > 1e-10f && isfinite(d3)) { l33 = sqrt(d3); ok = true; break; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        shift = (shift == 0.0f) ? 1e-6f : shift * 8.0f;\n"
        "    }\n"
        "    if (!ok) return false;\n"
        "    float4 gd = -g * D;\n"
        "    float y0 = gd.x / l00;\n"
        "    float y1 = (gd.y - l10 * y0) / l11;\n"
        "    float y2 = (gd.z - l20 * y0 - l21 * y1) / l22;\n"
        "    float y3 = (gd.w - l30 * y0 - l31 * y1 - l32 * y2) / l33;\n"
        "    float z3 = y3 / l33;\n"
        "    float z2 = (y2 - l32 * z3) / l22;\n"
        "    float z1 = (y1 - l21 * z2 - l31 * z3) / l11;\n"
        "    float z0 = (y0 - l10 * z1 - l20 * z2 - l30 * z3) / l00;\n"
        "    step_out = float4(z0, z1, z2, z3) * D;\n"
        "    return isfinite(step_out.x) && isfinite(step_out.y) && isfinite(step_out.z) && isfinite(step_out.w);\n"
        "}\n"
        "\n"
        "kernel void k_flory_m4(device const float *phi_in [[buffer(0)]],\n"
        "                       device const float *nch_in [[buffer(1)]],\n"
        "                       device const float *chi_in [[buffer(2)]],\n"
        "                       device float *thermo_out [[buffer(3)]],\n"
        "                       device float *mu_out [[buffer(4)]],\n"
        "                       device float *phi_a_out [[buffer(5)]],\n"
        "                       device float *phi_b_out [[buffer(6)]],\n"
        "                       device float *hess_out [[buffer(7)]],\n"
        "                       device PlStat *st [[buffer(8)]],\n"
        "                       constant PlFloryP &p [[buffer(9)]],\n"
        "                       uint tid [[thread_index_in_threadgroup]],\n"
        "                       uint gid [[threadgroup_position_in_grid]],\n"
        "                       uint tpg [[threads_per_threadgroup]]) {\n"
        "    uint b = p.b0 + gid * tpg + tid;\n"
        "    bool active = (b < p.b1);\n"
        "    uint lerr = 0u;\n"
        "    float l_f2 = 0.0f, l_lmin = 0.0f;\n"
        "    uint l_c2 = 0u, l_cs = 0u;\n"
        "    if (active) {\n"
        "        device const float *pf = phi_in + b * 4u;\n"
        "        device const float *nf = nch_in + b * 4u;\n"
        "        device const float *cf = chi_in + b * 16u;\n"
        "        float4 phi0 = float4(pf[0], pf[1], pf[2], pf[3]);\n"
        "        float4 nch  = float4(nf[0], nf[1], nf[2], nf[3]);\n"
        "        float4 c0 = float4(cf[0], cf[1], cf[2], cf[3]);\n"
        "        float4 c1 = float4(cf[4], cf[5], cf[6], cf[7]);\n"
        "        float4 c2 = float4(cf[8], cf[9], cf[10], cf[11]);\n"
        "        float4 c3 = float4(cf[12], cf[13], cf[14], cf[15]);\n"
        "        bool nf_bad = any(!isfinite(phi0)) || any(!isfinite(nch)) ||\n"
        "                      any(!isfinite(c0)) || any(!isfinite(c1)) || any(!isfinite(c2)) || any(!isfinite(c3));\n"
        "        if (nf_bad) lerr |= PL_ST_NONFINITE;\n"
        "        else if (!pl_pos_ok(phi0.x) || !pl_pos_ok(phi0.y) || !pl_pos_ok(phi0.z) || !pl_pos_ok(phi0.w) ||\n"
        "                 !pl_pos_ok(nch.x) || !pl_pos_ok(nch.y) || !pl_pos_ok(nch.z) || !pl_pos_ok(nch.w)) lerr |= PL_ST_RANGE;\n"
        "        if (lerr == 0u) {\n"
        "            float psum = phi0.x + phi0.y + phi0.z + phi0.w;\n"
        "            if (fabs(psum - 1.0f) > 1e-2f) lerr |= PL_ST_RANGE;\n"
        "            else {\n"
        "                phi0 /= psum;\n"
        "                if (any(phi0 < PL_FLT_MIN) || fabs(c0.x) > 1e-4f || fabs(c1.y) > 1e-4f ||\n"
        "                    fabs(c2.z) > 1e-4f || fabs(c3.w) > 1e-4f ||\n"
        "                    fabs(c0.y - c1.x) > 1e-4f * (1.0f + fabs(c0.y)) ||\n"
        "                    fabs(c0.z - c2.x) > 1e-4f * (1.0f + fabs(c0.z)) ||\n"
        "                    fabs(c0.w - c3.x) > 1e-4f * (1.0f + fabs(c0.w)) ||\n"
        "                    fabs(c1.z - c2.y) > 1e-4f * (1.0f + fabs(c1.z)) ||\n"
        "                    fabs(c1.w - c3.y) > 1e-4f * (1.0f + fabs(c1.w)) ||\n"
        "                    fabs(c2.w - c3.z) > 1e-4f * (1.0f + fabs(c2.w))) lerr |= PL_ST_RANGE;\n"
        "                else {\n"
        "                    float a01 = 0.5f * (c0.y + c1.x), a02 = 0.5f * (c0.z + c2.x), a03 = 0.5f * (c0.w + c3.x);\n"
        "                    float a12 = 0.5f * (c1.z + c2.y), a13 = 0.5f * (c1.w + c3.y), a23 = 0.5f * (c2.w + c3.z);\n"
        "                    c0 = float4(c0.x, a01, a02, a03); c1 = float4(a01, c1.y, a12, a13);\n"
        "                    c2 = float4(a02, a12, c2.z, a23); c3 = float4(a03, a13, a23, c3.w);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (lerr == 0u) {\n"
        "            float4 inv_n = 1.0f / nch;\n"
        "            float f1 = 0.0f, pi_osm = 0.0f; float4 mu1;\n"
        "            fh_eval_m4(phi0, inv_n, c0, c1, c2, c3, f1, mu1, pi_osm);\n"
        "            if (!isfinite(f1) || !isfinite(pi_osm) || any(!isfinite(mu1))) lerr |= PL_ST_NONFINITE;\n"
        "            float inv_nm = 1.0f / (nch.w * phi0.w);\n"
        "            float r00 = 1.0f / (nch.x * phi0.x) + inv_nm + c0.x - 2.0f * c0.w;\n"
        "            float r11 = 1.0f / (nch.y * phi0.y) + inv_nm + c1.y - 2.0f * c1.w;\n"
        "            float r22 = 1.0f / (nch.z * phi0.z) + inv_nm + c2.z - 2.0f * c2.w;\n"
        "            float r01 = inv_nm + c0.y - c0.w - c1.w;\n"
        "            float r02 = inv_nm + c0.z - c0.w - c2.w;\n"
        "            float r12 = inv_nm + c1.z - c1.w - c2.w;\n"
        "            if (!isfinite(r00) || !isfinite(r11) || !isfinite(r22) || !isfinite(r01) || !isfinite(r02) || !isfinite(r12))\n"
        "                lerr |= PL_ST_NONFINITE;\n"
        "            if ((p.mask & 4u) != 0u) {\n"
        "                device float *ho = hess_out + b * 9u;\n"
        "                ho[0] = r00; ho[1] = r01; ho[2] = r02;\n"
        "                ho[3] = r01; ho[4] = r11; ho[5] = r12;\n"
        "                ho[6] = r02; ho[7] = r12; ho[8] = r22;\n"
        "            }\n"
        "            if (lerr == 0u) {\n"
        "                device float *mo = mu_out + b * 4u;\n"
        "                mo[0] = mu1.x; mo[1] = mu1.y; mo[2] = mu1.z; mo[3] = mu1.w;\n"
        "                float3 vmin;\n"
        "                float lmin = fh_sym3_min_eig(r00, r11, r22, r01, r02, r12, vmin);\n"
        "                if (!isfinite(lmin)) lerr |= PL_ST_NONFINITE;\n"
        "                if (lerr == 0u) {\n"
        "                    float4 vf = float4(vmin.x, vmin.y, vmin.z, -(vmin.x + vmin.y + vmin.z));\n"
        "                    float vmx = fmax(fmax(fabs(vf.x), fabs(vf.y)), fmax(fabs(vf.z), fabs(vf.w)));\n"
        "                    if (vmx > 0.0f) vf /= vmx;\n"
        "                    float dmax = 1e30f;\n"
        "                    if (fabs(vf.x) > 1e-8f) dmax = fmin(dmax, phi0.x / fabs(vf.x));\n"
        "                    if (fabs(vf.y) > 1e-8f) dmax = fmin(dmax, phi0.y / fabs(vf.y));\n"
        "                    if (fabs(vf.z) > 1e-8f) dmax = fmin(dmax, phi0.z / fabs(vf.z));\n"
        "                    if (fabs(vf.w) > 1e-8f) dmax = fmin(dmax, phi0.w / fabs(vf.w));\n"
        "                    float best_f2 = f1; float4 best_x = 0.5f * phi0; bool have_cand = false;\n"
        "                    for (int ci = 0; ci < 2; ci++) {\n"
        "                        float del = ((ci == 0) ? 0.45f : 0.90f) * dmax;\n"
        "                        float4 xv = 0.5f * (phi0 + del * vf);\n"
        "                        if (all(xv > 1e-6f * phi0) && all((phi0 - xv) > 1e-6f * phi0)) {\n"
        "                            float th = xv.x + xv.y + xv.z + xv.w;\n"
        "                            if (th > 1e-5f && th < 1.0f - 1e-5f) {\n"
        "                                float fa, fb, pia, pib; float4 mua, mub;\n"
        "                                fh_eval_m4(xv / th, inv_n, c0, c1, c2, c3, fa, mua, pia);\n"
        "                                fh_eval_m4((phi0 - xv) / (1.0f - th), inv_n, c0, c1, c2, c3, fb, mub, pib);\n"
        "                                float f2 = th * fa + (1.0f - th) * fb;\n"
        "                                if (isfinite(f2) && (!have_cand || f2 < best_f2)) { best_f2 = f2; best_x = xv; have_cand = true; }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    for (int sp = 0; sp < 4; sp++) {\n"
        "                        float4 wt = float4((sp == 0) ? 0.90f : 0.10f, (sp == 1) ? 0.90f : 0.10f,\n"
        "                                           (sp == 2) ? 0.90f : 0.10f, (sp == 3) ? 0.90f : 0.10f);\n"
        "                        float4 xv = phi0 * wt;\n"
        "                        float th = xv.x + xv.y + xv.z + xv.w;\n"
        "                        if (th > 1e-5f && th < 1.0f - 1e-5f) {\n"
        "                            float fa, fb, pia, pib; float4 mua, mub;\n"
        "                            fh_eval_m4(xv / th, inv_n, c0, c1, c2, c3, fa, mua, pia);\n"
        "                            fh_eval_m4((phi0 - xv) / (1.0f - th), inv_n, c0, c1, c2, c3, fb, mub, pib);\n"
        "                            float f2 = th * fa + (1.0f - th) * fb;\n"
        "                            if (isfinite(f2) && f2 < best_f2) { best_f2 = f2; best_x = xv; have_cand = true; }\n"
        "                        }\n"
        "                    }\n"
        "                    bool is_2ph = false; float res_f2 = f1, res_th = 0.5f;\n"
        "                    float4 pa_r = phi0, pb_r = phi0;\n"
        "                    if (have_cand && (lmin < 1e-5f || best_f2 < f1 - 1e-7f)) {\n"
        "                        float4 xa = best_x, xb = phi0 - best_x;\n"
        "                        float4 xs = select(-xb, xa, xa <= xb);\n"
        "                        float th = xa.x + xa.y + xa.z + xa.w;\n"
        "                        float fa = 0.0f, fb = 0.0f, pia = 0.0f, pib = 0.0f, cur_f2 = f1;\n"
        "                        float4 pa = phi0, pb = phi0, mua = float4(0.0f), mub = float4(0.0f);\n"
        "                        if (th > 1e-6f && th < 1.0f - 1e-6f) {\n"
        "                            pa = xa / th; pb = xb / (1.0f - th);\n"
        "                            fh_eval_m4(pa, inv_n, c0, c1, c2, c3, fa, mua, pia);\n"
        "                            fh_eval_m4(pb, inv_n, c0, c1, c2, c3, fb, mub, pib);\n"
        "                            cur_f2 = th * fa + (1.0f - th) * fb;\n"
        "                        }\n"
        "                        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "                            if (!(th > 1e-6f && th < 1.0f - 1e-6f)) break;\n"
        "                            float4 g = mua - mub;\n"
        "                            float gmx = fmax(fmax(fabs(g.x), fabs(g.y)), fmax(fabs(g.z), fabs(g.w)));\n"
        "                            if (gmx <= p.tol && fabs(pia - pib) <= p.tol) break;\n"
        "                            float s1 = 1.0f / th, s2 = 1.0f / (1.0f - th);\n"
        "                            float4 Fpa = inv_n + float4(dot(c0, pa), dot(c1, pa), dot(c2, pa), dot(c3, pa));\n"
        "                            float4 Fpb = inv_n + float4(dot(c0, pb), dot(c1, pb), dot(c2, pb), dot(c3, pb));\n"
        "                            float pFa = dot(pa, Fpa), pFb = dot(pb, Fpb);\n"
        "                            float4 da = inv_n / pa, db = inv_n / pb;\n"
        "                            float h00 = s1 * (da.x + c0.x - 2.0f * Fpa.x + pFa) + s2 * (db.x + c0.x - 2.0f * Fpb.x + pFb);\n"
        "                            float h11 = s1 * (da.y + c1.y - 2.0f * Fpa.y + pFa) + s2 * (db.y + c1.y - 2.0f * Fpb.y + pFb);\n"
        "                            float h22 = s1 * (da.z + c2.z - 2.0f * Fpa.z + pFa) + s2 * (db.z + c2.z - 2.0f * Fpb.z + pFb);\n"
        "                            float h33 = s1 * (da.w + c3.w - 2.0f * Fpa.w + pFa) + s2 * (db.w + c3.w - 2.0f * Fpb.w + pFb);\n"
        "                            float h10 = s1 * (c1.x - Fpa.y - Fpa.x + pFa) + s2 * (c1.x - Fpb.y - Fpb.x + pFb);\n"
        "                            float h20 = s1 * (c2.x - Fpa.z - Fpa.x + pFa) + s2 * (c2.x - Fpb.z - Fpb.x + pFb);\n"
        "                            float h21 = s1 * (c2.y - Fpa.z - Fpa.y + pFa) + s2 * (c2.y - Fpb.z - Fpb.y + pFb);\n"
        "                            float h30 = s1 * (c3.x - Fpa.w - Fpa.x + pFa) + s2 * (c3.x - Fpb.w - Fpb.x + pFb);\n"
        "                            float h31 = s1 * (c3.y - Fpa.w - Fpa.y + pFa) + s2 * (c3.y - Fpb.w - Fpb.y + pFb);\n"
        "                            float h32 = s1 * (c3.z - Fpa.w - Fpa.z + pFa) + s2 * (c3.z - Fpb.w - Fpb.z + pFb);\n"
        "                            float4 stp;\n"
        "                            if (!fh_chol_m4(h00, h10, h11, h20, h21, h22, h30, h31, h32, h33, g, stp)) {\n"
        "                                stp = -g / fmax(fabs(float4(h00, h11, h22, h33)), float4(1.0f));\n"
        "                            }\n"
        "                            float dd = dot(g, stp);\n"
        "                            if (!(dd < 0.0f)) break;\n"
        "                            float4 c_xa = select(phi0 + xs, xs, xs >= 0.0f);\n"
        "                            float4 c_xb = select(-xs, phi0 - xs, xs >= 0.0f);\n"
        "                            float amax = 1.0f;\n"
        "                            if (stp.x < 0.0f) amax = fmin(amax, -0.95f * c_xa.x / stp.x); else if (stp.x > 0.0f) amax = fmin(amax, 0.95f * c_xb.x / stp.x);\n"
        "                            if (stp.y < 0.0f) amax = fmin(amax, -0.95f * c_xa.y / stp.y); else if (stp.y > 0.0f) amax = fmin(amax, 0.95f * c_xb.y / stp.y);\n"
        "                            if (stp.z < 0.0f) amax = fmin(amax, -0.95f * c_xa.z / stp.z); else if (stp.z > 0.0f) amax = fmin(amax, 0.95f * c_xb.z / stp.z);\n"
        "                            if (stp.w < 0.0f) amax = fmin(amax, -0.95f * c_xa.w / stp.w); else if (stp.w > 0.0f) amax = fmin(amax, 0.95f * c_xb.w / stp.w);\n"
        "                            float alpha = amax; bool acc = false;\n"
        "                            for (int ls = 0; ls < 24; ls++) {\n"
        "                                float4 del = alpha * stp;\n"
        "                                float4 xan = select(phi0 - ((-xs) - del), xs + del, xs >= 0.0f);\n"
        "                                float4 xbn = select((-xs) - del, phi0 - (xs + del), xs >= 0.0f);\n"
        "                                if (all(xan > 1e-14f * phi0) && all(xbn > 1e-14f * phi0)) {\n"
        "                                    float thn = xan.x + xan.y + xan.z + xan.w;\n"
        "                                    if (thn > 1e-6f && thn < 1.0f - 1e-6f) {\n"
        "                                        float4 pan = xan / thn, pbn = xbn / (1.0f - thn);\n"
        "                                        float fan, fbn, pian, pibn; float4 muan, mubn;\n"
        "                                        fh_eval_m4(pan, inv_n, c0, c1, c2, c3, fan, muan, pian);\n"
        "                                        fh_eval_m4(pbn, inv_n, c0, c1, c2, c3, fbn, mubn, pibn);\n"
        "                                        float fn = thn * fan + (1.0f - thn) * fbn;\n"
        "                                        if (isfinite(fn) && fn <= cur_f2 + 1e-4f * alpha * dd + 1e-7f * fabs(cur_f2)) {\n"
        "                                            xs = select(-xbn, xan, xan <= xbn);\n"
        "                                            pa = pan; pb = pbn; mua = muan; mub = mubn;\n"
        "                                            th = thn; pia = pian; pib = pibn; cur_f2 = fn; acc = true; break;\n"
        "                                        }\n"
        "                                    }\n"
        "                                }\n"
        "                                alpha *= 0.5f;\n"
        "                            }\n"
        "                            if (!acc) break;\n"
        "                        }\n"
        "                        if (th > 1e-5f && th < 1.0f - 1e-5f && cur_f2 < f1 - 1e-7f) {\n"
        "                            float4 c_xa = select(phi0 + xs, xs, xs >= 0.0f);\n"
        "                            float4 c_xb = select(-xs, phi0 - xs, xs >= 0.0f);\n"
        "                            pa = c_xa / th; pb = c_xb / (1.0f - th);\n"
        "                            float4 df = fabs(pa - pb);\n"
        "                            float sep = fmax(fmax(df.x, df.y), fmax(df.z, df.w));\n"
        "                            if (sep > 1e-4f) {\n"
        "                                if (pa.x > pb.x) { float4 t = pa; pa = pb; pb = t; th = 1.0f - th; }\n"
        "                                is_2ph = true; res_f2 = cur_f2; res_th = th; pa_r = pa; pb_r = pb;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    device float *to = thermo_out + b * 6u;\n"
        "                    to[0] = f1; to[1] = pi_osm; to[2] = lmin; to[3] = res_f2; to[4] = res_th; to[5] = is_2ph ? 1.0f : 0.0f;\n"
        "                    for (uint k = 0u; k < 6u; k++) if (!isfinite(to[k])) lerr |= PL_ST_NONFINITE;\n"
        "                    if ((p.mask & 1u) != 0u) {\n"
        "                        device float *ao = phi_a_out + b * 4u;\n"
        "                        ao[0] = pa_r.x; ao[1] = pa_r.y; ao[2] = pa_r.z; ao[3] = pa_r.w;\n"
        "                        if (any(!isfinite(pa_r))) lerr |= PL_ST_NONFINITE;\n"
        "                    }\n"
        "                    if ((p.mask & 2u) != 0u) {\n"
        "                        device float *bo = phi_b_out + b * 4u;\n"
        "                        bo[0] = pb_r.x; bo[1] = pb_r.y; bo[2] = pb_r.z; bo[3] = pb_r.w;\n"
        "                        if (any(!isfinite(pb_r))) lerr |= PL_ST_NONFINITE;\n"
        "                    }\n"
        "                    if (lerr == 0u) {\n"
        "                        l_f2 = res_f2; l_lmin = lmin;\n"
        "                        if (is_2ph) l_c2 = 1u;\n"
        "                        if (lmin < 0.0f) l_cs = 1u;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lerr != 0u) pl_set_flag(st, lerr);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float sf = simd_sum(l_f2), sl = simd_sum(l_lmin);\n"
        "        uint sc2 = simd_sum(l_c2), scs = simd_sum(l_cs);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            if (sf != 0.0f) pl_atomic_add_f(&st->total_u, sf);\n"
        "            if (sl != 0.0f) pl_atomic_add_f(&st->aux_u, sl);\n"
        "            if (sc2 != 0u) atomic_fetch_add_explicit(&st->counts[0], sc2, memory_order_relaxed);\n"
        "            if (scs != 0u) atomic_fetch_add_explicit(&st->counts[1], scs, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flory_sram(device const float *phi_in [[buffer(0)]],\n"
        "                         device const float *nch_in [[buffer(1)]],\n"
        "                         device const float *chi_in [[buffer(2)]],\n"
        "                         device float *thermo_out [[buffer(3)]],\n"
        "                         device float *mu_out [[buffer(4)]],\n"
        "                         device float *phi_a_out [[buffer(5)]],\n"
        "                         device float *phi_b_out [[buffer(6)]],\n"
        "                         device float *hess_out [[buffer(7)]],\n"
        "                         device PlStat *st [[buffer(8)]],\n"
        "                         constant PlFloryP &p [[buffer(9)]],\n"
        "                         threadgroup float *sm [[threadgroup(0)]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint gid [[threadgroup_position_in_grid]],\n"
        "                         uint tpg [[threads_per_threadgroup]]) {\n"
        "    uint b = p.b0 + gid * tpg + tid;\n"
        "    bool active = (b < p.b1);\n"
        "    uint m = p.n_comp;\n"
        "    uint d = m - 1u;\n"
        "    threadgroup float *base = sm + tid * p.stride_sm;\n"
        "    threadgroup float *phi0 = base;\n"
        "    threadgroup float *nch  = base + 1u * m;\n"
        "    threadgroup float *x    = base + 2u * m;\n"
        "    threadgroup float *pa   = base + 3u * m;\n"
        "    threadgroup float *pb   = base + 4u * m;\n"
        "    threadgroup float *mua  = base + 5u * m;\n"
        "    threadgroup float *mub  = base + 6u * m;\n"
        "    threadgroup float *H    = base + 7u * m;\n"
        "    threadgroup float *VL   = H + m * m;\n"
        "    bool use_chi_sm = (m <= 6u);\n"
        "    threadgroup float *ch_sm = VL + m * m;\n"
        "\n"
        "    uint lerr = 0u;\n"
        "    float l_f2 = 0.0f, l_lmin = 0.0f;\n"
        "    uint l_c2 = 0u, l_cs = 0u;\n"
        "    if (active) {\n"
        "        device const float *pf = phi_in + b * m;\n"
        "        device const float *nf = nch_in + b * m;\n"
        "        device const float *cf = chi_in + b * m * m;\n"
        "        float psum = 0.0f;\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float pv = pf[i], nv = nf[i];\n"
        "            if (!isfinite(pv) || !isfinite(nv)) lerr |= PL_ST_NONFINITE;\n"
        "            else if (!pl_pos_ok(pv) || !pl_pos_ok(nv)) lerr |= PL_ST_RANGE;\n"
        "            phi0[i] = pv; nch[i] = nv; psum += pv;\n"
        "        }\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            for (uint j = 0u; j < m; j++) {\n"
        "                float cv = cf[i * m + j];\n"
        "                if (!isfinite(cv)) lerr |= PL_ST_NONFINITE;\n"
        "                if (use_chi_sm) ch_sm[i * m + j] = cv;\n"
        "            }\n"
        "        }\n"
        "        if (lerr == 0u) {\n"
        "            if (fabs(psum - 1.0f) > 1e-2f) lerr |= PL_ST_RANGE;\n"
        "            else {\n"
        "                for (uint i = 0u; i < m; i++) {\n"
        "                    phi0[i] /= psum;\n"
        "                    if (!(phi0[i] >= PL_FLT_MIN)) lerr |= PL_ST_RANGE;\n"
        "                    float cii = use_chi_sm ? ch_sm[i * m + i] : cf[i * m + i];\n"
        "                    if (fabs(cii) > 1e-4f) lerr |= PL_ST_RANGE;\n"
        "                    for (uint j = i + 1u; j < m; j++) {\n"
        "                        float cij = use_chi_sm ? ch_sm[i * m + j] : cf[i * m + j];\n"
        "                        float cji = use_chi_sm ? ch_sm[j * m + i] : cf[j * m + i];\n"
        "                        if (fabs(cij - cji) > 1e-4f * (1.0f + fabs(cij))) lerr |= PL_ST_RANGE;\n"
        "                        if (use_chi_sm) { float avg = 0.5f * (cij + cji); ch_sm[i * m + j] = avg; ch_sm[j * m + i] = avg; }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (lerr == 0u) {\n"
        "            float f1 = 0.0f, pi_osm = 0.0f;\n"
        "            fh_eval_tg(m, phi0, nch, cf, ch_sm, use_chi_sm, f1, mua, pi_osm);\n"
        "            if (!isfinite(f1) || !isfinite(pi_osm)) lerr |= PL_ST_NONFINITE;\n"
        "            float inv_nm = 1.0f / (nch[d] * phi0[d]);\n"
        "            for (uint i = 0u; i < d; i++) {\n"
        "                float cid = use_chi_sm ? ch_sm[i * m + d] : 0.5f * (cf[i * m + d] + cf[d * m + i]);\n"
        "                for (uint j = 0u; j < d; j++) {\n"
        "                    float cij = use_chi_sm ? ch_sm[i * m + j] : 0.5f * (cf[i * m + j] + cf[j * m + i]);\n"
        "                    float cjd = use_chi_sm ? ch_sm[j * m + d] : 0.5f * (cf[j * m + d] + cf[d * m + j]);\n"
        "                    float hij = ((i == j) ? (1.0f / (nch[i] * phi0[i])) : 0.0f) +\n"
        "                                inv_nm + cij - cid - cjd;\n"
        "                    H[i * d + j] = hij;\n"
        "                    if (!isfinite(hij)) lerr |= PL_ST_NONFINITE;\n"
        "                    if ((p.mask & 4u) != 0u) {\n"
        "                        hess_out[b * d * d + i * d + j] = hij;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (lerr == 0u) {\n"
        "                // Save mu1 to device immediately so mua/mub can be reused\n"
        "                for (uint i = 0u; i < m; i++) {\n"
        "                    mu_out[b * m + i] = mua[i];\n"
        "                    if (!isfinite(mua[i])) lerr |= PL_ST_NONFINITE;\n"
        "                }\n"
        "                float lmin = fh_jacobi_tg(d, H, VL, mub);\n"
        "                if (!isfinite(lmin)) lerr |= PL_ST_NONFINITE;\n"
        "                if (lerr == 0u) {\n"
        "                    // Copy eigenvector to H[0..m-1] (H is dead during init)\n"
        "                    float vs = 0.0f, vmx = 0.0f;\n"
        "                    for (uint i = 0u; i < d; i++) { H[i] = mub[i]; vs += mub[i]; }\n"
        "                    H[d] = -vs;\n"
        "                    for (uint i = 0u; i < m; i++) vmx = fmax(vmx, fabs(H[i]));\n"
        "                    if (vmx > 0.0f) for (uint i = 0u; i < m; i++) H[i] /= vmx;\n"
        "\n"
        "                    // Candidate initialization stored directly in x[]\n"
        "                    float best_f2 = f1;\n"
        "                    bool have_cand = false;\n"
        "                    float dmax = 1e30f;\n"
        "                    for (uint i = 0u; i < m; i++) {\n"
        "                        float av = fabs(H[i]);\n"
        "                        if (av > 1e-8f) dmax = fmin(dmax, phi0[i] / av);\n"
        "                    }\n"
        "                    for (int ci = 0; ci < 2; ci++) {\n"
        "                        float del = ((ci == 0) ? 0.45f : 0.90f) * dmax;\n"
        "                        float th = 0.0f;\n"
        "                        bool ok = true;\n"
        "                        for (uint i = 0u; i < m; i++) {\n"
        "                            float v = 0.5f * (phi0[i] + del * H[i]);\n"
        "                            if (!(v > 1e-6f * phi0[i] && (phi0[i] - v) > 1e-6f * phi0[i])) { ok = false; break; }\n"
        "                            pa[i] = v; th += v;\n"
        "                        }\n"
        "                        if (ok && th > 1e-5f && th < 1.0f - 1e-5f) {\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                float xv = pa[i];\n"
        "                                pa[i] = xv / th; pb[i] = (phi0[i] - xv) / (1.0f - th);\n"
        "                            }\n"
        "                            float fa = 0.0f, fb = 0.0f, pia = 0.0f, pib = 0.0f;\n"
        "                            fh_eval_tg(m, pa, nch, cf, ch_sm, use_chi_sm, fa, mua, pia);\n"
        "                            fh_eval_tg(m, pb, nch, cf, ch_sm, use_chi_sm, fb, mub, pib);\n"
        "                            float f2 = th * fa + (1.0f - th) * fb;\n"
        "                            if (isfinite(f2) && (!have_cand || f2 < best_f2)) {\n"
        "                                best_f2 = f2;\n"
        "                                for (uint i = 0u; i < m; i++) x[i] = pa[i] * th;\n"
        "                                have_cand = true;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    for (uint sp = 0u; sp < m; sp++) {\n"
        "                        float th = 0.0f;\n"
        "                        for (uint i = 0u; i < m; i++) { pa[i] = phi0[i] * ((i == sp) ? 0.90f : 0.10f); th += pa[i]; }\n"
        "                        if (th > 1e-5f && th < 1.0f - 1e-5f) {\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                float xv = pa[i];\n"
        "                                pa[i] = xv / th; pb[i] = (phi0[i] - xv) / (1.0f - th);\n"
        "                            }\n"
        "                            float fa = 0.0f, fb = 0.0f, pia = 0.0f, pib = 0.0f;\n"
        "                            fh_eval_tg(m, pa, nch, cf, ch_sm, use_chi_sm, fa, mua, pia);\n"
        "                            fh_eval_tg(m, pb, nch, cf, ch_sm, use_chi_sm, fb, mub, pib);\n"
        "                            float f2 = th * fa + (1.0f - th) * fb;\n"
        "                            if (isfinite(f2) && f2 < best_f2) {\n"
        "                                best_f2 = f2;\n"
        "                                for (uint i = 0u; i < m; i++) x[i] = pa[i] * th;\n"
        "                                have_cand = true;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "\n"
        "                    bool is_2ph = false;\n"
        "                    float res_f2 = f1, res_th = 0.5f;\n"
        "                    for (uint i = 0u; i < m; i++) { pa[i] = phi0[i]; pb[i] = phi0[i]; }\n"
        "                    if (have_cand && (lmin < 1e-5f || best_f2 < f1 - 1e-7f)) {\n"
        "                        // Signed encoding in x[i]: >= 0 stores xa (when xa <= xb), < 0 stores -xb (when xb < xa)\n"
        "                        // -> full 24-bit mantissa precision down to 1e-14*phi0 on BOTH ends of (0, phi0)!\n"
        "                        float cur_f2 = f1, th = 0.0f, fa = 0.0f, fb = 0.0f, pia = 0.0f, pib = 0.0f;\n"
        "                        for (uint i = 0u; i < m; i++) {\n"
        "                            float xa = x[i], xb = phi0[i] - xa;\n"
        "                            x[i] = (xa <= xb) ? xa : -xb;\n"
        "                            th += xa;\n"
        "                        }\n"
        "                        if (th > 1e-6f && th < 1.0f - 1e-6f) {\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                float xa = (x[i] >= 0.0f) ? x[i] : (phi0[i] + x[i]);\n"
        "                                float xb = (x[i] >= 0.0f) ? (phi0[i] - x[i]) : (-x[i]);\n"
        "                                pa[i] = xa / th; pb[i] = xb / (1.0f - th);\n"
        "                            }\n"
        "                            fh_eval_tg(m, pa, nch, cf, ch_sm, use_chi_sm, fa, mua, pia);\n"
        "                            fh_eval_tg(m, pb, nch, cf, ch_sm, use_chi_sm, fb, mub, pib);\n"
        "                            cur_f2 = th * fa + (1.0f - th) * fb;\n"
        "                        }\n"
        "                        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "                            if (!(th > 1e-6f && th < 1.0f - 1e-6f)) break;\n"
        "                            float gmax = 0.0f;\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                mua[i] = mua[i] - mub[i]; // mua now holds g\n"
        "                                gmax = fmax(gmax, fabs(mua[i]));\n"
        "                            }\n"
        "                            if (gmax <= p.tol && fabs(pia - pib) <= p.tol) break;\n"
        "                            for (uint i = 0u; i < m * m; i++) H[i] = 0.0f;\n"
        "                            fh_add_M_tg(m, pa, nch, cf, ch_sm, use_chi_sm, 1.0f / th, H, VL);\n"
        "                            fh_add_M_tg(m, pb, nch, cf, ch_sm, use_chi_sm, 1.0f / (1.0f - th), H, VL);\n"
        "                            bool cok = fh_chol_tg(m, H, mua, VL, mub, pa, pb);\n"
        "                            if (!cok) {\n"
        "                                for (uint i = 0u; i < m; i++) mub[i] = -mua[i] / fmax(fabs(H[i * m + i]), 1.0f);\n"
        "                            }\n"
        "                            float dd = 0.0f, amax = 1.0f;\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                float si = mub[i];\n"
        "                                H[i] = si; // save step in H[0..m-1]\n"
        "                                dd += mua[i] * si;\n"
        "                                float xa = (x[i] >= 0.0f) ? x[i] : (phi0[i] + x[i]);\n"
        "                                float xb = (x[i] >= 0.0f) ? (phi0[i] - x[i]) : (-x[i]);\n"
        "                                if (si < 0.0f) amax = fmin(amax, -0.95f * xa / si);\n"
        "                                else if (si > 0.0f) amax = fmin(amax, 0.95f * xb / si);\n"
        "                            }\n"
        "                            if (!(dd < 0.0f)) break;\n"
        "                            float alpha = amax;\n"
        "                            bool acc = false;\n"
        "                            for (int ls = 0; ls < 24; ls++) {\n"
        "                                float thn = 0.0f; bool ok = true;\n"
        "                                for (uint i = 0u; i < m; i++) {\n"
        "                                    float del = alpha * H[i];\n"
        "                                    float xa, xb;\n"
        "                                    if (x[i] >= 0.0f) { xa = x[i] + del; xb = phi0[i] - xa; }\n"
        "                                    else { xb = (-x[i]) - del; xa = phi0[i] - xb; }\n"
        "                                    if (!(xa > 1e-14f * phi0[i] && xb > 1e-14f * phi0[i])) { ok = false; break; }\n"
        "                                    pa[i] = xa; pb[i] = xb; thn += xa;\n"
        "                                }\n"
        "                                if (ok && thn > 1e-6f && thn < 1.0f - 1e-6f) {\n"
        "                                    float omt = 1.0f - thn;\n"
        "                                    for (uint i = 0u; i < m; i++) { pa[i] /= thn; pb[i] /= omt; }\n"
        "                                    float fan = 0.0f, fbn = 0.0f, pian = 0.0f, pibn = 0.0f;\n"
        "                                    fh_eval_tg(m, pa, nch, cf, ch_sm, use_chi_sm, fan, mua, pian);\n"
        "                                    fh_eval_tg(m, pb, nch, cf, ch_sm, use_chi_sm, fbn, mub, pibn);\n"
        "                                    float fn = thn * fan + omt * fbn;\n"
        "                                    if (isfinite(fn) && fn <= cur_f2 + 1e-4f * alpha * dd + 1e-7f * fabs(cur_f2)) {\n"
        "                                        for (uint i = 0u; i < m; i++) {\n"
        "                                            float del = alpha * H[i];\n"
        "                                            float xa, xb;\n"
        "                                            if (x[i] >= 0.0f) { xa = x[i] + del; xb = phi0[i] - xa; }\n"
        "                                            else { xb = (-x[i]) - del; xa = phi0[i] - xb; }\n"
        "                                            x[i] = (xa <= xb) ? xa : -xb;\n"
        "                                        }\n"
        "                                        th = thn; pia = pian; pib = pibn;\n"
        "                                        cur_f2 = fn; acc = true; break;\n"
        "                                    }\n"
        "                                }\n"
        "                                alpha *= 0.5f;\n"
        "                            }\n"
        "                            if (!acc) break;\n"
        "                        }\n"
        "                        if (th > 1e-5f && th < 1.0f - 1e-5f && cur_f2 < f1 - 1e-7f) {\n"
        "                            float sep = 0.0f;\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                float xa = (x[i] >= 0.0f) ? x[i] : (phi0[i] + x[i]);\n"
        "                                float xb = (x[i] >= 0.0f) ? (phi0[i] - x[i]) : (-x[i]);\n"
        "                                pa[i] = xa / th; pb[i] = xb / (1.0f - th);\n"
        "                                sep = fmax(sep, fabs(pa[i] - pb[i]));\n"
        "                            }\n"
        "                            if (sep > 1e-4f) {\n"
        "                                if (pa[0] > pb[0]) {\n"
        "                                    for (uint i = 0u; i < m; i++) { float t = pa[i]; pa[i] = pb[i]; pb[i] = t; }\n"
        "                                    th = 1.0f - th;\n"
        "                                }\n"
        "                                is_2ph = true; res_f2 = cur_f2; res_th = th;\n"
        "                            } else {\n"
        "                                for (uint i = 0u; i < m; i++) { pa[i] = phi0[i]; pb[i] = phi0[i]; }\n"
        "                            }\n"
        "                        } else {\n"
        "                            for (uint i = 0u; i < m; i++) { pa[i] = phi0[i]; pb[i] = phi0[i]; }\n"
        "                        }\n"
        "                    }\n"
        "                    device float *to = thermo_out + b * 6u;\n"
        "                    to[0] = f1; to[1] = pi_osm; to[2] = lmin;\n"
        "                    to[3] = res_f2; to[4] = res_th; to[5] = is_2ph ? 1.0f : 0.0f;\n"
        "                    for (uint k = 0u; k < 6u; k++) if (!isfinite(to[k])) lerr |= PL_ST_NONFINITE;\n"
        "                    if ((p.mask & 1u) != 0u) {\n"
        "                        for (uint i = 0u; i < m; i++) {\n"
        "                            phi_a_out[b * m + i] = pa[i];\n"
        "                            if (!isfinite(pa[i])) lerr |= PL_ST_NONFINITE;\n"
        "                        }\n"
        "                    }\n"
        "                    if ((p.mask & 2u) != 0u) {\n"
        "                        for (uint i = 0u; i < m; i++) {\n"
        "                            phi_b_out[b * m + i] = pb[i];\n"
        "                            if (!isfinite(pb[i])) lerr |= PL_ST_NONFINITE;\n"
        "                        }\n"
        "                    }\n"
        "                    if (lerr == 0u) {\n"
        "                        l_f2 = res_f2; l_lmin = lmin;\n"
        "                        if (is_2ph) l_c2 = 1u;\n"
        "                        if (lmin < 0.0f) l_cs = 1u;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lerr != 0u) pl_set_flag(st, lerr);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float sf = simd_sum(l_f2), sl = simd_sum(l_lmin);\n"
        "        uint sc2 = simd_sum(l_c2), scs = simd_sum(l_cs);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            if (sf != 0.0f) pl_atomic_add_f(&st->total_u, sf);\n"
        "            if (sl != 0.0f) pl_atomic_add_f(&st->aux_u, sl);\n"
        "            if (sc2 != 0u) atomic_fetch_add_explicit(&st->counts[0], sc2, memory_order_relaxed);\n"
        "            if (scs != 0u) atomic_fetch_add_explicit(&st->counts[1], scs, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 4: Rheology TG-SRAM Broadcast Kernels\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void k_rheo_val_grid(device const float *omega_in [[buffer(0)]],\n"
        "                            device const float *time_in [[buffer(1)]],\n"
        "                            device PlStat *st [[buffer(2)]],\n"
        "                            constant PlRheoP &p [[buffer(3)]],\n"
        "                            uint idx [[thread_position_in_grid]]) {\n"
        "    if (idx >= p.n_freqs) return;\n"
        "    float om = omega_in[idx], tm = time_in[idx];\n"
        "    if (!isfinite(om) || !isfinite(tm)) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "    else if (!pl_pos_ok(om) || tm < 0.0f) pl_set_flag(st, PL_ST_RANGE);\n"
        "}\n"
        "\n"
        "// 2D Grid: (div_up(n_freqs, 256), s1 - s0, 1), 256 threads/TG\n"
        "// Dynamic TG-SRAM: g_m[n_modes], t_m[n_modes], inv_t_m[n_modes]\n"
        "kernel void k_rheo_eval(device const float *samples_in [[buffer(0)]],\n"
        "                        device const float *omega_in [[buffer(1)]],\n"
        "                        device const float *time_in [[buffer(2)]],\n"
        "                        device float *gp_out [[buffer(3)]],\n"
        "                        device float *gpp_out [[buffer(4)]],\n"
        "                        device float *gt_out [[buffer(5)]],\n"
        "                        device float *eta_star_out [[buffer(6)]],\n"
        "                        device float *props_out [[buffer(7)]],\n"
        "                        device PlStat *st [[buffer(8)]],\n"
        "                        constant PlRheoP &p [[buffer(9)]],\n"
        "                        threadgroup float *sm [[threadgroup(0)]],\n"
        "                        uint tid [[thread_index_in_threadgroup]],\n"
        "                        uint2 gid [[threadgroup_position_in_grid]]) {\n"
        "    uint s = p.s0 + gid.y;\n"
        "    if (s >= p.s1) return;\n"
        "    const uint nm = p.n_modes;\n"
        "    threadgroup float *g_m = sm;\n"
        "    threadgroup float *t_m = g_m + nm;\n"
        "    threadgroup float *it_m = t_m + nm;\n"
        "    threadgroup uint tg_err[1];\n"
        "    threadgroup float s_meta[6]; // {c_cr, inv_tde, g_fast, tau_fast, eta0, je0}\n"
        "    if (tid == 0u) {\n"
        "        uint err = 0u;\n"
        "        device const float *sp = samples_in + s * 8u;\n"
        "        for (uint k = 0u; k < 8u; k++) if (!isfinite(sp[k])) err |= PL_ST_NONFINITE;\n"
        "        int model = 0;\n"
        "        float g0 = 0.0f, tau1 = 0.0f, pa = 0.0f, pb = 0.0f, tfast = 0.0f;\n"
        "        if (err == 0u) {\n"
        "            model = (int)rint(sp[0]);\n"
        "            if (fabs(sp[0] - (float)model) > 1e-5f || model < 0 || model > 2) err |= PL_ST_RANGE;\n"
        "            g0 = sp[1]; tau1 = sp[2]; pa = sp[3]; pb = sp[4]; tfast = sp[5];\n"
        "            if (!pl_pos_ok(g0) || !pl_pos_ok(tau1) || pa < 0.0f || tfast < 0.0f) err |= PL_ST_RANGE;\n"
        "            if (model == 1 && (pb < 0.5f || pb > 0.6f)) err |= PL_ST_RANGE;\n"
        "            if (model == 2 && (pb < 0.0f || pb > 1.0f)) err |= PL_ST_RANGE;\n"
        "        }\n"
        "        s_meta[0] = 0.0f; s_meta[1] = 0.0f; s_meta[2] = 0.0f; s_meta[3] = 0.0f;\n"
        "        s_meta[4] = 0.0f; s_meta[5] = 0.0f;\n"
        "        if (err == 0u) {\n"
        "            float sum_g = 0.0f, sum_gt = 0.0f, sum_gt2 = 0.0f;\n"
        "            if (model == 0) {\n"
        "                for (uint k = 1u; k <= nm; k++) {\n"
        "                    float dk = (float)k;\n"
        "                    float tp = (0.5f * tau1) / (dk * dk);\n"
        "                    if (!pl_pos_ok(tp)) { err |= PL_ST_RANGE; break; }\n"
        "                    g_m[k - 1u] = g0; t_m[k - 1u] = tp; it_m[k - 1u] = 1.0f / tp;\n"
        "                    sum_g += g0; sum_gt += g0 * tp; sum_gt2 += g0 * tp * tp;\n"
        "                }\n"
        "            } else if (model == 1) {\n"
        "                float h_scale = 4.0f * pa;\n"
        "                float exp_h = 2.0f - 3.0f * pb;\n"
        "                float fnm = (float)nm;\n"
        "                float h1 = 1.0f + h_scale * pow(fnm, exp_h);\n"
        "                for (uint k = 1u; k <= nm; k++) {\n"
        "                    float dk = (float)k;\n"
        "                    float hp = 1.0f + h_scale * pow(fnm / dk, exp_h);\n"
        "                    float rate = (dk * dk) * (hp / h1);\n"
        "                    float tp = (0.5f * tau1) / rate;\n"
        "                    if (!pl_pos_ok(tp)) { err |= PL_ST_RANGE; break; }\n"
        "                    g_m[k - 1u] = g0; t_m[k - 1u] = tp; it_m[k - 1u] = 1.0f / tp;\n"
        "                    sum_g += g0; sum_gt += g0 * tp; sum_gt2 += g0 * tp * tp;\n"
        "                }\n"
        "            } else {\n"
        "                float f_clf = 1.0f;\n"
        "                if (pa > 0.0f) {\n"
        "                    if (pa >= 4.0f) {\n"
        "                        float rz = sqrt(pa);\n"
        "                        f_clf = clamp(1.0f - 3.38f / rz + 4.17f / pa - 1.55f / (pa * rz), 0.05f, 1.0f);\n"
        "                    } else { f_clf = 0.05f + 0.10875f * (pa * 0.25f); }\n"
        "                }\n"
        "                float tde = tau1 * f_clf;\n"
        "                if (!pl_pos_ok(tde)) err |= PL_ST_RANGE;\n"
        "                float inv_tde = (err == 0u) ? (1.0f / tde) : 0.0f;\n"
        "                s_meta[0] = pb; s_meta[1] = inv_tde;\n"
        "                const float c8pi2 = 8.0f / (PL_PI * PL_PI);\n"
        "                const float eta_inf = (PL_PI * PL_PI) / 12.0f;\n"
        "                const float a0 = c8pi2, a1 = 1.0f - c8pi2;\n"
        "                float w_acc = 0.0f, eta_acc = 0.0f;\n"
        "                for (uint k = 1u; k <= nm && err == 0u; k++) {\n"
        "                    float wp, tp;\n"
        "                    if (nm == 1u) { wp = 1.0f; tp = eta_inf * tde; }\n"
        "                    else if (k < nm) {\n"
        "                        float mo = (float)(2u * k - 1u);\n"
        "                        float m2 = mo * mo;\n"
        "                        wp = c8pi2 / m2; tp = tde / m2;\n"
        "                        w_acc += wp; eta_acc += wp / m2;\n"
        "                    } else {\n"
        "                        // Cancellation-free positive tail sum for (2j-1)^(-2) and (2j-1)^(-4)\n"
        "                        float s2_t = 0.0f, s4_t = 0.0f;\n"
        "                        for (uint j = nm; j < nm + 32u; j++) {\n"
        "                            float mj = (float)(2u * j - 1u);\n"
        "                            float i2 = 1.0f / (mj * mj);\n"
        "                            s2_t += i2;\n"
        "                            s4_t += i2 * i2;\n"
        "                        }\n"
        "                        float a_end = (float)(2u * (nm + 32u) - 2u);\n"
        "                        s2_t += 1.0f / (2.0f * a_end);\n"
        "                        s4_t += 1.0f / (6.0f * a_end * a_end * a_end);\n"
        "                        wp = fmax(1e-12f, c8pi2 * s2_t);\n"
        "                        float er = fmax(1e-18f, c8pi2 * s4_t);\n"
        "                        tp = tde * (er / wp);\n"
        "                    }\n"
        "                    if (!pl_pos_ok(tp)) { err |= PL_ST_RANGE; break; }\n"
        "                    float gp = g0 * wp;\n"
        "                    g_m[k - 1u] = gp; t_m[k - 1u] = tp; it_m[k - 1u] = 1.0f / tp;\n"
        "                    if (pb == 0.0f) { sum_g += gp; sum_gt += gp * tp; sum_gt2 += gp * tp * tp; }\n"
        "                    else {\n"
        "                        float itv = 1.0f / tp;\n"
        "                        float t0 = 1.0f / (itv + inv_tde), t1 = 1.0f / (itv + 9.0f * inv_tde);\n"
        "                        float w0 = 1.0f - pb, w1 = pb * a0, w2 = pb * a1;\n"
        "                        sum_g += gp;\n"
        "                        sum_gt += gp * (w0 * tp + w1 * t0 + w2 * t1);\n"
        "                        sum_gt2 += gp * (w0 * tp * tp + w1 * t0 * t0 + w2 * t1 * t1);\n"
        "                    }\n"
        "                }\n"
        "                if (err == 0u && tfast > 0.0f && nm >= 2u) {\n"
        "                    float gf = g0 / fmax(pa, 1.0f), tf = 0.5f * tfast;\n"
        "                    if (!pl_pos_ok(tf)) err |= PL_ST_RANGE;\n"
        "                    else {\n"
        "                        s_meta[2] = gf; s_meta[3] = tf;\n"
        "                        sum_g += gf; sum_gt += gf * tf; sum_gt2 += gf * tf * tf;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (err == 0u) {\n"
        "                if (!isfinite(sum_g) || !isfinite(sum_gt) || !isfinite(sum_gt2) || !(sum_gt >= PL_FLT_MIN)) {\n"
        "                    err |= PL_ST_NONFINITE;\n"
        "                } else if (gid.x == 0u && (p.mask & 2u) != 0u) {\n"
        "                    float tef = sum_gt2 / sum_gt;\n"
        "                    float je0 = tef / sum_gt;\n"
        "                    props_out[s * 4u + 0u] = sum_gt;\n"
        "                    props_out[s * 4u + 1u] = je0;\n"
        "                    props_out[s * 4u + 2u] = sum_g;\n"
        "                    props_out[s * 4u + 3u] = tef;\n"
        "                    if (!isfinite(je0) || !isfinite(tef)) err |= PL_ST_NONFINITE;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (err != 0u) pl_set_flag(st, err);\n"
        "        tg_err[0] = (err != 0u || pl_has_err(st)) ? 1u : 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_err[0] != 0u) return;\n"
        "\n"
        "    uint f = gid.x * 256u + tid;\n"
        "    float lgp = 0.0f, lgpp = 0.0f;\n"
        "    if (f < p.n_freqs) {\n"
        "        float om = omega_in[f], tm = time_in[f];\n"
        "        float c_cr = s_meta[0], inv_tde = s_meta[1], gf = s_meta[2], tf = s_meta[3];\n"
        "        float s_gp = 0.0f, s_gpp = 0.0f, s_gt = 0.0f;\n"
        "        if (c_cr == 0.0f) {\n"
        "            for (uint k = 0u; k < nm; k++) {\n"
        "                float gm = g_m[k], ta = t_m[k], ita = it_m[k];\n"
        "                float x = om * ta;\n"
        "                if (x > 1e18f) { s_gp += gm; s_gpp += gm / x; }\n"
        "                else {\n"
        "                    float x2 = x * x;\n"
        "                    float inv = 1.0f / (1.0f + x2);\n"
        "                    s_gp += gm * x2 * inv;\n"
        "                    s_gpp += gm * x * inv;\n"
        "                }\n"
        "                float arg = tm * ita;\n"
        "                if (arg <= 88.0f) s_gt += gm * exp(-arg);\n"
        "            }\n"
        "        } else {\n"
        "            const float a0 = 8.0f / (PL_PI * PL_PI);\n"
        "            const float a1 = 1.0f - a0;\n"
        "            float w0 = 1.0f - c_cr, w1 = c_cr * a0, w2 = c_cr * a1;\n"
        "            for (uint k = 0u; k < nm; k++) {\n"
        "                float gm = g_m[k], ita = it_m[k];\n"
        "                float r0 = ita, r1 = ita + inv_tde, r2 = ita + 9.0f * inv_tde;\n"
        "                // 3 explicit scalar sub-modes (zero thread arrays)\n"
        "                for (int r = 0; r < 3; r++) {\n"
        "                    float rr = (r == 0) ? r0 : ((r == 1) ? r1 : r2);\n"
        "                    float wr = (r == 0) ? w0 : ((r == 1) ? w1 : w2);\n"
        "                    float gmr = gm * wr;\n"
        "                    float x = om / rr;\n"
        "                    if (x > 1e18f) { s_gp += gmr; s_gpp += gmr / x; }\n"
        "                    else {\n"
        "                        float x2 = x * x;\n"
        "                        float inv = 1.0f / (1.0f + x2);\n"
        "                        s_gp += gmr * x2 * inv;\n"
        "                        s_gpp += gmr * x * inv;\n"
        "                    }\n"
        "                    float arg = tm * rr;\n"
        "                    if (arg <= 88.0f) s_gt += gmr * exp(-arg);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (gf > 0.0f) {\n"
        "            float x = om * tf;\n"
        "            if (x > 1e18f) { s_gp += gf; s_gpp += gf / x; }\n"
        "            else {\n"
        "                float x2 = x * x; float inv = 1.0f / (1.0f + x2);\n"
        "                s_gp += gf * x2 * inv; s_gpp += gf * x * inv;\n"
        "            }\n"
        "            float arg = tm / tf;\n"
        "            if (arg <= 88.0f) s_gt += gf * exp(-arg);\n"
        "        }\n"
        "        uint off = s * p.n_freqs + f;\n"
        "        gp_out[off] = s_gp; gpp_out[off] = s_gpp; gt_out[off] = s_gt;\n"
        "        bool bad = !isfinite(s_gp) || !isfinite(s_gpp) || !isfinite(s_gt);\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            float mx = fmax(fabs(s_gp), fabs(s_gpp));\n"
        "            float est = (mx > 0.0f) ? ((mx * sqrt((s_gp / mx) * (s_gp / mx) + (s_gpp / mx) * (s_gpp / mx))) / om) : 0.0f;\n"
        "            eta_star_out[off] = est;\n"
        "            bad = bad || !isfinite(est);\n"
        "        }\n"
        "        if (bad) pl_set_flag(st, PL_ST_NONFINITE);\n"
        "        else { lgp = s_gp; lgpp = s_gpp; }\n"
        "    }\n"
        "    if (p.want_stats != 0u) {\n"
        "        float s1 = simd_sum(lgp), s2 = simd_sum(lgpp);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            if (s1 != 0.0f) pl_atomic_add_f(&st->total_u, s1);\n"
        "            if (s2 != 0.0f) pl_atomic_add_f(&st->aux_u, s2);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 5: Semiflexible WLC, Bouchiat eWLC & Inverse-Langevin FJC\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline float wlc_ft_f(uint model, float x, thread float &df, thread float &wk) {\n"
        "    float inv = 1.0f / (1.0f - x);\n"
        "    float inv2 = inv * inv;\n"
        "    float f = 0.25f * x * (2.0f - x) * inv2 + x;\n"
        "    df = 0.5f * inv2 * inv + 1.0f;\n"
        "    float x2 = x * x;\n"
        "    wk = 0.25f * x2 * inv + 0.5f * x2;\n"
        "    if (model == 1u) {\n"
        "        float poly = x2 * (-0.5164228f + x * (-2.737418f + x * (16.07497f +\n"
        "                     x * (-38.87607f + x * (39.49944f + x * (-14.17718f))))));\n"
        "        float dpoly = x * (-1.0328456f + x * (-8.212254f + x * (64.29988f +\n"
        "                      x * (-194.38035f + x * (236.99664f + x * (-99.24026f))))));\n"
        "        float ipoly = x2 * x * (-0.17214093f + x * (-0.6843545f + x * (3.214994f +\n"
        "                      x * (-6.479345f + x * (5.6427771f + x * (-1.7721475f))))));\n"
        "        f += poly; df += dpoly; wk += ipoly;\n"
        "    }\n"
        "    return f;\n"
        "}\n"
        "\n"
        "static inline float wlc_inv_ft_f(uint model, float ft) {\n"
        "    if (ft <= 0.0f) return 0.0f;\n"
        "    float x = (ft < 1.0f) ? (((2.0f / 3.0f) * ft) / (1.0f + (2.0f / 3.0f) * ft))\n"
        "                          : (1.0f - 0.5f * rsqrt(ft + 0.75f));\n"
        "    x = clamp(x, 0.0f, 1.0f - 1e-6f);\n"
        "    float lo = 0.0f, hi = 1.0f - 1e-6f;\n"
        "    for (int it = 0; it < 10; it++) {\n"
        "        float df = 0.0f, wk = 0.0f;\n"
        "        float res = wlc_ft_f(model, x, df, wk) - ft;\n"
        "        if (res < 0.0f) lo = x; else hi = x;\n"
        "        if (fabs(res) <= 2e-7f * ft) break;\n"
        "        float xn = x - res / df;\n"
        "        x = (xn >= lo && xn <= hi) ? xn : (0.5f * (lo + hi));\n"
        "    }\n"
        "    return x;\n"
        "}\n"
        "\n"
        "static inline float lang_f(float u, thread float &dl, thread float &lns) {\n"
        "    if (u < 1e-3f) {\n"
        "        float u2 = u * u;\n"
        "        dl = (1.0f / 3.0f) - u2 / 15.0f + (2.0f / 189.0f) * u2 * u2;\n"
        "        lns = u2 / 6.0f - u2 * u2 / 180.0f;\n"
        "        return u * ((1.0f / 3.0f) - u2 / 45.0f + (2.0f / 945.0f) * u2 * u2);\n"
        "    }\n"
        "    if (u > 18.0f) {\n"
        "        float inv = 1.0f / u;\n"
        "        dl = inv * inv;\n"
        "        lns = u - log(2.0f * u);\n"
        "        return 1.0f - inv;\n"
        "    }\n"
        "    float e2 = exp(-2.0f * u);\n"
        "    float ome2 = 1.0f - e2;\n"
        "    float coth = (1.0f + e2) / ome2;\n"
        "    float sh = 0.5f * exp(u) * ome2;\n"
        "    dl = 1.0f / (u * u) - 1.0f / (sh * sh);\n"
        "    lns = u + log(0.5f * ome2 / u);\n"
        "    return coth - 1.0f / u;\n"
        "}\n"
        "\n"
        "static inline float inv_lang_f(float x) {\n"
        "    if (x <= 0.0f) return 0.0f;\n"
        "    float u = x * (3.0f - 2.6f * x + 0.7f * x * x) / ((1.0f - x) * (1.0f + 0.1f * x));\n"
        "    for (int it = 0; it < 4; it++) {\n"
        "        float dl = 0.0f, lns = 0.0f;\n"
        "        float res = lang_f(u, dl, lns) - x;\n"
        "        if (fabs(res) < 1e-7f) break;\n"
        "        float un = u - res / dl;\n"
        "        if (un > 0.0f && isfinite(un)) u = un;\n"
        "    }\n"
        "    return u;\n"
        "}\n"
        "\n"
        "kernel void k_wlc_eval(device const float *qx_in [[buffer(0)]],\n"
        "                       device const float *qf_in [[buffer(1)]],\n"
        "                       device const float *pp_in [[buffer(2)]],\n"
        "                       device float *f_out [[buffer(3)]],\n"
        "                       device float *ext_out [[buffer(4)]],\n"
        "                       device float *comp_out [[buffer(5)]],\n"
        "                       device float *work_out [[buffer(6)]],\n"
        "                       device float *lp_out [[buffer(7)]],\n"
        "                       device PlStat *st [[buffer(8)]],\n"
        "                       constant PlWlcP &p [[buffer(9)]],\n"
        "                       uint tid [[thread_index_in_threadgroup]],\n"
        "                       uint gid [[threadgroup_position_in_grid]]) {\n"
        "    uint idx = p.i0 + gid * 256u + tid;\n"
        "    bool active = (idx < p.i1);\n"
        "    float lf = 0.0f, le = 0.0f;\n"
        "    uint lerr = 0u;\n"
        "    if (active) {\n"
        "        bool have_pp = (p.mask & 1u) != 0u;\n"
        "        bool have_qf = (p.mask & 2u) != 0u;\n"
        "        float lp0 = have_pp ? pp_in[idx * 4u + 0u] : p.l_p0;\n"
        "        float L   = have_pp ? pp_in[idx * 4u + 1u] : p.contour_len;\n"
        "        float kst = have_pp ? pp_in[idx * 4u + 2u] : p.k_stretch;\n"
        "        float kd  = have_pp ? pp_in[idx * 4u + 3u] : p.kappa_debye;\n"
        "        float qx = qx_in[idx];\n"
        "        float qf = have_qf ? qf_in[idx] : 0.0f;\n"
        "        if (!isfinite(qx) || (have_qf && !isfinite(qf)) || !isfinite(lp0) ||\n"
        "            !isfinite(L) || !isfinite(kst) || !isfinite(kd)) {\n"
        "            lerr |= PL_ST_NONFINITE;\n"
        "        } else if (!pl_pos_ok(lp0) || !pl_pos_ok(L) || kst < 0.0f || qx < 0.0f ||\n"
        "                   (have_qf && qf < 0.0f) || (kst > 0.0f && !pl_pos_ok(kst))) {\n"
        "            lerr |= PL_ST_RANGE;\n"
        "        } else {\n"
        "            float lp = lp0;\n"
        "            if (p.l_bjerrum > 0.0f) {\n"
        "                if (!pl_pos_ok(kd)) { lerr |= PL_ST_RANGE; }\n"
        "                else {\n"
        "                    float beff = fmax(p.charge_spacing, p.l_bjerrum);\n"
        "                    float kb = kd * beff;\n"
        "                    if (!pl_pos_ok(kb * kb)) lerr |= PL_ST_RANGE;\n"
        "                    else lp += (0.25f * p.l_bjerrum) / (kb * kb);\n"
        "                }\n"
        "            }\n"
        "            if (lerr == 0u && !pl_pos_ok(lp)) lerr |= PL_ST_RANGE;\n"
        "            if (lerr == 0u) {\n"
        "                if ((p.mask & 16u) != 0u) lp_out[idx] = lp;\n"
        "                float f0 = (p.model == 2u) ? (p.kbt / (2.0f * lp)) : (p.kbt / lp);\n"
        "                if (!pl_pos_ok(f0)) { lerr |= PL_ST_RANGE; }\n"
        "                else {\n"
        "                    float f_val = 0.0f, comp_val = 0.0f, work_val = 0.0f;\n"
        "                    if (kst == 0.0f) {\n"
        "                        if (!(qx < 1.0f) || !(1.0f - qx >= 1e-6f)) { lerr |= PL_ST_RANGE; }\n"
        "                        else if (p.model == 2u) {\n"
        "                            float u = inv_lang_f(qx);\n"
        "                            float dl = 0.0f, lns = 0.0f;\n"
        "                            (void)lang_f(u, dl, lns);\n"
        "                            f_val = f0 * u;\n"
        "                            comp_val = (L / f0) * dl;\n"
        "                            work_val = L * f0 * (qx * u - lns);\n"
        "                        } else {\n"
        "                            float df = 0.0f, wk = 0.0f;\n"
        "                            float ft = wlc_ft_f(p.model, qx, df, wk);\n"
        "                            f_val = f0 * ft;\n"
        "                            comp_val = (L / f0) / df;\n"
        "                            work_val = L * (f0 * wk);\n"
        "                        }\n"
        "                    } else {\n"
        "                        float c_ext = f0 / kst;\n"
        "                        float x = 0.0f;\n"
        "                        if (qx > 0.0f) {\n"
        "                            float lo = 0.0f, hi = 1.0f - 1e-6f;\n"
        "                            x = (qx < 0.85f) ? qx : (1.0f - 0.5f * rsqrt(fmax(1.0f, (qx - 0.9f) / c_ext)));\n"
        "                            if (x <= lo) x = 0.5f * qx;\n"
        "                            if (x >= hi) x = 0.99f;\n"
        "                            for (int it = 0; it < 12; it++) {\n"
        "                                float ft = 0.0f, df = 0.0f, wk_d = 0.0f;\n"
        "                                if (p.model == 2u) {\n"
        "                                    float u = inv_lang_f(x);\n"
        "                                    float dl = 0.0f, lns = 0.0f;\n"
        "                                    (void)lang_f(u, dl, lns);\n"
        "                                    ft = u; df = 1.0f / dl;\n"
        "                                } else { ft = wlc_ft_f(p.model, x, df, wk_d); }\n"
        "                                float res = x + c_ext * ft - qx;\n"
        "                                if (res < 0.0f) lo = x; else hi = x;\n"
        "                                if (fabs(res) <= 2e-7f * qx) break;\n"
        "                                float xn = x - res / (1.0f + c_ext * df);\n"
        "                                x = (xn >= lo && xn <= hi) ? xn : (0.5f * (lo + hi));\n"
        "                            }\n"
        "                        }\n"
        "                        if (p.model == 2u) {\n"
        "                            float u = inv_lang_f(x);\n"
        "                            float dl = 0.0f, lns = 0.0f;\n"
        "                            (void)lang_f(u, dl, lns);\n"
        "                            f_val = f0 * u;\n"
        "                            comp_val = L * (dl / f0 + 1.0f / kst);\n"
        "                            work_val = L * (f0 * (x * u - lns) + 0.5f * f_val * (f_val / kst));\n"
        "                        } else {\n"
        "                            float df = 0.0f, wk = 0.0f;\n"
        "                            float ft = wlc_ft_f(p.model, x, df, wk);\n"
        "                            f_val = f0 * ft;\n"
        "                            comp_val = L * ((1.0f / f0) / df + 1.0f / kst);\n"
        "                            work_val = L * (f0 * wk + 0.5f * f_val * (f_val / kst));\n"
        "                        }\n"
        "                    }\n"
        "                    if (lerr == 0u) {\n"
        "                        f_out[idx] = f_val;\n"
        "                        bool bad = !isfinite(f_val);\n"
        "                        if ((p.mask & 4u) != 0u) { comp_out[idx] = comp_val; bad = bad || !isfinite(comp_val); }\n"
        "                        if ((p.mask & 8u) != 0u) { work_out[idx] = work_val; bad = bad || !isfinite(work_val); }\n"
        "                        if (have_qf) {\n"
        "                            float ftq = qf / f0;\n"
        "                            float xi = 0.0f;\n"
        "                            if (ftq > 0.0f) {\n"
        "                                float dl_d = 0.0f, lns_d = 0.0f;\n"
        "                                xi = (p.model == 2u) ? lang_f(ftq, dl_d, lns_d) : wlc_inv_ft_f(p.model, ftq);\n"
        "                            }\n"
        "                            if (kst > 0.0f) xi += qf / kst;\n"
        "                            ext_out[idx] = xi;\n"
        "                            bad = bad || !isfinite(xi);\n"
        "                            le = xi;\n"
        "                        }\n"
        "                        if (bad) lerr |= PL_ST_NONFINITE;\n"
        "                        else lf = f_val;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lerr != 0u) pl_set_flag(st, lerr);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float sf = simd_sum(lf), se = simd_sum(le);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            if (sf != 0.0f) pl_atomic_add_f(&st->total_u, sf);\n"
        "            if (se != 0.0f) pl_atomic_add_f(&st->aux_u, se);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 6: Log-Conformation SPD Constitutive ODE (100% Scalar Regs)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "struct Sym3 { float a0, a1, a2, a3, a4, a5; };\n"
        "struct Mat3 { float m00, m01, m02, m10, m11, m12, m20, m21, m22; };\n"
        "\n"
        "static inline void sym3_jacobi_f(Sym3 a, thread float3 &e, thread Mat3 &Q) {\n"
        "    float amax = fmax(fmax(fabs(a.a0), fabs(a.a1)), fmax(fabs(a.a2),\n"
        "                      fmax(fabs(a.a3), fmax(fabs(a.a4), fabs(a.a5)))));\n"
        "    Q = Mat3{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};\n"
        "    if (amax == 0.0f) { e = float3(0.0f); return; }\n"
        "    float inv_s = 1.0f / amax;\n"
        "    float m00 = a.a0 * inv_s, m11 = a.a1 * inv_s, m22 = a.a2 * inv_s;\n"
        "    float m01 = a.a3 * inv_s, m02 = a.a4 * inv_s, m12 = a.a5 * inv_s;\n"
        "    for (int sw = 0; sw < 6; sw++) {\n"
        "        if (fabs(m01) + fabs(m02) + fabs(m12) < 1e-7f) break;\n"
        "        if (fabs(m01) > 1e-12f) {\n"
        "            float tau = 0.5f * (m11 - m00) / m01;\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                    : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "            m00 -= t * m01; m11 += t * m01; m01 = 0.0f;\n"
        "            float n02 = c * m02 - s * m12, n12 = s * m02 + c * m12;\n"
        "            m02 = n02; m12 = n12;\n"
        "            float t0 = c * Q.m00 - s * Q.m01, t1 = s * Q.m00 + c * Q.m01; Q.m00 = t0; Q.m01 = t1;\n"
        "            t0 = c * Q.m10 - s * Q.m11; t1 = s * Q.m10 + c * Q.m11; Q.m10 = t0; Q.m11 = t1;\n"
        "            t0 = c * Q.m20 - s * Q.m21; t1 = s * Q.m20 + c * Q.m21; Q.m20 = t0; Q.m21 = t1;\n"
        "        }\n"
        "        if (fabs(m02) > 1e-12f) {\n"
        "            float tau = 0.5f * (m22 - m00) / m02;\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                    : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "            m00 -= t * m02; m22 += t * m02; m02 = 0.0f;\n"
        "            float n01 = c * m01 - s * m12, n12 = s * m01 + c * m12;\n"
        "            m01 = n01; m12 = n12;\n"
        "            float t0 = c * Q.m00 - s * Q.m02, t2 = s * Q.m00 + c * Q.m02; Q.m00 = t0; Q.m02 = t2;\n"
        "            t0 = c * Q.m10 - s * Q.m12; t2 = s * Q.m10 + c * Q.m12; Q.m10 = t0; Q.m12 = t2;\n"
        "            t0 = c * Q.m20 - s * Q.m22; t2 = s * Q.m20 + c * Q.m22; Q.m20 = t0; Q.m22 = t2;\n"
        "        }\n"
        "        if (fabs(m12) > 1e-12f) {\n"
        "            float tau = 0.5f * (m22 - m11) / m12;\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                    : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t), s = t * c;\n"
        "            m11 -= t * m12; m22 += t * m12; m12 = 0.0f;\n"
        "            float n01 = c * m01 - s * m02, n02 = s * m01 + c * m02;\n"
        "            m01 = n01; m02 = n02;\n"
        "            float t1 = c * Q.m01 - s * Q.m02, t2 = s * Q.m01 + c * Q.m02; Q.m01 = t1; Q.m02 = t2;\n"
        "            t1 = c * Q.m11 - s * Q.m12; t2 = s * Q.m11 + c * Q.m12; Q.m11 = t1; Q.m12 = t2;\n"
        "            t1 = c * Q.m21 - s * Q.m22; t2 = s * Q.m21 + c * Q.m22; Q.m21 = t1; Q.m22 = t2;\n"
        "        }\n"
        "    }\n"
        "    e = float3(m00 * amax, m11 * amax, m22 * amax);\n"
        "}\n"
        "\n"
        "static inline Sym3 sym3_reconstruct_f(Mat3 Q, float3 d) {\n"
        "    return Sym3{\n"
        "        Q.m00 * Q.m00 * d.x + Q.m01 * Q.m01 * d.y + Q.m02 * Q.m02 * d.z,\n"
        "        Q.m10 * Q.m10 * d.x + Q.m11 * Q.m11 * d.y + Q.m12 * Q.m12 * d.z,\n"
        "        Q.m20 * Q.m20 * d.x + Q.m21 * Q.m21 * d.y + Q.m22 * Q.m22 * d.z,\n"
        "        Q.m00 * Q.m10 * d.x + Q.m01 * Q.m11 * d.y + Q.m02 * Q.m12 * d.z,\n"
        "        Q.m00 * Q.m20 * d.x + Q.m01 * Q.m21 * d.y + Q.m02 * Q.m22 * d.z,\n"
        "        Q.m10 * Q.m20 * d.x + Q.m11 * Q.m21 * d.y + Q.m12 * Q.m22 * d.z\n"
        "    };\n"
        "}\n"
        "\n"
        "static inline Sym3 sym3_rot_back_f(Mat3 Q, Sym3 M) {\n"
        "    float t00 = Q.m00 * M.a0 + Q.m01 * M.a3 + Q.m02 * M.a4;\n"
        "    float t01 = Q.m00 * M.a3 + Q.m01 * M.a1 + Q.m02 * M.a5;\n"
        "    float t02 = Q.m00 * M.a4 + Q.m01 * M.a5 + Q.m02 * M.a2;\n"
        "    float t10 = Q.m10 * M.a0 + Q.m11 * M.a3 + Q.m12 * M.a4;\n"
        "    float t11 = Q.m10 * M.a3 + Q.m11 * M.a1 + Q.m12 * M.a5;\n"
        "    float t12 = Q.m10 * M.a4 + Q.m11 * M.a5 + Q.m12 * M.a2;\n"
        "    float t20 = Q.m20 * M.a0 + Q.m21 * M.a3 + Q.m22 * M.a4;\n"
        "    float t21 = Q.m20 * M.a3 + Q.m21 * M.a1 + Q.m22 * M.a5;\n"
        "    float t22 = Q.m20 * M.a4 + Q.m21 * M.a5 + Q.m22 * M.a2;\n"
        "    return Sym3{\n"
        "        t00 * Q.m00 + t01 * Q.m01 + t02 * Q.m02,\n"
        "        t10 * Q.m10 + t11 * Q.m11 + t12 * Q.m12,\n"
        "        t20 * Q.m20 + t21 * Q.m21 + t22 * Q.m22,\n"
        "        t00 * Q.m10 + t01 * Q.m11 + t02 * Q.m12,\n"
        "        t00 * Q.m20 + t01 * Q.m21 + t02 * Q.m22,\n"
        "        t10 * Q.m20 + t11 * Q.m21 + t12 * Q.m22\n"
        "    };\n"
        "}\n"
        "\n"
        "static inline float fk_offdiag_f(float Lij, float Lji, float pi, float pj) {\n"
        "    float del = pj - pi;\n"
        "    if (fabs(del) < 1e-3f) {\n"
        "        float d2 = del * del;\n"
        "        float c = 1.0f - d2 / 24.0f + (7.0f / 5760.0f) * d2 * d2;\n"
        "        float ep = 1.0f + 0.5f * del + d2 / 8.0f + (del * d2) / 48.0f;\n"
        "        float em = 1.0f - 0.5f * del + d2 / 8.0f - (del * d2) / 48.0f;\n"
        "        return (Lij * ep + Lji * em) * c;\n"
        "    }\n"
        "    if (del > 0.0f) {\n"
        "        float em = (del > 85.0f) ? 0.0f : exp(-del);\n"
        "        float fac = del / (1.0f - em);\n"
        "        return Lij * fac + Lji * (fac * em);\n"
        "    }\n"
        "    float ad = -del;\n"
        "    float em = (ad > 85.0f) ? 0.0f : exp(-ad);\n"
        "    float fac = ad / (1.0f - em);\n"
        "    return Lij * (fac * em) + Lji * fac;\n"
        "}\n"
        "\n"
        "static inline bool logconf_rhs_f(Sym3 psi, Mat3 L, float scale_L, int model,\n"
        "                                 float inv_lam, float alpha_g, float lmax_sq,\n"
        "                                 float inv_lam_r, float beta_ccr, float delta_ccr,\n"
        "                                 bool relax_on, thread Sym3 &dpsi) {\n"
        "    float3 ev; Mat3 Q;\n"
        "    sym3_jacobi_f(psi, ev, Q);\n"
        "    // LQ = (scale_L * L) * Q, then Lt = Q^T * LQ\n"
        "    float l00 = L.m00 * scale_L, l01 = L.m01 * scale_L, l02 = L.m02 * scale_L;\n"
        "    float l10 = L.m10 * scale_L, l11 = L.m11 * scale_L, l12 = L.m12 * scale_L;\n"
        "    float l20 = L.m20 * scale_L, l21 = L.m21 * scale_L, l22 = L.m22 * scale_L;\n"
        "    float q00 = l00 * Q.m00 + l01 * Q.m10 + l02 * Q.m20;\n"
        "    float q01 = l00 * Q.m01 + l01 * Q.m11 + l02 * Q.m21;\n"
        "    float q02 = l00 * Q.m02 + l01 * Q.m12 + l02 * Q.m22;\n"
        "    float q10 = l10 * Q.m00 + l11 * Q.m10 + l12 * Q.m20;\n"
        "    float q11 = l10 * Q.m01 + l11 * Q.m11 + l12 * Q.m21;\n"
        "    float q12 = l10 * Q.m02 + l11 * Q.m12 + l12 * Q.m22;\n"
        "    float q20 = l20 * Q.m00 + l21 * Q.m10 + l22 * Q.m20;\n"
        "    float q21 = l20 * Q.m01 + l21 * Q.m11 + l22 * Q.m21;\n"
        "    float q22 = l20 * Q.m02 + l21 * Q.m12 + l22 * Q.m22;\n"
        "    float lt00 = Q.m00 * q00 + Q.m10 * q10 + Q.m20 * q20;\n"
        "    float lt01 = Q.m00 * q01 + Q.m10 * q11 + Q.m20 * q21;\n"
        "    float lt02 = Q.m00 * q02 + Q.m10 * q12 + Q.m20 * q22;\n"
        "    float lt10 = Q.m01 * q00 + Q.m11 * q10 + Q.m21 * q20;\n"
        "    float lt11 = Q.m01 * q01 + Q.m11 * q11 + Q.m21 * q21;\n"
        "    float lt12 = Q.m01 * q02 + Q.m11 * q12 + Q.m21 * q22;\n"
        "    float lt20 = Q.m02 * q00 + Q.m12 * q10 + Q.m22 * q20;\n"
        "    float lt21 = Q.m02 * q01 + Q.m12 * q11 + Q.m22 * q21;\n"
        "    float lt22 = Q.m02 * q02 + Q.m12 * q12 + Q.m22 * q22;\n"
        "\n"
        "    float3 rel = float3(0.0f);\n"
        "    if (relax_on) {\n"
        "        if (model == 0) {\n"
        "            float3 em = float3(ev.x < -85.0f ? 1e36f : exp(-ev.x),\n"
        "                               ev.y < -85.0f ? 1e36f : exp(-ev.y),\n"
        "                               ev.z < -85.0f ? 1e36f : exp(-ev.z));\n"
        "            rel = -inv_lam * (1.0f - em);\n"
        "        } else if (model == 1) {\n"
        "            if (fabs(ev.x) > 85.0f || fabs(ev.y) > 85.0f || fabs(ev.z) > 85.0f) return false;\n"
        "            float3 a = exp(ev), em = 1.0f / a;\n"
        "            rel = -inv_lam * ((1.0f - em) + alpha_g * (a - 2.0f + em));\n"
        "        } else if (model == 2) {\n"
        "            if (ev.x > 85.0f || ev.y > 85.0f || ev.z > 85.0f) return false;\n"
        "            float3 a = exp(ev);\n"
        "            float tr = a.x + a.y + a.z;\n"
        "            if (!(tr < lmax_sq * (1.0f - 1e-6f))) return false;\n"
        "            float fp = (lmax_sq - 3.0f) / (lmax_sq - tr);\n"
        "            rel = -inv_lam * (fp - 1.0f / a);\n"
        "        } else {\n"
        "            if (ev.x > 85.0f || ev.y > 85.0f || ev.z > 85.0f) return false;\n"
        "            float3 a = exp(ev), em = 1.0f / a;\n"
        "            float tr = a.x + a.y + a.z;\n"
        "            float ls = sqrt(fmax(tr * (1.0f / 3.0f), 1e-30f));\n"
        "            float ks = 1.0f;\n"
        "            if (lmax_sq > 3.0f) {\n"
        "                float lm2 = lmax_sq * (1.0f / 3.0f);\n"
        "                float den = lm2 - tr * (1.0f / 3.0f);\n"
        "                if (!(den > 1e-6f * lm2)) return false;\n"
        "                ks = (lm2 - 1.0f) / den;\n"
        "            }\n"
        "            float sf = 2.0f * inv_lam_r * ks * (1.0f - 1.0f / ls);\n"
        "            float cf = beta_ccr * pow(ls, 2.0f * delta_ccr);\n"
        "            rel = -inv_lam * (1.0f - em) - sf * (1.0f + cf * (1.0f - em));\n"
        "        }\n"
        "    }\n"
        "    Sym3 dpt = Sym3{\n"
        "        2.0f * lt00 + rel.x, 2.0f * lt11 + rel.y, 2.0f * lt22 + rel.z,\n"
        "        fk_offdiag_f(lt01, lt10, ev.x, ev.y),\n"
        "        fk_offdiag_f(lt02, lt20, ev.x, ev.z),\n"
        "        fk_offdiag_f(lt12, lt21, ev.y, ev.z)\n"
        "    };\n"
        "    dpsi = sym3_rot_back_f(Q, dpt);\n"
        "    return isfinite(dpsi.a0) && isfinite(dpsi.a1) && isfinite(dpsi.a2) &&\n"
        "           isfinite(dpsi.a3) && isfinite(dpsi.a4) && isfinite(dpsi.a5);\n"
        "}\n"
        "\n"
        "static inline Sym3 sym3_fma(Sym3 a, float s, Sym3 b) {\n"
        "    return Sym3{a.a0 + s * b.a0, a.a1 + s * b.a1, a.a2 + s * b.a2,\n"
        "                a.a3 + s * b.a3, a.a4 + s * b.a4, a.a5 + s * b.a5};\n"
        "}\n"
        "\n"
        "static inline Sym3 fenep_relax_f(Sym3 psi, float dt_sub, float inv_lam, float lmax_sq) {\n"
        "    float3 ev; Mat3 Q;\n"
        "    sym3_jacobi_f(psi, ev, Q);\n"
        "    float3 a = exp(fmin(ev, float3(60.0f)));\n"
        "    float s0 = a.x + a.y + a.z;\n"
        "    float alpha = dt_sub * inv_lam;\n"
        "    float b = lmax_sq;\n"
        "    float B = b * (1.0f + alpha) + s0;\n"
        "    float C = b * (s0 + 3.0f * alpha);\n"
        "    float cb = C / B;\n"
        "    float disc_s = sqrt(fmax(0.0f, 1.0f - (4.0f * cb) / B));\n"
        "    float Sn = fmin((2.0f * cb) / (1.0f + disc_s), b * (1.0f - 1e-6f));\n"
        "    float fp = (b - 3.0f) / (b - Sn);\n"
        "    float id = 1.0f / (1.0f + alpha * fp);\n"
        "    float3 evn = log(fmax((a + alpha) * id, float3(1e-30f)));\n"
        "    return sym3_reconstruct_f(Q, evn);\n"
        "}\n"
        "\n"
        "static inline Sym3 eval_stress_f(Sym3 A, int model, float gp, float lmax_sq) {\n"
        "    float fp = 1.0f;\n"
        "    if (model == 2) {\n"
        "        float tr = A.a0 + A.a1 + A.a2;\n"
        "        fp = (lmax_sq - 3.0f) / fmax(lmax_sq - tr, 1e-6f * lmax_sq);\n"
        "    }\n"
        "    return Sym3{gp * (fp * A.a0 - 1.0f), gp * (fp * A.a1 - 1.0f), gp * (fp * A.a2 - 1.0f),\n"
        "                gp * fp * A.a3, gp * fp * A.a4, gp * fp * A.a5};\n"
        "}\n"
        "\n"
        "kernel void k_const_eval(device const float *a_init_in [[buffer(0)]],\n"
        "                         device const float *flow_in [[buffer(1)]],\n"
        "                         device const float *mat_in [[buffer(2)]],\n"
        "                         device float *a_out [[buffer(3)]],\n"
        "                         device float *stress_out [[buffer(4)]],\n"
        "                         device float *obs_out [[buffer(5)]],\n"
        "                         device float *hist_out [[buffer(6)]],\n"
        "                         device PlStat *st [[buffer(7)]],\n"
        "                         constant PlConstP &p [[buffer(8)]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint gid [[threadgroup_position_in_grid]]) {\n"
        "    uint tr = p.t0 + gid * 256u + tid;\n"
        "    bool active = (tr < p.t1);\n"
        "    uint lerr = 0u;\n"
        "    float l_n1 = 0.0f, l_tr = 0.0f;\n"
        "    if (active) {\n"
        "        device const float *ai = a_init_in + tr * 6u;\n"
        "        device const float *fl = flow_in + tr * 12u;\n"
        "        device const float *mt = mat_in + tr * 8u;\n"
        "        Sym3 A0 = Sym3{ai[0], ai[1], ai[2], ai[3], ai[4], ai[5]};\n"
        "        Mat3 L = Mat3{fl[0], fl[1], fl[2], fl[3], fl[4], fl[5], fl[6], fl[7], fl[8]};\n"
        "        float omega = fl[9], gdot_r = fl[10], edot_r = fl[11];\n"
        "        float m0 = mt[0], eta_p = mt[1], lam = mt[2], alpha_g = mt[3];\n"
        "        float lmax_sq = mt[4], lam_r = mt[5], beta_ccr = mt[6], delta_ccr = mt[7];\n"
        "        bool nf = !isfinite(A0.a0) || !isfinite(A0.a1) || !isfinite(A0.a2) ||\n"
        "                  !isfinite(A0.a3) || !isfinite(A0.a4) || !isfinite(A0.a5) ||\n"
        "                  !isfinite(L.m00) || !isfinite(L.m01) || !isfinite(L.m02) ||\n"
        "                  !isfinite(L.m10) || !isfinite(L.m11) || !isfinite(L.m12) ||\n"
        "                  !isfinite(L.m20) || !isfinite(L.m21) || !isfinite(L.m22) ||\n"
        "                  !isfinite(omega) || !isfinite(gdot_r) || !isfinite(edot_r) ||\n"
        "                  !isfinite(m0) || !isfinite(eta_p) || !isfinite(lam) || !isfinite(alpha_g) ||\n"
        "                  !isfinite(lmax_sq) || !isfinite(lam_r) || !isfinite(beta_ccr) || !isfinite(delta_ccr);\n"
        "        if (nf) { lerr |= PL_ST_NONFINITE; }\n"
        "        else {\n"
        "            int model = (int)rint(m0);\n"
        "            bool rng = (fabs(m0 - (float)model) > 1e-5f || model < 0 || model > 3 ||\n"
        "                        !pl_pos_ok(eta_p) || !pl_pos_ok(lam) || omega < 0.0f);\n"
        "            if (model == 1 && (alpha_g < 0.0f || alpha_g > 1.0f)) rng = true;\n"
        "            if (model == 2 && !(lmax_sq > 3.0f)) rng = true;\n"
        "            if (model == 3 && (!pl_pos_ok(lam_r) || beta_ccr < 0.0f || beta_ccr > 1.0f ||\n"
        "                               (lmax_sq != 0.0f && !(lmax_sq > 3.0f)))) rng = true;\n"
        "            float3 ev0; Mat3 Q0;\n"
        "            sym3_jacobi_f(A0, ev0, Q0);\n"
        "            if (!(ev0.x >= PL_FLT_MIN) || !(ev0.y >= PL_FLT_MIN) || !(ev0.z >= PL_FLT_MIN)) rng = true;\n"
        "            if (model == 2 && !((ev0.x + ev0.y + ev0.z) < lmax_sq)) rng = true;\n"
        "            if (rng) { lerr |= PL_ST_RANGE; }\n"
        "            else {\n"
        "                Sym3 psi = sym3_reconstruct_f(Q0, log(ev0));\n"
        "                float gp = eta_p / lam, inv_lam = 1.0f / lam;\n"
        "                float inv_lam_r = (model == 3) ? (1.0f / lam_r) : 0.0f;\n"
        "                if (!isfinite(gp) || !isfinite(inv_lam) || (model == 3 && !isfinite(inv_lam_r))) {\n"
        "                    lerr |= PL_ST_NONFINITE;\n"
        "                } else {\n"
        "                bool do_hist = (p.mask & 2u) != 0u;\n"
        "                uint hbase = tr * (p.n_steps + 1u) * 4u;\n"
        "                if (do_hist) {\n"
        "                    Sym3 t0 = eval_stress_f(A0, model, gp, lmax_sq);\n"
        "                    float h0 = t0.a3, h1 = t0.a0 - t0.a1, h2 = t0.a1 - t0.a2;\n"
        "                    hist_out[hbase + 0u] = h0;\n"
        "                    hist_out[hbase + 1u] = h1;\n"
        "                    hist_out[hbase + 2u] = h2;\n"
        "                    hist_out[hbase + 3u] = h1;\n"
        "                    if (!isfinite(h0) || !isfinite(h1) || !isfinite(h2)) lerr |= PL_ST_NONFINITE;\n"
        "                }\n"
        "                for (uint s = 0u; lerr == 0u && s < p.n_steps; s++) {\n"
        "                    float t0 = (float)s * p.dt;\n"
        "                    float s0 = (omega > 0.0f) ? cos(omega * t0) : 1.0f;\n"
        "                    float sm = (omega > 0.0f) ? cos(omega * (t0 + 0.5f * p.dt)) : 1.0f;\n"
        "                    float s1 = (omega > 0.0f) ? cos(omega * (t0 + p.dt)) : 1.0f;\n"
        "                    Sym3 k1, k2, k3, k4;\n"
        "                    bool ok = logconf_rhs_f(psi, L, s0, model, inv_lam, alpha_g, lmax_sq, inv_lam_r, beta_ccr, delta_ccr, true, k1);\n"
        "                    if (ok) ok = logconf_rhs_f(sym3_fma(psi, 0.5f * p.dt, k1), L, sm, model, inv_lam, alpha_g, lmax_sq, inv_lam_r, beta_ccr, delta_ccr, true, k2);\n"
        "                    if (ok) ok = logconf_rhs_f(sym3_fma(psi, 0.5f * p.dt, k2), L, sm, model, inv_lam, alpha_g, lmax_sq, inv_lam_r, beta_ccr, delta_ccr, true, k3);\n"
        "                    if (ok) ok = logconf_rhs_f(sym3_fma(psi, p.dt, k3), L, s1, model, inv_lam, alpha_g, lmax_sq, inv_lam_r, beta_ccr, delta_ccr, true, k4);\n"
        "                    if (ok) {\n"
        "                        float w6 = p.dt * (1.0f / 6.0f);\n"
        "                        Sym3 pn = Sym3{\n"
        "                            psi.a0 + w6 * (k1.a0 + 2.0f * k2.a0 + 2.0f * k3.a0 + k4.a0),\n"
        "                            psi.a1 + w6 * (k1.a1 + 2.0f * k2.a1 + 2.0f * k3.a1 + k4.a1),\n"
        "                            psi.a2 + w6 * (k1.a2 + 2.0f * k2.a2 + 2.0f * k3.a2 + k4.a2),\n"
        "                            psi.a3 + w6 * (k1.a3 + 2.0f * k2.a3 + 2.0f * k3.a3 + k4.a3),\n"
        "                            psi.a4 + w6 * (k1.a4 + 2.0f * k2.a4 + 2.0f * k3.a4 + k4.a4),\n"
        "                            psi.a5 + w6 * (k1.a5 + 2.0f * k2.a5 + 2.0f * k3.a5 + k4.a5)\n"
        "                        };\n"
        "                        if (model == 2) {\n"
        "                            float3 evc; Mat3 Qc;\n"
        "                            sym3_jacobi_f(pn, evc, Qc);\n"
        "                            if (evc.x > 60.0f || evc.y > 60.0f || evc.z > 60.0f ||\n"
        "                                (exp(evc.x) + exp(evc.y) + exp(evc.z)) >= lmax_sq * (1.0f - 1e-5f)) ok = false;\n"
        "                        }\n"
        "                        if (ok) psi = pn;\n"
        "                    }\n"
        "                    if (!ok && model == 2) {\n"
        "                        psi = fenep_relax_f(psi, 0.5f * p.dt, inv_lam, lmax_sq);\n"
        "                        bool cok = logconf_rhs_f(psi, L, s0, model, inv_lam, 0.0f, lmax_sq, 0.0f, 0.0f, 0.0f, false, k1);\n"
        "                        if (cok) cok = logconf_rhs_f(sym3_fma(psi, 0.5f * p.dt, k1), L, sm, model, inv_lam, 0.0f, lmax_sq, 0.0f, 0.0f, 0.0f, false, k2);\n"
        "                        if (cok) cok = logconf_rhs_f(sym3_fma(psi, 0.5f * p.dt, k2), L, sm, model, inv_lam, 0.0f, lmax_sq, 0.0f, 0.0f, 0.0f, false, k3);\n"
        "                        if (cok) cok = logconf_rhs_f(sym3_fma(psi, p.dt, k3), L, s1, model, inv_lam, 0.0f, lmax_sq, 0.0f, 0.0f, 0.0f, false, k4);\n"
        "                        if (!cok) { lerr |= PL_ST_NONFINITE; break; }\n"
        "                        float w6 = p.dt * (1.0f / 6.0f);\n"
        "                        psi.a0 += w6 * (k1.a0 + 2.0f * k2.a0 + 2.0f * k3.a0 + k4.a0);\n"
        "                        psi.a1 += w6 * (k1.a1 + 2.0f * k2.a1 + 2.0f * k3.a1 + k4.a1);\n"
        "                        psi.a2 += w6 * (k1.a2 + 2.0f * k2.a2 + 2.0f * k3.a2 + k4.a2);\n"
        "                        psi.a3 += w6 * (k1.a3 + 2.0f * k2.a3 + 2.0f * k3.a3 + k4.a3);\n"
        "                        psi.a4 += w6 * (k1.a4 + 2.0f * k2.a4 + 2.0f * k3.a4 + k4.a4);\n"
        "                        psi.a5 += w6 * (k1.a5 + 2.0f * k2.a5 + 2.0f * k3.a5 + k4.a5);\n"
        "                        psi = fenep_relax_f(psi, 0.5f * p.dt, inv_lam, lmax_sq);\n"
        "                    } else if (!ok) { lerr |= PL_ST_NONFINITE; break; }\n"
        "                    if (do_hist) {\n"
        "                        float3 evs; Mat3 Qs;\n"
        "                        sym3_jacobi_f(psi, evs, Qs);\n"
        "                        if (evs.x > 85.0f || evs.y > 85.0f || evs.z > 85.0f) { lerr |= PL_ST_NONFINITE; break; }\n"
        "                        Sym3 As = sym3_reconstruct_f(Qs, exp(evs));\n"
        "                        Sym3 ts = eval_stress_f(As, model, gp, lmax_sq);\n"
        "                        uint ho = hbase + (s + 1u) * 4u;\n"
        "                        float h0 = ts.a3, h1 = ts.a0 - ts.a1, h2 = ts.a1 - ts.a2;\n"
        "                        hist_out[ho + 0u] = h0; hist_out[ho + 1u] = h1;\n"
        "                        hist_out[ho + 2u] = h2; hist_out[ho + 3u] = h1;\n"
        "                        if (!isfinite(h0) || !isfinite(h1) || !isfinite(h2)) {\n"
        "                            lerr |= PL_ST_NONFINITE; break;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (lerr == 0u) {\n"
        "                    float3 evf; Mat3 Qf;\n"
        "                    sym3_jacobi_f(psi, evf, Qf);\n"
        "                    if (evf.x > 85.0f || evf.y > 85.0f || evf.z > 85.0f) { lerr |= PL_ST_NONFINITE; }\n"
        "                    else {\n"
        "                        float3 eaf = exp(evf);\n"
        "                        Sym3 Af = sym3_reconstruct_f(Qf, eaf);\n"
        "                        Sym3 tf = eval_stress_f(Af, model, gp, lmax_sq);\n"
        "                        device float *ao = a_out + tr * 6u;\n"
        "                        device float *so = stress_out + tr * 6u;\n"
        "                        ao[0] = Af.a0; ao[1] = Af.a1; ao[2] = Af.a2; ao[3] = Af.a3; ao[4] = Af.a4; ao[5] = Af.a5;\n"
        "                        so[0] = tf.a0; so[1] = tf.a1; so[2] = tf.a2; so[3] = tf.a3; so[4] = tf.a4; so[5] = tf.a5;\n"
        "                        bool bad = !isfinite(Af.a0) || !isfinite(Af.a1) || !isfinite(Af.a2) ||\n"
        "                                   !isfinite(Af.a3) || !isfinite(Af.a4) || !isfinite(Af.a5) ||\n"
        "                                   !isfinite(tf.a0) || !isfinite(tf.a1) || !isfinite(tf.a2) ||\n"
        "                                   !isfinite(tf.a3) || !isfinite(tf.a4) || !isfinite(tf.a5);\n"
        "                        if ((p.mask & 1u) != 0u) {\n"
        "                            float n1 = tf.a0 - tf.a1, n2 = tf.a1 - tf.a2;\n"
        "                            float gd = (gdot_r != 0.0f) ? gdot_r : L.m01;\n"
        "                            float ed = (edot_r != 0.0f) ? edot_r : L.m00;\n"
        "                            float etp = (fabs(gd) >= PL_FLT_MIN) ? (tf.a3 / gd) : 0.0f;\n"
        "                            float ete = (fabs(ed) >= PL_FLT_MIN) ? (n1 / ed) : 0.0f;\n"
        "                            float lmin = fmin(eaf.x, fmin(eaf.y, eaf.z));\n"
        "                            float trA = eaf.x + eaf.y + eaf.z;\n"
        "                            device float *oo = obs_out + tr * 6u;\n"
        "                            oo[0] = n1; oo[1] = n2; oo[2] = etp; oo[3] = ete; oo[4] = lmin; oo[5] = trA;\n"
        "                            bad = bad || !isfinite(n1) || !isfinite(n2) || !isfinite(etp) ||\n"
        "                                  !isfinite(ete) || !isfinite(lmin) || !isfinite(trA);\n"
        "                        }\n"
        "                        if (bad) lerr |= PL_ST_NONFINITE;\n"
        "                        else { l_n1 = tf.a0 - tf.a1; l_tr = Af.a0 + Af.a1 + Af.a2; }\n"
        "                    }\n"
        "                }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lerr != 0u) pl_set_flag(st, lerr);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float s1 = simd_sum(l_n1), s2 = simd_sum(l_tr);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            if (s1 != 0.0f) pl_atomic_add_f(&st->total_u, s1);\n"
        "            if (s2 != 0.0f) pl_atomic_add_f(&st->aux_u, s2);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Metal PSO Cache, Precomputed Twiddles & Scratch Pool
// ---------------------------------------------------------------------------

typedef enum pl_kp_id {
    KP_INIT_STAT = 0,
    KP_REDUCE_STATS,
    KP_REDUCE_MERGE,
    KP_WRITE_SUMMARY,
    KP_BS_SRAM,
    KP_BS_DEV_INIT,
    KP_BS_DEV_STEP,
    KP_SCFT_INIT,
    KP_SCFT_ITER_BEGIN,
    KP_SCFT_X_R2C,
    KP_SCFT_Y_DIFF_2D,
    KP_SCFT_Y_FFT_3D,
    KP_SCFT_Z_DIFF_3D,
    KP_SCFT_C2R_FWD,
    KP_SCFT_BWD_INIT,
    KP_SCFT_C2R_BWD,
    KP_SCFT_PROP_2D_SRAM,
    KP_SCFT_PROP_64X64_SIMD,
    KP_SCFT_X_R2C_DUAL,
    KP_SCFT_Y_DIFF_2D_DUAL,
    KP_SCFT_C2R_DUAL,
    KP_SCFT_COMBINE_DENS,
    KP_SCFT_NORM_RES,
    KP_SCFT_ITER_STATS,
    KP_SCFT_AND_GRAM,
    KP_SCFT_AND_SOLVE,
    KP_SCFT_FIELD_UPD,
    KP_SCFT_CENTER_WP,
    KP_SCFT_FINALIZE,
    KP_FLORY_SRAM,
    KP_FLORY_M4,
    KP_RHEO_VAL_GRID,
    KP_RHEO_EVAL,
    KP_WLC_EVAL,
    KP_CONST_EVAL,
    KP_COUNT
} pl_kp_id;

static const char *const g_pl_kernel_names[KP_COUNT] = {
    "k_init_stat",
    "k_reduce_stats",
    "k_reduce_merge",
    "k_write_summary",
    "k_bs_sram",
    "k_bs_dev_init",
    "k_bs_dev_force_step",
    "k_scft_init_fields",
    "k_scft_iter_begin",
    "k_scft_x_r2c",
    "k_scft_y_diff_y_2d",
    "k_scft_y_fft_3d",
    "k_scft_z_diff_z_3d",
    "k_scft_c2r_fwd_r2c",
    "k_scft_bwd_init",
    "k_scft_c2r_bwd_r2c",
    "k_scft_prop_2d_sram",
    "k_scft_prop_64x64_simd",
    "k_scft_x_r2c_dual",
    "k_scft_y_diff_2d_dual",
    "k_scft_c2r_dual",
    "k_scft_combine_dens",
    "k_scft_norm_res",
    "k_scft_iter_stats",
    "k_scft_and_gram",
    "k_scft_and_solve",
    "k_scft_field_update",
    "k_scft_center_wp",
    "k_scft_finalize",
    "k_flory_sram",
    "k_flory_m4",
    "k_rheo_val_grid",
    "k_rheo_eval",
    "k_wlc_eval",
    "k_const_eval",
};

// Precomputed twiddle offsets for N = 4, 8, 16, 32, 64, 128, 256, 512 (8 tiers)
static inline uint32_t pl_tw_off_c2c(uint32_t n)
{
    uint32_t off = 0u;
    for (uint32_t k = 4u; k < n; k <<= 1) off += k;
    return off * (uint32_t)(2u * sizeof(float));
}
static inline uint32_t pl_tw_off_half(uint32_t n)
{
    // R2C/C2R half-twiddles for full real length n in {8,16,32,64,128,256,512}
    uint32_t off = 0u;
    for (uint32_t k = 8u; k < n; k <<= 1) off += (k >> 1);
    return off * (uint32_t)(2u * sizeof(float));
}

typedef struct pl_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[KP_COUNT];
    id<MTLBuffer> dummy_buf;
    id<MTLBuffer> tw_c2c_buf;
    id<MTLBuffer> tw_half_buf;
    struct pl_gpu_cache *next;
} pl_gpu_cache;

static pthread_mutex_t g_pl_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static pl_gpu_cache *g_pl_caches = NULL;

static pl_gpu_cache *get_pl_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_pl_cache_lock);
    for (pl_gpu_cache *c = g_pl_caches; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_pl_cache_lock);
            return c;
        }
    }
    pl_gpu_cache *c = (pl_gpu_cache *)calloc(1u, sizeof(pl_gpu_cache));
    if (c == NULL) {
        pthread_mutex_unlock(&g_pl_cache_lock);
        set_msg(msg, msg_sz, "out of memory allocating Metal cache");
        return NULL;
    }
    c->dev = dev;

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:96000u];
        [src appendString:polymer_msl_part1()];
        [src appendString:polymer_msl_part2()];
        [src appendString:polymer_msl_part3()];

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError *err = nil;
        c->lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (c->lib == nil) {
            set_msg(msg, msg_sz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "Metal shader compilation failed");
            free(c);
            pthread_mutex_unlock(&g_pl_cache_lock);
            return NULL;
        }
        for (int i = 0; i < KP_COUNT; i++) {
            NSString *fn_name =
                [NSString stringWithUTF8String:g_pl_kernel_names[i]];
            id<MTLFunction> fn = [c->lib newFunctionWithName:fn_name];
            if (fn == nil) {
                char buf[128];
                snprintf(buf, sizeof buf, "missing Metal kernel %s",
                         g_pl_kernel_names[i]);
                set_msg(msg, msg_sz, buf);
                free(c);
                pthread_mutex_unlock(&g_pl_cache_lock);
                return NULL;
            }
            c->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (c->pso[i] == nil) {
                set_msg(msg, msg_sz,
                        err != nil ? err.localizedDescription.UTF8String
                                   : "Metal PSO creation failed");
                free(c);
                pthread_mutex_unlock(&g_pl_cache_lock);
                return NULL;
            }
        }
        c->dummy_buf = [dev newBufferWithLength:256u
                                        options:MTLResourceStorageModePrivate];
        // Build twiddle buffers: c2c for N=4..512 (total 1020 float2), half for N=8..512 (total 508 float2)
        c->tw_c2c_buf = [dev newBufferWithLength:1024u * 2u * sizeof(float)
                                         options:MTLResourceStorageModeShared];
        c->tw_half_buf = [dev newBufferWithLength:512u * 2u * sizeof(float)
                                          options:MTLResourceStorageModeShared];
        if (c->dummy_buf == nil || c->tw_c2c_buf == nil ||
            c->tw_half_buf == nil) {
            set_msg(msg, msg_sz, "out of memory allocating Metal helper buffers");
            free(c);
            pthread_mutex_unlock(&g_pl_cache_lock);
            return NULL;
        }
        float *tc = (float *)c->tw_c2c_buf.contents;
        uint32_t pos = 0u;
        for (uint32_t n = 4u; n <= 512u; n <<= 1) {
            for (uint32_t k = 0u; k < n; k++) {
                double ang = PL_TWO_PI * (double)k / (double)n;
                tc[pos++] = (float)cos(ang);
                tc[pos++] = (float)sin(ang);
            }
        }
        float *th = (float *)c->tw_half_buf.contents;
        pos = 0u;
        for (uint32_t n = 8u; n <= 512u; n <<= 1) {
            uint32_t m = n >> 1;
            for (uint32_t k = 0u; k < m; k++) {
                double ang = PL_TWO_PI * (double)k / (double)n;
                th[pos++] = (float)cos(ang);
                th[pos++] = (float)sin(ang);
            }
        }
    }

    c->next = g_pl_caches;
    g_pl_caches = c;
    pthread_mutex_unlock(&g_pl_cache_lock);
    return c;
}

typedef enum pl_pv_slot {
    PV_A = 0,
    PV_B,
    PV_C,
    PV_D,
    PV_E,
    PV_F,
    PV_G,
    PV_H,
    PV_I,
    PV_J,
    PV_COUNT
} pl_pv_slot;

@interface BmPolymerScratch : NSObject {
@public
    id<MTLBuffer> _sh_stat;
    id<MTLBuffer> _pv[PV_COUNT];
    size_t _pv_sz[PV_COUNT];
    size_t _pv_total;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
- (BOOL)ensurePrivSlot:(pl_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes;
@end

@implementation BmPolymerScratch
- (BOOL)ensurePrivSlot:(pl_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    if (_pv[slot] != nil && _pv_sz[slot] >= bytes) return YES;
    size_t delta = bytes - _pv_sz[slot];
    if (_pv_total + delta > PL_SCRATCH_MAX_TOTAL) return NO;
    id<MTLBuffer> nb =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (nb == nil) return NO;
    _pv[slot] = nb;
    _pv_total += delta;
    _pv_sz[slot] = bytes;
    return YES;
}
@end

@interface BmPolymerScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPolymerScratch *> *_free;
}
- (BmPolymerScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPolymerScratch *)sc;
@end

@implementation BmPolymerScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [NSMutableArray arrayWithCapacity:PL_POOL_KEEP];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmPolymerScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmPolymerScratch *found = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmPolymerScratch *c = _free[i];
        if (c.doneEvent.signaledValue >= c.doneSig) {
            found = c;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (found != nil) return found;

    BmPolymerScratch *sc = [[BmPolymerScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = [dev newSharedEvent];
    sc.doneSig = 0ull;
    sc->_sh_stat = [dev newBufferWithLength:PL_STAT_SH_BYTES
                                    options:MTLResourceStorageModeShared];
    if (sc.doneEvent == nil || sc->_sh_stat == nil) return nil;
    return sc;
}
- (void)recycle:(BmPolymerScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < PL_POOL_KEEP) {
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

// ---------------------------------------------------------------------------
// DVFS-Ramp-Safe Adaptive HETERO Calibration (32-slot shape-keyed table)
// ---------------------------------------------------------------------------

typedef struct pl_hetero_entry {
    uint64_t key;
    uint32_t used;
    uint32_t calls;
    uint32_t tick;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double split_ns;
    double gpu_solo_ns;
    double cpu_solo_ns;
    int alone_mode; // 0 = split, 1 = gpu_alone, 2 = cpu_alone
} pl_hetero_entry;

struct bm_gpu_polymer {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    pl_gpu_cache *cache;
    BmPolymerScratchPool *pool;
    bm_polymer_mode mode;
    float split_override; // guarded by cal_lock
    pthread_mutex_t cal_lock;
    pl_hetero_entry htab[PL_HETERO_SLOTS];
    uint32_t hnext;
};

static pthread_mutex_t g_polymer_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static pl_gpu_cache *lazy_cache_build(bm_gpu_polymer *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    pl_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_polymer_build_lock);
    if (c->cache == NULL) {
        pl_gpu_cache *built = get_pl_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    pl_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_polymer_build_lock);
    return out;
}

static pl_gpu_cache *lazy_cache_get(const bm_gpu_polymer *ctx_in)
{
    return lazy_cache_build((bm_gpu_polymer *)ctx_in, NULL, 0u);
}

static inline uint64_t pl_hetero_key(uint32_t pillar, uint32_t a, uint32_t b,
                                     uint32_t c)
{
    uint64_t k = ((uint64_t)pillar << 56) ^ ((uint64_t)a << 32) ^
                 ((uint64_t)b << 12) ^ (uint64_t)c;
    return k == 0ull ? 1ull : k;
}

static pl_hetero_entry *hetero_find_locked(bm_gpu_polymer *ctx, uint64_t key)
{
    for (uint32_t i = 0u; i < PL_HETERO_SLOTS; i++) {
        if (ctx->htab[i].used && ctx->htab[i].key == key) return &ctx->htab[i];
    }
    for (uint32_t i = 0u; i < PL_HETERO_SLOTS; i++) {
        if (!ctx->htab[i].used) {
            memset(&ctx->htab[i], 0, sizeof ctx->htab[i]);
            ctx->htab[i].used = 1u;
            ctx->htab[i].key = key;
            ctx->htab[i].gpu_frac = 0.78;
            return &ctx->htab[i];
        }
    }
    uint32_t slot = ctx->hnext++ % PL_HETERO_SLOTS;
    memset(&ctx->htab[slot], 0, sizeof ctx->htab[slot]);
    ctx->htab[slot].used = 1u;
    ctx->htab[slot].key = key;
    ctx->htab[slot].gpu_frac = 0.78;
    return &ctx->htab[slot];
}

// Apple G16 DVFS-ramp-safe calibration schedule:
//   call 0: warm both at 0.75
//   call 1: keep >= 65% GPU to ramp DVFS + measure warm CPU rate
//   call 2: probe warm GPU-alone
//   call 3: run calibrated split
//   call 4: probe CPU-alone ONLY if cpu_rate >= 3.0 * gpu_rate && gpu_frac <= 0.25
//   64-call periodic recalibration even on frac <= 0.0 / solo modes.
static double hetero_choose_frac(bm_gpu_polymer *ctx, uint64_t key,
                                 int *probe_kind_out, int *has_override_out)
{
    *probe_kind_out = 0;
    *has_override_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f && ov < 1.0f) {
        *has_override_out = 1;
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    pl_hetero_entry *e = hetero_find_locked(ctx, key);
    uint32_t call = e->calls++;
    double frac = e->gpu_frac;
    int probe = 0;
    if (call == 0u) {
        frac = 0.75;
        probe = 0;
    } else if (call == 1u) {
        frac = e->gpu_frac;
        if (frac < 0.65) frac = 0.65;
        if (frac > 0.92) frac = 0.92;
        probe = 0;
    } else if (call == 2u) {
        frac = 1.0;
        probe = 1;
    } else if (call == 3u) {
        frac = e->gpu_frac;
        probe = 0;
    } else if (call == 4u && e->gpu_rate > 0.0 &&
               e->cpu_rate >= 3.0 * e->gpu_rate && e->gpu_frac <= 0.25) {
        frac = 0.0;
        probe = 2;
    } else {
        uint32_t tk = ++e->tick;
        if (tk % PL_HETERO_WINDOW == 0u) {
            frac = e->gpu_frac;
            if (frac < PL_HETERO_MIN_FRAC) frac = PL_HETERO_MIN_FRAC;
            if (frac > PL_HETERO_MAX_FRAC) frac = PL_HETERO_MAX_FRAC;
            probe = 0;
        } else if (tk % PL_HETERO_WINDOW == PL_HETERO_ALONE_TICK &&
                   (e->gpu_frac >= 0.85 || e->alone_mode == 1)) {
            frac = 1.0;
            probe = 1;
        } else if (e->alone_mode == 1) {
            frac = 1.0;
        } else if (e->alone_mode == 2) {
            frac = 0.0;
        } else {
            frac = e->gpu_frac;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    *probe_kind_out = probe;
    return frac;
}

static void hetero_record(bm_gpu_polymer *ctx, uint64_t key, int probe_kind,
                          uint32_t g_items, uint64_t g_ns, uint32_t c_items,
                          uint64_t c_ns, int gpu_already_done)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f && ctx->split_override < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    pl_hetero_entry *e = hetero_find_locked(ctx, key);
    int snapped = 0;
    if (g_items > 0u && g_ns > 0ull) {
        double r = (double)g_items / (double)g_ns;
        if (gpu_already_done && c_items > 0u) {
            if (e->gpu_rate <= 0.0 || r * 1.50 > e->gpu_rate) {
                if (e->gpu_rate > 0.0 &&
                    r * 1.50 > e->gpu_rate * PL_HETERO_SNAP_RATIO) {
                    snapped = 1;
                }
                e->gpu_rate = r * 1.50;
            }
        } else if (e->gpu_rate <= 0.0 || probe_kind == 1 || e->calls <= 2u ||
                   r > e->gpu_rate * PL_HETERO_SNAP_RATIO ||
                   e->gpu_rate > r * PL_HETERO_SNAP_RATIO) {
            if (e->gpu_rate > 0.0 && r > e->gpu_rate * PL_HETERO_SNAP_RATIO) {
                snapped = 1;
            }
            e->gpu_rate = r;
        } else {
            e->gpu_rate = PL_HETERO_RATE_ALPHA * r +
                          (1.0 - PL_HETERO_RATE_ALPHA) * e->gpu_rate;
        }
    }
    if (c_items > 0u && c_ns > 0ull) {
        double r = (double)c_items / (double)c_ns;
        if (e->cpu_rate <= 0.0 || e->calls <= 4u ||
            r > e->cpu_rate * PL_HETERO_SNAP_RATIO ||
            e->cpu_rate > r * PL_HETERO_SNAP_RATIO) {
            e->cpu_rate = r;
        } else {
            e->cpu_rate = PL_HETERO_RATE_ALPHA * r +
                          (1.0 - PL_HETERO_RATE_ALPHA) * e->cpu_rate;
        }
    }
    if (g_items > 0u && c_items > 0u) {
        double w = (double)(g_ns > c_ns ? g_ns : c_ns);
        if (e->split_ns <= 0.0 || e->calls <= 4u || snapped ||
            w > e->split_ns * PL_HETERO_SNAP_RATIO ||
            e->split_ns > w * PL_HETERO_SNAP_RATIO) {
            e->split_ns = w;
        } else {
            e->split_ns = PL_HETERO_RATE_ALPHA * w +
                          (1.0 - PL_HETERO_RATE_ALPHA) * e->split_ns;
        }
        if (snapped) e->gpu_solo_ns = 0.0;
    } else if (g_items > 0u && c_items == 0u && g_ns > 0ull) {
        double w = (double)g_ns;
        e->gpu_solo_ns =
            (e->gpu_solo_ns <= 0.0 || probe_kind == 1)
                ? w
                : (PL_HETERO_RATE_ALPHA * w +
                   (1.0 - PL_HETERO_RATE_ALPHA) * e->gpu_solo_ns);
    } else if (c_items > 0u && g_items == 0u && c_ns > 0ull) {
        double w = (double)c_ns;
        e->cpu_solo_ns =
            (e->cpu_solo_ns <= 0.0 || probe_kind == 2)
                ? w
                : (PL_HETERO_RATE_ALPHA * w +
                   (1.0 - PL_HETERO_RATE_ALPHA) * e->cpu_solo_ns);
    }
    if (e->gpu_rate > 0.0 && e->cpu_rate > 0.0) {
        double opt = e->gpu_rate / (e->gpu_rate + e->cpu_rate);
        if (opt < PL_HETERO_MIN_FRAC) opt = PL_HETERO_MIN_FRAC;
        if (opt > PL_HETERO_MAX_FRAC) opt = PL_HETERO_MAX_FRAC;
        if (e->calls <= 4u || snapped ||
            fabs(opt - e->gpu_frac) > PL_HETERO_HYSTERESIS) {
            e->gpu_frac = opt;
        }
        if (e->calls >= 4u) {
            int dec = 0;
            int gpu_wins = (e->gpu_frac >= 0.85 && e->gpu_solo_ns > 0.0 &&
                            e->split_ns > 0.0 &&
                            e->gpu_solo_ns <= e->split_ns * 0.96);
            int cpu_wins = (e->gpu_frac <= 0.25 && e->cpu_solo_ns > 0.0 &&
                            e->split_ns > 0.0 &&
                            e->cpu_solo_ns <= e->split_ns * 0.95 &&
                            (e->gpu_solo_ns <= 0.0 ||
                             e->cpu_solo_ns <= e->gpu_solo_ns * 0.95));
            if (gpu_wins) dec = 1;
            else if (cpu_wins) dec = 2;
            else {
                uint32_t tot = g_items + c_items;
                double t_gpu = (double)tot / e->gpu_rate;
                double t_cpu = (double)tot / e->cpu_rate;
                double t_spl = (double)tot / (e->gpu_rate + e->cpu_rate);
                if (t_gpu <= t_spl * 1.015 && e->gpu_frac > 0.93) dec = 1;
                else if (t_cpu <= t_spl * 1.015 && e->gpu_frac < 0.12) dec = 2;
            }
            e->alone_mode = dec;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static bm_status wait_cb_spin(id<MTLCommandBuffer> cb, BmPolymerScratch *sc,
                              uint64_t sig, uint64_t t_submit,
                              uint64_t *gpu_ns_out, int *gpu_already_done_out,
                              int want_hw_ts)
{
    int already = (sc.doneEvent.signaledValue >= sig);
    if (gpu_already_done_out != NULL) *gpu_already_done_out = already;
    uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > PL_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    uint64_t t_done = bm_cpu_now_ns();
    if (gpu_ns_out != NULL) {
        double g0 = 0.0, g1 = 0.0;
        if (want_hw_ts) {
            [cb waitUntilCompleted];
            g0 = cb.GPUStartTime;
            g1 = cb.GPUEndTime;
        } else if (cb.status == MTLCommandBufferStatusCompleted) {
            g0 = cb.GPUStartTime;
            g1 = cb.GPUEndTime;
        }
        int have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        if (have_hw_gpu_ns) {
            *gpu_ns_out = (uint64_t)((g1 - g0) * 1e9);
        } else if (t_submit != 0ull && t_done > t_submit) {
            *gpu_ns_out = t_done - t_submit;
        } else {
            *gpu_ns_out = 0ull;
        }
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Lifecycle: Create / Free / Set Split
// ---------------------------------------------------------------------------

bm_status bm_gpu_polymer_create(void *device, void *queue, bm_polymer_mode mode,
                                bm_gpu_polymer **out, char *message,
                                size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid argument to bm_gpu_polymer_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = device != NULL ? (__bridge id<MTLDevice>)device
                                       : MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        set_msg(message, message_size, "no Metal device available");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = queue != NULL ? (__bridge id<MTLCommandQueue>)queue
                                          : [dev newCommandQueue];
    if (q == nil || q.device != dev) {
        set_msg(message, message_size,
                "invalid or unavailable Metal command queue");
        return BM_ERR_ARG;
    }
    BmPolymerScratchPool *pool = [[BmPolymerScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory allocating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_polymer *ctx = (bm_gpu_polymer *)calloc(1u, sizeof(bm_gpu_polymer));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating bm_gpu_polymer");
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
    if (mode != BM_POLYMER_CPU && mode != BM_POLYMER_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_polymer_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_polymer_free(bm_gpu_polymer *ctx)
{
    if (ctx == NULL) return;
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    pthread_mutex_destroy(&ctx->cal_lock);
    free(ctx);
}

bm_status bm_gpu_polymer_set_split(bm_gpu_polymer *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Strict Buffer Validation Helpers (executed BEFORE any CPU/GPU dispatch)
// ---------------------------------------------------------------------------

static bm_status validate_bs_bufs(bm_gpu_polymer *ctx, bm_polymer_buf pos_in,
                                  bm_polymer_buf vel_in, bm_polymer_buf pos_out,
                                  bm_polymer_buf vel_out, bm_polymer_buf obs_out,
                                  bm_polymer_buf stress_out,
                                  bm_polymer_buf summary,
                                  const bm_polymer_beadspring_params *params,
                                  int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_polymer_beadspring_params_check(params);
    if (st != BM_OK) return st;
    const size_t nc = params->n_chains, nb = params->n_beads;
    const size_t bp = nc * nb * 3u * sizeof(float);
    const size_t bo = nc * 8u * sizeof(float);
    const size_t bs = nc * 6u * sizeof(float);
    id<MTLBuffer> bpi = (__bridge id<MTLBuffer>)pos_in.buf;
    id<MTLBuffer> bvi = (__bridge id<MTLBuffer>)vel_in.buf;
    id<MTLBuffer> bpo = (__bridge id<MTLBuffer>)pos_out.buf;
    id<MTLBuffer> bvo = (__bridge id<MTLBuffer>)vel_out.buf;
    id<MTLBuffer> boo = (__bridge id<MTLBuffer>)obs_out.buf;
    id<MTLBuffer> bso = (__bridge id<MTLBuffer>)stress_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bpi, pos_in.off, bp) ||
        !check_range(ctx->dev, bvi, vel_in.off, bp) ||
        !check_range(ctx->dev, bpo, pos_out.off, bp) ||
        !check_range(ctx->dev, bvo, vel_out.off, bp) ||
        !check_range(ctx->dev, boo, obs_out.off, bo) ||
        (bso != nil && !check_range(ctx->dev, bso, stress_out.off, bs)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, PL_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const pl_mtl_range ins[2] = {{bpi, pos_in.off, bp}, {bvi, vel_in.off, bp}};
    const pl_mtl_range outs[5] = {
        {bpo, pos_out.off, bp},
        {bvo, vel_out.off, bp},
        {boo, obs_out.off, bo},
        {bso, stress_out.off, bso != nil ? bs : 0u},
        {bsm, summary.off, bsm != nil ? PL_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bpi) || is_private_buf(bvi) ||
                        is_private_buf(bpo) || is_private_buf(bvo) ||
                        is_private_buf(boo) || is_private_buf(bso) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_scft_bufs(bm_gpu_polymer *ctx, bm_polymer_buf wa_in,
                                    bm_polymer_buf wb_in, bm_polymer_buf wa_out,
                                    bm_polymer_buf wb_out,
                                    bm_polymer_buf phi_a_out,
                                    bm_polymer_buf phi_b_out,
                                    bm_polymer_buf metrics_out,
                                    bm_polymer_buf summary,
                                    const bm_polymer_scft_params *params,
                                    int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_polymer_scft_params_check(params);
    if (st != BM_OK) return st;
    const size_t ngrid = (size_t)params->nx * params->ny * params->nz;
    const size_t bg = ngrid * sizeof(float);
    const size_t bm = 8u * sizeof(float);
    id<MTLBuffer> bwi = (__bridge id<MTLBuffer>)wa_in.buf;
    id<MTLBuffer> bbi = (__bridge id<MTLBuffer>)wb_in.buf;
    id<MTLBuffer> bwo = (__bridge id<MTLBuffer>)wa_out.buf;
    id<MTLBuffer> bbo = (__bridge id<MTLBuffer>)wb_out.buf;
    id<MTLBuffer> bpa = (__bridge id<MTLBuffer>)phi_a_out.buf;
    id<MTLBuffer> bpb = (__bridge id<MTLBuffer>)phi_b_out.buf;
    id<MTLBuffer> bmt = (__bridge id<MTLBuffer>)metrics_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bwi, wa_in.off, bg) ||
        !check_range(ctx->dev, bbi, wb_in.off, bg) ||
        !check_range(ctx->dev, bwo, wa_out.off, bg) ||
        !check_range(ctx->dev, bbo, wb_out.off, bg) ||
        !check_range(ctx->dev, bpa, phi_a_out.off, bg) ||
        !check_range(ctx->dev, bpb, phi_b_out.off, bg) ||
        (bmt != nil && !check_range(ctx->dev, bmt, metrics_out.off, bm)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, PL_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const pl_mtl_range ins[2] = {{bwi, wa_in.off, bg}, {bbi, wb_in.off, bg}};
    const pl_mtl_range outs[6] = {
        {bwo, wa_out.off, bg},
        {bbo, wb_out.off, bg},
        {bpa, phi_a_out.off, bg},
        {bpb, phi_b_out.off, bg},
        {bmt, metrics_out.off, bmt != nil ? bm : 0u},
        {bsm, summary.off, bsm != nil ? PL_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bwi) || is_private_buf(bbi) ||
                        is_private_buf(bwo) || is_private_buf(bbo) ||
                        is_private_buf(bpa) || is_private_buf(bpb) ||
                        is_private_buf(bmt) || is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_flory_bufs(
    bm_gpu_polymer *ctx, bm_polymer_buf phi_in, bm_polymer_buf n_chain_in,
    bm_polymer_buf chi_in, bm_polymer_buf thermo_out, bm_polymer_buf mu_out,
    bm_polymer_buf phi_alpha_out, bm_polymer_buf phi_beta_out,
    bm_polymer_buf hess_out, bm_polymer_buf summary,
    const bm_polymer_flory_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_polymer_flory_params_check(params);
    if (st != BM_OK) return st;
    const size_t nb = params->n_batches, m = params->n_comp, d = m - 1u;
    const size_t bp = nb * m * sizeof(float);
    const size_t bc = nb * m * m * sizeof(float);
    const size_t bt = nb * 6u * sizeof(float);
    const size_t bh = nb * d * d * sizeof(float);
    id<MTLBuffer> bpi = (__bridge id<MTLBuffer>)phi_in.buf;
    id<MTLBuffer> bni = (__bridge id<MTLBuffer>)n_chain_in.buf;
    id<MTLBuffer> bci = (__bridge id<MTLBuffer>)chi_in.buf;
    id<MTLBuffer> bto = (__bridge id<MTLBuffer>)thermo_out.buf;
    id<MTLBuffer> bmo = (__bridge id<MTLBuffer>)mu_out.buf;
    id<MTLBuffer> bpa = (__bridge id<MTLBuffer>)phi_alpha_out.buf;
    id<MTLBuffer> bpb = (__bridge id<MTLBuffer>)phi_beta_out.buf;
    id<MTLBuffer> bho = (__bridge id<MTLBuffer>)hess_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bpi, phi_in.off, bp) ||
        !check_range(ctx->dev, bni, n_chain_in.off, bp) ||
        !check_range(ctx->dev, bci, chi_in.off, bc) ||
        !check_range(ctx->dev, bto, thermo_out.off, bt) ||
        !check_range(ctx->dev, bmo, mu_out.off, bp) ||
        (bpa != nil && !check_range(ctx->dev, bpa, phi_alpha_out.off, bp)) ||
        (bpb != nil && !check_range(ctx->dev, bpb, phi_beta_out.off, bp)) ||
        (bho != nil && !check_range(ctx->dev, bho, hess_out.off, bh)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, PL_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const pl_mtl_range ins[3] = {
        {bpi, phi_in.off, bp}, {bni, n_chain_in.off, bp}, {bci, chi_in.off, bc},
    };
    const pl_mtl_range outs[6] = {
        {bto, thermo_out.off, bt},
        {bmo, mu_out.off, bp},
        {bpa, phi_alpha_out.off, bpa != nil ? bp : 0u},
        {bpb, phi_beta_out.off, bpb != nil ? bp : 0u},
        {bho, hess_out.off, bho != nil ? bh : 0u},
        {bsm, summary.off, bsm != nil ? PL_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bpi) || is_private_buf(bni) ||
                        is_private_buf(bci) || is_private_buf(bto) ||
                        is_private_buf(bmo) || is_private_buf(bpa) ||
                        is_private_buf(bpb) || is_private_buf(bho) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_rheo_bufs(
    bm_gpu_polymer *ctx, bm_polymer_buf samples_in, bm_polymer_buf omega_in,
    bm_polymer_buf time_in, bm_polymer_buf gp_out, bm_polymer_buf gpp_out,
    bm_polymer_buf gt_out, bm_polymer_buf eta_star_out,
    bm_polymer_buf props_out, bm_polymer_buf summary,
    const bm_polymer_rheology_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_polymer_rheology_params_check(params);
    if (st != BM_OK) return st;
    const size_t ns = params->n_samples, nf = params->n_freqs;
    const size_t bs = ns * 8u * sizeof(float);
    const size_t bf = nf * sizeof(float);
    const size_t bo = ns * nf * sizeof(float);
    const size_t bp = ns * 4u * sizeof(float);
    id<MTLBuffer> bsi = (__bridge id<MTLBuffer>)samples_in.buf;
    id<MTLBuffer> bwi = (__bridge id<MTLBuffer>)omega_in.buf;
    id<MTLBuffer> bti = (__bridge id<MTLBuffer>)time_in.buf;
    id<MTLBuffer> bgp = (__bridge id<MTLBuffer>)gp_out.buf;
    id<MTLBuffer> bgpp = (__bridge id<MTLBuffer>)gpp_out.buf;
    id<MTLBuffer> bgt = (__bridge id<MTLBuffer>)gt_out.buf;
    id<MTLBuffer> bes = (__bridge id<MTLBuffer>)eta_star_out.buf;
    id<MTLBuffer> bpr = (__bridge id<MTLBuffer>)props_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bsi, samples_in.off, bs) ||
        !check_range(ctx->dev, bwi, omega_in.off, bf) ||
        !check_range(ctx->dev, bti, time_in.off, bf) ||
        !check_range(ctx->dev, bgp, gp_out.off, bo) ||
        !check_range(ctx->dev, bgpp, gpp_out.off, bo) ||
        !check_range(ctx->dev, bgt, gt_out.off, bo) ||
        (bes != nil && !check_range(ctx->dev, bes, eta_star_out.off, bo)) ||
        (bpr != nil && !check_range(ctx->dev, bpr, props_out.off, bp)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, PL_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const pl_mtl_range ins[3] = {
        {bsi, samples_in.off, bs}, {bwi, omega_in.off, bf}, {bti, time_in.off, bf},
    };
    const pl_mtl_range outs[6] = {
        {bgp, gp_out.off, bo},
        {bgpp, gpp_out.off, bo},
        {bgt, gt_out.off, bo},
        {bes, eta_star_out.off, bes != nil ? bo : 0u},
        {bpr, props_out.off, bpr != nil ? bp : 0u},
        {bsm, summary.off, bsm != nil ? PL_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bsi) || is_private_buf(bwi) ||
                        is_private_buf(bti) || is_private_buf(bgp) ||
                        is_private_buf(bgpp) || is_private_buf(bgt) ||
                        is_private_buf(bes) || is_private_buf(bpr) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_wlc_bufs(
    bm_gpu_polymer *ctx, bm_polymer_buf query_x_in, bm_polymer_buf query_f_in,
    bm_polymer_buf point_params_in, bm_polymer_buf force_out,
    bm_polymer_buf ext_inv_out, bm_polymer_buf compliance_out,
    bm_polymer_buf work_out, bm_polymer_buf lp_eff_out, bm_polymer_buf summary,
    const bm_polymer_wlc_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_polymer_wlc_params_check(params);
    if (st != BM_OK) return st;
    const size_t n = params->n_points;
    const size_t bn = n * sizeof(float);
    const size_t bpp = n * 4u * sizeof(float);
    id<MTLBuffer> bqx = (__bridge id<MTLBuffer>)query_x_in.buf;
    id<MTLBuffer> bqf = (__bridge id<MTLBuffer>)query_f_in.buf;
    id<MTLBuffer> bpp_b = (__bridge id<MTLBuffer>)point_params_in.buf;
    id<MTLBuffer> bfo = (__bridge id<MTLBuffer>)force_out.buf;
    id<MTLBuffer> beo = (__bridge id<MTLBuffer>)ext_inv_out.buf;
    id<MTLBuffer> bco = (__bridge id<MTLBuffer>)compliance_out.buf;
    id<MTLBuffer> bwo = (__bridge id<MTLBuffer>)work_out.buf;
    id<MTLBuffer> blo = (__bridge id<MTLBuffer>)lp_eff_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bqx, query_x_in.off, bn) ||
        !check_range(ctx->dev, bfo, force_out.off, bn) ||
        (bpp_b != nil && !check_range(ctx->dev, bpp_b, point_params_in.off, bpp)) ||
        (beo != nil && (!check_range(ctx->dev, beo, ext_inv_out.off, bn) ||
                        !check_range(ctx->dev, bqf, query_f_in.off, bn))) ||
        (bco != nil && !check_range(ctx->dev, bco, compliance_out.off, bn)) ||
        (bwo != nil && !check_range(ctx->dev, bwo, work_out.off, bn)) ||
        (blo != nil && !check_range(ctx->dev, blo, lp_eff_out.off, bn)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, PL_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const pl_mtl_range ins[3] = {
        {bqx, query_x_in.off, bn},
        {bqf, query_f_in.off, beo != nil ? bn : 0u},
        {bpp_b, point_params_in.off, bpp_b != nil ? bpp : 0u},
    };
    const pl_mtl_range outs[6] = {
        {bfo, force_out.off, bn},
        {beo, ext_inv_out.off, beo != nil ? bn : 0u},
        {bco, compliance_out.off, bco != nil ? bn : 0u},
        {bwo, work_out.off, bwo != nil ? bn : 0u},
        {blo, lp_eff_out.off, blo != nil ? bn : 0u},
        {bsm, summary.off, bsm != nil ? PL_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bqx) ||
                        (beo != nil && is_private_buf(bqf)) ||
                        is_private_buf(bpp_b) || is_private_buf(bfo) ||
                        is_private_buf(beo) || is_private_buf(bco) ||
                        is_private_buf(bwo) || is_private_buf(blo) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_const_bufs(
    bm_gpu_polymer *ctx, bm_polymer_buf a_init_in, bm_polymer_buf flow_in,
    bm_polymer_buf mat_in, bm_polymer_buf a_out, bm_polymer_buf stress_out,
    bm_polymer_buf obs_out, bm_polymer_buf history_out, bm_polymer_buf summary,
    const bm_polymer_constitutive_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_polymer_constitutive_params_check(params);
    if (st != BM_OK) return st;
    const size_t nt = params->n_traj;
    const size_t ba = nt * 6u * sizeof(float);
    const size_t bf = nt * 12u * sizeof(float);
    const size_t bm = nt * 8u * sizeof(float);
    const uint64_t bh64 =
        (uint64_t)nt * (uint64_t)(params->n_steps + 1u) * 4ull * sizeof(float);
    id<MTLBuffer> bho = (__bridge id<MTLBuffer>)history_out.buf;
    if (bho != nil && (bh64 > (uint64_t)UINT32_MAX || bh64 > PL_SCRATCH_MAX_TOTAL)) {
        return BM_ERR_RANGE;
    }
    const size_t bh = (size_t)bh64;
    id<MTLBuffer> bai = (__bridge id<MTLBuffer>)a_init_in.buf;
    id<MTLBuffer> bfl = (__bridge id<MTLBuffer>)flow_in.buf;
    id<MTLBuffer> bmt = (__bridge id<MTLBuffer>)mat_in.buf;
    id<MTLBuffer> bao = (__bridge id<MTLBuffer>)a_out.buf;
    id<MTLBuffer> bso = (__bridge id<MTLBuffer>)stress_out.buf;
    id<MTLBuffer> boo = (__bridge id<MTLBuffer>)obs_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bai, a_init_in.off, ba) ||
        !check_range(ctx->dev, bfl, flow_in.off, bf) ||
        !check_range(ctx->dev, bmt, mat_in.off, bm) ||
        !check_range(ctx->dev, bao, a_out.off, ba) ||
        !check_range(ctx->dev, bso, stress_out.off, ba) ||
        (boo != nil && !check_range(ctx->dev, boo, obs_out.off, ba)) ||
        (bho != nil && !check_range(ctx->dev, bho, history_out.off, bh)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, PL_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const pl_mtl_range ins[3] = {
        {bai, a_init_in.off, ba}, {bfl, flow_in.off, bf}, {bmt, mat_in.off, bm},
    };
    const pl_mtl_range outs[5] = {
        {bao, a_out.off, ba},
        {bso, stress_out.off, ba},
        {boo, obs_out.off, boo != nil ? ba : 0u},
        {bho, history_out.off, bho != nil ? bh : 0u},
        {bsm, summary.off, bsm != nil ? PL_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bai) || is_private_buf(bfl) ||
                        is_private_buf(bmt) || is_private_buf(bao) ||
                        is_private_buf(bso) || is_private_buf(boo) ||
                        is_private_buf(bho) || is_private_buf(bsm);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoders (Zero-Wait, Pre-Allocated Before Encoder Open)
// ---------------------------------------------------------------------------

static void encode_init_stat(id<MTLComputeCommandEncoder> enc,
                             pl_gpu_cache *cache, BmPolymerScratch *sc)
{
    [enc setComputePipelineState:cache->pso[KP_INIT_STAT]];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:0u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void encode_reduce_stats(id<MTLComputeCommandEncoder> enc,
                                pl_gpu_cache *cache, id<MTLBuffer> arr,
                                size_t off, uint32_t count,
                                BmPolymerScratch *sc)
{
    uint32_t n_tg = div_up(count, 256u * 8u);
    if (n_tg < 1u) n_tg = 1u;
    if (n_tg > PL_RED_MAX_TG) n_tg = PL_RED_MAX_TG;
    PlRedP rp = {count, n_tg, 0u, 0u};
    [enc setComputePipelineState:cache->pso[KP_REDUCE_STATS]];
    [enc setBuffer:arr offset:off atIndex:0u];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:1u];
    [enc setBuffer:sc->_sh_stat offset:256u atIndex:2u];
    [enc setBytes:&rp length:sizeof rp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:cache->pso[KP_REDUCE_MERGE]];
    [enc setBuffer:sc->_sh_stat offset:256u atIndex:0u];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:1u];
    [enc setBytes:&rp length:sizeof rp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
}

static void encode_write_summary(id<MTLComputeCommandEncoder> enc,
                                 pl_gpu_cache *cache, BmPolymerScratch *sc,
                                 bm_polymer_buf summary, const PlSumP *sp)
{
    id<MTLBuffer> bsum = (__bridge id<MTLBuffer>)summary.buf;
    [enc setComputePipelineState:cache->pso[KP_WRITE_SUMMARY]];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:0u];
    [enc setBuffer:bsum offset:summary.off atIndex:1u];
    [enc setBytes:sp length:sizeof *sp atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static bm_status encode_bs_range(bm_gpu_polymer *ctx, id<MTLCommandBuffer> mcb,
                                 BmPolymerScratch *sc, bm_polymer_buf pos_in,
                                 bm_polymer_buf vel_in, bm_polymer_buf pos_out,
                                 bm_polymer_buf vel_out, bm_polymer_buf obs_out,
                                 bm_polymer_buf stress_out,
                                 bm_polymer_buf summary,
                                 const bm_polymer_beadspring_params *params,
                                 uint32_t c0, uint32_t c1, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nb = params->n_beads;
    const uint32_t nc_g = c1 - c0;
    const int use_sram = (nb <= 512u);
    if (!use_sram) {
        if (![sc ensurePrivSlot:PV_A device:ctx->dev
                          bytes:(size_t)nc_g * nb * 3u * sizeof(float)]) {
            return BM_ERR_MEMORY;
        }
    }
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    pl_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bpi = (__bridge id<MTLBuffer>)pos_in.buf;
    id<MTLBuffer> bvi = (__bridge id<MTLBuffer>)vel_in.buf;
    id<MTLBuffer> bpo = (__bridge id<MTLBuffer>)pos_out.buf;
    id<MTLBuffer> bvo = (__bridge id<MTLBuffer>)vel_out.buf;
    id<MTLBuffer> boo = (__bridge id<MTLBuffer>)obs_out.buf;
    id<MTLBuffer> bso = stress_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)stress_out.buf
                            : cache->dummy_buf;
    size_t oso = stress_out.buf != NULL ? stress_out.off : 0u;

    float rc = (float)PL_WCA_RC_MUL * params->sigma_wca;
    uint32_t mc = 1u;
    if (params->eps_wca > 0.0f && params->box_len > 0.0f) {
        mc = (uint32_t)floorf(params->box_len / rc);
        if (mc < 1u) mc = 1u;
        if (mc > 8u) mc = 8u;
    }
    float gdt = params->gamma_lang * params->dt;
    float c1_ou = (params->gamma_lang > 0.0f)
                      ? (gdt > 88.0f ? 0.0f : expf(-gdt))
                      : 1.0f;
    float c2_ou =
        (params->gamma_lang > 0.0f && params->temp_kbt > 0.0f)
            ? sqrtf(fmaxf(0.0f, 1.0f - c1_ou * c1_ou) *
                    (params->temp_kbt / params->mass))
            : 0.0f;
    float inv_box = params->box_len > 0.0f ? (1.0f / params->box_len) : 0.0f;
    float inv_vol =
        params->box_len > 0.0f
            ? (1.0f / (params->box_len * params->box_len * params->box_len))
            : 1.0f;

    PlBsP kp = {
        params->n_chains, nb, params->n_steps, c0,
        c1, stress_out.buf != NULL ? 1u : 0u, want_stats ? 1u : 0u, mc,
        params->dt, 0.5f * params->dt, (0.5f * params->dt) / params->mass,
        params->mass,
        params->k_fene, params->r0_fene * params->r0_fene, params->k_harm,
        params->r0_harm,
        params->eps_wca, params->sigma_wca * params->sigma_wca, rc * rc,
        params->kappa_bend,
        params->gamma_lang, c1_ou, c2_ou, params->box_len,
        inv_box, inv_vol, (float)mc * inv_box, 0.0f,
        (uint32_t)params->seed, (uint32_t)(params->seed >> 32), 0u, 0u,
    };

    encode_init_stat(enc, cache, sc);
    if (use_sram) {
        size_t ncells = (size_t)mc * mc * mc;
        size_t sm_bytes = ((size_t)10u * nb + ncells) * sizeof(float);
        sm_bytes = (sm_bytes + 15u) & ~(size_t)15u;
        [enc setComputePipelineState:cache->pso[KP_BS_SRAM]];
        [enc setBuffer:bpi offset:pos_in.off atIndex:0u];
        [enc setBuffer:bvi offset:vel_in.off atIndex:1u];
        [enc setBuffer:bpo offset:pos_out.off atIndex:2u];
        [enc setBuffer:bvo offset:vel_out.off atIndex:3u];
        [enc setBuffer:boo offset:obs_out.off atIndex:4u];
        [enc setBuffer:bso offset:oso atIndex:5u];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:6u];
        [enc setBytes:&kp length:sizeof kp atIndex:7u];
        [enc setThreadgroupMemoryLength:sm_bytes atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(nc_g, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        uint32_t tot_f = nc_g * nb * 3u;
        [enc setComputePipelineState:cache->pso[KP_BS_DEV_INIT]];
        [enc setBuffer:bpi offset:pos_in.off atIndex:0u];
        [enc setBuffer:bvi offset:vel_in.off atIndex:1u];
        [enc setBuffer:bpo offset:pos_out.off atIndex:2u];
        [enc setBuffer:bvo offset:vel_out.off atIndex:3u];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:4u];
        [enc setBytes:&kp length:sizeof kp atIndex:5u];
        [enc dispatchThreads:MTLSizeMake(tot_f, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->pso[KP_BS_DEV_STEP]];
        [enc setBuffer:bpo offset:pos_out.off atIndex:0u];
        [enc setBuffer:bvo offset:vel_out.off atIndex:1u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:2u];
        [enc setBuffer:boo offset:obs_out.off atIndex:3u];
        [enc setBuffer:bso offset:oso atIndex:4u];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:5u];
        [enc setBytes:&kp length:sizeof kp atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(nc_g, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (want_stats) {
        size_t slice_off = pos_out.off + (size_t)c0 * nb * 3u * sizeof(float);
        encode_reduce_stats(enc, cache, bpo, slice_off, nc_g * nb * 3u, sc);
    }
    if (summary.buf != NULL) {
        PlSumP sp = {params->n_steps, nc_g, nc_g, 0u,
                     nb, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_scft_internal(
    bm_gpu_polymer *ctx, id<MTLCommandBuffer> mcb, BmPolymerScratch *sc,
    bm_polymer_buf wa_in, bm_polymer_buf wb_in, bm_polymer_buf wa_out,
    bm_polymer_buf wb_out, bm_polymer_buf phi_a_out, bm_polymer_buf phi_b_out,
    bm_polymer_buf metrics_out, bm_polymer_buf summary,
    const bm_polymer_scft_params *params, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const uint32_t nh = (nx >> 1) + 1u;
    const uint32_t ns = params->n_s;
    const uint32_t am = params->anderson_m;
    uint32_t na = 0u, nb = 0u;
    bm_polymer_scft_split_ns(ns, params->f_a, &na, &nb);

    const size_t ngrid = (size_t)nx * ny * nz;
    const size_t nhat = (size_t)nz * ny * nh;
    const size_t bg = ngrid * sizeof(float);
    const size_t btraj = (size_t)(ns + 1u) * bg;
    const size_t bhat = nhat * 2u * sizeof(float);
    const size_t bkern = nhat * sizeof(float);
    const size_t bhist = (am > 0u) ? ((size_t)am * 4u * bg) : 256u;

    const int use_sram_2d = (nz == 1u && nx <= 64u && ny <= 64u);
    const int use_dual_2d = (nz == 1u && !use_sram_2d && btraj <= (64ull << 20));
    const size_t b_and = (size_t)(8u + 64u * 44u) * 2u * sizeof(float);

    // Pre-allocate ALL scratch slots BEFORE opening compute encoder
    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:btraj] || // q_fwd traj
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:bhat * (use_dual_2d ? 2u : 1u)] || // q_hat
        ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:bkern * 2u] || // kern_a, kern_b
        ![sc ensurePrivSlot:PV_D device:ctx->dev bytes:bg * 2u] || // wp, wm
        ![sc ensurePrivSlot:PV_E device:ctx->dev bytes:bg * 2u] || // exp_wa, exp_wb
        ![sc ensurePrivSlot:PV_F device:ctx->dev bytes:bg * 2u] || // dp_cur, dm_cur
        ![sc ensurePrivSlot:PV_G device:ctx->dev bytes:bhist] ||   // anderson hist
        ![sc ensurePrivSlot:PV_H device:ctx->dev bytes:(size_t)(ns + 2u) * sizeof(uint32_t)] || // q_adj
        ![sc ensurePrivSlot:PV_I device:ctx->dev bytes:b_and] || // df2 and_buf
        ((use_sram_2d || use_dual_2d) &&
         ![sc ensurePrivSlot:PV_J device:ctx->dev bytes:btraj])) { // q_bwd traj
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    pl_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bwi = (__bridge id<MTLBuffer>)wa_in.buf;
    id<MTLBuffer> bbi = (__bridge id<MTLBuffer>)wb_in.buf;
    id<MTLBuffer> bwo = (__bridge id<MTLBuffer>)wa_out.buf;
    id<MTLBuffer> bbo = (__bridge id<MTLBuffer>)wb_out.buf;
    id<MTLBuffer> bpa = (__bridge id<MTLBuffer>)phi_a_out.buf;
    id<MTLBuffer> bpb = (__bridge id<MTLBuffer>)phi_b_out.buf;
    id<MTLBuffer> bmt = metrics_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)metrics_out.buf
                            : cache->dummy_buf;
    size_t omt = metrics_out.buf != NULL ? metrics_out.off : 0u;

    const float dsa = params->f_a / (float)na;
    const float dsb = (1.0f - params->f_a) / (float)nb;
    const float f_hom = params->chi_n * params->f_a * (1.0f - params->f_a);
    const uint32_t mx_len = nx >> 1;
    const uint32_t tw_xm_off = pl_tw_off_c2c(mx_len);
    const uint32_t tw_xh_off = pl_tw_off_half(nx);
    const uint32_t tw_y_off = pl_tw_off_c2c(ny);
    const uint32_t tw_z_off = (nz >= 4u) ? pl_tw_off_c2c(nz) : 0u;

    // Choose optimal rows_per_tg & TG thread count for X, Y, Z FFT passes
    const uint32_t R_x = (mx_len <= 32u) ? 8u : ((mx_len <= 64u) ? 4u : ((mx_len <= 128u) ? 2u : 1u));
    const uint32_t T_x = (mx_len <= 32u) ? (R_x * 16u) : ((mx_len <= 64u) ? (R_x * 32u) : 128u);
    const size_t sm_x = (size_t)R_x * ((mx_len + (mx_len >> 4) + 1u)) * 2u * sizeof(float);

    const uint32_t R_y = (ny <= 32u) ? 8u : ((ny <= 64u) ? 4u : ((ny <= 128u) ? 2u : 1u));
    const uint32_t T_y = (ny <= 32u) ? (R_y * 16u) : ((ny <= 64u) ? (R_y * 32u) : 128u);
    const size_t sm_y = (size_t)R_y * ((ny + (ny >> 4) + 1u)) * 2u * sizeof(float);

    const uint32_t R_z = (nz <= 16u) ? 8u : 4u;
    const uint32_t T_z = R_z * ((nz <= 32u) ? 16u : 32u);
    const size_t sm_z = (nz >= 4u)
                            ? ((size_t)R_z * ((nz + (nz >> 4) + 1u)) * 2u * sizeof(float))
                            : 64u;

    const uint32_t grid_tg = div_up((uint32_t)ngrid, 256u);
    const uint32_t bwd_init_tg = div_up((uint32_t)(ngrid > (ns + 1u) ? ngrid : (ns + 1u)), 256u);
    const uint32_t x_tg = div_up(ny * nz, R_x);
    const uint32_t y_tg = div_up(nh, R_y);
    const uint32_t z_tg = (nz > 1u) ? div_up(ny * nh, R_z) : 1u;

    PlScftP kp = {
        nx, ny, nz, nh,
        ns, na, nb, params->n_iters,
        am, 0u, 0u, 0u,
        R_x, want_stats ? 1u : 0u, metrics_out.buf != NULL ? 1u : 0u, 0u,
        params->f_a, params->chi_n, params->rg2, dsa,
        dsb, params->lx, params->ly, params->lz,
        params->mix_plus, params->mix_minus, params->tol, 0.0f,
        0.0f, 1.0f / (float)ngrid, f_hom, 0.0f,
    };

    encode_init_stat(enc, cache, sc);

    [enc setComputePipelineState:cache->pso[KP_SCFT_INIT]];
    [enc setBuffer:bwi offset:wa_in.off atIndex:0u];
    [enc setBuffer:bbi offset:wb_in.off atIndex:1u];
    [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:2u];
    [enc setBuffer:sc->_pv[PV_D] offset:bg atIndex:3u];
    [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:4u];
    [enc setBuffer:sc->_pv[PV_C] offset:bkern atIndex:5u];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:6u];
    [enc setBytes:&kp length:sizeof kp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(grid_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    for (uint32_t it = 0u; it < params->n_iters; it++) {
        kp.iter_cur = it;

        // 1. Prepare Boltzmann factors, q_traj[0] = 1, zero q_adj
        [enc setComputePipelineState:cache->pso[KP_SCFT_ITER_BEGIN]];
        [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:0u];
        [enc setBuffer:sc->_pv[PV_D] offset:bg atIndex:1u];
        [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:2u];
        [enc setBuffer:sc->_pv[PV_E] offset:bg atIndex:3u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:4u];
        [enc setBuffer:sc->_pv[PV_H] offset:0u atIndex:5u];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:6u];
        [enc setBytes:&kp length:sizeof kp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(grid_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (use_sram_2d) {
            // Single-dispatch full-2D TG-SRAM propagator (2 TGs: fwd + bwd in parallel!)
            if (nx == 64u && ny == 64u) {
                uint32_t mt = (uint32_t)cache->pso[KP_SCFT_PROP_64X64_SIMD].maxTotalThreadsPerThreadgroup;
                uint32_t t64 = (mt >= 1024u) ? 1024u : ((mt >= 512u) ? 512u : 256u);
                [enc setComputePipelineState:cache->pso[KP_SCFT_PROP_64X64_SIMD]];
                [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:0u];
                [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:1u];
                [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:2u];
                [enc setBuffer:sc->_pv[PV_J] offset:0u atIndex:3u];
                [enc setBuffer:cache->tw_c2c_buf offset:tw_xm_off atIndex:4u];
                [enc setBuffer:cache->tw_half_buf offset:tw_xh_off atIndex:5u];
                [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:6u];
                [enc setBuffer:sc->_sh_stat offset:0u atIndex:7u];
                [enc setBytes:&kp length:sizeof kp atIndex:8u];
                [enc dispatchThreadgroups:MTLSizeMake(2u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(t64, 1u, 1u)];
            } else {
                size_t sm_plane = ((size_t)ny * nh * 2u * sizeof(float) + 15u) & ~(size_t)15u;
                [enc setComputePipelineState:cache->pso[KP_SCFT_PROP_2D_SRAM]];
                [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:0u];
                [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:1u];
                [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:2u];
                [enc setBuffer:sc->_pv[PV_J] offset:0u atIndex:3u];
                [enc setBuffer:cache->tw_c2c_buf offset:tw_xm_off atIndex:4u];
                [enc setBuffer:cache->tw_half_buf offset:tw_xh_off atIndex:5u];
                [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:6u];
                [enc setBuffer:sc->_sh_stat offset:0u atIndex:7u];
                [enc setBytes:&kp length:sizeof kp atIndex:8u];
                [enc setThreadgroupMemoryLength:sm_plane atIndex:0u];
                [enc dispatchThreadgroups:MTLSizeMake(2u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }

            [enc setComputePipelineState:cache->pso[KP_SCFT_COMBINE_DENS]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_J] offset:0u atIndex:1u];
            [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:2u];
            [enc setBuffer:sc->_pv[PV_D] offset:bg atIndex:3u];
            [enc setBuffer:bpa offset:phi_a_out.off atIndex:4u];
            [enc setBuffer:bpb offset:phi_b_out.off atIndex:5u];
            [enc setBuffer:sc->_pv[PV_F] offset:0u atIndex:6u];
            [enc setBuffer:sc->_pv[PV_F] offset:bg atIndex:7u];
            [enc setBuffer:sc->_pv[PV_H] offset:0u atIndex:8u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:9u];
            [enc setBytes:&kp length:sizeof kp atIndex:10u];
            [enc dispatchThreadgroups:MTLSizeMake(grid_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else if (use_dual_2d) {
            // Dual-direction (grid.y = 2) parallel q_fwd + q_bwd 2D propagator!
            kp.rows_per_tg = R_x;
            [enc setComputePipelineState:cache->pso[KP_SCFT_X_R2C_DUAL]];
            [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:1u];
            [enc setBuffer:sc->_pv[PV_J] offset:0u atIndex:2u];
            [enc setBuffer:cache->tw_c2c_buf offset:tw_xm_off atIndex:3u];
            [enc setBuffer:cache->tw_half_buf offset:tw_xh_off atIndex:4u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:5u];
            [enc setBytes:&kp length:sizeof kp atIndex:6u];
            [enc setThreadgroupMemoryLength:sm_x atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(x_tg, 2u, 1u)
                threadsPerThreadgroup:MTLSizeMake(T_x, 1u, 1u)];

            for (uint32_t k = 0u; k < ns; k++) {
                kp.step_cur = k;
                kp.rows_per_tg = R_y;
                [enc setComputePipelineState:cache->pso[KP_SCFT_Y_DIFF_2D_DUAL]];
                [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:1u];
                [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:2u];
                [enc setBuffer:sc->_sh_stat offset:0u atIndex:3u];
                [enc setBytes:&kp length:sizeof kp atIndex:4u];
                [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
                [enc dispatchThreadgroups:MTLSizeMake(y_tg, 2u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(T_y, 1u, 1u)];

                kp.rows_per_tg = R_x;
                kp.mode = (k + 1u == ns) ? 1u : 0u;
                [enc setComputePipelineState:cache->pso[KP_SCFT_C2R_DUAL]];
                [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:1u];
                [enc setBuffer:sc->_pv[PV_A] offset:(size_t)(k + 1u) * bg atIndex:2u];
                [enc setBuffer:sc->_pv[PV_J] offset:(size_t)(k + 1u) * bg atIndex:3u];
                [enc setBuffer:cache->tw_c2c_buf offset:tw_xm_off atIndex:4u];
                [enc setBuffer:cache->tw_half_buf offset:tw_xh_off atIndex:5u];
                [enc setBuffer:sc->_sh_stat offset:0u atIndex:6u];
                [enc setBytes:&kp length:sizeof kp atIndex:7u];
                [enc setThreadgroupMemoryLength:sm_x atIndex:0u];
                [enc dispatchThreadgroups:MTLSizeMake(x_tg, 2u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(T_x, 1u, 1u)];
            }

            [enc setComputePipelineState:cache->pso[KP_SCFT_COMBINE_DENS]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_J] offset:0u atIndex:1u];
            [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:2u];
            [enc setBuffer:sc->_pv[PV_D] offset:bg atIndex:3u];
            [enc setBuffer:bpa offset:phi_a_out.off atIndex:4u];
            [enc setBuffer:bpb offset:phi_b_out.off atIndex:5u];
            [enc setBuffer:sc->_pv[PV_F] offset:0u atIndex:6u];
            [enc setBuffer:sc->_pv[PV_F] offset:bg atIndex:7u];
            [enc setBuffer:sc->_pv[PV_H] offset:0u atIndex:8u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:9u];
            [enc setBytes:&kp length:sizeof kp atIndex:10u];
            [enc dispatchThreadgroups:MTLSizeMake(grid_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            // 3D / large-2D sequential forward + backward propagator
            kp.rows_per_tg = R_x;
            [enc setComputePipelineState:cache->pso[KP_SCFT_X_R2C]];
            [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:1u];
            [enc setBuffer:cache->tw_c2c_buf offset:tw_xm_off atIndex:2u];
            [enc setBuffer:cache->tw_half_buf offset:tw_xh_off atIndex:3u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:4u];
            [enc setBytes:&kp length:sizeof kp atIndex:5u];
            [enc setThreadgroupMemoryLength:sm_x atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(x_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(T_x, 1u, 1u)];

            for (uint32_t k = 0u; k < ns; k++) {
                size_t off_k = (k < na) ? 0u : bkern;
                size_t off_ecur = (k < na) ? 0u : bg;
                size_t off_enxt = ((k + 1u) < na) ? 0u : bg;
                if (nz == 1u) {
                    kp.rows_per_tg = R_y;
                    [enc setComputePipelineState:cache->pso[KP_SCFT_Y_DIFF_2D]];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                    [enc setBuffer:sc->_pv[PV_C] offset:off_k atIndex:1u];
                    [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:2u];
                    [enc setBuffer:sc->_sh_stat offset:0u atIndex:3u];
                    [enc setBytes:&kp length:sizeof kp atIndex:4u];
                    [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
                    [enc dispatchThreadgroups:MTLSizeMake(y_tg, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(T_y, 1u, 1u)];
                } else {
                    kp.rows_per_tg = R_y; kp.mode = 0u;
                    [enc setComputePipelineState:cache->pso[KP_SCFT_Y_FFT_3D]];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                    [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:1u];
                    [enc setBuffer:sc->_sh_stat offset:0u atIndex:2u];
                    [enc setBytes:&kp length:sizeof kp atIndex:3u];
                    [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
                    [enc dispatchThreadgroups:MTLSizeMake(y_tg, nz, 1u)
                        threadsPerThreadgroup:MTLSizeMake(T_y, 1u, 1u)];

                    kp.rows_per_tg = R_z;
                    [enc setComputePipelineState:cache->pso[KP_SCFT_Z_DIFF_3D]];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                    [enc setBuffer:sc->_pv[PV_C] offset:off_k atIndex:1u];
                    [enc setBuffer:cache->tw_c2c_buf offset:tw_z_off atIndex:2u];
                    [enc setBuffer:sc->_sh_stat offset:0u atIndex:3u];
                    [enc setBytes:&kp length:sizeof kp atIndex:4u];
                    [enc setThreadgroupMemoryLength:sm_z atIndex:0u];
                    [enc dispatchThreadgroups:MTLSizeMake(z_tg, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(T_z, 1u, 1u)];

                    kp.rows_per_tg = R_y; kp.mode = 1u;
                    [enc setComputePipelineState:cache->pso[KP_SCFT_Y_FFT_3D]];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                    [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:1u];
                    [enc setBuffer:sc->_sh_stat offset:0u atIndex:2u];
                    [enc setBytes:&kp length:sizeof kp atIndex:3u];
                    [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
                    [enc dispatchThreadgroups:MTLSizeMake(y_tg, nz, 1u)
                        threadsPerThreadgroup:MTLSizeMake(T_y, 1u, 1u)];
                }

                kp.rows_per_tg = R_x;
                kp.mode = (k + 1u == ns) ? 1u : 0u;
                [enc setComputePipelineState:cache->pso[KP_SCFT_C2R_FWD]];
                [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                [enc setBuffer:sc->_pv[PV_E] offset:off_ecur atIndex:1u];
                [enc setBuffer:sc->_pv[PV_E] offset:off_enxt atIndex:2u];
                [enc setBuffer:sc->_pv[PV_A] offset:(size_t)(k + 1u) * bg atIndex:3u];
                [enc setBuffer:cache->tw_c2c_buf offset:tw_xm_off atIndex:4u];
                [enc setBuffer:cache->tw_half_buf offset:tw_xh_off atIndex:5u];
                [enc setBuffer:sc->_sh_stat offset:0u atIndex:6u];
                [enc setBytes:&kp length:sizeof kp atIndex:7u];
                [enc setThreadgroupMemoryLength:sm_x atIndex:0u];
                [enc dispatchThreadgroups:MTLSizeMake(x_tg, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(T_x, 1u, 1u)];
            }

            [enc setComputePipelineState:cache->pso[KP_SCFT_BWD_INIT]];
            [enc setBuffer:sc->_pv[PV_A] offset:(size_t)ns * bg atIndex:0u];
            [enc setBuffer:bpa offset:phi_a_out.off atIndex:1u];
            [enc setBuffer:bpb offset:phi_b_out.off atIndex:2u];
            [enc setBuffer:sc->_pv[PV_H] offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:4u];
            [enc setBytes:&kp length:sizeof kp atIndex:5u];
            [enc dispatchThreadgroups:MTLSizeMake(bwd_init_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            kp.rows_per_tg = R_x;
            [enc setComputePipelineState:cache->pso[KP_SCFT_X_R2C]];
            [enc setBuffer:sc->_pv[PV_E] offset:bg atIndex:0u];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:1u];
            [enc setBuffer:cache->tw_c2c_buf offset:tw_xm_off atIndex:2u];
            [enc setBuffer:cache->tw_half_buf offset:tw_xh_off atIndex:3u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:4u];
            [enc setBytes:&kp length:sizeof kp atIndex:5u];
            [enc setThreadgroupMemoryLength:sm_x atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(x_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(T_x, 1u, 1u)];

            for (uint32_t kp_s = 0u; kp_s < ns; kp_s++) {
                uint32_t k_dst = ns - 1u - kp_s;
                size_t off_k = (kp_s < nb) ? bkern : 0u;
                size_t off_ecur = (kp_s < nb) ? bg : 0u;
                size_t off_enxt = ((kp_s + 1u) < nb) ? bg : 0u;
                if (nz == 1u) {
                    kp.rows_per_tg = R_y;
                    [enc setComputePipelineState:cache->pso[KP_SCFT_Y_DIFF_2D]];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                    [enc setBuffer:sc->_pv[PV_C] offset:off_k atIndex:1u];
                    [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:2u];
                    [enc setBuffer:sc->_sh_stat offset:0u atIndex:3u];
                    [enc setBytes:&kp length:sizeof kp atIndex:4u];
                    [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
                    [enc dispatchThreadgroups:MTLSizeMake(y_tg, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(T_y, 1u, 1u)];
                } else {
                    kp.rows_per_tg = R_y; kp.mode = 0u;
                    [enc setComputePipelineState:cache->pso[KP_SCFT_Y_FFT_3D]];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                    [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:1u];
                    [enc setBuffer:sc->_sh_stat offset:0u atIndex:2u];
                    [enc setBytes:&kp length:sizeof kp atIndex:3u];
                    [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
                    [enc dispatchThreadgroups:MTLSizeMake(y_tg, nz, 1u)
                        threadsPerThreadgroup:MTLSizeMake(T_y, 1u, 1u)];

                    kp.rows_per_tg = R_z;
                    [enc setComputePipelineState:cache->pso[KP_SCFT_Z_DIFF_3D]];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                    [enc setBuffer:sc->_pv[PV_C] offset:off_k atIndex:1u];
                    [enc setBuffer:cache->tw_c2c_buf offset:tw_z_off atIndex:2u];
                    [enc setBuffer:sc->_sh_stat offset:0u atIndex:3u];
                    [enc setBytes:&kp length:sizeof kp atIndex:4u];
                    [enc setThreadgroupMemoryLength:sm_z atIndex:0u];
                    [enc dispatchThreadgroups:MTLSizeMake(z_tg, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(T_z, 1u, 1u)];

                    kp.rows_per_tg = R_y; kp.mode = 1u;
                    [enc setComputePipelineState:cache->pso[KP_SCFT_Y_FFT_3D]];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                    [enc setBuffer:cache->tw_c2c_buf offset:tw_y_off atIndex:1u];
                    [enc setBuffer:sc->_sh_stat offset:0u atIndex:2u];
                    [enc setBytes:&kp length:sizeof kp atIndex:3u];
                    [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
                    [enc dispatchThreadgroups:MTLSizeMake(y_tg, nz, 1u)
                        threadsPerThreadgroup:MTLSizeMake(T_y, 1u, 1u)];
                }

                float w_a = 0.0f, w_b = 0.0f;
                if (k_dst <= na) {
                    float mult = (k_dst == 0u || k_dst == na) ? 1.0f : ((k_dst & 1u) ? 4.0f : 2.0f);
                    w_a = (dsa / 3.0f) * mult;
                }
                if (k_dst >= na) {
                    uint32_t kb = k_dst - na;
                    float mult = (kb == 0u || kb == nb) ? 1.0f : ((kb & 1u) ? 4.0f : 2.0f);
                    w_b = (dsb / 3.0f) * mult;
                }
                kp.rows_per_tg = R_x;
                kp.mode = (kp_s + 1u == ns) ? 1u : 0u;
                kp.step_cur = k_dst;
                kp.w_a_cur = w_a;
                kp.w_b_cur = w_b;
                [enc setComputePipelineState:cache->pso[KP_SCFT_C2R_BWD]];
                [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
                [enc setBuffer:sc->_pv[PV_E] offset:off_ecur atIndex:1u];
                [enc setBuffer:sc->_pv[PV_E] offset:off_enxt atIndex:2u];
                [enc setBuffer:sc->_pv[PV_A] offset:(size_t)k_dst * bg atIndex:3u];
                [enc setBuffer:bpa offset:phi_a_out.off atIndex:4u];
                [enc setBuffer:bpb offset:phi_b_out.off atIndex:5u];
                [enc setBuffer:sc->_pv[PV_H] offset:0u atIndex:6u];
                [enc setBuffer:cache->tw_c2c_buf offset:tw_xm_off atIndex:7u];
                [enc setBuffer:cache->tw_half_buf offset:tw_xh_off atIndex:8u];
                [enc setBuffer:sc->_sh_stat offset:0u atIndex:9u];
                [enc setBytes:&kp length:sizeof kp atIndex:10u];
                [enc setThreadgroupMemoryLength:sm_x atIndex:0u];
                [enc dispatchThreadgroups:MTLSizeMake(x_tg, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(T_x, 1u, 1u)];
            }

            [enc setComputePipelineState:cache->pso[KP_SCFT_NORM_RES]];
            [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_D] offset:bg atIndex:1u];
            [enc setBuffer:bpa offset:phi_a_out.off atIndex:2u];
            [enc setBuffer:bpb offset:phi_b_out.off atIndex:3u];
            [enc setBuffer:sc->_pv[PV_F] offset:0u atIndex:4u];
            [enc setBuffer:sc->_pv[PV_F] offset:bg atIndex:5u];
            [enc setBuffer:sc->_pv[PV_H] offset:0u atIndex:6u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:7u];
            [enc setBytes:&kp length:sizeof kp atIndex:8u];
            [enc dispatchThreadgroups:MTLSizeMake(bwd_init_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        [enc setComputePipelineState:cache->pso[KP_SCFT_ITER_STATS]];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:0u];
        [enc setBuffer:sc->_pv[PV_H] offset:0u atIndex:1u];
        [enc setBytes:&kp length:sizeof kp atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        // 7. Deterministic Df2 Anderson Gram + Solve (when am > 0 && it >= 1)
        if (am > 0u && it >= 1u) {
            uint32_t n_and_tg = (grid_tg < 64u) ? grid_tg : 64u;
            kp.rows_per_tg = n_and_tg;
            [enc setComputePipelineState:cache->pso[KP_SCFT_AND_GRAM]];
            [enc setBuffer:sc->_pv[PV_F] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_F] offset:bg atIndex:1u];
            [enc setBuffer:sc->_pv[PV_G] offset:0u atIndex:2u];
            [enc setBuffer:sc->_pv[PV_I] offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:4u];
            [enc setBytes:&kp length:sizeof kp atIndex:5u];
            [enc dispatchThreadgroups:MTLSizeMake(n_and_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:cache->pso[KP_SCFT_AND_SOLVE]];
            [enc setBuffer:sc->_pv[PV_I] offset:0u atIndex:0u];
            [enc setBuffer:sc->_sh_stat offset:0u atIndex:1u];
            [enc setBytes:&kp length:sizeof kp atIndex:2u];
            [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        }

        // 8. Field update + zero-mean gauge centering of w_+
        [enc setComputePipelineState:cache->pso[KP_SCFT_FIELD_UPD]];
        [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:0u];
        [enc setBuffer:sc->_pv[PV_D] offset:bg atIndex:1u];
        [enc setBuffer:sc->_pv[PV_F] offset:0u atIndex:2u];
        [enc setBuffer:sc->_pv[PV_F] offset:bg atIndex:3u];
        [enc setBuffer:sc->_pv[PV_G] offset:0u atIndex:4u];
        [enc setBuffer:sc->_pv[PV_I] offset:0u atIndex:5u];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:6u];
        [enc setBytes:&kp length:sizeof kp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(grid_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->pso[KP_SCFT_CENTER_WP]];
        [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:0u];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:1u];
        [enc setBytes:&kp length:sizeof kp atIndex:2u];
        [enc dispatchThreads:MTLSizeMake((uint32_t)ngrid, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // Finalize wa_out, wb_out, metrics_out
    [enc setComputePipelineState:cache->pso[KP_SCFT_FINALIZE]];
    [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:0u];
    [enc setBuffer:sc->_pv[PV_D] offset:bg atIndex:1u];
    [enc setBuffer:bpa offset:phi_a_out.off atIndex:2u];
    [enc setBuffer:bpb offset:phi_b_out.off atIndex:3u];
    [enc setBuffer:bwo offset:wa_out.off atIndex:4u];
    [enc setBuffer:bbo offset:wb_out.off atIndex:5u];
    [enc setBuffer:bmt offset:omt atIndex:6u];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:7u];
    [enc setBytes:&kp length:sizeof kp atIndex:8u];
    [enc dispatchThreads:MTLSizeMake((uint32_t)ngrid, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_stats) {
        encode_reduce_stats(enc, cache, bpa, phi_a_out.off, (uint32_t)ngrid, sc);
    }
    if (summary.buf != NULL) {
        PlSumP sp = {params->n_iters, 1u, 1u, 1u,
                     na, nb, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_flory_range(
    bm_gpu_polymer *ctx, id<MTLCommandBuffer> mcb, BmPolymerScratch *sc,
    bm_polymer_buf phi_in, bm_polymer_buf n_chain_in, bm_polymer_buf chi_in,
    bm_polymer_buf thermo_out, bm_polymer_buf mu_out,
    bm_polymer_buf phi_alpha_out, bm_polymer_buf phi_beta_out,
    bm_polymer_buf hess_out, bm_polymer_buf summary,
    const bm_polymer_flory_params *params, uint32_t b0, uint32_t b1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    pl_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bpi = (__bridge id<MTLBuffer>)phi_in.buf;
    id<MTLBuffer> bni = (__bridge id<MTLBuffer>)n_chain_in.buf;
    id<MTLBuffer> bci = (__bridge id<MTLBuffer>)chi_in.buf;
    id<MTLBuffer> bto = (__bridge id<MTLBuffer>)thermo_out.buf;
    id<MTLBuffer> bmo = (__bridge id<MTLBuffer>)mu_out.buf;
    id<MTLBuffer> bpa = phi_alpha_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)phi_alpha_out.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bpb = phi_beta_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)phi_beta_out.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bho = hess_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)hess_out.buf
                            : cache->dummy_buf;
    size_t opa = phi_alpha_out.buf != NULL ? phi_alpha_out.off : 0u;
    size_t opb = phi_beta_out.buf != NULL ? phi_beta_out.off : 0u;
    size_t oho = hess_out.buf != NULL ? hess_out.off : 0u;

    const uint32_t m = params->n_comp;
    uint32_t mask = (phi_alpha_out.buf != NULL ? 1u : 0u) |
                    (phi_beta_out.buf != NULL ? 2u : 0u) |
                    (hess_out.buf != NULL ? 4u : 0u);
    encode_init_stat(enc, cache, sc);
    if (m == 4u) {
        PlFloryP kp = {
            params->n_batches, m, params->max_iters, b0,
            b1, mask, want_stats ? 1u : 0u, 0u,
            params->tol, 0.0f, 0.0f, 0.0f,
        };
        [enc setComputePipelineState:cache->pso[KP_FLORY_M4]];
        [enc setBuffer:bpi offset:phi_in.off atIndex:0u];
        [enc setBuffer:bni offset:n_chain_in.off atIndex:1u];
        [enc setBuffer:bci offset:chi_in.off atIndex:2u];
        [enc setBuffer:bto offset:thermo_out.off atIndex:3u];
        [enc setBuffer:bmo offset:mu_out.off atIndex:4u];
        [enc setBuffer:bpa offset:opa atIndex:5u];
        [enc setBuffer:bpb offset:opb atIndex:6u];
        [enc setBuffer:bho offset:oho atIndex:7u];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:8u];
        [enc setBytes:&kp length:sizeof kp atIndex:9u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(b1 - b0, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        uint32_t stride_sm = 7u * m + (m <= 6u ? 3u : 2u) * m * m;
        if ((stride_sm & 1u) == 0u) stride_sm += 1u; // odd stride -> zero bank conflicts
        // Fit strictly under 32 KiB TG-SRAM per threadgroup
        uint32_t max_tpg = 32768u / (stride_sm * (uint32_t)sizeof(float));
        uint32_t tpg = 64u;
        if (max_tpg < 64u) tpg = 32u;
        if (max_tpg < 32u) tpg = 16u;
        if (max_tpg < 16u) tpg = 8u;
        size_t sm_bytes = (size_t)tpg * stride_sm * sizeof(float);
        sm_bytes = (sm_bytes + 15u) & ~(size_t)15u;
        PlFloryP kp = {
            params->n_batches, m, params->max_iters, b0,
            b1, mask, want_stats ? 1u : 0u, stride_sm,
            params->tol, 0.0f, 0.0f, 0.0f,
        };
        [enc setComputePipelineState:cache->pso[KP_FLORY_SRAM]];
        [enc setBuffer:bpi offset:phi_in.off atIndex:0u];
        [enc setBuffer:bni offset:n_chain_in.off atIndex:1u];
        [enc setBuffer:bci offset:chi_in.off atIndex:2u];
        [enc setBuffer:bto offset:thermo_out.off atIndex:3u];
        [enc setBuffer:bmo offset:mu_out.off atIndex:4u];
        [enc setBuffer:bpa offset:opa atIndex:5u];
        [enc setBuffer:bpb offset:opb atIndex:6u];
        [enc setBuffer:bho offset:oho atIndex:7u];
        [enc setBuffer:sc->_sh_stat offset:0u atIndex:8u];
        [enc setBytes:&kp length:sizeof kp atIndex:9u];
        [enc setThreadgroupMemoryLength:sm_bytes atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(b1 - b0, tpg), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];
    }

    if (want_stats) {
        size_t slice_off = thermo_out.off + (size_t)b0 * 6u * sizeof(float);
        encode_reduce_stats(enc, cache, bto, slice_off, (b1 - b0) * 6u, sc);
    }
    if (summary.buf != NULL) {
        PlSumP sp = {params->max_iters, b1 - b0, b1 - b0, 1u,
                     0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_rheo_range(
    bm_gpu_polymer *ctx, id<MTLCommandBuffer> mcb, BmPolymerScratch *sc,
    bm_polymer_buf samples_in, bm_polymer_buf omega_in, bm_polymer_buf time_in,
    bm_polymer_buf gp_out, bm_polymer_buf gpp_out, bm_polymer_buf gt_out,
    bm_polymer_buf eta_star_out, bm_polymer_buf props_out,
    bm_polymer_buf summary, const bm_polymer_rheology_params *params,
    uint32_t s0, uint32_t s1, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    pl_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bsi = (__bridge id<MTLBuffer>)samples_in.buf;
    id<MTLBuffer> bwi = (__bridge id<MTLBuffer>)omega_in.buf;
    id<MTLBuffer> bti = (__bridge id<MTLBuffer>)time_in.buf;
    id<MTLBuffer> bgp = (__bridge id<MTLBuffer>)gp_out.buf;
    id<MTLBuffer> bgpp = (__bridge id<MTLBuffer>)gpp_out.buf;
    id<MTLBuffer> bgt = (__bridge id<MTLBuffer>)gt_out.buf;
    id<MTLBuffer> bes = eta_star_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)eta_star_out.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bpr = props_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)props_out.buf
                            : cache->dummy_buf;
    size_t oes = eta_star_out.buf != NULL ? eta_star_out.off : 0u;
    size_t opr = props_out.buf != NULL ? props_out.off : 0u;

    uint32_t mask = (eta_star_out.buf != NULL ? 1u : 0u) |
                    (props_out.buf != NULL ? 2u : 0u);
    PlRheoP kp = {
        params->n_samples, params->n_freqs, params->n_modes, s0,
        s1, mask, want_stats ? 1u : 0u, 0u,
    };

    encode_init_stat(enc, cache, sc);

    [enc setComputePipelineState:cache->pso[KP_RHEO_VAL_GRID]];
    [enc setBuffer:bwi offset:omega_in.off atIndex:0u];
    [enc setBuffer:bti offset:time_in.off atIndex:1u];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:2u];
    [enc setBytes:&kp length:sizeof kp atIndex:3u];
    [enc dispatchThreads:MTLSizeMake(params->n_freqs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    size_t sm_bytes = (size_t)params->n_modes * 3u * sizeof(float);
    sm_bytes = (sm_bytes + 15u) & ~(size_t)15u;
    [enc setComputePipelineState:cache->pso[KP_RHEO_EVAL]];
    [enc setBuffer:bsi offset:samples_in.off atIndex:0u];
    [enc setBuffer:bwi offset:omega_in.off atIndex:1u];
    [enc setBuffer:bti offset:time_in.off atIndex:2u];
    [enc setBuffer:bgp offset:gp_out.off atIndex:3u];
    [enc setBuffer:bgpp offset:gpp_out.off atIndex:4u];
    [enc setBuffer:bgt offset:gt_out.off atIndex:5u];
    [enc setBuffer:bes offset:oes atIndex:6u];
    [enc setBuffer:bpr offset:opr atIndex:7u];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:8u];
    [enc setBytes:&kp length:sizeof kp atIndex:9u];
    [enc setThreadgroupMemoryLength:sm_bytes atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(params->n_freqs, 256u), s1 - s0, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_stats) {
        size_t slice_off = gp_out.off + (size_t)s0 * params->n_freqs * sizeof(float);
        encode_reduce_stats(enc, cache, bgp, slice_off,
                            (s1 - s0) * params->n_freqs, sc);
    }
    if (summary.buf != NULL) {
        uint32_t denom = (s1 - s0) * params->n_freqs;
        PlSumP sp = {params->n_modes, denom, denom, 0u,
                     params->n_freqs, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_wlc_range(
    bm_gpu_polymer *ctx, id<MTLCommandBuffer> mcb, BmPolymerScratch *sc,
    bm_polymer_buf query_x_in, bm_polymer_buf query_f_in,
    bm_polymer_buf point_params_in, bm_polymer_buf force_out,
    bm_polymer_buf ext_inv_out, bm_polymer_buf compliance_out,
    bm_polymer_buf work_out, bm_polymer_buf lp_eff_out, bm_polymer_buf summary,
    const bm_polymer_wlc_params *params, uint32_t i0, uint32_t i1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    pl_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bqx = (__bridge id<MTLBuffer>)query_x_in.buf;
    id<MTLBuffer> bqf = (ext_inv_out.buf != NULL && query_f_in.buf != NULL)
                            ? (__bridge id<MTLBuffer>)query_f_in.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bpp = point_params_in.buf != NULL
                            ? (__bridge id<MTLBuffer>)point_params_in.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bfo = (__bridge id<MTLBuffer>)force_out.buf;
    id<MTLBuffer> beo = ext_inv_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)ext_inv_out.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bco = compliance_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)compliance_out.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bwo = work_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)work_out.buf
                            : cache->dummy_buf;
    id<MTLBuffer> blo = lp_eff_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)lp_eff_out.buf
                            : cache->dummy_buf;
    size_t oqf = (ext_inv_out.buf != NULL && query_f_in.buf != NULL) ? query_f_in.off : 0u;
    size_t opp = point_params_in.buf != NULL ? point_params_in.off : 0u;
    size_t oeo = ext_inv_out.buf != NULL ? ext_inv_out.off : 0u;
    size_t oco = compliance_out.buf != NULL ? compliance_out.off : 0u;
    size_t owo = work_out.buf != NULL ? work_out.off : 0u;
    size_t olo = lp_eff_out.buf != NULL ? lp_eff_out.off : 0u;

    uint32_t mask = (point_params_in.buf != NULL ? 1u : 0u) |
                    (ext_inv_out.buf != NULL ? 2u : 0u) |
                    (compliance_out.buf != NULL ? 4u : 0u) |
                    (work_out.buf != NULL ? 8u : 0u) |
                    (lp_eff_out.buf != NULL ? 16u : 0u);
    PlWlcP kp = {
        params->n_points, params->model, i0, i1,
        mask, want_stats ? 1u : 0u, 0u, 0u,
        params->kbt, params->l_p0, params->contour_len, params->k_stretch,
        params->l_bjerrum, params->charge_spacing, params->kappa_debye, 0.0f,
    };

    encode_init_stat(enc, cache, sc);
    [enc setComputePipelineState:cache->pso[KP_WLC_EVAL]];
    [enc setBuffer:bqx offset:query_x_in.off atIndex:0u];
    [enc setBuffer:bqf offset:oqf atIndex:1u];
    [enc setBuffer:bpp offset:opp atIndex:2u];
    [enc setBuffer:bfo offset:force_out.off atIndex:3u];
    [enc setBuffer:beo offset:oeo atIndex:4u];
    [enc setBuffer:bco offset:oco atIndex:5u];
    [enc setBuffer:bwo offset:owo atIndex:6u];
    [enc setBuffer:blo offset:olo atIndex:7u];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:8u];
    [enc setBytes:&kp length:sizeof kp atIndex:9u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(i1 - i0, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_stats) {
        size_t slice_off = force_out.off + (size_t)i0 * sizeof(float);
        encode_reduce_stats(enc, cache, bfo, slice_off, i1 - i0, sc);
    }
    if (summary.buf != NULL) {
        PlSumP sp = {1u, i1 - i0, ext_inv_out.buf != NULL ? (i1 - i0) : 1u, 0u,
                     params->model, 0u, 0u, 0u, 0.0f,
                     ext_inv_out.buf == NULL ? 1u : 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_const_range(
    bm_gpu_polymer *ctx, id<MTLCommandBuffer> mcb, BmPolymerScratch *sc,
    bm_polymer_buf a_init_in, bm_polymer_buf flow_in, bm_polymer_buf mat_in,
    bm_polymer_buf a_out, bm_polymer_buf stress_out, bm_polymer_buf obs_out,
    bm_polymer_buf history_out, bm_polymer_buf summary,
    const bm_polymer_constitutive_params *params, uint32_t t0, uint32_t t1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    pl_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bai = (__bridge id<MTLBuffer>)a_init_in.buf;
    id<MTLBuffer> bfl = (__bridge id<MTLBuffer>)flow_in.buf;
    id<MTLBuffer> bmt = (__bridge id<MTLBuffer>)mat_in.buf;
    id<MTLBuffer> bao = (__bridge id<MTLBuffer>)a_out.buf;
    id<MTLBuffer> bso = (__bridge id<MTLBuffer>)stress_out.buf;
    id<MTLBuffer> boo = obs_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)obs_out.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bho = history_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)history_out.buf
                            : cache->dummy_buf;
    size_t ooo = obs_out.buf != NULL ? obs_out.off : 0u;
    size_t oho = history_out.buf != NULL ? history_out.off : 0u;

    uint32_t mask = (obs_out.buf != NULL ? 1u : 0u) |
                    (history_out.buf != NULL ? 2u : 0u);
    PlConstP kp = {
        params->n_traj, params->n_steps, t0, t1,
        mask, want_stats ? 1u : 0u, 0u, 0u,
        params->dt, 0.0f, 0.0f, 0.0f,
    };

    encode_init_stat(enc, cache, sc);
    [enc setComputePipelineState:cache->pso[KP_CONST_EVAL]];
    [enc setBuffer:bai offset:a_init_in.off atIndex:0u];
    [enc setBuffer:bfl offset:flow_in.off atIndex:1u];
    [enc setBuffer:bmt offset:mat_in.off atIndex:2u];
    [enc setBuffer:bao offset:a_out.off atIndex:3u];
    [enc setBuffer:bso offset:stress_out.off atIndex:4u];
    [enc setBuffer:boo offset:ooo atIndex:5u];
    [enc setBuffer:bho offset:oho atIndex:6u];
    [enc setBuffer:sc->_sh_stat offset:0u atIndex:7u];
    [enc setBytes:&kp length:sizeof kp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(t1 - t0, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_stats) {
        size_t slice_off = stress_out.off + (size_t)t0 * 6u * sizeof(float);
        encode_reduce_stats(enc, cache, bso, slice_off, (t1 - t0) * 6u, sc);
    }
    if (summary.buf != NULL) {
        PlSumP sp = {params->n_steps, t1 - t0, t1 - t0, 0u,
                     0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (All 6 Pillars)
// ---------------------------------------------------------------------------

bm_status bm_gpu_polymer_beadspring_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf pos_in, bm_polymer_buf vel_in,
    bm_polymer_buf pos_out, bm_polymer_buf vel_out, bm_polymer_buf obs_out,
    bm_polymer_buf stress_out, bm_polymer_buf summary,
    const bm_polymer_beadspring_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_bs_bufs(ctx, pos_in, vel_in, pos_out, vel_out,
                                    obs_out, stress_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_bs_range(ctx, mcb, sc, pos_in, vel_in, pos_out, vel_out,
                         obs_out, stress_out, summary, params, 0u,
                         params->n_chains, summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_polymer_scft_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf wa_in, bm_polymer_buf wb_in,
    bm_polymer_buf wa_out, bm_polymer_buf wb_out, bm_polymer_buf phi_a_out,
    bm_polymer_buf phi_b_out, bm_polymer_buf metrics_out,
    bm_polymer_buf summary, const bm_polymer_scft_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_scft_bufs(ctx, wa_in, wb_in, wa_out, wb_out,
                                      phi_a_out, phi_b_out, metrics_out,
                                      summary, params, NULL);
    if (st != BM_OK) return st;
    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_scft_internal(ctx, mcb, sc, wa_in, wb_in, wa_out, wb_out,
                              phi_a_out, phi_b_out, metrics_out, summary,
                              params, summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_polymer_flory_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf phi_in,
    bm_polymer_buf n_chain_in, bm_polymer_buf chi_in, bm_polymer_buf thermo_out,
    bm_polymer_buf mu_out, bm_polymer_buf phi_alpha_out,
    bm_polymer_buf phi_beta_out, bm_polymer_buf hess_out,
    bm_polymer_buf summary, const bm_polymer_flory_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_flory_bufs(ctx, phi_in, n_chain_in, chi_in,
                                       thermo_out, mu_out, phi_alpha_out,
                                       phi_beta_out, hess_out, summary, params,
                                       NULL);
    if (st != BM_OK) return st;
    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_flory_range(ctx, mcb, sc, phi_in, n_chain_in, chi_in,
                            thermo_out, mu_out, phi_alpha_out, phi_beta_out,
                            hess_out, summary, params, 0u, params->n_batches,
                            summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_polymer_rheology_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf samples_in,
    bm_polymer_buf omega_in, bm_polymer_buf time_in, bm_polymer_buf gp_out,
    bm_polymer_buf gpp_out, bm_polymer_buf gt_out, bm_polymer_buf eta_star_out,
    bm_polymer_buf props_out, bm_polymer_buf summary,
    const bm_polymer_rheology_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_rheo_bufs(ctx, samples_in, omega_in, time_in,
                                      gp_out, gpp_out, gt_out, eta_star_out,
                                      props_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_rheo_range(ctx, mcb, sc, samples_in, omega_in, time_in, gp_out,
                           gpp_out, gt_out, eta_star_out, props_out, summary,
                           params, 0u, params->n_samples, summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_polymer_wlc_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf query_x_in,
    bm_polymer_buf query_f_in, bm_polymer_buf point_params_in,
    bm_polymer_buf force_out, bm_polymer_buf ext_inv_out,
    bm_polymer_buf compliance_out, bm_polymer_buf work_out,
    bm_polymer_buf lp_eff_out, bm_polymer_buf summary,
    const bm_polymer_wlc_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_wlc_bufs(ctx, query_x_in, query_f_in,
                                     point_params_in, force_out, ext_inv_out,
                                     compliance_out, work_out, lp_eff_out,
                                     summary, params, NULL);
    if (st != BM_OK) return st;
    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_wlc_range(ctx, mcb, sc, query_x_in, query_f_in, point_params_in,
                          force_out, ext_inv_out, compliance_out, work_out,
                          lp_eff_out, summary, params, 0u, params->n_points,
                          summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_polymer_constitutive_f32_encode(
    bm_gpu_polymer *ctx, void *cb, bm_polymer_buf a_init_in,
    bm_polymer_buf flow_in, bm_polymer_buf mat_in, bm_polymer_buf a_out,
    bm_polymer_buf stress_out, bm_polymer_buf obs_out,
    bm_polymer_buf history_out, bm_polymer_buf summary,
    const bm_polymer_constitutive_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_const_bufs(ctx, a_init_in, flow_in, mat_in, a_out,
                                       stress_out, obs_out, history_out,
                                       summary, params, NULL);
    if (st != BM_OK) return st;
    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_const_range(ctx, mcb, sc, a_init_in, flow_in, mat_in, a_out,
                            stress_out, obs_out, history_out, summary, params,
                            0u, params->n_traj, summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Public Synchronous APIs (AUTO / GPU / CPU / HETERO) — All 6 Pillars
// ---------------------------------------------------------------------------

bm_status bm_gpu_polymer_beadspring_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf pos_in, bm_polymer_buf vel_in,
    bm_polymer_buf pos_out, bm_polymer_buf vel_out, bm_polymer_buf obs_out,
    bm_polymer_buf stress_out, const bm_polymer_beadspring_params *params,
    bm_polymer_info *info)
{
    int any_priv = 0;
    bm_polymer_buf no_sum = {NULL, 0u};
    bm_status st = validate_bs_bufs(ctx, pos_in, vel_in, pos_out, vel_out,
                                    obs_out, stress_out, no_sum, params,
                                    &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_POLYMER_CPU || ctx->mode == BM_POLYMER_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t nc = params->n_chains, nb = params->n_beads;
    bm_polymer_mode eff = ctx->mode;
    if (eff == BM_POLYMER_AUTO) {
        if (any_priv) eff = BM_POLYMER_GPU;
        else if ((uint64_t)nc * nb * (params->n_steps + 1u) < 32768ull)
            eff = BM_POLYMER_CPU;
        else eff = BM_POLYMER_HETERO;
    }

    if (eff == BM_POLYMER_CPU) {
        return bm_cpu_polymer_beadspring_f32(
            shared_f32_ro(pos_in), shared_f32_ro(vel_in),
            shared_f32_rw(pos_out), shared_f32_rw(vel_out),
            shared_f32_rw(obs_out), shared_f32_rw(stress_out), params, info);
    }

    const uint64_t hkey =
        pl_hetero_key(1u, nc, nb, params->n_steps ^ (stress_out.buf ? 0x10000u : 0u));
    int probe = 0, has_ov = 0;
    uint32_t split = nc;
    if (eff == BM_POLYMER_HETERO) {
        double frac = hetero_choose_frac(ctx, hkey, &probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t c0 = bm_cpu_now_ns();
            st = bm_cpu_polymer_beadspring_f32(
                shared_f32_ro(pos_in), shared_f32_ro(vel_in),
                shared_f32_rw(pos_out), shared_f32_rw(vel_out),
                shared_f32_rw(obs_out), shared_f32_rw(stress_out), params, info);
            uint64_t c1 = bm_cpu_now_ns();
            if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nc, c1 - c0, 0);
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = nc;
        } else {
            const pl_out_stride outs[4] = {
                {pos_out, (uint64_t)nb * 3u * sizeof(float)},
                {vel_out, (uint64_t)nb * 3u * sizeof(float)},
                {obs_out, 8u * sizeof(float)},
                {stress_out, 6u * sizeof(float)},
            };
            split = choose_aligned_split_multi(nc, frac, outs, 4u);
            if (split == 0u) split = nc;
        }
    }

    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_POLYMER_HETERO) || want_stats;
    uint64_t t_sub = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_bs_range(ctx, cb, sc, pos_in, vel_in, pos_out, vel_out, obs_out,
                         stress_out, no_sum, params, 0u, split, want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint64_t c_ns = 0ull;
    if (split < nc) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_polymer_cpu_beadspring_range(
            shared_f32_ro(pos_in), shared_f32_ro(vel_in),
            shared_f32_rw(pos_out), shared_f32_rw(vel_out),
            shared_f32_rw(obs_out), shared_f32_rw(stress_out), params, split,
            nc, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL);
        if (need_time) c_ns = bm_cpu_now_ns() - tc0;
    }

    uint64_t g_ns = 0ull;
    int gpu_done = 0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_sub, need_time ? &g_ns : NULL,
                                  &gpu_done, want_stats);

    PlStatHost sh;
    memcpy(&sh, sc->_sh_stat.contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_POLYMER_HETERO) {
        hetero_record(ctx, hkey, probe, split, g_ns, nc - split, c_ns, gpu_done);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = nc - split;
        info->iterations = params->n_steps;
        info->counts[0] = nb;
        info->total_value = ((double)sh.total + c_tot) / (double)nc;
        info->aux_value = ((double)sh.aux + c_aux) / (double)nc;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)nc * nb * 3u);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = (double)g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_polymer_scft_f32(bm_gpu_polymer *ctx, bm_polymer_buf wa_in,
                                  bm_polymer_buf wb_in, bm_polymer_buf wa_out,
                                  bm_polymer_buf wb_out,
                                  bm_polymer_buf phi_a_out,
                                  bm_polymer_buf phi_b_out,
                                  bm_polymer_buf metrics_out,
                                  const bm_polymer_scft_params *params,
                                  bm_polymer_info *info)
{
    int any_priv = 0;
    bm_polymer_buf no_sum = {NULL, 0u};
    bm_status st = validate_scft_bufs(ctx, wa_in, wb_in, wa_out, wb_out,
                                      phi_a_out, phi_b_out, metrics_out, no_sum,
                                      params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_POLYMER_CPU || ctx->mode == BM_POLYMER_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (ctx->mode == BM_POLYMER_CPU) {
        return bm_cpu_polymer_scft_f32(
            shared_f32_ro(wa_in), shared_f32_ro(wb_in), shared_f32_rw(wa_out),
            shared_f32_rw(wb_out), shared_f32_rw(phi_a_out),
            shared_f32_rw(phi_b_out), shared_f32_rw(metrics_out), params, info);
    }

    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    st = encode_scft_internal(ctx, cb, sc, wa_in, wb_in, wa_out, wb_out,
                              phi_a_out, phi_b_out, metrics_out, no_sum, params,
                              want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    uint64_t g_ns = 0ull;
    bm_status w_st = wait_cb_spin(cb, sc, sig, 0ull, want_stats ? &g_ns : NULL,
                                  NULL, want_stats);

    PlStatHost sh;
    memcpy(&sh, sc->_sh_stat.contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    if (g_st != BM_OK) return g_st;

    if (info != NULL) {
        const size_t ngrid = (size_t)params->nx * params->ny * params->nz;
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)ngrid;
        info->iterations = sh.iters_done;
        info->counts[0] = sh.counts[0];
        info->counts[1] = sh.counts[1];
        info->total_value = (double)sh.total;
        info->aux_value = (double)sh.aux;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, 0.0, 0.0, ngrid);
        info->output_peak = (double)sh.peak;
        info->gpu_ns = (double)g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_polymer_flory_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf phi_in, bm_polymer_buf n_chain_in,
    bm_polymer_buf chi_in, bm_polymer_buf thermo_out, bm_polymer_buf mu_out,
    bm_polymer_buf phi_alpha_out, bm_polymer_buf phi_beta_out,
    bm_polymer_buf hess_out, const bm_polymer_flory_params *params,
    bm_polymer_info *info)
{
    int any_priv = 0;
    bm_polymer_buf no_sum = {NULL, 0u};
    bm_status st = validate_flory_bufs(ctx, phi_in, n_chain_in, chi_in,
                                       thermo_out, mu_out, phi_alpha_out,
                                       phi_beta_out, hess_out, no_sum, params,
                                       &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_POLYMER_CPU || ctx->mode == BM_POLYMER_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t nb = params->n_batches, m = params->n_comp, d = m - 1u;
    bm_polymer_mode eff = ctx->mode;
    if (eff == BM_POLYMER_AUTO) {
        if (any_priv) eff = BM_POLYMER_GPU;
        else if ((uint64_t)nb * m < 2048ull) eff = BM_POLYMER_CPU;
        else eff = BM_POLYMER_HETERO;
    }
    if (eff == BM_POLYMER_CPU) {
        return bm_cpu_polymer_flory_f32(
            shared_f32_ro(phi_in), shared_f32_ro(n_chain_in),
            shared_f32_ro(chi_in), shared_f32_rw(thermo_out),
            shared_f32_rw(mu_out), shared_f32_rw(phi_alpha_out),
            shared_f32_rw(phi_beta_out), shared_f32_rw(hess_out), params, info);
    }

    const uint32_t opt_bits = (phi_alpha_out.buf ? 1u : 0u) |
                              (phi_beta_out.buf ? 2u : 0u) |
                              (hess_out.buf ? 4u : 0u);
    const uint64_t hkey =
        pl_hetero_key(3u, nb, m, params->max_iters ^ (opt_bits << 16));
    int probe = 0, has_ov = 0;
    uint32_t split = nb;
    if (eff == BM_POLYMER_HETERO) {
        double frac = hetero_choose_frac(ctx, hkey, &probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t c0 = bm_cpu_now_ns();
            st = bm_cpu_polymer_flory_f32(
                shared_f32_ro(phi_in), shared_f32_ro(n_chain_in),
                shared_f32_ro(chi_in), shared_f32_rw(thermo_out),
                shared_f32_rw(mu_out), shared_f32_rw(phi_alpha_out),
                shared_f32_rw(phi_beta_out), shared_f32_rw(hess_out), params,
                info);
            uint64_t c1 = bm_cpu_now_ns();
            if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nb, c1 - c0, 0);
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = nb;
        } else {
            const pl_out_stride outs[5] = {
                {thermo_out, 6u * sizeof(float)},
                {mu_out, (uint64_t)m * sizeof(float)},
                {phi_alpha_out, (uint64_t)m * sizeof(float)},
                {phi_beta_out, (uint64_t)m * sizeof(float)},
                {hess_out, (uint64_t)d * d * sizeof(float)},
            };
            split = choose_aligned_split_multi(nb, frac, outs, 5u);
            if (split == 0u) split = nb;
        }
    }

    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_POLYMER_HETERO) || want_stats;
    uint64_t t_sub = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_flory_range(ctx, cb, sc, phi_in, n_chain_in, chi_in, thermo_out,
                            mu_out, phi_alpha_out, phi_beta_out, hess_out,
                            no_sum, params, 0u, split, want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint32_t c_2ph = 0u, c_sp = 0u;
    uint64_t c_ns = 0ull;
    if (split < nb) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_polymer_cpu_flory_range(
            shared_f32_ro(phi_in), shared_f32_ro(n_chain_in),
            shared_f32_ro(chi_in), shared_f32_rw(thermo_out),
            shared_f32_rw(mu_out), shared_f32_rw(phi_alpha_out),
            shared_f32_rw(phi_beta_out), shared_f32_rw(hess_out), params, split,
            nb, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL, want_stats ? &c_2ph : NULL,
            want_stats ? &c_sp : NULL);
        if (need_time) c_ns = bm_cpu_now_ns() - tc0;
    }

    uint64_t g_ns = 0ull;
    int gpu_done = 0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_sub, need_time ? &g_ns : NULL,
                                  &gpu_done, want_stats);

    PlStatHost sh;
    memcpy(&sh, sc->_sh_stat.contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_POLYMER_HETERO) {
        hetero_record(ctx, hkey, probe, split, g_ns, nb - split, c_ns, gpu_done);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = nb - split;
        info->iterations = params->max_iters;
        info->counts[0] = sh.counts[0] + c_2ph;
        info->counts[1] = sh.counts[1] + c_sp;
        info->total_value = ((double)sh.total + c_tot) / (double)nb;
        info->aux_value = ((double)sh.aux + c_aux) / (double)nb;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)nb * 6u);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = (double)g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_polymer_rheology_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf samples_in, bm_polymer_buf omega_in,
    bm_polymer_buf time_in, bm_polymer_buf gp_out, bm_polymer_buf gpp_out,
    bm_polymer_buf gt_out, bm_polymer_buf eta_star_out,
    bm_polymer_buf props_out, const bm_polymer_rheology_params *params,
    bm_polymer_info *info)
{
    int any_priv = 0;
    bm_polymer_buf no_sum = {NULL, 0u};
    bm_status st = validate_rheo_bufs(ctx, samples_in, omega_in, time_in,
                                      gp_out, gpp_out, gt_out, eta_star_out,
                                      props_out, no_sum, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_POLYMER_CPU || ctx->mode == BM_POLYMER_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t ns = params->n_samples, nf = params->n_freqs;
    bm_polymer_mode eff = ctx->mode;
    if (eff == BM_POLYMER_AUTO) {
        if (any_priv) eff = BM_POLYMER_GPU;
        else if ((uint64_t)ns * nf * params->n_modes < 262144ull)
            eff = BM_POLYMER_CPU;
        else eff = BM_POLYMER_HETERO;
    }
    if (eff == BM_POLYMER_CPU) {
        return bm_cpu_polymer_rheology_f32(
            shared_f32_ro(samples_in), shared_f32_ro(omega_in),
            shared_f32_ro(time_in), shared_f32_rw(gp_out),
            shared_f32_rw(gpp_out), shared_f32_rw(gt_out),
            shared_f32_rw(eta_star_out), shared_f32_rw(props_out), params, info);
    }

    const uint32_t opt_bits =
        (eta_star_out.buf ? 1u : 0u) | (props_out.buf ? 2u : 0u);
    const uint64_t hkey =
        pl_hetero_key(4u, ns, nf, params->n_modes ^ (opt_bits << 16));
    int probe = 0, has_ov = 0;
    uint32_t split = ns;
    if (eff == BM_POLYMER_HETERO) {
        double frac = hetero_choose_frac(ctx, hkey, &probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t c0 = bm_cpu_now_ns();
            st = bm_cpu_polymer_rheology_f32(
                shared_f32_ro(samples_in), shared_f32_ro(omega_in),
                shared_f32_ro(time_in), shared_f32_rw(gp_out),
                shared_f32_rw(gpp_out), shared_f32_rw(gt_out),
                shared_f32_rw(eta_star_out), shared_f32_rw(props_out), params,
                info);
            uint64_t c1 = bm_cpu_now_ns();
            if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, ns, c1 - c0, 0);
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = ns;
        } else {
            const pl_out_stride outs[5] = {
                {gp_out, (uint64_t)nf * sizeof(float)},
                {gpp_out, (uint64_t)nf * sizeof(float)},
                {gt_out, (uint64_t)nf * sizeof(float)},
                {eta_star_out, (uint64_t)nf * sizeof(float)},
                {props_out, 4u * sizeof(float)},
            };
            split = choose_aligned_split_multi(ns, frac, outs, 5u);
            if (split == 0u) split = ns;
        }
    }

    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_POLYMER_HETERO) || want_stats;
    uint64_t t_sub = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_rheo_range(ctx, cb, sc, samples_in, omega_in, time_in, gp_out,
                           gpp_out, gt_out, eta_star_out, props_out, no_sum,
                           params, 0u, split, want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint64_t c_ns = 0ull;
    if (split < ns) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_polymer_cpu_rheology_range(
            shared_f32_ro(samples_in), shared_f32_ro(omega_in),
            shared_f32_ro(time_in), shared_f32_rw(gp_out),
            shared_f32_rw(gpp_out), shared_f32_rw(gt_out),
            shared_f32_rw(eta_star_out), shared_f32_rw(props_out), params,
            split, ns, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL);
        if (need_time) c_ns = bm_cpu_now_ns() - tc0;
    }

    uint64_t g_ns = 0ull;
    int gpu_done = 0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_sub, need_time ? &g_ns : NULL,
                                  &gpu_done, want_stats);

    PlStatHost sh;
    memcpy(&sh, sc->_sh_stat.contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_POLYMER_HETERO) {
        hetero_record(ctx, hkey, probe, split, g_ns, ns - split, c_ns, gpu_done);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = ns - split;
        info->iterations = params->n_modes;
        info->counts[0] = nf;
        double denom = (double)ns * (double)nf;
        info->total_value = ((double)sh.total + c_tot) / denom;
        info->aux_value = ((double)sh.aux + c_aux) / denom;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)ns * nf);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = (double)g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_polymer_wlc_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf query_x_in, bm_polymer_buf query_f_in,
    bm_polymer_buf point_params_in, bm_polymer_buf force_out,
    bm_polymer_buf ext_inv_out, bm_polymer_buf compliance_out,
    bm_polymer_buf work_out, bm_polymer_buf lp_eff_out,
    const bm_polymer_wlc_params *params, bm_polymer_info *info)
{
    int any_priv = 0;
    bm_polymer_buf no_sum = {NULL, 0u};
    bm_status st = validate_wlc_bufs(ctx, query_x_in, query_f_in,
                                     point_params_in, force_out, ext_inv_out,
                                     compliance_out, work_out, lp_eff_out,
                                     no_sum, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_POLYMER_CPU || ctx->mode == BM_POLYMER_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t np = params->n_points;
    bm_polymer_mode eff = ctx->mode;
    if (eff == BM_POLYMER_AUTO) {
        if (any_priv) eff = BM_POLYMER_GPU;
        else if (np < 32768u) eff = BM_POLYMER_CPU;
        else eff = BM_POLYMER_HETERO;
    }
    if (eff == BM_POLYMER_CPU) {
        return bm_cpu_polymer_wlc_f32(
            shared_f32_ro(query_x_in),
            ext_inv_out.buf != NULL ? shared_f32_ro(query_f_in) : NULL,
            shared_f32_ro(point_params_in), shared_f32_rw(force_out),
            shared_f32_rw(ext_inv_out), shared_f32_rw(compliance_out),
            shared_f32_rw(work_out), shared_f32_rw(lp_eff_out), params, info);
    }

    const uint32_t opt_bits = (point_params_in.buf ? 1u : 0u) |
                              (ext_inv_out.buf ? 2u : 0u) |
                              (compliance_out.buf ? 4u : 0u) |
                              (work_out.buf ? 8u : 0u) |
                              (lp_eff_out.buf ? 16u : 0u);
    const uint64_t hkey = pl_hetero_key(5u, np, params->model, opt_bits);
    int probe = 0, has_ov = 0;
    uint32_t split = np;
    if (eff == BM_POLYMER_HETERO) {
        double frac = hetero_choose_frac(ctx, hkey, &probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t c0 = bm_cpu_now_ns();
            st = bm_cpu_polymer_wlc_f32(
                shared_f32_ro(query_x_in),
                ext_inv_out.buf != NULL ? shared_f32_ro(query_f_in) : NULL,
                shared_f32_ro(point_params_in), shared_f32_rw(force_out),
                shared_f32_rw(ext_inv_out), shared_f32_rw(compliance_out),
                shared_f32_rw(work_out), shared_f32_rw(lp_eff_out), params,
                info);
            uint64_t c1 = bm_cpu_now_ns();
            if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, np, c1 - c0, 0);
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = np;
        } else {
            const pl_out_stride outs[5] = {
                {force_out, sizeof(float)},
                {ext_inv_out, sizeof(float)},
                {compliance_out, sizeof(float)},
                {work_out, sizeof(float)},
                {lp_eff_out, sizeof(float)},
            };
            split = choose_aligned_split_multi(np, frac, outs, 5u);
            if (split == 0u) split = np;
        }
    }

    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_POLYMER_HETERO) || want_stats;
    uint64_t t_sub = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_wlc_range(ctx, cb, sc, query_x_in, query_f_in, point_params_in,
                          force_out, ext_inv_out, compliance_out, work_out,
                          lp_eff_out, no_sum, params, 0u, split, want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint64_t c_ns = 0ull;
    if (split < np) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_polymer_cpu_wlc_range(
            shared_f32_ro(query_x_in),
            ext_inv_out.buf != NULL ? shared_f32_ro(query_f_in) : NULL,
            shared_f32_ro(point_params_in), shared_f32_rw(force_out),
            shared_f32_rw(ext_inv_out), shared_f32_rw(compliance_out),
            shared_f32_rw(work_out), shared_f32_rw(lp_eff_out), params, split,
            np, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL);
        if (need_time) c_ns = bm_cpu_now_ns() - tc0;
    }

    uint64_t g_ns = 0ull;
    int gpu_done = 0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_sub, need_time ? &g_ns : NULL,
                                  &gpu_done, want_stats);

    PlStatHost sh;
    memcpy(&sh, sc->_sh_stat.contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_POLYMER_HETERO) {
        hetero_record(ctx, hkey, probe, split, g_ns, np - split, c_ns, gpu_done);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = np - split;
        info->iterations = 1u;
        info->counts[0] = params->model;
        info->total_value = ((double)sh.total + c_tot) / (double)np;
        info->aux_value =
            ext_inv_out.buf != NULL ? (((double)sh.aux + c_aux) / (double)np) : 0.0;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss, np);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = (double)g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_polymer_constitutive_f32(
    bm_gpu_polymer *ctx, bm_polymer_buf a_init_in, bm_polymer_buf flow_in,
    bm_polymer_buf mat_in, bm_polymer_buf a_out, bm_polymer_buf stress_out,
    bm_polymer_buf obs_out, bm_polymer_buf history_out,
    const bm_polymer_constitutive_params *params, bm_polymer_info *info)
{
    int any_priv = 0;
    bm_polymer_buf no_sum = {NULL, 0u};
    bm_status st = validate_const_bufs(ctx, a_init_in, flow_in, mat_in, a_out,
                                       stress_out, obs_out, history_out, no_sum,
                                       params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_POLYMER_CPU || ctx->mode == BM_POLYMER_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t nt = params->n_traj, ns = params->n_steps;
    bm_polymer_mode eff = ctx->mode;
    if (eff == BM_POLYMER_AUTO) {
        if (any_priv) eff = BM_POLYMER_GPU;
        else if ((uint64_t)nt * ns < 32768ull) eff = BM_POLYMER_CPU;
        else eff = BM_POLYMER_HETERO;
    }
    if (eff == BM_POLYMER_CPU) {
        return bm_cpu_polymer_constitutive_f32(
            shared_f32_ro(a_init_in), shared_f32_ro(flow_in),
            shared_f32_ro(mat_in), shared_f32_rw(a_out),
            shared_f32_rw(stress_out), shared_f32_rw(obs_out),
            shared_f32_rw(history_out), params, info);
    }

    const uint32_t opt_bits =
        (obs_out.buf ? 1u : 0u) | (history_out.buf ? 2u : 0u);
    const uint64_t hkey = pl_hetero_key(6u, nt, ns, opt_bits);
    int probe = 0, has_ov = 0;
    uint32_t split = nt;
    if (eff == BM_POLYMER_HETERO) {
        double frac = hetero_choose_frac(ctx, hkey, &probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t c0 = bm_cpu_now_ns();
            st = bm_cpu_polymer_constitutive_f32(
                shared_f32_ro(a_init_in), shared_f32_ro(flow_in),
                shared_f32_ro(mat_in), shared_f32_rw(a_out),
                shared_f32_rw(stress_out), shared_f32_rw(obs_out),
                shared_f32_rw(history_out), params, info);
            uint64_t c1 = bm_cpu_now_ns();
            if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nt, c1 - c0, 0);
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = nt;
        } else {
            const pl_out_stride outs[4] = {
                {a_out, 6u * sizeof(float)},
                {stress_out, 6u * sizeof(float)},
                {obs_out, 6u * sizeof(float)},
                {history_out, (uint64_t)(ns + 1u) * 4u * sizeof(float)},
            };
            split = choose_aligned_split_multi(nt, frac, outs, 4u);
            if (split == 0u) split = nt;
        }
    }

    BmPolymerScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_POLYMER_HETERO) || want_stats;
    uint64_t t_sub = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_const_range(ctx, cb, sc, a_init_in, flow_in, mat_in, a_out,
                            stress_out, obs_out, history_out, no_sum, params,
                            0u, split, want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint64_t c_ns = 0ull;
    if (split < nt) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_polymer_cpu_constitutive_range(
            shared_f32_ro(a_init_in), shared_f32_ro(flow_in),
            shared_f32_ro(mat_in), shared_f32_rw(a_out),
            shared_f32_rw(stress_out), shared_f32_rw(obs_out),
            shared_f32_rw(history_out), params, split, nt,
            want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL);
        if (need_time) c_ns = bm_cpu_now_ns() - tc0;
    }

    uint64_t g_ns = 0ull;
    int gpu_done = 0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_sub, need_time ? &g_ns : NULL,
                                  &gpu_done, want_stats);

    PlStatHost sh;
    memcpy(&sh, sc->_sh_stat.contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_POLYMER_HETERO) {
        hetero_record(ctx, hkey, probe, split, g_ns, nt - split, c_ns, gpu_done);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = nt - split;
        info->iterations = ns;
        info->total_value = ((double)sh.total + c_tot) / (double)nt;
        info->aux_value = ((double)sh.aux + c_aux) / (double)nt;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)nt * 6u);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = (double)g_ns;
    }
    return BM_OK;
}
