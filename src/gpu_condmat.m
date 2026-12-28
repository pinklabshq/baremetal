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

#include <baremetal/condmat.h>
#include <baremetal/timing.h>

#define BM_CONDMAT_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers and range workers from src/cpu_condmat.c
BM_CONDMAT_HIDDEN uint32_t bm_condmat_pcores(void);
BM_CONDMAT_HIDDEN void bm_condmat_kpm_damping(const bm_condmat_kpm_params *p,
                                              double *g_out);
BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_bands_range(
    const float *kpts_in, const float *rvecs_in, const float *h_r_in,
    float *evals_out, float *vel_out, float *evecs_out,
    const bm_condmat_bands_params *params, uint32_t k0, uint32_t k1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *below_ef_out);
BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_chern_range(
    const float *rvecs_in, const float *h_r_in, const float *gauge_in,
    float *chern_out, float *berry_out, float *wilson_out,
    const bm_condmat_chern_params *params, uint32_t s0, uint32_t s1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *nontrivial_out);
BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_negf_range(
    const float *energies_in, const float *h0_l_in, const float *v_l_in,
    const float *h0_r_in, const float *v_r_in, const float *h_dev_in,
    const float *v_dev_in, const float *disorder_in, float *trans_out,
    float *ldos_out, float *refl_out, const bm_condmat_negf_params *params,
    uint32_t e0, uint32_t e1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *max_sr_out);
BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_phonon_range(
    const float *qpts_in, const float *rvecs_in, const float *fc_in,
    const float *masses_in, const float *temps_in, float *omega_out,
    float *pol_out, double *thermo_sum_out,
    const bm_condmat_phonon_params *params, uint32_t q0, uint32_t q1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *soft_out);
BM_CONDMAT_HIDDEN bm_status bm_condmat_cpu_bdg_range(
    const float *h0_in, const float *sweeps_in, const float *u_site_in,
    const float *delta_init_in, float *delta_out, float *evals_out,
    float *evecs_out, float *metrics_out, const bm_condmat_bdg_params *params,
    uint32_t s0, uint32_t s1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *conv_out, uint32_t *max_it_out);

#define CM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CM_POOL_KEEP 8u
#define CM_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define CM_SUM_BYTES ((size_t)BM_CONDMAT_SUMMARY_WORDS * sizeof(uint32_t))
#define CM_ST_NONFINITE 1u
#define CM_ST_RANGE 2u
#define CM_ST_MEMORY 4u
#define CM_PI 3.14159265358979323846264338327950288
#define CM_TWO_PI 6.28318530717958647692528676655900577

#define CM_HETERO_CAL_CALLS 7u
#define CM_HETERO_WINDOW 64u
#define CM_HETERO_ALONE_TICK 32u
#define CM_HETERO_MIN_FRAC 0.15
#define CM_HETERO_MAX_FRAC 0.98
#define CM_HETERO_HYSTERESIS 0.03
#define CM_HETERO_SPLIT_TOL 1.25
#define CM_HETERO_GPU_SPLIT_TOL 1.05
#define CM_HETERO_ARM_TIE 1.75
#define CM_HETERO_AUDIT1 8u
#define CM_HETERO_AUDIT2 16u
#define CM_HETERO_RATE_ALPHA 0.50
#define CM_HETERO_SNAP_RATIO 1.25
#define CM_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_condmat_mode m)
{
    return m >= BM_CONDMAT_AUTO && m <= BM_CONDMAT_HETERO;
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

typedef struct cm_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} cm_mtl_range;

static inline int mtl_ranges_overlap(cm_mtl_range a, cm_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const cm_mtl_range *outs, size_t n_outs,
                              const cm_mtl_range *ins, size_t n_ins)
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
    if ((f & CM_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & CM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & CM_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct cm_out_stride {
    bm_condmat_buf buf;
    uint64_t item_bytes;
} cm_out_stride;

static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const cm_out_stride *outs,
                                           size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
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

static inline const float *shared_f32_ro(bm_condmat_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_condmat_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline const uint32_t *shared_u32_ro(bm_condmat_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const uint32_t *)((const uint8_t *)mb.contents + b.off);
}

// Host/device shared structs (16B-aligned)
typedef struct CmSsq {
    float sc;
    float ss;
} CmSsq;

typedef struct CmStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    float total;
    float aux;
    float peak;
    CmSsq ssq;
    uint32_t pad[5];
} CmStatHost;

typedef struct CmBandsP {
    uint32_t n_kpts, n_orb, n_rvecs, k0;
    uint32_t k1, mask, want_stats, pad0;
    float fermi_energy, pad1, pad2, pad3;
} CmBandsP;

typedef struct CmChernP {
    uint32_t n_sweeps, nx, ny, n_orb;
    uint32_t n_rvecs, band_start, n_occ, s0;
    uint32_t s1, mask, want_stats, pad0;
} CmChernP;

typedef struct CmKpmP {
    uint32_t n_sites, nnz, n_moments, n_rand_vecs;
    uint32_t n_energies, kern_type, step_idx, mode;
    uint32_t k0, k1, mask, n_tgs;
    float e_scale, e_center, lorentz_lambda, e_fermi;
    float inv_sqrt_n, phi_coeff, want_stats, pad0;
} CmKpmP;

typedef struct CmNegfP {
    uint32_t n_energies, n_ch, n_layers, max_sr_iters;
    uint32_t e0, e1, mask, want_stats;
    float eta, sr_tol, pad0, pad1;
} CmNegfP;

typedef struct CmPhononP {
    uint32_t n_qpts, n_atoms, dof, n_modes;
    uint32_t n_rvecs, n_temps, enforce_asr, q0;
    uint32_t q1, mask, want_stats, total_qpts;
    float hbar, k_b, pad0, pad1;
} CmPhononP;

typedef struct CmBdgP {
    uint32_t n_sweeps, n_sites, max_iters, anderson_m;
    uint32_t s0, s1, mask, want_stats;
    float k_b, mix_beta, tol, delta_init;
} CmBdgP;

typedef struct CmRedP {
    uint32_t count, pad0, pad1, pad2;
} CmRedP;

typedef struct CmSumP {
    uint32_t iterations, div_tot, div_aux, use_counts;
    uint32_t c0, c1, c2, c3;
    float fixed_aux;
    uint32_t use_fixed_aux, pad0, pad1;
} CmSumP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Helpers, df2, Atomics, Sub-SG Hermitian Eigensolver, Stats
// ---------------------------------------------------------------------------

static NSString *condmat_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define CM_ST_NONFINITE 1u\n"
        "#define CM_ST_RANGE 2u\n"
        "#define CM_ST_MEMORY 4u\n"
        "#define CM_PI 3.14159265358979323846f\n"
        "#define CM_TWO_PI 6.28318530717958647693f\n"
        "#define CM_FLT_MIN 1.17549435e-38f\n"
        "#define CM_PHILOX_M0 0xD2511F53u\n"
        "#define CM_PHILOX_M1 0xCD9E8D57u\n"
        "#define CM_PHILOX_W0 0x9E3779B9u\n"
        "#define CM_PHILOX_W1 0xBB67AE85u\n"
        "#define CM_PHILOX_TAG 0x434D4154u\n"
        "\n"
        "struct CmSsq { float sc; float ss; };\n"
        "struct CmStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint total_u;\n"
        "    atomic_uint aux_u;\n"
        "    atomic_uint peak_u;\n"
        "    CmSsq ssq;\n"
        "    uint pad[5];\n"
        "};\n"
        "struct CmBandsP {\n"
        "    uint n_kpts, n_orb, n_rvecs, k0;\n"
        "    uint k1, mask, want_stats, pad0;\n"
        "    float fermi_energy, pad1, pad2, pad3;\n"
        "};\n"
        "struct CmChernP {\n"
        "    uint n_sweeps, nx, ny, n_orb;\n"
        "    uint n_rvecs, band_start, n_occ, s0;\n"
        "    uint s1, mask, want_stats, pad0;\n"
        "};\n"
        "struct CmKpmP {\n"
        "    uint n_sites, nnz, n_moments, n_rand_vecs;\n"
        "    uint n_energies, kern_type, step_idx, mode;\n"
        "    uint k0, k1, mask, n_tgs;\n"
        "    float e_scale, e_center, lorentz_lambda, e_fermi;\n"
        "    float inv_sqrt_n, phi_coeff, want_stats, pad0;\n"
        "};\n"
        "struct CmNegfP {\n"
        "    uint n_energies, n_ch, n_layers, max_sr_iters;\n"
        "    uint e0, e1, mask, want_stats;\n"
        "    float eta, sr_tol, pad0, pad1;\n"
        "};\n"
        "struct CmPhononP {\n"
        "    uint n_qpts, n_atoms, dof, n_modes;\n"
        "    uint n_rvecs, n_temps, enforce_asr, q0;\n"
        "    uint q1, mask, want_stats, total_qpts;\n"
        "    float hbar, k_b, pad0, pad1;\n"
        "};\n"
        "struct CmBdgP {\n"
        "    uint n_sweeps, n_sites, max_iters, anderson_m;\n"
        "    uint s0, s1, mask, want_stats;\n"
        "    float k_b, mix_beta, tol, delta_init;\n"
        "};\n"
        "struct CmRedP { uint count, pad0, pad1, pad2; };\n"
        "struct CmSumP {\n"
        "    uint iterations, div_tot, div_aux, use_counts;\n"
        "    uint c0, c1, c2, c3;\n"
        "    float fixed_aux;\n"
        "    uint use_fixed_aux, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline float2 df2_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df2_add_f(float2 a, float b) {\n"
        "    float2 s = df2_two_sum(a.x, b);\n"
        "    return df2_two_sum(s.x, a.y + s.y);\n"
        "}\n"
        "static inline float2 df2_add(float2 a, float2 b) {\n"
        "    float2 s = df2_two_sum(a.x, b.x);\n"
        "    return df2_two_sum(s.x, a.y + b.y + s.y);\n"
        "}\n"
        "static inline float2 df2_sub(float2 a, float2 b) {\n"
        "    return df2_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 df2_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return float2(p, e);\n"
        "}\n"
        "static inline float2 df2_mul(float2 a, float2 b) {\n"
        "    float2 p = df2_two_prod(a.x, b.x);\n"
        "    return df2_two_sum(p.x, p.y + (a.x * b.y + a.y * b.x));\n"
        "}\n"
        "static inline float2 df2_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df2_sub(a, df2_mul(b, float2(q1, 0.0f)));\n"
        "    float q2 = r.x / b.x;\n"
        "    float2 r2 = df2_sub(r, df2_mul(b, float2(q2, 0.0f)));\n"
        "    float q3 = r2.x / b.x;\n"
        "    float2 s = df2_two_sum(q1, q2);\n"
        "    return df2_two_sum(s.x, s.y + q3);\n"
        "}\n"
        "static inline float4 cdf_from_f2(float2 v) {\n"
        "    return float4(v.x, 0.0f, v.y, 0.0f);\n"
        "}\n"
        "static inline float2 cdf_to_f2(float4 v) {\n"
        "    return float2(v.x + v.y, v.z + v.w);\n"
        "}\n"
        "static inline float4 cdf_add(float4 a, float4 b) {\n"
        "    return float4(df2_add(a.xy, b.xy), df2_add(a.zw, b.zw));\n"
        "}\n"
        "static inline float4 cdf_sub(float4 a, float4 b) {\n"
        "    return float4(df2_sub(a.xy, b.xy), df2_sub(a.zw, b.zw));\n"
        "}\n"
        "static inline float4 cdf_mul(float4 a, float4 b) {\n"
        "    float2 re = df2_sub(df2_mul(a.xy, b.xy), df2_mul(a.zw, b.zw));\n"
        "    float2 im = df2_add(df2_mul(a.xy, b.zw), df2_mul(a.zw, b.xy));\n"
        "    return float4(re, im);\n"
        "}\n"
        "static inline float4 cdf_mul_conj_b(float4 a, float4 b) {\n"
        "    float2 re = df2_add(df2_mul(a.xy, b.xy), df2_mul(a.zw, b.zw));\n"
        "    float2 im = df2_sub(df2_mul(a.zw, b.xy), df2_mul(a.xy, b.zw));\n"
        "    return float4(re, im);\n"
        "}\n"
        "static inline float4 cdf_div(float4 n, float4 d) {\n"
        "    float dmx = fabs(d.x) > fabs(d.z) ? fabs(d.x) : fabs(d.z);\n"
        "    if (!(dmx > 0.0f)) return float4(0.0f);\n"
        "    int ex = 0;\n"
        "    frexp(dmx, ex);\n"
        "    float sc = ldexp(1.0f, -ex);\n"
        "    float4 sd = d * sc;\n"
        "    float4 sn = n * sc;\n"
        "    float2 den = df2_add(df2_mul(sd.xy, sd.xy), df2_mul(sd.zw, sd.zw));\n"
        "    float2 nr = df2_add(df2_mul(sn.xy, sd.xy), df2_mul(sn.zw, sd.zw));\n"
        "    float2 ni = df2_sub(df2_mul(sn.zw, sd.xy), df2_mul(sn.xy, sd.zw));\n"
        "    return float4(df2_div(nr, den), df2_div(ni, den));\n"
        "}\n"
        "static inline void cm_mark_status(device CmStat *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline void cm_atomic_add_f(device atomic_uint *dst, float val) {\n"
        "    if (val == 0.0f) return;\n"
        "    uint old = atomic_load_explicit(dst, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float cur = as_type<float>(old);\n"
        "        uint nxt = as_type<uint>(cur + val);\n"
        "        if (atomic_compare_exchange_weak_explicit(dst, &old, nxt,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline void cm_atomic_max_f(device atomic_uint *dst, float val) {\n"
        "    if (!isfinite(val)) return;\n"
        "    uint old = atomic_load_explicit(dst, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float cur = as_type<float>(old);\n"
        "        if (val <= cur) break;\n"
        "        uint nxt = as_type<uint>(val);\n"
        "        if (atomic_compare_exchange_weak_explicit(dst, &old, nxt,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline void cm_atomic_max_u(device atomic_uint *dst, uint val) {\n"
        "    atomic_fetch_max_explicit(dst, val, memory_order_relaxed);\n"
        "}\n"
        "static inline bool cm_pos_f32(float v) {\n"
        "    if (!isfinite(v) || !(v >= CM_FLT_MIN)) return false;\n"
        "    float inv = 1.0f / v;\n"
        "    return isfinite(inv) && inv > 0.0f;\n"
        "}\n"
        "static inline bool cm_prod_pos_f32(float a, float b) {\n"
        "    if (!isfinite(a) || !isfinite(b)) return false;\n"
        "    float p = a * b;\n"
        "    return cm_pos_f32(p);\n"
        "}\n"
        "static inline float cm_safe_hypot(float a, float b) {\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float mx = aa > ab ? aa : ab;\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float ra = a / mx, rb = b / mx;\n"
        "    return mx * sqrt(ra * ra + rb * rb);\n"
        "}\n"
        "static inline float cm_copysign(float mag, float sgn) {\n"
        "    return sgn < 0.0f ? -fabs(mag) : fabs(mag);\n"
        "}\n"
        "static inline float2 cm_cmul(float2 a, float2 b) {\n"
        "    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);\n"
        "}\n"
        "static inline float2 cm_cmul_conj_b(float2 a, float2 b) {\n"
        "    return float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);\n"
        "}\n"
        "static inline float2 cm_cmul_conj_a(float2 a, float2 b) {\n"
        "    return float2(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);\n"
        "}\n"
        "static inline float2 cm_cdiv(float2 n, float2 d) {\n"
        "    float dmx = fabs(d.x) > fabs(d.y) ? fabs(d.x) : fabs(d.y);\n"
        "    if (!(dmx > 0.0f)) return float2(0.0f);\n"
        "    float2 sd = d / dmx;\n"
        "    float2 sn = n / dmx;\n"
        "    float den = sd.x * sd.x + sd.y * sd.y;\n"
        "    return float2((sn.x * sd.x + sn.y * sd.y) / den,\n"
        "                  (sn.y * sd.x - sn.x * sd.y) / den);\n"
        "}\n"
        "static inline uint4 cm_philox(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {\n"
        "    for (uint step = 0u; step < 10u; step++) {\n"
        "        uint hi0 = mulhi(CM_PHILOX_M0, c0);\n"
        "        uint lo0 = CM_PHILOX_M0 * c0;\n"
        "        uint hi1 = mulhi(CM_PHILOX_M1, c2);\n"
        "        uint lo1 = CM_PHILOX_M1 * c2;\n"
        "        c0 = hi1 ^ c1 ^ k0;\n"
        "        c1 = lo1;\n"
        "        c2 = hi0 ^ c3 ^ k1;\n"
        "        c3 = lo0;\n"
        "        k0 += CM_PHILOX_W0;\n"
        "        k1 += CM_PHILOX_W1;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "static inline CmSsq cm_ssq_add(CmSsq a, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return a;\n"
        "    if (!isfinite(ax)) return CmSsq{ax, 1.0f};\n"
        "    if (!isfinite(a.sc)) return a;\n"
        "    if (a.sc == 0.0f) return CmSsq{ax, 1.0f};\n"
        "    if (ax > a.sc) { float r = a.sc / ax; return CmSsq{ax, 1.0f + a.ss * r * r}; }\n"
        "    float r = ax / a.sc;\n"
        "    return CmSsq{a.sc, a.ss + r * r};\n"
        "}\n"
        "static inline CmSsq cm_ssq_merge(CmSsq a, CmSsq b) {\n"
        "    if (b.sc == 0.0f) return a;\n"
        "    if (!isfinite(b.sc) || !isfinite(b.ss)) return b;\n"
        "    if (!isfinite(a.sc)) return a;\n"
        "    if (a.sc == 0.0f) return b;\n"
        "    if (b.sc > a.sc) { float r = a.sc / b.sc; return CmSsq{b.sc, b.ss + a.ss * r * r}; }\n"
        "    float r = b.sc / a.sc;\n"
        "    return CmSsq{a.sc, a.ss + b.ss * r * r};\n"
        "}\n"
        "static inline float sub_sum_f(float v, uint sgw) {\n"
        "    v += simd_shuffle_xor(v, 1u);\n"
        "    v += simd_shuffle_xor(v, 2u);\n"
        "    v += simd_shuffle_xor(v, 4u);\n"
        "    if (sgw >= 16u) v += simd_shuffle_xor(v, 8u);\n"
        "    if (sgw >= 32u) v += simd_shuffle_xor(v, 16u);\n"
        "    return v;\n"
        "}\n"
        "static inline float sub_max_f(float v, uint sgw) {\n"
        "    float o = simd_shuffle_xor(v, 1u); v = (o > v) ? o : v;\n"
        "    o = simd_shuffle_xor(v, 2u); v = (o > v) ? o : v;\n"
        "    o = simd_shuffle_xor(v, 4u); v = (o > v) ? o : v;\n"
        "    if (sgw >= 16u) { o = simd_shuffle_xor(v, 8u); v = (o > v) ? o : v; }\n"
        "    if (sgw >= 32u) { o = simd_shuffle_xor(v, 16u); v = (o > v) ? o : v; }\n"
        "    return v;\n"
        "}\n"
        "static inline float2 sub_bcast_f2(float2 v, uint base, uint src) {\n"
        "    return float2(simd_shuffle(v.x, base + src), simd_shuffle(v.y, base + src));\n"
        "}\n"
        "\n"
        "kernel void k_init_stat(device CmStat *st [[buffer(0)]]) {\n"
        "    atomic_store_explicit(&st->status_flags, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->max_iters, 0u, memory_order_relaxed);\n"
        "    for (uint i = 0u; i < 4u; i++) atomic_store_explicit(&st->counts[i], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->total_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->aux_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->peak_u, 0u, memory_order_relaxed);\n"
        "    st->ssq = CmSsq{0.0f, 0.0f};\n"
        "}\n"
        "\n"
        "kernel void k_reduce_stats(\n"
        "    device const float *arr [[buffer(0)]],\n"
        "    device CmStat *st [[buffer(1)]],\n"
        "    constant CmRedP &rp [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    CmSsq acc = CmSsq{0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tid; i < rp.count; i += 256u) {\n"
        "        float v = arr[i];\n"
        "        if (!isfinite(v)) { bad = 1u; continue; }\n"
        "        float av = fabs(v);\n"
        "        if (av > pk) pk = av;\n"
        "        acc = cm_ssq_add(acc, v);\n"
        "    }\n"
        "    if (bad != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    threadgroup CmSsq sh_ssq[256];\n"
        "    threadgroup float sh_pk[256];\n"
        "    sh_ssq[tid] = acc;\n"
        "    sh_pk[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_ssq[tid] = cm_ssq_merge(sh_ssq[tid], sh_ssq[tid + s]);\n"
        "            float b = sh_pk[tid + s];\n"
        "            if (b > sh_pk[tid]) sh_pk[tid] = b;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->ssq = sh_ssq[0];\n"
        "        cm_atomic_max_f(&st->peak_u, sh_pk[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(\n"
        "    device const CmStat *st [[buffer(0)]],\n"
        "    device uint *out [[buffer(1)]],\n"
        "    constant CmSumP &sp [[buffer(2)]]) {\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float scode = 0.0f;\n"
        "    if ((fl & CM_ST_MEMORY) != 0u) scode = 3.0f;\n"
        "    else if ((fl & CM_ST_NONFINITE) != 0u) scode = 1.0f;\n"
        "    else if ((fl & CM_ST_RANGE) != 0u) scode = 2.0f;\n"
        "    float tot = as_type<float>(atomic_load_explicit(&st->total_u, memory_order_relaxed));\n"
        "    float aux = sp.use_fixed_aux ? sp.fixed_aux\n"
        "        : as_type<float>(atomic_load_explicit(&st->aux_u, memory_order_relaxed));\n"
        "    float pk = as_type<float>(atomic_load_explicit(&st->peak_u, memory_order_relaxed));\n"
        "    if (sp.div_tot > 1u) tot = tot / float(sp.div_tot);\n"
        "    if (!sp.use_fixed_aux && sp.div_aux > 1u) aux = aux / float(sp.div_aux);\n"
        "    out[0] = as_type<uint>(tot);\n"
        "    out[1] = as_type<uint>(aux);\n"
        "    out[2] = as_type<uint>(pk);\n"
        "    out[3] = as_type<uint>(scode);\n"
        "    if (sp.use_counts != 0u) {\n"
        "        for (uint i = 0u; i < 4u; i++)\n"
        "            out[4u + i] = atomic_load_explicit(&st->counts[i], memory_order_relaxed);\n"
        "    } else {\n"
        "        out[4] = sp.c0; out[5] = sp.c1; out[6] = sp.c2; out[7] = sp.c3;\n"
        "    }\n"
        "    uint it = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    out[8] = it > 0u ? it : sp.iterations;\n"
        "    out[9] = as_type<uint>(st->ssq.sc);\n"
        "    out[10] = as_type<uint>(st->ssq.ss);\n"
        "    out[11] = fl;\n"
        "}\n"
        "\n"
        "// Sub-simdgroup Hermitian M x M eigensolver (M <= sgw, sgw in {8, 16, 32})\n"
        "// A, Q: threadgroup float2 arrays of stride STR = sgw + 1.\n"
        "// aux layout (float): d[sgw], e[sgw], beta[sgw], gc[sgw], gs[sgw], meta[2]\n"
        "// aux2 layout (float2): sub_diag[sgw], tv[sgw], tw[sgw]\n"
        "static inline void cm_herm_eig_sub(\n"
        "    bool valid, uint m, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float2 *A, threadgroup float2 *Q,\n"
        "    threadgroup float *d, threadgroup float *e,\n"
        "    threadgroup float *betas, threadgroup float *gc, threadgroup float *gs,\n"
        "    threadgroup uint *meta,\n"
        "    threadgroup float2 *sub_d, threadgroup float2 *tv, threadgroup float2 *tw,\n"
        "    bool want_q) {\n"
        "    if (m == 1u) {\n"
        "        if (valid && sub_id == 0u) {\n"
        "            d[0] = A[0].x;\n"
        "            if (want_q) Q[0] = float2(1.0f, 0.0f);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    if (m == 2u) {\n"
        "        if (valid && sub_id == 0u) {\n"
        "            float a = A[0].x, b = A[str + 1u].x;\n"
        "            float2 c = A[str]; // H[1, 0]\n"
        "            float off = cm_safe_hypot(c.x, c.y);\n"
        "            float htr = 0.5f * a + 0.5f * b, hdf = 0.5f * a - 0.5f * b;\n"
        "            float rad = cm_safe_hypot(hdf, off);\n"
        "            d[0] = htr - rad; d[1] = htr + rad;\n"
        "            if (want_q) {\n"
        "                if (off == 0.0f) {\n"
        "                    if (a <= b) {\n"
        "                        Q[0] = float2(1, 0); Q[1] = float2(0, 0);\n"
        "                        Q[str] = float2(0, 0); Q[str + 1u] = float2(1, 0);\n"
        "                    } else {\n"
        "                        Q[0] = float2(0, 0); Q[1] = float2(1, 0);\n"
        "                        Q[str] = float2(1, 0); Q[str + 1u] = float2(0, 0);\n"
        "                    }\n"
        "                } else {\n"
        "                    float2 ph = c / off;\n"
        "                    float2 u0, u1;\n"
        "                    if (hdf >= 0.0f) {\n"
        "                        float t = hdf + rad;\n"
        "                        float nrm = cm_safe_hypot(off, t);\n"
        "                        u0 = float2(-off / nrm, 0.0f);\n"
        "                        u1 = (t / nrm) * ph;\n"
        "                    } else {\n"
        "                        float t = rad - hdf;\n"
        "                        float nrm = cm_safe_hypot(t, off);\n"
        "                        u0 = float2(t / nrm, 0.0f);\n"
        "                        u1 = -(off / nrm) * ph;\n"
        "                    }\n"
        "                    Q[0] = u0; Q[str] = u1;\n"
        "                    Q[1] = float2(-u1.x, u1.y); Q[str + 1u] = float2(u0.x, -u0.y);\n"
        "                    for (uint col = 0u; col < 2u; col++) {\n"
        "                        float2 p0 = Q[col], p1 = Q[str + col];\n"
        "                        float2 pv = (dot(p1, p1) > dot(p0, p0)) ? p1 : p0;\n"
        "                        float pm = cm_safe_hypot(pv.x, pv.y);\n"
        "                        if (pm > 0.0f) {\n"
        "                            float2 rot = float2(pv.x / pm, -pv.y / pm);\n"
        "                            Q[col] = cm_cmul(p0, rot);\n"
        "                            Q[str + col] = cm_cmul(p1, rot);\n"
        "                            if (dot(p1, p1) > dot(p0, p0)) Q[str + col].y = 0.0f;\n"
        "                            else Q[col].y = 0.0f;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Complex Hermitian Householder tridiagonalization (uniform barrier lockstep)\n"
        "    for (uint k = 0u; k + 2u < m; k++) {\n"
        "        bool act = valid && (sub_id > k && sub_id < m);\n"
        "        float2 x = act ? A[sub_id * str + k] : float2(0.0f);\n"
        "        float amx = act ? (fabs(x.x) > fabs(x.y) ? fabs(x.x) : fabs(x.y)) : 0.0f;\n"
        "        float mx = sub_max_f(amx, sgw);\n"
        "        bool do_k = valid && (mx > 0.0f);\n"
        "        if (valid && !do_k && sub_id == 0u) { betas[k] = 0.0f; sub_d[k + 1u] = float2(0.0f); }\n"
        "        float2 xr = (do_k && act) ? (x / mx) : float2(0.0f);\n"
        "        float norm2 = sub_sum_f(dot(xr, xr), sgw);\n"
        "        float s = do_k ? sqrt(norm2) : 1.0f;\n"
        "        float2 x0 = sub_bcast_f2(xr, base, k + 1u);\n"
        "        float a0 = do_k ? cm_safe_hypot(x0.x, x0.y) : 0.0f;\n"
        "        float2 ph = (do_k && a0 > 0.0f) ? (x0 / a0) : float2(1.0f, 0.0f);\n"
        "        float ap = a0 + s;\n"
        "        float beta = do_k ? (1.0f / (s * ap)) : 0.0f;\n"
        "        float2 vi = (sub_id == k + 1u) ? (ap * ph) : xr;\n"
        "        if (do_k && act) {\n"
        "            tv[sub_id] = vi;\n"
        "            A[sub_id * str + k] = vi;\n"
        "        }\n"
        "        if (do_k && sub_id == 0u) {\n"
        "            betas[k] = beta;\n"
        "            sub_d[k + 1u] = (-mx * s) * ph;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 pi = float2(0.0f);\n"
        "        if (do_k && act) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = k + 1u; j < m; j++) {\n"
        "                pi += cm_cmul(A[ro + j], tv[j]);\n"
        "            }\n"
        "            pi *= beta;\n"
        "        }\n"
        "        float dre = sub_sum_f((do_k && act) ? (vi.x * pi.x + vi.y * pi.y) : 0.0f, sgw);\n"
        "        float gam = 0.5f * beta * dre;\n"
        "        if (do_k && act) tw[sub_id] = pi - gam * vi;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (do_k && act) {\n"
        "            float2 wi = tw[sub_id];\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = k + 1u; j < m; j++) {\n"
        "                float2 vj = tv[j], wj = tw[j];\n"
        "                float2 d1 = cm_cmul_conj_b(vi, wj);\n"
        "                float2 d2 = cm_cmul_conj_b(wi, vj);\n"
        "                A[ro + j] -= (d1 + d2);\n"
        "            }\n"
        "            A[ro + sub_id].y = 0.0f;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (valid && sub_id == 0u) {\n"
        "        sub_d[m - 1u] = A[(m - 1u) * str + (m - 2u)];\n"
        "        for (uint i = 0u; i < m; i++) d[i] = A[i * str + i].x;\n"
        "        tv[0] = float2(1.0f, 0.0f);\n"
        "        e[0] = 0.0f;\n"
        "        for (uint k = 1u; k < m; k++) {\n"
        "            float2 sd = sub_d[k];\n"
        "            float mag = cm_safe_hypot(sd.x, sd.y);\n"
        "            e[k] = mag;\n"
        "            if (mag > 0.0f) tv[k] = cm_cmul(sd / mag, tv[k - 1u]);\n"
        "            else tv[k] = tv[k - 1u];\n"
        "        }\n"
        "        for (uint i = 1u; i < m; i++) e[i - 1u] = e[i];\n"
        "        e[m - 1u] = 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (want_q) {\n"
        "        if (valid && sub_id < m) {\n"
        "            for (uint j = 0u; j < m; j++) {\n"
        "                Q[sub_id * str + j] = (sub_id == j) ? tv[sub_id] : float2(0.0f);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (int kk = int(m) - 3; kk >= 0; kk--) {\n"
        "            uint k = uint(kk);\n"
        "            float beta = valid ? betas[k] : 0.0f;\n"
        "            if (valid && beta != 0.0f && sub_id > k && sub_id < m) {\n"
        "                float2 dotq = float2(0.0f);\n"
        "                for (uint i = k + 1u; i < m; i++) {\n"
        "                    dotq += cm_cmul_conj_a(A[i * str + k], Q[i * str + sub_id]);\n"
        "                }\n"
        "                float2 c = beta * dotq;\n"
        "                for (uint i = k + 1u; i < m; i++) {\n"
        "                    Q[i * str + sub_id] -= cm_cmul(c, A[i * str + k]);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    // Implicit QL (tql2): barrier-free serial fast path when !want_q!\n"
        "    if (!want_q) {\n"
        "        if (valid && sub_id == 0u) {\n"
        "            for (uint l = 0u; l < m; l++) {\n"
        "                for (uint iter = 0u; iter < 64u; iter++) {\n"
        "                    uint km = l;\n"
        "                    for (; km + 1u < m; km++) {\n"
        "                        float dd = 0.5f * fabs(d[km]) + 0.5f * fabs(d[km + 1u]);\n"
        "                        if (fabs(e[km]) <= 2.4e-7f * dd) break;\n"
        "                    }\n"
        "                    if (km == l) break;\n"
        "                    float g = (0.5f * d[l + 1u] - 0.5f * d[l]) / e[l];\n"
        "                    float r = cm_safe_hypot(g, 1.0f);\n"
        "                    g = d[km] - d[l] + e[l] / (g + cm_copysign(r, g));\n"
        "                    float s = 1.0f, c = 1.0f, p = 0.0f;\n"
        "                    uint i = km; bool broken = false;\n"
        "                    while (i > l) {\n"
        "                        i--;\n"
        "                        float f = s * e[i], b = c * e[i];\n"
        "                        r = cm_safe_hypot(f, g); e[i + 1u] = r;\n"
        "                        if (r == 0.0f) { d[i + 1u] -= p; e[km] = 0.0f; broken = true; break; }\n"
        "                        s = f / r; c = g / r;\n"
        "                        g = d[i + 1u] - p;\n"
        "                        float rr = (d[i] - g) * s + 2.0f * c * b;\n"
        "                        p = s * rr; d[i + 1u] = g + p; g = c * rr - b;\n"
        "                    }\n"
        "                    if (!broken) { d[l] -= p; e[l] = g; e[km] = 0.0f; }\n"
        "                }\n"
        "            }\n"
        "            for (uint i = 0u; i + 1u < m; i++) {\n"
        "                uint best = i; float bv = d[i];\n"
        "                for (uint j = i + 1u; j < m; j++) if (d[j] < bv) { bv = d[j]; best = j; }\n"
        "                if (best != i) { d[best] = d[i]; d[i] = bv; }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    for (uint l = 0u; l < m; l++) {\n"
        "        for (uint iter = 0u; iter < 64u; iter++) {\n"
        "            if (valid && sub_id == 0u) {\n"
        "                uint km = l;\n"
        "                for (; km + 1u < m; km++) {\n"
        "                    float dd = 0.5f * fabs(d[km]) + 0.5f * fabs(d[km + 1u]);\n"
        "                    if (fabs(e[km]) <= 2.4e-7f * dd) break;\n"
        "                }\n"
        "                meta[0] = km;\n"
        "                meta[1] = l;\n"
        "                if (km > l) {\n"
        "                    float g = (0.5f * d[l + 1u] - 0.5f * d[l]) / e[l];\n"
        "                    float r = cm_safe_hypot(g, 1.0f);\n"
        "                    g = d[km] - d[l] + e[l] / (g + cm_copysign(r, g));\n"
        "                    float s = 1.0f, c = 1.0f, p = 0.0f;\n"
        "                    uint i = km;\n"
        "                    bool broken = false;\n"
        "                    while (i > l) {\n"
        "                        i--;\n"
        "                        float f = s * e[i];\n"
        "                        float b = c * e[i];\n"
        "                        r = cm_safe_hypot(f, g);\n"
        "                        e[i + 1u] = r;\n"
        "                        if (r == 0.0f) {\n"
        "                            d[i + 1u] -= p;\n"
        "                            e[km] = 0.0f;\n"
        "                            meta[1] = i + 1u;\n"
        "                            broken = true;\n"
        "                            break;\n"
        "                        }\n"
        "                        s = f / r; c = g / r;\n"
        "                        gc[i] = c; gs[i] = s;\n"
        "                        g = d[i + 1u] - p;\n"
        "                        float rr = (d[i] - g) * s + 2.0f * c * b;\n"
        "                        p = s * rr;\n"
        "                        d[i + 1u] = g + p;\n"
        "                        g = c * rr - b;\n"
        "                    }\n"
        "                    if (!broken) {\n"
        "                        d[l] -= p; e[l] = g; e[km] = 0.0f;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint km = valid ? meta[0] : l;\n"
        "            bool done = (!valid || km == l);\n"
        "            if (simd_all(done)) break;\n"
        "            if (!done && want_q && sub_id < m) {\n"
        "                uint stop_i = meta[1];\n"
        "                uint ro = sub_id * str;\n"
        "                for (int ii = int(km) - 1; ii >= int(stop_i); ii--) {\n"
        "                    uint i = uint(ii);\n"
        "                    float c = gc[i], s = gs[i];\n"
        "                    float2 q0 = Q[ro + i], q1 = Q[ro + i + 1u];\n"
        "                    Q[ro + i + 1u] = s * q0 + c * q1;\n"
        "                    Q[ro + i] = c * q0 - s * q1;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    // Sort eigenvalues ascending + permute Q columns + canonical phase\n"
        "    for (uint i = 0u; i + 1u < m; i++) {\n"
        "        if (valid && sub_id == 0u) {\n"
        "            uint best = i;\n"
        "            float bv = d[i];\n"
        "            for (uint j = i + 1u; j < m; j++) {\n"
        "                if (d[j] < bv) { bv = d[j]; best = j; }\n"
        "            }\n"
        "            meta[0] = best;\n"
        "            if (best != i) { d[best] = d[i]; d[i] = bv; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint best = valid ? meta[0] : i;\n"
        "        if (valid && want_q && best != i && sub_id < m) {\n"
        "            uint ro = sub_id * str;\n"
        "            float2 tmp = Q[ro + i];\n"
        "            Q[ro + i] = Q[ro + best];\n"
        "            Q[ro + best] = tmp;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (valid && want_q && sub_id < m) {\n"
        "        uint pidx = 0u;\n"
        "        float pm2 = -1.0f;\n"
        "        for (uint row = 0u; row < m; row++) {\n"
        "            float2 q = Q[row * str + sub_id];\n"
        "            float m2 = dot(q, q);\n"
        "            if (m2 > pm2) { pm2 = m2; pidx = row; }\n"
        "        }\n"
        "        float2 pv = Q[pidx * str + sub_id];\n"
        "        float pm = cm_safe_hypot(pv.x, pv.y);\n"
        "        if (pm > 0.0f) {\n"
        "            float2 rot = float2(pv.x / pm, -pv.y / pm);\n"
        "            for (uint row = 0u; row < m; row++) {\n"
        "                Q[row * str + sub_id] = cm_cmul(Q[row * str + sub_id], rot);\n"
        "            }\n"
        "            Q[pidx * str + sub_id].y = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (Bands) & Pillar 2 (Chern)
// ---------------------------------------------------------------------------

static NSString *condmat_msl_part2(void)
{
    static const char s[] =
        "\n"
        "kernel void k_bands_validate(\n"
        "    device const float *kpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float *h_r [[buffer(2)]],\n"
        "    device CmStat *st [[buffer(3)]],\n"
        "    constant CmBandsP &bp [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint nthr [[threads_per_grid]]) {\n"
        "    uint nk = bp.k1 - bp.k0;\n"
        "    uint n_k = nk * 3u;\n"
        "    uint n_r = bp.n_rvecs * 3u;\n"
        "    uint n_h = bp.n_rvecs * bp.n_orb * bp.n_orb * 2u;\n"
        "    uint tot = n_k + n_r + n_h;\n"
        "    uint bad = 0u;\n"
        "    for (uint i = gid; i < tot; i += nthr) {\n"
        "        float v;\n"
        "        if (i < n_k) v = kpts[bp.k0 * 3u + i];\n"
        "        else if (i < n_k + n_r) v = rvecs[i - n_k];\n"
        "        else v = h_r[i - n_k - n_r];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "    }\n"
        "    if (bad != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "}\n"
        "\n"
        "static inline void bands_solve_body(\n"
        "    bool valid, uint k_idx, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float2 *A, threadgroup float2 *Q,\n"
        "    threadgroup float *d, threadgroup float *e,\n"
        "    threadgroup float *betas, threadgroup float *gc, threadgroup float *gs,\n"
        "    threadgroup uint *meta,\n"
        "    threadgroup float2 *sub_d, threadgroup float2 *tv, threadgroup float2 *tw,\n"
        "    device const float *kpts, device const float *rvecs,\n"
        "    device const float2 *h_r, device float *evals,\n"
        "    device float *vel, device float2 *evecs,\n"
        "    device CmStat *st, constant CmBandsP &bp) {\n"
        "    uint m = bp.n_orb, nr = bp.n_rvecs, mm = m * m;\n"
        "    float kx = valid ? kpts[k_idx * 3u + 0u] : 0.0f;\n"
        "    float ky = valid ? kpts[k_idx * 3u + 1u] : 0.0f;\n"
        "    float kz = valid ? kpts[k_idx * 3u + 2u] : 0.0f;\n"
        "    if (valid && sub_id < m) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < m; j++) A[ro + j] = float2(0.0f);\n"
        "        for (uint r = 0u; r < nr; r++) {\n"
        "            float ang = kx * rvecs[r * 3u] + ky * rvecs[r * 3u + 1u] + kz * rvecs[r * 3u + 2u];\n"
        "            float2 ph = float2(cos(ang), sin(ang));\n"
        "            uint hoff = r * mm + sub_id * m;\n"
        "            for (uint j = 0u; j < m; j++) A[ro + j] += cm_cmul(ph, h_r[hoff + j]);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (valid && sub_id < m) {\n"
        "        uint ro = sub_id * str;\n"
        "        A[ro + sub_id].y = 0.0f;\n"
        "        for (uint j = sub_id + 1u; j < m; j++) {\n"
        "            float2 hij = A[ro + j];\n"
        "            float2 hji = A[j * str + sub_id];\n"
        "            float2 sym = float2(0.5f * hij.x + 0.5f * hji.x, 0.5f * hij.y - 0.5f * hji.y);\n"
        "            A[ro + j] = sym;\n"
        "            A[j * str + sub_id] = float2(sym.x, -sym.y);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    bool want_q = ((bp.mask & 3u) != 0u);\n"
        "    cm_herm_eig_sub(valid, m, sgw, sub_id, base, str, A, Q, d, e, betas, gc, gs,\n"
        "                    meta, sub_d, tv, tw, want_q);\n"
        "    if (valid && sub_id < m) {\n"
        "        float ev = d[sub_id];\n"
        "        if (!isfinite(ev)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        evals[k_idx * m + sub_id] = ev;\n"
        "        if (bp.want_stats != 0u) {\n"
        "            cm_atomic_add_f(&st->total_u, ev);\n"
        "            if (ev <= bp.fermi_energy)\n"
        "                atomic_fetch_add_explicit(&st->counts[0], 1u, memory_order_relaxed);\n"
        "        }\n"
        "        if ((bp.mask & 2u) != 0u) {\n"
        "            uint uoff = k_idx * mm + sub_id * m;\n"
        "            for (uint orb = 0u; orb < m; orb++) evecs[uoff + orb] = Q[orb * str + sub_id];\n"
        "        }\n"
        "    }\n"
        "    if ((bp.mask & 1u) != 0u) {\n"
        "        for (uint dir = 0u; dir < 3u; dir++) {\n"
        "            if (valid && sub_id < m) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < m; j++) A[ro + j] = float2(0.0f);\n"
        "                for (uint r = 0u; r < nr; r++) {\n"
        "                    float ra = rvecs[r * 3u + dir];\n"
        "                    if (ra == 0.0f) continue;\n"
        "                    float ang = kx * rvecs[r * 3u] + ky * rvecs[r * 3u + 1u] + kz * rvecs[r * 3u + 2u];\n"
        "                    float2 ph = float2(-ra * sin(ang), ra * cos(ang));\n"
        "                    uint hoff = r * mm + sub_id * m;\n"
        "                    for (uint j = 0u; j < m; j++) A[ro + j] += cm_cmul(ph, h_r[hoff + j]);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (valid && sub_id < m) {\n"
        "                uint ro = sub_id * str;\n"
        "                A[ro + sub_id].y = 0.0f;\n"
        "                for (uint j = sub_id + 1u; j < m; j++) {\n"
        "                    float2 hij = A[ro + j], hji = A[j * str + sub_id];\n"
        "                    float2 sym = float2(0.5f * hij.x + 0.5f * hji.x, 0.5f * hij.y - 0.5f * hji.y);\n"
        "                    A[ro + j] = sym;\n"
        "                    A[j * str + sub_id] = float2(sym.x, -sym.y);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (valid && sub_id < m) {\n"
        "                float vsum = 0.0f;\n"
        "                for (uint p0 = 0u; p0 < m; p0++) {\n"
        "                    float2 up = Q[p0 * str + sub_id];\n"
        "                    float2 tr = float2(0.0f);\n"
        "                    uint ro = p0 * str;\n"
        "                    for (uint q0 = 0u; q0 < m; q0++) {\n"
        "                        tr += cm_cmul(A[ro + q0], Q[q0 * str + sub_id]);\n"
        "                    }\n"
        "                    vsum += up.x * tr.x + up.y * tr.y;\n"
        "                }\n"
        "                if (!isfinite(vsum)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "                vel[(k_idx * m + sub_id) * 3u + dir] = vsum;\n"
        "                if (bp.want_stats != 0u && dir == 0u) cm_atomic_add_f(&st->aux_u, fabs(vsum));\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_bands_sg8(\n"
        "    device const float *kpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float2 *h_r [[buffer(2)]],\n"
        "    device float *evals [[buffer(3)]],\n"
        "    device float *vel [[buffer(4)]],\n"
        "    device float2 *evecs [[buffer(5)]],\n"
        "    device CmStat *st [[buffer(6)]],\n"
        "    constant CmBandsP &bp [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 3u;\n"
        "    uint sub_id = tid & 7u;\n"
        "    uint base = (tid & 31u) & ~7u;\n"
        "    uint k_idx = bp.k0 + tgid * 8u + slot;\n"
        "    bool valid = (k_idx < bp.k1);\n"
        "    threadgroup float2 A[8][8 * 9];\n"
        "    threadgroup float2 Q[8][8 * 9];\n"
        "    threadgroup float d[8][8], e[8][8], betas[8][8], gc[8][8], gs[8][8];\n"
        "    threadgroup uint meta[8][2];\n"
        "    threadgroup float2 sub_d[8][8], tv[8][8], tw[8][8];\n"
        "    bands_solve_body(valid, valid ? k_idx : bp.k0, 8u, sub_id, base, 9u, A[slot], Q[slot],\n"
        "                     d[slot], e[slot], betas[slot], gc[slot], gs[slot],\n"
        "                     meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                     kpts, rvecs, h_r, evals, vel, evecs, st, bp);\n"
        "}\n"
        "\n"
        "kernel void k_bands_sg16(\n"
        "    device const float *kpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float2 *h_r [[buffer(2)]],\n"
        "    device float *evals [[buffer(3)]],\n"
        "    device float *vel [[buffer(4)]],\n"
        "    device float2 *evecs [[buffer(5)]],\n"
        "    device CmStat *st [[buffer(6)]],\n"
        "    constant CmBandsP &bp [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 4u;\n"
        "    uint sub_id = tid & 15u;\n"
        "    uint base = (tid & 31u) & ~15u;\n"
        "    uint k_idx = bp.k0 + tgid * 4u + slot;\n"
        "    bool valid = (k_idx < bp.k1);\n"
        "    threadgroup float2 A[4][16 * 17];\n"
        "    threadgroup float2 Q[4][16 * 17];\n"
        "    threadgroup float d[4][16], e[4][16], betas[4][16], gc[4][16], gs[4][16];\n"
        "    threadgroup uint meta[4][2];\n"
        "    threadgroup float2 sub_d[4][16], tv[4][16], tw[4][16];\n"
        "    bands_solve_body(valid, valid ? k_idx : bp.k0, 16u, sub_id, base, 17u, A[slot], Q[slot],\n"
        "                     d[slot], e[slot], betas[slot], gc[slot], gs[slot],\n"
        "                     meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                     kpts, rvecs, h_r, evals, vel, evecs, st, bp);\n"
        "}\n"
        "\n"
        "kernel void k_bands_sg32(\n"
        "    device const float *kpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float2 *h_r [[buffer(2)]],\n"
        "    device float *evals [[buffer(3)]],\n"
        "    device float *vel [[buffer(4)]],\n"
        "    device float2 *evecs [[buffer(5)]],\n"
        "    device CmStat *st [[buffer(6)]],\n"
        "    constant CmBandsP &bp [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0u);\n"
        "    if (skip != 0u) return;\n"
        "    uint k_idx = bp.k0 + tgid;\n"
        "    if (k_idx >= bp.k1) return;\n"
        "    threadgroup float2 A[32 * 33];\n"
        "    threadgroup float2 Q[32 * 33];\n"
        "    threadgroup float d[32], e[32], betas[32], gc[32], gs[32];\n"
        "    threadgroup uint meta[2];\n"
        "    threadgroup float2 sub_d[32], tv[32], tw[32];\n"
        "    bands_solve_body(true, k_idx, 32u, tid, 0u, 33u, A, Q,\n"
        "                     d, e, betas, gc, gs, meta, sub_d, tv, tw,\n"
        "                     kpts, rvecs, h_r, evals, vel, evecs, st, bp);\n"
        "}\n"
        "\n"
        "// Pillar 2: Chern validation, diagonalization, links, and plaquette reduction\n"
        "kernel void k_chern_validate(\n"
        "    device const float *rvecs [[buffer(0)]],\n"
        "    device const float *h_r [[buffer(1)]],\n"
        "    device const float *gauge [[buffer(2)]],\n"
        "    device CmStat *st [[buffer(3)]],\n"
        "    constant CmChernP &cp [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint nthr [[threads_per_grid]]) {\n"
        "    uint ns = cp.s1 - cp.s0;\n"
        "    uint nr_f = cp.n_rvecs * 2u;\n"
        "    uint hr_per_s = cp.n_rvecs * cp.n_orb * cp.n_orb * 2u;\n"
        "    uint hr_f = ns * hr_per_s;\n"
        "    uint g_per_s = cp.nx * cp.ny * cp.n_occ;\n"
        "    uint g_f = ((cp.mask & 1u) != 0u) ? (ns * g_per_s) : 0u;\n"
        "    uint tot = nr_f + hr_f + g_f;\n"
        "    uint bad = 0u;\n"
        "    for (uint i = gid; i < tot; i += nthr) {\n"
        "        float v;\n"
        "        if (i < nr_f) v = rvecs[i];\n"
        "        else if (i < nr_f + hr_f) v = h_r[cp.s0 * hr_per_s + (i - nr_f)];\n"
        "        else v = gauge[cp.s0 * g_per_s + (i - nr_f - hr_f)];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "    }\n"
        "    if (bad != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "}\n"
        "\n"
        "kernel void k_chern_diag_m2(\n"
        "    device const float *rvecs [[buffer(0)]],\n"
        "    device const float2 *h_r [[buffer(1)]],\n"
        "    device const float *gauge [[buffer(2)]],\n"
        "    device float2 *u_occ [[buffer(3)]],\n"
        "    device CmStat *st [[buffer(4)]],\n"
        "    constant CmChernP &cp [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint grid_n = cp.nx * cp.ny;\n"
        "    uint ns = cp.s1 - cp.s0;\n"
        "    if (gid >= ns * grid_n) return;\n"
        "    uint s_loc = gid / grid_n;\n"
        "    uint s = cp.s0 + s_loc;\n"
        "    uint rem = gid - s_loc * grid_n;\n"
        "    uint j = rem / cp.nx;\n"
        "    uint i = rem - j * cp.nx;\n"
        "    float kx = (CM_TWO_PI * float(i)) / float(cp.nx);\n"
        "    float ky = (CM_TWO_PI * float(j)) / float(cp.ny);\n"
        "    float2 h00 = float2(0.0f), h01 = float2(0.0f), h10 = float2(0.0f), h11 = float2(0.0f);\n"
        "    uint hbase = s * cp.n_rvecs * 4u;\n"
        "    for (uint r = 0u; r < cp.n_rvecs; r++) {\n"
        "        float ang = kx * rvecs[r * 2u] + ky * rvecs[r * 2u + 1u];\n"
        "        float2 ph = float2(cos(ang), sin(ang));\n"
        "        uint o = hbase + r * 4u;\n"
        "        h00 += cm_cmul(ph, h_r[o + 0u]);\n"
        "        h01 += cm_cmul(ph, h_r[o + 1u]);\n"
        "        h10 += cm_cmul(ph, h_r[o + 2u]);\n"
        "        h11 += cm_cmul(ph, h_r[o + 3u]);\n"
        "    }\n"
        "    float a = h00.x, b = h11.x;\n"
        "    float2 c = float2(0.5f * h10.x + 0.5f * h01.x, 0.5f * h10.y - 0.5f * h01.y);\n"
        "    float off = cm_safe_hypot(c.x, c.y);\n"
        "    float hdf = 0.5f * a - 0.5f * b;\n"
        "    float rad = cm_safe_hypot(hdf, off);\n"
        "    if (!isfinite(a) || !isfinite(b) || !all(isfinite(c)) || !isfinite(rad)) {\n"
        "        cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float2 q00, q10, q01, q11;\n"
        "    if (off == 0.0f) {\n"
        "        if (a <= b) { q00 = float2(1, 0); q10 = float2(0, 0); q01 = float2(0, 0); q11 = float2(1, 0); }\n"
        "        else { q00 = float2(0, 0); q10 = float2(1, 0); q01 = float2(1, 0); q11 = float2(0, 0); }\n"
        "    } else {\n"
        "        float2 ph = c / off;\n"
        "        if (hdf >= 0.0f) {\n"
        "            float t = hdf + rad; float nrm = cm_safe_hypot(off, t);\n"
        "            q00 = float2(-off / nrm, 0.0f); q10 = (t / nrm) * ph;\n"
        "        } else {\n"
        "            float t = rad - hdf; float nrm = cm_safe_hypot(t, off);\n"
        "            q00 = float2(t / nrm, 0.0f); q10 = -(off / nrm) * ph;\n"
        "        }\n"
        "        q01 = float2(-q10.x, q10.y); q11 = float2(q00.x, -q00.y);\n"
        "    }\n"
        "    uint dst = gid * cp.n_occ * 2u;\n"
        "    for (uint a0 = 0u; a0 < cp.n_occ; a0++) {\n"
        "        uint band = cp.band_start + a0;\n"
        "        float2 v0 = (band == 0u) ? q00 : q01;\n"
        "        float2 v1 = (band == 0u) ? q10 : q11;\n"
        "        if ((cp.mask & 1u) != 0u) {\n"
        "            float gp = gauge[(s * grid_n + rem) * cp.n_occ + a0];\n"
        "            float2 gph = float2(cos(gp), sin(gp));\n"
        "            v0 = cm_cmul(v0, gph); v1 = cm_cmul(v1, gph);\n"
        "        }\n"
        "        if (!all(isfinite(v0)) || !all(isfinite(v1))) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        u_occ[dst + a0 * 2u + 0u] = v0;\n"
        "        u_occ[dst + a0 * 2u + 1u] = v1;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void chern_diag_body(\n"
        "    bool valid, uint g_loc, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float2 *A, threadgroup float2 *Q,\n"
        "    threadgroup float *d, threadgroup float *e,\n"
        "    threadgroup float *betas, threadgroup float *gc, threadgroup float *gs,\n"
        "    threadgroup uint *meta,\n"
        "    threadgroup float2 *sub_d, threadgroup float2 *tv, threadgroup float2 *tw,\n"
        "    device const float *rvecs, device const float2 *h_r,\n"
        "    device const float *gauge, device float2 *u_occ,\n"
        "    device CmStat *st, constant CmChernP &cp) {\n"
        "    uint grid_n = cp.nx * cp.ny;\n"
        "    uint s_loc = g_loc / grid_n;\n"
        "    uint s = cp.s0 + s_loc;\n"
        "    uint rem = g_loc - s_loc * grid_n;\n"
        "    uint j = rem / cp.nx;\n"
        "    uint i = rem - j * cp.nx;\n"
        "    uint m = cp.n_orb, nr = cp.n_rvecs, mm = m * m;\n"
        "    float kx = (CM_TWO_PI * float(i)) / float(cp.nx);\n"
        "    float ky = (CM_TWO_PI * float(j)) / float(cp.ny);\n"
        "    if (valid && sub_id < m) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint c0 = 0u; c0 < m; c0++) A[ro + c0] = float2(0.0f);\n"
        "        uint sbase = s * nr * mm;\n"
        "        for (uint r = 0u; r < nr; r++) {\n"
        "            float ang = kx * rvecs[r * 2u] + ky * rvecs[r * 2u + 1u];\n"
        "            float2 ph = float2(cos(ang), sin(ang));\n"
        "            uint hoff = sbase + r * mm + sub_id * m;\n"
        "            for (uint c0 = 0u; c0 < m; c0++) A[ro + c0] += cm_cmul(ph, h_r[hoff + c0]);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (valid && sub_id < m) {\n"
        "        uint ro = sub_id * str;\n"
        "        A[ro + sub_id].y = 0.0f;\n"
        "        if (!isfinite(A[ro + sub_id].x)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        for (uint c0 = sub_id + 1u; c0 < m; c0++) {\n"
        "            float2 hij = A[ro + c0], hji = A[c0 * str + sub_id];\n"
        "            float2 sym = float2(0.5f * hij.x + 0.5f * hji.x, 0.5f * hij.y - 0.5f * hji.y);\n"
        "            if (!all(isfinite(sym))) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "            A[ro + c0] = sym;\n"
        "            A[c0 * str + sub_id] = float2(sym.x, -sym.y);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    cm_herm_eig_sub(valid, m, sgw, sub_id, base, str, A, Q, d, e, betas, gc, gs,\n"
        "                    meta, sub_d, tv, tw, true);\n"
        "    if (valid && sub_id < m) {\n"
        "        if (!isfinite(d[sub_id])) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        uint dst = g_loc * cp.n_occ * m;\n"
        "        for (uint a0 = 0u; a0 < cp.n_occ; a0++) {\n"
        "            float2 v = Q[sub_id * str + (cp.band_start + a0)];\n"
        "            if ((cp.mask & 1u) != 0u) {\n"
        "                float gp = gauge[(s * grid_n + rem) * cp.n_occ + a0];\n"
        "                v = cm_cmul(v, float2(cos(gp), sin(gp)));\n"
        "            }\n"
        "            if (!all(isfinite(v))) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "            u_occ[dst + a0 * m + sub_id] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_chern_diag_sg8(\n"
        "    device const float *rvecs [[buffer(0)]],\n"
        "    device const float2 *h_r [[buffer(1)]],\n"
        "    device const float *gauge [[buffer(2)]],\n"
        "    device float2 *u_occ [[buffer(3)]],\n"
        "    device CmStat *st [[buffer(4)]],\n"
        "    constant CmChernP &cp [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 3u, sub_id = tid & 7u, base = (tid & 31u) & ~7u;\n"
        "    uint g_loc = tgid * 8u + slot;\n"
        "    bool valid = (g_loc < (cp.s1 - cp.s0) * cp.nx * cp.ny);\n"
        "    threadgroup float2 A[8][8 * 9], Q[8][8 * 9];\n"
        "    threadgroup float d[8][8], e[8][8], betas[8][8], gc[8][8], gs[8][8];\n"
        "    threadgroup uint meta[8][2];\n"
        "    threadgroup float2 sub_d[8][8], tv[8][8], tw[8][8];\n"
        "    chern_diag_body(valid, valid ? g_loc : 0u, 8u, sub_id, base, 9u, A[slot], Q[slot],\n"
        "                    d[slot], e[slot], betas[slot], gc[slot], gs[slot],\n"
        "                    meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                    rvecs, h_r, gauge, u_occ, st, cp);\n"
        "}\n"
        "\n"
        "kernel void k_chern_diag_sg16(\n"
        "    device const float *rvecs [[buffer(0)]],\n"
        "    device const float2 *h_r [[buffer(1)]],\n"
        "    device const float *gauge [[buffer(2)]],\n"
        "    device float2 *u_occ [[buffer(3)]],\n"
        "    device CmStat *st [[buffer(4)]],\n"
        "    constant CmChernP &cp [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 4u, sub_id = tid & 15u, base = (tid & 31u) & ~15u;\n"
        "    uint g_loc = tgid * 4u + slot;\n"
        "    bool valid = (g_loc < (cp.s1 - cp.s0) * cp.nx * cp.ny);\n"
        "    threadgroup float2 A[4][16 * 17], Q[4][16 * 17];\n"
        "    threadgroup float d[4][16], e[4][16], betas[4][16], gc[4][16], gs[4][16];\n"
        "    threadgroup uint meta[4][2];\n"
        "    threadgroup float2 sub_d[4][16], tv[4][16], tw[4][16];\n"
        "    chern_diag_body(valid, valid ? g_loc : 0u, 16u, sub_id, base, 17u, A[slot], Q[slot],\n"
        "                    d[slot], e[slot], betas[slot], gc[slot], gs[slot],\n"
        "                    meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                    rvecs, h_r, gauge, u_occ, st, cp);\n"
        "}\n"
        "\n"
        "static inline float2 cm_link_det(uint n_orb, uint n_occ,\n"
        "                                 device const float2 *ua,\n"
        "                                 device const float2 *ub) {\n"
        "    if (n_occ == 1u) {\n"
        "        float2 s = float2(0.0f);\n"
        "        for (uint p = 0u; p < n_orb; p++) s += cm_cmul_conj_a(ua[p], ub[p]);\n"
        "        if (!all(isfinite(s))) return float2(NAN, NAN);\n"
        "        float mag = cm_safe_hypot(s.x, s.y);\n"
        "        return mag >= CM_FLT_MIN ? (s / mag) : float2(1.0f, 0.0f);\n"
        "    }\n"
        "    float2 M[64];\n"
        "    for (uint a = 0u; a < n_occ; a++) {\n"
        "        for (uint b = 0u; b < n_occ; b++) {\n"
        "            float2 s = float2(0.0f);\n"
        "            for (uint p = 0u; p < n_orb; p++)\n"
        "                s += cm_cmul_conj_a(ua[a * n_orb + p], ub[b * n_orb + p]);\n"
        "            M[a * n_occ + b] = s;\n"
        "        }\n"
        "    }\n"
        "    float2 det;\n"
        "    if (n_occ == 2u) {\n"
        "        det = cm_cmul(M[0], M[3]) - cm_cmul(M[1], M[2]);\n"
        "    } else {\n"
        "        det = float2(1.0f, 0.0f);\n"
        "        for (uint k = 0u; k < n_occ; k++) {\n"
        "            uint best = k; float bm = -1.0f;\n"
        "            for (uint i = k; i < n_occ; i++) {\n"
        "                float mg = cm_safe_hypot(M[i * n_occ + k].x, M[i * n_occ + k].y);\n"
        "                if (mg > bm) { bm = mg; best = i; }\n"
        "            }\n"
        "            if (!(bm > 0.0f)) return float2(1.0f, 0.0f);\n"
        "            if (best != k) {\n"
        "                det = -det;\n"
        "                for (uint j = k; j < n_occ; j++) {\n"
        "                    float2 t = M[k * n_occ + j];\n"
        "                    M[k * n_occ + j] = M[best * n_occ + j];\n"
        "                    M[best * n_occ + j] = t;\n"
        "                }\n"
        "            }\n"
        "            float2 piv = M[k * n_occ + k];\n"
        "            det = cm_cmul(det, piv);\n"
        "            for (uint i = k + 1u; i < n_occ; i++) {\n"
        "                float2 lf = cm_cdiv(M[i * n_occ + k], piv);\n"
        "                for (uint j = k + 1u; j < n_occ; j++)\n"
        "                    M[i * n_occ + j] -= cm_cmul(lf, M[k * n_occ + j]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (!all(isfinite(det))) return float2(NAN, NAN);\n"
        "    float mag = cm_safe_hypot(det.x, det.y);\n"
        "    return mag >= CM_FLT_MIN ? (det / mag) : float2(1.0f, 0.0f);\n"
        "}\n"
        "\n"
        "kernel void k_chern_links(\n"
        "    device const float2 *u_occ [[buffer(0)]],\n"
        "    device float4 *links [[buffer(1)]],\n"
        "    device CmStat *st [[buffer(2)]],\n"
        "    constant CmChernP &cp [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint grid_n = cp.nx * cp.ny;\n"
        "    uint ns = cp.s1 - cp.s0;\n"
        "    if (gid >= ns * grid_n) return;\n"
        "    uint s_loc = gid / grid_n;\n"
        "    uint rem = gid - s_loc * grid_n;\n"
        "    uint j = rem / cp.nx, i = rem - j * cp.nx;\n"
        "    uint ip = (i + 1u < cp.nx) ? (i + 1u) : 0u;\n"
        "    uint jp = (j + 1u < cp.ny) ? (j + 1u) : 0u;\n"
        "    uint occ_str = cp.n_occ * cp.n_orb;\n"
        "    uint base = s_loc * grid_n;\n"
        "    device const float2 *ua = u_occ + (base + rem) * occ_str;\n"
        "    device const float2 *ux_b = u_occ + (base + j * cp.nx + ip) * occ_str;\n"
        "    device const float2 *uy_b = u_occ + (base + jp * cp.nx + i) * occ_str;\n"
        "    float2 ux = cm_link_det(cp.n_orb, cp.n_occ, ua, ux_b);\n"
        "    float2 uy = cm_link_det(cp.n_orb, cp.n_occ, ua, uy_b);\n"
        "    if (!all(isfinite(ux)) || !all(isfinite(uy))) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    links[gid] = float4(ux.x, ux.y, uy.x, uy.y);\n"
        "}\n"
        "\n"
        "kernel void k_chern_plaq_reduce(\n"
        "    device const float4 *links [[buffer(0)]],\n"
        "    device float *chern_out [[buffer(1)]],\n"
        "    device float *berry_out [[buffer(2)]],\n"
        "    device float *wilson_out [[buffer(3)]],\n"
        "    device CmStat *st [[buffer(4)]],\n"
        "    constant CmChernP &cp [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint s_loc = tgid;\n"
        "    uint s = cp.s0 + s_loc;\n"
        "    if (s >= cp.s1) return;\n"
        "    uint grid_n = cp.nx * cp.ny;\n"
        "    uint base = s_loc * grid_n;\n"
        "    float2 f_sum = float2(0.0f);\n"
        "    float2 f_abs = float2(0.0f);\n"
        "    for (uint idx = tid; idx < grid_n; idx += 128u) {\n"
        "        uint j = idx / cp.nx, i = idx - j * cp.nx;\n"
        "        uint ip = (i + 1u < cp.nx) ? (i + 1u) : 0u;\n"
        "        uint jp = (j + 1u < cp.ny) ? (j + 1u) : 0u;\n"
        "        float4 l0 = links[base + idx];\n"
        "        float4 lx = links[base + j * cp.nx + ip];\n"
        "        float4 ly = links[base + jp * cp.nx + i];\n"
        "        float2 a = cm_cmul(l0.xy, lx.zw);\n"
        "        float2 b = cm_cmul(ly.xy, l0.zw);\n"
        "        float2 pl = cm_cmul_conj_b(a, b);\n"
        "        float py = (pl.y == 0.0f) ? 0.0f : pl.y;\n"
        "        float fxy = atan2(py, pl.x);\n"
        "        if ((cp.mask & 2u) != 0u) berry_out[s * grid_n + idx] = fxy;\n"
        "        f_sum = df2_add_f(f_sum, fxy);\n"
        "        f_abs = df2_add_f(f_abs, fabs(fxy));\n"
        "    }\n"
        "    if ((cp.mask & 4u) != 0u) {\n"
        "        for (uint j = tid; j < cp.ny; j += 128u) {\n"
        "            float2 w = float2(1.0f, 0.0f);\n"
        "            for (uint i = 0u; i < cp.nx; i++) {\n"
        "                float2 ux = links[base + j * cp.nx + i].xy;\n"
        "                w = cm_cmul(w, ux);\n"
        "                float wm = cm_safe_hypot(w.x, w.y);\n"
        "                if (wm > 0.0f) w /= wm;\n"
        "            }\n"
        "            float wy = (w.y == 0.0f) ? 0.0f : w.y;\n"
        "            wilson_out[s * cp.ny + j] = atan2(wy, w.x);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sh_sum[128], sh_abs[128];\n"
        "    sh_sum[tid] = f_sum; sh_abs[tid] = f_abs;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 64u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sh_sum[tid] = df2_add(sh_sum[tid], sh_sum[tid + off]);\n"
        "            sh_abs[tid] = df2_add(sh_abs[tid], sh_abs[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float c_val = (sh_sum[0].x + sh_sum[0].y) / CM_TWO_PI;\n"
        "        if (!isfinite(c_val)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        chern_out[s] = c_val;\n"
        "        if (cp.want_stats != 0u) {\n"
        "            cm_atomic_add_f(&st->total_u, c_val);\n"
        "            cm_atomic_add_f(&st->aux_u, (sh_abs[0].x + sh_abs[0].y) / CM_TWO_PI);\n"
        "            if (fabs(c_val) > 0.5f)\n"
        "                atomic_fetch_add_explicit(&st->counts[0], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 3 (KPM) & Pillar 4 (NEGF)
// ---------------------------------------------------------------------------

static NSString *condmat_msl_part3(void)
{
    static const char s[] =
        "\n"
        "kernel void k_kpm_validate(\n"
        "    device const uint *row_ptr [[buffer(0)]],\n"
        "    device const uint *col_idx [[buffer(1)]],\n"
        "    device const float *vals [[buffer(2)]],\n"
        "    device const float *v_vals [[buffer(3)]],\n"
        "    device const float *energies [[buffer(4)]],\n"
        "    device CmStat *st [[buffer(5)]],\n"
        "    constant CmKpmP &kp [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint nthr [[threads_per_grid]]) {\n"
        "    uint bad_nf = 0u, bad_rg = 0u;\n"
        "    if (gid == 0u) {\n"
        "        if (row_ptr[0] != 0u || row_ptr[kp.n_sites] != kp.nnz) bad_rg = 1u;\n"
        "        if ((kp.mask & 4u) != 0u) {\n"
        "            float xf = (kp.e_fermi - kp.e_center) / kp.e_scale;\n"
        "            float omx2 = 1.0f - xf * xf;\n"
        "            if (!isfinite(xf) || !isfinite(omx2) || !(omx2 >= CM_FLT_MIN)) bad_rg = 1u;\n"
        "        }\n"
        "    }\n"
        "    for (uint i = gid; i < kp.n_sites; i += nthr) {\n"
        "        if (row_ptr[i] > row_ptr[i + 1u]) bad_rg = 1u;\n"
        "    }\n"
        "    for (uint e = gid; e < kp.nnz; e += nthr) {\n"
        "        if (col_idx[e] >= kp.n_sites) bad_rg = 1u;\n"
        "        if (!isfinite(vals[e])) bad_nf = 1u;\n"
        "        if ((kp.mask & 4u) != 0u && !isfinite(v_vals[e])) bad_nf = 1u;\n"
        "    }\n"
        "    if ((kp.mask & 6u) != 0u) {\n"
        "        for (uint k = gid; k < kp.n_energies; k += nthr) {\n"
        "            float ek = energies[k];\n"
        "            if (!isfinite(ek)) bad_nf = 1u;\n"
        "            else {\n"
        "                float x = (ek - kp.e_center) / kp.e_scale;\n"
        "                float omx2 = 1.0f - x * x;\n"
        "                if (!isfinite(x) || !isfinite(omx2) || !(omx2 >= CM_FLT_MIN)) bad_rg = 1u;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (bad_nf != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    if (bad_rg != 0u) cm_mark_status(st, CM_ST_RANGE);\n"
        "}\n"
        "\n"
        "kernel void k_kpm_init(\n"
        "    device float *t0 [[buffer(0)]],\n"
        "    device float *phi [[buffer(1)]],\n"
        "    device CmStat *st [[buffer(2)]],\n"
        "    constant CmKpmP &kp [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= kp.n_sites) return;\n"
        "    uint r = kp.n_rand_vecs;\n"
        "    float s = kp.inv_sqrt_n;\n"
        "    float c0 = kp.phi_coeff;\n"
        "    bool do_phi = ((kp.mask & 4u) != 0u);\n"
        "    uint base = gid * r;\n"
        "    for (uint rb = 0u; rb < r; rb += 4u) {\n"
        "        uint4 pr = cm_philox(gid, rb, 0u, CM_PHILOX_TAG, kp.k0, kp.k1);\n"
        "        uint lim = (rb + 4u <= r) ? 4u : (r - rb);\n"
        "        for (uint j = 0u; j < lim; j++) {\n"
        "            float v = ((pr[j] & 1u) != 0u) ? s : -s;\n"
        "            t0[base + rb + j] = v;\n"
        "            if (do_phi) phi[base + rb + j] = c0 * v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_kpm_spmm_v(\n"
        "    device const uint *row_ptr [[buffer(0)]],\n"
        "    device const uint *col_idx [[buffer(1)]],\n"
        "    device const float *v_vals [[buffer(2)]],\n"
        "    device const float *x_in [[buffer(3)]],\n"
        "    device float *y_out [[buffer(4)]],\n"
        "    device CmStat *st [[buffer(5)]],\n"
        "    constant CmKpmP &kp [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint r = kp.n_rand_vecs;\n"
        "    uint tot = kp.n_sites * r;\n"
        "    if (gid >= tot) return;\n"
        "    uint i = gid / r, rv = gid - i * r;\n"
        "    uint p0 = row_ptr[i], p1 = row_ptr[i + 1u];\n"
        "    float acc = 0.0f;\n"
        "    for (uint e = p0; e < p1; e++) acc += v_vals[e] * x_in[col_idx[e] * r + rv];\n"
        "    if (!isfinite(acc)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    y_out[gid] = acc;\n"
        "}\n"
        "\n"
        "// Fused Chebyshev SpMM + in-place ping-pong + TG partial dot sums\n"
        "kernel void k_kpm_step(\n"
        "    device const uint *row_ptr [[buffer(0)]],\n"
        "    device const uint *col_idx [[buffer(1)]],\n"
        "    device const float *vals [[buffer(2)]],\n"
        "    device const float *in_a [[buffer(3)]],\n"
        "    device float *in_b [[buffer(4)]],\n"
        "    device const float *aux_v [[buffer(5)]],\n"
        "    device float *phi_acc [[buffer(6)]],\n"
        "    device float4 *red_out [[buffer(7)]],\n"
        "    device CmStat *st [[buffer(8)]],\n"
        "    constant CmKpmP &kp [[buffer(9)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint r = kp.n_rand_vecs;\n"
        "    uint tot = kp.n_sites * r;\n"
        "    uint stride = kp.n_tgs * 256u;\n"
        "    float2 d0 = float2(0.0f), d1 = float2(0.0f);\n"
        "    uint bad = 0u;\n"
        "    bool do_phi = ((kp.mask & 4u) != 0u && kp.mode <= 1u);\n"
        "    float b_cen = kp.e_center, e_scl = kp.e_scale, phi_c = kp.phi_coeff;\n"
        "    for (uint idx = tgid * 256u + tid; idx < tot; idx += stride) {\n"
        "        uint i = idx / r, rv = idx - i * r;\n"
        "        uint p0 = row_ptr[i], p1 = row_ptr[i + 1u];\n"
        "        float acc = 0.0f;\n"
        "        for (uint e = p0; e < p1; e++) acc += vals[e] * in_a[col_idx[e] * r + rv];\n"
        "        float cv = in_a[idx];\n"
        "        float hv = (acc - b_cen * cv) / e_scl;\n"
        "        float yv = (kp.mode == 0u || kp.mode == 3u) ? hv : (2.0f * hv - in_b[idx]);\n"
        "        if (!isfinite(yv)) bad = 1u;\n"
        "        in_b[idx] = yv;\n"
        "        if (do_phi) {\n"
        "            float pv = phi_acc[idx] + phi_c * yv;\n"
        "            if (!isfinite(pv)) bad = 1u;\n"
        "            phi_acc[idx] = pv;\n"
        "        }\n"
        "        if (kp.mode >= 2u) {\n"
        "            float av = aux_v[idx];\n"
        "            d0 = df2_add_f(d0, av * cv);\n"
        "            d1 = df2_add_f(d1, av * yv);\n"
        "        } else {\n"
        "            d0 = df2_add_f(d0, cv * cv);\n"
        "            d1 = df2_add_f(d1, yv * cv);\n"
        "        }\n"
        "    }\n"
        "    if (bad != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    threadgroup float2 sh0[256], sh1[256];\n"
        "    sh0[tid] = d0; sh1[tid] = d1;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sh0[tid] = df2_add(sh0[tid], sh0[tid + off]);\n"
        "            sh1[tid] = df2_add(sh1[tid], sh1[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        red_out[kp.step_idx * kp.n_tgs + tgid] = float4(sh0[0].x, sh0[0].y, sh1[0].x, sh1[0].y);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast float4-vectorized Chebyshev step when (n_rand_vecs & 3u) == 0u\n"
        "kernel void k_kpm_step4(\n"
        "    device const uint *row_ptr [[buffer(0)]],\n"
        "    device const uint *col_idx [[buffer(1)]],\n"
        "    device const float *vals [[buffer(2)]],\n"
        "    device const float4 *in_a [[buffer(3)]],\n"
        "    device float4 *in_b [[buffer(4)]],\n"
        "    device const float4 *aux_v [[buffer(5)]],\n"
        "    device float4 *phi_acc [[buffer(6)]],\n"
        "    device float4 *red_out [[buffer(7)]],\n"
        "    device CmStat *st [[buffer(8)]],\n"
        "    constant CmKpmP &kp [[buffer(9)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint r4 = kp.n_rand_vecs >> 2u;\n"
        "    uint tot = kp.n_sites * r4;\n"
        "    uint stride = kp.n_tgs * 256u;\n"
        "    float2 d0 = float2(0.0f), d1 = float2(0.0f);\n"
        "    uint bad = 0u;\n"
        "    bool do_phi = ((kp.mask & 4u) != 0u && kp.mode <= 1u);\n"
        "    float b_cen = kp.e_center, e_scl = kp.e_scale, phi_c = kp.phi_coeff;\n"
        "    for (uint idx = tgid * 256u + tid; idx < tot; idx += stride) {\n"
        "        uint i = idx / r4, rv4 = idx - i * r4;\n"
        "        uint p0 = row_ptr[i], p1 = row_ptr[i + 1u];\n"
        "        float4 acc = float4(0.0f);\n"
        "        for (uint e = p0; e < p1; e++) acc += vals[e] * in_a[col_idx[e] * r4 + rv4];\n"
        "        float4 cv = in_a[idx];\n"
        "        float4 hv = (acc - b_cen * cv) / e_scl;\n"
        "        float4 yv = (kp.mode == 0u || kp.mode == 3u) ? hv : (2.0f * hv - in_b[idx]);\n"
        "        if (!all(isfinite(yv))) bad = 1u;\n"
        "        in_b[idx] = yv;\n"
        "        if (do_phi) {\n"
        "            float4 pv = phi_acc[idx] + phi_c * yv;\n"
        "            if (!all(isfinite(pv))) bad = 1u;\n"
        "            phi_acc[idx] = pv;\n"
        "        }\n"
        "        float4 p0v, p1v;\n"
        "        if (kp.mode >= 2u) {\n"
        "            float4 av = aux_v[idx];\n"
        "            p0v = av * cv; p1v = av * yv;\n"
        "        } else {\n"
        "            p0v = cv * cv; p1v = yv * cv;\n"
        "        }\n"
        "        d0 = df2_add_f(d0, (p0v.x + p0v.y) + (p0v.z + p0v.w));\n"
        "        d1 = df2_add_f(d1, (p1v.x + p1v.y) + (p1v.z + p1v.w));\n"
        "    }\n"
        "    if (bad != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    threadgroup float2 sh0[256], sh1[256];\n"
        "    sh0[tid] = d0; sh1[tid] = d1;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sh0[tid] = df2_add(sh0[tid], sh0[tid + off]);\n"
        "            sh1[tid] = df2_add(sh1[tid], sh1[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        red_out[kp.step_idx * kp.n_tgs + tgid] = float4(sh0[0].x, sh0[0].y, sh1[0].x, sh1[0].y);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_kpm_moments_fin(\n"
        "    device const float4 *red_in [[buffer(0)]],\n"
        "    device float *moments_out [[buffer(1)]],\n"
        "    device float *kappa_out [[buffer(2)]],\n"
        "    device CmStat *st [[buffer(3)]],\n"
        "    constant CmKpmP &kp [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    threadgroup float mu0_s, mu1_s;\n"
        "    if (tid == 0u) {\n"
        "        float2 s0 = float2(0.0f), s1 = float2(0.0f);\n"
        "        for (uint g = 0u; g < kp.n_tgs; g++) {\n"
        "            float4 v = red_in[g];\n"
        "            s0 = df2_add(s0, v.xy);\n"
        "            s1 = df2_add(s1, v.zw);\n"
        "        }\n"
        "        float m0 = (s0.x + s0.y) / float(kp.n_rand_vecs);\n"
        "        float m1 = (s1.x + s1.y) / float(kp.n_rand_vecs);\n"
        "        if (!isfinite(m0) || !isfinite(m1)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        mu0_s = m0; mu1_s = m1;\n"
        "        moments_out[0] = m0;\n"
        "        moments_out[1] = m1;\n"
        "        if (kp.want_stats != 0.0f) {\n"
        "            cm_atomic_add_f(&st->total_u, m0);\n"
        "            cm_atomic_add_f(&st->aux_u, m0 + m1);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float m0 = mu0_s, m1 = mu1_s;\n"
        "    uint half_steps = (kp.n_moments + 1u) / 2u;\n"
        "    for (uint s = 1u + tid; s < half_steps; s += 256u) {\n"
        "        float2 s0 = float2(0.0f), s1 = float2(0.0f);\n"
        "        uint off = s * kp.n_tgs;\n"
        "        for (uint g = 0u; g < kp.n_tgs; g++) {\n"
        "            float4 v = red_in[off + g];\n"
        "            s0 = df2_add(s0, v.xy);\n"
        "            s1 = df2_add(s1, v.zw);\n"
        "        }\n"
        "        float v0 = 2.0f * ((s0.x + s0.y) / float(kp.n_rand_vecs)) - m0;\n"
        "        float v1 = 2.0f * ((s1.x + s1.y) / float(kp.n_rand_vecs)) - m1;\n"
        "        if (2u * s < kp.n_moments) {\n"
        "            if (!isfinite(v0)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "            moments_out[2u * s] = v0;\n"
        "            if (kp.want_stats != 0.0f) cm_atomic_add_f(&st->aux_u, v0);\n"
        "        }\n"
        "        if (2u * s + 1u < kp.n_moments) {\n"
        "            if (!isfinite(v1)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "            moments_out[2u * s + 1u] = v1;\n"
        "            if (kp.want_stats != 0.0f) cm_atomic_add_f(&st->aux_u, v1);\n"
        "        }\n"
        "    }\n"
        "    if ((kp.mask & 4u) != 0u) {\n"
        "        uint base_b = kp.n_moments;\n"
        "        for (uint n = tid; n < kp.n_moments; n += 256u) {\n"
        "            uint slot = (n == 0u) ? 0u : (n - 1u);\n"
        "            float2 acc = float2(0.0f);\n"
        "            uint off = (base_b + slot) * kp.n_tgs;\n"
        "            for (uint g = 0u; g < kp.n_tgs; g++) {\n"
        "                float4 v = red_in[off + g];\n"
        "                acc = df2_add(acc, (n == 0u) ? v.xy : v.zw);\n"
        "            }\n"
        "            float kv = (acc.x + acc.y) / float(kp.n_rand_vecs);\n"
        "            if (!isfinite(kv)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "            kappa_out[n] = kv;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_kpm_reconstruct(\n"
        "    device const float *moments [[buffer(0)]],\n"
        "    device const float *kappa [[buffer(1)]],\n"
        "    device const float *g_damp [[buffer(2)]],\n"
        "    device const float *energies [[buffer(3)]],\n"
        "    device float *dos_out [[buffer(4)]],\n"
        "    device float *cond_out [[buffer(5)]],\n"
        "    device CmStat *st [[buffer(6)]],\n"
        "    constant CmKpmP &kp [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= kp.n_energies) return;\n"
        "    float x = (energies[gid] - kp.e_center) / kp.e_scale;\n"
        "    float s_omx2 = sqrt(1.0f - x * x);\n"
        "    if ((kp.mask & 2u) != 0u) {\n"
        "        float b1 = 0.0f, b2 = 0.0f;\n"
        "        for (uint n = kp.n_moments - 1u; n >= 1u; n--) {\n"
        "            float bn = 2.0f * x * b1 - b2 + 2.0f * g_damp[n] * moments[n];\n"
        "            b2 = b1; b1 = bn;\n"
        "        }\n"
        "        float res = ((x * b1 - b2 + g_damp[0] * moments[0]) / kp.e_scale) / (CM_PI * s_omx2);\n"
        "        if (!isfinite(res)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        dos_out[gid] = res;\n"
        "    }\n"
        "    if ((kp.mask & 4u) != 0u) {\n"
        "        float b1 = 0.0f, b2 = 0.0f;\n"
        "        for (uint n = kp.n_moments - 1u; n >= 1u; n--) {\n"
        "            float bn = 2.0f * x * b1 - b2 + 2.0f * g_damp[n] * kappa[n];\n"
        "            b2 = b1; b1 = bn;\n"
        "        }\n"
        "        float res = ((x * b1 - b2 + g_damp[0] * kappa[0]) / kp.e_scale) / s_omx2;\n"
        "        if (!isfinite(res)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        cond_out[gid] = res;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 4: NEGF validation & sub-simdgroup Sancho-Rubio + RGF kernels\n"
        "kernel void k_negf_validate(\n"
        "    device const float *energies [[buffer(0)]],\n"
        "    device const float *h0_l [[buffer(1)]],\n"
        "    device const float *v_l [[buffer(2)]],\n"
        "    device const float *h0_r [[buffer(3)]],\n"
        "    device const float *v_r [[buffer(4)]],\n"
        "    device const float *h_dev [[buffer(5)]],\n"
        "    device const float *v_dev [[buffer(6)]],\n"
        "    device const float *dis [[buffer(7)]],\n"
        "    device CmStat *st [[buffer(8)]],\n"
        "    constant CmNegfP &np [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint nthr [[threads_per_grid]]) {\n"
        "    uint ne = np.e1 - np.e0;\n"
        "    uint ww2 = np.n_ch * np.n_ch * 2u;\n"
        "    uint n_hd = np.n_layers * ww2;\n"
        "    uint n_vd = (np.n_layers > 1u) ? ((np.n_layers - 1u) * ww2) : 0u;\n"
        "    uint n_dis = ((np.mask & 1u) != 0u) ? (ne * np.n_layers * np.n_ch) : 0u;\n"
        "    uint tot = ne + 4u * ww2 + n_hd + n_vd + n_dis;\n"
        "    uint bad = 0u;\n"
        "    for (uint i = gid; i < tot; i += nthr) {\n"
        "        float v;\n"
        "        if (i < ne) v = energies[np.e0 + i];\n"
        "        else if (i < ne + ww2) v = h0_l[i - ne];\n"
        "        else if (i < ne + 2u * ww2) v = v_l[i - ne - ww2];\n"
        "        else if (i < ne + 3u * ww2) v = h0_r[i - ne - 2u * ww2];\n"
        "        else if (i < ne + 4u * ww2) v = v_r[i - ne - 3u * ww2];\n"
        "        else if (i < ne + 4u * ww2 + n_hd) v = h_dev[i - ne - 4u * ww2];\n"
        "        else if (i < ne + 4u * ww2 + n_hd + n_vd) v = v_dev[i - ne - 4u * ww2 - n_hd];\n"
        "        else v = dis[np.e0 * np.n_layers * np.n_ch + (i - ne - 4u * ww2 - n_hd - n_vd)];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "    }\n"
        "    if (bad != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "}\n"
        "\n"
        "// Sub-simdgroup in-place complex W x W LU inversion (S -> S^-1, 0 extra TG matrices)\n"
        "static inline bool cm_cmat_inv_inplace_sub(\n"
        "    bool active, uint w, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float2 *S, threadgroup uint *piv) {\n"
        "    bool ok = active;\n"
        "    if (ok && sub_id < w) piv[sub_id] = sub_id;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = 0u; k < w; k++) {\n"
        "        float mg = (ok && sub_id >= k && sub_id < w)\n"
        "            ? cm_safe_hypot(S[sub_id * str + k].x, S[sub_id * str + k].y) : -1.0f;\n"
        "        float bmag = sub_max_f(mg, sgw);\n"
        "        if (ok && (!isfinite(bmag) || !(bmag > 0.0f))) ok = false;\n"
        "        uint cand = (ok && sub_id >= k && sub_id < w && mg == bmag) ? sub_id : 99u;\n"
        "        uint c2 = simd_shuffle_xor(cand, 1u); cand = c2 < cand ? c2 : cand;\n"
        "        c2 = simd_shuffle_xor(cand, 2u); cand = c2 < cand ? c2 : cand;\n"
        "        c2 = simd_shuffle_xor(cand, 4u); cand = c2 < cand ? c2 : cand;\n"
        "        if (sgw >= 16u) { c2 = simd_shuffle_xor(cand, 8u); cand = c2 < cand ? c2 : cand; }\n"
        "        uint best = cand;\n"
        "        if (ok && best < w && best != k) {\n"
        "            if (sub_id == 0u) { uint tp = piv[k]; piv[k] = piv[best]; piv[best] = tp; }\n"
        "            if (sub_id < w) {\n"
        "                float2 t = S[k * str + sub_id];\n"
        "                S[k * str + sub_id] = S[best * str + sub_id];\n"
        "                S[best * str + sub_id] = t;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ok && sub_id > k && sub_id < w) {\n"
        "            float2 dk = S[k * str + k];\n"
        "            float2 lf = cm_cdiv(S[sub_id * str + k], dk);\n"
        "            S[sub_id * str + k] = lf;\n"
        "            for (uint j = k + 1u; j < w; j++) {\n"
        "                S[sub_id * str + j] -= cm_cmul(lf, S[k * str + j]);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    bool ok_loc = ok;\n"
        "    float2 col_v[16];\n"
        "    if (ok && sub_id < w) {\n"
        "        float2 y[16];\n"
        "        for (uint i = 0u; i < w; i++) {\n"
        "            float2 s = (piv[i] == sub_id) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
        "            for (uint j = 0u; j < i; j++) s -= cm_cmul(S[i * str + j], y[j]);\n"
        "            y[i] = s;\n"
        "        }\n"
        "        for (int ii = int(w) - 1; ii >= 0; ii--) {\n"
        "            uint i = uint(ii);\n"
        "            float2 s = y[i];\n"
        "            for (uint j = i + 1u; j < w; j++) s -= cm_cmul(S[i * str + j], col_v[j]);\n"
        "            float2 xv = cm_cdiv(s, S[i * str + i]);\n"
        "            if (!all(isfinite(xv))) ok_loc = false;\n"
        "            col_v[i] = xv;\n"
        "        }\n"
        "    }\n"
        "    uint bad_any = ok_loc ? 0u : 1u;\n"
        "    bad_any |= simd_shuffle_xor(bad_any, 1u);\n"
        "    bad_any |= simd_shuffle_xor(bad_any, 2u);\n"
        "    bad_any |= simd_shuffle_xor(bad_any, 4u);\n"
        "    if (sgw >= 16u) bad_any |= simd_shuffle_xor(bad_any, 8u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    bool ret = active && (bad_any == 0u);\n"
        "    if (ret && sub_id < w) {\n"
        "        for (uint i = 0u; i < w; i++) S[i * str + sub_id] = col_v[i];\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    (void)base;\n"
        "    return ret;\n"
        "}\n"
        "\n"
        "static inline void cm_cmat_mul_sub(bool active, uint w, uint sub_id, uint str,\n"
        "                                   threadgroup const float2 *A,\n"
        "                                   threadgroup const float2 *B,\n"
        "                                   threadgroup float2 *C) {\n"
        "    if (active && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 s = float2(0.0f);\n"
        "            for (uint k = 0u; k < w; k++) s += cm_cmul(A[ro + k], B[k * str + j]);\n"
        "            C[ro + j] = s;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "// Fast 3-matrix FP32 Sancho-Rubio + 8-step FP32 Dyson polish (outputs Sigma in AL!)\n"
        "static inline bool cm_sancho_rubio_fp32_sub(\n"
        "    bool active, uint w, uint sgw, uint sub_id, uint base, uint str,\n"
        "    float e_re, float eta, uint max_it, float tol,\n"
        "    device const float2 *h0_in, device const float2 *v_in,\n"
        "    threadgroup float2 *AL, threadgroup float2 *BE,\n"
        "    threadgroup float2 *S, threadgroup uint *piv,\n"
        "    thread uint &iters_used, thread bool &need_fb) {\n"
        "    bool ok = active;\n"
        "    bool done = !active;\n"
        "    need_fb = false;\n"
        "    float2 es_row[16], ep_row[16];\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 hij = h0_in[sub_id * w + j], hji = h0_in[j * w + sub_id];\n"
        "            float2 hs = float2(0.5f * (hij.x + hji.x), (sub_id == j) ? 0.0f : 0.5f * (hij.y - hji.y));\n"
        "            es_row[j] = hs; ep_row[j] = hs;\n"
        "            AL[ro + j] = v_in[sub_id * w + j];\n"
        "            float2 vj = v_in[j * w + sub_id];\n"
        "            BE[ro + j] = float2(vj.x, -vj.y);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint it_used = 0u;\n"
        "    for (uint it = 0u; it < max_it; it++) {\n"
        "        if (simd_all(done)) break;\n"
        "        bool run = ok && !done;\n"
        "        if (run && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 z = (sub_id == j) ? float2(e_re, eta) : float2(0.0f);\n"
        "                S[ro + j] = z - ep_row[j];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool inv_ok = cm_cmat_inv_inplace_sub(run, w, sgw, sub_id, base, str, S, piv);\n"
        "        if (run && !inv_ok) { ok = false; done = true; run = false; }\n"
        "        float2 t_row[16], na_row[16];\n"
        "        if (run && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 s = float2(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) s += cm_cmul(AL[ro + k], S[k * str + j]);\n"
        "                t_row[j] = s;\n"
        "            }\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 sna = float2(0.0f), sab = float2(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) {\n"
        "                    float2 tv = t_row[k];\n"
        "                    sna += cm_cmul(tv, AL[k * str + j]);\n"
        "                    sab += cm_cmul(tv, BE[k * str + j]);\n"
        "                }\n"
        "                na_row[j] = sna;\n"
        "                es_row[j] += sab;\n"
        "                ep_row[j] += sab;\n"
        "            }\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 s = float2(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) s += cm_cmul(BE[ro + k], S[k * str + j]);\n"
        "                t_row[j] = s;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float rmx = 0.0f;\n"
        "        if (run && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 snb = float2(0.0f), sba = float2(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) {\n"
        "                    float2 tv = t_row[k];\n"
        "                    snb += cm_cmul(tv, BE[k * str + j]);\n"
        "                    sba += cm_cmul(tv, AL[k * str + j]);\n"
        "                }\n"
        "                S[ro + j] = snb;\n"
        "                ep_row[j] += sba;\n"
        "                float ma = cm_safe_hypot(na_row[j].x, na_row[j].y);\n"
        "                float mb = cm_safe_hypot(snb.x, snb.y);\n"
        "                if (ma > rmx) rmx = ma;\n"
        "                if (mb > rmx) rmx = mb;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (run && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) { AL[ro + j] = na_row[j]; BE[ro + j] = S[ro + j]; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float gmx = sub_max_f(rmx, sgw);\n"
        "        if (run) { it_used = it + 1u; if (gmx <= tol) done = true; }\n"
        "    }\n"
        "    iters_used = it_used;\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 z = (sub_id == j) ? float2(e_re, eta) : float2(0.0f);\n"
        "            S[ro + j] = z - es_row[j];\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    ok = cm_cmat_inv_inplace_sub(ok, w, sgw, sub_id, base, str, S, piv);\n"
        "    if (active && !ok) { need_fb = true; return false; }\n"
        "    // Load original symmetrized H0 into es_row, check Dyson closure, and run up to 8\n"
        "    // fast FP32 damped-Dyson polish steps to crush ~95% of near-pole FP32 drift!\n"
        "    if (ok && sub_id < w) {\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 hij = h0_in[sub_id * w + j], hji = h0_in[j * w + sub_id];\n"
        "            es_row[j] = float2(0.5f * (hij.x + hji.x), (sub_id == j) ? 0.0f : 0.5f * (hij.y - hji.y));\n"
        "        }\n"
        "    }\n"
        "    float fb_thr = (eta < 5e-4f) ? 5e-6f : 1e-4f;\n"
        "    float g_dres = 0.0f;\n"
        "    for (uint pass = 0u; pass < 9u; pass++) {\n"
        "        bool run_p = ok && (pass == 0u || (g_dres > fb_thr && g_dres < 0.5f));\n"
        "        if (simd_all(!run_p)) break;\n"
        "        if (run_p && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            float2 vg_row[16];\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 s = float2(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) s += cm_cmul(v_in[sub_id * w + k], S[k * str + j]);\n"
        "                vg_row[j] = s;\n"
        "            }\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 sig = float2(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) sig += cm_cmul_conj_b(vg_row[k], v_in[j * w + k]);\n"
        "                float2 z = (sub_id == j) ? float2(e_re, eta) : float2(0.0f);\n"
        "                AL[ro + j] = sig;\n"
        "                BE[ro + j] = z - es_row[j] - sig;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float dres = 0.0f;\n"
        "        if (run_p && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            if (S[ro + sub_id].y > 1e-5f) dres = 1.0f;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 v = float2(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) v += cm_cmul(S[ro + k], BE[k * str + j]);\n"
        "                if (sub_id == j) v.x -= 1.0f;\n"
        "                float mg = cm_safe_hypot(v.x, v.y);\n"
        "                if (mg > dres) dres = mg;\n"
        "            }\n"
        "        }\n"
        "        float g_cur = sub_max_f(dres, sgw);\n"
        "        if (run_p) g_dres = g_cur;\n"
        "        bool do_step = run_p && (pass < 8u) && (g_dres > fb_thr && g_dres < 0.5f);\n"
        "        if (simd_all(!do_step)) break;\n"
        "        bool pok = cm_cmat_inv_inplace_sub(do_step, w, sgw, sub_id, base, str, BE, piv);\n"
        "        if (do_step && !pok) { g_dres = 1.0f; }\n"
        "        else if (do_step && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) S[ro + j] = 0.5f * (S[ro + j] + BE[ro + j]);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (ok && g_dres > fb_thr) need_fb = true;\n"
        "    return ok;\n"
        "}\n"
        "\n"
        "static inline bool cm_cmat_inv_df2_sub(\n"
        "    bool active, uint w, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float4 *U, threadgroup float4 *INV,\n"
        "    threadgroup uint *piv, threadgroup uint *meta) {\n"
        "    bool ok = active;\n"
        "    if (ok && sub_id < w) piv[sub_id] = sub_id;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = 0u; k < w; k++) {\n"
        "        float mg = (ok && sub_id >= k && sub_id < w)\n"
        "            ? cm_safe_hypot(U[sub_id * str + k].x, U[sub_id * str + k].z) : -1.0f;\n"
        "        float bmag = sub_max_f(mg, sgw);\n"
        "        if (ok && (!isfinite(bmag) || !(bmag > 0.0f))) ok = false;\n"
        "        uint cand = (ok && sub_id >= k && sub_id < w && mg == bmag) ? sub_id : 99u;\n"
        "        uint c2 = simd_shuffle_xor(cand, 1u); cand = c2 < cand ? c2 : cand;\n"
        "        c2 = simd_shuffle_xor(cand, 2u); cand = c2 < cand ? c2 : cand;\n"
        "        c2 = simd_shuffle_xor(cand, 4u); cand = c2 < cand ? c2 : cand;\n"
        "        if (sgw >= 16u) { c2 = simd_shuffle_xor(cand, 8u); cand = c2 < cand ? c2 : cand; }\n"
        "        uint best = cand;\n"
        "        if (ok && best < w && best != k) {\n"
        "            if (sub_id == 0u) { uint tp = piv[k]; piv[k] = piv[best]; piv[best] = tp; }\n"
        "            if (sub_id < w) {\n"
        "                float4 t = U[k * str + sub_id];\n"
        "                U[k * str + sub_id] = U[best * str + sub_id];\n"
        "                U[best * str + sub_id] = t;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ok && sub_id > k && sub_id < w) {\n"
        "            float4 dk = U[k * str + k];\n"
        "            float4 lf = cdf_div(U[sub_id * str + k], dk);\n"
        "            U[sub_id * str + k] = lf;\n"
        "            for (uint j = k + 1u; j < w; j++) {\n"
        "                U[sub_id * str + j] = cdf_sub(U[sub_id * str + j], cdf_mul(lf, U[k * str + j]));\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    bool ok_loc = ok;\n"
        "    if (ok && sub_id < w) {\n"
        "        float4 y[16];\n"
        "        for (uint i = 0u; i < w; i++) {\n"
        "            float4 s = (piv[i] == sub_id) ? float4(1.0f, 0.0f, 0.0f, 0.0f) : float4(0.0f);\n"
        "            for (uint j = 0u; j < i; j++) s = cdf_sub(s, cdf_mul(U[i * str + j], y[j]));\n"
        "            y[i] = s;\n"
        "        }\n"
        "        for (int ii = int(w) - 1; ii >= 0; ii--) {\n"
        "            uint i = uint(ii);\n"
        "            float4 s = y[i];\n"
        "            for (uint j = i + 1u; j < w; j++) s = cdf_sub(s, cdf_mul(U[i * str + j], INV[j * str + sub_id]));\n"
        "            float4 xv = cdf_div(s, U[i * str + i]);\n"
        "            if (!all(isfinite(xv))) ok_loc = false;\n"
        "            INV[i * str + sub_id] = xv;\n"
        "        }\n"
        "    }\n"
        "    uint bad_any = ok_loc ? 0u : 1u;\n"
        "    bad_any |= simd_shuffle_xor(bad_any, 1u);\n"
        "    bad_any |= simd_shuffle_xor(bad_any, 2u);\n"
        "    bad_any |= simd_shuffle_xor(bad_any, 4u);\n"
        "    if (sgw >= 16u) bad_any |= simd_shuffle_xor(bad_any, 8u);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    (void)base; (void)meta;\n"
        "    return active && (bad_any == 0u);\n"
        "}\n"
        "\n"
        "static inline void cm_cmat_mul_df2_sub(bool active, uint w, uint sub_id, uint str,\n"
        "                                       threadgroup const float4 *A,\n"
        "                                       threadgroup const float4 *B,\n"
        "                                       threadgroup float4 *C) {\n"
        "    if (active && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float4 s = float4(0.0f);\n"
        "            for (uint k = 0u; k < w; k++) s = cdf_add(s, cdf_mul(A[ro + k], B[k * str + j]));\n"
        "            C[ro + j] = s;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "static inline bool cm_sancho_rubio_df2_sub(\n"
        "    bool active, uint w, uint sgw, uint sub_id, uint base, uint str,\n"
        "    float e_re, float eta, uint max_it, float tol,\n"
        "    device const float2 *h0_in, device const float2 *v_in,\n"
        "    threadgroup float4 *ES, threadgroup float4 *EP,\n"
        "    threadgroup float4 *AL, threadgroup float4 *BE,\n"
        "    threadgroup float4 *T1, threadgroup float4 *T2,\n"
        "    threadgroup uint *piv, threadgroup uint *meta,\n"
        "    thread uint &iters_used) {\n"
        "    bool ok = active;\n"
        "    bool done = !active;\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 hij = h0_in[sub_id * w + j], hji = h0_in[j * w + sub_id];\n"
        "            float2 hs = float2(0.5f * (hij.x + hji.x), (sub_id == j) ? 0.0f : 0.5f * (hij.y - hji.y));\n"
        "            float4 h4 = cdf_from_f2(hs);\n"
        "            ES[ro + j] = h4; EP[ro + j] = h4;\n"
        "            AL[ro + j] = cdf_from_f2(v_in[sub_id * w + j]);\n"
        "            float2 vj = v_in[j * w + sub_id];\n"
        "            BE[ro + j] = cdf_from_f2(float2(vj.x, -vj.y));\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint it_used = 0u;\n"
        "    for (uint it = 0u; it < max_it; it++) {\n"
        "        if (simd_all(done)) break;\n"
        "        bool run = ok && !done;\n"
        "        if (run && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float4 z = (sub_id == j) ? float4(e_re, 0.0f, eta, 0.0f) : float4(0.0f);\n"
        "                T1[ro + j] = cdf_sub(z, EP[ro + j]);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool inv_ok = cm_cmat_inv_df2_sub(run, w, sgw, sub_id, base, str, T1, T2, piv, meta);\n"
        "        if (run && !inv_ok) { ok = false; done = true; run = false; }\n"
        "        cm_cmat_mul_df2_sub(run, w, sub_id, str, AL, T2, T1);\n"
        "        float4 row_na[16];\n"
        "        if (run && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float4 sna = float4(0.0f), sab = float4(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) {\n"
        "                    float4 t = T1[ro + k];\n"
        "                    sna = cdf_add(sna, cdf_mul(t, AL[k * str + j]));\n"
        "                    sab = cdf_add(sab, cdf_mul(t, BE[k * str + j]));\n"
        "                }\n"
        "                row_na[j] = sna;\n"
        "                ES[ro + j] = cdf_add(ES[ro + j], sab);\n"
        "                EP[ro + j] = cdf_add(EP[ro + j], sab);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cm_cmat_mul_df2_sub(run, w, sub_id, str, BE, T2, T1);\n"
        "        float rmx = 0.0f;\n"
        "        float4 row_nb[16];\n"
        "        if (run && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float4 snb = float4(0.0f), sba = float4(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) {\n"
        "                    float4 t = T1[ro + k];\n"
        "                    snb = cdf_add(snb, cdf_mul(t, BE[k * str + j]));\n"
        "                    sba = cdf_add(sba, cdf_mul(t, AL[k * str + j]));\n"
        "                }\n"
        "                row_nb[j] = snb;\n"
        "                EP[ro + j] = cdf_add(EP[ro + j], sba);\n"
        "                float ma = cm_safe_hypot(row_na[j].x, row_na[j].z);\n"
        "                float mb = cm_safe_hypot(snb.x, snb.z);\n"
        "                if (ma > rmx) rmx = ma;\n"
        "                if (mb > rmx) rmx = mb;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (run && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) { AL[ro + j] = row_na[j]; BE[ro + j] = row_nb[j]; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float gmx = sub_max_f(rmx, sgw);\n"
        "        if (run) {\n"
        "            it_used = it + 1u;\n"
        "            if (gmx <= tol) done = true;\n"
        "        }\n"
        "    }\n"
        "    iters_used = it_used;\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float4 z = (sub_id == j) ? float4(e_re, 0.0f, eta, 0.0f) : float4(0.0f);\n"
        "            T1[ro + j] = cdf_sub(z, ES[ro + j]);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    ok = cm_cmat_inv_df2_sub(ok, w, sgw, sub_id, base, str, T1, T2, piv, meta);\n"
        "    // Verify retarded Dyson closure & Im(g_ii) <= 0; fallback to warm-start SR + damped Dyson\n"
        "    // near exact subband centers with tiny eta (e.g., E = eps_m, eta = 1e-7).\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 hij = h0_in[sub_id * w + j], hji = h0_in[j * w + sub_id];\n"
        "            ES[ro + j] = cdf_from_f2(float2(0.5f * (hij.x + hji.x), (sub_id == j) ? 0.0f : 0.5f * (hij.y - hji.y)));\n"
        "            AL[ro + j] = cdf_from_f2(v_in[sub_id * w + j]);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    cm_cmat_mul_df2_sub(ok, w, sub_id, str, AL, T2, T1);\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float4 s = float4(0.0f);\n"
        "            for (uint k = 0u; k < w; k++) s = cdf_add(s, cdf_mul_conj_b(T1[ro + k], AL[j * str + k]));\n"
        "            float4 z = (sub_id == j) ? float4(e_re, 0.0f, eta, 0.0f) : float4(0.0f);\n"
        "            EP[ro + j] = cdf_sub(cdf_sub(z, ES[ro + j]), s);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    cm_cmat_mul_df2_sub(ok, w, sub_id, str, T2, EP, T1);\n"
        "    float dres = 0.0f;\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        if (T2[ro + sub_id].z > 1e-5f) dres = 1.0f;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 v = cdf_to_f2(T1[ro + j]);\n"
        "            if (sub_id == j) v.x -= 1.0f;\n"
        "            float mg = cm_safe_hypot(v.x, v.y);\n"
        "            if (mg > dres) dres = mg;\n"
        "        }\n"
        "    }\n"
        "    float g_dres = sub_max_f(dres, sgw);\n"
        "    bool need_fb = ok && (g_dres > 1e-3f);\n"
        "    if (!simd_all(!need_fb)) {\n"
        "        float eta_w = eta > 0.05f ? eta : 0.05f;\n"
        "        bool fb_done = !need_fb;\n"
        "        if (need_fb && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                EP[ro + j] = ES[ro + j];\n"
        "                float2 vj = v_in[j * w + sub_id];\n"
        "                BE[ro + j] = cdf_from_f2(float2(vj.x, -vj.y));\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kw = 0u; kw < 32u; kw++) {\n"
        "            if (simd_all(fb_done)) break;\n"
        "            bool run = need_fb && !fb_done;\n"
        "            if (run && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float4 z = (sub_id == j) ? float4(e_re, 0.0f, eta_w, 0.0f) : float4(0.0f);\n"
        "                    T1[ro + j] = cdf_sub(z, EP[ro + j]);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            bool iok = cm_cmat_inv_df2_sub(run, w, sgw, sub_id, base, str, T1, T2, piv, meta);\n"
        "            if (run && !iok) { fb_done = true; run = false; }\n"
        "            cm_cmat_mul_df2_sub(run, w, sub_id, str, AL, T2, T1);\n"
        "            float4 row_na[16];\n"
        "            if (run && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float4 sna = float4(0.0f), sab = float4(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) {\n"
        "                        float4 t = T1[ro + k];\n"
        "                        sna = cdf_add(sna, cdf_mul(t, AL[k * str + j]));\n"
        "                        sab = cdf_add(sab, cdf_mul(t, BE[k * str + j]));\n"
        "                    }\n"
        "                    row_na[j] = sna;\n"
        "                    ES[ro + j] = cdf_add(ES[ro + j], sab);\n"
        "                    EP[ro + j] = cdf_add(EP[ro + j], sab);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            cm_cmat_mul_df2_sub(run, w, sub_id, str, BE, T2, T1);\n"
        "            float rmx = 0.0f; float4 row_nb[16];\n"
        "            if (run && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float4 snb = float4(0.0f), sba = float4(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) {\n"
        "                        float4 t = T1[ro + k];\n"
        "                        snb = cdf_add(snb, cdf_mul(t, BE[k * str + j]));\n"
        "                        sba = cdf_add(sba, cdf_mul(t, AL[k * str + j]));\n"
        "                    }\n"
        "                    row_nb[j] = snb;\n"
        "                    EP[ro + j] = cdf_add(EP[ro + j], sba);\n"
        "                    float ma = cm_safe_hypot(row_na[j].x, row_na[j].z);\n"
        "                    float mb = cm_safe_hypot(snb.x, snb.z);\n"
        "                    if (ma > rmx) rmx = ma;\n"
        "                    if (mb > rmx) rmx = mb;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (run && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) { AL[ro + j] = row_na[j]; BE[ro + j] = row_nb[j]; }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (run && sub_max_f(rmx, sgw) <= tol) fb_done = true;\n"
        "        }\n"
        "        if (need_fb && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float4 z = (sub_id == j) ? float4(e_re, 0.0f, eta_w, 0.0f) : float4(0.0f);\n"
        "                T1[ro + j] = cdf_sub(z, ES[ro + j]);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool gw_ok = cm_cmat_inv_df2_sub(need_fb, w, sgw, sub_id, base, str, T1, T2, piv, meta);\n"
        "        if (need_fb && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 hij = h0_in[sub_id * w + j], hji = h0_in[j * w + sub_id];\n"
        "                ES[ro + j] = cdf_from_f2(float2(0.5f * (hij.x + hji.x), (sub_id == j) ? 0.0f : 0.5f * (hij.y - hji.y)));\n"
        "                AL[ro + j] = cdf_from_f2(v_in[sub_id * w + j]);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool pol_done = !(need_fb && gw_ok);\n"
        "        for (uint dp = 0u; dp < 64u; dp++) {\n"
        "            if (simd_all(pol_done)) break;\n"
        "            bool run = need_fb && gw_ok && !pol_done;\n"
        "            cm_cmat_mul_df2_sub(run, w, sub_id, str, AL, T2, T1);\n"
        "            if (run && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float4 s = float4(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s = cdf_add(s, cdf_mul_conj_b(T1[ro + k], AL[j * str + k]));\n"
        "                    float4 z = (sub_id == j) ? float4(e_re, 0.0f, eta, 0.0f) : float4(0.0f);\n"
        "                    EP[ro + j] = cdf_sub(cdf_sub(z, ES[ro + j]), s);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            bool iok = cm_cmat_inv_df2_sub(run, w, sgw, sub_id, base, str, EP, T1, piv, meta);\n"
        "            if (run && !iok) { pol_done = true; run = false; }\n"
        "            float dmx = 0.0f;\n"
        "            if (run && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float4 df = cdf_sub(T1[ro + j], T2[ro + j]);\n"
        "                    float d0 = cm_safe_hypot(df.x, df.z);\n"
        "                    if (d0 > dmx) dmx = d0;\n"
        "                    T2[ro + j] = cdf_add(T2[ro + j], T1[ro + j]) * 0.5f;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (run && sub_max_f(dmx, sgw) <= tol) pol_done = true;\n"
        "        }\n"
        "    }\n"
        "    return ok;\n"
        "}\n"
        "\n"
        "// Stage 1 (High-occupancy 3-matrix FP32 Sancho-Rubio + Dyson polish)\n"
        "static inline void negf_sr_fp32_body(\n"
        "    bool valid, uint e_idx, uint e_loc, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float2 *AL, threadgroup float2 *BE, threadgroup float2 *S,\n"
        "    threadgroup uint *piv,\n"
        "    device const float *energies, device const float2 *h0_l,\n"
        "    device const float2 *v_l, device const float2 *h0_r,\n"
        "    device const float2 *v_r, device float2 *gam_scratch,\n"
        "    device uint *fb_flags, device CmStat *st, constant CmNegfP &np) {\n"
        "    uint w = np.n_ch, ww = w * w;\n"
        "    float e_re = valid ? energies[e_idx] : 0.0f;\n"
        "    uint it_l = 0u, it_r = 0u;\n"
        "    bool fb_l = false, fb_r = false;\n"
        "    bool ok = cm_sancho_rubio_fp32_sub(valid, w, sgw, sub_id, base, str, e_re, np.eta,\n"
        "                                       np.max_sr_iters, np.sr_tol, h0_l, v_l,\n"
        "                                       AL, BE, S, piv, it_l, fb_l);\n"
        "    device float2 *g_sig_l = gam_scratch + (e_loc * 4u + 0u) * ww;\n"
        "    device float2 *g_gam_l = gam_scratch + (e_loc * 4u + 1u) * ww;\n"
        "    device float2 *g_sig_r = gam_scratch + (e_loc * 4u + 2u) * ww;\n"
        "    device float2 *g_gam_r = gam_scratch + (e_loc * 4u + 3u) * ww;\n"
        "    // AL holds Sigma_L = V_L * g_L * V_L^dag from Dyson check/polish!\n"
        "    if (ok && !fb_l && sub_id < w) {\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 sij = AL[sub_id * str + j], sji = AL[j * str + sub_id];\n"
        "            g_sig_l[sub_id * w + j] = sij;\n"
        "            g_gam_l[sub_id * w + j] = float2(-(sij.y + sji.y), sij.x - sji.x);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((np.mask & 8u) != 0u) {\n"
        "        it_r = it_l; fb_r = fb_l;\n"
        "        if (ok && !fb_l && sub_id < w) {\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                g_sig_r[sub_id * w + j] = g_sig_l[sub_id * w + j];\n"
        "                g_gam_r[sub_id * w + j] = g_gam_l[sub_id * w + j];\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        bool ok_r = cm_sancho_rubio_fp32_sub(valid && !fb_l, w, sgw, sub_id, base, str, e_re, np.eta,\n"
        "                                             np.max_sr_iters, np.sr_tol, h0_r, v_r,\n"
        "                                             AL, BE, S, piv, it_r, fb_r);\n"
        "        if (ok_r && !fb_r && sub_id < w) {\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 sij = AL[sub_id * str + j], sji = AL[j * str + sub_id];\n"
        "                g_sig_r[sub_id * w + j] = sij;\n"
        "                g_gam_r[sub_id * w + j] = float2(-(sij.y + sji.y), sij.x - sji.x);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (valid && sub_id == 0u) {\n"
        "        bool need_fb = fb_l || fb_r;\n"
        "        fb_flags[e_loc] = need_fb ? 1u : 0u;\n"
        "        if (need_fb) atomic_fetch_add_explicit(&st->counts[2], 1u, memory_order_relaxed);\n"
        "        else cm_atomic_max_u(&st->max_iters, it_l > it_r ? it_l : it_r);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stage 2 (Rare 48-bit df2 + warm-start Dyson fallback): ONLY runs on flagged energies!\n"
        "static inline void negf_sr_fb_body(\n"
        "    bool active, uint e_idx, uint e_loc, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float4 *D0, threadgroup float4 *D1,\n"
        "    threadgroup float4 *D2, threadgroup float4 *D3,\n"
        "    threadgroup float4 *D4, threadgroup float4 *D5,\n"
        "    threadgroup uint *piv, threadgroup uint *meta,\n"
        "    device const float *energies, device const float2 *h0_l,\n"
        "    device const float2 *v_l, device const float2 *h0_r,\n"
        "    device const float2 *v_r, device float2 *gam_scratch,\n"
        "    device CmStat *st, constant CmNegfP &np) {\n"
        "    threadgroup float2 *M0 = (threadgroup float2 *)D0;\n"
        "    threadgroup float2 *M2 = (threadgroup float2 *)D2;\n"
        "    threadgroup float2 *M4 = (threadgroup float2 *)D4;\n"
        "    threadgroup float2 *M5 = (threadgroup float2 *)D5;\n"
        "    uint w = np.n_ch, ww = w * w;\n"
        "    float e_re = active ? energies[e_idx] : 0.0f;\n"
        "    uint it_l = 0u, it_r = 0u;\n"
        "    bool ok = cm_sancho_rubio_df2_sub(active, w, sgw, sub_id, base, str, e_re, np.eta,\n"
        "                                      np.max_sr_iters, np.sr_tol, h0_l, v_l,\n"
        "                                      D0, D1, D2, D3, D4, D5, piv, meta, it_l);\n"
        "    if (active && !ok && sub_id == 0u) cm_mark_status(st, CM_ST_RANGE);\n"
        "    float2 gs_row[16];\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) gs_row[j] = cdf_to_f2(D5[ro + j]);\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) { M5[ro + j] = gs_row[j]; M2[ro + j] = v_l[sub_id * w + j]; }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    cm_cmat_mul_sub(ok, w, sub_id, str, M2, M5, M4);\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 s = float2(0.0f);\n"
        "            for (uint k = 0u; k < w; k++) s += cm_cmul_conj_b(M4[ro + k], M2[j * str + k]);\n"
        "            M0[ro + j] = s;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float2 *g_sig_l = gam_scratch + (e_loc * 4u + 0u) * ww;\n"
        "    device float2 *g_gam_l = gam_scratch + (e_loc * 4u + 1u) * ww;\n"
        "    device float2 *g_sig_r = gam_scratch + (e_loc * 4u + 2u) * ww;\n"
        "    device float2 *g_gam_r = gam_scratch + (e_loc * 4u + 3u) * ww;\n"
        "    if (ok && sub_id < w) {\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 sij = M0[sub_id * str + j], sji = M0[j * str + sub_id];\n"
        "            g_sig_l[sub_id * w + j] = sij;\n"
        "            g_gam_l[sub_id * w + j] = float2(-(sij.y + sji.y), sij.x - sji.x);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((np.mask & 8u) != 0u) {\n"
        "        it_r = it_l;\n"
        "        if (ok && sub_id < w) {\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                g_sig_r[sub_id * w + j] = g_sig_l[sub_id * w + j];\n"
        "                g_gam_r[sub_id * w + j] = g_gam_l[sub_id * w + j];\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        bool ok_r = cm_sancho_rubio_df2_sub(ok, w, sgw, sub_id, base, str, e_re, np.eta,\n"
        "                                            np.max_sr_iters, np.sr_tol, h0_r, v_r,\n"
        "                                            D0, D1, D2, D3, D4, D5, piv, meta, it_r);\n"
        "        if (ok && !ok_r) { ok = false; if (sub_id == 0u) cm_mark_status(st, CM_ST_RANGE); }\n"
        "        if (ok && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) gs_row[j] = cdf_to_f2(D5[ro + j]);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ok && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) { M5[ro + j] = gs_row[j]; M2[ro + j] = v_r[sub_id * w + j]; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cm_cmat_mul_sub(ok, w, sub_id, str, M2, M5, M4);\n"
        "        if (ok && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 s = float2(0.0f);\n"
        "                for (uint k = 0u; k < w; k++) s += cm_cmul_conj_b(M4[ro + k], M2[j * str + k]);\n"
        "                M0[ro + j] = s;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ok && sub_id < w) {\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 sij = M0[sub_id * str + j], sji = M0[j * str + sub_id];\n"
        "                g_sig_r[sub_id * w + j] = sij;\n"
        "                g_gam_r[sub_id * w + j] = float2(-(sij.y + sji.y), sij.x - sji.x);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (ok && sub_id == 0u) cm_atomic_max_u(&st->max_iters, it_l > it_r ? it_l : it_r);\n"
        "}\n"
        "\n"
        "// Stage 3 (High-occupancy 2-matrix FP32 RGF forward/backward sweep): 8.7 KiB/TG for W<=16!\n"
        "static inline void negf_rgf_body(\n"
        "    bool valid, uint e_idx, uint e_loc, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float2 *G0, threadgroup float2 *G1, threadgroup uint *piv,\n"
        "    device const float *energies, device const float2 *h_dev,\n"
        "    device const float2 *v_dev, device const float *dis,\n"
        "    device float2 *gl_scratch, device const float2 *gam_scratch,\n"
        "    device float *trans_out, device float *ldos_out, device float *refl_out,\n"
        "    device CmStat *st, constant CmNegfP &np) {\n"
        "    uint w = np.n_ch, nl = np.n_layers, ww = w * w;\n"
        "    float e_re = valid ? energies[e_idx] : 0.0f;\n"
        "    bool ok = valid;\n"
        "    device const float2 *g_sig_l = gam_scratch + (e_loc * 4u + 0u) * ww;\n"
        "    device const float2 *g_gam_l = gam_scratch + (e_loc * 4u + 1u) * ww;\n"
        "    device const float2 *g_sig_r = gam_scratch + (e_loc * 4u + 2u) * ww;\n"
        "    device const float2 *g_gam_r = gam_scratch + (e_loc * 4u + 3u) * ww;\n"
        "    bool need_ldos = ((np.mask & 2u) != 0u);\n"
        "    bool need_refl = ((np.mask & 4u) != 0u);\n"
        "    bool save_gl = need_ldos || need_refl;\n"
        "    device float2 *gl_base = gl_scratch + e_loc * nl * ww;\n"
        "    for (uint l = 0u; l < nl; l++) {\n"
        "        float2 u_row[16];\n"
        "        if (ok && sub_id < w) {\n"
        "            uint hbase = l * ww;\n"
        "            for (uint j = 0u; j < w; j++) {\n"
        "                float2 hij = h_dev[hbase + sub_id * w + j];\n"
        "                float2 hji = h_dev[hbase + j * w + sub_id];\n"
        "                float hr = 0.5f * (hij.x + hji.x);\n"
        "                float hi = (sub_id == j) ? 0.0f : 0.5f * (hij.y - hji.y);\n"
        "                if (sub_id == j && (np.mask & 1u) != 0u) hr += dis[(e_idx * nl + l) * w + sub_id];\n"
        "                float2 m = ((sub_id == j) ? float2(e_re, np.eta) : float2(0.0f)) - float2(hr, hi);\n"
        "                if (l == 0u) m -= g_sig_l[sub_id * w + j];\n"
        "                if (l + 1u == nl) m -= g_sig_r[sub_id * w + j];\n"
        "                u_row[j] = m;\n"
        "            }\n"
        "            if (l > 0u) {\n"
        "                uint vbase = (l - 1u) * ww;\n"
        "                float2 t_row[16];\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul_conj_a(v_dev[vbase + k * w + sub_id], G0[k * str + j]);\n"
        "                    t_row[j] = s;\n"
        "                }\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul(t_row[k], v_dev[vbase + k * w + j]);\n"
        "                    u_row[j] -= s;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ok && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) G0[ro + j] = u_row[j];\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool inv_ok = cm_cmat_inv_inplace_sub(ok, w, sgw, sub_id, base, str, G0, piv);\n"
        "        if (ok && !inv_ok) { ok = false; if (sub_id == 0u) cm_mark_status(st, CM_ST_RANGE); }\n"
        "        if (ok && save_gl && sub_id < w) {\n"
        "            uint ro = sub_id * str;\n"
        "            for (uint j = 0u; j < w; j++) gl_base[l * ww + sub_id * w + j] = G0[ro + j];\n"
        "        }\n"
        "        if (l == 0u) {\n"
        "            if (ok && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) G1[ro + j] = G0[ro + j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        } else {\n"
        "            if (ok && sub_id < w) {\n"
        "                uint vbase = (l - 1u) * ww;\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul_conj_a(v_dev[vbase + k * w + sub_id], G1[k * str + j]);\n"
        "                    u_row[j] = s;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ok && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) G1[ro + j] = u_row[j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ok && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul(G0[ro + k], G1[k * str + j]);\n"
        "                    u_row[j] = s;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ok && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) G1[ro + j] = u_row[j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    // T(E) = Re Tr(Gam_R * G_{N-1,0} * Gam_L * G_{N-1,0}^dag), G1 holds G_{N-1,0}\n"
        "    float tr_row = 0.0f;\n"
        "    if (ok && sub_id < w) {\n"
        "        uint ro = sub_id * str;\n"
        "        float2 t_row[16];\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 s = float2(0.0f);\n"
        "            for (uint k = 0u; k < w; k++) s += cm_cmul(g_gam_r[sub_id * w + k], G1[k * str + j]);\n"
        "            t_row[j] = s;\n"
        "        }\n"
        "        for (uint j = 0u; j < w; j++) {\n"
        "            float2 a = float2(0.0f);\n"
        "            for (uint k = 0u; k < w; k++) a += cm_cmul(t_row[k], g_gam_l[k * w + j]);\n"
        "            float2 b = G1[ro + j];\n"
        "            tr_row += a.x * b.x + a.y * b.y;\n"
        "        }\n"
        "    }\n"
        "    float tr_tot = sub_sum_f(tr_row, sgw);\n"
        "    if (ok && sub_id == 0u) {\n"
        "        if (!isfinite(tr_tot)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        trans_out[e_idx] = tr_tot;\n"
        "        if (np.want_stats != 0u) cm_atomic_add_f(&st->total_u, tr_tot);\n"
        "    }\n"
        "    if (save_gl) {\n"
        "        float ldos_acc = 0.0f;\n"
        "        if (need_ldos) {\n"
        "            float imd = (ok && sub_id < w) ? G0[sub_id * str + sub_id].y : 0.0f;\n"
        "            float im_tr = sub_sum_f(imd, sgw);\n"
        "            float ld = -im_tr / CM_PI;\n"
        "            if (ok && sub_id == 0u) {\n"
        "                if (!isfinite(ld)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "                ldos_out[e_idx * nl + (nl - 1u)] = ld;\n"
        "                ldos_acc += ld;\n"
        "            }\n"
        "        }\n"
        "        for (int ll = int(nl) - 2; ll >= 0; ll--) {\n"
        "            uint l = uint(ll);\n"
        "            if (ok && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) G1[ro + j] = gl_base[l * ww + sub_id * w + j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float2 u_row[16];\n"
        "            if (ok && sub_id < w) {\n"
        "                uint ro = sub_id * str, vbase = l * ww;\n"
        "                float2 t_row[16];\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul(G1[ro + k], v_dev[vbase + k * w + j]);\n"
        "                    t_row[j] = s;\n"
        "                }\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul(t_row[k], G0[k * str + j]);\n"
        "                    u_row[j] = s;\n"
        "                }\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul_conj_b(u_row[k], v_dev[vbase + j * w + k]);\n"
        "                    t_row[j] = s;\n"
        "                }\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = G1[ro + j];\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul(t_row[k], G1[k * str + j]);\n"
        "                    u_row[j] = s;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ok && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                for (uint j = 0u; j < w; j++) G0[ro + j] = u_row[j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (need_ldos) {\n"
        "                float imd = (ok && sub_id < w) ? G0[sub_id * str + sub_id].y : 0.0f;\n"
        "                float im_tr = sub_sum_f(imd, sgw);\n"
        "                float ld = -im_tr / CM_PI;\n"
        "                if (ok && sub_id == 0u) {\n"
        "                    if (!isfinite(ld)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "                    ldos_out[e_idx * nl + l] = ld;\n"
        "                    ldos_acc += ld;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (need_ldos && ok && sub_id == 0u && np.want_stats != 0u) cm_atomic_add_f(&st->aux_u, ldos_acc);\n"
        "        if (need_refl) {\n"
        "            float im_d = 0.0f, qr = 0.0f;\n"
        "            if (ok && sub_id < w) {\n"
        "                uint ro = sub_id * str;\n"
        "                float2 t_row[16];\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 s = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) s += cm_cmul(g_gam_l[sub_id * w + k], G0[k * str + j]);\n"
        "                    t_row[j] = s;\n"
        "                }\n"
        "                im_d = t_row[sub_id].y;\n"
        "                for (uint j = 0u; j < w; j++) {\n"
        "                    float2 a = float2(0.0f);\n"
        "                    for (uint k = 0u; k < w; k++) a += cm_cmul(t_row[k], g_gam_l[k * w + j]);\n"
        "                    float2 b = G0[ro + j];\n"
        "                    qr += a.x * b.x + a.y * b.y;\n"
        "                }\n"
        "            }\n"
        "            float im_tr = sub_sum_f(im_d, sgw);\n"
        "            float q_tr = sub_sum_f(qr, sgw);\n"
        "            if (ok && sub_id == 0u) {\n"
        "                float rv = float(w) + 2.0f * im_tr + q_tr;\n"
        "                if (!isfinite(rv)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "                refl_out[e_idx] = rv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_negf_sr_sg8(\n"
        "    device const float *energies [[buffer(0)]],\n"
        "    device const float2 *h0_l [[buffer(1)]],\n"
        "    device const float2 *v_l [[buffer(2)]],\n"
        "    device const float2 *h0_r [[buffer(3)]],\n"
        "    device const float2 *v_r [[buffer(4)]],\n"
        "    device float2 *gam_scratch [[buffer(5)]],\n"
        "    device uint *fb_flags [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmNegfP &np [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0u);\n"
        "    if (skip != 0u) return;\n"
        "    uint slot = tid >> 3u, sub_id = tid & 7u, base = slot << 3u;\n"
        "    uint e_loc = tgid * 4u + slot;\n"
        "    uint e_idx = np.e0 + e_loc;\n"
        "    bool valid = (e_idx < np.e1);\n"
        "    threadgroup float2 AL[4][8 * 9], BE[4][8 * 9], S[4][8 * 9];\n"
        "    threadgroup uint piv[4][8];\n"
        "    negf_sr_fp32_body(valid, valid ? e_idx : np.e0, valid ? e_loc : 0u, 8u, sub_id, base, 9u,\n"
        "                      AL[slot], BE[slot], S[slot], piv[slot],\n"
        "                      energies, h0_l, v_l, h0_r, v_r, gam_scratch, fb_flags, st, np);\n"
        "}\n"
        "\n"
        "kernel void k_negf_sr_sg16(\n"
        "    device const float *energies [[buffer(0)]],\n"
        "    device const float2 *h0_l [[buffer(1)]],\n"
        "    device const float2 *v_l [[buffer(2)]],\n"
        "    device const float2 *h0_r [[buffer(3)]],\n"
        "    device const float2 *v_r [[buffer(4)]],\n"
        "    device float2 *gam_scratch [[buffer(5)]],\n"
        "    device uint *fb_flags [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmNegfP &np [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0u);\n"
        "    if (skip != 0u) return;\n"
        "    uint slot = tid >> 4u, sub_id = tid & 15u, base = slot << 4u;\n"
        "    uint e_loc = tgid * 2u + slot;\n"
        "    uint e_idx = np.e0 + e_loc;\n"
        "    bool valid = (e_idx < np.e1);\n"
        "    threadgroup float2 AL[2][16 * 17], BE[2][16 * 17], S[2][16 * 17];\n"
        "    threadgroup uint piv[2][16];\n"
        "    negf_sr_fp32_body(valid, valid ? e_idx : np.e0, valid ? e_loc : 0u, 16u, sub_id, base, 17u,\n"
        "                      AL[slot], BE[slot], S[slot], piv[slot],\n"
        "                      energies, h0_l, v_l, h0_r, v_r, gam_scratch, fb_flags, st, np);\n"
        "}\n"
        "\n"
        "kernel void k_negf_fb_sg8(\n"
        "    device const float *energies [[buffer(0)]],\n"
        "    device const float2 *h0_l [[buffer(1)]],\n"
        "    device const float2 *v_l [[buffer(2)]],\n"
        "    device const float2 *h0_r [[buffer(3)]],\n"
        "    device const float2 *v_r [[buffer(4)]],\n"
        "    device float2 *gam_scratch [[buffer(5)]],\n"
        "    device const uint *fb_flags [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmNegfP &np [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0u);\n"
        "    uint n_fb = simd_broadcast(atomic_load_explicit(&st->counts[2], memory_order_relaxed), 0u);\n"
        "    if (skip != 0u || n_fb == 0u) return;\n"
        "    uint slot = tid >> 3u, sub_id = tid & 7u, base = slot << 3u;\n"
        "    uint e_loc = tgid * 4u + slot;\n"
        "    uint e_idx = np.e0 + e_loc;\n"
        "    bool active = (e_idx < np.e1) && (fb_flags[e_loc] != 0u);\n"
        "    if (simd_all(!active)) return;\n"
        "    threadgroup float4 D0[4][8 * 9], D1[4][8 * 9], D2[4][8 * 9];\n"
        "    threadgroup float4 D3[4][8 * 9], D4[4][8 * 9], D5[4][8 * 9];\n"
        "    threadgroup uint piv[4][8], meta[4][2];\n"
        "    negf_sr_fb_body(active, active ? e_idx : np.e0, active ? e_loc : 0u, 8u, sub_id, base, 9u,\n"
        "                    D0[slot], D1[slot], D2[slot], D3[slot], D4[slot], D5[slot],\n"
        "                    piv[slot], meta[slot], energies, h0_l, v_l, h0_r, v_r,\n"
        "                    gam_scratch, st, np);\n"
        "}\n"
        "\n"
        "kernel void k_negf_fb_sg16(\n"
        "    device const float *energies [[buffer(0)]],\n"
        "    device const float2 *h0_l [[buffer(1)]],\n"
        "    device const float2 *v_l [[buffer(2)]],\n"
        "    device const float2 *h0_r [[buffer(3)]],\n"
        "    device const float2 *v_r [[buffer(4)]],\n"
        "    device float2 *gam_scratch [[buffer(5)]],\n"
        "    device const uint *fb_flags [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmNegfP &np [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0u);\n"
        "    uint n_fb = simd_broadcast(atomic_load_explicit(&st->counts[2], memory_order_relaxed), 0u);\n"
        "    if (skip != 0u || n_fb == 0u) return;\n"
        "    uint sub_id = tid & 15u, base = tid & ~15u;\n"
        "    uint e_loc = tgid;\n"
        "    uint e_idx = np.e0 + e_loc;\n"
        "    bool active = (e_idx < np.e1) && (fb_flags[e_loc] != 0u) && (tid < 16u);\n"
        "    if (simd_all(!active)) return;\n"
        "    threadgroup float4 D0[16 * 17], D1[16 * 17], D2[16 * 17];\n"
        "    threadgroup float4 D3[16 * 17], D4[16 * 17], D5[16 * 17];\n"
        "    threadgroup uint piv[16], meta[2];\n"
        "    negf_sr_fb_body(active, active ? e_idx : np.e0, active ? e_loc : 0u, 16u, sub_id, base, 17u,\n"
        "                    D0, D1, D2, D3, D4, D5, piv, meta,\n"
        "                    energies, h0_l, v_l, h0_r, v_r, gam_scratch, st, np);\n"
        "}\n"
        "\n"
        "kernel void k_negf_rgf_sg8(\n"
        "    device const float *energies [[buffer(0)]],\n"
        "    device const float2 *h_dev [[buffer(1)]],\n"
        "    device const float2 *v_dev [[buffer(2)]],\n"
        "    device const float *dis [[buffer(3)]],\n"
        "    device float2 *gl_scratch [[buffer(4)]],\n"
        "    device const float2 *gam_scratch [[buffer(5)]],\n"
        "    device float *trans_out [[buffer(6)]],\n"
        "    device float *ldos_out [[buffer(7)]],\n"
        "    device float *refl_out [[buffer(8)]],\n"
        "    device CmStat *st [[buffer(9)]],\n"
        "    constant CmNegfP &np [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0u);\n"
        "    if (skip != 0u) return;\n"
        "    uint slot = tid >> 3u, sub_id = tid & 7u, base = slot << 3u;\n"
        "    uint e_loc = tgid * 4u + slot;\n"
        "    uint e_idx = np.e0 + e_loc;\n"
        "    bool valid = (e_idx < np.e1);\n"
        "    threadgroup float2 G0[4][8 * 9], G1[4][8 * 9];\n"
        "    threadgroup uint piv[4][8];\n"
        "    negf_rgf_body(valid, valid ? e_idx : np.e0, valid ? e_loc : 0u, 8u, sub_id, base, 9u,\n"
        "                  G0[slot], G1[slot], piv[slot], energies, h_dev, v_dev, dis,\n"
        "                  gl_scratch, gam_scratch, trans_out, ldos_out, refl_out, st, np);\n"
        "}\n"
        "\n"
        "kernel void k_negf_rgf_sg16(\n"
        "    device const float *energies [[buffer(0)]],\n"
        "    device const float2 *h_dev [[buffer(1)]],\n"
        "    device const float2 *v_dev [[buffer(2)]],\n"
        "    device const float *dis [[buffer(3)]],\n"
        "    device float2 *gl_scratch [[buffer(4)]],\n"
        "    device const float2 *gam_scratch [[buffer(5)]],\n"
        "    device float *trans_out [[buffer(6)]],\n"
        "    device float *ldos_out [[buffer(7)]],\n"
        "    device float *refl_out [[buffer(8)]],\n"
        "    device CmStat *st [[buffer(9)]],\n"
        "    constant CmNegfP &np [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0u);\n"
        "    if (skip != 0u) return;\n"
        "    uint slot = tid >> 4u, sub_id = tid & 15u, base = slot << 4u;\n"
        "    uint e_loc = tgid * 2u + slot;\n"
        "    uint e_idx = np.e0 + e_loc;\n"
        "    bool valid = (e_idx < np.e1);\n"
        "    threadgroup float2 G0[2][16 * 17], G1[2][16 * 17];\n"
        "    threadgroup uint piv[2][16];\n"
        "    negf_rgf_body(valid, valid ? e_idx : np.e0, valid ? e_loc : 0u, 16u, sub_id, base, 17u,\n"
        "                  G0[slot], G1[slot], piv[slot], energies, h_dev, v_dev, dis,\n"
        "                  gl_scratch, gam_scratch, trans_out, ldos_out, refl_out, st, np);\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 5 (Phonon) & Pillar 6 (BdG Superconductivity)
// ---------------------------------------------------------------------------

static NSString *condmat_msl_part4(void)
{
    static const char s[] =
        "\n"
        "// Pillar 5: Phonon validation + ASR/mass prep + Hermitian diag + Bose-Einstein\n"
        "kernel void k_phonon_prep(\n"
        "    device const float *qpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float *fc [[buffer(2)]],\n"
        "    device const float *masses [[buffer(3)]],\n"
        "    device const float *temps [[buffer(4)]],\n"
        "    device float *inv_smass [[buffer(5)]],\n"
        "    device float *asr_shift [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmPhononP &pp [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint nq = pp.q1 - pp.q0;\n"
        "    uint nm = pp.n_modes, mm = nm * nm;\n"
        "    uint bad_nf = 0u, bad_rg = 0u;\n"
        "    for (uint i = tid; i < nq * 3u; i += 256u) {\n"
        "        if (!isfinite(qpts[pp.q0 * 3u + i])) bad_nf = 1u;\n"
        "    }\n"
        "    for (uint i = tid; i < pp.n_rvecs * 3u; i += 256u) {\n"
        "        if (!isfinite(rvecs[i])) bad_nf = 1u;\n"
        "    }\n"
        "    for (uint i = tid; i < pp.n_rvecs * mm; i += 256u) {\n"
        "        if (!isfinite(fc[i])) bad_nf = 1u;\n"
        "    }\n"
        "    for (uint a = tid; a < pp.n_atoms; a += 256u) {\n"
        "        float ma = masses[a];\n"
        "        if (!isfinite(ma)) bad_nf = 1u;\n"
        "        else if (!cm_pos_f32(ma) || !cm_pos_f32(sqrt(ma))) bad_rg = 1u;\n"
        "        else {\n"
        "            float ism = 1.0f / sqrt(ma);\n"
        "            for (uint d0 = 0u; d0 < pp.dof; d0++) inv_smass[a * pp.dof + d0] = ism;\n"
        "        }\n"
        "    }\n"
        "    if ((pp.mask & 2u) != 0u) {\n"
        "        for (uint t = tid; t < pp.n_temps; t += 256u) {\n"
        "            float tk = temps[t];\n"
        "            if (!isfinite(tk)) bad_nf = 1u;\n"
        "            else if (!cm_pos_f32(tk) || !cm_prod_pos_f32(pp.k_b, tk) ||\n"
        "                     !isfinite(pp.hbar / (pp.k_b * tk))) bad_rg = 1u;\n"
        "        }\n"
        "    }\n"
        "    if (bad_nf != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    if (bad_rg != 0u) cm_mark_status(st, CM_ST_RANGE);\n"
        "    // Build static q=0 dynamical matrix phi_q0 = sum_R fc(R) - ASR [nm * nm]\n"
        "    for (uint idx = tid; idx < mm; idx += 256u) {\n"
        "        float2 acc = float2(0.0f);\n"
        "        for (uint r = 0u; r < pp.n_rvecs; r++) acc = df2_add_f(acc, fc[r * mm + idx]);\n"
        "        asr_shift[idx] = acc.x + acc.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (pp.enforce_asr != 0u && tid < pp.n_atoms) {\n"
        "        uint a = tid;\n"
        "        float sblk[9];\n"
        "        for (uint z = 0u; z < 9u; z++) sblk[z] = 0.0f;\n"
        "        for (uint b = 0u; b < pp.n_atoms; b++) {\n"
        "            for (uint d1 = 0u; d1 < pp.dof; d1++) {\n"
        "                uint row = a * pp.dof + d1;\n"
        "                for (uint d2 = 0u; d2 < pp.dof; d2++) {\n"
        "                    uint col = b * pp.dof + d2;\n"
        "                    sblk[d1 * pp.dof + d2] += asr_shift[row * nm + col];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        for (uint d1 = 0u; d1 < pp.dof; d1++) {\n"
        "            for (uint d2 = 0u; d2 < pp.dof; d2++) {\n"
        "                float v = 0.5f * (sblk[d1 * pp.dof + d2] + sblk[d2 * pp.dof + d1]);\n"
        "                asr_shift[(a * pp.dof + d1) * nm + (a * pp.dof + d2)] -= v;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void phonon_solve_body(\n"
        "    bool valid, uint q_idx, uint sgw, uint sub_id, uint base, uint str,\n"
        "    threadgroup float2 *A, threadgroup float2 *Q,\n"
        "    threadgroup float *d, threadgroup float *e,\n"
        "    threadgroup float *betas, threadgroup float *gc, threadgroup float *gs,\n"
        "    threadgroup uint *meta,\n"
        "    threadgroup float2 *sub_d, threadgroup float2 *tv, threadgroup float2 *tw,\n"
        "    device const float *qpts, device const float *rvecs,\n"
        "    device const float *fc, device const float *inv_smass,\n"
        "    device const float *asr_shift, device float *omega_out,\n"
        "    device float2 *pol_out, device CmStat *st, constant CmPhononP &pp) {\n"
        "    uint nm = pp.n_modes, nr = pp.n_rvecs, mm = nm * nm;\n"
        "    float qx = valid ? qpts[q_idx * 3u + 0u] : 0.0f;\n"
        "    float qy = valid ? qpts[q_idx * 3u + 1u] : 0.0f;\n"
        "    float qz = valid ? qpts[q_idx * 3u + 2u] : 0.0f;\n"
        "    if (valid && sub_id < nm) {\n"
        "        uint ro = sub_id * str;\n"
        "        for (uint j = 0u; j < nm; j++) A[ro + j] = float2(asr_shift[sub_id * nm + j], 0.0f);\n"
        "        for (uint r = 0u; r < nr; r++) {\n"
        "            float ang = qx * rvecs[r * 3u] + qy * rvecs[r * 3u + 1u] + qz * rvecs[r * 3u + 2u];\n"
        "            float sh = sin(0.5f * ang);\n"
        "            float2 dph = float2(-2.0f * sh * sh, sin(ang));\n"
        "            uint foff = r * mm + sub_id * nm;\n"
        "            for (uint j = 0u; j < nm; j++) A[ro + j] += fc[foff + j] * dph;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float rscale = 0.0f;\n"
        "    if (valid && sub_id < nm) {\n"
        "        float wi = inv_smass[sub_id];\n"
        "        uint ro = sub_id * str;\n"
        "        A[ro + sub_id] = float2(A[ro + sub_id].x * wi * wi, 0.0f);\n"
        "        float av = fabs(A[ro + sub_id].x);\n"
        "        if (av > rscale) rscale = av;\n"
        "        for (uint j = sub_id + 1u; j < nm; j++) {\n"
        "            float wij = wi * inv_smass[j];\n"
        "            float2 hij = A[ro + j], hji = A[j * str + sub_id];\n"
        "            float2 sym = float2(wij * (0.5f * hij.x + 0.5f * hji.x), wij * (0.5f * hij.y - 0.5f * hji.y));\n"
        "            A[ro + j] = sym;\n"
        "            A[j * str + sub_id] = float2(sym.x, -sym.y);\n"
        "            float mg = fabs(sym.x) + fabs(sym.y);\n"
        "            if (mg > rscale) rscale = mg;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float dscale = sub_max_f(rscale, sgw);\n"
        "    bool want_q = ((pp.mask & 1u) != 0u);\n"
        "    cm_herm_eig_sub(valid, nm, sgw, sub_id, base, str, A, Q, d, e, betas, gc, gs,\n"
        "                    meta, sub_d, tv, tw, want_q);\n"
        "    float zero_thr = 1e-7f * (dscale > 1.0f ? dscale : 1.0f);\n"
        "    if (valid && sub_id < nm) {\n"
        "        float lam = d[sub_id];\n"
        "        float wv = 0.0f;\n"
        "        if (fabs(lam) <= zero_thr) wv = 0.0f;\n"
        "        else if (lam > 0.0f) wv = sqrt(lam);\n"
        "        else {\n"
        "            wv = -sqrt(-lam);\n"
        "            atomic_fetch_add_explicit(&st->counts[0], 1u, memory_order_relaxed);\n"
        "        }\n"
        "        if (!isfinite(wv)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        omega_out[q_idx * nm + sub_id] = wv;\n"
        "        if (want_q) {\n"
        "            uint poff = q_idx * mm + sub_id * nm;\n"
        "            for (uint c0 = 0u; c0 < nm; c0++) pol_out[poff + c0] = Q[c0 * str + sub_id];\n"
        "        }\n"
        "    }\n"
        "    if (pp.want_stats != 0u) {\n"
        "        float w_act = (valid && sub_id < nm) ? omega_out[q_idx * nm + sub_id] : 0.0f;\n"
        "        float q_sum = sub_sum_f(w_act, sgw);\n"
        "        float q_max = sub_max_f((valid && sub_id < nm) ? w_act : -INFINITY, sgw);\n"
        "        if (valid && sub_id == 0u) {\n"
        "            cm_atomic_add_f(&st->total_u, q_sum);\n"
        "            cm_atomic_max_f(&st->aux_u, q_max);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_phonon_sg8(\n"
        "    device const float *qpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float *fc [[buffer(2)]],\n"
        "    device const float *inv_smass [[buffer(3)]],\n"
        "    device const float *asr_shift [[buffer(4)]],\n"
        "    device float *omega_out [[buffer(5)]],\n"
        "    device float2 *pol_out [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmPhononP &pp [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 3u, sub_id = tid & 7u, base = (tid & 31u) & ~7u;\n"
        "    uint q_idx = pp.q0 + tgid * 8u + slot;\n"
        "    bool valid = (q_idx < pp.q1);\n"
        "    threadgroup float2 A[8][8 * 9], Q[8][8 * 9];\n"
        "    threadgroup float d[8][8], e[8][8], betas[8][8], gc[8][8], gs[8][8];\n"
        "    threadgroup uint meta[8][2];\n"
        "    threadgroup float2 sub_d[8][8], tv[8][8], tw[8][8];\n"
        "    phonon_solve_body(valid, valid ? q_idx : pp.q0, 8u, sub_id, base, 9u, A[slot], Q[slot],\n"
        "                      d[slot], e[slot], betas[slot], gc[slot], gs[slot],\n"
        "                      meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                      qpts, rvecs, fc, inv_smass, asr_shift, omega_out, pol_out, st, pp);\n"
        "}\n"
        "\n"
        "kernel void k_phonon_sg16(\n"
        "    device const float *qpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float *fc [[buffer(2)]],\n"
        "    device const float *inv_smass [[buffer(3)]],\n"
        "    device const float *asr_shift [[buffer(4)]],\n"
        "    device float *omega_out [[buffer(5)]],\n"
        "    device float2 *pol_out [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmPhononP &pp [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 4u, sub_id = tid & 15u, base = (tid & 31u) & ~15u;\n"
        "    uint q_idx = pp.q0 + tgid * 4u + slot;\n"
        "    bool valid = (q_idx < pp.q1);\n"
        "    threadgroup float2 A[4][16 * 17], Q[4][16 * 17];\n"
        "    threadgroup float d[4][16], e[4][16], betas[4][16], gc[4][16], gs[4][16];\n"
        "    threadgroup uint meta[4][2];\n"
        "    threadgroup float2 sub_d[4][16], tv[4][16], tw[4][16];\n"
        "    phonon_solve_body(valid, valid ? q_idx : pp.q0, 16u, sub_id, base, 17u, A[slot], Q[slot],\n"
        "                      d[slot], e[slot], betas[slot], gc[slot], gs[slot],\n"
        "                      meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                      qpts, rvecs, fc, inv_smass, asr_shift, omega_out, pol_out, st, pp);\n"
        "}\n"
        "\n"
        "kernel void k_phonon_sg32(\n"
        "    device const float *qpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float *fc [[buffer(2)]],\n"
        "    device const float *inv_smass [[buffer(3)]],\n"
        "    device const float *asr_shift [[buffer(4)]],\n"
        "    device float *omega_out [[buffer(5)]],\n"
        "    device float2 *pol_out [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmPhononP &pp [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0u);\n"
        "    if (skip != 0u) return;\n"
        "    uint q_idx = pp.q0 + tgid;\n"
        "    if (q_idx >= pp.q1) return;\n"
        "    threadgroup float2 A[32 * 33], Q[32 * 33];\n"
        "    threadgroup float d[32], e[32], betas[32], gc[32], gs[32];\n"
        "    threadgroup uint meta[2];\n"
        "    threadgroup float2 sub_d[32], tv[32], tw[32];\n"
        "    phonon_solve_body(true, q_idx, 32u, tid, 0u, 33u, A, Q,\n"
        "                      d, e, betas, gc, gs, meta, sub_d, tv, tw,\n"
        "                      qpts, rvecs, fc, inv_smass, asr_shift, omega_out, pol_out, st, pp);\n"
        "}\n"
        "\n"
        "kernel void k_phonon_sg8_noq(\n"
        "    device const float *qpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float *fc [[buffer(2)]],\n"
        "    device const float *inv_smass [[buffer(3)]],\n"
        "    device const float *asr_shift [[buffer(4)]],\n"
        "    device float *omega_out [[buffer(5)]],\n"
        "    device float2 *pol_out [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmPhononP &pp [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 3u, sub_id = tid & 7u, base = (tid & 31u) & ~7u;\n"
        "    uint q_idx = pp.q0 + tgid * 8u + slot;\n"
        "    bool valid = (q_idx < pp.q1);\n"
        "    threadgroup float2 A[8][8 * 9];\n"
        "    threadgroup float d[8][8], e[8][8], betas[8][8];\n"
        "    threadgroup uint meta[8][2];\n"
        "    threadgroup float2 sub_d[8][8], tv[8][8], tw[8][8];\n"
        "    phonon_solve_body(valid, valid ? q_idx : pp.q0, 8u, sub_id, base, 9u, A[slot], A[slot],\n"
        "                      d[slot], e[slot], betas[slot], d[slot], e[slot],\n"
        "                      meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                      qpts, rvecs, fc, inv_smass, asr_shift, omega_out, pol_out, st, pp);\n"
        "}\n"
        "\n"
        "kernel void k_phonon_sg16_noq(\n"
        "    device const float *qpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float *fc [[buffer(2)]],\n"
        "    device const float *inv_smass [[buffer(3)]],\n"
        "    device const float *asr_shift [[buffer(4)]],\n"
        "    device float *omega_out [[buffer(5)]],\n"
        "    device float2 *pol_out [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmPhononP &pp [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 4u, sub_id = tid & 15u, base = (tid & 31u) & ~15u;\n"
        "    uint q_idx = pp.q0 + tgid * 4u + slot;\n"
        "    bool valid = (q_idx < pp.q1);\n"
        "    threadgroup float2 A[4][16 * 17];\n"
        "    threadgroup float d[4][16], e[4][16], betas[4][16];\n"
        "    threadgroup uint meta[4][2];\n"
        "    threadgroup float2 sub_d[4][16], tv[4][16], tw[4][16];\n"
        "    phonon_solve_body(valid, valid ? q_idx : pp.q0, 16u, sub_id, base, 17u, A[slot], A[slot],\n"
        "                      d[slot], e[slot], betas[slot], d[slot], e[slot],\n"
        "                      meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                      qpts, rvecs, fc, inv_smass, asr_shift, omega_out, pol_out, st, pp);\n"
        "}\n"
        "\n"
        "kernel void k_phonon_sg32_noq(\n"
        "    device const float *qpts [[buffer(0)]],\n"
        "    device const float *rvecs [[buffer(1)]],\n"
        "    device const float *fc [[buffer(2)]],\n"
        "    device const float *inv_smass [[buffer(3)]],\n"
        "    device const float *asr_shift [[buffer(4)]],\n"
        "    device float *omega_out [[buffer(5)]],\n"
        "    device float2 *pol_out [[buffer(6)]],\n"
        "    device CmStat *st [[buffer(7)]],\n"
        "    constant CmPhononP &pp [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint slot = tid >> 5u, sub_id = tid & 31u;\n"
        "    uint q_idx = pp.q0 + tgid * 2u + slot;\n"
        "    bool valid = (q_idx < pp.q1);\n"
        "    threadgroup float2 A[2][32 * 33];\n"
        "    threadgroup float d[2][32], e[2][32], betas[2][32];\n"
        "    threadgroup uint meta[2][2];\n"
        "    threadgroup float2 sub_d[2][32], tv[2][32], tw[2][32];\n"
        "    phonon_solve_body(valid, valid ? q_idx : pp.q0, 32u, sub_id, 0u, 33u, A[slot], A[slot],\n"
        "                      d[slot], e[slot], betas[slot], d[slot], e[slot],\n"
        "                      meta[slot], sub_d[slot], tv[slot], tw[slot],\n"
        "                      qpts, rvecs, fc, inv_smass, asr_shift, omega_out, pol_out, st, pp);\n"
        "}\n"
        "\n"
        "kernel void k_phonon_thermo(\n"
        "    device const float *omega [[buffer(0)]],\n"
        "    device const float *temps [[buffer(1)]],\n"
        "    device float *thermo_out [[buffer(2)]],\n"
        "    device CmStat *st [[buffer(3)]],\n"
        "    constant CmPhononP &pp [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint t = tgid;\n"
        "    if (t >= pp.n_temps) return;\n"
        "    float temp = temps[t], hbar = pp.hbar, kb = pp.k_b;\n"
        "    float kbt = kb * temp;\n"
        "    uint n_modes = pp.n_modes;\n"
        "    uint start = pp.q0 * n_modes, count = (pp.q1 - pp.q0) * n_modes;\n"
        "    float2 f_s = float2(0.0f), s_s = float2(0.0f), cv_s = float2(0.0f), u_s = float2(0.0f);\n"
        "    for (uint i = tid; i < count; i += 128u) {\n"
        "        float w = omega[start + i];\n"
        "        if (!(w > 0.0f)) continue;\n"
        "        float hw = hbar * w;\n"
        "        if (!isfinite(hw)) { cm_mark_status(st, CM_ST_NONFINITE); continue; }\n"
        "        float x = hw / kbt;\n"
        "        float fm, sm, cvm, um;\n"
        "        if (x >= 90.0f) {\n"
        "            fm = 0.5f * hw;\n"
        "            sm = 0.0f;\n"
        "            cvm = 0.0f;\n"
        "            um = 0.5f * hw;\n"
        "        } else if (x >= 40.0f) {\n"
        "            float ex = exp(-x);\n"
        "            fm = 0.5f * hw - kbt * ex;\n"
        "            sm = kb * (x * ex + ex);\n"
        "            cvm = kb * (x * x * ex);\n"
        "            um = hw * (0.5f + ex);\n"
        "        } else if (x < 1e-2f) {\n"
        "            float x2 = x * x;\n"
        "            // 1 - exp(-x) = x * (1 - x/2 + x^2/6 - x^3/24)\n"
        "            float em = x * (1.0f - x * (0.5f - x * (1.0f / 6.0f - x * (1.0f / 24.0f))));\n"
        "            float log_em = log(em);\n"
        "            float x_over_ep = 1.0f - 0.5f * x + x2 * (1.0f / 12.0f) - (x2 * x2) * (1.0f / 720.0f);\n"
        "            fm = 0.5f * hw + kbt * log_em;\n"
        "            sm = kb * (x_over_ep - log_em);\n"
        "            cvm = kb * (1.0f - x2 * (1.0f / 12.0f) + (x2 * x2) * (1.0f / 240.0f));\n"
        "            um = 0.5f * hw + kbt * x_over_ep;\n"
        "        } else {\n"
        "            float ex = exp(-x);\n"
        "            float om = 1.0f - ex;\n"
        "            float log_om = log(om);\n"
        "            float nb = ex / om;\n"
        "            fm = 0.5f * hw + kbt * log_om;\n"
        "            sm = kb * (x * nb - log_om);\n"
        "            float sh = sinh(0.5f * x);\n"
        "            float r = (0.5f * x) / sh;\n"
        "            cvm = kb * r * r;\n"
        "            um = hw * (0.5f + nb);\n"
        "        }\n"
        "        f_s = df2_add_f(f_s, fm);\n"
        "        s_s = df2_add_f(s_s, sm);\n"
        "        cv_s = df2_add_f(cv_s, cvm);\n"
        "        u_s = df2_add_f(u_s, um);\n"
        "    }\n"
        "    threadgroup float2 shf[128], shs[128], shc[128], shu[128];\n"
        "    shf[tid] = f_s; shs[tid] = s_s; shc[tid] = cv_s; shu[tid] = u_s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 64u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            shf[tid] = df2_add(shf[tid], shf[tid + off]);\n"
        "            shs[tid] = df2_add(shs[tid], shs[tid + off]);\n"
        "            shc[tid] = df2_add(shc[tid], shc[tid + off]);\n"
        "            shu[tid] = df2_add(shu[tid], shu[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float div = (pp.total_qpts > 0u) ? float(pp.total_qpts) : 1.0f;\n"
        "        float vf = (shf[0].x + shf[0].y) / div;\n"
        "        float vs = (shs[0].x + shs[0].y) / div;\n"
        "        float vc = (shc[0].x + shc[0].y) / div;\n"
        "        float vu = (shu[0].x + shu[0].y) / div;\n"
        "        if (!isfinite(vf) || !isfinite(vs) || !isfinite(vc) || !isfinite(vu))\n"
        "            cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        thermo_out[t * 4u + 0u] = vf;\n"
        "        thermo_out[t * 4u + 1u] = vs;\n"
        "        thermo_out[t * 4u + 2u] = vc;\n"
        "        thermo_out[t * 4u + 3u] = vu;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 6: BdG validation, H0 symmetrization, and SG32 / TG64 Nambu solvers\n"
        "kernel void k_bdg_prep(\n"
        "    device const float *h0_in [[buffer(0)]],\n"
        "    device const float *sweeps [[buffer(1)]],\n"
        "    device const float *u_site_in [[buffer(2)]],\n"
        "    device const float *delta_init_in [[buffer(3)]],\n"
        "    device float *h0_sym [[buffer(4)]],\n"
        "    device float *u_site_out [[buffer(5)]],\n"
        "    device CmStat *st [[buffer(6)]],\n"
        "    constant CmBdgP &bp [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint ns = bp.n_sites, nn = ns * ns, nb = bp.s1 - bp.s0;\n"
        "    uint bad_nf = 0u, bad_rg = 0u;\n"
        "    for (uint i = tid; i < nn; i += 256u) {\n"
        "        float v = h0_in[i];\n"
        "        if (!isfinite(v)) bad_nf = 1u;\n"
        "        uint r = i / ns, c = i - r * ns;\n"
        "        h0_sym[i] = 0.5f * v + 0.5f * h0_in[c * ns + r];\n"
        "    }\n"
        "    for (uint i = tid; i < ns; i += 256u) {\n"
        "        if ((bp.mask & 1u) != 0u) {\n"
        "            float w = u_site_in[i];\n"
        "            if (!isfinite(w)) bad_nf = 1u;\n"
        "            else if (w < 0.0f) bad_rg = 1u;\n"
        "            u_site_out[i] = w;\n"
        "        } else {\n"
        "            u_site_out[i] = 1.0f;\n"
        "        }\n"
        "    }\n"
        "    for (uint s = tid; s < nb; s += 256u) {\n"
        "        uint si = bp.s0 + s;\n"
        "        float tf = sweeps[si * 4u + 0u];\n"
        "        float uf = sweeps[si * 4u + 1u];\n"
        "        float mf = sweeps[si * 4u + 2u];\n"
        "        float bf = sweeps[si * 4u + 3u];\n"
        "        if (!isfinite(tf) || !isfinite(uf) || !isfinite(mf) || !isfinite(bf)) {\n"
        "            bad_nf = 1u;\n"
        "        } else if (tf < 0.0f || uf < 0.0f) {\n"
        "            bad_rg = 1u;\n"
        "        } else if (tf > 0.0f) {\n"
        "            float tkbt = 2.0f * bp.k_b * tf;\n"
        "            if (!cm_pos_f32(tf) || !cm_pos_f32(tkbt)) bad_rg = 1u;\n"
        "        }\n"
        "    }\n"
        "    if ((bp.mask & 2u) != 0u) {\n"
        "        for (uint i = tid; i < nb * ns; i += 256u) {\n"
        "            if (!isfinite(delta_init_in[bp.s0 * ns + i])) bad_nf = 1u;\n"
        "        }\n"
        "    }\n"
        "    if (bad_nf != 0u) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    if (bad_rg != 0u) cm_mark_status(st, CM_ST_RANGE);\n"
        "}\n"
        "\n"
        "static inline float bdg_th_f(float en, float bz, float two_kbt, bool zero_t) {\n"
        "    float e1 = en - bz, e2 = en + bz;\n"
        "    if (zero_t) {\n"
        "        float s1 = e1 > 0.0f ? 1.0f : (e1 < 0.0f ? -1.0f : 0.0f);\n"
        "        float s2 = e2 > 0.0f ? 1.0f : (e2 < 0.0f ? -1.0f : 0.0f);\n"
        "        return 0.5f * (s1 + s2);\n"
        "    }\n"
        "    float x1 = e1 / two_kbt, x2 = e2 / two_kbt;\n"
        "    float t1 = fabs(x1) >= 20.0f ? (x1 > 0.0f ? 1.0f : -1.0f) : tanh(x1);\n"
        "    float t2 = fabs(x2) >= 20.0f ? (x2 > 0.0f ? 1.0f : -1.0f) : tanh(x2);\n"
        "    return 0.5f * (t1 + t2);\n"
        "}\n"
        "\n"
        "static inline bool solve_small_real_f(uint n, thread float a[6][6],\n"
        "                                      thread float b[6], thread float x[6]) {\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        uint best = k; float bm = fabs(a[k][k]);\n"
        "        for (uint i = k + 1u; i < n; i++) {\n"
        "            float v = fabs(a[i][k]);\n"
        "            if (v > bm) { bm = v; best = i; }\n"
        "        }\n"
        "        if (!(bm > 1e-20f)) return false;\n"
        "        if (best != k) {\n"
        "            for (uint j = k; j < n; j++) { float t = a[k][j]; a[k][j] = a[best][j]; a[best][j] = t; }\n"
        "            float tb = b[k]; b[k] = b[best]; b[best] = tb;\n"
        "        }\n"
        "        float piv = a[k][k];\n"
        "        for (uint i = k + 1u; i < n; i++) {\n"
        "            float fac = a[i][k] / piv;\n"
        "            for (uint j = k + 1u; j < n; j++) a[i][j] -= fac * a[k][j];\n"
        "            b[i] -= fac * b[k];\n"
        "        }\n"
        "    }\n"
        "    for (int ii = int(n) - 1; ii >= 0; ii--) {\n"
        "        uint i = uint(ii); float s = b[i];\n"
        "        for (uint j = i + 1u; j < n; j++) s -= a[i][j] * x[j];\n"
        "        x[i] = s / a[i][i];\n"
        "        if (!isfinite(x[i])) return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// Real symmetric sort + canonical sign for 1 SG (m <= 32)\n"
        "static inline void sym_eig_sort_sg32(\n"
        "    uint m, uint lid, uint str,\n"
        "    threadgroup float *A, threadgroup float *d, threadgroup uint *meta) {\n"
        "    for (uint i = 0u; i + 1u < m; i++) {\n"
        "        if (lid == 0u) {\n"
        "            uint best = i; float bv = d[i];\n"
        "            for (uint j = i + 1u; j < m; j++) if (d[j] < bv) { bv = d[j]; best = j; }\n"
        "            meta[0] = best;\n"
        "            if (best != i) { d[best] = d[i]; d[i] = bv; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint best = meta[0];\n"
        "        if (best != i && lid < m) {\n"
        "            uint ro = lid * str;\n"
        "            float t = A[ro + i]; A[ro + i] = A[ro + best]; A[ro + best] = t;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid < m) {\n"
        "        uint pidx = 0u; float pm = -1.0f;\n"
        "        for (uint row = 0u; row < m; row++) {\n"
        "            float v = fabs(A[row * str + lid]);\n"
        "            if (v > pm) { pm = v; pidx = row; }\n"
        "        }\n"
        "        if (A[pidx * str + lid] < 0.0f) {\n"
        "            for (uint row = 0u; row < m; row++) A[row * str + lid] = -A[row * str + lid];\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "// Real symmetric in-place Householder tred2 + batched-Givens tql2 for 1 SG (m <= 32)\n"
        "static inline void sym_eig_sg32(\n"
        "    uint m, uint lid, uint str,\n"
        "    threadgroup float *A, threadgroup float *d, threadgroup float *e,\n"
        "    threadgroup float *gc, threadgroup float *gs, threadgroup uint *meta,\n"
        "    bool do_sort) {\n"
        "    if (m == 1u) {\n"
        "        if (lid == 0u) { d[0] = A[0]; A[0] = 1.0f; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    for (uint ii = m - 1u; ii >= 1u; ii--) {\n"
        "        uint l = ii - 1u;\n"
        "        if (l > 0u) {\n"
        "            float v_sc = (lid <= l) ? fabs(A[ii * str + lid]) : 0.0f;\n"
        "            float scale = simd_max(v_sc);\n"
        "            if (scale == 0.0f) {\n"
        "                if (lid == 0u) { e[ii] = A[ii * str + l]; d[ii] = 0.0f; }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                continue;\n"
        "            }\n"
        "            float vv = (lid <= l) ? (A[ii * str + lid] / scale) : 0.0f;\n"
        "            if (lid <= l) A[ii * str + lid] = vv;\n"
        "            float h = simd_sum(vv * vv);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float f = A[ii * str + l];\n"
        "            float g = f >= 0.0f ? -sqrt(h) : sqrt(h);\n"
        "            h -= f * g;\n"
        "            if (lid == 0u) { e[ii] = scale * g; A[ii * str + l] = f - g; d[ii] = h; }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float ej = 0.0f;\n"
        "            if (lid <= l) {\n"
        "                A[lid * str + ii] = A[ii * str + lid] / h;\n"
        "                float gg = 0.0f;\n"
        "                for (uint k = 0u; k <= lid; k++) gg += A[lid * str + k] * A[ii * str + k];\n"
        "                for (uint k = lid + 1u; k <= l; k++) gg += A[k * str + lid] * A[ii * str + k];\n"
        "                ej = gg / h;\n"
        "                e[lid] = ej;\n"
        "            }\n"
        "            float ff = simd_sum((lid <= l) ? (ej * A[ii * str + lid]) : 0.0f);\n"
        "            float hh = ff / (h + h);\n"
        "            if (lid <= l) e[lid] = ej - hh * A[ii * str + lid];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid <= l) {\n"
        "                float fj = A[ii * str + lid], gj = e[lid];\n"
        "                uint ro = lid * str;\n"
        "                for (uint k = 0u; k <= lid; k++) {\n"
        "                    A[ro + k] -= fj * e[k] + gj * A[ii * str + k];\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        } else {\n"
        "            if (lid == 0u) { e[ii] = A[ii * str + l]; d[ii] = 0.0f; }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) { d[0] = 0.0f; e[0] = 0.0f; }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Accumulate Q in-place\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        float di = d[i];\n"
        "        if (di != 0.0f) {\n"
        "            if (lid < i) {\n"
        "                float g = 0.0f;\n"
        "                for (uint k = 0u; k < i; k++) g += A[i * str + k] * A[k * str + lid];\n"
        "                for (uint k = 0u; k < i; k++) A[k * str + lid] -= g * A[k * str + i];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (lid == 0u) { d[i] = A[i * str + i]; A[i * str + i] = 1.0f; }\n"
        "        if (lid < i) { A[lid * str + i] = 0.0f; A[i * str + lid] = 0.0f; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Implicit QL (tql2)\n"
        "    if (lid == 0u) {\n"
        "        for (uint i = 1u; i < m; i++) e[i - 1u] = e[i];\n"
        "        e[m - 1u] = 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint l = 0u; l < m; l++) {\n"
        "        for (uint iter = 0u; iter < 64u; iter++) {\n"
        "            if (lid == 0u) {\n"
        "                uint km = l;\n"
        "                for (; km + 1u < m; km++) {\n"
        "                    float dd = 0.5f * fabs(d[km]) + 0.5f * fabs(d[km + 1u]);\n"
        "                    if (fabs(e[km]) <= 2.4e-7f * dd) break;\n"
        "                }\n"
        "                meta[0] = km; meta[1] = l;\n"
        "                if (km > l) {\n"
        "                    float g = (0.5f * d[l + 1u] - 0.5f * d[l]) / e[l];\n"
        "                    float r = cm_safe_hypot(g, 1.0f);\n"
        "                    g = d[km] - d[l] + e[l] / (g + cm_copysign(r, g));\n"
        "                    float s = 1.0f, c = 1.0f, p = 0.0f;\n"
        "                    uint i = km; bool broken = false;\n"
        "                    while (i > l) {\n"
        "                        i--;\n"
        "                        float f = s * e[i], b = c * e[i];\n"
        "                        r = cm_safe_hypot(f, g); e[i + 1u] = r;\n"
        "                        if (r == 0.0f) { d[i + 1u] -= p; e[km] = 0.0f; meta[1] = i + 1u; broken = true; break; }\n"
        "                        s = f / r; c = g / r; gc[i] = c; gs[i] = s;\n"
        "                        g = d[i + 1u] - p;\n"
        "                        float rr = (d[i] - g) * s + 2.0f * c * b;\n"
        "                        p = s * rr; d[i + 1u] = g + p; g = c * rr - b;\n"
        "                    }\n"
        "                    if (!broken) { d[l] -= p; e[l] = g; e[km] = 0.0f; }\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint km = meta[0];\n"
        "            if (km == l) break;\n"
        "            if (lid < m) {\n"
        "                uint stop_i = meta[1];\n"
        "                uint ro = lid * str;\n"
        "                for (int ii = int(km) - 1; ii >= int(stop_i); ii--) {\n"
        "                    uint i = uint(ii); float c = gc[i], s = gs[i];\n"
        "                    float g0 = A[ro + i], f0 = A[ro + i + 1u];\n"
        "                    A[ro + i + 1u] = s * g0 + c * f0;\n"
        "                    A[ro + i] = c * g0 - s * f0;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    if (do_sort) sym_eig_sort_sg32(m, lid, str, A, d, meta);\n"
        "}\n"
        "\n"
        "// 1-barrier 64-thread TG sum using alternating 2-element slots in sgt[4]\n"
        "static inline float tg64_sum_s(float v, uint tid, threadgroup float *sgt, uint slot) {\n"
        "    float s = simd_sum(v);\n"
        "    if ((tid & 31u) == 0u) sgt[slot + (tid >> 5u)] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return sgt[slot] + sgt[slot + 1u];\n"
        "}\n"
        "static inline float tg64_max_s(float v, uint tid, threadgroup float *sgt, uint slot) {\n"
        "    float s = simd_max(v);\n"
        "    if ((tid & 31u) == 0u) sgt[slot + (tid >> 5u)] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return sgt[slot] > sgt[slot + 1u] ? sgt[slot] : sgt[slot + 1u];\n"
        "}\n"
        "static inline void sym_eig_sort_tg64(\n"
        "    uint m, uint tid, uint str,\n"
        "    threadgroup float *A, threadgroup float *d, threadgroup uint *meta) {\n"
        "    for (uint i = 0u; i + 1u < m; i++) {\n"
        "        if (tid == 0u) {\n"
        "            uint best = i; float bv = d[i];\n"
        "            for (uint j = i + 1u; j < m; j++) if (d[j] < bv) { bv = d[j]; best = j; }\n"
        "            meta[0] = best;\n"
        "            if (best != i) { d[best] = d[i]; d[i] = bv; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint best = meta[0];\n"
        "        if (best != i && tid < m) {\n"
        "            uint ro = tid * str;\n"
        "            float t = A[ro + i]; A[ro + i] = A[ro + best]; A[ro + best] = t;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < m) {\n"
        "        uint pidx = 0u; float pm = -1.0f;\n"
        "        for (uint row = 0u; row < m; row++) {\n"
        "            float v = fabs(A[row * str + tid]);\n"
        "            if (v > pm) { pm = v; pidx = row; }\n"
        "        }\n"
        "        if (A[pidx * str + tid] < 0.0f) {\n"
        "            for (uint row = 0u; row < m; row++) A[row * str + tid] = -A[row * str + tid];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void sym_eig_tg64(\n"
        "    uint m, uint tid, uint str,\n"
        "    threadgroup float *A, threadgroup float *d, threadgroup float *e,\n"
        "    threadgroup float *gc, threadgroup float *gs,\n"
        "    threadgroup float *sgt, threadgroup uint *meta, bool do_sort) {\n"
        "    for (uint ii = m - 1u; ii >= 1u; ii--) {\n"
        "        uint l = ii - 1u;\n"
        "        if (l > 0u) {\n"
        "            float v_sc = (tid <= l) ? fabs(A[ii * str + tid]) : 0.0f;\n"
        "            float scale = tg64_max_s(v_sc, tid, sgt, 0u);\n"
        "            if (scale == 0.0f) {\n"
        "                if (tid == 0u) { e[ii] = A[ii * str + l]; d[ii] = 0.0f; }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                continue;\n"
        "            }\n"
        "            float vv = (tid <= l) ? (A[ii * str + tid] / scale) : 0.0f;\n"
        "            if (tid <= l) A[ii * str + tid] = vv;\n"
        "            float h = tg64_sum_s(vv * vv, tid, sgt, 2u);\n"
        "            float f = A[ii * str + l];\n"
        "            float g = f >= 0.0f ? -sqrt(h) : sqrt(h);\n"
        "            h -= f * g;\n"
        "            if (tid == 0u) { e[ii] = scale * g; A[ii * str + l] = f - g; d[ii] = h; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float ej = 0.0f;\n"
        "            if (tid <= l) {\n"
        "                A[tid * str + ii] = A[ii * str + tid] / h;\n"
        "                float gg = 0.0f;\n"
        "                for (uint k = 0u; k <= tid; k++) gg += A[tid * str + k] * A[ii * str + k];\n"
        "                for (uint k = tid + 1u; k <= l; k++) gg += A[k * str + tid] * A[ii * str + k];\n"
        "                ej = gg / h;\n"
        "                e[tid] = ej;\n"
        "            }\n"
        "            float ff = tg64_sum_s((tid <= l) ? (ej * A[ii * str + tid]) : 0.0f, tid, sgt, 0u);\n"
        "            float hh = ff / (h + h);\n"
        "            if (tid <= l) e[tid] = ej - hh * A[ii * str + tid];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid <= l) {\n"
        "                float fj = A[ii * str + tid], gj = e[tid];\n"
        "                uint ro = tid * str;\n"
        "                for (uint k = 0u; k <= tid; k++) {\n"
        "                    A[ro + k] -= fj * e[k] + gj * A[ii * str + k];\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        } else {\n"
        "            if (tid == 0u) { e[ii] = A[ii * str + l]; d[ii] = 0.0f; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) { d[0] = 0.0f; e[0] = 0.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = 0u; i < m; i++) {\n"
        "        float di = d[i];\n"
        "        if (di != 0.0f) {\n"
        "            if (tid < i) {\n"
        "                float g = 0.0f;\n"
        "                for (uint k = 0u; k < i; k++) g += A[i * str + k] * A[k * str + tid];\n"
        "                for (uint k = 0u; k < i; k++) A[k * str + tid] -= g * A[k * str + i];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u) { d[i] = A[i * str + i]; A[i * str + i] = 1.0f; }\n"
        "        if (tid < i) { A[tid * str + i] = 0.0f; A[i * str + tid] = 0.0f; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        for (uint i = 1u; i < m; i++) e[i - 1u] = e[i];\n"
        "        e[m - 1u] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint l = 0u; l < m; l++) {\n"
        "        for (uint iter = 0u; iter < 64u; iter++) {\n"
        "            if (tid == 0u) {\n"
        "                uint km = l;\n"
        "                for (; km + 1u < m; km++) {\n"
        "                    float dd = 0.5f * fabs(d[km]) + 0.5f * fabs(d[km + 1u]);\n"
        "                    if (fabs(e[km]) <= 2.4e-7f * dd) break;\n"
        "                }\n"
        "                meta[0] = km; meta[1] = l;\n"
        "                if (km > l) {\n"
        "                    float g = (0.5f * d[l + 1u] - 0.5f * d[l]) / e[l];\n"
        "                    float r = cm_safe_hypot(g, 1.0f);\n"
        "                    g = d[km] - d[l] + e[l] / (g + cm_copysign(r, g));\n"
        "                    float s = 1.0f, c = 1.0f, p = 0.0f;\n"
        "                    uint i = km; bool broken = false;\n"
        "                    while (i > l) {\n"
        "                        i--;\n"
        "                        float f = s * e[i], b = c * e[i];\n"
        "                        r = cm_safe_hypot(f, g); e[i + 1u] = r;\n"
        "                        if (r == 0.0f) { d[i + 1u] -= p; e[km] = 0.0f; meta[1] = i + 1u; broken = true; break; }\n"
        "                        s = f / r; c = g / r; gc[i] = c; gs[i] = s;\n"
        "                        g = d[i + 1u] - p;\n"
        "                        float rr = (d[i] - g) * s + 2.0f * c * b;\n"
        "                        p = s * rr; d[i + 1u] = g + p; g = c * rr - b;\n"
        "                    }\n"
        "                    if (!broken) { d[l] -= p; e[l] = g; e[km] = 0.0f; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint km = meta[0];\n"
        "            if (km == l) break;\n"
        "            if (tid < m) {\n"
        "                uint stop_i = meta[1];\n"
        "                uint ro = tid * str;\n"
        "                for (int ii = int(km) - 1; ii >= int(stop_i); ii--) {\n"
        "                    uint i = uint(ii); float c = gc[i], s = gs[i];\n"
        "                    float g0 = A[ro + i], f0 = A[ro + i + 1u];\n"
        "                    A[ro + i + 1u] = s * g0 + c * f0;\n"
        "                    A[ro + i] = c * g0 - s * f0;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    if (do_sort) sym_eig_sort_tg64(m, tid, str, A, d, meta);\n"
        "}\n"
        "\n"
        "static inline void bdg_diis_step(\n"
        "    uint ns, uint and_m, float beta, thread uint &hist_cnt,\n"
        "    threadgroup float *delta, threadgroup float *f_delta,\n"
        "    threadgroup float *resid, threadgroup float *hx,\n"
        "    threadgroup float *hf, threadgroup float *hr) {\n"
        "    if (and_m == 0u) {\n"
        "        for (uint i = 0u; i < ns; i++) delta[i] = (1.0f - beta) * delta[i] + beta * f_delta[i];\n"
        "        return;\n"
        "    }\n"
        "    uint cap = and_m + 1u;\n"
        "    if (hist_cnt < cap) {\n"
        "        uint idx = hist_cnt++;\n"
        "        for (uint i = 0u; i < ns; i++) {\n"
        "            hx[idx * ns + i] = delta[i];\n"
        "            hf[idx * ns + i] = f_delta[i];\n"
        "            hr[idx * ns + i] = resid[i];\n"
        "        }\n"
        "    } else {\n"
        "        for (uint h = 0u; h + 1u < cap; h++) {\n"
        "            for (uint i = 0u; i < ns; i++) {\n"
        "                hx[h * ns + i] = hx[(h + 1u) * ns + i];\n"
        "                hf[h * ns + i] = hf[(h + 1u) * ns + i];\n"
        "                hr[h * ns + i] = hr[(h + 1u) * ns + i];\n"
        "            }\n"
        "        }\n"
        "        for (uint i = 0u; i < ns; i++) {\n"
        "            hx[(cap - 1u) * ns + i] = delta[i];\n"
        "            hf[(cap - 1u) * ns + i] = f_delta[i];\n"
        "            hr[(cap - 1u) * ns + i] = resid[i];\n"
        "        }\n"
        "    }\n"
        "    bool used = false;\n"
        "    if (hist_cnt >= 2u) {\n"
        "        uint md = hist_cnt - 1u, last = md;\n"
        "        float mat[6][6], rhs[6], gam[6];\n"
        "        for (uint a = 0u; a < md; a++) {\n"
        "            rhs[a] = 0.0f;\n"
        "            for (uint b = 0u; b < md; b++) mat[a][b] = 0.0f;\n"
        "        }\n"
        "        float tr_b = 0.0f;\n"
        "        for (uint a = 0u; a < md; a++) {\n"
        "            for (uint b = a; b < md; b++) {\n"
        "                float dot = 0.0f;\n"
        "                for (uint i = 0u; i < ns; i++) {\n"
        "                    float dra = hr[last * ns + i] - hr[a * ns + i];\n"
        "                    float drb = hr[last * ns + i] - hr[b * ns + i];\n"
        "                    dot += dra * drb;\n"
        "                }\n"
        "                mat[a][b] = dot; mat[b][a] = dot;\n"
        "            }\n"
        "            float rd = 0.0f;\n"
        "            for (uint i = 0u; i < ns; i++) {\n"
        "                rd += (hr[last * ns + i] - hr[a * ns + i]) * hr[last * ns + i];\n"
        "            }\n"
        "            rhs[a] = rd;\n"
        "            tr_b += mat[a][a];\n"
        "        }\n"
        "        float reg = 1e-5f * (tr_b / float(md)) + 1e-16f;\n"
        "        for (uint a = 0u; a < md; a++) mat[a][a] += reg;\n"
        "        if (solve_small_real_f(md, mat, rhs, gam)) {\n"
        "            float sum_g = 0.0f, sol_l1 = 0.0f;\n"
        "            for (uint a = 0u; a < md; a++) { sum_g += gam[a]; sol_l1 += fabs(gam[a]); }\n"
        "            sol_l1 += fabs(1.0f - sum_g);\n"
        "            float d_bnd = 0.0f;\n"
        "            bool all_pos = true;\n"
        "            for (uint i = 0u; i < ns; i++) {\n"
        "                float ax = fabs(delta[i]), af = fabs(f_delta[i]);\n"
        "                if (ax > d_bnd) d_bnd = ax;\n"
        "                if (af > d_bnd) d_bnd = af;\n"
        "                if (!(delta[i] > 0.0f && f_delta[i] > 0.0f)) all_pos = false;\n"
        "            }\n"
        "            float lim = 10.0f * d_bnd + 1.0f;\n"
        "            float cand[32]; bool ok = (sol_l1 <= 10.0f);\n"
        "            for (uint i = 0u; ok && i < ns; i++) {\n"
        "                float xb = hx[last * ns + i], fb = hf[last * ns + i];\n"
        "                for (uint a = 0u; a < md; a++) {\n"
        "                    xb -= gam[a] * (hx[last * ns + i] - hx[a * ns + i]);\n"
        "                    fb -= gam[a] * (hf[last * ns + i] - hf[a * ns + i]);\n"
        "                }\n"
        "                cand[i] = (1.0f - beta) * xb + beta * fb;\n"
        "                if (!isfinite(cand[i]) || fabs(cand[i]) > lim || (all_pos && cand[i] <= 0.0f)) { ok = false; break; }\n"
        "            }\n"
        "            if (ok) {\n"
        "                for (uint i = 0u; i < ns; i++) delta[i] = cand[i];\n"
        "                used = true;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (!used) {\n"
        "        for (uint i = 0u; i < ns; i++) delta[i] = (1.0f - beta) * delta[i] + beta * f_delta[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per sweep, 4 sweeps per 128-thread TG (n_sites <= 16)\n"
        "kernel void k_bdg_sg32(\n"
        "    device const float *h0_sym [[buffer(0)]],\n"
        "    device const float *sweeps [[buffer(1)]],\n"
        "    device const float *u_site [[buffer(2)]],\n"
        "    device const float *delta_init [[buffer(3)]],\n"
        "    device float *delta_out [[buffer(4)]],\n"
        "    device float *evals_out [[buffer(5)]],\n"
        "    device float *evecs_out [[buffer(6)]],\n"
        "    device float *metrics_out [[buffer(7)]],\n"
        "    device CmStat *st [[buffer(8)]],\n"
        "    constant CmBdgP &bp [[buffer(9)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint sg = tid >> 5u, lid = tid & 31u;\n"
        "    uint s = bp.s0 + tgid * 4u + sg;\n"
        "    if (s >= bp.s1) return;\n"
        "    uint ns = bp.n_sites, m = 2u * ns;\n"
        "    float tf = sweeps[s * 4u + 0u], uf = sweeps[s * 4u + 1u];\n"
        "    float mu = sweeps[s * 4u + 2u], bz = sweeps[s * 4u + 3u];\n"
        "    bool zero_t = (tf == 0.0f);\n"
        "    float two_kbt = 2.0f * bp.k_b * tf;\n"
        "    threadgroup float A[4][32 * 33];\n"
        "    threadgroup float d[4][32], e[4][32], gc[4][32], gs[4][32], th[4][32];\n"
        "    threadgroup float delta[4][16], f_delta[4][16], resid[4][16];\n"
        "    threadgroup float hx[4][5 * 16], hf[4][5 * 16], hr[4][5 * 16];\n"
        "    threadgroup uint meta[4][2];\n"
        "    if (lid < ns) {\n"
        "        delta[sg][lid] = ((bp.mask & 2u) != 0u) ? delta_init[s * ns + lid] : bp.delta_init;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint hist_cnt = 0u, it_used = 0u;\n"
        "    bool conv = false;\n"
        "    float res_inf = 0.0f;\n"
        "    for (uint it = 0u; it < bp.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        if (lid < m) {\n"
        "            uint ro = lid * 33u;\n"
        "            if (lid < ns) {\n"
        "                for (uint j = 0u; j <= lid; j++) {\n"
        "                    A[sg][ro + j] = h0_sym[lid * ns + j] - ((lid == j) ? mu : 0.0f);\n"
        "                }\n"
        "            } else {\n"
        "                uint i0 = lid - ns;\n"
        "                for (uint j = 0u; j < ns; j++) A[sg][ro + j] = 0.0f;\n"
        "                A[sg][ro + i0] = delta[sg][i0];\n"
        "                for (uint j = 0u; j <= i0; j++) {\n"
        "                    A[sg][ro + ns + j] = -(h0_sym[i0 * ns + j] - ((i0 == j) ? mu : 0.0f));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sym_eig_sg32(m, lid, 33u, A[sg], d[sg], e[sg], gc[sg], gs[sg], meta[sg], false);\n"
        "        if (lid < m) th[sg][lid] = bdg_th_f(d[sg][lid], bz, two_kbt, zero_t);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float ar = 0.0f;\n"
        "        if (lid < ns) {\n"
        "            float ui_eff = 0.5f * uf * u_site[lid];\n"
        "            float acc = 0.0f;\n"
        "            if (ui_eff != 0.0f) {\n"
        "                uint ru = lid * 33u, rv = (lid + ns) * 33u;\n"
        "                for (uint n = 0u; n < m; n++) {\n"
        "                    acc += (A[sg][ru + n] * A[sg][rv + n]) * th[sg][n];\n"
        "                }\n"
        "            }\n"
        "            float fn = ui_eff * acc;\n"
        "            f_delta[sg][lid] = fn;\n"
        "            float rv = fn - delta[sg][lid];\n"
        "            resid[sg][lid] = rv;\n"
        "            ar = isfinite(rv) ? fabs(rv) : INFINITY;\n"
        "        }\n"
        "        res_inf = simd_max(ar);\n"
        "        if (res_inf <= bp.tol) {\n"
        "            if (lid < ns) delta[sg][lid] = f_delta[sg][lid];\n"
        "            conv = true;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            break;\n"
        "        }\n"
        "        if (it + 1u == bp.max_iters) {\n"
        "            if (lid < ns) delta[sg][lid] = (1.0f - bp.mix_beta) * delta[sg][lid] + bp.mix_beta * f_delta[sg][lid];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            break;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            bdg_diis_step(ns, bp.anderson_m, bp.mix_beta, hist_cnt,\n"
        "                          delta[sg], f_delta[sg], resid[sg], hx[sg], hf[sg], hr[sg]);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if ((bp.mask & 12u) != 0u) {\n"
        "        if (!conv) {\n"
        "            if (lid < m) {\n"
        "                uint ro = lid * 33u;\n"
        "                if (lid < ns) {\n"
        "                    for (uint j = 0u; j <= lid; j++) A[sg][ro + j] = h0_sym[lid * ns + j] - ((lid == j) ? mu : 0.0f);\n"
        "                } else {\n"
        "                    uint i0 = lid - ns;\n"
        "                    for (uint j = 0u; j < ns; j++) A[sg][ro + j] = 0.0f;\n"
        "                    A[sg][ro + i0] = delta[sg][i0];\n"
        "                    for (uint j = 0u; j <= i0; j++) A[sg][ro + ns + j] = -(h0_sym[i0 * ns + j] - ((i0 == j) ? mu : 0.0f));\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sym_eig_sg32(m, lid, 33u, A[sg], d[sg], e[sg], gc[sg], gs[sg], meta[sg], true);\n"
        "        } else {\n"
        "            sym_eig_sort_sg32(m, lid, 33u, A[sg], d[sg], meta[sg]);\n"
        "        }\n"
        "    }\n"
        "    float ad = 0.0f;\n"
        "    if (lid < ns) {\n"
        "        float df = delta[sg][lid];\n"
        "        if (!isfinite(df)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        delta_out[s * ns + lid] = df;\n"
        "        ad = fabs(df);\n"
        "    }\n"
        "    float mean_abs = simd_sum(ad) / float(ns);\n"
        "    if (!isfinite(mean_abs) || !isfinite(res_inf)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    if ((bp.mask & 4u) != 0u && lid < m) {\n"
        "        float ev = d[sg][lid];\n"
        "        if (!isfinite(ev)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        evals_out[s * m + lid] = ev;\n"
        "    }\n"
        "    if ((bp.mask & 8u) != 0u && lid < m) {\n"
        "        uint uoff = s * m * m + lid * m;\n"
        "        for (uint r = 0u; r < m; r++) {\n"
        "            float qv = A[sg][r * 33u + lid];\n"
        "            if (!isfinite(qv)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "            evecs_out[uoff + r] = qv;\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if ((bp.mask & 16u) != 0u) {\n"
        "            metrics_out[s * 4u + 0u] = mean_abs;\n"
        "            metrics_out[s * 4u + 1u] = res_inf;\n"
        "            metrics_out[s * 4u + 2u] = float(it_used);\n"
        "            metrics_out[s * 4u + 3u] = conv ? 1.0f : 0.0f;\n"
        "        }\n"
        "        if (conv) atomic_fetch_add_explicit(&st->counts[0], 1u, memory_order_relaxed);\n"
        "        cm_atomic_max_u(&st->max_iters, it_used);\n"
        "        if (bp.want_stats != 0u) {\n"
        "            cm_atomic_add_f(&st->total_u, mean_abs);\n"
        "            cm_atomic_add_f(&st->aux_u, res_inf);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 TG of 64 threads (2 simdgroups) per sweep (17 <= n_sites <= 32, m <= 64)\n"
        "kernel void k_bdg_tg64(\n"
        "    device const float *h0_sym [[buffer(0)]],\n"
        "    device const float *sweeps [[buffer(1)]],\n"
        "    device const float *u_site [[buffer(2)]],\n"
        "    device const float *delta_init [[buffer(3)]],\n"
        "    device float *delta_out [[buffer(4)]],\n"
        "    device float *evals_out [[buffer(5)]],\n"
        "    device float *evecs_out [[buffer(6)]],\n"
        "    device float *metrics_out [[buffer(7)]],\n"
        "    device CmStat *st [[buffer(8)]],\n"
        "    constant CmBdgP &bp [[buffer(9)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint s = bp.s0 + tgid;\n"
        "    if (s >= bp.s1) return;\n"
        "    uint ns = bp.n_sites, m = 2u * ns;\n"
        "    float tf = sweeps[s * 4u + 0u], uf = sweeps[s * 4u + 1u];\n"
        "    float mu = sweeps[s * 4u + 2u], bz = sweeps[s * 4u + 3u];\n"
        "    bool zero_t = (tf == 0.0f);\n"
        "    float two_kbt = 2.0f * bp.k_b * tf;\n"
        "    threadgroup float A[64 * 65];\n"
        "    threadgroup float d[64], e[64], gc[64], gs[64], th[64], sgt[4];\n"
        "    threadgroup float delta[32], f_delta[32], resid[32];\n"
        "    threadgroup float hx[5 * 32], hf[5 * 32], hr[5 * 32];\n"
        "    threadgroup uint meta[2];\n"
        "    if (tid < ns) {\n"
        "        delta[tid] = ((bp.mask & 2u) != 0u) ? delta_init[s * ns + tid] : bp.delta_init;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint hist_cnt = 0u, it_used = 0u;\n"
        "    bool conv = false;\n"
        "    float res_inf = 0.0f;\n"
        "    for (uint it = 0u; it < bp.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        if (tid < m) {\n"
        "            uint ro = tid * 65u;\n"
        "            if (tid < ns) {\n"
        "                for (uint j = 0u; j <= tid; j++) {\n"
        "                    A[ro + j] = h0_sym[tid * ns + j] - ((tid == j) ? mu : 0.0f);\n"
        "                }\n"
        "            } else {\n"
        "                uint i0 = tid - ns;\n"
        "                for (uint j = 0u; j < ns; j++) A[ro + j] = 0.0f;\n"
        "                A[ro + i0] = delta[i0];\n"
        "                for (uint j = 0u; j <= i0; j++) {\n"
        "                    A[ro + ns + j] = -(h0_sym[i0 * ns + j] - ((i0 == j) ? mu : 0.0f));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sym_eig_tg64(m, tid, 65u, A, d, e, gc, gs, sgt, meta, false);\n"
        "        if (tid < m) th[tid] = bdg_th_f(d[tid], bz, two_kbt, zero_t);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float ar = 0.0f;\n"
        "        if (tid < ns) {\n"
        "            float ui_eff = 0.5f * uf * u_site[tid];\n"
        "            float acc = 0.0f;\n"
        "            if (ui_eff != 0.0f) {\n"
        "                uint ru = tid * 65u, rv = (tid + ns) * 65u;\n"
        "                for (uint n = 0u; n < m; n++) {\n"
        "                    acc += (A[ru + n] * A[rv + n]) * th[n];\n"
        "                }\n"
        "            }\n"
        "            float fn = ui_eff * acc;\n"
        "            f_delta[tid] = fn;\n"
        "            float rv = fn - delta[tid];\n"
        "            resid[tid] = rv;\n"
        "            ar = isfinite(rv) ? fabs(rv) : INFINITY;\n"
        "        }\n"
        "        float mloc = simd_max(ar);\n"
        "        if ((tid & 31u) == 0u) sgt[2u + (tid >> 5u)] = mloc;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        res_inf = (!isfinite(sgt[2]) || !isfinite(sgt[3])) ? INFINITY : (sgt[2] > sgt[3] ? sgt[2] : sgt[3]);\n"
        "        if (res_inf <= bp.tol) {\n"
        "            if (tid < ns) delta[tid] = f_delta[tid];\n"
        "            conv = true;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            break;\n"
        "        }\n"
        "        if (it + 1u == bp.max_iters) {\n"
        "            if (tid < ns) delta[tid] = (1.0f - bp.mix_beta) * delta[tid] + bp.mix_beta * f_delta[tid];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            break;\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            bdg_diis_step(ns, bp.anderson_m, bp.mix_beta, hist_cnt,\n"
        "                          delta, f_delta, resid, hx, hf, hr);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if ((bp.mask & 12u) != 0u) {\n"
        "        if (!conv) {\n"
        "            if (tid < m) {\n"
        "                uint ro = tid * 65u;\n"
        "                if (tid < ns) {\n"
        "                    for (uint j = 0u; j <= tid; j++) A[ro + j] = h0_sym[tid * ns + j] - ((tid == j) ? mu : 0.0f);\n"
        "                } else {\n"
        "                    uint i0 = tid - ns;\n"
        "                    for (uint j = 0u; j < ns; j++) A[ro + j] = 0.0f;\n"
        "                    A[ro + i0] = delta[i0];\n"
        "                    for (uint j = 0u; j <= i0; j++) A[ro + ns + j] = -(h0_sym[i0 * ns + j] - ((i0 == j) ? mu : 0.0f));\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sym_eig_tg64(m, tid, 65u, A, d, e, gc, gs, sgt, meta, true);\n"
        "        } else {\n"
        "            sym_eig_sort_tg64(m, tid, 65u, A, d, meta);\n"
        "        }\n"
        "    }\n"
        "    float ad = 0.0f;\n"
        "    if (tid < ns) {\n"
        "        float df = delta[tid];\n"
        "        if (!isfinite(df)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        delta_out[s * ns + tid] = df;\n"
        "        ad = fabs(df);\n"
        "    }\n"
        "    float mean_abs = tg64_sum_s(ad, tid, sgt, 0u) / float(ns);\n"
        "    if (!isfinite(mean_abs) || !isfinite(res_inf)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "    if ((bp.mask & 4u) != 0u && tid < m) {\n"
        "        float ev = d[tid];\n"
        "        if (!isfinite(ev)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "        evals_out[s * m + tid] = ev;\n"
        "    }\n"
        "    if ((bp.mask & 8u) != 0u && tid < m) {\n"
        "        uint uoff = s * m * m + tid * m;\n"
        "        for (uint r = 0u; r < m; r++) {\n"
        "            float qv = A[r * 65u + tid];\n"
        "            if (!isfinite(qv)) cm_mark_status(st, CM_ST_NONFINITE);\n"
        "            evecs_out[uoff + r] = qv;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if ((bp.mask & 16u) != 0u) {\n"
        "            metrics_out[s * 4u + 0u] = mean_abs;\n"
        "            metrics_out[s * 4u + 1u] = res_inf;\n"
        "            metrics_out[s * 4u + 2u] = float(it_used);\n"
        "            metrics_out[s * 4u + 3u] = conv ? 1.0f : 0.0f;\n"
        "        }\n"
        "        if (conv) atomic_fetch_add_explicit(&st->counts[0], 1u, memory_order_relaxed);\n"
        "        cm_atomic_max_u(&st->max_iters, it_used);\n"
        "        if (bp.want_stats != 0u) {\n"
        "            cm_atomic_add_f(&st->total_u, mean_abs);\n"
        "            cm_atomic_add_f(&st->aux_u, res_inf);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, Scratch Pool & Adaptive HETERO Calibration
// ---------------------------------------------------------------------------

typedef enum cm_kp_id {
    KP_INIT_STAT = 0,
    KP_REDUCE_STATS,
    KP_WRITE_SUMMARY,
    KP_BANDS_VAL,
    KP_BANDS_SG8,
    KP_BANDS_SG16,
    KP_BANDS_SG32,
    KP_CHERN_VAL,
    KP_CHERN_DIAG_M2,
    KP_CHERN_DIAG_SG8,
    KP_CHERN_DIAG_SG16,
    KP_CHERN_LINKS,
    KP_CHERN_PLAQ,
    KP_KPM_VAL,
    KP_KPM_INIT,
    KP_KPM_SPMM_V,
    KP_KPM_STEP,
    KP_KPM_STEP4,
    KP_KPM_MOM_FIN,
    KP_KPM_RECON,
    KP_NEGF_VAL,
    KP_NEGF_SR_SG8,
    KP_NEGF_SR_SG16,
    KP_NEGF_FB_SG8,
    KP_NEGF_FB_SG16,
    KP_NEGF_RGF_SG8,
    KP_NEGF_RGF_SG16,
    KP_PHONON_PREP,
    KP_PHONON_SG8,
    KP_PHONON_SG16,
    KP_PHONON_SG32,
    KP_PHONON_SG8_NOQ,
    KP_PHONON_SG16_NOQ,
    KP_PHONON_SG32_NOQ,
    KP_PHONON_THERMO,
    KP_BDG_PREP,
    KP_BDG_SG32,
    KP_BDG_TG64,
    KP_COUNT
} cm_kp_id;

static const char *const k_cm_kp_names[KP_COUNT] = {
    "k_init_stat",       "k_reduce_stats",  "k_write_summary",
    "k_bands_validate",  "k_bands_sg8",     "k_bands_sg16",
    "k_bands_sg32",      "k_chern_validate","k_chern_diag_m2",
    "k_chern_diag_sg8",  "k_chern_diag_sg16","k_chern_links",
    "k_chern_plaq_reduce","k_kpm_validate", "k_kpm_init",
    "k_kpm_spmm_v",      "k_kpm_step",      "k_kpm_step4",
    "k_kpm_moments_fin", "k_kpm_reconstruct","k_negf_validate",
    "k_negf_sr_sg8",     "k_negf_sr_sg16",  "k_negf_fb_sg8",
    "k_negf_fb_sg16",    "k_negf_rgf_sg8",  "k_negf_rgf_sg16",
    "k_phonon_prep",     "k_phonon_sg8",    "k_phonon_sg16",
    "k_phonon_sg32",     "k_phonon_sg8_noq","k_phonon_sg16_noq",
    "k_phonon_sg32_noq", "k_phonon_thermo", "k_bdg_prep",
    "k_bdg_sg32",        "k_bdg_tg64",
};

typedef struct cm_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[KP_COUNT];
    id<MTLBuffer> dummy_buf;
} cm_gpu_cache;

#define CM_MAX_DEV_CACHES 8u
static pthread_mutex_t g_cm_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static cm_gpu_cache *g_cm_caches[CM_MAX_DEV_CACHES];
static uint32_t g_cm_cache_count = 0u;

static cm_gpu_cache *get_cm_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_cm_cache_lock);
    for (uint32_t i = 0u; i < g_cm_cache_count; i++) {
        if (g_cm_caches[i]->dev == dev) {
            cm_gpu_cache *c = g_cm_caches[i];
            pthread_mutex_unlock(&g_cm_cache_lock);
            return c;
        }
    }
    cm_gpu_cache *c = (cm_gpu_cache *)calloc(1u, sizeof(cm_gpu_cache));
    if (c == NULL) {
        pthread_mutex_unlock(&g_cm_cache_lock);
        set_msg(msg, msg_sz, "out of memory allocating Metal cache");
        return NULL;
    }
    c->dev = dev;

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:96000u];
        [src appendString:condmat_msl_part1()];
        [src appendString:condmat_msl_part2()];
        [src appendString:condmat_msl_part3()];
        [src appendString:condmat_msl_part4()];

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
            pthread_mutex_unlock(&g_cm_cache_lock);
            return NULL;
        }
        for (uint32_t k = 0u; k < KP_COUNT; k++) {
            NSString *fn = [NSString stringWithUTF8String:k_cm_kp_names[k]];
            id<MTLFunction> f = [c->lib newFunctionWithName:fn];
            if (f == nil) {
                char buf[128];
                snprintf(buf, sizeof buf, "missing Metal kernel %s",
                         k_cm_kp_names[k]);
                set_msg(msg, msg_sz, buf);
                free(c);
                pthread_mutex_unlock(&g_cm_cache_lock);
                return NULL;
            }
            c->pso[k] = [dev newComputePipelineStateWithFunction:f error:&err];
            if (c->pso[k] == nil) {
                set_msg(msg, msg_sz,
                        err != nil ? err.localizedDescription.UTF8String
                                   : "pipeline creation failed");
                free(c);
                pthread_mutex_unlock(&g_cm_cache_lock);
                return NULL;
            }
        }
        c->dummy_buf =
            [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        if (c->dummy_buf == nil) {
            set_msg(msg, msg_sz, "failed to allocate Metal dummy buffer");
            free(c);
            pthread_mutex_unlock(&g_cm_cache_lock);
            return NULL;
        }
    }

    if (g_cm_cache_count < CM_MAX_DEV_CACHES) {
        g_cm_caches[g_cm_cache_count++] = c;
    }
    pthread_mutex_unlock(&g_cm_cache_lock);
    return c;
}

typedef enum cm_sh_slot {
    SH_STAT = 0,
    SH_KPM_G = 1,
    SH_THERMO = 2,
    SH_COUNT
} cm_sh_slot;

typedef enum cm_pv_slot {
    PV_A = 0,
    PV_B,
    PV_C,
    PV_D,
    PV_E,
    PV_F,
    PV_COUNT
} cm_pv_slot;

@interface BmCondmatScratch : NSObject {
  @public
    id<MTLBuffer> _sh[SH_COUNT];
    size_t _sh_sz[SH_COUNT];
    id<MTLBuffer> _pv[PV_COUNT];
    size_t _pv_sz[PV_COUNT];
    size_t _pv_total;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
- (BOOL)ensureSharedSlot:(cm_sh_slot)slot
                  device:(id<MTLDevice>)dev
                   bytes:(size_t)bytes;
- (BOOL)ensurePrivSlot:(cm_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes;
@end

@implementation BmCondmatScratch
- (BOOL)ensureSharedSlot:(cm_sh_slot)slot
                  device:(id<MTLDevice>)dev
                   bytes:(size_t)bytes
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    if (_sh[slot] != nil && _sh_sz[slot] >= bytes) return YES;
    id<MTLBuffer> nb =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (nb == nil) return NO;
    _sh[slot] = nb;
    _sh_sz[slot] = bytes;
    return YES;
}
- (BOOL)ensurePrivSlot:(cm_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    if (_pv[slot] != nil && _pv_sz[slot] >= bytes) return YES;
    size_t delta = bytes - _pv_sz[slot];
    if (_pv_total + delta > CM_SCRATCH_MAX_TOTAL) return NO;
    id<MTLBuffer> nb =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (nb == nil) return NO;
    _pv[slot] = nb;
    _pv_total += delta;
    _pv_sz[slot] = bytes;
    return YES;
}
@end

@interface BmCondmatScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCondmatScratch *> *_free;
}
- (BmCondmatScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCondmatScratch *)sc;
@end

@implementation BmCondmatScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [NSMutableArray arrayWithCapacity:CM_POOL_KEEP];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmCondmatScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmCondmatScratch *found = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmCondmatScratch *c = _free[i];
        if (c.doneEvent.signaledValue >= c.doneSig) {
            found = c;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (found != nil) return found;

    BmCondmatScratch *sc = [[BmCondmatScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = [dev newSharedEvent];
    sc.doneSig = 0ull;
    if (sc.doneEvent == nil ||
        ![sc ensureSharedSlot:SH_STAT device:dev bytes:sizeof(CmStatHost)]) {
        return nil;
    }
    return sc;
}
- (void)recycle:(BmCondmatScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < CM_POOL_KEEP) {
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

typedef enum cm_hop_id {
    HOP_BANDS = 0,
    HOP_CHERN,
    HOP_NEGF,
    HOP_PHONON,
    HOP_BDG,
    HOP_COUNT
} cm_hop_id;

#define CM_CAL_SLOTS 16u

typedef struct cm_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t audit_arm;
    double frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
} cm_hetero_track;

struct bm_gpu_condmat {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    cm_gpu_cache *cache;
    BmCondmatScratchPool *pool;
    bm_condmat_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    cm_hetero_track cal[HOP_COUNT][CM_CAL_SLOTS];
    uint32_t cal_rr[HOP_COUNT];
};

static uint64_t cm_shape_key(uint32_t op, uint64_t a, uint64_t b, uint64_t c,
                             uint64_t d)
{
    uint64_t h = ((uint64_t)op + 1ull) * 0x9E3779B97F4A7C15ull;
    h ^= a + 0xBF58476D1CE4E5B9ull + (h << 6) + (h >> 2);
    h ^= b + 0x94D049BB133111EBull + (h << 6) + (h >> 2);
    h ^= c + 0x517CC1B727220A95ull + (h << 6) + (h >> 2);
    h ^= d + 0x2545F4914F6CDD1Dull + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static cm_hetero_track *hetero_find_locked(bm_gpu_condmat *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    cm_hetero_track *tbl = ctx->cal[op];
    for (uint32_t i = 0u; i < CM_CAL_SLOTS; i++) {
        if (tbl[i].key == key) return &tbl[i];
    }
    for (uint32_t i = 0u; i < CM_CAL_SLOTS; i++) {
        if (tbl[i].key == 0ull) {
            memset(&tbl[i], 0, sizeof tbl[i]);
            tbl[i].key = key;
            tbl[i].frac = init_frac;
            return &tbl[i];
        }
    }
    uint32_t idx = ctx->cal_rr[op]++ & (CM_CAL_SLOTS - 1u);
    memset(&tbl[idx], 0, sizeof tbl[idx]);
    tbl[idx].key = key;
    tbl[idx].frac = init_frac;
    return &tbl[idx];
}

// The cheaper of the two arms alone, or 0 when neither has been measured. An arm
// whose whole run is slower than this cannot help any split of the two.
static double hetero_best_arm_ns(const cm_hetero_track *tr)
{
    double best = 0.0;
    if (tr->cpu_alone_ns > 0.0) best = tr->cpu_alone_ns;
    if (tr->gpu_alone_ns > 0.0 && (best <= 0.0 || tr->gpu_alone_ns < best)) {
        best = tr->gpu_alone_ns;
    }
    return best;
}

// The split that makes the two arms finish together, from the whole-input times
// already measured. A split can only beat the faster arm near the point where
// both arms finish at the same moment, so that is the one split worth measuring.
static double hetero_equal_frac(const cm_hetero_track *tr, double fallback)
{
    if (tr->cpu_alone_ns <= 0.0 || tr->gpu_alone_ns <= 0.0) return fallback;
    double f = tr->cpu_alone_ns / (tr->cpu_alone_ns + tr->gpu_alone_ns);
    if (f <= 0.0) return fallback;
    if (f > CM_HETERO_MAX_FRAC) f = CM_HETERO_MAX_FRAC;
    return f;
}

static double hetero_choose_frac(bm_gpu_condmat *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out,
                                 int *has_override_out)
{
    *is_probe_out = 0;
    *has_override_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        *has_override_out = 1;
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    cm_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    int cpu_strong = (tr->gpu_rate > 0.0 && tr->cpu_rate >= 0.35 * tr->gpu_rate);
    // Measure the two arms before trusting any split, cheapest first. The
    // record keeps the better of the two samples of each arm, so neither arm is
    // judged by its cold start: the first GPU call of a shape compiles the
    // pipeline, the first CPU call spins the pool up. A fifth call measures the
    // split of them, which is the only way to see a split beat both arms.
    if (c == 0u) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (c == 1u || c == 2u) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (c == 3u) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (c == 4u) {
        *is_probe_out = 1;
        f = hetero_equal_frac(tr, init_frac);
    } else if (c == 5u) {
        // The split pays the same cold-start penalty the arms do: its first run
        // of a shape warms the CPU pool's partial-range path, so it looks far
        // worse than it settles at. Sample it twice when it is still close
        // enough to the winning arm to matter, and let the record keep the
        // better of the two. Only a split that could still win earns the second
        // call: re-sampling one that is already 1.9x behind costs a whole input
        // on the rows where the GPU wins outright, which is 128x32x2 and
        // 64x32x2 at load 60 where every probe is a real call.
        double best = hetero_best_arm_ns(tr);
        if (tr->split_wall_ns > 0.0 && best > 0.0 &&
            tr->split_wall_ns * CM_HETERO_SPLIT_TOL <= best) {
            *is_probe_out = 1;
            f = hetero_equal_frac(tr, init_frac);
        }
    } else if (c == CM_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (CM_HETERO_WINDOW - 1u)) == 0u) {
        if (tr->split_wall_ns <= 0.0) {
            *is_probe_out = 1;
            f = (f <= 0.0) ? 1.0 : (cpu_strong ? 0.0 : 1.0);
        } else if (f <= 0.0) {
            // Refreshing the arm this fraction committed to lets the record
            // below move the fraction when the machine has got busier.
            *is_probe_out = 2;
            f = 0.0;
        } else if (f >= 1.0) {
            *is_probe_out = 2;
            f = 1.0;
        } else {
            *is_probe_out = 1;
            double pf = init_frac;
            if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
                pf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
            }
            if (pf < 0.85) pf = 0.85;
            if (pf > CM_HETERO_MAX_FRAC) pf = CM_HETERO_MAX_FRAC;
            f = pf;
        }
    } else if ((c & (CM_HETERO_WINDOW - 1u)) == CM_HETERO_ALONE_TICK) {
        if (tr->split_wall_ns > 0.0) {
            if (f >= 0.72 || (!cpu_strong && f >= 0.40)) {
                *is_probe_out = 2;
                f = 1.0;
            } else if (f > 0.0 && f <= 0.20 && cpu_strong) {
                *is_probe_out = 2;
                f = 0.0;
            } else {
                // An interior split is refreshed every window, but the arm it has
                // to beat is not: without this a split measured on an idle machine
                // keeps winning after the machine has got busy, which is worth
                // 1.3x on bands 33x32x4 under 12 spinners. Measure the competitor
                // alone here so the record can move the fraction back to it.
                *is_probe_out = 2;
                f = (tr->cpu_alone_ns > 0.0 &&
                     (tr->gpu_alone_ns <= 0.0 ||
                      tr->cpu_alone_ns <= tr->gpu_alone_ns)) ? 0.0 : 1.0;
            }
        }
    } else if ((c == CM_HETERO_AUDIT1 || c == CM_HETERO_AUDIT2) &&
               (f <= 0.0 || f >= 1.0)) {
        // A fraction committed to one arm on its first two samples dies with the
        // process, and those two samples can be taken while the machine is busy:
        // a GPU-alone sample 3x its steady cost turns bands 33x32x4 into CPU-only
        // for the rest of the run, which is 40% slower than the GPU. Re-measure
        // one arm here and the other one call later, alternating, so the record's
        // best-of sample rule can bring the fraction back. Only a committed
        // fraction is audited: a real split is already smoothed by the rates.
        *is_probe_out = 2;
        f = (tr->audit_arm & 1u) ? 1.0 : 0.0;
        tr->audit_arm++;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_condmat *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    cm_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            if (tr->gpu_rate <= 0.0 ||
                r > tr->gpu_rate * CM_HETERO_SNAP_RATIO ||
                tr->gpu_rate > r * CM_HETERO_SNAP_RATIO) {
                tr->gpu_rate = r;
            } else {
                tr->gpu_rate = (1.0 - CM_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               CM_HETERO_RATE_ALPHA * r;
            }
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - CM_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->split_wall_ns <= 0.0 && tr->cpu_alone_ns > 0.0) {
            tr->frac = (tr->gpu_alone_ns <= tr->cpu_alone_ns) ? 1.0 : 0.0;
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
                               : (1.0 - CM_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     CM_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - CM_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0) {
            tr->frac = (tr->cpu_alone_ns < tr->gpu_alone_ns) ? 0.0 : 1.0;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    if (tr->split_wall_ns <= 0.0 || wall_ns < tr->split_wall_ns * 0.9) {
        tr->split_wall_ns = wall_ns;
    } else {
        tr->split_wall_ns = 0.5 * tr->split_wall_ns + 0.5 * wall_ns;
    }
    double oh = (double)CM_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns + 0.7 * oh;
        if (wall_ns > c_ns * 1.05 && wall_ns > eff_g) eff_g = wall_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * CM_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * CM_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - CM_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           CM_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * CM_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * CM_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - CM_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           CM_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        // Decide from the whole-input times, not the per-item rates. An arm
        // whose whole run is slower than the other arm's cannot help any split
        // whatever its per-item rate says: on a floor-dominated GPU the rate
        // measured over a small share looks excellent while the floor alone
        // already costs more than the winning arm's whole run. Pick the
        // cheapest thing actually measured, and express it as a fraction of 0
        // or 1 rather than clamping it into a band.
        double best = hetero_best_arm_ns(tr);
        int best_arm = 0;   // 0 = split, 1 = CPU alone, 2 = GPU alone
        if (tr->cpu_alone_ns > 0.0 &&
            (tr->gpu_alone_ns <= 0.0 || tr->cpu_alone_ns <= tr->gpu_alone_ns)) {
            best_arm = 1;
        } else if (tr->gpu_alone_ns > 0.0) {
            best_arm = 2;
        }
        // Decide the arms first, and only then let a split displace the winner.
        // An arm has to beat the other arm by a wide margin to take the whole
        // call. Closer than this the choice turns on two cold samples and the row
        // has nothing to gain: on chern 32 sweeps the split planner cannot produce
        // an interior split at all, so the call is binary, and the GPU-alone
        // sample reads up to 1.6x the steady cost of the same GPU work, which
        // measures the CPU 1.62x ahead of the GPU where the two are level. A tie
        // keeps the GPU, which is where init_frac >= 0.5 sends every condmat op on
        // the first call, which is base's route for a floor-dominated op, and which
        // is the arm that survives CPU contention. Every row this leaves able to
        // move to one arm wins by 2.7x or more.
        if (best_arm != 0 && tr->cpu_alone_ns > 0.0 && tr->gpu_alone_ns > 0.0) {
            double lo = fmin(tr->cpu_alone_ns, tr->gpu_alone_ns);
            double hi = fmax(tr->cpu_alone_ns, tr->gpu_alone_ns);
            if (hi <= lo * CM_HETERO_ARM_TIE) best_arm = 2;
        }
        // A split buys overlap that neither arm alone can have, so it can still be
        // the right answer where the arms are level — on bands 16x32x4 the
        // converged split is 1,240 us against 1,714 us for the GPU alone. But it
        // has to beat the chosen arm outright to take the call: keeping a split
        // that merely ties is what base already does on bands 33x32x4 and 64x32x2,
        // where its planner puts every item on the GPU (gi = 33/64, ci = 0), so a
        // split that measures level with GPU-alone there is worse than base. Under
        // CPU contention it is much worse, because the CPU share of a split is the
        // part that slows down while GPU-alone is untouched: at load 28 a 20/13
        // split of bands 33x32x4 reads 1,750 us against 1,350 us for GPU-alone.
        // The window tick re-measures the losing arm so the choice can follow load.
        if (best > 0.0 && tr->split_wall_ns > 0.0) {
            double tol = (best_arm == 2) ? CM_HETERO_GPU_SPLIT_TOL
                                         : CM_HETERO_SPLIT_TOL;
            if (tr->split_wall_ns * tol <= best) best_arm = 0;
        }
        if (best_arm == 1) {
            tr->frac = 0.0;
        } else if (best_arm == 2) {
            tr->frac = 1.0;
        } else if (nf < CM_HETERO_MIN_FRAC) {
            // Past the floor the estimate is dominated by the CPU, so do not
            // park at MIN_FRAC: hand the whole call to the CPU.
            tr->frac = (nf < 0.5 * CM_HETERO_MIN_FRAC) ? 0.0 : CM_HETERO_MIN_FRAC;
        } else if (nf > CM_HETERO_MAX_FRAC) {
            tr->frac = (nf > 0.5 * (1.0 + CM_HETERO_MAX_FRAC))
                           ? 1.0
                           : CM_HETERO_MAX_FRAC;
        } else if (fabs(nf - tr->frac) >= CM_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static bm_status wait_cb_spin(id<MTLCommandBuffer> cb, BmCondmatScratch *sc,
                              uint64_t sig, double *gpu_ns_out)
{
    uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > CM_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (gpu_ns_out != NULL) {
        [cb waitUntilCompleted];
        double dt_s = cb.GPUEndTime - cb.GPUStartTime;
        *gpu_ns_out = (dt_s > 0.0 && isfinite(dt_s)) ? (dt_s * 1e9) : 0.0;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Lifecycle: Create / Free / Set Split
// ---------------------------------------------------------------------------

bm_status bm_gpu_condmat_create(void *device, void *queue, bm_condmat_mode mode,
                                bm_gpu_condmat **out, char *message,
                                size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_condmat_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev =
        device != NULL ? (__bridge id<MTLDevice>)device : MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        set_msg(message, message_size, "no Metal device available");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q =
        queue != NULL ? (__bridge id<MTLCommandQueue>)queue : [dev newCommandQueue];
    if (q == nil || q.device != dev) {
        set_msg(message, message_size, "invalid or unavailable Metal command queue");
        return BM_ERR_ARG;
    }
    cm_gpu_cache *cache = get_cm_cache(dev, message, message_size);
    if (cache == NULL) return BM_ERR_METAL;
    BmCondmatScratchPool *pool = [[BmCondmatScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory allocating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_condmat *ctx = (bm_gpu_condmat *)calloc(1u, sizeof(bm_gpu_condmat));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating bm_gpu_condmat");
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

void bm_gpu_condmat_free(bm_gpu_condmat *ctx)
{
    if (ctx == NULL) return;
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    pthread_mutex_destroy(&ctx->cal_lock);
    free(ctx);
}

bm_status bm_gpu_condmat_set_split(bm_gpu_condmat *ctx, float gpu_frac)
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

static bm_status validate_bands_bufs(
    bm_gpu_condmat *ctx, bm_condmat_buf kpts_in, bm_condmat_buf rvecs_in,
    bm_condmat_buf h_r_in, bm_condmat_buf evals_out, bm_condmat_buf vel_out,
    bm_condmat_buf evecs_out, bm_condmat_buf summary,
    const bm_condmat_bands_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_condmat_bands_params_check(params);
    if (st != BM_OK) return st;
    const size_t nk = params->n_kpts, m = params->n_orb, nr = params->n_rvecs;
    const size_t b_k = nk * 3u * sizeof(float);
    const size_t b_r = nr * 3u * sizeof(float);
    const size_t b_h = nr * m * m * 2u * sizeof(float);
    const size_t b_e = nk * m * sizeof(float);
    const size_t b_v = nk * m * 3u * sizeof(float);
    const size_t b_u = nk * m * m * 2u * sizeof(float);

    id<MTLBuffer> bk = (__bridge id<MTLBuffer>)kpts_in.buf;
    id<MTLBuffer> br = (__bridge id<MTLBuffer>)rvecs_in.buf;
    id<MTLBuffer> bh = (__bridge id<MTLBuffer>)h_r_in.buf;
    id<MTLBuffer> be = (__bridge id<MTLBuffer>)evals_out.buf;
    id<MTLBuffer> bv = (__bridge id<MTLBuffer>)vel_out.buf;
    id<MTLBuffer> bu = (__bridge id<MTLBuffer>)evecs_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, bk, kpts_in.off, b_k) ||
        !check_range(ctx->dev, br, rvecs_in.off, b_r) ||
        !check_range(ctx->dev, bh, h_r_in.off, b_h) ||
        !check_range(ctx->dev, be, evals_out.off, b_e) ||
        (bv != nil && !check_range(ctx->dev, bv, vel_out.off, b_v)) ||
        (bu != nil && !check_range(ctx->dev, bu, evecs_out.off, b_u)) ||
        (bs != nil && !check_range(ctx->dev, bs, summary.off, CM_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cm_mtl_range ins[3] = {
        {bk, kpts_in.off, b_k},
        {br, rvecs_in.off, b_r},
        {bh, h_r_in.off, b_h},
    };
    const cm_mtl_range outs[4] = {
        {be, evals_out.off, b_e},
        {bv, vel_out.off, bv != nil ? b_v : 0u},
        {bu, evecs_out.off, bu != nil ? b_u : 0u},
        {bs, summary.off, bs != nil ? CM_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bk) || is_private_buf(br) ||
                        is_private_buf(bh) || is_private_buf(be) ||
                        is_private_buf(bv) || is_private_buf(bu) ||
                        is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_chern_bufs(
    bm_gpu_condmat *ctx, bm_condmat_buf rvecs_in, bm_condmat_buf h_r_in,
    bm_condmat_buf gauge_in, bm_condmat_buf chern_out, bm_condmat_buf berry_out,
    bm_condmat_buf wilson_out, bm_condmat_buf summary,
    const bm_condmat_chern_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_condmat_chern_params_check(params);
    if (st != BM_OK) return st;
    const size_t ns = params->n_sweeps;
    const size_t grid = (size_t)params->nx * params->ny;
    const size_t b_r = (size_t)params->n_rvecs * 2u * sizeof(float);
    const size_t b_h = ns * params->n_rvecs * params->n_orb * params->n_orb *
                       2u * sizeof(float);
    const size_t b_g = ns * grid * params->n_occ * sizeof(float);
    const size_t b_c = ns * sizeof(float);
    const size_t b_b = ns * grid * sizeof(float);
    const size_t b_w = ns * params->ny * sizeof(float);

    id<MTLBuffer> br = (__bridge id<MTLBuffer>)rvecs_in.buf;
    id<MTLBuffer> bh = (__bridge id<MTLBuffer>)h_r_in.buf;
    id<MTLBuffer> bg = (__bridge id<MTLBuffer>)gauge_in.buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)chern_out.buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)berry_out.buf;
    id<MTLBuffer> bw = (__bridge id<MTLBuffer>)wilson_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, br, rvecs_in.off, b_r) ||
        !check_range(ctx->dev, bh, h_r_in.off, b_h) ||
        (bg != nil && !check_range(ctx->dev, bg, gauge_in.off, b_g)) ||
        !check_range(ctx->dev, bc, chern_out.off, b_c) ||
        (bb != nil && !check_range(ctx->dev, bb, berry_out.off, b_b)) ||
        (bw != nil && !check_range(ctx->dev, bw, wilson_out.off, b_w)) ||
        (bs != nil && !check_range(ctx->dev, bs, summary.off, CM_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cm_mtl_range ins[3] = {
        {br, rvecs_in.off, b_r},
        {bh, h_r_in.off, b_h},
        {bg, gauge_in.off, bg != nil ? b_g : 0u},
    };
    const cm_mtl_range outs[4] = {
        {bc, chern_out.off, b_c},
        {bb, berry_out.off, bb != nil ? b_b : 0u},
        {bw, wilson_out.off, bw != nil ? b_w : 0u},
        {bs, summary.off, bs != nil ? CM_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(br) || is_private_buf(bh) ||
                        is_private_buf(bg) || is_private_buf(bc) ||
                        is_private_buf(bb) || is_private_buf(bw) ||
                        is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_kpm_bufs(
    bm_gpu_condmat *ctx, bm_condmat_buf row_ptr_in, bm_condmat_buf col_idx_in,
    bm_condmat_buf vals_in, bm_condmat_buf v_vals_in,
    bm_condmat_buf energies_in, bm_condmat_buf moments_out,
    bm_condmat_buf dos_out, bm_condmat_buf cond_out, bm_condmat_buf summary,
    const bm_condmat_kpm_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_condmat_kpm_params_check(params);
    if (st != BM_OK) return st;
    const size_t n = params->n_sites, nnz = params->nnz;
    const size_t m = params->n_moments, ne = params->n_energies;
    const size_t b_rp = (n + 1u) * sizeof(uint32_t);
    const size_t b_ci = nnz * sizeof(uint32_t);
    const size_t b_v = nnz * sizeof(float);
    const size_t b_en = ne * sizeof(float);
    const size_t b_mo = m * sizeof(float);

    id<MTLBuffer> brp = (__bridge id<MTLBuffer>)row_ptr_in.buf;
    id<MTLBuffer> bci = (__bridge id<MTLBuffer>)col_idx_in.buf;
    id<MTLBuffer> bva = (__bridge id<MTLBuffer>)vals_in.buf;
    id<MTLBuffer> bvv = (__bridge id<MTLBuffer>)v_vals_in.buf;
    id<MTLBuffer> ben = (__bridge id<MTLBuffer>)energies_in.buf;
    id<MTLBuffer> bmo = (__bridge id<MTLBuffer>)moments_out.buf;
    id<MTLBuffer> bdo = (__bridge id<MTLBuffer>)dos_out.buf;
    id<MTLBuffer> bco = (__bridge id<MTLBuffer>)cond_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, brp, row_ptr_in.off, b_rp) ||
        !check_range(ctx->dev, bmo, moments_out.off, b_mo) ||
        (nnz > 0u && (!check_range(ctx->dev, bci, col_idx_in.off, b_ci) ||
                      !check_range(ctx->dev, bva, vals_in.off, b_v))) ||
        (bco != nil && nnz > 0u && !check_range(ctx->dev, bvv, v_vals_in.off, b_v)) ||
        ((bdo != nil || bco != nil) &&
         (ne == 0u || !check_range(ctx->dev, ben, energies_in.off, b_en))) ||
        (bdo != nil && !check_range(ctx->dev, bdo, dos_out.off, b_en)) ||
        (bco != nil && !check_range(ctx->dev, bco, cond_out.off, b_en)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, CM_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cm_mtl_range ins[5] = {
        {brp, row_ptr_in.off, b_rp},
        {bci, col_idx_in.off, nnz > 0u ? b_ci : 0u},
        {bva, vals_in.off, nnz > 0u ? b_v : 0u},
        {bvv, v_vals_in.off, (bco != nil && nnz > 0u) ? b_v : 0u},
        {ben, energies_in.off, (bdo != nil || bco != nil) ? b_en : 0u},
    };
    const cm_mtl_range outs[4] = {
        {bmo, moments_out.off, b_mo},
        {bdo, dos_out.off, bdo != nil ? b_en : 0u},
        {bco, cond_out.off, bco != nil ? b_en : 0u},
        {bsm, summary.off, bsm != nil ? CM_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(brp) ||
                        (nnz > 0u && (is_private_buf(bci) || is_private_buf(bva))) ||
                        (bco != nil && nnz > 0u && is_private_buf(bvv)) ||
                        ((bdo != nil || bco != nil) && is_private_buf(ben)) ||
                        is_private_buf(bmo) || is_private_buf(bdo) ||
                        is_private_buf(bco) || is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_negf_bufs(
    bm_gpu_condmat *ctx, bm_condmat_buf energies_in, bm_condmat_buf h0_l_in,
    bm_condmat_buf v_l_in, bm_condmat_buf h0_r_in, bm_condmat_buf v_r_in,
    bm_condmat_buf h_dev_in, bm_condmat_buf v_dev_in,
    bm_condmat_buf disorder_in, bm_condmat_buf trans_out,
    bm_condmat_buf ldos_out, bm_condmat_buf refl_out, bm_condmat_buf summary,
    const bm_condmat_negf_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_condmat_negf_params_check(params);
    if (st != BM_OK) return st;
    const size_t ne = params->n_energies, w = params->n_ch, nl = params->n_layers;
    const size_t b_e = ne * sizeof(float);
    const size_t b_ww = w * w * 2u * sizeof(float);
    const size_t b_hd = nl * b_ww;
    const size_t b_vd = nl > 1u ? (nl - 1u) * b_ww : 0u;
    const size_t b_dis = ne * nl * w * sizeof(float);
    const size_t b_ld = ne * nl * sizeof(float);

    id<MTLBuffer> be = (__bridge id<MTLBuffer>)energies_in.buf;
    id<MTLBuffer> bhl = (__bridge id<MTLBuffer>)h0_l_in.buf;
    id<MTLBuffer> bvl = (__bridge id<MTLBuffer>)v_l_in.buf;
    id<MTLBuffer> bhr = (__bridge id<MTLBuffer>)h0_r_in.buf;
    id<MTLBuffer> bvr = (__bridge id<MTLBuffer>)v_r_in.buf;
    id<MTLBuffer> bhd = (__bridge id<MTLBuffer>)h_dev_in.buf;
    id<MTLBuffer> bvd = (__bridge id<MTLBuffer>)v_dev_in.buf;
    id<MTLBuffer> bdi = (__bridge id<MTLBuffer>)disorder_in.buf;
    id<MTLBuffer> btr = (__bridge id<MTLBuffer>)trans_out.buf;
    id<MTLBuffer> bld = (__bridge id<MTLBuffer>)ldos_out.buf;
    id<MTLBuffer> brf = (__bridge id<MTLBuffer>)refl_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, be, energies_in.off, b_e) ||
        !check_range(ctx->dev, bhl, h0_l_in.off, b_ww) ||
        !check_range(ctx->dev, bvl, v_l_in.off, b_ww) ||
        !check_range(ctx->dev, bhr, h0_r_in.off, b_ww) ||
        !check_range(ctx->dev, bvr, v_r_in.off, b_ww) ||
        !check_range(ctx->dev, bhd, h_dev_in.off, b_hd) ||
        (nl > 1u && !check_range(ctx->dev, bvd, v_dev_in.off, b_vd)) ||
        (bdi != nil && !check_range(ctx->dev, bdi, disorder_in.off, b_dis)) ||
        !check_range(ctx->dev, btr, trans_out.off, b_e) ||
        (bld != nil && !check_range(ctx->dev, bld, ldos_out.off, b_ld)) ||
        (brf != nil && !check_range(ctx->dev, brf, refl_out.off, b_e)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, CM_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cm_mtl_range ins[8] = {
        {be, energies_in.off, b_e},
        {bhl, h0_l_in.off, b_ww},
        {bvl, v_l_in.off, b_ww},
        {bhr, h0_r_in.off, b_ww},
        {bvr, v_r_in.off, b_ww},
        {bhd, h_dev_in.off, b_hd},
        {bvd, v_dev_in.off, nl > 1u ? b_vd : 0u},
        {bdi, disorder_in.off, bdi != nil ? b_dis : 0u},
    };
    const cm_mtl_range outs[4] = {
        {btr, trans_out.off, b_e},
        {bld, ldos_out.off, bld != nil ? b_ld : 0u},
        {brf, refl_out.off, brf != nil ? b_e : 0u},
        {bsm, summary.off, bsm != nil ? CM_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 8u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(be) || is_private_buf(bhl) ||
                        is_private_buf(bvl) || is_private_buf(bhr) ||
                        is_private_buf(bvr) || is_private_buf(bhd) ||
                        (nl > 1u && is_private_buf(bvd)) ||
                        is_private_buf(bdi) || is_private_buf(btr) ||
                        is_private_buf(bld) || is_private_buf(brf) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_phonon_bufs(
    bm_gpu_condmat *ctx, bm_condmat_buf qpts_in, bm_condmat_buf rvecs_in,
    bm_condmat_buf fc_in, bm_condmat_buf masses_in, bm_condmat_buf temps_in,
    bm_condmat_buf omega_out, bm_condmat_buf pol_out, bm_condmat_buf thermo_out,
    bm_condmat_buf summary, const bm_condmat_phonon_params *params,
    int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_condmat_phonon_params_check(params);
    if (st != BM_OK) return st;
    const size_t nq = params->n_qpts, nr = params->n_rvecs;
    const size_t nm = (size_t)params->n_atoms * params->dof;
    const size_t nt = params->n_temps;
    const size_t b_q = nq * 3u * sizeof(float);
    const size_t b_r = nr * 3u * sizeof(float);
    const size_t b_fc = nr * nm * nm * sizeof(float);
    const size_t b_m = (size_t)params->n_atoms * sizeof(float);
    const size_t b_t = nt * sizeof(float);
    const size_t b_om = nq * nm * sizeof(float);
    const size_t b_pl = nq * nm * nm * 2u * sizeof(float);
    const size_t b_th = nt * 4u * sizeof(float);

    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)qpts_in.buf;
    id<MTLBuffer> br = (__bridge id<MTLBuffer>)rvecs_in.buf;
    id<MTLBuffer> bfc = (__bridge id<MTLBuffer>)fc_in.buf;
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)masses_in.buf;
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)temps_in.buf;
    id<MTLBuffer> bom = (__bridge id<MTLBuffer>)omega_out.buf;
    id<MTLBuffer> bpl = (__bridge id<MTLBuffer>)pol_out.buf;
    id<MTLBuffer> bth = (__bridge id<MTLBuffer>)thermo_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, bq, qpts_in.off, b_q) ||
        !check_range(ctx->dev, br, rvecs_in.off, b_r) ||
        !check_range(ctx->dev, bfc, fc_in.off, b_fc) ||
        !check_range(ctx->dev, bm, masses_in.off, b_m) ||
        !check_range(ctx->dev, bom, omega_out.off, b_om) ||
        (bpl != nil && !check_range(ctx->dev, bpl, pol_out.off, b_pl)) ||
        (bth != nil && (nt == 0u || !check_range(ctx->dev, bt, temps_in.off, b_t) ||
                        !check_range(ctx->dev, bth, thermo_out.off, b_th))) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, CM_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cm_mtl_range ins[5] = {
        {bq, qpts_in.off, b_q},
        {br, rvecs_in.off, b_r},
        {bfc, fc_in.off, b_fc},
        {bm, masses_in.off, b_m},
        {bt, temps_in.off, bth != nil ? b_t : 0u},
    };
    const cm_mtl_range outs[4] = {
        {bom, omega_out.off, b_om},
        {bpl, pol_out.off, bpl != nil ? b_pl : 0u},
        {bth, thermo_out.off, bth != nil ? b_th : 0u},
        {bsm, summary.off, bsm != nil ? CM_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bq) || is_private_buf(br) ||
                        is_private_buf(bfc) || is_private_buf(bm) ||
                        (bth != nil && is_private_buf(bt)) ||
                        is_private_buf(bom) || is_private_buf(bpl) ||
                        is_private_buf(bth) || is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_bdg_bufs(
    bm_gpu_condmat *ctx, bm_condmat_buf h0_in, bm_condmat_buf sweeps_in,
    bm_condmat_buf u_site_in, bm_condmat_buf delta_init_in,
    bm_condmat_buf delta_out, bm_condmat_buf evals_out,
    bm_condmat_buf evecs_out, bm_condmat_buf metrics_out,
    bm_condmat_buf summary, const bm_condmat_bdg_params *params,
    int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_condmat_bdg_params_check(params);
    if (st != BM_OK) return st;
    const size_t b = params->n_sweeps, ns = params->n_sites, m = 2u * ns;
    const size_t b_h0 = ns * ns * sizeof(float);
    const size_t b_sw = b * 4u * sizeof(float);
    const size_t b_us = ns * sizeof(float);
    const size_t b_de = b * ns * sizeof(float);
    const size_t b_ev = b * m * sizeof(float);
    const size_t b_ec = b * m * m * sizeof(float);

    id<MTLBuffer> bh0 = (__bridge id<MTLBuffer>)h0_in.buf;
    id<MTLBuffer> bsw = (__bridge id<MTLBuffer>)sweeps_in.buf;
    id<MTLBuffer> bus = (__bridge id<MTLBuffer>)u_site_in.buf;
    id<MTLBuffer> bdi = (__bridge id<MTLBuffer>)delta_init_in.buf;
    id<MTLBuffer> bdo = (__bridge id<MTLBuffer>)delta_out.buf;
    id<MTLBuffer> bev = (__bridge id<MTLBuffer>)evals_out.buf;
    id<MTLBuffer> bec = (__bridge id<MTLBuffer>)evecs_out.buf;
    id<MTLBuffer> bme = (__bridge id<MTLBuffer>)metrics_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, bh0, h0_in.off, b_h0) ||
        !check_range(ctx->dev, bsw, sweeps_in.off, b_sw) ||
        (bus != nil && !check_range(ctx->dev, bus, u_site_in.off, b_us)) ||
        (bdi != nil && !check_range(ctx->dev, bdi, delta_init_in.off, b_de)) ||
        !check_range(ctx->dev, bdo, delta_out.off, b_de) ||
        (bev != nil && !check_range(ctx->dev, bev, evals_out.off, b_ev)) ||
        (bec != nil && !check_range(ctx->dev, bec, evecs_out.off, b_ec)) ||
        (bme != nil && !check_range(ctx->dev, bme, metrics_out.off, b_sw)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, CM_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cm_mtl_range ins[4] = {
        {bh0, h0_in.off, b_h0},
        {bsw, sweeps_in.off, b_sw},
        {bus, u_site_in.off, bus != nil ? b_us : 0u},
        {bdi, delta_init_in.off, bdi != nil ? b_de : 0u},
    };
    const cm_mtl_range outs[5] = {
        {bdo, delta_out.off, b_de},
        {bev, evals_out.off, bev != nil ? b_ev : 0u},
        {bec, evecs_out.off, bec != nil ? b_ec : 0u},
        {bme, metrics_out.off, bme != nil ? b_sw : 0u},
        {bsm, summary.off, bsm != nil ? CM_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bh0) || is_private_buf(bsw) ||
                        is_private_buf(bus) || is_private_buf(bdi) ||
                        is_private_buf(bdo) || is_private_buf(bev) ||
                        is_private_buf(bec) || is_private_buf(bme) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoders
// ---------------------------------------------------------------------------

static void encode_init_stat(id<MTLComputeCommandEncoder> enc,
                             cm_gpu_cache *cache, id<MTLBuffer> stat_buf)
{
    [enc setComputePipelineState:cache->pso[KP_INIT_STAT]];
    [enc setBuffer:stat_buf offset:0u atIndex:0u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void encode_reduce_stats(id<MTLComputeCommandEncoder> enc,
                                cm_gpu_cache *cache, id<MTLBuffer> arr,
                                size_t arr_off, uint32_t count,
                                id<MTLBuffer> stat_buf)
{
    CmRedP rp = {count, 0u, 0u, 0u};
    [enc setComputePipelineState:cache->pso[KP_REDUCE_STATS]];
    [enc setBuffer:arr offset:arr_off atIndex:0u];
    [enc setBuffer:stat_buf offset:0u atIndex:1u];
    [enc setBytes:&rp length:sizeof rp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void encode_write_summary(id<MTLComputeCommandEncoder> enc,
                                 cm_gpu_cache *cache, id<MTLBuffer> stat_buf,
                                 bm_condmat_buf summary, const CmSumP *sp)
{
    if (summary.buf == NULL) return;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
    [enc setComputePipelineState:cache->pso[KP_WRITE_SUMMARY]];
    [enc setBuffer:stat_buf offset:0u atIndex:0u];
    [enc setBuffer:sb offset:summary.off atIndex:1u];
    [enc setBytes:sp length:sizeof(*sp) atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static bm_status encode_bands_range(
    bm_gpu_condmat *ctx, id<MTLCommandBuffer> mcb, BmCondmatScratch *sc,
    bm_condmat_buf kpts_in, bm_condmat_buf rvecs_in, bm_condmat_buf h_r_in,
    bm_condmat_buf evals_out, bm_condmat_buf vel_out, bm_condmat_buf evecs_out,
    bm_condmat_buf summary, const bm_condmat_bands_params *params, uint32_t k0,
    uint32_t k1, int want_stats, int host_init_stat)
{
    const uint32_t nk = k1 - k0;
    const uint32_t m = params->n_orb;
    CmBandsP bp;
    memset(&bp, 0, sizeof bp);
    bp.n_kpts = params->n_kpts;
    bp.n_orb = m;
    bp.n_rvecs = params->n_rvecs;
    bp.k0 = k0;
    bp.k1 = k1;
    bp.fermi_energy = params->fermi_energy;
    bp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (vel_out.buf != NULL) bp.mask |= 1u;
    if (evecs_out.buf != NULL) bp.mask |= 2u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = ctx->cache->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> bk = (__bridge id<MTLBuffer>)kpts_in.buf;
    id<MTLBuffer> br = (__bridge id<MTLBuffer>)rvecs_in.buf;
    id<MTLBuffer> bh = (__bridge id<MTLBuffer>)h_r_in.buf;
    id<MTLBuffer> be = (__bridge id<MTLBuffer>)evals_out.buf;
    id<MTLBuffer> bv = vel_out.buf ? (__bridge id<MTLBuffer>)vel_out.buf : dummy;
    id<MTLBuffer> bu = evecs_out.buf ? (__bridge id<MTLBuffer>)evecs_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(CmStatHost));
    else encode_init_stat(enc, ctx->cache, stat_b);

    [enc setComputePipelineState:ctx->cache->pso[KP_BANDS_VAL]];
    [enc setBuffer:bk offset:kpts_in.off atIndex:0u];
    [enc setBuffer:br offset:rvecs_in.off atIndex:1u];
    [enc setBuffer:bh offset:h_r_in.off atIndex:2u];
    [enc setBuffer:stat_b offset:0u atIndex:3u];
    [enc setBytes:&bp length:sizeof bp atIndex:4u];
    uint32_t vtgs = div_up(nk * 3u + params->n_rvecs * m * m * 2u, 256u);
    if (vtgs > 256u) vtgs = 256u;
    if (vtgs < 1u) vtgs = 1u;
    [enc dispatchThreadgroups:MTLSizeMake(vtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    cm_kp_id kp;
    uint32_t items_per_tg, t_per_tg;
    if (m <= 8u) {
        kp = KP_BANDS_SG8; items_per_tg = 8u; t_per_tg = 64u;
    } else if (m <= 16u) {
        kp = KP_BANDS_SG16; items_per_tg = 4u; t_per_tg = 64u;
    } else {
        kp = KP_BANDS_SG32; items_per_tg = 1u; t_per_tg = 32u;
    }
    [enc setComputePipelineState:ctx->cache->pso[kp]];
    [enc setBuffer:bk offset:kpts_in.off atIndex:0u];
    [enc setBuffer:br offset:rvecs_in.off atIndex:1u];
    [enc setBuffer:bh offset:h_r_in.off atIndex:2u];
    [enc setBuffer:be offset:evals_out.off atIndex:3u];
    [enc setBuffer:bv offset:vel_out.buf ? vel_out.off : 0u atIndex:4u];
    [enc setBuffer:bu offset:evecs_out.buf ? evecs_out.off : 0u atIndex:5u];
    [enc setBuffer:stat_b offset:0u atIndex:6u];
    [enc setBytes:&bp length:sizeof bp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nk, items_per_tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(t_per_tg, 1u, 1u)];

    if (want_stats) {
        encode_reduce_stats(enc, ctx->cache, be,
                            evals_out.off + (size_t)k0 * m * sizeof(float),
                            nk * m, stat_b);
    }
    if (summary.buf != NULL) {
        CmSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_rvecs;
        sp.div_tot = nk * m;
        sp.div_aux = nk * m;
        sp.use_counts = 1u;
        encode_write_summary(enc, ctx->cache, stat_b, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_chern_range(
    bm_gpu_condmat *ctx, id<MTLCommandBuffer> mcb, BmCondmatScratch *sc,
    bm_condmat_buf rvecs_in, bm_condmat_buf h_r_in, bm_condmat_buf gauge_in,
    bm_condmat_buf chern_out, bm_condmat_buf berry_out,
    bm_condmat_buf wilson_out, bm_condmat_buf summary,
    const bm_condmat_chern_params *params, uint32_t s0, uint32_t s1,
    int want_stats, int host_init_stat)
{
    const uint32_t ns = s1 - s0;
    const uint32_t grid = params->nx * params->ny;
    const size_t tot_pts = (size_t)ns * grid;
    const size_t u_bytes = tot_pts * params->n_occ * params->n_orb * 2u * sizeof(float);
    const size_t l_bytes = tot_pts * 4u * sizeof(float);
    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:u_bytes] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:l_bytes]) {
        return BM_ERR_MEMORY;
    }

    CmChernP cp;
    memset(&cp, 0, sizeof cp);
    cp.n_sweeps = params->n_sweeps;
    cp.nx = params->nx;
    cp.ny = params->ny;
    cp.n_orb = params->n_orb;
    cp.n_rvecs = params->n_rvecs;
    cp.band_start = params->band_start;
    cp.n_occ = params->n_occ;
    cp.s0 = s0;
    cp.s1 = s1;
    cp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (gauge_in.buf != NULL) cp.mask |= 1u;
    if (berry_out.buf != NULL) cp.mask |= 2u;
    if (wilson_out.buf != NULL) cp.mask |= 4u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = ctx->cache->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> br = (__bridge id<MTLBuffer>)rvecs_in.buf;
    id<MTLBuffer> bh = (__bridge id<MTLBuffer>)h_r_in.buf;
    id<MTLBuffer> bg = gauge_in.buf ? (__bridge id<MTLBuffer>)gauge_in.buf : dummy;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)chern_out.buf;
    id<MTLBuffer> bb = berry_out.buf ? (__bridge id<MTLBuffer>)berry_out.buf : dummy;
    id<MTLBuffer> bw = wilson_out.buf ? (__bridge id<MTLBuffer>)wilson_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(CmStatHost));
    else encode_init_stat(enc, ctx->cache, stat_b);

    [enc setComputePipelineState:ctx->cache->pso[KP_CHERN_VAL]];
    [enc setBuffer:br offset:rvecs_in.off atIndex:0u];
    [enc setBuffer:bh offset:h_r_in.off atIndex:1u];
    [enc setBuffer:bg offset:gauge_in.buf ? gauge_in.off : 0u atIndex:2u];
    [enc setBuffer:stat_b offset:0u atIndex:3u];
    [enc setBytes:&cp length:sizeof cp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(128u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (params->n_orb == 2u) {
        [enc setComputePipelineState:ctx->cache->pso[KP_CHERN_DIAG_M2]];
        [enc setBuffer:br offset:rvecs_in.off atIndex:0u];
        [enc setBuffer:bh offset:h_r_in.off atIndex:1u];
        [enc setBuffer:bg offset:gauge_in.buf ? gauge_in.off : 0u atIndex:2u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
        [enc setBuffer:stat_b offset:0u atIndex:4u];
        [enc setBytes:&cp length:sizeof cp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)tot_pts, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else if (params->n_orb <= 8u) {
        [enc setComputePipelineState:ctx->cache->pso[KP_CHERN_DIAG_SG8]];
        [enc setBuffer:br offset:rvecs_in.off atIndex:0u];
        [enc setBuffer:bh offset:h_r_in.off atIndex:1u];
        [enc setBuffer:bg offset:gauge_in.buf ? gauge_in.off : 0u atIndex:2u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
        [enc setBuffer:stat_b offset:0u atIndex:4u];
        [enc setBytes:&cp length:sizeof cp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)tot_pts, 8u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:ctx->cache->pso[KP_CHERN_DIAG_SG16]];
        [enc setBuffer:br offset:rvecs_in.off atIndex:0u];
        [enc setBuffer:bh offset:h_r_in.off atIndex:1u];
        [enc setBuffer:bg offset:gauge_in.buf ? gauge_in.off : 0u atIndex:2u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
        [enc setBuffer:stat_b offset:0u atIndex:4u];
        [enc setBytes:&cp length:sizeof cp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)tot_pts, 4u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    [enc setComputePipelineState:ctx->cache->pso[KP_CHERN_LINKS]];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:1u];
    [enc setBuffer:stat_b offset:0u atIndex:2u];
    [enc setBytes:&cp length:sizeof cp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)tot_pts, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:ctx->cache->pso[KP_CHERN_PLAQ]];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
    [enc setBuffer:bc offset:chern_out.off atIndex:1u];
    [enc setBuffer:bb offset:berry_out.buf ? berry_out.off : 0u atIndex:2u];
    [enc setBuffer:bw offset:wilson_out.buf ? wilson_out.off : 0u atIndex:3u];
    [enc setBuffer:stat_b offset:0u atIndex:4u];
    [enc setBytes:&cp length:sizeof cp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(ns, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (want_stats) {
        encode_reduce_stats(enc, ctx->cache, bc,
                            chern_out.off + (size_t)s0 * sizeof(float), ns,
                            stat_b);
    }
    if (summary.buf != NULL) {
        CmSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = grid;
        sp.div_tot = 1u;
        sp.div_aux = ns;
        sp.use_counts = 1u;
        encode_write_summary(enc, ctx->cache, stat_b, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_kpm_core(
    bm_gpu_condmat *ctx, id<MTLCommandBuffer> mcb, BmCondmatScratch *sc,
    bm_condmat_buf row_ptr_in, bm_condmat_buf col_idx_in,
    bm_condmat_buf vals_in, bm_condmat_buf v_vals_in,
    bm_condmat_buf energies_in, bm_condmat_buf moments_out,
    bm_condmat_buf dos_out, bm_condmat_buf cond_out, bm_condmat_buf summary,
    const bm_condmat_kpm_params *params, int want_stats, int host_init_stat)
{
    const uint32_t n = params->n_sites, m = params->n_moments;
    const uint32_t r = params->n_rand_vecs;
    const int do_dos = (dos_out.buf != NULL);
    const int do_cond = (cond_out.buf != NULL);
    const int use_f4 = ((r & 3u) == 0u);
    const uint32_t work_items = use_f4 ? (n * (r >> 2u)) : (n * r);
    uint32_t n_tgs = div_up(work_items, 256u);
    if (n_tgs > 256u) n_tgs = 256u;
    if (n_tgs < 1u) n_tgs = 1u;

    const size_t v_bytes = (size_t)n * r * sizeof(float);
    const uint32_t red_slots = do_cond ? (2u * m) : ((m + 1u) / 2u + 1u);
    const size_t red_bytes = (size_t)red_slots * n_tgs * 4u * sizeof(float);
    const size_t g_bytes = (size_t)m * sizeof(float);

    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:v_bytes] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:v_bytes] ||
        ![sc ensurePrivSlot:PV_E device:ctx->dev bytes:red_bytes] ||
        ![sc ensureSharedSlot:SH_KPM_G device:ctx->dev bytes:g_bytes]) {
        return BM_ERR_MEMORY;
    }
    if (do_cond) {
        if (![sc ensurePrivSlot:PV_C device:ctx->dev bytes:v_bytes] ||
            ![sc ensurePrivSlot:PV_D device:ctx->dev bytes:v_bytes] ||
            ![sc ensurePrivSlot:PV_F device:ctx->dev bytes:g_bytes]) {
            return BM_ERR_MEMORY;
        }
    }

    // Precompute damping factors g_n (and c_fermi if Kubo) on host in double
    double g_d[BM_CONDMAT_MAX_KPM_MOMENTS];
    double c_fermi[BM_CONDMAT_MAX_KPM_MOMENTS];
    bm_condmat_kpm_damping(params, g_d);
    float *g_sh = (float *)sc->_sh[SH_KPM_G].contents;
    for (uint32_t i = 0u; i < m; i++) g_sh[i] = (float)g_d[i];
    if (do_cond) {
        double xf = ((double)params->e_fermi - (double)params->e_center) /
                    (double)params->e_scale;
        double omx2 = 1.0 - xf * xf;
        double pref = (omx2 >= (double)FLT_MIN)
                          ? (1.0 / (CM_PI * (double)params->e_scale * sqrt(omx2)))
                          : 0.0;
        double tm2 = 1.0, tm1 = xf;
        c_fermi[0] = g_d[0] * pref;
        if (m > 1u) c_fermi[1] = 2.0 * g_d[1] * xf * pref;
        for (uint32_t step = 2u; step < m; step++) {
            double tn = 2.0 * xf * tm1 - tm2;
            c_fermi[step] = 2.0 * g_d[step] * tn * pref;
            tm2 = tm1; tm1 = tn;
        }
    }

    CmKpmP kp;
    memset(&kp, 0, sizeof kp);
    kp.n_sites = n;
    kp.nnz = params->nnz;
    kp.n_moments = m;
    kp.n_rand_vecs = r;
    kp.n_energies = params->n_energies;
    kp.kern_type = (uint32_t)params->kernel;
    kp.k0 = (uint32_t)(params->seed & 0xFFFFFFFFull);
    kp.k1 = (uint32_t)(params->seed >> 32);
    kp.n_tgs = n_tgs;
    kp.e_scale = params->e_scale;
    kp.e_center = params->e_center;
    kp.lorentz_lambda = params->lorentz_lambda;
    kp.e_fermi = params->e_fermi;
    kp.inv_sqrt_n = (float)(1.0 / sqrt((double)n));
    kp.want_stats = want_stats ? 1.0f : 0.0f;
    if (do_dos) kp.mask |= 2u;
    if (do_cond) kp.mask |= 4u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = ctx->cache->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> brp = (__bridge id<MTLBuffer>)row_ptr_in.buf;
    id<MTLBuffer> bci = params->nnz > 0u ? (__bridge id<MTLBuffer>)col_idx_in.buf : dummy;
    id<MTLBuffer> bva = params->nnz > 0u ? (__bridge id<MTLBuffer>)vals_in.buf : dummy;
    id<MTLBuffer> bvv = (do_cond && params->nnz > 0u) ? (__bridge id<MTLBuffer>)v_vals_in.buf : dummy;
    id<MTLBuffer> ben = (do_dos || do_cond) ? (__bridge id<MTLBuffer>)energies_in.buf : dummy;
    id<MTLBuffer> bmo = (__bridge id<MTLBuffer>)moments_out.buf;
    id<MTLBuffer> bdo = do_dos ? (__bridge id<MTLBuffer>)dos_out.buf : dummy;
    id<MTLBuffer> bco = do_cond ? (__bridge id<MTLBuffer>)cond_out.buf : dummy;
    id<MTLBuffer> phi_b = do_cond ? sc->_pv[PV_C] : dummy;
    id<MTLBuffer> kap_b = do_cond ? sc->_pv[PV_F] : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(CmStatHost));
    else encode_init_stat(enc, ctx->cache, stat_b);

    [enc setComputePipelineState:ctx->cache->pso[KP_KPM_VAL]];
    [enc setBuffer:brp offset:row_ptr_in.off atIndex:0u];
    [enc setBuffer:bci offset:params->nnz > 0u ? col_idx_in.off : 0u atIndex:1u];
    [enc setBuffer:bva offset:params->nnz > 0u ? vals_in.off : 0u atIndex:2u];
    [enc setBuffer:bvv offset:(do_cond && params->nnz > 0u) ? v_vals_in.off : 0u atIndex:3u];
    [enc setBuffer:ben offset:(do_dos || do_cond) ? energies_in.off : 0u atIndex:4u];
    [enc setBuffer:stat_b offset:0u atIndex:5u];
    [enc setBytes:&kp length:sizeof kp atIndex:6u];
    [enc dispatchThreadgroups:MTLSizeMake(128u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    kp.phi_coeff = do_cond ? (float)c_fermi[0] : 0.0f;
    [enc setComputePipelineState:ctx->cache->pso[KP_KPM_INIT]];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
    [enc setBuffer:phi_b offset:0u atIndex:1u];
    [enc setBuffer:stat_b offset:0u atIndex:2u];
    [enc setBytes:&kp length:sizeof kp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (do_cond) {
        [enc setComputePipelineState:ctx->cache->pso[KP_KPM_SPMM_V]];
        [enc setBuffer:brp offset:row_ptr_in.off atIndex:0u];
        [enc setBuffer:bci offset:params->nnz > 0u ? col_idx_in.off : 0u atIndex:1u];
        [enc setBuffer:bvv offset:params->nnz > 0u ? v_vals_in.off : 0u atIndex:2u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
        [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:4u]; // z_r = V t0
        [enc setBuffer:stat_b offset:0u atIndex:5u];
        [enc setBytes:&kp length:sizeof kp atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n * r, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    cm_kp_id step_kp = use_f4 ? KP_KPM_STEP4 : KP_KPM_STEP;
    [enc setComputePipelineState:ctx->cache->pso[step_kp]];
    [enc setBuffer:brp offset:row_ptr_in.off atIndex:0u];
    [enc setBuffer:bci offset:params->nnz > 0u ? col_idx_in.off : 0u atIndex:1u];
    [enc setBuffer:bva offset:params->nnz > 0u ? vals_in.off : 0u atIndex:2u];
    [enc setBuffer:dummy offset:0u atIndex:5u];
    [enc setBuffer:phi_b offset:0u atIndex:6u];
    [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:7u];
    [enc setBuffer:stat_b offset:0u atIndex:8u];

    // Step 0: t1 = H~ t0 (mode 0)
    kp.mode = 0u;
    kp.step_idx = 0u;
    kp.phi_coeff = do_cond ? (float)c_fermi[1] : 0.0f;
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:4u];
    [enc setBytes:&kp length:sizeof kp atIndex:9u];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    id<MTLBuffer> t_prev = sc->_pv[PV_A];
    id<MTLBuffer> t_cur = sc->_pv[PV_B];
    uint32_t max_step = do_cond ? (m - 1u) : (m / 2u);
    kp.mode = 1u;
    for (uint32_t step = 1u; step <= max_step; step++) {
        if (!do_cond && 2u * step >= m) break;
        if (do_cond && step + 1u >= m) break;
        kp.step_idx = step;
        kp.phi_coeff = do_cond ? (float)c_fermi[step + 1u] : 0.0f;
        [enc setBuffer:t_cur offset:0u atIndex:3u];
        [enc setBuffer:t_prev offset:0u atIndex:4u];
        [enc setBytes:&kp length:sizeof kp atIndex:9u];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        id<MTLBuffer> tmp = t_prev;
        t_prev = t_cur;
        t_cur = tmp;
    }

    if (do_cond) {
        // alpha_r = V * phi_r -> PV_A
        [enc setComputePipelineState:ctx->cache->pso[KP_KPM_SPMM_V]];
        [enc setBuffer:brp offset:row_ptr_in.off atIndex:0u];
        [enc setBuffer:bci offset:params->nnz > 0u ? col_idx_in.off : 0u atIndex:1u];
        [enc setBuffer:bvv offset:params->nnz > 0u ? v_vals_in.off : 0u atIndex:2u];
        [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:3u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:4u];
        [enc setBuffer:stat_b offset:0u atIndex:5u];
        [enc setBytes:&kp length:sizeof kp atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n * r, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Pass B: s0 = PV_D (z_r), s1 = H~ s0 -> PV_C, aux_v = PV_A (alpha_r)
        [enc setComputePipelineState:ctx->cache->pso[step_kp]];
        [enc setBuffer:brp offset:row_ptr_in.off atIndex:0u];
        [enc setBuffer:bci offset:params->nnz > 0u ? col_idx_in.off : 0u atIndex:1u];
        [enc setBuffer:bva offset:params->nnz > 0u ? vals_in.off : 0u atIndex:2u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:5u]; // aux_v = alpha_r
        [enc setBuffer:dummy offset:0u atIndex:6u];
        [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:7u];
        [enc setBuffer:stat_b offset:0u atIndex:8u];

        kp.mode = 3u; // y = H~ s0, dots with alpha_r -> slot m + 0
        kp.step_idx = m;
        kp.phi_coeff = 0.0f;
        [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:3u];
        [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:4u];
        [enc setBytes:&kp length:sizeof kp atIndex:9u];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        id<MTLBuffer> s_prev = sc->_pv[PV_D];
        id<MTLBuffer> s_cur = sc->_pv[PV_C];
        kp.mode = 2u;
        for (uint32_t step = 1u; step + 1u < m; step++) {
            kp.step_idx = m + step;
            [enc setBuffer:s_cur offset:0u atIndex:3u];
            [enc setBuffer:s_prev offset:0u atIndex:4u];
            [enc setBytes:&kp length:sizeof kp atIndex:9u];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            id<MTLBuffer> tmp = s_prev;
            s_prev = s_cur;
            s_cur = tmp;
        }
    }

    // Finalize moments (+ kappa if Kubo)
    [enc setComputePipelineState:ctx->cache->pso[KP_KPM_MOM_FIN]];
    [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:0u];
    [enc setBuffer:bmo offset:moments_out.off atIndex:1u];
    [enc setBuffer:kap_b offset:0u atIndex:2u];
    [enc setBuffer:stat_b offset:0u atIndex:3u];
    [enc setBytes:&kp length:sizeof kp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (do_dos || do_cond) {
        [enc setComputePipelineState:ctx->cache->pso[KP_KPM_RECON]];
        [enc setBuffer:bmo offset:moments_out.off atIndex:0u];
        [enc setBuffer:kap_b offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SH_KPM_G] offset:0u atIndex:2u];
        [enc setBuffer:ben offset:energies_in.off atIndex:3u];
        [enc setBuffer:bdo offset:do_dos ? dos_out.off : 0u atIndex:4u];
        [enc setBuffer:bco offset:do_cond ? cond_out.off : 0u atIndex:5u];
        [enc setBuffer:stat_b offset:0u atIndex:6u];
        [enc setBytes:&kp length:sizeof kp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(params->n_energies, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats) {
        encode_reduce_stats(enc, ctx->cache, bmo, moments_out.off, m, stat_b);
    }
    if (summary.buf != NULL) {
        CmSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = m;
        sp.div_tot = 1u;
        sp.div_aux = m;
        sp.c0 = params->nnz;
        sp.c1 = r;
        encode_write_summary(enc, ctx->cache, stat_b, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_negf_range(
    bm_gpu_condmat *ctx, id<MTLCommandBuffer> mcb, BmCondmatScratch *sc,
    bm_condmat_buf energies_in, bm_condmat_buf h0_l_in, bm_condmat_buf v_l_in,
    bm_condmat_buf h0_r_in, bm_condmat_buf v_r_in, bm_condmat_buf h_dev_in,
    bm_condmat_buf v_dev_in, bm_condmat_buf disorder_in,
    bm_condmat_buf trans_out, bm_condmat_buf ldos_out, bm_condmat_buf refl_out,
    bm_condmat_buf summary, const bm_condmat_negf_params *params, uint32_t e0,
    uint32_t e1, int leads_identical, int want_stats, int host_init_stat)
{
    const uint32_t ne = e1 - e0;
    const uint32_t w = params->n_ch, nl = params->n_layers;
    const size_t ww = (size_t)w * w;
    const int save_gl = (ldos_out.buf != NULL || refl_out.buf != NULL);
    const size_t gam_bytes = (size_t)ne * 4u * ww * 2u * sizeof(float);
    const size_t gl_bytes = save_gl ? ((size_t)ne * nl * ww * 2u * sizeof(float)) : 64u;
    const size_t fb_bytes = (size_t)ne * sizeof(uint32_t);
    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:gam_bytes] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:gl_bytes] ||
        ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:fb_bytes]) {
        return BM_ERR_MEMORY;
    }

    CmNegfP np;
    memset(&np, 0, sizeof np);
    np.n_energies = params->n_energies;
    np.n_ch = w;
    np.n_layers = nl;
    np.max_sr_iters = params->max_sr_iters;
    np.e0 = e0;
    np.e1 = e1;
    np.eta = params->eta;
    np.sr_tol = params->sr_tol;
    np.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (disorder_in.buf != NULL) np.mask |= 1u;
    if (ldos_out.buf != NULL) np.mask |= 2u;
    if (refl_out.buf != NULL) np.mask |= 4u;
    if (leads_identical) np.mask |= 8u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = ctx->cache->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> be = (__bridge id<MTLBuffer>)energies_in.buf;
    id<MTLBuffer> bhl = (__bridge id<MTLBuffer>)h0_l_in.buf;
    id<MTLBuffer> bvl = (__bridge id<MTLBuffer>)v_l_in.buf;
    id<MTLBuffer> bhr = (__bridge id<MTLBuffer>)h0_r_in.buf;
    id<MTLBuffer> bvr = (__bridge id<MTLBuffer>)v_r_in.buf;
    id<MTLBuffer> bhd = (__bridge id<MTLBuffer>)h_dev_in.buf;
    id<MTLBuffer> bvd = nl > 1u ? (__bridge id<MTLBuffer>)v_dev_in.buf : dummy;
    id<MTLBuffer> bdi = disorder_in.buf ? (__bridge id<MTLBuffer>)disorder_in.buf : dummy;
    id<MTLBuffer> btr = (__bridge id<MTLBuffer>)trans_out.buf;
    id<MTLBuffer> bld = ldos_out.buf ? (__bridge id<MTLBuffer>)ldos_out.buf : dummy;
    id<MTLBuffer> brf = refl_out.buf ? (__bridge id<MTLBuffer>)refl_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(CmStatHost));
    else encode_init_stat(enc, ctx->cache, stat_b);

    [enc setComputePipelineState:ctx->cache->pso[KP_NEGF_VAL]];
    [enc setBuffer:be offset:energies_in.off atIndex:0u];
    [enc setBuffer:bhl offset:h0_l_in.off atIndex:1u];
    [enc setBuffer:bvl offset:v_l_in.off atIndex:2u];
    [enc setBuffer:bhr offset:h0_r_in.off atIndex:3u];
    [enc setBuffer:bvr offset:v_r_in.off atIndex:4u];
    [enc setBuffer:bhd offset:h_dev_in.off atIndex:5u];
    [enc setBuffer:bvd offset:nl > 1u ? v_dev_in.off : 0u atIndex:6u];
    [enc setBuffer:bdi offset:disorder_in.buf ? disorder_in.off : 0u atIndex:7u];
    [enc setBuffer:stat_b offset:0u atIndex:8u];
    [enc setBytes:&np length:sizeof np atIndex:9u];
    [enc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    cm_kp_id kp_sr = (w <= 8u) ? KP_NEGF_SR_SG8 : KP_NEGF_SR_SG16;
    cm_kp_id kp_fb = (w <= 8u) ? KP_NEGF_FB_SG8 : KP_NEGF_FB_SG16;
    cm_kp_id kp_rgf = (w <= 8u) ? KP_NEGF_RGF_SG8 : KP_NEGF_RGF_SG16;
    uint32_t sr_per_tg = (w <= 8u) ? 4u : 2u;
    uint32_t fb_per_tg = (w <= 8u) ? 4u : 1u;

    [enc setComputePipelineState:ctx->cache->pso[kp_sr]];
    [enc setBuffer:be offset:energies_in.off atIndex:0u];
    [enc setBuffer:bhl offset:h0_l_in.off atIndex:1u];
    [enc setBuffer:bvl offset:v_l_in.off atIndex:2u];
    [enc setBuffer:bhr offset:h0_r_in.off atIndex:3u];
    [enc setBuffer:bvr offset:v_r_in.off atIndex:4u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:5u];
    [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:6u];
    [enc setBuffer:stat_b offset:0u atIndex:7u];
    [enc setBytes:&np length:sizeof np atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(ne, sr_per_tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    [enc setComputePipelineState:ctx->cache->pso[kp_fb]];
    [enc setBuffer:be offset:energies_in.off atIndex:0u];
    [enc setBuffer:bhl offset:h0_l_in.off atIndex:1u];
    [enc setBuffer:bvl offset:v_l_in.off atIndex:2u];
    [enc setBuffer:bhr offset:h0_r_in.off atIndex:3u];
    [enc setBuffer:bvr offset:v_r_in.off atIndex:4u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:5u];
    [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:6u];
    [enc setBuffer:stat_b offset:0u atIndex:7u];
    [enc setBytes:&np length:sizeof np atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(ne, fb_per_tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    [enc setComputePipelineState:ctx->cache->pso[kp_rgf]];
    [enc setBuffer:be offset:energies_in.off atIndex:0u];
    [enc setBuffer:bhd offset:h_dev_in.off atIndex:1u];
    [enc setBuffer:bvd offset:nl > 1u ? v_dev_in.off : 0u atIndex:2u];
    [enc setBuffer:bdi offset:disorder_in.buf ? disorder_in.off : 0u atIndex:3u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:4u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:5u];
    [enc setBuffer:btr offset:trans_out.off atIndex:6u];
    [enc setBuffer:bld offset:ldos_out.buf ? ldos_out.off : 0u atIndex:7u];
    [enc setBuffer:brf offset:refl_out.buf ? refl_out.off : 0u atIndex:8u];
    [enc setBuffer:stat_b offset:0u atIndex:9u];
    [enc setBytes:&np length:sizeof np atIndex:10u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(ne, sr_per_tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (want_stats) {
        encode_reduce_stats(enc, ctx->cache, btr,
                            trans_out.off + (size_t)e0 * sizeof(float), ne,
                            stat_b);
    }
    if (summary.buf != NULL) {
        CmSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->max_sr_iters;
        sp.div_tot = ne;
        sp.div_aux = ne * nl;
        sp.c0 = w;
        sp.c1 = nl;
        encode_write_summary(enc, ctx->cache, stat_b, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_phonon_range(
    bm_gpu_condmat *ctx, id<MTLCommandBuffer> mcb, BmCondmatScratch *sc,
    bm_condmat_buf qpts_in, bm_condmat_buf rvecs_in, bm_condmat_buf fc_in,
    bm_condmat_buf masses_in, bm_condmat_buf temps_in, bm_condmat_buf omega_out,
    bm_condmat_buf pol_out, bm_condmat_buf thermo_out,
    id<MTLBuffer> thermo_override_buf, uint32_t thermo_div_qpts,
    bm_condmat_buf summary, const bm_condmat_phonon_params *params, uint32_t q0,
    uint32_t q1, int want_stats, int host_init_stat)
{
    const uint32_t nq = q1 - q0;
    const uint32_t nm = params->n_atoms * params->dof;
    const size_t ism_bytes = (size_t)nm * sizeof(float);
    const size_t asr_bytes = (size_t)nm * nm * sizeof(float);
    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:ism_bytes] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:asr_bytes]) {
        return BM_ERR_MEMORY;
    }

    const int do_th = (thermo_out.buf != NULL || thermo_override_buf != nil);
    CmPhononP pp;
    memset(&pp, 0, sizeof pp);
    pp.n_qpts = params->n_qpts;
    pp.n_atoms = params->n_atoms;
    pp.dof = params->dof;
    pp.n_modes = nm;
    pp.n_rvecs = params->n_rvecs;
    pp.n_temps = params->n_temps;
    pp.enforce_asr = params->enforce_asr;
    pp.q0 = q0;
    pp.q1 = q1;
    pp.total_qpts = thermo_div_qpts;
    pp.hbar = params->hbar;
    pp.k_b = params->k_b;
    pp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (pol_out.buf != NULL) pp.mask |= 1u;
    if (do_th) pp.mask |= 2u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = ctx->cache->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)qpts_in.buf;
    id<MTLBuffer> br = (__bridge id<MTLBuffer>)rvecs_in.buf;
    id<MTLBuffer> bfc = (__bridge id<MTLBuffer>)fc_in.buf;
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)masses_in.buf;
    id<MTLBuffer> bt = do_th ? (__bridge id<MTLBuffer>)temps_in.buf : dummy;
    id<MTLBuffer> bom = (__bridge id<MTLBuffer>)omega_out.buf;
    id<MTLBuffer> bpl = pol_out.buf ? (__bridge id<MTLBuffer>)pol_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(CmStatHost));
    else encode_init_stat(enc, ctx->cache, stat_b);

    [enc setComputePipelineState:ctx->cache->pso[KP_PHONON_PREP]];
    [enc setBuffer:bq offset:qpts_in.off atIndex:0u];
    [enc setBuffer:br offset:rvecs_in.off atIndex:1u];
    [enc setBuffer:bfc offset:fc_in.off atIndex:2u];
    [enc setBuffer:bm offset:masses_in.off atIndex:3u];
    [enc setBuffer:bt offset:do_th ? temps_in.off : 0u atIndex:4u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:5u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:6u];
    [enc setBuffer:stat_b offset:0u atIndex:7u];
    [enc setBytes:&pp length:sizeof pp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    cm_kp_id kp;
    uint32_t items_per_tg, t_per_tg;
    const int no_pol = (pol_out.buf == NULL);
    if (nm <= 8u) {
        kp = no_pol ? KP_PHONON_SG8_NOQ : KP_PHONON_SG8;
        items_per_tg = 8u; t_per_tg = 64u;
    } else if (nm <= 16u) {
        kp = no_pol ? KP_PHONON_SG16_NOQ : KP_PHONON_SG16;
        items_per_tg = 4u; t_per_tg = 64u;
    } else {
        kp = no_pol ? KP_PHONON_SG32_NOQ : KP_PHONON_SG32;
        items_per_tg = no_pol ? 2u : 1u;
        t_per_tg = no_pol ? 64u : 32u;
    }
    [enc setComputePipelineState:ctx->cache->pso[kp]];
    [enc setBuffer:bq offset:qpts_in.off atIndex:0u];
    [enc setBuffer:br offset:rvecs_in.off atIndex:1u];
    [enc setBuffer:bfc offset:fc_in.off atIndex:2u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:4u];
    [enc setBuffer:bom offset:omega_out.off atIndex:5u];
    [enc setBuffer:bpl offset:pol_out.buf ? pol_out.off : 0u atIndex:6u];
    [enc setBuffer:stat_b offset:0u atIndex:7u];
    [enc setBytes:&pp length:sizeof pp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nq, items_per_tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(t_per_tg, 1u, 1u)];

    if (do_th && params->n_temps > 0u) {
        id<MTLBuffer> th_dst = thermo_override_buf != nil
                                   ? thermo_override_buf
                                   : (__bridge id<MTLBuffer>)thermo_out.buf;
        size_t th_off = thermo_override_buf != nil ? 0u : thermo_out.off;
        [enc setComputePipelineState:ctx->cache->pso[KP_PHONON_THERMO]];
        [enc setBuffer:bom offset:omega_out.off atIndex:0u];
        [enc setBuffer:bt offset:temps_in.off atIndex:1u];
        [enc setBuffer:th_dst offset:th_off atIndex:2u];
        [enc setBuffer:stat_b offset:0u atIndex:3u];
        [enc setBytes:&pp length:sizeof pp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(params->n_temps, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (want_stats) {
        encode_reduce_stats(enc, ctx->cache, bom,
                            omega_out.off + (size_t)q0 * nm * sizeof(float),
                            nq * nm, stat_b);
    }
    if (summary.buf != NULL) {
        CmSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_rvecs;
        sp.div_tot = nq * nm;
        sp.div_aux = 1u;
        sp.use_counts = 1u;
        encode_write_summary(enc, ctx->cache, stat_b, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_bdg_range(
    bm_gpu_condmat *ctx, id<MTLCommandBuffer> mcb, BmCondmatScratch *sc,
    bm_condmat_buf h0_in, bm_condmat_buf sweeps_in, bm_condmat_buf u_site_in,
    bm_condmat_buf delta_init_in, bm_condmat_buf delta_out,
    bm_condmat_buf evals_out, bm_condmat_buf evecs_out,
    bm_condmat_buf metrics_out, bm_condmat_buf summary,
    const bm_condmat_bdg_params *params, uint32_t s0, uint32_t s1,
    int want_stats, int host_init_stat)
{
    const uint32_t nb = s1 - s0;
    const uint32_t ns = params->n_sites;
    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:(size_t)ns * ns * sizeof(float)] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:(size_t)ns * sizeof(float)]) {
        return BM_ERR_MEMORY;
    }

    CmBdgP bp;
    memset(&bp, 0, sizeof bp);
    bp.n_sweeps = params->n_sweeps;
    bp.n_sites = ns;
    bp.max_iters = params->max_iters;
    bp.anderson_m = params->anderson_m;
    bp.s0 = s0;
    bp.s1 = s1;
    bp.k_b = params->k_b;
    bp.mix_beta = params->mix_beta;
    bp.tol = params->tol;
    bp.delta_init = params->delta_init;
    bp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (u_site_in.buf != NULL) bp.mask |= 1u;
    if (delta_init_in.buf != NULL) bp.mask |= 2u;
    if (evals_out.buf != NULL) bp.mask |= 4u;
    if (evecs_out.buf != NULL) bp.mask |= 8u;
    if (metrics_out.buf != NULL) bp.mask |= 16u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = ctx->cache->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> bh0 = (__bridge id<MTLBuffer>)h0_in.buf;
    id<MTLBuffer> bsw = (__bridge id<MTLBuffer>)sweeps_in.buf;
    id<MTLBuffer> bus = u_site_in.buf ? (__bridge id<MTLBuffer>)u_site_in.buf : dummy;
    id<MTLBuffer> bdi = delta_init_in.buf ? (__bridge id<MTLBuffer>)delta_init_in.buf : dummy;
    id<MTLBuffer> bdo = (__bridge id<MTLBuffer>)delta_out.buf;
    id<MTLBuffer> bev = evals_out.buf ? (__bridge id<MTLBuffer>)evals_out.buf : dummy;
    id<MTLBuffer> bec = evecs_out.buf ? (__bridge id<MTLBuffer>)evecs_out.buf : dummy;
    id<MTLBuffer> bme = metrics_out.buf ? (__bridge id<MTLBuffer>)metrics_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(CmStatHost));
    else encode_init_stat(enc, ctx->cache, stat_b);

    [enc setComputePipelineState:ctx->cache->pso[KP_BDG_PREP]];
    [enc setBuffer:bh0 offset:h0_in.off atIndex:0u];
    [enc setBuffer:bsw offset:sweeps_in.off atIndex:1u];
    [enc setBuffer:bus offset:u_site_in.buf ? u_site_in.off : 0u atIndex:2u];
    [enc setBuffer:bdi offset:delta_init_in.buf ? delta_init_in.off : 0u atIndex:3u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:4u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:5u];
    [enc setBuffer:stat_b offset:0u atIndex:6u];
    [enc setBytes:&bp length:sizeof bp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (ns <= 16u) {
        [enc setComputePipelineState:ctx->cache->pso[KP_BDG_SG32]];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
        [enc setBuffer:bsw offset:sweeps_in.off atIndex:1u];
        [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:2u];
        [enc setBuffer:bdi offset:delta_init_in.buf ? delta_init_in.off : 0u atIndex:3u];
        [enc setBuffer:bdo offset:delta_out.off atIndex:4u];
        [enc setBuffer:bev offset:evals_out.buf ? evals_out.off : 0u atIndex:5u];
        [enc setBuffer:bec offset:evecs_out.buf ? evecs_out.off : 0u atIndex:6u];
        [enc setBuffer:bme offset:metrics_out.buf ? metrics_out.off : 0u atIndex:7u];
        [enc setBuffer:stat_b offset:0u atIndex:8u];
        [enc setBytes:&bp length:sizeof bp atIndex:9u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nb, 4u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:ctx->cache->pso[KP_BDG_TG64]];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
        [enc setBuffer:bsw offset:sweeps_in.off atIndex:1u];
        [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:2u];
        [enc setBuffer:bdi offset:delta_init_in.buf ? delta_init_in.off : 0u atIndex:3u];
        [enc setBuffer:bdo offset:delta_out.off atIndex:4u];
        [enc setBuffer:bev offset:evals_out.buf ? evals_out.off : 0u atIndex:5u];
        [enc setBuffer:bec offset:evecs_out.buf ? evecs_out.off : 0u atIndex:6u];
        [enc setBuffer:bme offset:metrics_out.buf ? metrics_out.off : 0u atIndex:7u];
        [enc setBuffer:stat_b offset:0u atIndex:8u];
        [enc setBytes:&bp length:sizeof bp atIndex:9u];
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (want_stats) {
        encode_reduce_stats(enc, ctx->cache, bdo,
                            delta_out.off + (size_t)s0 * ns * sizeof(float),
                            nb * ns, stat_b);
    }
    if (summary.buf != NULL) {
        CmSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->max_iters;
        sp.div_tot = nb;
        sp.div_aux = nb;
        sp.use_counts = 1u;
        encode_write_summary(enc, ctx->cache, stat_b, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_condmat_bands_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf kpts_in,
    bm_condmat_buf rvecs_in, bm_condmat_buf h_r_in, bm_condmat_buf evals_out,
    bm_condmat_buf vel_out, bm_condmat_buf evecs_out, bm_condmat_buf summary,
    const bm_condmat_bands_params *params)
{
    bm_status st = validate_bands_bufs(ctx, kpts_in, rvecs_in, h_r_in,
                                       evals_out, vel_out, evecs_out, summary,
                                       params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_bands_range(ctx, mcb, sc, kpts_in, rvecs_in, h_r_in,
                                evals_out, vel_out, evecs_out, summary, params,
                                0u, params->n_kpts, summary.buf != NULL ? 1 : 0,
                                0);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_condmat_chern_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf rvecs_in,
    bm_condmat_buf h_r_in, bm_condmat_buf gauge_in, bm_condmat_buf chern_out,
    bm_condmat_buf berry_out, bm_condmat_buf wilson_out, bm_condmat_buf summary,
    const bm_condmat_chern_params *params)
{
    bm_status st = validate_chern_bufs(ctx, rvecs_in, h_r_in, gauge_in,
                                       chern_out, berry_out, wilson_out,
                                       summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_chern_range(ctx, mcb, sc, rvecs_in, h_r_in, gauge_in,
                                chern_out, berry_out, wilson_out, summary,
                                params, 0u, params->n_sweeps,
                                summary.buf != NULL ? 1 : 0, 0);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_condmat_kpm_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf row_ptr_in,
    bm_condmat_buf col_idx_in, bm_condmat_buf vals_in, bm_condmat_buf v_vals_in,
    bm_condmat_buf energies_in, bm_condmat_buf moments_out,
    bm_condmat_buf dos_out, bm_condmat_buf cond_out, bm_condmat_buf summary,
    const bm_condmat_kpm_params *params)
{
    bm_status st = validate_kpm_bufs(ctx, row_ptr_in, col_idx_in, vals_in,
                                     v_vals_in, energies_in, moments_out,
                                     dos_out, cond_out, summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_kpm_core(ctx, mcb, sc, row_ptr_in, col_idx_in, vals_in,
                             v_vals_in, energies_in, moments_out, dos_out,
                             cond_out, summary, params,
                             summary.buf != NULL ? 1 : 0, 0);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_condmat_negf_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf energies_in,
    bm_condmat_buf h0_l_in, bm_condmat_buf v_l_in, bm_condmat_buf h0_r_in,
    bm_condmat_buf v_r_in, bm_condmat_buf h_dev_in, bm_condmat_buf v_dev_in,
    bm_condmat_buf disorder_in, bm_condmat_buf trans_out,
    bm_condmat_buf ldos_out, bm_condmat_buf refl_out, bm_condmat_buf summary,
    const bm_condmat_negf_params *params)
{
    bm_status st = validate_negf_bufs(ctx, energies_in, h0_l_in, v_l_in,
                                      h0_r_in, v_r_in, h_dev_in, v_dev_in,
                                      disorder_in, trans_out, ldos_out,
                                      refl_out, summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_negf_range(ctx, mcb, sc, energies_in, h0_l_in, v_l_in,
                               h0_r_in, v_r_in, h_dev_in, v_dev_in, disorder_in,
                               trans_out, ldos_out, refl_out, summary, params,
                               0u, params->n_energies, 0,
                               summary.buf != NULL ? 1 : 0, 0);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_condmat_phonon_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf qpts_in,
    bm_condmat_buf rvecs_in, bm_condmat_buf fc_in, bm_condmat_buf masses_in,
    bm_condmat_buf temps_in, bm_condmat_buf omega_out, bm_condmat_buf pol_out,
    bm_condmat_buf thermo_out, bm_condmat_buf summary,
    const bm_condmat_phonon_params *params)
{
    bm_status st = validate_phonon_bufs(ctx, qpts_in, rvecs_in, fc_in,
                                        masses_in, temps_in, omega_out, pol_out,
                                        thermo_out, summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_phonon_range(ctx, mcb, sc, qpts_in, rvecs_in, fc_in,
                                 masses_in, temps_in, omega_out, pol_out,
                                 thermo_out, nil, params->n_qpts, summary,
                                 params, 0u, params->n_qpts,
                                 summary.buf != NULL ? 1 : 0, 0);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_condmat_bdg_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf h0_in,
    bm_condmat_buf sweeps_in, bm_condmat_buf u_site_in,
    bm_condmat_buf delta_init_in, bm_condmat_buf delta_out,
    bm_condmat_buf evals_out, bm_condmat_buf evecs_out,
    bm_condmat_buf metrics_out, bm_condmat_buf summary,
    const bm_condmat_bdg_params *params)
{
    bm_status st = validate_bdg_bufs(ctx, h0_in, sweeps_in, u_site_in,
                                     delta_init_in, delta_out, evals_out,
                                     evecs_out, metrics_out, summary, params,
                                     NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_bdg_range(ctx, mcb, sc, h0_in, sweeps_in, u_site_in,
                              delta_init_in, delta_out, evals_out, evecs_out,
                              metrics_out, summary, params, 0u,
                              params->n_sweeps, summary.buf != NULL ? 1 : 0, 0);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / CPU / HETERO / AUTO APIs
// ---------------------------------------------------------------------------

static bm_status check_info_finite(const bm_condmat_info *info)
{
    if (!isfinite(info->total_value) || !isfinite(info->aux_value) ||
        !isfinite(info->output_rms) || !isfinite(info->output_peak) ||
        !isfinite(info->gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_gpu_condmat_bands_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf kpts_in, bm_condmat_buf rvecs_in,
    bm_condmat_buf h_r_in, bm_condmat_buf evals_out, bm_condmat_buf vel_out,
    bm_condmat_buf evecs_out, const bm_condmat_bands_params *params,
    bm_condmat_info *info)
{
    const bm_condmat_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_bands_bufs(ctx, kpts_in, rvecs_in, h_r_in,
                                       evals_out, vel_out, evecs_out, nil_buf,
                                       params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_CONDMAT_CPU || ctx->mode == BM_CONDMAT_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->n_kpts, m = params->n_orb;
    bm_condmat_mode eff = ctx->mode;
    if (eff == BM_CONDMAT_AUTO) {
        if (any_priv) eff = BM_CONDMAT_GPU;
        else if (B <= 32u) eff = BM_CONDMAT_CPU;
        else eff = BM_CONDMAT_HETERO;
    }
    if (eff == BM_CONDMAT_CPU) {
        return bm_cpu_condmat_bands_f32(
            shared_f32_ro(kpts_in), shared_f32_ro(rvecs_in),
            shared_f32_ro(h_r_in), shared_f32_rw(evals_out),
            shared_f32_rw(vel_out), shared_f32_rw(evecs_out), params, info);
    }

    const double init_frac = 0.85;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = B;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_CONDMAT_HETERO) {
        key = cm_shape_key(HOP_BANDS, B, ((uint64_t)m << 16) | params->n_rvecs,
                           vel_out.buf != NULL ? 1u : 0u,
                           evecs_out.buf != NULL ? 1u : 0u);
        frac = hetero_choose_frac(ctx, HOP_BANDS, key, init_frac, &is_probe,
                                  &has_ov);
        if (is_probe != 0 && !has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = B;
        } else {
            const cm_out_stride outs[3] = {
                {evals_out, (uint64_t)m * sizeof(float)},
                {vel_out, vel_out.buf ? (uint64_t)m * 3ull * sizeof(float) : 0ull},
                {evecs_out,
                 evecs_out.buf ? (uint64_t)m * m * 2ull * sizeof(float) : 0ull},
            };
            split = choose_aligned_split_multi(B, frac, outs, 3u);
            if (split == 0u) split = (frac >= 0.5) ? B : 0u;
        }
    }

    if (split == 0u) {
        st = bm_cpu_condmat_bands_f32(
            shared_f32_ro(kpts_in), shared_f32_ro(rvecs_in),
            shared_f32_ro(h_r_in), shared_f32_rw(evals_out),
            shared_f32_rw(vel_out), shared_f32_rw(evecs_out), params, info);
        if (st == BM_OK && eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_BANDS, key, 0u, B, 0.0, w_ns, w_ns, init_frac);
        }
        return st;
    }

    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) ||
                         (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0);
        st = encode_bands_range(ctx, cb, sc, kpts_in, rvecs_in, h_r_in,
                                evals_out, vel_out, evecs_out, nil_buf, params,
                                0u, split, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_bef = 0u;
        double c_ns = 0.0;
        if (split < B) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_condmat_cpu_bands_range(
                shared_f32_ro(kpts_in), shared_f32_ro(rvecs_in),
                shared_f32_ro(h_r_in), shared_f32_rw(evals_out),
                shared_f32_rw(vel_out), shared_f32_rw(evecs_out), params, split,
                B, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
                want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
                want_stats ? &c_pk : NULL, want_stats ? &c_bef : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        CmStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_BANDS, key, split, B - split, gpu_ns, c_ns,
                          w_ns, init_frac);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iterations = params->n_rvecs;
            info->counts[0] = hs.counts[0] + c_bef;
            info->total_value = ((double)hs.total + c_tot) / (double)((size_t)B * m);
            info->aux_value = vel_out.buf != NULL
                                  ? (((double)hs.aux + c_aux) / (double)((size_t)B * m))
                                  : 0.0;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, (size_t)B * m);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_condmat_chern_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf rvecs_in, bm_condmat_buf h_r_in,
    bm_condmat_buf gauge_in, bm_condmat_buf chern_out, bm_condmat_buf berry_out,
    bm_condmat_buf wilson_out, const bm_condmat_chern_params *params,
    bm_condmat_info *info)
{
    const bm_condmat_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_chern_bufs(ctx, rvecs_in, h_r_in, gauge_in,
                                       chern_out, berry_out, wilson_out,
                                       nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_CONDMAT_CPU || ctx->mode == BM_CONDMAT_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->n_sweeps;
    const uint32_t grid = params->nx * params->ny;
    bm_condmat_mode eff = ctx->mode;
    if (eff == BM_CONDMAT_AUTO) {
        if (any_priv) eff = BM_CONDMAT_GPU;
        else if ((uint64_t)B * grid <= 256ull) eff = BM_CONDMAT_CPU;
        else eff = BM_CONDMAT_HETERO;
    }
    if (eff == BM_CONDMAT_CPU) {
        return bm_cpu_condmat_chern_f32(
            shared_f32_ro(rvecs_in), shared_f32_ro(h_r_in),
            shared_f32_ro(gauge_in), shared_f32_rw(chern_out),
            shared_f32_rw(berry_out), shared_f32_rw(wilson_out), params, info);
    }

    const double init_frac = 0.85;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = B;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_CONDMAT_HETERO) {
        key = cm_shape_key(HOP_CHERN, B, ((uint64_t)params->nx << 16) | params->ny,
                           ((uint64_t)params->n_orb << 16) | params->n_occ,
                           (berry_out.buf != NULL ? 1u : 0u) |
                               (wilson_out.buf != NULL ? 2u : 0u));
        frac = hetero_choose_frac(ctx, HOP_CHERN, key, init_frac, &is_probe,
                                  &has_ov);
        if (is_probe != 0 && !has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = B;
        } else {
            const cm_out_stride outs[3] = {
                {chern_out, sizeof(float)},
                {berry_out, berry_out.buf ? (uint64_t)grid * sizeof(float) : 0ull},
                {wilson_out,
                 wilson_out.buf ? (uint64_t)params->ny * sizeof(float) : 0ull},
            };
            split = choose_aligned_split_multi(B, frac, outs, 3u);
            if (split == 0u) split = (frac >= 0.5) ? B : 0u;
        }
    }

    if (split == 0u) {
        st = bm_cpu_condmat_chern_f32(
            shared_f32_ro(rvecs_in), shared_f32_ro(h_r_in),
            shared_f32_ro(gauge_in), shared_f32_rw(chern_out),
            shared_f32_rw(berry_out), shared_f32_rw(wilson_out), params, info);
        if (st == BM_OK && eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_CHERN, key, 0u, B, 0.0, w_ns, w_ns, init_frac);
        }
        return st;
    }

    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) ||
                         (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0);
        st = encode_chern_range(ctx, cb, sc, rvecs_in, h_r_in, gauge_in,
                                chern_out, berry_out, wilson_out, nil_buf,
                                params, 0u, split, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_nt = 0u;
        double c_ns = 0.0;
        if (split < B) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_condmat_cpu_chern_range(
                shared_f32_ro(rvecs_in), shared_f32_ro(h_r_in),
                shared_f32_ro(gauge_in), shared_f32_rw(chern_out),
                shared_f32_rw(berry_out), shared_f32_rw(wilson_out), params,
                split, B, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
                want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
                want_stats ? &c_pk : NULL, want_stats ? &c_nt : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        CmStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_CHERN, key, split, B - split, gpu_ns, c_ns,
                          w_ns, init_frac);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iterations = grid;
            info->counts[0] = hs.counts[0] + c_nt;
            info->total_value = (double)hs.total + c_tot;
            info->aux_value = ((double)hs.aux + c_aux) / (double)B;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, B);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_condmat_kpm_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf row_ptr_in, bm_condmat_buf col_idx_in,
    bm_condmat_buf vals_in, bm_condmat_buf v_vals_in,
    bm_condmat_buf energies_in, bm_condmat_buf moments_out,
    bm_condmat_buf dos_out, bm_condmat_buf cond_out,
    const bm_condmat_kpm_params *params, bm_condmat_info *info)
{
    const bm_condmat_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_kpm_bufs(ctx, row_ptr_in, col_idx_in, vals_in,
                                     v_vals_in, energies_in, moments_out,
                                     dos_out, cond_out, nil_buf, params,
                                     &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_CONDMAT_CPU || ctx->mode == BM_CONDMAT_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (ctx->mode == BM_CONDMAT_CPU ||
        (ctx->mode == BM_CONDMAT_AUTO && !any_priv &&
         (uint64_t)params->n_sites * params->n_rand_vecs <= 2048ull)) {
        return bm_cpu_condmat_kpm_f32(
            shared_u32_ro(row_ptr_in),
            params->nnz > 0u ? shared_u32_ro(col_idx_in) : NULL,
            params->nnz > 0u ? shared_f32_ro(vals_in) : NULL,
            (cond_out.buf != NULL && params->nnz > 0u) ? shared_f32_ro(v_vals_in) : NULL,
            (dos_out.buf != NULL || cond_out.buf != NULL) ? shared_f32_ro(energies_in) : NULL,
            shared_f32_rw(moments_out), shared_f32_rw(dos_out),
            shared_f32_rw(cond_out), params, info);
    }

    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        st = encode_kpm_core(ctx, cb, sc, row_ptr_in, col_idx_in, vals_in,
                             v_vals_in, energies_in, moments_out, dos_out,
                             cond_out, nil_buf, params, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];
        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, info != NULL ? &gpu_ns : NULL);
        CmStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (wst != BM_OK) return wst;
        bm_status fst = flags_to_status(hs.status_flags);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_sites;
            info->iterations = params->n_moments;
            info->counts[0] = params->nnz;
            info->counts[1] = params->n_rand_vecs;
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux / (double)params->n_moments;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, params->n_moments);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_condmat_negf_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf energies_in, bm_condmat_buf h0_l_in,
    bm_condmat_buf v_l_in, bm_condmat_buf h0_r_in, bm_condmat_buf v_r_in,
    bm_condmat_buf h_dev_in, bm_condmat_buf v_dev_in,
    bm_condmat_buf disorder_in, bm_condmat_buf trans_out,
    bm_condmat_buf ldos_out, bm_condmat_buf refl_out,
    const bm_condmat_negf_params *params, bm_condmat_info *info)
{
    const bm_condmat_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_negf_bufs(ctx, energies_in, h0_l_in, v_l_in,
                                      h0_r_in, v_r_in, h_dev_in, v_dev_in,
                                      disorder_in, trans_out, ldos_out,
                                      refl_out, nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_CONDMAT_CPU || ctx->mode == BM_CONDMAT_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->n_energies;
    const uint32_t nl = params->n_layers;
    bm_condmat_mode eff = ctx->mode;
    if (eff == BM_CONDMAT_AUTO) {
        if (any_priv) eff = BM_CONDMAT_GPU;
        else if (B <= 16u) eff = BM_CONDMAT_CPU;
        else eff = BM_CONDMAT_HETERO;
    }
    if (eff == BM_CONDMAT_CPU) {
        return bm_cpu_condmat_negf_f32(
            shared_f32_ro(energies_in), shared_f32_ro(h0_l_in),
            shared_f32_ro(v_l_in), shared_f32_ro(h0_r_in),
            shared_f32_ro(v_r_in), shared_f32_ro(h_dev_in),
            nl > 1u ? shared_f32_ro(v_dev_in) : NULL,
            shared_f32_ro(disorder_in), shared_f32_rw(trans_out),
            shared_f32_rw(ldos_out), shared_f32_rw(refl_out), params, info);
    }

    int leads_identical = 0;
    if (!any_priv) {
        size_t b_ww = (size_t)params->n_ch * params->n_ch * 2u * sizeof(float);
        leads_identical =
            (memcmp(shared_f32_ro(h0_l_in), shared_f32_ro(h0_r_in), b_ww) == 0 &&
             memcmp(shared_f32_ro(v_l_in), shared_f32_ro(v_r_in), b_ww) == 0);
    }

    const double init_frac = 0.65;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = B;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_CONDMAT_HETERO) {
        key = cm_shape_key(HOP_NEGF, B, ((uint64_t)params->n_ch << 16) | nl,
                           params->max_sr_iters,
                           (ldos_out.buf != NULL ? 1u : 0u) |
                               (refl_out.buf != NULL ? 2u : 0u));
        frac = hetero_choose_frac(ctx, HOP_NEGF, key, init_frac, &is_probe,
                                  &has_ov);
        if (is_probe != 0 && !has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = B;
        } else {
            const cm_out_stride outs[3] = {
                {trans_out, sizeof(float)},
                {ldos_out, ldos_out.buf ? (uint64_t)nl * sizeof(float) : 0ull},
                {refl_out, refl_out.buf ? sizeof(float) : 0ull},
            };
            split = choose_aligned_split_multi(B, frac, outs, 3u);
            if (split == 0u) split = (frac >= 0.5) ? B : 0u;
        }
    }

    if (split == 0u) {
        st = bm_cpu_condmat_negf_f32(
            shared_f32_ro(energies_in), shared_f32_ro(h0_l_in),
            shared_f32_ro(v_l_in), shared_f32_ro(h0_r_in),
            shared_f32_ro(v_r_in), shared_f32_ro(h_dev_in),
            nl > 1u ? shared_f32_ro(v_dev_in) : NULL,
            shared_f32_ro(disorder_in), shared_f32_rw(trans_out),
            shared_f32_rw(ldos_out), shared_f32_rw(refl_out), params, info);
        if (st == BM_OK && eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_NEGF, key, 0u, B, 0.0, w_ns, w_ns, init_frac);
        }
        return st;
    }

    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) ||
                         (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0);
        st = encode_negf_range(ctx, cb, sc, energies_in, h0_l_in, v_l_in,
                               h0_r_in, v_r_in, h_dev_in, v_dev_in, disorder_in,
                               trans_out, ldos_out, refl_out, nil_buf, params,
                               0u, split, leads_identical, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_msr = 0u;
        double c_ns = 0.0;
        if (split < B) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_condmat_cpu_negf_range(
                shared_f32_ro(energies_in), shared_f32_ro(h0_l_in),
                shared_f32_ro(v_l_in), shared_f32_ro(h0_r_in),
                shared_f32_ro(v_r_in), shared_f32_ro(h_dev_in),
                nl > 1u ? shared_f32_ro(v_dev_in) : NULL,
                shared_f32_ro(disorder_in), shared_f32_rw(trans_out),
                shared_f32_rw(ldos_out), shared_f32_rw(refl_out), params, split,
                B, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
                want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
                want_stats ? &c_pk : NULL, want_stats ? &c_msr : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        CmStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_NEGF, key, split, B - split, gpu_ns, c_ns,
                          w_ns, init_frac);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iterations = hs.max_iters > c_msr ? hs.max_iters : c_msr;
            info->counts[0] = params->n_ch;
            info->counts[1] = nl;
            info->total_value = ((double)hs.total + c_tot) / (double)B;
            info->aux_value = ldos_out.buf != NULL
                                  ? (((double)hs.aux + c_aux) / (double)((size_t)B * nl))
                                  : 0.0;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, B);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_condmat_phonon_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf qpts_in, bm_condmat_buf rvecs_in,
    bm_condmat_buf fc_in, bm_condmat_buf masses_in, bm_condmat_buf temps_in,
    bm_condmat_buf omega_out, bm_condmat_buf pol_out, bm_condmat_buf thermo_out,
    const bm_condmat_phonon_params *params, bm_condmat_info *info)
{
    const bm_condmat_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_phonon_bufs(ctx, qpts_in, rvecs_in, fc_in,
                                        masses_in, temps_in, omega_out, pol_out,
                                        thermo_out, nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_CONDMAT_CPU || ctx->mode == BM_CONDMAT_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->n_qpts;
    const uint32_t nm = params->n_atoms * params->dof;
    bm_condmat_mode eff = ctx->mode;
    if (eff == BM_CONDMAT_AUTO) {
        if (any_priv) eff = BM_CONDMAT_GPU;
        else if (B <= 32u) eff = BM_CONDMAT_CPU;
        else eff = BM_CONDMAT_HETERO;
    }
    if (eff == BM_CONDMAT_CPU) {
        return bm_cpu_condmat_phonon_f32(
            shared_f32_ro(qpts_in), shared_f32_ro(rvecs_in),
            shared_f32_ro(fc_in), shared_f32_ro(masses_in),
            thermo_out.buf != NULL ? shared_f32_ro(temps_in) : NULL,
            shared_f32_rw(omega_out), shared_f32_rw(pol_out),
            shared_f32_rw(thermo_out), params, info);
    }

    const double init_frac = 0.65;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = B;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_CONDMAT_HETERO) {
        key = cm_shape_key(HOP_PHONON, B, ((uint64_t)nm << 16) | params->n_rvecs,
                           params->n_temps,
                           (pol_out.buf != NULL ? 1u : 0u) |
                               (thermo_out.buf != NULL ? 2u : 0u));
        frac = hetero_choose_frac(ctx, HOP_PHONON, key, init_frac, &is_probe,
                                  &has_ov);
        if (is_probe != 0 && !has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = B;
        } else {
            const cm_out_stride outs[2] = {
                {omega_out, (uint64_t)nm * sizeof(float)},
                {pol_out,
                 pol_out.buf ? (uint64_t)nm * nm * 2ull * sizeof(float) : 0ull},
            };
            split = choose_aligned_split_multi(B, frac, outs, 2u);
            if (split == 0u) split = (frac >= 0.5) ? B : 0u;
        }
    }

    if (split == 0u) {
        st = bm_cpu_condmat_phonon_f32(
            shared_f32_ro(qpts_in), shared_f32_ro(rvecs_in),
            shared_f32_ro(fc_in), shared_f32_ro(masses_in),
            thermo_out.buf != NULL ? shared_f32_ro(temps_in) : NULL,
            shared_f32_rw(omega_out), shared_f32_rw(pol_out),
            shared_f32_rw(thermo_out), params, info);
        if (st == BM_OK && eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_PHONON, key, 0u, B, 0.0, w_ns, w_ns,
                          init_frac);
        }
        return st;
    }

    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const int split_th = (split < B && thermo_out.buf != NULL);
        if (split_th &&
            ![sc ensureSharedSlot:SH_THERMO
                           device:ctx->dev
                            bytes:(size_t)params->n_temps * 4u * sizeof(float)]) {
            [ctx->pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) ||
                         (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0);
        st = encode_phonon_range(
            ctx, cb, sc, qpts_in, rvecs_in, fc_in, masses_in, temps_in,
            omega_out, pol_out, split_th ? nil_buf : thermo_out,
            split_th ? sc->_sh[SH_THERMO] : nil, split_th ? 1u : B, nil_buf,
            params, 0u, split, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_soft = 0u;
        double c_th[BM_CONDMAT_MAX_PHONON_TEMPS * 4u];
        double c_ns = 0.0;
        if (split < B) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_condmat_cpu_phonon_range(
                shared_f32_ro(qpts_in), shared_f32_ro(rvecs_in),
                shared_f32_ro(fc_in), shared_f32_ro(masses_in),
                split_th ? shared_f32_ro(temps_in) : NULL,
                shared_f32_rw(omega_out), shared_f32_rw(pol_out),
                split_th ? c_th : NULL, params, split, B,
                want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
                want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
                want_stats ? &c_pk : NULL, want_stats ? &c_soft : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        CmStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        if (split_th && wst == BM_OK && cst == BM_OK &&
            flags_to_status(hs.status_flags) == BM_OK) {
            const float *g_th = (const float *)sc->_sh[SH_THERMO].contents;
            float *dst_th = shared_f32_rw(thermo_out);
            double inv_b = 1.0 / (double)B;
            for (uint32_t i = 0u; i < params->n_temps * 4u; i++) {
                float v = (float)(((double)g_th[i] + c_th[i]) * inv_b);
                if (!isfinite(v)) cst = merge_err(cst, BM_ERR_NONFINITE);
                dst_th[i] = v;
            }
        }
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_PHONON, key, split, B - split, gpu_ns, c_ns,
                          w_ns, init_frac);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iterations = params->n_rvecs;
            info->counts[0] = hs.counts[0] + c_soft;
            info->total_value = ((double)hs.total + c_tot) / (double)((size_t)B * nm);
            info->aux_value = fmax((double)hs.aux, c_aux);
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, (size_t)B * nm);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_condmat_bdg_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf h0_in, bm_condmat_buf sweeps_in,
    bm_condmat_buf u_site_in, bm_condmat_buf delta_init_in,
    bm_condmat_buf delta_out, bm_condmat_buf evals_out,
    bm_condmat_buf evecs_out, bm_condmat_buf metrics_out,
    const bm_condmat_bdg_params *params, bm_condmat_info *info)
{
    const bm_condmat_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_bdg_bufs(ctx, h0_in, sweeps_in, u_site_in,
                                     delta_init_in, delta_out, evals_out,
                                     evecs_out, metrics_out, nil_buf, params,
                                     &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_CONDMAT_CPU || ctx->mode == BM_CONDMAT_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->n_sweeps;
    const uint32_t ns = params->n_sites, m = 2u * ns;
    bm_condmat_mode eff = ctx->mode;
    if (eff == BM_CONDMAT_AUTO) {
        if (any_priv) eff = BM_CONDMAT_GPU;
        else if (B <= 8u) eff = BM_CONDMAT_CPU;
        else eff = BM_CONDMAT_HETERO;
    }
    if (eff == BM_CONDMAT_CPU) {
        return bm_cpu_condmat_bdg_f32(
            shared_f32_ro(h0_in), shared_f32_ro(sweeps_in),
            shared_f32_ro(u_site_in), shared_f32_ro(delta_init_in),
            shared_f32_rw(delta_out), shared_f32_rw(evals_out),
            shared_f32_rw(evecs_out), shared_f32_rw(metrics_out), params, info);
    }

    const double init_frac = 0.50;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = B;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_CONDMAT_HETERO) {
        key = cm_shape_key(HOP_BDG, B, ((uint64_t)ns << 16) | params->max_iters,
                           params->anderson_m,
                           (evals_out.buf != NULL ? 1u : 0u) |
                               (evecs_out.buf != NULL ? 2u : 0u));
        frac = hetero_choose_frac(ctx, HOP_BDG, key, init_frac, &is_probe,
                                  &has_ov);
        if (is_probe != 0 && !has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = B;
        } else {
            const cm_out_stride outs[4] = {
                {delta_out, (uint64_t)ns * sizeof(float)},
                {evals_out, evals_out.buf ? (uint64_t)m * sizeof(float) : 0ull},
                {evecs_out,
                 evecs_out.buf ? (uint64_t)m * m * sizeof(float) : 0ull},
                {metrics_out, metrics_out.buf ? 4ull * sizeof(float) : 0ull},
            };
            split = choose_aligned_split_multi(B, frac, outs, 4u);
            if (split == 0u) split = (frac >= 0.5) ? B : 0u;
        }
    }

    if (split == 0u) {
        st = bm_cpu_condmat_bdg_f32(
            shared_f32_ro(h0_in), shared_f32_ro(sweeps_in),
            shared_f32_ro(u_site_in), shared_f32_ro(delta_init_in),
            shared_f32_rw(delta_out), shared_f32_rw(evals_out),
            shared_f32_rw(evecs_out), shared_f32_rw(metrics_out), params, info);
        if (st == BM_OK && eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_BDG, key, 0u, B, 0.0, w_ns, w_ns, init_frac);
        }
        return st;
    }

    @autoreleasepool {
        BmCondmatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) ||
                         (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0);
        st = encode_bdg_range(ctx, cb, sc, h0_in, sweeps_in, u_site_in,
                              delta_init_in, delta_out, evals_out, evecs_out,
                              metrics_out, nil_buf, params, 0u, split,
                              want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_conv = 0u, c_mit = 0u;
        double c_ns = 0.0;
        if (split < B) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_condmat_cpu_bdg_range(
                shared_f32_ro(h0_in), shared_f32_ro(sweeps_in),
                shared_f32_ro(u_site_in), shared_f32_ro(delta_init_in),
                shared_f32_rw(delta_out), shared_f32_rw(evals_out),
                shared_f32_rw(evecs_out), shared_f32_rw(metrics_out), params,
                split, B, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
                want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
                want_stats ? &c_pk : NULL, want_stats ? &c_conv : NULL,
                want_stats ? &c_mit : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        CmStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_CONDMAT_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_BDG, key, split, B - split, gpu_ns, c_ns,
                          w_ns, init_frac);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iterations = hs.max_iters > c_mit ? hs.max_iters : c_mit;
            info->counts[0] = hs.counts[0] + c_conv;
            info->total_value = ((double)hs.total + c_tot) / (double)B;
            info->aux_value = ((double)hs.aux + c_aux) / (double)B;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, (size_t)B * ns);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}
