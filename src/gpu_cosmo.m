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

#include <baremetal/cosmo.h>
#include <baremetal/timing.h>

#define BM_COSMO_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers and range workers from src/cpu_cosmo.c
BM_COSMO_HIDDEN uint32_t bm_cosmo_pcores(void);
BM_COSMO_HIDDEN void bm_cosmo_pm3d_kdk_schedule(
    const bm_cosmo_pm3d_params *p, float *kick_out, float *drift_out);
BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_flrw_range(
    const float *models_in, const float *z_grid_in, float *dist_out,
    float *growth_rate_out, const bm_cosmo_flrw_params *params, uint32_t m0,
    uint32_t m1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *open_out, uint32_t *closed_out);
BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_transit_range(
    const float *models_in, const float *times_in, const float *obs_flux_in,
    const float *obs_sigma_in, float *flux_out, float *rv_out, float *chi2_out,
    const bm_cosmo_transit_params *params, uint32_t m0, uint32_t m1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *intr_out);
BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_lensing_range(
    const float *theta_in, const float *lenses_in, float *alpha_out,
    float *lensing_out, float *det_a_out,
    const bm_cosmo_lensing_params *params, uint32_t p0, uint32_t p1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *crit_out);
BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_pk_cl_range(
    const float *models_in, const float *k_grid_in, const float *ell_grid_in,
    const float *z_chi_in, const float *w_kern_in, const float *r_grid_in,
    float *pk_out, float *tk_out, float *cl_out, float *xi_out,
    const bm_cosmo_pk_cl_params *params, uint32_t m0, uint32_t m1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out_stat);
BM_COSMO_HIDDEN bm_status bm_cosmo_cpu_stellar_range(
    const float *models_in, const float *mu_grid_in, float *struct_out,
    float *profile_out, float *intensity_out,
    const bm_cosmo_stellar_params *params, uint32_t m0, uint32_t m1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *surf_out);

#define CS_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CS_POOL_KEEP 8u
#define CS_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define CS_SUM_BYTES ((size_t)BM_COSMO_SUMMARY_WORDS * sizeof(uint32_t))
#define CS_ST_NONFINITE 1u
#define CS_ST_RANGE 2u
#define CS_ST_MEMORY 4u
#define CS_PI 3.14159265358979323846264338327950288
#define CS_TWO_PI 6.28318530717958647692528676655900577

#define CS_HETERO_CAL_CALLS 7u
#define CS_HETERO_WINDOW 64u
#define CS_HETERO_ALONE_TICK 32u
#define CS_HETERO_MIN_FRAC 0.15
#define CS_HETERO_MAX_FRAC 0.98
#define CS_HETERO_HYSTERESIS 0.03
#define CS_HETERO_RATE_ALPHA 0.50
#define CS_HETERO_SNAP_RATIO 1.25
#define CS_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_cosmo_mode m)
{
    return m >= BM_COSMO_AUTO && m <= BM_COSMO_HETERO;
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

typedef struct cs_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} cs_mtl_range;

static inline int mtl_ranges_overlap(cs_mtl_range a, cs_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const cs_mtl_range *outs, size_t n_outs,
                              const cs_mtl_range *ins, size_t n_ins)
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
    if ((f & CS_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & CS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & CS_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct cs_out_stride {
    bm_cosmo_buf buf;
    uint64_t item_bytes;
} cs_out_stride;

static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const cs_out_stride *outs,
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

static inline const float *shared_f32_ro(bm_cosmo_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_cosmo_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// Host/device shared structs (16B-aligned)
typedef struct CsSsq {
    float sc;
    float ss;
} CsSsq;

typedef struct CsStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    float total;
    float aux;
    float peak;
    CsSsq ssq;
    float mass_tot;
    float inv_rho_bar;
    uint32_t pad[3];
} CsStatHost;

typedef struct CsFlrwP {
    uint32_t n_models, n_z, m0, m1;
    uint32_t mask, want_stats, pad0, pad1;
} CsFlrwP;

typedef struct CsTransitP {
    uint32_t n_models, n_times, m0, m1;
    uint32_t mask, want_stats, pad0, pad1;
} CsTransitP;

typedef struct CsPm3dP {
    uint32_t grid_n, nh, n_particles, n_steps;
    uint32_t fd_order, rows_per_tg, mode, want_stats;
    float box_size, inv_dx, inv_cell_vol, inv_n3;
    float kick_w, drift_w, phi_scale, vol_box;
} CsPm3dP;

typedef struct CsLensPreHost {
    uint32_t type;
    float x0, y0, strength;
    float scale, core, cphi, sphi;
    float c2phi, s2phi, qprime, b_sie;
} CsLensPreHost;

typedef struct CsLensP {
    uint32_t n_pixels, n_lenses, p0, p1;
    uint32_t mask, want_stats, pad0, pad1;
    float gext1, gext2, kext, eps_reg;
    float crit_thresh, pad2, pad3, pad4;
} CsLensP;

typedef struct CsPkClP {
    uint32_t n_models, n_k, n_ell, n_bins;
    uint32_t npairs, n_z_limber, n_r, m0;
    uint32_t m1, mask, want_stats, pad0;
    float r8_mpc_h, damping_alpha, pad1, pad2;
} CsPkClP;

typedef struct CsStellarP {
    uint32_t n_models, n_steps, n_mu, n_tau;
    uint32_t m0, m1, mask, want_stats;
    float tau_max, pad0, pad1, pad2;
} CsStellarP;

#define CS_FLRW_MAX_GL 8192u
#define CS_FLRW_MAX_RK 8192u
#define CS_RED_MAX_TG 64u
#define CS_STAT_SH_BYTES 2048u

typedef struct CsRedP {
    uint32_t count, n_tg, pad1, pad2;
} CsRedP;

typedef struct CsSumP {
    uint32_t iterations, div_tot, div_aux, use_counts;
    uint32_t c0, c1, c2, c3;
    float fixed_aux;
    uint32_t use_fixed_aux, pad0, pad1;
} CsSumP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Helpers, df2, Atomics, Radix-4/2 TG FFT, Stats & Summary
// ---------------------------------------------------------------------------

static NSString *cosmo_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define CS_ST_NONFINITE 1u\n"
        "#define CS_ST_RANGE 2u\n"
        "#define CS_ST_MEMORY 4u\n"
        "#define CS_PI 3.14159265358979323846f\n"
        "#define CS_TWO_PI 6.28318530717958647693f\n"
        "#define CS_INV_PI 0.31830988618379067154f\n"
        "#define CS_FLT_MIN 1.17549435e-38f\n"
        "#define CS_DH100 2997.92458f\n"
        "#define CS_TH100 9.7779222168f\n"
        "#define CS_MCH0 5.836f\n"
        "\n"
        "struct CsSsq { float sc; float ss; };\n"
        "struct CsStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint total_u;\n"
        "    atomic_uint aux_u;\n"
        "    atomic_uint peak_u;\n"
        "    CsSsq ssq;\n"
        "    atomic_float mass_tot;\n"
        "    float inv_rho_bar;\n"
        "    uint pad[3];\n"
        "};\n"
        "struct CsFlrwP {\n"
        "    uint n_models, n_z, m0, m1;\n"
        "    uint mask, want_stats, pad0, pad1;\n"
        "};\n"
        "struct CsTransitP {\n"
        "    uint n_models, n_times, m0, m1;\n"
        "    uint mask, want_stats, pad0, pad1;\n"
        "};\n"
        "struct CsPm3dP {\n"
        "    uint grid_n, nh, n_particles, n_steps;\n"
        "    uint fd_order, rows_per_tg, mode, want_stats;\n"
        "    float box_size, inv_dx, inv_cell_vol, inv_n3;\n"
        "    float kick_w, drift_w, phi_scale, vol_box;\n"
        "};\n"
        "struct CsLensPre {\n"
        "    uint type;\n"
        "    float x0, y0, strength;\n"
        "    float scale, core, cphi, sphi;\n"
        "    float c2phi, s2phi, qprime, b_sie;\n"
        "};\n"
        "struct CsLensP {\n"
        "    uint n_pixels, n_lenses, p0, p1;\n"
        "    uint mask, want_stats, pad0, pad1;\n"
        "    float gext1, gext2, kext, eps_reg;\n"
        "    float crit_thresh, pad2, pad3, pad4;\n"
        "};\n"
        "struct CsPkClP {\n"
        "    uint n_models, n_k, n_ell, n_bins;\n"
        "    uint npairs, n_z_limber, n_r, m0;\n"
        "    uint m1, mask, want_stats, pad0;\n"
        "    float r8_mpc_h, damping_alpha, pad1, pad2;\n"
        "};\n"
        "struct CsStellarP {\n"
        "    uint n_models, n_steps, n_mu, n_tau;\n"
        "    uint m0, m1, mask, want_stats;\n"
        "    float tau_max, pad0, pad1, pad2;\n"
        "};\n"
        "struct CsRedP { uint count, n_tg, pad1, pad2; };\n"
        "struct CsSumP {\n"
        "    uint iterations, div_tot, div_aux, use_counts;\n"
        "    uint c0, c1, c2, c3;\n"
        "    float fixed_aux;\n"
        "    uint use_fixed_aux, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline void cs_set_flag(device CsStat *st, uint fl) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "static inline bool cs_has_err(device const CsStat *st) {\n"
        "    return atomic_load_explicit((device atomic_uint *)&st->status_flags, memory_order_relaxed) != 0u;\n"
        "}\n"
        "static inline void cs_atomic_add_f(device atomic_uint *addr, float val) {\n"
        "    if (val == 0.0f) return;\n"
        "    uint old = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    while (true) {\n"
        "        uint nv = as_type<uint>(as_type<float>(old) + val);\n"
        "        if (atomic_compare_exchange_weak_explicit(addr, &old, nv,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline bool cs_pos_ok(float v) {\n"
        "    if (!isfinite(v) || !(v >= CS_FLT_MIN)) return false;\n"
        "    float inv = 1.0f / v;\n"
        "    return isfinite(inv) && inv > 0.0f;\n"
        "}\n"
        "static inline bool cs_prod_pos_ok(float a, float b) {\n"
        "    if (!isfinite(a) || !isfinite(b)) return false;\n"
        "    float p = a * b;\n"
        "    if (!isfinite(p) || !(p >= CS_FLT_MIN)) return false;\n"
        "    float inv = 1.0f / p;\n"
        "    return isfinite(inv) && inv > 0.0f;\n"
        "}\n"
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
        "static inline float2 df2_mul_f(float2 a, float b) {\n"
        "    float2 p = df2_two_prod(a.x, b);\n"
        "    return df2_two_sum(p.x, p.y + a.y * b);\n"
        "}\n"
        "static inline float2 df2_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df2_sub(a, df2_mul_f(b, q1));\n"
        "    float q2 = r.x / b.x;\n"
        "    float2 r2 = df2_sub(r, df2_mul_f(b, q2));\n"
        "    float q3 = r2.x / b.x;\n"
        "    float2 s = df2_two_sum(q1, q2);\n"
        "    return df2_two_sum(s.x, s.y + q3);\n"
        "}\n"
        "static inline float2 df2_sqrt(float2 a) {\n"
        "    if (!(a.x > 0.0f)) return float2(0.0f, 0.0f);\n"
        "    float s = sqrt(a.x);\n"
        "    float2 r = df2_sub(a, df2_two_prod(s, s));\n"
        "    float e = r.x / (2.0f * s);\n"
        "    return df2_two_sum(s, e);\n"
        "}\n"
        "static inline float2 ssq_add_f(float2 acc, float v) {\n"
        "    float av = fabs(v);\n"
        "    if (av == 0.0f) return acc;\n"
        "    if (!isfinite(av)) return float2(av, 1.0f);\n"
        "    if (!isfinite(acc.x)) return acc;\n"
        "    if (acc.x == 0.0f) return float2(av, 1.0f);\n"
        "    if (av > acc.x) {\n"
        "        float r = acc.x / av;\n"
        "        return float2(av, 1.0f + acc.y * r * r);\n"
        "    }\n"
        "    float r = av / acc.x;\n"
        "    return float2(acc.x, acc.y + r * r);\n"
        "}\n"
        "static inline float2 ssq_merge_f(float2 a, float2 b) {\n"
        "    if (b.x == 0.0f) return a;\n"
        "    if (!isfinite(b.x) || !isfinite(b.y)) return b;\n"
        "    if (!isfinite(a.x)) return a;\n"
        "    if (a.x == 0.0f) return b;\n"
        "    if (b.x > a.x) {\n"
        "        float r = a.x / b.x;\n"
        "        return float2(b.x, b.y + a.y * r * r);\n"
        "    }\n"
        "    float r = b.x / a.x;\n"
        "    return float2(a.x, a.y + b.y * r * r);\n"
        "}\n"
        "\n"
        "// Bank-conflict-free Radix-4 / Radix-2 TG-SRAM C2C FFT\n"
        "static inline uint swz16(uint i) { return i ^ ((i >> 4u) & 15u); }\n"
        "static inline float2 cmul_f2(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_tw(float2 a, float2 w, bool inv) {\n"
        "    float wy = inv ? -w.y : w.y;\n"
        "    return float2(fma(a.x, w.x, -a.y * wy), fma(a.x, wy, a.y * w.x));\n"
        "}\n"
        "static inline void fft_sync(uint t_stride) {\n"
        "    if (t_stride <= 32u) simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    else threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void radix2(thread float2 &a, thread float2 &b) {\n"
        "    float2 t = a - b; a = a + b; b = t;\n"
        "}\n"
        "static inline void radix4(thread float2 &a, thread float2 &b,\n"
        "                          thread float2 &c, thread float2 &d, bool inv) {\n"
        "    float2 t0 = a + c, t1 = a - c, t2 = b + d, t3 = b - d;\n"
        "    float2 jt3 = inv ? float2(-t3.y, t3.x) : float2(t3.y, -t3.x);\n"
        "    a = t0 + t2; c = t0 - t2; b = t1 + jt3; d = t1 - jt3;\n"
        "}\n"
        "static inline void fft_c2c_sm(threadgroup float2 *sm, uint base,\n"
        "                              uint N, uint t, uint t_stride,\n"
        "                              device const float2 *tw, bool inv) {\n"
        "    if (N == 2u) {\n"
        "        if (t == 0u) {\n"
        "            float2 v0 = sm[base + swz16(0u)], v1 = sm[base + swz16(1u)];\n"
        "            radix2(v0, v1);\n"
        "            sm[base + swz16(0u)] = v0; sm[base + swz16(1u)] = v1;\n"
        "        }\n"
        "        fft_sync(t_stride);\n"
        "        return;\n"
        "    }\n"
        "    uint mask = N - 1u;\n"
        "    uint logn = 31u - clz(N);\n"
        "    for (uint i = t; i < N; i += t_stride) {\n"
        "        uint r = reverse_bits(i) >> (32u - logn);\n"
        "        if (i < r) {\n"
        "            uint si = swz16(i), sr = swz16(r);\n"
        "            float2 tmp = sm[base + si];\n"
        "            sm[base + si] = sm[base + sr];\n"
        "            sm[base + sr] = tmp;\n"
        "        }\n"
        "    }\n"
        "    fft_sync(t_stride);\n"
        "    uint stage = 0u;\n"
        "    if ((logn & 1u) != 0u) {\n"
        "        uint nbf = N >> 1u;\n"
        "        for (uint k = t; k < nbf; k += t_stride) {\n"
        "            uint s0 = swz16(2u * k), s1 = swz16(2u * k + 1u);\n"
        "            float2 v0 = sm[base + s0], v1 = sm[base + s1];\n"
        "            radix2(v0, v1);\n"
        "            sm[base + s0] = v0; sm[base + s1] = v1;\n"
        "        }\n"
        "        fft_sync(t_stride);\n"
        "        stage = 1u;\n"
        "    }\n"
        "    for (; stage < logn; stage += 2u) {\n"
        "        uint m = 1u << stage;\n"
        "        uint step = N >> (stage + 2u);\n"
        "        uint nbf = N >> 2u;\n"
        "        for (uint k = t; k < nbf; k += t_stride) {\n"
        "            uint blk = k >> stage;\n"
        "            uint j = k & (m - 1u);\n"
        "            uint i0 = (blk << (stage + 2u)) + j;\n"
        "            uint s0 = swz16(i0), s1 = swz16(i0 + m);\n"
        "            uint s2 = swz16(i0 + 2u * m), s3 = swz16(i0 + 3u * m);\n"
        "            float2 v0 = sm[base + s0], v1 = sm[base + s1];\n"
        "            float2 v2 = sm[base + s2], v3 = sm[base + s3];\n"
        "            if (j > 0u) {\n"
        "                uint a = j * step;\n"
        "                v1 = cmul_tw(v1, tw[(2u * a) & mask], inv);\n"
        "                v2 = cmul_tw(v2, tw[(1u * a) & mask], inv);\n"
        "                v3 = cmul_tw(v3, tw[(3u * a) & mask], inv);\n"
        "            }\n"
        "            radix4(v0, v2, v1, v3, inv);\n"
        "            sm[base + s0] = v0; sm[base + s1] = v2;\n"
        "            sm[base + s2] = v1; sm[base + s3] = v3;\n"
        "        }\n"
        "        fft_sync(t_stride);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_init_stat(device CsStat *st [[buffer(0)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    atomic_store_explicit(&st->status_flags, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->max_iters, 0u, memory_order_relaxed);\n"
        "    for (uint i = 0u; i < 4u; i++) {\n"
        "        atomic_store_explicit(&st->counts[i], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    atomic_store_explicit(&st->total_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->aux_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->peak_u, 0u, memory_order_relaxed);\n"
        "    st->ssq.sc = 0.0f; st->ssq.ss = 0.0f;\n"
        "    atomic_store_explicit(&st->mass_tot, 0.0f, memory_order_relaxed);\n"
        "    st->inv_rho_bar = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void k_reduce_stats(\n"
        "    device const float *arr [[buffer(0)]],\n"
        "    device CsStat *st [[buffer(1)]],\n"
        "    device float4 *partials [[buffer(2)]],\n"
        "    constant CsRedP &p [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    threadgroup float2 s_ssq[256];\n"
        "    threadgroup float s_pk[256];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    float pk = 0.0f;\n"
        "    bool nf = false;\n"
        "    uint stride = p.n_tg * T;\n"
        "    for (uint i = tgid * T + tid; i < p.count; i += stride) {\n"
        "        float v = arr[i];\n"
        "        if (!isfinite(v)) { nf = true; continue; }\n"
        "        acc = ssq_add_f(acc, v);\n"
        "        float av = fabs(v);\n"
        "        if (av > pk) pk = av;\n"
        "    }\n"
        "    if (nf) cs_set_flag(st, CS_ST_NONFINITE);\n"
        "    s_ssq[tid] = acc; s_pk[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = T >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_ssq[tid] = ssq_merge_f(s_ssq[tid], s_ssq[tid + off]);\n"
        "            if (s_pk[tid + off] > s_pk[tid]) s_pk[tid] = s_pk[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        partials[tgid] = float4(s_ssq[0].x, s_ssq[0].y, s_pk[0], 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_reduce_merge(\n"
        "    device const float4 *partials [[buffer(0)]],\n"
        "    device CsStat *st [[buffer(1)]],\n"
        "    constant CsRedP &p [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    threadgroup float2 s_ssq[64];\n"
        "    threadgroup float s_pk[64];\n"
        "    float4 v = (tid < p.n_tg) ? partials[tid] : float4(0.0f);\n"
        "    s_ssq[tid] = float2(v.x, v.y); s_pk[tid] = v.z;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 32u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_ssq[tid] = ssq_merge_f(s_ssq[tid], s_ssq[tid + off]);\n"
        "            if (s_pk[tid + off] > s_pk[tid]) s_pk[tid] = s_pk[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->ssq.sc = s_ssq[0].x;\n"
        "        st->ssq.ss = s_ssq[0].y;\n"
        "        atomic_store_explicit(&st->peak_u, as_type<uint>(s_pk[0]), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(\n"
        "    device const CsStat *st [[buffer(0)]],\n"
        "    device uint *sum_out [[buffer(1)]],\n"
        "    constant CsSumP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint fl = atomic_load_explicit((device atomic_uint *)&st->status_flags, memory_order_relaxed);\n"
        "    float tot = as_type<float>(atomic_load_explicit((device atomic_uint *)&st->total_u, memory_order_relaxed));\n"
        "    float aux = (p.use_fixed_aux != 0u) ? p.fixed_aux\n"
        "              : as_type<float>(atomic_load_explicit((device atomic_uint *)&st->aux_u, memory_order_relaxed));\n"
        "    float pk  = as_type<float>(atomic_load_explicit((device atomic_uint *)&st->peak_u, memory_order_relaxed));\n"
        "    if (p.div_tot > 1u) tot /= float(p.div_tot);\n"
        "    if (p.div_aux > 1u) aux /= float(p.div_aux);\n"
        "    if (!isfinite(tot) || !isfinite(aux) || !isfinite(pk) ||\n"
        "        !isfinite(st->ssq.sc) || !isfinite(st->ssq.ss)) {\n"
        "        fl |= CS_ST_NONFINITE;\n"
        "    }\n"
        "    float scode = 0.0f;\n"
        "    if ((fl & CS_ST_MEMORY) != 0u) scode = 3.0f;\n"
        "    else if ((fl & CS_ST_NONFINITE) != 0u) scode = 1.0f;\n"
        "    else if ((fl & CS_ST_RANGE) != 0u) scode = 2.0f;\n"
        "    sum_out[0] = as_type<uint>(tot);\n"
        "    sum_out[1] = as_type<uint>(aux);\n"
        "    sum_out[2] = as_type<uint>(pk);\n"
        "    sum_out[3] = as_type<uint>(scode);\n"
        "    if (p.use_counts != 0u) {\n"
        "        for (uint i = 0u; i < 4u; i++) {\n"
        "            sum_out[4u + i] = atomic_load_explicit((device atomic_uint *)&st->counts[i], memory_order_relaxed);\n"
        "        }\n"
        "    } else {\n"
        "        sum_out[4] = p.c0; sum_out[5] = p.c1; sum_out[6] = p.c2; sum_out[7] = p.c3;\n"
        "    }\n"
        "    sum_out[8]  = p.iterations;\n"
        "    sum_out[9]  = as_type<uint>(st->ssq.sc);\n"
        "    sum_out[10] = as_type<uint>(st->ssq.ss);\n"
        "    sum_out[11] = fl;\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (FLRW Distances & Growth) & Pillar 2 (Mandel-Agol Transit)
// ---------------------------------------------------------------------------

static NSString *cosmo_msl_part2(void)
{
    static const char s[] =
        "\n"
        "// === PILLAR 1: Batched Curved w0-waCDM FLRW Cosmology & Linear Growth ===\n"
        "constant float k_gl4_x[4] = {\n"
        "    -0.8611363116f, -0.3399810436f, 0.3399810436f, 0.8611363116f\n"
        "};\n"
        "constant float k_gl4_w[4] = {\n"
        "    0.3478548451f, 0.6521451549f, 0.6521451549f, 0.3478548451f\n"
        "};\n"
        "\n"
        "static inline float flrw_e2_u_f(float u, float om, float ode, float orad,\n"
        "                                float ok, float w0, float wa,\n"
        "                                thread float &dlnh, thread float &oma) {\n"
        "    float e1 = exp(u);\n"
        "    float e2 = e1 * e1, e3 = e2 * e1, e4 = e2 * e2;\n"
        "    float a = 1.0f / e1;\n"
        "    float de_t = 0.0f;\n"
        "    if (ode != 0.0f) {\n"
        "        float arg = 3.0f * (1.0f + w0 + wa) * u - 3.0f * wa * (1.0f - a);\n"
        "        if (arg > 88.0f) return INFINITY;\n"
        "        float fde = (arg < -88.0f) ? 0.0f : exp(arg);\n"
        "        de_t = ode * fde;\n"
        "    }\n"
        "    float r_t = (orad != 0.0f) ? (orad * e4) : 0.0f;\n"
        "    float m_t = (om != 0.0f) ? (om * e3) : 0.0f;\n"
        "    float k_t = (ok != 0.0f) ? (ok * e2) : 0.0f;\n"
        "    float E2 = r_t + m_t + k_t + de_t;\n"
        "    if (E2 > 0.0f && isfinite(E2)) {\n"
        "        float wa_a = w0 + wa * (1.0f - a);\n"
        "        float dE2 = -4.0f * r_t - 3.0f * m_t - 2.0f * k_t - 3.0f * (1.0f + wa_a) * de_t;\n"
        "        dlnh = 0.5f * (dE2 / E2);\n"
        "        oma = m_t / E2;\n"
        "    } else {\n"
        "        dlnh = 0.0f; oma = 0.0f;\n"
        "    }\n"
        "    return E2;\n"
        "}\n"
        "\n"
        "kernel void k_flrw_val(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device const float *z_grid_in [[buffer(1)]],\n"
        "    device float *u_grid [[buffer(2)]],\n"
        "    device CsStat *st [[buffer(3)]],\n"
        "    constant CsFlrwP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    for (uint j = gid; j < p.n_z; j += gsz) {\n"
        "        float z = z_grid_in[j];\n"
        "        if (!isfinite(z)) fl |= CS_ST_NONFINITE;\n"
        "        else if (z < 0.0f || (j > 0u && z < z_grid_in[j - 1u])) fl |= CS_ST_RANGE;\n"
        "        else {\n"
        "            float u = (z < 1e-3f) ? (z * (1.0f - z * (0.5f - z * (1.0f / 3.0f)))) : log(1.0f + z);\n"
        "            if (!isfinite(u)) fl |= CS_ST_NONFINITE;\n"
        "            u_grid[j] = u;\n"
        "        }\n"
        "    }\n"
        "    uint n_mf = (p.m1 - p.m0) * 6u;\n"
        "    uint base = p.m0 * 6u;\n"
        "    for (uint i = gid; i < n_mf; i += gsz) {\n"
        "        if (!isfinite(models_in[base + i])) fl |= CS_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "struct CsFlrwPreHdr {\n"
        "    uint gl_ok, rk_ok, pad0, pad1;\n"
        "    float u0, oma0, e2_0, e3_0;\n"
        "    float e4_0, a_init, pad2, pad3;\n"
        "};\n"
        "struct CsFlrwGlNode {\n"
        "    float u, oma, e2, e3;\n"
        "    float e4, w_tl, w_chi, _pad;\n"
        "};\n"
        "struct CsFlrwRkNode {\n"
        "    float h, um, omam, e2m;\n"
        "    float e3m, e4m, ue, omae;\n"
        "    float e2e, e3e, e4e, _pad;\n"
        "};\n"
        "#define CS_FLRW_MAX_GL 8192u\n"
        "#define CS_FLRW_MAX_RK 8192u\n"
        "\n"
        "static inline float flrw_eval_pre_rk(float u, float oma_s, float e2, float e3,\n"
        "                                     float e4, float om, float ode, float orad,\n"
        "                                     float ok, float w0, float wa, float cpl,\n"
        "                                     float w3a, bool de_const,\n"
        "                                     thread float &dlnh, thread float &oma) {\n"
        "    float de_t = 0.0f;\n"
        "    if (ode != 0.0f) {\n"
        "        if (de_const) {\n"
        "            de_t = ode;\n"
        "        } else {\n"
        "            float arg = fma(cpl, u, -w3a * oma_s);\n"
        "            if (arg > 88.0f) return INFINITY;\n"
        "            de_t = (arg < -88.0f) ? 0.0f : (ode * exp(arg));\n"
        "        }\n"
        "    }\n"
        "    float r_t = orad * e4, m_t = om * e3, k_t = ok * e2;\n"
        "    float E2 = (r_t + m_t) + (k_t + de_t);\n"
        "    if (E2 > 0.0f && isfinite(E2)) {\n"
        "        float wa_a = fma(wa, oma_s, w0);\n"
        "        float dE2 = -4.0f * r_t - 3.0f * m_t - 2.0f * k_t - 3.0f * (1.0f + wa_a) * de_t;\n"
        "        float invE2 = 1.0f / E2;\n"
        "        dlnh = 0.5f * dE2 * invE2;\n"
        "        oma = m_t * invE2;\n"
        "    } else {\n"
        "        dlnh = 0.0f; oma = 0.0f;\n"
        "    }\n"
        "    return E2;\n"
        "}\n"
        "\n"
        "kernel void k_flrw_prep(\n"
        "    device const float *z_grid_in [[buffer(0)]],\n"
        "    device const float *u_grid [[buffer(1)]],\n"
        "    device CsFlrwPreHdr *hdr [[buffer(2)]],\n"
        "    device CsFlrwGlNode *gl_nodes [[buffer(3)]],\n"
        "    device CsFlrwRkNode *rk_nodes [[buffer(4)]],\n"
        "    device CsStat *st [[buffer(5)]],\n"
        "    constant CsFlrwP &p [[buffer(6)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const uint nz = p.n_z;\n"
        "    device uint *gl_end = (device uint *)(hdr + 1);\n"
        "    device uint *rk_end = gl_end + nz;\n"
        "    if (tid == 0u) {\n"
        "        uint tot_gl = 0u;\n"
        "        float u_prev = 0.0f;\n"
        "        bool g_ok = true;\n"
        "        for (uint j = 0u; j < nz; j++) {\n"
        "            float u_cur = u_grid[j];\n"
        "            float du = u_cur - u_prev;\n"
        "            if (du > 0.0f) {\n"
        "                uint nsub = clamp(uint(ceil(du * 4.0f)), 1u, 64u);\n"
        "                tot_gl += nsub * 4u;\n"
        "                u_prev = u_cur;\n"
        "            }\n"
        "            gl_end[j] = tot_gl;\n"
        "            if (tot_gl > CS_FLRW_MAX_GL) g_ok = false;\n"
        "        }\n"
        "        float a_init = clamp(0.25f / (1.0f + z_grid_in[nz - 1u]), 1e-5f, 1e-3f);\n"
        "        float x_cur = log(a_init);\n"
        "        float e1_0 = 1.0f / a_init;\n"
        "        float e2_0 = e1_0 * e1_0;\n"
        "        hdr->a_init = a_init;\n"
        "        hdr->u0 = -x_cur;\n"
        "        hdr->oma0 = 1.0f - a_init;\n"
        "        hdr->e2_0 = e2_0;\n"
        "        hdr->e3_0 = e2_0 * e1_0;\n"
        "        hdr->e4_0 = e2_0 * e2_0;\n"
        "        uint tot_rk = 0u;\n"
        "        bool r_ok = isfinite(e2_0 * e2_0);\n"
        "        for (uint seg = 0u; seg <= nz; seg++) {\n"
        "            float x_tgt = (seg < nz) ? -u_grid[nz - 1u - seg] : 0.0f;\n"
        "            float dx_tot = x_tgt - x_cur;\n"
        "            if (dx_tot > 0.0f) {\n"
        "                uint ns = clamp(uint(ceil(dx_tot / 0.05f)), 1u, 512u);\n"
        "                tot_rk += ns;\n"
        "                x_cur = x_tgt;\n"
        "            }\n"
        "            rk_end[seg] = tot_rk;\n"
        "            if (tot_rk > CS_FLRW_MAX_RK) r_ok = false;\n"
        "        }\n"
        "        hdr->gl_ok = g_ok ? 1u : 0u;\n"
        "        hdr->rk_ok = r_ok ? 1u : 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (hdr->gl_ok != 0u) {\n"
        "        for (uint j = tid; j < nz; j += T) {\n"
        "            uint g0 = (j == 0u) ? 0u : gl_end[j - 1u];\n"
        "            uint g1 = gl_end[j];\n"
        "            if (g1 > g0) {\n"
        "                float u_prev = (j == 0u) ? 0.0f : u_grid[j - 1u];\n"
        "                float du = u_grid[j] - u_prev;\n"
        "                uint nsub = (g1 - g0) >> 2u;\n"
        "                float hsub = du / float(nsub);\n"
        "                uint idx = g0;\n"
        "                for (uint sb = 0u; sb < nsub; sb++) {\n"
        "                    float umid = u_prev + (float(sb) + 0.5f) * hsub;\n"
        "                    for (uint q = 0u; q < 4u; q++) {\n"
        "                        float uq = umid + 0.5f * hsub * k_gl4_x[q];\n"
        "                        float e1 = exp(uq);\n"
        "                        float e2 = e1 * e1;\n"
        "                        float w_tl = 0.5f * hsub * k_gl4_w[q];\n"
        "                        CsFlrwGlNode nd;\n"
        "                        nd.u = uq;\n"
        "                        nd.oma = 1.0f - (1.0f / e1);\n"
        "                        nd.e2 = e2; nd.e3 = e2 * e1; nd.e4 = e2 * e2;\n"
        "                        nd.w_tl = w_tl; nd.w_chi = w_tl * e1; nd._pad = 0.0f;\n"
        "                        gl_nodes[idx++] = nd;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (hdr->rk_ok != 0u) {\n"
        "        float x_init = -hdr->u0;\n"
        "        for (uint seg = tid; seg <= nz; seg += T) {\n"
        "            uint r0 = (seg == 0u) ? 0u : rk_end[seg - 1u];\n"
        "            uint r1 = rk_end[seg];\n"
        "            if (r1 > r0) {\n"
        "                float x_prev = (seg == 0u) ? x_init : -u_grid[nz - seg];\n"
        "                float x_tgt = (seg < nz) ? -u_grid[nz - 1u - seg] : 0.0f;\n"
        "                uint ns = r1 - r0;\n"
        "                float hs = (x_tgt - x_prev) / float(ns);\n"
        "                for (uint stp = 0u; stp < ns; stp++) {\n"
        "                    float xs = x_prev + float(stp) * hs;\n"
        "                    float um = -(xs + 0.5f * hs), ue = -(xs + hs);\n"
        "                    float e1m = exp(um), e2m = e1m * e1m;\n"
        "                    float e1e = exp(ue), e2e = e1e * e1e;\n"
        "                    CsFlrwRkNode nd;\n"
        "                    nd.h = hs;\n"
        "                    nd.um = um; nd.omam = 1.0f - (1.0f / e1m);\n"
        "                    nd.e2m = e2m; nd.e3m = e2m * e1m; nd.e4m = e2m * e2m;\n"
        "                    nd.ue = ue; nd.omae = 1.0f - (1.0f / e1e);\n"
        "                    nd.e2e = e2e; nd.e3e = e2e * e1e; nd.e4e = e2e * e2e;\n"
        "                    nd._pad = 0.0f;\n"
        "                    rk_nodes[r0 + stp] = nd;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flrw_eval(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device const float *z_grid_in [[buffer(1)]],\n"
        "    device const float *u_grid [[buffer(2)]],\n"
        "    device float *dist_out [[buffer(3)]],\n"
        "    device float *growth_rate_out [[buffer(4)]],\n"
        "    device CsStat *st [[buffer(5)]],\n"
        "    constant CsFlrwP &p [[buffer(6)]],\n"
        "    device const CsFlrwPreHdr *hdr [[buffer(7)]],\n"
        "    device const CsFlrwGlNode *gl_nodes [[buffer(8)]],\n"
        "    device const CsFlrwRkNode *rk_nodes [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint m = p.m0 + gid;\n"
        "    bool act = (m < p.m1);\n"
        "    float tot_chi = 0.0f, tot_dp = 0.0f;\n"
        "    uint n_op = 0u, n_cl = 0u, fl = 0u;\n"
        "    if (act) {\n"
        "        const uint nz = p.n_z;\n"
        "        float om = models_in[m * 6u + 0u];\n"
        "        float ode = models_in[m * 6u + 1u];\n"
        "        float orad = models_in[m * 6u + 2u];\n"
        "        float w0 = models_in[m * 6u + 3u];\n"
        "        float wa = models_in[m * 6u + 4u];\n"
        "        float h = models_in[m * 6u + 5u];\n"
        "        if (om < 0.0f || orad < 0.0f || !cs_pos_ok(h) || !cs_prod_pos_ok(100.0f, h)) {\n"
        "            fl |= CS_ST_RANGE;\n"
        "        } else {\n"
        "            float ok = (1.0f - om) - ode - orad;\n"
        "            float h0 = 100.0f * h;\n"
        "            float dh = CS_DH100 / h;\n"
        "            float th = CS_TH100 / h;\n"
        "            float cpl = 3.0f * (1.0f + w0 + wa);\n"
        "            float w3a = 3.0f * wa;\n"
        "            bool de_const = (ode != 0.0f && w0 == -1.0f && wa == 0.0f);\n"
        "            float sqk = sqrt(fabs(ok));\n"
        "            float dh_sqk = (sqk > 0.0f) ? (dh / sqk) : dh;\n"
        "            bool use_v4 = ((p.mask & 2u) != 0u);\n"
        "            device float4 *dist4 = (device float4 *)dist_out;\n"
        "            if (!isfinite(dh) || !isfinite(th)) fl |= CS_ST_NONFINITE;\n"
        "            if (fl == 0u) {\n"
        "                float2 chi_c = float2(0.0f, 0.0f);\n"
        "                float2 tl_c = float2(0.0f, 0.0f);\n"
        "                device const uint *gl_end = (device const uint *)(hdr + 1);\n"
        "                device const uint *rk_end = gl_end + nz;\n"
        "                bool use_gl_pre = (hdr->gl_ok != 0u);\n"
        "                uint gi = 0u;\n"
        "                float u_prev = 0.0f;\n"
        "                float dummy1 = 0.0f, dummy2 = 0.0f;\n"
        "                for (uint j = 0u; j < nz && fl == 0u; j++) {\n"
        "                    if (use_gl_pre) {\n"
        "                        uint gend = gl_end[j];\n"
        "                        float s_chi = 0.0f, s_tl = 0.0f;\n"
        "                        for (; gi < gend; gi++) {\n"
        "                            CsFlrwGlNode nd = gl_nodes[gi];\n"
        "                            float de_t = 0.0f;\n"
        "                            if (ode != 0.0f) {\n"
        "                                if (de_const) {\n"
        "                                    de_t = ode;\n"
        "                                } else {\n"
        "                                    float arg = fma(cpl, nd.u, -w3a * nd.oma);\n"
        "                                    if (arg > 88.0f) { fl |= CS_ST_NONFINITE; break; }\n"
        "                                    de_t = (arg < -88.0f) ? 0.0f : (ode * exp(arg));\n"
        "                                }\n"
        "                            }\n"
        "                            float E2 = fma(orad, nd.e4, fma(om, nd.e3, fma(ok, nd.e2, de_t)));\n"
        "                            if (!isfinite(E2)) { fl |= CS_ST_NONFINITE; break; }\n"
        "                            if (!(E2 > 1e-30f)) { fl |= CS_ST_RANGE; break; }\n"
        "                            float invE = rsqrt(E2);\n"
        "                            s_tl = fma(nd.w_tl, invE, s_tl);\n"
        "                            s_chi = fma(nd.w_chi, invE, s_chi);\n"
        "                        }\n"
        "                        chi_c = df2_add_f(chi_c, s_chi);\n"
        "                        tl_c = df2_add_f(tl_c, s_tl);\n"
        "                    } else {\n"
        "                        float u_cur = u_grid[j];\n"
        "                        float du = u_cur - u_prev;\n"
        "                        if (du > 0.0f) {\n"
        "                            uint nsub = clamp(uint(ceil(du * 4.0f)), 1u, 64u);\n"
        "                            float hsub = du / float(nsub);\n"
        "                            float s_chi = 0.0f, s_tl = 0.0f;\n"
        "                            for (uint sb = 0u; sb < nsub; sb++) {\n"
        "                                float umid = u_prev + (float(sb) + 0.5f) * hsub;\n"
        "                                for (uint q = 0u; q < 4u; q++) {\n"
        "                                    float uq = umid + 0.5f * hsub * k_gl4_x[q];\n"
        "                                    float E2 = flrw_e2_u_f(uq, om, ode, orad, ok, w0, wa, dummy1, dummy2);\n"
        "                                    if (!isfinite(E2)) { fl |= CS_ST_NONFINITE; break; }\n"
        "                                    if (!(E2 > 1e-30f)) { fl |= CS_ST_RANGE; break; }\n"
        "                                    float invE = rsqrt(E2);\n"
        "                                    s_tl = fma(k_gl4_w[q], invE, s_tl);\n"
        "                                    s_chi = fma(k_gl4_w[q] * exp(uq), invE, s_chi);\n"
        "                                }\n"
        "                                if (fl != 0u) break;\n"
        "                            }\n"
        "                            chi_c = df2_add_f(chi_c, 0.5f * hsub * s_chi);\n"
        "                            tl_c = df2_add_f(tl_c, 0.5f * hsub * s_tl);\n"
        "                            u_prev = u_cur;\n"
        "                        }\n"
        "                    }\n"
        "                    if (fl != 0u) break;\n"
        "                    float opz = 1.0f + z_grid_in[j];\n"
        "                    float a_j = 1.0f / opz;\n"
        "                    float e2j = opz * opz;\n"
        "                    float de_j = 0.0f;\n"
        "                    if (ode != 0.0f) {\n"
        "                        if (de_const) {\n"
        "                            de_j = ode;\n"
        "                        } else {\n"
        "                            float argj = fma(cpl, u_grid[j], -w3a * (1.0f - a_j));\n"
        "                            if (argj > 88.0f) { fl |= CS_ST_NONFINITE; break; }\n"
        "                            de_j = (argj < -88.0f) ? 0.0f : (ode * exp(argj));\n"
        "                        }\n"
        "                    }\n"
        "                    float E2j = fma(orad, e2j * e2j, fma(om, e2j * opz, fma(ok, e2j, de_j)));\n"
        "                    if (!isfinite(E2j)) { fl |= CS_ST_NONFINITE; break; }\n"
        "                    if (!(E2j > 1e-30f)) { fl |= CS_ST_RANGE; break; }\n"
        "                    float Ej = sqrt(E2j);\n"
        "                    float chi_dim = chi_c.x + chi_c.y;\n"
        "                    float tl_dim = tl_c.x + tl_c.y;\n"
        "                    float chi_mpc = dh * chi_dim;\n"
        "                    float tl_gyr = th * tl_dim;\n"
        "                    float xk = ok * chi_dim * chi_dim;\n"
        "                    float dm;\n"
        "                    if (fabs(xk) < 1e-4f) {\n"
        "                        dm = chi_mpc * fma(xk, fma(xk, 0.008333333f, 0.16666667f), 1.0f);\n"
        "                    } else if (ok > 0.0f) {\n"
        "                        float ash = sqk * chi_dim;\n"
        "                        if (ash > 88.0f) { fl |= CS_ST_NONFINITE; break; }\n"
        "                        dm = dh_sqk * sinh(ash);\n"
        "                    } else {\n"
        "                        dm = dh_sqk * sin(sqk * chi_dim);\n"
        "                    }\n"
        "                    float Hz = h0 * Ej;\n"
        "                    float dl = opz * dm;\n"
        "                    float da = dm * a_j;\n"
        "                    float dv = (dh * dm * dm) / Ej;\n"
        "                    if (!isfinite(Hz) || !isfinite(chi_mpc) || !isfinite(dm) ||\n"
        "                        !isfinite(dl) || !isfinite(da) || !isfinite(tl_gyr) || !isfinite(dv)) {\n"
        "                        fl |= CS_ST_NONFINITE; break;\n"
        "                    }\n"
        "                    if (use_v4) {\n"
        "                        ulong bo4 = (ulong(m) * nz + j) * 2ul;\n"
        "                        dist4[bo4 + 0ul] = float4(Hz, chi_mpc, dm, dl);\n"
        "                        dist4[bo4 + 1ul] = float4(da, tl_gyr, dv, 0.0f);\n"
        "                    } else {\n"
        "                        ulong bo = (ulong(m) * nz + j) * 8ul;\n"
        "                        dist_out[bo + 0ul] = Hz;\n"
        "                        dist_out[bo + 1ul] = chi_mpc;\n"
        "                        dist_out[bo + 2ul] = dm;\n"
        "                        dist_out[bo + 3ul] = dl;\n"
        "                        dist_out[bo + 4ul] = da;\n"
        "                        dist_out[bo + 5ul] = tl_gyr;\n"
        "                        dist_out[bo + 6ul] = dv;\n"
        "                    }\n"
        "                    tot_chi += chi_mpc;\n"
        "                }\n"
        "                // Linear growth Riccati RK4 forward in x = ln(a) from x_init to 0\n"
        "                if (fl == 0u) {\n"
        "                    float a_init = hdr->a_init;\n"
        "                    float f = (om == 0.0f) ? 0.0f : (1.0f / (1.0f + (2.0f * orad) / (3.0f * om * a_init)));\n"
        "                    float2 lnD = float2(0.0f, 0.0f);\n"
        "                    if (hdr->rk_ok != 0u) {\n"
        "                        float dl1, om1, dl2, om2, dl4, om4;\n"
        "                        float e1 = flrw_eval_pre_rk(hdr->u0, hdr->oma0, hdr->e2_0, hdr->e3_0, hdr->e4_0,\n"
        "                                                    om, ode, orad, ok, w0, wa, cpl, w3a, de_const, dl1, om1);\n"
        "                        if (!isfinite(e1)) fl |= CS_ST_NONFINITE;\n"
        "                        else if (!(e1 > 1e-30f)) fl |= CS_ST_RANGE;\n"
        "                        uint ri = 0u;\n"
        "                        for (uint seg = 0u; seg <= nz && fl == 0u; seg++) {\n"
        "                            uint rend = rk_end[seg];\n"
        "                            for (; ri < rend; ri++) {\n"
        "                                CsFlrwRkNode nd = rk_nodes[ri];\n"
        "                                float e2 = flrw_eval_pre_rk(nd.um, nd.omam, nd.e2m, nd.e3m, nd.e4m,\n"
        "                                                            om, ode, orad, ok, w0, wa, cpl, w3a, de_const, dl2, om2);\n"
        "                                float e4 = flrw_eval_pre_rk(nd.ue, nd.omae, nd.e2e, nd.e3e, nd.e4e,\n"
        "                                                            om, ode, orad, ok, w0, wa, cpl, w3a, de_const, dl4, om4);\n"
        "                                if (!isfinite(e2) || !isfinite(e4)) { fl |= CS_ST_NONFINITE; break; }\n"
        "                                if (!(e2 > 1e-30f) || !(e4 > 1e-30f)) { fl |= CS_ST_RANGE; break; }\n"
        "                                float hs = nd.h, hs6 = hs * (1.0f / 6.0f);\n"
        "                                float f_old = f;\n"
        "                                float kf1 = 1.5f * om1 - f_old * f_old - (2.0f + dl1) * f_old;\n"
        "                                float fm1 = fma(0.5f * hs, kf1, f_old);\n"
        "                                float kf2 = 1.5f * om2 - fm1 * fm1 - (2.0f + dl2) * fm1;\n"
        "                                float fm2 = fma(0.5f * hs, kf2, f_old);\n"
        "                                float kf3 = 1.5f * om2 - fm2 * fm2 - (2.0f + dl2) * fm2;\n"
        "                                float fm3 = fma(hs, kf3, f_old);\n"
        "                                float kf4 = 1.5f * om4 - fm3 * fm3 - (2.0f + dl4) * fm3;\n"
        "                                f = fma(hs6, kf1 + 2.0f * (kf2 + kf3) + kf4, f_old);\n"
        "                                lnD = df2_add_f(lnD, hs6 * (f_old + 2.0f * (fm1 + fm2) + fm3));\n"
        "                                if (!isfinite(f) || !isfinite(lnD.x)) { fl |= CS_ST_NONFINITE; break; }\n"
        "                                dl1 = dl4; om1 = om4;\n"
        "                            }\n"
        "                            if (seg < nz && fl == 0u) {\n"
        "                                uint j = (nz - 1u) - seg;\n"
        "                                dist_out[(ulong(m) * nz + j) * 8ul + 7ul] = lnD.x + lnD.y;\n"
        "                                if ((p.mask & 1u) != 0u) growth_rate_out[ulong(m) * nz + j] = f;\n"
        "                            }\n"
        "                        }\n"
        "                    } else {\n"
        "                        float x_cur = log(a_init);\n"
        "                        for (int j = int(nz) - 1; j >= -1 && fl == 0u; j--) {\n"
        "                            float x_tgt = (j >= 0) ? -u_grid[j] : 0.0f;\n"
        "                            float dx_tot = x_tgt - x_cur;\n"
        "                            if (dx_tot > 0.0f) {\n"
        "                                uint ns = clamp(uint(ceil(dx_tot / 0.05f)), 1u, 512u);\n"
        "                                float hs = dx_tot / float(ns);\n"
        "                                float dl1, om1, dl2, om2, dl4, om4;\n"
        "                                float e1 = flrw_e2_u_f(-x_cur, om, ode, orad, ok, w0, wa, dl1, om1);\n"
        "                                if (!isfinite(e1)) { fl |= CS_ST_NONFINITE; }\n"
        "                                else if (!(e1 > 1e-30f)) { fl |= CS_ST_RANGE; }\n"
        "                                for (uint stp = 0u; stp < ns && fl == 0u; stp++) {\n"
        "                                    float xs = x_cur + float(stp) * hs;\n"
        "                                    float e2 = flrw_e2_u_f(-(xs + 0.5f * hs), om, ode, orad, ok, w0, wa, dl2, om2);\n"
        "                                    float e4 = flrw_e2_u_f(-(xs + hs), om, ode, orad, ok, w0, wa, dl4, om4);\n"
        "                                    if (!isfinite(e2) || !isfinite(e4)) { fl |= CS_ST_NONFINITE; break; }\n"
        "                                    if (!(e2 > 1e-30f) || !(e4 > 1e-30f)) { fl |= CS_ST_RANGE; break; }\n"
        "                                    float f_old = f;\n"
        "                                    float kf1 = 1.5f * om1 - f_old * f_old - (2.0f + dl1) * f_old;\n"
        "                                    float fm1 = f_old + 0.5f * hs * kf1;\n"
        "                                    float kf2 = 1.5f * om2 - fm1 * fm1 - (2.0f + dl2) * fm1;\n"
        "                                    float fm2 = f_old + 0.5f * hs * kf2;\n"
        "                                    float kf3 = 1.5f * om2 - fm2 * fm2 - (2.0f + dl2) * fm2;\n"
        "                                    float fm3 = f_old + hs * kf3;\n"
        "                                    float kf4 = 1.5f * om4 - fm3 * fm3 - (2.0f + dl4) * fm3;\n"
        "                                    f = f_old + (hs / 6.0f) * (kf1 + 2.0f * (kf2 + kf3) + kf4);\n"
        "                                    lnD = df2_add_f(lnD, (hs / 6.0f) * (f_old + 2.0f * (fm1 + fm2) + fm3));\n"
        "                                    if (!isfinite(f) || !isfinite(lnD.x)) { fl |= CS_ST_NONFINITE; break; }\n"
        "                                    dl1 = dl4; om1 = om4;\n"
        "                                }\n"
        "                                x_cur = x_tgt;\n"
        "                            }\n"
        "                            if (j >= 0 && fl == 0u) {\n"
        "                                dist_out[(ulong(m) * nz + uint(j)) * 8ul + 7ul] = lnD.x + lnD.y;\n"
        "                                if ((p.mask & 1u) != 0u) growth_rate_out[ulong(m) * nz + uint(j)] = f;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    if (fl == 0u) {\n"
        "                        float lnD0 = lnD.x + lnD.y;\n"
        "                        if (!isfinite(lnD0)) fl |= CS_ST_NONFINITE;\n"
        "                        else {\n"
        "                            if (ok > 1e-6f) n_op = 1u;\n"
        "                            else if (ok < -1e-6f) n_cl = 1u;\n"
        "                            for (uint j = 0u; j < nz; j++) {\n"
        "                                ulong bo = (ulong(m) * nz + j) * 8ul + 7ul;\n"
        "                                float dp = exp(dist_out[bo] - lnD0);\n"
        "                                if (!isfinite(dp)) fl |= CS_ST_NONFINITE;\n"
        "                                dist_out[bo] = dp;\n"
        "                                tot_dp += dp;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float sg_chi = simd_sum(act ? tot_chi : 0.0f);\n"
        "        float sg_dp = simd_sum(act ? tot_dp : 0.0f);\n"
        "        uint sg_op = simd_sum(n_op);\n"
        "        uint sg_cl = simd_sum(n_cl);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            cs_atomic_add_f(&st->total_u, sg_chi);\n"
        "            cs_atomic_add_f(&st->aux_u, sg_dp);\n"
        "            if (sg_op > 0u) atomic_fetch_add_explicit(&st->counts[0], sg_op, memory_order_relaxed);\n"
        "            if (sg_cl > 0u) atomic_fetch_add_explicit(&st->counts[1], sg_cl, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// === PILLAR 2: Batched Mandel-Agol Quadratic Transit & Keplerian RV ===\n"
        "static inline float2 df2_rc1(float2 e) {\n"
        "    if (e.x < 1e-4f) {\n"
        "        float2 p = df2_add_f(df2_mul_f(e, -1.0f / 7.0f), 0.2f);\n"
        "        p = df2_add_f(df2_mul(p, e), -1.0f / 3.0f);\n"
        "        return df2_add_f(df2_mul(p, e), 1.0f);\n"
        "    }\n"
        "    float2 se = df2_sqrt(e);\n"
        "    // Accurate atan(se.x + se.y) via 1st-order Taylor correction atan(x+h) = atan(x) + h/(1+x^2)\n"
        "    float a0 = atan(se.x);\n"
        "    float2 a = df2_two_sum(a0, se.y / (1.0f + se.x * se.x));\n"
        "    return df2_div(a, se);\n"
        "}\n"
        "\n"
        "static inline void df2_carlson_rf_rd(float2 y0, thread float2 &rf_out, thread float2 &rd_out) {\n"
        "    float2 x = float2(0.0f, 0.0f), y = y0, z = float2(1.0f, 0.0f);\n"
        "    float2 sum_d = float2(0.0f, 0.0f);\n"
        "    float fac = 1.0f;\n"
        "    for (uint it = 0u; it < 7u; it++) {\n"
        "        float2 sx = df2_sqrt(x), sy = df2_sqrt(y), sz = df2_sqrt(z);\n"
        "        float2 lam = df2_add(df2_mul(sx, df2_add(sy, sz)), df2_mul(sy, sz));\n"
        "        float2 den = df2_mul(sz, df2_add(z, lam));\n"
        "        sum_d = df2_add(sum_d, df2_div(float2(3.0f * fac, 0.0f), den));\n"
        "        fac *= 0.25f;\n"
        "        x = df2_mul_f(df2_add(x, lam), 0.25f);\n"
        "        y = df2_mul_f(df2_add(y, lam), 0.25f);\n"
        "        z = df2_mul_f(df2_add(z, lam), 0.25f);\n"
        "        float A = (x.x + y.x + z.x) * (1.0f / 3.0f);\n"
        "        if (fmax(fabs(x.x - A), fmax(fabs(y.x - A), fabs(z.x - A))) < 1e-4f * A) break;\n"
        "    }\n"
        "    {\n"
        "        float2 A = df2_div(df2_add(df2_add(x, y), z), float2(3.0f, 0.0f));\n"
        "        float2 X = df2_div(df2_sub(A, x), A);\n"
        "        float2 Y = df2_div(df2_sub(A, y), A);\n"
        "        float2 Z = float2(-(X.x + Y.x), -(X.y + Y.y));\n"
        "        float2 E2 = df2_sub(df2_mul(X, Y), df2_mul(Z, Z));\n"
        "        float2 E3 = df2_mul(df2_mul(X, Y), Z);\n"
        "        float poly = 1.0f - 0.1f * E2.x + E3.x / 14.0f + (E2.x * E2.x) / 24.0f - (3.0f / 44.0f) * E2.x * E3.x;\n"
        "        rf_out = df2_div(df2_two_sum(poly, -0.1f * E2.y), df2_sqrt(A));\n"
        "    }\n"
        "    {\n"
        "        float2 A = df2_mul_f(df2_add(df2_add(x, y), df2_mul_f(z, 3.0f)), 0.2f);\n"
        "        float2 X = df2_div(df2_sub(A, x), A);\n"
        "        float2 Y = df2_div(df2_sub(A, y), A);\n"
        "        float2 Z = df2_div(float2(-(X.x + Y.x), -(X.y + Y.y)), float2(3.0f, 0.0f));\n"
        "        float xf = X.x, yf = Y.x, zf = Z.x;\n"
        "        float E2 = xf * yf - 6.0f * zf * zf;\n"
        "        float E3 = (3.0f * xf * yf - 8.0f * zf * zf) * zf;\n"
        "        float E4 = 3.0f * (xf * yf - zf * zf) * zf * zf;\n"
        "        float E5 = xf * yf * zf * zf * zf;\n"
        "        float poly = 1.0f - (3.0f / 14.0f) * E2 + E3 / 6.0f + (9.0f / 88.0f) * E2 * E2\n"
        "                   - (3.0f / 22.0f) * E4 - (9.0f / 52.0f) * E2 * E3 + (3.0f / 26.0f) * E5;\n"
        "        float2 A32 = df2_mul(A, df2_sqrt(A));\n"
        "        rd_out = df2_add(sum_d, df2_div(float2(fac * poly, 0.0f), A32));\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float2 df2_carlson_rj(float2 y0, float2 p0) {\n"
        "    float2 x = float2(0.0f, 0.0f), y = y0, z = float2(1.0f, 0.0f), p = p0;\n"
        "    float2 delta = df2_mul(p0, df2_mul(df2_sub(p0, y0), df2_sub(p0, float2(1.0f, 0.0f))));\n"
        "    if (delta.x < 0.0f) delta = float2(0.0f, 0.0f);\n"
        "    float2 sum = float2(0.0f, 0.0f);\n"
        "    float fac = 1.0f;\n"
        "    for (uint it = 0u; it < 8u; it++) {\n"
        "        float2 sx = df2_sqrt(x), sy = df2_sqrt(y), sz = df2_sqrt(z), sp = df2_sqrt(p);\n"
        "        float2 lam = df2_add(df2_mul(sx, df2_add(sy, sz)), df2_mul(sy, sz));\n"
        "        float2 d = df2_mul(df2_add(sp, sx), df2_mul(df2_add(sp, sy), df2_add(sp, sz)));\n"
        "        float2 e = df2_div(delta, df2_mul(d, d));\n"
        "        sum = df2_add(sum, df2_mul(df2_div(float2(6.0f * fac, 0.0f), d), df2_rc1(e)));\n"
        "        fac *= 0.25f;\n"
        "        delta = df2_mul_f(delta, 0.015625f);\n"
        "        x = df2_mul_f(df2_add(x, lam), 0.25f);\n"
        "        y = df2_mul_f(df2_add(y, lam), 0.25f);\n"
        "        z = df2_mul_f(df2_add(z, lam), 0.25f);\n"
        "        p = df2_mul_f(df2_add(p, lam), 0.25f);\n"
        "        float A = 0.2f * (x.x + y.x + z.x + 2.0f * p.x);\n"
        "        float md = fmax(fmax(fabs(x.x - A), fabs(y.x - A)), fmax(fabs(z.x - A), fabs(p.x - A)));\n"
        "        if (md < 1e-4f * A) break;\n"
        "    }\n"
        "    float2 A = df2_mul_f(df2_add(df2_add(x, y), df2_add(z, df2_mul_f(p, 2.0f))), 0.2f);\n"
        "    float xf = (A.x - x.x) / A.x, yf = (A.x - y.x) / A.x;\n"
        "    float zf = (A.x - z.x) / A.x, pf = (A.x - p.x) / A.x;\n"
        "    float E2 = xf * yf + xf * zf + yf * zf - 3.0f * pf * pf;\n"
        "    float E3 = xf * yf * zf + 2.0f * E2 * pf + 4.0f * pf * pf * pf;\n"
        "    float E4 = (2.0f * xf * yf * zf + E2 * pf + 3.0f * pf * pf * pf) * pf;\n"
        "    float E5 = xf * yf * zf * pf * pf;\n"
        "    float poly = 1.0f - (3.0f / 14.0f) * E2 + E3 / 6.0f + (9.0f / 88.0f) * E2 * E2\n"
        "               - (3.0f / 22.0f) * E4 - (9.0f / 52.0f) * E2 * E3 + (3.0f / 26.0f) * E5;\n"
        "    float2 A32 = df2_mul(A, df2_sqrt(A));\n"
        "    return df2_add(sum, df2_div(float2(fac * poly, 0.0f), A32));\n"
        "}\n"
        "\n"
        "static inline void f32_carlson_rf_rd(float y0, thread float &rf_out, thread float &rd_out) {\n"
        "    float x = 0.0f, y = y0, z = 1.0f, sum_d = 0.0f, fac = 1.0f;\n"
        "    for (uint it = 0u; it < 5u; it++) {\n"
        "        float sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);\n"
        "        float lam = fma(sx, sy + sz, sy * sz);\n"
        "        sum_d += (3.0f * fac) / (sz * (z + lam));\n"
        "        fac *= 0.25f;\n"
        "        x = 0.25f * (x + lam); y = 0.25f * (y + lam); z = 0.25f * (z + lam);\n"
        "        float A = (x + y + z) * (1.0f / 3.0f);\n"
        "        if (fmax(fabs(x - A), fmax(fabs(y - A), fabs(z - A))) < 2e-3f * A) break;\n"
        "    }\n"
        "    {\n"
        "        float A = (x + y + z) * (1.0f / 3.0f), invA = 1.0f / A;\n"
        "        float X = (A - x) * invA, Y = (A - y) * invA, Z = -(X + Y);\n"
        "        float E2 = fma(X, Y, -Z * Z), E3 = X * Y * Z;\n"
        "        rf_out = (1.0f - 0.1f * E2 + E3 / 14.0f + (E2 * E2) / 24.0f - (3.0f / 44.0f) * E2 * E3) / sqrt(A);\n"
        "    }\n"
        "    {\n"
        "        float A = 0.2f * (x + y + 3.0f * z), invA = 1.0f / A;\n"
        "        float X = (A - x) * invA, Y = (A - y) * invA, Z = -(X + Y) * (1.0f / 3.0f);\n"
        "        float E2 = fma(X, Y, -6.0f * Z * Z), E3 = (3.0f * X * Y - 8.0f * Z * Z) * Z;\n"
        "        float E4 = 3.0f * (X * Y - Z * Z) * Z * Z, E5 = X * Y * Z * Z * Z;\n"
        "        float poly = 1.0f - (3.0f / 14.0f) * E2 + E3 / 6.0f + (9.0f / 88.0f) * E2 * E2\n"
        "                   - (3.0f / 22.0f) * E4 - (9.0f / 52.0f) * E2 * E3 + (3.0f / 26.0f) * E5;\n"
        "        rd_out = sum_d + (fac * poly) / (A * sqrt(A));\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float f32_carlson_rj(float y0, float p0) {\n"
        "    float x = 0.0f, y = y0, z = 1.0f, p = p0;\n"
        "    float delta = fmax(0.0f, p0 * (p0 - y0) * (p0 - 1.0f));\n"
        "    float sum = 0.0f, fac = 1.0f;\n"
        "    for (uint it = 0u; it < 6u; it++) {\n"
        "        float sx = sqrt(x), sy = sqrt(y), sz = sqrt(z), sp = sqrt(p);\n"
        "        float lam = fma(sx, sy + sz, sy * sz);\n"
        "        float d = (sp + sx) * (sp + sy) * (sp + sz);\n"
        "        float e = delta / (d * d);\n"
        "        float rc = (e < 1e-3f) ? (1.0f + e * (-1.0f / 3.0f + e * (0.2f - e / 7.0f)))\n"
        "                               : (atan(sqrt(e)) / sqrt(e));\n"
        "        sum += (6.0f * fac * rc) / d;\n"
        "        fac *= 0.25f; delta *= 0.015625f;\n"
        "        x = 0.25f * (x + lam); y = 0.25f * (y + lam); z = 0.25f * (z + lam); p = 0.25f * (p + lam);\n"
        "        float A = 0.2f * (x + y + z + 2.0f * p);\n"
        "        if (fmax(fmax(fabs(x - A), fabs(y - A)), fmax(fabs(z - A), fabs(p - A))) < 2e-3f * A) break;\n"
        "    }\n"
        "    float A = 0.2f * (x + y + z + 2.0f * p), invA = 1.0f / A;\n"
        "    float X = (A - x) * invA, Y = (A - y) * invA, Z = (A - z) * invA, P = (A - p) * invA;\n"
        "    float E2 = X * Y + X * Z + Y * Z - 3.0f * P * P;\n"
        "    float E3 = X * Y * Z + 2.0f * E2 * P + 4.0f * P * P * P;\n"
        "    float E4 = (2.0f * X * Y * Z + E2 * P + 3.0f * P * P * P) * P;\n"
        "    float E5 = X * Y * Z * P * P;\n"
        "    float poly = 1.0f - (3.0f / 14.0f) * E2 + E3 / 6.0f + (9.0f / 88.0f) * E2 * E2\n"
        "               - (3.0f / 22.0f) * E4 - (9.0f / 52.0f) * E2 * E3 + (3.0f / 26.0f) * E5;\n"
        "    return sum + (fac * poly) / (A * sqrt(A));\n"
        "}\n"
        "\n"
        "static inline float mandel_agol_quad_f(float z, float p, float c0,\n"
        "                                       float c2, float c4, float inv_omega) {\n"
        "    if (z >= 1.0f + p) return 1.0f;\n"
        "    if (p >= 1.0f && z <= p - 1.0f) return 0.0f;\n"
        "    float p2 = p * p, z2 = z * z;\n"
        "    float I0, I2;\n"
        "    if (z <= 1.0f - p) {\n"
        "        I0 = p2;\n"
        "        I2 = p2 * (1.0f - z2 - 0.5f * p2);\n"
        "    } else {\n"
        "        float a = (z - p) * (z - p), b = (z + p) * (z + p);\n"
        "        float ck0 = clamp((p2 + z2 - 1.0f) / (2.0f * p * z), -1.0f, 1.0f);\n"
        "        float ck1 = clamp((1.0f - p2 + z2) / (2.0f * z), -1.0f, 1.0f);\n"
        "        float k0 = acos(ck0), k1 = acos(ck1);\n"
        "        float disc = (1.0f - a) * (b - 1.0f);\n"
        "        float sq = disc > 0.0f ? sqrt(disc) : 0.0f;\n"
        "        I0 = (p2 * k0 + k1 - 0.5f * sq) * CS_INV_PI;\n"
        "        float eta1 = 0.5f * CS_INV_PI * (k1 + p2 * (p2 + 2.0f * z2) * k0 - 0.25f * (1.0f + 5.0f * p2 + z2) * sq);\n"
        "        I2 = I0 - eta1;\n"
        "    }\n"
        "    if (c2 == 0.0f) {\n"
        "        return clamp(1.0f - (c0 * I0 + c4 * I2) * inv_omega, 0.0f, 1.0f);\n"
        "    }\n"
        "    float I1;\n"
        "    if (z <= 1e-6f) {\n"
        "        float m = 1.0f - p2;\n"
        "        I1 = (m > 0.0f) ? ((2.0f / 3.0f) * (1.0f - m * sqrt(m))) : (2.0f / 3.0f);\n"
        "    } else if (fabs(z - (1.0f - p)) <= 1e-5f && p < 1.0f) {\n"
        "        float arg = clamp(1.0f - 2.0f * p, -1.0f, 1.0f);\n"
        "        I1 = (2.0f / (3.0f * CS_PI)) * acos(arg)\n"
        "           - (4.0f / (9.0f * CS_PI)) * (3.0f + 2.0f * p - 8.0f * p2) * sqrt(fmax(0.0f, p * (1.0f - p)));\n"
        "    } else if (p >= 0.05f && z >= 0.05f && fabs(z - (1.0f - p)) >= 0.02f) {\n"
        "        float a = (z - p) * (z - p), b = (z + p) * (z + p), q = p2 - z2;\n"
        "        if (b < 1.0f) {\n"
        "            float oma = 1.0f - a, k2 = (b - a) / oma, kp2 = (1.0f - b) / oma;\n"
        "            float rf, rd; f32_carlson_rf_rd(kp2, rf, rd);\n"
        "            float Ek = rf - (k2 / 3.0f) * rd;\n"
        "            float rj_t = (fabs(q) > 1e-7f) ? ((q / oma) * f32_carlson_rj(kp2, 1.0f / oma)) : 0.0f;\n"
        "            float brk = (1.0f - 5.0f * z2 + p2 + q * q) * rf + oma * (z2 + 7.0f * p2 - 4.0f) * Ek - rj_t;\n"
        "            I1 = (1.0f / 3.0f) + (2.0f / (9.0f * CS_PI * sqrt(oma))) * brk;\n"
        "        } else {\n"
        "            float bma = b - a, k1sq = (1.0f - a) / bma, k1psq = (b - 1.0f) / bma;\n"
        "            float rf, rd; f32_carlson_rf_rd(k1psq, rf, rd);\n"
        "            float E1 = rf - (k1sq / 3.0f) * rd;\n"
        "            float rj_t = (fabs(q) > 1e-7f) ? ((q / bma) * f32_carlson_rj(k1psq, b / bma)) : 0.0f;\n"
        "            float brk = ((1.0f - b) * (2.0f * b + a - 3.0f) - 3.0f * q * (b - 2.0f)) * rf\n"
        "                      + bma * (z2 + 7.0f * p2 - 4.0f) * E1 - rj_t;\n"
        "            I1 = (1.0f / 3.0f) + (1.0f / (9.0f * CS_PI * sqrt(p * z))) * brk;\n"
        "        }\n"
        "    } else {\n"
        "        float2 zd = float2(z, 0.0f), pd = float2(p, 0.0f);\n"
        "        float2 zmp = df2_sub(zd, pd), zpp = df2_add(zd, pd);\n"
        "        float2 ad = df2_mul(zmp, zmp), bd = df2_mul(zpp, zpp);\n"
        "        float2 qd = df2_sub(df2_two_prod(p, p), df2_two_prod(z, z));\n"
        "        float2 z2d = df2_two_prod(z, z), p2d = df2_two_prod(p, p);\n"
        "        if (bd.x < 1.0f) {\n"
        "            float2 oma = df2_sub(float2(1.0f, 0.0f), ad);\n"
        "            float2 bma = df2_sub(bd, ad);\n"
        "            float2 k2 = df2_div(bma, oma);\n"
        "            float2 kp2 = df2_div(df2_sub(float2(1.0f, 0.0f), bd), oma);\n"
        "            float2 rf, rd;\n"
        "            df2_carlson_rf_rd(kp2, rf, rd);\n"
        "            float2 Ek = df2_sub(rf, df2_mul(df2_div(k2, float2(3.0f, 0.0f)), rd));\n"
        "            float2 rj_t = float2(0.0f, 0.0f);\n"
        "            if (fabs(qd.x) > 1e-12f) {\n"
        "                float2 rj = df2_carlson_rj(kp2, df2_div(float2(1.0f, 0.0f), oma));\n"
        "                rj_t = df2_mul(df2_div(qd, oma), rj);\n"
        "            }\n"
        "            float2 cK = df2_add(df2_sub(df2_add(float2(1.0f, 0.0f), p2d), df2_mul_f(z2d, 5.0f)), df2_mul(qd, qd));\n"
        "            float2 cE = df2_mul(oma, df2_sub(df2_add(z2d, df2_mul_f(p2d, 7.0f)), float2(4.0f, 0.0f)));\n"
        "            float2 brk = df2_sub(df2_add(df2_mul(cK, rf), df2_mul(cE, Ek)), rj_t);\n"
        "            float2 sc = df2_div(float2(2.0f, 0.0f), df2_mul(float2(9.0f * CS_PI, -3.5754e-7f), df2_sqrt(oma)));\n"
        "            float2 res = df2_add(df2_div(float2(1.0f, 0.0f), float2(3.0f, 0.0f)), df2_mul(sc, brk));\n"
        "            I1 = res.x + res.y;\n"
        "        } else {\n"
        "            float2 bma = df2_sub(bd, ad);\n"
        "            float2 k1sq = df2_div(df2_sub(float2(1.0f, 0.0f), ad), bma);\n"
        "            float2 k1psq = df2_div(df2_sub(bd, float2(1.0f, 0.0f)), bma);\n"
        "            float2 rf, rd;\n"
        "            df2_carlson_rf_rd(k1psq, rf, rd);\n"
        "            float2 E1 = df2_sub(rf, df2_mul(df2_div(k1sq, float2(3.0f, 0.0f)), rd));\n"
        "            float2 rj_t = float2(0.0f, 0.0f);\n"
        "            if (fabs(qd.x) > 1e-12f) {\n"
        "                float2 rj = df2_carlson_rj(k1psq, df2_div(bd, bma));\n"
        "                rj_t = df2_mul(df2_div(qd, bma), rj);\n"
        "            }\n"
        "            float2 omb = df2_sub(float2(1.0f, 0.0f), bd);\n"
        "            float2 t2ba = df2_sub(df2_add(df2_mul_f(bd, 2.0f), ad), float2(3.0f, 0.0f));\n"
        "            float2 cK = df2_sub(df2_mul(omb, t2ba), df2_mul(df2_mul_f(qd, 3.0f), df2_sub(bd, float2(2.0f, 0.0f))));\n"
        "            float2 cE = df2_mul(bma, df2_sub(df2_add(z2d, df2_mul_f(p2d, 7.0f)), float2(4.0f, 0.0f)));\n"
        "            float2 brk = df2_sub(df2_add(df2_mul(cK, rf), df2_mul(cE, E1)), rj_t);\n"
        "            float2 sc = df2_div(float2(1.0f, 0.0f), df2_mul(float2(9.0f * CS_PI, -3.5754e-7f), df2_sqrt(df2_two_prod(p, z))));\n"
        "            float2 res = df2_add(df2_div(float2(1.0f, 0.0f), float2(3.0f, 0.0f)), df2_mul(sc, brk));\n"
        "            I1 = res.x + res.y;\n"
        "        }\n"
        "    }\n"
        "    float flx = 1.0f - (c0 * I0 + c2 * I1 + c4 * I2) * inv_omega;\n"
        "    return clamp(flx, 0.0f, 1.0f);\n"
        "}\n"
        "\n"
        "kernel void k_transit_val(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device const float *times_in [[buffer(1)]],\n"
        "    device const float *obs_flux_in [[buffer(2)]],\n"
        "    device const float *obs_sigma_in [[buffer(3)]],\n"
        "    device CsStat *st [[buffer(4)]],\n"
        "    constant CsTransitP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    bool do_c2 = (p.mask & 2u) != 0u;\n"
        "    for (uint j = gid; j < p.n_times; j += gsz) {\n"
        "        if (!isfinite(times_in[j])) fl |= CS_ST_NONFINITE;\n"
        "        if (do_c2) {\n"
        "            if (!isfinite(obs_flux_in[j])) fl |= CS_ST_NONFINITE;\n"
        "            float sg = obs_sigma_in[j];\n"
        "            if (!isfinite(sg)) fl |= CS_ST_NONFINITE;\n"
        "            else if (!cs_pos_ok(sg)) fl |= CS_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    uint n_mf = (p.m1 - p.m0) * 12u;\n"
        "    uint base = p.m0 * 12u;\n"
        "    for (uint i = gid; i < n_mf; i += gsz) {\n"
        "        if (!isfinite(models_in[base + i])) fl |= CS_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per exoplanet model -> coalesced cadence loads & stores!\n"
        "kernel void k_transit_eval(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device const float *times_in [[buffer(1)]],\n"
        "    device const float *obs_flux_in [[buffer(2)]],\n"
        "    device const float *obs_sigma_in [[buffer(3)]],\n"
        "    device float *flux_out [[buffer(4)]],\n"
        "    device float *rv_out [[buffer(5)]],\n"
        "    device float *chi2_out [[buffer(6)]],\n"
        "    device CsStat *st [[buffer(7)]],\n"
        "    constant CsTransitP &p [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]],\n"
        "    uint sgit [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint m = p.m0 + tgid * 8u + sgit;\n"
        "    if (m >= p.m1) return;\n"
        "    float mp0 = 0.0f, mp1 = 0.0f, mp2 = 0.0f, mp3 = 0.0f;\n"
        "    float mp4 = 0.0f, mp5 = 0.0f, mp6 = 0.0f, mp7 = 0.0f;\n"
        "    float mp8 = 0.0f, mp9 = 0.0f, mp10 = 0.0f, mp11 = 0.0f;\n"
        "    uint m_bad = 0u;\n"
        "    if (sl == 0u) {\n"
        "        uint bo = m * 12u;\n"
        "        mp0 = models_in[bo + 0u]; mp1 = models_in[bo + 1u];\n"
        "        mp2 = models_in[bo + 2u]; mp3 = models_in[bo + 3u];\n"
        "        mp4 = models_in[bo + 4u]; mp5 = models_in[bo + 5u];\n"
        "        mp6 = models_in[bo + 6u]; mp7 = models_in[bo + 7u];\n"
        "        mp8 = models_in[bo + 8u]; mp9 = models_in[bo + 9u];\n"
        "        mp10 = models_in[bo + 10u]; mp11 = models_in[bo + 11u];\n"
        "        float om_n = 1.0f - mp7 * (1.0f / 3.0f) - mp8 * (1.0f / 6.0f);\n"
        "        if (!cs_pos_ok(mp1) || !cs_pos_ok(mp2) || !cs_pos_ok(mp3) ||\n"
        "            mp4 < 0.0f || mp4 > (CS_PI + 1e-5f) || mp5 < 0.0f || mp5 > 0.99f ||\n"
        "            !isfinite(om_n) || !(om_n >= 1e-6f) || !cs_pos_ok(mp11)) {\n"
        "            m_bad = CS_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    m_bad = simd_broadcast(m_bad, 0u);\n"
        "    if (m_bad != 0u) {\n"
        "        if (sl == 0u) cs_set_flag(st, m_bad);\n"
        "        return;\n"
        "    }\n"
        "    float t0 = simd_broadcast(mp0, 0u), P = simd_broadcast(mp1, 0u);\n"
        "    float rp = simd_broadcast(mp2, 0u), ars = simd_broadcast(mp3, 0u);\n"
        "    float inc = simd_broadcast(mp4, 0u), ecc = simd_broadcast(mp5, 0u);\n"
        "    float om = simd_broadcast(mp6, 0u), u1 = simd_broadcast(mp7, 0u);\n"
        "    float u2 = simd_broadcast(mp8, 0u), krv = simd_broadcast(mp9, 0u);\n"
        "    float grv = simd_broadcast(mp10, 0u), f0 = simd_broadcast(mp11, 0u);\n"
        "\n"
        "    float c0 = 1.0f - u1 - u2, c2 = u1 + 2.0f * u2, c4 = -u2;\n"
        "    float inv_omega = 1.0f / (1.0f - u1 * (1.0f / 3.0f) - u2 * (1.0f / 6.0f));\n"
        "    float cw = cos(om), sw = sin(om);\n"
        "    float ci = cos(inc), si = sin(inc), ci2 = ci * ci;\n"
        "    float sq1me2 = sqrt(1.0f - ecc * ecc);\n"
        "    float hnu = 0.5f * (0.5f * CS_PI - om);\n"
        "    float E_tr = 2.0f * atan2(sqrt(1.0f - ecc) * sin(hnu), sqrt(1.0f + ecc) * cos(hnu));\n"
        "    float M_tr = E_tr - ecc * sin(E_tr);\n"
        "    float n_mean = CS_TWO_PI / P;\n"
        "    float p_lim = 1.0f + rp;\n"
        "    const bool w_rv = (p.mask & 1u) != 0u;\n"
        "    const bool w_c2 = (p.mask & 2u) != 0u;\n"
        "\n"
        "    float l_chi2 = 0.0f, l_tot = 0.0f;\n"
        "    uint l_intr = 0u, l_fl = 0u;\n"
        "    ulong row = ulong(m) * p.n_times;\n"
        "    for (uint j = sl; j < p.n_times; j += 32u) {\n"
        "        float dt = times_in[j] - t0;\n"
        "        float M = M_tr + n_mean * dt;\n"
        "        M -= CS_TWO_PI * rint(M / CS_TWO_PI);\n"
        "        float E = M;\n"
        "        if (ecc > 0.0f) {\n"
        "            float cM, sM = sincos(M, cM);\n"
        "            E = M + ecc * sM + (ecc * ecc) * sM * cM;\n"
        "            for (uint it = 0u; it < 4u; it++) {\n"
        "                float cE0, sE0 = sincos(E, cE0);\n"
        "                float f = E - ecc * sE0 - M;\n"
        "                float fp = 1.0f - ecc * cE0;\n"
        "                float fpp = ecc * sE0;\n"
        "                float d = -f / (fp - 0.5f * f * fpp / fp);\n"
        "                E += d;\n"
        "                if (fabs(d) <= 1e-6f) break;\n"
        "            }\n"
        "        }\n"
        "        float cE, sE = sincos(E, cE);\n"
        "        float omec = 1.0f - ecc * cE;\n"
        "        float cnu = (cE - ecc) / omec;\n"
        "        float snu = (sq1me2 * sE) / omec;\n"
        "        float c_nw = cnu * cw - snu * sw;\n"
        "        float s_nw = snu * cw + cnu * sw;\n"
        "        if (w_rv) {\n"
        "            float rv = grv + ((krv != 0.0f) ? (krv * (c_nw + ecc * cw)) : 0.0f);\n"
        "            if (!isfinite(rv)) l_fl |= CS_ST_NONFINITE;\n"
        "            rv_out[row + j] = rv;\n"
        "        }\n"
        "        float r_orb = ars * omec;\n"
        "        float Zlos = r_orb * s_nw * si;\n"
        "        float flx = f0;\n"
        "        if (Zlos > 0.0f) {\n"
        "            float z = r_orb * sqrt(c_nw * c_nw + s_nw * s_nw * ci2);\n"
        "            if (z < p_lim) {\n"
        "                l_intr++;\n"
        "                flx = f0 * mandel_agol_quad_f(z, rp, c0, c2, c4, inv_omega);\n"
        "            }\n"
        "        }\n"
        "        if (!isfinite(flx)) l_fl |= CS_ST_NONFINITE;\n"
        "        flux_out[row + j] = flx;\n"
        "        if (w_c2) {\n"
        "            float r = (flx - obs_flux_in[j]) / obs_sigma_in[j];\n"
        "            l_chi2 = fma(r, r, l_chi2);\n"
        "        }\n"
        "        if (p.want_stats != 0u) l_tot += flx;\n"
        "    }\n"
        "    uint any_fl = simd_or(l_fl);\n"
        "    float c2_sum = w_c2 ? simd_sum(l_chi2) : 0.0f;\n"
        "    if (w_c2 && sl == 0u) {\n"
        "        if (!isfinite(c2_sum)) any_fl |= CS_ST_NONFINITE;\n"
        "        chi2_out[m] = c2_sum;\n"
        "    }\n"
        "    if (sl == 0u && any_fl != 0u) cs_set_flag(st, any_fl);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float s_tot = simd_sum(l_tot);\n"
        "        uint s_intr = simd_sum(l_intr);\n"
        "        if (sl == 0u) {\n"
        "            cs_atomic_add_f(&st->total_u, s_tot);\n"
        "            if (w_c2) cs_atomic_add_f(&st->aux_u, c2_sum);\n"
        "            if (s_intr > 0u) atomic_fetch_add_explicit(&st->counts[0], s_intr, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 3 (3D PM CIC+FFT+KDK) & Pillar 4 (Gravitational Lensing)
// ---------------------------------------------------------------------------

static NSString *cosmo_msl_part3(void)
{
    static const char s[] =
        "\n"
        "// === PILLAR 3: Single-CB 3D Particle-Mesh CIC + R2C/C2R FFT + KDK ===\n"
        "static inline float wrap_box_gpu(float x, float L) {\n"
        "    float s = x - L * floor(x / L);\n"
        "    if (s < 0.0f) s += L;\n"
        "    if (s >= L) s = 0.0f;\n"
        "    return s;\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_val_init(\n"
        "    device const float *pm_in [[buffer(0)]],\n"
        "    device const float *v_in [[buffer(1)]],\n"
        "    device float *pm_out [[buffer(2)]],\n"
        "    device float *v_out [[buffer(3)]],\n"
        "    device CsStat *st [[buffer(4)]],\n"
        "    constant CsPm3dP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint fl = 0u;\n"
        "    float m_sum = 0.0f;\n"
        "    const float L = p.box_size;\n"
        "    for (uint i = gid; i < p.n_particles; i += gsz) {\n"
        "        float px = pm_in[4u * i + 0u], py = pm_in[4u * i + 1u];\n"
        "        float pz = pm_in[4u * i + 2u], pm = pm_in[4u * i + 3u];\n"
        "        float vx = v_in[3u * i + 0u], vy = v_in[3u * i + 1u], vz = v_in[3u * i + 2u];\n"
        "        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(pm) ||\n"
        "            !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {\n"
        "            fl |= CS_ST_NONFINITE;\n"
        "        } else if (!cs_pos_ok(pm)) {\n"
        "            fl |= CS_ST_RANGE;\n"
        "        } else {\n"
        "            pm_out[4u * i + 0u] = wrap_box_gpu(px, L);\n"
        "            pm_out[4u * i + 1u] = wrap_box_gpu(py, L);\n"
        "            pm_out[4u * i + 2u] = wrap_box_gpu(pz, L);\n"
        "            pm_out[4u * i + 3u] = pm;\n"
        "            v_out[3u * i + 0u] = vx;\n"
        "            v_out[3u * i + 1u] = vy;\n"
        "            v_out[3u * i + 2u] = vz;\n"
        "            m_sum += pm;\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "    float sg_m = simd_sum(m_sum);\n"
        "    if ((tid & 31u) == 0u && sg_m != 0.0f) {\n"
        "        atomic_fetch_add_explicit(&st->mass_tot, sg_m, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_check_mass(\n"
        "    device CsStat *st [[buffer(0)]],\n"
        "    constant CsPm3dP &p [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u || cs_has_err(st)) return;\n"
        "    float mt = atomic_load_explicit(&st->mass_tot, memory_order_relaxed);\n"
        "    float rho_bar = mt / p.vol_box;\n"
        "    if (!isfinite(mt) || !isfinite(rho_bar)) {\n"
        "        cs_set_flag(st, CS_ST_NONFINITE);\n"
        "    } else if (!cs_pos_ok(rho_bar)) {\n"
        "        cs_set_flag(st, CS_ST_RANGE);\n"
        "    } else {\n"
        "        st->inv_rho_bar = 1.0f / rho_bar;\n"
        "        if (p.want_stats != 0u) {\n"
        "            atomic_store_explicit(&st->total_u, as_type<uint>(mt), memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->counts[0], p.grid_n, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_clear_rho(\n"
        "    device float *rho [[buffer(0)]],\n"
        "    device CsStat *st [[buffer(1)]],\n"
        "    constant CsPm3dP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    if (cs_has_err(st)) return;\n"
        "    uint n3 = p.grid_n * p.grid_n * p.grid_n;\n"
        "    for (uint i = gid; i < n3; i += gsz) rho[i] = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_cic_deposit(\n"
        "    device const float *pm [[buffer(0)]],\n"
        "    device atomic_float *rho [[buffer(1)]],\n"
        "    device CsStat *st [[buffer(2)]],\n"
        "    constant CsPm3dP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (cs_has_err(st)) return;\n"
        "    if (gid >= p.n_particles) return;\n"
        "    const uint n = p.grid_n, mask = n - 1u, plane = n * n;\n"
        "    float gx = pm[4u * gid + 0u] * p.inv_dx;\n"
        "    float gy = pm[4u * gid + 1u] * p.inv_dx;\n"
        "    float gz = pm[4u * gid + 2u] * p.inv_dx;\n"
        "    float m = pm[4u * gid + 3u] * p.inv_cell_vol;\n"
        "    int ix0 = int(floor(gx)), iy0 = int(floor(gy)), iz0 = int(floor(gz));\n"
        "    float fx = gx - float(ix0), fy = gy - float(iy0), fz = gz - float(iz0);\n"
        "    float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;\n"
        "    uint x0 = uint(ix0) & mask, x1 = (x0 + 1u) & mask;\n"
        "    uint y0 = uint(iy0) & mask, y1 = (y0 + 1u) & mask;\n"
        "    uint z0 = uint(iz0) & mask, z1 = (z0 + 1u) & mask;\n"
        "    uint z0p = z0 * plane, z1p = z1 * plane;\n"
        "    uint y0n = y0 * n, y1n = y1 * n;\n"
        "    atomic_fetch_add_explicit(&rho[z0p + y0n + x0], m * wx0 * wy0 * wz0, memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&rho[z0p + y0n + x1], m * fx  * wy0 * wz0, memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&rho[z0p + y1n + x0], m * wx0 * fy  * wz0, memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&rho[z0p + y1n + x1], m * fx  * fy  * wz0, memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&rho[z1p + y0n + x0], m * wx0 * wy0 * fz,  memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&rho[z1p + y0n + x1], m * fx  * wy0 * fz,  memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&rho[z1p + y1n + x0], m * wx0 * fy  * fz,  memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&rho[z1p + y1n + x1], m * fx  * fy  * fz,  memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_copy_scale(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device CsStat *st [[buffer(2)]],\n"
        "    constant CsPm3dP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    if (cs_has_err(st)) return;\n"
        "    uint n3 = p.grid_n * p.grid_n * p.grid_n;\n"
        "    float sc = (p.mode == 0u) ? 1.0f : p.phi_scale;\n"
        "    uint fl = isfinite(sc) ? 0u : CS_ST_NONFINITE;\n"
        "    for (uint i = gid; i < n3; i += gsz) {\n"
        "        float v = src[i] * sc;\n"
        "        if (!isfinite(v)) fl |= CS_ST_NONFINITE;\n"
        "        dst[i] = v;\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_r2c_x(\n"
        "    device const float *rho [[buffer(0)]],\n"
        "    device float2 *spec [[buffer(1)]],\n"
        "    device const float2 *tw_c2c [[buffer(2)]],\n"
        "    device const float2 *tw_half [[buffer(3)]],\n"
        "    device CsStat *st [[buffer(4)]],\n"
        "    constant CsPm3dP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint n = p.grid_n, nh = p.nh, M = n >> 1u, mh = M >> 1u;\n"
        "    uint R = p.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid * R + rl;\n"
        "    uint total_rows = n * n, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    float irb = st->inv_rho_bar;\n"
        "    if (act) {\n"
        "        device const float *src = rho + ulong(row_id) * n;\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float a = fma(src[2u * j], irb, -1.0f);\n"
        "            float b = fma(src[2u * j + 1u], irb, -1.0f);\n"
        "            sm[base + swz16(j)] = float2(a, b);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    fft_sync(t_row);\n"
        "    fft_c2c_sm(sm, base, M, t, t_row, tw_c2c, false);\n"
        "    if (act) {\n"
        "        device float2 *xo = spec + ulong(row_id) * nh;\n"
        "        if (t == 0u) {\n"
        "            float2 dc = sm[base + swz16(0u)];\n"
        "            xo[0u] = float2(dc.x + dc.y, 0.0f);\n"
        "            xo[M]  = float2(dc.x - dc.y, 0.0f);\n"
        "            if (mh > 0u) {\n"
        "                float2 zm = sm[base + swz16(mh)];\n"
        "                xo[mh] = float2(zm.x, -zm.y);\n"
        "            }\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = sm[base + swz16(k)], b = sm[base + swz16(mk)];\n"
        "            float2 e = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "            float2 o = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "            float2 w = cmul_f2(tw_half[k], o);\n"
        "            xo[k] = e + w;\n"
        "            xo[mk] = float2(e.x - w.x, -(e.y - w.y));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_fft_y(\n"
        "    device float2 *spec [[buffer(0)]],\n"
        "    device const float2 *tw_c2c [[buffer(1)]],\n"
        "    device CsStat *st [[buffer(2)]],\n"
        "    constant CsPm3dP &p [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint T = T2.x, n = p.grid_n, nh = p.nh;\n"
        "    uint R = p.rows_per_tg, t_col = T / R;\n"
        "    uint rl = tid / t_col, t = tid & (t_col - 1u);\n"
        "    uint kx = tgid.x * R + rl, z = tgid.y;\n"
        "    bool act = (kx < nh && z < n);\n"
        "    uint base = rl * n;\n"
        "    device float2 *sl = spec + ulong(z) * ulong(n) * ulong(nh);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < n; y += t_col) sm[base + swz16(y)] = sl[ulong(y) * nh + kx];\n"
        "    } else {\n"
        "        for (uint y = t; y < n; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    fft_sync(t_col);\n"
        "    fft_c2c_sm(sm, base, n, t, t_col, tw_c2c, p.mode != 0u);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < n; y += t_col) sl[ulong(y) * nh + kx] = sm[base + swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Z-FFT + Real Symmetric Green's Function Poisson Multiply + Z-IFFT!\n"
        "kernel void k_pm3d_fft_z_poisson(\n"
        "    device float2 *spec [[buffer(0)]],\n"
        "    device const float *k1d [[buffer(1)]],\n"
        "    device const float2 *tw_c2c [[buffer(2)]],\n"
        "    device CsStat *st [[buffer(3)]],\n"
        "    constant CsPm3dP &p [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint n = p.grid_n, nh = p.nh;\n"
        "    uint R = p.rows_per_tg, t_pen = T / R;\n"
        "    uint rl = tid / t_pen, t = tid & (t_pen - 1u);\n"
        "    uint pen = tgid * R + rl;\n"
        "    uint total_pen = n * nh;\n"
        "    bool act = (pen < total_pen);\n"
        "    uint ky = pen / nh, kx = pen - ky * nh;\n"
        "    ulong plane_c = ulong(total_pen);\n"
        "    uint base = rl * n;\n"
        "    if (act) {\n"
        "        for (uint z = t; z < n; z += t_pen) sm[base + swz16(z)] = spec[ulong(z) * plane_c + pen];\n"
        "    } else {\n"
        "        for (uint z = t; z < n; z += t_pen) sm[base + swz16(z)] = float2(0.0f);\n"
        "    }\n"
        "    fft_sync(t_pen);\n"
        "    fft_c2c_sm(sm, base, n, t, t_pen, tw_c2c, false);\n"
        "    if (act) {\n"
        "        float kxy = k1d[kx] + k1d[ky];\n"
        "        for (uint kz = t; kz < n; kz += t_pen) {\n"
        "            float k2 = kxy + k1d[kz];\n"
        "            float g = (kx == 0u && ky == 0u && kz == 0u) ? 0.0f : (-1.0f / k2);\n"
        "            sm[base + swz16(kz)] *= g;\n"
        "        }\n"
        "    }\n"
        "    fft_sync(t_pen);\n"
        "    fft_c2c_sm(sm, base, n, t, t_pen, tw_c2c, true);\n"
        "    if (act) {\n"
        "        for (uint z = t; z < n; z += t_pen) spec[ulong(z) * plane_c + pen] = sm[base + swz16(z)];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_c2r_x(\n"
        "    device const float2 *spec [[buffer(0)]],\n"
        "    device float *phi [[buffer(1)]],\n"
        "    device const float2 *tw_c2c [[buffer(2)]],\n"
        "    device const float2 *tw_half [[buffer(3)]],\n"
        "    device CsStat *st [[buffer(4)]],\n"
        "    constant CsPm3dP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint n = p.grid_n, nh = p.nh, M = n >> 1u, mh = M >> 1u;\n"
        "    uint R = p.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid * R + rl;\n"
        "    uint total_rows = n * n, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    if (act) {\n"
        "        device const float2 *xi = spec + ulong(row_id) * nh;\n"
        "        if (t == 0u) {\n"
        "            float x0 = xi[0u].x, xm = xi[M].x;\n"
        "            sm[base + swz16(0u)] = float2(x0 + xm, x0 - xm);\n"
        "            if (mh > 0u) {\n"
        "                float2 xh = xi[mh];\n"
        "                sm[base + swz16(mh)] = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "            }\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = xi[k], b = xi[mk];\n"
        "            float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "            float2 d  = float2(a.x - b.x, a.y + b.y);\n"
        "            float2 w  = tw_half[k];\n"
        "            float2 o2 = float2(fma(w.x, d.x, w.y * d.y), fma(w.x, d.y, -w.y * d.x));\n"
        "            sm[base + swz16(k)]  = float2(e2.x - o2.y, e2.y + o2.x);\n"
        "            sm[base + swz16(mk)] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    fft_sync(t_row);\n"
        "    fft_c2c_sm(sm, base, M, t, t_row, tw_c2c, true);\n"
        "    if (act) {\n"
        "        device float *xo = phi + ulong(row_id) * n;\n"
        "        float sc = p.inv_n3;\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float2 v = sm[base + swz16(j)] * sc;\n"
        "            xo[2u * j] = v.x;\n"
        "            xo[2u * j + 1u] = v.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_grad_fd(\n"
        "    device const float *phi [[buffer(0)]],\n"
        "    device float4 *force4 [[buffer(1)]],\n"
        "    device CsStat *st [[buffer(2)]],\n"
        "    constant CsPm3dP &p [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (cs_has_err(st)) return;\n"
        "    const uint n = p.grid_n;\n"
        "    if (gid.x >= n || gid.y >= n || gid.z >= n) return;\n"
        "    const uint mask = n - 1u, plane = n * n;\n"
        "    uint x = gid.x, y = gid.y, z = gid.z;\n"
        "    uint zb = z * plane, yb = zb + y * n, idx = yb + x;\n"
        "    float gx, gy, gz;\n"
        "    if (p.fd_order == 2u) {\n"
        "        float c1 = -0.5f * p.inv_dx;\n"
        "        uint xm = (x - 1u) & mask, xp = (x + 1u) & mask;\n"
        "        uint ym = (y - 1u) & mask, yp = (y + 1u) & mask;\n"
        "        uint zm = (z - 1u) & mask, zp = (z + 1u) & mask;\n"
        "        gx = c1 * (phi[yb + xp] - phi[yb + xm]);\n"
        "        gy = c1 * (phi[zb + yp * n + x] - phi[zb + ym * n + x]);\n"
        "        gz = c1 * (phi[zp * plane + y * n + x] - phi[zm * plane + y * n + x]);\n"
        "    } else {\n"
        "        float c1 = -(1.0f / 12.0f) * p.inv_dx;\n"
        "        uint xm2 = (x - 2u) & mask, xm1 = (x - 1u) & mask, xp1 = (x + 1u) & mask, xp2 = (x + 2u) & mask;\n"
        "        uint ym2 = (y - 2u) & mask, ym1 = (y - 1u) & mask, yp1 = (y + 1u) & mask, yp2 = (y + 2u) & mask;\n"
        "        uint zm2 = (z - 2u) & mask, zm1 = (z - 1u) & mask, zp1 = (z + 1u) & mask, zp2 = (z + 2u) & mask;\n"
        "        gx = c1 * (-phi[yb + xp2] + 8.0f * phi[yb + xp1] - 8.0f * phi[yb + xm1] + phi[yb + xm2]);\n"
        "        gy = c1 * (-phi[zb + yp2 * n + x] + 8.0f * phi[zb + yp1 * n + x] - 8.0f * phi[zb + ym1 * n + x] + phi[zb + ym2 * n + x]);\n"
        "        gz = c1 * (-phi[zp2 * plane + y * n + x] + 8.0f * phi[zp1 * plane + y * n + x] - 8.0f * phi[zm1 * plane + y * n + x] + phi[zm2 * plane + y * n + x]);\n"
        "    }\n"
        "    force4[idx] = float4(gx, gy, gz, 0.0f);\n"
        "}\n"
        "\n"
        "kernel void k_pm3d_kick_drift(\n"
        "    device float *pm [[buffer(0)]],\n"
        "    device float *vel [[buffer(1)]],\n"
        "    device const float4 *force4 [[buffer(2)]],\n"
        "    device CsStat *st [[buffer(3)]],\n"
        "    constant CsPm3dP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    bool act = (gid < p.n_particles);\n"
        "    float ke = 0.0f;\n"
        "    uint fl = 0u;\n"
        "    if (act) {\n"
        "        const uint n = p.grid_n, mask = n - 1u, plane = n * n;\n"
        "        float px = pm[4u * gid + 0u], py = pm[4u * gid + 1u], pz = pm[4u * gid + 2u];\n"
        "        float gx = px * p.inv_dx, gy = py * p.inv_dx, gz = pz * p.inv_dx;\n"
        "        int ix0 = int(floor(gx)), iy0 = int(floor(gy)), iz0 = int(floor(gz));\n"
        "        float fx = gx - float(ix0), fy = gy - float(iy0), fz = gz - float(iz0);\n"
        "        float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;\n"
        "        uint x0 = uint(ix0) & mask, x1 = (x0 + 1u) & mask;\n"
        "        uint y0 = uint(iy0) & mask, y1 = (y0 + 1u) & mask;\n"
        "        uint z0 = uint(iz0) & mask, z1 = (z0 + 1u) & mask;\n"
        "        uint z0p = z0 * plane, z1p = z1 * plane;\n"
        "        uint y0n = y0 * n, y1n = y1 * n;\n"
        "        float4 acc = force4[z0p + y0n + x0] * (wx0 * wy0 * wz0)\n"
        "                   + force4[z0p + y0n + x1] * (fx  * wy0 * wz0)\n"
        "                   + force4[z0p + y1n + x0] * (wx0 * fy  * wz0)\n"
        "                   + force4[z0p + y1n + x1] * (fx  * fy  * wz0)\n"
        "                   + force4[z1p + y0n + x0] * (wx0 * wy0 * fz)\n"
        "                   + force4[z1p + y0n + x1] * (fx  * wy0 * fz)\n"
        "                   + force4[z1p + y1n + x0] * (wx0 * fy  * fz)\n"
        "                   + force4[z1p + y1n + x1] * (fx  * fy  * fz);\n"
        "        float vx = fma(p.kick_w, acc.x, vel[3u * gid + 0u]);\n"
        "        float vy = fma(p.kick_w, acc.y, vel[3u * gid + 1u]);\n"
        "        float vz = fma(p.kick_w, acc.z, vel[3u * gid + 2u]);\n"
        "        if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz)) fl |= CS_ST_NONFINITE;\n"
        "        vel[3u * gid + 0u] = vx;\n"
        "        vel[3u * gid + 1u] = vy;\n"
        "        vel[3u * gid + 2u] = vz;\n"
        "        if (p.mode != 0u) {\n"
        "            float nx = fma(p.drift_w, vx, px);\n"
        "            float ny = fma(p.drift_w, vy, py);\n"
        "            float nz = fma(p.drift_w, vz, pz);\n"
        "            if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) fl |= CS_ST_NONFINITE;\n"
        "            else {\n"
        "                pm[4u * gid + 0u] = wrap_box_gpu(nx, p.box_size);\n"
        "                pm[4u * gid + 1u] = wrap_box_gpu(ny, p.box_size);\n"
        "                pm[4u * gid + 2u] = wrap_box_gpu(nz, p.box_size);\n"
        "            }\n"
        "        } else if (p.want_stats != 0u) {\n"
        "            ke = 0.5f * pm[4u * gid + 3u] * (vx * vx + vy * vy + vz * vz);\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "    if (p.mode == 0u && p.want_stats != 0u) {\n"
        "        float sg_ke = simd_sum(ke);\n"
        "        if ((tid & 31u) == 0u) cs_atomic_add_f(&st->aux_u, sg_ke);\n"
        "    }\n"
        "}\n"
        "\n"
        "// === PILLAR 4: Batched Gravitational Lensing (POINT / SIE / NFW) ===\n"
        "kernel void k_lens_prep(\n"
        "    device const float *lenses_in [[buffer(0)]],\n"
        "    device const float *theta_in [[buffer(1)]],\n"
        "    device CsLensPre *pre_out [[buffer(2)]],\n"
        "    device CsStat *st [[buffer(3)]],\n"
        "    constant CsLensP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    for (uint l = gid; l < p.n_lenses; l += gsz) {\n"
        "        uint bo = l * 8u;\n"
        "        bool nf = false;\n"
        "        for (uint k = 0u; k < 8u; k++) if (!isfinite(lenses_in[bo + k])) nf = true;\n"
        "        if (nf) { fl |= CS_ST_NONFINITE; continue; }\n"
        "        float tf = lenses_in[bo + 0u];\n"
        "        if (tf != 0.0f && tf != 1.0f && tf != 2.0f) { fl |= CS_ST_RANGE; continue; }\n"
        "        uint t = uint(tf);\n"
        "        float str = lenses_in[bo + 3u], sc = lenses_in[bo + 4u];\n"
        "        float phi = lenses_in[bo + 5u], core = lenses_in[bo + 6u];\n"
        "        if (!cs_pos_ok(str)) { fl |= CS_ST_RANGE; continue; }\n"
        "        if (t == 0u && (sc < 0.0f || core < 0.0f)) { fl |= CS_ST_RANGE; continue; }\n"
        "        if (t == 1u && (sc < 1e-4f || sc > 1.0f || core < 0.0f)) { fl |= CS_ST_RANGE; continue; }\n"
        "        if (t == 2u && (!cs_pos_ok(sc) || core < 0.0f)) { fl |= CS_ST_RANGE; continue; }\n"
        "        CsLensPre lp;\n"
        "        lp.type = t;\n"
        "        lp.x0 = lenses_in[bo + 1u]; lp.y0 = lenses_in[bo + 2u];\n"
        "        lp.strength = str; lp.scale = sc; lp.core = core;\n"
        "        lp.cphi = cos(phi); lp.sphi = sin(phi);\n"
        "        lp.c2phi = cos(2.0f * phi); lp.s2phi = sin(2.0f * phi);\n"
        "        if (t == 1u) {\n"
        "            lp.qprime = sqrt(fmax(0.0f, 1.0f - sc * sc));\n"
        "            lp.b_sie = str * sqrt(sc);\n"
        "        } else {\n"
        "            lp.qprime = 0.0f; lp.b_sie = 0.0f;\n"
        "        }\n"
        "        pre_out[l] = lp;\n"
        "    }\n"
        "    uint n_tf = (p.p1 - p.p0) * 2u;\n"
        "    uint tbase = p.p0 * 2u;\n"
        "    for (uint i = gid; i < n_tf; i += gsz) {\n"
        "        if (!isfinite(theta_in[tbase + i])) fl |= CS_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "static inline void nfw_eval_f(float x, float ks, thread float &g_x2, thread float &kap) {\n"
        "    if (x < 0.08f) {\n"
        "        float l2x = log(2.0f / fmax(x, 1e-30f));\n"
        "        float x2 = x * x, x4 = x2 * x2;\n"
        "        g_x2 = 0.5f * (l2x - 0.5f) + x2 * (0.375f * l2x - 0.21875f)\n"
        "             + x4 * (0.3125f * l2x - 37.0f / 192.0f);\n"
        "        float F = l2x + x2 * g_x2;\n"
        "        kap = 2.0f * ks * (F - 1.0f) / (1.0f - x2);\n"
        "        return;\n"
        "    }\n"
        "    float t = x - 1.0f;\n"
        "    if (fabs(t) < 6e-2f) {\n"
        "        float F = 1.0f + t * (-2.0f / 3.0f + t * (7.0f / 15.0f + t * (-12.0f / 35.0f + t * (83.0f / 315.0f))));\n"
        "        float fk = (1.0f / 3.0f) + t * (-0.4f + t * (13.0f / 35.0f + t * (-22.0f / 63.0f + t * (67.0f / 231.0f))));\n"
        "        g_x2 = (log(0.5f * x) + F) / (x * x);\n"
        "        kap = 2.0f * ks * fk;\n"
        "        return;\n"
        "    }\n"
        "    float F;\n"
        "    if (x < 1.0f) {\n"
        "        float s = sqrt(1.0f - x * x);\n"
        "        F = log((1.0f + s) / x) / s;\n"
        "    } else {\n"
        "        float s = sqrt(x * x - 1.0f);\n"
        "        F = acos(1.0f / x) / s;\n"
        "    }\n"
        "    g_x2 = (log(0.5f * x) + F) / (x * x);\n"
        "    kap = 2.0f * ks * (1.0f - F) / (x * x - 1.0f);\n"
        "}\n"
        "\n"
        "kernel void k_lens_eval(\n"
        "    device const float *theta_in [[buffer(0)]],\n"
        "    device const CsLensPre *lenses [[buffer(1)]],\n"
        "    device float *alpha_out [[buffer(2)]],\n"
        "    device float *lensing_out [[buffer(3)]],\n"
        "    device float *det_a_out [[buffer(4)]],\n"
        "    device CsStat *st [[buffer(5)]],\n"
        "    constant CsLensP &p [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint px = p.p0 + gid;\n"
        "    bool act = (px < p.p1);\n"
        "    float t1 = act ? theta_in[2u * px + 0u] : 0.0f;\n"
        "    float t2 = act ? theta_in[2u * px + 1u] : 0.0f;\n"
        "    float a1 = (p.kext != 0.0f ? p.kext * t1 : 0.0f)\n"
        "             + (p.gext1 != 0.0f ? p.gext1 * t1 : 0.0f)\n"
        "             + (p.gext2 != 0.0f ? p.gext2 * t2 : 0.0f);\n"
        "    float a2 = (p.kext != 0.0f ? p.kext * t2 : 0.0f)\n"
        "             + (p.gext2 != 0.0f ? p.gext2 * t1 : 0.0f)\n"
        "             - (p.gext1 != 0.0f ? p.gext1 * t2 : 0.0f);\n"
        "    float kap = p.kext, gam1 = p.gext1, gam2 = p.gext2;\n"
        "\n"
        "    threadgroup CsLensPre tg_l[64];\n"
        "    for (uint l0 = 0u; l0 < p.n_lenses; l0 += 64u) {\n"
        "        uint chunk = min(64u, p.n_lenses - l0);\n"
        "        if (tid < chunk) tg_l[tid] = lenses[l0 + tid];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (act) {\n"
        "            for (uint i = 0u; i < chunk; i++) {\n"
        "                CsLensPre L = tg_l[i];\n"
        "                float dx = t1 - L.x0, dy = t2 - L.y0;\n"
        "                if (L.type == 0u) {\n"
        "                    float rc = L.scale, te = L.strength;\n"
        "                    float rmax = fmax(fabs(dx), fmax(fabs(dy), rc));\n"
        "                    if (rmax > 1e16f || te > 1e16f) {\n"
        "                        float sc_n = (rmax > 0.0f) ? rmax : 1.0f;\n"
        "                        float sx = dx / sc_n, sy = dy / sc_n, sr = rc / sc_n;\n"
        "                        float s2 = sx * sx + sy * sy + sr * sr + (p.eps_reg / sc_n) / sc_n;\n"
        "                        float t_r = te / sc_n;\n"
        "                        float fac = (t_r / s2) * t_r;\n"
        "                        a1 += (fac * sx) * sc_n; a2 += (fac * sy) * sc_n;\n"
        "                        float f2 = fac / s2;\n"
        "                        kap += f2 * (sr * sr);\n"
        "                        gam1 -= f2 * (sx * sx - sy * sy);\n"
        "                        gam2 -= f2 * (2.0f * sx * sy);\n"
        "                    } else {\n"
        "                        float R2 = dx * dx + dy * dy + rc * rc + p.eps_reg;\n"
        "                        float te2 = te * te;\n"
        "                        float fac = te2 / R2;\n"
        "                        a1 += fac * dx; a2 += fac * dy;\n"
        "                        float f2 = fac / R2;\n"
        "                        kap += f2 * (rc * rc + p.eps_reg);\n"
        "                        gam1 -= f2 * (dx * dx - dy * dy);\n"
        "                        gam2 -= f2 * (2.0f * dx * dy);\n"
        "                    }\n"
        "                } else if (L.type == 1u) {\n"
        "                    float x = dx * L.cphi + dy * L.sphi;\n"
        "                    float y = -dx * L.sphi + dy * L.cphi;\n"
        "                    float q = L.scale, q2 = q * q, sc_r = L.core, b = L.b_sie, qp = L.qprime;\n"
        "                    float rmax = fmax(fabs(x), fmax(fabs(y), sc_r));\n"
        "                    float u, v, k_loc, g1p, g2p;\n"
        "                    if (rmax > 1e16f) {\n"
        "                        float sx = x / rmax, sy = y / rmax, ssc = sc_r / rmax;\n"
        "                        float spsi = sqrt(q2 * (sx * sx + ssc * ssc) + sy * sy);\n"
        "                        float sD = sx * sx + sy * sy + 2.0f * ssc * spsi + (1.0f + q2) * ssc * ssc;\n"
        "                        u = sx / (spsi + ssc); v = sy / (spsi + q2 * ssc);\n"
        "                        float b_r = b / rmax;\n"
        "                        k_loc = (0.5f * b_r) / spsi;\n"
        "                        float sb_pd = b_r / (spsi * sD);\n"
        "                        float dxx = sb_pd * (sy * sy + q2 * ssc * ssc + ssc * spsi);\n"
        "                        float dyy = sb_pd * (sx * sx + ssc * ssc + ssc * spsi);\n"
        "                        g1p = 0.5f * (dxx - dyy);\n"
        "                        g2p = -sb_pd * (sx * sy);\n"
        "                    } else {\n"
        "                        float psi = sqrt(q2 * (x * x + sc_r * sc_r) + y * y + p.eps_reg);\n"
        "                        float D = x * x + y * y + 2.0f * sc_r * psi + (1.0f + q2) * sc_r * sc_r + p.eps_reg;\n"
        "                        u = x / (psi + sc_r); v = y / (psi + q2 * sc_r);\n"
        "                        k_loc = (0.5f * b) / psi;\n"
        "                        float b_pd = b / (psi * D);\n"
        "                        float dxx = b_pd * (y * y + q2 * sc_r * sc_r + sc_r * psi);\n"
        "                        float dyy = b_pd * (x * x + sc_r * sc_r + sc_r * psi);\n"
        "                        g1p = 0.5f * (dxx - dyy);\n"
        "                        g2p = -b_pd * (x * y);\n"
        "                    }\n"
        "                    float axp, ayp;\n"
        "                    if (1.0f - q2 < 1e-4f) {\n"
        "                        float omq2 = 1.0f - q2;\n"
        "                        float u2 = u * u, v2 = v * v;\n"
        "                        axp = b * u * (1.0f - omq2 * u2 * (1.0f / 3.0f - 0.2f * omq2 * u2));\n"
        "                        ayp = b * v * (1.0f + omq2 * v2 * (1.0f / 3.0f + 0.2f * omq2 * v2));\n"
        "                    } else {\n"
        "                        axp = (b / qp) * atan(qp * u);\n"
        "                        float qv = clamp(qp * v, -0.999999f, 0.999999f);\n"
        "                        ayp = (b / qp) * (0.5f * log((1.0f + qv) / (1.0f - qv)));\n"
        "                    }\n"
        "                    a1 += axp * L.cphi - ayp * L.sphi;\n"
        "                    a2 += axp * L.sphi + ayp * L.cphi;\n"
        "                    kap += k_loc;\n"
        "                    gam1 += g1p * L.c2phi - g2p * L.s2phi;\n"
        "                    gam2 += g1p * L.s2phi + g2p * L.c2phi;\n"
        "                } else {\n"
        "                    float ks = L.strength, ts = L.scale;\n"
        "                    float rmax = fmax(fabs(dx), fabs(dy));\n"
        "                    if (rmax > 1e16f) {\n"
        "                        float sx = dx / rmax, sy = dy / rmax;\n"
        "                        float s2 = sx * sx + sy * sy, sr = sqrt(s2);\n"
        "                        float xn = sr * (rmax / ts);\n"
        "                        if (isfinite(xn) && xn > 1e6f) {\n"
        "                            float F = (0.5f * CS_PI) / xn;\n"
        "                            float lterm = log(0.5f * xn) + F;\n"
        "                            float a_fac = (4.0f * ks * lterm / xn) * (ts / rmax);\n"
        "                            a1 += a_fac * sx; a2 += a_fac * sy;\n"
        "                            float k_loc = ((2.0f * ks * (1.0f - F)) / xn) / xn;\n"
        "                            float kbar = ((4.0f * ks * lterm) / xn) / xn;\n"
        "                            kap += k_loc;\n"
        "                            float gt = (kbar - k_loc) / s2;\n"
        "                            gam1 -= gt * (sx * sx - sy * sy);\n"
        "                            gam2 -= gt * (2.0f * sx * sy);\n"
        "                        } else if (isfinite(xn)) {\n"
        "                            float g_x2, k_loc;\n"
        "                            nfw_eval_f(xn, ks, g_x2, k_loc);\n"
        "                            float kbar = 4.0f * ks * g_x2;\n"
        "                            a1 += kbar * dx; a2 += kbar * dy;\n"
        "                            kap += k_loc;\n"
        "                            float gt = (kbar - k_loc) / s2;\n"
        "                            gam1 -= gt * (sx * sx - sy * sy);\n"
        "                            gam2 -= gt * (2.0f * sx * sy);\n"
        "                        }\n"
        "                    } else {\n"
        "                        float r2 = dx * dx + dy * dy + p.eps_reg;\n"
        "                        float r_reg = sqrt(r2);\n"
        "                        float g_x2, k_loc;\n"
        "                        nfw_eval_f(r_reg / ts, ks, g_x2, k_loc);\n"
        "                        float kbar = 4.0f * ks * g_x2;\n"
        "                        a1 += kbar * dx; a2 += kbar * dy;\n"
        "                        kap += k_loc;\n"
        "                        float gt = (kbar - k_loc) / r2;\n"
        "                        gam1 -= gt * (dx * dx - dy * dy);\n"
        "                        gam2 -= gt * (2.0f * dx * dy);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint n_cr = 0u, fl = 0u;\n"
        "    float mu_abs = 0.0f;\n"
        "    if (act) {\n"
        "        float omk = 1.0f - kap;\n"
        "        float det_a = fma(omk, omk, -(gam1 * gam1 + gam2 * gam2));\n"
        "        float mfl = fmax(p.eps_reg, 1e-12f);\n"
        "        float det_s = (fabs(det_a) >= mfl) ? det_a : (det_a < 0.0f ? -mfl : mfl);\n"
        "        float mu = 1.0f / det_s;\n"
        "        if (!isfinite(a1) || !isfinite(a2) || !isfinite(kap) || !isfinite(gam1) ||\n"
        "            !isfinite(gam2) || !isfinite(mu) || !isfinite(det_a)) {\n"
        "            fl |= CS_ST_NONFINITE;\n"
        "        } else {\n"
        "            alpha_out[2u * px + 0u] = a1;\n"
        "            alpha_out[2u * px + 1u] = a2;\n"
        "            lensing_out[4u * px + 0u] = kap;\n"
        "            lensing_out[4u * px + 1u] = gam1;\n"
        "            lensing_out[4u * px + 2u] = gam2;\n"
        "            lensing_out[4u * px + 3u] = mu;\n"
        "            if ((p.mask & 1u) != 0u) det_a_out[px] = det_a;\n"
        "            if (fabs(det_a) <= p.crit_thresh) n_cr = 1u;\n"
        "            mu_abs = fabs(mu);\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float sg_k = simd_sum(act ? kap : 0.0f);\n"
        "        float sg_m = simd_sum(act ? mu_abs : 0.0f);\n"
        "        uint sg_c = simd_sum(n_cr);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            cs_atomic_add_f(&st->total_u, sg_k);\n"
        "            cs_atomic_add_f(&st->aux_u, sg_m);\n"
        "            if (sg_c > 0u) atomic_fetch_add_explicit(&st->counts[0], sg_c, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 5 (Eisenstein-Hu P(k) + Limber C_ell + xi) & Pillar 6 (Stellar)
// ---------------------------------------------------------------------------

static NSString *cosmo_msl_part4(void)
{
    static const char s[] =
        "\n"
        "// === PILLAR 5: Batched Eisenstein-Hu BAO P(k), Limber C_ell & xi_0/xi_2 ===\n"
        "static inline float j0_f(float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax < 0.1f) {\n"
        "        float x2 = x * x;\n"
        "        return 1.0f - x2 * (1.0f / 6.0f - x2 * (1.0f / 120.0f - x2 / 5040.0f));\n"
        "    }\n"
        "    return sin(x) / x;\n"
        "}\n"
        "static inline float j2_f(float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax < 0.1f) {\n"
        "        float x2 = x * x;\n"
        "        return (x2 / 15.0f) * (1.0f - x2 * (1.0f / 14.0f - x2 * (1.0f / 504.0f - x2 / 33264.0f)));\n"
        "    }\n"
        "    float ix = 1.0f / x, ix2 = ix * ix;\n"
        "    return (3.0f * ix2 - 1.0f) * ix * sin(x) - 3.0f * ix2 * cos(x);\n"
        "}\n"
        "static inline float w_th_f(float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax < 0.1f) {\n"
        "        float x2 = x * x;\n"
        "        return 1.0f - x2 * (0.1f - x2 * (1.0f / 280.0f - x2 / 15120.0f));\n"
        "    }\n"
        "    return 3.0f * (sin(x) - x * cos(x)) / (x * x * x);\n"
        "}\n"
        "\n"
        "kernel void k_pk_prep(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device const float *k_grid [[buffer(1)]],\n"
        "    device const float *ell_grid [[buffer(2)]],\n"
        "    device const float *z_chi [[buffer(3)]],\n"
        "    device const float *w_kern [[buffer(4)]],\n"
        "    device const float *r_grid [[buffer(5)]],\n"
        "    device float *aux_buf [[buffer(6)]],\n"
        "    device CsStat *st [[buffer(7)]],\n"
        "    constant CsPkClP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    // aux_buf layout: [0..nk-1] lnk, [nk..2*nk-1] w_lnk, [2*nk..3*nk-1] w_th2, [3*nk..3*nk+nz-1] w_z\n"
        "    uint fl = 0u;\n"
        "    const uint nk = p.n_k;\n"
        "    for (uint j = gid; j < nk; j += gsz) {\n"
        "        float k = k_grid[j];\n"
        "        if (!isfinite(k)) fl |= CS_ST_NONFINITE;\n"
        "        else if (!cs_pos_ok(k) || (j > 0u && !(k > k_grid[j - 1u]))) fl |= CS_ST_RANGE;\n"
        "        else {\n"
        "            aux_buf[j] = log(k);\n"
        "            float wt = w_th_f(k * p.r8_mpc_h);\n"
        "            aux_buf[2u * nk + j] = wt * wt;\n"
        "            float wln;\n"
        "            if (j == 0u) wln = 0.5f * (log(k_grid[1u]) - log(k));\n"
        "            else if (j + 1u == nk) wln = 0.5f * (log(k) - log(k_grid[nk - 2u]));\n"
        "            else wln = 0.5f * (log(k_grid[j + 1u]) - log(k_grid[j - 1u]));\n"
        "            aux_buf[nk + j] = wln;\n"
        "        }\n"
        "    }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        for (uint l = gid; l < p.n_ell; l += gsz) {\n"
        "            float ev = ell_grid[l];\n"
        "            if (!isfinite(ev)) fl |= CS_ST_NONFINITE;\n"
        "            else if (!cs_pos_ok(ev)) fl |= CS_ST_RANGE;\n"
        "        }\n"
        "        for (uint a = gid; a < p.n_z_limber; a += gsz) {\n"
        "            float zv = z_chi[a];\n"
        "            if (!isfinite(zv)) fl |= CS_ST_NONFINITE;\n"
        "            else if (!cs_pos_ok(zv) || (a > 0u && !(zv > z_chi[a - 1u]))) fl |= CS_ST_RANGE;\n"
        "            else {\n"
        "                float wz;\n"
        "                if (a == 0u) wz = 0.5f * (z_chi[1u] - zv);\n"
        "                else if (a + 1u == p.n_z_limber) wz = 0.5f * (zv - z_chi[p.n_z_limber - 2u]);\n"
        "                else wz = 0.5f * (z_chi[a + 1u] - z_chi[a - 1u]);\n"
        "                aux_buf[3u * nk + a] = wz;\n"
        "            }\n"
        "        }\n"
        "        uint nw = p.n_bins * p.n_z_limber;\n"
        "        for (uint i = gid; i < nw; i += gsz) {\n"
        "            if (!isfinite(w_kern[i])) fl |= CS_ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    if ((p.mask & 4u) != 0u) {\n"
        "        for (uint r = gid; r < p.n_r; r += gsz) {\n"
        "            float rv = r_grid[r];\n"
        "            if (!isfinite(rv)) fl |= CS_ST_NONFINITE;\n"
        "            else if (!cs_pos_ok(rv)) fl |= CS_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    uint n_mf = (p.m1 - p.m0) * 8u, base = p.m0 * 8u;\n"
        "    for (uint i = gid; i < n_mf; i += gsz) {\n"
        "        if (!isfinite(models_in[base + i])) fl |= CS_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "kernel void k_pk_bessel_mat(\n"
        "    device const float *k_grid [[buffer(0)]],\n"
        "    device const float *aux_buf [[buffer(1)]],\n"
        "    device const float *r_grid [[buffer(2)]],\n"
        "    device float *m0_mat [[buffer(3)]],\n"
        "    device float *m2_mat [[buffer(4)]],\n"
        "    device CsStat *st [[buffer(5)]],\n"
        "    constant CsPkClP &p [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (cs_has_err(st)) return;\n"
        "    if (gid.x >= p.n_k || gid.y >= p.n_r) return;\n"
        "    uint j = gid.x, r = gid.y;\n"
        "    float kj = k_grid[j], rv = r_grid[r], wln = aux_buf[p.n_k + j];\n"
        "    float ak = p.damping_alpha * kj;\n"
        "    float base = 0.0f;\n"
        "    if (!(p.damping_alpha > 0.0f && (!isfinite(ak) || ak > 88.0f))) {\n"
        "        float damp = (p.damping_alpha > 0.0f) ? exp(-ak) : 1.0f;\n"
        "        base = (0.5f * CS_INV_PI * CS_INV_PI) * (kj * kj * kj) * wln * damp;\n"
        "    }\n"
        "    float kr = kj * rv;\n"
        "    float m0v = (base != 0.0f) ? (base * j0_f(kr)) : 0.0f;\n"
        "    float m2v = (base != 0.0f) ? (base * j2_f(kr)) : 0.0f;\n"
        "    if (!isfinite(m0v) || !isfinite(m2v)) cs_set_flag(st, CS_ST_NONFINITE);\n"
        "    m0_mat[ulong(r) * p.n_k + j] = m0v;\n"
        "    m2_mat[ulong(r) * p.n_k + j] = m2v;\n"
        "}\n"
        "\n"
        "static inline float eh_t0_f(float q, float ac, float bc) {\n"
        "    float C = (14.2f / ac) + 386.0f / (1.0f + 69.9f * pow(q, 1.08f));\n"
        "    float L = log(2.71828183f + 1.8f * bc * q);\n"
        "    return L / (L + C * q * q);\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per model: Eisenstein-Hu T(k), sigma_8 norm, and Limber C_ell\n"
        "kernel void k_pk_eh_cl(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device const float *k_grid [[buffer(1)]],\n"
        "    device const float *aux_buf [[buffer(2)]],\n"
        "    device const float *ell_grid [[buffer(3)]],\n"
        "    device const float *z_chi [[buffer(4)]],\n"
        "    device const float *w_kern [[buffer(5)]],\n"
        "    device float *pk_out [[buffer(6)]],\n"
        "    device float *tk_out [[buffer(7)]],\n"
        "    device float *cl_out [[buffer(8)]],\n"
        "    device float *logpk_scr [[buffer(9)]],\n"
        "    device CsStat *st [[buffer(10)]],\n"
        "    constant CsPkClP &p [[buffer(11)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]],\n"
        "    uint sgit [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    threadgroup float tg_dp2[8][256];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint m = p.m0 + tgid * 8u + sgit;\n"
        "    if (m >= p.m1) return;\n"
        "    const uint nk = p.n_k;\n"
        "\n"
        "    float om = 0.0f, ob = 0.0f, h = 0.0f, ns = 0.0f, s8 = 0.0f, ode = 0.0f;\n"
        "    float fb = 0.0f, fc = 0.0f, keq = 0.0f, s_mpc = 0.0f, ksilk = 0.0f;\n"
        "    float ac = 0.0f, bc = 0.0f, ab = 0.0f, bnode3 = 0.0f, bb3 = 0.0f, Dp2_eval = 1.0f;\n"
        "    uint bad = 0u;\n"
        "    if (sl == 0u) {\n"
        "        uint bo = m * 8u;\n"
        "        om = models_in[bo + 0u]; ob = models_in[bo + 1u];\n"
        "        h  = models_in[bo + 2u]; ns = models_in[bo + 3u];\n"
        "        s8 = models_in[bo + 4u]; float tc = models_in[bo + 5u];\n"
        "        float ze = models_in[bo + 6u]; ode = models_in[bo + 7u];\n"
        "        float w0 = om * h * h, wb = ob * h * h;\n"
        "        if (!cs_pos_ok(om) || !cs_pos_ok(ob) || !(ob < om) || !cs_pos_ok(h) ||\n"
        "            !cs_pos_ok(s8) || !cs_pos_ok(tc) || ze < 0.0f || ode < 0.0f ||\n"
        "            ns <= -4.0f || ns >= 8.0f || !(w0 >= 1e-12f) || !(wb >= 1e-12f) ||\n"
        "            !(tc >= 0.05f) || tc > 1e4f) {\n"
        "            bad = CS_ST_RANGE;\n"
        "        } else {\n"
        "            float th27 = tc / 2.7f;\n"
        "            float th27_2 = th27 * th27, th27_4 = th27_2 * th27_2;\n"
        "            float zeq = 2.50e4f * w0 / th27_4;\n"
        "            keq = 7.46e-2f * w0 / th27_2;\n"
        "            float b1 = 0.313f * pow(w0, -0.419f) * (1.0f + 0.607f * pow(w0, 0.674f));\n"
        "            float b2 = 0.238f * pow(w0, 0.223f);\n"
        "            float zd = 1291.0f * pow(w0, 0.251f) / (1.0f + 0.659f * pow(w0, 0.828f)) * (1.0f + b1 * pow(wb, b2));\n"
        "            float rd = 31.5f * wb / th27_4 * (1000.0f / zd);\n"
        "            float req = 31.5f * wb / th27_4 * (1000.0f / zeq);\n"
        "            s_mpc = (2.0f / (3.0f * keq)) * sqrt(6.0f / req) * log((sqrt(1.0f + rd) + sqrt(rd + req)) / (1.0f + sqrt(req)));\n"
        "            ksilk = 1.6f * pow(wb, 0.52f) * pow(w0, 0.73f) * (1.0f + pow(10.4f * w0, -0.95f));\n"
        "            fb = ob / om; fc = 1.0f - fb;\n"
        "            float a1 = pow(46.9f * w0, 0.670f) * (1.0f + pow(32.1f * w0, -0.532f));\n"
        "            float a2 = pow(12.0f * w0, 0.424f) * (1.0f + pow(45.0f * w0, -0.582f));\n"
        "            ac = pow(a1, -fb) * pow(a2, -fb * fb * fb);\n"
        "            float b1c = 0.944f / (1.0f + pow(458.0f * w0, -0.708f));\n"
        "            float b2c = pow(0.395f * w0, -0.0266f);\n"
        "            bc = 1.0f / (1.0f + b1c * (pow(fc, b2c) - 1.0f));\n"
        "            float y = (1.0f + zeq) / (1.0f + zd);\n"
        "            float sq1y = sqrt(1.0f + y);\n"
        "            float Gy = (sq1y > 1.0f + 1e-6f) ? (y * (-6.0f * sq1y + (2.0f + 3.0f * y) * log((sq1y + 1.0f) / (sq1y - 1.0f)))) : 0.0f;\n"
        "            ab = 2.07f * keq * s_mpc * pow(1.0f + rd, -0.75f) * Gy;\n"
        "            float bn = 8.41f * pow(w0, 0.435f);\n"
        "            float bb = 0.5f + fb + (3.0f - 2.0f * fb) * sqrt((17.2f * w0) * (17.2f * w0) + 1.0f);\n"
        "            bnode3 = bn * bn * bn; bb3 = bb * bb * bb;\n"
        "            if (!isfinite(s_mpc) || !isfinite(ksilk) || !isfinite(ac) || !isfinite(bc) ||\n"
        "                !isfinite(ab) || !(s_mpc > 0.0f) || !(ksilk > 0.0f) || !(ac > 0.0f)) {\n"
        "                bad = CS_ST_RANGE;\n"
        "            } else if (ze > 0.0f) {\n"
        "                float ok = (1.0f - om) - ode;\n"
        "                float a_init = clamp(0.25f / (1.0f + ze), 1e-5f, 1e-3f);\n"
        "                float x_cur = log(a_init), f = 1.0f, lnD = 0.0f, lnDz = 0.0f;\n"
        "                float dummy1, dummy2;\n"
        "                for (int ph = 0; ph < 2 && bad == 0u; ph++) {\n"
        "                    float x_tgt = (ph == 0) ? -log(1.0f + ze) : 0.0f;\n"
        "                    float dxt = x_tgt - x_cur;\n"
        "                    if (dxt > 0.0f) {\n"
        "                        uint nst = clamp(uint(ceil(dxt / 0.05f)), 1u, 256u);\n"
        "                        float hs = dxt / float(nst);\n"
        "                        for (uint s = 0u; s < nst; s++) {\n"
        "                            float xs = x_cur + float(s) * hs;\n"
        "                            float dl1, om1, dl2, om2, dl4, om4;\n"
        "                            float e1 = flrw_e2_u_f(-xs, om, ode, 0.0f, ok, -1.0f, 0.0f, dl1, om1);\n"
        "                            float e2 = flrw_e2_u_f(-(xs + 0.5f * hs), om, ode, 0.0f, ok, -1.0f, 0.0f, dl2, om2);\n"
        "                            float e4 = flrw_e2_u_f(-(xs + hs), om, ode, 0.0f, ok, -1.0f, 0.0f, dl4, om4);\n"
        "                            if (!(e1 > 1e-30f) || !(e2 > 1e-30f) || !(e4 > 1e-30f)) { bad = CS_ST_RANGE; break; }\n"
        "                            float f0 = f;\n"
        "                            float k1 = 1.5f * om1 - f0 * f0 - (2.0f + dl1) * f0;\n"
        "                            float fm1 = f0 + 0.5f * hs * k1;\n"
        "                            float k2 = 1.5f * om2 - fm1 * fm1 - (2.0f + dl2) * fm1;\n"
        "                            float fm2 = f0 + 0.5f * hs * k2;\n"
        "                            float k3 = 1.5f * om2 - fm2 * fm2 - (2.0f + dl2) * fm2;\n"
        "                            float fm3 = f0 + hs * k3;\n"
        "                            float k4 = 1.5f * om4 - fm3 * fm3 - (2.0f + dl4) * fm3;\n"
        "                            f = f0 + (hs / 6.0f) * (k1 + 2.0f * (k2 + k3) + k4);\n"
        "                            lnD += (hs / 6.0f) * (f0 + 2.0f * (fm1 + fm2) + fm3);\n"
        "                        }\n"
        "                        x_cur = x_tgt;\n"
        "                    }\n"
        "                    if (ph == 0) lnDz = lnD;\n"
        "                }\n"
        "                (void)dummy1; (void)dummy2;\n"
        "                float dp = exp(lnDz - lnD);\n"
        "                Dp2_eval = dp * dp;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    bad = simd_broadcast(bad, 0u);\n"
        "    if (bad != 0u) { if (sl == 0u) cs_set_flag(st, bad); return; }\n"
        "    om = simd_broadcast(om, 0u); ode = simd_broadcast(ode, 0u);\n"
        "    h = simd_broadcast(h, 0u); ns = simd_broadcast(ns, 0u); s8 = simd_broadcast(s8, 0u);\n"
        "    fb = simd_broadcast(fb, 0u); fc = simd_broadcast(fc, 0u);\n"
        "    keq = simd_broadcast(keq, 0u); s_mpc = simd_broadcast(s_mpc, 0u); ksilk = simd_broadcast(ksilk, 0u);\n"
        "    ac = simd_broadcast(ac, 0u); bc = simd_broadcast(bc, 0u); ab = simd_broadcast(ab, 0u);\n"
        "    bnode3 = simd_broadcast(bnode3, 0u); bb3 = simd_broadcast(bb3, 0u);\n"
        "    Dp2_eval = simd_broadcast(Dp2_eval, 0u);\n"
        "\n"
        "    const float inv_2pi2 = 0.5f * CS_INV_PI * CS_INV_PI;\n"
        "    const bool w_tk = (p.mask & 1u) != 0u;\n"
        "    const bool w_cl = (p.mask & 2u) != 0u;\n"
        "    ulong row_k = ulong(m) * nk;\n"
        "    float l_var8 = 0.0f;\n"
        "    uint tk_fl = 0u;\n"
        "    for (uint j = sl; j < nk; j += 32u) {\n"
        "        float kj = k_grid[j], lkj = aux_buf[j];\n"
        "        float kp = kj * h;\n"
        "        float q = kp / (13.41f * keq);\n"
        "        float x = kp * s_mpc, x2 = x * x, x3 = x2 * x;\n"
        "        float t0_1_bc = eh_t0_f(q, 1.0f, bc);\n"
        "        float t0_ac_bc = eh_t0_f(q, ac, bc);\n"
        "        float t0_1_1 = eh_t0_f(q, 1.0f, 1.0f);\n"
        "        float x54 = x / 5.4f, x54_2 = x54 * x54;\n"
        "        float ff = 1.0f / (1.0f + x54_2 * x54_2);\n"
        "        float Tc = ff * t0_1_bc + (1.0f - ff) * t0_ac_bc;\n"
        "        float kst = (x > 0.0f) ? ((x > 1e6f) ? x : ((x * x) / pow(x3 + bnode3, 1.0f / 3.0f))) : 0.0f;\n"
        "        float darg = pow(kp / ksilk, 1.4f);\n"
        "        float damp = (!isfinite(darg) || darg > 88.0f) ? 0.0f : exp(-darg);\n"
        "        float x52 = x / 5.2f;\n"
        "        float ab_term = (damp == 0.0f) ? 0.0f : ((x > 1e6f ? ab : (ab * x3 / (x3 + bb3))) * damp);\n"
        "        float Tb = (t0_1_1 / (1.0f + x52 * x52) + ab_term) * j0_f(kst);\n"
        "        float Tk = fb * Tb + fc * Tc;\n"
        "        float p0 = exp(ns * lkj) * Tk * Tk;\n"
        "        if (!isfinite(Tk) || !isfinite(p0)) tk_fl |= CS_ST_NONFINITE;\n"
        "        pk_out[row_k + j] = p0;\n"
        "        if (w_tk) tk_out[row_k + j] = Tk;\n"
        "        l_var8 += inv_2pi2 * (kj * kj * kj) * aux_buf[nk + j] * aux_buf[2u * nk + j] * p0;\n"
        "    }\n"
        "    if (simd_or(tk_fl) != 0u) { if (sl == 0u) cs_set_flag(st, CS_ST_NONFINITE); return; }\n"
        "    float var8 = simd_sum(l_var8);\n"
        "    if (!isfinite(var8)) { if (sl == 0u) cs_set_flag(st, CS_ST_NONFINITE); return; }\n"
        "    if (!(var8 > 1e-35f)) { if (sl == 0u) cs_set_flag(st, CS_ST_RANGE); return; }\n"
        "    float norm0 = (s8 * s8) / var8;\n"
        "    float normz = norm0 * Dp2_eval;\n"
        "    float l_tot = 0.0f;\n"
        "    uint l_fl = 0u;\n"
        "    ulong lpk_row = ulong(m - p.m0) * nk;\n"
        "    for (uint j = sl; j < nk; j += 32u) {\n"
        "        float p_raw = pk_out[row_k + j];\n"
        "        float p0 = p_raw * norm0;\n"
        "        float pz = p_raw * normz;\n"
        "        if (!isfinite(pz) || !isfinite(p0)) l_fl |= CS_ST_NONFINITE;\n"
        "        pk_out[row_k + j] = pz;\n"
        "        if (w_cl) logpk_scr[lpk_row + j] = (p0 > 1e-38f) ? log(p0) : -88.0f;\n"
        "        if (p.want_stats != 0u) l_tot += pz;\n"
        "    }\n"
        "    uint any_fl = simd_or(l_fl);\n"
        "    if (any_fl != 0u) { if (sl == 0u) cs_set_flag(st, any_fl); return; }\n"
        "    if (p.want_stats != 0u) {\n"
        "        float s_tot = simd_sum(l_tot);\n"
        "        if (sl == 0u) {\n"
        "            cs_atomic_add_f(&st->total_u, s_tot);\n"
        "            cs_atomic_add_f(&st->aux_u, s_mpc);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Optional Limber angular cross-power spectra C_ell^{ij}\n"
        "    if (w_cl) {\n"
        "        const uint nz_l = p.n_z_limber, nell = p.n_ell, nbins = p.n_bins, npairs = p.npairs;\n"
        "        float ok = (1.0f - om) - ode;\n"
        "        ulong cl_base = ulong(m) * ulong(npairs) * ulong(nell);\n"
        "        for (uint idx = sl; idx < npairs * nell; idx += 32u) cl_out[cl_base + idx] = 0.0f;\n"
        "        float a_init = clamp(0.25f / (1.0f + z_chi[nz_l - 1u]), 1e-5f, 1e-3f);\n"
        "        float lnD_0 = 0.0f;\n"
        "        uint bg_bad = 0u;\n"
        "        if (sl == 0u) {\n"
        "            float xc = log(a_init), f = 1.0f, ld = 0.0f;\n"
        "            for (int a = int(nz_l) - 1; a >= -1 && bg_bad == 0u; a--) {\n"
        "                float xt = (a >= 0) ? -log(1.0f + z_chi[a]) : 0.0f;\n"
        "                float dxt = xt - xc;\n"
        "                if (dxt > 0.0f) {\n"
        "                    uint nst = clamp(uint(ceil(dxt / 0.05f)), 1u, 128u);\n"
        "                    float hs = dxt / float(nst);\n"
        "                    for (uint s = 0u; s < nst; s++) {\n"
        "                        float xs = xc + float(s) * hs;\n"
        "                        float dl1, om1, dl2, om2, dl4, om4;\n"
        "                        float e1 = flrw_e2_u_f(-xs, om, ode, 0.0f, ok, -1.0f, 0.0f, dl1, om1);\n"
        "                        float e2 = flrw_e2_u_f(-(xs + 0.5f * hs), om, ode, 0.0f, ok, -1.0f, 0.0f, dl2, om2);\n"
        "                        float e4 = flrw_e2_u_f(-(xs + hs), om, ode, 0.0f, ok, -1.0f, 0.0f, dl4, om4);\n"
        "                        if (!(e1 > 1e-30f) || !(e2 > 1e-30f) || !(e4 > 1e-30f)) { bg_bad = CS_ST_RANGE; break; }\n"
        "                        float f0 = f;\n"
        "                        float k1 = 1.5f * om1 - f0 * f0 - (2.0f + dl1) * f0;\n"
        "                        float fm1 = f0 + 0.5f * hs * k1;\n"
        "                        float k2 = 1.5f * om2 - fm1 * fm1 - (2.0f + dl2) * fm1;\n"
        "                        float fm2 = f0 + 0.5f * hs * k2;\n"
        "                        float k3 = 1.5f * om2 - fm2 * fm2 - (2.0f + dl2) * fm2;\n"
        "                        float fm3 = f0 + hs * k3;\n"
        "                        float k4 = 1.5f * om4 - fm3 * fm3 - (2.0f + dl4) * fm3;\n"
        "                        f = f0 + (hs / 6.0f) * (k1 + 2.0f * (k2 + k3) + k4);\n"
        "                        ld += (hs / 6.0f) * (f0 + 2.0f * (fm1 + fm2) + fm3);\n"
        "                    }\n"
        "                    xc = xt;\n"
        "                }\n"
        "                if (a >= 0) tg_dp2[sgit][a] = ld;\n"
        "            }\n"
        "            lnD_0 = ld;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bg_bad = simd_broadcast(bg_bad, 0u);\n"
        "        if (bg_bad != 0u) { if (sl == 0u) cs_set_flag(st, bg_bad); return; }\n"
        "        lnD_0 = simd_broadcast(lnD_0, 0u);\n"
        "        float chi_dim = 0.0f, u_prev = 0.0f;\n"
        "        const float lnk0 = aux_buf[0u], lnk1 = aux_buf[nk - 1u];\n"
        "        const float inv_dh = 1.0f / CS_DH100;\n"
        "        uint cl_fl = 0u;\n"
        "        for (uint a = 0u; a < nz_l; a++) {\n"
        "            float chi_a = 0.0f, Ea = 1.0f;\n"
        "            if (sl == 0u) {\n"
        "                float u_cur = log(1.0f + z_chi[a]);\n"
        "                float du = u_cur - u_prev;\n"
        "                if (du > 0.0f) {\n"
        "                    uint nsub = clamp(uint(ceil(du * 4.0f)), 1u, 32u);\n"
        "                    float hsub = du / float(nsub);\n"
        "                    float s_c = 0.0f;\n"
        "                    for (uint sb = 0u; sb < nsub; sb++) {\n"
        "                        float um = u_prev + (float(sb) + 0.5f) * hsub;\n"
        "                        for (uint q = 0u; q < 4u; q++) {\n"
        "                            float uq = um + 0.5f * hsub * k_gl4_x[q];\n"
        "                            float e1 = exp(uq), e2 = e1 * e1;\n"
        "                            float E2 = om * e2 * e1 + ok * e2 + ode;\n"
        "                            s_c = fma(k_gl4_w[q] * e1, 1.0f / sqrt(fmax(E2, 1e-30f)), s_c);\n"
        "                        }\n"
        "                    }\n"
        "                    chi_dim += 0.5f * hsub * s_c;\n"
        "                    u_prev = u_cur;\n"
        "                }\n"
        "                float opz = 1.0f + z_chi[a];\n"
        "                Ea = sqrt(fmax(om * opz * opz * opz + ok * opz * opz + ode, 1e-30f));\n"
        "                chi_a = CS_DH100 * chi_dim;\n"
        "            }\n"
        "            chi_a = simd_broadcast(chi_a, 0u);\n"
        "            Ea = simd_broadcast(Ea, 0u);\n"
        "            if (!(chi_a > 1e-12f)) continue;\n"
        "            float dp = exp(tg_dp2[sgit][a] - lnD_0);\n"
        "            float pref = aux_buf[3u * nk + a] * (Ea * inv_dh) * (dp * dp) / (chi_a * chi_a);\n"
        "            for (uint l = sl; l < nell; l += 32u) {\n"
        "                float lk = log((ell_grid[l] + 0.5f) / chi_a);\n"
        "                float p_val = 0.0f;\n"
        "                if (lk >= lnk0 && lk <= lnk1) {\n"
        "                    uint lo = 0u, hi = nk - 1u;\n"
        "                    while (lo + 1u < hi) {\n"
        "                        uint mid = (lo + hi) >> 1u;\n"
        "                        if (aux_buf[mid] <= lk) lo = mid; else hi = mid;\n"
        "                    }\n"
        "                    float t = (lk - aux_buf[lo]) / (aux_buf[hi] - aux_buf[lo]);\n"
        "                    p_val = exp(fma(t, logpk_scr[lpk_row + hi] - logpk_scr[lpk_row + lo], logpk_scr[lpk_row + lo]));\n"
        "                }\n"
        "                float pv = pref * p_val;\n"
        "                uint pidx = 0u;\n"
        "                for (uint b1 = 0u; b1 < nbins; b1++) {\n"
        "                    float wi = w_kern[b1 * nz_l + a];\n"
        "                    for (uint b2 = b1; b2 < nbins; b2++) {\n"
        "                        float wj = w_kern[b2 * nz_l + a];\n"
        "                        float nv = cl_out[cl_base + ulong(pidx) * nell + l] + (pv * wi * wj);\n"
        "                        if (!isfinite(nv)) cl_fl |= CS_ST_NONFINITE;\n"
        "                        cl_out[cl_base + ulong(pidx) * nell + l] = nv;\n"
        "                        pidx++;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (simd_or(cl_fl) != 0u && sl == 0u) cs_set_flag(st, CS_ST_NONFINITE);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Tiled 16x16 GEMM for xi_0(r) and xi_2(r) simultaneously (reads P(k) ONCE!)\n"
        "kernel void k_pk_xi_gemm(\n"
        "    device const float *pk_in [[buffer(0)]],\n"
        "    device const float *m0_mat [[buffer(1)]],\n"
        "    device const float *m2_mat [[buffer(2)]],\n"
        "    device float *xi_out [[buffer(3)]],\n"
        "    device CsStat *st [[buffer(4)]],\n"
        "    constant CsPkClP &p [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint m = p.m0 + tgid.y * 16u + ltid.y;\n"
        "    uint r = tgid.x * 16u + ltid.x;\n"
        "    threadgroup float sP[16][17], sM0[16][17], sM2[16][17];\n"
        "    float acc0 = 0.0f, acc2 = 0.0f;\n"
        "    const uint nk = p.n_k;\n"
        "    for (uint k0 = 0u; k0 < nk; k0 += 16u) {\n"
        "        uint km = k0 + ltid.x;\n"
        "        sP[ltid.y][ltid.x] = (m < p.m1 && km < nk) ? pk_in[ulong(m) * nk + km] : 0.0f;\n"
        "        uint kr = k0 + ltid.y;\n"
        "        sM0[ltid.y][ltid.x] = (r < p.n_r && kr < nk) ? m0_mat[ulong(r) * nk + kr] : 0.0f;\n"
        "        sM2[ltid.y][ltid.x] = (r < p.n_r && kr < nk) ? m2_mat[ulong(r) * nk + kr] : 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < 16u; k++) {\n"
        "            float pv = sP[ltid.y][k];\n"
        "            acc0 = fma(pv, sM0[k][ltid.x], acc0);\n"
        "            acc2 = fma(pv, sM2[k][ltid.x], acc2);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (m < p.m1 && r < p.n_r) {\n"
        "        if (!isfinite(acc0) || !isfinite(acc2)) cs_set_flag(st, CS_ST_NONFINITE);\n"
        "        xi_out[(ulong(m) * 2ul + 0ul) * p.n_r + r] = acc0;\n"
        "        xi_out[(ulong(m) * 2ul + 1ul) * p.n_r + r] = acc2;\n"
        "    }\n"
        "}\n"
        "\n"
        "// === PILLAR 6: Batched Polytrope / Chandrasekhar RK4 & Gray Atmospheres ===\n"
        "static inline float poly_src_f(int mode, float y, float n_poly, float inv_y02) {\n"
        "    if (mode == 0) {\n"
        "        if (n_poly == 0.0f) return 1.0f;\n"
        "        if (y <= 0.0f) return 0.0f;\n"
        "        if (n_poly == 1.0f) return y;\n"
        "        if (n_poly == 1.5f) return y * sqrt(y);\n"
        "        if (n_poly == 2.0f) return y * y;\n"
        "        if (n_poly == 3.0f) return y * y * y;\n"
        "        return exp2(n_poly * log2(y));\n"
        "    }\n"
        "    float d = y * y - inv_y02;\n"
        "    return (d > 0.0f) ? (d * sqrt(d)) : 0.0f;\n"
        "}\n"
        "\n"
        "static inline void stellar_rk4_f(int mode, float xi, float h, float n_poly,\n"
        "                                 float inv_y02, thread float &y1,\n"
        "                                 thread float &y2, thread float &y3) {\n"
        "    float u0 = y1, v0 = y2, w0 = y3;\n"
        "    float r1 = poly_src_f(mode, u0, n_poly, inv_y02);\n"
        "    float k1u = v0, k1v = (xi > 0.0f) ? (-2.0f * v0 / xi - r1) : (-r1 / 3.0f);\n"
        "    float k1w = -xi * xi * xi * v0 * r1;\n"
        "\n"
        "    float xm = xi + 0.5f * h;\n"
        "    float u1 = u0 + 0.5f * h * k1u, v1 = v0 + 0.5f * h * k1v;\n"
        "    float r2 = poly_src_f(mode, u1, n_poly, inv_y02);\n"
        "    float k2u = v1, k2v = -2.0f * v1 / xm - r2, k2w = -xm * xm * xm * v1 * r2;\n"
        "\n"
        "    float u2 = u0 + 0.5f * h * k2u, v2 = v0 + 0.5f * h * k2v;\n"
        "    float r3 = poly_src_f(mode, u2, n_poly, inv_y02);\n"
        "    float k3u = v2, k3v = -2.0f * v2 / xm - r3, k3w = -xm * xm * xm * v2 * r3;\n"
        "\n"
        "    float xe = xi + h;\n"
        "    float u3 = u0 + h * k3u, v3 = v0 + h * k3v;\n"
        "    float r4 = poly_src_f(mode, u3, n_poly, inv_y02);\n"
        "    float k4u = v3, k4v = -2.0f * v3 / xe - r4, k4w = -xe * xe * xe * v3 * r4;\n"
        "\n"
        "    float h6 = h / 6.0f;\n"
        "    y1 = u0 + h6 * (k1u + 2.0f * (k2u + k3u) + k4u);\n"
        "    y2 = v0 + h6 * (k1v + 2.0f * (k2v + k3v) + k4v);\n"
        "    y3 = w0 + h6 * (k1w + 2.0f * (k2w + k3w) + k4w);\n"
        "}\n"
        "\n"
        "kernel void k_stellar_val(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device const float *mu_grid [[buffer(1)]],\n"
        "    device CsStat *st [[buffer(2)]],\n"
        "    constant CsStellarP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        for (uint j = gid; j < p.n_mu; j += gsz) {\n"
        "            float mu = mu_grid[j];\n"
        "            if (!isfinite(mu)) fl |= CS_ST_NONFINITE;\n"
        "            else if (!cs_pos_ok(mu) || mu > 1.0f) fl |= CS_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    uint n_mf = (p.m1 - p.m0) * 8u, base = p.m0 * 8u;\n"
        "    for (uint i = gid; i < n_mf; i += gsz) {\n"
        "        if (!isfinite(models_in[base + i])) fl |= CS_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "kernel void k_stellar_eval(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device float *struct_out [[buffer(1)]],\n"
        "    device float *profile_out [[buffer(2)]],\n"
        "    device CsStat *st [[buffer(3)]],\n"
        "    constant CsStellarP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint m = p.m0 + gid;\n"
        "    bool act = (m < p.m1);\n"
        "    float o_xi1 = 0.0f, o_mass = 0.0f;\n"
        "    uint n_surf = 0u, fl = 0u;\n"
        "    if (act) {\n"
        "        uint bo = m * 8u;\n"
        "        float mf = models_in[bo + 0u], np_f = models_in[bo + 1u];\n"
        "        float y0_f = models_in[bo + 2u], mue_f = models_in[bo + 3u];\n"
        "        float xm_f = models_in[bo + 4u], s0_f = models_in[bo + 5u];\n"
        "        float alb_f = models_in[bo + 6u], bg_f = models_in[bo + 7u];\n"
        "        if ((mf != 0.0f && mf != 1.0f) || !cs_pos_ok(mue_f) ||\n"
        "            !cs_pos_ok(xm_f) || !cs_pos_ok(s0_f) || alb_f < 0.0f ||\n"
        "            alb_f >= 1.0f || bg_f < 0.0f ||\n"
        "            (mf == 0.0f && (np_f < 0.0f || np_f > 5.0f)) ||\n"
        "            (mf == 1.0f && !(y0_f > 1.0f))) {\n"
        "            fl |= CS_ST_RANGE;\n"
        "        } else {\n"
        "            int mode = int(mf);\n"
        "            float inv_y0 = (mode == 1) ? (1.0f / y0_f) : 0.0f;\n"
        "            float inv_y02 = inv_y0 * inv_y0;\n"
        "            float h = xm_f / float(p.n_steps);\n"
        "            float y_surf = inv_y0;\n"
        "            const bool w_prof = (p.mask & 1u) != 0u;\n"
        "            ulong pro = ulong(m) * ulong(p.n_steps + 1u);\n"
        "            if (w_prof) profile_out[pro] = 1.0f;\n"
        "            float y1, y2, y3;\n"
        "            if (mode == 0) {\n"
        "                float h2 = h * h, h4 = h2 * h2, h6 = h4 * h2;\n"
        "                float c6 = np_f * (8.0f * np_f - 5.0f);\n"
        "                y1 = 1.0f - h2 / 6.0f + (np_f / 120.0f) * h4 - (c6 / 15120.0f) * h6;\n"
        "                y2 = -h / 3.0f + (np_f / 30.0f) * h2 * h - (c6 / 2520.0f) * h4 * h;\n"
        "                y3 = (h4 * h) / 15.0f;\n"
        "            } else {\n"
        "                float oms = 1.0f - inv_y02, sq = sqrt(oms);\n"
        "                float c0 = oms * sq, c1 = 3.0f * sq;\n"
        "                float h2 = h * h, h4 = h2 * h2;\n"
        "                y1 = 1.0f - (c0 / 6.0f) * h2 + (c0 * c1 / 120.0f) * h4;\n"
        "                y2 = -(c0 / 3.0f) * h + (c0 * c1 / 30.0f) * h2 * h;\n"
        "                y3 = (c0 * c0 * h4 * h) / 15.0f;\n"
        "            }\n"
        "            if (w_prof) profile_out[pro + 1ul] = (y1 > y_surf) ? y1 : y_surf;\n"
        "            float xi_1 = xm_f, th_end = y1, dth_1 = y2, w_grav = y3;\n"
        "            bool found = (y1 <= y_surf);\n"
        "            float max_hr = 0.0f;\n"
        "            float prev_y1 = 1.0f, prev_y2 = 0.0f, prev_y3 = 0.0f, prev_xi = 0.0f, prev2_y2 = 0.0f;\n"
        "            for (uint k = 1u; k < p.n_steps; k++) {\n"
        "                float xi = float(k) * h;\n"
        "                if (found) {\n"
        "                    if (!w_prof) break;\n"
        "                    profile_out[pro + k + 1u] = y_surf;\n"
        "                    continue;\n"
        "                }\n"
        "                prev2_y2 = prev_y2; prev_xi = xi;\n"
        "                prev_y1 = y1; prev_y2 = y2; prev_y3 = y3;\n"
        "                stellar_rk4_f(mode, xi, h, np_f, inv_y02, y1, y2, y3);\n"
        "                if (k >= 2u && y1 > y_surf + 1e-4f && prev_y1 > y_surf + 1e-4f) {\n"
        "                    float d2 = (y2 - prev2_y2) / (2.0f * h);\n"
        "                    float hr = fabs(d2 + 2.0f * prev_y2 / xi + poly_src_f(mode, prev_y1, np_f, inv_y02));\n"
        "                    if (hr > max_hr) max_hr = hr;\n"
        "                }\n"
        "                if (y1 <= y_surf) {\n"
        "                    found = true;\n"
        "                    float s = clamp(h * (prev_y1 - y_surf) / fmax(prev_y1 - y1, 1e-30f), 0.0f, h);\n"
        "                    float ty1 = prev_y1, ty2 = prev_y2, ty3 = prev_y3;\n"
        "                    for (uint it = 0u; it < 4u; it++) {\n"
        "                        ty1 = prev_y1; ty2 = prev_y2; ty3 = prev_y3;\n"
        "                        if (s > 0.0f) stellar_rk4_f(mode, prev_xi, s, np_f, inv_y02, ty1, ty2, ty3);\n"
        "                        float fv = ty1 - y_surf;\n"
        "                        if (fabs(fv) <= 1e-7f || fabs(ty2) <= 1e-30f) break;\n"
        "                        s = clamp(s - fv / ty2, 0.0f, h);\n"
        "                    }\n"
        "                    xi_1 = prev_xi + s; th_end = y_surf; dth_1 = ty2; w_grav = ty3;\n"
        "                    if (w_prof) profile_out[pro + k + 1u] = y_surf;\n"
        "                } else {\n"
        "                    xi_1 = xi + h; th_end = y1; dth_1 = y2; w_grav = y3;\n"
        "                    if (w_prof) profile_out[pro + k + 1u] = y1;\n"
        "                }\n"
        "            }\n"
        "            if (found) n_surf = 1u;\n"
        "            float mass_dim = -xi_1 * xi_1 * dth_1;\n"
        "            float rho_r = (fabs(dth_1) > 1e-30f) ? (-xi_1 / (3.0f * dth_1)) : 0.0f;\n"
        "            float bind_c = (mass_dim > 1e-30f) ? ((w_grav * xi_1) / (mass_dim * mass_dim)) : 0.0f;\n"
        "            float mass_ph = (mode == 1) ? ((CS_MCH0 / (mue_f * mue_f)) * (mass_dim / 2.01823595f))\n"
        "                                        : (mass_dim / (mue_f * mue_f));\n"
        "            if (!isfinite(xi_1) || !isfinite(th_end) || !isfinite(dth_1) ||\n"
        "                !isfinite(mass_dim) || !isfinite(rho_r) || !isfinite(bind_c) ||\n"
        "                !isfinite(mass_ph) || !isfinite(max_hr)) {\n"
        "                fl |= CS_ST_NONFINITE;\n"
        "            } else {\n"
        "                ulong so = ulong(m) * 8ul;\n"
        "                struct_out[so + 0ul] = xi_1; struct_out[so + 1ul] = th_end;\n"
        "                struct_out[so + 2ul] = dth_1; struct_out[so + 3ul] = mass_dim;\n"
        "                struct_out[so + 4ul] = rho_r; struct_out[so + 5ul] = bind_c;\n"
        "                struct_out[so + 6ul] = mass_ph; struct_out[so + 7ul] = max_hr;\n"
        "                o_xi1 = xi_1; o_mass = mass_dim;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) cs_set_flag(st, fl);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float sg_x = simd_sum(act ? o_xi1 : 0.0f);\n"
        "        float sg_m = simd_sum(act ? o_mass : 0.0f);\n"
        "        uint sg_s = simd_sum(n_surf);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            cs_atomic_add_f(&st->total_u, sg_x);\n"
        "            cs_atomic_add_f(&st->aux_u, sg_m);\n"
        "            if (sg_s > 0u) atomic_fetch_add_explicit(&st->counts[0], sg_s, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per model for Gray Milne-Eddington / Feautrier Atmosphere\n"
        "// Zero thread-local arrays: uses 8 x 128 TG SRAM (4 KiB) for S(tau)!\n"
        "kernel void k_stellar_atmo(\n"
        "    device const float *models_in [[buffer(0)]],\n"
        "    device const float *mu_grid [[buffer(1)]],\n"
        "    device float *intensity_out [[buffer(2)]],\n"
        "    device CsStat *st [[buffer(3)]],\n"
        "    constant CsStellarP &p [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]],\n"
        "    uint sgit [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    threadgroup float tg_S[8][128], tg_du[8][128];\n"
        "    if (tid == 0u) tg_skip[0] = cs_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint m = p.m0 + tgid * 8u + sgit;\n"
        "    if (m >= p.m1) return;\n"
        "    float s0 = simd_broadcast(models_in[m * 8u + 5u], 0u);\n"
        "    float alb = simd_broadcast(models_in[m * 8u + 6u], 0u);\n"
        "    float beta = simd_broadcast(models_in[m * 8u + 7u], 0u);\n"
        "    ulong irow = ulong(m) * p.n_mu;\n"
        "    if (alb == 0.0f) {\n"
        "        for (uint j = sl; j < p.n_mu; j += 32u) {\n"
        "            float val = s0 * (1.0f + beta * mu_grid[j]);\n"
        "            if (!isfinite(val)) cs_set_flag(st, CS_ST_NONFINITE);\n"
        "            intensity_out[irow + j] = val;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    const uint nt = p.n_tau;\n"
        "    const float h = p.tau_max / float(nt - 1u);\n"
        "    if (sl == 0u) {\n"
        "        float omw = 1.0f - alb;\n"
        "        float inv3h2 = 1.0f / (3.0f * h * h);\n"
        "        float sq3 = 1.73205081f;\n"
        "        float dm = 2.0f * inv3h2 * (1.0f + sq3 * h) + omw;\n"
        "        float du = -2.0f * inv3h2;\n"
        "        float rhs = omw * s0;\n"
        "        tg_du[sgit][0] = du / dm;\n"
        "        tg_S[sgit][0] = rhs / dm;\n"
        "        for (uint i = 1u; i + 1u < nt; i++) {\n"
        "            float dl = -inv3h2;\n"
        "            float dmi = (2.0f * inv3h2 + omw) - dl * tg_du[sgit][i - 1u];\n"
        "            float B = s0 * (1.0f + beta * (float(i) * h));\n"
        "            tg_du[sgit][i] = (-inv3h2) / dmi;\n"
        "            tg_S[sgit][i] = (omw * B - dl * tg_S[sgit][i - 1u]) / dmi;\n"
        "        }\n"
        "        tg_S[sgit][nt - 1u] = s0 * (1.0f + beta * p.tau_max);\n"
        "        for (int i = int(nt) - 2; i >= 0; i--) {\n"
        "            tg_S[sgit][i] -= tg_du[sgit][i] * tg_S[sgit][i + 1];\n"
        "        }\n"
        "        for (uint i = 0u; i < nt; i++) {\n"
        "            float B = s0 * (1.0f + beta * (float(i) * h));\n"
        "            tg_S[sgit][i] = omw * B + alb * tg_S[sgit][i];\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint j = sl; j < p.n_mu; j += 32u) {\n"
        "        float mu = mu_grid[j], dt = h / mu;\n"
        "        float e_dt, w0, w1;\n"
        "        if (!isfinite(dt) || dt > 88.0f) {\n"
        "            e_dt = 0.0f; w0 = 1.0f; w1 = 0.0f;\n"
        "        } else if (dt < 1e-3f) {\n"
        "            e_dt = exp(-dt);\n"
        "            w0 = dt * (0.5f - dt * (1.0f / 3.0f - 0.125f * dt));\n"
        "            w1 = dt * (0.5f - dt * (1.0f / 6.0f - dt / 24.0f));\n"
        "        } else {\n"
        "            e_dt = exp(-dt);\n"
        "            float ome = 1.0f - e_dt;\n"
        "            w1 = (ome - dt * e_dt) / dt;\n"
        "            w0 = ome - w1;\n"
        "        }\n"
        "        float I0 = 0.0f, atten = 1.0f;\n"
        "        for (uint i = 0u; i + 1u < nt; i++) {\n"
        "            I0 = fma(atten, fma(w0, tg_S[sgit][i], w1 * tg_S[sgit][i + 1u]), I0);\n"
        "            atten *= e_dt;\n"
        "        }\n"
        "        if (atten > 0.0f) {\n"
        "            I0 = fma(atten, tg_S[sgit][nt - 1u] + s0 * beta * mu, I0);\n"
        "        }\n"
        "        if (!isfinite(I0)) cs_set_flag(st, CS_ST_NONFINITE);\n"
        "        intensity_out[irow + j] = I0;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, Precomputed Twiddles, Scratch Pool & Balanced HETERO Engine
// ---------------------------------------------------------------------------

typedef enum cs_kp_id {
    KP_INIT_STAT = 0,
    KP_REDUCE_STATS,
    KP_REDUCE_MERGE,
    KP_WRITE_SUMMARY,
    KP_FLRW_VAL,
    KP_FLRW_PREP,
    KP_FLRW_EVAL,
    KP_TRANSIT_VAL,
    KP_TRANSIT_EVAL,
    KP_PM3D_VAL_INIT,
    KP_PM3D_CHECK_MASS,
    KP_PM3D_CLEAR_RHO,
    KP_PM3D_CIC_DEP,
    KP_PM3D_COPY_SCALE,
    KP_PM3D_R2C_X,
    KP_PM3D_FFT_Y,
    KP_PM3D_FFT_Z_POIS,
    KP_PM3D_C2R_X,
    KP_PM3D_GRAD_FD,
    KP_PM3D_KICK_DRIFT,
    KP_LENS_PREP,
    KP_LENS_EVAL,
    KP_PK_PREP,
    KP_PK_BESSEL_MAT,
    KP_PK_EH_CL,
    KP_PK_XI_GEMM,
    KP_STELLAR_VAL,
    KP_STELLAR_EVAL,
    KP_STELLAR_ATMO,
    KP_COUNT
} cs_kp_id;

static const char *const k_cs_kp_names[KP_COUNT] = {
    "k_init_stat",       "k_reduce_stats",     "k_reduce_merge",
    "k_write_summary",   "k_flrw_val",         "k_flrw_prep",
    "k_flrw_eval",       "k_transit_val",
    "k_transit_eval",    "k_pm3d_val_init",    "k_pm3d_check_mass",
    "k_pm3d_clear_rho",  "k_pm3d_cic_deposit", "k_pm3d_copy_scale",
    "k_pm3d_r2c_x",      "k_pm3d_fft_y",       "k_pm3d_fft_z_poisson",
    "k_pm3d_c2r_x",      "k_pm3d_grad_fd",     "k_pm3d_kick_drift",
    "k_lens_prep",       "k_lens_eval",        "k_pk_prep",
    "k_pk_bessel_mat",   "k_pk_eh_cl",         "k_pk_xi_gemm",
    "k_stellar_val",     "k_stellar_eval",     "k_stellar_atmo",
};

// Static precomputed twiddle offsets for N in {4, 8, 16, 32, 64, 128}
static inline uint32_t cs_tw_c2c_off(uint32_t n)
{
    switch (n) {
    case 4u:   return 0u;
    case 8u:   return 4u;
    case 16u:  return 12u;
    case 32u:  return 28u;
    case 64u:  return 60u;
    case 128u: return 124u;
    default:   return 0u;
    }
}

static inline uint32_t cs_tw_half_off(uint32_t n)
{
    // R2C length N needs half-table of size M = N/2 (indices 0..M/2)
    switch (n) {
    case 8u:   return 0u;
    case 16u:  return 4u;
    case 32u:  return 12u;
    case 64u:  return 28u;
    case 128u: return 60u;
    default:   return 0u;
    }
}

typedef struct cs_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[KP_COUNT];
    id<MTLBuffer> dummy_buf;
    id<MTLBuffer> tw_c2c_buf;
    id<MTLBuffer> tw_half_buf;
} cs_gpu_cache;

#define CS_MAX_DEV_CACHES 8u
static pthread_mutex_t g_cs_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static cs_gpu_cache *g_cs_caches[CS_MAX_DEV_CACHES];
static uint32_t g_cs_cache_count = 0u;

static cs_gpu_cache *get_cs_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_cs_cache_lock);
    for (uint32_t i = 0u; i < g_cs_cache_count; i++) {
        if (g_cs_caches[i]->dev == dev) {
            cs_gpu_cache *c = g_cs_caches[i];
            pthread_mutex_unlock(&g_cs_cache_lock);
            return c;
        }
    }
    cs_gpu_cache *c = (cs_gpu_cache *)calloc(1u, sizeof(cs_gpu_cache));
    if (c == NULL) {
        pthread_mutex_unlock(&g_cs_cache_lock);
        set_msg(msg, msg_sz, "out of memory allocating Metal cache");
        return NULL;
    }
    c->dev = dev;

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:96000u];
        [src appendString:cosmo_msl_part1()];
        [src appendString:cosmo_msl_part2()];
        [src appendString:cosmo_msl_part3()];
        [src appendString:cosmo_msl_part4()];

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
            pthread_mutex_unlock(&g_cs_cache_lock);
            return NULL;
        }
        for (uint32_t k = 0u; k < KP_COUNT; k++) {
            NSString *fn = [NSString stringWithUTF8String:k_cs_kp_names[k]];
            id<MTLFunction> f = [c->lib newFunctionWithName:fn];
            if (f == nil) {
                char buf[128];
                snprintf(buf, sizeof buf, "missing Metal kernel %s",
                         k_cs_kp_names[k]);
                set_msg(msg, msg_sz, buf);
                free(c);
                pthread_mutex_unlock(&g_cs_cache_lock);
                return NULL;
            }
            c->pso[k] = [dev newComputePipelineStateWithFunction:f error:&err];
            if (c->pso[k] == nil) {
                set_msg(msg, msg_sz,
                        err != nil ? err.localizedDescription.UTF8String
                                   : "pipeline creation failed");
                free(c);
                pthread_mutex_unlock(&g_cs_cache_lock);
                return NULL;
            }
        }
        c->dummy_buf =
            [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        c->tw_c2c_buf =
            [dev newBufferWithLength:256u * 2u * sizeof(float)
                             options:MTLResourceStorageModeShared];
        c->tw_half_buf =
            [dev newBufferWithLength:128u * 2u * sizeof(float)
                             options:MTLResourceStorageModeShared];
        if (c->dummy_buf == nil || c->tw_c2c_buf == nil || c->tw_half_buf == nil) {
            set_msg(msg, msg_sz, "failed to allocate Metal static buffers");
            free(c);
            pthread_mutex_unlock(&g_cs_cache_lock);
            return NULL;
        }
        float *tc = (float *)c->tw_c2c_buf.contents;
        const uint32_t ns_c2c[6] = {4u, 8u, 16u, 32u, 64u, 128u};
        for (int s = 0; s < 6; s++) {
            uint32_t n = ns_c2c[s], off = cs_tw_c2c_off(n);
            for (uint32_t k = 0u; k < n; k++) {
                double a = -CS_TWO_PI * (double)k / (double)n;
                tc[(off + k) * 2u + 0u] = (float)cos(a);
                tc[(off + k) * 2u + 1u] = (float)sin(a);
            }
        }
        float *th = (float *)c->tw_half_buf.contents;
        const uint32_t ns_r2c[5] = {8u, 16u, 32u, 64u, 128u};
        for (int s = 0; s < 5; s++) {
            uint32_t n = ns_r2c[s], m = n >> 1u, off = cs_tw_half_off(n);
            for (uint32_t k = 0u; k < m; k++) {
                double a = -CS_TWO_PI * (double)k / (double)n;
                th[(off + k) * 2u + 0u] = (float)cos(a);
                th[(off + k) * 2u + 1u] = (float)sin(a);
            }
        }
    }

    if (g_cs_cache_count < CS_MAX_DEV_CACHES) {
        g_cs_caches[g_cs_cache_count++] = c;
    }
    pthread_mutex_unlock(&g_cs_cache_lock);
    return c;
}

typedef enum cs_sh_slot {
    SH_STAT = 0,
    SH_K1D = 1,
    SH_COUNT
} cs_sh_slot;

typedef enum cs_pv_slot {
    PV_A = 0,
    PV_B,
    PV_C,
    PV_D,
    PV_COUNT
} cs_pv_slot;

@interface BmCosmoScratch : NSObject {
  @public
    id<MTLBuffer> _sh[SH_COUNT];
    size_t _sh_sz[SH_COUNT];
    id<MTLBuffer> _pv[PV_COUNT];
    size_t _pv_sz[PV_COUNT];
    size_t _pv_total;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
- (BOOL)ensureSharedSlot:(cs_sh_slot)slot
                  device:(id<MTLDevice>)dev
                   bytes:(size_t)bytes;
- (BOOL)ensurePrivSlot:(cs_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes;
@end

@implementation BmCosmoScratch
- (BOOL)ensureSharedSlot:(cs_sh_slot)slot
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
- (BOOL)ensurePrivSlot:(cs_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    if (_pv[slot] != nil && _pv_sz[slot] >= bytes) return YES;
    size_t delta = bytes - _pv_sz[slot];
    if (_pv_total + delta > CS_SCRATCH_MAX_TOTAL) return NO;
    id<MTLBuffer> nb =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (nb == nil) return NO;
    _pv[slot] = nb;
    _pv_total += delta;
    _pv_sz[slot] = bytes;
    return YES;
}
@end

@interface BmCosmoScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCosmoScratch *> *_free;
}
- (BmCosmoScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCosmoScratch *)sc;
@end

@implementation BmCosmoScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [NSMutableArray arrayWithCapacity:CS_POOL_KEEP];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmCosmoScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmCosmoScratch *found = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmCosmoScratch *c = _free[i];
        if (c.doneEvent.signaledValue >= c.doneSig) {
            found = c;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (found != nil) return found;

    BmCosmoScratch *sc = [[BmCosmoScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = [dev newSharedEvent];
    sc.doneSig = 0ull;
    if (sc.doneEvent == nil ||
        ![sc ensureSharedSlot:SH_STAT device:dev bytes:CS_STAT_SH_BYTES]) {
        return nil;
    }
    return sc;
}
- (void)recycle:(BmCosmoScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < CS_POOL_KEEP) {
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

typedef enum cs_hop_id {
    HOP_FLRW = 0,
    HOP_TRANSIT,
    HOP_LENSING,
    HOP_PK_CL,
    HOP_STELLAR,
    HOP_COUNT
} cs_hop_id;

#define CS_CAL_SLOTS 16u

typedef struct cs_hetero_track {
    uint64_t key;
    uint32_t calls;
    double frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
} cs_hetero_track;

struct bm_gpu_cosmo {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    cs_gpu_cache *cache;
    BmCosmoScratchPool *pool;
    bm_cosmo_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    cs_hetero_track cal[HOP_COUNT][CS_CAL_SLOTS];
    uint32_t cal_rr[HOP_COUNT];
};

static pthread_mutex_t g_cosmo_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static cs_gpu_cache *lazy_cache_build(bm_gpu_cosmo *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    cs_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_cosmo_build_lock);
    if (c->cache == NULL) {
        cs_gpu_cache *built = get_cs_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    cs_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_cosmo_build_lock);
    return out;
}

static cs_gpu_cache *lazy_cache_get(const bm_gpu_cosmo *ctx_in)
{
    return lazy_cache_build((bm_gpu_cosmo *)ctx_in, NULL, 0u);
}

static uint64_t cs_shape_key(uint32_t op, uint64_t a, uint64_t b, uint64_t c,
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

static cs_hetero_track *hetero_find_locked(bm_gpu_cosmo *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    cs_hetero_track *tbl = ctx->cal[op];
    for (uint32_t i = 0u; i < CS_CAL_SLOTS; i++) {
        if (tbl[i].key == key) return &tbl[i];
    }
    for (uint32_t i = 0u; i < CS_CAL_SLOTS; i++) {
        if (tbl[i].key == 0ull) {
            memset(&tbl[i], 0, sizeof tbl[i]);
            tbl[i].key = key;
            tbl[i].frac = init_frac;
            return &tbl[i];
        }
    }
    uint32_t idx = ctx->cal_rr[op]++ & (CS_CAL_SLOTS - 1u);
    memset(&tbl[idx], 0, sizeof tbl[idx]);
    tbl[idx].key = key;
    tbl[idx].frac = init_frac;
    return &tbl[idx];
}

// Balanced Dual-Engine HETERO Calibration:
// At c == 3, run calibrated split when 0.20 < tr->frac < 0.72 && cpu_strong;
// only solo-probe GPU when tr->frac >= 0.72 || !cpu_strong, avoiding premature
// GPU-alone lock-in on balanced GPU + 10-core CPU shapes while preserving 64-call
// periodic recalibration from both f <= 0.0 and f >= 1.0!
static double hetero_choose_frac(bm_gpu_cosmo *ctx, uint32_t op, uint64_t key,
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
    cs_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    int cpu_strong = (tr->gpu_rate > 0.0 && tr->cpu_rate >= 0.35 * tr->gpu_rate);
    if (c == 0u || c == 1u) {
        *is_probe_out = 0;
        f = init_frac;
    } else if (c == 2u) {
        if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0 &&
            tr->cpu_alone_ns <= 0.0 && cpu_strong) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == 3u) {
        if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0 &&
            tr->cpu_alone_ns > 0.0) {
            *is_probe_out = 0;
            f = tr->frac;
        } else if (tr->frac >= 0.72 || !cpu_strong) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac > 0.0 && tr->frac <= 0.20) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == 4u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if (c == 5u) {
        if (tr->gpu_alone_ns <= 0.0 && tr->frac > 0.0 && tr->frac < 1.0 &&
            (tr->frac >= 0.72 || !cpu_strong)) {
            *is_probe_out = 2;
            f = 1.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == CS_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (CS_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (tr->split_wall_ns <= 0.0) {
            f = (f <= 0.0) ? 1.0 : (cpu_strong ? 0.0 : 1.0);
        } else if (f <= 0.0) {
            f = CS_HETERO_MIN_FRAC;
        } else if (f >= 1.0) {
            double pf = init_frac;
            if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
                pf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
            }
            if (pf < 0.85) pf = 0.85;
            if (pf > CS_HETERO_MAX_FRAC) pf = CS_HETERO_MAX_FRAC;
            f = pf;
        }
    } else if ((c & (CS_HETERO_WINDOW - 1u)) == CS_HETERO_ALONE_TICK) {
        if (tr->split_wall_ns > 0.0) {
            if (f >= 0.72 || (!cpu_strong && f >= 0.40)) {
                *is_probe_out = 2;
                f = 1.0;
            } else if (f > 0.0 && f <= 0.20 && cpu_strong) {
                *is_probe_out = 2;
                f = 0.0;
            }
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_cosmo *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    cs_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            if (tr->gpu_rate <= 0.0 ||
                r > tr->gpu_rate * CS_HETERO_SNAP_RATIO ||
                tr->gpu_rate > r * CS_HETERO_SNAP_RATIO) {
                tr->gpu_rate = r;
            } else {
                tr->gpu_rate = (1.0 - CS_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               CS_HETERO_RATE_ALPHA * r;
            }
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - CS_HETERO_HYSTERESIS)) {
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
                               : (1.0 - CS_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     CS_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - CS_HETERO_HYSTERESIS)) {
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
    if (g_items > 0u && g_ns > 0.0) {
        double gr = (double)g_items / g_ns;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * 1.15) {
            tr->gpu_rate = gr;
        } else if (tr->gpu_rate > gr * CS_HETERO_SNAP_RATIO &&
                   tr->calls > 5u) {
            tr->gpu_rate = gr;
        } else {
            double a = (gr < tr->gpu_rate) ? 0.25 : CS_HETERO_RATE_ALPHA;
            tr->gpu_rate = (1.0 - a) * tr->gpu_rate + a * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * CS_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * CS_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - CS_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           CS_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (tr->calls <= 5u && nf < 0.82 * init_frac) {
            nf = 0.82 * init_frac;
        }
        if (nf < CS_HETERO_MIN_FRAC) nf = CS_HETERO_MIN_FRAC;
        if (nf > CS_HETERO_MAX_FRAC) nf = CS_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - CS_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - CS_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= CS_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static bm_status wait_cb_spin(id<MTLCommandBuffer> cb, BmCosmoScratch *sc,
                              uint64_t sig, uint64_t t_submit,
                              double *gpu_ns_out, int exact_gpu_ts)
{
    int early = (sc.doneEvent.signaledValue >= sig);
    uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > CS_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    uint64_t t_done = bm_cpu_now_ns();
    if (gpu_ns_out != NULL) {
        if (exact_gpu_ts || early) {
            [cb waitUntilCompleted];
            double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
            *gpu_ns_out = (g1 > g0 && g0 > 0.0) ? ((g1 - g0) * 1e9) : 0.0;
        } else if (cb.status == MTLCommandBufferStatusCompleted &&
                   cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
            *gpu_ns_out = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
        } else if (t_submit != 0ull) {
            *gpu_ns_out = (double)(t_done - t_submit);
        } else {
            *gpu_ns_out = 0.0;
        }
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Lifecycle: Create / Free / Set Split
// ---------------------------------------------------------------------------

bm_status bm_gpu_cosmo_create(void *device, void *queue, bm_cosmo_mode mode,
                              bm_gpu_cosmo **out, char *message,
                              size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_cosmo_create");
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
    BmCosmoScratchPool *pool = [[BmCosmoScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory allocating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_cosmo *ctx = (bm_gpu_cosmo *)calloc(1u, sizeof(bm_gpu_cosmo));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating bm_gpu_cosmo");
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
    if (mode != BM_COSMO_CPU && mode != BM_COSMO_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_cosmo_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_cosmo_free(bm_gpu_cosmo *ctx)
{
    if (ctx == NULL) return;
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    pthread_mutex_destroy(&ctx->cal_lock);
    free(ctx);
}

bm_status bm_gpu_cosmo_set_split(bm_gpu_cosmo *ctx, float gpu_frac)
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

static bm_status validate_flrw_bufs(
    bm_gpu_cosmo *ctx, bm_cosmo_buf models_in, bm_cosmo_buf z_grid_in,
    bm_cosmo_buf dist_out, bm_cosmo_buf growth_rate_out, bm_cosmo_buf summary,
    const bm_cosmo_flrw_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_cosmo_flrw_params_check(params);
    if (st != BM_OK) return st;
    const size_t nm = params->n_models, nz = params->n_z;
    const size_t b_m = nm * 6u * sizeof(float);
    const size_t b_z = nz * sizeof(float);
    const size_t b_d = nm * nz * 8u * sizeof(float);
    const size_t b_g = nm * nz * sizeof(float);
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models_in.buf;
    id<MTLBuffer> bz = (__bridge id<MTLBuffer>)z_grid_in.buf;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)dist_out.buf;
    id<MTLBuffer> bg = (__bridge id<MTLBuffer>)growth_rate_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bm, models_in.off, b_m) ||
        !check_range(ctx->dev, bz, z_grid_in.off, b_z) ||
        !check_range(ctx->dev, bd, dist_out.off, b_d) ||
        (bg != nil && !check_range(ctx->dev, bg, growth_rate_out.off, b_g)) ||
        (bs != nil && !check_range(ctx->dev, bs, summary.off, CS_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cs_mtl_range ins[2] = {{bm, models_in.off, b_m}, {bz, z_grid_in.off, b_z}};
    const cs_mtl_range outs[3] = {
        {bd, dist_out.off, b_d},
        {bg, growth_rate_out.off, bg != nil ? b_g : 0u},
        {bs, summary.off, bs != nil ? CS_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bm) || is_private_buf(bz) ||
                        is_private_buf(bd) || is_private_buf(bg) ||
                        is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_transit_bufs(
    bm_gpu_cosmo *ctx, bm_cosmo_buf models_in, bm_cosmo_buf times_in,
    bm_cosmo_buf obs_flux_in, bm_cosmo_buf obs_sigma_in, bm_cosmo_buf flux_out,
    bm_cosmo_buf rv_out, bm_cosmo_buf chi2_out, bm_cosmo_buf summary,
    const bm_cosmo_transit_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_cosmo_transit_params_check(params);
    if (st != BM_OK) return st;
    const size_t nm = params->n_models, nt = params->n_times;
    const size_t b_m = nm * 12u * sizeof(float);
    const size_t b_t = nt * sizeof(float);
    const size_t b_f = nm * nt * sizeof(float);
    const size_t b_c = nm * sizeof(float);
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models_in.buf;
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)times_in.buf;
    id<MTLBuffer> bof = (__bridge id<MTLBuffer>)obs_flux_in.buf;
    id<MTLBuffer> bos = (__bridge id<MTLBuffer>)obs_sigma_in.buf;
    id<MTLBuffer> bf = (__bridge id<MTLBuffer>)flux_out.buf;
    id<MTLBuffer> br = (__bridge id<MTLBuffer>)rv_out.buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)chi2_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bm, models_in.off, b_m) ||
        !check_range(ctx->dev, bt, times_in.off, b_t) ||
        !check_range(ctx->dev, bf, flux_out.off, b_f) ||
        (br != nil && !check_range(ctx->dev, br, rv_out.off, b_f)) ||
        (bc != nil && (!check_range(ctx->dev, bc, chi2_out.off, b_c) ||
                       !check_range(ctx->dev, bof, obs_flux_in.off, b_t) ||
                       !check_range(ctx->dev, bos, obs_sigma_in.off, b_t))) ||
        (bs != nil && !check_range(ctx->dev, bs, summary.off, CS_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cs_mtl_range ins[4] = {
        {bm, models_in.off, b_m},
        {bt, times_in.off, b_t},
        {bof, obs_flux_in.off, bc != nil ? b_t : 0u},
        {bos, obs_sigma_in.off, bc != nil ? b_t : 0u},
    };
    const cs_mtl_range outs[4] = {
        {bf, flux_out.off, b_f},
        {br, rv_out.off, br != nil ? b_f : 0u},
        {bc, chi2_out.off, bc != nil ? b_c : 0u},
        {bs, summary.off, bs != nil ? CS_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bm) || is_private_buf(bt) ||
                        (bc != nil && (is_private_buf(bof) || is_private_buf(bos))) ||
                        is_private_buf(bf) || is_private_buf(br) ||
                        is_private_buf(bc) || is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_pm3d_bufs(
    bm_gpu_cosmo *ctx, bm_cosmo_buf pos_mass_in, bm_cosmo_buf vel_in,
    bm_cosmo_buf pos_mass_out, bm_cosmo_buf vel_out, bm_cosmo_buf rho_out,
    bm_cosmo_buf phi_out, bm_cosmo_buf summary,
    const bm_cosmo_pm3d_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_cosmo_pm3d_params_check(params);
    if (st != BM_OK) return st;
    const size_t np = params->n_particles;
    const size_t n3 = (size_t)params->grid_n * params->grid_n * params->grid_n;
    const size_t b_p = np * 4u * sizeof(float);
    const size_t b_v = np * 3u * sizeof(float);
    const size_t b_g = n3 * sizeof(float);
    id<MTLBuffer> bpi = (__bridge id<MTLBuffer>)pos_mass_in.buf;
    id<MTLBuffer> bvi = (__bridge id<MTLBuffer>)vel_in.buf;
    id<MTLBuffer> bpo = (__bridge id<MTLBuffer>)pos_mass_out.buf;
    id<MTLBuffer> bvo = (__bridge id<MTLBuffer>)vel_out.buf;
    id<MTLBuffer> brh = (__bridge id<MTLBuffer>)rho_out.buf;
    id<MTLBuffer> bph = (__bridge id<MTLBuffer>)phi_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bpi, pos_mass_in.off, b_p) ||
        !check_range(ctx->dev, bvi, vel_in.off, b_v) ||
        !check_range(ctx->dev, bpo, pos_mass_out.off, b_p) ||
        !check_range(ctx->dev, bvo, vel_out.off, b_v) ||
        (brh != nil && !check_range(ctx->dev, brh, rho_out.off, b_g)) ||
        (bph != nil && !check_range(ctx->dev, bph, phi_out.off, b_g)) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, CS_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cs_mtl_range ins[2] = {{bpi, pos_mass_in.off, b_p}, {bvi, vel_in.off, b_v}};
    const cs_mtl_range outs[5] = {
        {bpo, pos_mass_out.off, b_p},
        {bvo, vel_out.off, b_v},
        {brh, rho_out.off, brh != nil ? b_g : 0u},
        {bph, phi_out.off, bph != nil ? b_g : 0u},
        {bsm, summary.off, bsm != nil ? CS_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bpi) || is_private_buf(bvi) ||
                        is_private_buf(bpo) || is_private_buf(bvo) ||
                        is_private_buf(brh) || is_private_buf(bph) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_lensing_bufs(
    bm_gpu_cosmo *ctx, bm_cosmo_buf theta_in, bm_cosmo_buf lenses_in,
    bm_cosmo_buf alpha_out, bm_cosmo_buf lensing_out, bm_cosmo_buf det_a_out,
    bm_cosmo_buf summary, const bm_cosmo_lensing_params *params,
    int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_cosmo_lensing_params_check(params);
    if (st != BM_OK) return st;
    const size_t np = params->n_pixels, nl = params->n_lenses;
    const size_t b_t = np * 2u * sizeof(float);
    const size_t b_l = nl * 8u * sizeof(float);
    const size_t b_o = np * 4u * sizeof(float);
    const size_t b_d = np * sizeof(float);
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)theta_in.buf;
    id<MTLBuffer> bl = (__bridge id<MTLBuffer>)lenses_in.buf;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)alpha_out.buf;
    id<MTLBuffer> bo = (__bridge id<MTLBuffer>)lensing_out.buf;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)det_a_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bt, theta_in.off, b_t) ||
        !check_range(ctx->dev, bl, lenses_in.off, b_l) ||
        !check_range(ctx->dev, ba, alpha_out.off, b_t) ||
        !check_range(ctx->dev, bo, lensing_out.off, b_o) ||
        (bd != nil && !check_range(ctx->dev, bd, det_a_out.off, b_d)) ||
        (bs != nil && !check_range(ctx->dev, bs, summary.off, CS_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cs_mtl_range ins[2] = {{bt, theta_in.off, b_t}, {bl, lenses_in.off, b_l}};
    const cs_mtl_range outs[4] = {
        {ba, alpha_out.off, b_t},
        {bo, lensing_out.off, b_o},
        {bd, det_a_out.off, bd != nil ? b_d : 0u},
        {bs, summary.off, bs != nil ? CS_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bt) || is_private_buf(bl) ||
                        is_private_buf(ba) || is_private_buf(bo) ||
                        is_private_buf(bd) || is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_pk_cl_bufs(
    bm_gpu_cosmo *ctx, bm_cosmo_buf models_in, bm_cosmo_buf k_grid_in,
    bm_cosmo_buf ell_grid_in, bm_cosmo_buf z_chi_in, bm_cosmo_buf w_kern_in,
    bm_cosmo_buf r_grid_in, bm_cosmo_buf pk_out, bm_cosmo_buf tk_out,
    bm_cosmo_buf cl_out, bm_cosmo_buf xi_out, bm_cosmo_buf summary,
    const bm_cosmo_pk_cl_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_cosmo_pk_cl_params_check(params);
    if (st != BM_OK) return st;
    const size_t nm = params->n_models, nk = params->n_k;
    const size_t nell = params->n_ell, nb = params->n_bins;
    const size_t nzl = params->n_z_limber, nr = params->n_r;
    const size_t npairs = (nb * (nb + 1u)) / 2u;
    const size_t b_m = nm * 8u * sizeof(float);
    const size_t b_k = nk * sizeof(float);
    const size_t b_el = nell * sizeof(float);
    const size_t b_zc = nzl * sizeof(float);
    const size_t b_wk = nb * nzl * sizeof(float);
    const size_t b_rg = nr * sizeof(float);
    const size_t b_pk = nm * nk * sizeof(float);
    const size_t b_cl = nm * npairs * nell * sizeof(float);
    const size_t b_xi = nm * 2u * nr * sizeof(float);
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models_in.buf;
    id<MTLBuffer> bk = (__bridge id<MTLBuffer>)k_grid_in.buf;
    id<MTLBuffer> bel = (__bridge id<MTLBuffer>)ell_grid_in.buf;
    id<MTLBuffer> bzc = (__bridge id<MTLBuffer>)z_chi_in.buf;
    id<MTLBuffer> bwk = (__bridge id<MTLBuffer>)w_kern_in.buf;
    id<MTLBuffer> brg = (__bridge id<MTLBuffer>)r_grid_in.buf;
    id<MTLBuffer> bpk = (__bridge id<MTLBuffer>)pk_out.buf;
    id<MTLBuffer> btk = (__bridge id<MTLBuffer>)tk_out.buf;
    id<MTLBuffer> bcl = (__bridge id<MTLBuffer>)cl_out.buf;
    id<MTLBuffer> bxi = (__bridge id<MTLBuffer>)xi_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bm, models_in.off, b_m) ||
        !check_range(ctx->dev, bk, k_grid_in.off, b_k) ||
        !check_range(ctx->dev, bpk, pk_out.off, b_pk) ||
        (btk != nil && !check_range(ctx->dev, btk, tk_out.off, b_pk)) ||
        (bcl != nil && (nell == 0u || nb == 0u || nzl < 2u ||
                        !check_range(ctx->dev, bel, ell_grid_in.off, b_el) ||
                        !check_range(ctx->dev, bzc, z_chi_in.off, b_zc) ||
                        !check_range(ctx->dev, bwk, w_kern_in.off, b_wk) ||
                        !check_range(ctx->dev, bcl, cl_out.off, b_cl))) ||
        (bxi != nil && (nr == 0u ||
                        !check_range(ctx->dev, brg, r_grid_in.off, b_rg) ||
                        !check_range(ctx->dev, bxi, xi_out.off, b_xi))) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, CS_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cs_mtl_range ins[6] = {
        {bm, models_in.off, b_m},
        {bk, k_grid_in.off, b_k},
        {bel, ell_grid_in.off, bcl != nil ? b_el : 0u},
        {bzc, z_chi_in.off, bcl != nil ? b_zc : 0u},
        {bwk, w_kern_in.off, bcl != nil ? b_wk : 0u},
        {brg, r_grid_in.off, bxi != nil ? b_rg : 0u},
    };
    const cs_mtl_range outs[5] = {
        {bpk, pk_out.off, b_pk},
        {btk, tk_out.off, btk != nil ? b_pk : 0u},
        {bcl, cl_out.off, bcl != nil ? b_cl : 0u},
        {bxi, xi_out.off, bxi != nil ? b_xi : 0u},
        {bsm, summary.off, bsm != nil ? CS_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bm) || is_private_buf(bk) ||
                        (bcl != nil && (is_private_buf(bel) || is_private_buf(bzc) || is_private_buf(bwk))) ||
                        (bxi != nil && is_private_buf(brg)) ||
                        is_private_buf(bpk) || is_private_buf(btk) ||
                        is_private_buf(bcl) || is_private_buf(bxi) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status validate_stellar_bufs(
    bm_gpu_cosmo *ctx, bm_cosmo_buf models_in, bm_cosmo_buf mu_grid_in,
    bm_cosmo_buf struct_out, bm_cosmo_buf profile_out,
    bm_cosmo_buf intensity_out, bm_cosmo_buf summary,
    const bm_cosmo_stellar_params *params, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_cosmo_stellar_params_check(params);
    if (st != BM_OK) return st;
    const size_t nm = params->n_models;
    const size_t b_m = nm * 8u * sizeof(float);
    const size_t b_mu = (size_t)params->n_mu * sizeof(float);
    const size_t b_pr = nm * ((size_t)params->n_steps + 1u) * sizeof(float);
    const size_t b_in = nm * params->n_mu * sizeof(float);
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models_in.buf;
    id<MTLBuffer> bmu = (__bridge id<MTLBuffer>)mu_grid_in.buf;
    id<MTLBuffer> bst = (__bridge id<MTLBuffer>)struct_out.buf;
    id<MTLBuffer> bpr = (__bridge id<MTLBuffer>)profile_out.buf;
    id<MTLBuffer> bin = (__bridge id<MTLBuffer>)intensity_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(ctx->dev, bm, models_in.off, b_m) ||
        !check_range(ctx->dev, bst, struct_out.off, b_m) ||
        (bpr != nil && !check_range(ctx->dev, bpr, profile_out.off, b_pr)) ||
        (bin != nil && (params->n_mu == 0u ||
                        !check_range(ctx->dev, bmu, mu_grid_in.off, b_mu) ||
                        !check_range(ctx->dev, bin, intensity_out.off, b_in))) ||
        (bsm != nil && !check_range(ctx->dev, bsm, summary.off, CS_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const cs_mtl_range ins[2] = {
        {bm, models_in.off, b_m},
        {bmu, mu_grid_in.off, bin != nil ? b_mu : 0u},
    };
    const cs_mtl_range outs[4] = {
        {bst, struct_out.off, b_m},
        {bpr, profile_out.off, bpr != nil ? b_pr : 0u},
        {bin, intensity_out.off, bin != nil ? b_in : 0u},
        {bsm, summary.off, bsm != nil ? CS_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bm) || (bin != nil && is_private_buf(bmu)) ||
                        is_private_buf(bst) || is_private_buf(bpr) ||
                        is_private_buf(bin) || is_private_buf(bsm);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoders (Zero-Wait, Pre-Allocated Before Encoder Open)
// ---------------------------------------------------------------------------

static void encode_init_stat(id<MTLComputeCommandEncoder> enc,
                             cs_gpu_cache *cache, BmCosmoScratch *sc)
{
    [enc setComputePipelineState:cache->pso[KP_INIT_STAT]];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:0u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void encode_reduce_stats(id<MTLComputeCommandEncoder> enc,
                                cs_gpu_cache *cache, id<MTLBuffer> arr,
                                size_t off, uint32_t count, BmCosmoScratch *sc)
{
    uint32_t n_tg = div_up(count, 256u * 8u);
    if (n_tg < 1u) n_tg = 1u;
    if (n_tg > CS_RED_MAX_TG) n_tg = CS_RED_MAX_TG;
    CsRedP rp = {count, n_tg, 0u, 0u};
    [enc setComputePipelineState:cache->pso[KP_REDUCE_STATS]];
    [enc setBuffer:arr offset:off atIndex:0u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:1u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:256u atIndex:2u];
    [enc setBytes:&rp length:sizeof rp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:cache->pso[KP_REDUCE_MERGE]];
    [enc setBuffer:sc->_sh[SH_STAT] offset:256u atIndex:0u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:1u];
    [enc setBytes:&rp length:sizeof rp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
}

static void encode_write_summary(id<MTLComputeCommandEncoder> enc,
                                 cs_gpu_cache *cache, BmCosmoScratch *sc,
                                 bm_cosmo_buf summary, const CsSumP *sp)
{
    id<MTLBuffer> bsum = (__bridge id<MTLBuffer>)summary.buf;
    [enc setComputePipelineState:cache->pso[KP_WRITE_SUMMARY]];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:0u];
    [enc setBuffer:bsum offset:summary.off atIndex:1u];
    [enc setBytes:sp length:sizeof *sp atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static bm_status encode_flrw_range(
    bm_gpu_cosmo *ctx, id<MTLCommandBuffer> mcb, BmCosmoScratch *sc,
    bm_cosmo_buf models_in, bm_cosmo_buf z_grid_in, bm_cosmo_buf dist_out,
    bm_cosmo_buf growth_rate_out, bm_cosmo_buf summary,
    const bm_cosmo_flrw_params *params, uint32_t m0, uint32_t m1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const size_t b_hdr = 48u + (2u * (size_t)params->n_z + 1u) * sizeof(uint32_t);
    if (![sc ensurePrivSlot:PV_A device:ctx->dev
                      bytes:(size_t)params->n_z * sizeof(float)] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:b_hdr] ||
        ![sc ensurePrivSlot:PV_C device:ctx->dev
                      bytes:(size_t)CS_FLRW_MAX_GL * 8u * sizeof(float)] ||
        ![sc ensurePrivSlot:PV_D device:ctx->dev
                      bytes:(size_t)CS_FLRW_MAX_RK * 12u * sizeof(float)]) {
        return BM_ERR_MEMORY;
    }
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    cs_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models_in.buf;
    id<MTLBuffer> bz = (__bridge id<MTLBuffer>)z_grid_in.buf;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)dist_out.buf;
    id<MTLBuffer> bg = growth_rate_out.buf != NULL
                           ? (__bridge id<MTLBuffer>)growth_rate_out.buf
                           : cache->dummy_buf;
    size_t og = growth_rate_out.buf != NULL ? growth_rate_out.off : 0u;

    uint32_t flrw_mask = (growth_rate_out.buf != NULL ? 1u : 0u) |
                         (((dist_out.off & 15u) == 0u) ? 2u : 0u);
    CsFlrwP kp = {
        params->n_models, params->n_z, m0, m1,
        flrw_mask, want_stats ? 1u : 0u, 0u, 0u,
    };

    encode_init_stat(enc, cache, sc);

    uint32_t n_val = (m1 - m0) * 6u;
    if (params->n_z > n_val) n_val = params->n_z;
    uint32_t val_tg = div_up(n_val, 256u);
    if (val_tg > 256u) val_tg = 256u;
    [enc setComputePipelineState:cache->pso[KP_FLRW_VAL]];
    [enc setBuffer:bm offset:models_in.off atIndex:0u];
    [enc setBuffer:bz offset:z_grid_in.off atIndex:1u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
    [enc setBytes:&kp length:sizeof kp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(val_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:cache->pso[KP_FLRW_PREP]];
    [enc setBuffer:bz offset:z_grid_in.off atIndex:0u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:2u];
    [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:3u];
    [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5u];
    [enc setBytes:&kp length:sizeof kp atIndex:6u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t eval_tg = div_up(m1 - m0, 64u);
    [enc setComputePipelineState:cache->pso[KP_FLRW_EVAL]];
    [enc setBuffer:bm offset:models_in.off atIndex:0u];
    [enc setBuffer:bz offset:z_grid_in.off atIndex:1u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:2u];
    [enc setBuffer:bd offset:dist_out.off atIndex:3u];
    [enc setBuffer:bg offset:og atIndex:4u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5u];
    [enc setBytes:&kp length:sizeof kp atIndex:6u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:7u];
    [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:8u];
    [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:9u];
    [enc dispatchThreadgroups:MTLSizeMake(eval_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    if (want_stats) {
        size_t slice_off = dist_out.off + (size_t)m0 * params->n_z * 8u * sizeof(float);
        uint32_t cnt = (m1 - m0) * params->n_z * 8u;
        encode_reduce_stats(enc, cache, bd, slice_off, cnt, sc);
    }
    if (summary.buf != NULL) {
        CsSumP sp = {params->n_z, (m1 - m0) * params->n_z,
                     (m1 - m0) * params->n_z, 1u, 0u, 0u, 0u, 0u, 0.0f, 0u,
                     0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_transit_range(
    bm_gpu_cosmo *ctx, id<MTLCommandBuffer> mcb, BmCosmoScratch *sc,
    bm_cosmo_buf models_in, bm_cosmo_buf times_in, bm_cosmo_buf obs_flux_in,
    bm_cosmo_buf obs_sigma_in, bm_cosmo_buf flux_out, bm_cosmo_buf rv_out,
    bm_cosmo_buf chi2_out, bm_cosmo_buf summary,
    const bm_cosmo_transit_params *params, uint32_t m0, uint32_t m1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    cs_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models_in.buf;
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)times_in.buf;
    id<MTLBuffer> bof = chi2_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)obs_flux_in.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bos = chi2_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)obs_sigma_in.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bf = (__bridge id<MTLBuffer>)flux_out.buf;
    id<MTLBuffer> br = rv_out.buf != NULL ? (__bridge id<MTLBuffer>)rv_out.buf
                                          : cache->dummy_buf;
    id<MTLBuffer> bc = chi2_out.buf != NULL
                           ? (__bridge id<MTLBuffer>)chi2_out.buf
                           : cache->dummy_buf;
    size_t oof = chi2_out.buf != NULL ? obs_flux_in.off : 0u;
    size_t oos = chi2_out.buf != NULL ? obs_sigma_in.off : 0u;
    size_t orv = rv_out.buf != NULL ? rv_out.off : 0u;
    size_t oc2 = chi2_out.buf != NULL ? chi2_out.off : 0u;

    uint32_t mask = (rv_out.buf != NULL ? 1u : 0u) |
                    (chi2_out.buf != NULL ? 2u : 0u);
    CsTransitP kp = {params->n_models, params->n_times, m0, m1, mask,
                     want_stats ? 1u : 0u, 0u, 0u};

    encode_init_stat(enc, cache, sc);

    uint32_t n_val = (m1 - m0) * 12u;
    if (params->n_times > n_val) n_val = params->n_times;
    uint32_t val_tg = div_up(n_val, 256u);
    if (val_tg > 256u) val_tg = 256u;
    [enc setComputePipelineState:cache->pso[KP_TRANSIT_VAL]];
    [enc setBuffer:bm offset:models_in.off atIndex:0u];
    [enc setBuffer:bt offset:times_in.off atIndex:1u];
    [enc setBuffer:bof offset:oof atIndex:2u];
    [enc setBuffer:bos offset:oos atIndex:3u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:4u];
    [enc setBytes:&kp length:sizeof kp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(val_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 8 simdgroups (256 threads) per TG -> 8 models per TG
    uint32_t eval_tg = div_up(m1 - m0, 8u);
    [enc setComputePipelineState:cache->pso[KP_TRANSIT_EVAL]];
    [enc setBuffer:bm offset:models_in.off atIndex:0u];
    [enc setBuffer:bt offset:times_in.off atIndex:1u];
    [enc setBuffer:bof offset:oof atIndex:2u];
    [enc setBuffer:bos offset:oos atIndex:3u];
    [enc setBuffer:bf offset:flux_out.off atIndex:4u];
    [enc setBuffer:br offset:orv atIndex:5u];
    [enc setBuffer:bc offset:oc2 atIndex:6u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
    [enc setBytes:&kp length:sizeof kp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(eval_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_stats) {
        size_t slice_off = flux_out.off + (size_t)m0 * params->n_times * sizeof(float);
        uint32_t cnt = (m1 - m0) * params->n_times;
        encode_reduce_stats(enc, cache, bf, slice_off, cnt, sc);
    }
    if (summary.buf != NULL) {
        CsSumP sp = {params->n_times, (m1 - m0) * params->n_times,
                     chi2_out.buf != NULL ? (m1 - m0) : 1u, 1u,
                     0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_pm3d_internal(
    bm_gpu_cosmo *ctx, id<MTLCommandBuffer> mcb, BmCosmoScratch *sc,
    bm_cosmo_buf pos_mass_in, bm_cosmo_buf vel_in, bm_cosmo_buf pos_mass_out,
    bm_cosmo_buf vel_out, bm_cosmo_buf rho_out, bm_cosmo_buf phi_out,
    bm_cosmo_buf summary, const bm_cosmo_pm3d_params *params, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n = params->grid_n;
    const uint32_t nh = (n >> 1u) + 1u;
    const uint32_t np = params->n_particles;
    const uint32_t ns = params->n_steps;
    const size_t n3 = (size_t)n * n * n;
    const size_t b_rho = n3 * sizeof(float);
    const size_t b_spec = (size_t)n * n * nh * 2u * sizeof(float);
    const size_t b_f4 = n3 * 4u * sizeof(float);

    if (![sc ensureSharedSlot:SH_K1D device:ctx->dev bytes:128u * sizeof(float)] ||
        ![sc ensurePrivSlot:PV_A device:ctx->dev bytes:b_rho] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:b_spec] ||
        ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:b_f4]) {
        return BM_ERR_MEMORY;
    }

    float kick_stack[257], drift_stack[256];
    float *kick_w = kick_stack, *drift_w = drift_stack;
    if (ns > 256u) {
        kick_w = (float *)malloc((size_t)(ns + 1u) * sizeof(float));
        drift_w = (float *)malloc((size_t)ns * sizeof(float));
        if (kick_w == NULL || drift_w == NULL) {
            free(kick_w);
            free(drift_w);
            return BM_ERR_MEMORY;
        }
    }
    bm_cosmo_pm3d_kdk_schedule(params, kick_w, drift_w);

    double dx_d = (double)params->box_size / (double)n;
    double inv_dx2 = 1.0 / (dx_d * dx_d);
    float *k1d = (float *)sc->_sh[SH_K1D].contents;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t km = (k <= (n >> 1u)) ? k : (n - k);
        double s = sin(CS_PI * (double)km / (double)n);
        double s2 = s * s;
        if (params->fd_order == 2u) {
            k1d[k] = (float)(4.0 * s2 * inv_dx2);
        } else {
            k1d[k] = (float)((4.0 * s2 + (4.0 / 3.0) * s2 * s2) * inv_dx2);
        }
    }

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) {
        if (ns > 256u) { free(kick_w); free(drift_w); }
        return BM_ERR_METAL;
    }

    cs_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bpi = (__bridge id<MTLBuffer>)pos_mass_in.buf;
    id<MTLBuffer> bvi = (__bridge id<MTLBuffer>)vel_in.buf;
    id<MTLBuffer> bpo = (__bridge id<MTLBuffer>)pos_mass_out.buf;
    id<MTLBuffer> bvo = (__bridge id<MTLBuffer>)vel_out.buf;
    id<MTLBuffer> brho = rho_out.buf != NULL ? (__bridge id<MTLBuffer>)rho_out.buf : nil;
    id<MTLBuffer> bphi = phi_out.buf != NULL ? (__bridge id<MTLBuffer>)phi_out.buf : nil;

    const uint32_t M = n >> 1u;
    const uint32_t t_x = M < 32u ? M : 32u;
    const uint32_t R_x = (256u / t_x) > 16u ? 16u : (256u / t_x);
    const uint32_t T_x = t_x * R_x;
    const size_t sm_x = (size_t)R_x * M * 2u * sizeof(float);

    const uint32_t t_yz = n < 32u ? n : 32u;
    const uint32_t R_yz = (256u / t_yz) > 16u ? 16u : (256u / t_yz);
    const uint32_t T_yz = t_yz * R_yz;
    const size_t sm_yz = (size_t)R_yz * n * 2u * sizeof(float);

    const size_t off_tw_m = (size_t)cs_tw_c2c_off(M) * 2u * sizeof(float);
    const size_t off_tw_n = (size_t)cs_tw_c2c_off(n) * 2u * sizeof(float);
    const size_t off_tw_h = (size_t)cs_tw_half_off(n) * 2u * sizeof(float);

    CsPm3dP kp;
    memset(&kp, 0, sizeof kp);
    kp.grid_n = n;
    kp.nh = nh;
    kp.n_particles = np;
    kp.n_steps = ns;
    kp.fd_order = params->fd_order;
    kp.want_stats = want_stats ? 1u : 0u;
    kp.box_size = params->box_size;
    kp.inv_dx = (float)(1.0 / dx_d);
    kp.inv_cell_vol = (float)(1.0 / (dx_d * dx_d * dx_d));
    kp.inv_n3 = 1.0f / (float)n3;
    kp.phi_scale = (float)((1.5 * (double)params->omega_m * (double)params->h0 *
                            (double)params->h0) / (double)params->a_end);
    kp.vol_box = (float)((double)params->box_size * (double)params->box_size *
                         (double)params->box_size);

    encode_init_stat(enc, cache, sc);

    uint32_t val_tg = div_up(np, 256u);
    if (val_tg > 512u) val_tg = 512u;
    [enc setComputePipelineState:cache->pso[KP_PM3D_VAL_INIT]];
    [enc setBuffer:bpi offset:pos_mass_in.off atIndex:0u];
    [enc setBuffer:bvi offset:vel_in.off atIndex:1u];
    [enc setBuffer:bpo offset:pos_mass_out.off atIndex:2u];
    [enc setBuffer:bvo offset:vel_out.off atIndex:3u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:4u];
    [enc setBytes:&kp length:sizeof kp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(val_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:cache->pso[KP_PM3D_CHECK_MASS]];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:0u];
    [enc setBytes:&kp length:sizeof kp atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    uint32_t clr_tg = div_up((uint32_t)n3, 256u);
    if (clr_tg > 1024u) clr_tg = 1024u;
    uint32_t part_tg = div_up(np, 256u);

    for (uint32_t s = 0u; s <= ns; s++) {
        // 1. Clear density grid + CIC deposition
        [enc setComputePipelineState:cache->pso[KP_PM3D_CLEAR_RHO]];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:1u];
        [enc setBytes:&kp length:sizeof kp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(clr_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->pso[KP_PM3D_CIC_DEP]];
        [enc setBuffer:bpo offset:pos_mass_out.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&kp length:sizeof kp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(part_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (s == ns && brho != nil) {
            kp.mode = 0u;
            [enc setComputePipelineState:cache->pso[KP_PM3D_COPY_SCALE]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:brho offset:rho_out.off atIndex:1u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
            [enc setBytes:&kp length:sizeof kp atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(clr_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        // 2. 3D R2C/C2R FFT Gravitational Poisson Solve
        kp.rows_per_tg = R_x;
        kp.mode = 0u;
        [enc setComputePipelineState:cache->pso[KP_PM3D_R2C_X]];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
        [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:1u];
        [enc setBuffer:cache->tw_c2c_buf offset:off_tw_m atIndex:2u];
        [enc setBuffer:cache->tw_half_buf offset:off_tw_h atIndex:3u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:4u];
        [enc setBytes:&kp length:sizeof kp atIndex:5u];
        [enc setThreadgroupMemoryLength:sm_x atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n * n, R_x), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(T_x, 1u, 1u)];

        kp.rows_per_tg = R_yz;
        kp.mode = 0u;
        [enc setComputePipelineState:cache->pso[KP_PM3D_FFT_Y]];
        [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
        [enc setBuffer:cache->tw_c2c_buf offset:off_tw_n atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&kp length:sizeof kp atIndex:3u];
        [enc setThreadgroupMemoryLength:sm_yz atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nh, R_yz), n, 1u)
            threadsPerThreadgroup:MTLSizeMake(T_yz, 1u, 1u)];

        [enc setComputePipelineState:cache->pso[KP_PM3D_FFT_Z_POIS]];
        [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
        [enc setBuffer:sc->_sh[SH_K1D] offset:0u atIndex:1u];
        [enc setBuffer:cache->tw_c2c_buf offset:off_tw_n atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&kp length:sizeof kp atIndex:4u];
        [enc setThreadgroupMemoryLength:sm_yz atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n * nh, R_yz), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(T_yz, 1u, 1u)];

        kp.mode = 1u;
        [enc setComputePipelineState:cache->pso[KP_PM3D_FFT_Y]];
        [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
        [enc setBuffer:cache->tw_c2c_buf offset:off_tw_n atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&kp length:sizeof kp atIndex:3u];
        [enc setThreadgroupMemoryLength:sm_yz atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nh, R_yz), n, 1u)
            threadsPerThreadgroup:MTLSizeMake(T_yz, 1u, 1u)];

        kp.rows_per_tg = R_x;
        kp.mode = 0u;
        [enc setComputePipelineState:cache->pso[KP_PM3D_C2R_X]];
        [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
        [enc setBuffer:cache->tw_c2c_buf offset:off_tw_m atIndex:2u];
        [enc setBuffer:cache->tw_half_buf offset:off_tw_h atIndex:3u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:4u];
        [enc setBytes:&kp length:sizeof kp atIndex:5u];
        [enc setThreadgroupMemoryLength:sm_x atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n * n, R_x), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(T_x, 1u, 1u)];

        if (s == ns && bphi != nil) {
            kp.mode = 1u;
            [enc setComputePipelineState:cache->pso[KP_PM3D_COPY_SCALE]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:bphi offset:phi_out.off atIndex:1u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
            [enc setBytes:&kp length:sizeof kp atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(clr_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        // 3. 2nd/4th-Order FD Force Grid
        [enc setComputePipelineState:cache->pso[KP_PM3D_GRAD_FD]];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
        [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&kp length:sizeof kp atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(n, n, n)
            threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];

        // 4. Symplectic KDK Kick (+ Drift if s < ns)
        kp.kick_w = kick_w[s];
        kp.drift_w = (s < ns) ? drift_w[s] : 0.0f;
        kp.mode = (s < ns) ? 1u : 0u;
        [enc setComputePipelineState:cache->pso[KP_PM3D_KICK_DRIFT]];
        [enc setBuffer:bpo offset:pos_mass_out.off atIndex:0u];
        [enc setBuffer:bvo offset:vel_out.off atIndex:1u];
        [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&kp length:sizeof kp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(part_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats) {
        encode_reduce_stats(enc, cache, bvo, vel_out.off, np * 3u, sc);
    }
    if (summary.buf != NULL) {
        CsSumP sp = {ns, 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    if (ns > 256u) { free(kick_w); free(drift_w); }
    return BM_OK;
}

static bm_status encode_lensing_range(
    bm_gpu_cosmo *ctx, id<MTLCommandBuffer> mcb, BmCosmoScratch *sc,
    bm_cosmo_buf theta_in, bm_cosmo_buf lenses_in, bm_cosmo_buf alpha_out,
    bm_cosmo_buf lensing_out, bm_cosmo_buf det_a_out, bm_cosmo_buf summary,
    const bm_cosmo_lensing_params *params, uint32_t p0, uint32_t p1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (![sc ensurePrivSlot:PV_A device:ctx->dev
                      bytes:(size_t)params->n_lenses * sizeof(CsLensPreHost)]) {
        return BM_ERR_MEMORY;
    }
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    cs_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)theta_in.buf;
    id<MTLBuffer> bl = (__bridge id<MTLBuffer>)lenses_in.buf;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)alpha_out.buf;
    id<MTLBuffer> bo = (__bridge id<MTLBuffer>)lensing_out.buf;
    id<MTLBuffer> bd = det_a_out.buf != NULL
                           ? (__bridge id<MTLBuffer>)det_a_out.buf
                           : cache->dummy_buf;
    size_t od = det_a_out.buf != NULL ? det_a_out.off : 0u;

    CsLensP kp = {
        params->n_pixels, params->n_lenses, p0, p1,
        det_a_out.buf != NULL ? 1u : 0u, want_stats ? 1u : 0u, 0u, 0u,
        params->gamma_ext1, params->gamma_ext2, params->kappa_ext,
        params->eps_reg, params->crit_thresh, 0.0f, 0.0f, 0.0f,
    };

    encode_init_stat(enc, cache, sc);

    uint32_t n_val = (p1 - p0) * 2u;
    if (params->n_lenses > n_val) n_val = params->n_lenses;
    uint32_t val_tg = div_up(n_val, 256u);
    if (val_tg > 512u) val_tg = 512u;
    [enc setComputePipelineState:cache->pso[KP_LENS_PREP]];
    [enc setBuffer:bl offset:lenses_in.off atIndex:0u];
    [enc setBuffer:bt offset:theta_in.off atIndex:1u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
    [enc setBytes:&kp length:sizeof kp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(val_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t eval_tg = div_up(p1 - p0, 256u);
    [enc setComputePipelineState:cache->pso[KP_LENS_EVAL]];
    [enc setBuffer:bt offset:theta_in.off atIndex:0u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
    [enc setBuffer:ba offset:alpha_out.off atIndex:2u];
    [enc setBuffer:bo offset:lensing_out.off atIndex:3u];
    [enc setBuffer:bd offset:od atIndex:4u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5u];
    [enc setBytes:&kp length:sizeof kp atIndex:6u];
    [enc dispatchThreadgroups:MTLSizeMake(eval_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_stats) {
        size_t slice_off = lensing_out.off + (size_t)p0 * 4u * sizeof(float);
        encode_reduce_stats(enc, cache, bo, slice_off, (p1 - p0) * 4u, sc);
    }
    if (summary.buf != NULL) {
        CsSumP sp = {params->n_lenses, p1 - p0, p1 - p0, 1u,
                     0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_pk_cl_range(
    bm_gpu_cosmo *ctx, id<MTLCommandBuffer> mcb, BmCosmoScratch *sc,
    bm_cosmo_buf models_in, bm_cosmo_buf k_grid_in, bm_cosmo_buf ell_grid_in,
    bm_cosmo_buf z_chi_in, bm_cosmo_buf w_kern_in, bm_cosmo_buf r_grid_in,
    bm_cosmo_buf pk_out, bm_cosmo_buf tk_out, bm_cosmo_buf cl_out,
    bm_cosmo_buf xi_out, bm_cosmo_buf summary,
    const bm_cosmo_pk_cl_params *params, uint32_t m0, uint32_t m1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nk = params->n_k, nzl = params->n_z_limber, nr = params->n_r;
    const uint32_t nb = params->n_bins;
    const uint32_t npairs = (nb * (nb + 1u)) / 2u;
    const size_t b_aux = ((size_t)3u * nk + nzl + 16u) * sizeof(float);
    const size_t b_lpk = cl_out.buf != NULL
                             ? ((size_t)(m1 - m0) * nk * sizeof(float))
                             : 64u;
    const size_t b_bes = xi_out.buf != NULL ? ((size_t)nr * nk * sizeof(float)) : 64u;

    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:b_aux] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:b_lpk] ||
        ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:b_bes] ||
        ![sc ensurePrivSlot:PV_D device:ctx->dev bytes:b_bes]) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    cs_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models_in.buf;
    id<MTLBuffer> bk = (__bridge id<MTLBuffer>)k_grid_in.buf;
    id<MTLBuffer> bel = cl_out.buf != NULL ? (__bridge id<MTLBuffer>)ell_grid_in.buf : cache->dummy_buf;
    id<MTLBuffer> bzc = cl_out.buf != NULL ? (__bridge id<MTLBuffer>)z_chi_in.buf : cache->dummy_buf;
    id<MTLBuffer> bwk = cl_out.buf != NULL ? (__bridge id<MTLBuffer>)w_kern_in.buf : cache->dummy_buf;
    id<MTLBuffer> brg = xi_out.buf != NULL ? (__bridge id<MTLBuffer>)r_grid_in.buf : cache->dummy_buf;
    id<MTLBuffer> bpk = (__bridge id<MTLBuffer>)pk_out.buf;
    id<MTLBuffer> btk = tk_out.buf != NULL ? (__bridge id<MTLBuffer>)tk_out.buf : cache->dummy_buf;
    id<MTLBuffer> bcl = cl_out.buf != NULL ? (__bridge id<MTLBuffer>)cl_out.buf : cache->dummy_buf;
    id<MTLBuffer> bxi = xi_out.buf != NULL ? (__bridge id<MTLBuffer>)xi_out.buf : cache->dummy_buf;

    size_t oel = cl_out.buf != NULL ? ell_grid_in.off : 0u;
    size_t ozc = cl_out.buf != NULL ? z_chi_in.off : 0u;
    size_t owk = cl_out.buf != NULL ? w_kern_in.off : 0u;
    size_t org = xi_out.buf != NULL ? r_grid_in.off : 0u;
    size_t otk = tk_out.buf != NULL ? tk_out.off : 0u;
    size_t ocl = cl_out.buf != NULL ? cl_out.off : 0u;
    size_t oxi = xi_out.buf != NULL ? xi_out.off : 0u;

    uint32_t mask = (tk_out.buf != NULL ? 1u : 0u) |
                    (cl_out.buf != NULL ? 2u : 0u) |
                    (xi_out.buf != NULL ? 4u : 0u);
    CsPkClP kp = {
        params->n_models, nk, params->n_ell, nb, npairs, nzl, nr, m0,
        m1, mask, want_stats ? 1u : 0u, 0u,
        params->r8_mpc_h, params->damping_alpha, 0.0f, 0.0f,
    };

    encode_init_stat(enc, cache, sc);

    uint32_t n_val = (m1 - m0) * 8u;
    if (nk > n_val) n_val = nk;
    uint32_t val_tg = div_up(n_val, 256u);
    if (val_tg > 256u) val_tg = 256u;
    [enc setComputePipelineState:cache->pso[KP_PK_PREP]];
    [enc setBuffer:bm offset:models_in.off atIndex:0u];
    [enc setBuffer:bk offset:k_grid_in.off atIndex:1u];
    [enc setBuffer:bel offset:oel atIndex:2u];
    [enc setBuffer:bzc offset:ozc atIndex:3u];
    [enc setBuffer:bwk offset:owk atIndex:4u];
    [enc setBuffer:brg offset:org atIndex:5u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:6u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
    [enc setBytes:&kp length:sizeof kp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(val_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 8 simdgroups (256 threads) per TG -> 8 models per TG
    uint32_t eh_tg = div_up(m1 - m0, 8u);
    [enc setComputePipelineState:cache->pso[KP_PK_EH_CL]];
    [enc setBuffer:bm offset:models_in.off atIndex:0u];
    [enc setBuffer:bk offset:k_grid_in.off atIndex:1u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:2u];
    [enc setBuffer:bel offset:oel atIndex:3u];
    [enc setBuffer:bzc offset:ozc atIndex:4u];
    [enc setBuffer:bwk offset:owk atIndex:5u];
    [enc setBuffer:bpk offset:pk_out.off atIndex:6u];
    [enc setBuffer:btk offset:otk atIndex:7u];
    [enc setBuffer:bcl offset:ocl atIndex:8u];
    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:9u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:10u];
    [enc setBytes:&kp length:sizeof kp atIndex:11u];
    [enc dispatchThreadgroups:MTLSizeMake(eh_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (xi_out.buf != NULL) {
        [enc setComputePipelineState:cache->pso[KP_PK_BESSEL_MAT]];
        [enc setBuffer:bk offset:k_grid_in.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
        [enc setBuffer:brg offset:org atIndex:2u];
        [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:3u];
        [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5u];
        [enc setBytes:&kp length:sizeof kp atIndex:6u];
        [enc dispatchThreads:MTLSizeMake(nk, nr, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:cache->pso[KP_PK_XI_GEMM]];
        [enc setBuffer:bpk offset:pk_out.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:1u];
        [enc setBuffer:sc->_pv[PV_D] offset:0u atIndex:2u];
        [enc setBuffer:bxi offset:oxi atIndex:3u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:4u];
        [enc setBytes:&kp length:sizeof kp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nr, 16u), div_up(m1 - m0, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    if (want_stats) {
        size_t slice_off = pk_out.off + (size_t)m0 * nk * sizeof(float);
        encode_reduce_stats(enc, cache, bpk, slice_off, (m1 - m0) * nk, sc);
    }
    if (summary.buf != NULL) {
        CsSumP sp = {nk, (m1 - m0) * nk, m1 - m0, 1u,
                     0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_stellar_range(
    bm_gpu_cosmo *ctx, id<MTLCommandBuffer> mcb, BmCosmoScratch *sc,
    bm_cosmo_buf models_in, bm_cosmo_buf mu_grid_in, bm_cosmo_buf struct_out,
    bm_cosmo_buf profile_out, bm_cosmo_buf intensity_out, bm_cosmo_buf summary,
    const bm_cosmo_stellar_params *params, uint32_t m0, uint32_t m1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    cs_gpu_cache *cache = lazy_cache_get(ctx);
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models_in.buf;
    id<MTLBuffer> bmu = intensity_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)mu_grid_in.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bst = (__bridge id<MTLBuffer>)struct_out.buf;
    id<MTLBuffer> bpr = profile_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)profile_out.buf
                            : cache->dummy_buf;
    id<MTLBuffer> bin = intensity_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)intensity_out.buf
                            : cache->dummy_buf;
    size_t omu = intensity_out.buf != NULL ? mu_grid_in.off : 0u;
    size_t opr = profile_out.buf != NULL ? profile_out.off : 0u;
    size_t oin = intensity_out.buf != NULL ? intensity_out.off : 0u;

    uint32_t mask = (profile_out.buf != NULL ? 1u : 0u) |
                    (intensity_out.buf != NULL ? 2u : 0u);
    CsStellarP kp = {
        params->n_models, params->n_steps, params->n_mu, params->n_tau,
        m0, m1, mask, want_stats ? 1u : 0u,
        params->tau_max, 0.0f, 0.0f, 0.0f,
    };

    encode_init_stat(enc, cache, sc);

    uint32_t n_val = (m1 - m0) * 8u;
    if (params->n_mu > n_val) n_val = params->n_mu;
    uint32_t val_tg = div_up(n_val, 256u);
    if (val_tg > 256u) val_tg = 256u;
    [enc setComputePipelineState:cache->pso[KP_STELLAR_VAL]];
    [enc setBuffer:bm offset:models_in.off atIndex:0u];
    [enc setBuffer:bmu offset:omu atIndex:1u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
    [enc setBytes:&kp length:sizeof kp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(val_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t eval_tg = div_up(m1 - m0, 256u);
    [enc setComputePipelineState:cache->pso[KP_STELLAR_EVAL]];
    [enc setBuffer:bm offset:models_in.off atIndex:0u];
    [enc setBuffer:bst offset:struct_out.off atIndex:1u];
    [enc setBuffer:bpr offset:opr atIndex:2u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
    [enc setBytes:&kp length:sizeof kp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(eval_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (intensity_out.buf != NULL) {
        uint32_t atmo_tg = div_up(m1 - m0, 8u);
        [enc setComputePipelineState:cache->pso[KP_STELLAR_ATMO]];
        [enc setBuffer:bm offset:models_in.off atIndex:0u];
        [enc setBuffer:bmu offset:omu atIndex:1u];
        [enc setBuffer:bin offset:oin atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&kp length:sizeof kp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(atmo_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats) {
        size_t slice_off = struct_out.off + (size_t)m0 * 8u * sizeof(float);
        encode_reduce_stats(enc, cache, bst, slice_off, (m1 - m0) * 8u, sc);
    }
    if (summary.buf != NULL) {
        CsSumP sp = {params->n_steps, m1 - m0, m1 - m0, 1u,
                     0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        encode_write_summary(enc, cache, sc, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (All 6 Pillars)
// ---------------------------------------------------------------------------

bm_status bm_gpu_cosmo_flrw_f32_encode(bm_gpu_cosmo *ctx, void *cb,
                                       bm_cosmo_buf models_in,
                                       bm_cosmo_buf z_grid_in,
                                       bm_cosmo_buf dist_out,
                                       bm_cosmo_buf growth_rate_out,
                                       bm_cosmo_buf summary,
                                       const bm_cosmo_flrw_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_flrw_bufs(ctx, models_in, z_grid_in, dist_out,
                                      growth_rate_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_flrw_range(ctx, mcb, sc, models_in, z_grid_in, dist_out,
                           growth_rate_out, summary, params, 0u,
                           params->n_models, summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_cosmo_transit_f32_encode(
    bm_gpu_cosmo *ctx, void *cb, bm_cosmo_buf models_in, bm_cosmo_buf times_in,
    bm_cosmo_buf obs_flux_in, bm_cosmo_buf obs_sigma_in, bm_cosmo_buf flux_out,
    bm_cosmo_buf rv_out, bm_cosmo_buf chi2_out, bm_cosmo_buf summary,
    const bm_cosmo_transit_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_transit_bufs(
        ctx, models_in, times_in, obs_flux_in, obs_sigma_in, flux_out, rv_out,
        chi2_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_transit_range(ctx, mcb, sc, models_in, times_in, obs_flux_in,
                              obs_sigma_in, flux_out, rv_out, chi2_out, summary,
                              params, 0u, params->n_models,
                              summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_cosmo_pm3d_f32_encode(bm_gpu_cosmo *ctx, void *cb,
                                       bm_cosmo_buf pos_mass_in,
                                       bm_cosmo_buf vel_in,
                                       bm_cosmo_buf pos_mass_out,
                                       bm_cosmo_buf vel_out,
                                       bm_cosmo_buf rho_out,
                                       bm_cosmo_buf phi_out,
                                       bm_cosmo_buf summary,
                                       const bm_cosmo_pm3d_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_pm3d_bufs(ctx, pos_mass_in, vel_in, pos_mass_out,
                                      vel_out, rho_out, phi_out, summary,
                                      params, NULL);
    if (st != BM_OK) return st;
    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_pm3d_internal(ctx, mcb, sc, pos_mass_in, vel_in, pos_mass_out,
                              vel_out, rho_out, phi_out, summary, params,
                              summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_cosmo_lensing_f32_encode(
    bm_gpu_cosmo *ctx, void *cb, bm_cosmo_buf theta_in, bm_cosmo_buf lenses_in,
    bm_cosmo_buf alpha_out, bm_cosmo_buf lensing_out, bm_cosmo_buf det_a_out,
    bm_cosmo_buf summary, const bm_cosmo_lensing_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_lensing_bufs(ctx, theta_in, lenses_in, alpha_out,
                                         lensing_out, det_a_out, summary,
                                         params, NULL);
    if (st != BM_OK) return st;
    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_lensing_range(ctx, mcb, sc, theta_in, lenses_in, alpha_out,
                              lensing_out, det_a_out, summary, params, 0u,
                              params->n_pixels, summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_cosmo_pk_cl_f32_encode(
    bm_gpu_cosmo *ctx, void *cb, bm_cosmo_buf models_in, bm_cosmo_buf k_grid_in,
    bm_cosmo_buf ell_grid_in, bm_cosmo_buf z_chi_in, bm_cosmo_buf w_kern_in,
    bm_cosmo_buf r_grid_in, bm_cosmo_buf pk_out, bm_cosmo_buf tk_out,
    bm_cosmo_buf cl_out, bm_cosmo_buf xi_out, bm_cosmo_buf summary,
    const bm_cosmo_pk_cl_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_pk_cl_bufs(
        ctx, models_in, k_grid_in, ell_grid_in, z_chi_in, w_kern_in, r_grid_in,
        pk_out, tk_out, cl_out, xi_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_pk_cl_range(ctx, mcb, sc, models_in, k_grid_in, ell_grid_in,
                            z_chi_in, w_kern_in, r_grid_in, pk_out, tk_out,
                            cl_out, xi_out, summary, params, 0u,
                            params->n_models, summary.buf != NULL);
    if (st == BM_OK) {
        uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_cosmo_stellar_f32_encode(
    bm_gpu_cosmo *ctx, void *cb, bm_cosmo_buf models_in,
    bm_cosmo_buf mu_grid_in, bm_cosmo_buf struct_out, bm_cosmo_buf profile_out,
    bm_cosmo_buf intensity_out, bm_cosmo_buf summary,
    const bm_cosmo_stellar_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_stellar_bufs(ctx, models_in, mu_grid_in, struct_out,
                                         profile_out, intensity_out, summary,
                                         params, NULL);
    if (st != BM_OK) return st;
    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_stellar_range(ctx, mcb, sc, models_in, mu_grid_in, struct_out,
                              profile_out, intensity_out, summary, params, 0u,
                              params->n_models, summary.buf != NULL);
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

bm_status bm_gpu_cosmo_flrw_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf models_in,
                                bm_cosmo_buf z_grid_in, bm_cosmo_buf dist_out,
                                bm_cosmo_buf growth_rate_out,
                                const bm_cosmo_flrw_params *params,
                                bm_cosmo_info *info)
{
    int any_priv = 0;
    bm_cosmo_buf no_sum = {NULL, 0u};
    bm_status st = validate_flrw_bufs(ctx, models_in, z_grid_in, dist_out,
                                      growth_rate_out, no_sum, params,
                                      &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_COSMO_CPU || ctx->mode == BM_COSMO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t nm = params->n_models, nz = params->n_z;
    bm_cosmo_mode eff = ctx->mode;
    if (eff == BM_COSMO_AUTO) {
        if (any_priv) eff = BM_COSMO_GPU;
        else if ((uint64_t)nm * nz < 32768ull) eff = BM_COSMO_CPU;
        else eff = BM_COSMO_HETERO;
    }

    if (eff == BM_COSMO_CPU) {
        return bm_cpu_cosmo_flrw_f32(
            shared_f32_ro(models_in), shared_f32_ro(z_grid_in),
            shared_f32_rw(dist_out), shared_f32_rw(growth_rate_out), params,
            info);
    }

    const uint64_t flrw_work = (uint64_t)nm * (uint64_t)nz;
    const double init_frac =
        (flrw_work <= 262144ull) ? 0.0 : ((flrw_work >= 1048576ull) ? 0.65 : 0.45);
    const uint64_t skey = cs_shape_key(HOP_FLRW, nm, nz,
                                       growth_rate_out.buf != NULL ? 1u : 0u, 0u);
    int is_probe = 0, has_ov = 0;
    uint32_t split = nm;
    if (eff == BM_COSMO_HETERO) {
        double frac = hetero_choose_frac(ctx, HOP_FLRW, skey, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_cosmo_flrw_f32(
                shared_f32_ro(models_in), shared_f32_ro(z_grid_in),
                shared_f32_rw(dist_out), shared_f32_rw(growth_rate_out), params,
                info);
            double wall = (double)(bm_cpu_now_ns() - t0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_FLRW, skey, 0u, nm, 0.0, wall, wall,
                              init_frac);
            }
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = nm;
        } else {
            const cs_out_stride outs[2] = {
                {dist_out, (uint64_t)nz * 8u * sizeof(float)},
                {growth_rate_out, (uint64_t)nz * sizeof(float)},
            };
            split = choose_aligned_split_multi(nm, frac, outs, 2u);
            if (split == 0u) split = nm;
        }
    }

    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_COSMO_HETERO && is_probe != 0) || want_stats;
    uint64_t t_wall0 = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_flrw_range(ctx, cb, sc, models_in, z_grid_in, dist_out,
                           growth_rate_out, no_sum, params, 0u, split,
                           want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint32_t c_op = 0u, c_cl = 0u;
    double c_ns = 0.0;
    if (split < nm) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_cosmo_cpu_flrw_range(
            shared_f32_ro(models_in), shared_f32_ro(z_grid_in),
            shared_f32_rw(dist_out), shared_f32_rw(growth_rate_out), params,
            split, nm, want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL, want_stats ? &c_op : NULL,
            want_stats ? &c_cl : NULL);
        if (need_time) c_ns = (double)(bm_cpu_now_ns() - tc0);
    }

    double g_ns = 0.0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_wall0, need_time ? &g_ns : NULL,
                                  want_stats);
    double wall_ns = need_time ? (double)(bm_cpu_now_ns() - t_wall0) : 0.0;

    CsStatHost sh;
    memcpy(&sh, sc->_sh[SH_STAT].contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_COSMO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_FLRW, skey, split, nm - split, g_ns, c_ns,
                      wall_ns, init_frac);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = nm - split;
        info->iterations = nz;
        info->counts[0] = sh.counts[0] + c_op;
        info->counts[1] = sh.counts[1] + c_cl;
        double denom = (double)nm * (double)nz;
        info->total_value = ((double)sh.total + c_tot) / denom;
        info->aux_value = ((double)sh.aux + c_aux) / denom;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)nm * nz * 8u);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_cosmo_transit_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf models_in,
                                   bm_cosmo_buf times_in,
                                   bm_cosmo_buf obs_flux_in,
                                   bm_cosmo_buf obs_sigma_in,
                                   bm_cosmo_buf flux_out, bm_cosmo_buf rv_out,
                                   bm_cosmo_buf chi2_out,
                                   const bm_cosmo_transit_params *params,
                                   bm_cosmo_info *info)
{
    int any_priv = 0;
    bm_cosmo_buf no_sum = {NULL, 0u};
    bm_status st = validate_transit_bufs(
        ctx, models_in, times_in, obs_flux_in, obs_sigma_in, flux_out, rv_out,
        chi2_out, no_sum, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_COSMO_CPU || ctx->mode == BM_COSMO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t nm = params->n_models, nt = params->n_times;
    bm_cosmo_mode eff = ctx->mode;
    if (eff == BM_COSMO_AUTO) {
        if (any_priv) eff = BM_COSMO_GPU;
        else if ((uint64_t)nm * nt < 32768ull) eff = BM_COSMO_CPU;
        else eff = BM_COSMO_HETERO;
    }

    if (eff == BM_COSMO_CPU) {
        return bm_cpu_cosmo_transit_f32(
            shared_f32_ro(models_in), shared_f32_ro(times_in),
            chi2_out.buf != NULL ? shared_f32_ro(obs_flux_in) : NULL,
            chi2_out.buf != NULL ? shared_f32_ro(obs_sigma_in) : NULL,
            shared_f32_rw(flux_out), shared_f32_rw(rv_out),
            shared_f32_rw(chi2_out), params, info);
    }

    const double init_frac = 0.86;
    const uint64_t skey = cs_shape_key(
        HOP_TRANSIT, nm, nt,
        (rv_out.buf != NULL ? 1u : 0u) | (chi2_out.buf != NULL ? 2u : 0u), 0u);
    int is_probe = 0, has_ov = 0;
    uint32_t split = nm;
    if (eff == BM_COSMO_HETERO) {
        double frac = hetero_choose_frac(ctx, HOP_TRANSIT, skey, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_cosmo_transit_f32(
                shared_f32_ro(models_in), shared_f32_ro(times_in),
                chi2_out.buf != NULL ? shared_f32_ro(obs_flux_in) : NULL,
                chi2_out.buf != NULL ? shared_f32_ro(obs_sigma_in) : NULL,
                shared_f32_rw(flux_out), shared_f32_rw(rv_out),
                shared_f32_rw(chi2_out), params, info);
            double wall = (double)(bm_cpu_now_ns() - t0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_TRANSIT, skey, 0u, nm, 0.0, wall, wall,
                              init_frac);
            }
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = nm;
        } else {
            const cs_out_stride outs[3] = {
                {flux_out, (uint64_t)nt * sizeof(float)},
                {rv_out, (uint64_t)nt * sizeof(float)},
                {chi2_out, sizeof(float)},
            };
            split = choose_aligned_split_multi(nm, frac, outs, 3u);
            if (split == 0u) split = nm;
        }
    }

    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_COSMO_HETERO && is_probe != 0) || want_stats;
    uint64_t t_wall0 = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_transit_range(ctx, cb, sc, models_in, times_in, obs_flux_in,
                              obs_sigma_in, flux_out, rv_out, chi2_out, no_sum,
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
    uint32_t c_intr = 0u;
    double c_ns = 0.0;
    if (split < nm) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_cosmo_cpu_transit_range(
            shared_f32_ro(models_in), shared_f32_ro(times_in),
            chi2_out.buf != NULL ? shared_f32_ro(obs_flux_in) : NULL,
            chi2_out.buf != NULL ? shared_f32_ro(obs_sigma_in) : NULL,
            shared_f32_rw(flux_out), shared_f32_rw(rv_out),
            shared_f32_rw(chi2_out), params, split, nm,
            want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL, want_stats ? &c_intr : NULL);
        if (need_time) c_ns = (double)(bm_cpu_now_ns() - tc0);
    }

    double g_ns = 0.0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_wall0, need_time ? &g_ns : NULL,
                                  want_stats);
    double wall_ns = need_time ? (double)(bm_cpu_now_ns() - t_wall0) : 0.0;

    CsStatHost sh;
    memcpy(&sh, sc->_sh[SH_STAT].contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_COSMO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_TRANSIT, skey, split, nm - split, g_ns, c_ns,
                      wall_ns, init_frac);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = nm - split;
        info->iterations = nt;
        info->counts[0] = sh.counts[0] + c_intr;
        double denom = (double)nm * (double)nt;
        info->total_value = ((double)sh.total + c_tot) / denom;
        info->aux_value = chi2_out.buf != NULL
                              ? (((double)sh.aux + c_aux) / (double)nm)
                              : 0.0;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)nm * nt);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_cosmo_pm3d_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf pos_mass_in,
                                bm_cosmo_buf vel_in, bm_cosmo_buf pos_mass_out,
                                bm_cosmo_buf vel_out, bm_cosmo_buf rho_out,
                                bm_cosmo_buf phi_out,
                                const bm_cosmo_pm3d_params *params,
                                bm_cosmo_info *info)
{
    int any_priv = 0;
    bm_cosmo_buf no_sum = {NULL, 0u};
    bm_status st = validate_pm3d_bufs(ctx, pos_mass_in, vel_in, pos_mass_out,
                                      vel_out, rho_out, phi_out, no_sum,
                                      params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_COSMO_CPU || ctx->mode == BM_COSMO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    if (ctx->mode == BM_COSMO_CPU) {
        return bm_cpu_cosmo_pm3d_f32(
            shared_f32_ro(pos_mass_in), shared_f32_ro(vel_in),
            shared_f32_rw(pos_mass_out), shared_f32_rw(vel_out),
            shared_f32_rw(rho_out), shared_f32_rw(phi_out), params, info);
    }

    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    st = encode_pm3d_internal(ctx, cb, sc, pos_mass_in, vel_in, pos_mass_out,
                              vel_out, rho_out, phi_out, no_sum, params,
                              want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    double g_ns = 0.0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, 0ull, want_stats ? &g_ns : NULL,
                                  want_stats);

    CsStatHost sh;
    memcpy(&sh, sc->_sh[SH_STAT].contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    if (g_st != BM_OK) return g_st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = params->n_particles;
        info->iterations = params->n_steps;
        info->counts[0] = params->grid_n;
        info->total_value = (double)sh.total;
        info->aux_value = (double)sh.aux;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, 0.0, 0.0,
                                         (size_t)params->n_particles * 3u);
        info->output_peak = (double)sh.peak;
        info->gpu_ns = g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_cosmo_lensing_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf theta_in,
                                   bm_cosmo_buf lenses_in,
                                   bm_cosmo_buf alpha_out,
                                   bm_cosmo_buf lensing_out,
                                   bm_cosmo_buf det_a_out,
                                   const bm_cosmo_lensing_params *params,
                                   bm_cosmo_info *info)
{
    int any_priv = 0;
    bm_cosmo_buf no_sum = {NULL, 0u};
    bm_status st = validate_lensing_bufs(ctx, theta_in, lenses_in, alpha_out,
                                         lensing_out, det_a_out, no_sum,
                                         params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_COSMO_CPU || ctx->mode == BM_COSMO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t np = params->n_pixels, nl = params->n_lenses;
    bm_cosmo_mode eff = ctx->mode;
    if (eff == BM_COSMO_AUTO) {
        if (any_priv) eff = BM_COSMO_GPU;
        else if ((uint64_t)np * nl < 65536ull) eff = BM_COSMO_CPU;
        else eff = BM_COSMO_HETERO;
    }

    if (eff == BM_COSMO_CPU) {
        return bm_cpu_cosmo_lensing_f32(
            shared_f32_ro(theta_in), shared_f32_ro(lenses_in),
            shared_f32_rw(alpha_out), shared_f32_rw(lensing_out),
            shared_f32_rw(det_a_out), params, info);
    }

    const double init_frac = 0.90;
    const uint64_t skey = cs_shape_key(HOP_LENSING, np, nl,
                                       det_a_out.buf != NULL ? 1u : 0u, 0u);
    int is_probe = 0, has_ov = 0;
    uint32_t split = np;
    if (eff == BM_COSMO_HETERO) {
        double frac = hetero_choose_frac(ctx, HOP_LENSING, skey, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_cosmo_lensing_f32(
                shared_f32_ro(theta_in), shared_f32_ro(lenses_in),
                shared_f32_rw(alpha_out), shared_f32_rw(lensing_out),
                shared_f32_rw(det_a_out), params, info);
            double wall = (double)(bm_cpu_now_ns() - t0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_LENSING, skey, 0u, np, 0.0, wall, wall,
                              init_frac);
            }
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = np;
        } else {
            const cs_out_stride outs[3] = {
                {alpha_out, 2u * sizeof(float)},
                {lensing_out, 4u * sizeof(float)},
                {det_a_out, sizeof(float)},
            };
            split = choose_aligned_split_multi(np, frac, outs, 3u);
            if (split == 0u) split = np;
        }
    }

    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_COSMO_HETERO && is_probe != 0) || want_stats;
    uint64_t t_wall0 = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_lensing_range(ctx, cb, sc, theta_in, lenses_in, alpha_out,
                              lensing_out, det_a_out, no_sum, params, 0u,
                              split, want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint32_t c_cr = 0u;
    double c_ns = 0.0;
    if (split < np) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_cosmo_cpu_lensing_range(
            shared_f32_ro(theta_in), shared_f32_ro(lenses_in),
            shared_f32_rw(alpha_out), shared_f32_rw(lensing_out),
            shared_f32_rw(det_a_out), params, split, np,
            want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL, want_stats ? &c_cr : NULL);
        if (need_time) c_ns = (double)(bm_cpu_now_ns() - tc0);
    }

    double g_ns = 0.0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_wall0, need_time ? &g_ns : NULL,
                                  want_stats);
    double wall_ns = need_time ? (double)(bm_cpu_now_ns() - t_wall0) : 0.0;

    CsStatHost sh;
    memcpy(&sh, sc->_sh[SH_STAT].contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_COSMO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_LENSING, skey, split, np - split, g_ns, c_ns,
                      wall_ns, init_frac);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = np - split;
        info->iterations = nl;
        info->counts[0] = sh.counts[0] + c_cr;
        info->total_value = ((double)sh.total + c_tot) / (double)np;
        info->aux_value = ((double)sh.aux + c_aux) / (double)np;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)np * 4u);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_cosmo_pk_cl_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf models_in,
                                 bm_cosmo_buf k_grid_in,
                                 bm_cosmo_buf ell_grid_in,
                                 bm_cosmo_buf z_chi_in, bm_cosmo_buf w_kern_in,
                                 bm_cosmo_buf r_grid_in, bm_cosmo_buf pk_out,
                                 bm_cosmo_buf tk_out, bm_cosmo_buf cl_out,
                                 bm_cosmo_buf xi_out,
                                 const bm_cosmo_pk_cl_params *params,
                                 bm_cosmo_info *info)
{
    int any_priv = 0;
    bm_cosmo_buf no_sum = {NULL, 0u};
    bm_status st = validate_pk_cl_bufs(
        ctx, models_in, k_grid_in, ell_grid_in, z_chi_in, w_kern_in, r_grid_in,
        pk_out, tk_out, cl_out, xi_out, no_sum, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_COSMO_CPU || ctx->mode == BM_COSMO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t nm = params->n_models, nk = params->n_k;
    const uint32_t npairs = (params->n_bins * (params->n_bins + 1u)) / 2u;
    bm_cosmo_mode eff = ctx->mode;
    if (eff == BM_COSMO_AUTO) {
        if (any_priv) eff = BM_COSMO_GPU;
        else if ((uint64_t)nm * nk < 32768ull) eff = BM_COSMO_CPU;
        else eff = BM_COSMO_HETERO;
    }

    if (eff == BM_COSMO_CPU) {
        return bm_cpu_cosmo_pk_cl_f32(
            shared_f32_ro(models_in), shared_f32_ro(k_grid_in),
            cl_out.buf != NULL ? shared_f32_ro(ell_grid_in) : NULL,
            cl_out.buf != NULL ? shared_f32_ro(z_chi_in) : NULL,
            cl_out.buf != NULL ? shared_f32_ro(w_kern_in) : NULL,
            xi_out.buf != NULL ? shared_f32_ro(r_grid_in) : NULL,
            shared_f32_rw(pk_out), shared_f32_rw(tk_out), shared_f32_rw(cl_out),
            shared_f32_rw(xi_out), params, info);
    }

    const double init_frac = 0.86;
    const uint64_t skey = cs_shape_key(
        HOP_PK_CL, nm, nk, ((uint64_t)params->n_ell << 16) | params->n_r,
        (tk_out.buf != NULL ? 1u : 0u) | (cl_out.buf != NULL ? 2u : 0u) |
            (xi_out.buf != NULL ? 4u : 0u));
    int is_probe = 0, has_ov = 0;
    uint32_t split = nm;
    if (eff == BM_COSMO_HETERO) {
        double frac = hetero_choose_frac(ctx, HOP_PK_CL, skey, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_cosmo_pk_cl_f32(
                shared_f32_ro(models_in), shared_f32_ro(k_grid_in),
                cl_out.buf != NULL ? shared_f32_ro(ell_grid_in) : NULL,
                cl_out.buf != NULL ? shared_f32_ro(z_chi_in) : NULL,
                cl_out.buf != NULL ? shared_f32_ro(w_kern_in) : NULL,
                xi_out.buf != NULL ? shared_f32_ro(r_grid_in) : NULL,
                shared_f32_rw(pk_out), shared_f32_rw(tk_out),
                shared_f32_rw(cl_out), shared_f32_rw(xi_out), params, info);
            double wall = (double)(bm_cpu_now_ns() - t0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_PK_CL, skey, 0u, nm, 0.0, wall, wall,
                              init_frac);
            }
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = nm;
        } else {
            const cs_out_stride outs[4] = {
                {pk_out, (uint64_t)nk * sizeof(float)},
                {tk_out, (uint64_t)nk * sizeof(float)},
                {cl_out, (uint64_t)npairs * params->n_ell * sizeof(float)},
                {xi_out, (uint64_t)2u * params->n_r * sizeof(float)},
            };
            split = choose_aligned_split_multi(nm, frac, outs, 4u);
            if (split == 0u) split = nm;
        }
    }

    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_COSMO_HETERO && is_probe != 0) || want_stats;
    uint64_t t_wall0 = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_pk_cl_range(ctx, cb, sc, models_in, k_grid_in, ell_grid_in,
                            z_chi_in, w_kern_in, r_grid_in, pk_out, tk_out,
                            cl_out, xi_out, no_sum, params, 0u, split,
                            want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double c_ns = 0.0;
    if (split < nm) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_cosmo_cpu_pk_cl_range(
            shared_f32_ro(models_in), shared_f32_ro(k_grid_in),
            cl_out.buf != NULL ? shared_f32_ro(ell_grid_in) : NULL,
            cl_out.buf != NULL ? shared_f32_ro(z_chi_in) : NULL,
            cl_out.buf != NULL ? shared_f32_ro(w_kern_in) : NULL,
            xi_out.buf != NULL ? shared_f32_ro(r_grid_in) : NULL,
            shared_f32_rw(pk_out), shared_f32_rw(tk_out), shared_f32_rw(cl_out),
            shared_f32_rw(xi_out), params, split, nm,
            want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL);
        if (need_time) c_ns = (double)(bm_cpu_now_ns() - tc0);
    }

    double g_ns = 0.0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_wall0, need_time ? &g_ns : NULL,
                                  want_stats);
    double wall_ns = need_time ? (double)(bm_cpu_now_ns() - t_wall0) : 0.0;

    CsStatHost sh;
    memcpy(&sh, sc->_sh[SH_STAT].contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_COSMO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_PK_CL, skey, split, nm - split, g_ns, c_ns,
                      wall_ns, init_frac);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = nm - split;
        info->iterations = nk;
        double denom = (double)nm * (double)nk;
        info->total_value = ((double)sh.total + c_tot) / denom;
        info->aux_value = ((double)sh.aux + c_aux) / (double)nm;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)nm * nk);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = g_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_cosmo_stellar_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf models_in,
                                   bm_cosmo_buf mu_grid_in,
                                   bm_cosmo_buf struct_out,
                                   bm_cosmo_buf profile_out,
                                   bm_cosmo_buf intensity_out,
                                   const bm_cosmo_stellar_params *params,
                                   bm_cosmo_info *info)
{
    int any_priv = 0;
    bm_cosmo_buf no_sum = {NULL, 0u};
    bm_status st = validate_stellar_bufs(ctx, models_in, mu_grid_in, struct_out,
                                         profile_out, intensity_out, no_sum,
                                         params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_COSMO_CPU || ctx->mode == BM_COSMO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t nm = params->n_models, ns = params->n_steps;
    bm_cosmo_mode eff = ctx->mode;
    if (eff == BM_COSMO_AUTO) {
        if (any_priv) eff = BM_COSMO_GPU;
        else if ((uint64_t)nm * ns < 65536ull) eff = BM_COSMO_CPU;
        else eff = BM_COSMO_HETERO;
    }

    if (eff == BM_COSMO_CPU) {
        return bm_cpu_cosmo_stellar_f32(
            shared_f32_ro(models_in),
            intensity_out.buf != NULL ? shared_f32_ro(mu_grid_in) : NULL,
            shared_f32_rw(struct_out), shared_f32_rw(profile_out),
            shared_f32_rw(intensity_out), params, info);
    }

    const double init_frac = 0.90;
    const uint64_t skey = cs_shape_key(
        HOP_STELLAR, nm, ns, params->n_mu,
        (profile_out.buf != NULL ? 1u : 0u) |
            (intensity_out.buf != NULL ? 2u : 0u));
    int is_probe = 0, has_ov = 0;
    uint32_t split = nm;
    if (eff == BM_COSMO_HETERO) {
        double frac = hetero_choose_frac(ctx, HOP_STELLAR, skey, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_cosmo_stellar_f32(
                shared_f32_ro(models_in),
                intensity_out.buf != NULL ? shared_f32_ro(mu_grid_in) : NULL,
                shared_f32_rw(struct_out), shared_f32_rw(profile_out),
                shared_f32_rw(intensity_out), params, info);
            double wall = (double)(bm_cpu_now_ns() - t0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_STELLAR, skey, 0u, nm, 0.0, wall, wall,
                              init_frac);
            }
            return st;
        }
        if (frac >= 1.0 && !has_ov) {
            split = nm;
        } else {
            const cs_out_stride outs[3] = {
                {struct_out, 8u * sizeof(float)},
                {profile_out, (uint64_t)(ns + 1u) * sizeof(float)},
                {intensity_out, (uint64_t)params->n_mu * sizeof(float)},
            };
            split = choose_aligned_split_multi(nm, frac, outs, 3u);
            if (split == 0u) split = nm;
        }
    }

    BmCosmoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int want_stats = (info != NULL);
    const int need_time = (eff == BM_COSMO_HETERO && is_probe != 0) || want_stats;
    uint64_t t_wall0 = need_time ? bm_cpu_now_ns() : 0ull;

    st = encode_stellar_range(ctx, cb, sc, models_in, mu_grid_in, struct_out,
                              profile_out, intensity_out, no_sum, params, 0u,
                              split, want_stats);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status c_st = BM_OK;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint32_t c_surf = 0u;
    double c_ns = 0.0;
    if (split < nm) {
        uint64_t tc0 = need_time ? bm_cpu_now_ns() : 0ull;
        c_st = bm_cosmo_cpu_stellar_range(
            shared_f32_ro(models_in),
            intensity_out.buf != NULL ? shared_f32_ro(mu_grid_in) : NULL,
            shared_f32_rw(struct_out), shared_f32_rw(profile_out),
            shared_f32_rw(intensity_out), params, split, nm,
            want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
            want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
            want_stats ? &c_pk : NULL, want_stats ? &c_surf : NULL);
        if (need_time) c_ns = (double)(bm_cpu_now_ns() - tc0);
    }

    double g_ns = 0.0;
    bm_status w_st = wait_cb_spin(cb, sc, sig, t_wall0, need_time ? &g_ns : NULL,
                                  want_stats);
    double wall_ns = need_time ? (double)(bm_cpu_now_ns() - t_wall0) : 0.0;

    CsStatHost sh;
    memcpy(&sh, sc->_sh[SH_STAT].contents, sizeof sh);
    [ctx->pool recycle:sc];

    bm_status g_st = (w_st != BM_OK) ? w_st : flags_to_status(sh.status_flags);
    bm_status res = merge_err(g_st, c_st);
    if (res != BM_OK) return res;

    if (eff == BM_COSMO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_STELLAR, skey, split, nm - split, g_ns, c_ns,
                      wall_ns, init_frac);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = nm - split;
        info->iterations = ns;
        info->counts[0] = sh.counts[0] + c_surf;
        info->total_value = ((double)sh.total + c_tot) / (double)nm;
        info->aux_value = ((double)sh.aux + c_aux) / (double)nm;
        info->output_rms = merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss,
                                         (size_t)nm * 8u);
        info->output_peak = fmax((double)sh.peak, c_pk);
        info->gpu_ns = g_ns;
    }
    return BM_OK;
}
