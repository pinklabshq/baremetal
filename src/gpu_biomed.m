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

#include <baremetal/biomed.h>
#include <baremetal/timing.h>

#define BM_BIO_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range workers and helpers from src/cpu_biomed.c
BM_BIO_HIDDEN uint32_t bm_biomed_pcores(void);
BM_BIO_HIDDEN bm_status bm_biomed_cpu_hemodyn_range(
    const float *vessels_in, const float *area_in, const float *flow_in,
    const float *pw_in, const float *qin_wave_in, float *area_out,
    float *flow_out, float *pressure_out, float *pw_out, float *metrics_out,
    const bm_biomed_hemodyn_params *params, uint32_t v0, uint32_t v1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
BM_BIO_HIDDEN bm_status bm_biomed_cpu_hgo_range(
    const float *f_in, const float *fibers_in, float *psi_out,
    float *cauchy_out, float *pk1_out, float *pk2_out, float *tangent_out,
    const bm_biomed_hgo_params *params, uint32_t i0, uint32_t i1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *f4_out, uint32_t *f6_out);
BM_BIO_HIDDEN bm_status bm_biomed_cpu_pbpk_range(
    const float *patients_in, const float *doses_in, const float *init_state_in,
    float *state_out, float *pk_metrics_out, float *c_art_traj_out,
    float *effect_traj_out, const bm_biomed_pbpk_params *params, uint32_t b0,
    uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
BM_BIO_HIDDEN bm_status bm_biomed_validate_muscle_shared(
    const float *muscles_in, const float *weights_in, uint32_t M);
BM_BIO_HIDDEN bm_status bm_biomed_cpu_muscle_range(
    const float *muscles_in, const float *weights_in, const float *kin_in,
    const float *moment_arms_in, const float *torques_in, float *act_out,
    float *forces_out, float *curves_out, float *residual_out,
    const bm_biomed_muscle_params *params, uint32_t f0, uint32_t f1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *conv_out);

#define BIO_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define BIO_POOL_KEEP 8u
#define BIO_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define BIO_SUM_BYTES ((size_t)BM_BIOMED_SUMMARY_WORDS * sizeof(uint32_t))
#define BIO_ST_NONFINITE 1u
#define BIO_ST_RANGE 2u
#define BIO_ST_MEMORY 4u
#define BIO_PI 3.14159265358979323846264338327950288

#define BIO_HETERO_CAL_CALLS 5u
#define BIO_HETERO_WINDOW 64u
#define BIO_HETERO_ALONE_TICK 32u
#define BIO_HETERO_MIN_FRAC 0.15
#define BIO_HETERO_MAX_FRAC 0.98
#define BIO_HETERO_HYSTERESIS 0.03
#define BIO_HETERO_RATE_ALPHA 0.50
#define BIO_HETERO_SNAP_RATIO 1.25
#define BIO_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_biomed_mode m)
{
    return m >= BM_BIOMED_AUTO && m <= BM_BIOMED_HETERO;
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

typedef struct bio_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} bio_mtl_range;

static inline int mtl_ranges_overlap(bio_mtl_range a, bio_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const bio_mtl_range *outs, size_t n_outs,
                              const bio_mtl_range *ins, size_t n_ins)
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
    if ((f & BIO_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & BIO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & BIO_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct bio_out_stride {
    bm_biomed_buf buf;
    uint64_t item_bytes;
} bio_out_stride;

static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const bio_out_stride *outs,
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

static inline const float *shared_f32_ro(bm_biomed_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_biomed_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// Host/device shared status structure (64 bytes)
typedef struct BiomedSsq {
    float sc;
    float ss;
} BiomedSsq;

typedef struct BiomedStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    uint32_t aux_u0;
    uint32_t aux_u1;
    float total;
    float aux;
    float peak;
    BiomedSsq ssq;
    uint32_t pad[3];
} BiomedStatHost;

// Host/MSL parameter structs (16-byte aligned layouts)
typedef struct BioCardiacP {
    uint32_t nx, ny, nz, n_steps;
    uint32_t ionic_model, step, mask, want_stats;
    float dx, dy, dz, dt;
    float d_par, d_perp, k_ap, a_ap;
    float eps0, mu1, mu2, tau_in;
    float tau_out, tau_open, tau_close, v_gate;
    float v_act_thresh, v_rep_thresh, stim_on_f, pad0;
} BioCardiacP;

typedef struct BioHemoP {
    uint32_t n_vessels, n_cells, n_steps, v0;
    uint32_t v1, step, stage, mask;
    float dx, dt, rho, mu;
    float p_ext, period, t_sys, kr;
} BioHemoP;

typedef struct BioHgoP {
    uint32_t n_points, i0, i1, mask;
    uint32_t want_stats, pad0, pad1, pad2;
    float mu, kappa_bulk, k1, k2;
    float dispersion, a04_x, a04_y, a04_z;
    float a06_x, a06_y, a06_z, pad3;
} BioHgoP;

typedef struct BioPbpkP {
    uint32_t n_patients, n_steps, n_doses, b0;
    uint32_t b1, mask, want_stats, pad0;
    float dt, dose_interval, e0, pad1;
} BioPbpkP;

typedef struct BioMuscleP {
    uint32_t n_frames, n_muscles, n_dofs, max_iters;
    uint32_t f0, f1, mask, want_stats;
    float hill_af, tol, reserve_reg, pad0;
} BioMuscleP;

typedef struct BioHeatP {
    uint32_t nx, ny, nz, n_steps;
    uint32_t bc, mask, has_arrh, want_stats;
    float dx, dy, dz, dt;
    float rho_c, rho_b_cb, t_arterial, q_met;
    float k_uniform, omega_b0, stasis_beta, log_arrh_a;
    float ea_r, temp_kelvin_offset, pad0, pad1;
} BioHeatP;

typedef struct BioRedP {
    uint32_t count, stride, col_a, col_b;
    uint32_t mode, n_norm, pad0, pad1;
} BioRedP;

typedef struct BioSumP {
    uint32_t iterations, c0, c1, c2;
    uint32_t c3, div_tot, div_aux, use_counts;
    uint32_t pad0, pad1, pad2, pad3;
} BioSumP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Helpers, Exact Double-Float (df2), Stats & Summary
// ---------------------------------------------------------------------------

static NSString *biomed_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define BIO_ST_NONFINITE 1u\n"
        "#define BIO_ST_RANGE 2u\n"
        "#define BIO_ST_MEMORY 4u\n"
        "#define BIO_PI 3.14159265358979323846f\n"
        "#define BIO_LN2 0.69314718055994530942f\n"
        "#define BIO_LN4 1.38629436111989061883f\n"
        "#define BIO_ROS2_GAMMA 0.29289321881345247560f\n"
        "\n"
        "struct BiomedSsq { float sc; float ss; };\n"
        "struct BiomedStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint aux_u0;\n"
        "    uint aux_u1;\n"
        "    float total;\n"
        "    float aux;\n"
        "    float peak;\n"
        "    BiomedSsq ssq;\n"
        "    uint pad[3];\n"
        "};\n"
        "struct BioCardiacP {\n"
        "    uint nx, ny, nz, n_steps;\n"
        "    uint ionic_model, step, mask, want_stats;\n"
        "    float dx, dy, dz, dt;\n"
        "    float d_par, d_perp, k_ap, a_ap;\n"
        "    float eps0, mu1, mu2, tau_in;\n"
        "    float tau_out, tau_open, tau_close, v_gate;\n"
        "    float v_act_thresh, v_rep_thresh, stim_on_f, pad0;\n"
        "};\n"
        "struct BioHemoP {\n"
        "    uint n_vessels, n_cells, n_steps, v0;\n"
        "    uint v1, step, stage, mask;\n"
        "    float dx, dt, rho, mu;\n"
        "    float p_ext, period, t_sys, kr;\n"
        "};\n"
        "struct BioHgoP {\n"
        "    uint n_points, i0, i1, mask;\n"
        "    uint want_stats, pad0, pad1, pad2;\n"
        "    float mu, kappa_bulk, k1, k2;\n"
        "    float dispersion, a04_x, a04_y, a04_z;\n"
        "    float a06_x, a06_y, a06_z, pad3;\n"
        "};\n"
        "struct BioPbpkP {\n"
        "    uint n_patients, n_steps, n_doses, b0;\n"
        "    uint b1, mask, want_stats, pad0;\n"
        "    float dt, dose_interval, e0, pad1;\n"
        "};\n"
        "struct BioMuscleP {\n"
        "    uint n_frames, n_muscles, n_dofs, max_iters;\n"
        "    uint f0, f1, mask, want_stats;\n"
        "    float hill_af, tol, reserve_reg, pad0;\n"
        "};\n"
        "struct BioHeatP {\n"
        "    uint nx, ny, nz, n_steps;\n"
        "    uint bc, mask, has_arrh, want_stats;\n"
        "    float dx, dy, dz, dt;\n"
        "    float rho_c, rho_b_cb, t_arterial, q_met;\n"
        "    float k_uniform, omega_b0, stasis_beta, log_arrh_a;\n"
        "    float ea_r, temp_kelvin_offset, pad0, pad1;\n"
        "};\n"
        "struct BioRedP {\n"
        "    uint count, stride, col_a, col_b;\n"
        "    uint mode, n_norm, pad0, pad1;\n"
        "};\n"
        "struct BioSumP {\n"
        "    uint iterations, c0, c1, c2;\n"
        "    uint c3, div_tot, div_aux, use_counts;\n"
        "    uint pad0, pad1, pad2, pad3;\n"
        "};\n"
        "\n"
        "static inline void bio_set_flag(device BiomedStat *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline bool bio_has_err(device BiomedStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (BIO_ST_NONFINITE | BIO_ST_RANGE | BIO_ST_MEMORY)) != 0u;\n"
        "}\n"
        "static inline float bio_sqrt(float v) {\n"
        "    if (!(v > 0.0f)) return (v == 0.0f) ? 0.0f : NAN;\n"
        "    float r = rsqrt(v);\n"
        "    float y = v * r;\n"
        "    return fma(fma(-y, y, v), 0.5f * r, y);\n"
        "}\n"
        "static inline float bio_cbrt_pos(float v) {\n"
        "    if (!(v > 0.0f)) return (v == 0.0f) ? 0.0f : NAN;\n"
        "    float y = exp(log(v) * (1.0f / 3.0f));\n"
        "    y = (2.0f * y + v / (y * y)) * (1.0f / 3.0f);\n"
        "    y = (2.0f * y + v / (y * y)) * (1.0f / 3.0f);\n"
        "    return y;\n"
        "}\n"
        "static inline float bio_expm1(float x) {\n"
        "    if (fabs(x) < 1e-3f) {\n"
        "        return x * (1.0f + x * (0.5f + x * ((1.0f / 6.0f) + x * (1.0f / 24.0f))));\n"
        "    }\n"
        "    return exp(x) - 1.0f;\n"
        "}\n"
        "static inline float bio_one_minus_exp_neg(float r) {\n"
        "    if (r <= 0.0f) return 0.0f;\n"
        "    if (r < 1e-3f) {\n"
        "        return r * (1.0f - r * (0.5f - r * ((1.0f / 6.0f) - r * (1.0f / 24.0f))));\n"
        "    }\n"
        "    return 1.0f - exp(-r);\n"
        "}\n"
        "static inline float bio_phi1_neg(float r) {\n"
        "    if (r <= 0.0f) return 1.0f;\n"
        "    if (r < 1e-3f) {\n"
        "        return 1.0f - r * (0.5f - r * ((1.0f / 6.0f) - r * ((1.0f / 24.0f) - r * (1.0f / 120.0f))));\n"
        "    }\n"
        "    return (1.0f - exp(-r)) / r;\n"
        "}\n"
        "static inline float bio_harmonic_k(float k0, float k1) {\n"
        "    if (k0 == k1) return k0;\n"
        "    float hs = 0.5f * k0 + 0.5f * k1;\n"
        "    return k0 * (k1 / hs);\n"
        "}\n"
        "static inline float bio_minmod(float a, float b) {\n"
        "    if (a * b <= 0.0f) return 0.0f;\n"
        "    return fabs(a) < fabs(b) ? a : b;\n"
        "}\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_sub(float2 a, float2 b) {\n"
        "    return df_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return float2(p, e);\n"
        "}\n"
        "static inline float2 df_mul(float2 a, float2 b) {\n"
        "    float2 p = df_two_prod(a.x, b.x);\n"
        "    p.y += fma(a.x, b.y, a.y * b.x);\n"
        "    return df_two_sum(p.x, p.y);\n"
        "}\n"
        "static inline float2 df_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df_sub(a, df_mul(b, float2(q1, 0.0f)));\n"
        "    float q2 = r.x / b.x;\n"
        "    r = df_sub(r, df_mul(b, float2(q2, 0.0f)));\n"
        "    float q3 = r.x / b.x;\n"
        "    float2 s = df_two_sum(q1, q2);\n"
        "    return df_add(s, float2(q3, 0.0f));\n"
        "}\n"
        "static inline float2 df_sqrt(float2 a) {\n"
        "    if (!(a.x > 0.0f)) return float2(0.0f, 0.0f);\n"
        "    float x = bio_sqrt(a.x);\n"
        "    float2 ax = df_sub(a, df_two_prod(x, x));\n"
        "    return df_two_sum(x, ax.x / (2.0f * x));\n"
        "}\n"
        "static inline void ssq_add(thread BiomedSsq &s, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return;\n"
        "    if (!isfinite(ax)) { s.sc = ax; s.ss = 1.0f; return; }\n"
        "    if (!isfinite(s.sc)) return;\n"
        "    if (s.sc == 0.0f) { s.sc = ax; s.ss = 1.0f; }\n"
        "    else if (ax > s.sc) { float r = s.sc / ax; s.ss = 1.0f + s.ss * (r * r); s.sc = ax; }\n"
        "    else { float r = ax / s.sc; s.ss += r * r; }\n"
        "}\n"
        "static inline BiomedSsq ssq_merge(BiomedSsq a, BiomedSsq b) {\n"
        "    if (b.sc == 0.0f) return a;\n"
        "    if (a.sc == 0.0f) return b;\n"
        "    if (!isfinite(a.sc) || !isfinite(a.ss)) return a;\n"
        "    if (!isfinite(b.sc) || !isfinite(b.ss)) return b;\n"
        "    if (a.sc >= b.sc) { float r = b.sc / a.sc; return {a.sc, a.ss + b.ss * (r * r)}; }\n"
        "    float r = a.sc / b.sc;\n"
        "    return {b.sc, b.ss + a.ss * (r * r)};\n"
        "}\n"
        "\n"
        "kernel void k_init_stat(device BiomedStat *st [[buffer(0)]]) {\n"
        "    atomic_store_explicit(&st->status_flags, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->max_iters, 0u, memory_order_relaxed);\n"
        "    for (uint i = 0u; i < 4u; i++) {\n"
        "        atomic_store_explicit(&st->counts[i], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    atomic_store_explicit(&st->aux_u0, 0u, memory_order_relaxed);\n"
        "    st->aux_u1 = 0u;\n"
        "    st->total = 0.0f; st->aux = 0.0f; st->peak = 0.0f;\n"
        "    st->ssq = {0.0f, 0.0f};\n"
        "}\n"
        "\n"
        "// Modes:\n"
        "//   0: stride array A (col_a -> tot/rms, col_b -> aux, col_a -> peak)\n"
        "//   1: two flat arrays A, B (sum A -> tot, sum B -> aux, rms/peak A)\n"
        "//      + optional count in C (if col_a == 1: count C[i] >= 0 -> counts[3],\n"
        "//                             if col_a == 2: count B[i] >= 1 -> counts[3])\n"
        "//   2: HGO psi(A) + cauchy6(B) (sum psi -> tot, sum trace/3 -> aux,\n"
        "//      rms/peak over all 6*N of B)\n"
        "//   3: Muscle act(A) + forces(B) (sum A -> tot, sum B -> aux, rms/peak B)\n"
        "//   4: PBPK pk_metrics stride-8 (col_a=2 AUC -> tot/rms, col_b=0 Cmax -> aux/peak)\n"
        "kernel void k_reduce_stats(\n"
        "    device const float *a [[buffer(0)]],\n"
        "    device const float *b [[buffer(1)]],\n"
        "    device const float *c [[buffer(2)]],\n"
        "    device BiomedStat *st [[buffer(3)]],\n"
        "    constant BioRedP &p [[buffer(4)]],\n"
        "    uint tid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = bio_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    float2 tot = float2(0.0f, 0.0f);\n"
        "    float2 aux = float2(0.0f, 0.0f);\n"
        "    float pk = 0.0f;\n"
        "    BiomedSsq sq = {0.0f, 0.0f};\n"
        "    uint cnt3 = 0u;\n"
        "\n"
        "    if (p.mode == 1u) {\n"
        "        for (uint i = tid; i < p.count; i += 256u) {\n"
        "            float va = a[i];\n"
        "            float vb = b[i];\n"
        "            tot = df_add(tot, float2(va, 0.0f));\n"
        "            aux = df_add(aux, float2(vb, 0.0f));\n"
        "            ssq_add(sq, va);\n"
        "            float aa = fabs(va);\n"
        "            if (aa > pk) pk = aa;\n"
        "            if (p.col_a == 1u && c[i] >= 0.0f) cnt3++;\n"
        "            if (p.col_a == 2u && vb >= 1.0f) cnt3++;\n"
        "        }\n"
        "    } else if (p.mode == 2u) {\n"
        "        for (uint i = tid; i < p.count; i += 256u) {\n"
        "            tot = df_add(tot, float2(a[i], 0.0f));\n"
        "            uint base = i * 6u;\n"
        "            float tr = (b[base] + b[base + 1u] + b[base + 2u]) / 3.0f;\n"
        "            aux = df_add(aux, float2(tr, 0.0f));\n"
        "            for (uint k = 0u; k < 6u; k++) {\n"
        "                float cv = b[base + k];\n"
        "                ssq_add(sq, cv);\n"
        "                float ac = fabs(cv);\n"
        "                if (ac > pk) pk = ac;\n"
        "            }\n"
        "        }\n"
        "    } else if (p.mode == 3u) {\n"
        "        for (uint i = tid; i < p.count; i += 256u) {\n"
        "            float va = a[i];\n"
        "            float vb = b[i];\n"
        "            tot = df_add(tot, float2(va, 0.0f));\n"
        "            aux = df_add(aux, float2(vb, 0.0f));\n"
        "            ssq_add(sq, vb);\n"
        "            float ab = fabs(vb);\n"
        "            if (ab > pk) pk = ab;\n"
        "        }\n"
        "    } else if (p.mode == 4u) {\n"
        "        for (uint i = tid; i < p.count; i += 256u) {\n"
        "            float va = a[i * p.stride + p.col_a];\n"
        "            float vb = a[i * p.stride + p.col_b];\n"
        "            tot = df_add(tot, float2(va, 0.0f));\n"
        "            aux = df_add(aux, float2(vb, 0.0f));\n"
        "            ssq_add(sq, va);\n"
        "            float ab = fabs(vb);\n"
        "            if (ab > pk) pk = ab;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    threadgroup float2 s_tot[256];\n"
        "    threadgroup float2 s_aux[256];\n"
        "    threadgroup float s_pk[256];\n"
        "    threadgroup BiomedSsq s_sq[256];\n"
        "    threadgroup uint s_cnt[256];\n"
        "    s_tot[tid] = tot; s_aux[tid] = aux; s_pk[tid] = pk;\n"
        "    s_sq[tid] = sq; s_cnt[tid] = cnt3;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_tot[tid] = df_add(s_tot[tid], s_tot[tid + off]);\n"
        "            s_aux[tid] = df_add(s_aux[tid], s_aux[tid + off]);\n"
        "            if (s_pk[tid + off] > s_pk[tid]) s_pk[tid] = s_pk[tid + off];\n"
        "            s_sq[tid] = ssq_merge(s_sq[tid], s_sq[tid + off]);\n"
        "            s_cnt[tid] += s_cnt[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total = s_tot[0].x;\n"
        "        st->aux = s_aux[0].x;\n"
        "        st->peak = s_pk[0];\n"
        "        st->ssq = s_sq[0];\n"
        "        if (p.mode == 1u && (p.col_a == 1u || p.col_a == 2u)) {\n"
        "            atomic_store_explicit(&st->counts[3], s_cnt[0], memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(\n"
        "    device BiomedStat *st [[buffer(0)]],\n"
        "    device uint *out [[buffer(1)]],\n"
        "    constant BioSumP &p [[buffer(2)]])\n"
        "{\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float st_f = 0.0f;\n"
        "    if ((fl & BIO_ST_MEMORY) != 0u) st_f = 3.0f;\n"
        "    else if ((fl & BIO_ST_NONFINITE) != 0u) st_f = 1.0f;\n"
        "    else if ((fl & BIO_ST_RANGE) != 0u) st_f = 2.0f;\n"
        "    float tot = p.div_tot > 0u ? (st->total / float(p.div_tot)) : st->total;\n"
        "    float aux = p.div_aux > 0u ? (st->aux / float(p.div_aux)) : st->aux;\n"
        "    out[0] = as_type<uint>(tot);\n"
        "    out[1] = as_type<uint>(aux);\n"
        "    out[2] = as_type<uint>(st->peak);\n"
        "    out[3] = as_type<uint>(st_f);\n"
        "    uint c0 = p.c0, c1 = p.c1, c2 = p.c2, c3 = p.c3;\n"
        "    if (p.use_counts == 1u) {\n"
        "        c3 = atomic_load_explicit(&st->counts[3], memory_order_relaxed);\n"
        "    } else if (p.use_counts == 2u) {\n"
        "        c1 = atomic_load_explicit(&st->counts[1], memory_order_relaxed);\n"
        "        c2 = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "    }\n"
        "    out[4] = c0; out[5] = c1; out[6] = c2; out[7] = c3;\n"
        "    out[8] = p.iterations;\n"
        "    out[9] = as_type<uint>(st->ssq.sc);\n"
        "    out[10] = as_type<uint>(st->ssq.ss);\n"
        "    out[11] = fl;\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (Cardiac 2D/3D) & Pillar 2 (1D Arterial Hemodynamics)
// ---------------------------------------------------------------------------

static NSString *biomed_msl_part2(void)
{
    static const char s[] =
        "\n// === PILLAR 1: 2D/3D Anisotropic Cardiac Monodomain PDE ===\n"
        "static inline float cardiac_i_ion(float v, float w, constant BioCardiacP &p) {\n"
        "    if (p.ionic_model == 0u) {\n"
        "        return -p.k_ap * v * (v - p.a_ap) * (v - 1.0f) - v * w;\n"
        "    }\n"
        "    return (w * v * v * (1.0f - v)) / p.tau_in - v / p.tau_out;\n"
        "}\n"
        "static inline float cardiac_rl_w(float v, float w, float h,\n"
        "                                 constant BioCardiacP &p,\n"
        "                                 thread uint &fl) {\n"
        "    if (p.ionic_model == 0u) {\n"
        "        float den = p.mu2 + v;\n"
        "        if (!isfinite(den)) { fl |= BIO_ST_NONFINITE; return w; }\n"
        "        if (!(den > 1e-5f)) { fl |= BIO_ST_RANGE; return w; }\n"
        "        float eps = p.eps0 + (p.mu1 * w) / den;\n"
        "        if (!isfinite(eps)) { fl |= BIO_ST_NONFINITE; return w; }\n"
        "        if (!(eps >= 0.0f)) { fl |= BIO_ST_RANGE; return w; }\n"
        "        float w_inf = -p.k_ap * v * (v - p.a_ap - 1.0f);\n"
        "        float r = eps * h;\n"
        "        return w + (w_inf - w) * bio_one_minus_exp_neg(r);\n"
        "    }\n"
        "    if (v < p.v_gate) {\n"
        "        return w + (1.0f - w) * bio_one_minus_exp_neg(h / p.tau_open);\n"
        "    }\n"
        "    return w * exp(-h / p.tau_close);\n"
        "}\n"
        "\n"
        "kernel void k_cardiac_init(\n"
        "    device const float *v_in [[buffer(0)]],\n"
        "    device const float *w_in [[buffer(1)]],\n"
        "    device const float *fib_in [[buffer(2)]],\n"
        "    device const float *stim_in [[buffer(3)]],\n"
        "    device float *fib_norm [[buffer(4)]],\n"
        "    device float *act_buf [[buffer(5)]],\n"
        "    device float *apd_buf [[buffer(6)]],\n"
        "    device BiomedStat *st [[buffer(7)]],\n"
        "    constant BioCardiacP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    const uint N = p.nx * p.ny * p.nz;\n"
        "    const bool has_fib = (p.mask & 1u) != 0u;\n"
        "    const bool has_stim = (p.mask & 2u) != 0u;\n"
        "    const bool has_act = (p.mask & 4u) != 0u;\n"
        "    const bool has_apd = (p.mask & 8u) != 0u;\n"
        "    uint lfl = 0u;\n"
        "    for (uint i = gid; i < N; i += gsz) {\n"
        "        float v = v_in[i];\n"
        "        float w = w_in[i];\n"
        "        if (!isfinite(v) || !isfinite(w)) {\n"
        "            lfl |= BIO_ST_NONFINITE;\n"
        "        } else {\n"
        "            if (w < 0.0f) lfl |= BIO_ST_RANGE;\n"
        "            if (p.ionic_model == 0u && !(p.mu2 + v > 1e-5f)) lfl |= BIO_ST_RANGE;\n"
        "        }\n"
        "        if (has_stim && !isfinite(stim_in[i])) lfl |= BIO_ST_NONFINITE;\n"
        "        if (has_fib) {\n"
        "            float fx = fib_in[i];\n"
        "            float fy = fib_in[N + i];\n"
        "            float fz = fib_in[2u * N + i];\n"
        "            if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {\n"
        "                lfl |= BIO_ST_NONFINITE;\n"
        "            } else {\n"
        "                float am = max(fabs(fx), max(fabs(fy), fabs(fz)));\n"
        "                if (!(am > 0.0f)) {\n"
        "                    lfl |= BIO_ST_RANGE;\n"
        "                } else {\n"
        "                    float sx = fx / am, sy = fy / am, sz = fz / am;\n"
        "                    float m = bio_sqrt(sx * sx + sy * sy + sz * sz);\n"
        "                    fib_norm[i] = sx / m;\n"
        "                    fib_norm[N + i] = sy / m;\n"
        "                    fib_norm[2u * N + i] = sz / m;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (has_act) act_buf[i] = -1.0f;\n"
        "        if (has_apd) apd_buf[i] = 0.0f;\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "kernel void k_cardiac_step_2d(\n"
        "    device const float *v_cur [[buffer(0)]],\n"
        "    device const float *w_cur [[buffer(1)]],\n"
        "    device const float *fib [[buffer(2)]],\n"
        "    device const float *stim [[buffer(3)]],\n"
        "    device float *v_nxt [[buffer(4)]],\n"
        "    device float *w_nxt [[buffer(5)]],\n"
        "    device float *act_buf [[buffer(6)]],\n"
        "    device float *apd_buf [[buffer(7)]],\n"
        "    device BiomedStat *st [[buffer(8)]],\n"
        "    constant BioCardiacP &p [[buffer(9)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = bio_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const bool has_fib = (p.mask & 1u) != 0u;\n"
        "    const bool has_stim = (p.mask & 2u) != 0u && (p.stim_on_f > 0.5f);\n"
        "    const bool has_act = (p.mask & 4u) != 0u;\n"
        "    const bool has_apd = (p.mask & 8u) != 0u;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    const uint N = nx * ny;\n"
        "    const int x0 = int(tgid.x * 16u) - 1;\n"
        "    const int y0 = int(tgid.y * 16u) - 1;\n"
        "\n"
        "    threadgroup float sv[324];\n"
        "    threadgroup float sfx[324];\n"
        "    threadgroup float sfy[324];\n"
        "    for (uint li = tid; li < 324u; li += 256u) {\n"
        "        uint ly = li / 18u;\n"
        "        uint lx = li - ly * 18u;\n"
        "        int cx = clamp(x0 + int(lx), 0, int(nx) - 1);\n"
        "        int cy = clamp(y0 + int(ly), 0, int(ny) - 1);\n"
        "        uint ci = uint(cy) * nx + uint(cx);\n"
        "        sv[li] = v_cur[ci];\n"
        "        if (has_fib) {\n"
        "            sfx[li] = fib[ci];\n"
        "            sfy[li] = fib[N + ci];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint gx = tgid.x * 16u + ltid.x;\n"
        "    uint gy = tgid.y * 16u + ltid.y;\n"
        "    if (gx >= nx || gy >= ny) return;\n"
        "\n"
        "    uint idx = gy * nx + gx;\n"
        "    uint tc = (ltid.y + 1u) * 18u + (ltid.x + 1u);\n"
        "    float v0 = sv[tc];\n"
        "    float w0 = w_cur[idx];\n"
        "    float lap = 0.0f;\n"
        "\n"
        "    if (!has_fib) {\n"
        "        float fxp = (gx + 1u < nx) ? p.d_par * (sv[tc + 1u] - v0) / p.dx : 0.0f;\n"
        "        float fxm = (gx > 0u) ? p.d_par * (v0 - sv[tc - 1u]) / p.dx : 0.0f;\n"
        "        float fyp = (gy + 1u < ny) ? p.d_perp * (sv[tc + 18u] - v0) / p.dy : 0.0f;\n"
        "        float fym = (gy > 0u) ? p.d_perp * (v0 - sv[tc - 18u]) / p.dy : 0.0f;\n"
        "        lap = (fxp - fxm) / p.dx + (fyp - fym) / p.dy;\n"
        "    } else {\n"
        "        float d_diff = p.d_par - p.d_perp;\n"
        "        float fx0 = sfx[tc], fy0 = sfy[tc];\n"
        "        float dxx0 = p.d_perp + d_diff * fx0 * fx0;\n"
        "        float dyy0 = p.d_perp + d_diff * fy0 * fy0;\n"
        "        float dxy0 = d_diff * fx0 * fy0;\n"
        "        float gx0 = (sv[tc + 1u] - sv[tc - 1u]) / (2.0f * p.dx);\n"
        "        float gy0 = (sv[tc + 18u] - sv[tc - 18u]) / (2.0f * p.dy);\n"
        "        float fxp = 0.0f, fxm = 0.0f, fyp = 0.0f, fym = 0.0f;\n"
        "        if (gx + 1u < nx) {\n"
        "            uint nb = tc + 1u;\n"
        "            float fxb = sfx[nb], fyb = sfy[nb];\n"
        "            float dxx = 0.5f * (dxx0 + p.d_perp + d_diff * fxb * fxb);\n"
        "            float dxy = 0.5f * (dxy0 + d_diff * fxb * fyb);\n"
        "            float gxn = (sv[nb] - v0) / p.dx;\n"
        "            float gyn = 0.5f * (gy0 + (sv[nb + 18u] - sv[nb - 18u]) / (2.0f * p.dy));\n"
        "            fxp = dxx * gxn + dxy * gyn;\n"
        "        }\n"
        "        if (gx > 0u) {\n"
        "            uint nb = tc - 1u;\n"
        "            float fxb = sfx[nb], fyb = sfy[nb];\n"
        "            float dxx = 0.5f * (dxx0 + p.d_perp + d_diff * fxb * fxb);\n"
        "            float dxy = 0.5f * (dxy0 + d_diff * fxb * fyb);\n"
        "            float gxn = (v0 - sv[nb]) / p.dx;\n"
        "            float gyn = 0.5f * (gy0 + (sv[nb + 18u] - sv[nb - 18u]) / (2.0f * p.dy));\n"
        "            fxm = dxx * gxn + dxy * gyn;\n"
        "        }\n"
        "        if (gy + 1u < ny) {\n"
        "            uint nb = tc + 18u;\n"
        "            float fxb = sfx[nb], fyb = sfy[nb];\n"
        "            float dyy = 0.5f * (dyy0 + p.d_perp + d_diff * fyb * fyb);\n"
        "            float dxy = 0.5f * (dxy0 + d_diff * fxb * fyb);\n"
        "            float gyn = (sv[nb] - v0) / p.dy;\n"
        "            float gxn = 0.5f * (gx0 + (sv[nb + 1u] - sv[nb - 1u]) / (2.0f * p.dx));\n"
        "            fyp = dxy * gxn + dyy * gyn;\n"
        "        }\n"
        "        if (gy > 0u) {\n"
        "            uint nb = tc - 18u;\n"
        "            float fxb = sfx[nb], fyb = sfy[nb];\n"
        "            float dyy = 0.5f * (dyy0 + p.d_perp + d_diff * fyb * fyb);\n"
        "            float dxy = 0.5f * (dxy0 + d_diff * fxb * fyb);\n"
        "            float gyn = (v0 - sv[nb]) / p.dy;\n"
        "            float gxn = 0.5f * (gx0 + (sv[nb + 1u] - sv[nb - 1u]) / (2.0f * p.dx));\n"
        "            fym = dxy * gxn + dyy * gyn;\n"
        "        }\n"
        "        lap = (fxp - fxm) / p.dx + (fyp - fym) / p.dy;\n"
        "    }\n"
        "\n"
        "    uint lfl = 0u;\n"
        "    float f_ext = lap + (has_stim ? stim[idx] : 0.0f);\n"
        "    float hdt = 0.5f * p.dt;\n"
        "    float i0 = cardiac_i_ion(v0, w0, p);\n"
        "    float v_mid = v0 + hdt * (i0 + f_ext);\n"
        "    float w_mid = cardiac_rl_w(v0, w0, hdt, p, lfl);\n"
        "    float i_mid = cardiac_i_ion(v_mid, w_mid, p);\n"
        "    float vn = v0 + p.dt * (i_mid + f_ext);\n"
        "    float wn = cardiac_rl_w(v_mid, w0, p.dt, p, lfl);\n"
        "    if (!isfinite(vn) || !isfinite(wn)) {\n"
        "        lfl |= BIO_ST_NONFINITE;\n"
        "        vn = 0.0f; wn = 0.0f;\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "    v_nxt[idx] = vn;\n"
        "    w_nxt[idx] = wn;\n"
        "    if (has_act) {\n"
        "        float t_prev = float(p.step) * p.dt;\n"
        "        if (v0 < p.v_act_thresh && vn >= p.v_act_thresh) {\n"
        "            if (act_buf[idx] < 0.0f) {\n"
        "                float frac = (p.v_act_thresh - v0) / (vn - v0);\n"
        "                act_buf[idx] = t_prev + frac * p.dt;\n"
        "            }\n"
        "        }\n"
        "        if (has_apd && v0 > p.v_rep_thresh && vn <= p.v_rep_thresh) {\n"
        "            float ta = act_buf[idx];\n"
        "            if (ta >= 0.0f && apd_buf[idx] <= 0.0f) {\n"
        "                float frac = (v0 - p.v_rep_thresh) / (v0 - vn);\n"
        "                float tr = t_prev + frac * p.dt;\n"
        "                float apd = tr - ta;\n"
        "                apd_buf[idx] = apd > 1e-6f ? apd : 1e-6f;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_cardiac_step_3d(\n"
        "    device const float *v_cur [[buffer(0)]],\n"
        "    device const float *w_cur [[buffer(1)]],\n"
        "    device const float *fib [[buffer(2)]],\n"
        "    device const float *stim [[buffer(3)]],\n"
        "    device float *v_nxt [[buffer(4)]],\n"
        "    device float *w_nxt [[buffer(5)]],\n"
        "    device float *act_buf [[buffer(6)]],\n"
        "    device float *apd_buf [[buffer(7)]],\n"
        "    device BiomedStat *st [[buffer(8)]],\n"
        "    constant BioCardiacP &p [[buffer(9)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = bio_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const bool has_fib = (p.mask & 1u) != 0u;\n"
        "    const bool has_stim = (p.mask & 2u) != 0u && (p.stim_on_f > 0.5f);\n"
        "    const bool has_act = (p.mask & 4u) != 0u;\n"
        "    const bool has_apd = (p.mask & 8u) != 0u;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    const uint plane = nx * ny;\n"
        "    const uint N = plane * nz;\n"
        "    const int x0 = int(tgid.x * 16u) - 1;\n"
        "    const int y0 = int(tgid.y * 16u) - 1;\n"
        "    const uint gx = tgid.x * 16u + ltid.x;\n"
        "    const uint gy = tgid.y * 16u + ltid.y;\n"
        "    const bool inb = (gx < nx && gy < ny);\n"
        "    const uint tc = (ltid.y + 1u) * 18u + (ltid.x + 1u);\n"
        "    const float d_diff = p.d_par - p.d_perp;\n"
        "    const float hdt = 0.5f * p.dt;\n"
        "    const float t_prev = float(p.step) * p.dt;\n"
        "\n"
        "    threadgroup float sv[3][324];\n"
        "    threadgroup float sfx[3][324];\n"
        "    threadgroup float sfy[3][324];\n"
        "    threadgroup float sfz[3][324];\n"
        "\n"
        "    // Preload z = 0 into slots 0 (zm) and 1 (zc)\n"
        "    for (uint li = tid; li < 324u; li += 256u) {\n"
        "        uint ly = li / 18u;\n"
        "        uint lx = li - ly * 18u;\n"
        "        int cx = clamp(x0 + int(lx), 0, int(nx) - 1);\n"
        "        int cy = clamp(y0 + int(ly), 0, int(ny) - 1);\n"
        "        uint ci = uint(cy) * nx + uint(cx);\n"
        "        float vv = v_cur[ci];\n"
        "        sv[0][li] = vv; sv[1][li] = vv;\n"
        "        if (has_fib) {\n"
        "            float a = fib[ci], b = fib[N + ci], c = fib[2u * N + ci];\n"
        "            sfx[0][li] = a; sfx[1][li] = a;\n"
        "            sfy[0][li] = b; sfy[1][li] = b;\n"
        "            sfz[0][li] = c; sfz[1][li] = c;\n"
        "        }\n"
        "    }\n"
        "    uint lfl = 0u;\n"
        "    uint sm = 0u, sc = 1u, sp = 2u;\n"
        "\n"
        "    for (uint gz = 0u; gz < nz; gz++) {\n"
        "        uint zload = (gz + 1u < nz) ? (gz + 1u) : (nz - 1u);\n"
        "        for (uint li = tid; li < 324u; li += 256u) {\n"
        "            uint ly = li / 18u;\n"
        "            uint lx = li - ly * 18u;\n"
        "            int cx = clamp(x0 + int(lx), 0, int(nx) - 1);\n"
        "            int cy = clamp(y0 + int(ly), 0, int(ny) - 1);\n"
        "            uint ci = zload * plane + uint(cy) * nx + uint(cx);\n"
        "            sv[sp][li] = v_cur[ci];\n"
        "            if (has_fib) {\n"
        "                sfx[sp][li] = fib[ci];\n"
        "                sfy[sp][li] = fib[N + ci];\n"
        "                sfz[sp][li] = fib[2u * N + ci];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (inb) {\n"
        "            uint idx = gz * plane + gy * nx + gx;\n"
        "            float v0 = sv[sc][tc];\n"
        "            float w0 = w_cur[idx];\n"
        "            float lap = 0.0f;\n"
        "            if (!has_fib) {\n"
        "                float fxp = (gx + 1u < nx) ? p.d_par * (sv[sc][tc + 1u] - v0) / p.dx : 0.0f;\n"
        "                float fxm = (gx > 0u) ? p.d_par * (v0 - sv[sc][tc - 1u]) / p.dx : 0.0f;\n"
        "                float fyp = (gy + 1u < ny) ? p.d_perp * (sv[sc][tc + 18u] - v0) / p.dy : 0.0f;\n"
        "                float fym = (gy > 0u) ? p.d_perp * (v0 - sv[sc][tc - 18u]) / p.dy : 0.0f;\n"
        "                float fzp = (gz + 1u < nz) ? p.d_perp * (sv[sp][tc] - v0) / p.dz : 0.0f;\n"
        "                float fzm = (gz > 0u) ? p.d_perp * (v0 - sv[sm][tc]) / p.dz : 0.0f;\n"
        "                lap = (fxp - fxm) / p.dx + (fyp - fym) / p.dy + (fzp - fzm) / p.dz;\n"
        "            } else {\n"
        "                float fx0 = sfx[sc][tc], fy0 = sfy[sc][tc], fz0 = sfz[sc][tc];\n"
        "                float dxx0 = p.d_perp + d_diff * fx0 * fx0;\n"
        "                float dyy0 = p.d_perp + d_diff * fy0 * fy0;\n"
        "                float dzz0 = p.d_perp + d_diff * fz0 * fz0;\n"
        "                float dxy0 = d_diff * fx0 * fy0;\n"
        "                float dxz0 = d_diff * fx0 * fz0;\n"
        "                float dyz0 = d_diff * fy0 * fz0;\n"
        "                float gx0 = (sv[sc][tc + 1u] - sv[sc][tc - 1u]) / (2.0f * p.dx);\n"
        "                float gy0 = (sv[sc][tc + 18u] - sv[sc][tc - 18u]) / (2.0f * p.dy);\n"
        "                float gz0 = (sv[sp][tc] - sv[sm][tc]) / (2.0f * p.dz);\n"
        "                float fxp = 0.0f, fxm = 0.0f, fyp = 0.0f, fym = 0.0f, fzp = 0.0f, fzm = 0.0f;\n"
        "                if (gx + 1u < nx) {\n"
        "                    uint nb = tc + 1u;\n"
        "                    float fxb = sfx[sc][nb], fyb = sfy[sc][nb], fzb = sfz[sc][nb];\n"
        "                    float dxx = 0.5f * (dxx0 + p.d_perp + d_diff * fxb * fxb);\n"
        "                    float dxy = 0.5f * (dxy0 + d_diff * fxb * fyb);\n"
        "                    float dxz = 0.5f * (dxz0 + d_diff * fxb * fzb);\n"
        "                    float gxn = (sv[sc][nb] - v0) / p.dx;\n"
        "                    float gyn = 0.5f * (gy0 + (sv[sc][nb + 18u] - sv[sc][nb - 18u]) / (2.0f * p.dy));\n"
        "                    float gzn = 0.5f * (gz0 + (sv[sp][nb] - sv[sm][nb]) / (2.0f * p.dz));\n"
        "                    fxp = dxx * gxn + dxy * gyn + dxz * gzn;\n"
        "                }\n"
        "                if (gx > 0u) {\n"
        "                    uint nb = tc - 1u;\n"
        "                    float fxb = sfx[sc][nb], fyb = sfy[sc][nb], fzb = sfz[sc][nb];\n"
        "                    float dxx = 0.5f * (dxx0 + p.d_perp + d_diff * fxb * fxb);\n"
        "                    float dxy = 0.5f * (dxy0 + d_diff * fxb * fyb);\n"
        "                    float dxz = 0.5f * (dxz0 + d_diff * fxb * fzb);\n"
        "                    float gxn = (v0 - sv[sc][nb]) / p.dx;\n"
        "                    float gyn = 0.5f * (gy0 + (sv[sc][nb + 18u] - sv[sc][nb - 18u]) / (2.0f * p.dy));\n"
        "                    float gzn = 0.5f * (gz0 + (sv[sp][nb] - sv[sm][nb]) / (2.0f * p.dz));\n"
        "                    fxm = dxx * gxn + dxy * gyn + dxz * gzn;\n"
        "                }\n"
        "                if (gy + 1u < ny) {\n"
        "                    uint nb = tc + 18u;\n"
        "                    float fxb = sfx[sc][nb], fyb = sfy[sc][nb], fzb = sfz[sc][nb];\n"
        "                    float dyy = 0.5f * (dyy0 + p.d_perp + d_diff * fyb * fyb);\n"
        "                    float dxy = 0.5f * (dxy0 + d_diff * fxb * fyb);\n"
        "                    float dyz = 0.5f * (dyz0 + d_diff * fyb * fzb);\n"
        "                    float gyn = (sv[sc][nb] - v0) / p.dy;\n"
        "                    float gxn = 0.5f * (gx0 + (sv[sc][nb + 1u] - sv[sc][nb - 1u]) / (2.0f * p.dx));\n"
        "                    float gzn = 0.5f * (gz0 + (sv[sp][nb] - sv[sm][nb]) / (2.0f * p.dz));\n"
        "                    fyp = dxy * gxn + dyy * gyn + dyz * gzn;\n"
        "                }\n"
        "                if (gy > 0u) {\n"
        "                    uint nb = tc - 18u;\n"
        "                    float fxb = sfx[sc][nb], fyb = sfy[sc][nb], fzb = sfz[sc][nb];\n"
        "                    float dyy = 0.5f * (dyy0 + p.d_perp + d_diff * fyb * fyb);\n"
        "                    float dxy = 0.5f * (dxy0 + d_diff * fxb * fyb);\n"
        "                    float dyz = 0.5f * (dyz0 + d_diff * fyb * fzb);\n"
        "                    float gyn = (v0 - sv[sc][nb]) / p.dy;\n"
        "                    float gxn = 0.5f * (gx0 + (sv[sc][nb + 1u] - sv[sc][nb - 1u]) / (2.0f * p.dx));\n"
        "                    float gzn = 0.5f * (gz0 + (sv[sp][nb] - sv[sm][nb]) / (2.0f * p.dz));\n"
        "                    fym = dxy * gxn + dyy * gyn + dyz * gzn;\n"
        "                }\n"
        "                if (gz + 1u < nz) {\n"
        "                    float fxb = sfx[sp][tc], fyb = sfy[sp][tc], fzb = sfz[sp][tc];\n"
        "                    float dzz = 0.5f * (dzz0 + p.d_perp + d_diff * fzb * fzb);\n"
        "                    float dxz = 0.5f * (dxz0 + d_diff * fxb * fzb);\n"
        "                    float dyz = 0.5f * (dyz0 + d_diff * fyb * fzb);\n"
        "                    float gzn = (sv[sp][tc] - v0) / p.dz;\n"
        "                    float gxn = 0.5f * (gx0 + (sv[sp][tc + 1u] - sv[sp][tc - 1u]) / (2.0f * p.dx));\n"
        "                    float gyn = 0.5f * (gy0 + (sv[sp][tc + 18u] - sv[sp][tc - 18u]) / (2.0f * p.dy));\n"
        "                    fzp = dxz * gxn + dyz * gyn + dzz * gzn;\n"
        "                }\n"
        "                if (gz > 0u) {\n"
        "                    float fxb = sfx[sm][tc], fyb = sfy[sm][tc], fzb = sfz[sm][tc];\n"
        "                    float dzz = 0.5f * (dzz0 + p.d_perp + d_diff * fzb * fzb);\n"
        "                    float dxz = 0.5f * (dxz0 + d_diff * fxb * fzb);\n"
        "                    float dyz = 0.5f * (dyz0 + d_diff * fyb * fzb);\n"
        "                    float gzn = (v0 - sv[sm][tc]) / p.dz;\n"
        "                    float gxn = 0.5f * (gx0 + (sv[sm][tc + 1u] - sv[sm][tc - 1u]) / (2.0f * p.dx));\n"
        "                    float gyn = 0.5f * (gy0 + (sv[sm][tc + 18u] - sv[sm][tc - 18u]) / (2.0f * p.dy));\n"
        "                    fzm = dxz * gxn + dyz * gyn + dzz * gzn;\n"
        "                }\n"
        "                lap = (fxp - fxm) / p.dx + (fyp - fym) / p.dy + (fzp - fzm) / p.dz;\n"
        "            }\n"
        "            float f_ext = lap + (has_stim ? stim[idx] : 0.0f);\n"
        "            float i0 = cardiac_i_ion(v0, w0, p);\n"
        "            float v_mid = v0 + hdt * (i0 + f_ext);\n"
        "            float w_mid = cardiac_rl_w(v0, w0, hdt, p, lfl);\n"
        "            float i_mid = cardiac_i_ion(v_mid, w_mid, p);\n"
        "            float vn = v0 + p.dt * (i_mid + f_ext);\n"
        "            float wn = cardiac_rl_w(v_mid, w0, p.dt, p, lfl);\n"
        "            if (!isfinite(vn) || !isfinite(wn)) {\n"
        "                lfl |= BIO_ST_NONFINITE;\n"
        "                vn = 0.0f; wn = 0.0f;\n"
        "            }\n"
        "            v_nxt[idx] = vn;\n"
        "            w_nxt[idx] = wn;\n"
        "            if (has_act) {\n"
        "                if (v0 < p.v_act_thresh && vn >= p.v_act_thresh) {\n"
        "                    if (act_buf[idx] < 0.0f) {\n"
        "                        float frac = (p.v_act_thresh - v0) / (vn - v0);\n"
        "                        act_buf[idx] = t_prev + frac * p.dt;\n"
        "                    }\n"
        "                }\n"
        "                if (has_apd && v0 > p.v_rep_thresh && vn <= p.v_rep_thresh) {\n"
        "                    float ta = act_buf[idx];\n"
        "                    if (ta >= 0.0f && apd_buf[idx] <= 0.0f) {\n"
        "                        float frac = (v0 - p.v_rep_thresh) / (v0 - vn);\n"
        "                        float tr = t_prev + frac * p.dt;\n"
        "                        float apd = tr - ta;\n"
        "                        apd_buf[idx] = apd > 1e-6f ? apd : 1e-6f;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint tmp = sm; sm = sc; sc = sp; sp = tmp;\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "// === PILLAR 2: 1D Nonlinear Arterial Hemodynamics & 3-Element Windkessel ===\n"
        "static inline float hemo_wave_c(float a, float beta_2rho) {\n"
        "    return bio_sqrt(beta_2rho * bio_sqrt(a));\n"
        "}\n"
        "static inline float hemo_flux_q(float a, float q, float a0, float sq_a0, float beta_3rho) {\n"
        "    float sq_a = bio_sqrt(a);\n"
        "    float da = a - a0;\n"
        "    float pf = beta_3rho * (da * (a + sq_a * sq_a0 + a0)) / (sq_a + sq_a0);\n"
        "    return (q * q) / a + pf;\n"
        "}\n"
        "static inline float hemo_qin_param(float t, float q_mean, float q_amp, float period, float t_sys) {\n"
        "    if (q_amp == 0.0f) return q_mean;\n"
        "    float ph = t - period * floor(t / period);\n"
        "    if (ph < t_sys) {\n"
        "        float sv = sin(BIO_PI * ph / t_sys);\n"
        "        return q_mean + q_amp * sv * sv;\n"
        "    }\n"
        "    return q_mean;\n"
        "}\n"
        "static inline float hemo_inflow_bc(float q_bc, float a_int, float q_int,\n"
        "                                   float beta_2rho, thread uint &fl) {\n"
        "    float u0 = q_int / a_int;\n"
        "    float c0 = bio_sqrt(beta_2rho * bio_sqrt(a_int));\n"
        "    float w2 = u0 - 4.0f * c0;\n"
        "    float a = a_int;\n"
        "    for (uint it = 0u; it < 6u; it++) {\n"
        "        float c = bio_sqrt(beta_2rho * bio_sqrt(a));\n"
        "        float u = w2 + 4.0f * c;\n"
        "        float f = a * u - q_bc;\n"
        "        float dfv = u + c;\n"
        "        if (!isfinite(f) || !isfinite(dfv)) { fl |= BIO_ST_NONFINITE; break; }\n"
        "        if (!(dfv > 1e-12f)) { fl |= BIO_ST_RANGE; break; }\n"
        "        float step = f / dfv;\n"
        "        float an = a - step;\n"
        "        if (an < 0.05f * a_int) an = 0.05f * a_int;\n"
        "        a = an;\n"
        "        if (fabs(step) <= 1e-6f * a) break;\n"
        "    }\n"
        "    if (!isfinite(a)) { fl |= BIO_ST_NONFINITE; return a_int; }\n"
        "    if (!(a > 0.0f)) { fl |= BIO_ST_RANGE; return a_int; }\n"
        "    return a;\n"
        "}\n"
        "static inline float2 hemo_wk_bc(float a_int, float q_int, float a0, float sq_a0,\n"
        "                                float beta, float beta_2rho, float p_ext,\n"
        "                                float pw, float r1, thread uint &fl) {\n"
        "    float u_int = q_int / a_int;\n"
        "    float c_int = bio_sqrt(beta_2rho * bio_sqrt(a_int));\n"
        "    float w1 = u_int + 4.0f * c_int;\n"
        "    float p_diff = p_ext - pw;\n"
        "    float a = a_int;\n"
        "    for (uint it = 0u; it < 6u; it++) {\n"
        "        float sa = bio_sqrt(a);\n"
        "        float c = bio_sqrt(beta_2rho * sa);\n"
        "        float u = w1 - 4.0f * c;\n"
        "        float p_rel = beta * ((a - a0) / (sa + sq_a0));\n"
        "        float f = (p_diff + p_rel) - r1 * a * u;\n"
        "        float dfv = (0.5f * beta) / sa + r1 * (c - u);\n"
        "        if (!isfinite(f) || !isfinite(dfv)) { fl |= BIO_ST_NONFINITE; break; }\n"
        "        if (!(dfv > 1e-12f)) { fl |= BIO_ST_RANGE; break; }\n"
        "        float step = f / dfv;\n"
        "        float an = a - step;\n"
        "        if (an < 0.05f * a0) an = 0.05f * a0;\n"
        "        a = an;\n"
        "        if (fabs(step) <= 1e-6f * a) break;\n"
        "    }\n"
        "    float c = bio_sqrt(beta_2rho * bio_sqrt(a));\n"
        "    float q = a * (w1 - 4.0f * c);\n"
        "    if (!isfinite(a) || !isfinite(q)) { fl |= BIO_ST_NONFINITE; return float2(a_int, 0.0f); }\n"
        "    if (!(a > 0.0f)) { fl |= BIO_ST_RANGE; return float2(a_int, 0.0f); }\n"
        "    return float2(a, q);\n"
        "}\n"
        "\n"
        "template<uint MAX_C, uint TG>\n"
        "static inline void hemo_persistent_impl(\n"
        "    device const float *vessels,\n"
        "    device const float *area_in,\n"
        "    device const float *flow_in,\n"
        "    device const float *pw_in,\n"
        "    device const float *qwav_in,\n"
        "    device float *area_out,\n"
        "    device float *flow_out,\n"
        "    device float *press_out,\n"
        "    device float *pw_out,\n"
        "    device float *metrics_out,\n"
        "    device BiomedStat *st,\n"
        "    constant BioHemoP &p,\n"
        "    uint tgid, uint tid,\n"
        "    threadgroup float *s_a, threadgroup float *s_q,\n"
        "    threadgroup float *s_at, threadgroup float *s_qt,\n"
        "    threadgroup float *s_sa, threadgroup float *s_sq,\n"
        "    threadgroup atomic_uint *tg_fl, threadgroup float *s_vp,\n"
        "    threadgroup float *s_bc, threadgroup float2 *s_acc)\n"
        "{\n"
        "    const uint v = p.v0 + tgid;\n"
        "    if (v >= p.v1) return;\n"
        "    const uint nc = p.n_cells;\n"
        "    const uint ns = p.n_steps;\n"
        "    const bool has_pwin = (p.mask & 1u) != 0u;\n"
        "    const bool has_qwav = (p.mask & 2u) != 0u;\n"
        "    const bool has_pwout = (p.mask & 4u) != 0u;\n"
        "    const bool has_met = (p.mask & 8u) != 0u;\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        atomic_store_explicit(tg_fl, 0u, memory_order_relaxed);\n"
        "        s_acc[0] = float2(0.0f, 0.0f);\n"
        "        s_acc[1] = float2(0.0f, 0.0f);\n"
        "        s_acc[2] = float2(0.0f, 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint lfl = 0u;\n"
        "    if (tid < 8u) {\n"
        "        float x = vessels[v * 8u + tid];\n"
        "        s_vp[tid] = x;\n"
        "        if (!isfinite(x)) lfl |= BIO_ST_NONFINITE;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float pwi = has_pwin ? pw_in[v] : vessels[v * 8u + 5u];\n"
        "        if (!isfinite(pwi)) lfl |= BIO_ST_NONFINITE;\n"
        "        s_bc[4] = pwi;\n"
        "    }\n"
        "    uint base = v * nc;\n"
        "    for (uint i = tid; i < nc; i += TG) {\n"
        "        float ai = area_in[base + i];\n"
        "        float qi = flow_in[base + i];\n"
        "        if (!isfinite(ai) || !isfinite(qi)) lfl |= BIO_ST_NONFINITE;\n"
        "        else if (!(ai > 0.0f)) lfl |= BIO_ST_RANGE;\n"
        "        s_a[i] = ai; s_q[i] = qi;\n"
        "    }\n"
        "    if (has_qwav) {\n"
        "        uint wb = v * ns;\n"
        "        for (uint s = tid; s < ns; s += TG) {\n"
        "            if (!isfinite(qwav_in[wb + s])) lfl |= BIO_ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    if (lfl != 0u) atomic_fetch_or_explicit(tg_fl, lfl, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (tid == 0u && atomic_load_explicit(tg_fl, memory_order_relaxed) == 0u) {\n"
        "        float a0 = s_vp[0], beta = s_vp[1], r1 = s_vp[2], r2 = s_vp[3], cw = s_vp[4];\n"
        "        if (!(a0 > 0.0f) || !(beta > 0.0f) || r1 < 0.0f || !(r2 > 0.0f) || !(cw > 0.0f) ||\n"
        "            !isfinite(beta / (2.0f * p.rho)) || !isfinite(r2 * cw) ||\n"
        "            !(r2 * cw > 0.0f) || !isfinite(1.0f / (r2 * cw))) {\n"
        "            atomic_fetch_or_explicit(tg_fl, BIO_ST_RANGE, memory_order_relaxed);\n"
        "        }\n"
        "        if (has_met) {\n"
        "            float2 vi = float2(0.0f, 0.0f);\n"
        "            for (uint i = 0u; i < nc; i++) vi = df_add(vi, float2(s_a[i] * p.dx, 0.0f));\n"
        "            s_acc[0] = vi;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint init_fl = atomic_load_explicit(tg_fl, memory_order_relaxed);\n"
        "    if (init_fl != 0u) {\n"
        "        if (tid == 0u) bio_set_flag(st, init_fl);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    const float a0 = s_vp[0], beta = s_vp[1], r1 = s_vp[2], r2 = s_vp[3];\n"
        "    const float cw = s_vp[4], p_out = s_vp[5], q_mean = s_vp[6], q_amp = s_vp[7];\n"
        "    const float sq_a0 = bio_sqrt(a0);\n"
        "    const float beta_2rho = beta / (2.0f * p.rho);\n"
        "    const float beta_3rho = beta / (3.0f * p.rho);\n"
        "    const float dt_dx = p.dt / p.dx;\n"
        "\n"
        "    for (uint s = 0u; s < ns; s++) {\n"
        "        float q_bc = has_qwav ? qwav_in[v * ns + s]\n"
        "                              : hemo_qin_param(float(s) * p.dt, q_mean, q_amp, p.period, p.t_sys);\n"
        "        float qout0 = 0.0f;\n"
        "        if (MAX_C == TG) {\n"
        "            float a_b = (tid < nc) ? s_a[tid] : a0;\n"
        "            float q_b = (tid < nc) ? s_q[tid] : 0.0f;\n"
        "            for (uint stg = 0u; stg < 2u; stg++) {\n"
        "                if (tid == 0u) {\n"
        "                    uint bfl = 0u;\n"
        "                    float a_in = hemo_inflow_bc(q_bc, s_a[0], s_q[0], beta_2rho, bfl);\n"
        "                    s_bc[0] = a_in; s_bc[1] = q_bc;\n"
        "                    if (bfl != 0u) atomic_fetch_or_explicit(tg_fl, bfl, memory_order_relaxed);\n"
        "                } else if (tid == 1u) {\n"
        "                    uint bfl = 0u;\n"
        "                    float pw_cur = (stg == 0u) ? s_bc[4] : s_bc[5];\n"
        "                    float2 wk = hemo_wk_bc(s_a[nc - 1u], s_q[nc - 1u], a0, sq_a0, beta,\n"
        "                                           beta_2rho, p.p_ext, pw_cur, r1, bfl);\n"
        "                    s_bc[2] = wk.x; s_bc[3] = wk.y;\n"
        "                    float dpw = p.dt * (wk.y - (pw_cur - p_out) / r2) / cw;\n"
        "                    if (stg == 0u) {\n"
        "                        s_bc[5] = s_bc[4] + dpw;\n"
        "                        qout0 = wk.y;\n"
        "                    } else {\n"
        "                        s_bc[4] = 0.5f * (s_bc[4] + s_bc[5] + dpw);\n"
        "                        if (has_met) {\n"
        "                            float dv = 0.5f * p.dt * ((q_bc - qout0) + (q_bc - wk.y));\n"
        "                            s_acc[1] = df_add(s_acc[1], float2(dv, 0.0f));\n"
        "                            s_acc[2] = df_add(s_acc[2], float2(pw_cur + r1 * wk.y, 0.0f));\n"
        "                        }\n"
        "                    }\n"
        "                    if (!isfinite(s_bc[4]) || !isfinite(s_bc[5])) bfl |= BIO_ST_NONFINITE;\n"
        "                    if (bfl != 0u) atomic_fetch_or_explicit(tg_fl, bfl, memory_order_relaxed);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint sfl = atomic_load_explicit(tg_fl, memory_order_relaxed);\n"
        "                if (sfl != 0u) {\n"
        "                    if (tid == 0u) bio_set_flag(st, sfl);\n"
        "                    return;\n"
        "                }\n"
        "                float a_in = s_bc[0], q_in = s_bc[1], a_out = s_bc[2], q_out = s_bc[3];\n"
        "                float ac_i = 0.0f, qc_i = 0.0f;\n"
        "                if (tid < nc) {\n"
        "                    ac_i = s_a[tid]; qc_i = s_q[tid];\n"
        "                    float am = (tid == 0u) ? a_in : s_a[tid - 1u];\n"
        "                    float ap = (tid + 1u == nc) ? a_out : s_a[tid + 1u];\n"
        "                    float qm = (tid == 0u) ? q_in : s_q[tid - 1u];\n"
        "                    float qp = (tid + 1u == nc) ? q_out : s_q[tid + 1u];\n"
        "                    s_sa[tid] = bio_minmod(ac_i - am, ap - ac_i);\n"
        "                    s_sq[tid] = bio_minmod(qc_i - qm, qp - qc_i);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float fa_r = 0.0f, fq_r = 0.0f;\n"
        "                if (tid < nc) {\n"
        "                    if (tid + 1u == nc) {\n"
        "                        fa_r = q_out;\n"
        "                        fq_r = hemo_flux_q(a_out, q_out, a0, sq_a0, beta_3rho);\n"
        "                    } else {\n"
        "                        float al = ac_i + 0.5f * s_sa[tid];\n"
        "                        float ql = qc_i + 0.5f * s_sq[tid];\n"
        "                        float ar = s_a[tid + 1u] - 0.5f * s_sa[tid + 1u];\n"
        "                        float qr = s_q[tid + 1u] - 0.5f * s_sq[tid + 1u];\n"
        "                        float sl = fabs(ql / al) + hemo_wave_c(al, beta_2rho);\n"
        "                        float sr = fabs(qr / ar) + hemo_wave_c(ar, beta_2rho);\n"
        "                        float sm = sl > sr ? sl : sr;\n"
        "                        fa_r = 0.5f * (ql + qr) - 0.5f * sm * (ar - al);\n"
        "                        fq_r = 0.5f * (hemo_flux_q(al, ql, a0, sq_a0, beta_3rho) +\n"
        "                                       hemo_flux_q(ar, qr, a0, sq_a0, beta_3rho)) -\n"
        "                               0.5f * sm * (qr - ql);\n"
        "                    }\n"
        "                    s_at[tid] = fa_r;\n"
        "                    s_qt[tid] = fq_r;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint cfl = 0u;\n"
        "                if (tid < nc) {\n"
        "                    float fa_l = (tid == 0u) ? q_in : s_at[tid - 1u];\n"
        "                    float fq_l = (tid == 0u) ? hemo_flux_q(a_in, q_in, a0, sq_a0, beta_3rho) : s_qt[tid - 1u];\n"
        "                    float da = -dt_dx * (fa_r - fa_l);\n"
        "                    float dq = -dt_dx * (fq_r - fq_l) - p.dt * p.kr * (qc_i / ac_i);\n"
        "                    float an = (stg == 0u) ? (ac_i + da) : (0.5f * (a_b + ac_i + da));\n"
        "                    float qn = (stg == 0u) ? (qc_i + dq) : (0.5f * (q_b + qc_i + dq));\n"
        "                    if (!isfinite(an) || !isfinite(qn)) { cfl |= BIO_ST_NONFINITE; an = a0; qn = 0.0f; }\n"
        "                    else if (!(an > 0.0f)) { cfl |= BIO_ST_RANGE; an = a0; qn = 0.0f; }\n"
        "                    s_a[tid] = an;\n"
        "                    s_q[tid] = qn;\n"
        "                }\n"
        "                if (cfl != 0u) atomic_fetch_or_explicit(tg_fl, cfl, memory_order_relaxed);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint ufl = atomic_load_explicit(tg_fl, memory_order_relaxed);\n"
        "                if (ufl != 0u) {\n"
        "                    if (tid == 0u) bio_set_flag(st, ufl);\n"
        "                    return;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint stg = 0u; stg < 2u; stg++) {\n"
        "                threadgroup float *ac = (stg == 0u) ? s_a : s_at;\n"
        "                threadgroup float *qc = (stg == 0u) ? s_q : s_qt;\n"
        "                threadgroup float *ad = (stg == 0u) ? s_at : s_a;\n"
        "                threadgroup float *qd = (stg == 0u) ? s_qt : s_q;\n"
        "\n"
        "                if (tid == 0u) {\n"
        "                    uint bfl = 0u;\n"
        "                    float a_in = hemo_inflow_bc(q_bc, ac[0], qc[0], beta_2rho, bfl);\n"
        "                    s_bc[0] = a_in; s_bc[1] = q_bc;\n"
        "                    if (bfl != 0u) atomic_fetch_or_explicit(tg_fl, bfl, memory_order_relaxed);\n"
        "                } else if (tid == 1u) {\n"
        "                    uint bfl = 0u;\n"
        "                    float pw_cur = (stg == 0u) ? s_bc[4] : s_bc[5];\n"
        "                    float2 wk = hemo_wk_bc(ac[nc - 1u], qc[nc - 1u], a0, sq_a0, beta,\n"
        "                                           beta_2rho, p.p_ext, pw_cur, r1, bfl);\n"
        "                    s_bc[2] = wk.x; s_bc[3] = wk.y;\n"
        "                    float dpw = p.dt * (wk.y - (pw_cur - p_out) / r2) / cw;\n"
        "                    if (stg == 0u) {\n"
        "                        s_bc[5] = s_bc[4] + dpw;\n"
        "                        qout0 = wk.y;\n"
        "                    } else {\n"
        "                        s_bc[4] = 0.5f * (s_bc[4] + s_bc[5] + dpw);\n"
        "                        if (has_met) {\n"
        "                            float dv = 0.5f * p.dt * ((q_bc - qout0) + (q_bc - wk.y));\n"
        "                            s_acc[1] = df_add(s_acc[1], float2(dv, 0.0f));\n"
        "                            s_acc[2] = df_add(s_acc[2], float2(pw_cur + r1 * wk.y, 0.0f));\n"
        "                        }\n"
        "                    }\n"
        "                    if (!isfinite(s_bc[4]) || !isfinite(s_bc[5])) bfl |= BIO_ST_NONFINITE;\n"
        "                    if (bfl != 0u) atomic_fetch_or_explicit(tg_fl, bfl, memory_order_relaxed);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint sfl = atomic_load_explicit(tg_fl, memory_order_relaxed);\n"
        "                if (sfl != 0u) {\n"
        "                    if (tid == 0u) bio_set_flag(st, sfl);\n"
        "                    return;\n"
        "                }\n"
        "\n"
        "                float a_in = s_bc[0], q_in = s_bc[1], a_out = s_bc[2], q_out = s_bc[3];\n"
        "                for (uint i = tid; i < nc; i += TG) {\n"
        "                    float am = (i == 0u) ? a_in : ac[i - 1u];\n"
        "                    float ap = (i + 1u == nc) ? a_out : ac[i + 1u];\n"
        "                    float qm = (i == 0u) ? q_in : qc[i - 1u];\n"
        "                    float qp = (i + 1u == nc) ? q_out : qc[i + 1u];\n"
        "                    s_sa[i] = bio_minmod(ac[i] - am, ap - ac[i]);\n"
        "                    s_sq[i] = bio_minmod(qc[i] - qm, qp - qc[i]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                uint cfl = 0u;\n"
        "                for (uint i = tid; i < nc; i += TG) {\n"
        "                    float fa_l, fq_l, fa_r, fq_r;\n"
        "                    if (i == 0u) {\n"
        "                        fa_l = q_in;\n"
        "                        fq_l = hemo_flux_q(a_in, q_in, a0, sq_a0, beta_3rho);\n"
        "                    } else {\n"
        "                        float al = ac[i - 1u] + 0.5f * s_sa[i - 1u];\n"
        "                        float ql = qc[i - 1u] + 0.5f * s_sq[i - 1u];\n"
        "                        float ar = ac[i] - 0.5f * s_sa[i];\n"
        "                        float qr = qc[i] - 0.5f * s_sq[i];\n"
        "                        float sl = fabs(ql / al) + hemo_wave_c(al, beta_2rho);\n"
        "                        float sr = fabs(qr / ar) + hemo_wave_c(ar, beta_2rho);\n"
        "                        float sm = sl > sr ? sl : sr;\n"
        "                        fa_l = 0.5f * (ql + qr) - 0.5f * sm * (ar - al);\n"
        "                        fq_l = 0.5f * (hemo_flux_q(al, ql, a0, sq_a0, beta_3rho) +\n"
        "                                       hemo_flux_q(ar, qr, a0, sq_a0, beta_3rho)) -\n"
        "                               0.5f * sm * (qr - ql);\n"
        "                    }\n"
        "                    if (i + 1u == nc) {\n"
        "                        fa_r = q_out;\n"
        "                        fq_r = hemo_flux_q(a_out, q_out, a0, sq_a0, beta_3rho);\n"
        "                    } else {\n"
        "                        float al = ac[i] + 0.5f * s_sa[i];\n"
        "                        float ql = qc[i] + 0.5f * s_sq[i];\n"
        "                        float ar = ac[i + 1u] - 0.5f * s_sa[i + 1u];\n"
        "                        float qr = qc[i + 1u] - 0.5f * s_sq[i + 1u];\n"
        "                        float sl = fabs(ql / al) + hemo_wave_c(al, beta_2rho);\n"
        "                        float sr = fabs(qr / ar) + hemo_wave_c(ar, beta_2rho);\n"
        "                        float sm = sl > sr ? sl : sr;\n"
        "                        fa_r = 0.5f * (ql + qr) - 0.5f * sm * (ar - al);\n"
        "                        fq_r = 0.5f * (hemo_flux_q(al, ql, a0, sq_a0, beta_3rho) +\n"
        "                                       hemo_flux_q(ar, qr, a0, sq_a0, beta_3rho)) -\n"
        "                               0.5f * sm * (qr - ql);\n"
        "                    }\n"
        "                    float da = -dt_dx * (fa_r - fa_l);\n"
        "                    float dq = -dt_dx * (fq_r - fq_l) - p.dt * p.kr * (qc[i] / ac[i]);\n"
        "                    float an = (stg == 0u) ? (ac[i] + da) : (0.5f * (s_a[i] + ac[i] + da));\n"
        "                    float qn = (stg == 0u) ? (qc[i] + dq) : (0.5f * (s_q[i] + qc[i] + dq));\n"
        "                    if (!isfinite(an) || !isfinite(qn)) { cfl |= BIO_ST_NONFINITE; an = a0; qn = 0.0f; }\n"
        "                    else if (!(an > 0.0f)) { cfl |= BIO_ST_RANGE; an = a0; qn = 0.0f; }\n"
        "                    ad[i] = an;\n"
        "                    qd[i] = qn;\n"
        "                }\n"
        "                if (cfl != 0u) atomic_fetch_or_explicit(tg_fl, cfl, memory_order_relaxed);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint ufl = atomic_load_explicit(tg_fl, memory_order_relaxed);\n"
        "                if (ufl != 0u) {\n"
        "                    if (tid == 0u) bio_set_flag(st, ufl);\n"
        "                    return;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    uint ofl = 0u;\n"
        "    for (uint i = tid; i < nc; i += TG) {\n"
        "        float ai = s_a[i], qi = s_q[i];\n"
        "        float sq_a = bio_sqrt(ai);\n"
        "        float pr = p.p_ext + beta * ((ai - a0) / (sq_a + sq_a0));\n"
        "        if (!isfinite(ai) || !isfinite(qi) || !isfinite(pr)) ofl |= BIO_ST_NONFINITE;\n"
        "        area_out[base + i] = ai;\n"
        "        flow_out[base + i] = qi;\n"
        "        press_out[base + i] = pr;\n"
        "    }\n"
        "    if (ofl != 0u) atomic_fetch_or_explicit(tg_fl, ofl, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint efl = atomic_load_explicit(tg_fl, memory_order_relaxed);\n"
        "        if (has_pwout) {\n"
        "            pw_out[v] = s_bc[4];\n"
        "            if (!isfinite(s_bc[4])) efl |= BIO_ST_NONFINITE;\n"
        "        }\n"
        "        if (has_met) {\n"
        "            float2 vf = float2(0.0f, 0.0f);\n"
        "            for (uint i = 0u; i < nc; i++) vf = df_add(vf, float2(s_a[i] * p.dx, 0.0f));\n"
        "            float m0 = s_acc[0].x, m1 = vf.x, m2 = s_acc[1].x, m3 = s_acc[2].x / float(ns);\n"
        "            metrics_out[v * 4u + 0u] = m0;\n"
        "            metrics_out[v * 4u + 1u] = m1;\n"
        "            metrics_out[v * 4u + 2u] = m2;\n"
        "            metrics_out[v * 4u + 3u] = m3;\n"
        "            if (!isfinite(m0) || !isfinite(m1) || !isfinite(m2) || !isfinite(m3)) {\n"
        "                efl |= BIO_ST_NONFINITE;\n"
        "            }\n"
        "        }\n"
        "        if (efl != 0u) bio_set_flag(st, efl);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_hemo_tg128(\n"
        "    device const float *vessels [[buffer(0)]],\n"
        "    device const float *area_in [[buffer(1)]],\n"
        "    device const float *flow_in [[buffer(2)]],\n"
        "    device const float *pw_in [[buffer(3)]],\n"
        "    device const float *qwav_in [[buffer(4)]],\n"
        "    device float *area_out [[buffer(5)]],\n"
        "    device float *flow_out [[buffer(6)]],\n"
        "    device float *press_out [[buffer(7)]],\n"
        "    device float *pw_out [[buffer(8)]],\n"
        "    device float *metrics_out [[buffer(9)]],\n"
        "    device BiomedStat *st [[buffer(10)]],\n"
        "    constant BioHemoP &p [[buffer(11)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float s_a[128], s_q[128], s_at[128], s_qt[128], s_sa[128], s_sq[128];\n"
        "    threadgroup atomic_uint tg_fl;\n"
        "    threadgroup float s_vp[8], s_bc[6];\n"
        "    threadgroup float2 s_acc[3];\n"
        "    hemo_persistent_impl<128u, 128u>(\n"
        "        vessels, area_in, flow_in, pw_in, qwav_in,\n"
        "        area_out, flow_out, press_out, pw_out, metrics_out,\n"
        "        st, p, tgid, tid, s_a, s_q, s_at, s_qt, s_sa, s_sq,\n"
        "        &tg_fl, s_vp, s_bc, s_acc);\n"
        "}\n"
        "\n"
        "kernel void k_hemo_tg256(\n"
        "    device const float *vessels [[buffer(0)]],\n"
        "    device const float *area_in [[buffer(1)]],\n"
        "    device const float *flow_in [[buffer(2)]],\n"
        "    device const float *pw_in [[buffer(3)]],\n"
        "    device const float *qwav_in [[buffer(4)]],\n"
        "    device float *area_out [[buffer(5)]],\n"
        "    device float *flow_out [[buffer(6)]],\n"
        "    device float *press_out [[buffer(7)]],\n"
        "    device float *pw_out [[buffer(8)]],\n"
        "    device float *metrics_out [[buffer(9)]],\n"
        "    device BiomedStat *st [[buffer(10)]],\n"
        "    constant BioHemoP &p [[buffer(11)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float s_a[256], s_q[256], s_at[256], s_qt[256], s_sa[256], s_sq[256];\n"
        "    threadgroup atomic_uint tg_fl;\n"
        "    threadgroup float s_vp[8], s_bc[6];\n"
        "    threadgroup float2 s_acc[3];\n"
        "    hemo_persistent_impl<256u, 256u>(\n"
        "        vessels, area_in, flow_in, pw_in, qwav_in,\n"
        "        area_out, flow_out, press_out, pw_out, metrics_out,\n"
        "        st, p, tgid, tid, s_a, s_q, s_at, s_qt, s_sa, s_sq,\n"
        "        &tg_fl, s_vp, s_bc, s_acc);\n"
        "}\n"
        "\n"
        "kernel void k_hemo_tg1024(\n"
        "    device const float *vessels [[buffer(0)]],\n"
        "    device const float *area_in [[buffer(1)]],\n"
        "    device const float *flow_in [[buffer(2)]],\n"
        "    device const float *pw_in [[buffer(3)]],\n"
        "    device const float *qwav_in [[buffer(4)]],\n"
        "    device float *area_out [[buffer(5)]],\n"
        "    device float *flow_out [[buffer(6)]],\n"
        "    device float *press_out [[buffer(7)]],\n"
        "    device float *pw_out [[buffer(8)]],\n"
        "    device float *metrics_out [[buffer(9)]],\n"
        "    device BiomedStat *st [[buffer(10)]],\n"
        "    constant BioHemoP &p [[buffer(11)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float s_a[1024], s_q[1024], s_at[1024], s_qt[1024], s_sa[1024], s_sq[1024];\n"
        "    threadgroup atomic_uint tg_fl;\n"
        "    threadgroup float s_vp[8], s_bc[6];\n"
        "    threadgroup float2 s_acc[3];\n"
        "    hemo_persistent_impl<1024u, 256u>(\n"
        "        vessels, area_in, flow_in, pw_in, qwav_in,\n"
        "        area_out, flow_out, press_out, pw_out, metrics_out,\n"
        "        st, p, tgid, tid, s_a, s_q, s_at, s_qt, s_sa, s_sq,\n"
        "        &tg_fl, s_vp, s_bc, s_acc);\n"
        "}\n"
        "\n"
        "// Large-vessel (n_cells > 1024) single-CB multi-pass fallback\n"
        "kernel void k_hemo_lg_init(\n"
        "    device const float *vessels [[buffer(0)]],\n"
        "    device const float *area_in [[buffer(1)]],\n"
        "    device const float *flow_in [[buffer(2)]],\n"
        "    device const float *pw_in [[buffer(3)]],\n"
        "    device const float *qwav_in [[buffer(4)]],\n"
        "    device float *area_cur [[buffer(5)]],\n"
        "    device float *flow_cur [[buffer(6)]],\n"
        "    device float *vaux [[buffer(7)]],\n"
        "    device BiomedStat *st [[buffer(8)]],\n"
        "    constant BioHemoP &p [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint v = p.v0 + tgid;\n"
        "    if (v >= p.v1) return;\n"
        "    uint nc = p.n_cells, ns = p.n_steps;\n"
        "    bool has_pwin = (p.mask & 1u) != 0u;\n"
        "    bool has_qwav = (p.mask & 2u) != 0u;\n"
        "    uint lfl = 0u;\n"
        "    if (tid == 0u) {\n"
        "        float vp[8];\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            vp[k] = vessels[v * 8u + k];\n"
        "            if (!isfinite(vp[k])) lfl |= BIO_ST_NONFINITE;\n"
        "        }\n"
        "        float pwi = has_pwin ? pw_in[v] : vp[5];\n"
        "        if (!isfinite(pwi)) lfl |= BIO_ST_NONFINITE;\n"
        "        if (lfl == 0u) {\n"
        "            if (!(vp[0] > 0.0f) || !(vp[1] > 0.0f) || vp[2] < 0.0f || !(vp[3] > 0.0f) ||\n"
        "                !(vp[4] > 0.0f) || !isfinite(vp[1] / (2.0f * p.rho)) ||\n"
        "                !isfinite(vp[3] * vp[4]) || !(vp[3] * vp[4] > 0.0f) ||\n"
        "                !isfinite(1.0f / (vp[3] * vp[4]))) {\n"
        "                lfl |= BIO_ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        uint ab = tgid * 10u;\n"
        "        vaux[ab + 4u] = pwi;\n"
        "        vaux[ab + 5u] = pwi;\n"
        "        vaux[ab + 6u] = 0.0f;\n"
        "        vaux[ab + 7u] = 0.0f;\n"
        "        vaux[ab + 8u] = 0.0f;\n"
        "        vaux[ab + 9u] = 0.0f;\n"
        "    }\n"
        "    uint base = v * nc;\n"
        "    uint dbase = tgid * nc;\n"
        "    float2 lv = float2(0.0f, 0.0f);\n"
        "    for (uint i = tid; i < nc; i += 256u) {\n"
        "        float ai = area_in[base + i], qi = flow_in[base + i];\n"
        "        if (!isfinite(ai) || !isfinite(qi)) lfl |= BIO_ST_NONFINITE;\n"
        "        else if (!(ai > 0.0f)) lfl |= BIO_ST_RANGE;\n"
        "        area_cur[dbase + i] = ai;\n"
        "        flow_cur[dbase + i] = qi;\n"
        "        lv = df_add(lv, float2(ai * p.dx, 0.0f));\n"
        "    }\n"
        "    if (has_qwav) {\n"
        "        for (uint s = tid; s < ns; s += 256u) {\n"
        "            if (!isfinite(qwav_in[v * ns + s])) lfl |= BIO_ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 s_vi[256];\n"
        "    s_vi[tid] = lv;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) s_vi[tid] = df_add(s_vi[tid], s_vi[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) vaux[tgid * 10u + 6u] = s_vi[0].x;\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "kernel void k_hemo_lg_bc_slopes(\n"
        "    device const float *vessels [[buffer(0)]],\n"
        "    device const float *qwav_in [[buffer(1)]],\n"
        "    device const float *a_cur [[buffer(2)]],\n"
        "    device const float *q_cur [[buffer(3)]],\n"
        "    device float *vaux [[buffer(4)]],\n"
        "    device float *sa_out [[buffer(5)]],\n"
        "    device float *sq_out [[buffer(6)]],\n"
        "    device BiomedStat *st [[buffer(7)]],\n"
        "    constant BioHemoP &p [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = bio_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint v = p.v0 + tgid;\n"
        "    if (v >= p.v1) return;\n"
        "    uint nc = p.n_cells;\n"
        "    uint dbase = tgid * nc;\n"
        "    uint ab = tgid * 10u;\n"
        "    threadgroup float sbc[4];\n"
        "    threadgroup uint tg_bfl;\n"
        "    if (tid == 0u) {\n"
        "        float a0 = vessels[v * 8u + 0u], beta = vessels[v * 8u + 1u];\n"
        "        float r1 = vessels[v * 8u + 2u], r2 = vessels[v * 8u + 3u];\n"
        "        float cw = vessels[v * 8u + 4u], p_out = vessels[v * 8u + 5u];\n"
        "        float q_mean = vessels[v * 8u + 6u], q_amp = vessels[v * 8u + 7u];\n"
        "        bool has_qwav = (p.mask & 2u) != 0u;\n"
        "        float q_bc = has_qwav ? qwav_in[v * p.n_steps + p.step]\n"
        "                              : hemo_qin_param(float(p.step) * p.dt, q_mean, q_amp, p.period, p.t_sys);\n"
        "        float sq_a0 = bio_sqrt(a0), b2r = beta / (2.0f * p.rho);\n"
        "        uint bfl = 0u;\n"
        "        float pw_cur = (p.stage == 0u) ? vaux[ab + 4u] : vaux[ab + 5u];\n"
        "        float a_in = hemo_inflow_bc(q_bc, a_cur[dbase], q_cur[dbase], b2r, bfl);\n"
        "        float2 wk = hemo_wk_bc(a_cur[dbase + nc - 1u], q_cur[dbase + nc - 1u],\n"
        "                               a0, sq_a0, beta, b2r, p.p_ext, pw_cur, r1, bfl);\n"
        "        sbc[0] = a_in; sbc[1] = q_bc; sbc[2] = wk.x; sbc[3] = wk.y;\n"
        "        vaux[ab + 0u] = a_in; vaux[ab + 1u] = q_bc;\n"
        "        vaux[ab + 2u] = wk.x; vaux[ab + 3u] = wk.y;\n"
        "        float dpw = p.dt * (wk.y - (pw_cur - p_out) / r2) / cw;\n"
        "        if (p.stage == 0u) {\n"
        "            vaux[ab + 5u] = vaux[ab + 4u] + dpw;\n"
        "            vaux[ab + 9u] = wk.y;\n"
        "        } else {\n"
        "            vaux[ab + 4u] = 0.5f * (vaux[ab + 4u] + vaux[ab + 5u] + dpw);\n"
        "            float dv = 0.5f * p.dt * ((q_bc - vaux[ab + 9u]) + (q_bc - wk.y));\n"
        "            vaux[ab + 7u] += dv;\n"
        "            vaux[ab + 8u] += pw_cur + r1 * wk.y;\n"
        "        }\n"
        "        if (!isfinite(vaux[ab + 4u]) || !isfinite(vaux[ab + 5u])) bfl |= BIO_ST_NONFINITE;\n"
        "        tg_bfl = bfl;\n"
        "        if (bfl != 0u) bio_set_flag(st, bfl);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_bfl != 0u) return;\n"
        "\n"
        "    float a_in = sbc[0], q_in = sbc[1], a_out = sbc[2], q_out = sbc[3];\n"
        "    for (uint i = tid; i < nc; i += 256u) {\n"
        "        float ac = a_cur[dbase + i], qc = q_cur[dbase + i];\n"
        "        float am = (i == 0u) ? a_in : a_cur[dbase + i - 1u];\n"
        "        float ap = (i + 1u == nc) ? a_out : a_cur[dbase + i + 1u];\n"
        "        float qm = (i == 0u) ? q_in : q_cur[dbase + i - 1u];\n"
        "        float qp = (i + 1u == nc) ? q_out : q_cur[dbase + i + 1u];\n"
        "        sa_out[dbase + i] = bio_minmod(ac - am, ap - ac);\n"
        "        sq_out[dbase + i] = bio_minmod(qc - qm, qp - qc);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_hemo_lg_stage(\n"
        "    device const float *vessels [[buffer(0)]],\n"
        "    device const float *a_base [[buffer(1)]],\n"
        "    device const float *q_base [[buffer(2)]],\n"
        "    device const float *a_cur [[buffer(3)]],\n"
        "    device const float *q_cur [[buffer(4)]],\n"
        "    device const float *sa_in [[buffer(5)]],\n"
        "    device const float *sq_in [[buffer(6)]],\n"
        "    device const float *vaux [[buffer(7)]],\n"
        "    device float *a_dst [[buffer(8)]],\n"
        "    device float *q_dst [[buffer(9)]],\n"
        "    device BiomedStat *st [[buffer(10)]],\n"
        "    constant BioHemoP &p [[buffer(11)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = bio_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint v = p.v0 + tgid;\n"
        "    if (v >= p.v1) return;\n"
        "    uint nc = p.n_cells, dbase = tgid * nc, ab = tgid * 10u;\n"
        "    float a0 = vessels[v * 8u + 0u], beta = vessels[v * 8u + 1u];\n"
        "    float sq_a0 = bio_sqrt(a0), b2r = beta / (2.0f * p.rho), b3r = beta / (3.0f * p.rho);\n"
        "    float dt_dx = p.dt / p.dx;\n"
        "    float a_in = vaux[ab + 0u], q_in = vaux[ab + 1u];\n"
        "    float a_out = vaux[ab + 2u], q_out = vaux[ab + 3u];\n"
        "    uint lfl = 0u;\n"
        "    for (uint i = tid; i < nc; i += 256u) {\n"
        "        float fa_l, fq_l, fa_r, fq_r;\n"
        "        if (i == 0u) {\n"
        "            fa_l = q_in;\n"
        "            fq_l = hemo_flux_q(a_in, q_in, a0, sq_a0, b3r);\n"
        "        } else {\n"
        "            float al = a_cur[dbase + i - 1u] + 0.5f * sa_in[dbase + i - 1u];\n"
        "            float ql = q_cur[dbase + i - 1u] + 0.5f * sq_in[dbase + i - 1u];\n"
        "            float ar = a_cur[dbase + i] - 0.5f * sa_in[dbase + i];\n"
        "            float qr = q_cur[dbase + i] - 0.5f * sq_in[dbase + i];\n"
        "            float sl = fabs(ql / al) + hemo_wave_c(al, b2r);\n"
        "            float sr = fabs(qr / ar) + hemo_wave_c(ar, b2r);\n"
        "            float sm = sl > sr ? sl : sr;\n"
        "            fa_l = 0.5f * (ql + qr) - 0.5f * sm * (ar - al);\n"
        "            fq_l = 0.5f * (hemo_flux_q(al, ql, a0, sq_a0, b3r) +\n"
        "                           hemo_flux_q(ar, qr, a0, sq_a0, b3r)) -\n"
        "                   0.5f * sm * (qr - ql);\n"
        "        }\n"
        "        if (i + 1u == nc) {\n"
        "            fa_r = q_out;\n"
        "            fq_r = hemo_flux_q(a_out, q_out, a0, sq_a0, b3r);\n"
        "        } else {\n"
        "            float al = a_cur[dbase + i] + 0.5f * sa_in[dbase + i];\n"
        "            float ql = q_cur[dbase + i] + 0.5f * sq_in[dbase + i];\n"
        "            float ar = a_cur[dbase + i + 1u] - 0.5f * sa_in[dbase + i + 1u];\n"
        "            float qr = q_cur[dbase + i + 1u] - 0.5f * sq_in[dbase + i + 1u];\n"
        "            float sl = fabs(ql / al) + hemo_wave_c(al, b2r);\n"
        "            float sr = fabs(qr / ar) + hemo_wave_c(ar, b2r);\n"
        "            float sm = sl > sr ? sl : sr;\n"
        "            fa_r = 0.5f * (ql + qr) - 0.5f * sm * (ar - al);\n"
        "            fq_r = 0.5f * (hemo_flux_q(al, ql, a0, sq_a0, b3r) +\n"
        "                           hemo_flux_q(ar, qr, a0, sq_a0, b3r)) -\n"
        "                   0.5f * sm * (qr - ql);\n"
        "        }\n"
        "        float ac = a_cur[dbase + i], qc = q_cur[dbase + i];\n"
        "        float da = -dt_dx * (fa_r - fa_l);\n"
        "        float dq = -dt_dx * (fq_r - fq_l) - p.dt * p.kr * (qc / ac);\n"
        "        float an = (p.stage == 0u) ? (ac + da) : (0.5f * (a_base[dbase + i] + ac + da));\n"
        "        float qn = (p.stage == 0u) ? (qc + dq) : (0.5f * (q_base[dbase + i] + qc + dq));\n"
        "        if (!isfinite(an) || !isfinite(qn)) { lfl |= BIO_ST_NONFINITE; an = a0; qn = 0.0f; }\n"
        "        else if (!(an > 0.0f)) { lfl |= BIO_ST_RANGE; an = a0; qn = 0.0f; }\n"
        "        a_dst[dbase + i] = an;\n"
        "        q_dst[dbase + i] = qn;\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "kernel void k_hemo_lg_fin(\n"
        "    device const float *vessels [[buffer(0)]],\n"
        "    device const float *a_cur [[buffer(1)]],\n"
        "    device const float *q_cur [[buffer(2)]],\n"
        "    device const float *vaux [[buffer(3)]],\n"
        "    device float *area_out [[buffer(4)]],\n"
        "    device float *flow_out [[buffer(5)]],\n"
        "    device float *press_out [[buffer(6)]],\n"
        "    device float *pw_out [[buffer(7)]],\n"
        "    device float *metrics_out [[buffer(8)]],\n"
        "    device BiomedStat *st [[buffer(9)]],\n"
        "    constant BioHemoP &p [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = bio_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint v = p.v0 + tgid;\n"
        "    if (v >= p.v1) return;\n"
        "    uint nc = p.n_cells, base = v * nc, dbase = tgid * nc, ab = tgid * 10u;\n"
        "    float a0 = vessels[v * 8u + 0u], beta = vessels[v * 8u + 1u], sq_a0 = bio_sqrt(a0);\n"
        "    float2 vf = float2(0.0f, 0.0f);\n"
        "    uint lfl = 0u;\n"
        "    for (uint i = tid; i < nc; i += 256u) {\n"
        "        float ai = a_cur[dbase + i], qi = q_cur[dbase + i];\n"
        "        float sq_a = bio_sqrt(ai);\n"
        "        float pr = p.p_ext + beta * ((ai - a0) / (sq_a + sq_a0));\n"
        "        if (!isfinite(ai) || !isfinite(qi) || !isfinite(pr)) lfl |= BIO_ST_NONFINITE;\n"
        "        area_out[base + i] = ai;\n"
        "        flow_out[base + i] = qi;\n"
        "        press_out[base + i] = pr;\n"
        "        vf = df_add(vf, float2(ai * p.dx, 0.0f));\n"
        "    }\n"
        "    threadgroup float2 s_vf[256];\n"
        "    s_vf[tid] = vf;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) s_vf[tid] = df_add(s_vf[tid], s_vf[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            float pwv = vaux[ab + 4u];\n"
        "            pw_out[v] = pwv;\n"
        "            if (!isfinite(pwv)) lfl |= BIO_ST_NONFINITE;\n"
        "        }\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            float m0 = vaux[ab + 6u], m1 = s_vf[0].x;\n"
        "            float m2 = vaux[ab + 7u], m3 = vaux[ab + 8u] / float(p.n_steps);\n"
        "            metrics_out[v * 4u + 0u] = m0;\n"
        "            metrics_out[v * 4u + 1u] = m1;\n"
        "            metrics_out[v * 4u + 2u] = m2;\n"
        "            metrics_out[v * 4u + 3u] = m3;\n"
        "            if (!isfinite(m0) || !isfinite(m1) || !isfinite(m2) || !isfinite(m3)) {\n"
        "                lfl |= BIO_ST_NONFINITE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillars 3 (HGO), 4 (PBPK), 5 (Muscle QP) & 6 (3D Bio-Heat)
// ---------------------------------------------------------------------------

static NSString *biomed_msl_part3(void)
{
    static const char s[] =
        "\n// === PILLAR 3: 3D Compressible HGO Soft-Tissue Hyperelasticity ===\n"
        "constant int kVoigtI[6] = {0, 1, 2, 0, 0, 1};\n"
        "constant int kVoigtJ[6] = {0, 1, 2, 1, 2, 2};\n"
        "\n"
        "kernel void k_hgo(\n"
        "    device const float *f_in [[buffer(0)]],\n"
        "    device const float *fib_in [[buffer(1)]],\n"
        "    device float *psi_out [[buffer(2)]],\n"
        "    device float *cauchy_out [[buffer(3)]],\n"
        "    device float *pk1_out [[buffer(4)]],\n"
        "    device float *pk2_out [[buffer(5)]],\n"
        "    device float *tan_out [[buffer(6)]],\n"
        "    device BiomedStat *st [[buffer(7)]],\n"
        "    constant BioHgoP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    const uint idx = p.i0 + gid;\n"
        "    uint f4_hit = 0u, f6_hit = 0u;\n"
        "    uint lfl = 0u;\n"
        "\n"
        "    if (idx < p.i1) {\n"
        "        const bool has_fib = (p.mask & 1u) != 0u;\n"
        "        const bool has_pk1 = (p.mask & 2u) != 0u;\n"
        "        const bool has_pk2 = (p.mask & 4u) != 0u;\n"
        "        const bool has_tan = (p.mask & 8u) != 0u;\n"
        "        const uint fb9 = idx * 9u;\n"
        "        float f00 = f_in[fb9 + 0u], f01 = f_in[fb9 + 1u], f02 = f_in[fb9 + 2u];\n"
        "        float f10 = f_in[fb9 + 3u], f11 = f_in[fb9 + 4u], f12 = f_in[fb9 + 5u];\n"
        "        float f20 = f_in[fb9 + 6u], f21 = f_in[fb9 + 7u], f22 = f_in[fb9 + 8u];\n"
        "        bool fin_ok = isfinite(f00) && isfinite(f01) && isfinite(f02) &&\n"
        "                      isfinite(f10) && isfinite(f11) && isfinite(f12) &&\n"
        "                      isfinite(f20) && isfinite(f21) && isfinite(f22);\n"
        "\n"
        "        float a4x = p.a04_x, a4y = p.a04_y, a4z = p.a04_z;\n"
        "        float a6x = p.a06_x, a6y = p.a06_y, a6z = p.a06_z;\n"
        "        bool fib_rng_bad = false;\n"
        "        if (has_fib) {\n"
        "            uint fb6 = idx * 6u;\n"
        "            float u0 = fib_in[fb6 + 0u], u1 = fib_in[fb6 + 1u], u2 = fib_in[fb6 + 2u];\n"
        "            float v0 = fib_in[fb6 + 3u], v1 = fib_in[fb6 + 4u], v2 = fib_in[fb6 + 5u];\n"
        "            if (!isfinite(u0) || !isfinite(u1) || !isfinite(u2) ||\n"
        "                !isfinite(v0) || !isfinite(v1) || !isfinite(v2)) {\n"
        "                fin_ok = false;\n"
        "            } else {\n"
        "                float am4 = max(fabs(u0), max(fabs(u1), fabs(u2)));\n"
        "                float am6 = max(fabs(v0), max(fabs(v1), fabs(v2)));\n"
        "                if (!(am4 > 0.0f) || !(am6 > 0.0f)) {\n"
        "                    fib_rng_bad = true;\n"
        "                } else {\n"
        "                    float s0 = u0 / am4, s1 = u1 / am4, s2 = u2 / am4;\n"
        "                    float m4 = bio_sqrt(s0 * s0 + s1 * s1 + s2 * s2);\n"
        "                    a4x = s0 / m4; a4y = s1 / m4; a4z = s2 / m4;\n"
        "                    float t0 = v0 / am6, t1 = v1 / am6, t2 = v2 / am6;\n"
        "                    float m6 = bio_sqrt(t0 * t0 + t1 * t1 + t2 * t2);\n"
        "                    a6x = t0 / m6; a6y = t1 / m6; a6z = t2 / m6;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "\n"
        "        if (!fin_ok) {\n"
        "            lfl |= BIO_ST_NONFINITE;\n"
        "        } else if (fib_rng_bad) {\n"
        "            lfl |= BIO_ST_RANGE;\n"
        "        } else {\n"
        "            float adj00 = f11 * f22 - f12 * f21;\n"
        "            float adj01 = f02 * f21 - f01 * f22;\n"
        "            float adj02 = f01 * f12 - f02 * f11;\n"
        "            float adj10 = f12 * f20 - f10 * f22;\n"
        "            float adj11 = f00 * f22 - f02 * f20;\n"
        "            float adj12 = f02 * f10 - f00 * f12;\n"
        "            float adj20 = f10 * f21 - f11 * f20;\n"
        "            float adj21 = f01 * f20 - f00 * f21;\n"
        "            float adj22 = f00 * f11 - f01 * f10;\n"
        "            float det = f00 * adj00 + f01 * adj10 + f02 * adj20;\n"
        "            if (!isfinite(det)) {\n"
        "                lfl |= BIO_ST_NONFINITE;\n"
        "            } else if (!(det > 0.0f)) {\n"
        "                lfl |= BIO_ST_RANGE;\n"
        "            } else {\n"
        "                float cxx = f00 * f00 + f10 * f10 + f20 * f20;\n"
        "                float cyy = f01 * f01 + f11 * f11 + f21 * f21;\n"
        "                float czz = f02 * f02 + f12 * f12 + f22 * f22;\n"
        "                float cxy = f00 * f01 + f10 * f11 + f20 * f21;\n"
        "                float cxz = f00 * f02 + f10 * f12 + f20 * f22;\n"
        "                float cyz = f01 * f02 + f11 * f12 + f21 * f22;\n"
        "\n"
        "                float fi00 = adj00 / det, fi01 = adj01 / det, fi02 = adj02 / det;\n"
        "                float fi10 = adj10 / det, fi11 = adj11 / det, fi12 = adj12 / det;\n"
        "                float fi20 = adj20 / det, fi21 = adj21 / det, fi22 = adj22 / det;\n"
        "                float ci[3][3];\n"
        "                ci[0][0] = fi00 * fi00 + fi01 * fi01 + fi02 * fi02;\n"
        "                ci[1][1] = fi10 * fi10 + fi11 * fi11 + fi12 * fi12;\n"
        "                ci[2][2] = fi20 * fi20 + fi21 * fi21 + fi22 * fi22;\n"
        "                ci[0][1] = ci[1][0] = fi00 * fi10 + fi01 * fi11 + fi02 * fi12;\n"
        "                ci[0][2] = ci[2][0] = fi00 * fi20 + fi01 * fi21 + fi02 * fi22;\n"
        "                ci[1][2] = ci[2][1] = fi10 * fi20 + fi11 * fi21 + fi12 * fi22;\n"
        "\n"
        "                float i1 = cxx + cyy + czz;\n"
        "                float jc = bio_cbrt_pos(det);\n"
        "                float j23 = jc * jc;\n"
        "                float i1_bar = i1 / j23;\n"
        "                float i4 = cxx * a4x * a4x + cyy * a4y * a4y + czz * a4z * a4z +\n"
        "                           2.0f * (cxy * a4x * a4y + cxz * a4x * a4z + cyz * a4y * a4z);\n"
        "                float i6 = cxx * a6x * a6x + cyy * a6y * a6y + czz * a6z * a6z +\n"
        "                           2.0f * (cxy * a6x * a6y + cxz * a6x * a6z + cyz * a6y * a6z);\n"
        "\n"
        "                float kap = p.dispersion;\n"
        "                float om3k = 1.0f - 3.0f * kap;\n"
        "                float e4_raw = kap * i1 + om3k * i4 - 1.0f;\n"
        "                float e6_raw = kap * i1 + om3k * i6 - 1.0f;\n"
        "                float e4 = e4_raw > 0.0f ? e4_raw : 0.0f;\n"
        "                float e6 = e6_raw > 0.0f ? e6_raw : 0.0f;\n"
        "                if (e4 > 0.0f) f4_hit = 1u;\n"
        "                if (e6 > 0.0f) f6_hit = 1u;\n"
        "\n"
        "                float arg4 = p.k2 * e4 * e4;\n"
        "                float arg6 = p.k2 * e6 * e6;\n"
        "                bool act4 = (p.k1 > 0.0f && e4 > 0.0f);\n"
        "                bool act6 = (p.k1 > 0.0f && e6 > 0.0f);\n"
        "                float exp4 = act4 ? exp(arg4) : 1.0f;\n"
        "                float exp6 = act6 ? exp(arg6) : 1.0f;\n"
        "                float em1_4 = act4 ? bio_expm1(arg4) : 0.0f;\n"
        "                float em1_6 = act6 ? bio_expm1(arg6) : 0.0f;\n"
        "                float psi_iso = p.mu > 0.0f ? (0.5f * p.mu * (i1_bar - 3.0f)) : 0.0f;\n"
        "                float psi_vol = p.kappa_bulk > 0.0f ? (0.5f * p.kappa_bulk * (det - 1.0f) * (det - 1.0f)) : 0.0f;\n"
        "                float psi_fib = p.k1 > 0.0f ? ((p.k1 / (2.0f * p.k2)) * (em1_4 + em1_6)) : 0.0f;\n"
        "                float psi = psi_iso + psi_vol + psi_fib;\n"
        "\n"
        "                float h4[6] = {\n"
        "                    kap + om3k * a4x * a4x, kap + om3k * a4y * a4y,\n"
        "                    kap + om3k * a4z * a4z, om3k * a4x * a4y,\n"
        "                    om3k * a4x * a4z,       om3k * a4y * a4z\n"
        "                };\n"
        "                float h6[6] = {\n"
        "                    kap + om3k * a6x * a6x, kap + om3k * a6y * a6y,\n"
        "                    kap + om3k * a6z * a6z, om3k * a6x * a6y,\n"
        "                    om3k * a6x * a6z,       om3k * a6y * a6z\n"
        "                };\n"
        "                float ci_v[6] = {ci[0][0], ci[1][1], ci[2][2], ci[0][1], ci[0][2], ci[1][2]};\n"
        "                float id_v[6] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};\n"
        "\n"
        "                float mu_j = p.mu / j23;\n"
        "                float vol_c = p.kappa_bulk > 0.0f ? (p.kappa_bulk * det * (det - 1.0f)) : 0.0f;\n"
        "                float fib4_s = act4 ? (2.0f * p.k1 * e4 * exp4) : 0.0f;\n"
        "                float fib6_s = act6 ? (2.0f * p.k1 * e6 * exp6) : 0.0f;\n"
        "\n"
        "                float pk2[6];\n"
        "                for (uint a = 0u; a < 6u; a++) {\n"
        "                    pk2[a] = mu_j * (id_v[a] - (i1 / 3.0f) * ci_v[a]) +\n"
        "                             vol_c * ci_v[a] + fib4_s * h4[a] + fib6_s * h6[a];\n"
        "                }\n"
        "\n"
        "                float m_pk2[3][3] = {\n"
        "                    {pk2[0], pk2[3], pk2[4]},\n"
        "                    {pk2[3], pk2[1], pk2[5]},\n"
        "                    {pk2[4], pk2[5], pk2[2]}\n"
        "                };\n"
        "                float F[3][3] = {{f00, f01, f02}, {f10, f11, f12}, {f20, f21, f22}};\n"
        "                float pk1[3][3];\n"
        "                for (uint r = 0u; r < 3u; r++) {\n"
        "                    for (uint c = 0u; c < 3u; c++) {\n"
        "                        pk1[r][c] = F[r][0] * m_pk2[0][c] + F[r][1] * m_pk2[1][c] + F[r][2] * m_pk2[2][c];\n"
        "                    }\n"
        "                }\n"
        "\n"
        "                if (!isfinite(psi)) lfl |= BIO_ST_NONFINITE;\n"
        "                psi_out[idx] = psi;\n"
        "                uint cb6 = idx * 6u;\n"
        "                for (uint a = 0u; a < 6u; a++) {\n"
        "                    int r = kVoigtI[a], c = kVoigtJ[a];\n"
        "                    float sv = (pk1[r][0] * F[c][0] + pk1[r][1] * F[c][1] + pk1[r][2] * F[c][2]) / det;\n"
        "                    if (!isfinite(sv)) lfl |= BIO_ST_NONFINITE;\n"
        "                    cauchy_out[cb6 + a] = sv;\n"
        "                }\n"
        "                if (has_pk1) {\n"
        "                    for (uint r = 0u; r < 3u; r++) {\n"
        "                        for (uint c = 0u; c < 3u; c++) {\n"
        "                            float pv = pk1[r][c];\n"
        "                            if (!isfinite(pv)) lfl |= BIO_ST_NONFINITE;\n"
        "                            pk1_out[fb9 + r * 3u + c] = pv;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (has_pk2) {\n"
        "                    for (uint a = 0u; a < 6u; a++) {\n"
        "                        if (!isfinite(pk2[a])) lfl |= BIO_ST_NONFINITE;\n"
        "                        pk2_out[cb6 + a] = pk2[a];\n"
        "                    }\n"
        "                }\n"
        "                if (has_tan) {\n"
        "                    uint tb = idx * 36u;\n"
        "                    float c_ci_ci = (p.kappa_bulk > 0.0f ? (p.kappa_bulk * det * (2.0f * det - 1.0f)) : 0.0f) + (2.0f / 9.0f) * mu_j * i1;\n"
        "                    float c_sym = (2.0f / 3.0f) * mu_j * i1 - (p.kappa_bulk > 0.0f ? (2.0f * p.kappa_bulk * det * (det - 1.0f)) : 0.0f);\n"
        "                    float c_id_ci = -(2.0f / 3.0f) * mu_j;\n"
        "                    float c_f4 = act4 ? (4.0f * p.k1 * (1.0f + 2.0f * arg4) * exp4) : 0.0f;\n"
        "                    float c_f6 = act6 ? (4.0f * p.k1 * (1.0f + 2.0f * arg6) * exp6) : 0.0f;\n"
        "                    for (uint a = 0u; a < 6u; a++) {\n"
        "                        int ia = kVoigtI[a], ja = kVoigtJ[a];\n"
        "                        for (uint b = a; b < 6u; b++) {\n"
        "                            int ib = kVoigtI[b], jb = kVoigtJ[b];\n"
        "                            float iinv = 0.5f * (ci[ia][ib] * ci[ja][jb] + ci[ia][jb] * ci[ja][ib]);\n"
        "                            float val = c_ci_ci * ci_v[a] * ci_v[b] + c_sym * iinv +\n"
        "                                        c_id_ci * (id_v[a] * ci_v[b] + ci_v[a] * id_v[b]) +\n"
        "                                        c_f4 * h4[a] * h4[b] + c_f6 * h6[a] * h6[b];\n"
        "                            if (!isfinite(val)) lfl |= BIO_ST_NONFINITE;\n"
        "                            tan_out[tb + a * 6u + b] = val;\n"
        "                            tan_out[tb + b * 6u + a] = val;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "    if (p.want_stats != 0u) {\n"
        "        uint sf4 = simd_sum(f4_hit);\n"
        "        uint sf6 = simd_sum(f6_hit);\n"
        "        threadgroup uint tg4[8], tg6[8];\n"
        "        uint sg_id = tid >> 5u;\n"
        "        if ((tid & 31u) == 0u) { tg4[sg_id] = sf4; tg6[sg_id] = sf6; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            uint tot4 = 0u, tot6 = 0u;\n"
        "            for (uint k = 0u; k < 8u; k++) { tot4 += tg4[k]; tot6 += tg6[k]; }\n"
        "            if (tot4 > 0u) atomic_fetch_add_explicit(&st->counts[1], tot4, memory_order_relaxed);\n"
        "            if (tot6 > 0u) atomic_fetch_add_explicit(&st->counts[2], tot6, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// === PILLAR 4: 8-Compartment Multi-Organ PBPK/PD (Sparse ROS2) ===\n"
        "static inline float pbpk_hill(float ce, float e0, float emax, float ec50, float g) {\n"
        "    if (!(ce > 0.0f) || emax == 0.0f) return e0;\n"
        "    float rg = pow(ce / ec50, g);\n"
        "    if (!isfinite(rg)) return e0 + emax;\n"
        "    return e0 + emax * (rg / (1.0f + rg));\n"
        "}\n"
        "\n"
        "kernel void k_pbpk(\n"
        "    device const float *patients [[buffer(0)]],\n"
        "    device const float *doses [[buffer(1)]],\n"
        "    device const float *init_st [[buffer(2)]],\n"
        "    device float *state_out [[buffer(3)]],\n"
        "    device float *metrics_out [[buffer(4)]],\n"
        "    device float *c_traj [[buffer(5)]],\n"
        "    device float *e_traj [[buffer(6)]],\n"
        "    device BiomedStat *st [[buffer(7)]],\n"
        "    constant BioPbpkP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    const uint b = p.b0 + gid;\n"
        "    if (b >= p.b1) return;\n"
        "    const bool has_init = (p.mask & 1u) != 0u;\n"
        "    const bool has_ctraj = (p.mask & 2u) != 0u;\n"
        "    const bool has_etraj = (p.mask & 4u) != 0u;\n"
        "\n"
        "    uint pb = b * 24u, db = b * 4u, ib = b * 9u;\n"
        "    float pp[24], dp[4];\n"
        "    bool fin_ok = true;\n"
        "    for (uint c = 0u; c < 24u; c++) { pp[c] = patients[pb + c]; if (!isfinite(pp[c])) fin_ok = false; }\n"
        "    for (uint c = 0u; c < 4u; c++) { dp[c] = doses[db + c]; if (!isfinite(dp[c])) fin_ok = false; }\n"
        "    float y_init[9];\n"
        "    for (uint c = 0u; c < 9u; c++) {\n"
        "        float v = has_init ? init_st[ib + c] : 0.0f;\n"
        "        if (!isfinite(v)) fin_ok = false;\n"
        "        y_init[c] = v;\n"
        "    }\n"
        "    if (!fin_ok) { bio_set_flag(st, BIO_ST_NONFINITE); return; }\n"
        "\n"
        "    bool rng_bad = false;\n"
        "    for (uint c = 0u; c < 7u; c++) if (!(pp[c] > 0.0f) || !isfinite(1.0f / pp[c])) rng_bad = true;\n"
        "    for (uint c = 7u; c < 11u; c++) if (pp[c] < 0.0f) rng_bad = true;\n"
        "    for (uint c = 11u; c < 16u; c++) if (!(pp[c] > 0.0f)) rng_bad = true;\n"
        "    if (pp[16] < 0.0f || pp[17] < 0.0f || pp[18] < 0.0f || !(pp[19] > 0.0f) ||\n"
        "        pp[20] < 0.0f || pp[21] < 0.0f || !(pp[22] > 0.0f) || !(pp[23] > 0.0f) ||\n"
        "        !isfinite(1.0f / pp[19]) || !isfinite(1.0f / pp[22])) rng_bad = true;\n"
        "    for (uint c = 0u; c < 4u; c++) if (dp[c] < 0.0f) rng_bad = true;\n"
        "    if (has_init) for (uint c = 0u; c < 9u; c++) if (y_init[c] < 0.0f) rng_bad = true;\n"
        "\n"
        "    float v_art = pp[0], v_ven = pp[1], v_liv = pp[2], v_kid = pp[3];\n"
        "    float v_lun = pp[4], v_adi = pp[5], v_rob = pp[6];\n"
        "    float q_liv = pp[7], q_kid = pp[8], q_adi = pp[9], q_rob = pp[10];\n"
        "    float q_co = q_liv + q_kid + q_adi + q_rob;\n"
        "    float vk_liv = v_liv * pp[11], vk_kid = v_kid * pp[12], vk_lun = v_lun * pp[13];\n"
        "    float vk_adi = v_adi * pp[14], vk_rob = v_rob * pp[15];\n"
        "    float ka = pp[16], cl_lin = pp[17], vmax = pp[18], km = pp[19];\n"
        "    float cl_ren = pp[20], ke0 = pp[21], ec50 = pp[22], hill_g = pp[23];\n"
        "    float iv_bolus = dp[0], oral_dose = dp[1], iv_rate = dp[2], e_max = dp[3];\n"
        "\n"
        "    if (rng_bad || !isfinite(q_co) ||\n"
        "        !isfinite(vk_liv) || !(vk_liv > 0.0f) || !isfinite(1.0f / vk_liv) ||\n"
        "        !isfinite(vk_kid) || !(vk_kid > 0.0f) || !isfinite(1.0f / vk_kid) ||\n"
        "        !isfinite(vk_lun) || !(vk_lun > 0.0f) || !isfinite(1.0f / vk_lun) ||\n"
        "        !isfinite(vk_adi) || !(vk_adi > 0.0f) || !isfinite(1.0f / vk_adi) ||\n"
        "        !isfinite(vk_rob) || !(vk_rob > 0.0f) || !isfinite(1.0f / vk_rob)) {\n"
        "        bio_set_flag(st, BIO_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float2 y[9];\n"
        "    float2 a_dosed = float2(0.0f, 0.0f);\n"
        "    for (uint c = 0u; c < 8u; c++) {\n"
        "        y[c] = float2(y_init[c], 0.0f);\n"
        "        a_dosed = df_add(a_dosed, y[c]);\n"
        "    }\n"
        "    y[8] = float2(0.0f, 0.0f);\n"
        "    float ce = y_init[8];\n"
        "\n"
        "    uint next_dose = 1u;\n"
        "    y[1] = df_add(y[1], float2(iv_bolus, 0.0f));\n"
        "    y[2] = df_add(y[2], float2(oral_dose, 0.0f));\n"
        "    a_dosed = df_add(a_dosed, float2(iv_bolus + oral_dose, 0.0f));\n"
        "\n"
        "    float c_art_prev = y[0].x / v_art;\n"
        "    float c_art_max = c_art_prev;\n"
        "    float t_max = 0.0f;\n"
        "    float2 auc = float2(0.0f, 0.0f);\n"
        "    float e_cur = pbpk_hill(ce, p.e0, e_max, ec50, hill_g);\n"
        "    float e_peak = e_cur;\n"
        "    float dt = p.dt;\n"
        "    float gh = BIO_ROS2_GAMMA * dt;\n"
        "    float exp_ke = exp(-ke0 * dt);\n"
        "    float om_exp_ke = bio_one_minus_exp_neg(ke0 * dt);\n"
        "    uint tb = b * p.n_steps;\n"
        "\n"
        "    float d4 = 1.0f + gh * (q_kid + cl_ren) / vk_kid;\n"
        "    float d6 = 1.0f + gh * q_adi / vk_adi;\n"
        "    float d7 = 1.0f + gh * q_rob / vk_rob;\n"
        "    float b3 = gh * q_liv / v_art, b4 = gh * q_kid / v_art;\n"
        "    float b6 = gh * q_adi / v_art, b7 = gh * q_rob / v_art;\n"
        "    float c3 = gh * q_liv / vk_liv, c4 = gh * q_kid / vk_kid;\n"
        "    float c6 = gh * q_adi / vk_adi, c7 = gh * q_rob / vk_rob;\n"
        "    float d1 = 1.0f + gh * q_co / v_ven, d5 = 1.0f + gh * q_co / vk_lun;\n"
        "    float d0 = 1.0f + gh * q_co / v_art;\n"
        "    float b5 = gh * q_co / v_ven, c5 = gh * q_co / vk_lun;\n"
        "    float fac = (c5 / d5) * (b5 / d1);\n"
        "    float alpha_const = (c4 * b4) / d4 + (c6 * b6) / d6 + (c7 * b7) / d7;\n"
        "    float d2 = 1.0f + gh * ka;\n"
        "\n"
        "    for (uint s = 0u; s < p.n_steps; s++) {\n"
        "        float t_start = float(s) * dt;\n"
        "        while (next_dose < p.n_doses && float(next_dose) * p.dose_interval <= t_start + 1e-6f * dt) {\n"
        "            y[1] = df_add(y[1], float2(iv_bolus, 0.0f));\n"
        "            y[2] = df_add(y[2], float2(oral_dose, 0.0f));\n"
        "            a_dosed = df_add(a_dosed, float2(iv_bolus + oral_dose, 0.0f));\n"
        "            next_dose++;\n"
        "        }\n"
        "\n"
        "        float c_art = y[0].x / v_art, c_ven = y[1].x / v_ven, a_gut = y[2].x;\n"
        "        float c_liv = y[3].x / vk_liv, c_kid = y[4].x / vk_kid;\n"
        "        float c_lun = y[5].x / vk_lun, c_adi = y[6].x / vk_adi, c_rob = y[7].x / vk_rob;\n"
        "        float clp = c_liv > 0.0f ? c_liv : 0.0f;\n"
        "        float km_c = km + clp;\n"
        "        float r_km = km / km_c;\n"
        "        float cl_liv_eff = cl_lin + (vmax / km_c) * r_km;\n"
        "        float d3 = 1.0f + gh * (q_liv + cl_liv_eff) / vk_liv;\n"
        "        float alpha = (c3 * b3) / d3 + alpha_const;\n"
        "        float denom = d0 - fac * alpha;\n"
        "\n"
        "        float r_hep = cl_lin * c_liv + vmax * (clp / km_c);\n"
        "        float r_ren = cl_ren * c_kid;\n"
        "        float r_abs = ka * a_gut;\n"
        "        float r1_0 = dt * q_co * (c_lun - c_art);\n"
        "        float r1_1 = dt * (q_liv * c_liv + q_kid * c_kid + q_adi * c_adi + q_rob * c_rob - q_co * c_ven + iv_rate);\n"
        "        float r1_2 = dt * (-r_abs);\n"
        "        float r1_3 = dt * (q_liv * (c_art - c_liv) + r_abs - r_hep);\n"
        "        float r1_4 = dt * (q_kid * (c_art - c_kid) - r_ren);\n"
        "        float r1_5 = dt * (q_co * (c_ven - c_lun));\n"
        "        float r1_6 = dt * (q_adi * (c_art - c_adi));\n"
        "        float r1_7 = dt * (q_rob * (c_art - c_rob));\n"
        "        float r1_8 = dt * (r_hep + r_ren);\n"
        "\n"
        "        // ROS2 Stage 1 solve\n"
        "        float k1_2 = r1_2 / d2;\n"
        "        float r3t = r1_3 + gh * ka * k1_2;\n"
        "        float r1h = r1_1 + (c3 * r3t) / d3 + (c4 * r1_4) / d4 + (c6 * r1_6) / d6 + (c7 * r1_7) / d7;\n"
        "        float k1_0 = (r1_0 + (c5 / d5) * r1_5 + fac * r1h) / denom;\n"
        "        float k1_1 = (r1h + alpha * k1_0) / d1;\n"
        "        float k1_5 = (r1_5 + b5 * k1_1) / d5;\n"
        "        float k1_3 = (r3t + b3 * k1_0) / d3;\n"
        "        float k1_4 = (r1_4 + b4 * k1_0) / d4;\n"
        "        float k1_6 = (r1_6 + b6 * k1_0) / d6;\n"
        "        float k1_7 = (r1_7 + b7 * k1_0) / d7;\n"
        "        float k1_8 = r1_8 + gh * ((cl_liv_eff / vk_liv) * k1_3 + (cl_ren / vk_kid) * k1_4);\n"
        "\n"
        "        // Intermediate state y1 = y + k1 (unclamped for exact conservation)\n"
        "        float y1_0 = y[0].x + k1_0, y1_1 = y[1].x + k1_1;\n"
        "        float y1_2 = y[2].x + k1_2, y1_3 = y[3].x + k1_3;\n"
        "        float y1_4 = y[4].x + k1_4, y1_5 = y[5].x + k1_5;\n"
        "        float y1_6 = y[6].x + k1_6, y1_7 = y[7].x + k1_7;\n"
        "        float c1_art = y1_0 / v_art, c1_ven = y1_1 / v_ven;\n"
        "        float c1_liv = y1_3 / vk_liv, c1_kid = y1_4 / vk_kid;\n"
        "        float c1_lun = y1_5 / vk_lun, c1_adi = y1_6 / vk_adi, c1_rob = y1_7 / vk_rob;\n"
        "        float c1_lp = c1_liv > 0.0f ? c1_liv : 0.0f;\n"
        "        float r_hep1 = cl_lin * c1_liv + vmax * (c1_lp / (km + c1_lp));\n"
        "        float r_ren1 = cl_ren * c1_kid;\n"
        "        float r_abs1 = ka * y1_2;\n"
        "\n"
        "        float r2_0 = dt * (q_co * (c1_lun - c1_art)) - 2.0f * k1_0;\n"
        "        float r2_1 = dt * (q_liv * c1_liv + q_kid * c1_kid + q_adi * c1_adi + q_rob * c1_rob - q_co * c1_ven + iv_rate) - 2.0f * k1_1;\n"
        "        float r2_2 = dt * (-r_abs1) - 2.0f * k1_2;\n"
        "        float r2_3 = dt * (q_liv * (c1_art - c1_liv) + r_abs1 - r_hep1) - 2.0f * k1_3;\n"
        "        float r2_4 = dt * (q_kid * (c1_art - c1_kid) - r_ren1) - 2.0f * k1_4;\n"
        "        float r2_5 = dt * (q_co * (c1_ven - c1_lun)) - 2.0f * k1_5;\n"
        "        float r2_6 = dt * (q_adi * (c1_art - c1_adi)) - 2.0f * k1_6;\n"
        "        float r2_7 = dt * (q_rob * (c1_art - c1_rob)) - 2.0f * k1_7;\n"
        "        float r2_8 = dt * (r_hep1 + r_ren1) - 2.0f * k1_8;\n"
        "\n"
        "        // ROS2 Stage 2 solve\n"
        "        float k2_2 = r2_2 / d2;\n"
        "        float r3t2 = r2_3 + gh * ka * k2_2;\n"
        "        float r1h2 = r2_1 + (c3 * r3t2) / d3 + (c4 * r2_4) / d4 + (c6 * r2_6) / d6 + (c7 * r2_7) / d7;\n"
        "        float k2_0 = (r2_0 + (c5 / d5) * r2_5 + fac * r1h2) / denom;\n"
        "        float k2_1 = (r1h2 + alpha * k2_0) / d1;\n"
        "        float k2_5 = (r2_5 + b5 * k2_1) / d5;\n"
        "        float k2_3 = (r3t2 + b3 * k2_0) / d3;\n"
        "        float k2_4 = (r2_4 + b4 * k2_0) / d4;\n"
        "        float k2_6 = (r2_6 + b6 * k2_0) / d6;\n"
        "        float k2_7 = (r2_7 + b7 * k2_0) / d7;\n"
        "        float k2_8 = r2_8 + gh * ((cl_liv_eff / vk_liv) * k2_3 + (cl_ren / vk_kid) * k2_4);\n"
        "\n"
        "        float dy[9] = {\n"
        "            1.5f * k1_0 + 0.5f * k2_0, 1.5f * k1_1 + 0.5f * k2_1,\n"
        "            1.5f * k1_2 + 0.5f * k2_2, 1.5f * k1_3 + 0.5f * k2_3,\n"
        "            1.5f * k1_4 + 0.5f * k2_4, 1.5f * k1_5 + 0.5f * k2_5,\n"
        "            1.5f * k1_6 + 0.5f * k2_6, 1.5f * k1_7 + 0.5f * k2_7,\n"
        "            1.5f * k1_8 + 0.5f * k2_8\n"
        "        };\n"
        "        bool need_be = false;\n"
        "        float neg_tol = -1e-6f * (a_dosed.x + 1.0f);\n"
        "        for (uint c = 0u; c < 9u; c++) {\n"
        "            if (y[c].x + dy[c] < neg_tol) need_be = true;\n"
        "        }\n"
        "        if (!need_be) {\n"
        "            for (uint c = 0u; c < 9u; c++) {\n"
        "                y[c] = df_add(y[c], float2(dy[c], 0.0f));\n"
        "                if (y[c].x < 0.0f) y[c] = float2(0.0f, 0.0f);\n"
        "            }\n"
        "        } else {\n"
        "            float hs = 0.5f * dt;\n"
        "            float sd4 = 1.0f + hs * (q_kid + cl_ren) / vk_kid;\n"
        "            float sd6 = 1.0f + hs * q_adi / vk_adi;\n"
        "            float sd7 = 1.0f + hs * q_rob / vk_rob;\n"
        "            float sb3 = hs * q_liv / v_art, sb4 = hs * q_kid / v_art;\n"
        "            float sb6 = hs * q_adi / v_art, sb7 = hs * q_rob / v_art;\n"
        "            float sc3 = hs * q_liv / vk_liv, sc4 = hs * q_kid / vk_kid;\n"
        "            float sc6 = hs * q_adi / vk_adi, sc7 = hs * q_rob / vk_rob;\n"
        "            float sd1 = 1.0f + hs * q_co / v_ven, sd5 = 1.0f + hs * q_co / vk_lun;\n"
        "            float sd0 = 1.0f + hs * q_co / v_art;\n"
        "            float sb5 = hs * q_co / v_ven, sc5 = hs * q_co / vk_lun;\n"
        "            float sfac = (sc5 / sd5) * (sb5 / sd1);\n"
        "            float sac = (sc4 * sb4) / sd4 + (sc6 * sb6) / sd6 + (sc7 * sb7) / sd7;\n"
        "            float sd2 = 1.0f + hs * ka;\n"
        "            for (uint sub = 0u; sub < 2u; sub++) {\n"
        "                float ca = y[0].x / v_art, cv = y[1].x / v_ven, ag = y[2].x;\n"
        "                float cl = y[3].x / vk_liv, ck = y[4].x / vk_kid;\n"
        "                float clu = y[5].x / vk_lun, cad = y[6].x / vk_adi, cro = y[7].x / vk_rob;\n"
        "                float cp_s = cl > 0.0f ? cl : 0.0f;\n"
        "                float cl_sec = cl_lin + vmax / (km + cp_s);\n"
        "                float sd3 = 1.0f + hs * (q_liv + cl_sec) / vk_liv;\n"
        "                float salp = (sc3 * sb3) / sd3 + sac;\n"
        "                float sden = sd0 - sfac * salp;\n"
        "                float rhep = cl_sec * cl, rren = cl_ren * ck, rabs = ka * ag;\n"
        "                float sr0 = hs * q_co * (clu - ca);\n"
        "                float sr1 = hs * (q_liv * cl + q_kid * ck + q_adi * cad + q_rob * cro - q_co * cv + iv_rate);\n"
        "                float sr2 = hs * (-rabs);\n"
        "                float sr3 = hs * (q_liv * (ca - cl) + rabs - rhep);\n"
        "                float sr4 = hs * (q_kid * (ca - ck) - rren);\n"
        "                float sr5 = hs * (q_co * (cv - clu));\n"
        "                float sr6 = hs * (q_adi * (ca - cad));\n"
        "                float sr7 = hs * (q_rob * (ca - cro));\n"
        "                float sr8 = hs * (rhep + rren);\n"
        "                float dk2 = sr2 / sd2;\n"
        "                float sr3t = sr3 + hs * ka * dk2;\n"
        "                float sr1h = sr1 + (sc3 * sr3t) / sd3 + (sc4 * sr4) / sd4 + (sc6 * sr6) / sd6 + (sc7 * sr7) / sd7;\n"
        "                float dk0 = (sr0 + (sc5 / sd5) * sr5 + sfac * sr1h) / sden;\n"
        "                float dk1 = (sr1h + salp * dk0) / sd1;\n"
        "                float dk5 = (sr5 + sb5 * dk1) / sd5;\n"
        "                float dk3 = (sr3t + sb3 * dk0) / sd3;\n"
        "                float dk4 = (sr4 + sb4 * dk0) / sd4;\n"
        "                float dk6 = (sr6 + sb6 * dk0) / sd6;\n"
        "                float dk7 = (sr7 + sb7 * dk0) / sd7;\n"
        "                float dk8 = sr8 + hs * ((cl_sec / vk_liv) * dk3 + (cl_ren / vk_kid) * dk4);\n"
        "                float dks[9] = {dk0, dk1, dk2, dk3, dk4, dk5, dk6, dk7, dk8};\n"
        "                for (uint c = 0u; c < 9u; c++) {\n"
        "                    y[c] = df_add(y[c], float2(dks[c], 0.0f));\n"
        "                    if (y[c].x < 0.0f) y[c] = float2(0.0f, 0.0f);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        a_dosed = df_add(a_dosed, float2(iv_rate * dt, 0.0f));\n"
        "\n"
        "        float c_art_now = y[0].x / v_art;\n"
        "        float t_now = float(s + 1u) * dt;\n"
        "        auc = df_add(auc, float2(0.5f * dt * (c_art_prev + c_art_now), 0.0f));\n"
        "        if (c_art_now > c_art_max) { c_art_max = c_art_now; t_max = t_now; }\n"
        "        ce = ce * exp_ke + 0.5f * (c_art_prev + c_art_now) * om_exp_ke;\n"
        "        if (ce < 0.0f) ce = 0.0f;\n"
        "        e_cur = pbpk_hill(ce, p.e0, e_max, ec50, hill_g);\n"
        "        if (e_cur > e_peak) e_peak = e_cur;\n"
        "        c_art_prev = c_art_now;\n"
        "        if (has_ctraj) c_traj[tb + s] = c_art_now;\n"
        "        if (has_etraj) e_traj[tb + s] = e_cur;\n"
        "    }\n"
        "\n"
        "    float2 a_body = float2(0.0f, 0.0f);\n"
        "    for (uint c = 0u; c < 8u; c++) a_body = df_add(a_body, y[c]);\n"
        "    float sout[10] = {\n"
        "        y[0].x / v_art, y[1].x / v_ven, y[2].x, y[3].x / v_liv,\n"
        "        y[4].x / v_kid, y[5].x / v_lun, y[6].x / v_adi, y[7].x / v_rob,\n"
        "        ce, y[8].x\n"
        "    };\n"
        "    float mout[8] = {\n"
        "        c_art_max, t_max, auc.x, e_cur, e_peak, a_body.x, y[8].x, a_dosed.x\n"
        "    };\n"
        "    uint lfl = 0u;\n"
        "    uint sb = b * 10u, mb = b * 8u;\n"
        "    for (uint c = 0u; c < 10u; c++) {\n"
        "        if (!isfinite(sout[c])) lfl |= BIO_ST_NONFINITE;\n"
        "        state_out[sb + c] = sout[c];\n"
        "    }\n"
        "    for (uint c = 0u; c < 8u; c++) {\n"
        "        if (!isfinite(mout[c])) lfl |= BIO_ST_NONFINITE;\n"
        "        metrics_out[mb + c] = mout[c];\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "// === PILLAR 5: Musculoskeletal Hill Dynamics & Dual Semismooth Newton QP ===\n"
        "static inline float2 df_simd_sum(float2 v) {\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float2 o = float2(simd_shuffle_xor(v.x, off), simd_shuffle_xor(v.y, off));\n"
        "        v = df_add(v, o);\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static inline float hill_fv(float vt, float af, float f_ecc) {\n"
        "    if (vt <= -1.0f) return 0.0f;\n"
        "    if (vt <= 0.0f) return (1.0f + vt) / (1.0f - vt / af);\n"
        "    float b_ecc = (f_ecc - 1.0f) / (1.0f + 1.0f / af);\n"
        "    if (vt > 1.0f) return 1.0f + (f_ecc - 1.0f) / (1.0f + b_ecc / vt);\n"
        "    return 1.0f + ((f_ecc - 1.0f) * vt) / (vt + b_ecc);\n"
        "}\n"
        "static inline float hill_fpe(float lt, float k_pe, float eps0m) {\n"
        "    if (lt <= 1.0f) return 0.0f;\n"
        "    float x = (k_pe * (lt - 1.0f)) / eps0m;\n"
        "    if (x > 40.0f) x = 40.0f;\n"
        "    return bio_expm1(x) / bio_expm1(k_pe);\n"
        "}\n"
        "\n"
        "kernel void k_muscle_val_sh(\n"
        "    device const float *muscles [[buffer(0)]],\n"
        "    device const float *weights [[buffer(1)]],\n"
        "    device BiomedStat *st [[buffer(2)]],\n"
        "    constant BioMuscleP &p [[buffer(3)]],\n"
        "    uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (tid >= p.n_muscles) return;\n"
        "    const bool has_w = (p.mask & 1u) != 0u;\n"
        "    uint mb = tid * 8u;\n"
        "    float mp[8];\n"
        "    bool fin = true;\n"
        "    for (uint k = 0u; k < 8u; k++) { mp[k] = muscles[mb + k]; if (!isfinite(mp[k])) fin = false; }\n"
        "    float w = has_w ? weights[tid] : 1.0f;\n"
        "    if (!isfinite(w)) fin = false;\n"
        "    if (!fin) { bio_set_flag(st, BIO_ST_NONFINITE); return; }\n"
        "    if (!(mp[0] > 0.0f) || !(mp[1] > 0.0f) || !(mp[2] > 0.0f) || mp[3] < 0.0f ||\n"
        "        mp[3] > (BIO_PI / 3.0f) + 1e-5f || !(mp[4] > 0.0f) || !(mp[5] > 1.0f) ||\n"
        "        !(mp[6] > 0.0f) || !(mp[7] > 0.0f) || !isfinite(1.0f / mp[1]) ||\n"
        "        !isfinite(mp[2] * mp[1]) || !(mp[2] * mp[1] > 0.0f) ||\n"
        "        !isfinite(1.0f / (mp[2] * mp[1])) || !isfinite(1.0f / mp[4]) ||\n"
        "        !isfinite(1.0f / mp[7]) || !isfinite(bio_expm1(mp[6])) ||\n"
        "        !(w > 0.0f) || !isfinite(1.0f / w)) {\n"
        "        bio_set_flag(st, BIO_ST_RANGE);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Register-resident simdgroup-32 muscle Hill+QP kernel:\n"
        "// Each thread owns at most 2 muscles (m0 = sg_i, m1 = sg_i + 32) in\n"
        "// registers; TG SRAM holds only H[MAX_D*MAX_D] + V[4*MAX_D] per SG.\n"
        "template<uint MAX_D, uint SGS>\n"
        "static inline void muscle_impl(\n"
        "    device const float *muscles,\n"
        "    device const float *weights,\n"
        "    device const float *kin,\n"
        "    device const float *rmat,\n"
        "    device const float *torques,\n"
        "    device float *act_out,\n"
        "    device float *forces_out,\n"
        "    device float *curves_out,\n"
        "    device float *res_out,\n"
        "    device BiomedStat *st,\n"
        "    constant BioMuscleP &p,\n"
        "    uint tgid, uint tid,\n"
        "    threadgroup uint *tg_skip,\n"
        "    threadgroup float *H,\n"
        "    threadgroup float *V)\n"
        "{\n"
        "    if (tid == 0u) tg_skip[0] = bio_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const uint sg_id = tid >> 5u;\n"
        "    const uint sg_i = tid & 31u;\n"
        "    const uint f = p.f0 + tgid * SGS + sg_id;\n"
        "    if (f >= p.f1) return;\n"
        "\n"
        "    const uint M = p.n_muscles;\n"
        "    const uint D = p.n_dofs;\n"
        "    if (tg_skip[0] != 0u) {\n"
        "        bool nf = false;\n"
        "        uint kb0 = f * M * 2u, rb0 = f * D * M, tb0 = f * D;\n"
        "        for (uint m = sg_i; m < M; m += 32u) {\n"
        "            if (!isfinite(kin[kb0 + 2u * m]) || !isfinite(kin[kb0 + 2u * m + 1u])) nf = true;\n"
        "            for (uint d = 0u; d < D; d++) {\n"
        "                if (!isfinite(rmat[rb0 + d * M + m])) nf = true;\n"
        "            }\n"
        "        }\n"
        "        if (sg_i < D && !isfinite(torques[tb0 + sg_i])) nf = true;\n"
        "        if (simd_any(nf) && sg_i == 0u) bio_set_flag(st, BIO_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    const bool has_w = (p.mask & 1u) != 0u;\n"
        "    const bool has_curv = (p.mask & 2u) != 0u;\n"
        "    const bool has_res = (p.mask & 4u) != 0u;\n"
        "\n"
        "    threadgroup float *TAU = V;\n"
        "    threadgroup float *LAM = V + MAX_D;\n"
        "    threadgroup float *G = V + 2u * MAX_D;\n"
        "    threadgroup float *STEP = V + 3u * MAX_D;\n"
        "\n"
        "    float fav_r[2] = {0.0f, 0.0f}, fp_r[2] = {0.0f, 0.0f};\n"
        "    float wt_r[2] = {1.0f, 1.0f}, act_r[2] = {0.0f, 0.0f}, z_r[2] = {0.0f, 0.0f};\n"
        "    float at_r[2][MAX_D];\n"
        "\n"
        "    bool bad_nf = false, bad_rng = false;\n"
        "    float local_wmax = 0.0f;\n"
        "    uint kb = f * M * 2u, cb = f * M * 4u;\n"
        "    for (uint k = 0u; k < 2u; k++) {\n"
        "        uint m = sg_i + k * 32u;\n"
        "        if (m < M) {\n"
        "            float lm = kin[kb + 2u * m], vm = kin[kb + 2u * m + 1u];\n"
        "            if (!isfinite(lm) || !isfinite(vm)) {\n"
        "                bad_nf = true;\n"
        "            } else if (!(lm > 0.0f)) {\n"
        "                bad_rng = true;\n"
        "            } else {\n"
        "                uint mb = m * 8u;\n"
        "                float f0m = muscles[mb + 0u], lopt = muscles[mb + 1u];\n"
        "                float vmax = muscles[mb + 2u], a0 = muscles[mb + 3u];\n"
        "                float wfl = muscles[mb + 4u], fecc = muscles[mb + 5u];\n"
        "                float kpe = muscles[mb + 6u], e0m = muscles[mb + 7u];\n"
        "                float lt = lm / lopt;\n"
        "                float vt = vm / (vmax * lopt);\n"
        "                float dl = (lt - 1.0f) / wfl;\n"
        "                float fl = exp(-(dl * dl));\n"
        "                float fv = hill_fv(vt, p.hill_af, fecc);\n"
        "                float fpe = hill_fpe(lt, kpe, e0m);\n"
        "                float sa = sin(a0) / lt;\n"
        "                if (sa > 0.99f) sa = 0.99f;\n"
        "                float ca = bio_sqrt(1.0f - sa * sa);\n"
        "                fav_r[k] = f0m * fl * fv * ca;\n"
        "                fp_r[k] = f0m * fpe * ca;\n"
        "                if (has_curv) {\n"
        "                    curves_out[cb + 4u * m + 0u] = fl;\n"
        "                    curves_out[cb + 4u * m + 1u] = fv;\n"
        "                    curves_out[cb + 4u * m + 2u] = fpe;\n"
        "                    curves_out[cb + 4u * m + 3u] = ca;\n"
        "                }\n"
        "            }\n"
        "            float wm = has_w ? weights[m] : 1.0f;\n"
        "            wt_r[k] = wm;\n"
        "            if (wm > local_wmax) local_wmax = wm;\n"
        "        }\n"
        "    }\n"
        "    uint tb = f * D;\n"
        "    float tau_abs_l = 0.0f;\n"
        "    if (sg_i < D) {\n"
        "        float tv = torques[tb + sg_i];\n"
        "        if (!isfinite(tv)) bad_nf = true;\n"
        "        TAU[sg_i] = tv;\n"
        "        LAM[sg_i] = 0.0f;\n"
        "        tau_abs_l = fabs(tv);\n"
        "    }\n"
        "    uint rb = f * D * M;\n"
        "    float local_sa = 0.0f;\n"
        "    for (uint d = 0u; d < D; d++) {\n"
        "        float tp_part = 0.0f;\n"
        "        for (uint k = 0u; k < 2u; k++) {\n"
        "            uint m = sg_i + k * 32u;\n"
        "            if (m < M) {\n"
        "                float rdm = rmat[rb + d * M + m];\n"
        "                if (!isfinite(rdm)) bad_nf = true;\n"
        "                else if (!bad_rng) {\n"
        "                    tp_part += rdm * fp_r[k];\n"
        "                    float adm = rdm * fav_r[k];\n"
        "                    at_r[k][d] = adm;\n"
        "                    float aa = fabs(adm);\n"
        "                    if (aa > local_sa) local_sa = aa;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float tp = simd_sum(tp_part);\n"
        "        if (sg_i == 0u) TAU[d] -= tp;\n"
        "    }\n"
        "    bool any_nf = simd_any(bad_nf);\n"
        "    bool any_rng = simd_any(bad_rng);\n"
        "    if (any_nf || any_rng) {\n"
        "        if (sg_i == 0u) bio_set_flag(st, any_nf ? BIO_ST_NONFINITE : BIO_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float s_w = simd_max(local_wmax);\n"
        "    float s_a = simd_max(local_sa);\n"
        "    for (uint k = 0u; k < 2u; k++) wt_r[k] /= s_w;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (s_a > 0.0f) {\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            for (uint k = 0u; k < 2u; k++) at_r[k][d] /= s_a;\n"
        "        }\n"
        "        if (sg_i < D) TAU[sg_i] /= s_a;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        float tau_nrm = bio_sqrt(simd_sum(sg_i < D ? TAU[sg_i] * TAU[sg_i] : 0.0f));\n"
        "        float tau_max = simd_max(tau_abs_l);\n"
        "        float tau_sc = (tau_max > 0.0f) ? (tau_abs_l / tau_max) : 0.0f;\n"
        "        float tau_raw_nrm = tau_max * bio_sqrt(simd_sum(tau_sc * tau_sc));\n"
        "        float g_stop = (0.1f * p.tol * (1.0f + tau_raw_nrm)) / s_a;\n"
        "        float g_min = 1e-6f * (1.0f + tau_nrm);\n"
        "        if (g_stop < g_min) g_stop = g_min;\n"
        "        float eps_reg = (p.reserve_reg > 0.0f)\n"
        "                            ? ((p.reserve_reg / s_a) * (s_w / s_a))\n"
        "                            : 0.0f;\n"
        "        if (!isfinite(eps_reg)) {\n"
        "            if (sg_i == 0u) bio_set_flag(st, BIO_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            for (uint k = 0u; k < 2u; k++) {\n"
        "                uint m = sg_i + k * 32u;\n"
        "                if (m < M) {\n"
        "                    float zm = 0.0f;\n"
        "                    for (uint d = 0u; d < D; d++) zm += at_r[k][d] * LAM[d];\n"
        "                    z_r[k] = zm;\n"
        "                    float am = zm / wt_r[k];\n"
        "                    if (am < 0.0f) am = 0.0f;\n"
        "                    if (am > 1.0f) am = 1.0f;\n"
        "                    act_r[k] = am;\n"
        "                }\n"
        "            }\n"
        "            for (uint d = 0u; d < D; d++) {\n"
        "                float s_gd = 0.0f;\n"
        "                for (uint k = 0u; k < 2u; k++) {\n"
        "                    if (sg_i + k * 32u < M) s_gd += at_r[k][d] * act_r[k];\n"
        "                }\n"
        "                float gd = simd_sum(s_gd) - TAU[d] + eps_reg * LAM[d];\n"
        "                if (sg_i == 0u) G[d] = gd;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float gnrm = bio_sqrt(simd_sum(sg_i < D ? G[sg_i] * G[sg_i] : 0.0f));\n"
        "            if (gnrm <= g_stop) break;\n"
        "\n"
        "            uint free_cnt_l = 0u;\n"
        "            float iw_arr[2] = {0.0f, 0.0f};\n"
        "            for (uint k = 0u; k < 2u; k++) {\n"
        "                uint m = sg_i + k * 32u;\n"
        "                if (m < M) {\n"
        "                    float zm = z_r[k], wm = wt_r[k];\n"
        "                    if (it == 0u || (zm > 0.0f && zm < wm)) {\n"
        "                        free_cnt_l++; iw_arr[k] = 1.0f / wm;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            uint n_free = simd_sum(free_cnt_l);\n"
        "            if (n_free == 0u) {\n"
        "                for (uint k = 0u; k < 2u; k++) {\n"
        "                    uint m = sg_i + k * 32u;\n"
        "                    if (m < M) {\n"
        "                        float zm = z_r[k], wm = wt_r[k], dir = 0.0f;\n"
        "                        for (uint d = 0u; d < D; d++) dir -= at_r[k][d] * G[d];\n"
        "                        if ((zm <= 0.0f && dir > 0.0f) || (zm >= wm && dir < 0.0f)) {\n"
        "                            free_cnt_l++; iw_arr[k] = 1.0f / wm;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                n_free = simd_sum(free_cnt_l);\n"
        "            }\n"
        "\n"
        "            if (n_free > 0u) {\n"
        "                for (uint r = 0u; r < D; r++) {\n"
        "                    for (uint c = 0u; c <= r; c++) {\n"
        "                        float acc = 0.0f;\n"
        "                        for (uint k = 0u; k < 2u; k++) {\n"
        "                            if (iw_arr[k] > 0.0f) acc += iw_arr[k] * at_r[k][r] * at_r[k][c];\n"
        "                        }\n"
        "                        float hv = simd_sum(acc) + (r == c ? eps_reg : 0.0f);\n"
        "                        if (sg_i == 0u) H[r * MAX_D + c] = hv;\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                if (sg_i == 0u) {\n"
        "                    float tr_h = 0.0f;\n"
        "                    for (uint d = 0u; d < D; d++) tr_h += H[d * MAX_D + d];\n"
        "                    float reg = 1e-9f * (tr_h / float(D) + 1e-6f);\n"
        "                    float Lf[MAX_D * MAX_D];\n"
        "                    bool solved = false;\n"
        "                    for (uint tries = 0u; tries < 8u && !solved; tries++) {\n"
        "                        bool ok = true;\n"
        "                        for (uint r = 0u; r < D && ok; r++) {\n"
        "                            for (uint c = 0u; c <= r; c++) {\n"
        "                                float s_v = H[r * MAX_D + c] + (r == c ? reg : 0.0f);\n"
        "                                for (uint k = 0u; k < c; k++) s_v -= Lf[r * MAX_D + k] * Lf[c * MAX_D + k];\n"
        "                                if (r == c) {\n"
        "                                    if (!(s_v > 1e-13f) || !isfinite(s_v)) { ok = false; break; }\n"
        "                                    Lf[r * MAX_D + r] = bio_sqrt(s_v);\n"
        "                                } else {\n"
        "                                    Lf[r * MAX_D + c] = s_v / Lf[c * MAX_D + c];\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                        if (ok) {\n"
        "                            float yv[MAX_D];\n"
        "                            for (uint r = 0u; r < D; r++) {\n"
        "                                float s_v = -G[r];\n"
        "                                for (uint k = 0u; k < r; k++) s_v -= Lf[r * MAX_D + k] * yv[k];\n"
        "                                yv[r] = s_v / Lf[r * MAX_D + r];\n"
        "                            }\n"
        "                            for (uint rr = D; rr > 0u; rr--) {\n"
        "                                uint r = rr - 1u;\n"
        "                                float s_v = yv[r];\n"
        "                                for (uint k = r + 1u; k < D; k++) s_v -= Lf[k * MAX_D + r] * STEP[k];\n"
        "                                STEP[r] = s_v / Lf[r * MAX_D + r];\n"
        "                            }\n"
        "                            solved = true;\n"
        "                        } else {\n"
        "                            reg = reg > 1e-9f ? reg * 100.0f : 1e-6f;\n"
        "                        }\n"
        "                    }\n"
        "                    if (!solved) for (uint d = 0u; d < D; d++) STEP[d] = -G[d];\n"
        "                    float gtd = 0.0f;\n"
        "                    for (uint d = 0u; d < D; d++) gtd += G[d] * STEP[d];\n"
        "                    if (!(gtd < 0.0f) || !isfinite(gtd)) {\n"
        "                        for (uint d = 0u; d < D; d++) STEP[d] = -G[d];\n"
        "                    }\n"
        "                }\n"
        "            } else if (sg_i < D) {\n"
        "                STEP[sg_i] = -G[sg_i];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            float gtd = simd_sum(sg_i < D ? G[sg_i] * STEP[sg_i] : 0.0f);\n"
        "            float dz_arr[2] = {0.0f, 0.0f};\n"
        "            for (uint k = 0u; k < 2u; k++) {\n"
        "                if (sg_i + k * 32u < M) {\n"
        "                    float dz = 0.0f;\n"
        "                    for (uint d = 0u; d < D; d++) dz += at_r[k][d] * STEP[d];\n"
        "                    dz_arr[k] = dz;\n"
        "                }\n"
        "            }\n"
        "            float lin_d = sg_i < D ? (-STEP[sg_i] * TAU[sg_i] + eps_reg * LAM[sg_i] * STEP[sg_i]) : 0.0f;\n"
        "            float quad_d = sg_i < D ? (0.5f * eps_reg * STEP[sg_i] * STEP[sg_i]) : 0.0f;\n"
        "\n"
        "            float alpha = 1.0f;\n"
        "            for (uint ls = 0u; ls < 20u; ls++) {\n"
        "                float2 dphi_l = float2(0.0f, 0.0f);\n"
        "                for (uint k = 0u; k < 2u; k++) {\n"
        "                    if (sg_i + k * 32u < M) {\n"
        "                        float z0 = z_r[k], adz = alpha * dz_arr[k], z1 = z0 + adz, wm = wt_r[k];\n"
        "                        float2 dpsi = float2(0.0f, 0.0f);\n"
        "                        if (z0 > 0.0f && z0 < wm && z1 > 0.0f && z1 < wm) {\n"
        "                            dpsi = df_two_prod(adz, (0.5f * (z0 + z1)) / wm);\n"
        "                        } else if (z0 >= wm && z1 >= wm) {\n"
        "                            dpsi = float2(adz, 0.0f);\n"
        "                        } else if (!(z0 <= 0.0f && z1 <= 0.0f)) {\n"
        "                            float2 p0 = (z0 >= wm) ? df_add(float2(z0, 0.0f), float2(-0.5f * wm, 0.0f))\n"
        "                                      : (z0 > 0.0f ? df_two_prod(0.5f * z0, z0 / wm) : float2(0.0f, 0.0f));\n"
        "                            float2 p1 = (z1 >= wm) ? df_add(float2(z1, 0.0f), float2(-0.5f * wm, 0.0f))\n"
        "                                      : (z1 > 0.0f ? df_two_prod(0.5f * z1, z1 / wm) : float2(0.0f, 0.0f));\n"
        "                            dpsi = df_sub(p1, p0);\n"
        "                        }\n"
        "                        dphi_l = df_add(dphi_l, dpsi);\n"
        "                    }\n"
        "                }\n"
        "                if (sg_i < D) {\n"
        "                    dphi_l = df_add(dphi_l, df_two_prod(alpha, lin_d));\n"
        "                    dphi_l = df_add(dphi_l, df_two_prod(alpha * alpha, quad_d));\n"
        "                }\n"
        "                float dphi = df_simd_sum(dphi_l).x;\n"
        "                if (dphi <= 1e-4f * alpha * gtd) break;\n"
        "                alpha *= 0.5f;\n"
        "            }\n"
        "            if (sg_i < D) LAM[sg_i] += alpha * STEP[sg_i];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float lam_nrm = simd_sum(sg_i < D ? LAM[sg_i] * LAM[sg_i] : 0.0f);\n"
        "            if (!isfinite(lam_nrm) || lam_nrm > 1e18f) break;\n"
        "        }\n"
        "\n"
        "        for (uint k = 0u; k < 2u; k++) {\n"
        "            if (sg_i + k * 32u < M) {\n"
        "                float zm = 0.0f;\n"
        "                for (uint d = 0u; d < D; d++) zm += at_r[k][d] * LAM[d];\n"
        "                float am = zm / wt_r[k];\n"
        "                if (am < 0.0f) am = 0.0f;\n"
        "                if (am > 1.0f) am = 1.0f;\n"
        "                act_r[k] = am;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    uint ob = f * M;\n"
        "    bool out_nf = false;\n"
        "    float ft_r[2] = {0.0f, 0.0f};\n"
        "    for (uint k = 0u; k < 2u; k++) {\n"
        "        uint m = sg_i + k * 32u;\n"
        "        if (m < M) {\n"
        "            float am = act_r[k];\n"
        "            float ft = fav_r[k] * am + fp_r[k];\n"
        "            if (!isfinite(am) || !isfinite(ft)) out_nf = true;\n"
        "            act_out[ob + m] = am;\n"
        "            forces_out[ob + m] = ft;\n"
        "            ft_r[k] = ft;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(out_nf)) {\n"
        "        if (sg_i == 0u) bio_set_flag(st, BIO_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    if (has_res || p.want_stats != 0u) {\n"
        "        BiomedSsq res_sq = {0.0f, 0.0f}, tau_sq = {0.0f, 0.0f};\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            float tr_p = 0.0f;\n"
        "            for (uint k = 0u; k < 2u; k++) {\n"
        "                uint m = sg_i + k * 32u;\n"
        "                if (m < M) tr_p += rmat[rb + d * M + m] * ft_r[k];\n"
        "            }\n"
        "            float tr = simd_sum(tr_p);\n"
        "            if (sg_i == 0u) {\n"
        "                float td = torques[tb + d];\n"
        "                ssq_add(res_sq, tr - td);\n"
        "                ssq_add(tau_sq, td);\n"
        "            }\n"
        "        }\n"
        "        if (sg_i == 0u) {\n"
        "            float res = res_sq.sc * bio_sqrt(res_sq.ss);\n"
        "            float tn = tau_sq.sc * bio_sqrt(tau_sq.ss);\n"
        "            if (has_res) {\n"
        "                res_out[f] = res;\n"
        "                if (!isfinite(res)) bio_set_flag(st, BIO_ST_NONFINITE);\n"
        "            }\n"
        "            if (p.want_stats != 0u && res <= p.tol * (1.0f + tn)) {\n"
        "                atomic_fetch_add_explicit(&st->counts[3], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_muscle_d8(\n"
        "    device const float *muscles [[buffer(0)]],\n"
        "    device const float *weights [[buffer(1)]],\n"
        "    device const float *kin [[buffer(2)]],\n"
        "    device const float *rmat [[buffer(3)]],\n"
        "    device const float *torques [[buffer(4)]],\n"
        "    device float *act_out [[buffer(5)]],\n"
        "    device float *forces_out [[buffer(6)]],\n"
        "    device float *curves_out [[buffer(7)]],\n"
        "    device float *res_out [[buffer(8)]],\n"
        "    device BiomedStat *st [[buffer(9)]],\n"
        "    constant BioMuscleP &p [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    threadgroup float sg_h[4][64];\n"
        "    threadgroup float sg_v[4][32];\n"
        "    uint sg_id = tid >> 5u;\n"
        "    muscle_impl<8u, 4u>(muscles, weights, kin, rmat, torques,\n"
        "                        act_out, forces_out, curves_out, res_out,\n"
        "                        st, p, tgid, tid, tg_skip, sg_h[sg_id], sg_v[sg_id]);\n"
        "}\n"
        "\n"
        "kernel void k_muscle(\n"
        "    device const float *muscles [[buffer(0)]],\n"
        "    device const float *weights [[buffer(1)]],\n"
        "    device const float *kin [[buffer(2)]],\n"
        "    device const float *rmat [[buffer(3)]],\n"
        "    device const float *torques [[buffer(4)]],\n"
        "    device float *act_out [[buffer(5)]],\n"
        "    device float *forces_out [[buffer(6)]],\n"
        "    device float *curves_out [[buffer(7)]],\n"
        "    device float *res_out [[buffer(8)]],\n"
        "    device BiomedStat *st [[buffer(9)]],\n"
        "    constant BioMuscleP &p [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    threadgroup float sg_h[2][256];\n"
        "    threadgroup float sg_v[2][64];\n"
        "    uint sg_id = tid >> 5u;\n"
        "    muscle_impl<16u, 2u>(muscles, weights, kin, rmat, torques,\n"
        "                         act_out, forces_out, curves_out, res_out,\n"
        "                         st, p, tgid, tid, tg_skip, sg_h[sg_id], sg_v[sg_id]);\n"
        "}\n"
        "\n"
        "// === PILLAR 6: 3D Pennes Bio-Heat, Vascular Stasis & Arrhenius/CEM43 ===\n"
        "kernel void k_bioheat_init(\n"
        "    device const float *temp_in [[buffer(0)]],\n"
        "    device const float *k_in [[buffer(1)]],\n"
        "    device const float *omg_in [[buffer(2)]],\n"
        "    device const float *qext_in [[buffer(3)]],\n"
        "    device const float *dmg_in [[buffer(4)]],\n"
        "    device float *dmg_out [[buffer(5)]],\n"
        "    device float *cem_out [[buffer(6)]],\n"
        "    device BiomedStat *st [[buffer(7)]],\n"
        "    constant BioHeatP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    const uint N = p.nx * p.ny * p.nz;\n"
        "    const bool has_k = (p.mask & 1u) != 0u;\n"
        "    const bool has_omg = (p.mask & 2u) != 0u;\n"
        "    const bool has_qext = (p.mask & 4u) != 0u;\n"
        "    const bool has_dmg = (p.mask & 8u) != 0u;\n"
        "    const bool has_cem = (p.mask & 16u) != 0u;\n"
        "    uint lfl = 0u;\n"
        "    for (uint i = gid; i < N; i += gsz) {\n"
        "        float tv = temp_in[i];\n"
        "        if (!isfinite(tv)) lfl |= BIO_ST_NONFINITE;\n"
        "        else if (!(tv + p.temp_kelvin_offset > 1.0f)) lfl |= BIO_ST_RANGE;\n"
        "        if (has_k) {\n"
        "            float kv = k_in[i];\n"
        "            if (!isfinite(kv)) lfl |= BIO_ST_NONFINITE;\n"
        "            else if (!(kv > 0.0f)) lfl |= BIO_ST_RANGE;\n"
        "        }\n"
        "        if (has_omg) {\n"
        "            float ov = omg_in[i];\n"
        "            if (!isfinite(ov)) lfl |= BIO_ST_NONFINITE;\n"
        "            else if (ov < 0.0f) lfl |= BIO_ST_RANGE;\n"
        "        }\n"
        "        if (has_qext && !isfinite(qext_in[i])) lfl |= BIO_ST_NONFINITE;\n"
        "        float dv = 0.0f;\n"
        "        if (has_dmg) {\n"
        "            dv = dmg_in[i];\n"
        "            if (!isfinite(dv)) lfl |= BIO_ST_NONFINITE;\n"
        "            else if (dv < 0.0f) lfl |= BIO_ST_RANGE;\n"
        "        }\n"
        "        dmg_out[i] = dv;\n"
        "        if (has_cem) cem_out[i] = 0.0f;\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "// 2.5D Z-streaming 16x16 XY halo-tiled Pennes Bio-Heat kernel\n"
        "kernel void k_bioheat_step(\n"
        "    device const float *t_cur [[buffer(0)]],\n"
        "    device const float *k_in [[buffer(1)]],\n"
        "    device const float *omg_in [[buffer(2)]],\n"
        "    device const float *qext_in [[buffer(3)]],\n"
        "    device float *t_nxt [[buffer(4)]],\n"
        "    device float *dmg_io [[buffer(5)]],\n"
        "    device float *cem_io [[buffer(6)]],\n"
        "    device BiomedStat *st [[buffer(7)]],\n"
        "    constant BioHeatP &p [[buffer(8)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = bio_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const bool has_k = (p.mask & 1u) != 0u;\n"
        "    const bool has_omg = (p.mask & 2u) != 0u;\n"
        "    const bool has_qext = (p.mask & 4u) != 0u;\n"
        "    const bool has_cem = (p.mask & 16u) != 0u;\n"
        "    const bool is_dir = (p.bc == 1u);\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    const uint plane = nx * ny;\n"
        "    const int x0 = int(tgid.x * 16u) - 1;\n"
        "    const int y0 = int(tgid.y * 16u) - 1;\n"
        "    const uint gx = tgid.x * 16u + ltid.x;\n"
        "    const uint gy = tgid.y * 16u + ltid.y;\n"
        "    const bool inb = (gx < nx && gy < ny);\n"
        "    const uint tc = (ltid.y + 1u) * 18u + (ltid.x + 1u);\n"
        "    const float dx2 = p.dx * p.dx, dy2 = p.dy * p.dy, dz2 = p.dz * p.dz;\n"
        "\n"
        "    threadgroup float st_sl[3][324];\n"
        "    threadgroup float sk_sl[3][324];\n"
        "\n"
        "    for (uint li = tid; li < 324u; li += 256u) {\n"
        "        uint ly = li / 18u, lx = li - ly * 18u;\n"
        "        int cx = clamp(x0 + int(lx), 0, int(nx) - 1);\n"
        "        int cy = clamp(y0 + int(ly), 0, int(ny) - 1);\n"
        "        uint ci = uint(cy) * nx + uint(cx);\n"
        "        float tv = t_cur[ci];\n"
        "        st_sl[0][li] = tv; st_sl[1][li] = tv;\n"
        "        if (has_k) { float kv = k_in[ci]; sk_sl[0][li] = kv; sk_sl[1][li] = kv; }\n"
        "    }\n"
        "    uint lfl = 0u;\n"
        "    uint sm = 0u, sc = 1u, sp = 2u;\n"
        "\n"
        "    for (uint gz = 0u; gz < nz; gz++) {\n"
        "        uint zload = (gz + 1u < nz) ? (gz + 1u) : (nz - 1u);\n"
        "        for (uint li = tid; li < 324u; li += 256u) {\n"
        "            uint ly = li / 18u, lx = li - ly * 18u;\n"
        "            int cx = clamp(x0 + int(lx), 0, int(nx) - 1);\n"
        "            int cy = clamp(y0 + int(ly), 0, int(ny) - 1);\n"
        "            uint ci = zload * plane + uint(cy) * nx + uint(cx);\n"
        "            st_sl[sp][li] = t_cur[ci];\n"
        "            if (has_k) sk_sl[sp][li] = k_in[ci];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (inb) {\n"
        "            uint idx = gz * plane + gy * nx + gx;\n"
        "            float t0 = st_sl[sc][tc];\n"
        "            float omg_dmg = dmg_io[idx];\n"
        "            float t_new;\n"
        "            if (is_dir && (gx == 0u || gx + 1u == nx || gy == 0u ||\n"
        "                           gy + 1u == ny || gz == 0u || gz + 1u == nz)) {\n"
        "                t_new = p.t_arterial;\n"
        "            } else {\n"
        "                float div_k = 0.0f;\n"
        "                if (!has_k) {\n"
        "                    float txp = (gx + 1u < nx) ? (st_sl[sc][tc + 1u] - t0) : 0.0f;\n"
        "                    float txm = (gx > 0u) ? (t0 - st_sl[sc][tc - 1u]) : 0.0f;\n"
        "                    float typ = (gy + 1u < ny) ? (st_sl[sc][tc + 18u] - t0) : 0.0f;\n"
        "                    float tym = (gy > 0u) ? (t0 - st_sl[sc][tc - 18u]) : 0.0f;\n"
        "                    float tzp = (gz + 1u < nz) ? (st_sl[sp][tc] - t0) : 0.0f;\n"
        "                    float tzm = (gz > 0u) ? (t0 - st_sl[sm][tc]) : 0.0f;\n"
        "                    div_k = p.k_uniform * ((txp - txm) / dx2 + (typ - tym) / dy2 + (tzp - tzm) / dz2);\n"
        "                } else {\n"
        "                    float k0 = sk_sl[sc][tc];\n"
        "                    float fxp = (gx + 1u < nx) ? bio_harmonic_k(k0, sk_sl[sc][tc + 1u]) * (st_sl[sc][tc + 1u] - t0) : 0.0f;\n"
        "                    float fxm = (gx > 0u) ? bio_harmonic_k(k0, sk_sl[sc][tc - 1u]) * (t0 - st_sl[sc][tc - 1u]) : 0.0f;\n"
        "                    float fyp = (gy + 1u < ny) ? bio_harmonic_k(k0, sk_sl[sc][tc + 18u]) * (st_sl[sc][tc + 18u] - t0) : 0.0f;\n"
        "                    float fym = (gy > 0u) ? bio_harmonic_k(k0, sk_sl[sc][tc - 18u]) * (t0 - st_sl[sc][tc - 18u]) : 0.0f;\n"
        "                    float fzp = (gz + 1u < nz) ? bio_harmonic_k(k0, sk_sl[sp][tc]) * (st_sl[sp][tc] - t0) : 0.0f;\n"
        "                    float fzm = (gz > 0u) ? bio_harmonic_k(k0, sk_sl[sm][tc]) * (t0 - st_sl[sm][tc]) : 0.0f;\n"
        "                    div_k = (fxp - fxm) / dx2 + (fyp - fym) / dy2 + (fzp - fzm) / dz2;\n"
        "                }\n"
        "                float w0 = has_omg ? omg_in[idx] : p.omega_b0;\n"
        "                float w_eff = p.stasis_beta > 0.0f ? w0 * exp(-p.stasis_beta * omg_dmg) : w0;\n"
        "                float q_ext = has_qext ? qext_in[idx] : 0.0f;\n"
        "                float gam = (w_eff * p.rho_b_cb) / p.rho_c;\n"
        "                float s_heat = (div_k + p.q_met + q_ext) / p.rho_c;\n"
        "                float z_exp = gam * p.dt;\n"
        "                if (z_exp > 0.0f) {\n"
        "                    t_new = p.t_arterial + (t0 - p.t_arterial) * exp(-z_exp) +\n"
        "                            s_heat * p.dt * bio_phi1_neg(z_exp);\n"
        "                } else {\n"
        "                    t_new = t0 + s_heat * p.dt;\n"
        "                }\n"
        "            }\n"
        "            float t_mid = 0.5f * (t0 + t_new);\n"
        "            float t_k = t_mid + p.temp_kelvin_offset;\n"
        "            if (!isfinite(t_new) || !isfinite(t_k)) {\n"
        "                lfl |= BIO_ST_NONFINITE;\n"
        "                t_nxt[idx] = 0.0f;\n"
        "            } else if (!(t_k > 1.0f)) {\n"
        "                lfl |= BIO_ST_RANGE;\n"
        "                t_nxt[idx] = t_new;\n"
        "            } else {\n"
        "                float d_omg = 0.0f;\n"
        "                if (p.has_arrh != 0u) {\n"
        "                    float ex = p.log_arrh_a - p.ea_r / t_k;\n"
        "                    if (ex > -88.0f) d_omg = p.dt * exp(ex);\n"
        "                }\n"
        "                float dmg_new = omg_dmg + d_omg;\n"
        "                if (!isfinite(dmg_new)) { lfl |= BIO_ST_NONFINITE; dmg_new = 0.0f; }\n"
        "                t_nxt[idx] = t_new;\n"
        "                dmg_io[idx] = dmg_new;\n"
        "                if (has_cem) {\n"
        "                    float t_c = t_k - 273.15f;\n"
        "                    float lnr = t_c >= 43.0f ? BIO_LN2 : BIO_LN4;\n"
        "                    float ce_exp = (t_c - 43.0f) * lnr;\n"
        "                    float d_cem = 0.0f;\n"
        "                    if (ce_exp > -88.0f) d_cem = (p.dt / 60.0f) * exp(ce_exp);\n"
        "                    float cem_new = cem_io[idx] + d_cem;\n"
        "                    if (!isfinite(cem_new)) { lfl |= BIO_ST_NONFINITE; cem_new = 0.0f; }\n"
        "                    cem_io[idx] = cem_new;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint tmp = sm; sm = sc; sc = sp; sp = tmp;\n"
        "    }\n"
        "    if (lfl != 0u) bio_set_flag(st, lfl);\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, MTLSharedEvent Scratch Pool & Adaptive HETERO Calibration
// ---------------------------------------------------------------------------

typedef enum bio_kp_id {
    KP_INIT_STAT = 0,
    KP_REDUCE_STATS,
    KP_WRITE_SUMMARY,
    KP_CARDIAC_INIT,
    KP_CARDIAC_2D,
    KP_CARDIAC_3D,
    KP_HEMO_TG128,
    KP_HEMO_TG256,
    KP_HEMO_TG1024,
    KP_HEMO_LG_INIT,
    KP_HEMO_LG_BC,
    KP_HEMO_LG_STAGE,
    KP_HEMO_LG_FIN,
    KP_HGO,
    KP_PBPK,
    KP_MUSCLE_VAL,
    KP_MUSCLE_D8,
    KP_MUSCLE,
    KP_BIOHEAT_INIT,
    KP_BIOHEAT_STEP,
    KP_COUNT
} bio_kp_id;

static const char *const k_bio_kp_names[KP_COUNT] = {
    "k_init_stat",       "k_reduce_stats",  "k_write_summary",
    "k_cardiac_init",    "k_cardiac_step_2d", "k_cardiac_step_3d",
    "k_hemo_tg128",      "k_hemo_tg256",    "k_hemo_tg1024",
    "k_hemo_lg_init",    "k_hemo_lg_bc_slopes", "k_hemo_lg_stage",
    "k_hemo_lg_fin",     "k_hgo",           "k_pbpk",
    "k_muscle_val_sh",   "k_muscle_d8",     "k_muscle",
    "k_bioheat_init",    "k_bioheat_step",
};

typedef struct biomed_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[KP_COUNT];
    id<MTLBuffer> dummy_buf;
} biomed_gpu_cache;

#define BIO_MAX_DEV_CACHES 8u
static pthread_mutex_t g_bio_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static biomed_gpu_cache *g_bio_caches[BIO_MAX_DEV_CACHES];
static uint32_t g_bio_cache_count = 0u;

static biomed_gpu_cache *get_biomed_cache(id<MTLDevice> dev, char *msg,
                                          size_t msg_sz)
{
    pthread_mutex_lock(&g_bio_cache_lock);
    for (uint32_t i = 0u; i < g_bio_cache_count; i++) {
        if (g_bio_caches[i]->dev == dev) {
            biomed_gpu_cache *c = g_bio_caches[i];
            pthread_mutex_unlock(&g_bio_cache_lock);
            return c;
        }
    }
    biomed_gpu_cache *c =
        (biomed_gpu_cache *)calloc(1u, sizeof(biomed_gpu_cache));
    if (c == NULL) {
        pthread_mutex_unlock(&g_bio_cache_lock);
        set_msg(msg, msg_sz, "out of memory allocating Metal cache");
        return NULL;
    }
    c->dev = dev;

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:96000u];
        [src appendString:biomed_msl_part1()];
        [src appendString:biomed_msl_part2()];
        [src appendString:biomed_msl_part3()];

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
            pthread_mutex_unlock(&g_bio_cache_lock);
            return NULL;
        }

        for (uint32_t k = 0u; k < KP_COUNT; k++) {
            NSString *fn = [NSString stringWithUTF8String:k_bio_kp_names[k]];
            id<MTLFunction> f = [c->lib newFunctionWithName:fn];
            if (f == nil) {
                char buf[128];
                snprintf(buf, sizeof buf, "missing Metal kernel %s",
                         k_bio_kp_names[k]);
                set_msg(msg, msg_sz, buf);
                free(c);
                pthread_mutex_unlock(&g_bio_cache_lock);
                return NULL;
            }
            c->pso[k] = [dev newComputePipelineStateWithFunction:f error:&err];
            if (c->pso[k] == nil) {
                set_msg(msg, msg_sz,
                        err != nil ? err.localizedDescription.UTF8String
                                   : "pipeline creation failed");
                free(c);
                pthread_mutex_unlock(&g_bio_cache_lock);
                return NULL;
            }
        }
        c->dummy_buf =
            [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        if (c->dummy_buf == nil) {
            set_msg(msg, msg_sz, "failed to allocate Metal dummy buffer");
            free(c);
            pthread_mutex_unlock(&g_bio_cache_lock);
            return NULL;
        }
    }

    if (g_bio_cache_count < BIO_MAX_DEV_CACHES) {
        g_bio_caches[g_bio_cache_count++] = c;
    }
    pthread_mutex_unlock(&g_bio_cache_lock);
    return c;
}

typedef enum bio_sh_slot { SH_STAT = 0, SH_COUNT } bio_sh_slot;
typedef enum bio_pv_slot {
    PV_A = 0,
    PV_B,
    PV_C,
    PV_D,
    PV_E,
    PV_F,
    PV_G,
    PV_COUNT
} bio_pv_slot;

@interface BmBiomedScratch : NSObject {
  @public
    id<MTLBuffer> _sh[SH_COUNT];
    id<MTLBuffer> _pv[PV_COUNT];
    size_t _pv_sz[PV_COUNT];
    size_t _pv_total;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
- (BOOL)ensurePrivSlot:(bio_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes;
@end

@implementation BmBiomedScratch
- (BOOL)ensurePrivSlot:(bio_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    if (_pv[slot] != nil && _pv_sz[slot] >= bytes) return YES;
    size_t delta = bytes - _pv_sz[slot];
    if (_pv_total + delta > BIO_SCRATCH_MAX_TOTAL) return NO;
    id<MTLBuffer> nb =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (nb == nil) return NO;
    _pv[slot] = nb;
    _pv_total += delta;
    _pv_sz[slot] = bytes;
    return YES;
}
@end

@interface BmBiomedScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmBiomedScratch *> *_free;
}
- (BmBiomedScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmBiomedScratch *)sc;
@end

@implementation BmBiomedScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [NSMutableArray arrayWithCapacity:BIO_POOL_KEEP];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmBiomedScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmBiomedScratch *found = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmBiomedScratch *c = _free[i];
        if (c.doneEvent.signaledValue >= c.doneSig) {
            found = c;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (found != nil) return found;

    BmBiomedScratch *sc = [[BmBiomedScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = [dev newSharedEvent];
    sc.doneSig = 0ull;
    sc->_sh[SH_STAT] =
        [dev newBufferWithLength:sizeof(BiomedStatHost)
                         options:MTLResourceStorageModeShared];
    if (sc.doneEvent == nil || sc->_sh[SH_STAT] == nil) return nil;
    return sc;
}
- (void)recycle:(BmBiomedScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < BIO_POOL_KEEP) {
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

typedef enum bio_hop_id {
    HOP_HEMO = 0,
    HOP_HGO,
    HOP_PBPK,
    HOP_MUSCLE,
    HOP_COUNT
} bio_hop_id;

#define BIO_CAL_SLOTS 16u

typedef struct bio_hetero_track {
    uint64_t key;
    uint32_t calls;
    double frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
} bio_hetero_track;

struct bm_gpu_biomed {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    biomed_gpu_cache *cache;
    BmBiomedScratchPool *pool;
    bm_biomed_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    bio_hetero_track cal[HOP_COUNT][BIO_CAL_SLOTS];
    uint32_t cal_rr[HOP_COUNT];
};

static pthread_mutex_t g_biomed_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static biomed_gpu_cache *lazy_cache_build(bm_gpu_biomed *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    biomed_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_biomed_build_lock);
    if (c->cache == NULL) {
        biomed_gpu_cache *built = get_biomed_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    biomed_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_biomed_build_lock);
    return out;
}

static biomed_gpu_cache *lazy_cache_get(const bm_gpu_biomed *ctx_in)
{
    return lazy_cache_build((bm_gpu_biomed *)ctx_in, NULL, 0u);
}

static uint64_t bio_shape_key(uint32_t op, uint64_t a, uint64_t b, uint64_t c,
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

static bio_hetero_track *hetero_find_locked(bm_gpu_biomed *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    bio_hetero_track *tbl = ctx->cal[op];
    for (uint32_t i = 0u; i < BIO_CAL_SLOTS; i++) {
        if (tbl[i].key == key) return &tbl[i];
    }
    for (uint32_t i = 0u; i < BIO_CAL_SLOTS; i++) {
        if (tbl[i].key == 0ull) {
            memset(&tbl[i], 0, sizeof tbl[i]);
            tbl[i].key = key;
            tbl[i].frac = init_frac;
            return &tbl[i];
        }
    }
    uint32_t idx = ctx->cal_rr[op]++ & (BIO_CAL_SLOTS - 1u);
    memset(&tbl[idx], 0, sizeof tbl[idx]);
    tbl[idx].key = key;
    tbl[idx].frac = init_frac;
    return &tbl[idx];
}

static double hetero_choose_frac(bm_gpu_biomed *ctx, uint32_t op, uint64_t key,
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
    bio_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    int cpu_strong = (tr->gpu_rate > 0.0 && tr->cpu_rate >= 0.35 * tr->gpu_rate);
    if (c == 0u) {
        *is_probe_out = 0;
        f = init_frac;
    } else if (c == 1u) {
        *is_probe_out = 1;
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
        } else if (tr->gpu_alone_ns <= 0.0 || tr->frac >= 0.50 ||
                   (!cpu_strong && tr->frac >= 0.40)) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac > 0.0 && tr->frac <= 0.30) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == BIO_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (BIO_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (tr->split_wall_ns <= 0.0) {
            f = (f <= 0.0) ? 1.0 : (cpu_strong ? 0.0 : 1.0);
        } else if (f <= 0.0) {
            f = BIO_HETERO_MIN_FRAC;
        } else if (f >= 1.0) {
            double pf = init_frac;
            if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
                pf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
            }
            if (pf < 0.85) pf = 0.85;
            if (pf > BIO_HETERO_MAX_FRAC) pf = BIO_HETERO_MAX_FRAC;
            f = pf;
        }
    } else if ((c & (BIO_HETERO_WINDOW - 1u)) == BIO_HETERO_ALONE_TICK) {
        if (tr->split_wall_ns > 0.0) {
            if (f >= 0.70 || (!cpu_strong && f >= 0.40)) {
                *is_probe_out = 2;
                f = 1.0;
            } else if (f > 0.0 && f <= 0.25 && cpu_strong) {
                *is_probe_out = 2;
                f = 0.0;
            }
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_biomed *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    bio_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - BIO_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     BIO_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - BIO_HETERO_HYSTERESIS)) {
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
                               : (1.0 - BIO_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     BIO_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - BIO_HETERO_HYSTERESIS)) {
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
    double oh = (double)BIO_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns + 0.7 * oh;
        if (wall_ns > c_ns * 1.05 && wall_ns > eff_g) eff_g = wall_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * BIO_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * BIO_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - BIO_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           BIO_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * BIO_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * BIO_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - BIO_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           BIO_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < BIO_HETERO_MIN_FRAC) nf = BIO_HETERO_MIN_FRAC;
        if (nf > BIO_HETERO_MAX_FRAC) nf = BIO_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - BIO_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - BIO_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= BIO_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static inline void bind_buf_or_dummy(id<MTLComputeCommandEncoder> enc,
                                     bm_biomed_buf b, id<MTLBuffer> dummy,
                                     NSUInteger idx)
{
    if (b.buf != NULL) {
        [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off atIndex:idx];
    } else {
        [enc setBuffer:dummy offset:0u atIndex:idx];
    }
}

static inline void encode_init_stat(id<MTLComputeCommandEncoder> enc,
                                    biomed_gpu_cache *cache,
                                    BmBiomedScratch *sc)
{
    [enc setComputePipelineState:cache->pso[KP_INIT_STAT]];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static inline void encode_write_summary(id<MTLComputeCommandEncoder> enc,
                                        biomed_gpu_cache *cache,
                                        BmBiomedScratch *sc,
                                        bm_biomed_buf summary,
                                        const BioSumP *sp)
{
    if (summary.buf == NULL) return;
    [enc setComputePipelineState:cache->pso[KP_WRITE_SUMMARY]];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:0u];
    [enc setBuffer:(__bridge id<MTLBuffer>)summary.buf
            offset:summary.off
           atIndex:1u];
    [enc setBytes:sp length:sizeof *sp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static inline void spin_wait_event(BmBiomedScratch *sc, id<MTLCommandBuffer> cb,
                                   uint64_t sig)
{
    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > BIO_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
}

static inline double read_gpu_ns(id<MTLCommandBuffer> cb, double fallback_ns)
{
    double s = cb.GPUStartTime, e = cb.GPUEndTime;
    if (!(e > s)) {
        [cb waitUntilCompleted];
        s = cb.GPUStartTime;
        e = cb.GPUEndTime;
    }
    return (e > s) ? (e - s) * 1e9 : fallback_ns;
}

// ---------------------------------------------------------------------------
// Context Lifecycle & Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_biomed_create(void *device, void *queue, bm_biomed_mode mode,
                               bm_gpu_biomed **out, char *message,
                               size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (device == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid device or biomed mode");
        return BM_ERR_ARG;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q =
        queue != NULL ? (__bridge id<MTLCommandQueue>)queue
                      : [dev newCommandQueue];
    if (q == nil) {
        set_msg(message, message_size, "failed to create Metal command queue");
        return BM_ERR_METAL;
    }
    if (q.device != dev) {
        set_msg(message, message_size, "queue does not belong to device");
        return BM_ERR_ARG;
    }

    BmBiomedScratchPool *pool = [[BmBiomedScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory creating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_biomed *ctx = (bm_gpu_biomed *)calloc(1u, sizeof(bm_gpu_biomed));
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
    if (mode != BM_BIOMED_CPU && mode != BM_BIOMED_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_biomed_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_biomed_free(bm_gpu_biomed *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_biomed_set_split(bm_gpu_biomed *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

// ===========================================================================
// PILLAR 1 GPU: 2D/3D Anisotropic Cardiac Electrophysiology Monodomain PDE
// ===========================================================================

static bm_status validate_cardiac_bufs(
    bm_gpu_biomed *ctx, bm_biomed_buf v_in, bm_biomed_buf w_in,
    bm_biomed_buf fibers_in, bm_biomed_buf stim_in, bm_biomed_buf v_out,
    bm_biomed_buf w_out, bm_biomed_buf act_time_out, bm_biomed_buf apd90_out,
    bm_biomed_buf summary, const bm_biomed_cardiac_params *params,
    int *any_priv_out)
{
    bm_status st = bm_biomed_cardiac_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t N =
        (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    const size_t sz1 = N * sizeof(float);
    const size_t sz3 = 3u * sz1;

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)v_in.buf, v_in.off, sz1) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)w_in.buf, w_in.off, sz1) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)v_out.buf, v_out.off, sz1) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)w_out.buf, w_out.off, sz1)) {
        return BM_ERR_ARG;
    }
    if (fibers_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)fibers_in.buf,
                     fibers_in.off, sz3)) {
        return BM_ERR_ARG;
    }
    if (stim_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)stim_in.buf,
                     stim_in.off, sz1)) {
        return BM_ERR_ARG;
    }
    if (act_time_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)act_time_out.buf,
                     act_time_out.off, sz1)) {
        return BM_ERR_ARG;
    }
    if (apd90_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)apd90_out.buf,
                     apd90_out.off, sz1)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf,
                     summary.off, BIO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bio_mtl_range ins[4] = {
        {(__bridge id<MTLBuffer>)v_in.buf, v_in.off, sz1},
        {(__bridge id<MTLBuffer>)w_in.buf, w_in.off, sz1},
        {(__bridge id<MTLBuffer>)fibers_in.buf, fibers_in.off,
         fibers_in.buf != NULL ? sz3 : 0u},
        {(__bridge id<MTLBuffer>)stim_in.buf, stim_in.off,
         stim_in.buf != NULL ? sz1 : 0u},
    };
    bio_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)v_out.buf, v_out.off, sz1},
        {(__bridge id<MTLBuffer>)w_out.buf, w_out.off, sz1},
        {(__bridge id<MTLBuffer>)act_time_out.buf, act_time_out.off,
         act_time_out.buf != NULL ? sz1 : 0u},
        {(__bridge id<MTLBuffer>)apd90_out.buf, apd90_out.off,
         apd90_out.buf != NULL ? sz1 : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? BIO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)v_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)w_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)fibers_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)stim_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)v_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)w_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)act_time_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)apd90_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status cardiac_encode_core(
    bm_gpu_biomed *ctx, id<MTLCommandBuffer> cb, BmBiomedScratch *sc,
    bm_biomed_buf v_in, bm_biomed_buf w_in, bm_biomed_buf fibers_in,
    bm_biomed_buf stim_in, bm_biomed_buf v_out, bm_biomed_buf w_out,
    bm_biomed_buf act_time_out, bm_biomed_buf apd90_out, bm_biomed_buf summary,
    const bm_biomed_cardiac_params *params, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const size_t N =
        (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    const size_t sz1 = N * sizeof(float);
    const size_t sz3 = 3u * sz1;
    const int has_fib = (fibers_in.buf != NULL);
    const int need_act =
        (act_time_out.buf != NULL || apd90_out.buf != NULL || want_stats);
    const int scratch_act = (need_act && act_time_out.buf == NULL);

    if (params->n_steps > 1u) {
        if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:sz1] ||
            ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:sz1]) {
            return BM_ERR_MEMORY;
        }
    }
    if (has_fib && ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:sz3]) {
        return BM_ERR_MEMORY;
    }
    if (scratch_act && ![sc ensurePrivSlot:PV_D device:ctx->dev bytes:sz1]) {
        return BM_ERR_MEMORY;
    }

    BioCardiacP cp;
    memset(&cp, 0, sizeof cp);
    cp.nx = params->nx;
    cp.ny = params->ny;
    cp.nz = params->nz;
    cp.n_steps = params->n_steps;
    cp.ionic_model = (uint32_t)params->ionic_model;
    cp.mask = (has_fib ? 1u : 0u) | (stim_in.buf != NULL ? 2u : 0u) |
              (need_act ? 4u : 0u) | (apd90_out.buf != NULL ? 8u : 0u);
    cp.want_stats = want_stats ? 1u : 0u;
    cp.dx = params->dx;
    cp.dy = params->dy;
    cp.dz = params->dz;
    cp.dt = params->dt;
    cp.d_par = params->d_par;
    cp.d_perp = params->d_perp;
    cp.k_ap = params->k_ap;
    cp.a_ap = params->a_ap;
    cp.eps0 = params->eps0;
    cp.mu1 = params->mu1;
    cp.mu2 = params->mu2;
    cp.tau_in = params->tau_in;
    cp.tau_out = params->tau_out;
    cp.tau_open = params->tau_open;
    cp.tau_close = params->tau_close;
    cp.v_gate = params->v_gate;
    cp.v_act_thresh = params->v_act_thresh;
    cp.v_rep_thresh = params->v_rep_thresh;

    id<MTLBuffer> fib_buf = has_fib ? sc->_pv[PV_C] : lazy_cache_get(ctx)->dummy_buf;
    id<MTLBuffer> act_buf =
        act_time_out.buf != NULL
            ? (__bridge id<MTLBuffer>)act_time_out.buf
            : (scratch_act ? sc->_pv[PV_D] : lazy_cache_get(ctx)->dummy_buf);
    size_t act_off = act_time_out.buf != NULL ? act_time_out.off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, lazy_cache_get(ctx), sc);

    uint32_t init_tgs = div_up((uint32_t)N, 256u);
    if (init_tgs > 512u) init_tgs = 512u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_CARDIAC_INIT]];
    [enc setBuffer:(__bridge id<MTLBuffer>)v_in.buf offset:v_in.off atIndex:0u];
    [enc setBuffer:(__bridge id<MTLBuffer>)w_in.buf offset:w_in.off atIndex:1u];
    bind_buf_or_dummy(enc, fibers_in, lazy_cache_get(ctx)->dummy_buf, 2u);
    bind_buf_or_dummy(enc, stim_in, lazy_cache_get(ctx)->dummy_buf, 3u);
    [enc setBuffer:fib_buf offset:0u atIndex:4u];
    [enc setBuffer:act_buf offset:act_off atIndex:5u];
    bind_buf_or_dummy(enc, apd90_out, lazy_cache_get(ctx)->dummy_buf, 6u);
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
    [enc setBytes:&cp length:sizeof cp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(init_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t pso_id = (params->nz == 1u) ? KP_CARDIAC_2D : KP_CARDIAC_3D;
    MTLSize grid =
        MTLSizeMake(div_up(params->nx, 16u), div_up(params->ny, 16u), 1u);
    MTLSize tg = MTLSizeMake(16u, 16u, 1u);

    id<MTLBuffer> vin_b = (__bridge id<MTLBuffer>)v_in.buf;
    id<MTLBuffer> win_b = (__bridge id<MTLBuffer>)w_in.buf;
    id<MTLBuffer> vout_b = (__bridge id<MTLBuffer>)v_out.buf;
    id<MTLBuffer> wout_b = (__bridge id<MTLBuffer>)w_out.buf;

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[pso_id]];
    for (uint32_t s = 0u; s < params->n_steps; s++) {
        int to_out = (((params->n_steps - 1u - s) & 1u) == 0u);
        id<MTLBuffer> vc = (s == 0u) ? vin_b : (to_out ? sc->_pv[PV_A] : vout_b);
        size_t vco = (s == 0u) ? v_in.off : (to_out ? 0u : v_out.off);
        id<MTLBuffer> wc = (s == 0u) ? win_b : (to_out ? sc->_pv[PV_B] : wout_b);
        size_t wco = (s == 0u) ? w_in.off : (to_out ? 0u : w_out.off);
        id<MTLBuffer> vn = to_out ? vout_b : sc->_pv[PV_A];
        size_t vno = to_out ? v_out.off : 0u;
        id<MTLBuffer> wn = to_out ? wout_b : sc->_pv[PV_B];
        size_t wno = to_out ? w_out.off : 0u;

        double t_cur = (double)s * (double)params->dt;
        cp.step = s;
        cp.stim_on_f = (stim_in.buf != NULL &&
                        t_cur >= (double)params->stim_start &&
                        t_cur < (double)params->stim_end)
                           ? 1.0f
                           : 0.0f;

        [enc setBuffer:vc offset:vco atIndex:0u];
        [enc setBuffer:wc offset:wco atIndex:1u];
        [enc setBuffer:fib_buf offset:0u atIndex:2u];
        bind_buf_or_dummy(enc, stim_in, lazy_cache_get(ctx)->dummy_buf, 3u);
        [enc setBuffer:vn offset:vno atIndex:4u];
        [enc setBuffer:wn offset:wno atIndex:5u];
        [enc setBuffer:act_buf offset:act_off atIndex:6u];
        bind_buf_or_dummy(enc, apd90_out, lazy_cache_get(ctx)->dummy_buf, 7u);
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:8u];
        [enc setBytes:&cp length:sizeof cp atIndex:9u];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }

    if (want_stats) {
        BioRedP rp;
        memset(&rp, 0, sizeof rp);
        rp.count = (uint32_t)N;
        rp.col_a = 1u; // count act_buf >= 0 -> counts[3]
        rp.mode = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_REDUCE_STATS]];
        [enc setBuffer:vout_b offset:v_out.off atIndex:0u];
        [enc setBuffer:wout_b offset:w_out.off atIndex:1u];
        [enc setBuffer:act_buf offset:act_off atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&rp length:sizeof rp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        BioSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_steps;
        sp.c0 = params->nx;
        sp.c1 = params->ny;
        sp.c2 = params->nz;
        sp.div_tot = (uint32_t)N;
        sp.div_aux = (uint32_t)N;
        sp.use_counts = 1u;
        encode_write_summary(enc, lazy_cache_get(ctx), sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_biomed_cardiac_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf v_in, bm_biomed_buf w_in,
    bm_biomed_buf fibers_in, bm_biomed_buf stim_in, bm_biomed_buf v_out,
    bm_biomed_buf w_out, bm_biomed_buf act_time_out, bm_biomed_buf apd90_out,
    bm_biomed_buf summary, const bm_biomed_cardiac_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_cardiac_bufs(
        ctx, v_in, w_in, fibers_in, stim_in, v_out, w_out, act_time_out,
        apd90_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = cardiac_encode_core(ctx, mcb, sc, v_in, w_in, fibers_in, stim_in,
                             v_out, w_out, act_time_out, apd90_out, summary,
                             params, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_biomed_cardiac_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf v_in, bm_biomed_buf w_in,
    bm_biomed_buf fibers_in, bm_biomed_buf stim_in, bm_biomed_buf v_out,
    bm_biomed_buf w_out, bm_biomed_buf act_time_out, bm_biomed_buf apd90_out,
    const bm_biomed_cardiac_params *params, bm_biomed_info *info)
{
    int any_priv = 0;
    bm_biomed_buf null_buf = {NULL, 0u};
    bm_status st = validate_cardiac_bufs(
        ctx, v_in, w_in, fibers_in, stim_in, v_out, w_out, act_time_out,
        apd90_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BIOMED_CPU || ctx->mode == BM_BIOMED_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    bm_biomed_mode eff = ctx->mode;
    if (eff == BM_BIOMED_AUTO || eff == BM_BIOMED_HETERO) eff = BM_BIOMED_GPU;
    if (eff == BM_BIOMED_CPU) {
        return bm_cpu_biomed_cardiac_f32(
            shared_f32_ro(v_in), shared_f32_ro(w_in), shared_f32_ro(fibers_in),
            shared_f32_ro(stim_in), shared_f32_rw(v_out), shared_f32_rw(w_out),
            shared_f32_rw(act_time_out), shared_f32_rw(apd90_out), params,
            info);
    }

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    uint64_t wt0 = bm_cpu_now_ns();
    st = cardiac_encode_core(ctx, cb, sc, v_in, w_in, fibers_in, stim_in, v_out,
                             w_out, act_time_out, apd90_out, null_buf, params,
                             info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    spin_wait_event(sc, cb, sig);

    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = info != NULL ? read_gpu_ns(cb, wall_ns) : wall_ns;
    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    BiomedStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    if (gst != BM_OK) return gst;

    if (info != NULL) {
        size_t N =
            (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)N;
        info->iterations = params->n_steps;
        info->counts[0] = params->nx;
        info->counts[1] = params->ny;
        info->counts[2] = params->nz;
        info->counts[3] = hs.counts[3];
        info->total_value = (double)hs.total / (double)N;
        info->aux_value = (double)hs.aux / (double)N;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, N);
        info->output_peak = (double)hs.peak;
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2 GPU & HETERO: 1D Nonlinear Arterial Hemodynamics & Windkessel
// ===========================================================================

static bm_status validate_hemo_bufs(
    bm_gpu_biomed *ctx, bm_biomed_buf vessels_in, bm_biomed_buf area_in,
    bm_biomed_buf flow_in, bm_biomed_buf pw_in, bm_biomed_buf qin_wave_in,
    bm_biomed_buf area_out, bm_biomed_buf flow_out, bm_biomed_buf pressure_out,
    bm_biomed_buf pw_out, bm_biomed_buf metrics_out, bm_biomed_buf summary,
    const bm_biomed_hemodyn_params *params, int *any_priv_out)
{
    bm_status st = bm_biomed_hemodyn_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint32_t B = params->n_vessels;
    const uint32_t nc = params->n_cells;
    const size_t sz_v = (size_t)B * 8u * sizeof(float);
    const size_t sz_c = (size_t)B * (size_t)nc * sizeof(float);
    const size_t sz_pw = (size_t)B * sizeof(float);
    const size_t sz_w = (size_t)B * (size_t)params->n_steps * sizeof(float);
    const size_t sz_m = (size_t)B * 4u * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)vessels_in.buf,
                     vessels_in.off, sz_v) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)area_in.buf, area_in.off,
                     sz_c) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)flow_in.buf, flow_in.off,
                     sz_c) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)area_out.buf,
                     area_out.off, sz_c) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)flow_out.buf,
                     flow_out.off, sz_c) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)pressure_out.buf,
                     pressure_out.off, sz_c)) {
        return BM_ERR_ARG;
    }
    if (pw_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)pw_in.buf, pw_in.off,
                     sz_pw)) {
        return BM_ERR_ARG;
    }
    if (qin_wave_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)qin_wave_in.buf,
                     qin_wave_in.off, sz_w)) {
        return BM_ERR_ARG;
    }
    if (pw_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)pw_out.buf, pw_out.off,
                     sz_pw)) {
        return BM_ERR_ARG;
    }
    if (metrics_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)metrics_out.buf,
                     metrics_out.off, sz_m)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf,
                     summary.off, BIO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bio_mtl_range ins[5] = {
        {(__bridge id<MTLBuffer>)vessels_in.buf, vessels_in.off, sz_v},
        {(__bridge id<MTLBuffer>)area_in.buf, area_in.off, sz_c},
        {(__bridge id<MTLBuffer>)flow_in.buf, flow_in.off, sz_c},
        {(__bridge id<MTLBuffer>)pw_in.buf, pw_in.off,
         pw_in.buf != NULL ? sz_pw : 0u},
        {(__bridge id<MTLBuffer>)qin_wave_in.buf, qin_wave_in.off,
         qin_wave_in.buf != NULL ? sz_w : 0u},
    };
    bio_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)area_out.buf, area_out.off, sz_c},
        {(__bridge id<MTLBuffer>)flow_out.buf, flow_out.off, sz_c},
        {(__bridge id<MTLBuffer>)pressure_out.buf, pressure_out.off, sz_c},
        {(__bridge id<MTLBuffer>)pw_out.buf, pw_out.off,
         pw_out.buf != NULL ? sz_pw : 0u},
        {(__bridge id<MTLBuffer>)metrics_out.buf, metrics_out.off,
         metrics_out.buf != NULL ? sz_m : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? BIO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)vessels_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)area_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)flow_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)pw_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)qin_wave_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)area_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)flow_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)pressure_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)pw_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)metrics_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status hemo_encode_core(
    bm_gpu_biomed *ctx, id<MTLCommandBuffer> cb, BmBiomedScratch *sc,
    bm_biomed_buf vessels_in, bm_biomed_buf area_in, bm_biomed_buf flow_in,
    bm_biomed_buf pw_in, bm_biomed_buf qin_wave_in, bm_biomed_buf area_out,
    bm_biomed_buf flow_out, bm_biomed_buf pressure_out, bm_biomed_buf pw_out,
    bm_biomed_buf metrics_out, bm_biomed_buf summary,
    const bm_biomed_hemodyn_params *params, uint32_t v0, uint32_t v1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t cnt = v1 - v0;
    const uint32_t nc = params->n_cells;
    const int is_large = (nc > 1024u);

    if (is_large && cnt > 0u) {
        size_t sz_arr = (size_t)cnt * (size_t)nc * sizeof(float);
        size_t sz_aux = (size_t)cnt * 10u * sizeof(float);
        if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:sz_arr] ||
            ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:sz_arr] ||
            ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:sz_arr] ||
            ![sc ensurePrivSlot:PV_D device:ctx->dev bytes:sz_arr] ||
            ![sc ensurePrivSlot:PV_E device:ctx->dev bytes:sz_arr] ||
            ![sc ensurePrivSlot:PV_F device:ctx->dev bytes:sz_arr] ||
            ![sc ensurePrivSlot:PV_G device:ctx->dev bytes:sz_aux]) {
            return BM_ERR_MEMORY;
        }
    }

    BioHemoP hp;
    memset(&hp, 0, sizeof hp);
    hp.n_vessels = params->n_vessels;
    hp.n_cells = nc;
    hp.n_steps = params->n_steps;
    hp.v0 = v0;
    hp.v1 = v1;
    hp.mask = (pw_in.buf != NULL ? 1u : 0u) |
              (qin_wave_in.buf != NULL ? 2u : 0u) |
              (pw_out.buf != NULL ? 4u : 0u) |
              (metrics_out.buf != NULL ? 8u : 0u);
    hp.dx = params->dx;
    hp.dt = params->dt;
    hp.rho = params->rho;
    hp.mu = params->mu;
    hp.p_ext = params->p_ext;
    hp.period = params->period;
    hp.t_sys = params->t_sys;
    hp.kr = (float)(8.0 * BIO_PI * (double)params->mu / (double)params->rho);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, lazy_cache_get(ctx), sc);

    if (cnt > 0u) {
        if (!is_large) {
            uint32_t pso_id = (nc <= 128u) ? KP_HEMO_TG128
                              : (nc <= 256u) ? KP_HEMO_TG256
                                             : KP_HEMO_TG1024;
            uint32_t tg_sz = (nc <= 128u) ? 128u : 256u;
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[pso_id]];
            [enc setBuffer:(__bridge id<MTLBuffer>)vessels_in.buf
                    offset:vessels_in.off
                   atIndex:0u];
            [enc setBuffer:(__bridge id<MTLBuffer>)area_in.buf
                    offset:area_in.off
                   atIndex:1u];
            [enc setBuffer:(__bridge id<MTLBuffer>)flow_in.buf
                    offset:flow_in.off
                   atIndex:2u];
            bind_buf_or_dummy(enc, pw_in, lazy_cache_get(ctx)->dummy_buf, 3u);
            bind_buf_or_dummy(enc, qin_wave_in, lazy_cache_get(ctx)->dummy_buf, 4u);
            [enc setBuffer:(__bridge id<MTLBuffer>)area_out.buf
                    offset:area_out.off
                   atIndex:5u];
            [enc setBuffer:(__bridge id<MTLBuffer>)flow_out.buf
                    offset:flow_out.off
                   atIndex:6u];
            [enc setBuffer:(__bridge id<MTLBuffer>)pressure_out.buf
                    offset:pressure_out.off
                   atIndex:7u];
            bind_buf_or_dummy(enc, pw_out, lazy_cache_get(ctx)->dummy_buf, 8u);
            bind_buf_or_dummy(enc, metrics_out, lazy_cache_get(ctx)->dummy_buf, 9u);
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:10u];
            [enc setBytes:&hp length:sizeof hp atIndex:11u];
            [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
        } else {
            MTLSize grid = MTLSizeMake(cnt, 1u, 1u);
            MTLSize tg = MTLSizeMake(256u, 1u, 1u);
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_HEMO_LG_INIT]];
            [enc setBuffer:(__bridge id<MTLBuffer>)vessels_in.buf
                    offset:vessels_in.off
                   atIndex:0u];
            [enc setBuffer:(__bridge id<MTLBuffer>)area_in.buf
                    offset:area_in.off
                   atIndex:1u];
            [enc setBuffer:(__bridge id<MTLBuffer>)flow_in.buf
                    offset:flow_in.off
                   atIndex:2u];
            bind_buf_or_dummy(enc, pw_in, lazy_cache_get(ctx)->dummy_buf, 3u);
            bind_buf_or_dummy(enc, qin_wave_in, lazy_cache_get(ctx)->dummy_buf, 4u);
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:5u];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:6u];
            [enc setBuffer:sc->_pv[PV_G] offset:0u atIndex:7u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:8u];
            [enc setBytes:&hp length:sizeof hp atIndex:9u];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

            for (uint32_t s = 0u; s < params->n_steps; s++) {
                hp.step = s;
                for (uint32_t stg = 0u; stg < 2u; stg++) {
                    hp.stage = stg;
                    id<MTLBuffer> ac = stg == 0u ? sc->_pv[PV_A] : sc->_pv[PV_C];
                    id<MTLBuffer> qc = stg == 0u ? sc->_pv[PV_B] : sc->_pv[PV_D];
                    id<MTLBuffer> ad = stg == 0u ? sc->_pv[PV_C] : sc->_pv[PV_A];
                    id<MTLBuffer> qd = stg == 0u ? sc->_pv[PV_D] : sc->_pv[PV_B];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_HEMO_LG_BC]];
                    [enc setBuffer:(__bridge id<MTLBuffer>)vessels_in.buf
                            offset:vessels_in.off
                           atIndex:0u];
                    bind_buf_or_dummy(enc, qin_wave_in, lazy_cache_get(ctx)->dummy_buf, 1u);
                    [enc setBuffer:ac offset:0u atIndex:2u];
                    [enc setBuffer:qc offset:0u atIndex:3u];
                    [enc setBuffer:sc->_pv[PV_G] offset:0u atIndex:4u];
                    [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:5u];
                    [enc setBuffer:sc->_pv[PV_F] offset:0u atIndex:6u];
                    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
                    [enc setBytes:&hp length:sizeof hp atIndex:8u];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_HEMO_LG_STAGE]];
                    [enc setBuffer:(__bridge id<MTLBuffer>)vessels_in.buf
                            offset:vessels_in.off
                           atIndex:0u];
                    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
                    [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:2u];
                    [enc setBuffer:ac offset:0u atIndex:3u];
                    [enc setBuffer:qc offset:0u atIndex:4u];
                    [enc setBuffer:sc->_pv[PV_E] offset:0u atIndex:5u];
                    [enc setBuffer:sc->_pv[PV_F] offset:0u atIndex:6u];
                    [enc setBuffer:sc->_pv[PV_G] offset:0u atIndex:7u];
                    [enc setBuffer:ad offset:0u atIndex:8u];
                    [enc setBuffer:qd offset:0u atIndex:9u];
                    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:10u];
                    [enc setBytes:&hp length:sizeof hp atIndex:11u];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                }
            }

            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_HEMO_LG_FIN]];
            [enc setBuffer:(__bridge id<MTLBuffer>)vessels_in.buf
                    offset:vessels_in.off
                   atIndex:0u];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:2u];
            [enc setBuffer:sc->_pv[PV_G] offset:0u atIndex:3u];
            [enc setBuffer:(__bridge id<MTLBuffer>)area_out.buf
                    offset:area_out.off
                   atIndex:4u];
            [enc setBuffer:(__bridge id<MTLBuffer>)flow_out.buf
                    offset:flow_out.off
                   atIndex:5u];
            [enc setBuffer:(__bridge id<MTLBuffer>)pressure_out.buf
                    offset:pressure_out.off
                   atIndex:6u];
            bind_buf_or_dummy(enc, pw_out, lazy_cache_get(ctx)->dummy_buf, 7u);
            bind_buf_or_dummy(enc, metrics_out, lazy_cache_get(ctx)->dummy_buf, 8u);
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:9u];
            [enc setBytes:&hp length:sizeof hp atIndex:10u];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
    }

    if (want_stats && cnt > 0u) {
        size_t boff = (size_t)v0 * (size_t)nc * sizeof(float);
        BioRedP rp;
        memset(&rp, 0, sizeof rp);
        rp.count = cnt * nc;
        rp.mode = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)pressure_out.buf
                offset:pressure_out.off + boff
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)flow_out.buf
                offset:flow_out.off + boff
               atIndex:1u];
        [enc setBuffer:lazy_cache_get(ctx)->dummy_buf offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&rp length:sizeof rp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        BioSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_steps;
        sp.c0 = params->n_vessels;
        sp.c1 = nc;
        sp.c2 = params->n_steps;
        sp.div_tot = cnt * nc;
        sp.div_aux = cnt * nc;
        encode_write_summary(enc, lazy_cache_get(ctx), sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_biomed_hemodyn_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf vessels_in,
    bm_biomed_buf area_in, bm_biomed_buf flow_in, bm_biomed_buf pw_in,
    bm_biomed_buf qin_wave_in, bm_biomed_buf area_out, bm_biomed_buf flow_out,
    bm_biomed_buf pressure_out, bm_biomed_buf pw_out, bm_biomed_buf metrics_out,
    bm_biomed_buf summary, const bm_biomed_hemodyn_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_hemo_bufs(
        ctx, vessels_in, area_in, flow_in, pw_in, qin_wave_in, area_out,
        flow_out, pressure_out, pw_out, metrics_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = hemo_encode_core(ctx, mcb, sc, vessels_in, area_in, flow_in, pw_in,
                          qin_wave_in, area_out, flow_out, pressure_out, pw_out,
                          metrics_out, summary, params, 0u, params->n_vessels,
                          summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_biomed_hemodyn_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf vessels_in, bm_biomed_buf area_in,
    bm_biomed_buf flow_in, bm_biomed_buf pw_in, bm_biomed_buf qin_wave_in,
    bm_biomed_buf area_out, bm_biomed_buf flow_out, bm_biomed_buf pressure_out,
    bm_biomed_buf pw_out, bm_biomed_buf metrics_out,
    const bm_biomed_hemodyn_params *params, bm_biomed_info *info)
{
    int any_priv = 0;
    bm_biomed_buf null_buf = {NULL, 0u};
    bm_status st = validate_hemo_bufs(
        ctx, vessels_in, area_in, flow_in, pw_in, qin_wave_in, area_out,
        flow_out, pressure_out, pw_out, metrics_out, null_buf, params,
        &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BIOMED_CPU || ctx->mode == BM_BIOMED_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_biomed_mode eff = ctx->mode;
    if (eff == BM_BIOMED_AUTO) {
        eff = any_priv ? BM_BIOMED_GPU
                       : (params->n_vessels >= 128u ? BM_BIOMED_HETERO
                                                    : BM_BIOMED_GPU);
    }
    if (eff == BM_BIOMED_CPU) {
        return bm_cpu_biomed_hemodyn_f32(
            shared_f32_ro(vessels_in), shared_f32_ro(area_in),
            shared_f32_ro(flow_in), shared_f32_ro(pw_in),
            shared_f32_ro(qin_wave_in), shared_f32_rw(area_out),
            shared_f32_rw(flow_out), shared_f32_rw(pressure_out),
            shared_f32_rw(pw_out), shared_f32_rw(metrics_out), params, info);
    }

    const uint32_t B = params->n_vessels;
    const uint32_t nc = params->n_cells;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.90;
    if (eff == BM_BIOMED_HETERO) {
        key = bio_shape_key(HOP_HEMO, B, nc, params->n_steps,
                            qin_wave_in.buf != NULL ? 1u : 0u);
        double frac = hetero_choose_frac(ctx, HOP_HEMO, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_biomed_hemodyn_f32(
                shared_f32_ro(vessels_in), shared_f32_ro(area_in),
                shared_f32_ro(flow_in), shared_f32_ro(pw_in),
                shared_f32_ro(qin_wave_in), shared_f32_rw(area_out),
                shared_f32_rw(flow_out), shared_f32_rw(pressure_out),
                shared_f32_rw(pw_out), shared_f32_rw(metrics_out), params,
                info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_HEMO, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            uint64_t rb = (uint64_t)nc * 4ull;
            bio_out_stride outs[5] = {
                {area_out, rb},      {flow_out, rb},
                {pressure_out, rb},  {pw_out, 4ull},
                {metrics_out, 16ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 5u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = hemo_encode_core(ctx, cb, sc, vessels_in, area_in, flow_in, pw_in,
                          qin_wave_in, area_out, flow_out, pressure_out, pw_out,
                          metrics_out, null_buf, params, 0u, split,
                          info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_biomed_cpu_hemodyn_range(
            shared_f32_ro(vessels_in), shared_f32_ro(area_in),
            shared_f32_ro(flow_in), shared_f32_ro(pw_in),
            shared_f32_ro(qin_wave_in), shared_f32_rw(area_out),
            shared_f32_rw(flow_out), shared_f32_rw(pressure_out),
            shared_f32_rw(pw_out), shared_f32_rw(metrics_out), params, split, B,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    spin_wait_event(sc, cb, sig);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns =
        (info != NULL || is_probe != 0) ? read_gpu_ns(cb, wall_ns) : wall_ns;
    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    BiomedStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_BIOMED_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_HEMO, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        size_t total_cells = (size_t)B * (size_t)nc;
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = params->n_steps;
        info->counts[0] = B;
        info->counts[1] = nc;
        info->counts[2] = params->n_steps;
        info->total_value = ((double)hs.total + ctot) / (double)total_cells;
        info->aux_value = ((double)hs.aux + caux) / (double)total_cells;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, total_cells);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3 GPU & HETERO: Batched 3D HGO Soft-Tissue Hyperelasticity
// ===========================================================================

static bm_status validate_hgo_bufs(
    bm_gpu_biomed *ctx, bm_biomed_buf f_in, bm_biomed_buf fibers_in,
    bm_biomed_buf psi_out, bm_biomed_buf cauchy_out, bm_biomed_buf pk1_out,
    bm_biomed_buf pk2_out, bm_biomed_buf tangent_out, bm_biomed_buf summary,
    const bm_biomed_hgo_params *params, int *any_priv_out)
{
    bm_status st = bm_biomed_hgo_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint32_t N = params->n_points;
    const size_t sz1 = (size_t)N * sizeof(float);
    const size_t sz6 = (size_t)N * 6u * sizeof(float);
    const size_t sz9 = (size_t)N * 9u * sizeof(float);
    const size_t sz36 = (size_t)N * 36u * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)f_in.buf, f_in.off, sz9) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)psi_out.buf, psi_out.off,
                     sz1) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cauchy_out.buf,
                     cauchy_out.off, sz6)) {
        return BM_ERR_ARG;
    }
    if (fibers_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)fibers_in.buf,
                     fibers_in.off, sz6)) {
        return BM_ERR_ARG;
    }
    if (pk1_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)pk1_out.buf, pk1_out.off,
                     sz9)) {
        return BM_ERR_ARG;
    }
    if (pk2_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)pk2_out.buf, pk2_out.off,
                     sz6)) {
        return BM_ERR_ARG;
    }
    if (tangent_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)tangent_out.buf,
                     tangent_out.off, sz36)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf,
                     summary.off, BIO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bio_mtl_range ins[2] = {
        {(__bridge id<MTLBuffer>)f_in.buf, f_in.off, sz9},
        {(__bridge id<MTLBuffer>)fibers_in.buf, fibers_in.off,
         fibers_in.buf != NULL ? sz6 : 0u},
    };
    bio_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)psi_out.buf, psi_out.off, sz1},
        {(__bridge id<MTLBuffer>)cauchy_out.buf, cauchy_out.off, sz6},
        {(__bridge id<MTLBuffer>)pk1_out.buf, pk1_out.off,
         pk1_out.buf != NULL ? sz9 : 0u},
        {(__bridge id<MTLBuffer>)pk2_out.buf, pk2_out.off,
         pk2_out.buf != NULL ? sz6 : 0u},
        {(__bridge id<MTLBuffer>)tangent_out.buf, tangent_out.off,
         tangent_out.buf != NULL ? sz36 : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? BIO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)f_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)fibers_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)psi_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)cauchy_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)pk1_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)pk2_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)tangent_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status hgo_encode_core(
    bm_gpu_biomed *ctx, id<MTLCommandBuffer> cb, BmBiomedScratch *sc,
    bm_biomed_buf f_in, bm_biomed_buf fibers_in, bm_biomed_buf psi_out,
    bm_biomed_buf cauchy_out, bm_biomed_buf pk1_out, bm_biomed_buf pk2_out,
    bm_biomed_buf tangent_out, bm_biomed_buf summary,
    const bm_biomed_hgo_params *params, uint32_t i0, uint32_t i1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    double m4 = hypot(hypot((double)params->a04[0], (double)params->a04[1]),
                      (double)params->a04[2]);
    double m6 = hypot(hypot((double)params->a06[0], (double)params->a06[1]),
                      (double)params->a06[2]);

    BioHgoP hp;
    memset(&hp, 0, sizeof hp);
    hp.n_points = params->n_points;
    hp.i0 = i0;
    hp.i1 = i1;
    hp.mask = (fibers_in.buf != NULL ? 1u : 0u) |
              (pk1_out.buf != NULL ? 2u : 0u) |
              (pk2_out.buf != NULL ? 4u : 0u) |
              (tangent_out.buf != NULL ? 8u : 0u);
    hp.want_stats = want_stats ? 1u : 0u;
    hp.mu = params->mu;
    hp.kappa_bulk = params->kappa_bulk;
    hp.k1 = params->k1;
    hp.k2 = params->k2;
    hp.dispersion = params->dispersion;
    hp.a04_x = (float)((double)params->a04[0] / m4);
    hp.a04_y = (float)((double)params->a04[1] / m4);
    hp.a04_z = (float)((double)params->a04[2] / m4);
    hp.a06_x = (float)((double)params->a06[0] / m6);
    hp.a06_y = (float)((double)params->a06[1] / m6);
    hp.a06_z = (float)((double)params->a06[2] / m6);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, lazy_cache_get(ctx), sc);

    uint32_t cnt = i1 - i0;
    if (cnt > 0u) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_HGO]];
        [enc setBuffer:(__bridge id<MTLBuffer>)f_in.buf offset:f_in.off atIndex:0u];
        bind_buf_or_dummy(enc, fibers_in, lazy_cache_get(ctx)->dummy_buf, 1u);
        [enc setBuffer:(__bridge id<MTLBuffer>)psi_out.buf
                offset:psi_out.off
               atIndex:2u];
        [enc setBuffer:(__bridge id<MTLBuffer>)cauchy_out.buf
                offset:cauchy_out.off
               atIndex:3u];
        bind_buf_or_dummy(enc, pk1_out, lazy_cache_get(ctx)->dummy_buf, 4u);
        bind_buf_or_dummy(enc, pk2_out, lazy_cache_get(ctx)->dummy_buf, 5u);
        bind_buf_or_dummy(enc, tangent_out, lazy_cache_get(ctx)->dummy_buf, 6u);
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
        [enc setBytes:&hp length:sizeof hp atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats && cnt > 0u) {
        BioRedP rp;
        memset(&rp, 0, sizeof rp);
        rp.count = cnt;
        rp.mode = 2u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)psi_out.buf
                offset:psi_out.off + (size_t)i0 * sizeof(float)
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)cauchy_out.buf
                offset:cauchy_out.off + (size_t)i0 * 6u * sizeof(float)
               atIndex:1u];
        [enc setBuffer:lazy_cache_get(ctx)->dummy_buf offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&rp length:sizeof rp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        BioSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = 1u;
        sp.c0 = params->n_points;
        sp.div_tot = cnt;
        sp.div_aux = cnt;
        sp.use_counts = 2u;
        encode_write_summary(enc, lazy_cache_get(ctx), sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_biomed_hgo_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf f_in, bm_biomed_buf fibers_in,
    bm_biomed_buf psi_out, bm_biomed_buf cauchy_out, bm_biomed_buf pk1_out,
    bm_biomed_buf pk2_out, bm_biomed_buf tangent_out, bm_biomed_buf summary,
    const bm_biomed_hgo_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_hgo_bufs(
        ctx, f_in, fibers_in, psi_out, cauchy_out, pk1_out, pk2_out,
        tangent_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = hgo_encode_core(ctx, mcb, sc, f_in, fibers_in, psi_out, cauchy_out,
                         pk1_out, pk2_out, tangent_out, summary, params, 0u,
                         params->n_points, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_biomed_hgo_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf f_in, bm_biomed_buf fibers_in,
    bm_biomed_buf psi_out, bm_biomed_buf cauchy_out, bm_biomed_buf pk1_out,
    bm_biomed_buf pk2_out, bm_biomed_buf tangent_out,
    const bm_biomed_hgo_params *params, bm_biomed_info *info)
{
    int any_priv = 0;
    bm_biomed_buf null_buf = {NULL, 0u};
    bm_status st = validate_hgo_bufs(
        ctx, f_in, fibers_in, psi_out, cauchy_out, pk1_out, pk2_out,
        tangent_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BIOMED_CPU || ctx->mode == BM_BIOMED_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_biomed_mode eff = ctx->mode;
    if (eff == BM_BIOMED_AUTO) {
        eff = any_priv ? BM_BIOMED_GPU
                       : (params->n_points >= 8192u ? BM_BIOMED_HETERO
                                                    : BM_BIOMED_GPU);
    }
    if (eff == BM_BIOMED_CPU) {
        return bm_cpu_biomed_hgo_f32(
            shared_f32_ro(f_in), shared_f32_ro(fibers_in),
            shared_f32_rw(psi_out), shared_f32_rw(cauchy_out),
            shared_f32_rw(pk1_out), shared_f32_rw(pk2_out),
            shared_f32_rw(tangent_out), params, info);
    }

    const uint32_t N = params->n_points;
    uint32_t split = N;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.85;
    if (eff == BM_BIOMED_HETERO) {
        uint64_t mask_k = (fibers_in.buf != NULL ? 1ull : 0ull) |
                          (pk1_out.buf != NULL ? 2ull : 0ull) |
                          (pk2_out.buf != NULL ? 4ull : 0ull) |
                          (tangent_out.buf != NULL ? 8ull : 0ull);
        key = bio_shape_key(HOP_HGO, N, mask_k, 0ull, 0ull);
        double frac = hetero_choose_frac(ctx, HOP_HGO, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_biomed_hgo_f32(
                shared_f32_ro(f_in), shared_f32_ro(fibers_in),
                shared_f32_rw(psi_out), shared_f32_rw(cauchy_out),
                shared_f32_rw(pk1_out), shared_f32_rw(pk2_out),
                shared_f32_rw(tangent_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_HGO, key, 0u, N, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            bio_out_stride outs[5] = {
                {psi_out, 4ull},     {cauchy_out, 24ull},
                {pk1_out, 36ull},    {pk2_out, 24ull},
                {tangent_out, 144ull},
            };
            uint32_t s = choose_aligned_split_multi(N, frac, outs, 5u);
            split = (s > 0u && s < N) ? s : N;
        }
    }

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = hgo_encode_core(ctx, cb, sc, f_in, fibers_in, psi_out, cauchy_out,
                         pk1_out, pk2_out, tangent_out, null_buf, params, 0u,
                         split, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    uint32_t cf4 = 0u, cf6 = 0u;
    if (split < N) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_biomed_cpu_hgo_range(
            shared_f32_ro(f_in), shared_f32_ro(fibers_in),
            shared_f32_rw(psi_out), shared_f32_rw(cauchy_out),
            shared_f32_rw(pk1_out), shared_f32_rw(pk2_out),
            shared_f32_rw(tangent_out), params, split, N,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL, info != NULL ? &cf4 : NULL,
            info != NULL ? &cf6 : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    spin_wait_event(sc, cb, sig);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns =
        (info != NULL || is_probe != 0) ? read_gpu_ns(cb, wall_ns) : wall_ns;
    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    BiomedStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_BIOMED_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_HGO, key, split, N - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = N - split;
        info->iterations = 1u;
        info->counts[0] = N;
        info->counts[1] = hs.counts[1] + cf4;
        info->counts[2] = hs.counts[2] + cf6;
        info->total_value = ((double)hs.total + ctot) / (double)N;
        info->aux_value = ((double)hs.aux + caux) / (double)N;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)N * 6u);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4 GPU & HETERO: Batched 8-Compartment Multi-Organ PBPK/PD
// ===========================================================================

static bm_status validate_pbpk_bufs(
    bm_gpu_biomed *ctx, bm_biomed_buf patients_in, bm_biomed_buf doses_in,
    bm_biomed_buf init_state_in, bm_biomed_buf state_out,
    bm_biomed_buf pk_metrics_out, bm_biomed_buf c_art_traj_out,
    bm_biomed_buf effect_traj_out, bm_biomed_buf summary,
    const bm_biomed_pbpk_params *params, int *any_priv_out)
{
    bm_status st = bm_biomed_pbpk_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint32_t B = params->n_patients;
    const size_t sz_p = (size_t)B * 24u * sizeof(float);
    const size_t sz_d = (size_t)B * 4u * sizeof(float);
    const size_t sz_i = (size_t)B * 9u * sizeof(float);
    const size_t sz_s = (size_t)B * 10u * sizeof(float);
    const size_t sz_m = (size_t)B * 8u * sizeof(float);
    const size_t sz_tr = (size_t)B * (size_t)params->n_steps * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)patients_in.buf,
                     patients_in.off, sz_p) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)doses_in.buf,
                     doses_in.off, sz_d) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)state_out.buf,
                     state_out.off, sz_s) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)pk_metrics_out.buf,
                     pk_metrics_out.off, sz_m)) {
        return BM_ERR_ARG;
    }
    if (init_state_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)init_state_in.buf,
                     init_state_in.off, sz_i)) {
        return BM_ERR_ARG;
    }
    if (c_art_traj_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)c_art_traj_out.buf,
                     c_art_traj_out.off, sz_tr)) {
        return BM_ERR_ARG;
    }
    if (effect_traj_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)effect_traj_out.buf,
                     effect_traj_out.off, sz_tr)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf,
                     summary.off, BIO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bio_mtl_range ins[3] = {
        {(__bridge id<MTLBuffer>)patients_in.buf, patients_in.off, sz_p},
        {(__bridge id<MTLBuffer>)doses_in.buf, doses_in.off, sz_d},
        {(__bridge id<MTLBuffer>)init_state_in.buf, init_state_in.off,
         init_state_in.buf != NULL ? sz_i : 0u},
    };
    bio_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)state_out.buf, state_out.off, sz_s},
        {(__bridge id<MTLBuffer>)pk_metrics_out.buf, pk_metrics_out.off, sz_m},
        {(__bridge id<MTLBuffer>)c_art_traj_out.buf, c_art_traj_out.off,
         c_art_traj_out.buf != NULL ? sz_tr : 0u},
        {(__bridge id<MTLBuffer>)effect_traj_out.buf, effect_traj_out.off,
         effect_traj_out.buf != NULL ? sz_tr : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? BIO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)patients_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)doses_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)init_state_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)state_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)pk_metrics_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)c_art_traj_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)effect_traj_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status pbpk_encode_core(
    bm_gpu_biomed *ctx, id<MTLCommandBuffer> cb, BmBiomedScratch *sc,
    bm_biomed_buf patients_in, bm_biomed_buf doses_in,
    bm_biomed_buf init_state_in, bm_biomed_buf state_out,
    bm_biomed_buf pk_metrics_out, bm_biomed_buf c_art_traj_out,
    bm_biomed_buf effect_traj_out, bm_biomed_buf summary,
    const bm_biomed_pbpk_params *params, uint32_t b0, uint32_t b1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    BioPbpkP pp;
    memset(&pp, 0, sizeof pp);
    pp.n_patients = params->n_patients;
    pp.n_steps = params->n_steps;
    pp.n_doses = params->n_doses;
    pp.b0 = b0;
    pp.b1 = b1;
    pp.mask = (init_state_in.buf != NULL ? 1u : 0u) |
              (c_art_traj_out.buf != NULL ? 2u : 0u) |
              (effect_traj_out.buf != NULL ? 4u : 0u);
    pp.want_stats = want_stats ? 1u : 0u;
    pp.dt = params->dt;
    pp.dose_interval = params->dose_interval;
    pp.e0 = params->e0;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, lazy_cache_get(ctx), sc);

    uint32_t cnt = b1 - b0;
    if (cnt > 0u) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_PBPK]];
        [enc setBuffer:(__bridge id<MTLBuffer>)patients_in.buf
                offset:patients_in.off
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)doses_in.buf
                offset:doses_in.off
               atIndex:1u];
        bind_buf_or_dummy(enc, init_state_in, lazy_cache_get(ctx)->dummy_buf, 2u);
        [enc setBuffer:(__bridge id<MTLBuffer>)state_out.buf
                offset:state_out.off
               atIndex:3u];
        [enc setBuffer:(__bridge id<MTLBuffer>)pk_metrics_out.buf
                offset:pk_metrics_out.off
               atIndex:4u];
        bind_buf_or_dummy(enc, c_art_traj_out, lazy_cache_get(ctx)->dummy_buf, 5u);
        bind_buf_or_dummy(enc, effect_traj_out, lazy_cache_get(ctx)->dummy_buf, 6u);
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
        [enc setBytes:&pp length:sizeof pp atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats && cnt > 0u) {
        BioRedP rp;
        memset(&rp, 0, sizeof rp);
        rp.count = cnt;
        rp.stride = 8u;
        rp.col_a = 2u; // AUC_art
        rp.col_b = 0u; // C_art_max
        rp.mode = 4u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)pk_metrics_out.buf
                offset:pk_metrics_out.off + (size_t)b0 * 8u * sizeof(float)
               atIndex:0u];
        [enc setBuffer:lazy_cache_get(ctx)->dummy_buf offset:0u atIndex:1u];
        [enc setBuffer:lazy_cache_get(ctx)->dummy_buf offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&rp length:sizeof rp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        BioSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_steps;
        sp.c0 = params->n_patients;
        sp.c1 = params->n_steps;
        sp.c2 = params->n_doses;
        sp.div_tot = cnt;
        sp.div_aux = cnt;
        encode_write_summary(enc, lazy_cache_get(ctx), sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_biomed_pbpk_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf patients_in,
    bm_biomed_buf doses_in, bm_biomed_buf init_state_in,
    bm_biomed_buf state_out, bm_biomed_buf pk_metrics_out,
    bm_biomed_buf c_art_traj_out, bm_biomed_buf effect_traj_out,
    bm_biomed_buf summary, const bm_biomed_pbpk_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_pbpk_bufs(
        ctx, patients_in, doses_in, init_state_in, state_out, pk_metrics_out,
        c_art_traj_out, effect_traj_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = pbpk_encode_core(ctx, mcb, sc, patients_in, doses_in, init_state_in,
                          state_out, pk_metrics_out, c_art_traj_out,
                          effect_traj_out, summary, params, 0u,
                          params->n_patients, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_biomed_pbpk_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf patients_in, bm_biomed_buf doses_in,
    bm_biomed_buf init_state_in, bm_biomed_buf state_out,
    bm_biomed_buf pk_metrics_out, bm_biomed_buf c_art_traj_out,
    bm_biomed_buf effect_traj_out, const bm_biomed_pbpk_params *params,
    bm_biomed_info *info)
{
    int any_priv = 0;
    bm_biomed_buf null_buf = {NULL, 0u};
    bm_status st = validate_pbpk_bufs(
        ctx, patients_in, doses_in, init_state_in, state_out, pk_metrics_out,
        c_art_traj_out, effect_traj_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BIOMED_CPU || ctx->mode == BM_BIOMED_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_biomed_mode eff = ctx->mode;
    if (eff == BM_BIOMED_AUTO) {
        eff = any_priv ? BM_BIOMED_GPU
                       : (params->n_patients >= 512u ? BM_BIOMED_HETERO
                                                     : BM_BIOMED_GPU);
    }
    if (eff == BM_BIOMED_CPU) {
        return bm_cpu_biomed_pbpk_f32(
            shared_f32_ro(patients_in), shared_f32_ro(doses_in),
            shared_f32_ro(init_state_in), shared_f32_rw(state_out),
            shared_f32_rw(pk_metrics_out), shared_f32_rw(c_art_traj_out),
            shared_f32_rw(effect_traj_out), params, info);
    }

    const uint32_t B = params->n_patients;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.90;
    if (eff == BM_BIOMED_HETERO) {
        uint64_t mk = (init_state_in.buf != NULL ? 1ull : 0ull) |
                      (c_art_traj_out.buf != NULL ? 2ull : 0ull) |
                      (effect_traj_out.buf != NULL ? 4ull : 0ull);
        key = bio_shape_key(HOP_PBPK, B, params->n_steps, params->n_doses, mk);
        double frac = hetero_choose_frac(ctx, HOP_PBPK, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_biomed_pbpk_f32(
                shared_f32_ro(patients_in), shared_f32_ro(doses_in),
                shared_f32_ro(init_state_in), shared_f32_rw(state_out),
                shared_f32_rw(pk_metrics_out), shared_f32_rw(c_art_traj_out),
                shared_f32_rw(effect_traj_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_PBPK, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            uint64_t tb = (uint64_t)params->n_steps * 4ull;
            bio_out_stride outs[4] = {
                {state_out, 40ull},
                {pk_metrics_out, 32ull},
                {c_art_traj_out, tb},
                {effect_traj_out, tb},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = pbpk_encode_core(ctx, cb, sc, patients_in, doses_in, init_state_in,
                          state_out, pk_metrics_out, c_art_traj_out,
                          effect_traj_out, null_buf, params, 0u, split,
                          info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_biomed_cpu_pbpk_range(
            shared_f32_ro(patients_in), shared_f32_ro(doses_in),
            shared_f32_ro(init_state_in), shared_f32_rw(state_out),
            shared_f32_rw(pk_metrics_out), shared_f32_rw(c_art_traj_out),
            shared_f32_rw(effect_traj_out), params, split, B,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    spin_wait_event(sc, cb, sig);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns =
        (info != NULL || is_probe != 0) ? read_gpu_ns(cb, wall_ns) : wall_ns;
    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    BiomedStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_BIOMED_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_PBPK, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = params->n_steps;
        info->counts[0] = B;
        info->counts[1] = params->n_steps;
        info->counts[2] = params->n_doses;
        info->total_value = ((double)hs.total + ctot) / (double)B;
        info->aux_value = ((double)hs.aux + caux) / (double)B;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, B);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5 GPU & HETERO: Musculoskeletal Hill Dynamics & Redundancy QP
// ===========================================================================

static bm_status validate_muscle_bufs(
    bm_gpu_biomed *ctx, bm_biomed_buf muscles_in, bm_biomed_buf weights_in,
    bm_biomed_buf kin_in, bm_biomed_buf moment_arms_in,
    bm_biomed_buf torques_in, bm_biomed_buf act_out, bm_biomed_buf forces_out,
    bm_biomed_buf curves_out, bm_biomed_buf residual_out, bm_biomed_buf summary,
    const bm_biomed_muscle_params *params, int *any_priv_out)
{
    bm_status st = bm_biomed_muscle_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint32_t B = params->n_frames;
    const uint32_t M = params->n_muscles;
    const uint32_t D = params->n_dofs;
    const size_t sz_m = (size_t)M * 8u * sizeof(float);
    const size_t sz_w = (size_t)M * sizeof(float);
    const size_t sz_k = (size_t)B * M * 2u * sizeof(float);
    const size_t sz_r = (size_t)B * D * M * sizeof(float);
    const size_t sz_t = (size_t)B * D * sizeof(float);
    const size_t sz_o = (size_t)B * M * sizeof(float);
    const size_t sz_c = (size_t)B * M * 4u * sizeof(float);
    const size_t sz_res = (size_t)B * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)muscles_in.buf,
                     muscles_in.off, sz_m) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)kin_in.buf, kin_in.off,
                     sz_k) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)moment_arms_in.buf,
                     moment_arms_in.off, sz_r) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)torques_in.buf,
                     torques_in.off, sz_t) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)act_out.buf, act_out.off,
                     sz_o) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)forces_out.buf,
                     forces_out.off, sz_o)) {
        return BM_ERR_ARG;
    }
    if (weights_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)weights_in.buf,
                     weights_in.off, sz_w)) {
        return BM_ERR_ARG;
    }
    if (curves_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)curves_out.buf,
                     curves_out.off, sz_c)) {
        return BM_ERR_ARG;
    }
    if (residual_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)residual_out.buf,
                     residual_out.off, sz_res)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf,
                     summary.off, BIO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bio_mtl_range ins[5] = {
        {(__bridge id<MTLBuffer>)muscles_in.buf, muscles_in.off, sz_m},
        {(__bridge id<MTLBuffer>)weights_in.buf, weights_in.off,
         weights_in.buf != NULL ? sz_w : 0u},
        {(__bridge id<MTLBuffer>)kin_in.buf, kin_in.off, sz_k},
        {(__bridge id<MTLBuffer>)moment_arms_in.buf, moment_arms_in.off, sz_r},
        {(__bridge id<MTLBuffer>)torques_in.buf, torques_in.off, sz_t},
    };
    bio_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)act_out.buf, act_out.off, sz_o},
        {(__bridge id<MTLBuffer>)forces_out.buf, forces_out.off, sz_o},
        {(__bridge id<MTLBuffer>)curves_out.buf, curves_out.off,
         curves_out.buf != NULL ? sz_c : 0u},
        {(__bridge id<MTLBuffer>)residual_out.buf, residual_out.off,
         residual_out.buf != NULL ? sz_res : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? BIO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)muscles_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)weights_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)kin_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)moment_arms_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)torques_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)act_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)forces_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)curves_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)residual_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status muscle_encode_core(
    bm_gpu_biomed *ctx, id<MTLCommandBuffer> cb, BmBiomedScratch *sc,
    bm_biomed_buf muscles_in, bm_biomed_buf weights_in, bm_biomed_buf kin_in,
    bm_biomed_buf moment_arms_in, bm_biomed_buf torques_in,
    bm_biomed_buf act_out, bm_biomed_buf forces_out, bm_biomed_buf curves_out,
    bm_biomed_buf residual_out, bm_biomed_buf summary,
    const bm_biomed_muscle_params *params, uint32_t f0, uint32_t f1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    BioMuscleP mp;
    memset(&mp, 0, sizeof mp);
    mp.n_frames = params->n_frames;
    mp.n_muscles = params->n_muscles;
    mp.n_dofs = params->n_dofs;
    mp.max_iters = params->max_iters;
    mp.f0 = f0;
    mp.f1 = f1;
    mp.mask = (weights_in.buf != NULL ? 1u : 0u) |
              (curves_out.buf != NULL ? 2u : 0u) |
              (residual_out.buf != NULL ? 4u : 0u);
    mp.want_stats = want_stats ? 1u : 0u;
    mp.hill_af = params->hill_af;
    mp.tol = params->tol;
    mp.reserve_reg = params->reserve_reg;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, lazy_cache_get(ctx), sc);

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_MUSCLE_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)muscles_in.buf
            offset:muscles_in.off
           atIndex:0u];
    bind_buf_or_dummy(enc, weights_in, lazy_cache_get(ctx)->dummy_buf, 1u);
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
    [enc setBytes:&mp length:sizeof mp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    uint32_t cnt = f1 - f0;
    if (cnt > 0u) {
        int use_d8 = (params->n_dofs <= 8u);
        uint32_t sgs = use_d8 ? 4u : 2u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[use_d8 ? KP_MUSCLE_D8
                                                            : KP_MUSCLE]];
        [enc setBuffer:(__bridge id<MTLBuffer>)muscles_in.buf
                offset:muscles_in.off
               atIndex:0u];
        bind_buf_or_dummy(enc, weights_in, lazy_cache_get(ctx)->dummy_buf, 1u);
        [enc setBuffer:(__bridge id<MTLBuffer>)kin_in.buf
                offset:kin_in.off
               atIndex:2u];
        [enc setBuffer:(__bridge id<MTLBuffer>)moment_arms_in.buf
                offset:moment_arms_in.off
               atIndex:3u];
        [enc setBuffer:(__bridge id<MTLBuffer>)torques_in.buf
                offset:torques_in.off
               atIndex:4u];
        [enc setBuffer:(__bridge id<MTLBuffer>)act_out.buf
                offset:act_out.off
               atIndex:5u];
        [enc setBuffer:(__bridge id<MTLBuffer>)forces_out.buf
                offset:forces_out.off
               atIndex:6u];
        bind_buf_or_dummy(enc, curves_out, lazy_cache_get(ctx)->dummy_buf, 7u);
        bind_buf_or_dummy(enc, residual_out, lazy_cache_get(ctx)->dummy_buf, 8u);
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:9u];
        [enc setBytes:&mp length:sizeof mp atIndex:10u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, sgs), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(sgs * 32u, 1u, 1u)];
    }

    if (want_stats && cnt > 0u) {
        size_t boff = (size_t)f0 * (size_t)params->n_muscles * sizeof(float);
        BioRedP rp;
        memset(&rp, 0, sizeof rp);
        rp.count = cnt * params->n_muscles;
        rp.mode = 3u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)act_out.buf
                offset:act_out.off + boff
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)forces_out.buf
                offset:forces_out.off + boff
               atIndex:1u];
        [enc setBuffer:lazy_cache_get(ctx)->dummy_buf offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&rp length:sizeof rp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        BioSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->max_iters;
        sp.c0 = params->n_frames;
        sp.c1 = params->n_muscles;
        sp.c2 = params->n_dofs;
        sp.div_tot = cnt * params->n_muscles;
        sp.div_aux = cnt * params->n_muscles;
        sp.use_counts = 1u;
        encode_write_summary(enc, lazy_cache_get(ctx), sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_biomed_muscle_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf muscles_in,
    bm_biomed_buf weights_in, bm_biomed_buf kin_in,
    bm_biomed_buf moment_arms_in, bm_biomed_buf torques_in,
    bm_biomed_buf act_out, bm_biomed_buf forces_out, bm_biomed_buf curves_out,
    bm_biomed_buf residual_out, bm_biomed_buf summary,
    const bm_biomed_muscle_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_muscle_bufs(
        ctx, muscles_in, weights_in, kin_in, moment_arms_in, torques_in,
        act_out, forces_out, curves_out, residual_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = muscle_encode_core(ctx, mcb, sc, muscles_in, weights_in, kin_in,
                            moment_arms_in, torques_in, act_out, forces_out,
                            curves_out, residual_out, summary, params, 0u,
                            params->n_frames, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_biomed_muscle_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf muscles_in, bm_biomed_buf weights_in,
    bm_biomed_buf kin_in, bm_biomed_buf moment_arms_in,
    bm_biomed_buf torques_in, bm_biomed_buf act_out, bm_biomed_buf forces_out,
    bm_biomed_buf curves_out, bm_biomed_buf residual_out,
    const bm_biomed_muscle_params *params, bm_biomed_info *info)
{
    int any_priv = 0;
    bm_biomed_buf null_buf = {NULL, 0u};
    bm_status st = validate_muscle_bufs(
        ctx, muscles_in, weights_in, kin_in, moment_arms_in, torques_in,
        act_out, forces_out, curves_out, residual_out, null_buf, params,
        &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BIOMED_CPU || ctx->mode == BM_BIOMED_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_biomed_mode eff = ctx->mode;
    if (eff == BM_BIOMED_AUTO) {
        eff = any_priv ? BM_BIOMED_GPU
                       : (params->n_frames >= 512u ? BM_BIOMED_HETERO
                                                   : BM_BIOMED_GPU);
    }
    if (eff == BM_BIOMED_CPU) {
        return bm_cpu_biomed_muscle_f32(
            shared_f32_ro(muscles_in), shared_f32_ro(weights_in),
            shared_f32_ro(kin_in), shared_f32_ro(moment_arms_in),
            shared_f32_ro(torques_in), shared_f32_rw(act_out),
            shared_f32_rw(forces_out), shared_f32_rw(curves_out),
            shared_f32_rw(residual_out), params, info);
    }

    const uint32_t B = params->n_frames;
    const uint32_t M = params->n_muscles;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.85;
    if (eff == BM_BIOMED_HETERO) {
        key = bio_shape_key(HOP_MUSCLE, B, M, params->n_dofs,
                            params->max_iters);
        double frac = hetero_choose_frac(ctx, HOP_MUSCLE, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_biomed_muscle_f32(
                shared_f32_ro(muscles_in), shared_f32_ro(weights_in),
                shared_f32_ro(kin_in), shared_f32_ro(moment_arms_in),
                shared_f32_ro(torques_in), shared_f32_rw(act_out),
                shared_f32_rw(forces_out), shared_f32_rw(curves_out),
                shared_f32_rw(residual_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_MUSCLE, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            uint64_t mb = (uint64_t)M * 4ull;
            bio_out_stride outs[4] = {
                {act_out, mb},
                {forces_out, mb},
                {curves_out, mb * 4ull},
                {residual_out, 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = muscle_encode_core(ctx, cb, sc, muscles_in, weights_in, kin_in,
                            moment_arms_in, torques_in, act_out, forces_out,
                            curves_out, residual_out, null_buf, params, 0u,
                            split, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    uint32_t cconv = 0u;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        bm_status sh_st = bm_biomed_validate_muscle_shared(
            shared_f32_ro(muscles_in), shared_f32_ro(weights_in), M);
        if (sh_st == BM_OK) {
            cst = bm_biomed_cpu_muscle_range(
                shared_f32_ro(muscles_in), shared_f32_ro(weights_in),
                shared_f32_ro(kin_in), shared_f32_ro(moment_arms_in),
                shared_f32_ro(torques_in), shared_f32_rw(act_out),
                shared_f32_rw(forces_out), shared_f32_rw(curves_out),
                shared_f32_rw(residual_out), params, split, B,
                info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
                info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
                info != NULL ? &cpk : NULL, info != NULL ? &cconv : NULL);
        } else {
            // Still scan CPU slice for NONFINITE > RANGE
            cst = sh_st;
            const float *kin_p = shared_f32_ro(kin_in);
            const float *rm_p = shared_f32_ro(moment_arms_in);
            const float *tq_p = shared_f32_ro(torques_in);
            for (uint32_t f = split; f < B && cst != BM_ERR_NONFINITE; f++) {
                for (uint32_t i = 0u; i < 2u * M; i++) {
                    if (!isfinite(kin_p[(size_t)f * 2u * M + i])) {
                        cst = BM_ERR_NONFINITE;
                    }
                }
                for (uint32_t i = 0u; i < params->n_dofs * M; i++) {
                    if (!isfinite(rm_p[(size_t)f * params->n_dofs * M + i])) {
                        cst = BM_ERR_NONFINITE;
                    }
                }
                for (uint32_t i = 0u; i < params->n_dofs; i++) {
                    if (!isfinite(tq_p[(size_t)f * params->n_dofs + i])) {
                        cst = BM_ERR_NONFINITE;
                    }
                }
            }
        }
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    spin_wait_event(sc, cb, sig);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns =
        (info != NULL || is_probe != 0) ? read_gpu_ns(cb, wall_ns) : wall_ns;
    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    BiomedStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_BIOMED_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_MUSCLE, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        size_t bm = (size_t)B * (size_t)M;
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = params->max_iters;
        info->counts[0] = B;
        info->counts[1] = M;
        info->counts[2] = params->n_dofs;
        info->counts[3] = hs.counts[3] + cconv;
        info->total_value = ((double)hs.total + ctot) / (double)bm;
        info->aux_value = ((double)hs.aux + caux) / (double)bm;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, bm);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6 GPU: Single-CB 3D Pennes Bio-Heat & Arrhenius/CEM43 Ablation
// ===========================================================================

static bm_status validate_bioheat_bufs(
    bm_gpu_biomed *ctx, bm_biomed_buf temp_in, bm_biomed_buf k_in,
    bm_biomed_buf omega_in, bm_biomed_buf q_ext_in, bm_biomed_buf damage_in,
    bm_biomed_buf temp_out, bm_biomed_buf damage_out, bm_biomed_buf cem43_out,
    bm_biomed_buf summary, const bm_biomed_bioheat_params *params,
    int *any_priv_out)
{
    bm_status st = bm_biomed_bioheat_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t N =
        (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    const size_t sz = N * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)temp_in.buf, temp_in.off,
                     sz) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)temp_out.buf,
                     temp_out.off, sz) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)damage_out.buf,
                     damage_out.off, sz)) {
        return BM_ERR_ARG;
    }
    if (k_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)k_in.buf, k_in.off, sz)) {
        return BM_ERR_ARG;
    }
    if (omega_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)omega_in.buf,
                     omega_in.off, sz)) {
        return BM_ERR_ARG;
    }
    if (q_ext_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)q_ext_in.buf,
                     q_ext_in.off, sz)) {
        return BM_ERR_ARG;
    }
    if (damage_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)damage_in.buf,
                     damage_in.off, sz)) {
        return BM_ERR_ARG;
    }
    if (cem43_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cem43_out.buf,
                     cem43_out.off, sz)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf,
                     summary.off, BIO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bio_mtl_range ins[5] = {
        {(__bridge id<MTLBuffer>)temp_in.buf, temp_in.off, sz},
        {(__bridge id<MTLBuffer>)k_in.buf, k_in.off,
         k_in.buf != NULL ? sz : 0u},
        {(__bridge id<MTLBuffer>)omega_in.buf, omega_in.off,
         omega_in.buf != NULL ? sz : 0u},
        {(__bridge id<MTLBuffer>)q_ext_in.buf, q_ext_in.off,
         q_ext_in.buf != NULL ? sz : 0u},
        {(__bridge id<MTLBuffer>)damage_in.buf, damage_in.off,
         damage_in.buf != NULL ? sz : 0u},
    };
    bio_mtl_range outs[4] = {
        {(__bridge id<MTLBuffer>)temp_out.buf, temp_out.off, sz},
        {(__bridge id<MTLBuffer>)damage_out.buf, damage_out.off, sz},
        {(__bridge id<MTLBuffer>)cem43_out.buf, cem43_out.off,
         cem43_out.buf != NULL ? sz : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? BIO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)temp_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)k_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)omega_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)q_ext_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)damage_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)temp_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)damage_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)cem43_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status bioheat_encode_core(
    bm_gpu_biomed *ctx, id<MTLCommandBuffer> cb, BmBiomedScratch *sc,
    bm_biomed_buf temp_in, bm_biomed_buf k_in, bm_biomed_buf omega_in,
    bm_biomed_buf q_ext_in, bm_biomed_buf damage_in, bm_biomed_buf temp_out,
    bm_biomed_buf damage_out, bm_biomed_buf cem43_out, bm_biomed_buf summary,
    const bm_biomed_bioheat_params *params, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const size_t N =
        (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
    const size_t sz = N * sizeof(float);

    if (params->n_steps > 1u &&
        ![sc ensurePrivSlot:PV_A device:ctx->dev bytes:sz]) {
        return BM_ERR_MEMORY;
    }

    BioHeatP bp;
    memset(&bp, 0, sizeof bp);
    bp.nx = params->nx;
    bp.ny = params->ny;
    bp.nz = params->nz;
    bp.n_steps = params->n_steps;
    bp.bc = (uint32_t)params->bc;
    bp.mask = (k_in.buf != NULL ? 1u : 0u) |
              (omega_in.buf != NULL ? 2u : 0u) |
              (q_ext_in.buf != NULL ? 4u : 0u) |
              (damage_in.buf != NULL ? 8u : 0u) |
              (cem43_out.buf != NULL ? 16u : 0u);
    bp.has_arrh = (params->arrh_a > 0.0f) ? 1u : 0u;
    bp.want_stats = want_stats ? 1u : 0u;
    bp.dx = params->dx;
    bp.dy = params->dy;
    bp.dz = params->dz;
    bp.dt = params->dt;
    bp.rho_c = params->rho_c;
    bp.rho_b_cb = params->rho_b_cb;
    bp.t_arterial = params->t_arterial;
    bp.q_met = params->q_met;
    bp.k_uniform = params->k_uniform;
    bp.omega_b0 = params->omega_b0;
    bp.stasis_beta = params->stasis_beta;
    bp.log_arrh_a =
        bp.has_arrh != 0u ? (float)log((double)params->arrh_a) : 0.0f;
    bp.ea_r = (float)((double)params->arrh_ea / (double)params->gas_r);
    bp.temp_kelvin_offset = params->temp_kelvin_offset;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, lazy_cache_get(ctx), sc);

    uint32_t init_tgs = div_up((uint32_t)N, 256u);
    if (init_tgs > 512u) init_tgs = 512u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_BIOHEAT_INIT]];
    [enc setBuffer:(__bridge id<MTLBuffer>)temp_in.buf
            offset:temp_in.off
           atIndex:0u];
    bind_buf_or_dummy(enc, k_in, lazy_cache_get(ctx)->dummy_buf, 1u);
    bind_buf_or_dummy(enc, omega_in, lazy_cache_get(ctx)->dummy_buf, 2u);
    bind_buf_or_dummy(enc, q_ext_in, lazy_cache_get(ctx)->dummy_buf, 3u);
    bind_buf_or_dummy(enc, damage_in, lazy_cache_get(ctx)->dummy_buf, 4u);
    [enc setBuffer:(__bridge id<MTLBuffer>)damage_out.buf
            offset:damage_out.off
           atIndex:5u];
    bind_buf_or_dummy(enc, cem43_out, lazy_cache_get(ctx)->dummy_buf, 6u);
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
    [enc setBytes:&bp length:sizeof bp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(init_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    MTLSize grid =
        MTLSizeMake(div_up(params->nx, 16u), div_up(params->ny, 16u), 1u);
    MTLSize tg = MTLSizeMake(16u, 16u, 1u);
    id<MTLBuffer> tin_b = (__bridge id<MTLBuffer>)temp_in.buf;
    id<MTLBuffer> tout_b = (__bridge id<MTLBuffer>)temp_out.buf;

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_BIOHEAT_STEP]];
    for (uint32_t s = 0u; s < params->n_steps; s++) {
        int to_out = (((params->n_steps - 1u - s) & 1u) == 0u);
        id<MTLBuffer> tc = (s == 0u) ? tin_b : (to_out ? sc->_pv[PV_A] : tout_b);
        size_t tco = (s == 0u) ? temp_in.off : (to_out ? 0u : temp_out.off);
        id<MTLBuffer> tn = to_out ? tout_b : sc->_pv[PV_A];
        size_t tno = to_out ? temp_out.off : 0u;

        [enc setBuffer:tc offset:tco atIndex:0u];
        bind_buf_or_dummy(enc, k_in, lazy_cache_get(ctx)->dummy_buf, 1u);
        bind_buf_or_dummy(enc, omega_in, lazy_cache_get(ctx)->dummy_buf, 2u);
        bind_buf_or_dummy(enc, q_ext_in, lazy_cache_get(ctx)->dummy_buf, 3u);
        [enc setBuffer:tn offset:tno atIndex:4u];
        [enc setBuffer:(__bridge id<MTLBuffer>)damage_out.buf
                offset:damage_out.off
               atIndex:5u];
        bind_buf_or_dummy(enc, cem43_out, lazy_cache_get(ctx)->dummy_buf, 6u);
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
        [enc setBytes:&bp length:sizeof bp atIndex:8u];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }

    if (want_stats) {
        BioRedP rp;
        memset(&rp, 0, sizeof rp);
        rp.count = (uint32_t)N;
        rp.col_a = 2u; // count damage_out >= 1.0f -> counts[3]
        rp.mode = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_REDUCE_STATS]];
        [enc setBuffer:tout_b offset:temp_out.off atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)damage_out.buf
                offset:damage_out.off
               atIndex:1u];
        [enc setBuffer:lazy_cache_get(ctx)->dummy_buf offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&rp length:sizeof rp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        BioSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_steps;
        sp.c0 = params->nx;
        sp.c1 = params->ny;
        sp.c2 = params->nz;
        sp.div_tot = (uint32_t)N;
        sp.div_aux = (uint32_t)N;
        sp.use_counts = 1u;
        encode_write_summary(enc, lazy_cache_get(ctx), sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_biomed_bioheat_f32_encode(
    bm_gpu_biomed *ctx, void *cb, bm_biomed_buf temp_in, bm_biomed_buf k_in,
    bm_biomed_buf omega_in, bm_biomed_buf q_ext_in, bm_biomed_buf damage_in,
    bm_biomed_buf temp_out, bm_biomed_buf damage_out, bm_biomed_buf cem43_out,
    bm_biomed_buf summary, const bm_biomed_bioheat_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_bioheat_bufs(
        ctx, temp_in, k_in, omega_in, q_ext_in, damage_in, temp_out, damage_out,
        cem43_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = bioheat_encode_core(ctx, mcb, sc, temp_in, k_in, omega_in, q_ext_in,
                             damage_in, temp_out, damage_out, cem43_out,
                             summary, params, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_biomed_bioheat_f32(
    bm_gpu_biomed *ctx, bm_biomed_buf temp_in, bm_biomed_buf k_in,
    bm_biomed_buf omega_in, bm_biomed_buf q_ext_in, bm_biomed_buf damage_in,
    bm_biomed_buf temp_out, bm_biomed_buf damage_out, bm_biomed_buf cem43_out,
    const bm_biomed_bioheat_params *params, bm_biomed_info *info)
{
    int any_priv = 0;
    bm_biomed_buf null_buf = {NULL, 0u};
    bm_status st = validate_bioheat_bufs(
        ctx, temp_in, k_in, omega_in, q_ext_in, damage_in, temp_out, damage_out,
        cem43_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BIOMED_CPU || ctx->mode == BM_BIOMED_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    bm_biomed_mode eff = ctx->mode;
    if (eff == BM_BIOMED_AUTO || eff == BM_BIOMED_HETERO) eff = BM_BIOMED_GPU;
    if (eff == BM_BIOMED_CPU) {
        return bm_cpu_biomed_bioheat_f32(
            shared_f32_ro(temp_in), shared_f32_ro(k_in),
            shared_f32_ro(omega_in), shared_f32_ro(q_ext_in),
            shared_f32_ro(damage_in), shared_f32_rw(temp_out),
            shared_f32_rw(damage_out), shared_f32_rw(cem43_out), params, info);
    }

    BmBiomedScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    uint64_t wt0 = bm_cpu_now_ns();
    st = bioheat_encode_core(ctx, cb, sc, temp_in, k_in, omega_in, q_ext_in,
                             damage_in, temp_out, damage_out, cem43_out,
                             null_buf, params, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    spin_wait_event(sc, cb, sig);

    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = info != NULL ? read_gpu_ns(cb, wall_ns) : wall_ns;
    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    BiomedStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    if (gst != BM_OK) return gst;

    if (info != NULL) {
        size_t N =
            (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)N;
        info->iterations = params->n_steps;
        info->counts[0] = params->nx;
        info->counts[1] = params->ny;
        info->counts[2] = params->nz;
        info->counts[3] = hs.counts[3];
        info->total_value = (double)hs.total / (double)N;
        info->aux_value = (double)hs.aux / (double)N;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, N);
        info->output_peak = (double)hs.peak;
        info->gpu_ns = gns;
    }
    return BM_OK;
}
