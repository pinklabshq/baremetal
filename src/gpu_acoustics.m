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

#include <baremetal/acoustics.h>
#include <baremetal/timing.h>

#define AC_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range workers from src/cpu_acoustics.c for concurrent HETERO
AC_HIDDEN uint32_t bm_acoustics_pcores(void);
AC_HIDDEN void bm_acoustics_rir_late_params(
    const bm_acoustics_room_rir_params *p, float *amp_out, float *decay_out,
    float *t_lo_out, float *t_hi_out);
AC_HIDDEN bm_status bm_acoustics_cpu_kwave_range(
    const float *p_init, const float *u_init, const float *c0,
    const float *rho0, const float *bon_a, const uint32_t *src_indices,
    const float *src_signal, const uint32_t *sensor_indices, float *p_out,
    float *p_max_out, float *sensor_out,
    const bm_acoustics_kwave_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
AC_HIDDEN bm_status bm_acoustics_cpu_ultrasound_bf_range(
    const float *rf_data, const float *elem_x, const float *elem_z,
    const float *grid_x, const float *grid_z, float *rf_out, float *env_out,
    float *bmode_out, float *cf_out,
    const bm_acoustics_ultrasound_bf_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
AC_HIDDEN bm_status bm_acoustics_cpu_room_rir_range(
    const float *mic_pos, float *rir_out, float *edc_db_out, float *metrics_out,
    const bm_acoustics_room_rir_params *params, uint32_t m0, uint32_t m1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
AC_HIDDEN bm_status bm_acoustics_cpu_ambisonics_range(
    const float *src_audio, const float *src_dirs, const float *euler_zyz,
    const float *decode_mat, float *hoa_out, float *spk_out, float *sh_out,
    float *wigner_d_out, const bm_acoustics_ambisonics_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
AC_HIDDEN bm_status bm_acoustics_cpu_underwater_pe_range(
    const float *freqs, const float *c_profile, const float *alpha_profile,
    const float *psi_init, float *tl_out, float *psi_out,
    const bm_acoustics_underwater_pe_params *params, uint32_t f0, uint32_t f1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
AC_HIDDEN bm_status bm_acoustics_cpu_ray_trace_range(
    const float *c_tab, const float *ray_init, float *end_state_out,
    uint32_t *bounces_out, float *traj_out,
    const bm_acoustics_ray_trace_params *params, uint32_t r0, uint32_t r1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);

#define AC_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define AC_POOL_KEEP 8u
#define AC_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define AC_SUM_BYTES ((size_t)BM_ACOUSTICS_SUMMARY_WORDS * sizeof(uint32_t))
#define AC_ST_NONFINITE 1u
#define AC_ST_RANGE 2u
#define AC_ST_MEMORY 4u
#define AC_PI 3.14159265358979323846264338327950288
#define AC_TWO_PI 6.28318530717958647692528676655900577
#define AC_TW_C2C_TOTAL 8188u
#define AC_TW_HALF_TOTAL 4105u
#define AC_TW_DST_TOTAL 8192u

#define AC_HETERO_CAL_CALLS 5u
#define AC_HETERO_WINDOW 64u
#define AC_HETERO_ALONE_TICK 32u
#define AC_HETERO_MIN_FRAC 0.15
#define AC_HETERO_MAX_FRAC 0.98
#define AC_HETERO_HYSTERESIS 0.03
#define AC_HETERO_RATE_ALPHA 0.50
#define AC_HETERO_SNAP_RATIO 1.25
#define AC_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_acoustics_mode m)
{
    return m >= BM_ACOUSTICS_AUTO && m <= BM_ACOUSTICS_HETERO;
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

typedef struct ac_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} ac_mtl_range;

static inline int mtl_ranges_overlap(ac_mtl_range a, ac_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const ac_mtl_range *outs, size_t n_outs,
                              const ac_mtl_range *ins, size_t n_ins)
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

static inline uint32_t next_pow2_u32(uint32_t n)
{
    if (n <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < n && p < 0x80000000u) p <<= 1u;
    return p;
}

static inline uint32_t ism_count_for_order(uint32_t K)
{
    return (4u * K * K * K + 6u * K * K + 8u * K) / 3u + 1u;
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
    if ((f & AC_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & AC_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & AC_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct ac_out_stride {
    bm_acoustics_buf buf;
    uint64_t item_bytes;
} ac_out_stride;

// Choose split in [1, total - 1] nearest frac * total such that EVERY active
// output buffer has a 128-byte cache-line-disjoint boundary at item `split`.
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const ac_out_stride *outs,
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

static inline const float *shared_f32_ro(bm_acoustics_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_acoustics_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline const uint32_t *shared_u32_ro(bm_acoustics_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const uint32_t *)((const uint8_t *)mb.contents + b.off);
}

static inline uint32_t *shared_u32_rw(bm_acoustics_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint32_t *)((uint8_t *)mb.contents + b.off);
}

static inline uint32_t tw_c2c_off_for(uint32_t m)
{
    uint32_t off = 0u;
    for (uint32_t k = 4u; k < m; k <<= 1u) off += k;
    return off;
}

static inline uint32_t tw_half_off_for(uint32_t m)
{
    uint32_t off = 0u;
    for (uint32_t k = 4u; k < m; k <<= 1u) off += (k >> 1u) + 1u;
    return off;
}

static inline uint32_t tw_dst_off_for(uint32_t nz)
{
    uint32_t off = 0u;
    for (uint32_t k = 16u; k < nz; k <<= 1u) off += k;
    return off;
}

// Host/device shared status structure (64 bytes)
typedef struct AcSsq {
    float sc;
    float ss;
} AcSsq;

typedef struct AcStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    uint32_t aux_u0;
    uint32_t aux_u1;
    float total;
    float aux;
    float peak;
    AcSsq ssq;
    uint32_t pad[3];
} AcStatHost;

// Host/MSL parameter structs
typedef struct AcKwP {
    uint32_t batch, nx, ny, nz;
    uint32_t nxh, m_x, n_steps, n_sources;
    uint32_t n_sensors, pml_size, b0, b1;
    uint32_t cur_b, cur_step, mask, rows_per_tg;
    uint32_t k_cols, tw_x_c2c, tw_x_half, tw_y_c2c;
    uint32_t tw_z_c2c, want_stats, do_r2c_next, pad0;
    float dx, dy, dz, dt;
    float c_ref, pml_alpha, alpha_coeff, alpha_power;
} AcKwP;

typedef struct AcBfP {
    uint32_t batch, nx, nz, nfft;
    uint32_t M, S, tx_mode, interp_mode;
    uint32_t use_cf, b0, b1, mask;
    uint32_t tw_c2c_off, want_stats, pad0, pad1;
    float c0, fs, t0, sin_tx;
    float cos_tx, tx_x, tx_z, f_number;
    float db_floor, ref_amp, fs_over_c, t0_samp;
} AcBfP;

typedef struct AcRirP {
    uint32_t n_mics, ism_order, T, H;
    uint32_t n_imgs, m0, m1, mask;
    uint32_t seed_lo, seed_hi, want_stats, pad0;
    float room[3], c0;
    float alpha[6], fs, late_amp;
    float src[3], late_decay;
    float t_lo, t_hi, fs_c_hi, fs_c_lo;
} AcRirP;

typedef struct AcHoaP {
    uint32_t batch, S, K, order;
    uint32_t C, M_spk, sh_norm, b0;
    uint32_t b1, mask, want_stats, pad0;
} AcHoaP;

typedef struct AcPeP {
    uint32_t nz, R, F, c_is_2d;
    uint32_t prop_mode, sponge_cells, f0, f1;
    uint32_t mask, tw_c2c_off, tw_dst_off, want_stats;
    float dz, dr, r0, c_ref;
    float sponge_alpha, dkz_hi, dkz_lo, pad2;
} AcPeP;

typedef struct AcRayP {
    uint32_t n_rays, n_steps, n_z, dim;
    uint32_t r0, r1, mask, want_stats;
    float dz, ds, refl_surf, refl_bot;
    float vol_atten, q_min, z_max, pad0;
} AcRayP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Utilities, Safe Math, Philox4x32-10 & Swizzled FFT
// ---------------------------------------------------------------------------

static NSString *ac_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define AC_ST_NONFINITE 1u\n"
        "#define AC_ST_RANGE 2u\n"
        "#define AC_ST_MEMORY 4u\n"
        "#define AC_PI 3.14159265358979323846f\n"
        "#define AC_TWO_PI 6.28318530717958647692f\n"
        "#define AC_INV_FOUR_PI 0.07957747154594766788f\n"
        "\n"
        "struct AcSsq { float sc; float ss; };\n"
        "struct AcStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint aux_u0;\n"
        "    uint aux_u1;\n"
        "    float total;\n"
        "    float aux;\n"
        "    float peak;\n"
        "    AcSsq ssq;\n"
        "    uint pad[3];\n"
        "};\n"
        "struct AcKwP {\n"
        "    uint batch, nx, ny, nz;\n"
        "    uint nxh, m_x, n_steps, n_sources;\n"
        "    uint n_sensors, pml_size, b0, b1;\n"
        "    uint cur_b, cur_step, mask, rows_per_tg;\n"
        "    uint k_cols, tw_x_c2c, tw_x_half, tw_y_c2c;\n"
        "    uint tw_z_c2c, want_stats, do_r2c_next, pad0;\n"
        "    float dx, dy, dz, dt;\n"
        "    float c_ref, pml_alpha, alpha_coeff, alpha_power;\n"
        "};\n"
        "struct AcBfP {\n"
        "    uint batch, nx, nz, nfft;\n"
        "    uint M, S, tx_mode, interp_mode;\n"
        "    uint use_cf, b0, b1, mask;\n"
        "    uint tw_c2c_off, want_stats, pad0, pad1;\n"
        "    float c0, fs, t0, sin_tx;\n"
        "    float cos_tx, tx_x, tx_z, f_number;\n"
        "    float db_floor, ref_amp, fs_over_c, t0_samp;\n"
        "};\n"
        "struct AcRirP {\n"
        "    uint n_mics, ism_order, T, H;\n"
        "    uint n_imgs, m0, m1, mask;\n"
        "    uint seed_lo, seed_hi, want_stats, pad0;\n"
        "    float room[3], c0;\n"
        "    float alpha[6], fs, late_amp;\n"
        "    float src[3], late_decay;\n"
        "    float t_lo, t_hi, fs_c_hi, fs_c_lo;\n"
        "};\n"
        "struct AcHoaP {\n"
        "    uint batch, S, K, order;\n"
        "    uint C, M_spk, sh_norm, b0;\n"
        "    uint b1, mask, want_stats, pad0;\n"
        "};\n"
        "struct AcPeP {\n"
        "    uint nz, R, F, c_is_2d;\n"
        "    uint prop_mode, sponge_cells, f0, f1;\n"
        "    uint mask, tw_c2c_off, tw_dst_off, want_stats;\n"
        "    float dz, dr, r0, c_ref;\n"
        "    float sponge_alpha, dkz_hi, dkz_lo, pad2;\n"
        "};\n"
        "struct AcRayP {\n"
        "    uint n_rays, n_steps, n_z, dim;\n"
        "    uint r0, r1, mask, want_stats;\n"
        "    float dz, ds, refl_surf, refl_bot;\n"
        "    float vol_atten, q_min, z_max, pad0;\n"
        "};\n"
        "\n"
        "static inline void ac_set_flag(device AcStat *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline bool ac_has_err(device AcStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (AC_ST_NONFINITE | AC_ST_RANGE | AC_ST_MEMORY)) != 0u;\n"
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
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    return df_two_sum(s.x, s.y + a.y);\n"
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
        "static inline float2 df_sub(float2 a, float2 b) {\n"
        "    return df_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 df_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df_sub(a, df_mul(b, float2(q1, 0.0f)));\n"
        "    float q2 = r.x / b.x;\n"
        "    r = df_sub(r, df_mul(b, float2(q2, 0.0f)));\n"
        "    float q3 = r.x / b.x;\n"
        "    return df_add(df_two_sum(q1, q2), float2(q3, 0.0f));\n"
        "}\n"
        "static inline float ac_sqrt_exact(float v) {\n"
        "    if (!(v > 0.0f)) return (v == 0.0f) ? 0.0f : NAN;\n"
        "    float r = rsqrt(v);\n"
        "    float y = v * r;\n"
        "    return fma(fma(-y, y, v), 0.5f * r, y);\n"
        "}\n"
        "static inline float2 df_sqrt(float2 a) {\n"
        "    if (!(a.x > 0.0f)) return float2(a.x == 0.0f ? 0.0f : NAN, 0.0f);\n"
        "    float x = ac_sqrt_exact(a.x);\n"
        "    float2 rem = df_sub(a, df_two_prod(x, x));\n"
        "    return df_two_sum(x, rem.x / (2.0f * x));\n"
        "}\n"
        "static inline float2 df_sincos_phase(float2 ph) {\n"
        "    const float2 two_pi = float2(6.2831854820251465f, -1.7484555314695172e-7f);\n"
        "    float k = rint(ph.x * (1.0f / 6.2831853071795865f));\n"
        "    float2 red = df_sub(ph, df_mul(two_pi, float2(k, 0.0f)));\n"
        "    float r = red.x + red.y;\n"
        "    return float2(cos(r), sin(r));\n"
        "}\n"
        "static inline float ipow_f32(float base, int exp) {\n"
        "    float res = 1.0f, b = base;\n"
        "    int e = exp;\n"
        "    while (e > 0) {\n"
        "        if ((e & 1) != 0) res *= b;\n"
        "        b *= b;\n"
        "        e >>= 1;\n"
        "    }\n"
        "    return res;\n"
        "}\n"
        "static inline float ac_hypot_safe(float a, float b) {\n"
        "    if (!isfinite(a) || !isfinite(b)) return NAN;\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float m = aa > ab ? aa : ab;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float ra = a / m, rb = b / m;\n"
        "    return m * sqrt(ra * ra + rb * rb);\n"
        "}\n"
        "static inline float ac_norm3_safe(float x, float y, float z) {\n"
        "    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return NAN;\n"
        "    float ax = fabs(x), ay = fabs(y), az = fabs(z);\n"
        "    float m = ax > ay ? ax : ay;\n"
        "    if (az > m) m = az;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float rx = x / m, ry = y / m, rz = z / m;\n"
        "    return m * sqrt(rx * rx + ry * ry + rz * rz);\n"
        "}\n"
        "static inline float2 ssq_add(float2 acc, float x) {\n"
        "    if (!isfinite(x)) return float2(NAN, 1.0f);\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return acc;\n"
        "    if (!isfinite(acc.x)) return acc;\n"
        "    if (acc.x == 0.0f) return float2(ax, 1.0f);\n"
        "    if (ax > acc.x) {\n"
        "        float r = acc.x / ax;\n"
        "        return float2(ax, acc.y * (r * r) + 1.0f);\n"
        "    }\n"
        "    float r = ax / acc.x;\n"
        "    return float2(acc.x, acc.y + r * r);\n"
        "}\n"
        "static inline float2 ssq_merge(float2 a, float2 b) {\n"
        "    if (!isfinite(a.x) || !isfinite(a.y)) return a;\n"
        "    if (!isfinite(b.x) || !isfinite(b.y)) return b;\n"
        "    if (b.x == 0.0f) return a;\n"
        "    if (a.x == 0.0f) return b;\n"
        "    if (b.x > a.x) {\n"
        "        float r = a.x / b.x;\n"
        "        return float2(b.x, b.y + a.y * (r * r));\n"
        "    }\n"
        "    float r = b.x / a.x;\n"
        "    return float2(a.x, a.y + b.y * (r * r));\n"
        "}\n"
        "static inline float philox_gauss_f32(uint mic, uint sample_idx, uint k0, uint k1) {\n"
        "    uint c0 = sample_idx, c1 = mic, c2 = 0xA5A55A5Au, c3 = 0x13579BDFu;\n"
        "    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;\n"
        "    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;\n"
        "    for (uint r = 0u; r < 10u; r++) {\n"
        "        uint hi0 = mulhi(M0, c0), lo0 = M0 * c0;\n"
        "        uint hi1 = mulhi(M1, c2), lo1 = M1 * c2;\n"
        "        uint nc0 = hi1 ^ c1 ^ k0;\n"
        "        uint nc1 = lo1;\n"
        "        uint nc2 = hi0 ^ c3 ^ k1;\n"
        "        uint nc3 = lo0;\n"
        "        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;\n"
        "        k0 += W0; k1 += W1;\n"
        "    }\n"
        "    const float sc = 1.0f / 16777216.0f;\n"
        "    float u0 = float(c0 >> 8) * sc - 0.5f;\n"
        "    float u1 = float(c1 >> 8) * sc - 0.5f;\n"
        "    float u2 = float(c2 >> 8) * sc - 0.5f;\n"
        "    float u3 = float(c3 >> 8) * sc - 0.5f;\n"
        "    return ((u0 + u1) + (u2 + u3)) * 1.7320508075688772f;\n"
        "}\n"
        "static inline uint swz16(uint i) { return i ^ (((i >> 4) ^ (i >> 8)) & 15u); }\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_tw(float2 a, float2 w, bool inv) {\n"
        "    float wi = inv ? -w.y : w.y;\n"
        "    return float2(fma(a.x, w.x, -a.y * wi), fma(a.x, wi, a.y * w.x));\n"
        "}\n"
        "static inline void radix4(thread float2 &x0, thread float2 &x1,\n"
        "                          thread float2 &x2, thread float2 &x3, bool inv) {\n"
        "    float2 a0 = x0 + x2, a1 = x0 - x2;\n"
        "    float2 a2 = x1 + x3, a3 = x1 - x3;\n"
        "    x0 = a0 + a2; x2 = a0 - a2;\n"
        "    if (!inv) {\n"
        "        x1 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "        x3 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "    } else {\n"
        "        x1 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "        x3 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "    }\n"
        "}\n"
        "static inline void radix8(thread float2 &x0, thread float2 &x1,\n"
        "                          thread float2 &x2, thread float2 &x3,\n"
        "                          thread float2 &x4, thread float2 &x5,\n"
        "                          thread float2 &x6, thread float2 &x7, bool inv) {\n"
        "    const float c8 = 0.7071067811865475244f;\n"
        "    float2 a0 = x0, a1 = x2, a2 = x4, a3 = x6;\n"
        "    radix4(a0, a1, a2, a3, inv);\n"
        "    float2 b0 = x1, b1 = x3, b2 = x5, b3 = x7;\n"
        "    radix4(b0, b1, b2, b3, inv);\n"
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
        "    x1 = a1 + t1; x5 = a1 - t1;\n"
        "    x2 = a2 + t2; x6 = a2 - t2;\n"
        "    x3 = a3 + t3; x7 = a3 - t3;\n"
        "}\n"
        "static inline void radix16(\n"
        "    thread float2 &x0,  thread float2 &x1,  thread float2 &x2,  thread float2 &x3,\n"
        "    thread float2 &x4,  thread float2 &x5,  thread float2 &x6,  thread float2 &x7,\n"
        "    thread float2 &x8,  thread float2 &x9,  thread float2 &x10, thread float2 &x11,\n"
        "    thread float2 &x12, thread float2 &x13, thread float2 &x14, thread float2 &x15,\n"
        "    bool inv) {\n"
        "    radix4(x0, x4, x8, x12, inv); radix4(x1, x5, x9, x13, inv);\n"
        "    radix4(x2, x6, x10, x14, inv); radix4(x3, x7, x11, x15, inv);\n"
        "    const float c1 = 0.9238795325112867561f, c2 = 0.7071067811865475244f;\n"
        "    if (!inv) {\n"
        "        const float s1 = -0.3826834323650897717f;\n"
        "        x5 = cmul(x5, float2(c1, s1));\n"
        "        x6 = float2((x6.x + x6.y) * c2, (x6.y - x6.x) * c2);\n"
        "        x7 = cmul(x7, float2(-s1, -c1));\n"
        "        x9 = float2((x9.x + x9.y) * c2, (x9.y - x9.x) * c2);\n"
        "        x10 = float2(x10.y, -x10.x);\n"
        "        x11 = float2((x11.y - x11.x) * c2, -(x11.x + x11.y) * c2);\n"
        "        x13 = cmul(x13, float2(-s1, -c1));\n"
        "        x14 = float2((x14.y - x14.x) * c2, -(x14.x + x14.y) * c2);\n"
        "        x15 = cmul(x15, float2(-c1, -s1));\n"
        "    } else {\n"
        "        const float s1 = 0.3826834323650897717f;\n"
        "        x5 = cmul(x5, float2(c1, s1));\n"
        "        x6 = float2((x6.x - x6.y) * c2, (x6.x + x6.y) * c2);\n"
        "        x7 = cmul(x7, float2(s1, c1));\n"
        "        x9 = float2((x9.x - x9.y) * c2, (x9.x + x9.y) * c2);\n"
        "        x10 = float2(-x10.y, x10.x);\n"
        "        x11 = float2(-(x11.x + x11.y) * c2, (x11.x - x11.y) * c2);\n"
        "        x13 = cmul(x13, float2(s1, c1));\n"
        "        x14 = float2(-(x14.x + x14.y) * c2, (x14.x - x14.y) * c2);\n"
        "        x15 = cmul(x15, float2(-c1, -s1));\n"
        "    }\n"
        "    radix4(x0, x1, x2, x3, inv); radix4(x4, x5, x6, x7, inv);\n"
        "    radix4(x8, x9, x10, x11, inv); radix4(x12, x13, x14, x15, inv);\n"
        "    float2 t;\n"
        "    t=x1; x1=x4; x4=t; t=x2; x2=x8; x8=t; t=x3; x3=x12; x12=t;\n"
        "    t=x6; x6=x9; x9=t; t=x7; x7=x13; x13=t; t=x11; x11=x14; x14=t;\n"
        "}\n"
        "static inline void stage_r2_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 1u, mask = N - 1u;\n"
        "    float2 v0 = 0, v1 = 0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r)];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            v1 = cmul_tw(v1, tw[(r * S) & mask], inv);\n"
        "        }\n"
        "        float2 a = v0 + v1, b = v0 - v1;\n"
        "        v0 = a; v1 = b;\n"
        "        ob = j * (2u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob)] = v0;\n"
        "        sm[base + swz16(ob + M_cur)] = v1;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void stage_r4_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 2u, mask = N - 1u;\n"
        "    float2 v0=0, v1=0, v2=0, v3=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r)];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r)];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M_cur + r)];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1 = cmul_tw(v1, tw[(1u * step) & mask], inv);\n"
        "            v2 = cmul_tw(v2, tw[(2u * step) & mask], inv);\n"
        "            v3 = cmul_tw(v3, tw[(3u * step) & mask], inv);\n"
        "        }\n"
        "        radix4(v0, v1, v2, v3, inv);\n"
        "        ob = j * (4u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M_cur)] = v0; sm[base + swz16(ob + 1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob + 2u * M_cur)] = v2; sm[base + swz16(ob + 3u * M_cur)] = v3;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void stage_r8_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 3u, mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r)];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r)];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M_cur + r)];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M_cur + r)];\n"
        "        v4 = sm[base + swz16((j + 4u * S) * M_cur + r)];\n"
        "        v5 = sm[base + swz16((j + 5u * S) * M_cur + r)];\n"
        "        v6 = sm[base + swz16((j + 6u * S) * M_cur + r)];\n"
        "        v7 = sm[base + swz16((j + 7u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1 = cmul_tw(v1, tw[(1u * step) & mask], inv);\n"
        "            v2 = cmul_tw(v2, tw[(2u * step) & mask], inv);\n"
        "            v3 = cmul_tw(v3, tw[(3u * step) & mask], inv);\n"
        "            v4 = cmul_tw(v4, tw[(4u * step) & mask], inv);\n"
        "            v5 = cmul_tw(v5, tw[(5u * step) & mask], inv);\n"
        "            v6 = cmul_tw(v6, tw[(6u * step) & mask], inv);\n"
        "            v7 = cmul_tw(v7, tw[(7u * step) & mask], inv);\n"
        "        }\n"
        "        radix8(v0,v1,v2,v3,v4,v5,v6,v7,inv);\n"
        "        ob = j * (8u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M_cur)] = v0; sm[base + swz16(ob + 1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob + 2u * M_cur)] = v2; sm[base + swz16(ob + 3u * M_cur)] = v3;\n"
        "        sm[base + swz16(ob + 4u * M_cur)] = v4; sm[base + swz16(ob + 5u * M_cur)] = v5;\n"
        "        sm[base + swz16(ob + 6u * M_cur)] = v6; sm[base + swz16(ob + 7u * M_cur)] = v7;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void stage_r16_sm(threadgroup float2 *sm, uint base,\n"
        "                                uint N, uint M_cur, uint S, uint t,\n"
        "                                device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 4u, mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0  = sm[base + swz16((j +  0u * S) * M_cur + r)];\n"
        "        v1  = sm[base + swz16((j +  1u * S) * M_cur + r)];\n"
        "        v2  = sm[base + swz16((j +  2u * S) * M_cur + r)];\n"
        "        v3  = sm[base + swz16((j +  3u * S) * M_cur + r)];\n"
        "        v4  = sm[base + swz16((j +  4u * S) * M_cur + r)];\n"
        "        v5  = sm[base + swz16((j +  5u * S) * M_cur + r)];\n"
        "        v6  = sm[base + swz16((j +  6u * S) * M_cur + r)];\n"
        "        v7  = sm[base + swz16((j +  7u * S) * M_cur + r)];\n"
        "        v8  = sm[base + swz16((j +  8u * S) * M_cur + r)];\n"
        "        v9  = sm[base + swz16((j +  9u * S) * M_cur + r)];\n"
        "        v10 = sm[base + swz16((j + 10u * S) * M_cur + r)];\n"
        "        v11 = sm[base + swz16((j + 11u * S) * M_cur + r)];\n"
        "        v12 = sm[base + swz16((j + 12u * S) * M_cur + r)];\n"
        "        v13 = sm[base + swz16((j + 13u * S) * M_cur + r)];\n"
        "        v14 = sm[base + swz16((j + 14u * S) * M_cur + r)];\n"
        "        v15 = sm[base + swz16((j + 15u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1  = cmul_tw(v1,  tw[( 1u * step) & mask], inv);\n"
        "            v2  = cmul_tw(v2,  tw[( 2u * step) & mask], inv);\n"
        "            v3  = cmul_tw(v3,  tw[( 3u * step) & mask], inv);\n"
        "            v4  = cmul_tw(v4,  tw[( 4u * step) & mask], inv);\n"
        "            v5  = cmul_tw(v5,  tw[( 5u * step) & mask], inv);\n"
        "            v6  = cmul_tw(v6,  tw[( 6u * step) & mask], inv);\n"
        "            v7  = cmul_tw(v7,  tw[( 7u * step) & mask], inv);\n"
        "            v8  = cmul_tw(v8,  tw[( 8u * step) & mask], inv);\n"
        "            v9  = cmul_tw(v9,  tw[( 9u * step) & mask], inv);\n"
        "            v10 = cmul_tw(v10, tw[(10u * step) & mask], inv);\n"
        "            v11 = cmul_tw(v11, tw[(11u * step) & mask], inv);\n"
        "            v12 = cmul_tw(v12, tw[(12u * step) & mask], inv);\n"
        "            v13 = cmul_tw(v13, tw[(13u * step) & mask], inv);\n"
        "            v14 = cmul_tw(v14, tw[(14u * step) & mask], inv);\n"
        "            v15 = cmul_tw(v15, tw[(15u * step) & mask], inv);\n"
        "        }\n"
        "        radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,inv);\n"
        "        ob = j * (16u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob +  0u * M_cur)] = v0;  sm[base + swz16(ob +  1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob +  2u * M_cur)] = v2;  sm[base + swz16(ob +  3u * M_cur)] = v3;\n"
        "        sm[base + swz16(ob +  4u * M_cur)] = v4;  sm[base + swz16(ob +  5u * M_cur)] = v5;\n"
        "        sm[base + swz16(ob +  6u * M_cur)] = v6;  sm[base + swz16(ob +  7u * M_cur)] = v7;\n"
        "        sm[base + swz16(ob +  8u * M_cur)] = v8;  sm[base + swz16(ob +  9u * M_cur)] = v9;\n"
        "        sm[base + swz16(ob + 10u * M_cur)] = v10; sm[base + swz16(ob + 11u * M_cur)] = v11;\n"
        "        sm[base + swz16(ob + 12u * M_cur)] = v12; sm[base + swz16(ob + 13u * M_cur)] = v13;\n"
        "        sm[base + swz16(ob + 14u * M_cur)] = v14; sm[base + swz16(ob + 15u * M_cur)] = v15;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void fft_c2c_sm(threadgroup float2 *sm, uint base, uint M,\n"
        "                              uint t, device const float2 *tw, bool inv) {\n"
        "    if (M == 2u) {\n"
        "        stage_r2_sm(sm, base, 2u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 4u) {\n"
        "        stage_r4_sm(sm, base, 4u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 8u) {\n"
        "        stage_r8_sm(sm, base, 8u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 16u) {\n"
        "        stage_r16_sm(sm, base, 16u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 32u) {\n"
        "        stage_r8_sm(sm, base, 32u, 1u, 4u, t, tw, inv);\n"
        "        stage_r4_sm(sm, base, 32u, 8u, 1u, t, tw, inv);\n"
        "    } else if (M == 64u) {\n"
        "        stage_r8_sm(sm, base, 64u, 1u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 64u, 8u, 1u, t, tw, inv);\n"
        "    } else if (M == 128u) {\n"
        "        stage_r16_sm(sm, base, 128u, 1u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 128u, 16u, 1u, t, tw, inv);\n"
        "    } else if (M == 256u) {\n"
        "        stage_r16_sm(sm, base, 256u, 1u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 256u, 16u, 1u, t, tw, inv);\n"
        "    } else if (M == 512u) {\n"
        "        stage_r8_sm(sm, base, 512u, 1u, 64u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 512u, 8u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 512u, 64u, 1u, t, tw, inv);\n"
        "    } else if (M == 1024u) {\n"
        "        stage_r8_sm(sm, base, 1024u, 1u, 128u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 1024u, 8u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 1024u, 64u, 1u, t, tw, inv);\n"
        "    } else if (M == 2048u) {\n"
        "        stage_r8_sm(sm, base, 2048u, 1u, 256u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 2048u, 8u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 2048u, 128u, 1u, t, tw, inv);\n"
        "    } else {\n"
        "        stage_r16_sm(sm, base, 4096u, 1u, 256u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 4096u, 16u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 4096u, 256u, 1u, t, tw, inv);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ac_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                        constant uint &n [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gs [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < n; i += gs) buf[i] = 0u;\n"
        "}\n"
        "kernel void ac_check_finite(device const float *src [[buffer(0)]],\n"
        "                            device AcStat *st [[buffer(1)]],\n"
        "                            constant uint &n [[buffer(2)]],\n"
        "                            uint gid [[thread_position_in_grid]],\n"
        "                            uint gs [[threads_per_grid]]) {\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < n; i += gs) {\n"
        "        if (!isfinite(src[i])) bad = true;\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "}\n"
        "static inline void ac_atomic_add_f32(device atomic_uint *addr, float v) {\n"
        "    if (v == 0.0f) return;\n"
        "    uint cur = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float nxt = as_type<float>(cur) + v;\n"
        "        if (atomic_compare_exchange_weak_explicit(\n"
        "                addr, &cur, as_type<uint>(nxt),\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "kernel void ac_reduce_stats(device const float *arr [[buffer(0)]],\n"
        "                            device AcStat *st [[buffer(1)]],\n"
        "                            constant uint &n [[buffer(2)]],\n"
        "                            constant uint &mode [[buffer(3)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    threadgroup float2 s_ssq[256];\n"
        "    threadgroup float s_pk[256];\n"
        "    threadgroup float s_tot[256];\n"
        "    threadgroup uint s_nf[256];\n"
        "    float2 acc = float2(0.0f);\n"
        "    float pk = 0.0f, tot = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float v = (mode == 2u) ? arr[8u * i + 7u] : arr[i];\n"
        "        if (!isfinite(v)) { nf = 1u; } else {\n"
        "            float av = fabs(v);\n"
        "            if (av > pk) pk = av;\n"
        "            acc = ssq_add(acc, v);\n"
        "            tot += (mode == 0u) ? (v * v) : v;\n"
        "        }\n"
        "    }\n"
        "    s_ssq[tid] = acc; s_pk[tid] = pk; s_tot[tid] = tot; s_nf[tid] = nf;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_ssq[tid] = ssq_merge(s_ssq[tid], s_ssq[tid + off]);\n"
        "            if (s_pk[tid + off] > s_pk[tid]) s_pk[tid] = s_pk[tid + off];\n"
        "            s_tot[tid] += s_tot[tid + off];\n"
        "            s_nf[tid] |= s_nf[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (s_nf[0] != 0u) {\n"
        "            ac_set_flag(st, AC_ST_NONFINITE);\n"
        "        } else {\n"
        "            st->total = s_tot[0];\n"
        "            st->peak = s_pk[0];\n"
        "            st->ssq.sc = s_ssq[0].x;\n"
        "            st->ssq.ss = s_ssq[0].y;\n"
        "            if (mode == 2u) {\n"
        "                st->aux = float(atomic_load_explicit(&st->aux_u0, memory_order_relaxed));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void ac_reduce_aux(device const float *arr [[buffer(0)]],\n"
        "                          device AcStat *st [[buffer(1)]],\n"
        "                          constant uint &n [[buffer(2)]],\n"
        "                          constant uint &mode [[buffer(3)]],\n"
        "                          constant float &scale [[buffer(4)]],\n"
        "                          uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    if (mode == 5u) {\n"
        "        if (tid == 0u) {\n"
        "            st->aux = as_type<float>(atomic_load_explicit(&st->aux_u0, memory_order_relaxed));\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    threadgroup float s_aux[256];\n"
        "    float acc = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        if (mode == 0u) {\n"
        "            float v = arr[i];\n"
        "            if (v > acc) acc = v;\n"
        "        } else if (mode == 1u) {\n"
        "            acc += arr[i];\n"
        "        } else if (mode == 2u) {\n"
        "            acc += arr[4u * i];\n"
        "        } else if (mode == 3u) {\n"
        "            float v = arr[i];\n"
        "            acc = fma(v, v, acc);\n"
        "        } else if (mode == 4u) {\n"
        "            float vr = arr[2u * i], vi = arr[2u * i + 1u];\n"
        "            acc += fma(vr, vr, vi * vi) * scale;\n"
        "        }\n"
        "    }\n"
        "    s_aux[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            if (mode == 0u) s_aux[tid] = max(s_aux[tid], s_aux[tid + off]);\n"
        "            else s_aux[tid] += s_aux[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) st->aux = s_aux[0];\n"
        "}\n"
        "kernel void ac_write_summary(device AcStat *st [[buffer(0)]],\n"
        "                             device uint *summary [[buffer(1)]],\n"
        "                             constant uint &has_sum [[buffer(2)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u || has_sum == 0u) return;\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float scode = 0.0f;\n"
        "    if ((fl & AC_ST_MEMORY) != 0u) scode = 3.0f;\n"
        "    else if ((fl & AC_ST_NONFINITE) != 0u) scode = 1.0f;\n"
        "    else if ((fl & AC_ST_RANGE) != 0u) scode = 2.0f;\n"
        "    summary[0] = as_type<uint>(st->total);\n"
        "    summary[1] = as_type<uint>(st->aux);\n"
        "    summary[2] = as_type<uint>(st->peak);\n"
        "    summary[3] = as_type<uint>(scode);\n"
        "    summary[4] = atomic_load_explicit(&st->counts[0], memory_order_relaxed);\n"
        "    summary[5] = atomic_load_explicit(&st->counts[1], memory_order_relaxed);\n"
        "    summary[6] = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "    summary[7] = atomic_load_explicit(&st->counts[3], memory_order_relaxed);\n"
        "    summary[8] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    summary[9] = as_type<uint>(st->ssq.sc);\n"
        "    summary[10] = as_type<uint>(st->ssq.ss);\n"
        "    summary[11] = fl;\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (Single-CB 2D/3D k-Space Nonlinear Westervelt Solver)
// ---------------------------------------------------------------------------

static NSString *ac_msl_part2(void)
{
    static const char s[] =
        "\n"
        "static inline float kw_k1d(uint idx, uint n, float h) {\n"
        "    int ii = (idx <= (n >> 1u)) ? int(idx) : (int(idx) - int(n));\n"
        "    return (AC_TWO_PI * float(ii)) / (float(n) * h);\n"
        "}\n"
        "static inline void kw_r2c_pack_row(\n"
        "    threadgroup float2 *sm, uint base, uint M, uint t, uint t_row,\n"
        "    device const float2 *tw_c2c, device const float2 *tw_half,\n"
        "    device float2 *xo, bool act) {\n"
        "    fft_c2c_sm(sm, base, M, t, tw_c2c, false);\n"
        "    if (act) {\n"
        "        uint mh = M >> 1u;\n"
        "        if (t == 0u) {\n"
        "            float2 dc = sm[base + swz16(0u)];\n"
        "            xo[0u] = float2(dc.x + dc.y, 0.0f);\n"
        "            xo[M]  = float2(dc.x - dc.y, 0.0f);\n"
        "            float2 zm = sm[base + swz16(mh)];\n"
        "            xo[mh] = float2(zm.x, -zm.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = sm[base + swz16(k)], b = sm[base + swz16(mk)];\n"
        "            float2 e = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "            float2 o = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "            float2 w = cmul(tw_half[k], o);\n"
        "            xo[k] = e + w;\n"
        "            xo[mk] = float2(e.x - w.x, -(e.y - w.y));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "static inline void kw_c2r_unpack_row(\n"
        "    threadgroup float2 *sm, uint base, uint M, uint t, uint t_row,\n"
        "    device const float2 *tw_c2c, device const float2 *tw_half,\n"
        "    device const float2 *xi, bool act) {\n"
        "    uint mh = M >> 1u;\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float x0 = xi[0u].x, xm = xi[M].x;\n"
        "            sm[base + swz16(0u)] = float2(x0 + xm, x0 - xm);\n"
        "            float2 xh = xi[mh];\n"
        "            sm[base + swz16(mh)] = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = xi[k], b = xi[mk];\n"
        "            float2 e = float2(a.x + b.x, a.y - b.y);\n"
        "            float2 d = float2(a.x - b.x, a.y + b.y);\n"
        "            float2 w = cmul_tw(d, tw_half[k], true);\n"
        "            sm[base + swz16(k)]  = float2(e.x - w.y,  e.y + w.x);\n"
        "            sm[base + swz16(mk)] = float2(e.x + w.y, -e.y + w.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint k = t; k < M; k += t_row) sm[base + swz16(k)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, tw_c2c, true);\n"
        "}\n"
        "\n"
        "kernel void kw_validate_medium(\n"
        "    device const float *c0 [[buffer(0)]],\n"
        "    device const float *rho0 [[buffer(1)]],\n"
        "    device const float *bon_a [[buffer(2)]],\n"
        "    device const uint *src_idx [[buffer(3)]],\n"
        "    device const uint *sen_idx [[buffer(4)]],\n"
        "    device float *pml_buf [[buffer(5)]],\n"
        "    device AcStat *st [[buffer(6)]],\n"
        "    constant AcKwP &p [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint i = gid; i < N; i += gs) {\n"
        "        float cv = c0[i], rv = rho0[i];\n"
        "        if (!isfinite(cv) || !isfinite(rv)) nf = true;\n"
        "        else if (cv <= 0.0f || rv <= 0.0f) rng = true;\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            float ba = bon_a[i];\n"
        "            if (!isfinite(ba)) nf = true;\n"
        "            else if (ba < 0.0f) rng = true;\n"
        "        }\n"
        "    }\n"
        "    for (uint i = gid; i < p.n_sources; i += gs) {\n"
        "        if (src_idx[i] >= N) rng = true;\n"
        "    }\n"
        "    for (uint i = gid; i < p.n_sensors; i += gs) {\n"
        "        if (sen_idx[i] >= N) rng = true;\n"
        "    }\n"
        "    if (nf) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    if (rng) ac_set_flag(st, AC_ST_RANGE);\n"
        "    // Build 1D PML tables: [pml_rx(nx), pml_ux(nx), pml_ry(ny), pml_uy(ny), pml_rz(nz), pml_uz(nz)]\n"
        "    uint tot_pml = 2u * (p.nx + p.ny + p.nz);\n"
        "    for (uint idx = gid; idx < tot_pml; idx += gs) {\n"
        "        float val = 1.0f;\n"
        "        if (p.pml_size > 0u && p.pml_alpha > 0.0f) {\n"
        "            uint ps = p.pml_size;\n"
        "            uint n, pos; bool is_u; float h; bool active = true;\n"
        "            if (idx < 2u * p.nx) {\n"
        "                n = p.nx; h = p.dx; is_u = (idx >= p.nx); pos = is_u ? (idx - p.nx) : idx;\n"
        "            } else if (idx < 2u * (p.nx + p.ny)) {\n"
        "                uint rel = idx - 2u * p.nx;\n"
        "                n = p.ny; h = p.dy; is_u = (rel >= p.ny); pos = is_u ? (rel - p.ny) : rel;\n"
        "            } else {\n"
        "                uint rel = idx - 2u * (p.nx + p.ny);\n"
        "                n = p.nz; h = p.dz; is_u = (rel >= p.nz); pos = is_u ? (rel - p.nz) : rel;\n"
        "                if (p.nz == 1u) active = false;\n"
        "            }\n"
        "            if (active) {\n"
        "                uint d_edge = min(pos, n - 1u - pos);\n"
        "                if (d_edge < ps) {\n"
        "                    float df = is_u ? max(0.0f, float(ps) - (float(d_edge) + 0.5f)) : float(ps - d_edge);\n"
        "                    float frac = df / float(ps);\n"
        "                    float sig = p.pml_alpha * (p.c_ref / h) * frac * frac * frac * frac;\n"
        "                    val = exp(-0.5f * sig * p.dt);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        pml_buf[idx] = val;\n"
        "    }\n"
        "    if (gid == 0u) {\n"
        "        atomic_store_explicit(&st->max_iters, p.n_steps, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[1], p.nx, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[2], p.ny, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[3], p.nz, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void kw_init_batch(\n"
        "    device const float *p_init [[buffer(0)]],\n"
        "    device const float *u_init [[buffer(1)]],\n"
        "    device const float *c0 [[buffer(2)]],\n"
        "    device float *pcur [[buffer(3)]],\n"
        "    device float *u_buf [[buffer(4)]],\n"
        "    device float *rho_buf [[buffer(5)]],\n"
        "    device float *p_max [[buffer(6)]],\n"
        "    device AcStat *st [[buffer(7)]],\n"
        "    constant AcKwP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    uint nd = (p.nz > 1u) ? 3u : 2u;\n"
        "    float inv_nd = 1.0f / float(nd);\n"
        "    ulong b_off = ulong(p.cur_b) * ulong(N);\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < N; i += gs) {\n"
        "        float pv = p_init[b_off + i];\n"
        "        if (!isfinite(pv)) { bad = true; continue; }\n"
        "        float c0v = c0[i];\n"
        "        float r0e = ((pv / c0v) / c0v) * inv_nd;\n"
        "        if (!isfinite(r0e)) { bad = true; continue; }\n"
        "        pcur[i] = pv;\n"
        "        rho_buf[i] = r0e;\n"
        "        rho_buf[N + i] = r0e;\n"
        "        if (nd == 3u) rho_buf[2u * N + i] = r0e;\n"
        "        if ((p.mask & 4u) != 0u) p_max[b_off + i] = fabs(pv);\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            ulong u_off = ulong(p.cur_b) * ulong(nd) * ulong(N);\n"
        "            float vx = u_init[u_off + i];\n"
        "            float vy = u_init[u_off + N + i];\n"
        "            if (!isfinite(vx) || !isfinite(vy)) bad = true;\n"
        "            u_buf[i] = vx;\n"
        "            u_buf[N + i] = vy;\n"
        "            if (nd == 3u) {\n"
        "                float vz = u_init[u_off + 2u * N + i];\n"
        "                if (!isfinite(vz)) bad = true;\n"
        "                u_buf[2u * N + i] = vz;\n"
        "            }\n"
        "        } else {\n"
        "            u_buf[i] = 0.0f;\n"
        "            u_buf[N + i] = 0.0f;\n"
        "            if (nd == 3u) u_buf[2u * N + i] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "}\n"
        "\n"
        "// Row R2C of pcur[nz*ny, nx] -> spec[nz*ny, nxh]\n"
        "kernel void kw_row_r2c(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device AcStat *st [[buffer(4)]],\n"
        "    constant AcKwP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint total_rows = p.nz * p.ny;\n"
        "    uint R = p.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid * R + rl;\n"
        "    uint M = p.m_x, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    device const float *xi = in + ulong(row_id) * ulong(p.nx);\n"
        "    device float2 *xo = out + ulong(row_id) * ulong(p.nxh);\n"
        "    if (act) {\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            sm[base + swz16(j)] = float2(xi[2u * j], xi[2u * j + 1u]);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    kw_r2c_pack_row(sm, base, M, t, t_row, tw_c2c_all + p.tw_x_c2c,\n"
        "                    tw_half_all + p.tw_x_half, xo, act);\n"
        "}\n"
        "\n"
        "// 2D Fused Column FFT(P_row) -> *Dx+, *Dy+ -> Column IFFT -> DPX_row, DPY_row\n"
        "kernel void kw_2d_col_grad(\n"
        "    device const float2 *p_row [[buffer(0)]],\n"
        "    device float2 *dpx_row [[buffer(1)]],\n"
        "    device float2 *dpy_row [[buffer(2)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(3)]],\n"
        "    device AcStat *st [[buffer(4)]],\n"
        "    constant AcKwP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint KC = p.k_cols, t_col = T / KC;\n"
        "    uint cl = tid / t_col, t = tid & (t_col - 1u);\n"
        "    uint kx_idx = tgid * KC + cl;\n"
        "    bool act = (kx_idx < p.nxh);\n"
        "    uint NY = p.ny, base_p = cl * NY, base_w = (KC + cl) * NY;\n"
        "    device const float2 *tw_y = tw_c2c_all + p.tw_y_c2c;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < NY; y += t_col) {\n"
        "            sm[base_p + swz16(y)] = p_row[ulong(y) * ulong(p.nxh) + kx_idx];\n"
        "        }\n"
        "    } else {\n"
        "        for (uint y = t; y < NY; y += t_col) sm[base_p + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base_p, NY, t, tw_y, false);\n"
        "\n"
        "    float kxv = (AC_TWO_PI * float(kx_idx)) / (float(p.nx) * p.dx);\n"
        "    float phx = 0.5f * kxv * p.dx;\n"
        "    float sx = sin(phx), cx = cos(phx);\n"
        "    float inv_ny = 1.0f / float(NY);\n"
        "    // 1. Dx+ -> sm[base_w] -> IFFT -> dpx_row\n"
        "    for (uint y = t; y < NY; y += t_col) {\n"
        "        float kyv = kw_k1d(y, NY, p.dy);\n"
        "        float kmag = sqrt(kxv * kxv + kyv * kyv);\n"
        "        float arg = 0.5f * p.c_ref * kmag * p.dt;\n"
        "        float kap = (arg > 1e-6f) ? (sin(arg) / arg) : 1.0f;\n"
        "        float2 op = float2(-kxv * kap * sx, kxv * kap * cx) * inv_ny;\n"
        "        sm[base_w + swz16(y)] = cmul(sm[base_p + swz16(y)], op);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base_w, NY, t, tw_y, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < NY; y += t_col) {\n"
        "            dpx_row[ulong(y) * ulong(p.nxh) + kx_idx] = sm[base_w + swz16(y)];\n"
        "        }\n"
        "    }\n"
        "    // 2. Dy+ -> sm[base_w] -> IFFT -> dpy_row\n"
        "    for (uint y = t; y < NY; y += t_col) {\n"
        "        float kyv = kw_k1d(y, NY, p.dy);\n"
        "        float kmag = sqrt(kxv * kxv + kyv * kyv);\n"
        "        float arg = 0.5f * p.c_ref * kmag * p.dt;\n"
        "        float kap = (arg > 1e-6f) ? (sin(arg) / arg) : 1.0f;\n"
        "        float phy = 0.5f * kyv * p.dy;\n"
        "        float2 op = float2(-kyv * kap * sin(phy), kyv * kap * cos(phy)) * inv_ny;\n"
        "        sm[base_w + swz16(y)] = cmul(sm[base_p + swz16(y)], op);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base_w, NY, t, tw_y, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < NY; y += t_col) {\n"
        "            dpy_row[ulong(y) * ulong(p.nxh) + kx_idx] = sm[base_w + swz16(y)];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2D Fused C2R(DP_ax) + velocity update + R2C(u_ax) for ax in {0, 1}\n"
        "kernel void kw_2d_row_u_step_r2c(\n"
        "    device const float2 *dpx_row [[buffer(0)]],\n"
        "    device const float2 *dpy_row [[buffer(1)]],\n"
        "    device float *u_buf [[buffer(2)]],\n"
        "    device const float *rho0 [[buffer(3)]],\n"
        "    device const float *pml_buf [[buffer(4)]],\n"
        "    device float2 *ux_row [[buffer(5)]],\n"
        "    device float2 *uy_row [[buffer(6)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(7)]],\n"
        "    device const float2 *tw_half_all [[buffer(8)]],\n"
        "    device AcStat *st [[buffer(9)]],\n"
        "    constant AcKwP &p [[buffer(10)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 tptg [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint T = tptg.x;\n"
        "    uint ax = tgid.y;\n"
        "    uint R = p.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint y = tgid.x * R + rl;\n"
        "    bool act = (y < p.ny);\n"
        "    uint M = p.m_x, base = rl * M;\n"
        "    uint N = p.nx * p.ny;\n"
        "    device const float2 *dp_in = (ax == 0u ? dpx_row : dpy_row) + ulong(y) * ulong(p.nxh);\n"
        "    device float2 *u_out_row = (ax == 0u ? ux_row : uy_row) + ulong(y) * ulong(p.nxh);\n"
        "    device float *u_cur = u_buf + ulong(ax) * ulong(N) + ulong(y) * ulong(p.nx);\n"
        "    device const float *r0_row = rho0 + ulong(y) * ulong(p.nx);\n"
        "    device const float *pml_ux = pml_buf + p.nx;\n"
        "    float pml_uy = pml_buf[2u * p.nx + p.ny + min(y, p.ny - 1u)];\n"
        "    kw_c2r_unpack_row(sm, base, M, t, t_row, tw_c2c_all + p.tw_x_c2c,\n"
        "                      tw_half_all + p.tw_x_half, dp_in, act);\n"
        "    float inv_nx = 1.0f / float(p.nx);\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float2 dpv = sm[base + swz16(j)] * inv_nx;\n"
        "            uint x0 = 2u * j, x1 = x0 + 1u;\n"
        "            float p0 = (ax == 0u) ? pml_ux[x0] : pml_uy;\n"
        "            float p1 = (ax == 0u) ? pml_ux[x1] : pml_uy;\n"
        "            float un0 = p0 * (p0 * u_cur[x0] - (p.dt * dpv.x) / r0_row[x0]);\n"
        "            float un1 = p1 * (p1 * u_cur[x1] - (p.dt * dpv.y) / r0_row[x1]);\n"
        "            if (!isfinite(un0) || !isfinite(un1)) bad = true;\n"
        "            u_cur[x0] = un0;\n"
        "            u_cur[x1] = un1;\n"
        "            sm[base + swz16(j)] = float2(un0, un1);\n"
        "        }\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    kw_r2c_pack_row(sm, base, M, t, t_row, tw_c2c_all + p.tw_x_c2c,\n"
        "                    tw_half_all + p.tw_x_half, u_out_row, act);\n"
        "}\n"
        "\n"
        "// 2D Fused Column FFT(UX_row, UY_row) -> *Dx-, *Dy- (+ optional |k|^(y-2)) -> IFFT\n"
        "kernel void kw_2d_col_div(\n"
        "    device const float2 *ux_row [[buffer(0)]],\n"
        "    device const float2 *uy_row [[buffer(1)]],\n"
        "    device float2 *dux_row [[buffer(2)]],\n"
        "    device float2 *duy_row [[buffer(3)]],\n"
        "    device float2 *dabs_row [[buffer(4)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(5)]],\n"
        "    device AcStat *st [[buffer(6)]],\n"
        "    constant AcKwP &p [[buffer(7)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint KC = p.k_cols, t_col = T / KC;\n"
        "    uint cl = tid / t_col, t = tid & (t_col - 1u);\n"
        "    uint kx_idx = tgid * KC + cl;\n"
        "    bool act = (kx_idx < p.nxh);\n"
        "    uint NY = p.ny, base0 = cl * NY, base1 = (KC + cl) * NY;\n"
        "    device const float2 *tw_y = tw_c2c_all + p.tw_y_c2c;\n"
        "    bool do_frac = (p.alpha_coeff > 0.0f && fabs(p.alpha_power - 2.0f) > 1e-6f);\n"
        "    float kxv = (AC_TWO_PI * float(kx_idx)) / (float(p.nx) * p.dx);\n"
        "    float phx = 0.5f * kxv * p.dx;\n"
        "    float sx = sin(phx), cx = cos(phx);\n"
        "    float inv_ny = 1.0f / float(NY);\n"
        "\n"
        "    // UX column\n"
        "    if (act) {\n"
        "        for (uint y = t; y < NY; y += t_col) sm[base0 + swz16(y)] = ux_row[ulong(y) * ulong(p.nxh) + kx_idx];\n"
        "    } else {\n"
        "        for (uint y = t; y < NY; y += t_col) sm[base0 + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base0, NY, t, tw_y, false);\n"
        "    for (uint y = t; y < NY; y += t_col) {\n"
        "        float kyv = kw_k1d(y, NY, p.dy);\n"
        "        float kmag = sqrt(kxv * kxv + kyv * kyv);\n"
        "        float arg = 0.5f * p.c_ref * kmag * p.dt;\n"
        "        float kap = (arg > 1e-6f) ? (sin(arg) / arg) : 1.0f;\n"
        "        float2 op = float2(kxv * kap * sx, kxv * kap * cx) * inv_ny;\n"
        "        float2 v = cmul(sm[base0 + swz16(y)], op);\n"
        "        sm[base0 + swz16(y)] = v;\n"
        "        if (do_frac) {\n"
        "            float kpow = (kmag > 0.0f) ? pow(kmag, p.alpha_power - 2.0f) : 0.0f;\n"
        "            sm[base1 + swz16(y)] = v * kpow;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base0, NY, t, tw_y, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < NY; y += t_col) dux_row[ulong(y) * ulong(p.nxh) + kx_idx] = sm[base0 + swz16(y)];\n"
        "    }\n"
        "\n"
        "    // UY column\n"
        "    if (act) {\n"
        "        for (uint y = t; y < NY; y += t_col) sm[base0 + swz16(y)] = uy_row[ulong(y) * ulong(p.nxh) + kx_idx];\n"
        "    } else {\n"
        "        for (uint y = t; y < NY; y += t_col) sm[base0 + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base0, NY, t, tw_y, false);\n"
        "    for (uint y = t; y < NY; y += t_col) {\n"
        "        float kyv = kw_k1d(y, NY, p.dy);\n"
        "        float kmag = sqrt(kxv * kxv + kyv * kyv);\n"
        "        float arg = 0.5f * p.c_ref * kmag * p.dt;\n"
        "        float kap = (arg > 1e-6f) ? (sin(arg) / arg) : 1.0f;\n"
        "        float phy = 0.5f * kyv * p.dy;\n"
        "        float2 op = float2(kyv * kap * sin(phy), kyv * kap * cos(phy)) * inv_ny;\n"
        "        float2 v = cmul(sm[base0 + swz16(y)], op);\n"
        "        sm[base0 + swz16(y)] = v;\n"
        "        if (do_frac) {\n"
        "            float kpow = (kmag > 0.0f) ? pow(kmag, p.alpha_power - 2.0f) : 0.0f;\n"
        "            sm[base1 + swz16(y)] += v * kpow;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base0, NY, t, tw_y, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < NY; y += t_col) duy_row[ulong(y) * ulong(p.nxh) + kx_idx] = sm[base0 + swz16(y)];\n"
        "    }\n"
        "    if (do_frac) {\n"
        "        fft_c2c_sm(sm, base1, NY, t, tw_y, true);\n"
        "        if (act) {\n"
        "            for (uint y = t; y < NY; y += t_col) dabs_row[ulong(y) * ulong(p.nxh) + kx_idx] = sm[base1 + swz16(y)];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2D Fused C2R(DUX, DUY[, DABS]) + rho update + optional EOS + R2C(p)\n"
        "kernel void kw_2d_row_rho_p_step(\n"
        "    device const float2 *dux_row [[buffer(0)]],\n"
        "    device const float2 *duy_row [[buffer(1)]],\n"
        "    device const float2 *dabs_row [[buffer(2)]],\n"
        "    device float *rho_buf [[buffer(3)]],\n"
        "    device float *pcur [[buffer(4)]],\n"
        "    device float *p_max [[buffer(5)]],\n"
        "    device float *dabs_real [[buffer(6)]],\n"
        "    device const float *c0 [[buffer(7)]],\n"
        "    device const float *rho0 [[buffer(8)]],\n"
        "    device const float *bon_a [[buffer(9)]],\n"
        "    device const float *pml_buf [[buffer(10)]],\n"
        "    device float2 *p_row_out [[buffer(11)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(12)]],\n"
        "    device const float2 *tw_half_all [[buffer(13)]],\n"
        "    device AcStat *st [[buffer(14)]],\n"
        "    constant AcKwP &p [[buffer(15)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint R = p.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint y = tgid * R + rl;\n"
        "    bool act = (y < p.ny);\n"
        "    uint M = p.m_x, base0 = rl * M, base1 = (R + rl) * M;\n"
        "    uint N = p.nx * p.ny;\n"
        "    bool do_abs = (p.alpha_coeff > 0.0f);\n"
        "    bool do_frac = (do_abs && fabs(p.alpha_power - 2.0f) > 1e-6f);\n"
        "    float inv_nx = 1.0f / float(p.nx);\n"
        "\n"
        "    // C2R(dux) into sm[base0]\n"
        "    kw_c2r_unpack_row(sm, base0, M, t, t_row, tw_c2c_all + p.tw_x_c2c,\n"
        "                      tw_half_all + p.tw_x_half,\n"
        "                      dux_row + ulong(y) * ulong(p.nxh), act);\n"
        "    // C2R(duy) into sm[base1]\n"
        "    kw_c2r_unpack_row(sm, base1, M, t, t_row, tw_c2c_all + p.tw_x_c2c,\n"
        "                      tw_half_all + p.tw_x_half,\n"
        "                      duy_row + ulong(y) * ulong(p.nxh), act);\n"
        "\n"
        "    device float *rx = rho_buf + ulong(y) * ulong(p.nx);\n"
        "    device float *ry = rho_buf + ulong(N) + ulong(y) * ulong(p.nx);\n"
        "    device const float *r0 = rho0 + ulong(y) * ulong(p.nx);\n"
        "    device const float *c0r = c0 + ulong(y) * ulong(p.nx);\n"
        "    device const float *pml_rx = pml_buf;\n"
        "    float pml_ry = pml_buf[2u * p.nx + min(y, p.ny - 1u)];\n"
        "    bool has_ba = ((p.mask & 2u) != 0u);\n"
        "    bool has_src = (p.n_sources > 0u);\n"
        "    bool bad = false;\n"
        "\n"
        "    if (act) {\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float2 duxv = sm[base0 + swz16(j)] * inv_nx;\n"
        "            float2 duyv = sm[base1 + swz16(j)] * inv_nx;\n"
        "            uint x0 = 2u * j, x1 = x0 + 1u;\n"
        "            float rx0 = rx[x0], ry0 = ry[x0], rx1 = rx[x1], ry1 = ry[x1];\n"
        "            float re0 = r0[x0], re1 = r0[x1];\n"
        "            if (has_ba) {\n"
        "                ulong g0 = ulong(y) * ulong(p.nx) + x0;\n"
        "                if (bon_a[g0] > 0.0f) re0 += 2.0f * (rx0 + ry0);\n"
        "                if (bon_a[g0 + 1u] > 0.0f) re1 += 2.0f * (rx1 + ry1);\n"
        "            }\n"
        "            float px0 = pml_rx[x0], px1 = pml_rx[x1];\n"
        "            float nrx0 = px0 * (px0 * rx0 - p.dt * re0 * duxv.x);\n"
        "            float nrx1 = px1 * (px1 * rx1 - p.dt * re1 * duxv.y);\n"
        "            float nry0 = pml_ry * (pml_ry * ry0 - p.dt * re0 * duyv.x);\n"
        "            float nry1 = pml_ry * (pml_ry * ry1 - p.dt * re1 * duyv.y);\n"
        "            if (!isfinite(nrx0) || !isfinite(nrx1) || !isfinite(nry0) || !isfinite(nry1)) bad = true;\n"
        "            rx[x0] = nrx0; rx[x1] = nrx1;\n"
        "            ry[x0] = nry0; ry[x1] = nry1;\n"
        "            if (do_abs && !do_frac) {\n"
        "                float2 ds = duxv + duyv;\n"
        "                if (has_src) {\n"
        "                    dabs_real[ulong(y) * ulong(p.nx) + x0] = ds.x;\n"
        "                    dabs_real[ulong(y) * ulong(p.nx) + x1] = ds.y;\n"
        "                } else {\n"
        "                    sm[base1 + swz16(j)] = ds;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (do_frac) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        kw_c2r_unpack_row(sm, base1, M, t, t_row, tw_c2c_all + p.tw_x_c2c,\n"
        "                          tw_half_all + p.tw_x_half,\n"
        "                          dabs_row + ulong(y) * ulong(p.nxh), act);\n"
        "        if (act) {\n"
        "            for (uint j = t; j < M; j += t_row) {\n"
        "                float2 da = sm[base1 + swz16(j)] * inv_nx;\n"
        "                if (has_src) {\n"
        "                    dabs_real[ulong(y) * ulong(p.nx) + 2u * j] = da.x;\n"
        "                    dabs_real[ulong(y) * ulong(p.nx) + 2u * j + 1u] = da.y;\n"
        "                } else {\n"
        "                    sm[base1 + swz16(j)] = da;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (!has_src && act) {\n"
        "        ulong b_off = ulong(p.cur_b) * ulong(N) + ulong(y) * ulong(p.nx);\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            uint x0 = 2u * j, x1 = x0 + 1u;\n"
        "            float rt0 = rx[x0] + ry[x0], rt1 = rx[x1] + ry[x1];\n"
        "            float cv0 = c0r[x0], cv1 = c0r[x1];\n"
        "            float eos0 = rt0, eos1 = rt1;\n"
        "            if (has_ba) {\n"
        "                ulong g0 = ulong(y) * ulong(p.nx) + x0;\n"
        "                if (bon_a[g0] > 0.0f) eos0 += 0.5f * bon_a[g0] * ((rt0 * rt0) / r0[x0]);\n"
        "                if (bon_a[g0 + 1u] > 0.0f) eos1 += 0.5f * bon_a[g0 + 1u] * ((rt1 * rt1) / r0[x1]);\n"
        "            }\n"
        "            float pv0 = (cv0 * cv0) * eos0;\n"
        "            float pv1 = (cv1 * cv1) * eos1;\n"
        "            if (do_abs) {\n"
        "                float2 da = sm[base1 + swz16(j)];\n"
        "                pv0 -= 2.0f * p.alpha_coeff * pow(cv0, p.alpha_power + 1.0f) * r0[x0] * da.x;\n"
        "                pv1 -= 2.0f * p.alpha_coeff * pow(cv1, p.alpha_power + 1.0f) * r0[x1] * da.y;\n"
        "            }\n"
        "            if (!isfinite(pv0) || !isfinite(pv1)) bad = true;\n"
        "            pcur[ulong(y) * ulong(p.nx) + x0] = pv0;\n"
        "            pcur[ulong(y) * ulong(p.nx) + x1] = pv1;\n"
        "            if ((p.mask & 4u) != 0u) {\n"
        "                float ap0 = fabs(pv0), ap1 = fabs(pv1);\n"
        "                if (isfinite(ap0) && ap0 > p_max[b_off + x0]) p_max[b_off + x0] = ap0;\n"
        "                if (isfinite(ap1) && ap1 > p_max[b_off + x1]) p_max[b_off + x1] = ap1;\n"
        "            }\n"
        "            sm[base0 + swz16(j)] = float2(pv0, pv1);\n"
        "        }\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    if (!has_src && p.do_r2c_next != 0u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        kw_r2c_pack_row(sm, base0, M, t, t_row, tw_c2c_all + p.tw_x_c2c,\n"
        "                        tw_half_all + p.tw_x_half,\n"
        "                        p_row_out + ulong(y) * ulong(p.nxh), act);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void kw_inject_src(\n"
        "    device const uint *src_idx [[buffer(0)]],\n"
        "    device const float *src_sig [[buffer(1)]],\n"
        "    device const float *c0 [[buffer(2)]],\n"
        "    device float *rho_buf [[buffer(3)]],\n"
        "    device AcStat *st [[buffer(4)]],\n"
        "    constant AcKwP &p [[buffer(5)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    if (tid != 0u || ac_has_err(st)) return;\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    uint nd = (p.nz > 1u) ? 3u : 2u;\n"
        "    float inv_nd = 1.0f / float(nd);\n"
        "    ulong b_off = ulong(p.cur_b) * ulong(p.n_sources) * ulong(p.n_steps);\n"
        "    for (uint s = 0u; s < p.n_sources; s++) {\n"
        "        uint idx = src_idx[s];\n"
        "        float sv = src_sig[b_off + ulong(s) * ulong(p.n_steps) + p.cur_step];\n"
        "        if (!isfinite(sv)) { ac_set_flag(st, AC_ST_NONFINITE); return; }\n"
        "        float cv = c0[idx];\n"
        "        float drho = ((sv / cv) / cv) * inv_nd;\n"
        "        rho_buf[idx] += drho;\n"
        "        rho_buf[N + idx] += drho;\n"
        "        if (nd == 3u) rho_buf[2u * N + idx] += drho;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void kw_eos_finalize(\n"
        "    device const float *rho_buf [[buffer(0)]],\n"
        "    device const float *c0 [[buffer(1)]],\n"
        "    device const float *rho0 [[buffer(2)]],\n"
        "    device const float *bon_a [[buffer(3)]],\n"
        "    device const float *dabs_real [[buffer(4)]],\n"
        "    device float *pcur [[buffer(5)]],\n"
        "    device float *p_max [[buffer(6)]],\n"
        "    device AcStat *st [[buffer(7)]],\n"
        "    constant AcKwP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    uint nd = (p.nz > 1u) ? 3u : 2u;\n"
        "    bool has_ba = ((p.mask & 2u) != 0u);\n"
        "    bool do_abs = (p.alpha_coeff > 0.0f);\n"
        "    ulong b_off = ulong(p.cur_b) * ulong(N);\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < N; i += gs) {\n"
        "        float rt = rho_buf[i] + rho_buf[N + i] + (nd == 3u ? rho_buf[2u * N + i] : 0.0f);\n"
        "        float cv = c0[i];\n"
        "        float eos = rt;\n"
        "        if (has_ba && bon_a[i] > 0.0f) eos += 0.5f * bon_a[i] * ((rt * rt) / rho0[i]);\n"
        "        float pv = (cv * cv) * eos;\n"
        "        if (do_abs) {\n"
        "            pv -= 2.0f * p.alpha_coeff * pow(cv, p.alpha_power + 1.0f) * rho0[i] * dabs_real[i];\n"
        "        }\n"
        "        if (!isfinite(pv)) { bad = true; continue; }\n"
        "        pcur[i] = pv;\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            float ap = fabs(pv);\n"
        "            if (ap > p_max[b_off + i]) p_max[b_off + i] = ap;\n"
        "        }\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "}\n"
        "\n"
        "kernel void kw_record_sensors(\n"
        "    device const float *pcur [[buffer(0)]],\n"
        "    device const uint *sen_idx [[buffer(1)]],\n"
        "    device float *sen_out [[buffer(2)]],\n"
        "    device AcStat *st [[buffer(3)]],\n"
        "    constant AcKwP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= p.n_sensors || ac_has_err(st)) return;\n"
        "    ulong b_off = ulong(p.cur_b) * ulong(p.n_sensors) * ulong(p.n_steps);\n"
        "    sen_out[b_off + ulong(gid) * ulong(p.n_steps) + p.cur_step] = pcur[sen_idx[gid]];\n"
        "}\n"
        "\n"
        "kernel void kw_copy_pout(\n"
        "    device const float *pcur [[buffer(0)]],\n"
        "    device float *p_out [[buffer(1)]],\n"
        "    device AcStat *st [[buffer(2)]],\n"
        "    constant AcKwP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    ulong b_off = ulong(p.cur_b) * ulong(N);\n"
        "    for (uint i = gid; i < N; i += gs) p_out[b_off + i] = pcur[i];\n"
        "}\n"
        "\n"
        "// 3D Column FFT along Y (forward/inverse in-place)\n"
        "kernel void kw_3d_fft_y(\n"
        "    device float2 *buf [[buffer(0)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(1)]],\n"
        "    device AcStat *st [[buffer(2)]],\n"
        "    constant AcKwP &p [[buffer(3)]],\n"
        "    constant uint &inv_flag [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 tptg [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint T = tptg.x;\n"
        "    uint z = tgid.y, kx_idx = tgid.x;\n"
        "    if (z >= p.nz || kx_idx >= p.nxh) return;\n"
        "    uint NY = p.ny;\n"
        "    ulong sl = ulong(z) * ulong(NY) * ulong(p.nxh) + kx_idx;\n"
        "    for (uint y = tid; y < NY; y += T) sm[swz16(y)] = buf[sl + ulong(y) * ulong(p.nxh)];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, NY, tid, tw_c2c_all + p.tw_y_c2c, inv_flag != 0u);\n"
        "    float sc = (inv_flag != 0u) ? (1.0f / float(NY)) : 1.0f;\n"
        "    for (uint y = tid; y < NY; y += T) buf[sl + ulong(y) * ulong(p.nxh)] = sm[swz16(y)] * sc;\n"
        "}\n"
        "\n"
        "// 3D Pencil FFT along Z (forward/inverse in-place)\n"
        "kernel void kw_3d_fft_z(\n"
        "    device float2 *buf [[buffer(0)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(1)]],\n"
        "    device AcStat *st [[buffer(2)]],\n"
        "    constant AcKwP &p [[buffer(3)]],\n"
        "    constant uint &inv_flag [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 tptg [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint T = tptg.x;\n"
        "    uint y = tgid.y, kx_idx = tgid.x;\n"
        "    if (y >= p.ny || kx_idx >= p.nxh) return;\n"
        "    uint NZ = p.nz;\n"
        "    ulong stride = ulong(p.ny) * ulong(p.nxh);\n"
        "    ulong base = ulong(y) * ulong(p.nxh) + kx_idx;\n"
        "    for (uint z = tid; z < NZ; z += T) sm[swz16(z)] = buf[ulong(z) * stride + base];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, NZ, tid, tw_c2c_all + p.tw_z_c2c, inv_flag != 0u);\n"
        "    float sc = (inv_flag != 0u) ? (1.0f / float(NZ)) : 1.0f;\n"
        "    for (uint z = tid; z < NZ; z += T) buf[ulong(z) * stride + base] = sm[swz16(z)] * sc;\n"
        "}\n"
        "\n"
        "// 3D Spectral derivative multiply: out = D_{ax}^{sgn} * in (optionally accum |k|^(y-2))\n"
        "kernel void kw_3d_spec_op(\n"
        "    device const float2 *in [[buffer(0)]],\n"
        "    device float2 *out [[buffer(1)]],\n"
        "    device float2 *dabs_spec [[buffer(2)]],\n"
        "    device AcStat *st [[buffer(3)]],\n"
        "    constant AcKwP &p [[buffer(4)]],\n"
        "    constant uint &ax_mode [[buffer(5)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (ac_has_err(st) || gid.x >= p.nxh || gid.y >= p.ny || gid.z >= p.nz) return;\n"
        "    uint ax = ax_mode & 3u;\n"
        "    bool is_minus = ((ax_mode & 4u) != 0u);\n"
        "    bool accum_abs = ((ax_mode & 8u) != 0u);\n"
        "    float kxv = (AC_TWO_PI * float(gid.x)) / (float(p.nx) * p.dx);\n"
        "    float kyv = kw_k1d(gid.y, p.ny, p.dy);\n"
        "    float kzv = kw_k1d(gid.z, p.nz, p.dz);\n"
        "    float kmag = sqrt(kxv * kxv + kyv * kyv + kzv * kzv);\n"
        "    float arg = 0.5f * p.c_ref * kmag * p.dt;\n"
        "    float kap = (arg > 1e-6f) ? (sin(arg) / arg) : 1.0f;\n"
        "    float kj = (ax == 0u) ? kxv : (ax == 1u ? kyv : kzv);\n"
        "    float h = (ax == 0u) ? p.dx : (ax == 1u ? p.dy : p.dz);\n"
        "    float ph = 0.5f * kj * h;\n"
        "    float s = sin(ph), c = cos(ph);\n"
        "    float2 op = is_minus ? float2(kj * kap * s, kj * kap * c)\n"
        "                         : float2(-kj * kap * s, kj * kap * c);\n"
        "    ulong idx = (ulong(gid.z) * ulong(p.ny) + gid.y) * ulong(p.nxh) + gid.x;\n"
        "    float2 v = cmul(in[idx], op);\n"
        "    out[idx] = v;\n"
        "    if (accum_abs) {\n"
        "        float kpow = (kmag > 0.0f) ? pow(kmag, p.alpha_power - 2.0f) : 0.0f;\n"
        "        if (ax == 0u) dabs_spec[idx] = v * kpow;\n"
        "        else dabs_spec[idx] += v * kpow;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 3D Row C2R -> real buffer\n"
        "kernel void kw_row_c2r(\n"
        "    device const float2 *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device AcStat *st [[buffer(4)]],\n"
        "    constant AcKwP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint total_rows = p.nz * p.ny;\n"
        "    uint R = p.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid * R + rl;\n"
        "    uint M = p.m_x, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    kw_c2r_unpack_row(sm, base, M, t, t_row, tw_c2c_all + p.tw_x_c2c,\n"
        "                      tw_half_all + p.tw_x_half,\n"
        "                      in + ulong(row_id) * ulong(p.nxh), act);\n"
        "    if (act) {\n"
        "        float inv_nx = 1.0f / float(p.nx);\n"
        "        device float *xo = out + ulong(row_id) * ulong(p.nx);\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float2 v = sm[base + swz16(j)] * inv_nx;\n"
        "            xo[2u * j] = v.x; xo[2u * j + 1u] = v.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 3D Real-space velocity or split-density update for axis ax\n"
        "kernel void kw_3d_upd_field(\n"
        "    device float *field [[buffer(0)]],\n"
        "    device const float *deriv [[buffer(1)]],\n"
        "    device const float *rho_prev [[buffer(2)]],\n"
        "    device float *dabs_real [[buffer(3)]],\n"
        "    device const float *rho0 [[buffer(4)]],\n"
        "    device const float *bon_a [[buffer(5)]],\n"
        "    device const float *pml_buf [[buffer(6)]],\n"
        "    device AcStat *st [[buffer(7)]],\n"
        "    constant AcKwP &p [[buffer(8)]],\n"
        "    constant uint &ax_kind [[buffer(9)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (ac_has_err(st) || gid.x >= p.nx || gid.y >= p.ny || gid.z >= p.nz) return;\n"
        "    uint ax = ax_kind & 3u;\n"
        "    bool is_rho = ((ax_kind & 4u) != 0u);\n"
        "    bool accum_du = ((ax_kind & 8u) != 0u);\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    uint idx = (gid.z * p.ny + gid.y) * p.nx + gid.x;\n"
        "    uint pml_base = (ax == 0u) ? 0u : (ax == 1u ? 2u * p.nx : 2u * (p.nx + p.ny));\n"
        "    uint coord = (ax == 0u) ? gid.x : (ax == 1u ? gid.y : gid.z);\n"
        "    uint n_ax = (ax == 0u) ? p.nx : (ax == 1u ? p.ny : p.nz);\n"
        "    float pml = pml_buf[pml_base + (is_rho ? 0u : n_ax) + coord];\n"
        "    float dval = deriv[idx];\n"
        "    ulong f_off = ulong(ax) * ulong(N) + idx;\n"
        "    float cur = field[f_off];\n"
        "    float nxt;\n"
        "    if (!is_rho) {\n"
        "        nxt = pml * (pml * cur - (p.dt * dval) / rho0[idx]);\n"
        "    } else {\n"
        "        if (accum_du) {\n"
        "            if (ax == 0u) dabs_real[idx] = dval;\n"
        "            else dabs_real[idx] += dval;\n"
        "        }\n"
        "        float re = rho0[idx];\n"
        "        if ((p.mask & 2u) != 0u && bon_a[idx] > 0.0f) re += 2.0f * rho_prev[idx];\n"
        "        nxt = pml * (pml * cur - p.dt * re * dval);\n"
        "    }\n"
        "    if (!isfinite(nxt)) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    field[f_off] = nxt;\n"
        "}\n"
        "\n"
        "kernel void kw_3d_sum_rho(\n"
        "    device const float *rho_buf [[buffer(0)]],\n"
        "    device float *rho_prev [[buffer(1)]],\n"
        "    device AcStat *st [[buffer(2)]],\n"
        "    constant AcKwP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    for (uint i = gid; i < N; i += gs) {\n"
        "        rho_prev[i] = rho_buf[i] + rho_buf[N + i] + rho_buf[2u * N + i];\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 2 (Ultrasound DAS+CF+Hilbert) & Pillar 3 (Room RIR)
// ---------------------------------------------------------------------------

static NSString *ac_msl_part3(void)
{
    static const char s[] =
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 2: Medical Ultrasound DAS + Coherence-Factor + Hilbert B-Mode\n"
        "// -------------------------------------------------------------------\n"
        "kernel void bf_validate(\n"
        "    device const float *elem_x [[buffer(0)]],\n"
        "    device const float *elem_z [[buffer(1)]],\n"
        "    device const float *grid_x [[buffer(2)]],\n"
        "    device const float *grid_z [[buffer(3)]],\n"
        "    device const float *rf_data [[buffer(4)]],\n"
        "    device AcStat *st [[buffer(5)]],\n"
        "    constant AcBfP &p [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < p.M; i += gs) {\n"
        "        if (!isfinite(elem_x[i]) || !isfinite(elem_z[i])) bad = true;\n"
        "    }\n"
        "    for (uint i = gid; i < p.nx; i += gs) if (!isfinite(grid_x[i])) bad = true;\n"
        "    for (uint i = gid; i < p.nz; i += gs) if (!isfinite(grid_z[i])) bad = true;\n"
        "    ulong rf0 = ulong(p.b0) * ulong(p.M) * ulong(p.S);\n"
        "    ulong rf_n = ulong(p.b1 - p.b0) * ulong(p.M) * ulong(p.S);\n"
        "    for (ulong i = gid; i < rf_n; i += gs) {\n"
        "        if (!isfinite(rf_data[rf0 + i])) bad = true;\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    if (gid == 0u) {\n"
        "        atomic_store_explicit(&st->max_iters, p.M, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[1], p.nx, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[2], p.nz, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[3], p.M, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float bf_interp_gpu(device const float *sig, uint S, float s_idx, uint mode) {\n"
        "    int i0 = int(floor(s_idx));\n"
        "    if (i0 < 0 || uint(i0) >= S - 1u) {\n"
        "        if (i0 == int(S - 1u) && s_idx <= float(S - 1u)) return sig[S - 1u];\n"
        "        return 0.0f;\n"
        "    }\n"
        "    float a = s_idx - float(i0);\n"
        "    float y1 = sig[i0], y2 = sig[i0 + 1];\n"
        "    if (mode == 0u) return fma(a, y2 - y1, y1);\n"
        "    float y0 = sig[i0 > 0 ? i0 - 1 : 0];\n"
        "    float y3 = sig[uint(i0 + 2) < S ? i0 + 2 : int(S - 1u)];\n"
        "    float c0 = y1;\n"
        "    float c1 = 0.5f * (y2 - y0);\n"
        "    float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;\n"
        "    float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);\n"
        "    return fma(fma(fma(c3, a, c2), a, c1), a, c0);\n"
        "}\n"
        "\n"
        "// One threadgroup per scanline (b, ix): fused DAS + 1-pass safe CF + TG-SRAM Hilbert FFT\n"
        "kernel void bf_scanline_fused(\n"
        "    device const float *rf_data [[buffer(0)]],\n"
        "    device const float *elem_x [[buffer(1)]],\n"
        "    device const float *elem_z [[buffer(2)]],\n"
        "    device const float *grid_x [[buffer(3)]],\n"
        "    device const float *grid_z [[buffer(4)]],\n"
        "    device float *rf_out [[buffer(5)]],\n"
        "    device float *env_out [[buffer(6)]],\n"
        "    device float *bmode_out [[buffer(7)]],\n"
        "    device float *cf_out [[buffer(8)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(9)]],\n"
        "    device AcStat *st [[buffer(10)]],\n"
        "    constant AcBfP &p [[buffer(11)]],\n"
        "    threadgroup float2 *sm_h [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint nb = p.b1 - p.b0;\n"
        "    uint b_rel = tgid / p.nx;\n"
        "    if (b_rel >= nb) return;\n"
        "    uint b = p.b0 + b_rel;\n"
        "    uint ix = tgid - b_rel * p.nx;\n"
        "    float xp = grid_x[ix];\n"
        "    uint M = p.M, S = p.S, nz = p.nz;\n"
        "    float s_max = float(S - 1u);\n"
        "    bool do_env = ((p.mask & 1u) != 0u);\n"
        "    bool do_bm = ((p.mask & 2u) != 0u);\n"
        "    bool do_cf_out = ((p.mask & 4u) != 0u);\n"
        "    bool do_hilb = (do_env || do_bm);\n"
        "\n"
        "    // Cache elem_x, elem_z in sm_elem only when nfft <= 2048 (fits inside 32 KiB TG SRAM)\n"
        "    bool cache_el = (!do_hilb || p.nfft <= 2048u);\n"
        "    threadgroup float *sm_dx = cache_el ? (threadgroup float *)(sm_h + (do_hilb ? p.nfft : 0u)) : nullptr;\n"
        "    threadgroup float *sm_ez = cache_el ? (sm_dx + M) : nullptr;\n"
        "    if (cache_el) {\n"
        "        for (uint m = tid; m < M; m += T) {\n"
        "            sm_dx[m] = xp - elem_x[m];\n"
        "            sm_ez[m] = elem_z[m];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    ulong rf_b_off = ulong(b) * ulong(M) * ulong(S);\n"
        "    ulong out_off = (ulong(b) * ulong(p.nx) + ix) * ulong(nz);\n"
        "    bool bad = false;\n"
        "    float local_cf = 0.0f;\n"
        "\n"
        "    for (uint iz = tid; iz < nz; iz += T) {\n"
        "        float zp = grid_z[iz];\n"
        "        float d_tx;\n"
        "        if (p.tx_mode == 0u) {\n"
        "            d_tx = xp * p.sin_tx + zp * p.cos_tx;\n"
        "        } else {\n"
        "            float tdx = xp - p.tx_x, tdz = zp - p.tx_z;\n"
        "            float atx = fabs(tdx), atz = fabs(tdz);\n"
        "            float mxt = atx > atz ? atx : atz;\n"
        "            d_tx = (mxt > 1e-18f && mxt < 1e18f)\n"
        "                       ? ac_sqrt_exact(fma(tdx, tdx, tdz * tdz))\n"
        "                       : ac_hypot_safe(tdx, tdz);\n"
        "        }\n"
        "        float half_ap = (p.f_number > 0.0f) ? ((0.5f * fabs(zp)) / p.f_number) : 0.0f;\n"
        "        float sum_w = 0.0f, sum_wv = 0.0f;\n"
        "        float y_max = 0.0f, q_sum = 0.0f, q_sq = 0.0f;\n"
        "        uint m_act = 0u;\n"
        "\n"
        "        for (uint m = 0u; m < M; m++) {\n"
        "            float dxm = cache_el ? sm_dx[m] : (xp - elem_x[m]);\n"
        "            float w = 1.0f;\n"
        "            if (p.f_number > 0.0f) {\n"
        "                if (half_ap <= 0.0f) {\n"
        "                    if (dxm != 0.0f) continue;\n"
        "                } else {\n"
        "                    float adx_m = fabs(dxm);\n"
        "                    if (adx_m >= half_ap) continue;\n"
        "                    float u = adx_m / half_ap;\n"
        "                    float ch = cos(0.5f * AC_PI * u);\n"
        "                    w = ch * ch;\n"
        "                }\n"
        "            }\n"
        "            float dzm = zp - (cache_el ? sm_ez[m] : elem_z[m]);\n"
        "            float adx = fabs(dxm), adz = fabs(dzm);\n"
        "            float mx_d = adx > adz ? adx : adz;\n"
        "            float d_rx = (mx_d > 1e-18f && mx_d < 1e18f)\n"
        "                             ? ac_sqrt_exact(fma(dxm, dxm, dzm * dzm))\n"
        "                             : ac_hypot_safe(dxm, dzm);\n"
        "            float s_idx = fma(d_tx + d_rx, p.fs_over_c, -p.t0_samp);\n"
        "            if (!isfinite(s_idx)) { bad = true; break; }\n"
        "            if (s_idx < 0.0f || s_idx > s_max) continue;\n"
        "            float val = bf_interp_gpu(rf_data + rf_b_off + ulong(m) * ulong(S), S, s_idx, p.interp_mode);\n"
        "            if (!isfinite(val)) { bad = true; break; }\n"
        "            sum_w += w;\n"
        "            sum_wv = fma(w, val, sum_wv);\n"
        "            m_act++;\n"
        "            float av = fabs(val);\n"
        "            if (av > 0.0f) {\n"
        "                if (y_max == 0.0f) {\n"
        "                    y_max = av;\n"
        "                    q_sum = val / av;\n"
        "                    q_sq = 1.0f;\n"
        "                } else if (av > y_max) {\n"
        "                    float r = y_max / av;\n"
        "                    q_sum = fma(q_sum, r, val / av);\n"
        "                    q_sq = fma(q_sq, r * r, 1.0f);\n"
        "                    y_max = av;\n"
        "                } else {\n"
        "                    float q = val / y_max;\n"
        "                    q_sum += q;\n"
        "                    q_sq = fma(q, q, q_sq);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float rf_das = (sum_w > 0.0f) ? (sum_wv / sum_w) : 0.0f;\n"
        "        float cf = 0.0f;\n"
        "        if (m_act > 0u && y_max > 0.0f) {\n"
        "            cf = (q_sum * q_sum) / (float(m_act) * q_sq);\n"
        "            if (!isfinite(cf)) bad = true;\n"
        "            else cf = clamp(cf, 0.0f, 1.0f);\n"
        "        }\n"
        "        float rf_val = (p.use_cf != 0u) ? (cf * rf_das) : rf_das;\n"
        "        if (!isfinite(rf_val)) bad = true;\n"
        "        rf_out[out_off + iz] = rf_val;\n"
        "        if (do_cf_out) cf_out[out_off + iz] = cf;\n"
        "        if (p.want_stats != 0u && !do_cf_out) local_cf += cf;\n"
        "        if (do_hilb) {\n"
        "            if (nz == 1u) {\n"
        "                float ev = fabs(rf_val);\n"
        "                if (do_env) env_out[out_off] = ev;\n"
        "                if (do_bm) {\n"
        "                    float ratio = ev / p.ref_amp;\n"
        "                    float db = (ratio > 0.0f) ? (20.0f * log10(ratio)) : p.db_floor;\n"
        "                    if (!isfinite(db)) { bad = true; }\n"
        "                    else bmode_out[out_off] = (db < p.db_floor) ? p.db_floor : db;\n"
        "                }\n"
        "            } else {\n"
        "                sm_h[swz16(iz)] = float2(rf_val, 0.0f);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (p.want_stats != 0u && !do_cf_out) {\n"
        "        float sg_cf = simd_sum(local_cf);\n"
        "        if (simd_is_first() && sg_cf != 0.0f) ac_atomic_add_f32(&st->aux_u0, sg_cf);\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "\n"
        "    if (do_hilb && nz >= 2u) {\n"
        "        uint nfft = p.nfft;\n"
        "        for (uint k = nz + tid; k < nfft; k += T) sm_h[swz16(k)] = float2(0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        device const float2 *tw = tw_c2c_all + p.tw_c2c_off;\n"
        "        fft_c2c_sm(sm_h, 0u, nfft, tid, tw, false);\n"
        "        uint hn = nfft >> 1u;\n"
        "        for (uint k = tid; k < nfft; k += T) {\n"
        "            if (k > 0u && k < hn) sm_h[swz16(k)] *= 2.0f;\n"
        "            else if (k > hn) sm_h[swz16(k)] = float2(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm_h, 0u, nfft, tid, tw, true);\n"
        "        float inv_n = 1.0f / float(nfft);\n"
        "        bool hbad = false;\n"
        "        for (uint iz = tid; iz < nz; iz += T) {\n"
        "            float2 z = sm_h[swz16(iz)] * inv_n;\n"
        "            float ev = ac_hypot_safe(z.x, z.y);\n"
        "            if (!isfinite(ev)) { hbad = true; continue; }\n"
        "            if (do_env) env_out[out_off + iz] = ev;\n"
        "            if (do_bm) {\n"
        "                float ratio = ev / p.ref_amp;\n"
        "                float db = (ratio > 0.0f) ? (20.0f * log10(ratio)) : p.db_floor;\n"
        "                if (!isfinite(db)) { hbad = true; continue; }\n"
        "                bmode_out[out_off + iz] = (db < p.db_floor) ? p.db_floor : db;\n"
        "            }\n"
        "        }\n"
        "        if (hbad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 3: 3D ISM + Bit-Identical Philox Room RIR & df2 Schroeder EDC\n"
        "// -------------------------------------------------------------------\n"
        "kernel void rir_validate_and_imgs(\n"
        "    device const float *mic_pos [[buffer(0)]],\n"
        "    device float4 *imgs [[buffer(1)]],\n"
        "    device AcStat *st [[buffer(2)]],\n"
        "    constant AcRirP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup atomic_uint tg_nf, tg_rng, tg_cnt;\n"
        "    if (tid == 0u) {\n"
        "        atomic_store_explicit(&tg_nf, 0u, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_rng, 0u, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint m = p.m0 + tid; m < p.m1; m += 256u) {\n"
        "        for (uint a = 0u; a < 3u; a++) {\n"
        "            float v = mic_pos[3u * m + a];\n"
        "            if (!isfinite(v)) nf = true;\n"
        "            else if (v < 0.0f || v > p.room[a]) rng = true;\n"
        "        }\n"
        "    }\n"
        "    if (nf) atomic_fetch_or_explicit(&tg_nf, 1u, memory_order_relaxed);\n"
        "    if (rng) atomic_fetch_or_explicit(&tg_rng, 1u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_nf, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (atomic_load_explicit(&tg_rng, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) ac_set_flag(st, AC_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    int K = int(p.ism_order);\n"
        "    uint span = uint(2 * K + 1);\n"
        "    uint tot_xy = span * span;\n"
        "    float bx0 = sqrt(1.0f - p.alpha[0]), bx1 = sqrt(1.0f - p.alpha[1]);\n"
        "    float by0 = sqrt(1.0f - p.alpha[2]), by1 = sqrt(1.0f - p.alpha[3]);\n"
        "    float bz0 = sqrt(1.0f - p.alpha[4]), bz1 = sqrt(1.0f - p.alpha[5]);\n"
        "    for (uint xy = tid; xy < tot_xy; xy += 256u) {\n"
        "        int ix = int(xy / span) - K;\n"
        "        int iy = int(xy % span) - K;\n"
        "        int ax = abs(ix), ay = abs(iy);\n"
        "        if (ax + ay > K) continue;\n"
        "        int rem_z = K - ax - ay;\n"
        "        float px = ((ix & 1) == 0) ? (float(ix) * p.room[0] + p.src[0])\n"
        "                                   : (float(ix + 1) * p.room[0] - p.src[0]);\n"
        "        float py = ((iy & 1) == 0) ? (float(iy) * p.room[1] + p.src[1])\n"
        "                                   : (float(iy + 1) * p.room[1] - p.src[1]);\n"
        "        int bx_lo = (ix >= 0) ? (ix / 2) : ((ax + 1) / 2);\n"
        "        int bx_hi = (ix >= 0) ? ((ix + 1) / 2) : (ax / 2);\n"
        "        int by_lo = (iy >= 0) ? (iy / 2) : ((ay + 1) / 2);\n"
        "        int by_hi = (iy >= 0) ? ((iy + 1) / 2) : (ay / 2);\n"
        "        float gxy = ipow_f32(bx0, bx_lo) * ipow_f32(bx1, bx_hi) *\n"
        "                    ipow_f32(by0, by_lo) * ipow_f32(by1, by_hi);\n"
        "        uint n_zcol = uint(2 * rem_z + 1);\n"
        "        uint dst = atomic_fetch_add_explicit(&tg_cnt, n_zcol, memory_order_relaxed);\n"
        "        for (int iz = -rem_z; iz <= rem_z; iz++) {\n"
        "            int az = abs(iz);\n"
        "            float pz = ((iz & 1) == 0) ? (float(iz) * p.room[2] + p.src[2])\n"
        "                                       : (float(iz + 1) * p.room[2] - p.src[2]);\n"
        "            int bz_lo = (iz >= 0) ? (iz / 2) : ((az + 1) / 2);\n"
        "            int bz_hi = (iz >= 0) ? ((iz + 1) / 2) : (az / 2);\n"
        "            float g = gxy * ipow_f32(bz0, bz_lo) * ipow_f32(bz1, bz_hi);\n"
        "            imgs[dst++] = float4(px, py, pz, g);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint cnt = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->max_iters, cnt, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[0], p.m1 - p.m0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[1], p.ism_order, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[2], p.T, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[3], cnt, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-atomic tile-pruned ISM + bit-identical Philox4x32-10 late tail\n"
        "kernel void rir_synth_tile(\n"
        "    device const float *mic_pos [[buffer(0)]],\n"
        "    device const float4 *imgs [[buffer(1)]],\n"
        "    device float *rir_out [[buffer(2)]],\n"
        "    device AcStat *st [[buffer(3)]],\n"
        "    constant AcRirP &p [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint m = p.m0 + tgid.y;\n"
        "    if (m >= p.m1) return;\n"
        "    uint t0 = tgid.x * 256u;\n"
        "    if (t0 >= p.T) return;\n"
        "    uint t_idx = t0 + tid;\n"
        "    float mx = mic_pos[3u * m + 0u];\n"
        "    float my = mic_pos[3u * m + 1u];\n"
        "    float mz = mic_pos[3u * m + 2u];\n"
        "    float fs_over_c = p.fs / p.c0;\n"
        "    float H_f = float(p.H);\n"
        "    float inv_H = 1.0f / H_f;\n"
        "    float tile_lo = float(t0) - H_f;\n"
        "    float tile_hi = float(min(t0 + 256u, p.T)) + H_f;\n"
        "\n"
        "    threadgroup float4 act_img[256];\n"
        "    threadgroup atomic_uint tg_cnt;\n"
        "    float acc = 0.0f;\n"
        "    bool bad_nf = false, bad_rng = false;\n"
        "\n"
        "    float bx = max(mx, p.room[0] - mx) + float(p.ism_order) * p.room[0];\n"
        "    float by = max(my, p.room[1] - my) + float(p.ism_order) * p.room[1];\n"
        "    float bz = max(mz, p.room[2] - mz) + float(p.ism_order) * p.room[2];\n"
        "    float max_tau_mic = ac_norm3_safe(bx, by, bz) * fs_over_c + H_f + 2.0f;\n"
        "\n"
        "    if (float(t0) <= max_tau_mic)\n"
        "    for (uint base = 0u; base < p.n_imgs; base += 256u) {\n"
        "        if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint ii = base + tid;\n"
        "        if (ii < p.n_imgs) {\n"
        "            float4 im = imgs[ii];\n"
        "            if (im.w != 0.0f) {\n"
        "                float ddx = im.x - mx, ddy = im.y - my, ddz = im.z - mz;\n"
        "                float d_hi = ac_norm3_safe(ddx, ddy, ddz);\n"
        "                if (!isfinite(d_hi)) { bad_nf = true; }\n"
        "                else if (d_hi < 1e-6f) { bad_rng = true; }\n"
        "                else {\n"
        "                    float tau_approx = d_hi * fs_over_c;\n"
        "                    if (tau_approx >= tile_lo - 1.0f && tau_approx <= tile_hi + 1.0f) {\n"
        "                        float2 d_df = float2(d_hi, 0.0f);\n"
        "                        if (d_hi > 1e-18f && d_hi < 1e18f) {\n"
        "                            float2 dx_df = df_two_sum(im.x, -mx);\n"
        "                            float2 dy_df = df_two_sum(im.y, -my);\n"
        "                            float2 dz_df = df_two_sum(im.z, -mz);\n"
        "                            float2 s2 = df_add(df_add(df_mul(dx_df, dx_df), df_mul(dy_df, dy_df)), df_mul(dz_df, dz_df));\n"
        "                            float2 dh2 = df_two_prod(d_hi, d_hi);\n"
        "                            float rem = (s2.x - dh2.x) + (s2.y - dh2.y);\n"
        "                            d_df = df_two_sum(d_hi, rem / (2.0f * d_hi));\n"
        "                        }\n"
        "                        float2 tau_df = df_mul(d_df, float2(p.fs_c_hi, p.fs_c_lo));\n"
        "                        float tau_val = tau_df.x + tau_df.y;\n"
        "                        if (tau_val >= tile_lo && tau_val <= tile_hi) {\n"
        "                            uint pos = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);\n"
        "                            float n0 = floor(tau_df.x);\n"
        "                            float f = (tau_df.x - n0) + tau_df.y;\n"
        "                            if (f < 0.0f) { n0 -= 1.0f; f += 1.0f; }\n"
        "                            if (f >= 1.0f) { n0 += 1.0f; f -= 1.0f; }\n"
        "                            act_img[pos] = float4(n0, f, (im.w * AC_INV_FOUR_PI) / d_df.x, -sin(AC_PI * f));\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint n_act = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
        "        if (t_idx < p.T) {\n"
        "            int ti = int(t_idx);\n"
        "            for (uint k = 0u; k < n_act; k++) {\n"
        "                float4 e = act_img[k];\n"
        "                int j = ti - int(e.x);\n"
        "                float u = float(j) - e.y;\n"
        "                float au = fabs(u);\n"
        "                if (au < H_f) {\n"
        "                    if (e.y < 1e-6f) {\n"
        "                        if (j == 0) acc += e.z;\n"
        "                    } else if (e.y > 1.0f - 1e-6f) {\n"
        "                        if (j == 1) acc += e.z;\n"
        "                    } else {\n"
        "                        float sn = ((j & 1) != 0) ? -e.w : e.w;\n"
        "                        float w_h = 0.5f * (1.0f + cos(AC_PI * u * inv_H));\n"
        "                        acc += e.z * w_h * (sn / (AC_PI * u));\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad_nf) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    if (bad_rng) ac_set_flag(st, AC_ST_RANGE);\n"
        "    if (t_idx < p.T) {\n"
        "        if (p.late_amp > 0.0f) {\n"
        "            float ts = float(t_idx) / p.fs;\n"
        "            if (ts > p.t_lo) {\n"
        "                float env = 1.0f;\n"
        "                float span = p.t_hi - p.t_lo;\n"
        "                if (ts < p.t_hi && span > 0.0f) {\n"
        "                    float x = (ts - p.t_lo) / span;\n"
        "                    env = 0.5f * (1.0f - cos(AC_PI * x));\n"
        "                }\n"
        "                float g_late = p.late_amp * env * exp(-p.late_decay * ts);\n"
        "                acc += g_late * philox_gauss_f32(m, t_idx, p.seed_lo, p.seed_hi);\n"
        "            }\n"
        "        }\n"
        "        if (!isfinite(acc)) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "        rir_out[ulong(m) * ulong(p.T) + t_idx] = acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline uint rir_bsearch_le(device const float *edc, uint lo, uint hi, float thr) {\n"
        "    while (lo < hi) {\n"
        "        uint mid = lo + ((hi - lo) >> 1u);\n"
        "        if (edc[mid] > thr) lo = mid + 1u;\n"
        "        else hi = mid;\n"
        "    }\n"
        "    return lo;\n"
        "}\n"
        "static inline float rir_fit_rt60_par(\n"
        "    device const float *edc, uint t0, uint T, float fs, float db_hi, float db_lo,\n"
        "    uint tid, threadgroup float2 *s0, threadgroup float2 *s1,\n"
        "    threadgroup float2 *s2, threadgroup float2 *s3) {\n"
        "    uint i_start = rir_bsearch_le(edc, t0, T, db_hi);\n"
        "    uint i_end = rir_bsearch_le(edc, i_start, T, db_lo);\n"
        "    if (i_end <= i_start + 1u) return 0.0f;\n"
        "    float inv_fs = 1.0f / fs;\n"
        "    float2 st_s = float2(0.0f), sy_s = float2(0.0f), stt_s = float2(0.0f), sty_s = float2(0.0f);\n"
        "    for (uint i = i_start + tid; i < i_end; i += 256u) {\n"
        "        float t = float(i - i_start) * inv_fs;\n"
        "        float y = edc[i];\n"
        "        st_s = df_add_f(st_s, t);\n"
        "        sy_s = df_add_f(sy_s, y);\n"
        "        stt_s = df_add_f(stt_s, t * t);\n"
        "        sty_s = df_add_f(sty_s, t * y);\n"
        "    }\n"
        "    s0[tid] = st_s; s1[tid] = sy_s; s2[tid] = stt_s; s3[tid] = sty_s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s0[tid] = df_add(s0[tid], s0[tid + off]);\n"
        "            s1[tid] = df_add(s1[tid], s1[tid + off]);\n"
        "            s2[tid] = df_add(s2[tid], s2[tid + off]);\n"
        "            s3[tid] = df_add(s3[tid], s3[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float n = float(i_end - i_start);\n"
        "    float stv = s0[0].x + s0[0].y, syv = s1[0].x + s1[0].y;\n"
        "    float sttv = s2[0].x + s2[0].y, styv = s3[0].x + s3[0].y;\n"
        "    float den = n * sttv - stv * stv;\n"
        "    if (den <= 1e-20f) return 0.0f;\n"
        "    float slope = (n * styv - stv * syv) / den;\n"
        "    if (!(slope < -1e-6f)) return 0.0f;\n"
        "    return -60.0f / slope;\n"
        "}\n"
        "\n"
        "// One threadgroup (256 threads) per microphone: exact df2 backward Schroeder EDC & metrics\n"
        "kernel void rir_schroeder_mic(\n"
        "    device const float *rir_out [[buffer(0)]],\n"
        "    device float *edc_out [[buffer(1)]],\n"
        "    device float *metrics_out [[buffer(2)]],\n"
        "    device AcStat *st [[buffer(3)]],\n"
        "    constant AcRirP &p [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint m = p.m0 + tgid;\n"
        "    if (m >= p.m1) return;\n"
        "    uint T = p.T;\n"
        "    device const float *rir = rir_out + ulong(m) * ulong(T);\n"
        "    bool write_edc = ((p.mask & 1u) != 0u);\n"
        "    bool write_met = ((p.mask & 2u) != 0u);\n"
        "    device float *edc = edc_out + ulong(write_edc ? m : tgid) * ulong(T);\n"
        "\n"
        "    threadgroup float s_pk[256];\n"
        "    threadgroup uint s_pi[256];\n"
        "    threadgroup float2 s_df[256];\n"
        "    // 1. Find h_max and earliest t_peak\n"
        "    float lpk = 0.0f; uint lpi = 0u;\n"
        "    for (uint t = tid; t < T; t += 256u) {\n"
        "        float av = fabs(rir[t]);\n"
        "        if (av > lpk || (av == lpk && av > 0.0f && t < lpi)) { lpk = av; lpi = t; }\n"
        "    }\n"
        "    s_pk[tid] = lpk; s_pi[tid] = lpi;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            float b = s_pk[tid + off]; uint bi = s_pi[tid + off];\n"
        "            if (b > s_pk[tid] || (b == s_pk[tid] && b > 0.0f && bi < s_pi[tid])) {\n"
        "                s_pk[tid] = b; s_pi[tid] = bi;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float h_max = s_pk[0];\n"
        "    uint t_peak = s_pi[0];\n"
        "    if (h_max == 0.0f) {\n"
        "        for (uint t = tid; t < T; t += 256u) edc[t] = -120.0f;\n"
        "        if (write_met && tid == 0u) {\n"
        "            device float *mo = metrics_out + ulong(m) * 4ul;\n"
        "            mo[0] = 0.0f; mo[1] = 0.0f; mo[2] = 0.0f; mo[3] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 2. Partition [0..T) into 256 contiguous chunks; each thread computes chunk df2 energy sum\n"
        "    uint c_lo = uint((ulong(T) * ulong(tid)) / 256ul);\n"
        "    uint c_hi = uint((ulong(T) * ulong(tid + 1u)) / 256ul);\n"
        "    float2 c_sum = float2(0.0f);\n"
        "    for (uint t = c_lo; t < c_hi; t++) {\n"
        "        float q = rir[t] / h_max;\n"
        "        c_sum = df_add_f(c_sum, q * q);\n"
        "    }\n"
        "    s_df[tid] = c_sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Compute suffix sum for each chunk (sum of chunks > tid) and total energy e_tot\n"
        "    float2 suf = float2(0.0f), tot = float2(0.0f);\n"
        "    for (uint k = 0u; k < 256u; k++) {\n"
        "        tot = df_add(tot, s_df[k]);\n"
        "        if (k > tid) suf = df_add(suf, s_df[k]);\n"
        "    }\n"
        "    float e_tot = tot.x + tot.y;\n"
        "\n"
        "    // 3. Exact backward walk within chunk [c_lo..c_hi) -> exact non-increasing edc\n"
        "    float f50 = floor(0.050f * p.fs);\n"
        "    float f80 = floor(0.080f * p.fs);\n"
        "    uint n50 = (f50 >= float(T - t_peak)) ? T : (t_peak + uint(f50));\n"
        "    uint n80 = (f80 >= float(T - t_peak)) ? T : (t_peak + uint(f80));\n"
        "    float2 run = suf;\n"
        "    float2 e_pt = float2(0.0f), e_50 = float2(0.0f), e_80 = float2(0.0f);\n"
        "    for (int t = int(c_hi) - 1; t >= int(c_lo); t--) {\n"
        "        float q = rir[t] / h_max;\n"
        "        float q2 = q * q;\n"
        "        run = df_add_f(run, q2);\n"
        "        float rel = (run.x + run.y) / e_tot;\n"
        "        float db = (rel > 1e-12f) ? (10.0f * log10(rel)) : -120.0f;\n"
        "        if (db > 0.0f) db = 0.0f;\n"
        "        if (db < -120.0f) db = -120.0f;\n"
        "        edc[t] = db;\n"
        "        if (uint(t) >= t_peak) {\n"
        "            e_pt = df_add_f(e_pt, q2);\n"
        "            if (uint(t) < n50) e_50 = df_add_f(e_50, q2);\n"
        "            if (uint(t) < n80) e_80 = df_add_f(e_80, q2);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (write_met) {\n"
        "        threadgroup float2 s_e50[256], s_e80[256], s_s3[256];\n"
        "        s_df[tid] = e_pt; s_e50[tid] = e_50; s_e80[tid] = e_80;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off) {\n"
        "                s_df[tid] = df_add(s_df[tid], s_df[tid + off]);\n"
        "                s_e50[tid] = df_add(s_e50[tid], s_e50[tid + off]);\n"
        "                s_e80[tid] = df_add(s_e80[tid], s_e80[tid + off]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float ept = s_df[0].x + s_df[0].y;\n"
        "        float e5 = s_e50[0].x + s_e50[0].y;\n"
        "        float e8 = s_e80[0].x + s_e80[0].y;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float rt60 = rir_fit_rt60_par(edc, t_peak, T, p.fs, -5.0f, -35.0f, tid, s_df, s_e50, s_e80, s_s3);\n"
        "        if (rt60 == 0.0f) rt60 = rir_fit_rt60_par(edc, t_peak, T, p.fs, -5.0f, -25.0f, tid, s_df, s_e50, s_e80, s_s3);\n"
        "        if (rt60 == 0.0f) rt60 = rir_fit_rt60_par(edc, t_peak, T, p.fs, -2.0f, -12.0f, tid, s_df, s_e50, s_e80, s_s3);\n"
        "        float edt = rir_fit_rt60_par(edc, t_peak, T, p.fs, 0.0f, -10.0f, tid, s_df, s_e50, s_e80, s_s3);\n"
        "        if (tid == 0u) {\n"
        "            float elate = ept - e8;\n"
        "            float c80;\n"
        "            if (elate <= 1e-12f * ept) c80 = 60.0f;\n"
        "            else if (e8 <= 1e-12f * ept) c80 = -60.0f;\n"
        "            else c80 = 10.0f * log10(e8 / elate);\n"
        "            float d50 = (ept > 0.0f) ? clamp(e5 / ept, 0.0f, 1.0f) : 0.0f;\n"
        "            device float *mo = metrics_out + ulong(m) * 4ul;\n"
        "            mo[0] = rt60; mo[1] = edt; mo[2] = c80; mo[3] = d50;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 4 (HOA Order-7 SH, Wigner-D & simdgroup_float8x8 MMA)
// ---------------------------------------------------------------------------

static NSString *ac_msl_part4(void)
{
    static const char s[] =
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 4: High-Order Ambisonics (L <= 7, C <= 64) + Wigner-D + MMA\n"
        "// -------------------------------------------------------------------\n"
        "kernel void hoa_validate_dec(\n"
        "    device const float *decode_mat [[buffer(0)]],\n"
        "    device AcStat *st [[buffer(1)]],\n"
        "    constant AcHoaP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    if (gid == 0u) {\n"
        "        atomic_store_explicit(&st->max_iters, p.order + 1u, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[1], p.C, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[2], p.K, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[3], p.M_spk, memory_order_relaxed);\n"
        "    }\n"
        "    if ((p.mask & 2u) == 0u) return;\n"
        "    uint n = p.M_spk * p.C;\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < n; i += gs) {\n"
        "        if (!isfinite(decode_mat[i])) bad = true;\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "}\n"
        "\n"
        "static inline float ir_get_g(threadgroup const float *D_blk, uint l, int m, int mp) {\n"
        "    uint off = 0u;\n"
        "    for (uint k = 0u; k < l; k++) off += (2u * k + 1u) * (2u * k + 1u);\n"
        "    uint dim = 2u * l + 1u;\n"
        "    return D_blk[off + uint(m + int(l)) * dim + uint(mp + int(l))];\n"
        "}\n"
        "static inline float ir_P_g(threadgroup const float *D_blk, int i, uint l, int a, int b) {\n"
        "    int il = int(l);\n"
        "    if (b == il) {\n"
        "        return ir_get_g(D_blk, 1u, i, 1) * ir_get_g(D_blk, l - 1u, a, il - 1) -\n"
        "               ir_get_g(D_blk, 1u, i, -1) * ir_get_g(D_blk, l - 1u, a, -(il - 1));\n"
        "    }\n"
        "    if (b == -il) {\n"
        "        return ir_get_g(D_blk, 1u, i, 1) * ir_get_g(D_blk, l - 1u, a, -(il - 1)) +\n"
        "               ir_get_g(D_blk, 1u, i, -1) * ir_get_g(D_blk, l - 1u, a, il - 1);\n"
        "    }\n"
        "    return ir_get_g(D_blk, 1u, i, 0) * ir_get_g(D_blk, l - 1u, a, b);\n"
        "}\n"
        "\n"
        "// One threadgroup (64 threads) per batch block: evaluates SH Y[C, K],\n"
        "// builds exact Ivanic-Ruedenberg Wigner-D, and composes W_rot = D * Y.\n"
        "kernel void hoa_prep_block(\n"
        "    device const float *src_dirs [[buffer(0)]],\n"
        "    device const float *euler_zyz [[buffer(1)]],\n"
        "    device float *W_rot_all [[buffer(2)]],\n"
        "    device float *sh_out [[buffer(3)]],\n"
        "    device float *wd_out [[buffer(4)]],\n"
        "    device AcStat *st [[buffer(5)]],\n"
        "    constant AcHoaP &p [[buffer(6)]],\n"
        "    device const float *decode_mat [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint b = p.b0 + tgid;\n"
        "    if (b >= p.b1) return;\n"
        "    uint L = p.order, C = p.C, K = p.K;\n"
        "    bool do_spk = ((p.mask & 2u) != 0u) && (p.M_spk > 0u);\n"
        "    uint R_tot = C + (do_spk ? p.M_spk : 0u);\n"
        "\n"
        "    // D_blk stores all blocks l=0..7 consecutively: 1+9+25+49+81+121+169+225 = 680 floats\n"
        "    threadgroup float D_blk[680];\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) {\n"
        "        atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "        float ea = 0.0f, eb = 0.0f, eg = 0.0f;\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            ea = euler_zyz[3u * b + 0u];\n"
        "            eb = euler_zyz[3u * b + 1u];\n"
        "            eg = euler_zyz[3u * b + 2u];\n"
        "            if (!isfinite(ea) || !isfinite(eb) || !isfinite(eg)) {\n"
        "                atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        float ca = cos(ea), sa = sin(ea);\n"
        "        float cb = cos(eb), sb = sin(eb);\n"
        "        float cg = cos(eg), sg = sin(eg);\n"
        "        float R[3][3];\n"
        "        R[0][0] = ca * cb * cg - sa * sg;\n"
        "        R[0][1] = -ca * cb * sg - sa * cg;\n"
        "        R[0][2] = ca * sb;\n"
        "        R[1][0] = sa * cb * cg + ca * sg;\n"
        "        R[1][1] = -sa * cb * sg + ca * cg;\n"
        "        R[1][2] = sa * sb;\n"
        "        R[2][0] = -sb * cg;\n"
        "        R[2][1] = sb * sg;\n"
        "        R[2][2] = cb;\n"
        "        D_blk[0] = 1.0f;\n"
        "        if (L >= 1u) {\n"
        "            const int ax[3] = {1, 2, 0};\n"
        "            for (int r = 0; r < 3; r++) {\n"
        "                for (int c = 0; c < 3; c++) D_blk[1 + r * 3 + c] = R[ax[r]][ax[c]];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Build l = 2..L in parallel across all 64 threads per degree\n"
        "    uint blk_off = 10u;\n"
        "    for (uint l = 2u; l <= L; l++) {\n"
        "        uint dim = 2u * l + 1u;\n"
        "        uint n_ent = dim * dim;\n"
        "        int il = int(l);\n"
        "        for (uint idx = tid; idx < n_ent; idx += 64u) {\n"
        "            uint r = idx / dim, col = idx - r * dim;\n"
        "            int m = int(r) - il, mp = int(col) - il;\n"
        "            int am = abs(m), amp = abs(mp);\n"
        "            float den = (amp < il) ? float((il + mp) * (il - mp)) : float(2 * il * (2 * il - 1));\n"
        "            float u = sqrt(float((il + m) * (il - m)) / den);\n"
        "            float d0 = (m == 0) ? 1.0f : 0.0f;\n"
        "            float v = 0.5f * sqrt((1.0f + d0) * float((il + am - 1) * (il + am)) / den) * (1.0f - 2.0f * d0);\n"
        "            float w = -0.5f * sqrt(float((il - am - 1) * (il - am)) / den) * (1.0f - d0);\n"
        "            float val = 0.0f;\n"
        "            if (u != 0.0f) val += u * ir_P_g(D_blk, 0, l, m, mp);\n"
        "            if (v != 0.0f) {\n"
        "                float V = 0.0f;\n"
        "                if (m == 0) V = ir_P_g(D_blk, 1, l, 1, mp) + ir_P_g(D_blk, -1, l, -1, mp);\n"
        "                else if (m == 1) V = 1.4142135623730951f * ir_P_g(D_blk, 1, l, 0, mp);\n"
        "                else if (m == -1) V = 1.4142135623730951f * ir_P_g(D_blk, -1, l, 0, mp);\n"
        "                else if (m > 1) V = ir_P_g(D_blk, 1, l, m - 1, mp) - ir_P_g(D_blk, -1, l, -(m - 1), mp);\n"
        "                else V = ir_P_g(D_blk, 1, l, m + 1, mp) + ir_P_g(D_blk, -1, l, -(m + 1), mp);\n"
        "                val += v * V;\n"
        "            }\n"
        "            if (w != 0.0f) {\n"
        "                float W = 0.0f;\n"
        "                if (m > 0) W = ir_P_g(D_blk, 1, l, m + 1, mp) + ir_P_g(D_blk, -1, l, -(m + 1), mp);\n"
        "                else W = ir_P_g(D_blk, 1, l, m - 1, mp) - ir_P_g(D_blk, -1, l, -(m - 1), mp);\n"
        "                val += w * W;\n"
        "            }\n"
        "            D_blk[blk_off + idx] = val;\n"
        "        }\n"
        "        blk_off += n_ent;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Optional full Wigner-D matrix export\n"
        "    if ((p.mask & 8u) != 0u) {\n"
        "        device float *wdo = wd_out + ulong(b) * ulong(C) * ulong(C);\n"
        "        for (uint idx = tid; idx < C * C; idx += 64u) wdo[idx] = 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        uint bo = 0u;\n"
        "        for (uint l = 0u; l <= L; l++) {\n"
        "            uint base = l * l, dim = 2u * l + 1u, n_ent = dim * dim;\n"
        "            for (uint idx = tid; idx < n_ent; idx += 64u) {\n"
        "                uint r = idx / dim, col = idx - r * dim;\n"
        "                wdo[(base + r) * C + (base + col)] = D_blk[bo + idx];\n"
        "            }\n"
        "            bo += n_ent;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Evaluate SH per source k and apply block-diagonal Wigner-D -> W_all[b, R_tot, K]\n"
        "    device const float *dirs_b = src_dirs + ulong(b) * ulong(K) * 2ul;\n"
        "    device float *wrot_b = W_rot_all + ulong(tgid) * ulong(R_tot) * ulong(K);\n"
        "    device float *sho_b = ((p.mask & 4u) != 0u) ? (sh_out + ulong(b) * ulong(C) * ulong(K)) : nullptr;\n"
        "    bool bad = false;\n"
        "    for (uint k = tid; k < K; k += 64u) {\n"
        "        float az = dirs_b[2u * k + 0u], el = dirs_b[2u * k + 1u];\n"
        "        if (!isfinite(az) || !isfinite(el)) { bad = true; continue; }\n"
        "        float ce = cos(el), se = sin(el);\n"
        "        float z = se, rxy = ce;\n"
        "        float cm[8], sm[8];\n"
        "        cm[0] = 1.0f; sm[0] = 0.0f;\n"
        "        float c1 = cos(az), s1 = sin(az);\n"
        "        for (uint m = 1u; m <= L; m++) {\n"
        "            cm[m] = cm[m - 1u] * c1 - sm[m - 1u] * s1;\n"
        "            sm[m] = sm[m - 1u] * c1 + cm[m - 1u] * s1;\n"
        "        }\n"
        "        float pt[8][8];\n"
        "        pt[0][0] = 1.0f;\n"
        "        if (L >= 1u) {\n"
        "            pt[1][1] = rxy;\n"
        "            for (uint m = 2u; m <= L; m++) {\n"
        "                pt[m][m] = sqrt(float(2u * m - 1u) / float(2u * m)) * rxy * pt[m - 1u][m - 1u];\n"
        "            }\n"
        "        }\n"
        "        for (uint m = 0u; m <= L; m++) {\n"
        "            if (m + 1u <= L) pt[m + 1u][m] = sqrt(float(2u * m + 1u)) * z * pt[m][m];\n"
        "            for (uint n = m + 2u; n <= L; n++) {\n"
        "                float a = float(2u * n - 1u) * z * pt[n - 1u][m];\n"
        "                float bv = sqrt(float((n - 1u) * (n - 1u) - m * m)) * pt[n - 2u][m];\n"
        "                pt[n][m] = (a - bv) / sqrt(float(n * n - m * m));\n"
        "            }\n"
        "        }\n"
        "        float y_col[64];\n"
        "        for (uint n = 0u; n <= L; n++) {\n"
        "            float sc = (p.sh_norm == 1u) ? sqrt(float(2u * n + 1u) * AC_INV_FOUR_PI) : 1.0f;\n"
        "            uint c0 = n * (n + 1u);\n"
        "            y_col[c0] = sc * pt[n][0];\n"
        "            for (uint m = 1u; m <= n; m++) {\n"
        "                float v = sc * pt[n][m];\n"
        "                y_col[c0 + m] = v * cm[m];\n"
        "                y_col[c0 - m] = v * sm[m];\n"
        "            }\n"
        "        }\n"
        "        if (sho_b != nullptr) {\n"
        "            for (uint ch = 0u; ch < C; ch++) sho_b[ulong(ch) * ulong(K) + k] = y_col[ch];\n"
        "        }\n"
        "        uint bo = 0u;\n"
        "        for (uint l = 0u; l <= L; l++) {\n"
        "            uint base = l * l, dim = 2u * l + 1u;\n"
        "            for (uint r = 0u; r < dim; r++) {\n"
        "                float acc = 0.0f;\n"
        "                for (uint col = 0u; col < dim; col++) {\n"
        "                    acc = fma(D_blk[bo + r * dim + col], y_col[base + col], acc);\n"
        "                }\n"
        "                if (!isfinite(acc)) bad = true;\n"
        "                wrot_b[ulong(base + r) * ulong(K) + k] = acc;\n"
        "            }\n"
        "            bo += dim * dim;\n"
        "        }\n"
        "    }\n"
        "    if (bad) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    // Pre-compose W_dec[M_spk, K] = decode_mat[M_spk, C] @ W_rot[C, K] right below W_rot\n"
        "    if (do_spk) {\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        device float *wdec_b = wrot_b + ulong(C) * ulong(K);\n"
        "        uint tot = p.M_spk * K;\n"
        "        for (uint idx = tid; idx < tot; idx += 64u) {\n"
        "            uint m = idx / K, k = idx - m * K;\n"
        "            float acc = 0.0f;\n"
        "            device const float *dm = decode_mat + ulong(m) * ulong(C);\n"
        "            for (uint ch = 0u; ch < C; ch++) acc = fma(dm[ch], wrot_b[ulong(ch) * ulong(K) + k], acc);\n"
        "            if (!isfinite(acc)) bad = true;\n"
        "            wdec_b[idx] = acc;\n"
        "        }\n"
        "        if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    }\n"
        "}\n"
        "\n"
        "// High-occupancy 11.75 KiB BM=96 BN=64 BK=16 software-pipelined hardware MMA\n"
        "// GEMM with single-pass src_audio read (fuses C=64 HOA + M=32 speakers into\n"
        "// ONE threadgroup!) and reused-SRAM coalesced float4 C_BAND epilogue.\n"
        "kernel void hoa_gemm_mma_fused(\n"
        "    device const float *W_all [[buffer(0)]],\n"
        "    device const float *src_audio [[buffer(1)]],\n"
        "    device const float *decode_mat [[buffer(2)]],\n"
        "    device float *hoa_out [[buffer(3)]],\n"
        "    device float *spk_out [[buffer(4)]],\n"
        "    device AcStat *st [[buffer(5)]],\n"
        "    constant AcHoaP &p [[buffer(6)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    (void)decode_mat;\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint b_rel = tgid.z;\n"
        "    uint b = p.b0 + b_rel;\n"
        "    if (b >= p.b1) return;\n"
        "    uint s0 = tgid.x * 64u;\n"
        "    if (s0 >= p.S) return;\n"
        "    uint C = p.C, K = p.K, S = p.S;\n"
        "    bool do_spk = ((p.mask & 2u) != 0u) && (p.M_spk > 0u);\n"
        "    uint R_tot = C + (do_spk ? p.M_spk : 0u);\n"
        "    uint w_row0 = tgid.y * 96u;\n"
        "    if (w_row0 >= R_tot) return;\n"
        "    uint r_tile = min(96u, R_tot - w_row0);\n"
        "\n"
        "    device const float *W_row = W_all + (ulong(b_rel) * ulong(R_tot) + ulong(w_row0)) * ulong(K);\n"
        "    device const float *X = src_audio + ulong(b) * ulong(K) * ulong(S);\n"
        "    device float *hoa_b = hoa_out + ulong(b) * ulong(C) * ulong(S);\n"
        "    device float *spk_b = do_spk ? (spk_out + ulong(b) * ulong(p.M_spk) * ulong(S)) : nullptr;\n"
        "\n"
        "    // 6 simdgroups (192 threads): 3x2 grid covering 96x64 (32x32 per sg)\n"
        "    // Single reused TG SRAM buffer: (96*20 + 16*68)*4 = 12,032 B (11.75 KiB -> 2 TGs/core!)\n"
        "    // Also holds epilogue cblk[32][68] = 8,704 B (<= 12,032 B)!\n"
        "    alignas(16) threadgroup float4 sm_buf[752];\n"
        "    threadgroup float *smA = (threadgroup float *)sm_buf;          // [96][20]\n"
        "    threadgroup float *smB = smA + 96u * 20u;                      // [16][68]\n"
        "    uint sg_row = sg_id >> 1u;\n"
        "    uint sg_col = sg_id & 1u;\n"
        "    uint sg_r = sg_row * 32u;\n"
        "    uint sg_c = sg_col * 32u;\n"
        "\n"
        "    simdgroup_float8x8 s00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 s33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "\n"
        "    bool fast_k = ((K & 15u) == 0u) && ((p.mask & 16u) != 0u) && ((S & 3u) == 0u) && (s0 + 64u <= S);\n"
        "    bool bad = false;\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "\n"
        "    if (fast_k) {\n"
        "        // Precompute float4 load addresses (384 A-vecs -> 2/thread; 256 B-vecs -> 1-2/thread)\n"
        "        uint a_r0 = tid >> 2u, a_c0 = (tid & 3u) << 2u;\n"
        "        uint a_r1 = (tid + 192u) >> 2u, a_c1 = ((tid + 192u) & 3u) << 2u;\n"
        "        bool a_in0 = (a_r0 < r_tile), a_in1 = (a_r1 < r_tile);\n"
        "        device const float *ap0 = W_row + ulong(a_r0) * ulong(K) + a_c0;\n"
        "        device const float *ap1 = W_row + ulong(a_r1) * ulong(K) + a_c1;\n"
        "        uint ao0 = a_r0 * 20u + a_c0, ao1 = a_r1 * 20u + a_c1;\n"
        "\n"
        "        uint b_r0 = tid >> 4u, b_c0 = (tid & 15u) << 2u;\n"
        "        uint b_r1 = (tid + 192u) >> 4u, b_c1 = ((tid + 192u) & 15u) << 2u;\n"
        "        bool b_has1 = (tid < 64u);\n"
        "        device const float *bp0 = X + ulong(b_r0) * ulong(S) + (s0 + b_c0);\n"
        "        device const float *bp1 = X + ulong(b_r1) * ulong(S) + (s0 + b_c1);\n"
        "        uint bo0 = b_r0 * 68u + b_c0, bo1 = b_r1 * 68u + b_c1;\n"
        "\n"
        "        // Prologue: load k0 = 0\n"
        "        float4 ra0 = a_in0 ? (*(device const float4 *)ap0) : float4(0.0f);\n"
        "        float4 ra1 = a_in1 ? (*(device const float4 *)ap1) : float4(0.0f);\n"
        "        float4 rb0 = *(device const float4 *)bp0;\n"
        "        float4 rb1 = b_has1 ? (*(device const float4 *)bp1) : float4(0.0f);\n"
        "        bad = bad || any(!isfinite(rb0)) || (b_has1 && any(!isfinite(rb1)));\n"
        "        *(threadgroup float4 *)(smA + ao0) = ra0;\n"
        "        *(threadgroup float4 *)(smA + ao1) = ra1;\n"
        "        *(threadgroup float4 *)(smB + bo0) = rb0;\n"
        "        if (b_has1) *(threadgroup float4 *)(smB + bo1) = rb1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 16u) {\n"
        "            bool more = (k0 + 16u < K);\n"
        "            if (more) {\n"
        "                uint kn = k0 + 16u;\n"
        "                ra0 = a_in0 ? (*(device const float4 *)(ap0 + kn)) : float4(0.0f);\n"
        "                ra1 = a_in1 ? (*(device const float4 *)(ap1 + kn)) : float4(0.0f);\n"
        "                rb0 = *(device const float4 *)(bp0 + ulong(kn) * ulong(S));\n"
        "                rb1 = b_has1 ? (*(device const float4 *)(bp1 + ulong(kn) * ulong(S))) : float4(0.0f);\n"
        "                bad = bad || any(!isfinite(rb0)) || (b_has1 && any(!isfinite(rb1)));\n"
        "            }\n"
        "            if (sg_r < r_tile) {\n"
        "                threadgroup const float *as = smA + sg_r * 20u;\n"
        "                threadgroup const float *bs = smB + sg_c;\n"
        "                #pragma unroll\n"
        "                for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                    simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3;\n"
        "                    simdgroup_load(a0, as + 0u * 20u + kk, 20u);\n"
        "                    simdgroup_load(a1, as + 8u * 20u + kk, 20u);\n"
        "                    simdgroup_load(a2, as + 16u * 20u + kk, 20u);\n"
        "                    simdgroup_load(a3, as + 24u * 20u + kk, 20u);\n"
        "                    simdgroup_load(b0, bs + kk * 68u + 0u, 68u);\n"
        "                    simdgroup_load(b1, bs + kk * 68u + 8u, 68u);\n"
        "                    simdgroup_load(b2, bs + kk * 68u + 16u, 68u);\n"
        "                    simdgroup_load(b3, bs + kk * 68u + 24u, 68u);\n"
        "                    simdgroup_multiply_accumulate(s00, a0, b0, s00); simdgroup_multiply_accumulate(s01, a0, b1, s01);\n"
        "                    simdgroup_multiply_accumulate(s02, a0, b2, s02); simdgroup_multiply_accumulate(s03, a0, b3, s03);\n"
        "                    simdgroup_multiply_accumulate(s10, a1, b0, s10); simdgroup_multiply_accumulate(s11, a1, b1, s11);\n"
        "                    simdgroup_multiply_accumulate(s12, a1, b2, s12); simdgroup_multiply_accumulate(s13, a1, b3, s13);\n"
        "                    simdgroup_multiply_accumulate(s20, a2, b0, s20); simdgroup_multiply_accumulate(s21, a2, b1, s21);\n"
        "                    simdgroup_multiply_accumulate(s22, a2, b2, s22); simdgroup_multiply_accumulate(s23, a2, b3, s23);\n"
        "                    simdgroup_multiply_accumulate(s30, a3, b0, s30); simdgroup_multiply_accumulate(s31, a3, b1, s31);\n"
        "                    simdgroup_multiply_accumulate(s32, a3, b2, s32); simdgroup_multiply_accumulate(s33, a3, b3, s33);\n"
        "                }\n"
        "            }\n"
        "            if (more) {\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                *(threadgroup float4 *)(smA + ao0) = ra0;\n"
        "                *(threadgroup float4 *)(smA + ao1) = ra1;\n"
        "                *(threadgroup float4 *)(smB + bo0) = rb0;\n"
        "                if (b_has1) *(threadgroup float4 *)(smB + bo1) = rb1;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 16u) {\n"
        "            for (uint idx = tid; idx < 96u * 16u; idx += 192u) {\n"
        "                uint r = idx >> 4u, col = idx & 15u;\n"
        "                float v = (r < r_tile && (k0 + col) < K) ? W_row[ulong(r) * ulong(K) + (k0 + col)] : 0.0f;\n"
        "                smA[r * 20u + col] = v;\n"
        "            }\n"
        "            for (uint idx = tid; idx < 16u * 64u; idx += 192u) {\n"
        "                uint r = idx >> 6u, col = idx & 63u;\n"
        "                float v = (k0 + r < K && s0 + col < S) ? X[ulong(k0 + r) * ulong(S) + (s0 + col)] : 0.0f;\n"
        "                bad = bad || !isfinite(v);\n"
        "                smB[r * 68u + col] = v;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (sg_r < r_tile) {\n"
        "                threadgroup const float *as = smA + sg_r * 20u;\n"
        "                threadgroup const float *bs = smB + sg_c;\n"
        "                #pragma unroll\n"
        "                for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                    simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3;\n"
        "                    simdgroup_load(a0, as + 0u * 20u + kk, 20u);\n"
        "                    simdgroup_load(a1, as + 8u * 20u + kk, 20u);\n"
        "                    simdgroup_load(a2, as + 16u * 20u + kk, 20u);\n"
        "                    simdgroup_load(a3, as + 24u * 20u + kk, 20u);\n"
        "                    simdgroup_load(b0, bs + kk * 68u + 0u, 68u);\n"
        "                    simdgroup_load(b1, bs + kk * 68u + 8u, 68u);\n"
        "                    simdgroup_load(b2, bs + kk * 68u + 16u, 68u);\n"
        "                    simdgroup_load(b3, bs + kk * 68u + 24u, 68u);\n"
        "                    simdgroup_multiply_accumulate(s00, a0, b0, s00); simdgroup_multiply_accumulate(s01, a0, b1, s01);\n"
        "                    simdgroup_multiply_accumulate(s02, a0, b2, s02); simdgroup_multiply_accumulate(s03, a0, b3, s03);\n"
        "                    simdgroup_multiply_accumulate(s10, a1, b0, s10); simdgroup_multiply_accumulate(s11, a1, b1, s11);\n"
        "                    simdgroup_multiply_accumulate(s12, a1, b2, s12); simdgroup_multiply_accumulate(s13, a1, b3, s13);\n"
        "                    simdgroup_multiply_accumulate(s20, a2, b0, s20); simdgroup_multiply_accumulate(s21, a2, b1, s21);\n"
        "                    simdgroup_multiply_accumulate(s22, a2, b2, s22); simdgroup_multiply_accumulate(s23, a2, b3, s23);\n"
        "                    simdgroup_multiply_accumulate(s30, a3, b0, s30); simdgroup_multiply_accumulate(s31, a3, b1, s31);\n"
        "                    simdgroup_multiply_accumulate(s32, a3, b2, s32); simdgroup_multiply_accumulate(s33, a3, b3, s33);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    if (bad) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Reused-SRAM C_BAND coalesced float4 epilogue (zero uncoalesced 32B device writes!)\n"
        "    threadgroup float *cblk = (threadgroup float *)sm_buf; // [32][68]\n"
        "    bool vec_out = (s0 + 64u <= S) && ((S & 3u) == 0u);\n"
        "    bool hoa_al16 = ((p.mask & 32u) != 0u);\n"
        "    bool spk_al16 = ((p.mask & 64u) != 0u);\n"
        "    for (uint h = 0u; h < 3u; h++) {\n"
        "        if (h * 32u >= r_tile) break;\n"
        "        if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg_row == h) {\n"
        "            simdgroup_store(s00, cblk + 0u * 68u + sg_c + 0u, 68u);\n"
        "            simdgroup_store(s01, cblk + 0u * 68u + sg_c + 8u, 68u);\n"
        "            simdgroup_store(s02, cblk + 0u * 68u + sg_c + 16u, 68u);\n"
        "            simdgroup_store(s03, cblk + 0u * 68u + sg_c + 24u, 68u);\n"
        "            simdgroup_store(s10, cblk + 8u * 68u + sg_c + 0u, 68u);\n"
        "            simdgroup_store(s11, cblk + 8u * 68u + sg_c + 8u, 68u);\n"
        "            simdgroup_store(s12, cblk + 8u * 68u + sg_c + 16u, 68u);\n"
        "            simdgroup_store(s13, cblk + 8u * 68u + sg_c + 24u, 68u);\n"
        "            simdgroup_store(s20, cblk + 16u * 68u + sg_c + 0u, 68u);\n"
        "            simdgroup_store(s21, cblk + 16u * 68u + sg_c + 8u, 68u);\n"
        "            simdgroup_store(s22, cblk + 16u * 68u + sg_c + 16u, 68u);\n"
        "            simdgroup_store(s23, cblk + 16u * 68u + sg_c + 24u, 68u);\n"
        "            simdgroup_store(s30, cblk + 24u * 68u + sg_c + 0u, 68u);\n"
        "            simdgroup_store(s31, cblk + 24u * 68u + sg_c + 8u, 68u);\n"
        "            simdgroup_store(s32, cblk + 24u * 68u + sg_c + 16u, 68u);\n"
        "            simdgroup_store(s33, cblk + 24u * 68u + sg_c + 24u, 68u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (vec_out) {\n"
        "            for (uint idx = tid; idx < 32u * 16u; idx += 192u) {\n"
        "                uint lr = idx >> 4u, lc = (idx & 15u) << 2u;\n"
        "                uint g_row = w_row0 + h * 32u + lr;\n"
        "                if (g_row >= R_tot) continue;\n"
        "                float4 v4 = *(threadgroup const float4 *)(cblk + lr * 68u + lc);\n"
        "                bad = bad || any(!isfinite(v4));\n"
        "                if (g_row < C) {\n"
        "                    device float *dp = hoa_b + ulong(g_row) * ulong(S) + (s0 + lc);\n"
        "                    if (hoa_al16) *(device float4 *)dp = v4;\n"
        "                    else { dp[0] = v4.x; dp[1] = v4.y; dp[2] = v4.z; dp[3] = v4.w; }\n"
        "                } else {\n"
        "                    device float *dp = spk_b + ulong(g_row - C) * ulong(S) + (s0 + lc);\n"
        "                    if (spk_al16) *(device float4 *)dp = v4;\n"
        "                    else { dp[0] = v4.x; dp[1] = v4.y; dp[2] = v4.z; dp[3] = v4.w; }\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint idx = tid; idx < 32u * 64u; idx += 192u) {\n"
        "                uint lr = idx >> 6u, lc = idx & 63u;\n"
        "                uint g_row = w_row0 + h * 32u + lr;\n"
        "                if (g_row >= R_tot || s0 + lc >= S) continue;\n"
        "                float v = cblk[lr * 68u + lc];\n"
        "                bad = bad || !isfinite(v);\n"
        "                if (g_row < C) hoa_b[ulong(g_row) * ulong(S) + (s0 + lc)] = v;\n"
        "                else spk_b[ulong(g_row - C) * ulong(S) + (s0 + lc)] = v;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 5: Pillar 5 (Persistent TG-SRAM DST-II/III PE) & Pillar 6 (Rays)
// ---------------------------------------------------------------------------

static NSString *ac_msl_part5(void)
{
    static const char s[] =
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 5: Underwater Persistent TG-SRAM DST-II/III Parabolic Equation\n"
        "// -------------------------------------------------------------------\n"
        "kernel void pe_validate(\n"
        "    device const float *freqs [[buffer(0)]],\n"
        "    device const float *c_profile [[buffer(1)]],\n"
        "    device const float *alpha_profile [[buffer(2)]],\n"
        "    device const float *psi_init [[buffer(3)]],\n"
        "    device float *sponge_buf [[buffer(4)]],\n"
        "    device AcStat *st [[buffer(5)]],\n"
        "    constant AcPeP &p [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint f = p.f0 + gid; f < p.f1; f += gs) {\n"
        "        float fv = freqs[f];\n"
        "        if (!isfinite(fv)) nf = true;\n"
        "        else if (fv <= 0.0f) rng = true;\n"
        "    }\n"
        "    ulong cp_n = ulong(p.c_is_2d != 0u ? p.R : 1u) * ulong(p.nz);\n"
        "    for (ulong i = gid; i < cp_n; i += gs) {\n"
        "        float cv = c_profile[i];\n"
        "        if (!isfinite(cv)) nf = true;\n"
        "        else if (cv <= 0.0f) rng = true;\n"
        "    }\n"
        "    for (uint j = gid; j < p.nz; j += gs) {\n"
        "        float al = 0.0f;\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            float av = alpha_profile[j];\n"
        "            if (!isfinite(av)) nf = true;\n"
        "            else if (av < 0.0f) rng = true;\n"
        "            else al = av;\n"
        "        }\n"
        "        float sp = 0.0f;\n"
        "        if (p.sponge_cells > 0u && p.sponge_alpha > 0.0f) {\n"
        "            uint zs = p.nz - p.sponge_cells;\n"
        "            if (j >= zs) {\n"
        "                float u = float(j - zs + 1u) / float(p.sponge_cells);\n"
        "                float sn = sin(0.5f * AC_PI * u);\n"
        "                sp = p.sponge_alpha * sn * sn;\n"
        "            }\n"
        "        }\n"
        "        sponge_buf[j] = al + sp;\n"
        "    }\n"
        "    ulong psi0 = ulong(p.f0) * ulong(p.nz) * 2ul;\n"
        "    ulong psi_n = ulong(p.f1 - p.f0) * ulong(p.nz) * 2ul;\n"
        "    for (ulong i = gid; i < psi_n; i += gs) {\n"
        "        if (!isfinite(psi_init[psi0 + i])) nf = true;\n"
        "    }\n"
        "    if (nf) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    if (rng) ac_set_flag(st, AC_ST_RANGE);\n"
        "    if (gid == 0u) {\n"
        "        atomic_store_explicit(&st->max_iters, p.R, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[0], p.nz, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[1], p.R, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[2], p.f1 - p.f0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[3], p.prop_mode, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void fft_c2c_pe(threadgroup float2 *sm, uint M,\n"
        "                              uint t, device const float2 *tw, bool inv) {\n"
        "    if (M == 1024u) {\n"
        "        // 512 threads: r4(256)+r4(256)+r8(128)+r8(128), zero radix16 register pressure\n"
        "        stage_r8_sm(sm, 0u, 1024u, 1u, 128u, t, tw, inv);\n"
        "        stage_r8_sm(sm, 0u, 1024u, 8u, 16u, t, tw, inv);\n"
        "        stage_r4_sm(sm, 0u, 1024u, 64u, 4u, t, tw, inv);\n"
        "        stage_r4_sm(sm, 0u, 1024u, 256u, 1u, t, tw, inv);\n"
        "    } else if (M == 2048u) {\n"
        "        // 512 threads: r4(512)+r8(256)+r8(256)+r8(256), 100%-50% busy, zero radix16\n"
        "        stage_r8_sm(sm, 0u, 2048u, 1u, 256u, t, tw, inv);\n"
        "        stage_r8_sm(sm, 0u, 2048u, 8u, 32u, t, tw, inv);\n"
        "        stage_r8_sm(sm, 0u, 2048u, 64u, 4u, t, tw, inv);\n"
        "        stage_r4_sm(sm, 0u, 2048u, 512u, 1u, t, tw, inv);\n"
        "    } else if (M == 4096u) {\n"
        "        // 512 threads: r8(512)*4 -> 100% of all 512 threads busy every stage, half regs!\n"
        "        stage_r8_sm(sm, 0u, 4096u, 1u, 512u, t, tw, inv);\n"
        "        stage_r8_sm(sm, 0u, 4096u, 8u, 64u, t, tw, inv);\n"
        "        stage_r8_sm(sm, 0u, 4096u, 64u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, 0u, 4096u, 512u, 1u, t, tw, inv);\n"
        "    } else {\n"
        "        fft_c2c_sm(sm, 0u, M, t, tw, inv);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float2 pe_diff_op(uint m, float2 k0_df, float dr, float2 dkz_df, uint mode) {\n"
        "    float2 kz_df = df_mul(dkz_df, float2(float(m), 0.0f));\n"
        "    float2 kz2 = df_mul(kz_df, kz_df);\n"
        "    if (mode == 0u) {\n"
        "        float2 ph = df_div(df_mul(float2(-dr, 0.0f), kz2), df_mul(float2(2.0f, 0.0f), k0_df));\n"
        "        return df_sincos_phase(ph);\n"
        "    }\n"
        "    float2 diff = df_sub(df_mul(k0_df, k0_df), kz2);\n"
        "    if (diff.x >= 0.0f) {\n"
        "        // Exact df2 cancellation-free identity: sqrt(k0^2 - kz^2) - k0 == -kz^2 / (sqrt(...) + k0)\n"
        "        float2 ph = df_div(df_mul(float2(-dr, 0.0f), kz2), df_add(df_sqrt(diff), k0_df));\n"
        "        return df_sincos_phase(ph);\n"
        "    }\n"
        "    float2 sr = df_sqrt(float2(-diff.x, -diff.y));\n"
        "    float damp = exp(-dr * (sr.x + sr.y));\n"
        "    float2 cs = df_sincos_phase(df_mul(float2(-dr, 0.0f), k0_df));\n"
        "    return float2(damp * cs.x, damp * cs.y);\n"
        "}\n"
        "\n"
        "static inline float2 pe_ref_op(float cv, float att, float c_ref, float2 k0_df,\n"
        "                               float half_dr, uint mode) {\n"
        "    // Exact df2 cancellation-free refraction: (c_ref / cv - 1) == (c_ref - cv) / cv\n"
        "    float2 diff_c = df_two_sum(c_ref, -cv);\n"
        "    float2 kh = df_mul(k0_df, float2(half_dr, 0.0f));\n"
        "    float2 ph;\n"
        "    if (mode == 0u) {\n"
        "        float2 sum_c = df_two_sum(c_ref, cv);\n"
        "        float2 num = df_mul(diff_c, sum_c);\n"
        "        float2 den = df_mul(float2(2.0f, 0.0f), df_two_prod(cv, cv));\n"
        "        ph = df_mul(kh, df_div(num, den));\n"
        "    } else {\n"
        "        ph = df_mul(kh, df_div(diff_c, float2(cv, 0.0f)));\n"
        "    }\n"
        "    float2 cs = df_sincos_phase(ph);\n"
        "    float damp = (att > 0.0f) ? exp(-att * half_dr) : 1.0f;\n"
        "    return float2(damp * cs.x, damp * cs.y);\n"
        "}\n"
        "\n"
        "// Persistent single-kernel TG-SRAM DST-II/III march across all R range steps.\n"
        "// Uses ONE float2 sm[nz] (<= 32 KiB up to nz = 4096) with zero DRAM psi traffic.\n"
        "kernel void pe_march_persistent(\n"
        "    device const float *freqs [[buffer(0)]],\n"
        "    device const float *c_profile [[buffer(1)]],\n"
        "    device const float *att_tot [[buffer(2)]],\n"
        "    device const float *psi_init [[buffer(3)]],\n"
        "    device float *tl_out [[buffer(4)]],\n"
        "    device float *psi_out [[buffer(5)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(6)]],\n"
        "    device const float2 *tw_dst_all [[buffer(7)]],\n"
        "    device AcStat *st [[buffer(8)]],\n"
        "    constant AcPeP &p [[buffer(9)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint f = p.f0 + tgid;\n"
        "    if (f >= p.f1) return;\n"
        "    uint nz = p.nz, hn = nz >> 1u;\n"
        "    uint pairs_per_t = hn / T; // <= 4 for nz <= 4096, T = 512 (zero register spilling!)\n"
        "    const float2 two_pi_df = float2(6.2831854820251465f, -1.7484555314695172e-7f);\n"
        "    float2 k0_df = df_div(df_mul(two_pi_df, float2(freqs[f], 0.0f)), float2(p.c_ref, 0.0f));\n"
        "    float2 dkz_df = float2(p.dkz_hi, p.dkz_lo);\n"
        "    float half_dr = 0.5f * p.dr;\n"
        "    float inv_nz = 1.0f / float(nz);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + p.tw_c2c_off;\n"
        "    device const float2 *tw_dst = tw_dst_all + p.tw_dst_off;\n"
        "\n"
        "    float2 pe[4], po[4];\n"
        "    float2 re_op[4], ro_op[4];\n"
        "    float2 dm_op[4], dnm_op[4];\n"
        "    device const float *pin = psi_init + ulong(f) * ulong(nz) * 2ul;\n"
        "    for (uint e = 0u; e < pairs_per_t; e++) {\n"
        "        uint k = tid + e * T;\n"
        "        uint je = 2u * k, jo = je + 1u;\n"
        "        pe[e] = float2(pin[2u * je], pin[2u * je + 1u]);\n"
        "        po[e] = float2(pin[2u * jo], pin[2u * jo + 1u]);\n"
        "        if (p.c_is_2d == 0u) {\n"
        "            re_op[e] = pe_ref_op(c_profile[je], att_tot[je], p.c_ref, k0_df, half_dr, p.prop_mode);\n"
        "            ro_op[e] = pe_ref_op(c_profile[jo], att_tot[jo], p.c_ref, k0_df, half_dr, p.prop_mode);\n"
        "        }\n"
        "        // Precompute diffraction operators in df2 for pair (m, nz - m) in registers\n"
        "        uint m = k;\n"
        "        if (m == 0u) {\n"
        "            dm_op[e] = pe_diff_op(nz, k0_df, p.dr, dkz_df, p.prop_mode);\n"
        "            dnm_op[e] = pe_diff_op(hn, k0_df, p.dr, dkz_df, p.prop_mode);\n"
        "        } else {\n"
        "            dm_op[e] = pe_diff_op(m, k0_df, p.dr, dkz_df, p.prop_mode);\n"
        "            dnm_op[e] = pe_diff_op(nz - m, k0_df, p.dr, dkz_df, p.prop_mode);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    device float *tl_f = tl_out + ulong(f) * ulong(p.R) * ulong(nz);\n"
        "    bool bad = false;\n"
        "    for (uint step = 0u; step < p.R; step++) {\n"
        "        device const float *cp = (p.c_is_2d != 0u) ? (c_profile + ulong(step) * ulong(nz)) : c_profile;\n"
        "        // 1. Half refraction + pack DST-II into sm\n"
        "        for (uint e = 0u; e < pairs_per_t; e++) {\n"
        "            uint k = tid + e * T;\n"
        "            float2 op_e, op_o;\n"
        "            if (p.c_is_2d == 0u) {\n"
        "                op_e = re_op[e]; op_o = ro_op[e];\n"
        "            } else {\n"
        "                uint je = 2u * k, jo = je + 1u;\n"
        "                op_e = pe_ref_op(cp[je], att_tot[je], p.c_ref, k0_df, half_dr, p.prop_mode);\n"
        "                op_o = pe_ref_op(cp[jo], att_tot[jo], p.c_ref, k0_df, half_dr, p.prop_mode);\n"
        "                re_op[e] = op_e; ro_op[e] = op_o;\n"
        "            }\n"
        "            sm[swz16(k)] = cmul(pe[e], op_e);\n"
        "            sm[swz16(nz - 1u - k)] = -cmul(po[e], op_o);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // 2. Forward C2C FFT\n"
        "        fft_c2c_pe(sm, nz, tid, tw_c2c, false);\n"
        "        // 3. In-place DST-II unpack -> diffraction multiply -> DST-III repack\n"
        "        for (uint e = 0u; e < pairs_per_t; e++) {\n"
        "            uint m = tid + e * T;\n"
        "            if (m == 0u) {\n"
        "                sm[swz16(0u)] = cmul(sm[swz16(0u)], dm_op[e]);\n"
        "                float2 um = sm[swz16(hn)];\n"
        "                float2 tw = tw_dst[hn];\n"
        "                float2 s_h = cmul(float2(um.x * tw.y, um.y * tw.y), dnm_op[e]);\n"
        "                float cs = tw.x + tw.y;\n"
        "                sm[swz16(hn)] = float2(cs * s_h.x, cs * s_h.y);\n"
        "            } else {\n"
        "                uint nm = nz - m;\n"
        "                float2 a = sm[swz16(m)], b = sm[swz16(nm)];\n"
        "                float2 ur = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "                float2 ui = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "                float2 tw = tw_dst[m];\n"
        "                float2 sm_v = float2(ur.x * tw.y - ur.y * tw.x, ui.x * tw.y - ui.y * tw.x);\n"
        "                float2 snm_v = float2(ur.x * tw.x + ur.y * tw.y, ui.x * tw.x + ui.y * tw.y);\n"
        "                sm_v = cmul(sm_v, dm_op[e]);\n"
        "                snm_v = cmul(snm_v, dnm_op[e]);\n"
        "                float zr_re = tw.x * snm_v.x + tw.y * sm_v.x;\n"
        "                float zr_im = tw.y * snm_v.x - tw.x * sm_v.x;\n"
        "                float zi_re = tw.x * snm_v.y + tw.y * sm_v.y;\n"
        "                float zi_im = tw.y * snm_v.y - tw.x * sm_v.y;\n"
        "                sm[swz16(m)]  = float2(zr_re - zi_im,  zr_im + zi_re);\n"
        "                sm[swz16(nm)] = float2(zr_re + zi_im, -zr_im + zi_re);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // 4. Inverse C2C FFT\n"
        "        fft_c2c_pe(sm, nz, tid, tw_c2c, true);\n"
        "        // 5. Unpack DST-III + second half refraction + write TL\n"
        "        float r_cur = p.r0 + float(step + 1u) * p.dr;\n"
        "        float r_db = 10.0f * log10(r_cur);\n"
        "        device float *tl_row = tl_f + ulong(step) * ulong(nz);\n"
        "        bool tl_al2 = ((p.mask & 4u) != 0u);\n"
        "        for (uint e = 0u; e < pairs_per_t; e++) {\n"
        "            uint k = tid + e * T;\n"
        "            float2 ve = cmul(sm[swz16(k)] * inv_nz, re_op[e]);\n"
        "            float2 vo = cmul(-sm[swz16(nz - 1u - k)] * inv_nz, ro_op[e]);\n"
        "            if (!isfinite(ve.x) || !isfinite(ve.y) || !isfinite(vo.x) || !isfinite(vo.y)) bad = true;\n"
        "            pe[e] = ve; po[e] = vo;\n"
        "            float m2e = fma(ve.x, ve.x, ve.y * ve.y);\n"
        "            float m2o = fma(vo.x, vo.x, vo.y * vo.y);\n"
        "            float tle = (m2e > 1e-35f && m2e < 1e35f)\n"
        "                            ? fma(-3.010299956639812f, log2(m2e), r_db)\n"
        "                            : ((ac_hypot_safe(ve.x, ve.y) > 1e-20f)\n"
        "                                   ? (r_db - 20.0f * log10(ac_hypot_safe(ve.x, ve.y)))\n"
        "                                   : (r_db + 400.0f));\n"
        "            float tlo = (m2o > 1e-35f && m2o < 1e35f)\n"
        "                            ? fma(-3.010299956639812f, log2(m2o), r_db)\n"
        "                            : ((ac_hypot_safe(vo.x, vo.y) > 1e-20f)\n"
        "                                   ? (r_db - 20.0f * log10(ac_hypot_safe(vo.x, vo.y)))\n"
        "                                   : (r_db + 400.0f));\n"
        "            if (!isfinite(tle) || !isfinite(tlo)) bad = true;\n"
        "            if (tl_al2) {\n"
        "                *(device float2 *)(tl_row + 2u * k) = float2(tle, tlo);\n"
        "            } else {\n"
        "                tl_row[2u * k] = tle;\n"
        "                tl_row[2u * k + 1u] = tlo;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad) ac_set_flag(st, AC_ST_NONFINITE);\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        device float *po_f = psi_out + ulong(f) * ulong(nz) * 2ul;\n"
        "        for (uint e = 0u; e < pairs_per_t; e++) {\n"
        "            uint k = tid + e * T;\n"
        "            uint je = 2u * k, jo = je + 1u;\n"
        "            po_f[2u * je] = pe[e].x; po_f[2u * je + 1u] = pe[e].y;\n"
        "            po_f[2u * jo] = po[e].x; po_f[2u * jo + 1u] = po[e].y;\n"
        "        }\n"
        "    } else if (p.want_stats != 0u) {\n"
        "        float e_loc = 0.0f;\n"
        "        for (uint e = 0u; e < pairs_per_t; e++) {\n"
        "            e_loc += (fma(pe[e].x, pe[e].x, pe[e].y * pe[e].y) +\n"
        "                      fma(po[e].x, po[e].x, po[e].y * po[e].y)) * p.dz;\n"
        "        }\n"
        "        float sg_e = simd_sum(e_loc);\n"
        "        if (simd_is_first() && sg_e != 0.0f) ac_atomic_add_f32(&st->aux_u0, sg_e);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 6: Stratified-Medium Cubic-Spline RK4 Acoustic Ray Tracing\n"
        "// -------------------------------------------------------------------\n"
        "kernel void ray_validate_and_spline(\n"
        "    device const float *c_tab [[buffer(0)]],\n"
        "    device const float *ray_init [[buffer(1)]],\n"
        "    device float4 *coef4 [[buffer(2)]],\n"
        "    device float *tmp_cp [[buffer(3)]],\n"
        "    device float *tmp_dp [[buffer(4)]],\n"
        "    device float *tmp_m2 [[buffer(5)]],\n"
        "    device AcStat *st [[buffer(6)]],\n"
        "    constant AcRayP &p [[buffer(7)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    if (tid != 0u) return;\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint k = 0u; k < p.n_z; k++) {\n"
        "        float v = c_tab[k];\n"
        "        if (!isfinite(v)) nf = true;\n"
        "        else if (v <= 0.0f) rng = true;\n"
        "    }\n"
        "    for (uint i = p.r0; i < p.r1; i++) {\n"
        "        device const float *ri = ray_init + ulong(i) * 5ul;\n"
        "        for (uint j = 0u; j < 5u; j++) if (!isfinite(ri[j])) nf = true;\n"
        "        if (isfinite(ri[2]) && (ri[2] < 0.0f || ri[2] > p.z_max)) rng = true;\n"
        "    }\n"
        "    if (nf) { ac_set_flag(st, AC_ST_NONFINITE); return; }\n"
        "    if (rng) { ac_set_flag(st, AC_ST_RANGE); return; }\n"
        "    uint segs = p.n_z - 1u;\n"
        "    if (p.n_z == 2u) {\n"
        "        coef4[0] = float4(c_tab[0], c_tab[1] - c_tab[0], 0.0f, 0.0f);\n"
        "    } else {\n"
        "        tmp_m2[0] = 0.0f; tmp_m2[p.n_z - 1u] = 0.0f;\n"
        "        tmp_cp[0] = 0.0f; tmp_dp[0] = 0.0f;\n"
        "        for (uint k = 1u; k < p.n_z - 1u; k++) {\n"
        "            float rhs = 6.0f * (c_tab[k + 1u] - 2.0f * c_tab[k] + c_tab[k - 1u]);\n"
        "            float den = 4.0f - tmp_cp[k - 1u];\n"
        "            tmp_cp[k] = (k < p.n_z - 2u) ? (1.0f / den) : 0.0f;\n"
        "            tmp_dp[k] = (rhs - tmp_dp[k - 1u]) / den;\n"
        "        }\n"
        "        for (int k = int(p.n_z) - 2; k >= 1; k--) {\n"
        "            tmp_m2[k] = tmp_dp[k] - tmp_cp[k] * tmp_m2[k + 1];\n"
        "        }\n"
        "        for (uint k = 0u; k < segs; k++) {\n"
        "            float y0 = c_tab[k], y1 = c_tab[k + 1u];\n"
        "            float mk0 = tmp_m2[k], mk1 = tmp_m2[k + 1u];\n"
        "            coef4[k] = float4(y0, (y1 - y0) - (2.0f * mk0 + mk1) / 6.0f,\n"
        "                              0.5f * mk0, (mk1 - mk0) / 6.0f);\n"
        "        }\n"
        "    }\n"
        "    atomic_store_explicit(&st->max_iters, p.n_steps, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[0], p.r1 - p.r0, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[1], p.n_steps, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[2], p.n_z, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[3], p.dim, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "template <typename Ptr>\n"
        "static inline void eval_spl_g(Ptr coef4, uint segs, float dz, float z_max, float z,\n"
        "                              thread float &cv, thread float &dc, thread float &d2c) {\n"
        "    float zc = clamp(z, 0.0f, z_max);\n"
        "    float s = zc / dz;\n"
        "    uint k = uint(floor(s));\n"
        "    if (k >= segs) k = segs - 1u;\n"
        "    float u = s - float(k);\n"
        "    float4 cf = coef4[k];\n"
        "    cv = max(1e-6f, fma(fma(fma(cf.w, u, cf.z), u, cf.y), u, cf.x));\n"
        "    dc = fma(fma(3.0f * cf.w, u, 2.0f * cf.z), u, cf.y) / dz;\n"
        "    d2c = (fma(6.0f * cf.w, u, 2.0f * cf.z) / dz) / dz;\n"
        "}\n"
        "\n"
        "template <typename Ptr>\n"
        "static inline void rk4_sub_g(Ptr coef4, uint segs, float dz, float z_max, float h,\n"
        "                             float xi_x, float xi_y, float xi_h2,\n"
        "                             thread float &x, thread float &y, thread float &z,\n"
        "                             thread float &xi_z, thread float &q, thread float &p_dyn,\n"
        "                             thread float &tau) {\n"
        "    float c1, dc1, d2c1;\n"
        "    eval_spl_g(coef4, segs, dz, z_max, z, c1, dc1, d2c1);\n"
        "    float k1x = c1 * xi_x, k1y = c1 * xi_y, k1z = c1 * xi_z;\n"
        "    float k1xz = (-dc1 / c1) / c1;\n"
        "    float k1q = c1 * p_dyn, k1p = -(d2c1 * xi_h2) * q, k1t = 1.0f / c1;\n"
        "\n"
        "    float c2, dc2, d2c2;\n"
        "    eval_spl_g(coef4, segs, dz, z_max, z + 0.5f * h * k1z, c2, dc2, d2c2);\n"
        "    float k2x = c2 * xi_x, k2y = c2 * xi_y, k2z = c2 * (xi_z + 0.5f * h * k1xz);\n"
        "    float k2xz = (-dc2 / c2) / c2;\n"
        "    float k2q = c2 * (p_dyn + 0.5f * h * k1p), k2p = -(d2c2 * xi_h2) * (q + 0.5f * h * k1q), k2t = 1.0f / c2;\n"
        "\n"
        "    float c3, dc3, d2c3;\n"
        "    eval_spl_g(coef4, segs, dz, z_max, z + 0.5f * h * k2z, c3, dc3, d2c3);\n"
        "    float k3x = c3 * xi_x, k3y = c3 * xi_y, k3z = c3 * (xi_z + 0.5f * h * k2xz);\n"
        "    float k3xz = (-dc3 / c3) / c3;\n"
        "    float k3q = c3 * (p_dyn + 0.5f * h * k2p), k3p = -(d2c3 * xi_h2) * (q + 0.5f * h * k2q), k3t = 1.0f / c3;\n"
        "\n"
        "    float c4, dc4, d2c4;\n"
        "    eval_spl_g(coef4, segs, dz, z_max, z + h * k3z, c4, dc4, d2c4);\n"
        "    float k4x = c4 * xi_x, k4y = c4 * xi_y, k4z = c4 * (xi_z + h * k3xz);\n"
        "    float k4xz = (-dc4 / c4) / c4;\n"
        "    float k4q = c4 * (p_dyn + h * k3p), k4p = -(d2c4 * xi_h2) * (q + h * k3q), k4t = 1.0f / c4;\n"
        "\n"
        "    const float h6 = h * (1.0f / 6.0f);\n"
        "    x += h6 * (k1x + 2.0f * (k2x + k3x) + k4x);\n"
        "    y += h6 * (k1y + 2.0f * (k2y + k3y) + k4y);\n"
        "    z += h6 * (k1z + 2.0f * (k2z + k3z) + k4z);\n"
        "    xi_z += h6 * (k1xz + 2.0f * (k2xz + k3xz) + k4xz);\n"
        "    q += h6 * (k1q + 2.0f * (k2q + k3q) + k4q);\n"
        "    p_dyn += h6 * (k1p + 2.0f * (k2p + k3p) + k4p);\n"
        "    tau += h6 * (k1t + 2.0f * (k2t + k3t) + k4t);\n"
        "}\n"
        "\n"
        "kernel void ray_trace_rk4(\n"
        "    device const float4 *coef4 [[buffer(0)]],\n"
        "    device const float *ray_init [[buffer(1)]],\n"
        "    device float *end_state [[buffer(2)]],\n"
        "    device uint *bounces [[buffer(3)]],\n"
        "    device float *traj [[buffer(4)]],\n"
        "    device AcStat *st [[buffer(5)]],\n"
        "    constant AcRayP &p [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (ac_has_err(st)) return;\n"
        "    uint segs = p.n_z - 1u;\n"
        "    bool use_sm = (segs <= 1024u);\n"
        "    threadgroup float4 sm_c[1024];\n"
        "    if (use_sm) {\n"
        "        for (uint k = tid; k < segs; k += T) sm_c[k] = coef4[k];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint i = p.r0 + gid;\n"
        "    if (i >= p.r1) return;\n"
        "    bool is3d = (p.dim == 3u);\n"
        "    device const float *ri = ray_init + ulong(i) * 5ul;\n"
        "    float x0 = ri[0], y0 = is3d ? ri[1] : 0.0f, z0 = ri[2];\n"
        "    float th0 = ri[3], ph0 = is3d ? ri[4] : 0.0f;\n"
        "    float x = x0, y = y0, z = z0;\n"
        "    float c0, dc0, d2c0;\n"
        "    if (use_sm) eval_spl_g(sm_c, segs, p.dz, p.z_max, z, c0, dc0, d2c0);\n"
        "    else eval_spl_g(coef4, segs, p.dz, p.z_max, z, c0, dc0, d2c0);\n"
        "    float cth = cos(th0), sth = sin(th0);\n"
        "    float cph = is3d ? cos(ph0) : 1.0f, sph = is3d ? sin(ph0) : 0.0f;\n"
        "    float xi_x = (cth * cph) / c0;\n"
        "    float xi_y = is3d ? ((cth * sph) / c0) : 0.0f;\n"
        "    float xi_z = sth / c0;\n"
        "    float xi_h2 = xi_x * xi_x + xi_y * xi_y;\n"
        "    float q = 0.0f, p_dyn = 1.0f / c0, tau = 0.0f, refl_amp = 1.0f;\n"
        "    uint n_surf = 0u, n_bot = 0u;\n"
        "    bool do_trj = ((p.mask & 2u) != 0u);\n"
        "    device float *trj = do_trj ? (traj + ulong(i) * ulong(p.n_steps + 1u) * 3ul) : nullptr;\n"
        "    if (do_trj) { trj[0] = x; trj[1] = y; trj[2] = z; }\n"
        "\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        float rem = p.ds;\n"
        "        for (int sub = 0; sub < 8 && rem > 1e-9f * p.ds; sub++) {\n"
        "            float ox = x, oy = y, oz = z, oxz = xi_z, oq = q, op = p_dyn, ot = tau;\n"
        "            if (use_sm) rk4_sub_g(sm_c, segs, p.dz, p.z_max, rem, xi_x, xi_y, xi_h2, x, y, z, xi_z, q, p_dyn, tau);\n"
        "            else rk4_sub_g(coef4, segs, p.dz, p.z_max, rem, xi_x, xi_y, xi_h2, x, y, z, xi_z, q, p_dyn, tau);\n"
        "            if (z < 0.0f || z > p.z_max) {\n"
        "                float zb = (z < 0.0f) ? 0.0f : p.z_max;\n"
        "                float den = z - oz;\n"
        "                float frac = (fabs(den) > 1e-12f) ? clamp((zb - oz) / den, 0.0f, 1.0f) : 0.0f;\n"
        "                float h1 = rem * frac;\n"
        "                x = ox; y = oy; z = oz; xi_z = oxz; q = oq; p_dyn = op; tau = ot;\n"
        "                if (h1 > 0.0f) {\n"
        "                    if (use_sm) rk4_sub_g(sm_c, segs, p.dz, p.z_max, h1, xi_x, xi_y, xi_h2, x, y, z, xi_z, q, p_dyn, tau);\n"
        "                    else rk4_sub_g(coef4, segs, p.dz, p.z_max, h1, xi_x, xi_y, xi_h2, x, y, z, xi_z, q, p_dyn, tau);\n"
        "                }\n"
        "                z = zb;\n"
        "                if (zb == 0.0f) { if (xi_z < 0.0f) xi_z = -xi_z; n_surf++; refl_amp *= p.refl_surf; }\n"
        "                else { if (xi_z > 0.0f) xi_z = -xi_z; n_bot++; refl_amp *= p.refl_bot; }\n"
        "                rem -= h1;\n"
        "            } else {\n"
        "                rem = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        z = clamp(z, 0.0f, p.z_max);\n"
        "        if (do_trj) {\n"
        "            trj[3u * (step + 1u) + 0u] = x;\n"
        "            trj[3u * (step + 1u) + 1u] = y;\n"
        "            trj[3u * (step + 1u) + 2u] = z;\n"
        "        }\n"
        "    }\n"
        "    float c_end, dc_e, d2c_e;\n"
        "    if (use_sm) eval_spl_g(sm_c, segs, p.dz, p.z_max, z, c_end, dc_e, d2c_e);\n"
        "    else eval_spl_g(coef4, segs, p.dz, p.z_max, z, c_end, dc_e, d2c_e);\n"
        "    float r_horiz = ac_hypot_safe(x - x0, y - y0);\n"
        "    float s_tot = float(p.n_steps) * p.ds;\n"
        "    float q_eff = max(fabs(q), p.q_min);\n"
        "    float r_eff = max(r_horiz, p.q_min);\n"
        "    float cos_eff = max(fabs(cth), 1e-6f);\n"
        "    float spread = sqrt(c_end / c0) * sqrt(cos_eff / r_eff) / sqrt(q_eff);\n"
        "    float att = (p.vol_atten > 0.0f) ? exp(-p.vol_atten * s_tot) : 1.0f;\n"
        "    float amp = refl_amp * att * spread;\n"
        "    float tl_db = (amp > 1e-20f) ? (-20.0f * log10(amp)) : 400.0f;\n"
        "    if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(xi_z) ||\n"
        "        !isfinite(tau) || !isfinite(tl_db)) {\n"
        "        ac_set_flag(st, AC_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    device float *eo = end_state + ulong(i) * 8ul;\n"
        "    eo[0] = x; eo[1] = y; eo[2] = z;\n"
        "    eo[3] = xi_x; eo[4] = xi_y; eo[5] = xi_z;\n"
        "    eo[6] = tau; eo[7] = tl_db;\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        bounces[2u * i + 0u] = n_surf;\n"
        "        bounces[2u * i + 1u] = n_bot;\n"
        "    }\n"
        "    if (p.want_stats != 0u && (n_surf + n_bot) != 0u) {\n"
        "        atomic_fetch_add_explicit(&st->aux_u0, n_surf + n_bot, memory_order_relaxed);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, Precomputed Twiddles & SharedEvent Scratch Pool
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_CHECK_FINITE,
    K_REDUCE_STATS,
    K_REDUCE_AUX,
    K_WRITE_SUMMARY,
    K_KW_VAL_MED,
    K_KW_INIT_BATCH,
    K_KW_ROW_R2C,
    K_KW_2D_COL_GRAD,
    K_KW_2D_ROW_U_R2C,
    K_KW_2D_COL_DIV,
    K_KW_2D_ROW_RHO_P,
    K_KW_INJECT_SRC,
    K_KW_EOS_FIN,
    K_KW_REC_SEN,
    K_KW_COPY_POUT,
    K_KW_3D_FFT_Y,
    K_KW_3D_FFT_Z,
    K_KW_3D_SPEC_OP,
    K_KW_ROW_C2R,
    K_KW_3D_UPD,
    K_KW_3D_SUM_RHO,
    K_BF_VAL,
    K_BF_FUSED,
    K_RIR_VAL_IMGS,
    K_RIR_SYNTH_TILE,
    K_RIR_SCHROEDER,
    K_HOA_VAL_DEC,
    K_HOA_PREP,
    K_HOA_GEMM_MMA,
    K_PE_VAL,
    K_PE_MARCH,
    K_RAY_VAL_SPL,
    K_RAY_TRACE,
    K_COUNT
};

static const char *const k_ac_names[K_COUNT] = {
    "ac_zero_u32",
    "ac_check_finite",
    "ac_reduce_stats",
    "ac_reduce_aux",
    "ac_write_summary",
    "kw_validate_medium",
    "kw_init_batch",
    "kw_row_r2c",
    "kw_2d_col_grad",
    "kw_2d_row_u_step_r2c",
    "kw_2d_col_div",
    "kw_2d_row_rho_p_step",
    "kw_inject_src",
    "kw_eos_finalize",
    "kw_record_sensors",
    "kw_copy_pout",
    "kw_3d_fft_y",
    "kw_3d_fft_z",
    "kw_3d_spec_op",
    "kw_row_c2r",
    "kw_3d_upd_field",
    "kw_3d_sum_rho",
    "bf_validate",
    "bf_scanline_fused",
    "rir_validate_and_imgs",
    "rir_synth_tile",
    "rir_schroeder_mic",
    "hoa_validate_dec",
    "hoa_prep_block",
    "hoa_gemm_mma_fused",
    "pe_validate",
    "pe_march_persistent",
    "ray_validate_and_spline",
    "ray_trace_rk4",
};

typedef struct ac_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso[K_COUNT];
    id<MTLBuffer> tw_c2c;
    id<MTLBuffer> tw_half;
    id<MTLBuffer> tw_dst;
    id<MTLBuffer> dummy;
    struct ac_gpu_cache *next;
} ac_gpu_cache;

static pthread_mutex_t g_ac_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static ac_gpu_cache *g_ac_caches = NULL;

static ac_gpu_cache *get_ac_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_ac_cache_lock);
    for (ac_gpu_cache *it = g_ac_caches; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_ac_cache_lock);
            return it;
        }
    }
    pthread_mutex_unlock(&g_ac_cache_lock);

    NSMutableString *src = [NSMutableString new];
    [src appendString:ac_msl_part1()];
    [src appendString:ac_msl_part2()];
    [src appendString:ac_msl_part3()];
    [src appendString:ac_msl_part4()];
    [src appendString:ac_msl_part5()];

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_0;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal library compilation failed");
        return NULL;
    }

    ac_gpu_cache *c = (ac_gpu_cache *)calloc(1u, sizeof(ac_gpu_cache));
    if (c == NULL) {
        set_msg(msg, msz, "out of memory allocating acoustics pipeline cache");
        return NULL;
    }
    c->registry_id = rid;
    for (uint32_t i = 0u; i < K_COUNT; i++) {
        NSString *fnName = [NSString stringWithUTF8String:k_ac_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fnName];
        if (fn == nil) {
            char buf[128];
            snprintf(buf, sizeof buf, "missing Metal kernel %s", k_ac_names[i]);
            set_msg(msg, msz, buf);
            free(c);
            return NULL;
        }
        id<MTLComputePipelineState> p =
            [dev newComputePipelineStateWithFunction:fn error:&err];
        if (p == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "pipeline creation failed");
            free(c);
            return NULL;
        }
        c->pso[i] = p;
    }

    // Build precomputed C2C, R2C/C2R half-twiddle, and DST-II/III twiddle tables
    c->tw_c2c =
        [dev newBufferWithLength:(NSUInteger)(AC_TW_C2C_TOTAL * 8u)
                         options:MTLResourceStorageModeShared];
    c->tw_half =
        [dev newBufferWithLength:(NSUInteger)(AC_TW_HALF_TOTAL * 8u)
                         options:MTLResourceStorageModeShared];
    c->tw_dst =
        [dev newBufferWithLength:(NSUInteger)(AC_TW_DST_TOTAL * 8u)
                         options:MTLResourceStorageModeShared];
    c->dummy = [dev newBufferWithLength:256u
                                options:MTLResourceStorageModeShared];
    if (c->tw_c2c == nil || c->tw_half == nil || c->tw_dst == nil ||
        c->dummy == nil) {
        set_msg(msg, msz, "failed allocating acoustics twiddle buffers");
        free(c);
        return NULL;
    }
    memset(c->dummy.contents, 0, 256u);

    float *tc = (float *)c->tw_c2c.contents;
    uint32_t off = 0u;
    for (uint32_t m = 4u; m <= 4096u; m <<= 1u) {
        for (uint32_t k = 0u; k < m; k++) {
            double a = -AC_TWO_PI * (double)k / (double)m;
            tc[2u * (off + k) + 0u] = (float)cos(a);
            tc[2u * (off + k) + 1u] = (float)sin(a);
        }
        off += m;
    }
    float *th = (float *)c->tw_half.contents;
    off = 0u;
    for (uint32_t m = 4u; m <= 4096u; m <<= 1u) {
        uint32_t mh = (m >> 1u) + 1u;
        for (uint32_t k = 0u; k < mh; k++) {
            double a = -AC_PI * (double)k / (double)m;
            th[2u * (off + k) + 0u] = (float)cos(a);
            th[2u * (off + k) + 1u] = (float)sin(a);
        }
        off += mh;
    }
    float *td = (float *)c->tw_dst.contents;
    off = 0u;
    for (uint32_t nz = 16u; nz <= 4096u; nz <<= 1u) {
        for (uint32_t m = 0u; m < nz; m++) {
            double a = AC_PI * (double)m / (2.0 * (double)nz);
            td[2u * (off + m) + 0u] = (float)cos(a);
            td[2u * (off + m) + 1u] = (float)sin(a);
        }
        off += nz;
    }

    pthread_mutex_lock(&g_ac_cache_lock);
    for (ac_gpu_cache *it = g_ac_caches; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_ac_cache_lock);
            free(c);
            return it;
        }
    }
    c->next = g_ac_caches;
    g_ac_caches = c;
    pthread_mutex_unlock(&g_ac_cache_lock);
    return c;
}

enum {
    SC_0 = 0,
    SC_1,
    SC_2,
    SC_3,
    SC_4,
    SC_5,
    SC_6,
    SC_7,
    SC_8,
    SC_9,
    SC_10,
    SC_COUNT
};

enum { SH_STAT = 0, SH_COUNT };

@interface BmAcScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmAcScratch
- (int)ensurePrivSlot:(uint32_t)idx
               device:(id<MTLDevice>)dev
                bytes:(size_t)need
{
    if (need == 0u) need = 64u;
    if (need > (size_t)UINT32_MAX) return 0;
    if (_priv[idx] != nil && _priv[idx].length >= need) return 1;
    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)need
                                       options:MTLResourceStorageModePrivate];
    if (b == nil) return 0;
    _priv[idx] = b;
    return 1;
}
- (int)ensureSharedSlot:(uint32_t)idx
                 device:(id<MTLDevice>)dev
                  bytes:(size_t)need
{
    if (need == 0u) need = 64u;
    if (need > (size_t)UINT32_MAX) return 0;
    if (_sh[idx] != nil && _sh[idx].length >= need) return 1;
    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)need
                                       options:MTLResourceStorageModeShared];
    if (b == nil) return 0;
    _sh[idx] = b;
    return 1;
}
@end

@interface BmAcScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmAcScratch *> *_slots;
}
- (BmAcScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmAcScratch *)slot;
@end

@implementation BmAcScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [NSMutableArray new];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmAcScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmAcScratch *picked = nil;
    for (NSUInteger i = 0; i < _slots.count; i++) {
        BmAcScratch *s = _slots[i];
        if (s.doneEvent.signaledValue >= s.doneSig) {
            picked = s;
            [_slots removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;
    BmAcScratch *fresh = [BmAcScratch new];
    fresh.doneEvent = [dev newSharedEvent];
    if (fresh.doneEvent == nil) return nil;
    fresh.doneSig = 0ull;
    if (![fresh ensureSharedSlot:SH_STAT device:dev bytes:sizeof(AcStatHost)]) {
        return nil;
    }
    return fresh;
}
- (void)recycle:(BmAcScratch *)slot
{
    if (slot == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < AC_POOL_KEEP) {
        [_slots addObject:slot];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Shape-Keyed Warm-Clock HETERO Calibration Table
// ---------------------------------------------------------------------------

enum {
    HOP_KWAVE = 0,
    HOP_BF = 1,
    HOP_RIR = 2,
    HOP_HOA = 3,
    HOP_PE = 4,
    HOP_RAY = 5,
    HOP_COUNT = 6
};

#define AC_CAL_SLOTS 16u

typedef struct ac_hetero_track {
    uint64_t key;
    uint32_t calls;
    double frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
} ac_hetero_track;

struct bm_gpu_acoustics {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    ac_gpu_cache *cache;
    BmAcScratchPool *pool;
    bm_acoustics_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    ac_hetero_track cal[HOP_COUNT][AC_CAL_SLOTS];
    uint32_t cal_rr[HOP_COUNT];
};

static pthread_mutex_t g_acoustics_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static ac_gpu_cache *lazy_cache_build(bm_gpu_acoustics *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    ac_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_acoustics_build_lock);
    if (c->cache == NULL) {
        ac_gpu_cache *built = get_ac_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    ac_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_acoustics_build_lock);
    return out;
}

static ac_gpu_cache *lazy_cache_get(const bm_gpu_acoustics *ctx_in)
{
    return lazy_cache_build((bm_gpu_acoustics *)ctx_in, NULL, 0u);
}

static uint64_t ac_shape_key(uint32_t op, uint64_t a, uint64_t b, uint64_t c,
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

static ac_hetero_track *hetero_find_locked(bm_gpu_acoustics *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    ac_hetero_track *tbl = ctx->cal[op];
    for (uint32_t i = 0u; i < AC_CAL_SLOTS; i++) {
        if (tbl[i].key == key) return &tbl[i];
    }
    for (uint32_t i = 0u; i < AC_CAL_SLOTS; i++) {
        if (tbl[i].key == 0ull) {
            memset(&tbl[i], 0, sizeof tbl[i]);
            tbl[i].key = key;
            tbl[i].frac = init_frac;
            return &tbl[i];
        }
    }
    uint32_t idx = ctx->cal_rr[op]++ & (AC_CAL_SLOTS - 1u);
    memset(&tbl[idx], 0, sizeof tbl[idx]);
    tbl[idx].key = key;
    tbl[idx].frac = init_frac;
    return &tbl[idx];
}

static double hetero_choose_frac(bm_gpu_acoustics *ctx, uint32_t op,
                                 uint64_t key, double init_frac,
                                 int *is_probe_out, int *has_override_out)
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
    ac_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
            tr->cpu_alone_ns <= 0.0) {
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
        } else if (tr->frac >= 0.50 || (!cpu_strong && tr->frac >= 0.40)) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac > 0.0 && tr->frac <= 0.30) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == AC_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (AC_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (tr->split_wall_ns <= 0.0) {
            f = (f <= 0.0) ? 1.0 : 0.0;
        } else if (f <= 0.0) {
            f = AC_HETERO_MIN_FRAC;
        } else if (f >= 1.0) {
            f = 0.85;
        }
    } else if ((c & (AC_HETERO_WINDOW - 1u)) == AC_HETERO_ALONE_TICK) {
        if (tr->split_wall_ns > 0.0) {
            if (f >= 0.70 || (!cpu_strong && f >= 0.40)) {
                *is_probe_out = 2;
                f = 1.0;
            } else if (f > 0.0 && f <= 0.25) {
                *is_probe_out = 2;
                f = 0.0;
            }
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_acoustics *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    ac_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
                               : (1.0 - AC_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     AC_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - AC_HETERO_HYSTERESIS)) {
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
                               : (1.0 - AC_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     AC_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - AC_HETERO_HYSTERESIS)) {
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
    double oh = (double)AC_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns + 0.7 * oh;
        if (wall_ns > c_ns * 1.05 && wall_ns > eff_g) eff_g = wall_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * AC_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * AC_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - AC_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           AC_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * AC_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * AC_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - AC_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           AC_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < AC_HETERO_MIN_FRAC) nf = AC_HETERO_MIN_FRAC;
        if (nf > AC_HETERO_MAX_FRAC) nf = AC_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - AC_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - AC_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= AC_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static inline void bind_buf_or_dummy(id<MTLComputeCommandEncoder> enc,
                                     bm_acoustics_buf b, id<MTLBuffer> dummy,
                                     NSUInteger idx)
{
    if (b.buf != NULL) {
        [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off atIndex:idx];
    } else {
        [enc setBuffer:dummy offset:0u atIndex:idx];
    }
}

// ---------------------------------------------------------------------------
// Context Create / Free / Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_acoustics_create(void *device, void *queue,
                                  bm_acoustics_mode mode,
                                  bm_gpu_acoustics **out, char *message,
                                  size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (device == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid device or acoustics mode");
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

    BmAcScratchPool *pool = [[BmAcScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory creating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_acoustics *ctx =
        (bm_gpu_acoustics *)calloc(1u, sizeof(bm_gpu_acoustics));
    if (ctx == NULL) {
        set_msg(message, message_size,
                "out of memory allocating acoustics context");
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
    if (mode != BM_ACOUSTICS_CPU && mode != BM_ACOUSTICS_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_acoustics_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_acoustics_free(bm_gpu_acoustics *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_acoustics_set_split(bm_gpu_acoustics *ctx, float gpu_frac)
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
// PILLAR 1 GPU & HETERO: Single-CB 2D/3D k-Space Nonlinear Westervelt Solver
// ===========================================================================

static bm_status validate_kwave_bufs(
    bm_gpu_acoustics *ctx, bm_acoustics_buf p_init, bm_acoustics_buf u_init,
    bm_acoustics_buf c0, bm_acoustics_buf rho0, bm_acoustics_buf bon_a,
    bm_acoustics_buf src_indices, bm_acoustics_buf src_signal,
    bm_acoustics_buf sensor_indices, bm_acoustics_buf p_out,
    bm_acoustics_buf p_max_out, bm_acoustics_buf sensor_out,
    bm_acoustics_buf summary, const bm_acoustics_kwave_params *params,
    int *any_priv_out)
{
    bm_status st = bm_acoustics_kwave_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t N = (uint64_t)params->nx * params->ny * params->nz;
    const uint64_t nd = params->nz > 1u ? 3ull : 2ull;
    const size_t sz_n = (size_t)(N * sizeof(float));
    const size_t sz_bn = (size_t)((uint64_t)params->batch * N * sizeof(float));
    const size_t sz_u = (size_t)((uint64_t)params->batch * nd * N * sizeof(float));
    const size_t sz_si = (size_t)((uint64_t)params->n_sources * sizeof(uint32_t));
    const size_t sz_ss = (size_t)((uint64_t)params->batch * params->n_sources *
                                  params->n_steps * sizeof(float));
    const size_t sz_ri = (size_t)((uint64_t)params->n_sensors * sizeof(uint32_t));
    const size_t sz_so = (size_t)((uint64_t)params->batch * params->n_sensors *
                                  params->n_steps * sizeof(float));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)p_init.buf, p_init.off,
                     sz_bn) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)c0.buf, c0.off, sz_n) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)rho0.buf, rho0.off,
                     sz_n) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)p_out.buf, p_out.off,
                     sz_bn)) {
        return BM_ERR_ARG;
    }
    if (u_init.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)u_init.buf, u_init.off,
                     sz_u)) {
        return BM_ERR_ARG;
    }
    if (bon_a.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)bon_a.buf, bon_a.off,
                     sz_n)) {
        return BM_ERR_ARG;
    }
    if (params->n_sources > 0u) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)src_indices.buf,
                         src_indices.off, sz_si) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)src_signal.buf,
                         src_signal.off, sz_ss)) {
            return BM_ERR_ARG;
        }
    }
    if (params->n_sensors > 0u) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)sensor_indices.buf,
                         sensor_indices.off, sz_ri) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)sensor_out.buf,
                         sensor_out.off, sz_so)) {
            return BM_ERR_ARG;
        }
    }
    if (p_max_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)p_max_out.buf,
                     p_max_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     AC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ac_mtl_range ins[8] = {
        {(__bridge id<MTLBuffer>)p_init.buf, p_init.off, sz_bn},
        {(__bridge id<MTLBuffer>)u_init.buf, u_init.off,
         u_init.buf != NULL ? sz_u : 0u},
        {(__bridge id<MTLBuffer>)c0.buf, c0.off, sz_n},
        {(__bridge id<MTLBuffer>)rho0.buf, rho0.off, sz_n},
        {(__bridge id<MTLBuffer>)bon_a.buf, bon_a.off,
         bon_a.buf != NULL ? sz_n : 0u},
        {params->n_sources > 0u ? (__bridge id<MTLBuffer>)src_indices.buf : nil,
         src_indices.off, params->n_sources > 0u ? sz_si : 0u},
        {params->n_sources > 0u ? (__bridge id<MTLBuffer>)src_signal.buf : nil,
         src_signal.off, params->n_sources > 0u ? sz_ss : 0u},
        {params->n_sensors > 0u ? (__bridge id<MTLBuffer>)sensor_indices.buf
                                : nil,
         sensor_indices.off, params->n_sensors > 0u ? sz_ri : 0u},
    };
    ac_mtl_range outs[4] = {
        {(__bridge id<MTLBuffer>)p_out.buf, p_out.off, sz_bn},
        {(__bridge id<MTLBuffer>)p_max_out.buf, p_max_out.off,
         p_max_out.buf != NULL ? sz_bn : 0u},
        {params->n_sensors > 0u ? (__bridge id<MTLBuffer>)sensor_out.buf : nil,
         sensor_out.off, params->n_sensors > 0u ? sz_so : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? AC_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 8u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = is_private_buf((__bridge id<MTLBuffer>)p_init.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)u_init.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)c0.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)rho0.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)bon_a.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)p_out.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)p_max_out.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)summary.buf);
        if (params->n_sources > 0u) {
            priv = priv ||
                   is_private_buf((__bridge id<MTLBuffer>)src_indices.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)src_signal.buf);
        }
        if (params->n_sensors > 0u) {
            priv = priv ||
                   is_private_buf((__bridge id<MTLBuffer>)sensor_indices.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)sensor_out.buf);
        }
        *any_priv_out = priv;
    }
    return BM_OK;
}

static void kw_row_cfg(uint32_t m_x, uint32_t *rows_tg, uint32_t *t_row)
{
    if (m_x <= 64u) {
        *rows_tg = 4u;
        *t_row = 32u;
    } else if (m_x == 128u) {
        *rows_tg = 2u;
        *t_row = 32u;
    } else if (m_x == 256u) {
        *rows_tg = 2u;
        *t_row = 64u;
    } else {
        *rows_tg = 1u;
        *t_row = 128u;
    }
}

static void kw_col_cfg(uint32_t ny, uint32_t *k_cols, uint32_t *t_col)
{
    if (ny <= 256u) {
        *k_cols = 4u;
        *t_col = 32u;
    } else if (ny == 512u) {
        *k_cols = 2u;
        *t_col = 64u;
    } else {
        *k_cols = 1u;
        *t_col = 128u;
    }
}

static bm_status kwave_encode_core(
    bm_gpu_acoustics *ctx, id<MTLCommandBuffer> cb, BmAcScratch *sc,
    bm_acoustics_buf p_init, bm_acoustics_buf u_init, bm_acoustics_buf c0,
    bm_acoustics_buf rho0, bm_acoustics_buf bon_a, bm_acoustics_buf src_indices,
    bm_acoustics_buf src_signal, bm_acoustics_buf sensor_indices,
    bm_acoustics_buf p_out, bm_acoustics_buf p_max_out,
    bm_acoustics_buf sensor_out, bm_acoustics_buf summary,
    const bm_acoustics_kwave_params *params, uint32_t b0, uint32_t b1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const uint32_t nxh = (nx >> 1u) + 1u, m_x = nx >> 1u;
    const uint32_t is3d = nz > 1u ? 1u : 0u;
    const uint32_t nd = is3d ? 3u : 2u;
    const size_t N = (size_t)nx * ny * nz;
    const size_t Nc = (size_t)nxh * ny * nz;
    const size_t sz_n = N * sizeof(float);
    const size_t sz_c = Nc * 2u * sizeof(float);
    const size_t sz_pml = (size_t)(2u * (nx + ny + nz)) * sizeof(float);

    // Pre-allocate ALL scratch buffers before opening compute encoder
    const size_t total_sc =
        sz_n + nd * sz_n + nd * sz_n + sz_n + sz_pml + 5u * sz_c + sz_n;
    if (total_sc > AC_SCRATCH_MAX_TOTAL) return BM_ERR_MEMORY;
    if (![sc ensurePrivSlot:SC_0 device:ctx->dev bytes:sz_n] ||       // pcur
        ![sc ensurePrivSlot:SC_1 device:ctx->dev bytes:nd * sz_n] ||  // u_buf
        ![sc ensurePrivSlot:SC_2 device:ctx->dev bytes:nd * sz_n] ||  // rho_buf
        ![sc ensurePrivSlot:SC_3 device:ctx->dev bytes:sz_n] ||       // dabs_real / rho_prev
        ![sc ensurePrivSlot:SC_4 device:ctx->dev bytes:sz_pml] ||     // pml_buf
        ![sc ensurePrivSlot:SC_5 device:ctx->dev bytes:sz_c] ||       // spec_0 (P_row / UX_row)
        ![sc ensurePrivSlot:SC_6 device:ctx->dev bytes:sz_c] ||       // spec_1 (DPX_row / DUX_row)
        ![sc ensurePrivSlot:SC_7 device:ctx->dev bytes:sz_c] ||       // spec_2 (DPY_row / DUY_row)
        ![sc ensurePrivSlot:SC_8 device:ctx->dev bytes:sz_c] ||       // spec_3 (UY_row)
        ![sc ensurePrivSlot:SC_9 device:ctx->dev bytes:sz_n] ||       // deriv_tmp (3D)
        ![sc ensurePrivSlot:SC_10 device:ctx->dev bytes:sz_c]) {      // spec_4 (DABS_row)
        return BM_ERR_MEMORY;
    }

    uint32_t rows_tg = 1u, t_row = 32u, k_cols = 1u, t_col = 32u;
    kw_row_cfg(m_x, &rows_tg, &t_row);
    kw_col_cfg(ny, &k_cols, &t_col);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy;
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> tw_c2c = lazy_cache_get(ctx)->tw_c2c;
    id<MTLBuffer> tw_half = lazy_cache_get(ctx)->tw_half;

    // 1. Zero shared status struct on GPU
    uint32_t stat_u32 = (uint32_t)(sizeof(AcStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_u32 length:sizeof stat_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AcKwP kp;
    memset(&kp, 0, sizeof kp);
    kp.batch = params->batch;
    kp.nx = nx; kp.ny = ny; kp.nz = nz;
    kp.nxh = nxh; kp.m_x = m_x;
    kp.n_steps = params->n_steps;
    kp.n_sources = params->n_sources;
    kp.n_sensors = params->n_sensors;
    kp.pml_size = params->pml_size;
    kp.b0 = b0; kp.b1 = b1;
    kp.mask = (u_init.buf != NULL ? 1u : 0u) | (bon_a.buf != NULL ? 2u : 0u) |
              (p_max_out.buf != NULL ? 4u : 0u);
    kp.rows_per_tg = rows_tg;
    kp.k_cols = k_cols;
    kp.tw_x_c2c = tw_c2c_off_for(m_x);
    kp.tw_x_half = tw_half_off_for(m_x);
    kp.tw_y_c2c = tw_c2c_off_for(ny);
    kp.tw_z_c2c = is3d ? tw_c2c_off_for(nz) : 0u;
    kp.want_stats = want_stats ? 1u : 0u;
    kp.dx = params->dx; kp.dy = params->dy; kp.dz = params->dz;
    kp.dt = params->dt; kp.c_ref = params->c_ref;
    kp.pml_alpha = params->pml_alpha;
    kp.alpha_coeff = params->alpha_coeff;
    kp.alpha_power = params->alpha_power;

    // 2. Validate medium & build PML tables
    uint32_t tgs_val = div_up((uint32_t)N, 256u);
    if (tgs_val > 1024u) tgs_val = 1024u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_VAL_MED]];
    bind_buf_or_dummy(enc, c0, dummy, 0);
    bind_buf_or_dummy(enc, rho0, dummy, 1);
    bind_buf_or_dummy(enc, bon_a, dummy, 2);
    bind_buf_or_dummy(enc, params->n_sources > 0u ? src_indices : (bm_acoustics_buf){NULL, 0}, dummy, 3);
    bind_buf_or_dummy(enc, params->n_sensors > 0u ? sensor_indices : (bm_acoustics_buf){NULL, 0}, dummy, 4);
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:5];
    [enc setBuffer:st_buf offset:0u atIndex:6];
    [enc setBytes:&kp length:sizeof kp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(tgs_val, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    const uint32_t tgs_r = div_up(ny * nz, rows_tg);
    const uint32_t T_row = rows_tg * t_row;
    const size_t sm_row1 = (size_t)rows_tg * m_x * 8u;
    const size_t sm_row2 = 2u * sm_row1;
    const uint32_t tgs_c = div_up(nxh, k_cols);
    const uint32_t T_col = k_cols * t_col;
    const size_t sm_col2 = 2u * (size_t)k_cols * ny * 8u;
    const int do_frac =
        (params->alpha_coeff > 0.0f && fabsf(params->alpha_power - 2.0f) > 1e-6f);

    for (uint32_t b = b0; b < b1; b++) {
        kp.cur_b = b;
        // Initialize batch state
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_INIT_BATCH]];
        bind_buf_or_dummy(enc, p_init, dummy, 0);
        bind_buf_or_dummy(enc, u_init, dummy, 1);
        bind_buf_or_dummy(enc, c0, dummy, 2);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:5];
        bind_buf_or_dummy(enc, p_max_out, dummy, 6);
        [enc setBuffer:st_buf offset:0u atIndex:7];
        [enc setBytes:&kp length:sizeof kp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_val, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (!is3d) {
            // Initial R2C(pcur) -> SC_5 (P_row)
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_ROW_R2C]];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
            [enc setBuffer:tw_c2c offset:0u atIndex:2];
            [enc setBuffer:tw_half offset:0u atIndex:3];
            [enc setBuffer:st_buf offset:0u atIndex:4];
            [enc setBytes:&kp length:sizeof kp atIndex:5];
            [enc setThreadgroupMemoryLength:sm_row1 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];

            for (uint32_t step = 0u; step < params->n_steps; step++) {
                kp.cur_step = step;
                kp.do_r2c_next =
                    (params->n_sources == 0u && step + 1u < params->n_steps) ? 1u
                                                                             : 0u;

                // Dispatch 1: kw_2d_col_grad (SC_5 -> SC_6 DPX, SC_7 DPY)
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_2D_COL_GRAD]];
                [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:2];
                [enc setBuffer:tw_c2c offset:0u atIndex:3];
                [enc setBuffer:st_buf offset:0u atIndex:4];
                [enc setBytes:&kp length:sizeof kp atIndex:5];
                [enc setThreadgroupMemoryLength:sm_col2 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_c, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(T_col, 1, 1)];

                // Dispatch 2: kw_2d_row_u_step_r2c (SC_6, SC_7 -> SC_5 UX, SC_8 UY)
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_2D_ROW_U_R2C]];
                [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
                bind_buf_or_dummy(enc, rho0, dummy, 3);
                [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:4];
                [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:5];
                [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:6];
                [enc setBuffer:tw_c2c offset:0u atIndex:7];
                [enc setBuffer:tw_half offset:0u atIndex:8];
                [enc setBuffer:st_buf offset:0u atIndex:9];
                [enc setBytes:&kp length:sizeof kp atIndex:10];
                [enc setThreadgroupMemoryLength:sm_row1 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 2, 1)
                    threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];

                // Dispatch 3: kw_2d_col_div (SC_5 UX, SC_8 UY -> SC_6 DUX, SC_7 DUY, SC_10 DABS)
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_2D_COL_DIV]];
                [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:3];
                [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:4];
                [enc setBuffer:tw_c2c offset:0u atIndex:5];
                [enc setBuffer:st_buf offset:0u atIndex:6];
                [enc setBytes:&kp length:sizeof kp atIndex:7];
                [enc setThreadgroupMemoryLength:sm_col2 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_c, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(T_col, 1, 1)];

                // Dispatch 4: kw_2d_row_rho_p_step (SC_6 DUX, SC_7 DUY, SC_10 DABS -> SC_5 P_row)
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_2D_ROW_RHO_P]];
                [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:3];
                [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:4];
                bind_buf_or_dummy(enc, p_max_out, dummy, 5);
                [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:6];
                bind_buf_or_dummy(enc, c0, dummy, 7);
                bind_buf_or_dummy(enc, rho0, dummy, 8);
                bind_buf_or_dummy(enc, bon_a, dummy, 9);
                [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:10];
                [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:11];
                [enc setBuffer:tw_c2c offset:0u atIndex:12];
                [enc setBuffer:tw_half offset:0u atIndex:13];
                [enc setBuffer:st_buf offset:0u atIndex:14];
                [enc setBytes:&kp length:sizeof kp atIndex:15];
                [enc setThreadgroupMemoryLength:sm_row2 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];

                if (params->n_sources > 0u) {
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_INJECT_SRC]];
                    bind_buf_or_dummy(enc, src_indices, dummy, 0);
                    bind_buf_or_dummy(enc, src_signal, dummy, 1);
                    bind_buf_or_dummy(enc, c0, dummy, 2);
                    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:3];
                    [enc setBuffer:st_buf offset:0u atIndex:4];
                    [enc setBytes:&kp length:sizeof kp atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_EOS_FIN]];
                    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
                    bind_buf_or_dummy(enc, c0, dummy, 1);
                    bind_buf_or_dummy(enc, rho0, dummy, 2);
                    bind_buf_or_dummy(enc, bon_a, dummy, 3);
                    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:4];
                    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];
                    bind_buf_or_dummy(enc, p_max_out, dummy, 6);
                    [enc setBuffer:st_buf offset:0u atIndex:7];
                    [enc setBytes:&kp length:sizeof kp atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_val, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (step + 1u < params->n_steps) {
                        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_ROW_R2C]];
                        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
                        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
                        [enc setBuffer:tw_c2c offset:0u atIndex:2];
                        [enc setBuffer:tw_half offset:0u atIndex:3];
                        [enc setBuffer:st_buf offset:0u atIndex:4];
                        [enc setBytes:&kp length:sizeof kp atIndex:5];
                        [enc setThreadgroupMemoryLength:sm_row1 atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];
                    }
                }
                if (params->n_sensors > 0u) {
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_REC_SEN]];
                    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
                    bind_buf_or_dummy(enc, sensor_indices, dummy, 1);
                    bind_buf_or_dummy(enc, sensor_out, dummy, 2);
                    [enc setBuffer:st_buf offset:0u atIndex:3];
                    [enc setBytes:&kp length:sizeof kp atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(params->n_sensors, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(
                            params->n_sensors < 64u ? params->n_sensors : 64u,
                            1, 1)];
                }
            }
        } else {
            // 3D k-space pseudospectral loop inside the same single CB
            const uint32_t Ty3 = ny <= 64u ? 32u : (ny <= 512u ? 64u : 128u);
            const uint32_t Tz3 = nz <= 64u ? 32u : 64u;
            const uint32_t inv0 = 0u, inv1 = 1u;
            MTLSize spec_grid = MTLSizeMake(nxh, ny, nz);
            MTLSize spec_tg = MTLSizeMake(nxh < 8u ? nxh : 8u,
                                          ny < 8u ? ny : 8u,
                                          nz < 4u ? nz : 4u);
            MTLSize real_grid = MTLSizeMake(nx, ny, nz);
            MTLSize real_tg = MTLSizeMake(nx < 8u ? nx : 8u, ny < 8u ? ny : 8u,
                                          nz < 4u ? nz : 4u);
            for (uint32_t step = 0u; step < params->n_steps; step++) {
                kp.cur_step = step;
                // Forward 3D R2C(pcur) -> SC_5
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_ROW_R2C]];
                [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
                [enc setBuffer:tw_c2c offset:0u atIndex:2];
                [enc setBuffer:tw_half offset:0u atIndex:3];
                [enc setBuffer:st_buf offset:0u atIndex:4];
                [enc setBytes:&kp length:sizeof kp atIndex:5];
                [enc setThreadgroupMemoryLength:sm_row1 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];

                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Y]];
                [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
                [enc setBuffer:tw_c2c offset:0u atIndex:1];
                [enc setBuffer:st_buf offset:0u atIndex:2];
                [enc setBytes:&kp length:sizeof kp atIndex:3];
                [enc setBytes:&inv0 length:sizeof inv0 atIndex:4];
                [enc setThreadgroupMemoryLength:(size_t)ny * 8u atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(nxh, nz, 1)
                    threadsPerThreadgroup:MTLSizeMake(Ty3, 1, 1)];

                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Z]];
                [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
                [enc setBuffer:tw_c2c offset:0u atIndex:1];
                [enc setBuffer:st_buf offset:0u atIndex:2];
                [enc setBytes:&kp length:sizeof kp atIndex:3];
                [enc setBytes:&inv0 length:sizeof inv0 atIndex:4];
                [enc setThreadgroupMemoryLength:(size_t)nz * 8u atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(nxh, ny, 1)
                    threadsPerThreadgroup:MTLSizeMake(Tz3, 1, 1)];

                // Update u_x, u_y, u_z
                for (uint32_t ax = 0u; ax < 3u; ax++) {
                    uint32_t am = ax;
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_SPEC_OP]];
                    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
                    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
                    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:2];
                    [enc setBuffer:st_buf offset:0u atIndex:3];
                    [enc setBytes:&kp length:sizeof kp atIndex:4];
                    [enc setBytes:&am length:sizeof am atIndex:5];
                    [enc dispatchThreads:spec_grid threadsPerThreadgroup:spec_tg];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Z]];
                    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
                    [enc setBuffer:tw_c2c offset:0u atIndex:1];
                    [enc setBuffer:st_buf offset:0u atIndex:2];
                    [enc setBytes:&kp length:sizeof kp atIndex:3];
                    [enc setBytes:&inv1 length:sizeof inv1 atIndex:4];
                    [enc setThreadgroupMemoryLength:(size_t)nz * 8u atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nxh, ny, 1)
                        threadsPerThreadgroup:MTLSizeMake(Tz3, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Y]];
                    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
                    [enc setBuffer:tw_c2c offset:0u atIndex:1];
                    [enc setBuffer:st_buf offset:0u atIndex:2];
                    [enc setBytes:&kp length:sizeof kp atIndex:3];
                    [enc setBytes:&inv1 length:sizeof inv1 atIndex:4];
                    [enc setThreadgroupMemoryLength:(size_t)ny * 8u atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nxh, nz, 1)
                        threadsPerThreadgroup:MTLSizeMake(Ty3, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_ROW_C2R]];
                    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
                    [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:1];
                    [enc setBuffer:tw_c2c offset:0u atIndex:2];
                    [enc setBuffer:tw_half offset:0u atIndex:3];
                    [enc setBuffer:st_buf offset:0u atIndex:4];
                    [enc setBytes:&kp length:sizeof kp atIndex:5];
                    [enc setThreadgroupMemoryLength:sm_row1 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_UPD]];
                    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
                    [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:1];
                    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:2];
                    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
                    bind_buf_or_dummy(enc, rho0, dummy, 4);
                    bind_buf_or_dummy(enc, bon_a, dummy, 5);
                    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:6];
                    [enc setBuffer:st_buf offset:0u atIndex:7];
                    [enc setBytes:&kp length:sizeof kp atIndex:8];
                    [enc setBytes:&am length:sizeof am atIndex:9];
                    [enc dispatchThreads:real_grid threadsPerThreadgroup:real_tg];
                }

                // Snapshot total rho_prev into SC_0 (pcur temp)
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_SUM_RHO]];
                [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
                [enc setBuffer:st_buf offset:0u atIndex:2];
                [enc setBytes:&kp length:sizeof kp atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_val, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Update rho_x, rho_y, rho_z
                for (uint32_t ax = 0u; ax < 3u; ax++) {
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_ROW_R2C]];
                    [enc setBuffer:sc->_priv[SC_1] offset:(NSUInteger)(ax * sz_n) atIndex:0];
                    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
                    [enc setBuffer:tw_c2c offset:0u atIndex:2];
                    [enc setBuffer:tw_half offset:0u atIndex:3];
                    [enc setBuffer:st_buf offset:0u atIndex:4];
                    [enc setBytes:&kp length:sizeof kp atIndex:5];
                    [enc setThreadgroupMemoryLength:sm_row1 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Y]];
                    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
                    [enc setBuffer:tw_c2c offset:0u atIndex:1];
                    [enc setBuffer:st_buf offset:0u atIndex:2];
                    [enc setBytes:&kp length:sizeof kp atIndex:3];
                    [enc setBytes:&inv0 length:sizeof inv0 atIndex:4];
                    [enc setThreadgroupMemoryLength:(size_t)ny * 8u atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nxh, nz, 1)
                        threadsPerThreadgroup:MTLSizeMake(Ty3, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Z]];
                    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
                    [enc setBuffer:tw_c2c offset:0u atIndex:1];
                    [enc setBuffer:st_buf offset:0u atIndex:2];
                    [enc setBytes:&kp length:sizeof kp atIndex:3];
                    [enc setBytes:&inv0 length:sizeof inv0 atIndex:4];
                    [enc setThreadgroupMemoryLength:(size_t)nz * 8u atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nxh, ny, 1)
                        threadsPerThreadgroup:MTLSizeMake(Tz3, 1, 1)];

                    uint32_t am = ax | 4u | (do_frac ? 8u : 0u);
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_SPEC_OP]];
                    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
                    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
                    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:2];
                    [enc setBuffer:st_buf offset:0u atIndex:3];
                    [enc setBytes:&kp length:sizeof kp atIndex:4];
                    [enc setBytes:&am length:sizeof am atIndex:5];
                    [enc dispatchThreads:spec_grid threadsPerThreadgroup:spec_tg];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Z]];
                    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
                    [enc setBuffer:tw_c2c offset:0u atIndex:1];
                    [enc setBuffer:st_buf offset:0u atIndex:2];
                    [enc setBytes:&kp length:sizeof kp atIndex:3];
                    [enc setBytes:&inv1 length:sizeof inv1 atIndex:4];
                    [enc setThreadgroupMemoryLength:(size_t)nz * 8u atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nxh, ny, 1)
                        threadsPerThreadgroup:MTLSizeMake(Tz3, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Y]];
                    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
                    [enc setBuffer:tw_c2c offset:0u atIndex:1];
                    [enc setBuffer:st_buf offset:0u atIndex:2];
                    [enc setBytes:&kp length:sizeof kp atIndex:3];
                    [enc setBytes:&inv1 length:sizeof inv1 atIndex:4];
                    [enc setThreadgroupMemoryLength:(size_t)ny * 8u atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nxh, nz, 1)
                        threadsPerThreadgroup:MTLSizeMake(Ty3, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_ROW_C2R]];
                    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
                    [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:1];
                    [enc setBuffer:tw_c2c offset:0u atIndex:2];
                    [enc setBuffer:tw_half offset:0u atIndex:3];
                    [enc setBuffer:st_buf offset:0u atIndex:4];
                    [enc setBytes:&kp length:sizeof kp atIndex:5];
                    [enc setThreadgroupMemoryLength:sm_row1 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];

                    uint32_t ak = ax | 4u |
                                  ((params->alpha_coeff > 0.0f && !do_frac) ? 8u
                                                                            : 0u);
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_UPD]];
                    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
                    [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:1];
                    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
                    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
                    bind_buf_or_dummy(enc, rho0, dummy, 4);
                    bind_buf_or_dummy(enc, bon_a, dummy, 5);
                    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:6];
                    [enc setBuffer:st_buf offset:0u atIndex:7];
                    [enc setBytes:&kp length:sizeof kp atIndex:8];
                    [enc setBytes:&ak length:sizeof ak atIndex:9];
                    [enc dispatchThreads:real_grid threadsPerThreadgroup:real_tg];
                }
                if (do_frac) {
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Z]];
                    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:0];
                    [enc setBuffer:tw_c2c offset:0u atIndex:1];
                    [enc setBuffer:st_buf offset:0u atIndex:2];
                    [enc setBytes:&kp length:sizeof kp atIndex:3];
                    [enc setBytes:&inv1 length:sizeof inv1 atIndex:4];
                    [enc setThreadgroupMemoryLength:(size_t)nz * 8u atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nxh, ny, 1)
                        threadsPerThreadgroup:MTLSizeMake(Tz3, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_3D_FFT_Y]];
                    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:0];
                    [enc setBuffer:tw_c2c offset:0u atIndex:1];
                    [enc setBuffer:st_buf offset:0u atIndex:2];
                    [enc setBytes:&kp length:sizeof kp atIndex:3];
                    [enc setBytes:&inv1 length:sizeof inv1 atIndex:4];
                    [enc setThreadgroupMemoryLength:(size_t)ny * 8u atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nxh, nz, 1)
                        threadsPerThreadgroup:MTLSizeMake(Ty3, 1, 1)];

                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_ROW_C2R]];
                    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:0];
                    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:1];
                    [enc setBuffer:tw_c2c offset:0u atIndex:2];
                    [enc setBuffer:tw_half offset:0u atIndex:3];
                    [enc setBuffer:st_buf offset:0u atIndex:4];
                    [enc setBytes:&kp length:sizeof kp atIndex:5];
                    [enc setThreadgroupMemoryLength:sm_row1 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_r, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(T_row, 1, 1)];
                }
                if (params->n_sources > 0u) {
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_INJECT_SRC]];
                    bind_buf_or_dummy(enc, src_indices, dummy, 0);
                    bind_buf_or_dummy(enc, src_signal, dummy, 1);
                    bind_buf_or_dummy(enc, c0, dummy, 2);
                    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:3];
                    [enc setBuffer:st_buf offset:0u atIndex:4];
                    [enc setBytes:&kp length:sizeof kp atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_EOS_FIN]];
                [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
                bind_buf_or_dummy(enc, c0, dummy, 1);
                bind_buf_or_dummy(enc, rho0, dummy, 2);
                bind_buf_or_dummy(enc, bon_a, dummy, 3);
                [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:4];
                [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];
                bind_buf_or_dummy(enc, p_max_out, dummy, 6);
                [enc setBuffer:st_buf offset:0u atIndex:7];
                [enc setBytes:&kp length:sizeof kp atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_val, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (params->n_sensors > 0u) {
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_REC_SEN]];
                    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
                    bind_buf_or_dummy(enc, sensor_indices, dummy, 1);
                    bind_buf_or_dummy(enc, sensor_out, dummy, 2);
                    [enc setBuffer:st_buf offset:0u atIndex:3];
                    [enc setBytes:&kp length:sizeof kp atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(params->n_sensors, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(
                            params->n_sensors < 64u ? params->n_sensors : 64u,
                            1, 1)];
                }
            }
        }

        // Copy pcur -> p_out[b]
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KW_COPY_POUT]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        bind_buf_or_dummy(enc, p_out, dummy, 1);
        [enc setBuffer:st_buf offset:0u atIndex:2];
        [enc setBytes:&kp length:sizeof kp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_val, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (want_stats) {
        uint32_t n_el = (uint32_t)((b1 - b0) * N);
        uint32_t rmode = 0u;
        bm_acoustics_buf psub = {p_out.buf, p_out.off + (size_t)b0 * sz_n};
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_STATS]];
        bind_buf_or_dummy(enc, psub, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&n_el length:sizeof n_el atIndex:2];
        [enc setBytes:&rmode length:sizeof rmode atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (p_max_out.buf != NULL) {
            uint32_t amode = 0u;
            float asc = 1.0f;
            bm_acoustics_buf pmsub = {p_max_out.buf,
                                      p_max_out.off + (size_t)b0 * sz_n};
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_AUX]];
            bind_buf_or_dummy(enc, pmsub, dummy, 0);
            [enc setBuffer:st_buf offset:0u atIndex:1];
            [enc setBytes:&n_el length:sizeof n_el atIndex:2];
            [enc setBytes:&amode length:sizeof amode atIndex:3];
            [enc setBytes:&asc length:sizeof asc atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_acoustics_kwave_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf p_init,
    bm_acoustics_buf u_init, bm_acoustics_buf c0, bm_acoustics_buf rho0,
    bm_acoustics_buf bon_a, bm_acoustics_buf src_indices,
    bm_acoustics_buf src_signal, bm_acoustics_buf sensor_indices,
    bm_acoustics_buf p_out, bm_acoustics_buf p_max_out,
    bm_acoustics_buf sensor_out, bm_acoustics_buf summary,
    const bm_acoustics_kwave_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_kwave_bufs(
        ctx, p_init, u_init, c0, rho0, bon_a, src_indices, src_signal,
        sensor_indices, p_out, p_max_out, sensor_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = kwave_encode_core(ctx, mcb, sc, p_init, u_init, c0, rho0, bon_a,
                           src_indices, src_signal, sensor_indices, p_out,
                           p_max_out, sensor_out, summary, params, 0u,
                           params->batch, summary.buf != NULL);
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

bm_status bm_gpu_acoustics_kwave_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf p_init, bm_acoustics_buf u_init,
    bm_acoustics_buf c0, bm_acoustics_buf rho0, bm_acoustics_buf bon_a,
    bm_acoustics_buf src_indices, bm_acoustics_buf src_signal,
    bm_acoustics_buf sensor_indices, bm_acoustics_buf p_out,
    bm_acoustics_buf p_max_out, bm_acoustics_buf sensor_out,
    const bm_acoustics_kwave_params *params, bm_acoustics_info *info)
{
    int any_priv = 0;
    bm_acoustics_buf null_buf = {NULL, 0u};
    bm_status st = validate_kwave_bufs(
        ctx, p_init, u_init, c0, rho0, bon_a, src_indices, src_signal,
        sensor_indices, p_out, p_max_out, sensor_out, null_buf, params,
        &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_ACOUSTICS_CPU || ctx->mode == BM_ACOUSTICS_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_acoustics_mode eff = ctx->mode;
    if (eff == BM_ACOUSTICS_AUTO) {
        eff = any_priv ? BM_ACOUSTICS_GPU
                       : (params->batch >= 4u ? BM_ACOUSTICS_HETERO
                                              : BM_ACOUSTICS_GPU);
    }
    if (eff == BM_ACOUSTICS_CPU) {
        return bm_cpu_acoustics_kwave_f32(
            shared_f32_ro(p_init), shared_f32_ro(u_init), shared_f32_ro(c0),
            shared_f32_ro(rho0), shared_f32_ro(bon_a),
            params->n_sources > 0u ? shared_u32_ro(src_indices) : NULL,
            params->n_sources > 0u ? shared_f32_ro(src_signal) : NULL,
            params->n_sensors > 0u ? shared_u32_ro(sensor_indices) : NULL,
            shared_f32_rw(p_out), shared_f32_rw(p_max_out),
            params->n_sensors > 0u ? shared_f32_rw(sensor_out) : NULL, params,
            info);
    }

    const uint32_t B = params->batch;
    const uint64_t N = (uint64_t)params->nx * params->ny * params->nz;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.75;
    if (eff == BM_ACOUSTICS_HETERO && B > 1u) {
        key = ac_shape_key(HOP_KWAVE, B, N, params->n_steps, params->nz);
        double frac = hetero_choose_frac(ctx, HOP_KWAVE, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_acoustics_kwave_f32(
                shared_f32_ro(p_init), shared_f32_ro(u_init), shared_f32_ro(c0),
                shared_f32_ro(rho0), shared_f32_ro(bon_a),
                params->n_sources > 0u ? shared_u32_ro(src_indices) : NULL,
                params->n_sources > 0u ? shared_f32_ro(src_signal) : NULL,
                params->n_sensors > 0u ? shared_u32_ro(sensor_indices) : NULL,
                shared_f32_rw(p_out), shared_f32_rw(p_max_out),
                params->n_sensors > 0u ? shared_f32_rw(sensor_out) : NULL,
                params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_KWAVE, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            ac_out_stride outs[3] = {
                {p_out, N * 4ull},
                {p_max_out, N * 4ull},
                {params->n_sensors > 0u ? sensor_out : null_buf,
                 (uint64_t)params->n_sensors * params->n_steps * 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 3u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = kwave_encode_core(ctx, cb, sc, p_init, u_init, c0, rho0, bon_a,
                           src_indices, src_signal, sensor_indices, p_out,
                           p_max_out, sensor_out, null_buf, params, 0u, split,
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
        cst = bm_acoustics_cpu_kwave_range(
            shared_f32_ro(p_init), shared_f32_ro(u_init), shared_f32_ro(c0),
            shared_f32_ro(rho0), shared_f32_ro(bon_a),
            params->n_sources > 0u ? shared_u32_ro(src_indices) : NULL,
            params->n_sources > 0u ? shared_f32_ro(src_signal) : NULL,
            params->n_sensors > 0u ? shared_u32_ro(sensor_indices) : NULL,
            shared_f32_rw(p_out), shared_f32_rw(p_max_out),
            params->n_sensors > 0u ? shared_f32_rw(sensor_out) : NULL, params,
            split, B, info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > AC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AcStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_ACOUSTICS_HETERO && B > 1u && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_KWAVE, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = params->n_steps;
        info->counts[0] = B;
        info->counts[1] = params->nx;
        info->counts[2] = params->ny;
        info->counts[3] = params->nz;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = fmax((double)hs.aux, caux);
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)B * N);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2 GPU & HETERO: Medical Ultrasound DAS + Coherence-Factor Beamformer
// ===========================================================================

static bm_status validate_bf_bufs(
    bm_gpu_acoustics *ctx, bm_acoustics_buf rf_data, bm_acoustics_buf elem_x,
    bm_acoustics_buf elem_z, bm_acoustics_buf grid_x, bm_acoustics_buf grid_z,
    bm_acoustics_buf rf_out, bm_acoustics_buf env_out,
    bm_acoustics_buf bmode_out, bm_acoustics_buf cf_out,
    bm_acoustics_buf summary, const bm_acoustics_ultrasound_bf_params *params,
    int *any_priv_out)
{
    bm_status st = bm_acoustics_ultrasound_bf_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t npix = (uint64_t)params->nx_img * params->nz_img;
    const size_t sz_rf = (size_t)((uint64_t)params->batch * params->n_elements *
                                  params->n_samples * sizeof(float));
    const size_t sz_el = (size_t)((uint64_t)params->n_elements * sizeof(float));
    const size_t sz_gx = (size_t)((uint64_t)params->nx_img * sizeof(float));
    const size_t sz_gz = (size_t)((uint64_t)params->nz_img * sizeof(float));
    const size_t sz_img =
        (size_t)((uint64_t)params->batch * npix * sizeof(float));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)rf_data.buf, rf_data.off,
                     sz_rf) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)elem_x.buf, elem_x.off,
                     sz_el) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)elem_z.buf, elem_z.off,
                     sz_el) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)grid_x.buf, grid_x.off,
                     sz_gx) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)grid_z.buf, grid_z.off,
                     sz_gz) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)rf_out.buf, rf_out.off,
                     sz_img)) {
        return BM_ERR_ARG;
    }
    if (env_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)env_out.buf, env_out.off,
                     sz_img)) {
        return BM_ERR_ARG;
    }
    if (bmode_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)bmode_out.buf,
                     bmode_out.off, sz_img)) {
        return BM_ERR_ARG;
    }
    if (cf_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cf_out.buf, cf_out.off,
                     sz_img)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     AC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ac_mtl_range ins[5] = {
        {(__bridge id<MTLBuffer>)rf_data.buf, rf_data.off, sz_rf},
        {(__bridge id<MTLBuffer>)elem_x.buf, elem_x.off, sz_el},
        {(__bridge id<MTLBuffer>)elem_z.buf, elem_z.off, sz_el},
        {(__bridge id<MTLBuffer>)grid_x.buf, grid_x.off, sz_gx},
        {(__bridge id<MTLBuffer>)grid_z.buf, grid_z.off, sz_gz},
    };
    ac_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)rf_out.buf, rf_out.off, sz_img},
        {(__bridge id<MTLBuffer>)env_out.buf, env_out.off,
         env_out.buf != NULL ? sz_img : 0u},
        {(__bridge id<MTLBuffer>)bmode_out.buf, bmode_out.off,
         bmode_out.buf != NULL ? sz_img : 0u},
        {(__bridge id<MTLBuffer>)cf_out.buf, cf_out.off,
         cf_out.buf != NULL ? sz_img : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? AC_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf((__bridge id<MTLBuffer>)rf_data.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)elem_x.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)elem_z.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)grid_x.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)grid_z.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)rf_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)env_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)bmode_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)cf_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status bf_encode_core(
    bm_gpu_acoustics *ctx, id<MTLCommandBuffer> cb, BmAcScratch *sc,
    bm_acoustics_buf rf_data, bm_acoustics_buf elem_x, bm_acoustics_buf elem_z,
    bm_acoustics_buf grid_x, bm_acoustics_buf grid_z, bm_acoustics_buf rf_out,
    bm_acoustics_buf env_out, bm_acoustics_buf bmode_out,
    bm_acoustics_buf cf_out, bm_acoustics_buf summary,
    const bm_acoustics_ultrasound_bf_params *params, uint32_t b0, uint32_t b1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nb = b1 - b0;
    const uint32_t nz = params->nz_img;
    const int do_hilb = (env_out.buf != NULL || bmode_out.buf != NULL);
    const uint32_t nfft = (do_hilb && nz >= 2u) ? next_pow2_u32(nz) : 1u;
    uint32_t T_tg = 64u;
    if (do_hilb && nz >= 2u) {
        if (nfft <= 256u) T_tg = nfft >= 64u ? (nfft >> 1u) : 32u;
        else if (nfft == 512u) T_tg = 64u;
        else if (nfft == 1024u) T_tg = 128u;
        else T_tg = 256u;
    } else {
        uint32_t p2 = next_pow2_u32(nz);
        T_tg = p2 < 32u ? 32u : (p2 > 256u ? 256u : p2);
    }
    size_t sm_bytes = 64u;
    if (!do_hilb) {
        sm_bytes = (size_t)params->n_elements * 8u;
    } else if (nfft <= 2048u) {
        sm_bytes = (size_t)nfft * 8u + (size_t)params->n_elements * 8u;
    } else {
        sm_bytes = (size_t)nfft * 8u;
    }
    if (sm_bytes < 64u) sm_bytes = 64u;
    sm_bytes = (sm_bytes + 15u) & ~(size_t)15u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy;
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];

    uint32_t stat_u32 = (uint32_t)(sizeof(AcStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_u32 length:sizeof stat_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AcBfP bp;
    memset(&bp, 0, sizeof bp);
    bp.batch = params->batch;
    bp.nx = params->nx_img;
    bp.nz = nz;
    bp.nfft = nfft;
    bp.M = params->n_elements;
    bp.S = params->n_samples;
    bp.tx_mode = (uint32_t)params->tx_mode;
    bp.interp_mode = (uint32_t)params->interp_mode;
    bp.use_cf = params->use_cf;
    bp.b0 = b0; bp.b1 = b1;
    bp.mask = (env_out.buf != NULL ? 1u : 0u) |
              (bmode_out.buf != NULL ? 2u : 0u) | (cf_out.buf != NULL ? 4u : 0u);
    bp.tw_c2c_off = (do_hilb && nz >= 2u) ? tw_c2c_off_for(nfft) : 0u;
    bp.want_stats = want_stats ? 1u : 0u;
    bp.c0 = params->c0;
    bp.fs = params->fs;
    bp.t0 = params->t0;
    bp.sin_tx = sinf(params->tx_angle);
    bp.cos_tx = cosf(params->tx_angle);
    bp.tx_x = params->tx_x;
    bp.tx_z = params->tx_z;
    bp.f_number = params->f_number;
    bp.db_floor = -params->dynamic_range_db;
    bp.ref_amp = params->ref_amp;
    bp.fs_over_c = params->fs / params->c0;
    bp.t0_samp = params->t0 * params->fs;

    uint32_t tgs_val =
        div_up((uint32_t)((uint64_t)nb * params->n_elements * params->n_samples),
               256u);
    if (tgs_val > 1024u) tgs_val = 1024u;
    if (tgs_val == 0u) tgs_val = 1u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BF_VAL]];
    bind_buf_or_dummy(enc, elem_x, dummy, 0);
    bind_buf_or_dummy(enc, elem_z, dummy, 1);
    bind_buf_or_dummy(enc, grid_x, dummy, 2);
    bind_buf_or_dummy(enc, grid_z, dummy, 3);
    bind_buf_or_dummy(enc, rf_data, dummy, 4);
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&bp length:sizeof bp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(tgs_val, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BF_FUSED]];
    bind_buf_or_dummy(enc, rf_data, dummy, 0);
    bind_buf_or_dummy(enc, elem_x, dummy, 1);
    bind_buf_or_dummy(enc, elem_z, dummy, 2);
    bind_buf_or_dummy(enc, grid_x, dummy, 3);
    bind_buf_or_dummy(enc, grid_z, dummy, 4);
    bind_buf_or_dummy(enc, rf_out, dummy, 5);
    bind_buf_or_dummy(enc, env_out, dummy, 6);
    bind_buf_or_dummy(enc, bmode_out, dummy, 7);
    bind_buf_or_dummy(enc, cf_out, dummy, 8);
    [enc setBuffer:lazy_cache_get(ctx)->tw_c2c offset:0u atIndex:9];
    [enc setBuffer:st_buf offset:0u atIndex:10];
    [enc setBytes:&bp length:sizeof bp atIndex:11];
    [enc setThreadgroupMemoryLength:sm_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nb * params->nx_img, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(T_tg, 1, 1)];

    if (want_stats) {
        uint32_t npix = params->nx_img * nz;
        uint32_t n_el = nb * npix;
        uint32_t rmode = 0u;
        bm_acoustics_buf rsub = {rf_out.buf,
                                 rf_out.off + (size_t)b0 * npix * sizeof(float)};
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_STATS]];
        bind_buf_or_dummy(enc, rsub, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&n_el length:sizeof n_el atIndex:2];
        [enc setBytes:&rmode length:sizeof rmode atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        uint32_t amode = cf_out.buf != NULL ? 1u : 5u;
        uint32_t an = cf_out.buf != NULL ? n_el : 0u;
        float asc = 1.0f;
        bm_acoustics_buf csub = {
            cf_out.buf,
            cf_out.buf != NULL ? (cf_out.off + (size_t)b0 * npix * sizeof(float))
                               : 0u};
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_AUX]];
        bind_buf_or_dummy(enc, csub, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&an length:sizeof an atIndex:2];
        [enc setBytes:&amode length:sizeof amode atIndex:3];
        [enc setBytes:&asc length:sizeof asc atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_acoustics_ultrasound_bf_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf rf_data,
    bm_acoustics_buf elem_x, bm_acoustics_buf elem_z, bm_acoustics_buf grid_x,
    bm_acoustics_buf grid_z, bm_acoustics_buf rf_out, bm_acoustics_buf env_out,
    bm_acoustics_buf bmode_out, bm_acoustics_buf cf_out,
    bm_acoustics_buf summary, const bm_acoustics_ultrasound_bf_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_bf_bufs(ctx, rf_data, elem_x, elem_z, grid_x,
                                    grid_z, rf_out, env_out, bmode_out, cf_out,
                                    summary, params, NULL);
    if (st != BM_OK) return st;

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = bf_encode_core(ctx, mcb, sc, rf_data, elem_x, elem_z, grid_x, grid_z,
                        rf_out, env_out, bmode_out, cf_out, summary, params, 0u,
                        params->batch, summary.buf != NULL);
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

bm_status bm_gpu_acoustics_ultrasound_bf_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf rf_data, bm_acoustics_buf elem_x,
    bm_acoustics_buf elem_z, bm_acoustics_buf grid_x, bm_acoustics_buf grid_z,
    bm_acoustics_buf rf_out, bm_acoustics_buf env_out,
    bm_acoustics_buf bmode_out, bm_acoustics_buf cf_out,
    const bm_acoustics_ultrasound_bf_params *params, bm_acoustics_info *info)
{
    int any_priv = 0;
    bm_acoustics_buf null_buf = {NULL, 0u};
    bm_status st = validate_bf_bufs(ctx, rf_data, elem_x, elem_z, grid_x,
                                    grid_z, rf_out, env_out, bmode_out, cf_out,
                                    null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_ACOUSTICS_CPU || ctx->mode == BM_ACOUSTICS_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_acoustics_mode eff = ctx->mode;
    if (eff == BM_ACOUSTICS_AUTO) {
        eff = any_priv ? BM_ACOUSTICS_GPU
                       : (params->batch >= 4u ? BM_ACOUSTICS_HETERO
                                              : BM_ACOUSTICS_GPU);
    }
    if (eff == BM_ACOUSTICS_CPU) {
        return bm_cpu_acoustics_ultrasound_bf_f32(
            shared_f32_ro(rf_data), shared_f32_ro(elem_x),
            shared_f32_ro(elem_z), shared_f32_ro(grid_x),
            shared_f32_ro(grid_z), shared_f32_rw(rf_out),
            shared_f32_rw(env_out), shared_f32_rw(bmode_out),
            shared_f32_rw(cf_out), params, info);
    }

    const uint32_t B = params->batch;
    const uint64_t npix = (uint64_t)params->nx_img * params->nz_img;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.80;
    if (eff == BM_ACOUSTICS_HETERO) {
        key = ac_shape_key(HOP_BF, B, npix, params->n_elements,
                           params->n_samples);
        double frac = hetero_choose_frac(ctx, HOP_BF, key, init_frac, &is_probe,
                                         &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_acoustics_ultrasound_bf_f32(
                shared_f32_ro(rf_data), shared_f32_ro(elem_x),
                shared_f32_ro(elem_z), shared_f32_ro(grid_x),
                shared_f32_ro(grid_z), shared_f32_rw(rf_out),
                shared_f32_rw(env_out), shared_f32_rw(bmode_out),
                shared_f32_rw(cf_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_BF, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            ac_out_stride outs[4] = {
                {rf_out, npix * 4ull},
                {env_out, npix * 4ull},
                {bmode_out, npix * 4ull},
                {cf_out, npix * 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = bf_encode_core(ctx, cb, sc, rf_data, elem_x, elem_z, grid_x, grid_z,
                        rf_out, env_out, bmode_out, cf_out, null_buf, params,
                        0u, split, info != NULL);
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
        cst = bm_acoustics_cpu_ultrasound_bf_range(
            shared_f32_ro(rf_data), shared_f32_ro(elem_x),
            shared_f32_ro(elem_z), shared_f32_ro(grid_x),
            shared_f32_ro(grid_z), shared_f32_rw(rf_out),
            shared_f32_rw(env_out), shared_f32_rw(bmode_out),
            shared_f32_rw(cf_out), params, split, B,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > AC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AcStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_ACOUSTICS_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_BF, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = params->n_elements;
        info->counts[0] = B;
        info->counts[1] = params->nx_img;
        info->counts[2] = params->nz_img;
        info->counts[3] = params->n_elements;
        info->total_value = (double)hs.total + ctot;
        info->aux_value =
            ((double)hs.aux + caux) / (double)((size_t)B * (size_t)npix);
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)B * npix);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3 GPU & HETERO: 3D ISM + Philox Room RIR & Schroeder Metrics
// ===========================================================================

static bm_status validate_rir_bufs(
    bm_gpu_acoustics *ctx, bm_acoustics_buf mic_pos, bm_acoustics_buf rir_out,
    bm_acoustics_buf edc_db_out, bm_acoustics_buf metrics_out,
    bm_acoustics_buf summary, const bm_acoustics_room_rir_params *params,
    int *any_priv_out)
{
    bm_status st = bm_acoustics_room_rir_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t sz_mic = (size_t)((uint64_t)params->n_mics * 3u * sizeof(float));
    const size_t sz_rir =
        (size_t)((uint64_t)params->n_mics * params->n_samples * sizeof(float));
    const size_t sz_met = (size_t)((uint64_t)params->n_mics * 4u * sizeof(float));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)mic_pos.buf, mic_pos.off,
                     sz_mic) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)rir_out.buf, rir_out.off,
                     sz_rir)) {
        return BM_ERR_ARG;
    }
    if (edc_db_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)edc_db_out.buf,
                     edc_db_out.off, sz_rir)) {
        return BM_ERR_ARG;
    }
    if (metrics_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)metrics_out.buf,
                     metrics_out.off, sz_met)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     AC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ac_mtl_range ins[1] = {
        {(__bridge id<MTLBuffer>)mic_pos.buf, mic_pos.off, sz_mic},
    };
    ac_mtl_range outs[4] = {
        {(__bridge id<MTLBuffer>)rir_out.buf, rir_out.off, sz_rir},
        {(__bridge id<MTLBuffer>)edc_db_out.buf, edc_db_out.off,
         edc_db_out.buf != NULL ? sz_rir : 0u},
        {(__bridge id<MTLBuffer>)metrics_out.buf, metrics_out.off,
         metrics_out.buf != NULL ? sz_met : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? AC_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf((__bridge id<MTLBuffer>)mic_pos.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)rir_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)edc_db_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)metrics_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status rir_encode_core(
    bm_gpu_acoustics *ctx, id<MTLCommandBuffer> cb, BmAcScratch *sc,
    bm_acoustics_buf mic_pos, bm_acoustics_buf rir_out,
    bm_acoustics_buf edc_db_out, bm_acoustics_buf metrics_out,
    bm_acoustics_buf summary, const bm_acoustics_room_rir_params *params,
    uint32_t m0, uint32_t m1, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nm = m1 - m0;
    const uint32_t n_imgs = ism_count_for_order(params->ism_order);
    const size_t sz_imgs = (size_t)n_imgs * 4u * sizeof(float);
    const int need_sch = (edc_db_out.buf != NULL || metrics_out.buf != NULL);
    const size_t sz_edc_tmp =
        (need_sch && edc_db_out.buf == NULL)
            ? ((size_t)nm * params->n_samples * sizeof(float))
            : 64u;
    if (sz_imgs + sz_edc_tmp > AC_SCRATCH_MAX_TOTAL) return BM_ERR_MEMORY;
    if (![sc ensurePrivSlot:SC_0 device:ctx->dev bytes:sz_imgs] ||
        ![sc ensurePrivSlot:SC_1 device:ctx->dev bytes:sz_edc_tmp]) {
        return BM_ERR_MEMORY;
    }

    float late_amp = 0.0f, late_decay = 0.0f, t_lo = 0.0f, t_hi = 0.0f;
    bm_acoustics_rir_late_params(params, &late_amp, &late_decay, &t_lo, &t_hi);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy;
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];

    uint32_t stat_u32 = (uint32_t)(sizeof(AcStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_u32 length:sizeof stat_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AcRirP rp;
    memset(&rp, 0, sizeof rp);
    rp.n_mics = params->n_mics;
    rp.ism_order = params->ism_order;
    rp.T = params->n_samples;
    rp.H = params->sinc_half_width;
    rp.n_imgs = n_imgs;
    rp.m0 = m0; rp.m1 = m1;
    rp.mask = (edc_db_out.buf != NULL ? 1u : 0u) |
              (metrics_out.buf != NULL ? 2u : 0u);
    rp.seed_lo = (uint32_t)(params->seed & 0xFFFFFFFFull);
    rp.seed_hi = (uint32_t)(params->seed >> 32) ^ 0x9E3779B9u;
    rp.want_stats = want_stats ? 1u : 0u;
    for (int i = 0; i < 3; i++) {
        rp.room[i] = params->room_dims[i];
        rp.src[i] = params->src_pos[i];
    }
    for (int i = 0; i < 6; i++) rp.alpha[i] = params->wall_alpha[i];
    rp.c0 = params->c0;
    rp.fs = params->fs;
    rp.late_amp = late_amp;
    rp.late_decay = late_decay;
    rp.t_lo = t_lo;
    rp.t_hi = t_hi;
    {
        double fsc = (double)params->fs / (double)params->c0;
        rp.fs_c_hi = (float)fsc;
        rp.fs_c_lo = (float)(fsc - (double)rp.fs_c_hi);
    }

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_RIR_VAL_IMGS]];
    bind_buf_or_dummy(enc, mic_pos, dummy, 0);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:st_buf offset:0u atIndex:2];
    [enc setBytes:&rp length:sizeof rp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    uint32_t n_tiles = div_up(params->n_samples, 256u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_RIR_SYNTH_TILE]];
    bind_buf_or_dummy(enc, mic_pos, dummy, 0);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    bind_buf_or_dummy(enc, rir_out, dummy, 2);
    [enc setBuffer:st_buf offset:0u atIndex:3];
    [enc setBytes:&rp length:sizeof rp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_tiles, nm, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (need_sch) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_RIR_SCHROEDER]];
        bind_buf_or_dummy(enc, rir_out, dummy, 0);
        if (edc_db_out.buf != NULL) {
            bind_buf_or_dummy(enc, edc_db_out, dummy, 1);
        } else {
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        }
        bind_buf_or_dummy(enc, metrics_out, dummy, 2);
        [enc setBuffer:st_buf offset:0u atIndex:3];
        [enc setBytes:&rp length:sizeof rp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nm, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (want_stats) {
        uint32_t n_el = nm * params->n_samples;
        uint32_t rmode = 0u;
        bm_acoustics_buf rsub = {
            rir_out.buf,
            rir_out.off + (size_t)m0 * params->n_samples * sizeof(float)};
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_STATS]];
        bind_buf_or_dummy(enc, rsub, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&n_el length:sizeof n_el atIndex:2];
        [enc setBytes:&rmode length:sizeof rmode atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (metrics_out.buf != NULL) {
            uint32_t amode = 2u;
            uint32_t an = nm;
            float asc = 1.0f;
            bm_acoustics_buf msub = {
                metrics_out.buf,
                metrics_out.off + (size_t)m0 * 4u * sizeof(float)};
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_AUX]];
            bind_buf_or_dummy(enc, msub, dummy, 0);
            [enc setBuffer:st_buf offset:0u atIndex:1];
            [enc setBytes:&an length:sizeof an atIndex:2];
            [enc setBytes:&amode length:sizeof amode atIndex:3];
            [enc setBytes:&asc length:sizeof asc atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_acoustics_room_rir_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf mic_pos,
    bm_acoustics_buf rir_out, bm_acoustics_buf edc_db_out,
    bm_acoustics_buf metrics_out, bm_acoustics_buf summary,
    const bm_acoustics_room_rir_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_rir_bufs(ctx, mic_pos, rir_out, edc_db_out,
                                     metrics_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = rir_encode_core(ctx, mcb, sc, mic_pos, rir_out, edc_db_out,
                         metrics_out, summary, params, 0u, params->n_mics,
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

bm_status bm_gpu_acoustics_room_rir_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf mic_pos, bm_acoustics_buf rir_out,
    bm_acoustics_buf edc_db_out, bm_acoustics_buf metrics_out,
    const bm_acoustics_room_rir_params *params, bm_acoustics_info *info)
{
    int any_priv = 0;
    bm_acoustics_buf null_buf = {NULL, 0u};
    bm_status st = validate_rir_bufs(ctx, mic_pos, rir_out, edc_db_out,
                                     metrics_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_ACOUSTICS_CPU || ctx->mode == BM_ACOUSTICS_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_acoustics_mode eff = ctx->mode;
    if (eff == BM_ACOUSTICS_AUTO) {
        eff = any_priv ? BM_ACOUSTICS_GPU
                       : (params->n_mics >= 16u ? BM_ACOUSTICS_HETERO
                                                : BM_ACOUSTICS_GPU);
    }
    if (eff == BM_ACOUSTICS_CPU) {
        return bm_cpu_acoustics_room_rir_f32(
            shared_f32_ro(mic_pos), shared_f32_rw(rir_out),
            shared_f32_rw(edc_db_out), shared_f32_rw(metrics_out), params,
            info);
    }

    const uint32_t M = params->n_mics;
    uint32_t split = M;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.75;
    if (eff == BM_ACOUSTICS_HETERO) {
        key = ac_shape_key(HOP_RIR, M, params->ism_order, params->n_samples,
                           params->sinc_half_width);
        double frac = hetero_choose_frac(ctx, HOP_RIR, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_acoustics_room_rir_f32(
                shared_f32_ro(mic_pos), shared_f32_rw(rir_out),
                shared_f32_rw(edc_db_out), shared_f32_rw(metrics_out), params,
                info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_RIR, key, 0u, M, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            ac_out_stride outs[3] = {
                {rir_out, (uint64_t)params->n_samples * 4ull},
                {edc_db_out, (uint64_t)params->n_samples * 4ull},
                {metrics_out, 16ull},
            };
            uint32_t s = choose_aligned_split_multi(M, frac, outs, 3u);
            split = (s > 0u && s < M) ? s : M;
        }
    }

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = rir_encode_core(ctx, cb, sc, mic_pos, rir_out, edc_db_out, metrics_out,
                         null_buf, params, 0u, split, info != NULL);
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
    if (split < M) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_acoustics_cpu_room_rir_range(
            shared_f32_ro(mic_pos), shared_f32_rw(rir_out),
            shared_f32_rw(edc_db_out), shared_f32_rw(metrics_out), params,
            split, M, info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > AC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AcStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_ACOUSTICS_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_RIR, key, split, M - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = M - split;
        info->iterations = ism_count_for_order(params->ism_order);
        info->counts[0] = M;
        info->counts[1] = params->ism_order;
        info->counts[2] = params->n_samples;
        info->counts[3] = ism_count_for_order(params->ism_order);
        info->total_value = (double)hs.total + ctot;
        info->aux_value = ((double)hs.aux + caux) / (double)M;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css,
                                         (size_t)M * params->n_samples);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4 GPU & HETERO: High-Order Ambisonics (HOA, Order L <= 7)
// ===========================================================================

static bm_status validate_hoa_bufs(
    bm_gpu_acoustics *ctx, bm_acoustics_buf src_audio,
    bm_acoustics_buf src_dirs, bm_acoustics_buf euler_zyz,
    bm_acoustics_buf decode_mat, bm_acoustics_buf hoa_out,
    bm_acoustics_buf spk_out, bm_acoustics_buf sh_out,
    bm_acoustics_buf wigner_d_out, bm_acoustics_buf summary,
    const bm_acoustics_ambisonics_params *params, int *any_priv_out)
{
    bm_status st = bm_acoustics_ambisonics_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, S = params->n_samples, K = params->n_sources;
    const uint64_t C = (uint64_t)(params->order + 1u) * (params->order + 1u);
    const uint64_t M = params->n_speakers;
    const size_t sz_src = (size_t)(B * K * S * sizeof(float));
    const size_t sz_dir = (size_t)(B * K * 2u * sizeof(float));
    const size_t sz_eul = (size_t)(B * 3u * sizeof(float));
    const size_t sz_dec = (size_t)(M * C * sizeof(float));
    const size_t sz_hoa = (size_t)(B * C * S * sizeof(float));
    const size_t sz_spk = (size_t)(B * M * S * sizeof(float));
    const size_t sz_sh = (size_t)(B * C * K * sizeof(float));
    const size_t sz_wd = (size_t)(B * C * C * sizeof(float));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)src_audio.buf,
                     src_audio.off, sz_src) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)src_dirs.buf,
                     src_dirs.off, sz_dir) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)hoa_out.buf, hoa_out.off,
                     sz_hoa)) {
        return BM_ERR_ARG;
    }
    if (euler_zyz.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)euler_zyz.buf,
                     euler_zyz.off, sz_eul)) {
        return BM_ERR_ARG;
    }
    if (spk_out.buf != NULL) {
        if (M == 0u || decode_mat.buf == NULL ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)decode_mat.buf,
                         decode_mat.off, sz_dec) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)spk_out.buf,
                         spk_out.off, sz_spk)) {
            return BM_ERR_ARG;
        }
    } else if (decode_mat.buf != NULL && M > 0u) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)decode_mat.buf,
                         decode_mat.off, sz_dec)) {
            return BM_ERR_ARG;
        }
    }
    if (sh_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)sh_out.buf, sh_out.off,
                     sz_sh)) {
        return BM_ERR_ARG;
    }
    if (wigner_d_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)wigner_d_out.buf,
                     wigner_d_out.off, sz_wd)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     AC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ac_mtl_range ins[4] = {
        {(__bridge id<MTLBuffer>)src_audio.buf, src_audio.off, sz_src},
        {(__bridge id<MTLBuffer>)src_dirs.buf, src_dirs.off, sz_dir},
        {(__bridge id<MTLBuffer>)euler_zyz.buf, euler_zyz.off,
         euler_zyz.buf != NULL ? sz_eul : 0u},
        {spk_out.buf != NULL ? (__bridge id<MTLBuffer>)decode_mat.buf : nil,
         decode_mat.off, spk_out.buf != NULL ? sz_dec : 0u},
    };
    ac_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)hoa_out.buf, hoa_out.off, sz_hoa},
        {(__bridge id<MTLBuffer>)spk_out.buf, spk_out.off,
         spk_out.buf != NULL ? sz_spk : 0u},
        {(__bridge id<MTLBuffer>)sh_out.buf, sh_out.off,
         sh_out.buf != NULL ? sz_sh : 0u},
        {(__bridge id<MTLBuffer>)wigner_d_out.buf, wigner_d_out.off,
         wigner_d_out.buf != NULL ? sz_wd : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? AC_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = is_private_buf((__bridge id<MTLBuffer>)src_audio.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)src_dirs.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)euler_zyz.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)hoa_out.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)sh_out.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)wigner_d_out.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)summary.buf);
        if (spk_out.buf != NULL) {
            priv = priv ||
                   is_private_buf((__bridge id<MTLBuffer>)decode_mat.buf) ||
                   is_private_buf((__bridge id<MTLBuffer>)spk_out.buf);
        }
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status hoa_encode_core(
    bm_gpu_acoustics *ctx, id<MTLCommandBuffer> cb, BmAcScratch *sc,
    bm_acoustics_buf src_audio, bm_acoustics_buf src_dirs,
    bm_acoustics_buf euler_zyz, bm_acoustics_buf decode_mat,
    bm_acoustics_buf hoa_out, bm_acoustics_buf spk_out, bm_acoustics_buf sh_out,
    bm_acoustics_buf wigner_d_out, bm_acoustics_buf summary,
    const bm_acoustics_ambisonics_params *params, uint32_t b0, uint32_t b1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (lazy_cache_get(ctx)->pso[K_HOA_GEMM_MMA].threadExecutionWidth != 32u) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t nb = b1 - b0;
    const uint32_t C = (params->order + 1u) * (params->order + 1u);
    const int do_spk = (spk_out.buf != NULL && decode_mat.buf != NULL &&
                        params->n_speakers > 0u);
    const uint32_t R_tot = C + (do_spk ? params->n_speakers : 0u);
    const size_t sz_wrot = (size_t)nb * R_tot * params->n_sources * sizeof(float);
    if (sz_wrot > AC_SCRATCH_MAX_TOTAL) return BM_ERR_MEMORY;
    if (![sc ensurePrivSlot:SC_0 device:ctx->dev bytes:sz_wrot]) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy;
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];

    uint32_t stat_u32 = (uint32_t)(sizeof(AcStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_u32 length:sizeof stat_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AcHoaP hp;
    memset(&hp, 0, sizeof hp);
    hp.batch = params->batch;
    hp.S = params->n_samples;
    hp.K = params->n_sources;
    hp.order = params->order;
    hp.C = C;
    hp.M_spk = do_spk ? params->n_speakers : 0u;
    hp.sh_norm = (uint32_t)params->sh_norm;
    hp.b0 = b0; hp.b1 = b1;
    hp.mask = (euler_zyz.buf != NULL ? 1u : 0u) | (do_spk ? 2u : 0u) |
              (sh_out.buf != NULL ? 4u : 0u) |
              (wigner_d_out.buf != NULL ? 8u : 0u) |
              (((src_audio.off & 15u) == 0u) ? 16u : 0u) |
              (((hoa_out.off & 15u) == 0u) ? 32u : 0u) |
              ((do_spk && (spk_out.off & 15u) == 0u) ? 64u : 0u);
    hp.want_stats = want_stats ? 1u : 0u;

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_HOA_VAL_DEC]];
    bind_buf_or_dummy(enc, do_spk ? decode_mat : (bm_acoustics_buf){NULL, 0}, dummy, 0);
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&hp length:sizeof hp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_HOA_PREP]];
    bind_buf_or_dummy(enc, src_dirs, dummy, 0);
    bind_buf_or_dummy(enc, euler_zyz, dummy, 1);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
    bind_buf_or_dummy(enc, sh_out, dummy, 3);
    bind_buf_or_dummy(enc, wigner_d_out, dummy, 4);
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&hp length:sizeof hp atIndex:6];
    bind_buf_or_dummy(enc, do_spk ? decode_mat : (bm_acoustics_buf){NULL, 0}, dummy, 7);
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    uint32_t s_tiles = div_up(params->n_samples, 64u);
    uint32_t r_tiles = div_up(R_tot, 96u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_HOA_GEMM_MMA]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    bind_buf_or_dummy(enc, src_audio, dummy, 1);
    bind_buf_or_dummy(enc, do_spk ? decode_mat : (bm_acoustics_buf){NULL, 0}, dummy, 2);
    bind_buf_or_dummy(enc, hoa_out, dummy, 3);
    bind_buf_or_dummy(enc, do_spk ? spk_out : (bm_acoustics_buf){NULL, 0}, dummy, 4);
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&hp length:sizeof hp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(s_tiles, r_tiles, nb)
        threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

    if (want_stats) {
        uint32_t n_el = nb * C * params->n_samples;
        uint32_t rmode = 0u;
        bm_acoustics_buf hsub = {
            hoa_out.buf,
            hoa_out.off + (size_t)b0 * C * params->n_samples * sizeof(float)};
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_STATS]];
        bind_buf_or_dummy(enc, hsub, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&n_el length:sizeof n_el atIndex:2];
        [enc setBytes:&rmode length:sizeof rmode atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (do_spk) {
            uint32_t amode = 3u;
            uint32_t an = nb * params->n_speakers * params->n_samples;
            float asc = 1.0f;
            bm_acoustics_buf ssub = {
                spk_out.buf,
                spk_out.off + (size_t)b0 * params->n_speakers *
                                  params->n_samples * sizeof(float)};
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_AUX]];
            bind_buf_or_dummy(enc, ssub, dummy, 0);
            [enc setBuffer:st_buf offset:0u atIndex:1];
            [enc setBytes:&an length:sizeof an atIndex:2];
            [enc setBytes:&amode length:sizeof amode atIndex:3];
            [enc setBytes:&asc length:sizeof asc atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_acoustics_ambisonics_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf src_audio,
    bm_acoustics_buf src_dirs, bm_acoustics_buf euler_zyz,
    bm_acoustics_buf decode_mat, bm_acoustics_buf hoa_out,
    bm_acoustics_buf spk_out, bm_acoustics_buf sh_out,
    bm_acoustics_buf wigner_d_out, bm_acoustics_buf summary,
    const bm_acoustics_ambisonics_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_hoa_bufs(ctx, src_audio, src_dirs, euler_zyz,
                                     decode_mat, hoa_out, spk_out, sh_out,
                                     wigner_d_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = hoa_encode_core(ctx, mcb, sc, src_audio, src_dirs, euler_zyz,
                         decode_mat, hoa_out, spk_out, sh_out, wigner_d_out,
                         summary, params, 0u, params->batch,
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

bm_status bm_gpu_acoustics_ambisonics_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf src_audio,
    bm_acoustics_buf src_dirs, bm_acoustics_buf euler_zyz,
    bm_acoustics_buf decode_mat, bm_acoustics_buf hoa_out,
    bm_acoustics_buf spk_out, bm_acoustics_buf sh_out,
    bm_acoustics_buf wigner_d_out,
    const bm_acoustics_ambisonics_params *params, bm_acoustics_info *info)
{
    int any_priv = 0;
    bm_acoustics_buf null_buf = {NULL, 0u};
    bm_status st = validate_hoa_bufs(ctx, src_audio, src_dirs, euler_zyz,
                                     decode_mat, hoa_out, spk_out, sh_out,
                                     wigner_d_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_ACOUSTICS_CPU || ctx->mode == BM_ACOUSTICS_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_acoustics_mode eff = ctx->mode;
    if (eff == BM_ACOUSTICS_AUTO) {
        eff = any_priv ? BM_ACOUSTICS_GPU
                       : (params->batch >= 8u ? BM_ACOUSTICS_HETERO
                                              : BM_ACOUSTICS_GPU);
    }
    if (eff == BM_ACOUSTICS_CPU) {
        return bm_cpu_acoustics_ambisonics_f32(
            shared_f32_ro(src_audio), shared_f32_ro(src_dirs),
            shared_f32_ro(euler_zyz),
            spk_out.buf != NULL ? shared_f32_ro(decode_mat) : NULL,
            shared_f32_rw(hoa_out), shared_f32_rw(spk_out),
            shared_f32_rw(sh_out), shared_f32_rw(wigner_d_out), params, info);
    }

    const uint32_t B = params->batch;
    const uint32_t C = (params->order + 1u) * (params->order + 1u);
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.88;
    if (eff == BM_ACOUSTICS_HETERO) {
        key = ac_shape_key(HOP_HOA, B, params->n_samples, params->n_sources,
                           ((uint64_t)params->order << 16) |
                               (uint64_t)(spk_out.buf != NULL ? params->n_speakers
                                                              : 0u));
        double frac = hetero_choose_frac(ctx, HOP_HOA, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_acoustics_ambisonics_f32(
                shared_f32_ro(src_audio), shared_f32_ro(src_dirs),
                shared_f32_ro(euler_zyz),
                spk_out.buf != NULL ? shared_f32_ro(decode_mat) : NULL,
                shared_f32_rw(hoa_out), shared_f32_rw(spk_out),
                shared_f32_rw(sh_out), shared_f32_rw(wigner_d_out), params,
                info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_HOA, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            ac_out_stride outs[4] = {
                {hoa_out, (uint64_t)C * params->n_samples * 4ull},
                {spk_out, (uint64_t)params->n_speakers * params->n_samples * 4ull},
                {sh_out, (uint64_t)C * params->n_sources * 4ull},
                {wigner_d_out, (uint64_t)C * C * 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = hoa_encode_core(ctx, cb, sc, src_audio, src_dirs, euler_zyz,
                         decode_mat, hoa_out, spk_out, sh_out, wigner_d_out,
                         null_buf, params, 0u, split, info != NULL);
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
        cst = bm_acoustics_cpu_ambisonics_range(
            shared_f32_ro(src_audio), shared_f32_ro(src_dirs),
            shared_f32_ro(euler_zyz),
            spk_out.buf != NULL ? shared_f32_ro(decode_mat) : NULL,
            shared_f32_rw(hoa_out), shared_f32_rw(spk_out),
            shared_f32_rw(sh_out), shared_f32_rw(wigner_d_out), params, split,
            B, info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > AC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AcStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_ACOUSTICS_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_HOA, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = params->order + 1u;
        info->counts[0] = B;
        info->counts[1] = C;
        info->counts[2] = params->n_sources;
        info->counts[3] = params->n_speakers;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css,
                                         (size_t)B * C * params->n_samples);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5 GPU & HETERO: Underwater Persistent TG-SRAM DST-II/III PE Solver
// ===========================================================================

static bm_status validate_pe_bufs(
    bm_gpu_acoustics *ctx, bm_acoustics_buf freqs, bm_acoustics_buf c_profile,
    bm_acoustics_buf alpha_profile, bm_acoustics_buf psi_init,
    bm_acoustics_buf tl_out, bm_acoustics_buf psi_out,
    bm_acoustics_buf summary, const bm_acoustics_underwater_pe_params *params,
    int *any_priv_out)
{
    bm_status st = bm_acoustics_underwater_pe_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t sz_f = (size_t)((uint64_t)params->n_freqs * sizeof(float));
    const size_t sz_cp =
        (size_t)((params->c_is_2d ? (uint64_t)params->n_ranges : 1ull) *
                 params->nz * sizeof(float));
    const size_t sz_al = (size_t)((uint64_t)params->nz * sizeof(float));
    const size_t sz_psi =
        (size_t)((uint64_t)params->n_freqs * params->nz * 2u * sizeof(float));
    const size_t sz_tl =
        (size_t)((uint64_t)params->n_freqs * params->n_ranges * params->nz *
                 sizeof(float));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)freqs.buf, freqs.off,
                     sz_f) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)c_profile.buf,
                     c_profile.off, sz_cp) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)psi_init.buf,
                     psi_init.off, sz_psi) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)tl_out.buf, tl_out.off,
                     sz_tl)) {
        return BM_ERR_ARG;
    }
    if (alpha_profile.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)alpha_profile.buf,
                     alpha_profile.off, sz_al)) {
        return BM_ERR_ARG;
    }
    if (psi_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)psi_out.buf, psi_out.off,
                     sz_psi)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     AC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ac_mtl_range ins[4] = {
        {(__bridge id<MTLBuffer>)freqs.buf, freqs.off, sz_f},
        {(__bridge id<MTLBuffer>)c_profile.buf, c_profile.off, sz_cp},
        {(__bridge id<MTLBuffer>)alpha_profile.buf, alpha_profile.off,
         alpha_profile.buf != NULL ? sz_al : 0u},
        {(__bridge id<MTLBuffer>)psi_init.buf, psi_init.off, sz_psi},
    };
    ac_mtl_range outs[3] = {
        {(__bridge id<MTLBuffer>)tl_out.buf, tl_out.off, sz_tl},
        {(__bridge id<MTLBuffer>)psi_out.buf, psi_out.off,
         psi_out.buf != NULL ? sz_psi : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? AC_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf((__bridge id<MTLBuffer>)freqs.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)c_profile.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)alpha_profile.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)psi_init.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)tl_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)psi_out.buf) ||
                        is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status pe_encode_core(
    bm_gpu_acoustics *ctx, id<MTLCommandBuffer> cb, BmAcScratch *sc,
    bm_acoustics_buf freqs, bm_acoustics_buf c_profile,
    bm_acoustics_buf alpha_profile, bm_acoustics_buf psi_init,
    bm_acoustics_buf tl_out, bm_acoustics_buf psi_out,
    bm_acoustics_buf summary, const bm_acoustics_underwater_pe_params *params,
    uint32_t f0, uint32_t f1, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nf = f1 - f0;
    const size_t sz_sp = (size_t)params->nz * sizeof(float);
    if (![sc ensurePrivSlot:SC_0 device:ctx->dev bytes:sz_sp]) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy;
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];

    uint32_t stat_u32 = (uint32_t)(sizeof(AcStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_u32 length:sizeof stat_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AcPeP pp;
    memset(&pp, 0, sizeof pp);
    pp.nz = params->nz;
    pp.R = params->n_ranges;
    pp.F = params->n_freqs;
    pp.c_is_2d = params->c_is_2d;
    pp.prop_mode = (uint32_t)params->prop_mode;
    pp.sponge_cells = params->sponge_cells;
    pp.f0 = f0; pp.f1 = f1;
    pp.mask = (alpha_profile.buf != NULL ? 1u : 0u) |
              (psi_out.buf != NULL ? 2u : 0u) |
              (((tl_out.off & 7u) == 0u) ? 4u : 0u);
    pp.tw_c2c_off = tw_c2c_off_for(params->nz);
    pp.tw_dst_off = tw_dst_off_for(params->nz);
    pp.want_stats = want_stats ? 1u : 0u;
    pp.dz = params->dz; pp.dr = params->dr;
    pp.r0 = params->r0; pp.c_ref = params->c_ref;
    pp.sponge_alpha = params->sponge_alpha;
    double dkz_d = AC_PI / ((double)params->nz * (double)params->dz);
    pp.dkz_hi = (float)dkz_d;
    pp.dkz_lo = (float)(dkz_d - (double)pp.dkz_hi);

    uint32_t tgs_val =
        div_up((uint32_t)((params->c_is_2d ? params->n_ranges : 1u) * params->nz),
               256u);
    if (tgs_val > 512u) tgs_val = 512u;
    if (tgs_val == 0u) tgs_val = 1u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_PE_VAL]];
    bind_buf_or_dummy(enc, freqs, dummy, 0);
    bind_buf_or_dummy(enc, c_profile, dummy, 1);
    bind_buf_or_dummy(enc, alpha_profile, dummy, 2);
    bind_buf_or_dummy(enc, psi_init, dummy, 3);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:4];
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&pp length:sizeof pp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(tgs_val, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    uint32_t T_pe = (params->nz >> 1u) < 512u ? (params->nz >> 1u) : 512u;
    size_t sm_bytes = (size_t)params->nz * 8u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_PE_MARCH]];
    bind_buf_or_dummy(enc, freqs, dummy, 0);
    bind_buf_or_dummy(enc, c_profile, dummy, 1);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
    bind_buf_or_dummy(enc, psi_init, dummy, 3);
    bind_buf_or_dummy(enc, tl_out, dummy, 4);
    bind_buf_or_dummy(enc, psi_out, dummy, 5);
    [enc setBuffer:lazy_cache_get(ctx)->tw_c2c offset:0u atIndex:6];
    [enc setBuffer:lazy_cache_get(ctx)->tw_dst offset:0u atIndex:7];
    [enc setBuffer:st_buf offset:0u atIndex:8];
    [enc setBytes:&pp length:sizeof pp atIndex:9];
    [enc setThreadgroupMemoryLength:sm_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nf, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(T_pe, 1, 1)];

    if (want_stats) {
        uint32_t n_el = nf * params->n_ranges * params->nz;
        uint32_t rmode = 1u;
        bm_acoustics_buf tsub = {
            tl_out.buf,
            tl_out.off + (size_t)f0 * params->n_ranges * params->nz * sizeof(float)};
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_STATS]];
        bind_buf_or_dummy(enc, tsub, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&n_el length:sizeof n_el atIndex:2];
        [enc setBytes:&rmode length:sizeof rmode atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        uint32_t amode = psi_out.buf != NULL ? 4u : 5u;
        uint32_t an = psi_out.buf != NULL ? (nf * params->nz) : 0u;
        float asc = params->dz;
        bm_acoustics_buf psub = {
            psi_out.buf,
            psi_out.buf != NULL
                ? (psi_out.off + (size_t)f0 * params->nz * 2u * sizeof(float))
                : 0u};
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_AUX]];
        bind_buf_or_dummy(enc, psub, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&an length:sizeof an atIndex:2];
        [enc setBytes:&amode length:sizeof amode atIndex:3];
        [enc setBytes:&asc length:sizeof asc atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_acoustics_underwater_pe_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf freqs,
    bm_acoustics_buf c_profile, bm_acoustics_buf alpha_profile,
    bm_acoustics_buf psi_init, bm_acoustics_buf tl_out,
    bm_acoustics_buf psi_out, bm_acoustics_buf summary,
    const bm_acoustics_underwater_pe_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st =
        validate_pe_bufs(ctx, freqs, c_profile, alpha_profile, psi_init, tl_out,
                         psi_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = pe_encode_core(ctx, mcb, sc, freqs, c_profile, alpha_profile, psi_init,
                        tl_out, psi_out, summary, params, 0u, params->n_freqs,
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

bm_status bm_gpu_acoustics_underwater_pe_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf freqs, bm_acoustics_buf c_profile,
    bm_acoustics_buf alpha_profile, bm_acoustics_buf psi_init,
    bm_acoustics_buf tl_out, bm_acoustics_buf psi_out,
    const bm_acoustics_underwater_pe_params *params, bm_acoustics_info *info)
{
    int any_priv = 0;
    bm_acoustics_buf null_buf = {NULL, 0u};
    bm_status st =
        validate_pe_bufs(ctx, freqs, c_profile, alpha_profile, psi_init, tl_out,
                         psi_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_ACOUSTICS_CPU || ctx->mode == BM_ACOUSTICS_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_acoustics_mode eff = ctx->mode;
    if (eff == BM_ACOUSTICS_AUTO) {
        eff = BM_ACOUSTICS_GPU;
    }
    if (eff == BM_ACOUSTICS_CPU) {
        return bm_cpu_acoustics_underwater_pe_f32(
            shared_f32_ro(freqs), shared_f32_ro(c_profile),
            shared_f32_ro(alpha_profile), shared_f32_ro(psi_init),
            shared_f32_rw(tl_out), shared_f32_rw(psi_out), params, info);
    }

    const uint32_t F = params->n_freqs;
    uint32_t split = F;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.75;
    if (eff == BM_ACOUSTICS_HETERO && F > 1u) {
        key = ac_shape_key(HOP_PE, params->nz, params->n_ranges, F,
                           params->c_is_2d);
        double frac = hetero_choose_frac(ctx, HOP_PE, key, init_frac, &is_probe,
                                         &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_acoustics_underwater_pe_f32(
                shared_f32_ro(freqs), shared_f32_ro(c_profile),
                shared_f32_ro(alpha_profile), shared_f32_ro(psi_init),
                shared_f32_rw(tl_out), shared_f32_rw(psi_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_PE, key, 0u, F, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            ac_out_stride outs[2] = {
                {tl_out, (uint64_t)params->n_ranges * params->nz * 4ull},
                {psi_out, (uint64_t)params->nz * 8ull},
            };
            uint32_t s = choose_aligned_split_multi(F, frac, outs, 2u);
            split = (s > 0u && s < F) ? s : F;
        }
    }

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = pe_encode_core(ctx, cb, sc, freqs, c_profile, alpha_profile, psi_init,
                        tl_out, psi_out, null_buf, params, 0u, split,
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
    if (split < F) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_acoustics_cpu_underwater_pe_range(
            shared_f32_ro(freqs), shared_f32_ro(c_profile),
            shared_f32_ro(alpha_profile), shared_f32_ro(psi_init),
            shared_f32_rw(tl_out), shared_f32_rw(psi_out), params, split, F,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > AC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AcStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_ACOUSTICS_HETERO && F > 1u && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_PE, key, split, F - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        const size_t tot_el = (size_t)F * params->n_ranges * params->nz;
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = F - split;
        info->iterations = params->n_ranges;
        info->counts[0] = params->nz;
        info->counts[1] = params->n_ranges;
        info->counts[2] = F;
        info->counts[3] = (uint32_t)params->prop_mode;
        info->total_value = ((double)hs.total + ctot) / (double)tot_el;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, tot_el);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6 GPU & HETERO: Stratified-Medium RK4 Hamiltonian Acoustic Ray Tracing
// ===========================================================================

static bm_status validate_ray_bufs(
    bm_gpu_acoustics *ctx, bm_acoustics_buf c_tab, bm_acoustics_buf ray_init,
    bm_acoustics_buf end_state_out, bm_acoustics_buf bounces_out,
    bm_acoustics_buf traj_out, bm_acoustics_buf summary,
    const bm_acoustics_ray_trace_params *params, int *any_priv_out)
{
    bm_status st = bm_acoustics_ray_trace_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t sz_ct = (size_t)((uint64_t)params->n_z * sizeof(float));
    const size_t sz_ri = (size_t)((uint64_t)params->n_rays * 5u * sizeof(float));
    const size_t sz_eo = (size_t)((uint64_t)params->n_rays * 8u * sizeof(float));
    const size_t sz_bo =
        (size_t)((uint64_t)params->n_rays * 2u * sizeof(uint32_t));
    const uint64_t trj_b64 = (uint64_t)params->n_rays *
                             ((uint64_t)params->n_steps + 1ull) * 12ull;

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)c_tab.buf, c_tab.off,
                     sz_ct) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)ray_init.buf,
                     ray_init.off, sz_ri) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)end_state_out.buf,
                     end_state_out.off, sz_eo)) {
        return BM_ERR_ARG;
    }
    if (bounces_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)bounces_out.buf,
                     bounces_out.off, sz_bo)) {
        return BM_ERR_ARG;
    }
    if (traj_out.buf != NULL) {
        if (trj_b64 > (uint64_t)UINT32_MAX ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)traj_out.buf,
                         traj_out.off, (size_t)trj_b64)) {
            return BM_ERR_ARG;
        }
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     AC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ac_mtl_range ins[2] = {
        {(__bridge id<MTLBuffer>)c_tab.buf, c_tab.off, sz_ct},
        {(__bridge id<MTLBuffer>)ray_init.buf, ray_init.off, sz_ri},
    };
    ac_mtl_range outs[4] = {
        {(__bridge id<MTLBuffer>)end_state_out.buf, end_state_out.off, sz_eo},
        {(__bridge id<MTLBuffer>)bounces_out.buf, bounces_out.off,
         bounces_out.buf != NULL ? sz_bo : 0u},
        {(__bridge id<MTLBuffer>)traj_out.buf, traj_out.off,
         traj_out.buf != NULL ? (size_t)trj_b64 : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? AC_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)c_tab.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)ray_init.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)end_state_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)bounces_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)traj_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status ray_encode_core(
    bm_gpu_acoustics *ctx, id<MTLCommandBuffer> cb, BmAcScratch *sc,
    bm_acoustics_buf c_tab, bm_acoustics_buf ray_init,
    bm_acoustics_buf end_state_out, bm_acoustics_buf bounces_out,
    bm_acoustics_buf traj_out, bm_acoustics_buf summary,
    const bm_acoustics_ray_trace_params *params, uint32_t r0, uint32_t r1,
    int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nr = r1 - r0;
    const size_t sz_c4 = (size_t)(params->n_z - 1u) * 4u * sizeof(float);
    const size_t sz_nz = (size_t)params->n_z * sizeof(float);
    if (![sc ensurePrivSlot:SC_0 device:ctx->dev bytes:sz_c4] ||
        ![sc ensurePrivSlot:SC_1 device:ctx->dev bytes:sz_nz] ||
        ![sc ensurePrivSlot:SC_2 device:ctx->dev bytes:sz_nz] ||
        ![sc ensurePrivSlot:SC_3 device:ctx->dev bytes:sz_nz]) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy;
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];

    uint32_t stat_u32 = (uint32_t)(sizeof(AcStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_u32 length:sizeof stat_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AcRayP rp;
    memset(&rp, 0, sizeof rp);
    rp.n_rays = params->n_rays;
    rp.n_steps = params->n_steps;
    rp.n_z = params->n_z;
    rp.dim = params->dim;
    rp.r0 = r0; rp.r1 = r1;
    rp.mask = (bounces_out.buf != NULL ? 1u : 0u) |
              (traj_out.buf != NULL ? 2u : 0u);
    rp.want_stats = want_stats ? 1u : 0u;
    rp.dz = params->dz;
    rp.ds = params->ds;
    rp.refl_surf = params->refl_surf;
    rp.refl_bot = params->refl_bot;
    rp.vol_atten = params->vol_atten;
    rp.q_min = params->q_min;
    rp.z_max = (float)(params->n_z - 1u) * params->dz;

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_RAY_VAL_SPL]];
    bind_buf_or_dummy(enc, c_tab, dummy, 0);
    bind_buf_or_dummy(enc, ray_init, dummy, 1);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:5];
    [enc setBuffer:st_buf offset:0u atIndex:6];
    [enc setBytes:&rp length:sizeof rp atIndex:7];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    uint32_t tgs = div_up(nr, 256u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_RAY_TRACE]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    bind_buf_or_dummy(enc, ray_init, dummy, 1);
    bind_buf_or_dummy(enc, end_state_out, dummy, 2);
    bind_buf_or_dummy(enc, bounces_out, dummy, 3);
    bind_buf_or_dummy(enc, traj_out, dummy, 4);
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&rp length:sizeof rp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (want_stats) {
        uint32_t n_el = nr;
        uint32_t rmode = 2u;
        bm_acoustics_buf esub = {
            end_state_out.buf,
            end_state_out.off + (size_t)r0 * 8u * sizeof(float)};
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_REDUCE_STATS]];
        bind_buf_or_dummy(enc, esub, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&n_el length:sizeof n_el atIndex:2];
        [enc setBytes:&rmode length:sizeof rmode atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_acoustics_ray_trace_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf c_tab,
    bm_acoustics_buf ray_init, bm_acoustics_buf end_state_out,
    bm_acoustics_buf bounces_out, bm_acoustics_buf traj_out,
    bm_acoustics_buf summary, const bm_acoustics_ray_trace_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st =
        validate_ray_bufs(ctx, c_tab, ray_init, end_state_out, bounces_out,
                          traj_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = ray_encode_core(ctx, mcb, sc, c_tab, ray_init, end_state_out,
                         bounces_out, traj_out, summary, params, 0u,
                         params->n_rays, summary.buf != NULL);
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

bm_status bm_gpu_acoustics_ray_trace_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf c_tab, bm_acoustics_buf ray_init,
    bm_acoustics_buf end_state_out, bm_acoustics_buf bounces_out,
    bm_acoustics_buf traj_out, const bm_acoustics_ray_trace_params *params,
    bm_acoustics_info *info)
{
    int any_priv = 0;
    bm_acoustics_buf null_buf = {NULL, 0u};
    bm_status st =
        validate_ray_bufs(ctx, c_tab, ray_init, end_state_out, bounces_out,
                          traj_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_ACOUSTICS_CPU || ctx->mode == BM_ACOUSTICS_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }

    bm_acoustics_mode eff = ctx->mode;
    if (eff == BM_ACOUSTICS_AUTO) {
        eff = any_priv ? BM_ACOUSTICS_GPU
                       : (params->n_rays >= 2048u ? BM_ACOUSTICS_HETERO
                                                  : BM_ACOUSTICS_GPU);
    }
    if (eff == BM_ACOUSTICS_CPU) {
        return bm_cpu_acoustics_ray_trace_f32(
            shared_f32_ro(c_tab), shared_f32_ro(ray_init),
            shared_f32_rw(end_state_out), shared_u32_rw(bounces_out),
            shared_f32_rw(traj_out), params, info);
    }

    const uint32_t N = params->n_rays;
    uint32_t split = N;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.80;
    if (eff == BM_ACOUSTICS_HETERO) {
        key = ac_shape_key(HOP_RAY, N, params->n_steps, params->n_z, params->dim);
        double frac = hetero_choose_frac(ctx, HOP_RAY, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_acoustics_ray_trace_f32(
                shared_f32_ro(c_tab), shared_f32_ro(ray_init),
                shared_f32_rw(end_state_out), shared_u32_rw(bounces_out),
                shared_f32_rw(traj_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_RAY, key, 0u, N, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            ac_out_stride outs[3] = {
                {end_state_out, 32ull},
                {bounces_out, 8ull},
                {traj_out, ((uint64_t)params->n_steps + 1ull) * 12ull},
            };
            uint32_t s = choose_aligned_split_multi(N, frac, outs, 3u);
            split = (s > 0u && s < N) ? s : N;
        }
    }

    BmAcScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = ray_encode_core(ctx, cb, sc, c_tab, ray_init, end_state_out,
                         bounces_out, traj_out, null_buf, params, 0u, split,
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
    if (split < N) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_acoustics_cpu_ray_trace_range(
            shared_f32_ro(c_tab), shared_f32_ro(ray_init),
            shared_f32_rw(end_state_out), shared_u32_rw(bounces_out),
            shared_f32_rw(traj_out), params, split, N,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > AC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AcStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_ACOUSTICS_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_RAY, key, split, N - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = N - split;
        info->iterations = params->n_steps;
        info->counts[0] = N;
        info->counts[1] = params->n_steps;
        info->counts[2] = params->n_z;
        info->counts[3] = params->dim;
        info->total_value = ((double)hs.total + ctot) / (double)N;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)N);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}
