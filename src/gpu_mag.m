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

#include <baremetal/mag.h>
#include <baremetal/timing.h>

#define BM_MAG_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers and range workers from src/cpu_mag.c
BM_MAG_HIDDEN uint32_t bm_mag_pcores(void);
BM_MAG_HIDDEN void bm_mag_demag_pad_dims(uint32_t nx, uint32_t ny, uint32_t nz,
                                         uint32_t *px_out, uint32_t *py_out,
                                         uint32_t *pz_out);
BM_MAG_HIDDEN bm_status bm_mag_build_demag_kernel_f32(
    uint32_t nx, uint32_t ny, uint32_t nz, float dx, float dy, float dz,
    float *khat_out, uint32_t *px_out, uint32_t *py_out, uint32_t *pz_out,
    double *self_trace_out);
BM_MAG_HIDDEN bm_status bm_mag_cpu_hysteresis_range(
    const float *grains_in, float *loop_out, float *metrics_out,
    float *theta_out, const bm_mag_hysteresis_params *params, uint32_t g0,
    uint32_t g1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
BM_MAG_HIDDEN bm_status bm_mag_cpu_gneb_range(
    const float *systems_in, const float *path_in, float *path_out,
    float *energies_out, float *barriers_out, float *tangents_out,
    const bm_mag_gneb_params *params, uint32_t s0, uint32_t s1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *conv_out);
BM_MAG_HIDDEN bm_status bm_mag_cpu_thermal_range(
    const float *m_in, const float *spins_in, float *m_out, float *avg_out,
    const bm_mag_thermal_params *params, uint32_t s0, uint32_t s1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);

#define MAG_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define MAG_POOL_KEEP 8u
#define MAG_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define MAG_SUM_BYTES ((size_t)BM_MAG_SUMMARY_WORDS * sizeof(uint32_t))
#define MAG_ST_NONFINITE 1u
#define MAG_ST_RANGE 2u
#define MAG_ST_MEMORY 4u
#define MAG_PI 3.14159265358979323846264338327950288
#define MAG_TWO_PI 6.28318530717958647692528676655900577

#define MAG_HETERO_CAL_CALLS 7u
#define MAG_HETERO_WINDOW 64u
#define MAG_HETERO_ALONE_TICK 32u
#define MAG_HETERO_MIN_FRAC 0.15
#define MAG_HETERO_MAX_FRAC 0.98
#define MAG_HETERO_HYSTERESIS 0.03
#define MAG_HETERO_RATE_ALPHA 0.50
#define MAG_HETERO_SNAP_RATIO 1.25
#define MAG_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_mag_mode m)
{
    return m >= BM_MAG_AUTO && m <= BM_MAG_HETERO;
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

typedef struct mag_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mag_mtl_range;

static inline int mtl_ranges_overlap(mag_mtl_range a, mag_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mag_mtl_range *outs, size_t n_outs,
                              const mag_mtl_range *ins, size_t n_ins)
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
    if ((f & MAG_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & MAG_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & MAG_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct mag_out_stride {
    bm_mag_buf buf;
    uint64_t item_bytes;
} mag_out_stride;

static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const mag_out_stride *outs,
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

static inline const float *shared_f32_ro(bm_mag_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_mag_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline int host_safe_norm3(float x, float y, float z, float *ux,
                                  float *uy, float *uz)
{
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return -1;
    float mx = fmaxf(fabsf(x), fmaxf(fabsf(y), fabsf(z)));
    if (!(mx > 0.0f)) return 0;
    float sx = x / mx, sy = y / mx, sz = z / mx;
    float sn = sqrtf(sx * sx + sy * sy + sz * sz);
    *ux = sx / sn;
    *uy = sy / sn;
    *uz = sz / sn;
    return 1;
}

static inline uint32_t tw_c2c_off_for(uint32_t m)
{
    uint32_t off = 0u;
    for (uint32_t k = 2u; k < m; k <<= 1u) off += k;
    return off;
}

static inline uint32_t tw_half_off_for(uint32_t m)
{
    uint32_t off = 0u;
    for (uint32_t k = 2u; k < m; k <<= 1u) off += (k >> 1u) + 1u;
    return off;
}

static inline void fft_row_cfg(uint32_t m, uint32_t *rows_per_tg,
                               uint32_t *t_per_row)
{
    if (m <= 128u) {
        *rows_per_tg = 4u;
        *t_per_row = 32u;
    } else if (m == 256u) {
        *rows_per_tg = 2u;
        *t_per_row = 64u;
    } else if (m == 512u) {
        *rows_per_tg = 2u;
        *t_per_row = 64u;
    } else {
        *rows_per_tg = 1u;
        *t_per_row = 128u;
    }
}

// Host/device shared status structure (96 bytes, 16B-aligned)
typedef struct MagSsq {
    float sc;
    float ss;
} MagSsq;

typedef struct MagStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    float total;
    float aux;
    float peak;
    MagSsq ssq;
    float sky_acc[10]; // {q_sum, q_abs, cx_s, cy_s, cx_a, cy_a, sx_c, sx_s, sy_c, sy_s}
    uint32_t pad[3];
} MagStatHost;

typedef struct MagLlgP {
    uint32_t nx, ny, nz, bc;
    uint32_t mask, stage_mode, want_stats, pad0;
    float c_ex_x, c_ex_y, c_ex_z, c_ani;
    float ux, uy, uz, hx0;
    float hy0, hz0, gp, alpha;
    float stt_c_dl, stt_c_fl, px0, py0;
    float pz0, dt_stage, dt_acc, mu0_ms;
    float k_u, vol_cell, pad1, pad2;
} MagLlgP;

typedef struct MagDemagP {
    uint32_t nx, ny, nz, px;
    uint32_t py, pz, pxh, m;
    uint32_t rows_per_tg, tw_c2c_off, tw_half_off, mode;
    uint32_t mask, want_stats, pad0, pad1;
    float m_s, scale_neg_ms, half_mu0_ms, vol_cell;
    float self_trace, pad2, pad3, pad4;
} MagDemagP;

typedef struct MagSkyP {
    uint32_t nx, ny, dmi_type, bc;
    uint32_t mask, stage_mode, want_stats, pad0;
    float dx, dy, thickness, c_ex_x;
    float c_ex_y, c_ani, c_dmi_x, c_dmi_y;
    float hx0, hy0, hz0, gp;
    float alpha, sot_c_dl, sot_c_fl, psx;
    float psy, zl_ux_dx, zl_uy_dy, zl_c1;
    float zl_c2, dt_stage, dt_acc, mu0_ms;
    float k_u, vol_cell, pad1, pad2;
} MagSkyP;

typedef struct MagHystP {
    uint32_t n_grains, n_field_steps, max_iters, g0;
    uint32_t g1, mask, want_stats, pad0;
    float h_max, mu0, tol, pad1;
} MagHystP;

typedef struct MagGnebP {
    uint32_t n_systems, n_images, n_spins, n_iters;
    uint32_t climbing_image, s0, s1, mask;
    uint32_t want_stats, pad0, pad1, pad2;
    float mu0, spring_k, step_size, damping;
    float tol, pad3, pad4, pad5;
} MagGnebP;

typedef struct MagThermalP {
    uint32_t n_spins, n_steps, k0, k1;
    uint32_t s0, s1, mask, want_stats;
    float dt, mu0, gamma, k_b;
    float alpha, k_u, m_s, vol;
    float temp_k, ux, uy, uz;
    float hx0, hy0, hz0, pad0;
} MagThermalP;

typedef struct MagRedP {
    uint32_t count, stride, col_a, col_b;
    uint32_t mode, pad0, pad1, pad2;
} MagRedP;

typedef struct MagSumP {
    uint32_t iterations, div_tot, div_aux, use_counts;
    uint32_t c0, c1, c2, c3;
    float fixed_aux;
    uint32_t use_fixed_aux, pad0, pad1;
} MagSumP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Helpers, Atomics, Safe Normalization, Stockham FFT, Stats
// ---------------------------------------------------------------------------

static NSString *mag_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define MAG_ST_NONFINITE 1u\n"
        "#define MAG_ST_RANGE 2u\n"
        "#define MAG_ST_MEMORY 4u\n"
        "#define MAG_PI 3.14159265358979323846f\n"
        "#define MAG_TWO_PI 6.28318530717958647693f\n"
        "#define MAG_FOUR_PI 12.56637061435917295385f\n"
        "#define MAG_PHILOX_M0 0xD2511F53u\n"
        "#define MAG_PHILOX_M1 0xCD9E8D57u\n"
        "#define MAG_PHILOX_W0 0x9E3779B9u\n"
        "#define MAG_PHILOX_W1 0xBB67AE85u\n"
        "#define MAG_PHILOX_TAG 0x4D414754u\n"
        "\n"
        "struct MagSsq { float sc; float ss; };\n"
        "struct MagStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint total_u;\n"
        "    atomic_uint aux_u;\n"
        "    atomic_uint peak_u;\n"
        "    MagSsq ssq;\n"
        "    atomic_uint sky_acc_u[10];\n"
        "    uint pad[3];\n"
        "};\n"
        "struct MagLlgP {\n"
        "    uint nx, ny, nz, bc, mask, stage_mode, want_stats, pad0;\n"
        "    float c_ex_x, c_ex_y, c_ex_z, c_ani, ux, uy, uz, hx0;\n"
        "    float hy0, hz0, gp, alpha, stt_c_dl, stt_c_fl, px0, py0;\n"
        "    float pz0, dt_stage, dt_acc, mu0_ms, k_u, vol_cell, pad1, pad2;\n"
        "};\n"
        "struct MagDemagP {\n"
        "    uint nx, ny, nz, px, py, pz, pxh, m;\n"
        "    uint rows_per_tg, tw_c2c_off, tw_half_off, mode;\n"
        "    uint mask, want_stats, pad0, pad1;\n"
        "    float m_s, scale_neg_ms, half_mu0_ms, vol_cell;\n"
        "    float self_trace, pad2, pad3, pad4;\n"
        "};\n"
        "struct MagSkyP {\n"
        "    uint nx, ny, dmi_type, bc, mask, stage_mode, want_stats, pad0;\n"
        "    float dx, dy, thickness, c_ex_x, c_ex_y, c_ani, c_dmi_x, c_dmi_y;\n"
        "    float hx0, hy0, hz0, gp, alpha, sot_c_dl, sot_c_fl, psx;\n"
        "    float psy, zl_ux_dx, zl_uy_dy, zl_c1, zl_c2, dt_stage, dt_acc, mu0_ms;\n"
        "    float k_u, vol_cell, pad1, pad2;\n"
        "};\n"
        "struct MagHystP {\n"
        "    uint n_grains, n_field_steps, max_iters, g0;\n"
        "    uint g1, mask, want_stats, pad0;\n"
        "    float h_max, mu0, tol, pad1;\n"
        "};\n"
        "struct MagGnebP {\n"
        "    uint n_systems, n_images, n_spins, n_iters;\n"
        "    uint climbing_image, s0, s1, mask;\n"
        "    uint want_stats, pad0, pad1, pad2;\n"
        "    float mu0, spring_k, step_size, damping;\n"
        "    float tol, pad3, pad4, pad5;\n"
        "};\n"
        "struct MagThermalP {\n"
        "    uint n_spins, n_steps, k0, k1, s0, s1, mask, want_stats;\n"
        "    float dt, mu0, gamma, k_b, alpha, k_u, m_s, vol;\n"
        "    float temp_k, ux, uy, uz, hx0, hy0, hz0, pad0;\n"
        "};\n"
        "struct MagRedP {\n"
        "    uint count, stride, col_a, col_b, mode, pad0, pad1, pad2;\n"
        "};\n"
        "struct MagSumP {\n"
        "    uint iterations, div_tot, div_aux, use_counts;\n"
        "    uint c0, c1, c2, c3;\n"
        "    float fixed_aux;\n"
        "    uint use_fixed_aux, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline void mag_set_flag(device MagStat *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline bool mag_has_err(device MagStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (MAG_ST_NONFINITE | MAG_ST_RANGE | MAG_ST_MEMORY)) != 0u;\n"
        "}\n"
        "static inline void mag_atomic_add_f(device atomic_uint *addr, float val) {\n"
        "    if (val == 0.0f) return;\n"
        "    uint old_u = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    while (true) {\n"
        "        float nv = as_type<float>(old_u) + val;\n"
        "        uint new_u = as_type<uint>(nv);\n"
        "        if (atomic_compare_exchange_weak_explicit(addr, &old_u, new_u,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline void mag_atomic_max_pos_f(device atomic_uint *addr, float val) {\n"
        "    if (!(val > 0.0f)) return;\n"
        "    uint nv = as_type<uint>(val);\n"
        "    atomic_fetch_max_explicit(addr, nv, memory_order_relaxed);\n"
        "}\n"
        "static inline bool mag_check_pos(float v) {\n"
        "    if (!isfinite(v) || !(v >= FLT_MIN)) return false;\n"
        "    float inv = 1.0f / v;\n"
        "    return isfinite(inv) && inv > 0.0f;\n"
        "}\n"
        "static inline float mag_sqrt(float v) {\n"
        "    if (!(v > 0.0f)) return (v == 0.0f) ? 0.0f : NAN;\n"
        "    return sqrt(v);\n"
        "}\n"
        "static inline int mag_safe_norm3(float x, float y, float z,\n"
        "                                 thread float &ux, thread float &uy, thread float &uz) {\n"
        "    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return -1;\n"
        "    float ax = fabs(x), ay = fabs(y), az = fabs(z);\n"
        "    float mx = ax > ay ? ax : ay;\n"
        "    if (az > mx) mx = az;\n"
        "    if (!(mx > 0.0f)) return 0;\n"
        "    float sx = x / mx, sy = y / mx, sz = z / mx;\n"
        "    float sn = sqrt(sx * sx + sy * sy + sz * sz);\n"
        "    if (!isfinite(sn) || !(sn > 0.0f)) return -1;\n"
        "    ux = sx / sn; uy = sy / sn; uz = sz / sn;\n"
        "    return 1;\n"
        "}\n"
        "static inline int mag_fast_renorm3(float x, float y, float z,\n"
        "                                   thread float &ux, thread float &uy, thread float &uz) {\n"
        "    float r2 = x * x + y * y + z * z;\n"
        "    if (r2 >= 1e-12f && r2 <= 1e12f) {\n"
        "        float n = sqrt(r2);\n"
        "        ux = x / n; uy = y / n; uz = z / n;\n"
        "        return 1;\n"
        "    }\n"
        "    return mag_safe_norm3(x, y, z, ux, uy, uz);\n"
        "}\n"
        "static inline float2 ssq_add_f(float2 acc, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return acc;\n"
        "    if (!isfinite(ax)) return float2(ax, 1.0f);\n"
        "    if (!isfinite(acc.x)) return acc;\n"
        "    if (acc.x == 0.0f) return float2(ax, 1.0f);\n"
        "    if (ax > acc.x) {\n"
        "        float r = acc.x / ax;\n"
        "        return float2(ax, acc.y * r * r + 1.0f);\n"
        "    }\n"
        "    float r = ax / acc.x;\n"
        "    return float2(acc.x, acc.y + r * r);\n"
        "}\n"
        "static inline float2 ssq_merge_f(float2 a, float2 b) {\n"
        "    if (b.x == 0.0f) return a;\n"
        "    if (!isfinite(b.x) || !isfinite(b.y)) return b;\n"
        "    if (!isfinite(a.x) || !isfinite(a.y)) return a;\n"
        "    if (a.x == 0.0f) return b;\n"
        "    if (b.x > a.x) {\n"
        "        float r = a.x / b.x;\n"
        "        return float2(b.x, b.y + a.y * r * r);\n"
        "    }\n"
        "    float r = b.x / a.x;\n"
        "    return float2(a.x, a.y + b.y * r * r);\n"
        "}\n"
        "static inline uint swz16(uint i) { return i ^ (((i >> 4) ^ (i >> 8)) & 15u); }\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_tw(float2 a, float2 w, bool inv) {\n"
        "    float wi = inv ? -w.y : w.y;\n"
        "    return float2(fma(a.x, w.x, -a.y * wi), fma(a.x, wi, a.y * w.x));\n"
        "}\n"
        "static inline void radix2(thread float2 &x0, thread float2 &x1) {\n"
        "    float2 a = x0 + x1, b = x0 - x1;\n"
        "    x0 = a; x1 = b;\n"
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
        "static inline void fft_sync(uint t_stride) {\n"
        "    if (t_stride <= 32u) simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    else threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "// General in-place TG-SRAM C2C FFT for any power-of-2 N in [2, 1024]\n"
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
        "            float2 a = sm[base + swz16(i)], b = sm[base + swz16(r)];\n"
        "            sm[base + swz16(i)] = b; sm[base + swz16(r)] = a;\n"
        "        }\n"
        "    }\n"
        "    fft_sync(t_stride);\n"
        "    uint stage = 0u;\n"
        "    if ((logn & 1u) != 0u) {\n"
        "        uint nbf = N >> 1u;\n"
        "        for (uint k = t; k < nbf; k += t_stride) {\n"
        "            uint i0 = 2u * k;\n"
        "            float2 v0 = sm[base + swz16(i0)], v1 = sm[base + swz16(i0 + 1u)];\n"
        "            radix2(v0, v1);\n"
        "            sm[base + swz16(i0)] = v0; sm[base + swz16(i0 + 1u)] = v1;\n"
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
        "            float2 v0 = sm[base + swz16(i0)];\n"
        "            float2 v1 = sm[base + swz16(i0 + m)];\n"
        "            float2 v2 = sm[base + swz16(i0 + 2u * m)];\n"
        "            float2 v3 = sm[base + swz16(i0 + 3u * m)];\n"
        "            if (j > 0u) {\n"
        "                uint a = j * step;\n"
        "                v1 = cmul_tw(v1, tw[(2u * a) & mask], inv);\n"
        "                v2 = cmul_tw(v2, tw[(1u * a) & mask], inv);\n"
        "                v3 = cmul_tw(v3, tw[(3u * a) & mask], inv);\n"
        "            }\n"
        "            radix4(v0, v2, v1, v3, inv);\n"
        "            sm[base + swz16(i0)]          = v0;\n"
        "            sm[base + swz16(i0 + m)]      = v2;\n"
        "            sm[base + swz16(i0 + 2u * m)] = v1;\n"
        "            sm[base + swz16(i0 + 3u * m)] = v3;\n"
        "        }\n"
        "        fft_sync(t_stride);\n"
        "    }\n"
        "}\n"
        "// 3-component fused TG-SRAM C2C FFT (3x fewer barriers, 3x ALU/barrier!)\n"
        "static inline void fft_c2c_sm_3x(threadgroup float2 *sm, uint base,\n"
        "                                 uint N, uint t, uint t_stride,\n"
        "                                 device const float2 *tw, bool inv) {\n"
        "    uint b0 = base, b1 = base + N, b2 = base + 2u * N;\n"
        "    if (N == 2u) {\n"
        "        if (t == 0u) {\n"
        "            for (uint c = 0u; c < 3u; c++) {\n"
        "                uint bc = base + c * N;\n"
        "                float2 v0 = sm[bc + swz16(0u)], v1 = sm[bc + swz16(1u)];\n"
        "                radix2(v0, v1);\n"
        "                sm[bc + swz16(0u)] = v0; sm[bc + swz16(1u)] = v1;\n"
        "            }\n"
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
        "            float2 a0 = sm[b0 + si], a1 = sm[b1 + si], a2 = sm[b2 + si];\n"
        "            sm[b0 + si] = sm[b0 + sr]; sm[b0 + sr] = a0;\n"
        "            sm[b1 + si] = sm[b1 + sr]; sm[b1 + sr] = a1;\n"
        "            sm[b2 + si] = sm[b2 + sr]; sm[b2 + sr] = a2;\n"
        "        }\n"
        "    }\n"
        "    fft_sync(t_stride);\n"
        "    uint stage = 0u;\n"
        "    if ((logn & 1u) != 0u) {\n"
        "        uint nbf = N >> 1u;\n"
        "        for (uint k = t; k < nbf; k += t_stride) {\n"
        "            uint s0 = swz16(2u * k), s1 = swz16(2u * k + 1u);\n"
        "            float2 x0 = sm[b0 + s0], x1 = sm[b0 + s1]; radix2(x0, x1); sm[b0 + s0] = x0; sm[b0 + s1] = x1;\n"
        "            float2 y0 = sm[b1 + s0], y1 = sm[b1 + s1]; radix2(y0, y1); sm[b1 + s0] = y0; sm[b1 + s1] = y1;\n"
        "            float2 z0 = sm[b2 + s0], z1 = sm[b2 + s1]; radix2(z0, z1); sm[b2 + s0] = z0; sm[b2 + s1] = z1;\n"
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
        "            float2 w1, w2, w3;\n"
        "            if (j > 0u) {\n"
        "                uint a = j * step;\n"
        "                w1 = tw[(2u * a) & mask]; w2 = tw[(1u * a) & mask]; w3 = tw[(3u * a) & mask];\n"
        "            }\n"
        "            for (uint c = 0u; c < 3u; c++) {\n"
        "                uint bc = base + c * N;\n"
        "                float2 v0 = sm[bc + s0], v1 = sm[bc + s1], v2 = sm[bc + s2], v3 = sm[bc + s3];\n"
        "                if (j > 0u) {\n"
        "                    v1 = cmul_tw(v1, w1, inv); v2 = cmul_tw(v2, w2, inv); v3 = cmul_tw(v3, w3, inv);\n"
        "                }\n"
        "                radix4(v0, v2, v1, v3, inv);\n"
        "                sm[bc + s0] = v0; sm[bc + s1] = v2; sm[bc + s2] = v1; sm[bc + s3] = v3;\n"
        "            }\n"
        "        }\n"
        "        fft_sync(t_stride);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_init_stat(device MagStat *st [[buffer(0)]],\n"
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
        "    for (uint i = 0u; i < 10u; i++) {\n"
        "        atomic_store_explicit(&st->sky_acc_u[i], 0u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_reduce_stats(\n"
        "    device const float *arr [[buffer(0)]],\n"
        "    device MagStat *st [[buffer(1)]],\n"
        "    constant MagRedP &p [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    threadgroup float2 s_ssq[256];\n"
        "    threadgroup float s_pk[256];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    float pk = 0.0f;\n"
        "    bool nf = false;\n"
        "    for (uint i = tid; i < p.count; i += T) {\n"
        "        float v = arr[i];\n"
        "        if (!isfinite(v)) { nf = true; continue; }\n"
        "        acc = ssq_add_f(acc, v);\n"
        "        float av = fabs(v);\n"
        "        if (av > pk) pk = av;\n"
        "    }\n"
        "    if (nf) mag_set_flag(st, MAG_ST_NONFINITE);\n"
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
        "        st->ssq.sc = s_ssq[0].x;\n"
        "        st->ssq.ss = s_ssq[0].y;\n"
        "        atomic_store_explicit(&st->peak_u, as_type<uint>(s_pk[0]), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(\n"
        "    device const MagStat *st [[buffer(0)]],\n"
        "    device uint *sum_out [[buffer(1)]],\n"
        "    constant MagSumP &p [[buffer(2)]],\n"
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
        "        fl |= MAG_ST_NONFINITE;\n"
        "    }\n"
        "    float scode = 0.0f;\n"
        "    if ((fl & MAG_ST_MEMORY) != 0u) scode = 3.0f;\n"
        "    else if ((fl & MAG_ST_NONFINITE) != 0u) scode = 1.0f;\n"
        "    else if ((fl & MAG_ST_RANGE) != 0u) scode = 2.0f;\n"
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
// MSL Part 2: Pillar 1 (2D/3D LLG+STT) & Pillar 2 (2D/3D FFT Newell Demag)
// ---------------------------------------------------------------------------

static NSString *mag_msl_part2(void)
{
    static const char s[] =
        "\n"
        "// === PILLAR 1: 2D/3D LLG + Slonczewski STT Dynamics ===\n"
        "kernel void k_llg_init(\n"
        "    device const float *m_in [[buffer(0)]],\n"
        "    device const float *h_ext_in [[buffer(1)]],\n"
        "    device const float *p_spin_in [[buffer(2)]],\n"
        "    device float *m_cur [[buffer(3)]],\n"
        "    device float *p_norm [[buffer(4)]],\n"
        "    device MagStat *st [[buffer(5)]],\n"
        "    constant MagLlgP &p [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    const uint vox = p.nx * p.ny * p.nz;\n"
        "    const bool has_h = (p.mask & 1u) != 0u;\n"
        "    const bool has_p = (p.mask & 2u) != 0u;\n"
        "    const bool has_stt = (p.mask & 16u) != 0u;\n"
        "    uint lfl = 0u;\n"
        "    for (uint i = gid; i < vox; i += gsz) {\n"
        "        float ux, uy, uz;\n"
        "        int ok = mag_safe_norm3(m_in[i], m_in[vox + i], m_in[2u * vox + i], ux, uy, uz);\n"
        "        if (ok < 0) lfl |= MAG_ST_NONFINITE;\n"
        "        else if (ok == 0) lfl |= MAG_ST_RANGE;\n"
        "        else {\n"
        "            m_cur[i] = ux; m_cur[vox + i] = uy; m_cur[2u * vox + i] = uz;\n"
        "        }\n"
        "        if (has_h) {\n"
        "            if (!isfinite(h_ext_in[i]) || !isfinite(h_ext_in[vox + i]) ||\n"
        "                !isfinite(h_ext_in[2u * vox + i])) lfl |= MAG_ST_NONFINITE;\n"
        "        }\n"
        "        if (has_p) {\n"
        "            float px, py, pz;\n"
        "            int pok = mag_safe_norm3(p_spin_in[i], p_spin_in[vox + i], p_spin_in[2u * vox + i], px, py, pz);\n"
        "            if (pok < 0) lfl |= MAG_ST_NONFINITE;\n"
        "            else if (has_stt && pok == 0) lfl |= MAG_ST_RANGE;\n"
        "            if (has_stt && pok > 0) {\n"
        "                p_norm[i] = px; p_norm[vox + i] = py; p_norm[2u * vox + i] = pz;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lfl != 0u) mag_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "// 2.5D Z-streaming 16x16 XY halo-tiled LLG+STT stage kernel\n"
        "kernel void k_llg_stage(\n"
        "    device const float *m_src [[buffer(0)]],\n"
        "    device const float *m_cur [[buffer(1)]],\n"
        "    device float *m_acc [[buffer(2)]],\n"
        "    device float *m_dst [[buffer(3)]],\n"
        "    device const float *h_ext_in [[buffer(4)]],\n"
        "    device const float *p_norm [[buffer(5)]],\n"
        "    device MagStat *st [[buffer(6)]],\n"
        "    constant MagLlgP &p [[buffer(7)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    const uint plane = nx * ny, vox = plane * nz;\n"
        "    const bool periodic = (p.bc == 1u);\n"
        "    const bool has_h = (p.mask & 1u) != 0u;\n"
        "    const bool has_p = (p.mask & 2u) != 0u;\n"
        "    const bool has_ex = (p.mask & 4u) != 0u;\n"
        "    const bool has_ani = (p.mask & 8u) != 0u;\n"
        "    const bool has_stt = (p.mask & 16u) != 0u;\n"
        "    const int x0 = int(tgid.x * 16u) - 1;\n"
        "    const int y0 = int(tgid.y * 16u) - 1;\n"
        "    const uint gx = tgid.x * 16u + ltid.x;\n"
        "    const uint gy = tgid.y * 16u + ltid.y;\n"
        "    const bool inb = (gx < nx && gy < ny);\n"
        "    const uint tc = (ltid.y + 1u) * 18u + (ltid.x + 1u);\n"
        "\n"
        "    threadgroup float smx[3][324], smy[3][324], smz[3][324];\n"
        "    const uint z_init_m = (nz > 1u && periodic) ? (nz - 1u) : 0u;\n"
        "    for (uint li = tid; li < 324u; li += 256u) {\n"
        "        uint ly = li / 18u, lx = li - ly * 18u;\n"
        "        int cx_r = x0 + int(lx), cy_r = y0 + int(ly);\n"
        "        uint cx = periodic ? uint((cx_r % int(nx) + int(nx)) % int(nx)) : uint(clamp(cx_r, 0, int(nx) - 1));\n"
        "        uint cy = periodic ? uint((cy_r % int(ny) + int(ny)) % int(ny)) : uint(clamp(cy_r, 0, int(ny) - 1));\n"
        "        uint ci0 = cy * nx + cx;\n"
        "        smx[1][li] = m_src[ci0]; smy[1][li] = m_src[vox + ci0]; smz[1][li] = m_src[2u * vox + ci0];\n"
        "        uint cim = z_init_m * plane + ci0;\n"
        "        smx[0][li] = m_src[cim]; smy[0][li] = m_src[vox + cim]; smz[0][li] = m_src[2u * vox + cim];\n"
        "    }\n"
        "    uint lfl = 0u;\n"
        "    uint sm = 0u, sc = 1u, sp = 2u;\n"
        "    for (uint gz = 0u; gz < nz; gz++) {\n"
        "        uint zload = (gz + 1u < nz) ? (gz + 1u) : (periodic ? 0u : (nz - 1u));\n"
        "        for (uint li = tid; li < 324u; li += 256u) {\n"
        "            uint ly = li / 18u, lx = li - ly * 18u;\n"
        "            int cx_r = x0 + int(lx), cy_r = y0 + int(ly);\n"
        "            uint cx = periodic ? uint((cx_r % int(nx) + int(nx)) % int(nx)) : uint(clamp(cx_r, 0, int(nx) - 1));\n"
        "            uint cy = periodic ? uint((cy_r % int(ny) + int(ny)) % int(ny)) : uint(clamp(cy_r, 0, int(ny) - 1));\n"
        "            uint ci = zload * plane + cy * nx + cx;\n"
        "            smx[sp][li] = m_src[ci]; smy[sp][li] = m_src[vox + ci]; smz[sp][li] = m_src[2u * vox + ci];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (inb) {\n"
        "            uint idx = gz * plane + gy * nx + gx;\n"
        "            float mx = smx[sc][tc], my = smy[sc][tc], mz = smz[sc][tc];\n"
        "            float hx = has_h ? h_ext_in[idx] : p.hx0;\n"
        "            float hy = has_h ? h_ext_in[vox + idx] : p.hy0;\n"
        "            float hz = has_h ? h_ext_in[2u * vox + idx] : p.hz0;\n"
        "            if (has_ex) {\n"
        "                if (nx > 1u) {\n"
        "                    hx = fma(p.c_ex_x, smx[sc][tc - 1u] + smx[sc][tc + 1u] - 2.0f * mx, hx);\n"
        "                    hy = fma(p.c_ex_x, smy[sc][tc - 1u] + smy[sc][tc + 1u] - 2.0f * my, hy);\n"
        "                    hz = fma(p.c_ex_x, smz[sc][tc - 1u] + smz[sc][tc + 1u] - 2.0f * mz, hz);\n"
        "                }\n"
        "                if (ny > 1u) {\n"
        "                    hx = fma(p.c_ex_y, smx[sc][tc - 18u] + smx[sc][tc + 18u] - 2.0f * mx, hx);\n"
        "                    hy = fma(p.c_ex_y, smy[sc][tc - 18u] + smy[sc][tc + 18u] - 2.0f * my, hy);\n"
        "                    hz = fma(p.c_ex_y, smz[sc][tc - 18u] + smz[sc][tc + 18u] - 2.0f * mz, hz);\n"
        "                }\n"
        "                if (nz > 1u) {\n"
        "                    hx = fma(p.c_ex_z, smx[sm][tc] + smx[sp][tc] - 2.0f * mx, hx);\n"
        "                    hy = fma(p.c_ex_z, smy[sm][tc] + smy[sp][tc] - 2.0f * my, hy);\n"
        "                    hz = fma(p.c_ex_z, smz[sm][tc] + smz[sp][tc] - 2.0f * mz, hz);\n"
        "                }\n"
        "            }\n"
        "            if (has_ani) {\n"
        "                float md = mx * p.ux + my * p.uy + mz * p.uz;\n"
        "                float asc = p.c_ani * md;\n"
        "                hx = fma(asc, p.ux, hx); hy = fma(asc, p.uy, hy); hz = fma(asc, p.uz, hz);\n"
        "            }\n"
        "            float c1x = my * hz - mz * hy, c1y = mz * hx - mx * hz, c1z = mx * hy - my * hx;\n"
        "            float c2x = my * c1z - mz * c1y, c2y = mz * c1x - mx * c1z, c2z = mx * c1y - my * c1x;\n"
        "            float kx = -p.gp * fma(p.alpha, c2x, c1x);\n"
        "            float ky = -p.gp * fma(p.alpha, c2y, c1y);\n"
        "            float kz = -p.gp * fma(p.alpha, c2z, c1z);\n"
        "            if (has_stt) {\n"
        "                float px = has_p ? p_norm[idx] : p.px0;\n"
        "                float py = has_p ? p_norm[vox + idx] : p.py0;\n"
        "                float pz = has_p ? p_norm[2u * vox + idx] : p.pz0;\n"
        "                float q1x = my * pz - mz * py, q1y = mz * px - mx * pz, q1z = mx * py - my * px;\n"
        "                float q2x = my * q1z - mz * q1y, q2y = mz * q1x - mx * q1z, q2z = mx * q1y - my * q1x;\n"
        "                kx += p.stt_c_dl * q2x - p.stt_c_fl * q1x;\n"
        "                ky += p.stt_c_dl * q2y - p.stt_c_fl * q1y;\n"
        "                kz += p.stt_c_dl * q2z - p.stt_c_fl * q1z;\n"
        "            }\n"
        "            if (!isfinite(kx) || !isfinite(ky) || !isfinite(kz)) lfl |= MAG_ST_NONFINITE;\n"
        "            if (p.stage_mode == 0u) {\n"
        "                m_acc[idx] = fma(p.dt_acc, kx, mx);\n"
        "                m_acc[vox + idx] = fma(p.dt_acc, ky, my);\n"
        "                m_acc[2u * vox + idx] = fma(p.dt_acc, kz, mz);\n"
        "                m_dst[idx] = fma(p.dt_stage, kx, mx);\n"
        "                m_dst[vox + idx] = fma(p.dt_stage, ky, my);\n"
        "                m_dst[2u * vox + idx] = fma(p.dt_stage, kz, mz);\n"
        "            } else if (p.stage_mode == 1u) {\n"
        "                m_acc[idx] = fma(p.dt_acc, kx, m_acc[idx]);\n"
        "                m_acc[vox + idx] = fma(p.dt_acc, ky, m_acc[vox + idx]);\n"
        "                m_acc[2u * vox + idx] = fma(p.dt_acc, kz, m_acc[2u * vox + idx]);\n"
        "                m_dst[idx] = fma(p.dt_stage, kx, m_cur[idx]);\n"
        "                m_dst[vox + idx] = fma(p.dt_stage, ky, m_cur[vox + idx]);\n"
        "                m_dst[2u * vox + idx] = fma(p.dt_stage, kz, m_cur[2u * vox + idx]);\n"
        "            } else {\n"
        "                float ux, uy, uz;\n"
        "                if (mag_fast_renorm3(fma(p.dt_acc, kx, m_acc[idx]),\n"
        "                                     fma(p.dt_acc, ky, m_acc[vox + idx]),\n"
        "                                     fma(p.dt_acc, kz, m_acc[2u * vox + idx]),\n"
        "                                     ux, uy, uz) <= 0) {\n"
        "                    lfl |= MAG_ST_NONFINITE;\n"
        "                    ux = 0.0f; uy = 0.0f; uz = 1.0f;\n"
        "                }\n"
        "                m_dst[idx] = ux; m_dst[vox + idx] = uy; m_dst[2u * vox + idx] = uz;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint tmp = sm; sm = sc; sc = sp; sp = tmp;\n"
        "    }\n"
        "    if (lfl != 0u) mag_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "kernel void k_llg_post(\n"
        "    device const float *m_out [[buffer(0)]],\n"
        "    device const float *h_ext_in [[buffer(1)]],\n"
        "    device float *heff_out [[buffer(2)]],\n"
        "    device float *energy_out [[buffer(3)]],\n"
        "    device MagStat *st [[buffer(4)]],\n"
        "    constant MagLlgP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    const uint plane = nx * ny, vox = plane * nz;\n"
        "    const bool periodic = (p.bc == 1u);\n"
        "    const bool has_h = (p.mask & 1u) != 0u;\n"
        "    const bool has_ex = (p.mask & 4u) != 0u;\n"
        "    const bool has_ani = (p.mask & 8u) != 0u;\n"
        "    const bool w_heff = (p.mask & 32u) != 0u;\n"
        "    const bool w_eng = (p.mask & 64u) != 0u;\n"
        "    float e_sum = 0.0f, mz_sum = 0.0f;\n"
        "    uint lfl = 0u;\n"
        "    for (uint idx = gid; idx < vox; idx += gsz) {\n"
        "        uint z = idx / plane, rem = idx - z * plane;\n"
        "        uint y = rem / nx, x = rem - y * nx;\n"
        "        uint xm = x > 0u ? (x - 1u) : (periodic ? nx - 1u : 0u);\n"
        "        uint xp = (x + 1u < nx) ? (x + 1u) : (periodic ? 0u : nx - 1u);\n"
        "        uint ym = y > 0u ? (y - 1u) : (periodic ? ny - 1u : 0u);\n"
        "        uint yp = (y + 1u < ny) ? (y + 1u) : (periodic ? 0u : ny - 1u);\n"
        "        uint zm = z > 0u ? (z - 1u) : (periodic ? nz - 1u : 0u);\n"
        "        uint zp = (z + 1u < nz) ? (z + 1u) : (periodic ? 0u : nz - 1u);\n"
        "        uint base = z * plane + y * nx;\n"
        "        float mx = m_out[idx], my = m_out[vox + idx], mz = m_out[2u * vox + idx];\n"
        "        float ex_x = 0.0f, ex_y = 0.0f, ex_z = 0.0f;\n"
        "        if (has_ex) {\n"
        "            if (nx > 1u) {\n"
        "                ex_x += p.c_ex_x * (m_out[base + xm] + m_out[base + xp] - 2.0f * mx);\n"
        "                ex_y += p.c_ex_x * (m_out[vox + base + xm] + m_out[vox + base + xp] - 2.0f * my);\n"
        "                ex_z += p.c_ex_x * (m_out[2u * vox + base + xm] + m_out[2u * vox + base + xp] - 2.0f * mz);\n"
        "            }\n"
        "            if (ny > 1u) {\n"
        "                uint bym = z * plane + ym * nx, byp = z * plane + yp * nx;\n"
        "                ex_x += p.c_ex_y * (m_out[bym + x] + m_out[byp + x] - 2.0f * mx);\n"
        "                ex_y += p.c_ex_y * (m_out[vox + bym + x] + m_out[vox + byp + x] - 2.0f * my);\n"
        "                ex_z += p.c_ex_y * (m_out[2u * vox + bym + x] + m_out[2u * vox + byp + x] - 2.0f * mz);\n"
        "            }\n"
        "            if (nz > 1u) {\n"
        "                uint bzm = zm * plane + y * nx, bzp = zp * plane + y * nx;\n"
        "                ex_x += p.c_ex_z * (m_out[bzm + x] + m_out[bzp + x] - 2.0f * mx);\n"
        "                ex_y += p.c_ex_z * (m_out[vox + bzm + x] + m_out[vox + bzp + x] - 2.0f * my);\n"
        "                ex_z += p.c_ex_z * (m_out[2u * vox + bzm + x] + m_out[2u * vox + bzp + x] - 2.0f * mz);\n"
        "            }\n"
        "        }\n"
        "        float ax_f = 0.0f, ay_f = 0.0f, az_f = 0.0f, md = 0.0f;\n"
        "        if (has_ani) {\n"
        "            md = mx * p.ux + my * p.uy + mz * p.uz;\n"
        "            float asc = p.c_ani * md;\n"
        "            ax_f = asc * p.ux; ay_f = asc * p.uy; az_f = asc * p.uz;\n"
        "        }\n"
        "        float zx = has_h ? h_ext_in[idx] : p.hx0;\n"
        "        float zy = has_h ? h_ext_in[vox + idx] : p.hy0;\n"
        "        float zz = has_h ? h_ext_in[2u * vox + idx] : p.hz0;\n"
        "        float hx = ex_x + ax_f + zx, hy = ex_y + ay_f + zy, hz = ex_z + az_f + zz;\n"
        "        if (w_heff) {\n"
        "            if (!isfinite(hx) || !isfinite(hy) || !isfinite(hz)) lfl |= MAG_ST_NONFINITE;\n"
        "            heff_out[idx] = hx; heff_out[vox + idx] = hy; heff_out[2u * vox + idx] = hz;\n"
        "        }\n"
        "        float e_loc = (has_ex ? -0.5f * p.mu0_ms * (mx * ex_x + my * ex_y + mz * ex_z) : 0.0f)\n"
        "                    + (has_ani ? -p.k_u * md * md : 0.0f)\n"
        "                    - p.mu0_ms * (mx * zx + my * zy + mz * zz);\n"
        "        if (!isfinite(e_loc)) lfl |= MAG_ST_NONFINITE;\n"
        "        if (w_eng) energy_out[idx] = e_loc;\n"
        "        e_sum += e_loc;\n"
        "        mz_sum += mz;\n"
        "    }\n"
        "    if (lfl != 0u) mag_set_flag(st, lfl);\n"
        "    if (p.want_stats != 0u) {\n"
        "        threadgroup float se[256], smz[256];\n"
        "        se[tid] = e_sum; smz[tid] = mz_sum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = T >> 1u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off) { se[tid] += se[tid + off]; smz[tid] += smz[tid + off]; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            mag_atomic_add_f(&st->total_u, se[0] * p.vol_cell);\n"
        "            mag_atomic_add_f(&st->aux_u, smz[0]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// === PILLAR 2: 2D/3D Pruned Zero-Padded FFT Newell Demagnetization ===\n"
        "kernel void k_demag_val(\n"
        "    device const float *m_in [[buffer(0)]],\n"
        "    device const float *khat [[buffer(1)]],\n"
        "    device float *hd_out [[buffer(2)]],\n"
        "    device MagStat *st [[buffer(3)]],\n"
        "    constant MagDemagP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    const uint tot = 3u * p.nx * p.ny * p.nz;\n"
        "    bool nf = false;\n"
        "    for (uint i = gid; i < tot; i += gsz) {\n"
        "        if (!isfinite(m_in[i])) nf = true;\n"
        "    }\n"
        "    if (nf) { mag_set_flag(st, MAG_ST_NONFINITE); return; }\n"
        "    if (p.nx == 1u && p.ny == 1u && p.nz == 1u && gid == 0u) {\n"
        "        float h0 = -p.m_s * khat[0] * m_in[0];\n"
        "        float h1 = -p.m_s * khat[1] * m_in[1];\n"
        "        float h2 = -p.m_s * khat[2] * m_in[2];\n"
        "        hd_out[0] = h0;\n"
        "        hd_out[1] = h1;\n"
        "        hd_out[2] = h2;\n"
        "        if (!isfinite(h0) || !isfinite(h1) || !isfinite(h2)) {\n"
        "            mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_demag_row_r2c(\n"
        "    device const float *m_in [[buffer(0)]],\n"
        "    device float2 *c_out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device MagStat *st [[buffer(4)]],\n"
        "    constant MagDemagP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint T = T2.x, comp = tgid.y;\n"
        "    if (comp >= 3u) return;\n"
        "    uint total_rows = p.nz * p.ny;\n"
        "    uint R = p.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid.x * R + rl;\n"
        "    uint M = p.m, mh = M >> 1u, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    uint z = row_id / p.ny, y = row_id - z * p.ny;\n"
        "    ulong vox = ulong(total_rows) * ulong(p.nx);\n"
        "    ulong spec_n = ulong(p.nz) * ulong(p.py) * ulong(p.pxh);\n"
        "    ulong in_ro = ulong(comp) * vox + ulong(row_id) * ulong(p.nx);\n"
        "    device float2 *xo = c_out + ulong(comp) * spec_n + (ulong(z) * p.py + y) * ulong(p.pxh);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + p.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + p.tw_half_off;\n"
        "    bool nf = false;\n"
        "    if (act) {\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            uint x0 = 2u * j, x1 = x0 + 1u;\n"
        "            float a = (x0 < p.nx) ? m_in[in_ro + x0] : 0.0f;\n"
        "            float b = (x1 < p.nx) ? m_in[in_ro + x1] : 0.0f;\n"
        "            if (!isfinite(a) || !isfinite(b)) nf = true;\n"
        "            sm[base + swz16(j)] = float2(a, b);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    if (nf) mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "    fft_sync(t_row);\n"
        "    fft_c2c_sm(sm, base, M, t, t_row, tw_c2c, false);\n"
        "    if (act) {\n"
        "        const bool is2d = (p.pz == 1u);\n"
        "        ulong ny_u = ulong(p.ny | 1u), s2d = ulong(p.pxh) * ny_u;\n"
        "        device float2 *xo2 = c_out + ulong(comp) * s2d + ulong(y);\n"
        "        if (t == 0u) {\n"
        "            float2 dc = sm[base + swz16(0u)];\n"
        "            float2 v0 = float2(dc.x + dc.y, 0.0f), vm = float2(dc.x - dc.y, 0.0f);\n"
        "            if (is2d) { xo2[0ul] = v0; xo2[ulong(M) * ny_u] = vm; }\n"
        "            else { xo[0u] = v0; xo[M] = vm; }\n"
        "            if (mh > 0u) {\n"
        "                float2 zm = sm[base + swz16(mh)];\n"
        "                float2 vh = float2(zm.x, -zm.y);\n"
        "                if (is2d) xo2[ulong(mh) * ny_u] = vh;\n"
        "                else xo[mh] = vh;\n"
        "            }\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = sm[base + swz16(k)], b = sm[base + swz16(mk)];\n"
        "            float2 e = float2(0.5f * a.x + 0.5f * b.x, 0.5f * a.y - 0.5f * b.y);\n"
        "            float2 o = float2(0.5f * a.y + 0.5f * b.y, 0.5f * b.x - 0.5f * a.x);\n"
        "            float2 w = cmul(tw_half[k], o);\n"
        "            float2 vk = e + w, vmk = float2(e.x - w.x, -(e.y - w.y));\n"
        "            if (is2d) { xo2[ulong(k) * ny_u] = vk; xo2[ulong(mk) * ny_u] = vmk; }\n"
        "            else { xo[k] = vk; xo[mk] = vmk; }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_demag_row_c2r(\n"
        "    device const float2 *c_in [[buffer(0)]],\n"
        "    device float *hd_out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device MagStat *st [[buffer(4)]],\n"
        "    constant MagDemagP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint T = T2.x, comp = tgid.y;\n"
        "    if (comp >= 3u) return;\n"
        "    uint total_rows = p.nz * p.ny;\n"
        "    uint R = p.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid.x * R + rl;\n"
        "    uint M = p.m, mh = M >> 1u, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    uint z = row_id / p.ny, y = row_id - z * p.ny;\n"
        "    ulong vox = ulong(total_rows) * ulong(p.nx);\n"
        "    ulong spec_n = ulong(p.nz) * ulong(p.py) * ulong(p.pxh);\n"
        "    device const float2 *xi = c_in + ulong(comp) * spec_n + (ulong(z) * p.py + y) * ulong(p.pxh);\n"
        "    device float *xo = hd_out + ulong(comp) * vox + ulong(row_id) * ulong(p.nx);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + p.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + p.tw_half_off;\n"
        "    if (act) {\n"
        "        const bool is2d = (p.pz == 1u);\n"
        "        ulong ny_u = ulong(p.ny | 1u), s2d = ulong(p.pxh) * ny_u;\n"
        "        device const float2 *xi2 = c_in + ulong(comp) * s2d + ulong(y);\n"
        "        if (t == 0u) {\n"
        "            float x0 = is2d ? xi2[0ul].x : xi[0u].x;\n"
        "            float xm = is2d ? xi2[ulong(M) * ny_u].x : xi[M].x;\n"
        "            sm[base + swz16(0u)] = float2(x0 + xm, x0 - xm);\n"
        "            if (mh > 0u) {\n"
        "                float2 xh = is2d ? xi2[ulong(mh) * ny_u] : xi[mh];\n"
        "                sm[base + swz16(mh)] = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "            }\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = is2d ? xi2[ulong(k) * ny_u] : xi[k];\n"
        "            float2 b = is2d ? xi2[ulong(mk) * ny_u] : xi[mk];\n"
        "            float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "            float2 d = float2(a.x - b.x, a.y + b.y);\n"
        "            float2 w = tw_half[k];\n"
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
        "        // R2C pack produces 2*M*z = px*z, so scale_neg_ms = -Ms/(px*py*pz) is exact\n"
        "        float sc = p.scale_neg_ms;\n"
        "        bool nf = false;\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float2 v = sm[base + swz16(j)] * sc;\n"
        "            if (2u * j < p.nx) {\n"
        "                if (!isfinite(v.x)) nf = true;\n"
        "                xo[2u * j] = v.x;\n"
        "            }\n"
        "            if (2u * j + 1u < p.nx) {\n"
        "                if (!isfinite(v.y)) nf = true;\n"
        "                xo[2u * j + 1u] = v.y;\n"
        "            }\n"
        "        }\n"
        "        if (nf) mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2D Fused Y-FFT + 4-component coalesced float4 Newell multiply + Y-IFFT\n"
        "kernel void k_demag_col_2d(\n"
        "    device float2 *cbuf [[buffer(0)]],\n"
        "    device const float4 *khat4 [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device MagStat *st [[buffer(3)]],\n"
        "    constant MagDemagP &p [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint col = tgid, ny = p.ny, ny_s = p.ny | 1u, py = p.py, pxh = p.pxh;\n"
        "    if (col >= pxh) return;\n"
        "    ulong s2d = ulong(pxh) * ulong(ny_s);\n"
        "    device const float2 *tw = tw_c2c_all + p.tw_c2c_off;\n"
        "    device const float4 *kc = khat4 + ulong(col) * ulong(py);\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        device float2 *sl = cbuf + ulong(c) * s2d + ulong(col) * ulong(ny_s);\n"
        "        for (uint y = tid; y < py; y += T) {\n"
        "            sm[c * py + swz16(y)] = (y < ny) ? sl[y] : float2(0.0f);\n"
        "        }\n"
        "    }\n"
        "    fft_sync(T);\n"
        "    fft_c2c_sm_3x(sm, 0u, py, tid, T, tw, false);\n"
        "    for (uint ky = tid; ky < py; ky += T) {\n"
        "        uint idx = swz16(ky);\n"
        "        float4 nk = kc[ky];\n"
        "        float2 mx = sm[idx], my = sm[py + idx], mz = sm[2u * py + idx];\n"
        "        sm[idx]          = nk.x * mx + nk.w * my;\n"
        "        sm[py + idx]     = nk.w * mx + nk.y * my;\n"
        "        sm[2u * py + idx]= nk.z * mz;\n"
        "    }\n"
        "    fft_sync(T);\n"
        "    fft_c2c_sm_3x(sm, 0u, py, tid, T, tw, true);\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        device float2 *sl = cbuf + ulong(c) * s2d + ulong(col) * ulong(ny_s);\n"
        "        for (uint y = tid; y < ny; y += T) {\n"
        "            sl[y] = sm[c * py + swz16(y)];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 3D Pruned Y-FFT (mode 0 = fwd zero-padded, mode 1 = inv cropped) on active z in [0..nz)\n"
        "kernel void k_demag_col_y_3d(\n"
        "    device float2 *cbuf [[buffer(0)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(1)]],\n"
        "    device MagStat *st [[buffer(2)]],\n"
        "    constant MagDemagP &p [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint3 T3 [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint T = T3.x, col = tgid.x, z = tgid.y, comp = tgid.z;\n"
        "    if (col >= p.pxh || z >= p.nz || comp >= 3u) return;\n"
        "    uint ny = p.ny, py = p.py, pxh = p.pxh;\n"
        "    ulong spec_n = ulong(p.nz) * ulong(py) * ulong(pxh);\n"
        "    device float2 *sl = cbuf + ulong(comp) * spec_n + ulong(z) * ulong(py) * ulong(pxh);\n"
        "    device const float2 *tw = tw_c2c_all + p.tw_c2c_off;\n"
        "    bool inv = (p.mode != 0u);\n"
        "    if (!inv) {\n"
        "        for (uint y = tid; y < py; y += T) sm[swz16(y)] = (y < ny) ? sl[ulong(y) * pxh + col] : float2(0.0f);\n"
        "    } else {\n"
        "        for (uint y = tid; y < py; y += T) sm[swz16(y)] = sl[ulong(y) * pxh + col];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, py, tid, T, tw, inv);\n"
        "    uint y_lim = inv ? ny : py;\n"
        "    for (uint y = tid; y < y_lim; y += T) sl[ulong(y) * pxh + col] = sm[swz16(y)];\n"
        "}\n"
        "\n"
        "// 3D Fused Z-FFT + 6-component real Newell multiply + Z-IFFT (zero-padded in TG SRAM)\n"
        "kernel void k_demag_z_3d(\n"
        "    device float2 *cbuf [[buffer(0)]],\n"
        "    device const float *khat [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device MagStat *st [[buffer(3)]],\n"
        "    constant MagDemagP &p [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    uint R = p.rows_per_tg, t_pen = T / R;\n"
        "    uint rl = tid / t_pen, t = tid & (t_pen - 1u);\n"
        "    uint pen = tgid * R + rl;\n"
        "    uint total_pen = p.py * p.pxh;\n"
        "    bool act = (pen < total_pen);\n"
        "    uint ky = pen / p.pxh, kx = pen - ky * p.pxh;\n"
        "    uint nz = p.nz, pz = p.pz, py = p.py, pxh = p.pxh;\n"
        "    ulong plane_c = ulong(py) * ulong(pxh);\n"
        "    ulong spec_c = ulong(nz) * plane_c;\n"
        "    ulong spec_k = ulong(pz) * plane_c;\n"
        "    uint base = rl * 3u * pz;\n"
        "    device const float2 *tw = tw_c2c_all + p.tw_c2c_off;\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        for (uint z = t; z < pz; z += t_pen) {\n"
        "            sm[base + c * pz + swz16(z)] =\n"
        "                (act && z < nz) ? cbuf[ulong(c) * spec_c + ulong(z) * plane_c + pen] : float2(0.0f);\n"
        "        }\n"
        "    }\n"
        "    fft_sync(t_pen);\n"
        "    fft_c2c_sm_3x(sm, base, pz, t, t_pen, tw, false);\n"
        "    if (act) {\n"
        "        for (uint kz = t; kz < pz; kz += t_pen) {\n"
        "            uint idx = swz16(kz);\n"
        "            ulong ki = ulong(kz) * plane_c + ulong(ky) * pxh + kx;\n"
        "            float nxx = khat[ki];\n"
        "            float nyy = khat[spec_k + ki];\n"
        "            float nzz = khat[2ul * spec_k + ki];\n"
        "            float nxy = khat[3ul * spec_k + ki];\n"
        "            float nxz = khat[4ul * spec_k + ki];\n"
        "            float nyz = khat[5ul * spec_k + ki];\n"
        "            float2 mx = sm[base + idx];\n"
        "            float2 my = sm[base + pz + idx];\n"
        "            float2 mz = sm[base + 2u * pz + idx];\n"
        "            sm[base + idx]          = nxx * mx + nxy * my + nxz * mz;\n"
        "            sm[base + pz + idx]     = nxy * mx + nyy * my + nyz * mz;\n"
        "            sm[base + 2u * pz + idx]= nxz * mx + nyz * my + nzz * mz;\n"
        "        }\n"
        "    }\n"
        "    fft_sync(t_pen);\n"
        "    fft_c2c_sm_3x(sm, base, pz, t, t_pen, tw, true);\n"
        "    if (act) {\n"
        "        for (uint c = 0u; c < 3u; c++) {\n"
        "            for (uint z = t; z < nz; z += t_pen) {\n"
        "                cbuf[ulong(c) * spec_c + ulong(z) * plane_c + pen] = sm[base + c * pz + swz16(z)];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_demag_post(\n"
        "    device const float *m_in [[buffer(0)]],\n"
        "    device const float *hd_out [[buffer(1)]],\n"
        "    device float *energy_out [[buffer(2)]],\n"
        "    device MagStat *st [[buffer(3)]],\n"
        "    constant MagDemagP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const uint vox = p.nx * p.ny * p.nz;\n"
        "    const bool w_eng = (p.mask & 1u) != 0u;\n"
        "    float e_sum = 0.0f;\n"
        "    bool nf = false;\n"
        "    for (uint i = gid; i < vox; i += gsz) {\n"
        "        float hx = hd_out[i], hy = hd_out[vox + i], hz = hd_out[2u * vox + i];\n"
        "        if (!isfinite(hx) || !isfinite(hy) || !isfinite(hz)) { nf = true; continue; }\n"
        "        float ed = p.half_mu0_ms * (m_in[i] * hx + m_in[vox + i] * hy + m_in[2u * vox + i] * hz);\n"
        "        if (!isfinite(ed)) nf = true;\n"
        "        if (w_eng) energy_out[i] = ed;\n"
        "        e_sum += ed;\n"
        "    }\n"
        "    if (nf) mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "    if (p.want_stats != 0u) {\n"
        "        threadgroup float se[256];\n"
        "        se[tid] = e_sum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = T >> 1u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off) se[tid] += se[tid + off];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u) mag_atomic_add_f(&st->total_u, se[0] * p.vol_cell);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 3 (2D Chiral DMI Skyrmions) & Pillar 4 (SW Hysteresis)
// ---------------------------------------------------------------------------

static NSString *mag_msl_part3(void)
{
    static const char s[] =
        "\n"
        "// === PILLAR 3: 2D Chiral DMI Skyrmion Relaxation, SOT/ZL & Berg-Luscher Q ===\n"
        "kernel void k_sky_init(\n"
        "    device const float *m_in [[buffer(0)]],\n"
        "    device float *m_cur [[buffer(1)]],\n"
        "    device MagStat *st [[buffer(2)]],\n"
        "    constant MagSkyP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    const uint n = p.nx * p.ny;\n"
        "    uint lfl = 0u;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        float ux, uy, uz;\n"
        "        int ok = mag_safe_norm3(m_in[i], m_in[n + i], m_in[2u * n + i], ux, uy, uz);\n"
        "        if (ok < 0) lfl |= MAG_ST_NONFINITE;\n"
        "        else if (ok == 0) lfl |= MAG_ST_RANGE;\n"
        "        else { m_cur[i] = ux; m_cur[n + i] = uy; m_cur[2u * n + i] = uz; }\n"
        "    }\n"
        "    if (lfl != 0u) mag_set_flag(st, lfl);\n"
        "}\n"
        "\n"
        "kernel void k_sky_stage(\n"
        "    device const float *m_src [[buffer(0)]],\n"
        "    device const float *m_cur [[buffer(1)]],\n"
        "    device float *m_acc [[buffer(2)]],\n"
        "    device float *m_dst [[buffer(3)]],\n"
        "    device MagStat *st [[buffer(4)]],\n"
        "    constant MagSkyP &p [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const uint nx = p.nx, ny = p.ny, n = nx * ny;\n"
        "    const bool periodic = (p.bc == 1u);\n"
        "    const bool is_int = (p.dmi_type == 0u);\n"
        "    const bool has_ex  = (p.mask & 1u) != 0u;\n"
        "    const bool has_ani = (p.mask & 2u) != 0u;\n"
        "    const bool has_dmi = (p.mask & 4u) != 0u;\n"
        "    const bool has_sot = (p.mask & 8u) != 0u;\n"
        "    const bool has_zl  = (p.mask & 16u) != 0u;\n"
        "    const int x0 = int(tgid.x * 16u) - 1, y0 = int(tgid.y * 16u) - 1;\n"
        "    const uint gx = tgid.x * 16u + ltid.x, gy = tgid.y * 16u + ltid.y;\n"
        "    const bool inb = (gx < nx && gy < ny);\n"
        "    const uint tc = (ltid.y + 1u) * 18u + (ltid.x + 1u);\n"
        "\n"
        "    threadgroup float smx[324], smy[324], smz[324];\n"
        "    for (uint li = tid; li < 324u; li += 256u) {\n"
        "        uint ly = li / 18u, lx = li - ly * 18u;\n"
        "        int cx_r = x0 + int(lx), cy_r = y0 + int(ly);\n"
        "        uint cx = periodic ? uint((cx_r % int(nx) + int(nx)) % int(nx)) : uint(clamp(cx_r, 0, int(nx) - 1));\n"
        "        uint cy = periodic ? uint((cy_r % int(ny) + int(ny)) % int(ny)) : uint(clamp(cy_r, 0, int(ny) - 1));\n"
        "        uint ci = cy * nx + cx;\n"
        "        smx[li] = m_src[ci]; smy[li] = m_src[n + ci]; smz[li] = m_src[2u * n + ci];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (!inb) return;\n"
        "\n"
        "    uint idx = gy * nx + gx;\n"
        "    float mx = smx[tc], my = smy[tc], mz = smz[tc];\n"
        "    float hx = p.hx0, hy = p.hy0, hz = p.hz0;\n"
        "    if (has_ex) {\n"
        "        hx = fma(p.c_ex_x, smx[tc - 1u] + smx[tc + 1u] - 2.0f * mx,\n"
        "                 fma(p.c_ex_y, smx[tc - 18u] + smx[tc + 18u] - 2.0f * mx, hx));\n"
        "        hy = fma(p.c_ex_x, smy[tc - 1u] + smy[tc + 1u] - 2.0f * my,\n"
        "                 fma(p.c_ex_y, smy[tc - 18u] + smy[tc + 18u] - 2.0f * my, hy));\n"
        "        hz = fma(p.c_ex_x, smz[tc - 1u] + smz[tc + 1u] - 2.0f * mz,\n"
        "                 fma(p.c_ex_y, smz[tc - 18u] + smz[tc + 18u] - 2.0f * mz, hz));\n"
        "    }\n"
        "    if (has_ani) hz = fma(p.c_ani, mz, hz);\n"
        "    if (has_dmi) {\n"
        "        bool hxm = periodic || (gx > 0u), hxp = periodic || (gx + 1u < nx);\n"
        "        bool hym = periodic || (gy > 0u), hyp = periodic || (gy + 1u < ny);\n"
        "        float mz_dx = (hxp ? smz[tc + 1u] : 0.0f) - (hxm ? smz[tc - 1u] : 0.0f);\n"
        "        float mz_dy = (hyp ? smz[tc + 18u] : 0.0f) - (hym ? smz[tc - 18u] : 0.0f);\n"
        "        if (is_int) {\n"
        "            float mx_dx = (hxp ? smx[tc + 1u] : 0.0f) - (hxm ? smx[tc - 1u] : 0.0f);\n"
        "            float my_dy = (hyp ? smy[tc + 18u] : 0.0f) - (hym ? smy[tc - 18u] : 0.0f);\n"
        "            hx = fma(p.c_dmi_x, mz_dx, hx);\n"
        "            hy = fma(p.c_dmi_y, mz_dy, hy);\n"
        "            hz -= p.c_dmi_x * mx_dx + p.c_dmi_y * my_dy;\n"
        "        } else {\n"
        "            float my_dx = (hxp ? smy[tc + 1u] : 0.0f) - (hxm ? smy[tc - 1u] : 0.0f);\n"
        "            float mx_dy = (hyp ? smx[tc + 18u] : 0.0f) - (hym ? smx[tc - 18u] : 0.0f);\n"
        "            hx -= p.c_dmi_y * mz_dy;\n"
        "            hy = fma(p.c_dmi_x, mz_dx, hy);\n"
        "            hz += p.c_dmi_y * mx_dy - p.c_dmi_x * my_dx;\n"
        "        }\n"
        "    }\n"
        "    float c1x = my * hz - mz * hy, c1y = mz * hx - mx * hz, c1z = mx * hy - my * hx;\n"
        "    float c2x = my * c1z - mz * c1y, c2y = mz * c1x - mx * c1z, c2z = mx * c1y - my * c1x;\n"
        "    float kx = -p.gp * fma(p.alpha, c2x, c1x);\n"
        "    float ky = -p.gp * fma(p.alpha, c2y, c1y);\n"
        "    float kz = -p.gp * fma(p.alpha, c2z, c1z);\n"
        "    if (has_sot) {\n"
        "        float q1x = -mz * p.psy, q1y = mz * p.psx, q1z = mx * p.psy - my * p.psx;\n"
        "        float q2x = my * q1z - mz * q1y, q2y = mz * q1x - mx * q1z, q2z = mx * q1y - my * q1x;\n"
        "        kx += p.sot_c_dl * q2x - p.sot_c_fl * q1x;\n"
        "        ky += p.sot_c_dl * q2y - p.sot_c_fl * q1y;\n"
        "        kz += p.sot_c_dl * q2z - p.sot_c_fl * q1z;\n"
        "    }\n"
        "    if (has_zl) {\n"
        "        float ux_x = p.zl_ux_dx * (smx[tc + 1u] - smx[tc - 1u]) + p.zl_uy_dy * (smx[tc + 18u] - smx[tc - 18u]);\n"
        "        float ux_y = p.zl_ux_dx * (smy[tc + 1u] - smy[tc - 1u]) + p.zl_uy_dy * (smy[tc + 18u] - smy[tc - 18u]);\n"
        "        float ux_z = p.zl_ux_dx * (smz[tc + 1u] - smz[tc - 1u]) + p.zl_uy_dy * (smz[tc + 18u] - smz[tc - 18u]);\n"
        "        float z1x = my * ux_z - mz * ux_y, z1y = mz * ux_x - mx * ux_z, z1z = mx * ux_y - my * ux_x;\n"
        "        float z2x = my * z1z - mz * z1y, z2y = mz * z1x - mx * z1z, z2z = mx * z1y - my * z1x;\n"
        "        kx += p.zl_c1 * z2x + p.zl_c2 * z1x;\n"
        "        ky += p.zl_c1 * z2y + p.zl_c2 * z1y;\n"
        "        kz += p.zl_c1 * z2z + p.zl_c2 * z1z;\n"
        "    }\n"
        "    if (!isfinite(kx) || !isfinite(ky) || !isfinite(kz)) mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "    if (p.stage_mode == 0u) {\n"
        "        m_acc[idx] = fma(p.dt_acc, kx, mx); m_acc[n + idx] = fma(p.dt_acc, ky, my); m_acc[2u * n + idx] = fma(p.dt_acc, kz, mz);\n"
        "        m_dst[idx] = fma(p.dt_stage, kx, mx); m_dst[n + idx] = fma(p.dt_stage, ky, my); m_dst[2u * n + idx] = fma(p.dt_stage, kz, mz);\n"
        "    } else if (p.stage_mode == 1u) {\n"
        "        m_acc[idx] = fma(p.dt_acc, kx, m_acc[idx]); m_acc[n + idx] = fma(p.dt_acc, ky, m_acc[n + idx]); m_acc[2u * n + idx] = fma(p.dt_acc, kz, m_acc[2u * n + idx]);\n"
        "        m_dst[idx] = fma(p.dt_stage, kx, m_cur[idx]); m_dst[n + idx] = fma(p.dt_stage, ky, m_cur[n + idx]); m_dst[2u * n + idx] = fma(p.dt_stage, kz, m_cur[2u * n + idx]);\n"
        "    } else {\n"
        "        float ux, uy, uz;\n"
        "        if (mag_fast_renorm3(fma(p.dt_acc, kx, m_acc[idx]), fma(p.dt_acc, ky, m_acc[n + idx]), fma(p.dt_acc, kz, m_acc[2u * n + idx]), ux, uy, uz) <= 0) {\n"
        "            mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "            ux = 0.0f; uy = 0.0f; uz = 1.0f;\n"
        "        }\n"
        "        m_dst[idx] = ux; m_dst[n + idx] = uy; m_dst[2u * n + idx] = uz;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float berg_luscher_tri(float x1, float y1, float z1,\n"
        "                                     float x2, float y2, float z2,\n"
        "                                     float x3, float y3, float z3) {\n"
        "    float cx = y2 * z3 - z2 * y3, cy = z2 * x3 - x2 * z3, cz = x2 * y3 - y2 * x3;\n"
        "    float num = x1 * cx + y1 * cy + z1 * cz;\n"
        "    float den = 1.0f + (x1 * x2 + y1 * y2 + z1 * z2)\n"
        "                     + (x2 * x3 + y2 * y3 + z2 * z3)\n"
        "                     + (x3 * x1 + y3 * y1 + z3 * z1);\n"
        "    if (num == 0.0f && den == 0.0f) return 0.0f;\n"
        "    return 2.0f * atan2(num, den);\n"
        "}\n"
        "\n"
        "kernel void k_sky_post(\n"
        "    device const float *m_out [[buffer(0)]],\n"
        "    device float *q_out [[buffer(1)]],\n"
        "    device float *e_out [[buffer(2)]],\n"
        "    device MagStat *st [[buffer(3)]],\n"
        "    constant MagSkyP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = mag_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "\n"
        "    const uint nx = p.nx, ny = p.ny, n = nx * ny;\n"
        "    const bool periodic = (p.bc == 1u);\n"
        "    const bool is_int = (p.dmi_type == 0u);\n"
        "    const bool has_ex  = (p.mask & 1u) != 0u;\n"
        "    const bool has_dmi = (p.mask & 4u) != 0u;\n"
        "    const bool w_q = (p.mask & 32u) != 0u;\n"
        "    const bool w_e = (p.mask & 64u) != 0u;\n"
        "    const bool w_met = (p.mask & 128u) != 0u;\n"
        "    float acc_q = 0.0f, acc_qa = 0.0f, acc_e = 0.0f;\n"
        "    float acc_cxs = 0.0f, acc_cys = 0.0f, acc_cxa = 0.0f, acc_cya = 0.0f;\n"
        "    float acc_sxc = 0.0f, acc_sxs = 0.0f, acc_syc = 0.0f, acc_sys = 0.0f;\n"
        "    bool nf = false;\n"
        "    for (uint idx = gid; idx < n; idx += gsz) {\n"
        "        uint y = idx / nx, x = idx - y * nx;\n"
        "        bool hxm = periodic || (x > 0u), hxp = periodic || (x + 1u < nx);\n"
        "        bool hym = periodic || (y > 0u), hyp = periodic || (y + 1u < ny);\n"
        "        uint xm = x > 0u ? (x - 1u) : (periodic ? nx - 1u : 0u);\n"
        "        uint xp = (x + 1u < nx) ? (x + 1u) : (periodic ? 0u : nx - 1u);\n"
        "        uint ym = y > 0u ? (y - 1u) : (periodic ? ny - 1u : 0u);\n"
        "        uint yp = (y + 1u < ny) ? (y + 1u) : (periodic ? 0u : ny - 1u);\n"
        "        uint base = y * nx, bym = ym * nx, byp = yp * nx;\n"
        "        float mx = m_out[idx], my = m_out[n + idx], mz = m_out[2u * n + idx];\n"
        "        float q_loc = 0.0f;\n"
        "        if (hxp && hyp) {\n"
        "            uint i10 = base + xp, i11 = byp + xp, i01 = byp + x;\n"
        "            float w1 = berg_luscher_tri(mx, my, mz, m_out[i10], m_out[n + i10], m_out[2u * n + i10],\n"
        "                                        m_out[i11], m_out[n + i11], m_out[2u * n + i11]);\n"
        "            float w2 = berg_luscher_tri(mx, my, mz, m_out[i11], m_out[n + i11], m_out[2u * n + i11],\n"
        "                                        m_out[i01], m_out[n + i01], m_out[2u * n + i01]);\n"
        "            q_loc = (w1 + w2) / MAG_FOUR_PI;\n"
        "            float aq = fabs(q_loc);\n"
        "            acc_q += q_loc; acc_qa += aq;\n"
        "            if (w_met) {\n"
        "                float pxp = (float(x) + 0.5f) * p.dx, pyp = (float(y) + 0.5f) * p.dy;\n"
        "                acc_cxs += pxp * q_loc; acc_cys += pyp * q_loc;\n"
        "                acc_cxa += pxp * aq; acc_cya += pyp * aq;\n"
        "                if (periodic) {\n"
        "                    float ax = MAG_TWO_PI * (float(x) + 0.5f) / float(nx);\n"
        "                    float ay = MAG_TWO_PI * (float(y) + 0.5f) / float(ny);\n"
        "                    acc_sxc += q_loc * cos(ax); acc_sxs += q_loc * sin(ax);\n"
        "                    acc_syc += q_loc * cos(ay); acc_sys += q_loc * sin(ay);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (w_q) q_out[idx] = q_loc;\n"
        "        float hex_x = 0.0f, hex_y = 0.0f, hex_z = 0.0f;\n"
        "        if (has_ex) {\n"
        "            hex_x = p.c_ex_x * (m_out[base + xm] + m_out[base + xp] - 2.0f * mx)\n"
        "                  + p.c_ex_y * (m_out[bym + x] + m_out[byp + x] - 2.0f * mx);\n"
        "            hex_y = p.c_ex_x * (m_out[n + base + xm] + m_out[n + base + xp] - 2.0f * my)\n"
        "                  + p.c_ex_y * (m_out[n + bym + x] + m_out[n + byp + x] - 2.0f * my);\n"
        "            hex_z = p.c_ex_x * (m_out[2u * n + base + xm] + m_out[2u * n + base + xp] - 2.0f * mz)\n"
        "                  + p.c_ex_y * (m_out[2u * n + bym + x] + m_out[2u * n + byp + x] - 2.0f * mz);\n"
        "        }\n"
        "        float hdm_x = 0.0f, hdm_y = 0.0f, hdm_z = 0.0f;\n"
        "        if (has_dmi) {\n"
        "            float mz_dx = (hxp ? m_out[2u * n + base + xp] : 0.0f) - (hxm ? m_out[2u * n + base + xm] : 0.0f);\n"
        "            float mz_dy = (hyp ? m_out[2u * n + byp + x] : 0.0f) - (hym ? m_out[2u * n + bym + x] : 0.0f);\n"
        "            if (is_int) {\n"
        "                float mx_dx = (hxp ? m_out[base + xp] : 0.0f) - (hxm ? m_out[base + xm] : 0.0f);\n"
        "                float my_dy = (hyp ? m_out[n + byp + x] : 0.0f) - (hym ? m_out[n + bym + x] : 0.0f);\n"
        "                hdm_x = p.c_dmi_x * mz_dx; hdm_y = p.c_dmi_y * mz_dy;\n"
        "                hdm_z = -(p.c_dmi_x * mx_dx + p.c_dmi_y * my_dy);\n"
        "            } else {\n"
        "                float my_dx = (hxp ? m_out[n + base + xp] : 0.0f) - (hxm ? m_out[n + base + xm] : 0.0f);\n"
        "                float mx_dy = (hyp ? m_out[byp + x] : 0.0f) - (hym ? m_out[bym + x] : 0.0f);\n"
        "                hdm_x = -p.c_dmi_y * mz_dy; hdm_y = p.c_dmi_x * mz_dx;\n"
        "                hdm_z = p.c_dmi_y * mx_dy - p.c_dmi_x * my_dx;\n"
        "            }\n"
        "        }\n"
        "        float e_loc = -0.5f * p.mu0_ms * (mx * (hex_x + hdm_x) + my * (hex_y + hdm_y) + mz * (hex_z + hdm_z))\n"
        "                    - p.k_u * mz * mz - p.mu0_ms * (mx * p.hx0 + my * p.hy0 + mz * p.hz0);\n"
        "        if (!isfinite(e_loc) || !isfinite(q_loc)) nf = true;\n"
        "        if (w_e) e_out[idx] = e_loc;\n"
        "        acc_e += e_loc;\n"
        "    }\n"
        "    if (nf) mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "    if (w_met || p.want_stats != 0u) {\n"
        "        float v_q = simd_sum(acc_q), v_qa = simd_sum(acc_qa), v_e = simd_sum(acc_e);\n"
        "        float v_cxs = simd_sum(acc_cxs), v_cys = simd_sum(acc_cys);\n"
        "        float v_cxa = simd_sum(acc_cxa), v_cya = simd_sum(acc_cya);\n"
        "        float v_sxc = simd_sum(acc_sxc), v_sxs = simd_sum(acc_sxs);\n"
        "        float v_syc = simd_sum(acc_syc), v_sys = simd_sum(acc_sys);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            mag_atomic_add_f(&st->total_u, v_e * p.vol_cell);\n"
        "            mag_atomic_add_f(&st->aux_u, v_q);\n"
        "            if (w_met) {\n"
        "                mag_atomic_add_f(&st->sky_acc_u[0], v_q);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[1], v_qa);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[2], v_cxs);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[3], v_cys);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[4], v_cxa);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[5], v_cya);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[6], v_sxc);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[7], v_sxs);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[8], v_syc);\n"
        "                mag_atomic_add_f(&st->sky_acc_u[9], v_sys);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    (void)T;\n"
        "}\n"
        "\n"
        "kernel void k_sky_fin(\n"
        "    device MagStat *st [[buffer(0)]],\n"
        "    device float *metrics_out [[buffer(1)]],\n"
        "    constant MagSkyP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u || mag_has_err(st)) return;\n"
        "    float q_sum = as_type<float>(atomic_load_explicit(&st->sky_acc_u[0], memory_order_relaxed));\n"
        "    float q_abs = as_type<float>(atomic_load_explicit(&st->sky_acc_u[1], memory_order_relaxed));\n"
        "    float cx_s  = as_type<float>(atomic_load_explicit(&st->sky_acc_u[2], memory_order_relaxed));\n"
        "    float cy_s  = as_type<float>(atomic_load_explicit(&st->sky_acc_u[3], memory_order_relaxed));\n"
        "    float cx_a  = as_type<float>(atomic_load_explicit(&st->sky_acc_u[4], memory_order_relaxed));\n"
        "    float cy_a  = as_type<float>(atomic_load_explicit(&st->sky_acc_u[5], memory_order_relaxed));\n"
        "    float sx_c  = as_type<float>(atomic_load_explicit(&st->sky_acc_u[6], memory_order_relaxed));\n"
        "    float sx_s  = as_type<float>(atomic_load_explicit(&st->sky_acc_u[7], memory_order_relaxed));\n"
        "    float sy_c  = as_type<float>(atomic_load_explicit(&st->sky_acc_u[8], memory_order_relaxed));\n"
        "    float sy_s  = as_type<float>(atomic_load_explicit(&st->sky_acc_u[9], memory_order_relaxed));\n"
        "    float e_tot = as_type<float>(atomic_load_explicit(&st->total_u, memory_order_relaxed));\n"
        "    float xc = 0.5f * float(p.nx) * p.dx, yc = 0.5f * float(p.ny) * p.dy;\n"
        "    if (p.bc == 1u && fabs(q_sum) > 1e-4f) {\n"
        "        float sgn = q_sum >= 0.0f ? 1.0f : -1.0f;\n"
        "        float tx = atan2(sgn * sx_s, sgn * sx_c);\n"
        "        float ty = atan2(sgn * sy_s, sgn * sy_c);\n"
        "        if (tx < 0.0f) tx += MAG_TWO_PI;\n"
        "        if (ty < 0.0f) ty += MAG_TWO_PI;\n"
        "        xc = (tx / MAG_TWO_PI) * float(p.nx) * p.dx;\n"
        "        yc = (ty / MAG_TWO_PI) * float(p.ny) * p.dy;\n"
        "    } else if (fabs(q_sum) > 1e-4f) {\n"
        "        xc = cx_s / q_sum; yc = cy_s / q_sum;\n"
        "    } else if (q_abs > 1e-6f) {\n"
        "        xc = cx_a / q_abs; yc = cy_a / q_abs;\n"
        "    }\n"
        "    metrics_out[0] = q_sum; metrics_out[1] = xc;\n"
        "    metrics_out[2] = yc; metrics_out[3] = e_tot;\n"
        "    if (!isfinite(q_sum) || !isfinite(xc) || !isfinite(yc) || !isfinite(e_tot)) {\n"
        "        mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "    }\n"
        "}\n"
        "\n"
        "// === PILLAR 4: Batched Stoner-Wohlfarth Single-Domain Hysteresis Loops ===\n"
        "static inline float sw_energy_f(float th, float psi, float hk, float hc, float h) {\n"
        "    float phi = th - psi;\n"
        "    float s1 = sin(phi);\n"
        "    float e = 0.5f * hk * s1 * s1 - h * cos(th);\n"
        "    if (hc != 0.0f) { float s2 = sin(2.0f * phi); e += 0.125f * hc * s2 * s2; }\n"
        "    return e;\n"
        "}\n"
        "static inline float sw_solve_step_f(float th, float psi, float hk, float hc,\n"
        "                                    float h, uint max_iters, float tol) {\n"
        "    float hsc = fmax(fabs(hk) + fabs(hc), fmax(fabs(h), 1e-30f));\n"
        "    float ftol = fmax(tol, 1e-6f);\n"
        "    for (uint it = 0u; it < max_iters; it++) {\n"
        "        float phi = th - psi;\n"
        "        float g = 0.5f * hk * sin(2.0f * phi) + h * sin(th);\n"
        "        float curv = hk * cos(2.0f * phi) + h * cos(th);\n"
        "        if (hc != 0.0f) {\n"
        "            g += 0.25f * hc * sin(4.0f * phi);\n"
        "            curv += hc * cos(4.0f * phi);\n"
        "        }\n"
        "        g /= hsc; curv /= hsc;\n"
        "        if (fabs(g) <= ftol && curv > 1e-6f) break;\n"
        "        float e0 = sw_energy_f(th, psi, hk, hc, h);\n"
        "        if (curv > 1e-4f && fabs(g) < 0.5f * curv) {\n"
        "            float d = clamp(-g / curv, -0.5f, 0.5f);\n"
        "            if (sw_energy_f(th + d, psi, hk, hc, h) <= e0 + 1e-6f * hsc) {\n"
        "                th += d;\n"
        "                continue;\n"
        "            }\n"
        "        }\n"
        "        float sgn = (g > 1e-6f) ? -1.0f : 1.0f;\n"
        "        if (fabs(g) <= 1e-6f && curv < 0.0f) {\n"
        "            if (sw_energy_f(th + 2e-3f, psi, hk, hc, h) > e0) sgn = -1.0f;\n"
        "        }\n"
        "        float step = (curv <= 1e-4f) ? 0.25f : fmin(0.5f, fmax(0.05f, fabs(g)));\n"
        "        bool moved = false;\n"
        "        for (uint ls = 0u; ls < 10u; ls++) {\n"
        "            if (sw_energy_f(th + sgn * step, psi, hk, hc, h) < e0 - 1e-7f * hsc) {\n"
        "                th += sgn * step;\n"
        "                moved = true;\n"
        "                break;\n"
        "            }\n"
        "            step *= 0.5f;\n"
        "        }\n"
        "        if (!moved) {\n"
        "            if (fabs(g) <= ftol && curv >= -1e-5f) break;\n"
        "            th += sgn * 1e-4f;\n"
        "        }\n"
        "    }\n"
        "    return th;\n"
        "}\n"
        "\n"
        "kernel void k_hyst(\n"
        "    device const float *grains_in [[buffer(0)]],\n"
        "    device float *loop_out [[buffer(1)]],\n"
        "    device float *metrics_out [[buffer(2)]],\n"
        "    device float *theta_out [[buffer(3)]],\n"
        "    device MagStat *st [[buffer(4)]],\n"
        "    constant MagHystP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint nf = p.n_field_steps, n2 = 2u * nf;\n"
        "    const bool w_th = (p.mask & 1u) != 0u;\n"
        "    const float inv_nfm1 = 1.0f / float(nf - 1u);\n"
        "    const float dh = 2.0f * p.h_max * inv_nfm1;\n"
        "    float l_tot = 0.0f, l_aux = 0.0f;\n"
        "    uint lfl = 0u;\n"
        "    for (uint g = p.g0 + gid; g < p.g1; g += gsz) {\n"
        "        device const float *gp = grains_in + ulong(g) * 4ul;\n"
        "        float psi = gp[0], ku = gp[1], ms = gp[2], kc = gp[3];\n"
        "        if (!isfinite(psi) || !isfinite(ku) || !isfinite(ms) || !isfinite(kc)) {\n"
        "            lfl |= MAG_ST_NONFINITE; continue;\n"
        "        }\n"
        "        float mu0_ms = p.mu0 * ms;\n"
        "        if (ku < 0.0f || !(ms > 0.0f) || !mag_check_pos(mu0_ms)) {\n"
        "            lfl |= MAG_ST_RANGE; continue;\n"
        "        }\n"
        "        float hk = ku > 0.0f ? (2.0f * ku) / mu0_ms : 0.0f;\n"
        "        float hc = kc != 0.0f ? (2.0f * kc) / mu0_ms : 0.0f;\n"
        "        if (!isfinite(hk) || !isfinite(hc)) { lfl |= MAG_ST_RANGE; continue; }\n"
        "        device float *lout = loop_out + ulong(g) * ulong(n2);\n"
        "        device float *tout = w_th ? (theta_out + ulong(g) * ulong(n2)) : nullptr;\n"
        "        float th_d = 0.0f, th_u = MAG_PI, prev_th_d = 0.0f, prev_md = 1.0f;\n"
        "        float best_jump = 0.0f, best_th_hi = 0.0f;\n"
        "        uint best_j = 0u;\n"
        "        for (uint k = 0u; k < nf; k++) {\n"
        "            float hd = p.h_max * (1.0f - 2.0f * float(k) * inv_nfm1);\n"
        "            th_d = sw_solve_step_f(th_d, psi, hk, hc, hd, p.max_iters, p.tol);\n"
        "            th_u = sw_solve_step_f(th_u, psi, hk, hc, -hd, p.max_iters, p.tol);\n"
        "            float md = cos(th_d), mu = cos(th_u);\n"
        "            if (!isfinite(md) || !isfinite(mu)) lfl |= MAG_ST_NONFINITE;\n"
        "            lout[k] = md; lout[nf + k] = mu;\n"
        "            if (w_th) { tout[k] = th_d; tout[nf + k] = th_u; }\n"
        "            if (k > 0u) {\n"
        "                float jmp = fabs(md - prev_md) + fabs(th_d - prev_th_d);\n"
        "                if (jmp > best_jump) { best_jump = jmp; best_j = k - 1u; best_th_hi = prev_th_d; }\n"
        "            }\n"
        "            prev_th_d = th_d; prev_md = md;\n"
        "        }\n"
        "        float rev_err = 0.0f, loss = 0.0f;\n"
        "        for (uint k = 0u; k < nf; k++) {\n"
        "            float diff = lout[k] - lout[n2 - 1u - k];\n"
        "            float ad = fabs(diff);\n"
        "            if (ad > rev_err) rev_err = ad;\n"
        "            if (k + 1u < nf) {\n"
        "                float diff1 = lout[k + 1u] - lout[n2 - 2u - k];\n"
        "                loss += 0.5f * (diff + diff1) * dh;\n"
        "            }\n"
        "        }\n"
        "        loss *= mu0_ms;\n"
        "        if (loss < 0.0f && fabs(loss) < 1e-5f * mu0_ms * p.h_max) loss = 0.0f;\n"
        "        float mr = ((nf & 1u) != 0u) ? lout[(nf - 1u) >> 1u]\n"
        "                                     : 0.5f * (lout[(nf >> 1u) - 1u] + lout[nf >> 1u]);\n"
        "        float h_sw = 0.0f;\n"
        "        if (rev_err > 1e-3f && best_jump > 0.15f) {\n"
        "            float hi = p.h_max * (1.0f - 2.0f * float(best_j) * inv_nfm1);\n"
        "            float lo = p.h_max * (1.0f - 2.0f * float(best_j + 1u) * inv_nfm1);\n"
        "            float th_hi = best_th_hi;\n"
        "            for (uint bi = 0u; bi < 22u; bi++) {\n"
        "                float mid = 0.5f * (lo + hi);\n"
        "                float tm = sw_solve_step_f(th_hi, psi, hk, hc, mid, p.max_iters, p.tol);\n"
        "                if (fabs(tm - th_hi) > 0.2f) lo = mid;\n"
        "                else { hi = mid; th_hi = tm; }\n"
        "            }\n"
        "            h_sw = fabs(0.5f * (lo + hi));\n"
        "        }\n"
        "        float h_c = 0.0f;\n"
        "        for (uint k = 0u; k + 1u < nf; k++) {\n"
        "            float m0 = lout[k], m1 = lout[k + 1u];\n"
        "            if (m0 >= 0.0f && m1 <= 0.0f) {\n"
        "                float h0 = p.h_max * (1.0f - 2.0f * float(k) * inv_nfm1);\n"
        "                float h1 = p.h_max * (1.0f - 2.0f * float(k + 1u) * inv_nfm1);\n"
        "                if (k == best_j && h_sw > 0.0f && fabs(m0 - m1) > 0.3f) h_c = h_sw;\n"
        "                else if (m0 - m1 > 1e-12f) h_c = fabs(h0 + (m0 / (m0 - m1)) * (h1 - h0));\n"
        "                else h_c = fabs(0.5f * (h0 + h1));\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "        device float *mout = metrics_out + ulong(g) * 4ul;\n"
        "        mout[0] = h_c; mout[1] = mr; mout[2] = loss; mout[3] = h_sw;\n"
        "        if (!isfinite(h_c) || !isfinite(mr) || !isfinite(loss) || !isfinite(h_sw)) {\n"
        "            lfl |= MAG_ST_NONFINITE;\n"
        "        }\n"
        "        l_tot += loss; l_aux += h_c;\n"
        "    }\n"
        "    if (lfl != 0u) mag_set_flag(st, lfl);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float stot = simd_sum(l_tot), saux = simd_sum(l_aux);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            mag_atomic_add_f(&st->total_u, stot);\n"
        "            mag_atomic_add_f(&st->aux_u, saux);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 5 (CI-GNEB SG32/TG64) & Pillar 6 (Thermal Brown-LLG)
// ---------------------------------------------------------------------------

static NSString *mag_msl_part4(void)
{
    static const char s[] =
        "\n"
        "// === PILLAR 5: Batched Climbing-Image Geodesic NEB on (S^2)^N ===\n"
        "static inline float geo_dist3(float3 a, float3 b) {\n"
        "    float3 dm = b - a, sp = b + a;\n"
        "    return 2.0f * atan2(sqrt(dot(dm, dm)), sqrt(dot(sp, sp)));\n"
        "}\n"
        "static inline float gneb_eval_e(thread const float3 m[8], uint Ns, float3 u,\n"
        "                                float kuv, float mu0_ms_v, float3 H, float jex) {\n"
        "    float e = 0.0f;\n"
        "    for (uint s = 0u; s < Ns; s++) {\n"
        "        float md = dot(m[s], u);\n"
        "        if (kuv != 0.0f) e += kuv * (1.0f - md * md);\n"
        "        e -= mu0_ms_v * dot(m[s], H);\n"
        "        if (jex != 0.0f && s + 1u < Ns) e += jex * (1.0f - dot(m[s], m[s + 1u]));\n"
        "    }\n"
        "    return e;\n"
        "}\n"
        "static inline void gneb_eval_fg(thread const float3 m[8], uint Ns, float3 u,\n"
        "                                float kuv, float mu0_ms_v, float3 H, float jex,\n"
        "                                float esc, thread float3 fg[8]) {\n"
        "    for (uint s = 0u; s < Ns; s++) {\n"
        "        float3 g = mu0_ms_v * H;\n"
        "        if (kuv != 0.0f) g += (2.0f * kuv * dot(m[s], u)) * u;\n"
        "        if (jex != 0.0f) {\n"
        "            if (s > 0u) g += jex * m[s - 1u];\n"
        "            if (s + 1u < Ns) g += jex * m[s + 1u];\n"
        "        }\n"
        "        g /= esc;\n"
        "        fg[s] = g - dot(g, m[s]) * m[s];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast register-resident simdgroup-per-system CI-GNEB for P <= 32 (4 systems/TG)\n"
        "kernel void k_gneb_sg32(\n"
        "    device const float *systems_in [[buffer(0)]],\n"
        "    device const float *path_in [[buffer(1)]],\n"
        "    device float *path_out [[buffer(2)]],\n"
        "    device float *energies_out [[buffer(3)]],\n"
        "    device float *barriers_out [[buffer(4)]],\n"
        "    device float *tangents_out [[buffer(5)]],\n"
        "    device MagStat *st [[buffer(6)]],\n"
        "    constant MagGnebP &p [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint sg_id = tid >> 5u, sg_i = tid & 31u;\n"
        "    uint sys = p.s0 + tgid * 4u + sg_id;\n"
        "    if (sys >= p.s1) return;\n"
        "\n"
        "    const uint P = p.n_images, Ns = p.n_spins;\n"
        "    const uint ci_start = (p.n_iters / 4u > 1u) ? (p.n_iters / 4u) : 1u;\n"
        "    const bool w_tau = (p.mask & 1u) != 0u;\n"
        "    device const float *sp = systems_in + ulong(sys) * 10ul;\n"
        "    bool l_nf = false, l_rg = false;\n"
        "    if (sg_i < 10u && !isfinite(sp[sg_i])) l_nf = true;\n"
        "\n"
        "    float3 m[8], v[8];\n"
        "    for (uint s = 0u; s < 8u; s++) { m[s] = float3(0.0f, 0.0f, 1.0f); v[s] = float3(0.0f); }\n"
        "    device const float *pin = path_in + ulong(sys) * ulong(P) * ulong(Ns) * 3ul;\n"
        "    if (sg_i < P) {\n"
        "        for (uint s = 0u; s < Ns; s++) {\n"
        "            ulong off = (ulong(sg_i) * Ns + s) * 3ul;\n"
        "            float ux, uy, uz;\n"
        "            int ok = mag_safe_norm3(pin[off], pin[off + 1ul], pin[off + 2ul], ux, uy, uz);\n"
        "            if (ok < 0) l_nf = true;\n"
        "            else if (ok == 0) l_rg = true;\n"
        "            else m[s] = float3(ux, uy, uz);\n"
        "        }\n"
        "    }\n"
        "    float uax = 0.0f, uay = 0.0f, uaz = 1.0f;\n"
        "    float kuv = 0.0f, mu0_ms_v = 0.0f, jex = 0.0f, esc = 1.0f;\n"
        "    float3 H = float3(0.0f);\n"
        "    if (sg_i == 0u && !l_nf) {\n"
        "        int uok = mag_safe_norm3(sp[0], sp[1], sp[2], uax, uay, uaz);\n"
        "        float ku = sp[3], ms = sp[4], vol = sp[5];\n"
        "        float hx = sp[6], hy = sp[7], hz = sp[8];\n"
        "        jex = sp[9];\n"
        "        if (ku == 0.0f && uok == 0) { uax = 0.0f; uay = 0.0f; uaz = 1.0f; uok = 1; }\n"
        "        float mu0_ms = p.mu0 * ms;\n"
        "        if (uok <= 0 || ku < 0.0f || !(ms > 0.0f) || !(vol > 0.0f) || !mag_check_pos(mu0_ms)) {\n"
        "            l_rg = true;\n"
        "        } else {\n"
        "            kuv = ku * vol; mu0_ms_v = mu0_ms * vol;\n"
        "            H = float3(hx, hy, hz);\n"
        "            float hmx = fmax(fabs(hx), fmax(fabs(hy), fabs(hz)));\n"
        "            float zsc = 0.0f;\n"
        "            if (hmx > 0.0f) {\n"
        "                float rhx = hx / hmx, rhy = hy / hmx, rhz = hz / hmx;\n"
        "                zsc = (mu0_ms_v * hmx) * sqrt(rhx * rhx + rhy * rhy + rhz * rhz);\n"
        "            }\n"
        "            esc = fmax(kuv, fmax(zsc, fabs(jex)));\n"
        "            if (!isfinite(kuv) || !isfinite(mu0_ms_v) || !isfinite(zsc) || !isfinite(esc) || !(esc > 0.0f)) l_rg = true;\n"
        "        }\n"
        "    }\n"
        "    uint any_nf = simd_or(l_nf ? 1u : 0u);\n"
        "    uint any_rg = simd_or(l_rg ? 1u : 0u);\n"
        "    if (any_nf != 0u || any_rg != 0u) {\n"
        "        if (sg_i == 0u) mag_set_flag(st, (any_nf ? MAG_ST_NONFINITE : 0u) | (any_rg ? MAG_ST_RANGE : 0u));\n"
        "        return;\n"
        "    }\n"
        "    float3 u_ax = float3(simd_broadcast(uax, 0u), simd_broadcast(uay, 0u), simd_broadcast(uaz, 0u));\n"
        "    kuv = simd_broadcast(kuv, 0u);\n"
        "    mu0_ms_v = simd_broadcast(mu0_ms_v, 0u);\n"
        "    jex = simd_broadcast(jex, 0u);\n"
        "    esc = simd_broadcast(esc, 0u);\n"
        "    H = float3(simd_broadcast(H.x, 0u), simd_broadcast(H.y, 0u), simd_broadcast(H.z, 0u));\n"
        "    bool is_int = (sg_i >= 1u && sg_i + 1u < P);\n"
        "    bool out_nf = false;\n"
        "\n"
        "    for (uint it = 0u; it < p.n_iters; it++) {\n"
        "        float ek = (sg_i < P) ? gneb_eval_e(m, Ns, u_ax, kuv, mu0_ms_v, H, jex) : 0.0f;\n"
        "        float e_m = simd_shuffle_up(ek, 1u);\n"
        "        float e_p = simd_shuffle_down(ek, 1u);\n"
        "        float e_int = is_int ? ek : -FLT_MAX;\n"
        "        float e_max = simd_max(e_int);\n"
        "        uint k_ci = simd_min((is_int && ek == e_max) ? sg_i : 64u);\n"
        "        if (k_ci >= P) k_ci = 1u;\n"
        "\n"
        "        float3 tp[8], tm[8];\n"
        "        float lp2 = 0.0f, lm2 = 0.0f;\n"
        "        for (uint s = 0u; s < Ns; s++) {\n"
        "            float3 mm = float3(simd_shuffle_up(m[s].x, 1u), simd_shuffle_up(m[s].y, 1u), simd_shuffle_up(m[s].z, 1u));\n"
        "            float3 mp = float3(simd_shuffle_down(m[s].x, 1u), simd_shuffle_down(m[s].y, 1u), simd_shuffle_down(m[s].z, 1u));\n"
        "            if (is_int) {\n"
        "                float lps = geo_dist3(m[s], mp), lms = geo_dist3(mm, m[s]);\n"
        "                lp2 += lps * lps; lm2 += lms * lms;\n"
        "                float3 tvp = mp - dot(mp, m[s]) * m[s];\n"
        "                float ntp = sqrt(dot(tvp, tvp));\n"
        "                tp[s] = (ntp > 1e-7f) ? (tvp * (lps / ntp)) : float3(0.0f);\n"
        "                float3 tvm = -(mm - dot(mm, m[s]) * m[s]);\n"
        "                float ntm = sqrt(dot(tvm, tvm));\n"
        "                tm[s] = (ntm > 1e-7f) ? (tvm * (lms / ntm)) : float3(0.0f);\n"
        "            }\n"
        "        }\n"
        "        if (is_int) {\n"
        "            float lp = sqrt(lp2), lm = sqrt(lm2);\n"
        "            float wp = 1.0f, wm = 0.0f;\n"
        "            if (e_p > ek && ek > e_m) { wp = 1.0f; wm = 0.0f; }\n"
        "            else if (e_p < ek && ek < e_m) { wp = 0.0f; wm = 1.0f; }\n"
        "            else {\n"
        "                float dmax = fmax(fabs(e_p - ek), fabs(e_m - ek));\n"
        "                float dmin = fmin(fabs(e_p - ek), fabs(e_m - ek));\n"
        "                if (dmax > 0.0f) {\n"
        "                    float r = dmin / dmax;\n"
        "                    if (e_p > e_m) { wp = 1.0f; wm = r; }\n"
        "                    else { wp = r; wm = 1.0f; }\n"
        "                } else { wp = 1.0f; wm = 1.0f; }\n"
        "            }\n"
        "            float3 tau[8];\n"
        "            float tn2 = 0.0f;\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                float3 t = wp * tp[s] + wm * tm[s];\n"
        "                t -= dot(t, m[s]) * m[s];\n"
        "                tau[s] = t; tn2 += dot(t, t);\n"
        "            }\n"
        "            if (tn2 > 1e-24f) {\n"
        "                float tn = sqrt(tn2);\n"
        "                for (uint s = 0u; s < Ns; s++) tau[s] /= tn;\n"
        "            }\n"
        "            float3 fg[8];\n"
        "            gneb_eval_fg(m, Ns, u_ax, kuv, mu0_ms_v, H, jex, esc, fg);\n"
        "            float fpar = 0.0f;\n"
        "            for (uint s = 0u; s < Ns; s++) fpar += dot(fg[s], tau[s]);\n"
        "            bool is_ci = (p.climbing_image != 0u && it >= ci_start && sg_i == k_ci);\n"
        "            float pc = is_ci ? (-2.0f * fpar) : (p.spring_k * (lp - lm) - fpar);\n"
        "            float3 F[8];\n"
        "            float pv = 0.0f, v2 = 0.0f, f2 = 0.0f;\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                F[s] = fg[s] + pc * tau[s];\n"
        "                pv += dot(v[s], F[s]); v2 += dot(v[s], v[s]); f2 += dot(F[s], F[s]);\n"
        "            }\n"
        "            if (pv > 0.0f && f2 > 1e-24f) {\n"
        "                float bl = p.damping * sqrt(v2 / f2);\n"
        "                for (uint s = 0u; s < Ns; s++) v[s] = (1.0f - p.damping) * v[s] + bl * F[s];\n"
        "            } else {\n"
        "                for (uint s = 0u; s < Ns; s++) v[s] = float3(0.0f);\n"
        "            }\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                v[s] += p.step_size * F[s];\n"
        "                float3 dm = p.step_size * v[s];\n"
        "                float th = sqrt(dot(dm, dm));\n"
        "                if (th > 0.25f) { dm *= (0.25f / th); th = 0.25f; }\n"
        "                if (th > 1e-7f) {\n"
        "                    float3 dir = dm / th;\n"
        "                    float ct = cos(th), stv = sin(th);\n"
        "                    float3 mn = ct * m[s] + stv * dir;\n"
        "                    float rx, ry, rz;\n"
        "                    if (mag_fast_renorm3(mn.x, mn.y, mn.z, rx, ry, rz) <= 0) {\n"
        "                        out_nf = true; rx = 0.0f; ry = 0.0f; rz = 1.0f;\n"
        "                    }\n"
        "                    float3 mu = float3(rx, ry, rz);\n"
        "                    float vu = dot(v[s], dir);\n"
        "                    float3 vn = v[s] - (stv * m[s] + (1.0f - ct) * dir) * vu;\n"
        "                    v[s] = vn - dot(vn, mu) * mu;\n"
        "                    m[s] = mu;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float ek = (sg_i < P) ? gneb_eval_e(m, Ns, u_ax, kuv, mu0_ms_v, H, jex) : 0.0f;\n"
        "    float e0 = simd_broadcast(ek, 0u);\n"
        "    float e_end = simd_shuffle(ek, P - 1u);\n"
        "    float e_int = is_int ? ek : -FLT_MAX;\n"
        "    float e_max = simd_max(e_int);\n"
        "    uint k_ci = simd_min((is_int && ek == e_max) ? sg_i : 64u);\n"
        "    if (k_ci >= P) k_ci = 1u;\n"
        "    float e_sad = simd_shuffle(ek, k_ci);\n"
        "    float3 fg_loc[8];\n"
        "    float g2_loc = 0.0f;\n"
        "    if (sg_i == k_ci) {\n"
        "        gneb_eval_fg(m, Ns, u_ax, kuv, mu0_ms_v, H, jex, esc, fg_loc);\n"
        "        for (uint s = 0u; s < Ns; s++) g2_loc += dot(fg_loc[s], fg_loc[s]);\n"
        "    }\n"
        "    float ci_gnorm = sqrt(simd_shuffle(g2_loc, k_ci));\n"
        "\n"
        "    device float *pout = path_out + ulong(sys) * ulong(P) * ulong(Ns) * 3ul;\n"
        "    device float *eout = energies_out + ulong(sys) * ulong(P);\n"
        "    if (sg_i < P) {\n"
        "        if (!isfinite(ek)) out_nf = true;\n"
        "        eout[sg_i] = ek;\n"
        "        for (uint s = 0u; s < Ns; s++) {\n"
        "            ulong off = (ulong(sg_i) * Ns + s) * 3ul;\n"
        "            if (!isfinite(m[s].x) || !isfinite(m[s].y) || !isfinite(m[s].z)) out_nf = true;\n"
        "            pout[off] = m[s].x; pout[off + 1ul] = m[s].y; pout[off + 2ul] = m[s].z;\n"
        "        }\n"
        "    }\n"
        "    if (w_tau) {\n"
        "        float e_m = simd_shuffle_up(ek, 1u), e_p = simd_shuffle_down(ek, 1u);\n"
        "        float3 t_loc[8];\n"
        "        float tn2 = 0.0f;\n"
        "        for (uint s = 0u; s < Ns; s++) {\n"
        "            float3 mm = float3(simd_shuffle_up(m[s].x, 1u), simd_shuffle_up(m[s].y, 1u), simd_shuffle_up(m[s].z, 1u));\n"
        "            float3 mp = float3(simd_shuffle_down(m[s].x, 1u), simd_shuffle_down(m[s].y, 1u), simd_shuffle_down(m[s].z, 1u));\n"
        "            if (sg_i < P) {\n"
        "                float3 tv;\n"
        "                if (sg_i == 0u) tv = mp - dot(mp, m[s]) * m[s];\n"
        "                else if (sg_i + 1u == P) tv = -(mm - dot(mm, m[s]) * m[s]);\n"
        "                else {\n"
        "                    float lps = geo_dist3(m[s], mp), lms = geo_dist3(mm, m[s]);\n"
        "                    float3 tvp = mp - dot(mp, m[s]) * m[s]; float ntp = sqrt(dot(tvp, tvp));\n"
        "                    tvp = (ntp > 1e-7f) ? (tvp * (lps / ntp)) : float3(0.0f);\n"
        "                    float3 tvm = -(mm - dot(mm, m[s]) * m[s]); float ntm = sqrt(dot(tvm, tvm));\n"
        "                    tvm = (ntm > 1e-7f) ? (tvm * (lms / ntm)) : float3(0.0f);\n"
        "                    float wp = 1.0f, wm = 1.0f;\n"
        "                    if (e_p > ek && ek > e_m) { wp = 1.0f; wm = 0.0f; }\n"
        "                    else if (e_p < ek && ek < e_m) { wp = 0.0f; wm = 1.0f; }\n"
        "                    else {\n"
        "                        float dmax = fmax(fabs(e_p - ek), fabs(e_m - ek));\n"
        "                        float dmin = fmin(fabs(e_p - ek), fabs(e_m - ek));\n"
        "                        if (dmax > 0.0f) {\n"
        "                            float r = dmin / dmax;\n"
        "                            wp = (e_p > e_m) ? 1.0f : r;\n"
        "                            wm = (e_p > e_m) ? r : 1.0f;\n"
        "                        }\n"
        "                    }\n"
        "                    tv = wp * tvp + wm * tvm;\n"
        "                }\n"
        "                tv -= dot(tv, m[s]) * m[s];\n"
        "                t_loc[s] = tv; tn2 += dot(tv, tv);\n"
        "            }\n"
        "        }\n"
        "        if (sg_i < P) {\n"
        "            float tn = tn2 > 1e-24f ? sqrt(tn2) : 0.0f;\n"
        "            device float *tout = tangents_out + ulong(sys) * ulong(P) * ulong(Ns) * 3ul;\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                ulong off = (ulong(sg_i) * Ns + s) * 3ul;\n"
        "                float3 tv = tn > 0.0f ? (t_loc[s] / tn) : float3(0.0f);\n"
        "                tout[off] = tv.x; tout[off + 1ul] = tv.y; tout[off + 2ul] = tv.z;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(out_nf)) {\n"
        "        if (sg_i == 0u) mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (sg_i == 0u) {\n"
        "        float de_fwd = e_sad - e0, de_rev = e_sad - e_end;\n"
        "        device float *bout = barriers_out + ulong(sys) * 4ul;\n"
        "        bout[0] = de_fwd; bout[1] = de_rev; bout[2] = ci_gnorm; bout[3] = float(k_ci);\n"
        "        if (!isfinite(de_fwd) || !isfinite(de_rev) || !isfinite(ci_gnorm)) {\n"
        "            mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "        } else if (p.want_stats != 0u) {\n"
        "            mag_atomic_add_f(&st->total_u, de_fwd);\n"
        "            mag_atomic_add_f(&st->aux_u, ci_gnorm);\n"
        "            if (ci_gnorm <= p.tol) {\n"
        "                atomic_fetch_add_explicit(&st->counts[0], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General 64-thread TG CI-GNEB for 33 <= P <= 64 (1 system/TG)\n"
        "kernel void k_gneb_tg64(\n"
        "    device const float *systems_in [[buffer(0)]],\n"
        "    device const float *path_in [[buffer(1)]],\n"
        "    device float *path_out [[buffer(2)]],\n"
        "    device float *energies_out [[buffer(3)]],\n"
        "    device float *barriers_out [[buffer(4)]],\n"
        "    device float *tangents_out [[buffer(5)]],\n"
        "    device MagStat *st [[buffer(6)]],\n"
        "    constant MagGnebP &p [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint sys = p.s0 + tgid;\n"
        "    if (sys >= p.s1) return;\n"
        "\n"
        "    const uint P = p.n_images, Ns = p.n_spins;\n"
        "    const uint ci_start = (p.n_iters / 4u > 1u) ? (p.n_iters / 4u) : 1u;\n"
        "    const bool w_tau = (p.mask & 1u) != 0u;\n"
        "    threadgroup float sm_m[64][8][3];\n"
        "    threadgroup float sm_e[64];\n"
        "    threadgroup float sm_sh[10]; // u(3), kuv, mu0_ms_v, H(3), jex, esc\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    threadgroup uint tg_kci;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    device const float *sp = systems_in + ulong(sys) * 10ul;\n"
        "    uint lfl = 0u;\n"
        "    if (tid < 10u && !isfinite(sp[tid])) lfl |= MAG_ST_NONFINITE;\n"
        "    float3 m[8], v[8];\n"
        "    for (uint s = 0u; s < 8u; s++) { m[s] = float3(0.0f, 0.0f, 1.0f); v[s] = float3(0.0f); }\n"
        "    device const float *pin = path_in + ulong(sys) * ulong(P) * ulong(Ns) * 3ul;\n"
        "    if (tid < P) {\n"
        "        for (uint s = 0u; s < Ns; s++) {\n"
        "            ulong off = (ulong(tid) * Ns + s) * 3ul;\n"
        "            float ux, uy, uz;\n"
        "            int ok = mag_safe_norm3(pin[off], pin[off + 1ul], pin[off + 2ul], ux, uy, uz);\n"
        "            if (ok < 0) lfl |= MAG_ST_NONFINITE;\n"
        "            else if (ok == 0) lfl |= MAG_ST_RANGE;\n"
        "            else {\n"
        "                m[s] = float3(ux, uy, uz);\n"
        "                sm_m[tid][s][0] = ux; sm_m[tid][s][1] = uy; sm_m[tid][s][2] = uz;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        bool snf = false;\n"
        "        for (uint i = 0u; i < 10u; i++) if (!isfinite(sp[i])) snf = true;\n"
        "        if (snf) lfl |= MAG_ST_NONFINITE;\n"
        "        else {\n"
        "            float ux = 0.0f, uy = 0.0f, uz = 1.0f;\n"
        "            int uok = mag_safe_norm3(sp[0], sp[1], sp[2], ux, uy, uz);\n"
        "            float ku = sp[3], ms = sp[4], vol = sp[5], jex = sp[9];\n"
        "            float hx = sp[6], hy = sp[7], hz = sp[8];\n"
        "            if (ku == 0.0f && uok == 0) { ux = 0.0f; uy = 0.0f; uz = 1.0f; uok = 1; }\n"
        "            float mu0_ms = p.mu0 * ms;\n"
        "            if (uok <= 0 || ku < 0.0f || !(ms > 0.0f) || !(vol > 0.0f) || !mag_check_pos(mu0_ms)) {\n"
        "                lfl |= MAG_ST_RANGE;\n"
        "            } else {\n"
        "                float kuv = ku * vol, mmv = mu0_ms * vol;\n"
        "                float hmx = fmax(fabs(hx), fmax(fabs(hy), fabs(hz)));\n"
        "                float zsc = 0.0f;\n"
        "                if (hmx > 0.0f) {\n"
        "                    float rhx = hx / hmx, rhy = hy / hmx, rhz = hz / hmx;\n"
        "                    zsc = (mmv * hmx) * sqrt(rhx * rhx + rhy * rhy + rhz * rhz);\n"
        "                }\n"
        "                float esc = fmax(kuv, fmax(zsc, fabs(jex)));\n"
        "                if (!isfinite(kuv) || !isfinite(mmv) || !isfinite(zsc) || !isfinite(esc) || !(esc > 0.0f)) lfl |= MAG_ST_RANGE;\n"
        "                else {\n"
        "                    sm_sh[0] = ux; sm_sh[1] = uy; sm_sh[2] = uz;\n"
        "                    sm_sh[3] = kuv; sm_sh[4] = mmv;\n"
        "                    sm_sh[5] = hx; sm_sh[6] = hy; sm_sh[7] = hz;\n"
        "                    sm_sh[8] = jex; sm_sh[9] = esc;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lfl != 0u) atomic_fetch_or_explicit(&tg_bad, lfl, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint bad = atomic_load_explicit(&tg_bad, memory_order_relaxed);\n"
        "    if (bad != 0u) {\n"
        "        if (tid == 0u) mag_set_flag(st, bad);\n"
        "        return;\n"
        "    }\n"
        "    float3 u_ax = float3(sm_sh[0], sm_sh[1], sm_sh[2]);\n"
        "    float kuv = sm_sh[3], mu0_ms_v = sm_sh[4];\n"
        "    float3 H = float3(sm_sh[5], sm_sh[6], sm_sh[7]);\n"
        "    float jex = sm_sh[8], esc = sm_sh[9];\n"
        "    bool is_int = (tid >= 1u && tid + 1u < P);\n"
        "\n"
        "    for (uint it = 0u; it < p.n_iters; it++) {\n"
        "        if (tid < P) sm_e[tid] = gneb_eval_e(m, Ns, u_ax, kuv, mu0_ms_v, H, jex);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            uint kc = 1u;\n"
        "            for (uint k = 2u; k + 1u < P; k++) if (sm_e[k] > sm_e[kc]) kc = k;\n"
        "            tg_kci = kc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (is_int) {\n"
        "            float ek = sm_e[tid], e_m = sm_e[tid - 1u], e_p = sm_e[tid + 1u];\n"
        "            float3 tp[8], tm[8];\n"
        "            float lp2 = 0.0f, lm2 = 0.0f;\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                float3 mm = float3(sm_m[tid - 1u][s][0], sm_m[tid - 1u][s][1], sm_m[tid - 1u][s][2]);\n"
        "                float3 mp = float3(sm_m[tid + 1u][s][0], sm_m[tid + 1u][s][1], sm_m[tid + 1u][s][2]);\n"
        "                float lps = geo_dist3(m[s], mp), lms = geo_dist3(mm, m[s]);\n"
        "                lp2 += lps * lps; lm2 += lms * lms;\n"
        "                float3 tvp = mp - dot(mp, m[s]) * m[s]; float ntp = sqrt(dot(tvp, tvp));\n"
        "                tp[s] = (ntp > 1e-7f) ? (tvp * (lps / ntp)) : float3(0.0f);\n"
        "                float3 tvm = -(mm - dot(mm, m[s]) * m[s]); float ntm = sqrt(dot(tvm, tvm));\n"
        "                tm[s] = (ntm > 1e-7f) ? (tvm * (lms / ntm)) : float3(0.0f);\n"
        "            }\n"
        "            float lp = sqrt(lp2), lm = sqrt(lm2);\n"
        "            float wp = 1.0f, wm = 0.0f;\n"
        "            if (e_p > ek && ek > e_m) { wp = 1.0f; wm = 0.0f; }\n"
        "            else if (e_p < ek && ek < e_m) { wp = 0.0f; wm = 1.0f; }\n"
        "            else {\n"
        "                float dmax = fmax(fabs(e_p - ek), fabs(e_m - ek));\n"
        "                float dmin = fmin(fabs(e_p - ek), fabs(e_m - ek));\n"
        "                if (dmax > 0.0f) {\n"
        "                    float r = dmin / dmax;\n"
        "                    if (e_p > e_m) { wp = 1.0f; wm = r; }\n"
        "                    else { wp = r; wm = 1.0f; }\n"
        "                } else { wp = 1.0f; wm = 1.0f; }\n"
        "            }\n"
        "            float3 tau[8];\n"
        "            float tn2 = 0.0f;\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                float3 t = wp * tp[s] + wm * tm[s];\n"
        "                t -= dot(t, m[s]) * m[s];\n"
        "                tau[s] = t; tn2 += dot(t, t);\n"
        "            }\n"
        "            if (tn2 > 1e-24f) {\n"
        "                float tn = sqrt(tn2);\n"
        "                for (uint s = 0u; s < Ns; s++) tau[s] /= tn;\n"
        "            }\n"
        "            float3 fg[8];\n"
        "            gneb_eval_fg(m, Ns, u_ax, kuv, mu0_ms_v, H, jex, esc, fg);\n"
        "            float fpar = 0.0f;\n"
        "            for (uint s = 0u; s < Ns; s++) fpar += dot(fg[s], tau[s]);\n"
        "            bool is_ci = (p.climbing_image != 0u && it >= ci_start && tid == tg_kci);\n"
        "            float pc = is_ci ? (-2.0f * fpar) : (p.spring_k * (lp - lm) - fpar);\n"
        "            float3 F[8];\n"
        "            float pv = 0.0f, v2 = 0.0f, f2 = 0.0f;\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                F[s] = fg[s] + pc * tau[s];\n"
        "                pv += dot(v[s], F[s]); v2 += dot(v[s], v[s]); f2 += dot(F[s], F[s]);\n"
        "            }\n"
        "            if (pv > 0.0f && f2 > 1e-24f) {\n"
        "                float bl = p.damping * sqrt(v2 / f2);\n"
        "                for (uint s = 0u; s < Ns; s++) v[s] = (1.0f - p.damping) * v[s] + bl * F[s];\n"
        "            } else {\n"
        "                for (uint s = 0u; s < Ns; s++) v[s] = float3(0.0f);\n"
        "            }\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                v[s] += p.step_size * F[s];\n"
        "                float3 dm = p.step_size * v[s];\n"
        "                float th = sqrt(dot(dm, dm));\n"
        "                if (th > 0.25f) { dm *= (0.25f / th); th = 0.25f; }\n"
        "                if (th > 1e-7f) {\n"
        "                    float3 dir = dm / th;\n"
        "                    float ct = cos(th), stv = sin(th);\n"
        "                    float3 mn = ct * m[s] + stv * dir;\n"
        "                    float rx, ry, rz;\n"
        "                    if (mag_fast_renorm3(mn.x, mn.y, mn.z, rx, ry, rz) <= 0) {\n"
        "                        atomic_fetch_or_explicit(&tg_bad, MAG_ST_NONFINITE, memory_order_relaxed);\n"
        "                        rx = 0.0f; ry = 0.0f; rz = 1.0f;\n"
        "                    }\n"
        "                    float3 mu = float3(rx, ry, rz);\n"
        "                    float vu = dot(v[s], dir);\n"
        "                    float3 vn = v[s] - (stv * m[s] + (1.0f - ct) * dir) * vu;\n"
        "                    v[s] = vn - dot(vn, mu) * mu;\n"
        "                    m[s] = mu;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (is_int) {\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                sm_m[tid][s][0] = m[s].x; sm_m[tid][s][1] = m[s].y; sm_m[tid][s][2] = m[s].z;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (tid < P) sm_e[tid] = gneb_eval_e(m, Ns, u_ax, kuv, mu0_ms_v, H, jex);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint kc = 1u;\n"
        "        for (uint k = 2u; k + 1u < P; k++) if (sm_e[k] > sm_e[kc]) kc = k;\n"
        "        tg_kci = kc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *pout = path_out + ulong(sys) * ulong(P) * ulong(Ns) * 3ul;\n"
        "    device float *eout = energies_out + ulong(sys) * ulong(P);\n"
        "    if (tid < P) {\n"
        "        float ek = sm_e[tid];\n"
        "        if (!isfinite(ek)) atomic_fetch_or_explicit(&tg_bad, MAG_ST_NONFINITE, memory_order_relaxed);\n"
        "        eout[tid] = ek;\n"
        "        for (uint s = 0u; s < Ns; s++) {\n"
        "            ulong off = (ulong(tid) * Ns + s) * 3ul;\n"
        "            if (!isfinite(m[s].x) || !isfinite(m[s].y) || !isfinite(m[s].z)) {\n"
        "                atomic_fetch_or_explicit(&tg_bad, MAG_ST_NONFINITE, memory_order_relaxed);\n"
        "            }\n"
        "            pout[off] = m[s].x; pout[off + 1ul] = m[s].y; pout[off + 2ul] = m[s].z;\n"
        "        }\n"
        "        if (w_tau) {\n"
        "            float3 t_loc[8]; float tn2 = 0.0f;\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                float3 tv;\n"
        "                if (tid == 0u) {\n"
        "                    float3 mp = float3(sm_m[1][s][0], sm_m[1][s][1], sm_m[1][s][2]);\n"
        "                    tv = mp - dot(mp, m[s]) * m[s];\n"
        "                } else if (tid + 1u == P) {\n"
        "                    float3 mm = float3(sm_m[tid - 1u][s][0], sm_m[tid - 1u][s][1], sm_m[tid - 1u][s][2]);\n"
        "                    tv = -(mm - dot(mm, m[s]) * m[s]);\n"
        "                } else {\n"
        "                    float3 mm = float3(sm_m[tid - 1u][s][0], sm_m[tid - 1u][s][1], sm_m[tid - 1u][s][2]);\n"
        "                    float3 mp = float3(sm_m[tid + 1u][s][0], sm_m[tid + 1u][s][1], sm_m[tid + 1u][s][2]);\n"
        "                    float lps = geo_dist3(m[s], mp), lms = geo_dist3(mm, m[s]);\n"
        "                    float3 tvp = mp - dot(mp, m[s]) * m[s]; float ntp = sqrt(dot(tvp, tvp));\n"
        "                    tvp = (ntp > 1e-7f) ? (tvp * (lps / ntp)) : float3(0.0f);\n"
        "                    float3 tvm = -(mm - dot(mm, m[s]) * m[s]); float ntm = sqrt(dot(tvm, tvm));\n"
        "                    tvm = (ntm > 1e-7f) ? (tvm * (lms / ntm)) : float3(0.0f);\n"
        "                    float e_m = sm_e[tid - 1u], e_p = sm_e[tid + 1u];\n"
        "                    float wp = 1.0f, wm = 1.0f;\n"
        "                    if (e_p > ek && ek > e_m) { wp = 1.0f; wm = 0.0f; }\n"
        "                    else if (e_p < ek && ek < e_m) { wp = 0.0f; wm = 1.0f; }\n"
        "                    else {\n"
        "                        float dmax = fmax(fabs(e_p - ek), fabs(e_m - ek));\n"
        "                        float dmin = fmin(fabs(e_p - ek), fabs(e_m - ek));\n"
        "                        if (dmax > 0.0f) {\n"
        "                            float r = dmin / dmax;\n"
        "                            wp = (e_p > e_m) ? 1.0f : r;\n"
        "                            wm = (e_p > e_m) ? r : 1.0f;\n"
        "                        }\n"
        "                    }\n"
        "                    tv = wp * tvp + wm * tvm;\n"
        "                }\n"
        "                tv -= dot(tv, m[s]) * m[s]; t_loc[s] = tv; tn2 += dot(tv, tv);\n"
        "            }\n"
        "            float tn = tn2 > 1e-24f ? sqrt(tn2) : 0.0f;\n"
        "            device float *tout = tangents_out + ulong(sys) * ulong(P) * ulong(Ns) * 3ul;\n"
        "            for (uint s = 0u; s < Ns; s++) {\n"
        "                ulong off = (ulong(tid) * Ns + s) * 3ul;\n"
        "                float3 tv = tn > 0.0f ? (t_loc[s] / tn) : float3(0.0f);\n"
        "                tout[off] = tv.x; tout[off + 1ul] = tv.y; tout[off + 2ul] = tv.z;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint bad2 = atomic_load_explicit(&tg_bad, memory_order_relaxed);\n"
        "    if (bad2 != 0u) { if (tid == 0u) mag_set_flag(st, bad2); return; }\n"
        "    if (tid == tg_kci) {\n"
        "        float3 fg_ci[8];\n"
        "        gneb_eval_fg(m, Ns, u_ax, kuv, mu0_ms_v, H, jex, esc, fg_ci);\n"
        "        float g2 = 0.0f;\n"
        "        for (uint s = 0u; s < Ns; s++) g2 += dot(fg_ci[s], fg_ci[s]);\n"
        "        float ci_gnorm = sqrt(g2);\n"
        "        float de_fwd = sm_e[tg_kci] - sm_e[0], de_rev = sm_e[tg_kci] - sm_e[P - 1u];\n"
        "        device float *bout = barriers_out + ulong(sys) * 4ul;\n"
        "        bout[0] = de_fwd; bout[1] = de_rev; bout[2] = ci_gnorm; bout[3] = float(tg_kci);\n"
        "        if (!isfinite(de_fwd) || !isfinite(de_rev) || !isfinite(ci_gnorm)) {\n"
        "            mag_set_flag(st, MAG_ST_NONFINITE);\n"
        "        } else if (p.want_stats != 0u) {\n"
        "            mag_atomic_add_f(&st->total_u, de_fwd);\n"
        "            mag_atomic_add_f(&st->aux_u, ci_gnorm);\n"
        "            if (ci_gnorm <= p.tol) {\n"
        "                atomic_fetch_add_explicit(&st->counts[0], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// === PILLAR 6: Batched Stochastic Thermal Brown-LLG (Philox + Heun) ===\n"
        "static inline uint4 mag_philox4x32_10(uint4 c, uint k0, uint k1) {\n"
        "    for (uint pass = 0u; pass < 10u; pass++) {\n"
        "        uint hi0 = mulhi(MAG_PHILOX_M0, c.x), lo0 = MAG_PHILOX_M0 * c.x;\n"
        "        uint hi1 = mulhi(MAG_PHILOX_M1, c.z), lo1 = MAG_PHILOX_M1 * c.z;\n"
        "        c = uint4(hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0);\n"
        "        k0 += MAG_PHILOX_W0; k1 += MAG_PHILOX_W1;\n"
        "    }\n"
        "    return c;\n"
        "}\n"
        "\n"
        "kernel void k_thermal(\n"
        "    device const float *m_in [[buffer(0)]],\n"
        "    device const float *spins_in [[buffer(1)]],\n"
        "    device float *m_out [[buffer(2)]],\n"
        "    device float *avg_out [[buffer(3)]],\n"
        "    device MagStat *st [[buffer(4)]],\n"
        "    constant MagThermalP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const bool has_sp = (p.mask & 1u) != 0u;\n"
        "    const bool w_avg = (p.mask & 2u) != 0u;\n"
        "    const float dt = p.dt, hdt = 0.5f * dt, gam_dt = p.gamma * dt;\n"
        "    const float3 u_ax = float3(p.ux, p.uy, p.uz);\n"
        "    float l_mz = 0.0f, l_mz2 = 0.0f;\n"
        "    uint lfl = 0u;\n"
        "\n"
        "    for (uint s = p.s0 + gid; s < p.s1; s += gsz) {\n"
        "        device const float *mi = m_in + ulong(s) * 3ul;\n"
        "        float mx, my, mz;\n"
        "        int ok = mag_safe_norm3(mi[0], mi[1], mi[2], mx, my, mz);\n"
        "        if (ok < 0) { lfl |= MAG_ST_NONFINITE; continue; }\n"
        "        if (ok == 0) { lfl |= MAG_ST_RANGE; continue; }\n"
        "\n"
        "        float ku = p.k_u, ms = p.m_s, vol = p.vol, al = p.alpha;\n"
        "        float hx = p.hx0, hy = p.hy0, hz = p.hz0, tk = p.temp_k;\n"
        "        if (has_sp) {\n"
        "            device const float *sp = spins_in + ulong(s) * 8ul;\n"
        "            ku = sp[0]; ms = sp[1]; vol = sp[2]; al = sp[3];\n"
        "            hx = sp[4]; hy = sp[5]; hz = sp[6]; tk = sp[7];\n"
        "            if (!isfinite(ku) || !isfinite(ms) || !isfinite(vol) || !isfinite(al) ||\n"
        "                !isfinite(hx) || !isfinite(hy) || !isfinite(hz) || !isfinite(tk)) {\n"
        "                lfl |= MAG_ST_NONFINITE; continue;\n"
        "            }\n"
        "            if (!(ms > 0.0f) || !(vol > 0.0f) || al < 0.0f || tk < 0.0f) {\n"
        "                lfl |= MAG_ST_RANGE; continue;\n"
        "            }\n"
        "        }\n"
        "        float mu0_ms = p.mu0 * ms;\n"
        "        float a2p1 = 1.0f + al * al;\n"
        "        float gp = p.gamma / a2p1;\n"
        "        if (!mag_check_pos(mu0_ms) || !mag_check_pos(a2p1) || !mag_check_pos(gp)) {\n"
        "            lfl |= MAG_ST_RANGE; continue;\n"
        "        }\n"
        "        float cani = ku != 0.0f ? (2.0f * ku) / mu0_ms : 0.0f;\n"
        "        float sig = 0.0f;\n"
        "        if (tk > 0.0f && al > 0.0f) {\n"
        "            float kb_v = p.k_b / vol;\n"
        "            float kbt_v = kb_v * tk;\n"
        "            float vth = ((2.0f * al) * (kbt_v / mu0_ms)) / gam_dt;\n"
        "            if (!isfinite(kb_v) || !isfinite(kbt_v) || !isfinite(vth) || vth < 0.0f || !isfinite(sqrt(vth))) {\n"
        "                lfl |= MAG_ST_RANGE; continue;\n"
        "            }\n"
        "            sig = sqrt(vth);\n"
        "        }\n"
        "        if (!isfinite(cani)) { lfl |= MAG_ST_RANGE; continue; }\n"
        "\n"
        "        float3 mv = float3(mx, my, mz), H0 = float3(hx, hy, hz), sm = float3(0.0f);\n"
        "        for (uint step = 0u; step < p.n_steps; step++) {\n"
        "            float3 ht = H0;\n"
        "            if (sig > 0.0f) {\n"
        "                uint4 r = mag_philox4x32_10(uint4(s, step, MAG_PHILOX_TAG, 0u), p.k0, p.k1);\n"
        "                float u0 = (float(r.x) + 0.5f) * (1.0f / 4294967296.0f);\n"
        "                float u1 = (float(r.y) + 0.5f) * (1.0f / 4294967296.0f);\n"
        "                float u2 = (float(r.z) + 0.5f) * (1.0f / 4294967296.0f);\n"
        "                float u3 = (float(r.w) + 0.5f) * (1.0f / 4294967296.0f);\n"
        "                float rad0 = sqrt(-2.0f * log(u0));\n"
        "                float ang0 = MAG_TWO_PI * u1;\n"
        "                float rad1 = sqrt(-2.0f * log(u2));\n"
        "                float ang1 = MAG_TWO_PI * u3;\n"
        "                ht += sig * float3(rad0 * cos(ang0), rad0 * sin(ang0), rad1 * cos(ang1));\n"
        "            }\n"
        "            float3 h1 = ht + (cani * dot(mv, u_ax)) * u_ax;\n"
        "            float3 c1 = cross(mv, h1), d1 = cross(mv, c1);\n"
        "            float3 k1 = -gp * (c1 + al * d1);\n"
        "            float3 mp_raw = mv + dt * k1;\n"
        "            float px, py, pz;\n"
        "            if (mag_fast_renorm3(mp_raw.x, mp_raw.y, mp_raw.z, px, py, pz) <= 0) {\n"
        "                lfl |= MAG_ST_NONFINITE; break;\n"
        "            }\n"
        "            float3 mp = float3(px, py, pz);\n"
        "            float3 h2 = ht + (cani * dot(mp, u_ax)) * u_ax;\n"
        "            float3 c2 = cross(mp, h2), d2 = cross(mp, c2);\n"
        "            float3 k2 = -gp * (c2 + al * d2);\n"
        "            float3 mn_raw = mv + hdt * (k1 + k2);\n"
        "            if (mag_fast_renorm3(mn_raw.x, mn_raw.y, mn_raw.z, px, py, pz) <= 0) {\n"
        "                lfl |= MAG_ST_NONFINITE; break;\n"
        "            }\n"
        "            mv = float3(px, py, pz);\n"
        "            if (w_avg) sm += mv;\n"
        "        }\n"
        "        device float *mo = m_out + ulong(s) * 3ul;\n"
        "        mo[0] = mv.x; mo[1] = mv.y; mo[2] = mv.z;\n"
        "        if (!isfinite(mv.x) || !isfinite(mv.y) || !isfinite(mv.z)) lfl |= MAG_ST_NONFINITE;\n"
        "        if (w_avg) {\n"
        "            device float *ao = avg_out + ulong(s) * 4ul;\n"
        "            float inv_n = 1.0f / float(p.n_steps);\n"
        "            float md = dot(mv, u_ax);\n"
        "            float ef = (ku * (1.0f - md * md) - mu0_ms * dot(mv, H0)) * vol;\n"
        "            ao[0] = sm.x * inv_n; ao[1] = sm.y * inv_n; ao[2] = sm.z * inv_n; ao[3] = ef;\n"
        "            if (!isfinite(ao[0]) || !isfinite(ao[1]) || !isfinite(ao[2]) || !isfinite(ao[3])) {\n"
        "                lfl |= MAG_ST_NONFINITE;\n"
        "            }\n"
        "        }\n"
        "        l_mz += mv.z; l_mz2 += mv.z * mv.z;\n"
        "    }\n"
        "    if (lfl != 0u) mag_set_flag(st, lfl);\n"
        "    if (p.want_stats != 0u) {\n"
        "        float smz = simd_sum(l_mz), smz2 = simd_sum(l_mz2);\n"
        "        if ((tid & 31u) == 0u) {\n"
        "            mag_atomic_add_f(&st->total_u, smz);\n"
        "            mag_atomic_add_f(&st->aux_u, smz2);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, Twiddle Tables, Scratch Pool & Adaptive HETERO Calibration
// ---------------------------------------------------------------------------

typedef enum mag_kp_id {
    KP_INIT_STAT = 0,
    KP_REDUCE_STATS,
    KP_WRITE_SUMMARY,
    KP_LLG_INIT,
    KP_LLG_STAGE,
    KP_LLG_POST,
    KP_DEMAG_VAL,
    KP_DEMAG_ROW_R2C,
    KP_DEMAG_ROW_C2R,
    KP_DEMAG_COL_2D,
    KP_DEMAG_COL_Y_3D,
    KP_DEMAG_Z_3D,
    KP_DEMAG_POST,
    KP_SKY_INIT,
    KP_SKY_STAGE,
    KP_SKY_POST,
    KP_SKY_FIN,
    KP_HYST,
    KP_GNEB_SG32,
    KP_GNEB_TG64,
    KP_THERMAL,
    KP_COUNT
} mag_kp_id;

static const char *const k_mag_kp_names[KP_COUNT] = {
    "k_init_stat",       "k_reduce_stats",  "k_write_summary",
    "k_llg_init",        "k_llg_stage",     "k_llg_post",
    "k_demag_val",       "k_demag_row_r2c", "k_demag_row_c2r",
    "k_demag_col_2d",    "k_demag_col_y_3d","k_demag_z_3d",
    "k_demag_post",      "k_sky_init",      "k_sky_stage",
    "k_sky_post",        "k_sky_fin",       "k_hyst",
    "k_gneb_sg32",       "k_gneb_tg64",     "k_thermal",
};

typedef struct mag_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[KP_COUNT];
    id<MTLBuffer> dummy_buf;
    id<MTLBuffer> tw_c2c_buf;
    id<MTLBuffer> tw_half_buf;
} mag_gpu_cache;

#define MAG_MAX_DEV_CACHES 8u
static pthread_mutex_t g_mag_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static mag_gpu_cache *g_mag_caches[MAG_MAX_DEV_CACHES];
static uint32_t g_mag_cache_count = 0u;

static mag_gpu_cache *get_mag_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_mag_cache_lock);
    for (uint32_t i = 0u; i < g_mag_cache_count; i++) {
        if (g_mag_caches[i]->dev == dev) {
            mag_gpu_cache *c = g_mag_caches[i];
            pthread_mutex_unlock(&g_mag_cache_lock);
            return c;
        }
    }
    mag_gpu_cache *c = (mag_gpu_cache *)calloc(1u, sizeof(mag_gpu_cache));
    if (c == NULL) {
        pthread_mutex_unlock(&g_mag_cache_lock);
        set_msg(msg, msg_sz, "out of memory allocating Metal cache");
        return NULL;
    }
    c->dev = dev;

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:96000u];
        [src appendString:mag_msl_part1()];
        [src appendString:mag_msl_part2()];
        [src appendString:mag_msl_part3()];
        [src appendString:mag_msl_part4()];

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
            pthread_mutex_unlock(&g_mag_cache_lock);
            return NULL;
        }
        for (uint32_t k = 0u; k < KP_COUNT; k++) {
            NSString *fn = [NSString stringWithUTF8String:k_mag_kp_names[k]];
            id<MTLFunction> f = [c->lib newFunctionWithName:fn];
            if (f == nil) {
                char buf[128];
                snprintf(buf, sizeof buf, "missing Metal kernel %s",
                         k_mag_kp_names[k]);
                set_msg(msg, msg_sz, buf);
                free(c);
                pthread_mutex_unlock(&g_mag_cache_lock);
                return NULL;
            }
            c->pso[k] = [dev newComputePipelineStateWithFunction:f error:&err];
            if (c->pso[k] == nil) {
                set_msg(msg, msg_sz,
                        err != nil ? err.localizedDescription.UTF8String
                                   : "pipeline creation failed");
                free(c);
                pthread_mutex_unlock(&g_mag_cache_lock);
                return NULL;
            }
        }
        c->dummy_buf =
            [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        // Build twiddle buffers for power-of-2 sizes m in {2, 4, ..., 1024}
        uint32_t tot_c2c = tw_c2c_off_for(2048u);
        uint32_t tot_half = tw_half_off_for(2048u);
        c->tw_c2c_buf =
            [dev newBufferWithLength:(size_t)tot_c2c * 2u * sizeof(float)
                             options:MTLResourceStorageModeShared];
        c->tw_half_buf =
            [dev newBufferWithLength:(size_t)tot_half * 2u * sizeof(float)
                             options:MTLResourceStorageModeShared];
        if (!c->dummy_buf || !c->tw_c2c_buf || !c->tw_half_buf) {
            set_msg(msg, msg_sz, "failed to allocate Metal twiddle buffers");
            free(c);
            pthread_mutex_unlock(&g_mag_cache_lock);
            return NULL;
        }
        float *tc = (float *)c->tw_c2c_buf.contents;
        for (uint32_t m = 2u; m <= 1024u; m <<= 1u) {
            uint32_t off = tw_c2c_off_for(m);
            for (uint32_t k = 0u; k < m; k++) {
                double ang = -MAG_TWO_PI * (double)k / (double)m;
                tc[(off + k) * 2u + 0u] = (float)cos(ang);
                tc[(off + k) * 2u + 1u] = (float)sin(ang);
            }
        }
        float *th = (float *)c->tw_half_buf.contents;
        for (uint32_t m = 2u; m <= 1024u; m <<= 1u) {
            uint32_t off = tw_half_off_for(m);
            uint32_t mh = m >> 1u;
            for (uint32_t k = 0u; k <= mh; k++) {
                double ang = -MAG_PI * (double)k / (double)m;
                th[(off + k) * 2u + 0u] = (float)cos(ang);
                th[(off + k) * 2u + 1u] = (float)sin(ang);
            }
        }
    }

    if (g_mag_cache_count < MAG_MAX_DEV_CACHES) {
        g_mag_caches[g_mag_cache_count++] = c;
    }
    pthread_mutex_unlock(&g_mag_cache_lock);
    return c;
}

typedef enum mag_sh_slot { SH_STAT = 0, SH_COUNT } mag_sh_slot;
typedef enum mag_pv_slot {
    PV_A = 0,
    PV_B,
    PV_C,
    PV_D,
    PV_E,
    PV_COUNT
} mag_pv_slot;

@interface BmMagScratch : NSObject {
  @public
    id<MTLBuffer> _sh[SH_COUNT];
    id<MTLBuffer> _pv[PV_COUNT];
    size_t _pv_sz[PV_COUNT];
    size_t _pv_total;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
- (BOOL)ensurePrivSlot:(mag_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes;
@end

@implementation BmMagScratch
- (BOOL)ensurePrivSlot:(mag_pv_slot)slot
                device:(id<MTLDevice>)dev
                 bytes:(size_t)bytes
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    if (_pv[slot] != nil && _pv_sz[slot] >= bytes) return YES;
    size_t delta = bytes - _pv_sz[slot];
    if (_pv_total + delta > MAG_SCRATCH_MAX_TOTAL) return NO;
    id<MTLBuffer> nb =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (nb == nil) return NO;
    _pv[slot] = nb;
    _pv_total += delta;
    _pv_sz[slot] = bytes;
    return YES;
}
@end

@interface BmMagScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmMagScratch *> *_free;
}
- (BmMagScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmMagScratch *)sc;
@end

@implementation BmMagScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [NSMutableArray arrayWithCapacity:MAG_POOL_KEEP];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmMagScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmMagScratch *found = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmMagScratch *c = _free[i];
        if (c.doneEvent.signaledValue >= c.doneSig) {
            found = c;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (found != nil) return found;

    BmMagScratch *sc = [[BmMagScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = [dev newSharedEvent];
    sc.doneSig = 0ull;
    sc->_sh[SH_STAT] =
        [dev newBufferWithLength:sizeof(MagStatHost)
                         options:MTLResourceStorageModeShared];
    if (sc.doneEvent == nil || sc->_sh[SH_STAT] == nil) return nil;
    return sc;
}
- (void)recycle:(BmMagScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < MAG_POOL_KEEP) {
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

// Per-context cached Newell-Williams-Dunlop Fourier demagnetization kernel
#define MAG_DEMAG_CACHE_SLOTS 8u
typedef struct mag_demag_kentry {
    uint32_t nx, ny, nz;
    float dx, dy, dz;
    uint32_t px, py, pz;
    double self_trace;
    id<MTLBuffer> khat_buf;
} mag_demag_kentry;

typedef enum mag_hop_id {
    HOP_HYST = 0,
    HOP_GNEB,
    HOP_THERMAL,
    HOP_COUNT
} mag_hop_id;

#define MAG_CAL_SLOTS 16u

typedef struct mag_hetero_track {
    uint64_t key;
    uint32_t calls;
    double frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
} mag_hetero_track;

struct bm_gpu_mag {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    mag_gpu_cache *cache;
    BmMagScratchPool *pool;
    bm_mag_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    mag_hetero_track cal[HOP_COUNT][MAG_CAL_SLOTS];
    uint32_t cal_rr[HOP_COUNT];
    mag_demag_kentry demag_k[MAG_DEMAG_CACHE_SLOTS];
    uint32_t demag_rr;
};

static pthread_mutex_t g_mag_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static mag_gpu_cache *lazy_cache_build(bm_gpu_mag *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    mag_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_mag_build_lock);
    if (c->cache == NULL) {
        mag_gpu_cache *built = get_mag_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    mag_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_mag_build_lock);
    return out;
}

static mag_gpu_cache *lazy_cache_get(const bm_gpu_mag *ctx_in)
{
    return lazy_cache_build((bm_gpu_mag *)ctx_in, NULL, 0u);
}

static bm_status mag_get_demag_kernel(bm_gpu_mag *ctx,
                                      const bm_mag_demag_params *p,
                                      id<MTLBuffer> __strong *buf_out,
                                      uint32_t *px_out, uint32_t *py_out,
                                      uint32_t *pz_out, double *trace_out)
{
    pthread_mutex_lock(&ctx->cal_lock);
    for (uint32_t i = 0u; i < MAG_DEMAG_CACHE_SLOTS; i++) {
        mag_demag_kentry *e = &ctx->demag_k[i];
        if (e->khat_buf != nil && e->nx == p->nx && e->ny == p->ny &&
            e->nz == p->nz && e->dx == p->dx && e->dy == p->dy &&
            e->dz == p->dz) {
            *buf_out = e->khat_buf;
            *px_out = e->px;
            *py_out = e->py;
            *pz_out = e->pz;
            *trace_out = e->self_trace;
            pthread_mutex_unlock(&ctx->cal_lock);
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);

    uint32_t px, py, pz;
    bm_mag_demag_pad_dims(p->nx, p->ny, p->nz, &px, &py, &pz);
    uint32_t ncomp = (p->nz == 1u) ? 4u : 6u;
    uint32_t pxh =
        (p->nx == 1u && p->ny == 1u && p->nz == 1u) ? 1u : ((px >> 1u) + 1u);
    size_t kbytes = (size_t)ncomp * (size_t)pz * py * pxh * sizeof(float);
    if (kbytes < 64u) kbytes = 64u;
    id<MTLBuffer> nb = [ctx->dev newBufferWithLength:kbytes
                                             options:MTLResourceStorageModeShared];
    if (nb == nil) return BM_ERR_MEMORY;
    double trace = 1.0;
    if (p->nz == 1u && !(p->nx == 1u && p->ny == 1u && p->nz == 1u)) {
        size_t spec_n = (size_t)py * pxh;
        float *tmp_k = (float *)malloc(4u * spec_n * sizeof(float));
        if (tmp_k == NULL) return BM_ERR_MEMORY;
        bm_status st = bm_mag_build_demag_kernel_f32(
            p->nx, p->ny, p->nz, p->dx, p->dy, p->dz, tmp_k, &px, &py, &pz,
            &trace);
        if (st != BM_OK) { free(tmp_k); return st; }
        float *dst4 = (float *)nb.contents;
        for (uint32_t kx = 0u; kx < pxh; kx++) {
            for (uint32_t ky = 0u; ky < py; ky++) {
                size_t si = (size_t)ky * pxh + kx;
                size_t di = ((size_t)kx * py + ky) * 4u;
                dst4[di + 0u] = tmp_k[si];
                dst4[di + 1u] = tmp_k[spec_n + si];
                dst4[di + 2u] = tmp_k[2u * spec_n + si];
                dst4[di + 3u] = tmp_k[3u * spec_n + si];
            }
        }
        free(tmp_k);
    } else {
        bm_status st = bm_mag_build_demag_kernel_f32(
            p->nx, p->ny, p->nz, p->dx, p->dy, p->dz, (float *)nb.contents, &px,
            &py, &pz, &trace);
        if (st != BM_OK) return st;
    }

    pthread_mutex_lock(&ctx->cal_lock);
    uint32_t slot = ctx->demag_rr++ % MAG_DEMAG_CACHE_SLOTS;
    ctx->demag_k[slot].nx = p->nx;
    ctx->demag_k[slot].ny = p->ny;
    ctx->demag_k[slot].nz = p->nz;
    ctx->demag_k[slot].dx = p->dx;
    ctx->demag_k[slot].dy = p->dy;
    ctx->demag_k[slot].dz = p->dz;
    ctx->demag_k[slot].px = px;
    ctx->demag_k[slot].py = py;
    ctx->demag_k[slot].pz = pz;
    ctx->demag_k[slot].self_trace = trace;
    ctx->demag_k[slot].khat_buf = nb;
    pthread_mutex_unlock(&ctx->cal_lock);

    *buf_out = nb;
    *px_out = px;
    *py_out = py;
    *pz_out = pz;
    *trace_out = trace;
    return BM_OK;
}

static uint64_t mag_shape_key(uint32_t op, uint64_t a, uint64_t b, uint64_t c,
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

static mag_hetero_track *hetero_find_locked(bm_gpu_mag *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    mag_hetero_track *tbl = ctx->cal[op];
    for (uint32_t i = 0u; i < MAG_CAL_SLOTS; i++) {
        if (tbl[i].key == key) return &tbl[i];
    }
    for (uint32_t i = 0u; i < MAG_CAL_SLOTS; i++) {
        if (tbl[i].key == 0ull) {
            memset(&tbl[i], 0, sizeof tbl[i]);
            tbl[i].key = key;
            tbl[i].frac = init_frac;
            return &tbl[i];
        }
    }
    uint32_t idx = ctx->cal_rr[op]++ & (MAG_CAL_SLOTS - 1u);
    memset(&tbl[idx], 0, sizeof tbl[idx]);
    tbl[idx].key = key;
    tbl[idx].frac = init_frac;
    return &tbl[idx];
}

static double hetero_choose_frac(bm_gpu_mag *ctx, uint32_t op, uint64_t key,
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
    mag_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
    } else if (c == 4u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if (c == 5u) {
        if (tr->frac > 0.0 && tr->frac < 1.0 &&
            (tr->frac >= 0.35 || !cpu_strong)) {
            *is_probe_out = 2;
            f = 1.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == MAG_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if (c == 10u && tr->frac < 1.0) {
        *is_probe_out = 1;
        f = (tr->frac <= 0.0) ? init_frac : tr->frac;
    } else if (c == 11u && tr->frac > 0.0 && tr->frac < 1.0 &&
               (tr->frac >= 0.35 || !cpu_strong)) {
        *is_probe_out = 2;
        f = 1.0;
    } else if ((c & (MAG_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (tr->split_wall_ns <= 0.0) {
            f = (f <= 0.0) ? 1.0 : (cpu_strong ? 0.0 : 1.0);
        } else if (f <= 0.0) {
            f = MAG_HETERO_MIN_FRAC;
        } else if (f >= 1.0) {
            double pf = init_frac;
            if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
                pf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
            }
            if (pf < 0.85) pf = 0.85;
            if (pf > MAG_HETERO_MAX_FRAC) pf = MAG_HETERO_MAX_FRAC;
            f = pf;
        }
    } else if ((c & (MAG_HETERO_WINDOW - 1u)) == MAG_HETERO_ALONE_TICK) {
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

static void hetero_record(bm_gpu_mag *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    mag_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            if (tr->gpu_rate <= 0.0 ||
                r > tr->gpu_rate * MAG_HETERO_SNAP_RATIO ||
                tr->gpu_rate > r * MAG_HETERO_SNAP_RATIO) {
                tr->gpu_rate = r;
            } else {
                tr->gpu_rate = (1.0 - MAG_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               MAG_HETERO_RATE_ALPHA * r;
            }
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - MAG_HETERO_HYSTERESIS)) {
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
                               : (1.0 - MAG_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     MAG_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - MAG_HETERO_HYSTERESIS)) {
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
    double oh = (double)MAG_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns + 0.7 * oh;
        if (wall_ns > c_ns * 1.05 && wall_ns > eff_g) eff_g = wall_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * MAG_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * MAG_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - MAG_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           MAG_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * MAG_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * MAG_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - MAG_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           MAG_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < MAG_HETERO_MIN_FRAC) nf = MAG_HETERO_MIN_FRAC;
        if (nf > MAG_HETERO_MAX_FRAC) nf = MAG_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - MAG_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - MAG_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= MAG_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static bm_status wait_cb_spin(id<MTLCommandBuffer> cb, BmMagScratch *sc,
                              uint64_t sig, double *gpu_ns_out)
{
    uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > MAG_GPU_SPIN_TIMEOUT_NS) {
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

bm_status bm_gpu_mag_create(void *device, void *queue, bm_mag_mode mode,
                            bm_gpu_mag **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_mag_create");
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
    BmMagScratchPool *pool = [[BmMagScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory allocating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_mag *ctx = (bm_gpu_mag *)calloc(1u, sizeof(bm_gpu_mag));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating bm_gpu_mag");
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
    if (mode != BM_MAG_CPU && mode != BM_MAG_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_mag_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_mag_free(bm_gpu_mag *ctx)
{
    if (ctx == NULL) return;
    for (uint32_t i = 0u; i < MAG_DEMAG_CACHE_SLOTS; i++) {
        ctx->demag_k[i].khat_buf = nil;
    }
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    pthread_mutex_destroy(&ctx->cal_lock);
    free(ctx);
}

bm_status bm_gpu_mag_set_split(bm_gpu_mag *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static void encode_init_stat(id<MTLComputeCommandEncoder> enc,
                             mag_gpu_cache *cache, id<MTLBuffer> stat_buf)
{
    [enc setComputePipelineState:cache->pso[KP_INIT_STAT]];
    [enc setBuffer:stat_buf offset:0u atIndex:0u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void encode_reduce_stats(id<MTLComputeCommandEncoder> enc,
                                mag_gpu_cache *cache, id<MTLBuffer> arr,
                                size_t arr_off, uint32_t count,
                                id<MTLBuffer> stat_buf)
{
    MagRedP rp;
    memset(&rp, 0, sizeof rp);
    rp.count = count;
    [enc setComputePipelineState:cache->pso[KP_REDUCE_STATS]];
    [enc setBuffer:arr offset:arr_off atIndex:0u];
    [enc setBuffer:stat_buf offset:0u atIndex:1u];
    [enc setBytes:&rp length:sizeof rp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void encode_write_summary(id<MTLComputeCommandEncoder> enc,
                                 mag_gpu_cache *cache, id<MTLBuffer> stat_buf,
                                 bm_mag_buf summary, const MagSumP *sp)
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

// ---------------------------------------------------------------------------
// Internal Single-CB Encoders & Public Composable _encode APIs
// ---------------------------------------------------------------------------

static bm_status encode_llg_core(
    bm_gpu_mag *ctx, id<MTLCommandBuffer> mcb, BmMagScratch *sc,
    bm_mag_buf m_in, bm_mag_buf h_ext_in, bm_mag_buf p_spin_in,
    bm_mag_buf m_out, bm_mag_buf heff_out, bm_mag_buf energy_out,
    bm_mag_buf summary, const bm_mag_llg_params *params, int want_stats,
    int host_init_stat)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t vox = (size_t)nx * ny * nz;
    const size_t b3 = vox * 3u * sizeof(float);
    const int has_stt = (params->stt_dl != 0.0f || params->stt_fl != 0.0f);
    const int has_p = (p_spin_in.buf != NULL);

    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:b3] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:b3] ||
        ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:b3] ||
        ![sc ensurePrivSlot:PV_D device:ctx->dev bytes:b3] ||
        (has_stt && has_p &&
         ![sc ensurePrivSlot:PV_E device:ctx->dev bytes:b3])) {
        return BM_ERR_MEMORY;
    }

    const float mu0_ms = params->mu0 * params->m_s;
    const float gp = params->gamma / (1.0f + params->alpha * params->alpha);
    MagLlgP lp;
    memset(&lp, 0, sizeof lp);
    lp.nx = nx; lp.ny = ny; lp.nz = nz; lp.bc = (uint32_t)params->bc;
    lp.hx0 = params->h_ext[0]; lp.hy0 = params->h_ext[1]; lp.hz0 = params->h_ext[2];
    lp.gp = gp; lp.alpha = params->alpha;
    lp.mu0_ms = mu0_ms; lp.k_u = params->k_u;
    lp.vol_cell = (float)((double)params->dx * (double)params->dy * (double)params->dz);
    lp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (h_ext_in.buf != NULL) lp.mask |= 1u;
    if (has_p) lp.mask |= 2u;
    if (params->a_ex > 0.0f && (nx > 1u || ny > 1u || nz > 1u)) {
        lp.mask |= 4u;
        float cex = (2.0f * params->a_ex) / mu0_ms;
        lp.c_ex_x = cex / (params->dx * params->dx);
        lp.c_ex_y = cex / (params->dy * params->dy);
        lp.c_ex_z = cex / (params->dz * params->dz);
    }
    if (params->k_u != 0.0f) {
        lp.mask |= 8u;
        lp.c_ani = (2.0f * params->k_u) / mu0_ms;
        host_safe_norm3(params->u_ani[0], params->u_ani[1], params->u_ani[2],
                        &lp.ux, &lp.uy, &lp.uz);
    }
    if (has_stt) {
        lp.mask |= 16u;
        lp.stt_c_dl = gp * (params->stt_dl - params->alpha * params->stt_fl);
        lp.stt_c_fl = gp * (params->stt_fl + params->alpha * params->stt_dl);
        host_safe_norm3(params->p_spin[0], params->p_spin[1], params->p_spin[2],
                        &lp.px0, &lp.py0, &lp.pz0);
    }
    if (heff_out.buf != NULL) lp.mask |= 32u;
    if (energy_out.buf != NULL) lp.mask |= 64u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> mb_in = (__bridge id<MTLBuffer>)m_in.buf;
    id<MTLBuffer> hb_in = h_ext_in.buf ? (__bridge id<MTLBuffer>)h_ext_in.buf : dummy;
    id<MTLBuffer> pb_in = has_p ? (__bridge id<MTLBuffer>)p_spin_in.buf : dummy;
    id<MTLBuffer> mb_out = (__bridge id<MTLBuffer>)m_out.buf;
    id<MTLBuffer> p_norm_b = (has_stt && has_p) ? sc->_pv[PV_E] : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(MagStatHost));
    else encode_init_stat(enc, lazy_cache_get(ctx), stat_b);

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_LLG_INIT]];
    [enc setBuffer:mb_in offset:m_in.off atIndex:0u];
    [enc setBuffer:hb_in offset:h_ext_in.buf ? h_ext_in.off : 0u atIndex:1u];
    [enc setBuffer:pb_in offset:has_p ? p_spin_in.off : 0u atIndex:2u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
    [enc setBuffer:p_norm_b offset:0u atIndex:4u];
    [enc setBuffer:stat_b offset:0u atIndex:5u];
    [enc setBytes:&lp length:sizeof lp atIndex:6u];
    uint32_t init_tgs = div_up((uint32_t)vox, 256u);
    if (init_tgs > 512u) init_tgs = 512u;
    [enc dispatchThreadgroups:MTLSizeMake(init_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    MTLSize tg_xy = MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), 1u);
    MTLSize l_xy = MTLSizeMake(16u, 16u, 1u);
    id<MTLBuffer> cur_b = sc->_pv[PV_A];
    size_t cur_o = 0u;
    id<MTLBuffer> nxt_b = mb_out;
    size_t nxt_o = m_out.off;
    id<MTLBuffer> acc_b = sc->_pv[PV_B];
    id<MTLBuffer> s0_b = sc->_pv[PV_C];
    id<MTLBuffer> s1_b = sc->_pv[PV_D];
    const float dt = params->dt;

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_LLG_STAGE]];
    [enc setBuffer:hb_in offset:h_ext_in.buf ? h_ext_in.off : 0u atIndex:4u];
    [enc setBuffer:p_norm_b offset:0u atIndex:5u];
    [enc setBuffer:stat_b offset:0u atIndex:6u];

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        id<MTLBuffer> dst_b = (step + 1u == params->n_steps) ? mb_out : nxt_b;
        size_t dst_o = (step + 1u == params->n_steps) ? m_out.off : nxt_o;
        if (params->integrator == BM_MAG_INT_RK4) {
            // Stage 0
            lp.stage_mode = 0u; lp.dt_acc = dt * (1.0f / 6.0f); lp.dt_stage = dt * 0.5f;
            [enc setBuffer:cur_b offset:cur_o atIndex:0u];
            [enc setBuffer:cur_b offset:cur_o atIndex:1u];
            [enc setBuffer:acc_b offset:0u atIndex:2u];
            [enc setBuffer:s0_b offset:0u atIndex:3u];
            [enc setBytes:&lp length:sizeof lp atIndex:7u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
            // Stage 1
            lp.stage_mode = 1u; lp.dt_acc = dt * (1.0f / 3.0f); lp.dt_stage = dt * 0.5f;
            [enc setBuffer:s0_b offset:0u atIndex:0u];
            [enc setBuffer:s1_b offset:0u atIndex:3u];
            [enc setBytes:&lp length:sizeof lp atIndex:7u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
            // Stage 2
            lp.stage_mode = 1u; lp.dt_acc = dt * (1.0f / 3.0f); lp.dt_stage = dt;
            [enc setBuffer:s1_b offset:0u atIndex:0u];
            [enc setBuffer:s0_b offset:0u atIndex:3u];
            [enc setBytes:&lp length:sizeof lp atIndex:7u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
            // Stage 3
            lp.stage_mode = 2u; lp.dt_acc = dt * (1.0f / 6.0f); lp.dt_stage = 0.0f;
            [enc setBuffer:s0_b offset:0u atIndex:0u];
            [enc setBuffer:dst_b offset:dst_o atIndex:3u];
            [enc setBytes:&lp length:sizeof lp atIndex:7u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
        } else {
            lp.stage_mode = 0u; lp.dt_acc = dt * 0.5f; lp.dt_stage = dt;
            [enc setBuffer:cur_b offset:cur_o atIndex:0u];
            [enc setBuffer:cur_b offset:cur_o atIndex:1u];
            [enc setBuffer:acc_b offset:0u atIndex:2u];
            [enc setBuffer:s0_b offset:0u atIndex:3u];
            [enc setBytes:&lp length:sizeof lp atIndex:7u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
            lp.stage_mode = 2u; lp.dt_acc = dt * 0.5f; lp.dt_stage = 0.0f;
            [enc setBuffer:s0_b offset:0u atIndex:0u];
            [enc setBuffer:dst_b offset:dst_o atIndex:3u];
            [enc setBytes:&lp length:sizeof lp atIndex:7u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
        }
        if (step + 1u < params->n_steps) {
            id<MTLBuffer> tb = cur_b; size_t to = cur_o;
            cur_b = dst_b; cur_o = dst_o;
            nxt_b = tb; nxt_o = to;
        }
    }

    if (heff_out.buf != NULL || energy_out.buf != NULL || want_stats) {
        id<MTLBuffer> ho = heff_out.buf ? (__bridge id<MTLBuffer>)heff_out.buf : dummy;
        id<MTLBuffer> eo = energy_out.buf ? (__bridge id<MTLBuffer>)energy_out.buf : dummy;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_LLG_POST]];
        [enc setBuffer:mb_out offset:m_out.off atIndex:0u];
        [enc setBuffer:hb_in offset:h_ext_in.buf ? h_ext_in.off : 0u atIndex:1u];
        [enc setBuffer:ho offset:heff_out.buf ? heff_out.off : 0u atIndex:2u];
        [enc setBuffer:eo offset:energy_out.buf ? energy_out.off : 0u atIndex:3u];
        [enc setBuffer:stat_b offset:0u atIndex:4u];
        [enc setBytes:&lp length:sizeof lp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(init_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    if (want_stats) {
        encode_reduce_stats(enc, lazy_cache_get(ctx), mb_out, m_out.off,
                            (uint32_t)(vox * 3u), stat_b);
    }
    if (summary.buf != NULL) {
        MagSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_steps;
        sp.div_tot = 1u;
        sp.div_aux = (uint32_t)vox;
        sp.c0 = (uint32_t)vox;
        encode_write_summary(enc, lazy_cache_get(ctx), stat_b, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_demag_core(
    bm_gpu_mag *ctx, id<MTLCommandBuffer> mcb, BmMagScratch *sc,
    bm_mag_buf m_in, bm_mag_buf hd_out, bm_mag_buf energy_out,
    bm_mag_buf summary, const bm_mag_demag_params *params, int want_stats,
    int host_init_stat, double *self_trace_out)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t vox = (size_t)nx * ny * nz;
    id<MTLBuffer> khat_buf = nil;
    uint32_t px, py, pz;
    double self_trace = 1.0;
    bm_status st = mag_get_demag_kernel(ctx, params, &khat_buf, &px, &py, &pz,
                                        &self_trace);
    if (st != BM_OK) return st;
    if (self_trace_out != NULL) *self_trace_out = self_trace;

    const int is_single = (nx == 1u && ny == 1u && nz == 1u);
    const uint32_t pxh = is_single ? 1u : ((px >> 1u) + 1u);
    const size_t cbytes =
        is_single ? 64u : (3u * (size_t)nz * (size_t)py * pxh * 2u * sizeof(float));
    if (!is_single && ![sc ensurePrivSlot:PV_A device:ctx->dev bytes:cbytes]) {
        return BM_ERR_MEMORY;
    }

    MagDemagP dp;
    memset(&dp, 0, sizeof dp);
    dp.nx = nx; dp.ny = ny; dp.nz = nz;
    dp.px = px; dp.py = py; dp.pz = pz; dp.pxh = pxh;
    dp.m = is_single ? 1u : (px >> 1u);
    dp.mask = energy_out.buf != NULL ? 1u : 0u;
    dp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    dp.m_s = params->m_s;
    dp.scale_neg_ms =
        (float)(-(double)params->m_s / ((double)px * (double)py * (double)pz));
    dp.half_mu0_ms = (float)(-0.5 * (double)params->mu0 * (double)params->m_s);
    dp.vol_cell = (float)((double)params->dx * (double)params->dy * (double)params->dz);
    dp.self_trace = (float)self_trace;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> mb_in = (__bridge id<MTLBuffer>)m_in.buf;
    id<MTLBuffer> hb_out = (__bridge id<MTLBuffer>)hd_out.buf;

    if (host_init_stat) {
        memset(stat_b.contents, 0, sizeof(MagStatHost));
    } else {
        encode_init_stat(enc, lazy_cache_get(ctx), stat_b);
    }

    if (is_single) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_DEMAG_VAL]];
        [enc setBuffer:mb_in offset:m_in.off atIndex:0u];
        [enc setBuffer:khat_buf offset:0u atIndex:1u];
        [enc setBuffer:hb_out offset:hd_out.off atIndex:2u];
        [enc setBuffer:stat_b offset:0u atIndex:3u];
        [enc setBytes:&dp length:sizeof dp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        uint32_t r_tg, t_row;
        fft_row_cfg(dp.m, &r_tg, &t_row);
        dp.rows_per_tg = r_tg;
        dp.tw_c2c_off = tw_c2c_off_for(dp.m);
        dp.tw_half_off = tw_half_off_for(dp.m);
        size_t sm_row = (size_t)r_tg * dp.m * 2u * sizeof(float);
        uint32_t total_rows = nz * ny;
        MTLSize g_row = MTLSizeMake(div_up(total_rows, r_tg), 3u, 1u);
        MTLSize l_row = MTLSizeMake(r_tg * t_row, 1u, 1u);

        // Pass 1: Pruned zero-padded R2C along X
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_DEMAG_ROW_R2C]];
        [enc setBuffer:mb_in offset:m_in.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
        [enc setBuffer:lazy_cache_get(ctx)->tw_c2c_buf offset:0u atIndex:2u];
        [enc setBuffer:lazy_cache_get(ctx)->tw_half_buf offset:0u atIndex:3u];
        [enc setBuffer:stat_b offset:0u atIndex:4u];
        [enc setBytes:&dp length:sizeof dp atIndex:5u];
        [enc setThreadgroupMemoryLength:sm_row atIndex:0u];
        [enc dispatchThreadgroups:g_row threadsPerThreadgroup:l_row];

        if (pz == 1u) {
            // Pass 2 (2D): Fused Y-FFT + 4-comp Newell multiply + Y-IFFT
            dp.tw_c2c_off = tw_c2c_off_for(py);
            uint32_t t_col = py <= 128u ? 32u : (py <= 256u ? 64u : 128u);
            size_t sm_col = 3u * (size_t)py * 2u * sizeof(float);
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_DEMAG_COL_2D]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:khat_buf offset:0u atIndex:1u];
            [enc setBuffer:lazy_cache_get(ctx)->tw_c2c_buf offset:0u atIndex:2u];
            [enc setBuffer:stat_b offset:0u atIndex:3u];
            [enc setBytes:&dp length:sizeof dp atIndex:4u];
            [enc setThreadgroupMemoryLength:sm_col atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(pxh, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(t_col, 1u, 1u)];
        } else {
            // Pass 2 (3D): Pruned Y forward FFT on active z
            dp.tw_c2c_off = tw_c2c_off_for(py);
            dp.mode = 0u;
            uint32_t t_y = py <= 128u ? 64u : 128u;
            size_t sm_y = (size_t)py * 2u * sizeof(float);
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_DEMAG_COL_Y_3D]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:lazy_cache_get(ctx)->tw_c2c_buf offset:0u atIndex:1u];
            [enc setBuffer:stat_b offset:0u atIndex:2u];
            [enc setBytes:&dp length:sizeof dp atIndex:3u];
            [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(pxh, nz, 3u)
                threadsPerThreadgroup:MTLSizeMake(t_y, 1u, 1u)];

            // Pass 3 (3D): Fused Z-FFT + 6-comp Newell multiply + Z-IFFT
            uint32_t p_tg = pz <= 32u ? 8u : (pz <= 64u ? 4u : 2u);
            uint32_t t_pen = pz <= 32u ? 16u : 32u;
            dp.rows_per_tg = p_tg;
            dp.tw_c2c_off = tw_c2c_off_for(pz);
            size_t sm_z = (size_t)p_tg * 3u * pz * 2u * sizeof(float);
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_DEMAG_Z_3D]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:khat_buf offset:0u atIndex:1u];
            [enc setBuffer:lazy_cache_get(ctx)->tw_c2c_buf offset:0u atIndex:2u];
            [enc setBuffer:stat_b offset:0u atIndex:3u];
            [enc setBytes:&dp length:sizeof dp atIndex:4u];
            [enc setThreadgroupMemoryLength:sm_z atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(py * pxh, p_tg), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(p_tg * t_pen, 1u, 1u)];

            // Pass 4 (3D): Pruned Y inverse FFT on active z
            dp.tw_c2c_off = tw_c2c_off_for(py);
            dp.mode = 1u;
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_DEMAG_COL_Y_3D]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:lazy_cache_get(ctx)->tw_c2c_buf offset:0u atIndex:1u];
            [enc setBuffer:stat_b offset:0u atIndex:2u];
            [enc setBytes:&dp length:sizeof dp atIndex:3u];
            [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(pxh, nz, 3u)
                threadsPerThreadgroup:MTLSizeMake(t_y, 1u, 1u)];
        }

        // Final Pass: Pruned cropped C2R along X -> hd_out
        dp.rows_per_tg = r_tg;
        dp.tw_c2c_off = tw_c2c_off_for(dp.m);
        dp.tw_half_off = tw_half_off_for(dp.m);
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_DEMAG_ROW_C2R]];
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
        [enc setBuffer:hb_out offset:hd_out.off atIndex:1u];
        [enc setBuffer:lazy_cache_get(ctx)->tw_c2c_buf offset:0u atIndex:2u];
        [enc setBuffer:lazy_cache_get(ctx)->tw_half_buf offset:0u atIndex:3u];
        [enc setBuffer:stat_b offset:0u atIndex:4u];
        [enc setBytes:&dp length:sizeof dp atIndex:5u];
        [enc setThreadgroupMemoryLength:sm_row atIndex:0u];
        [enc dispatchThreadgroups:g_row threadsPerThreadgroup:l_row];
    }

    if (energy_out.buf != NULL || want_stats) {
        id<MTLBuffer> eo = energy_out.buf ? (__bridge id<MTLBuffer>)energy_out.buf : dummy;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_DEMAG_POST]];
        [enc setBuffer:mb_in offset:m_in.off atIndex:0u];
        [enc setBuffer:hb_out offset:hd_out.off atIndex:1u];
        [enc setBuffer:eo offset:energy_out.buf ? energy_out.off : 0u atIndex:2u];
        [enc setBuffer:stat_b offset:0u atIndex:3u];
        [enc setBytes:&dp length:sizeof dp atIndex:4u];
        uint32_t ptgs = div_up((uint32_t)vox, 256u);
        if (ptgs > 512u) ptgs = 512u;
        [enc dispatchThreadgroups:MTLSizeMake(ptgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    if (want_stats) {
        encode_reduce_stats(enc, lazy_cache_get(ctx), hb_out, hd_out.off,
                            (uint32_t)(vox * 3u), stat_b);
    }
    if (summary.buf != NULL) {
        MagSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = 1u;
        sp.div_tot = 1u;
        sp.div_aux = 1u;
        sp.c0 = (uint32_t)vox;
        sp.fixed_aux = (float)self_trace;
        sp.use_fixed_aux = 1u;
        encode_write_summary(enc, lazy_cache_get(ctx), stat_b, summary, &sp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_skyrmion_core(
    bm_gpu_mag *ctx, id<MTLCommandBuffer> mcb, BmMagScratch *sc,
    bm_mag_buf m_in, bm_mag_buf m_out, bm_mag_buf q_density_out,
    bm_mag_buf energy_out, bm_mag_buf metrics_out, bm_mag_buf summary,
    const bm_mag_skyrmion_params *params, int want_stats, int host_init_stat)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t nx = params->nx, ny = params->ny;
    const size_t n = (size_t)nx * ny;
    const size_t b3 = n * 3u * sizeof(float);
    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:b3] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:b3] ||
        ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:b3] ||
        ![sc ensurePrivSlot:PV_D device:ctx->dev bytes:b3]) {
        return BM_ERR_MEMORY;
    }

    const float mu0_ms = params->mu0 * params->m_s;
    const float a2p1 = 1.0f + params->alpha * params->alpha;
    const float gp = params->gamma / a2p1;
    MagSkyP sp;
    memset(&sp, 0, sizeof sp);
    sp.nx = nx; sp.ny = ny;
    sp.dmi_type = (uint32_t)params->dmi_type;
    sp.bc = (uint32_t)params->bc;
    sp.dx = params->dx; sp.dy = params->dy; sp.thickness = params->thickness;
    sp.hx0 = params->h_ext[0]; sp.hy0 = params->h_ext[1]; sp.hz0 = params->h_ext[2];
    sp.gp = gp; sp.alpha = params->alpha;
    sp.mu0_ms = mu0_ms; sp.k_u = params->k_u;
    sp.vol_cell = (float)((double)params->dx * (double)params->dy * (double)params->thickness);
    sp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (params->a_ex > 0.0f) {
        sp.mask |= 1u;
        float cex = (2.0f * params->a_ex) / mu0_ms;
        sp.c_ex_x = cex / (params->dx * params->dx);
        sp.c_ex_y = cex / (params->dy * params->dy);
    }
    if (params->k_u != 0.0f) { sp.mask |= 2u; sp.c_ani = (2.0f * params->k_u) / mu0_ms; }
    if (params->d_dmi != 0.0f) {
        sp.mask |= 4u;
        float cd = params->d_dmi / mu0_ms;
        sp.c_dmi_x = cd / params->dx;
        sp.c_dmi_y = cd / params->dy;
    }
    if (params->sot_dl != 0.0f || params->sot_fl != 0.0f) {
        sp.mask |= 8u;
        float jx, jy, jz;
        host_safe_norm3(params->j_dir[0], params->j_dir[1], 0.0f, &jx, &jy, &jz);
        sp.psx = -jy; sp.psy = jx;
        sp.sot_c_dl = gp * (params->sot_dl - params->alpha * params->sot_fl);
        sp.sot_c_fl = gp * (params->sot_fl + params->alpha * params->sot_dl);
    }
    if (params->u_zl[0] != 0.0f || params->u_zl[1] != 0.0f) {
        sp.mask |= 16u;
        sp.zl_ux_dx = 0.5f * (params->u_zl[0] / params->dx);
        sp.zl_uy_dy = 0.5f * (params->u_zl[1] / params->dy);
        sp.zl_c1 = (1.0f + params->alpha * params->beta_zl) / a2p1;
        sp.zl_c2 = (params->beta_zl - params->alpha) / a2p1;
    }
    if (q_density_out.buf != NULL) sp.mask |= 32u;
    if (energy_out.buf != NULL) sp.mask |= 64u;
    if (metrics_out.buf != NULL) sp.mask |= 128u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> mb_in = (__bridge id<MTLBuffer>)m_in.buf;
    id<MTLBuffer> mb_out = (__bridge id<MTLBuffer>)m_out.buf;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(MagStatHost));
    else encode_init_stat(enc, lazy_cache_get(ctx), stat_b);

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_SKY_INIT]];
    [enc setBuffer:mb_in offset:m_in.off atIndex:0u];
    [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
    [enc setBuffer:stat_b offset:0u atIndex:2u];
    [enc setBytes:&sp length:sizeof sp atIndex:3u];
    uint32_t itgs = div_up((uint32_t)n, 256u);
    if (itgs > 512u) itgs = 512u;
    [enc dispatchThreadgroups:MTLSizeMake(itgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    MTLSize tg_xy = MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), 1u);
    MTLSize l_xy = MTLSizeMake(16u, 16u, 1u);
    id<MTLBuffer> cur_b = sc->_pv[PV_A]; size_t cur_o = 0u;
    id<MTLBuffer> nxt_b = mb_out; size_t nxt_o = m_out.off;
    id<MTLBuffer> acc_b = sc->_pv[PV_B], s0_b = sc->_pv[PV_C], s1_b = sc->_pv[PV_D];
    const float dt = params->dt;

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_SKY_STAGE]];
    [enc setBuffer:stat_b offset:0u atIndex:4u];
    for (uint32_t step = 0u; step < params->n_steps; step++) {
        id<MTLBuffer> dst_b = (step + 1u == params->n_steps) ? mb_out : nxt_b;
        size_t dst_o = (step + 1u == params->n_steps) ? m_out.off : nxt_o;
        if (params->integrator == BM_MAG_INT_RK4) {
            sp.stage_mode = 0u; sp.dt_acc = dt * (1.0f / 6.0f); sp.dt_stage = dt * 0.5f;
            [enc setBuffer:cur_b offset:cur_o atIndex:0u];
            [enc setBuffer:cur_b offset:cur_o atIndex:1u];
            [enc setBuffer:acc_b offset:0u atIndex:2u];
            [enc setBuffer:s0_b offset:0u atIndex:3u];
            [enc setBytes:&sp length:sizeof sp atIndex:5u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
            sp.stage_mode = 1u; sp.dt_acc = dt * (1.0f / 3.0f); sp.dt_stage = dt * 0.5f;
            [enc setBuffer:s0_b offset:0u atIndex:0u];
            [enc setBuffer:s1_b offset:0u atIndex:3u];
            [enc setBytes:&sp length:sizeof sp atIndex:5u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
            sp.stage_mode = 1u; sp.dt_acc = dt * (1.0f / 3.0f); sp.dt_stage = dt;
            [enc setBuffer:s1_b offset:0u atIndex:0u];
            [enc setBuffer:s0_b offset:0u atIndex:3u];
            [enc setBytes:&sp length:sizeof sp atIndex:5u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
            sp.stage_mode = 2u; sp.dt_acc = dt * (1.0f / 6.0f); sp.dt_stage = 0.0f;
            [enc setBuffer:s0_b offset:0u atIndex:0u];
            [enc setBuffer:dst_b offset:dst_o atIndex:3u];
            [enc setBytes:&sp length:sizeof sp atIndex:5u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
        } else {
            sp.stage_mode = 0u; sp.dt_acc = dt * 0.5f; sp.dt_stage = dt;
            [enc setBuffer:cur_b offset:cur_o atIndex:0u];
            [enc setBuffer:cur_b offset:cur_o atIndex:1u];
            [enc setBuffer:acc_b offset:0u atIndex:2u];
            [enc setBuffer:s0_b offset:0u atIndex:3u];
            [enc setBytes:&sp length:sizeof sp atIndex:5u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
            sp.stage_mode = 2u; sp.dt_acc = dt * 0.5f; sp.dt_stage = 0.0f;
            [enc setBuffer:s0_b offset:0u atIndex:0u];
            [enc setBuffer:dst_b offset:dst_o atIndex:3u];
            [enc setBytes:&sp length:sizeof sp atIndex:5u];
            [enc dispatchThreadgroups:tg_xy threadsPerThreadgroup:l_xy];
        }
        if (step + 1u < params->n_steps) {
            id<MTLBuffer> tb = cur_b; size_t to = cur_o;
            cur_b = dst_b; cur_o = dst_o;
            nxt_b = tb; nxt_o = to;
        }
    }

    if (q_density_out.buf != NULL || energy_out.buf != NULL ||
        metrics_out.buf != NULL || want_stats) {
        id<MTLBuffer> qo = q_density_out.buf ? (__bridge id<MTLBuffer>)q_density_out.buf : dummy;
        id<MTLBuffer> eo = energy_out.buf ? (__bridge id<MTLBuffer>)energy_out.buf : dummy;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_SKY_POST]];
        [enc setBuffer:mb_out offset:m_out.off atIndex:0u];
        [enc setBuffer:qo offset:q_density_out.buf ? q_density_out.off : 0u atIndex:1u];
        [enc setBuffer:eo offset:energy_out.buf ? energy_out.off : 0u atIndex:2u];
        [enc setBuffer:stat_b offset:0u atIndex:3u];
        [enc setBytes:&sp length:sizeof sp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(itgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        if (metrics_out.buf != NULL) {
            id<MTLBuffer> mo = (__bridge id<MTLBuffer>)metrics_out.buf;
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_SKY_FIN]];
            [enc setBuffer:stat_b offset:0u atIndex:0u];
            [enc setBuffer:mo offset:metrics_out.off atIndex:1u];
            [enc setBytes:&sp length:sizeof sp atIndex:2u];
            [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        }
    }
    if (want_stats) {
        encode_reduce_stats(enc, lazy_cache_get(ctx), mb_out, m_out.off,
                            (uint32_t)(n * 3u), stat_b);
    }
    if (summary.buf != NULL) {
        MagSumP smp;
        memset(&smp, 0, sizeof smp);
        smp.iterations = params->n_steps;
        smp.div_tot = 1u; smp.div_aux = 1u;
        smp.c0 = (uint32_t)n;
        encode_write_summary(enc, lazy_cache_get(ctx), stat_b, summary, &smp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_hyst_range(
    bm_gpu_mag *ctx, id<MTLCommandBuffer> mcb, BmMagScratch *sc,
    bm_mag_buf grains_in, bm_mag_buf loop_out, bm_mag_buf metrics_out,
    bm_mag_buf theta_out, bm_mag_buf summary,
    const bm_mag_hysteresis_params *params, uint32_t g0, uint32_t g1,
    int want_stats, int host_init_stat)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grains_in.buf;
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)loop_out.buf;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)metrics_out.buf;
    id<MTLBuffer> tb = theta_out.buf ? (__bridge id<MTLBuffer>)theta_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(MagStatHost));
    else encode_init_stat(enc, lazy_cache_get(ctx), stat_b);

    MagHystP hp;
    memset(&hp, 0, sizeof hp);
    hp.n_grains = params->n_grains;
    hp.n_field_steps = params->n_field_steps;
    hp.max_iters = params->max_iters;
    hp.g0 = g0; hp.g1 = g1;
    hp.mask = theta_out.buf != NULL ? 1u : 0u;
    hp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    hp.h_max = params->h_max;
    hp.mu0 = params->mu0;
    hp.tol = params->tol;

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_HYST]];
    [enc setBuffer:gb offset:grains_in.off atIndex:0u];
    [enc setBuffer:lb offset:loop_out.off atIndex:1u];
    [enc setBuffer:mb offset:metrics_out.off atIndex:2u];
    [enc setBuffer:tb offset:theta_out.buf ? theta_out.off : 0u atIndex:3u];
    [enc setBuffer:stat_b offset:0u atIndex:4u];
    [enc setBytes:&hp length:sizeof hp atIndex:5u];
    uint32_t n_it = g1 - g0;
    uint32_t tpg = (n_it <= 2048u) ? 32u : 64u;
    uint32_t tgs = div_up(n_it, tpg);
    if (tgs > 1024u) tgs = 1024u;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];

    if (want_stats) {
        size_t item_f = 2u * (size_t)params->n_field_steps;
        encode_reduce_stats(enc, lazy_cache_get(ctx), lb,
                            loop_out.off + (size_t)g0 * item_f * sizeof(float),
                            (uint32_t)((size_t)n_it * item_f), stat_b);
    }
    if (summary.buf != NULL) {
        MagSumP smp;
        memset(&smp, 0, sizeof smp);
        smp.iterations = 2u * params->n_field_steps;
        smp.div_tot = n_it; smp.div_aux = n_it;
        smp.c0 = n_it;
        encode_write_summary(enc, lazy_cache_get(ctx), stat_b, summary, &smp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_gneb_range(
    bm_gpu_mag *ctx, id<MTLCommandBuffer> mcb, BmMagScratch *sc,
    bm_mag_buf systems_in, bm_mag_buf path_in, bm_mag_buf path_out,
    bm_mag_buf energies_out, bm_mag_buf barriers_out, bm_mag_buf tangents_out,
    bm_mag_buf summary, const bm_mag_gneb_params *params, uint32_t s0,
    uint32_t s1, int want_stats, int host_init_stat)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)systems_in.buf;
    id<MTLBuffer> pib = (__bridge id<MTLBuffer>)path_in.buf;
    id<MTLBuffer> pob = (__bridge id<MTLBuffer>)path_out.buf;
    id<MTLBuffer> eb = (__bridge id<MTLBuffer>)energies_out.buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)barriers_out.buf;
    id<MTLBuffer> tb = tangents_out.buf ? (__bridge id<MTLBuffer>)tangents_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(MagStatHost));
    else encode_init_stat(enc, lazy_cache_get(ctx), stat_b);

    MagGnebP gp;
    memset(&gp, 0, sizeof gp);
    gp.n_systems = params->n_systems;
    gp.n_images = params->n_images;
    gp.n_spins = params->n_spins;
    gp.n_iters = params->n_iters;
    gp.climbing_image = params->climbing_image;
    gp.s0 = s0; gp.s1 = s1;
    gp.mask = tangents_out.buf != NULL ? 1u : 0u;
    gp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    gp.mu0 = params->mu0; gp.spring_k = params->spring_k;
    gp.step_size = params->step_size; gp.damping = params->damping;
    gp.tol = params->tol;

    uint32_t n_it = s1 - s0;
    if (params->n_images <= 32u) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_GNEB_SG32]];
        [enc setBuffer:sb offset:systems_in.off atIndex:0u];
        [enc setBuffer:pib offset:path_in.off atIndex:1u];
        [enc setBuffer:pob offset:path_out.off atIndex:2u];
        [enc setBuffer:eb offset:energies_out.off atIndex:3u];
        [enc setBuffer:bb offset:barriers_out.off atIndex:4u];
        [enc setBuffer:tb offset:tangents_out.buf ? tangents_out.off : 0u atIndex:5u];
        [enc setBuffer:stat_b offset:0u atIndex:6u];
        [enc setBytes:&gp length:sizeof gp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n_it, 4u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_GNEB_TG64]];
        [enc setBuffer:sb offset:systems_in.off atIndex:0u];
        [enc setBuffer:pib offset:path_in.off atIndex:1u];
        [enc setBuffer:pob offset:path_out.off atIndex:2u];
        [enc setBuffer:eb offset:energies_out.off atIndex:3u];
        [enc setBuffer:bb offset:barriers_out.off atIndex:4u];
        [enc setBuffer:tb offset:tangents_out.buf ? tangents_out.off : 0u atIndex:5u];
        [enc setBuffer:stat_b offset:0u atIndex:6u];
        [enc setBytes:&gp length:sizeof gp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(n_it, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (want_stats) {
        encode_reduce_stats(
            enc, lazy_cache_get(ctx), eb,
            energies_out.off + (size_t)s0 * params->n_images * sizeof(float),
            (uint32_t)((size_t)n_it * params->n_images), stat_b);
    }
    if (summary.buf != NULL) {
        MagSumP smp;
        memset(&smp, 0, sizeof smp);
        smp.iterations = params->n_iters;
        smp.div_tot = n_it; smp.div_aux = n_it;
        smp.use_counts = 1u;
        encode_write_summary(enc, lazy_cache_get(ctx), stat_b, summary, &smp);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_thermal_range(
    bm_gpu_mag *ctx, id<MTLCommandBuffer> mcb, BmMagScratch *sc,
    bm_mag_buf m_in, bm_mag_buf spins_in, bm_mag_buf m_out, bm_mag_buf avg_out,
    bm_mag_buf summary, const bm_mag_thermal_params *params, uint32_t s0,
    uint32_t s1, int want_stats, int host_init_stat)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = lazy_cache_get(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> mib = (__bridge id<MTLBuffer>)m_in.buf;
    id<MTLBuffer> spb = spins_in.buf ? (__bridge id<MTLBuffer>)spins_in.buf : dummy;
    id<MTLBuffer> mob = (__bridge id<MTLBuffer>)m_out.buf;
    id<MTLBuffer> aob = avg_out.buf ? (__bridge id<MTLBuffer>)avg_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(MagStatHost));
    else encode_init_stat(enc, lazy_cache_get(ctx), stat_b);

    MagThermalP tp;
    memset(&tp, 0, sizeof tp);
    tp.n_spins = params->n_spins;
    tp.n_steps = params->n_steps;
    tp.k0 = (uint32_t)(params->seed & 0xFFFFFFFFu);
    tp.k1 = (uint32_t)(params->seed >> 32);
    tp.s0 = s0; tp.s1 = s1;
    tp.mask = (spins_in.buf != NULL ? 1u : 0u) | (avg_out.buf != NULL ? 2u : 0u);
    tp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    tp.dt = params->dt; tp.mu0 = params->mu0; tp.gamma = params->gamma;
    tp.k_b = params->k_b; tp.alpha = params->alpha; tp.k_u = params->k_u;
    tp.m_s = params->m_s; tp.vol = params->vol; tp.temp_k = params->temp_k;
    host_safe_norm3(params->u_ani[0], params->u_ani[1], params->u_ani[2],
                    &tp.ux, &tp.uy, &tp.uz);
    tp.hx0 = params->h_ext[0]; tp.hy0 = params->h_ext[1]; tp.hz0 = params->h_ext[2];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_THERMAL]];
    [enc setBuffer:mib offset:m_in.off atIndex:0u];
    [enc setBuffer:spb offset:spins_in.buf ? spins_in.off : 0u atIndex:1u];
    [enc setBuffer:mob offset:m_out.off atIndex:2u];
    [enc setBuffer:aob offset:avg_out.buf ? avg_out.off : 0u atIndex:3u];
    [enc setBuffer:stat_b offset:0u atIndex:4u];
    [enc setBytes:&tp length:sizeof tp atIndex:5u];
    uint32_t n_it = s1 - s0;
    uint32_t tpg = (n_it <= 2048u) ? 32u : 64u;
    uint32_t tgs = div_up(n_it, tpg);
    if (tgs > 1024u) tgs = 1024u;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];

    if (want_stats) {
        encode_reduce_stats(enc, lazy_cache_get(ctx), mob,
                            m_out.off + (size_t)s0 * 3u * sizeof(float),
                            (uint32_t)((size_t)n_it * 3u), stat_b);
    }
    if (summary.buf != NULL) {
        MagSumP smp;
        memset(&smp, 0, sizeof smp);
        smp.iterations = params->n_steps;
        smp.div_tot = n_it; smp.div_aux = n_it;
        smp.c0 = n_it;
        encode_write_summary(enc, lazy_cache_get(ctx), stat_b, summary, &smp);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Validation Helpers (Shared by _encode and Synchronous APIs)
// ---------------------------------------------------------------------------

static bm_status validate_llg_bufs(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf h_ext_in,
    bm_mag_buf p_spin_in, bm_mag_buf m_out, bm_mag_buf heff_out,
    bm_mag_buf energy_out, bm_mag_buf summary, const bm_mag_llg_params *params,
    int *any_priv_out)
{
    bm_status st = bm_mag_llg_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || m_in.buf == NULL || m_out.buf == NULL) return BM_ERR_ARG;
    const size_t vox = (size_t)params->nx * params->ny * params->nz;
    const size_t b3 = vox * 3u * sizeof(float), b1 = vox * sizeof(float);
    id<MTLBuffer> mb_in = (__bridge id<MTLBuffer>)m_in.buf;
    id<MTLBuffer> hb_in = h_ext_in.buf ? (__bridge id<MTLBuffer>)h_ext_in.buf : nil;
    id<MTLBuffer> pb_in = p_spin_in.buf ? (__bridge id<MTLBuffer>)p_spin_in.buf : nil;
    id<MTLBuffer> mb_out = (__bridge id<MTLBuffer>)m_out.buf;
    id<MTLBuffer> ho = heff_out.buf ? (__bridge id<MTLBuffer>)heff_out.buf : nil;
    id<MTLBuffer> eo = energy_out.buf ? (__bridge id<MTLBuffer>)energy_out.buf : nil;
    id<MTLBuffer> sb = summary.buf ? (__bridge id<MTLBuffer>)summary.buf : nil;

    if (!check_range(ctx->dev, mb_in, m_in.off, b3) ||
        !check_range(ctx->dev, mb_out, m_out.off, b3) ||
        (hb_in != nil && !check_range(ctx->dev, hb_in, h_ext_in.off, b3)) ||
        (pb_in != nil && !check_range(ctx->dev, pb_in, p_spin_in.off, b3)) ||
        (ho != nil && !check_range(ctx->dev, ho, heff_out.off, b3)) ||
        (eo != nil && !check_range(ctx->dev, eo, energy_out.off, b1)) ||
        (sb != nil && !check_range(ctx->dev, sb, summary.off, MAG_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const mag_mtl_range outs[4] = {
        {mb_out, m_out.off, b3}, {ho, heff_out.off, ho ? b3 : 0u},
        {eo, energy_out.off, eo ? b1 : 0u},
        {sb, summary.off, sb ? MAG_SUM_BYTES : 0u}};
    const mag_mtl_range ins[3] = {
        {mb_in, m_in.off, b3}, {hb_in, h_ext_in.off, hb_in ? b3 : 0u},
        {pb_in, p_spin_in.off, pb_in ? b3 : 0u}};
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(mb_in) || is_private_buf(hb_in) ||
                        is_private_buf(pb_in) || is_private_buf(mb_out) ||
                        is_private_buf(ho) || is_private_buf(eo) ||
                        is_private_buf(sb);
    }
    return BM_OK;
}

static bm_status validate_demag_bufs(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf hd_out, bm_mag_buf energy_out,
    bm_mag_buf summary, const bm_mag_demag_params *params, int *any_priv_out)
{
    bm_status st = bm_mag_demag_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || m_in.buf == NULL || hd_out.buf == NULL) return BM_ERR_ARG;
    const size_t vox = (size_t)params->nx * params->ny * params->nz;
    const size_t b3 = vox * 3u * sizeof(float), b1 = vox * sizeof(float);
    id<MTLBuffer> mb_in = (__bridge id<MTLBuffer>)m_in.buf;
    id<MTLBuffer> hb_out = (__bridge id<MTLBuffer>)hd_out.buf;
    id<MTLBuffer> eo = energy_out.buf ? (__bridge id<MTLBuffer>)energy_out.buf : nil;
    id<MTLBuffer> sb = summary.buf ? (__bridge id<MTLBuffer>)summary.buf : nil;

    if (!check_range(ctx->dev, mb_in, m_in.off, b3) ||
        !check_range(ctx->dev, hb_out, hd_out.off, b3) ||
        (eo != nil && !check_range(ctx->dev, eo, energy_out.off, b1)) ||
        (sb != nil && !check_range(ctx->dev, sb, summary.off, MAG_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const mag_mtl_range outs[3] = {
        {hb_out, hd_out.off, b3}, {eo, energy_out.off, eo ? b1 : 0u},
        {sb, summary.off, sb ? MAG_SUM_BYTES : 0u}};
    const mag_mtl_range ins[1] = {{mb_in, m_in.off, b3}};
    if (check_mtl_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(mb_in) || is_private_buf(hb_out) ||
                        is_private_buf(eo) || is_private_buf(sb);
    }
    return BM_OK;
}

static bm_status validate_sky_bufs(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf m_out,
    bm_mag_buf q_density_out, bm_mag_buf energy_out, bm_mag_buf metrics_out,
    bm_mag_buf summary, const bm_mag_skyrmion_params *params, int *any_priv_out)
{
    bm_status st = bm_mag_skyrmion_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || m_in.buf == NULL || m_out.buf == NULL) return BM_ERR_ARG;
    const size_t n = (size_t)params->nx * params->ny;
    const size_t b3 = n * 3u * sizeof(float), b1 = n * sizeof(float);
    const size_t bm = 4u * sizeof(float);
    id<MTLBuffer> mb_in = (__bridge id<MTLBuffer>)m_in.buf;
    id<MTLBuffer> mb_out = (__bridge id<MTLBuffer>)m_out.buf;
    id<MTLBuffer> qo = q_density_out.buf ? (__bridge id<MTLBuffer>)q_density_out.buf : nil;
    id<MTLBuffer> eo = energy_out.buf ? (__bridge id<MTLBuffer>)energy_out.buf : nil;
    id<MTLBuffer> mo = metrics_out.buf ? (__bridge id<MTLBuffer>)metrics_out.buf : nil;
    id<MTLBuffer> sb = summary.buf ? (__bridge id<MTLBuffer>)summary.buf : nil;

    if (!check_range(ctx->dev, mb_in, m_in.off, b3) ||
        !check_range(ctx->dev, mb_out, m_out.off, b3) ||
        (qo != nil && !check_range(ctx->dev, qo, q_density_out.off, b1)) ||
        (eo != nil && !check_range(ctx->dev, eo, energy_out.off, b1)) ||
        (mo != nil && !check_range(ctx->dev, mo, metrics_out.off, bm)) ||
        (sb != nil && !check_range(ctx->dev, sb, summary.off, MAG_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const mag_mtl_range outs[5] = {
        {mb_out, m_out.off, b3}, {qo, q_density_out.off, qo ? b1 : 0u},
        {eo, energy_out.off, eo ? b1 : 0u}, {mo, metrics_out.off, mo ? bm : 0u},
        {sb, summary.off, sb ? MAG_SUM_BYTES : 0u}};
    const mag_mtl_range ins[1] = {{mb_in, m_in.off, b3}};
    if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(mb_in) || is_private_buf(mb_out) ||
                        is_private_buf(qo) || is_private_buf(eo) ||
                        is_private_buf(mo) || is_private_buf(sb);
    }
    return BM_OK;
}

static bm_status validate_hyst_bufs(
    bm_gpu_mag *ctx, bm_mag_buf grains_in, bm_mag_buf loop_out,
    bm_mag_buf metrics_out, bm_mag_buf theta_out, bm_mag_buf summary,
    const bm_mag_hysteresis_params *params, int *any_priv_out)
{
    bm_status st = bm_mag_hysteresis_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || grains_in.buf == NULL || loop_out.buf == NULL ||
        metrics_out.buf == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->n_grains;
    const size_t bg = B * 4u * sizeof(float);
    const size_t bl = B * 2u * (size_t)params->n_field_steps * sizeof(float);
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grains_in.buf;
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)loop_out.buf;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)metrics_out.buf;
    id<MTLBuffer> tb = theta_out.buf ? (__bridge id<MTLBuffer>)theta_out.buf : nil;
    id<MTLBuffer> sb = summary.buf ? (__bridge id<MTLBuffer>)summary.buf : nil;

    if (!check_range(ctx->dev, gb, grains_in.off, bg) ||
        !check_range(ctx->dev, lb, loop_out.off, bl) ||
        !check_range(ctx->dev, mb, metrics_out.off, bg) ||
        (tb != nil && !check_range(ctx->dev, tb, theta_out.off, bl)) ||
        (sb != nil && !check_range(ctx->dev, sb, summary.off, MAG_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const mag_mtl_range outs[4] = {
        {lb, loop_out.off, bl}, {mb, metrics_out.off, bg},
        {tb, theta_out.off, tb ? bl : 0u},
        {sb, summary.off, sb ? MAG_SUM_BYTES : 0u}};
    const mag_mtl_range ins[1] = {{gb, grains_in.off, bg}};
    if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(gb) || is_private_buf(lb) ||
                        is_private_buf(mb) || is_private_buf(tb) ||
                        is_private_buf(sb);
    }
    return BM_OK;
}

static bm_status validate_gneb_bufs(
    bm_gpu_mag *ctx, bm_mag_buf systems_in, bm_mag_buf path_in,
    bm_mag_buf path_out, bm_mag_buf energies_out, bm_mag_buf barriers_out,
    bm_mag_buf tangents_out, bm_mag_buf summary,
    const bm_mag_gneb_params *params, int *any_priv_out)
{
    bm_status st = bm_mag_gneb_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || !systems_in.buf || !path_in.buf || !path_out.buf ||
        !energies_out.buf || !barriers_out.buf) {
        return BM_ERR_ARG;
    }
    const size_t B = params->n_systems;
    const size_t bs = B * 10u * sizeof(float);
    const size_t bp = B * params->n_images * params->n_spins * 3u * sizeof(float);
    const size_t be = B * params->n_images * sizeof(float);
    const size_t bb_sz = B * 4u * sizeof(float);
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)systems_in.buf;
    id<MTLBuffer> pib = (__bridge id<MTLBuffer>)path_in.buf;
    id<MTLBuffer> pob = (__bridge id<MTLBuffer>)path_out.buf;
    id<MTLBuffer> eb = (__bridge id<MTLBuffer>)energies_out.buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)barriers_out.buf;
    id<MTLBuffer> tb = tangents_out.buf ? (__bridge id<MTLBuffer>)tangents_out.buf : nil;
    id<MTLBuffer> smb = summary.buf ? (__bridge id<MTLBuffer>)summary.buf : nil;

    if (!check_range(ctx->dev, sb, systems_in.off, bs) ||
        !check_range(ctx->dev, pib, path_in.off, bp) ||
        !check_range(ctx->dev, pob, path_out.off, bp) ||
        !check_range(ctx->dev, eb, energies_out.off, be) ||
        !check_range(ctx->dev, bb, barriers_out.off, bb_sz) ||
        (tb != nil && !check_range(ctx->dev, tb, tangents_out.off, bp)) ||
        (smb != nil && !check_range(ctx->dev, smb, summary.off, MAG_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const mag_mtl_range outs[5] = {
        {pob, path_out.off, bp}, {eb, energies_out.off, be},
        {bb, barriers_out.off, bb_sz}, {tb, tangents_out.off, tb ? bp : 0u},
        {smb, summary.off, smb ? MAG_SUM_BYTES : 0u}};
    const mag_mtl_range ins[2] = {
        {sb, systems_in.off, bs}, {pib, path_in.off, bp}};
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(sb) || is_private_buf(pib) ||
                        is_private_buf(pob) || is_private_buf(eb) ||
                        is_private_buf(bb) || is_private_buf(tb) ||
                        is_private_buf(smb);
    }
    return BM_OK;
}

static bm_status validate_thermal_bufs(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf spins_in, bm_mag_buf m_out,
    bm_mag_buf avg_out, bm_mag_buf summary, const bm_mag_thermal_params *params,
    int *any_priv_out)
{
    bm_status st = bm_mag_thermal_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || m_in.buf == NULL || m_out.buf == NULL) return BM_ERR_ARG;
    const size_t B = params->n_spins;
    const size_t b3 = B * 3u * sizeof(float);
    const size_t b4 = B * 4u * sizeof(float);
    const size_t b8 = B * 8u * sizeof(float);
    id<MTLBuffer> mib = (__bridge id<MTLBuffer>)m_in.buf;
    id<MTLBuffer> spb = spins_in.buf ? (__bridge id<MTLBuffer>)spins_in.buf : nil;
    id<MTLBuffer> mob = (__bridge id<MTLBuffer>)m_out.buf;
    id<MTLBuffer> aob = avg_out.buf ? (__bridge id<MTLBuffer>)avg_out.buf : nil;
    id<MTLBuffer> smb = summary.buf ? (__bridge id<MTLBuffer>)summary.buf : nil;

    if (!check_range(ctx->dev, mib, m_in.off, b3) ||
        !check_range(ctx->dev, mob, m_out.off, b3) ||
        (spb != nil && !check_range(ctx->dev, spb, spins_in.off, b8)) ||
        (aob != nil && !check_range(ctx->dev, aob, avg_out.off, b4)) ||
        (smb != nil && !check_range(ctx->dev, smb, summary.off, MAG_SUM_BYTES))) {
        return BM_ERR_ARG;
    }
    const mag_mtl_range outs[3] = {
        {mob, m_out.off, b3}, {aob, avg_out.off, aob ? b4 : 0u},
        {smb, summary.off, smb ? MAG_SUM_BYTES : 0u}};
    const mag_mtl_range ins[2] = {
        {mib, m_in.off, b3}, {spb, spins_in.off, spb ? b8 : 0u}};
    if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(mib) || is_private_buf(spb) ||
                        is_private_buf(mob) || is_private_buf(aob) ||
                        is_private_buf(smb);
    }
    return BM_OK;
}

// Public composable _encode APIs

bm_status bm_gpu_mag_llg_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf m_in, bm_mag_buf h_ext_in,
    bm_mag_buf p_spin_in, bm_mag_buf m_out, bm_mag_buf heff_out,
    bm_mag_buf energy_out, bm_mag_buf summary, const bm_mag_llg_params *params)
{
    bm_status st = validate_llg_bufs(ctx, m_in, h_ext_in, p_spin_in, m_out,
                                     heff_out, energy_out, summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_llg_core(ctx, mcb, sc, m_in, h_ext_in, p_spin_in, m_out,
                             heff_out, energy_out, summary, params,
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

bm_status bm_gpu_mag_demag_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf m_in, bm_mag_buf hd_out,
    bm_mag_buf energy_out, bm_mag_buf summary,
    const bm_mag_demag_params *params)
{
    bm_status st = validate_demag_bufs(ctx, m_in, hd_out, energy_out, summary,
                                       params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_demag_core(ctx, mcb, sc, m_in, hd_out, energy_out, summary,
                               params, summary.buf != NULL ? 1 : 0, 0, NULL);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mag_skyrmion_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf m_in, bm_mag_buf m_out,
    bm_mag_buf q_density_out, bm_mag_buf energy_out, bm_mag_buf metrics_out,
    bm_mag_buf summary, const bm_mag_skyrmion_params *params)
{
    bm_status st = validate_sky_bufs(ctx, m_in, m_out, q_density_out,
                                     energy_out, metrics_out, summary, params,
                                     NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_skyrmion_core(ctx, mcb, sc, m_in, m_out, q_density_out,
                                  energy_out, metrics_out, summary, params,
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

bm_status bm_gpu_mag_hysteresis_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf grains_in, bm_mag_buf loop_out,
    bm_mag_buf metrics_out, bm_mag_buf theta_out, bm_mag_buf summary,
    const bm_mag_hysteresis_params *params)
{
    bm_status st = validate_hyst_bufs(ctx, grains_in, loop_out, metrics_out,
                                      theta_out, summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_hyst_range(ctx, mcb, sc, grains_in, loop_out, metrics_out,
                               theta_out, summary, params, 0u, params->n_grains,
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

bm_status bm_gpu_mag_gneb_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf systems_in, bm_mag_buf path_in,
    bm_mag_buf path_out, bm_mag_buf energies_out, bm_mag_buf barriers_out,
    bm_mag_buf tangents_out, bm_mag_buf summary,
    const bm_mag_gneb_params *params)
{
    bm_status st = validate_gneb_bufs(ctx, systems_in, path_in, path_out,
                                      energies_out, barriers_out, tangents_out,
                                      summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_gneb_range(ctx, mcb, sc, systems_in, path_in, path_out,
                               energies_out, barriers_out, tangents_out,
                               summary, params, 0u, params->n_systems,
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

bm_status bm_gpu_mag_thermal_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf m_in, bm_mag_buf spins_in,
    bm_mag_buf m_out, bm_mag_buf avg_out, bm_mag_buf summary,
    const bm_mag_thermal_params *params)
{
    bm_status st = validate_thermal_bufs(ctx, m_in, spins_in, m_out, avg_out,
                                         summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_thermal_range(ctx, mcb, sc, m_in, spins_in, m_out, avg_out,
                                  summary, params, 0u, params->n_spins,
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


// ---------------------------------------------------------------------------
// Public Synchronous GPU / CPU / HETERO / AUTO APIs
// ---------------------------------------------------------------------------

static bm_status check_info_finite(const bm_mag_info *info)
{
    if (!isfinite(info->total_value) || !isfinite(info->aux_value) ||
        !isfinite(info->output_rms) || !isfinite(info->output_peak) ||
        !isfinite(info->gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_gpu_mag_llg_f32(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf h_ext_in,
    bm_mag_buf p_spin_in, bm_mag_buf m_out, bm_mag_buf heff_out,
    bm_mag_buf energy_out, const bm_mag_llg_params *params, bm_mag_info *info)
{
    const bm_mag_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_llg_bufs(ctx, m_in, h_ext_in, p_spin_in, m_out,
                                     heff_out, energy_out, nil_buf, params,
                                     &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_MAG_CPU || ctx->mode == BM_MAG_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const size_t vox = (size_t)params->nx * params->ny * params->nz;
    if (ctx->mode == BM_MAG_CPU ||
        (ctx->mode == BM_MAG_AUTO && !any_priv && vox <= 256u)) {
        return bm_cpu_mag_llg_f32(
            shared_f32_ro(m_in), shared_f32_ro(h_ext_in),
            shared_f32_ro(p_spin_in), shared_f32_rw(m_out),
            shared_f32_rw(heff_out), shared_f32_rw(energy_out), params, info);
    }

    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        int want_stats = (info != NULL) ? 1 : 0;
        st = encode_llg_core(ctx, cb, sc, m_in, h_ext_in, p_spin_in, m_out,
                             heff_out, energy_out, nil_buf, params, want_stats,
                             1);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];
        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, info != NULL ? &gpu_ns : NULL);
        MagStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (wst != BM_OK) return wst;
        bm_status fst = flags_to_status(hs.status_flags);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)vox;
            info->iterations = params->n_steps;
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux / (double)vox;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, vox * 3u);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_mag_demag_f32(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf hd_out, bm_mag_buf energy_out,
    const bm_mag_demag_params *params, bm_mag_info *info)
{
    const bm_mag_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_demag_bufs(ctx, m_in, hd_out, energy_out, nil_buf,
                                       params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_MAG_CPU || ctx->mode == BM_MAG_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const size_t vox = (size_t)params->nx * params->ny * params->nz;
    if (ctx->mode == BM_MAG_CPU ||
        (ctx->mode == BM_MAG_AUTO && !any_priv && vox <= 256u)) {
        return bm_cpu_mag_demag_f32(
            shared_f32_ro(m_in), shared_f32_rw(hd_out),
            shared_f32_rw(energy_out), params, info);
    }

    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        int want_stats = (info != NULL) ? 1 : 0;
        double self_trace = 1.0;
        st = encode_demag_core(ctx, cb, sc, m_in, hd_out, energy_out, nil_buf,
                               params, want_stats, 1, &self_trace);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];
        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, info != NULL ? &gpu_ns : NULL);
        MagStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (wst != BM_OK) return wst;
        bm_status fst = flags_to_status(hs.status_flags);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)vox;
            info->iterations = 1u;
            info->total_value = (double)hs.total;
            info->aux_value = self_trace;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, vox * 3u);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_mag_skyrmion_f32(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf m_out,
    bm_mag_buf q_density_out, bm_mag_buf energy_out, bm_mag_buf metrics_out,
    const bm_mag_skyrmion_params *params, bm_mag_info *info)
{
    const bm_mag_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_sky_bufs(ctx, m_in, m_out, q_density_out,
                                     energy_out, metrics_out, nil_buf, params,
                                     &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_MAG_CPU || ctx->mode == BM_MAG_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const size_t n = (size_t)params->nx * params->ny;
    if (ctx->mode == BM_MAG_CPU ||
        (ctx->mode == BM_MAG_AUTO && !any_priv && n <= 256u)) {
        return bm_cpu_mag_skyrmion_f32(
            shared_f32_ro(m_in), shared_f32_rw(m_out),
            shared_f32_rw(q_density_out), shared_f32_rw(energy_out),
            shared_f32_rw(metrics_out), params, info);
    }

    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        int want_stats = (info != NULL) ? 1 : 0;
        st = encode_skyrmion_core(ctx, cb, sc, m_in, m_out, q_density_out,
                                  energy_out, metrics_out, nil_buf, params,
                                  want_stats, 1);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];
        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, info != NULL ? &gpu_ns : NULL);
        MagStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (wst != BM_OK) return wst;
        bm_status fst = flags_to_status(hs.status_flags);
        if (fst != BM_OK) return fst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)n;
            info->iterations = params->n_steps;
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, n * 3u);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_mag_hysteresis_f32(
    bm_gpu_mag *ctx, bm_mag_buf grains_in, bm_mag_buf loop_out,
    bm_mag_buf metrics_out, bm_mag_buf theta_out,
    const bm_mag_hysteresis_params *params, bm_mag_info *info)
{
    const bm_mag_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_hyst_bufs(ctx, grains_in, loop_out, metrics_out,
                                      theta_out, nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_MAG_CPU || ctx->mode == BM_MAG_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->n_grains;
    const size_t n2 = 2u * (size_t)params->n_field_steps;
    bm_mag_mode eff = ctx->mode;
    if (eff == BM_MAG_AUTO) {
        if (any_priv) eff = BM_MAG_GPU;
        else if (B <= 16u) eff = BM_MAG_CPU;
        else eff = BM_MAG_HETERO;
    }

    if (eff == BM_MAG_CPU) {
        return bm_cpu_mag_hysteresis_f32(
            shared_f32_ro(grains_in), shared_f32_rw(loop_out),
            shared_f32_rw(metrics_out), shared_f32_rw(theta_out), params, info);
    }

    const double init_frac = 0.90;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = B;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_MAG_HETERO) {
        key = mag_shape_key(HOP_HYST, B, params->n_field_steps,
                            params->max_iters, theta_out.buf != NULL ? 1u : 0u);
        frac = hetero_choose_frac(ctx, HOP_HYST, key, init_frac, &is_probe,
                                  &has_ov);
        if (is_probe != 0 && !has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = B;
        } else {
            const mag_out_stride outs[3] = {
                {loop_out, (uint64_t)n2 * sizeof(float)},
                {metrics_out, 4ull * sizeof(float)},
                {theta_out, theta_out.buf ? (uint64_t)n2 * sizeof(float) : 0ull},
            };
            split = choose_aligned_split_multi(B, frac, outs, 3u);
            if (split == 0u) split = (frac >= 0.5) ? B : 0u;
        }
    }

    if (split == 0u) {
        st = bm_cpu_mag_hysteresis_f32(
            shared_f32_ro(grains_in), shared_f32_rw(loop_out),
            shared_f32_rw(metrics_out), shared_f32_rw(theta_out), params, info);
        if (st == BM_OK && eff == BM_MAG_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_HYST, key, 0u, B, 0.0, w_ns, w_ns, init_frac);
        }
        return st;
    }

    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) ||
                         (eff == BM_MAG_HETERO && !has_ov && is_probe != 0);
        st = encode_hyst_range(ctx, cb, sc, grains_in, loop_out, metrics_out,
                               theta_out, nil_buf, params, 0u, split,
                               want_stats, 1);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        double c_ns = 0.0;
        if (split < B) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_mag_cpu_hysteresis_range(
                shared_f32_ro(grains_in), shared_f32_rw(loop_out),
                shared_f32_rw(metrics_out), shared_f32_rw(theta_out), params,
                split, B, want_stats ? &c_tot : NULL,
                want_stats ? &c_aux : NULL, want_stats ? &c_sc : NULL,
                want_stats ? &c_ss : NULL, want_stats ? &c_pk : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        MagStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_MAG_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_HYST, key, split, B - split, gpu_ns, c_ns,
                          w_ns, init_frac);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iterations = (uint32_t)n2;
            info->total_value = ((double)hs.total + c_tot) / (double)B;
            info->aux_value = ((double)hs.aux + c_aux) / (double)B;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, (size_t)B * n2);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_mag_gneb_f32(
    bm_gpu_mag *ctx, bm_mag_buf systems_in, bm_mag_buf path_in,
    bm_mag_buf path_out, bm_mag_buf energies_out, bm_mag_buf barriers_out,
    bm_mag_buf tangents_out, const bm_mag_gneb_params *params,
    bm_mag_info *info)
{
    const bm_mag_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_gneb_bufs(ctx, systems_in, path_in, path_out,
                                      energies_out, barriers_out, tangents_out,
                                      nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_MAG_CPU || ctx->mode == BM_MAG_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->n_systems;
    const uint32_t P = params->n_images;
    const uint32_t Ns = params->n_spins;
    bm_mag_mode eff = ctx->mode;
    if (eff == BM_MAG_AUTO) {
        if (any_priv) eff = BM_MAG_GPU;
        else if (B <= 16u) eff = BM_MAG_CPU;
        else eff = BM_MAG_HETERO;
    }

    if (eff == BM_MAG_CPU) {
        return bm_cpu_mag_gneb_f32(
            shared_f32_ro(systems_in), shared_f32_ro(path_in),
            shared_f32_rw(path_out), shared_f32_rw(energies_out),
            shared_f32_rw(barriers_out), shared_f32_rw(tangents_out), params,
            info);
    }

    const double init_frac = 0.90;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = B;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_MAG_HETERO) {
        key = mag_shape_key(HOP_GNEB, B, ((uint64_t)P << 16) | Ns,
                            params->n_iters,
                            tangents_out.buf != NULL ? 1u : 0u);
        frac = hetero_choose_frac(ctx, HOP_GNEB, key, init_frac, &is_probe,
                                  &has_ov);
        if (is_probe != 0 && !has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = B;
        } else {
            const uint64_t p_bytes = (uint64_t)P * Ns * 3ull * sizeof(float);
            const mag_out_stride outs[4] = {
                {path_out, p_bytes},
                {energies_out, (uint64_t)P * sizeof(float)},
                {barriers_out, 4ull * sizeof(float)},
                {tangents_out, tangents_out.buf ? p_bytes : 0ull},
            };
            split = choose_aligned_split_multi(B, frac, outs, 4u);
            if (split == 0u) split = (frac >= 0.5) ? B : 0u;
        }
    }

    if (split == 0u) {
        st = bm_cpu_mag_gneb_f32(
            shared_f32_ro(systems_in), shared_f32_ro(path_in),
            shared_f32_rw(path_out), shared_f32_rw(energies_out),
            shared_f32_rw(barriers_out), shared_f32_rw(tangents_out), params,
            info);
        if (st == BM_OK && eff == BM_MAG_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_GNEB, key, 0u, B, 0.0, w_ns, w_ns, init_frac);
        }
        return st;
    }

    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) ||
                         (eff == BM_MAG_HETERO && !has_ov && is_probe != 0);
        st = encode_gneb_range(ctx, cb, sc, systems_in, path_in, path_out,
                               energies_out, barriers_out, tangents_out,
                               nil_buf, params, 0u, split, want_stats, 1);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_conv = 0u;
        double c_ns = 0.0;
        if (split < B) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_mag_cpu_gneb_range(
                shared_f32_ro(systems_in), shared_f32_ro(path_in),
                shared_f32_rw(path_out), shared_f32_rw(energies_out),
                shared_f32_rw(barriers_out), shared_f32_rw(tangents_out),
                params, split, B, want_stats ? &c_tot : NULL,
                want_stats ? &c_aux : NULL, want_stats ? &c_sc : NULL,
                want_stats ? &c_ss : NULL, want_stats ? &c_pk : NULL,
                want_stats ? &c_conv : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        MagStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_MAG_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_GNEB, key, split, B - split, gpu_ns, c_ns,
                          w_ns, init_frac);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iterations = params->n_iters;
            info->counts[0] = hs.counts[0] + c_conv;
            info->total_value = ((double)hs.total + c_tot) / (double)B;
            info->aux_value = ((double)hs.aux + c_aux) / (double)B;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, (size_t)B * P);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_mag_thermal_f32(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf spins_in, bm_mag_buf m_out,
    bm_mag_buf avg_out, const bm_mag_thermal_params *params, bm_mag_info *info)
{
    const bm_mag_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_thermal_bufs(ctx, m_in, spins_in, m_out, avg_out,
                                         nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_MAG_CPU || ctx->mode == BM_MAG_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->n_spins;
    bm_mag_mode eff = ctx->mode;
    if (eff == BM_MAG_AUTO) {
        if (any_priv) eff = BM_MAG_GPU;
        else if (B <= 32u) eff = BM_MAG_CPU;
        else eff = BM_MAG_HETERO;
    }

    if (eff == BM_MAG_CPU) {
        return bm_cpu_mag_thermal_f32(
            shared_f32_ro(m_in), shared_f32_ro(spins_in), shared_f32_rw(m_out),
            shared_f32_rw(avg_out), params, info);
    }

    const double init_frac = 0.90;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = B;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_MAG_HETERO) {
        key = mag_shape_key(HOP_THERMAL, B, params->n_steps,
                            spins_in.buf != NULL ? 1u : 0u,
                            avg_out.buf != NULL ? 1u : 0u);
        frac = hetero_choose_frac(ctx, HOP_THERMAL, key, init_frac, &is_probe,
                                  &has_ov);
        if (is_probe != 0 && !has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = B;
        } else {
            const mag_out_stride outs[2] = {
                {m_out, 3ull * sizeof(float)},
                {avg_out, avg_out.buf ? 4ull * sizeof(float) : 0ull},
            };
            split = choose_aligned_split_multi(B, frac, outs, 2u);
            if (split == 0u) split = (frac >= 0.5) ? B : 0u;
        }
    }

    if (split == 0u) {
        st = bm_cpu_mag_thermal_f32(
            shared_f32_ro(m_in), shared_f32_ro(spins_in), shared_f32_rw(m_out),
            shared_f32_rw(avg_out), params, info);
        if (st == BM_OK && eff == BM_MAG_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_THERMAL, key, 0u, B, 0.0, w_ns, w_ns,
                          init_frac);
        }
        return st;
    }

    @autoreleasepool {
        BmMagScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) ||
                         (eff == BM_MAG_HETERO && !has_ov && is_probe != 0);
        st = encode_thermal_range(ctx, cb, sc, m_in, spins_in, m_out, avg_out,
                                  nil_buf, params, 0u, split, want_stats, 1);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        double c_ns = 0.0;
        if (split < B) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_mag_cpu_thermal_range(
                shared_f32_ro(m_in), shared_f32_ro(spins_in),
                shared_f32_rw(m_out), shared_f32_rw(avg_out), params, split, B,
                want_stats ? &c_tot : NULL, want_stats ? &c_aux : NULL,
                want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
                want_stats ? &c_pk : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        MagStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_MAG_HETERO && !has_ov && is_probe != 0) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, HOP_THERMAL, key, split, B - split, gpu_ns, c_ns,
                          w_ns, init_frac);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iterations = params->n_steps;
            info->total_value = ((double)hs.total + c_tot) / (double)B;
            info->aux_value = ((double)hs.aux + c_aux) / (double)B;
            info->output_rms =
                merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, (size_t)B * 3u);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}
