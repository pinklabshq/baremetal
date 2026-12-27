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

#include <baremetal/optics.h>
#include <baremetal/timing.h>

// Hidden CPU helpers from src/cpu_optics.c for unified-memory HETERO.
__attribute__((visibility("hidden"))) uint32_t
bm_optics_epie_shuffle_stride(uint32_t n_pos);

__attribute__((visibility("hidden"))) int
bm_optics_raytrace_single_f32(const bm_optics_surface *surfaces,
                              uint32_t n_surfaces, float n_init,
                              const float *ray_in, float *out7,
                              double *opl_d_out, uint32_t *status_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_optics_propagate_range_f32(const bm_optics_propagate_desc *desc,
                                  const float *u_in, const float *lambdas,
                                  float *u_out, uint32_t b_start,
                                  uint32_t b_end, double *pin_sum_out,
                                  double *pout_sum_out, double *max_abs_out,
                                  uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_optics_phase_retrieve_range_f32(
    const bm_optics_phase_retrieve_desc *desc, const float *u_init,
    const float *target_amp, const float *object_constraint, float *u_out,
    float *residuals_out, uint32_t b_start, uint32_t b_end, double *r0_sum_out,
    double *rf_sum_out, double *max_abs_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_optics_raytrace_range_f32(const bm_optics_raytrace_desc *desc,
                                 const bm_optics_surface *surfaces,
                                 const float *rays_in, float *rays_out,
                                 uint32_t *status_out, uint32_t r_start,
                                 uint32_t r_end, double ref_opl,
                                 int has_ref_opl, int validate_surfaces,
                                 uint32_t *n_valid_out, uint32_t *n_vig_out,
                                 uint32_t *n_tir_out, uint32_t *n_miss_out,
                                 double *mean_x_out, double *mean_y_out,
                                 double *m2_xy_out, double *sum_opd2_out,
                                 uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_optics_zernike_psf_range_f32(
    const bm_optics_zernike_desc *desc, const float *coeffs_in,
    const float *wavefront_in, const float *pupil_amp, float *coeffs_out,
    float *wavefront_out, float *psf_out, float *mtf_out, uint32_t b_start,
    uint32_t b_end, double *strehl_sum_out, double *rms_sum_out,
    double *psf_sum_out, uint32_t threads);

#define OPTICS_GPU_PI 3.14159265358979323846264338327950288
#define OPTICS_GPU_TWO_PI 6.28318530717958647692528676655900577
#define OPTICS_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define OPTICS_HETERO_CAL_CALLS 6u
#define OPTICS_HETERO_RATE_WEIGHT 0.25
#define OPTICS_HETERO_SNAP_RATIO 1.35
#define OPTICS_HETERO_OH_CAP_NS 250000ull
#define OPTICS_HETERO_MIN_FRAC 0.10
#define OPTICS_HETERO_MAX_FRAC 0.992
#define OPTICS_HETERO_HYSTERESIS 0.015
#define OPTICS_RED_TG 256u
#define OPTICS_TW_C2C_TOTAL 4092u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_optics_mode m)
{
    return m >= BM_OPTICS_AUTO && m <= BM_OPTICS_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || bytes > buf.length - off) return 0;
    return 1;
}

typedef struct opt_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} opt_mtl_range;

static inline int opt_mtl_overlap(opt_mtl_range a, opt_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_opt_overlaps(const opt_mtl_range *outs, size_t n_outs,
                              const opt_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (opt_mtl_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (opt_mtl_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     NSUInteger want)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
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

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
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

static inline uint32_t f32_bits(float v)
{
    uint32_t b = 0u;
    memcpy(&b, &v, sizeof b);
    return b;
}

static inline void fft_row_cfg(uint32_t nx, uint32_t *rows_per_tg,
                               uint32_t *t_per_row)
{
    if (nx <= 64u) {
        *rows_per_tg = 8u;
        *t_per_row = 16u;
    } else if (nx == 128u) {
        *rows_per_tg = 16u;
        *t_per_row = 16u;
    } else if (nx == 256u) {
        *rows_per_tg = 8u;
        *t_per_row = 16u;
    } else if (nx == 512u) {
        *rows_per_tg = 4u;
        *t_per_row = 64u;
    } else if (nx == 1024u) {
        *rows_per_tg = 2u;
        *t_per_row = 128u;
    } else {
        *rows_per_tg = 1u;
        *t_per_row = 256u;
    }
}

static inline void fft_col_cfg(uint32_t ny, uint32_t *cols_per_tg,
                               uint32_t *t_per_col)
{
    if (ny <= 128u) {
        *cols_per_tg = 8u;
        *t_per_col = 16u;
    } else if (ny == 256u) {
        *cols_per_tg = 8u;
        *t_per_col = 16u;
    } else if (ny == 512u) {
        *cols_per_tg = 4u;
        *t_per_col = 64u;
    } else if (ny == 1024u) {
        *cols_per_tg = 2u;
        *t_per_col = 128u;
    } else {
        *cols_per_tg = 1u;
        *t_per_col = 256u;
    }
}

// ---------------------------------------------------------------------------
// Host <-> MSL Parameter & Shared State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_opt_state {
    uint32_t err_flags; // bit0 = NONFINITE, bit1 = RANGE
    uint32_t n_valid;
    uint32_t n_vignetted;
    uint32_t n_tir;
    uint32_t n_missed;
    uint32_t chief_valid;
    float chief_opl_hi, chief_opl_lo;
    uint32_t epie_dmax_o_u;
    uint32_t epie_dmax_p_u;
    uint32_t zern_npup;
    float zern_sum_a_hi, zern_sum_a_lo;
    float zern_sum_a2_hi, zern_sum_a2_lo;
    float s0_hi, s0_lo;
    float s1_hi, s1_lo;
    float s2_hi, s2_lo;
    float s3_hi, s3_lo;
    float scale0, scale1;
} gpu_opt_state;

typedef struct gpu_prop_p {
    uint32_t batch, ny, nx, b_start;
    uint32_t method, flags, has_lam, tw_off;
    uint32_t k_per_tg, pass_mode, pad0, pad1;
    float dx, dy, lambda, z;
    float scale, pad2, pad3, pad4;
} gpu_prop_p;

typedef struct gpu_pr_p {
    uint32_t batch, ny, nx, b_start;
    uint32_t n_iters, iter_idx, method, flags;
    uint32_t has_con, want_res, tw_off, k_per_tg;
    uint32_t is_last, pad0;
    float beta, dx, dy, lambda, z, inv_sqrt_hw;
} gpu_pr_p;

typedef struct gpu_epie_p {
    uint32_t obj_ny, obj_nx, probe_ny, probe_nx;
    uint32_t n_pos, n_epochs, b0, b_cnt;
    uint32_t epoch, stride, do_shuffle, upd_probe;
    uint32_t tw_x_off, tw_y_off, k_per_tg, want_res;
    float alpha, beta, reg_o, reg_p;
    float eps, inv_sqrt_phw, pad0, pad1;
} gpu_epie_p;

typedef struct gpu_rt_p {
    uint32_t n_rays, n_surfaces, chief_ray_idx, r_start;
    uint32_t r_count, use_host_ref, host_has_ref, write_sum;
    float n_init, inv_lam, host_ref_opl_hi, host_ref_opl_lo;
} gpu_rt_p;

typedef struct gpu_zern_p {
    uint32_t batch, ny, nx, b_start;
    uint32_t n_modes, n_max, mode, flags;
    uint32_t has_pupil, want_wf, want_psf, want_mtf;
    uint32_t tw_x_off, tw_y_off, k_per_tg, write_sum;
    float hx, hy, inv_r, pad0;
} gpu_zern_p;

typedef struct gpu_sum_p {
    uint32_t count, batch, ny, nx;
    uint32_t write_sum, mode, has_aux, pad0;
    float scale0, scale1, scale2, scale3;
} gpu_sum_p;

typedef struct gpu_trans_p {
    uint32_t batch, h, w, pad0;
} gpu_trans_p;

typedef struct gpu_noll_tbl {
    int32_t cos_idx[11 * 6];
    int32_t sin_idx[11 * 6];
    float norm_f[BM_OPTICS_MAX_ZERNIKE];
    float k1[11 * 6];
    float k2[11 * 6];
    float k3[11 * 6];
} gpu_noll_tbl;

// ---------------------------------------------------------------------------
// MSL Part 1: 48-Bit Float-Float, Stockham FFT (16..2048), & Pillar 1 (Propagate)
// ---------------------------------------------------------------------------

static NSString *optics_msl_part1(void)
{
    static const char *s =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint OPT_RED_TG = 256u;\n"
        "constant float OPT_TWO_PI = 6.2831853071795864769f;\n"
        "constant float OPT_AMP_FLOOR = 1e-30f;\n"
        "\n"
        "struct OptState {\n"
        "    uint err_flags, n_valid, n_vignetted, n_tir;\n"
        "    uint n_missed, chief_valid;\n"
        "    float chief_opl_hi, chief_opl_lo;\n"
        "    uint epie_dmax_o_u, epie_dmax_p_u, zern_npup;\n"
        "    float zern_sum_a_hi, zern_sum_a_lo;\n"
        "    float zern_sum_a2_hi, zern_sum_a2_lo;\n"
        "    float s0_hi, s0_lo;\n"
        "    float s1_hi, s1_lo;\n"
        "    float s2_hi, s2_lo;\n"
        "    float s3_hi, s3_lo;\n"
        "    float scale0, scale1;\n"
        "};\n"
        "struct PProp {\n"
        "    uint batch, ny, nx, b_start;\n"
        "    uint method, flags, has_lam, tw_off;\n"
        "    uint k_per_tg, pass_mode, pad0, pad1;\n"
        "    float dx, dy, lambda, z;\n"
        "    float scale, pad2, pad3, pad4;\n"
        "};\n"
        "struct PPr {\n"
        "    uint batch, ny, nx, b_start;\n"
        "    uint n_iters, iter_idx, method, flags;\n"
        "    uint has_con, want_res, tw_off, k_per_tg;\n"
        "    uint is_last, pad0;\n"
        "    float beta, dx, dy, lambda, z, inv_sqrt_hw;\n"
        "};\n"
        "struct PEpie {\n"
        "    uint obj_ny, obj_nx, probe_ny, probe_nx;\n"
        "    uint n_pos, n_epochs, b0, b_cnt;\n"
        "    uint epoch, stride, do_shuffle, upd_probe;\n"
        "    uint tw_x_off, tw_y_off, k_per_tg, want_res;\n"
        "    float alpha, beta, reg_o, reg_p;\n"
        "    float eps, inv_sqrt_phw, pad0, pad1;\n"
        "};\n"
        "struct OptSurf {\n"
        "    float curvature, conic, a4, a6, a8, a10;\n"
        "    float thickness, n_after, semi_ap;\n"
        "    uint type, flags;\n"
        "    float pad0;\n"
        "};\n"
        "struct PRt {\n"
        "    uint n_rays, n_surfaces, chief_ray_idx, r_start;\n"
        "    uint r_count, use_host_ref, host_has_ref, write_sum;\n"
        "    float n_init, inv_lam, host_ref_opl_hi, host_ref_opl_lo;\n"
        "};\n"
        "struct PZern {\n"
        "    uint batch, ny, nx, b_start;\n"
        "    uint n_modes, n_max, mode, flags;\n"
        "    uint has_pupil, want_wf, want_psf, want_mtf;\n"
        "    uint tw_x_off, tw_y_off, k_per_tg, write_sum;\n"
        "    float hx, hy, inv_r, pad0;\n"
        "};\n"
        "struct PSum {\n"
        "    uint count, batch, ny, nx;\n"
        "    uint write_sum, mode, has_aux, pad0;\n"
        "    float scale0, scale1, scale2, scale3;\n"
        "};\n"
        "struct PTrans { uint batch, h, w, pad0; };\n"
        "struct NollTbl {\n"
        "    int cos_idx[66];\n"
        "    int sin_idx[66];\n"
        "    float norm_f[66];\n"
        "    float k1[66];\n"
        "    float k2[66];\n"
        "    float k3[66];\n"
        "};\n"
        "\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return float2(p, e);\n"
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
        "static inline float2 df_sub(float2 a, float2 b) {\n"
        "    return df_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 df_mul(float2 a, float2 b) {\n"
        "    float2 p = df_two_prod(a.x, b.x);\n"
        "    p.y += fma(a.x, b.y, a.y * b.x);\n"
        "    return df_two_sum(p.x, p.y);\n"
        "}\n"
        "static inline float2 df_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df_sub(a, df_mul(float2(q1, 0.0f), b));\n"
        "    float q2 = r.x / b.x;\n"
        "    return df_two_sum(q1, q2);\n"
        "}\n"
        "static inline float2 df_sqrt(float2 a) {\n"
        "    if (a.x <= 0.0f) return float2(0.0f);\n"
        "    float s = sqrt(a.x);\n"
        "    float2 r = df_sub(a, df_two_prod(s, s));\n"
        "    return df_two_sum(s, r.x / (2.0f * s));\n"
        "}\n"
        "static inline float df_to_f(float2 a) { return a.x + a.y; }\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_two_sum(float(v & 0xFFFF0000u), float(v & 0x0000FFFFu));\n"
        "}\n"
        "static inline float safe_hypot2(float a, float b) {\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float mx = max(aa, ab);\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float ra = aa / mx, rb = ab / mx;\n"
        "    return mx * sqrt(fma(ra, ra, rb * rb));\n"
        "}\n"
        "static inline float fast_hypot2(float a, float b) {\n"
        "    float s = fma(a, a, b * b);\n"
        "    if (s > 1e-30f && s < 1e30f) return sqrt(s);\n"
        "    return safe_hypot2(a, b);\n"
        "}\n"
        "static inline float safe_hypot3(float a, float b, float c) {\n"
        "    float aa = fabs(a), ab = fabs(b), ac = fabs(c);\n"
        "    float mx = max(aa, max(ab, ac));\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float ra = aa / mx, rb = ab / mx, rc = ac / mx;\n"
        "    return mx * sqrt(fma(ra, ra, fma(rb, rb, rc * rc)));\n"
        "}\n"
        "static inline float fast_hypot3(float a, float b, float c) {\n"
        "    float s = fma(a, a, fma(b, b, c * c));\n"
        "    if (s > 1e-30f && s < 1e30f) return sqrt(s);\n"
        "    return safe_hypot3(a, b, c);\n"
        "}\n"
        "static inline void mark_nf(device OptState *st) {\n"
        "    atomic_fetch_or_explicit((device atomic_uint *)&st->err_flags, 1u,\n"
        "                             memory_order_relaxed);\n"
        "}\n"
        "static inline void mark_rng(device OptState *st) {\n"
        "    atomic_fetch_or_explicit((device atomic_uint *)&st->err_flags, 2u,\n"
        "                             memory_order_relaxed);\n"
        "}\n"
        "static inline void atomic_max_nonneg_f32(device atomic_uint *dst, float val) {\n"
        "    if (!isfinite(val) || val <= 0.0f) return;\n"
        "    uint u = (val == 0.0f) ? 0u : as_type<uint>(val);\n"
        "    atomic_fetch_max_explicit(dst, u, memory_order_relaxed);\n"
        "}\n"
        "static inline uint swz16(uint i) {\n"
        "    return i ^ (((i >> 4u) ^ (i >> 8u)) & 15u) ^ ((i >> 2u) & 2u);\n"
        "}\n"
        "static inline uint col_idx(uint i, uint cl, uint K, uint N) {\n"
        "    (void)N;\n"
        "    return swz16(i) * K + cl;\n"
        "}\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_tw(float2 a, float2 w, bool inv) {\n"
        "    float wi = inv ? -w.y : w.y;\n"
        "    return float2(fma(a.x, w.x, -a.y * wi), fma(a.x, wi, a.y * w.x));\n"
        "}\n"
        "static inline float2 cexp_cycles(float2 cyc) {\n"
        "    float f = (cyc.x - rint(cyc.x)) + cyc.y;\n"
        "    f -= rint(f);\n"
        "    float cs; float sn = sincos(OPT_TWO_PI * f, cs);\n"
        "    return float2(cs, sn);\n"
        "}\n"
        "static inline float2 tg_df_sum(float2 v, uint tid, threadgroup float2 *sb) {\n"
        "    sb[tid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = OPT_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) sb[tid] = df_add(sb[tid], sb[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float2 res = sb[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return res;\n"
        "}\n"
        "static inline float tg_fmax(float v, uint tid, threadgroup float *mb) {\n"
        "    mb[tid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = OPT_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) mb[tid] = max(mb[tid], mb[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float res = mb[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return res;\n"
        "}\n"
        "static inline uint tg_u32_sum(uint v, uint tid, threadgroup uint *cb) {\n"
        "    cb[tid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = OPT_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) cb[tid] += cb[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint res = cb[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return res;\n"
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
        "    radix4(x0, x4, x8,  x12, inv);\n"
        "    radix4(x1, x5, x9,  x13, inv);\n"
        "    radix4(x2, x6, x10, x14, inv);\n"
        "    radix4(x3, x7, x11, x15, inv);\n"
        "    const float c1 = 0.9238795325112867561f;\n"
        "    const float c2 = 0.7071067811865475244f;\n"
        "    if (!inv) {\n"
        "        const float s1 = -0.3826834323650897717f;\n"
        "        x5  = cmul(x5,  float2(c1, s1));\n"
        "        x6  = float2((x6.x + x6.y) * c2, (x6.y - x6.x) * c2);\n"
        "        x7  = cmul(x7,  float2(-s1, -c1));\n"
        "        x9  = float2((x9.x + x9.y) * c2, (x9.y - x9.x) * c2);\n"
        "        x10 = float2(x10.y, -x10.x);\n"
        "        x11 = float2((x11.y - x11.x) * c2, -(x11.x + x11.y) * c2);\n"
        "        x13 = cmul(x13, float2(-s1, -c1));\n"
        "        x14 = float2((x14.y - x14.x) * c2, -(x14.x + x14.y) * c2);\n"
        "        x15 = cmul(x15, float2(-c1, -s1));\n"
        "    } else {\n"
        "        const float s1 = 0.3826834323650897717f;\n"
        "        x5  = cmul(x5,  float2(c1, s1));\n"
        "        x6  = float2((x6.x - x6.y) * c2, (x6.x + x6.y) * c2);\n"
        "        x7  = cmul(x7,  float2(s1, c1));\n"
        "        x9  = float2((x9.x - x9.y) * c2, (x9.x + x9.y) * c2);\n"
        "        x10 = float2(-x10.y, x10.x);\n"
        "        x11 = float2(-(x11.x + x11.y) * c2, (x11.x - x11.y) * c2);\n"
        "        x13 = cmul(x13, float2(s1, c1));\n"
        "        x14 = float2(-(x14.x + x14.y) * c2, (x14.x - x14.y) * c2);\n"
        "        x15 = cmul(x15, float2(-c1, -s1));\n"
        "    }\n"
        "    radix4(x0,  x1,  x2,  x3,  inv);\n"
        "    radix4(x4,  x5,  x6,  x7,  inv);\n"
        "    radix4(x8,  x9,  x10, x11, inv);\n"
        "    radix4(x12, x13, x14, x15, inv);\n"
        "    float2 t;\n"
        "    t=x1; x1=x4; x4=t;   t=x2; x2=x8; x8=t;   t=x3; x3=x12; x12=t;\n"
        "    t=x6; x6=x9; x9=t;   t=x7; x7=x13; x13=t; t=x11; x11=x14; x14=t;\n"
        "}\n"
        "static inline void stage_r4_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint stride, uint cl_off,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 2u;\n"
        "    const uint mask = N - 1u;\n"
        "    float2 v0=0, v1=0, v2=0, v3=0;\n"
        "    uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r) * stride + cl_off];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r) * stride + cl_off];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M_cur + r) * stride + cl_off];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M_cur + r) * stride + cl_off];\n"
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
        "        sm[base + swz16(ob + 0u * M_cur) * stride + cl_off] = v0;\n"
        "        sm[base + swz16(ob + 1u * M_cur) * stride + cl_off] = v1;\n"
        "        sm[base + swz16(ob + 2u * M_cur) * stride + cl_off] = v2;\n"
        "        sm[base + swz16(ob + 3u * M_cur) * stride + cl_off] = v3;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void stage_r8_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint stride, uint cl_off,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 3u;\n"
        "    const uint mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r) * stride + cl_off];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r) * stride + cl_off];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M_cur + r) * stride + cl_off];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M_cur + r) * stride + cl_off];\n"
        "        v4 = sm[base + swz16((j + 4u * S) * M_cur + r) * stride + cl_off];\n"
        "        v5 = sm[base + swz16((j + 5u * S) * M_cur + r) * stride + cl_off];\n"
        "        v6 = sm[base + swz16((j + 6u * S) * M_cur + r) * stride + cl_off];\n"
        "        v7 = sm[base + swz16((j + 7u * S) * M_cur + r) * stride + cl_off];\n"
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
        "        radix8(v0, v1, v2, v3, v4, v5, v6, v7, inv);\n"
        "        ob = j * (8u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M_cur) * stride + cl_off] = v0;\n"
        "        sm[base + swz16(ob + 1u * M_cur) * stride + cl_off] = v1;\n"
        "        sm[base + swz16(ob + 2u * M_cur) * stride + cl_off] = v2;\n"
        "        sm[base + swz16(ob + 3u * M_cur) * stride + cl_off] = v3;\n"
        "        sm[base + swz16(ob + 4u * M_cur) * stride + cl_off] = v4;\n"
        "        sm[base + swz16(ob + 5u * M_cur) * stride + cl_off] = v5;\n"
        "        sm[base + swz16(ob + 6u * M_cur) * stride + cl_off] = v6;\n"
        "        sm[base + swz16(ob + 7u * M_cur) * stride + cl_off] = v7;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void stage_r16_sm(threadgroup float2 *sm, uint base,\n"
        "                                uint stride, uint cl_off,\n"
        "                                uint N, uint M_cur, uint S, uint t,\n"
        "                                device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 4u;\n"
        "    const uint mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
        "    uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0  = sm[base + swz16((j +  0u * S) * M_cur + r) * stride + cl_off];\n"
        "        v1  = sm[base + swz16((j +  1u * S) * M_cur + r) * stride + cl_off];\n"
        "        v2  = sm[base + swz16((j +  2u * S) * M_cur + r) * stride + cl_off];\n"
        "        v3  = sm[base + swz16((j +  3u * S) * M_cur + r) * stride + cl_off];\n"
        "        v4  = sm[base + swz16((j +  4u * S) * M_cur + r) * stride + cl_off];\n"
        "        v5  = sm[base + swz16((j +  5u * S) * M_cur + r) * stride + cl_off];\n"
        "        v6  = sm[base + swz16((j +  6u * S) * M_cur + r) * stride + cl_off];\n"
        "        v7  = sm[base + swz16((j +  7u * S) * M_cur + r) * stride + cl_off];\n"
        "        v8  = sm[base + swz16((j +  8u * S) * M_cur + r) * stride + cl_off];\n"
        "        v9  = sm[base + swz16((j +  9u * S) * M_cur + r) * stride + cl_off];\n"
        "        v10 = sm[base + swz16((j + 10u * S) * M_cur + r) * stride + cl_off];\n"
        "        v11 = sm[base + swz16((j + 11u * S) * M_cur + r) * stride + cl_off];\n"
        "        v12 = sm[base + swz16((j + 12u * S) * M_cur + r) * stride + cl_off];\n"
        "        v13 = sm[base + swz16((j + 13u * S) * M_cur + r) * stride + cl_off];\n"
        "        v14 = sm[base + swz16((j + 14u * S) * M_cur + r) * stride + cl_off];\n"
        "        v15 = sm[base + swz16((j + 15u * S) * M_cur + r) * stride + cl_off];\n"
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
        "        sm[base + swz16(ob +  0u * M_cur) * stride + cl_off] = v0;\n"
        "        sm[base + swz16(ob +  1u * M_cur) * stride + cl_off] = v1;\n"
        "        sm[base + swz16(ob +  2u * M_cur) * stride + cl_off] = v2;\n"
        "        sm[base + swz16(ob +  3u * M_cur) * stride + cl_off] = v3;\n"
        "        sm[base + swz16(ob +  4u * M_cur) * stride + cl_off] = v4;\n"
        "        sm[base + swz16(ob +  5u * M_cur) * stride + cl_off] = v5;\n"
        "        sm[base + swz16(ob +  6u * M_cur) * stride + cl_off] = v6;\n"
        "        sm[base + swz16(ob +  7u * M_cur) * stride + cl_off] = v7;\n"
        "        sm[base + swz16(ob +  8u * M_cur) * stride + cl_off] = v8;\n"
        "        sm[base + swz16(ob +  9u * M_cur) * stride + cl_off] = v9;\n"
        "        sm[base + swz16(ob + 10u * M_cur) * stride + cl_off] = v10;\n"
        "        sm[base + swz16(ob + 11u * M_cur) * stride + cl_off] = v11;\n"
        "        sm[base + swz16(ob + 12u * M_cur) * stride + cl_off] = v12;\n"
        "        sm[base + swz16(ob + 13u * M_cur) * stride + cl_off] = v13;\n"
        "        sm[base + swz16(ob + 14u * M_cur) * stride + cl_off] = v14;\n"
        "        sm[base + swz16(ob + 15u * M_cur) * stride + cl_off] = v15;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void fft_c2c_sm_ex(threadgroup float2 *sm, uint base,\n"
        "                                 uint stride, uint cl_off, uint M,\n"
        "                                 uint t, device const float2 *tw, bool inv) {\n"
        "    if (M == 16u) {\n"
        "        stage_r16_sm(sm, base, stride, cl_off, 16u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 32u) {\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 32u, 1u, 4u, t, tw, inv);\n"
        "        stage_r4_sm(sm, base, stride, cl_off, 32u, 8u, 1u, t, tw, inv);\n"
        "    } else if (M == 64u) {\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 64u, 1u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 64u, 8u, 1u, t, tw, inv);\n"
        "    } else if (M == 128u) {\n"
        "        stage_r16_sm(sm, base, stride, cl_off, 128u, 1u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 128u, 16u, 1u, t, tw, inv);\n"
        "    } else if (M == 256u) {\n"
        "        stage_r16_sm(sm, base, stride, cl_off, 256u, 1u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, stride, cl_off, 256u, 16u, 1u, t, tw, inv);\n"
        "    } else if (M == 512u) {\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 512u, 1u, 64u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 512u, 8u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 512u, 64u, 1u, t, tw, inv);\n"
        "    } else if (M == 1024u) {\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 1024u, 1u, 128u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 1024u, 8u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, stride, cl_off, 1024u, 64u, 1u, t, tw, inv);\n"
        "    } else {\n"
        "        stage_r8_sm(sm, base, stride, cl_off, 2048u, 1u, 256u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, stride, cl_off, 2048u, 8u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, stride, cl_off, 2048u, 128u, 1u, t, tw, inv);\n"
        "    }\n"
        "}\n"
        "static inline void fft_c2c_sm(threadgroup float2 *sm, uint base, uint M,\n"
        "                              uint t, device const float2 *tw, bool inv) {\n"
        "    fft_c2c_sm_ex(sm, base, 1u, 0u, M, t, tw, inv);\n"
        "}\n"
        "static inline void fft_c2c_sm_col(threadgroup float2 *sm, uint cl, uint K,\n"
        "                                  uint M, uint t, device const float2 *tw, bool inv) {\n"
        "    fft_c2c_sm_ex(sm, 0u, K, cl, M, t, tw, inv);\n"
        "}\n"
        "\n"
        "kernel void opt_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                         constant uint &cnt [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt) dst[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void opt_transpose_c2c(\n"
        "    device const float2 *src [[buffer(0)]],\n"
        "    device float2 *dst [[buffer(1)]],\n"
        "    constant PTrans &P [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 ltid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float tr[16][17];\n"
        "    threadgroup float ti[16][17];\n"
        "    const uint b = tgid.z;\n"
        "    if (b >= P.batch) return;\n"
        "    const uint H = P.h, W = P.w;\n"
        "    const uint lx = ltid.x, ly = ltid.y;\n"
        "    const uint x0 = tgid.x * 16u, y0 = tgid.y * 16u;\n"
        "    const uint x = x0 + lx, y = y0 + ly;\n"
        "    const ulong slice = ulong(H) * ulong(W);\n"
        "    if (x < W && y < H) {\n"
        "        float2 v = src[ulong(b) * slice + ulong(y) * W + x];\n"
        "        tr[ly][lx] = v.x; ti[ly][lx] = v.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint ox = y0 + lx, oy = x0 + ly;\n"
        "    if (ox < H && oy < W) {\n"
        "        dst[ulong(b) * slice + ulong(oy) * H + ox] = float2(tr[lx][ly], ti[lx][ly]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Pillar 1: Scalar Diffraction Propagator (ASM, Fresnel TF, Fresnel Single) ---\n"
        "static inline float prop_carrier_frac(float z, float lam) {\n"
        "    float q = z / lam;\n"
        "    float rem = fma(-q, lam, z);\n"
        "    float f = (q - rint(q)) + rem / lam;\n"
        "    return f - rint(f);\n"
        "}\n"
        "static inline float2 prop_carrier(float z, float lam) {\n"
        "    float f = prop_carrier_frac(z, lam);\n"
        "    float cs; float sn = sincos(OPT_TWO_PI * f, cs);\n"
        "    return float2(cs, sn);\n"
        "}\n"
        "static inline float2 prop_chirp_1d(uint i, uint n, float d, float2 inv_2lz, bool checker) {\n"
        "    float x = (float(i) - 0.5f * float(n)) * d;\n"
        "    float2 cyc = df_mul(df_two_prod(x, x), inv_2lz);\n"
        "    float2 ph = cexp_cycles(cyc);\n"
        "    if (checker && ((i & 1u) != 0u)) ph = -ph;\n"
        "    return ph;\n"
        "}\n"
        "\n"
        "// pass_mode: 0 = read u_in (+ input chirp for FRESNEL_SINGLE) -> row FFT -> F\n"
        "//            1 = read F -> row IFFT (* inv_hw) -> u_out (ASM & FRESNEL_TF)\n"
        "kernel void opt_prop_row(\n"
        "    device const packed_float2 *u_in [[buffer(0)]],\n"
        "    device packed_float2 *u_out [[buffer(1)]],\n"
        "    device float2 *F [[buffer(2)]],\n"
        "    device const float *lambdas [[buffer(3)]],\n"
        "    device const float2 *tw_all [[buffer(4)]],\n"
        "    device OptState *st [[buffer(5)]],\n"
        "    constant PProp &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x, R = P.k_per_tg, t_row = T / R;\n"
        "    const uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    const uint y = tgid.x * R + rl, b = tgid.y;\n"
        "    const uint nx = P.nx, ny = P.ny;\n"
        "    const uint base = rl * nx;\n"
        "    const bool act = (y < ny && b < P.batch);\n"
        "    const ulong row_f = (ulong(b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    const ulong row_ext = (ulong(P.b_start + b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    device const float2 *tw = tw_all + P.tw_off;\n"
        "    bool bad_nf = false, bad_rng = false;\n"
        "    float lam = P.lambda;\n"
        "    if (act && P.has_lam != 0u) {\n"
        "        lam = lambdas[P.b_start + b];\n"
        "        if (!isfinite(lam)) bad_nf = true;\n"
        "        else if (lam <= 0.0f) bad_rng = true;\n"
        "        else {\n"
        "            float il = 1.0f / lam;\n"
        "            if (!isfinite(il) || !isfinite(il * il)) bad_rng = true;\n"
        "            if (P.method == 2u) {\n"
        "                float lz = lam * P.z;\n"
        "                float dxp = fabs(lz) / (float(nx) * P.dx);\n"
        "                float dyp = fabs(lz) / (float(ny) * P.dy);\n"
        "                if (!isfinite(lz) || lz == 0.0f || !isfinite(1.0f / lz) ||\n"
        "                    !isfinite(dxp) || dxp <= 0.0f || !isfinite(dyp) || dyp <= 0.0f ||\n"
        "                    !isfinite((P.dx * P.dy) / lz)) bad_rng = true;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (P.pass_mode == 0u) {\n"
        "        bool inv_fft = (P.method == 2u && P.z < 0.0f);\n"
        "        if (act) {\n"
        "            float2 inv_2lz = float2(0.0f), cy = float2(1.0f, 0.0f);\n"
        "            if (P.method == 2u && !bad_nf && !bad_rng) {\n"
        "                inv_2lz = df_div(float2(0.5f, 0.0f), df_two_prod(lam, P.z));\n"
        "                cy = prop_chirp_1d(y, ny, P.dy, inv_2lz, true);\n"
        "            }\n"
        "            for (uint x = t; x < nx; x += t_row) {\n"
        "                float2 v = float2(u_in[row_ext + x]);\n"
        "                if (!isfinite(v.x) || !isfinite(v.y)) bad_nf = true;\n"
        "                if (P.method == 2u && !bad_nf && !bad_rng) {\n"
        "                    float2 cx = prop_chirp_1d(x, nx, P.dx, inv_2lz, true);\n"
        "                    v = cmul(v, cmul(cx, cy));\n"
        "                }\n"
        "                sm[base + swz16(x)] = (bad_nf || bad_rng) ? float2(0.0f) : v;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "        }\n"
        "        if (bad_nf) mark_nf(st);\n"
        "        if (bad_rng) mark_rng(st);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm, base, nx, t, tw, inv_fft);\n"
        "        if (act) {\n"
        "            for (uint x = t; x < nx; x += t_row) F[row_f + x] = sm[base + swz16(x)];\n"
        "        }\n"
        "    } else {\n"
        "        if (st->err_flags != 0u) return;\n"
        "        if (act) {\n"
        "            for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = F[row_f + x];\n"
        "        } else {\n"
        "            for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm, base, nx, t, tw, true);\n"
        "        if (act) {\n"
        "            const float sc = P.scale;\n"
        "            for (uint x = t; x < nx; x += t_row) {\n"
        "                float2 v = sm[base + swz16(x)] * sc;\n"
        "                if (!isfinite(v.x) || !isfinite(v.y)) bad_nf = true;\n"
        "                u_out[row_ext + x] = packed_float2(v);\n"
        "            }\n"
        "        }\n"
        "        if (bad_nf) mark_nf(st);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused column FFT -> ASM or Fresnel TF transfer -> column IFFT\n"
        "// pass_mode: 0 = strided K-col in-place on F, 1 = contiguous transposed rows in F\n"
        "kernel void opt_prop_col_fused(\n"
        "    device float2 *F [[buffer(0)]],\n"
        "    device const float *lambdas [[buffer(1)]],\n"
        "    device const float2 *tw_all [[buffer(2)]],\n"
        "    device OptState *st [[buffer(3)]],\n"
        "    constant PProp &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x, K = P.k_per_tg, t_col = T / K;\n"
        "    const uint cl = (P.pass_mode == 0u) ? (tid & (K - 1u)) : (tid / t_col);\n"
        "    const uint t  = (P.pass_mode == 0u) ? (tid / K)        : (tid & (t_col - 1u));\n"
        "    const uint col = tgid.x * K + cl, b = tgid.y;\n"
        "    const uint ny = P.ny, nx = P.nx;\n"
        "    const bool act = (b < P.batch && col < nx);\n"
        "    device float2 *Fb = F + ulong(b) * ulong(ny) * ulong(nx);\n"
        "    device const float2 *tw = tw_all + P.tw_off;\n"
        "    if (act) {\n"
        "        if (P.pass_mode == 0u) {\n"
        "            for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = Fb[ulong(y) * nx + col];\n"
        "        } else {\n"
        "            device float2 *row = Fb + ulong(col) * ulong(ny);\n"
        "            for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = row[y];\n"
        "        }\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm_col(sm, cl, K, ny, t, tw, false);\n"
        "    if (act && st->err_flags == 0u) {\n"
        "        float lam = (P.has_lam != 0u) ? lambdas[P.b_start + b] : P.lambda;\n"
        "        float phi0_f = prop_carrier_frac(P.z, lam);\n"
        "        float dfx = 1.0f / (float(nx) * P.dx);\n"
        "        float dfy = 1.0f / (float(ny) * P.dy);\n"
        "        float fmax2 = 0.25f * (1.0f / (P.dx * P.dx) + 1.0f / (P.dy * P.dy));\n"
        "        int ps = (col < (nx >> 1u)) ? int(col) : (int(col) - int(nx));\n"
        "        float fx = float(ps) * dfx;\n"
        "        float fx2 = fx * fx;\n"
        "        bool fast_ph = isfinite(fmax2) && (fmax2 < 1e30f) && (fabs(lam * P.z) * fmax2 < 256.0f);\n"
        "        if (P.method == 1u) {\n"
        "            if (fast_ph) {\n"
        "                float nh_lz = -0.5f * lam * P.z;\n"
        "                for (uint q = t; q < ny; q += t_col) {\n"
        "                    int qs = (q < (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "                    float fy = float(qs) * dfy;\n"
        "                    float cyc = nh_lz * fma(fy, fy, fx2);\n"
        "                    float ang = phi0_f + (cyc - rint(cyc));\n"
        "                    float cs; float sn = sincos(OPT_TWO_PI * ang, cs);\n"
        "                    uint ci = col_idx(q, cl, K, ny);\n"
        "                    sm[ci] = cmul(sm[ci], float2(cs, sn));\n"
        "                }\n"
        "            } else {\n"
        "                float2 ph0 = prop_carrier(P.z, lam);\n"
        "                float2 fx2_df = df_two_prod(fx, fx);\n"
        "                float2 lz_df = df_two_prod(lam, P.z);\n"
        "                float2 neg_half_lz = float2(-0.5f * lz_df.x, -0.5f * lz_df.y);\n"
        "                for (uint q = t; q < ny; q += t_col) {\n"
        "                    int qs = (q < (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "                    float fy = float(qs) * dfy;\n"
        "                    float2 f2 = df_add(fx2_df, df_two_prod(fy, fy));\n"
        "                    float2 h = cmul(ph0, cexp_cycles(df_mul(neg_half_lz, f2)));\n"
        "                    uint ci = col_idx(q, cl, K, ny);\n"
        "                    sm[ci] = cmul(sm[ci], h);\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            // Band-limited ASM (Matsushima-Shimobaba)\n"
        "            float inv_lam = 1.0f / lam;\n"
        "            float inv_lam2 = inv_lam * inv_lam;\n"
        "            bool use_bl = (P.flags & 1u) == 0u;\n"
        "            float dfx_z = dfx * P.z;\n"
        "            float dfy_z = dfy * P.z;\n"
        "            float fx_lim2 = use_bl ? (inv_lam2 / fma(4.0f * dfx_z, dfx_z, 1.0f)) : inv_lam2;\n"
        "            float fy_lim2 = use_bl ? (inv_lam2 / fma(4.0f * dfy_z, dfy_z, 1.0f)) : inv_lam2;\n"
        "            bool fx_ok = (fx2 <= fx_lim2);\n"
        "            if (fast_ph) {\n"
        "                float lz = lam * P.z;\n"
        "                float lam2 = lam * lam;\n"
        "                for (uint q = t; q < ny; q += t_col) {\n"
        "                    int qs = (q < (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "                    float fy = float(qs) * dfy;\n"
        "                    float fy2 = fy * fy;\n"
        "                    float f2s = fx2 + fy2;\n"
        "                    uint ci = col_idx(q, cl, K, ny);\n"
        "                    if (!fx_ok || fy2 > fy_lim2 || f2s > inv_lam2) {\n"
        "                        sm[ci] = float2(0.0f);\n"
        "                    } else {\n"
        "                        float s = sqrt(max(fma(-lam2, f2s, 1.0f), 0.0f));\n"
        "                        float cyc = (lz * f2s) / (1.0f + s);\n"
        "                        float ang = phi0_f - (cyc - rint(cyc));\n"
        "                        float cs; float sn = sincos(OPT_TWO_PI * ang, cs);\n"
        "                        sm[ci] = cmul(sm[ci], float2(cs, sn));\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                float2 ph0 = prop_carrier(P.z, lam);\n"
        "                float2 fx2_df = df_two_prod(fx, fx);\n"
        "                float2 lz_df = df_two_prod(lam, P.z);\n"
        "                float2 lam2_df = df_two_prod(lam, lam);\n"
        "                for (uint q = t; q < ny; q += t_col) {\n"
        "                    int qs = (q < (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "                    float fy = float(qs) * dfy;\n"
        "                    float fy2 = fy * fy;\n"
        "                    float f2s = fx2 + fy2;\n"
        "                    uint ci = col_idx(q, cl, K, ny);\n"
        "                    if (!fx_ok || fy2 > fy_lim2 || f2s > inv_lam2) {\n"
        "                        sm[ci] = float2(0.0f);\n"
        "                    } else {\n"
        "                        float2 f2 = df_add(fx2_df, df_two_prod(fy, fy));\n"
        "                        float2 u = df_mul(lam2_df, f2);\n"
        "                        float2 one_m_u = df_sub(float2(1.0f, 0.0f), u);\n"
        "                        if (one_m_u.x < 0.0f) one_m_u = float2(0.0f);\n"
        "                        float2 den = df_add_f(df_sqrt(one_m_u), 1.0f);\n"
        "                        float2 cyc = df_div(df_mul(lz_df, f2), den);\n"
        "                        float2 h = cmul(ph0, cexp_cycles(float2(-cyc.x, -cyc.y)));\n"
        "                        sm[ci] = cmul(sm[ci], h);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm_col(sm, cl, K, ny, t, tw, true);\n"
        "    if (act) {\n"
        "        if (P.pass_mode == 0u) {\n"
        "            for (uint y = t; y < ny; y += t_col) Fb[ulong(y) * nx + col] = sm[col_idx(y, cl, K, ny)];\n"
        "        } else {\n"
        "            device float2 *row = Fb + ulong(col) * ulong(ny);\n"
        "            for (uint y = t; y < ny; y += t_col) row[y] = sm[col_idx(y, cl, K, ny)];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-FFT Fresnel column pass + output chirp + global prefactor -> u_out\n"
        "kernel void opt_prop_col_fresnel_single(\n"
        "    device const float2 *F [[buffer(0)]],\n"
        "    device packed_float2 *u_out [[buffer(1)]],\n"
        "    device const float *lambdas [[buffer(2)]],\n"
        "    device const float2 *tw_all [[buffer(3)]],\n"
        "    device OptState *st [[buffer(4)]],\n"
        "    constant PProp &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x, K = P.k_per_tg, t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u), t = tid / K;\n"
        "    const uint col = tgid.x * K + cl, b = tgid.y;\n"
        "    const uint ny = P.ny, nx = P.nx;\n"
        "    const bool act = (b < P.batch && col < nx);\n"
        "    const ulong slice = ulong(ny) * ulong(nx);\n"
        "    device const float2 *Fb = F + ulong(b) * slice;\n"
        "    device packed_float2 *Ob = u_out + ulong(P.b_start + b) * slice;\n"
        "    device const float2 *tw = tw_all + P.tw_off;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = Fb[ulong(y) * nx + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm_col(sm, cl, K, ny, t, tw, P.z < 0.0f);\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        if (st->err_flags == 0u) {\n"
        "            float lam = (P.has_lam != 0u) ? lambdas[P.b_start + b] : P.lambda;\n"
        "            float2 ph0 = prop_carrier(P.z, lam);\n"
        "            float lz = lam * P.z;\n"
        "            float dxp = fabs(lz) / (float(nx) * P.dx);\n"
        "            float dyp = fabs(lz) / (float(ny) * P.dy);\n"
        "            float2 inv_2lz = df_div(float2(0.5f, 0.0f), df_two_prod(lam, P.z));\n"
        "            float pf_sc = (P.dx * P.dy) / lz;\n"
        "            float2 pref = float2(pf_sc * ph0.y, -pf_sc * ph0.x);\n"
        "            float2 cx = cmul(prop_chirp_1d(col, nx, dxp, inv_2lz, true), pref);\n"
        "            for (uint q = t; q < ny; q += t_col) {\n"
        "                float2 cy = prop_chirp_1d(q, ny, dyp, inv_2lz, true);\n"
        "                float2 v = cmul(sm[col_idx(q, cl, K, ny)], cmul(cx, cy));\n"
        "                if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "                Ob[ulong(q) * nx + col] = packed_float2(v);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint q = t; q < ny; q += t_col) Ob[ulong(q) * nx + col] = packed_float2(0.0f, 0.0f);\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// Overflow-proof max-scaled propagation summary (power_in, power_out, max_abs, status)\n"
        "kernel void opt_prop_summary(\n"
        "    device const packed_float2 *u_in [[buffer(0)]],\n"
        "    device const packed_float2 *u_out [[buffer(1)]],\n"
        "    device const float *lambdas [[buffer(2)]],\n"
        "    device OptState *st [[buffer(3)]],\n"
        "    device float *sum_out [[buffer(4)]],\n"
        "    constant PProp &P [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sbuf[OPT_RED_TG];\n"
        "    threadgroup float mbuf[OPT_RED_TG];\n"
        "    const uint hw = P.ny * P.nx;\n"
        "    const uint tot = P.batch * hw;\n"
        "    const ulong base_elem = ulong(P.b_start) * ulong(hw);\n"
        "    float mx_i = 0.0f, mx_o = 0.0f;\n"
        "    bool bad = false;\n"
        "    const bool ok = (st->err_flags == 0u);\n"
        "    if (ok) {\n"
        "        for (uint i = tid; i < tot; i += OPT_RED_TG) {\n"
        "            float2 vi = float2(u_in[base_elem + i]);\n"
        "            float2 vo = float2(u_out[base_elem + i]);\n"
        "            if (!isfinite(vi.x) || !isfinite(vi.y) || !isfinite(vo.x) || !isfinite(vo.y)) bad = true;\n"
        "            else {\n"
        "                mx_i = max(mx_i, safe_hypot2(vi.x, vi.y));\n"
        "                mx_o = max(mx_o, safe_hypot2(vo.x, vo.y));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    float gm_i = tg_fmax(mx_i, tid, mbuf);\n"
        "    float gm_o = tg_fmax(mx_o, tid, mbuf);\n"
        "    float inv_i = (gm_i > 1e15f) ? (1.0f / gm_i) : 1.0f;\n"
        "    float inv_o = (gm_o > 1e15f) ? (1.0f / gm_o) : 1.0f;\n"
        "    float2 pi_s = float2(0.0f), po_s = float2(0.0f);\n"
        "    const float darea = P.dx * P.dy;\n"
        "    if (ok) {\n"
        "        for (uint i = tid; i < tot; i += OPT_RED_TG) {\n"
        "            float2 vi = float2(u_in[base_elem + i]);\n"
        "            float2 vo = float2(u_out[base_elem + i]);\n"
        "            if (isfinite(vi.x) && isfinite(vi.y)) {\n"
        "                float2 s = vi * inv_i;\n"
        "                pi_s = df_add_f(pi_s, fma(s.x, s.x, s.y * s.y));\n"
        "            }\n"
        "            if (isfinite(vo.x) && isfinite(vo.y)) {\n"
        "                float2 s = vo * inv_o;\n"
        "                float w = 1.0f;\n"
        "                if (P.method == 2u) {\n"
        "                    uint b = i / hw;\n"
        "                    float lam = (P.has_lam != 0u) ? lambdas[P.b_start + b] : P.lambda;\n"
        "                    float lz = lam * P.z;\n"
        "                    float darea_o = (lz * lz) / (float(hw) * darea);\n"
        "                    w = darea_o / darea;\n"
        "                }\n"
        "                po_s = df_add_f(po_s, w * fma(s.x, s.x, s.y * s.y));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float2 tpi = tg_df_sum(pi_s, tid, sbuf);\n"
        "    float2 tpo = tg_df_sum(po_s, tid, sbuf);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        st->s0_hi = tpi.x; st->s0_lo = tpi.y;\n"
        "        st->s1_hi = tpo.x; st->s1_lo = tpo.y;\n"
        "        st->s2_hi = gm_o;  st->s2_lo = 0.0f;\n"
        "        st->scale0 = (gm_i > 1e15f) ? gm_i : 1.0f;\n"
        "        st->scale1 = (gm_o > 1e15f) ? gm_o : 1.0f;\n"
        "        if (P.pad0 != 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "            float pin = ((df_to_f(tpi) / float(P.batch)) * (st->scale0 * P.dx)) * (st->scale0 * P.dy);\n"
        "            float pout = ((df_to_f(tpo) / float(P.batch)) * (st->scale1 * P.dx)) * (st->scale1 * P.dy);\n"
        "            sum_out[0] = pin; sum_out[1] = pout; sum_out[2] = gm_o; sum_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillars 2 (Phase Retrieval), 3 (ePIE), 4 (Raytrace), 5 (Zernike)
// ---------------------------------------------------------------------------

static NSString *optics_msl_part2(void)
{
    static const char *s =
        "\n"
        "// --- Pillar 2: Holographic Phase Retrieval (GS / HIO / Wirtinger-Flow) ---\n"
        "kernel void opt_pr_row_init(\n"
        "    device const packed_float2 *u_init [[buffer(0)]],\n"
        "    device const float *target_amp [[buffer(1)]],\n"
        "    device const float *obj_con [[buffer(2)]],\n"
        "    device float2 *F [[buffer(3)]],\n"
        "    device float2 *u_prev [[buffer(4)]],\n"
        "    device const float2 *tw_all [[buffer(5)]],\n"
        "    device OptState *st [[buffer(6)]],\n"
        "    constant PPr &P [[buffer(7)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x, R = P.k_per_tg, t_row = T / R;\n"
        "    const uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    const uint y = tgid.x * R + rl, b = tgid.y;\n"
        "    const uint nx = P.nx, ny = P.ny;\n"
        "    const uint base = rl * nx;\n"
        "    const bool act = (y < ny && b < P.batch);\n"
        "    const ulong row_f = (ulong(b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    const ulong row_ext = (ulong(P.b_start + b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    device const float2 *tw = tw_all + P.tw_off;\n"
        "    bool bad_nf = false, bad_rng = false;\n"
        "    if (act) {\n"
        "        for (uint x = t; x < nx; x += t_row) {\n"
        "            float2 v = float2(u_init[row_ext + x]);\n"
        "            float m = target_amp[row_ext + x];\n"
        "            float oc = (P.has_con != 0u) ? obj_con[row_ext + x] : 1.0f;\n"
        "            if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(m) || !isfinite(oc)) bad_nf = true;\n"
        "            if (m < 0.0f || (P.has_con != 0u && oc < 0.0f)) bad_rng = true;\n"
        "            if (P.method == 0u) {\n"
        "                float amp = fast_hypot2(v.x, v.y);\n"
        "                v = (amp > OPT_AMP_FLOOR) ? (v * (oc / amp)) : float2(oc, 0.0f);\n"
        "            } else {\n"
        "                u_prev[row_f + x] = v;\n"
        "            }\n"
        "            sm[base + swz16(x)] = (bad_nf || bad_rng) ? float2(0.0f) : v;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "    }\n"
        "    if (bad_nf) mark_nf(st);\n"
        "    if (bad_rng) mark_rng(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, nx, t, tw, false);\n"
        "    if (act) {\n"
        "        for (uint x = t; x < nx; x += t_row) F[row_f + x] = sm[base + swz16(x)];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_pr_col_fourier(\n"
        "    device float2 *F [[buffer(0)]],\n"
        "    device const float *target_amp [[buffer(1)]],\n"
        "    device float *res_part [[buffer(2)]],\n"
        "    device const float2 *tw_all [[buffer(3)]],\n"
        "    device OptState *st [[buffer(4)]],\n"
        "    constant PPr &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x, K = P.k_per_tg, t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u), t = tid / K;\n"
        "    const uint col = tgid.x * K + cl, b = tgid.y;\n"
        "    const uint ny = P.ny, nx = P.nx;\n"
        "    const bool act = (b < P.batch && col < nx);\n"
        "    const ulong slice = ulong(ny) * ulong(nx);\n"
        "    device float2 *Fb = F + ulong(b) * slice;\n"
        "    device const float *Mb = target_amp + ulong(P.b_start + b) * slice;\n"
        "    device const float2 *tw = tw_all + P.tw_off;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = Fb[ulong(y) * nx + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm_col(sm, cl, K, ny, t, tw, false);\n"
        "    const bool use_fresnel = (P.flags & 2u) != 0u;\n"
        "    float2 rsq = float2(0.0f);\n"
        "    if (act && st->err_flags == 0u) {\n"
        "        float dfx = use_fresnel ? (1.0f / (float(nx) * P.dx)) : 0.0f;\n"
        "        float dfy = use_fresnel ? (1.0f / (float(ny) * P.dy)) : 0.0f;\n"
        "        int ps = (col < (nx >> 1u)) ? int(col) : (int(col) - int(nx));\n"
        "        float fx = float(ps) * dfx;\n"
        "        float2 fx2_df = df_two_prod(fx, fx);\n"
        "        float2 lz_df = df_two_prod(P.lambda, P.z);\n"
        "        float2 nh_lz = float2(-0.5f * lz_df.x, -0.5f * lz_df.y);\n"
        "        const float inv_s = P.inv_sqrt_hw;\n"
        "        for (uint q = t; q < ny; q += t_col) {\n"
        "            uint ci = col_idx(q, cl, K, ny);\n"
        "            float2 u = sm[ci] * inv_s;\n"
        "            float2 h = float2(1.0f, 0.0f);\n"
        "            if (use_fresnel) {\n"
        "                int qs = (q < (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "                float fy = float(qs) * dfy;\n"
        "                float2 f2 = df_add(fx2_df, df_two_prod(fy, fy));\n"
        "                h = cexp_cycles(df_mul(nh_lz, f2));\n"
        "                u = cmul(u, h);\n"
        "            }\n"
        "            float m = Mb[ulong(q) * nx + col];\n"
        "            float amp = fast_hypot2(u.x, u.y);\n"
        "            if (P.want_res != 0u) {\n"
        "                float d = amp - m;\n"
        "                rsq = df_add_f(rsq, d * d);\n"
        "            }\n"
        "            float2 g = (amp > OPT_AMP_FLOOR) ? (u * (m / amp)) : float2(m, 0.0f);\n"
        "            if (use_fresnel) {\n"
        "                g = float2(fma(g.x, h.x, g.y * h.y), fma(-g.x, h.y, g.y * h.x));\n"
        "            }\n"
        "            sm[ci] = g;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm_col(sm, cl, K, ny, t, tw, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) Fb[ulong(y) * nx + col] = sm[col_idx(y, cl, K, ny)];\n"
        "    }\n"
        "    if (P.want_res != 0u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[tid] = rsq;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = T >> 1u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) sm[tid] = df_add(sm[tid], sm[tid + s]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u && b < P.batch) {\n"
        "            uint n_xtg = (nx + K - 1u) / K;\n"
        "            ulong slot = (ulong(b) * ulong(P.n_iters) + ulong(P.iter_idx)) * ulong(n_xtg) + ulong(tgid.x);\n"
        "            res_part[slot] = df_to_f(sm[0]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_pr_row_obj(\n"
        "    device float2 *F [[buffer(0)]],\n"
        "    device float2 *u_prev [[buffer(1)]],\n"
        "    device const float *obj_con [[buffer(2)]],\n"
        "    device packed_float2 *u_out [[buffer(3)]],\n"
        "    device const float2 *tw_all [[buffer(4)]],\n"
        "    device OptState *st [[buffer(5)]],\n"
        "    constant PPr &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint T = T2.x, R = P.k_per_tg, t_row = T / R;\n"
        "    const uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    const uint y = tgid.x * R + rl, b = tgid.y;\n"
        "    const uint nx = P.nx, ny = P.ny;\n"
        "    const uint base = rl * nx;\n"
        "    const bool act = (y < ny && b < P.batch);\n"
        "    const ulong row_f = (ulong(b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    const ulong row_ext = (ulong(P.b_start + b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    device const float2 *tw = tw_all + P.tw_off;\n"
        "    if (act) {\n"
        "        for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = F[row_f + x];\n"
        "    } else {\n"
        "        for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, nx, t, tw, true);\n"
        "    bool bad = false;\n"
        "    const bool real_nn = (P.flags & 1u) != 0u;\n"
        "    const float inv_s = P.inv_sqrt_hw;\n"
        "    if (act) {\n"
        "        for (uint x = t; x < nx; x += t_row) {\n"
        "            float2 g = sm[base + swz16(x)] * inv_s;\n"
        "            if (!isfinite(g.x) || !isfinite(g.y)) bad = true;\n"
        "            float oc = (P.has_con != 0u) ? obj_con[row_ext + x] : 1.0f;\n"
        "            float2 u_new;\n"
        "            if (P.method == 0u) {\n"
        "                float amp = fast_hypot2(g.x, g.y);\n"
        "                u_new = (amp > OPT_AMP_FLOOR) ? (g * (oc / amp)) : float2(oc, 0.0f);\n"
        "            } else if (P.method == 1u) {\n"
        "                float2 up = u_prev[row_f + x];\n"
        "                bool in_sup = (P.has_con == 0u || oc > 0.5f);\n"
        "                if (real_nn) {\n"
        "                    float nr = (in_sup && g.x >= 0.0f) ? g.x : fma(-P.beta, g.x, up.x);\n"
        "                    u_new = float2(nr, 0.0f);\n"
        "                } else {\n"
        "                    u_new = in_sup ? g : float2(fma(-P.beta, g.x, up.x), fma(-P.beta, g.y, up.y));\n"
        "                }\n"
        "                u_prev[row_f + x] = u_new;\n"
        "            } else {\n"
        "                float2 up = u_prev[row_f + x];\n"
        "                float2 vn = float2(fma(-P.beta, up.x - g.x, up.x), fma(-P.beta, up.y - g.y, up.y));\n"
        "                if (!isfinite(vn.x) || !isfinite(vn.y)) bad = true;\n"
        "                if (P.has_con != 0u && oc <= 0.5f) {\n"
        "                    vn = float2(0.0f);\n"
        "                } else if (real_nn) {\n"
        "                    vn = float2(vn.x > 0.0f ? vn.x : 0.0f, 0.0f);\n"
        "                }\n"
        "                u_new = vn;\n"
        "                u_prev[row_f + x] = u_new;\n"
        "            }\n"
        "            if (!isfinite(u_new.x) || !isfinite(u_new.y)) bad = true;\n"
        "            if (P.is_last != 0u) {\n"
        "                u_out[row_ext + x] = packed_float2(u_new);\n"
        "            } else {\n"
        "                sm[base + swz16(x)] = u_new;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    if (P.is_last == 0u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm, base, nx, t, tw, false);\n"
        "        if (act) {\n"
        "            for (uint x = t; x < nx; x += t_row) F[row_f + x] = sm[base + swz16(x)];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_pr_summary(\n"
        "    device const packed_float2 *u_out [[buffer(0)]],\n"
        "    device const float *res_part [[buffer(1)]],\n"
        "    device float *res_out [[buffer(2)]],\n"
        "    device OptState *st [[buffer(3)]],\n"
        "    device float *sum_out [[buffer(4)]],\n"
        "    constant PPr &P [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float mbuf[OPT_RED_TG];\n"
        "    const uint hw = P.ny * P.nx;\n"
        "    const uint tot = P.batch * hw;\n"
        "    const ulong base_elem = ulong(P.b_start) * ulong(hw);\n"
        "    float mx = 0.0f;\n"
        "    bool bad = false;\n"
        "    const bool ok = (st->err_flags == 0u);\n"
        "    if (ok) {\n"
        "        for (uint i = tid; i < tot; i += OPT_RED_TG) {\n"
        "            float2 v = float2(u_out[base_elem + i]);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            else mx = max(mx, safe_hypot2(v.x, v.y));\n"
        "        }\n"
        "    }\n"
        "    float gmx = tg_fmax(mx, tid, mbuf);\n"
        "    // Reduce per-(b, k) residuals if requested\n"
        "    const uint n_xtg = P.k_per_tg;\n"
        "    const uint bk_tot = P.batch * P.n_iters;\n"
        "    if (ok && P.want_res != 0u) {\n"
        "        for (uint bk = tid; bk < bk_tot; bk += OPT_RED_TG) {\n"
        "            float2 s = float2(0.0f);\n"
        "            ulong off = ulong(bk) * ulong(n_xtg);\n"
        "            for (uint t = 0u; t < n_xtg; t++) s = df_add_f(s, res_part[off + t]);\n"
        "            float rv = sqrt(max(df_to_f(s), 0.0f));\n"
        "            if (!isfinite(rv)) bad = true;\n"
        "            if (P.is_last != 0u) {\n"
        "                uint b = bk / P.n_iters, k = bk - b * P.n_iters;\n"
        "                res_out[ulong(P.b_start + b) * ulong(P.n_iters) + k] = rv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 r0 = float2(0.0f), rf = float2(0.0f);\n"
        "        if (ok && P.want_res != 0u) {\n"
        "            for (uint b = 0u; b < P.batch; b++) {\n"
        "                float2 s0 = float2(0.0f), sf = float2(0.0f);\n"
        "                ulong o0 = ulong(b * P.n_iters) * ulong(n_xtg);\n"
        "                ulong of = ulong(b * P.n_iters + P.n_iters - 1u) * ulong(n_xtg);\n"
        "                for (uint t = 0u; t < n_xtg; t++) {\n"
        "                    s0 = df_add_f(s0, res_part[o0 + t]);\n"
        "                    sf = df_add_f(sf, res_part[of + t]);\n"
        "                }\n"
        "                r0 = df_add_f(r0, sqrt(max(df_to_f(s0), 0.0f)));\n"
        "                rf = df_add_f(rf, sqrt(max(df_to_f(sf), 0.0f)));\n"
        "            }\n"
        "        }\n"
        "        st->s0_hi = r0.x; st->s0_lo = r0.y;\n"
        "        st->s1_hi = rf.x; st->s1_lo = rf.y;\n"
        "        st->s2_hi = gmx;  st->s2_lo = 0.0f;\n"
        "        if (P.pad0 != 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "            float inv_b = 1.0f / float(P.batch);\n"
        "            sum_out[0] = df_to_f(r0) * inv_b;\n"
        "            sum_out[1] = df_to_f(rf) * inv_b;\n"
        "            sum_out[2] = gmx;\n"
        "            sum_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Pillar 3: Extended Ptychographic Iterative Engine (ePIE) ---\n"
        "static inline uint epie_pos_idx(uint idx, constant PEpie &P) {\n"
        "    if (P.do_shuffle == 0u) return idx;\n"
        "    return uint((ulong(idx) * ulong(P.stride) + ulong(P.epoch) * 7ul) % ulong(P.n_pos));\n"
        "}\n"
        "\n"
        "kernel void opt_epie_init_validate(\n"
        "    device const packed_float2 *obj_in [[buffer(0)]],\n"
        "    device const packed_float2 *prb_in [[buffer(1)]],\n"
        "    device const float *diff_int [[buffer(2)]],\n"
        "    device const uint *pos_xy [[buffer(3)]],\n"
        "    device float2 *obj_cur [[buffer(4)]],\n"
        "    device float2 *prb_cur [[buffer(5)]],\n"
        "    device OptState *st [[buffer(6)]],\n"
        "    constant PEpie &P [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntgs [[threadgroups_per_grid]]) {\n"
        "    const uint gid = tgid * OPT_RED_TG + tid;\n"
        "    const uint stride_g = ntgs * OPT_RED_TG;\n"
        "    const uint ohw = P.obj_ny * P.obj_nx;\n"
        "    const uint phw = P.probe_ny * P.probe_nx;\n"
        "    const uint diff_cnt = P.n_pos * phw;\n"
        "    bool bad_nf = false, bad_rng = false;\n"
        "    for (uint i = gid; i < ohw; i += stride_g) {\n"
        "        float2 v = float2(obj_in[i]);\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad_nf = true;\n"
        "        obj_cur[i] = isfinite(v.x) && isfinite(v.y) ? v : float2(0.0f);\n"
        "    }\n"
        "    for (uint i = gid; i < phw; i += stride_g) {\n"
        "        float2 v = float2(prb_in[i]);\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad_nf = true;\n"
        "        prb_cur[i] = isfinite(v.x) && isfinite(v.y) ? v : float2(0.0f);\n"
        "    }\n"
        "    for (uint i = gid; i < diff_cnt; i += stride_g) {\n"
        "        float d = diff_int[i];\n"
        "        if (!isfinite(d)) bad_nf = true;\n"
        "        else if (d < 0.0f) bad_rng = true;\n"
        "    }\n"
        "    const uint max_x = P.obj_nx - P.probe_nx;\n"
        "    const uint max_y = P.obj_ny - P.probe_ny;\n"
        "    for (uint k = gid; k < P.n_pos; k += stride_g) {\n"
        "        if (pos_xy[2u * k] > max_x || pos_xy[2u * k + 1u] > max_y) bad_rng = true;\n"
        "    }\n"
        "    if (bad_nf) mark_nf(st);\n"
        "    if (bad_rng) mark_rng(st);\n"
        "}\n"
        "\n"
        "kernel void opt_epie_row_exit_fwd(\n"
        "    device const float2 *obj_cur [[buffer(0)]],\n"
        "    device const float2 *prb_cur [[buffer(1)]],\n"
        "    device const uint *pos_xy [[buffer(2)]],\n"
        "    device float2 *F [[buffer(3)]],\n"
        "    device const float2 *tw_all [[buffer(4)]],\n"
        "    device OptState *st [[buffer(5)]],\n"
        "    constant PEpie &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint T = T2.x, R = P.k_per_tg, t_row = T / R;\n"
        "    const uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    const uint ry = tgid.x * R + rl, m = tgid.y;\n"
        "    const uint px = P.probe_nx, py = P.probe_ny;\n"
        "    const uint base = rl * px;\n"
        "    const bool act = (ry < py && m < P.b_cnt);\n"
        "    device const float2 *tw = tw_all + P.tw_x_off;\n"
        "    if (act) {\n"
        "        uint k = epie_pos_idx(P.b0 + m, P);\n"
        "        uint xk = pos_xy[2u * k], yk = pos_xy[2u * k + 1u];\n"
        "        ulong o_row = ulong(yk + ry) * ulong(P.obj_nx) + ulong(xk);\n"
        "        ulong p_row = ulong(ry) * ulong(px);\n"
        "        for (uint rx = t; rx < px; rx += t_row) {\n"
        "            sm[base + swz16(rx)] = cmul(prb_cur[p_row + rx], obj_cur[o_row + rx]);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint rx = t; rx < px; rx += t_row) sm[base + swz16(rx)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, px, t, tw, false);\n"
        "    if (act) {\n"
        "        ulong f_row = (ulong(m) * ulong(py) + ulong(ry)) * ulong(px);\n"
        "        for (uint rx = t; rx < px; rx += t_row) F[f_row + rx] = sm[base + swz16(rx)];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_epie_col_fourier(\n"
        "    device float2 *F [[buffer(0)]],\n"
        "    device const float *diff_int [[buffer(1)]],\n"
        "    device float *ep_res_part [[buffer(2)]],\n"
        "    device const float2 *tw_all [[buffer(3)]],\n"
        "    device OptState *st [[buffer(4)]],\n"
        "    constant PEpie &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint T = T2.x, K = P.k_per_tg, t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u), t = tid / K;\n"
        "    const uint col = tgid.x * K + cl, m = tgid.y;\n"
        "    const uint py = P.probe_ny, px = P.probe_nx;\n"
        "    const bool act = (m < P.b_cnt && col < px);\n"
        "    const ulong phw = ulong(py) * ulong(px);\n"
        "    device float2 *Fm = F + ulong(m) * phw;\n"
        "    device const float2 *tw = tw_all + P.tw_y_off;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < py; y += t_col) sm[col_idx(y, cl, K, py)] = Fm[ulong(y) * px + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < py; y += t_col) sm[col_idx(y, cl, K, py)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm_col(sm, cl, K, py, t, tw, false);\n"
        "    float2 rsq = float2(0.0f);\n"
        "    if (act) {\n"
        "        uint k = epie_pos_idx(P.b0 + m, P);\n"
        "        device const float *Ik = diff_int + ulong(k) * phw;\n"
        "        const float inv_s = P.inv_sqrt_phw;\n"
        "        for (uint q = t; q < py; q += t_col) {\n"
        "            uint ci = col_idx(q, cl, K, py);\n"
        "            float2 u = sm[ci] * inv_s;\n"
        "            float amp = fast_hypot2(u.x, u.y);\n"
        "            float tgt = sqrt(max(Ik[ulong(q) * px + col], 0.0f));\n"
        "            if (P.want_res != 0u) {\n"
        "                float d = amp - tgt;\n"
        "                rsq = df_add_f(rsq, d * d);\n"
        "            }\n"
        "            sm[ci] = (amp > OPT_AMP_FLOOR) ? (u * (tgt / amp)) : float2(tgt, 0.0f);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm_col(sm, cl, K, py, t, tw, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < py; y += t_col) Fm[ulong(y) * px + col] = sm[col_idx(y, cl, K, py)];\n"
        "    }\n"
        "    if (P.want_res != 0u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[tid] = rsq;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = T >> 1u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) sm[tid] = df_add(sm[tid], sm[tid + s]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u && m < P.b_cnt) {\n"
        "            uint n_xtg = (px + K - 1u) / K;\n"
        "            ulong slot = (ulong(P.epoch) * ulong(P.n_pos) + ulong(P.b0 + m)) * ulong(n_xtg) + ulong(tgid.x);\n"
        "            ep_res_part[slot] = df_to_f(sm[0]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_epie_row_dpsi(\n"
        "    device float2 *F [[buffer(0)]],\n"
        "    device const float2 *obj_cur [[buffer(1)]],\n"
        "    device const float2 *prb_cur [[buffer(2)]],\n"
        "    device const uint *pos_xy [[buffer(3)]],\n"
        "    device const float2 *tw_all [[buffer(4)]],\n"
        "    device OptState *st [[buffer(5)]],\n"
        "    constant PEpie &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint T = T2.x, R = P.k_per_tg, t_row = T / R;\n"
        "    const uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    const uint ry = tgid.x * R + rl, m = tgid.y;\n"
        "    const uint px = P.probe_nx, py = P.probe_ny;\n"
        "    const uint base = rl * px;\n"
        "    const bool act = (ry < py && m < P.b_cnt);\n"
        "    const ulong f_row = (ulong(m) * ulong(py) + ulong(ry)) * ulong(px);\n"
        "    device const float2 *tw = tw_all + P.tw_x_off;\n"
        "    if (act) {\n"
        "        for (uint rx = t; rx < px; rx += t_row) sm[base + swz16(rx)] = F[f_row + rx];\n"
        "    } else {\n"
        "        for (uint rx = t; rx < px; rx += t_row) sm[base + swz16(rx)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, px, t, tw, true);\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        uint k = epie_pos_idx(P.b0 + m, P);\n"
        "        uint xk = pos_xy[2u * k], yk = pos_xy[2u * k + 1u];\n"
        "        ulong o_row = ulong(yk + ry) * ulong(P.obj_nx) + ulong(xk);\n"
        "        ulong p_row = ulong(ry) * ulong(px);\n"
        "        const float inv_s = P.inv_sqrt_phw;\n"
        "        for (uint rx = t; rx < px; rx += t_row) {\n"
        "            float2 psi_p = sm[base + swz16(rx)] * inv_s;\n"
        "            float2 psi = cmul(prb_cur[p_row + rx], obj_cur[o_row + rx]);\n"
        "            float2 d = psi_p - psi;\n"
        "            if (!isfinite(d.x) || !isfinite(d.y)) bad = true;\n"
        "            F[f_row + rx] = d;\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// Deterministic atomic-free object & probe numerator/denominator gather\n"
        "kernel void opt_epie_obj_gather(\n"
        "    device const float2 *dpsi [[buffer(0)]],\n"
        "    device const float2 *prb_cur [[buffer(1)]],\n"
        "    device const uint *pos_xy [[buffer(2)]],\n"
        "    device float2 *num_o [[buffer(3)]],\n"
        "    device float *den_o [[buffer(4)]],\n"
        "    device OptState *st [[buffer(5)]],\n"
        "    constant PEpie &P [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup uint2 pos_sm[256];\n"
        "    threadgroup float dmax_sm[256];\n"
        "    const uint x = gid.x, y = gid.y;\n"
        "    const bool act = (x < P.obj_nx && y < P.obj_ny);\n"
        "    const uint px = P.probe_nx, py = P.probe_ny;\n"
        "    const ulong phw = ulong(py) * ulong(px);\n"
        "    float2 nr = float2(0.0f), ni = float2(0.0f), dn = float2(0.0f);\n"
        "    for (uint c0 = 0u; c0 < P.b_cnt; c0 += 256u) {\n"
        "        uint c_len = min(256u, P.b_cnt - c0);\n"
        "        if (tid < c_len) {\n"
        "            uint k = epie_pos_idx(P.b0 + c0 + tid, P);\n"
        "            pos_sm[tid] = uint2(pos_xy[2u * k], pos_xy[2u * k + 1u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (act) {\n"
        "            for (uint ci = 0u; ci < c_len; ci++) {\n"
        "                uint2 pk = pos_sm[ci];\n"
        "                if (x >= pk.x && x < pk.x + px && y >= pk.y && y < pk.y + py) {\n"
        "                    uint rx = x - pk.x, ry = y - pk.y;\n"
        "                    ulong pi = ulong(ry) * ulong(px) + ulong(rx);\n"
        "                    float2 p = prb_cur[pi];\n"
        "                    float2 d = dpsi[ulong(c0 + ci) * phw + pi];\n"
        "                    nr = df_add_f(nr, fma(p.x, d.x, p.y * d.y));\n"
        "                    ni = df_add_f(ni, fma(p.x, d.y, -p.y * d.x));\n"
        "                    dn = df_add_f(dn, fma(p.x, p.x, p.y * p.y));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float nr_v = df_to_f(nr), ni_v = df_to_f(ni), dv = df_to_f(dn);\n"
        "    if (act) {\n"
        "        if (!isfinite(nr_v) || !isfinite(ni_v) || !isfinite(dv)) mark_nf(st);\n"
        "        ulong oi = ulong(y) * ulong(P.obj_nx) + ulong(x);\n"
        "        num_o[oi] = float2(nr_v, ni_v);\n"
        "        den_o[oi] = dv;\n"
        "    }\n"
        "    dmax_sm[tid] = (act && isfinite(dv)) ? dv : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) dmax_sm[tid] = max(dmax_sm[tid], dmax_sm[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        atomic_max_nonneg_f32((device atomic_uint *)&st->epie_dmax_o_u, dmax_sm[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_epie_prb_gather(\n"
        "    device const float2 *dpsi [[buffer(0)]],\n"
        "    device const float2 *obj_cur [[buffer(1)]],\n"
        "    device const uint *pos_xy [[buffer(2)]],\n"
        "    device float2 *num_p [[buffer(3)]],\n"
        "    device float *den_p [[buffer(4)]],\n"
        "    device OptState *st [[buffer(5)]],\n"
        "    constant PEpie &P [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup uint2 pos_sm[256];\n"
        "    threadgroup float dmax_sm[256];\n"
        "    const uint rx = gid.x, ry = gid.y;\n"
        "    const bool act = (rx < P.probe_nx && ry < P.probe_ny);\n"
        "    const uint px = P.probe_nx, py = P.probe_ny;\n"
        "    const ulong phw = ulong(py) * ulong(px);\n"
        "    const ulong pi = ulong(ry) * ulong(px) + ulong(rx);\n"
        "    float2 nr = float2(0.0f), ni = float2(0.0f), dn = float2(0.0f);\n"
        "    for (uint c0 = 0u; c0 < P.b_cnt; c0 += 256u) {\n"
        "        uint c_len = min(256u, P.b_cnt - c0);\n"
        "        if (tid < c_len) {\n"
        "            uint k = epie_pos_idx(P.b0 + c0 + tid, P);\n"
        "            pos_sm[tid] = uint2(pos_xy[2u * k], pos_xy[2u * k + 1u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (act) {\n"
        "            for (uint ci = 0u; ci < c_len; ci++) {\n"
        "                uint2 pk = pos_sm[ci];\n"
        "                float2 o = obj_cur[ulong(pk.y + ry) * ulong(P.obj_nx) + ulong(pk.x + rx)];\n"
        "                float2 d = dpsi[ulong(c0 + ci) * phw + pi];\n"
        "                nr = df_add_f(nr, fma(o.x, d.x, o.y * d.y));\n"
        "                ni = df_add_f(ni, fma(o.x, d.y, -o.y * d.x));\n"
        "                dn = df_add_f(dn, fma(o.x, o.x, o.y * o.y));\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float nr_v = df_to_f(nr), ni_v = df_to_f(ni), dv = df_to_f(dn);\n"
        "    if (act) {\n"
        "        if (!isfinite(nr_v) || !isfinite(ni_v) || !isfinite(dv)) mark_nf(st);\n"
        "        num_p[pi] = float2(nr_v, ni_v);\n"
        "        den_p[pi] = dv;\n"
        "    }\n"
        "    dmax_sm[tid] = (act && isfinite(dv)) ? dv : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) dmax_sm[tid] = max(dmax_sm[tid], dmax_sm[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        atomic_max_nonneg_f32((device atomic_uint *)&st->epie_dmax_p_u, dmax_sm[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_epie_apply_updates(\n"
        "    device float2 *obj_cur [[buffer(0)]],\n"
        "    device float2 *prb_cur [[buffer(1)]],\n"
        "    device const float2 *num_o [[buffer(2)]],\n"
        "    device const float *den_o [[buffer(3)]],\n"
        "    device const float2 *num_p [[buffer(4)]],\n"
        "    device const float *den_p [[buffer(5)]],\n"
        "    device OptState *st [[buffer(6)]],\n"
        "    constant PEpie &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint ohw = P.obj_ny * P.obj_nx;\n"
        "    const uint phw = P.probe_ny * P.probe_nx;\n"
        "    if (gid < ohw) {\n"
        "        float d = den_o[gid];\n"
        "        if (d > 0.0f) {\n"
        "            float dmax = as_type<float>(st->epie_dmax_o_u);\n"
        "            float inv_den = P.alpha / fma(1.0f - P.reg_o, d, fma(P.reg_o, dmax, P.eps));\n"
        "            float2 v = fma(num_o[gid], float2(inv_den), obj_cur[gid]);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) mark_nf(st);\n"
        "            obj_cur[gid] = v;\n"
        "        }\n"
        "    }\n"
        "    if (P.upd_probe != 0u && gid < phw) {\n"
        "        float d = den_p[gid];\n"
        "        if (d > 0.0f) {\n"
        "            float dmax = as_type<float>(st->epie_dmax_p_u);\n"
        "            float inv_den = P.beta / fma(1.0f - P.reg_p, d, fma(P.reg_p, dmax, P.eps));\n"
        "            float2 v = fma(num_p[gid], float2(inv_den), prb_cur[gid]);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) mark_nf(st);\n"
        "            prb_cur[gid] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_epie_reset_dmax(device OptState *st [[buffer(0)]]) {\n"
        "    st->epie_dmax_o_u = 0u;\n"
        "    st->epie_dmax_p_u = 0u;\n"
        "}\n"
        "\n"
        "kernel void opt_epie_finalize(\n"
        "    device const float2 *obj_cur [[buffer(0)]],\n"
        "    device const float2 *prb_cur [[buffer(1)]],\n"
        "    device const float *diff_int [[buffer(2)]],\n"
        "    device const float *ep_res_part [[buffer(3)]],\n"
        "    device packed_float2 *obj_out [[buffer(4)]],\n"
        "    device packed_float2 *prb_out [[buffer(5)]],\n"
        "    device float *res_out [[buffer(6)]],\n"
        "    device OptState *st [[buffer(7)]],\n"
        "    device float *sum_out [[buffer(8)]],\n"
        "    constant PEpie &P [[buffer(9)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sbuf[OPT_RED_TG];\n"
        "    threadgroup float mbuf[OPT_RED_TG];\n"
        "    const uint ohw = P.obj_ny * P.obj_nx;\n"
        "    const uint phw = P.probe_ny * P.probe_nx;\n"
        "    const uint diff_cnt = P.n_pos * phw;\n"
        "    float oma = 0.0f, pma = 0.0f;\n"
        "    bool bad = false;\n"
        "    const bool ok = (st->err_flags == 0u);\n"
        "    if (ok) {\n"
        "        for (uint i = tid; i < ohw; i += OPT_RED_TG) {\n"
        "            float2 v = obj_cur[i];\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            else oma = max(oma, safe_hypot2(v.x, v.y));\n"
        "            obj_out[i] = packed_float2(v);\n"
        "        }\n"
        "        for (uint i = tid; i < phw; i += OPT_RED_TG) {\n"
        "            float2 v = prb_cur[i];\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            else pma = max(pma, safe_hypot2(v.x, v.y));\n"
        "            prb_out[i] = packed_float2(v);\n"
        "        }\n"
        "    }\n"
        "    float goma = tg_fmax(oma, tid, mbuf);\n"
        "    float gpma = tg_fmax(pma, tid, mbuf);\n"
        "    float2 dsum = float2(0.0f);\n"
        "    if (ok && P.want_res != 0u) {\n"
        "        for (uint i = tid; i < diff_cnt; i += OPT_RED_TG) {\n"
        "            float d = diff_int[i];\n"
        "            if (isfinite(d) && d >= 0.0f) dsum = df_add_f(dsum, d);\n"
        "        }\n"
        "    }\n"
        "    float2 tdsum = tg_df_sum(dsum, tid, sbuf);\n"
        "    const float dnorm = sqrt(max(df_to_f(tdsum), 0.0f)) + 1e-12f;\n"
        "    const uint per_ep = P.n_pos * P.k_per_tg;\n"
        "    if (ok && P.want_res != 0u) {\n"
        "        for (uint ep = tid; ep < P.n_epochs; ep += OPT_RED_TG) {\n"
        "            float2 s = float2(0.0f);\n"
        "            ulong off = ulong(ep) * ulong(per_ep);\n"
        "            for (uint t = 0u; t < per_ep; t++) s = df_add_f(s, ep_res_part[off + t]);\n"
        "            float rv = sqrt(max(df_to_f(s), 0.0f)) / dnorm;\n"
        "            if (!isfinite(rv)) bad = true;\n"
        "            if (P.b0 != 0u) res_out[ep] = rv;\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float r0 = 0.0f, rf = 0.0f;\n"
        "        if (ok && P.want_res != 0u) {\n"
        "            float2 s0 = float2(0.0f), sf = float2(0.0f);\n"
        "            ulong o0 = 0ul, of = ulong(P.n_epochs - 1u) * ulong(per_ep);\n"
        "            for (uint t = 0u; t < per_ep; t++) {\n"
        "                s0 = df_add_f(s0, ep_res_part[o0 + t]);\n"
        "                sf = df_add_f(sf, ep_res_part[of + t]);\n"
        "            }\n"
        "            r0 = sqrt(max(df_to_f(s0), 0.0f)) / dnorm;\n"
        "            rf = sqrt(max(df_to_f(sf), 0.0f)) / dnorm;\n"
        "        }\n"
        "        st->s0_hi = r0; st->s0_lo = 0.0f;\n"
        "        st->s1_hi = rf; st->s1_lo = 0.0f;\n"
        "        st->s2_hi = goma; st->s2_lo = 0.0f;\n"
        "        st->s3_hi = gpma; st->s3_lo = 0.0f;\n"
        "        if (P.b_cnt != 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "            sum_out[0] = r0; sum_out[1] = rf; sum_out[2] = goma; sum_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Pillar 4: Sequential Multi-Surface Aspheric Optical Ray-Tracing ---\n"
        "static inline int rt_trace_one(threadgroup const OptSurf *surfs, uint n_surf,\n"
        "                               float n_init, float x, float y, float z,\n"
        "                               float dx, float dy, float dz,\n"
        "                               thread float *out7, thread float2 &opl_df_out,\n"
        "                               thread uint &status_out) {\n"
        "    if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||\n"
        "        !isfinite(dx) || !isfinite(dy) || !isfinite(dz)) return 1;\n"
        "    float dlen = fast_hypot3(dx, dy, dz);\n"
        "    if (!isfinite(dlen)) return 1;\n"
        "    if (dlen <= OPT_AMP_FLOOR) return 2;\n"
        "    float inv_d = 1.0f / dlen;\n"
        "    dx *= inv_d; dy *= inv_d; dz *= inv_d;\n"
        "    float n_cur = n_init;\n"
        "    float2 opl_df = float2(0.0f);\n"
        "    uint status = 0u;\n"
        "    for (uint j = 0u; j < n_surf; j++) {\n"
        "        OptSurf s = surfs[j];\n"
        "        float c = s.curvature, k = s.conic;\n"
        "        float a4 = s.a4, a6 = s.a6, a8 = s.a8, a10 = s.a10;\n"
        "        bool has_asph = (a4 != 0.0f || a6 != 0.0f || a8 != 0.0f || a10 != 0.0f);\n"
        "        float kp1 = 1.0f + k;\n"
        "        float t = 0.0f;\n"
        "        if (c == 0.0f && !has_asph) {\n"
        "            if (fabs(dz) <= 1e-12f) { status = 3u; break; }\n"
        "            t = -z / dz;\n"
        "        } else {\n"
        "            float Aq = c * (dx * dx + dy * dy + kp1 * dz * dz);\n"
        "            float Bq = dz - c * (x * dx + y * dy + kp1 * z * dz);\n"
        "            float Cq = c * (x * x + y * y + kp1 * z * z) - 2.0f * z;\n"
        "            float disc = fma(Bq, Bq, -Aq * Cq);\n"
        "            if (disc < 0.0f) {\n"
        "                if (!has_asph || fabs(dz) <= 1e-12f) { status = 3u; break; }\n"
        "                t = -z / dz;\n"
        "            } else {\n"
        "                float sd = sqrt(disc);\n"
        "                float den = Bq + (Bq >= 0.0f ? sd : -sd);\n"
        "                if (fabs(den) <= 1e-12f) {\n"
        "                    if (!has_asph || fabs(dz) <= 1e-12f) { status = 3u; break; }\n"
        "                    t = -z / dz;\n"
        "                } else {\n"
        "                    t = Cq / den;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (has_asph) {\n"
        "            bool ok = false;\n"
        "            for (int it = 0; it < 16; it++) {\n"
        "                float px = fma(t, dx, x), py = fma(t, dy, y), pz = fma(t, dz, z);\n"
        "                float r2 = fma(px, px, py * py);\n"
        "                float g = 1.0f - kp1 * c * c * r2;\n"
        "                if (g <= 1e-12f) { ok = false; break; }\n"
        "                float sg = sqrt(g), r4 = r2 * r2;\n"
        "                float zs = (c * r2) / (1.0f + sg) + r4 * fma(r2, fma(r2, fma(r2, a10, a8), a6), a4);\n"
        "                float f = pz - zs;\n"
        "                float dzs = (0.5f * c) / sg + r2 * fma(r2, fma(r2, fma(r2, 5.0f * a10, 4.0f * a8), 3.0f * a6), 2.0f * a4);\n"
        "                float fp = dz - 2.0f * dzs * fma(px, dx, py * dy);\n"
        "                if (fabs(fp) <= 1e-12f) { ok = false; break; }\n"
        "                float dt = -f / fp;\n"
        "                t += dt;\n"
        "                if (fabs(f) <= 1e-6f && fabs(dt) <= 1e-6f * max(1.0f, fabs(t))) { ok = true; break; }\n"
        "            }\n"
        "            if (!ok) {\n"
        "                float px = fma(t, dx, x), py = fma(t, dy, y), pz = fma(t, dz, z);\n"
        "                float r2 = fma(px, px, py * py);\n"
        "                float g = 1.0f - kp1 * c * c * r2;\n"
        "                if (g <= 1e-12f) { status = 3u; break; }\n"
        "                float sg = sqrt(g), r4 = r2 * r2;\n"
        "                float zs = (c * r2) / (1.0f + sg) + r4 * fma(r2, fma(r2, fma(r2, a10, a8), a6), a4);\n"
        "                if (fabs(pz - zs) > 1e-4f) { status = 3u; break; }\n"
        "            }\n"
        "        }\n"
        "        float px = fma(t, dx, x), py = fma(t, dy, y), pz = fma(t, dz, z);\n"
        "        float r2 = fma(px, px, py * py);\n"
        "        float g = 1.0f - kp1 * c * c * r2;\n"
        "        if (g <= 1e-12f) { status = 3u; break; }\n"
        "        x = px; y = py; z = pz;\n"
        "        opl_df = df_add(opl_df, df_two_prod(n_cur, t));\n"
        "        if (s.semi_ap > 0.0f && r2 > s.semi_ap * s.semi_ap) { status = 1u; break; }\n"
        "        if (s.type != 2u) {\n"
        "            float sg = sqrt(g);\n"
        "            float dzs = (0.5f * c) / sg + (has_asph ? r2 * fma(r2, fma(r2, fma(r2, 5.0f * a10, 4.0f * a8), 3.0f * a6), 2.0f * a4) : 0.0f);\n"
        "            float nxs = -2.0f * x * dzs, nys = -2.0f * y * dzs, nzs = 1.0f;\n"
        "            float inv_n = 1.0f / fast_hypot3(nxs, nys, nzs);\n"
        "            nxs *= inv_n; nys *= inv_n; nzs *= inv_n;\n"
        "            float c1 = -(dx * nxs + dy * nys + dz * nzs);\n"
        "            if (c1 < 0.0f) { nxs = -nxs; nys = -nys; nzs = -nzs; c1 = -c1; }\n"
        "            if (s.type == 1u) {\n"
        "                dx = fma(2.0f * c1, nxs, dx);\n"
        "                dy = fma(2.0f * c1, nys, dy);\n"
        "                dz = fma(2.0f * c1, nzs, dz);\n"
        "                float idl = 1.0f / fast_hypot3(dx, dy, dz);\n"
        "                dx *= idl; dy *= idl; dz *= idl;\n"
        "                n_cur = s.n_after;\n"
        "            } else {\n"
        "                float eta = n_cur / s.n_after;\n"
        "                float cx = dy * nzs - dz * nys;\n"
        "                float cy = dz * nxs - dx * nzs;\n"
        "                float cz = dx * nys - dy * nxs;\n"
        "                float sin2_t2 = eta * eta * (cx * cx + cy * cy + cz * cz);\n"
        "                if (sin2_t2 > 1.0f) { status = 2u; break; }\n"
        "                float c2 = sqrt(max(1.0f - sin2_t2, 0.0f));\n"
        "                float coef = fma(eta, c1, -c2);\n"
        "                dx = fma(eta, dx, coef * nxs);\n"
        "                dy = fma(eta, dy, coef * nys);\n"
        "                dz = fma(eta, dz, coef * nzs);\n"
        "                float idl = 1.0f / fast_hypot3(dx, dy, dz);\n"
        "                dx *= idl; dy *= idl; dz *= idl;\n"
        "                n_cur = s.n_after;\n"
        "            }\n"
        "        } else {\n"
        "            n_cur = s.n_after;\n"
        "        }\n"
        "        if (j + 1u < n_surf) z -= s.thickness;\n"
        "    }\n"
        "    float opl = df_to_f(opl_df);\n"
        "    if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||\n"
        "        !isfinite(dx) || !isfinite(dy) || !isfinite(dz) || !isfinite(opl)) return 1;\n"
        "    out7[0] = x; out7[1] = y; out7[2] = z;\n"
        "    out7[3] = dx; out7[4] = dy; out7[5] = dz; out7[6] = opl;\n"
        "    opl_df_out = opl_df;\n"
        "    status_out = status;\n"
        "    return 0;\n"
        "}\n"
        "\n"
        "kernel void opt_rt_validate_chief(\n"
        "    device const OptSurf *surfaces [[buffer(0)]],\n"
        "    device const float *rays_in [[buffer(1)]],\n"
        "    device OptState *st [[buffer(2)]],\n"
        "    constant PRt &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup OptSurf s_sm[64];\n"
        "    if (tid == 0u) {\n"
        "        bool bad_nf = false, bad_rng = false;\n"
        "        for (uint j = 0u; j < P.n_surfaces; j++) {\n"
        "            OptSurf s = surfaces[j];\n"
        "            s_sm[j] = s;\n"
        "            if (!isfinite(s.curvature) || !isfinite(s.conic) ||\n"
        "                !isfinite(s.a4) || !isfinite(s.a6) || !isfinite(s.a8) || !isfinite(s.a10) ||\n"
        "                !isfinite(s.thickness) || !isfinite(s.n_after) || !isfinite(s.semi_ap) ||\n"
        "                !isfinite(s.pad0)) bad_nf = true;\n"
        "            else if (s.type > 2u || s.flags != 0u || s.n_after <= 0.0f || s.semi_ap < 0.0f) bad_rng = true;\n"
        "        }\n"
        "        if (bad_nf) mark_nf(st);\n"
        "        if (bad_rng) mark_rng(st);\n"
        "        if (P.use_host_ref != 0u) {\n"
        "            st->chief_valid = P.host_has_ref;\n"
        "            st->chief_opl_hi = P.host_ref_opl_hi;\n"
        "            st->chief_opl_lo = P.host_ref_opl_lo;\n"
        "        } else if (!bad_nf && !bad_rng && P.chief_ray_idx < P.n_rays) {\n"
        "            ulong off = ulong(P.chief_ray_idx) * 6ul;\n"
        "            float o7[7]; float2 copl = float2(0.0f); uint cst = 0u;\n"
        "            int ce = rt_trace_one(s_sm, P.n_surfaces, P.n_init,\n"
        "                                  rays_in[off+0], rays_in[off+1], rays_in[off+2],\n"
        "                                  rays_in[off+3], rays_in[off+4], rays_in[off+5], o7, copl, cst);\n"
        "            if (ce == 1) mark_nf(st);\n"
        "            else if (ce == 2) mark_rng(st);\n"
        "            else if (cst == 0u) { st->chief_valid = 1u; st->chief_opl_hi = copl.x; st->chief_opl_lo = copl.y; }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_rt_trace(\n"
        "    device const OptSurf *surfaces [[buffer(0)]],\n"
        "    device const float *rays_in [[buffer(1)]],\n"
        "    device float *rays_out [[buffer(2)]],\n"
        "    device uint *status_out [[buffer(3)]],\n"
        "    device OptState *st [[buffer(4)]],\n"
        "    constant PRt &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup OptSurf s_sm[64];\n"
        "    if (tid < P.n_surfaces) s_sm[tid] = surfaces[tid];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (gid >= P.r_count) return;\n"
        "    const uint r = P.r_start + gid;\n"
        "    const ulong ioff = ulong(r) * 6ul;\n"
        "    float x = rays_in[ioff + 0ul], y = rays_in[ioff + 1ul], z = rays_in[ioff + 2ul];\n"
        "    float dx = rays_in[ioff + 3ul], dy = rays_in[ioff + 4ul], dz = rays_in[ioff + 5ul];\n"
        "    if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||\n"
        "        !isfinite(dx) || !isfinite(dy) || !isfinite(dz)) {\n"
        "        mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    if (st->err_flags != 0u) return;\n"
        "    float o7[7]; float2 ropl = float2(0.0f); uint rst = 0u;\n"
        "    int e = rt_trace_one(s_sm, P.n_surfaces, P.n_init, x, y, z, dx, dy, dz, o7, ropl, rst);\n"
        "    if (e == 1) { mark_nf(st); return; }\n"
        "    if (e == 2) { mark_rng(st); return; }\n"
        "    float opd = 0.0f;\n"
        "    if (rst == 0u) {\n"
        "        if (st->chief_valid != 0u) {\n"
        "            opd = df_to_f(df_sub(ropl, float2(st->chief_opl_hi, st->chief_opl_lo))) * P.inv_lam;\n"
        "        } else if (P.chief_ray_idx == 0xFFFFFFFFu) {\n"
        "            opd = o7[6] * P.inv_lam;\n"
        "        }\n"
        "        if (!isfinite(opd)) { mark_nf(st); return; }\n"
        "    }\n"
        "    const ulong ooff = ulong(r) * 8ul;\n"
        "    rays_out[ooff + 0ul] = o7[0]; rays_out[ooff + 1ul] = o7[1];\n"
        "    rays_out[ooff + 2ul] = o7[2]; rays_out[ooff + 3ul] = o7[3];\n"
        "    rays_out[ooff + 4ul] = o7[4]; rays_out[ooff + 5ul] = o7[5];\n"
        "    rays_out[ooff + 6ul] = o7[6]; rays_out[ooff + 7ul] = opd;\n"
        "    status_out[r] = rst;\n"
        "}\n"
        "\n"
        "kernel void opt_rt_summary(\n"
        "    device const float *rays_out [[buffer(0)]],\n"
        "    device const uint *status_out [[buffer(1)]],\n"
        "    device OptState *st [[buffer(2)]],\n"
        "    device float *sum_out [[buffer(3)]],\n"
        "    constant PRt &P [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sbuf[OPT_RED_TG];\n"
        "    threadgroup uint cbuf[OPT_RED_TG];\n"
        "    threadgroup float mbuf[OPT_RED_TG];\n"
        "    uint nv = 0u, nvig = 0u, ntir = 0u, nmiss = 0u;\n"
        "    float2 sx = float2(0.0f), sy = float2(0.0f);\n"
        "    float mx_xy = 0.0f, mx_opd = 0.0f;\n"
        "    bool bad = false;\n"
        "    const bool ok = (st->err_flags == 0u);\n"
        "    if (ok) {\n"
        "        for (uint i = tid; i < P.r_count; i += OPT_RED_TG) {\n"
        "            uint r = P.r_start + i;\n"
        "            uint rs = status_out[r];\n"
        "            ulong o = ulong(r) * 8ul;\n"
        "            if (rs == 0u) {\n"
        "                float x = rays_out[o], y = rays_out[o + 1ul], opd = rays_out[o + 7ul];\n"
        "                if (!isfinite(x) || !isfinite(y) || !isfinite(opd)) bad = true;\n"
        "                else {\n"
        "                    nv++;\n"
        "                    sx = df_add_f(sx, x); sy = df_add_f(sy, y);\n"
        "                    mx_xy = max(mx_xy, max(fabs(x), fabs(y)));\n"
        "                    mx_opd = max(mx_opd, fabs(opd));\n"
        "                }\n"
        "            } else if (rs == 1u) nvig++;\n"
        "            else if (rs == 2u) ntir++;\n"
        "            else nmiss++;\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    // Reduce counts\n"
        "    uint g_nv = tg_u32_sum(nv, tid, cbuf);\n"
        "    uint g_nvig = tg_u32_sum(nvig, tid, cbuf);\n"
        "    uint g_ntir = tg_u32_sum(ntir, tid, cbuf);\n"
        "    uint g_nmiss = tg_u32_sum(nmiss, tid, cbuf);\n"
        "    float2 tsx = tg_df_sum(sx, tid, sbuf);\n"
        "    float2 tsy = tg_df_sum(sy, tid, sbuf);\n"
        "    float gm_xy = tg_fmax(mx_xy, tid, mbuf);\n"
        "    float gm_opd = tg_fmax(mx_opd, tid, mbuf);\n"
        "    float mean_x = (g_nv > 0u) ? df_to_f(df_div(tsx, df_from_u32(g_nv))) : 0.0f;\n"
        "    float mean_y = (g_nv > 0u) ? df_to_f(df_div(tsy, df_from_u32(g_nv))) : 0.0f;\n"
        "    float inv_xy = (gm_xy > 1e15f) ? (1.0f / gm_xy) : 1.0f;\n"
        "    float inv_opd = (gm_opd > 1e15f) ? (1.0f / gm_opd) : 1.0f;\n"
        "    float2 m2 = float2(0.0f), opd2 = float2(0.0f);\n"
        "    if (ok && g_nv > 0u) {\n"
        "        for (uint i = tid; i < P.r_count; i += OPT_RED_TG) {\n"
        "            uint r = P.r_start + i;\n"
        "            if (status_out[r] == 0u) {\n"
        "                ulong o = ulong(r) * 8ul;\n"
        "                float dx = (rays_out[o] - mean_x) * inv_xy;\n"
        "                float dy = (rays_out[o + 1ul] - mean_y) * inv_xy;\n"
        "                float op = rays_out[o + 7ul] * inv_opd;\n"
        "                if (isfinite(dx) && isfinite(dy)) m2 = df_add_f(m2, fma(dx, dx, dy * dy));\n"
        "                if (isfinite(op)) opd2 = df_add_f(opd2, op * op);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float2 tm2 = tg_df_sum(m2, tid, sbuf);\n"
        "    float2 topd2 = tg_df_sum(opd2, tid, sbuf);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        st->n_valid = g_nv; st->n_vignetted = g_nvig;\n"
        "        st->n_tir = g_ntir; st->n_missed = g_nmiss;\n"
        "        st->s0_hi = mean_x; st->s0_lo = 0.0f;\n"
        "        st->s1_hi = mean_y; st->s1_lo = 0.0f;\n"
        "        st->s2_hi = tm2.x; st->s2_lo = tm2.y;\n"
        "        st->s3_hi = topd2.x; st->s3_lo = topd2.y;\n"
        "        st->scale0 = (gm_xy > 1e15f) ? gm_xy : 1.0f;\n"
        "        st->scale1 = (gm_opd > 1e15f) ? gm_opd : 1.0f;\n"
        "        if (P.write_sum != 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "            float rms_s = (g_nv > 0u) ? (st->scale0 * sqrt(max(df_to_f(tm2) / float(g_nv), 0.0f))) : 0.0f;\n"
        "            float rms_o = (g_nv > 0u) ? (st->scale1 * sqrt(max(df_to_f(topd2) / float(g_nv), 0.0f))) : 0.0f;\n"
        "            sum_out[0] = rms_s; sum_out[1] = rms_o; sum_out[2] = float(g_nv); sum_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Pillar 5: Noll-Ordered Zernike Wavefront, Fraunhofer PSF & 2D MTF ---\n"
        "static inline float zern_synth_pt(uint n_modes, uint n_max, threadgroup const float *sc,\n"
        "                                  constant NollTbl &NT, float x, float y) {\n"
        "    const float r2 = fma(x, x, y * y);\n"
        "    float acc = 0.0f, cm = 1.0f, sm = 0.0f;\n"
        "    for (uint m = 0u; m <= n_max; m++) {\n"
        "        uint k_max = (n_max - m) >> 1u;\n"
        "        float p0 = 1.0f, p1 = fma(float(m + 2u), r2, -float(m + 1u));\n"
        "        float rc = 0.0f, rs = 0.0f;\n"
        "        for (uint k = 0u; k <= k_max; k++) {\n"
        "            float pk;\n"
        "            uint mk = m * 6u + k;\n"
        "            if (k == 0u) pk = p0;\n"
        "            else if (k == 1u) pk = p1;\n"
        "            else {\n"
        "                pk = fma(fma(NT.k1[mk], r2, NT.k2[mk]), p1, NT.k3[mk] * p0);\n"
        "                p0 = p1; p1 = pk;\n"
        "            }\n"
        "            int ic = NT.cos_idx[mk];\n"
        "            if (ic >= 0 && uint(ic) < n_modes) rc = fma(pk, sc[ic], rc);\n"
        "            int is = NT.sin_idx[mk];\n"
        "            if (is >= 0 && uint(is) < n_modes) rs = fma(pk, sc[is], rs);\n"
        "        }\n"
        "        acc = fma(rc, cm, acc);\n"
        "        if (m > 0u) acc = fma(rs, sm, acc);\n"
        "        float nc = fma(x, cm, -y * sm);\n"
        "        float ns = fma(y, cm, x * sm);\n"
        "        cm = nc; sm = ns;\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
        "\n"
        "static inline void zern_eval_all(uint n_modes, uint n_max, constant NollTbl &NT,\n"
        "                                 float x, float y, thread float *zv) {\n"
        "    const float r2 = fma(x, x, y * y);\n"
        "    float cm = 1.0f, sm = 0.0f;\n"
        "    for (uint m = 0u; m <= n_max; m++) {\n"
        "        uint k_max = (n_max - m) >> 1u;\n"
        "        float p0 = 1.0f, p1 = fma(float(m + 2u), r2, -float(m + 1u));\n"
        "        for (uint k = 0u; k <= k_max; k++) {\n"
        "            float pk;\n"
        "            uint mk = m * 6u + k;\n"
        "            if (k == 0u) pk = p0;\n"
        "            else if (k == 1u) pk = p1;\n"
        "            else {\n"
        "                pk = fma(fma(NT.k1[mk], r2, NT.k2[mk]), p1, NT.k3[mk] * p0);\n"
        "                p0 = p1; p1 = pk;\n"
        "            }\n"
        "            int ic = NT.cos_idx[mk];\n"
        "            if (ic >= 0 && uint(ic) < n_modes) zv[ic] = NT.norm_f[ic] * pk * cm;\n"
        "            int is = NT.sin_idx[mk];\n"
        "            if (is >= 0 && uint(is) < n_modes) zv[is] = NT.norm_f[is] * pk * sm;\n"
        "        }\n"
        "        float nc = fma(x, cm, -y * sm);\n"
        "        float ns = fma(y, cm, x * sm);\n"
        "        cm = nc; sm = ns;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float zern_synth_pt_fast(uint n_max,\n"
        "                                       threadgroup const float *sc_cos,\n"
        "                                       threadgroup const float *sc_sin,\n"
        "                                       constant NollTbl &NT, float x, float y) {\n"
        "    const float r2 = fma(x, x, y * y);\n"
        "    float acc = 0.0f, cm = 1.0f, sm = 0.0f;\n"
        "    for (uint m = 0u; m <= n_max; m++) {\n"
        "        uint k_max = (n_max - m) >> 1u;\n"
        "        uint mk0 = m * 6u;\n"
        "        float p0 = 1.0f;\n"
        "        float rc = sc_cos[mk0], rs = sc_sin[mk0];\n"
        "        if (k_max >= 1u) {\n"
        "            float p1 = fma(float(m + 2u), r2, -float(m + 1u));\n"
        "            rc = fma(p1, sc_cos[mk0 + 1u], rc);\n"
        "            rs = fma(p1, sc_sin[mk0 + 1u], rs);\n"
        "            for (uint k = 2u; k <= k_max; k++) {\n"
        "                uint mk = mk0 + k;\n"
        "                float pk = fma(fma(NT.k1[mk], r2, NT.k2[mk]), p1, NT.k3[mk] * p0);\n"
        "                p0 = p1; p1 = pk;\n"
        "                rc = fma(pk, sc_cos[mk], rc);\n"
        "                rs = fma(pk, sc_sin[mk], rs);\n"
        "            }\n"
        "        }\n"
        "        acc = fma(rc, cm, acc);\n"
        "        if (m > 0u) acc = fma(rs, sm, acc);\n"
        "        float nc = fma(x, cm, -y * sm);\n"
        "        float ns = fma(y, cm, x * sm);\n"
        "        cm = nc; sm = ns;\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
        "\n"
        "kernel void opt_zern_pupil_stats(\n"
        "    device const float *pupil_amp [[buffer(0)]],\n"
        "    device const float *primary_in [[buffer(1)]],\n"
        "    device OptState *st [[buffer(2)]],\n"
        "    constant PZern &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sbuf[OPT_RED_TG];\n"
        "    threadgroup float mbuf[OPT_RED_TG];\n"
        "    threadgroup uint cbuf[OPT_RED_TG];\n"
        "    const uint hw = P.ny * P.nx;\n"
        "    bool bad_nf = false, bad_rng = false;\n"
        "    const uint p_cnt = (P.mode == 1u) ? (P.batch * hw) : (P.batch * P.n_modes);\n"
        "    const ulong p_off = (P.mode == 1u) ? (ulong(P.b_start) * ulong(hw)) : (ulong(P.b_start) * ulong(P.n_modes));\n"
        "    for (uint i = tid; i < p_cnt; i += OPT_RED_TG) {\n"
        "        if (!isfinite(primary_in[p_off + i])) bad_nf = true;\n"
        "    }\n"
        "    if (P.has_pupil == 0u) {\n"
        "        if (bad_nf) mark_nf(st);\n"
        "        uint np = 0u;\n"
        "        const float r_pix = 1.0f / P.inv_r;\n"
        "        for (uint y = tid; y < P.ny; y += OPT_RED_TG) {\n"
        "            float yc = (float(y) - P.hy) * P.inv_r;\n"
        "            float y2 = yc * yc;\n"
        "            if (y2 > 1.0f) continue;\n"
        "            float dx = sqrt(max(1.0f - y2, 0.0f)) * r_pix;\n"
        "            int x0 = max(0, int(floor(P.hx - dx)) - 1);\n"
        "            int x1 = min(int(P.nx) - 1, int(ceil(P.hx + dx)) + 1);\n"
        "            while (x0 <= x1) {\n"
        "                float xc = (float(x0) - P.hx) * P.inv_r;\n"
        "                if (fma(xc, xc, y2) <= 1.0f) break;\n"
        "                x0++;\n"
        "            }\n"
        "            while (x1 >= x0) {\n"
        "                float xc = (float(x1) - P.hx) * P.inv_r;\n"
        "                if (fma(xc, xc, y2) <= 1.0f) break;\n"
        "                x1--;\n"
        "            }\n"
        "            if (x1 >= x0) np += uint(x1 - x0 + 1);\n"
        "        }\n"
        "        uint g_np = tg_u32_sum(np, tid, cbuf);\n"
        "        if (tid == 0u) {\n"
        "            float2 dfn = df_from_u32(g_np);\n"
        "            st->zern_npup = g_np;\n"
        "            st->scale0 = 1.0f;\n"
        "            st->zern_sum_a_hi = dfn.x; st->zern_sum_a_lo = dfn.y;\n"
        "            st->zern_sum_a2_hi = dfn.x; st->zern_sum_a2_lo = dfn.y;\n"
        "            if ((P.want_psf != 0u || P.want_mtf != 0u) && g_np == 0u) mark_rng(st);\n"
        "            if (P.mode == 1u && g_np < P.n_modes) mark_rng(st);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    const uint px_mask = P.nx - 1u;\n"
        "    const uint px_sh = ctz(P.nx);\n"
        "    float amx = 0.0f;\n"
        "    for (uint i = tid; i < hw; i += OPT_RED_TG) {\n"
        "        float a = pupil_amp[i];\n"
        "        if (!isfinite(a)) bad_nf = true;\n"
        "        else if (a < 0.0f) bad_rng = true;\n"
        "        else amx = max(amx, a);\n"
        "    }\n"
        "    if (bad_nf) mark_nf(st);\n"
        "    if (bad_rng) mark_rng(st);\n"
        "    float gamx = tg_fmax(amx, tid, mbuf);\n"
        "    float inv_a = (gamx > 1e15f) ? (1.0f / gamx) : 1.0f;\n"
        "    float2 sa = float2(0.0f), sa2 = float2(0.0f);\n"
        "    uint np = 0u;\n"
        "    for (uint i = tid; i < hw; i += OPT_RED_TG) {\n"
        "        uint y = i >> px_sh, x = i & px_mask;\n"
        "        float a = pupil_amp[i];\n"
        "        float xc = (float(x) - P.hx) * P.inv_r;\n"
        "        float yc = (float(y) - P.hy) * P.inv_r;\n"
        "        if (fma(xc, xc, yc * yc) <= 1.0f && isfinite(a) && a > 0.0f) {\n"
        "            np++;\n"
        "            float sc_a = a * inv_a;\n"
        "            sa = df_add_f(sa, sc_a);\n"
        "            sa2 = df_add_f(sa2, sc_a * sc_a);\n"
        "        }\n"
        "    }\n"
        "    float2 tsa = tg_df_sum(sa, tid, sbuf);\n"
        "    float2 tsa2 = tg_df_sum(sa2, tid, sbuf);\n"
        "    uint g_np = tg_u32_sum(np, tid, cbuf);\n"
        "    if (tid == 0u) {\n"
        "        st->zern_npup = g_np;\n"
        "        st->scale0 = (gamx > 1e15f) ? gamx : 1.0f;\n"
        "        st->zern_sum_a_hi = tsa.x; st->zern_sum_a_lo = tsa.y;\n"
        "        st->zern_sum_a2_hi = tsa2.x; st->zern_sum_a2_lo = tsa2.y;\n"
        "        if ((P.want_psf != 0u || P.want_mtf != 0u) && (df_to_f(tsa) <= 0.0f || df_to_f(tsa2) <= 0.0f)) {\n"
        "            mark_rng(st);\n"
        "        }\n"
        "        if (P.mode == 1u && g_np < P.n_modes) mark_rng(st);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1-TG Gram build + 48-bit TwoSum Cholesky factorization (J <= 66)\n"
        "kernel void opt_zern_gram_chol(\n"
        "    device const float *pupil_amp [[buffer(0)]],\n"
        "    device float2 *gram_L [[buffer(1)]],\n"
        "    constant NollTbl &NT [[buffer(2)]],\n"
        "    device OptState *st [[buffer(3)]],\n"
        "    constant PZern &P [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint J = P.n_modes, hw = P.ny * P.nx;\n"
        "    const uint jj = J * J;\n"
        "    // Zero gram_L\n"
        "    for (uint i = tid; i < jj; i += OPT_RED_TG) gram_L[i] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    const uint n_pairs = (J * (J + 1u)) >> 1u;\n"
        "    threadgroup float zv_sm[32][66];\n"
        "    threadgroup uint n_tile_sm[1];\n"
        "    threadgroup float2 g_sm[2211];\n"
        "    for (uint p = tid; p < n_pairs; p += OPT_RED_TG) g_sm[p] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cur = 0u;\n"
        "    while (cur < hw) {\n"
        "        if (tid == 0u) {\n"
        "            uint cnt = 0u;\n"
        "            while (cur < hw && cnt < 32u) {\n"
        "                uint y = cur / P.nx, x = cur - y * P.nx;\n"
        "                float xc = (float(x) - P.hx) * P.inv_r;\n"
        "                float yc = (float(y) - P.hy) * P.inv_r;\n"
        "                if (fma(xc, xc, yc * yc) <= 1.0f && (P.has_pupil == 0u || pupil_amp[cur] > 0.0f)) {\n"
        "                    zv_sm[cnt][0] = xc; zv_sm[cnt][1] = yc;\n"
        "                    cnt++;\n"
        "                }\n"
        "                cur++;\n"
        "            }\n"
        "            n_tile_sm[0] = cnt;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = n_tile_sm[0];\n"
        "        if (cnt == 0u) break;\n"
        "        if (tid < cnt) {\n"
        "            float xc = zv_sm[tid][0], yc = zv_sm[tid][1];\n"
        "            float zv[66];\n"
        "            zern_eval_all(J, P.n_max, NT, xc, yc, zv);\n"
        "            for (uint j = 0u; j < J; j++) zv_sm[tid][j] = zv[j];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint p = tid; p < n_pairs; p += OPT_RED_TG) {\n"
        "            // Recover (r, c) from triangular index p = r*(r+1)/2 + c\n"
        "            uint r = uint(floor(0.5f * (sqrt(8.0f * float(p) + 1.0f) - 1.0f)));\n"
        "            while ((r + 1u) * (r + 2u) / 2u <= p) r++;\n"
        "            while (r * (r + 1u) / 2u > p) r--;\n"
        "            uint c = p - (r * (r + 1u)) / 2u;\n"
        "            float2 acc = g_sm[p];\n"
        "            for (uint k = 0u; k < cnt; k++) {\n"
        "                acc = df_add(acc, df_two_prod(zv_sm[k][r], zv_sm[k][c]));\n"
        "            }\n"
        "            g_sm[p] = acc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            // cur was updated only on tid==0; broadcast via n_tile_sm\n"
        "            n_tile_sm[0] = cur;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cur = n_tile_sm[0];\n"
        "    }\n"
        "    // Copy lower triangle into gram_L and run 48-bit Cholesky on tid 0\n"
        "    for (uint p = tid; p < n_pairs; p += OPT_RED_TG) {\n"
        "        uint r = uint(floor(0.5f * (sqrt(8.0f * float(p) + 1.0f) - 1.0f)));\n"
        "        while ((r + 1u) * (r + 2u) / 2u <= p) r++;\n"
        "        while (r * (r + 1u) / 2u > p) r--;\n"
        "        uint c = p - (r * (r + 1u)) / 2u;\n"
        "        gram_L[r * J + c] = g_sm[p];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float dmax = 0.0f;\n"
        "        for (uint i = 0u; i < J; i++) {\n"
        "            float d = df_to_f(gram_L[i * J + i]);\n"
        "            if (!isfinite(d) || d <= 0.0f) { mark_rng(st); return; }\n"
        "            dmax = max(dmax, d);\n"
        "        }\n"
        "        float tol = 1e-12f * dmax;\n"
        "        for (uint i = 0u; i < J; i++) {\n"
        "            for (uint j = 0u; j <= i; j++) {\n"
        "                float2 s = gram_L[i * J + j];\n"
        "                for (uint k = 0u; k < j; k++) {\n"
        "                    s = df_sub(s, df_mul(gram_L[i * J + k], gram_L[j * J + k]));\n"
        "                }\n"
        "                if (i == j) {\n"
        "                    if (!isfinite(s.x) || df_to_f(s) <= tol) { mark_rng(st); return; }\n"
        "                    gram_L[i * J + i] = df_sqrt(s);\n"
        "                } else {\n"
        "                    gram_L[i * J + j] = df_div(s, gram_L[j * J + j]);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_zern_fit_solve(\n"
        "    device const float *wf_in [[buffer(0)]],\n"
        "    device const float *pupil_amp [[buffer(1)]],\n"
        "    device const float2 *gram_L [[buffer(2)]],\n"
        "    device float *coeffs_out [[buffer(3)]],\n"
        "    constant NollTbl &NT [[buffer(4)]],\n"
        "    device OptState *st [[buffer(5)]],\n"
        "    constant PZern &P [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u || tgid >= P.batch) return;\n"
        "    const uint J = P.n_modes, hw = P.ny * P.nx;\n"
        "    device const float *wb = wf_in + ulong(P.b_start + tgid) * ulong(hw);\n"
        "    device float *co = coeffs_out + ulong(P.b_start + tgid) * ulong(J);\n"
        "    threadgroup float2 rhs_sm[66];\n"
        "    threadgroup float zv_sm[64][66];\n"
        "    threadgroup float w_sm[64];\n"
        "    threadgroup uint n_tile_sm[1];\n"
        "    if (tid < J) rhs_sm[tid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cur = 0u;\n"
        "    while (cur < hw) {\n"
        "        if (tid == 0u) {\n"
        "            uint cnt = 0u;\n"
        "            while (cur < hw && cnt < 64u) {\n"
        "                uint y = cur / P.nx, x = cur - y * P.nx;\n"
        "                float xc = (float(x) - P.hx) * P.inv_r;\n"
        "                float yc = (float(y) - P.hy) * P.inv_r;\n"
        "                if (fma(xc, xc, yc * yc) <= 1.0f && (P.has_pupil == 0u || pupil_amp[cur] > 0.0f)) {\n"
        "                    zv_sm[cnt][0] = xc; zv_sm[cnt][1] = yc; w_sm[cnt] = wb[cur];\n"
        "                    cnt++;\n"
        "                }\n"
        "                cur++;\n"
        "            }\n"
        "            n_tile_sm[0] = cnt;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = n_tile_sm[0];\n"
        "        if (cnt == 0u) break;\n"
        "        if (tid < cnt) {\n"
        "            float xc = zv_sm[tid][0], yc = zv_sm[tid][1];\n"
        "            float zv[66];\n"
        "            zern_eval_all(J, P.n_max, NT, xc, yc, zv);\n"
        "            for (uint j = 0u; j < J; j++) zv_sm[tid][j] = zv[j];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < J) {\n"
        "            float2 acc = rhs_sm[tid];\n"
        "            for (uint k = 0u; k < cnt; k++) acc = df_add(acc, df_two_prod(zv_sm[k][tid], w_sm[k]));\n"
        "            rhs_sm[tid] = acc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) n_tile_sm[0] = cur;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cur = n_tile_sm[0];\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float2 xsol[66];\n"
        "        for (uint i = 0u; i < J; i++) {\n"
        "            float2 s = rhs_sm[i];\n"
        "            for (uint k = 0u; k < i; k++) s = df_sub(s, df_mul(gram_L[i * J + k], xsol[k]));\n"
        "            xsol[i] = df_div(s, gram_L[i * J + i]);\n"
        "        }\n"
        "        for (int i = int(J) - 1; i >= 0; i--) {\n"
        "            float2 s = xsol[i];\n"
        "            for (uint k = uint(i) + 1u; k < J; k++) s = df_sub(s, df_mul(gram_L[k * J + uint(i)], xsol[k]));\n"
        "            xsol[i] = df_div(s, gram_L[uint(i) * J + uint(i)]);\n"
        "        }\n"
        "        bool bad = false;\n"
        "        for (uint j = 0u; j < J; j++) {\n"
        "            float v = df_to_f(xsol[j]);\n"
        "            if (!isfinite(v)) bad = true;\n"
        "            co[j] = v;\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Zernike synthesis (or FIT wf_in load) + optional wf_out + forward row FFT -> F\n"
        "kernel void opt_zern_synth_row_fwd(\n"
        "    device const float *coeffs_in [[buffer(0)]],\n"
        "    device const float *wf_in [[buffer(1)]],\n"
        "    device const float *pupil_amp [[buffer(2)]],\n"
        "    device float *wf_out [[buffer(3)]],\n"
        "    device float2 *F [[buffer(4)]],\n"
        "    device const float2 *tw_all [[buffer(5)]],\n"
        "    constant NollTbl &NT [[buffer(6)]],\n"
        "    device OptState *st [[buffer(7)]],\n"
        "    constant PZern &P [[buffer(8)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    threadgroup float sc_cos[66];\n"
        "    threadgroup float sc_sin[66];\n"
        "    const uint T = T2.x, R = P.k_per_tg, t_row = T / R;\n"
        "    const uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    const uint y = tgid.x * R + rl, b = tgid.y;\n"
        "    const uint nx = P.nx, ny = P.ny;\n"
        "    const uint base = rl * nx;\n"
        "    const bool act = (y < ny && b < P.batch);\n"
        "    if (P.mode != 1u && b < P.batch && tid < 66u) {\n"
        "        ulong cb = ulong(P.b_start + b) * ulong(P.n_modes);\n"
        "        int ic = NT.cos_idx[tid];\n"
        "        int is = NT.sin_idx[tid];\n"
        "        sc_cos[tid] = (ic >= 0 && uint(ic) < P.n_modes) ? (coeffs_in[cb + uint(ic)] * NT.norm_f[ic]) : 0.0f;\n"
        "        sc_sin[tid] = (is >= 0 && uint(is) < P.n_modes) ? (coeffs_in[cb + uint(is)] * NT.norm_f[is]) : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const ulong row_f = (ulong(b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    const ulong row_ext = (ulong(P.b_start + b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    const bool center_psf = (P.flags & 1u) == 0u;\n"
        "    const bool do_fft = (P.want_psf != 0u || P.want_mtf != 0u);\n"
        "    bool bad = false;\n"
        "    if (act && st->err_flags == 0u) {\n"
        "        float yc = (float(y) - P.hy) * P.inv_r;\n"
        "        float y2 = yc * yc;\n"
        "        ulong a_row = ulong(y) * ulong(nx);\n"
        "        for (uint x = t; x < nx; x += t_row) {\n"
        "            float xc = (float(x) - P.hx) * P.inv_r;\n"
        "            bool in_pup = (fma(xc, xc, y2) <= 1.0f);\n"
        "            float wv = 0.0f;\n"
        "            if (P.mode == 1u) {\n"
        "                wv = in_pup ? wf_in[row_ext + x] : 0.0f;\n"
        "            } else if (in_pup) {\n"
        "                wv = zern_synth_pt_fast(P.n_max, sc_cos, sc_sin, NT, xc, yc);\n"
        "            }\n"
        "            if (!isfinite(wv)) bad = true;\n"
        "            if (P.want_wf != 0u) wf_out[row_ext + x] = wv;\n"
        "            if (do_fft) {\n"
        "                float2 pf = float2(0.0f);\n"
        "                if (in_pup) {\n"
        "                    float a = (P.has_pupil != 0u) ? pupil_amp[a_row + x] : 1.0f;\n"
        "                    if (center_psf && (((x + y) & 1u) != 0u)) a = -a;\n"
        "                    float f = wv - rint(wv);\n"
        "                    float cs; float sn = sincos(OPT_TWO_PI * f, cs);\n"
        "                    pf = float2(a * cs, a * sn);\n"
        "                }\n"
        "                sm[base + swz16(x)] = pf;\n"
        "            }\n"
        "        }\n"
        "    } else if (do_fft) {\n"
        "        for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    if (!do_fft) return;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device const float2 *tw = tw_all + P.tw_x_off;\n"
        "    fft_c2c_sm(sm, base, nx, t, tw, false);\n"
        "    if (act) {\n"
        "        for (uint x = t; x < nx; x += t_row) F[row_f + x] = sm[base + swz16(x)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused col FFT -> normalized PSF -> optional MTF col FFT in SRAM\n"
        "kernel void opt_zern_col_psf_mtf(\n"
        "    device float2 *F [[buffer(0)]],\n"
        "    device float *psf_out [[buffer(1)]],\n"
        "    device const float2 *tw_all [[buffer(2)]],\n"
        "    device OptState *st [[buffer(3)]],\n"
        "    constant PZern &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x, K = P.k_per_tg, t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u), t = tid / K;\n"
        "    const uint col = tgid.x * K + cl, b = tgid.y;\n"
        "    const uint ny = P.ny, nx = P.nx;\n"
        "    const bool act = (b < P.batch && col < nx);\n"
        "    const ulong slice = ulong(ny) * ulong(nx);\n"
        "    device float2 *Fb = F + ulong(b) * slice;\n"
        "    device float *Pb = psf_out + ulong(P.b_start + b) * slice;\n"
        "    device const float2 *tw = tw_all + P.tw_y_off;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = Fb[ulong(y) * nx + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[col_idx(y, cl, K, ny)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm_col(sm, cl, K, ny, t, tw, false);\n"
        "    bool bad = false;\n"
        "    if (act && st->err_flags == 0u) {\n"
        "        float sa = df_to_f(float2(st->zern_sum_a_hi, st->zern_sum_a_lo));\n"
        "        float inv_a_sc = (st->scale0 > 0.0f) ? (1.0f / st->scale0) : 1.0f;\n"
        "        float inv_sa = (sa > 0.0f) ? (1.0f / sa) : 0.0f;\n"
        "        for (uint q = t; q < ny; q += t_col) {\n"
        "            uint ci = col_idx(q, cl, K, ny);\n"
        "            float2 v = (sm[ci] * inv_a_sc) * inv_sa;\n"
        "            float pv = fma(v.x, v.x, v.y * v.y);\n"
        "            if (!isfinite(pv)) bad = true;\n"
        "            if (P.want_psf != 0u) Pb[ulong(q) * nx + col] = pv;\n"
        "            if (P.want_mtf != 0u) sm[ci] = float2(pv, 0.0f);\n"
        "        }\n"
        "    } else if (P.want_mtf != 0u) {\n"
        "        for (uint q = t; q < ny; q += t_col) sm[col_idx(q, cl, K, ny)] = float2(0.0f);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    if (P.want_mtf != 0u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm_col(sm, cl, K, ny, t, tw, false);\n"
        "        if (act) {\n"
        "            for (uint y = t; y < ny; y += t_col) Fb[ulong(y) * nx + col] = sm[col_idx(y, cl, K, ny)];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void opt_zern_mtf_row(\n"
        "    device const float2 *F [[buffer(0)]],\n"
        "    device float *mtf_out [[buffer(1)]],\n"
        "    device const float2 *tw_all [[buffer(2)]],\n"
        "    device OptState *st [[buffer(3)]],\n"
        "    constant PZern &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x, R = P.k_per_tg, t_row = T / R;\n"
        "    const uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    const uint y = tgid.x * R + rl, b = tgid.y;\n"
        "    const uint nx = P.nx, ny = P.ny;\n"
        "    const uint base = rl * nx;\n"
        "    const bool act = (y < ny && b < P.batch);\n"
        "    const ulong row_f = (ulong(b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    const ulong row_ext = (ulong(P.b_start + b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    device const float2 *tw = tw_all + P.tw_x_off;\n"
        "    if (act) {\n"
        "        for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = F[row_f + x];\n"
        "    } else {\n"
        "        for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, nx, t, tw, false);\n"
        "    bool bad = false;\n"
        "    if (act && st->err_flags == 0u) {\n"
        "        float2 sa = float2(st->zern_sum_a_hi, st->zern_sum_a_lo);\n"
        "        float2 sa2 = float2(st->zern_sum_a2_hi, st->zern_sum_a2_lo);\n"
        "        float2 ideal = df_mul(sa, sa);\n"
        "        float2 dc = df_div(df_mul(df_from_u32(ny * nx), sa2), ideal);\n"
        "        float inv_dc = (df_to_f(dc) > 0.0f) ? (1.0f / df_to_f(dc)) : 0.0f;\n"
        "        for (uint x = t; x < nx; x += t_row) {\n"
        "            float2 v = sm[base + swz16(x)];\n"
        "            float mag = fast_hypot2(v.x, v.y) * inv_dc;\n"
        "            if (!isfinite(mag)) bad = true;\n"
        "            mtf_out[row_ext + x] = mag;\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "kernel void opt_zern_summary(\n"
        "    device const float *coeffs_in [[buffer(0)]],\n"
        "    device const float *wf_src [[buffer(1)]],\n"
        "    device const float *pupil_amp [[buffer(2)]],\n"
        "    device const float *psf_out [[buffer(3)]],\n"
        "    constant NollTbl &NT [[buffer(4)]],\n"
        "    device OptState *st [[buffer(5)]],\n"
        "    device float *sum_out [[buffer(6)]],\n"
        "    constant PZern &P [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sbuf[OPT_RED_TG];\n"
        "    threadgroup float mbuf[OPT_RED_TG];\n"
        "    threadgroup float sc_sm[66];\n"
        "    const uint hw = P.ny * P.nx;\n"
        "    float2 st_tot = float2(0.0f), rms_tot = float2(0.0f), ps_tot = float2(0.0f);\n"
        "    const bool ok = (st->err_flags == 0u);\n"
        "    const float sa = df_to_f(float2(st->zern_sum_a_hi, st->zern_sum_a_lo));\n"
        "    const float inv_a_sc = (st->scale0 > 0.0f) ? (1.0f / st->scale0) : 1.0f;\n"
        "    for (uint b = 0u; b < P.batch && ok; b++) {\n"
        "        if (P.mode != 1u && P.want_wf == 0u && tid < P.n_modes) {\n"
        "            sc_sm[tid] = coeffs_in[ulong(P.b_start + b) * ulong(P.n_modes) + tid] * NT.norm_f[tid];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        ulong b_off = ulong(P.b_start + b) * ulong(hw);\n"
        "        float2 wsum = float2(0.0f);\n"
        "        float pk = 0.0f;\n"
        "        float2 psum = float2(0.0f);\n"
        "        for (uint i = tid; i < hw; i += OPT_RED_TG) {\n"
        "            uint y = i / P.nx, x = i - y * P.nx;\n"
        "            float xc = (float(x) - P.hx) * P.inv_r;\n"
        "            float yc = (float(y) - P.hy) * P.inv_r;\n"
        "            if (fma(xc, xc, yc * yc) <= 1.0f) {\n"
        "                float a = ((P.has_pupil != 0u) ? pupil_amp[i] : 1.0f) * inv_a_sc;\n"
        "                if (a > 0.0f) {\n"
        "                    float wv = (P.mode == 1u || P.want_wf != 0u)\n"
        "                                   ? wf_src[b_off + i]\n"
        "                                   : zern_synth_pt(P.n_modes, P.n_max, sc_sm, NT, xc, yc);\n"
        "                    wsum = df_add_f(wsum, a * wv);\n"
        "                }\n"
        "            }\n"
        "            if (P.want_psf != 0u) {\n"
        "                float pv = psf_out[b_off + i];\n"
        "                if (isfinite(pv)) { pk = max(pk, pv); psum = df_add_f(psum, pv); }\n"
        "            }\n"
        "        }\n"
        "        float2 twsum = tg_df_sum(wsum, tid, sbuf);\n"
        "        float gpk = tg_fmax(pk, tid, mbuf);\n"
        "        float2 tpsum = tg_df_sum(psum, tid, sbuf);\n"
        "        float wmean = (sa > 0.0f) ? (df_to_f(twsum) / sa) : 0.0f;\n"
        "        float dmx = 0.0f;\n"
        "        for (uint i = tid; i < hw; i += OPT_RED_TG) {\n"
        "            uint y = i / P.nx, x = i - y * P.nx;\n"
        "            float xc = (float(x) - P.hx) * P.inv_r;\n"
        "            float yc = (float(y) - P.hy) * P.inv_r;\n"
        "            if (fma(xc, xc, yc * yc) <= 1.0f) {\n"
        "                float a = ((P.has_pupil != 0u) ? pupil_amp[i] : 1.0f) * inv_a_sc;\n"
        "                if (a > 0.0f) {\n"
        "                    float wv = (P.mode == 1u || P.want_wf != 0u)\n"
        "                                   ? wf_src[b_off + i]\n"
        "                                   : zern_synth_pt(P.n_modes, P.n_max, sc_sm, NT, xc, yc);\n"
        "                    dmx = max(dmx, fabs(wv - wmean));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float gdmx = tg_fmax(dmx, tid, mbuf);\n"
        "        float inv_d = (gdmx > 1e15f) ? (1.0f / gdmx) : 1.0f;\n"
        "        float sc_d = (gdmx > 1e15f) ? gdmx : 1.0f;\n"
        "        float2 wvar = float2(0.0f);\n"
        "        for (uint i = tid; i < hw; i += OPT_RED_TG) {\n"
        "            uint y = i / P.nx, x = i - y * P.nx;\n"
        "            float xc = (float(x) - P.hx) * P.inv_r;\n"
        "            float yc = (float(y) - P.hy) * P.inv_r;\n"
        "            if (fma(xc, xc, yc * yc) <= 1.0f) {\n"
        "                float a = ((P.has_pupil != 0u) ? pupil_amp[i] : 1.0f) * inv_a_sc;\n"
        "                if (a > 0.0f) {\n"
        "                    float wv = (P.mode == 1u || P.want_wf != 0u)\n"
        "                                   ? wf_src[b_off + i]\n"
        "                                   : zern_synth_pt(P.n_modes, P.n_max, sc_sm, NT, xc, yc);\n"
        "                    float d = (wv - wmean) * inv_d;\n"
        "                    wvar = df_add_f(wvar, a * d * d);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float2 twvar = tg_df_sum(wvar, tid, sbuf);\n"
        "        if (tid == 0u) {\n"
        "            st_tot = df_add_f(st_tot, gpk);\n"
        "            rms_tot = df_add_f(rms_tot, (sa > 0.0f) ? (sc_d * sqrt(max(df_to_f(twvar) / sa, 0.0f))) : 0.0f);\n"
        "            ps_tot = df_add(ps_tot, tpsum);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->s0_hi = st_tot.x;  st->s0_lo = st_tot.y;\n"
        "        st->s1_hi = rms_tot.x; st->s1_lo = rms_tot.y;\n"
        "        st->s2_hi = ps_tot.x;  st->s2_lo = ps_tot.y;\n"
        "        if (P.write_sum != 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "            float inv_b = 1.0f / float(P.batch);\n"
        "            sum_out[0] = df_to_f(st_tot) * inv_b;\n"
        "            sum_out[1] = df_to_f(rms_tot) * inv_b;\n"
        "            sum_out[2] = df_to_f(ps_tot) * inv_b;\n"
        "            sum_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Library (MTLMathModeSafe), Twiddles & Noll Table
// ---------------------------------------------------------------------------

typedef struct optics_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> tw_c2c;
    id<MTLBuffer> noll_tbl;
    id<MTLBuffer> ro_dummy;
    uint32_t tw_off[12];

    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> transpose_c2c;
    id<MTLComputePipelineState> prop_row;
    id<MTLComputePipelineState> prop_col_fused;
    id<MTLComputePipelineState> prop_col_fresnel_single;
    id<MTLComputePipelineState> prop_summary;
    id<MTLComputePipelineState> pr_row_init;
    id<MTLComputePipelineState> pr_col_fourier;
    id<MTLComputePipelineState> pr_row_obj;
    id<MTLComputePipelineState> pr_summary;
    id<MTLComputePipelineState> epie_init_val;
    id<MTLComputePipelineState> epie_row_exit_fwd;
    id<MTLComputePipelineState> epie_col_fourier;
    id<MTLComputePipelineState> epie_row_dpsi;
    id<MTLComputePipelineState> epie_obj_gather;
    id<MTLComputePipelineState> epie_prb_gather;
    id<MTLComputePipelineState> epie_apply_upd;
    id<MTLComputePipelineState> epie_reset_dmax;
    id<MTLComputePipelineState> epie_finalize;
    id<MTLComputePipelineState> rt_val_chief;
    id<MTLComputePipelineState> rt_trace;
    id<MTLComputePipelineState> rt_summary;
    id<MTLComputePipelineState> zern_pupil_stats;
    id<MTLComputePipelineState> zern_gram_chol;
    id<MTLComputePipelineState> zern_fit_solve;
    id<MTLComputePipelineState> zern_synth_row_fwd;
    id<MTLComputePipelineState> zern_col_psf_mtf;
    id<MTLComputePipelineState> zern_mtf_row;
    id<MTLComputePipelineState> zern_summary;
} optics_gpu_cache;

static pthread_mutex_t g_opt_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static optics_gpu_cache *g_opt_caches[8];
static size_t g_opt_cache_count = 0u;

static void free_optics_cache(optics_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    c->tw_c2c = nil;
    c->noll_tbl = nil;
    c->ro_dummy = nil;
    c->zero_u32 = nil;
    c->transpose_c2c = nil;
    c->prop_row = nil;
    c->prop_col_fused = nil;
    c->prop_col_fresnel_single = nil;
    c->prop_summary = nil;
    c->pr_row_init = nil;
    c->pr_col_fourier = nil;
    c->pr_row_obj = nil;
    c->pr_summary = nil;
    c->epie_init_val = nil;
    c->epie_row_exit_fwd = nil;
    c->epie_col_fourier = nil;
    c->epie_row_dpsi = nil;
    c->epie_obj_gather = nil;
    c->epie_prb_gather = nil;
    c->epie_apply_upd = nil;
    c->epie_reset_dmax = nil;
    c->epie_finalize = nil;
    c->rt_val_chief = nil;
    c->rt_trace = nil;
    c->rt_summary = nil;
    c->zern_pupil_stats = nil;
    c->zern_gram_chol = nil;
    c->zern_fit_solve = nil;
    c->zern_synth_row_fwd = nil;
    c->zern_col_psf_mtf = nil;
    c->zern_mtf_row = nil;
    c->zern_summary = nil;
    free(c);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "missing Metal function %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg && msz > 0u) {
        snprintf(msg, msz, "pipeline %s failed: %s", name.UTF8String,
                 err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static void fill_gpu_noll_tbl(gpu_noll_tbl *nt)
{
    for (uint32_t m = 0u; m <= 10u; m++) {
        for (uint32_t k = 0u; k < 6u; k++) {
            uint32_t mk = m * 6u + k;
            nt->cos_idx[mk] = -1;
            nt->sin_idx[mk] = -1;
            nt->k1[mk] = 0.0f;
            nt->k2[mk] = 0.0f;
            nt->k3[mk] = 0.0f;
            uint32_t n = m + 2u * k;
            if (k >= 2u && n <= 10u) {
                double nd = (double)n, md = (double)m;
                double den = (nd - 2.0) * (nd + md) * (nd - md);
                nt->k1[mk] =
                    (float)((4.0 * nd * (nd - 1.0) * (nd - 2.0)) / den);
                nt->k2[mk] = (float)((-2.0 * (nd - 1.0) *
                                      (nd * (nd - 2.0) + md * md)) /
                                     den);
                nt->k3[mk] =
                    (float)((-nd * (nd + md - 2.0) * (nd - md - 2.0)) / den);
            }
        }
    }
    uint32_t j = 1u;
    for (uint32_t n = 0u; n <= 10u; n++) {
        for (uint32_t m = (n & 1u); m <= n; m += 2u) {
            uint32_t k = (n - m) >> 1u;
            uint32_t mk = m * 6u + k;
            if (m == 0u) {
                nt->norm_f[j - 1u] = (float)sqrt((double)(n + 1u));
                nt->cos_idx[mk] = (int32_t)(j - 1u);
                j++;
            } else {
                float norm = (float)sqrt(2.0 * (double)(n + 1u));
                for (uint32_t t = 0u; t < 2u; t++) {
                    nt->norm_f[j - 1u] = norm;
                    if ((j & 1u) != 0u) {
                        nt->sin_idx[mk] = (int32_t)(j - 1u);
                    } else {
                        nt->cos_idx[mk] = (int32_t)(j - 1u);
                    }
                    j++;
                }
            }
        }
    }
}

static optics_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                            size_t msz)
{
    pthread_mutex_lock(&g_opt_cache_lock);
    for (size_t i = 0u; i < g_opt_cache_count; i++) {
        if (g_opt_caches[i] != NULL && g_opt_caches[i]->dev == dev) {
            optics_gpu_cache *hit = g_opt_caches[i];
            pthread_mutex_unlock(&g_opt_cache_lock);
            return hit;
        }
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@", optics_msl_part1(),
                                               optics_msl_part2()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_opt_cache_lock);
        return NULL;
    }

    optics_gpu_cache *c = (optics_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for optics GPU cache");
        pthread_mutex_unlock(&g_opt_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;

    c->tw_c2c = [dev newBufferWithLength:OPTICS_TW_C2C_TOTAL * 2u *
                                         sizeof(float)
                                 options:MTLResourceStorageModeShared];
    c->noll_tbl = [dev newBufferWithLength:sizeof(gpu_noll_tbl)
                                   options:MTLResourceStorageModeShared];
    c->ro_dummy = [dev newBufferWithLength:64u
                                   options:MTLResourceStorageModeShared];
    if (c->tw_c2c == nil || c->noll_tbl == nil || c->ro_dummy == nil) {
        free_optics_cache(c);
        set_msg(msg, msz, "failed to allocate optics constant buffers");
        pthread_mutex_unlock(&g_opt_cache_lock);
        return NULL;
    }
    memset(c->ro_dummy.contents, 0, 64u);
    float *tc = (float *)c->tw_c2c.contents;
    uint32_t off = 0u;
    for (uint32_t p = 2u; p <= 11u; p++) {
        uint32_t m = 1u << p;
        c->tw_off[p] = off;
        for (uint32_t k = 0u; k < m; k++) {
            double ang = -OPTICS_GPU_TWO_PI * (double)k / (double)m;
            tc[2u * (off + k) + 0u] = (float)cos(ang);
            tc[2u * (off + k) + 1u] = (float)sin(ang);
        }
        off += m;
    }
    fill_gpu_noll_tbl((gpu_noll_tbl *)c->noll_tbl.contents);

    c->zero_u32 = make_pso(dev, lib, @"opt_zero_u32", msg, msz);
    c->transpose_c2c = make_pso(dev, lib, @"opt_transpose_c2c", msg, msz);
    c->prop_row = make_pso(dev, lib, @"opt_prop_row", msg, msz);
    c->prop_col_fused = make_pso(dev, lib, @"opt_prop_col_fused", msg, msz);
    c->prop_col_fresnel_single =
        make_pso(dev, lib, @"opt_prop_col_fresnel_single", msg, msz);
    c->prop_summary = make_pso(dev, lib, @"opt_prop_summary", msg, msz);
    c->pr_row_init = make_pso(dev, lib, @"opt_pr_row_init", msg, msz);
    c->pr_col_fourier = make_pso(dev, lib, @"opt_pr_col_fourier", msg, msz);
    c->pr_row_obj = make_pso(dev, lib, @"opt_pr_row_obj", msg, msz);
    c->pr_summary = make_pso(dev, lib, @"opt_pr_summary", msg, msz);
    c->epie_init_val =
        make_pso(dev, lib, @"opt_epie_init_validate", msg, msz);
    c->epie_row_exit_fwd =
        make_pso(dev, lib, @"opt_epie_row_exit_fwd", msg, msz);
    c->epie_col_fourier =
        make_pso(dev, lib, @"opt_epie_col_fourier", msg, msz);
    c->epie_row_dpsi = make_pso(dev, lib, @"opt_epie_row_dpsi", msg, msz);
    c->epie_obj_gather = make_pso(dev, lib, @"opt_epie_obj_gather", msg, msz);
    c->epie_prb_gather = make_pso(dev, lib, @"opt_epie_prb_gather", msg, msz);
    c->epie_apply_upd =
        make_pso(dev, lib, @"opt_epie_apply_updates", msg, msz);
    c->epie_reset_dmax = make_pso(dev, lib, @"opt_epie_reset_dmax", msg, msz);
    c->epie_finalize = make_pso(dev, lib, @"opt_epie_finalize", msg, msz);
    c->rt_val_chief = make_pso(dev, lib, @"opt_rt_validate_chief", msg, msz);
    c->rt_trace = make_pso(dev, lib, @"opt_rt_trace", msg, msz);
    c->rt_summary = make_pso(dev, lib, @"opt_rt_summary", msg, msz);
    c->zern_pupil_stats =
        make_pso(dev, lib, @"opt_zern_pupil_stats", msg, msz);
    c->zern_gram_chol = make_pso(dev, lib, @"opt_zern_gram_chol", msg, msz);
    c->zern_fit_solve = make_pso(dev, lib, @"opt_zern_fit_solve", msg, msz);
    c->zern_synth_row_fwd =
        make_pso(dev, lib, @"opt_zern_synth_row_fwd", msg, msz);
    c->zern_col_psf_mtf =
        make_pso(dev, lib, @"opt_zern_col_psf_mtf", msg, msz);
    c->zern_mtf_row = make_pso(dev, lib, @"opt_zern_mtf_row", msg, msz);
    c->zern_summary = make_pso(dev, lib, @"opt_zern_summary", msg, msz);

    if (!c->zero_u32 || !c->transpose_c2c || !c->prop_row ||
        !c->prop_col_fused || !c->prop_col_fresnel_single || !c->prop_summary ||
        !c->pr_row_init || !c->pr_col_fourier || !c->pr_row_obj ||
        !c->pr_summary || !c->epie_init_val || !c->epie_row_exit_fwd ||
        !c->epie_col_fourier || !c->epie_row_dpsi || !c->epie_obj_gather ||
        !c->epie_prb_gather || !c->epie_apply_upd || !c->epie_reset_dmax ||
        !c->epie_finalize || !c->rt_val_chief || !c->rt_trace ||
        !c->rt_summary || !c->zern_pupil_stats || !c->zern_gram_chol ||
        !c->zern_fit_solve || !c->zern_synth_row_fwd || !c->zern_col_psf_mtf ||
        !c->zern_mtf_row || !c->zern_summary) {
        free_optics_cache(c);
        pthread_mutex_unlock(&g_opt_cache_lock);
        return NULL;
    }

    if (g_opt_cache_count < 8u) {
        g_opt_caches[g_opt_cache_count++] = c;
    } else {
        free_optics_cache(c);
        set_msg(msg, msz, "optics GPU cache table full");
        pthread_mutex_unlock(&g_opt_cache_lock);
        return NULL;
    }
    pthread_mutex_unlock(&g_opt_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent-Gated Scratch Pool (ZERO addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    OPT_SC_A0 = 0,
    OPT_SC_A1 = 1,
    OPT_SC_A2 = 2,
    OPT_SC_A3 = 3,
    OPT_SC_A4 = 4,
    OPT_SC_A5 = 5,
    OPT_SC_A6 = 6,
    OPT_SC_DUMMY_W = 7,
    OPT_SC_PRIV_CNT = 8
};

enum { OPT_SC_SH_STATE = 0, OPT_SC_SH_CNT = 1 };

@interface BmOpticsScratch : NSObject {
@public
    id<MTLBuffer> _priv[OPT_SC_PRIV_CNT];
    id<MTLBuffer> _sh[OPT_SC_SH_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmOpticsScratch
@end

static int ensure_priv(BmOpticsScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes == 0u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_sh(BmOpticsScratch *sc, id<MTLDevice> dev, int idx,
                     size_t bytes)
{
    if (bytes == 0u) bytes = 64u;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) return 1;
    sc->_sh[idx] = [dev newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx] != nil;
}

@interface BmOpticsScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmOpticsScratch *> *_slots;
}
- (BmOpticsScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmOpticsScratch *)sc;
@end

@implementation BmOpticsScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmOpticsScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmOpticsScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmOpticsScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmOpticsScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmOpticsScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Adaptive Shape-Key-Aware Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    OPT_OP_PROP = 0,
    OPT_OP_PR = 1,
    OPT_OP_EPIE = 2,
    OPT_OP_RT = 3,
    OPT_OP_ZERN = 4,
    OPT_OP_COUNT = 5
};

typedef struct optics_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} optics_hetero_state;

struct bm_gpu_optics {
    bm_optics_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    optics_gpu_cache *cache;
    BmOpticsScratch *sync_scratch;
    BmOpticsScratchPool *encode_pool;
    float user_split_frac;
    optics_hetero_state hetero[OPT_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_optics_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static optics_gpu_cache *lazy_cache_build(bm_gpu_optics *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    optics_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_optics_build_lock);
    if (c->cache == NULL) {
        optics_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    optics_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_optics_build_lock);
    return out;
}

static optics_gpu_cache *lazy_cache_get(const bm_gpu_optics *ctx_in)
{
    return lazy_cache_build((bm_gpu_optics *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_optics *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + OPTICS_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_optics *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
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

static inline bm_status state_err_to_status(uint32_t ef)
{
    if ((ef & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((ef & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status merge_status(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) {
        return BM_ERR_NONFINITE;
    }
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    if (a != BM_OK) return a;
    return b;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * OPTICS_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = OPTICS_HETERO_RATE_WEIGHT * cur +
                (1.0 - OPTICS_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > OPTICS_HETERO_OH_CAP_NS) ns = OPTICS_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_optics *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    optics_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < OPTICS_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_optics *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    optics_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = OPTICS_HETERO_MIN_FRAC;
                return OPTICS_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < OPTICS_HETERO_MIN_FRAC) f = OPTICS_HETERO_MIN_FRAC;
        if (f > OPTICS_HETERO_MAX_FRAC) f = OPTICS_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= OPTICS_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)OPTICS_HETERO_OH_CAP_NS) {
            return (uint64_t)d;
        }
    }
    return 0ull;
}

static void hetero_record(bm_gpu_optics *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) return;
    optics_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
    }
    tr->calls++;
    tr->recal = ((tr->calls & 63u) == 0u) ? 1u : 0u;
    if (cpu_ns > 0ull && cpu_work > 0.0) {
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    }
    if (used_wait_ts && gpu_ns > 0ull && gpu_work > 0.0) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    (void)gpu_early;
}

static void hetero_record_cpu_only(bm_gpu_optics *eng, int op, uint64_t key,
                                   double cpu_work, uint64_t cpu_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    optics_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
    }
    tr->calls++;
    tr->recal = ((tr->calls & 63u) == 0u) ? 1u : 0u;
    if (cpu_ns > 0ull && cpu_work > 0.0) {
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    }
}

static uint32_t split_items_128b(uint32_t total, double frac,
                                 uint64_t item_bytes)
{
    if (total <= 1u || frac <= 0.0) return 0u;
    const uint64_t step = cacheline_step_u64(item_bytes);
    if (step >= (uint64_t)total) return 0u;
    uint64_t want = (uint64_t)llround((double)total * frac);
    uint64_t aligned = ((want + step / 2ull) / step) * step;
    if (aligned == 0ull) aligned = step;
    if (aligned >= (uint64_t)total) {
        aligned = (((uint64_t)total - 1ull) / step) * step;
    }
    return (uint32_t)aligned;
}

bm_status bm_gpu_optics_create(void *device, void *queue, bm_optics_mode mode,
                               bm_gpu_optics **out, char *message,
                               size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid mode or null out pointer");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "queue does not belong to device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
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
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmOpticsScratch *sync_sc = [[BmOpticsScratch alloc] init];
        BmOpticsScratchPool *pool = [[BmOpticsScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_optics *eng = (bm_gpu_optics *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_optics");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_OPTICS_CPU && mode != BM_OPTICS_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_optics_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_optics_free(bm_gpu_optics *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_optics_set_split(bm_gpu_optics *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB GPU Encoding Helpers (Shared by _encode and Sync Paths)
// ---------------------------------------------------------------------------

static void enc_zero_state(id<MTLComputeCommandEncoder> enc,
                           optics_gpu_cache *c, id<MTLBuffer> st_buf)
{
    const uint32_t cnt = (uint32_t)(sizeof(gpu_opt_state) / sizeof(uint32_t));
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:st_buf offset:0u atIndex:0u];
    [enc setBytes:&cnt length:sizeof cnt atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(cnt, 1u, 1u)];
}

static bm_status encode_propagate_range(
    optics_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmOpticsScratch *sc, const bm_optics_propagate_desc *desc, uint32_t b_start,
    uint32_t b_count, id<MTLBuffer> u_in, size_t u_in_off,
    id<MTLBuffer> lambdas, size_t lambdas_off, id<MTLBuffer> u_out,
    size_t u_out_off, id<MTLBuffer> sum_buf, size_t sum_off, int want_summary,
    int zero_on_gpu)
{
    const uint32_t ny = desc->ny, nx = desc->nx;
    const uint32_t px = (uint32_t)__builtin_ctz(nx);
    const uint32_t py = (uint32_t)__builtin_ctz(ny);
    uint32_t r_tg = 1u, t_row = 32u, k_col = 1u, t_col = 32u;
    fft_row_cfg(nx, &r_tg, &t_row);
    fft_col_cfg(ny, &k_col, &t_col);
    const uint32_t row_T = r_tg * t_row;
    const uint32_t col_T = k_col * t_col;
    const int use_trans =
        (desc->method != BM_OPTICS_PROP_FRESNEL_SINGLE && ny >= 1024u);
    uint32_t col_k_eff = use_trans ? 1u : k_col;
    uint32_t col_T_eff = use_trans ? t_col : col_T;

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->prop_row, row_T);
    if (st == BM_OK && desc->method == BM_OPTICS_PROP_FRESNEL_SINGLE) {
        st = check_pso_tg(c->prop_col_fresnel_single, col_T);
    } else if (st == BM_OK) {
        st = check_pso_tg(c->prop_col_fused, col_T_eff);
        if (st == BM_OK && use_trans) st = check_pso_tg(c->transpose_c2c, 256u);
    }
    if (st == BM_OK && want_summary) {
        st = check_pso_tg(c->prop_summary, OPTICS_RED_TG);
    }
    if (st != BM_OK) return st;

    const size_t f_bytes =
        (size_t)b_count * (size_t)ny * (size_t)nx * 2u * sizeof(float);
    if (!ensure_priv(sc, dev, OPT_SC_A0, f_bytes) ||
        (use_trans && !ensure_priv(sc, dev, OPT_SC_A1, f_bytes)) ||
        !ensure_priv(sc, dev, OPT_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, OPT_SC_SH_STATE, sizeof(gpu_opt_state))) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[OPT_SC_SH_STATE].contents, 0, sizeof(gpu_opt_state));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[OPT_SC_SH_STATE]);

    id<MTLBuffer> lam_b = lambdas != nil ? lambdas : c->ro_dummy;
    size_t lam_o = lambdas != nil ? lambdas_off : 0u;

    // Pass 1: Row forward FFT (+ input chirp for FRESNEL_SINGLE)
    gpu_prop_p p = {0};
    p.batch = b_count;
    p.ny = ny;
    p.nx = nx;
    p.b_start = b_start;
    p.method = (uint32_t)desc->method;
    p.flags = desc->flags;
    p.has_lam = lambdas != nil ? 1u : 0u;
    p.tw_off = c->tw_off[px];
    p.k_per_tg = r_tg;
    p.pass_mode = 0u;
    p.dx = desc->dx;
    p.dy = desc->dy;
    p.lambda = desc->lambda;
    p.z = desc->z;
    p.scale = 1.0f / (float)((size_t)ny * (size_t)nx);

    [enc setComputePipelineState:c->prop_row];
    [enc setBuffer:u_in offset:u_in_off atIndex:0u];
    [enc setBuffer:u_out offset:u_out_off atIndex:1u];
    [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:2u];
    [enc setBuffer:lam_b offset:lam_o atIndex:3u];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
    [enc setBytes:&p length:sizeof p atIndex:6u];
    [enc setThreadgroupMemoryLength:(size_t)r_tg * nx * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake((ny + r_tg - 1u) / r_tg, b_count, 1u)
        threadsPerThreadgroup:MTLSizeMake(row_T, 1u, 1u)];

    if (desc->method == BM_OPTICS_PROP_FRESNEL_SINGLE) {
        p.tw_off = c->tw_off[py];
        p.k_per_tg = k_col;
        [enc setComputePipelineState:c->prop_col_fresnel_single];
        [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
        [enc setBuffer:u_out offset:u_out_off atIndex:1u];
        [enc setBuffer:lam_b offset:lam_o atIndex:2u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&p length:sizeof p atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)k_col * ny * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((nx + k_col - 1u) / k_col,
                                              b_count, 1u)
            threadsPerThreadgroup:MTLSizeMake(col_T, 1u, 1u)];
    } else {
        id<MTLBuffer> f_col = sc->_priv[OPT_SC_A0];
        if (use_trans) {
            gpu_trans_p tp = {b_count, ny, nx, 0u};
            [enc setComputePipelineState:c->transpose_c2c];
            [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:1u];
            [enc setBytes:&tp length:sizeof tp atIndex:2u];
            [enc dispatchThreadgroups:MTLSizeMake((nx + 15u) / 16u,
                                                  (ny + 15u) / 16u, b_count)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            f_col = sc->_priv[OPT_SC_A1];
        }
        p.tw_off = c->tw_off[py];
        p.k_per_tg = col_k_eff;
        p.pass_mode = use_trans ? 1u : 0u;
        [enc setComputePipelineState:c->prop_col_fused];
        [enc setBuffer:f_col offset:0u atIndex:0u];
        [enc setBuffer:lam_b offset:lam_o atIndex:1u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc setThreadgroupMemoryLength:(size_t)col_k_eff * ny * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((nx + col_k_eff - 1u) / col_k_eff,
                                              b_count, 1u)
            threadsPerThreadgroup:MTLSizeMake(col_T_eff, 1u, 1u)];
        if (use_trans) {
            gpu_trans_p tp = {b_count, nx, ny, 0u};
            [enc setComputePipelineState:c->transpose_c2c];
            [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:1u];
            [enc setBytes:&tp length:sizeof tp atIndex:2u];
            [enc dispatchThreadgroups:MTLSizeMake((ny + 15u) / 16u,
                                                  (nx + 15u) / 16u, b_count)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }
        // Pass 3: Row inverse FFT -> u_out
        p.tw_off = c->tw_off[px];
        p.k_per_tg = r_tg;
        p.pass_mode = 1u;
        [enc setComputePipelineState:c->prop_row];
        [enc setBuffer:u_in offset:u_in_off atIndex:0u];
        [enc setBuffer:u_out offset:u_out_off atIndex:1u];
        [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:2u];
        [enc setBuffer:lam_b offset:lam_o atIndex:3u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
        [enc setBytes:&p length:sizeof p atIndex:6u];
        [enc setThreadgroupMemoryLength:(size_t)r_tg * nx * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((ny + r_tg - 1u) / r_tg, b_count,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(row_T, 1u, 1u)];
    }

    if (want_summary) {
        p.pad0 = (sum_buf != nil) ? 1u : 0u;
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[OPT_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->prop_summary];
        [enc setBuffer:u_in offset:u_in_off atIndex:0u];
        [enc setBuffer:u_out offset:u_out_off atIndex:1u];
        [enc setBuffer:lam_b offset:lam_o atIndex:2u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBuffer:sb offset:so atIndex:4u];
        [enc setBytes:&p length:sizeof p atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(OPTICS_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_pr_range(
    optics_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmOpticsScratch *sc, const bm_optics_phase_retrieve_desc *desc,
    uint32_t b_start, uint32_t b_count, id<MTLBuffer> u_init, size_t u_init_off,
    id<MTLBuffer> target_amp, size_t target_amp_off, id<MTLBuffer> obj_con,
    size_t obj_con_off, id<MTLBuffer> u_out, size_t u_out_off,
    id<MTLBuffer> res_out, size_t res_out_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_summary, int zero_on_gpu)
{
    const uint32_t ny = desc->ny, nx = desc->nx;
    const uint32_t px = (uint32_t)__builtin_ctz(nx);
    const uint32_t py = (uint32_t)__builtin_ctz(ny);
    uint32_t r_tg = 1u, t_row = 32u, k_col = 1u, t_col = 32u;
    fft_row_cfg(nx, &r_tg, &t_row);
    fft_col_cfg(ny, &k_col, &t_col);
    const uint32_t row_T = r_tg * t_row;
    const uint32_t col_T = k_col * t_col;
    const uint32_t n_xtg = (nx + k_col - 1u) / k_col;
    const int need_res = (res_out != nil || want_summary);

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->pr_row_init, row_T);
    if (st == BM_OK) st = check_pso_tg(c->pr_col_fourier, col_T);
    if (st == BM_OK) st = check_pso_tg(c->pr_row_obj, row_T);
    if (st == BM_OK && need_res) {
        st = check_pso_tg(c->pr_summary, OPTICS_RED_TG);
    }
    if (st != BM_OK) return st;

    const size_t f_bytes =
        (size_t)b_count * (size_t)ny * (size_t)nx * 2u * sizeof(float);
    const size_t prev_bytes =
        (desc->method == BM_OPTICS_PR_GS) ? 64u : f_bytes;
    const size_t res_part_bytes =
        need_res
            ? ((size_t)b_count * (size_t)desc->n_iters * (size_t)n_xtg *
               sizeof(float))
            : 64u;
    if (!ensure_priv(sc, dev, OPT_SC_A0, f_bytes) ||
        !ensure_priv(sc, dev, OPT_SC_A1, prev_bytes) ||
        !ensure_priv(sc, dev, OPT_SC_A2, res_part_bytes) ||
        !ensure_priv(sc, dev, OPT_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, OPT_SC_SH_STATE, sizeof(gpu_opt_state))) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[OPT_SC_SH_STATE].contents, 0, sizeof(gpu_opt_state));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[OPT_SC_SH_STATE]);

    id<MTLBuffer> oc_b = obj_con != nil ? obj_con : c->ro_dummy;
    size_t oc_o = obj_con != nil ? obj_con_off : 0u;

    gpu_pr_p p = {0};
    p.batch = b_count;
    p.ny = ny;
    p.nx = nx;
    p.b_start = b_start;
    p.n_iters = desc->n_iters;
    p.method = (uint32_t)desc->method;
    p.flags = desc->flags;
    p.has_con = obj_con != nil ? 1u : 0u;
    p.want_res = need_res ? 1u : 0u;
    p.beta = (desc->beta > 0.0f)
                 ? desc->beta
                 : (desc->method == BM_OPTICS_PR_HIO ? 0.7f : 0.5f);
    p.dx = desc->dx;
    p.dy = desc->dy;
    p.lambda = desc->lambda;
    p.z = desc->z;
    p.inv_sqrt_hw = (float)(1.0 / sqrt((double)((size_t)ny * (size_t)nx)));

    // Initial row FFT + validation
    p.tw_off = c->tw_off[px];
    p.k_per_tg = r_tg;
    [enc setComputePipelineState:c->pr_row_init];
    [enc setBuffer:u_init offset:u_init_off atIndex:0u];
    [enc setBuffer:target_amp offset:target_amp_off atIndex:1u];
    [enc setBuffer:oc_b offset:oc_o atIndex:2u];
    [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:4u];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:5u];
    [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:6u];
    [enc setBytes:&p length:sizeof p atIndex:7u];
    [enc setThreadgroupMemoryLength:(size_t)r_tg * nx * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake((ny + r_tg - 1u) / r_tg, b_count, 1u)
        threadsPerThreadgroup:MTLSizeMake(row_T, 1u, 1u)];

    for (uint32_t k = 0u; k < desc->n_iters; k++) {
        p.iter_idx = k;
        p.tw_off = c->tw_off[py];
        p.k_per_tg = k_col;
        [enc setComputePipelineState:c->pr_col_fourier];
        [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
        [enc setBuffer:target_amp offset:target_amp_off atIndex:1u];
        [enc setBuffer:sc->_priv[OPT_SC_A2] offset:0u atIndex:2u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&p length:sizeof p atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)k_col * ny * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(n_xtg, b_count, 1u)
            threadsPerThreadgroup:MTLSizeMake(col_T, 1u, 1u)];

        p.is_last = (k + 1u == desc->n_iters) ? 1u : 0u;
        p.tw_off = c->tw_off[px];
        p.k_per_tg = r_tg;
        [enc setComputePipelineState:c->pr_row_obj];
        [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:1u];
        [enc setBuffer:oc_b offset:oc_o atIndex:2u];
        [enc setBuffer:u_out offset:u_out_off atIndex:3u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
        [enc setBytes:&p length:sizeof p atIndex:6u];
        [enc setThreadgroupMemoryLength:(size_t)r_tg * nx * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((ny + r_tg - 1u) / r_tg, b_count,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(row_T, 1u, 1u)];
    }

    if (need_res) {
        p.k_per_tg = n_xtg;
        p.is_last = (res_out != nil) ? 1u : 0u;
        p.pad0 = (sum_buf != nil) ? 1u : 0u;
        id<MTLBuffer> rb = res_out != nil ? res_out : sc->_priv[OPT_SC_DUMMY_W];
        size_t ro = res_out != nil ? res_out_off : 0u;
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[OPT_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->pr_summary];
        [enc setBuffer:u_out offset:u_out_off atIndex:0u];
        [enc setBuffer:sc->_priv[OPT_SC_A2] offset:0u atIndex:1u];
        [enc setBuffer:rb offset:ro atIndex:2u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBuffer:sb offset:so atIndex:4u];
        [enc setBytes:&p length:sizeof p atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(OPTICS_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_epie_cb(
    optics_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmOpticsScratch *sc, const bm_optics_epie_desc *desc,
    id<MTLBuffer> diff_int, size_t diff_off, id<MTLBuffer> pos_xy,
    size_t pos_off, id<MTLBuffer> obj_in, size_t obj_in_off,
    id<MTLBuffer> prb_in, size_t prb_in_off, id<MTLBuffer> obj_out,
    size_t obj_out_off, id<MTLBuffer> prb_out, size_t prb_out_off,
    id<MTLBuffer> res_out, size_t res_out_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_summary, int zero_on_gpu)
{
    const uint32_t py = desc->probe_ny, px = desc->probe_nx;
    const uint32_t oy = desc->obj_ny, ox = desc->obj_nx;
    const uint32_t p_x = (uint32_t)__builtin_ctz(px);
    const uint32_t p_y = (uint32_t)__builtin_ctz(py);
    uint32_t r_tg = 1u, t_row = 32u, k_col = 1u, t_col = 32u;
    fft_row_cfg(px, &r_tg, &t_row);
    fft_col_cfg(py, &k_col, &t_col);
    const uint32_t row_T = r_tg * t_row;
    const uint32_t col_T = k_col * t_col;
    const uint32_t n_xtg = (px + k_col - 1u) / k_col;
    const uint32_t mb =
        (desc->mini_batch == 0u) ? desc->n_pos : desc->mini_batch;
    const int need_res = (res_out != nil || want_summary);
    const int upd_probe =
        (desc->flags & BM_OPTICS_EPIE_NO_PROBE_UPDATE) == 0u;

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->epie_init_val, OPTICS_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->epie_row_exit_fwd, row_T);
    if (st == BM_OK) st = check_pso_tg(c->epie_col_fourier, col_T);
    if (st == BM_OK) st = check_pso_tg(c->epie_row_dpsi, row_T);
    if (st == BM_OK) st = check_pso_tg(c->epie_obj_gather, 256u);
    if (st == BM_OK && upd_probe) st = check_pso_tg(c->epie_prb_gather, 256u);
    if (st == BM_OK) st = check_pso_tg(c->epie_apply_upd, 256u);
    if (st == BM_OK) st = check_pso_tg(c->epie_reset_dmax, 1u);
    if (st == BM_OK) st = check_pso_tg(c->epie_finalize, OPTICS_RED_TG);
    if (st != BM_OK) return st;

    const size_t ohw = (size_t)oy * (size_t)ox;
    const size_t phw = (size_t)py * (size_t)px;
    const size_t f_bytes = (size_t)mb * phw * 8u;
    const size_t res_bytes =
        need_res
            ? ((size_t)desc->n_epochs * (size_t)desc->n_pos * (size_t)n_xtg *
               sizeof(float))
            : 64u;
    const size_t den_p_bytes = ((phw * 4u + 255u) & ~255u);
    if (!ensure_priv(sc, dev, OPT_SC_A0, f_bytes) ||
        !ensure_priv(sc, dev, OPT_SC_A1, ohw * 8u) ||
        !ensure_priv(sc, dev, OPT_SC_A2, phw * 8u) ||
        !ensure_priv(sc, dev, OPT_SC_A3, ohw * 8u) ||
        !ensure_priv(sc, dev, OPT_SC_A4, ohw * 4u) ||
        !ensure_priv(sc, dev, OPT_SC_A5, phw * 8u) ||
        !ensure_priv(sc, dev, OPT_SC_A6, den_p_bytes + res_bytes) ||
        !ensure_priv(sc, dev, OPT_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, OPT_SC_SH_STATE, sizeof(gpu_opt_state))) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[OPT_SC_SH_STATE].contents, 0, sizeof(gpu_opt_state));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[OPT_SC_SH_STATE]);

    gpu_epie_p p = {0};
    p.obj_ny = oy;
    p.obj_nx = ox;
    p.probe_ny = py;
    p.probe_nx = px;
    p.n_pos = desc->n_pos;
    p.n_epochs = desc->n_epochs;
    p.stride = bm_optics_epie_shuffle_stride(desc->n_pos);
    p.do_shuffle = (desc->flags & BM_OPTICS_EPIE_SHUFFLE) != 0u ? 1u : 0u;
    p.upd_probe = upd_probe ? 1u : 0u;
    p.tw_x_off = c->tw_off[p_x];
    p.tw_y_off = c->tw_off[p_y];
    p.want_res = need_res ? 1u : 0u;
    p.alpha = (desc->alpha > 0.0f) ? desc->alpha : 1.0f;
    p.beta = upd_probe ? ((desc->beta > 0.0f) ? desc->beta : 1.0f) : 0.0f;
    p.reg_o = (desc->reg_obj > 0.0f) ? desc->reg_obj : 0.15f;
    p.reg_p = (desc->reg_probe > 0.0f) ? desc->reg_probe : 0.15f;
    p.eps = (desc->eps > 0.0f) ? desc->eps : 1e-6f;
    p.inv_sqrt_phw = (float)(1.0 / sqrt((double)phw));

    // Validate all inputs and copy obj_init / probe_init into aligned float2 scratch
    const uint32_t val_tgs = 64u;
    [enc setComputePipelineState:c->epie_init_val];
    [enc setBuffer:obj_in offset:obj_in_off atIndex:0u];
    [enc setBuffer:prb_in offset:prb_in_off atIndex:1u];
    [enc setBuffer:diff_int offset:diff_off atIndex:2u];
    [enc setBuffer:pos_xy offset:pos_off atIndex:3u];
    [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[OPT_SC_A2] offset:0u atIndex:5u];
    [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:6u];
    [enc setBytes:&p length:sizeof p atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(OPTICS_RED_TG, 1u, 1u)];

    const uint32_t max_ohw_phw = (uint32_t)(ohw > phw ? ohw : phw);

    for (uint32_t ep = 0u; ep < desc->n_epochs; ep++) {
        p.epoch = ep;
        for (uint32_t b0 = 0u; b0 < desc->n_pos; b0 += mb) {
            const uint32_t b_cnt =
                (desc->n_pos - b0 < mb) ? (desc->n_pos - b0) : mb;
            p.b0 = b0;
            p.b_cnt = b_cnt;

            // 1. Exit wave + forward row FFT
            p.k_per_tg = r_tg;
            [enc setComputePipelineState:c->epie_row_exit_fwd];
            [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[OPT_SC_A2] offset:0u atIndex:1u];
            [enc setBuffer:pos_xy offset:pos_off atIndex:2u];
            [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:3u];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
            [enc setBytes:&p length:sizeof p atIndex:6u];
            [enc setThreadgroupMemoryLength:(size_t)r_tg * px * 8u atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake((py + r_tg - 1u) / r_tg,
                                                  b_cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(row_T, 1u, 1u)];

            // 2. Column forward FFT + Fourier modulus replacement + column IFFT
            p.k_per_tg = k_col;
            [enc setComputePipelineState:c->epie_col_fourier];
            [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
            [enc setBuffer:diff_int offset:diff_off atIndex:1u];
            [enc setBuffer:sc->_priv[OPT_SC_A6] offset:den_p_bytes atIndex:2u];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:4u];
            [enc setBytes:&p length:sizeof p atIndex:5u];
            [enc setThreadgroupMemoryLength:(size_t)k_col * py * 8u atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(n_xtg, b_cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(col_T, 1u, 1u)];

            // 3. Row IFFT + dpsi = psi' - P * O_k
            p.k_per_tg = r_tg;
            [enc setComputePipelineState:c->epie_row_dpsi];
            [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[OPT_SC_A2] offset:0u atIndex:2u];
            [enc setBuffer:pos_xy offset:pos_off atIndex:3u];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
            [enc setBytes:&p length:sizeof p atIndex:6u];
            [enc setThreadgroupMemoryLength:(size_t)r_tg * px * 8u atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake((py + r_tg - 1u) / r_tg,
                                                  b_cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(row_T, 1u, 1u)];

            // 4. Reset dmax, deterministic gather for O and P, apply stabilized rPIE
            [enc setComputePipelineState:c->epie_reset_dmax];
            [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

            [enc setComputePipelineState:c->epie_obj_gather];
            [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[OPT_SC_A2] offset:0u atIndex:1u];
            [enc setBuffer:pos_xy offset:pos_off atIndex:2u];
            [enc setBuffer:sc->_priv[OPT_SC_A3] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[OPT_SC_A4] offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
            [enc setBytes:&p length:sizeof p atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake((ox + 15u) / 16u,
                                                  (oy + 15u) / 16u, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

            if (upd_probe) {
                [enc setComputePipelineState:c->epie_prb_gather];
                [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:1u];
                [enc setBuffer:pos_xy offset:pos_off atIndex:2u];
                [enc setBuffer:sc->_priv[OPT_SC_A5] offset:0u atIndex:3u];
                [enc setBuffer:sc->_priv[OPT_SC_A6] offset:0u atIndex:4u];
                [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
                [enc setBytes:&p length:sizeof p atIndex:6u];
                [enc dispatchThreadgroups:MTLSizeMake((px + 15u) / 16u,
                                                      (py + 15u) / 16u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }

            [enc setComputePipelineState:c->epie_apply_upd];
            [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[OPT_SC_A2] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[OPT_SC_A3] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[OPT_SC_A4] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[OPT_SC_A5] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[OPT_SC_A6] offset:0u atIndex:5u];
            [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:6u];
            [enc setBytes:&p length:sizeof p atIndex:7u];
            [enc dispatchThreadgroups:MTLSizeMake((max_ohw_phw + 255u) / 256u,
                                                  1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }

    // Finalize: copy to packed_float2 outputs + reduce epoch residuals + summary
    p.k_per_tg = n_xtg;
    p.b0 = (res_out != nil) ? 1u : 0u;
    p.b_cnt = (sum_buf != nil) ? 1u : 0u;
    id<MTLBuffer> rb = res_out != nil ? res_out : sc->_priv[OPT_SC_DUMMY_W];
    size_t ro = res_out != nil ? res_out_off : 0u;
    id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[OPT_SC_DUMMY_W];
    size_t so = sum_buf != nil ? sum_off : 0u;
    [enc setComputePipelineState:c->epie_finalize];
    [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[OPT_SC_A2] offset:0u atIndex:1u];
    [enc setBuffer:diff_int offset:diff_off atIndex:2u];
    [enc setBuffer:sc->_priv[OPT_SC_A6] offset:den_p_bytes atIndex:3u];
    [enc setBuffer:obj_out offset:obj_out_off atIndex:4u];
    [enc setBuffer:prb_out offset:prb_out_off atIndex:5u];
    [enc setBuffer:rb offset:ro atIndex:6u];
    [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:7u];
    [enc setBuffer:sb offset:so atIndex:8u];
    [enc setBytes:&p length:sizeof p atIndex:9u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(OPTICS_RED_TG, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_raytrace_range(
    optics_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmOpticsScratch *sc, const bm_optics_raytrace_desc *desc, uint32_t r_start,
    uint32_t r_count, int use_host_ref, int host_has_ref, double host_ref_opl,
    id<MTLBuffer> surfaces, size_t surf_off, id<MTLBuffer> rays_in,
    size_t rays_in_off, id<MTLBuffer> rays_out, size_t rays_out_off,
    id<MTLBuffer> status_out, size_t status_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_summary, int zero_on_gpu)
{
    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->rt_val_chief, 1u);
    if (st == BM_OK) st = check_pso_tg(c->rt_trace, 256u);
    if (st == BM_OK && want_summary) {
        st = check_pso_tg(c->rt_summary, OPTICS_RED_TG);
    }
    if (st != BM_OK) return st;

    if (!ensure_priv(sc, dev, OPT_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, OPT_SC_SH_STATE, sizeof(gpu_opt_state))) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[OPT_SC_SH_STATE].contents, 0, sizeof(gpu_opt_state));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[OPT_SC_SH_STATE]);

    gpu_rt_p p = {0};
    p.n_rays = desc->n_rays;
    p.n_surfaces = desc->n_surfaces;
    p.chief_ray_idx = desc->chief_ray_idx;
    p.r_start = r_start;
    p.r_count = r_count;
    p.use_host_ref = use_host_ref ? 1u : 0u;
    p.host_has_ref = host_has_ref ? 1u : 0u;
    p.write_sum = sum_buf != nil ? 1u : 0u;
    p.n_init = desc->n_init;
    p.inv_lam = (desc->lambda > 0.0f) ? (1.0f / desc->lambda) : 1.0f;
    p.host_ref_opl_hi = (float)host_ref_opl;
    p.host_ref_opl_lo = (float)(host_ref_opl - (double)p.host_ref_opl_hi);

    [enc setComputePipelineState:c->rt_val_chief];
    [enc setBuffer:surfaces offset:surf_off atIndex:0u];
    [enc setBuffer:rays_in offset:rays_in_off atIndex:1u];
    [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:2u];
    [enc setBytes:&p length:sizeof p atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc setComputePipelineState:c->rt_trace];
    [enc setBuffer:surfaces offset:surf_off atIndex:0u];
    [enc setBuffer:rays_in offset:rays_in_off atIndex:1u];
    [enc setBuffer:rays_out offset:rays_out_off atIndex:2u];
    [enc setBuffer:status_out offset:status_off atIndex:3u];
    [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&p length:sizeof p atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake((r_count + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_summary) {
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[OPT_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->rt_summary];
        [enc setBuffer:rays_out offset:rays_out_off atIndex:0u];
        [enc setBuffer:status_out offset:status_off atIndex:1u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:2u];
        [enc setBuffer:sb offset:so atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(OPTICS_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static uint32_t noll_max_radial_order(uint32_t n_modes)
{
    uint32_t n = 0u;
    int32_t m = 0;
    if (bm_optics_noll_to_nm(n_modes, &n, &m) == BM_OK) return n;
    return 10u;
}

static bm_status encode_zernike_range(
    optics_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmOpticsScratch *sc, const bm_optics_zernike_desc *desc, uint32_t b_start,
    uint32_t b_count, id<MTLBuffer> coeffs_in, size_t ci_off,
    id<MTLBuffer> wf_in, size_t wi_off, id<MTLBuffer> pupil_amp, size_t pa_off,
    id<MTLBuffer> coeffs_out, size_t co_off, id<MTLBuffer> wf_out,
    size_t wo_off, id<MTLBuffer> psf_out, size_t psf_off, id<MTLBuffer> mtf_out,
    size_t mtf_off, id<MTLBuffer> sum_buf, size_t sum_off, int want_summary,
    int zero_on_gpu)
{
    const uint32_t ny = desc->ny, nx = desc->nx;
    const uint32_t p_x = (uint32_t)__builtin_ctz(nx);
    const uint32_t p_y = (uint32_t)__builtin_ctz(ny);
    uint32_t r_tg = 1u, t_row = 32u, k_col = 1u, t_col = 32u;
    fft_row_cfg(nx, &r_tg, &t_row);
    fft_col_cfg(ny, &k_col, &t_col);
    const uint32_t row_T = r_tg * t_row;
    const uint32_t col_T = k_col * t_col;
    const int do_fft = (psf_out != nil || mtf_out != nil);
    const int is_fit = (desc->mode == BM_OPTICS_ZERNIKE_FIT);

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->zern_pupil_stats, OPTICS_RED_TG);
    if (st == BM_OK && is_fit) {
        st = check_pso_tg(c->zern_gram_chol, OPTICS_RED_TG);
        if (st == BM_OK) st = check_pso_tg(c->zern_fit_solve, 256u);
    }
    if (st == BM_OK && (wf_out != nil || do_fft)) {
        st = check_pso_tg(c->zern_synth_row_fwd, row_T);
    }
    if (st == BM_OK && do_fft) {
        st = check_pso_tg(c->zern_col_psf_mtf, col_T);
    }
    if (st == BM_OK && mtf_out != nil) {
        st = check_pso_tg(c->zern_mtf_row, row_T);
    }
    if (st == BM_OK && want_summary) {
        st = check_pso_tg(c->zern_summary, OPTICS_RED_TG);
    }
    if (st != BM_OK) return st;

    const size_t f_bytes =
        do_fft ? ((size_t)b_count * (size_t)ny * (size_t)nx * 8u) : 64u;
    const size_t gram_bytes =
        is_fit ? ((size_t)desc->n_modes * (size_t)desc->n_modes * 8u) : 64u;
    if (!ensure_priv(sc, dev, OPT_SC_A0, f_bytes) ||
        !ensure_priv(sc, dev, OPT_SC_A1, gram_bytes) ||
        !ensure_priv(sc, dev, OPT_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, OPT_SC_SH_STATE, sizeof(gpu_opt_state))) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[OPT_SC_SH_STATE].contents, 0, sizeof(gpu_opt_state));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[OPT_SC_SH_STATE]);

    const float prad =
        (desc->pupil_radius > 0.0f) ? desc->pupil_radius : 0.5f;
    const uint32_t mindim = ny < nx ? ny : nx;
    const float inv_r = 1.0f / (0.5f * prad * (float)mindim);

    gpu_zern_p p = {0};
    p.batch = b_count;
    p.ny = ny;
    p.nx = nx;
    p.b_start = b_start;
    p.n_modes = desc->n_modes;
    p.n_max = noll_max_radial_order(desc->n_modes);
    p.mode = (uint32_t)desc->mode;
    p.flags = desc->flags;
    p.has_pupil = pupil_amp != nil ? 1u : 0u;
    p.want_wf = wf_out != nil ? 1u : 0u;
    p.want_psf = psf_out != nil ? 1u : 0u;
    p.want_mtf = mtf_out != nil ? 1u : 0u;
    p.tw_x_off = c->tw_off[p_x];
    p.tw_y_off = c->tw_off[p_y];
    p.write_sum = sum_buf != nil ? 1u : 0u;
    p.hx = 0.5f * (float)nx - 0.5f;
    p.hy = 0.5f * (float)ny - 0.5f;
    p.inv_r = inv_r;

    id<MTLBuffer> pa_b = pupil_amp != nil ? pupil_amp : c->ro_dummy;
    size_t pa_o = pupil_amp != nil ? pa_off : 0u;
    id<MTLBuffer> prim_b = is_fit ? wf_in : coeffs_in;
    size_t prim_o = is_fit ? wi_off : ci_off;

    // 1. Pupil stats & input validation
    [enc setComputePipelineState:c->zern_pupil_stats];
    [enc setBuffer:pa_b offset:pa_o atIndex:0u];
    [enc setBuffer:prim_b offset:prim_o atIndex:1u];
    [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:2u];
    [enc setBytes:&p length:sizeof p atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(OPTICS_RED_TG, 1u, 1u)];

    if (is_fit) {
        [enc setComputePipelineState:c->zern_gram_chol];
        [enc setBuffer:pa_b offset:pa_o atIndex:0u];
        [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:1u];
        [enc setBuffer:c->noll_tbl offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(OPTICS_RED_TG, 1u, 1u)];

        [enc setComputePipelineState:c->zern_fit_solve];
        [enc setBuffer:wf_in offset:wi_off atIndex:0u];
        [enc setBuffer:pa_b offset:pa_o atIndex:1u];
        [enc setBuffer:sc->_priv[OPT_SC_A1] offset:0u atIndex:2u];
        [enc setBuffer:coeffs_out offset:co_off atIndex:3u];
        [enc setBuffer:c->noll_tbl offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
        [enc setBytes:&p length:sizeof p atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (wf_out != nil || do_fft) {
        p.k_per_tg = r_tg;
        id<MTLBuffer> ci_b = coeffs_in != nil ? coeffs_in : c->ro_dummy;
        size_t ci_o = coeffs_in != nil ? ci_off : 0u;
        id<MTLBuffer> wi_b = wf_in != nil ? wf_in : c->ro_dummy;
        size_t wi_o = wf_in != nil ? wi_off : 0u;
        id<MTLBuffer> wo_b =
            wf_out != nil ? wf_out : sc->_priv[OPT_SC_DUMMY_W];
        size_t wo_o = wf_out != nil ? wo_off : 0u;
        [enc setComputePipelineState:c->zern_synth_row_fwd];
        [enc setBuffer:ci_b offset:ci_o atIndex:0u];
        [enc setBuffer:wi_b offset:wi_o atIndex:1u];
        [enc setBuffer:pa_b offset:pa_o atIndex:2u];
        [enc setBuffer:wo_b offset:wo_o atIndex:3u];
        [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:4u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:5u];
        [enc setBuffer:c->noll_tbl offset:0u atIndex:6u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:7u];
        [enc setBytes:&p length:sizeof p atIndex:8u];
        [enc setThreadgroupMemoryLength:(do_fft ? (size_t)r_tg * nx * 8u : 16u)
                                atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((ny + r_tg - 1u) / r_tg, b_count,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(row_T, 1u, 1u)];
    }

    if (do_fft) {
        p.k_per_tg = k_col;
        id<MTLBuffer> pb = psf_out != nil ? psf_out : sc->_priv[OPT_SC_DUMMY_W];
        size_t po = psf_out != nil ? psf_off : 0u;
        [enc setComputePipelineState:c->zern_col_psf_mtf];
        [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
        [enc setBuffer:pb offset:po atIndex:1u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc setThreadgroupMemoryLength:(size_t)k_col * ny * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((nx + k_col - 1u) / k_col,
                                              b_count, 1u)
            threadsPerThreadgroup:MTLSizeMake(col_T, 1u, 1u)];
    }

    if (mtf_out != nil) {
        p.k_per_tg = r_tg;
        [enc setComputePipelineState:c->zern_mtf_row];
        [enc setBuffer:sc->_priv[OPT_SC_A0] offset:0u atIndex:0u];
        [enc setBuffer:mtf_out offset:mtf_off atIndex:1u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc setThreadgroupMemoryLength:(size_t)r_tg * nx * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((ny + r_tg - 1u) / r_tg, b_count,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(row_T, 1u, 1u)];
    }

    if (want_summary) {
        id<MTLBuffer> ci_b = coeffs_in != nil ? coeffs_in : c->ro_dummy;
        size_t ci_o = coeffs_in != nil ? ci_off : 0u;
        id<MTLBuffer> ws_b =
            is_fit ? wf_in : (wf_out != nil ? wf_out : c->ro_dummy);
        size_t ws_o = is_fit ? wi_off : (wf_out != nil ? wo_off : 0u);
        id<MTLBuffer> pb = psf_out != nil ? psf_out : c->ro_dummy;
        size_t po = psf_out != nil ? psf_off : 0u;
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[OPT_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->zern_summary];
        [enc setBuffer:ci_b offset:ci_o atIndex:0u];
        [enc setBuffer:ws_b offset:ws_o atIndex:1u];
        [enc setBuffer:pa_b offset:pa_o atIndex:2u];
        [enc setBuffer:pb offset:po atIndex:3u];
        [enc setBuffer:c->noll_tbl offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[OPT_SC_SH_STATE] offset:0u atIndex:5u];
        [enc setBuffer:sb offset:so atIndex:6u];
        [enc setBytes:&p length:sizeof p atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(OPTICS_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_optics_propagate_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_propagate_desc *desc,
    void *u_in_buf, size_t u_in_off, void *lambdas_buf, size_t lambdas_off,
    void *u_out_buf, size_t u_out_off, void *summary_buf, size_t summary_off,
    const bm_optics_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_propagate_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> u_in = (__bridge id<MTLBuffer>)u_in_buf;
        id<MTLBuffer> lam = (__bridge id<MTLBuffer>)lambdas_buf;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t f_bytes = (size_t)desc->batch * (size_t)desc->ny *
                               (size_t)desc->nx * 2u * sizeof(float);
        const size_t lam_bytes = (size_t)desc->batch * sizeof(float);
        const size_t sum_bytes = BM_OPTICS_SUMMARY_FLOATS * sizeof(float);

        if (!check_range4(u_in, u_in_off, f_bytes) ||
            !check_range4(u_out, u_out_off, f_bytes) ||
            (lam != nil && !check_range4(lam, lambdas_off, lam_bytes)) ||
            (sum != nil && !check_range4(sum, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[2] = {{u_out, u_out_off, f_bytes},
                                       {sum, summary_off, sum_bytes}};
        const opt_mtl_range ins[2] = {{u_in, u_in_off, f_bytes},
                                      {lam, lambdas_off, lam_bytes}};
        if (check_opt_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        BmOpticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;

        st = encode_propagate_range(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, 0u,
                                    desc->batch, u_in, u_in_off, lam,
                                    lambdas_off, u_out, u_out_off, sum,
                                    summary_off, sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_optics_phase_retrieve_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_phase_retrieve_desc *desc,
    void *u_init_buf, size_t u_init_off, void *target_amp_buf,
    size_t target_amp_off, void *object_constraint_buf,
    size_t object_constraint_off, void *u_out_buf, size_t u_out_off,
    void *residuals_out_buf, size_t residuals_out_off, void *summary_buf,
    size_t summary_off, const bm_optics_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_phase_retrieve_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> u_init = (__bridge id<MTLBuffer>)u_init_buf;
        id<MTLBuffer> t_amp = (__bridge id<MTLBuffer>)target_amp_buf;
        id<MTLBuffer> o_con = (__bridge id<MTLBuffer>)object_constraint_buf;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> res = (__bridge id<MTLBuffer>)residuals_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t hw = (size_t)desc->ny * (size_t)desc->nx;
        const size_t c_bytes = (size_t)desc->batch * hw * 2u * sizeof(float);
        const size_t r_bytes = (size_t)desc->batch * hw * sizeof(float);
        const size_t res_bytes =
            (size_t)desc->batch * (size_t)desc->n_iters * sizeof(float);
        const size_t sum_bytes = BM_OPTICS_SUMMARY_FLOATS * sizeof(float);

        if (!check_range4(u_init, u_init_off, c_bytes) ||
            !check_range4(t_amp, target_amp_off, r_bytes) ||
            !check_range4(u_out, u_out_off, c_bytes) ||
            (o_con != nil &&
             !check_range4(o_con, object_constraint_off, r_bytes)) ||
            (res != nil && !check_range4(res, residuals_out_off, res_bytes)) ||
            (sum != nil && !check_range4(sum, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[3] = {{u_out, u_out_off, c_bytes},
                                       {res, residuals_out_off, res_bytes},
                                       {sum, summary_off, sum_bytes}};
        const opt_mtl_range ins[3] = {{u_init, u_init_off, c_bytes},
                                      {t_amp, target_amp_off, r_bytes},
                                      {o_con, object_constraint_off, r_bytes}};
        if (check_opt_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

        BmOpticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;

        st = encode_pr_range(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, 0u,
                             desc->batch, u_init, u_init_off, t_amp,
                             target_amp_off, o_con, object_constraint_off,
                             u_out, u_out_off, res, residuals_out_off, sum,
                             summary_off, sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_optics_epie_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_epie_desc *desc,
    void *diff_intensity_buf, size_t diff_intensity_off, void *pos_xy_buf,
    size_t pos_xy_off, void *obj_init_buf, size_t obj_init_off,
    void *probe_init_buf, size_t probe_init_off, void *obj_out_buf,
    size_t obj_out_off, void *probe_out_buf, size_t probe_out_off,
    void *residuals_out_buf, size_t residuals_out_off, void *summary_buf,
    size_t summary_off, const bm_optics_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_epie_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> diff = (__bridge id<MTLBuffer>)diff_intensity_buf;
        id<MTLBuffer> pos = (__bridge id<MTLBuffer>)pos_xy_buf;
        id<MTLBuffer> oi = (__bridge id<MTLBuffer>)obj_init_buf;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)probe_init_buf;
        id<MTLBuffer> oo = (__bridge id<MTLBuffer>)obj_out_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)probe_out_buf;
        id<MTLBuffer> res = (__bridge id<MTLBuffer>)residuals_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t ohw = (size_t)desc->obj_ny * (size_t)desc->obj_nx;
        const size_t phw = (size_t)desc->probe_ny * (size_t)desc->probe_nx;
        const size_t diff_bytes = (size_t)desc->n_pos * phw * sizeof(float);
        const size_t pos_bytes = (size_t)desc->n_pos * 2u * sizeof(uint32_t);
        const size_t obj_bytes = ohw * 2u * sizeof(float);
        const size_t prb_bytes = phw * 2u * sizeof(float);
        const size_t res_bytes = (size_t)desc->n_epochs * sizeof(float);
        const size_t sum_bytes = BM_OPTICS_SUMMARY_FLOATS * sizeof(float);

        if (!check_range4(diff, diff_intensity_off, diff_bytes) ||
            !check_range4(pos, pos_xy_off, pos_bytes) ||
            !check_range4(oi, obj_init_off, obj_bytes) ||
            !check_range4(pi, probe_init_off, prb_bytes) ||
            !check_range4(oo, obj_out_off, obj_bytes) ||
            !check_range4(po, probe_out_off, prb_bytes) ||
            (res != nil && !check_range4(res, residuals_out_off, res_bytes)) ||
            (sum != nil && !check_range4(sum, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[4] = {{oo, obj_out_off, obj_bytes},
                                       {po, probe_out_off, prb_bytes},
                                       {res, residuals_out_off, res_bytes},
                                       {sum, summary_off, sum_bytes}};
        const opt_mtl_range ins[4] = {{diff, diff_intensity_off, diff_bytes},
                                      {pos, pos_xy_off, pos_bytes},
                                      {oi, obj_init_off, obj_bytes},
                                      {pi, probe_init_off, prb_bytes}};
        if (check_opt_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

        BmOpticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;

        st = encode_epie_cb(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, diff,
                            diff_intensity_off, pos, pos_xy_off, oi,
                            obj_init_off, pi, probe_init_off, oo, obj_out_off,
                            po, probe_out_off, res, residuals_out_off, sum,
                            summary_off, sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_optics_raytrace_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_raytrace_desc *desc,
    void *surfaces_buf, size_t surfaces_off, void *rays_in_buf,
    size_t rays_in_off, void *rays_out_buf, size_t rays_out_off,
    void *status_out_buf, size_t status_out_off, void *summary_buf,
    size_t summary_off, const bm_optics_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_raytrace_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> surfs = (__bridge id<MTLBuffer>)surfaces_buf;
        id<MTLBuffer> rin = (__bridge id<MTLBuffer>)rays_in_buf;
        id<MTLBuffer> rout = (__bridge id<MTLBuffer>)rays_out_buf;
        id<MTLBuffer> sout = (__bridge id<MTLBuffer>)status_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t s_bytes =
            (size_t)desc->n_surfaces * sizeof(bm_optics_surface);
        const size_t in_bytes = (size_t)desc->n_rays * 6u * sizeof(float);
        const size_t out_bytes = (size_t)desc->n_rays * 8u * sizeof(float);
        const size_t st_bytes = (size_t)desc->n_rays * sizeof(uint32_t);
        const size_t sum_bytes = BM_OPTICS_SUMMARY_FLOATS * sizeof(float);

        if (!check_range4(surfs, surfaces_off, s_bytes) ||
            !check_range4(rin, rays_in_off, in_bytes) ||
            !check_range4(rout, rays_out_off, out_bytes) ||
            !check_range4(sout, status_out_off, st_bytes) ||
            (sum != nil && !check_range4(sum, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[3] = {{rout, rays_out_off, out_bytes},
                                       {sout, status_out_off, st_bytes},
                                       {sum, summary_off, sum_bytes}};
        const opt_mtl_range ins[2] = {{surfs, surfaces_off, s_bytes},
                                      {rin, rays_in_off, in_bytes}};
        if (check_opt_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

        BmOpticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;

        st = encode_raytrace_range(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, 0u,
                                   desc->n_rays, 0, 0, 0.0, surfs,
                                   surfaces_off, rin, rays_in_off, rout,
                                   rays_out_off, sout, status_out_off, sum,
                                   summary_off, sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_optics_zernike_psf_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_zernike_desc *desc,
    void *coeffs_in_buf, size_t coeffs_in_off, void *wavefront_in_buf,
    size_t wavefront_in_off, void *pupil_amp_buf, size_t pupil_amp_off,
    void *coeffs_out_buf, size_t coeffs_out_off, void *wavefront_out_buf,
    size_t wavefront_out_off, void *psf_out_buf, size_t psf_out_off,
    void *mtf_out_buf, size_t mtf_out_off, void *summary_buf,
    size_t summary_off, const bm_optics_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_zernike_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ci = (__bridge id<MTLBuffer>)coeffs_in_buf;
        id<MTLBuffer> wi = (__bridge id<MTLBuffer>)wavefront_in_buf;
        id<MTLBuffer> pa = (__bridge id<MTLBuffer>)pupil_amp_buf;
        id<MTLBuffer> co = (__bridge id<MTLBuffer>)coeffs_out_buf;
        id<MTLBuffer> wo = (__bridge id<MTLBuffer>)wavefront_out_buf;
        id<MTLBuffer> psf = (__bridge id<MTLBuffer>)psf_out_buf;
        id<MTLBuffer> mtf = (__bridge id<MTLBuffer>)mtf_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        if (desc->mode == BM_OPTICS_ZERNIKE_SYNTH_PSF) {
            if (ci == nil || psf == nil || wi != nil || co != nil) {
                return BM_ERR_ARG;
            }
        } else if (desc->mode == BM_OPTICS_ZERNIKE_FIT) {
            if (wi == nil || co == nil || ci != nil || wo != nil) {
                return BM_ERR_ARG;
            }
        } else {
            if (ci == nil || wo == nil || wi != nil || co != nil ||
                psf != nil || mtf != nil) {
                return BM_ERR_ARG;
            }
        }

        const size_t hw = (size_t)desc->ny * (size_t)desc->nx;
        const size_t c_bytes =
            (size_t)desc->batch * (size_t)desc->n_modes * sizeof(float);
        const size_t f_bytes = (size_t)desc->batch * hw * sizeof(float);
        const size_t a_bytes = hw * sizeof(float);
        const size_t sum_bytes = BM_OPTICS_SUMMARY_FLOATS * sizeof(float);

        if ((ci != nil && !check_range4(ci, coeffs_in_off, c_bytes)) ||
            (wi != nil && !check_range4(wi, wavefront_in_off, f_bytes)) ||
            (pa != nil && !check_range4(pa, pupil_amp_off, a_bytes)) ||
            (co != nil && !check_range4(co, coeffs_out_off, c_bytes)) ||
            (wo != nil && !check_range4(wo, wavefront_out_off, f_bytes)) ||
            (psf != nil && !check_range4(psf, psf_out_off, f_bytes)) ||
            (mtf != nil && !check_range4(mtf, mtf_out_off, f_bytes)) ||
            (sum != nil && !check_range4(sum, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[5] = {{co, coeffs_out_off, c_bytes},
                                       {wo, wavefront_out_off, f_bytes},
                                       {psf, psf_out_off, f_bytes},
                                       {mtf, mtf_out_off, f_bytes},
                                       {sum, summary_off, sum_bytes}};
        const opt_mtl_range ins[3] = {{ci, coeffs_in_off, c_bytes},
                                      {wi, wavefront_in_off, f_bytes},
                                      {pa, pupil_amp_off, a_bytes}};
        if (check_opt_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

        BmOpticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;

        st = encode_zernike_range(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, 0u,
                                  desc->batch, ci, coeffs_in_off, wi,
                                  wavefront_in_off, pa, pupil_amp_off, co,
                                  coeffs_out_off, wo, wavefront_out_off, psf,
                                  psf_out_off, mtf, mtf_out_off, sum,
                                  summary_off, sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous APIs (AUTO, CPU, GPU, and Whole-Machine HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_optics_propagate_f32(bm_gpu_optics *ctx,
                                      const bm_optics_propagate_desc *desc,
                                      void *u_in_buf, void *lambdas_buf,
                                      void *u_out_buf,
                                      const bm_optics_params *params,
                                      bm_optics_propagate_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_propagate_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> u_in = (__bridge id<MTLBuffer>)u_in_buf;
        id<MTLBuffer> lam = (__bridge id<MTLBuffer>)lambdas_buf;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_buf;

        const size_t f_bytes = (size_t)desc->batch * (size_t)desc->ny *
                               (size_t)desc->nx * 2u * sizeof(float);
        const size_t lam_bytes = (size_t)desc->batch * sizeof(float);
        if (!check_range4(u_in, 0u, f_bytes) ||
            !check_range4(u_out, 0u, f_bytes) ||
            (lam != nil && !check_range4(lam, 0u, lam_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[1] = {{u_out, 0u, f_bytes}};
        const opt_mtl_range ins[2] = {{u_in, 0u, f_bytes},
                                      {lam, 0u, lam_bytes}};
        if (check_opt_overlaps(outs, 1u, ins, 2u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(u_in) || is_private_buf(u_out) ||
                             (lam != nil && is_private_buf(lam));
        if ((ctx->mode == BM_OPTICS_CPU || ctx->mode == BM_OPTICS_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t total_elems =
            (uint64_t)desc->batch * (uint64_t)desc->ny * (uint64_t)desc->nx;
        bm_optics_mode eff = ctx->mode;
        if (eff == BM_OPTICS_AUTO) {
            eff = (!has_priv && total_elems <= 65536ull) ? BM_OPTICS_CPU
                                                         : BM_OPTICS_GPU;
        }

        if (eff == BM_OPTICS_CPU) {
            return bm_cpu_optics_propagate_f32(
                desc, (const float *)u_in.contents,
                lam != nil ? (const float *)lam.contents : NULL,
                (float *)u_out.contents, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;
        const double darea = (double)desc->dx * (double)desc->dy;

        if (eff == BM_OPTICS_HETERO && desc->batch >= 2u) {
            const uint64_t key = mix_key(
                ((uint64_t)desc->batch << 32) | ((uint64_t)desc->ny << 16) |
                    desc->nx,
                ((uint64_t)desc->method << 32) | ((uint64_t)desc->flags << 1) |
                    (lam != nil ? 1ull : 0ull),
                ((uint64_t)f32_bits(desc->z) << 32) | f32_bits(desc->lambda),
                threads);
            const double total_work = (double)total_elems;
            const uint64_t item_bytes =
                (uint64_t)desc->ny * (uint64_t)desc->nx * 8ull;

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, OPT_OP_PROP, key);
            const double frac = hetero_choose_frac(ctx, OPT_OP_PROP, key,
                                                   total_work, 0.81);
            const uint32_t split =
                split_items_128b(desc->batch, frac, item_bytes);
            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_optics_propagate_f32(
                    desc, (const float *)u_in.contents,
                    lam != nil ? (const float *)lam.contents : NULL,
                    (float *)u_out.contents, params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, OPT_OP_PROP, key, total_work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_propagate_range(
                lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc, 0u, split,
                u_in, 0u, lam, 0u, u_out, 0u, nil, 0u, info != NULL ? 1 : 0, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t sig = (cal_wait || info != NULL) ? 0ull
                                                            : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t_submit = bm_cpu_now_ns();
            [cb commit];

            double c_pin = 0.0, c_pout = 0.0, c_ma = 0.0;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_optics_propagate_range_f32(
                desc, (const float *)u_in.contents,
                lam != nil ? (const float *)lam.contents : NULL,
                (float *)u_out.contents, split, desc->batch,
                info != NULL ? &c_pin : NULL, info != NULL ? &c_pout : NULL,
                info != NULL ? &c_ma : NULL, threads);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;
            const int gpu_early =
                (sig != 0ull && ctx->event.signaledValue >= sig) ? 1 : 0;

            bm_status cb_st = BM_OK;
            uint64_t gns = 0ull;
            if (sig == 0ull) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    cb_st = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
                }
            } else {
                cb_st = wait_event_spin(ctx, sig);
                if (cb_st == BM_OK &&
                    cb.status == MTLCommandBufferStatusError) {
                    cb_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall = bm_cpu_now_ns() - t_submit;

            bm_status gst = cb_st;
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            if (gst == BM_OK) gst = state_err_to_status(gstate->err_flags);

            bm_status fst = merge_status(gst, cst);
            if (fst == BM_OK) {
                const double g_work =
                    (double)split * (double)desc->ny * (double)desc->nx;
                const double c_work = (double)(desc->batch - split) *
                                      (double)desc->ny * (double)desc->nx;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns)
                        : 0ull;
                hetero_record(ctx, OPT_OP_PROP, key, g_work, c_work, gns,
                              cpu_ns, lns, sig == 0ull ? 1 : 0, gpu_early);
                if (info != NULL) {
                    double sc0 = (double)gstate->scale0;
                    double sc1 = (double)gstate->scale1;
                    double g_pin =
                        ((double)gstate->s0_hi + (double)gstate->s0_lo) *
                        (sc0 * sc0) * darea;
                    double g_pout =
                        ((double)gstate->s1_hi + (double)gstate->s1_lo) *
                        (sc1 * sc1) * darea;
                    double g_ma = (double)gstate->s2_hi;
                    double pin = (g_pin + c_pin) / (double)desc->batch;
                    double pout = (g_pout + c_pout) / (double)desc->batch;
                    double ma = g_ma > c_ma ? g_ma : c_ma;
                    if (!isfinite(pin) || !isfinite(pout) || !isfinite(ma)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->power_in = pin;
                        info->power_out = pout;
                        info->max_abs = ma;
                        info->gpu_ns = (double)gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU synchronous path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_propagate_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                                    desc, 0u, desc->batch, u_in, 0u, lam, 0u,
                                    u_out, 0u, nil, 0u, info != NULL ? 1 : 0,
                                    0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gstate->err_flags);
            if (st == BM_OK && info != NULL) {
                double sc0 = (double)gstate->scale0;
                double sc1 = (double)gstate->scale1;
                double pin = ((double)gstate->s0_hi + (double)gstate->s0_lo) *
                             (sc0 * sc0) * darea / (double)desc->batch;
                double pout = ((double)gstate->s1_hi + (double)gstate->s1_lo) *
                              (sc1 * sc1) * darea / (double)desc->batch;
                double ma = (double)gstate->s2_hi;
                if (!isfinite(pin) || !isfinite(pout) || !isfinite(ma)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->power_in = pin;
                    info->power_out = pout;
                    info->max_abs = ma;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_optics_phase_retrieve_f32(
    bm_gpu_optics *ctx, const bm_optics_phase_retrieve_desc *desc,
    void *u_init_buf, void *target_amp_buf, void *object_constraint_buf,
    void *u_out_buf, void *residuals_out_buf, const bm_optics_params *params,
    bm_optics_phase_retrieve_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_phase_retrieve_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> u_init = (__bridge id<MTLBuffer>)u_init_buf;
        id<MTLBuffer> t_amp = (__bridge id<MTLBuffer>)target_amp_buf;
        id<MTLBuffer> o_con = (__bridge id<MTLBuffer>)object_constraint_buf;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> res = (__bridge id<MTLBuffer>)residuals_out_buf;

        const size_t hw = (size_t)desc->ny * (size_t)desc->nx;
        const size_t c_bytes = (size_t)desc->batch * hw * 2u * sizeof(float);
        const size_t r_bytes = (size_t)desc->batch * hw * sizeof(float);
        const size_t res_bytes =
            (size_t)desc->batch * (size_t)desc->n_iters * sizeof(float);
        if (!check_range4(u_init, 0u, c_bytes) ||
            !check_range4(t_amp, 0u, r_bytes) ||
            !check_range4(u_out, 0u, c_bytes) ||
            (o_con != nil && !check_range4(o_con, 0u, r_bytes)) ||
            (res != nil && !check_range4(res, 0u, res_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[2] = {{u_out, 0u, c_bytes},
                                       {res, 0u, res_bytes}};
        const opt_mtl_range ins[3] = {{u_init, 0u, c_bytes},
                                      {t_amp, 0u, r_bytes},
                                      {o_con, 0u, r_bytes}};
        if (check_opt_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(u_init) || is_private_buf(t_amp) ||
                             is_private_buf(u_out) ||
                             (o_con != nil && is_private_buf(o_con)) ||
                             (res != nil && is_private_buf(res));
        if ((ctx->mode == BM_OPTICS_CPU || ctx->mode == BM_OPTICS_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t total_work_u = (uint64_t)desc->batch * (uint64_t)hw *
                                      (uint64_t)desc->n_iters;
        bm_optics_mode eff = ctx->mode;
        if (eff == BM_OPTICS_AUTO) {
            eff = (!has_priv && total_work_u <= 131072ull) ? BM_OPTICS_CPU
                                                           : BM_OPTICS_GPU;
        }

        if (eff == BM_OPTICS_CPU) {
            return bm_cpu_optics_phase_retrieve_f32(
                desc, (const float *)u_init.contents,
                (const float *)t_amp.contents,
                o_con != nil ? (const float *)o_con.contents : NULL,
                (float *)u_out.contents,
                res != nil ? (float *)res.contents : NULL, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;

        if (eff == BM_OPTICS_HETERO && desc->batch >= 2u) {
            const uint64_t key = mix_key(
                ((uint64_t)desc->batch << 32) | ((uint64_t)desc->ny << 16) |
                    desc->nx,
                ((uint64_t)desc->n_iters << 32) |
                    ((uint64_t)desc->method << 8) | desc->flags,
                ((uint64_t)(o_con != nil) << 1) | (uint64_t)(res != nil),
                threads);
            const double total_work = (double)total_work_u;
            // Must align BOTH field slices and residuals_out (n_iters * 4B)
            uint64_t step_f = cacheline_step_u64((uint64_t)hw * 8ull);
            uint64_t step_r = (res != nil)
                                  ? cacheline_step_u64(
                                        (uint64_t)desc->n_iters * 4ull)
                                  : 1ull;
            uint64_t step_lcm = (step_f / gcd_u64(step_f, step_r)) * step_r;
            // Encode item_bytes that yields cacheline_step == step_lcm
            // Better: compute aligned split directly using step_lcm.

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, OPT_OP_PR, key);
            const double frac = hetero_choose_frac(ctx, OPT_OP_PR, key,
                                                   total_work, 0.78);
            uint32_t split = 0u;
            if (frac > 0.0 && step_lcm < (uint64_t)desc->batch) {
                uint64_t want = (uint64_t)llround((double)desc->batch * frac);
                uint64_t al = ((want + step_lcm / 2ull) / step_lcm) * step_lcm;
                if (al == 0ull) al = step_lcm;
                if (al >= (uint64_t)desc->batch) {
                    al = (((uint64_t)desc->batch - 1ull) / step_lcm) * step_lcm;
                }
                split = (uint32_t)al;
            }

            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_optics_phase_retrieve_f32(
                    desc, (const float *)u_init.contents,
                    (const float *)t_amp.contents,
                    o_con != nil ? (const float *)o_con.contents : NULL,
                    (float *)u_out.contents,
                    res != nil ? (float *)res.contents : NULL, params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, OPT_OP_PR, key, total_work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_pr_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                                 desc, 0u, split, u_init, 0u, t_amp, 0u, o_con,
                                 0u, u_out, 0u, res, 0u, nil, 0u,
                                 info != NULL ? 1 : 0, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t sig = (cal_wait || info != NULL) ? 0ull
                                                            : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t_submit = bm_cpu_now_ns();
            [cb commit];

            double c_r0 = 0.0, c_rf = 0.0, c_ma = 0.0;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_optics_phase_retrieve_range_f32(
                desc, (const float *)u_init.contents,
                (const float *)t_amp.contents,
                o_con != nil ? (const float *)o_con.contents : NULL,
                (float *)u_out.contents,
                res != nil ? (float *)res.contents : NULL, split, desc->batch,
                info != NULL ? &c_r0 : NULL, info != NULL ? &c_rf : NULL,
                info != NULL ? &c_ma : NULL, threads);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;
            const int gpu_early =
                (sig != 0ull && ctx->event.signaledValue >= sig) ? 1 : 0;

            bm_status cb_st = BM_OK;
            uint64_t gns = 0ull;
            if (sig == 0ull) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    cb_st = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
                }
            } else {
                cb_st = wait_event_spin(ctx, sig);
                if (cb_st == BM_OK &&
                    cb.status == MTLCommandBufferStatusError) {
                    cb_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall = bm_cpu_now_ns() - t_submit;

            bm_status gst = cb_st;
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            if (gst == BM_OK) gst = state_err_to_status(gstate->err_flags);

            bm_status fst = merge_status(gst, cst);
            if (fst == BM_OK) {
                const double g_work =
                    (double)split * (double)hw * (double)desc->n_iters;
                const double c_work = (double)(desc->batch - split) *
                                      (double)hw * (double)desc->n_iters;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns)
                        : 0ull;
                hetero_record(ctx, OPT_OP_PR, key, g_work, c_work, gns, cpu_ns,
                              lns, sig == 0ull ? 1 : 0, gpu_early);
                if (info != NULL) {
                    double g_r0 =
                        (double)gstate->s0_hi + (double)gstate->s0_lo;
                    double g_rf =
                        (double)gstate->s1_hi + (double)gstate->s1_lo;
                    double g_ma = (double)gstate->s2_hi;
                    double r0 = (g_r0 + c_r0) / (double)desc->batch;
                    double rf = (g_rf + c_rf) / (double)desc->batch;
                    double ma = g_ma > c_ma ? g_ma : c_ma;
                    if (!isfinite(r0) || !isfinite(rf) || !isfinite(ma)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->initial_residual = r0;
                        info->final_residual = rf;
                        info->max_abs = ma;
                        info->gpu_ns = (double)gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU synchronous path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_pr_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc,
                             0u, desc->batch, u_init, 0u, t_amp, 0u, o_con, 0u,
                             u_out, 0u, res, 0u, nil, 0u, info != NULL ? 1 : 0,
                             0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gstate->err_flags);
            if (st == BM_OK && info != NULL) {
                double r0 = ((double)gstate->s0_hi + (double)gstate->s0_lo) /
                            (double)desc->batch;
                double rf = ((double)gstate->s1_hi + (double)gstate->s1_lo) /
                            (double)desc->batch;
                double ma = (double)gstate->s2_hi;
                if (!isfinite(r0) || !isfinite(rf) || !isfinite(ma)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->initial_residual = r0;
                    info->final_residual = rf;
                    info->max_abs = ma;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_optics_epie_f32(bm_gpu_optics *ctx,
                                 const bm_optics_epie_desc *desc,
                                 void *diff_intensity_buf, void *pos_xy_buf,
                                 void *obj_init_buf, void *probe_init_buf,
                                 void *obj_out_buf, void *probe_out_buf,
                                 void *residuals_out_buf,
                                 const bm_optics_params *params,
                                 bm_optics_epie_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_epie_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> diff = (__bridge id<MTLBuffer>)diff_intensity_buf;
        id<MTLBuffer> pos = (__bridge id<MTLBuffer>)pos_xy_buf;
        id<MTLBuffer> oi = (__bridge id<MTLBuffer>)obj_init_buf;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)probe_init_buf;
        id<MTLBuffer> oo = (__bridge id<MTLBuffer>)obj_out_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)probe_out_buf;
        id<MTLBuffer> res = (__bridge id<MTLBuffer>)residuals_out_buf;

        const size_t ohw = (size_t)desc->obj_ny * (size_t)desc->obj_nx;
        const size_t phw = (size_t)desc->probe_ny * (size_t)desc->probe_nx;
        const size_t diff_bytes = (size_t)desc->n_pos * phw * sizeof(float);
        const size_t pos_bytes = (size_t)desc->n_pos * 2u * sizeof(uint32_t);
        const size_t obj_bytes = ohw * 2u * sizeof(float);
        const size_t prb_bytes = phw * 2u * sizeof(float);
        const size_t res_bytes = (size_t)desc->n_epochs * sizeof(float);

        if (!check_range4(diff, 0u, diff_bytes) ||
            !check_range4(pos, 0u, pos_bytes) ||
            !check_range4(oi, 0u, obj_bytes) ||
            !check_range4(pi, 0u, prb_bytes) ||
            !check_range4(oo, 0u, obj_bytes) ||
            !check_range4(po, 0u, prb_bytes) ||
            (res != nil && !check_range4(res, 0u, res_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[3] = {{oo, 0u, obj_bytes},
                                       {po, 0u, prb_bytes},
                                       {res, 0u, res_bytes}};
        const opt_mtl_range ins[4] = {{diff, 0u, diff_bytes},
                                      {pos, 0u, pos_bytes},
                                      {oi, 0u, obj_bytes},
                                      {pi, 0u, prb_bytes}};
        if (check_opt_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(diff) || is_private_buf(pos) ||
                             is_private_buf(oi) || is_private_buf(pi) ||
                             is_private_buf(oo) || is_private_buf(po) ||
                             (res != nil && is_private_buf(res));
        if ((ctx->mode == BM_OPTICS_CPU || ctx->mode == BM_OPTICS_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        bm_optics_mode eff = ctx->mode;
        if (eff == BM_OPTICS_AUTO) {
            const uint64_t work = (uint64_t)desc->n_pos * (uint64_t)phw *
                                  (uint64_t)desc->n_epochs;
            eff = (!has_priv && work <= 65536ull) ? BM_OPTICS_CPU
                                                  : BM_OPTICS_GPU;
        }
        if (eff == BM_OPTICS_CPU) {
            return bm_cpu_optics_epie_f32(
                desc, (const float *)diff.contents,
                (const uint32_t *)pos.contents, (const float *)oi.contents,
                (const float *)pi.contents, (float *)oo.contents,
                (float *)po.contents, res != nil ? (float *)res.contents : NULL,
                params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_epie_cb(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc,
                            diff, 0u, pos, 0u, oi, 0u, pi, 0u, oo, 0u, po, 0u,
                            res, 0u, nil, 0u, info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gstate->err_flags);
            if (st == BM_OK && info != NULL) {
                double r0 = (double)gstate->s0_hi;
                double rf = (double)gstate->s1_hi;
                double oma = (double)gstate->s2_hi;
                double pma = (double)gstate->s3_hi;
                if (!isfinite(r0) || !isfinite(rf) || !isfinite(oma) ||
                    !isfinite(pma)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->initial_residual = r0;
                    info->final_residual = rf;
                    info->obj_max_abs = oma;
                    info->probe_max_abs = pma;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_optics_raytrace_f32(bm_gpu_optics *ctx,
                                     const bm_optics_raytrace_desc *desc,
                                     void *surfaces_buf, void *rays_in_buf,
                                     void *rays_out_buf, void *status_out_buf,
                                     const bm_optics_params *params,
                                     bm_optics_raytrace_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_raytrace_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> surfs = (__bridge id<MTLBuffer>)surfaces_buf;
        id<MTLBuffer> rin = (__bridge id<MTLBuffer>)rays_in_buf;
        id<MTLBuffer> rout = (__bridge id<MTLBuffer>)rays_out_buf;
        id<MTLBuffer> sout = (__bridge id<MTLBuffer>)status_out_buf;

        const size_t s_bytes =
            (size_t)desc->n_surfaces * sizeof(bm_optics_surface);
        const size_t in_bytes = (size_t)desc->n_rays * 6u * sizeof(float);
        const size_t out_bytes = (size_t)desc->n_rays * 8u * sizeof(float);
        const size_t st_bytes = (size_t)desc->n_rays * sizeof(uint32_t);
        if (!check_range4(surfs, 0u, s_bytes) ||
            !check_range4(rin, 0u, in_bytes) ||
            !check_range4(rout, 0u, out_bytes) ||
            !check_range4(sout, 0u, st_bytes)) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[2] = {{rout, 0u, out_bytes},
                                       {sout, 0u, st_bytes}};
        const opt_mtl_range ins[2] = {{surfs, 0u, s_bytes},
                                      {rin, 0u, in_bytes}};
        if (check_opt_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(surfs) || is_private_buf(rin) ||
                             is_private_buf(rout) || is_private_buf(sout);
        if ((ctx->mode == BM_OPTICS_CPU || ctx->mode == BM_OPTICS_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t total_work_u =
            (uint64_t)desc->n_rays * (uint64_t)desc->n_surfaces;
        bm_optics_mode eff = ctx->mode;
        if (eff == BM_OPTICS_AUTO) {
            eff = (!has_priv && total_work_u <= 131072ull) ? BM_OPTICS_CPU
                                                           : BM_OPTICS_GPU;
        }
        if (eff == BM_OPTICS_CPU) {
            return bm_cpu_optics_raytrace_f32(
                desc, (const bm_optics_surface *)surfs.contents,
                (const float *)rin.contents, (float *)rout.contents,
                (uint32_t *)sout.contents, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;

        if (eff == BM_OPTICS_HETERO && desc->n_rays >= 64u) {
            const bm_optics_surface *hs =
                (const bm_optics_surface *)surfs.contents;
            const float *hrin = (const float *)rin.contents;
            int serr = 0;
            for (uint32_t j = 0u; j < desc->n_surfaces; j++) {
                bm_status sst = bm_optics_surface_check(&hs[j]);
                if (sst == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
                if (sst != BM_OK) serr = 2;
            }
            if (serr == 2) {
                for (size_t i = 0u; i < (size_t)desc->n_rays * 6u; i++) {
                    if (!isfinite(hrin[i])) return BM_ERR_NONFINITE;
                }
                return BM_ERR_RANGE;
            }
            double ref_opl = 0.0;
            int has_ref_opl = 0;
            if (desc->chief_ray_idx != BM_OPTICS_CHIEF_NONE) {
                float c7[7];
                double copl_d = 0.0;
                uint32_t cst_r = 0u;
                int ce = bm_optics_raytrace_single_f32(
                    hs, desc->n_surfaces, desc->n_init,
                    hrin + (size_t)desc->chief_ray_idx * 6u, c7, &copl_d,
                    &cst_r);
                if (ce == 1) return BM_ERR_NONFINITE;
                if (ce == 2) {
                    for (size_t i = 0u; i < (size_t)desc->n_rays * 6u; i++) {
                        if (!isfinite(hrin[i])) return BM_ERR_NONFINITE;
                    }
                    return BM_ERR_RANGE;
                }
                if (cst_r == BM_OPTICS_RAY_VALID) {
                    ref_opl = copl_d;
                    has_ref_opl = 1;
                }
            }

            const uint64_t key = mix_key(
                ((uint64_t)desc->n_rays << 16) | desc->n_surfaces,
                (uint64_t)(desc->chief_ray_idx != BM_OPTICS_CHIEF_NONE),
                f32_bits(desc->lambda), threads);
            const double total_work = (double)total_work_u;
            // Align on 32 rays = 1024 B rays_out (8x128B) & 128 B status_out (1x128B)
            const uint64_t step = 32ull;

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, OPT_OP_RT, key);
            const double frac = hetero_choose_frac(ctx, OPT_OP_RT, key,
                                                   total_work, 0.975);
            uint32_t split = 0u;
            if (frac > 0.0 && step < (uint64_t)desc->n_rays) {
                uint64_t want = (uint64_t)llround((double)desc->n_rays * frac);
                uint64_t al = ((want + step / 2ull) / step) * step;
                if (al == 0ull) al = step;
                if (al >= (uint64_t)desc->n_rays) {
                    al = (((uint64_t)desc->n_rays - 1ull) / step) * step;
                }
                split = (uint32_t)al;
            }
            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_optics_raytrace_f32(
                    desc, hs, hrin, (float *)rout.contents,
                    (uint32_t *)sout.contents, params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, OPT_OP_RT, key, total_work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_raytrace_range(
                lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc, 0u, split, 1,
                has_ref_opl, ref_opl, surfs, 0u, rin, 0u, rout, 0u, sout, 0u,
                nil, 0u, info != NULL ? 1 : 0, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t sig = (cal_wait || info != NULL) ? 0ull
                                                            : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t_submit = bm_cpu_now_ns();
            [cb commit];

            uint32_t c_nv = 0u, c_nvig = 0u, c_ntir = 0u, c_nmiss = 0u;
            double c_mx = 0.0, c_my = 0.0, c_m2 = 0.0, c_opd2 = 0.0;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_optics_raytrace_range_f32(
                desc, hs, hrin, (float *)rout.contents,
                (uint32_t *)sout.contents, split, desc->n_rays, ref_opl,
                has_ref_opl, 0, &c_nv, &c_nvig, &c_ntir, &c_nmiss, &c_mx, &c_my,
                &c_m2, &c_opd2, threads);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;
            const int gpu_early =
                (sig != 0ull && ctx->event.signaledValue >= sig) ? 1 : 0;

            bm_status cb_st = BM_OK;
            uint64_t gns = 0ull;
            if (sig == 0ull) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    cb_st = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
                }
            } else {
                cb_st = wait_event_spin(ctx, sig);
                if (cb_st == BM_OK &&
                    cb.status == MTLCommandBufferStatusError) {
                    cb_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall = bm_cpu_now_ns() - t_submit;

            bm_status gst = cb_st;
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            if (gst == BM_OK) gst = state_err_to_status(gstate->err_flags);

            bm_status fst = merge_status(gst, cst);
            if (fst == BM_OK) {
                const double g_work = (double)split * (double)desc->n_surfaces;
                const double c_work =
                    (double)(desc->n_rays - split) * (double)desc->n_surfaces;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns)
                        : 0ull;
                hetero_record(ctx, OPT_OP_RT, key, g_work, c_work, gns, cpu_ns,
                              lns, sig == 0ull ? 1 : 0, gpu_early);
                if (info != NULL) {
                    const uint32_t g_nv = gstate->n_valid;
                    const uint32_t tot_nv = g_nv + c_nv;
                    const double g_mx = (double)gstate->s0_hi;
                    const double g_my = (double)gstate->s1_hi;
                    const double sc0 = (double)gstate->scale0;
                    const double sc1 = (double)gstate->scale1;
                    const double g_m2 =
                        ((double)gstate->s2_hi + (double)gstate->s2_lo) *
                        (sc0 * sc0);
                    const double g_opd2 =
                        ((double)gstate->s3_hi + (double)gstate->s3_lo) *
                        (sc1 * sc1);
                    double mx = 0.0, my = 0.0, m2 = 0.0;
                    if (tot_nv > 0u) {
                        if (g_nv == 0u) {
                            mx = c_mx;
                            my = c_my;
                            m2 = c_m2;
                        } else if (c_nv == 0u) {
                            mx = g_mx;
                            my = g_my;
                            m2 = g_m2;
                        } else {
                            double na = (double)g_nv, nb = (double)c_nv;
                            double nt = (double)tot_nv;
                            double dx = c_mx - g_mx, dy = c_my - g_my;
                            mx = (na * g_mx + nb * c_mx) / nt;
                            my = (na * g_my + nb * c_my) / nt;
                            m2 = g_m2 + c_m2 +
                                 (dx * dx + dy * dy) * (na * nb / nt);
                        }
                    }
                    double rms_s =
                        tot_nv > 0u ? sqrt(fmax(m2 / (double)tot_nv, 0.0))
                                    : 0.0;
                    double rms_o =
                        tot_nv > 0u
                            ? sqrt(fmax((g_opd2 + c_opd2) / (double)tot_nv,
                                        0.0))
                            : 0.0;
                    if (!isfinite(mx) || !isfinite(my) || !isfinite(rms_s) ||
                        !isfinite(rms_o)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->n_valid = tot_nv;
                        info->n_vignetted = gstate->n_vignetted + c_nvig;
                        info->n_tir = gstate->n_tir + c_ntir;
                        info->n_missed = gstate->n_missed + c_nmiss;
                        info->centroid_x = mx;
                        info->centroid_y = my;
                        info->rms_spot_radius = rms_s;
                        info->rms_opd = rms_o;
                        info->gpu_ns = (double)gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU synchronous path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_raytrace_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                                   desc, 0u, desc->n_rays, 0, 0, 0.0, surfs,
                                   0u, rin, 0u, rout, 0u, sout, 0u, nil, 0u,
                                   info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gstate->err_flags);
            if (st == BM_OK && info != NULL) {
                uint32_t nv = gstate->n_valid;
                double sc0 = (double)gstate->scale0;
                double sc1 = (double)gstate->scale1;
                double m2 = ((double)gstate->s2_hi + (double)gstate->s2_lo) *
                            (sc0 * sc0);
                double opd2 = ((double)gstate->s3_hi + (double)gstate->s3_lo) *
                              (sc1 * sc1);
                double mx = (double)gstate->s0_hi;
                double my = (double)gstate->s1_hi;
                double rms_s =
                    nv > 0u ? sqrt(fmax(m2 / (double)nv, 0.0)) : 0.0;
                double rms_o =
                    nv > 0u ? sqrt(fmax(opd2 / (double)nv, 0.0)) : 0.0;
                if (!isfinite(mx) || !isfinite(my) || !isfinite(rms_s) ||
                    !isfinite(rms_o)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->n_valid = nv;
                    info->n_vignetted = gstate->n_vignetted;
                    info->n_tir = gstate->n_tir;
                    info->n_missed = gstate->n_missed;
                    info->centroid_x = mx;
                    info->centroid_y = my;
                    info->rms_spot_radius = rms_s;
                    info->rms_opd = rms_o;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_optics_zernike_psf_f32(
    bm_gpu_optics *ctx, const bm_optics_zernike_desc *desc, void *coeffs_in_buf,
    void *wavefront_in_buf, void *pupil_amp_buf, void *coeffs_out_buf,
    void *wavefront_out_buf, void *psf_out_buf, void *mtf_out_buf,
    const bm_optics_params *params, bm_optics_zernike_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_optics_zernike_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_optics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> ci = (__bridge id<MTLBuffer>)coeffs_in_buf;
        id<MTLBuffer> wi = (__bridge id<MTLBuffer>)wavefront_in_buf;
        id<MTLBuffer> pa = (__bridge id<MTLBuffer>)pupil_amp_buf;
        id<MTLBuffer> co = (__bridge id<MTLBuffer>)coeffs_out_buf;
        id<MTLBuffer> wo = (__bridge id<MTLBuffer>)wavefront_out_buf;
        id<MTLBuffer> psf = (__bridge id<MTLBuffer>)psf_out_buf;
        id<MTLBuffer> mtf = (__bridge id<MTLBuffer>)mtf_out_buf;

        if (desc->mode == BM_OPTICS_ZERNIKE_SYNTH_PSF) {
            if (ci == nil || psf == nil || wi != nil || co != nil) {
                return BM_ERR_ARG;
            }
        } else if (desc->mode == BM_OPTICS_ZERNIKE_FIT) {
            if (wi == nil || co == nil || ci != nil || wo != nil) {
                return BM_ERR_ARG;
            }
        } else {
            if (ci == nil || wo == nil || wi != nil || co != nil ||
                psf != nil || mtf != nil) {
                return BM_ERR_ARG;
            }
        }

        const size_t hw = (size_t)desc->ny * (size_t)desc->nx;
        const size_t c_bytes =
            (size_t)desc->batch * (size_t)desc->n_modes * sizeof(float);
        const size_t f_bytes = (size_t)desc->batch * hw * sizeof(float);
        const size_t a_bytes = hw * sizeof(float);

        if ((ci != nil && !check_range4(ci, 0u, c_bytes)) ||
            (wi != nil && !check_range4(wi, 0u, f_bytes)) ||
            (pa != nil && !check_range4(pa, 0u, a_bytes)) ||
            (co != nil && !check_range4(co, 0u, c_bytes)) ||
            (wo != nil && !check_range4(wo, 0u, f_bytes)) ||
            (psf != nil && !check_range4(psf, 0u, f_bytes)) ||
            (mtf != nil && !check_range4(mtf, 0u, f_bytes))) {
            return BM_ERR_ARG;
        }
        const opt_mtl_range outs[4] = {{co, 0u, c_bytes},
                                       {wo, 0u, f_bytes},
                                       {psf, 0u, f_bytes},
                                       {mtf, 0u, f_bytes}};
        const opt_mtl_range ins[3] = {{ci, 0u, c_bytes},
                                      {wi, 0u, f_bytes},
                                      {pa, 0u, a_bytes}};
        if (check_opt_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

        const int has_priv = (ci != nil && is_private_buf(ci)) ||
                             (wi != nil && is_private_buf(wi)) ||
                             (pa != nil && is_private_buf(pa)) ||
                             (co != nil && is_private_buf(co)) ||
                             (wo != nil && is_private_buf(wo)) ||
                             (psf != nil && is_private_buf(psf)) ||
                             (mtf != nil && is_private_buf(mtf));
        if ((ctx->mode == BM_OPTICS_CPU || ctx->mode == BM_OPTICS_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t total_work_u = (uint64_t)desc->batch * (uint64_t)hw *
                                      (uint64_t)(desc->n_modes + 8u);
        bm_optics_mode eff = ctx->mode;
        if (eff == BM_OPTICS_AUTO) {
            eff = (!has_priv && total_work_u <= 1048576ull) ? BM_OPTICS_CPU
                                                            : BM_OPTICS_GPU;
        }
        if (eff == BM_OPTICS_CPU) {
            return bm_cpu_optics_zernike_psf_f32(
                desc, ci != nil ? (const float *)ci.contents : NULL,
                wi != nil ? (const float *)wi.contents : NULL,
                pa != nil ? (const float *)pa.contents : NULL,
                co != nil ? (float *)co.contents : NULL,
                wo != nil ? (float *)wo.contents : NULL,
                psf != nil ? (float *)psf.contents : NULL,
                mtf != nil ? (float *)mtf.contents : NULL, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;

        if (eff == BM_OPTICS_HETERO && desc->batch >= 2u) {
            const uint64_t key = mix_key(
                ((uint64_t)desc->batch << 32) | ((uint64_t)desc->ny << 16) |
                    desc->nx,
                ((uint64_t)desc->n_modes << 16) | ((uint64_t)desc->mode << 8) |
                    desc->flags,
                ((uint64_t)(pa != nil) << 3) | ((uint64_t)(wo != nil) << 2) |
                    ((uint64_t)(psf != nil) << 1) | (uint64_t)(mtf != nil),
                ((uint64_t)f32_bits(desc->pupil_radius) << 16) | threads);
            const double total_work = (double)total_work_u;
            uint64_t step_f = cacheline_step_u64((uint64_t)hw * 4ull);
            uint64_t step_c =
                (co != nil)
                    ? cacheline_step_u64((uint64_t)desc->n_modes * 4ull)
                    : 1ull;
            uint64_t step_lcm = (step_f / gcd_u64(step_f, step_c)) * step_c;

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, OPT_OP_ZERN, key);
            const double frac = hetero_choose_frac(ctx, OPT_OP_ZERN, key,
                                                   total_work, 0.84);
            uint32_t split = 0u;
            if (frac > 0.0 && step_lcm < (uint64_t)desc->batch) {
                uint64_t want = (uint64_t)llround((double)desc->batch * frac);
                uint64_t al = ((want + step_lcm / 2ull) / step_lcm) * step_lcm;
                if (al == 0ull) al = step_lcm;
                if (al >= (uint64_t)desc->batch) {
                    al = (((uint64_t)desc->batch - 1ull) / step_lcm) * step_lcm;
                }
                split = (uint32_t)al;
            }
            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_optics_zernike_psf_f32(
                    desc, ci != nil ? (const float *)ci.contents : NULL,
                    wi != nil ? (const float *)wi.contents : NULL,
                    pa != nil ? (const float *)pa.contents : NULL,
                    co != nil ? (float *)co.contents : NULL,
                    wo != nil ? (float *)wo.contents : NULL,
                    psf != nil ? (float *)psf.contents : NULL,
                    mtf != nil ? (float *)mtf.contents : NULL, params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, OPT_OP_ZERN, key, total_work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_zernike_range(
                lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc, 0u, split,
                ci, 0u, wi, 0u, pa, 0u, co, 0u, wo, 0u, psf, 0u, mtf, 0u, nil,
                0u, info != NULL ? 1 : 0, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t sig = (cal_wait || info != NULL) ? 0ull
                                                            : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t_submit = bm_cpu_now_ns();
            [cb commit];

            double c_st = 0.0, c_rms = 0.0, c_ps = 0.0;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_optics_zernike_psf_range_f32(
                desc, ci != nil ? (const float *)ci.contents : NULL,
                wi != nil ? (const float *)wi.contents : NULL,
                pa != nil ? (const float *)pa.contents : NULL,
                co != nil ? (float *)co.contents : NULL,
                wo != nil ? (float *)wo.contents : NULL,
                psf != nil ? (float *)psf.contents : NULL,
                mtf != nil ? (float *)mtf.contents : NULL, split, desc->batch,
                info != NULL ? &c_st : NULL, info != NULL ? &c_rms : NULL,
                info != NULL ? &c_ps : NULL, threads);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;
            const int gpu_early =
                (sig != 0ull && ctx->event.signaledValue >= sig) ? 1 : 0;

            bm_status cb_st = BM_OK;
            uint64_t gns = 0ull;
            if (sig == 0ull) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    cb_st = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
                }
            } else {
                cb_st = wait_event_spin(ctx, sig);
                if (cb_st == BM_OK &&
                    cb.status == MTLCommandBufferStatusError) {
                    cb_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall = bm_cpu_now_ns() - t_submit;

            bm_status gst = cb_st;
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            if (gst == BM_OK) gst = state_err_to_status(gstate->err_flags);

            bm_status fst = merge_status(gst, cst);
            if (fst == BM_OK) {
                const double g_work = (double)split * (double)hw *
                                      (double)(desc->n_modes + 8u);
                const double c_work = (double)(desc->batch - split) *
                                      (double)hw * (double)(desc->n_modes + 8u);
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns)
                        : 0ull;
                hetero_record(ctx, OPT_OP_ZERN, key, g_work, c_work, gns,
                              cpu_ns, lns, sig == 0ull ? 1 : 0, gpu_early);
                if (info != NULL) {
                    double g_st =
                        (double)gstate->s0_hi + (double)gstate->s0_lo;
                    double g_rms =
                        (double)gstate->s1_hi + (double)gstate->s1_lo;
                    double g_ps =
                        (double)gstate->s2_hi + (double)gstate->s2_lo;
                    double st_v = (g_st + c_st) / (double)desc->batch;
                    double rms_v = (g_rms + c_rms) / (double)desc->batch;
                    double ps_v = (g_ps + c_ps) / (double)desc->batch;
                    if (!isfinite(st_v) || !isfinite(rms_v) ||
                        !isfinite(ps_v)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->strehl_ratio = st_v;
                        info->rms_wfe = rms_v;
                        info->psf_sum = ps_v;
                        info->gpu_ns = (double)gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU synchronous path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_zernike_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                                  desc, 0u, desc->batch, ci, 0u, wi, 0u, pa, 0u,
                                  co, 0u, wo, 0u, psf, 0u, mtf, 0u, nil, 0u,
                                  info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_opt_state *gstate =
                (const gpu_opt_state *)ctx->sync_scratch->_sh[OPT_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gstate->err_flags);
            if (st == BM_OK && info != NULL) {
                double st_v = ((double)gstate->s0_hi + (double)gstate->s0_lo) /
                              (double)desc->batch;
                double rms_v = ((double)gstate->s1_hi + (double)gstate->s1_lo) /
                               (double)desc->batch;
                double ps_v = ((double)gstate->s2_hi + (double)gstate->s2_lo) /
                              (double)desc->batch;
                if (!isfinite(st_v) || !isfinite(rms_v) || !isfinite(ps_v)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->strehl_ratio = st_v;
                    info->rms_wfe = rms_v;
                    info->psf_sum = ps_v;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
