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

#include <baremetal/gfd.h>
#include <baremetal/timing.h>

// Hidden CPU helpers from src/cpu_gfd.c for unified-memory HETERO and tables.
__attribute__((visibility("hidden"))) bm_status
bm_gfd_build_sht_gpu_tables(uint32_t n_lat, uint32_t l_max, float *mu_out,
                            float *mu_df_out, float *w_out,
                            float *inv_sin2_out, float *log2_sin_df_out,
                            float *log2_cm_df_out);

__attribute__((visibility("hidden"))) void
bm_gfd_baro_thomas_coeffs(uint32_t nz, float r, float *inv_d_out,
                          float *c_up_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_sht_fwd_range_f32(const bm_gfd_sht_desc *desc, const float *grid_in,
                             float *alm_out, uint32_t b_start, uint32_t b_end,
                             double *energy_sum_out, double *max_abs_out,
                             uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_sht_inv_range_f32(const bm_gfd_sht_desc *desc, const float *alm_in,
                             float *grid_out, uint32_t b_start, uint32_t b_end,
                             double *energy_sum_out, double *max_abs_out,
                             uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_semilag_step_range_f32(const bm_gfd_semilag_desc *desc,
                                  const float *q_cur, const float *u,
                                  const float *v, const float *w, float *q_nxt,
                                  uint32_t z_start, uint32_t z_end,
                                  int validate_q_slice, double *min_out,
                                  double *max_out, double *sum_out,
                                  double *sq_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_baro_hydro_range_f32(const bm_gfd_baroclinic_desc *desc,
                                const float *u, const float *v, const float *t,
                                const float *eta_cur, float *eta_nxt,
                                float *phi, float *w, uint32_t y_start,
                                uint32_t y_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_baro_adv_thomas_range_f32(
    const bm_gfd_baroclinic_desc *desc, const float *u, const float *v,
    const float *t, const float *phi, const float *w, const float *eta_nxt,
    float *u_nxt, float *v_nxt, float *t_nxt, uint32_t y_start, uint32_t y_end,
    double *ke_out, double *tsum_out, double *mspd_out, double *meta_out,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gfd_letkf_range_f32(const bm_gfd_letkf_desc *desc, const float *xb_in,
                           const float *yb_in, const float *y_obs,
                           const float *r_var, const float *obs_dist,
                           float *xa_out, float *xa_mean_out, uint32_t g_start,
                           uint32_t g_end, double *bg_var_sum_out,
                           double *an_var_sum_out, double *max_abs_out,
                           uint32_t threads);

#define GFD_GPU_PI 3.14159265358979323846264338327950288
#define GFD_GPU_TWO_PI 6.28318530717958647692528676655900577
#define GFD_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GFD_HETERO_CAL_CALLS 4u
#define GFD_HETERO_RATE_WEIGHT 0.25
#define GFD_HETERO_SNAP_RATIO 1.35
#define GFD_HETERO_OH_CAP_NS 250000ull
#define GFD_HETERO_MIN_FRAC 0.10
#define GFD_HETERO_MAX_FRAC 0.992
#define GFD_HETERO_HYSTERESIS 0.015
#define GFD_RED_TG 256u
#define GFD_TW_TOTAL 8176u // 16 + 32 + 64 + ... + 4096 = 8176 complex pairs

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_gfd_mode m)
{
    return m >= BM_GFD_AUTO && m <= BM_GFD_HETERO;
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

typedef struct gfd_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} gfd_mtl_range;

static inline int gfd_mtl_overlap(gfd_mtl_range a, gfd_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_gfd_overlaps(const gfd_mtl_range *outs, size_t n_outs,
                              const gfd_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (gfd_mtl_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (gfd_mtl_overlap(outs[i], ins[j])) return 1;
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

static inline void fft_lon_cfg(uint32_t n_lon, uint32_t *r_tg, uint32_t *t_row)
{
    if (n_lon <= 64u) {
        *r_tg = 8u;
        *t_row = 16u;
    } else if (n_lon == 128u) {
        *r_tg = 8u;
        *t_row = 32u;
    } else if (n_lon == 256u) {
        *r_tg = 4u;
        *t_row = 64u;
    } else if (n_lon == 512u) {
        *r_tg = 2u;
        *t_row = 128u;
    } else {
        *r_tg = 1u;
        *t_row = 256u;
    }
}

// ---------------------------------------------------------------------------
// Host <-> MSL Shared State & Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_gfd_state {
    uint32_t err_flags; // bit0 = NONFINITE, bit1 = RANGE
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    float s0_hi, s0_lo;
    float s1_hi, s1_lo;
    float s2_hi, s2_lo;
    float s3_hi, s3_lo;
    float scale0, scale1, scale2, scale3;
} gpu_gfd_state;

typedef struct gpu_sht_p {
    uint32_t batch, l_max, n_lat, n_lon;
    uint32_t b_start, b_cnt, n_half, has_eq;
    uint32_t n_spec, cols_pad, tw_off, r_tg;
    uint32_t log2_nlon, tc, write_sum, pad0;
    float scale_lon, pad1, pad2, pad3;
} gpu_sht_p;

typedef struct gpu_swe_p {
    uint32_t l_max, n_lat, n_lon, n_half;
    uint32_t has_eq, n_spec, tw_off, r_tg;
    uint32_t log2_nlon, include_linear, stage, want_uv;
    uint32_t write_sum, pad0, pad1, pad2;
    float dt, radius, inv_R, inv_R2;
    float omega, phi_bar, hyperdiff_nu, scale_lon;
} gpu_swe_p;

typedef struct gpu_semilag_p {
    uint32_t nz, ny, nx, z_start;
    uint32_t z_cnt, bc_x, bc_y, bc_z;
    uint32_t flags, write_sum, pad0, pad1;
    float dt, inv_dx, inv_dy, inv_dz;
} gpu_semilag_p;

typedef struct gpu_baro_p {
    uint32_t nz, ny, nx, y_start;
    uint32_t y_cnt, flags, do_th_u, do_th_t;
    uint32_t write_sum, pad0, pad1, pad2;
    float dt, inv_dx, inv_dy, inv_dz;
    float dx, dy, dz, gravity;
    float f0, beta, alpha_t, nu_h;
    float r_u, r_t, pad3, pad4;
} gpu_baro_p;

typedef struct gpu_letkf_p {
    uint32_t n_grid, n_state, k_ens, n_obs;
    uint32_t g_start, g_cnt, has_dist, want_mean;
    uint32_t write_sum, pad0, pad1, pad2;
    float inflation, inv_loc, diag_reg, inv_K;
} gpu_letkf_p;

typedef struct gpu_gfd_gl_tbl {
    float mu[BM_GFD_MAX_NLAT];
    float mu_df[BM_GFD_MAX_NLAT * 2u];
    float w[BM_GFD_MAX_NLAT];
    float inv_sin2[BM_GFD_MAX_NLAT];
    float log2_sin_df[BM_GFD_MAX_NLAT * 2u];
    float log2_cm_df[(BM_GFD_MAX_LMAX + 2u) * 2u];
} gpu_gfd_gl_tbl;

typedef struct gpu_baro_th_tbl {
    float inv_du[BM_GFD_MAX_BARO_NZ];
    float c_up_u[BM_GFD_MAX_BARO_NZ];
    float inv_dt[BM_GFD_MAX_BARO_NZ];
    float c_up_t[BM_GFD_MAX_BARO_NZ];
} gpu_baro_th_tbl;

typedef struct gpu_swe_l_tbl {
    float damp_half[BM_GFD_MAX_LMAX + 1u];
    float damp_full[BM_GFD_MAX_LMAX + 1u];
    float lap_l[BM_GFD_MAX_LMAX + 1u];
    float si_inv[BM_GFD_MAX_LMAX + 1u];
} gpu_swe_l_tbl;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shader Source (MTLMathModeSafe, Zero Apple Compute)
// ---------------------------------------------------------------------------

static const char *const kGfdMslPart1 =
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "constant float GFD_TWO_PI = 6.283185307179586476925f;\n"
    "constant float GFD_SCALE_F = 1.8446744073709551616e19f;\n"
    "constant float GFD_INV_SCALE_F = 5.4210108624275221700e-20f;\n"
    "constant float GFD_RESCALE_THR = 4.294967296e9f;\n"
    "\n"
    "struct GfdState {\n"
    "    atomic_uint err_flags;\n"
    "    uint pad0, pad1, pad2;\n"
    "    float s0_hi, s0_lo;\n"
    "    float s1_hi, s1_lo;\n"
    "    float s2_hi, s2_lo;\n"
    "    float s3_hi, s3_lo;\n"
    "    float scale0, scale1, scale2, scale3;\n"
    "};\n"
    "\n"
    "struct ShtP {\n"
    "    uint batch, l_max, n_lat, n_lon;\n"
    "    uint b_start, b_cnt, n_half, has_eq;\n"
    "    uint n_spec, cols_pad, tw_off, r_tg;\n"
    "    uint log2_nlon, tc, write_sum, pad0;\n"
    "    float scale_lon, pad1, pad2, pad3;\n"
    "};\n"
    "\n"
    "struct SweP {\n"
    "    uint l_max, n_lat, n_lon, n_half;\n"
    "    uint has_eq, n_spec, tw_off, r_tg;\n"
    "    uint log2_nlon, include_linear, stage, want_uv;\n"
    "    uint write_sum, pad0, pad1, pad2;\n"
    "    float dt, radius, inv_R, inv_R2;\n"
    "    float omega, phi_bar, hyperdiff_nu, scale_lon;\n"
    "};\n"
    "\n"
    "struct SemiLagP {\n"
    "    uint nz, ny, nx, z_start;\n"
    "    uint z_cnt, bc_x, bc_y, bc_z;\n"
    "    uint flags, write_sum, pad0, pad1;\n"
    "    float dt, inv_dx, inv_dy, inv_dz;\n"
    "};\n"
    "\n"
    "struct BaroP {\n"
    "    uint nz, ny, nx, y_start;\n"
    "    uint y_cnt, flags, do_th_u, do_th_t;\n"
    "    uint write_sum, pad0, pad1, pad2;\n"
    "    float dt, inv_dx, inv_dy, inv_dz;\n"
    "    float dx, dy, dz, gravity;\n"
    "    float f0, beta, alpha_t, nu_h;\n"
    "    float r_u, r_t, pad3, pad4;\n"
    "};\n"
    "\n"
    "struct LetkfP {\n"
    "    uint n_grid, n_state, k_ens, n_obs;\n"
    "    uint g_start, g_cnt, has_dist, want_mean;\n"
    "    uint write_sum, pad0, pad1, pad2;\n"
    "    float inflation, inv_loc, diag_reg, inv_K;\n"
    "};\n"
    "\n"
    "struct GlTbl {\n"
    "    float mu[1024];\n"
    "    float mu_df[2048];\n"
    "    float w[1024];\n"
    "    float inv_sin2[1024];\n"
    "    float log2_sin_df[2048];\n"
    "    float log2_cm_df[2050];\n"
    "};\n"
    "\n"
    "struct BaroThTbl {\n"
    "    float inv_du[256];\n"
    "    float c_up_u[256];\n"
    "    float inv_dt[256];\n"
    "    float c_up_t[256];\n"
    "};\n"
    "\n"
    "struct SweLTbl {\n"
    "    float damp_half[1024];\n"
    "    float damp_full[1024];\n"
    "    float lap_l[1024];\n"
    "    float si_inv[1024];\n"
    "};\n"
    "\n"
    "static inline void flag_err(device GfdState *st, uint bits) {\n"
    "    if (bits != 0u) atomic_fetch_or_explicit(&st->err_flags, bits, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "static inline float err_to_f32(uint ef) {\n"
    "    if ((ef & 1u) != 0u) return 1.0f;\n"
    "    if ((ef & 2u) != 0u) return 2.0f;\n"
    "    return 0.0f;\n"
    "}\n"
    "\n"
    "static inline float2 df_two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float bb = s - a;\n"
    "    float e = (a - (s - bb)) + (b - bb);\n"
    "    return float2(s, e);\n"
    "}\n"
    "\n"
    "static inline float2 df_add(float2 a, float2 b) {\n"
    "    float2 s = df_two_sum(a.x, b.x);\n"
    "    float2 t = df_two_sum(a.y, b.y);\n"
    "    s.y += t.x;\n"
    "    s = df_two_sum(s.x, s.y);\n"
    "    s.y += t.y;\n"
    "    return df_two_sum(s.x, s.y);\n"
    "}\n"
    "\n"
    "static inline float2 df_add_s(float2 a, float2 b) {\n"
    "    float2 s = df_two_sum(a.x, b.x);\n"
    "    float e = s.y + (a.y + b.y);\n"
    "    float hi = s.x + e;\n"
    "    float lo = e - (hi - s.x);\n"
    "    return float2(hi, lo);\n"
    "}\n"
    "\n"
    "static inline float2 df_sub(float2 a, float2 b) {\n"
    "    return df_add_s(a, float2(-b.x, -b.y));\n"
    "}\n"
    "\n"
    "static inline float2 df_two_prod(float a, float b) {\n"
    "    float p = a * b;\n"
    "    float e = fma(a, b, -p);\n"
    "    return float2(p, e);\n"
    "}\n"
    "\n"
    "static inline float2 df_mul_f(float2 a, float b) {\n"
    "    float p = a.x * b;\n"
    "    float e = fma(a.x, b, -p) + a.y * b;\n"
    "    float hi = p + e;\n"
    "    float lo = e - (hi - p);\n"
    "    return float2(hi, lo);\n"
    "}\n"
    "\n"
    "static inline float2 df_mul(float2 a, float2 b) {\n"
    "    float p = a.x * b.x;\n"
    "    float e = fma(a.x, b.x, -p) + fma(a.x, b.y, a.y * b.x);\n"
    "    float hi = p + e;\n"
    "    float lo = e - (hi - p);\n"
    "    return float2(hi, lo);\n"
    "}\n"
    "\n"
    "static inline float2 df_div(float2 a, float2 b) {\n"
    "    float q0 = a.x / b.x;\n"
    "    float2 r = df_sub(a, df_mul_f(b, q0));\n"
    "    float q1 = r.x / b.x;\n"
    "    float hi = q0 + q1;\n"
    "    float lo = q1 - (hi - q0);\n"
    "    return float2(hi, lo);\n"
    "}\n"
    "\n"
    "static inline float2 df_sqrt(float2 a) {\n"
    "    if (a.x <= 0.0f) return float2(0.0f);\n"
    "    float s0 = sqrt(a.x);\n"
    "    float2 r = df_sub(a, df_two_prod(s0, s0));\n"
    "    float s1 = r.x / (2.0f * s0);\n"
    "    float hi = s0 + s1;\n"
    "    float lo = s1 - (hi - s0);\n"
    "    return float2(hi, lo);\n"
    "}\n"
    "\n"
    "static inline float hypot_safe(float a, float b) {\n"
    "    float aa = fabs(a), bb = fabs(b);\n"
    "    float mx = max(aa, bb);\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    if (!isfinite(mx)) return mx;\n"
    "    float ra = aa / mx, rb = bb / mx;\n"
    "    return mx * sqrt(ra * ra + rb * rb);\n"
    "}\n"
    "\n"
    "static inline uint sht_m_base(uint l_max, uint m) {\n"
    "    return m * (l_max + 1u) - ((m * (m > 0u ? (m - 1u) : 0u)) >> 1);\n"
    "}\n"
    "\n"
    "static inline void seed_pmm_df(uint m, float2 log2_sin, float2 log2_cm,\n"
    "                               thread float &mant, thread int &ex) {\n"
    "    float2 lg = df_add(log2_cm, df_mul_f(log2_sin, (float)m));\n"
    "    int e = (int)floor((lg.x + 32.0f) * (1.0f / 64.0f));\n"
    "    float frac = (lg.x - 64.0f * (float)e) + lg.y;\n"
    "    mant = exp2(frac);\n"
    "    ex = e;\n"
    "}\n"
    "\n"
    "static inline void seed_pmm_df48(uint m, float2 log2_sin, float2 log2_cm,\n"
    "                                 thread float2 &mant, thread int &ex) {\n"
    "    float m0 = 0.0f;\n"
    "    seed_pmm_df(m, log2_sin, log2_cm, m0, ex);\n"
    "    mant = float2(m0, 0.0f);\n"
    "}\n"
    "\n"
    "static inline float unscale_p(float v, int ex) {\n"
    "    if (ex == 0) return v;\n"
    "    if (ex == -1) return v * GFD_INV_SCALE_F;\n"
    "    if (ex == 1) return v * GFD_SCALE_F;\n"
    "    return 0.0f;\n"
    "}\n"
    "\n"
    "static inline float rec_a(uint l, uint m) {\n"
    "    if (l <= m) return 0.0f;\n"
    "    float lf = (float)l, mf = (float)m;\n"
    "    float num = fma(4.0f * lf, lf, -1.0f);\n"
    "    float den = (lf - mf) * (lf + mf);\n"
    "    return sqrt(num / den);\n"
    "}\n"
    "\n"
    "static inline float rec_b(uint l, uint m) {\n"
    "    if (l < m + 2u) return 0.0f;\n"
    "    float lf = (float)l, mf = (float)m, lm1 = lf - 1.0f;\n"
    "    float num = (2.0f * lf + 1.0f) * (lm1 - mf) * (lm1 + mf);\n"
    "    float den = (2.0f * lf - 3.0f) * (lf - mf) * (lf + mf);\n"
    "    return sqrt(num / den);\n"
    "}\n"
    "\n"
    "static inline float2 rec_a_df(uint l, uint m) {\n"
    "    if (l <= m) return float2(0.0f);\n"
    "    float lf = (float)l, mf = (float)m;\n"
    "    float2 num = float2(fma(4.0f * lf, lf, -1.0f), 0.0f);\n"
    "    float2 den = df_two_prod(lf - mf, lf + mf);\n"
    "    return df_sqrt(df_div(num, den));\n"
    "}\n"
    "\n"
    "static inline float2 rec_b_df(uint l, uint m) {\n"
    "    if (l < m + 2u) return float2(0.0f);\n"
    "    float lf = (float)l, mf = (float)m, lm1 = lf - 1.0f;\n"
    "    float2 num = df_mul_f(df_two_prod(lm1 - mf, lm1 + mf), 2.0f * lf + 1.0f);\n"
    "    float2 den = df_mul_f(df_two_prod(lf - mf, lf + mf), 2.0f * lf - 3.0f);\n"
    "    return df_sqrt(df_div(num, den));\n"
    "}\n"
    "\n"
    "// XOR bank-conflict-free index bijection for TG SRAM\n"
    "static inline uint swz16(uint i) {\n"
    "    return i ^ (((i >> 4) ^ (i >> 8)) & 15u) ^ ((i >> 2) & 2u);\n"
    "}\n"
    "\n"
    "static inline uint bitrev_n(uint k, uint p) {\n"
    "    return reverse_bits(k) >> (32u - p);\n"
    "}\n"
    "\n"
    "static inline float2 cmul_tw(float2 x, float2 w, float dir) {\n"
    "    float wi = w.y * dir;\n"
    "    return float2(fma(x.x, w.x, -x.y * wi), fma(x.x, wi, x.y * w.x));\n"
    "}\n"
    "\n"
    "// In-place Radix-2/4 DIT C2C FFT inside TG SRAM (half SRAM of Stockham!)\n"
    "// Assumes input already loaded into sm[row_base + swz16(bitrev_n(k, p))].\n"
    "static inline void fft_inplace_dit_sm(threadgroup float2 *sm, uint row_base,\n"
    "                                      uint n, uint p, uint t_row, uint lt,\n"
    "                                      device const float2 *tw, float dir) {\n"
    "    uint m = 1u;\n"
    "    if ((p & 1u) != 0u) {\n"
    "        uint pairs = n >> 1;\n"
    "        for (uint idx = lt; idx < pairs; idx += t_row) {\n"
    "            uint i0 = row_base + swz16(idx << 1);\n"
    "            uint i1 = row_base + swz16((idx << 1) | 1u);\n"
    "            float2 a = sm[i0], b = sm[i1];\n"
    "            sm[i0] = a + b;\n"
    "            sm[i1] = a - b;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = 2u;\n"
    "    }\n"
    "    uint quads = n >> 2;\n"
    "    while (m < n) {\n"
    "        uint m4 = m << 2;\n"
    "        uint tw_step = n / m4;\n"
    "        for (uint idx = lt; idx < quads; idx += t_row) {\n"
    "            uint blk = idx / m;\n"
    "            uint k = idx - blk * m;\n"
    "            uint base = blk * m4 + k;\n"
    "            uint p0 = row_base + swz16(base);\n"
    "            uint p1 = row_base + swz16(base + m);\n"
    "            uint p2 = row_base + swz16(base + (m << 1));\n"
    "            uint p3 = row_base + swz16(base + 3u * m);\n"
    "            // Bit-reversed radix-4 swaps x1 and x2 on load.\n"
    "            float2 x0 = sm[p0];\n"
    "            float2 x2 = sm[p1];\n"
    "            float2 x1 = sm[p2];\n"
    "            float2 x3 = sm[p3];\n"
    "            if (k != 0u) {\n"
    "                uint t1 = k * tw_step;\n"
    "                uint t2 = (t1 << 1) & (n - 1u);\n"
    "                uint t3 = (t1 + t2) & (n - 1u);\n"
    "                x1 = cmul_tw(x1, tw[t1], dir);\n"
    "                x2 = cmul_tw(x2, tw[t2], dir);\n"
    "                x3 = cmul_tw(x3, tw[t3], dir);\n"
    "            }\n"
    "            float2 a0 = x0 + x2;\n"
    "            float2 a1 = x0 - x2;\n"
    "            float2 a2 = x1 + x3;\n"
    "            float2 a3 = x1 - x3;\n"
    "            float2 b3 = float2(a3.y * dir, -a3.x * dir);\n"
    "            sm[p0] = a0 + a2;\n"
    "            sm[p1] = a1 + b3;\n"
    "            sm[p2] = a0 - a2;\n"
    "            sm[p3] = a1 - b3;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = m4;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void gfd_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                         constant uint &count [[buffer(1)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < count) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 1: Forward & Inverse SHT (Packed N/S FFT + Hardware MMA Legendre)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void gfd_sht_fwd_fft(\n"
    "    device const float *grid_in [[buffer(0)]],\n"
    "    device float *fe_out [[buffer(1)]],\n"
    "    device float *fo_out [[buffer(2)]],\n"
    "    device const GlTbl *gl [[buffer(3)]],\n"
    "    device const float2 *tw_all [[buffer(4)]],\n"
    "    device GfdState *st [[buffer(5)]],\n"
    "    constant ShtP &P [[buffer(6)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint3 tid3 [[thread_position_in_threadgroup]],\n"
    "    uint3 tpg3 [[threads_per_threadgroup]]) {\n"
    "    uint tid = tid3.x, tpg = tpg3.x;\n"
    "    uint t_row = tpg / P.r_tg;\n"
    "    uint r_loc = tid / t_row;\n"
    "    uint lt = tid - r_loc * t_row;\n"
    "    uint lat = tgid.x * P.r_tg + r_loc;\n"
    "    uint bi = tgid.y;\n"
    "    if (bi >= P.b_cnt) return;\n"
    "    uint row_base = r_loc * P.n_lon;\n"
    "    bool active = (lat < P.n_half);\n"
    "    uint bad = 0u;\n"
    "    if (active) {\n"
    "        uint b_abs = P.b_start + bi;\n"
    "        bool is_eq = (P.has_eq != 0u && lat == P.n_half - 1u);\n"
    "        ulong off_n = ((ulong)b_abs * P.n_lat + lat) * P.n_lon;\n"
    "        ulong off_s = ((ulong)b_abs * P.n_lat + (P.n_lat - 1u - lat)) * P.n_lon;\n"
    "        float wt = gl->w[lat] * P.scale_lon;\n"
    "        for (uint k = lt; k < P.n_lon; k += t_row) {\n"
    "            float fn = grid_in[off_n + k];\n"
    "            float fs = is_eq ? 0.0f : grid_in[off_s + k];\n"
    "            if (!isfinite(fn) || !isfinite(fs)) bad = 1u;\n"
    "            float2 v = float2(wt * (fn + fs), is_eq ? 0.0f : (wt * (fn - fs)));\n"
    "            sm[row_base + swz16(bitrev_n(k, P.log2_nlon))] = v;\n"
    "        }\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_inplace_dit_sm(sm, row_base, P.n_lon, P.log2_nlon, t_row, lt,\n"
    "                       tw_all + P.tw_off, 1.0f);\n"
    "    if (!active) return;\n"
    "    ulong stride_m = (ulong)P.n_half * P.cols_pad;\n"
    "    ulong jb = (ulong)lat * P.cols_pad + (ulong)bi * 2u;\n"
    "    uint cols_tail_start = P.b_cnt * 2u;\n"
    "    for (uint m = lt; m <= P.l_max; m += t_row) {\n"
    "        ulong dst = (ulong)m * stride_m + jb;\n"
    "        if (m == 0u) {\n"
    "            float2 z0 = sm[row_base + swz16(0u)];\n"
    "            fe_out[dst + 0u] = z0.x;\n"
    "            fe_out[dst + 1u] = 0.0f;\n"
    "            fo_out[dst + 0u] = z0.y;\n"
    "            fo_out[dst + 1u] = 0.0f;\n"
    "        } else {\n"
    "            float2 zm = sm[row_base + swz16(m)];\n"
    "            float2 zq = sm[row_base + swz16(P.n_lon - m)];\n"
    "            fe_out[dst + 0u] = 0.5f * (zm.x + zq.x);\n"
    "            fe_out[dst + 1u] = 0.5f * (zm.y - zq.y);\n"
    "            fo_out[dst + 0u] = 0.5f * (zm.y + zq.y);\n"
    "            fo_out[dst + 1u] = 0.5f * (zq.x - zm.x);\n"
    "        }\n"
    "        if (bi == P.b_cnt - 1u) {\n"
    "            for (uint c = cols_tail_start; c < P.cols_pad; c++) {\n"
    "                ulong pd = (ulong)m * stride_m + (ulong)lat * P.cols_pad + c;\n"
    "                fe_out[pd] = 0.0f;\n"
    "                fo_out[pd] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Forward Legendre MMA kernel (128 threads = 4 simdgroups, TC = 16).\n"
    "// Sweeps l in chunks of 64 (32 even + 32 odd): loads Fe[128][16] + Fo[128][16]\n"
    "// ONCE per 64 degrees (4x less DRAM BW, 3.6x fewer barriers, 16 MMAs/barrier!).\n"
    "kernel void gfd_sht_fwd_leg_mma(\n"
    "    device const float *fe_in [[buffer(0)]],\n"
    "    device const float *fo_in [[buffer(1)]],\n"
    "    device float *alm_out [[buffer(2)]],\n"
    "    device const GlTbl *gl [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    constant ShtP &P [[buffer(5)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint tid = tid2.x;\n"
    "    if ((atomic_load_explicit(&st->err_flags, memory_order_relaxed) & 1u) != 0u) return;\n"
    "    uint m = tgid.x;\n"
    "    uint c0 = tgid.y * 16u;\n"
    "    if (m > P.l_max || c0 >= P.cols_pad) return;\n"
    "\n"
    "    // Up to 4 latitudes per thread (supports n_half <= 512, n_lat <= 1024)\n"
    "    float p0_0 = 0.0f, p1_0 = 0.0f; int e_0 = 0;\n"
    "    float p0_1 = 0.0f, p1_1 = 0.0f; int e_1 = 0;\n"
    "    float p0_2 = 0.0f, p1_2 = 0.0f; int e_2 = 0;\n"
    "    float p0_3 = 0.0f, p1_3 = 0.0f; int e_3 = 0;\n"
    "    float mu_0 = 0.0f, mu_1 = 0.0f, mu_2 = 0.0f, mu_3 = 0.0f;\n"
    "\n"
    "    float2 lcm = float2(gl->log2_cm_df[2u * m], gl->log2_cm_df[2u * m + 1u]);\n"
    "    float sm1 = sqrt((float)(2u * m + 3u));\n"
    "    uint n_slots = (P.n_half + 127u) >> 7;\n"
    "\n"
    "    #define INIT_LAT_SLOT(SL, P0, P1, EX, MU) \\\n"
    "        { uint jj = (SL) * 128u + tid; \\\n"
    "          if (jj < P.n_half) { \\\n"
    "              MU = gl->mu[jj]; \\\n"
    "              float2 ls = float2(gl->log2_sin_df[2u * jj], gl->log2_sin_df[2u * jj + 1u]); \\\n"
    "              seed_pmm_df(m, ls, lcm, P0, EX); \\\n"
    "              P1 = sm1 * MU * P0; \\\n"
    "              if (EX < 0 && (fabs(P0) >= GFD_RESCALE_THR || fabs(P1) >= GFD_RESCALE_THR)) { \\\n"
    "                  P0 *= GFD_INV_SCALE_F; P1 *= GFD_INV_SCALE_F; EX += 1; \\\n"
    "              } \\\n"
    "          } }\n"
    "    INIT_LAT_SLOT(0u, p0_0, p1_0, e_0, mu_0);\n"
    "    if (n_slots > 1u) INIT_LAT_SLOT(1u, p0_1, p1_1, e_1, mu_1);\n"
    "    if (n_slots > 2u) INIT_LAT_SLOT(2u, p0_2, p1_2, e_2, mu_2);\n"
    "    if (n_slots > 3u) INIT_LAT_SLOT(3u, p0_3, p1_3, e_3, mu_3);\n"
    "    #undef INIT_LAT_SLOT\n"
    "\n"
    "    // SRAM: Pe[8][128] (4K) + Po[8][128] (4K) + Fe[128][16] (8K) + Fo[128][16] (8K) = 24.5K\n"
    "    threadgroup float Pe[8 * 128];\n"
    "    threadgroup float Po[8 * 128];\n"
    "    threadgroup float Fe[128 * 16];\n"
    "    threadgroup float Fo[128 * 16];\n"
    "    threadgroup float a_sm[64];\n"
    "    threadgroup float b_sm[64];\n"
    "\n"
    "    ulong stride_m = (ulong)P.n_half * P.cols_pad;\n"
    "    device const float *fe_m = fe_in + (ulong)m * stride_m;\n"
    "    device const float *fo_m = fo_in + (ulong)m * stride_m;\n"
    "    uint m_base = sht_m_base(P.l_max, m);\n"
    "    uint sg_is_odd = sg >> 1; // 0 -> even, 1 -> odd\n"
    "    uint sg_col = (sg & 1u) * 8u;\n"
    "    uint bad = 0u;\n"
    "\n"
    "    for (uint l0 = m; l0 <= P.l_max; l0 += 64u) {\n"
    "        if (tid < 64u) {\n"
    "            uint ll = l0 + tid;\n"
    "            a_sm[tid] = (ll <= P.l_max) ? rec_a(ll, m) : 0.0f;\n"
    "            b_sm[tid] = (ll <= P.l_max) ? rec_b(ll, m) : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "        uint n_ch = min(4u, ((P.l_max - l0) >> 4) + 1u);\n"
    "        for (uint sl = 0u; sl < n_slots; sl++) {\n"
    "            uint j_base = sl * 128u;\n"
    "            uint jj = j_base + tid;\n"
    "            bool j_ok = (jj < P.n_half);\n"
    "            // Load Fe[128][16] and Fo[128][16] ONCE for all 64 degrees!\n"
    "            for (uint idx = tid; idx < 128u * 16u; idx += 128u) {\n"
    "                uint lr = idx >> 4;\n"
    "                uint lc = idx & 15u;\n"
    "                uint jg = j_base + lr;\n"
    "                uint cg = c0 + lc;\n"
    "                float ve = 0.0f, vo = 0.0f;\n"
    "                if (jg < P.n_half && cg < P.cols_pad) {\n"
    "                    ulong off = (ulong)jg * P.cols_pad + cg;\n"
    "                    ve = fe_m[off];\n"
    "                    vo = fo_m[off];\n"
    "                }\n"
    "                Fe[idx] = ve;\n"
    "                Fo[idx] = vo;\n"
    "            }\n"
    "\n"
    "            float q0 = (sl == 0u) ? p0_0 : (sl == 1u ? p0_1 : (sl == 2u ? p0_2 : p0_3));\n"
    "            float q1 = (sl == 0u) ? p1_0 : (sl == 1u ? p1_1 : (sl == 2u ? p1_2 : p1_3));\n"
    "            int ex = (sl == 0u) ? e_0 : (sl == 1u ? e_1 : (sl == 2u ? e_2 : e_3));\n"
    "            float mu = (sl == 0u) ? mu_0 : (sl == 1u ? mu_1 : (sl == 2u ? mu_2 : mu_3));\n"
    "            uint j_rem = (j_base < P.n_half) ? min(128u, P.n_half - j_base) : 0u;\n"
    "            uint kk_lim = (j_rem + 7u) & ~7u;\n"
    "            threadgroup float *Pm = (sg_is_odd == 0u) ? Pe : Po;\n"
    "            threadgroup float *Fm = (sg_is_odd == 0u) ? Fe : Fo;\n"
    "\n"
    "            for (uint ch = 0u; ch < n_ch; ch++) {\n"
    "                uint lc0 = l0 + ch * 16u;\n"
    "                uint ab_off = ch * 16u;\n"
    "                for (uint kp = 0u; kp < 8u; kp++) {\n"
    "                    uint le = lc0 + 2u * kp;\n"
    "                    float pe_v = 0.0f, po_v = 0.0f;\n"
    "                    if (j_ok && le <= P.l_max) {\n"
    "                        bool has_o = (le + 1u <= P.l_max);\n"
    "                        if (le == m) {\n"
    "                            pe_v = unscale_p(q0, ex);\n"
    "                            po_v = has_o ? unscale_p(q1, ex) : 0.0f;\n"
    "                        } else {\n"
    "                            float qe = fma(a_sm[ab_off + 2u * kp] * mu, q1, -b_sm[ab_off + 2u * kp] * q0);\n"
    "                            float qo = has_o ? fma(a_sm[ab_off + 2u * kp + 1u] * mu, qe, -b_sm[ab_off + 2u * kp + 1u] * q1) : 0.0f;\n"
    "                            if (ex < 0 && (fabs(qe) >= GFD_RESCALE_THR || fabs(qo) >= GFD_RESCALE_THR)) {\n"
    "                                qe *= GFD_INV_SCALE_F; qo *= GFD_INV_SCALE_F; ex += 1;\n"
    "                            }\n"
    "                            q0 = qe; q1 = qo;\n"
    "                            pe_v = unscale_p(qe, ex);\n"
    "                            po_v = has_o ? unscale_p(qo, ex) : 0.0f;\n"
    "                        }\n"
    "                    }\n"
    "                    Pe[kp * 128u + tid] = pe_v;\n"
    "                    Po[kp * 128u + tid] = po_v;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "                for (uint kk = 0u; kk < kk_lim; kk += 8u) {\n"
    "                    simdgroup_float8x8 mp, mf;\n"
    "                    simdgroup_load(mp, Pm + kk, 128u);\n"
    "                    simdgroup_load(mf, Fm + kk * 16u + sg_col, 16u);\n"
    "                    if (ch == 0u) simdgroup_multiply_accumulate(acc0, mp, mf, acc0);\n"
    "                    else if (ch == 1u) simdgroup_multiply_accumulate(acc1, mp, mf, acc1);\n"
    "                    else if (ch == 2u) simdgroup_multiply_accumulate(acc2, mp, mf, acc2);\n"
    "                    else simdgroup_multiply_accumulate(acc3, mp, mf, acc3);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (sl == 0u) { p0_0 = q0; p1_0 = q1; e_0 = ex; }\n"
    "            else if (sl == 1u) { p0_1 = q0; p1_1 = q1; e_1 = ex; }\n"
    "            else if (sl == 2u) { p0_2 = q0; p1_2 = q1; e_2 = ex; }\n"
    "            else { p0_3 = q0; p1_3 = q1; e_3 = ex; }\n"
    "        }\n"
    "\n"
    "        // Reuse Fe (32 even x 16) and Fo (32 odd x 16) to stage 64 x 16 results\n"
    "        threadgroup float *Om = (sg_is_odd == 0u) ? Fe : Fo;\n"
    "        simdgroup_store(acc0, Om + 0u * 16u + sg_col, 16u);\n"
    "        if (n_ch > 1u) simdgroup_store(acc1, Om + 8u * 16u + sg_col, 16u);\n"
    "        if (n_ch > 2u) simdgroup_store(acc2, Om + 16u * 16u + sg_col, 16u);\n"
    "        if (n_ch > 3u) simdgroup_store(acc3, Om + 24u * 16u + sg_col, 16u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        uint total_st = n_ch * 16u * 16u;\n"
    "        for (uint idx = tid; idx < total_st; idx += 128u) {\n"
    "            uint kl = idx >> 4;\n"
    "            uint lc = idx & 15u;\n"
    "            uint ll = l0 + kl;\n"
    "            uint cg = c0 + lc;\n"
    "            if (ll <= P.l_max && cg < P.b_cnt * 2u) {\n"
    "                uint kp = kl >> 1;\n"
    "                float val = ((kl & 1u) == 0u) ? Fe[kp * 16u + lc] : Fo[kp * 16u + lc];\n"
    "                if (m == 0u && (cg & 1u) != 0u) val = 0.0f;\n"
    "                if (!isfinite(val)) bad = 1u;\n"
    "                uint bi = cg >> 1;\n"
    "                uint b_abs = P.b_start + bi;\n"
    "                ulong dst = ((ulong)b_abs * P.n_spec + (ulong)(m_base + (ll - m))) * 2u + (cg & 1u);\n"
    "                alm_out[dst] = val;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Small-batch forward Legendre (b_cnt < 4, 128 threads, 1 TG per m,\n"
    "// 48-bit double-float recurrence for exact orthogonality in SWE/SHT!)\n"
    "kernel void gfd_sht_fwd_leg_small(\n"
    "    device const float *fe_in [[buffer(0)]],\n"
    "    device const float *fo_in [[buffer(1)]],\n"
    "    device float *alm_out [[buffer(2)]],\n"
    "    device const GlTbl *gl [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    constant ShtP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if ((atomic_load_explicit(&st->err_flags, memory_order_relaxed) & 1u) != 0u) return;\n"
    "    uint m = tgid;\n"
    "    if (m > P.l_max) return;\n"
    "\n"
    "    float2 p0_0 = float2(0.0f), p1_0 = float2(0.0f), mu_0 = float2(0.0f); int e_0 = 0;\n"
    "    float2 p0_1 = float2(0.0f), p1_1 = float2(0.0f), mu_1 = float2(0.0f); int e_1 = 0;\n"
    "    float2 p0_2 = float2(0.0f), p1_2 = float2(0.0f), mu_2 = float2(0.0f); int e_2 = 0;\n"
    "    float2 p0_3 = float2(0.0f), p1_3 = float2(0.0f), mu_3 = float2(0.0f); int e_3 = 0;\n"
    "    float2 lcm = float2(gl->log2_cm_df[2u * m], gl->log2_cm_df[2u * m + 1u]);\n"
    "    float2 sm1 = df_sqrt(float2((float)(2u * m + 3u), 0.0f));\n"
    "    uint n_slots = (P.n_half + 127u) >> 7;\n"
    "    for (uint sl = 0u; sl < n_slots; sl++) {\n"
    "        uint jj = sl * 128u + tid;\n"
    "        if (jj < P.n_half) {\n"
    "            float2 mu = float2(gl->mu_df[2u * jj], gl->mu_df[2u * jj + 1u]);\n"
    "            float2 ls = float2(gl->log2_sin_df[2u * jj], gl->log2_sin_df[2u * jj + 1u]);\n"
    "            float2 pm = float2(0.0f); int ex = 0;\n"
    "            seed_pmm_df48(m, ls, lcm, pm, ex);\n"
    "            float2 p1 = df_mul(df_mul(sm1, mu), pm);\n"
    "            if (ex < 0 && (fabs(pm.x) >= GFD_RESCALE_THR || fabs(p1.x) >= GFD_RESCALE_THR)) {\n"
    "                pm = float2(pm.x * GFD_INV_SCALE_F, pm.y * GFD_INV_SCALE_F);\n"
    "                p1 = float2(p1.x * GFD_INV_SCALE_F, p1.y * GFD_INV_SCALE_F);\n"
    "                ex += 1;\n"
    "            }\n"
    "            if (sl == 0u) { p0_0 = pm; p1_0 = p1; e_0 = ex; mu_0 = mu; }\n"
    "            else if (sl == 1u) { p0_1 = pm; p1_1 = p1; e_1 = ex; mu_1 = mu; }\n"
    "            else if (sl == 2u) { p0_2 = pm; p1_2 = p1; e_2 = ex; mu_2 = mu; }\n"
    "            else { p0_3 = pm; p1_3 = p1; e_3 = ex; mu_3 = mu; }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    threadgroup float red[4 * 12];\n"
    "    ulong stride_m = (ulong)P.n_half * P.cols_pad;\n"
    "    device const float *fe_m = fe_in + (ulong)m * stride_m;\n"
    "    device const float *fo_m = fo_in + (ulong)m * stride_m;\n"
    "    uint m_base = sht_m_base(P.l_max, m);\n"
    "    uint cols = P.b_cnt * 2u; // <= 6\n"
    "    uint bad = 0u;\n"
    "\n"
    "    for (uint l = m; l <= P.l_max; l += 2u) {\n"
    "        bool has_o = (l + 1u <= P.l_max);\n"
    "        float2 ae = (l > m) ? rec_a_df(l, m) : float2(0.0f);\n"
    "        float2 be = (l > m) ? rec_b_df(l, m) : float2(0.0f);\n"
    "        float2 ao = has_o ? rec_a_df(l + 1u, m) : float2(0.0f);\n"
    "        float2 bo = has_o ? rec_b_df(l + 1u, m) : float2(0.0f);\n"
    "\n"
    "        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f, se4 = 0.0f, se5 = 0.0f;\n"
    "        float so0 = 0.0f, so1 = 0.0f, so2 = 0.0f, so3 = 0.0f, so4 = 0.0f, so5 = 0.0f;\n"
    "        for (uint sl = 0u; sl < n_slots; sl++) {\n"
    "            uint jj = sl * 128u + tid;\n"
    "            if (jj >= P.n_half) continue;\n"
    "            float2 q0 = (sl == 0u) ? p0_0 : (sl == 1u ? p0_1 : (sl == 2u ? p0_2 : p0_3));\n"
    "            float2 q1 = (sl == 0u) ? p1_0 : (sl == 1u ? p1_1 : (sl == 2u ? p1_2 : p1_3));\n"
    "            int ex = (sl == 0u) ? e_0 : (sl == 1u ? e_1 : (sl == 2u ? e_2 : e_3));\n"
    "            float2 mu = (sl == 0u) ? mu_0 : (sl == 1u ? mu_1 : (sl == 2u ? mu_2 : mu_3));\n"
    "            float pev, pov;\n"
    "            if (l == m) {\n"
    "                pev = unscale_p(q0.x + q0.y, ex);\n"
    "                pov = has_o ? unscale_p(q1.x + q1.y, ex) : 0.0f;\n"
    "            } else {\n"
    "                float2 qe = df_sub(df_mul(df_mul(ae, mu), q1), df_mul(be, q0));\n"
    "                float2 qo = has_o ? df_sub(df_mul(df_mul(ao, mu), qe), df_mul(bo, q1)) : float2(0.0f);\n"
    "                if (ex < 0 && (fabs(qe.x) >= GFD_RESCALE_THR || fabs(qo.x) >= GFD_RESCALE_THR)) {\n"
    "                    qe = float2(qe.x * GFD_INV_SCALE_F, qe.y * GFD_INV_SCALE_F);\n"
    "                    qo = float2(qo.x * GFD_INV_SCALE_F, qo.y * GFD_INV_SCALE_F);\n"
    "                    ex += 1;\n"
    "                }\n"
    "                q0 = qe; q1 = qo;\n"
    "                pev = unscale_p(qe.x + qe.y, ex);\n"
    "                pov = has_o ? unscale_p(qo.x + qo.y, ex) : 0.0f;\n"
    "                if (sl == 0u) { p0_0 = q0; p1_0 = q1; e_0 = ex; }\n"
    "                else if (sl == 1u) { p0_1 = q0; p1_1 = q1; e_1 = ex; }\n"
    "                else if (sl == 2u) { p0_2 = q0; p1_2 = q1; e_2 = ex; }\n"
    "                else { p0_3 = q0; p1_3 = q1; e_3 = ex; }\n"
    "            }\n"
    "            ulong off = (ulong)jj * P.cols_pad;\n"
    "            if (pev != 0.0f) {\n"
    "                se0 = fma(pev, fe_m[off + 0u], se0); se1 = fma(pev, fe_m[off + 1u], se1);\n"
    "                if (cols > 2u) { se2 = fma(pev, fe_m[off + 2u], se2); se3 = fma(pev, fe_m[off + 3u], se3); }\n"
    "                if (cols > 4u) { se4 = fma(pev, fe_m[off + 4u], se4); se5 = fma(pev, fe_m[off + 5u], se5); }\n"
    "            }\n"
    "            if (has_o && pov != 0.0f) {\n"
    "                so0 = fma(pov, fo_m[off + 0u], so0); so1 = fma(pov, fo_m[off + 1u], so1);\n"
    "                if (cols > 2u) { so2 = fma(pov, fo_m[off + 2u], so2); so3 = fma(pov, fo_m[off + 3u], so3); }\n"
    "                if (cols > 4u) { so4 = fma(pov, fo_m[off + 4u], so4); so5 = fma(pov, fo_m[off + 5u], so5); }\n"
    "            }\n"
    "        }\n"
    "        se0 = simd_sum(se0); se1 = simd_sum(se1);\n"
    "        se2 = simd_sum(se2); se3 = simd_sum(se3);\n"
    "        se4 = simd_sum(se4); se5 = simd_sum(se5);\n"
    "        so0 = simd_sum(so0); so1 = simd_sum(so1);\n"
    "        so2 = simd_sum(so2); so3 = simd_sum(so3);\n"
    "        so4 = simd_sum(so4); so5 = simd_sum(so5);\n"
    "        if (sid == 0u) {\n"
    "            uint b = sg * 12u;\n"
    "            red[b+0u]=se0; red[b+1u]=se1; red[b+2u]=se2; red[b+3u]=se3; red[b+4u]=se4; red[b+5u]=se5;\n"
    "            red[b+6u]=so0; red[b+7u]=so1; red[b+8u]=so2; red[b+9u]=so3; red[b+10u]=so4; red[b+11u]=so5;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid < cols) {\n"
    "            float ve = red[tid] + red[12u + tid] + red[24u + tid] + red[36u + tid];\n"
    "            if (m == 0u && (tid & 1u) != 0u) ve = 0.0f;\n"
    "            if (!isfinite(ve)) bad = 1u;\n"
    "            uint bi = tid >> 1;\n"
    "            ulong dst_e = ((ulong)(P.b_start + bi) * P.n_spec + (ulong)(m_base + (l - m))) * 2u + (tid & 1u);\n"
    "            alm_out[dst_e] = ve;\n"
    "            if (has_o) {\n"
    "                float vo = red[6u + tid] + red[18u + tid] + red[30u + tid] + red[42u + tid];\n"
    "                if (m == 0u && (tid & 1u) != 0u) vo = 0.0f;\n"
    "                if (!isfinite(vo)) bad = 1u;\n"
    "                ulong dst_o = ((ulong)(P.b_start + bi) * P.n_spec + (ulong)(m_base + (l + 1u - m))) * 2u + (tid & 1u);\n"
    "                alm_out[dst_o] = vo;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Inverse Legendre MMA kernel: 1 TG per (m, j_tile=128, c_tile=16), 128 threads.\n"
    "// 100% of threads advance Legendre recurrence (1 lat/thread), 9.1 KiB TG SRAM!\n"
    "kernel void gfd_sht_inv_leg_mma(\n"
    "    device const float *alm_in [[buffer(0)]],\n"
    "    device float *fe_out [[buffer(1)]],\n"
    "    device float *fo_out [[buffer(2)]],\n"
    "    device const GlTbl *gl [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    constant ShtP &P [[buffer(5)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint3 tid3 [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint tid = tid3.x;\n"
    "    uint m = tgid.x;\n"
    "    uint j0 = tgid.y * 128u;\n"
    "    uint c0 = tgid.z * 16u;\n"
    "    if (m > P.l_max || j0 >= P.n_half || c0 >= P.cols_pad) return;\n"
    "\n"
    "    // All 128 threads advance 1 latitude each (0 idle threads!)\n"
    "    float q0 = 0.0f, q1 = 0.0f, mu = 0.0f;\n"
    "    int ex = 0;\n"
    "    uint jj = j0 + tid;\n"
    "    bool j_ok = (jj < P.n_half);\n"
    "    if (j_ok) {\n"
    "        mu = gl->mu[jj];\n"
    "        float2 lcm = float2(gl->log2_cm_df[2u * m], gl->log2_cm_df[2u * m + 1u]);\n"
    "        float2 ls = float2(gl->log2_sin_df[2u * jj], gl->log2_sin_df[2u * jj + 1u]);\n"
    "        seed_pmm_df(m, ls, lcm, q0, ex);\n"
    "        q1 = sqrt((float)(2u * m + 3u)) * mu * q0;\n"
    "        if (ex < 0 && (fabs(q0) >= GFD_RESCALE_THR || fabs(q1) >= GFD_RESCALE_THR)) {\n"
    "            q0 *= GFD_INV_SCALE_F; q1 *= GFD_INV_SCALE_F; ex += 1;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // SRAM: Pe[128][8] (4K) + Po[128][8] (4K) + Ae[8][16] (512B) + Ao[8][16] (512B) = 9.1K\n"
    "    threadgroup float Pe[128 * 8];\n"
    "    threadgroup float Po[128 * 8];\n"
    "    threadgroup float Ae[8 * 16];\n"
    "    threadgroup float Ao[8 * 16];\n"
    "    threadgroup float a_sm[16];\n"
    "    threadgroup float b_sm[16];\n"
    "\n"
    "    uint m_base = sht_m_base(P.l_max, m);\n"
    "    // Each simdgroup owns 32 rows (4 row-tiles of 8) x 16 cols (2 col-tiles of 8)\n"
    "    simdgroup_float8x8 fe00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fe01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fe10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fe11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fe20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fe21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fe30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fe31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fo00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fo01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fo10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fo11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fo20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fo21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fo30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 fo31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    uint bad = 0u;\n"
    "    uint r0 = sg * 32u;\n"
    "    for (uint l0 = m; l0 <= P.l_max; l0 += 16u) {\n"
    "        if (tid < 16u) {\n"
    "            uint ll = l0 + tid;\n"
    "            a_sm[tid] = (ll <= P.l_max) ? rec_a(ll, m) : 0.0f;\n"
    "            b_sm[tid] = (ll <= P.l_max) ? rec_b(ll, m) : 0.0f;\n"
    "        }\n"
    "        // Load Ae[8][16] and Ao[8][16] (128 floats each = 1 float/thread!)\n"
    "        uint kp_ld = tid >> 4;\n"
    "        uint lc_ld = tid & 15u;\n"
    "        uint cg = c0 + lc_ld;\n"
    "        uint le_ld = l0 + 2u * kp_ld;\n"
    "        float ve = 0.0f, vo = 0.0f;\n"
    "        if (cg < P.b_cnt * 2u) {\n"
    "            uint bi = cg >> 1;\n"
    "            uint b_abs = P.b_start + bi;\n"
    "            if (le_ld <= P.l_max) {\n"
    "                ulong src_e = ((ulong)b_abs * P.n_spec + (ulong)(m_base + (le_ld - m))) * 2u + (cg & 1u);\n"
    "                float rv = alm_in[src_e];\n"
    "                if (!isfinite(rv)) bad = 1u;\n"
    "                ve = (m == 0u && (cg & 1u) != 0u) ? 0.0f : rv;\n"
    "            }\n"
    "            if (le_ld + 1u <= P.l_max) {\n"
    "                ulong src_o = ((ulong)b_abs * P.n_spec + (ulong)(m_base + (le_ld + 1u - m))) * 2u + (cg & 1u);\n"
    "                float rv = alm_in[src_o];\n"
    "                if (!isfinite(rv)) bad = 1u;\n"
    "                vo = (m == 0u && (cg & 1u) != 0u) ? 0.0f : rv;\n"
    "            }\n"
    "        }\n"
    "        Ae[tid] = ve;\n"
    "        Ao[tid] = vo;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        // All 128 threads compute 8 even + 8 odd Legendre values\n"
    "        for (uint kp = 0u; kp < 8u; kp++) {\n"
    "            uint le = l0 + 2u * kp;\n"
    "            float pev = 0.0f, pov = 0.0f;\n"
    "            if (j_ok && le <= P.l_max) {\n"
    "                bool has_o = (le + 1u <= P.l_max);\n"
    "                if (le == m) {\n"
    "                    pev = unscale_p(q0, ex);\n"
    "                    pov = has_o ? unscale_p(q1, ex) : 0.0f;\n"
    "                } else {\n"
    "                    float qe = fma(a_sm[2u * kp] * mu, q1, -b_sm[2u * kp] * q0);\n"
    "                    float qo = has_o ? fma(a_sm[2u * kp + 1u] * mu, qe, -b_sm[2u * kp + 1u] * q1) : 0.0f;\n"
    "                    if (ex < 0 && (fabs(qe) >= GFD_RESCALE_THR || fabs(qo) >= GFD_RESCALE_THR)) {\n"
    "                        qe *= GFD_INV_SCALE_F; qo *= GFD_INV_SCALE_F; ex += 1;\n"
    "                    }\n"
    "                    q0 = qe; q1 = qo;\n"
    "                    pev = unscale_p(qe, ex);\n"
    "                    pov = has_o ? unscale_p(qo, ex) : 0.0f;\n"
    "                }\n"
    "            }\n"
    "            Pe[tid * 8u + kp] = pev;\n"
    "            Po[tid * 8u + kp] = pov;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_float8x8 mae0, mae1, mao0, mao1, mp;\n"
    "        simdgroup_load(mae0, Ae + 0u, 16u);\n"
    "        simdgroup_load(mae1, Ae + 8u, 16u);\n"
    "        simdgroup_load(mao0, Ao + 0u, 16u);\n"
    "        simdgroup_load(mao1, Ao + 8u, 16u);\n"
    "        simdgroup_load(mp, Pe + (r0 + 0u) * 8u, 8u);\n"
    "        simdgroup_multiply_accumulate(fe00, mp, mae0, fe00);\n"
    "        simdgroup_multiply_accumulate(fe01, mp, mae1, fe01);\n"
    "        simdgroup_load(mp, Pe + (r0 + 8u) * 8u, 8u);\n"
    "        simdgroup_multiply_accumulate(fe10, mp, mae0, fe10);\n"
    "        simdgroup_multiply_accumulate(fe11, mp, mae1, fe11);\n"
    "        simdgroup_load(mp, Pe + (r0 + 16u) * 8u, 8u);\n"
    "        simdgroup_multiply_accumulate(fe20, mp, mae0, fe20);\n"
    "        simdgroup_multiply_accumulate(fe21, mp, mae1, fe21);\n"
    "        simdgroup_load(mp, Pe + (r0 + 24u) * 8u, 8u);\n"
    "        simdgroup_multiply_accumulate(fe30, mp, mae0, fe30);\n"
    "        simdgroup_multiply_accumulate(fe31, mp, mae1, fe31);\n"
    "        simdgroup_load(mp, Po + (r0 + 0u) * 8u, 8u);\n"
    "        simdgroup_multiply_accumulate(fo00, mp, mao0, fo00);\n"
    "        simdgroup_multiply_accumulate(fo01, mp, mao1, fo01);\n"
    "        simdgroup_load(mp, Po + (r0 + 8u) * 8u, 8u);\n"
    "        simdgroup_multiply_accumulate(fo10, mp, mao0, fo10);\n"
    "        simdgroup_multiply_accumulate(fo11, mp, mao1, fo11);\n"
    "        simdgroup_load(mp, Po + (r0 + 16u) * 8u, 8u);\n"
    "        simdgroup_multiply_accumulate(fo20, mp, mao0, fo20);\n"
    "        simdgroup_multiply_accumulate(fo21, mp, mao1, fo21);\n"
    "        simdgroup_load(mp, Po + (r0 + 24u) * 8u, 8u);\n"
    "        simdgroup_multiply_accumulate(fo30, mp, mao0, fo30);\n"
    "        simdgroup_multiply_accumulate(fo31, mp, mao1, fo31);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "\n"
    "    // Reuse Pe[128*8=1024] + Po[128*8=1024] = 2048 floats = 128 x 16 scratch!\n"
    "    // Flush all 128 x 16 fe values in 1 pass, then all 128 x 16 fo values!\n"
    "    ulong stride_m = (ulong)P.n_half * P.cols_pad;\n"
    "    device float *fe_m = fe_out + (ulong)m * stride_m;\n"
    "    device float *fo_m = fo_out + (ulong)m * stride_m;\n"
    "    // Store fe into Pe (rows 0..63) and Po (rows 64..127) via per-sg half\n"
    "    for (uint pass = 0u; pass < 2u; pass++) {\n"
    "        if (pass == 0u) {\n"
    "            // Store even rows 0..63 into Pe[64*16], rows 64..127 into Po[64*16]\n"
    "            threadgroup float *dst_sm = (sg < 2u) ? (Pe + sg * 32u * 16u) : (Po + (sg - 2u) * 32u * 16u);\n"
    "            simdgroup_store(fe00, dst_sm + 0u * 16u + 0u, 16u);\n"
    "            simdgroup_store(fe01, dst_sm + 0u * 16u + 8u, 16u);\n"
    "            simdgroup_store(fe10, dst_sm + 8u * 16u + 0u, 16u);\n"
    "            simdgroup_store(fe11, dst_sm + 8u * 16u + 8u, 16u);\n"
    "            simdgroup_store(fe20, dst_sm + 16u * 16u + 0u, 16u);\n"
    "            simdgroup_store(fe21, dst_sm + 16u * 16u + 8u, 16u);\n"
    "            simdgroup_store(fe30, dst_sm + 24u * 16u + 0u, 16u);\n"
    "            simdgroup_store(fe31, dst_sm + 24u * 16u + 8u, 16u);\n"
    "        } else {\n"
    "            threadgroup float *dst_sm = (sg < 2u) ? (Pe + sg * 32u * 16u) : (Po + (sg - 2u) * 32u * 16u);\n"
    "            simdgroup_store(fo00, dst_sm + 0u * 16u + 0u, 16u);\n"
    "            simdgroup_store(fo01, dst_sm + 0u * 16u + 8u, 16u);\n"
    "            simdgroup_store(fo10, dst_sm + 8u * 16u + 0u, 16u);\n"
    "            simdgroup_store(fo11, dst_sm + 8u * 16u + 8u, 16u);\n"
    "            simdgroup_store(fo20, dst_sm + 16u * 16u + 0u, 16u);\n"
    "            simdgroup_store(fo21, dst_sm + 16u * 16u + 8u, 16u);\n"
    "            simdgroup_store(fo30, dst_sm + 24u * 16u + 0u, 16u);\n"
    "            simdgroup_store(fo31, dst_sm + 24u * 16u + 8u, 16u);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        device float *out_m = (pass == 0u) ? fe_m : fo_m;\n"
    "        for (uint idx = tid; idx < 128u * 16u; idx += 128u) {\n"
    "            uint lr = idx >> 4;\n"
    "            uint lc = idx & 15u;\n"
    "            uint jg = j0 + lr;\n"
    "            uint cg = c0 + lc;\n"
    "            if (jg < P.n_half && cg < P.b_cnt * 2u) {\n"
    "                float v = (lr < 64u) ? Pe[lr * 16u + lc] : Po[(lr - 64u) * 16u + lc];\n"
    "                out_m[(ulong)jg * P.cols_pad + cg] = v;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void gfd_sht_inv_fft(\n"
    "    device const float *fe_in [[buffer(0)]],\n"
    "    device const float *fo_in [[buffer(1)]],\n"
    "    device float *grid_out [[buffer(2)]],\n"
    "    device const float2 *tw_all [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    constant ShtP &P [[buffer(5)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint3 tid3 [[thread_position_in_threadgroup]],\n"
    "    uint3 tpg3 [[threads_per_threadgroup]]) {\n"
    "    uint tid = tid3.x, tpg = tpg3.x;\n"
    "    if ((atomic_load_explicit(&st->err_flags, memory_order_relaxed) & 1u) != 0u) return;\n"
    "    uint t_row = tpg / P.r_tg;\n"
    "    uint r_loc = tid / t_row;\n"
    "    uint lt = tid - r_loc * t_row;\n"
    "    uint lat = tgid.x * P.r_tg + r_loc;\n"
    "    uint bi = tgid.y;\n"
    "    if (bi >= P.b_cnt) return;\n"
    "    uint row_base = r_loc * P.n_lon;\n"
    "    bool active = (lat < P.n_half);\n"
    "    if (active) {\n"
    "        ulong stride_m = (ulong)P.n_half * P.cols_pad;\n"
    "        ulong jb = (ulong)lat * P.cols_pad + (ulong)bi * 2u;\n"
    "        for (uint k = lt; k < P.n_lon; k += t_row) {\n"
    "            float2 v = float2(0.0f);\n"
    "            if (k == 0u) {\n"
    "                v = float2(fe_in[jb], fo_in[jb]);\n"
    "            } else if (k <= P.l_max) {\n"
    "                ulong src = (ulong)k * stride_m + jb;\n"
    "                float xr = fe_in[src], xi = fe_in[src + 1u];\n"
    "                float yr = fo_in[src], yi = fo_in[src + 1u];\n"
    "                v = float2(xr - yi, xi + yr);\n"
    "            } else if (P.n_lon - k <= P.l_max) {\n"
    "                uint m = P.n_lon - k;\n"
    "                ulong src = (ulong)m * stride_m + jb;\n"
    "                float xr = fe_in[src], xi = fe_in[src + 1u];\n"
    "                float yr = fo_in[src], yi = fo_in[src + 1u];\n"
    "                v = float2(xr + yi, -xi + yr);\n"
    "            }\n"
    "            sm[row_base + swz16(bitrev_n(k, P.log2_nlon))] = v;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_inplace_dit_sm(sm, row_base, P.n_lon, P.log2_nlon, t_row, lt,\n"
    "                       tw_all + P.tw_off, -1.0f);\n"
    "    if (!active) return;\n"
    "    uint b_abs = P.b_start + bi;\n"
    "    bool is_eq = (P.has_eq != 0u && lat == P.n_half - 1u);\n"
    "    ulong off_n = ((ulong)b_abs * P.n_lat + lat) * P.n_lon;\n"
    "    ulong off_s = ((ulong)b_abs * P.n_lat + (P.n_lat - 1u - lat)) * P.n_lon;\n"
    "    uint bad = 0u;\n"
    "    for (uint k = lt; k < P.n_lon; k += t_row) {\n"
    "        float2 z = sm[row_base + swz16(k)];\n"
    "        float fn = z.x + z.y;\n"
    "        if (!isfinite(fn)) bad = 1u;\n"
    "        grid_out[off_n + k] = fn;\n"
    "        if (!is_eq) {\n"
    "            float fs = z.x - z.y;\n"
    "            if (!isfinite(fs)) bad = 1u;\n"
    "            grid_out[off_s + k] = fs;\n"
    "        }\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Overflow-proof scaled SHT summary (fwd: spectral Parseval energy + max mag;\n"
    "// inv: physical Gauss-Legendre energy + max abs)\n"
    "kernel void gfd_sht_summary(\n"
    "    device const float *buf [[buffer(0)]],\n"
    "    device const GlTbl *gl [[buffer(1)]],\n"
    "    device GfdState *st [[buffer(2)]],\n"
    "    device float *sum_out [[buffer(3)]],\n"
    "    constant ShtP &P [[buffer(4)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red_m[8];\n"
    "    threadgroup float2 red_s[8];\n"
    "    uint ef = atomic_load_explicit(&st->err_flags, memory_order_relaxed);\n"
    "    if (ef != 0u) {\n"
    "        if (tid == 0u && P.write_sum != 0u) {\n"
    "            sum_out[0] = 0.0f; sum_out[1] = 0.0f; sum_out[2] = 0.0f;\n"
    "            sum_out[3] = err_to_f32(ef);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    bool is_fwd = (P.pad0 == 0u);\n"
    "    float lmax = 0.0f;\n"
    "    if (is_fwd) {\n"
    "        ulong total = (ulong)P.b_cnt * P.n_spec;\n"
    "        for (ulong idx = tid; idx < total; idx += 256u) {\n"
    "            uint bi = (uint)(idx / P.n_spec);\n"
    "            uint si = (uint)(idx - (ulong)bi * P.n_spec);\n"
    "            ulong p = ((ulong)(P.b_start + bi) * P.n_spec + si) * 2u;\n"
    "            lmax = max(lmax, max(fabs(buf[p]), fabs(buf[p + 1u])));\n"
    "        }\n"
    "    } else {\n"
    "        ulong plane = (ulong)P.n_lat * P.n_lon;\n"
    "        ulong total = (ulong)P.b_cnt * plane;\n"
    "        for (ulong idx = tid; idx < total; idx += 256u) {\n"
    "            uint bi = (uint)(idx / plane);\n"
    "            uint rem = (uint)(idx - (ulong)bi * plane);\n"
    "            ulong p = (ulong)(P.b_start + bi) * plane + rem;\n"
    "            lmax = max(lmax, fabs(buf[p]));\n"
    "        }\n"
    "    }\n"
    "    lmax = simd_max(lmax);\n"
    "    if (sid == 0u) red_m[sg] = lmax;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float gmax = 0.0f;\n"
    "    for (uint i = 0u; i < 8u; i++) gmax = max(gmax, red_m[i]);\n"
    "    float sc = (gmax > 0.0f) ? gmax : 1.0f;\n"
    "\n"
    "    float2 acc = float2(0.0f);\n"
    "    float lpk = 0.0f;\n"
    "    if (is_fwd) {\n"
    "        ulong total = (ulong)P.b_cnt * P.n_spec;\n"
    "        for (ulong idx = tid; idx < total; idx += 256u) {\n"
    "            uint bi = (uint)(idx / P.n_spec);\n"
    "            uint si = (uint)(idx - (ulong)bi * P.n_spec);\n"
    "            ulong p = ((ulong)(P.b_start + bi) * P.n_spec + si) * 2u;\n"
    "            float m_wt = (si <= P.l_max) ? 1.0f : 2.0f;\n"
    "            float xr = buf[p] / sc, xi = buf[p + 1u] / sc;\n"
    "            float sq = fma(xr, xr, xi * xi);\n"
    "            lpk = max(lpk, sqrt(sq));\n"
    "            acc = df_add(acc, float2(m_wt * sq, 0.0f));\n"
    "        }\n"
    "    } else {\n"
    "        ulong plane = (ulong)P.n_lat * P.n_lon;\n"
    "        ulong total = (ulong)P.b_cnt * plane;\n"
    "        float dphi = GFD_TWO_PI / (float)P.n_lon;\n"
    "        for (ulong idx = tid; idx < total; idx += 256u) {\n"
    "            uint bi = (uint)(idx / plane);\n"
    "            uint rem = (uint)(idx - (ulong)bi * plane);\n"
    "            uint lat = rem / P.n_lon;\n"
    "            ulong p = (ulong)(P.b_start + bi) * plane + rem;\n"
    "            float v = buf[p] / sc;\n"
    "            lpk = max(lpk, fabs(v));\n"
    "            acc = df_add(acc, float2((gl->w[lat] * dphi) * (v * v), 0.0f));\n"
    "        }\n"
    "    }\n"
    "    float2 sa = float2(simd_sum(acc.x), simd_sum(acc.y));\n"
    "    float spk = simd_max(lpk);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid == 0u) {\n"
    "        red_s[sg] = sa;\n"
    "        red_m[sg] = spk;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 tot = float2(0.0f);\n"
    "        float gpk = 0.0f;\n"
    "        for (uint i = 0u; i < 8u; i++) {\n"
    "            tot = df_add(tot, red_s[i]);\n"
    "            gpk = max(gpk, red_m[i]);\n"
    "        }\n"
    "        st->s0_hi = tot.x; st->s0_lo = tot.y;\n"
    "        st->s1_hi = gpk; st->s1_lo = 0.0f;\n"
    "        st->scale0 = sc;\n"
    "        if (P.write_sum != 0u) {\n"
    "            float en = (tot.x + tot.y) * sc * sc / (float)P.b_cnt;\n"
    "            sum_out[0] = en;\n"
    "            sum_out[1] = gpk * sc;\n"
    "            sum_out[2] = 0.0f;\n"
    "            sum_out[3] = isfinite(gmax) ? 0.0f : 1.0f;\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char *const kGfdMslPart2 =
    "// -----------------------------------------------------------------------\n"
    "// Pillar 2: Single-CB Rotating-Sphere Pseudospectral SWE Kernels\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void gfd_swe_init_pack(\n"
    "    device const float *zeta_in [[buffer(0)]],\n"
    "    device const float *div_in [[buffer(1)]],\n"
    "    device const float *phi_in [[buffer(2)]],\n"
    "    device float *pack_out [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    constant SweP &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong n_pts = (ulong)P.n_lat * P.n_lon;\n"
    "    if ((ulong)gid >= n_pts) return;\n"
    "    float z = zeta_in[gid], d = div_in[gid], ph = phi_in[gid];\n"
    "    uint eb = 0u;\n"
    "    if (!isfinite(z) || !isfinite(d) || !isfinite(ph)) eb |= 1u;\n"
    "    else if (ph <= 0.0f) eb |= 2u;\n"
    "    if (simd_any(eb != 0u)) flag_err(st, simd_or(eb));\n"
    "    if (eb == 0u) {\n"
    "        pack_out[gid] = z;\n"
    "        pack_out[n_pts + gid] = d;\n"
    "        pack_out[2u * n_pts + gid] = ph - P.phi_bar;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Zero (l=0, m=0) mode of zeta and div spectral arrays.\n"
    "kernel void gfd_swe_zero_dc(\n"
    "    device float *spec3 [[buffer(0)]],\n"
    "    constant SweP &P [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid == 0u) {\n"
    "        ulong s2 = (ulong)P.n_spec * 2u;\n"
    "        spec3[0] = 0.0f; spec3[1] = 0.0f;\n"
    "        spec3[s2 + 0u] = 0.0f; spec3[s2 + 1u] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Fused 4-field inverse vector Legendre: (zs, ds, ps) -> (fe, fo) [m, j, 8]\n"
    "// 48-bit double-float Legendre recurrence with host-precomputed double tables!\n"
    "// 1 TG per (m, j_tile=64), 64 threads = 2 simdgroups, zero SRAM spill.\n"
    "kernel void gfd_swe_inv_leg(\n"
    "    device const float *spec3 [[buffer(0)]],\n"
    "    device float *fe_out [[buffer(1)]],\n"
    "    device float *fo_out [[buffer(2)]],\n"
    "    device const GlTbl *gl [[buffer(3)]],\n"
    "    device const float2 *rec_tbl [[buffer(4)]],\n"
    "    device GfdState *st [[buffer(5)]],\n"
    "    constant SweP &P [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    uint tid = tid2.x;\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    uint m = tgid.x;\n"
    "    uint jj = tgid.y * 64u + tid;\n"
    "    if (m > P.l_max) return;\n"
    "    bool j_ok = (jj < P.n_half);\n"
    "\n"
    "    float2 pp = float2(0.0f), pc = float2(0.0f), mu = float2(0.0f);\n"
    "    int ex = 0;\n"
    "    if (j_ok) {\n"
    "        mu = float2(gl->mu_df[2u * jj], gl->mu_df[2u * jj + 1u]);\n"
    "        float2 lcm = float2(gl->log2_cm_df[2u * m], gl->log2_cm_df[2u * m + 1u]);\n"
    "        float2 ls = float2(gl->log2_sin_df[2u * jj], gl->log2_sin_df[2u * jj + 1u]);\n"
    "        float pm = 0.0f;\n"
    "        seed_pmm_df(m, ls, lcm, pm, ex);\n"
    "        pc = float2(pm, 0.0f);\n"
    "    }\n"
    "\n"
    "    ulong s2 = (ulong)P.n_spec * 2u;\n"
    "    device const float *zs = spec3;\n"
    "    device const float *ds = spec3 + s2;\n"
    "    device const float *ps = spec3 + 2u * s2;\n"
    "    uint m_base = sht_m_base(P.l_max, m);\n"
    "    float R2 = P.radius * P.radius;\n"
    "    float mf = (float)m * P.inv_R;\n"
    "\n"
    "    float4 e0 = float4(0.0f), e1 = float4(0.0f);\n"
    "    float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
    "\n"
    "    threadgroup float4 sm_vp0[32];\n"
    "    threadgroup float4 sm_vp1[32];\n"
    "    threadgroup float4 sm_vh1[32];\n"
    "    threadgroup float4 sm_ab[32];\n"
    "    threadgroup float4 sm_cp[32];\n"
    "\n"
    "    for (uint l0 = m; l0 <= P.l_max; l0 += 32u) {\n"
    "        if (tid < 32u) {\n"
    "            uint l = l0 + tid;\n"
    "            if (l <= P.l_max) {\n"
    "                uint mode = m_base + (l - m);\n"
    "                ulong idx = (ulong)mode * 2u;\n"
    "                float zr = zs[idx], zi = (m == 0u) ? 0.0f : zs[idx + 1u];\n"
    "                float dr = ds[idx], di = (m == 0u) ? 0.0f : ds[idx + 1u];\n"
    "                float pr = ps[idx], pi = (m == 0u) ? 0.0f : ps[idx + 1u];\n"
    "                float inv_lap = (l == 0u) ? 0.0f : (-R2 / (float)((ulong)l * (l + 1u)));\n"
    "                float psir = inv_lap * zr, psii = inv_lap * zi;\n"
    "                float chir = inv_lap * dr, chii = inv_lap * di;\n"
    "                sm_vp0[tid] = float4(zr, zi, pr, pi);\n"
    "                sm_vp1[tid] = float4(-mf * chii, mf * chir, -mf * psii, mf * psir);\n"
    "                sm_vh1[tid] = float4(-P.inv_R * psir, -P.inv_R * psii, P.inv_R * chir, P.inv_R * chii);\n"
    "                float2 an = rec_tbl[(ulong)mode * 3u + 0u];\n"
    "                float2 bn = rec_tbl[(ulong)mode * 3u + 1u];\n"
    "                float2 cp = rec_tbl[(ulong)mode * 3u + 2u];\n"
    "                sm_ab[tid] = float4(an.x, an.y, bn.x, bn.y);\n"
    "                sm_cp[tid] = float4(cp.x, cp.y, (float)l, 0.0f);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        uint lim = min(32u, P.l_max - l0 + 1u);\n"
    "        if (j_ok) {\n"
    "            for (uint t = 0u; t < lim; t++) {\n"
    "                uint l = l0 + t;\n"
    "                uint k = l - m;\n"
    "                float4 ab = sm_ab[t];\n"
    "                float4 cp4 = sm_cp[t];\n"
    "                float2 mu_pc = df_mul(mu, pc);\n"
    "                float2 hc = df_sub(df_mul(float2(cp4.x, cp4.y), pp), df_mul_f(mu_pc, cp4.z));\n"
    "                float pv = unscale_p(pc.x + pc.y, ex);\n"
    "                float hv = unscale_p(hc.x + hc.y, ex);\n"
    "                if ((k & 1u) == 0u) {\n"
    "                    e0 = fma(float4(pv), sm_vp0[t], e0);\n"
    "                    e1 = fma(float4(pv), sm_vp1[t], e1);\n"
    "                    o1 = fma(float4(hv), sm_vh1[t], o1);\n"
    "                } else {\n"
    "                    o0 = fma(float4(pv), sm_vp0[t], o0);\n"
    "                    o1 = fma(float4(pv), sm_vp1[t], o1);\n"
    "                    e1 = fma(float4(hv), sm_vh1[t], e1);\n"
    "                }\n"
    "                if (l < P.l_max) {\n"
    "                    float2 pn = df_sub(df_mul(float2(ab.x, ab.y), mu_pc),\n"
    "                                       df_mul(float2(ab.z, ab.w), pp));\n"
    "                    if (ex < 0 && (fabs(pc.x) >= GFD_RESCALE_THR || fabs(pn.x) >= GFD_RESCALE_THR)) {\n"
    "                        pc = float2(pc.x * GFD_INV_SCALE_F, pc.y * GFD_INV_SCALE_F);\n"
    "                        pn = float2(pn.x * GFD_INV_SCALE_F, pn.y * GFD_INV_SCALE_F);\n"
    "                        ex += 1;\n"
    "                    }\n"
    "                    pp = pc; pc = pn;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    if (j_ok) {\n"
    "        ulong dst = ((ulong)m * P.n_half + jj) * 8u;\n"
    "        fe_out[dst+0u]=e0.x; fe_out[dst+1u]=e0.y; fe_out[dst+2u]=e0.z; fe_out[dst+3u]=e0.w;\n"
    "        fe_out[dst+4u]=e1.x; fe_out[dst+5u]=e1.y; fe_out[dst+6u]=e1.z; fe_out[dst+7u]=e1.w;\n"
    "        fo_out[dst+0u]=o0.x; fo_out[dst+1u]=o0.y; fo_out[dst+2u]=o0.z; fo_out[dst+3u]=o0.w;\n"
    "        fo_out[dst+4u]=o1.x; fo_out[dst+5u]=o1.y; fo_out[dst+6u]=o1.z; fo_out[dst+7u]=o1.w;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Inverse FFT for the 4 SWE fields (zeta, phi_p, U, V) -> phys_4 [4, n_lat, n_lon]\n"
    "kernel void gfd_swe_inv_fft(\n"
    "    device const float *fe_in [[buffer(0)]],\n"
    "    device const float *fo_in [[buffer(1)]],\n"
    "    device float *phys4 [[buffer(2)]],\n"
    "    device const float2 *tw_all [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    constant SweP &P [[buffer(5)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint3 tid3 [[thread_position_in_threadgroup]],\n"
    "    uint3 tpg3 [[threads_per_threadgroup]]) {\n"
    "    uint tid = tid3.x, tpg = tpg3.x;\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    uint t_row = tpg / P.r_tg;\n"
    "    uint r_loc = tid / t_row;\n"
    "    uint lt = tid - r_loc * t_row;\n"
    "    uint lat = tgid.x * P.r_tg + r_loc;\n"
    "    uint f = tgid.y; // 0..3\n"
    "    if (f >= 4u) return;\n"
    "    uint row_base = r_loc * P.n_lon;\n"
    "    bool active = (lat < P.n_half);\n"
    "    if (active) {\n"
    "        ulong stride_m = (ulong)P.n_half * 8u;\n"
    "        ulong jf = (ulong)lat * 8u + f * 2u;\n"
    "        for (uint k = lt; k < P.n_lon; k += t_row) {\n"
    "            float2 v = float2(0.0f);\n"
    "            if (k == 0u) {\n"
    "                v = float2(fe_in[jf], fo_in[jf]);\n"
    "            } else if (k <= P.l_max) {\n"
    "                ulong src = (ulong)k * stride_m + jf;\n"
    "                float xr = fe_in[src], xi = fe_in[src + 1u];\n"
    "                float yr = fo_in[src], yi = fo_in[src + 1u];\n"
    "                v = float2(xr - yi, xi + yr);\n"
    "            } else if (P.n_lon - k <= P.l_max) {\n"
    "                uint m = P.n_lon - k;\n"
    "                ulong src = (ulong)m * stride_m + jf;\n"
    "                float xr = fe_in[src], xi = fe_in[src + 1u];\n"
    "                float yr = fo_in[src], yi = fo_in[src + 1u];\n"
    "                v = float2(xr + yi, -xi + yr);\n"
    "            }\n"
    "            sm[row_base + swz16(bitrev_n(k, P.log2_nlon))] = v;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_inplace_dit_sm(sm, row_base, P.n_lon, P.log2_nlon, t_row, lt,\n"
    "                       tw_all + P.tw_off, -1.0f);\n"
    "    if (!active) return;\n"
    "    bool is_eq = (P.has_eq != 0u && lat == P.n_half - 1u);\n"
    "    ulong plane = (ulong)P.n_lat * P.n_lon;\n"
    "    ulong off_n = (ulong)f * plane + (ulong)lat * P.n_lon;\n"
    "    ulong off_s = (ulong)f * plane + (ulong)(P.n_lat - 1u - lat) * P.n_lon;\n"
    "    uint bad = 0u;\n"
    "    for (uint k = lt; k < P.n_lon; k += t_row) {\n"
    "        float2 z = sm[row_base + swz16(k)];\n"
    "        float fn = z.x + z.y;\n"
    "        if (!isfinite(fn)) bad = 1u;\n"
    "        phys4[off_n + k] = fn;\n"
    "        if (!is_eq) {\n"
    "            float fs = z.x - z.y;\n"
    "            if (!isfinite(fs)) bad = 1u;\n"
    "            phys4[off_s + k] = fs;\n"
    "        }\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Fused nonlinear flux evaluation + forward weighted FFT of 5 fields\n"
    "// (A_lam, A_phi, B_lam, B_phi, KE) -> fe5, fo5 [m, j, 10]!\n"
    "kernel void gfd_swe_flux_fwd_fft(\n"
    "    device const float *phys4 [[buffer(0)]],\n"
    "    device float *fe5 [[buffer(1)]],\n"
    "    device float *fo5 [[buffer(2)]],\n"
    "    device const GlTbl *gl [[buffer(3)]],\n"
    "    device const float2 *tw_all [[buffer(4)]],\n"
    "    device GfdState *st [[buffer(5)]],\n"
    "    constant SweP &P [[buffer(6)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint3 tid3 [[thread_position_in_threadgroup]],\n"
    "    uint3 tpg3 [[threads_per_threadgroup]]) {\n"
    "    uint tid = tid3.x, tpg = tpg3.x;\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    uint t_row = tpg / P.r_tg;\n"
    "    uint r_loc = tid / t_row;\n"
    "    uint lt = tid - r_loc * t_row;\n"
    "    uint lat = tgid.x * P.r_tg + r_loc;\n"
    "    uint f = tgid.y; // 0..4 (Al, Ap, Bl, Bp, KE)\n"
    "    if (f >= 5u) return;\n"
    "    uint row_base = r_loc * P.n_lon;\n"
    "    bool active = (lat < P.n_half);\n"
    "    if (active) {\n"
    "        bool is_eq = (P.has_eq != 0u && lat == P.n_half - 1u);\n"
    "        ulong plane = (ulong)P.n_lat * P.n_lon;\n"
    "        ulong rn = (ulong)lat * P.n_lon;\n"
    "        ulong rs = (ulong)(P.n_lat - 1u - lat) * P.n_lon;\n"
    "        float f_n = 2.0f * P.omega * gl->mu[lat];\n"
    "        float f_s = -f_n;\n"
    "        float inv_s2 = gl->inv_sin2[lat];\n"
    "        float w_ke = gl->w[lat] * P.scale_lon;\n"
    "        float wt = (f < 4u) ? (w_ke * inv_s2) : w_ke;\n"
    "        for (uint k = lt; k < P.n_lon; k += t_row) {\n"
    "            float zn = phys4[0u * plane + rn + k];\n"
    "            float pn = phys4[1u * plane + rn + k];\n"
    "            float Un = phys4[2u * plane + rn + k];\n"
    "            float Vn = phys4[3u * plane + rn + k];\n"
    "            float fn = 0.0f;\n"
    "            if (f == 0u) fn = Un * (zn + f_n);\n"
    "            else if (f == 1u) fn = Vn * (zn + f_n);\n"
    "            else if (f == 2u) fn = Un * pn;\n"
    "            else if (f == 3u) fn = Vn * pn;\n"
    "            else fn = 0.5f * (Un * Un + Vn * Vn) * inv_s2;\n"
    "            float fs = 0.0f;\n"
    "            if (!is_eq) {\n"
    "                float zs = phys4[0u * plane + rs + k];\n"
    "                float ps = phys4[1u * plane + rs + k];\n"
    "                float Us = phys4[2u * plane + rs + k];\n"
    "                float Vs = phys4[3u * plane + rs + k];\n"
    "                if (f == 0u) fs = Us * (zs + f_s);\n"
    "                else if (f == 1u) fs = Vs * (zs + f_s);\n"
    "                else if (f == 2u) fs = Us * ps;\n"
    "                else if (f == 3u) fs = Vs * ps;\n"
    "                else fs = 0.5f * (Us * Us + Vs * Vs) * inv_s2;\n"
    "            }\n"
    "            sm[row_base + swz16(bitrev_n(k, P.log2_nlon))] =\n"
    "                float2(wt * (fn + fs), is_eq ? 0.0f : (wt * (fn - fs)));\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_inplace_dit_sm(sm, row_base, P.n_lon, P.log2_nlon, t_row, lt,\n"
    "                       tw_all + P.tw_off, 1.0f);\n"
    "    if (!active) return;\n"
    "    ulong stride_m = (ulong)P.n_half * 10u;\n"
    "    ulong jf = (ulong)lat * 10u + f * 2u;\n"
    "    for (uint m = lt; m <= P.l_max; m += t_row) {\n"
    "        ulong dst = (ulong)m * stride_m + jf;\n"
    "        if (m == 0u) {\n"
    "            float2 z0 = sm[row_base + swz16(0u)];\n"
    "            fe5[dst] = z0.x; fe5[dst + 1u] = 0.0f;\n"
    "            fo5[dst] = z0.y; fo5[dst + 1u] = 0.0f;\n"
    "        } else {\n"
    "            float2 zm = sm[row_base + swz16(m)];\n"
    "            float2 zq = sm[row_base + swz16(P.n_lon - m)];\n"
    "            fe5[dst] = 0.5f * (zm.x + zq.x);\n"
    "            fe5[dst + 1u] = 0.5f * (zm.y - zq.y);\n"
    "            fo5[dst] = 0.5f * (zm.y + zq.y);\n"
    "            fo5[dst + 1u] = 0.5f * (zq.x - zm.x);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Forward curl/div/scalar Legendre projection: (fe5, fo5) -> d_spec3 (dz, dd, dp)\n"
    "// 48-bit double-float Legendre recurrence with host-precomputed double tables.\n"
    "kernel void gfd_swe_fwd_leg(\n"
    "    device const float *fe5 [[buffer(0)]],\n"
    "    device const float *fo5 [[buffer(1)]],\n"
    "    device const float *spec_in [[buffer(2)]],\n"
    "    device float *dspec_out [[buffer(3)]],\n"
    "    device const GlTbl *gl [[buffer(4)]],\n"
    "    device const float2 *rec_tbl [[buffer(5)]],\n"
    "    device GfdState *st [[buffer(6)]],\n"
    "    constant SweP &P [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    uint m = tgid;\n"
    "    if (m > P.l_max) return;\n"
    "\n"
    "    float2 pp0 = float2(0.0f), pc0 = float2(0.0f), mu0 = float2(0.0f); int e0 = 0;\n"
    "    float2 pp1 = float2(0.0f), pc1 = float2(0.0f), mu1 = float2(0.0f); int e1 = 0;\n"
    "    float2 pp2 = float2(0.0f), pc2 = float2(0.0f), mu2 = float2(0.0f); int e2 = 0;\n"
    "    float2 pp3 = float2(0.0f), pc3 = float2(0.0f), mu3 = float2(0.0f); int e3 = 0;\n"
    "    float2 lcm = float2(gl->log2_cm_df[2u * m], gl->log2_cm_df[2u * m + 1u]);\n"
    "    uint n_slots = (P.n_half + 127u) >> 7;\n"
    "    for (uint sl = 0u; sl < n_slots; sl++) {\n"
    "        uint jj = sl * 128u + tid;\n"
    "        if (jj < P.n_half) {\n"
    "            float2 mu = float2(gl->mu_df[2u * jj], gl->mu_df[2u * jj + 1u]);\n"
    "            float2 ls = float2(gl->log2_sin_df[2u * jj], gl->log2_sin_df[2u * jj + 1u]);\n"
    "            float pm = 0.0f; int ex = 0;\n"
    "            seed_pmm_df(m, ls, lcm, pm, ex);\n"
    "            if (sl == 0u) { pc0 = float2(pm, 0.0f); e0 = ex; mu0 = mu; }\n"
    "            else if (sl == 1u) { pc1 = float2(pm, 0.0f); e1 = ex; mu1 = mu; }\n"
    "            else if (sl == 2u) { pc2 = float2(pm, 0.0f); e2 = ex; mu2 = mu; }\n"
    "            else { pc3 = float2(pm, 0.0f); e3 = ex; mu3 = mu; }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    threadgroup float red[4 * 18]; // 10 P-terms + 8 H-terms per simdgroup\n"
    "    ulong stride_m = (ulong)P.n_half * 10u;\n"
    "    device const float *fe_m = fe5 + (ulong)m * stride_m;\n"
    "    device const float *fo_m = fo5 + (ulong)m * stride_m;\n"
    "    ulong s2 = (ulong)P.n_spec * 2u;\n"
    "    uint m_base = sht_m_base(P.l_max, m);\n"
    "    float mf = (float)m;\n"
    "    uint bad = 0u;\n"
    "\n"
    "    for (uint l = m; l <= P.l_max; l++) {\n"
    "        uint k = l - m;\n"
    "        uint mode = m_base + k;\n"
    "        float lf = (float)l;\n"
    "        float2 a_next = rec_tbl[(ulong)mode * 3u + 0u];\n"
    "        float2 b_next = rec_tbl[(ulong)mode * 3u + 1u];\n"
    "        float2 c_prev = rec_tbl[(ulong)mode * 3u + 2u];\n"
    "        device const float *fp_src = ((k & 1u) == 0u) ? fe_m : fo_m;\n"
    "        device const float *fh_src = ((k & 1u) == 0u) ? fo_m : fe_m;\n"
    "\n"
    "        float4 pa0 = float4(0.0f), pa1 = float4(0.0f);\n"
    "        float2 pke = float2(0.0f);\n"
    "        float4 ha0 = float4(0.0f), ha1 = float4(0.0f);\n"
    "        for (uint sl = 0u; sl < n_slots; sl++) {\n"
    "            uint jj = sl * 128u + tid;\n"
    "            if (jj >= P.n_half) continue;\n"
    "            float2 pp = (sl==0u)?pp0:(sl==1u?pp1:(sl==2u?pp2:pp3));\n"
    "            float2 pc = (sl==0u)?pc0:(sl==1u?pc1:(sl==2u?pc2:pc3));\n"
    "            int ex = (sl==0u)?e0:(sl==1u?e1:(sl==2u?e2:e3));\n"
    "            float2 mu = (sl==0u)?mu0:(sl==1u?mu1:(sl==2u?mu2:mu3));\n"
    "            float2 mu_pc = df_mul(mu, pc);\n"
    "            float2 hc = df_sub(df_mul(c_prev, pp), df_mul_f(mu_pc, lf));\n"
    "            float pv = unscale_p(pc.x + pc.y, ex);\n"
    "            float hv = unscale_p(hc.x + hc.y, ex);\n"
    "            ulong off = (ulong)jj * 10u;\n"
    "            if (pv != 0.0f) {\n"
    "                pa0 = fma(float4(pv), float4(fp_src[off], fp_src[off+1u], fp_src[off+2u], fp_src[off+3u]), pa0);\n"
    "                pa1 = fma(float4(pv), float4(fp_src[off+4u], fp_src[off+5u], fp_src[off+6u], fp_src[off+7u]), pa1);\n"
    "                pke = fma(float2(pv), float2(fp_src[off+8u], fp_src[off+9u]), pke);\n"
    "            }\n"
    "            if (hv != 0.0f) {\n"
    "                ha0 = fma(float4(hv), float4(fh_src[off], fh_src[off+1u], fh_src[off+2u], fh_src[off+3u]), ha0);\n"
    "                ha1 = fma(float4(hv), float4(fh_src[off+4u], fh_src[off+5u], fh_src[off+6u], fh_src[off+7u]), ha1);\n"
    "            }\n"
    "            if (l < P.l_max) {\n"
    "                float2 pn = df_sub(df_mul(a_next, mu_pc), df_mul(b_next, pp));\n"
    "                if (ex < 0 && (fabs(pc.x) >= GFD_RESCALE_THR || fabs(pn.x) >= GFD_RESCALE_THR)) {\n"
    "                    pc = float2(pc.x * GFD_INV_SCALE_F, pc.y * GFD_INV_SCALE_F);\n"
    "                    pn = float2(pn.x * GFD_INV_SCALE_F, pn.y * GFD_INV_SCALE_F);\n"
    "                    ex += 1;\n"
    "                }\n"
    "                if (sl == 0u) { pp0 = pc; pc0 = pn; e0 = ex; }\n"
    "                else if (sl == 1u) { pp1 = pc; pc1 = pn; e1 = ex; }\n"
    "                else if (sl == 2u) { pp2 = pc; pc2 = pn; e2 = ex; }\n"
    "                else { pp3 = pc; pc3 = pn; e3 = ex; }\n"
    "            }\n"
    "        }\n"
    "        pa0 = float4(simd_sum(pa0.x), simd_sum(pa0.y), simd_sum(pa0.z), simd_sum(pa0.w));\n"
    "        pa1 = float4(simd_sum(pa1.x), simd_sum(pa1.y), simd_sum(pa1.z), simd_sum(pa1.w));\n"
    "        pke = float2(simd_sum(pke.x), simd_sum(pke.y));\n"
    "        ha0 = float4(simd_sum(ha0.x), simd_sum(ha0.y), simd_sum(ha0.z), simd_sum(ha0.w));\n"
    "        ha1 = float4(simd_sum(ha1.x), simd_sum(ha1.y), simd_sum(ha1.z), simd_sum(ha1.w));\n"
    "        if (sid == 0u) {\n"
    "            uint b = sg * 18u;\n"
    "            red[b+0u]=pa0.x; red[b+1u]=pa0.y; red[b+2u]=pa0.z; red[b+3u]=pa0.w;\n"
    "            red[b+4u]=pa1.x; red[b+5u]=pa1.y; red[b+6u]=pa1.z; red[b+7u]=pa1.w;\n"
    "            red[b+8u]=pke.x; red[b+9u]=pke.y;\n"
    "            red[b+10u]=ha0.x; red[b+11u]=ha0.y; red[b+12u]=ha0.z; red[b+13u]=ha0.w;\n"
    "            red[b+14u]=ha1.x; red[b+15u]=ha1.y; red[b+16u]=ha1.z; red[b+17u]=ha1.w;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float v[18];\n"
    "            for (uint q = 0u; q < 18u; q++) v[q] = red[q] + red[18u+q] + red[36u+q] + red[54u+q];\n"
    "            float lap = (float)((ulong)l * (l + 1u)) * P.inv_R2;\n"
    "            ulong idx = (ulong)(m_base + k) * 2u;\n"
    "            float dzr = P.inv_R * (mf * v[1] + v[12]);\n"
    "            float dzi = (m == 0u) ? 0.0f : (P.inv_R * (-mf * v[0] + v[13]));\n"
    "            float ddr = P.inv_R * (-mf * v[3] + v[10]) + lap * v[8];\n"
    "            float ddi = (m == 0u) ? 0.0f : (P.inv_R * (mf * v[2] + v[11]) + lap * v[9]);\n"
    "            float dpr = P.inv_R * (mf * v[5] + v[16]);\n"
    "            float dpi = (m == 0u) ? 0.0f : (P.inv_R * (-mf * v[4] + v[17]));\n"
    "            if (P.include_linear != 0u) {\n"
    "                ddr += lap * spec_in[2u * s2 + idx];\n"
    "                if (m > 0u) ddi += lap * spec_in[2u * s2 + idx + 1u];\n"
    "                dpr -= P.phi_bar * spec_in[s2 + idx];\n"
    "                if (m > 0u) dpi -= P.phi_bar * spec_in[s2 + idx + 1u];\n"
    "            }\n"
    "            if (l == 0u) { dzr = 0.0f; dzi = 0.0f; ddr = 0.0f; ddi = 0.0f; }\n"
    "            if (!isfinite(dzr) || !isfinite(dzi) || !isfinite(ddr) ||\n"
    "                !isfinite(ddi) || !isfinite(dpr) || !isfinite(dpi)) bad = 1u;\n"
    "            dspec_out[idx] = dzr; dspec_out[idx + 1u] = dzi;\n"
    "            dspec_out[s2 + idx] = ddr; dspec_out[s2 + idx + 1u] = ddi;\n"
    "            dspec_out[2u * s2 + idx] = dpr; dspec_out[2u * s2 + idx + 1u] = dpi;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (bad != 0u) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Spectral RK4 & Semi-Implicit updates over all (l, m) modes.\n"
    "// Uses l_of_idx table (or computes l from m_base). Pass precomputed l_idx[n_spec]!\n"
    "kernel void gfd_swe_rk4_upd(\n"
    "    device float *s_cur [[buffer(0)]],\n"
    "    device float *s_tmp [[buffer(1)]],\n"
    "    device const float *k1 [[buffer(2)]],\n"
    "    device const float *k2 [[buffer(3)]],\n"
    "    device const float *k3 [[buffer(4)]],\n"
    "    device const float *k4 [[buffer(5)]],\n"
    "    device const ushort *l_idx [[buffer(6)]],\n"
    "    device const SweLTbl *ltbl [[buffer(7)]],\n"
    "    device GfdState *st [[buffer(8)]],\n"
    "    constant SweP &P [[buffer(9)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    ulong s2 = (ulong)P.n_spec * 2u;\n"
    "    if ((ulong)gid >= s2) return;\n"
    "    uint mode = gid >> 1;\n"
    "    uint l = l_idx[mode];\n"
    "    float eh = ltbl->damp_half[l];\n"
    "    float ef = ltbl->damp_full[l];\n"
    "    float dt = P.dt, hdt = 0.5f * dt, dt6 = dt * (1.0f / 6.0f);\n"
    "    uint bad = 0u;\n"
    "    for (uint f = 0u; f < 3u; f++) {\n"
    "        ulong i = (ulong)f * s2 + gid;\n"
    "        float c0 = s_cur[i];\n"
    "        if (P.stage == 1u) {\n"
    "            s_tmp[i] = eh * (c0 + hdt * k1[i]);\n"
    "        } else if (P.stage == 2u) {\n"
    "            s_tmp[i] = eh * c0 + hdt * k2[i];\n"
    "        } else if (P.stage == 3u) {\n"
    "            s_tmp[i] = ef * c0 + dt * eh * k3[i];\n"
    "        } else {\n"
    "            float v = ef * c0 + dt6 * (ef * k1[i] + 2.0f * eh * (k2[i] + k3[i]) + k4[i]);\n"
    "            if (l == 0u && f < 2u) v = 0.0f;\n"
    "            if (!isfinite(v)) bad = 1u;\n"
    "            s_cur[i] = v;\n"
    "        }\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "kernel void gfd_swe_si_upd(\n"
    "    device float *s_cur [[buffer(0)]],\n"
    "    device float *s_tmp [[buffer(1)]],\n"
    "    device const float *k1 [[buffer(2)]],\n"
    "    device const float *k2 [[buffer(3)]],\n"
    "    device const ushort *l_idx [[buffer(4)]],\n"
    "    device const SweLTbl *ltbl [[buffer(5)]],\n"
    "    device GfdState *st [[buffer(6)]],\n"
    "    constant SweP &P [[buffer(7)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    ulong s2 = (ulong)P.n_spec * 2u;\n"
    "    if ((ulong)gid >= s2) return;\n"
    "    uint l = l_idx[gid >> 1];\n"
    "    float lap = ltbl->lap_l[l];\n"
    "    float inv_h = ltbl->si_inv[l];\n"
    "    float ef = ltbl->damp_full[l];\n"
    "    float dt = P.dt, hdt = 0.5f * dt;\n"
    "    float z0 = s_cur[gid], d0 = s_cur[s2 + gid], p0 = s_cur[2u * s2 + gid];\n"
    "    float nz, nd, np;\n"
    "    if (P.stage == 1u) {\n"
    "        nz = k1[gid]; nd = k1[s2 + gid]; np = k1[2u * s2 + gid];\n"
    "    } else {\n"
    "        nz = 0.5f * (k1[gid] + k2[gid]);\n"
    "        nd = 0.5f * (k1[s2 + gid] + k2[s2 + gid]);\n"
    "        np = 0.5f * (k1[2u * s2 + gid] + k2[2u * s2 + gid]);\n"
    "    }\n"
    "    float rhs_d = d0 + dt * nd + hdt * lap * (2.0f * p0 + dt * np - hdt * P.phi_bar * d0);\n"
    "    float dr = rhs_d * inv_h;\n"
    "    float pr = p0 + dt * np - hdt * P.phi_bar * (d0 + dr);\n"
    "    float zr = z0 + dt * nz;\n"
    "    float z1 = (l == 0u) ? 0.0f : (ef * zr);\n"
    "    float d1 = (l == 0u) ? 0.0f : (ef * dr);\n"
    "    float p1 = ef * pr;\n"
    "    uint bad = (!isfinite(z1) || !isfinite(d1) || !isfinite(p1)) ? 1u : 0u;\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "    device float *dst = (P.stage == 1u) ? s_tmp : s_cur;\n"
    "    dst[gid] = z1; dst[s2 + gid] = d1; dst[2u * s2 + gid] = p1;\n"
    "}\n"
    "\n"
    "kernel void gfd_swe_final_unpack(\n"
    "    device const float *pack3 [[buffer(0)]],\n"
    "    device const float *phys4 [[buffer(1)]],\n"
    "    device float *zeta_out [[buffer(2)]],\n"
    "    device float *div_out [[buffer(3)]],\n"
    "    device float *phi_out [[buffer(4)]],\n"
    "    device float *u_out [[buffer(5)]],\n"
    "    device float *v_out [[buffer(6)]],\n"
    "    device const GlTbl *gl [[buffer(7)]],\n"
    "    device GfdState *st [[buffer(8)]],\n"
    "    constant SweP &P [[buffer(9)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    ulong n_pts = (ulong)P.n_lat * P.n_lon;\n"
    "    if ((ulong)gid >= n_pts) return;\n"
    "    uint bad = 0u;\n"
    "    if (P.want_uv != 2u) {\n"
    "        float z = pack3[gid];\n"
    "        float d = pack3[n_pts + gid];\n"
    "        float ph = pack3[2u * n_pts + gid] + P.phi_bar;\n"
    "        if (!isfinite(z) || !isfinite(d) || !isfinite(ph)) bad = 1u;\n"
    "        zeta_out[gid] = z; div_out[gid] = d; phi_out[gid] = ph;\n"
    "    }\n"
    "    if (P.want_uv != 0u) {\n"
    "        uint lat = gid / P.n_lon;\n"
    "        float inv_c = sqrt(gl->inv_sin2[lat]);\n"
    "        float u = phys4[2u * n_pts + gid] * inv_c;\n"
    "        float v = phys4[3u * n_pts + gid] * inv_c;\n"
    "        if (!isfinite(u) || !isfinite(v)) bad = 1u;\n"
    "        u_out[gid] = u; v_out[gid] = v;\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "kernel void gfd_swe_summary(\n"
    "    device const float *zeta_out [[buffer(0)]],\n"
    "    device const float *phi_out [[buffer(1)]],\n"
    "    device const float *phys4 [[buffer(2)]],\n"
    "    device const GlTbl *gl [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    device float *sum_out [[buffer(5)]],\n"
    "    constant SweP &P [[buffer(6)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red_m[8];\n"
    "    threadgroup float2 red_s[32]; // 4 sums x 8 simdgroups\n"
    "    uint ef = atomic_load_explicit(&st->err_flags, memory_order_relaxed);\n"
    "    if (ef != 0u) {\n"
    "        if (tid == 0u && P.write_sum != 0u) {\n"
    "            sum_out[0] = 0.0f; sum_out[1] = 0.0f; sum_out[2] = 0.0f;\n"
    "            sum_out[3] = err_to_f32(ef);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    ulong n_pts = (ulong)P.n_lat * P.n_lon;\n"
    "    float dphi = GFD_TWO_PI / (float)P.n_lon;\n"
    "    float lmax_u = 0.0f, lmax_p = 0.0f, lmax_z = 0.0f;\n"
    "    for (ulong i = tid; i < n_pts; i += 256u) {\n"
    "        uint lat = (uint)(i / P.n_lon);\n"
    "        float inv_c = sqrt(gl->inv_sin2[lat]);\n"
    "        float ui = fabs(phys4[2u * n_pts + i] * inv_c);\n"
    "        float vi = fabs(phys4[3u * n_pts + i] * inv_c);\n"
    "        lmax_u = max(lmax_u, max(ui, vi));\n"
    "        lmax_p = max(lmax_p, fabs(phi_out[i]));\n"
    "        lmax_z = max(lmax_z, fabs(zeta_out[i]));\n"
    "    }\n"
    "    float gu = simd_max(lmax_u), gp = simd_max(lmax_p), gz = simd_max(lmax_z);\n"
    "    if (sid == 0u) red_m[sg] = gu;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float mu_inf = 0.0f; for (uint i = 0u; i < 8u; i++) mu_inf = max(mu_inf, red_m[i]);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid == 0u) red_m[sg] = max(gp, gz);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float mpz = 0.0f; for (uint i = 0u; i < 8u; i++) mpz = max(mpz, red_m[i]);\n"
    "    float sc_p = (mpz > 0.0f) ? mpz : 1.0f;\n"
    "    float sc_u = (mu_inf > 0.0f) ? mu_inf : 1.0f;\n"
    "\n"
    "    float2 s_mass = float2(0.0f), s_ke = float2(0.0f), s_pe = float2(0.0f), s_ens = float2(0.0f);\n"
    "    float lpk_u = 0.0f;\n"
    "    for (ulong i = tid; i < n_pts; i += 256u) {\n"
    "        uint lat = (uint)(i / P.n_lon);\n"
    "        float wj = gl->w[lat] * dphi;\n"
    "        float inv_c = sqrt(gl->inv_sin2[lat]);\n"
    "        float u = (phys4[2u * n_pts + i] * inv_c) / sc_u;\n"
    "        float v = (phys4[3u * n_pts + i] * inv_c) / sc_u;\n"
    "        float uv2 = fma(u, u, v * v);\n"
    "        lpk_u = max(lpk_u, sqrt(uv2));\n"
    "        float ph = phi_out[i] / sc_p;\n"
    "        float z = zeta_out[i] / sc_p;\n"
    "        s_mass = df_add(s_mass, float2(wj * ph, 0.0f));\n"
    "        s_ke = df_add(s_ke, float2(wj * 0.5f * ph * uv2, 0.0f));\n"
    "        s_pe = df_add(s_pe, float2(wj * 0.5f * ph * ph, 0.0f));\n"
    "        s_ens = df_add(s_ens, float2(wj * 0.5f * z * z, 0.0f));\n"
    "    }\n"
    "    float2 rm = float2(simd_sum(s_mass.x), simd_sum(s_mass.y));\n"
    "    float2 rk = float2(simd_sum(s_ke.x), simd_sum(s_ke.y));\n"
    "    float2 rp = float2(simd_sum(s_pe.x), simd_sum(s_pe.y));\n"
    "    float2 rz = float2(simd_sum(s_ens.x), simd_sum(s_ens.y));\n"
    "    float spk_u = simd_max(lpk_u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid == 0u) {\n"
    "        red_s[sg] = rm;\n"
    "        red_s[8u + sg] = rk;\n"
    "        red_s[16u + sg] = rp;\n"
    "        red_s[24u + sg] = rz;\n"
    "        red_m[sg] = spk_u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 tm = float2(0.0f), tk = float2(0.0f), tp = float2(0.0f), tz = float2(0.0f);\n"
    "        float gpk_u = 0.0f;\n"
    "        for (uint i = 0u; i < 8u; i++) {\n"
    "            tm = df_add(tm, red_s[i]);\n"
    "            tk = df_add(tk, red_s[8u + i]);\n"
    "            tp = df_add(tp, red_s[16u + i]);\n"
    "            tz = df_add(tz, red_s[24u + i]);\n"
    "            gpk_u = max(gpk_u, red_m[i]);\n"
    "        }\n"
    "        st->s0_hi = tm.x; st->s0_lo = tm.y;\n"
    "        st->s1_hi = tk.x; st->s1_lo = tk.y;\n"
    "        st->s2_hi = tp.x; st->s2_lo = tp.y;\n"
    "        st->s3_hi = tz.x; st->s3_lo = tz.y;\n"
    "        st->scale0 = sc_p; st->scale1 = sc_u; st->scale2 = gpk_u;\n"
    "        if (P.write_sum != 0u) {\n"
    "            sum_out[0] = (tm.x + tm.y) * sc_p;\n"
    "            sum_out[1] = (tk.x + tk.y) * sc_p * sc_u * sc_u + (tp.x + tp.y) * sc_p * sc_p;\n"
    "            sum_out[2] = gpk_u * sc_u;\n"
    "            sum_out[3] = isfinite(mu_inf) && isfinite(mpz) ? 0.0f : 1.0f;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 3: 3D Semi-Lagrangian Tricubic Advection Kernels\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "static inline bool sl_axis(float x, uint n, uint bc, thread int4 &idx, thread float &t) {\n"
    "    if (!isfinite(x)) return false;\n"
    "    float nf = (float)n;\n"
    "    if (bc == 0u) {\n"
    "        float r = x - floor(x / nf) * nf;\n"
    "        if (!isfinite(r)) return false;\n"
    "        if (r < 0.0f) r += nf;\n"
    "        if (r >= nf) r = 0.0f;\n"
    "        int i0 = clamp((int)floor(r), 0, (int)n - 1);\n"
    "        t = r - (float)i0;\n"
    "        int im1 = (i0 == 0) ? ((int)n - 1) : (i0 - 1);\n"
    "        int ip1 = (i0 + 1 == (int)n) ? 0 : (i0 + 1);\n"
    "        int ip2 = (ip1 + 1 == (int)n) ? 0 : (ip1 + 1);\n"
    "        idx = int4(im1, i0, ip1, ip2);\n"
    "        return true;\n"
    "    }\n"
    "    float r = clamp(x, 0.0f, nf - 1.0f);\n"
    "    int i0 = clamp((int)floor(r), 0, (int)n - 2);\n"
    "    t = r - (float)i0;\n"
    "    idx = int4(max(i0 - 1, 0), i0, i0 + 1, min(i0 + 2, (int)n - 1));\n"
    "    return true;\n"
    "}\n"
    "\n"
    "static inline float4 cr_w(float t) {\n"
    "    float t2 = t * t, t3 = t2 * t;\n"
    "    return float4(-0.5f * t + t2 - 0.5f * t3,\n"
    "                  1.0f - 2.5f * t2 + 1.5f * t3,\n"
    "                  0.5f * t + 2.0f * t2 - 1.5f * t3,\n"
    "                  -0.5f * t2 + 0.5f * t3);\n"
    "}\n"
    "\n"
    "static inline bool sl_trilerp(device const float *u, device const float *v,\n"
    "                              device const float *w, constant SemiLagP &P,\n"
    "                              float3 pos, thread float3 &vel) {\n"
    "    int4 ix, iy, iz;\n"
    "    float tx, ty, tz;\n"
    "    if (!sl_axis(pos.x, P.nx, P.bc_x, ix, tx) ||\n"
    "        !sl_axis(pos.y, P.ny, P.bc_y, iy, ty) ||\n"
    "        !sl_axis(pos.z, P.nz, P.bc_z, iz, tz)) return false;\n"
    "    float ox = 1.0f - tx, oy = 1.0f - ty, oz = 1.0f - tz;\n"
    "    ulong yx = (ulong)P.ny * P.nx;\n"
    "    ulong z0 = (ulong)iz.y * yx, z1 = (ulong)iz.z * yx;\n"
    "    ulong y0 = (ulong)iy.y * P.nx, y1 = (ulong)iy.z * P.nx;\n"
    "    ulong x0 = (ulong)ix.y, x1 = (ulong)ix.z;\n"
    "    float w000 = oz*oy*ox, w001 = oz*oy*tx, w010 = oz*ty*ox, w011 = oz*ty*tx;\n"
    "    float w100 = tz*oy*ox, w101 = tz*oy*tx, w110 = tz*ty*ox, w111 = tz*ty*tx;\n"
    "    ulong o000 = z0+y0+x0, o001 = z0+y0+x1, o010 = z0+y1+x0, o011 = z0+y1+x1;\n"
    "    ulong o100 = z1+y0+x0, o101 = z1+y0+x1, o110 = z1+y1+x0, o111 = z1+y1+x1;\n"
    "    float uu = w000*u[o000]+w001*u[o001]+w010*u[o010]+w011*u[o011]+\n"
    "               w100*u[o100]+w101*u[o101]+w110*u[o110]+w111*u[o111];\n"
    "    float vv = w000*v[o000]+w001*v[o001]+w010*v[o010]+w011*v[o011]+\n"
    "               w100*v[o100]+w101*v[o101]+w110*v[o110]+w111*v[o111];\n"
    "    float ww = w000*w[o000]+w001*w[o001]+w010*w[o010]+w011*w[o011]+\n"
    "               w100*w[o100]+w101*w[o101]+w110*w[o110]+w111*w[o111];\n"
    "    if (!isfinite(uu) || !isfinite(vv) || !isfinite(ww)) return false;\n"
    "    vel = float3(uu, vv, ww);\n"
    "    return true;\n"
    "}\n"
    "\n"
    "kernel void gfd_semilag_validate(\n"
    "    device const float *q [[buffer(0)]],\n"
    "    device const float *u [[buffer(1)]],\n"
    "    device const float *v [[buffer(2)]],\n"
    "    device const float *w [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    constant SemiLagP &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong yx = (ulong)P.ny * P.nx;\n"
    "    ulong n = (ulong)P.z_cnt * yx;\n"
    "    if ((ulong)gid >= n) return;\n"
    "    ulong idx = (ulong)P.z_start * yx + gid;\n"
    "    uint bad = (!isfinite(q[idx]) || !isfinite(u[idx]) ||\n"
    "                !isfinite(v[idx]) || !isfinite(w[idx])) ? 1u : 0u;\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "kernel void gfd_semilag_step(\n"
    "    device const float *q_cur [[buffer(0)]],\n"
    "    device const float *u [[buffer(1)]],\n"
    "    device const float *v [[buffer(2)]],\n"
    "    device const float *w [[buffer(3)]],\n"
    "    device float *q_nxt [[buffer(4)]],\n"
    "    device GfdState *st [[buffer(5)]],\n"
    "    constant SemiLagP &P [[buffer(6)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    if (gid.x >= P.nx || gid.y >= P.ny || gid.z >= P.z_cnt) return;\n"
    "    uint k = P.z_start + gid.z, j = gid.y, i = gid.x;\n"
    "    ulong yx = (ulong)P.ny * P.nx;\n"
    "    ulong off = (ulong)k * yx + (ulong)j * P.nx + i;\n"
    "    float3 inv_h = float3(P.inv_dx, P.inv_dy, P.inv_dz);\n"
    "    float3 xa = float3((float)i, (float)j, (float)k);\n"
    "    float3 vel = float3(u[off], v[off], w[off]);\n"
    "    float hdt = 0.5f * P.dt;\n"
    "    float3 xm = xa - (hdt * inv_h) * vel;\n"
    "    if (!sl_trilerp(u, v, w, P, xm, vel)) { flag_err(st, 1u); return; }\n"
    "    xm = xa - (hdt * inv_h) * vel;\n"
    "    if (!sl_trilerp(u, v, w, P, xm, vel)) { flag_err(st, 1u); return; }\n"
    "    float3 xd = xa - (P.dt * inv_h) * vel;\n"
    "\n"
    "    int4 ix, iy, iz;\n"
    "    float tx, ty, tz;\n"
    "    if (!sl_axis(xd.x, P.nx, P.bc_x, ix, tx) ||\n"
    "        !sl_axis(xd.y, P.ny, P.bc_y, iy, ty) ||\n"
    "        !sl_axis(xd.z, P.nz, P.bc_z, iz, tz)) {\n"
    "        flag_err(st, 1u); return;\n"
    "    }\n"
    "    float4 wx = cr_w(tx), wy = cr_w(ty), wz = cr_w(tz);\n"
    "    int iz_a[4] = {iz.x, iz.y, iz.z, iz.w};\n"
    "    int iy_a[4] = {iy.x, iy.y, iy.z, iy.w};\n"
    "    float wy_a[4] = {wy.x, wy.y, wy.z, wy.w};\n"
    "    float wz_a[4] = {wz.x, wz.y, wz.z, wz.w};\n"
    "    bool qm = ((P.flags & 1u) != 0u);\n"
    "    float val_z = 0.0f;\n"
    "    float cmin = FLT_MAX, cmax = -FLT_MAX;\n"
    "    uint bad = 0u;\n"
    "    for (int dz = 0; dz < 4; dz++) {\n"
    "        ulong zo = (ulong)iz_a[dz] * yx;\n"
    "        float val_y = 0.0f;\n"
    "        for (int dy = 0; dy < 4; dy++) {\n"
    "            device const float *qr = q_cur + zo + (ulong)iy_a[dy] * P.nx;\n"
    "            float q0 = qr[ix.x], q1 = qr[ix.y], q2 = qr[ix.z], q3 = qr[ix.w];\n"
    "            float vx = dot(wx, float4(q0, q1, q2, q3));\n"
    "            val_y = fma(wy_a[dy], vx, val_y);\n"
    "            if (qm && (dz == 1 || dz == 2) && (dy == 1 || dy == 2)) {\n"
    "                if (!isfinite(q1) || !isfinite(q2)) bad = 1u;\n"
    "                cmin = min(cmin, min(q1, q2));\n"
    "                cmax = max(cmax, max(q1, q2));\n"
    "            }\n"
    "        }\n"
    "        val_z = fma(wz_a[dz], val_y, val_z);\n"
    "    }\n"
    "    if (!isfinite(val_z)) bad = 1u;\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "    if (bad == 0u) {\n"
    "        if (qm) val_z = clamp(val_z, cmin, cmax);\n"
    "        q_nxt[off] = val_z;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void gfd_semilag_summary(\n"
    "    device const float *q_out [[buffer(0)]],\n"
    "    device GfdState *st [[buffer(1)]],\n"
    "    device float *sum_out [[buffer(2)]],\n"
    "    constant SemiLagP &P [[buffer(3)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red_mn[8], red_mx[8];\n"
    "    threadgroup float2 red_s[16];\n"
    "    uint ef = atomic_load_explicit(&st->err_flags, memory_order_relaxed);\n"
    "    if (ef != 0u) {\n"
    "        if (tid == 0u && P.write_sum != 0u) {\n"
    "            sum_out[0] = 0.0f; sum_out[1] = 0.0f; sum_out[2] = 0.0f;\n"
    "            sum_out[3] = err_to_f32(ef);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    ulong yx = (ulong)P.ny * P.nx;\n"
    "    ulong base = (ulong)P.z_start * yx;\n"
    "    ulong n = (ulong)P.z_cnt * yx;\n"
    "    float lmn = FLT_MAX, lmx = -FLT_MAX;\n"
    "    for (ulong i = tid; i < n; i += 256u) {\n"
    "        float v = q_out[base + i];\n"
    "        lmn = min(lmn, v); lmx = max(lmx, v);\n"
    "    }\n"
    "    float smn = simd_min(lmn), smx = simd_max(lmx);\n"
    "    if (sid == 0u) { red_mn[sg] = smn; red_mx[sg] = smx; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float gmn = FLT_MAX, gmx = -FLT_MAX;\n"
    "    for (uint i = 0u; i < 8u; i++) { gmn = min(gmn, red_mn[i]); gmx = max(gmx, red_mx[i]); }\n"
    "    float amx = max(fabs(gmn), fabs(gmx));\n"
    "    float sc = (amx > 0.0f) ? amx : 1.0f;\n"
    "\n"
    "    float2 s_sum = float2(0.0f), s_sq = float2(0.0f);\n"
    "    for (ulong i = tid; i < n; i += 256u) {\n"
    "        float v = q_out[base + i] / sc;\n"
    "        s_sum = df_add(s_sum, float2(v, 0.0f));\n"
    "        s_sq = df_add(s_sq, float2(v * v, 0.0f));\n"
    "    }\n"
    "    float2 rs = float2(simd_sum(s_sum.x), simd_sum(s_sum.y));\n"
    "    float2 rq = float2(simd_sum(s_sq.x), simd_sum(s_sq.y));\n"
    "    if (sid == 0u) {\n"
    "        red_s[sg] = rs;\n"
    "        red_s[8u + sg] = rq;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 ts = float2(0.0f), tq = float2(0.0f);\n"
    "        for (uint i = 0u; i < 8u; i++) {\n"
    "            ts = df_add(ts, red_s[i]);\n"
    "            tq = df_add(tq, red_s[8u + i]);\n"
    "        }\n"
    "        st->s0_hi = gmn; st->s0_lo = gmx;\n"
    "        st->s1_hi = ts.x; st->s1_lo = ts.y;\n"
    "        st->s2_hi = tq.x; st->s2_lo = tq.y;\n"
    "        st->scale0 = sc;\n"
    "        if (P.write_sum != 0u) {\n"
    "            sum_out[0] = gmn;\n"
    "            sum_out[1] = gmx;\n"
    "            sum_out[2] = sqrt(max(tq.x + tq.y, 0.0f)) * sc;\n"
    "            sum_out[3] = isfinite(amx) ? 0.0f : 1.0f;\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char *const kGfdMslPart3 =
    "// -----------------------------------------------------------------------\n"
    "// Pillar 4: 3D Hydrostatic Baroclinic Primitive-Equation Kernels (C-Grid)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void gfd_baro_validate(\n"
    "    device const float *u [[buffer(0)]],\n"
    "    device const float *v [[buffer(1)]],\n"
    "    device const float *t [[buffer(2)]],\n"
    "    device const float *eta [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    constant BaroP &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong n2 = (ulong)P.ny * P.nx;\n"
    "    ulong n3 = (ulong)P.nz * n2;\n"
    "    uint bad = 0u;\n"
    "    if ((ulong)gid < n3) {\n"
    "        if (!isfinite(u[gid]) || !isfinite(v[gid]) || !isfinite(t[gid])) bad = 1u;\n"
    "    }\n"
    "    if ((ulong)gid < n2) {\n"
    "        if (!isfinite(eta[gid])) bad = 1u;\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Pass 1: Upward continuity -> w + forward-backward eta_nxt, downward hydrostatic phi\n"
    "kernel void gfd_baro_hydro(\n"
    "    device const float *u [[buffer(0)]],\n"
    "    device const float *v [[buffer(1)]],\n"
    "    device const float *t [[buffer(2)]],\n"
    "    device const float *eta_cur [[buffer(3)]],\n"
    "    device float *eta_nxt [[buffer(4)]],\n"
    "    device float *phi [[buffer(5)]],\n"
    "    device float *w [[buffer(6)]],\n"
    "    device GfdState *st [[buffer(7)]],\n"
    "    constant BaroP &P [[buffer(8)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    if (gid.x >= P.nx || gid.y >= P.y_cnt) return;\n"
    "    uint i = gid.x, j = P.y_start + gid.y;\n"
    "    uint im = (i == 0u) ? (P.nx - 1u) : (i - 1u);\n"
    "    uint jm = (j == 0u) ? (P.ny - 1u) : (j - 1u);\n"
    "    ulong yx = (ulong)P.ny * P.nx;\n"
    "    ulong row = (ulong)j * P.nx, row_m = (ulong)jm * P.nx;\n"
    "\n"
    "    float w_up = 0.0f;\n"
    "    for (int kk = (int)P.nz - 1; kk >= 0; kk--) {\n"
    "        ulong zo = (ulong)kk * yx;\n"
    "        w[zo + row + i] = w_up;\n"
    "        float div_h = (u[zo + row + i] - u[zo + row + im]) * P.inv_dx +\n"
    "                      (v[zo + row + i] - v[zo + row_m + i]) * P.inv_dy;\n"
    "        w_up = fma(-P.dz, div_h, w_up);\n"
    "    }\n"
    "    float en = fma(P.dt, w_up, eta_cur[row + i]);\n"
    "    uint bad = isfinite(en) ? 0u : 1u;\n"
    "    eta_nxt[row + i] = en;\n"
    "\n"
    "    float hgad = 0.5f * P.gravity * P.alpha_t * P.dz;\n"
    "    float t_prev = t[row + i];\n"
    "    float p_cur = fma(-hgad, t_prev, P.gravity * en);\n"
    "    if (!isfinite(p_cur)) bad = 1u;\n"
    "    phi[row + i] = p_cur;\n"
    "    for (uint k = 1u; k < P.nz; k++) {\n"
    "        ulong zo = (ulong)k * yx;\n"
    "        float tk = t[zo + row + i];\n"
    "        p_cur = fma(-hgad, t_prev + tk, p_cur);\n"
    "        if (!isfinite(p_cur)) bad = 1u;\n"
    "        phi[zo + row + i] = p_cur;\n"
    "        t_prev = tk;\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Pass 2: Fused C-grid advection + Coriolis + PGF + horizontal diff + vertical Thomas\n"
    "kernel void gfd_baro_adv_thomas(\n"
    "    device const float *u [[buffer(0)]],\n"
    "    device const float *v [[buffer(1)]],\n"
    "    device const float *t [[buffer(2)]],\n"
    "    device const float *phi [[buffer(3)]],\n"
    "    device const float *w [[buffer(4)]],\n"
    "    device float *u_nxt [[buffer(5)]],\n"
    "    device float *v_nxt [[buffer(6)]],\n"
    "    device float *t_nxt [[buffer(7)]],\n"
    "    device const BaroThTbl *th [[buffer(8)]],\n"
    "    device GfdState *st [[buffer(9)]],\n"
    "    constant BaroP &P [[buffer(10)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err_flags, memory_order_relaxed) != 0u) return;\n"
    "    if (gid.x >= P.nx || gid.y >= P.y_cnt) return;\n"
    "    uint i = gid.x, j = P.y_start + gid.y;\n"
    "    uint im = (i == 0u) ? (P.nx - 1u) : (i - 1u);\n"
    "    uint ip = (i + 1u == P.nx) ? 0u : (i + 1u);\n"
    "    uint jm = (j == 0u) ? (P.ny - 1u) : (j - 1u);\n"
    "    uint jp = (j + 1u == P.ny) ? 0u : (j + 1u);\n"
    "    ulong yx = (ulong)P.ny * P.nx;\n"
    "    ulong rj = (ulong)j * P.nx, rjm = (ulong)jm * P.nx, rjp = (ulong)jp * P.nx;\n"
    "\n"
    "    float inv_dx2 = P.inv_dx * P.inv_dx, inv_dy2 = P.inv_dy * P.inv_dy;\n"
    "    float y_mid = 0.5f * (float)(P.ny - 1u);\n"
    "    float f_u = P.f0 + P.beta * ((float)j - y_mid) * P.dy;\n"
    "    float f_v = P.f0 + P.beta * ((float)j + 0.5f - y_mid) * P.dy;\n"
    "    bool linear = ((P.flags & 1u) != 0u);\n"
    "    bool do_tu = (P.do_th_u != 0u);\n"
    "    bool do_tt = (P.do_th_t != 0u);\n"
    "\n"
    "    float yu = 0.0f, yv = 0.0f, yt = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    for (uint k = 0u; k < P.nz; k++) {\n"
    "        ulong zk = (ulong)k * yx;\n"
    "        float uc = u[zk + rj + i], ul = u[zk + rj + im], ur = u[zk + rj + ip];\n"
    "        float ud = u[zk + rjm + i], uu = u[zk + rjp + i];\n"
    "        float vc = v[zk + rj + i], vl = v[zk + rj + im], vr = v[zk + rj + ip];\n"
    "        float vd = v[zk + rjm + i], vu = v[zk + rjp + i];\n"
    "        float tc = t[zk + rj + i], tl = t[zk + rj + im], tr = t[zk + rj + ip];\n"
    "        float td = t[zk + rjm + i], tu = t[zk + rjp + i];\n"
    "        float pc = phi[zk + rj + i], pr = phi[zk + rj + ip], pu = phi[zk + rjp + i];\n"
    "\n"
    "        float v_at_u = 0.25f * vd + 0.25f * v[zk + rjm + ip] + 0.25f * vc + 0.25f * vr;\n"
    "        float u_at_v = 0.25f * ul + 0.25f * uc + 0.25f * u[zk + rjp + im] + 0.25f * uu;\n"
    "        float du = f_u * v_at_u - (pr - pc) * P.inv_dx;\n"
    "        float dv = -f_v * u_at_v - (pu - pc) * P.inv_dy;\n"
    "        if (P.nu_h > 0.0f) {\n"
    "            du += P.nu_h * (((ur - uc) + (ul - uc)) * inv_dx2 + ((uu - uc) + (ud - uc)) * inv_dy2);\n"
    "            dv += P.nu_h * (((vr - vc) + (vl - vc)) * inv_dx2 + ((vu - vc) + (vd - vc)) * inv_dy2);\n"
    "        }\n"
    "        if (!linear) {\n"
    "            du -= uc * (ur - ul) * (0.5f * P.inv_dx) + v_at_u * (uu - ud) * (0.5f * P.inv_dy);\n"
    "            dv -= u_at_v * (vr - vl) * (0.5f * P.inv_dx) + vc * (vu - vd) * (0.5f * P.inv_dy);\n"
    "        }\n"
    "        float fx_r = -P.nu_h * (tr - tc) * P.inv_dx;\n"
    "        float fx_l = -P.nu_h * (tc - tl) * P.inv_dx;\n"
    "        float fy_u = -P.nu_h * (tu - tc) * P.inv_dy;\n"
    "        float fy_d = -P.nu_h * (tc - td) * P.inv_dy;\n"
    "        float fz_top = 0.0f, fz_bot = 0.0f;\n"
    "        if (!linear) {\n"
    "            fx_r += uc * 0.5f * (tc + tr);\n"
    "            fx_l += ul * 0.5f * (tl + tc);\n"
    "            fy_u += vc * 0.5f * (tc + tu);\n"
    "            fy_d += vd * 0.5f * (td + tc);\n"
    "            if (k > 0u) {\n"
    "                ulong zkm = (ulong)(k - 1u) * yx;\n"
    "                fz_top = w[zkm + rj + i] * 0.5f * (t[zkm + rj + i] + tc);\n"
    "            }\n"
    "            if (k + 1u < P.nz) {\n"
    "                ulong zkp = (ulong)(k + 1u) * yx;\n"
    "                fz_bot = w[zk + rj + i] * 0.5f * (tc + t[zkp + rj + i]);\n"
    "            }\n"
    "        }\n"
    "        float dt_rhs = -(fx_r - fx_l) * P.inv_dx - (fy_u - fy_d) * P.inv_dy +\n"
    "                       (fz_bot - fz_top) * P.inv_dz;\n"
    "        float u_e = fma(P.dt, du, uc);\n"
    "        float v_e = fma(P.dt, dv, vc);\n"
    "        float t_e = fma(P.dt, dt_rhs, tc);\n"
    "        if (do_tu) {\n"
    "            yu = (u_e + P.r_u * yu) * th->inv_du[k];\n"
    "            yv = (v_e + P.r_u * yv) * th->inv_du[k];\n"
    "            u_e = yu; v_e = yv;\n"
    "        }\n"
    "        if (do_tt) {\n"
    "            yt = (t_e + P.r_t * yt) * th->inv_dt[k];\n"
    "            t_e = yt;\n"
    "        }\n"
    "        if (!isfinite(u_e) || !isfinite(v_e) || !isfinite(t_e)) bad = 1u;\n"
    "        u_nxt[zk + rj + i] = u_e;\n"
    "        v_nxt[zk + rj + i] = v_e;\n"
    "        t_nxt[zk + rj + i] = t_e;\n"
    "    }\n"
    "    // In-place upward Thomas back-substitution while column stays in L1/L2\n"
    "    if (do_tu || do_tt) {\n"
    "        float un_p = u_nxt[(ulong)(P.nz - 1u) * yx + rj + i];\n"
    "        float vn_p = v_nxt[(ulong)(P.nz - 1u) * yx + rj + i];\n"
    "        float tn_p = t_nxt[(ulong)(P.nz - 1u) * yx + rj + i];\n"
    "        for (int kk = (int)P.nz - 2; kk >= 0; kk--) {\n"
    "            ulong idx = (ulong)kk * yx + rj + i;\n"
    "            if (do_tu) {\n"
    "                float cu = th->c_up_u[kk];\n"
    "                un_p = fma(cu, un_p, u_nxt[idx]);\n"
    "                vn_p = fma(cu, vn_p, v_nxt[idx]);\n"
    "                if (!isfinite(un_p) || !isfinite(vn_p)) bad = 1u;\n"
    "                u_nxt[idx] = un_p; v_nxt[idx] = vn_p;\n"
    "            }\n"
    "            if (do_tt) {\n"
    "                float ct = th->c_up_t[kk];\n"
    "                tn_p = fma(ct, tn_p, t_nxt[idx]);\n"
    "                if (!isfinite(tn_p)) bad = 1u;\n"
    "                t_nxt[idx] = tn_p;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (simd_any(bad != 0u)) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "kernel void gfd_baro_summary(\n"
    "    device const float *u_out [[buffer(0)]],\n"
    "    device const float *v_out [[buffer(1)]],\n"
    "    device const float *t_out [[buffer(2)]],\n"
    "    device const float *eta_out [[buffer(3)]],\n"
    "    device GfdState *st [[buffer(4)]],\n"
    "    device float *sum_out [[buffer(5)]],\n"
    "    constant BaroP &P [[buffer(6)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red_m[16];\n"
    "    threadgroup float2 red_s[16];\n"
    "    uint ef = atomic_load_explicit(&st->err_flags, memory_order_relaxed);\n"
    "    if (ef != 0u) {\n"
    "        if (tid == 0u && P.write_sum != 0u) {\n"
    "            sum_out[0] = 0.0f; sum_out[1] = 0.0f; sum_out[2] = 0.0f;\n"
    "            sum_out[3] = err_to_f32(ef);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    ulong yx = (ulong)P.ny * P.nx;\n"
    "    ulong n2 = (ulong)P.y_cnt * P.nx;\n"
    "    ulong n3 = (ulong)P.nz * n2;\n"
    "    float l_mu = 0.0f, l_mt = 0.0f, l_me = 0.0f;\n"
    "    for (ulong idx = tid; idx < n3; idx += 256u) {\n"
    "        uint k = (uint)(idx / n2);\n"
    "        uint rem = (uint)(idx - (ulong)k * n2);\n"
    "        uint j = P.y_start + rem / P.nx;\n"
    "        uint i = rem % P.nx;\n"
    "        ulong p = (ulong)k * yx + (ulong)j * P.nx + i;\n"
    "        l_mu = max(l_mu, max(fabs(u_out[p]), fabs(v_out[p])));\n"
    "        l_mt = max(l_mt, fabs(t_out[p]));\n"
    "    }\n"
    "    for (ulong idx = tid; idx < n2; idx += 256u) {\n"
    "        uint j = P.y_start + (uint)(idx / P.nx);\n"
    "        uint i = (uint)(idx % P.nx);\n"
    "        l_me = max(l_me, fabs(eta_out[(ulong)j * P.nx + i]));\n"
    "    }\n"
    "    float smu = simd_max(l_mu), smt = simd_max(l_mt), sme = simd_max(l_me);\n"
    "    if (sid == 0u) { red_m[sg] = smu; red_m[8u + sg] = sme; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float g_mu = 0.0f, g_me = 0.0f;\n"
    "    for (uint i = 0u; i < 8u; i++) { g_mu = max(g_mu, red_m[i]); g_me = max(g_me, red_m[8u + i]); }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid == 0u) red_m[sg] = smt;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float g_mt = 0.0f; for (uint i = 0u; i < 8u; i++) g_mt = max(g_mt, red_m[i]);\n"
    "\n"
    "    float sc_u = (g_mu > 0.0f) ? g_mu : 1.0f;\n"
    "    float sc_t = (g_mt > 0.0f) ? g_mt : 1.0f;\n"
    "\n"
    "    float2 s_ke = float2(0.0f), s_ts = float2(0.0f);\n"
    "    float l_pku = 0.0f;\n"
    "    for (ulong idx = tid; idx < n3; idx += 256u) {\n"
    "        uint k = (uint)(idx / n2);\n"
    "        uint rem = (uint)(idx - (ulong)k * n2);\n"
    "        uint j = P.y_start + rem / P.nx;\n"
    "        uint i = rem % P.nx;\n"
    "        ulong p = (ulong)k * yx + (ulong)j * P.nx + i;\n"
    "        float uu = u_out[p] / sc_u, vv = v_out[p] / sc_u;\n"
    "        float uv2 = fma(uu, uu, vv * vv);\n"
    "        l_pku = max(l_pku, sqrt(uv2));\n"
    "        s_ke = df_add(s_ke, float2(0.5f * uv2, 0.0f));\n"
    "        s_ts = df_add(s_ts, float2(t_out[p] / sc_t, 0.0f));\n"
    "    }\n"
    "    float2 rke = float2(simd_sum(s_ke.x), simd_sum(s_ke.y));\n"
    "    float2 rts = float2(simd_sum(s_ts.x), simd_sum(s_ts.y));\n"
    "    float spku = simd_max(l_pku);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid == 0u) { red_s[sg] = rke; red_s[8u + sg] = rts; red_m[sg] = spku; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 tke = float2(0.0f), tts = float2(0.0f);\n"
    "        float g_pku = 0.0f;\n"
    "        for (uint i = 0u; i < 8u; i++) {\n"
    "            tke = df_add(tke, red_s[i]);\n"
    "            tts = df_add(tts, red_s[8u + i]);\n"
    "            g_pku = max(g_pku, red_m[i]);\n"
    "        }\n"
    "        st->s0_hi = tke.x; st->s0_lo = tke.y;\n"
    "        st->s1_hi = tts.x; st->s1_lo = tts.y;\n"
    "        st->s2_hi = g_pku; st->s2_lo = g_me;\n"
    "        st->scale0 = sc_u; st->scale1 = sc_t;\n"
    "        if (P.write_sum != 0u) {\n"
    "            sum_out[0] = (tke.x + tke.y) * (sc_u * P.dx) * (sc_u * P.dy) * P.dz;\n"
    "            sum_out[1] = (tts.x + tts.y) * sc_t;\n"
    "            sum_out[2] = g_pku * sc_u;\n"
    "            sum_out[3] = (isfinite(g_mu) && isfinite(g_mt) && isfinite(g_me)) ? 0.0f : 1.0f;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 5: MMA + Householder tred2/tql2 TG-SRAM LETKF (K <= 32 & K <= 64)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "static inline float gaspari_cohn_dev(float r) {\n"
    "    float a = fabs(r);\n"
    "    if (a >= 2.0f) return 0.0f;\n"
    "    float a2 = a * a, a3 = a2 * a, a4 = a2 * a2, a5 = a4 * a;\n"
    "    float v;\n"
    "    if (a <= 1.0f) {\n"
    "        v = 1.0f - (5.0f / 3.0f) * a2 + 0.625f * a3 + 0.5f * a4 - 0.25f * a5;\n"
    "    } else {\n"
    "        v = 4.0f - 5.0f * a + (5.0f / 3.0f) * a2 + 0.625f * a3 - 0.5f * a4 +\n"
    "            (1.0f / 12.0f) * a5 - (2.0f / 3.0f) / a;\n"
    "    }\n"
    "    return max(v, 0.0f);\n"
    "}\n"
    "\n"
    "// K <= 32: 4 simdgroups (128 threads) per column, 8,192 B TG SRAM (4 TGs/core!).\n"
    "// Hardware simdgroup_float8x8 MMA for A & Wa + parallel Householder tred2/tql2.\n"
    "kernel void gfd_letkf_k32(\n"
    "    device const float *xb_in [[buffer(0)]],\n"
    "    device const float *yb_in [[buffer(1)]],\n"
    "    device const float *y_obs [[buffer(2)]],\n"
    "    device const float *r_var [[buffer(3)]],\n"
    "    device const float *obs_dist [[buffer(4)]],\n"
    "    device float *xa_out [[buffer(5)]],\n"
    "    device float *xa_mean_out [[buffer(6)]],\n"
    "    device float *col_vars [[buffer(7)]],\n"
    "    device GfdState *st [[buffer(8)]],\n"
    "    constant LetkfP &P [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (tgid >= P.g_cnt) return;\n"
    "    uint g = P.g_start + tgid;\n"
    "    uint K = P.k_ens, S = P.n_state, O = P.n_obs;\n"
    "\n"
    "    device const float *xb_g = xb_in + (ulong)g * S * K;\n"
    "    device const float *yb_g = yb_in + (ulong)g * O * K;\n"
    "    device const float *yo_g = y_obs + (ulong)g * O;\n"
    "    device const float *rv_g = r_var + (ulong)g * O;\n"
    "    device const float *od_g = obs_dist + (ulong)g * O;\n"
    "\n"
    "    threadgroup float S0[1024];\n"
    "    threadgroup float S1[1024];\n"
    "\n"
    "    // Strict NONFINITE > RANGE validation across all 128 threads.\n"
    "    uint eb = 0u;\n"
    "    for (uint idx = tid; idx < S * K; idx += 128u) {\n"
    "        if (!isfinite(xb_g[idx])) eb |= 1u;\n"
    "    }\n"
    "    for (uint o = tid; o < O; o += 128u) {\n"
    "        float yo = yo_g[o], rv = rv_g[o];\n"
    "        if (!isfinite(yo) || !isfinite(rv)) eb |= 1u;\n"
    "        else if (rv <= 0.0f) eb |= 2u;\n"
    "        if (P.has_dist != 0u) {\n"
    "            float dd = od_g[o];\n"
    "            if (!isfinite(dd)) eb |= 1u;\n"
    "            else if (dd < 0.0f) eb |= 2u;\n"
    "        }\n"
    "    }\n"
    "    for (uint idx = tid; idx < O * K; idx += 128u) {\n"
    "        if (!isfinite(yb_g[idx])) eb |= 1u;\n"
    "    }\n"
    "    uint s_eb = simd_or(eb);\n"
    "    if (sid == 0u) S0[sg] = (float)s_eb;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint col_ef = (uint)S0[0] | (uint)S0[1] | (uint)S0[2] | (uint)S0[3];\n"
    "    if (col_ef != 0u) {\n"
    "        if (tid == 0u) flag_err(st, col_ef);\n"
    "        return;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 1: A = diag_reg*I + Yp^T * R^{-1} * Yp via 4-sg simdgroup_float8x8 MMA\n"
    "    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    float my_c = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    uint r0 = sg * 8u;\n"
    "\n"
    "    for (uint o0 = 0u; o0 < O; o0 += 16u) {\n"
    "        for (uint q = 0u; q < 4u; q++) {\n"
    "            uint lo = sg * 4u + q;\n"
    "            uint o = o0 + lo;\n"
    "            float yp = 0.0f, wyp = 0.0f;\n"
    "            if (o < O) {\n"
    "                float rho = (P.has_dist != 0u) ? gaspari_cohn_dev(od_g[o] * P.inv_loc) : 1.0f;\n"
    "                if (rho != 0.0f) {\n"
    "                    float r_inv = rho / rv_g[o];\n"
    "                    if (!isfinite(r_inv)) bad = 1u;\n"
    "                    else {\n"
    "                        float yv = (sid < K) ? yb_g[(ulong)o * K + sid] : 0.0f;\n"
    "                        float ym = simd_sum(yv) * P.inv_K;\n"
    "                        if (sid < K) {\n"
    "                            yp = yv - ym;\n"
    "                            wyp = r_inv * yp;\n"
    "                            my_c = fma(yp, (yo_g[o] - ym) * r_inv, my_c);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            S1[lo * 32u + sid] = yp;\n"
    "            S1[512u + lo * 32u + sid] = wyp;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_float8x8 m_ypt, mw;\n"
    "            simdgroup_load(m_ypt, S1 + kk * 32u + r0, 32u, ulong2(0, 0), true);\n"
    "            simdgroup_load(mw, S1 + 512u + kk * 32u + 0u, 32u);\n"
    "            simdgroup_multiply_accumulate(acc0, m_ypt, mw, acc0);\n"
    "            simdgroup_load(mw, S1 + 512u + kk * 32u + 8u, 32u);\n"
    "            simdgroup_multiply_accumulate(acc1, m_ypt, mw, acc1);\n"
    "            simdgroup_load(mw, S1 + 512u + kk * 32u + 16u, 32u);\n"
    "            simdgroup_multiply_accumulate(acc2, m_ypt, mw, acc2);\n"
    "            simdgroup_load(mw, S1 + 512u + kk * 32u + 24u, 32u);\n"
    "            simdgroup_multiply_accumulate(acc3, m_ypt, mw, acc3);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    simdgroup_store(acc0, S0 + r0 * 32u + 0u, 32u);\n"
    "    simdgroup_store(acc1, S0 + r0 * 32u + 8u, 32u);\n"
    "    simdgroup_store(acc2, S0 + r0 * 32u + 16u, 32u);\n"
    "    simdgroup_store(acc3, S0 + r0 * 32u + 24u, 32u);\n"
    "    S1[sg * 32u + sid] = my_c;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Add diag_reg, reduce c_inn -> S1[512..543], check finiteness & max_abs\n"
    "    if (tid < K) {\n"
    "        S0[tid * 32u + tid] += P.diag_reg;\n"
    "        float ci = S1[tid] + S1[32u + tid] + S1[64u + tid] + S1[96u + tid];\n"
    "        S1[512u + tid] = ci;\n"
    "        if (!isfinite(ci)) bad = 1u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float l_sc = 0.0f;\n"
    "    for (uint idx = tid; idx < K * K; idx += 128u) {\n"
    "        uint r = idx / K, c = idx - r * K;\n"
    "        float v = S0[r * 32u + c];\n"
    "        if (!isfinite(v)) bad = 1u;\n"
    "        l_sc = max(l_sc, fabs(v));\n"
    "    }\n"
    "    uint s_bad = simd_or(bad);\n"
    "    float s_sc = simd_max(l_sc);\n"
    "    if (sid == 0u) { S1[672u + sg] = (float)s_bad; S1[676u + sg] = s_sc; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (((uint)S1[672] | (uint)S1[673] | (uint)S1[674] | (uint)S1[675]) != 0u) {\n"
    "        if (tid == 0u) flag_err(st, 1u);\n"
    "        return;\n"
    "    }\n"
    "    float scale = max(max(S1[676], S1[677]), max(S1[678], S1[679]));\n"
    "    for (uint idx = tid; idx < K * K; idx += 128u) {\n"
    "        uint r = idx / K, c = idx - r * K;\n"
    "        // Symmetrize & scale A in-place without 1/scale subnormal flush or sum overflow\n"
    "        if (r <= c) {\n"
    "            float v = (scale > 0.0f) ? (0.5f * ((S0[r * 32u + c] / scale) + (S0[c * 32u + r] / scale))) : 0.0f;\n"
    "            S0[r * 32u + c] = v;\n"
    "            S0[c * 32u + r] = v;\n"
    "        }\n"
    "    }\n"
    "    if (tid < K) { S1[576u + tid] = 0.0f; S1[608u + tid] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 2: Parallel Householder tridiagonalization (tred2) on S0[K][K]\n"
    "    // S1[544..575]=d, S1[576..607]=e, S1[608..639]=beta, S1[640..671]=p_vec\n"
    "    for (uint i = K - 1u; i >= 1u; i--) {\n"
    "        uint l = i - 1u;\n"
    "        if (l == 0u) {\n"
    "            if (tid == 0u) { S1[576u + 1u] = S0[32u]; S1[608u + 1u] = 0.0f; }\n"
    "            break;\n"
    "        }\n"
    "        if (sg == 0u) {\n"
    "            float vj = (sid < i) ? S0[i * 32u + sid] : 0.0f;\n"
    "            float h = simd_sum(vj * vj);\n"
    "            if (sid == 0u) {\n"
    "                if (h <= 1e-30f) {\n"
    "                    S1[576u + i] = S0[i * 32u + l];\n"
    "                    S1[608u + i] = 0.0f;\n"
    "                } else {\n"
    "                    float f = S0[i * 32u + l];\n"
    "                    float g_h = (f >= 0.0f) ? -sqrt(h) : sqrt(h);\n"
    "                    S1[576u + i] = g_h;\n"
    "                    h -= f * g_h;\n"
    "                    S0[i * 32u + l] = f - g_h;\n"
    "                    S1[608u + i] = 1.0f / h;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float inv_h = S1[608u + i];\n"
    "        if (inv_h == 0.0f) continue;\n"
    "\n"
    "        // p_vec[0..i-1] = inv_h * A[0..i-1, 0..i-1] * v[0..i-1] (4 threads/row!)\n"
    "        uint r = tid >> 2;\n"
    "        uint sub = tid & 3u;\n"
    "        if (r < i) {\n"
    "            float s = 0.0f;\n"
    "            for (uint c = sub; c < i; c += 4u) {\n"
    "                s = fma(S0[r * 32u + c], S0[i * 32u + c], s);\n"
    "            }\n"
    "            s += simd_shuffle_xor(s, 1u);\n"
    "            s += simd_shuffle_xor(s, 2u);\n"
    "            if (sub == 0u) S1[640u + r] = s * inv_h;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (sg == 0u) {\n"
    "            float vj = (sid < i) ? S0[i * 32u + sid] : 0.0f;\n"
    "            float pj = (sid < i) ? S1[640u + sid] : 0.0f;\n"
    "            float k_sc = 0.5f * inv_h * simd_sum(vj * pj);\n"
    "            if (sid < i) S1[640u + sid] = fma(-k_sc, vj, pj);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        // Symmetric rank-2 update A[r, c] -= v[r]*q[c] + q[r]*v[c]\n"
    "        uint n_ii = i * i;\n"
    "        for (uint idx = tid; idx < n_ii; idx += 128u) {\n"
    "            uint rr = idx / i, cc = idx - rr * i;\n"
    "            S0[rr * 32u + cc] -= S0[i * 32u + rr] * S1[640u + cc] +\n"
    "                                 S1[640u + rr] * S0[i * 32u + cc];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid < K) S1[544u + tid] = S0[tid * 32u + tid];\n"
    "    if (tid == 0u) S1[576u] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 3: Pack strict lower triangle of A into S0[0..495], copy metadata\n"
    "    // into S0[512..639], freeing ALL of S1[0..1023] for Ut[32][32]!\n"
    "    uint n_lt = (K * (K - 1u)) >> 1;\n"
    "    for (uint idx = tid; idx < n_lt; idx += 128u) {\n"
    "        // Recover (i, j) with 1 <= i < K, 0 <= j < i from triangular idx\n"
    "        uint i_row = (uint)floor(0.5f * (1.0f + sqrt(1.0f + 8.0f * (float)idx)));\n"
    "        while ((i_row * (i_row - 1u)) >> 1 > idx) i_row--;\n"
    "        while (((i_row + 1u) * i_row) >> 1 <= idx) i_row++;\n"
    "        uint j_col = idx - ((i_row * (i_row - 1u)) >> 1);\n"
    "        S1[idx] = S0[i_row * 32u + j_col];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < n_lt; idx += 128u) S0[idx] = S1[idx];\n"
    "    for (uint idx = tid; idx < 128u; idx += 128u) S0[512u + idx] = S1[512u + idx];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Initialize Ut = I in S1[0..1023] (zero-padded for >= K)\n"
    "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "        uint rr = idx >> 5, cc = idx & 31u;\n"
    "        S1[idx] = (rr < K && cc < K && rr == cc) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Accumulate Ut = H_2 * ... * H_{K-1} (4 threads/row, 1 barrier per i!)\n"
    "    for (uint i = 2u; i < K; i++) {\n"
    "        float inv_h = S0[608u + i];\n"
    "        if (inv_h == 0.0f) continue;\n"
    "        uint hb = (i * (i - 1u)) >> 1;\n"
    "        uint k_row = tid >> 2;\n"
    "        uint sub = tid & 3u;\n"
    "        if (k_row < i) {\n"
    "            float s = 0.0f;\n"
    "            for (uint r = sub; r < i; r += 4u) {\n"
    "                s = fma(S1[k_row * 32u + r], S0[hb + r], s);\n"
    "            }\n"
    "            s += simd_shuffle_xor(s, 1u);\n"
    "            s += simd_shuffle_xor(s, 2u);\n"
    "            float alpha = s * inv_h;\n"
    "            for (uint r = sub; r < i; r += 4u) {\n"
    "                S1[k_row * 32u + r] = fma(-alpha, S0[hb + r], S1[k_row * 32u + r]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Stage 4: Implicit QL (tql2) on d=S0[544..], e=S0[576..], updating Ut in S1\n"
    "    // with stride-1 contiguous access (ZERO bank conflicts, 1 barrier per QL sweep!).\n"
    "    if (tid == 0u) {\n"
    "        for (uint i = 1u; i < K; i++) S0[576u + i - 1u] = S0[576u + i];\n"
    "        S0[576u + K - 1u] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    for (uint l = 0u; l < K; l++) {\n"
    "        for (uint iter = 0u; iter < 50u; iter++) {\n"
    "            if (tid == 0u) {\n"
    "                uint m = l;\n"
    "                while (m + 1u < K) {\n"
    "                    float dd = fabs(S0[544u + m]) + fabs(S0[544u + m + 1u]);\n"
    "                    if (fabs(S0[576u + m]) <= 1.1920929e-7f * dd) break;\n"
    "                    m++;\n"
    "                }\n"
    "                if (m == l) {\n"
    "                    S0[768u] = -1.0f;\n"
    "                } else {\n"
    "                    float g_w = (S0[544u + l + 1u] - S0[544u + l]) / (2.0f * S0[576u + l]);\n"
    "                    float r_w = hypot_safe(g_w, 1.0f);\n"
    "                    g_w = S0[544u + m] - S0[544u + l] +\n"
    "                          S0[576u + l] / (g_w + ((g_w >= 0.0f) ? r_w : -r_w));\n"
    "                    float sv = 1.0f, cv = 1.0f, pv = 0.0f;\n"
    "                    int i_stop = (int)l;\n"
    "                    int broke = 0;\n"
    "                    for (int ii = (int)m - 1; ii >= (int)l; ii--) {\n"
    "                        uint iu = (uint)ii;\n"
    "                        float fv = sv * S0[576u + iu];\n"
    "                        float bv = cv * S0[576u + iu];\n"
    "                        r_w = hypot_safe(fv, g_w);\n"
    "                        S0[576u + iu + 1u] = r_w;\n"
    "                        if (r_w == 0.0f) {\n"
    "                            S0[544u + iu + 1u] -= pv;\n"
    "                            S0[576u + m] = 0.0f;\n"
    "                            i_stop = ii + 1;\n"
    "                            broke = 1;\n"
    "                            break;\n"
    "                        }\n"
    "                        sv = fv / r_w;\n"
    "                        cv = g_w / r_w;\n"
    "                        g_w = S0[544u + iu + 1u] - pv;\n"
    "                        r_w = (S0[544u + iu] - g_w) * sv + 2.0f * cv * bv;\n"
    "                        pv = sv * r_w;\n"
    "                        S0[544u + iu + 1u] = g_w + pv;\n"
    "                        g_w = cv * r_w - bv;\n"
    "                        S0[640u + iu] = cv;\n"
    "                        S0[672u + iu] = sv;\n"
    "                    }\n"
    "                    if (!broke) {\n"
    "                        S0[544u + l] -= pv;\n"
    "                        S0[576u + l] = g_w;\n"
    "                        S0[576u + m] = 0.0f;\n"
    "                    }\n"
    "                    S0[768u] = (float)m;\n"
    "                    S0[769u] = (float)i_stop;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            int m_end = (int)S0[768u];\n"
    "            if (m_end >= 0) {\n"
    "                int i_stop = (int)S0[769u];\n"
    "                if (tid < K && i_stop < m_end) {\n"
    "                    float u1 = S1[(uint)m_end * 32u + tid];\n"
    "                    for (int ii = m_end - 1; ii >= i_stop; ii--) {\n"
    "                        float cc = S0[640u + (uint)ii];\n"
    "                        float ss = S0[672u + (uint)ii];\n"
    "                        float u0 = S1[(uint)ii * 32u + tid];\n"
    "                        S1[(uint)(ii + 1) * 32u + tid] = fma(ss, u0, cc * u1);\n"
    "                        u1 = fma(cc, u0, -ss * u1);\n"
    "                    }\n"
    "                    S1[(uint)i_stop * 32u + tid] = u1;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (m_end < 0) break;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Stage 5: Check eigenvalues, compute w_mean, build Wa via MMA!\n"
    "    if (sg == 0u) {\n"
    "        float lam = (sid < K) ? (S0[544u + sid] * scale) : 1.0f;\n"
    "        float sl = (sid < K && isfinite(lam) && lam > 0.0f) ? sqrt((float)(K - 1u) / lam) : 0.0f;\n"
    "        uint eb_l = (sid < K && (!isfinite(lam) || lam <= 0.0f || !isfinite(sl))) ? 1u : 0u;\n"
    "        uint any_b = simd_or(eb_l);\n"
    "        if (sid == 0u) S0[770u] = (float)any_b;\n"
    "        if (any_b == 0u && sid < K) {\n"
    "            S0[640u + sid] = lam;\n"
    "            S0[672u + sid] = sl;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if ((uint)S0[770u] != 0u) {\n"
    "        if (tid == 0u) flag_err(st, 1u);\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    // tmp_c[k] = dot(Ut[k], c_inn) / lam[k], w_mean[r] = sum_k Ut[k, r] * tmp_c[k]\n"
    "    { uint kr = tid >> 2, sub = tid & 3u;\n"
    "      if (kr < K) {\n"
    "          float s = 0.0f;\n"
    "          for (uint i = sub; i < K; i += 4u) s = fma(S1[kr * 32u + i], S0[512u + i], s);\n"
    "          s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u);\n"
    "          if (sub == 0u) S0[704u + kr] = s / S0[640u + kr];\n"
    "      } }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float wm_reg = 0.0f;\n"
    "    if (tid < K) {\n"
    "        float wm = 0.0f;\n"
    "        for (uint k = 0u; k < K; k++) wm = fma(S0[704u + k], S1[k * 32u + tid], wm);\n"
    "        wm_reg = wm;\n"
    "    }\n"
    "    // Save sqrt_lam for the 8 rows owned by this simdgroup in registers before overwriting S0\n"
    "    float sl_row[8];\n"
    "    for (uint q = 0u; q < 8u; q++) {\n"
    "        uint kr = sg * 8u + q;\n"
    "        sl_row[q] = (kr < K) ? S0[672u + kr] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // S0 = Ut_scaled[k, r] = sqrt_lam[k] * Ut[k, r] (zero-padded for >= K)\n"
    "    for (uint q = 0u; q < 8u; q++) {\n"
    "        uint kr = sg * 8u + q;\n"
    "        S0[kr * 32u + sid] = (kr < K && sid < K) ? (sl_row[q] * S1[kr * 32u + sid]) : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Wa = Ut_scaled^T * Ut via 4-sg simdgroup_float8x8 MMA!\n"
    "    acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (uint kk = 0u; kk < K; kk += 8u) {\n"
    "        simdgroup_float8x8 mus, mu;\n"
    "        simdgroup_load(mus, S0 + kk * 32u + r0, 32u, ulong2(0, 0), true);\n"
    "        simdgroup_load(mu, S1 + kk * 32u + 0u, 32u);\n"
    "        simdgroup_multiply_accumulate(acc0, mus, mu, acc0);\n"
    "        simdgroup_load(mu, S1 + kk * 32u + 8u, 32u);\n"
    "        simdgroup_multiply_accumulate(acc1, mus, mu, acc1);\n"
    "        simdgroup_load(mu, S1 + kk * 32u + 16u, 32u);\n"
    "        simdgroup_multiply_accumulate(acc2, mus, mu, acc2);\n"
    "        simdgroup_load(mu, S1 + kk * 32u + 24u, 32u);\n"
    "        simdgroup_multiply_accumulate(acc3, mus, mu, acc3);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Store Wa -> S0, w_mean -> S1[0..31], project Wa rows to exact zero-sum\n"
    "    simdgroup_store(acc0, S0 + r0 * 32u + 0u, 32u);\n"
    "    simdgroup_store(acc1, S0 + r0 * 32u + 8u, 32u);\n"
    "    simdgroup_store(acc2, S0 + r0 * 32u + 16u, 32u);\n"
    "    simdgroup_store(acc3, S0 + r0 * 32u + 24u, 32u);\n"
    "    if (tid < 32u) S1[tid] = (tid < K) ? wm_reg : 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint q = 0u; q < 8u; q++) {\n"
    "        uint p = sg * 8u + q;\n"
    "        if (p < K) {\n"
    "            float wv = (sid < K) ? S0[p * 32u + sid] : 0.0f;\n"
    "            float rm = simd_sum(wv) * P.inv_K;\n"
    "            if (sid < K) S0[p * 32u + sid] = wv - rm;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 6: Update ensemble Xa = xb_mean + Xb' * (w_mean * 1^T + Wa)\n"
    "    // All 4 simdgroups update 4 state variables concurrently!\n"
    "    device float *xa_g = xa_out + (ulong)g * S * K;\n"
    "    device float *xam_g = xa_mean_out + (ulong)g * S;\n"
    "    float wm_s = (sid < K) ? S1[sid] : 0.0f;\n"
    "    uint bad_xa = 0u;\n"
    "    for (uint s = sg; s < S; s += 4u) {\n"
    "        float xv = (sid < K) ? xb_g[(ulong)s * K + sid] : 0.0f;\n"
    "        float xm = simd_sum(xv) * P.inv_K;\n"
    "        float xp = (sid < K) ? (xv - xm) : 0.0f;\n"
    "        float xa_m = xm + simd_sum(xp * wm_s);\n"
    "        if (!isfinite(xa_m)) bad_xa = 1u;\n"
    "        if (P.want_mean != 0u && sid == 0u) xam_g[s] = xa_m;\n"
    "        float xa_v = xa_m;\n"
    "        for (uint p = 0u; p < K; p++) {\n"
    "            float xpp = simd_shuffle(xp, p);\n"
    "            if (sid < K) xa_v = fma(xpp, S0[p * 32u + sid], xa_v);\n"
    "        }\n"
    "        if (sid < K) {\n"
    "            if (!isfinite(xa_v)) bad_xa = 1u;\n"
    "            xa_g[(ulong)s * K + sid] = xa_v;\n"
    "        }\n"
    "    }\n"
    "    if (simd_any(bad_xa != 0u)) flag_err(st, 1u);\n"
    "    (void)col_vars;\n"
    "}\n"
    "\n"
    "// 32 < K <= 64: 8 simdgroups (256 threads) per column in EXACT 32,768 B TG SRAM\n"
    "// (S0[4096] + S1[4096] = 32 KiB, 8x higher occupancy, MMA + parallel tred2/tql2!).\n"
    "kernel void gfd_letkf_k64(\n"
    "    device const float *xb_in [[buffer(0)]],\n"
    "    device const float *yb_in [[buffer(1)]],\n"
    "    device const float *y_obs [[buffer(2)]],\n"
    "    device const float *r_var [[buffer(3)]],\n"
    "    device const float *obs_dist [[buffer(4)]],\n"
    "    device float *xa_out [[buffer(5)]],\n"
    "    device float *xa_mean_out [[buffer(6)]],\n"
    "    device float *col_vars [[buffer(7)]],\n"
    "    device GfdState *st [[buffer(8)]],\n"
    "    constant LetkfP &P [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (tgid >= P.g_cnt) return;\n"
    "    uint g = P.g_start + tgid;\n"
    "    uint K = P.k_ens, S = P.n_state, O = P.n_obs;\n"
    "\n"
    "    device const float *xb_g = xb_in + (ulong)g * S * K;\n"
    "    device const float *yb_g = yb_in + (ulong)g * O * K;\n"
    "    device const float *yo_g = y_obs + (ulong)g * O;\n"
    "    device const float *rv_g = r_var + (ulong)g * O;\n"
    "    device const float *od_g = obs_dist + (ulong)g * O;\n"
    "\n"
    "    threadgroup float S0[4096];\n"
    "    threadgroup float S1[4096];\n"
    "\n"
    "    // Strict NONFINITE > RANGE validation across all 256 threads.\n"
    "    uint eb = 0u;\n"
    "    for (uint idx = tid; idx < S * K; idx += 256u) {\n"
    "        if (!isfinite(xb_g[idx])) eb |= 1u;\n"
    "    }\n"
    "    for (uint o = tid; o < O; o += 256u) {\n"
    "        float yo = yo_g[o], rv = rv_g[o];\n"
    "        if (!isfinite(yo) || !isfinite(rv)) eb |= 1u;\n"
    "        else if (rv <= 0.0f) eb |= 2u;\n"
    "        if (P.has_dist != 0u) {\n"
    "            float dd = od_g[o];\n"
    "            if (!isfinite(dd)) eb |= 1u;\n"
    "            else if (dd < 0.0f) eb |= 2u;\n"
    "        }\n"
    "    }\n"
    "    for (uint idx = tid; idx < O * K; idx += 256u) {\n"
    "        if (!isfinite(yb_g[idx])) eb |= 1u;\n"
    "    }\n"
    "    uint s_eb = simd_or(eb);\n"
    "    if (sid == 0u) S0[sg] = (float)s_eb;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint col_ef = 0u;\n"
    "    for (uint q = 0u; q < 8u; q++) col_ef |= (uint)S0[q];\n"
    "    if (col_ef != 0u) {\n"
    "        if (tid == 0u) flag_err(st, col_ef);\n"
    "        return;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 1: A = diag_reg*I + Yp^T * R^{-1} * Yp via 8-sg simdgroup_float8x8 MMA\n"
    "    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    float my_c0 = 0.0f, my_c1 = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    uint l0 = sid, l1 = sid + 32u;\n"
    "    uint r0 = sg * 8u;\n"
    "\n"
    "    for (uint o0 = 0u; o0 < O; o0 += 32u) {\n"
    "        for (uint q = 0u; q < 4u; q++) {\n"
    "            uint lo = sg * 4u + q;\n"
    "            uint o = o0 + lo;\n"
    "            float yp0 = 0.0f, yp1 = 0.0f, wyp0 = 0.0f, wyp1 = 0.0f;\n"
    "            if (o < O) {\n"
    "                float rho = (P.has_dist != 0u) ? gaspari_cohn_dev(od_g[o] * P.inv_loc) : 1.0f;\n"
    "                if (rho != 0.0f) {\n"
    "                    float r_inv = rho / rv_g[o];\n"
    "                    if (!isfinite(r_inv)) bad = 1u;\n"
    "                    else {\n"
    "                        float y0 = yb_g[(ulong)o * K + l0];\n"
    "                        float y1 = (l1 < K) ? yb_g[(ulong)o * K + l1] : 0.0f;\n"
    "                        float ym = simd_sum(y0 + y1) * P.inv_K;\n"
    "                        float inn = (yo_g[o] - ym) * r_inv;\n"
    "                        yp0 = y0 - ym;\n"
    "                        wyp0 = r_inv * yp0;\n"
    "                        my_c0 = fma(yp0, inn, my_c0);\n"
    "                        if (l1 < K) {\n"
    "                            yp1 = y1 - ym;\n"
    "                            wyp1 = r_inv * yp1;\n"
    "                            my_c1 = fma(yp1, inn, my_c1);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            S1[lo * 64u + l0] = yp0;\n"
    "            S1[lo * 64u + l1] = yp1;\n"
    "            S1[2048u + lo * 64u + l0] = wyp0;\n"
    "            S1[2048u + lo * 64u + l1] = wyp1;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "            simdgroup_float8x8 m_ypt, mw;\n"
    "            simdgroup_load(m_ypt, S1 + kk * 64u + r0, 64u, ulong2(0, 0), true);\n"
    "            simdgroup_load(mw, S1 + 2048u + kk * 64u + 0u, 64u);\n"
    "            simdgroup_multiply_accumulate(acc0, m_ypt, mw, acc0);\n"
    "            simdgroup_load(mw, S1 + 2048u + kk * 64u + 8u, 64u);\n"
    "            simdgroup_multiply_accumulate(acc1, m_ypt, mw, acc1);\n"
    "            simdgroup_load(mw, S1 + 2048u + kk * 64u + 16u, 64u);\n"
    "            simdgroup_multiply_accumulate(acc2, m_ypt, mw, acc2);\n"
    "            simdgroup_load(mw, S1 + 2048u + kk * 64u + 24u, 64u);\n"
    "            simdgroup_multiply_accumulate(acc3, m_ypt, mw, acc3);\n"
    "            simdgroup_load(mw, S1 + 2048u + kk * 64u + 32u, 64u);\n"
    "            simdgroup_multiply_accumulate(acc4, m_ypt, mw, acc4);\n"
    "            simdgroup_load(mw, S1 + 2048u + kk * 64u + 40u, 64u);\n"
    "            simdgroup_multiply_accumulate(acc5, m_ypt, mw, acc5);\n"
    "            simdgroup_load(mw, S1 + 2048u + kk * 64u + 48u, 64u);\n"
    "            simdgroup_multiply_accumulate(acc6, m_ypt, mw, acc6);\n"
    "            simdgroup_load(mw, S1 + 2048u + kk * 64u + 56u, 64u);\n"
    "            simdgroup_multiply_accumulate(acc7, m_ypt, mw, acc7);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    simdgroup_store(acc0, S0 + r0 * 64u + 0u, 64u);\n"
    "    simdgroup_store(acc1, S0 + r0 * 64u + 8u, 64u);\n"
    "    simdgroup_store(acc2, S0 + r0 * 64u + 16u, 64u);\n"
    "    simdgroup_store(acc3, S0 + r0 * 64u + 24u, 64u);\n"
    "    simdgroup_store(acc4, S0 + r0 * 64u + 32u, 64u);\n"
    "    simdgroup_store(acc5, S0 + r0 * 64u + 40u, 64u);\n"
    "    simdgroup_store(acc6, S0 + r0 * 64u + 48u, 64u);\n"
    "    simdgroup_store(acc7, S0 + r0 * 64u + 56u, 64u);\n"
    "    S1[sg * 64u + l0] = my_c0;\n"
    "    S1[sg * 64u + l1] = my_c1;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Add diag_reg, reduce c_inn -> S1[3072..3135], check finiteness & max_abs\n"
    "    if (tid < K) {\n"
    "        S0[tid * 64u + tid] += P.diag_reg;\n"
    "        float ci = 0.0f;\n"
    "        for (uint q = 0u; q < 8u; q++) ci += S1[q * 64u + tid];\n"
    "        S1[3072u + tid] = ci;\n"
    "        if (!isfinite(ci)) bad = 1u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float l_sc = 0.0f;\n"
    "    for (uint idx = tid; idx < K * K; idx += 256u) {\n"
    "        uint r = idx / K, c = idx - r * K;\n"
    "        float v = S0[r * 64u + c];\n"
    "        if (!isfinite(v)) bad = 1u;\n"
    "        l_sc = max(l_sc, fabs(v));\n"
    "    }\n"
    "    uint s_bad = simd_or(bad);\n"
    "    float s_sc = simd_max(l_sc);\n"
    "    if (sid == 0u) { S1[3392u + sg] = (float)s_bad; S1[3400u + sg] = s_sc; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint g_bad = 0u;\n"
    "    float scale = 0.0f;\n"
    "    for (uint q = 0u; q < 8u; q++) {\n"
    "        g_bad |= (uint)S1[3392u + q];\n"
    "        scale = max(scale, S1[3400u + q]);\n"
    "    }\n"
    "    if (g_bad != 0u) {\n"
    "        if (tid == 0u) flag_err(st, 1u);\n"
    "        return;\n"
    "    }\n"
    "    for (uint idx = tid; idx < K * K; idx += 256u) {\n"
    "        uint r = idx / K, c = idx - r * K;\n"
    "        if (r <= c) {\n"
    "            float v = (scale > 0.0f) ? (0.5f * ((S0[r * 64u + c] / scale) + (S0[c * 64u + r] / scale))) : 0.0f;\n"
    "            S0[r * 64u + c] = v;\n"
    "            S0[c * 64u + r] = v;\n"
    "        }\n"
    "    }\n"
    "    if (tid < K) { S1[3200u + tid] = 0.0f; S1[3264u + tid] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 2: Parallel Householder tridiagonalization (tred2) on S0[K][K]\n"
    "    // S1[3136..3199]=d, S1[3200..3263]=e, S1[3264..3327]=beta, S1[3328..3391]=p_vec\n"
    "    for (uint i = K - 1u; i >= 1u; i--) {\n"
    "        uint l = i - 1u;\n"
    "        if (l == 0u) {\n"
    "            if (tid == 0u) { S1[3200u + 1u] = S0[64u]; S1[3264u + 1u] = 0.0f; }\n"
    "            break;\n"
    "        }\n"
    "        if (sg == 0u) {\n"
    "            float v0 = (l0 < i) ? S0[i * 64u + l0] : 0.0f;\n"
    "            float v1 = (l1 < i) ? S0[i * 64u + l1] : 0.0f;\n"
    "            float h = simd_sum(fma(v0, v0, v1 * v1));\n"
    "            if (sid == 0u) {\n"
    "                if (h <= 1e-30f) {\n"
    "                    S1[3200u + i] = S0[i * 64u + l];\n"
    "                    S1[3264u + i] = 0.0f;\n"
    "                } else {\n"
    "                    float f = S0[i * 64u + l];\n"
    "                    float g_h = (f >= 0.0f) ? -sqrt(h) : sqrt(h);\n"
    "                    S1[3200u + i] = g_h;\n"
    "                    h -= f * g_h;\n"
    "                    S0[i * 64u + l] = f - g_h;\n"
    "                    S1[3264u + i] = 1.0f / h;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float inv_h = S1[3264u + i];\n"
    "        if (inv_h == 0.0f) continue;\n"
    "\n"
    "        // p_vec[0..i-1] = inv_h * A[0..i-1, 0..i-1] * v[0..i-1] (4 threads/row!)\n"
    "        uint r = tid >> 2;\n"
    "        uint sub = tid & 3u;\n"
    "        if (r < i) {\n"
    "            float s = 0.0f;\n"
    "            for (uint c = sub; c < i; c += 4u) {\n"
    "                s = fma(S0[r * 64u + c], S0[i * 64u + c], s);\n"
    "            }\n"
    "            s += simd_shuffle_xor(s, 1u);\n"
    "            s += simd_shuffle_xor(s, 2u);\n"
    "            if (sub == 0u) S1[3328u + r] = s * inv_h;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (sg == 0u) {\n"
    "            float v0 = (l0 < i) ? S0[i * 64u + l0] : 0.0f;\n"
    "            float v1 = (l1 < i) ? S0[i * 64u + l1] : 0.0f;\n"
    "            float p0 = (l0 < i) ? S1[3328u + l0] : 0.0f;\n"
    "            float p1 = (l1 < i) ? S1[3328u + l1] : 0.0f;\n"
    "            float k_sc = 0.5f * inv_h * simd_sum(fma(v0, p0, v1 * p1));\n"
    "            if (l0 < i) S1[3328u + l0] = fma(-k_sc, v0, p0);\n"
    "            if (l1 < i) S1[3328u + l1] = fma(-k_sc, v1, p1);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        uint n_ii = i * i;\n"
    "        for (uint idx = tid; idx < n_ii; idx += 256u) {\n"
    "            uint rr = idx / i, cc = idx - rr * i;\n"
    "            S0[rr * 64u + cc] -= S0[i * 64u + rr] * S1[3328u + cc] +\n"
    "                                 S1[3328u + rr] * S0[i * 64u + cc];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid < K) S1[3136u + tid] = S0[tid * 64u + tid];\n"
    "    if (tid == 0u) S1[3200u] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 3: Pack strict lower triangle of A (<= 2016 floats) into S0[0..2015],\n"
    "    // copy metadata (c_inn, d, e, beta) -> S0[2048..2303], freeing S1[0..4095]!\n"
    "    uint n_lt = (K * (K - 1u)) >> 1;\n"
    "    for (uint idx = tid; idx < n_lt; idx += 256u) {\n"
    "        uint i_row = (uint)floor(0.5f * (1.0f + sqrt(1.0f + 8.0f * (float)idx)));\n"
    "        while ((i_row * (i_row - 1u)) >> 1 > idx) i_row--;\n"
    "        while (((i_row + 1u) * i_row) >> 1 <= idx) i_row++;\n"
    "        uint j_col = idx - ((i_row * (i_row - 1u)) >> 1);\n"
    "        S1[idx] = S0[i_row * 64u + j_col];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < n_lt; idx += 256u) S0[idx] = S1[idx];\n"
    "    S0[2048u + tid] = S1[3072u + tid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Initialize Ut = I in S1[0..4095] (zero-padded for >= K)\n"
    "    for (uint idx = tid; idx < 4096u; idx += 256u) {\n"
    "        uint rr = idx >> 6, cc = idx & 63u;\n"
    "        S1[idx] = (rr < K && cc < K && rr == cc) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Accumulate Ut = H_2 * ... * H_{K-1} (all 256 threads = 4 threads/row!)\n"
    "    for (uint i = 2u; i < K; i++) {\n"
    "        float inv_h = S0[2240u + i];\n"
    "        if (inv_h == 0.0f) continue;\n"
    "        uint hb = (i * (i - 1u)) >> 1;\n"
    "        uint k_row = tid >> 2;\n"
    "        uint sub = tid & 3u;\n"
    "        if (k_row < i) {\n"
    "            float s = 0.0f;\n"
    "            for (uint r = sub; r < i; r += 4u) {\n"
    "                s = fma(S1[k_row * 64u + r], S0[hb + r], s);\n"
    "            }\n"
    "            s += simd_shuffle_xor(s, 1u);\n"
    "            s += simd_shuffle_xor(s, 2u);\n"
    "            float alpha = s * inv_h;\n"
    "            for (uint r = sub; r < i; r += 4u) {\n"
    "                S1[k_row * 64u + r] = fma(-alpha, S0[hb + r], S1[k_row * 64u + r]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Stage 4: Implicit QL (tql2) on d=S0[2112..], e=S0[2176..], updating Ut in S1\n"
    "    // with stride-1 contiguous access across r = tid < K (ZERO bank conflicts!).\n"
    "    if (tid == 0u) {\n"
    "        for (uint i = 1u; i < K; i++) S0[2176u + i - 1u] = S0[2176u + i];\n"
    "        S0[2176u + K - 1u] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    for (uint l = 0u; l < K; l++) {\n"
    "        for (uint iter = 0u; iter < 50u; iter++) {\n"
    "            if (tid == 0u) {\n"
    "                uint m = l;\n"
    "                while (m + 1u < K) {\n"
    "                    float dd = fabs(S0[2112u + m]) + fabs(S0[2112u + m + 1u]);\n"
    "                    if (fabs(S0[2176u + m]) <= 1.1920929e-7f * dd) break;\n"
    "                    m++;\n"
    "                }\n"
    "                if (m == l) {\n"
    "                    S0[2560u] = -1.0f;\n"
    "                } else {\n"
    "                    float g_w = (S0[2112u + l + 1u] - S0[2112u + l]) / (2.0f * S0[2176u + l]);\n"
    "                    float r_w = hypot_safe(g_w, 1.0f);\n"
    "                    g_w = S0[2112u + m] - S0[2112u + l] +\n"
    "                          S0[2176u + l] / (g_w + ((g_w >= 0.0f) ? r_w : -r_w));\n"
    "                    float sv = 1.0f, cv = 1.0f, pv = 0.0f;\n"
    "                    int i_stop = (int)l;\n"
    "                    int broke = 0;\n"
    "                    for (int ii = (int)m - 1; ii >= (int)l; ii--) {\n"
    "                        uint iu = (uint)ii;\n"
    "                        float fv = sv * S0[2176u + iu];\n"
    "                        float bv = cv * S0[2176u + iu];\n"
    "                        r_w = hypot_safe(fv, g_w);\n"
    "                        S0[2176u + iu + 1u] = r_w;\n"
    "                        if (r_w == 0.0f) {\n"
    "                            S0[2112u + iu + 1u] -= pv;\n"
    "                            S0[2176u + m] = 0.0f;\n"
    "                            i_stop = ii + 1;\n"
    "                            broke = 1;\n"
    "                            break;\n"
    "                        }\n"
    "                        sv = fv / r_w;\n"
    "                        cv = g_w / r_w;\n"
    "                        g_w = S0[2112u + iu + 1u] - pv;\n"
    "                        r_w = (S0[2112u + iu] - g_w) * sv + 2.0f * cv * bv;\n"
    "                        pv = sv * r_w;\n"
    "                        S0[2112u + iu + 1u] = g_w + pv;\n"
    "                        g_w = cv * r_w - bv;\n"
    "                        S0[2304u + iu] = cv;\n"
    "                        S0[2368u + iu] = sv;\n"
    "                    }\n"
    "                    if (!broke) {\n"
    "                        S0[2112u + l] -= pv;\n"
    "                        S0[2176u + l] = g_w;\n"
    "                        S0[2176u + m] = 0.0f;\n"
    "                    }\n"
    "                    S0[2560u] = (float)m;\n"
    "                    S0[2561u] = (float)i_stop;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            int m_end = (int)S0[2560u];\n"
    "            if (m_end >= 0) {\n"
    "                int i_stop = (int)S0[2561u];\n"
    "                if (tid < K && i_stop < m_end) {\n"
    "                    float u1 = S1[(uint)m_end * 64u + tid];\n"
    "                    for (int ii = m_end - 1; ii >= i_stop; ii--) {\n"
    "                        float cc = S0[2304u + (uint)ii];\n"
    "                        float ss = S0[2368u + (uint)ii];\n"
    "                        float u0 = S1[(uint)ii * 64u + tid];\n"
    "                        S1[(uint)(ii + 1) * 64u + tid] = fma(ss, u0, cc * u1);\n"
    "                        u1 = fma(cc, u0, -ss * u1);\n"
    "                    }\n"
    "                    S1[(uint)i_stop * 64u + tid] = u1;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (m_end < 0) break;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Stage 5: Check eigenvalues, compute w_mean, build Wa via 8-sg MMA!\n"
    "    if (sg == 0u) {\n"
    "        float lam0 = S0[2112u + l0] * scale;\n"
    "        float lam1 = (l1 < K) ? (S0[2112u + l1] * scale) : 1.0f;\n"
    "        float sl0 = (isfinite(lam0) && lam0 > 0.0f) ? sqrt((float)(K - 1u) / lam0) : 0.0f;\n"
    "        float sl1 = (l1 < K && isfinite(lam1) && lam1 > 0.0f) ? sqrt((float)(K - 1u) / lam1) : 0.0f;\n"
    "        uint eb_l = (!isfinite(lam0) || lam0 <= 0.0f || !isfinite(sl0) ||\n"
    "                     (l1 < K && (!isfinite(lam1) || lam1 <= 0.0f || !isfinite(sl1)))) ? 1u : 0u;\n"
    "        uint any_b = simd_or(eb_l);\n"
    "        if (sid == 0u) S0[2562u] = (float)any_b;\n"
    "        if (any_b == 0u) {\n"
    "            S0[2304u + l0] = lam0;\n"
    "            S0[2368u + l0] = sl0;\n"
    "            if (l1 < K) {\n"
    "                S0[2304u + l1] = lam1;\n"
    "                S0[2368u + l1] = sl1;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if ((uint)S0[2562u] != 0u) {\n"
    "        if (tid == 0u) flag_err(st, 1u);\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    { uint kr = tid >> 2, sub = tid & 3u;\n"
    "      if (kr < K) {\n"
    "          float s = 0.0f;\n"
    "          for (uint i = sub; i < K; i += 4u) s = fma(S1[kr * 64u + i], S0[2048u + i], s);\n"
    "          s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u);\n"
    "          if (sub == 0u) S0[2432u + kr] = s / S0[2304u + kr];\n"
    "      } }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float wm_reg = 0.0f;\n"
    "    if (tid < K) {\n"
    "        float wm = 0.0f;\n"
    "        for (uint k = 0u; k < K; k++) wm = fma(S0[2432u + k], S1[k * 64u + tid], wm);\n"
    "        wm_reg = wm;\n"
    "    }\n"
    "    float sl_row[8];\n"
    "    for (uint q = 0u; q < 8u; q++) {\n"
    "        uint kr = sg * 8u + q;\n"
    "        sl_row[q] = (kr < K) ? S0[2368u + kr] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // S0 = Ut_scaled[k, r] = sqrt_lam[k] * Ut[k, r] (zero-padded for >= K)\n"
    "    for (uint q = 0u; q < 8u; q++) {\n"
    "        uint kr = sg * 8u + q;\n"
    "        float s_v = sl_row[q];\n"
    "        S0[kr * 64u + l0] = (kr < K) ? (s_v * S1[kr * 64u + l0]) : 0.0f;\n"
    "        S0[kr * 64u + l1] = (kr < K && l1 < K) ? (s_v * S1[kr * 64u + l1]) : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Wa = Ut_scaled^T * Ut via 8-sg simdgroup_float8x8 MMA!\n"
    "    acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    acc7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (uint kk = 0u; kk < K; kk += 8u) {\n"
    "        simdgroup_float8x8 mus, mu;\n"
    "        simdgroup_load(mus, S0 + kk * 64u + r0, 64u, ulong2(0, 0), true);\n"
    "        simdgroup_load(mu, S1 + kk * 64u + 0u, 64u);\n"
    "        simdgroup_multiply_accumulate(acc0, mus, mu, acc0);\n"
    "        simdgroup_load(mu, S1 + kk * 64u + 8u, 64u);\n"
    "        simdgroup_multiply_accumulate(acc1, mus, mu, acc1);\n"
    "        simdgroup_load(mu, S1 + kk * 64u + 16u, 64u);\n"
    "        simdgroup_multiply_accumulate(acc2, mus, mu, acc2);\n"
    "        simdgroup_load(mu, S1 + kk * 64u + 24u, 64u);\n"
    "        simdgroup_multiply_accumulate(acc3, mus, mu, acc3);\n"
    "        simdgroup_load(mu, S1 + kk * 64u + 32u, 64u);\n"
    "        simdgroup_multiply_accumulate(acc4, mus, mu, acc4);\n"
    "        simdgroup_load(mu, S1 + kk * 64u + 40u, 64u);\n"
    "        simdgroup_multiply_accumulate(acc5, mus, mu, acc5);\n"
    "        simdgroup_load(mu, S1 + kk * 64u + 48u, 64u);\n"
    "        simdgroup_multiply_accumulate(acc6, mus, mu, acc6);\n"
    "        simdgroup_load(mu, S1 + kk * 64u + 56u, 64u);\n"
    "        simdgroup_multiply_accumulate(acc7, mus, mu, acc7);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Store Wa -> S0, w_mean -> S1[0..63], project Wa rows to exact zero-sum\n"
    "    simdgroup_store(acc0, S0 + r0 * 64u + 0u, 64u);\n"
    "    simdgroup_store(acc1, S0 + r0 * 64u + 8u, 64u);\n"
    "    simdgroup_store(acc2, S0 + r0 * 64u + 16u, 64u);\n"
    "    simdgroup_store(acc3, S0 + r0 * 64u + 24u, 64u);\n"
    "    simdgroup_store(acc4, S0 + r0 * 64u + 32u, 64u);\n"
    "    simdgroup_store(acc5, S0 + r0 * 64u + 40u, 64u);\n"
    "    simdgroup_store(acc6, S0 + r0 * 64u + 48u, 64u);\n"
    "    simdgroup_store(acc7, S0 + r0 * 64u + 56u, 64u);\n"
    "    if (tid < 64u) S1[tid] = (tid < K) ? wm_reg : 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint q = 0u; q < 8u; q++) {\n"
    "        uint p = sg * 8u + q;\n"
    "        if (p < K) {\n"
    "            float w0 = S0[p * 64u + l0];\n"
    "            float w1 = (l1 < K) ? S0[p * 64u + l1] : 0.0f;\n"
    "            float rm = simd_sum(w0 + w1) * P.inv_K;\n"
    "            S0[p * 64u + l0] = w0 - rm;\n"
    "            if (l1 < K) S0[p * 64u + l1] = w1 - rm;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 6: Update ensemble Xa = xb_mean + Xb' * (w_mean * 1^T + Wa)\n"
    "    // All 8 simdgroups update up to 8 state variables concurrently!\n"
    "    device float *xa_g = xa_out + (ulong)g * S * K;\n"
    "    device float *xam_g = xa_mean_out + (ulong)g * S;\n"
    "    float wm0 = S1[l0];\n"
    "    float wm1 = (l1 < K) ? S1[l1] : 0.0f;\n"
    "    uint bad_xa = 0u;\n"
    "    for (uint s = sg; s < S; s += 8u) {\n"
    "        float x0 = xb_g[(ulong)s * K + l0];\n"
    "        float x1 = (l1 < K) ? xb_g[(ulong)s * K + l1] : 0.0f;\n"
    "        float xm = simd_sum(x0 + x1) * P.inv_K;\n"
    "        float xp0 = x0 - xm;\n"
    "        float xp1 = (l1 < K) ? (x1 - xm) : 0.0f;\n"
    "        float xa_m = xm + simd_sum(fma(xp0, wm0, xp1 * wm1));\n"
    "        if (!isfinite(xa_m)) bad_xa = 1u;\n"
    "        if (P.want_mean != 0u && sid == 0u) xam_g[s] = xa_m;\n"
    "        float xa0 = xa_m, xa1 = xa_m;\n"
    "        for (uint p = 0u; p < 32u; p++) {\n"
    "            float p0 = simd_shuffle(xp0, p);\n"
    "            xa0 = fma(p0, S0[p * 64u + l0], xa0);\n"
    "            if (l1 < K) xa1 = fma(p0, S0[p * 64u + l1], xa1);\n"
    "            if (p + 32u < K) {\n"
    "                float p1 = simd_shuffle(xp1, p);\n"
    "                xa0 = fma(p1, S0[(p + 32u) * 64u + l0], xa0);\n"
    "                if (l1 < K) xa1 = fma(p1, S0[(p + 32u) * 64u + l1], xa1);\n"
    "            }\n"
    "        }\n"
    "        if (!isfinite(xa0) || (l1 < K && !isfinite(xa1))) bad_xa = 1u;\n"
    "        xa_g[(ulong)s * K + l0] = xa0;\n"
    "        if (l1 < K) xa_g[(ulong)s * K + l1] = xa1;\n"
    "    }\n"
    "    if (simd_any(bad_xa != 0u)) flag_err(st, 1u);\n"
    "    (void)col_vars;\n"
    "}\n"
    "\n"
    "// Overflow-proof scaled LETKF summary directly from xb_in and xa_out\n"
    "kernel void gfd_letkf_summary(\n"
    "    device const float *xb_in [[buffer(0)]],\n"
    "    device const float *xa_out [[buffer(1)]],\n"
    "    device GfdState *st [[buffer(2)]],\n"
    "    device float *sum_out [[buffer(3)]],\n"
    "    constant LetkfP &P [[buffer(4)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red_m[16];\n"
    "    threadgroup float2 red_s[16];\n"
    "    uint ef = atomic_load_explicit(&st->err_flags, memory_order_relaxed);\n"
    "    if (ef != 0u) {\n"
    "        if (tid == 0u && P.write_sum != 0u) {\n"
    "            sum_out[0] = 0.0f; sum_out[1] = 0.0f; sum_out[2] = 0.0f;\n"
    "            sum_out[3] = err_to_f32(ef);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    uint K = P.k_ens, S = P.n_state;\n"
    "    ulong n_rows = (ulong)P.g_cnt * S;\n"
    "    ulong base_el = (ulong)P.g_start * S * K;\n"
    "    ulong total_el = n_rows * K;\n"
    "    float l_mb = 0.0f, l_ma = 0.0f;\n"
    "    for (ulong i = tid; i < total_el; i += 256u) {\n"
    "        l_mb = max(l_mb, fabs(xb_in[base_el + i]));\n"
    "        l_ma = max(l_ma, fabs(xa_out[base_el + i]));\n"
    "    }\n"
    "    float smb = simd_max(l_mb), sma = simd_max(l_ma);\n"
    "    if (sid == 0u) { red_m[sg] = smb; red_m[8u + sg] = sma; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float gmb = 0.0f, gma = 0.0f;\n"
    "    for (uint i = 0u; i < 8u; i++) { gmb = max(gmb, red_m[i]); gma = max(gma, red_m[8u + i]); }\n"
    "    float sc_b = (gmb > 0.0f) ? gmb : 1.0f;\n"
    "    float sc_a = (gma > 0.0f) ? gma : 1.0f;\n"
    "    float inv_km1 = 1.0f / (float)(K - 1u);\n"
    "\n"
    "    float2 s_bg = float2(0.0f), s_an = float2(0.0f);\n"
    "    for (ulong r = tid; r < n_rows; r += 256u) {\n"
    "        ulong off = base_el + r * K;\n"
    "        float mb = 0.0f, ma = 0.0f;\n"
    "        for (uint k = 0u; k < K; k++) {\n"
    "            mb += xb_in[off + k] / sc_b;\n"
    "            ma += xa_out[off + k] / sc_a;\n"
    "        }\n"
    "        mb *= P.inv_K; ma *= P.inv_K;\n"
    "        float vb = 0.0f, va = 0.0f;\n"
    "        for (uint k = 0u; k < K; k++) {\n"
    "            float db = xb_in[off + k] / sc_b - mb;\n"
    "            float da = xa_out[off + k] / sc_a - ma;\n"
    "            vb = fma(db, db, vb);\n"
    "            va = fma(da, da, va);\n"
    "        }\n"
    "        s_bg = df_add(s_bg, float2(vb * inv_km1, 0.0f));\n"
    "        s_an = df_add(s_an, float2(va * inv_km1, 0.0f));\n"
    "    }\n"
    "    float2 rbg = float2(simd_sum(s_bg.x), simd_sum(s_bg.y));\n"
    "    float2 ran = float2(simd_sum(s_an.x), simd_sum(s_an.y));\n"
    "    if (sid == 0u) { red_s[sg] = rbg; red_s[8u + sg] = ran; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 tbg = float2(0.0f), tan = float2(0.0f);\n"
    "        for (uint i = 0u; i < 8u; i++) {\n"
    "            tbg = df_add(tbg, red_s[i]);\n"
    "            tan = df_add(tan, red_s[8u + i]);\n"
    "        }\n"
    "        st->s0_hi = tbg.x; st->s0_lo = tbg.y;\n"
    "        st->s1_hi = tan.x; st->s1_lo = tan.y;\n"
    "        st->s2_hi = gma; st->s2_lo = 0.0f;\n"
    "        st->scale0 = sc_b; st->scale1 = sc_a;\n"
    "        if (P.write_sum != 0u) {\n"
    "            sum_out[0] = ((tbg.x + tbg.y) / (float)P.g_cnt) * sc_b * sc_b;\n"
    "            sum_out[1] = ((tan.x + tan.y) / (float)P.g_cnt) * sc_a * sc_a;\n"
    "            sum_out[2] = gma;\n"
    "            sum_out[3] = (isfinite(gmb) && isfinite(gma)) ? 0.0f : 1.0f;\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Pipeline States (ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

typedef struct gfd_gpu_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    id<MTLBuffer> tw_c2c;
    id<MTLBuffer> ro_dummy;
    uint32_t tw_off[13]; // p = 4..12 -> offset in complex pairs

    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> sht_fwd_fft;
    id<MTLComputePipelineState> sht_fwd_leg_mma;
    id<MTLComputePipelineState> sht_fwd_leg_small;
    id<MTLComputePipelineState> sht_inv_leg_mma;
    id<MTLComputePipelineState> sht_inv_fft;
    id<MTLComputePipelineState> sht_summary;

    id<MTLComputePipelineState> swe_init_pack;
    id<MTLComputePipelineState> swe_zero_dc;
    id<MTLComputePipelineState> swe_inv_leg;
    id<MTLComputePipelineState> swe_inv_fft;
    id<MTLComputePipelineState> swe_flux_fwd_fft;
    id<MTLComputePipelineState> swe_fwd_leg;
    id<MTLComputePipelineState> swe_rk4_upd;
    id<MTLComputePipelineState> swe_si_upd;
    id<MTLComputePipelineState> swe_final_unpack;
    id<MTLComputePipelineState> swe_summary;

    id<MTLComputePipelineState> semilag_validate;
    id<MTLComputePipelineState> semilag_step;
    id<MTLComputePipelineState> semilag_summary;

    id<MTLComputePipelineState> baro_validate;
    id<MTLComputePipelineState> baro_hydro;
    id<MTLComputePipelineState> baro_adv_thomas;
    id<MTLComputePipelineState> baro_summary;

    id<MTLComputePipelineState> letkf_k32;
    id<MTLComputePipelineState> letkf_k64;
    id<MTLComputePipelineState> letkf_summary;

    struct gfd_gpu_cache *next;
} gfd_gpu_cache;

static pthread_mutex_t g_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static gfd_gpu_cache *g_cache_head = NULL;

static void free_gfd_cache(gfd_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    c->tw_c2c = nil;
    c->ro_dummy = nil;
    c->zero_u32 = nil;
    c->sht_fwd_fft = nil;
    c->sht_fwd_leg_mma = nil;
    c->sht_fwd_leg_small = nil;
    c->sht_inv_leg_mma = nil;
    c->sht_inv_fft = nil;
    c->sht_summary = nil;
    c->swe_init_pack = nil;
    c->swe_zero_dc = nil;
    c->swe_inv_leg = nil;
    c->swe_inv_fft = nil;
    c->swe_flux_fwd_fft = nil;
    c->swe_fwd_leg = nil;
    c->swe_rk4_upd = nil;
    c->swe_si_upd = nil;
    c->swe_final_unpack = nil;
    c->swe_summary = nil;
    c->semilag_validate = nil;
    c->semilag_step = nil;
    c->semilag_summary = nil;
    c->baro_validate = nil;
    c->baro_hydro = nil;
    c->baro_adv_thomas = nil;
    c->baro_summary = nil;
    c->letkf_k32 = nil;
    c->letkf_k64 = nil;
    c->letkf_summary = nil;
    free(c);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal kernel %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "PSO %s failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static gfd_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_cache_lock);
    for (gfd_gpu_cache *it = g_cache_head; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_cache_lock);
            return it;
        }
    }
    pthread_mutex_unlock(&g_cache_lock);

    NSString *src = [NSString stringWithFormat:@"%s\n%s\n%s", kGfdMslPart1,
                                               kGfdMslPart2, kGfdMslPart3];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "gfd MSL compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        return NULL;
    }

    gfd_gpu_cache *c = (gfd_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msg_sz, "out of memory for gfd pipeline cache");
        return NULL;
    }
    c->registry_id = rid;
    c->lib = lib;

    c->tw_c2c = [dev newBufferWithLength:(size_t)GFD_TW_TOTAL * 2u * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    c->ro_dummy = [dev newBufferWithLength:64u
                                   options:MTLResourceStorageModeShared];
    if (c->tw_c2c == nil || c->ro_dummy == nil) {
        set_msg(msg, msg_sz, "failed to allocate gfd constant buffers");
        free_gfd_cache(c);
        return NULL;
    }
    memset(c->ro_dummy.contents, 0, 64u);
    float *tw = (float *)c->tw_c2c.contents;
    uint32_t off = 0u;
    for (uint32_t p = 4u; p <= 12u; p++) {
        uint32_t n = 1u << p;
        c->tw_off[p] = off;
        for (uint32_t k = 0u; k < n; k++) {
            double ang = -GFD_GPU_TWO_PI * (double)k / (double)n;
            tw[(size_t)(off + k) * 2u + 0u] = (float)cos(ang);
            tw[(size_t)(off + k) * 2u + 1u] = (float)sin(ang);
        }
        off += n;
    }

    #define BUILD_PSO(FIELD, NAME)                                             \
        do {                                                                   \
            c->FIELD = make_pso(dev, lib, @(NAME), msg, msg_sz);               \
            if (c->FIELD == nil) {                                             \
                free_gfd_cache(c);                                             \
                return NULL;                                                   \
            }                                                                  \
        } while (0)

    BUILD_PSO(zero_u32, "gfd_zero_u32");
    BUILD_PSO(sht_fwd_fft, "gfd_sht_fwd_fft");
    BUILD_PSO(sht_fwd_leg_mma, "gfd_sht_fwd_leg_mma");
    BUILD_PSO(sht_fwd_leg_small, "gfd_sht_fwd_leg_small");
    BUILD_PSO(sht_inv_leg_mma, "gfd_sht_inv_leg_mma");
    BUILD_PSO(sht_inv_fft, "gfd_sht_inv_fft");
    BUILD_PSO(sht_summary, "gfd_sht_summary");

    BUILD_PSO(swe_init_pack, "gfd_swe_init_pack");
    BUILD_PSO(swe_zero_dc, "gfd_swe_zero_dc");
    BUILD_PSO(swe_inv_leg, "gfd_swe_inv_leg");
    BUILD_PSO(swe_inv_fft, "gfd_swe_inv_fft");
    BUILD_PSO(swe_flux_fwd_fft, "gfd_swe_flux_fwd_fft");
    BUILD_PSO(swe_fwd_leg, "gfd_swe_fwd_leg");
    BUILD_PSO(swe_rk4_upd, "gfd_swe_rk4_upd");
    BUILD_PSO(swe_si_upd, "gfd_swe_si_upd");
    BUILD_PSO(swe_final_unpack, "gfd_swe_final_unpack");
    BUILD_PSO(swe_summary, "gfd_swe_summary");

    BUILD_PSO(semilag_validate, "gfd_semilag_validate");
    BUILD_PSO(semilag_step, "gfd_semilag_step");
    BUILD_PSO(semilag_summary, "gfd_semilag_summary");

    BUILD_PSO(baro_validate, "gfd_baro_validate");
    BUILD_PSO(baro_hydro, "gfd_baro_hydro");
    BUILD_PSO(baro_adv_thomas, "gfd_baro_adv_thomas");
    BUILD_PSO(baro_summary, "gfd_baro_summary");

    BUILD_PSO(letkf_k32, "gfd_letkf_k32");
    BUILD_PSO(letkf_k64, "gfd_letkf_k64");
    BUILD_PSO(letkf_summary, "gfd_letkf_summary");
    #undef BUILD_PSO

    pthread_mutex_lock(&g_cache_lock);
    for (gfd_gpu_cache *it = g_cache_head; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_cache_lock);
            free_gfd_cache(c);
            return it;
        }
    }
    c->next = g_cache_head;
    g_cache_head = c;
    pthread_mutex_unlock(&g_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers!)
// ---------------------------------------------------------------------------

enum {
    GFD_SC_A0 = 0, // fe / pack3 / ping-pong A
    GFD_SC_A1 = 1, // fo / phys4 / ping-pong B
    GFD_SC_A2 = 2, // spec_cur / phi / col_vars
    GFD_SC_A3 = 3, // spec_tmp / w
    GFD_SC_A4 = 4, // k1 / u_sc
    GFD_SC_A5 = 5, // k2 / v_sc
    GFD_SC_A6 = 6, // k3 / t_sc
    GFD_SC_A7 = 7, // k4 / eta_sc
    GFD_SC_DUMMY_W = 8,
    GFD_SC_PRIV_N = 9,

    GFD_SC_SH_STATE = 0,
    GFD_SC_SH_GL = 1,
    GFD_SC_SH_AUX = 2, // l_idx / baro_th / swe_l_tbl
    GFD_SC_SH_AUX2 = 3,
    GFD_SC_SH_PP0 = 4, // shared ping-pong for multi-step HETERO
    GFD_SC_SH_PP1 = 5,
    GFD_SC_SH_PP2 = 6,
    GFD_SC_SH_PP3 = 7,
    GFD_SC_SH_PP4 = 8,
    GFD_SC_SH_PP5 = 9,
    GFD_SC_SH_REC = 10, // host-precomputed 48-bit (a_next, b_next, c_prev) for SWE
    GFD_SC_SH_N = 11
};

@interface BmGfdScratch : NSObject {
  @public
    id<MTLBuffer> _priv[GFD_SC_PRIV_N];
    id<MTLBuffer> _sh[GFD_SC_SH_N];
    uint32_t _gl_nlat;
    uint32_t _gl_lmax;
    uint32_t _lidx_lmax;
    uint32_t _rec_lmax;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmGfdScratch
@end

static int ensure_priv(BmGfdScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_priv[slot] != nil && sc->_priv[slot].length >= bytes) return 1;
    sc->_priv[slot] = [dev newBufferWithLength:bytes
                                       options:MTLResourceStorageModePrivate];
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmGfdScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_sh[slot] != nil && sc->_sh[slot].length >= bytes) return 1;
    sc->_sh[slot] = [dev newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
    return sc->_sh[slot] != nil;
}

static int ensure_gl_tbl(BmGfdScratch *sc, id<MTLDevice> dev, uint32_t n_lat,
                         uint32_t l_max)
{
    if (!ensure_sh(sc, dev, GFD_SC_SH_GL, sizeof(gpu_gfd_gl_tbl))) return 0;
    if (sc->_gl_nlat == n_lat && sc->_gl_lmax >= l_max) return 1;
    gpu_gfd_gl_tbl *tbl = (gpu_gfd_gl_tbl *)sc->_sh[GFD_SC_SH_GL].contents;
    if (bm_gfd_build_sht_gpu_tables(n_lat, l_max, tbl->mu, tbl->mu_df, tbl->w,
                                    tbl->inv_sin2, tbl->log2_sin_df,
                                    tbl->log2_cm_df) != BM_OK) {
        return 0;
    }
    sc->_gl_nlat = n_lat;
    sc->_gl_lmax = l_max;
    return 1;
}

static int ensure_l_idx(BmGfdScratch *sc, id<MTLDevice> dev, uint32_t l_max)
{
    const uint64_t n_spec = bm_gfd_sht_n_spec(l_max);
    if (!ensure_sh(sc, dev, GFD_SC_SH_AUX, (size_t)n_spec * sizeof(uint16_t))) {
        return 0;
    }
    if (sc->_lidx_lmax == l_max) return 1;
    uint16_t *li = (uint16_t *)sc->_sh[GFD_SC_SH_AUX].contents;
    for (uint32_t m = 0u; m <= l_max; m++) {
        uint64_t base = bm_gfd_sht_idx(l_max, m, m);
        for (uint32_t l = m; l <= l_max; l++) {
            li[base + (l - m)] = (uint16_t)l;
        }
    }
    sc->_lidx_lmax = l_max;
    return 1;
}

static int ensure_rec_tbl(BmGfdScratch *sc, id<MTLDevice> dev, uint32_t l_max)
{
    const uint64_t n_spec = bm_gfd_sht_n_spec(l_max);
    if (!ensure_sh(sc, dev, GFD_SC_SH_REC,
                   (size_t)n_spec * 6u * sizeof(float))) {
        return 0;
    }
    if (sc->_rec_lmax == l_max) return 1;
    float *rt = (float *)sc->_sh[GFD_SC_SH_REC].contents;
    for (uint32_t m = 0u; m <= l_max; m++) {
        uint64_t base = bm_gfd_sht_idx(l_max, m, m);
        double md = (double)m, m2 = md * md;
        for (uint32_t l = m; l <= l_max; l++) {
            uint64_t mode = base + (l - m);
            double ld = (double)l, l2 = ld * ld;
            double lp1 = ld + 1.0, lp1_2 = lp1 * lp1;
            double an = sqrt((4.0 * lp1_2 - 1.0) / (lp1_2 - m2));
            double bn = (l > m)
                            ? sqrt(((2.0 * lp1 + 1.0) * (l2 - m2)) /
                                   ((2.0 * lp1 - 3.0) * (lp1_2 - m2)))
                            : 0.0;
            double cp = (l > m)
                            ? ((2.0 * ld + 1.0) *
                               sqrt((l2 - m2) / (4.0 * l2 - 1.0)))
                            : 0.0;
            float *dst = rt + (size_t)mode * 6u;
            dst[0] = (float)an;
            dst[1] = (float)(an - (double)dst[0]);
            dst[2] = (float)bn;
            dst[3] = (float)(bn - (double)dst[2]);
            dst[4] = (float)cp;
            dst[5] = (float)(cp - (double)dst[4]);
        }
    }
    sc->_rec_lmax = l_max;
    return 1;
}

@interface BmGfdScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGfdScratch *> *_slots;
}
- (BmGfdScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGfdScratch *)sc;
@end

@implementation BmGfdScratchPool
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
- (BmGfdScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmGfdScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmGfdScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmGfdScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmGfdScratch *)sc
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
    GFD_OP_SHT_FWD = 0,
    GFD_OP_SHT_INV = 1,
    GFD_OP_SEMILAG = 2,
    GFD_OP_BARO = 3,
    GFD_OP_LETKF = 4,
    GFD_OP_COUNT = 5
};

typedef struct gfd_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} gfd_hetero_state;

struct bm_gpu_gfd {
    bm_gfd_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    gfd_gpu_cache *cache;
    BmGfdScratch *sync_scratch;
    BmGfdScratchPool *encode_pool;
    float user_split_frac;
    gfd_hetero_state hetero[GFD_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_gfd_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static gfd_gpu_cache *lazy_cache_build(bm_gpu_gfd *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    gfd_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_gfd_build_lock);
    if (c->cache == NULL) {
        gfd_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    gfd_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_gfd_build_lock);
    return out;
}

static gfd_gpu_cache *lazy_cache_get(const bm_gpu_gfd *ctx_in)
{
    return lazy_cache_build((bm_gpu_gfd *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_gfd *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + GFD_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_gfd *eng,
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
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    if (a != BM_OK) return a;
    return b;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * GFD_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GFD_HETERO_RATE_WEIGHT * cur +
                (1.0 - GFD_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > GFD_HETERO_OH_CAP_NS) ns = GFD_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_gfd *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    gfd_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < GFD_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_gfd *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    gfd_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = GFD_HETERO_MIN_FRAC;
                return GFD_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < GFD_HETERO_MIN_FRAC) f = GFD_HETERO_MIN_FRAC;
        if (f > GFD_HETERO_MAX_FRAC) f = GFD_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= GFD_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)GFD_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 0ull;
}

static void hetero_record(bm_gpu_gfd *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) return;
    gfd_hetero_state *tr = &eng->hetero[op];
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

static void hetero_record_cpu_only(bm_gpu_gfd *eng, int op, uint64_t key,
                                   double cpu_work, uint64_t cpu_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    gfd_hetero_state *tr = &eng->hetero[op];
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

static int hetero_prefer_gpu_only(bm_gpu_gfd *eng, int op, uint64_t key,
                                  uint32_t total, uint32_t split,
                                  double total_work)
{
    if (eng->user_split_frac > 0.0f || split == 0u || split >= total) return 0;
    const gfd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key || tr->recal != 0u || tr->calls < 2u) return 0;
    if (tr->gpu_rate <= 0.0 || tr->cpu_rate <= 0.0) return 0;
    const double t_gpu_all = total_work / tr->gpu_rate + tr->gpu_launch_ns;
    const double cpu_rem =
        total_work * ((double)(total - split) / (double)total);
    const double t_cpu_rem = cpu_rem / tr->cpu_rate;
    return (t_cpu_rem > t_gpu_all * 1.02) ? 1 : 0;
}

static void hetero_record_gpu_only(bm_gpu_gfd *eng, int op, uint64_t key,
                                   double gpu_work, uint64_t gpu_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    gfd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
    }
    tr->calls++;
    tr->recal = ((tr->calls & 63u) == 0u) ? 1u : 0u;
    if (gpu_ns > 0ull && gpu_work > 0.0) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
    }
}

static uint32_t split_items_step(uint32_t total, double frac, uint64_t step)
{
    if (total <= 1u || frac <= 0.0 || step == 0ull || step >= (uint64_t)total) {
        return 0u;
    }
    uint64_t want = (uint64_t)llround((double)total * frac);
    uint64_t al = ((want + step / 2ull) / step) * step;
    if (al == 0ull) al = step;
    if (al >= (uint64_t)total) al = (((uint64_t)total - 1ull) / step) * step;
    return (uint32_t)al;
}

static void enc_zero_state(id<MTLComputeCommandEncoder> enc, gfd_gpu_cache *c,
                           id<MTLBuffer> state_buf)
{
    const uint32_t cnt = (uint32_t)(sizeof(gpu_gfd_state) / sizeof(uint32_t));
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:state_buf offset:0u atIndex:0u];
    [enc setBytes:&cnt length:sizeof cnt atIndex:1u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

bm_status bm_gpu_gfd_create(void *device, void *queue, bm_gfd_mode mode,
                            bm_gpu_gfd **out, char *message,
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
        BmGfdScratch *sync_sc = [[BmGfdScratch alloc] init];
        BmGfdScratchPool *pool = [[BmGfdScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_gfd *eng = (bm_gpu_gfd *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_gfd");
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
    if (mode != BM_GFD_CPU && mode != BM_GFD_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_gfd_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_gfd_free(bm_gpu_gfd *ctx)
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

bm_status bm_gpu_gfd_set_split(bm_gpu_gfd *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) {
        memset(ctx->hetero, 0, sizeof ctx->hetero);
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB & Range Encoders (Validate + Scratch Before Encoder!)
// ---------------------------------------------------------------------------

static bm_status encode_sht_fwd_range(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_sht_desc *desc, uint32_t b_start,
    uint32_t b_cnt, id<MTLBuffer> grid_in, size_t grid_off,
    id<MTLBuffer> alm_out, size_t alm_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_summary, int zero_on_gpu)
{
    uint32_t r_tg = 1u, t_row = 256u;
    fft_lon_cfg(desc->n_lon, &r_tg, &t_row);
    const uint32_t fft_T = r_tg * t_row;
    const uint32_t use_mma = (b_cnt >= 4u) ? 1u : 0u;
    const uint32_t cols_pad =
        use_mma ? ((b_cnt * 2u + 15u) & ~15u) : ((b_cnt * 2u + 7u) & ~7u);
    const uint32_t tc = 16u;

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->sht_fwd_fft, fft_T);
    if (st == BM_OK) {
        st = check_pso_tg(use_mma ? c->sht_fwd_leg_mma : c->sht_fwd_leg_small,
                          128u);
    }
    if (st == BM_OK && want_summary) st = check_pso_tg(c->sht_summary, GFD_RED_TG);
    if (st != BM_OK) return st;

    const uint32_t n_half = (desc->n_lat + 1u) / 2u;
    const size_t f_bytes =
        (size_t)(desc->l_max + 1u) * (size_t)n_half * (size_t)cols_pad * sizeof(float);
    if (!ensure_priv(sc, dev, GFD_SC_A0, f_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_A1, f_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state)) ||
        !ensure_gl_tbl(sc, dev, desc->n_lat, desc->l_max)) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[GFD_SC_SH_STATE]);

    const uint32_t p_lon = (uint32_t)__builtin_ctz(desc->n_lon);
    gpu_sht_p p = {0};
    p.batch = desc->batch;
    p.l_max = desc->l_max;
    p.n_lat = desc->n_lat;
    p.n_lon = desc->n_lon;
    p.b_start = b_start;
    p.b_cnt = b_cnt;
    p.n_half = n_half;
    p.has_eq = (desc->n_lat & 1u) != 0u ? 1u : 0u;
    p.n_spec = (uint32_t)bm_gfd_sht_n_spec(desc->l_max);
    p.cols_pad = cols_pad;
    p.tw_off = c->tw_off[p_lon];
    p.r_tg = r_tg;
    p.log2_nlon = p_lon;
    p.tc = tc;
    p.write_sum = sum_buf != nil ? 1u : 0u;
    p.pad0 = 0u; // 0 = fwd
    p.scale_lon = (float)(GFD_GPU_TWO_PI / (double)desc->n_lon);

    [enc setComputePipelineState:c->sht_fwd_fft];
    [enc setBuffer:grid_in offset:grid_off atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
    [enc setBytes:&p length:sizeof p atIndex:6u];
    [enc setThreadgroupMemoryLength:(size_t)r_tg * desc->n_lon * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, b_cnt, 1u)
        threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

    if (use_mma) {
        [enc setComputePipelineState:c->sht_fwd_leg_mma];
        [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
        [enc setBuffer:alm_out offset:alm_off atIndex:2u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&p length:sizeof p atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(desc->l_max + 1u,
                                              (cols_pad + tc - 1u) / tc, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->sht_fwd_leg_small];
        [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
        [enc setBuffer:alm_out offset:alm_off atIndex:2u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&p length:sizeof p atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(desc->l_max + 1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (want_summary) {
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[GFD_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->sht_summary];
        [enc setBuffer:alm_out offset:alm_off atIndex:0u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:2u];
        [enc setBuffer:sb offset:so atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GFD_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sht_inv_range(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_sht_desc *desc, uint32_t b_start,
    uint32_t b_cnt, id<MTLBuffer> alm_in, size_t alm_off,
    id<MTLBuffer> grid_out, size_t grid_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_summary, int zero_on_gpu)
{
    uint32_t r_tg = 1u, t_row = 256u;
    fft_lon_cfg(desc->n_lon, &r_tg, &t_row);
    const uint32_t fft_T = r_tg * t_row;
    const uint32_t cols_pad = ((b_cnt * 2u + 15u) & ~15u);
    const uint32_t tc = 16u;

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->sht_inv_leg_mma, 128u);
    if (st == BM_OK) st = check_pso_tg(c->sht_inv_fft, fft_T);
    if (st == BM_OK && want_summary) st = check_pso_tg(c->sht_summary, GFD_RED_TG);
    if (st != BM_OK) return st;

    const uint32_t n_half = (desc->n_lat + 1u) / 2u;
    const size_t f_bytes =
        (size_t)(desc->l_max + 1u) * (size_t)n_half * (size_t)cols_pad * sizeof(float);
    if (!ensure_priv(sc, dev, GFD_SC_A0, f_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_A1, f_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state)) ||
        !ensure_gl_tbl(sc, dev, desc->n_lat, desc->l_max)) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[GFD_SC_SH_STATE]);

    const uint32_t p_lon = (uint32_t)__builtin_ctz(desc->n_lon);
    gpu_sht_p p = {0};
    p.batch = desc->batch;
    p.l_max = desc->l_max;
    p.n_lat = desc->n_lat;
    p.n_lon = desc->n_lon;
    p.b_start = b_start;
    p.b_cnt = b_cnt;
    p.n_half = n_half;
    p.has_eq = (desc->n_lat & 1u) != 0u ? 1u : 0u;
    p.n_spec = (uint32_t)bm_gfd_sht_n_spec(desc->l_max);
    p.cols_pad = cols_pad;
    p.tw_off = c->tw_off[p_lon];
    p.r_tg = r_tg;
    p.log2_nlon = p_lon;
    p.tc = tc;
    p.write_sum = sum_buf != nil ? 1u : 0u;
    p.pad0 = 1u; // 1 = inv
    p.scale_lon = (float)(GFD_GPU_TWO_PI / (double)desc->n_lon);

    [enc setComputePipelineState:c->sht_inv_leg_mma];
    [enc setBuffer:alm_in offset:alm_off atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&p length:sizeof p atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(desc->l_max + 1u,
                                          (n_half + 127u) / 128u,
                                          (cols_pad + 15u) / 16u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->sht_inv_fft];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
    [enc setBuffer:grid_out offset:grid_off atIndex:2u];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&p length:sizeof p atIndex:5u];
    [enc setThreadgroupMemoryLength:(size_t)r_tg * desc->n_lon * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, b_cnt, 1u)
        threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

    if (want_summary) {
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[GFD_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->sht_summary];
        [enc setBuffer:grid_out offset:grid_off atIndex:0u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:2u];
        [enc setBuffer:sb offset:so atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GFD_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static void swe_enc_rhs(id<MTLComputeCommandEncoder> enc, gfd_gpu_cache *c,
                        BmGfdScratch *sc, gpu_swe_p *p, uint32_t fft_T,
                        id<MTLBuffer> spec_in, id<MTLBuffer> dspec_out,
                        uint32_t include_linear)
{
    p->include_linear = include_linear;
    const uint32_t n_half = p->n_half;
    const uint32_t r_tg = p->r_tg;

    // 1. Inverse vector Legendre (4 fields -> fe, fo [m, j, 8])
    [enc setComputePipelineState:c->swe_inv_leg];
    [enc setBuffer:spec_in offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_REC] offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
    [enc setBytes:p length:sizeof *p atIndex:6u];
    [enc dispatchThreadgroups:MTLSizeMake(p->l_max + 1u, (n_half + 63u) / 64u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    // 2. Inverse FFT of 4 fields -> phys4 (stored in GFD_SC_A7!)
    [enc setComputePipelineState:c->swe_inv_fft];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:2u];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:p length:sizeof *p atIndex:5u];
    [enc setThreadgroupMemoryLength:(size_t)r_tg * p->n_lon * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, 4u, 1u)
        threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

    // 3. Fused nonlinear flux + forward weighted FFT of 5 fields -> fe5, fo5
    [enc setComputePipelineState:c->swe_flux_fwd_fft];
    [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
    [enc setBytes:p length:sizeof *p atIndex:6u];
    [enc setThreadgroupMemoryLength:(size_t)r_tg * p->n_lon * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, 5u, 1u)
        threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

    // 4. Forward curl/div/scalar Legendre projection -> dspec_out
    [enc setComputePipelineState:c->swe_fwd_leg];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
    [enc setBuffer:spec_in offset:0u atIndex:2u];
    [enc setBuffer:dspec_out offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_REC] offset:0u atIndex:5u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:6u];
    [enc setBytes:p length:sizeof *p atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(p->l_max + 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

static bm_status encode_swe_cb(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_swe_desc *desc, id<MTLBuffer> z_in,
    size_t zi_off, id<MTLBuffer> d_in, size_t di_off, id<MTLBuffer> p_in,
    size_t pi_off, id<MTLBuffer> z_out, size_t zo_off, id<MTLBuffer> d_out,
    size_t do_off, id<MTLBuffer> p_out, size_t po_off, id<MTLBuffer> u_out,
    size_t uo_off, id<MTLBuffer> v_out, size_t vo_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_summary, int zero_on_gpu)
{
    uint32_t r_tg = 1u, t_row = 256u;
    fft_lon_cfg(desc->n_lon, &r_tg, &t_row);
    const uint32_t fft_T = r_tg * t_row;

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->swe_init_pack, 256u);
    if (st == BM_OK) st = check_pso_tg(c->swe_zero_dc, 32u);
    if (st == BM_OK) st = check_pso_tg(c->sht_fwd_fft, fft_T);
    if (st == BM_OK) st = check_pso_tg(c->sht_fwd_leg_small, 128u);
    if (st == BM_OK) st = check_pso_tg(c->sht_inv_leg_mma, 128u);
    if (st == BM_OK) st = check_pso_tg(c->sht_inv_fft, fft_T);
    if (st == BM_OK) st = check_pso_tg(c->swe_inv_leg, 64u);
    if (st == BM_OK) st = check_pso_tg(c->swe_inv_fft, fft_T);
    if (st == BM_OK) st = check_pso_tg(c->swe_flux_fwd_fft, fft_T);
    if (st == BM_OK) st = check_pso_tg(c->swe_fwd_leg, 128u);
    if (st == BM_OK) st = check_pso_tg(c->swe_rk4_upd, 256u);
    if (st == BM_OK) st = check_pso_tg(c->swe_si_upd, 256u);
    if (st == BM_OK) st = check_pso_tg(c->swe_final_unpack, 256u);
    if (st == BM_OK && want_summary) st = check_pso_tg(c->swe_summary, GFD_RED_TG);
    if (st != BM_OK) return st;

    const uint32_t n_half = (desc->n_lat + 1u) / 2u;
    const uint64_t n_spec = bm_gfd_sht_n_spec(desc->l_max);
    const size_t n_pts = (size_t)desc->n_lat * (size_t)desc->n_lon;
    const size_t fe_bytes =
        (size_t)(desc->l_max + 1u) * (size_t)n_half * 10u * sizeof(float);
    const size_t spec3_bytes = 3u * (size_t)n_spec * 2u * sizeof(float);
    const size_t phys4_bytes = 4u * n_pts * sizeof(float);

    // Note: in RK4, k4 can share GFD_SC_A4? No, we need k1,k2,k3,k4 simultaneously
    // for stage 4, so allocate k1..k4 packed in GFD_SC_A4..A6? Let's pack k1+k2
    // in A4, k3+k4 in A5, and pack3 in A6, phys4 in A7!
    if (!ensure_priv(sc, dev, GFD_SC_A0, fe_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_A1, fe_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_A2, spec3_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_A3, spec3_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_A4, spec3_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_A5, spec3_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_A6, spec3_bytes * 2u) ||
        !ensure_priv(sc, dev, GFD_SC_A7, phys4_bytes) ||
        !ensure_priv(sc, dev, GFD_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state)) ||
        !ensure_gl_tbl(sc, dev, desc->n_lat, desc->l_max) ||
        !ensure_l_idx(sc, dev, desc->l_max) ||
        !ensure_rec_tbl(sc, dev, desc->l_max) ||
        !ensure_sh(sc, dev, GFD_SC_SH_AUX2, sizeof(gpu_swe_l_tbl))) {
        return BM_ERR_MEMORY;
    }

    // Populate per-degree hyperdiffusion / semi-implicit table
    gpu_swe_l_tbl *ltbl = (gpu_swe_l_tbl *)sc->_sh[GFD_SC_SH_AUX2].contents;
    const double R = (double)desc->radius;
    const double dt = (double)desc->dt;
    const double nu = (double)desc->hyperdiff_nu;
    const double pbar = (double)desc->phi_bar;
    for (uint32_t l = 0u; l <= desc->l_max; l++) {
        double lap = (double)l * (double)(l + 1u) / (R * R);
        ltbl->lap_l[l] = (float)lap;
        double hyp = nu * lap * lap;
        ltbl->damp_half[l] = (nu > 0.0) ? (float)exp(-0.5 * dt * hyp) : 1.0f;
        ltbl->damp_full[l] = (nu > 0.0) ? (float)exp(-dt * hyp) : 1.0f;
        ltbl->si_inv[l] = (float)(1.0 / (1.0 + 0.25 * dt * dt * pbar * lap));
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[GFD_SC_SH_STATE]);

    const uint32_t p_lon = (uint32_t)__builtin_ctz(desc->n_lon);
    gpu_swe_p sp = {0};
    sp.l_max = desc->l_max;
    sp.n_lat = desc->n_lat;
    sp.n_lon = desc->n_lon;
    sp.n_half = n_half;
    sp.has_eq = (desc->n_lat & 1u) != 0u ? 1u : 0u;
    sp.n_spec = (uint32_t)n_spec;
    sp.tw_off = c->tw_off[p_lon];
    sp.r_tg = r_tg;
    sp.log2_nlon = p_lon;
    sp.want_uv = (u_out != nil) ? 1u : 0u;
    sp.write_sum = (sum_buf != nil) ? 1u : 0u;
    sp.dt = desc->dt;
    sp.radius = desc->radius;
    sp.inv_R = 1.0f / desc->radius;
    sp.inv_R2 = sp.inv_R * sp.inv_R;
    sp.omega = desc->omega;
    sp.phi_bar = desc->phi_bar;
    sp.hyperdiff_nu = desc->hyperdiff_nu;
    sp.scale_lon = (float)(GFD_GPU_TWO_PI / (double)desc->n_lon);

    // 1. Validate inputs + pack (zeta_in, div_in, phi_in - phi_bar) into A7 (first 3 planes)
    [enc setComputePipelineState:c->swe_init_pack];
    [enc setBuffer:z_in offset:zi_off atIndex:0u];
    [enc setBuffer:d_in offset:di_off atIndex:1u];
    [enc setBuffer:p_in offset:pi_off atIndex:2u];
    [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&sp length:sizeof sp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake((n_pts + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 2. Initial forward SHT of 3 fields (A7 -> A2 = s_cur)
    gpu_sht_p shp = {0};
    shp.batch = 3u;
    shp.l_max = desc->l_max;
    shp.n_lat = desc->n_lat;
    shp.n_lon = desc->n_lon;
    shp.b_start = 0u;
    shp.b_cnt = 3u;
    shp.n_half = n_half;
    shp.has_eq = sp.has_eq;
    shp.n_spec = (uint32_t)n_spec;
    shp.cols_pad = 8u;
    shp.tw_off = sp.tw_off;
    shp.r_tg = r_tg;
    shp.log2_nlon = p_lon;
    shp.tc = 8u;
    shp.scale_lon = sp.scale_lon;

    [enc setComputePipelineState:c->sht_fwd_fft];
    [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
    [enc setBytes:&shp length:sizeof shp atIndex:6u];
    [enc setThreadgroupMemoryLength:(size_t)r_tg * desc->n_lon * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, 3u, 1u)
        threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

    [enc setComputePipelineState:c->sht_fwd_leg_small];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A2] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&shp length:sizeof shp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(desc->l_max + 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->swe_zero_dc];
    [enc setBuffer:sc->_priv[GFD_SC_A2] offset:0u atIndex:0u];
    [enc setBytes:&sp length:sizeof sp atIndex:1u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    // 3. Multi-step spectral time integration inside ONE command buffer
    const size_t s2 = (size_t)n_spec * 2u;
    const MTLSize upd_grid = MTLSizeMake((s2 + 255u) / 256u, 1u, 1u);
    const MTLSize upd_tg = MTLSizeMake(256u, 1u, 1u);
    id<MTLBuffer> b_cur = sc->_priv[GFD_SC_A2];
    id<MTLBuffer> b_tmp = sc->_priv[GFD_SC_A3];
    id<MTLBuffer> b_k1 = sc->_priv[GFD_SC_A4];
    id<MTLBuffer> b_k2 = sc->_priv[GFD_SC_A5];
    id<MTLBuffer> b_k34 = sc->_priv[GFD_SC_A6]; // k3 at 0, k4 at spec3_bytes

    for (uint32_t step = 0u; step < desc->n_steps; step++) {
        if (desc->scheme == BM_GFD_SWE_RK4) {
            // Stage 1: k1 = RHS(cur), tmp = cur + 0.5*dt*k1
            swe_enc_rhs(enc, c, sc, &sp, fft_T, b_cur, b_k1, 1u);
            sp.stage = 1u;
            [enc setComputePipelineState:c->swe_rk4_upd];
            [enc setBuffer:b_cur offset:0u atIndex:0u];
            [enc setBuffer:b_tmp offset:0u atIndex:1u];
            [enc setBuffer:b_k1 offset:0u atIndex:2u];
            [enc setBuffer:b_k2 offset:0u atIndex:3u];
            [enc setBuffer:b_k34 offset:0u atIndex:4u];
            [enc setBuffer:b_k34 offset:spec3_bytes atIndex:5u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX] offset:0u atIndex:6u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX2] offset:0u atIndex:7u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:8u];
            [enc setBytes:&sp length:sizeof sp atIndex:9u];
            [enc dispatchThreadgroups:upd_grid threadsPerThreadgroup:upd_tg];

            // Stage 2: k2 = RHS(tmp)
            swe_enc_rhs(enc, c, sc, &sp, fft_T, b_tmp, b_k2, 1u);
            sp.stage = 2u;
            [enc setComputePipelineState:c->swe_rk4_upd];
            [enc setBuffer:b_cur offset:0u atIndex:0u];
            [enc setBuffer:b_tmp offset:0u atIndex:1u];
            [enc setBuffer:b_k1 offset:0u atIndex:2u];
            [enc setBuffer:b_k2 offset:0u atIndex:3u];
            [enc setBuffer:b_k34 offset:0u atIndex:4u];
            [enc setBuffer:b_k34 offset:spec3_bytes atIndex:5u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX] offset:0u atIndex:6u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX2] offset:0u atIndex:7u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:8u];
            [enc setBytes:&sp length:sizeof sp atIndex:9u];
            [enc dispatchThreadgroups:upd_grid threadsPerThreadgroup:upd_tg];

            // Stage 3: k3 = RHS(tmp) -> b_k34 offset 0
            swe_enc_rhs(enc, c, sc, &sp, fft_T, b_tmp, b_k34, 1u);
            sp.stage = 3u;
            [enc setComputePipelineState:c->swe_rk4_upd];
            [enc setBuffer:b_cur offset:0u atIndex:0u];
            [enc setBuffer:b_tmp offset:0u atIndex:1u];
            [enc setBuffer:b_k1 offset:0u atIndex:2u];
            [enc setBuffer:b_k2 offset:0u atIndex:3u];
            [enc setBuffer:b_k34 offset:0u atIndex:4u];
            [enc setBuffer:b_k34 offset:spec3_bytes atIndex:5u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX] offset:0u atIndex:6u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX2] offset:0u atIndex:7u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:8u];
            [enc setBytes:&sp length:sizeof sp atIndex:9u];
            [enc dispatchThreadgroups:upd_grid threadsPerThreadgroup:upd_tg];

            // Stage 4: k4 = RHS(tmp) -> b_k34 at offset spec3_bytes
            sp.include_linear = 1u;
            [enc setComputePipelineState:c->swe_inv_leg];
            [enc setBuffer:b_tmp offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_REC] offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
            [enc setBytes:&sp length:sizeof sp atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(sp.l_max + 1u, (n_half + 63u) / 64u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:c->swe_inv_fft];
            [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:2u];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
            [enc setBytes:&sp length:sizeof sp atIndex:5u];
            [enc setThreadgroupMemoryLength:(size_t)r_tg * sp.n_lon * 8u atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, 4u, 1u)
                threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

            [enc setComputePipelineState:c->swe_flux_fwd_fft];
            [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
            [enc setBytes:&sp length:sizeof sp atIndex:6u];
            [enc setThreadgroupMemoryLength:(size_t)r_tg * sp.n_lon * 8u atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, 5u, 1u)
                threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

            [enc setComputePipelineState:c->swe_fwd_leg];
            [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
            [enc setBuffer:b_tmp offset:0u atIndex:2u];
            [enc setBuffer:b_k34 offset:spec3_bytes atIndex:3u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_REC] offset:0u atIndex:5u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:6u];
            [enc setBytes:&sp length:sizeof sp atIndex:7u];
            [enc dispatchThreadgroups:MTLSizeMake(sp.l_max + 1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            sp.stage = 4u;
            [enc setComputePipelineState:c->swe_rk4_upd];
            [enc setBuffer:b_cur offset:0u atIndex:0u];
            [enc setBuffer:b_tmp offset:0u atIndex:1u];
            [enc setBuffer:b_k1 offset:0u atIndex:2u];
            [enc setBuffer:b_k2 offset:0u atIndex:3u];
            [enc setBuffer:b_k34 offset:0u atIndex:4u];
            [enc setBuffer:b_k34 offset:spec3_bytes atIndex:5u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX] offset:0u atIndex:6u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX2] offset:0u atIndex:7u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:8u];
            [enc setBytes:&sp length:sizeof sp atIndex:9u];
            [enc dispatchThreadgroups:upd_grid threadsPerThreadgroup:upd_tg];
        } else {
            // Semi-implicit 2-stage Heun + Helmholtz
            swe_enc_rhs(enc, c, sc, &sp, fft_T, b_cur, b_k1, 0u);
            sp.stage = 1u;
            [enc setComputePipelineState:c->swe_si_upd];
            [enc setBuffer:b_cur offset:0u atIndex:0u];
            [enc setBuffer:b_tmp offset:0u atIndex:1u];
            [enc setBuffer:b_k1 offset:0u atIndex:2u];
            [enc setBuffer:b_k2 offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX] offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX2] offset:0u atIndex:5u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:6u];
            [enc setBytes:&sp length:sizeof sp atIndex:7u];
            [enc dispatchThreadgroups:upd_grid threadsPerThreadgroup:upd_tg];

            swe_enc_rhs(enc, c, sc, &sp, fft_T, b_tmp, b_k2, 0u);
            sp.stage = 2u;
            [enc setComputePipelineState:c->swe_si_upd];
            [enc setBuffer:b_cur offset:0u atIndex:0u];
            [enc setBuffer:b_tmp offset:0u atIndex:1u];
            [enc setBuffer:b_k1 offset:0u atIndex:2u];
            [enc setBuffer:b_k2 offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX] offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_AUX2] offset:0u atIndex:5u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:6u];
            [enc setBytes:&sp length:sizeof sp atIndex:7u];
            [enc dispatchThreadgroups:upd_grid threadsPerThreadgroup:upd_tg];
        }
    }

    // 4. Final inverse SHT of (z_cur, d_cur, p_cur) -> pack3 in A6? Wait: A6 may be
    // smaller than 3*n_pts if l_max << n_lat; reuse A7 for phys4 and check size!
    // Even simpler: compute final inverse vector SHT -> A7 (phys4 = [zeta, phi_p, U, V])
    // AND compute final div inverse SHT -> A4? Wait: A4 is spec3_bytes; let's just
    // ensure A6 >= 3*n_pts*4! Let's check: ensure_priv(A6, max(spec3_bytes*2, 3*n_pts*4))!
    // We'll allocate A6 large enough right at the top? Wait: we already opened enc!
    // Let's check: we can run final 3-field inverse SHT into A7 (A7 is 4*n_pts*4 >= 3*n_pts*4!)
    // FIRST, unpack (zeta_out, div_out, phi_out) with want_uv = 0, and THEN if (u_out != nil || want_summary)
    // run swe_inv_leg + swe_inv_fft into A7 and unpack u_out/v_out + summary!
    // ZERO extra buffer needed!!
    [enc setComputePipelineState:c->sht_inv_leg_mma];
    [enc setBuffer:b_cur offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&shp length:sizeof shp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(desc->l_max + 1u, (n_half + 127u) / 128u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->sht_inv_fft];
    [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:2u];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&shp length:sizeof shp atIndex:5u];
    [enc setThreadgroupMemoryLength:(size_t)r_tg * desc->n_lon * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, 3u, 1u)
        threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

    gpu_swe_p sp_unp = sp;
    sp_unp.want_uv = 0u;
    id<MTLBuffer> dummy_w = sc->_priv[GFD_SC_DUMMY_W];
    [enc setComputePipelineState:c->swe_final_unpack];
    [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:1u];
    [enc setBuffer:z_out offset:zo_off atIndex:2u];
    [enc setBuffer:d_out offset:do_off atIndex:3u];
    [enc setBuffer:p_out offset:po_off atIndex:4u];
    [enc setBuffer:dummy_w offset:0u atIndex:5u];
    [enc setBuffer:dummy_w offset:0u atIndex:6u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:7u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:8u];
    [enc setBytes:&sp_unp length:sizeof sp_unp atIndex:9u];
    [enc dispatchThreadgroups:MTLSizeMake((n_pts + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (u_out != nil || want_summary) {
        // Compute final (U, V) into A7 planes 2 & 3!
        [enc setComputePipelineState:c->swe_inv_leg];
        [enc setBuffer:b_cur offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_REC] offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
        [enc setBytes:&sp length:sizeof sp atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(sp.l_max + 1u, (n_half + 63u) / 64u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        [enc setComputePipelineState:c->swe_inv_fft];
        [enc setBuffer:sc->_priv[GFD_SC_A0] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[GFD_SC_A1] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:2u];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&sp length:sizeof sp atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)r_tg * sp.n_lon * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((n_half + r_tg - 1u) / r_tg, 4u, 1u)
            threadsPerThreadgroup:MTLSizeMake(fft_T, 1u, 1u)];

        if (u_out != nil) {
            // Write u_out, v_out from phys4 (re-writing z,d,p? Wait: A7 plane 0/1 has
            // zeta and phi_p, NOT div! So only write u_out/v_out! Wait: swe_final_unpack
            // overwrites z,d,p from pack3! We MUST NOT overwrite d_out with A7 plane 1!)
            // Fix: pack z_out, d_out, p_out already written cleanly above — let's use
            // a clean flag or pass z_out/d_out/p_out as dummy? No, dummy_w is only 64 B!
            // Wait: if we make want_uv == 2 mean "only write u_out, v_out"!
            sp_unp.want_uv = 2u;
            [enc setComputePipelineState:c->swe_final_unpack];
            [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:1u];
            [enc setBuffer:z_out offset:zo_off atIndex:2u];
            [enc setBuffer:d_out offset:do_off atIndex:3u];
            [enc setBuffer:p_out offset:po_off atIndex:4u];
            [enc setBuffer:u_out offset:uo_off atIndex:5u];
            [enc setBuffer:v_out offset:vo_off atIndex:6u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:7u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:8u];
            [enc setBytes:&sp_unp length:sizeof sp_unp atIndex:9u];
            [enc dispatchThreadgroups:MTLSizeMake((n_pts + 255u) / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (want_summary) {
            id<MTLBuffer> sb = sum_buf != nil ? sum_buf : dummy_w;
            size_t so = sum_buf != nil ? sum_off : 0u;
            [enc setComputePipelineState:c->swe_summary];
            [enc setBuffer:z_out offset:zo_off atIndex:0u];
            [enc setBuffer:p_out offset:po_off atIndex:1u];
            [enc setBuffer:sc->_priv[GFD_SC_A7] offset:0u atIndex:2u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_GL] offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
            [enc setBuffer:sb offset:so atIndex:5u];
            [enc setBytes:&sp length:sizeof sp atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(GFD_RED_TG, 1u, 1u)];
        }
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_semilag_cb(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_semilag_desc *desc, id<MTLBuffer> q_in,
    size_t qi_off, id<MTLBuffer> u, size_t u_off, id<MTLBuffer> v, size_t v_off,
    id<MTLBuffer> w, size_t w_off, id<MTLBuffer> q_out, size_t qo_off,
    id<MTLBuffer> sum_buf, size_t sum_off, int want_summary, int zero_on_gpu)
{
    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->semilag_validate, 256u);
    if (st == BM_OK) st = check_pso_tg(c->semilag_step, 128u);
    if (st == BM_OK && want_summary) st = check_pso_tg(c->semilag_summary, GFD_RED_TG);
    if (st != BM_OK) return st;

    const size_t n = (size_t)desc->nz * (size_t)desc->ny * (size_t)desc->nx;
    const size_t bytes = n * sizeof(float);
    if (!ensure_priv(sc, dev, GFD_SC_A0, desc->n_steps > 1u ? bytes : 64u) ||
        !ensure_priv(sc, dev, GFD_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state))) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[GFD_SC_SH_STATE]);

    gpu_semilag_p p = {0};
    p.nz = desc->nz;
    p.ny = desc->ny;
    p.nx = desc->nx;
    p.z_start = 0u;
    p.z_cnt = desc->nz;
    p.bc_x = (uint32_t)desc->bc_x;
    p.bc_y = (uint32_t)desc->bc_y;
    p.bc_z = (uint32_t)desc->bc_z;
    p.flags = desc->flags;
    p.write_sum = sum_buf != nil ? 1u : 0u;
    p.dt = desc->dt;
    p.inv_dx = 1.0f / desc->dx;
    p.inv_dy = 1.0f / desc->dy;
    p.inv_dz = 1.0f / desc->dz;

    [enc setComputePipelineState:c->semilag_validate];
    [enc setBuffer:q_in offset:qi_off atIndex:0u];
    [enc setBuffer:u offset:u_off atIndex:1u];
    [enc setBuffer:v offset:v_off atIndex:2u];
    [enc setBuffer:w offset:w_off atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&p length:sizeof p atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    id<MTLBuffer> cur_b = q_in;
    size_t cur_o = qi_off;
    MTLSize g3 = MTLSizeMake((desc->nx + 15u) / 16u, (desc->ny + 7u) / 8u, desc->nz);
    MTLSize t3 = MTLSizeMake(16u, 8u, 1u);

    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        const int is_last = (s + 1u == desc->n_steps);
        const int use_sc = (!is_last && (((desc->n_steps - 1u - s) & 1u) != 0u));
        id<MTLBuffer> nxt_b = use_sc ? sc->_priv[GFD_SC_A0] : q_out;
        size_t nxt_o = use_sc ? 0u : qo_off;
        [enc setComputePipelineState:c->semilag_step];
        [enc setBuffer:cur_b offset:cur_o atIndex:0u];
        [enc setBuffer:u offset:u_off atIndex:1u];
        [enc setBuffer:v offset:v_off atIndex:2u];
        [enc setBuffer:w offset:w_off atIndex:3u];
        [enc setBuffer:nxt_b offset:nxt_o atIndex:4u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
        [enc setBytes:&p length:sizeof p atIndex:6u];
        [enc dispatchThreadgroups:g3 threadsPerThreadgroup:t3];
        cur_b = nxt_b;
        cur_o = nxt_o;
    }

    if (want_summary) {
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[GFD_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->semilag_summary];
        [enc setBuffer:q_out offset:qo_off atIndex:0u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:1u];
        [enc setBuffer:sb offset:so atIndex:2u];
        [enc setBytes:&p length:sizeof p atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GFD_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_semilag_step_range(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_semilag_desc *desc, uint32_t z_start,
    uint32_t z_cnt, int do_validate, id<MTLBuffer> q_cur, id<MTLBuffer> u,
    id<MTLBuffer> v, id<MTLBuffer> w, id<MTLBuffer> q_nxt, int want_summary)
{
    bm_status st = check_pso_tg(c->semilag_validate, 256u);
    if (st == BM_OK) st = check_pso_tg(c->semilag_step, 128u);
    if (st == BM_OK && want_summary) st = check_pso_tg(c->semilag_summary, GFD_RED_TG);
    if (st != BM_OK) return st;

    if (!ensure_priv(sc, dev, GFD_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state))) {
        return BM_ERR_MEMORY;
    }
    memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gpu_semilag_p p = {0};
    p.nz = desc->nz;
    p.ny = desc->ny;
    p.nx = desc->nx;
    p.z_start = z_start;
    p.z_cnt = z_cnt;
    p.bc_x = (uint32_t)desc->bc_x;
    p.bc_y = (uint32_t)desc->bc_y;
    p.bc_z = (uint32_t)desc->bc_z;
    p.flags = desc->flags;
    p.write_sum = 0u;
    p.dt = desc->dt;
    p.inv_dx = 1.0f / desc->dx;
    p.inv_dy = 1.0f / desc->dy;
    p.inv_dz = 1.0f / desc->dz;

    if (do_validate) {
        size_t n_val = (size_t)z_cnt * (size_t)desc->ny * (size_t)desc->nx;
        [enc setComputePipelineState:c->semilag_validate];
        [enc setBuffer:q_cur offset:0u atIndex:0u];
        [enc setBuffer:u offset:0u atIndex:1u];
        [enc setBuffer:v offset:0u atIndex:2u];
        [enc setBuffer:w offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&p length:sizeof p atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake((n_val + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc setComputePipelineState:c->semilag_step];
    [enc setBuffer:q_cur offset:0u atIndex:0u];
    [enc setBuffer:u offset:0u atIndex:1u];
    [enc setBuffer:v offset:0u atIndex:2u];
    [enc setBuffer:w offset:0u atIndex:3u];
    [enc setBuffer:q_nxt offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:5u];
    [enc setBytes:&p length:sizeof p atIndex:6u];
    [enc dispatchThreadgroups:MTLSizeMake((desc->nx + 15u) / 16u,
                                          (desc->ny + 7u) / 8u, z_cnt)
        threadsPerThreadgroup:MTLSizeMake(16u, 8u, 1u)];

    if (want_summary) {
        [enc setComputePipelineState:c->semilag_summary];
        [enc setBuffer:q_nxt offset:0u atIndex:0u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[GFD_SC_DUMMY_W] offset:0u atIndex:2u];
        [enc setBytes:&p length:sizeof p atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GFD_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_baro_cb(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_baroclinic_desc *desc, id<MTLBuffer> u_in,
    size_t ui_off, id<MTLBuffer> v_in, size_t vi_off, id<MTLBuffer> t_in,
    size_t ti_off, id<MTLBuffer> e_in, size_t ei_off, id<MTLBuffer> u_out,
    size_t uo_off, id<MTLBuffer> v_out, size_t vo_off, id<MTLBuffer> t_out,
    size_t to_off, id<MTLBuffer> e_out, size_t eo_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_summary, int zero_on_gpu)
{
    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->baro_validate, 256u);
    if (st == BM_OK) st = check_pso_tg(c->baro_hydro, 128u);
    if (st == BM_OK) st = check_pso_tg(c->baro_adv_thomas, 128u);
    if (st == BM_OK && want_summary) st = check_pso_tg(c->baro_summary, GFD_RED_TG);
    if (st != BM_OK) return st;

    const double dz_d = (double)desc->dz;
    const float r_u =
        (desc->nu_v > 0.0f)
            ? (float)(((double)desc->dt * (double)desc->nu_v) / (dz_d * dz_d))
            : 0.0f;
    const float r_t =
        (desc->kappa_v > 0.0f)
            ? (float)(((double)desc->dt * (double)desc->kappa_v) /
                      (dz_d * dz_d))
            : 0.0f;
    if (!isfinite(r_u) || !isfinite(r_t)) return BM_ERR_NONFINITE;

    const size_t n2 = (size_t)desc->ny * (size_t)desc->nx;
    const size_t n3 = (size_t)desc->nz * n2;
    const size_t b3 = n3 * sizeof(float);
    const size_t b2 = n2 * sizeof(float);
    const int multi = (desc->n_steps > 1u);

    if (!ensure_priv(sc, dev, GFD_SC_A2, b3) || // phi
        !ensure_priv(sc, dev, GFD_SC_A3, b3) || // w
        !ensure_priv(sc, dev, GFD_SC_A4, multi ? b3 : 64u) ||
        !ensure_priv(sc, dev, GFD_SC_A5, multi ? b3 : 64u) ||
        !ensure_priv(sc, dev, GFD_SC_A6, multi ? b3 : 64u) ||
        !ensure_priv(sc, dev, GFD_SC_A7, multi ? b2 : 64u) ||
        !ensure_priv(sc, dev, GFD_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state)) ||
        !ensure_sh(sc, dev, GFD_SC_SH_AUX2, sizeof(gpu_baro_th_tbl))) {
        return BM_ERR_MEMORY;
    }

    gpu_baro_th_tbl *th = (gpu_baro_th_tbl *)sc->_sh[GFD_SC_SH_AUX2].contents;
    if (r_u > 0.0f) bm_gfd_baro_thomas_coeffs(desc->nz, r_u, th->inv_du, th->c_up_u);
    if (r_t > 0.0f) bm_gfd_baro_thomas_coeffs(desc->nz, r_t, th->inv_dt, th->c_up_t);

    if (!zero_on_gpu) {
        memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[GFD_SC_SH_STATE]);

    gpu_baro_p p = {0};
    p.nz = desc->nz;
    p.ny = desc->ny;
    p.nx = desc->nx;
    p.y_start = 0u;
    p.y_cnt = desc->ny;
    p.flags = desc->flags;
    p.do_th_u = (r_u > 0.0f) ? 1u : 0u;
    p.do_th_t = (r_t > 0.0f) ? 1u : 0u;
    p.write_sum = sum_buf != nil ? 1u : 0u;
    p.dt = desc->dt;
    p.inv_dx = 1.0f / desc->dx;
    p.inv_dy = 1.0f / desc->dy;
    p.inv_dz = 1.0f / desc->dz;
    p.dx = desc->dx;
    p.dy = desc->dy;
    p.dz = desc->dz;
    p.gravity = desc->gravity;
    p.f0 = desc->f0;
    p.beta = desc->beta;
    p.alpha_t = desc->alpha_t;
    p.nu_h = desc->nu_h;
    p.r_u = r_u;
    p.r_t = r_t;

    [enc setComputePipelineState:c->baro_validate];
    [enc setBuffer:u_in offset:ui_off atIndex:0u];
    [enc setBuffer:v_in offset:vi_off atIndex:1u];
    [enc setBuffer:t_in offset:ti_off atIndex:2u];
    [enc setBuffer:e_in offset:ei_off atIndex:3u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
    [enc setBytes:&p length:sizeof p atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake((n3 + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    id<MTLBuffer> uc = u_in, vc = v_in, tc = t_in, ec = e_in;
    size_t uco = ui_off, vco = vi_off, tco = ti_off, eco = ei_off;
    MTLSize g2 = MTLSizeMake((desc->nx + 31u) / 32u, (desc->ny + 3u) / 4u, 1u);
    MTLSize t2 = MTLSizeMake(32u, 4u, 1u);

    for (uint32_t s = 0u; s < desc->n_steps; s++) {
        const int is_last = (s + 1u == desc->n_steps);
        const int use_sc = (!is_last && (((desc->n_steps - 1u - s) & 1u) != 0u));
        id<MTLBuffer> un = use_sc ? sc->_priv[GFD_SC_A4] : u_out;
        id<MTLBuffer> vn = use_sc ? sc->_priv[GFD_SC_A5] : v_out;
        id<MTLBuffer> tn = use_sc ? sc->_priv[GFD_SC_A6] : t_out;
        id<MTLBuffer> en = use_sc ? sc->_priv[GFD_SC_A7] : e_out;
        size_t uno = use_sc ? 0u : uo_off;
        size_t vno = use_sc ? 0u : vo_off;
        size_t tno = use_sc ? 0u : to_off;
        size_t eno = use_sc ? 0u : eo_off;

        [enc setComputePipelineState:c->baro_hydro];
        [enc setBuffer:uc offset:uco atIndex:0u];
        [enc setBuffer:vc offset:vco atIndex:1u];
        [enc setBuffer:tc offset:tco atIndex:2u];
        [enc setBuffer:ec offset:eco atIndex:3u];
        [enc setBuffer:en offset:eno atIndex:4u];
        [enc setBuffer:sc->_priv[GFD_SC_A2] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[GFD_SC_A3] offset:0u atIndex:6u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:7u];
        [enc setBytes:&p length:sizeof p atIndex:8u];
        [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];

        [enc setComputePipelineState:c->baro_adv_thomas];
        [enc setBuffer:uc offset:uco atIndex:0u];
        [enc setBuffer:vc offset:vco atIndex:1u];
        [enc setBuffer:tc offset:tco atIndex:2u];
        [enc setBuffer:sc->_priv[GFD_SC_A2] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[GFD_SC_A3] offset:0u atIndex:4u];
        [enc setBuffer:un offset:uno atIndex:5u];
        [enc setBuffer:vn offset:vno atIndex:6u];
        [enc setBuffer:tn offset:tno atIndex:7u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_AUX2] offset:0u atIndex:8u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:9u];
        [enc setBytes:&p length:sizeof p atIndex:10u];
        [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];

        uc = un; vc = vn; tc = tn; ec = en;
        uco = uno; vco = vno; tco = tno; eco = eno;
    }

    if (want_summary) {
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[GFD_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->baro_summary];
        [enc setBuffer:u_out offset:uo_off atIndex:0u];
        [enc setBuffer:v_out offset:vo_off atIndex:1u];
        [enc setBuffer:t_out offset:to_off atIndex:2u];
        [enc setBuffer:e_out offset:eo_off atIndex:3u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBuffer:sb offset:so atIndex:5u];
        [enc setBytes:&p length:sizeof p atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GFD_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_letkf_range(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_letkf_desc *desc, uint32_t g_start,
    uint32_t g_cnt, id<MTLBuffer> xb_in, size_t xb_off, id<MTLBuffer> yb_in,
    size_t yb_off, id<MTLBuffer> y_obs, size_t yo_off, id<MTLBuffer> r_var,
    size_t rv_off, id<MTLBuffer> obs_dist, size_t od_off, id<MTLBuffer> xa_out,
    size_t xa_off, id<MTLBuffer> xa_mean, size_t xm_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_summary, int zero_on_gpu)
{
    id<MTLComputePipelineState> pso =
        (desc->k_ens <= 32u) ? c->letkf_k32 : c->letkf_k64;
    const NSUInteger tg_threads = (desc->k_ens <= 32u) ? 128u : 256u;
    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(pso, tg_threads);
    if (st == BM_OK && want_summary) st = check_pso_tg(c->letkf_summary, GFD_RED_TG);
    if (st != BM_OK) return st;

    if (!ensure_priv(sc, dev, GFD_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state))) {
        return BM_ERR_MEMORY;
    }

    if (!zero_on_gpu) {
        memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (zero_on_gpu) enc_zero_state(enc, c, sc->_sh[GFD_SC_SH_STATE]);

    gpu_letkf_p p = {0};
    p.n_grid = desc->n_grid;
    p.n_state = desc->n_state;
    p.k_ens = desc->k_ens;
    p.n_obs = desc->n_obs;
    p.g_start = g_start;
    p.g_cnt = g_cnt;
    p.has_dist = obs_dist != nil ? 1u : 0u;
    p.want_mean = xa_mean != nil ? 1u : 0u;
    p.write_sum = sum_buf != nil ? 1u : 0u;
    p.inflation = desc->inflation;
    p.inv_loc = (obs_dist != nil && desc->loc_radius > 0.0f)
                    ? (1.0f / desc->loc_radius)
                    : 0.0f;
    p.diag_reg = (float)(desc->k_ens - 1u) / desc->inflation;
    p.inv_K = 1.0f / (float)desc->k_ens;

    id<MTLBuffer> od_b = obs_dist != nil ? obs_dist : c->ro_dummy;
    size_t od_o = obs_dist != nil ? od_off : 0u;
    id<MTLBuffer> xm_b = xa_mean != nil ? xa_mean : sc->_priv[GFD_SC_DUMMY_W];
    size_t xm_o = xa_mean != nil ? xm_off : 0u;

    [enc setComputePipelineState:pso];
    [enc setBuffer:xb_in offset:xb_off atIndex:0u];
    [enc setBuffer:yb_in offset:yb_off atIndex:1u];
    [enc setBuffer:y_obs offset:yo_off atIndex:2u];
    [enc setBuffer:r_var offset:rv_off atIndex:3u];
    [enc setBuffer:od_b offset:od_o atIndex:4u];
    [enc setBuffer:xa_out offset:xa_off atIndex:5u];
    [enc setBuffer:xm_b offset:xm_o atIndex:6u];
    [enc setBuffer:sc->_priv[GFD_SC_DUMMY_W] offset:0u atIndex:7u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:8u];
    [enc setBytes:&p length:sizeof p atIndex:9u];
    [enc dispatchThreadgroups:MTLSizeMake(g_cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1u, 1u)];

    if (want_summary) {
        id<MTLBuffer> sb = sum_buf != nil ? sum_buf : sc->_priv[GFD_SC_DUMMY_W];
        size_t so = sum_buf != nil ? sum_off : 0u;
        [enc setComputePipelineState:c->letkf_summary];
        [enc setBuffer:xb_in offset:xb_off atIndex:0u];
        [enc setBuffer:xa_out offset:xa_off atIndex:1u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:2u];
        [enc setBuffer:sb offset:so atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GFD_RED_TG, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_gfd_sht_fwd_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_sht_desc *desc, void *grid_in_buf,
    size_t grid_in_off, void *alm_out_buf, size_t alm_out_off,
    void *summary_buf, size_t summary_off, const bm_gfd_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_sht_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> gin = (__bridge id<MTLBuffer>)grid_in_buf;
        id<MTLBuffer> aout = (__bridge id<MTLBuffer>)alm_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t g_b = (size_t)desc->batch * (size_t)desc->n_lat *
                           (size_t)desc->n_lon * sizeof(float);
        const size_t s_b = (size_t)desc->batch *
                           (size_t)bm_gfd_sht_n_spec(desc->l_max) * 2u *
                           sizeof(float);
        const size_t sum_b = BM_GFD_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(gin, grid_in_off, g_b) ||
            !check_range4(aout, alm_out_off, s_b) ||
            (sum != nil && !check_range4(sum, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[2] = {{aout, alm_out_off, s_b},
                                       {sum, summary_off, sum_b}};
        const gfd_mtl_range ins[1] = {{gin, grid_in_off, g_b}};
        if (check_gfd_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

        BmGfdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_sht_fwd_range(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, 0u,
                                  desc->batch, gin, grid_in_off, aout,
                                  alm_out_off, sum, summary_off,
                                  sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gfd_sht_inv_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_sht_desc *desc, void *alm_in_buf,
    size_t alm_in_off, void *grid_out_buf, size_t grid_out_off,
    void *summary_buf, size_t summary_off, const bm_gfd_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_sht_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ain = (__bridge id<MTLBuffer>)alm_in_buf;
        id<MTLBuffer> gout = (__bridge id<MTLBuffer>)grid_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t s_b = (size_t)desc->batch *
                           (size_t)bm_gfd_sht_n_spec(desc->l_max) * 2u *
                           sizeof(float);
        const size_t g_b = (size_t)desc->batch * (size_t)desc->n_lat *
                           (size_t)desc->n_lon * sizeof(float);
        const size_t sum_b = BM_GFD_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(ain, alm_in_off, s_b) ||
            !check_range4(gout, grid_out_off, g_b) ||
            (sum != nil && !check_range4(sum, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[2] = {{gout, grid_out_off, g_b},
                                       {sum, summary_off, sum_b}};
        const gfd_mtl_range ins[1] = {{ain, alm_in_off, s_b}};
        if (check_gfd_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

        BmGfdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_sht_inv_range(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, 0u,
                                  desc->batch, ain, alm_in_off, gout,
                                  grid_out_off, sum, summary_off,
                                  sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gfd_swe_step_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_swe_desc *desc, void *zeta_in_buf,
    size_t zeta_in_off, void *div_in_buf, size_t div_in_off, void *phi_in_buf,
    size_t phi_in_off, void *zeta_out_buf, size_t zeta_out_off,
    void *div_out_buf, size_t div_out_off, void *phi_out_buf,
    size_t phi_out_off, void *u_out_buf, size_t u_out_off, void *v_out_buf,
    size_t v_out_off, void *summary_buf, size_t summary_off,
    const bm_gfd_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_swe_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if ((u_out_buf == NULL) != (v_out_buf == NULL)) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> zi = (__bridge id<MTLBuffer>)zeta_in_buf;
        id<MTLBuffer> di = (__bridge id<MTLBuffer>)div_in_buf;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)phi_in_buf;
        id<MTLBuffer> zo = (__bridge id<MTLBuffer>)zeta_out_buf;
        id<MTLBuffer> do_ = (__bridge id<MTLBuffer>)div_out_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)phi_out_buf;
        id<MTLBuffer> uo = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t g_b =
            (size_t)desc->n_lat * (size_t)desc->n_lon * sizeof(float);
        const size_t sum_b = BM_GFD_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(zi, zeta_in_off, g_b) ||
            !check_range4(di, div_in_off, g_b) ||
            !check_range4(pi, phi_in_off, g_b) ||
            !check_range4(zo, zeta_out_off, g_b) ||
            !check_range4(do_, div_out_off, g_b) ||
            !check_range4(po, phi_out_off, g_b) ||
            (uo != nil && !check_range4(uo, u_out_off, g_b)) ||
            (vo != nil && !check_range4(vo, v_out_off, g_b)) ||
            (sum != nil && !check_range4(sum, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[6] = {{zo, zeta_out_off, g_b},
                                       {do_, div_out_off, g_b},
                                       {po, phi_out_off, g_b},
                                       {uo, u_out_off, g_b},
                                       {vo, v_out_off, g_b},
                                       {sum, summary_off, sum_b}};
        const gfd_mtl_range ins[3] = {{zi, zeta_in_off, g_b},
                                      {di, div_in_off, g_b},
                                      {pi, phi_in_off, g_b}};
        if (check_gfd_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

        BmGfdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_swe_cb(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, zi, zeta_in_off,
                           di, div_in_off, pi, phi_in_off, zo, zeta_out_off,
                           do_, div_out_off, po, phi_out_off, uo, u_out_off, vo,
                           v_out_off, sum, summary_off, sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gfd_semilag_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_semilag_desc *desc, void *q_in_buf,
    size_t q_in_off, void *u_buf, size_t u_off, void *v_buf, size_t v_off,
    void *w_buf, size_t w_off, void *q_out_buf, size_t q_out_off,
    void *summary_buf, size_t summary_off, const bm_gfd_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_semilag_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> qi = (__bridge id<MTLBuffer>)q_in_buf;
        id<MTLBuffer> u = (__bridge id<MTLBuffer>)u_buf;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_buf;
        id<MTLBuffer> qo = (__bridge id<MTLBuffer>)q_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t b3 = (size_t)desc->nz * (size_t)desc->ny *
                          (size_t)desc->nx * sizeof(float);
        const size_t sum_b = BM_GFD_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(qi, q_in_off, b3) || !check_range4(u, u_off, b3) ||
            !check_range4(v, v_off, b3) || !check_range4(w, w_off, b3) ||
            !check_range4(qo, q_out_off, b3) ||
            (sum != nil && !check_range4(sum, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[2] = {{qo, q_out_off, b3},
                                       {sum, summary_off, sum_b}};
        const gfd_mtl_range ins[4] = {{qi, q_in_off, b3},
                                      {u, u_off, b3},
                                      {v, v_off, b3},
                                      {w, w_off, b3}};
        if (check_gfd_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

        BmGfdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_semilag_cb(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, qi,
                               q_in_off, u, u_off, v, v_off, w, w_off, qo,
                               q_out_off, sum, summary_off, sum != nil ? 1 : 0,
                               1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gfd_baroclinic_step_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_baroclinic_desc *desc,
    void *u_in_buf, size_t u_in_off, void *v_in_buf, size_t v_in_off,
    void *t_in_buf, size_t t_in_off, void *eta_in_buf, size_t eta_in_off,
    void *u_out_buf, size_t u_out_off, void *v_out_buf, size_t v_out_off,
    void *t_out_buf, size_t t_out_off, void *eta_out_buf, size_t eta_out_off,
    void *summary_buf, size_t summary_off, const bm_gfd_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_baroclinic_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ui = (__bridge id<MTLBuffer>)u_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)v_in_buf;
        id<MTLBuffer> ti = (__bridge id<MTLBuffer>)t_in_buf;
        id<MTLBuffer> ei = (__bridge id<MTLBuffer>)eta_in_buf;
        id<MTLBuffer> uo = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> to = (__bridge id<MTLBuffer>)t_out_buf;
        id<MTLBuffer> eo = (__bridge id<MTLBuffer>)eta_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t b2 = (size_t)desc->ny * (size_t)desc->nx * sizeof(float);
        const size_t b3 = (size_t)desc->nz * b2;
        const size_t sum_b = BM_GFD_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(ui, u_in_off, b3) ||
            !check_range4(vi, v_in_off, b3) ||
            !check_range4(ti, t_in_off, b3) ||
            !check_range4(ei, eta_in_off, b2) ||
            !check_range4(uo, u_out_off, b3) ||
            !check_range4(vo, v_out_off, b3) ||
            !check_range4(to, t_out_off, b3) ||
            !check_range4(eo, eta_out_off, b2) ||
            (sum != nil && !check_range4(sum, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[5] = {{uo, u_out_off, b3},
                                       {vo, v_out_off, b3},
                                       {to, t_out_off, b3},
                                       {eo, eta_out_off, b2},
                                       {sum, summary_off, sum_b}};
        const gfd_mtl_range ins[4] = {{ui, u_in_off, b3},
                                      {vi, v_in_off, b3},
                                      {ti, t_in_off, b3},
                                      {ei, eta_in_off, b2}};
        if (check_gfd_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

        BmGfdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_baro_cb(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, ui, u_in_off,
                            vi, v_in_off, ti, t_in_off, ei, eta_in_off, uo,
                            u_out_off, vo, v_out_off, to, t_out_off, eo,
                            eta_out_off, sum, summary_off, sum != nil ? 1 : 0,
                            1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gfd_letkf_f32_encode(
    bm_gpu_gfd *ctx, void *cb, const bm_gfd_letkf_desc *desc, void *xb_in_buf,
    size_t xb_in_off, void *yb_in_buf, size_t yb_in_off, void *y_obs_buf,
    size_t y_obs_off, void *r_var_buf, size_t r_var_off, void *obs_dist_buf,
    size_t obs_dist_off, void *xa_out_buf, size_t xa_out_off,
    void *xa_mean_out_buf, size_t xa_mean_out_off, void *summary_buf,
    size_t summary_off, const bm_gfd_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_letkf_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if (obs_dist_buf != NULL && desc->loc_radius <= 0.0f) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> xbi = (__bridge id<MTLBuffer>)xb_in_buf;
        id<MTLBuffer> ybi = (__bridge id<MTLBuffer>)yb_in_buf;
        id<MTLBuffer> yo = (__bridge id<MTLBuffer>)y_obs_buf;
        id<MTLBuffer> rv = (__bridge id<MTLBuffer>)r_var_buf;
        id<MTLBuffer> od = (__bridge id<MTLBuffer>)obs_dist_buf;
        id<MTLBuffer> xao = (__bridge id<MTLBuffer>)xa_out_buf;
        id<MTLBuffer> xam = (__bridge id<MTLBuffer>)xa_mean_out_buf;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)summary_buf;

        const size_t xb_b = (size_t)desc->n_grid * (size_t)desc->n_state *
                            (size_t)desc->k_ens * sizeof(float);
        const size_t yb_b = (size_t)desc->n_grid * (size_t)desc->n_obs *
                            (size_t)desc->k_ens * sizeof(float);
        const size_t yo_b =
            (size_t)desc->n_grid * (size_t)desc->n_obs * sizeof(float);
        const size_t xm_b =
            (size_t)desc->n_grid * (size_t)desc->n_state * sizeof(float);
        const size_t sum_b = BM_GFD_SUMMARY_FLOATS * sizeof(float);

        if (!check_range4(xbi, xb_in_off, xb_b) ||
            !check_range4(ybi, yb_in_off, yb_b) ||
            !check_range4(yo, y_obs_off, yo_b) ||
            !check_range4(rv, r_var_off, yo_b) ||
            (od != nil && !check_range4(od, obs_dist_off, yo_b)) ||
            !check_range4(xao, xa_out_off, xb_b) ||
            (xam != nil && !check_range4(xam, xa_mean_out_off, xm_b)) ||
            (sum != nil && !check_range4(sum, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[3] = {{xao, xa_out_off, xb_b},
                                       {xam, xa_mean_out_off, xm_b},
                                       {sum, summary_off, sum_b}};
        const gfd_mtl_range ins[5] = {{xbi, xb_in_off, xb_b},
                                      {ybi, yb_in_off, yb_b},
                                      {yo, y_obs_off, yo_b},
                                      {rv, r_var_off, yo_b},
                                      {od, obs_dist_off, yo_b}};
        if (check_gfd_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;

        BmGfdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_letkf_range(lazy_cache_get(ctx), ctx->dev, mcb, sc, desc, 0u,
                                desc->n_grid, xbi, xb_in_off, ybi, yb_in_off,
                                yo, y_obs_off, rv, r_var_off, od, obs_dist_off,
                                xao, xa_out_off, xam, xa_mean_out_off, sum,
                                summary_off, sum != nil ? 1 : 0, 1);
        if (st == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// Helper range encoders for BM_GFD_HETERO Baroclinic y-slab stepping
static bm_status encode_baro_hydro_range(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_baroclinic_desc *desc, uint32_t y_start,
    uint32_t y_cnt, id<MTLBuffer> u, id<MTLBuffer> v, id<MTLBuffer> t,
    id<MTLBuffer> eta_cur, id<MTLBuffer> eta_nxt, id<MTLBuffer> phi,
    id<MTLBuffer> w)
{
    bm_status st = check_pso_tg(c->baro_hydro, 128u);
    if (st != BM_OK) return st;
    if (!ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state))) {
        return BM_ERR_MEMORY;
    }
    memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gpu_baro_p p = {0};
    p.nz = desc->nz; p.ny = desc->ny; p.nx = desc->nx;
    p.y_start = y_start; p.y_cnt = y_cnt;
    p.dt = desc->dt;
    p.inv_dx = 1.0f / desc->dx; p.inv_dy = 1.0f / desc->dy;
    p.inv_dz = 1.0f / desc->dz;
    p.dx = desc->dx; p.dy = desc->dy; p.dz = desc->dz;
    p.gravity = desc->gravity; p.alpha_t = desc->alpha_t;

    [enc setComputePipelineState:c->baro_hydro];
    [enc setBuffer:u offset:0u atIndex:0u];
    [enc setBuffer:v offset:0u atIndex:1u];
    [enc setBuffer:t offset:0u atIndex:2u];
    [enc setBuffer:eta_cur offset:0u atIndex:3u];
    [enc setBuffer:eta_nxt offset:0u atIndex:4u];
    [enc setBuffer:phi offset:0u atIndex:5u];
    [enc setBuffer:w offset:0u atIndex:6u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:7u];
    [enc setBytes:&p length:sizeof p atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake((desc->nx + 31u) / 32u,
                                          (y_cnt + 3u) / 4u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_baro_adv_range(
    gfd_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmGfdScratch *sc, const bm_gfd_baroclinic_desc *desc, uint32_t y_start,
    uint32_t y_cnt, float r_u, float r_t, id<MTLBuffer> u, id<MTLBuffer> v,
    id<MTLBuffer> t, id<MTLBuffer> phi, id<MTLBuffer> w, id<MTLBuffer> eta_nxt,
    id<MTLBuffer> u_nxt, id<MTLBuffer> v_nxt, id<MTLBuffer> t_nxt,
    int want_summary)
{
    bm_status st = check_pso_tg(c->baro_adv_thomas, 128u);
    if (st == BM_OK && want_summary) st = check_pso_tg(c->baro_summary, GFD_RED_TG);
    if (st != BM_OK) return st;
    if (!ensure_priv(sc, dev, GFD_SC_DUMMY_W, 64u) ||
        !ensure_sh(sc, dev, GFD_SC_SH_STATE, sizeof(gpu_gfd_state)) ||
        !ensure_sh(sc, dev, GFD_SC_SH_AUX2, sizeof(gpu_baro_th_tbl))) {
        return BM_ERR_MEMORY;
    }
    memset(sc->_sh[GFD_SC_SH_STATE].contents, 0, sizeof(gpu_gfd_state));
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gpu_baro_p p = {0};
    p.nz = desc->nz; p.ny = desc->ny; p.nx = desc->nx;
    p.y_start = y_start; p.y_cnt = y_cnt;
    p.flags = desc->flags;
    p.do_th_u = (r_u > 0.0f) ? 1u : 0u;
    p.do_th_t = (r_t > 0.0f) ? 1u : 0u;
    p.dt = desc->dt;
    p.inv_dx = 1.0f / desc->dx; p.inv_dy = 1.0f / desc->dy;
    p.inv_dz = 1.0f / desc->dz;
    p.dx = desc->dx; p.dy = desc->dy; p.dz = desc->dz;
    p.gravity = desc->gravity; p.f0 = desc->f0; p.beta = desc->beta;
    p.alpha_t = desc->alpha_t; p.nu_h = desc->nu_h;
    p.r_u = r_u; p.r_t = r_t;

    [enc setComputePipelineState:c->baro_adv_thomas];
    [enc setBuffer:u offset:0u atIndex:0u];
    [enc setBuffer:v offset:0u atIndex:1u];
    [enc setBuffer:t offset:0u atIndex:2u];
    [enc setBuffer:phi offset:0u atIndex:3u];
    [enc setBuffer:w offset:0u atIndex:4u];
    [enc setBuffer:u_nxt offset:0u atIndex:5u];
    [enc setBuffer:v_nxt offset:0u atIndex:6u];
    [enc setBuffer:t_nxt offset:0u atIndex:7u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_AUX2] offset:0u atIndex:8u];
    [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:9u];
    [enc setBytes:&p length:sizeof p atIndex:10u];
    [enc dispatchThreadgroups:MTLSizeMake((desc->nx + 31u) / 32u,
                                          (y_cnt + 3u) / 4u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];

    if (want_summary) {
        [enc setComputePipelineState:c->baro_summary];
        [enc setBuffer:u_nxt offset:0u atIndex:0u];
        [enc setBuffer:v_nxt offset:0u atIndex:1u];
        [enc setBuffer:t_nxt offset:0u atIndex:2u];
        [enc setBuffer:eta_nxt offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[GFD_SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[GFD_SC_DUMMY_W] offset:0u atIndex:5u];
        [enc setBytes:&p length:sizeof p atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(GFD_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Synchronous APIs (AUTO, CPU, GPU, and Whole-Machine HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_gfd_sht_fwd_f32(bm_gpu_gfd *ctx, const bm_gfd_sht_desc *desc,
                                 void *grid_in_buf, void *alm_out_buf,
                                 const bm_gfd_params *params,
                                 bm_gfd_sht_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_sht_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> gin = (__bridge id<MTLBuffer>)grid_in_buf;
        id<MTLBuffer> aout = (__bridge id<MTLBuffer>)alm_out_buf;
        const uint64_t n_spec = bm_gfd_sht_n_spec(desc->l_max);
        const size_t g_b = (size_t)desc->batch * (size_t)desc->n_lat *
                           (size_t)desc->n_lon * sizeof(float);
        const size_t s_b =
            (size_t)desc->batch * (size_t)n_spec * 2u * sizeof(float);
        if (!check_range4(gin, 0u, g_b) || !check_range4(aout, 0u, s_b)) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[1] = {{aout, 0u, s_b}};
        const gfd_mtl_range ins[1] = {{gin, 0u, g_b}};
        if (check_gfd_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(gin) || is_private_buf(aout);
        if ((ctx->mode == BM_GFD_CPU || ctx->mode == BM_GFD_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }

        const double total_work = (double)desc->batch * (double)desc->n_lat *
                                  (double)(desc->l_max + 1u) *
                                  (double)(desc->l_max + 1u);
        bm_gfd_mode eff = ctx->mode;
        if (eff == BM_GFD_AUTO) {
            eff = (!has_priv && total_work <= 4e6) ? BM_GFD_CPU : BM_GFD_GPU;
        }
        if (eff == BM_GFD_CPU) {
            return bm_cpu_gfd_sht_fwd_f32(desc, (const float *)gin.contents,
                                          (float *)aout.contents, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;

        if (eff == BM_GFD_HETERO && desc->batch >= 2u) {
            const uint64_t step_g =
                cacheline_step_u64((uint64_t)desc->n_lat * desc->n_lon * 4ull);
            const uint64_t step_s = cacheline_step_u64(n_spec * 8ull);
            const uint64_t step_lcm = (step_g / gcd_u64(step_g, step_s)) * step_s;
            const uint64_t key = mix_key(
                ((uint64_t)desc->batch << 32) | desc->l_max,
                ((uint64_t)desc->n_lat << 32) | desc->n_lon, desc->flags,
                threads);

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, GFD_OP_SHT_FWD, key);
            const double frac = hetero_choose_frac(ctx, GFD_OP_SHT_FWD, key,
                                                   total_work, 0.85);
            const uint32_t split = split_items_step(desc->batch, frac, step_lcm);
            if (hetero_prefer_gpu_only(ctx, GFD_OP_SHT_FWD, key, desc->batch,
                                       split, total_work)) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_sht_fwd_range(lazy_cache_get(ctx), ctx->dev, cb,
                                          ctx->sync_scratch, desc, 0u,
                                          desc->batch, gin, 0u, aout, 0u, nil,
                                          0u, info != NULL ? 1 : 0, 0);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                double gpu_ns = 0.0;
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st == BM_OK) {
                    const gpu_gfd_state *gs =
                        (const gpu_gfd_state *)ctx->sync_scratch
                            ->_sh[GFD_SC_SH_STATE]
                            .contents;
                    st = state_err_to_status(gs->err_flags);
                    if (st == BM_OK) {
                        hetero_record_gpu_only(ctx, GFD_OP_SHT_FWD, key,
                                               total_work, (uint64_t)gpu_ns);
                        if (info != NULL) {
                            double sc0 = (double)gs->scale0;
                            double en = ((double)gs->s0_hi + (double)gs->s0_lo) *
                                        (sc0 * sc0) / (double)desc->batch;
                            double ma = (double)gs->s1_hi * sc0;
                            if (!isfinite(en) || !isfinite(ma)) {
                                st = BM_ERR_NONFINITE;
                            } else {
                                info->energy_s2 = en;
                                info->max_abs = ma;
                                info->gpu_ns = gpu_ns;
                            }
                        }
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gfd_sht_fwd_f32(
                    desc, (const float *)gin.contents, (float *)aout.contents,
                    params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, GFD_OP_SHT_FWD, key, total_work,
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
            st = encode_sht_fwd_range(lazy_cache_get(ctx), ctx->dev, cb,
                                      ctx->sync_scratch, desc, 0u, split, gin,
                                      0u, aout, 0u, nil, 0u,
                                      info != NULL ? 1 : 0, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t_submit = bm_cpu_now_ns();
            [cb commit];

            double c_en = 0.0, c_ma = 0.0;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_gfd_sht_fwd_range_f32(
                desc, (const float *)gin.contents, (float *)aout.contents,
                split, desc->batch, info != NULL ? &c_en : NULL,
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
                if (cb_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    cb_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall = bm_cpu_now_ns() - t_submit;
            bm_status gst = cb_st;
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            if (gst == BM_OK) gst = state_err_to_status(gs->err_flags);

            bm_status fst = merge_status(gst, cst);
            if (fst == BM_OK) {
                const double g_w = total_work * ((double)split / desc->batch);
                const double c_w = total_work - g_w;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns)
                        : 0ull;
                hetero_record(ctx, GFD_OP_SHT_FWD, key, g_w, c_w, gns, cpu_ns,
                              lns, sig == 0ull ? 1 : 0, gpu_early);
                if (info != NULL) {
                    double sc0 = (double)gs->scale0;
                    double g_en =
                        ((double)gs->s0_hi + (double)gs->s0_lo) * (sc0 * sc0);
                    double g_ma = (double)gs->s1_hi * sc0;
                    double en = (g_en + c_en) / (double)desc->batch;
                    double ma = g_ma > c_ma ? g_ma : c_ma;
                    if (!isfinite(en) || !isfinite(ma)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->energy_s2 = en;
                        info->max_abs = ma;
                        info->gpu_ns = (double)gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_sht_fwd_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                                  desc, 0u, desc->batch, gin, 0u, aout, 0u, nil,
                                  0u, info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gs->err_flags);
            if (st == BM_OK && info != NULL) {
                double sc0 = (double)gs->scale0;
                double en = ((double)gs->s0_hi + (double)gs->s0_lo) *
                            (sc0 * sc0) / (double)desc->batch;
                double ma = (double)gs->s1_hi * sc0;
                if (!isfinite(en) || !isfinite(ma)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->energy_s2 = en;
                    info->max_abs = ma;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gfd_sht_inv_f32(bm_gpu_gfd *ctx, const bm_gfd_sht_desc *desc,
                                 void *alm_in_buf, void *grid_out_buf,
                                 const bm_gfd_params *params,
                                 bm_gfd_sht_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_sht_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> ain = (__bridge id<MTLBuffer>)alm_in_buf;
        id<MTLBuffer> gout = (__bridge id<MTLBuffer>)grid_out_buf;
        const uint64_t n_spec = bm_gfd_sht_n_spec(desc->l_max);
        const size_t s_b =
            (size_t)desc->batch * (size_t)n_spec * 2u * sizeof(float);
        const size_t g_b = (size_t)desc->batch * (size_t)desc->n_lat *
                           (size_t)desc->n_lon * sizeof(float);
        if (!check_range4(ain, 0u, s_b) || !check_range4(gout, 0u, g_b)) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[1] = {{gout, 0u, g_b}};
        const gfd_mtl_range ins[1] = {{ain, 0u, s_b}};
        if (check_gfd_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(ain) || is_private_buf(gout);
        if ((ctx->mode == BM_GFD_CPU || ctx->mode == BM_GFD_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }

        const double total_work = (double)desc->batch * (double)desc->n_lat *
                                  (double)(desc->l_max + 1u) *
                                  (double)(desc->l_max + 1u);
        bm_gfd_mode eff = ctx->mode;
        if (eff == BM_GFD_AUTO) {
            eff = (!has_priv && total_work <= 4e6) ? BM_GFD_CPU : BM_GFD_GPU;
        }
        if (eff == BM_GFD_CPU) {
            return bm_cpu_gfd_sht_inv_f32(desc, (const float *)ain.contents,
                                          (float *)gout.contents, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;

        if (eff == BM_GFD_HETERO && desc->batch >= 2u) {
            const uint64_t step_g =
                cacheline_step_u64((uint64_t)desc->n_lat * desc->n_lon * 4ull);
            const uint64_t step_s = cacheline_step_u64(n_spec * 8ull);
            const uint64_t step_lcm = (step_g / gcd_u64(step_g, step_s)) * step_s;
            const uint64_t key = mix_key(
                ((uint64_t)desc->batch << 32) | desc->l_max,
                ((uint64_t)desc->n_lat << 32) | desc->n_lon, desc->flags,
                threads);

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, GFD_OP_SHT_INV, key);
            const double frac = hetero_choose_frac(ctx, GFD_OP_SHT_INV, key,
                                                   total_work, 0.85);
            const uint32_t split = split_items_step(desc->batch, frac, step_lcm);
            if (hetero_prefer_gpu_only(ctx, GFD_OP_SHT_INV, key, desc->batch,
                                       split, total_work)) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_sht_inv_range(lazy_cache_get(ctx), ctx->dev, cb,
                                          ctx->sync_scratch, desc, 0u,
                                          desc->batch, ain, 0u, gout, 0u, nil,
                                          0u, info != NULL ? 1 : 0, 0);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                double gpu_ns = 0.0;
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st == BM_OK) {
                    const gpu_gfd_state *gs =
                        (const gpu_gfd_state *)ctx->sync_scratch
                            ->_sh[GFD_SC_SH_STATE]
                            .contents;
                    st = state_err_to_status(gs->err_flags);
                    if (st == BM_OK) {
                        hetero_record_gpu_only(ctx, GFD_OP_SHT_INV, key,
                                               total_work, (uint64_t)gpu_ns);
                        if (info != NULL) {
                            double sc0 = (double)gs->scale0;
                            double en = ((double)gs->s0_hi + (double)gs->s0_lo) *
                                        (sc0 * sc0) / (double)desc->batch;
                            double ma = (double)gs->s1_hi * sc0;
                            if (!isfinite(en) || !isfinite(ma)) {
                                st = BM_ERR_NONFINITE;
                            } else {
                                info->energy_s2 = en;
                                info->max_abs = ma;
                                info->gpu_ns = gpu_ns;
                            }
                        }
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gfd_sht_inv_f32(
                    desc, (const float *)ain.contents, (float *)gout.contents,
                    params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, GFD_OP_SHT_INV, key, total_work,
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
            st = encode_sht_inv_range(lazy_cache_get(ctx), ctx->dev, cb,
                                      ctx->sync_scratch, desc, 0u, split, ain,
                                      0u, gout, 0u, nil, 0u,
                                      info != NULL ? 1 : 0, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t_submit = bm_cpu_now_ns();
            [cb commit];

            double c_en = 0.0, c_ma = 0.0;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_gfd_sht_inv_range_f32(
                desc, (const float *)ain.contents, (float *)gout.contents,
                split, desc->batch, info != NULL ? &c_en : NULL,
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
                if (cb_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    cb_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall = bm_cpu_now_ns() - t_submit;
            bm_status gst = cb_st;
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            if (gst == BM_OK) gst = state_err_to_status(gs->err_flags);

            bm_status fst = merge_status(gst, cst);
            if (fst == BM_OK) {
                const double g_w = total_work * ((double)split / desc->batch);
                const double c_w = total_work - g_w;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns)
                        : 0ull;
                hetero_record(ctx, GFD_OP_SHT_INV, key, g_w, c_w, gns, cpu_ns,
                              lns, sig == 0ull ? 1 : 0, gpu_early);
                if (info != NULL) {
                    double sc0 = (double)gs->scale0;
                    double g_en =
                        ((double)gs->s0_hi + (double)gs->s0_lo) * (sc0 * sc0);
                    double g_ma = (double)gs->s1_hi * sc0;
                    double en = (g_en + c_en) / (double)desc->batch;
                    double ma = g_ma > c_ma ? g_ma : c_ma;
                    if (!isfinite(en) || !isfinite(ma)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->energy_s2 = en;
                        info->max_abs = ma;
                        info->gpu_ns = (double)gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_sht_inv_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                                  desc, 0u, desc->batch, ain, 0u, gout, 0u, nil,
                                  0u, info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gs->err_flags);
            if (st == BM_OK && info != NULL) {
                double sc0 = (double)gs->scale0;
                double en = ((double)gs->s0_hi + (double)gs->s0_lo) *
                            (sc0 * sc0) / (double)desc->batch;
                double ma = (double)gs->s1_hi * sc0;
                if (!isfinite(en) || !isfinite(ma)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->energy_s2 = en;
                    info->max_abs = ma;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gfd_swe_step_f32(bm_gpu_gfd *ctx, const bm_gfd_swe_desc *desc,
                                  void *zeta_in_buf, void *div_in_buf,
                                  void *phi_in_buf, void *zeta_out_buf,
                                  void *div_out_buf, void *phi_out_buf,
                                  void *u_out_buf, void *v_out_buf,
                                  const bm_gfd_params *params,
                                  bm_gfd_swe_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_swe_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if ((u_out_buf == NULL) != (v_out_buf == NULL)) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> zi = (__bridge id<MTLBuffer>)zeta_in_buf;
        id<MTLBuffer> di = (__bridge id<MTLBuffer>)div_in_buf;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)phi_in_buf;
        id<MTLBuffer> zo = (__bridge id<MTLBuffer>)zeta_out_buf;
        id<MTLBuffer> do_ = (__bridge id<MTLBuffer>)div_out_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)phi_out_buf;
        id<MTLBuffer> uo = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)v_out_buf;

        const size_t g_b =
            (size_t)desc->n_lat * (size_t)desc->n_lon * sizeof(float);
        if (!check_range4(zi, 0u, g_b) || !check_range4(di, 0u, g_b) ||
            !check_range4(pi, 0u, g_b) || !check_range4(zo, 0u, g_b) ||
            !check_range4(do_, 0u, g_b) || !check_range4(po, 0u, g_b) ||
            (uo != nil && !check_range4(uo, 0u, g_b)) ||
            (vo != nil && !check_range4(vo, 0u, g_b))) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[5] = {{zo, 0u, g_b},
                                       {do_, 0u, g_b},
                                       {po, 0u, g_b},
                                       {uo, 0u, g_b},
                                       {vo, 0u, g_b}};
        const gfd_mtl_range ins[3] = {
            {zi, 0u, g_b}, {di, 0u, g_b}, {pi, 0u, g_b}};
        if (check_gfd_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(zi) || is_private_buf(di) ||
                             is_private_buf(pi) || is_private_buf(zo) ||
                             is_private_buf(do_) || is_private_buf(po) ||
                             (uo != nil && is_private_buf(uo)) ||
                             (vo != nil && is_private_buf(vo));
        if ((ctx->mode == BM_GFD_CPU || ctx->mode == BM_GFD_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }

        bm_gfd_mode eff = ctx->mode;
        if (eff == BM_GFD_AUTO) {
            eff = (!has_priv && desc->n_lat <= 32u && desc->n_steps <= 2u)
                      ? BM_GFD_CPU
                      : BM_GFD_GPU;
        }
        if (eff == BM_GFD_CPU) {
            return bm_cpu_gfd_swe_step_f32(
                desc, (const float *)zi.contents, (const float *)di.contents,
                (const float *)pi.contents, (float *)zo.contents,
                (float *)do_.contents, (float *)po.contents,
                uo != nil ? (float *)uo.contents : NULL,
                vo != nil ? (float *)vo.contents : NULL, params, info);
        }

        // Single-CB GPU execution (also used by HETERO for strongly coupled global SWE)
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_swe_cb(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc,
                           zi, 0u, di, 0u, pi, 0u, zo, 0u, do_, 0u, po, 0u, uo,
                           0u, vo, 0u, nil, 0u, info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gs->err_flags);
            if (st == BM_OK && info != NULL) {
                double scp = (double)gs->scale0;
                double scu = (double)gs->scale1;
                double mass = ((double)gs->s0_hi + (double)gs->s0_lo) * scp;
                double ke =
                    ((double)gs->s1_hi + (double)gs->s1_lo) * scp * scu * scu;
                double pe =
                    ((double)gs->s2_hi + (double)gs->s2_lo) * scp * scp;
                double enst =
                    ((double)gs->s3_hi + (double)gs->s3_lo) * scp * scp;
                double msp = (double)gs->scale2 * scu;
                double energy = ke + pe;
                if (!isfinite(mass) || !isfinite(energy) || !isfinite(enst) ||
                    !isfinite(msp)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->total_mass = mass;
                    info->total_energy = energy;
                    info->enstrophy = enst;
                    info->max_speed = msp;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gfd_semilag_f32(bm_gpu_gfd *ctx,
                                 const bm_gfd_semilag_desc *desc,
                                 void *q_in_buf, void *u_buf, void *v_buf,
                                 void *w_buf, void *q_out_buf,
                                 const bm_gfd_params *params,
                                 bm_gfd_semilag_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_semilag_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> qi = (__bridge id<MTLBuffer>)q_in_buf;
        id<MTLBuffer> u = (__bridge id<MTLBuffer>)u_buf;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_buf;
        id<MTLBuffer> qo = (__bridge id<MTLBuffer>)q_out_buf;

        const size_t n = (size_t)desc->nz * (size_t)desc->ny * (size_t)desc->nx;
        const size_t b3 = n * sizeof(float);
        if (!check_range4(qi, 0u, b3) || !check_range4(u, 0u, b3) ||
            !check_range4(v, 0u, b3) || !check_range4(w, 0u, b3) ||
            !check_range4(qo, 0u, b3)) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[1] = {{qo, 0u, b3}};
        const gfd_mtl_range ins[4] = {
            {qi, 0u, b3}, {u, 0u, b3}, {v, 0u, b3}, {w, 0u, b3}};
        if (check_gfd_overlaps(outs, 1u, ins, 4u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(qi) || is_private_buf(u) ||
                             is_private_buf(v) || is_private_buf(w) ||
                             is_private_buf(qo);
        if ((ctx->mode == BM_GFD_CPU || ctx->mode == BM_GFD_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }

        bm_gfd_mode eff = ctx->mode;
        if (eff == BM_GFD_AUTO) {
            eff = (!has_priv && n <= 32768u) ? BM_GFD_CPU : BM_GFD_GPU;
        }
        if (eff == BM_GFD_CPU) {
            return bm_cpu_gfd_semilag_f32(
                desc, (const float *)qi.contents, (const float *)u.contents,
                (const float *)v.contents, (const float *)w.contents,
                (float *)qo.contents, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;

        if (eff == BM_GFD_HETERO && desc->nz >= 2u) {
            const uint64_t plane_b = (uint64_t)desc->ny * desc->nx * 4ull;
            const uint64_t step_z = cacheline_step_u64(plane_b);
            const double total_work = (double)n * (double)desc->n_steps;
            const uint64_t key = mix_key(
                ((uint64_t)desc->nz << 32) | ((uint64_t)desc->ny << 16) | desc->nx,
                ((uint64_t)desc->n_steps << 16) | ((uint64_t)desc->flags << 8) |
                    ((uint64_t)desc->bc_x << 4) | ((uint64_t)desc->bc_y << 2) |
                    (uint64_t)desc->bc_z,
                f32_bits(desc->dt), threads);

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, GFD_OP_SEMILAG, key);
            const double frac = hetero_choose_frac(ctx, GFD_OP_SEMILAG, key,
                                                   total_work, 0.80);
            const uint32_t split = split_items_step(desc->nz, frac, step_z);
            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gfd_semilag_f32(
                    desc, (const float *)qi.contents, (const float *)u.contents,
                    (const float *)v.contents, (const float *)w.contents,
                    (float *)qo.contents, params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, GFD_OP_SEMILAG, key, total_work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }

            if (desc->n_steps > 1u &&
                !ensure_sh(ctx->sync_scratch, ctx->dev, GFD_SC_SH_PP0, b3)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            id<MTLBuffer> pp_buf = ctx->sync_scratch->_sh[GFD_SC_SH_PP0];

            id<MTLBuffer> cur_b = qi;
            uint64_t sum_gns = 0ull, sum_cns = 0ull, sum_lns = 0ull;
            double c_mn = DBL_MAX, c_mx = -DBL_MAX, c_sm = 0.0, c_sq = 0.0;
            bm_status fst = BM_OK;
            int used_ts_any = 0;

            for (uint32_t s = 0u; s < desc->n_steps && fst == BM_OK; s++) {
                const int is_first = (s == 0u);
                const int is_last = (s + 1u == desc->n_steps);
                const int use_pp =
                    (!is_last && (((desc->n_steps - 1u - s) & 1u) != 0u));
                id<MTLBuffer> nxt_b = use_pp ? pp_buf : qo;

                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    fst = BM_ERR_METAL;
                    break;
                }
                st = encode_semilag_step_range(
                    lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc, 0u,
                    split, is_first, cur_b, u, v, w, nxt_b,
                    (is_last && info != NULL) ? 1 : 0);
                if (st != BM_OK) {
                    fst = st;
                    break;
                }
                const uint64_t sig =
                    (cal_wait || (is_last && info != NULL)) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_sub = bm_cpu_now_ns();
                [cb commit];

                const uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gfd_semilag_step_range_f32(
                    desc, (const float *)cur_b.contents,
                    (const float *)u.contents, (const float *)v.contents,
                    (const float *)w.contents, (float *)nxt_b.contents, split,
                    desc->nz, is_first,
                    (is_last && info != NULL) ? &c_mn : NULL,
                    (is_last && info != NULL) ? &c_mx : NULL,
                    (is_last && info != NULL) ? &c_sm : NULL,
                    (is_last && info != NULL) ? &c_sq : NULL, threads);
                const uint64_t cns = bm_cpu_now_ns() - ct0;
                sum_cns += cns;

                bm_status cb_st = BM_OK;
                uint64_t gns = 0ull;
                if (sig == 0ull) {
                    used_ts_any = 1;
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
                const uint64_t wall = bm_cpu_now_ns() - t_sub;
                sum_gns += gns;
                if (sig == 0ull) {
                    sum_lns += measure_gpu_launch_ns(cb, wall, gns, cns);
                }

                bm_status gst = cb_st;
                const gpu_gfd_state *gs =
                    (const gpu_gfd_state *)ctx->sync_scratch
                        ->_sh[GFD_SC_SH_STATE]
                        .contents;
                if (gst == BM_OK) gst = state_err_to_status(gs->err_flags);
                fst = merge_status(gst, cst);
                cur_b = nxt_b;
            }

            if (fst == BM_OK) {
                const double g_w = total_work * ((double)split / desc->nz);
                const double c_w = total_work - g_w;
                hetero_record(ctx, GFD_OP_SEMILAG, key, g_w, c_w, sum_gns,
                              sum_cns, sum_lns, used_ts_any, 0);
                if (info != NULL) {
                    const gpu_gfd_state *gs =
                        (const gpu_gfd_state *)ctx->sync_scratch
                            ->_sh[GFD_SC_SH_STATE]
                            .contents;
                    double sc0 = (double)gs->scale0;
                    double g_mn = (double)gs->s0_hi, g_mx = (double)gs->s0_lo;
                    double g_sm = ((double)gs->s1_hi + (double)gs->s1_lo) * sc0;
                    double g_sq =
                        ((double)gs->s2_hi + (double)gs->s2_lo) * (sc0 * sc0);
                    double mn = g_mn < c_mn ? g_mn : c_mn;
                    double mx = g_mx > c_mx ? g_mx : c_mx;
                    double sm = g_sm + c_sm;
                    double l2 = sqrt(g_sq + c_sq);
                    if (!isfinite(mn) || !isfinite(mx) || !isfinite(sm) ||
                        !isfinite(l2)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->min_val = mn;
                        info->max_val = mx;
                        info->sum_val = sm;
                        info->l2_norm = l2;
                        info->gpu_ns = (double)sum_gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU single-CB path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_semilag_cb(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                               desc, qi, 0u, u, 0u, v, 0u, w, 0u, qo, 0u, nil,
                               0u, info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gs->err_flags);
            if (st == BM_OK && info != NULL) {
                double sc0 = (double)gs->scale0;
                double mn = (double)gs->s0_hi;
                double mx = (double)gs->s0_lo;
                double sm = ((double)gs->s1_hi + (double)gs->s1_lo) * sc0;
                double l2 =
                    sqrt(((double)gs->s2_hi + (double)gs->s2_lo) * (sc0 * sc0));
                if (!isfinite(mn) || !isfinite(mx) || !isfinite(sm) ||
                    !isfinite(l2)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->min_val = mn;
                    info->max_val = mx;
                    info->sum_val = sm;
                    info->l2_norm = l2;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gfd_baroclinic_step_f32(
    bm_gpu_gfd *ctx, const bm_gfd_baroclinic_desc *desc, void *u_in_buf,
    void *v_in_buf, void *t_in_buf, void *eta_in_buf, void *u_out_buf,
    void *v_out_buf, void *t_out_buf, void *eta_out_buf,
    const bm_gfd_params *params, bm_gfd_baroclinic_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_baroclinic_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> ui = (__bridge id<MTLBuffer>)u_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)v_in_buf;
        id<MTLBuffer> ti = (__bridge id<MTLBuffer>)t_in_buf;
        id<MTLBuffer> ei = (__bridge id<MTLBuffer>)eta_in_buf;
        id<MTLBuffer> uo = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> to = (__bridge id<MTLBuffer>)t_out_buf;
        id<MTLBuffer> eo = (__bridge id<MTLBuffer>)eta_out_buf;

        const size_t n2 = (size_t)desc->ny * (size_t)desc->nx;
        const size_t n3 = (size_t)desc->nz * n2;
        const size_t b2 = n2 * sizeof(float);
        const size_t b3 = n3 * sizeof(float);
        if (!check_range4(ui, 0u, b3) || !check_range4(vi, 0u, b3) ||
            !check_range4(ti, 0u, b3) || !check_range4(ei, 0u, b2) ||
            !check_range4(uo, 0u, b3) || !check_range4(vo, 0u, b3) ||
            !check_range4(to, 0u, b3) || !check_range4(eo, 0u, b2)) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[4] = {
            {uo, 0u, b3}, {vo, 0u, b3}, {to, 0u, b3}, {eo, 0u, b2}};
        const gfd_mtl_range ins[4] = {
            {ui, 0u, b3}, {vi, 0u, b3}, {ti, 0u, b3}, {ei, 0u, b2}};
        if (check_gfd_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(ui) || is_private_buf(vi) ||
                             is_private_buf(ti) || is_private_buf(ei) ||
                             is_private_buf(uo) || is_private_buf(vo) ||
                             is_private_buf(to) || is_private_buf(eo);
        if ((ctx->mode == BM_GFD_CPU || ctx->mode == BM_GFD_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }

        bm_gfd_mode eff = ctx->mode;
        if (eff == BM_GFD_AUTO) {
            eff = (!has_priv && n3 <= 32768u) ? BM_GFD_CPU : BM_GFD_GPU;
        }
        if (eff == BM_GFD_CPU) {
            return bm_cpu_gfd_baroclinic_step_f32(
                desc, (const float *)ui.contents, (const float *)vi.contents,
                (const float *)ti.contents, (const float *)ei.contents,
                (float *)uo.contents, (float *)vo.contents,
                (float *)to.contents, (float *)eo.contents, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;
        const double dvol =
            (double)desc->dx * (double)desc->dy * (double)desc->dz;

        if (eff == BM_GFD_HETERO && desc->ny >= 4u &&
            (((uint64_t)desc->ny * (uint64_t)desc->nx * 4ull) & 127ull) == 0ull) {
            const uint64_t step_y =
                cacheline_step_u64((uint64_t)desc->nx * 4ull);
            const double total_work = (double)n3 * (double)desc->n_steps;
            const uint64_t key = mix_key(
                ((uint64_t)desc->nz << 32) | ((uint64_t)desc->ny << 16) | desc->nx,
                ((uint64_t)desc->n_steps << 16) | desc->flags,
                ((uint64_t)f32_bits(desc->nu_v) << 32) | f32_bits(desc->kappa_v),
                threads);

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, GFD_OP_BARO, key);
            const double frac = hetero_choose_frac(ctx, GFD_OP_BARO, key,
                                                   total_work, 0.80);
            const uint32_t split = split_items_step(desc->ny, frac, step_y);
            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gfd_baroclinic_step_f32(
                    desc, (const float *)ui.contents,
                    (const float *)vi.contents, (const float *)ti.contents,
                    (const float *)ei.contents, (float *)uo.contents,
                    (float *)vo.contents, (float *)to.contents,
                    (float *)eo.contents, params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, GFD_OP_BARO, key, total_work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }

            // Validate inputs up front on host
            const float *uf = (const float *)ui.contents;
            const float *vf = (const float *)vi.contents;
            const float *tf = (const float *)ti.contents;
            const float *ef = (const float *)ei.contents;
            for (size_t i = 0u; i < n3; i++) {
                if (!isfinite(uf[i]) || !isfinite(vf[i]) || !isfinite(tf[i])) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_NONFINITE;
                }
            }
            for (size_t i = 0u; i < n2; i++) {
                if (!isfinite(ef[i])) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_NONFINITE;
                }
            }

            const double dz_d = (double)desc->dz;
            const float r_u =
                (desc->nu_v > 0.0f)
                    ? (float)(((double)desc->dt * (double)desc->nu_v) /
                              (dz_d * dz_d))
                    : 0.0f;
            const float r_t =
                (desc->kappa_v > 0.0f)
                    ? (float)(((double)desc->dt * (double)desc->kappa_v) /
                              (dz_d * dz_d))
                    : 0.0f;
            if (!isfinite(r_u) || !isfinite(r_t)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_NONFINITE;
            }

            const int multi = (desc->n_steps > 1u);
            if (!ensure_sh(ctx->sync_scratch, ctx->dev, GFD_SC_SH_PP0, b3) ||
                !ensure_sh(ctx->sync_scratch, ctx->dev, GFD_SC_SH_PP1, b3) ||
                !ensure_sh(ctx->sync_scratch, ctx->dev, GFD_SC_SH_AUX2,
                           sizeof(gpu_baro_th_tbl)) ||
                (multi &&
                 (!ensure_sh(ctx->sync_scratch, ctx->dev, GFD_SC_SH_PP2, b3) ||
                  !ensure_sh(ctx->sync_scratch, ctx->dev, GFD_SC_SH_PP3, b3) ||
                  !ensure_sh(ctx->sync_scratch, ctx->dev, GFD_SC_SH_PP4, b3) ||
                  !ensure_sh(ctx->sync_scratch, ctx->dev, GFD_SC_SH_PP5, b2)))) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            gpu_baro_th_tbl *th =
                (gpu_baro_th_tbl *)ctx->sync_scratch->_sh[GFD_SC_SH_AUX2]
                    .contents;
            if (r_u > 0.0f) bm_gfd_baro_thomas_coeffs(desc->nz, r_u, th->inv_du, th->c_up_u);
            if (r_t > 0.0f) bm_gfd_baro_thomas_coeffs(desc->nz, r_t, th->inv_dt, th->c_up_t);

            id<MTLBuffer> phi_b = ctx->sync_scratch->_sh[GFD_SC_SH_PP0];
            id<MTLBuffer> w_b = ctx->sync_scratch->_sh[GFD_SC_SH_PP1];
            id<MTLBuffer> uc = ui, vc = vi, tc = ti, ec = ei;
            uint64_t sum_gns = 0ull, sum_cns = 0ull, sum_lns = 0ull;
            double c_ke = 0.0, c_ts = 0.0, c_ms = 0.0, c_me = 0.0;
            bm_status fst = BM_OK;
            int used_ts_any = 0;

            for (uint32_t s = 0u; s < desc->n_steps && fst == BM_OK; s++) {
                const int is_last = (s + 1u == desc->n_steps);
                const int use_sc =
                    (!is_last && (((desc->n_steps - 1u - s) & 1u) != 0u));
                id<MTLBuffer> un = use_sc ? ctx->sync_scratch->_sh[GFD_SC_SH_PP2] : uo;
                id<MTLBuffer> vn = use_sc ? ctx->sync_scratch->_sh[GFD_SC_SH_PP3] : vo;
                id<MTLBuffer> tn = use_sc ? ctx->sync_scratch->_sh[GFD_SC_SH_PP4] : to;
                id<MTLBuffer> en = use_sc ? ctx->sync_scratch->_sh[GFD_SC_SH_PP5] : eo;

                // Stage 1: Hydrostatic + eta split across y
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                if (cb1 == nil) { fst = BM_ERR_METAL; break; }
                st = encode_baro_hydro_range(lazy_cache_get(ctx), ctx->dev, cb1,
                                             ctx->sync_scratch, desc, 0u, split,
                                             uc, vc, tc, ec, en, phi_b, w_b);
                if (st != BM_OK) { fst = st; break; }
                const uint64_t sig1 = cal_wait ? 0ull : ++ctx->signal;
                if (sig1 != 0ull) [cb1 encodeSignalEvent:ctx->event value:sig1];
                const uint64_t ts1 = bm_cpu_now_ns();
                [cb1 commit];

                const uint64_t ct10 = bm_cpu_now_ns();
                bm_status cst1 = bm_cpu_gfd_baro_hydro_range_f32(
                    desc, (const float *)uc.contents, (const float *)vc.contents,
                    (const float *)tc.contents, (const float *)ec.contents,
                    (float *)en.contents, (float *)phi_b.contents,
                    (float *)w_b.contents, split, desc->ny, threads);
                const uint64_t cns1 = bm_cpu_now_ns() - ct10;
                sum_cns += cns1;

                bm_status cb1_st = BM_OK;
                uint64_t gns1 = 0ull;
                if (sig1 == 0ull) {
                    used_ts_any = 1;
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) cb1_st = BM_ERR_GPU;
                    else if (cb1.GPUEndTime > cb1.GPUStartTime && cb1.GPUStartTime > 0.0) {
                        gns1 = (uint64_t)((cb1.GPUEndTime - cb1.GPUStartTime) * 1e9);
                    }
                } else {
                    cb1_st = wait_event_spin(ctx, sig1);
                    if (cb1_st == BM_OK && cb1.status == MTLCommandBufferStatusError) {
                        cb1_st = BM_ERR_GPU;
                    }
                }
                const uint64_t wall1 = bm_cpu_now_ns() - ts1;
                sum_gns += gns1;
                if (sig1 == 0ull) sum_lns += measure_gpu_launch_ns(cb1, wall1, gns1, cns1);
                bm_status gst1 = cb1_st;
                const gpu_gfd_state *gs1 =
                    (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE].contents;
                if (gst1 == BM_OK) gst1 = state_err_to_status(gs1->err_flags);
                fst = merge_status(gst1, cst1);
                if (fst != BM_OK) break;

                // Stage 2: Advection + Thomas split across y
                id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                if (cb2 == nil) { fst = BM_ERR_METAL; break; }
                st = encode_baro_adv_range(
                    lazy_cache_get(ctx), ctx->dev, cb2, ctx->sync_scratch, desc, 0u,
                    split, r_u, r_t, uc, vc, tc, phi_b, w_b, en, un, vn, tn,
                    (is_last && info != NULL) ? 1 : 0);
                if (st != BM_OK) { fst = st; break; }
                const uint64_t sig2 =
                    (cal_wait || (is_last && info != NULL)) ? 0ull : ++ctx->signal;
                if (sig2 != 0ull) [cb2 encodeSignalEvent:ctx->event value:sig2];
                const uint64_t ts2 = bm_cpu_now_ns();
                [cb2 commit];

                const uint64_t ct20 = bm_cpu_now_ns();
                bm_status cst2 = bm_cpu_gfd_baro_adv_thomas_range_f32(
                    desc, (const float *)uc.contents, (const float *)vc.contents,
                    (const float *)tc.contents, (const float *)phi_b.contents,
                    (const float *)w_b.contents, (const float *)en.contents,
                    (float *)un.contents, (float *)vn.contents,
                    (float *)tn.contents, split, desc->ny,
                    (is_last && info != NULL) ? &c_ke : NULL,
                    (is_last && info != NULL) ? &c_ts : NULL,
                    (is_last && info != NULL) ? &c_ms : NULL,
                    (is_last && info != NULL) ? &c_me : NULL, threads);
                const uint64_t cns2 = bm_cpu_now_ns() - ct20;
                sum_cns += cns2;

                bm_status cb2_st = BM_OK;
                uint64_t gns2 = 0ull;
                if (sig2 == 0ull) {
                    used_ts_any = 1;
                    [cb2 waitUntilCompleted];
                    if (cb2.status != MTLCommandBufferStatusCompleted) cb2_st = BM_ERR_GPU;
                    else if (cb2.GPUEndTime > cb2.GPUStartTime && cb2.GPUStartTime > 0.0) {
                        gns2 = (uint64_t)((cb2.GPUEndTime - cb2.GPUStartTime) * 1e9);
                    }
                } else {
                    cb2_st = wait_event_spin(ctx, sig2);
                    if (cb2_st == BM_OK && cb2.status == MTLCommandBufferStatusError) {
                        cb2_st = BM_ERR_GPU;
                    }
                }
                const uint64_t wall2 = bm_cpu_now_ns() - ts2;
                sum_gns += gns2;
                if (sig2 == 0ull) sum_lns += measure_gpu_launch_ns(cb2, wall2, gns2, cns2);
                bm_status gst2 = cb2_st;
                const gpu_gfd_state *gs2 =
                    (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE].contents;
                if (gst2 == BM_OK) gst2 = state_err_to_status(gs2->err_flags);
                fst = merge_status(gst2, cst2);
                uc = un; vc = vn; tc = tn; ec = en;
            }

            if (fst == BM_OK) {
                const double g_w = total_work * ((double)split / desc->ny);
                const double c_w = total_work - g_w;
                hetero_record(ctx, GFD_OP_BARO, key, g_w, c_w, sum_gns, sum_cns,
                              sum_lns, used_ts_any, 0);
                if (info != NULL) {
                    const gpu_gfd_state *gs =
                        (const gpu_gfd_state *)ctx->sync_scratch
                            ->_sh[GFD_SC_SH_STATE]
                            .contents;
                    double scu = (double)gs->scale0;
                    double sct = (double)gs->scale1;
                    double g_ke =
                        ((double)gs->s0_hi + (double)gs->s0_lo) * (scu * scu);
                    double g_ts =
                        ((double)gs->s1_hi + (double)gs->s1_lo) * sct;
                    double g_ms = (double)gs->s2_hi * scu;
                    double g_me = (double)gs->s2_lo;
                    double ke = (g_ke + c_ke) * dvol;
                    double ts = g_ts + c_ts;
                    double ms = g_ms > c_ms ? g_ms : c_ms;
                    double me = g_me > c_me ? g_me : c_me;
                    if (!isfinite(ke) || !isfinite(ts) || !isfinite(ms) ||
                        !isfinite(me)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->kinetic_energy = ke;
                        info->tracer_sum = ts;
                        info->max_speed = ms;
                        info->max_abs_eta = me;
                        info->gpu_ns = (double)sum_gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU single-CB path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_baro_cb(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc,
                            ui, 0u, vi, 0u, ti, 0u, ei, 0u, uo, 0u, vo, 0u, to,
                            0u, eo, 0u, nil, 0u, info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gs->err_flags);
            if (st == BM_OK && info != NULL) {
                double scu = (double)gs->scale0;
                double sct = (double)gs->scale1;
                double ke = ((double)gs->s0_hi + (double)gs->s0_lo) *
                            (scu * scu) * dvol;
                double ts = ((double)gs->s1_hi + (double)gs->s1_lo) * sct;
                double ms = (double)gs->s2_hi * scu;
                double me = (double)gs->s2_lo;
                if (!isfinite(ke) || !isfinite(ts) || !isfinite(ms) ||
                    !isfinite(me)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->kinetic_energy = ke;
                    info->tracer_sum = ts;
                    info->max_speed = ms;
                    info->max_abs_eta = me;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gfd_letkf_f32(bm_gpu_gfd *ctx, const bm_gfd_letkf_desc *desc,
                               void *xb_in_buf, void *yb_in_buf,
                               void *y_obs_buf, void *r_var_buf,
                               void *obs_dist_buf, void *xa_out_buf,
                               void *xa_mean_out_buf,
                               const bm_gfd_params *params,
                               bm_gfd_letkf_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gfd_letkf_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_gfd_params_check(params);
    if (st != BM_OK) return st;
    if (obs_dist_buf != NULL && desc->loc_radius <= 0.0f) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> xbi = (__bridge id<MTLBuffer>)xb_in_buf;
        id<MTLBuffer> ybi = (__bridge id<MTLBuffer>)yb_in_buf;
        id<MTLBuffer> yo = (__bridge id<MTLBuffer>)y_obs_buf;
        id<MTLBuffer> rv = (__bridge id<MTLBuffer>)r_var_buf;
        id<MTLBuffer> od = (__bridge id<MTLBuffer>)obs_dist_buf;
        id<MTLBuffer> xao = (__bridge id<MTLBuffer>)xa_out_buf;
        id<MTLBuffer> xam = (__bridge id<MTLBuffer>)xa_mean_out_buf;

        const size_t xb_b = (size_t)desc->n_grid * (size_t)desc->n_state *
                            (size_t)desc->k_ens * sizeof(float);
        const size_t yb_b = (size_t)desc->n_grid * (size_t)desc->n_obs *
                            (size_t)desc->k_ens * sizeof(float);
        const size_t yo_b =
            (size_t)desc->n_grid * (size_t)desc->n_obs * sizeof(float);
        const size_t xm_b =
            (size_t)desc->n_grid * (size_t)desc->n_state * sizeof(float);

        if (!check_range4(xbi, 0u, xb_b) || !check_range4(ybi, 0u, yb_b) ||
            !check_range4(yo, 0u, yo_b) || !check_range4(rv, 0u, yo_b) ||
            (od != nil && !check_range4(od, 0u, yo_b)) ||
            !check_range4(xao, 0u, xb_b) ||
            (xam != nil && !check_range4(xam, 0u, xm_b))) {
            return BM_ERR_ARG;
        }
        const gfd_mtl_range outs[2] = {{xao, 0u, xb_b}, {xam, 0u, xm_b}};
        const gfd_mtl_range ins[5] = {{xbi, 0u, xb_b},
                                      {ybi, 0u, yb_b},
                                      {yo, 0u, yo_b},
                                      {rv, 0u, yo_b},
                                      {od, 0u, yo_b}};
        if (check_gfd_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(xbi) || is_private_buf(ybi) ||
                             is_private_buf(yo) || is_private_buf(rv) ||
                             (od != nil && is_private_buf(od)) ||
                             is_private_buf(xao) ||
                             (xam != nil && is_private_buf(xam));
        if ((ctx->mode == BM_GFD_CPU || ctx->mode == BM_GFD_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }

        const double total_work =
            (double)desc->n_grid *
            ((double)desc->n_obs * desc->k_ens * desc->k_ens +
             6.0 * (double)desc->k_ens * desc->k_ens * desc->k_ens);
        bm_gfd_mode eff = ctx->mode;
        if (eff == BM_GFD_AUTO) {
            eff = (!has_priv && desc->n_grid <= 32u) ? BM_GFD_CPU : BM_GFD_GPU;
        }
        if (eff == BM_GFD_CPU) {
            return bm_cpu_gfd_letkf_f32(
                desc, (const float *)xbi.contents, (const float *)ybi.contents,
                (const float *)yo.contents, (const float *)rv.contents,
                od != nil ? (const float *)od.contents : NULL,
                (float *)xao.contents,
                xam != nil ? (float *)xam.contents : NULL, params, info);
        }

        const uint32_t threads = params != NULL ? params->threads : 0u;

        if (eff == BM_GFD_HETERO && desc->n_grid >= 2u) {
            const uint64_t step_xa = cacheline_step_u64(
                (uint64_t)desc->n_state * (uint64_t)desc->k_ens * 4ull);
            const uint64_t step_xm =
                (xam != nil)
                    ? cacheline_step_u64((uint64_t)desc->n_state * 4ull)
                    : 1ull;
            const uint64_t step_lcm =
                (step_xa / gcd_u64(step_xa, step_xm)) * step_xm;
            const uint64_t key = mix_key(
                ((uint64_t)desc->n_grid << 32) | ((uint64_t)desc->n_obs << 16) |
                    ((uint64_t)desc->k_ens << 8) | desc->n_state,
                ((uint64_t)(od != nil) << 2) | ((uint64_t)(xam != nil) << 1) |
                    desc->flags,
                f32_bits(desc->inflation), threads);

            pthread_mutex_lock(&ctx->lock);
            const int cal_wait = want_hetero_cal_wait(ctx, GFD_OP_LETKF, key);
            const double frac = hetero_choose_frac(ctx, GFD_OP_LETKF, key,
                                                   total_work, 0.85);
            const uint32_t split =
                split_items_step(desc->n_grid, frac, step_lcm);
            if (split == 0u) {
                uint64_t ct0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_gfd_letkf_f32(
                    desc, (const float *)xbi.contents,
                    (const float *)ybi.contents, (const float *)yo.contents,
                    (const float *)rv.contents,
                    od != nil ? (const float *)od.contents : NULL,
                    (float *)xao.contents,
                    xam != nil ? (float *)xam.contents : NULL, params, info);
                uint64_t ct1 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    hetero_record_cpu_only(ctx, GFD_OP_LETKF, key, total_work,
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
            st = encode_letkf_range(
                lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch, desc, 0u, split,
                xbi, 0u, ybi, 0u, yo, 0u, rv, 0u, od, 0u, xao, 0u, xam, 0u, nil,
                0u, info != NULL ? 1 : 0, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t_submit = bm_cpu_now_ns();
            [cb commit];

            double c_bg = 0.0, c_an = 0.0, c_ma = 0.0;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_gfd_letkf_range_f32(
                desc, (const float *)xbi.contents, (const float *)ybi.contents,
                (const float *)yo.contents, (const float *)rv.contents,
                od != nil ? (const float *)od.contents : NULL,
                (float *)xao.contents,
                xam != nil ? (float *)xam.contents : NULL, split, desc->n_grid,
                info != NULL ? &c_bg : NULL, info != NULL ? &c_an : NULL,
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
                if (cb_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    cb_st = BM_ERR_GPU;
                }
            }
            const uint64_t wall = bm_cpu_now_ns() - t_submit;
            bm_status gst = cb_st;
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            if (gst == BM_OK) gst = state_err_to_status(gs->err_flags);

            bm_status fst = merge_status(gst, cst);
            if (fst == BM_OK) {
                const double g_w = total_work * ((double)split / desc->n_grid);
                const double c_w = total_work - g_w;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns)
                        : 0ull;
                hetero_record(ctx, GFD_OP_LETKF, key, g_w, c_w, gns, cpu_ns,
                              lns, sig == 0ull ? 1 : 0, gpu_early);
                if (info != NULL) {
                    double scb = (double)gs->scale0;
                    double sca = (double)gs->scale1;
                    double g_bg =
                        ((double)gs->s0_hi + (double)gs->s0_lo) * (scb * scb);
                    double g_an =
                        ((double)gs->s1_hi + (double)gs->s1_lo) * (sca * sca);
                    double g_ma = (double)gs->s2_hi;
                    double bg = (g_bg + c_bg) / (double)desc->n_grid;
                    double an = (g_an + c_an) / (double)desc->n_grid;
                    double ma = g_ma > c_ma ? g_ma : c_ma;
                    if (!isfinite(bg) || !isfinite(an) || !isfinite(ma)) {
                        fst = BM_ERR_NONFINITE;
                    } else {
                        info->mean_bg_var = bg;
                        info->mean_an_var = an;
                        info->max_abs_state = ma;
                        info->gpu_ns = (double)gns;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU path
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_letkf_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                                desc, 0u, desc->n_grid, xbi, 0u, ybi, 0u, yo,
                                0u, rv, 0u, od, 0u, xao, 0u, xam, 0u, nil, 0u,
                                info != NULL ? 1 : 0, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const gpu_gfd_state *gs =
                (const gpu_gfd_state *)ctx->sync_scratch->_sh[GFD_SC_SH_STATE]
                    .contents;
            st = state_err_to_status(gs->err_flags);
            if (st == BM_OK && info != NULL) {
                double scb = (double)gs->scale0;
                double sca = (double)gs->scale1;
                double bg = ((double)gs->s0_hi + (double)gs->s0_lo) *
                            (scb * scb) / (double)desc->n_grid;
                double an = ((double)gs->s1_hi + (double)gs->s1_lo) *
                            (sca * sca) / (double)desc->n_grid;
                double ma = (double)gs->s2_hi;
                if (!isfinite(bg) || !isfinite(an) || !isfinite(ma)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    info->mean_bg_var = bg;
                    info->mean_an_var = an;
                    info->max_abs_state = ma;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
