// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/porous.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU validators and range workers from src/cpu_porous.c.
HIDDEN bm_status bm_porous_validate_darcy3d_range(
    const bm_porous_darcy3d_desc *d, const float *perm, const float *rhs,
    const float *well_idx, const float *well_bhp, uint32_t b_lo, uint32_t b_hi);
HIDDEN bm_status bm_porous_cpu_darcy3d_range(
    const bm_porous_darcy3d_desc *d, const float *perm, const float *rhs,
    const float *well_idx, const float *well_bhp, float *p_out, float *ux_out,
    float *uy_out, float *uz_out, uint32_t b_lo, uint32_t b_hi,
    uint32_t threads, bm_porous_info *info_opt);
HIDDEN bm_status bm_porous_validate_impes(const bm_porous_impes_desc *d,
                                          const float *perm, const float *phi,
                                          const float *sw_in,
                                          const float *q_rate);
HIDDEN bm_status bm_porous_validate_dp_range(
    const bm_porous_dual_poro_desc *d, const float *pf_in, const float *pm_in,
    const float *kf, const float *sf, const float *sm, const float *q_src,
    uint32_t b_lo, uint32_t b_hi);
HIDDEN bm_status bm_porous_cpu_dual_poro_range(
    const bm_porous_dual_poro_desc *d, const float *pf_in, const float *pm_in,
    const float *kf, const float *sf, const float *sm, const float *q_src,
    float *pf_out, float *pm_out, uint32_t b_lo, uint32_t b_hi,
    uint32_t threads);
HIDDEN bm_status bm_porous_validate_transport(
    const bm_porous_transport_desc *d, const float *c_in, const float *vx_in,
    const float *vy_in, const float *vz_in, const float *src_in);
HIDDEN bm_status bm_porous_cpu_transport_step_zrange(
    const bm_porous_transport_desc *d, const float *c_in, const float *vx_in,
    const float *vy_in, const float *vz_in, const float *src_in, float *c_out,
    uint32_t z_lo, uint32_t z_hi, uint32_t threads);
HIDDEN bm_status bm_porous_peaceman_r0_coeff(const float *geom7, float mu,
                                             float *r0_out, float *cw_out);
HIDDEN bm_status bm_porous_validate_esmda_range(
    const bm_porous_esmda_desc *d, const float *m_in, const float *d_obs,
    const float *obs_std, const float *alpha, const uint32_t *well_cell,
    const float *well_geom, const float *obs_mat, uint32_t b_lo, uint32_t b_hi);
HIDDEN bm_status bm_porous_cpu_esmda_range(
    const bm_porous_esmda_desc *d, const float *m_in, const float *d_obs,
    const float *obs_std, const float *alpha, const uint32_t *well_cell,
    const float *well_geom, const float *obs_mat, float *m_out, float *d_out,
    float *r0_out, float *misfit_out, uint32_t b_lo, uint32_t b_hi,
    uint32_t threads, double *prior_mis_out, double *post_mis_out);
HIDDEN void bm_porous_darcy3d_host_diag(
    const bm_porous_darcy3d_desc *d, const float *perm, const float *rhs,
    const float *well_idx, const float *well_bhp, const float *p_out,
    uint32_t b_lo, uint32_t b_hi, double *max_div_out, double *keff_out);

// ---------------------------------------------------------------------------
// Constants, Validation Helpers, and Host/MSL Parameter Structs
// ---------------------------------------------------------------------------

#define POROUS_PI 3.14159265358979323846264338327950288
#define POROUS_SPIN_TIMEOUT_NS 60000000000ull
#define POROUS_TG 256u
#define POROUS_ST_RANGE 1u
#define POROUS_ST_NONFIN 2u
#define POROUS_MAX_SCRATCH_TOTAL ((uint64_t)4ull << 30)
#define POROUS_VAL_MAX_TGS 1024u
#define POROUS_DOT_MAX_TGS 512u
#define POROUS_MG_MAX_LEVELS 10u
#define POROUS_IND_SLOTS 32u

#define POROUS_HETERO_RATE_WEIGHT 0.40
#define POROUS_HETERO_SNAP_RATIO 1.35
#define POROUS_HETERO_OH_CAP_NS 40000ull
#define POROUS_HETERO_MIN_FRAC 0.08
#define POROUS_HETERO_MAX_FRAC 0.992
#define POROUS_HETERO_HYSTERESIS 0.015
#define POROUS_HETERO_RECAL_CALLS 64u
#define POROUS_HETERO_PROBE_SHIFT_MAX 6u
#define POROUS_HETERO_WALL_CREEP 1.03

enum {
    POROUS_OP_DARCY = 0,
    POROUS_OP_IMPES = 1,
    POROUS_OP_BIOT = 2,
    POROUS_OP_DUAL_PORO = 3,
    POROUS_OP_TRANSPORT = 4,
    POROUS_OP_ESMDA = 5,
    POROUS_OP_COUNT = 6
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_porous_mode m)
{
    return m >= BM_POROUS_AUTO && m <= BM_POROUS_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off,
                              uint64_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > (uint64_t)(buf.length - off)) return 0;
    if (need > (uint64_t)UINT32_MAX || off > (uint64_t)UINT32_MAX - need) {
        return 0;
    }
    return 1;
}

typedef struct porous_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    uint64_t len;
} porous_mtl_range;

static inline int mtl_ranges_overlap(porous_mtl_range a, porous_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0ull || b.len == 0ull ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (uint64_t)(b.off - a.off) < a.len;
    return (uint64_t)(a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const porous_mtl_range *outs, size_t n_outs,
                              const porous_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0ull) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t div_up_u32(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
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

static inline uint64_t align128_step(uint64_t stride_bytes)
{
    if (stride_bytes == 0ull) return 1ull;
    return 128ull / gcd_u64(128ull, stride_bytes);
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

static uint32_t resolve_threads(const bm_porous_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap =
        work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_POROUS_MAX_THREADS) nt = BM_POROUS_MAX_THREADS;
    return nt;
}

static inline bm_status flags_status(uint32_t f)
{
    if ((f & POROUS_ST_NONFIN) != 0u) return BM_ERR_NONFINITE;
    if ((f & POROUS_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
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

static void host_vec_stats(const float *a, size_t n, double *rms_out,
                           double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct porous_cg_state {
    float b_max, b_norm, rz_hi, rz_lo;
    float rz_new_hi, rz_new_lo, dq_hi, dq_lo;
    float alpha, beta, r_norm, tol_bnorm;
    uint32_t converged, iters_used, kmax_bits, pad0;
} porous_cg_state;

typedef struct porous_ind_p {
    uint32_t n_slots, pad0, pad1, pad2;
    uint32_t gx[POROUS_IND_SLOTS];
} porous_ind_p;

typedef struct porous_mg_p {
    uint32_t nx, ny, nz, color;
    uint32_t fnx, fny, fnz, cnx;
    uint32_t cny, cnz, off_a, off_b;
    uint32_t off_c, off_d, n_tot, flags;
    float tol, s0, s1, s2;
} porous_mg_p;

typedef struct porous_darcy_p {
    uint32_t nx, ny, nz, batch;
    uint32_t b_idx, bc, has_well, mask;
    float mu, dx, dy, dz;
    float p_left, p_right, h_max, pad0;
} porous_darcy_p;

typedef struct porous_impes_p {
    uint32_t nx, ny, nz, bc;
    uint32_t has_q, is_sub0, pad0, pad1;
    float dt_sub, dx, dy, dz;
    float mu_w, mu_o, swr, sor;
    float krw_max, kro_max, nw, no;
    float pc_entry, nc, u_inj, p_out;
    float h_max, pad2, pad3, pad4;
} porous_impes_p;

typedef struct porous_biot_p {
    uint32_t nx, ny, nz, dim;
    uint32_t fnx, fny, fnz, cnx;
    uint32_t cny, cnz, bc, mask;
    uint32_t deg_step, zero_init, off_a, off_b;
    float dx, dy, dz, vol_scale;
    float lam, mu, h_mod, alpha;
    float inv_m, beta_fs, kappa, dt;
    float sigma_top, p_top, cheb_w, pad0;
} porous_biot_p;

typedef struct porous_dp_p {
    uint32_t batch, b_start, nx, ny;
    uint32_t n_steps, bc, has_q, pad0;
    float dt, dx, dy, theta;
    float mu, sigma, km, k_mat_flow;
    float p_bc, pad1, pad2, pad3;
} porous_dp_p;

typedef struct porous_trans_p {
    uint32_t nx, ny, nz, z_lo;
    uint32_t z_hi, limiter, sorption, bc;
    uint32_t has_v, has_src, has_base, pad0;
    float dt, dx, dy, dz;
    float vx0, vy0, vz0, d_mol;
    float alpha_l, alpha_t, kd_lin, q_max;
    float k_lang, decay_lam, c_inlet, dxx0;
    float dyy0, dzz0, pad1, pad2;
} porous_trans_p;

typedef struct porous_esmda_p {
    uint32_t batch, b_start, M, Ne;
    uint32_t Nd, Na, step_k, obs_mode;
    uint32_t seed_lo, seed_hi, mask, pad0;
    float k_ref, mu, inv_nm1, alpha_def;
} porous_esmda_p;

typedef struct porous_sum_p {
    uint32_t n0, n1, kind, pad0;
} porous_sum_p;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Utilities, Exact Philox, TwoSum, Shared Galerkin MG-PCG
// ---------------------------------------------------------------------------

static NSString *porous_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "#define POROUS_TG 256u\n"
        "#define POROUS_ST_RANGE 1u\n"
        "#define POROUS_ST_NONFIN 2u\n"
        "#define POROUS_IND_SLOTS 32u\n"
        "#define POROUS_PI 3.14159265358979323846f\n"
        "\n"
        "struct CgState {\n"
        "    float b_max, b_norm, rz_hi, rz_lo;\n"
        "    float rz_new_hi, rz_new_lo, dq_hi, dq_lo;\n"
        "    float alpha, beta, r_norm, tol_bnorm;\n"
        "    uint converged, iters_used, kmax_bits, pad0;\n"
        "};\n"
        "struct IndP {\n"
        "    uint n_slots, pad0, pad1, pad2;\n"
        "    uint gx[POROUS_IND_SLOTS];\n"
        "};\n"
        "struct MgP {\n"
        "    uint nx, ny, nz, color;\n"
        "    uint fnx, fny, fnz, cnx;\n"
        "    uint cny, cnz, off_a, off_b;\n"
        "    uint off_c, off_d, n_tot, flags;\n"
        "    float tol, s0, s1, s2;\n"
        "};\n"
        "struct DarcyP {\n"
        "    uint nx, ny, nz, batch, b_idx, bc, has_well, mask;\n"
        "    float mu, dx, dy, dz, p_left, p_right, h_max, pad0;\n"
        "};\n"
        "struct ImpesP {\n"
        "    uint nx, ny, nz, bc, has_q, is_sub0, pad0, pad1;\n"
        "    float dt_sub, dx, dy, dz, mu_w, mu_o, swr, sor;\n"
        "    float krw_max, kro_max, nw, no, pc_entry, nc, u_inj, p_out;\n"
        "    float h_max, pad2, pad3, pad4;\n"
        "};\n"
        "struct BiotP {\n"
        "    uint nx, ny, nz, dim, fnx, fny, fnz, cnx;\n"
        "    uint cny, cnz, bc, mask, deg_step, zero_init, off_a, off_b;\n"
        "    float dx, dy, dz, vol_scale, lam, mu, h_mod, alpha;\n"
        "    float inv_m, beta_fs, kappa, dt, sigma_top, p_top, cheb_w, pad0;\n"
        "};\n"
        "struct DpP {\n"
        "    uint batch, b_start, nx, ny, n_steps, bc, has_q, pad0;\n"
        "    float dt, dx, dy, theta, mu, sigma, km, k_mat_flow;\n"
        "    float p_bc, pad1, pad2, pad3;\n"
        "};\n"
        "struct TransP {\n"
        "    uint nx, ny, nz, z_lo, z_hi, limiter, sorption, bc;\n"
        "    uint has_v, has_src, has_base, pad0;\n"
        "    float dt, dx, dy, dz, vx0, vy0, vz0, d_mol;\n"
        "    float alpha_l, alpha_t, kd_lin, q_max;\n"
        "    float k_lang, decay_lam, c_inlet, dxx0;\n"
        "    float dyy0, dzz0, pad1, pad2;\n"
        "};\n"
        "struct EsmdaP {\n"
        "    uint batch, b_start, M, Ne, Nd, Na, step_k, obs_mode;\n"
        "    uint seed_lo, seed_hi, mask, pad0;\n"
        "    float k_ref, mu, inv_nm1, alpha_def;\n"
        "};\n"
        "struct SumP { uint n0, n1, kind, pad0; };\n"
        "\n"
        "static inline void st_or(device atomic_uint *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(st, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline uint st_load(device const atomic_uint *st) {\n"
        "    return atomic_load_explicit(st, memory_order_relaxed);\n"
        "}\n"
        "static inline float harm_k(float ka, float kb) {\n"
        "    float lo = ka < kb ? ka : kb;\n"
        "    float hi = ka < kb ? kb : ka;\n"
        "    if (hi <= 0.0f) return 0.0f;\n"
        "    float r = lo / hi;\n"
        "    return lo / (0.5f + 0.5f * r);\n"
        "}\n"
        "static inline float norm3_safe(float x, float y, float z) {\n"
        "    float ax = fabs(x), ay = fabs(y), az = fabs(z);\n"
        "    float m = ax > ay ? ax : ay;\n"
        "    if (az > m) m = az;\n"
        "    if (m <= 0.0f) return 0.0f;\n"
        "    float rx = ax / m, ry = ay / m, rz = az / m;\n"
        "    return m * sqrt(rx * rx + ry * ry + rz * rz);\n"
        "}\n"
        "static inline float fast_pow_pos(float x, float p) {\n"
        "    if (x <= 0.0f) return 0.0f;\n"
        "    if (p == 1.0f) return x;\n"
        "    if (p == 2.0f) return x * x;\n"
        "    if (p == 3.0f) return x * x * x;\n"
        "    if (p == 0.0f) return 1.0f;\n"
        "    return pow(x, p);\n"
        "}\n"
        "static inline float2 df2_add(float2 a, float2 b) {\n"
        "    float s = a.x + b.x;\n"
        "    float v = s - a.x;\n"
        "    float e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;\n"
        "    float hi = s + e;\n"
        "    return float2(hi, e - (hi - s));\n"
        "}\n"
        "static inline float2 df2_mul_f(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return float2(p, e);\n"
        "}\n"
        "static inline float2 df2_tg_sum(float2 v, uint tid, uint tg_sz,\n"
        "                                threadgroup float2 *sm) {\n"
        "    sm[tid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = tg_sz >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) sm[tid] = df2_add(sm[tid], sm[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return sm[0];\n"
        "}\n"
        "static inline uint4 philox4x32_10(uint c0, uint c1, uint c2, uint c3,\n"
        "                                  uint k0, uint k1) {\n"
        "    for (int r = 0; r < 10; r++) {\n"
        "        uint hi0 = mulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;\n"
        "        uint hi1 = mulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;\n"
        "        uint n0 = hi1 ^ c1 ^ k0;\n"
        "        uint n1 = lo1;\n"
        "        uint n2 = hi0 ^ c3 ^ k1;\n"
        "        uint n3 = lo0;\n"
        "        c0 = n0; c1 = n1; c2 = n2; c3 = n3;\n"
        "        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "static inline float exact_logf_u01(float x) {\n"
        "    uint bits = as_type<uint>(x);\n"
        "    int e = int(bits >> 23u) - 127;\n"
        "    float m = as_type<float>((bits & 0x007FFFFFu) | 0x3F800000u);\n"
        "    if (m > 1.4142135623730951f) { m = m * 0.5f; e += 1; }\n"
        "    float f = m - 1.0f;\n"
        "    float f2 = f * f;\n"
        "    float p = 7.0376836292e-2f;\n"
        "    p = p * f - 1.1514610310e-1f;\n"
        "    p = p * f + 1.1676998740e-1f;\n"
        "    p = p * f - 1.2420140846e-1f;\n"
        "    p = p * f + 1.4249322787e-1f;\n"
        "    p = p * f - 1.6668057665e-1f;\n"
        "    p = p * f + 2.0000714765e-1f;\n"
        "    p = p * f - 2.4999993993e-1f;\n"
        "    p = p * f + 3.3333331174e-1f;\n"
        "    float ef = float(e);\n"
        "    float poly = ((p * (f2 * f)) - (0.5f * f2)) + f;\n"
        "    return (poly + (ef * -2.12194440e-4f)) + (ef * 0.693359375f);\n"
        "}\n"
        "static inline float2 exact_sincos_turn(float u) {\n"
        "    float x = u * 8.0f;\n"
        "    uint oct = uint(x) & 7u;\n"
        "    float frac = x - float(uint(x));\n"
        "    float t = (((oct & 1u) != 0u) ? (1.0f - frac) : frac) * 0.7853981634f;\n"
        "    float t2 = t * t;\n"
        "    float sp = t * (1.0f + t2 * (-1.66666657e-1f + t2 * (8.33330210e-3f + t2 * -1.98074187e-4f)));\n"
        "    float cp = 1.0f + t2 * (-0.5f + t2 * (4.16666418e-2f + t2 * -1.38873163e-3f));\n"
        "    float a = ((oct == 0u || oct == 3u || oct == 4u || oct == 7u) ? sp : cp);\n"
        "    float b = ((oct == 0u || oct == 3u || oct == 4u || oct == 7u) ? cp : sp);\n"
        "    float sv = (oct >= 4u) ? -a : a;\n"
        "    float cv = (oct >= 2u && oct <= 5u) ? -b : b;\n"
        "    return float2(sv, cv);\n"
        "}\n"
        "static inline float4 philox_normal4(uint c0, uint c1, uint c2, uint c3,\n"
        "                                    uint k0, uint k1) {\n"
        "    uint4 r = philox4x32_10(c0, c1, c2, c3, k0, k1);\n"
        "    float inv24 = 1.0f / 16777216.0f;\n"
        "    float u0 = (float(r.x >> 8u) + 0.5f) * inv24;\n"
        "    float u1 = (float(r.y >> 8u) + 0.5f) * inv24;\n"
        "    float u2 = (float(r.z >> 8u) + 0.5f) * inv24;\n"
        "    float u3 = (float(r.w >> 8u) + 0.5f) * inv24;\n"
        "    float rad0 = sqrt(-2.0f * exact_logf_u01(u0));\n"
        "    float rad1 = sqrt(-2.0f * exact_logf_u01(u2));\n"
        "    float2 sc0 = exact_sincos_turn(u1);\n"
        "    float2 sc1 = exact_sincos_turn(u3);\n"
        "    return float4(rad0 * sc0.y, rad0 * sc0.x, rad1 * sc1.y, rad1 * sc1.x);\n"
        "}\n"
        "\n"
        "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < n; i += gsz) buf[i] = 0u;\n"
        "}\n"
        "kernel void k_check_fin(device const float *buf [[buffer(0)]],\n"
        "                        device atomic_uint *st [[buffer(1)]],\n"
        "                        constant uint &n [[buffer(2)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        if (!isfinite(buf[i])) st_or(st, POROUS_ST_NONFIN);\n"
        "    }\n"
        "}\n"
        "kernel void k_summary(device const float *a [[buffer(0)]],\n"
        "                      device const float *pri [[buffer(1)]],\n"
        "                      device const atomic_uint *st [[buffer(2)]],\n"
        "                      device float *out [[buffer(3)]],\n"
        "                      constant SumP &p [[buffer(4)]],\n"
        "                      uint tid [[thread_position_in_threadgroup]]) {\n"
        "    alignas(16) threadgroup float sm_pk[POROUS_TG];\n"
        "    alignas(16) threadgroup float2 sm_sq[POROUS_TG];\n"
        "    float pk = 0.0f;\n"
        "    for (uint i = tid; i < p.n0; i += POROUS_TG) {\n"
        "        float v = a[i];\n"
        "        if (!isfinite(v)) { pk = INFINITY; break; }\n"
        "        float av = fabs(v);\n"
        "        if (av > pk) pk = av;\n"
        "    }\n"
        "    sm_pk[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = POROUS_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            float b = sm_pk[tid + s];\n"
        "            if (!isfinite(b) || b > sm_pk[tid]) sm_pk[tid] = b;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float gpk = sm_pk[0];\n"
        "    float2 ssq = float2(0.0f, 0.0f);\n"
        "    if (isfinite(gpk) && gpk > 0.0f) {\n"
        "        for (uint i = tid; i < p.n0; i += POROUS_TG) {\n"
        "            float q = a[i] / gpk;\n"
        "            ssq = df2_add(ssq, df2_mul_f(q, q));\n"
        "        }\n"
        "    }\n"
        "    float2 tot = df2_tg_sum(ssq, tid, POROUS_TG, sm_sq);\n"
        "    if (tid == 0u) {\n"
        "        uint f = st_load(st);\n"
        "        float code = ((f & POROUS_ST_NONFIN) != 0u) ? 1.0f :\n"
        "                     (((f & POROUS_ST_RANGE) != 0u) ? 2.0f : 0.0f);\n"
        "        float rms = (isfinite(gpk) && gpk > 0.0f && p.n0 > 0u)\n"
        "                        ? (gpk * sqrt(tot.x / float(p.n0)))\n"
        "                        : 0.0f;\n"
        "        out[0] = code == 0.0f ? rms : 0.0f;\n"
        "        out[1] = code == 0.0f ? (isfinite(gpk) ? gpk : 0.0f) : 0.0f;\n"
        "        out[2] = (code == 0.0f && p.n1 > 0u) ? pri[0] : 0.0f;\n"
        "        out[3] = code;\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Shared 3D/2D Exact-Galerkin MG-PCG Kernels ---\n"
        "kernel void k_mg_compute_diag(device float4 *coeff [[buffer(0)]],\n"
        "                              device const float *dbc [[buffer(1)]],\n"
        "                              constant MgP &p [[buffer(2)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid >= n) return;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy;\n"
        "    uint rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx;\n"
        "    uint i = rem - j * p.nx;\n"
        "    float4 c = coeff[p.off_a + gid];\n"
        "    float d = dbc[p.off_a + gid] + c.x + c.y + c.z;\n"
        "    if (i > 0u) d += coeff[p.off_a + gid - 1u].x;\n"
        "    if (j > 0u) d += coeff[p.off_a + gid - p.nx].y;\n"
        "    if (k > 0u) d += coeff[p.off_a + gid - sxy].z;\n"
        "    c.w = d;\n"
        "    coeff[p.off_a + gid] = c;\n"
        "}\n"
        "kernel void k_mg_coarsen(device float4 *coeff [[buffer(0)]],\n"
        "                         device float *dbc [[buffer(1)]],\n"
        "                         constant MgP &p [[buffer(2)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    uint cn = p.cnx * p.cny * p.cnz;\n"
        "    if (gid >= cn) return;\n"
        "    uint csxy = p.cnx * p.cny;\n"
        "    uint fsxy = p.fnx * p.fny;\n"
        "    uint ck = gid / csxy;\n"
        "    uint rem = gid - ck * csxy;\n"
        "    uint cj = rem / p.cnx;\n"
        "    uint ci = rem - cj * p.cnx;\n"
        "    uint fk0 = ck * 2u, fk1 = (fk0 + 1u < p.fnz) ? (fk0 + 1u) : fk0;\n"
        "    uint fj0 = cj * 2u, fj1 = (fj0 + 1u < p.fny) ? (fj0 + 1u) : fj0;\n"
        "    uint fi0 = ci * 2u, fi1 = (fi0 + 1u < p.fnx) ? (fi0 + 1u) : fi0;\n"
        "    bool hx = (fi0 + 1u < p.fnx), hy = (fj0 + 1u < p.fny), hz = (fk0 + 1u < p.fnz);\n"
        "    float ds = 0.0f;\n"
        "    for (uint fk = fk0; fk <= fk1; fk++) {\n"
        "        for (uint fj = fj0; fj <= fj1; fj++) {\n"
        "            uint fr = p.off_a + fk * fsxy + fj * p.fnx;\n"
        "            ds += dbc[fr + fi0];\n"
        "            if (hx) ds += dbc[fr + fi1];\n"
        "        }\n"
        "    }\n"
        "    dbc[p.off_b + gid] = ds;\n"
        "    float txs = 0.0f;\n"
        "    if (ci + 1u < p.cnx && hx) {\n"
        "        for (uint fk = fk0; fk <= fk1; fk++)\n"
        "            for (uint fj = fj0; fj <= fj1; fj++)\n"
        "                txs += coeff[p.off_a + fk * fsxy + fj * p.fnx + fi1].x;\n"
        "    }\n"
        "    float tys = 0.0f;\n"
        "    if (cj + 1u < p.cny && hy) {\n"
        "        for (uint fk = fk0; fk <= fk1; fk++) {\n"
        "            uint fr = p.off_a + fk * fsxy + fj1 * p.fnx;\n"
        "            tys += coeff[fr + fi0].y;\n"
        "            if (hx) tys += coeff[fr + fi1].y;\n"
        "        }\n"
        "    }\n"
        "    float tzs = 0.0f;\n"
        "    if (ck + 1u < p.cnz && hz) {\n"
        "        for (uint fj = fj0; fj <= fj1; fj++) {\n"
        "            uint fr = p.off_a + fk1 * fsxy + fj * p.fnx;\n"
        "            tzs += coeff[fr + fi0].z;\n"
        "            if (hx) tzs += coeff[fr + fi1].z;\n"
        "        }\n"
        "    }\n"
        "    coeff[p.off_b + gid] = float4(txs, tys, tzs, 0.0f);\n"
        "}\n"
        "kernel void k_mg_rbgs(device const float4 *coeff [[buffer(0)]],\n"
        "                      device const float *r [[buffer(1)]],\n"
        "                      device float *z [[buffer(2)]],\n"
        "                      constant MgP &p [[buffer(3)]],\n"
        "                      uint gid [[thread_position_in_grid]]) {\n"
        "    uint nx_h = (p.nx + 1u) >> 1u;\n"
        "    uint n_h = p.nz * p.ny * nx_h;\n"
        "    if (gid >= n_h) return;\n"
        "    uint rxy = p.ny * nx_h;\n"
        "    uint k = gid / rxy;\n"
        "    uint rem = gid - k * rxy;\n"
        "    uint j = rem / nx_h;\n"
        "    uint ih = rem - j * nx_h;\n"
        "    uint i = (ih << 1u) + ((k + j + p.color) & 1u);\n"
        "    if (i >= p.nx) return;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint idx = k * sxy + j * p.nx + i;\n"
        "    float4 c = coeff[p.off_a + idx];\n"
        "    if (c.w <= 0.0f) return;\n"
        "    float s = r[p.off_b + idx];\n"
        "    if (p.flags == 0u) {\n"
        "        if (i > 0u) s += coeff[p.off_a + idx - 1u].x * z[p.off_c + idx - 1u];\n"
        "        if (i + 1u < p.nx) s += c.x * z[p.off_c + idx + 1u];\n"
        "        if (j > 0u) s += coeff[p.off_a + idx - p.nx].y * z[p.off_c + idx - p.nx];\n"
        "        if (j + 1u < p.ny) s += c.y * z[p.off_c + idx + p.nx];\n"
        "        if (k > 0u) s += coeff[p.off_a + idx - sxy].z * z[p.off_c + idx - sxy];\n"
        "        if (k + 1u < p.nz) s += c.z * z[p.off_c + idx + sxy];\n"
        "    }\n"
        "    z[p.off_c + idx] = s / c.w;\n"
        "}\n"
        "// Fused fine residual (r - A*z) + 2x2x2 Galerkin restriction into coarse r_c.\n"
        "kernel void k_mg_res_restrict(device const float4 *coeff [[buffer(0)]],\n"
        "                              device const float *rf [[buffer(1)]],\n"
        "                              device const float *zf [[buffer(2)]],\n"
        "                              device float *rc [[buffer(3)]],\n"
        "                              constant MgP &p [[buffer(4)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    uint cn = p.cnx * p.cny * p.cnz;\n"
        "    if (gid >= cn) return;\n"
        "    uint csxy = p.cnx * p.cny, fsxy = p.fnx * p.fny;\n"
        "    uint ck = gid / csxy;\n"
        "    uint rem = gid - ck * csxy;\n"
        "    uint cj = rem / p.cnx;\n"
        "    uint ci = rem - cj * p.cnx;\n"
        "    uint fk0 = ck * 2u, fk1 = (fk0 + 1u < p.fnz) ? (fk0 + 1u) : fk0;\n"
        "    uint fj0 = cj * 2u, fj1 = (fj0 + 1u < p.fny) ? (fj0 + 1u) : fj0;\n"
        "    uint fi0 = ci * 2u, fi1 = (fi0 + 1u < p.fnx) ? (fi0 + 1u) : fi0;\n"
        "    float sum = 0.0f;\n"
        "    for (uint fk = fk0; fk <= fk1; fk++) {\n"
        "        for (uint fj = fj0; fj <= fj1; fj++) {\n"
        "            for (uint fi = fi0; fi <= fi1; fi++) {\n"
        "                uint idx = fk * fsxy + fj * p.fnx + fi;\n"
        "                float4 c = coeff[p.off_a + idx];\n"
        "                float ax = c.w * zf[p.off_c + idx];\n"
        "                if (fi > 0u) ax -= coeff[p.off_a + idx - 1u].x * zf[p.off_c + idx - 1u];\n"
        "                if (fi + 1u < p.fnx) ax -= c.x * zf[p.off_c + idx + 1u];\n"
        "                if (fj > 0u) ax -= coeff[p.off_a + idx - p.fnx].y * zf[p.off_c + idx - p.fnx];\n"
        "                if (fj + 1u < p.fny) ax -= c.y * zf[p.off_c + idx + p.fnx];\n"
        "                if (fk > 0u) ax -= coeff[p.off_a + idx - fsxy].z * zf[p.off_c + idx - fsxy];\n"
        "                if (fk + 1u < p.fnz) ax -= c.z * zf[p.off_c + idx + fsxy];\n"
        "                sum += rf[p.off_b + idx] - ax;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    rc[p.off_d + gid] = sum;\n"
        "}\n"
        "kernel void k_mg_prolong_add(device const float *zc [[buffer(0)]],\n"
        "                             device float *zf [[buffer(1)]],\n"
        "                             constant MgP &p [[buffer(2)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    uint fn = p.fnx * p.fny * p.fnz;\n"
        "    if (gid >= fn) return;\n"
        "    uint fsxy = p.fnx * p.fny, csxy = p.cnx * p.cny;\n"
        "    uint fk = gid / fsxy;\n"
        "    uint rem = gid - fk * fsxy;\n"
        "    uint fj = rem / p.fnx;\n"
        "    uint fi = rem - fj * p.fnx;\n"
        "    uint cid = (fk >> 1u) * csxy + (fj >> 1u) * p.cnx + (fi >> 1u);\n"
        "    zf[p.off_b + gid] += zc[p.off_a + cid];\n"
        "}\n"
        "// Single-TG SRAM symmetric RB-GS solver for coarsest level (<= 512 cells).\n"
        "kernel void k_mg_coarse_sram(device const float4 *coeff [[buffer(0)]],\n"
        "                             device const float *r [[buffer(1)]],\n"
        "                             device float *z [[buffer(2)]],\n"
        "                             constant MgP &p [[buffer(3)]],\n"
        "                             uint tid [[thread_position_in_threadgroup]]) {\n"
        "    alignas(16) threadgroup float4 sm_c[512];\n"
        "    alignas(16) threadgroup float sm_r[512];\n"
        "    alignas(16) threadgroup float sm_z[512];\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    for (uint id = tid; id < n; id += 256u) {\n"
        "        sm_c[id] = coeff[p.off_a + id];\n"
        "        sm_r[id] = r[p.off_b + id];\n"
        "        sm_z[id] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (int sw = 0; sw < 16; sw++) {\n"
        "        uint c0 = (sw < 8) ? 0u : 1u;\n"
        "        for (uint ph = 0u; ph < 2u; ph++) {\n"
        "            uint col = c0 ^ ph;\n"
        "            for (uint id = tid; id < n; id += 256u) {\n"
        "                uint k = id / sxy;\n"
        "                uint rem = id - k * sxy;\n"
        "                uint j = rem / p.nx;\n"
        "                uint i = rem - j * p.nx;\n"
        "                if (((k + j + i) & 1u) == col && sm_c[id].w > 0.0f) {\n"
        "                    float4 c = sm_c[id];\n"
        "                    float s = sm_r[id];\n"
        "                    if (i > 0u) s += sm_c[id - 1u].x * sm_z[id - 1u];\n"
        "                    if (i + 1u < p.nx) s += c.x * sm_z[id + 1u];\n"
        "                    if (j > 0u) s += sm_c[id - p.nx].y * sm_z[id - p.nx];\n"
        "                    if (j + 1u < p.ny) s += c.y * sm_z[id + p.nx];\n"
        "                    if (k > 0u) s += sm_c[id - sxy].z * sm_z[id - sxy];\n"
        "                    if (k + 1u < p.nz) s += c.z * sm_z[id + sxy];\n"
        "                    sm_z[id] = s / c.w;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    for (uint id = tid; id < n; id += 256u) z[p.off_c + id] = sm_z[id];\n"
        "}\n"
        "// Fused SpMV q = A*d + partial df2 dot(d, q).\n"
        "kernel void k_cg_spmv_dq(device const float4 *coeff [[buffer(0)]],\n"
        "                         device const float *d [[buffer(1)]],\n"
        "                         device float *q [[buffer(2)]],\n"
        "                         device float2 *part [[buffer(3)]],\n"
        "                         constant MgP &p [[buffer(4)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    alignas(16) threadgroup float2 sm[POROUS_TG];\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint idx = gid; idx < n; idx += gsz) {\n"
        "        uint k = idx / sxy;\n"
        "        uint rem = idx - k * sxy;\n"
        "        uint j = rem / p.nx;\n"
        "        uint i = rem - j * p.nx;\n"
        "        float4 c = coeff[idx];\n"
        "        float di = d[idx];\n"
        "        float ax = c.w * di;\n"
        "        if (i > 0u) ax -= coeff[idx - 1u].x * d[idx - 1u];\n"
        "        if (i + 1u < p.nx) ax -= c.x * d[idx + 1u];\n"
        "        if (j > 0u) ax -= coeff[idx - p.nx].y * d[idx - p.nx];\n"
        "        if (j + 1u < p.ny) ax -= c.y * d[idx + p.nx];\n"
        "        if (k > 0u) ax -= coeff[idx - sxy].z * d[idx - sxy];\n"
        "        if (k + 1u < p.nz) ax -= c.z * d[idx + sxy];\n"
        "        q[idx] = ax;\n"
        "        acc = df2_add(acc, df2_mul_f(di, ax));\n"
        "    }\n"
        "    float2 s = df2_tg_sum(acc, tid, POROUS_TG, sm);\n"
        "    if (tid == 0u) part[tgp] = s;\n"
        "}\n"
        "kernel void k_vec_dot_p1(device const float *a [[buffer(0)]],\n"
        "                         device const float *b [[buffer(1)]],\n"
        "                         device float2 *part [[buffer(2)]],\n"
        "                         constant uint &n [[buffer(3)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    alignas(16) threadgroup float2 sm[POROUS_TG];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        acc = df2_add(acc, df2_mul_f(a[i], b[i]));\n"
        "    }\n"
        "    float2 s = df2_tg_sum(acc, tid, POROUS_TG, sm);\n"
        "    if (tid == 0u) part[tgp] = s;\n"
        "}\n"
        "// mode: 0=store rz & init d=z, 1=compute alpha=rz/dq, 2=check conv from rr,\n"
        "// 3=compute beta=rz_new/rz, 4=init b_norm/r_norm + indirect args\n"
        "kernel void k_cg_reduce(device const float2 *part [[buffer(0)]],\n"
        "                        device CgState *cs [[buffer(1)]],\n"
        "                        device uint *ind [[buffer(2)]],\n"
        "                        device atomic_uint *st [[buffer(3)]],\n"
        "                        constant MgP &p [[buffer(4)]],\n"
        "                        constant IndP &ip [[buffer(5)]],\n"
        "                        uint tid [[thread_position_in_threadgroup]]) {\n"
        "    alignas(16) threadgroup float2 sm[POROUS_TG];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = tid; i < p.n_tot; i += POROUS_TG) {\n"
        "        acc = df2_add(acc, part[i]);\n"
        "    }\n"
        "    float2 tot = df2_tg_sum(acc, tid, POROUS_TG, sm);\n"
        "    if (tid != 0u) return;\n"
        "    uint mode = p.flags;\n"
        "    if (mode == 4u) {\n"
        "        float bn = sqrt(tot.x > 0.0f ? tot.x : 0.0f);\n"
        "        cs->b_norm = bn;\n"
        "        cs->r_norm = bn;\n"
        "        cs->tol_bnorm = p.tol * bn;\n"
        "        cs->iters_used = 0u;\n"
        "        uint bad = st_load(st);\n"
        "        uint conv = (bad != 0u || cs->b_max <= 0.0f || bn <= 0.0f) ? 1u : 0u;\n"
        "        cs->converged = conv;\n"
        "        for (uint s = 0u; s < ip.n_slots; s++) {\n"
        "            ind[3u * s + 0u] = conv != 0u ? 0u : ip.gx[s];\n"
        "            ind[3u * s + 1u] = conv != 0u ? 0u : 1u;\n"
        "            ind[3u * s + 2u] = conv != 0u ? 0u : 1u;\n"
        "        }\n"
        "    } else if (mode == 5u) {\n"
        "        float rn = sqrt(tot.x > 0.0f ? tot.x : 0.0f);\n"
        "        cs->r_norm = rn;\n"
        "        if (rn <= cs->tol_bnorm) {\n"
        "            cs->converged = 1u;\n"
        "            for (uint s = 0u; s < ip.n_slots; s++) {\n"
        "                ind[3u * s + 0u] = 0u; ind[3u * s + 1u] = 0u; ind[3u * s + 2u] = 0u;\n"
        "            }\n"
        "        }\n"
        "    } else if (mode == 0u) {\n"
        "        cs->rz_hi = tot.x; cs->rz_lo = tot.y;\n"
        "        if (!isfinite(tot.x) || tot.x <= 0.0f) {\n"
        "            cs->converged = 1u;\n"
        "            for (uint s = 0u; s < ip.n_slots; s++) {\n"
        "                ind[3u * s + 0u] = 0u; ind[3u * s + 1u] = 0u; ind[3u * s + 2u] = 0u;\n"
        "            }\n"
        "        }\n"
        "    } else if (mode == 1u) {\n"
        "        cs->dq_hi = tot.x; cs->dq_lo = tot.y;\n"
        "        if (!isfinite(tot.x) || tot.x <= 0.0f) {\n"
        "            cs->alpha = 0.0f;\n"
        "            cs->converged = 1u;\n"
        "            for (uint s = 0u; s < ip.n_slots; s++) {\n"
        "                ind[3u * s + 0u] = 0u; ind[3u * s + 1u] = 0u; ind[3u * s + 2u] = 0u;\n"
        "            }\n"
        "        } else {\n"
        "            float al = cs->rz_hi / tot.x;\n"
        "            if (!isfinite(al)) {\n"
        "                cs->alpha = 0.0f;\n"
        "                cs->converged = 1u;\n"
        "                for (uint s = 0u; s < ip.n_slots; s++) {\n"
        "                    ind[3u * s + 0u] = 0u; ind[3u * s + 1u] = 0u; ind[3u * s + 2u] = 0u;\n"
        "                }\n"
        "            } else {\n"
        "                cs->alpha = al;\n"
        "                cs->iters_used += 1u;\n"
        "            }\n"
        "        }\n"
        "    } else if (mode == 2u) {\n"
        "        float rn = sqrt(tot.x > 0.0f ? tot.x : 0.0f);\n"
        "        cs->r_norm = rn;\n"
        "        if (!isfinite(rn) || rn <= cs->tol_bnorm) {\n"
        "            cs->converged = 1u;\n"
        "            for (uint s = 0u; s < ip.n_slots; s++) {\n"
        "                ind[3u * s + 0u] = 0u; ind[3u * s + 1u] = 0u; ind[3u * s + 2u] = 0u;\n"
        "            }\n"
        "        }\n"
        "    } else if (mode == 3u) {\n"
        "        float rzn = tot.x;\n"
        "        if (!isfinite(rzn) || rzn <= 0.0f || cs->rz_hi <= 0.0f) {\n"
        "            cs->beta = 0.0f;\n"
        "            cs->converged = 1u;\n"
        "            for (uint s = 0u; s < ip.n_slots; s++) {\n"
        "                ind[3u * s + 0u] = 0u; ind[3u * s + 1u] = 0u; ind[3u * s + 2u] = 0u;\n"
        "            }\n"
        "        } else {\n"
        "            float be = rzn / cs->rz_hi;\n"
        "            if (!isfinite(be)) {\n"
        "                cs->beta = 0.0f;\n"
        "                cs->converged = 1u;\n"
        "                for (uint s = 0u; s < ip.n_slots; s++) {\n"
        "                    ind[3u * s + 0u] = 0u; ind[3u * s + 1u] = 0u; ind[3u * s + 2u] = 0u;\n"
        "                }\n"
        "            } else {\n"
        "                cs->beta = be;\n"
        "                cs->rz_hi = tot.x; cs->rz_lo = tot.y;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// Fused x += alpha*d, r -= alpha*q, partial dot(r, r).\n"
        "kernel void k_cg_update_xr_rr(device float *x [[buffer(0)]],\n"
        "                              device float *r [[buffer(1)]],\n"
        "                              device const float *d [[buffer(2)]],\n"
        "                              device const float *q [[buffer(3)]],\n"
        "                              device const CgState *cs [[buffer(4)]],\n"
        "                              device float2 *part [[buffer(5)]],\n"
        "                              constant uint &n [[buffer(6)]],\n"
        "                              uint gid [[thread_position_in_grid]],\n"
        "                              uint gsz [[threads_per_grid]],\n"
        "                              uint tid [[thread_position_in_threadgroup]],\n"
        "                              uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    alignas(16) threadgroup float2 sm[POROUS_TG];\n"
        "    float al = cs->alpha;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        x[i] = x[i] + al * d[i];\n"
        "        float rn = r[i] - al * q[i];\n"
        "        r[i] = rn;\n"
        "        acc = df2_add(acc, df2_mul_f(rn, rn));\n"
        "    }\n"
        "    float2 s = df2_tg_sum(acc, tid, POROUS_TG, sm);\n"
        "    if (tid == 0u) part[tgp] = s;\n"
        "}\n"
        "kernel void k_cg_xpay(device float *d [[buffer(0)]],\n"
        "                      device const float *z [[buffer(1)]],\n"
        "                      device const CgState *cs [[buffer(2)]],\n"
        "                      constant MgP &p [[buffer(3)]],\n"
        "                      uint gid [[thread_position_in_grid]],\n"
        "                      uint gsz [[threads_per_grid]]) {\n"
        "    float be = p.flags == 0u ? 0.0f : cs->beta;\n"
        "    for (uint i = gid; i < p.n_tot; i += gsz) {\n"
        "        d[i] = p.flags == 0u ? z[i] : (z[i] + be * d[i]);\n"
        "    }\n"
        "}\n"
        "kernel void k_cg_prep_b(device const float *b [[buffer(0)]],\n"
        "                        device float *r [[buffer(1)]],\n"
        "                        device float *x [[buffer(2)]],\n"
        "                        device const CgState *cs [[buffer(3)]],\n"
        "                        device float2 *part [[buffer(4)]],\n"
        "                        constant MgP &p [[buffer(5)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]],\n"
        "                        uint tid [[thread_position_in_threadgroup]],\n"
        "                        uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    alignas(16) threadgroup float2 sm[POROUS_TG];\n"
        "    float bsc = cs->b_max;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = gid; i < p.n_tot; i += gsz) {\n"
        "        float bh = bsc > 0.0f ? (b[i] / bsc) : 0.0f;\n"
        "        r[i] = bh;\n"
        "        if (p.flags != 0u) {\n"
        "            x[p.off_a + i] = bsc > 0.0f ? (x[p.off_a + i] / bsc) : 0.0f;\n"
        "        } else {\n"
        "            x[p.off_a + i] = 0.0f;\n"
        "        }\n"
        "        acc = df2_add(acc, df2_mul_f(bh, bh));\n"
        "    }\n"
        "    float2 s = df2_tg_sum(acc, tid, POROUS_TG, sm);\n"
        "    if (tid == 0u) part[tgp] = s;\n"
        "}\n"
        "kernel void k_cg_warm_sub(device float *r [[buffer(0)]],\n"
        "                          device const float *q [[buffer(1)]],\n"
        "                          device float2 *part [[buffer(2)]],\n"
        "                          constant uint &n [[buffer(3)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint gsz [[threads_per_grid]],\n"
        "                          uint tid [[thread_position_in_threadgroup]],\n"
        "                          uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    alignas(16) threadgroup float2 sm[POROUS_TG];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        float rn = r[i] - q[i];\n"
        "        r[i] = rn;\n"
        "        acc = df2_add(acc, df2_mul_f(rn, rn));\n"
        "    }\n"
        "    float2 s = df2_tg_sum(acc, tid, POROUS_TG, sm);\n"
        "    if (tid == 0u) part[tgp] = s;\n"
        "}\n"
        "kernel void k_cg_unscale(device float *x [[buffer(0)]],\n"
        "                         device const CgState *cs [[buffer(1)]],\n"
        "                         device atomic_uint *st [[buffer(2)]],\n"
        "                         constant MgP &p [[buffer(3)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]]) {\n"
        "    if (st_load(st) != 0u) return;\n"
        "    float bsc = cs->b_max;\n"
        "    for (uint i = gid; i < p.n_tot; i += gsz) {\n"
        "        float v = x[p.off_a + i] * bsc;\n"
        "        if (!isfinite(v)) st_or(st, POROUS_ST_RANGE);\n"
        "        x[p.off_a + i] = v;\n"
        "    }\n"
        "}\n"
        "kernel void k_vec_bmax(device const float *b [[buffer(0)]],\n"
        "                       device atomic_uint *bmax_u [[buffer(1)]],\n"
        "                       device CgState *cs [[buffer(2)]],\n"
        "                       constant MgP &p [[buffer(3)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]],\n"
        "                       uint tid [[thread_position_in_threadgroup]]) {\n"
        "    alignas(16) threadgroup float sm[POROUS_TG];\n"
        "    float mx = 0.0f;\n"
        "    for (uint i = gid; i < p.n_tot; i += gsz) {\n"
        "        float v = fabs(b[i]);\n"
        "        if (isfinite(v) && v > mx) mx = v;\n"
        "    }\n"
        "    sm[tid] = mx;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = POROUS_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s && sm[tid + s] > sm[tid]) sm[tid] = sm[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u && sm[0] > 0.0f) {\n"
        "        atomic_fetch_max_explicit(bmax_u, as_type<uint>(sm[0]), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "kernel void k_bmax_commit(device const atomic_uint *bmax_u [[buffer(0)]],\n"
        "                          device CgState *cs [[buffer(1)]],\n"
        "                          uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (tid == 0u) {\n"
        "        cs->b_max = as_type<float>(atomic_load_explicit(bmax_u, memory_order_relaxed));\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (Darcy3D) & Pillar 2 (Two-Phase IMPES)
// ---------------------------------------------------------------------------

static NSString *porous_msl_part2(void)
{
    static const char s[] =
        "// --- Pillar 1: 3D TPFA Darcy ---\n"
        "kernel void k_darcy_val_kmax(device const float *perm [[buffer(0)]],\n"
        "                             device const float *rhs [[buffer(1)]],\n"
        "                             device const float *widx [[buffer(2)]],\n"
        "                             device const float *wbhp [[buffer(3)]],\n"
        "                             device atomic_uint *st [[buffer(4)]],\n"
        "                             device atomic_uint *kmax_u [[buffer(5)]],\n"
        "                             device atomic_uint *has_w [[buffer(6)]],\n"
        "                             constant DarcyP &p [[buffer(7)]],\n"
        "                             uint gid [[thread_position_in_grid]],\n"
        "                             uint gsz [[threads_per_grid]],\n"
        "                             uint tid [[thread_position_in_threadgroup]]) {\n"
        "    alignas(16) threadgroup float sm_k[POROUS_TG];\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    uint base = p.b_idx * n;\n"
        "    float lkm = 0.0f;\n"
        "    uint lhw = 0u;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        float kv = perm[base + i];\n"
        "        float rv = rhs[base + i];\n"
        "        if (!isfinite(kv) || !isfinite(rv)) {\n"
        "            st_or(st, POROUS_ST_NONFIN);\n"
        "        } else if (kv <= 0.0f) {\n"
        "            st_or(st, POROUS_ST_RANGE);\n"
        "        } else if (kv > lkm) {\n"
        "            lkm = kv;\n"
        "        }\n"
        "        if (p.has_well != 0u) {\n"
        "            float wi = widx[base + i], wb = wbhp[base + i];\n"
        "            if (!isfinite(wi) || !isfinite(wb)) st_or(st, POROUS_ST_NONFIN);\n"
        "            else if (wi < 0.0f) st_or(st, POROUS_ST_RANGE);\n"
        "            else if (wi > 0.0f) lhw = 1u;\n"
        "        }\n"
        "    }\n"
        "    sm_k[tid] = lkm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = POROUS_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s && sm_k[tid + s] > sm_k[tid]) sm_k[tid] = sm_k[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u && sm_k[0] > 0.0f) {\n"
        "        atomic_fetch_max_explicit(kmax_u, as_type<uint>(sm_k[0]), memory_order_relaxed);\n"
        "    }\n"
        "    if (lhw != 0u) atomic_fetch_or_explicit(has_w, 1u, memory_order_relaxed);\n"
        "}\n"
        "kernel void k_darcy_asm(device const float *perm [[buffer(0)]],\n"
        "                        device const float *rhs [[buffer(1)]],\n"
        "                        device const float *widx [[buffer(2)]],\n"
        "                        device const float *wbhp [[buffer(3)]],\n"
        "                        device float4 *coeff [[buffer(4)]],\n"
        "                        device float *dbc_out [[buffer(5)]],\n"
        "                        device float *b_out [[buffer(6)]],\n"
        "                        device atomic_uint *st [[buffer(7)]],\n"
        "                        device const atomic_uint *kmax_u [[buffer(8)]],\n"
        "                        device const atomic_uint *has_w [[buffer(9)]],\n"
        "                        constant DarcyP &p [[buffer(10)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid == 0u && p.bc == 2u &&\n"
        "        atomic_load_explicit(has_w, memory_order_relaxed) == 0u) {\n"
        "        st_or(st, POROUS_ST_RANGE);\n"
        "    }\n"
        "    if (gid >= n || st_load(st) != 0u) return;\n"
        "    float kmax = as_type<float>(atomic_load_explicit(kmax_u, memory_order_relaxed));\n"
        "    if (!isfinite(kmax) || kmax <= 0.0f) { st_or(st, POROUS_ST_RANGE); return; }\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy;\n"
        "    uint rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx;\n"
        "    uint i = rem - j * p.nx;\n"
        "    uint base = p.b_idx * n;\n"
        "    float rx = p.h_max / p.dx, ry = p.h_max / p.dy, rz = p.h_max / p.dz;\n"
        "    float ax = rx * rx, ay = ry * ry, az = rz * rz;\n"
        "    float sa = sqrt(p.mu) / sqrt(kmax);\n"
        "    float kh = perm[base + gid] / kmax;\n"
        "    float tx = (i + 1u < p.nx) ? (harm_k(kh, perm[base + gid + 1u] / kmax) * ax) : 0.0f;\n"
        "    float ty = (j + 1u < p.ny) ? (harm_k(kh, perm[base + gid + p.nx] / kmax) * ay) : 0.0f;\n"
        "    float tz = (k + 1u < p.nz) ? (harm_k(kh, perm[base + gid + sxy] / kmax) * az) : 0.0f;\n"
        "    float dbc = 0.0f;\n"
        "    float bi = (((rhs[base + gid] * p.h_max) * sa) * sa) * p.h_max;\n"
        "    if (p.has_well != 0u) {\n"
        "        float wn = (((widx[base + gid] * p.h_max) * sa) * sa) * p.h_max;\n"
        "        dbc += wn;\n"
        "        bi += wn * wbhp[base + gid];\n"
        "    }\n"
        "    bool dir_x = (p.bc == 0u || p.bc == 1u);\n"
        "    bool dir_yz = (p.bc == 1u);\n"
        "    if (dir_x) {\n"
        "        if (i == 0u) { float t = 2.0f * kh * ax; dbc += t; bi += t * p.p_left; }\n"
        "        if (i + 1u == p.nx) { float t = 2.0f * kh * ax; dbc += t; bi += t * p.p_right; }\n"
        "    }\n"
        "    if (dir_yz) {\n"
        "        if (j == 0u) { float t = 2.0f * kh * ay; dbc += t; bi += t * p.p_left; }\n"
        "        if (j + 1u == p.ny) { float t = 2.0f * kh * ay; dbc += t; bi += t * p.p_left; }\n"
        "        if (k == 0u && p.nz > 1u) { float t = 2.0f * kh * az; dbc += t; bi += t * p.p_left; }\n"
        "        if (k + 1u == p.nz && p.nz > 1u) { float t = 2.0f * kh * az; dbc += t; bi += t * p.p_left; }\n"
        "    }\n"
        "    if (!isfinite(ax) || !isfinite(ay) || !isfinite(az) ||\n"
        "        !isfinite(tx) || !isfinite(ty) || !isfinite(tz) ||\n"
        "        !isfinite(dbc) || !isfinite(bi)) st_or(st, POROUS_ST_RANGE);\n"
        "    coeff[gid] = float4(tx, ty, tz, 0.0f);\n"
        "    dbc_out[gid] = dbc;\n"
        "    b_out[gid] = bi;\n"
        "}\n"
        "kernel void k_darcy_fluxes(device const float *perm [[buffer(0)]],\n"
        "                           device const float *p_sol [[buffer(1)]],\n"
        "                           device float *ux [[buffer(2)]],\n"
        "                           device float *uy [[buffer(3)]],\n"
        "                           device float *uz [[buffer(4)]],\n"
        "                           device atomic_uint *st [[buffer(5)]],\n"
        "                           constant DarcyP &p [[buffer(6)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    if (st_load(st) != 0u) return;\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint base = p.b_idx * n;\n"
        "    bool dir_x = (p.bc == 0u || p.bc == 1u);\n"
        "    bool dir_yz = (p.bc == 1u);\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        uint nfx = p.nz * p.ny * (p.nx + 1u);\n"
        "        if (gid < nfx) {\n"
        "            uint xrs = p.nx + 1u;\n"
        "            uint row_id = gid / xrs;\n"
        "            uint i = gid - row_id * xrs;\n"
        "            uint crow = base + row_id * p.nx;\n"
        "            float v = 0.0f;\n"
        "            if (i == 0u) {\n"
        "                v = dir_x ? (-2.0f * (perm[crow] / p.mu) * (p_sol[crow] - p.p_left) / p.dx) : 0.0f;\n"
        "            } else if (i == p.nx) {\n"
        "                v = dir_x ? (-2.0f * (perm[crow + p.nx - 1u] / p.mu) * (p.p_right - p_sol[crow + p.nx - 1u]) / p.dx) : 0.0f;\n"
        "            } else {\n"
        "                float kh = harm_k(perm[crow + i - 1u], perm[crow + i]);\n"
        "                v = -(kh / p.mu) * (p_sol[crow + i] - p_sol[crow + i - 1u]) / p.dx;\n"
        "            }\n"
        "            if (!isfinite(v)) st_or(st, POROUS_ST_RANGE);\n"
        "            ux[p.b_idx * nfx + gid] = v;\n"
        "        }\n"
        "    }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        uint nfy = p.nz * (p.ny + 1u) * p.nx;\n"
        "        if (gid < nfy) {\n"
        "            uint yp = (p.ny + 1u) * p.nx;\n"
        "            uint k = gid / yp;\n"
        "            uint rem = gid - k * yp;\n"
        "            uint j = rem / p.nx;\n"
        "            uint i = rem - j * p.nx;\n"
        "            float v = 0.0f;\n"
        "            if (j == 0u) {\n"
        "                uint c0 = base + k * sxy + i;\n"
        "                v = dir_yz ? (-2.0f * (perm[c0] / p.mu) * (p_sol[c0] - p.p_left) / p.dy) : 0.0f;\n"
        "            } else if (j == p.ny) {\n"
        "                uint c1 = base + k * sxy + (p.ny - 1u) * p.nx + i;\n"
        "                v = dir_yz ? (-2.0f * (perm[c1] / p.mu) * (p.p_left - p_sol[c1]) / p.dy) : 0.0f;\n"
        "            } else {\n"
        "                uint cm = base + k * sxy + (j - 1u) * p.nx + i;\n"
        "                uint cp = cm + p.nx;\n"
        "                float kh = harm_k(perm[cm], perm[cp]);\n"
        "                v = -(kh / p.mu) * (p_sol[cp] - p_sol[cm]) / p.dy;\n"
        "            }\n"
        "            if (!isfinite(v)) st_or(st, POROUS_ST_RANGE);\n"
        "            uy[p.b_idx * nfy + gid] = v;\n"
        "        }\n"
        "    }\n"
        "    if ((p.mask & 4u) != 0u) {\n"
        "        uint nfz = (p.nz + 1u) * sxy;\n"
        "        if (gid < nfz) {\n"
        "            uint k = gid / sxy;\n"
        "            uint q = gid - k * sxy;\n"
        "            float v = 0.0f;\n"
        "            if (k == 0u) {\n"
        "                uint c0 = base + q;\n"
        "                v = (dir_yz && p.nz > 1u) ? (-2.0f * (perm[c0] / p.mu) * (p_sol[c0] - p.p_left) / p.dz) : 0.0f;\n"
        "            } else if (k == p.nz) {\n"
        "                uint c1 = base + (p.nz - 1u) * sxy + q;\n"
        "                v = (dir_yz && p.nz > 1u) ? (-2.0f * (perm[c1] / p.mu) * (p.p_left - p_sol[c1]) / p.dz) : 0.0f;\n"
        "            } else {\n"
        "                uint cm = base + (k - 1u) * sxy + q;\n"
        "                uint cp = cm + sxy;\n"
        "                float kh = harm_k(perm[cm], perm[cp]);\n"
        "                v = -(kh / p.mu) * (p_sol[cp] - p_sol[cm]) / p.dz;\n"
        "            }\n"
        "            if (!isfinite(v)) st_or(st, POROUS_ST_RANGE);\n"
        "            uz[p.b_idx * nfz + gid] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Pillar 2: Two-Phase Oil-Water IMPES ---\n"
        "static inline float4 corey_mob4(constant ImpesP &p, float sw, thread float &pc_o, thread float &ke_o, float perm_v) {\n"
        "    float span = 1.0f - p.swr - p.sor;\n"
        "    float se = (sw - p.swr) / span;\n"
        "    if (se < 0.0f) se = 0.0f;\n"
        "    if (se > 1.0f) se = 1.0f;\n"
        "    float om = 1.0f - se;\n"
        "    float krw = p.krw_max * fast_pow_pos(se, p.nw);\n"
        "    float kro = p.kro_max * fast_pow_pos(om, p.no);\n"
        "    float lw = krw / p.mu_w;\n"
        "    float lo = kro / p.mu_o;\n"
        "    float lt = lw + lo;\n"
        "    float fw = lt > 0.0f ? (lw / lt) : 0.0f;\n"
        "    pc_o = p.pc_entry > 0.0f ? (p.pc_entry * fast_pow_pos(om, p.nc)) : 0.0f;\n"
        "    ke_o = perm_v * lt;\n"
        "    return float4(lw, lo, lt, fw);\n"
        "}\n"
        "kernel void k_impes_init(device const float *perm [[buffer(0)]],\n"
        "                         device const float *phi [[buffer(1)]],\n"
        "                         device const float *sw_in [[buffer(2)]],\n"
        "                         device const float *q_rate [[buffer(3)]],\n"
        "                         device float *p_out [[buffer(4)]],\n"
        "                         device float *sw_a [[buffer(5)]],\n"
        "                         device atomic_uint *st [[buffer(6)]],\n"
        "                         constant ImpesP &p [[buffer(7)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    float sw_hi = 1.0f - p.sor;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        float kv = perm[i], pv = phi[i], sv = sw_in[i];\n"
        "        float qv = p.has_q != 0u ? q_rate[i] : 0.0f;\n"
        "        if (!isfinite(kv) || !isfinite(pv) || !isfinite(sv) || !isfinite(qv)) {\n"
        "            st_or(st, POROUS_ST_NONFIN);\n"
        "        } else if (kv <= 0.0f || pv <= 0.0f || pv > 1.0f ||\n"
        "                   sv < p.swr - 1e-6f || sv > sw_hi + 1e-6f) {\n"
        "            st_or(st, POROUS_ST_RANGE);\n"
        "        }\n"
        "        p_out[i] = p.p_out;\n"
        "        sw_a[i] = sv;\n"
        "    }\n"
        "}\n"
        "kernel void k_impes_mob(device const float *perm [[buffer(0)]],\n"
        "                        device const float *sw [[buffer(1)]],\n"
        "                        device float4 *mob4 [[buffer(2)]],\n"
        "                        device float2 *pcke [[buffer(3)]],\n"
        "                        device atomic_uint *kmax_u [[buffer(4)]],\n"
        "                        device atomic_uint *st [[buffer(5)]],\n"
        "                        constant ImpesP &p [[buffer(6)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]],\n"
        "                        uint tid [[thread_position_in_threadgroup]]) {\n"
        "    alignas(16) threadgroup float sm_k[POROUS_TG];\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    float lkm = 0.0f;\n"
        "    bool ok = (st_load(st) == 0u);\n"
        "    if (ok) {\n"
        "        for (uint i = gid; i < n; i += gsz) {\n"
        "            float pc_v = 0.0f, ke_v = 0.0f;\n"
        "            float4 m4 = corey_mob4(p, sw[i], pc_v, ke_v, perm[i]);\n"
        "            if (!isfinite(ke_v) || ke_v <= 0.0f) st_or(st, POROUS_ST_RANGE);\n"
        "            else if (ke_v > lkm) lkm = ke_v;\n"
        "            mob4[i] = m4;\n"
        "            pcke[i] = float2(pc_v, ke_v);\n"
        "        }\n"
        "    }\n"
        "    sm_k[tid] = lkm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.is_sub0 != 0u) {\n"
        "        for (uint s = POROUS_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s && sm_k[tid + s] > sm_k[tid]) sm_k[tid] = sm_k[tid + s];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u && sm_k[0] > 0.0f) {\n"
        "            atomic_fetch_max_explicit(kmax_u, as_type<uint>(sm_k[0]), memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void k_impes_asm(device const float *perm [[buffer(0)]],\n"
        "                        device const float *q_rate [[buffer(1)]],\n"
        "                        device const float4 *mob4 [[buffer(2)]],\n"
        "                        device const float2 *pcke [[buffer(3)]],\n"
        "                        device float4 *coeff [[buffer(4)]],\n"
        "                        device float *dbc_out [[buffer(5)]],\n"
        "                        device float *b_out [[buffer(6)]],\n"
        "                        device const atomic_uint *kmax_u [[buffer(7)]],\n"
        "                        device atomic_uint *st [[buffer(8)]],\n"
        "                        constant ImpesP &p [[buffer(9)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid >= n || st_load(st) != 0u) return;\n"
        "    float kmax = as_type<float>(atomic_load_explicit(kmax_u, memory_order_relaxed));\n"
        "    if (!isfinite(kmax) || kmax <= 0.0f) { st_or(st, POROUS_ST_RANGE); return; }\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy;\n"
        "    uint rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx;\n"
        "    uint i = rem - j * p.nx;\n"
        "    float rx = p.h_max / p.dx, ry = p.h_max / p.dy, rz = p.h_max / p.dz;\n"
        "    float ax = rx * rx, ay = ry * ry, az = rz * rz;\n"
        "    float sa = 1.0f / sqrt(kmax);\n"
        "    float kh = pcke[gid].y / kmax;\n"
        "    float tx = (i + 1u < p.nx) ? (harm_k(kh, pcke[gid + 1u].y / kmax) * ax) : 0.0f;\n"
        "    float ty = (j + 1u < p.ny) ? (harm_k(kh, pcke[gid + p.nx].y / kmax) * ay) : 0.0f;\n"
        "    float tz = (k + 1u < p.nz) ? (harm_k(kh, pcke[gid + sxy].y / kmax) * az) : 0.0f;\n"
        "    float qi = p.has_q != 0u ? q_rate[gid] : 0.0f;\n"
        "    if (p.bc == 0u && i == 0u) qi += p.u_inj / p.dx;\n"
        "    float cap = 0.0f;\n"
        "    if (p.pc_entry > 0.0f) {\n"
        "        float pc0 = pcke[gid].x, lw0 = mob4[gid].x, pm0 = perm[gid];\n"
        "        if (i + 1u < p.nx) cap += ((harm_k(pm0, perm[gid + 1u]) * (0.5f * (lw0 + mob4[gid + 1u].x)) * (pcke[gid + 1u].x - pc0)) / p.dx) / p.dx;\n"
        "        if (i > 0u) cap -= ((harm_k(perm[gid - 1u], pm0) * (0.5f * (mob4[gid - 1u].x + lw0)) * (pc0 - pcke[gid - 1u].x)) / p.dx) / p.dx;\n"
        "        if (j + 1u < p.ny) cap += ((harm_k(pm0, perm[gid + p.nx]) * (0.5f * (lw0 + mob4[gid + p.nx].x)) * (pcke[gid + p.nx].x - pc0)) / p.dy) / p.dy;\n"
        "        if (j > 0u) cap -= ((harm_k(perm[gid - p.nx], pm0) * (0.5f * (mob4[gid - p.nx].x + lw0)) * (pc0 - pcke[gid - p.nx].x)) / p.dy) / p.dy;\n"
        "        if (k + 1u < p.nz) cap += ((harm_k(pm0, perm[gid + sxy]) * (0.5f * (lw0 + mob4[gid + sxy].x)) * (pcke[gid + sxy].x - pc0)) / p.dz) / p.dz;\n"
        "        if (k > 0u) cap -= ((harm_k(perm[gid - sxy], pm0) * (0.5f * (mob4[gid - sxy].x + lw0)) * (pc0 - pcke[gid - sxy].x)) / p.dz) / p.dz;\n"
        "    }\n"
        "    float dbc = 0.0f;\n"
        "    float bi = ((((qi - cap) * p.h_max) * sa) * sa) * p.h_max;\n"
        "    if (i + 1u == p.nx) { float t = 2.0f * kh * ax; dbc += t; bi += t * p.p_out; }\n"
        "    if (!isfinite(ax) || !isfinite(ay) || !isfinite(az) ||\n"
        "        !isfinite(tx) || !isfinite(ty) || !isfinite(tz) ||\n"
        "        !isfinite(dbc) || !isfinite(bi)) st_or(st, POROUS_ST_RANGE);\n"
        "    coeff[gid] = float4(tx, ty, tz, 0.0f);\n"
        "    dbc_out[gid] = dbc;\n"
        "    b_out[gid] = bi;\n"
        "}\n"
        "kernel void k_impes_ut(device const float *perm [[buffer(0)]],\n"
        "                       device const float *p_sol [[buffer(1)]],\n"
        "                       device const float4 *mob4 [[buffer(2)]],\n"
        "                       device const float2 *pcke [[buffer(3)]],\n"
        "                       device float4 *ut_out [[buffer(4)]],\n"
        "                       device const atomic_uint *st [[buffer(5)]],\n"
        "                       constant ImpesP &p [[buffer(6)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid >= n || st_load(st) != 0u) return;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy;\n"
        "    uint rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx;\n"
        "    uint i = rem - j * p.nx;\n"
        "    float ke0 = pcke[gid].y, pc0 = pcke[gid].x, lw0 = mob4[gid].x, p0 = p_sol[gid];\n"
        "    float ux = 0.0f, uy = 0.0f, uz = 0.0f;\n"
        "    if (i + 1u < p.nx) {\n"
        "        ux = -harm_k(ke0, pcke[gid + 1u].y) * (p_sol[gid + 1u] - p0) / p.dx;\n"
        "        if (p.pc_entry > 0.0f) ux += harm_k(perm[gid], perm[gid + 1u]) * (0.5f * (lw0 + mob4[gid + 1u].x)) * (pcke[gid + 1u].x - pc0) / p.dx;\n"
        "    } else {\n"
        "        ux = -2.0f * ke0 * (p.p_out - p0) / p.dx;\n"
        "    }\n"
        "    if (j + 1u < p.ny) {\n"
        "        uy = -harm_k(ke0, pcke[gid + p.nx].y) * (p_sol[gid + p.nx] - p0) / p.dy;\n"
        "        if (p.pc_entry > 0.0f) uy += harm_k(perm[gid], perm[gid + p.nx]) * (0.5f * (lw0 + mob4[gid + p.nx].x)) * (pcke[gid + p.nx].x - pc0) / p.dy;\n"
        "    }\n"
        "    if (k + 1u < p.nz) {\n"
        "        uz = -harm_k(ke0, pcke[gid + sxy].y) * (p_sol[gid + sxy] - p0) / p.dz;\n"
        "        if (p.pc_entry > 0.0f) uz += harm_k(perm[gid], perm[gid + sxy]) * (0.5f * (lw0 + mob4[gid + sxy].x)) * (pcke[gid + sxy].x - pc0) / p.dz;\n"
        "    }\n"
        "    ut_out[gid] = float4(ux, uy, uz, 0.0f);\n"
        "}\n"
        "kernel void k_impes_sat(device const float *perm [[buffer(0)]],\n"
        "                        device const float *phi [[buffer(1)]],\n"
        "                        device const float *q_rate [[buffer(2)]],\n"
        "                        device const float *sw_in [[buffer(3)]],\n"
        "                        device const float4 *mob4 [[buffer(4)]],\n"
        "                        device const float2 *pcke [[buffer(5)]],\n"
        "                        device const float4 *ut [[buffer(6)]],\n"
        "                        device float *sw_out [[buffer(7)]],\n"
        "                        device atomic_uint *st [[buffer(8)]],\n"
        "                        constant ImpesP &p [[buffer(9)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid >= n || st_load(st) != 0u) return;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy;\n"
        "    uint rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx;\n"
        "    uint i = rem - j * p.nx;\n"
        "    float4 m0 = mob4[gid];\n"
        "    float fw0 = m0.w, pc0 = pcke[gid].x, pm0 = perm[gid];\n"
        "    float mc0 = m0.z > 0.0f ? (m0.x * m0.y / m0.z) : 0.0f;\n"
        "    float4 u0 = ut[gid];\n"
        "    float fx_l = 0.0f;\n"
        "    if (i == 0u) {\n"
        "        fx_l = (p.bc == 0u) ? p.u_inj : 0.0f;\n"
        "    } else {\n"
        "        float u = ut[gid - 1u].x;\n"
        "        float4 ml = mob4[gid - 1u];\n"
        "        fx_l = u * (u >= 0.0f ? ml.w : fw0);\n"
        "        if (p.pc_entry > 0.0f) {\n"
        "            float mcl = ml.z > 0.0f ? (ml.x * ml.y / ml.z) : 0.0f;\n"
        "            fx_l += harm_k(perm[gid - 1u], pm0) * (0.5f * (mcl + mc0)) * (pc0 - pcke[gid - 1u].x) / p.dx;\n"
        "        }\n"
        "    }\n"
        "    float fx_r = 0.0f;\n"
        "    if (i + 1u == p.nx) {\n"
        "        fx_r = u0.x * (u0.x >= 0.0f ? fw0 : 0.0f);\n"
        "    } else {\n"
        "        float4 mr = mob4[gid + 1u];\n"
        "        fx_r = u0.x * (u0.x >= 0.0f ? fw0 : mr.w);\n"
        "        if (p.pc_entry > 0.0f) {\n"
        "            float mcr = mr.z > 0.0f ? (mr.x * mr.y / mr.z) : 0.0f;\n"
        "            fx_r += harm_k(pm0, perm[gid + 1u]) * (0.5f * (mc0 + mcr)) * (pcke[gid + 1u].x - pc0) / p.dx;\n"
        "        }\n"
        "    }\n"
        "    float fy_l = 0.0f, fy_r = 0.0f;\n"
        "    if (j > 0u) {\n"
        "        float u = ut[gid - p.nx].y;\n"
        "        float4 ml = mob4[gid - p.nx];\n"
        "        fy_l = u * (u >= 0.0f ? ml.w : fw0);\n"
        "        if (p.pc_entry > 0.0f) {\n"
        "            float mcl = ml.z > 0.0f ? (ml.x * ml.y / ml.z) : 0.0f;\n"
        "            fy_l += harm_k(perm[gid - p.nx], pm0) * (0.5f * (mcl + mc0)) * (pc0 - pcke[gid - p.nx].x) / p.dy;\n"
        "        }\n"
        "    }\n"
        "    if (j + 1u < p.ny) {\n"
        "        float4 mr = mob4[gid + p.nx];\n"
        "        fy_r = u0.y * (u0.y >= 0.0f ? fw0 : mr.w);\n"
        "        if (p.pc_entry > 0.0f) {\n"
        "            float mcr = mr.z > 0.0f ? (mr.x * mr.y / mr.z) : 0.0f;\n"
        "            fy_r += harm_k(pm0, perm[gid + p.nx]) * (0.5f * (mc0 + mcr)) * (pcke[gid + p.nx].x - pc0) / p.dy;\n"
        "        }\n"
        "    }\n"
        "    float fz_l = 0.0f, fz_r = 0.0f;\n"
        "    if (k > 0u) {\n"
        "        float u = ut[gid - sxy].z;\n"
        "        float4 ml = mob4[gid - sxy];\n"
        "        fz_l = u * (u >= 0.0f ? ml.w : fw0);\n"
        "        if (p.pc_entry > 0.0f) {\n"
        "            float mcl = ml.z > 0.0f ? (ml.x * ml.y / ml.z) : 0.0f;\n"
        "            fz_l += harm_k(perm[gid - sxy], pm0) * (0.5f * (mcl + mc0)) * (pc0 - pcke[gid - sxy].x) / p.dz;\n"
        "        }\n"
        "    }\n"
        "    if (k + 1u < p.nz) {\n"
        "        float4 mr = mob4[gid + sxy];\n"
        "        fz_r = u0.z * (u0.z >= 0.0f ? fw0 : mr.w);\n"
        "        if (p.pc_entry > 0.0f) {\n"
        "            float mcr = mr.z > 0.0f ? (mr.x * mr.y / mr.z) : 0.0f;\n"
        "            fz_r += harm_k(pm0, perm[gid + sxy]) * (0.5f * (mc0 + mcr)) * (pcke[gid + sxy].x - pc0) / p.dz;\n"
        "        }\n"
        "    }\n"
        "    float qw = 0.0f;\n"
        "    if (p.has_q != 0u) { float qi = q_rate[gid]; qw = qi >= 0.0f ? qi : (qi * fw0); }\n"
        "    float div_f = (fx_r - fx_l) / p.dx + (fy_r - fy_l) / p.dy + (fz_r - fz_l) / p.dz;\n"
        "    float swn = sw_in[gid] - (p.dt_sub / phi[gid]) * (div_f - qw);\n"
        "    if (!isfinite(swn)) { st_or(st, POROUS_ST_NONFIN); sw_out[gid] = 0.0f; return; }\n"
        "    float sw_hi = 1.0f - p.sor;\n"
        "    if (swn < p.swr) swn = p.swr;\n"
        "    if (swn > sw_hi) swn = sw_hi;\n"
        "    sw_out[gid] = swn;\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 3 (Coupled Biot Poroelasticity Fixed-Stress MG-PCG)
// ---------------------------------------------------------------------------

static NSString *porous_msl_part3(void)
{
    static const char s[] =
        "// --- Pillar 3: Coupled Biot Poroelasticity ---\n"
        "kernel void k_biot_init(device const float *p_in [[buffer(0)]],\n"
        "                        device const float *u_in [[buffer(1)]],\n"
        "                        device const float *bf [[buffer(2)]],\n"
        "                        device const float *fg [[buffer(3)]],\n"
        "                        device float *p_out [[buffer(4)]],\n"
        "                        device float *u_out [[buffer(5)]],\n"
        "                        device float4 *p_coeff [[buffer(6)]],\n"
        "                        device float *p_dbc [[buffer(7)]],\n"
        "                        device atomic_uint *st [[buffer(8)]],\n"
        "                        constant BiotP &p [[buffer(9)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid >= n) return;\n"
        "    float pv = p_in[gid];\n"
        "    if (!isfinite(pv)) st_or(st, POROUS_ST_NONFIN);\n"
        "    if ((p.mask & 4u) != 0u && !isfinite(fg[gid])) st_or(st, POROUS_ST_NONFIN);\n"
        "    p_out[gid] = pv;\n"
        "    for (uint c = 0u; c < p.dim; c++) {\n"
        "        float uv = (p.mask & 1u) != 0u ? u_in[c * n + gid] : 0.0f;\n"
        "        if (!isfinite(uv)) st_or(st, POROUS_ST_NONFIN);\n"
        "        if ((p.mask & 2u) != 0u && !isfinite(bf[c * n + gid])) st_or(st, POROUS_ST_NONFIN);\n"
        "        u_out[c * n + gid] = uv;\n"
        "    }\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy, rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx, i = rem - j * p.nx;\n"
        "    float tkx = ((p.dt * p.kappa) / p.dx) / p.dx;\n"
        "    float tky = ((p.dt * p.kappa) / p.dy) / p.dy;\n"
        "    float tkz = ((p.dt * p.kappa) / p.dz) / p.dz;\n"
        "    float tx = (i + 1u < p.nx) ? tkx : 0.0f;\n"
        "    float ty = (j + 1u < p.ny) ? tky : 0.0f;\n"
        "    float tz = (k + 1u < p.nz) ? tkz : 0.0f;\n"
        "    float dbc = p.inv_m + p.beta_fs;\n"
        "    if (p.bc == 0u) {\n"
        "        if (p.dim == 2u && j + 1u == p.ny) dbc += 2.0f * tky;\n"
        "        if (p.dim == 3u && k + 1u == p.nz) dbc += 2.0f * tkz;\n"
        "    }\n"
        "    p_coeff[gid] = float4(tx, ty, tz, 0.0f);\n"
        "    p_dbc[gid] = dbc;\n"
        "}\n"
        "kernel void k_biot_save_step(device const float *p_cur [[buffer(0)]],\n"
        "                             device const float *u_cur [[buffer(1)]],\n"
        "                             device float *p_prev [[buffer(2)]],\n"
        "                             device float *div_out [[buffer(3)]],\n"
        "                             device const atomic_uint *st [[buffer(4)]],\n"
        "                             constant BiotP &p [[buffer(5)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid >= n || st_load(st) != 0u) return;\n"
        "    if (p.zero_init != 0u) p_prev[gid] = p_cur[gid];\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy, rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx, i = rem - j * p.nx;\n"
        "    device const float *ux = u_cur;\n"
        "    device const float *uy = u_cur + n;\n"
        "    device const float *uz = u_cur + 2u * n;\n"
        "    float ex = ((i + 1u < p.nx ? ux[gid] : 0.0f) - (i > 0u ? ux[gid - 1u] : 0.0f)) / p.dx;\n"
        "    float ey = (((p.dim == 2u || j + 1u < p.ny) ? uy[gid] : 0.0f) - (j > 0u ? uy[gid - p.nx] : 0.0f)) / p.dy;\n"
        "    float ez = (p.dim == 3u) ? ((uz[gid] - (k > 0u ? uz[gid - sxy] : 0.0f)) / p.dz) : 0.0f;\n"
        "    div_out[gid] = ex + ey + ez;\n"
        "}\n"
        "kernel void k_biot_rhs_u(device const float *p_cur [[buffer(0)]],\n"
        "                         device const float *bf [[buffer(1)]],\n"
        "                         device float *bu [[buffer(2)]],\n"
        "                         device const atomic_uint *st [[buffer(3)]],\n"
        "                         constant BiotP &p [[buffer(4)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid >= n || st_load(st) != 0u) return;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy, rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx, i = rem - j * p.nx;\n"
        "    float p0 = p_cur[gid];\n"
        "    if (i + 1u < p.nx) {\n"
        "        float fx = (p.mask & 2u) != 0u ? bf[gid] : 0.0f;\n"
        "        bu[gid] = fx + p.alpha * (p0 - p_cur[gid + 1u]) / p.dx;\n"
        "    } else {\n"
        "        bu[gid] = 0.0f;\n"
        "    }\n"
        "    if (p.dim == 2u) {\n"
        "        float fy = (p.mask & 2u) != 0u ? bf[n + gid] : 0.0f;\n"
        "        float pup = (j + 1u < p.ny) ? p_cur[gid + p.nx] : 0.0f;\n"
        "        float tr = (j + 1u == p.ny) ? (-p.sigma_top / p.dy) : 0.0f;\n"
        "        bu[n + gid] = fy + p.alpha * (p0 - pup) / p.dy + tr;\n"
        "    } else {\n"
        "        if (j + 1u < p.ny) {\n"
        "            float fy = (p.mask & 2u) != 0u ? bf[n + gid] : 0.0f;\n"
        "            bu[n + gid] = fy + p.alpha * (p0 - p_cur[gid + p.nx]) / p.dy;\n"
        "        } else {\n"
        "            bu[n + gid] = 0.0f;\n"
        "        }\n"
        "        float fz = (p.mask & 2u) != 0u ? bf[2u * n + gid] : 0.0f;\n"
        "        float pup = (k + 1u < p.nz) ? p_cur[gid + sxy] : 0.0f;\n"
        "        float tr = (k + 1u == p.nz) ? (-p.sigma_top / p.dz) : 0.0f;\n"
        "        bu[2u * n + gid] = fz + p.alpha * (p0 - pup) / p.dz + tr;\n"
        "    }\n"
        "}\n"
        "kernel void k_biot_rhs_p(device const float *p_prev [[buffer(0)]],\n"
        "                         device const float *p_cur [[buffer(1)]],\n"
        "                         device const float *div_prev [[buffer(2)]],\n"
        "                         device const float *div_cur [[buffer(3)]],\n"
        "                         device const float *fg [[buffer(4)]],\n"
        "                         device float *bp [[buffer(5)]],\n"
        "                         device float *p_direct [[buffer(6)]],\n"
        "                         device atomic_uint *st [[buffer(7)]],\n"
        "                         constant BiotP &p [[buffer(8)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    if (gid >= n || st_load(st) != 0u) return;\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint k = gid / sxy, rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx;\n"
        "    float rhs = p.inv_m * p_prev[gid] + p.beta_fs * p_cur[gid]\n"
        "              - p.alpha * (div_cur[gid] - div_prev[gid])\n"
        "              + ((p.mask & 4u) != 0u ? (p.dt * fg[gid]) : 0.0f);\n"
        "    if (p.bc == 0u) {\n"
        "        if (p.dim == 2u && j + 1u == p.ny) rhs += 2.0f * (((p.dt * p.kappa) / p.dy) / p.dy) * p.p_top;\n"
        "        if (p.dim == 3u && k + 1u == p.nz) rhs += 2.0f * (((p.dt * p.kappa) / p.dz) / p.dz) * p.p_top;\n"
        "    }\n"
        "    if (!isfinite(rhs)) st_or(st, POROUS_ST_RANGE);\n"
        "    bp[gid] = rhs;\n"
        "    if (p.kappa == 0.0f) {\n"
        "        float pd = rhs / (p.inv_m + p.beta_fs);\n"
        "        if (!isfinite(pd)) st_or(st, POROUS_ST_RANGE);\n"
        "        p_direct[gid] = pd;\n"
        "    }\n"
        "}\n"
        "template <typename Ptr>\n"
        "static inline float biot_ex(Ptr ux, uint ci, uint cj, uint ck,\n"
        "                            uint nx, uint sxy, float ix) {\n"
        "    uint cid = ck * sxy + cj * nx + ci;\n"
        "    return ((ci + 1u < nx ? ux[cid] : 0.0f) - (ci > 0u ? ux[cid - 1u] : 0.0f)) * ix;\n"
        "}\n"
        "template <typename Ptr>\n"
        "static inline float biot_ey(Ptr uy, uint ci, uint cj, uint ck,\n"
        "                            uint nx, uint ny, uint sxy, uint dim, float iy) {\n"
        "    uint cid = ck * sxy + cj * nx + ci;\n"
        "    return (((dim == 2u || cj + 1u < ny) ? uy[cid] : 0.0f) - (cj > 0u ? uy[cid - nx] : 0.0f)) * iy;\n"
        "}\n"
        "template <typename Ptr>\n"
        "static inline float biot_ez(Ptr uz, uint ci, uint cj, uint ck,\n"
        "                            uint nx, uint sxy, uint dim, float iz) {\n"
        "    if (dim != 3u) return 0.0f;\n"
        "    uint cid = ck * sxy + cj * nx + ci;\n"
        "    return (uz[cid] - (ck > 0u ? uz[cid - sxy] : 0.0f)) * iz;\n"
        "}\n"
        "template <typename Ptr>\n"
        "static inline float3 biot_eval_au_cell(Ptr u, uint i, uint j, uint k,\n"
        "                                       constant BiotP &p) {\n"
        "    uint nx = p.nx, ny = p.ny, nz = p.nz, dim = p.dim;\n"
        "    uint sxy = nx * ny, n = sxy * nz;\n"
        "    uint id = k * sxy + j * nx + i;\n"
        "    Ptr ux = u, uy = u + n, uz = u + 2u * n;\n"
        "    float ix = 1.0f / p.dx, iy = 1.0f / p.dy, iz = 1.0f / p.dz;\n"
        "    float hm = p.h_mod, lam = p.lam, mu = p.mu;\n"
        "    float ex0 = biot_ex(ux, i, j, k, nx, sxy, ix);\n"
        "    float ey0 = biot_ey(uy, i, j, k, nx, ny, sxy, dim, iy);\n"
        "    float ez0 = biot_ez(uz, i, j, k, nx, sxy, dim, iz);\n"
        "    float sxx0 = hm * ex0 + lam * (ey0 + ez0);\n"
        "    float syy0 = hm * ey0 + lam * (ex0 + ez0);\n"
        "    float szz0 = dim == 3u ? (hm * ez0 + lam * (ex0 + ey0)) : 0.0f;\n"
        "    float ax = 0.0f, ay = 0.0f, az = 0.0f;\n"
        "    if (i + 1u < nx) {\n"
        "        float sxx1 = hm * biot_ex(ux, i + 1u, j, k, nx, sxy, ix)\n"
        "                   + lam * (biot_ey(uy, i + 1u, j, k, nx, ny, sxy, dim, iy)\n"
        "                          + biot_ez(uz, i + 1u, j, k, nx, sxy, dim, iz));\n"
        "        ax = (sxx0 - sxx1) * ix;\n"
        "        if (j + 1u < ny) ax -= mu * ((ux[id + nx] - ux[id]) * iy + (uy[id + 1u] - uy[id]) * ix) * iy;\n"
        "        if (j > 0u) ax += mu * ((ux[id] - ux[id - nx]) * iy + (uy[id - nx + 1u] - uy[id - nx]) * ix) * iy;\n"
        "        if (dim == 3u) {\n"
        "            if (k + 1u < nz) ax -= mu * ((ux[id + sxy] - ux[id]) * iz + (uz[id + 1u] - uz[id]) * ix) * iz;\n"
        "            if (k > 0u) ax += mu * ((ux[id] - ux[id - sxy]) * iz + (uz[id - sxy + 1u] - uz[id - sxy]) * ix) * iz;\n"
        "        }\n"
        "        ax *= p.vol_scale;\n"
        "    }\n"
        "    if (dim == 2u || j + 1u < ny) {\n"
        "        float syy1 = (j + 1u < ny)\n"
        "                         ? (hm * biot_ey(uy, i, j + 1u, k, nx, ny, sxy, dim, iy)\n"
        "                          + lam * (biot_ex(ux, i, j + 1u, k, nx, sxy, ix)\n"
        "                                 + biot_ez(uz, i, j + 1u, k, nx, sxy, dim, iz)))\n"
        "                         : 0.0f;\n"
        "        ay = (syy0 - syy1) * iy;\n"
        "        if (j + 1u < ny) {\n"
        "            if (i + 1u < nx) ay -= mu * ((ux[id + nx] - ux[id]) * iy + (uy[id + 1u] - uy[id]) * ix) * ix;\n"
        "            if (i > 0u) ay += mu * ((ux[id + nx - 1u] - ux[id - 1u]) * iy + (uy[id] - uy[id - 1u]) * ix) * ix;\n"
        "        }\n"
        "        if (dim == 3u) {\n"
        "            if (k + 1u < nz) ay -= mu * ((uy[id + sxy] - uy[id]) * iz + (uz[id + nx] - uz[id]) * iy) * iz;\n"
        "            if (k > 0u) ay += mu * ((uy[id] - uy[id - sxy]) * iz + (uz[id - sxy + nx] - uz[id - sxy]) * iy) * iz;\n"
        "        }\n"
        "        ay *= p.vol_scale;\n"
        "    }\n"
        "    if (dim == 3u) {\n"
        "        float szz1 = (k + 1u < nz)\n"
        "                         ? (hm * biot_ez(uz, i, j, k + 1u, nx, sxy, dim, iz)\n"
        "                          + lam * (biot_ex(ux, i, j, k + 1u, nx, sxy, ix)\n"
        "                                 + biot_ey(uy, i, j, k + 1u, nx, ny, sxy, dim, iy)))\n"
        "                         : 0.0f;\n"
        "        az = (szz0 - szz1) * iz;\n"
        "        if (k + 1u < nz) {\n"
        "            if (i + 1u < nx) az -= mu * ((ux[id + sxy] - ux[id]) * iz + (uz[id + 1u] - uz[id]) * ix) * ix;\n"
        "            if (i > 0u) az += mu * ((ux[id + sxy - 1u] - ux[id - 1u]) * iz + (uz[id] - uz[id - 1u]) * ix) * ix;\n"
        "            if (j + 1u < ny) az -= mu * ((uy[id + sxy] - uy[id]) * iz + (uz[id + nx] - uz[id]) * iy) * iy;\n"
        "            if (j > 0u) az += mu * ((uy[id + sxy - nx] - uy[id - nx]) * iz + (uz[id] - uz[id - nx]) * iy) * iy;\n"
        "        }\n"
        "        az *= p.vol_scale;\n"
        "    }\n"
        "    return float3(ax, ay, az);\n"
        "}\n"
        "static inline float3 biot_diag_cell(uint i, uint j, uint k, constant BiotP &p) {\n"
        "    float ixx = 1.0f / (p.dx * p.dx), iyy = 1.0f / (p.dy * p.dy), izz = 1.0f / (p.dz * p.dz);\n"
        "    float dx = 0.0f, dy = 0.0f, dz = 0.0f;\n"
        "    if (i + 1u < p.nx) {\n"
        "        dx = 2.0f * p.h_mod * ixx + p.mu * iyy * ((j > 0u ? 1.0f : 0.0f) + (j + 1u < p.ny ? 1.0f : 0.0f));\n"
        "        if (p.dim == 3u) dx += p.mu * izz * ((k > 0u ? 1.0f : 0.0f) + (k + 1u < p.nz ? 1.0f : 0.0f));\n"
        "        dx *= p.vol_scale;\n"
        "    }\n"
        "    if (p.dim == 2u || j + 1u < p.ny) {\n"
        "        dy = p.h_mod * iyy * (1.0f + (j + 1u < p.ny ? 1.0f : 0.0f));\n"
        "        if (j + 1u < p.ny) dy += p.mu * ixx * ((i > 0u ? 1.0f : 0.0f) + (i + 1u < p.nx ? 1.0f : 0.0f));\n"
        "        if (p.dim == 3u) dy += p.mu * izz * ((k > 0u ? 1.0f : 0.0f) + (k + 1u < p.nz ? 1.0f : 0.0f));\n"
        "        dy *= p.vol_scale;\n"
        "    }\n"
        "    if (p.dim == 3u) {\n"
        "        dz = p.h_mod * izz * (1.0f + (k + 1u < p.nz ? 1.0f : 0.0f));\n"
        "        if (k + 1u < p.nz) {\n"
        "            dz += p.mu * ixx * ((i > 0u ? 1.0f : 0.0f) + (i + 1u < p.nx ? 1.0f : 0.0f));\n"
        "            dz += p.mu * iyy * ((j > 0u ? 1.0f : 0.0f) + (j + 1u < p.ny ? 1.0f : 0.0f));\n"
        "        }\n"
        "        dz *= p.vol_scale;\n"
        "    }\n"
        "    return float3(dx, dy, dz);\n"
        "}\n"
        "kernel void k_biot_au_dq(device const float *d [[buffer(0)]],\n"
        "                         device float *q [[buffer(1)]],\n"
        "                         device float2 *part [[buffer(2)]],\n"
        "                         constant BiotP &p [[buffer(3)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    alignas(16) threadgroup float2 sm[POROUS_TG];\n"
        "    uint sxy = p.nx * p.ny, n = sxy * p.nz;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint id = gid; id < n; id += gsz) {\n"
        "        uint k = id / sxy, rem = id - k * sxy;\n"
        "        uint j = rem / p.nx, i = rem - j * p.nx;\n"
        "        float3 au = biot_eval_au_cell(d, i, j, k, p);\n"
        "        q[id] = au.x;\n"
        "        q[n + id] = au.y;\n"
        "        acc = df2_add(acc, df2_mul_f(d[id], au.x));\n"
        "        acc = df2_add(acc, df2_mul_f(d[n + id], au.y));\n"
        "        if (p.dim == 3u) {\n"
        "            q[2u * n + id] = au.z;\n"
        "            acc = df2_add(acc, df2_mul_f(d[2u * n + id], au.z));\n"
        "        }\n"
        "    }\n"
        "    float2 s = df2_tg_sum(acc, tid, POROUS_TG, sm);\n"
        "    if (tid == 0u) part[tgp] = s;\n"
        "}\n"
        "kernel void k_biot_cheb_step(device const float *r [[buffer(0)]],\n"
        "                             device const float *z_in [[buffer(1)]],\n"
        "                             device float *z_out [[buffer(2)]],\n"
        "                             constant BiotP &p [[buffer(3)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    uint sxy = p.nx * p.ny, n = sxy * p.nz;\n"
        "    if (gid >= n) return;\n"
        "    uint k = gid / sxy, rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx, i = rem - j * p.nx;\n"
        "    float3 dg = biot_diag_cell(i, j, k, p);\n"
        "    device const float *rb = r + p.off_a;\n"
        "    device const float *zi = z_in + p.off_b;\n"
        "    device float *zo = z_out + p.off_b;\n"
        "    if (p.zero_init != 0u) {\n"
        "        zo[gid] = dg.x > 0.0f ? (p.cheb_w * rb[gid]) / dg.x : 0.0f;\n"
        "        zo[n + gid] = dg.y > 0.0f ? (p.cheb_w * rb[n + gid]) / dg.y : 0.0f;\n"
        "        if (p.dim == 3u) zo[2u * n + gid] = dg.z > 0.0f ? (p.cheb_w * rb[2u * n + gid]) / dg.z : 0.0f;\n"
        "    } else {\n"
        "        float3 au = biot_eval_au_cell(zi, i, j, k, p);\n"
        "        zo[gid] = dg.x > 0.0f ? (zi[gid] + (p.cheb_w * (rb[gid] - au.x)) / dg.x) : 0.0f;\n"
        "        zo[n + gid] = dg.y > 0.0f ? (zi[n + gid] + (p.cheb_w * (rb[n + gid] - au.y)) / dg.y) : 0.0f;\n"
        "        if (p.dim == 3u) zo[2u * n + gid] = dg.z > 0.0f ? (zi[2u * n + gid] + (p.cheb_w * (rb[2u * n + gid] - au.z)) / dg.z) : 0.0f;\n"
        "    }\n"
        "}\n"
        "// Single-TG SRAM Chebyshev coarse elasticity solver for n <= 256 cells.\n"
        "kernel void k_biot_el_coarse_sram(device const float *r [[buffer(0)]],\n"
        "                                  device float *z_out [[buffer(1)]],\n"
        "                                  constant BiotP &p [[buffer(2)]],\n"
        "                                  uint tid [[thread_position_in_threadgroup]]) {\n"
        "    alignas(16) threadgroup float sm_r[768];\n"
        "    alignas(16) threadgroup float sm_a[768];\n"
        "    alignas(16) threadgroup float sm_b[768];\n"
        "    uint sxy = p.nx * p.ny, n = sxy * p.nz, dn = n * p.dim;\n"
        "    for (uint q = tid; q < dn; q += 256u) {\n"
        "        sm_r[q] = r[p.off_a + q];\n"
        "        sm_a[q] = 0.0f;\n"
        "        sm_b[q] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float c_mid = p.cheb_w, c_rad = p.pad0;\n"
        "    for (int pass = 0; pass < 2; pass++) {\n"
        "        for (int s = 0; s < 8; s++) {\n"
        "            float th = POROUS_PI * (float(s) + 0.5f) / 8.0f;\n"
        "            float w = 1.0f / (c_mid + c_rad * cos(th));\n"
        "            bool zinit = (pass == 0 && s == 0);\n"
        "            bool to_a = ((s & 1) == 1);\n"
        "            threadgroup const float *zi = to_a ? sm_b : sm_a;\n"
        "            threadgroup float *zo = to_a ? sm_a : sm_b;\n"
        "            for (uint id = tid; id < n; id += 256u) {\n"
        "                uint k = id / sxy, rem = id - k * sxy;\n"
        "                uint j = rem / p.nx, i = rem - j * p.nx;\n"
        "                float3 dg = biot_diag_cell(i, j, k, p);\n"
        "                if (zinit) {\n"
        "                    zo[id] = dg.x > 0.0f ? (w * sm_r[id]) / dg.x : 0.0f;\n"
        "                    zo[n + id] = dg.y > 0.0f ? (w * sm_r[n + id]) / dg.y : 0.0f;\n"
        "                    if (p.dim == 3u) zo[2u * n + id] = dg.z > 0.0f ? (w * sm_r[2u * n + id]) / dg.z : 0.0f;\n"
        "                } else {\n"
        "                    float3 au = biot_eval_au_cell(zi, i, j, k, p);\n"
        "                    zo[id] = dg.x > 0.0f ? (zi[id] + (w * (sm_r[id] - au.x)) / dg.x) : 0.0f;\n"
        "                    zo[n + id] = dg.y > 0.0f ? (zi[n + id] + (w * (sm_r[n + id] - au.y)) / dg.y) : 0.0f;\n"
        "                    if (p.dim == 3u) zo[2u * n + id] = dg.z > 0.0f ? (zi[2u * n + id] + (w * (sm_r[2u * n + id] - au.z)) / dg.z) : 0.0f;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    for (uint q = tid; q < dn; q += 256u) z_out[p.off_b + q] = sm_a[q];\n"
        "}\n"
        "kernel void k_biot_res(device const float *r [[buffer(0)]],\n"
        "                       device const float *z [[buffer(1)]],\n"
        "                       device float *res [[buffer(2)]],\n"
        "                       constant BiotP &p [[buffer(3)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    uint sxy = p.nx * p.ny, n = sxy * p.nz;\n"
        "    if (gid >= n) return;\n"
        "    uint k = gid / sxy, rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx, i = rem - j * p.nx;\n"
        "    float3 au = biot_eval_au_cell(z + p.off_b, i, j, k, p);\n"
        "    res[gid] = r[p.off_a + gid] - au.x;\n"
        "    res[n + gid] = r[p.off_a + n + gid] - au.y;\n"
        "    if (p.dim == 3u) res[2u * n + gid] = r[p.off_a + 2u * n + gid] - au.z;\n"
        "}\n"
        "kernel void k_biot_restrict(device const float *fr [[buffer(0)]],\n"
        "                            device float *cr [[buffer(1)]],\n"
        "                            constant BiotP &p [[buffer(2)]],\n"
        "                            uint gid [[thread_position_in_grid]]) {\n"
        "    uint csxy = p.cnx * p.cny, cn = csxy * p.cnz;\n"
        "    if (gid >= cn) return;\n"
        "    uint fsxy = p.fnx * p.fny, fn = fsxy * p.fnz;\n"
        "    uint ck = gid / csxy, rem = gid - ck * csxy;\n"
        "    uint cj = rem / p.cnx, ci = rem - cj * p.cnx;\n"
        "    bool cxh = (p.fnx != p.cnx), cyh = (p.fny != p.cny), czh = (p.fnz != p.cnz);\n"
        "    uint fk0 = czh ? (ck * 2u) : ck, fk1 = czh ? ((fk0 + 1u < p.fnz) ? (fk0 + 1u) : fk0) : ck;\n"
        "    uint fj0 = cyh ? (cj * 2u) : cj, fj1 = cyh ? ((fj0 + 1u < p.fny) ? (fj0 + 1u) : fj0) : cj;\n"
        "    uint fi0 = cxh ? (ci * 2u) : ci, fi1 = cxh ? ((fi0 + 1u < p.fnx) ? (fi0 + 1u) : fi0) : ci;\n"
        "    // comp 0 (x)\n"
        "    float sx = 0.0f;\n"
        "    for (uint fk = fk0; fk <= fk1; fk++) {\n"
        "        for (uint fj = fj0; fj <= fj1; fj++) {\n"
        "            uint base = fk * fsxy + fj * p.fnx;\n"
        "            if (!cxh) { if (ci + 1u < p.fnx) sx += fr[base + ci]; }\n"
        "            else {\n"
        "                if (fi0 + 1u < p.fnx) sx += 0.5f * fr[base + fi0];\n"
        "                if (fi0 + 2u < p.fnx) sx += fr[base + fi0 + 1u];\n"
        "                if (fi0 + 3u < p.fnx) sx += 0.5f * fr[base + fi0 + 2u];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    cr[p.off_b + gid] = sx;\n"
        "    // comp 1 (y)\n"
        "    float sy = 0.0f;\n"
        "    for (uint fk = fk0; fk <= fk1; fk++) {\n"
        "        for (uint fi = fi0; fi <= fi1; fi++) {\n"
        "            uint base = fn + fk * fsxy + fi;\n"
        "            if (p.dim == 3u) {\n"
        "                if (!cyh) { if (cj + 1u < p.fny) sy += fr[base + cj * p.fnx]; }\n"
        "                else {\n"
        "                    if (fj0 + 1u < p.fny) sy += 0.5f * fr[base + fj0 * p.fnx];\n"
        "                    if (fj0 + 2u < p.fny) sy += fr[base + (fj0 + 1u) * p.fnx];\n"
        "                    if (fj0 + 3u < p.fny) sy += 0.5f * fr[base + (fj0 + 2u) * p.fnx];\n"
        "                }\n"
        "            } else {\n"
        "                if (!cyh) { sy += fr[base + cj * p.fnx]; }\n"
        "                else {\n"
        "                    if (fj0 + 1u == p.fny) sy += fr[base + fj0 * p.fnx];\n"
        "                    else if (fj0 < p.fny) sy += 0.5f * fr[base + fj0 * p.fnx];\n"
        "                    if (fj0 + 1u < p.fny) sy += fr[base + (fj0 + 1u) * p.fnx];\n"
        "                    if (fj0 + 3u < p.fny) sy += 0.5f * fr[base + (fj0 + 2u) * p.fnx];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    cr[p.off_b + cn + gid] = sy;\n"
        "    if (p.dim == 3u) {\n"
        "        float sz = 0.0f;\n"
        "        for (uint fj = fj0; fj <= fj1; fj++) {\n"
        "            for (uint fi = fi0; fi <= fi1; fi++) {\n"
        "                uint base = 2u * fn + fj * p.fnx + fi;\n"
        "                if (!czh) { sz += fr[base + ck * fsxy]; }\n"
        "                else {\n"
        "                    if (fk0 + 1u == p.fnz) sz += fr[base + fk0 * fsxy];\n"
        "                    else if (fk0 < p.fnz) sz += 0.5f * fr[base + fk0 * fsxy];\n"
        "                    if (fk0 + 1u < p.fnz) sz += fr[base + (fk0 + 1u) * fsxy];\n"
        "                    if (fk0 + 3u < p.fnz) sz += 0.5f * fr[base + (fk0 + 2u) * fsxy];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        cr[p.off_b + 2u * cn + gid] = sz;\n"
        "    }\n"
        "}\n"
        "kernel void k_biot_prolong_add(device const float *cz [[buffer(0)]],\n"
        "                               device float *fz [[buffer(1)]],\n"
        "                               constant BiotP &p [[buffer(2)]],\n"
        "                               uint gid [[thread_position_in_grid]]) {\n"
        "    uint fsxy = p.fnx * p.fny, fn = fsxy * p.fnz;\n"
        "    if (gid >= fn) return;\n"
        "    uint csxy = p.cnx * p.cny, cn = csxy * p.cnz;\n"
        "    uint fk = gid / fsxy, rem = gid - fk * fsxy;\n"
        "    uint fj = rem / p.fnx, fi = rem - fj * p.fnx;\n"
        "    bool cxh = (p.fnx != p.cnx), cyh = (p.fny != p.cny), czh = (p.fnz != p.cnz);\n"
        "    uint ck0 = czh ? (fk >> 1u) : fk;\n"
        "    uint cj0 = cyh ? (fj >> 1u) : fj;\n"
        "    uint ci0 = cxh ? (fi >> 1u) : fi;\n"
        "    uint cid = ck0 * csxy + cj0 * p.cnx + ci0;\n"
        "    if (fi + 1u < p.fnx) {\n"
        "        float v = (!cxh || (fi & 1u) != 0u) ? cz[p.off_a + cid]\n"
        "                  : (0.5f * cz[p.off_a + cid] + (ci0 > 0u ? 0.5f * cz[p.off_a + cid - 1u] : 0.0f));\n"
        "        fz[p.off_b + gid] += v;\n"
        "    }\n"
        "    if (p.dim == 2u || fj + 1u < p.fny) {\n"
        "        float v = (!cyh || (fj & 1u) != 0u || (p.dim == 2u && fj + 1u == p.fny)) ? cz[p.off_a + cn + cid]\n"
        "                  : (0.5f * cz[p.off_a + cn + cid] + (cj0 > 0u ? 0.5f * cz[p.off_a + cn + cid - p.cnx] : 0.0f));\n"
        "        fz[p.off_b + fn + gid] += v;\n"
        "    }\n"
        "    if (p.dim == 3u) {\n"
        "        float v = (!czh || (fk & 1u) != 0u || fk + 1u == p.fnz) ? cz[p.off_a + 2u * cn + cid]\n"
        "                  : (0.5f * cz[p.off_a + 2u * cn + cid] + (ck0 > 0u ? 0.5f * cz[p.off_a + 2u * cn + cid - csxy] : 0.0f));\n"
        "        fz[p.off_b + 2u * fn + gid] += v;\n"
        "    }\n"
        "}\n"
        "kernel void k_biot_stress(device const float *u [[buffer(0)]],\n"
        "                          device const float *p_sol [[buffer(1)]],\n"
        "                          device float *tot_s [[buffer(2)]],\n"
        "                          device float *eff_s [[buffer(3)]],\n"
        "                          device atomic_uint *st [[buffer(4)]],\n"
        "                          constant BiotP &p [[buffer(5)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    uint sxy = p.nx * p.ny, n = sxy * p.nz;\n"
        "    if (gid >= n || st_load(st) != 0u) return;\n"
        "    uint k = gid / sxy, rem = gid - k * sxy;\n"
        "    uint j = rem / p.nx, i = rem - j * p.nx;\n"
        "    device const float *ux = u, *uy = u + n, *uz = u + 2u * n;\n"
        "    float ix = 1.0f / p.dx, iy = 1.0f / p.dy, iz = 1.0f / p.dz;\n"
        "    float ex = ((i + 1u < p.nx ? ux[gid] : 0.0f) - (i > 0u ? ux[gid - 1u] : 0.0f)) * ix;\n"
        "    float ey = (((p.dim == 2u || j + 1u < p.ny) ? uy[gid] : 0.0f) - (j > 0u ? uy[gid - p.nx] : 0.0f)) * iy;\n"
        "    float ez = (p.dim == 3u) ? ((uz[gid] - (k > 0u ? uz[gid - sxy] : 0.0f)) * iz) : 0.0f;\n"
        "    float exx = p.h_mod * ex + p.lam * (ey + ez);\n"
        "    float eyy = p.h_mod * ey + p.lam * (ex + ez);\n"
        "    float ap = p.alpha * p_sol[gid];\n"
        "    float txy = 0.0f; int cnt = 0;\n"
        "    for (int dj = -1; dj <= 0; dj++) {\n"
        "        int cj = int(j) + dj;\n"
        "        if (cj < 0 || cj + 1 >= int(p.ny)) continue;\n"
        "        for (int di = -1; di <= 0; di++) {\n"
        "            int ci = int(i) + di;\n"
        "            if (ci < 0 || ci + 1 >= int(p.nx)) continue;\n"
        "            uint cid = k * sxy + uint(cj) * p.nx + uint(ci);\n"
        "            txy += p.mu * ((ux[cid + p.nx] - ux[cid]) * iy + (uy[cid + 1u] - uy[cid]) * ix);\n"
        "            cnt++;\n"
        "        }\n"
        "    }\n"
        "    if (cnt > 0) txy /= float(cnt);\n"
        "    if (p.dim == 2u) {\n"
        "        if (!isfinite(exx) || !isfinite(eyy) || !isfinite(txy) || !isfinite(exx - ap) || !isfinite(eyy - ap)) st_or(st, POROUS_ST_RANGE);\n"
        "        if ((p.mask & 16u) != 0u) { eff_s[gid] = exx; eff_s[n + gid] = eyy; eff_s[2u * n + gid] = txy; }\n"
        "        if ((p.mask & 8u) != 0u) { tot_s[gid] = exx - ap; tot_s[n + gid] = eyy - ap; tot_s[2u * n + gid] = txy; }\n"
        "    } else {\n"
        "        float ezz = p.h_mod * ez + p.lam * (ex + ey);\n"
        "        float tyz = 0.0f, txz = 0.0f; int cyz = 0, cxz = 0;\n"
        "        for (int dk = -1; dk <= 0; dk++) {\n"
        "            int ck = int(k) + dk;\n"
        "            if (ck < 0 || ck + 1 >= int(p.nz)) continue;\n"
        "            for (int dj = -1; dj <= 0; dj++) {\n"
        "                int cj = int(j) + dj;\n"
        "                if (cj < 0 || cj + 1 >= int(p.ny)) continue;\n"
        "                uint cid = uint(ck) * sxy + uint(cj) * p.nx + i;\n"
        "                tyz += p.mu * ((uy[cid + sxy] - uy[cid]) * iz + (uz[cid + p.nx] - uz[cid]) * iy);\n"
        "                cyz++;\n"
        "            }\n"
        "            for (int di = -1; di <= 0; di++) {\n"
        "                int ci = int(i) + di;\n"
        "                if (ci < 0 || ci + 1 >= int(p.nx)) continue;\n"
        "                uint cid = uint(ck) * sxy + j * p.nx + uint(ci);\n"
        "                txz += p.mu * ((ux[cid + sxy] - ux[cid]) * iz + (uz[cid + 1u] - uz[cid]) * ix);\n"
        "                cxz++;\n"
        "            }\n"
        "        }\n"
        "        if (cyz > 0) tyz /= float(cyz);\n"
        "        if (cxz > 0) txz /= float(cxz);\n"
        "        if (!isfinite(exx) || !isfinite(eyy) || !isfinite(ezz) || !isfinite(tyz) || !isfinite(txz) || !isfinite(txy) || !isfinite(exx - ap) || !isfinite(eyy - ap) || !isfinite(ezz - ap)) st_or(st, POROUS_ST_RANGE);\n"
        "        if ((p.mask & 16u) != 0u) {\n"
        "            eff_s[gid] = exx; eff_s[n + gid] = eyy; eff_s[2u * n + gid] = ezz;\n"
        "            eff_s[3u * n + gid] = tyz; eff_s[4u * n + gid] = txz; eff_s[5u * n + gid] = txy;\n"
        "        }\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            tot_s[gid] = exx - ap; tot_s[n + gid] = eyy - ap; tot_s[2u * n + gid] = ezz - ap;\n"
        "            tot_s[3u * n + gid] = tyz; tot_s[4u * n + gid] = txz; tot_s[5u * n + gid] = txy;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 4 (Dual-Porosity SRAM PCR) & Pillar 5 (3D TVD Transport)
// ---------------------------------------------------------------------------

static NSString *porous_msl_part4(void)
{
    static const char s[] =
        "// --- Pillar 4: Batched Warren-Root Dual-Porosity ---\n"
        "kernel void k_dp_validate(device const float *pf [[buffer(0)]],\n"
        "                          device const float *pm [[buffer(1)]],\n"
        "                          device const float *kf [[buffer(2)]],\n"
        "                          device const float *sf [[buffer(3)]],\n"
        "                          device const float *sm [[buffer(4)]],\n"
        "                          device const float *q [[buffer(5)]],\n"
        "                          device atomic_uint *st [[buffer(6)]],\n"
        "                          constant DpP &p [[buffer(7)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint gsz [[threads_per_grid]]) {\n"
        "    uint nc = p.nx * p.ny;\n"
        "    uint base = p.b_start * nc;\n"
        "    uint tot = p.batch * nc;\n"
        "    for (uint i = gid; i < tot; i += gsz) {\n"
        "        uint idx = base + i;\n"
        "        float v0 = pf[idx], v1 = pm[idx], v2 = kf[idx], v3 = sf[idx], v4 = sm[idx];\n"
        "        float v5 = p.has_q != 0u ? q[idx] : 0.0f;\n"
        "        if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) ||\n"
        "            !isfinite(v3) || !isfinite(v4) || !isfinite(v5)) {\n"
        "            st_or(st, POROUS_ST_NONFIN);\n"
        "        } else if (v2 <= 0.0f || v3 <= 0.0f || v4 <= 0.0f) {\n"
        "            st_or(st, POROUS_ST_RANGE);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// 100% TG-SRAM-resident Parallel Cyclic Reduction for 1D dual-porosity (nx <= 1024).\n"
        "kernel void k_dp_sram_pcr(device const float *pf_in [[buffer(0)]],\n"
        "                          device const float *pm_in [[buffer(1)]],\n"
        "                          device const float *kf [[buffer(2)]],\n"
        "                          device const float *sf [[buffer(3)]],\n"
        "                          device const float *sm [[buffer(4)]],\n"
        "                          device const float *q_src [[buffer(5)]],\n"
        "                          device float *pf_out [[buffer(6)]],\n"
        "                          device float *pm_out [[buffer(7)]],\n"
        "                          device atomic_uint *st [[buffer(8)]],\n"
        "                          constant DpP &p [[buffer(9)]],\n"
        "                          threadgroup float *sm_raw [[threadgroup(0)]],\n"
        "                          uint tid [[thread_position_in_threadgroup]],\n"
        "                          uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    if (tgp >= p.batch) return;\n"
        "    threadgroup atomic_uint sm_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&sm_bad, st_load(st), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) return;\n"
        "    uint n = p.nx;\n"
        "    uint base = (p.b_start + tgp) * n;\n"
        "    threadgroup float *sp = sm_raw;\n"
        "    threadgroup float *sa = sp + n;\n"
        "    threadgroup float *sb = sa + n;\n"
        "    threadgroup float *sc = sb + n;\n"
        "    threadgroup float *sd = sc + n;\n"
        "    float r_pm[4], r_sf[4], r_sm[4], r_q[4], r_tl[4], r_tr[4], r_dbc[4], r_rm[4];\n"
        "    float th = p.theta, om = 1.0f - th;\n"
        "    float gam = (p.sigma * p.km) / p.mu;\n"
        "    bool dir_l = (p.bc == 2u), dir_r = (p.bc == 1u || p.bc == 2u);\n"
        "    for (uint e = 0u; e < 4u; e++) {\n"
        "        uint i = tid + e * POROUS_TG;\n"
        "        if (i < n) {\n"
        "            sp[i] = pf_in[base + i];\n"
        "            r_pm[e] = pm_in[base + i];\n"
        "            r_sf[e] = sf[base + i] / p.dt;\n"
        "            r_sm[e] = sm[base + i] / p.dt;\n"
        "            r_q[e] = p.has_q != 0u ? q_src[base + i] : 0.0f;\n"
        "            float ki = kf[base + i];\n"
        "            r_tl[e] = i > 0u ? (((harm_k(kf[base + i - 1u], ki) / p.mu) / p.dx) / p.dx) : 0.0f;\n"
        "            r_tr[e] = (i + 1u < n) ? (((harm_k(ki, kf[base + i + 1u]) / p.mu) / p.dx) / p.dx) : 0.0f;\n"
        "            float dbc = 0.0f;\n"
        "            if (dir_l && i == 0u) dbc += ((2.0f * ki / p.mu) / p.dx) / p.dx;\n"
        "            if (dir_r && i + 1u == n) dbc += ((2.0f * ki / p.mu) / p.dx) / p.dx;\n"
        "            r_dbc[e] = dbc;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        for (uint e = 0u; e < 4u; e++) {\n"
        "            uint i = tid + e * POROUS_TG;\n"
        "            if (i < n) {\n"
        "                float pfi = sp[i];\n"
        "                float am = r_sm[e] + th * gam;\n"
        "                float eta = (th * gam) / am;\n"
        "                float rm = ((r_sm[e] - om * gam) * r_pm[e] + (om * gam) * pfi) / am;\n"
        "                r_rm[e] = rm;\n"
        "                float tl = r_tl[e], tr = r_tr[e], dbc = r_dbc[e];\n"
        "                float rbc = dbc * p.p_bc;\n"
        "                float lap = (tl + tr + dbc) * pfi - rbc\n"
        "                          - (i > 0u ? tl * sp[i - 1u] : 0.0f)\n"
        "                          - (i + 1u < n ? tr * sp[i + 1u] : 0.0f);\n"
        "                sa[i] = i > 0u ? (-th * tl) : 0.0f;\n"
        "                sb[i] = r_sf[e] + th * (tl + tr + dbc) + th * gam * (1.0f - eta);\n"
        "                sc[i] = i + 1u < n ? (-th * tr) : 0.0f;\n"
        "                sd[i] = r_sf[e] * pfi + r_q[e] - om * lap + th * rbc\n"
        "                      - om * gam * (pfi - r_pm[e]) + th * gam * rm;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 1u; s < n; s <<= 1u) {\n"
        "            float na[4], nb[4], nc[4], nd[4];\n"
        "            for (uint e = 0u; e < 4u; e++) {\n"
        "                uint i = tid + e * POROUS_TG;\n"
        "                if (i < n) {\n"
        "                    float ai = sa[i], bi = sb[i], ci = sc[i], di = sd[i];\n"
        "                    float an = 0.0f, cn = 0.0f;\n"
        "                    if (i >= s) {\n"
        "                        float k1 = ai / sb[i - s];\n"
        "                        bi -= k1 * sc[i - s];\n"
        "                        di -= k1 * sd[i - s];\n"
        "                        an = -k1 * sa[i - s];\n"
        "                    }\n"
        "                    if (i + s < n) {\n"
        "                        float k2 = ci / sb[i + s];\n"
        "                        bi -= k2 * sa[i + s];\n"
        "                        di -= k2 * sd[i + s];\n"
        "                        cn = -k2 * sc[i + s];\n"
        "                    }\n"
        "                    na[e] = an; nb[e] = bi; nc[e] = cn; nd[e] = di;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint e = 0u; e < 4u; e++) {\n"
        "                uint i = tid + e * POROUS_TG;\n"
        "                if (i < n) { sa[i] = na[e]; sb[i] = nb[e]; sc[i] = nc[e]; sd[i] = nd[e]; }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        uint lbad = 0u;\n"
        "        for (uint e = 0u; e < 4u; e++) {\n"
        "            uint i = tid + e * POROUS_TG;\n"
        "            if (i < n) {\n"
        "                float pfn = sd[i] / sb[i];\n"
        "                float eta = (th * gam) / (r_sm[e] + th * gam);\n"
        "                float pmn = eta * pfn + r_rm[e];\n"
        "                if (!isfinite(pfn) || !isfinite(pmn)) lbad = POROUS_ST_RANGE;\n"
        "                sp[i] = pfn;\n"
        "                r_pm[e] = pmn;\n"
        "            }\n"
        "        }\n"
        "        if (lbad != 0u) atomic_fetch_or_explicit(&sm_bad, lbad, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) {\n"
        "            if (tid == 0u) st_or(st, POROUS_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "    for (uint e = 0u; e < 4u; e++) {\n"
        "        uint i = tid + e * POROUS_TG;\n"
        "        if (i < n) {\n"
        "            pf_out[base + i] = sp[i];\n"
        "            pm_out[base + i] = r_pm[e];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// General 1D Thomas / 2x2 block-Thomas fallback (nx > 1024 or k_mat_flow > 0).\n"
        "kernel void k_dp_1d_thomas(device const float *pf_in [[buffer(0)]],\n"
        "                           device const float *pm_in [[buffer(1)]],\n"
        "                           device const float *kf [[buffer(2)]],\n"
        "                           device const float *sf [[buffer(3)]],\n"
        "                           device const float *sm [[buffer(4)]],\n"
        "                           device const float *q_src [[buffer(5)]],\n"
        "                           device float *pf_out [[buffer(6)]],\n"
        "                           device float *pm_out [[buffer(7)]],\n"
        "                           device float *ws [[buffer(8)]],\n"
        "                           device atomic_uint *st [[buffer(9)]],\n"
        "                           constant DpP &p [[buffer(10)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= p.batch || st_load(st) != 0u) return;\n"
        "    uint n = p.nx;\n"
        "    uint base = (p.b_start + gid) * n;\n"
        "    float inv_dx2 = 1.0f / (p.dx * p.dx);\n"
        "    float th = p.theta, om = 1.0f - th;\n"
        "    float gam = (p.sigma * p.km) / p.mu;\n"
        "    bool dir_l = (p.bc == 2u), dir_r = (p.bc == 1u || p.bc == 2u);\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        pf_out[base + i] = pf_in[base + i];\n"
        "        pm_out[base + i] = pm_in[base + i];\n"
        "    }\n"
        "    if (p.k_mat_flow == 0.0f) {\n"
        "        device float *cp = ws + gid * (3u * n);\n"
        "        device float *dp = cp + n;\n"
        "        device float *rma = dp + n;\n"
        "        for (uint step = 0u; step < p.n_steps; step++) {\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float sfi = sf[base + i] / p.dt, smi = sm[base + i] / p.dt;\n"
        "                float am = smi + th * gam, eta = (th * gam) / am;\n"
        "                float rm = ((smi - om * gam) * pm_out[base + i] + (om * gam) * pf_out[base + i]) / am;\n"
        "                rma[i] = rm;\n"
        "                float ki = kf[base + i];\n"
        "                float tl = i > 0u ? ((harm_k(kf[base + i - 1u], ki) / p.mu) * inv_dx2) : 0.0f;\n"
        "                float tr = i + 1u < n ? ((harm_k(ki, kf[base + i + 1u]) / p.mu) * inv_dx2) : 0.0f;\n"
        "                float dbc = 0.0f;\n"
        "                if (dir_l && i == 0u) dbc += (2.0f * ki / p.mu) * inv_dx2;\n"
        "                if (dir_r && i + 1u == n) dbc += (2.0f * ki / p.mu) * inv_dx2;\n"
        "                float rbc = dbc * p.p_bc;\n"
        "                float pfi = pf_out[base + i];\n"
        "                float lap = (tl + tr + dbc) * pfi - rbc\n"
        "                          - (i > 0u ? tl * pf_out[base + i - 1u] : 0.0f)\n"
        "                          - (i + 1u < n ? tr * pf_out[base + i + 1u] : 0.0f);\n"
        "                float dg = sfi + th * (tl + tr + dbc) + th * gam * (1.0f - eta);\n"
        "                float ai = i > 0u ? (-th * tl) : 0.0f;\n"
        "                float ci = i + 1u < n ? (-th * tr) : 0.0f;\n"
        "                float rhs = sfi * pfi + (p.has_q != 0u ? q_src[base + i] : 0.0f)\n"
        "                          - om * lap + th * rbc - om * gam * (pfi - pm_out[base + i]) + th * gam * rm;\n"
        "                if (i == 0u) { cp[0] = ci / dg; dp[0] = rhs / dg; }\n"
        "                else { float den = dg - ai * cp[i - 1u]; cp[i] = ci / den; dp[i] = (rhs - ai * dp[i - 1u]) / den; }\n"
        "            }\n"
        "            pf_out[base + n - 1u] = dp[n - 1u];\n"
        "            for (int i = int(n) - 2; i >= 0; i--) pf_out[base + uint(i)] = dp[i] - cp[i] * pf_out[base + uint(i + 1)];\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float smi = sm[base + i] / p.dt, eta = (th * gam) / (smi + th * gam);\n"
        "                pm_out[base + i] = eta * pf_out[base + i] + rma[i];\n"
        "                if (!isfinite(pf_out[base + i]) || !isfinite(pm_out[base + i])) { st_or(st, POROUS_ST_RANGE); return; }\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        float tmc = (p.k_mat_flow / p.mu) * inv_dx2;\n"
        "        device float *cp = ws + gid * (6u * n);\n"
        "        device float *dp = cp + 4u * n;\n"
        "        for (uint step = 0u; step < p.n_steps; step++) {\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float sfi = sf[base + i] / p.dt, smi = sm[base + i] / p.dt;\n"
        "                float ki = kf[base + i];\n"
        "                float tl = i > 0u ? ((harm_k(kf[base + i - 1u], ki) / p.mu) * inv_dx2) : 0.0f;\n"
        "                float tr = i + 1u < n ? ((harm_k(ki, kf[base + i + 1u]) / p.mu) * inv_dx2) : 0.0f;\n"
        "                float tml = i > 0u ? tmc : 0.0f, tmr = i + 1u < n ? tmc : 0.0f;\n"
        "                float dbcf = 0.0f, dbcm = 0.0f;\n"
        "                if (dir_l && i == 0u) { dbcf += (2.0f * ki / p.mu) * inv_dx2; dbcm += 2.0f * tmc; }\n"
        "                if (dir_r && i + 1u == n) { dbcf += (2.0f * ki / p.mu) * inv_dx2; dbcm += 2.0f * tmc; }\n"
        "                float pfi = pf_out[base + i], pmi = pm_out[base + i];\n"
        "                float lapf = (tl + tr + dbcf) * pfi - dbcf * p.p_bc\n"
        "                           - (i > 0u ? tl * pf_out[base + i - 1u] : 0.0f)\n"
        "                           - (i + 1u < n ? tr * pf_out[base + i + 1u] : 0.0f);\n"
        "                float lapm = (tml + tmr + dbcm) * pmi - dbcm * p.p_bc\n"
        "                           - (i > 0u ? tml * pm_out[base + i - 1u] : 0.0f)\n"
        "                           - (i + 1u < n ? tmr * pm_out[base + i + 1u] : 0.0f);\n"
        "                float b00 = sfi + th * (tl + tr + dbcf) + th * gam, b01 = -th * gam;\n"
        "                float b10 = -th * gam, b11 = smi + th * (tml + tmr + dbcm) + th * gam;\n"
        "                float r0 = sfi * pfi + (p.has_q != 0u ? q_src[base + i] : 0.0f)\n"
        "                         - om * lapf + th * dbcf * p.p_bc - om * gam * (pfi - pmi);\n"
        "                float r1 = smi * pmi - om * lapm + th * dbcm * p.p_bc + om * gam * (pfi - pmi);\n"
        "                if (i > 0u) {\n"
        "                    float af = -th * tl, am = -th * tml;\n"
        "                    uint pi = 4u * (i - 1u), pd = 2u * (i - 1u);\n"
        "                    b00 -= af * cp[pi]; b01 -= af * cp[pi + 1u];\n"
        "                    b10 -= am * cp[pi + 2u]; b11 -= am * cp[pi + 3u];\n"
        "                    r0 -= af * dp[pd]; r1 -= am * dp[pd + 1u];\n"
        "                }\n"
        "                float det = b00 * b11 - b01 * b10;\n"
        "                if (!isfinite(det) || det <= 0.0f) { st_or(st, POROUS_ST_RANGE); return; }\n"
        "                float cf = i + 1u < n ? (-th * tr) : 0.0f, cm = i + 1u < n ? (-th * tmr) : 0.0f;\n"
        "                cp[4u * i + 0u] = (b11 * cf) / det; cp[4u * i + 1u] = (-b01 * cm) / det;\n"
        "                cp[4u * i + 2u] = (-b10 * cf) / det; cp[4u * i + 3u] = (b00 * cm) / det;\n"
        "                dp[2u * i + 0u] = (b11 * r0 - b01 * r1) / det;\n"
        "                dp[2u * i + 1u] = (-b10 * r0 + b00 * r1) / det;\n"
        "            }\n"
        "            pf_out[base + n - 1u] = dp[2u * (n - 1u)];\n"
        "            pm_out[base + n - 1u] = dp[2u * (n - 1u) + 1u];\n"
        "            for (int i = int(n) - 2; i >= 0; i--) {\n"
        "                uint ui = uint(i);\n"
        "                float fn1 = pf_out[base + ui + 1u], mn1 = pm_out[base + ui + 1u];\n"
        "                pf_out[base + ui] = dp[2u * ui] - (cp[4u * ui] * fn1 + cp[4u * ui + 1u] * mn1);\n"
        "                pm_out[base + ui] = dp[2u * ui + 1u] - (cp[4u * ui + 2u] * fn1 + cp[4u * ui + 3u] * mn1);\n"
        "            }\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                if (!isfinite(pf_out[base + i]) || !isfinite(pm_out[base + i])) { st_or(st, POROUS_ST_RANGE); return; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// 2D batched dual-porosity / dual-permeability (1 TG per batch, Jacobi-PCG).\n"
        "kernel void k_dp_2d_solve(device const float *pf_in [[buffer(0)]],\n"
        "                          device const float *pm_in [[buffer(1)]],\n"
        "                          device const float *kf [[buffer(2)]],\n"
        "                          device const float *sf [[buffer(3)]],\n"
        "                          device const float *sm [[buffer(4)]],\n"
        "                          device const float *q_src [[buffer(5)]],\n"
        "                          device float *pf_out [[buffer(6)]],\n"
        "                          device float *pm_out [[buffer(7)]],\n"
        "                          device float *ws [[buffer(8)]],\n"
        "                          device atomic_uint *st [[buffer(9)]],\n"
        "                          constant DpP &p [[buffer(10)]],\n"
        "                          uint tid [[thread_position_in_threadgroup]],\n"
        "                          uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    if (tgp >= p.batch) return;\n"
        "    threadgroup atomic_uint sm_bad;\n"
        "    alignas(16) threadgroup float2 sm_dot[POROUS_TG];\n"
        "    if (tid == 0u) atomic_store_explicit(&sm_bad, st_load(st), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = p.nx, ny = p.ny, n = nx * ny;\n"
        "    bool dual_p = (p.k_mat_flow > 0.0f);\n"
        "    uint ndof = dual_p ? (2u * n) : n;\n"
        "    uint base = (p.b_start + tgp) * n;\n"
        "    device float *bws = ws + tgp * (7u * ndof + n);\n"
        "    device float *xc = bws;\n"
        "    device float *rhs = xc + ndof;\n"
        "    device float *rv = rhs + ndof;\n"
        "    device float *zv = rv + ndof;\n"
        "    device float *pv = zv + ndof;\n"
        "    device float *ap = pv + ndof;\n"
        "    device float *dg = ap + ndof;\n"
        "    device float *rma = dg + ndof;\n"
        "    float th = p.theta, om = 1.0f - th, gam = (p.sigma * p.km) / p.mu;\n"
        "    float ixx = 1.0f / (p.dx * p.dx), iyy = 1.0f / (p.dy * p.dy);\n"
        "    float tmx = (p.k_mat_flow / p.mu) * ixx, tmy = (p.k_mat_flow / p.mu) * iyy;\n"
        "    bool dir_l = (p.bc == 2u), dir_r = (p.bc == 1u || p.bc == 2u);\n"
        "    for (uint id = tid; id < n; id += POROUS_TG) {\n"
        "        pf_out[base + id] = pf_in[base + id];\n"
        "        pm_out[base + id] = pm_in[base + id];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        for (uint id = tid; id < n; id += POROUS_TG) {\n"
        "            uint j = id / nx, i = id - j * nx;\n"
        "            float sfi = sf[base + id] / p.dt, smi = sm[base + id] / p.dt;\n"
        "            float ki = kf[base + id];\n"
        "            float tl = i > 0u ? ((harm_k(kf[base + id - 1u], ki) / p.mu) * ixx) : 0.0f;\n"
        "            float tr = i + 1u < nx ? ((harm_k(ki, kf[base + id + 1u]) / p.mu) * ixx) : 0.0f;\n"
        "            float tb = j > 0u ? ((harm_k(kf[base + id - nx], ki) / p.mu) * iyy) : 0.0f;\n"
        "            float tt = j + 1u < ny ? ((harm_k(ki, kf[base + id + nx]) / p.mu) * iyy) : 0.0f;\n"
        "            float dbcf = 0.0f;\n"
        "            if (dir_l && i == 0u) dbcf += (2.0f * ki / p.mu) * ixx;\n"
        "            if (dir_r && i + 1u == nx) dbcf += (2.0f * ki / p.mu) * ixx;\n"
        "            float pfi = pf_out[base + id], pmi = pm_out[base + id];\n"
        "            float lapf = (tl + tr + tb + tt + dbcf) * pfi - dbcf * p.p_bc\n"
        "                       - (i > 0u ? tl * pf_out[base + id - 1u] : 0.0f)\n"
        "                       - (i + 1u < nx ? tr * pf_out[base + id + 1u] : 0.0f)\n"
        "                       - (j > 0u ? tb * pf_out[base + id - nx] : 0.0f)\n"
        "                       - (j + 1u < ny ? tt * pf_out[base + id + nx] : 0.0f);\n"
        "            xc[id] = pfi;\n"
        "            if (!dual_p) {\n"
        "                float am = smi + th * gam, eta = (th * gam) / am;\n"
        "                float rm = ((smi - om * gam) * pmi + (om * gam) * pfi) / am;\n"
        "                rma[id] = rm;\n"
        "                dg[id] = sfi + th * (tl + tr + tb + tt + dbcf) + th * gam * (1.0f - eta);\n"
        "                rhs[id] = sfi * pfi + (p.has_q != 0u ? q_src[base + id] : 0.0f)\n"
        "                        - om * lapf + th * dbcf * p.p_bc - om * gam * (pfi - pmi) + th * gam * rm;\n"
        "            } else {\n"
        "                float ml = i > 0u ? tmx : 0.0f, mr = i + 1u < nx ? tmx : 0.0f;\n"
        "                float mb = j > 0u ? tmy : 0.0f, mt = j + 1u < ny ? tmy : 0.0f;\n"
        "                float dbcm = 0.0f;\n"
        "                if (dir_l && i == 0u) dbcm += 2.0f * tmx;\n"
        "                if (dir_r && i + 1u == nx) dbcm += 2.0f * tmx;\n"
        "                float lapm = (ml + mr + mb + mt + dbcm) * pmi - dbcm * p.p_bc\n"
        "                           - (i > 0u ? ml * pm_out[base + id - 1u] : 0.0f)\n"
        "                           - (i + 1u < nx ? mr * pm_out[base + id + 1u] : 0.0f)\n"
        "                           - (j > 0u ? mb * pm_out[base + id - nx] : 0.0f)\n"
        "                           - (j + 1u < ny ? mt * pm_out[base + id + nx] : 0.0f);\n"
        "                xc[n + id] = pmi;\n"
        "                dg[id] = sfi + th * (tl + tr + tb + tt + dbcf) + th * gam;\n"
        "                dg[n + id] = smi + th * (ml + mr + mb + mt + dbcm) + th * gam;\n"
        "                rhs[id] = sfi * pfi + (p.has_q != 0u ? q_src[base + id] : 0.0f)\n"
        "                        - om * lapf + th * dbcf * p.p_bc - om * gam * (pfi - pmi);\n"
        "                rhs[n + id] = smi * pmi - om * lapm + th * dbcm * p.p_bc + om * gam * (pfi - pmi);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        float2 lrz = float2(0.0f, 0.0f), lbn = float2(0.0f, 0.0f);\n"
        "        for (uint id = tid; id < n; id += POROUS_TG) {\n"
        "            uint j = id / nx, i = id - j * nx;\n"
        "            float ki = kf[base + id];\n"
        "            float tl = i > 0u ? ((harm_k(kf[base + id - 1u], ki) / p.mu) * ixx) : 0.0f;\n"
        "            float tr = i + 1u < nx ? ((harm_k(ki, kf[base + id + 1u]) / p.mu) * ixx) : 0.0f;\n"
        "            float tb = j > 0u ? ((harm_k(kf[base + id - nx], ki) / p.mu) * iyy) : 0.0f;\n"
        "            float tt = j + 1u < ny ? ((harm_k(ki, kf[base + id + nx]) / p.mu) * iyy) : 0.0f;\n"
        "            float af = dg[id] * xc[id] - (i > 0u ? th * tl * xc[id - 1u] : 0.0f)\n"
        "                     - (i + 1u < nx ? th * tr * xc[id + 1u] : 0.0f)\n"
        "                     - (j > 0u ? th * tb * xc[id - nx] : 0.0f)\n"
        "                     - (j + 1u < ny ? th * tt * xc[id + nx] : 0.0f)\n"
        "                     - (dual_p ? th * gam * xc[n + id] : 0.0f);\n"
        "            float r0 = rhs[id] - af, z0 = r0 / dg[id];\n"
        "            rv[id] = r0; zv[id] = z0; pv[id] = z0;\n"
        "            lrz = df2_add(lrz, df2_mul_f(r0, z0));\n"
        "            lbn = df2_add(lbn, df2_mul_f(rhs[id], rhs[id]));\n"
        "            if (dual_p) {\n"
        "                float amv = dg[n + id] * xc[n + id] - th * gam * xc[id]\n"
        "                          - (i > 0u ? th * tmx * xc[n + id - 1u] : 0.0f)\n"
        "                          - (i + 1u < nx ? th * tmx * xc[n + id + 1u] : 0.0f)\n"
        "                          - (j > 0u ? th * tmy * xc[n + id - nx] : 0.0f)\n"
        "                          - (j + 1u < ny ? th * tmy * xc[n + id + nx] : 0.0f);\n"
        "                float r1 = rhs[n + id] - amv, z1 = r1 / dg[n + id];\n"
        "                rv[n + id] = r1; zv[n + id] = z1; pv[n + id] = z1;\n"
        "                lrz = df2_add(lrz, df2_mul_f(r1, z1));\n"
        "                lbn = df2_add(lbn, df2_mul_f(rhs[n + id], rhs[n + id]));\n"
        "            }\n"
        "        }\n"
        "        float rz = df2_tg_sum(lrz, tid, POROUS_TG, sm_dot).x;\n"
        "        float bnorm = sqrt(df2_tg_sum(lbn, tid, POROUS_TG, sm_dot).x);\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (int it = 0; it < 128; it++) {\n"
        "            float2 lrr = float2(0.0f, 0.0f);\n"
        "            for (uint q = tid; q < ndof; q += POROUS_TG) lrr = df2_add(lrr, df2_mul_f(rv[q], rv[q]));\n"
        "            float rn = sqrt(df2_tg_sum(lrr, tid, POROUS_TG, sm_dot).x);\n"
        "            if (rn <= 1e-6f * (bnorm + 1e-30f)) break;\n"
        "            float2 lpap = float2(0.0f, 0.0f);\n"
        "            for (uint id = tid; id < n; id += POROUS_TG) {\n"
        "                uint j = id / nx, i = id - j * nx;\n"
        "                float ki = kf[base + id];\n"
        "                float tl = i > 0u ? ((harm_k(kf[base + id - 1u], ki) / p.mu) * ixx) : 0.0f;\n"
        "                float tr = i + 1u < nx ? ((harm_k(ki, kf[base + id + 1u]) / p.mu) * ixx) : 0.0f;\n"
        "                float tb = j > 0u ? ((harm_k(kf[base + id - nx], ki) / p.mu) * iyy) : 0.0f;\n"
        "                float tt = j + 1u < ny ? ((harm_k(ki, kf[base + id + nx]) / p.mu) * iyy) : 0.0f;\n"
        "                float af = dg[id] * pv[id] - (i > 0u ? th * tl * pv[id - 1u] : 0.0f)\n"
        "                         - (i + 1u < nx ? th * tr * pv[id + 1u] : 0.0f)\n"
        "                         - (j > 0u ? th * tb * pv[id - nx] : 0.0f)\n"
        "                         - (j + 1u < ny ? th * tt * pv[id + nx] : 0.0f)\n"
        "                         - (dual_p ? th * gam * pv[n + id] : 0.0f);\n"
        "                ap[id] = af;\n"
        "                lpap = df2_add(lpap, df2_mul_f(pv[id], af));\n"
        "                if (dual_p) {\n"
        "                    float amv = dg[n + id] * pv[n + id] - th * gam * pv[id]\n"
        "                              - (i > 0u ? th * tmx * pv[n + id - 1u] : 0.0f)\n"
        "                              - (i + 1u < nx ? th * tmx * pv[n + id + 1u] : 0.0f)\n"
        "                              - (j > 0u ? th * tmy * pv[n + id - nx] : 0.0f)\n"
        "                              - (j + 1u < ny ? th * tmy * pv[n + id + nx] : 0.0f);\n"
        "                    ap[n + id] = amv;\n"
        "                    lpap = df2_add(lpap, df2_mul_f(pv[n + id], amv));\n"
        "                }\n"
        "            }\n"
        "            float pap = df2_tg_sum(lpap, tid, POROUS_TG, sm_dot).x;\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (!isfinite(pap) || pap <= 0.0f) break;\n"
        "            float al = rz / pap;\n"
        "            if (!isfinite(al)) break;\n"
        "            float2 lrzn = float2(0.0f, 0.0f);\n"
        "            for (uint q = tid; q < ndof; q += POROUS_TG) {\n"
        "                xc[q] += al * pv[q];\n"
        "                float rnq = rv[q] - al * ap[q];\n"
        "                rv[q] = rnq;\n"
        "                float znq = rnq / dg[q];\n"
        "                zv[q] = znq;\n"
        "                lrzn = df2_add(lrzn, df2_mul_f(rnq, znq));\n"
        "            }\n"
        "            float rzn = df2_tg_sum(lrzn, tid, POROUS_TG, sm_dot).x;\n"
        "            if (!isfinite(rzn) || rzn <= 0.0f || rz <= 0.0f) break;\n"
        "            float be = rzn / rz;\n"
        "            if (!isfinite(be)) break;\n"
        "            for (uint q = tid; q < ndof; q += POROUS_TG) pv[q] = zv[q] + be * pv[q];\n"
        "            rz = rzn;\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        uint lbad = 0u;\n"
        "        for (uint id = tid; id < n; id += POROUS_TG) {\n"
        "            float pfn = xc[id];\n"
        "            float pmn = dual_p ? xc[n + id] : (((th * gam) / (sm[base + id] / p.dt + th * gam)) * pfn + rma[id]);\n"
        "            if (!isfinite(pfn) || !isfinite(pmn)) lbad = POROUS_ST_RANGE;\n"
        "            pf_out[base + id] = pfn;\n"
        "            pm_out[base + id] = pmn;\n"
        "        }\n"
        "        if (lbad != 0u) atomic_fetch_or_explicit(&sm_bad, lbad, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) {\n"
        "            if (tid == 0u) st_or(st, POROUS_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Pillar 5: 3D TVD Advection-Dispersion-Reaction Transport ---\n"
        "static inline float tvd_slope(float dc_up, float dc_dn, uint lim) {\n"
        "    if (lim == 2u) return 0.0f;\n"
        "    if ((dc_up > 0.0f && dc_dn > 0.0f) || (dc_up < 0.0f && dc_dn < 0.0f)) {\n"
        "        float a = fabs(dc_up), b = fabs(dc_dn);\n"
        "        float sgn = dc_dn >= 0.0f ? 1.0f : -1.0f;\n"
        "        if (lim == 0u) return sgn * harm_k(a, b);\n"
        "        float m1 = (2.0f * a < b) ? (2.0f * a) : b;\n"
        "        float m2 = (a < 2.0f * b) ? a : (2.0f * b);\n"
        "        return sgn * (m1 > m2 ? m1 : m2);\n"
        "    }\n"
        "    return 0.0f;\n"
        "}\n"
        "static inline float trans_face_f(float cm1, float c0, float c1, float c2,\n"
        "                                 float vf, float df, float inv_h, uint lim) {\n"
        "    float cf = (vf >= 0.0f) ? (c0 + 0.5f * tvd_slope(c0 - cm1, c1 - c0, lim))\n"
        "                            : (c1 - 0.5f * tvd_slope(c2 - c1, c1 - c0, lim));\n"
        "    return vf * cf - df * (c1 - c0) * inv_h;\n"
        "}\n"
        "static inline float sorp_mass(constant TransP &p, float c) {\n"
        "    if (p.sorption == 0u) return (1.0f + p.kd_lin) * c;\n"
        "    if (p.q_max == 0.0f || p.k_lang == 0.0f) return c;\n"
        "    float kc = p.k_lang * c;\n"
        "    if (!isfinite(kc)) return c + p.q_max;\n"
        "    return c + p.q_max * (kc / (1.0f + kc));\n"
        "}\n"
        "static inline float sorp_c(constant TransP &p, float m_tot, float dt_dec) {\n"
        "    if (!isfinite(m_tot)) return m_tot;\n"
        "    if (m_tot <= 0.0f) return 0.0f;\n"
        "    if (p.sorption == 0u) return m_tot / (1.0f + p.kd_lin + dt_dec);\n"
        "    float kl = p.k_lang, qm = p.q_max, a = 1.0f + dt_dec;\n"
        "    if (qm == 0.0f || kl == 0.0f) return m_tot / a;\n"
        "    float b = a + qm * kl - kl * m_tot;\n"
        "    float disc_sq = b * b + 4.0f * a * kl * m_tot;\n"
        "    float disc;\n"
        "    if (isfinite(disc_sq)) {\n"
        "        disc = sqrt(disc_sq);\n"
        "    } else {\n"
        "        float s4 = 2.0f * sqrt(a) * sqrt(kl) * sqrt(m_tot);\n"
        "        float ab = fabs(b);\n"
        "        float sc = max(ab, s4);\n"
        "        if (sc == 0.0f) return 0.0f;\n"
        "        float rb = ab / sc, rs = s4 / sc;\n"
        "        disc = sc * sqrt(rb * rb + rs * rs);\n"
        "    }\n"
        "    if (b >= 0.0f) {\n"
        "        float denom = b + disc;\n"
        "        return isfinite(denom) ? ((2.0f * m_tot) / denom) : (m_tot / (0.5f * b + 0.5f * disc));\n"
        "    }\n"
        "    float num = disc - b;\n"
        "    float denom = 2.0f * a * kl;\n"
        "    return (isfinite(num) && isfinite(denom)) ? (num / denom) : (((0.5f * disc - 0.5f * b) / a) / kl);\n"
        "}\n"
        "static inline float t_get_c(device const float *c, int i, int j, int k,\n"
        "                            constant TransP &p) {\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    if (p.bc == 2u) {\n"
        "        int ii = i % int(p.nx); if (ii < 0) ii += int(p.nx);\n"
        "        int jj = j % int(p.ny); if (jj < 0) jj += int(p.ny);\n"
        "        int kk = k % int(p.nz); if (kk < 0) kk += int(p.nz);\n"
        "        return c[uint(kk) * sxy + uint(jj) * p.nx + uint(ii)];\n"
        "    }\n"
        "    if (p.bc == 0u && i < 0) return p.c_inlet;\n"
        "    int ii = i < 0 ? 0 : (i >= int(p.nx) ? int(p.nx) - 1 : i);\n"
        "    int jj = j < 0 ? 0 : (j >= int(p.ny) ? int(p.ny) - 1 : j);\n"
        "    int kk = k < 0 ? 0 : (k >= int(p.nz) ? int(p.nz) - 1 : k);\n"
        "    return c[uint(kk) * sxy + uint(jj) * p.nx + uint(ii)];\n"
        "}\n"
        "static inline float3 disp_vec(constant TransP &p, float vx, float vy, float vz) {\n"
        "    float spd = norm3_safe(vx, vy, vz);\n"
        "    if (spd <= 0.0f) return float3(p.d_mol, p.d_mol, p.d_mol);\n"
        "    float rx = vx / spd, ry = vy / spd, rz = vz / spd;\n"
        "    float rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;\n"
        "    return float3(p.d_mol + spd * (p.alpha_l * rx2 + p.alpha_t * (ry2 + rz2)),\n"
        "                  p.d_mol + spd * (p.alpha_l * ry2 + p.alpha_t * (rx2 + rz2)),\n"
        "                  p.d_mol + spd * (p.alpha_l * rz2 + p.alpha_t * (rx2 + ry2)));\n"
        "}\n"
        "kernel void k_trans_validate(device const float *c_in [[buffer(0)]],\n"
        "                             device const float *vx [[buffer(1)]],\n"
        "                             device const float *vy [[buffer(2)]],\n"
        "                             device const float *vz [[buffer(3)]],\n"
        "                             device const float *src [[buffer(4)]],\n"
        "                             device atomic_uint *st [[buffer(5)]],\n"
        "                             constant TransP &p [[buffer(6)]],\n"
        "                             uint gid [[thread_position_in_grid]],\n"
        "                             uint gsz [[threads_per_grid]]) {\n"
        "    uint n = p.nx * p.ny * p.nz;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        float cv = c_in[i];\n"
        "        if (!isfinite(cv)) st_or(st, POROUS_ST_NONFIN);\n"
        "        else if (cv < 0.0f) st_or(st, POROUS_ST_RANGE);\n"
        "        if (p.has_v != 0u) {\n"
        "            if (!isfinite(vx[i]) || !isfinite(vy[i]) || !isfinite(vz[i])) st_or(st, POROUS_ST_NONFIN);\n"
        "        }\n"
        "        if (p.has_src != 0u) {\n"
        "            float sv = src[i];\n"
        "            if (!isfinite(sv)) st_or(st, POROUS_ST_NONFIN);\n"
        "            else if (sv < 0.0f) st_or(st, POROUS_ST_RANGE);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// 2.5D Z-streaming 16x16 TG SRAM-halo kernel for uniform velocity.\n"
        "kernel void k_trans_25d_unif(device const float *c_cur [[buffer(0)]],\n"
        "                             device const float *c_base [[buffer(1)]],\n"
        "                             device const float *src_in [[buffer(2)]],\n"
        "                             device float *c_dst [[buffer(3)]],\n"
        "                             device atomic_uint *st [[buffer(4)]],\n"
        "                             constant TransP &p [[buffer(5)]],\n"
        "                             uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                             uint2 lxy [[thread_position_in_threadgroup]],\n"
        "                             uint tid [[thread_index_in_threadgroup]]) {\n"
        "    alignas(16) threadgroup float sm_c[400];\n"
        "    threadgroup atomic_uint sm_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&sm_bad, st_load(st), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) return;\n"
        "    int bx = int(tgp.x * 16u), by = int(tgp.y * 16u);\n"
        "    int gx = bx + int(lxy.x), gy = by + int(lxy.y);\n"
        "    bool in_xy = (gx < int(p.nx) && gy < int(p.ny));\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    float ix = 1.0f / p.dx, iy = 1.0f / p.dy, iz = 1.0f / p.dz;\n"
        "    float dt_dec = p.dt * p.decay_lam;\n"
        "    int k0 = int(p.z_lo);\n"
        "    float cm2 = in_xy ? t_get_c(c_cur, gx, gy, k0 - 2, p) : 0.0f;\n"
        "    float cm1 = in_xy ? t_get_c(c_cur, gx, gy, k0 - 1, p) : 0.0f;\n"
        "    float cz0 = in_xy ? t_get_c(c_cur, gx, gy, k0, p) : 0.0f;\n"
        "    float cp1 = in_xy ? t_get_c(c_cur, gx, gy, k0 + 1, p) : 0.0f;\n"
        "    for (uint k = p.z_lo; k < p.z_hi; k++) {\n"
        "        int ki = int(k);\n"
        "        float cp2 = in_xy ? t_get_c(c_cur, gx, gy, ki + 2, p) : 0.0f;\n"
        "        for (uint q = tid; q < 400u; q += 256u) {\n"
        "            int sy = int(q / 20u), sx = int(q - uint(sy) * 20u);\n"
        "            sm_c[q] = t_get_c(c_cur, bx + sx - 2, by + sy - 2, ki, p);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (in_xy) {\n"
        "            uint sx = lxy.x + 2u, sy = lxy.y + 2u;\n"
        "            uint s0 = sy * 20u + sx;\n"
        "            float c0 = sm_c[s0];\n"
        "            float fx_l = 0.0f, fx_r = 0.0f;\n"
        "            if (gx == 0 && p.bc == 1u) fx_l = 0.0f;\n"
        "            else if (gx == 0 && p.bc == 0u) {\n"
        "                fx_l = p.vx0 * (p.vx0 >= 0.0f ? p.c_inlet : c0) - 2.0f * p.dxx0 * (c0 - p.c_inlet) * ix;\n"
        "            } else {\n"
        "                fx_l = trans_face_f(sm_c[s0 - 2u], sm_c[s0 - 1u], c0, sm_c[s0 + 1u], p.vx0, p.dxx0, ix, p.limiter);\n"
        "            }\n"
        "            if (gx + 1 == int(p.nx) && p.bc == 1u) fx_r = 0.0f;\n"
        "            else if (gx + 1 == int(p.nx) && p.bc == 0u) fx_r = p.vx0 >= 0.0f ? (p.vx0 * c0) : 0.0f;\n"
        "            else {\n"
        "                fx_r = trans_face_f(sm_c[s0 - 1u], c0, sm_c[s0 + 1u], sm_c[s0 + 2u], p.vx0, p.dxx0, ix, p.limiter);\n"
        "            }\n"
        "            float fy_l = 0.0f, fy_r = 0.0f;\n"
        "            if (p.ny > 1u) {\n"
        "                if (gy > 0 || p.bc == 2u) fy_l = trans_face_f(sm_c[s0 - 40u], sm_c[s0 - 20u], c0, sm_c[s0 + 20u], p.vy0, p.dyy0, iy, p.limiter);\n"
        "                if (gy + 1 < int(p.ny) || p.bc == 2u) fy_r = trans_face_f(sm_c[s0 - 20u], c0, sm_c[s0 + 20u], sm_c[s0 + 40u], p.vy0, p.dyy0, iy, p.limiter);\n"
        "            }\n"
        "            float fz_l = 0.0f, fz_r = 0.0f;\n"
        "            if (p.nz > 1u) {\n"
        "                if (k > 0u || p.bc == 2u) fz_l = trans_face_f(cm2, cm1, cz0, cp1, p.vz0, p.dzz0, iz, p.limiter);\n"
        "                if (k + 1u < p.nz || p.bc == 2u) fz_r = trans_face_f(cm1, cz0, cp1, cp2, p.vz0, p.dzz0, iz, p.limiter);\n"
        "            }\n"
        "            uint id = k * sxy + uint(gy) * p.nx + uint(gx);\n"
        "            float div_f = (fx_r - fx_l) * ix + (fy_r - fy_l) * iy + (fz_r - fz_l) * iz;\n"
        "            float sv = p.has_src != 0u ? src_in[id] : 0.0f;\n"
        "            float m_upd = sorp_mass(p, c0) + p.dt * (sv - div_f);\n"
        "            float cn = (p.has_base == 0u)\n"
        "                           ? sorp_c(p, m_upd, dt_dec)\n"
        "                           : sorp_c(p, 0.5f * sorp_mass(p, c_base[id]) + 0.5f * m_upd, 0.5f * dt_dec);\n"
        "            if (!isfinite(cn)) { st_or(st, POROUS_ST_NONFIN); cn = 0.0f; }\n"
        "            else if (cn < 0.0f) cn = 0.0f;\n"
        "            c_dst[id] = cn;\n"
        "        }\n"
        "        cm2 = cm1; cm1 = cz0; cz0 = cp1; cp1 = cp2;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "kernel void k_trans_3d_het(device const float *c_cur [[buffer(0)]],\n"
        "                           device const float *c_base [[buffer(1)]],\n"
        "                           device const float *vx_in [[buffer(2)]],\n"
        "                           device const float *vy_in [[buffer(3)]],\n"
        "                           device const float *vz_in [[buffer(4)]],\n"
        "                           device const float *src_in [[buffer(5)]],\n"
        "                           device float *c_dst [[buffer(6)]],\n"
        "                           device atomic_uint *st [[buffer(7)]],\n"
        "                           constant TransP &p [[buffer(8)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    uint sxy = p.nx * p.ny;\n"
        "    uint n_sub = (p.z_hi - p.z_lo) * sxy;\n"
        "    if (gid >= n_sub || st_load(st) != 0u) return;\n"
        "    uint dk = gid / sxy, rem = gid - dk * sxy;\n"
        "    uint k = p.z_lo + dk, j = rem / p.nx, i = rem - j * p.nx;\n"
        "    uint id = k * sxy + j * p.nx + i;\n"
        "    int ii = int(i), ji = int(j), ki = int(k);\n"
        "    float c0 = c_cur[id];\n"
        "    float vxc = vx_in[id], vyc = vy_in[id], vzc = vz_in[id];\n"
        "    uint im = i > 0u ? (i - 1u) : (p.bc == 2u ? (p.nx - 1u) : 0u);\n"
        "    uint ip = i + 1u < p.nx ? (i + 1u) : (p.bc == 2u ? 0u : (p.nx - 1u));\n"
        "    uint jm = j > 0u ? (j - 1u) : (p.bc == 2u ? (p.ny - 1u) : 0u);\n"
        "    uint jp = j + 1u < p.ny ? (j + 1u) : (p.bc == 2u ? 0u : (p.ny - 1u));\n"
        "    uint km = k > 0u ? (k - 1u) : (p.bc == 2u ? (p.nz - 1u) : 0u);\n"
        "    uint kp = k + 1u < p.nz ? (k + 1u) : (p.bc == 2u ? 0u : (p.nz - 1u));\n"
        "    uint id_xm = k * sxy + j * p.nx + im, id_xp = k * sxy + j * p.nx + ip;\n"
        "    uint id_ym = k * sxy + jm * p.nx + i, id_yp = k * sxy + jp * p.nx + i;\n"
        "    uint id_zm = km * sxy + j * p.nx + i, id_zp = kp * sxy + j * p.nx + i;\n"
        "    float vxl = 0.5f * (vx_in[id_xm] + vxc), vxr = 0.5f * (vxc + vx_in[id_xp]);\n"
        "    float vyl = 0.5f * (vy_in[id_ym] + vyc), vyr = 0.5f * (vyc + vy_in[id_yp]);\n"
        "    float vzl = 0.5f * (vz_in[id_zm] + vzc), vzr = 0.5f * (vzc + vz_in[id_zp]);\n"
        "    float dxxl = disp_vec(p, vxl, 0.5f * (vy_in[id_xm] + vyc), 0.5f * (vz_in[id_xm] + vzc)).x;\n"
        "    float dxxr = disp_vec(p, vxr, 0.5f * (vyc + vy_in[id_xp]), 0.5f * (vzc + vz_in[id_xp])).x;\n"
        "    float dyyl = disp_vec(p, 0.5f * (vx_in[id_ym] + vxc), vyl, 0.5f * (vz_in[id_ym] + vzc)).y;\n"
        "    float dyyr = disp_vec(p, 0.5f * (vxc + vx_in[id_yp]), vyr, 0.5f * (vzc + vz_in[id_yp])).y;\n"
        "    float dzzl = disp_vec(p, 0.5f * (vx_in[id_zm] + vxc), 0.5f * (vy_in[id_zm] + vyc), vzl).z;\n"
        "    float dzzr = disp_vec(p, 0.5f * (vxc + vx_in[id_zp]), 0.5f * (vyc + vy_in[id_zp]), vzr).z;\n"
        "    float ix = 1.0f / p.dx, iy = 1.0f / p.dy, iz = 1.0f / p.dz;\n"
        "    float fx_l = 0.0f, fx_r = 0.0f;\n"
        "    if (i == 0u && p.bc == 1u) fx_l = 0.0f;\n"
        "    else if (i == 0u && p.bc == 0u) fx_l = vxl * (vxl >= 0.0f ? p.c_inlet : c0) - 2.0f * dxxl * (c0 - p.c_inlet) * ix;\n"
        "    else fx_l = trans_face_f(t_get_c(c_cur, ii - 2, ji, ki, p), t_get_c(c_cur, ii - 1, ji, ki, p), c0, t_get_c(c_cur, ii + 1, ji, ki, p), vxl, dxxl, ix, p.limiter);\n"
        "    if (i + 1u == p.nx && p.bc == 1u) fx_r = 0.0f;\n"
        "    else if (i + 1u == p.nx && p.bc == 0u) fx_r = vxr >= 0.0f ? (vxr * c0) : 0.0f;\n"
        "    else fx_r = trans_face_f(t_get_c(c_cur, ii - 1, ji, ki, p), c0, t_get_c(c_cur, ii + 1, ji, ki, p), t_get_c(c_cur, ii + 2, ji, ki, p), vxr, dxxr, ix, p.limiter);\n"
        "    float fy_l = 0.0f, fy_r = 0.0f;\n"
        "    if (p.ny > 1u) {\n"
        "        if (j > 0u || p.bc == 2u) fy_l = trans_face_f(t_get_c(c_cur, ii, ji - 2, ki, p), t_get_c(c_cur, ii, ji - 1, ki, p), c0, t_get_c(c_cur, ii, ji + 1, ki, p), vyl, dyyl, iy, p.limiter);\n"
        "        if (j + 1u < p.ny || p.bc == 2u) fy_r = trans_face_f(t_get_c(c_cur, ii, ji - 1, ki, p), c0, t_get_c(c_cur, ii, ji + 1, ki, p), t_get_c(c_cur, ii, ji + 2, ki, p), vyr, dyyr, iy, p.limiter);\n"
        "    }\n"
        "    float fz_l = 0.0f, fz_r = 0.0f;\n"
        "    if (p.nz > 1u) {\n"
        "        if (k > 0u || p.bc == 2u) fz_l = trans_face_f(t_get_c(c_cur, ii, ji, ki - 2, p), t_get_c(c_cur, ii, ji, ki - 1, p), c0, t_get_c(c_cur, ii, ji, ki + 1, p), vzl, dzzl, iz, p.limiter);\n"
        "        if (k + 1u < p.nz || p.bc == 2u) fz_r = trans_face_f(t_get_c(c_cur, ii, ji, ki - 1, p), c0, t_get_c(c_cur, ii, ji, ki + 1, p), t_get_c(c_cur, ii, ji, ki + 2, p), vzr, dzzr, iz, p.limiter);\n"
        "    }\n"
        "    float div_f = (fx_r - fx_l) * ix + (fy_r - fy_l) * iy + (fz_r - fz_l) * iz;\n"
        "    float sv = p.has_src != 0u ? src_in[id] : 0.0f;\n"
        "    float m_upd = sorp_mass(p, c0) + p.dt * (sv - div_f);\n"
        "    float dt_dec = p.dt * p.decay_lam;\n"
        "    float cn = (p.has_base == 0u)\n"
        "                   ? sorp_c(p, m_upd, dt_dec)\n"
        "                   : sorp_c(p, 0.5f * sorp_mass(p, c_base[id]) + 0.5f * m_upd, 0.5f * dt_dec);\n"
        "    if (!isfinite(cn)) { st_or(st, POROUS_ST_NONFIN); cn = 0.0f; }\n"
        "    else if (cn < 0.0f) cn = 0.0f;\n"
        "    c_dst[id] = cn;\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 5: Pillar 6 (Peaceman Well Model & ES-MDA simdgroup_float8x8 MMA)
// ---------------------------------------------------------------------------

static NSString *porous_msl_part5(void)
{
    static const char s[] =
        "// --- Pillar 6: Peaceman Wellbore Productivity & ES-MDA ---\n"
        "kernel void k_esmda_val_copy(device const float *m_in [[buffer(0)]],\n"
        "                             device const float *d_obs [[buffer(1)]],\n"
        "                             device const float *obs_std [[buffer(2)]],\n"
        "                             device const float *alpha [[buffer(3)]],\n"
        "                             device const uint *wcell [[buffer(4)]],\n"
        "                             device const float *wgeom [[buffer(5)]],\n"
        "                             device const float *obs_mat [[buffer(6)]],\n"
        "                             device float *m_out [[buffer(7)]],\n"
        "                             device float *cw_buf [[buffer(8)]],\n"
        "                             device float *r0_out [[buffer(9)]],\n"
        "                             device atomic_uint *st [[buffer(10)]],\n"
        "                             constant EsmdaP &p [[buffer(11)]],\n"
        "                             uint gid [[thread_position_in_grid]],\n"
        "                             uint gsz [[threads_per_grid]]) {\n"
        "    uint mn = p.M * p.Ne;\n"
        "    uint tot_m = p.batch * mn;\n"
        "    uint m_base = p.b_start * mn;\n"
        "    if (((p.mask & 192u) == 192u) && ((mn & 3u) == 0u)) {\n"
        "        uint tot4 = tot_m >> 2u;\n"
        "        uint b4 = m_base >> 2u;\n"
        "        device const float4 *mi4 = (device const float4 *)m_in;\n"
        "        device float4 *mo4 = (device float4 *)m_out;\n"
        "        for (uint i = gid; i < tot4; i += gsz) {\n"
        "            float4 v = mi4[b4 + i];\n"
        "            if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {\n"
        "                st_or(st, POROUS_ST_NONFIN);\n"
        "            }\n"
        "            mo4[b4 + i] = v;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = gid; i < tot_m; i += gsz) {\n"
        "            float v = m_in[m_base + i];\n"
        "            if (!isfinite(v)) st_or(st, POROUS_ST_NONFIN);\n"
        "            m_out[m_base + i] = v;\n"
        "        }\n"
        "    }\n"
        "    uint tot_o = p.batch * p.Nd;\n"
        "    uint o_base = p.b_start * p.Nd;\n"
        "    for (uint i = gid; i < tot_o; i += gsz) {\n"
        "        float dv = d_obs[o_base + i], sv = obs_std[o_base + i];\n"
        "        if (!isfinite(dv) || !isfinite(sv)) st_or(st, POROUS_ST_NONFIN);\n"
        "        else if (sv <= 0.0f) st_or(st, POROUS_ST_RANGE);\n"
        "    }\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        for (uint i = gid; i < p.Na; i += gsz) {\n"
        "            float av = alpha[i];\n"
        "            if (!isfinite(av)) st_or(st, POROUS_ST_NONFIN);\n"
        "            else if (av <= 0.0f) st_or(st, POROUS_ST_RANGE);\n"
        "        }\n"
        "    }\n"
        "    if (p.obs_mode == 0u) {\n"
        "        for (uint w = gid; w < p.Nd; w += gsz) {\n"
        "            device const float *g = wgeom + w * 7u;\n"
        "            bool fin = true;\n"
        "            for (uint t = 0u; t < 7u; t++) if (!isfinite(g[t])) fin = false;\n"
        "            if (!fin) { st_or(st, POROUS_ST_NONFIN); continue; }\n"
        "            float dx = g[0], dy = g[1], dz = g[2], aniso = g[3], rw = g[4], sk = g[5], dp = g[6];\n"
        "            if (wcell[w] >= p.M || dx <= 0.0f || dy <= 0.0f || dz <= 0.0f || aniso <= 0.0f || rw <= 0.0f) {\n"
        "                st_or(st, POROUS_ST_RANGE); continue;\n"
        "            }\n"
        "            float sa = sqrt(aniso), qa = sqrt(sa);\n"
        "            float hm = dx > dy ? dx : dy;\n"
        "            float rx = dx / hm, ry = dy / hm;\n"
        "            float r0 = 0.28f * (hm * sqrt(sa * rx * rx + (ry * ry) / sa) / (qa + 1.0f / qa));\n"
        "            float den = log(r0 / rw) + sk;\n"
        "            float cw = ((2.0f * POROUS_PI * sa * dz * dp) / p.mu) / den;\n"
        "            if (!isfinite(r0) || r0 <= 0.0f || !isfinite(den) || den <= 0.0f || !isfinite(cw)) {\n"
        "                st_or(st, POROUS_ST_RANGE); continue;\n"
        "            }\n"
        "            cw_buf[w] = cw;\n"
        "            if ((p.mask & 2u) != 0u && p.b_start == 0u) r0_out[w] = r0;\n"
        "        }\n"
        "    } else {\n"
        "        uint htot = p.Nd * p.M;\n"
        "        for (uint i = gid; i < htot; i += gsz) {\n"
        "            if (!isfinite(obs_mat[i])) st_or(st, POROUS_ST_NONFIN);\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u && p.b_start == 0u) {\n"
        "            for (uint w = gid; w < p.Nd; w += gsz) r0_out[w] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void k_esmda_peaceman_df(device const float *m_cur [[buffer(0)]],\n"
        "                                device const uint *wcell [[buffer(1)]],\n"
        "                                device const float *cw_buf [[buffer(2)]],\n"
        "                                device float *df_out [[buffer(3)]],\n"
        "                                device atomic_uint *st [[buffer(4)]],\n"
        "                                constant EsmdaP &p [[buffer(5)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    uint nd_ne = p.Nd * p.Ne;\n"
        "    uint tot = p.batch * nd_ne;\n"
        "    if (gid >= tot || st_load(st) != 0u) return;\n"
        "    uint lb = gid / nd_ne;\n"
        "    uint rem = gid - lb * nd_ne;\n"
        "    uint w = rem / p.Ne;\n"
        "    uint e = rem - w * p.Ne;\n"
        "    uint b = p.b_start + lb;\n"
        "    uint cell = wcell[w];\n"
        "    float mv = m_cur[(b * p.M + cell) * p.Ne + e];\n"
        "    float v = (cw_buf[w] * p.k_ref) * exp(mv);\n"
        "    if (!isfinite(v)) { st_or(st, POROUS_ST_RANGE); v = 0.0f; }\n"
        "    uint dst_off = ((p.mask & 16u) != 0u) ? (b * nd_ne + rem) : gid;\n"
        "    df_out[dst_off] = v;\n"
        "}\n"
        "// Linear D_f[b, Nd, Ne] = H[Nd, M] * M[b, M, Ne] via simdgroup_float8x8 MMA.\n"
        "// Tile 32x64x32, 4 simdgroups (128 threads), 2x2 layout (16x32 per sg).\n"
        "kernel void k_esmda_linear_df_mma(device const float *H [[buffer(0)]],\n"
        "                                  device const float *M_cur [[buffer(1)]],\n"
        "                                  device float *df_out [[buffer(2)]],\n"
        "                                  device atomic_uint *st [[buffer(3)]],\n"
        "                                  constant EsmdaP &p [[buffer(4)]],\n"
        "                                  uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                                  uint tid [[thread_index_in_threadgroup]],\n"
        "                                  uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st_load(st) != 0u) return;\n"
        "    alignas(16) threadgroup float sm_a[32 * 36];\n"
        "    alignas(16) threadgroup float sm_b[32 * 68];\n"
        "    uint lb = tgp.z;\n"
        "    if (lb >= p.batch) return;\n"
        "    uint b = p.b_start + lb;\n"
        "    uint r0 = tgp.y * 32u, c0 = tgp.x * 64u;\n"
        "    uint sg_r = (sg_id >> 1u) * 16u, sg_c = (sg_id & 1u) * 32u;\n"
        "    simdgroup_float8x8 acc[2][4];\n"
        "    for (uint i = 0u; i < 2u; i++)\n"
        "        for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    device const float *Mb = M_cur + b * (p.M * p.Ne);\n"
        "    bool b_vec4 = ((p.mask & 64u) != 0u) && ((p.Ne & 3u) == 0u);\n"
        "    for (uint k0 = 0u; k0 < p.M; k0 += 32u) {\n"
        "        for (uint q = tid; q < 32u * 32u; q += 128u) {\n"
        "            uint lr = q >> 5u, lk = q & 31u;\n"
        "            uint gr = r0 + lr, gk = k0 + lk;\n"
        "            sm_a[lr * 36u + lk] = (gr < p.Nd && gk < p.M) ? H[gr * p.M + gk] : 0.0f;\n"
        "        }\n"
        "        if (b_vec4 && c0 + 64u <= p.Ne) {\n"
        "            for (uint q = tid; q < 32u * 16u; q += 128u) {\n"
        "                uint lk = q >> 4u, lc4 = (q & 15u) << 2u;\n"
        "                uint gk = k0 + lk;\n"
        "                float4 v = gk < p.M ? (*(device const float4 *)(Mb + gk * p.Ne + c0 + lc4)) : float4(0.0f);\n"
        "                *(threadgroup float4 *)(sm_b + lk * 68u + lc4) = v;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "                uint lk = q >> 6u, lc = q & 63u;\n"
        "                uint gk = k0 + lk, gc = c0 + lc;\n"
        "                sm_b[lk * 68u + lc] = (gk < p.M && gc < p.Ne) ? Mb[gk * p.Ne + gc] : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "            simdgroup_float8x8 ma[2], mb[4];\n"
        "            for (uint i = 0u; i < 2u; i++) simdgroup_load(ma[i], sm_a + (sg_r + i * 8u) * 36u + kk, 36u);\n"
        "            for (uint j = 0u; j < 4u; j++) simdgroup_load(mb[j], sm_b + kk * 68u + sg_c + j * 8u, 68u);\n"
        "            for (uint i = 0u; i < 2u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint i = 0u; i < 2u; i++)\n"
        "        for (uint j = 0u; j < 4u; j++)\n"
        "            simdgroup_store(acc[i][j], sm_b + (sg_r + i * 8u) * 68u + sg_c + j * 8u, 68u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint dst_base = ((p.mask & 16u) != 0u) ? (b * (p.Nd * p.Ne)) : (lb * (p.Nd * p.Ne));\n"
        "    for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "        uint lr = q >> 6u, lc = q & 63u;\n"
        "        uint gr = r0 + lr, gc = c0 + lc;\n"
        "        if (gr < p.Nd && gc < p.Ne) {\n"
        "            float v = sm_b[lr * 68u + lc];\n"
        "            if (!isfinite(v)) { st_or(st, POROUS_ST_RANGE); v = 0.0f; }\n"
        "            df_out[dst_base + gr * p.Ne + gc] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// Computes row means m_bar[lb, M] of M[b, M, Ne], 1 simdgroup (32 threads) per row.\n"
        "kernel void k_esmda_mbar(device const float *M_cur [[buffer(0)]],\n"
        "                         device float *m_bar [[buffer(1)]],\n"
        "                         device const atomic_uint *st [[buffer(2)]],\n"
        "                         constant EsmdaP &p [[buffer(3)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint tiisg [[thread_index_in_simdgroup]]) {\n"
        "    if (st_load(st) != 0u) return;\n"
        "    uint row_g = gid >> 5u;\n"
        "    uint tot_rows = p.batch * p.M;\n"
        "    if (row_g >= tot_rows) return;\n"
        "    uint lb = row_g / p.M;\n"
        "    uint r = row_g - lb * p.M;\n"
        "    uint b = p.b_start + lb;\n"
        "    device const float *row = M_cur + (b * p.M + r) * p.Ne;\n"
        "    float acc = 0.0f;\n"
        "    if (((p.mask & 64u) != 0u) && ((p.Ne & 3u) == 0u)) {\n"
        "        uint ne4 = p.Ne >> 2u;\n"
        "        device const float4 *r4 = (device const float4 *)row;\n"
        "        for (uint e = tiisg; e < ne4; e += 32u) {\n"
        "            float4 v = r4[e];\n"
        "            acc += (v.x + v.y) + (v.z + v.w);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint e = tiisg; e < p.Ne; e += 32u) acc += row[e];\n"
        "    }\n"
        "    float s = simd_sum(acc);\n"
        "    if (tiisg == 0u) m_bar[row_g] = s / float(p.Ne);\n"
        "}\n"
        "// Per-batch 128-thread TG: d_bar, dD, misfit, Philox4x32-10 E (+ optional EXACT_COV),\n"
        "// S = C_DD + alpha_k*C_D Cholesky L*L^T, and triangular solve X = S^{-1}*Y.\n"
        "kernel void k_esmda_chol_solve(device const float *M_cur [[buffer(0)]],\n"
        "                               device const float *m_bar [[buffer(1)]],\n"
        "                               device const float *df_buf [[buffer(2)]],\n"
        "                               device const float *d_obs [[buffer(3)]],\n"
        "                               device const float *obs_std [[buffer(4)]],\n"
        "                               device const float *alpha [[buffer(5)]],\n"
        "                               device float *dd_buf [[buffer(6)]],\n"
        "                               device float *eps_buf [[buffer(7)]],\n"
        "                               device float *x_buf [[buffer(8)]],\n"
        "                               device float *s_dev [[buffer(9)]],\n"
        "                               device float *q_dev [[buffer(10)]],\n"
        "                               device float *misfit [[buffer(11)]],\n"
        "                               device atomic_uint *st [[buffer(12)]],\n"
        "                               constant EsmdaP &p [[buffer(13)]],\n"
        "                               uint tid [[thread_position_in_threadgroup]],\n"
        "                               uint tgp [[threadgroup_position_in_grid]]) {\n"
        "    if (tgp >= p.batch) return;\n"
        "    alignas(16) threadgroup float sm_s[64 * 64];\n"
        "    alignas(16) threadgroup float2 sm_red[128];\n"
        "    threadgroup atomic_uint sm_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&sm_bad, st_load(st), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) return;\n"
        "    uint lb = tgp, b = p.b_start + lb;\n"
        "    uint Nd = p.Nd, Ne = p.Ne, nd_ne = Nd * Ne;\n"
        "    device const float *df = df_buf + lb * nd_ne;\n"
        "    device const float *obs = d_obs + b * Nd;\n"
        "    device const float *sd = obs_std + b * Nd;\n"
        "    device float *dd = dd_buf + lb * nd_ne;\n"
        "    device float *eps = eps_buf + lb * nd_ne;\n"
        "    device float *xm = x_buf + lb * nd_ne;\n"
        "    device float *smem = s_dev + lb * (Nd * Nd);\n"
        "    bool use_sm = (Nd <= 64u);\n"
        "    float ak = ((p.mask & 1u) != 0u) ? alpha[p.step_k] : p.alpha_def;\n"
        "    float sq_ak = sqrt(ak);\n"
        "\n"
        "    // 1. Compute d_bar, dD, and optional misfit[b, step_k]\n"
        "    float2 mis_acc = float2(0.0f, 0.0f);\n"
        "    for (uint j = 0u; j < Nd; j++) {\n"
        "        float2 s = float2(0.0f, 0.0f);\n"
        "        for (uint e = tid; e < Ne; e += 128u) s = df2_add(s, float2(df[j * Ne + e], 0.0f));\n"
        "        float2 tot = df2_tg_sum(s, tid, 128u, sm_red);\n"
        "        float mj = tot.x / float(Ne);\n"
        "        for (uint e = tid; e < Ne; e += 128u) dd[j * Ne + e] = df[j * Ne + e] - mj;\n"
        "        if (tid == 0u) {\n"
        "            float z = (mj - obs[j]) / sd[j];\n"
        "            mis_acc = df2_add(mis_acc, df2_mul_f(z, z));\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u && (p.mask & 4u) != 0u) {\n"
        "        misfit[b * (p.Na + 1u) + p.step_k] = mis_acc.x / float(Nd);\n"
        "    }\n"
        "    if ((p.mask & 32u) != 0u) return; // final misfit-only pass\n"
        "\n"
        "    // 2. Bit-identical Philox4x32-10 Gaussian perturbations\n"
        "    uint n_quads = (nd_ne + 3u) >> 2u;\n"
        "    for (uint q = tid; q < n_quads; q += 128u) {\n"
        "        float4 z4 = philox_normal4(b, p.step_k, q, 0u, p.seed_lo, p.seed_hi);\n"
        "        uint base = q << 2u;\n"
        "        if (base + 0u < nd_ne) eps[base + 0u] = z4.x;\n"
        "        if (base + 1u < nd_ne) eps[base + 1u] = z4.y;\n"
        "        if (base + 2u < nd_ne) eps[base + 2u] = z4.z;\n"
        "        if (base + 3u < nd_ne) eps[base + 3u] = z4.w;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Optional BM_POROUS_ESMDA_EXACT_COV conditioning\n"
        "    if ((p.mask & 8u) != 0u) {\n"
        "        for (uint j = 0u; j < Nd; j++) {\n"
        "            float2 s = float2(0.0f, 0.0f);\n"
        "            for (uint e = tid; e < Ne; e += 128u) s = df2_add(s, float2(eps[j * Ne + e], 0.0f));\n"
        "            float mj = df2_tg_sum(s, tid, 128u, sm_red).x / float(Ne);\n"
        "            for (uint e = tid; e < Ne; e += 128u) eps[j * Ne + e] -= mj;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (p.M + Nd + 1u < Ne) {\n"
        "            device float *qb = q_dev + lb * (p.M * Ne);\n"
        "            uint rank = 0u;\n"
        "            for (uint r = 0u; r < p.M; r++) {\n"
        "                float mbr = m_bar[lb * p.M + r];\n"
        "                for (uint e = tid; e < Ne; e += 128u) {\n"
        "                    qb[rank * Ne + e] = M_cur[(b * p.M + r) * Ne + e] - mbr;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                for (int pass = 0; pass < 2; pass++) {\n"
        "                    for (uint pp = 0u; pp < rank; pp++) {\n"
        "                        float2 dt2 = float2(0.0f, 0.0f);\n"
        "                        for (uint e = tid; e < Ne; e += 128u)\n"
        "                            dt2 = df2_add(dt2, df2_mul_f(qb[rank * Ne + e], qb[pp * Ne + e]));\n"
        "                        float dot = df2_tg_sum(dt2, tid, 128u, sm_red).x;\n"
        "                        for (uint e = tid; e < Ne; e += 128u) qb[rank * Ne + e] -= dot * qb[pp * Ne + e];\n"
        "                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                }\n"
        "                float2 n2 = float2(0.0f, 0.0f);\n"
        "                for (uint e = tid; e < Ne; e += 128u) n2 = df2_add(n2, df2_mul_f(qb[rank * Ne + e], qb[rank * Ne + e]));\n"
        "                float nrm = sqrt(df2_tg_sum(n2, tid, 128u, sm_red).x);\n"
        "                if (nrm > 1e-12f) {\n"
        "                    for (uint e = tid; e < Ne; e += 128u) qb[rank * Ne + e] = qb[rank * Ne + e] / nrm;\n"
        "                    rank++;\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                }\n"
        "            }\n"
        "            for (uint j = 0u; j < Nd; j++) {\n"
        "                for (int pass = 0; pass < 2; pass++) {\n"
        "                    for (uint pp = 0u; pp < rank; pp++) {\n"
        "                        float2 dt2 = float2(0.0f, 0.0f);\n"
        "                        for (uint e = tid; e < Ne; e += 128u)\n"
        "                            dt2 = df2_add(dt2, df2_mul_f(eps[j * Ne + e], qb[pp * Ne + e]));\n"
        "                        float dot = df2_tg_sum(dt2, tid, 128u, sm_red).x;\n"
        "                        for (uint e = tid; e < Ne; e += 128u) eps[j * Ne + e] -= dot * qb[pp * Ne + e];\n"
        "                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                }\n"
        "                float2 s = float2(0.0f, 0.0f);\n"
        "                for (uint e = tid; e < Ne; e += 128u) s = df2_add(s, float2(eps[j * Ne + e], 0.0f));\n"
        "                float mj = df2_tg_sum(s, tid, 128u, sm_red).x / float(Ne);\n"
        "                for (uint e = tid; e < Ne; e += 128u) eps[j * Ne + e] -= mj;\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        // Whiten E via Cholesky of C_E = (1/(Ne-1)) E E^T\n"
        "        for (uint ij = tid; ij < Nd * Nd; ij += 128u) {\n"
        "            uint r = ij / Nd, c = ij - r * Nd;\n"
        "            if (c <= r) {\n"
        "                float2 acc = float2(0.0f, 0.0f);\n"
        "                for (uint e = 0u; e < Ne; e++) acc = df2_add(acc, df2_mul_f(eps[r * Ne + e], eps[c * Ne + e]));\n"
        "                float v = acc.x * p.inv_nm1;\n"
        "                if (use_sm) { sm_s[r * Nd + c] = v; sm_s[c * Nd + r] = v; }\n"
        "                else { smem[r * Nd + c] = v; smem[c * Nd + r] = v; }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < Nd; k++) {\n"
        "            if (tid == 0u) {\n"
        "                float dkk = use_sm ? sm_s[k * Nd + k] : smem[k * Nd + k];\n"
        "                if (!isfinite(dkk) || dkk <= 0.0f) atomic_fetch_or_explicit(&sm_bad, POROUS_ST_RANGE, memory_order_relaxed);\n"
        "                else { float lk = sqrt(dkk); if (use_sm) sm_s[k * Nd + k] = lk; else smem[k * Nd + k] = lk; }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) {\n"
        "                if (tid == 0u) st_or(st, POROUS_ST_RANGE); return;\n"
        "            }\n"
        "            float lkk = use_sm ? sm_s[k * Nd + k] : smem[k * Nd + k];\n"
        "            for (uint i = k + 1u + tid; i < Nd; i += 128u) {\n"
        "                if (use_sm) sm_s[i * Nd + k] = sm_s[i * Nd + k] / lkk;\n"
        "                else smem[i * Nd + k] = smem[i * Nd + k] / lkk;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            uint rem = Nd - (k + 1u);\n"
        "            for (uint idx = tid; idx < rem * rem; idx += 128u) {\n"
        "                uint i = k + 1u + idx / rem, j = k + 1u + idx % rem;\n"
        "                if (j <= i) {\n"
        "                    if (use_sm) sm_s[i * Nd + j] -= sm_s[i * Nd + k] * sm_s[j * Nd + k];\n"
        "                    else smem[i * Nd + j] -= smem[i * Nd + k] * smem[j * Nd + k];\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint e = tid; e < Ne; e += 128u) {\n"
        "            for (uint i = 0u; i < Nd; i++) {\n"
        "                float2 sum = float2(eps[i * Ne + e], 0.0f);\n"
        "                for (uint k = 0u; k < i; k++) {\n"
        "                    float lik = use_sm ? sm_s[i * Nd + k] : smem[i * Nd + k];\n"
        "                    sum = df2_add(sum, df2_mul_f(-lik, eps[k * Ne + e]));\n"
        "                }\n"
        "                float lii = use_sm ? sm_s[i * Nd + i] : smem[i * Nd + i];\n"
        "                eps[i * Ne + e] = sum.x / lii;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // 3. Form S = (1/(Ne-1)) dD dD^T + alpha_k * diag(obs_std^2)\n"
        "    for (uint ij = tid; ij < Nd * Nd; ij += 128u) {\n"
        "        uint r = ij / Nd, c = ij - r * Nd;\n"
        "        if (c <= r) {\n"
        "            float acc = 0.0f;\n"
        "            device const float *dr = dd + r * Ne;\n"
        "            device const float *dc = dd + c * Ne;\n"
        "            for (uint e = 0u; e < Ne; e++) acc += dr[e] * dc[e];\n"
        "            float v = acc * p.inv_nm1;\n"
        "            if (r == c) { float s = sd[r]; v += ak * (s * s); }\n"
        "            if (use_sm) { sm_s[r * Nd + c] = v; sm_s[c * Nd + r] = v; }\n"
        "            else { smem[r * Nd + c] = v; smem[c * Nd + r] = v; }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    // 4. Baremetal Cholesky L * L^T = S\n"
        "    for (uint k = 0u; k < Nd; k++) {\n"
        "        if (tid == 0u) {\n"
        "            float dkk = use_sm ? sm_s[k * Nd + k] : smem[k * Nd + k];\n"
        "            if (!isfinite(dkk) || dkk <= 0.0f) atomic_fetch_or_explicit(&sm_bad, POROUS_ST_RANGE, memory_order_relaxed);\n"
        "            else { float lk = sqrt(dkk); if (use_sm) sm_s[k * Nd + k] = lk; else smem[k * Nd + k] = lk; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) {\n"
        "            if (tid == 0u) st_or(st, POROUS_ST_RANGE); return;\n"
        "        }\n"
        "        float lkk = use_sm ? sm_s[k * Nd + k] : smem[k * Nd + k];\n"
        "        for (uint i = k + 1u + tid; i < Nd; i += 128u) {\n"
        "            if (use_sm) sm_s[i * Nd + k] = sm_s[i * Nd + k] / lkk;\n"
        "            else smem[i * Nd + k] = smem[i * Nd + k] / lkk;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        uint rem = Nd - (k + 1u);\n"
        "        for (uint idx = tid; idx < rem * rem; idx += 128u) {\n"
        "            uint i = k + 1u + idx / rem, j = k + 1u + idx % rem;\n"
        "            if (j <= i) {\n"
        "                if (use_sm) sm_s[i * Nd + j] -= sm_s[i * Nd + k] * sm_s[j * Nd + k];\n"
        "                else smem[i * Nd + j] -= smem[i * Nd + k] * smem[j * Nd + k];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // 5. Innovation Y & triangular solve L * L^T * X = Y (register-resident for Nd <= 64)\n"
        "    uint lbad = 0u;\n"
        "    if (use_sm) {\n"
        "        float xc[64];\n"
        "        for (uint e = tid; e < Ne; e += 128u) {\n"
        "            for (uint i = 0u; i < Nd; i++) {\n"
        "                float sum = obs[i] + (sq_ak * sd[i]) * eps[i * Ne + e] - df[i * Ne + e];\n"
        "                for (uint k = 0u; k < i; k++) sum -= sm_s[i * Nd + k] * xc[k];\n"
        "                xc[i] = sum / sm_s[i * Nd + i];\n"
        "            }\n"
        "            for (int i = int(Nd) - 1; i >= 0; i--) {\n"
        "                uint ui = uint(i);\n"
        "                float sum = xc[ui];\n"
        "                for (uint k = ui + 1u; k < Nd; k++) sum -= sm_s[k * Nd + ui] * xc[k];\n"
        "                float xv = sum / sm_s[ui * Nd + ui];\n"
        "                if (!isfinite(xv)) lbad = POROUS_ST_RANGE;\n"
        "                xc[ui] = xv;\n"
        "                xm[ui * Ne + e] = xv;\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        for (uint e = tid; e < Ne; e += 128u) {\n"
        "            for (uint i = 0u; i < Nd; i++) {\n"
        "                float sum = obs[i] + (sq_ak * sd[i]) * eps[i * Ne + e] - df[i * Ne + e];\n"
        "                for (uint k = 0u; k < i; k++) sum -= smem[i * Nd + k] * xm[k * Ne + e];\n"
        "                xm[i * Ne + e] = sum / smem[i * Nd + i];\n"
        "            }\n"
        "            for (int i = int(Nd) - 1; i >= 0; i--) {\n"
        "                uint ui = uint(i);\n"
        "                float sum = xm[ui * Ne + e];\n"
        "                for (uint k = ui + 1u; k < Nd; k++) sum -= smem[k * Nd + ui] * xm[k * Ne + e];\n"
        "                float xv = sum / smem[ui * Nd + ui];\n"
        "                if (!isfinite(xv)) lbad = POROUS_ST_RANGE;\n"
        "                xm[ui * Ne + e] = xv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lbad != 0u) atomic_fetch_or_explicit(&sm_bad, lbad, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u && atomic_load_explicit(&sm_bad, memory_order_relaxed) != 0u) {\n"
        "        st_or(st, POROUS_ST_RANGE);\n"
        "    }\n"
        "}\n"
        "// C_MD[lb, M, Nd] = inv_nm1 * (M_cur[b, M, Ne] - m_bar) * dD[lb, Nd, Ne]^T via simdgroup_float8x8.\n"
        "// Tile 64x64x32, 4 simdgroups (128 threads), 2x2 layout (32x32 per sg).\n"
        "kernel void k_esmda_cmd_mma(device const float *M_cur [[buffer(0)]],\n"
        "                            device const float *m_bar [[buffer(1)]],\n"
        "                            device const float *dd_buf [[buffer(2)]],\n"
        "                            device float *cmd_out [[buffer(3)]],\n"
        "                            device atomic_uint *st [[buffer(4)]],\n"
        "                            constant EsmdaP &p [[buffer(5)]],\n"
        "                            uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st_load(st) != 0u) return;\n"
        "    alignas(16) threadgroup float sm_a[64 * 36];\n"
        "    alignas(16) threadgroup float sm_b[32 * 68];\n"
        "    uint lb = tgp.z;\n"
        "    if (lb >= p.batch) return;\n"
        "    uint b = p.b_start + lb;\n"
        "    uint r0 = tgp.y * 64u, c0 = tgp.x * 64u;\n"
        "    uint sg_r = (sg_id >> 1u) * 32u, sg_c = (sg_id & 1u) * 32u;\n"
        "    simdgroup_float8x8 acc[4][4];\n"
        "    for (uint i = 0u; i < 4u; i++)\n"
        "        for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    device const float *Mb = M_cur + b * (p.M * p.Ne);\n"
        "    device const float *mbb = m_bar + lb * p.M;\n"
        "    device const float *ddb = dd_buf + lb * (p.Nd * p.Ne);\n"
        "    bool a_vec4 = ((p.mask & 64u) != 0u) && ((p.Ne & 3u) == 0u);\n"
        "    for (uint k0 = 0u; k0 < p.Ne; k0 += 32u) {\n"
        "        if (a_vec4 && k0 + 32u <= p.Ne) {\n"
        "            for (uint q = tid; q < 64u * 8u; q += 128u) {\n"
        "                uint lr = q >> 3u, lk4 = (q & 7u) << 2u;\n"
        "                uint gr = r0 + lr;\n"
        "                float4 v = gr < p.M ? (*(device const float4 *)(Mb + gr * p.Ne + k0 + lk4) - float4(mbb[gr])) : float4(0.0f);\n"
        "                *(threadgroup float4 *)(sm_a + lr * 36u + lk4) = v;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint q = tid; q < 64u * 32u; q += 128u) {\n"
        "                uint lr = q >> 5u, lk = q & 31u;\n"
        "                uint gr = r0 + lr, gk = k0 + lk;\n"
        "                sm_a[lr * 36u + lk] = (gr < p.M && gk < p.Ne) ? (Mb[gr * p.Ne + gk] - mbb[gr]) : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "            uint lc = q >> 5u, lk = q & 31u;\n"
        "            uint gc = c0 + lc, gk = k0 + lk;\n"
        "            sm_b[lk * 68u + lc] = (gc < p.Nd && gk < p.Ne) ? ddb[gc * p.Ne + gk] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "            simdgroup_float8x8 ma[4], mb[4];\n"
        "            for (uint i = 0u; i < 4u; i++) simdgroup_load(ma[i], sm_a + (sg_r + i * 8u) * 36u + kk, 36u);\n"
        "            for (uint j = 0u; j < 4u; j++) simdgroup_load(mb[j], sm_b + kk * 68u + sg_c + j * 8u, 68u);\n"
        "            for (uint i = 0u; i < 4u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Store in two 32-row bands using sm_b[32 * 68] scratch\n"
        "    device float *C = cmd_out + lb * (p.M * p.Nd);\n"
        "    for (uint band = 0u; band < 2u; band++) {\n"
        "        if ((sg_id >> 1u) == band) {\n"
        "            for (uint i = 0u; i < 4u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++)\n"
        "                    simdgroup_store(acc[i][j], sm_b + (i * 8u) * 68u + sg_c + j * 8u, 68u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "            uint lr = q >> 6u, lc = q & 63u;\n"
        "            uint gr = r0 + band * 32u + lr, gc = c0 + lc;\n"
        "            if (gr < p.M && gc < p.Nd) C[gr * p.Nd + gc] = sm_b[lr * 68u + lc] * p.inv_nm1;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "// M_cur[b, M, Ne] += C_MD[lb, M, Nd] * X[lb, Nd, Ne] via simdgroup_float8x8.\n"
        "kernel void k_esmda_upd_mma(device const float *cmd_buf [[buffer(0)]],\n"
        "                            device const float *x_buf [[buffer(1)]],\n"
        "                            device float *M_cur [[buffer(2)]],\n"
        "                            device atomic_uint *st [[buffer(3)]],\n"
        "                            constant EsmdaP &p [[buffer(4)]],\n"
        "                            uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st_load(st) != 0u) return;\n"
        "    alignas(16) threadgroup float sm_a[64 * 36];\n"
        "    alignas(16) threadgroup float sm_b[32 * 68];\n"
        "    uint lb = tgp.z;\n"
        "    if (lb >= p.batch) return;\n"
        "    uint b = p.b_start + lb;\n"
        "    uint r0 = tgp.y * 64u, c0 = tgp.x * 64u;\n"
        "    uint sg_r = (sg_id >> 1u) * 32u, sg_c = (sg_id & 1u) * 32u;\n"
        "    simdgroup_float8x8 acc[4][4];\n"
        "    for (uint i = 0u; i < 4u; i++)\n"
        "        for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    device const float *Cb = cmd_buf + lb * (p.M * p.Nd);\n"
        "    device const float *Xb = x_buf + lb * (p.Nd * p.Ne);\n"
        "    device float *Mb = M_cur + b * (p.M * p.Ne);\n"
        "    bool m_vec4 = ((p.mask & 64u) != 0u) && ((p.Ne & 3u) == 0u);\n"
        "    for (uint k0 = 0u; k0 < p.Nd; k0 += 32u) {\n"
        "        for (uint q = tid; q < 64u * 32u; q += 128u) {\n"
        "            uint lr = q >> 5u, lk = q & 31u;\n"
        "            uint gr = r0 + lr, gk = k0 + lk;\n"
        "            sm_a[lr * 36u + lk] = (gr < p.M && gk < p.Nd) ? Cb[gr * p.Nd + gk] : 0.0f;\n"
        "        }\n"
        "        for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "            uint lk = q >> 6u, lc = q & 63u;\n"
        "            uint gk = k0 + lk, gc = c0 + lc;\n"
        "            sm_b[lk * 68u + lc] = (gk < p.Nd && gc < p.Ne) ? Xb[gk * p.Ne + gc] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "            simdgroup_float8x8 ma[4], mb[4];\n"
        "            for (uint i = 0u; i < 4u; i++) simdgroup_load(ma[i], sm_a + (sg_r + i * 8u) * 36u + kk, 36u);\n"
        "            for (uint j = 0u; j < 4u; j++) simdgroup_load(mb[j], sm_b + kk * 68u + sg_c + j * 8u, 68u);\n"
        "            for (uint i = 0u; i < 4u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint band = 0u; band < 2u; band++) {\n"
        "        if ((sg_id >> 1u) == band) {\n"
        "            for (uint i = 0u; i < 4u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++)\n"
        "                    simdgroup_store(acc[i][j], sm_b + (i * 8u) * 68u + sg_c + j * 8u, 68u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (m_vec4 && c0 + 64u <= p.Ne) {\n"
        "            for (uint q = tid; q < 32u * 16u; q += 128u) {\n"
        "                uint lr = q >> 4u, lc4 = (q & 15u) << 2u;\n"
        "                uint gr = r0 + band * 32u + lr;\n"
        "                if (gr < p.M) {\n"
        "                    float4 cur = *(device float4 *)(Mb + gr * p.Ne + c0 + lc4);\n"
        "                    float4 add = *(threadgroup float4 *)(sm_b + lr * 68u + lc4);\n"
        "                    float4 res = cur + add;\n"
        "                    if (!isfinite(res.x) || !isfinite(res.y) || !isfinite(res.z) || !isfinite(res.w)) {\n"
        "                        st_or(st, POROUS_ST_RANGE);\n"
        "                    }\n"
        "                    *(device float4 *)(Mb + gr * p.Ne + c0 + lc4) = res;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "                uint lr = q >> 6u, lc = q & 63u;\n"
        "                uint gr = r0 + band * 32u + lr, gc = c0 + lc;\n"
        "                if (gr < p.M && gc < p.Ne) {\n"
        "                    float res = Mb[gr * p.Ne + gc] + sm_b[lr * 68u + lc];\n"
        "                    if (!isfinite(res)) st_or(st, POROUS_ST_RANGE);\n"
        "                    Mb[gr * p.Ne + gc] = res;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "// Fused zero-materialization ES-MDA update for Nd <= 64 (16.0 KiB SRAM, 2 TGs/core):\n"
        "// Pass 1: C_MD[32, Nd] = inv_nm1 * (M[r0..r0+31, :] - m_bar) * dD^T -> sm_pool[0..2047]\n"
        "// Pass 2: M[r0..r0+31, :] += C_MD[32, Nd] * X[Nd, Ne] in 64-col tiles via sm_pool[2048..4095]\n"
        "kernel void k_esmda_fused_upd_mma(device float *M_cur [[buffer(0)]],\n"
        "                                  device const float *m_bar [[buffer(1)]],\n"
        "                                  device const float *dd_buf [[buffer(2)]],\n"
        "                                  device const float *x_buf [[buffer(3)]],\n"
        "                                  device atomic_uint *st [[buffer(4)]],\n"
        "                                  constant EsmdaP &p [[buffer(5)]],\n"
        "                                  uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                                  uint tid [[thread_index_in_threadgroup]],\n"
        "                                  uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st_load(st) != 0u) return;\n"
        "    alignas(16) threadgroup float sm_pool[4096];\n"
        "    uint lb = tgp.z;\n"
        "    if (lb >= p.batch) return;\n"
        "    uint b = p.b_start + lb;\n"
        "    uint r0 = tgp.y * 32u;\n"
        "    uint sg_r = (sg_id >> 1u) * 16u, sg_c = (sg_id & 1u) * 32u;\n"
        "    device float *Mb = M_cur + b * (p.M * p.Ne);\n"
        "    device const float *mbb = m_bar + lb * p.M;\n"
        "    device const float *ddb = dd_buf + lb * (p.Nd * p.Ne);\n"
        "    device const float *Xb = x_buf + lb * (p.Nd * p.Ne);\n"
        "    bool m_vec4 = ((p.mask & 64u) != 0u) && ((p.Ne & 3u) == 0u);\n"
        "\n"
        "    // Pass 1: C_MD[32 x 64] into registers, then sm_pool[0..2047]\n"
        "    threadgroup float *sm_a = sm_pool;\n"
        "    threadgroup float *sm_b = sm_pool + 1152u;\n"
        "    simdgroup_float8x8 acc[2][4];\n"
        "    for (uint i = 0u; i < 2u; i++)\n"
        "        for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    for (uint k0 = 0u; k0 < p.Ne; k0 += 32u) {\n"
        "        if (m_vec4 && k0 + 32u <= p.Ne) {\n"
        "            for (uint q = tid; q < 32u * 8u; q += 128u) {\n"
        "                uint lr = q >> 3u, lk4 = (q & 7u) << 2u;\n"
        "                uint gr = r0 + lr;\n"
        "                float4 v = gr < p.M ? (*(device const float4 *)(Mb + gr * p.Ne + k0 + lk4) - float4(mbb[gr])) : float4(0.0f);\n"
        "                *(threadgroup float4 *)(sm_a + lr * 36u + lk4) = v;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint q = tid; q < 32u * 32u; q += 128u) {\n"
        "                uint lr = q >> 5u, lk = q & 31u;\n"
        "                uint gr = r0 + lr, gk = k0 + lk;\n"
        "                sm_a[lr * 36u + lk] = (gr < p.M && gk < p.Ne) ? (Mb[gr * p.Ne + gk] - mbb[gr]) : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "            uint lc = q >> 5u, lk = q & 31u;\n"
        "            uint gk = k0 + lk;\n"
        "            sm_b[lk * 68u + lc] = (lc < p.Nd && gk < p.Ne) ? ddb[lc * p.Ne + gk] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "            simdgroup_float8x8 ma[2], mb[4];\n"
        "            for (uint i = 0u; i < 2u; i++) simdgroup_load(ma[i], sm_a + (sg_r + i * 8u) * 36u + kk, 36u);\n"
        "            for (uint j = 0u; j < 4u; j++) simdgroup_load(mb[j], sm_b + kk * 68u + sg_c + j * 8u, 68u);\n"
        "            for (uint i = 0u; i < 2u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float *sm_cmd = sm_pool;\n"
        "    threadgroup float *sm_x = sm_pool + 2048u;\n"
        "    for (uint i = 0u; i < 2u; i++)\n"
        "        for (uint j = 0u; j < 4u; j++)\n"
        "            simdgroup_store(acc[i][j], sm_cmd + (sg_r + i * 8u) * 64u + sg_c + j * 8u, 64u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "        uint lc = q & 63u;\n"
        "        sm_cmd[q] = (lc < p.Nd) ? (sm_cmd[q] * p.inv_nm1) : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Pass 2: M[r0..r0+31, c0..c0+63] += C_MD[32, Nd] * X[Nd, c0..c0+63]\n"
        "    for (uint c0 = 0u; c0 < p.Ne; c0 += 64u) {\n"
        "        for (uint i = 0u; i < 2u; i++)\n"
        "            for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        for (uint k0 = 0u; k0 < p.Nd; k0 += 32u) {\n"
        "            if (m_vec4 && c0 + 64u <= p.Ne) {\n"
        "                for (uint q = tid; q < 32u * 16u; q += 128u) {\n"
        "                    uint lk = q >> 4u, lc4 = (q & 15u) << 2u;\n"
        "                    uint gk = k0 + lk;\n"
        "                    float4 v = gk < p.Nd ? (*(device const float4 *)(Xb + gk * p.Ne + c0 + lc4)) : float4(0.0f);\n"
        "                    *(threadgroup float4 *)(sm_x + lk * 64u + lc4) = v;\n"
        "                }\n"
        "            } else {\n"
        "                for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "                    uint lk = q >> 6u, lc = q & 63u;\n"
        "                    uint gk = k0 + lk, gc = c0 + lc;\n"
        "                    sm_x[lk * 64u + lc] = (gk < p.Nd && gc < p.Ne) ? Xb[gk * p.Ne + gc] : 0.0f;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "                simdgroup_float8x8 ma[2], mb[4];\n"
        "                for (uint i = 0u; i < 2u; i++) simdgroup_load(ma[i], sm_cmd + (sg_r + i * 8u) * 64u + k0 + kk, 64u);\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_load(mb[j], sm_x + kk * 64u + sg_c + j * 8u, 64u);\n"
        "                for (uint i = 0u; i < 2u; i++)\n"
        "                    for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint i = 0u; i < 2u; i++)\n"
        "            for (uint j = 0u; j < 4u; j++)\n"
        "                simdgroup_store(acc[i][j], sm_x + (sg_r + i * 8u) * 64u + sg_c + j * 8u, 64u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (m_vec4 && c0 + 64u <= p.Ne) {\n"
        "            for (uint q = tid; q < 32u * 16u; q += 128u) {\n"
        "                uint lr = q >> 4u, lc4 = (q & 15u) << 2u;\n"
        "                uint gr = r0 + lr;\n"
        "                if (gr < p.M) {\n"
        "                    float4 cur = *(device float4 *)(Mb + gr * p.Ne + c0 + lc4);\n"
        "                    float4 add = *(threadgroup float4 *)(sm_x + lr * 64u + lc4);\n"
        "                    float4 res = cur + add;\n"
        "                    if (!isfinite(res.x) || !isfinite(res.y) || !isfinite(res.z) || !isfinite(res.w)) {\n"
        "                        st_or(st, POROUS_ST_RANGE);\n"
        "                    }\n"
        "                    *(device float4 *)(Mb + gr * p.Ne + c0 + lc4) = res;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint q = tid; q < 32u * 64u; q += 128u) {\n"
        "                uint lr = q >> 6u, lc = q & 63u;\n"
        "                uint gr = r0 + lr, gc = c0 + lc;\n"
        "                if (gr < p.M && gc < p.Ne) {\n"
        "                    float res = Mb[gr * p.Ne + gc] + sm_x[lr * 64u + lc];\n"
        "                    if (!isfinite(res)) st_or(st, POROUS_ST_RANGE);\n"
        "                    Mb[gr * p.Ne + gc] = res;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Metal Pipeline Cache (MTLMathModeSafe, MTLLanguageVersion3_1)
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_CHECK_FIN,
    K_SUMMARY,
    K_MG_DIAG,
    K_MG_COARSEN,
    K_MG_RBGS,
    K_MG_RES_RESTRICT,
    K_MG_PROLONG_ADD,
    K_MG_COARSE_SRAM,
    K_CG_SPMV_DQ,
    K_VEC_DOT_P1,
    K_CG_REDUCE,
    K_CG_UPD_XR_RR,
    K_CG_XPAY,
    K_CG_PREP_B,
    K_CG_WARM_SUB,
    K_CG_UNSCALE,
    K_VEC_BMAX,
    K_BMAX_COMMIT,
    K_DARCY_VAL_KMAX,
    K_DARCY_ASM,
    K_DARCY_FLUXES,
    K_IMPES_INIT,
    K_IMPES_MOB,
    K_IMPES_ASM,
    K_IMPES_UT,
    K_IMPES_SAT,
    K_BIOT_INIT,
    K_BIOT_SAVE_STEP,
    K_BIOT_RHS_U,
    K_BIOT_RHS_P,
    K_BIOT_AU_DQ,
    K_BIOT_CHEB_STEP,
    K_BIOT_EL_COARSE_SRAM,
    K_BIOT_RES,
    K_BIOT_RESTRICT,
    K_BIOT_PROLONG_ADD,
    K_BIOT_STRESS,
    K_DP_VAL,
    K_DP_SRAM_PCR,
    K_DP_1D_THOMAS,
    K_DP_2D_SOLVE,
    K_TRANS_VAL,
    K_TRANS_25D_UNIF,
    K_TRANS_3D_HET,
    K_ESMDA_VAL_COPY,
    K_ESMDA_PEACEMAN_DF,
    K_ESMDA_LIN_DF_MMA,
    K_ESMDA_MBAR,
    K_ESMDA_CHOL_SOLVE,
    K_ESMDA_CMD_MMA,
    K_ESMDA_UPD_MMA,
    K_ESMDA_FUSED_UPD_MMA,
    K_COUNT
};

static NSString *const k_porous_fn_names[K_COUNT] = {
    @"k_zero_u32",
    @"k_check_fin",
    @"k_summary",
    @"k_mg_compute_diag",
    @"k_mg_coarsen",
    @"k_mg_rbgs",
    @"k_mg_res_restrict",
    @"k_mg_prolong_add",
    @"k_mg_coarse_sram",
    @"k_cg_spmv_dq",
    @"k_vec_dot_p1",
    @"k_cg_reduce",
    @"k_cg_update_xr_rr",
    @"k_cg_xpay",
    @"k_cg_prep_b",
    @"k_cg_warm_sub",
    @"k_cg_unscale",
    @"k_vec_bmax",
    @"k_bmax_commit",
    @"k_darcy_val_kmax",
    @"k_darcy_asm",
    @"k_darcy_fluxes",
    @"k_impes_init",
    @"k_impes_mob",
    @"k_impes_asm",
    @"k_impes_ut",
    @"k_impes_sat",
    @"k_biot_init",
    @"k_biot_save_step",
    @"k_biot_rhs_u",
    @"k_biot_rhs_p",
    @"k_biot_au_dq",
    @"k_biot_cheb_step",
    @"k_biot_el_coarse_sram",
    @"k_biot_res",
    @"k_biot_restrict",
    @"k_biot_prolong_add",
    @"k_biot_stress",
    @"k_dp_validate",
    @"k_dp_sram_pcr",
    @"k_dp_1d_thomas",
    @"k_dp_2d_solve",
    @"k_trans_validate",
    @"k_trans_25d_unif",
    @"k_trans_3d_het",
    @"k_esmda_val_copy",
    @"k_esmda_peaceman_df",
    @"k_esmda_linear_df_mma",
    @"k_esmda_mbar",
    @"k_esmda_chol_solve",
    @"k_esmda_cmd_mma",
    @"k_esmda_upd_mma",
    @"k_esmda_fused_upd_mma",
};

typedef struct porous_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct porous_gpu_cache *next;
} porous_gpu_cache;

static pthread_mutex_t g_porous_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static porous_gpu_cache *g_porous_cache_head = NULL;

static void clear_porous_cache(porous_gpu_cache *c)
{
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
}

static porous_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                            size_t msg_sz)
{
    pthread_mutex_lock(&g_porous_cache_lock);
    for (porous_gpu_cache *c = g_porous_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_porous_cache_lock);
            return c;
        }
    }
    porous_gpu_cache *node = (porous_gpu_cache *)calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory for GPU porous cache");
        pthread_mutex_unlock(&g_porous_cache_lock);
        return NULL;
    }
    node->dev = dev;

    NSMutableString *src = [NSMutableString stringWithCapacity:98304u];
    [src appendString:porous_msl_part1()];
    [src appendString:porous_msl_part2()];
    [src appendString:porous_msl_part3()];
    [src appendString:porous_msl_part4()];
    [src appendString:porous_msl_part5()];

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    node->lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (node->lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal porous shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        clear_porous_cache(node);
        free(node);
        pthread_mutex_unlock(&g_porous_cache_lock);
        return NULL;
    }
    for (int i = 0; i < K_COUNT; i++) {
        id<MTLFunction> fn =
            [node->lib newFunctionWithName:k_porous_fn_names[i]];
        if (fn == nil) {
            if (msg != NULL && msg_sz > 0u) {
                snprintf(msg, msg_sz, "Metal function %s missing",
                         k_porous_fn_names[i].UTF8String);
            }
            clear_porous_cache(node);
            free(node);
            pthread_mutex_unlock(&g_porous_cache_lock);
            return NULL;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil ||
            node->pso[i].maxTotalThreadsPerThreadgroup < 128u) {
            if (msg != NULL && msg_sz > 0u) {
                snprintf(msg, msg_sz, "Metal PSO %s failed: %s",
                         k_porous_fn_names[i].UTF8String,
                         err ? err.localizedDescription.UTF8String : "tg<128");
            }
            clear_porous_cache(node);
            free(node);
            pthread_mutex_unlock(&g_porous_cache_lock);
            return NULL;
        }
    }
    if (node->pso[K_ESMDA_CMD_MMA].threadExecutionWidth != 32u) {
        set_msg(msg, msg_sz, "Metal simdgroup width != 32");
        clear_porous_cache(node);
        free(node);
        pthread_mutex_unlock(&g_porous_cache_lock);
        return NULL;
    }
    node->next = g_porous_cache_head;
    g_porous_cache_head = node;
    pthread_mutex_unlock(&g_porous_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    PSC_S_STATUS = 0,
    PSC_S_DUMMY = 1,
    PSC_S_CGST = 2,
    PSC_S_0 = 3,
    PSC_S_1 = 4,
    PSC_S_COUNT = 5,
    PSC_P_0 = 0,
    PSC_P_1 = 1,
    PSC_P_2 = 2,
    PSC_P_3 = 3,
    PSC_P_4 = 4,
    PSC_P_5 = 5,
    PSC_P_6 = 6,
    PSC_P_7 = 7,
    PSC_P_8 = 8,
    PSC_P_9 = 9,
    PSC_P_10 = 10,
    PSC_P_11 = 11,
    PSC_P_12 = 12,
    PSC_P_13 = 13,
    PSC_P_14 = 14,
    PSC_P_15 = 15,
    PSC_P_COUNT = 16
};

@interface BmPorousScratch : NSObject {
@public
    id<MTLBuffer> _sh[PSC_S_COUNT];
    id<MTLBuffer> _priv[PSC_P_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmPorousScratch
@end

static inline int scratch_add(uint64_t *tot, uint64_t add)
{
    if (add < 64ull) add = 64ull;
    if (add > (uint64_t)UINT32_MAX) return 0;
    if (add > POROUS_MAX_SCRATCH_TOTAL - *tot) return 0;
    *tot += add;
    return 1;
}

static id<MTLBuffer> ensure_priv(BmPorousScratch *sc, id<MTLDevice> dev,
                                 int idx, uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX) return nil;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) {
        return sc->_priv[idx];
    }
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:(NSUInteger)bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx];
}

static id<MTLBuffer> ensure_sh(BmPorousScratch *sc, id<MTLDevice> dev, int idx,
                               uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX) return nil;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) {
        return sc->_sh[idx];
    }
    sc->_sh[idx] = nil;
    sc->_sh[idx] = [dev newBufferWithLength:(NSUInteger)bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx];
}

@interface BmPorousScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPorousScratch *> *_slots;
}
- (BmPorousScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPorousScratch *)sc;
@end

@implementation BmPorousScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:16u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmPorousScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmPorousScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmPorousScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmPorousScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmPorousScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 16u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle & Mutex-Locked Rate-Gated Adaptive Warm-Clock EMA HETERO Tracker
// ---------------------------------------------------------------------------

typedef struct porous_hetero_tr {
    uint64_t key;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_oh_ns;
    double cpu_alone_ns;
    double gpu_alone_ns;
    double split_wall_ns;
    uint32_t calls;
    uint32_t probe_shift;
    uint32_t next_probe_call;
    int cpu_only;
    int gpu_only;
} porous_hetero_tr;

struct bm_gpu_porous {
    bm_porous_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    porous_gpu_cache *cache;
    BmPorousScratch *sync_sc;
    BmPorousScratchPool *enc_pool;
    float split_override;
    porous_hetero_tr hetero[POROUS_OP_COUNT];
    pthread_mutex_t cal_lock;
    pthread_mutex_t sync_lock;
};

static pthread_mutex_t g_porous_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static porous_gpu_cache *lazy_cache_build(bm_gpu_porous *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    porous_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_porous_build_lock);
    if (c->cache == NULL) {
        porous_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    porous_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_porous_build_lock);
    return out;
}

static porous_gpu_cache *lazy_cache_get(const bm_gpu_porous *ctx_in)
{
    return lazy_cache_build((bm_gpu_porous *)ctx_in, NULL, 0u);
}

static const double k_porous_init_frac[POROUS_OP_COUNT] = {
    0.85, // DARCY
    0.90, // IMPES
    0.90, // BIOT
    0.82, // DUAL_PORO
    0.85, // TRANSPORT
    0.66, // ESMDA (20-core Metal MMA + Dual-SME2 CPU!)
};

static inline double hetero_init_frac(uint32_t op)
{
    return op < POROUS_OP_COUNT ? k_porous_init_frac[op] : 0.85;
}

static uint64_t choose_gpu_items(uint64_t items, double frac, uint64_t step)
{
    if (step == 0ull || items <= step || frac <= 0.0) return 0ull;
    const uint64_t max_g = ((items - 1ull) / step) * step;
    if (max_g < step) return 0ull;
    uint64_t g =
        (uint64_t)floor(frac * (double)items / (double)step + 0.5) * step;
    if (g < step) g = step;
    if (g > max_g) g = max_g;
    return g;
}

static void hetero_reset_if_key(porous_hetero_tr *tr, uint32_t op, uint64_t key)
{
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = hetero_init_frac(op);
    }
}

// Locked selection: returns 0=split, 1=CPU-alone, 2=GPU-alone, plus want_ts.
static int hetero_select_locked(bm_gpu_porous *ctx, uint32_t op, uint64_t key,
                                double *frac_out, int *want_ts_out)
{
    if (ctx->split_override > 0.0f) {
        *frac_out = (double)ctx->split_override;
        *want_ts_out = 0;
        return 0;
    }
    porous_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    int wt = 0;
    if (tr->calls >= 1u && tr->calls <= 4u) wt = 1;
    else if ((tr->cpu_only || tr->gpu_only) && tr->calls >= tr->next_probe_call)
        wt = 1;
    else if (tr->calls >= POROUS_HETERO_RECAL_CALLS &&
             (tr->calls & (POROUS_HETERO_RECAL_CALLS - 1u)) == 0u) {
        wt = 1;
    }
    *want_ts_out = wt;

    // Rate-gated solo probes during warm-up (calls == 2 CPU only if competitive).
    if (tr->calls == 2u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate >= 0.35 * tr->gpu_rate) {
        *frac_out = 0.0;
        return 1;
    }
    if (tr->calls == 3u && tr->gpu_frac > 0.30) {
        *frac_out = 1.0;
        return 2;
    }
    if (tr->calls <= 4u) {
        *frac_out = tr->gpu_frac;
        return 0;
    }
    if (tr->cpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > POROUS_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : hetero_init_frac(op);
            return 0;
        }
        *frac_out = 0.0;
        return 1;
    }
    if (tr->gpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > POROUS_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : hetero_init_frac(op);
            return 0;
        }
        *frac_out = 1.0;
        return 2;
    }
    // Periodic solo probes at rem == 32, strictly rate-gated.
    if (tr->calls >= POROUS_HETERO_RECAL_CALLS / 2u) {
        const uint32_t rem = tr->calls & (POROUS_HETERO_RECAL_CALLS - 1u);
        if (rem == 32u) {
            const int want_gpu_probe =
                (((tr->calls / POROUS_HETERO_RECAL_CALLS) & 1u) == 0u);
            if (want_gpu_probe && tr->gpu_frac > 0.30) {
                *frac_out = 1.0;
                return 2;
            }
            if (!want_gpu_probe && tr->gpu_frac < 0.70) {
                *frac_out = 0.0;
                return 1;
            }
        }
    }
    *frac_out = tr->gpu_frac;
    return 0;
}

static void hetero_record_cpu_locked(bm_gpu_porous *ctx, uint32_t op,
                                     uint64_t key, double work, uint64_t cpu_ns)
{
    if (ctx->split_override > 0.0f) return;
    porous_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) { tr->calls++; return; }
    const double t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    tr->cpu_alone_ns =
        tr->cpu_alone_ns <= 0.0 ? t : (0.5 * tr->cpu_alone_ns + 0.5 * t);
    tr->cpu_rate = work / tr->cpu_alone_ns;
    tr->calls++;
}

static void hetero_record_gpu_locked(bm_gpu_porous *ctx, uint32_t op,
                                     uint64_t key, double work,
                                     uint64_t wall_ns)
{
    if (ctx->split_override > 0.0f) return;
    porous_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) { tr->calls++; return; }
    const double t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    tr->gpu_alone_ns =
        tr->gpu_alone_ns <= 0.0 ? t : (0.5 * tr->gpu_alone_ns + 0.5 * t);
    tr->gpu_rate = work / tr->gpu_alone_ns;
    tr->calls++;
}

static void hetero_record_split_locked(bm_gpu_porous *ctx, uint32_t op,
                                       uint64_t key, double work, double f_used,
                                       uint64_t gpu_ns, uint64_t cpu_ns,
                                       uint64_t wall_ns, int has_gpu_ts)
{
    if (ctx->split_override > 0.0f) return;
    porous_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) { tr->calls++; return; }
    const double w_g = work * f_used, w_c = work * (1.0 - f_used);
    const double c_t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    const double w_t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    tr->split_wall_ns =
        tr->split_wall_ns <= 0.0 ? w_t : (0.5 * tr->split_wall_ns + 0.5 * w_t);
    if (has_gpu_ts && gpu_ns > 0ull && w_g > 0.0 && w_c > 0.0) {
        const double cr_new = w_c / c_t;
        tr->cpu_rate =
            tr->cpu_rate <= 0.0
                ? cr_new
                : ((cr_new > tr->cpu_rate * POROUS_HETERO_SNAP_RATIO ||
                    tr->cpu_rate > cr_new * POROUS_HETERO_SNAP_RATIO)
                       ? cr_new
                       : (1.0 - POROUS_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                             POROUS_HETERO_RATE_WEIGHT * cr_new);
        const double gr_new = w_g / (double)gpu_ns;
        tr->gpu_rate =
            tr->gpu_rate <= 0.0
                ? gr_new
                : ((gr_new > tr->gpu_rate * POROUS_HETERO_SNAP_RATIO ||
                    tr->gpu_rate > gr_new * POROUS_HETERO_SNAP_RATIO)
                       ? gr_new
                       : (1.0 - POROUS_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                             POROUS_HETERO_RATE_WEIGHT * gr_new);
        if (w_t > c_t + 5e4 && w_t > (double)gpu_ns) {
            double oh = w_t - (double)gpu_ns;
            if (oh > (double)POROUS_HETERO_OH_CAP_NS) {
                oh = (double)POROUS_HETERO_OH_CAP_NS;
            }
            tr->gpu_oh_ns =
                tr->gpu_oh_ns <= 0.0 ? oh : (0.5 * tr->gpu_oh_ns + 0.5 * oh);
        }
        if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
            const double num = work / tr->cpu_rate - tr->gpu_oh_ns;
            const double den = work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
            double nf = den > 0.0 ? num / den : hetero_init_frac(op);
            if (nf > POROUS_HETERO_MAX_FRAC) nf = POROUS_HETERO_MAX_FRAC;
            if (nf >= POROUS_HETERO_MIN_FRAC &&
                (tr->calls <= 5u ||
                 fabs(nf - tr->gpu_frac) > POROUS_HETERO_HYSTERESIS)) {
                tr->gpu_frac = nf;
            }
            if (tr->calls >= 4u) {
                const int want_cpu =
                    (nf < POROUS_HETERO_MIN_FRAC) ||
                    (f_used <= 0.125 && (double)gpu_ns > c_t * 1.20) ||
                    (tr->cpu_alone_ns > 0.0 &&
                     w_t >= tr->cpu_alone_ns * POROUS_HETERO_WALL_CREEP &&
                     (tr->gpu_alone_ns <= 0.0 ||
                      tr->cpu_alone_ns <= tr->gpu_alone_ns));
                const int want_gpu =
                    !want_cpu &&
                    ((nf >= POROUS_HETERO_MAX_FRAC) ||
                     ((1.0 - f_used) <= 0.125 && c_t > (double)gpu_ns * 1.20) ||
                     (tr->gpu_alone_ns > 0.0 &&
                      w_t >= tr->gpu_alone_ns * 0.98));
                if (want_cpu) {
                    tr->cpu_only = 1;
                    tr->gpu_only = 0;
                    tr->next_probe_call =
                        tr->calls +
                        (POROUS_HETERO_RECAL_CALLS << tr->probe_shift);
                    if (tr->probe_shift < POROUS_HETERO_PROBE_SHIFT_MAX) {
                        tr->probe_shift++;
                    }
                } else if (want_gpu) {
                    tr->gpu_only = 1;
                    tr->cpu_only = 0;
                    tr->next_probe_call =
                        tr->calls +
                        (POROUS_HETERO_RECAL_CALLS << tr->probe_shift);
                    if (tr->probe_shift < POROUS_HETERO_PROBE_SHIFT_MAX) {
                        tr->probe_shift++;
                    }
                } else {
                    tr->cpu_only = 0;
                    tr->gpu_only = 0;
                    tr->probe_shift = 0u;
                }
            }
        }
    }
    tr->calls++;
}

bm_status bm_gpu_porous_create(void *device, void *queue, bm_porous_mode mode,
                               bm_gpu_porous **out, char *message,
                               size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid argument to bm_gpu_porous_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "command queue device mismatch");
            return BM_ERR_ARG;
        }
        if (dev == nil) {
            dev = q != nil ? q.device : MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Metal refused a command queue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmPorousScratch *sc = [[BmPorousScratch alloc] init];
        BmPorousScratchPool *pool = [[BmPorousScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_porous *ctx = (bm_gpu_porous *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->sync_sc = sc;
        ctx->enc_pool = pool;
        pthread_mutex_init(&ctx->cal_lock, NULL);
        pthread_mutex_init(&ctx->sync_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_POROUS_CPU && mode != BM_POROUS_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_porous_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_porous_free(bm_gpu_porous *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->sync_lock);
        pthread_mutex_destroy(&ctx->cal_lock);
        ctx->enc_pool = nil;
        ctx->sync_sc = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_porous_set_split(bm_gpu_porous *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static bm_status wait_event_spin(bm_gpu_porous *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + POROUS_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_porous *ctx,
                                        id<MTLCommandBuffer> cb, int need_ts,
                                        double *gpu_ns_out)
{
    if (need_ts) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++ctx->signal;
    [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(ctx, sig);
    if (st != BM_OK) {
        [cb waitUntilCompleted];
        return BM_ERR_GPU;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, porous_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t n)
{
    if (n == 0u) return;
    uint32_t tgs = div_up_u32(n, POROUS_TG);
    if (tgs > POROUS_VAL_MAX_TGS) tgs = POROUS_VAL_MAX_TGS;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, porous_gpu_cache *c,
                        id<MTLBuffer> dummy, id<MTLBuffer> a, size_t a_off,
                        id<MTLBuffer> pri, size_t pri_off, id<MTLBuffer> st_buf,
                        id<MTLBuffer> sum_out, size_t sum_off, porous_sum_p sp)
{
    [enc setComputePipelineState:c->pso[K_SUMMARY]];
    [enc setBuffer:(a ? a : dummy) offset:(a ? a_off : 0u) atIndex:0];
    [enc setBuffer:(pri ? pri : dummy) offset:(pri ? pri_off : 0u) atIndex:1];
    [enc setBuffer:st_buf offset:0u atIndex:2];
    [enc setBuffer:sum_out offset:sum_off atIndex:3];
    [enc setBytes:&sp length:sizeof sp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Shared GPU Exact-Galerkin MG-PCG Hierarchy & Single-CB Indirect Encoder
// ---------------------------------------------------------------------------

typedef struct gpu_mg_lv {
    uint32_t nx, ny, nz, n, off;
} gpu_mg_lv;

typedef struct gpu_mg_plan {
    uint32_t n_levels;
    uint32_t tot_cells;
    uint32_t dot_tgs;
    gpu_mg_lv lv[POROUS_MG_MAX_LEVELS];
    porous_ind_p ind_p;
    // Slot map: 0=dot_tgs, 1=full_1d_l0, 2=1tg, 3..3+L-1=rbgs_l, 13..13+L-1=full_l
    uint32_t slot_rbgs[POROUS_MG_MAX_LEVELS];
    uint32_t slot_full[POROUS_MG_MAX_LEVELS];
} gpu_mg_plan;

static void gpu_mg_plan_build(gpu_mg_plan *pl, uint32_t nx, uint32_t ny,
                              uint32_t nz)
{
    memset(pl, 0, sizeof *pl);
    uint32_t cx = nx, cy = ny, cz = nz, l = 0u, off = 0u;
    for (;;) {
        const uint32_t n = cx * cy * cz;
        pl->lv[l].nx = cx;
        pl->lv[l].ny = cy;
        pl->lv[l].nz = cz;
        pl->lv[l].n = n;
        pl->lv[l].off = off;
        off += n;
        l++;
        if (l >= POROUS_MG_MAX_LEVELS || n <= 512u) {
            break;
        }
        const uint32_t nx2 = cx > 1u ? (cx + 1u) >> 1u : 1u;
        const uint32_t ny2 = cy > 1u ? (cy + 1u) >> 1u : 1u;
        const uint32_t nz2 = cz > 1u ? (cz + 1u) >> 1u : 1u;
        if (nx2 == cx && ny2 == cy && nz2 == cz) break;
        cx = nx2;
        cy = ny2;
        cz = nz2;
    }
    pl->n_levels = l;
    pl->tot_cells = off;
    uint32_t dtgs = div_up_u32(pl->lv[0].n, POROUS_TG);
    if (dtgs > POROUS_DOT_MAX_TGS) dtgs = POROUS_DOT_MAX_TGS;
    pl->dot_tgs = dtgs;

    uint32_t s = 0u;
    pl->ind_p.gx[s++] = dtgs; // slot 0: dot_tgs
    pl->ind_p.gx[s++] = 1u;   // slot 1: single TG
    for (uint32_t k = 0u; k < l; k++) {
        const uint32_t nh =
            pl->lv[k].nz * pl->lv[k].ny * ((pl->lv[k].nx + 1u) >> 1u);
        pl->slot_rbgs[k] = s;
        pl->ind_p.gx[s++] = div_up_u32(nh, POROUS_TG);
        pl->slot_full[k] = s;
        pl->ind_p.gx[s++] = div_up_u32(pl->lv[k].n, POROUS_TG);
    }
    pl->ind_p.n_slots = s;
}

typedef struct mg_gpu_bufs {
    id<MTLBuffer> coeff;  // float4[tot_cells]
    id<MTLBuffer> dbc;    // float[tot_cells]
    id<MTLBuffer> mg_r;   // float[tot_cells] (level 0 is PCG r)
    id<MTLBuffer> mg_z;   // float[tot_cells] (level 0 is PCG z)
    id<MTLBuffer> b_rhs;  // float[n0]
    id<MTLBuffer> d_vec;  // float[n0]
    id<MTLBuffer> q_vec;  // float[n0]
    id<MTLBuffer> part;   // float2[POROUS_DOT_MAX_TGS]
    id<MTLBuffer> ind;    // uint[POROUS_IND_SLOTS * 3]
    id<MTLBuffer> cg_st;  // CgState (shared)
    id<MTLBuffer> bmax_u; // uint[4]
    id<MTLBuffer> st_buf; // atomic_uint[4] (shared)
} mg_gpu_bufs;

static void enc_mg_coarsen_gpu(id<MTLComputeCommandEncoder> enc,
                               porous_gpu_cache *c, const gpu_mg_plan *pl,
                               const mg_gpu_bufs *mb)
{
    porous_mg_p mp;
    memset(&mp, 0, sizeof mp);
    // Compute fine diag
    mp.nx = pl->lv[0].nx; mp.ny = pl->lv[0].ny; mp.nz = pl->lv[0].nz;
    mp.off_a = 0u;
    [enc setComputePipelineState:c->pso[K_MG_DIAG]];
    [enc setBuffer:mb->coeff offset:0u atIndex:0];
    [enc setBuffer:mb->dbc offset:0u atIndex:1];
    [enc setBytes:&mp length:sizeof mp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(pl->lv[0].n, POROUS_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    for (uint32_t l = 0u; l + 1u < pl->n_levels; l++) {
        const gpu_mg_lv *f = &pl->lv[l], *co = &pl->lv[l + 1u];
        mp.fnx = f->nx; mp.fny = f->ny; mp.fnz = f->nz;
        mp.cnx = co->nx; mp.cny = co->ny; mp.cnz = co->nz;
        mp.off_a = f->off; mp.off_b = co->off;
        [enc setComputePipelineState:c->pso[K_MG_COARSEN]];
        [enc setBuffer:mb->coeff offset:0u atIndex:0];
        [enc setBuffer:mb->dbc offset:0u atIndex:1];
        [enc setBytes:&mp length:sizeof mp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(co->n, POROUS_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        mp.nx = co->nx; mp.ny = co->ny; mp.nz = co->nz; mp.off_a = co->off;
        [enc setComputePipelineState:c->pso[K_MG_DIAG]];
        [enc setBuffer:mb->coeff offset:0u atIndex:0];
        [enc setBuffer:mb->dbc offset:0u atIndex:1];
        [enc setBytes:&mp length:sizeof mp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(co->n, POROUS_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    }
}

static void enc_mg_vcycle_ind(id<MTLComputeCommandEncoder> enc,
                              porous_gpu_cache *c, const gpu_mg_plan *pl,
                              const mg_gpu_bufs *mb, uint32_t l)
{
    const gpu_mg_lv *lv = &pl->lv[l];
    porous_mg_p mp;
    memset(&mp, 0, sizeof mp);
    if (l + 1u == pl->n_levels) {
        mp.nx = lv->nx; mp.ny = lv->ny; mp.nz = lv->nz;
        mp.off_a = lv->off; mp.off_b = lv->off; mp.off_c = lv->off;
        [enc setComputePipelineState:c->pso[K_MG_COARSE_SRAM]];
        [enc setBuffer:mb->coeff offset:0u atIndex:0];
        [enc setBuffer:mb->mg_r offset:0u atIndex:1];
        [enc setBuffer:mb->mg_z offset:0u atIndex:2];
        [enc setBytes:&mp length:sizeof mp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                               indirectBufferOffset:(1u * 12u)
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        return;
    }
    const size_t rb_off = (size_t)pl->slot_rbgs[l] * 12u;
    mp.nx = lv->nx; mp.ny = lv->ny; mp.nz = lv->nz;
    mp.off_a = lv->off; mp.off_b = lv->off; mp.off_c = lv->off;
    [enc setComputePipelineState:c->pso[K_MG_RBGS]];
    [enc setBuffer:mb->coeff offset:0u atIndex:0];
    [enc setBuffer:mb->mg_r offset:0u atIndex:1];
    [enc setBuffer:mb->mg_z offset:0u atIndex:2];
    // Symmetric 1 pre-sweep (Red with implicit z=0, then Black)
    mp.color = 0u; mp.flags = 1u;
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                           indirectBufferOffset:rb_off
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    mp.color = 1u; mp.flags = 0u;
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                           indirectBufferOffset:rb_off
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    // Fused fine residual + Galerkin restriction into coarse r
    const gpu_mg_lv *co = &pl->lv[l + 1u];
    mp.fnx = lv->nx; mp.fny = lv->ny; mp.fnz = lv->nz;
    mp.cnx = co->nx; mp.cny = co->ny; mp.cnz = co->nz;
    mp.off_a = lv->off; mp.off_b = lv->off; mp.off_c = lv->off; mp.off_d = co->off;
    [enc setComputePipelineState:c->pso[K_MG_RES_RESTRICT]];
    [enc setBuffer:mb->coeff offset:0u atIndex:0];
    [enc setBuffer:mb->mg_r offset:0u atIndex:1];
    [enc setBuffer:mb->mg_z offset:0u atIndex:2];
    [enc setBuffer:mb->mg_r offset:0u atIndex:3];
    [enc setBytes:&mp length:sizeof mp atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                           indirectBufferOffset:(size_t)pl->slot_full[l + 1u] * 12u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    enc_mg_vcycle_ind(enc, c, pl, mb, l + 1u);

    // Prolong-add coarse z -> fine z
    mp.off_a = co->off; mp.off_b = lv->off;
    [enc setComputePipelineState:c->pso[K_MG_PROLONG_ADD]];
    [enc setBuffer:mb->mg_z offset:0u atIndex:0];
    [enc setBuffer:mb->mg_z offset:0u atIndex:1];
    [enc setBytes:&mp length:sizeof mp atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                           indirectBufferOffset:(size_t)pl->slot_full[l] * 12u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    // Symmetric 1 post-sweep (Black then Red — exact adjoint)
    mp.nx = lv->nx; mp.ny = lv->ny; mp.nz = lv->nz;
    mp.off_a = lv->off; mp.off_b = lv->off; mp.off_c = lv->off; mp.flags = 0u;
    [enc setComputePipelineState:c->pso[K_MG_RBGS]];
    [enc setBuffer:mb->coeff offset:0u atIndex:0];
    [enc setBuffer:mb->mg_r offset:0u atIndex:1];
    [enc setBuffer:mb->mg_z offset:0u atIndex:2];
    mp.color = 1u;
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                           indirectBufferOffset:rb_off
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    mp.color = 0u;
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                           indirectBufferOffset:rb_off
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
}

static void enc_cg_reduce(id<MTLComputeCommandEncoder> enc, porous_gpu_cache *c,
                          const gpu_mg_plan *pl, const mg_gpu_bufs *mb,
                          uint32_t mode, float tol, int indirect)
{
    porous_mg_p mp;
    memset(&mp, 0, sizeof mp);
    mp.n_tot = pl->dot_tgs;
    mp.flags = mode;
    mp.tol = tol;
    [enc setComputePipelineState:c->pso[K_CG_REDUCE]];
    [enc setBuffer:mb->part offset:0u atIndex:0];
    [enc setBuffer:mb->cg_st offset:0u atIndex:1];
    [enc setBuffer:mb->ind offset:0u atIndex:2];
    [enc setBuffer:mb->st_buf offset:0u atIndex:3];
    [enc setBytes:&mp length:sizeof mp atIndex:4];
    [enc setBytes:&pl->ind_p length:sizeof pl->ind_p atIndex:5];
    if (indirect) {
        [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                               indirectBufferOffset:(1u * 12u)
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    }
}

static void enc_mg_pcg_gpu(id<MTLComputeCommandEncoder> enc,
                           porous_gpu_cache *c, const gpu_mg_plan *pl,
                           const mg_gpu_bufs *mb, id<MTLBuffer> x_buf,
                           size_t x_off, int warm_start, uint32_t max_iters,
                           float tol)
{
    const uint32_t n0 = pl->lv[0].n;
    const uint32_t dtgs = pl->dot_tgs;
    porous_mg_p mp;
    memset(&mp, 0, sizeof mp);
    mp.nx = pl->lv[0].nx; mp.ny = pl->lv[0].ny; mp.nz = pl->lv[0].nz;
    mp.n_tot = n0;

    // 1. Compute b_max = ||b||_inf
    enc_zero_u32(enc, c, mb->bmax_u, 0u, 4u);
    [enc setComputePipelineState:c->pso[K_VEC_BMAX]];
    [enc setBuffer:mb->b_rhs offset:0u atIndex:0];
    [enc setBuffer:mb->bmax_u offset:0u atIndex:1];
    [enc setBuffer:mb->cg_st offset:0u atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(dtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_BMAX_COMMIT]];
    [enc setBuffer:mb->bmax_u offset:0u atIndex:0];
    [enc setBuffer:mb->cg_st offset:0u atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    // 2. Scale r = b / b_max, scale/zero x, compute b_norm^2
    mp.off_a = 0u;
    mp.flags = warm_start ? 1u : 0u;
    [enc setComputePipelineState:c->pso[K_CG_PREP_B]];
    [enc setBuffer:mb->b_rhs offset:0u atIndex:0];
    [enc setBuffer:mb->mg_r offset:0u atIndex:1];
    [enc setBuffer:x_buf offset:x_off atIndex:2];
    [enc setBuffer:mb->cg_st offset:0u atIndex:3];
    [enc setBuffer:mb->part offset:0u atIndex:4];
    [enc setBytes:&mp length:sizeof mp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(dtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    enc_cg_reduce(enc, c, pl, mb, 4u, tol, 0); // sets b_norm & ind_buf

    if (warm_start) {
        [enc setComputePipelineState:c->pso[K_CG_SPMV_DQ]];
        [enc setBuffer:mb->coeff offset:0u atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:mb->q_vec offset:0u atIndex:2];
        [enc setBuffer:mb->part offset:0u atIndex:3];
        [enc setBytes:&mp length:sizeof mp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_CG_WARM_SUB]];
        [enc setBuffer:mb->mg_r offset:0u atIndex:0];
        [enc setBuffer:mb->q_vec offset:0u atIndex:1];
        [enc setBuffer:mb->part offset:0u atIndex:2];
        [enc setBytes:&n0 length:sizeof n0 atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        enc_cg_reduce(enc, c, pl, mb, 5u, tol, 1);
    }

    // 3. Initial preconditioner z = M^{-1} r, d = z, rz = r^T z
    enc_mg_vcycle_ind(enc, c, pl, mb, 0u);

    mp.flags = 0u;
    [enc setComputePipelineState:c->pso[K_CG_XPAY]];
    [enc setBuffer:mb->d_vec offset:0u atIndex:0];
    [enc setBuffer:mb->mg_z offset:0u atIndex:1];
    [enc setBuffer:mb->cg_st offset:0u atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_VEC_DOT_P1]];
    [enc setBuffer:mb->mg_r offset:0u atIndex:0];
    [enc setBuffer:mb->mg_z offset:0u atIndex:1];
    [enc setBuffer:mb->part offset:0u atIndex:2];
    [enc setBytes:&n0 length:sizeof n0 atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    enc_cg_reduce(enc, c, pl, mb, 0u, tol, 1);

    // 4. Indirect-exit PCG iterations (hardware zero-TG no-op once converged!)
    for (uint32_t it = 0u; it < max_iters; it++) {
        // q = A*d, dq = d^T q
        [enc setComputePipelineState:c->pso[K_CG_SPMV_DQ]];
        [enc setBuffer:mb->coeff offset:0u atIndex:0];
        [enc setBuffer:mb->d_vec offset:0u atIndex:1];
        [enc setBuffer:mb->q_vec offset:0u atIndex:2];
        [enc setBuffer:mb->part offset:0u atIndex:3];
        [enc setBytes:&mp length:sizeof mp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        enc_cg_reduce(enc, c, pl, mb, 1u, tol, 1);

        // x += alpha*d, r -= alpha*q, rr = r^T r
        [enc setComputePipelineState:c->pso[K_CG_UPD_XR_RR]];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:mb->mg_r offset:0u atIndex:1];
        [enc setBuffer:mb->d_vec offset:0u atIndex:2];
        [enc setBuffer:mb->q_vec offset:0u atIndex:3];
        [enc setBuffer:mb->cg_st offset:0u atIndex:4];
        [enc setBuffer:mb->part offset:0u atIndex:5];
        [enc setBytes:&n0 length:sizeof n0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        enc_cg_reduce(enc, c, pl, mb, 2u, tol, 1);

        if (it + 1u < max_iters) {
            enc_mg_vcycle_ind(enc, c, pl, mb, 0u);

            [enc setComputePipelineState:c->pso[K_VEC_DOT_P1]];
            [enc setBuffer:mb->mg_r offset:0u atIndex:0];
            [enc setBuffer:mb->mg_z offset:0u atIndex:1];
            [enc setBuffer:mb->part offset:0u atIndex:2];
            [enc setBytes:&n0 length:sizeof n0 atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
            enc_cg_reduce(enc, c, pl, mb, 3u, tol, 1);

            mp.flags = 1u;
            [enc setComputePipelineState:c->pso[K_CG_XPAY]];
            [enc setBuffer:mb->d_vec offset:0u atIndex:0];
            [enc setBuffer:mb->mg_z offset:0u atIndex:1];
            [enc setBuffer:mb->cg_st offset:0u atIndex:2];
            [enc setBytes:&mp length:sizeof mp atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:mb->ind
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        }
    }

    // 5. Unscale x *= b_max
    mp.off_a = 0u;
    [enc setComputePipelineState:c->pso[K_CG_UNSCALE]];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:mb->cg_st offset:0u atIndex:1];
    [enc setBuffer:mb->st_buf offset:0u atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(dtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Pillar 1: 3D TPFA Darcy (GPU / Encode / HETERO)
// ---------------------------------------------------------------------------

typedef struct darcy_sc_b {
    mg_gpu_bufs mg;
    id<MTLBuffer> dummy, kmax_u, has_w;
} darcy_sc_b;

static int darcy_prep_scratch(BmPorousScratch *sc, id<MTLDevice> dev,
                              const gpu_mg_plan *pl, darcy_sc_b *out)
{
    const uint64_t n0 = pl->lv[0].n;
    const uint64_t tc = pl->tot_cells;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, sizeof(porous_cg_state)) ||
        !scratch_add(&tot, tc * 16ull) || !scratch_add(&tot, tc * 4ull) ||
        !scratch_add(&tot, tc * 4ull) || !scratch_add(&tot, tc * 4ull) ||
        !scratch_add(&tot, n0 * 4ull) || !scratch_add(&tot, n0 * 4ull) ||
        !scratch_add(&tot, n0 * 4ull) ||
        !scratch_add(&tot, POROUS_DOT_MAX_TGS * 8ull) ||
        !scratch_add(&tot, POROUS_IND_SLOTS * 12ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull)) {
        return 0;
    }
    out->mg.st_buf = ensure_sh(sc, dev, PSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, PSC_S_DUMMY, 64ull);
    out->mg.cg_st = ensure_sh(sc, dev, PSC_S_CGST, sizeof(porous_cg_state));
    out->mg.coeff = ensure_priv(sc, dev, PSC_P_0, tc * 16ull);
    out->mg.dbc = ensure_priv(sc, dev, PSC_P_1, tc * 4ull);
    out->mg.mg_r = ensure_priv(sc, dev, PSC_P_2, tc * 4ull);
    out->mg.mg_z = ensure_priv(sc, dev, PSC_P_3, tc * 4ull);
    out->mg.b_rhs = ensure_priv(sc, dev, PSC_P_4, n0 * 4ull);
    out->mg.d_vec = ensure_priv(sc, dev, PSC_P_5, n0 * 4ull);
    out->mg.q_vec = ensure_priv(sc, dev, PSC_P_6, n0 * 4ull);
    out->mg.part = ensure_priv(sc, dev, PSC_P_7, POROUS_DOT_MAX_TGS * 8ull);
    out->mg.ind = ensure_priv(sc, dev, PSC_P_8, POROUS_IND_SLOTS * 12ull);
    out->mg.bmax_u = ensure_priv(sc, dev, PSC_P_9, 64ull);
    out->kmax_u = ensure_priv(sc, dev, PSC_P_10, 64ull);
    out->has_w = ensure_priv(sc, dev, PSC_P_11, 64ull);
    return out->mg.st_buf && out->dummy && out->mg.cg_st && out->mg.coeff &&
           out->mg.dbc && out->mg.mg_r && out->mg.mg_z && out->mg.b_rhs &&
           out->mg.d_vec && out->mg.q_vec && out->mg.part && out->mg.ind &&
           out->mg.bmax_u && out->kmax_u && out->has_w;
}

static void darcy_encode_core(id<MTLComputeCommandEncoder> enc,
                              porous_gpu_cache *c, const darcy_sc_b *sb,
                              const gpu_mg_plan *pl,
                              const bm_porous_darcy3d_desc *d, uint32_t b_lo,
                              uint32_t b_hi, id<MTLBuffer> perm_b,
                              size_t perm_o, id<MTLBuffer> rhs_b, size_t rhs_o,
                              id<MTLBuffer> wi_b, size_t wi_o,
                              id<MTLBuffer> wb_b, size_t wb_o,
                              id<MTLBuffer> p_b, size_t p_o, id<MTLBuffer> ux_b,
                              size_t ux_o, id<MTLBuffer> uy_b, size_t uy_o,
                              id<MTLBuffer> uz_b, size_t uz_o,
                              id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t n0 = pl->lv[0].n;
    const uint32_t full_tgs = div_up_u32(n0, POROUS_TG);
    const uint32_t val_tgs =
        full_tgs > POROUS_VAL_MAX_TGS ? POROUS_VAL_MAX_TGS : full_tgs;
    const uint32_t mask = (ux_b ? 1u : 0u) | (uy_b ? 2u : 0u) | (uz_b ? 4u : 0u);
    const uint32_t nfx = d->nz * d->ny * (d->nx + 1u);
    const uint32_t nfy = d->nz * (d->ny + 1u) * d->nx;
    const uint32_t nfz = (d->nz + 1u) * d->ny * d->nx;
    uint32_t nf_max = nfx > nfy ? nfx : nfy;
    if (nfz > nf_max) nf_max = nfz;

    porous_darcy_p dp;
    memset(&dp, 0, sizeof dp);
    dp.nx = d->nx; dp.ny = d->ny; dp.nz = d->nz; dp.batch = d->batch;
    dp.bc = (uint32_t)d->bc;
    dp.has_well = (wi_b != nil) ? 1u : 0u;
    dp.mask = mask;
    dp.mu = d->mu; dp.dx = d->dx; dp.dy = d->dy; dp.dz = d->dz;
    dp.p_left = d->p_left; dp.p_right = d->p_right;
    dp.h_max = fmaxf(d->dx, fmaxf(d->dy, d->dz));

    enc_zero_u32(enc, c, sb->mg.st_buf, 0u, 4u);

    // Validate all batches first so NONFINITE in a later batch beats RANGE in an earlier batch.
    for (uint32_t b = b_lo; b < b_hi; b++) {
        dp.b_idx = b;
        enc_zero_u32(enc, c, sb->kmax_u, 0u, 4u);
        enc_zero_u32(enc, c, sb->has_w, 0u, 4u);
        [enc setComputePipelineState:c->pso[K_DARCY_VAL_KMAX]];
        [enc setBuffer:perm_b offset:perm_o atIndex:0];
        [enc setBuffer:rhs_b offset:rhs_o atIndex:1];
        [enc setBuffer:(wi_b ? wi_b : sb->dummy) offset:(wi_b ? wi_o : 0u) atIndex:2];
        [enc setBuffer:(wb_b ? wb_b : sb->dummy) offset:(wb_b ? wb_o : 0u) atIndex:3];
        [enc setBuffer:sb->mg.st_buf offset:0u atIndex:4];
        [enc setBuffer:sb->kmax_u offset:0u atIndex:5];
        [enc setBuffer:sb->has_w offset:0u atIndex:6];
        [enc setBytes:&dp length:sizeof dp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    }

    for (uint32_t b = b_lo; b < b_hi; b++) {
        dp.b_idx = b;
        if (b_hi - b_lo > 1u) {
            enc_zero_u32(enc, c, sb->kmax_u, 0u, 4u);
            enc_zero_u32(enc, c, sb->has_w, 0u, 4u);
            [enc setComputePipelineState:c->pso[K_DARCY_VAL_KMAX]];
            [enc setBuffer:perm_b offset:perm_o atIndex:0];
            [enc setBuffer:rhs_b offset:rhs_o atIndex:1];
            [enc setBuffer:(wi_b ? wi_b : sb->dummy) offset:(wi_b ? wi_o : 0u) atIndex:2];
            [enc setBuffer:(wb_b ? wb_b : sb->dummy) offset:(wb_b ? wb_o : 0u) atIndex:3];
            [enc setBuffer:sb->mg.st_buf offset:0u atIndex:4];
            [enc setBuffer:sb->kmax_u offset:0u atIndex:5];
            [enc setBuffer:sb->has_w offset:0u atIndex:6];
            [enc setBytes:&dp length:sizeof dp atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        }
        [enc setComputePipelineState:c->pso[K_DARCY_ASM]];
        [enc setBuffer:perm_b offset:perm_o atIndex:0];
        [enc setBuffer:rhs_b offset:rhs_o atIndex:1];
        [enc setBuffer:(wi_b ? wi_b : sb->dummy) offset:(wi_b ? wi_o : 0u) atIndex:2];
        [enc setBuffer:(wb_b ? wb_b : sb->dummy) offset:(wb_b ? wb_o : 0u) atIndex:3];
        [enc setBuffer:sb->mg.coeff offset:0u atIndex:4];
        [enc setBuffer:sb->mg.dbc offset:0u atIndex:5];
        [enc setBuffer:sb->mg.b_rhs offset:0u atIndex:6];
        [enc setBuffer:sb->mg.st_buf offset:0u atIndex:7];
        [enc setBuffer:sb->kmax_u offset:0u atIndex:8];
        [enc setBuffer:sb->has_w offset:0u atIndex:9];
        [enc setBytes:&dp length:sizeof dp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        enc_mg_coarsen_gpu(enc, c, pl, &sb->mg);
        enc_mg_pcg_gpu(enc, c, pl, &sb->mg, p_b, p_o + (size_t)b * n0 * 4u, 0,
                       d->max_iters, d->tol);

        if (mask != 0u) {
            [enc setComputePipelineState:c->pso[K_DARCY_FLUXES]];
            [enc setBuffer:perm_b offset:perm_o atIndex:0];
            [enc setBuffer:p_b offset:p_o atIndex:1];
            [enc setBuffer:(ux_b ? ux_b : sb->dummy) offset:(ux_b ? ux_o : 0u) atIndex:2];
            [enc setBuffer:(uy_b ? uy_b : sb->dummy) offset:(uy_b ? uy_o : 0u) atIndex:3];
            [enc setBuffer:(uz_b ? uz_b : sb->dummy) offset:(uz_b ? uz_o : 0u) atIndex:4];
            [enc setBuffer:sb->mg.st_buf offset:0u atIndex:5];
            [enc setBytes:&dp length:sizeof dp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nf_max, POROUS_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        }
    }

    if (sum_b != nil) {
        porous_sum_p sp = {(b_hi - b_lo) * n0, 0u, 0u, 0u};
        enc_summary(enc, c, sb->dummy, p_b, p_o + (size_t)b_lo * n0 * 4u, nil,
                    0u, sb->mg.st_buf, sum_b, sum_o, sp);
    }
}

static bm_status darcy_check_bufs(id<MTLDevice> dev,
                                  const bm_porous_darcy3d_desc *d,
                                  id<MTLBuffer> perm_b, size_t perm_o,
                                  id<MTLBuffer> rhs_b, size_t rhs_o,
                                  id<MTLBuffer> wi_b, size_t wi_o,
                                  id<MTLBuffer> wb_b, size_t wb_o,
                                  id<MTLBuffer> p_b, size_t p_o,
                                  id<MTLBuffer> ux_b, size_t ux_o,
                                  id<MTLBuffer> uy_b, size_t uy_o,
                                  id<MTLBuffer> uz_b, size_t uz_o,
                                  id<MTLBuffer> sum_b, size_t sum_o)
{
    if ((wi_b == nil) != (wb_b == nil)) return BM_ERR_ARG;
    if (d->bc == BM_POROUS_DARCY_NEUMANN_WELLS && wi_b == nil) {
        return BM_ERR_ARG;
    }
    const uint64_t nb = (uint64_t)d->batch * d->nx * d->ny * d->nz * 4ull;
    const uint64_t nfx =
        (uint64_t)d->batch * d->nz * d->ny * (d->nx + 1u) * 4ull;
    const uint64_t nfy =
        (uint64_t)d->batch * d->nz * (d->ny + 1u) * d->nx * 4ull;
    const uint64_t nfz =
        (uint64_t)d->batch * (d->nz + 1u) * d->ny * d->nx * 4ull;
    if (!check_range(perm_b, dev, perm_o, nb) ||
        !check_range(rhs_b, dev, rhs_o, nb) ||
        !check_range(p_b, dev, p_o, nb) ||
        (wi_b && !check_range(wi_b, dev, wi_o, nb)) ||
        (wb_b && !check_range(wb_b, dev, wb_o, nb)) ||
        (ux_b && !check_range(ux_b, dev, ux_o, nfx)) ||
        (uy_b && !check_range(uy_b, dev, uy_o, nfy)) ||
        (uz_b && !check_range(uz_b, dev, uz_o, nfz)) ||
        (sum_b &&
         !check_range(sum_b, dev, sum_o, BM_POROUS_SUMMARY_FLOATS * 4ull))) {
        return BM_ERR_ARG;
    }
    const porous_mtl_range outs[5] = {
        {p_b, p_o, nb},
        {ux_b, ux_o, ux_b ? nfx : 0ull},
        {uy_b, uy_o, uy_b ? nfy : 0ull},
        {uz_b, uz_o, uz_b ? nfz : 0ull},
        {sum_b, sum_o, sum_b ? BM_POROUS_SUMMARY_FLOATS * 4ull : 0ull}};
    const porous_mtl_range ins[4] = {{perm_b, perm_o, nb},
                                     {rhs_b, rhs_o, nb},
                                     {wi_b, wi_o, wi_b ? nb : 0ull},
                                     {wb_b, wb_o, wb_b ? nb : 0ull}};
    if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gpu_porous_darcy3d_f32_encode(
    bm_gpu_porous *ctx, void *cb_v, const bm_porous_darcy3d_desc *desc,
    void *perm_buf, size_t perm_off, void *rhs_buf, size_t rhs_off,
    void *well_idx_buf, size_t well_idx_off, void *well_bhp_buf,
    size_t well_bhp_off, void *p_out_buf, size_t p_out_off, void *ux_out_buf,
    size_t ux_out_off, void *uy_out_buf, size_t uy_out_off, void *uz_out_buf,
    size_t uz_out_off, void *summary_buf, size_t summary_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_darcy3d_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> perm_b = (__bridge id<MTLBuffer>)perm_buf;
        id<MTLBuffer> rhs_b = (__bridge id<MTLBuffer>)rhs_buf;
        id<MTLBuffer> wi_b = (__bridge id<MTLBuffer>)well_idx_buf;
        id<MTLBuffer> wb_b = (__bridge id<MTLBuffer>)well_bhp_buf;
        id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)p_out_buf;
        id<MTLBuffer> ux_b = (__bridge id<MTLBuffer>)ux_out_buf;
        id<MTLBuffer> uy_b = (__bridge id<MTLBuffer>)uy_out_buf;
        id<MTLBuffer> uz_b = (__bridge id<MTLBuffer>)uz_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        st = darcy_check_bufs(ctx->dev, desc, perm_b, perm_off, rhs_b, rhs_off,
                              wi_b, well_idx_off, wb_b, well_bhp_off, p_b,
                              p_out_off, ux_b, ux_out_off, uy_b, uy_out_off,
                              uz_b, uz_out_off, sum_b, summary_off);
        if (st != BM_OK) return st;

        // Pre-encoder scratch reservation (atomic on failure!).
        gpu_mg_plan pl;
        gpu_mg_plan_build(&pl, desc->nx, desc->ny, desc->nz);
        BmPorousScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        darcy_sc_b sb;
        if (!darcy_prep_scratch(sc, ctx->dev, &pl, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        darcy_encode_core(enc, lazy_cache_get(ctx), &sb, &pl, desc, 0u, desc->batch,
                          perm_b, perm_off, rhs_b, rhs_off, wi_b, well_idx_off,
                          wb_b, well_bhp_off, p_b, p_out_off, ux_b, ux_out_off,
                          uy_b, uy_out_off, uz_b, uz_out_off, sum_b,
                          summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_porous_darcy3d_f32(
    bm_gpu_porous *ctx, const bm_porous_darcy3d_desc *desc, void *perm_buf,
    void *rhs_buf, void *well_idx_buf, void *well_bhp_buf, void *p_out_buf,
    void *ux_out_buf, void *uy_out_buf, void *uz_out_buf,
    const bm_porous_params *params, bm_porous_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_darcy3d_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> perm_b = (__bridge id<MTLBuffer>)perm_buf;
        id<MTLBuffer> rhs_b = (__bridge id<MTLBuffer>)rhs_buf;
        id<MTLBuffer> wi_b = (__bridge id<MTLBuffer>)well_idx_buf;
        id<MTLBuffer> wb_b = (__bridge id<MTLBuffer>)well_bhp_buf;
        id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)p_out_buf;
        id<MTLBuffer> ux_b = (__bridge id<MTLBuffer>)ux_out_buf;
        id<MTLBuffer> uy_b = (__bridge id<MTLBuffer>)uy_out_buf;
        id<MTLBuffer> uz_b = (__bridge id<MTLBuffer>)uz_out_buf;

        // Validate ALL buffers (including active optionals) BEFORE mode dispatch!
        st = darcy_check_bufs(ctx->dev, desc, perm_b, 0u, rhs_b, 0u, wi_b, 0u,
                              wb_b, 0u, p_b, 0u, ux_b, 0u, uy_b, 0u, uz_b, 0u,
                              nil, 0u);
        if (st != BM_OK) return st;

        const int any_priv = is_private_buf(perm_b) || is_private_buf(rhs_b) ||
                             is_private_buf(p_b) || is_private_buf(wi_b) ||
                             is_private_buf(wb_b) || is_private_buf(ux_b) ||
                             is_private_buf(uy_b) || is_private_buf(uz_b);
        const uint64_t ncell = (uint64_t)desc->nx * desc->ny * desc->nz;
        const uint64_t tot_cells = ncell * desc->batch;
        bm_porous_mode eff = ctx->mode;
        if (eff == BM_POROUS_AUTO) {
            eff = (!any_priv && tot_cells < 16384ull) ? BM_POROUS_CPU
                                                      : BM_POROUS_GPU;
        }
        if ((eff == BM_POROUS_CPU || eff == BM_POROUS_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_POROUS_CPU) {
            return bm_cpu_porous_darcy3d_f32(
                desc, (const float *)perm_b.contents,
                (const float *)rhs_b.contents,
                wi_b ? (const float *)wi_b.contents : NULL,
                wb_b ? (const float *)wb_b.contents : NULL,
                (float *)p_b.contents, ux_b ? (float *)ux_b.contents : NULL,
                uy_b ? (float *)uy_b.contents : NULL,
                uz_b ? (float *)uz_b.contents : NULL, params, info);
        }

        uint64_t step = align128_step(ncell * 4ull);
        if (ux_b != nil) {
            const uint64_t sx = align128_step(
                (uint64_t)desc->nz * desc->ny * (desc->nx + 1u) * 4ull);
            step = (step / gcd_u64(step, sx)) * sx;
        }
        if (uy_b != nil) {
            const uint64_t sy = align128_step(
                (uint64_t)desc->nz * (desc->ny + 1u) * desc->nx * 4ull);
            step = (step / gcd_u64(step, sy)) * sy;
        }
        if (uz_b != nil) {
            const uint64_t sz = align128_step(
                (uint64_t)(desc->nz + 1u) * desc->ny * desc->nx * 4ull);
            step = (step / gcd_u64(step, sz)) * sz;
        }
        uint32_t gpu_b = desc->batch;
        int want_ts = (info != NULL);
        int path = 2; // GPU-alone
        const uint64_t key =
            mix_key(desc->batch, desc->nz, desc->ny, desc->nx ^ (desc->bc << 16));
        const double work = (double)tot_cells;

        if (eff == BM_POROUS_HETERO && desc->batch > step) {
            double frac = 0.85;
            pthread_mutex_lock(&ctx->cal_lock);
            path = hetero_select_locked(ctx, POROUS_OP_DARCY, key, &frac,
                                        &want_ts);
            pthread_mutex_unlock(&ctx->cal_lock);
            if (info != NULL) want_ts = 1;
            if (path == 1) {
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_porous_darcy3d_f32(
                    desc, (const float *)perm_b.contents,
                    (const float *)rhs_b.contents,
                    wi_b ? (const float *)wi_b.contents : NULL,
                    wb_b ? (const float *)wb_b.contents : NULL,
                    (float *)p_b.contents, ux_b ? (float *)ux_b.contents : NULL,
                    uy_b ? (float *)uy_b.contents : NULL,
                    uz_b ? (float *)uz_b.contents : NULL, params, info);
                const uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->cal_lock);
                    hetero_record_cpu_locked(ctx, POROUS_OP_DARCY, key, work,
                                             t1 - t0);
                    pthread_mutex_unlock(&ctx->cal_lock);
                }
                return st;
            }
            if (path == 0) {
                gpu_b = (uint32_t)choose_gpu_items(desc->batch, frac, step);
                if (gpu_b == 0u || gpu_b >= desc->batch) {
                    gpu_b = desc->batch;
                    path = 2;
                }
            }
        }

        gpu_mg_plan pl;
        gpu_mg_plan_build(&pl, desc->nx, desc->ny, desc->nz);
        pthread_mutex_lock(&ctx->sync_lock);
        darcy_sc_b sb;
        if (!darcy_prep_scratch(ctx->sync_sc, ctx->dev, &pl, &sb)) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        bm_porous_darcy3d_desc d1 = *desc;
        const int chunk_sync = (gpu_b == 1u && desc->batch == 1u &&
                                desc->max_iters > 16u);
        if (chunk_sync) d1.max_iters = 16u;
        darcy_encode_core(enc, lazy_cache_get(ctx), &sb, &pl, &d1, 0u, gpu_b, perm_b,
                          0u, rhs_b, 0u, wi_b, 0u, wb_b, 0u, p_b, 0u, ux_b, 0u,
                          uy_b, 0u, uz_b, 0u, nil, 0u);
        [enc endEncoding];

        const uint64_t tw0 = bm_cpu_now_ns();
        double gpu_ns = 0.0;
        bm_status cpu_st = BM_OK;
        uint64_t cpu_ns = 0ull;
        bm_porous_info cpu_info;
        memset(&cpu_info, 0, sizeof cpu_info);

        if (gpu_b < desc->batch) {
            uint64_t sig = 0ull;
            if (!want_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t tc0 = bm_cpu_now_ns();
            const uint32_t nt =
                resolve_threads(params, (uint64_t)(desc->batch - gpu_b) * ncell);
            cpu_st = bm_porous_cpu_darcy3d_range(
                desc, (const float *)perm_b.contents,
                (const float *)rhs_b.contents,
                wi_b ? (const float *)wi_b.contents : NULL,
                wb_b ? (const float *)wb_b.contents : NULL,
                (float *)p_b.contents, ux_b ? (float *)ux_b.contents : NULL,
                uy_b ? (float *)uy_b.contents : NULL,
                uz_b ? (float *)uz_b.contents : NULL, gpu_b, desc->batch, nt,
                info ? &cpu_info : NULL);
            cpu_ns = bm_cpu_now_ns() - tc0;
            if (want_ts) {
                [cb waitUntilCompleted];
                st = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                                  : BM_ERR_GPU;
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            } else {
                st = wait_event_spin(ctx, sig);
                if (st != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
        } else {
            st = commit_and_wait_locked(ctx, cb, want_ts, &gpu_ns);
            if (chunk_sync && st == BM_OK &&
                *(const uint32_t *)sb.mg.st_buf.contents == 0u &&
                ((const porous_cg_state *)sb.mg.cg_st.contents)->converged == 0u) {
                const uint32_t it_prev =
                    ((const porous_cg_state *)sb.mg.cg_st.contents)->iters_used;
                id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 =
                    cb2 ? [cb2 computeCommandEncoder] : nil;
                if (enc2 == nil) {
                    st = BM_ERR_METAL;
                } else {
                    enc_mg_pcg_gpu(enc2, lazy_cache_get(ctx), &pl, &sb.mg, p_b, 0u, 1,
                                   desc->max_iters - 16u, desc->tol);
                    const uint32_t mask = (ux_b ? 1u : 0u) | (uy_b ? 2u : 0u) |
                                          (uz_b ? 4u : 0u);
                    if (mask != 0u) {
                        const uint32_t nfx =
                            desc->nz * desc->ny * (desc->nx + 1u);
                        const uint32_t nfy =
                            desc->nz * (desc->ny + 1u) * desc->nx;
                        const uint32_t nfz =
                            (desc->nz + 1u) * desc->ny * desc->nx;
                        uint32_t nf_max = nfx > nfy ? nfx : nfy;
                        if (nfz > nf_max) nf_max = nfz;
                        porous_darcy_p dp;
                        memset(&dp, 0, sizeof dp);
                        dp.nx = desc->nx; dp.ny = desc->ny; dp.nz = desc->nz;
                        dp.batch = 1u; dp.b_idx = 0u; dp.bc = (uint32_t)desc->bc;
                        dp.mask = mask; dp.mu = desc->mu;
                        dp.dx = desc->dx; dp.dy = desc->dy; dp.dz = desc->dz;
                        dp.p_left = desc->p_left; dp.p_right = desc->p_right;
                        [enc2 setComputePipelineState:lazy_cache_get(ctx)->pso[K_DARCY_FLUXES]];
                        [enc2 setBuffer:perm_b offset:0u atIndex:0];
                        [enc2 setBuffer:p_b offset:0u atIndex:1];
                        [enc2 setBuffer:(ux_b ? ux_b : sb.dummy) offset:0u atIndex:2];
                        [enc2 setBuffer:(uy_b ? uy_b : sb.dummy) offset:0u atIndex:3];
                        [enc2 setBuffer:(uz_b ? uz_b : sb.dummy) offset:0u atIndex:4];
                        [enc2 setBuffer:sb.mg.st_buf offset:0u atIndex:5];
                        [enc2 setBytes:&dp length:sizeof dp atIndex:6];
                        [enc2 dispatchThreadgroups:MTLSizeMake(div_up_u32(nf_max, POROUS_TG), 1u, 1u)
                             threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
                    }
                    [enc2 endEncoding];
                    double gpu_ns2 = 0.0;
                    st = commit_and_wait_locked(ctx, cb2, want_ts, &gpu_ns2);
                    gpu_ns += gpu_ns2;
                    ((porous_cg_state *)sb.mg.cg_st.contents)->iters_used +=
                        it_prev;
                }
            }
        }
        const uint64_t tw1 = bm_cpu_now_ns();

        const uint32_t gflags =
            st == BM_OK ? *(const uint32_t *)sb.mg.st_buf.contents : 0u;
        const porous_cg_state cgs =
            *(const porous_cg_state *)sb.mg.cg_st.contents;
        pthread_mutex_unlock(&ctx->sync_lock);

        st = merge_err(st, merge_err(flags_status(gflags), cpu_st));
        if (st != BM_OK) return st;

        if (eff == BM_POROUS_HETERO && desc->batch > step) {
            pthread_mutex_lock(&ctx->cal_lock);
            if (path == 2) {
                hetero_record_gpu_locked(ctx, POROUS_OP_DARCY, key, work,
                                         tw1 - tw0);
            } else {
                hetero_record_split_locked(
                    ctx, POROUS_OP_DARCY, key, work,
                    (double)gpu_b / (double)desc->batch, (uint64_t)gpu_ns,
                    cpu_ns, tw1 - tw0, want_ts);
            }
            pthread_mutex_unlock(&ctx->cal_lock);
        }

        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_b;
            info->cpu_items = desc->batch - gpu_b;
            info->gpu_ns = gpu_ns;
            info->iters_used =
                cgs.iters_used > cpu_info.iters_used ? cgs.iters_used
                                                     : cpu_info.iters_used;
            const double grel =
                cgs.b_norm > 0.0f ? ((double)cgs.r_norm / (double)cgs.b_norm)
                                  : 0.0;
            info->rel_residual =
                grel > cpu_info.rel_residual ? grel : cpu_info.rel_residual;
            if (!any_priv) {
                bm_porous_darcy3d_host_diag(
                    desc, (const float *)perm_b.contents,
                    (const float *)rhs_b.contents,
                    wi_b ? (const float *)wi_b.contents : NULL,
                    wb_b ? (const float *)wb_b.contents : NULL,
                    (const float *)p_b.contents, 0u, desc->batch,
                    &info->max_div_err, &info->eff_perm_x);
                host_vec_stats((const float *)p_b.contents, (size_t)tot_cells,
                               &info->output_rms, &info->output_peak);
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: Two-Phase Oil-Water IMPES (GPU / Encode)
// ---------------------------------------------------------------------------

typedef struct impes_sc_b {
    mg_gpu_bufs mg;
    id<MTLBuffer> dummy, kmax_u, mob4, pcke, ut, sw_ping;
} impes_sc_b;

static int impes_prep_scratch(BmPorousScratch *sc, id<MTLDevice> dev,
                              const gpu_mg_plan *pl, impes_sc_b *out)
{
    const uint64_t n0 = pl->lv[0].n, tc = pl->tot_cells;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, sizeof(porous_cg_state)) ||
        !scratch_add(&tot, tc * 16ull) || !scratch_add(&tot, tc * 4ull) ||
        !scratch_add(&tot, tc * 4ull) || !scratch_add(&tot, tc * 4ull) ||
        !scratch_add(&tot, n0 * 4ull) || !scratch_add(&tot, n0 * 4ull) ||
        !scratch_add(&tot, n0 * 4ull) ||
        !scratch_add(&tot, POROUS_DOT_MAX_TGS * 8ull) ||
        !scratch_add(&tot, POROUS_IND_SLOTS * 12ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, n0 * 16ull) || !scratch_add(&tot, n0 * 8ull) ||
        !scratch_add(&tot, n0 * 16ull) || !scratch_add(&tot, n0 * 4ull)) {
        return 0;
    }
    out->mg.st_buf = ensure_sh(sc, dev, PSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, PSC_S_DUMMY, 64ull);
    out->mg.cg_st = ensure_sh(sc, dev, PSC_S_CGST, sizeof(porous_cg_state));
    out->mg.coeff = ensure_priv(sc, dev, PSC_P_0, tc * 16ull);
    out->mg.dbc = ensure_priv(sc, dev, PSC_P_1, tc * 4ull);
    out->mg.mg_r = ensure_priv(sc, dev, PSC_P_2, tc * 4ull);
    out->mg.mg_z = ensure_priv(sc, dev, PSC_P_3, tc * 4ull);
    out->mg.b_rhs = ensure_priv(sc, dev, PSC_P_4, n0 * 4ull);
    out->mg.d_vec = ensure_priv(sc, dev, PSC_P_5, n0 * 4ull);
    out->mg.q_vec = ensure_priv(sc, dev, PSC_P_6, n0 * 4ull);
    out->mg.part = ensure_priv(sc, dev, PSC_P_7, POROUS_DOT_MAX_TGS * 8ull);
    out->mg.ind = ensure_priv(sc, dev, PSC_P_8, POROUS_IND_SLOTS * 12ull);
    out->mg.bmax_u = ensure_priv(sc, dev, PSC_P_9, 64ull);
    out->kmax_u = ensure_priv(sc, dev, PSC_P_10, 64ull);
    out->mob4 = ensure_priv(sc, dev, PSC_P_11, n0 * 16ull);
    out->pcke = ensure_priv(sc, dev, PSC_P_12, n0 * 8ull);
    out->ut = ensure_priv(sc, dev, PSC_P_13, n0 * 16ull);
    out->sw_ping = ensure_priv(sc, dev, PSC_P_14, n0 * 4ull);
    return out->mg.st_buf && out->dummy && out->mg.cg_st && out->mg.coeff &&
           out->mg.dbc && out->mg.mg_r && out->mg.mg_z && out->mg.b_rhs &&
           out->mg.d_vec && out->mg.q_vec && out->mg.part && out->mg.ind &&
           out->mg.bmax_u && out->kmax_u && out->mob4 && out->pcke && out->ut &&
           out->sw_ping;
}

static void impes_encode_core(id<MTLComputeCommandEncoder> enc,
                              porous_gpu_cache *c, const impes_sc_b *sb,
                              const gpu_mg_plan *pl,
                              const bm_porous_impes_desc *d,
                              id<MTLBuffer> perm_b, size_t perm_o,
                              id<MTLBuffer> phi_b, size_t phi_o,
                              id<MTLBuffer> swi_b, size_t swi_o,
                              id<MTLBuffer> q_b, size_t q_o, id<MTLBuffer> p_b,
                              size_t p_o, id<MTLBuffer> swo_b, size_t swo_o,
                              id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t n0 = pl->lv[0].n;
    const uint32_t full_tgs = div_up_u32(n0, POROUS_TG);
    const uint32_t val_tgs =
        full_tgs > POROUS_VAL_MAX_TGS ? POROUS_VAL_MAX_TGS : full_tgs;

    porous_impes_p ip;
    memset(&ip, 0, sizeof ip);
    ip.nx = d->nx; ip.ny = d->ny; ip.nz = d->nz;
    ip.bc = (uint32_t)d->bc;
    ip.has_q = q_b != nil ? 1u : 0u;
    ip.dt_sub = d->dt / (float)d->n_substeps;
    ip.dx = d->dx; ip.dy = d->dy; ip.dz = d->dz;
    ip.mu_w = d->mu_w; ip.mu_o = d->mu_o;
    ip.swr = d->swr; ip.sor = d->sor;
    ip.krw_max = d->krw_max; ip.kro_max = d->kro_max;
    ip.nw = d->nw; ip.no = d->no;
    ip.pc_entry = d->pc_entry; ip.nc = d->nc;
    ip.u_inj = d->u_inj; ip.p_out = d->p_out;
    ip.h_max = fmaxf(d->dx, fmaxf(d->dy, d->dz));

    enc_zero_u32(enc, c, sb->mg.st_buf, 0u, 4u);

    // Choose initial sw buffer so final substep lands directly in swo_b!
    const uint64_t tot_subs = (uint64_t)d->n_steps * d->n_substeps;
    id<MTLBuffer> sw_cur = (tot_subs & 1ull) ? sb->sw_ping : swo_b;
    size_t sw_cur_o = (tot_subs & 1ull) ? 0u : swo_o;
    id<MTLBuffer> sw_nxt = (tot_subs & 1ull) ? swo_b : sb->sw_ping;
    size_t sw_nxt_o = (tot_subs & 1ull) ? swo_o : 0u;

    [enc setComputePipelineState:c->pso[K_IMPES_INIT]];
    [enc setBuffer:perm_b offset:perm_o atIndex:0];
    [enc setBuffer:phi_b offset:phi_o atIndex:1];
    [enc setBuffer:swi_b offset:swi_o atIndex:2];
    [enc setBuffer:(q_b ? q_b : sb->dummy) offset:(q_b ? q_o : 0u) atIndex:3];
    [enc setBuffer:p_b offset:p_o atIndex:4];
    [enc setBuffer:sw_cur offset:sw_cur_o atIndex:5];
    [enc setBuffer:sb->mg.st_buf offset:0u atIndex:6];
    [enc setBytes:&ip length:sizeof ip atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        enc_zero_u32(enc, c, sb->kmax_u, 0u, 4u);
        ip.is_sub0 = 1u;
        [enc setComputePipelineState:c->pso[K_IMPES_MOB]];
        [enc setBuffer:perm_b offset:perm_o atIndex:0];
        [enc setBuffer:sw_cur offset:sw_cur_o atIndex:1];
        [enc setBuffer:sb->mob4 offset:0u atIndex:2];
        [enc setBuffer:sb->pcke offset:0u atIndex:3];
        [enc setBuffer:sb->kmax_u offset:0u atIndex:4];
        [enc setBuffer:sb->mg.st_buf offset:0u atIndex:5];
        [enc setBytes:&ip length:sizeof ip atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_IMPES_ASM]];
        [enc setBuffer:perm_b offset:perm_o atIndex:0];
        [enc setBuffer:(q_b ? q_b : sb->dummy) offset:(q_b ? q_o : 0u) atIndex:1];
        [enc setBuffer:sb->mob4 offset:0u atIndex:2];
        [enc setBuffer:sb->pcke offset:0u atIndex:3];
        [enc setBuffer:sb->mg.coeff offset:0u atIndex:4];
        [enc setBuffer:sb->mg.dbc offset:0u atIndex:5];
        [enc setBuffer:sb->mg.b_rhs offset:0u atIndex:6];
        [enc setBuffer:sb->kmax_u offset:0u atIndex:7];
        [enc setBuffer:sb->mg.st_buf offset:0u atIndex:8];
        [enc setBytes:&ip length:sizeof ip atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        enc_mg_coarsen_gpu(enc, c, pl, &sb->mg);
        enc_mg_pcg_gpu(enc, c, pl, &sb->mg, p_b, p_o, step > 0u ? 1 : 0,
                       d->p_iters, d->p_tol);

        [enc setComputePipelineState:c->pso[K_IMPES_UT]];
        [enc setBuffer:perm_b offset:perm_o atIndex:0];
        [enc setBuffer:p_b offset:p_o atIndex:1];
        [enc setBuffer:sb->mob4 offset:0u atIndex:2];
        [enc setBuffer:sb->pcke offset:0u atIndex:3];
        [enc setBuffer:sb->ut offset:0u atIndex:4];
        [enc setBuffer:sb->mg.st_buf offset:0u atIndex:5];
        [enc setBytes:&ip length:sizeof ip atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        for (uint32_t sub = 0u; sub < d->n_substeps; sub++) {
            if (sub > 0u) {
                ip.is_sub0 = 0u;
                [enc setComputePipelineState:c->pso[K_IMPES_MOB]];
                [enc setBuffer:perm_b offset:perm_o atIndex:0];
                [enc setBuffer:sw_cur offset:sw_cur_o atIndex:1];
                [enc setBuffer:sb->mob4 offset:0u atIndex:2];
                [enc setBuffer:sb->pcke offset:0u atIndex:3];
                [enc setBuffer:sb->kmax_u offset:0u atIndex:4];
                [enc setBuffer:sb->mg.st_buf offset:0u atIndex:5];
                [enc setBytes:&ip length:sizeof ip atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
            }
            [enc setComputePipelineState:c->pso[K_IMPES_SAT]];
            [enc setBuffer:perm_b offset:perm_o atIndex:0];
            [enc setBuffer:phi_b offset:phi_o atIndex:1];
            [enc setBuffer:(q_b ? q_b : sb->dummy) offset:(q_b ? q_o : 0u) atIndex:2];
            [enc setBuffer:sw_cur offset:sw_cur_o atIndex:3];
            [enc setBuffer:sb->mob4 offset:0u atIndex:4];
            [enc setBuffer:sb->pcke offset:0u atIndex:5];
            [enc setBuffer:sb->ut offset:0u atIndex:6];
            [enc setBuffer:sw_nxt offset:sw_nxt_o atIndex:7];
            [enc setBuffer:sb->mg.st_buf offset:0u atIndex:8];
            [enc setBytes:&ip length:sizeof ip atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

            id<MTLBuffer> tb = sw_cur; sw_cur = sw_nxt; sw_nxt = tb;
            size_t to = sw_cur_o; sw_cur_o = sw_nxt_o; sw_nxt_o = to;
        }
    }

    if (sum_b != nil) {
        porous_sum_p sp = {n0, 0u, 1u, 0u};
        enc_summary(enc, c, sb->dummy, swo_b, swo_o, nil, 0u, sb->mg.st_buf,
                    sum_b, sum_o, sp);
    }
}

static bm_status impes_check_bufs(id<MTLDevice> dev,
                                  const bm_porous_impes_desc *d,
                                  id<MTLBuffer> perm_b, size_t perm_o,
                                  id<MTLBuffer> phi_b, size_t phi_o,
                                  id<MTLBuffer> swi_b, size_t swi_o,
                                  id<MTLBuffer> q_b, size_t q_o,
                                  id<MTLBuffer> p_b, size_t p_o,
                                  id<MTLBuffer> swo_b, size_t swo_o,
                                  id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint64_t nb = (uint64_t)d->nx * d->ny * d->nz * 4ull;
    if (!check_range(perm_b, dev, perm_o, nb) ||
        !check_range(phi_b, dev, phi_o, nb) ||
        !check_range(swi_b, dev, swi_o, nb) ||
        (q_b && !check_range(q_b, dev, q_o, nb)) ||
        !check_range(p_b, dev, p_o, nb) ||
        !check_range(swo_b, dev, swo_o, nb) ||
        (sum_b &&
         !check_range(sum_b, dev, sum_o, BM_POROUS_SUMMARY_FLOATS * 4ull))) {
        return BM_ERR_ARG;
    }
    const porous_mtl_range outs[3] = {
        {p_b, p_o, nb},
        {swo_b, swo_o, nb},
        {sum_b, sum_o, sum_b ? BM_POROUS_SUMMARY_FLOATS * 4ull : 0ull}};
    const porous_mtl_range ins[4] = {{perm_b, perm_o, nb},
                                     {phi_b, phi_o, nb},
                                     {swi_b, swi_o, nb},
                                     {q_b, q_o, q_b ? nb : 0ull}};
    if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gpu_porous_impes_f32_encode(
    bm_gpu_porous *ctx, void *cb_v, const bm_porous_impes_desc *desc,
    void *perm_buf, size_t perm_off, void *phi_buf, size_t phi_off,
    void *sw_in_buf, size_t sw_in_off, void *q_rate_buf, size_t q_rate_off,
    void *p_out_buf, size_t p_out_off, void *sw_out_buf, size_t sw_out_off,
    void *summary_buf, size_t summary_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_impes_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> perm_b = (__bridge id<MTLBuffer>)perm_buf;
        id<MTLBuffer> phi_b = (__bridge id<MTLBuffer>)phi_buf;
        id<MTLBuffer> swi_b = (__bridge id<MTLBuffer>)sw_in_buf;
        id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)q_rate_buf;
        id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)p_out_buf;
        id<MTLBuffer> swo_b = (__bridge id<MTLBuffer>)sw_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        st = impes_check_bufs(ctx->dev, desc, perm_b, perm_off, phi_b, phi_off,
                              swi_b, sw_in_off, q_b, q_rate_off, p_b, p_out_off,
                              swo_b, sw_out_off, sum_b, summary_off);
        if (st != BM_OK) return st;
        gpu_mg_plan pl;
        gpu_mg_plan_build(&pl, desc->nx, desc->ny, desc->nz);
        BmPorousScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        impes_sc_b sb;
        if (!impes_prep_scratch(sc, ctx->dev, &pl, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        impes_encode_core(enc, lazy_cache_get(ctx), &sb, &pl, desc, perm_b, perm_off,
                          phi_b, phi_off, swi_b, sw_in_off, q_b, q_rate_off,
                          p_b, p_out_off, swo_b, sw_out_off, sum_b,
                          summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_porous_impes_f32(bm_gpu_porous *ctx,
                                  const bm_porous_impes_desc *desc,
                                  void *perm_buf, void *phi_buf,
                                  void *sw_in_buf, void *q_rate_buf,
                                  void *p_out_buf, void *sw_out_buf,
                                  const bm_porous_params *params,
                                  bm_porous_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_impes_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> perm_b = (__bridge id<MTLBuffer>)perm_buf;
        id<MTLBuffer> phi_b = (__bridge id<MTLBuffer>)phi_buf;
        id<MTLBuffer> swi_b = (__bridge id<MTLBuffer>)sw_in_buf;
        id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)q_rate_buf;
        id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)p_out_buf;
        id<MTLBuffer> swo_b = (__bridge id<MTLBuffer>)sw_out_buf;
        st = impes_check_bufs(ctx->dev, desc, perm_b, 0u, phi_b, 0u, swi_b, 0u,
                              q_b, 0u, p_b, 0u, swo_b, 0u, nil, 0u);
        if (st != BM_OK) return st;
        const int any_priv = is_private_buf(perm_b) || is_private_buf(phi_b) ||
                             is_private_buf(swi_b) || is_private_buf(q_b) ||
                             is_private_buf(p_b) || is_private_buf(swo_b);
        const uint64_t n = (uint64_t)desc->nx * desc->ny * desc->nz;
        bm_porous_mode eff = ctx->mode;
        if (eff == BM_POROUS_AUTO) {
            eff = (!any_priv && n < 8192ull) ? BM_POROUS_CPU : BM_POROUS_GPU;
        }
        if ((eff == BM_POROUS_CPU || eff == BM_POROUS_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_POROUS_CPU) {
            return bm_cpu_porous_impes_f32(
                desc, (const float *)perm_b.contents,
                (const float *)phi_b.contents, (const float *)swi_b.contents,
                q_b ? (const float *)q_b.contents : NULL, (float *)p_b.contents,
                (float *)swo_b.contents, params, info);
        }

        gpu_mg_plan pl;
        gpu_mg_plan_build(&pl, desc->nx, desc->ny, desc->nz);
        pthread_mutex_lock(&ctx->sync_lock);
        impes_sc_b sb;
        if (!impes_prep_scratch(ctx->sync_sc, ctx->dev, &pl, &sb)) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        impes_encode_core(enc, lazy_cache_get(ctx), &sb, &pl, desc, perm_b, 0u, phi_b,
                          0u, swi_b, 0u, q_b, 0u, p_b, 0u, swo_b, 0u, nil, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        const uint32_t gflags =
            st == BM_OK ? *(const uint32_t *)sb.mg.st_buf.contents : 0u;
        const porous_cg_state cgs =
            *(const porous_cg_state *)sb.mg.cg_st.contents;
        pthread_mutex_unlock(&ctx->sync_lock);
        st = merge_err(st, flags_status(gflags));
        if (st != BM_OK) return st;

        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n * desc->n_steps;
            info->gpu_ns = gpu_ns;
            info->iters_used = cgs.iters_used;
            info->rel_residual =
                cgs.b_norm > 0.0f ? ((double)cgs.r_norm / (double)cgs.b_norm)
                                  : 0.0;
            if (!any_priv) {
                const float *sw = (const float *)swo_b.contents;
                const float *swi = (const float *)swi_b.contents;
                const float *ph = (const float *)phi_b.contents;
                const double vol = (double)desc->dx * desc->dy * desc->dz;
                double vi = 0.0, vf = 0.0, mn = DBL_MAX, mx = -DBL_MAX;
                for (size_t i = 0u; i < (size_t)n; i++) {
                    vi += (double)ph[i] * vol * swi[i];
                    vf += (double)ph[i] * vol * sw[i];
                    if ((double)sw[i] < mn) mn = sw[i];
                    if ((double)sw[i] > mx) mx = sw[i];
                }
                info->water_vol_init = vi;
                info->water_vol_final = vf;
                info->min_sw = mn;
                info->max_sw = mx;
                host_vec_stats(sw, (size_t)n, &info->output_rms,
                               &info->output_peak);
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Coupled Biot Poroelastic Consolidation (GPU / Encode)
// ---------------------------------------------------------------------------

typedef struct biot_el_gpu_lv {
    uint32_t nx, ny, nz, n, off;
    float dx, dy, dz, vol_scale;
} biot_el_gpu_lv;

typedef struct biot_el_gpu_plan {
    uint32_t n_levels, dim, tot_dofs, dot_tgs;
    float eig_hi, eig_lo;
    biot_el_gpu_lv lv[POROUS_MG_MAX_LEVELS];
    porous_ind_p ind_p;
    uint32_t slot_cell[POROUS_MG_MAX_LEVELS];
} biot_el_gpu_plan;

static void biot_el_plan_build(biot_el_gpu_plan *ep,
                               const bm_porous_biot_desc *d)
{
    memset(ep, 0, sizeof *ep);
    const uint32_t dim = d->nz > 1u ? 3u : 2u;
    ep->dim = dim;
    const float hm = d->lame_lambda + 2.0f * d->lame_mu;
    ep->eig_hi =
        2.05f * ((float)dim * d->lame_lambda + 2.0f * d->lame_mu) / hm;
    if (ep->eig_hi < 2.05f) ep->eig_hi = 2.05f;
    ep->eig_lo = 0.20f * ep->eig_hi;

    uint32_t cx = d->nx, cy = d->ny, cz = d->nz, l = 0u, off = 0u;
    float cdx = d->dx, cdy = d->dy, cdz = d->dz;
    for (;;) {
        const uint32_t n = cx * cy * cz;
        ep->lv[l].nx = cx; ep->lv[l].ny = cy; ep->lv[l].nz = cz;
        ep->lv[l].n = n; ep->lv[l].off = off;
        ep->lv[l].dx = cdx; ep->lv[l].dy = cdy; ep->lv[l].dz = cdz;
        ep->lv[l].vol_scale = (cdx / d->dx) * (cdy / d->dy) * (cdz / d->dz);
        off += n * dim;
        l++;
        const int can_x = (cx >= 4u);
        const int can_y = (cy >= 4u);
        const int can_z = (dim == 3u && cz >= 4u);
        if (l >= POROUS_MG_MAX_LEVELS || n <= 256u ||
            (!can_x && !can_y && !can_z)) {
            break;
        }
        if (can_x) {
            const uint32_t nx2 = (cx + 1u) >> 1u;
            cdx *= (float)cx / (float)nx2;
            cx = nx2;
        }
        if (can_y) {
            const uint32_t ny2 = (cy + 1u) >> 1u;
            cdy *= (float)cy / (float)ny2;
            cy = ny2;
        }
        if (can_z) {
            const uint32_t nz2 = (cz + 1u) >> 1u;
            cdz *= (float)cz / (float)nz2;
            cz = nz2;
        }
    }
    ep->n_levels = l;
    ep->tot_dofs = off;
    uint32_t dtgs = div_up_u32(ep->lv[0].n * dim, POROUS_TG);
    if (dtgs > POROUS_DOT_MAX_TGS) dtgs = POROUS_DOT_MAX_TGS;
    ep->dot_tgs = dtgs;

    uint32_t s = 0u;
    ep->ind_p.gx[s++] = dtgs; // slot 0: dot_tgs (over dn)
    ep->ind_p.gx[s++] = 1u;   // slot 1: single TG
    uint32_t cell_dtgs = div_up_u32(ep->lv[0].n, POROUS_TG);
    if (cell_dtgs > POROUS_DOT_MAX_TGS) cell_dtgs = POROUS_DOT_MAX_TGS;
    ep->ind_p.gx[s++] = cell_dtgs; // slot 2: cell_dtgs (for k_biot_au_dq)
    for (uint32_t k = 0u; k < l; k++) {
        ep->slot_cell[k] = s;
        ep->ind_p.gx[s++] = div_up_u32(ep->lv[k].n, POROUS_TG);
    }
    ep->ind_p.n_slots = s;
}

typedef struct biot_sc_b {
    mg_gpu_bufs pmg;
    id<MTLBuffer> dummy, p_prev, div_prev, div_cur;
    id<MTLBuffer> el_r, el_z, el_tmp, el_res, el_b, el_d, el_q;
    id<MTLBuffer> el_ind, el_cg_st;
} biot_sc_b;

static int biot_prep_scratch(BmPorousScratch *sc, id<MTLDevice> dev,
                             const gpu_mg_plan *ppl,
                             const biot_el_gpu_plan *epl, biot_sc_b *out)
{
    const uint64_t n0 = ppl->lv[0].n, tc = ppl->tot_cells;
    const uint64_t dn0 = (uint64_t)epl->lv[0].n * epl->dim;
    const uint64_t td = epl->tot_dofs;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, sizeof(porous_cg_state)) ||
        !scratch_add(&tot, sizeof(porous_cg_state)) ||
        !scratch_add(&tot, tc * 16ull) || !scratch_add(&tot, tc * 4ull) ||
        !scratch_add(&tot, tc * 4ull) || !scratch_add(&tot, tc * 4ull) ||
        !scratch_add(&tot, n0 * 4ull) || !scratch_add(&tot, n0 * 4ull) ||
        !scratch_add(&tot, n0 * 4ull) ||
        !scratch_add(&tot, POROUS_DOT_MAX_TGS * 8ull) ||
        !scratch_add(&tot, POROUS_IND_SLOTS * 24ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, n0 * 12ull) ||
        !scratch_add(&tot, td * 4ull) || !scratch_add(&tot, td * 4ull) ||
        !scratch_add(&tot, td * 4ull) || !scratch_add(&tot, dn0 * 16ull)) {
        return 0;
    }
    out->pmg.st_buf = ensure_sh(sc, dev, PSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, PSC_S_DUMMY, 64ull);
    out->pmg.cg_st = ensure_sh(sc, dev, PSC_S_CGST, sizeof(porous_cg_state));
    out->el_cg_st = ensure_sh(sc, dev, PSC_S_0, sizeof(porous_cg_state));
    out->pmg.coeff = ensure_priv(sc, dev, PSC_P_0, tc * 16ull);
    out->pmg.dbc = ensure_priv(sc, dev, PSC_P_1, tc * 4ull);
    out->pmg.mg_r = ensure_priv(sc, dev, PSC_P_2, tc * 4ull);
    out->pmg.mg_z = ensure_priv(sc, dev, PSC_P_3, tc * 4ull);
    out->pmg.b_rhs = ensure_priv(sc, dev, PSC_P_4, n0 * 4ull);
    out->pmg.d_vec = ensure_priv(sc, dev, PSC_P_5, n0 * 4ull);
    out->pmg.q_vec = ensure_priv(sc, dev, PSC_P_6, n0 * 4ull);
    out->pmg.part = ensure_priv(sc, dev, PSC_P_7, POROUS_DOT_MAX_TGS * 8ull);
    out->pmg.ind = ensure_priv(sc, dev, PSC_P_8, POROUS_IND_SLOTS * 12ull);
    out->el_ind = ensure_priv(sc, dev, PSC_P_9, POROUS_IND_SLOTS * 12ull);
    out->pmg.bmax_u = ensure_priv(sc, dev, PSC_P_10, 64ull);
    out->p_prev = ensure_priv(sc, dev, PSC_P_11, n0 * 12ull); // p_prev, div_prev, div_cur
    out->div_prev = out->p_prev;
    out->div_cur = out->p_prev;
    out->el_r = ensure_priv(sc, dev, PSC_P_12, td * 4ull);
    out->el_z = ensure_priv(sc, dev, PSC_P_13, td * 4ull);
    out->el_tmp = ensure_priv(sc, dev, PSC_P_14, td * 4ull);
    out->el_res = ensure_priv(sc, dev, PSC_P_15, dn0 * 16ull); // el_res, el_b, el_d, el_q
    out->el_b = out->el_res;
    out->el_d = out->el_res;
    out->el_q = out->el_res;
    return out->pmg.st_buf && out->dummy && out->pmg.cg_st && out->el_cg_st &&
           out->pmg.coeff && out->pmg.dbc && out->pmg.mg_r && out->pmg.mg_z &&
           out->pmg.b_rhs && out->pmg.d_vec && out->pmg.q_vec &&
           out->pmg.part && out->pmg.ind && out->el_ind && out->pmg.bmax_u &&
           out->p_prev && out->el_r && out->el_z && out->el_tmp && out->el_res;
}

static void enc_biot_cheb_ind(id<MTLComputeCommandEncoder> enc,
                              porous_gpu_cache *c, const biot_el_gpu_plan *ep,
                              const biot_sc_b *sb, uint32_t l, int deg,
                              int zero_init, porous_biot_p bp)
{
    const biot_el_gpu_lv *lv = &ep->lv[l];
    bp.nx = lv->nx; bp.ny = lv->ny; bp.nz = lv->nz;
    bp.dx = lv->dx; bp.dy = lv->dy; bp.dz = lv->dz;
    bp.vol_scale = lv->vol_scale;
    bp.off_a = lv->off; bp.off_b = lv->off;
    const float c_mid = 0.5f * (ep->eig_hi + ep->eig_lo);
    const float c_rad = 0.5f * (ep->eig_hi - ep->eig_lo);
    const size_t ioff = (size_t)ep->slot_cell[l] * 12u;

    // Even degree: s=0 writes el_tmp, s=1 writes el_z, ..., always ending in el_z!
    [enc setComputePipelineState:c->pso[K_BIOT_CHEB_STEP]];
    [enc setBuffer:sb->el_r offset:0u atIndex:0];
    for (int s = 0; s < deg; s++) {
        const float th = (float)POROUS_PI * ((float)s + 0.5f) / (float)deg;
        bp.cheb_w = 1.0f / (c_mid + c_rad * cosf(th));
        bp.zero_init = (zero_init && s == 0) ? 1u : 0u;
        const int to_z = ((s & 1) == 1);
        id<MTLBuffer> zin = to_z ? sb->el_tmp : sb->el_z;
        id<MTLBuffer> zout = to_z ? sb->el_z : sb->el_tmp;
        [enc setBuffer:zin offset:0u atIndex:1];
        [enc setBuffer:zout offset:0u atIndex:2];
        [enc setBytes:&bp length:sizeof bp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                               indirectBufferOffset:ioff
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    }
}

static void enc_biot_el_vcycle_ind(id<MTLComputeCommandEncoder> enc,
                                   porous_gpu_cache *c,
                                   const biot_el_gpu_plan *ep,
                                   const biot_sc_b *sb, uint32_t l,
                                   porous_biot_p bp)
{
    if (l + 1u == ep->n_levels) {
        const biot_el_gpu_lv *lv = &ep->lv[l];
        if (lv->n <= 256u) {
            bp.nx = lv->nx; bp.ny = lv->ny; bp.nz = lv->nz;
            bp.dx = lv->dx; bp.dy = lv->dy; bp.dz = lv->dz;
            bp.vol_scale = lv->vol_scale;
            bp.off_a = lv->off; bp.off_b = lv->off;
            bp.cheb_w = 0.5f * (ep->eig_hi + ep->eig_lo);
            bp.pad0 = 0.5f * (ep->eig_hi - ep->eig_lo);
            [enc setComputePipelineState:c->pso[K_BIOT_EL_COARSE_SRAM]];
            [enc setBuffer:sb->el_r offset:0u atIndex:0];
            [enc setBuffer:sb->el_z offset:0u atIndex:1];
            [enc setBytes:&bp length:sizeof bp atIndex:2];
            [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                                   indirectBufferOffset:(1u * 12u)
                                  threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
            return;
        }
        enc_biot_cheb_ind(enc, c, ep, sb, l, 8, 1, bp);
        enc_biot_cheb_ind(enc, c, ep, sb, l, 8, 0, bp);
        return;
    }
    enc_biot_cheb_ind(enc, c, ep, sb, l, 2, 1, bp);

    const biot_el_gpu_lv *f = &ep->lv[l], *co = &ep->lv[l + 1u];
    bp.nx = f->nx; bp.ny = f->ny; bp.nz = f->nz;
    bp.dx = f->dx; bp.dy = f->dy; bp.dz = f->dz;
    bp.vol_scale = f->vol_scale;
    bp.off_a = f->off; bp.off_b = f->off;
    [enc setComputePipelineState:c->pso[K_BIOT_RES]];
    [enc setBuffer:sb->el_r offset:0u atIndex:0];
    [enc setBuffer:sb->el_z offset:0u atIndex:1];
    [enc setBuffer:sb->el_res offset:0u atIndex:2];
    [enc setBytes:&bp length:sizeof bp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                           indirectBufferOffset:(size_t)ep->slot_cell[l] * 12u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    bp.fnx = f->nx; bp.fny = f->ny; bp.fnz = f->nz;
    bp.cnx = co->nx; bp.cny = co->ny; bp.cnz = co->nz;
    bp.off_b = co->off;
    [enc setComputePipelineState:c->pso[K_BIOT_RESTRICT]];
    [enc setBuffer:sb->el_res offset:0u atIndex:0];
    [enc setBuffer:sb->el_r offset:0u atIndex:1];
    [enc setBytes:&bp length:sizeof bp atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                           indirectBufferOffset:(size_t)ep->slot_cell[l + 1u] * 12u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    enc_biot_el_vcycle_ind(enc, c, ep, sb, l + 1u, bp);

    bp.off_a = co->off; bp.off_b = f->off;
    [enc setComputePipelineState:c->pso[K_BIOT_PROLONG_ADD]];
    [enc setBuffer:sb->el_z offset:0u atIndex:0];
    [enc setBuffer:sb->el_z offset:0u atIndex:1];
    [enc setBytes:&bp length:sizeof bp atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                           indirectBufferOffset:(size_t)ep->slot_cell[l] * 12u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    enc_biot_cheb_ind(enc, c, ep, sb, l, 2, 0, bp);
}

static void enc_biot_el_reduce(id<MTLComputeCommandEncoder> enc,
                               porous_gpu_cache *c, const biot_el_gpu_plan *ep,
                               const biot_sc_b *sb, uint32_t mode,
                               uint32_t n_parts, float tol, int indirect)
{
    porous_mg_p mp;
    memset(&mp, 0, sizeof mp);
    mp.n_tot = n_parts;
    mp.flags = mode;
    mp.tol = tol;
    [enc setComputePipelineState:c->pso[K_CG_REDUCE]];
    [enc setBuffer:sb->pmg.part offset:0u atIndex:0];
    [enc setBuffer:sb->el_cg_st offset:0u atIndex:1];
    [enc setBuffer:sb->el_ind offset:0u atIndex:2];
    [enc setBuffer:sb->pmg.st_buf offset:0u atIndex:3];
    [enc setBytes:&mp length:sizeof mp atIndex:4];
    [enc setBytes:&ep->ind_p length:sizeof ep->ind_p atIndex:5];
    if (indirect) {
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                               indirectBufferOffset:(1u * 12u)
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    }
}

static void enc_biot_el_pcg(id<MTLComputeCommandEncoder> enc,
                            porous_gpu_cache *c, const biot_el_gpu_plan *ep,
                            const biot_sc_b *sb, id<MTLBuffer> u_b, size_t u_o,
                            int warm_start, uint32_t max_iters, float tol,
                            porous_biot_p bp)
{
    const uint32_t dn0 = ep->lv[0].n * ep->dim;
    const size_t dn0_bytes = (size_t)dn0 * 4u;
    const size_t off_b = dn0_bytes;
    const size_t off_d = 2u * dn0_bytes;
    const size_t off_q = 3u * dn0_bytes;
    const uint32_t dtgs = ep->dot_tgs;
    const uint32_t cell_dtgs = ep->ind_p.gx[2];

    porous_mg_p mp;
    memset(&mp, 0, sizeof mp);
    mp.n_tot = dn0;

    enc_zero_u32(enc, c, sb->pmg.bmax_u, 0u, 4u);
    [enc setComputePipelineState:c->pso[K_VEC_BMAX]];
    [enc setBuffer:sb->el_b offset:off_b atIndex:0];
    [enc setBuffer:sb->pmg.bmax_u offset:0u atIndex:1];
    [enc setBuffer:sb->el_cg_st offset:0u atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(dtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_BMAX_COMMIT]];
    [enc setBuffer:sb->pmg.bmax_u offset:0u atIndex:0];
    [enc setBuffer:sb->el_cg_st offset:0u atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    mp.flags = warm_start ? 1u : 0u;
    [enc setComputePipelineState:c->pso[K_CG_PREP_B]];
    [enc setBuffer:sb->el_b offset:off_b atIndex:0];
    [enc setBuffer:sb->el_r offset:0u atIndex:1];
    [enc setBuffer:u_b offset:u_o atIndex:2];
    [enc setBuffer:sb->el_cg_st offset:0u atIndex:3];
    [enc setBuffer:sb->pmg.part offset:0u atIndex:4];
    [enc setBytes:&mp length:sizeof mp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(dtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    enc_biot_el_reduce(enc, c, ep, sb, 4u, dtgs, tol, 0);

    bp.nx = ep->lv[0].nx; bp.ny = ep->lv[0].ny; bp.nz = ep->lv[0].nz;
    bp.dx = ep->lv[0].dx; bp.dy = ep->lv[0].dy; bp.dz = ep->lv[0].dz;
    bp.vol_scale = 1.0f;

    if (warm_start) {
        [enc setComputePipelineState:c->pso[K_BIOT_AU_DQ]];
        [enc setBuffer:u_b offset:u_o atIndex:0];
        [enc setBuffer:sb->el_q offset:off_q atIndex:1];
        [enc setBuffer:sb->pmg.part offset:0u atIndex:2];
        [enc setBytes:&bp length:sizeof bp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                               indirectBufferOffset:(2u * 12u)
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_CG_WARM_SUB]];
        [enc setBuffer:sb->el_r offset:0u atIndex:0];
        [enc setBuffer:sb->el_q offset:off_q atIndex:1];
        [enc setBuffer:sb->pmg.part offset:0u atIndex:2];
        [enc setBytes:&dn0 length:sizeof dn0 atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        enc_biot_el_reduce(enc, c, ep, sb, 5u, dtgs, tol, 1);
    }

    enc_biot_el_vcycle_ind(enc, c, ep, sb, 0u, bp);

    mp.flags = 0u;
    [enc setComputePipelineState:c->pso[K_CG_XPAY]];
    [enc setBuffer:sb->el_d offset:off_d atIndex:0];
    [enc setBuffer:sb->el_z offset:0u atIndex:1];
    [enc setBuffer:sb->el_cg_st offset:0u atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_VEC_DOT_P1]];
    [enc setBuffer:sb->el_r offset:0u atIndex:0];
    [enc setBuffer:sb->el_z offset:0u atIndex:1];
    [enc setBuffer:sb->pmg.part offset:0u atIndex:2];
    [enc setBytes:&dn0 length:sizeof dn0 atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    enc_biot_el_reduce(enc, c, ep, sb, 0u, dtgs, tol, 1);

    for (uint32_t it = 0u; it < max_iters; it++) {
        [enc setComputePipelineState:c->pso[K_BIOT_AU_DQ]];
        [enc setBuffer:sb->el_d offset:off_d atIndex:0];
        [enc setBuffer:sb->el_q offset:off_q atIndex:1];
        [enc setBuffer:sb->pmg.part offset:0u atIndex:2];
        [enc setBytes:&bp length:sizeof bp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                               indirectBufferOffset:(2u * 12u)
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        enc_biot_el_reduce(enc, c, ep, sb, 1u, cell_dtgs, tol, 1);

        [enc setComputePipelineState:c->pso[K_CG_UPD_XR_RR]];
        [enc setBuffer:u_b offset:u_o atIndex:0];
        [enc setBuffer:sb->el_r offset:0u atIndex:1];
        [enc setBuffer:sb->el_d offset:off_d atIndex:2];
        [enc setBuffer:sb->el_q offset:off_q atIndex:3];
        [enc setBuffer:sb->el_cg_st offset:0u atIndex:4];
        [enc setBuffer:sb->pmg.part offset:0u atIndex:5];
        [enc setBytes:&dn0 length:sizeof dn0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        enc_biot_el_reduce(enc, c, ep, sb, 2u, dtgs, tol, 1);

        if (it + 1u < max_iters) {
            enc_biot_el_vcycle_ind(enc, c, ep, sb, 0u, bp);

            [enc setComputePipelineState:c->pso[K_VEC_DOT_P1]];
            [enc setBuffer:sb->el_r offset:0u atIndex:0];
            [enc setBuffer:sb->el_z offset:0u atIndex:1];
            [enc setBuffer:sb->pmg.part offset:0u atIndex:2];
            [enc setBytes:&dn0 length:sizeof dn0 atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
            enc_biot_el_reduce(enc, c, ep, sb, 3u, dtgs, tol, 1);

            mp.flags = 1u;
            [enc setComputePipelineState:c->pso[K_CG_XPAY]];
            [enc setBuffer:sb->el_d offset:off_d atIndex:0];
            [enc setBuffer:sb->el_z offset:0u atIndex:1];
            [enc setBuffer:sb->el_cg_st offset:0u atIndex:2];
            [enc setBytes:&mp length:sizeof mp atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:sb->el_ind
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        }
    }

    mp.off_a = 0u;
    [enc setComputePipelineState:c->pso[K_CG_UNSCALE]];
    [enc setBuffer:u_b offset:u_o atIndex:0];
    [enc setBuffer:sb->el_cg_st offset:0u atIndex:1];
    [enc setBuffer:sb->pmg.st_buf offset:0u atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(dtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
}

static void biot_encode_core(
    id<MTLComputeCommandEncoder> enc, porous_gpu_cache *c, const biot_sc_b *sb,
    const gpu_mg_plan *ppl, const biot_el_gpu_plan *epl,
    const bm_porous_biot_desc *d, id<MTLBuffer> pi_b, size_t pi_o,
    id<MTLBuffer> ui_b, size_t ui_o, id<MTLBuffer> bf_b, size_t bf_o,
    id<MTLBuffer> fg_b, size_t fg_o, id<MTLBuffer> uo_b, size_t uo_o,
    id<MTLBuffer> po_b, size_t po_o, id<MTLBuffer> ts_b, size_t ts_o,
    id<MTLBuffer> es_b, size_t es_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t n0 = ppl->lv[0].n;
    const size_t n0_bytes = (size_t)n0 * 4u;
    const size_t dn0_bytes = (size_t)n0 * epl->dim * 4u;
    const uint32_t full_tgs = div_up_u32(n0, POROUS_TG);

    porous_biot_p bp;
    memset(&bp, 0, sizeof bp);
    bp.nx = d->nx; bp.ny = d->ny; bp.nz = d->nz; bp.dim = epl->dim;
    bp.bc = (uint32_t)d->bc;
    bp.mask = (ui_b ? 1u : 0u) | (bf_b ? 2u : 0u) | (fg_b ? 4u : 0u) |
              (ts_b ? 8u : 0u) | (es_b ? 16u : 0u);
    bp.dx = d->dx; bp.dy = d->dy; bp.dz = d->dz; bp.vol_scale = 1.0f;
    bp.lam = d->lame_lambda; bp.mu = d->lame_mu;
    bp.h_mod = d->lame_lambda + 2.0f * d->lame_mu;
    bp.alpha = d->alpha;
    bp.inv_m = 1.0f / d->biot_m;
    bp.beta_fs = (d->alpha * d->alpha) / bp.h_mod;
    bp.kappa = d->kappa; bp.dt = d->dt;
    bp.sigma_top = d->sigma_top; bp.p_top = d->p_top;

    enc_zero_u32(enc, c, sb->pmg.st_buf, 0u, 4u);

    // 1. Validate inputs, copy initial (p, u), and assemble constant pressure matrix
    [enc setComputePipelineState:c->pso[K_BIOT_INIT]];
    [enc setBuffer:pi_b offset:pi_o atIndex:0];
    [enc setBuffer:(ui_b ? ui_b : sb->dummy) offset:(ui_b ? ui_o : 0u) atIndex:1];
    [enc setBuffer:(bf_b ? bf_b : sb->dummy) offset:(bf_b ? bf_o : 0u) atIndex:2];
    [enc setBuffer:(fg_b ? fg_b : sb->dummy) offset:(fg_b ? fg_o : 0u) atIndex:3];
    [enc setBuffer:po_b offset:po_o atIndex:4];
    [enc setBuffer:uo_b offset:uo_o atIndex:5];
    [enc setBuffer:sb->pmg.coeff offset:0u atIndex:6];
    [enc setBuffer:sb->pmg.dbc offset:0u atIndex:7];
    [enc setBuffer:sb->pmg.st_buf offset:0u atIndex:8];
    [enc setBytes:&bp length:sizeof bp atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    if (d->kappa > 0.0f) {
        enc_mg_coarsen_gpu(enc, c, ppl, &sb->pmg);
    }

    // 2. Fixed-stress splitting loop over all n_steps inside ONE command buffer
    for (uint32_t step = 0u; step < d->n_steps; step++) {
        bp.zero_init = 1u;
        [enc setComputePipelineState:c->pso[K_BIOT_SAVE_STEP]];
        [enc setBuffer:po_b offset:po_o atIndex:0];
        [enc setBuffer:uo_b offset:uo_o atIndex:1];
        [enc setBuffer:sb->p_prev offset:0u atIndex:2];
        [enc setBuffer:sb->div_prev offset:n0_bytes atIndex:3];
        [enc setBuffer:sb->pmg.st_buf offset:0u atIndex:4];
        [enc setBytes:&bp length:sizeof bp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        for (uint32_t fs = 0u; fs < d->n_fs_iters; fs++) {
            [enc setComputePipelineState:c->pso[K_BIOT_RHS_U]];
            [enc setBuffer:po_b offset:po_o atIndex:0];
            [enc setBuffer:(bf_b ? bf_b : sb->dummy) offset:(bf_b ? bf_o : 0u) atIndex:1];
            [enc setBuffer:sb->el_b offset:dn0_bytes atIndex:2];
            [enc setBuffer:sb->pmg.st_buf offset:0u atIndex:3];
            [enc setBytes:&bp length:sizeof bp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

            enc_biot_el_pcg(enc, c, epl, sb, uo_b, uo_o,
                            (step > 0u || fs > 0u) ? 1 : 0, d->lin_iters,
                            d->tol, bp);

            bp.zero_init = 0u;
            [enc setComputePipelineState:c->pso[K_BIOT_SAVE_STEP]];
            [enc setBuffer:po_b offset:po_o atIndex:0];
            [enc setBuffer:uo_b offset:uo_o atIndex:1];
            [enc setBuffer:sb->p_prev offset:0u atIndex:2];
            [enc setBuffer:sb->div_cur offset:(2u * n0_bytes) atIndex:3];
            [enc setBuffer:sb->pmg.st_buf offset:0u atIndex:4];
            [enc setBytes:&bp length:sizeof bp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_BIOT_RHS_P]];
            [enc setBuffer:sb->p_prev offset:0u atIndex:0];
            [enc setBuffer:po_b offset:po_o atIndex:1];
            [enc setBuffer:sb->div_prev offset:n0_bytes atIndex:2];
            [enc setBuffer:sb->div_cur offset:(2u * n0_bytes) atIndex:3];
            [enc setBuffer:(fg_b ? fg_b : sb->dummy) offset:(fg_b ? fg_o : 0u) atIndex:4];
            [enc setBuffer:sb->pmg.b_rhs offset:0u atIndex:5];
            [enc setBuffer:po_b offset:po_o atIndex:6];
            [enc setBuffer:sb->pmg.st_buf offset:0u atIndex:7];
            [enc setBytes:&bp length:sizeof bp atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

            if (d->kappa > 0.0f) {
                enc_mg_pcg_gpu(enc, c, ppl, &sb->pmg, po_b, po_o, 1,
                               d->lin_iters, d->tol);
            }
        }
    }

    if (ts_b != nil || es_b != nil) {
        [enc setComputePipelineState:c->pso[K_BIOT_STRESS]];
        [enc setBuffer:uo_b offset:uo_o atIndex:0];
        [enc setBuffer:po_b offset:po_o atIndex:1];
        [enc setBuffer:(ts_b ? ts_b : sb->dummy) offset:(ts_b ? ts_o : 0u) atIndex:2];
        [enc setBuffer:(es_b ? es_b : sb->dummy) offset:(es_b ? es_o : 0u) atIndex:3];
        [enc setBuffer:sb->pmg.st_buf offset:0u atIndex:4];
        [enc setBytes:&bp length:sizeof bp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(full_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        porous_sum_p sp = {n0, 0u, 2u, 0u};
        enc_summary(enc, c, sb->dummy, po_b, po_o, nil, 0u, sb->pmg.st_buf,
                    sum_b, sum_o, sp);
    }
}

static bm_status biot_check_bufs(id<MTLDevice> dev,
                                 const bm_porous_biot_desc *d,
                                 id<MTLBuffer> pi_b, size_t pi_o,
                                 id<MTLBuffer> ui_b, size_t ui_o,
                                 id<MTLBuffer> bf_b, size_t bf_o,
                                 id<MTLBuffer> fg_b, size_t fg_o,
                                 id<MTLBuffer> uo_b, size_t uo_o,
                                 id<MTLBuffer> po_b, size_t po_o,
                                 id<MTLBuffer> ts_b, size_t ts_o,
                                 id<MTLBuffer> es_b, size_t es_o,
                                 id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint64_t n = (uint64_t)d->nx * d->ny * d->nz;
    const uint64_t dim = d->nz > 1u ? 3ull : 2ull;
    const uint64_t ns = d->nz > 1u ? 6ull : 3ull;
    const uint64_t nb = n * 4ull, ub = n * dim * 4ull, sb = n * ns * 4ull;
    if (!check_range(pi_b, dev, pi_o, nb) ||
        (ui_b && !check_range(ui_b, dev, ui_o, ub)) ||
        (bf_b && !check_range(bf_b, dev, bf_o, ub)) ||
        (fg_b && !check_range(fg_b, dev, fg_o, nb)) ||
        !check_range(uo_b, dev, uo_o, ub) ||
        !check_range(po_b, dev, po_o, nb) ||
        (ts_b && !check_range(ts_b, dev, ts_o, sb)) ||
        (es_b && !check_range(es_b, dev, es_o, sb)) ||
        (sum_b &&
         !check_range(sum_b, dev, sum_o, BM_POROUS_SUMMARY_FLOATS * 4ull))) {
        return BM_ERR_ARG;
    }
    const porous_mtl_range outs[5] = {
        {uo_b, uo_o, ub},
        {po_b, po_o, nb},
        {ts_b, ts_o, ts_b ? sb : 0ull},
        {es_b, es_o, es_b ? sb : 0ull},
        {sum_b, sum_o, sum_b ? BM_POROUS_SUMMARY_FLOATS * 4ull : 0ull}};
    const porous_mtl_range ins[4] = {{pi_b, pi_o, nb},
                                     {ui_b, ui_o, ui_b ? ub : 0ull},
                                     {bf_b, bf_o, bf_b ? ub : 0ull},
                                     {fg_b, fg_o, fg_b ? nb : 0ull}};
    if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gpu_porous_biot_f32_encode(
    bm_gpu_porous *ctx, void *cb_v, const bm_porous_biot_desc *desc,
    void *p_in_buf, size_t p_in_off, void *u_in_buf, size_t u_in_off,
    void *body_f_buf, size_t body_f_off, void *fluid_g_buf, size_t fluid_g_off,
    void *u_out_buf, size_t u_out_off, void *p_out_buf, size_t p_out_off,
    void *tot_stress_out_buf, size_t tot_stress_out_off,
    void *eff_stress_out_buf, size_t eff_stress_out_off, void *summary_buf,
    size_t summary_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_biot_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)p_in_buf;
        id<MTLBuffer> ui_b = (__bridge id<MTLBuffer>)u_in_buf;
        id<MTLBuffer> bf_b = (__bridge id<MTLBuffer>)body_f_buf;
        id<MTLBuffer> fg_b = (__bridge id<MTLBuffer>)fluid_g_buf;
        id<MTLBuffer> uo_b = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> po_b = (__bridge id<MTLBuffer>)p_out_buf;
        id<MTLBuffer> ts_b = (__bridge id<MTLBuffer>)tot_stress_out_buf;
        id<MTLBuffer> es_b = (__bridge id<MTLBuffer>)eff_stress_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        st = biot_check_bufs(ctx->dev, desc, pi_b, p_in_off, ui_b, u_in_off,
                             bf_b, body_f_off, fg_b, fluid_g_off, uo_b,
                             u_out_off, po_b, p_out_off, ts_b,
                             tot_stress_out_off, es_b, eff_stress_out_off,
                             sum_b, summary_off);
        if (st != BM_OK) return st;

        gpu_mg_plan ppl;
        gpu_mg_plan_build(&ppl, desc->nx, desc->ny, desc->nz);
        biot_el_gpu_plan epl;
        biot_el_plan_build(&epl, desc);
        BmPorousScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        biot_sc_b sb;
        if (!biot_prep_scratch(sc, ctx->dev, &ppl, &epl, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        biot_encode_core(enc, lazy_cache_get(ctx), &sb, &ppl, &epl, desc, pi_b, p_in_off,
                         ui_b, u_in_off, bf_b, body_f_off, fg_b, fluid_g_off,
                         uo_b, u_out_off, po_b, p_out_off, ts_b,
                         tot_stress_out_off, es_b, eff_stress_out_off, sum_b,
                         summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_porous_biot_f32(
    bm_gpu_porous *ctx, const bm_porous_biot_desc *desc, void *p_in_buf,
    void *u_in_buf, void *body_f_buf, void *fluid_g_buf, void *u_out_buf,
    void *p_out_buf, void *tot_stress_out_buf, void *eff_stress_out_buf,
    const bm_porous_params *params, bm_porous_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_biot_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)p_in_buf;
        id<MTLBuffer> ui_b = (__bridge id<MTLBuffer>)u_in_buf;
        id<MTLBuffer> bf_b = (__bridge id<MTLBuffer>)body_f_buf;
        id<MTLBuffer> fg_b = (__bridge id<MTLBuffer>)fluid_g_buf;
        id<MTLBuffer> uo_b = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> po_b = (__bridge id<MTLBuffer>)p_out_buf;
        id<MTLBuffer> ts_b = (__bridge id<MTLBuffer>)tot_stress_out_buf;
        id<MTLBuffer> es_b = (__bridge id<MTLBuffer>)eff_stress_out_buf;
        st = biot_check_bufs(ctx->dev, desc, pi_b, 0u, ui_b, 0u, bf_b, 0u, fg_b,
                             0u, uo_b, 0u, po_b, 0u, ts_b, 0u, es_b, 0u, nil,
                             0u);
        if (st != BM_OK) return st;
        const int any_priv = is_private_buf(pi_b) || is_private_buf(ui_b) ||
                             is_private_buf(bf_b) || is_private_buf(fg_b) ||
                             is_private_buf(uo_b) || is_private_buf(po_b) ||
                             is_private_buf(ts_b) || is_private_buf(es_b);
        const uint64_t n = (uint64_t)desc->nx * desc->ny * desc->nz;
        bm_porous_mode eff = ctx->mode;
        if (eff == BM_POROUS_AUTO) {
            eff = (!any_priv && n < 8192ull) ? BM_POROUS_CPU : BM_POROUS_GPU;
        }
        if ((eff == BM_POROUS_CPU || eff == BM_POROUS_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_POROUS_CPU) {
            return bm_cpu_porous_biot_f32(
                desc, (const float *)pi_b.contents,
                ui_b ? (const float *)ui_b.contents : NULL,
                bf_b ? (const float *)bf_b.contents : NULL,
                fg_b ? (const float *)fg_b.contents : NULL,
                (float *)uo_b.contents, (float *)po_b.contents,
                ts_b ? (float *)ts_b.contents : NULL,
                es_b ? (float *)es_b.contents : NULL, params, info);
        }

        gpu_mg_plan ppl;
        gpu_mg_plan_build(&ppl, desc->nx, desc->ny, desc->nz);
        biot_el_gpu_plan epl;
        biot_el_plan_build(&epl, desc);
        pthread_mutex_lock(&ctx->sync_lock);
        biot_sc_b sb;
        if (!biot_prep_scratch(ctx->sync_sc, ctx->dev, &ppl, &epl, &sb)) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        biot_encode_core(enc, lazy_cache_get(ctx), &sb, &ppl, &epl, desc, pi_b, 0u, ui_b,
                         0u, bf_b, 0u, fg_b, 0u, uo_b, 0u, po_b, 0u, ts_b, 0u,
                         es_b, 0u, nil, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        const uint32_t gflags =
            st == BM_OK ? *(const uint32_t *)sb.pmg.st_buf.contents : 0u;
        pthread_mutex_unlock(&ctx->sync_lock);
        st = merge_err(st, flags_status(gflags));
        if (st != BM_OK) return st;

        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n * desc->n_steps;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                const float *po = (const float *)po_b.contents;
                const float *uo = (const float *)uo_b.contents;
                double mp = 0.0;
                for (size_t i = 0u; i < (size_t)n; i++) mp += (double)po[i];
                info->mean_pore_pressure = mp / (double)n;
                double sett = 0.0;
                if (epl.dim == 2u) {
                    const float *uy = uo + n;
                    const size_t tr = (size_t)(desc->ny - 1u) * desc->nx;
                    for (uint32_t i = 0u; i < desc->nx; i++) {
                        sett += -(double)uy[tr + i];
                    }
                    info->surface_settlement = sett / (double)desc->nx;
                } else {
                    const size_t sxy = (size_t)desc->nx * desc->ny;
                    const float *uz = uo + 2u * n;
                    const size_t tp = (size_t)(desc->nz - 1u) * sxy;
                    for (size_t q = 0u; q < sxy; q++) sett += -(double)uz[tp + q];
                    info->surface_settlement = sett / (double)sxy;
                }
                host_vec_stats(po, (size_t)n, &info->output_rms,
                               &info->output_peak);
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Warren-Root Dual-Porosity (GPU / Encode / HETERO)
// ---------------------------------------------------------------------------

typedef struct dp_sc_b {
    id<MTLBuffer> st_buf, dummy, ws;
} dp_sc_b;

static int dp_prep_scratch(BmPorousScratch *sc, id<MTLDevice> dev,
                           const bm_porous_dual_poro_desc *d, uint32_t b_cnt,
                           dp_sc_b *out)
{
    const uint64_t nc = (uint64_t)d->nx * d->ny;
    uint64_t ws_b = 64ull;
    if (d->ny == 1u) {
        if (d->k_mat_flow > 0.0f) {
            ws_b = (uint64_t)b_cnt * nc * 6ull * 4ull;
        } else if (d->nx > 1024u) {
            ws_b = (uint64_t)b_cnt * nc * 3ull * 4ull;
        }
    } else {
        const uint64_t ndof = d->k_mat_flow > 0.0f ? (2ull * nc) : nc;
        ws_b = (uint64_t)b_cnt * (7ull * ndof + nc) * 4ull;
    }
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, ws_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, PSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, PSC_S_DUMMY, 64ull);
    out->ws = ensure_priv(sc, dev, PSC_P_0, ws_b);
    return out->st_buf && out->dummy && out->ws;
}

static void dp_encode_core(id<MTLComputeCommandEncoder> enc,
                           porous_gpu_cache *c, const dp_sc_b *sb,
                           const bm_porous_dual_poro_desc *d, uint32_t b_start,
                           uint32_t b_cnt, id<MTLBuffer> pfi_b, size_t pfi_o,
                           id<MTLBuffer> pmi_b, size_t pmi_o,
                           id<MTLBuffer> kf_b, size_t kf_o, id<MTLBuffer> sf_b,
                           size_t sf_o, id<MTLBuffer> sm_b, size_t sm_o,
                           id<MTLBuffer> q_b, size_t q_o, id<MTLBuffer> pfo_b,
                           size_t pfo_o, id<MTLBuffer> pmo_b, size_t pmo_o,
                           id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t nc = d->nx * d->ny;
    porous_dp_p dp;
    memset(&dp, 0, sizeof dp);
    dp.batch = b_cnt; dp.b_start = b_start; dp.nx = d->nx; dp.ny = d->ny;
    dp.n_steps = d->n_steps; dp.bc = (uint32_t)d->bc;
    dp.has_q = q_b != nil ? 1u : 0u;
    dp.dt = d->dt; dp.dx = d->dx; dp.dy = d->dy; dp.theta = d->theta;
    dp.mu = d->mu; dp.sigma = d->sigma; dp.km = d->km;
    dp.k_mat_flow = d->k_mat_flow; dp.p_bc = d->p_bc;

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    uint32_t vtgs = div_up_u32(b_cnt * nc, POROUS_TG);
    if (vtgs > POROUS_VAL_MAX_TGS) vtgs = POROUS_VAL_MAX_TGS;
    [enc setComputePipelineState:c->pso[K_DP_VAL]];
    [enc setBuffer:pfi_b offset:pfi_o atIndex:0];
    [enc setBuffer:pmi_b offset:pmi_o atIndex:1];
    [enc setBuffer:kf_b offset:kf_o atIndex:2];
    [enc setBuffer:sf_b offset:sf_o atIndex:3];
    [enc setBuffer:sm_b offset:sm_o atIndex:4];
    [enc setBuffer:(q_b ? q_b : sb->dummy) offset:(q_b ? q_o : 0u) atIndex:5];
    [enc setBuffer:sb->st_buf offset:0u atIndex:6];
    [enc setBytes:&dp length:sizeof dp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(vtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    if (d->ny == 1u && d->k_mat_flow == 0.0f && d->nx <= 1024u) {
        [enc setComputePipelineState:c->pso[K_DP_SRAM_PCR]];
        [enc setBuffer:pfi_b offset:pfi_o atIndex:0];
        [enc setBuffer:pmi_b offset:pmi_o atIndex:1];
        [enc setBuffer:kf_b offset:kf_o atIndex:2];
        [enc setBuffer:sf_b offset:sf_o atIndex:3];
        [enc setBuffer:sm_b offset:sm_o atIndex:4];
        [enc setBuffer:(q_b ? q_b : sb->dummy) offset:(q_b ? q_o : 0u) atIndex:5];
        [enc setBuffer:pfo_b offset:pfo_o atIndex:6];
        [enc setBuffer:pmo_b offset:pmo_o atIndex:7];
        [enc setBuffer:sb->st_buf offset:0u atIndex:8];
        [enc setBytes:&dp length:sizeof dp atIndex:9];
        const NSUInteger sm_b_len = ((NSUInteger)d->nx * 5u * 4u + 15u) & ~15u;
        [enc setThreadgroupMemoryLength:sm_b_len atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    } else if (d->ny == 1u) {
        [enc setComputePipelineState:c->pso[K_DP_1D_THOMAS]];
        [enc setBuffer:pfi_b offset:pfi_o atIndex:0];
        [enc setBuffer:pmi_b offset:pmi_o atIndex:1];
        [enc setBuffer:kf_b offset:kf_o atIndex:2];
        [enc setBuffer:sf_b offset:sf_o atIndex:3];
        [enc setBuffer:sm_b offset:sm_o atIndex:4];
        [enc setBuffer:(q_b ? q_b : sb->dummy) offset:(q_b ? q_o : 0u) atIndex:5];
        [enc setBuffer:pfo_b offset:pfo_o atIndex:6];
        [enc setBuffer:pmo_b offset:pmo_o atIndex:7];
        [enc setBuffer:sb->ws offset:0u atIndex:8];
        [enc setBuffer:sb->st_buf offset:0u atIndex:9];
        [enc setBytes:&dp length:sizeof dp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(b_cnt, 64u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_DP_2D_SOLVE]];
        [enc setBuffer:pfi_b offset:pfi_o atIndex:0];
        [enc setBuffer:pmi_b offset:pmi_o atIndex:1];
        [enc setBuffer:kf_b offset:kf_o atIndex:2];
        [enc setBuffer:sf_b offset:sf_o atIndex:3];
        [enc setBuffer:sm_b offset:sm_o atIndex:4];
        [enc setBuffer:(q_b ? q_b : sb->dummy) offset:(q_b ? q_o : 0u) atIndex:5];
        [enc setBuffer:pfo_b offset:pfo_o atIndex:6];
        [enc setBuffer:pmo_b offset:pmo_o atIndex:7];
        [enc setBuffer:sb->ws offset:0u atIndex:8];
        [enc setBuffer:sb->st_buf offset:0u atIndex:9];
        [enc setBytes:&dp length:sizeof dp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        porous_sum_p sp = {b_cnt * nc, 0u, 3u, 0u};
        enc_summary(enc, c, sb->dummy, pfo_b, pfo_o + (size_t)b_start * nc * 4u,
                    nil, 0u, sb->st_buf, sum_b, sum_o, sp);
    }
}

static bm_status dp_check_bufs(id<MTLDevice> dev,
                               const bm_porous_dual_poro_desc *d,
                               id<MTLBuffer> pfi_b, size_t pfi_o,
                               id<MTLBuffer> pmi_b, size_t pmi_o,
                               id<MTLBuffer> kf_b, size_t kf_o,
                               id<MTLBuffer> sf_b, size_t sf_o,
                               id<MTLBuffer> sm_b, size_t sm_o,
                               id<MTLBuffer> q_b, size_t q_o,
                               id<MTLBuffer> pfo_b, size_t pfo_o,
                               id<MTLBuffer> pmo_b, size_t pmo_o,
                               id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint64_t nb = (uint64_t)d->batch * d->nx * d->ny * 4ull;
    if (!check_range(pfi_b, dev, pfi_o, nb) ||
        !check_range(pmi_b, dev, pmi_o, nb) ||
        !check_range(kf_b, dev, kf_o, nb) ||
        !check_range(sf_b, dev, sf_o, nb) ||
        !check_range(sm_b, dev, sm_o, nb) ||
        (q_b && !check_range(q_b, dev, q_o, nb)) ||
        !check_range(pfo_b, dev, pfo_o, nb) ||
        !check_range(pmo_b, dev, pmo_o, nb) ||
        (sum_b &&
         !check_range(sum_b, dev, sum_o, BM_POROUS_SUMMARY_FLOATS * 4ull))) {
        return BM_ERR_ARG;
    }
    const porous_mtl_range outs[3] = {
        {pfo_b, pfo_o, nb},
        {pmo_b, pmo_o, nb},
        {sum_b, sum_o, sum_b ? BM_POROUS_SUMMARY_FLOATS * 4ull : 0ull}};
    const porous_mtl_range ins[6] = {{pfi_b, pfi_o, nb}, {pmi_b, pmi_o, nb},
                                     {kf_b, kf_o, nb},   {sf_b, sf_o, nb},
                                     {sm_b, sm_o, nb},   {q_b, q_o, q_b ? nb : 0ull}};
    if (check_mtl_overlaps(outs, 3u, ins, 6u)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gpu_porous_dual_poro_f32_encode(
    bm_gpu_porous *ctx, void *cb_v, const bm_porous_dual_poro_desc *desc,
    void *pf_in_buf, size_t pf_in_off, void *pm_in_buf, size_t pm_in_off,
    void *kf_buf, size_t kf_off, void *sf_buf, size_t sf_off, void *sm_buf,
    size_t sm_off, void *q_src_buf, size_t q_src_off, void *pf_out_buf,
    size_t pf_out_off, void *pm_out_buf, size_t pm_out_off, void *summary_buf,
    size_t summary_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_dual_poro_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> pfi_b = (__bridge id<MTLBuffer>)pf_in_buf;
        id<MTLBuffer> pmi_b = (__bridge id<MTLBuffer>)pm_in_buf;
        id<MTLBuffer> kf_b = (__bridge id<MTLBuffer>)kf_buf;
        id<MTLBuffer> sf_b = (__bridge id<MTLBuffer>)sf_buf;
        id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)sm_buf;
        id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)q_src_buf;
        id<MTLBuffer> pfo_b = (__bridge id<MTLBuffer>)pf_out_buf;
        id<MTLBuffer> pmo_b = (__bridge id<MTLBuffer>)pm_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        st = dp_check_bufs(ctx->dev, desc, pfi_b, pf_in_off, pmi_b, pm_in_off,
                           kf_b, kf_off, sf_b, sf_off, sm_b, sm_off, q_b,
                           q_src_off, pfo_b, pf_out_off, pmo_b, pm_out_off,
                           sum_b, summary_off);
        if (st != BM_OK) return st;
        BmPorousScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        dp_sc_b sb;
        if (!dp_prep_scratch(sc, ctx->dev, desc, desc->batch, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        dp_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->batch, pfi_b,
                       pf_in_off, pmi_b, pm_in_off, kf_b, kf_off, sf_b, sf_off,
                       sm_b, sm_off, q_b, q_src_off, pfo_b, pf_out_off, pmo_b,
                       pm_out_off, sum_b, summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_porous_dual_poro_f32(
    bm_gpu_porous *ctx, const bm_porous_dual_poro_desc *desc, void *pf_in_buf,
    void *pm_in_buf, void *kf_buf, void *sf_buf, void *sm_buf, void *q_src_buf,
    void *pf_out_buf, void *pm_out_buf, const bm_porous_params *params,
    bm_porous_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_dual_poro_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pfi_b = (__bridge id<MTLBuffer>)pf_in_buf;
        id<MTLBuffer> pmi_b = (__bridge id<MTLBuffer>)pm_in_buf;
        id<MTLBuffer> kf_b = (__bridge id<MTLBuffer>)kf_buf;
        id<MTLBuffer> sf_b = (__bridge id<MTLBuffer>)sf_buf;
        id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)sm_buf;
        id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)q_src_buf;
        id<MTLBuffer> pfo_b = (__bridge id<MTLBuffer>)pf_out_buf;
        id<MTLBuffer> pmo_b = (__bridge id<MTLBuffer>)pm_out_buf;
        st = dp_check_bufs(ctx->dev, desc, pfi_b, 0u, pmi_b, 0u, kf_b, 0u, sf_b,
                           0u, sm_b, 0u, q_b, 0u, pfo_b, 0u, pmo_b, 0u, nil,
                           0u);
        if (st != BM_OK) return st;

        const int any_priv = is_private_buf(pfi_b) || is_private_buf(pmi_b) ||
                             is_private_buf(kf_b) || is_private_buf(sf_b) ||
                             is_private_buf(sm_b) || is_private_buf(q_b) ||
                             is_private_buf(pfo_b) || is_private_buf(pmo_b);
        const uint64_t nc = (uint64_t)desc->nx * desc->ny;
        const uint64_t tot = nc * desc->batch;
        bm_porous_mode eff = ctx->mode;
        if (eff == BM_POROUS_AUTO) {
            eff = (!any_priv && tot * desc->n_steps < 524288ull) ? BM_POROUS_CPU
                                                                 : BM_POROUS_GPU;
        }
        if ((eff == BM_POROUS_CPU || eff == BM_POROUS_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_POROUS_CPU) {
            return bm_cpu_porous_dual_poro_f32(
                desc, (const float *)pfi_b.contents,
                (const float *)pmi_b.contents, (const float *)kf_b.contents,
                (const float *)sf_b.contents, (const float *)sm_b.contents,
                q_b ? (const float *)q_b.contents : NULL,
                (float *)pfo_b.contents, (float *)pmo_b.contents, params, info);
        }

        const uint64_t step = align128_step(nc * 4ull);
        uint32_t gpu_b = desc->batch;
        int want_ts = (info != NULL);
        int path = 2;
        const uint64_t key = mix_key(
            desc->batch, nc, desc->n_steps,
            (uint64_t)desc->ny | ((desc->k_mat_flow > 0.0f ? 1ull : 0ull) << 16));
        const double work = (double)tot * (double)desc->n_steps;

        if (eff == BM_POROUS_HETERO && desc->batch > step) {
            double frac = 0.82;
            pthread_mutex_lock(&ctx->cal_lock);
            path = hetero_select_locked(ctx, POROUS_OP_DUAL_PORO, key, &frac,
                                        &want_ts);
            pthread_mutex_unlock(&ctx->cal_lock);
            if (info != NULL) want_ts = 1;
            if (path == 1) {
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_porous_dual_poro_f32(
                    desc, (const float *)pfi_b.contents,
                    (const float *)pmi_b.contents, (const float *)kf_b.contents,
                    (const float *)sf_b.contents, (const float *)sm_b.contents,
                    q_b ? (const float *)q_b.contents : NULL,
                    (float *)pfo_b.contents, (float *)pmo_b.contents, params,
                    info);
                const uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->cal_lock);
                    hetero_record_cpu_locked(ctx, POROUS_OP_DUAL_PORO, key,
                                             work, t1 - t0);
                    pthread_mutex_unlock(&ctx->cal_lock);
                }
                return st;
            }
            if (path == 0) {
                gpu_b = (uint32_t)choose_gpu_items(desc->batch, frac, step);
                if (gpu_b == 0u || gpu_b >= desc->batch) {
                    gpu_b = desc->batch;
                    path = 2;
                }
            }
        }

        pthread_mutex_lock(&ctx->sync_lock);
        dp_sc_b sb;
        if (!dp_prep_scratch(ctx->sync_sc, ctx->dev, desc, gpu_b, &sb)) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        dp_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, gpu_b, pfi_b, 0u, pmi_b,
                       0u, kf_b, 0u, sf_b, 0u, sm_b, 0u, q_b, 0u, pfo_b, 0u,
                       pmo_b, 0u, nil, 0u);
        [enc endEncoding];

        const uint64_t tw0 = bm_cpu_now_ns();
        double gpu_ns = 0.0;
        bm_status cpu_st = BM_OK;
        uint64_t cpu_ns = 0ull;
        if (gpu_b < desc->batch) {
            uint64_t sig = 0ull;
            if (!want_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t tc0 = bm_cpu_now_ns();
            const uint32_t nt = resolve_threads(
                params, (uint64_t)(desc->batch - gpu_b) * nc * desc->n_steps);
            cpu_st = bm_porous_cpu_dual_poro_range(
                desc, (const float *)pfi_b.contents,
                (const float *)pmi_b.contents, (const float *)kf_b.contents,
                (const float *)sf_b.contents, (const float *)sm_b.contents,
                q_b ? (const float *)q_b.contents : NULL,
                (float *)pfo_b.contents, (float *)pmo_b.contents, gpu_b,
                desc->batch, nt);
            cpu_ns = bm_cpu_now_ns() - tc0;
            if (want_ts) {
                [cb waitUntilCompleted];
                st = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                                  : BM_ERR_GPU;
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            } else {
                st = wait_event_spin(ctx, sig);
                if (st != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
        } else {
            st = commit_and_wait_locked(ctx, cb, want_ts, &gpu_ns);
        }
        const uint64_t tw1 = bm_cpu_now_ns();
        const uint32_t gflags =
            st == BM_OK ? *(const uint32_t *)sb.st_buf.contents : 0u;
        pthread_mutex_unlock(&ctx->sync_lock);

        st = merge_err(st, merge_err(flags_status(gflags), cpu_st));
        if (st != BM_OK) return st;

        if (eff == BM_POROUS_HETERO && desc->batch > step) {
            pthread_mutex_lock(&ctx->cal_lock);
            if (path == 2) {
                hetero_record_gpu_locked(ctx, POROUS_OP_DUAL_PORO, key, work,
                                         tw1 - tw0);
            } else {
                hetero_record_split_locked(
                    ctx, POROUS_OP_DUAL_PORO, key, work,
                    (double)gpu_b / (double)desc->batch, (uint64_t)gpu_ns,
                    cpu_ns, tw1 - tw0, want_ts);
            }
            pthread_mutex_unlock(&ctx->cal_lock);
        }

        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_b;
            info->cpu_items = desc->batch - gpu_b;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                const float *pfo = (const float *)pfo_b.contents;
                const float *pmo = (const float *)pmo_b.contents;
                const float *sfa = (const float *)sf_b.contents;
                const float *sma = (const float *)sm_b.contents;
                const double ca = (double)desc->dx *
                                  (desc->ny > 1u ? (double)desc->dy : 1.0);
                double mass = 0.0, dpm = 0.0;
                for (size_t i = 0u; i < (size_t)tot; i++) {
                    mass += ((double)sfa[i] * pfo[i] + (double)sma[i] * pmo[i]) *
                            ca;
                    dpm += fabs((double)pfo[i] - (double)pmo[i]);
                }
                info->total_fluid_mass = mass;
                info->mean_dp_fm = dpm / (double)tot;
                host_vec_stats(pfo, (size_t)tot, &info->output_rms,
                               &info->output_peak);
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 5: 3D TVD Reactive Solute Plume Transport (GPU / Encode / HETERO)
// ---------------------------------------------------------------------------

typedef struct trans_sc_b {
    id<MTLBuffer> st_buf, dummy, ping, stage;
} trans_sc_b;

static int trans_prep_scratch(BmPorousScratch *sc, id<MTLDevice> dev,
                              const bm_porous_transport_desc *d,
                              trans_sc_b *out)
{
    const uint64_t nb = (uint64_t)d->nx * d->ny * d->nz * 4ull;
    const int ssprk2 = (d->flags & BM_POROUS_TRANS_SSPRK2) != 0u;
    const uint64_t pb = (d->n_steps > 1u || ssprk2) ? nb : 64ull;
    const uint64_t sb = ssprk2 ? nb : 64ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, pb) || !scratch_add(&tot, sb)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, PSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, PSC_S_DUMMY, 64ull);
    out->ping = ensure_priv(sc, dev, PSC_P_0, pb);
    out->stage = ensure_priv(sc, dev, PSC_P_1, sb);
    return out->st_buf && out->dummy && out->ping && out->stage;
}

static void trans_disp0(const bm_porous_transport_desc *d, float *dxx,
                        float *dyy, float *dzz)
{
    const float ax = fabsf(d->vx0), ay = fabsf(d->vy0), az = fabsf(d->vz0);
    float m = ax > ay ? ax : ay;
    if (az > m) m = az;
    if (m <= 0.0f) {
        *dxx = d->d_mol; *dyy = d->d_mol; *dzz = d->d_mol;
        return;
    }
    const float rx = ax / m, ry = ay / m, rz = az / m;
    const float spd = m * sqrtf(rx * rx + ry * ry + rz * rz);
    const float nx = d->vx0 / spd, ny = d->vy0 / spd, nz = d->vz0 / spd;
    const float nx2 = nx * nx, ny2 = ny * ny, nz2 = nz * nz;
    *dxx = d->d_mol + spd * (d->alpha_l * nx2 + d->alpha_t * (ny2 + nz2));
    *dyy = d->d_mol + spd * (d->alpha_l * ny2 + d->alpha_t * (nx2 + nz2));
    *dzz = d->d_mol + spd * (d->alpha_l * nz2 + d->alpha_t * (nx2 + ny2));
}

static void trans_dispatch_one(id<MTLComputeCommandEncoder> enc,
                               porous_gpu_cache *c, const trans_sc_b *sb,
                               porous_trans_p tp, id<MTLBuffer> cur_b,
                               size_t cur_o, id<MTLBuffer> base_b,
                               size_t base_o, id<MTLBuffer> vx_b, size_t vx_o,
                               id<MTLBuffer> vy_b, size_t vy_o,
                               id<MTLBuffer> vz_b, size_t vz_o,
                               id<MTLBuffer> src_b, size_t src_o,
                               id<MTLBuffer> dst_b, size_t dst_o)
{
    tp.has_base = base_b != nil ? 1u : 0u;
    if (vx_b == nil) {
        [enc setComputePipelineState:c->pso[K_TRANS_25D_UNIF]];
        [enc setBuffer:cur_b offset:cur_o atIndex:0];
        [enc setBuffer:(base_b ? base_b : sb->dummy) offset:(base_b ? base_o : 0u) atIndex:1];
        [enc setBuffer:(src_b ? src_b : sb->dummy) offset:(src_b ? src_o : 0u) atIndex:2];
        [enc setBuffer:dst_b offset:dst_o atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&tp length:sizeof tp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tp.nx, 16u),
                                              div_up_u32(tp.ny, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    } else {
        const uint32_t n_sub = (tp.z_hi - tp.z_lo) * tp.nx * tp.ny;
        [enc setComputePipelineState:c->pso[K_TRANS_3D_HET]];
        [enc setBuffer:cur_b offset:cur_o atIndex:0];
        [enc setBuffer:(base_b ? base_b : sb->dummy) offset:(base_b ? base_o : 0u) atIndex:1];
        [enc setBuffer:vx_b offset:vx_o atIndex:2];
        [enc setBuffer:vy_b offset:vy_o atIndex:3];
        [enc setBuffer:vz_b offset:vz_o atIndex:4];
        [enc setBuffer:(src_b ? src_b : sb->dummy) offset:(src_b ? src_o : 0u) atIndex:5];
        [enc setBuffer:dst_b offset:dst_o atIndex:6];
        [enc setBuffer:sb->st_buf offset:0u atIndex:7];
        [enc setBytes:&tp length:sizeof tp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(n_sub, POROUS_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
    }
}

static void trans_encode_core(id<MTLComputeCommandEncoder> enc,
                              porous_gpu_cache *c, const trans_sc_b *sb,
                              const bm_porous_transport_desc *d, uint32_t z_lo,
                              uint32_t z_hi, id<MTLBuffer> ci_b, size_t ci_o,
                              id<MTLBuffer> vx_b, size_t vx_o,
                              id<MTLBuffer> vy_b, size_t vy_o,
                              id<MTLBuffer> vz_b, size_t vz_o,
                              id<MTLBuffer> src_b, size_t src_o,
                              id<MTLBuffer> co_b, size_t co_o,
                              id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t n = d->nx * d->ny * d->nz;
    porous_trans_p tp;
    memset(&tp, 0, sizeof tp);
    tp.nx = d->nx; tp.ny = d->ny; tp.nz = d->nz;
    tp.z_lo = z_lo; tp.z_hi = z_hi;
    tp.limiter = (uint32_t)d->limiter;
    tp.sorption = (uint32_t)d->sorption;
    tp.bc = (uint32_t)d->bc;
    tp.has_v = vx_b != nil ? 1u : 0u;
    tp.has_src = src_b != nil ? 1u : 0u;
    tp.dt = d->dt; tp.dx = d->dx; tp.dy = d->dy; tp.dz = d->dz;
    tp.vx0 = d->vx0; tp.vy0 = d->vy0; tp.vz0 = d->vz0; tp.d_mol = d->d_mol;
    tp.alpha_l = d->alpha_l; tp.alpha_t = d->alpha_t;
    tp.kd_lin = d->kd_linear; tp.q_max = d->q_max;
    tp.k_lang = d->k_langmuir; tp.decay_lam = d->decay_lambda;
    tp.c_inlet = d->c_inlet;
    trans_disp0(d, &tp.dxx0, &tp.dyy0, &tp.dzz0);

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);
    uint32_t vtgs = div_up_u32(n, POROUS_TG);
    if (vtgs > POROUS_VAL_MAX_TGS) vtgs = POROUS_VAL_MAX_TGS;
    [enc setComputePipelineState:c->pso[K_TRANS_VAL]];
    [enc setBuffer:ci_b offset:ci_o atIndex:0];
    [enc setBuffer:(vx_b ? vx_b : sb->dummy) offset:(vx_b ? vx_o : 0u) atIndex:1];
    [enc setBuffer:(vy_b ? vy_b : sb->dummy) offset:(vy_b ? vy_o : 0u) atIndex:2];
    [enc setBuffer:(vz_b ? vz_b : sb->dummy) offset:(vz_b ? vz_o : 0u) atIndex:3];
    [enc setBuffer:(src_b ? src_b : sb->dummy) offset:(src_b ? src_o : 0u) atIndex:4];
    [enc setBuffer:sb->st_buf offset:0u atIndex:5];
    [enc setBytes:&tp length:sizeof tp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(vtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    const int ssprk2 = (d->flags & BM_POROUS_TRANS_SSPRK2) != 0u;
    id<MTLBuffer> cur_b = ci_b;
    size_t cur_o = ci_o;
    id<MTLBuffer> dst_b = (d->n_steps & 1u) ? co_b : sb->ping;
    size_t dst_o = (d->n_steps & 1u) ? co_o : 0u;

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        if (!ssprk2) {
            trans_dispatch_one(enc, c, sb, tp, cur_b, cur_o, nil, 0u, vx_b,
                               vx_o, vy_b, vy_o, vz_b, vz_o, src_b, src_o,
                               dst_b, dst_o);
            cur_b = dst_b; cur_o = dst_o;
            dst_b = (dst_b == co_b) ? sb->ping : co_b;
            dst_o = (dst_b == co_b) ? co_o : 0u;
        } else {
            trans_dispatch_one(enc, c, sb, tp, cur_b, cur_o, nil, 0u, vx_b,
                               vx_o, vy_b, vy_o, vz_b, vz_o, src_b, src_o,
                               sb->stage, 0u);
            trans_dispatch_one(enc, c, sb, tp, sb->stage, 0u, cur_b, cur_o,
                               vx_b, vx_o, vy_b, vy_o, vz_b, vz_o, src_b, src_o,
                               dst_b, dst_o);
            cur_b = dst_b; cur_o = dst_o;
            dst_b = (dst_b == co_b) ? sb->ping : co_b;
            dst_o = (dst_b == co_b) ? co_o : 0u;
        }
    }

    if (sum_b != nil) {
        porous_sum_p sp = {(z_hi - z_lo) * d->nx * d->ny, 0u, 4u, 0u};
        enc_summary(enc, c, sb->dummy, co_b,
                    co_o + (size_t)z_lo * d->nx * d->ny * 4u, nil, 0u,
                    sb->st_buf, sum_b, sum_o, sp);
    }
}

static bm_status trans_check_bufs(id<MTLDevice> dev,
                                  const bm_porous_transport_desc *d,
                                  id<MTLBuffer> ci_b, size_t ci_o,
                                  id<MTLBuffer> vx_b, size_t vx_o,
                                  id<MTLBuffer> vy_b, size_t vy_o,
                                  id<MTLBuffer> vz_b, size_t vz_o,
                                  id<MTLBuffer> src_b, size_t src_o,
                                  id<MTLBuffer> co_b, size_t co_o,
                                  id<MTLBuffer> sum_b, size_t sum_o)
{
    const int has_v = (vx_b != nil || vy_b != nil || vz_b != nil);
    if (has_v && (vx_b == nil || vy_b == nil || vz_b == nil)) return BM_ERR_ARG;
    const uint64_t nb = (uint64_t)d->nx * d->ny * d->nz * 4ull;
    if (!check_range(ci_b, dev, ci_o, nb) ||
        !check_range(co_b, dev, co_o, nb) ||
        (has_v && (!check_range(vx_b, dev, vx_o, nb) ||
                   !check_range(vy_b, dev, vy_o, nb) ||
                   !check_range(vz_b, dev, vz_o, nb))) ||
        (src_b && !check_range(src_b, dev, src_o, nb)) ||
        (sum_b &&
         !check_range(sum_b, dev, sum_o, BM_POROUS_SUMMARY_FLOATS * 4ull))) {
        return BM_ERR_ARG;
    }
    const porous_mtl_range outs[2] = {
        {co_b, co_o, nb},
        {sum_b, sum_o, sum_b ? BM_POROUS_SUMMARY_FLOATS * 4ull : 0ull}};
    const porous_mtl_range ins[5] = {{ci_b, ci_o, nb},
                                     {vx_b, vx_o, has_v ? nb : 0ull},
                                     {vy_b, vy_o, has_v ? nb : 0ull},
                                     {vz_b, vz_o, has_v ? nb : 0ull},
                                     {src_b, src_o, src_b ? nb : 0ull}};
    if (check_mtl_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gpu_porous_transport_f32_encode(
    bm_gpu_porous *ctx, void *cb_v, const bm_porous_transport_desc *desc,
    void *c_in_buf, size_t c_in_off, void *vx_in_buf, size_t vx_in_off,
    void *vy_in_buf, size_t vy_in_off, void *vz_in_buf, size_t vz_in_off,
    void *src_in_buf, size_t src_in_off, void *c_out_buf, size_t c_out_off,
    void *summary_buf, size_t summary_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_transport_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)c_in_buf;
        id<MTLBuffer> vx_b = (__bridge id<MTLBuffer>)vx_in_buf;
        id<MTLBuffer> vy_b = (__bridge id<MTLBuffer>)vy_in_buf;
        id<MTLBuffer> vz_b = (__bridge id<MTLBuffer>)vz_in_buf;
        id<MTLBuffer> src_b = (__bridge id<MTLBuffer>)src_in_buf;
        id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)c_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        st = trans_check_bufs(ctx->dev, desc, ci_b, c_in_off, vx_b, vx_in_off,
                              vy_b, vy_in_off, vz_b, vz_in_off, src_b,
                              src_in_off, co_b, c_out_off, sum_b, summary_off);
        if (st != BM_OK) return st;
        BmPorousScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        trans_sc_b sb;
        if (!trans_prep_scratch(sc, ctx->dev, desc, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        trans_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->nz, ci_b,
                          c_in_off, vx_b, vx_in_off, vy_b, vy_in_off, vz_b,
                          vz_in_off, src_b, src_in_off, co_b, c_out_off, sum_b,
                          summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_porous_transport_f32(
    bm_gpu_porous *ctx, const bm_porous_transport_desc *desc, void *c_in_buf,
    void *vx_in_buf, void *vy_in_buf, void *vz_in_buf, void *src_in_buf,
    void *c_out_buf, const bm_porous_params *params, bm_porous_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_transport_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)c_in_buf;
        id<MTLBuffer> vx_b = (__bridge id<MTLBuffer>)vx_in_buf;
        id<MTLBuffer> vy_b = (__bridge id<MTLBuffer>)vy_in_buf;
        id<MTLBuffer> vz_b = (__bridge id<MTLBuffer>)vz_in_buf;
        id<MTLBuffer> src_b = (__bridge id<MTLBuffer>)src_in_buf;
        id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)c_out_buf;
        st = trans_check_bufs(ctx->dev, desc, ci_b, 0u, vx_b, 0u, vy_b, 0u,
                              vz_b, 0u, src_b, 0u, co_b, 0u, nil, 0u);
        if (st != BM_OK) return st;
        const int any_priv = is_private_buf(ci_b) || is_private_buf(vx_b) ||
                             is_private_buf(vy_b) || is_private_buf(vz_b) ||
                             is_private_buf(src_b) || is_private_buf(co_b);
        const uint64_t n = (uint64_t)desc->nx * desc->ny * desc->nz;
        bm_porous_mode eff = ctx->mode;
        if (eff == BM_POROUS_AUTO) {
            eff = (!any_priv && n < 16384ull) ? BM_POROUS_CPU : BM_POROUS_GPU;
        }
        if ((eff == BM_POROUS_CPU || eff == BM_POROUS_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_POROUS_CPU) {
            return bm_cpu_porous_transport_f32(
                desc, (const float *)ci_b.contents,
                vx_b ? (const float *)vx_b.contents : NULL,
                vy_b ? (const float *)vy_b.contents : NULL,
                vz_b ? (const float *)vz_b.contents : NULL,
                src_b ? (const float *)src_b.contents : NULL,
                (float *)co_b.contents, params, info);
        }

        const int can_split = (eff == BM_POROUS_HETERO && desc->n_steps == 1u &&
                               (desc->flags & BM_POROUS_TRANS_SSPRK2) == 0u);
        const uint64_t step = align128_step((uint64_t)desc->nx * desc->ny * 4ull);
        uint32_t gpu_z = desc->nz;
        int want_ts = (info != NULL);
        int path = 2;
        const uint64_t key =
            mix_key(desc->nz, desc->ny, desc->nx,
                    ((uint64_t)desc->limiter << 4) | (uint64_t)desc->sorption);
        const double work = (double)n;

        if (can_split && desc->nz > step) {
            double frac = 0.85;
            pthread_mutex_lock(&ctx->cal_lock);
            path = hetero_select_locked(ctx, POROUS_OP_TRANSPORT, key, &frac,
                                        &want_ts);
            pthread_mutex_unlock(&ctx->cal_lock);
            if (info != NULL) want_ts = 1;
            if (path == 1) {
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_porous_transport_f32(
                    desc, (const float *)ci_b.contents,
                    vx_b ? (const float *)vx_b.contents : NULL,
                    vy_b ? (const float *)vy_b.contents : NULL,
                    vz_b ? (const float *)vz_b.contents : NULL,
                    src_b ? (const float *)src_b.contents : NULL,
                    (float *)co_b.contents, params, info);
                const uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->cal_lock);
                    hetero_record_cpu_locked(ctx, POROUS_OP_TRANSPORT, key,
                                             work, t1 - t0);
                    pthread_mutex_unlock(&ctx->cal_lock);
                }
                return st;
            }
            if (path == 0) {
                gpu_z = (uint32_t)choose_gpu_items(desc->nz, frac, step);
                if (gpu_z == 0u || gpu_z >= desc->nz) {
                    gpu_z = desc->nz;
                    path = 2;
                }
            }
        }

        if (gpu_z < desc->nz) {
            st = bm_porous_validate_transport(
                desc, (const float *)ci_b.contents,
                vx_b ? (const float *)vx_b.contents : NULL,
                vy_b ? (const float *)vy_b.contents : NULL,
                vz_b ? (const float *)vz_b.contents : NULL,
                src_b ? (const float *)src_b.contents : NULL);
            if (st != BM_OK) return st;
        }

        pthread_mutex_lock(&ctx->sync_lock);
        trans_sc_b sb;
        if (!trans_prep_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            return BM_ERR_METAL;
        }
        trans_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, gpu_z, ci_b, 0u, vx_b,
                          0u, vy_b, 0u, vz_b, 0u, src_b, 0u, co_b, 0u, nil, 0u);
        [enc endEncoding];

        const uint64_t tw0 = bm_cpu_now_ns();
        double gpu_ns = 0.0;
        bm_status cpu_st = BM_OK;
        uint64_t cpu_ns = 0ull;
        if (gpu_z < desc->nz) {
            uint64_t sig = 0ull;
            if (!want_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t tc0 = bm_cpu_now_ns();
            const uint32_t nt = resolve_threads(
                params, (uint64_t)(desc->nz - gpu_z) * desc->nx * desc->ny);
            cpu_st = bm_porous_cpu_transport_step_zrange(
                desc, (const float *)ci_b.contents,
                vx_b ? (const float *)vx_b.contents : NULL,
                vy_b ? (const float *)vy_b.contents : NULL,
                vz_b ? (const float *)vz_b.contents : NULL,
                src_b ? (const float *)src_b.contents : NULL,
                (float *)co_b.contents, gpu_z, desc->nz, nt);
            cpu_ns = bm_cpu_now_ns() - tc0;
            if (want_ts) {
                [cb waitUntilCompleted];
                st = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                                  : BM_ERR_GPU;
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            } else {
                st = wait_event_spin(ctx, sig);
                if (st != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
        } else {
            st = commit_and_wait_locked(ctx, cb, want_ts, &gpu_ns);
        }
        const uint64_t tw1 = bm_cpu_now_ns();
        const uint32_t gflags =
            st == BM_OK ? *(const uint32_t *)sb.st_buf.contents : 0u;
        pthread_mutex_unlock(&ctx->sync_lock);

        st = merge_err(st, merge_err(flags_status(gflags), cpu_st));
        if (st != BM_OK) return st;

        if (can_split && desc->nz > step) {
            pthread_mutex_lock(&ctx->cal_lock);
            if (path == 2) {
                hetero_record_gpu_locked(ctx, POROUS_OP_TRANSPORT, key, work,
                                         tw1 - tw0);
            } else {
                hetero_record_split_locked(
                    ctx, POROUS_OP_TRANSPORT, key, work,
                    (double)gpu_z / (double)desc->nz, (uint64_t)gpu_ns, cpu_ns,
                    tw1 - tw0, want_ts);
            }
            pthread_mutex_unlock(&ctx->cal_lock);
        }

        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items =
                (uint64_t)gpu_z * desc->nx * desc->ny * desc->n_steps;
            info->cpu_items =
                (uint64_t)(desc->nz - gpu_z) * desc->nx * desc->ny *
                desc->n_steps;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                const float *co = (const float *)co_b.contents;
                const double vol = (double)desc->dx * desc->dy * desc->dz;
                double mass = 0.0, mn = DBL_MAX, mx = -DBL_MAX;
                for (size_t i = 0u; i < (size_t)n; i++) {
                    const double cv = (double)co[i];
                    double mc = cv;
                    if (desc->sorption == BM_POROUS_SORP_LINEAR) {
                        mc = (1.0 + desc->kd_linear) * cv;
                    } else if (desc->q_max > 0.0f && desc->k_langmuir > 0.0f) {
                        mc = cv + (desc->q_max * desc->k_langmuir * cv) /
                                      (1.0 + desc->k_langmuir * cv);
                    }
                    mass += mc * vol;
                    if (cv < mn) mn = cv;
                    if (cv > mx) mx = cv;
                }
                info->solute_mass_total = mass;
                info->min_conc = mn;
                info->max_conc = mx;
                host_vec_stats(co, (size_t)n, &info->output_rms,
                               &info->output_peak);
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 6: Batched Peaceman Well Model & ES-MDA (GPU / Encode / HETERO)
// ---------------------------------------------------------------------------

typedef struct esmda_sc_b {
    id<MTLBuffer> st_buf, dummy, cw_buf, mbar_buf;
    id<MTLBuffer> df_buf, dd_buf, eps_buf, x_buf, cmd_buf, s_dev, q_dev;
} esmda_sc_b;

static int esmda_prep_scratch(BmPorousScratch *sc, id<MTLDevice> dev,
                              const bm_porous_esmda_desc *d, uint32_t b_cnt,
                              esmda_sc_b *out)
{
    const uint64_t M = d->n_params, Ne = d->n_ens, Nd = d->n_obs;
    const uint64_t cw_b = Nd * 4ull;
    const uint64_t mb_b = (uint64_t)b_cnt * M * 4ull;
    const uint64_t df_b = (uint64_t)b_cnt * Nd * Ne * 4ull;
    const uint64_t cmd_b =
        Nd > 64u ? ((uint64_t)b_cnt * M * Nd * 4ull) : 64ull;
    const uint64_t s_b =
        Nd > 64u ? ((uint64_t)b_cnt * Nd * Nd * 4ull) : 64ull;
    const int need_q =
        ((d->flags & BM_POROUS_ESMDA_EXACT_COV) != 0u && M + Nd + 1u < Ne);
    const uint64_t q_b = need_q ? ((uint64_t)b_cnt * M * Ne * 4ull) : 64ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, cw_b) || !scratch_add(&tot, mb_b) ||
        !scratch_add(&tot, df_b) || !scratch_add(&tot, df_b) ||
        !scratch_add(&tot, df_b) || !scratch_add(&tot, df_b) ||
        !scratch_add(&tot, cmd_b) || !scratch_add(&tot, s_b) ||
        !scratch_add(&tot, q_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, PSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, PSC_S_DUMMY, 64ull);
    out->cw_buf = ensure_priv(sc, dev, PSC_P_0, cw_b);
    out->mbar_buf = ensure_priv(sc, dev, PSC_P_1, mb_b);
    out->df_buf = ensure_priv(sc, dev, PSC_P_2, df_b);
    out->dd_buf = ensure_priv(sc, dev, PSC_P_3, df_b);
    out->eps_buf = ensure_priv(sc, dev, PSC_P_4, df_b);
    out->x_buf = ensure_priv(sc, dev, PSC_P_5, df_b);
    out->cmd_buf = ensure_priv(sc, dev, PSC_P_6, cmd_b);
    out->s_dev = ensure_priv(sc, dev, PSC_P_7, s_b);
    out->q_dev = ensure_priv(sc, dev, PSC_P_8, q_b);
    return out->st_buf && out->dummy && out->cw_buf && out->mbar_buf &&
           out->df_buf && out->dd_buf && out->eps_buf && out->x_buf &&
           out->cmd_buf && out->s_dev && out->q_dev;
}

static void esmda_encode_core(
    id<MTLComputeCommandEncoder> enc, porous_gpu_cache *c, const esmda_sc_b *sb,
    const bm_porous_esmda_desc *d, uint32_t b_start, uint32_t b_cnt,
    id<MTLBuffer> mi_b, size_t mi_o, id<MTLBuffer> dobs_b, size_t dobs_o,
    id<MTLBuffer> ostd_b, size_t ostd_o, id<MTLBuffer> al_b, size_t al_o,
    id<MTLBuffer> wc_b, size_t wc_o, id<MTLBuffer> wg_b, size_t wg_o,
    id<MTLBuffer> hm_b, size_t hm_o, id<MTLBuffer> mo_b, size_t mo_o,
    id<MTLBuffer> do_b, size_t do_o, id<MTLBuffer> r0_b, size_t r0_o,
    id<MTLBuffer> mis_b, size_t mis_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t M = d->n_params, Ne = d->n_ens, Nd = d->n_obs,
                   Na = d->n_assim;
    const uint32_t base_mask =
        (al_b ? 1u : 0u) | (r0_b ? 2u : 0u) | (mis_b ? 4u : 0u) |
        ((d->flags & BM_POROUS_ESMDA_EXACT_COV) ? 8u : 0u) |
        (((mo_o & 15u) == 0u) ? 64u : 0u) |
        (((mi_o & 15u) == 0u) ? 128u : 0u);

    porous_esmda_p ep;
    memset(&ep, 0, sizeof ep);
    ep.batch = b_cnt; ep.b_start = b_start;
    ep.M = M; ep.Ne = Ne; ep.Nd = Nd; ep.Na = Na;
    ep.obs_mode = (uint32_t)d->obs_mode;
    ep.seed_lo = d->seed_lo; ep.seed_hi = d->seed_hi;
    ep.mask = base_mask;
    ep.k_ref = d->k_ref; ep.mu = d->mu;
    ep.inv_nm1 = 1.0f / (float)(Ne - 1u);
    ep.alpha_def = (float)Na;

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    // 1. Validate inputs, compute Peaceman r0/cw, and copy m_in -> m_out
    const uint32_t mn = M * Ne;
    const uint32_t v_elems =
        (((base_mask & 192u) == 192u) && ((mn & 3u) == 0u)) ? ((b_cnt * mn) >> 2u)
                                                            : (b_cnt * mn);
    uint32_t vtgs = div_up_u32(v_elems, POROUS_TG);
    if (vtgs > 4096u) vtgs = 4096u;
    if (vtgs == 0u) vtgs = 1u;
    [enc setComputePipelineState:c->pso[K_ESMDA_VAL_COPY]];
    [enc setBuffer:mi_b offset:mi_o atIndex:0];
    [enc setBuffer:dobs_b offset:dobs_o atIndex:1];
    [enc setBuffer:ostd_b offset:ostd_o atIndex:2];
    [enc setBuffer:(al_b ? al_b : sb->dummy) offset:(al_b ? al_o : 0u) atIndex:3];
    [enc setBuffer:(wc_b ? wc_b : sb->dummy) offset:(wc_b ? wc_o : 0u) atIndex:4];
    [enc setBuffer:(wg_b ? wg_b : sb->dummy) offset:(wg_b ? wg_o : 0u) atIndex:5];
    [enc setBuffer:(hm_b ? hm_b : sb->dummy) offset:(hm_b ? hm_o : 0u) atIndex:6];
    [enc setBuffer:mo_b offset:mo_o atIndex:7];
    [enc setBuffer:sb->cw_buf offset:0u atIndex:8];
    [enc setBuffer:(r0_b ? r0_b : sb->dummy) offset:(r0_b ? r0_o : 0u) atIndex:9];
    [enc setBuffer:sb->st_buf offset:0u atIndex:10];
    [enc setBytes:&ep length:sizeof ep atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(vtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

    const uint32_t df_tgs = div_up_u32(b_cnt * Nd * Ne, POROUS_TG);
    const uint32_t mb_tgs = div_up_u32(b_cnt * M * 32u, POROUS_TG);

    for (uint32_t k = 0u; k < Na; k++) {
        ep.step_k = k;
        ep.mask = base_mask;

        // 2a. Forward observation evaluation D_f -> sb->df_buf
        if (d->obs_mode == BM_POROUS_ESMDA_PEACEMAN) {
            [enc setComputePipelineState:c->pso[K_ESMDA_PEACEMAN_DF]];
            [enc setBuffer:mo_b offset:mo_o atIndex:0];
            [enc setBuffer:wc_b offset:wc_o atIndex:1];
            [enc setBuffer:sb->cw_buf offset:0u atIndex:2];
            [enc setBuffer:sb->df_buf offset:0u atIndex:3];
            [enc setBuffer:sb->st_buf offset:0u atIndex:4];
            [enc setBytes:&ep length:sizeof ep atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(df_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[K_ESMDA_LIN_DF_MMA]];
            [enc setBuffer:hm_b offset:hm_o atIndex:0];
            [enc setBuffer:mo_b offset:mo_o atIndex:1];
            [enc setBuffer:sb->df_buf offset:0u atIndex:2];
            [enc setBuffer:sb->st_buf offset:0u atIndex:3];
            [enc setBytes:&ep length:sizeof ep atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(Ne, 64u),
                                                  div_up_u32(Nd, 32u), b_cnt)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }

        // 2b. Parameter row means m_bar[b_cnt, M]
        [enc setComputePipelineState:c->pso[K_ESMDA_MBAR]];
        [enc setBuffer:mo_b offset:mo_o atIndex:0];
        [enc setBuffer:sb->mbar_buf offset:0u atIndex:1];
        [enc setBuffer:sb->st_buf offset:0u atIndex:2];
        [enc setBytes:&ep length:sizeof ep atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(mb_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];

        // 2c. Per-batch SRAM Cholesky + Philox4x32-10 + X = S^{-1} Y
        [enc setComputePipelineState:c->pso[K_ESMDA_CHOL_SOLVE]];
        [enc setBuffer:mo_b offset:mo_o atIndex:0];
        [enc setBuffer:sb->mbar_buf offset:0u atIndex:1];
        [enc setBuffer:sb->df_buf offset:0u atIndex:2];
        [enc setBuffer:dobs_b offset:dobs_o atIndex:3];
        [enc setBuffer:ostd_b offset:ostd_o atIndex:4];
        [enc setBuffer:(al_b ? al_b : sb->dummy) offset:(al_b ? al_o : 0u) atIndex:5];
        [enc setBuffer:sb->dd_buf offset:0u atIndex:6];
        [enc setBuffer:sb->eps_buf offset:0u atIndex:7];
        [enc setBuffer:sb->x_buf offset:0u atIndex:8];
        [enc setBuffer:sb->s_dev offset:0u atIndex:9];
        [enc setBuffer:sb->q_dev offset:0u atIndex:10];
        [enc setBuffer:(mis_b ? mis_b : sb->dummy) offset:(mis_b ? mis_o : 0u) atIndex:11];
        [enc setBuffer:sb->st_buf offset:0u atIndex:12];
        [enc setBytes:&ep length:sizeof ep atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        // 2d+2e. Fused zero-C_MD update when Nd <= 64, two-stage MMA otherwise
        if (Nd <= 64u) {
            [enc setComputePipelineState:c->pso[K_ESMDA_FUSED_UPD_MMA]];
            [enc setBuffer:mo_b offset:mo_o atIndex:0];
            [enc setBuffer:sb->mbar_buf offset:0u atIndex:1];
            [enc setBuffer:sb->dd_buf offset:0u atIndex:2];
            [enc setBuffer:sb->x_buf offset:0u atIndex:3];
            [enc setBuffer:sb->st_buf offset:0u atIndex:4];
            [enc setBytes:&ep length:sizeof ep atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1u, div_up_u32(M, 32u), b_cnt)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[K_ESMDA_CMD_MMA]];
            [enc setBuffer:mo_b offset:mo_o atIndex:0];
            [enc setBuffer:sb->mbar_buf offset:0u atIndex:1];
            [enc setBuffer:sb->dd_buf offset:0u atIndex:2];
            [enc setBuffer:sb->cmd_buf offset:0u atIndex:3];
            [enc setBuffer:sb->st_buf offset:0u atIndex:4];
            [enc setBytes:&ep length:sizeof ep atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(Nd, 64u),
                                                  div_up_u32(M, 64u), b_cnt)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_ESMDA_UPD_MMA]];
            [enc setBuffer:sb->cmd_buf offset:0u atIndex:0];
            [enc setBuffer:sb->x_buf offset:0u atIndex:1];
            [enc setBuffer:mo_b offset:mo_o atIndex:2];
            [enc setBuffer:sb->st_buf offset:0u atIndex:3];
            [enc setBytes:&ep length:sizeof ep atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(Ne, 64u),
                                                  div_up_u32(M, 64u), b_cnt)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    }

    // 3. Final posterior forward evaluation for d_out and/or misfit_out[Na]
    if (do_b != nil || mis_b != nil) {
        ep.step_k = Na;
        ep.mask = base_mask | (do_b ? 16u : 0u);
        id<MTLBuffer> df_dst = do_b ? do_b : sb->df_buf;
        size_t df_dst_o = do_b ? do_o : 0u;
        if (d->obs_mode == BM_POROUS_ESMDA_PEACEMAN) {
            [enc setComputePipelineState:c->pso[K_ESMDA_PEACEMAN_DF]];
            [enc setBuffer:mo_b offset:mo_o atIndex:0];
            [enc setBuffer:wc_b offset:wc_o atIndex:1];
            [enc setBuffer:sb->cw_buf offset:0u atIndex:2];
            [enc setBuffer:df_dst offset:df_dst_o atIndex:3];
            [enc setBuffer:sb->st_buf offset:0u atIndex:4];
            [enc setBytes:&ep length:sizeof ep atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(df_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(POROUS_TG, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[K_ESMDA_LIN_DF_MMA]];
            [enc setBuffer:hm_b offset:hm_o atIndex:0];
            [enc setBuffer:mo_b offset:mo_o atIndex:1];
            [enc setBuffer:df_dst offset:df_dst_o atIndex:2];
            [enc setBuffer:sb->st_buf offset:0u atIndex:3];
            [enc setBytes:&ep length:sizeof ep atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(Ne, 64u),
                                                  div_up_u32(Nd, 32u), b_cnt)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        if (mis_b != nil) {
            ep.mask = base_mask | 32u;
            [enc setComputePipelineState:c->pso[K_ESMDA_CHOL_SOLVE]];
            [enc setBuffer:mo_b offset:mo_o atIndex:0];
            [enc setBuffer:sb->mbar_buf offset:0u atIndex:1];
            [enc setBuffer:df_dst offset:(do_b ? (do_o + (size_t)b_start * Nd * Ne * 4u) : 0u) atIndex:2];
            [enc setBuffer:dobs_b offset:dobs_o atIndex:3];
            [enc setBuffer:ostd_b offset:ostd_o atIndex:4];
            [enc setBuffer:(al_b ? al_b : sb->dummy) offset:(al_b ? al_o : 0u) atIndex:5];
            [enc setBuffer:sb->dd_buf offset:0u atIndex:6];
            [enc setBuffer:sb->eps_buf offset:0u atIndex:7];
            [enc setBuffer:sb->x_buf offset:0u atIndex:8];
            [enc setBuffer:sb->s_dev offset:0u atIndex:9];
            [enc setBuffer:sb->q_dev offset:0u atIndex:10];
            [enc setBuffer:mis_b offset:mis_o atIndex:11];
            [enc setBuffer:sb->st_buf offset:0u atIndex:12];
            [enc setBytes:&ep length:sizeof ep atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    }

    if (sum_b != nil) {
        porous_sum_p sp = {b_cnt * M * Ne, 0u, 5u, 0u};
        enc_summary(enc, c, sb->dummy, mo_b,
                    mo_o + (size_t)b_start * M * Ne * 4u, nil, 0u, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

static bm_status esmda_check_bufs(
    id<MTLDevice> dev, const bm_porous_esmda_desc *d, id<MTLBuffer> mi_b,
    size_t mi_o, id<MTLBuffer> dobs_b, size_t dobs_o, id<MTLBuffer> ostd_b,
    size_t ostd_o, id<MTLBuffer> al_b, size_t al_o, id<MTLBuffer> wc_b,
    size_t wc_o, id<MTLBuffer> wg_b, size_t wg_o, id<MTLBuffer> hm_b,
    size_t hm_o, id<MTLBuffer> mo_b, size_t mo_o, id<MTLBuffer> do_b,
    size_t do_o, id<MTLBuffer> r0_b, size_t r0_o, id<MTLBuffer> mis_b,
    size_t mis_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint64_t mb = (uint64_t)d->batch * d->n_params * d->n_ens * 4ull;
    const uint64_t ob = (uint64_t)d->batch * d->n_obs * 4ull;
    const uint64_t db = (uint64_t)d->batch * d->n_obs * d->n_ens * 4ull;
    const uint64_t r0b = (uint64_t)d->n_obs * 4ull;
    const uint64_t msb = (uint64_t)d->batch * (d->n_assim + 1u) * 4ull;
    const uint64_t ab = (uint64_t)d->n_assim * 4ull;
    const uint64_t wcb = (uint64_t)d->n_obs * 4ull;
    const uint64_t wgb =
        (uint64_t)d->n_obs * BM_POROUS_WELL_GEOM_STRIDE * 4ull;
    const uint64_t hmb = (uint64_t)d->n_obs * d->n_params * 4ull;
    const int is_pm = (d->obs_mode == BM_POROUS_ESMDA_PEACEMAN);

    if (!check_range(mi_b, dev, mi_o, mb) ||
        !check_range(dobs_b, dev, dobs_o, ob) ||
        !check_range(ostd_b, dev, ostd_o, ob) ||
        (al_b && !check_range(al_b, dev, al_o, ab)) ||
        (is_pm && (!check_range(wc_b, dev, wc_o, wcb) ||
                   !check_range(wg_b, dev, wg_o, wgb))) ||
        (!is_pm && !check_range(hm_b, dev, hm_o, hmb)) ||
        !check_range(mo_b, dev, mo_o, mb) ||
        (do_b && !check_range(do_b, dev, do_o, db)) ||
        (r0_b && !check_range(r0_b, dev, r0_o, r0b)) ||
        (mis_b && !check_range(mis_b, dev, mis_o, msb)) ||
        (sum_b &&
         !check_range(sum_b, dev, sum_o, BM_POROUS_SUMMARY_FLOATS * 4ull))) {
        return BM_ERR_ARG;
    }
    const porous_mtl_range outs[5] = {
        {mo_b, mo_o, mb},
        {do_b, do_o, do_b ? db : 0ull},
        {r0_b, r0_o, r0_b ? r0b : 0ull},
        {mis_b, mis_o, mis_b ? msb : 0ull},
        {sum_b, sum_o, sum_b ? BM_POROUS_SUMMARY_FLOATS * 4ull : 0ull}};
    const porous_mtl_range ins[7] = {{mi_b, mi_o, mb},
                                     {dobs_b, dobs_o, ob},
                                     {ostd_b, ostd_o, ob},
                                     {al_b, al_o, al_b ? ab : 0ull},
                                     {wc_b, wc_o, is_pm ? wcb : 0ull},
                                     {wg_b, wg_o, is_pm ? wgb : 0ull},
                                     {hm_b, hm_o, !is_pm ? hmb : 0ull}};
    if (check_mtl_overlaps(outs, 5u, ins, 7u)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_gpu_porous_esmda_f32_encode(
    bm_gpu_porous *ctx, void *cb_v, const bm_porous_esmda_desc *desc,
    void *m_in_buf, size_t m_in_off, void *d_obs_buf, size_t d_obs_off,
    void *obs_std_buf, size_t obs_std_off, void *alpha_buf, size_t alpha_off,
    void *well_cell_buf, size_t well_cell_off, void *well_geom_buf,
    size_t well_geom_off, void *obs_mat_buf, size_t obs_mat_off,
    void *m_out_buf, size_t m_out_off, void *d_out_buf, size_t d_out_off,
    void *r0_out_buf, size_t r0_out_off, void *misfit_out_buf,
    size_t misfit_out_off, void *summary_buf, size_t summary_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_esmda_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> mi_b = (__bridge id<MTLBuffer>)m_in_buf;
        id<MTLBuffer> dobs_b = (__bridge id<MTLBuffer>)d_obs_buf;
        id<MTLBuffer> ostd_b = (__bridge id<MTLBuffer>)obs_std_buf;
        id<MTLBuffer> al_b = (__bridge id<MTLBuffer>)alpha_buf;
        id<MTLBuffer> wc_b = (__bridge id<MTLBuffer>)well_cell_buf;
        id<MTLBuffer> wg_b = (__bridge id<MTLBuffer>)well_geom_buf;
        id<MTLBuffer> hm_b = (__bridge id<MTLBuffer>)obs_mat_buf;
        id<MTLBuffer> mo_b = (__bridge id<MTLBuffer>)m_out_buf;
        id<MTLBuffer> do_b = (__bridge id<MTLBuffer>)d_out_buf;
        id<MTLBuffer> r0_b = (__bridge id<MTLBuffer>)r0_out_buf;
        id<MTLBuffer> mis_b = (__bridge id<MTLBuffer>)misfit_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        st = esmda_check_bufs(ctx->dev, desc, mi_b, m_in_off, dobs_b, d_obs_off,
                              ostd_b, obs_std_off, al_b, alpha_off, wc_b,
                              well_cell_off, wg_b, well_geom_off, hm_b,
                              obs_mat_off, mo_b, m_out_off, do_b, d_out_off,
                              r0_b, r0_out_off, mis_b, misfit_out_off, sum_b,
                              summary_off);
        if (st != BM_OK) return st;
        BmPorousScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        esmda_sc_b sb;
        if (!esmda_prep_scratch(sc, ctx->dev, desc, desc->batch, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        esmda_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->batch, mi_b,
                          m_in_off, dobs_b, d_obs_off, ostd_b, obs_std_off,
                          al_b, alpha_off, wc_b, well_cell_off, wg_b,
                          well_geom_off, hm_b, obs_mat_off, mo_b, m_out_off,
                          do_b, d_out_off, r0_b, r0_out_off, mis_b,
                          misfit_out_off, sum_b, summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_porous_esmda_f32(
    bm_gpu_porous *ctx, const bm_porous_esmda_desc *desc, void *m_in_buf,
    void *d_obs_buf, void *obs_std_buf, void *alpha_buf, void *well_cell_buf,
    void *well_geom_buf, void *obs_mat_buf, void *m_out_buf, void *d_out_buf,
    void *r0_out_buf, void *misfit_out_buf, const bm_porous_params *params,
    bm_porous_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_esmda_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> mi_b = (__bridge id<MTLBuffer>)m_in_buf;
        id<MTLBuffer> dobs_b = (__bridge id<MTLBuffer>)d_obs_buf;
        id<MTLBuffer> ostd_b = (__bridge id<MTLBuffer>)obs_std_buf;
        id<MTLBuffer> al_b = (__bridge id<MTLBuffer>)alpha_buf;
        id<MTLBuffer> wc_b = (__bridge id<MTLBuffer>)well_cell_buf;
        id<MTLBuffer> wg_b = (__bridge id<MTLBuffer>)well_geom_buf;
        id<MTLBuffer> hm_b = (__bridge id<MTLBuffer>)obs_mat_buf;
        id<MTLBuffer> mo_b = (__bridge id<MTLBuffer>)m_out_buf;
        id<MTLBuffer> do_b = (__bridge id<MTLBuffer>)d_out_buf;
        id<MTLBuffer> r0_b = (__bridge id<MTLBuffer>)r0_out_buf;
        id<MTLBuffer> mis_b = (__bridge id<MTLBuffer>)misfit_out_buf;

        st = esmda_check_bufs(ctx->dev, desc, mi_b, 0u, dobs_b, 0u, ostd_b, 0u,
                              al_b, 0u, wc_b, 0u, wg_b, 0u, hm_b, 0u, mo_b, 0u,
                              do_b, 0u, r0_b, 0u, mis_b, 0u, nil, 0u);
        if (st != BM_OK) return st;

        const int is_pm = (desc->obs_mode == BM_POROUS_ESMDA_PEACEMAN);
        const int any_priv =
            is_private_buf(mi_b) || is_private_buf(dobs_b) ||
            is_private_buf(ostd_b) || is_private_buf(al_b) ||
            (is_pm && (is_private_buf(wc_b) || is_private_buf(wg_b))) ||
            (!is_pm && is_private_buf(hm_b)) || is_private_buf(mo_b) ||
            is_private_buf(do_b) || is_private_buf(r0_b) ||
            is_private_buf(mis_b);
        const uint64_t mn = (uint64_t)desc->n_params * desc->n_ens;
        const uint64_t work_u =
            (uint64_t)desc->batch * mn * desc->n_obs * desc->n_assim;
        bm_porous_mode eff = ctx->mode;
        if (eff == BM_POROUS_AUTO) {
            eff = (!any_priv && work_u < (1ull << 24)) ? BM_POROUS_CPU
                                                       : BM_POROUS_GPU;
        }
        if ((eff == BM_POROUS_CPU || eff == BM_POROUS_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_POROUS_CPU) {
            return bm_cpu_porous_esmda_f32(
                desc, (const float *)mi_b.contents,
                (const float *)dobs_b.contents, (const float *)ostd_b.contents,
                al_b ? (const float *)al_b.contents : NULL,
                is_pm ? (const uint32_t *)wc_b.contents : NULL,
                is_pm ? (const float *)wg_b.contents : NULL,
                !is_pm ? (const float *)hm_b.contents : NULL,
                (float *)mo_b.contents, do_b ? (float *)do_b.contents : NULL,
                r0_b ? (float *)r0_b.contents : NULL,
                mis_b ? (float *)mis_b.contents : NULL, params, info);
        }

        // Strict 128B cache-line disjoint step across large output buffers
        // (tiny misfit_out [batch, n_assim+1] is staged into a private host
        // buffer for the CPU tail and copied after GPU completion).
        uint64_t step = align128_step(mn * 4ull);
        if (do_b != nil) {
            const uint64_t sd =
                align128_step((uint64_t)desc->n_obs * desc->n_ens * 4ull);
            step = (step / gcd_u64(step, sd)) * sd;
        }

        uint32_t gpu_b = desc->batch;
        int want_ts = (info != NULL);
        int path = 2;
        const uint64_t key = mix_key(
            desc->batch, desc->n_params,
            ((uint64_t)desc->n_ens << 16) | desc->n_obs,
            ((uint64_t)desc->n_assim << 8) | (uint64_t)desc->obs_mode);
        const double work = (double)work_u;

        if (eff == BM_POROUS_HETERO && desc->batch > step) {
            double frac = 0.66;
            pthread_mutex_lock(&ctx->cal_lock);
            path = hetero_select_locked(ctx, POROUS_OP_ESMDA, key, &frac,
                                        &want_ts);
            pthread_mutex_unlock(&ctx->cal_lock);
            if (info != NULL) want_ts = 1;
            if (path == 1) {
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_porous_esmda_f32(
                    desc, (const float *)mi_b.contents,
                    (const float *)dobs_b.contents,
                    (const float *)ostd_b.contents,
                    al_b ? (const float *)al_b.contents : NULL,
                    is_pm ? (const uint32_t *)wc_b.contents : NULL,
                    is_pm ? (const float *)wg_b.contents : NULL,
                    !is_pm ? (const float *)hm_b.contents : NULL,
                    (float *)mo_b.contents,
                    do_b ? (float *)do_b.contents : NULL,
                    r0_b ? (float *)r0_b.contents : NULL,
                    mis_b ? (float *)mis_b.contents : NULL, params, info);
                const uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->cal_lock);
                    hetero_record_cpu_locked(ctx, POROUS_OP_ESMDA, key, work,
                                             t1 - t0);
                    pthread_mutex_unlock(&ctx->cal_lock);
                }
                return st;
            }
            if (path == 0) {
                gpu_b = (uint32_t)choose_gpu_items(desc->batch, frac, step);
                if (gpu_b == 0u || gpu_b >= desc->batch) {
                    gpu_b = desc->batch;
                    path = 2;
                }
            }
        }

        float cpu_mis_stack[512];
        float *cpu_mis_heap = NULL;
        float *cpu_mis_ptr = NULL;
        const size_t mis_tot = (size_t)desc->batch * (desc->n_assim + 1u);
        if (gpu_b < desc->batch && mis_b != nil) {
            if (mis_tot <= 512u) {
                cpu_mis_ptr = cpu_mis_stack;
            } else {
                cpu_mis_heap = (float *)malloc(mis_tot * sizeof(float));
                if (cpu_mis_heap == NULL) return BM_ERR_MEMORY;
                cpu_mis_ptr = cpu_mis_heap;
            }
        }

        pthread_mutex_lock(&ctx->sync_lock);
        esmda_sc_b sb;
        if (!esmda_prep_scratch(ctx->sync_sc, ctx->dev, desc, gpu_b, &sb)) {
            pthread_mutex_unlock(&ctx->sync_lock);
            free(cpu_mis_heap);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            free(cpu_mis_heap);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->sync_lock);
            free(cpu_mis_heap);
            return BM_ERR_METAL;
        }
        esmda_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, gpu_b, mi_b, 0u,
                          dobs_b, 0u, ostd_b, 0u, al_b, 0u, wc_b, 0u, wg_b, 0u,
                          hm_b, 0u, mo_b, 0u, do_b, 0u, r0_b, 0u, mis_b, 0u,
                          nil, 0u);
        [enc endEncoding];

        const uint64_t tw0 = bm_cpu_now_ns();
        double gpu_ns = 0.0;
        bm_status cpu_st = BM_OK;
        uint64_t cpu_ns = 0ull;
        double cpu_pr = 0.0, cpu_po = 0.0;
        if (gpu_b < desc->batch) {
            uint64_t sig = 0ull;
            if (!want_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t tc0 = bm_cpu_now_ns();
            const uint32_t nt = resolve_threads(
                params, (uint64_t)(desc->batch - gpu_b) * mn * desc->n_obs);
            cpu_st = bm_porous_cpu_esmda_range(
                desc, (const float *)mi_b.contents,
                (const float *)dobs_b.contents, (const float *)ostd_b.contents,
                al_b ? (const float *)al_b.contents : NULL,
                is_pm ? (const uint32_t *)wc_b.contents : NULL,
                is_pm ? (const float *)wg_b.contents : NULL,
                !is_pm ? (const float *)hm_b.contents : NULL,
                (float *)mo_b.contents, do_b ? (float *)do_b.contents : NULL,
                NULL, cpu_mis_ptr, gpu_b, desc->batch, nt,
                info ? &cpu_pr : NULL, info ? &cpu_po : NULL);
            cpu_ns = bm_cpu_now_ns() - tc0;
            if (want_ts) {
                [cb waitUntilCompleted];
                st = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                                  : BM_ERR_GPU;
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            } else {
                st = wait_event_spin(ctx, sig);
                if (st != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
        } else {
            st = commit_and_wait_locked(ctx, cb, want_ts, &gpu_ns);
        }
        const uint64_t tw1 = bm_cpu_now_ns();
        const uint32_t gflags =
            st == BM_OK ? *(const uint32_t *)sb.st_buf.contents : 0u;
        pthread_mutex_unlock(&ctx->sync_lock);

        st = merge_err(st, merge_err(flags_status(gflags), cpu_st));
        if (st == BM_OK && cpu_mis_ptr != NULL) {
            const size_t off_m = (size_t)gpu_b * (desc->n_assim + 1u);
            memcpy((float *)mis_b.contents + off_m, cpu_mis_ptr + off_m,
                   (mis_tot - off_m) * sizeof(float));
        }
        free(cpu_mis_heap);
        if (st != BM_OK) return st;

        if (eff == BM_POROUS_HETERO && desc->batch > step) {
            pthread_mutex_lock(&ctx->cal_lock);
            if (path == 2) {
                hetero_record_gpu_locked(ctx, POROUS_OP_ESMDA, key, work,
                                         tw1 - tw0);
            } else {
                hetero_record_split_locked(
                    ctx, POROUS_OP_ESMDA, key, work,
                    (double)gpu_b / (double)desc->batch, (uint64_t)gpu_ns,
                    cpu_ns, tw1 - tw0, want_ts);
            }
            pthread_mutex_unlock(&ctx->cal_lock);
        }

        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_b;
            info->cpu_items = desc->batch - gpu_b;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                host_vec_stats((const float *)mo_b.contents,
                               (size_t)(mn * desc->batch), &info->output_rms,
                               &info->output_peak);
                if (mis_b != nil) {
                    const float *ms = (const float *)mis_b.contents;
                    double pr = 0.0, po = 0.0;
                    const uint32_t st_s = desc->n_assim + 1u;
                    for (uint32_t b = 0u; b < desc->batch; b++) {
                        pr += (double)ms[b * st_s];
                        po += (double)ms[b * st_s + desc->n_assim];
                    }
                    info->prior_misfit = pr / (double)desc->batch;
                    info->posterior_misfit = po / (double)desc->batch;
                } else if (gpu_b < desc->batch) {
                    info->prior_misfit = cpu_pr;
                    info->posterior_misfit = cpu_po;
                }
            }
        }
        return BM_OK;
    }
}
