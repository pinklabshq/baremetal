// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/lattice.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden helpers from src/cpu_lattice.c: double-precision acceptance tables
// and the replica-range CPU kernels that BM_LATTICE_HETERO runs alongside the
// GPU on unified memory.
HIDDEN int bm_lattice_check_beta_field(const float *beta, const float *field,
                                       uint32_t r_begin, uint32_t r_end);
HIDDEN void bm_lattice_spin_table(const bm_lattice_ising_desc *d, float beta,
                                  float field, uint32_t *tbl);
HIDDEN void bm_lattice_potts_phi(uint32_t q, double *cs, double *sn);
HIDDEN void bm_lattice_vec_coupling(float coupling, float beta, float field,
                                    float out[4]);
HIDDEN bm_status bm_cpu_lattice_ising_range_f32(
    const bm_lattice_ising_desc *d, const int8_t *spins_in, int8_t *spins_out,
    const float *beta, const float *field, float *obs_out, uint32_t r_begin,
    uint32_t r_end, uint32_t nt, double *sum_e, double *sum_m);
HIDDEN bm_status bm_cpu_lattice_heisenberg_range_f32(
    const bm_lattice_heisenberg_desc *d, const float *spins_in,
    float *spins_out, const float *beta, const float *field, float *obs_out,
    uint32_t r_begin, uint32_t r_end, uint32_t nt, double *sum_e,
    double *sum_m);
HIDDEN bm_status bm_cpu_lattice_gauge_range_f32(
    int su3, const bm_lattice_gauge_desc *d, const float *links_in,
    float *links_out, const float *beta, float *obs_out, uint32_t r_begin,
    uint32_t r_end, uint32_t nt, double *sum_e, double *sum_m);
HIDDEN uint64_t bm_lattice_config_bytes(const bm_lattice_measure_desc *d);
HIDDEN bm_status bm_cpu_lattice_measure_range_f32(
    const bm_lattice_measure_desc *d, const void *config, const float *field,
    float *obs_out, uint32_t r_begin, uint32_t r_end, uint32_t nt,
    double *sum_e, double *sum_m);

#define LAT_SPIN_TIMEOUT_NS 60000000000ull
#define LAT_HETERO_CAL_CALLS 4u
#define LAT_HETERO_RATE_WEIGHT 0.25
#define LAT_HETERO_SNAP_RATIO 1.35
#define LAT_HETERO_OH_CAP_NS 250000ull
#define LAT_HETERO_MIN_FRAC 0.10
#define LAT_HETERO_MAX_FRAC 0.992
#define LAT_HETERO_HYSTERESIS 0.015
#define LAT_TBL 40u
#define LAT_CHECK_TG 256u
#define LAT_CHECK_MAX_GROUPS 16384u
#define LAT_UPD_TG 128u
#define LAT_GAUGE_TG 64u
#define LAT_SOBS_TG 256u
#define LAT_GOBS_TG 64u
#define LAT_SUM_TG 256u
#define LAT_LIN_TG 64u
#define LAT_SOBS_TARGET_TGS 2048u
#define LAT_GOBS_TARGET_TGS 4096u

enum { LAT_FLAG_NF = 1u, LAT_FLAG_RG = 2u };

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_lattice_mode m)
{
    return m >= BM_LATTICE_AUTO && m <= BM_LATTICE_HETERO;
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

typedef struct lat_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} lat_mtl_range;

static inline int lat_mtl_overlap(lat_mtl_range a, lat_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_lat_overlaps(const lat_mtl_range *outs, size_t n_outs,
                              const lat_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (lat_mtl_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (lat_mtl_overlap(outs[i], ins[j])) return 1;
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

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    return (a / gcd_u64(a, b)) * b;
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

static inline uint32_t resolve_threads(const bm_lattice_params *params)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    uint32_t nt = bm_linalg_parts_for((size_t)1u << 24);
    if (nt == 0u) nt = 1u;
    if (nt > BM_LATTICE_MAX_THREADS) nt = BM_LATTICE_MAX_THREADS;
    return nt;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & LAT_FLAG_NF) != 0u) return BM_ERR_NONFINITE;
    if ((f & LAT_FLAG_RG) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status merge_status(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    if (a != BM_OK) return a;
    return b;
}

static inline uint32_t ceil_div_u32(uint64_t a, uint64_t b)
{
    return (uint32_t)((a + b - 1u) / b);
}

static inline uint32_t spin_dim(uint32_t ny, uint32_t nz)
{
    return nz > 1u ? 3u : (ny > 1u ? 2u : 1u);
}

// ---------------------------------------------------------------------------
// Host <-> MSL Shared State & Parameter Structs
// ---------------------------------------------------------------------------

typedef struct lat_state {
    uint32_t err_flags; // bit0 = NONFINITE, bit1 = RANGE
    uint32_t pad0, pad1, pad2;
    float s0_hi, s0_lo;
    float s1_hi, s1_lo;
    float s2_hi, s2_lo;
    float s3_hi, s3_lo;
    float scale0, scale1, scale2, scale3;
} lat_state;

typedef struct lat_check_p {
    uint32_t kind, q, comps, do_copy;
    uint32_t base, count, host_err, pad0;
} lat_check_p;

typedef struct lat_spin_p {
    uint32_t nx, ny, nz, dim;
    uint32_t N, K, half_n, groups;
    uint32_t r_off, r_cnt, color, c2;
    uint32_t k0, k1, w, q;
    uint32_t model, update, nc, pass;
    float metro_step, p0, p1, p2;
} lat_spin_p;

typedef struct lat_gauge_p {
    uint32_t L0, L1, L2, L3;
    uint32_t st1, st2, st3, V;
    uint32_t r_off, r_cnt, mu, parity;
    uint32_t c2, k0, k1, pass;
    uint32_t half_v, hx, spatial, pad0;
    float rho, p0, p1, p2;
} lat_gauge_p;

typedef struct lat_sobs_p {
    uint32_t nx, ny, nz, dim;
    uint32_t N, kind, nc, q;
    uint32_t r_off, r_cnt, nchunk, S;
    uint32_t r_max, n_acc, full, pad0;
} lat_sobs_p;

typedef struct lat_gobs_p {
    uint32_t L0, L1, L2, L3;
    uint32_t st1, st2, st3, V;
    uint32_t r_off, r_cnt, nchunk, S;
    uint32_t mode, r_max, t_max, n_acc;
} lat_gobs_p;

typedef struct lat_red_p {
    uint32_t r_cnt, nchunk, n_acc, ch_lo;
} lat_red_p;

typedef struct lat_sfin_p {
    uint32_t r_cnt, n_acc, r_max, N;
    uint32_t dim, kind, q, full;
    uint32_t stride, obs_roff, pad0, pad1;
    float J, p0, p1, p2;
} lat_sfin_p;

typedef struct lat_gfin_p {
    uint32_t r_cnt, n_acc, nw, full;
    uint32_t V, Vs, stride, obs_roff;
    uint32_t smeared, pad0, pad1, pad2;
} lat_gfin_p;

typedef struct lat_sum_p {
    uint32_t n, stride, ord_col, ord_pair;
    uint32_t write_sum, pad0, pad1, pad2;
} lat_sum_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shader Source (MTLMathModeSafe, Zero Apple Compute)
// ---------------------------------------------------------------------------

static const char *const kLatMslPart1 =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint LAT_ALWAYS = 0xFFFFFFFFu;\n"
    "constant uint LAT_TRIALS = 64u;\n"
    "constant float LAT_U24 = 5.9604644775390625e-8f;\n"
    "constant float LAT_UNIT_TOL = 1.0e-3f;\n"
    "constant float LAT_KP_ALPHA = 2.0f;\n"
    "constant float LAT_VM_GAUSS_MIN = 1.0e5f;\n"
    "constant float LAT_VM_ALIGN_MIN = 1.0e14f;\n"
    "constant float LAT_INV_TWO_PI = 0.15915494f;\n"
    "\n"
    "struct LatState {\n"
    "    atomic_uint err_flags;\n"
    "    uint pad0;\n"
    "    uint pad1;\n"
    "    uint pad2;\n"
    "    float s0_hi;\n"
    "    float s0_lo;\n"
    "    float s1_hi;\n"
    "    float s1_lo;\n"
    "    float s2_hi;\n"
    "    float s2_lo;\n"
    "    float s3_hi;\n"
    "    float s3_lo;\n"
    "    float scale0;\n"
    "    float scale1;\n"
    "    float scale2;\n"
    "    float scale3;\n"
    "};\n"
    "\n"
    "static inline uint load_err(device LatState *st) {\n"
    "    return atomic_load_explicit(&st->err_flags, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "static inline void flag_err(device LatState *st, uint f) {\n"
    "    atomic_fetch_or_explicit(&st->err_flags, f, memory_order_relaxed);\n"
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
    "static inline float2 simd_df_sum(float2 v) {\n"
    "    for (ushort o = 16; o > 0; o >>= 1) {\n"
    "        float2 t = float2(simd_shuffle_xor(v.x, o), simd_shuffle_xor(v.y, o));\n"
    "        v = df_add(v, t);\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "// Threadgroup double-float sum; the result is valid in thread 0. Barriers on\n"
    "// both sides keep `red` safe to reuse on the next call.\n"
    "static inline float2 tg_df_reduce(float2 v, threadgroup float2 *red, uint tid,\n"
    "                                  uint sg, uint sid, uint nsg) {\n"
    "    v = simd_df_sum(v);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid == 0u) red[sg] = v;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float2 t = float2(0.0f);\n"
    "    if (tid == 0u) {\n"
    "        for (uint i = 0u; i < nsg; i++) t = df_add(t, red[i]);\n"
    "    }\n"
    "    return t;\n"
    "}\n"
    "\n"
    "static inline uint4 philox10(uint4 c, uint2 k) {\n"
    "    for (int i = 0; i < 10; i++) {\n"
    "        uint hi0 = mulhi(0xD2511F53u, c.x);\n"
    "        uint lo0 = 0xD2511F53u * c.x;\n"
    "        uint hi1 = mulhi(0xCD9E8D57u, c.z);\n"
    "        uint lo1 = 0xCD9E8D57u * c.z;\n"
    "        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);\n"
    "        k += uint2(0x9E3779B9u, 0xBB67AE85u);\n"
    "    }\n"
    "    return c;\n"
    "}\n"
    "\n"
    "static inline float uni_f(uint w) { return float((w >> 8) | 1u) * LAT_U24; }\n"
    "\n"
    "static inline uint thr_ok(uint w, uint t) { return (t == LAT_ALWAYS || w < t) ? 1u : 0u; }\n"
    "\n"
    "static inline uint lane4(uint4 v, uint l) {\n"
    "    return l == 0u ? v.x : (l == 1u ? v.y : (l == 2u ? v.z : v.w));\n"
    "}\n"
    "\n"
    "// Sampler transcendentals from exact reductions, fma and correctly rounded\n"
    "// division, op-for-op identical to the host so both produce the same bits.\n"
    "// Returns (sin, cos) of 2 pi u for u in turns.\n"
    "static inline float2 lat_sincos_turn(float u) {\n"
    "    float x = 4.0f * u;\n"
    "    float q = rint(x);\n"
    "    float f = x - q;\n"
    "    float f2 = f * f;\n"
    "    float p = 1.604411848e-04f;\n"
    "    p = fma(p, f2, -4.681754135e-03f);\n"
    "    p = fma(p, f2, 7.969262625e-02f);\n"
    "    p = fma(p, f2, -6.459640975e-01f);\n"
    "    p = fma(p, f2, 1.570796327e+00f);\n"
    "    float sp = f * p;\n"
    "    float c = -2.520204237e-05f;\n"
    "    c = fma(c, f2, 9.192602748e-04f);\n"
    "    c = fma(c, f2, -2.086348076e-02f);\n"
    "    c = fma(c, f2, 2.536695079e-01f);\n"
    "    c = fma(c, f2, -1.233700550e+00f);\n"
    "    c = fma(c, f2, 1.0f);\n"
    "    switch (int(q) & 3) {\n"
    "    case 0: return float2(sp, c);\n"
    "    case 1: return float2(c, -sp);\n"
    "    case 2: return float2(-sp, -c);\n"
    "    default: return float2(-c, sp);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline float lat_logf(float x) {\n"
    "    if (!(x >= FLT_MIN)) return x == 0.0f || x > 0.0f ? -INFINITY : NAN;\n"
    "    if (x > FLT_MAX) return x;\n"
    "    uint b = as_type<uint>(x);\n"
    "    int e = int(b >> 23) - 127;\n"
    "    uint mb = (b & 0x007FFFFFu) | 0x3F800000u;\n"
    "    if (mb > 0x3FB504F3u) {\n"
    "        mb -= 0x00800000u;\n"
    "        e += 1;\n"
    "    }\n"
    "    float m = as_type<float>(mb);\n"
    "    float s = (m - 1.0f) / (m + 1.0f);\n"
    "    float s2 = s * s;\n"
    "    float p = 9.090909091e-02f;\n"
    "    p = fma(p, s2, 1.111111111e-01f);\n"
    "    p = fma(p, s2, 1.428571429e-01f);\n"
    "    p = fma(p, s2, 2.000000000e-01f);\n"
    "    p = fma(p, s2, 3.333333333e-01f);\n"
    "    float t = 2.0f * s;\n"
    "    float lm = fma(t * s2, p, t);\n"
    "    float fe = float(e);\n"
    "    return fma(fe, 6.93145751953125e-01f, fma(fe, 1.428606820e-06f, lm));\n"
    "}\n"
    "\n"
    "static inline float lat_expf(float x) {\n"
    "    if (x != x) return x;\n"
    "    if (x < -86.0f) return 0.0f;\n"
    "    if (x > 88.0f) return INFINITY;\n"
    "    float k = rint(x * 1.442695041e+00f);\n"
    "    float r = fma(-k, 1.428606820e-06f, fma(-k, 6.93145751953125e-01f, x));\n"
    "    float p = 2.480158730e-05f;\n"
    "    p = fma(p, r, 1.984126984e-04f);\n"
    "    p = fma(p, r, 1.388888889e-03f);\n"
    "    p = fma(p, r, 8.333333333e-03f);\n"
    "    p = fma(p, r, 4.166666667e-02f);\n"
    "    p = fma(p, r, 1.666666667e-01f);\n"
    "    p = fma(p, r, 5.000000000e-01f);\n"
    "    p = fma(p, r, 1.0f);\n"
    "    p = fma(p, r, 1.0f);\n"
    "    return p * as_type<float>(uint(int(k) + 127) << 23);\n"
    "}\n"
    "\n"
    "// Kahan's accurate expm1 and log1p on top of lat_expf / lat_logf.\n"
    "static inline float lat_expm1f(float x) {\n"
    "    float u = lat_expf(x);\n"
    "    if (u == 1.0f) return x;\n"
    "    float um1 = u - 1.0f;\n"
    "    if (um1 == -1.0f) return -1.0f;\n"
    "    return um1 * (x / lat_logf(u));\n"
    "}\n"
    "\n"
    "static inline float lat_log1pf(float x) {\n"
    "    float u = 1.0f + x;\n"
    "    if (u == 1.0f) return x;\n"
    "    return lat_logf(u) * (x / (u - 1.0f));\n"
    "}\n"
    "\n"
    "kernel void lat_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                         constant uint &count [[buffer(1)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < count) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Validation (+ optional copy into the output buffer)\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "struct CheckP {\n"
    "    uint kind; // 0 ising, 1 potts, 2 vec, 3 su2, 4 su3\n"
    "    uint q;\n"
    "    uint comps;\n"
    "    uint do_copy;\n"
    "    uint base;\n"
    "    uint count;\n"
    "    uint host_err;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "template <typename PA>\n"
    "static inline uint su3_link_flags(PA u) {\n"
    "    for (int i = 0; i < 18; i++) {\n"
    "        if (!isfinite(u[i])) return 1u;\n"
    "    }\n"
    "    for (int i = 0; i < 3; i++) {\n"
    "        for (int j = i; j < 3; j++) {\n"
    "            float re = 0.0f, im = 0.0f;\n"
    "            for (int k = 0; k < 3; k++) {\n"
    "                float ar = u[2 * (3 * i + k)], ai = u[2 * (3 * i + k) + 1];\n"
    "                float br = u[2 * (3 * j + k)], bi = u[2 * (3 * j + k) + 1];\n"
    "                re += ar * br + ai * bi;\n"
    "                im += ar * bi - ai * br;\n"
    "            }\n"
    "            if (i == j) re -= 1.0f;\n"
    "            if (!(fabs(re) <= LAT_UNIT_TOL) || !(fabs(im) <= LAT_UNIT_TOL)) return 2u;\n"
    "        }\n"
    "    }\n"
    "    float dr = 0.0f, di = 0.0f;\n"
    "    for (int k = 0; k < 3; k++) {\n"
    "        int k1 = (k + 1) % 3, k2 = (k + 2) % 3;\n"
    "        float xr = u[6 + 2 * k1] * u[12 + 2 * k2] - u[6 + 2 * k1 + 1] * u[12 + 2 * k2 + 1] -\n"
    "                   (u[6 + 2 * k2] * u[12 + 2 * k1] - u[6 + 2 * k2 + 1] * u[12 + 2 * k1 + 1]);\n"
    "        float xi = u[6 + 2 * k1] * u[12 + 2 * k2 + 1] + u[6 + 2 * k1 + 1] * u[12 + 2 * k2] -\n"
    "                   (u[6 + 2 * k2] * u[12 + 2 * k1 + 1] + u[6 + 2 * k2 + 1] * u[12 + 2 * k1]);\n"
    "        dr += u[2 * k] * xr - u[2 * k + 1] * xi;\n"
    "        di += u[2 * k] * xi + u[2 * k + 1] * xr;\n"
    "    }\n"
    "    if (!(fabs(dr - 1.0f) <= LAT_UNIT_TOL) || !(fabs(di) <= LAT_UNIT_TOL)) return 2u;\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "kernel void lat_check_copy(device const uchar *src [[buffer(0)]],\n"
    "                           device uchar *dst [[buffer(1)]],\n"
    "                           device LatState *st [[buffer(2)]],\n"
    "                           constant CheckP &P [[buffer(3)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint gsz [[threads_per_grid]]) {\n"
    "    uint f = (gid == 0u) ? P.host_err : 0u;\n"
    "    for (uint i = gid; i < P.count; i += gsz) {\n"
    "        uint e = P.base + i;\n"
    "        if (P.kind <= 1u) {\n"
    "            char s = ((device const char *)src)[e];\n"
    "            if (P.do_copy != 0u) ((device char *)dst)[e] = s;\n"
    "            if (P.kind == 0u) {\n"
    "                if (s != 1 && s != -1) f |= 2u;\n"
    "            } else if (s < 0 || uint(s) >= P.q) {\n"
    "                f |= 2u;\n"
    "            }\n"
    "        } else if (P.kind <= 3u) {\n"
    "            uint nc = P.kind == 2u ? P.comps : 4u;\n"
    "            device const float *p = (device const float *)src + (ulong)e * nc;\n"
    "            device float *o = (device float *)dst + (ulong)e * nc;\n"
    "            float n2 = 0.0f;\n"
    "            bool bad = false;\n"
    "            for (uint c = 0u; c < nc; c++) {\n"
    "                float x = p[c];\n"
    "                if (!isfinite(x)) bad = true;\n"
    "                n2 += x * x;\n"
    "                if (P.do_copy != 0u) o[c] = x;\n"
    "            }\n"
    "            if (bad) f |= 1u;\n"
    "            else if (!(fabs(n2 - 1.0f) <= LAT_UNIT_TOL)) f |= 2u;\n"
    "        } else {\n"
    "            device const float *p = (device const float *)src + (ulong)e * 18u;\n"
    "            if (P.do_copy != 0u) {\n"
    "                device float *o = (device float *)dst + (ulong)e * 18u;\n"
    "                for (uint c = 0u; c < 18u; c++) o[c] = p[c];\n"
    "            }\n"
    "            f |= su3_link_flags(p);\n"
    "        }\n"
    "    }\n"
    "    f = simd_or(f);\n"
    "    if (simd_is_first() && f != 0u) flag_err(st, f);\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Pillar 1/2: checkerboard spin updates\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "struct SpinP {\n"
    "    uint nx;\n"
    "    uint ny;\n"
    "    uint nz;\n"
    "    uint dim;\n"
    "    uint N;\n"
    "    uint K;\n"
    "    uint half_n;\n"
    "    uint groups;\n"
    "    uint r_off;\n"
    "    uint r_cnt;\n"
    "    uint color;\n"
    "    uint c2;\n"
    "    uint k0;\n"
    "    uint k1;\n"
    "    uint w;\n"
    "    uint q;\n"
    "    uint model;\n"
    "    uint update;\n"
    "    uint nc;\n"
    "    uint pass;\n"
    "    float metro_step;\n"
    "    float p0;\n"
    "    float p1;\n"
    "    float p2;\n"
    "};\n"
    "\n"
    "struct SiteNb {\n"
    "    uint x, xl, xr, row, rym, ryp, rzm, rzp;\n"
    "};\n"
    "\n"
    "static inline SiteNb spin_site(constant SpinP &P, uint j) {\n"
    "    SiteNb s;\n"
    "    uint row = j / P.K;\n"
    "    uint xh = j - row * P.K;\n"
    "    uint y = row % P.ny, z = row / P.ny;\n"
    "    uint off = (P.color + y + z) & 1u;\n"
    "    s.x = 2u * xh + off;\n"
    "    s.xl = s.x == 0u ? P.nx - 1u : s.x - 1u;\n"
    "    s.xr = s.x + 1u == P.nx ? 0u : s.x + 1u;\n"
    "    s.row = row;\n"
    "    s.rym = row;\n"
    "    s.ryp = row;\n"
    "    s.rzm = row;\n"
    "    s.rzp = row;\n"
    "    if (P.dim >= 2u) {\n"
    "        s.rym = z * P.ny + (y == 0u ? P.ny - 1u : y - 1u);\n"
    "        s.ryp = z * P.ny + (y + 1u == P.ny ? 0u : y + 1u);\n"
    "    }\n"
    "    if (P.dim == 3u) {\n"
    "        s.rzm = (z == 0u ? P.nz - 1u : z - 1u) * P.ny + y;\n"
    "        s.rzp = (z + 1u == P.nz ? 0u : z + 1u) * P.ny + y;\n"
    "    }\n"
    "    return s;\n"
    "}\n"
    "\n"
    "kernel void lat_ising_half(device char *spins [[buffer(0)]],\n"
    "                           device const uint *tbl [[buffer(1)]],\n"
    "                           device LatState *st [[buffer(2)]],\n"
    "                           constant SpinP &P [[buffer(3)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.groups * P.r_cnt) return;\n"
    "    if (load_err(st) != 0u) return;\n"
    "    uint rl = gid / P.groups;\n"
    "    uint g = gid - rl * P.groups;\n"
    "    uint r = P.r_off + rl;\n"
    "    uint4 wd = philox10(uint4(g, r, P.c2, 0u), uint2(P.k0, P.k1));\n"
    "    device char *rep = spins + (ulong)r * P.N;\n"
    "    device const uint *tb = tbl + rl * 40u;\n"
    "    int two_d = 2 * int(P.dim);\n"
    "    uint jpg = 4u / P.w;\n"
    "    for (uint jj = 0u; jj < jpg; jj++) {\n"
    "        uint j = g * jpg + jj;\n"
    "        if (j >= P.half_n) break;\n"
    "        SiteNb sn = spin_site(P, j);\n"
    "        uint l = jj * P.w;\n"
    "        uint w0 = lane4(wd, l);\n"
    "        device char *cur = rep + sn.row * P.nx;\n"
    "        int s = cur[sn.x];\n"
    "        int nb[6];\n"
    "        nb[0] = cur[sn.xl];\n"
    "        nb[1] = cur[sn.xr];\n"
    "        int nn = 2;\n"
    "        if (P.dim >= 2u) {\n"
    "            nb[2] = rep[sn.rym * P.nx + sn.x];\n"
    "            nb[3] = rep[sn.ryp * P.nx + sn.x];\n"
    "            nn = 4;\n"
    "        }\n"
    "        if (P.dim == 3u) {\n"
    "            nb[4] = rep[sn.rzm * P.nx + sn.x];\n"
    "            nb[5] = rep[sn.rzp * P.nx + sn.x];\n"
    "            nn = 6;\n"
    "        }\n"
    "        if (P.model == 0u) {\n"
    "            int n = 0;\n"
    "            for (int i = 0; i < nn; i++) n += nb[i];\n"
    "            int idx = (n + two_d) / 2;\n"
    "            if (P.update == 0u) {\n"
    "                uint t = tb[(s > 0 ? two_d + 1 : 0) + idx];\n"
    "                if (thr_ok(w0, t) != 0u) cur[sn.x] = char(-s);\n"
    "            } else {\n"
    "                cur[sn.x] = thr_ok(w0, tb[idx]) != 0u ? char(1) : char(-1);\n"
    "            }\n"
    "            continue;\n"
    "        }\n"
    "        int q = int(P.q);\n"
    "        if (P.update == 0u) {\n"
    "            uint w1 = lane4(wd, l + 1u);\n"
    "            int sp = s + 1 + int(mulhi(w0, P.q - 1u));\n"
    "            if (sp >= q) sp -= q;\n"
    "            int ns = 0, nsp = 0;\n"
    "            for (int i = 0; i < nn; i++) {\n"
    "                ns += nb[i] == s ? 1 : 0;\n"
    "                nsp += nb[i] == sp ? 1 : 0;\n"
    "            }\n"
    "            int dh = (sp == 0 ? 1 : 0) - (s == 0 ? 1 : 0);\n"
    "            uint t = tb[(nsp - ns + two_d) * 3 + dh + 1];\n"
    "            if (thr_ok(w1, t) != 0u) cur[sn.x] = char(sp);\n"
    "            continue;\n"
    "        }\n"
    "        int nmax = 0;\n"
    "        for (int i = 0; i < nn; i++) {\n"
    "            int c = 0;\n"
    "            for (int j2 = 0; j2 < nn; j2++) c += nb[j2] == nb[i] ? 1 : 0;\n"
    "            nmax = max(nmax, c);\n"
    "        }\n"
    "        uint total = 0u;\n"
    "        for (int kk = 0; kk < q; kk++) {\n"
    "            int c = 0;\n"
    "            for (int j2 = 0; j2 < nn; j2++) c += nb[j2] == kk ? 1 : 0;\n"
    "            total += tb[(c - nmax + two_d) * 2 + (kk == 0 ? 1 : 0)];\n"
    "        }\n"
    "        if (total == 0u) continue;\n"
    "        uint target = mulhi(w0, total);\n"
    "        uint cum = 0u;\n"
    "        for (int kk = 0; kk < q; kk++) {\n"
    "            int c = 0;\n"
    "            for (int j2 = 0; j2 < nn; j2++) c += nb[j2] == kk ? 1 : 0;\n"
    "            cum += tb[(c - nmax + two_d) * 2 + (kk == 0 ? 1 : 0)];\n"
    "            if (cum > target) {\n"
    "                cur[sn.x] = char(kk);\n"
    "                break;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void vnorm(thread float *s, uint nc) {\n"
    "    float n2 = 0.0f;\n"
    "    for (uint c = 0u; c < nc; c++) n2 += s[c] * s[c];\n"
    "    if (n2 > 0.0f) {\n"
    "        float inv = 1.0f / precise::sqrt(n2);\n"
    "        for (uint c = 0u; c < nc; c++) s[c] *= inv;\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void vec_site(constant SpinP &P, uint v, uint r, float bk,\n"
    "                            thread float *s, thread const float *h) {\n"
    "    uint nc = P.nc;\n"
    "    float hh2 = 0.0f;\n"
    "    for (uint c = 0u; c < nc; c++) hh2 += h[c] * h[c];\n"
    "    if (P.pass == 0u) {\n"
    "        if (!(hh2 > 0.0f)) return;\n"
    "        float sh = 0.0f;\n"
    "        for (uint c = 0u; c < nc; c++) sh += s[c] * h[c];\n"
    "        float f = 2.0f * sh / hh2;\n"
    "        for (uint c = 0u; c < nc; c++) s[c] = f * h[c] - s[c];\n"
    "        vnorm(s, nc);\n"
    "        return;\n"
    "    }\n"
    "    uint2 key = uint2(P.k0, P.k1);\n"
    "    if (P.update == 0u) {\n"
    "        uint4 wd = philox10(uint4(v, r, P.c2, 0u), key);\n"
    "        float dir[3] = {0.0f, 0.0f, 0.0f};\n"
    "        if (nc == 3u) {\n"
    "            float gz = 2.0f * uni_f(wd.x) - 1.0f;\n"
    "            float2 sc = lat_sincos_turn(uni_f(wd.y));\n"
    "            float gr = precise::sqrt(max(0.0f, (1.0f - gz) * (1.0f + gz)));\n"
    "            dir[0] = gr * sc.y;\n"
    "            dir[1] = gr * sc.x;\n"
    "            dir[2] = gz;\n"
    "        } else {\n"
    "            float2 sc = lat_sincos_turn(uni_f(wd.x));\n"
    "            dir[0] = sc.y;\n"
    "            dir[1] = sc.x;\n"
    "        }\n"
    "        float rad = P.metro_step * uni_f(wd.z);\n"
    "        float sp[3];\n"
    "        for (uint c = 0u; c < nc; c++) sp[c] = s[c] + rad * dir[c];\n"
    "        float n2 = 0.0f;\n"
    "        for (uint c = 0u; c < nc; c++) n2 += sp[c] * sp[c];\n"
    "        if (!(n2 > 0.0f)) return;\n"
    "        vnorm(sp, nc);\n"
    "        float de = 0.0f;\n"
    "        for (uint c = 0u; c < nc; c++) de -= (sp[c] - s[c]) * h[c];\n"
    "        if (de <= 0.0f || uni_f(wd.w) < lat_expf(-bk * de)) {\n"
    "            for (uint c = 0u; c < nc; c++) s[c] = sp[c];\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    float hh = precise::sqrt(hh2);\n"
    "    float a = bk * hh;\n"
    "    float n[3] = {0.0f, 0.0f, 0.0f};\n"
    "    if (hh > 0.0f) {\n"
    "        for (uint c = 0u; c < nc; c++) n[c] = h[c] / hh;\n"
    "    }\n"
    "    if (nc == 3u) {\n"
    "        uint4 wd = philox10(uint4(v, r, P.c2, 0u), key);\n"
    "        float u1 = uni_f(wd.x);\n"
    "        float omc;\n"
    "        if (a > 0.0f) {\n"
    "            float em = -lat_expm1f(-2.0f * a);\n"
    "            omc = -lat_log1pf(-(1.0f - u1) * em) / a;\n"
    "        } else {\n"
    "            omc = 2.0f * (1.0f - u1);\n"
    "        }\n"
    "        if (omc > 2.0f) omc = 2.0f;\n"
    "        float gz = 2.0f * uni_f(wd.y) - 1.0f;\n"
    "        float2 sc = lat_sincos_turn(uni_f(wd.z));\n"
    "        float gr = precise::sqrt(max(0.0f, (1.0f - gz) * (1.0f + gz)));\n"
    "        float gv[3] = {gr * sc.y, gr * sc.x, gz};\n"
    "        if (!(hh > 0.0f)) {\n"
    "            s[0] = gv[0];\n"
    "            s[1] = gv[1];\n"
    "            s[2] = gv[2];\n"
    "            vnorm(s, 3u);\n"
    "            return;\n"
    "        }\n"
    "        float gn = gv[0] * n[0] + gv[1] * n[1] + gv[2] * n[2];\n"
    "        float t[3] = {gv[0] - gn * n[0], gv[1] - gn * n[1], gv[2] - gn * n[2]};\n"
    "        float tn2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];\n"
    "        if (!(tn2 > 0.0f)) {\n"
    "            float e0 = fabs(n[0]) < 0.5f ? 1.0f : 0.0f;\n"
    "            float e1 = fabs(n[0]) < 0.5f ? 0.0f : 1.0f;\n"
    "            float e2 = 0.0f;\n"
    "            t[0] = e1 * n[2] - e2 * n[1];\n"
    "            t[1] = e2 * n[0] - e0 * n[2];\n"
    "            t[2] = e0 * n[1] - e1 * n[0];\n"
    "            tn2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];\n"
    "        }\n"
    "        float ti = 1.0f / precise::sqrt(tn2);\n"
    "        float c0 = 1.0f - omc;\n"
    "        float c1 = precise::sqrt(max(0.0f, omc * (2.0f - omc)));\n"
    "        for (int c = 0; c < 3; c++) s[c] = c0 * n[c] + c1 * t[c] * ti;\n"
    "        vnorm(s, 3u);\n"
    "        return;\n"
    "    }\n"
    "    if (!(a > 0.0f)) {\n"
    "        uint4 wd = philox10(uint4(v, r, P.c2, 0u), key);\n"
    "        float2 sc = lat_sincos_turn(uni_f(wd.x));\n"
    "        s[0] = sc.y;\n"
    "        s[1] = sc.x;\n"
    "        vnorm(s, 2u);\n"
    "        return;\n"
    "    }\n"
    "    if (a >= LAT_VM_ALIGN_MIN) {\n"
    "        s[0] = n[0];\n"
    "        s[1] = n[1];\n"
    "        vnorm(s, 2u);\n"
    "        return;\n"
    "    }\n"
    "    if (a >= LAT_VM_GAUSS_MIN) {\n"
    "        uint4 wd = philox10(uint4(v, r, P.c2, 0u), key);\n"
    "        float u1 = uni_f(wd.x), u2 = uni_f(wd.y);\n"
    "        float sc_c = lat_sincos_turn(u2).y;\n"
    "        float theta = precise::sqrt(max(0.0f, -2.0f * lat_logf(u1))) * sc_c / precise::sqrt(a);\n"
    "        float2 th = lat_sincos_turn(theta * LAT_INV_TWO_PI);\n"
    "        float sth = th.x, cth = th.y;\n"
    "        float o0 = cth * n[0] - sth * n[1];\n"
    "        float o1 = cth * n[1] + sth * n[0];\n"
    "        s[0] = o0;\n"
    "        s[1] = o1;\n"
    "        vnorm(s, 2u);\n"
    "        return;\n"
    "    }\n"
    "    float s4 = precise::sqrt(1.0f + 4.0f * a * a);\n"
    "    float tau = 1.0f + s4;\n"
    "    float rho = 2.0f * a * tau / ((s4 + 1.0f) * (tau + precise::sqrt(2.0f * tau)));\n"
    "    float inv_r = 2.0f * rho / (1.0f + rho * rho);\n"
    "    float kr = a * (1.0f + rho * rho) / (2.0f * rho);\n"
    "    for (uint t = 0u; t < LAT_TRIALS; t++) {\n"
    "        uint4 wd = philox10(uint4(v, r, P.c2, t), key);\n"
    "        float u1 = uni_f(wd.x), u2 = uni_f(wd.y), u3 = uni_f(wd.z);\n"
    "        float z = lat_sincos_turn(0.5f * u1).y;\n"
    "        float f = (inv_r + z) / (1.0f + inv_r * z);\n"
    "        float c = kr - a * f;\n"
    "        if (c * (2.0f - c) - u2 > 0.0f || lat_logf(c / u2) + 1.0f - c >= 0.0f) {\n"
    "            float cth = f;\n"
    "            float sth = precise::sqrt(max(0.0f, (1.0f - f) * (1.0f + f)));\n"
    "            if (u3 < 0.5f) sth = -sth;\n"
    "            float o0 = cth * n[0] - sth * n[1];\n"
    "            float o1 = cth * n[1] + sth * n[0];\n"
    "            s[0] = o0;\n"
    "            s[1] = o1;\n"
    "            vnorm(s, 2u);\n"
    "            return;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lat_vec_half(device float *spins [[buffer(0)]],\n"
    "                         device const float4 *cpl [[buffer(1)]],\n"
    "                         device LatState *st [[buffer(2)]],\n"
    "                         constant SpinP &P [[buffer(3)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.half_n * P.r_cnt) return;\n"
    "    if (load_err(st) != 0u) return;\n"
    "    uint rl = gid / P.half_n;\n"
    "    uint j = gid - rl * P.half_n;\n"
    "    uint r = P.r_off + rl;\n"
    "    SiteNb sn = spin_site(P, j);\n"
    "    uint nc = P.nc;\n"
    "    device float *rep = spins + (ulong)r * P.N * nc;\n"
    "    uint v = sn.row * P.nx + sn.x;\n"
    "    device float *sp = rep + (ulong)v * nc;\n"
    "    float4 cp = cpl[rl];\n"
    "    float h[3] = {0.0f, 0.0f, 0.0f};\n"
    "    float s[3] = {0.0f, 0.0f, 0.0f};\n"
    "    for (uint c = 0u; c < nc; c++) {\n"
    "        float t = rep[(sn.row * P.nx + sn.xl) * nc + c] + rep[(sn.row * P.nx + sn.xr) * nc + c];\n"
    "        if (P.dim >= 2u) t += rep[(sn.rym * P.nx + sn.x) * nc + c] + rep[(sn.ryp * P.nx + sn.x) * nc + c];\n"
    "        if (P.dim == 3u) t += rep[(sn.rzm * P.nx + sn.x) * nc + c] + rep[(sn.rzp * P.nx + sn.x) * nc + c];\n"
    "        h[c] = cp.x * t;\n"
    "        s[c] = sp[c];\n"
    "    }\n"
    "    h[0] += cp.y;\n"
    "    vec_site(P, v, r, cp.z, s, h);\n"
    "    for (uint c = 0u; c < nc; c++) sp[c] = s[c];\n"
    "}\n"
    "\n";

static const char *const kLatMslPart2 =
    "// ---------------------------------------------------------------------------\n"
    "// Pillar 3/4: SU(2) and SU(3) link updates\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "struct GaugeP {\n"
    "    uint L0;\n"
    "    uint L1;\n"
    "    uint L2;\n"
    "    uint L3;\n"
    "    uint st1;\n"
    "    uint st2;\n"
    "    uint st3;\n"
    "    uint V;\n"
    "    uint r_off;\n"
    "    uint r_cnt;\n"
    "    uint mu;\n"
    "    uint parity;\n"
    "    uint c2;\n"
    "    uint k0;\n"
    "    uint k1;\n"
    "    uint pass;\n"
    "    uint half_v;\n"
    "    uint hx;\n"
    "    uint spatial;\n"
    "    uint pad0;\n"
    "    float rho;\n"
    "    float p0;\n"
    "    float p1;\n"
    "    float p2;\n"
    "};\n"
    "\n"
    "struct GGeo {\n"
    "    uint L[4];\n"
    "    uint s[4];\n"
    "    uint V;\n"
    "};\n"
    "\n"
    "template <typename PP>\n"
    "static inline GGeo make_geo(PP P) {\n"
    "    GGeo g;\n"
    "    g.L[0] = P.L0;\n"
    "    g.L[1] = P.L1;\n"
    "    g.L[2] = P.L2;\n"
    "    g.L[3] = P.L3;\n"
    "    g.s[0] = 1u;\n"
    "    g.s[1] = P.st1;\n"
    "    g.s[2] = P.st2;\n"
    "    g.s[3] = P.st3;\n"
    "    g.V = P.V;\n"
    "    return g;\n"
    "}\n"
    "\n"
    "static inline void site_coords(thread const GGeo &g, uint v, thread uint *c) {\n"
    "    c[0] = v % g.L[0];\n"
    "    c[1] = (v / g.s[1]) % g.L[1];\n"
    "    c[2] = (v / g.s[2]) % g.L[2];\n"
    "    c[3] = v / g.s[3];\n"
    "}\n"
    "\n"
    "static inline uint shift_up(thread const GGeo &g, uint v, uint cm, int mu) {\n"
    "    return cm + 1u == g.L[mu] ? v - (g.L[mu] - 1u) * g.s[mu] : v + g.s[mu];\n"
    "}\n"
    "\n"
    "static inline uint shift_dn(thread const GGeo &g, uint v, uint cm, int mu) {\n"
    "    return cm == 0u ? v + (g.L[mu] - 1u) * g.s[mu] : v - g.s[mu];\n"
    "}\n"
    "\n"
    "static inline uint shift_k(thread const GGeo &g, uint v, uint cm, int mu, uint k) {\n"
    "    uint L = g.L[mu];\n"
    "    uint kk = k % L;\n"
    "    uint nc = cm + kk;\n"
    "    if (nc >= L) return v + kk * g.s[mu] - L * g.s[mu];\n"
    "    return v + kk * g.s[mu];\n"
    "}\n"
    "\n"
    "static inline float4 q_mul(float4 a, float4 b) {\n"
    "    float r0 = a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w;\n"
    "    float r1 = a.x * b.y + b.x * a.y - (a.z * b.w - a.w * b.z);\n"
    "    float r2 = a.x * b.z + b.x * a.z - (a.w * b.y - a.y * b.w);\n"
    "    float r3 = a.x * b.w + b.x * a.w - (a.y * b.z - a.z * b.y);\n"
    "    return float4(r0, r1, r2, r3);\n"
    "}\n"
    "\n"
    "static inline float4 q_conj(float4 a) { return float4(a.x, -a.y, -a.z, -a.w); }\n"
    "\n"
    "static inline float4 q_normalize(float4 q) {\n"
    "    float n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;\n"
    "    if (n2 > 0.0f) {\n"
    "        float inv = 1.0f / precise::sqrt(n2);\n"
    "        q *= inv;\n"
    "    }\n"
    "    return q;\n"
    "}\n"
    "\n"
    "template <typename PA>\n"
    "static inline float4 ld4(PA p) { return float4(p[0], p[1], p[2], p[3]); }\n"
    "\n"
    "template <typename PA, typename PB>\n"
    "static inline void m3_mul_nn(PA a, PB b, thread float *c) {\n"
    "    float t[18];\n"
    "    for (int i = 0; i < 3; i++) {\n"
    "        for (int j = 0; j < 3; j++) {\n"
    "            float re = 0.0f, im = 0.0f;\n"
    "            for (int k = 0; k < 3; k++) {\n"
    "                float ar = a[2 * (3 * i + k)], ai = a[2 * (3 * i + k) + 1];\n"
    "                float br = b[2 * (3 * k + j)], bi = b[2 * (3 * k + j) + 1];\n"
    "                re += ar * br - ai * bi;\n"
    "                im += ar * bi + ai * br;\n"
    "            }\n"
    "            t[2 * (3 * i + j)] = re;\n"
    "            t[2 * (3 * i + j) + 1] = im;\n"
    "        }\n"
    "    }\n"
    "    for (int i = 0; i < 18; i++) c[i] = t[i];\n"
    "}\n"
    "\n"
    "template <typename PA, typename PB>\n"
    "static inline void m3_mul_nd(PA a, PB b, thread float *c) {\n"
    "    float t[18];\n"
    "    for (int i = 0; i < 3; i++) {\n"
    "        for (int j = 0; j < 3; j++) {\n"
    "            float re = 0.0f, im = 0.0f;\n"
    "            for (int k = 0; k < 3; k++) {\n"
    "                float ar = a[2 * (3 * i + k)], ai = a[2 * (3 * i + k) + 1];\n"
    "                float br = b[2 * (3 * j + k)], bi = -b[2 * (3 * j + k) + 1];\n"
    "                re += ar * br - ai * bi;\n"
    "                im += ar * bi + ai * br;\n"
    "            }\n"
    "            t[2 * (3 * i + j)] = re;\n"
    "            t[2 * (3 * i + j) + 1] = im;\n"
    "        }\n"
    "    }\n"
    "    for (int i = 0; i < 18; i++) c[i] = t[i];\n"
    "}\n"
    "\n"
    "template <typename PA, typename PB>\n"
    "static inline void m3_mul_dn(PA a, PB b, thread float *c) {\n"
    "    float t[18];\n"
    "    for (int i = 0; i < 3; i++) {\n"
    "        for (int j = 0; j < 3; j++) {\n"
    "            float re = 0.0f, im = 0.0f;\n"
    "            for (int k = 0; k < 3; k++) {\n"
    "                float ar = a[2 * (3 * k + i)], ai = -a[2 * (3 * k + i) + 1];\n"
    "                float br = b[2 * (3 * k + j)], bi = b[2 * (3 * k + j) + 1];\n"
    "                re += ar * br - ai * bi;\n"
    "                im += ar * bi + ai * br;\n"
    "            }\n"
    "            t[2 * (3 * i + j)] = re;\n"
    "            t[2 * (3 * i + j) + 1] = im;\n"
    "        }\n"
    "    }\n"
    "    for (int i = 0; i < 18; i++) c[i] = t[i];\n"
    "}\n"
    "\n"
    "static inline float m3_retr_nd(thread const float *a, thread const float *b) {\n"
    "    float s = 0.0f;\n"
    "    for (int i = 0; i < 18; i++) s += a[i] * b[i];\n"
    "    return s;\n"
    "}\n"
    "\n"
    "static inline void m3_identity(thread float *u) {\n"
    "    for (int i = 0; i < 18; i++) u[i] = 0.0f;\n"
    "    u[0] = 1.0f;\n"
    "    u[8] = 1.0f;\n"
    "    u[16] = 1.0f;\n"
    "}\n"
    "\n"
    "static inline void m3_reunit(thread float *u) {\n"
    "    thread float *a = u;\n"
    "    thread float *b = u + 6;\n"
    "    thread float *c = u + 12;\n"
    "    float n = 0.0f;\n"
    "    for (int k = 0; k < 6; k++) n += a[k] * a[k];\n"
    "    float inv = 1.0f / precise::sqrt(n);\n"
    "    for (int k = 0; k < 6; k++) a[k] *= inv;\n"
    "    float dr = 0.0f, di = 0.0f;\n"
    "    for (int k = 0; k < 3; k++) {\n"
    "        dr += a[2 * k] * b[2 * k] + a[2 * k + 1] * b[2 * k + 1];\n"
    "        di += a[2 * k] * b[2 * k + 1] - a[2 * k + 1] * b[2 * k];\n"
    "    }\n"
    "    for (int k = 0; k < 3; k++) {\n"
    "        b[2 * k] -= dr * a[2 * k] - di * a[2 * k + 1];\n"
    "        b[2 * k + 1] -= dr * a[2 * k + 1] + di * a[2 * k];\n"
    "    }\n"
    "    n = 0.0f;\n"
    "    for (int k = 0; k < 6; k++) n += b[k] * b[k];\n"
    "    inv = 1.0f / precise::sqrt(n);\n"
    "    for (int k = 0; k < 6; k++) b[k] *= inv;\n"
    "    for (int k = 0; k < 3; k++) {\n"
    "        int k1 = (k + 1) % 3, k2 = (k + 2) % 3;\n"
    "        float xr = a[2 * k1] * b[2 * k2] - a[2 * k1 + 1] * b[2 * k2 + 1] -\n"
    "                   (a[2 * k2] * b[2 * k1] - a[2 * k2 + 1] * b[2 * k1 + 1]);\n"
    "        float xi = a[2 * k1] * b[2 * k2 + 1] + a[2 * k1 + 1] * b[2 * k2] -\n"
    "                   (a[2 * k2] * b[2 * k1 + 1] + a[2 * k2 + 1] * b[2 * k1]);\n"
    "        c[2 * k] = xr;\n"
    "        c[2 * k + 1] = -xi;\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline int su2_sample(float alpha, uint v, uint r, uint c2, uint2 key, thread float4 &x) {\n"
    "    float omc = -1.0f;\n"
    "    for (uint t = 0u; t < LAT_TRIALS; t++) {\n"
    "        uint4 wd = philox10(uint4(v, r, c2, t), key);\n"
    "        if (alpha >= LAT_KP_ALPHA) {\n"
    "            float r1 = uni_f(wd.x), r2 = uni_f(wd.y);\n"
    "            float r3 = uni_f(wd.z), r4 = uni_f(wd.w);\n"
    "            float cc = lat_sincos_turn(r2).y;\n"
    "            float dl = -(lat_logf(r1) + cc * cc * lat_logf(r3)) / alpha;\n"
    "            if (r4 * r4 <= 1.0f - 0.5f * dl) {\n"
    "                omc = dl;\n"
    "                break;\n"
    "            }\n"
    "        } else {\n"
    "            float u = uni_f(wd.x), ra = uni_f(wd.y);\n"
    "            float o;\n"
    "            if (alpha > 0.0f) {\n"
    "                float em = -lat_expm1f(-2.0f * alpha);\n"
    "                o = -lat_log1pf(-(1.0f - u) * em) / alpha;\n"
    "            } else {\n"
    "                o = 2.0f * (1.0f - u);\n"
    "            }\n"
    "            if (o > 2.0f) o = 2.0f;\n"
    "            if (ra * ra <= o * (2.0f - o)) {\n"
    "                omc = o;\n"
    "                break;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (omc < 0.0f) return 0;\n"
    "    uint4 wd = philox10(uint4(v, r, c2, LAT_TRIALS), key);\n"
    "    float z = 2.0f * uni_f(wd.x) - 1.0f;\n"
    "    float2 sc = lat_sincos_turn(uni_f(wd.y));\n"
    "    float rz = precise::sqrt(max(0.0f, (1.0f - z) * (1.0f + z)));\n"
    "    float sx = precise::sqrt(max(0.0f, omc * (2.0f - omc)));\n"
    "    x = float4(1.0f - omc, sx * rz * sc.y, sx * rz * sc.x, sx * z);\n"
    "    return 1;\n"
    "}\n"
    "\n"
    "template <typename PL>\n"
    "static inline PL lnk_ptr(PL base, thread const GGeo &g, uint r, int mu, uint v, uint nf) {\n"
    "    return base + (((ulong)r * 4u + (ulong)mu) * g.V + v) * nf;\n"
    "}\n"
    "\n"
    "template <typename PL>\n"
    "static inline float4 su2_staple(PL L, thread const GGeo &g, uint r, int mu, uint v,\n"
    "                                thread const uint *c, uint nu_end) {\n"
    "    float4 A = float4(0.0f);\n"
    "    uint vpm = shift_up(g, v, c[mu], mu);\n"
    "    for (int nu = 0; nu < int(nu_end); nu++) {\n"
    "        if (nu == mu) continue;\n"
    "        uint vpn = shift_up(g, v, c[nu], nu);\n"
    "        uint vmn = shift_dn(g, v, c[nu], nu);\n"
    "        uint vpmmn = shift_dn(g, vpm, c[nu], nu);\n"
    "        float4 u = q_conj(ld4(lnk_ptr(L, g, r, mu, vpn, 4u)));\n"
    "        float4 t = q_mul(ld4(lnk_ptr(L, g, r, nu, vpm, 4u)), u);\n"
    "        u = q_conj(ld4(lnk_ptr(L, g, r, nu, v, 4u)));\n"
    "        float4 w = q_mul(t, u);\n"
    "        A.x += w.x;\n"
    "        A.y += w.y;\n"
    "        A.z += w.z;\n"
    "        A.w += w.w;\n"
    "        t = q_mul(ld4(lnk_ptr(L, g, r, mu, vmn, 4u)), ld4(lnk_ptr(L, g, r, nu, vpmmn, 4u)));\n"
    "        u = q_conj(t);\n"
    "        w = q_mul(u, ld4(lnk_ptr(L, g, r, nu, vmn, 4u)));\n"
    "        A.x += w.x;\n"
    "        A.y += w.y;\n"
    "        A.z += w.z;\n"
    "        A.w += w.w;\n"
    "    }\n"
    "    return A;\n"
    "}\n"
    "\n"
    "template <typename PL>\n"
    "static inline void su3_staple(PL L, thread const GGeo &g, uint r, int mu, uint v,\n"
    "                              thread const uint *c, thread float *A, uint spatial_only) {\n"
    "    for (int i = 0; i < 18; i++) A[i] = 0.0f;\n"
    "    uint vpm = shift_up(g, v, c[mu], mu);\n"
    "    for (int nu = 0; nu < 4; nu++) {\n"
    "        if (nu == mu || (spatial_only != 0u && nu == 3)) continue;\n"
    "        uint vpn = shift_up(g, v, c[nu], nu);\n"
    "        uint vmn = shift_dn(g, v, c[nu], nu);\n"
    "        uint vpmmn = shift_dn(g, vpm, c[nu], nu);\n"
    "        float t[18], w[18];\n"
    "        m3_mul_nd(lnk_ptr(L, g, r, nu, vpm, 18u), lnk_ptr(L, g, r, mu, vpn, 18u), t);\n"
    "        m3_mul_nd(t, lnk_ptr(L, g, r, nu, v, 18u), w);\n"
    "        for (int i = 0; i < 18; i++) A[i] += w[i];\n"
    "        m3_mul_nn(lnk_ptr(L, g, r, mu, vmn, 18u), lnk_ptr(L, g, r, nu, vpmmn, 18u), t);\n"
    "        m3_mul_dn(t, lnk_ptr(L, g, r, nu, vmn, 18u), w);\n"
    "        for (int i = 0; i < 18; i++) A[i] += w[i];\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline uint gauge_color_site(constant GaugeP &P, uint j, thread uint *c) {\n"
    "    uint row = j / P.hx;\n"
    "    uint xh = j - row * P.hx;\n"
    "    uint y = row % P.L1;\n"
    "    uint z = (row / P.L1) % P.L2;\n"
    "    uint t = row / (P.L1 * P.L2);\n"
    "    uint off = (P.parity + y + z + t) & 1u;\n"
    "    uint x = 2u * xh + off;\n"
    "    c[0] = x;\n"
    "    c[1] = y;\n"
    "    c[2] = z;\n"
    "    c[3] = t;\n"
    "    return row * P.L0 + x;\n"
    "}\n"
    "\n"
    "kernel void lat_su2_update(device float *links [[buffer(0)]],\n"
    "                           device const float *beta [[buffer(1)]],\n"
    "                           device LatState *st [[buffer(2)]],\n"
    "                           constant GaugeP &P [[buffer(3)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.half_v * P.r_cnt) return;\n"
    "    if (load_err(st) != 0u) return;\n"
    "    uint rl = gid / P.half_v;\n"
    "    uint j = gid - rl * P.half_v;\n"
    "    uint r = P.r_off + rl;\n"
    "    GGeo g = make_geo(P);\n"
    "    uint c[4];\n"
    "    uint v = gauge_color_site(P, j, c);\n"
    "    int mu = int(P.mu);\n"
    "    float4 A = su2_staple(links, g, r, mu, v, c, 4u);\n"
    "    device float *U = lnk_ptr(links, g, r, mu, v, 4u);\n"
    "    float k = precise::sqrt(A.x * A.x + A.y * A.y + A.z * A.z + A.w * A.w);\n"
    "    float4 Vd = float4(1.0f, 0.0f, 0.0f, 0.0f);\n"
    "    if (k > 0.0f) Vd = float4(A.x / k, -A.y / k, -A.z / k, -A.w / k);\n"
    "    float4 out;\n"
    "    if (P.pass == 0u) {\n"
    "        if (!(k > 0.0f)) return;\n"
    "        float4 t = q_mul(Vd, q_conj(ld4(U)));\n"
    "        out = q_mul(t, Vd);\n"
    "    } else {\n"
    "        float4 x;\n"
    "        float alpha = beta[rl] * k;\n"
    "        if (su2_sample(alpha, v, r, P.c2 + 4u * P.mu, uint2(P.k0, P.k1), x) == 0) return;\n"
    "        out = q_mul(x, Vd);\n"
    "    }\n"
    "    out = q_normalize(out);\n"
    "    U[0] = out.x;\n"
    "    U[1] = out.y;\n"
    "    U[2] = out.z;\n"
    "    U[3] = out.w;\n"
    "}\n"
    "\n"
    "static inline void apply_sub(thread float *m, int i, int j, float4 r) {\n"
    "    for (int k = 0; k < 3; k++) {\n"
    "        float ar = m[2 * (3 * i + k)], ai = m[2 * (3 * i + k) + 1];\n"
    "        float br = m[2 * (3 * j + k)], bi = m[2 * (3 * j + k) + 1];\n"
    "        m[2 * (3 * i + k)] = r.x * ar - r.w * ai + r.z * br - r.y * bi;\n"
    "        m[2 * (3 * i + k) + 1] = r.x * ai + r.w * ar + r.z * bi + r.y * br;\n"
    "        m[2 * (3 * j + k)] = -r.z * ar - r.y * ai + r.x * br + r.w * bi;\n"
    "        m[2 * (3 * j + k) + 1] = -r.z * ai + r.y * ar + r.x * bi - r.w * br;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lat_su3_update(device float *links [[buffer(0)]],\n"
    "                           device const float *beta [[buffer(1)]],\n"
    "                           device LatState *st [[buffer(2)]],\n"
    "                           constant GaugeP &P [[buffer(3)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.half_v * P.r_cnt) return;\n"
    "    if (load_err(st) != 0u) return;\n"
    "    uint rl = gid / P.half_v;\n"
    "    uint j = gid - rl * P.half_v;\n"
    "    uint r = P.r_off + rl;\n"
    "    GGeo g = make_geo(P);\n"
    "    uint c[4];\n"
    "    uint v = gauge_color_site(P, j, c);\n"
    "    int mu = int(P.mu);\n"
    "    float A[18], W[18], Ul[18];\n"
    "    su3_staple(links, g, r, mu, v, c, A, 0u);\n"
    "    device float *U = lnk_ptr(links, g, r, mu, v, 18u);\n"
    "    for (int i = 0; i < 18; i++) Ul[i] = U[i];\n"
    "    m3_mul_nn(Ul, A, W);\n"
    "    uint2 key = uint2(P.k0, P.k1);\n"
    "    for (int gi = 0; gi < 3; gi++) {\n"
    "        int i = gi == 1 ? 1 : 0;\n"
    "        int jj = gi == 0 ? 1 : 2;\n"
    "        float ar = W[2 * (3 * i + i)], ai = W[2 * (3 * i + i) + 1];\n"
    "        float br = W[2 * (3 * i + jj)], bi = W[2 * (3 * i + jj) + 1];\n"
    "        float cr = W[2 * (3 * jj + i)], ci = W[2 * (3 * jj + i) + 1];\n"
    "        float dr = W[2 * (3 * jj + jj)], di = W[2 * (3 * jj + jj) + 1];\n"
    "        float4 q = float4(0.5f * (ar + dr), 0.5f * (bi + ci), 0.5f * (br - cr), 0.5f * (ai - di));\n"
    "        float k = precise::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);\n"
    "        float4 Vd = float4(1.0f, 0.0f, 0.0f, 0.0f);\n"
    "        if (k > 0.0f) Vd = float4(q.x / k, -q.y / k, -q.z / k, -q.w / k);\n"
    "        float4 rr;\n"
    "        if (P.pass == 0u) {\n"
    "            if (!(k > 0.0f)) continue;\n"
    "            rr = q_mul(Vd, Vd);\n"
    "        } else {\n"
    "            float4 x;\n"
    "            float alpha = 2.0f * beta[rl] * k / 3.0f;\n"
    "            if (su2_sample(alpha, v, r, P.c2 + 4u * P.mu + uint(gi), key, x) == 0) continue;\n"
    "            rr = q_mul(x, Vd);\n"
    "        }\n"
    "        apply_sub(Ul, i, jj, rr);\n"
    "        apply_sub(W, i, jj, rr);\n"
    "    }\n"
    "    m3_reunit(Ul);\n"
    "    for (int i = 0; i < 18; i++) U[i] = Ul[i];\n"
    "}\n"
    "\n";

static const char *const kLatMslPart3 =
    "// ---------------------------------------------------------------------------\n"
    "// Pillar 5: observables (double-float partial sums per chunk of sites)\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "struct SObsP {\n"
    "    uint nx;\n"
    "    uint ny;\n"
    "    uint nz;\n"
    "    uint dim;\n"
    "    uint N;\n"
    "    uint kind;\n"
    "    uint nc;\n"
    "    uint q;\n"
    "    uint r_off;\n"
    "    uint r_cnt;\n"
    "    uint nchunk;\n"
    "    uint S;\n"
    "    uint r_max;\n"
    "    uint n_acc;\n"
    "    uint full;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "static inline uint spin_nb(constant SObsP &P, uint x, uint y, uint z, uint a, uint d) {\n"
    "    if (a == 0u) {\n"
    "        uint t = x + d;\n"
    "        while (t >= P.nx) t -= P.nx;\n"
    "        return (z * P.ny + y) * P.nx + t;\n"
    "    }\n"
    "    if (a == 1u) {\n"
    "        uint t = y + d;\n"
    "        while (t >= P.ny) t -= P.ny;\n"
    "        return (z * P.ny + t) * P.nx + x;\n"
    "    }\n"
    "    uint t = z + d;\n"
    "    while (t >= P.nz) t -= P.nz;\n"
    "    return (t * P.ny + y) * P.nx + x;\n"
    "}\n"
    "\n"
    "static inline float spin_corr(constant SObsP &P, device const uchar *cfg, uint r, uint v,\n"
    "                              uint x, uint y, uint z, uint d) {\n"
    "    float sum = 0.0f;\n"
    "    if (P.kind <= 1u) {\n"
    "        device const char *s = (device const char *)cfg + (ulong)r * P.N;\n"
    "        int sv = s[v];\n"
    "        int acc = 0;\n"
    "        for (uint a = 0u; a < P.dim; a++) {\n"
    "            int sw = s[spin_nb(P, x, y, z, a, d)];\n"
    "            acc += P.kind == 0u ? sv * sw : (sv == sw ? 1 : 0);\n"
    "        }\n"
    "        sum = float(acc);\n"
    "    } else {\n"
    "        device const float *s = (device const float *)cfg + (ulong)r * P.N * P.nc;\n"
    "        for (uint a = 0u; a < P.dim; a++) {\n"
    "            uint w = spin_nb(P, x, y, z, a, d);\n"
    "            float dot = 0.0f;\n"
    "            for (uint c = 0u; c < P.nc; c++) dot += s[(ulong)v * P.nc + c] * s[(ulong)w * P.nc + c];\n"
    "            sum += dot;\n"
    "        }\n"
    "    }\n"
    "    return sum;\n"
    "}\n"
    "\n"
    "kernel void lat_spin_obs(device const uchar *cfg [[buffer(0)]],\n"
    "                         device const float *phi [[buffer(1)]],\n"
    "                         device float2 *part [[buffer(2)]],\n"
    "                         device LatState *st [[buffer(3)]],\n"
    "                         constant SObsP &P [[buffer(4)]],\n"
    "                         uint tg [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]],\n"
    "                         uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                         uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float2 red[8];\n"
    "    if (load_err(st) != 0u) return;\n"
    "    uint rl = tg / P.nchunk;\n"
    "    uint chunk = tg - rl * P.nchunk;\n"
    "    uint r = P.r_off + rl;\n"
    "    uint lo = chunk * P.S;\n"
    "    uint hi = min(P.N, lo + P.S);\n"
    "    float2 a[8];\n"
    "    for (int k = 0; k < 8; k++) a[k] = float2(0.0f);\n"
    "    for (uint v = lo + tid; v < hi; v += 256u) {\n"
    "        uint x = v % P.nx;\n"
    "        uint row = v / P.nx;\n"
    "        uint y = row % P.ny, z = row / P.ny;\n"
    "        float sgn = ((x + y + z) & 1u) != 0u ? -1.0f : 1.0f;\n"
    "        float ph0 = 0.0f, ph1 = 0.0f, ph2 = 0.0f, fld = 0.0f;\n"
    "        if (P.kind == 0u) {\n"
    "            float s = float(((device const char *)cfg)[(ulong)r * P.N + v]);\n"
    "            ph0 = s;\n"
    "            fld = s;\n"
    "        } else if (P.kind == 1u) {\n"
    "            int s = ((device const char *)cfg)[(ulong)r * P.N + v];\n"
    "            ph0 = phi[2 * s];\n"
    "            ph1 = phi[2 * s + 1];\n"
    "            fld = s == 0 ? 1.0f : 0.0f;\n"
    "        } else {\n"
    "            device const float *s = (device const float *)cfg + ((ulong)r * P.N + v) * P.nc;\n"
    "            ph0 = s[0];\n"
    "            ph1 = s[1];\n"
    "            if (P.nc == 3u) ph2 = s[2];\n"
    "            fld = s[0];\n"
    "        }\n"
    "        a[0] = df_add(a[0], float2(spin_corr(P, cfg, r, v, x, y, z, 1u), 0.0f));\n"
    "        a[1] = df_add(a[1], float2(fld, 0.0f));\n"
    "        a[2] = df_add(a[2], float2(ph0, 0.0f));\n"
    "        a[3] = df_add(a[3], float2(ph1, 0.0f));\n"
    "        a[4] = df_add(a[4], float2(ph2, 0.0f));\n"
    "        a[5] = df_add(a[5], float2(sgn * ph0, 0.0f));\n"
    "        a[6] = df_add(a[6], float2(sgn * ph1, 0.0f));\n"
    "        a[7] = df_add(a[7], float2(sgn * ph2, 0.0f));\n"
    "    }\n"
    "    device float2 *out = part + ((ulong)rl * P.nchunk + chunk) * P.n_acc;\n"
    "    for (int k = 0; k < 8; k++) {\n"
    "        float2 t = tg_df_reduce(a[k], red, tid, sg, sid, 8u);\n"
    "        if (tid == 0u) out[k] = t;\n"
    "    }\n"
    "    if (P.full == 0u) return;\n"
    "    for (uint d = 0u; d <= P.r_max; d++) {\n"
    "        float2 c = float2(0.0f);\n"
    "        for (uint v = lo + tid; v < hi; v += 256u) {\n"
    "            uint x = v % P.nx;\n"
    "            uint row = v / P.nx;\n"
    "            uint y = row % P.ny, z = row / P.ny;\n"
    "            c = df_add(c, float2(spin_corr(P, cfg, r, v, x, y, z, d), 0.0f));\n"
    "        }\n"
    "        float2 t = tg_df_reduce(c, red, tid, sg, sid, 8u);\n"
    "        if (tid == 0u) out[8u + d] = t;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct GObsP {\n"
    "    uint L0;\n"
    "    uint L1;\n"
    "    uint L2;\n"
    "    uint L3;\n"
    "    uint st1;\n"
    "    uint st2;\n"
    "    uint st3;\n"
    "    uint V;\n"
    "    uint r_off;\n"
    "    uint r_cnt;\n"
    "    uint nchunk;\n"
    "    uint S;\n"
    "    uint mode; // 0 unsmeared plaquette only, 1 sweep, 2 full\n"
    "    uint r_max;\n"
    "    uint t_max;\n"
    "    uint n_acc;\n"
    "};\n"
    "\n"
    "template <bool SU3, typename PA, typename PB>\n"
    "static inline void gmul2(PA a, PB b, thread float *c) {\n"
    "    if (SU3) {\n"
    "        m3_mul_nn(a, b, c);\n"
    "    } else {\n"
    "        float4 o = q_mul(ld4(a), ld4(b));\n"
    "        c[0] = o.x;\n"
    "        c[1] = o.y;\n"
    "        c[2] = o.z;\n"
    "        c[3] = o.w;\n"
    "    }\n"
    "}\n"
    "\n"
    "template <bool SU3>\n"
    "static inline void gident(thread float *u) {\n"
    "    if (SU3) {\n"
    "        m3_identity(u);\n"
    "    } else {\n"
    "        u[0] = 1.0f;\n"
    "        u[1] = 0.0f;\n"
    "        u[2] = 0.0f;\n"
    "        u[3] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "template <bool SU3>\n"
    "static inline float gretr(thread const float *a, thread const float *b) {\n"
    "    if (SU3) return m3_retr_nd(a, b) / 3.0f;\n"
    "    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];\n"
    "}\n"
    "\n"
    "template <bool SU3>\n"
    "static inline void gcopy(thread const float *a, thread float *b) {\n"
    "    for (int i = 0; i < (SU3 ? 18 : 4); i++) b[i] = a[i];\n"
    "}\n"
    "\n"
    "enum { GA_P = 0, GA_PS = 1, GA_PT = 2, GA_RECT = 3, GA_LRE = 4, GA_LIM = 5, GA_P0 = 6, GA_LINK = 7 };\n"
    "\n"
    "template <bool SU3>\n"
    "static inline void gauge_obs_impl(device const float *links, device float2 *part,\n"
    "                                  device LatState *st, constant GObsP &P,\n"
    "                                  uint tg, uint tid, uint sg, uint sid,\n"
    "                                  threadgroup float2 *red, threadgroup float2 *wacc) {\n"
    "    if (load_err(st) != 0u) return;\n"
    "    const uint nf = SU3 ? 18u : 4u;\n"
    "    GGeo g = make_geo(P);\n"
    "    uint rl = tg / P.nchunk;\n"
    "    uint chunk = tg - rl * P.nchunk;\n"
    "    uint r = P.r_off + rl;\n"
    "    uint lo = chunk * P.S;\n"
    "    uint hi = min(P.V, lo + P.S);\n"
    "    uint nw = P.r_max * P.t_max;\n"
    "    for (uint i = tid; i < 128u; i += 64u) wacc[i] = float2(0.0f);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float2 acc[8];\n"
    "    for (int k = 0; k < 8; k++) acc[k] = float2(0.0f);\n"
    "    device const float *L = links + (ulong)r * 4u * g.V * nf;\n"
    "    for (uint base = lo; base < hi; base += 64u) {\n"
    "        uint vr = base + tid;\n"
    "        bool act = vr < hi;\n"
    "        uint v = act ? vr : lo;\n"
    "        float wgt = act ? 1.0f : 0.0f;\n"
    "        uint c[4];\n"
    "        site_coords(g, v, c);\n"
    "        float a[18], b[18], t[18];\n"
    "        for (int mu = 0; mu < 4; mu++) {\n"
    "            uint vpm = shift_up(g, v, c[mu], mu);\n"
    "            if (P.mode != 0u) {\n"
    "                device const float *u = L + ((ulong)mu * g.V + v) * nf;\n"
    "                float lk = SU3 ? (u[0] + u[8] + u[16]) / 3.0f : u[0];\n"
    "                acc[GA_LINK] = df_add(acc[GA_LINK], float2(wgt * lk, 0.0f));\n"
    "            }\n"
    "            for (int nu = mu + 1; nu < 4; nu++) {\n"
    "                uint vpn = shift_up(g, v, c[nu], nu);\n"
    "                gmul2<SU3>(L + ((ulong)mu * g.V + v) * nf, L + ((ulong)nu * g.V + vpm) * nf, a);\n"
    "                gmul2<SU3>(L + ((ulong)nu * g.V + v) * nf, L + ((ulong)mu * g.V + vpn) * nf, b);\n"
    "                float p = wgt * gretr<SU3>(a, b);\n"
    "                if (P.mode == 0u) {\n"
    "                    acc[GA_P0] = df_add(acc[GA_P0], float2(p, 0.0f));\n"
    "                    continue;\n"
    "                }\n"
    "                acc[GA_P] = df_add(acc[GA_P], float2(p, 0.0f));\n"
    "                if (nu == 3) acc[GA_PT] = df_add(acc[GA_PT], float2(p, 0.0f));\n"
    "                else acc[GA_PS] = df_add(acc[GA_PS], float2(p, 0.0f));\n"
    "                if (P.mode == 1u) continue;\n"
    "                uint vp2m = shift_up(g, vpm, (c[mu] + 1u) % g.L[mu], mu);\n"
    "                uint vpmn = shift_up(g, vpm, c[nu], nu);\n"
    "                gmul2<SU3>(L + ((ulong)mu * g.V + v) * nf, L + ((ulong)mu * g.V + vpm) * nf, a);\n"
    "                gmul2<SU3>(a, L + ((ulong)nu * g.V + vp2m) * nf, t);\n"
    "                gmul2<SU3>(L + ((ulong)nu * g.V + v) * nf, L + ((ulong)mu * g.V + vpn) * nf, a);\n"
    "                gmul2<SU3>(a, L + ((ulong)mu * g.V + vpmn) * nf, b);\n"
    "                float rc = gretr<SU3>(t, b);\n"
    "                uint vp2n = shift_up(g, vpn, (c[nu] + 1u) % g.L[nu], nu);\n"
    "                gmul2<SU3>(L + ((ulong)mu * g.V + v) * nf, L + ((ulong)nu * g.V + vpm) * nf, a);\n"
    "                gmul2<SU3>(a, L + ((ulong)nu * g.V + vpmn) * nf, t);\n"
    "                gmul2<SU3>(L + ((ulong)nu * g.V + v) * nf, L + ((ulong)nu * g.V + vpn) * nf, a);\n"
    "                gmul2<SU3>(a, L + ((ulong)mu * g.V + vp2n) * nf, b);\n"
    "                rc += gretr<SU3>(t, b);\n"
    "                acc[GA_RECT] = df_add(acc[GA_RECT], float2(wgt * rc, 0.0f));\n"
    "            }\n"
    "        }\n"
    "        if (P.mode != 0u && c[3] == 0u && act) {\n"
    "            float p[18];\n"
    "            gident<SU3>(p);\n"
    "            uint w = v;\n"
    "            for (uint tt = 0u; tt < g.L[3]; tt++) {\n"
    "                gmul2<SU3>(p, L + ((ulong)3u * g.V + w) * nf, t);\n"
    "                gcopy<SU3>(t, p);\n"
    "                w += g.s[3];\n"
    "            }\n"
    "            if (SU3) {\n"
    "                acc[GA_LRE] = df_add(acc[GA_LRE], float2((p[0] + p[8] + p[16]) / 3.0f, 0.0f));\n"
    "                acc[GA_LIM] = df_add(acc[GA_LIM], float2((p[1] + p[9] + p[17]) / 3.0f, 0.0f));\n"
    "            } else {\n"
    "                acc[GA_LRE] = df_add(acc[GA_LRE], float2(p[0], 0.0f));\n"
    "            }\n"
    "        }\n"
    "        if (P.mode != 2u || nw == 0u) continue;\n"
    "        float s0[18], tl[18], tr[18], stp[18], m1[18], m2[18];\n"
    "        for (int i = 0; i < 3; i++) {\n"
    "            for (uint R = 1u; R <= P.r_max; R++) {\n"
    "                gident<SU3>(s0);\n"
    "                for (uint k = 0u; k < R; k++) {\n"
    "                    uint w = shift_k(g, v, c[i], i, k);\n"
    "                    gmul2<SU3>(s0, L + ((ulong)i * g.V + w) * nf, t);\n"
    "                    gcopy<SU3>(t, s0);\n"
    "                }\n"
    "                uint vR = shift_k(g, v, c[i], i, R);\n"
    "                uint cR[4] = {c[0], c[1], c[2], c[3]};\n"
    "                cR[i] = (c[i] + R) % g.L[i];\n"
    "                gident<SU3>(tl);\n"
    "                gident<SU3>(tr);\n"
    "                for (uint T = 1u; T <= P.t_max; T++) {\n"
    "                    uint wl = shift_k(g, v, c[3], 3, T - 1u);\n"
    "                    uint wr = shift_k(g, vR, cR[3], 3, T - 1u);\n"
    "                    gmul2<SU3>(tl, L + ((ulong)3u * g.V + wl) * nf, t);\n"
    "                    gcopy<SU3>(t, tl);\n"
    "                    gmul2<SU3>(tr, L + ((ulong)3u * g.V + wr) * nf, t);\n"
    "                    gcopy<SU3>(t, tr);\n"
    "                    uint vT = shift_k(g, v, c[3], 3, T);\n"
    "                    uint cTi = c[i];\n"
    "                    gident<SU3>(stp);\n"
    "                    for (uint k = 0u; k < R; k++) {\n"
    "                        uint w = shift_k(g, vT, cTi, i, k);\n"
    "                        gmul2<SU3>(stp, L + ((ulong)i * g.V + w) * nf, t);\n"
    "                        gcopy<SU3>(t, stp);\n"
    "                    }\n"
    "                    gmul2<SU3>(s0, tr, m1);\n"
    "                    gmul2<SU3>(tl, stp, m2);\n"
    "                    float wv = wgt * gretr<SU3>(m1, m2);\n"
    "                    float2 s = simd_df_sum(float2(wv, 0.0f));\n"
    "                    uint ch = (R - 1u) * P.t_max + (T - 1u);\n"
    "                    if (sid == 0u) wacc[sg * 64u + ch] = df_add(wacc[sg * 64u + ch], s);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    device float2 *out = part + ((ulong)rl * P.nchunk + chunk) * P.n_acc;\n"
    "    for (int k = 0; k < 8; k++) {\n"
    "        if (P.mode == 0u && k != GA_P0) continue;\n"
    "        if (P.mode != 0u && k == GA_P0) continue;\n"
    "        float2 t2 = tg_df_reduce(acc[k], red, tid, sg, sid, 2u);\n"
    "        if (tid == 0u) out[k] = t2;\n"
    "    }\n"
    "    if (P.mode != 2u) return;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint ch = tid; ch < nw; ch += 64u) out[8u + ch] = df_add(wacc[ch], wacc[64u + ch]);\n"
    "}\n"
    "\n"
    "kernel void lat_gauge_obs_su2(device const float *links [[buffer(0)]],\n"
    "                              device float2 *part [[buffer(1)]],\n"
    "                              device LatState *st [[buffer(2)]],\n"
    "                              constant GObsP &P [[buffer(3)]],\n"
    "                              uint tg [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]],\n"
    "                              uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                              uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float2 red[2];\n"
    "    threadgroup float2 wacc[128];\n"
    "    gauge_obs_impl<false>(links, part, st, P, tg, tid, sg, sid, red, wacc);\n"
    "}\n"
    "\n"
    "kernel void lat_gauge_obs_su3(device const float *links [[buffer(0)]],\n"
    "                              device float2 *part [[buffer(1)]],\n"
    "                              device LatState *st [[buffer(2)]],\n"
    "                              constant GObsP &P [[buffer(3)]],\n"
    "                              uint tg [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]],\n"
    "                              uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                              uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float2 red[2];\n"
    "    threadgroup float2 wacc[128];\n"
    "    gauge_obs_impl<true>(links, part, st, P, tg, tid, sg, sid, red, wacc);\n"
    "}\n"
    "\n"
    "struct RedP {\n"
    "    uint r_cnt;\n"
    "    uint nchunk;\n"
    "    uint n_acc;\n"
    "    uint ch_lo;\n"
    "};\n"
    "\n"
    "kernel void lat_reduce_chunks(device const float2 *part [[buffer(0)]],\n"
    "                              device float2 *acc [[buffer(1)]],\n"
    "                              device LatState *st [[buffer(2)]],\n"
    "                              constant RedP &P [[buffer(3)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.r_cnt * P.n_acc) return;\n"
    "    if (load_err(st) != 0u) return;\n"
    "    uint rl = gid / P.n_acc;\n"
    "    uint ch = gid - rl * P.n_acc;\n"
    "    float2 t = float2(0.0f);\n"
    "    for (uint c = 0u; c < P.nchunk; c++) {\n"
    "        t = df_add(t, part[((ulong)rl * P.nchunk + c) * P.n_acc + ch]);\n"
    "    }\n"
    "    acc[(ulong)rl * P.n_acc + ch] = t;\n"
    "}\n"
    "\n"
    "struct SFinP {\n"
    "    uint r_cnt;\n"
    "    uint n_acc;\n"
    "    uint r_max;\n"
    "    uint N;\n"
    "    uint dim;\n"
    "    uint kind;\n"
    "    uint q;\n"
    "    uint full;\n"
    "    uint stride;\n"
    "    uint obs_roff;\n"
    "    uint pad0;\n"
    "    uint pad1;\n"
    "    float J;\n"
    "    float p0;\n"
    "    float p1;\n"
    "    float p2;\n"
    "};\n"
    "\n"
    "static inline float dfv(float2 a) { return a.x + a.y; }\n"
    "\n"
    "kernel void lat_spin_final(device const float2 *acc [[buffer(0)]],\n"
    "                           device const float *field [[buffer(1)]],\n"
    "                           device float *obs [[buffer(2)]],\n"
    "                           device LatState *st [[buffer(3)]],\n"
    "                           constant SFinP &P [[buffer(4)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.r_cnt) return;\n"
    "    if (load_err(st) != 0u) return;\n"
    "    device const float2 *a = acc + (ulong)gid * P.n_acc;\n"
    "    float n = float(P.N);\n"
    "    float J = P.J, h = field[gid];\n"
    "    float sc = max(fabs(J), fabs(h));\n"
    "    float e = 0.0f;\n"
    "    if (sc > 0.0f) {\n"
    "        float es = -(J / sc) * (dfv(a[0]) / n) - (h / sc) * (dfv(a[1]) / n);\n"
    "        e = es * sc;\n"
    "    }\n"
    "    if (!isfinite(e)) flag_err(st, 2u);\n"
    "    float m0 = dfv(a[2]) / n, m1 = dfv(a[3]) / n, m2 = dfv(a[4]) / n;\n"
    "    float s0 = dfv(a[5]) / n, s1 = dfv(a[6]) / n, s2 = dfv(a[7]) / n;\n"
    "    float am = precise::sqrt(m0 * m0 + m1 * m1 + m2 * m2);\n"
    "    float as = precise::sqrt(s0 * s0 + s1 * s1 + s2 * s2);\n"
    "    device float *o = obs + (ulong)(gid + P.obs_roff) * P.stride;\n"
    "    if (P.full == 0u) {\n"
    "        o[0] = e;\n"
    "        o[1] = m0;\n"
    "        o[2] = am;\n"
    "        o[3] = as;\n"
    "        return;\n"
    "    }\n"
    "    o[0] = e;\n"
    "    o[1] = m0;\n"
    "    o[2] = m1;\n"
    "    o[3] = m2;\n"
    "    o[4] = am;\n"
    "    o[5] = as;\n"
    "    float nd = n * float(P.dim);\n"
    "    for (uint d = 0u; d <= P.r_max; d++) {\n"
    "        float c = dfv(a[8u + d]) / nd;\n"
    "        if (P.kind == 1u) c = (float(P.q) * c - 1.0f) / (float(P.q) - 1.0f);\n"
    "        o[6u + d] = c;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct GFinP {\n"
    "    uint r_cnt;\n"
    "    uint n_acc;\n"
    "    uint nw;\n"
    "    uint full;\n"
    "    uint V;\n"
    "    uint Vs;\n"
    "    uint stride;\n"
    "    uint obs_roff;\n"
    "    uint smeared;\n"
    "    uint pad0;\n"
    "    uint pad1;\n"
    "    uint pad2;\n"
    "};\n"
    "\n"
    "kernel void lat_gauge_final(device const float2 *acc [[buffer(0)]],\n"
    "                            device float *obs [[buffer(1)]],\n"
    "                            device LatState *st [[buffer(2)]],\n"
    "                            constant GFinP &P [[buffer(3)]],\n"
    "                            uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.r_cnt) return;\n"
    "    if (load_err(st) != 0u) return;\n"
    "    device const float2 *a = acc + (ulong)gid * P.n_acc;\n"
    "    float V = float(P.V), Vs = float(P.Vs);\n"
    "    float pl = dfv(a[GA_P]) / (6.0f * V);\n"
    "    float lre = dfv(a[GA_LRE]) / Vs;\n"
    "    float lim = dfv(a[GA_LIM]) / Vs;\n"
    "    float lk = dfv(a[GA_LINK]) / (4.0f * V);\n"
    "    device float *o = obs + (ulong)(gid + P.obs_roff) * P.stride;\n"
    "    if (P.full == 0u) {\n"
    "        o[0] = pl;\n"
    "        o[1] = lre;\n"
    "        o[2] = lim;\n"
    "        o[3] = lk;\n"
    "        return;\n"
    "    }\n"
    "    o[0] = pl;\n"
    "    o[1] = dfv(a[GA_PS]) / (3.0f * V);\n"
    "    o[2] = dfv(a[GA_PT]) / (3.0f * V);\n"
    "    o[3] = dfv(a[GA_RECT]) / (12.0f * V);\n"
    "    o[4] = lre;\n"
    "    o[5] = lim;\n"
    "    o[6] = P.smeared != 0u ? dfv(a[GA_P0]) / (6.0f * V) : pl;\n"
    "    o[7] = lk;\n"
    "    for (uint k = 0u; k < P.nw; k++) o[8u + k] = dfv(a[8u + k]) / (3.0f * V);\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Stout smearing (Morningstar-Peardon)\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "static inline void m3_expm_ah(thread const float *X, thread float *E) {\n"
    "    float n2 = 0.0f;\n"
    "    for (int i = 0; i < 18; i++) n2 += X[i] * X[i];\n"
    "    float nrm = precise::sqrt(n2);\n"
    "    int s = 0;\n"
    "    while (nrm > 0.5f && s < 40) {\n"
    "        nrm *= 0.5f;\n"
    "        s++;\n"
    "    }\n"
    "    float sc = ldexp(1.0f, -s);\n"
    "    float Y[18], T[18];\n"
    "    for (int i = 0; i < 18; i++) Y[i] = X[i] * sc;\n"
    "    m3_identity(E);\n"
    "    for (int k = 10; k >= 1; k--) {\n"
    "        m3_mul_nn(Y, E, T);\n"
    "        float inv = 1.0f / float(k);\n"
    "        m3_identity(E);\n"
    "        for (int i = 0; i < 18; i++) E[i] += T[i] * inv;\n"
    "    }\n"
    "    for (int i = 0; i < s; i++) {\n"
    "        m3_mul_nn(E, E, T);\n"
    "        for (int k = 0; k < 18; k++) E[k] = T[k];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lat_smear(device const float *src [[buffer(0)]],\n"
    "                      device float *dst [[buffer(1)]],\n"
    "                      device LatState *st [[buffer(2)]],\n"
    "                      constant GaugeP &P [[buffer(3)]],\n"
    "                      uint gid [[thread_position_in_grid]]) {\n"
    "    // P.pass carries su3 (1) or su2 (0); P.r_off the source replica offset.\n"
    "    if (gid >= P.V * 4u * P.r_cnt) return;\n"
    "    if (load_err(st) != 0u) return;\n"
    "    GGeo g = make_geo(P);\n"
    "    uint rl = gid / (4u * P.V);\n"
    "    uint rem = gid - rl * 4u * P.V;\n"
    "    int mu = int(rem / P.V);\n"
    "    uint v = rem - uint(mu) * P.V;\n"
    "    uint rs = P.r_off + rl;\n"
    "    uint c[4];\n"
    "    site_coords(g, v, c);\n"
    "    if (P.pass != 0u) {\n"
    "        device const float *u = lnk_ptr(src, g, rs, mu, v, 18u);\n"
    "        device float *o = lnk_ptr(dst, g, rl, mu, v, 18u);\n"
    "        if (P.spatial != 0u && mu == 3) {\n"
    "            for (int i = 0; i < 18; i++) o[i] = u[i];\n"
    "            return;\n"
    "        }\n"
    "        float A[18], W[18], X[18], E[18], O[18];\n"
    "        su3_staple(src, g, rs, mu, v, c, A, P.spatial);\n"
    "        m3_mul_nn(u, A, W);\n"
    "        for (int i = 0; i < 3; i++) {\n"
    "            for (int j = 0; j < 3; j++) {\n"
    "                float wr = W[2 * (3 * j + i)];\n"
    "                float wi = -W[2 * (3 * j + i) + 1];\n"
    "                float vr = W[2 * (3 * i + j)];\n"
    "                float vi = W[2 * (3 * i + j) + 1];\n"
    "                X[2 * (3 * i + j)] = 0.5f * P.rho * (wr - vr);\n"
    "                X[2 * (3 * i + j) + 1] = 0.5f * P.rho * (wi - vi);\n"
    "            }\n"
    "        }\n"
    "        float tr = (X[1] + X[9] + X[17]) / 3.0f;\n"
    "        X[1] -= tr;\n"
    "        X[9] -= tr;\n"
    "        X[17] -= tr;\n"
    "        m3_expm_ah(X, E);\n"
    "        m3_mul_nn(E, u, O);\n"
    "        m3_reunit(O);\n"
    "        for (int i = 0; i < 18; i++) o[i] = O[i];\n"
    "        return;\n"
    "    }\n"
    "    device const float *u = lnk_ptr(src, g, rs, mu, v, 4u);\n"
    "    device float *o = lnk_ptr(dst, g, rl, mu, v, 4u);\n"
    "    if (P.spatial != 0u && mu == 3) {\n"
    "        for (int i = 0; i < 4; i++) o[i] = u[i];\n"
    "        return;\n"
    "    }\n"
    "    float4 A = su2_staple(src, g, rs, mu, v, c, P.spatial != 0u ? 3u : 4u);\n"
    "    float4 W = q_mul(ld4(u), A);\n"
    "    float om0 = -P.rho * W.y, om1 = -P.rho * W.z, om2 = -P.rho * W.w;\n"
    "    float th = precise::sqrt(om0 * om0 + om1 * om1 + om2 * om2);\n"
    "    float sc = th > 1.0e-4f ? precise::sin(th) / th : 1.0f - th * th / 6.0f;\n"
    "    float4 e = float4(precise::cos(th), sc * om0, sc * om1, sc * om2);\n"
    "    float4 out = q_normalize(q_mul(e, ld4(u)));\n"
    "    o[0] = out.x;\n"
    "    o[1] = out.y;\n"
    "    o[2] = out.z;\n"
    "    o[3] = out.w;\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Overflow-proof scaled replica summary (L_inf pre-scan, direct division)\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "struct SumP {\n"
    "    uint n;\n"
    "    uint stride;\n"
    "    uint ord_col;\n"
    "    uint ord_pair;\n"
    "    uint write_sum;\n"
    "    uint pad0;\n"
    "    uint pad1;\n"
    "    uint pad2;\n"
    "};\n"
    "\n"
    "static inline float sum_ord(device const float *o, constant SumP &P) {\n"
    "    if (P.ord_pair != 0u) {\n"
    "        float a = o[P.ord_col], b = o[P.ord_col + 1u];\n"
    "        return precise::sqrt(a * a + b * b);\n"
    "    }\n"
    "    return fabs(o[P.ord_col]);\n"
    "}\n"
    "\n"
    "kernel void lat_summary(device const float *obs [[buffer(0)]],\n"
    "                        device LatState *st [[buffer(1)]],\n"
    "                        device float *sum_out [[buffer(2)]],\n"
    "                        constant SumP &P [[buffer(3)]],\n"
    "                        uint tid [[thread_index_in_threadgroup]],\n"
    "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red_m[24];\n"
    "    threadgroup float2 red_s[8];\n"
    "    uint ef = load_err(st);\n"
    "    if (ef != 0u) {\n"
    "        if (tid == 0u && P.write_sum != 0u) {\n"
    "            sum_out[0] = 0.0f;\n"
    "            sum_out[1] = 0.0f;\n"
    "            sum_out[2] = 0.0f;\n"
    "            sum_out[3] = err_to_f32(ef);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    for (uint i = tid; i < P.n; i += 256u) {\n"
    "        device const float *o = obs + (ulong)i * P.stride;\n"
    "        float v0 = o[0], v1 = sum_ord(o, P), v2 = o[3];\n"
    "        if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2)) bad = 1u;\n"
    "        m0 = max(m0, fabs(v0));\n"
    "        m1 = max(m1, fabs(v1));\n"
    "        m2 = max(m2, fabs(v2));\n"
    "    }\n"
    "    m0 = simd_max(m0);\n"
    "    m1 = simd_max(m1);\n"
    "    m2 = simd_max(m2);\n"
    "    bad = simd_or(bad);\n"
    "    if (sid == 0u) {\n"
    "        red_m[sg] = m0;\n"
    "        red_m[8u + sg] = m1;\n"
    "        red_m[16u + sg] = m2;\n"
    "        if (bad != 0u) red_m[sg] = INFINITY;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;\n"
    "    for (uint i = 0u; i < 8u; i++) {\n"
    "        g0 = max(g0, red_m[i]);\n"
    "        g1 = max(g1, red_m[8u + i]);\n"
    "        g2 = max(g2, red_m[16u + i]);\n"
    "    }\n"
    "    bool fin = isfinite(g0) && isfinite(g1) && isfinite(g2);\n"
    "    float sc0 = (fin && g0 > 0.0f) ? g0 : 1.0f;\n"
    "    float sc1 = (fin && g1 > 0.0f) ? g1 : 1.0f;\n"
    "    float sc2 = (fin && g2 > 0.0f) ? g2 : 1.0f;\n"
    "    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f);\n"
    "    if (fin) {\n"
    "        for (uint i = tid; i < P.n; i += 256u) {\n"
    "            device const float *o = obs + (ulong)i * P.stride;\n"
    "            a0 = df_add(a0, float2(o[0] / sc0, 0.0f));\n"
    "            a1 = df_add(a1, float2(sum_ord(o, P) / sc1, 0.0f));\n"
    "            a2 = df_add(a2, float2(o[3] / sc2, 0.0f));\n"
    "        }\n"
    "    }\n"
    "    float2 t0 = tg_df_reduce(a0, red_s, tid, sg, sid, 8u);\n"
    "    float2 t1 = tg_df_reduce(a1, red_s, tid, sg, sid, 8u);\n"
    "    float2 t2 = tg_df_reduce(a2, red_s, tid, sg, sid, 8u);\n"
    "    if (tid == 0u) {\n"
    "        if (!fin) flag_err(st, 1u);\n"
    "        st->s0_hi = t0.x;\n"
    "        st->s0_lo = t0.y;\n"
    "        st->s1_hi = t1.x;\n"
    "        st->s1_lo = t1.y;\n"
    "        st->s2_hi = t2.x;\n"
    "        st->s2_lo = t2.y;\n"
    "        st->scale0 = sc0;\n"
    "        st->scale1 = sc1;\n"
    "        st->scale2 = sc2;\n"
    "        if (P.write_sum != 0u) {\n"
    "            float nn = float(P.n);\n"
    "            sum_out[0] = fin ? (dfv(t0) / nn) * sc0 : 0.0f;\n"
    "            sum_out[1] = fin ? (dfv(t1) / nn) * sc1 : 0.0f;\n"
    "            sum_out[2] = fin ? (dfv(t2) / nn) * sc2 : 0.0f;\n"
    "            sum_out[3] = fin ? 0.0f : 1.0f;\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Pipeline States (ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

typedef struct lat_gpu_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> check_copy;
    id<MTLComputePipelineState> ising_half;
    id<MTLComputePipelineState> vec_half;
    id<MTLComputePipelineState> su2_update;
    id<MTLComputePipelineState> su3_update;
    id<MTLComputePipelineState> spin_obs;
    id<MTLComputePipelineState> gauge_obs_su2;
    id<MTLComputePipelineState> gauge_obs_su3;
    id<MTLComputePipelineState> reduce_chunks;
    id<MTLComputePipelineState> spin_final;
    id<MTLComputePipelineState> gauge_final;
    id<MTLComputePipelineState> smear;
    id<MTLComputePipelineState> summary;
    struct lat_gpu_cache *next;
} lat_gpu_cache;

static pthread_mutex_t g_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static lat_gpu_cache *g_cache_head = NULL;

static void free_lat_cache(lat_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    c->zero_u32 = nil;
    c->check_copy = nil;
    c->ising_half = nil;
    c->vec_half = nil;
    c->su2_update = nil;
    c->su3_update = nil;
    c->spin_obs = nil;
    c->gauge_obs_su2 = nil;
    c->gauge_obs_su3 = nil;
    c->reduce_chunks = nil;
    c->spin_final = nil;
    c->gauge_final = nil;
    c->smear = nil;
    c->summary = nil;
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

static lat_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_cache_lock);
    for (lat_gpu_cache *it = g_cache_head; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_cache_lock);
            return it;
        }
    }
    pthread_mutex_unlock(&g_cache_lock);

    NSString *src = [NSString stringWithFormat:@"%s\n%s\n%s", kLatMslPart1,
                                               kLatMslPart2, kLatMslPart3];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "lattice MSL compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        return NULL;
    }

    lat_gpu_cache *c = (lat_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msg_sz, "out of memory for lattice pipeline cache");
        return NULL;
    }
    c->registry_id = rid;
    c->lib = lib;

    #define BUILD_PSO(FIELD, NAME)                                             \
        do {                                                                   \
            c->FIELD = make_pso(dev, lib, @(NAME), msg, msg_sz);               \
            if (c->FIELD == nil) {                                             \
                free_lat_cache(c);                                             \
                return NULL;                                                   \
            }                                                                  \
        } while (0)

    BUILD_PSO(zero_u32, "lat_zero_u32");
    BUILD_PSO(check_copy, "lat_check_copy");
    BUILD_PSO(ising_half, "lat_ising_half");
    BUILD_PSO(vec_half, "lat_vec_half");
    BUILD_PSO(su2_update, "lat_su2_update");
    BUILD_PSO(su3_update, "lat_su3_update");
    BUILD_PSO(spin_obs, "lat_spin_obs");
    BUILD_PSO(gauge_obs_su2, "lat_gauge_obs_su2");
    BUILD_PSO(gauge_obs_su3, "lat_gauge_obs_su3");
    BUILD_PSO(reduce_chunks, "lat_reduce_chunks");
    BUILD_PSO(spin_final, "lat_spin_final");
    BUILD_PSO(gauge_final, "lat_gauge_final");
    BUILD_PSO(smear, "lat_smear");
    BUILD_PSO(summary, "lat_summary");
    #undef BUILD_PSO

    pthread_mutex_lock(&g_cache_lock);
    for (lat_gpu_cache *it = g_cache_head; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_cache_lock);
            free_lat_cache(c);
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
    LAT_SC_PART = 0,  // per-chunk double-float partial sums
    LAT_SC_ACC = 1,   // per-replica double-float channel totals
    LAT_SC_OBS = 2,   // per-replica observables when the caller passes none
    LAT_SC_SM0 = 3,   // stout smearing ping-pong
    LAT_SC_SM1 = 4,
    LAT_SC_DUMMY = 5,
    LAT_SC_PRIV_N = 6,

    LAT_SC_SH_STATE = 0,
    LAT_SC_SH_TBL = 1,   // Ising/Potts thresholds, O(n) couplings, or beta
    LAT_SC_SH_FIELD = 2, // per-replica field for spin energies
    LAT_SC_SH_PHI = 3,   // Potts (cos, sin) table
    LAT_SC_SH_N = 4
};

@interface BmLatScratch : NSObject {
  @public
    id<MTLBuffer> _priv[LAT_SC_PRIV_N];
    id<MTLBuffer> _sh[LAT_SC_SH_N];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmLatScratch
@end

static int ensure_priv(BmLatScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_priv[slot] != nil && sc->_priv[slot].length >= bytes) return 1;
    sc->_priv[slot] = nil;
    sc->_priv[slot] = [dev newBufferWithLength:bytes
                                       options:MTLResourceStorageModePrivate];
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmLatScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_sh[slot] != nil && sc->_sh[slot].length >= bytes) return 1;
    sc->_sh[slot] = nil;
    sc->_sh[slot] = [dev newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
    return sc->_sh[slot] != nil;
}

@interface BmLatScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmLatScratch *> *_slots;
}
- (BmLatScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmLatScratch *)sc;
@end

@implementation BmLatScratchPool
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
- (BmLatScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmLatScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmLatScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmLatScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmLatScratch *)sc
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
    LAT_OP_ISING = 0,
    LAT_OP_VEC = 1,
    LAT_OP_SU2 = 2,
    LAT_OP_SU3 = 3,
    LAT_OP_MEASURE = 4,
    LAT_OP_COUNT = 5
};

typedef struct lat_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} lat_hetero_state;

struct bm_gpu_lattice {
    bm_lattice_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    lat_gpu_cache *cache;
    BmLatScratch *sync_scratch;
    BmLatScratchPool *encode_pool;
    float user_split_frac;
    lat_hetero_state hetero[LAT_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_lattice_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static lat_gpu_cache *lazy_cache_build(bm_gpu_lattice *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    lat_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_lattice_build_lock);
    if (c->cache == NULL) {
        lat_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    lat_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_lattice_build_lock);
    return out;
}

static lat_gpu_cache *lazy_cache_get(const bm_gpu_lattice *ctx_in)
{
    return lazy_cache_build((bm_gpu_lattice *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_lattice *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + LAT_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_lattice *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime;
        const CFTimeInterval ge = cb.GPUEndTime;
        *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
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

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * LAT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = LAT_HETERO_RATE_WEIGHT * cur +
                (1.0 - LAT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > LAT_HETERO_OH_CAP_NS) ns = LAT_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static lat_hetero_state *hetero_slot(bm_gpu_lattice *eng, int op, uint64_t key)
{
    lat_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
    }
    return tr;
}

static int want_hetero_cal_wait(bm_gpu_lattice *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const lat_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < LAT_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_lattice *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    lat_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = LAT_HETERO_MIN_FRAC;
                return LAT_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < LAT_HETERO_MIN_FRAC) f = LAT_HETERO_MIN_FRAC;
        if (f > LAT_HETERO_MAX_FRAC) f = LAT_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= LAT_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)LAT_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 0ull;
}

static void hetero_record(bm_gpu_lattice *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    lat_hetero_state *tr = hetero_slot(eng, op, key);
    tr->calls++;
    tr->recal = ((tr->calls & 63u) == 0u) ? 1u : 0u;
    if (cpu_ns > 0ull && cpu_work > 0.0) {
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    }
    if (used_wait_ts && gpu_ns > 0ull && gpu_work > 0.0) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
}

static void hetero_record_cpu_only(bm_gpu_lattice *eng, int op, uint64_t key,
                                   double cpu_work, uint64_t cpu_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    lat_hetero_state *tr = hetero_slot(eng, op, key);
    tr->calls++;
    tr->recal = ((tr->calls & 63u) == 0u) ? 1u : 0u;
    if (cpu_ns > 0ull && cpu_work > 0.0) {
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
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

bm_status bm_gpu_lattice_create(void *device, void *queue,
                                bm_lattice_mode mode, bm_gpu_lattice **out,
                                char *message, size_t message_size)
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
        BmLatScratch *sync_sc = [[BmLatScratch alloc] init];
        BmLatScratchPool *pool = [[BmLatScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_lattice *eng = (bm_gpu_lattice *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_lattice");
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
    if (mode != BM_LATTICE_CPU && mode != BM_LATTICE_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_lattice_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_lattice_free(bm_gpu_lattice *ctx)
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

bm_status bm_gpu_lattice_set_split(bm_gpu_lattice *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation Jobs: one description shared by the sync, encode and HETERO paths
// ---------------------------------------------------------------------------

typedef struct lat_job {
    int op;
    uint32_t R;
    const bm_lattice_ising_desc *di;
    const bm_lattice_heisenberg_desc *dh;
    const bm_lattice_gauge_desc *dg;
    const bm_lattice_measure_desc *dm;
    const float *beta;
    const float *field;
    __unsafe_unretained id<MTLBuffer> in;
    __unsafe_unretained id<MTLBuffer> out;
    __unsafe_unretained id<MTLBuffer> obs;
    size_t rep_in;   // bytes per replica of in (and out)
    size_t rep_obs;  // bytes per replica of obs
    uint32_t obs_stride;
    double work;     // total site-update (or site-measure) work
} lat_job;

static int job_is_gauge(const lat_job *jb)
{
    if (jb->op == LAT_OP_SU2 || jb->op == LAT_OP_SU3) return 1;
    return jb->op == LAT_OP_MEASURE &&
           (jb->dm->field == BM_LATTICE_FIELD_SU2 ||
            jb->dm->field == BM_LATTICE_FIELD_SU3);
}

static int job_su3(const lat_job *jb)
{
    if (jb->op == LAT_OP_SU3) return 1;
    return jb->op == LAT_OP_MEASURE && jb->dm->field == BM_LATTICE_FIELD_SU3;
}

typedef struct lat_obs_plan {
    uint32_t nchunk;
    uint32_t S;
    uint32_t n_acc;
} lat_obs_plan;

static lat_obs_plan plan_obs(uint64_t sites, uint32_t r_cnt, uint32_t n_acc,
                             int gauge)
{
    lat_obs_plan p;
    const uint32_t tg = gauge ? LAT_GOBS_TG : LAT_SOBS_TG;
    const uint32_t target = gauge ? LAT_GOBS_TARGET_TGS : LAT_SOBS_TARGET_TGS;
    uint32_t want = ceil_div_u32(target, r_cnt);
    const uint32_t cap = ceil_div_u32(sites, tg);
    if (want > cap) want = cap;
    if (want == 0u) want = 1u;
    p.S = ceil_div_u32(sites, want);
    p.nchunk = ceil_div_u32(sites, p.S);
    p.n_acc = n_acc;
    return p;
}

static void enc_zero_state(id<MTLComputeCommandEncoder> enc, lat_gpu_cache *c,
                           id<MTLBuffer> state_buf)
{
    const uint32_t cnt = (uint32_t)(sizeof(lat_state) / sizeof(uint32_t));
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:state_buf offset:0u atIndex:0u];
    [enc setBytes:&cnt length:sizeof cnt atIndex:1u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static void enc_linear(id<MTLComputeCommandEncoder> enc, uint64_t n,
                       uint32_t tg)
{
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(n, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void enc_check(id<MTLComputeCommandEncoder> enc, lat_gpu_cache *c,
                      id<MTLBuffer> state, id<MTLBuffer> src, size_t src_off,
                      id<MTLBuffer> dst, size_t dst_off, uint32_t kind,
                      uint32_t q, uint32_t comps, uint32_t base,
                      uint32_t count, int do_copy, uint32_t host_err)
{
    lat_check_p p = {kind, q, comps, do_copy ? 1u : 0u,
                     base, count, host_err, 0u};
    uint32_t groups = ceil_div_u32(count, LAT_CHECK_TG);
    if (groups > LAT_CHECK_MAX_GROUPS) groups = LAT_CHECK_MAX_GROUPS;
    [enc setComputePipelineState:c->check_copy];
    [enc setBuffer:src offset:src_off atIndex:0u];
    [enc setBuffer:dst offset:dst_off atIndex:1u];
    [enc setBuffer:state offset:0u atIndex:2u];
    [enc setBytes:&p length:sizeof p atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(LAT_CHECK_TG, 1u, 1u)];
}

// Reduces per-chunk partials, finalizes per-replica observables into obs
// (the caller's buffer or scratch), and optionally runs the scaled summary.
static void enc_obs_tail(id<MTLComputeCommandEncoder> enc, lat_gpu_cache *c,
                         BmLatScratch *sc, int gauge, const void *fin_p,
                         size_t fin_len, const lat_obs_plan *pl,
                         uint32_t r_cnt, id<MTLBuffer> obs, size_t obs_off,
                         size_t obs_sum_off, const lat_sum_p *sp,
                         id<MTLBuffer> sum, size_t sum_off, int run_summary)
{
    lat_red_p rp = {r_cnt, pl->nchunk, pl->n_acc, 0u};
    [enc setComputePipelineState:c->reduce_chunks];
    [enc setBuffer:sc->_priv[LAT_SC_PART] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[LAT_SC_ACC] offset:0u atIndex:1u];
    [enc setBuffer:sc->_sh[LAT_SC_SH_STATE] offset:0u atIndex:2u];
    [enc setBytes:&rp length:sizeof rp atIndex:3u];
    enc_linear(enc, (uint64_t)r_cnt * pl->n_acc, LAT_LIN_TG);

    if (gauge) {
        [enc setComputePipelineState:c->gauge_final];
        [enc setBuffer:sc->_priv[LAT_SC_ACC] offset:0u atIndex:0u];
        [enc setBuffer:obs offset:obs_off atIndex:1u];
        [enc setBuffer:sc->_sh[LAT_SC_SH_STATE] offset:0u atIndex:2u];
        [enc setBytes:fin_p length:fin_len atIndex:3u];
    } else {
        [enc setComputePipelineState:c->spin_final];
        [enc setBuffer:sc->_priv[LAT_SC_ACC] offset:0u atIndex:0u];
        [enc setBuffer:sc->_sh[LAT_SC_SH_FIELD] offset:0u atIndex:1u];
        [enc setBuffer:obs offset:obs_off atIndex:2u];
        [enc setBuffer:sc->_sh[LAT_SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBytes:fin_p length:fin_len atIndex:4u];
    }
    enc_linear(enc, r_cnt, LAT_LIN_TG);

    if (!run_summary) return;
    id<MTLBuffer> sb = sum != nil ? sum : sc->_priv[LAT_SC_DUMMY];
    [enc setComputePipelineState:c->summary];
    [enc setBuffer:obs offset:obs_sum_off atIndex:0u];
    [enc setBuffer:sc->_sh[LAT_SC_SH_STATE] offset:0u atIndex:1u];
    [enc setBuffer:sb offset:(sum != nil ? sum_off : 0u) atIndex:2u];
    [enc setBytes:sp length:sizeof *sp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(LAT_SUM_TG, 1u, 1u)];
}

// Shared scratch for the observables pipeline; returns 0 on allocation
// failure. obs_scratch is set when the caller passes no obs buffer.
static int ensure_obs_scratch(BmLatScratch *sc, id<MTLDevice> dev,
                              const lat_obs_plan *pl, uint32_t r_cnt,
                              uint32_t stride, int need_obs_scratch)
{
    const size_t part = (size_t)r_cnt * pl->nchunk * pl->n_acc * 8u;
    const size_t acc = (size_t)r_cnt * pl->n_acc * 8u;
    if (!ensure_priv(sc, dev, LAT_SC_PART, part) ||
        !ensure_priv(sc, dev, LAT_SC_ACC, acc)) {
        return 0;
    }
    if (need_obs_scratch &&
        !ensure_priv(sc, dev, LAT_SC_OBS, (size_t)r_cnt * stride * 4u)) {
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Range Encoders (Validate + Scratch Before Encoder!)
// ---------------------------------------------------------------------------

static bm_status encode_spin_sweep(lat_gpu_cache *c, id<MTLDevice> dev,
                                   id<MTLCommandBuffer> cb, BmLatScratch *sc,
                                   const lat_job *jb, uint32_t r_off,
                                   uint32_t r_cnt, size_t in_off,
                                   size_t out_off, size_t obs_off,
                                   id<MTLBuffer> sum, size_t sum_off,
                                   int want_state, int zero_on_gpu,
                                   uint32_t host_err)
{
    const int vec = jb->op == LAT_OP_VEC;
    const bm_lattice_ising_desc *di = jb->di;
    const bm_lattice_heisenberg_desc *dh = jb->dh;
    const uint32_t nx = vec ? dh->nx : di->nx;
    const uint32_t ny = vec ? dh->ny : di->ny;
    const uint32_t nz = vec ? dh->nz : di->nz;
    const uint32_t dim = spin_dim(ny, nz);
    const uint32_t N = nx * ny * nz;
    const uint32_t nc = vec ? dh->n_comp : 1u;
    const uint32_t q = vec ? 0u : di->q;
    const int potts = !vec && di->model == BM_LATTICE_POTTS;
    const uint32_t kind = vec ? 2u : (potts ? 1u : 0u);
    const uint32_t update = vec ? (uint32_t)dh->update : (uint32_t)di->update;
    const uint32_t w = (potts && di->update == BM_LATTICE_METROPOLIS) ? 2u : 1u;
    const uint32_t half = N / 2u;
    const uint32_t groups = ceil_div_u32((uint64_t)half * w, 4u);
    const uint64_t seed = vec ? dh->seed : di->seed;
    const uint32_t n_sweeps = vec ? dh->n_sweeps : di->n_sweeps;
    const uint32_t sweep_off = vec ? dh->sweep_offset : di->sweep_offset;
    const float J = vec ? dh->coupling : di->coupling;
    const int need_obs = jb->obs != nil || sum != nil || want_state;
    const lat_obs_plan pl = plan_obs(N, r_cnt, 8u, 0);
    id<MTLComputePipelineState> upd = vec ? c->vec_half : c->ising_half;

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->check_copy, LAT_CHECK_TG);
    if (st == BM_OK) st = check_pso_tg(upd, LAT_UPD_TG);
    if (st == BM_OK && need_obs) {
        st = check_pso_tg(c->spin_obs, LAT_SOBS_TG);
        if (st == BM_OK) st = check_pso_tg(c->reduce_chunks, LAT_LIN_TG);
        if (st == BM_OK) st = check_pso_tg(c->spin_final, LAT_LIN_TG);
        if (st == BM_OK) st = check_pso_tg(c->summary, LAT_SUM_TG);
    }
    if (st != BM_OK) return st;

    const size_t tbl_bytes = vec ? (size_t)r_cnt * 16u
                                 : (size_t)r_cnt * LAT_TBL * sizeof(uint32_t);
    if (!ensure_sh(sc, dev, LAT_SC_SH_STATE, sizeof(lat_state)) ||
        !ensure_sh(sc, dev, LAT_SC_SH_TBL, tbl_bytes) ||
        !ensure_sh(sc, dev, LAT_SC_SH_FIELD, (size_t)r_cnt * sizeof(float)) ||
        !ensure_sh(sc, dev, LAT_SC_SH_PHI,
                   (size_t)BM_LATTICE_MAX_POTTS_Q * 2u * sizeof(float)) ||
        !ensure_priv(sc, dev, LAT_SC_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (need_obs &&
        !ensure_obs_scratch(sc, dev, &pl, r_cnt, BM_LATTICE_SWEEP_OBS,
                            jb->obs == nil)) {
        return BM_ERR_MEMORY;
    }

    float *fld = (float *)sc->_sh[LAT_SC_SH_FIELD].contents;
    for (uint32_t i = 0u; i < r_cnt; i++) {
        const uint32_t r = r_off + i;
        const float h = jb->field != NULL ? jb->field[r] : 0.0f;
        fld[i] = h;
        if (vec) {
            bm_lattice_vec_coupling(dh->coupling, jb->beta[r], h,
                                    (float *)sc->_sh[LAT_SC_SH_TBL].contents +
                                        (size_t)i * 4u);
        } else {
            bm_lattice_spin_table(di, jb->beta[r], h,
                                  (uint32_t *)sc->_sh[LAT_SC_SH_TBL].contents +
                                      (size_t)i * LAT_TBL);
        }
    }
    if (potts) {
        double cs[BM_LATTICE_MAX_POTTS_Q], sn[BM_LATTICE_MAX_POTTS_Q];
        bm_lattice_potts_phi(q, cs, sn);
        float *phi = (float *)sc->_sh[LAT_SC_SH_PHI].contents;
        for (uint32_t k = 0u; k < q; k++) {
            phi[2u * k] = (float)cs[k];
            phi[2u * k + 1u] = (float)sn[k];
        }
    }
    if (!zero_on_gpu) {
        memset(sc->_sh[LAT_SC_SH_STATE].contents, 0, sizeof(lat_state));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> state = sc->_sh[LAT_SC_SH_STATE];
    if (zero_on_gpu) enc_zero_state(enc, c, state);
    enc_check(enc, c, state, jb->in, in_off, jb->out, out_off, kind, q, nc,
              r_off * N, r_cnt * N, 1, host_err);

    lat_spin_p p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz;
    p.dim = dim;
    p.N = N;
    p.K = nx / 2u;
    p.half_n = half;
    p.groups = groups;
    p.r_off = r_off;
    p.r_cnt = r_cnt;
    p.k0 = (uint32_t)seed;
    p.k1 = (uint32_t)(seed >> 32);
    p.w = w;
    p.q = q;
    p.model = potts ? 1u : 0u;
    p.update = update;
    p.nc = nc;
    p.metro_step = vec ? dh->metro_step : 0.0f;
    [enc setComputePipelineState:upd];
    [enc setBuffer:jb->out offset:out_off atIndex:0u];
    [enc setBuffer:sc->_sh[LAT_SC_SH_TBL] offset:0u atIndex:1u];
    [enc setBuffer:state offset:0u atIndex:2u];
    const uint64_t n_thr = vec ? (uint64_t)half * r_cnt : (uint64_t)groups * r_cnt;
    for (uint32_t s = 0u; s < n_sweeps; s++) {
        if (!vec) {
            for (uint32_t col = 0u; col < 2u; col++) {
                p.color = col;
                p.c2 = 2u * (sweep_off + s) + col;
                [enc setBytes:&p length:sizeof p atIndex:3u];
                enc_linear(enc, n_thr, LAT_UPD_TG);
            }
            continue;
        }
        p.c2 = sweep_off + s;
        const uint32_t passes = dh->n_overrelax +
                                (dh->update != BM_LATTICE_UPDATE_NONE ? 1u : 0u);
        for (uint32_t ps = 0u; ps < passes; ps++) {
            p.pass = ps < dh->n_overrelax ? 0u : 1u;
            for (uint32_t col = 0u; col < 2u; col++) {
                p.color = col;
                [enc setBytes:&p length:sizeof p atIndex:3u];
                enc_linear(enc, n_thr, LAT_UPD_TG);
            }
        }
    }

    if (need_obs) {
        lat_sobs_p op = {nx, ny, nz, dim, N, kind, nc, q,
                         r_off, r_cnt, pl.nchunk, pl.S, 0u, pl.n_acc, 0u, 0u};
        [enc setComputePipelineState:c->spin_obs];
        [enc setBuffer:jb->out offset:out_off atIndex:0u];
        [enc setBuffer:sc->_sh[LAT_SC_SH_PHI] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LAT_SC_PART] offset:0u atIndex:2u];
        [enc setBuffer:state offset:0u atIndex:3u];
        [enc setBytes:&op length:sizeof op atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)pl.nchunk * r_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(LAT_SOBS_TG, 1u, 1u)];
        const int user = jb->obs != nil;
        lat_sfin_p fp;
        memset(&fp, 0, sizeof fp);
        fp.r_cnt = r_cnt;
        fp.n_acc = pl.n_acc;
        fp.N = N;
        fp.dim = dim;
        fp.kind = kind;
        fp.q = q;
        fp.stride = BM_LATTICE_SWEEP_OBS;
        fp.obs_roff = user ? r_off : 0u;
        fp.J = J;
        const lat_sum_p sp = {r_cnt, BM_LATTICE_SWEEP_OBS, 2u, 0u,
                              sum != nil ? 1u : 0u, 0u, 0u, 0u};
        id<MTLBuffer> ob = user ? jb->obs : sc->_priv[LAT_SC_OBS];
        const size_t oo = user ? obs_off : 0u;
        const size_t so = user ? obs_off + (size_t)r_off * jb->rep_obs : 0u;
        enc_obs_tail(enc, c, sc, 0, &fp, sizeof fp, &pl, r_cnt, ob, oo, so, &sp,
                     sum, sum_off, sum != nil || want_state);
    }
    [enc endEncoding];
    return BM_OK;
}

static void gauge_geometry(uint32_t nx, uint32_t ny, uint32_t nz, uint32_t nt,
                           lat_gauge_p *p)
{
    p->L0 = nx;
    p->L1 = ny;
    p->L2 = nz;
    p->L3 = nt;
    p->st1 = nx;
    p->st2 = nx * ny;
    p->st3 = nx * ny * nz;
    p->V = nx * ny * nz * nt;
    p->half_v = p->V / 2u;
    p->hx = nx / 2u;
}

static lat_gobs_p gobs_params(const lat_gauge_p *g, uint32_t r_off,
                              uint32_t r_cnt, const lat_obs_plan *pl,
                              uint32_t mode, uint32_t r_max, uint32_t t_max)
{
    lat_gobs_p o = {g->L0, g->L1, g->L2, g->L3, g->st1, g->st2, g->st3, g->V,
                    r_off, r_cnt, pl->nchunk, pl->S, mode, r_max, t_max,
                    pl->n_acc};
    return o;
}

static void enc_gauge_obs(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> pso, id<MTLBuffer> links,
                          size_t off, BmLatScratch *sc, const lat_gobs_p *op,
                          uint32_t r_cnt)
{
    [enc setComputePipelineState:pso];
    [enc setBuffer:links offset:off atIndex:0u];
    [enc setBuffer:sc->_priv[LAT_SC_PART] offset:0u atIndex:1u];
    [enc setBuffer:sc->_sh[LAT_SC_SH_STATE] offset:0u atIndex:2u];
    [enc setBytes:op length:sizeof *op atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)op->nchunk * r_cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(LAT_GOBS_TG, 1u, 1u)];
}

static bm_status encode_gauge_sweep(lat_gpu_cache *c, id<MTLDevice> dev,
                                    id<MTLCommandBuffer> cb, BmLatScratch *sc,
                                    const lat_job *jb, uint32_t r_off,
                                    uint32_t r_cnt, size_t in_off,
                                    size_t out_off, size_t obs_off,
                                    id<MTLBuffer> sum, size_t sum_off,
                                    int want_state, int zero_on_gpu,
                                    uint32_t host_err)
{
    const int su3 = jb->op == LAT_OP_SU3;
    const bm_lattice_gauge_desc *d = jb->dg;
    lat_gauge_p p;
    memset(&p, 0, sizeof p);
    gauge_geometry(d->nx, d->ny, d->nz, d->nt, &p);
    const int need_obs = jb->obs != nil || sum != nil || want_state;
    const lat_obs_plan pl = plan_obs(p.V, r_cnt, 8u, 1);
    id<MTLComputePipelineState> upd = su3 ? c->su3_update : c->su2_update;
    id<MTLComputePipelineState> gob = su3 ? c->gauge_obs_su3 : c->gauge_obs_su2;

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->check_copy, LAT_CHECK_TG);
    if (st == BM_OK) st = check_pso_tg(upd, LAT_GAUGE_TG);
    if (st == BM_OK && need_obs) {
        st = check_pso_tg(gob, LAT_GOBS_TG);
        if (st == BM_OK) st = check_pso_tg(c->reduce_chunks, LAT_LIN_TG);
        if (st == BM_OK) st = check_pso_tg(c->gauge_final, LAT_LIN_TG);
        if (st == BM_OK) st = check_pso_tg(c->summary, LAT_SUM_TG);
    }
    if (st != BM_OK) return st;
    if (!ensure_sh(sc, dev, LAT_SC_SH_STATE, sizeof(lat_state)) ||
        !ensure_sh(sc, dev, LAT_SC_SH_TBL, (size_t)r_cnt * sizeof(float)) ||
        !ensure_priv(sc, dev, LAT_SC_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (need_obs &&
        !ensure_obs_scratch(sc, dev, &pl, r_cnt, BM_LATTICE_SWEEP_OBS,
                            jb->obs == nil)) {
        return BM_ERR_MEMORY;
    }
    memcpy(sc->_sh[LAT_SC_SH_TBL].contents, jb->beta + r_off,
           (size_t)r_cnt * sizeof(float));
    if (!zero_on_gpu) {
        memset(sc->_sh[LAT_SC_SH_STATE].contents, 0, sizeof(lat_state));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> state = sc->_sh[LAT_SC_SH_STATE];
    if (zero_on_gpu) enc_zero_state(enc, c, state);
    enc_check(enc, c, state, jb->in, in_off, jb->out, out_off, su3 ? 4u : 3u,
              0u, 0u, r_off * 4u * p.V, r_cnt * 4u * p.V, 1, host_err);

    p.r_off = r_off;
    p.r_cnt = r_cnt;
    p.k0 = (uint32_t)d->seed;
    p.k1 = (uint32_t)(d->seed >> 32);
    [enc setComputePipelineState:upd];
    [enc setBuffer:jb->out offset:out_off atIndex:0u];
    [enc setBuffer:sc->_sh[LAT_SC_SH_TBL] offset:0u atIndex:1u];
    [enc setBuffer:state offset:0u atIndex:2u];
    const uint64_t n_thr = (uint64_t)p.half_v * r_cnt;
    const int hb = d->update == BM_LATTICE_HEATBATH;
    const uint32_t passes = d->n_overrelax + (hb ? 1u : 0u);
    for (uint32_t s = 0u; s < d->n_sweeps; s++) {
        p.c2 = 16u * (d->sweep_offset + s);
        for (uint32_t ps = 0u; ps < passes; ps++) {
            p.pass = (hb && ps == 0u) ? 1u : 0u;
            for (uint32_t mu = 0u; mu < 4u; mu++) {
                for (uint32_t par = 0u; par < 2u; par++) {
                    p.mu = mu;
                    p.parity = par;
                    [enc setBytes:&p length:sizeof p atIndex:3u];
                    enc_linear(enc, n_thr, LAT_GAUGE_TG);
                }
            }
        }
    }

    if (need_obs) {
        const lat_gobs_p op = gobs_params(&p, r_off, r_cnt, &pl, 1u, 0u, 0u);
        enc_gauge_obs(enc, gob, jb->out, out_off, sc, &op, r_cnt);
        const int user = jb->obs != nil;
        lat_gfin_p fp;
        memset(&fp, 0, sizeof fp);
        fp.r_cnt = r_cnt;
        fp.n_acc = pl.n_acc;
        fp.V = p.V;
        fp.Vs = p.st3;
        fp.stride = BM_LATTICE_SWEEP_OBS;
        fp.obs_roff = user ? r_off : 0u;
        const lat_sum_p sp = {r_cnt, BM_LATTICE_SWEEP_OBS, 1u, 1u,
                              sum != nil ? 1u : 0u, 0u, 0u, 0u};
        id<MTLBuffer> ob = user ? jb->obs : sc->_priv[LAT_SC_OBS];
        const size_t oo = user ? obs_off : 0u;
        const size_t so = user ? obs_off + (size_t)r_off * jb->rep_obs : 0u;
        enc_obs_tail(enc, c, sc, 1, &fp, sizeof fp, &pl, r_cnt, ob, oo, so, &sp,
                     sum, sum_off, sum != nil || want_state);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_measure(lat_gpu_cache *c, id<MTLDevice> dev,
                                id<MTLCommandBuffer> cb, BmLatScratch *sc,
                                const lat_job *jb, uint32_t r_off,
                                uint32_t r_cnt, size_t cfg_off, size_t obs_off,
                                id<MTLBuffer> sum, size_t sum_off,
                                int want_state, int zero_on_gpu,
                                uint32_t host_err)
{
    const bm_lattice_measure_desc *d = jb->dm;
    const int gauge = job_is_gauge(jb);
    const int su3 = job_su3(jb);
    const uint32_t stride = jb->obs_stride;
    const int run_summary = sum != nil || want_state;

    bm_status st = check_pso_tg(c->zero_u32, 32u);
    if (st == BM_OK) st = check_pso_tg(c->check_copy, LAT_CHECK_TG);
    if (st == BM_OK) st = check_pso_tg(c->reduce_chunks, LAT_LIN_TG);
    if (st == BM_OK) st = check_pso_tg(c->summary, LAT_SUM_TG);
    if (st != BM_OK) return st;
    if (!ensure_sh(sc, dev, LAT_SC_SH_STATE, sizeof(lat_state)) ||
        !ensure_sh(sc, dev, LAT_SC_SH_FIELD, (size_t)r_cnt * sizeof(float)) ||
        !ensure_sh(sc, dev, LAT_SC_SH_PHI,
                   (size_t)BM_LATTICE_MAX_POTTS_Q * 2u * sizeof(float)) ||
        !ensure_priv(sc, dev, LAT_SC_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }

    if (gauge) {
        id<MTLComputePipelineState> gob = su3 ? c->gauge_obs_su3 : c->gauge_obs_su2;
        st = check_pso_tg(gob, LAT_GOBS_TG);
        if (st == BM_OK) st = check_pso_tg(c->gauge_final, LAT_LIN_TG);
        if (st == BM_OK && d->n_smear > 0u) st = check_pso_tg(c->smear, LAT_GAUGE_TG);
        if (st != BM_OK) return st;
        lat_gauge_p g;
        memset(&g, 0, sizeof g);
        gauge_geometry(d->nx, d->ny, d->nz, d->nt, &g);
        const uint32_t nf = su3 ? 18u : 4u;
        const uint32_t nw = d->r_max * d->t_max;
        const lat_obs_plan pl = plan_obs(g.V, r_cnt, 8u + nw, 1);
        if (!ensure_obs_scratch(sc, dev, &pl, r_cnt, stride, 0)) {
            return BM_ERR_MEMORY;
        }
        const size_t rep_bytes = (size_t)4u * g.V * nf * sizeof(float);
        if (d->n_smear > 0u &&
            (!ensure_priv(sc, dev, LAT_SC_SM0, rep_bytes * r_cnt) ||
             (d->n_smear > 1u &&
              !ensure_priv(sc, dev, LAT_SC_SM1, rep_bytes * r_cnt)))) {
            return BM_ERR_MEMORY;
        }
        if (!zero_on_gpu) {
            memset(sc->_sh[LAT_SC_SH_STATE].contents, 0, sizeof(lat_state));
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        id<MTLBuffer> state = sc->_sh[LAT_SC_SH_STATE];
        if (zero_on_gpu) enc_zero_state(enc, c, state);
        enc_check(enc, c, state, jb->in, cfg_off, sc->_priv[LAT_SC_DUMMY], 0u,
                  su3 ? 4u : 3u, 0u, 0u, r_off * 4u * g.V, r_cnt * 4u * g.V, 0,
                  host_err);
        id<MTLBuffer> meas = jb->in;
        size_t meas_off = cfg_off;
        uint32_t meas_roff = r_off;
        if (d->n_smear > 0u) {
            const lat_gobs_p p0 = gobs_params(&g, r_off, r_cnt, &pl, 0u, 0u, 0u);
            enc_gauge_obs(enc, gob, jb->in, cfg_off, sc, &p0, r_cnt);
            lat_gauge_p sp = g;
            sp.r_cnt = r_cnt;
            sp.pass = su3 ? 1u : 0u;
            sp.spatial = (d->flags & BM_LATTICE_SMEAR_SPATIAL) != 0u ? 1u : 0u;
            sp.rho = d->smear_rho;
            [enc setComputePipelineState:c->smear];
            [enc setBuffer:state offset:0u atIndex:2u];
            for (uint32_t s = 0u; s < d->n_smear; s++) {
                id<MTLBuffer> dst = (s & 1u) == 0u ? sc->_priv[LAT_SC_SM0]
                                                   : sc->_priv[LAT_SC_SM1];
                sp.r_off = s == 0u ? r_off : 0u;
                [enc setBuffer:meas offset:meas_off atIndex:0u];
                [enc setBuffer:dst offset:0u atIndex:1u];
                [enc setBytes:&sp length:sizeof sp atIndex:3u];
                enc_linear(enc, (uint64_t)r_cnt * 4u * g.V, LAT_GAUGE_TG);
                meas = dst;
                meas_off = 0u;
            }
            meas_roff = 0u;
        }
        const lat_gobs_p pf = gobs_params(&g, meas_roff, r_cnt, &pl, 2u,
                                          d->r_max, d->t_max);
        enc_gauge_obs(enc, gob, meas, meas_off, sc, &pf, r_cnt);
        lat_gfin_p fp;
        memset(&fp, 0, sizeof fp);
        fp.r_cnt = r_cnt;
        fp.n_acc = pl.n_acc;
        fp.nw = nw;
        fp.full = 1u;
        fp.V = g.V;
        fp.Vs = g.st3;
        fp.stride = stride;
        fp.obs_roff = r_off;
        fp.smeared = d->n_smear > 0u ? 1u : 0u;
        const lat_sum_p smp = {r_cnt, stride, 4u, 1u, sum != nil ? 1u : 0u,
                               0u, 0u, 0u};
        enc_obs_tail(enc, c, sc, 1, &fp, sizeof fp, &pl, r_cnt, jb->obs,
                     obs_off, obs_off + (size_t)r_off * jb->rep_obs, &smp, sum,
                     sum_off, run_summary);
        [enc endEncoding];
        return BM_OK;
    }

    st = check_pso_tg(c->spin_obs, LAT_SOBS_TG);
    if (st == BM_OK) st = check_pso_tg(c->spin_final, LAT_LIN_TG);
    if (st != BM_OK) return st;
    const uint32_t dim = spin_dim(d->ny, d->nz);
    const uint32_t N = d->nx * d->ny * d->nz;
    const uint32_t kind = d->field == BM_LATTICE_FIELD_ISING   ? 0u
                          : d->field == BM_LATTICE_FIELD_POTTS ? 1u
                                                               : 2u;
    const uint32_t nc = d->field == BM_LATTICE_FIELD_XY           ? 2u
                        : d->field == BM_LATTICE_FIELD_HEISENBERG ? 3u
                                                                  : 1u;
    const lat_obs_plan pl = plan_obs(N, r_cnt, 8u + d->r_max + 1u, 0);
    if (!ensure_obs_scratch(sc, dev, &pl, r_cnt, stride, 0)) {
        return BM_ERR_MEMORY;
    }
    float *fld = (float *)sc->_sh[LAT_SC_SH_FIELD].contents;
    for (uint32_t i = 0u; i < r_cnt; i++) {
        fld[i] = jb->field != NULL ? jb->field[r_off + i] : 0.0f;
    }
    if (kind == 1u) {
        double cs[BM_LATTICE_MAX_POTTS_Q], sn[BM_LATTICE_MAX_POTTS_Q];
        bm_lattice_potts_phi(d->q, cs, sn);
        float *phi = (float *)sc->_sh[LAT_SC_SH_PHI].contents;
        for (uint32_t k = 0u; k < d->q; k++) {
            phi[2u * k] = (float)cs[k];
            phi[2u * k + 1u] = (float)sn[k];
        }
    }
    if (!zero_on_gpu) {
        memset(sc->_sh[LAT_SC_SH_STATE].contents, 0, sizeof(lat_state));
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> state = sc->_sh[LAT_SC_SH_STATE];
    if (zero_on_gpu) enc_zero_state(enc, c, state);
    enc_check(enc, c, state, jb->in, cfg_off, sc->_priv[LAT_SC_DUMMY], 0u, kind,
              d->q, nc, r_off * N, r_cnt * N, 0, host_err);
    lat_sobs_p op = {d->nx, d->ny, d->nz, dim, N, kind, nc, d->q,
                     r_off, r_cnt, pl.nchunk, pl.S, d->r_max, pl.n_acc, 1u, 0u};
    [enc setComputePipelineState:c->spin_obs];
    [enc setBuffer:jb->in offset:cfg_off atIndex:0u];
    [enc setBuffer:sc->_sh[LAT_SC_SH_PHI] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[LAT_SC_PART] offset:0u atIndex:2u];
    [enc setBuffer:state offset:0u atIndex:3u];
    [enc setBytes:&op length:sizeof op atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)pl.nchunk * r_cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(LAT_SOBS_TG, 1u, 1u)];
    lat_sfin_p fp;
    memset(&fp, 0, sizeof fp);
    fp.r_cnt = r_cnt;
    fp.n_acc = pl.n_acc;
    fp.r_max = d->r_max;
    fp.N = N;
    fp.dim = dim;
    fp.kind = kind;
    fp.q = d->q;
    fp.full = 1u;
    fp.stride = stride;
    fp.obs_roff = r_off;
    fp.J = d->coupling;
    const lat_sum_p smp = {r_cnt, stride, 4u, 0u, sum != nil ? 1u : 0u,
                           0u, 0u, 0u};
    enc_obs_tail(enc, c, sc, 0, &fp, sizeof fp, &pl, r_cnt, jb->obs, obs_off,
                 obs_off + (size_t)r_off * jb->rep_obs, &smp, sum, sum_off,
                 run_summary);
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_job_range(lat_gpu_cache *c, id<MTLDevice> dev,
                                  id<MTLCommandBuffer> cb, BmLatScratch *sc,
                                  const lat_job *jb, uint32_t r_off,
                                  uint32_t r_cnt, size_t in_off,
                                  size_t out_off, size_t obs_off,
                                  id<MTLBuffer> sum, size_t sum_off,
                                  int want_state, int zero_on_gpu,
                                  uint32_t host_err)
{
    switch (jb->op) {
    case LAT_OP_ISING:
    case LAT_OP_VEC:
        return encode_spin_sweep(c, dev, cb, sc, jb, r_off, r_cnt, in_off,
                                 out_off, obs_off, sum, sum_off, want_state,
                                 zero_on_gpu, host_err);
    case LAT_OP_SU2:
    case LAT_OP_SU3:
        return encode_gauge_sweep(c, dev, cb, sc, jb, r_off, r_cnt, in_off,
                                  out_off, obs_off, sum, sum_off, want_state,
                                  zero_on_gpu, host_err);
    default:
        return encode_measure(c, dev, cb, sc, jb, r_off, r_cnt, in_off,
                              obs_off, sum, sum_off, want_state, zero_on_gpu,
                              host_err);
    }
}

// ---------------------------------------------------------------------------
// CPU Paths (unified memory)
// ---------------------------------------------------------------------------

static bm_status cpu_job_range(const lat_job *jb, uint32_t r_begin,
                               uint32_t r_end, uint32_t nt, double *se,
                               double *sm)
{
    const void *in = jb->in.contents;
    void *out = jb->out != nil ? jb->out.contents : NULL;
    float *obs = jb->obs != nil ? (float *)jb->obs.contents : NULL;
    switch (jb->op) {
    case LAT_OP_ISING:
        return bm_cpu_lattice_ising_range_f32(jb->di, (const int8_t *)in,
                                              (int8_t *)out, jb->beta,
                                              jb->field, obs, r_begin, r_end,
                                              nt, se, sm);
    case LAT_OP_VEC:
        return bm_cpu_lattice_heisenberg_range_f32(
            jb->dh, (const float *)in, (float *)out, jb->beta, jb->field, obs,
            r_begin, r_end, nt, se, sm);
    case LAT_OP_SU2:
    case LAT_OP_SU3:
        return bm_cpu_lattice_gauge_range_f32(
            jb->op == LAT_OP_SU3, jb->dg, (const float *)in, (float *)out,
            jb->beta, obs, r_begin, r_end, nt, se, sm);
    default:
        return bm_cpu_lattice_measure_range_f32(jb->dm, in, jb->field, obs,
                                                r_begin, r_end, nt, se, sm);
    }
}

static bm_status cpu_job_full(const lat_job *jb,
                              const bm_lattice_params *params,
                              bm_lattice_info *info)
{
    const void *in = jb->in.contents;
    void *out = jb->out != nil ? jb->out.contents : NULL;
    float *obs = jb->obs != nil ? (float *)jb->obs.contents : NULL;
    switch (jb->op) {
    case LAT_OP_ISING:
        return bm_cpu_lattice_ising_sweep_f32(jb->di, (const int8_t *)in,
                                              (int8_t *)out, jb->beta,
                                              jb->field, obs, params, info);
    case LAT_OP_VEC:
        return bm_cpu_lattice_heisenberg_sweep_f32(jb->dh, (const float *)in,
                                                   (float *)out, jb->beta,
                                                   jb->field, obs, params,
                                                   info);
    case LAT_OP_SU2:
        return bm_cpu_lattice_su2_sweep_f32(jb->dg, (const float *)in,
                                            (float *)out, jb->beta, obs,
                                            params, info);
    case LAT_OP_SU3:
        return bm_cpu_lattice_su3_sweep_f32(jb->dg, (const float *)in,
                                            (float *)out, jb->beta, obs,
                                            params, info);
    default:
        return bm_cpu_lattice_measure_f32(jb->dm, in, jb->field, obs, params,
                                          info);
    }
}

static uint64_t job_key(const lat_job *jb, uint32_t threads, int want_info)
{
    const uint64_t flags = (uint64_t)threads | ((uint64_t)(jb->obs != nil) << 8) |
                           ((uint64_t)(want_info != 0) << 9) |
                           ((uint64_t)(jb->field != NULL) << 10);
    switch (jb->op) {
    case LAT_OP_ISING: {
        const bm_lattice_ising_desc *d = jb->di;
        return mix_key((uint64_t)d->replicas | ((uint64_t)d->nx << 32),
                       (uint64_t)d->ny | ((uint64_t)d->nz << 32),
                       (uint64_t)d->n_sweeps | ((uint64_t)d->model << 16) |
                           ((uint64_t)d->update << 20) | ((uint64_t)d->q << 24),
                       flags);
    }
    case LAT_OP_VEC: {
        const bm_lattice_heisenberg_desc *d = jb->dh;
        return mix_key((uint64_t)d->replicas | ((uint64_t)d->nx << 32),
                       (uint64_t)d->ny | ((uint64_t)d->nz << 32),
                       (uint64_t)d->n_sweeps | ((uint64_t)d->n_comp << 16) |
                           ((uint64_t)d->update << 20) |
                           ((uint64_t)d->n_overrelax << 24),
                       flags | ((uint64_t)f32_bits(d->metro_step) << 16));
    }
    case LAT_OP_SU2:
    case LAT_OP_SU3: {
        const bm_lattice_gauge_desc *d = jb->dg;
        return mix_key((uint64_t)d->replicas | ((uint64_t)d->nx << 32),
                       (uint64_t)d->ny | ((uint64_t)d->nz << 16) |
                           ((uint64_t)d->nt << 32),
                       (uint64_t)d->n_sweeps | ((uint64_t)d->n_overrelax << 16) |
                           ((uint64_t)d->update << 24) |
                           ((uint64_t)jb->op << 28),
                       flags);
    }
    default: {
        const bm_lattice_measure_desc *d = jb->dm;
        return mix_key((uint64_t)d->replicas | ((uint64_t)d->nx << 32),
                       (uint64_t)d->ny | ((uint64_t)d->nz << 16) |
                           ((uint64_t)d->nt << 32),
                       (uint64_t)d->field | ((uint64_t)d->r_max << 8) |
                           ((uint64_t)d->t_max << 20) |
                           ((uint64_t)d->n_smear << 28) |
                           ((uint64_t)d->q << 40) | ((uint64_t)d->flags << 48),
                       flags | ((uint64_t)f32_bits(d->smear_rho) << 16));
    }
    }
}

static int job_prefers_cpu(const lat_job *jb)
{
    switch (jb->op) {
    case LAT_OP_ISING:
    case LAT_OP_VEC:
        return jb->work < (double)(1u << 20);
    case LAT_OP_SU2:
    case LAT_OP_SU3:
        return jb->work < (double)(1u << 15);
    default:
        return jb->work < (double)(1u << 16);
    }
}

static bm_status fill_info_gpu(const lat_state *gs, uint32_t R, double c_e,
                               double c_m, double gpu_ns,
                               bm_lattice_info *info)
{
    const double g_e = ((double)gs->s0_hi + (double)gs->s0_lo) * (double)gs->scale0;
    const double g_m = ((double)gs->s1_hi + (double)gs->s1_lo) * (double)gs->scale1;
    const double e = (g_e + c_e) / (double)R;
    const double m = (g_m + c_m) / (double)R;
    if (!isfinite(e) || !isfinite(m)) return BM_ERR_NONFINITE;
    info->mean_energy = e;
    info->mean_order = m;
    info->gpu_ns = gpu_ns;
    return BM_OK;
}

static bm_status run_sync(bm_gpu_lattice *ctx, const lat_job *jb,
                          const bm_lattice_params *params,
                          bm_lattice_info *info, int has_priv,
                          uint32_t host_flags)
{
    bm_lattice_mode eff = ctx->mode;
    if (eff == BM_LATTICE_AUTO) {
        eff = (!has_priv && job_prefers_cpu(jb)) ? BM_LATTICE_CPU
                                                 : BM_LATTICE_GPU;
    }
    const uint32_t nt = resolve_threads(params);
    const uint32_t R = jb->R;
    uint64_t step = 0ull;
    if (eff == BM_LATTICE_HETERO && host_flags == 0u) {
        step = cacheline_step_u64(jb->rep_in);
        if (jb->obs != nil) step = lcm_u64(step, cacheline_step_u64(jb->rep_obs));
        // With no cache-line-disjoint replica boundary the job cannot be
        // shared, so it goes whole to the device AUTO would pick.
        if (R <= 1u || step >= (uint64_t)R) {
            eff = job_prefers_cpu(jb) ? BM_LATTICE_CPU : BM_LATTICE_GPU;
        }
    }
    if (eff == BM_LATTICE_CPU) return cpu_job_full(jb, params, info);

    if (eff == BM_LATTICE_HETERO && host_flags == 0u) {
        const uint64_t key = job_key(jb, nt, info != NULL);
        pthread_mutex_lock(&ctx->lock);
        const int cal_wait = want_hetero_cal_wait(ctx, jb->op, key);
        const double frac =
            hetero_choose_frac(ctx, jb->op, key, jb->work, 0.85);
        const uint32_t split = split_items_step(R, frac, step);
        if (split == 0u) {
            double se = 0.0, sm = 0.0;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = cpu_job_range(jb, 0u, R, nt, info ? &se : NULL,
                                          info ? &sm : NULL);
            const uint64_t ct1 = bm_cpu_now_ns();
            if (cst == BM_OK) {
                hetero_record_cpu_only(ctx, jb->op, key, jb->work, ct1 - ct0);
                if (info != NULL) {
                    const double e = se / (double)R, m = sm / (double)R;
                    if (!isfinite(e) || !isfinite(m)) {
                        cst = BM_ERR_NONFINITE;
                    } else {
                        info->mean_energy = e;
                        info->mean_order = m;
                        info->gpu_ns = 0.0;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status st = encode_job_range(lazy_cache_get(ctx), ctx->dev, cb,
                                        ctx->sync_scratch, jb, 0u, split, 0u,
                                        0u, 0u, nil, 0u, info != NULL, 0, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        double c_e = 0.0, c_m = 0.0;
        const uint64_t ct0 = bm_cpu_now_ns();
        bm_status cst = cpu_job_range(jb, split, R, nt, info ? &c_e : NULL,
                                      info ? &c_m : NULL);
        const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

        bm_status cb_st = BM_OK;
        uint64_t gns = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                cb_st = BM_ERR_GPU;
            } else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            cb_st = wait_event_spin(ctx, sig);
            if (cb_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                cb_st = BM_ERR_GPU;
            }
        }
        const uint64_t wall = bm_cpu_now_ns() - t_submit;
        const lat_state *gs =
            (const lat_state *)ctx->sync_scratch->_sh[LAT_SC_SH_STATE].contents;
        bm_status gst = cb_st;
        if (gst == BM_OK) gst = flags_to_status(gs->err_flags);
        bm_status fst = merge_status(gst, cst);
        if (fst == BM_OK) {
            const double g_w = jb->work * ((double)split / (double)R);
            const uint64_t lns =
                sig == 0ull ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns) : 0ull;
            hetero_record(ctx, jb->op, key, g_w, jb->work - g_w, gns, cpu_ns,
                          lns, sig == 0ull ? 1 : 0);
            if (info != NULL) {
                fst = fill_info_gpu(gs, R, c_e, c_m, (double)gns, info);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return fst;
    }

    pthread_mutex_lock(&ctx->lock);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    bm_status st = encode_job_range(lazy_cache_get(ctx), ctx->dev, cb, ctx->sync_scratch,
                                    jb, 0u, R, 0u, 0u, 0u, nil, 0u,
                                    info != NULL, 0, host_flags);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    double gpu_ns = 0.0;
    st = commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
    if (st == BM_OK) {
        const lat_state *gs =
            (const lat_state *)ctx->sync_scratch->_sh[LAT_SC_SH_STATE].contents;
        st = flags_to_status(gs->err_flags);
        if (st == BM_OK && info != NULL) {
            st = fill_info_gpu(gs, R, 0.0, 0.0, gpu_ns, info);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

static bm_status run_encode(bm_gpu_lattice *ctx, void *cb, const lat_job *jb,
                            size_t in_off, size_t out_off, size_t obs_off,
                            id<MTLBuffer> sum, size_t sum_off,
                            uint32_t host_flags)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (host_flags != 0u) return flags_to_status(host_flags);
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    BmLatScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    bm_status st = encode_job_range(lazy_cache_get(ctx), ctx->dev, mcb, sc, jb, 0u,
                                    jb->R, in_off, out_off, obs_off, sum,
                                    sum_off, 0, 1, 0u);
    if (st == BM_OK) {
        const uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Job builders: descriptor, buffer bounds, overlaps, beta and field checks
// ---------------------------------------------------------------------------

static uint32_t host_beta_flags(const float *beta, const float *field,
                                uint32_t R)
{
    return (uint32_t)bm_lattice_check_beta_field(beta, field, 0u, R);
}

static bm_status build_ising_job(const bm_lattice_ising_desc *d, id<MTLBuffer> in,
                                 size_t in_off, id<MTLBuffer> out,
                                 size_t out_off, id<MTLBuffer> obs,
                                 size_t obs_off, id<MTLBuffer> sum,
                                 size_t sum_off, const float *beta,
                                 const float *field, lat_job *jb)
{
    if (beta == NULL) return BM_ERR_ARG;
    const size_t n = (size_t)d->nx * d->ny * d->nz;
    const size_t sb = (size_t)d->replicas * n;
    const size_t ob = (size_t)d->replicas * BM_LATTICE_SWEEP_OBS * sizeof(float);
    const size_t smb = BM_LATTICE_SUMMARY_FLOATS * sizeof(float);
    if (!check_range4(in, in_off, sb) || !check_range4(out, out_off, sb) ||
        (obs != nil && !check_range4(obs, obs_off, ob)) ||
        (sum != nil && !check_range4(sum, sum_off, smb))) {
        return BM_ERR_ARG;
    }
    const lat_mtl_range outs[3] = {{out, out_off, sb}, {obs, obs_off, ob},
                                   {sum, sum_off, smb}};
    const lat_mtl_range ins[1] = {{in, in_off, sb}};
    if (check_lat_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;
    memset(jb, 0, sizeof *jb);
    jb->op = LAT_OP_ISING;
    jb->R = d->replicas;
    jb->di = d;
    jb->beta = beta;
    jb->field = field;
    jb->in = in;
    jb->out = out;
    jb->obs = obs;
    jb->rep_in = n;
    jb->rep_obs = BM_LATTICE_SWEEP_OBS * sizeof(float);
    jb->obs_stride = BM_LATTICE_SWEEP_OBS;
    jb->work = (double)sb * d->n_sweeps *
               (d->model == BM_LATTICE_POTTS && d->update == BM_LATTICE_HEATBATH
                    ? (double)d->q
                    : 1.0);
    return BM_OK;
}

static bm_status build_vec_job(const bm_lattice_heisenberg_desc *d,
                               id<MTLBuffer> in, size_t in_off,
                               id<MTLBuffer> out, size_t out_off,
                               id<MTLBuffer> obs, size_t obs_off,
                               id<MTLBuffer> sum, size_t sum_off,
                               const float *beta, const float *field,
                               lat_job *jb)
{
    if (beta == NULL) return BM_ERR_ARG;
    const size_t n = (size_t)d->nx * d->ny * d->nz * d->n_comp * sizeof(float);
    const size_t sb = (size_t)d->replicas * n;
    const size_t ob = (size_t)d->replicas * BM_LATTICE_SWEEP_OBS * sizeof(float);
    const size_t smb = BM_LATTICE_SUMMARY_FLOATS * sizeof(float);
    if (!check_range4(in, in_off, sb) || !check_range4(out, out_off, sb) ||
        (obs != nil && !check_range4(obs, obs_off, ob)) ||
        (sum != nil && !check_range4(sum, sum_off, smb))) {
        return BM_ERR_ARG;
    }
    const lat_mtl_range outs[3] = {{out, out_off, sb}, {obs, obs_off, ob},
                                   {sum, sum_off, smb}};
    const lat_mtl_range ins[1] = {{in, in_off, sb}};
    if (check_lat_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;
    memset(jb, 0, sizeof *jb);
    jb->op = LAT_OP_VEC;
    jb->R = d->replicas;
    jb->dh = d;
    jb->beta = beta;
    jb->field = field;
    jb->in = in;
    jb->out = out;
    jb->obs = obs;
    jb->rep_in = n;
    jb->rep_obs = BM_LATTICE_SWEEP_OBS * sizeof(float);
    jb->obs_stride = BM_LATTICE_SWEEP_OBS;
    jb->work = (double)d->replicas * d->nx * d->ny * d->nz * d->n_sweeps *
               ((double)d->n_overrelax +
                (d->update != BM_LATTICE_UPDATE_NONE ? 3.0 : 0.0));
    return BM_OK;
}

static bm_status build_gauge_job(int su3, const bm_lattice_gauge_desc *d,
                                 id<MTLBuffer> in, size_t in_off,
                                 id<MTLBuffer> out, size_t out_off,
                                 id<MTLBuffer> obs, size_t obs_off,
                                 id<MTLBuffer> sum, size_t sum_off,
                                 const float *beta, lat_job *jb)
{
    if (beta == NULL) return BM_ERR_ARG;
    const size_t v = (size_t)d->nx * d->ny * d->nz * d->nt;
    const size_t n = v * 4u * (su3 ? 18u : 4u) * sizeof(float);
    const size_t sb = (size_t)d->replicas * n;
    const size_t ob = (size_t)d->replicas * BM_LATTICE_SWEEP_OBS * sizeof(float);
    const size_t smb = BM_LATTICE_SUMMARY_FLOATS * sizeof(float);
    if (!check_range4(in, in_off, sb) || !check_range4(out, out_off, sb) ||
        (obs != nil && !check_range4(obs, obs_off, ob)) ||
        (sum != nil && !check_range4(sum, sum_off, smb))) {
        return BM_ERR_ARG;
    }
    const lat_mtl_range outs[3] = {{out, out_off, sb}, {obs, obs_off, ob},
                                   {sum, sum_off, smb}};
    const lat_mtl_range ins[1] = {{in, in_off, sb}};
    if (check_lat_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;
    memset(jb, 0, sizeof *jb);
    jb->op = su3 ? LAT_OP_SU3 : LAT_OP_SU2;
    jb->R = d->replicas;
    jb->dg = d;
    jb->beta = beta;
    jb->in = in;
    jb->out = out;
    jb->obs = obs;
    jb->rep_in = n;
    jb->rep_obs = BM_LATTICE_SWEEP_OBS * sizeof(float);
    jb->obs_stride = BM_LATTICE_SWEEP_OBS;
    jb->work = (double)d->replicas * (double)v * 4.0 * d->n_sweeps *
               ((double)d->n_overrelax +
                (d->update == BM_LATTICE_HEATBATH ? 1.5 : 0.0)) *
               (su3 ? 9.0 : 1.0);
    return BM_OK;
}

static bm_status build_measure_job(const bm_lattice_measure_desc *d,
                                   id<MTLBuffer> cfg, size_t cfg_off,
                                   id<MTLBuffer> obs, size_t obs_off,
                                   id<MTLBuffer> sum, size_t sum_off,
                                   const float *field, lat_job *jb)
{
    const int gauge = d->field == BM_LATTICE_FIELD_SU2 ||
                      d->field == BM_LATTICE_FIELD_SU3;
    if (field != NULL && gauge) return BM_ERR_ARG;
    const uint32_t count = bm_lattice_measure_count(d);
    const size_t cb = (size_t)bm_lattice_config_bytes(d);
    const size_t ob = (size_t)d->replicas * count * sizeof(float);
    const size_t smb = BM_LATTICE_SUMMARY_FLOATS * sizeof(float);
    if (!check_range4(cfg, cfg_off, cb) || !check_range4(obs, obs_off, ob) ||
        (sum != nil && !check_range4(sum, sum_off, smb))) {
        return BM_ERR_ARG;
    }
    const lat_mtl_range outs[2] = {{obs, obs_off, ob}, {sum, sum_off, smb}};
    const lat_mtl_range ins[1] = {{cfg, cfg_off, cb}};
    if (check_lat_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;
    memset(jb, 0, sizeof *jb);
    jb->op = LAT_OP_MEASURE;
    jb->R = d->replicas;
    jb->dm = d;
    jb->field = field;
    jb->in = cfg;
    jb->obs = obs;
    jb->rep_in = cb / d->replicas;
    jb->rep_obs = (size_t)count * sizeof(float);
    jb->obs_stride = count;
    const double sites = (double)d->nx * d->ny * d->nz * (gauge ? d->nt : 1u);
    jb->work = (double)d->replicas * sites *
               (gauge ? (1.0 + d->n_smear + 4.0 * d->r_max * d->t_max)
                      : (2.0 + d->r_max));
    return BM_OK;
}

// The public validator bounds elements for SU(2); SU(3) links hold 18 floats.
static bm_status gauge_check(int su3, const bm_lattice_gauge_desc *d)
{
    bm_status st = bm_lattice_gauge_desc_check(d);
    if (st != BM_OK || !su3) return st;
    const uint64_t e = (uint64_t)d->replicas * 4u * d->nx * d->ny * d->nz *
                       d->nt * 18u;
    return e > BM_LATTICE_MAX_ELEMS ? BM_ERR_RANGE : BM_OK;
}

static int any_private(id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c)
{
    return is_private_buf(a) || is_private_buf(b) || is_private_buf(c);
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_lattice_ising_sweep_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_ising_desc *desc,
    void *spins_in_buf, size_t spins_in_off, void *spins_out_buf,
    size_t spins_out_off, const float *beta, const float *field,
    void *obs_out_buf, size_t obs_out_off, void *summary_buf,
    size_t summary_off, const bm_lattice_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_lattice_ising_desc_check(desc);
    if (st == BM_OK) st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        lat_job jb;
        st = build_ising_job(desc, (__bridge id<MTLBuffer>)spins_in_buf,
                             spins_in_off, (__bridge id<MTLBuffer>)spins_out_buf,
                             spins_out_off, (__bridge id<MTLBuffer>)obs_out_buf,
                             obs_out_off, (__bridge id<MTLBuffer>)summary_buf,
                             summary_off, beta, field, &jb);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &jb, spins_in_off, spins_out_off,
                          obs_out_off, (__bridge id<MTLBuffer>)summary_buf,
                          summary_off,
                          host_beta_flags(beta, field, desc->replicas));
    }
}

bm_status bm_gpu_lattice_heisenberg_sweep_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_heisenberg_desc *desc,
    void *spins_in_buf, size_t spins_in_off, void *spins_out_buf,
    size_t spins_out_off, const float *beta, const float *field,
    void *obs_out_buf, size_t obs_out_off, void *summary_buf,
    size_t summary_off, const bm_lattice_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_lattice_heisenberg_desc_check(desc);
    if (st == BM_OK) st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        lat_job jb;
        st = build_vec_job(desc, (__bridge id<MTLBuffer>)spins_in_buf,
                           spins_in_off, (__bridge id<MTLBuffer>)spins_out_buf,
                           spins_out_off, (__bridge id<MTLBuffer>)obs_out_buf,
                           obs_out_off, (__bridge id<MTLBuffer>)summary_buf,
                           summary_off, beta, field, &jb);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &jb, spins_in_off, spins_out_off,
                          obs_out_off, (__bridge id<MTLBuffer>)summary_buf,
                          summary_off,
                          host_beta_flags(beta, field, desc->replicas));
    }
}

static bm_status gauge_encode(int su3, bm_gpu_lattice *ctx, void *cb,
                              const bm_lattice_gauge_desc *desc,
                              void *links_in_buf, size_t links_in_off,
                              void *links_out_buf, size_t links_out_off,
                              const float *beta, void *obs_out_buf,
                              size_t obs_out_off, void *summary_buf,
                              size_t summary_off,
                              const bm_lattice_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = gauge_check(su3, desc);
    if (st == BM_OK) st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        lat_job jb;
        st = build_gauge_job(su3, desc, (__bridge id<MTLBuffer>)links_in_buf,
                             links_in_off, (__bridge id<MTLBuffer>)links_out_buf,
                             links_out_off, (__bridge id<MTLBuffer>)obs_out_buf,
                             obs_out_off, (__bridge id<MTLBuffer>)summary_buf,
                             summary_off, beta, &jb);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &jb, links_in_off, links_out_off,
                          obs_out_off, (__bridge id<MTLBuffer>)summary_buf,
                          summary_off,
                          host_beta_flags(beta, NULL, desc->replicas));
    }
}

bm_status bm_gpu_lattice_su2_sweep_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_gauge_desc *desc,
    void *links_in_buf, size_t links_in_off, void *links_out_buf,
    size_t links_out_off, const float *beta, void *obs_out_buf,
    size_t obs_out_off, void *summary_buf, size_t summary_off,
    const bm_lattice_params *params)
{
    return gauge_encode(0, ctx, cb, desc, links_in_buf, links_in_off,
                        links_out_buf, links_out_off, beta, obs_out_buf,
                        obs_out_off, summary_buf, summary_off, params);
}

bm_status bm_gpu_lattice_su3_sweep_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_gauge_desc *desc,
    void *links_in_buf, size_t links_in_off, void *links_out_buf,
    size_t links_out_off, const float *beta, void *obs_out_buf,
    size_t obs_out_off, void *summary_buf, size_t summary_off,
    const bm_lattice_params *params)
{
    return gauge_encode(1, ctx, cb, desc, links_in_buf, links_in_off,
                        links_out_buf, links_out_off, beta, obs_out_buf,
                        obs_out_off, summary_buf, summary_off, params);
}

bm_status bm_gpu_lattice_measure_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_measure_desc *desc,
    void *config_buf, size_t config_off, const float *field,
    void *obs_out_buf, size_t obs_out_off, void *summary_buf,
    size_t summary_off, const bm_lattice_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_lattice_measure_desc_check(desc);
    if (st == BM_OK) st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        lat_job jb;
        st = build_measure_job(desc, (__bridge id<MTLBuffer>)config_buf,
                               config_off, (__bridge id<MTLBuffer>)obs_out_buf,
                               obs_out_off, (__bridge id<MTLBuffer>)summary_buf,
                               summary_off, field, &jb);
        if (st != BM_OK) return st;
        uint32_t hf = 0u;
        if (field != NULL) {
            for (uint32_t r = 0u; r < desc->replicas; r++) {
                if (!isfinite(field[r])) hf |= LAT_FLAG_NF;
            }
        }
        return run_encode(ctx, cb, &jb, config_off, 0u, obs_out_off,
                          (__bridge id<MTLBuffer>)summary_buf, summary_off,
                          hf);
    }
}

// ---------------------------------------------------------------------------
// Synchronous operations honoring bm_lattice_mode
// ---------------------------------------------------------------------------

static bm_status sync_common(bm_gpu_lattice *ctx, const lat_job *jb,
                             const bm_lattice_params *params,
                             bm_lattice_info *info, uint32_t host_flags)
{
    const int has_priv = any_private(jb->in, jb->out, jb->obs);
    if ((ctx->mode == BM_LATTICE_CPU || ctx->mode == BM_LATTICE_HETERO) &&
        has_priv) {
        return BM_ERR_ARG;
    }
    if ((host_flags & LAT_FLAG_NF) != 0u) return BM_ERR_NONFINITE;
    return run_sync(ctx, jb, params, info, has_priv, host_flags);
}

bm_status bm_gpu_lattice_ising_sweep_f32(bm_gpu_lattice *ctx,
                                         const bm_lattice_ising_desc *desc,
                                         void *spins_in_buf,
                                         void *spins_out_buf,
                                         const float *beta, const float *field,
                                         void *obs_out_buf,
                                         const bm_lattice_params *params,
                                         bm_lattice_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_lattice_ising_desc_check(desc);
    if (st == BM_OK) st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        lat_job jb;
        st = build_ising_job(desc, (__bridge id<MTLBuffer>)spins_in_buf, 0u,
                             (__bridge id<MTLBuffer>)spins_out_buf, 0u,
                             (__bridge id<MTLBuffer>)obs_out_buf, 0u, nil, 0u,
                             beta, field, &jb);
        if (st != BM_OK) return st;
        return sync_common(ctx, &jb, params, info,
                           host_beta_flags(beta, field, desc->replicas));
    }
}

bm_status bm_gpu_lattice_heisenberg_sweep_f32(
    bm_gpu_lattice *ctx, const bm_lattice_heisenberg_desc *desc,
    void *spins_in_buf, void *spins_out_buf, const float *beta,
    const float *field, void *obs_out_buf, const bm_lattice_params *params,
    bm_lattice_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_lattice_heisenberg_desc_check(desc);
    if (st == BM_OK) st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        lat_job jb;
        st = build_vec_job(desc, (__bridge id<MTLBuffer>)spins_in_buf, 0u,
                           (__bridge id<MTLBuffer>)spins_out_buf, 0u,
                           (__bridge id<MTLBuffer>)obs_out_buf, 0u, nil, 0u,
                           beta, field, &jb);
        if (st != BM_OK) return st;
        return sync_common(ctx, &jb, params, info,
                           host_beta_flags(beta, field, desc->replicas));
    }
}

static bm_status gauge_sync(int su3, bm_gpu_lattice *ctx,
                            const bm_lattice_gauge_desc *desc,
                            void *links_in_buf, void *links_out_buf,
                            const float *beta, void *obs_out_buf,
                            const bm_lattice_params *params,
                            bm_lattice_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = gauge_check(su3, desc);
    if (st == BM_OK) st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        lat_job jb;
        st = build_gauge_job(su3, desc, (__bridge id<MTLBuffer>)links_in_buf,
                             0u, (__bridge id<MTLBuffer>)links_out_buf, 0u,
                             (__bridge id<MTLBuffer>)obs_out_buf, 0u, nil, 0u,
                             beta, &jb);
        if (st != BM_OK) return st;
        return sync_common(ctx, &jb, params, info,
                           host_beta_flags(beta, NULL, desc->replicas));
    }
}

bm_status bm_gpu_lattice_su2_sweep_f32(bm_gpu_lattice *ctx,
                                       const bm_lattice_gauge_desc *desc,
                                       void *links_in_buf, void *links_out_buf,
                                       const float *beta, void *obs_out_buf,
                                       const bm_lattice_params *params,
                                       bm_lattice_info *info)
{
    return gauge_sync(0, ctx, desc, links_in_buf, links_out_buf, beta,
                      obs_out_buf, params, info);
}

bm_status bm_gpu_lattice_su3_sweep_f32(bm_gpu_lattice *ctx,
                                       const bm_lattice_gauge_desc *desc,
                                       void *links_in_buf, void *links_out_buf,
                                       const float *beta, void *obs_out_buf,
                                       const bm_lattice_params *params,
                                       bm_lattice_info *info)
{
    return gauge_sync(1, ctx, desc, links_in_buf, links_out_buf, beta,
                      obs_out_buf, params, info);
}

bm_status bm_gpu_lattice_measure_f32(bm_gpu_lattice *ctx,
                                     const bm_lattice_measure_desc *desc,
                                     void *config_buf, const float *field,
                                     void *obs_out_buf,
                                     const bm_lattice_params *params,
                                     bm_lattice_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_lattice_measure_desc_check(desc);
    if (st == BM_OK) st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        lat_job jb;
        st = build_measure_job(desc, (__bridge id<MTLBuffer>)config_buf, 0u,
                               (__bridge id<MTLBuffer>)obs_out_buf, 0u, nil,
                               0u, field, &jb);
        if (st != BM_OK) return st;
        uint32_t hf = 0u;
        if (field != NULL) {
            for (uint32_t r = 0u; r < desc->replicas; r++) {
                if (!isfinite(field[r])) hf |= LAT_FLAG_NF;
            }
        }
        return sync_common(ctx, &jb, params, info, hf);
    }
}
