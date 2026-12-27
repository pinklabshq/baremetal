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

#include <baremetal/photonics.h>
#include <baremetal/timing.h>

#define PHOTONICS_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers from src/cpu_photonics.c
PHOTONICS_HIDDEN uint32_t bm_photonics_pcores(void);
PHOTONICS_HIDDEN void bm_photonics_build_raman_h(
    uint32_t N, double dt, double tau1, double tau2, float *h_re_im_out);

PHOTONICS_HIDDEN bm_status bm_photonics_cpu_tmm_range(
    const float *sweep_in, const float *layer_nk_in, const float *layer_d_in,
    float *rta_out, float *amp_out, float *group_delay_out,
    const bm_photonics_tmm_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out);

PHOTONICS_HIDDEN bm_status bm_photonics_cpu_nlse_range(
    const float *field_in, const float *fiber_in, float *field_out,
    float *spec_out, float *metrics_out, const bm_photonics_nlse_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out);

PHOTONICS_HIDDEN bm_status bm_photonics_cpu_pwe_range(
    const float *k_pts_in, const float *g_vecs_in, const float *eps_inv_in,
    float *freq_out, float *eigval_out, float *modes_out,
    const bm_photonics_pwe_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out);

PHOTONICS_HIDDEN bm_status bm_photonics_cpu_circuit_range(
    const float *sweep_in, const float *mzi_in, const float *drive_in,
    const float *ring_in, float *smat_out, float *power_out,
    const bm_photonics_circuit_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out);

#define PH_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define PH_POOL_KEEP 8u
#define PH_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define PH_SUM_BYTES ((size_t)BM_PHOTONICS_SUMMARY_WORDS * sizeof(uint32_t))
#define PH_ST_NONFINITE 1u
#define PH_ST_RANGE 2u

#define PH_HETERO_CAL_CALLS 4u
#define PH_HETERO_WINDOW 64u
#define PH_HETERO_ALONE_TICK 32u
#define PH_HETERO_MIN_FRAC 0.05
#define PH_HETERO_MAX_FRAC 0.97
#define PH_HETERO_HYSTERESIS 0.02
#define PH_HETERO_RATE_ALPHA 0.50
#define PH_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_photonics_mode m)
{
    return m >= BM_PHOTONICS_AUTO && m <= BM_PHOTONICS_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// Device match, 4-byte alignment, bounds, and 32-bit offset wraparound guard.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct ph_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} ph_mtl_range;

static inline int mtl_ranges_overlap(ph_mtl_range a, ph_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const ph_mtl_range *outs, size_t n_outs,
                              const ph_mtl_range *ins, size_t n_ins)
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

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & PH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & PH_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline void merge_ssq_host(double sc0, double ss0, double sc1,
                                  double ss1, double *sc_out, double *ss_out)
{
    if (sc1 == 0.0) { *sc_out = sc0; *ss_out = ss0; return; }
    if (sc0 == 0.0) { *sc_out = sc1; *ss_out = ss1; return; }
    if (sc0 >= sc1) {
        double r = sc1 / sc0;
        *sc_out = sc0;
        *ss_out = ss0 + ss1 * r * r;
    } else {
        double r = sc0 / sc1;
        *sc_out = sc1;
        *ss_out = ss1 + ss0 * r * r;
    }
}

static void host_rms_peak_f32(const float *a, size_t n, size_t stride,
                              double *tot_out, double *sc_out, double *ss_out,
                              double *pk_out)
{
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)a[i * stride];
        tot += v;
        double av = fabs(v);
        if (av > pk) pk = av;
        if (av == 0.0 || !isfinite(av)) continue;
        if (sc == 0.0) { sc = av; ss = 1.0; }
        else if (av > sc) { double r = sc / av; ss = ss * r * r + 1.0; sc = av; }
        else { double r = av / sc; ss += r * r; }
    }
    if (tot_out != NULL) *tot_out = tot;
    *sc_out = sc; *ss_out = ss; *pk_out = pk;
}

// ---------------------------------------------------------------------------
// Shared Host/Device Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct PhStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t pad0;
    float total_val;
    float aux_val;
    float ssq_sc;
    float ssq_ss;
    float peak_val;
    uint32_t aux_bits;
    uint32_t pad1;
    uint32_t pad2;
} PhStatHost;

typedef struct PhTmmP {
    uint32_t b_start, b_end, L, mask;
    // mask: 1=shared_nk, 2=per_d, 4=has_amp, 8=has_gd
    float n_sub, k_sub, pad0, pad1;
} PhTmmP;

typedef struct PhModeP {
    uint32_t nx, ny, K, P;
    uint32_t pol, pml_layers, max_iters, cg_iters;
    uint32_t mask, n_tgs, pad0, pad1;
    // mask: 1=neu_x, 2=neu_y, 4=fixed_it, 8=has_metrics
    float dx, dy, k0, k0_2;
    float inv_dx2, inv_dy2, n_core_thresh, pml_sigma;
    float tol, pad2, pad3, pad4;
} PhModeP;

typedef struct PhModeStateHost {
    float n_min, n_max, sigma, n_thresh;
    float max_rel, pad0, pad1, pad2;
    uint32_t converged, iters_used, pad3, pad4;
    float lam[16];
    float rz[16];
    float alpha[16];
    float beta[16];
    float C[32 * 32]; // 2P x 2P Rayleigh-Ritz or P x P orthogonalization matrix
} PhModeStateHost;

typedef struct PhBpmP {
    uint32_t b_start, b_end, nx, n_steps;
    uint32_t pade_order, bc, pml_cells, mask;
    // mask: 1=z_inv, 2=shared_n, 4=has_power, 8=has_waist
    float dx, dz, k0_2, n_ref2;
    float inv_dx2, xi_re, xi_im, pml_sigma;
} PhBpmP;

typedef struct PhNlseP {
    uint32_t b_start, b_end, N, n_steps;
    uint32_t log2_n, mask, pad0, pad1;
    // mask: 1=shared_fiber, 2=has_spec, 4=has_metrics
    float dt, dz, dw, pad2;
} PhNlseP;

typedef struct PhPweP {
    uint32_t b_start, b_end, N, nb;
    uint32_t pol, mask, pad0, pad1;
    // mask: 1=real_sym, 2=has_eigval, 4=has_modes
    float freq_fac, pad2, pad3, pad4;
} PhPweP;

typedef struct PhCircP {
    uint32_t b_start, b_end, N, n_mzi;
    uint32_t kind, n_steps, mask, pad0;
    // mask: 1=shared_mesh, 2=shared_rings, 4=cascade, 8=has_drive, 16=has_power
    float dt, lambda_ref, pad1, pad2;
} PhCircP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common df2, Complex Math, Summary, Pillar 1 (TMM), Pillar 2 (MODE)
// ---------------------------------------------------------------------------

static const char *const k_ph_msl_part1 =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint ST_NONFIN = 1u;\n"
    "constant uint ST_RANGE  = 2u;\n"
    "constant float PI_F     = 3.14159265358979323846f;\n"
    "constant float TWO_PI_HI = 6.283185482025146484375f;\n"
    "constant float TWO_PI_LO = -1.7484555314695171e-7f;\n"
    "\n"
    "struct PhStat {\n"
    "    atomic_uint status_flags;\n"
    "    atomic_uint max_iters;\n"
    "    atomic_uint aux_count;\n"
    "    uint pad0;\n"
    "    atomic_uint total_bits;\n"
    "    float aux_val;\n"
    "    float ssq_sc;\n"
    "    float ssq_ss;\n"
    "    float peak_val;\n"
    "    atomic_uint aux_bits;\n"
    "    uint pad1;\n"
    "    uint pad2;\n"
    "};\n"
    "\n"
    "struct PhTmmP {\n"
    "    uint b_start, b_end, L, mask;\n"
    "    float n_sub, k_sub, pad0, pad1;\n"
    "};\n"
    "\n"
    "struct PhModeP {\n"
    "    uint nx, ny, K, P;\n"
    "    uint pol, pml_layers, max_iters, cg_iters;\n"
    "    uint mask, n_tgs, pad0, pad1;\n"
    "    float dx, dy, k0, k0_2;\n"
    "    float inv_dx2, inv_dy2, n_core_thresh, pml_sigma;\n"
    "    float tol, pad2, pad3, pad4;\n"
    "};\n"
    "\n"
    "struct PhModeState {\n"
    "    float n_min, n_max, sigma, n_thresh;\n"
    "    float max_rel, pad0, pad1, pad2;\n"
    "    uint converged, iters_used, pad3, pad4;\n"
    "    float lam[16];\n"
    "    float rz[16];\n"
    "    float alpha[16];\n"
    "    float beta[16];\n"
    "    float C[32 * 32];\n"
    "};\n"
    "\n"
    "struct PhBpmP {\n"
    "    uint b_start, b_end, nx, n_steps;\n"
    "    uint pade_order, bc, pml_cells, mask;\n"
    "    float dx, dz, k0_2, n_ref2;\n"
    "    float inv_dx2, xi_re, xi_im, pml_sigma;\n"
    "};\n"
    "\n"
    "struct PhNlseP {\n"
    "    uint b_start, b_end, N, n_steps;\n"
    "    uint log2_n, mask, pad0, pad1;\n"
    "    float dt, dz, dw, pad2;\n"
    "};\n"
    "\n"
    "struct PhPweP {\n"
    "    uint b_start, b_end, N, nb;\n"
    "    uint pol, mask, pad0, pad1;\n"
    "    float freq_fac, pad2, pad3, pad4;\n"
    "};\n"
    "\n"
    "struct PhCircP {\n"
    "    uint b_start, b_end, N, n_mzi;\n"
    "    uint kind, n_steps, mask, pad0;\n"
    "    float dt, lambda_ref, pad1, pad2;\n"
    "};\n"
    "\n"
    "inline bool valid_pos(float x) {\n"
    "    return isfinite(x) && x >= 1.17549435e-38f && isfinite(1.0f / x);\n"
    "}\n"
    "inline bool valid_pos_sq(float x) {\n"
    "    if (!valid_pos(x)) return false;\n"
    "    float x2 = x * x;\n"
    "    return isfinite(x2) && x2 >= 1.17549435e-38f && isfinite(1.0f / x2);\n"
    "}\n"
    "inline void st_set(device PhStat *st, uint bits) {\n"
    "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
    "}\n"
    "inline bool st_has_err(device PhStat *st) {\n"
    "    return atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u;\n"
    "}\n"
    "inline void st_max_it(device PhStat *st, uint it) {\n"
    "    atomic_fetch_max_explicit(&st->max_iters, it, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// Double-float (df2) exact Knuth/Dekker arithmetic\n"
    "struct df2 { float hi; float lo; };\n"
    "inline df2 df_make(float x) { return {x, 0.0f}; }\n"
    "inline df2 df_neg(df2 a) { return {-a.hi, -a.lo}; }\n"
    "inline df2 df_abs(df2 a) { return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? df_neg(a) : a; }\n"
    "inline df2 df_qts(float a, float b) { float s = a + b; return {s, b - (s - a)}; }\n"
    "inline df2 df_ts(float a, float b) {\n"
    "    float s = a + b; float v = s - a;\n"
    "    return {s, (a - (s - v)) + (b - v)};\n"
    "}\n"
    "inline df2 df_tp(float a, float b) { float p = a * b; return {p, fma(a, b, -p)}; }\n"
    "inline df2 df_add(df2 a, df2 b) {\n"
    "    df2 s = df_ts(a.hi, b.hi); df2 t = df_ts(a.lo, b.lo);\n"
    "    s.lo += t.hi; s = df_qts(s.hi, s.lo); s.lo += t.lo;\n"
    "    return df_qts(s.hi, s.lo);\n"
    "}\n"
    "inline df2 df_sub(df2 a, df2 b) { return df_add(a, df_neg(b)); }\n"
    "inline df2 df_mul(df2 a, df2 b) {\n"
    "    df2 p = df_tp(a.hi, b.hi);\n"
    "    p.lo += fma(a.hi, b.lo, a.lo * b.hi);\n"
    "    return df_qts(p.hi, p.lo);\n"
    "}\n"
    "inline df2 df_div(df2 a, df2 b) {\n"
    "    float q1 = a.hi / b.hi;\n"
    "    df2 r = df_sub(a, df_mul(b, df_make(q1)));\n"
    "    float q2 = r.hi / b.hi;\n"
    "    r = df_sub(r, df_mul(b, df_make(q2)));\n"
    "    float q3 = r.hi / b.hi;\n"
    "    return df_add(df_qts(q1, q2), df_make(q3));\n"
    "}\n"
    "inline df2 df_sqrt(df2 a) {\n"
    "    if (a.hi <= 0.0f) return {0.0f, 0.0f};\n"
    "    float x = sqrt(a.hi);\n"
    "    df2 diff = df_sub(a, df_tp(x, x));\n"
    "    return df_qts(x, diff.hi / (2.0f * x));\n"
    "}\n"
    "inline df2 df_hypot(df2 a, df2 b) {\n"
    "    df2 aa = df_abs(a), bb = df_abs(b);\n"
    "    df2 mx = (aa.hi > bb.hi || (aa.hi == bb.hi && aa.lo > bb.lo)) ? aa : bb;\n"
    "    if (mx.hi == 0.0f) return {0.0f, 0.0f};\n"
    "    df2 ra = df_div(aa, mx), rb = df_div(bb, mx);\n"
    "    return df_mul(mx, df_sqrt(df_add(df_mul(ra, ra), df_mul(rb, rb))));\n"
    "}\n"
    "inline df2 df_simd_sum(df2 v) {\n"
    "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "        df2 o = {simd_shuffle_xor(v.hi, off), simd_shuffle_xor(v.lo, off)};\n"
    "        v = df_add(v, o);\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "// 48-bit phase reduction modulo 2*pi for accurate large optical phases\n"
    "inline float df_mod_2pi(df2 ph) {\n"
    "    df2 twopi = {TWO_PI_HI, TWO_PI_LO};\n"
    "    float k = rint(ph.hi / TWO_PI_HI);\n"
    "    df2 rem = df_sub(ph, df_mul(df_make(k), twopi));\n"
    "    return rem.hi + rem.lo;\n"
    "}\n"
    "\n"
    "// Complex float2 helpers (Smith overflow-free division, physical sqrt)\n"
    "inline float2 cmul(float2 a, float2 b) {\n"
    "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
    "}\n"
    "inline float2 cconj(float2 a) { return float2(a.x, -a.y); }\n"
    "inline float cabs2(float2 a) { return fma(a.x, a.x, a.y * a.y); }\n"
    "inline float2 cdiv(float2 a, float2 b) {\n"
    "    float br = fabs(b.x), bi = fabs(b.y);\n"
    "    if (br >= bi) {\n"
    "        if (br == 0.0f) return float2(0.0f);\n"
    "        float t = b.y / b.x;\n"
    "        float d = fma(b.y, t, b.x);\n"
    "        return float2(fma(a.y, t, a.x) / d, fma(-a.x, t, a.y) / d);\n"
    "    } else {\n"
    "        float t = b.x / b.y;\n"
    "        float d = fma(b.x, t, b.y);\n"
    "        return float2(fma(a.x, t, a.y) / d, fma(a.y, t, -a.x) / d);\n"
    "    }\n"
    "}\n"
    "inline float2 csqrt_phys(float u, float v) {\n"
    "    float au = fabs(u), av = fabs(v);\n"
    "    float mx = (au > av) ? au : av;\n"
    "    if (mx == 0.0f) return float2(0.0f);\n"
    "    float su = u / mx, sv = v / mx;\n"
    "    float r = mx * sqrt(fma(su, su, sv * sv));\n"
    "    float a, b;\n"
    "    if (u >= 0.0f) {\n"
    "        a = sqrt(0.5f * (r + u));\n"
    "        b = (a > 0.0f) ? (0.5f * v / a) : 0.0f;\n"
    "    } else {\n"
    "        b = sqrt(0.5f * (r - u));\n"
    "        a = (b > 0.0f) ? (0.5f * v / b) : 0.0f;\n"
    "    }\n"
    "    if (b < 0.0f) { a = -a; b = -b; }\n"
    "    if (b == 0.0f && a < 0.0f) a = -a;\n"
    "    return float2(a, b);\n"
    "}\n"
    "\n"
    "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                       constant uint &cnt [[buffer(1)]],\n"
    "                       uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < cnt) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "kernel void k_summary_f32(device const float *arr [[buffer(0)]],\n"
    "                          device PhStat *st [[buffer(1)]],\n"
    "                          device uint *summary [[buffer(2)]],\n"
    "                          constant uint4 &cfg [[buffer(3)]],\n"
    "                          uint tid [[thread_position_in_threadgroup]]) {\n"
    "    uint n = cfg.x, stride = cfg.y, item_cnt = cfg.z, flags = cfg.w;\n"
    "    df2 sum = {0.0f, 0.0f};\n"
    "    float lpk = 0.0f;\n"
    "    float lsc = 0.0f, lss = 0.0f;\n"
    "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    if (sf == 0u && (flags & 2u) != 0u) {\n"
    "        for (uint i = tid; i < n; i += 256u) {\n"
    "            float v = arr[i * stride];\n"
    "            if (!isfinite(v)) { st_set(st, ST_NONFIN); break; }\n"
    "            sum = df_add(sum, df_make(v));\n"
    "            float av = fabs(v);\n"
    "            if (av > lpk) lpk = av;\n"
    "            if (av > 0.0f) {\n"
    "                if (lsc == 0.0f) { lsc = av; lss = 1.0f; }\n"
    "                else if (av > lsc) { float r = lsc / av; lss = lss * r * r + 1.0f; lsc = av; }\n"
    "                else { float r = av / lsc; lss += r * r; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup df2 tg_sum[256];\n"
    "    threadgroup float tg_pk[256], tg_sc[256], tg_ss[256];\n"
    "    tg_sum[tid] = sum; tg_pk[tid] = lpk; tg_sc[tid] = lsc; tg_ss[tid] = lss;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) {\n"
    "            tg_sum[tid] = df_add(tg_sum[tid], tg_sum[tid + s]);\n"
    "            if (tg_pk[tid + s] > tg_pk[tid]) tg_pk[tid] = tg_pk[tid + s];\n"
    "            float sc0 = tg_sc[tid], ss0 = tg_ss[tid];\n"
    "            float sc1 = tg_sc[tid + s], ss1 = tg_ss[tid + s];\n"
    "            if (sc1 > 0.0f) {\n"
    "                if (sc0 == 0.0f) { tg_sc[tid] = sc1; tg_ss[tid] = ss1; }\n"
    "                else if (sc0 >= sc1) { float r = sc1 / sc0; tg_ss[tid] = ss0 + ss1 * r * r; }\n"
    "                else { float r = sc0 / sc1; tg_sc[tid] = sc1; tg_ss[tid] = ss1 + ss0 * r * r; }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        float tot = tg_sum[0].hi + tg_sum[0].lo;\n"
    "        float rms = (n > 0u && tg_sc[0] > 0.0f) ? (tg_sc[0] * sqrt(tg_ss[0] / float(n))) : 0.0f;\n"
    "        float pk = tg_pk[0];\n"
    "        atomic_store_explicit(&st->total_bits, as_type<uint>(tot), memory_order_relaxed);\n"
    "        st->ssq_sc = tg_sc[0]; st->ssq_ss = tg_ss[0]; st->peak_val = pk;\n"
    "        if ((flags & 1u) != 0u) {\n"
    "            float st_code = (sf & ST_NONFIN) ? 1.0f : ((sf & ST_RANGE) ? 2.0f : 0.0f);\n"
    "            summary[0] = as_type<uint>(tot);\n"
    "            summary[1] = as_type<uint>(rms);\n"
    "            summary[2] = as_type<uint>(pk);\n"
    "            summary[3] = as_type<uint>(st_code);\n"
    "            summary[4] = item_cnt;\n"
    "            summary[5] = sf;\n"
    "            summary[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
    "            summary[7] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ================= PILLAR 1: TMM / REDHEFFER S-MATRIX =================\n"
    "kernel void k_tmm_val(device const float *sweep_in [[buffer(0)]],\n"
    "                      device const float *nk_in [[buffer(1)]],\n"
    "                      device const float *d_in [[buffer(2)]],\n"
    "                      device PhStat *st [[buffer(3)]],\n"
    "                      constant PhTmmP &p [[buffer(4)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    bool sh_nk = (p.mask & 1u) != 0u;\n"
    "    bool per_d = (p.mask & 2u) != 0u;\n"
    "    uint bits = 0u;\n"
    "    if (p.L > 0u && sh_nk) {\n"
    "        for (uint l = gid; l < p.L; l += gsz) {\n"
    "            float nl = nk_in[l * 2u], kl = nk_in[l * 2u + 1u];\n"
    "            if (!isfinite(nl) || !isfinite(kl)) bits |= ST_NONFIN;\n"
    "            else {\n"
    "                float m2 = fma(nl, nl, kl * kl);\n"
    "                if (!valid_pos(nl) || kl < 0.0f || !isfinite(m2) || !(m2 >= 1.17549435e-38f) || !isfinite(1.0f / m2)) bits |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (p.L > 0u && !per_d) {\n"
    "        for (uint l = gid; l < p.L; l += gsz) {\n"
    "            float dj = d_in[l];\n"
    "            if (!isfinite(dj)) bits |= ST_NONFIN;\n"
    "            else if (dj < 0.0f) bits |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    for (uint i = gid; i < span; i += gsz) {\n"
    "        uint b = p.b_start + i;\n"
    "        float lam = sweep_in[b * 4u + 0u];\n"
    "        float th  = sweep_in[b * 4u + 1u];\n"
    "        float pol = sweep_in[b * 4u + 2u];\n"
    "        float n0  = sweep_in[b * 4u + 3u];\n"
    "        if (!isfinite(lam) || !isfinite(th) || !isfinite(pol) || !isfinite(n0)) {\n"
    "            bits |= ST_NONFIN;\n"
    "        } else {\n"
    "            float kv = TWO_PI_HI / lam;\n"
    "            if (!valid_pos(lam) || !valid_pos_sq(n0) || !valid_pos(kv) ||\n"
    "                th < 0.0f || th >= (0.5f * PI_F - 1e-6f) || (pol != 0.0f && pol != 1.0f)) {\n"
    "                bits |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "        if (p.L > 0u && !sh_nk) {\n"
    "            for (uint l = 0u; l < p.L; l++) {\n"
    "                float nl = nk_in[(b * p.L + l) * 2u];\n"
    "                float kl = nk_in[(b * p.L + l) * 2u + 1u];\n"
    "                if (!isfinite(nl) || !isfinite(kl)) bits |= ST_NONFIN;\n"
    "                else {\n"
    "                    float m2 = fma(nl, nl, kl * kl);\n"
    "                    if (!valid_pos(nl) || kl < 0.0f || !isfinite(m2) || !(m2 >= 1.17549435e-38f) || !isfinite(1.0f / m2)) bits |= ST_RANGE;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (p.L > 0u && per_d) {\n"
    "            for (uint l = 0u; l < p.L; l++) {\n"
    "                float dj = d_in[b * p.L + l];\n"
    "                if (!isfinite(dj)) bits |= ST_NONFIN;\n"
    "                else if (dj < 0.0f) bits |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (bits != 0u) st_set(st, bits);\n"
    "}\n"
    "\n"
    "kernel void k_tmm_solve(device const float *sweep_in [[buffer(0)]],\n"
    "                        device const float *nk_in [[buffer(1)]],\n"
    "                        device const float *d_in [[buffer(2)]],\n"
    "                        device float *rta_out [[buffer(3)]],\n"
    "                        device float *amp_out [[buffer(4)]],\n"
    "                        device float *gd_out [[buffer(5)]],\n"
    "                        device PhStat *st [[buffer(6)]],\n"
    "                        constant PhTmmP &p [[buffer(7)]],\n"
    "                        threadgroup float *smem [[threadgroup(0)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    bool sh_nk = (p.mask & 1u) != 0u;\n"
    "    bool per_d = (p.mask & 2u) != 0u;\n"
    "    bool has_amp = (p.mask & 4u) != 0u;\n"
    "    bool want_gd = (p.mask & 8u) != 0u;\n"
    "    threadgroup float2 *s_nk = (threadgroup float2 *)smem;\n"
    "    threadgroup float *s_d = smem + 2u * p.L;\n"
    "    if (p.L > 0u && sh_nk) {\n"
    "        for (uint l = tid; l < p.L; l += 256u) {\n"
    "            s_nk[l] = float2(nk_in[l * 2u], nk_in[l * 2u + 1u]);\n"
    "        }\n"
    "    }\n"
    "    if (p.L > 0u && !per_d) {\n"
    "        for (uint l = tid; l < p.L; l += 256u) s_d[l] = d_in[l];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    if (gid >= span) return;\n"
    "    uint b = p.b_start + gid;\n"
    "\n"
    "    float lam = sweep_in[b * 4u + 0u];\n"
    "    float th  = sweep_in[b * 4u + 1u];\n"
    "    bool is_tm = (sweep_in[b * 4u + 2u] != 0.0f);\n"
    "    float n0  = sweep_in[b * 4u + 3u];\n"
    "    df2 k_vac_df = df_div(df2{TWO_PI_HI, TWO_PI_LO}, df_make(lam));\n"
    "    float k_vac = k_vac_df.hi + k_vac_df.lo;\n"
    "    float cos_th = cos(th), sin_th = sin(th);\n"
    "    float alpha = n0 * sin_th;\n"
    "    float alpha2 = alpha * alpha;\n"
    "    float y0 = is_tm ? (cos_th / n0) : (n0 * cos_th);\n"
    "    float2 Y_prev = float2(y0, 0.0f);\n"
    "    float2 N_sub = float2(p.n_sub, p.k_sub);\n"
    "    float2 N_sub2 = cmul(N_sub, N_sub);\n"
    "    float2 nz_sub = csqrt_phys(N_sub2.x - alpha2, N_sub2.y);\n"
    "    float2 Y_sub = is_tm ? cdiv(nz_sub, N_sub2) : nz_sub;\n"
    "\n"
    "    float2 s11, s12, s21, s22;\n"
    "    float2 ds11 = float2(0.0f), ds12 = float2(0.0f);\n"
    "    float2 ds21 = float2(0.0f), ds22 = float2(0.0f);\n"
    "\n"
    "    if (p.L == 0u) {\n"
    "        float2 den = Y_prev + Y_sub;\n"
    "        if (cabs2(den) == 0.0f) { s11 = float2(0.0f); s21 = float2(1.0f, 0.0f); }\n"
    "        else { s11 = cdiv(Y_prev - Y_sub, den); s21 = cdiv(2.0f * Y_prev, den); }\n"
    "        s12 = float2(0.0f); s22 = float2(0.0f);\n"
    "    } else {\n"
    "        float2 N1 = sh_nk ? s_nk[0] : float2(nk_in[(b * p.L) * 2u], nk_in[(b * p.L) * 2u + 1u]);\n"
    "        float2 N1_2 = cmul(N1, N1);\n"
    "        float2 nz_cur = csqrt_phys(N1_2.x - alpha2, N1_2.y);\n"
    "        float2 Y_cur = is_tm ? cdiv(nz_cur, N1_2) : nz_cur;\n"
    "        float2 den0 = Y_prev + Y_cur;\n"
    "        if (cabs2(den0) == 0.0f) {\n"
    "            s11 = float2(0.0f); s21 = float2(1.0f, 0.0f);\n"
    "            s12 = float2(1.0f, 0.0f); s22 = float2(0.0f);\n"
    "        } else {\n"
    "            s11 = cdiv(Y_prev - Y_cur, den0);\n"
    "            s21 = float2(1.0f + s11.x, s11.y);\n"
    "            s12 = float2(1.0f - s11.x, -s11.y);\n"
    "            s22 = -s11;\n"
    "        }\n"
    "        for (uint l = 0u; l < p.L; l++) {\n"
    "            float dj = per_d ? d_in[b * p.L + l] : s_d[l];\n"
    "            float ph_raw = k_vac * (nz_cur.x * dj);\n"
    "            if (!isfinite(ph_raw)) { st_set(st, ST_NONFIN); return; }\n"
    "            float ph_re = (fabs(ph_raw) > 256.0f)\n"
    "                              ? df_mod_2pi(df_mul(k_vac_df, df_tp(nz_cur.x, dj)))\n"
    "                              : ph_raw;\n"
    "            float ph_im = k_vac * nz_cur.y * dj;\n"
    "            float att = (ph_im > 80.0f) ? 0.0f : exp(-ph_im);\n"
    "            float2 pj = float2(att * cos(ph_re), att * sin(ph_re));\n"
    "            float2 pj2 = cmul(pj, pj);\n"
    "            if (want_gd) {\n"
    "                float2 inz_d = float2(-nz_cur.y * dj, nz_cur.x * dj);\n"
    "                float2 dpj = cmul(inz_d, pj);\n"
    "                float2 twp = 2.0f * cmul(pj, dpj);\n"
    "                ds21 = cmul(pj, ds21) + cmul(dpj, s21);\n"
    "                ds12 = cmul(pj, ds12) + cmul(dpj, s12);\n"
    "                ds22 = cmul(pj2, ds22) + cmul(twp, s22);\n"
    "            }\n"
    "            s21 = cmul(pj, s21);\n"
    "            s12 = cmul(pj, s12);\n"
    "            s22 = cmul(pj2, s22);\n"
    "\n"
    "            float2 Y_next, nz_next = float2(0.0f);\n"
    "            if (l + 1u < p.L) {\n"
    "                float2 Nn = sh_nk ? s_nk[l + 1u]\n"
    "                                  : float2(nk_in[(b * p.L + l + 1u) * 2u],\n"
    "                                           nk_in[(b * p.L + l + 1u) * 2u + 1u]);\n"
    "                float2 Nn2 = cmul(Nn, Nn);\n"
    "                nz_next = csqrt_phys(Nn2.x - alpha2, Nn2.y);\n"
    "                Y_next = is_tm ? cdiv(nz_next, Nn2) : nz_next;\n"
    "            } else {\n"
    "                Y_next = Y_sub;\n"
    "            }\n"
    "            float2 den_i = Y_cur + Y_next;\n"
    "            float2 rij = (cabs2(den_i) == 0.0f) ? float2(0.0f) : cdiv(Y_cur - Y_next, den_i);\n"
    "            float2 tf = float2(1.0f + rij.x, rij.y);\n"
    "            float2 tb = float2(1.0f - rij.x, -rij.y);\n"
    "            float2 denom = float2(1.0f, 0.0f) - cmul(s22, rij);\n"
    "            float2 D = (cabs2(denom) > 1e-36f) ? cdiv(float2(1.0f, 0.0f), denom) : float2(0.0f);\n"
    "            float2 D_s21 = cmul(D, s21);\n"
    "            float2 s12_D = cmul(s12, D);\n"
    "            if (want_gd) {\n"
    "                float2 D2 = cmul(D, D);\n"
    "                float2 dD = cmul(cmul(D2, rij), ds22);\n"
    "                float2 term = cmul(ds12, D_s21) + cmul(cmul(s12, dD), s21) + cmul(s12_D, ds21);\n"
    "                ds11 = ds11 + cmul(rij, term);\n"
    "                ds21 = cmul(tf, cmul(dD, s21) + cmul(D, ds21));\n"
    "                ds12 = cmul(tb, cmul(ds12, D) + cmul(s12, dD));\n"
    "                ds22 = cmul(cmul(tf, tb), cmul(D2, ds22));\n"
    "            }\n"
    "            s11 = s11 + cmul(cmul(s12_D, rij), s21);\n"
    "            s21 = cmul(tf, D_s21);\n"
    "            s12 = cmul(s12_D, tb);\n"
    "            s22 = -rij + cmul(cmul(tf, cmul(s22, D)), tb);\n"
    "            Y_cur = Y_next;\n"
    "            nz_cur = nz_next;\n"
    "        }\n"
    "    }\n"
    "    float R = cabs2(s11);\n"
    "    float T = (y0 > 0.0f && Y_sub.x > 0.0f) ? ((Y_sub.x / y0) * cabs2(s21)) : 0.0f;\n"
    "    float A = 1.0f - R - T;\n"
    "    float ph_r = atan2(s11.y, s11.x);\n"
    "    if (!isfinite(R) || !isfinite(T) || !isfinite(A) || !isfinite(ph_r)) {\n"
    "        st_set(st, ST_NONFIN);\n"
    "        return;\n"
    "    }\n"
    "    rta_out[b * 4u + 0u] = R;\n"
    "    rta_out[b * 4u + 1u] = T;\n"
    "    rta_out[b * 4u + 2u] = A;\n"
    "    rta_out[b * 4u + 3u] = ph_r;\n"
    "    if (has_amp) {\n"
    "        amp_out[b * 4u + 0u] = s11.x;\n"
    "        amp_out[b * 4u + 1u] = s11.y;\n"
    "        amp_out[b * 4u + 2u] = s21.x;\n"
    "        amp_out[b * 4u + 3u] = s21.y;\n"
    "    }\n"
    "    if (want_gd) {\n"
    "        float gd_r = (R > 1e-24f) ? cdiv(ds11, s11).y : 0.0f;\n"
    "        float t2 = cabs2(s21);\n"
    "        float gd_t = (t2 > 1e-24f) ? cdiv(ds21, s21).y : 0.0f;\n"
    "        if (!isfinite(gd_r) || !isfinite(gd_t)) { st_set(st, ST_NONFIN); return; }\n"
    "        gd_out[b * 2u + 0u] = gd_r;\n"
    "        gd_out[b * 2u + 1u] = gd_t;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 2 (2D FDFD Eigenmodes) & Pillar 3 (Pade(1,1) BPM)
// ---------------------------------------------------------------------------

static const char *const k_ph_msl_part2 =
    "// ================= PILLAR 2: 2D FDFD WAVEGUIDE EIGENMODES =================\n"
    "kernel void k_mode_scan_n(device const float *n_in [[buffer(0)]],\n"
    "                          device float2 *part_mm [[buffer(1)]],\n"
    "                          device PhStat *st [[buffer(2)]],\n"
    "                          constant PhModeP &p [[buffer(3)]],\n"
    "                          uint tid [[thread_position_in_threadgroup]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    uint stride = p.n_tgs * 256u;\n"
    "    float lmin = FLT_MAX, lmax = 0.0f;\n"
    "    uint bits = 0u;\n"
    "    for (uint i = tgid * 256u + tid; i < nn; i += stride) {\n"
    "        float nv = n_in[i];\n"
    "        if (!isfinite(nv)) {\n"
    "            bits |= ST_NONFIN;\n"
    "        } else if (!valid_pos_sq(nv)) {\n"
    "            bits |= ST_RANGE;\n"
    "        } else {\n"
    "            if (nv < lmin) lmin = nv;\n"
    "            if (nv > lmax) lmax = nv;\n"
    "        }\n"
    "    }\n"
    "    if (bits != 0u) st_set(st, bits);\n"
    "    threadgroup float smin[256], smax[256];\n"
    "    smin[tid] = lmin; smax[tid] = lmax;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) {\n"
    "            if (smin[tid + s] < smin[tid]) smin[tid] = smin[tid + s];\n"
    "            if (smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) part_mm[tgid] = float2(smin[0], smax[0]);\n"
    "}\n"
    "\n"
    "kernel void k_mode_setup(device const float2 *part_mm [[buffer(0)]],\n"
    "                         device PhModeState *ms [[buffer(1)]],\n"
    "                         device PhStat *st [[buffer(2)]],\n"
    "                         constant PhModeP &p [[buffer(3)]],\n"
    "                         uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    float lmin = FLT_MAX, lmax = 0.0f;\n"
    "    for (uint i = tid; i < p.n_tgs; i += 256u) {\n"
    "        float2 mm = part_mm[i];\n"
    "        if (mm.x < lmin) lmin = mm.x;\n"
    "        if (mm.y > lmax) lmax = mm.y;\n"
    "    }\n"
    "    threadgroup float smin[256], smax[256];\n"
    "    smin[tid] = lmin; smax[tid] = lmax;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) {\n"
    "            if (smin[tid + s] < smin[tid]) smin[tid] = smin[tid + s];\n"
    "            if (smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        float nmin = smin[0], nmax = smax[0];\n"
    "        float emin = nmin * nmin, emax = nmax * nmax;\n"
    "        float k02_emax = p.k0_2 * emax;\n"
    "        float m0 = 0.05f * p.k0_2 * (emax - emin);\n"
    "        float m1 = 0.01f * k02_emax;\n"
    "        float m2 = 1e-4f * (p.inv_dx2 + ((p.ny > 1u) ? p.inv_dy2 : 0.0f));\n"
    "        float margin = (m0 > m1) ? m0 : m1;\n"
    "        if (m2 > margin) margin = m2;\n"
    "        float sigma = k02_emax + margin;\n"
    "        if (!isfinite(k02_emax) || !isfinite(sigma)) {\n"
    "            st_set(st, ST_RANGE);\n"
    "            return;\n"
    "        }\n"
    "        ms->n_min = nmin; ms->n_max = nmax; ms->sigma = sigma;\n"
    "        ms->n_thresh = (p.n_core_thresh > 0.0f) ? p.n_core_thresh : 0.5f * (nmin + nmax);\n"
    "        ms->converged = 0u; ms->iters_used = 0u; ms->max_rel = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_init(device const float *n_in [[buffer(0)]],\n"
    "                        device float *pml_d [[buffer(1)]],\n"
    "                        device float *inv_md [[buffer(2)]],\n"
    "                        device float *Q [[buffer(3)]],\n"
    "                        device const PhModeState *ms [[buffer(4)]],\n"
    "                        device PhStat *st [[buffer(5)]],\n"
    "                        constant PhModeP &p [[buffer(6)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn) return;\n"
    "    uint iy = gid / p.nx, ix = gid % p.nx;\n"
    "    bool neu_x = (p.mask & 1u) != 0u;\n"
    "    bool neu_y = (p.mask & 2u) != 0u;\n"
    "    float nv = n_in[gid], ec = nv * nv;\n"
    "    float pm = 0.0f;\n"
    "    if (p.pml_layers > 0u && p.pml_sigma > 0.0f) {\n"
    "        float pl = float(p.pml_layers);\n"
    "        float dxp = 0.0f, dyp = 0.0f;\n"
    "        if (!neu_x) {\n"
    "            if (ix < p.pml_layers) dxp = float(p.pml_layers - ix) / pl;\n"
    "            else if (ix >= p.nx - p.pml_layers) dxp = float(ix - (p.nx - p.pml_layers) + 1u) / pl;\n"
    "        }\n"
    "        if (p.ny > 1u && !neu_y) {\n"
    "            if (iy < p.pml_layers) dyp = float(p.pml_layers - iy) / pl;\n"
    "            else if (iy >= p.ny - p.pml_layers) dyp = float(iy - (p.ny - p.pml_layers) + 1u) / pl;\n"
    "        }\n"
    "        pm = (p.pml_sigma * p.pml_sigma) * (dxp * dxp + dyp * dyp);\n"
    "    }\n"
    "    pml_d[gid] = pm;\n"
    "    float diag = p.k0_2 * ec - pm;\n"
    "    if (p.pol == 1u) {\n"
    "        if (ix > 0u) { float eL = n_in[gid - 1u]; diag -= (ec / (0.5f * ec + 0.5f * (eL * eL))) * p.inv_dx2; }\n"
    "        else if (!neu_x) diag -= p.inv_dx2;\n"
    "        if (ix + 1u < p.nx) { float eR = n_in[gid + 1u]; diag -= (ec / (0.5f * ec + 0.5f * (eR * eR))) * p.inv_dx2; }\n"
    "        else if (!neu_x) diag -= p.inv_dx2;\n"
    "    } else {\n"
    "        if (ix > 0u || !neu_x) diag -= p.inv_dx2;\n"
    "        if (ix + 1u < p.nx || !neu_x) diag -= p.inv_dx2;\n"
    "    }\n"
    "    if (p.ny > 1u) {\n"
    "        if (p.pol == 2u) {\n"
    "            if (iy > 0u) { float eD = n_in[gid - p.nx]; diag -= (ec / (0.5f * ec + 0.5f * (eD * eD))) * p.inv_dy2; }\n"
    "            else if (!neu_y) diag -= p.inv_dy2;\n"
    "            if (iy + 1u < p.ny) { float eU = n_in[gid + p.nx]; diag -= (ec / (0.5f * ec + 0.5f * (eU * eU))) * p.inv_dy2; }\n"
    "            else if (!neu_y) diag -= p.inv_dy2;\n"
    "        } else {\n"
    "            if (iy > 0u || !neu_y) diag -= p.inv_dy2;\n"
    "            if (iy + 1u < p.ny || !neu_y) diag -= p.inv_dy2;\n"
    "        }\n"
    "    }\n"
    "    float md = ms->sigma - diag;\n"
    "    inv_md[gid] = (md > 1e-30f) ? (1.0f / md) : 1.0f;\n"
    "\n"
    "    float emin = ms->n_min * ms->n_min, emax = ms->n_max * ms->n_max;\n"
    "    float espan = emax - emin;\n"
    "    float wt = (espan > 1e-12f) ? (0.15f + 0.85f * ((ec - emin) / espan)) : 1.0f;\n"
    "    float tx = (float(ix) + 0.5f) / float(p.nx);\n"
    "    float ty = (float(iy) + 0.5f) / float(p.ny);\n"
    "    for (uint m = 0u; m < p.P; m++) {\n"
    "        uint mx = 0u, my = 0u;\n"
    "        if (p.ny == 1u) { mx = m; my = 0u; }\n"
    "        else {\n"
    "            uint deg = 0u, rem = m;\n"
    "            while (rem > deg) { rem -= (deg + 1u); deg++; }\n"
    "            mx = deg - rem; my = rem;\n"
    "        }\n"
    "        float fx = neu_x ? cos(PI_F * float(mx) * tx) : sin(PI_F * float(mx + 1u) * tx);\n"
    "        float fy = (p.ny > 1u) ? (neu_y ? cos(PI_F * float(my) * ty) : sin(PI_F * float(my + 1u) * ty)) : 1.0f;\n"
    "        Q[m * nn + gid] = fx * fy * wt;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Halo-tiled 16x16 fused block stencil y = A x (or sigma*x - A x) + optional per-col dot\n"
    "kernel void k_mode_block_ap(device const float *n_in [[buffer(0)]],\n"
    "                            device const float *pml_d [[buffer(1)]],\n"
    "                            device const float *X [[buffer(2)]],\n"
    "                            device float *Y [[buffer(3)]],\n"
    "                            device float2 *part_dot [[buffer(4)]],\n"
    "                            device const PhModeState *ms [[buffer(5)]],\n"
    "                            device PhStat *st [[buffer(6)]],\n"
    "                            constant PhModeP &p [[buffer(7)]],\n"
    "                            constant uint4 &op [[buffer(8)]],\n"
    "                            uint2 ltid [[thread_position_in_threadgroup]],\n"
    "                            uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                            uint2 gdim [[threadgroups_per_grid]]) {\n"
    "    uint tid = ltid.y * 16u + ltid.x;\n"
    "    uint shifted = op.x, do_dot = op.y, ncols = op.z, chk_conv = op.w;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || (chk_conv != 0u && ms->converged != 0u)) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint bx = tgid.x * 16u, by = tgid.y * 16u;\n"
    "    uint ix = bx + ltid.x, iy = by + ltid.y;\n"
    "    bool inb = (ix < p.nx && iy < p.ny);\n"
    "    uint nn = p.nx * p.ny;\n"
    "    uint id = iy * p.nx + ix;\n"
    "    bool neu_x = (p.mask & 1u) != 0u;\n"
    "    bool neu_y = (p.mask & 2u) != 0u;\n"
    "\n"
    "    threadgroup float s_n[18 * 18];\n"
    "    for (uint k = tid; k < 324u; k += 256u) {\n"
    "        uint sy = k / 18u, sx = k % 18u;\n"
    "        int gx = int(bx) + int(sx) - 1;\n"
    "        int gy = int(by) + int(sy) - 1;\n"
    "        if (gx >= 0 && gx < int(p.nx) && gy >= 0 && gy < int(p.ny)) {\n"
    "            s_n[k] = n_in[uint(gy) * p.nx + uint(gx)];\n"
    "        } else {\n"
    "            s_n[k] = 1.0f;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float diag = 0.0f, cL = 0.0f, cR = 0.0f, cD = 0.0f, cU = 0.0f;\n"
    "    if (inb) {\n"
    "        uint si = (ltid.y + 1u) * 18u + (ltid.x + 1u);\n"
    "        float nc = s_n[si], ec = nc * nc;\n"
    "        diag = p.k0_2 * ec - pml_d[id];\n"
    "        if (p.pol == 1u) {\n"
    "            if (ix > 0u) { float nL = s_n[si - 1u]; float eL = 0.5f * ec + 0.5f * (nL * nL); cL = (nc * nL) * p.inv_dx2 / eL; diag -= (ec / eL) * p.inv_dx2; }\n"
    "            else if (!neu_x) diag -= p.inv_dx2;\n"
    "            if (ix + 1u < p.nx) { float nR = s_n[si + 1u]; float eR = 0.5f * ec + 0.5f * (nR * nR); cR = (nc * nR) * p.inv_dx2 / eR; diag -= (ec / eR) * p.inv_dx2; }\n"
    "            else if (!neu_x) diag -= p.inv_dx2;\n"
    "        } else {\n"
    "            if (ix > 0u) { cL = p.inv_dx2; diag -= p.inv_dx2; } else if (!neu_x) diag -= p.inv_dx2;\n"
    "            if (ix + 1u < p.nx) { cR = p.inv_dx2; diag -= p.inv_dx2; } else if (!neu_x) diag -= p.inv_dx2;\n"
    "        }\n"
    "        if (p.ny > 1u) {\n"
    "            if (p.pol == 2u) {\n"
    "                if (iy > 0u) { float nD = s_n[si - 18u]; float eD = 0.5f * ec + 0.5f * (nD * nD); cD = (nc * nD) * p.inv_dy2 / eD; diag -= (ec / eD) * p.inv_dy2; }\n"
    "                else if (!neu_y) diag -= p.inv_dy2;\n"
    "                if (iy + 1u < p.ny) { float nU = s_n[si + 18u]; float eU = 0.5f * ec + 0.5f * (nU * nU); cU = (nc * nU) * p.inv_dy2 / eU; diag -= (ec / eU) * p.inv_dy2; }\n"
    "                else if (!neu_y) diag -= p.inv_dy2;\n"
    "            } else {\n"
    "                if (iy > 0u) { cD = p.inv_dy2; diag -= p.inv_dy2; } else if (!neu_y) diag -= p.inv_dy2;\n"
    "                if (iy + 1u < p.ny) { cU = p.inv_dy2; diag -= p.inv_dy2; } else if (!neu_y) diag -= p.inv_dy2;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    float sig = ms->sigma;\n"
    "    uint tg_flat = tgid.y * gdim.x + tgid.x;\n"
    "    uint sg = tid >> 5u, sl = tid & 31u;\n"
    "    threadgroup float s_x[18 * 18];\n"
    "    threadgroup float s_sg[8];\n"
    "    for (uint m = 0u; m < ncols; m++) {\n"
    "        uint moff = m * nn;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint k = tid; k < 324u; k += 256u) {\n"
    "            uint sy = k / 18u, sx = k % 18u;\n"
    "            int gx = int(bx) + int(sx) - 1;\n"
    "            int gy = int(by) + int(sy) - 1;\n"
    "            if (gx >= 0 && gx < int(p.nx) && gy >= 0 && gy < int(p.ny)) {\n"
    "                s_x[k] = X[moff + uint(gy) * p.nx + uint(gx)];\n"
    "            } else {\n"
    "                s_x[k] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float prod = 0.0f;\n"
    "        if (inb) {\n"
    "            uint si = (ltid.y + 1u) * 18u + (ltid.x + 1u);\n"
    "            float xc = s_x[si];\n"
    "            float acc = diag * xc;\n"
    "            if (ix > 0u) acc = fma(cL, s_x[si - 1u], acc);\n"
    "            if (ix + 1u < p.nx) acc = fma(cR, s_x[si + 1u], acc);\n"
    "            if (iy > 0u) acc = fma(cD, s_x[si - 18u], acc);\n"
    "            if (iy + 1u < p.ny) acc = fma(cU, s_x[si + 18u], acc);\n"
    "            float yv = (shifted != 0u) ? (sig * xc - acc) : acc;\n"
    "            Y[moff + id] = yv;\n"
    "            prod = xc * yv;\n"
    "        }\n"
    "        if (do_dot != 0u) {\n"
    "            float sp = simd_sum(prod);\n"
    "            if (sl == 0u) s_sg[sg] = sp;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                float tot = (s_sg[0] + s_sg[1]) + (s_sg[2] + s_sg[3]) +\n"
    "                            (s_sg[4] + s_sg[5]) + (s_sg[6] + s_sg[7]);\n"
    "                part_dot[tg_flat * ncols + m] = float2(tot, 0.0f);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Computes partial Gram matrix part[tgid, a * P + b] = dot(X_a, Y_b)\n"
    "// 4x4 register-tiled native FMA + single-barrier simd_sum reduction.\n"
    "kernel void k_mode_gram(device const float *X [[buffer(0)]],\n"
    "                        device const float *Y [[buffer(1)]],\n"
    "                        device float2 *part [[buffer(2)]],\n"
    "                        device const PhModeState *ms [[buffer(3)]],\n"
    "                        device PhStat *st [[buffer(4)]],\n"
    "                        constant PhModeP &p [[buffer(5)]],\n"
    "                        constant uint4 &op [[buffer(6)]],\n"
    "                        uint tid [[thread_position_in_threadgroup]],\n"
    "                        uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    uint sym = op.x, chk_conv = op.y, out_base = op.z, P = p.P;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || (chk_conv != 0u && ms->converged != 0u)) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    uint stride = p.n_tgs * 256u;\n"
    "    uint sg = tid >> 5u, sl = tid & 31u;\n"
    "    threadgroup float s_sg[8 * 16];\n"
    "    for (uint a0 = 0u; a0 < P; a0 += 4u) {\n"
    "        uint a_cnt = (a0 + 4u <= P) ? 4u : (P - a0);\n"
    "        uint b_lim = (sym != 0u) ? (a0 + a_cnt) : P;\n"
    "        for (uint b0 = 0u; b0 < b_lim; b0 += 4u) {\n"
    "            uint b_cnt = (b0 + 4u <= P) ? 4u : (P - b0);\n"
    "            float acc[16];\n"
    "            for (uint k = 0u; k < 16u; k++) acc[k] = 0.0f;\n"
    "            for (uint i = tgid * 256u + tid; i < nn; i += stride) {\n"
    "                float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "                float yv[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "                for (uint ra = 0u; ra < a_cnt; ra++) xv[ra] = X[(a0 + ra) * nn + i];\n"
    "                for (uint rb = 0u; rb < b_cnt; rb++) yv[rb] = Y[(b0 + rb) * nn + i];\n"
    "                for (uint ra = 0u; ra < 4u; ra++) {\n"
    "                    float xa = xv[ra];\n"
    "                    acc[ra * 4u + 0u] = fma(xa, yv[0], acc[ra * 4u + 0u]);\n"
    "                    acc[ra * 4u + 1u] = fma(xa, yv[1], acc[ra * 4u + 1u]);\n"
    "                    acc[ra * 4u + 2u] = fma(xa, yv[2], acc[ra * 4u + 2u]);\n"
    "                    acc[ra * 4u + 3u] = fma(xa, yv[3], acc[ra * 4u + 3u]);\n"
    "                }\n"
    "            }\n"
    "            for (uint k = 0u; k < 16u; k++) {\n"
    "                float sv = simd_sum(acc[k]);\n"
    "                if (sl == 0u) s_sg[sg * 16u + k] = sv;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid < 16u) {\n"
    "                uint ra = tid >> 2u, rb = tid & 3u;\n"
    "                uint a = a0 + ra, b = b0 + rb;\n"
    "                if (ra < a_cnt && rb < b_cnt && (sym == 0u || b <= a)) {\n"
    "                    float tot = (s_sg[0u * 16u + tid] + s_sg[1u * 16u + tid]) +\n"
    "                                (s_sg[2u * 16u + tid] + s_sg[3u * 16u + tid]) +\n"
    "                                (s_sg[4u * 16u + tid] + s_sg[5u * 16u + tid]) +\n"
    "                                (s_sg[6u * 16u + tid] + s_sg[7u * 16u + tid]);\n"
    "                    float2 v = float2(tot, 0.0f);\n"
    "                    part[out_base + (tgid * P * P) + a * P + b] = v;\n"
    "                    if (sym != 0u && a != b) part[out_base + (tgid * P * P) + b * P + a] = v;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 1-simdgroup Gram reduce + either direct store (mode=0), Cholesky R=L^-T (mode=1)\n"
    "kernel void k_mode_gram_factor(device const float2 *part [[buffer(0)]],\n"
    "                               device PhModeState *ms [[buffer(1)]],\n"
    "                               device PhStat *st [[buffer(2)]],\n"
    "                               constant PhModeP &p [[buffer(3)]],\n"
    "                               constant uint4 &op [[buffer(4)]],\n"
    "                               uint tid [[thread_position_in_threadgroup]]) {\n"
    "    uint mode = op.x, chk_conv = op.y;\n"
    "    if (simd_broadcast((st_has_err(st) || (chk_conv != 0u && ms->converged != 0u)) ? 1u : 0u, 0) != 0u) return;\n"
    "    uint P = p.P;\n"
    "    threadgroup df2 G[16 * 16];\n"
    "    for (uint e = tid; e < P * P; e += 32u) {\n"
    "        df2 s = {0.0f, 0.0f};\n"
    "        for (uint t = 0u; t < p.n_tgs; t++) {\n"
    "            float2 v = part[t * P * P + e];\n"
    "            s = df_add(s, df2{v.x, v.y});\n"
    "        }\n"
    "        G[e] = s;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (mode == 0u) {\n"
    "        for (uint e = tid; e < P * P; e += 32u) ms->C[e] = G[e].hi + G[e].lo;\n"
    "        return;\n"
    "    }\n"
    "    // Mode 1: Cholesky L L^T = G in df2, then R = L^-T in ms->C (rank-deficient safe)\n"
    "    if (tid == 0u) {\n"
    "        df2 L[16 * 16];\n"
    "        bool ok[16];\n"
    "        for (uint i = 0u; i < P * P; i++) L[i] = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < P; i++) {\n"
    "            ok[i] = true;\n"
    "            for (uint j = 0u; j <= i; j++) {\n"
    "                df2 s = G[i * P + j];\n"
    "                for (uint k = 0u; k < j; k++) {\n"
    "                    if (ok[k]) s = df_sub(s, df_mul(L[i * P + k], L[j * P + k]));\n"
    "                }\n"
    "                if (i == j) {\n"
    "                    if (s.hi > 1e-20f) L[i * P + i] = df_sqrt(s);\n"
    "                    else { ok[i] = false; L[i * P + i] = {0.0f, 0.0f}; }\n"
    "                } else {\n"
    "                    L[i * P + j] = ok[j] ? df_div(s, L[j * P + j]) : df2{0.0f, 0.0f};\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        df2 Linv[16 * 16];\n"
    "        for (uint i = 0u; i < P * P; i++) Linv[i] = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < P; i++) {\n"
    "            if (!ok[i]) continue;\n"
    "            Linv[i * P + i] = df_div(df_make(1.0f), L[i * P + i]);\n"
    "            for (uint j = 0u; j < i; j++) {\n"
    "                if (!ok[j]) continue;\n"
    "                df2 s = {0.0f, 0.0f};\n"
    "                for (uint k = j; k < i; k++) {\n"
    "                    if (ok[k]) s = df_sub(s, df_mul(L[i * P + k], Linv[k * P + j]));\n"
    "                }\n"
    "                Linv[i * P + j] = df_div(s, L[i * P + i]);\n"
    "            }\n"
    "        }\n"
    "        for (uint i = 0u; i < P; i++) {\n"
    "            for (uint j = 0u; j < P; j++) {\n"
    "                df2 r = Linv[j * P + i];\n"
    "                ms->C[i * P + j] = r.hi + r.lo;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Applies W <- W - Q * C (mode=0) or W <- W * C (mode=1) in-place via registers\n"
    "kernel void k_mode_lincomb(device const float *A [[buffer(0)]],\n"
    "                           device float *B [[buffer(1)]],\n"
    "                           device float *Tmp [[buffer(2)]],\n"
    "                           device const PhModeState *ms [[buffer(3)]],\n"
    "                           device PhStat *st [[buffer(4)]],\n"
    "                           constant PhModeP &p [[buffer(5)]],\n"
    "                           constant uint4 &op [[buffer(6)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint tid [[thread_position_in_threadgroup]]) {\n"
    "    (void)Tmp;\n"
    "    uint mode = op.x, chk_conv = op.y;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    threadgroup float s_C[16 * 16];\n"
    "    uint P = p.P;\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || (chk_conv != 0u && ms->converged != 0u)) ? 1u : 0u;\n"
    "    if (tid < P * P) s_C[tid] = ms->C[tid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn) return;\n"
    "    float x[16];\n"
    "    if (mode == 0u) {\n"
    "        for (uint i = 0u; i < P; i++) x[i] = A[i * nn + gid];\n"
    "        for (uint j = 0u; j < P; j++) {\n"
    "            float v = B[j * nn + gid];\n"
    "            for (uint i = 0u; i < P; i++) v = fma(-s_C[i * P + j], x[i], v);\n"
    "            B[j * nn + gid] = v;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = 0u; i < P; i++) x[i] = B[i * nn + gid];\n"
    "        for (uint j = 0u; j < P; j++) {\n"
    "            float v = 0.0f;\n"
    "            for (uint i = 0u; i < P; i++) v = fma(s_C[i * P + j], x[i], v);\n"
    "            B[j * nn + gid] = v;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "inline float mode_hypot(float a, float b) {\n"
    "    float aa = fabs(a), bb = fabs(b);\n"
    "    float mx = fmax(aa, bb), mn = fmin(aa, bb);\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    float r = mn / mx;\n"
    "    return mx * sqrt(fma(r, r, 1.0f));\n"
    "}\n"
    "\n"
    "// 1-simdgroup native-float Rayleigh-Ritz symmetric eigensolver (D = P or 2P <= 32)\n"
    "kernel void k_mode_rr_eig(device const float2 *part [[buffer(0)]],\n"
    "                          device PhModeState *ms [[buffer(1)]],\n"
    "                          device PhStat *st [[buffer(2)]],\n"
    "                          constant PhModeP &p [[buffer(3)]],\n"
    "                          constant uint4 &op [[buffer(4)]],\n"
    "                          uint tid [[thread_position_in_threadgroup]]) {\n"
    "    uint D = op.x, chk_conv = op.y;\n"
    "    if (simd_broadcast((st_has_err(st) || (chk_conv != 0u && ms->converged != 0u)) ? 1u : 0u, 0) != 0u) return;\n"
    "    uint P = p.P;\n"
    "    threadgroup float H[32 * 32];\n"
    "    threadgroup float d[32], e[32];\n"
    "    uint blk = p.n_tgs * P * P;\n"
    "    float lmx = 0.0f;\n"
    "    for (uint idx = tid; idx < D * D; idx += 32u) {\n"
    "        uint r = idx / D, c = idx % D;\n"
    "        uint base, rr, cc;\n"
    "        if (D == P) { base = 0u; rr = r; cc = c; }\n"
    "        else if (r < P && c < P) { base = 0u; rr = r; cc = c; }\n"
    "        else if (r < P && c >= P) { base = blk; rr = r; cc = c - P; }\n"
    "        else if (r >= P && c < P) { base = blk; rr = c; cc = r - P; }\n"
    "        else { base = 2u * blk; rr = r - P; cc = c - P; }\n"
    "        df2 s = {0.0f, 0.0f};\n"
    "        for (uint t = 0u; t < p.n_tgs; t++) {\n"
    "            float2 v = part[base + t * P * P + rr * P + cc];\n"
    "            s = df_add(s, df2{v.x, v.y});\n"
    "        }\n"
    "        float val = s.hi + s.lo;\n"
    "        H[idx] = val;\n"
    "        float av = fabs(val);\n"
    "        if (av > lmx) lmx = av;\n"
    "    }\n"
    "    float hmx = simd_max(lmx);\n"
    "    if (hmx > 0.0f) {\n"
    "        for (uint idx = tid; idx < D * D; idx += 32u) H[idx] /= hmx;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u && D > P) {\n"
    "        for (uint j = P; j < D; j++) {\n"
    "            float col_mx = 0.0f;\n"
    "            for (uint r = 0u; r < D; r++) {\n"
    "                float av = fabs(H[r * D + j]);\n"
    "                if (av > col_mx) col_mx = av;\n"
    "            }\n"
    "            if (col_mx == 0.0f) H[j * D + j] = -1000.0f;\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // Native float Householder tred2 on D <= 32 (~8 us)\n"
    "    if (tid == 0u) {\n"
    "        for (uint j = 0u; j < D; j++) d[j] = H[(D - 1u) * D + j];\n"
    "        for (int i = int(D) - 1; i > 0; i--) {\n"
    "            float sc = 0.0f, h = 0.0f;\n"
    "            for (int k = 0; k < i; k++) sc += fabs(d[k]);\n"
    "            if (sc == 0.0f) {\n"
    "                e[i] = d[i - 1];\n"
    "                for (int j = 0; j < i; j++) {\n"
    "                    d[j] = H[(i - 1) * int(D) + j];\n"
    "                    H[i * int(D) + j] = 0.0f; H[j * int(D) + i] = 0.0f;\n"
    "                }\n"
    "            } else {\n"
    "                for (int k = 0; k < i; k++) { d[k] /= sc; h = fma(d[k], d[k], h); }\n"
    "                float f = d[i - 1];\n"
    "                float g = (f > 0.0f) ? -sqrt(h) : sqrt(h);\n"
    "                e[i] = sc * g;\n"
    "                h -= f * g;\n"
    "                d[i - 1] = f - g;\n"
    "                for (int j = 0; j < i; j++) e[j] = 0.0f;\n"
    "                for (int j = 0; j < i; j++) {\n"
    "                    f = d[j]; H[j * int(D) + i] = f;\n"
    "                    g = fma(H[j * int(D) + j], f, e[j]);\n"
    "                    for (int k = j + 1; k < i; k++) {\n"
    "                        float hkj = H[k * int(D) + j];\n"
    "                        g = fma(hkj, d[k], g);\n"
    "                        e[k] = fma(hkj, f, e[k]);\n"
    "                    }\n"
    "                    e[j] = g;\n"
    "                }\n"
    "                f = 0.0f;\n"
    "                for (int j = 0; j < i; j++) { e[j] /= h; f = fma(e[j], d[j], f); }\n"
    "                float hh = f / (h + h);\n"
    "                for (int j = 0; j < i; j++) e[j] = fma(-hh, d[j], e[j]);\n"
    "                for (int j = 0; j < i; j++) {\n"
    "                    f = d[j]; g = e[j];\n"
    "                    for (int k = j; k < i; k++) {\n"
    "                        H[k * int(D) + j] -= fma(f, e[k], g * d[k]);\n"
    "                    }\n"
    "                    d[j] = H[(i - 1) * int(D) + j];\n"
    "                    H[i * int(D) + j] = 0.0f;\n"
    "                }\n"
    "            }\n"
    "            d[i] = h;\n"
    "        }\n"
    "        for (uint i = 0u; i + 1u < D; i++) {\n"
    "            H[(D - 1u) * D + i] = H[i * D + i];\n"
    "            H[i * D + i] = 1.0f;\n"
    "            float h = d[i + 1u];\n"
    "            if (h != 0.0f) {\n"
    "                for (uint k = 0u; k <= i; k++) d[k] = H[k * D + (i + 1u)] / h;\n"
    "                for (uint j = 0u; j <= i; j++) {\n"
    "                    float g = 0.0f;\n"
    "                    for (uint k = 0u; k <= i; k++) g = fma(H[k * D + (i + 1u)], H[k * D + j], g);\n"
    "                    for (uint k = 0u; k <= i; k++) H[k * D + j] = fma(-g, d[k], H[k * D + j]);\n"
    "                }\n"
    "            }\n"
    "            for (uint k = 0u; k <= i; k++) H[k * D + (i + 1u)] = 0.0f;\n"
    "        }\n"
    "        for (uint j = 0u; j < D; j++) { d[j] = H[(D - 1u) * D + j]; H[(D - 1u) * D + j] = 0.0f; }\n"
    "        H[(D - 1u) * D + (D - 1u)] = 1.0f;\n"
    "        for (uint i = 1u; i < D; i++) e[i - 1u] = e[i];\n"
    "        e[D - 1u] = 0.0f;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // Simdgroup-parallel tql2: tid owns row tid of H, zero barriers inside Givens loop\n"
    "    float f_acc = 0.0f, tst1 = 0.0f;\n"
    "    for (uint l = 0u; l < D; l++) {\n"
    "        uint m0 = l;\n"
    "        if (tid == 0u) {\n"
    "            float v1 = fabs(d[l]) + fabs(e[l]);\n"
    "            if (v1 > tst1) tst1 = v1;\n"
    "            while (m0 < D && fabs(e[m0]) > 1e-7f * tst1) m0++;\n"
    "        }\n"
    "        uint m = simd_broadcast(m0, 0);\n"
    "        if (m > l) {\n"
    "            for (uint it = 0u; it < 120u; it++) {\n"
    "                uint done0 = (tid == 0u && fabs(e[l]) <= 1e-7f * tst1) ? 1u : 0u;\n"
    "                if (simd_broadcast(done0, 0) != 0u) break;\n"
    "                float dl1 = 0.0f, el1 = 0.0f, pp = 0.0f;\n"
    "                float c = 1.0f, c2 = 1.0f, c3 = 1.0f, s = 0.0f, s2 = 0.0f;\n"
    "                if (tid == 0u) {\n"
    "                    float g = d[l];\n"
    "                    pp = (d[l + 1u] - g) / (2.0f * e[l]);\n"
    "                    float r = mode_hypot(pp, 1.0f);\n"
    "                    if (pp < 0.0f) r = -r;\n"
    "                    d[l] = e[l] / (pp + r);\n"
    "                    d[l + 1u] = e[l] * (pp + r);\n"
    "                    dl1 = d[l + 1u];\n"
    "                    float h = g - d[l];\n"
    "                    for (uint i = l + 2u; i < D; i++) d[i] -= h;\n"
    "                    f_acc += h;\n"
    "                    pp = d[m];\n"
    "                    el1 = e[l + 1u];\n"
    "                }\n"
    "                for (int i = int(m) - 1; i >= int(l); i--) {\n"
    "                    if (tid == 0u) {\n"
    "                        c3 = c2; c2 = c; s2 = s;\n"
    "                        float g = c * e[i], h = c * pp;\n"
    "                        float r = mode_hypot(pp, e[i]);\n"
    "                        e[i + 1] = s * r;\n"
    "                        s = e[i] / r; c = pp / r;\n"
    "                        pp = c * d[i] - s * g;\n"
    "                        d[i + 1] = h + s * (c * g + s * d[i]);\n"
    "                    }\n"
    "                    float cf = simd_broadcast(c, 0), sf = simd_broadcast(s, 0);\n"
    "                    if (tid < D) {\n"
    "                        float q1 = H[tid * D + uint(i + 1)];\n"
    "                        float q0 = H[tid * D + uint(i)];\n"
    "                        H[tid * D + uint(i + 1)] = fma(sf, q0, cf * q1);\n"
    "                        H[tid * D + uint(i)]     = fma(cf, q0, -sf * q1);\n"
    "                    }\n"
    "                }\n"
    "                if (tid == 0u) {\n"
    "                    pp = -s * s2 * c3 * el1 * e[l] / dl1;\n"
    "                    e[l] = s * pp; d[l] = c * pp;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (tid == 0u) { d[l] += f_acc; e[l] = 0.0f; }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint ord[32];\n"
    "        for (uint i = 0u; i < D; i++) ord[i] = i;\n"
    "        for (uint i = 0u; i < P; i++) {\n"
    "            uint best = i;\n"
    "            for (uint j = i + 1u; j < D; j++) {\n"
    "                if (d[ord[j]] > d[ord[best]]) best = j;\n"
    "            }\n"
    "            uint t = ord[i]; ord[i] = ord[best]; ord[best] = t;\n"
    "            ms->lam[i] = d[ord[i]] * ((hmx > 0.0f) ? hmx : 1.0f);\n"
    "            for (uint r = 0u; r < D; r++) {\n"
    "                ms->C[r * P + i] = H[r * D + ord[i]];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_rotate(device float *Q [[buffer(0)]],\n"
    "                          device float *AQ [[buffer(1)]],\n"
    "                          device const float *W [[buffer(2)]],\n"
    "                          device const float *AW [[buffer(3)]],\n"
    "                          device float *TmpQ [[buffer(4)]],\n"
    "                          device float *TmpAQ [[buffer(5)]],\n"
    "                          device const PhModeState *ms [[buffer(6)]],\n"
    "                          device PhStat *st [[buffer(7)]],\n"
    "                          constant PhModeP &p [[buffer(8)]],\n"
    "                          constant uint4 &op [[buffer(9)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint tid [[thread_position_in_threadgroup]]) {\n"
    "    (void)TmpQ; (void)TmpAQ;\n"
    "    uint D = op.x, chk_conv = op.y, P = p.P;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    threadgroup float s_C[32 * 16];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || (chk_conv != 0u && ms->converged != 0u)) ? 1u : 0u;\n"
    "    for (uint e = tid; e < D * P; e += 256u) s_C[e] = ms->C[e];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn) return;\n"
    "    float qv[16], aqv[16], wv[16], awv[16];\n"
    "    for (uint i = 0u; i < P; i++) { qv[i] = Q[i * nn + gid]; aqv[i] = AQ[i * nn + gid]; }\n"
    "    if (D > P) {\n"
    "        for (uint i = 0u; i < P; i++) { wv[i] = W[i * nn + gid]; awv[i] = AW[i * nn + gid]; }\n"
    "    }\n"
    "    for (uint m = 0u; m < P; m++) {\n"
    "        float sq = 0.0f, sa = 0.0f;\n"
    "        for (uint i = 0u; i < P; i++) {\n"
    "            float c1 = s_C[i * P + m];\n"
    "            sq = fma(c1, qv[i], sq); sa = fma(c1, aqv[i], sa);\n"
    "            if (D > P) {\n"
    "                float c2 = s_C[(P + i) * P + m];\n"
    "                sq = fma(c2, wv[i], sq); sa = fma(c2, awv[i], sa);\n"
    "            }\n"
    "        }\n"
    "        Q[m * nn + gid] = sq; AQ[m * nn + gid] = sa;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_pcg_init(device const float *Q [[buffer(0)]],\n"
    "                            device const float *AQ [[buffer(1)]],\n"
    "                            device const float *inv_md [[buffer(2)]],\n"
    "                            device float *W [[buffer(3)]],\n"
    "                            device float *R [[buffer(4)]],\n"
    "                            device float *Z [[buffer(5)]],\n"
    "                            device float *P_v [[buffer(6)]],\n"
    "                            device float2 *part [[buffer(7)]],\n"
    "                            device const PhModeState *ms [[buffer(8)]],\n"
    "                            device PhStat *st [[buffer(9)]],\n"
    "                            constant PhModeP &p [[buffer(10)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || ms->converged != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny, P = p.P;\n"
    "    uint stride = p.n_tgs * 256u;\n"
    "    uint sg = tid >> 5u, sl = tid & 31u;\n"
    "    threadgroup float s_rz[8], s_r2[8], s_a2[8];\n"
    "    for (uint m = 0u; m < P; m++) {\n"
    "        float lm = ms->lam[m];\n"
    "        float rz = 0.0f, r2 = 0.0f, a2 = 0.0f;\n"
    "        uint moff = m * nn;\n"
    "        for (uint i = tgid * 256u + tid; i < nn; i += stride) {\n"
    "            float qv = Q[moff + i], aqv = AQ[moff + i];\n"
    "            float rv = fma(-lm, qv, aqv);\n"
    "            float zv = inv_md[i] * rv;\n"
    "            W[moff + i] = 0.0f; R[moff + i] = rv; Z[moff + i] = zv; P_v[moff + i] = zv;\n"
    "            rz = fma(rv, zv, rz);\n"
    "            r2 = fma(rv, rv, r2);\n"
    "            a2 = fma(aqv, aqv, a2);\n"
    "        }\n"
    "        float s0 = simd_sum(rz), s1 = simd_sum(r2), s2 = simd_sum(a2);\n"
    "        if (sl == 0u) { s_rz[sg] = s0; s_r2[sg] = s1; s_a2[sg] = s2; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            uint base = (tgid * P + m) * 3u;\n"
    "            float t0 = (s_rz[0] + s_rz[1]) + (s_rz[2] + s_rz[3]) + (s_rz[4] + s_rz[5]) + (s_rz[6] + s_rz[7]);\n"
    "            float t1 = (s_r2[0] + s_r2[1]) + (s_r2[2] + s_r2[3]) + (s_r2[4] + s_r2[5]) + (s_r2[6] + s_r2[7]);\n"
    "            float t2 = (s_a2[0] + s_a2[1]) + (s_a2[2] + s_a2[3]) + (s_a2[4] + s_a2[5]) + (s_a2[6] + s_a2[7]);\n"
    "            part[base + 0u] = float2(t0, 0.0f);\n"
    "            part[base + 1u] = float2(t1, 0.0f);\n"
    "            part[base + 2u] = float2(t2, 0.0f);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_pcg_check(device const float2 *part [[buffer(0)]],\n"
    "                             device PhModeState *ms [[buffer(1)]],\n"
    "                             device PhStat *st [[buffer(2)]],\n"
    "                             constant PhModeP &p [[buffer(3)]],\n"
    "                             constant uint &iter_idx [[buffer(4)]],\n"
    "                             uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || ms->converged != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    uint P = p.P;\n"
    "    float my_rel = 0.0f;\n"
    "    if (tid < P) {\n"
    "        df2 rz = {0.0f, 0.0f}, r2 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f};\n"
    "        for (uint t = 0u; t < p.n_tgs; t++) {\n"
    "            uint base = (t * P + tid) * 3u;\n"
    "            float2 v0 = part[base + 0u], v1 = part[base + 1u], v2 = part[base + 2u];\n"
    "            rz = df_add(rz, df2{v0.x, v0.y});\n"
    "            r2 = df_add(r2, df2{v1.x, v1.y});\n"
    "            a2 = df_add(a2, df2{v2.x, v2.y});\n"
    "        }\n"
    "        ms->rz[tid] = rz.hi + rz.lo;\n"
    "        if (tid < p.K) {\n"
    "            float rn = sqrt(fmax(r2.hi + r2.lo, 0.0f));\n"
    "            float an = sqrt(fmax(a2.hi + a2.lo, 0.0f));\n"
    "            my_rel = (an > 1e-30f) ? (rn / an) : rn;\n"
    "        }\n"
    "    }\n"
    "    float mx = simd_max(my_rel);\n"
    "    if (tid == 0u) {\n"
    "        ms->max_rel = mx;\n"
    "        bool fixed_it = (p.mask & 4u) != 0u;\n"
    "        if (!fixed_it && mx <= p.tol) {\n"
    "            ms->converged = 1u;\n"
    "        } else {\n"
    "            ms->iters_used = iter_idx + 1u;\n"
    "            st_max_it(st, iter_idx + 1u);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_pcg_alpha(device const float2 *part [[buffer(0)]],\n"
    "                             device PhModeState *ms [[buffer(1)]],\n"
    "                             device PhStat *st [[buffer(2)]],\n"
    "                             constant PhModeP &p [[buffer(3)]],\n"
    "                             constant uint &n_ap_tgs [[buffer(4)]],\n"
    "                             uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || ms->converged != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    if (tid < p.P) {\n"
    "        df2 pap = {0.0f, 0.0f};\n"
    "        for (uint t = 0u; t < n_ap_tgs; t++) {\n"
    "            float2 v = part[t * p.P + tid];\n"
    "            pap = df_add(pap, df2{v.x, v.y});\n"
    "        }\n"
    "        float den = pap.hi + pap.lo;\n"
    "        float rz = ms->rz[tid];\n"
    "        ms->alpha[tid] = (rz > 1e-30f && den > 1e-30f) ? (rz / den) : 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_pcg_upd(device float *W [[buffer(0)]],\n"
    "                           device float *R [[buffer(1)]],\n"
    "                           device float *Z [[buffer(2)]],\n"
    "                           device const float *P_v [[buffer(3)]],\n"
    "                           device const float *MP [[buffer(4)]],\n"
    "                           device const float *inv_md [[buffer(5)]],\n"
    "                           device float2 *part [[buffer(6)]],\n"
    "                           device const PhModeState *ms [[buffer(7)]],\n"
    "                           device PhStat *st [[buffer(8)]],\n"
    "                           constant PhModeP &p [[buffer(9)]],\n"
    "                           constant uint &need_rz [[buffer(10)]],\n"
    "                           uint tid [[thread_position_in_threadgroup]],\n"
    "                           uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || ms->converged != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny, P = p.P;\n"
    "    uint stride = p.n_tgs * 256u;\n"
    "    threadgroup df2 s_rz[256];\n"
    "    for (uint m = 0u; m < P; m++) {\n"
    "        float al = ms->alpha[m];\n"
    "        uint moff = m * nn;\n"
    "        df2 rz = {0.0f, 0.0f};\n"
    "        for (uint i = tgid * 256u + tid; i < nn; i += stride) {\n"
    "            float wv = fma(al, P_v[moff + i], W[moff + i]);\n"
    "            float rv = fma(-al, MP[moff + i], R[moff + i]);\n"
    "            W[moff + i] = wv; R[moff + i] = rv;\n"
    "            if (need_rz != 0u) {\n"
    "                float zv = inv_md[i] * rv;\n"
    "                Z[moff + i] = zv;\n"
    "                rz = df_add(rz, df_tp(rv, zv));\n"
    "            }\n"
    "        }\n"
    "        if (need_rz != 0u) {\n"
    "            s_rz[tid] = rz;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "                if (tid < s) s_rz[tid] = df_add(s_rz[tid], s_rz[tid + s]);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (tid == 0u) part[tgid * P + m] = float2(s_rz[0].hi, s_rz[0].lo);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_pcg_beta(device const float2 *part [[buffer(0)]],\n"
    "                            device PhModeState *ms [[buffer(1)]],\n"
    "                            device PhStat *st [[buffer(2)]],\n"
    "                            constant PhModeP &p [[buffer(3)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || ms->converged != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    if (tid < p.P) {\n"
    "        df2 rzn = {0.0f, 0.0f};\n"
    "        for (uint t = 0u; t < p.n_tgs; t++) {\n"
    "            float2 v = part[t * p.P + tid];\n"
    "            rzn = df_add(rzn, df2{v.x, v.y});\n"
    "        }\n"
    "        float nval = rzn.hi + rzn.lo;\n"
    "        float oval = ms->rz[tid];\n"
    "        ms->beta[tid] = (oval > 1e-30f) ? (nval / oval) : 0.0f;\n"
    "        ms->rz[tid] = nval;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_pcg_p(device float *P_v [[buffer(0)]],\n"
    "                         device const float *Z [[buffer(1)]],\n"
    "                         device const PhModeState *ms [[buffer(2)]],\n"
    "                         device PhStat *st [[buffer(3)]],\n"
    "                         constant PhModeP &p [[buffer(4)]],\n"
    "                         uint gid [[thread_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || ms->converged != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn) return;\n"
    "    for (uint m = 0u; m < p.P; m++) {\n"
    "        uint off = m * nn + gid;\n"
    "        P_v[off] = fma(ms->beta[m], P_v[off], Z[off]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Fused persistent Block-Jacobi-PCG: 1 threadgroup (256T) per mode m runs\n"
    "// all cg_iters in ONE single dispatch with 2-level simd_sum & zero Z traffic.\n"
    "kernel void k_mode_pcg_fused(device const float *n_in [[buffer(0)]],\n"
    "                             device const float *pml_d [[buffer(1)]],\n"
    "                             device const float *inv_md [[buffer(2)]],\n"
    "                             device float *W [[buffer(3)]],\n"
    "                             device float *R [[buffer(4)]],\n"
    "                             device float *Z [[buffer(5)]],\n"
    "                             device float *P_v [[buffer(6)]],\n"
    "                             device float *MP [[buffer(7)]],\n"
    "                             device const PhModeState *ms [[buffer(8)]],\n"
    "                             device PhStat *st [[buffer(9)]],\n"
    "                             constant PhModeP &p [[buffer(10)]],\n"
    "                             constant uint &cg_it [[buffer(11)]],\n"
    "                             uint tid [[thread_position_in_threadgroup]],\n"
    "                             uint m [[threadgroup_position_in_grid]]) {\n"
    "    (void)Z;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || ms->converged != 0u || m >= p.P) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint nx = p.nx, ny = p.ny, nn = nx * ny, moff = m * nn;\n"
    "    bool neu_x = (p.mask & 1u) != 0u, neu_y = (p.mask & 2u) != 0u;\n"
    "    bool fast_te = (p.pol == 0u && ny > 1u && !neu_x && !neu_y);\n"
    "    float sig = ms->sigma;\n"
    "    float sig_dir = sig + 2.0f * (p.inv_dx2 + p.inv_dy2);\n"
    "    uint sg = tid >> 5u, sl = tid & 31u;\n"
    "    threadgroup float s_sg[8];\n"
    "    threadgroup float s_sc[3]; // [0]=rz, [1]=alpha, [2]=beta\n"
    "    if (tid == 0u) s_sc[0] = ms->rz[m];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    for (uint cg = 0u; cg < cg_it; cg++) {\n"
    "        float pap = 0.0f;\n"
    "        if (fast_te) {\n"
    "            float ix2 = p.inv_dx2, iy2 = p.inv_dy2, k02 = p.k0_2;\n"
    "            for (uint id = tid; id < nn; id += 256u) {\n"
    "                uint iy = id / nx, ix = id - iy * nx;\n"
    "                float nc = n_in[id];\n"
    "                float xc = P_v[moff + id];\n"
    "                float acc = 0.0f;\n"
    "                if (ix > 0u) acc = fma(ix2, P_v[moff + id - 1u], acc);\n"
    "                if (ix + 1u < nx) acc = fma(ix2, P_v[moff + id + 1u], acc);\n"
    "                if (iy > 0u) acc = fma(iy2, P_v[moff + id - nx], acc);\n"
    "                if (iy + 1u < ny) acc = fma(iy2, P_v[moff + id + nx], acc);\n"
    "                float md = sig_dir + pml_d[id] - k02 * (nc * nc);\n"
    "                float mpv = fma(md, xc, -acc);\n"
    "                MP[moff + id] = mpv;\n"
    "                pap = fma(xc, mpv, pap);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint id = tid; id < nn; id += 256u) {\n"
    "                uint iy = id / nx, ix = id - iy * nx;\n"
    "                float nc = n_in[id], ec = nc * nc;\n"
    "                float xc = P_v[moff + id];\n"
    "                float diag = p.k0_2 * ec - pml_d[id];\n"
    "                float acc = 0.0f;\n"
    "                if (p.pol == 1u) {\n"
    "                    if (ix > 0u) { float nL = n_in[id - 1u]; float eL = 0.5f * ec + 0.5f * (nL * nL); acc = fma((nc * nL) * p.inv_dx2 / eL, P_v[moff + id - 1u], acc); diag -= (ec / eL) * p.inv_dx2; }\n"
    "                    else if (!neu_x) diag -= p.inv_dx2;\n"
    "                    if (ix + 1u < nx) { float nR = n_in[id + 1u]; float eR = 0.5f * ec + 0.5f * (nR * nR); acc = fma((nc * nR) * p.inv_dx2 / eR, P_v[moff + id + 1u], acc); diag -= (ec / eR) * p.inv_dx2; }\n"
    "                    else if (!neu_x) diag -= p.inv_dx2;\n"
    "                } else {\n"
    "                    if (ix > 0u) { acc = fma(p.inv_dx2, P_v[moff + id - 1u], acc); diag -= p.inv_dx2; } else if (!neu_x) diag -= p.inv_dx2;\n"
    "                    if (ix + 1u < nx) { acc = fma(p.inv_dx2, P_v[moff + id + 1u], acc); diag -= p.inv_dx2; } else if (!neu_x) diag -= p.inv_dx2;\n"
    "                }\n"
    "                if (ny > 1u) {\n"
    "                    if (p.pol == 2u) {\n"
    "                        if (iy > 0u) { float nD = n_in[id - nx]; float eD = 0.5f * ec + 0.5f * (nD * nD); acc = fma((nc * nD) * p.inv_dy2 / eD, P_v[moff + id - nx], acc); diag -= (ec / eD) * p.inv_dy2; }\n"
    "                        else if (!neu_y) diag -= p.inv_dy2;\n"
    "                        if (iy + 1u < ny) { float nU = n_in[id + nx]; float eU = 0.5f * ec + 0.5f * (nU * nU); acc = fma((nc * nU) * p.inv_dy2 / eU, P_v[moff + id + nx], acc); diag -= (ec / eU) * p.inv_dy2; }\n"
    "                        else if (!neu_y) diag -= p.inv_dy2;\n"
    "                    } else {\n"
    "                        if (iy > 0u) { acc = fma(p.inv_dy2, P_v[moff + id - nx], acc); diag -= p.inv_dy2; } else if (!neu_y) diag -= p.inv_dy2;\n"
    "                        if (iy + 1u < ny) { acc = fma(p.inv_dy2, P_v[moff + id + nx], acc); diag -= p.inv_dy2; } else if (!neu_y) diag -= p.inv_dy2;\n"
    "                    }\n"
    "                }\n"
    "                float mpv = sig * xc - fma(diag, xc, acc);\n"
    "                MP[moff + id] = mpv;\n"
    "                pap = fma(xc, mpv, pap);\n"
    "            }\n"
    "        }\n"
    "        float sp = simd_sum(pap);\n"
    "        if (sl == 0u) s_sg[sg] = sp;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float den = (s_sg[0] + s_sg[1]) + (s_sg[2] + s_sg[3]) +\n"
    "                        (s_sg[4] + s_sg[5]) + (s_sg[6] + s_sg[7]);\n"
    "            float rz = s_sc[0];\n"
    "            s_sc[1] = (rz > 1e-30f && den > 1e-30f) ? (rz / den) : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float al = s_sc[1];\n"
    "\n"
    "        bool need_rz = (cg + 1u < cg_it);\n"
    "        float rzn = 0.0f;\n"
    "        for (uint id = tid; id < nn; id += 256u) {\n"
    "            W[moff + id] = fma(al, P_v[moff + id], W[moff + id]);\n"
    "            float rv = fma(-al, MP[moff + id], R[moff + id]);\n"
    "            R[moff + id] = rv;\n"
    "            if (need_rz) {\n"
    "                float zv = inv_md[id] * rv;\n"
    "                rzn = fma(rv, zv, rzn);\n"
    "            }\n"
    "        }\n"
    "        if (need_rz) {\n"
    "            float sr = simd_sum(rzn);\n"
    "            if (sl == 0u) s_sg[sg] = sr;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                float nv = (s_sg[0] + s_sg[1]) + (s_sg[2] + s_sg[3]) +\n"
    "                           (s_sg[4] + s_sg[5]) + (s_sg[6] + s_sg[7]);\n"
    "                float ov = s_sc[0];\n"
    "                s_sc[2] = (ov > 1e-30f) ? (nv / ov) : 0.0f;\n"
    "                s_sc[0] = nv;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float bt = s_sc[2];\n"
    "            for (uint id = tid; id < nn; id += 256u) {\n"
    "                float zv = inv_md[id] * R[moff + id];\n"
    "                P_v[moff + id] = fma(bt, P_v[moff + id], zv);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_mode_finalize(device const float *n_in [[buffer(0)]],\n"
    "                            device const float *Q [[buffer(1)]],\n"
    "                            device const float *AQ [[buffer(2)]],\n"
    "                            device float *neff_out [[buffer(3)]],\n"
    "                            device float *modes_out [[buffer(4)]],\n"
    "                            device float *metrics_out [[buffer(5)]],\n"
    "                            device const PhModeState *ms [[buffer(6)]],\n"
    "                            device PhStat *st [[buffer(7)]],\n"
    "                            constant PhModeP &p [[buffer(8)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint m [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u || m >= p.K) return;\n"
    "    uint nn = p.nx * p.ny, moff = m * nn;\n"
    "    float nth = ms->n_thresh;\n"
    "    // Pass 1: find canonical sign (max |q|), beta2 = dot(q, aq)\n"
    "    float lmx = -1.0f;\n"
    "    uint lmi = 0u;\n"
    "    float lmv = 0.0f;\n"
    "    df2 b2 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s4 = {0.0f, 0.0f}, c2 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < nn; i += 256u) {\n"
    "        float qv = Q[moff + i], aqv = AQ[moff + i];\n"
    "        float av = fabs(qv);\n"
    "        if (av > lmx || (av == lmx && i < lmi)) { lmx = av; lmi = i; lmv = qv; }\n"
    "        b2 = df_add(b2, df_tp(qv, aqv));\n"
    "        float e2 = qv * qv;\n"
    "        s2 = df_add(s2, df_make(e2));\n"
    "        s4 = df_add(s4, df_tp(e2, e2));\n"
    "        if (n_in[i] >= nth) c2 = df_add(c2, df_make(e2));\n"
    "        a2 = df_add(a2, df_tp(aqv, aqv));\n"
    "    }\n"
    "    threadgroup float t_mx[256], t_mv[256];\n"
    "    threadgroup uint t_mi[256];\n"
    "    threadgroup df2 t_b2[256], t_s2[256], t_s4[256], t_c2[256], t_a2[256];\n"
    "    t_mx[tid] = lmx; t_mi[tid] = lmi; t_mv[tid] = lmv;\n"
    "    t_b2[tid] = b2; t_s2[tid] = s2; t_s4[tid] = s4; t_c2[tid] = c2; t_a2[tid] = a2;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) {\n"
    "            if (t_mx[tid + s] > t_mx[tid] || (t_mx[tid + s] == t_mx[tid] && t_mi[tid + s] < t_mi[tid])) {\n"
    "                t_mx[tid] = t_mx[tid + s]; t_mi[tid] = t_mi[tid + s]; t_mv[tid] = t_mv[tid + s];\n"
    "            }\n"
    "            t_b2[tid] = df_add(t_b2[tid], t_b2[tid + s]);\n"
    "            t_s2[tid] = df_add(t_s2[tid], t_s2[tid + s]);\n"
    "            t_s4[tid] = df_add(t_s4[tid], t_s4[tid + s]);\n"
    "            t_c2[tid] = df_add(t_c2[tid], t_c2[tid + s]);\n"
    "            t_a2[tid] = df_add(t_a2[tid], t_a2[tid + s]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float sgn = (t_mv[0] < 0.0f) ? -1.0f : 1.0f;\n"
    "    float beta2 = t_b2[0].hi + t_b2[0].lo;\n"
    "    df2 r2 = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < nn; i += 256u) {\n"
    "        float qv = sgn * Q[moff + i], aqv = sgn * AQ[moff + i];\n"
    "        modes_out[moff + i] = qv;\n"
    "        float rv = fma(-beta2, qv, aqv);\n"
    "        r2 = df_add(r2, df_tp(rv, rv));\n"
    "    }\n"
    "    t_b2[tid] = r2;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) t_b2[tid] = df_add(t_b2[tid], t_b2[tid + s]);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        float neff = (beta2 > 0.0f) ? (sqrt(beta2) / p.k0) : 0.0f;\n"
    "        if (!isfinite(neff)) st_set(st, ST_NONFIN);\n"
    "        neff_out[m] = neff;\n"
    "        float sum2 = t_s2[0].hi + t_s2[0].lo;\n"
    "        float sum4 = t_s4[0].hi + t_s4[0].lo;\n"
    "        float core2 = t_c2[0].hi + t_c2[0].lo;\n"
    "        float rn = sqrt(fmax(t_b2[0].hi + t_b2[0].lo, 0.0f));\n"
    "        float an = sqrt(fmax(t_a2[0].hi + t_a2[0].lo, 0.0f));\n"
    "        float rel = (an > 1e-30f) ? (rn / an) : rn;\n"
    "        if ((p.mask & 8u) != 0u) {\n"
    "            float gm = (sum2 > 0.0f) ? (core2 / sum2) : 0.0f;\n"
    "            float ae = (sum4 > 0.0f) ? ((p.dx * p.dy) * sum2 * sum2 / sum4) : 0.0f;\n"
    "            if (!isfinite(beta2) || !isfinite(gm) || !isfinite(ae) || !isfinite(rel)) st_set(st, ST_NONFIN);\n"
    "            metrics_out[m * 4u + 0u] = beta2;\n"
    "            metrics_out[m * 4u + 1u] = gm;\n"
    "            metrics_out[m * 4u + 2u] = ae;\n"
    "            metrics_out[m * 4u + 3u] = rel;\n"
    "        }\n"
    "        // Track max final residual in st->aux_bits\n"
    "        uint rbits = as_type<uint>(rel);\n"
    "        atomic_fetch_max_explicit(&st->aux_bits, rbits, memory_order_relaxed);\n"
    "        atomic_store_explicit(&st->aux_count, p.K, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ================= PILLAR 3: WIDE-ANGLE PADE(1,1) BPM =================\n"
    "kernel void k_bpm_val(device const float *psi_in [[buffer(0)]],\n"
    "                      device const float *n_in [[buffer(1)]],\n"
    "                      device PhStat *st [[buffer(2)]],\n"
    "                      constant PhBpmP &p [[buffer(3)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    bool z_inv = (p.mask & 1u) != 0u;\n"
    "    bool sh_n = (p.mask & 2u) != 0u;\n"
    "    uint n_slices = z_inv ? 1u : p.n_steps;\n"
    "    uint psi_n = span * p.nx * 2u;\n"
    "    uint n_cnt = (sh_n ? 1u : span) * n_slices * p.nx;\n"
    "    uint bits = 0u;\n"
    "    for (uint i = gid; i < psi_n; i += gsz) {\n"
    "        if (!isfinite(psi_in[p.b_start * p.nx * 2u + i])) bits |= ST_NONFIN;\n"
    "    }\n"
    "    uint n_base = sh_n ? 0u : (p.b_start * n_slices * p.nx);\n"
    "    for (uint i = gid; i < n_cnt; i += gsz) {\n"
    "        float nv = n_in[n_base + i];\n"
    "        if (!isfinite(nv)) bits |= ST_NONFIN;\n"
    "        else if (!valid_pos_sq(nv)) bits |= ST_RANGE;\n"
    "    }\n"
    "    if (bits != 0u) st_set(st, bits);\n"
    "}\n"
    "\n"
    "inline float bpm_pml_im(uint i, constant PhBpmP &p) {\n"
    "    if (p.bc != 2u || p.pml_cells == 0u || p.pml_sigma <= 0.0f) return 0.0f;\n"
    "    float u = 0.0f;\n"
    "    if (i < p.pml_cells) u = float(p.pml_cells - i) / float(p.pml_cells);\n"
    "    else if (i >= p.nx - p.pml_cells) u = float(i - (p.nx - p.pml_cells) + 1u) / float(p.pml_cells);\n"
    "    return p.k0_2 * p.pml_sigma * u * u;\n"
    "}\n"
    "\n"
    "// Persistent 1-simdgroup (32-thread) zero-barrier subdomain Thomas + 5-step PCR (32 <= nx <= 512)\n"
    "kernel void k_bpm_sg32(device const float *psi_in [[buffer(0)]],\n"
    "                       device const float *n_in [[buffer(1)]],\n"
    "                       device float *psi_out [[buffer(2)]],\n"
    "                       device float *power_out [[buffer(3)]],\n"
    "                       device float *waist_out [[buffer(4)]],\n"
    "                       device PhStat *st [[buffer(5)]],\n"
    "                       constant PhBpmP &p [[buffer(6)]],\n"
    "                       threadgroup float2 *smem [[threadgroup(0)]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    if (simd_broadcast(st_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "\n"
    "    uint nx = p.nx;\n"
    "    uint base_m = nx / 32u, rem_m = nx % 32u;\n"
    "    uint m = base_m + ((tid < rem_m) ? 1u : 0u);\n"
    "    uint i0 = tid * base_m + ((tid < rem_m) ? tid : rem_m);\n"
    "    bool z_inv = (p.mask & 1u) != 0u;\n"
    "    bool sh_n = (p.mask & 2u) != 0u;\n"
    "    bool has_pwr = (p.mask & 4u) != 0u;\n"
    "    bool has_wst = (p.mask & 8u) != 0u;\n"
    "    uint n_slices = z_inv ? 1u : p.n_steps;\n"
    "    uint n_bbase = sh_n ? 0u : (b * n_slices * nx);\n"
    "\n"
    "    threadgroup float2 *s_e = smem;\n"
    "    threadgroup float2 *s_f = smem + nx;\n"
    "    threadgroup float2 *s_ffwd = smem + 2u * nx;\n"
    "    float2 psi[16];\n"
    "    for (uint k = 0u; k < m; k++) {\n"
    "        uint idx = (b * nx + i0 + k) * 2u;\n"
    "        psi[k] = float2(psi_in[idx], psi_in[idx + 1u]);\n"
    "    }\n"
    "    float pml[16];\n"
    "    for (uint k = 0u; k < m; k++) pml[k] = bpm_pml_im(i0 + k, p);\n"
    "\n"
    "    float2 xi = float2(p.xi_re, p.xi_im);\n"
    "    float2 xic = float2(p.xi_re, -p.xi_im);\n"
    "    float2 off_l = xic * p.inv_dx2;\n"
    "    float2 off_r = xi * p.inv_dx2;\n"
    "\n"
    "    if (z_inv && p.bc != 1u) {\n"
    "        // Pre-factor Z-invariant tridiagonal LHS + 5-step PCR once (zero cdiv in step loop)\n"
    "        float2 drhs[16], inv_den[16];\n"
    "        for (uint k = 0u; k < m; k++) {\n"
    "            uint gi = i0 + k;\n"
    "            float nv = n_in[n_bbase + gi];\n"
    "            float2 pd = float2(p.k0_2 * (nv * nv - p.n_ref2) - 2.0f * p.inv_dx2, pml[k]);\n"
    "            drhs[k] = float2(1.0f, 0.0f) + cmul(xi, pd);\n"
    "            float2 bi = float2(1.0f, 0.0f) + cmul(xic, pd);\n"
    "            if (k == 0u) {\n"
    "                float2 idn = cdiv(float2(1.0f, 0.0f), bi);\n"
    "                inv_den[0] = idn;\n"
    "                s_e[gi] = (tid > 0u) ? cmul(off_l, idn) : float2(0.0f);\n"
    "                float2 f0 = (gi + 1u < nx) ? cmul(off_l, idn) : float2(0.0f);\n"
    "                s_f[gi] = f0; s_ffwd[gi] = f0;\n"
    "            } else {\n"
    "                float2 den = bi - cmul(off_l, s_f[gi - 1u]);\n"
    "                float2 idn = cdiv(float2(1.0f, 0.0f), den);\n"
    "                inv_den[k] = idn;\n"
    "                s_e[gi] = cmul(-cmul(off_l, s_e[gi - 1u]), idn);\n"
    "                float2 fk = (gi + 1u < nx) ? cmul(off_l, idn) : float2(0.0f);\n"
    "                s_f[gi] = fk; s_ffwd[gi] = fk;\n"
    "            }\n"
    "        }\n"
    "        for (int k = int(m) - 3; k >= 0; k--) {\n"
    "            uint gi = i0 + uint(k);\n"
    "            float2 fk = s_f[gi];\n"
    "            s_e[gi] = s_e[gi] - cmul(fk, s_e[gi + 1u]);\n"
    "            s_f[gi] = -cmul(fk, s_f[gi + 1u]);\n"
    "        }\n"
    "        float2 ex_e = (m >= 2u) ? s_e[i0] : float2(0.0f);\n"
    "        float2 ex_f = (m >= 2u) ? s_f[i0] : float2(-1.0f, 0.0f);\n"
    "        float2 ne = float2(simd_shuffle_down(ex_e.x, 1u), simd_shuffle_down(ex_e.y, 1u));\n"
    "        float2 nf = float2(simd_shuffle_down(ex_f.x, 1u), simd_shuffle_down(ex_f.y, 1u));\n"
    "        float2 el = s_e[i0 + m - 1u], fl = s_f[i0 + m - 1u];\n"
    "        float2 ra = (tid > 0u) ? el : float2(0.0f);\n"
    "        float2 rb = (tid < 31u) ? (float2(1.0f, 0.0f) - cmul(fl, ne)) : float2(1.0f, 0.0f);\n"
    "        float2 rc = (tid < 31u) ? (-cmul(fl, nf)) : float2(0.0f);\n"
    "        float2 inv_rb = cdiv(float2(1.0f, 0.0f), rb);\n"
    "        ra = cmul(ra, inv_rb); rc = cmul(rc, inv_rb);\n"
    "        float2 pcr_k1[5], pcr_k2[5], pcr_inb[5];\n"
    "        for (uint stp_i = 0u; stp_i < 5u; stp_i++) {\n"
    "            uint stp = 1u << stp_i;\n"
    "            float2 aL = float2(simd_shuffle_up(ra.x, stp), simd_shuffle_up(ra.y, stp));\n"
    "            float2 cL = float2(simd_shuffle_up(rc.x, stp), simd_shuffle_up(rc.y, stp));\n"
    "            float2 aR = float2(simd_shuffle_down(ra.x, stp), simd_shuffle_down(ra.y, stp));\n"
    "            float2 cR = float2(simd_shuffle_down(rc.x, stp), simd_shuffle_down(rc.y, stp));\n"
    "            float2 k1 = (tid >= stp) ? ra : float2(0.0f);\n"
    "            float2 k2 = (tid + stp < 32u) ? rc : float2(0.0f);\n"
    "            float2 nb = float2(1.0f, 0.0f) - cmul(k1, cL) - cmul(k2, aR);\n"
    "            float2 inb = cdiv(float2(1.0f, 0.0f), nb);\n"
    "            pcr_k1[stp_i] = k1; pcr_k2[stp_i] = k2; pcr_inb[stp_i] = inb;\n"
    "            ra = cmul(-cmul(k1, aL), inb);\n"
    "            rc = cmul(-cmul(k2, cR), inb);\n"
    "        }\n"
    "        for (uint s = 0u; s < p.n_steps; s++) {\n"
    "            float2 left_psi = float2(simd_shuffle_up(psi[m - 1u].x, 1u),\n"
    "                                     simd_shuffle_up(psi[m - 1u].y, 1u));\n"
    "            float2 right_psi = float2(simd_shuffle_down(psi[0].x, 1u),\n"
    "                                      simd_shuffle_down(psi[0].y, 1u));\n"
    "            if (tid == 0u) left_psi = float2(0.0f);\n"
    "            if (tid == 31u) right_psi = float2(0.0f);\n"
    "            float2 g[16];\n"
    "            for (uint k = 0u; k < m; k++) {\n"
    "                uint gi = i0 + k;\n"
    "                float2 r = cmul(drhs[k], psi[k]);\n"
    "                float2 pl = (k > 0u) ? psi[k - 1u] : left_psi;\n"
    "                float2 pr = (k + 1u < m) ? psi[k + 1u] : right_psi;\n"
    "                if (gi > 0u) r += cmul(off_r, pl);\n"
    "                if (gi + 1u < nx) r += cmul(off_r, pr);\n"
    "                g[k] = (k == 0u) ? cmul(r, inv_den[0])\n"
    "                                 : cmul(r - cmul(off_l, g[k - 1u]), inv_den[k]);\n"
    "            }\n"
    "            for (int k = int(m) - 3; k >= 0; k--) {\n"
    "                g[k] = g[k] - cmul(s_ffwd[i0 + uint(k)], g[k + 1]);\n"
    "            }\n"
    "            float2 ex_g = (m >= 2u) ? g[0] : float2(0.0f);\n"
    "            float2 ng = float2(simd_shuffle_down(ex_g.x, 1u), simd_shuffle_down(ex_g.y, 1u));\n"
    "            float2 rd = (tid < 31u) ? (g[m - 1u] - cmul(fl, ng)) : g[m - 1u];\n"
    "            rd = cmul(rd, inv_rb);\n"
    "            for (uint stp_i = 0u; stp_i < 5u; stp_i++) {\n"
    "                uint stp = 1u << stp_i;\n"
    "                float2 dL = float2(simd_shuffle_up(rd.x, stp), simd_shuffle_up(rd.y, stp));\n"
    "                float2 dR = float2(simd_shuffle_down(rd.x, stp), simd_shuffle_down(rd.y, stp));\n"
    "                rd = cmul(rd - cmul(pcr_k1[stp_i], dL) - cmul(pcr_k2[stp_i], dR), pcr_inb[stp_i]);\n"
    "            }\n"
    "            float2 Xt = rd;\n"
    "            float2 Xp = (tid > 0u) ? float2(simd_shuffle_up(Xt.x, 1u), simd_shuffle_up(Xt.y, 1u)) : float2(0.0f);\n"
    "            psi[m - 1u] = Xt;\n"
    "            for (uint k = 0u; k + 1u < m; k++) {\n"
    "                uint gi = i0 + k;\n"
    "                psi[k] = g[k] - cmul(s_e[gi], Xp) - cmul(s_f[gi], Xt);\n"
    "            }\n"
    "            if (has_pwr) {\n"
    "                float lp = 0.0f;\n"
    "                for (uint k = 0u; k < m; k++) lp += cabs2(psi[k]);\n"
    "                float tp = simd_sum(lp);\n"
    "                if (tid == 0u) power_out[b * p.n_steps + s] = tp * p.dx;\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "    for (uint s = 0u; s < p.n_steps; s++) {\n"
    "        uint n_soff = n_bbase + (z_inv ? 0u : (s * nx));\n"
    "        // Neighbor psi across simdgroup boundaries (zero barriers)\n"
    "        float2 left_psi = float2(simd_shuffle_up(psi[m - 1u].x, 1u),\n"
    "                                 simd_shuffle_up(psi[m - 1u].y, 1u));\n"
    "        float2 right_psi = float2(simd_shuffle_down(psi[0].x, 1u),\n"
    "                                  simd_shuffle_down(psi[0].y, 1u));\n"
    "        if (tid == 0u) left_psi = float2(0.0f);\n"
    "        if (tid == 31u) right_psi = float2(0.0f);\n"
    "\n"
    "        float2 bc_L = float2(0.0f), bc_R = float2(0.0f);\n"
    "        if (p.bc == 1u) {\n"
    "            if (tid == 0u) {\n"
    "                float2 p1 = (m > 1u) ? psi[1] : right_psi;\n"
    "                if (cabs2(p1) > 1e-36f) {\n"
    "                    float2 rat = cdiv(psi[0], p1);\n"
    "                    float ph = atan2(rat.y, rat.x);\n"
    "                    if (ph < 0.0f) ph = 0.0f; if (ph > PI_F) ph = PI_F;\n"
    "                    bc_L = float2(cos(ph), sin(ph)) * p.inv_dx2;\n"
    "                }\n"
    "            }\n"
    "            if (tid == 31u) {\n"
    "                float2 p2 = (m > 1u) ? psi[m - 2u] : left_psi;\n"
    "                if (cabs2(p2) > 1e-36f) {\n"
    "                    float2 rat = cdiv(psi[m - 1u], p2);\n"
    "                    float ph = atan2(rat.y, rat.x);\n"
    "                    if (ph < 0.0f) ph = 0.0f; if (ph > PI_F) ph = PI_F;\n"
    "                    bc_R = float2(cos(ph), sin(ph)) * p.inv_dx2;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "\n"
    "        // Local forward elimination on [i0, i0 + m)\n"
    "        float2 g[16];\n"
    "        for (uint k = 0u; k < m; k++) {\n"
    "            uint gi = i0 + k;\n"
    "            float nv = n_in[n_soff + gi];\n"
    "            float2 pd = float2(p.k0_2 * (nv * nv - p.n_ref2) - 2.0f * p.inv_dx2, pml[k]);\n"
    "            if (gi == 0u) pd += bc_L;\n"
    "            if (gi + 1u == nx) pd += bc_R;\n"
    "            float2 drhs = float2(1.0f, 0.0f) + cmul(xi, pd);\n"
    "            float2 r = cmul(drhs, psi[k]);\n"
    "            float2 pl = (k > 0u) ? psi[k - 1u] : left_psi;\n"
    "            float2 pr = (k + 1u < m) ? psi[k + 1u] : right_psi;\n"
    "            if (gi > 0u) r += cmul(off_r, pl);\n"
    "            if (gi + 1u < nx) r += cmul(off_r, pr);\n"
    "            float2 bi = float2(1.0f, 0.0f) + cmul(xic, pd);\n"
    "            if (k == 0u) {\n"
    "                s_e[gi] = (tid > 0u) ? cdiv(off_l, bi) : float2(0.0f);\n"
    "                s_f[gi] = (gi + 1u < nx) ? cdiv(off_l, bi) : float2(0.0f);\n"
    "                g[0] = cdiv(r, bi);\n"
    "            } else {\n"
    "                float2 den = bi - cmul(off_l, s_f[gi - 1u]);\n"
    "                s_e[gi] = cdiv(-cmul(off_l, s_e[gi - 1u]), den);\n"
    "                s_f[gi] = (gi + 1u < nx) ? cdiv(off_l, den) : float2(0.0f);\n"
    "                g[k] = cdiv(r - cmul(off_l, g[k - 1u]), den);\n"
    "            }\n"
    "        }\n"
    "        // Local backward elimination on k = m - 3 down to 0\n"
    "        for (int k = int(m) - 3; k >= 0; k--) {\n"
    "            uint gi = i0 + uint(k);\n"
    "            float2 fk = s_f[gi];\n"
    "            s_e[gi] = s_e[gi] - cmul(fk, s_e[gi + 1u]);\n"
    "            s_f[gi] = -cmul(fk, s_f[gi + 1u]);\n"
    "            g[k] = g[k] - cmul(fk, g[k + 1]);\n"
    "        }\n"
    "        // Couple row m-1 of thread t with row 0 of thread t+1\n"
    "        float2 ex_e = (m >= 2u) ? s_e[i0] : float2(0.0f);\n"
    "        float2 ex_f = (m >= 2u) ? s_f[i0] : float2(-1.0f, 0.0f);\n"
    "        float2 ex_g = (m >= 2u) ? g[0]    : float2(0.0f);\n"
    "        float2 ne = float2(simd_shuffle_down(ex_e.x, 1u), simd_shuffle_down(ex_e.y, 1u));\n"
    "        float2 nf = float2(simd_shuffle_down(ex_f.x, 1u), simd_shuffle_down(ex_f.y, 1u));\n"
    "        float2 ng = float2(simd_shuffle_down(ex_g.x, 1u), simd_shuffle_down(ex_g.y, 1u));\n"
    "        float2 el = s_e[i0 + m - 1u], fl = s_f[i0 + m - 1u], gl = g[m - 1u];\n"
    "        float2 ra = (tid > 0u) ? el : float2(0.0f);\n"
    "        float2 rb = (tid < 31u) ? (float2(1.0f, 0.0f) - cmul(fl, ne)) : float2(1.0f, 0.0f);\n"
    "        float2 rc = (tid < 31u) ? (-cmul(fl, nf)) : float2(0.0f);\n"
    "        float2 rd = (tid < 31u) ? (gl - cmul(fl, ng)) : gl;\n"
    "        ra = cdiv(ra, rb); rc = cdiv(rc, rb); rd = cdiv(rd, rb);\n"
    "\n"
    "        // 5-step simd_shuffle PCR (zero barriers)\n"
    "        for (uint stp = 1u; stp < 32u; stp <<= 1u) {\n"
    "            float2 aL = float2(simd_shuffle_up(ra.x, stp), simd_shuffle_up(ra.y, stp));\n"
    "            float2 cL = float2(simd_shuffle_up(rc.x, stp), simd_shuffle_up(rc.y, stp));\n"
    "            float2 dL = float2(simd_shuffle_up(rd.x, stp), simd_shuffle_up(rd.y, stp));\n"
    "            float2 aR = float2(simd_shuffle_down(ra.x, stp), simd_shuffle_down(ra.y, stp));\n"
    "            float2 cR = float2(simd_shuffle_down(rc.x, stp), simd_shuffle_down(rc.y, stp));\n"
    "            float2 dR = float2(simd_shuffle_down(rd.x, stp), simd_shuffle_down(rd.y, stp));\n"
    "            float2 k1 = (tid >= stp) ? ra : float2(0.0f);\n"
    "            float2 k2 = (tid + stp < 32u) ? rc : float2(0.0f);\n"
    "            float2 nb = float2(1.0f, 0.0f) - cmul(k1, cL) - cmul(k2, aR);\n"
    "            float2 na = -cmul(k1, aL);\n"
    "            float2 nc = -cmul(k2, cR);\n"
    "            float2 nd = rd - cmul(k1, dL) - cmul(k2, dR);\n"
    "            ra = cdiv(na, nb); rc = cdiv(nc, nb); rd = cdiv(nd, nb);\n"
    "        }\n"
    "        float2 Xt = rd;\n"
    "        float2 Xp = (tid > 0u) ? float2(simd_shuffle_up(Xt.x, 1u), simd_shuffle_up(Xt.y, 1u)) : float2(0.0f);\n"
    "        psi[m - 1u] = Xt;\n"
    "        for (uint k = 0u; k + 1u < m; k++) {\n"
    "            uint gi = i0 + k;\n"
    "            psi[k] = g[k] - cmul(s_e[gi], Xp) - cmul(s_f[gi], Xt);\n"
    "        }\n"
    "        if (has_pwr) {\n"
    "            float lp = 0.0f;\n"
    "            for (uint k = 0u; k < m; k++) lp += cabs2(psi[k]);\n"
    "            float tp = simd_sum(lp);\n"
    "            if (tid == 0u) {\n"
    "                float pw = tp * p.dx;\n"
    "                if (!isfinite(pw)) st_set(st, ST_NONFIN);\n"
    "                power_out[b * p.n_steps + s] = pw;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    }\n"
    "\n"
    "    float sum_i = 0.0f, sum_x = 0.0f, sum_x2 = 0.0f, pk_i = 0.0f;\n"
    "    float half_nx = 0.5f * float(nx - 1u);\n"
    "    bool bad = false;\n"
    "    for (uint k = 0u; k < m; k++) {\n"
    "        float2 v = psi[k];\n"
    "        if (!isfinite(v.x) || !isfinite(v.y)) { bad = true; break; }\n"
    "        uint idx = (b * nx + i0 + k) * 2u;\n"
    "        psi_out[idx] = v.x; psi_out[idx + 1u] = v.y;\n"
    "        float I = cabs2(v);\n"
    "        float xv = (float(i0 + k) - half_nx) * p.dx;\n"
    "        sum_i += I; sum_x += xv * I; sum_x2 += xv * xv * I;\n"
    "        if (I > pk_i) pk_i = I;\n"
    "    }\n"
    "    if (bad) st_set(st, ST_NONFIN);\n"
    "    if (has_wst) {\n"
    "        float ti = simd_sum(sum_i), tx = simd_sum(sum_x), tx2 = simd_sum(sum_x2), tpk = simd_max(pk_i);\n"
    "        if (tid == 0u) {\n"
    "            float cx = (ti > 1e-30f) ? (tx / ti) : 0.0f;\n"
    "            float var = (ti > 1e-30f) ? (tx2 / ti - cx * cx) : 0.0f;\n"
    "            float w0 = ti * p.dx, w2 = (var > 0.0f) ? sqrt(var) : 0.0f;\n"
    "            if (!isfinite(w0) || !isfinite(cx) || !isfinite(w2) || !isfinite(tpk)) st_set(st, ST_NONFIN);\n"
    "            waist_out[b * 4u + 0u] = w0;\n"
    "            waist_out[b * 4u + 1u] = cx;\n"
    "            waist_out[b * 4u + 2u] = w2;\n"
    "            waist_out[b * 4u + 3u] = tpk;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// General BPM Thomas solver (nx < 32 or 512 < nx <= 4096, 1 thread per batch in device scratch)\n"
    "kernel void k_bpm_gen(device const float *psi_in [[buffer(0)]],\n"
    "                      device const float *n_in [[buffer(1)]],\n"
    "                      device float *psi_out [[buffer(2)]],\n"
    "                      device float *power_out [[buffer(3)]],\n"
    "                      device float *waist_out [[buffer(4)]],\n"
    "                      device float2 *scratch [[buffer(5)]],\n"
    "                      device PhStat *st [[buffer(6)]],\n"
    "                      constant PhBpmP &p [[buffer(7)]],\n"
    "                      uint gid [[thread_position_in_grid]]) {\n"
    "    if (st_has_err(st)) return;\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    if (gid >= span) return;\n"
    "    uint b = p.b_start + gid, nx = p.nx;\n"
    "    bool z_inv = (p.mask & 1u) != 0u;\n"
    "    bool sh_n = (p.mask & 2u) != 0u;\n"
    "    bool has_pwr = (p.mask & 4u) != 0u;\n"
    "    bool has_wst = (p.mask & 8u) != 0u;\n"
    "    uint n_slices = z_inv ? 1u : p.n_steps;\n"
    "    uint n_bbase = sh_n ? 0u : (b * n_slices * nx);\n"
    "\n"
    "    device float2 *psi = scratch + gid * (3u * nx);\n"
    "    device float2 *rhs = psi + nx;\n"
    "    device float2 *cp  = rhs + nx;\n"
    "    for (uint i = 0u; i < nx; i++) {\n"
    "        uint idx = (b * nx + i) * 2u;\n"
    "        psi[i] = float2(psi_in[idx], psi_in[idx + 1u]);\n"
    "    }\n"
    "    float2 xi = float2(p.xi_re, p.xi_im);\n"
    "    float2 xic = float2(p.xi_re, -p.xi_im);\n"
    "    float2 off_l = xic * p.inv_dx2;\n"
    "    float2 off_r = xi * p.inv_dx2;\n"
    "    for (uint s = 0u; s < p.n_steps; s++) {\n"
    "        uint n_soff = n_bbase + (z_inv ? 0u : (s * nx));\n"
    "        float2 bc_L = float2(0.0f), bc_R = float2(0.0f);\n"
    "        if (p.bc == 1u) {\n"
    "            if (cabs2(psi[1]) > 1e-36f) {\n"
    "                float2 rat = cdiv(psi[0], psi[1]);\n"
    "                float ph = atan2(rat.y, rat.x);\n"
    "                if (ph < 0.0f) ph = 0.0f; if (ph > PI_F) ph = PI_F;\n"
    "                bc_L = float2(cos(ph), sin(ph)) * p.inv_dx2;\n"
    "            }\n"
    "            if (cabs2(psi[nx - 2u]) > 1e-36f) {\n"
    "                float2 rat = cdiv(psi[nx - 1u], psi[nx - 2u]);\n"
    "                float ph = atan2(rat.y, rat.x);\n"
    "                if (ph < 0.0f) ph = 0.0f; if (ph > PI_F) ph = PI_F;\n"
    "                bc_R = float2(cos(ph), sin(ph)) * p.inv_dx2;\n"
    "            }\n"
    "        }\n"
    "        for (uint i = 0u; i < nx; i++) {\n"
    "            float nv = n_in[n_soff + i];\n"
    "            float2 pd = float2(p.k0_2 * (nv * nv - p.n_ref2) - 2.0f * p.inv_dx2, bpm_pml_im(i, p));\n"
    "            if (i == 0u) pd += bc_L;\n"
    "            if (i + 1u == nx) pd += bc_R;\n"
    "            float2 r = cmul(float2(1.0f, 0.0f) + cmul(xi, pd), psi[i]);\n"
    "            if (i > 0u) r += cmul(off_r, psi[i - 1u]);\n"
    "            if (i + 1u < nx) r += cmul(off_r, psi[i + 1u]);\n"
    "            float2 bi = float2(1.0f, 0.0f) + cmul(xic, pd);\n"
    "            if (i == 0u) { cp[0] = cdiv(off_l, bi); rhs[0] = cdiv(r, bi); }\n"
    "            else {\n"
    "                float2 den = bi - cmul(off_l, cp[i - 1u]);\n"
    "                cp[i] = (i + 1u < nx) ? cdiv(off_l, den) : float2(0.0f);\n"
    "                rhs[i] = cdiv(r - cmul(off_l, rhs[i - 1u]), den);\n"
    "            }\n"
    "        }\n"
    "        psi[nx - 1u] = rhs[nx - 1u];\n"
    "        for (int i = int(nx) - 2; i >= 0; i--) psi[i] = rhs[i] - cmul(cp[i], psi[i + 1]);\n"
    "        if (has_pwr) {\n"
    "            float pwr = 0.0f;\n"
    "            for (uint i = 0u; i < nx; i++) pwr += cabs2(psi[i]);\n"
    "            float pw = pwr * p.dx;\n"
    "            if (!isfinite(pw)) st_set(st, ST_NONFIN);\n"
    "            power_out[b * p.n_steps + s] = pw;\n"
    "        }\n"
    "    }\n"
    "    float sum_i = 0.0f, sum_x = 0.0f, sum_x2 = 0.0f, pk_i = 0.0f;\n"
    "    float half_nx = 0.5f * float(nx - 1u);\n"
    "    for (uint i = 0u; i < nx; i++) {\n"
    "        float2 v = psi[i];\n"
    "        if (!isfinite(v.x) || !isfinite(v.y)) { st_set(st, ST_NONFIN); return; }\n"
    "        psi_out[(b * nx + i) * 2u] = v.x;\n"
    "        psi_out[(b * nx + i) * 2u + 1u] = v.y;\n"
    "        float I = cabs2(v), xv = (float(i) - half_nx) * p.dx;\n"
    "        sum_i += I; sum_x += xv * I; sum_x2 += xv * xv * I;\n"
    "        if (I > pk_i) pk_i = I;\n"
    "    }\n"
    "    if (has_wst) {\n"
    "        float cx = (sum_i > 1e-30f) ? (sum_x / sum_i) : 0.0f;\n"
    "        float var = (sum_i > 1e-30f) ? (sum_x2 / sum_i - cx * cx) : 0.0f;\n"
    "        float w0 = sum_i * p.dx, w2 = (var > 0.0f) ? sqrt(var) : 0.0f;\n"
    "        if (!isfinite(w0) || !isfinite(cx) || !isfinite(w2) || !isfinite(pk_i)) st_set(st, ST_NONFIN);\n"
    "        waist_out[b * 4u + 0u] = w0;\n"
    "        waist_out[b * 4u + 1u] = cx;\n"
    "        waist_out[b * 4u + 2u] = w2;\n"
    "        waist_out[b * 4u + 3u] = pk_i;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Part 3: BPM TG64, Pillar 4 (SSFM-GNLSE), Pillar 5 (PWE), Pillar 6 (PIC)
// ---------------------------------------------------------------------------

static const char *const k_ph_msl_part3 =
    "// Persistent 2-simdgroup (64-thread) subdomain Thomas + 6-step PCR (513 <= nx <= 1024)\n"
    "kernel void k_bpm_tg64(device const float *psi_in [[buffer(0)]],\n"
    "                       device const float *n_in [[buffer(1)]],\n"
    "                       device float *psi_out [[buffer(2)]],\n"
    "                       device float *power_out [[buffer(3)]],\n"
    "                       device float *waist_out [[buffer(4)]],\n"
    "                       device PhStat *st [[buffer(5)]],\n"
    "                       constant PhBpmP &p [[buffer(6)]],\n"
    "                       threadgroup float2 *smem [[threadgroup(0)]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "\n"
    "    uint nx = p.nx;\n"
    "    uint base_m = nx / 64u, rem_m = nx % 64u;\n"
    "    uint m = base_m + ((tid < rem_m) ? 1u : 0u);\n"
    "    uint i0 = tid * base_m + ((tid < rem_m) ? tid : rem_m);\n"
    "    bool z_inv = (p.mask & 1u) != 0u;\n"
    "    bool sh_n = (p.mask & 2u) != 0u;\n"
    "    bool has_pwr = (p.mask & 4u) != 0u;\n"
    "    bool has_wst = (p.mask & 8u) != 0u;\n"
    "    uint n_slices = z_inv ? 1u : p.n_steps;\n"
    "    uint n_bbase = sh_n ? 0u : (b * n_slices * nx);\n"
    "\n"
    "    threadgroup float2 *s_e = smem;\n"
    "    threadgroup float2 *s_f = smem + nx;\n"
    "    threadgroup float2 s_ra[64], s_rc[64], s_rd[64], s_bl[64], s_br[64];\n"
    "    float2 psi[16];\n"
    "    float pml[16];\n"
    "    for (uint k = 0u; k < m; k++) {\n"
    "        uint idx = (b * nx + i0 + k) * 2u;\n"
    "        psi[k] = float2(psi_in[idx], psi_in[idx + 1u]);\n"
    "        pml[k] = bpm_pml_im(i0 + k, p);\n"
    "    }\n"
    "    float2 xi = float2(p.xi_re, p.xi_im);\n"
    "    float2 xic = float2(p.xi_re, -p.xi_im);\n"
    "    float2 off_l = xic * p.inv_dx2;\n"
    "    float2 off_r = xi * p.inv_dx2;\n"
    "\n"
    "    for (uint s = 0u; s < p.n_steps; s++) {\n"
    "        uint n_soff = n_bbase + (z_inv ? 0u : (s * nx));\n"
    "        s_bl[tid] = psi[m - 1u];\n"
    "        s_br[tid] = psi[0];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float2 left_psi  = (tid > 0u)  ? s_bl[tid - 1u] : float2(0.0f);\n"
    "        float2 right_psi = (tid < 63u) ? s_br[tid + 1u] : float2(0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        float2 bc_L = float2(0.0f), bc_R = float2(0.0f);\n"
    "        if (p.bc == 1u) {\n"
    "            if (tid == 0u && cabs2(psi[1]) > 1e-36f) {\n"
    "                float2 rat = cdiv(psi[0], psi[1]);\n"
    "                float ph = atan2(rat.y, rat.x);\n"
    "                if (ph < 0.0f) ph = 0.0f; if (ph > PI_F) ph = PI_F;\n"
    "                bc_L = float2(cos(ph), sin(ph)) * p.inv_dx2;\n"
    "            }\n"
    "            if (tid == 63u && cabs2(psi[m - 2u]) > 1e-36f) {\n"
    "                float2 rat = cdiv(psi[m - 1u], psi[m - 2u]);\n"
    "                float ph = atan2(rat.y, rat.x);\n"
    "                if (ph < 0.0f) ph = 0.0f; if (ph > PI_F) ph = PI_F;\n"
    "                bc_R = float2(cos(ph), sin(ph)) * p.inv_dx2;\n"
    "            }\n"
    "        }\n"
    "        float2 g[16];\n"
    "        for (uint k = 0u; k < m; k++) {\n"
    "            uint gi = i0 + k;\n"
    "            float nv = n_in[n_soff + gi];\n"
    "            float2 pd = float2(p.k0_2 * (nv * nv - p.n_ref2) - 2.0f * p.inv_dx2, pml[k]);\n"
    "            if (gi == 0u) pd += bc_L;\n"
    "            if (gi + 1u == nx) pd += bc_R;\n"
    "            float2 r = cmul(float2(1.0f, 0.0f) + cmul(xi, pd), psi[k]);\n"
    "            float2 pl = (k > 0u) ? psi[k - 1u] : left_psi;\n"
    "            float2 pr = (k + 1u < m) ? psi[k + 1u] : right_psi;\n"
    "            if (gi > 0u) r += cmul(off_r, pl);\n"
    "            if (gi + 1u < nx) r += cmul(off_r, pr);\n"
    "            float2 bi = float2(1.0f, 0.0f) + cmul(xic, pd);\n"
    "            if (k == 0u) {\n"
    "                s_e[gi] = (tid > 0u) ? cdiv(off_l, bi) : float2(0.0f);\n"
    "                s_f[gi] = (gi + 1u < nx) ? cdiv(off_l, bi) : float2(0.0f);\n"
    "                g[0] = cdiv(r, bi);\n"
    "            } else {\n"
    "                float2 den = bi - cmul(off_l, s_f[gi - 1u]);\n"
    "                s_e[gi] = cdiv(-cmul(off_l, s_e[gi - 1u]), den);\n"
    "                s_f[gi] = (gi + 1u < nx) ? cdiv(off_l, den) : float2(0.0f);\n"
    "                g[k] = cdiv(r - cmul(off_l, g[k - 1u]), den);\n"
    "            }\n"
    "        }\n"
    "        for (int k = int(m) - 3; k >= 0; k--) {\n"
    "            uint gi = i0 + uint(k);\n"
    "            float2 fk = s_f[gi];\n"
    "            s_e[gi] = s_e[gi] - cmul(fk, s_e[gi + 1u]);\n"
    "            s_f[gi] = -cmul(fk, s_f[gi + 1u]);\n"
    "            g[k] = g[k] - cmul(fk, g[k + 1]);\n"
    "        }\n"
    "        s_ra[tid] = s_e[i0]; s_rc[tid] = s_f[i0]; s_rd[tid] = g[0];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float2 ne = (tid < 63u) ? s_ra[tid + 1u] : float2(0.0f);\n"
    "        float2 nf = (tid < 63u) ? s_rc[tid + 1u] : float2(0.0f);\n"
    "        float2 ng = (tid < 63u) ? s_rd[tid + 1u] : float2(0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float2 el = s_e[i0 + m - 1u], fl = s_f[i0 + m - 1u], gl = g[m - 1u];\n"
    "        float2 ra = (tid > 0u) ? el : float2(0.0f);\n"
    "        float2 rb = (tid < 63u) ? (float2(1.0f, 0.0f) - cmul(fl, ne)) : float2(1.0f, 0.0f);\n"
    "        float2 rc = (tid < 63u) ? (-cmul(fl, nf)) : float2(0.0f);\n"
    "        float2 rd = (tid < 63u) ? (gl - cmul(fl, ng)) : gl;\n"
    "        s_ra[tid] = cdiv(ra, rb); s_rc[tid] = cdiv(rc, rb); s_rd[tid] = cdiv(rd, rb);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        // 6-step PCR with staged register loads before barrier (zero WAR races)\n"
    "        for (uint stp = 1u; stp < 64u; stp <<= 1u) {\n"
    "            float2 cur_a = s_ra[tid], cur_c = s_rc[tid], cur_d = s_rd[tid];\n"
    "            float2 aL = (tid >= stp) ? s_ra[tid - stp] : float2(0.0f);\n"
    "            float2 cL = (tid >= stp) ? s_rc[tid - stp] : float2(0.0f);\n"
    "            float2 dL = (tid >= stp) ? s_rd[tid - stp] : float2(0.0f);\n"
    "            float2 aR = (tid + stp < 64u) ? s_ra[tid + stp] : float2(0.0f);\n"
    "            float2 cR = (tid + stp < 64u) ? s_rc[tid + stp] : float2(0.0f);\n"
    "            float2 dR = (tid + stp < 64u) ? s_rd[tid + stp] : float2(0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float2 k1 = (tid >= stp) ? cur_a : float2(0.0f);\n"
    "            float2 k2 = (tid + stp < 64u) ? cur_c : float2(0.0f);\n"
    "            float2 nb = float2(1.0f, 0.0f) - cmul(k1, cL) - cmul(k2, aR);\n"
    "            s_ra[tid] = cdiv(-cmul(k1, aL), nb);\n"
    "            s_rc[tid] = cdiv(-cmul(k2, cR), nb);\n"
    "            s_rd[tid] = cdiv(cur_d - cmul(k1, dL) - cmul(k2, dR), nb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        float2 Xt = s_rd[tid];\n"
    "        float2 Xp = (tid > 0u) ? s_rd[tid - 1u] : float2(0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        psi[m - 1u] = Xt;\n"
    "        for (uint k = 0u; k + 1u < m; k++) {\n"
    "            uint gi = i0 + k;\n"
    "            psi[k] = g[k] - cmul(s_e[gi], Xp) - cmul(s_f[gi], Xt);\n"
    "        }\n"
    "        if (has_pwr) {\n"
    "            float lp = 0.0f;\n"
    "            for (uint k = 0u; k < m; k++) lp += cabs2(psi[k]);\n"
    "            s_bl[tid].x = lp;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint stp = 32u; stp > 0u; stp >>= 1u) {\n"
    "                if (tid < stp) s_bl[tid].x += s_bl[tid + stp].x;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (tid == 0u) {\n"
    "                float pw = s_bl[0].x * p.dx;\n"
    "                if (!isfinite(pw)) st_set(st, ST_NONFIN);\n"
    "                power_out[b * p.n_steps + s] = pw;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    float sum_i = 0.0f, sum_x = 0.0f, sum_x2 = 0.0f, pk_i = 0.0f;\n"
    "    float half_nx = 0.5f * float(nx - 1u);\n"
    "    bool bad = false;\n"
    "    for (uint k = 0u; k < m; k++) {\n"
    "        float2 v = psi[k];\n"
    "        if (!isfinite(v.x) || !isfinite(v.y)) { bad = true; break; }\n"
    "        uint idx = (b * nx + i0 + k) * 2u;\n"
    "        psi_out[idx] = v.x; psi_out[idx + 1u] = v.y;\n"
    "        float I = cabs2(v), xv = (float(i0 + k) - half_nx) * p.dx;\n"
    "        sum_i += I; sum_x += xv * I; sum_x2 += xv * xv * I;\n"
    "        if (I > pk_i) pk_i = I;\n"
    "    }\n"
    "    if (bad) st_set(st, ST_NONFIN);\n"
    "    if (has_wst) {\n"
    "        s_bl[tid] = float2(sum_i, sum_x); s_br[tid] = float2(sum_x2, pk_i);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint stp = 32u; stp > 0u; stp >>= 1u) {\n"
    "            if (tid < stp) {\n"
    "                s_bl[tid] += s_bl[tid + stp];\n"
    "                s_br[tid].x += s_br[tid + stp].x;\n"
    "                if (s_br[tid + stp].y > s_br[tid].y) s_br[tid].y = s_br[tid + stp].y;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0u) {\n"
    "            float ti = s_bl[0].x, tx = s_bl[0].y, tx2 = s_br[0].x;\n"
    "            float cx = (ti > 1e-30f) ? (tx / ti) : 0.0f;\n"
    "            float var = (ti > 1e-30f) ? (tx2 / ti - cx * cx) : 0.0f;\n"
    "            float w0 = ti * p.dx, w2 = (var > 0.0f) ? sqrt(var) : 0.0f, w3 = s_br[0].y;\n"
    "            if (!isfinite(w0) || !isfinite(cx) || !isfinite(w2) || !isfinite(w3)) st_set(st, ST_NONFIN);\n"
    "            waist_out[b * 4u + 0u] = w0;\n"
    "            waist_out[b * 4u + 1u] = cx;\n"
    "            waist_out[b * 4u + 2u] = w2;\n"
    "            waist_out[b * 4u + 3u] = w3;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ================= PILLAR 4: SSFM-GNLSE FIBER OPTICS =================\n"
    "kernel void k_nlse_val(device const float *field_in [[buffer(0)]],\n"
    "                       device const float *fiber_in [[buffer(1)]],\n"
    "                       device PhStat *st [[buffer(2)]],\n"
    "                       constant PhNlseP &p [[buffer(3)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    bool sh_f = (p.mask & 1u) != 0u;\n"
    "    uint fn = span * p.N * 2u;\n"
    "    uint bits = 0u;\n"
    "    for (uint i = gid; i < fn; i += gsz) {\n"
    "        if (!isfinite(field_in[p.b_start * p.N * 2u + i])) bits |= ST_NONFIN;\n"
    "    }\n"
    "    uint fb_cnt = sh_f ? 1u : span;\n"
    "    uint fb_base = sh_f ? 0u : p.b_start;\n"
    "    for (uint i = gid; i < fb_cnt; i += gsz) {\n"
    "        uint off = (fb_base + i) * 6u;\n"
    "        float b2 = fiber_in[off + 0u], b3 = fiber_in[off + 1u];\n"
    "        float al = fiber_in[off + 2u], gm = fiber_in[off + 3u];\n"
    "        float fr = fiber_in[off + 4u], ts = fiber_in[off + 5u];\n"
    "        if (!isfinite(b2) || !isfinite(b3) || !isfinite(al) ||\n"
    "            !isfinite(gm) || !isfinite(fr) || !isfinite(ts)) {\n"
    "            bits |= ST_NONFIN;\n"
    "        } else if (al < 0.0f || fr < 0.0f || fr > 1.0f || ts < 0.0f) {\n"
    "            bits |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (bits != 0u) st_set(st, bits);\n"
    "}\n"
    "\n"
    "// Precomputed-twiddle Radix-4 (+1 Radix-2 when log2_n odd) in-place TG-SRAM FFT\n"
    "inline void tg_fft_c32(threadgroup float2 *a, threadgroup const float2 *tw,\n"
    "                       uint N, uint log2_n, float dir, uint tid, uint tg_sz) {\n"
    "    for (uint i = tid; i < N; i += tg_sz) {\n"
    "        uint rev = reverse_bits(i) >> (32u - log2_n);\n"
    "        if (i < rev) {\n"
    "            float2 t = a[i]; a[i] = a[rev]; a[rev] = t;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint s = 0u;\n"
    "    if ((log2_n & 1u) != 0u) {\n"
    "        uint half_n = N >> 1u;\n"
    "        for (uint bf = tid; bf < half_n; bf += tg_sz) {\n"
    "            uint i0 = bf << 1u;\n"
    "            float2 u = a[i0], v = a[i0 + 1u];\n"
    "            a[i0] = u + v; a[i0 + 1u] = u - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        s = 1u;\n"
    "    }\n"
    "    uint q_n = N >> 2u;\n"
    "    bool inv = (dir > 0.0f);\n"
    "    for (; s + 1u < log2_n; s += 2u) {\n"
    "        uint m = 1u << s;\n"
    "        uint len4 = m << 2u;\n"
    "        uint sh2 = log2_n - 1u - s;\n"
    "        uint sh1 = log2_n - 2u - s;\n"
    "        for (uint bf = tid; bf < q_n; bf += tg_sz) {\n"
    "            uint blk = bf >> s;\n"
    "            uint j = bf & (m - 1u);\n"
    "            uint i0 = blk * len4 + j;\n"
    "            uint i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;\n"
    "            float2 w2 = tw[j << sh2];\n"
    "            float2 w1 = tw[j << sh1];\n"
    "            if (inv) { w2.y = -w2.y; w1.y = -w1.y; }\n"
    "            float2 w3 = inv ? float2(-w1.y, w1.x) : float2(w1.y, -w1.x);\n"
    "            float2 x0 = a[i0], x1 = cmul(a[i1], w2);\n"
    "            float2 x2 = a[i2], x3 = cmul(a[i3], w2);\n"
    "            float2 t0 = x0 + x1, t1 = x0 - x1;\n"
    "            float2 t2 = cmul(x2 + x3, w1);\n"
    "            float2 t3 = cmul(x2 - x3, w3);\n"
    "            a[i0] = t0 + t2;\n"
    "            a[i2] = t0 - t2;\n"
    "            a[i1] = t1 + t3;\n"
    "            a[i3] = t1 - t3;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (inv) {\n"
    "        float inv_n = 1.0f / float(N);\n"
    "        for (uint i = tid; i < N; i += tg_sz) a[i] *= inv_n;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Persistent TG-SRAM SSFM-GNLSE (N <= 1024, tau_shock == 0)\n"
    "kernel void k_nlse_tg(device const float *field_in [[buffer(0)]],\n"
    "                      device const float *fiber_in [[buffer(1)]],\n"
    "                      device const float *raman_H [[buffer(2)]],\n"
    "                      device float *field_out [[buffer(3)]],\n"
    "                      device float *spec_out [[buffer(4)]],\n"
    "                      device float *metrics_out [[buffer(5)]],\n"
    "                      device PhStat *st [[buffer(6)]],\n"
    "                      constant PhNlseP &p [[buffer(7)]],\n"
    "                      threadgroup float2 *smem [[threadgroup(0)]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint tg_sz [[threads_per_threadgroup]],\n"
    "                      uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "\n"
    "    uint N = p.N;\n"
    "    bool sh_f = (p.mask & 1u) != 0u;\n"
    "    bool has_spec = (p.mask & 2u) != 0u;\n"
    "    bool has_met = (p.mask & 4u) != 0u;\n"
    "    bool has_ram = (p.mask & 8u) != 0u;\n"
    "    uint foff = sh_f ? 0u : (b * 6u);\n"
    "    float beta2 = fiber_in[foff + 0u], beta3 = fiber_in[foff + 1u];\n"
    "    float alpha = fiber_in[foff + 2u], gamma = fiber_in[foff + 3u];\n"
    "    float f_r   = fiber_in[foff + 4u];\n"
    "\n"
    "    uint half_n = N >> 1u;\n"
    "    threadgroup float2 *s_A  = smem;\n"
    "    threadgroup float2 *s_Dh = smem + N;\n"
    "    threadgroup float2 *s_tw = smem + 2u * N;\n"
    "    threadgroup float2 *s_tm = has_ram ? (smem + 2u * N + half_n) : s_Dh;\n"
    "\n"
    "    float att_h = (0.25f * alpha * p.dz > 80.0f) ? 0.0f : exp(-0.25f * alpha * p.dz);\n"
    "    float tw_step = -TWO_PI_HI / float(N);\n"
    "    for (uint i = tid; i < half_n; i += tg_sz) {\n"
    "        float ang = tw_step * float(i);\n"
    "        s_tw[i] = float2(cos(ang), sin(ang));\n"
    "    }\n"
    "    for (uint i = tid; i < N; i += tg_sz) {\n"
    "        uint fi = (b * N + i) * 2u;\n"
    "        s_A[i] = float2(field_in[fi], field_in[fi + 1u]);\n"
    "        int sk = (i < half_n) ? int(i) : (int(i) - int(N));\n"
    "        float w = float(sk) * p.dw;\n"
    "        float w2 = w * w;\n"
    "        df2 ph = {0.0f, 0.0f};\n"
    "        if (beta2 != 0.0f) ph = df_add(ph, df_mul(df_tp(0.5f * beta2, w2), df_make(0.5f * p.dz)));\n"
    "        if (beta3 != 0.0f) ph = df_sub(ph, df_mul(df_mul(df_tp(beta3 / 6.0f, w2), df_make(w)), df_make(0.5f * p.dz)));\n"
    "        float phr = df_mod_2pi(ph);\n"
    "        s_Dh[i] = float2(att_h * cos(phr), att_h * sin(phr));\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Initial half-step linear\n"
    "    tg_fft_c32(s_A, s_tw, N, p.log2_n, -1.0f, tid, tg_sz);\n"
    "    for (uint i = tid; i < N; i += tg_sz) s_A[i] = cmul(s_A[i], s_Dh[i]);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_c32(s_A, s_tw, N, p.log2_n, +1.0f, tid, tg_sz);\n"
    "\n"
    "    for (uint s = 0u; s < p.n_steps; s++) {\n"
    "        if (gamma != 0.0f) {\n"
    "            if (f_r > 0.0f) {\n"
    "                for (uint i = tid; i < N; i += tg_sz) s_tm[i] = float2(cabs2(s_A[i]), 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                tg_fft_c32(s_tm, s_tw, N, p.log2_n, -1.0f, tid, tg_sz);\n"
    "                for (uint i = tid; i < N; i += tg_sz) {\n"
    "                    float2 rh = float2(raman_H[i * 2u], raman_H[i * 2u + 1u]);\n"
    "                    s_tm[i] = cmul(s_tm[i], rh);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                tg_fft_c32(s_tm, s_tw, N, p.log2_n, +1.0f, tid, tg_sz);\n"
    "                for (uint i = tid; i < N; i += tg_sz) {\n"
    "                    float ieff = fma(1.0f - f_r, cabs2(s_A[i]), f_r * s_tm[i].x);\n"
    "                    float ph = gamma * ieff * p.dz;\n"
    "                    s_A[i] = cmul(s_A[i], float2(cos(ph), sin(ph)));\n"
    "                }\n"
    "            } else {\n"
    "                for (uint i = tid; i < N; i += tg_sz) {\n"
    "                    float ph = gamma * cabs2(s_A[i]) * p.dz;\n"
    "                    s_A[i] = cmul(s_A[i], float2(cos(ph), sin(ph)));\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        tg_fft_c32(s_A, s_tw, N, p.log2_n, -1.0f, tid, tg_sz);\n"
    "        bool last = (s + 1u == p.n_steps);\n"
    "        for (uint i = tid; i < N; i += tg_sz) {\n"
    "            float2 dh = s_Dh[i];\n"
    "            float2 du = last ? dh : cmul(dh, dh);\n"
    "            float2 av = cmul(s_A[i], du);\n"
    "            s_A[i] = av;\n"
    "            if (last && has_spec) {\n"
    "                uint si = (b * N + i) * 2u;\n"
    "                spec_out[si] = av.x; spec_out[si + 1u] = av.y;\n"
    "            }\n"
    "            if (last && has_met) s_Dh[i] = av;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        tg_fft_c32(s_A, s_tw, N, p.log2_n, +1.0f, tid, tg_sz);\n"
    "    }\n"
    "\n"
    "    bool bad = false;\n"
    "    float sp = 0.0f, st1 = 0.0f, st2 = 0.0f, pkp = 0.0f;\n"
    "    float swp = 0.0f, sw1 = 0.0f, sw2 = 0.0f;\n"
    "    float half_nf = 0.5f * float(N);\n"
    "    for (uint i = tid; i < N; i += tg_sz) {\n"
    "        float2 av = s_A[i];\n"
    "        if (!isfinite(av.x) || !isfinite(av.y)) { bad = true; break; }\n"
    "        uint fi = (b * N + i) * 2u;\n"
    "        field_out[fi] = av.x; field_out[fi + 1u] = av.y;\n"
    "        if (has_met) {\n"
    "            float P = cabs2(av), tv = (float(i) - half_nf) * p.dt;\n"
    "            sp += P; st1 += tv * P; st2 += tv * tv * P;\n"
    "            if (P > pkp) pkp = P;\n"
    "            float S = cabs2(s_Dh[i]);\n"
    "            int sk = (i < half_n) ? int(i) : (int(i) - int(N));\n"
    "            float w = float(sk) * p.dw;\n"
    "            swp += S; sw1 += w * S; sw2 += w * w * S;\n"
    "        }\n"
    "    }\n"
    "    if (bad) st_set(st, ST_NONFIN);\n"
    "    if (has_met) {\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup float *rb = (threadgroup float *)smem;\n"
    "        rb[tid * 8u + 0u] = sp;  rb[tid * 8u + 1u] = st1;\n"
    "        rb[tid * 8u + 2u] = st2; rb[tid * 8u + 3u] = pkp;\n"
    "        rb[tid * 8u + 4u] = swp; rb[tid * 8u + 5u] = sw1;\n"
    "        rb[tid * 8u + 6u] = sw2; rb[tid * 8u + 7u] = 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint stp = tg_sz >> 1u; stp > 0u; stp >>= 1u) {\n"
    "            if (tid < stp) {\n"
    "                uint a = tid * 8u, b2 = (tid + stp) * 8u;\n"
    "                rb[a + 0u] += rb[b2 + 0u]; rb[a + 1u] += rb[b2 + 1u];\n"
    "                rb[a + 2u] += rb[b2 + 2u];\n"
    "                if (rb[b2 + 3u] > rb[a + 3u]) rb[a + 3u] = rb[b2 + 3u];\n"
    "                rb[a + 4u] += rb[b2 + 4u]; rb[a + 5u] += rb[b2 + 5u];\n"
    "                rb[a + 6u] += rb[b2 + 6u];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0u) {\n"
    "            float tbar = (rb[0] > 1e-30f) ? (rb[1] / rb[0]) : 0.0f;\n"
    "            float tvar = (rb[0] > 1e-30f) ? (rb[2] / rb[0] - tbar * tbar) : 0.0f;\n"
    "            float wbar = (rb[4] > 1e-30f) ? (rb[5] / rb[4]) : 0.0f;\n"
    "            float wvar = (rb[4] > 1e-30f) ? (rb[6] / rb[4] - wbar * wbar) : 0.0f;\n"
    "            float m0 = rb[0] * p.dt, m1 = (tvar > 0.0f) ? sqrt(tvar) : 0.0f;\n"
    "            float m2 = (wvar > 0.0f) ? sqrt(wvar) : 0.0f, m3 = rb[3];\n"
    "            if (!isfinite(m0) || !isfinite(m1) || !isfinite(m2) || !isfinite(m3)) st_set(st, ST_NONFIN);\n"
    "            metrics_out[b * 4u + 0u] = m0;\n"
    "            metrics_out[b * 4u + 1u] = m1;\n"
    "            metrics_out[b * 4u + 2u] = m2;\n"
    "            metrics_out[b * 4u + 3u] = m3;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void dev_fft_c32(device float2 *a, uint N, uint log2_n, float dir,\n"
    "                        uint tid, uint tg_sz) {\n"
    "    for (uint i = tid; i < N; i += tg_sz) {\n"
    "        uint rev = reverse_bits(i) >> (32u - log2_n);\n"
    "        if (i < rev) { float2 t = a[i]; a[i] = a[rev]; a[rev] = t; }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    uint half_n = N >> 1u;\n"
    "    for (uint s = 0u; s < log2_n; s++) {\n"
    "        uint half_l = 1u << s, len = half_l << 1u;\n"
    "        float ang_step = dir * (TWO_PI_HI / float(len));\n"
    "        for (uint bf = tid; bf < half_n; bf += tg_sz) {\n"
    "            uint blk = bf >> s, j = bf & (half_l - 1u);\n"
    "            uint i0 = blk * len + j, i1 = i0 + half_l;\n"
    "            float ang = ang_step * float(j);\n"
    "            float2 tv = cmul(a[i1], float2(cos(ang), sin(ang)));\n"
    "            float2 u = a[i0];\n"
    "            a[i0] = u + tv; a[i1] = u - tv;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (dir > 0.0f) {\n"
    "        float inv_n = 1.0f / float(N);\n"
    "        for (uint i = tid; i < N; i += tg_sz) a[i] *= inv_n;\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void dev_nlse_rhs(device const float2 *A, device float2 *rhs, device float2 *tmp,\n"
    "                         device const float *raman_H, uint N, uint log2_n, float dw,\n"
    "                         float gamma, float f_r, float tau_sh, uint tid, uint tg_sz) {\n"
    "    if (gamma == 0.0f) {\n"
    "        for (uint i = tid; i < N; i += tg_sz) rhs[i] = float2(0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        return;\n"
    "    }\n"
    "    if (f_r > 0.0f) {\n"
    "        for (uint i = tid; i < N; i += tg_sz) tmp[i] = float2(cabs2(A[i]), 0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        dev_fft_c32(tmp, N, log2_n, -1.0f, tid, tg_sz);\n"
    "        for (uint i = tid; i < N; i += tg_sz) tmp[i] = cmul(tmp[i], float2(raman_H[i * 2u], raman_H[i * 2u + 1u]));\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        dev_fft_c32(tmp, N, log2_n, +1.0f, tid, tg_sz);\n"
    "        for (uint i = tid; i < N; i += tg_sz) {\n"
    "            float ieff = fma(1.0f - f_r, cabs2(A[i]), f_r * tmp[i].x);\n"
    "            rhs[i] = A[i] * ieff;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = tid; i < N; i += tg_sz) rhs[i] = A[i] * cabs2(A[i]);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    if (tau_sh > 0.0f) {\n"
    "        for (uint i = tid; i < N; i += tg_sz) tmp[i] = rhs[i];\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        dev_fft_c32(tmp, N, log2_n, -1.0f, tid, tg_sz);\n"
    "        uint half_n = N >> 1u;\n"
    "        for (uint i = tid; i < N; i += tg_sz) {\n"
    "            int sk = (i < half_n) ? int(i) : (int(i) - int(N));\n"
    "            tmp[i] *= (1.0f - tau_sh * (float(sk) * dw));\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        dev_fft_c32(tmp, N, log2_n, +1.0f, tid, tg_sz);\n"
    "        for (uint i = tid; i < N; i += tg_sz) rhs[i] = float2(-gamma * tmp[i].y, gamma * tmp[i].x);\n"
    "    } else {\n"
    "        for (uint i = tid; i < N; i += tg_sz) rhs[i] = float2(-gamma * rhs[i].y, gamma * rhs[i].x);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "// General SSFM-GNLSE supporting N up to 4096 and RK4 self-steepening\n"
    "kernel void k_nlse_gen(device const float *field_in [[buffer(0)]],\n"
    "                       device const float *fiber_in [[buffer(1)]],\n"
    "                       device const float *raman_H [[buffer(2)]],\n"
    "                       device float *field_out [[buffer(3)]],\n"
    "                       device float *spec_out [[buffer(4)]],\n"
    "                       device float *metrics_out [[buffer(5)]],\n"
    "                       device float2 *scratch [[buffer(6)]],\n"
    "                       device PhStat *st [[buffer(7)]],\n"
    "                       constant PhNlseP &p [[buffer(8)]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint tg_sz [[threads_per_threadgroup]],\n"
    "                       uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "\n"
    "    uint N = p.N;\n"
    "    bool sh_f = (p.mask & 1u) != 0u;\n"
    "    bool has_spec = (p.mask & 2u) != 0u;\n"
    "    bool has_met = (p.mask & 4u) != 0u;\n"
    "    uint foff = sh_f ? 0u : (b * 6u);\n"
    "    float beta2 = fiber_in[foff + 0u], beta3 = fiber_in[foff + 1u];\n"
    "    float alpha = fiber_in[foff + 2u], gamma = fiber_in[foff + 3u];\n"
    "    float f_r   = fiber_in[foff + 4u], tau_sh = fiber_in[foff + 5u];\n"
    "\n"
    "    device float2 *dA  = scratch + tgid * (8u * N);\n"
    "    device float2 *dDh = dA  + N;\n"
    "    device float2 *dtm = dDh + N;\n"
    "    device float2 *dk1 = dtm + N;\n"
    "    device float2 *dk2 = dk1 + N;\n"
    "    device float2 *dk3 = dk2 + N;\n"
    "    device float2 *dk4 = dk3 + N;\n"
    "    device float2 *dAt = dk4 + N;\n"
    "\n"
    "    float att_h = (0.25f * alpha * p.dz > 80.0f) ? 0.0f : exp(-0.25f * alpha * p.dz);\n"
    "    uint half_n = N >> 1u;\n"
    "    for (uint i = tid; i < N; i += tg_sz) {\n"
    "        uint fi = (b * N + i) * 2u;\n"
    "        dA[i] = float2(field_in[fi], field_in[fi + 1u]);\n"
    "        int sk = (i < half_n) ? int(i) : (int(i) - int(N));\n"
    "        float w = float(sk) * p.dw, w2 = w * w;\n"
    "        df2 ph = {0.0f, 0.0f};\n"
    "        if (beta2 != 0.0f) ph = df_add(ph, df_mul(df_tp(0.5f * beta2, w2), df_make(0.5f * p.dz)));\n"
    "        if (beta3 != 0.0f) ph = df_sub(ph, df_mul(df_mul(df_tp(beta3 / 6.0f, w2), df_make(w)), df_make(0.5f * p.dz)));\n"
    "        float phr = df_mod_2pi(ph);\n"
    "        dDh[i] = float2(att_h * cos(phr), att_h * sin(phr));\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    dev_fft_c32(dA, N, p.log2_n, -1.0f, tid, tg_sz);\n"
    "    for (uint i = tid; i < N; i += tg_sz) dA[i] = cmul(dA[i], dDh[i]);\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    dev_fft_c32(dA, N, p.log2_n, +1.0f, tid, tg_sz);\n"
    "\n"
    "    for (uint s = 0u; s < p.n_steps; s++) {\n"
    "        if (gamma != 0.0f) {\n"
    "            if (tau_sh == 0.0f) {\n"
    "                if (f_r > 0.0f) {\n"
    "                    for (uint i = tid; i < N; i += tg_sz) dtm[i] = float2(cabs2(dA[i]), 0.0f);\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    dev_fft_c32(dtm, N, p.log2_n, -1.0f, tid, tg_sz);\n"
    "                    for (uint i = tid; i < N; i += tg_sz) dtm[i] = cmul(dtm[i], float2(raman_H[i * 2u], raman_H[i * 2u + 1u]));\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    dev_fft_c32(dtm, N, p.log2_n, +1.0f, tid, tg_sz);\n"
    "                    for (uint i = tid; i < N; i += tg_sz) {\n"
    "                        float ieff = fma(1.0f - f_r, cabs2(dA[i]), f_r * dtm[i].x);\n"
    "                        float ph = df_mod_2pi(df_mul(df_tp(gamma, ieff), df_make(p.dz)));\n"
    "                        dA[i] = cmul(dA[i], float2(cos(ph), sin(ph)));\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint i = tid; i < N; i += tg_sz) {\n"
    "                        float ph = df_mod_2pi(df_mul(df_tp(gamma, cabs2(dA[i])), df_make(p.dz)));\n"
    "                        dA[i] = cmul(dA[i], float2(cos(ph), sin(ph)));\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            } else {\n"
    "                dev_nlse_rhs(dA, dk1, dtm, raman_H, N, p.log2_n, p.dw, gamma, f_r, tau_sh, tid, tg_sz);\n"
    "                for (uint i = tid; i < N; i += tg_sz) dAt[i] = dA[i] + 0.5f * p.dz * dk1[i];\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                dev_nlse_rhs(dAt, dk2, dtm, raman_H, N, p.log2_n, p.dw, gamma, f_r, tau_sh, tid, tg_sz);\n"
    "                for (uint i = tid; i < N; i += tg_sz) dAt[i] = dA[i] + 0.5f * p.dz * dk2[i];\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                dev_nlse_rhs(dAt, dk3, dtm, raman_H, N, p.log2_n, p.dw, gamma, f_r, tau_sh, tid, tg_sz);\n"
    "                for (uint i = tid; i < N; i += tg_sz) dAt[i] = dA[i] + p.dz * dk3[i];\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                dev_nlse_rhs(dAt, dk4, dtm, raman_H, N, p.log2_n, p.dw, gamma, f_r, tau_sh, tid, tg_sz);\n"
    "                float c6 = p.dz / 6.0f;\n"
    "                for (uint i = tid; i < N; i += tg_sz) dA[i] += c6 * (dk1[i] + 2.0f * dk2[i] + 2.0f * dk3[i] + dk4[i]);\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        dev_fft_c32(dA, N, p.log2_n, -1.0f, tid, tg_sz);\n"
    "        bool last = (s + 1u == p.n_steps);\n"
    "        for (uint i = tid; i < N; i += tg_sz) {\n"
    "            float2 dh = dDh[i];\n"
    "            float2 av = cmul(dA[i], last ? dh : cmul(dh, dh));\n"
    "            dA[i] = av;\n"
    "            if (last && has_spec) { uint si = (b * N + i) * 2u; spec_out[si] = av.x; spec_out[si + 1u] = av.y; }\n"
    "            if (last && has_met) dtm[i] = av;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        dev_fft_c32(dA, N, p.log2_n, +1.0f, tid, tg_sz);\n"
    "    }\n"
    "    bool bad = false;\n"
    "    float sp = 0.0f, st1 = 0.0f, st2 = 0.0f, pkp = 0.0f, swp = 0.0f, sw1 = 0.0f, sw2 = 0.0f;\n"
    "    float half_nf = 0.5f * float(N);\n"
    "    for (uint i = tid; i < N; i += tg_sz) {\n"
    "        float2 av = dA[i];\n"
    "        if (!isfinite(av.x) || !isfinite(av.y)) { bad = true; break; }\n"
    "        uint fi = (b * N + i) * 2u;\n"
    "        field_out[fi] = av.x; field_out[fi + 1u] = av.y;\n"
    "        if (has_met) {\n"
    "            float P = cabs2(av), tv = (float(i) - half_nf) * p.dt;\n"
    "            sp += P; st1 += tv * P; st2 += tv * tv * P;\n"
    "            if (P > pkp) pkp = P;\n"
    "            float S = cabs2(dtm[i]);\n"
    "            int sk = (i < half_n) ? int(i) : (int(i) - int(N));\n"
    "            float w = float(sk) * p.dw;\n"
    "            swp += S; sw1 += w * S; sw2 += w * w * S;\n"
    "        }\n"
    "    }\n"
    "    if (bad) st_set(st, ST_NONFIN);\n"
    "    if (has_met) {\n"
    "        threadgroup float r0[256], r1[256], r2[256], r3[256], r4[256], r5[256], r6[256];\n"
    "        r0[tid] = sp; r1[tid] = st1; r2[tid] = st2; r3[tid] = pkp;\n"
    "        r4[tid] = swp; r5[tid] = sw1; r6[tid] = sw2;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint stp = tg_sz >> 1u; stp > 0u; stp >>= 1u) {\n"
    "            if (tid < stp) {\n"
    "                r0[tid] += r0[tid + stp]; r1[tid] += r1[tid + stp]; r2[tid] += r2[tid + stp];\n"
    "                if (r3[tid + stp] > r3[tid]) r3[tid] = r3[tid + stp];\n"
    "                r4[tid] += r4[tid + stp]; r5[tid] += r5[tid + stp]; r6[tid] += r6[tid + stp];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0u) {\n"
    "            float tbar = (r0[0] > 1e-30f) ? (r1[0] / r0[0]) : 0.0f;\n"
    "            float tvar = (r0[0] > 1e-30f) ? (r2[0] / r0[0] - tbar * tbar) : 0.0f;\n"
    "            float wbar = (r4[0] > 1e-30f) ? (r5[0] / r4[0]) : 0.0f;\n"
    "            float wvar = (r4[0] > 1e-30f) ? (r6[0] / r4[0] - wbar * wbar) : 0.0f;\n"
    "            float m0 = r0[0] * p.dt, m1 = (tvar > 0.0f) ? sqrt(tvar) : 0.0f;\n"
    "            float m2 = (wvar > 0.0f) ? sqrt(wvar) : 0.0f, m3 = r3[0];\n"
    "            if (!isfinite(m0) || !isfinite(m1) || !isfinite(m2) || !isfinite(m3)) st_set(st, ST_NONFIN);\n"
    "            metrics_out[b * 4u + 0u] = m0;\n"
    "            metrics_out[b * 4u + 1u] = m1;\n"
    "            metrics_out[b * 4u + 2u] = m2;\n"
    "            metrics_out[b * 4u + 3u] = m3;\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 5 (PWE Photonic-Crystal Bands) & Pillar 6 (PIC Circuits)
// ---------------------------------------------------------------------------

static const char *const k_ph_msl_part4 =
    "// ================= PILLAR 5: 2D PHOTONIC-CRYSTAL PWE BANDS =================\n"
    "kernel void k_pwe_val(device const float *k_pts [[buffer(0)]],\n"
    "                      device const float *g_vecs [[buffer(1)]],\n"
    "                      device const float *eps_inv [[buffer(2)]],\n"
    "                      device PhStat *st [[buffer(3)]],\n"
    "                      constant PhPweP &p [[buffer(4)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    uint span = p.b_end - p.b_start, N = p.N;\n"
    "    uint bits = 0u;\n"
    "    for (uint i = gid; i < span * 2u; i += gsz) {\n"
    "        if (!isfinite(k_pts[p.b_start * 2u + i])) bits |= ST_NONFIN;\n"
    "    }\n"
    "    for (uint i = gid; i < N * 2u; i += gsz) {\n"
    "        if (!isfinite(g_vecs[i])) bits |= ST_NONFIN;\n"
    "    }\n"
    "    for (uint i = gid; i < N * N * 2u; i += gsz) {\n"
    "        if (!isfinite(eps_inv[i])) bits |= ST_NONFIN;\n"
    "    }\n"
    "    for (uint m = gid; m < N; m += gsz) {\n"
    "        float dr = eps_inv[(m * N + m) * 2u];\n"
    "        if (!isfinite(dr)) bits |= ST_NONFIN;\n"
    "        else if (!valid_pos(dr)) bits |= ST_RANGE;\n"
    "    }\n"
    "    if (bits != 0u) st_set(st, bits);\n"
    "}\n"
    "\n"
    "// Fast native float implicit Wilkinson-shift QR on max-rescaled tridiagonal\n"
    "// (d, e) of size N <= 81. Zero barriers inside QR when q_dev == nullptr.\n"
    "inline float pwe_hypot(float a, float b) {\n"
    "    float aa = fabs(a), bb = fabs(b);\n"
    "    float mx = fmax(aa, bb), mn = fmin(aa, bb);\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    float r = mn / mx;\n"
    "    return mx * sqrt(fma(r, r, 1.0f));\n"
    "}\n"
    "\n"
    "inline void pwe_tql2_f32(threadgroup float *d, threadgroup float *e, device float2 *q_dev,\n"
    "                         threadgroup uint *tg_u, threadgroup float *tg_cs,\n"
    "                         uint N, uint tid, uint tg_sz) {\n"
    "    if (tid == 0u) {\n"
    "        for (uint i = 1u; i < N; i++) e[i - 1u] = e[i];\n"
    "        e[N - 1u] = 0.0f;\n"
    "    }\n"
    "    if (q_dev == nullptr) {\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float f = 0.0f, tst1 = 0.0f;\n"
    "            for (uint l = 0u; l < N; l++) {\n"
    "                float v1 = fabs(d[l]) + fabs(e[l]);\n"
    "                if (v1 > tst1) tst1 = v1;\n"
    "                uint m = l;\n"
    "                while (m < N && fabs(e[m]) > 1e-7f * tst1) m++;\n"
    "                if (m > l) {\n"
    "                    for (uint it = 0u; it < 120u && fabs(e[l]) > 1e-7f * tst1; it++) {\n"
    "                        float g = d[l];\n"
    "                        float pp = (d[l + 1u] - g) / (2.0f * e[l]);\n"
    "                        float r = pwe_hypot(pp, 1.0f);\n"
    "                        if (pp < 0.0f) r = -r;\n"
    "                        d[l] = e[l] / (pp + r);\n"
    "                        d[l + 1u] = e[l] * (pp + r);\n"
    "                        float dl1 = d[l + 1u], h = g - d[l];\n"
    "                        for (uint i = l + 2u; i < N; i++) d[i] -= h;\n"
    "                        f += h;\n"
    "                        pp = d[m];\n"
    "                        float c = 1.0f, c2 = 1.0f, c3 = 1.0f, el1 = e[l + 1u], s = 0.0f, s2 = 0.0f;\n"
    "                        for (int i = int(m) - 1; i >= int(l); i--) {\n"
    "                            c3 = c2; c2 = c; s2 = s;\n"
    "                            g = c * e[i]; h = c * pp;\n"
    "                            r = pwe_hypot(pp, e[i]);\n"
    "                            e[i + 1] = s * r;\n"
    "                            s = e[i] / r; c = pp / r;\n"
    "                            pp = c * d[i] - s * g;\n"
    "                            d[i + 1] = h + s * (c * g + s * d[i]);\n"
    "                        }\n"
    "                        pp = -s * s2 * c3 * el1 * e[l] / dl1;\n"
    "                        e[l] = s * pp; d[l] = c * pp;\n"
    "                    }\n"
    "                }\n"
    "                d[l] += f; e[l] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float f = 0.0f, tst1 = 0.0f;\n"
    "    for (uint l = 0u; l < N; l++) {\n"
    "        if (tid == 0u) {\n"
    "            float v1 = fabs(d[l]) + fabs(e[l]);\n"
    "            if (v1 > tst1) tst1 = v1;\n"
    "            uint m = l;\n"
    "            while (m < N && fabs(e[m]) > 1e-7f * tst1) m++;\n"
    "            tg_u[0] = m;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint m = tg_u[0];\n"
    "        if (m > l) {\n"
    "            for (uint it = 0u; it < 120u; it++) {\n"
    "                if (tid == 0u) tg_u[1] = (fabs(e[l]) <= 1e-7f * tst1) ? 1u : 0u;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tg_u[1] != 0u) break;\n"
    "                float dl1 = 0.0f, el1 = 0.0f, pp = 0.0f;\n"
    "                float c = 1.0f, c2 = 1.0f, c3 = 1.0f, s = 0.0f, s2 = 0.0f;\n"
    "                if (tid == 0u) {\n"
    "                    float g = d[l];\n"
    "                    pp = (d[l + 1u] - g) / (2.0f * e[l]);\n"
    "                    float r = pwe_hypot(pp, 1.0f);\n"
    "                    if (pp < 0.0f) r = -r;\n"
    "                    d[l] = e[l] / (pp + r);\n"
    "                    d[l + 1u] = e[l] * (pp + r);\n"
    "                    dl1 = d[l + 1u];\n"
    "                    float h = g - d[l];\n"
    "                    for (uint i = l + 2u; i < N; i++) d[i] -= h;\n"
    "                    f += h; pp = d[m]; el1 = e[l + 1u];\n"
    "                }\n"
    "                for (int i = int(m) - 1; i >= int(l); i--) {\n"
    "                    if (tid == 0u) {\n"
    "                        c3 = c2; c2 = c; s2 = s;\n"
    "                        float g = c * e[i], h = c * pp;\n"
    "                        float r = pwe_hypot(pp, e[i]);\n"
    "                        e[i + 1] = s * r;\n"
    "                        s = e[i] / r; c = pp / r;\n"
    "                        pp = c * d[i] - s * g;\n"
    "                        d[i + 1] = h + s * (c * g + s * d[i]);\n"
    "                        tg_cs[0] = c; tg_cs[1] = s;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    float cf = tg_cs[0], sf = tg_cs[1];\n"
    "                    for (uint r = tid; r < N; r += tg_sz) {\n"
    "                        float2 q1 = q_dev[r * N + uint(i + 1)];\n"
    "                        float2 q0 = q_dev[r * N + uint(i)];\n"
    "                        q_dev[r * N + uint(i + 1)] = sf * q0 + cf * q1;\n"
    "                        q_dev[r * N + uint(i)]     = cf * q0 - sf * q1;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                if (tid == 0u) {\n"
    "                    pp = -s * s2 * c3 * el1 * e[l] / dl1;\n"
    "                    e[l] = s * pp; d[l] = c * pp;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        if (tid == 0u) { d[l] += f; e[l] = 0.0f; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "inline uint tri_u(uint r, uint c, uint N) {\n"
    "    return ((r * (2u * N - 1u - r)) >> 1u) + c;\n"
    "}\n"
    "\n"
    "// 1-simdgroup (32T) PWE complex Hermitian eigensolver (N <= 32, packed upper-tri TG SRAM)\n"
    "kernel void k_pwe_sg32(device const float *k_pts [[buffer(0)]],\n"
    "                       device const float *g_vecs [[buffer(1)]],\n"
    "                       device const float *eps_inv [[buffer(2)]],\n"
    "                       device float *freq_out [[buffer(3)]],\n"
    "                       device float *eigval_out [[buffer(4)]],\n"
    "                       device float *modes_out [[buffer(5)]],\n"
    "                       device float2 *q_scratch [[buffer(6)]],\n"
    "                       device PhStat *st [[buffer(7)]],\n"
    "                       constant PhPweP &p [[buffer(8)]],\n"
    "                       threadgroup float2 *M [[threadgroup(0)]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    if (simd_broadcast(st_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, nb = p.nb;\n"
    "    bool real_sym = (p.mask & 1u) != 0u;\n"
    "    bool has_ev = (p.mask & 2u) != 0u;\n"
    "    bool want_vec = (p.mask & 4u) != 0u;\n"
    "\n"
    "    threadgroup float s_qx[32], s_qy[32], s_qn[32], s_d[32], s_e[32];\n"
    "    threadgroup float2 s_v[32], s_p[32], s_w[32], s_tau[32];\n"
    "    float kx = k_pts[b * 2u], ky = k_pts[b * 2u + 1u];\n"
    "    if (tid < N) {\n"
    "        float qx = kx + g_vecs[tid * 2u], qy = ky + g_vecs[tid * 2u + 1u];\n"
    "        s_qx[tid] = qx; s_qy[tid] = qy;\n"
    "        float am = fmax(fabs(qx), fabs(qy));\n"
    "        s_qn[tid] = (am > 0.0f) ? (am * sqrt((qx / am) * (qx / am) + (qy / am) * (qy / am))) : 0.0f;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float lmx = 0.0f;\n"
    "    bool bad = false;\n"
    "    for (uint m = tid; m < N; m += 32u) {\n"
    "        uint rbase = (m * (2u * N - 1u - m)) >> 1u;\n"
    "        for (uint n = m; n < N; n++) {\n"
    "            float kf = (p.pol == 0u) ? fma(s_qx[m], s_qx[n], s_qy[m] * s_qy[n]) : (s_qn[m] * s_qn[n]);\n"
    "            uint i1 = (m * N + n) * 2u, i2 = (n * N + m) * 2u;\n"
    "            float er = 0.5f * (eps_inv[i1] + eps_inv[i2]);\n"
    "            float ei = (real_sym || m == n) ? 0.0f : (0.5f * (eps_inv[i1 + 1u] - eps_inv[i2 + 1u]));\n"
    "            float2 val = float2(kf * er, kf * ei);\n"
    "            if (!isfinite(val.x) || !isfinite(val.y)) bad = true;\n"
    "            M[rbase + n] = val;\n"
    "            float av = fmax(fabs(val.x), fabs(val.y));\n"
    "            if (av > lmx) lmx = av;\n"
    "        }\n"
    "    }\n"
    "    if (simd_broadcast(simd_any(bad) ? 1u : 0u, 0) != 0u) {\n"
    "        if (tid == 0u) st_set(st, ST_NONFIN);\n"
    "        return;\n"
    "    }\n"
    "    float max_abs = simd_max(lmx);\n"
    "    device float2 *Q = want_vec ? (q_scratch + tgid * N * N) : nullptr;\n"
    "    if (max_abs == 0.0f) {\n"
    "        if (tid < N) s_d[tid] = 0.0f;\n"
    "        if (want_vec) {\n"
    "            for (uint i = tid; i < N * N; i += 32u) Q[i] = ((i / N) == (i % N)) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "        }\n"
    "    } else {\n"
    "        uint tri_n = (N * (N + 1u)) >> 1u;\n"
    "        for (uint i = tid; i < tri_n; i += 32u) M[i] /= max_abs;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) s_e[0] = 0.0f;\n"
    "        for (uint k = 0u; k + 1u < N; k++) {\n"
    "            uint m = N - 1u - k;\n"
    "            uint kbase = (k * (2u * N - 1u - k)) >> 1u;\n"
    "            float2 xi = (tid < m) ? cconj(M[kbase + (k + 1u + tid)]) : float2(0.0f);\n"
    "            float lsig = (tid >= 1u && tid < m) ? cabs2(xi) : 0.0f;\n"
    "            float sig2 = simd_sum(lsig);\n"
    "            float2 x0 = float2(simd_broadcast(xi.x, 0), simd_broadcast(xi.y, 0));\n"
    "            if (sig2 == 0.0f && x0.y == 0.0f) {\n"
    "                if (tid == 0u) { s_e[k + 1u] = x0.x; s_tau[k] = float2(0.0f); }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                continue;\n"
    "            }\n"
    "            float r = sqrt(cabs2(x0) + sig2);\n"
    "            float gamma = (x0.x <= 0.0f) ? r : -r;\n"
    "            float2 tau = float2((gamma - x0.x) / gamma, -x0.y / gamma);\n"
    "            float2 denom = float2(x0.x - gamma, x0.y);\n"
    "            if (tid == 0u) { s_e[k + 1u] = gamma; s_tau[k] = tau; }\n"
    "            if (tid < m) {\n"
    "                float2 vi = (tid == 0u) ? float2(1.0f, 0.0f) : cdiv(xi, denom);\n"
    "                s_v[tid] = vi;\n"
    "                if (tid >= 1u && want_vec) Q[(k + 1u + tid) * N + k] = vi;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (m == 1u) continue;\n"
    "            float2 pi = float2(0.0f);\n"
    "            if (tid < m) {\n"
    "                float2 acc = float2(0.0f);\n"
    "                uint row = k + 1u + tid;\n"
    "                uint rbase = (row * (2u * N - 1u - row)) >> 1u;\n"
    "                for (uint j = 0u; j < tid; j++) {\n"
    "                    uint col = k + 1u + j;\n"
    "                    acc += cmul(cconj(M[tri_u(col, row, N)]), s_v[j]);\n"
    "                }\n"
    "                for (uint j = tid; j < m; j++) {\n"
    "                    acc += cmul(M[rbase + (k + 1u + j)], s_v[j]);\n"
    "                }\n"
    "                pi = cmul(tau, acc);\n"
    "                s_p[tid] = pi;\n"
    "            }\n"
    "            float2 lvhp = (tid < m) ? cmul(cconj(s_v[tid]), pi) : float2(0.0f);\n"
    "            float vhp_r = simd_sum(lvhp.x), vhp_i = simd_sum(lvhp.y);\n"
    "            float ac = -0.5f * fma(tau.x, vhp_r, tau.y * vhp_i);\n"
    "            if (tid < m) s_w[tid] = pi + ac * s_v[tid];\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid < m) {\n"
    "                uint row = k + 1u + tid;\n"
    "                uint rbase = (row * (2u * N - 1u - row)) >> 1u;\n"
    "                float2 vi = s_v[tid], wi = s_w[tid];\n"
    "                for (uint j = tid; j < m; j++) {\n"
    "                    uint col = k + 1u + j;\n"
    "                    M[rbase + col] -= cmul(vi, cconj(s_w[j])) + cmul(wi, cconj(s_v[j]));\n"
    "                }\n"
    "                M[rbase + row].y = 0.0f;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid < N) s_d[tid] = M[tri_u(tid, tid, N)].x;\n"
    "        if (want_vec) {\n"
    "            for (uint i = tid; i < N * N; i += 32u) {\n"
    "                uint r = i / N, c = i % N;\n"
    "                if (r == c) Q[i] = float2(1.0f, 0.0f);\n"
    "                else if (r < c) Q[i] = float2(0.0f);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            for (int k = int(N) - 2; k >= 0; k--) {\n"
    "                float2 tau = s_tau[k];\n"
    "                uint m = N - 1u - uint(k);\n"
    "                if (tid < m) {\n"
    "                    s_v[tid] = (tid == 0u) ? float2(1.0f, 0.0f) : Q[(uint(k) + 1u + tid) * N + uint(k)];\n"
    "                    Q[(uint(k) + 1u + tid) * N + uint(k)] = float2(0.0f);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                if (tau.x == 0.0f && tau.y == 0.0f) continue;\n"
    "                uint col = uint(k) + 1u + tid;\n"
    "                if (col < N) {\n"
    "                    float2 acc = float2(0.0f);\n"
    "                    for (uint i = 0u; i < m; i++) acc += cmul(cconj(s_v[i]), Q[(uint(k) + 1u + i) * N + col]);\n"
    "                    float2 sc = cmul(tau, acc);\n"
    "                    for (uint i = 0u; i < m; i++) Q[(uint(k) + 1u + i) * N + col] -= cmul(s_v[i], sc);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        threadgroup uint tg_u[2];\n"
    "        threadgroup float tg_cs[2];\n"
    "        pwe_tql2_f32(s_d, s_e, Q, tg_u, tg_cs, N, tid, 32u);\n"
    "        if (tid < N) s_d[tid] *= max_abs;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup uint s_ord[32];\n"
    "    if (tid == 0u) {\n"
    "        for (uint m = 0u; m < N; m++) s_ord[m] = m;\n"
    "        for (uint m = 0u; m < nb; m++) {\n"
    "            uint best = m;\n"
    "            for (uint n = m + 1u; n < N; n++) if (s_d[s_ord[n]] < s_d[s_ord[best]]) best = n;\n"
    "            uint tmp = s_ord[m]; s_ord[m] = s_ord[best]; s_ord[best] = tmp;\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < nb) {\n"
    "        float ev = s_d[s_ord[tid]];\n"
    "        float freq = sqrt(ev > 0.0f ? ev : 0.0f) * p.freq_fac;\n"
    "        if (!isfinite(ev) || !isfinite(freq)) st_set(st, ST_NONFIN);\n"
    "        freq_out[b * nb + tid] = freq;\n"
    "        if (has_ev) eigval_out[b * nb + tid] = ev;\n"
    "    }\n"
    "    if (want_vec) {\n"
    "        for (uint m = 0u; m < nb; m++) {\n"
    "            uint col = s_ord[m];\n"
    "            float2 qv = (tid < N) ? Q[tid * N + col] : float2(0.0f);\n"
    "            float av = (tid < N) ? sqrt(cabs2(qv)) : -1.0f;\n"
    "            float mx = simd_max(av);\n"
    "            uint win = simd_min((tid < N && av == mx) ? tid : 64u);\n"
    "            float2 qm = float2(simd_broadcast(qv.x, win), simd_broadcast(qv.y, win));\n"
    "            float2 ph = (mx > 0.0f) ? float2(qm.x / mx, -qm.y / mx) : float2(1.0f, 0.0f);\n"
    "            if (tid < N) {\n"
    "                float2 qr = cmul(qv, ph);\n"
    "                uint off = ((b * nb + m) * N + tid) * 2u;\n"
    "                modes_out[off] = qr.x; modes_out[off + 1u] = qr.y;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2-simdgroup (64T) PWE complex Hermitian eigensolver (33 <= N <= 60, packed upper-tri TG SRAM)\n"
    "kernel void k_pwe_tg64(device const float *k_pts [[buffer(0)]],\n"
    "                       device const float *g_vecs [[buffer(1)]],\n"
    "                       device const float *eps_inv [[buffer(2)]],\n"
    "                       device float *freq_out [[buffer(3)]],\n"
    "                       device float *eigval_out [[buffer(4)]],\n"
    "                       device float *modes_out [[buffer(5)]],\n"
    "                       device float2 *q_scratch [[buffer(6)]],\n"
    "                       device PhStat *st [[buffer(7)]],\n"
    "                       constant PhPweP &p [[buffer(8)]],\n"
    "                       threadgroup float2 *M [[threadgroup(0)]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, nb = p.nb;\n"
    "    bool real_sym = (p.mask & 1u) != 0u;\n"
    "    bool has_ev = (p.mask & 2u) != 0u;\n"
    "    bool want_vec = (p.mask & 4u) != 0u;\n"
    "\n"
    "    threadgroup float s_qx[64], s_qy[64], s_qn[64], s_red[64], s_sg0[2], s_sg1[2], s_d[64], s_e[64];\n"
    "    threadgroup float2 s_v[64], s_p[64], s_w[64], s_tau[64];\n"
    "    uint sg = tid >> 5u, sl = tid & 31u;\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "    float kx = k_pts[b * 2u], ky = k_pts[b * 2u + 1u];\n"
    "    if (tid < N) {\n"
    "        float qx = kx + g_vecs[tid * 2u], qy = ky + g_vecs[tid * 2u + 1u];\n"
    "        s_qx[tid] = qx; s_qy[tid] = qy;\n"
    "        float am = fmax(fabs(qx), fabs(qy));\n"
    "        s_qn[tid] = (am > 0.0f) ? (am * sqrt((qx / am) * (qx / am) + (qy / am) * (qy / am))) : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float lmx = 0.0f;\n"
    "    bool bad = false;\n"
    "    for (uint m = tid; m < N; m += 64u) {\n"
    "        uint rbase = (m * (2u * N - 1u - m)) >> 1u;\n"
    "        for (uint n = m; n < N; n++) {\n"
    "            float kf = (p.pol == 0u) ? fma(s_qx[m], s_qx[n], s_qy[m] * s_qy[n]) : (s_qn[m] * s_qn[n]);\n"
    "            uint i1 = (m * N + n) * 2u, i2 = (n * N + m) * 2u;\n"
    "            float er = 0.5f * (eps_inv[i1] + eps_inv[i2]);\n"
    "            float ei = (real_sym || m == n) ? 0.0f : (0.5f * (eps_inv[i1 + 1u] - eps_inv[i2 + 1u]));\n"
    "            float2 val = float2(kf * er, kf * ei);\n"
    "            if (!isfinite(val.x) || !isfinite(val.y)) bad = true;\n"
    "            M[rbase + n] = val;\n"
    "            float av = fmax(fabs(val.x), fabs(val.y));\n"
    "            if (av > lmx) lmx = av;\n"
    "        }\n"
    "    }\n"
    "    if (bad) atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
    "    float smx = simd_max(lmx);\n"
    "    if (sl == 0u) s_sg0[sg] = smx;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) { if (tid == 0u) st_set(st, ST_NONFIN); return; }\n"
    "    float max_abs = fmax(s_sg0[0], s_sg0[1]);\n"
    "    device float2 *Q = want_vec ? (q_scratch + tgid * N * N) : nullptr;\n"
    "    if (max_abs == 0.0f) {\n"
    "        if (tid < N) s_d[tid] = 0.0f;\n"
    "        if (want_vec) {\n"
    "            for (uint i = tid; i < N * N; i += 64u) Q[i] = ((i / N) == (i % N)) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    } else {\n"
    "        uint tri_n = (N * (N + 1u)) >> 1u;\n"
    "        for (uint i = tid; i < tri_n; i += 64u) M[i] /= max_abs;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) s_e[0] = 0.0f;\n"
    "        for (uint k = 0u; k + 1u < N; k++) {\n"
    "            uint m = N - 1u - k;\n"
    "            uint kbase = (k * (2u * N - 1u - k)) >> 1u;\n"
    "            float2 xi = (tid < m) ? cconj(M[kbase + (k + 1u + tid)]) : float2(0.0f);\n"
    "            float lsig = simd_sum((tid >= 1u && tid < m) ? cabs2(xi) : 0.0f);\n"
    "            if (sl == 0u) s_sg0[sg] = lsig;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float sig2 = s_sg0[0] + s_sg0[1];\n"
    "            float2 x0 = cconj(M[kbase + (k + 1u)]);\n"
    "            if (sig2 == 0.0f && x0.y == 0.0f) {\n"
    "                if (tid == 0u) { s_e[k + 1u] = x0.x; s_tau[k] = float2(0.0f); }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                continue;\n"
    "            }\n"
    "            float r = sqrt(cabs2(x0) + sig2);\n"
    "            float gamma = (x0.x <= 0.0f) ? r : -r;\n"
    "            float2 tau = float2((gamma - x0.x) / gamma, -x0.y / gamma);\n"
    "            float2 denom = float2(x0.x - gamma, x0.y);\n"
    "            if (tid == 0u) { s_e[k + 1u] = gamma; s_tau[k] = tau; }\n"
    "            if (tid < m) {\n"
    "                float2 vi = (tid == 0u) ? float2(1.0f, 0.0f) : cdiv(xi, denom);\n"
    "                s_v[tid] = vi;\n"
    "                if (tid >= 1u && want_vec) Q[(k + 1u + tid) * N + k] = vi;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (m == 1u) continue;\n"
    "            float2 pi = float2(0.0f);\n"
    "            if (tid < m) {\n"
    "                float2 acc = float2(0.0f);\n"
    "                uint row = k + 1u + tid;\n"
    "                uint rbase = (row * (2u * N - 1u - row)) >> 1u;\n"
    "                for (uint j = 0u; j < tid; j++) {\n"
    "                    uint col = k + 1u + j;\n"
    "                    acc += cmul(cconj(M[tri_u(col, row, N)]), s_v[j]);\n"
    "                }\n"
    "                for (uint j = tid; j < m; j++) {\n"
    "                    acc += cmul(M[rbase + (k + 1u + j)], s_v[j]);\n"
    "                }\n"
    "                pi = cmul(tau, acc);\n"
    "                s_p[tid] = pi;\n"
    "            }\n"
    "            float2 lvhp = (tid < m) ? cmul(cconj(s_v[tid]), pi) : float2(0.0f);\n"
    "            float svr = simd_sum(lvhp.x), svi = simd_sum(lvhp.y);\n"
    "            if (sl == 0u) { s_sg0[sg] = svr; s_sg1[sg] = svi; }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float ac = -0.5f * fma(tau.x, s_sg0[0] + s_sg0[1], tau.y * (s_sg1[0] + s_sg1[1]));\n"
    "            if (tid < m) s_w[tid] = pi + ac * s_v[tid];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid < m) {\n"
    "                uint row = k + 1u + tid;\n"
    "                uint rbase = (row * (2u * N - 1u - row)) >> 1u;\n"
    "                float2 vi = s_v[tid], wi = s_w[tid];\n"
    "                for (uint j = tid; j < m; j++) {\n"
    "                    uint col = k + 1u + j;\n"
    "                    M[rbase + col] -= cmul(vi, cconj(s_w[j])) + cmul(wi, cconj(s_v[j]));\n"
    "                }\n"
    "                M[rbase + row].y = 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid < N) s_d[tid] = M[tri_u(tid, tid, N)].x;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (want_vec) {\n"
    "            for (uint i = tid; i < N * N; i += 64u) {\n"
    "                uint r = i / N, c = i % N;\n"
    "                if (r == c) Q[i] = float2(1.0f, 0.0f);\n"
    "                else if (r < c) Q[i] = float2(0.0f);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            for (int k = int(N) - 2; k >= 0; k--) {\n"
    "                float2 tau = s_tau[k];\n"
    "                uint m = N - 1u - uint(k);\n"
    "                if (tid < m) {\n"
    "                    s_v[tid] = (tid == 0u) ? float2(1.0f, 0.0f) : Q[(uint(k) + 1u + tid) * N + uint(k)];\n"
    "                    Q[(uint(k) + 1u + tid) * N + uint(k)] = float2(0.0f);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                if (tau.x == 0.0f && tau.y == 0.0f) continue;\n"
    "                uint col = uint(k) + 1u + tid;\n"
    "                if (col < N) {\n"
    "                    float2 acc = float2(0.0f);\n"
    "                    for (uint i = 0u; i < m; i++) acc += cmul(cconj(s_v[i]), Q[(uint(k) + 1u + i) * N + col]);\n"
    "                    float2 sc = cmul(tau, acc);\n"
    "                    for (uint i = 0u; i < m; i++) Q[(uint(k) + 1u + i) * N + col] -= cmul(s_v[i], sc);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        threadgroup uint tg_u[2];\n"
    "        threadgroup float tg_cs[2];\n"
    "        pwe_tql2_f32(s_d, s_e, Q, tg_u, tg_cs, N, tid, 64u);\n"
    "        if (tid < N) s_d[tid] *= max_abs;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup uint s_ord[64];\n"
    "    if (tid == 0u) {\n"
    "        for (uint m = 0u; m < N; m++) s_ord[m] = m;\n"
    "        for (uint m = 0u; m < nb; m++) {\n"
    "            uint best = m;\n"
    "            for (uint n = m + 1u; n < N; n++) if (s_d[s_ord[n]] < s_d[s_ord[best]]) best = n;\n"
    "            uint tmp = s_ord[m]; s_ord[m] = s_ord[best]; s_ord[best] = tmp;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < nb) {\n"
    "        float ev = s_d[s_ord[tid]];\n"
    "        float freq = sqrt(ev > 0.0f ? ev : 0.0f) * p.freq_fac;\n"
    "        if (!isfinite(ev) || !isfinite(freq)) st_set(st, ST_NONFIN);\n"
    "        freq_out[b * nb + tid] = freq;\n"
    "        if (has_ev) eigval_out[b * nb + tid] = ev;\n"
    "    }\n"
    "    if (want_vec) {\n"
    "        for (uint m = 0u; m < nb; m++) {\n"
    "            uint col = s_ord[m];\n"
    "            float2 qv = (tid < N) ? Q[tid * N + col] : float2(0.0f);\n"
    "            s_red[tid] = (tid < N) ? sqrt(cabs2(qv)) : -1.0f;\n"
    "            s_v[tid] = qv;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            threadgroup float2 s_ph[1];\n"
    "            if (tid == 0u) {\n"
    "                uint wi = 0u; float mx = -1.0f;\n"
    "                for (uint r = 0u; r < N; r++) if (s_red[r] > mx) { mx = s_red[r]; wi = r; }\n"
    "                s_ph[0] = (mx > 0.0f) ? float2(s_v[wi].x / mx, -s_v[wi].y / mx) : float2(1.0f, 0.0f);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid < N) {\n"
    "                float2 qr = cmul(qv, s_ph[0]);\n"
    "                uint off = ((b * nb + m) * N + tid) * 2u;\n"
    "                modes_out[off] = qr.x; modes_out[off + 1u] = qr.y;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// General PWE complex Hermitian eigensolver (61 <= N <= 81 in device scratch, 64T)\n"
    "kernel void k_pwe_gen(device const float *k_pts [[buffer(0)]],\n"
    "                      device const float *g_vecs [[buffer(1)]],\n"
    "                      device const float *eps_inv [[buffer(2)]],\n"
    "                      device float *freq_out [[buffer(3)]],\n"
    "                      device float *eigval_out [[buffer(4)]],\n"
    "                      device float *modes_out [[buffer(5)]],\n"
    "                      device float2 *m_scratch [[buffer(6)]],\n"
    "                      device float2 *q_scratch [[buffer(7)]],\n"
    "                      device PhStat *st [[buffer(8)]],\n"
    "                      constant PhPweP &p [[buffer(9)]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, nb = p.nb;\n"
    "    bool real_sym = (p.mask & 1u) != 0u;\n"
    "    bool has_ev = (p.mask & 2u) != 0u;\n"
    "    bool want_vec = (p.mask & 4u) != 0u;\n"
    "    device float2 *M = m_scratch + tgid * N * N;\n"
    "    device float2 *Q = want_vec ? (q_scratch + tgid * N * N) : nullptr;\n"
    "\n"
    "    threadgroup float s_qx[81], s_qy[81], s_qn[81], s_red[64], s_red2[64], s_d[81], s_e[81];\n"
    "    threadgroup float2 s_v[81], s_p[81], s_w[81], s_tau[81];\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "    float kx = k_pts[b * 2u], ky = k_pts[b * 2u + 1u];\n"
    "    for (uint i = tid; i < N; i += 64u) {\n"
    "        float qx = kx + g_vecs[i * 2u], qy = ky + g_vecs[i * 2u + 1u];\n"
    "        s_qx[i] = qx; s_qy[i] = qy;\n"
    "        float am = fmax(fabs(qx), fabs(qy));\n"
    "        s_qn[i] = (am > 0.0f) ? (am * sqrt((qx / am) * (qx / am) + (qy / am) * (qy / am))) : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float lmx = 0.0f; bool bad = false;\n"
    "    for (uint m = tid; m < N; m += 64u) {\n"
    "        for (uint n = m; n < N; n++) {\n"
    "            float kf = (p.pol == 0u) ? fma(s_qx[m], s_qx[n], s_qy[m] * s_qy[n]) : (s_qn[m] * s_qn[n]);\n"
    "            uint i1 = (m * N + n) * 2u, i2 = (n * N + m) * 2u;\n"
    "            float er = 0.5f * (eps_inv[i1] + eps_inv[i2]);\n"
    "            float ei = (real_sym || m == n) ? 0.0f : (0.5f * (eps_inv[i1 + 1u] - eps_inv[i2 + 1u]));\n"
    "            float2 val = float2(kf * er, kf * ei);\n"
    "            if (!isfinite(val.x) || !isfinite(val.y)) bad = true;\n"
    "            M[m * N + n] = val;\n"
    "            float av = fmax(fabs(val.x), fabs(val.y));\n"
    "            if (av > lmx) lmx = av;\n"
    "        }\n"
    "    }\n"
    "    if (bad) atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
    "    s_red[tid] = lmx;\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) { if (tid == 0u) st_set(st, ST_NONFIN); return; }\n"
    "    for (uint stp = 32u; stp > 0u; stp >>= 1u) {\n"
    "        if (tid < stp && s_red[tid + stp] > s_red[tid]) s_red[tid] = s_red[tid + stp];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float max_abs = s_red[0];\n"
    "    if (max_abs == 0.0f) {\n"
    "        for (uint i = tid; i < N; i += 64u) s_d[i] = 0.0f;\n"
    "        if (want_vec) {\n"
    "            for (uint i = tid; i < N * N; i += 64u) Q[i] = ((i / N) == (i % N)) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint m = tid; m < N; m += 64u) for (uint n = m; n < N; n++) M[m * N + n] /= max_abs;\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) s_e[0] = 0.0f;\n"
    "        for (uint k = 0u; k + 1u < N; k++) {\n"
    "            uint m = N - 1u - k;\n"
    "            float lsig = 0.0f;\n"
    "            for (uint i = tid; i < m; i += 64u) {\n"
    "                if (i >= 1u) lsig += cabs2(M[k * N + (k + 1u + i)]);\n"
    "            }\n"
    "            s_red[tid] = lsig;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint stp = 32u; stp > 0u; stp >>= 1u) {\n"
    "                if (tid < stp) s_red[tid] += s_red[tid + stp];\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            float sig2 = s_red[0];\n"
    "            float2 x0 = cconj(M[k * N + (k + 1u)]);\n"
    "            if (sig2 == 0.0f && x0.y == 0.0f) {\n"
    "                if (tid == 0u) { s_e[k + 1u] = x0.x; s_tau[k] = float2(0.0f); }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                continue;\n"
    "            }\n"
    "            float r = sqrt(cabs2(x0) + sig2);\n"
    "            float gamma = (x0.x <= 0.0f) ? r : -r;\n"
    "            float2 tau = float2((gamma - x0.x) / gamma, -x0.y / gamma);\n"
    "            float2 denom = float2(x0.x - gamma, x0.y);\n"
    "            if (tid == 0u) { s_e[k + 1u] = gamma; s_tau[k] = tau; }\n"
    "            for (uint i = tid; i < m; i += 64u) {\n"
    "                float2 vi = (i == 0u) ? float2(1.0f, 0.0f) : cdiv(cconj(M[k * N + (k + 1u + i)]), denom);\n"
    "                s_v[i] = vi;\n"
    "                if (i >= 1u && want_vec) M[(k + 1u + i) * N + k] = vi;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (m == 1u) continue;\n"
    "            float lvr = 0.0f, lvi = 0.0f;\n"
    "            for (uint i = tid; i < m; i += 64u) {\n"
    "                float2 acc = float2(0.0f);\n"
    "                uint row = k + 1u + i;\n"
    "                for (uint j = 0u; j < m; j++) {\n"
    "                    uint col = k + 1u + j;\n"
    "                    float2 aij = (j >= i) ? M[row * N + col] : cconj(M[col * N + row]);\n"
    "                    acc += cmul(aij, s_v[j]);\n"
    "                }\n"
    "                float2 pi = cmul(tau, acc);\n"
    "                s_p[i] = pi;\n"
    "                float2 vp = cmul(cconj(s_v[i]), pi);\n"
    "                lvr += vp.x; lvi += vp.y;\n"
    "            }\n"
    "            s_red[tid] = lvr; s_red2[tid] = lvi;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint stp = 32u; stp > 0u; stp >>= 1u) {\n"
    "                if (tid < stp) { s_red[tid] += s_red[tid + stp]; s_red2[tid] += s_red2[tid + stp]; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            float ac = -0.5f * fma(tau.x, s_red[0], tau.y * s_red2[0]);\n"
    "            for (uint i = tid; i < m; i += 64u) s_w[i] = s_p[i] + ac * s_v[i];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint i = tid; i < m; i += 64u) {\n"
    "                uint row = k + 1u + i;\n"
    "                float2 vi = s_v[i], wi = s_w[i];\n"
    "                for (uint j = i; j < m; j++) {\n"
    "                    uint col = k + 1u + j;\n"
    "                    M[row * N + col] -= cmul(vi, cconj(s_w[j])) + cmul(wi, cconj(s_v[j]));\n"
    "                }\n"
    "                M[row * N + row].y = 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        for (uint i = tid; i < N; i += 64u) s_d[i] = M[i * N + i].x;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (want_vec) {\n"
    "            for (uint i = tid; i < N * N; i += 64u) Q[i] = ((i / N) == (i % N)) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            for (int k = int(N) - 2; k >= 0; k--) {\n"
    "                float2 tau = s_tau[k];\n"
    "                if (tau.x == 0.0f && tau.y == 0.0f) continue;\n"
    "                uint m = N - 1u - uint(k);\n"
    "                for (uint i = tid; i < m; i += 64u) s_v[i] = (i == 0u) ? float2(1.0f, 0.0f) : M[(uint(k) + 1u + i) * N + uint(k)];\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint col = uint(k) + 1u + tid; col < N; col += 64u) {\n"
    "                    float2 acc = float2(0.0f);\n"
    "                    for (uint i = 0u; i < m; i++) acc += cmul(cconj(s_v[i]), Q[(uint(k) + 1u + i) * N + col]);\n"
    "                    float2 sc = cmul(tau, acc);\n"
    "                    for (uint i = 0u; i < m; i++) Q[(uint(k) + 1u + i) * N + col] -= cmul(s_v[i], sc);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        threadgroup uint tg_u[2];\n"
    "        threadgroup float tg_cs[2];\n"
    "        pwe_tql2_f32(s_d, s_e, Q, tg_u, tg_cs, N, tid, 64u);\n"
    "        for (uint i = tid; i < N; i += 64u) s_d[i] *= max_abs;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup uint s_ord[81];\n"
    "    if (tid == 0u) {\n"
    "        for (uint m = 0u; m < N; m++) s_ord[m] = m;\n"
    "        for (uint m = 0u; m < nb; m++) {\n"
    "            uint best = m;\n"
    "            for (uint n = m + 1u; n < N; n++) if (s_d[s_ord[n]] < s_d[s_ord[best]]) best = n;\n"
    "            uint tmp = s_ord[m]; s_ord[m] = s_ord[best]; s_ord[best] = tmp;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint m = tid; m < nb; m += 64u) {\n"
    "        float ev = s_d[s_ord[m]];\n"
    "        float freq = sqrt(ev > 0.0f ? ev : 0.0f) * p.freq_fac;\n"
    "        if (!isfinite(ev) || !isfinite(freq)) st_set(st, ST_NONFIN);\n"
    "        freq_out[b * nb + m] = freq;\n"
    "        if (has_ev) eigval_out[b * nb + m] = ev;\n"
    "    }\n"
    "    if (want_vec) {\n"
    "        for (uint m = 0u; m < nb; m++) {\n"
    "            uint col = s_ord[m];\n"
    "            threadgroup float2 s_ph;\n"
    "            if (tid == 0u) {\n"
    "                uint wi = 0u; float mx = -1.0f;\n"
    "                for (uint r = 0u; r < N; r++) {\n"
    "                    float av = sqrt(cabs2(Q[r * N + col]));\n"
    "                    if (av > mx) { mx = av; wi = r; }\n"
    "                }\n"
    "                float2 qm = Q[wi * N + col];\n"
    "                s_ph = (mx > 0.0f) ? float2(qm.x / mx, -qm.y / mx) : float2(1.0f, 0.0f);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint r = tid; r < N; r += 64u) {\n"
    "                float2 qr = cmul(Q[r * N + col], s_ph);\n"
    "                uint off = ((b * nb + m) * N + r) * 2u;\n"
    "                modes_out[off] = qr.x; modes_out[off + 1u] = qr.y;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ================= PILLAR 6: SILICON PIC CIRCUITS =================\n"
    "inline void eval_ring_gpu(float lam, float4 rp, thread float2 &t_th, thread float2 &t_dr) {\n"
    "    float r1 = rp.x, r2 = rp.y, al = rp.z, opd = rp.w;\n"
    "    df2 phi_df = df_mul(df2{TWO_PI_HI, TWO_PI_LO}, df_div(df_make(opd), df_make(lam)));\n"
    "    if (!isfinite(phi_df.hi) || !isfinite(phi_df.lo)) {\n"
    "        t_th = float2(NAN, NAN); t_dr = float2(NAN, NAN); return;\n"
    "    }\n"
    "    float phi = df_mod_2pi(phi_df);\n"
    "    float2 ephi = float2(cos(phi), sin(phi));\n"
    "    float2 ra_e = ephi * (r2 * al);\n"
    "    float2 num_th = float2(r1, 0.0f) - ra_e;\n"
    "    float2 den = float2(1.0f, 0.0f) - ra_e * r1;\n"
    "    t_th = cdiv(num_th, den);\n"
    "    if (r2 < 1.0f) {\n"
    "        float k1 = sqrt(fmax(0.0f, 1.0f - r1 * r1));\n"
    "        float k2 = sqrt(fmax(0.0f, 1.0f - r2 * r2));\n"
    "        float sqa = sqrt(al);\n"
    "        float hphi = df_mod_2pi(df_mul(phi_df, df_make(0.5f)));\n"
    "        float2 num_dr = float2(cos(hphi), sin(hphi)) * (-k1 * k2 * sqa);\n"
    "        t_dr = cdiv(num_dr, den);\n"
    "    } else {\n"
    "        t_dr = float2(0.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_circ_val(device const float *sweep_in [[buffer(0)]],\n"
    "                       device const float *mzi_in [[buffer(1)]],\n"
    "                       device const float *drive_in [[buffer(2)]],\n"
    "                       device const float *ring_in [[buffer(3)]],\n"
    "                       device PhStat *st [[buffer(4)]],\n"
    "                       constant PhCircP &p [[buffer(5)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    uint span = p.b_end - p.b_start, N = p.N;\n"
    "    bool sh_m = (p.mask & 1u) != 0u;\n"
    "    bool sh_r = (p.mask & 2u) != 0u;\n"
    "    bool has_drv = (p.mask & 8u) != 0u;\n"
    "    bool need_mzi = (p.kind == 1u || p.kind == 3u);\n"
    "    bool need_rng = (p.kind == 0u || p.kind == 3u);\n"
    "    uint bits = 0u;\n"
    "    if (p.kind == 2u) {\n"
    "        for (uint i = gid; i < span; i += gsz) {\n"
    "            uint b = p.b_start + i;\n"
    "            float d0 = sweep_in[b * 4u + 0u], gm = sweep_in[b * 4u + 1u];\n"
    "            float kp = sweep_in[b * 4u + 2u], gk = sweep_in[b * 4u + 3u];\n"
    "            if (!isfinite(d0) || !isfinite(gm) || !isfinite(kp) || !isfinite(gk)) bits |= ST_NONFIN;\n"
    "            else if (!valid_pos(gm) || kp < 0.0f) bits |= ST_RANGE;\n"
    "        }\n"
    "        uint dn = span * N * 4u;\n"
    "        for (uint i = gid; i < dn; i += gsz) {\n"
    "            if (!isfinite(drive_in[p.b_start * N * 4u + i])) bits |= ST_NONFIN;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = gid; i < span; i += gsz) {\n"
    "            float lam = sweep_in[p.b_start + i];\n"
    "            if (!isfinite(lam)) bits |= ST_NONFIN;\n"
    "            else if (!valid_pos(lam) || !valid_pos(TWO_PI_HI / lam)) bits |= ST_RANGE;\n"
    "        }\n"
    "        if (need_mzi) {\n"
    "            uint mc = (sh_m ? 1u : span) * p.n_mzi;\n"
    "            uint mb = sh_m ? 0u : (p.b_start * p.n_mzi);\n"
    "            for (uint i = gid; i < mc; i += gsz) {\n"
    "                uint off = (mb + i) * 4u;\n"
    "                float v0 = mzi_in[off], v1 = mzi_in[off + 1u], v2 = mzi_in[off + 2u], eta = mzi_in[off + 3u];\n"
    "                if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(eta)) bits |= ST_NONFIN;\n"
    "                else if (!(eta >= 1.17549435e-38f && eta <= 1.0f)) bits |= ST_RANGE;\n"
    "            }\n"
    "            if (has_drv) {\n"
    "                uint dc = (sh_m ? 1u : span) * N;\n"
    "                uint db = sh_m ? 0u : (p.b_start * N);\n"
    "                for (uint i = gid; i < dc; i += gsz) {\n"
    "                    if (!isfinite(drive_in[db + i])) bits |= ST_NONFIN;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (need_rng) {\n"
    "            uint rc = (sh_r ? 1u : span) * N;\n"
    "            uint rb = sh_r ? 0u : (p.b_start * N);\n"
    "            for (uint i = gid; i < rc; i += gsz) {\n"
    "                uint off = (rb + i) * 4u;\n"
    "                float r1 = ring_in[off], r2 = ring_in[off + 1u], al = ring_in[off + 2u], opd = ring_in[off + 3u];\n"
    "                if (!isfinite(r1) || !isfinite(r2) || !isfinite(al) || !isfinite(opd)) bits |= ST_NONFIN;\n"
    "                else if (!(r1 >= 1.17549435e-38f && r1 < 1.0f) || !(r2 >= 1.17549435e-38f && r2 <= 1.0f) || !(al >= 1.17549435e-38f && al <= 1.0f) || opd < 0.0f) bits |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (bits != 0u) st_set(st, bits);\n"
    "}\n"
    "\n"
    "kernel void k_circ_ring(device const float *sweep_in [[buffer(0)]],\n"
    "                        device const float *ring_in [[buffer(1)]],\n"
    "                        device float *smat_out [[buffer(2)]],\n"
    "                        device float *power_out [[buffer(3)]],\n"
    "                        device PhStat *st [[buffer(4)]],\n"
    "                        constant PhCircP &p [[buffer(5)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    bool sh_r = (p.mask & 2u) != 0u;\n"
    "    bool casc = (p.mask & 4u) != 0u;\n"
    "    bool has_pwr = (p.mask & 16u) != 0u;\n"
    "    threadgroup float4 s_rng[64];\n"
    "    if (sh_r && tid < p.N) {\n"
    "        uint o = tid * 4u;\n"
    "        s_rng[tid] = float4(ring_in[o], ring_in[o + 1u], ring_in[o + 2u], ring_in[o + 3u]);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    if (gid >= span) return;\n"
    "    uint b = p.b_start + gid;\n"
    "    float lam = sweep_in[b];\n"
    "    float2 acc = float2(1.0f, 0.0f);\n"
    "    for (uint q = 0u; q < p.N; q++) {\n"
    "        float4 rp = sh_r ? s_rng[q] : float4(ring_in[(b * p.N + q) * 4u], ring_in[(b * p.N + q) * 4u + 1u], ring_in[(b * p.N + q) * 4u + 2u], ring_in[(b * p.N + q) * 4u + 3u]);\n"
    "        float2 th, dr;\n"
    "        eval_ring_gpu(lam, rp, th, dr);\n"
    "        if (casc) { acc = cmul(acc, th); th = acc; }\n"
    "        if (!isfinite(th.x) || !isfinite(th.y) || !isfinite(dr.x) || !isfinite(dr.y)) { st_set(st, ST_NONFIN); return; }\n"
    "        uint so = (b * p.N + q) * 4u;\n"
    "        smat_out[so + 0u] = th.x; smat_out[so + 1u] = th.y;\n"
    "        smat_out[so + 2u] = dr.x; smat_out[so + 3u] = dr.y;\n"
    "        if (has_pwr) {\n"
    "            float p0 = cabs2(th), p1 = cabs2(dr);\n"
    "            if (!isfinite(p0) || !isfinite(p1)) { st_set(st, ST_NONFIN); return; }\n"
    "            uint po = (b * p.N + q) * 2u;\n"
    "            power_out[po + 0u] = p0; power_out[po + 1u] = p1;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_circ_kerr(device const float *sweep_in [[buffer(0)]],\n"
    "                        device const float *drive_in [[buffer(1)]],\n"
    "                        device float *smat_out [[buffer(2)]],\n"
    "                        device float *power_out [[buffer(3)]],\n"
    "                        device PhStat *st [[buffer(4)]],\n"
    "                        constant PhCircP &p [[buffer(5)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    if (st_has_err(st)) return;\n"
    "    uint total = (p.b_end - p.b_start) * p.N;\n"
    "    if (gid >= total) return;\n"
    "    uint b = p.b_start + (gid / p.N);\n"
    "    uint q = gid % p.N;\n"
    "    float delta = sweep_in[b * 4u + 0u], gamma = sweep_in[b * 4u + 1u];\n"
    "    float kappa = sweep_in[b * 4u + 2u], gk = sweep_in[b * 4u + 3u];\n"
    "    float sqk = sqrt(kappa), dt = p.dt;\n"
    "    uint doff = (b * p.N + q) * 4u;\n"
    "    float2 a = float2(drive_in[doff + 0u], drive_in[doff + 1u]);\n"
    "    float2 sinv = float2(drive_in[doff + 2u], drive_in[doff + 3u]);\n"
    "    float2 drv = sinv * sqk;\n"
    "    float c6 = dt / 6.0f;\n"
    "    for (uint s = 0u; s < p.n_steps; s++) {\n"
    "        float om1 = delta - ((gk != 0.0f) ? (gk * cabs2(a)) : 0.0f);\n"
    "        float2 k1 = float2(fma(-gamma, a.x, -om1 * a.y), fma(om1, a.x, -gamma * a.y)) + drv;\n"
    "        float2 a2 = fma(float2(0.5f * dt), k1, a);\n"
    "        float om2 = delta - ((gk != 0.0f) ? (gk * cabs2(a2)) : 0.0f);\n"
    "        float2 k2 = float2(fma(-gamma, a2.x, -om2 * a2.y), fma(om2, a2.x, -gamma * a2.y)) + drv;\n"
    "        float2 a3 = fma(float2(0.5f * dt), k2, a);\n"
    "        float om3 = delta - ((gk != 0.0f) ? (gk * cabs2(a3)) : 0.0f);\n"
    "        float2 k3 = float2(fma(-gamma, a3.x, -om3 * a3.y), fma(om3, a3.x, -gamma * a3.y)) + drv;\n"
    "        float2 a4 = fma(float2(dt), k3, a);\n"
    "        float om4 = delta - ((gk != 0.0f) ? (gk * cabs2(a4)) : 0.0f);\n"
    "        float2 k4 = float2(fma(-gamma, a4.x, -om4 * a4.y), fma(om4, a4.x, -gamma * a4.y)) + drv;\n"
    "        a += c6 * (k1 + 2.0f * k2 + 2.0f * k3 + k4);\n"
    "    }\n"
    "    float2 sout = sinv - a * sqk;\n"
    "    if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(sout.x) || !isfinite(sout.y)) {\n"
    "        st_set(st, ST_NONFIN);\n"
    "        return;\n"
    "    }\n"
    "    smat_out[doff + 0u] = a.x; smat_out[doff + 1u] = a.y;\n"
    "    smat_out[doff + 2u] = sout.x; smat_out[doff + 3u] = sout.y;\n"
    "    if ((p.mask & 16u) != 0u) {\n"
    "        uint po = (b * p.N + q) * 2u;\n"
    "        power_out[po + 0u] = cabs2(a); power_out[po + 1u] = cabs2(sout);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 8-sweeps-per-TG (4 simdgroups x 2 sweeps/SG, 16T/sweep) zero-SRAM zero-barrier pure-register Clements MZI (+ Ring) engine (N <= 16)\n"
    "kernel void k_circ_mzi_sg16(device const float *sweep_in [[buffer(0)]],\n"
    "                            device const float *mzi_in [[buffer(1)]],\n"
    "                            device const float *drive_in [[buffer(2)]],\n"
    "                            device const float *ring_in [[buffer(3)]],\n"
    "                            device float *smat_out [[buffer(4)]],\n"
    "                            device float *power_out [[buffer(5)]],\n"
    "                            device PhStat *st [[buffer(6)]],\n"
    "                            constant PhCircP &p [[buffer(7)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    if (simd_broadcast(st_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
    "    uint sg_id = tid >> 5u;\n"
    "    uint sl = tid & 31u;\n"
    "    uint sub = sl >> 4u;\n"
    "    uint col = sl & 15u;\n"
    "    uint base = sub << 4u;\n"
    "    uint b = p.b_start + tgid * 8u + sg_id * 2u + sub;\n"
    "    bool active = (b < p.b_end);\n"
    "    uint N = p.N;\n"
    "    bool sh_m = (p.mask & 1u) != 0u;\n"
    "    bool sh_r = (p.mask & 2u) != 0u;\n"
    "    bool has_drv = (p.mask & 8u) != 0u;\n"
    "    bool has_pwr = (p.mask & 16u) != 0u;\n"
    "    bool do_ring = (p.kind == 3u);\n"
    "    float lam = active ? sweep_in[b] : 1.0f;\n"
    "    float dlam = lam - p.lambda_ref;\n"
    "    uint mb = sh_m ? 0u : ((active ? b : p.b_start) * p.n_mzi);\n"
    "\n"
    "    float2 c0  = (col ==  0u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c1  = (col ==  1u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c2  = (col ==  2u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c3  = (col ==  3u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c4  = (col ==  4u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c5  = (col ==  5u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c6  = (col ==  6u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c7  = (col ==  7u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c8  = (col ==  8u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c9  = (col ==  9u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c10 = (col == 10u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c11 = (col == 11u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c12 = (col == 12u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c13 = (col == 13u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c14 = (col == 14u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "    float2 c15 = (col == 15u) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "\n"
    "    #define PH_MZI_ROT(U, V, PR) do { \\\n"
    "        uint src = base + (PR); \\\n"
    "        float2 t00 = float2(simd_shuffle(my_t00.x, src), simd_shuffle(my_t00.y, src)); \\\n"
    "        float  t01 = simd_shuffle(my_t01, src); \\\n"
    "        float2 t10 = float2(simd_shuffle(my_t10.x, src), simd_shuffle(my_t10.y, src)); \\\n"
    "        float  t11 = simd_shuffle(my_t11, src); \\\n"
    "        float2 uu = (U), vv = (V); \\\n"
    "        (U) = cmul(t00, uu) + t01 * vv; \\\n"
    "        (V) = cmul(t10, uu) + t11 * vv; \\\n"
    "    } while (0)\n"
    "\n"
    "    uint mzi_off = 0u;\n"
    "    for (uint lay = 0u; lay < N; lay++) {\n"
    "        uint start = lay & 1u;\n"
    "        uint np = (N - start) >> 1u;\n"
    "        float2 my_t00 = float2(0.0f), my_t10 = float2(0.0f);\n"
    "        float my_t01 = 0.0f, my_t11 = 0.0f;\n"
    "        if (active && col < np) {\n"
    "            uint o = (mb + mzi_off + col) * 4u;\n"
    "            float th0 = mzi_in[o], ph = mzi_in[o + 1u], dsp = mzi_in[o + 2u], eta = mzi_in[o + 3u];\n"
    "            float th = th0 + ((dsp != 0.0f) ? (dsp * dlam) : 0.0f);\n"
    "            float cth_v, cph_v;\n"
    "            float sth_v = sincos(0.5f * th, cth_v);\n"
    "            float sph_v = sincos(ph, cph_v);\n"
    "            float cth = eta * cth_v, sth = eta * sth_v;\n"
    "            my_t00 = float2(cth * cph_v, cth * sph_v);\n"
    "            my_t01 = -sth;\n"
    "            my_t10 = float2(sth * cph_v, sth * sph_v);\n"
    "            my_t11 = cth;\n"
    "        }\n"
    "        if (start == 0u) {\n"
    "            if (np > 0u) PH_MZI_ROT(c0,  c1,  0u);\n"
    "            if (np > 1u) PH_MZI_ROT(c2,  c3,  1u);\n"
    "            if (np > 2u) PH_MZI_ROT(c4,  c5,  2u);\n"
    "            if (np > 3u) PH_MZI_ROT(c6,  c7,  3u);\n"
    "            if (np > 4u) PH_MZI_ROT(c8,  c9,  4u);\n"
    "            if (np > 5u) PH_MZI_ROT(c10, c11, 5u);\n"
    "            if (np > 6u) PH_MZI_ROT(c12, c13, 6u);\n"
    "            if (np > 7u) PH_MZI_ROT(c14, c15, 7u);\n"
    "        } else {\n"
    "            if (np > 0u) PH_MZI_ROT(c1,  c2,  0u);\n"
    "            if (np > 1u) PH_MZI_ROT(c3,  c4,  1u);\n"
    "            if (np > 2u) PH_MZI_ROT(c5,  c6,  2u);\n"
    "            if (np > 3u) PH_MZI_ROT(c7,  c8,  3u);\n"
    "            if (np > 4u) PH_MZI_ROT(c9,  c10, 4u);\n"
    "            if (np > 5u) PH_MZI_ROT(c11, c12, 5u);\n"
    "            if (np > 6u) PH_MZI_ROT(c13, c14, 6u);\n"
    "        }\n"
    "        mzi_off += np;\n"
    "    }\n"
    "    #undef PH_MZI_ROT\n"
    "\n"
    "    float2 my_rs = float2(1.0f, 0.0f);\n"
    "    float my_drT = 0.0f;\n"
    "    if (active && col < N) {\n"
    "        if (has_drv) {\n"
    "            uint db = sh_m ? 0u : (b * N);\n"
    "            float a = drive_in[db + col];\n"
    "            float ca; float sa = sincos(a, ca);\n"
    "            my_rs = float2(ca, sa);\n"
    "        }\n"
    "        if (do_ring) {\n"
    "            uint rb = sh_r ? 0u : (b * N);\n"
    "            uint ro = (rb + col) * 4u;\n"
    "            float4 rp = float4(ring_in[ro], ring_in[ro + 1u], ring_in[ro + 2u], ring_in[ro + 3u]);\n"
    "            float2 th, dr;\n"
    "            eval_ring_gpu(lam, rp, th, dr);\n"
    "            my_rs = cmul(my_rs, th);\n"
    "            my_drT = cabs2(dr);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    float cn2 = 0.0f;\n"
    "    bool bad = false;\n"
    "    uint sbase = (active ? b : p.b_start) * N * N;\n"
    "    #define PH_MZI_OUT(CVAL, R) do { \\\n"
    "        if (N > (R)) { \\\n"
    "            float2 vv = (CVAL); \\\n"
    "            if (has_drv || do_ring) { \\\n"
    "                uint src = base + (R); \\\n"
    "                float2 rs = float2(simd_shuffle(my_rs.x, src), simd_shuffle(my_rs.y, src)); \\\n"
    "                vv = cmul(rs, vv); \\\n"
    "            } \\\n"
    "            if (active && col < N) { \\\n"
    "                if (!isfinite(vv.x) || !isfinite(vv.y)) bad = true; \\\n"
    "                else { \\\n"
    "                    uint o = (sbase + (R) * N + col) * 2u; \\\n"
    "                    smat_out[o] = vv.x; smat_out[o + 1u] = vv.y; \\\n"
    "                    cn2 += cabs2(vv); \\\n"
    "                } \\\n"
    "            } \\\n"
    "        } \\\n"
    "    } while (0)\n"
    "    PH_MZI_OUT(c0,  0u); PH_MZI_OUT(c1,  1u); PH_MZI_OUT(c2,  2u); PH_MZI_OUT(c3,  3u);\n"
    "    PH_MZI_OUT(c4,  4u); PH_MZI_OUT(c5,  5u); PH_MZI_OUT(c6,  6u); PH_MZI_OUT(c7,  7u);\n"
    "    PH_MZI_OUT(c8,  8u); PH_MZI_OUT(c9,  9u); PH_MZI_OUT(c10, 10u); PH_MZI_OUT(c11, 11u);\n"
    "    PH_MZI_OUT(c12, 12u); PH_MZI_OUT(c13, 13u); PH_MZI_OUT(c14, 14u); PH_MZI_OUT(c15, 15u);\n"
    "    #undef PH_MZI_OUT\n"
    "    if (active && col < N) {\n"
    "        if (bad || (has_pwr && (!isfinite(cn2) || !isfinite(my_drT)))) st_set(st, ST_NONFIN);\n"
    "        if (has_pwr) {\n"
    "            uint po = (b * N + col) * 2u;\n"
    "            power_out[po + 0u] = cn2; power_out[po + 1u] = my_drT;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 1-simdgroup (32T) TG-SRAM Clements MZI (+ Ring) engine (17 <= N <= 32)\n"
    "kernel void k_circ_mzi_sg32(device const float *sweep_in [[buffer(0)]],\n"
    "                            device const float *mzi_in [[buffer(1)]],\n"
    "                            device const float *drive_in [[buffer(2)]],\n"
    "                            device const float *ring_in [[buffer(3)]],\n"
    "                            device float *smat_out [[buffer(4)]],\n"
    "                            device float *power_out [[buffer(5)]],\n"
    "                            device PhStat *st [[buffer(6)]],\n"
    "                            constant PhCircP &p [[buffer(7)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    if (simd_broadcast(st_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N;\n"
    "    bool sh_m = (p.mask & 1u) != 0u;\n"
    "    bool sh_r = (p.mask & 2u) != 0u;\n"
    "    bool has_drv = (p.mask & 8u) != 0u;\n"
    "    bool has_pwr = (p.mask & 16u) != 0u;\n"
    "    bool do_ring = (p.kind == 3u);\n"
    "    float lam = sweep_in[b], dlam = lam - p.lambda_ref;\n"
    "    uint mb = sh_m ? 0u : (b * p.n_mzi);\n"
    "\n"
    "    threadgroup float2 s_S[32u * 32u];\n"
    "    for (uint r = 0u; r < N; r++) s_S[r * 32u + tid] = (r == tid) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "\n"
    "    uint mzi_off = 0u;\n"
    "    for (uint lay = 0u; lay < N; lay++) {\n"
    "        uint start = lay & 1u;\n"
    "        uint np = (N - start) >> 1u;\n"
    "        float2 my_t00 = float2(0.0f), my_t10 = float2(0.0f);\n"
    "        float my_t01 = 0.0f, my_t11 = 0.0f;\n"
    "        if (tid < np) {\n"
    "            uint o = (mb + mzi_off + tid) * 4u;\n"
    "            float th0 = mzi_in[o], ph = mzi_in[o + 1u], dsp = mzi_in[o + 2u], eta = mzi_in[o + 3u];\n"
    "            float th = th0 + ((dsp != 0.0f) ? (dsp * dlam) : 0.0f);\n"
    "            float cth_v, cph_v;\n"
    "            float sth_v = sincos(0.5f * th, cth_v);\n"
    "            float sph_v = sincos(ph, cph_v);\n"
    "            float cth = eta * cth_v, sth = eta * sth_v;\n"
    "            my_t00 = float2(cth * cph_v, cth * sph_v);\n"
    "            my_t01 = -sth;\n"
    "            my_t10 = float2(sth * cph_v, sth * sph_v);\n"
    "            my_t11 = cth;\n"
    "        }\n"
    "        for (uint pr = 0u; pr < np; pr++) {\n"
    "            float2 t00 = float2(simd_shuffle(my_t00.x, pr), simd_shuffle(my_t00.y, pr));\n"
    "            float  t01 = simd_shuffle(my_t01, pr);\n"
    "            float2 t10 = float2(simd_shuffle(my_t10.x, pr), simd_shuffle(my_t10.y, pr));\n"
    "            float  t11 = simd_shuffle(my_t11, pr);\n"
    "            uint r0 = start + pr * 2u;\n"
    "            float2 u = s_S[r0 * 32u + tid], v = s_S[(r0 + 1u) * 32u + tid];\n"
    "            s_S[r0 * 32u + tid]        = cmul(t00, u) + t01 * v;\n"
    "            s_S[(r0 + 1u) * 32u + tid] = cmul(t10, u) + t11 * v;\n"
    "        }\n"
    "        mzi_off += np;\n"
    "    }\n"
    "\n"
    "    // Parallel output diagonal phase screen + optional microring filter bank\n"
    "    float2 my_rs = float2(1.0f, 0.0f);\n"
    "    float my_drT = 0.0f;\n"
    "    if (tid < N) {\n"
    "        if (has_drv) {\n"
    "            uint db = sh_m ? 0u : (b * N);\n"
    "            float a = drive_in[db + tid];\n"
    "            float ca; float sa = sincos(a, ca);\n"
    "            my_rs = float2(ca, sa);\n"
    "        }\n"
    "        if (do_ring) {\n"
    "            uint rb = sh_r ? 0u : (b * N);\n"
    "            uint ro = (rb + tid) * 4u;\n"
    "            float4 rp = float4(ring_in[ro], ring_in[ro + 1u], ring_in[ro + 2u], ring_in[ro + 3u]);\n"
    "            float2 th, dr;\n"
    "            eval_ring_gpu(lam, rp, th, dr);\n"
    "            my_rs = cmul(my_rs, th);\n"
    "            my_drT = cabs2(dr);\n"
    "        }\n"
    "    }\n"
    "    if (has_drv || do_ring) {\n"
    "        for (uint r = 0u; r < N; r++) {\n"
    "            float2 rs = float2(simd_shuffle(my_rs.x, r), simd_shuffle(my_rs.y, r));\n"
    "            s_S[r * 32u + tid] = cmul(rs, s_S[r * 32u + tid]);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    if (tid < N) {\n"
    "        float cn2 = 0.0f;\n"
    "        bool bad = false;\n"
    "        uint sbase = b * N * N;\n"
    "        for (uint r = 0u; r < N; r++) {\n"
    "            float2 v = s_S[r * 32u + tid];\n"
    "            if (!isfinite(v.x) || !isfinite(v.y)) { bad = true; break; }\n"
    "            uint o = (sbase + r * N + tid) * 2u;\n"
    "            smat_out[o] = v.x; smat_out[o + 1u] = v.y;\n"
    "            cn2 += cabs2(v);\n"
    "        }\n"
    "        if (bad || (has_pwr && (!isfinite(cn2) || !isfinite(my_drT)))) st_set(st, ST_NONFIN);\n"
    "        if (has_pwr) {\n"
    "            uint po = (b * N + tid) * 2u;\n"
    "            power_out[po + 0u] = cn2; power_out[po + 1u] = my_drT;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2-simdgroup (64T) Clements MZI (+ Ring) engine (33 <= N <= 64)\n"
    "kernel void k_circ_mzi_tg64(device const float *sweep_in [[buffer(0)]],\n"
    "                            device const float *mzi_in [[buffer(1)]],\n"
    "                            device const float *drive_in [[buffer(2)]],\n"
    "                            device const float *ring_in [[buffer(3)]],\n"
    "                            device float *smat_out [[buffer(4)]],\n"
    "                            device float *power_out [[buffer(5)]],\n"
    "                            device PhStat *st [[buffer(6)]],\n"
    "                            constant PhCircP &p [[buffer(7)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tgid;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N;\n"
    "    bool sh_m = (p.mask & 1u) != 0u;\n"
    "    bool sh_r = (p.mask & 2u) != 0u;\n"
    "    bool has_drv = (p.mask & 8u) != 0u;\n"
    "    bool has_pwr = (p.mask & 16u) != 0u;\n"
    "    bool do_ring = (p.kind == 3u);\n"
    "    float lam = sweep_in[b], dlam = lam - p.lambda_ref;\n"
    "    uint mb = sh_m ? 0u : (b * p.n_mzi);\n"
    "\n"
    "    threadgroup float2 s_t00[32], s_t10[32], s_rs[64];\n"
    "    threadgroup float  s_t01[32], s_t11[32];\n"
    "    float2 col[64];\n"
    "    for (uint r = 0u; r < N; r++) col[r] = (r == tid) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
    "\n"
    "    uint mzi_off = 0u;\n"
    "    for (uint lay = 0u; lay < N; lay++) {\n"
    "        uint start = lay & 1u;\n"
    "        uint np = (N - start) >> 1u;\n"
    "        if (tid < np) {\n"
    "            uint o = (mb + mzi_off + tid) * 4u;\n"
    "            float th0 = mzi_in[o], ph = mzi_in[o + 1u], dsp = mzi_in[o + 2u], eta = mzi_in[o + 3u];\n"
    "            float th = th0 + ((dsp != 0.0f) ? (dsp * dlam) : 0.0f);\n"
    "            float cth_v, cph_v;\n"
    "            float sth_v = sincos(0.5f * th, cth_v);\n"
    "            float sph_v = sincos(ph, cph_v);\n"
    "            float cth = eta * cth_v, sth = eta * sth_v;\n"
    "            s_t00[tid] = float2(cth * cph_v, cth * sph_v);\n"
    "            s_t01[tid] = -sth;\n"
    "            s_t10[tid] = float2(sth * cph_v, sth * sph_v);\n"
    "            s_t11[tid] = cth;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid < N) {\n"
    "            for (uint pr = 0u; pr < np; pr++) {\n"
    "                uint r0 = start + pr * 2u;\n"
    "                float2 u = col[r0], v = col[r0 + 1u];\n"
    "                col[r0]      = cmul(s_t00[pr], u) + s_t01[pr] * v;\n"
    "                col[r0 + 1u] = cmul(s_t10[pr], u) + s_t11[pr] * v;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        mzi_off += np;\n"
    "    }\n"
    "\n"
    "    float my_drT = 0.0f;\n"
    "    if (tid < N) {\n"
    "        float2 rs = float2(1.0f, 0.0f);\n"
    "        if (has_drv) {\n"
    "            uint db = sh_m ? 0u : (b * N);\n"
    "            float a = drive_in[db + tid];\n"
    "            rs = float2(cos(a), sin(a));\n"
    "        }\n"
    "        if (do_ring) {\n"
    "            uint rb = sh_r ? 0u : (b * N);\n"
    "            uint ro = (rb + tid) * 4u;\n"
    "            float4 rp = float4(ring_in[ro], ring_in[ro + 1u], ring_in[ro + 2u], ring_in[ro + 3u]);\n"
    "            float2 th, dr;\n"
    "            eval_ring_gpu(lam, rp, th, dr);\n"
    "            rs = cmul(rs, th);\n"
    "            my_drT = cabs2(dr);\n"
    "        }\n"
    "        s_rs[tid] = rs;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < N) {\n"
    "        float cn2 = 0.0f; bool bad = false;\n"
    "        uint sbase = b * N * N;\n"
    "        for (uint r = 0u; r < N; r++) {\n"
    "            float2 v = (has_drv || do_ring) ? cmul(s_rs[r], col[r]) : col[r];\n"
    "            if (!isfinite(v.x) || !isfinite(v.y)) { bad = true; break; }\n"
    "            uint o = (sbase + r * N + tid) * 2u;\n"
    "            smat_out[o] = v.x; smat_out[o + 1u] = v.y;\n"
    "            cn2 += cabs2(v);\n"
    "        }\n"
    "        if (bad || (has_pwr && (!isfinite(cn2) || !isfinite(my_drT)))) st_set(st, ST_NONFIN);\n"
    "        if (has_pwr) {\n"
    "            uint po = (b * N + tid) * 2u;\n"
    "            power_out[po + 0u] = cn2; power_out[po + 1u] = my_drT;\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Pipeline Cache, Shared-Event Scratch Pool, & Adaptive HETERO State
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY_F32,
    K_TMM_VAL,
    K_TMM_SOLVE,
    K_MODE_SCAN_N,
    K_MODE_SETUP,
    K_MODE_INIT,
    K_MODE_BLOCK_AP,
    K_MODE_GRAM,
    K_MODE_GRAM_FACTOR,
    K_MODE_LINCOMB,
    K_MODE_RR_EIG,
    K_MODE_ROTATE,
    K_MODE_PCG_INIT,
    K_MODE_PCG_CHECK,
    K_MODE_PCG_ALPHA,
    K_MODE_PCG_UPD,
    K_MODE_PCG_BETA,
    K_MODE_PCG_P,
    K_MODE_PCG_FUSED,
    K_MODE_FINALIZE,
    K_BPM_VAL,
    K_BPM_SG32,
    K_BPM_TG64,
    K_BPM_GEN,
    K_NLSE_VAL,
    K_NLSE_TG,
    K_NLSE_GEN,
    K_PWE_VAL,
    K_PWE_SG32,
    K_PWE_TG64,
    K_PWE_GEN,
    K_CIRC_VAL,
    K_CIRC_RING,
    K_CIRC_KERR,
    K_CIRC_MZI_SG16,
    K_CIRC_MZI_SG32,
    K_CIRC_MZI_TG64,
    K_COUNT
};

static const char *const k_ph_fn_names[K_COUNT] = {
    "k_zero_u32",      "k_summary_f32",   "k_tmm_val",       "k_tmm_solve",
    "k_mode_scan_n",   "k_mode_setup",    "k_mode_init",     "k_mode_block_ap",
    "k_mode_gram",     "k_mode_gram_factor", "k_mode_lincomb", "k_mode_rr_eig",
    "k_mode_rotate",   "k_mode_pcg_init", "k_mode_pcg_check", "k_mode_pcg_alpha",
    "k_mode_pcg_upd",  "k_mode_pcg_beta", "k_mode_pcg_p",    "k_mode_pcg_fused",
    "k_mode_finalize",
    "k_bpm_val",       "k_bpm_sg32",      "k_bpm_tg64",      "k_bpm_gen",
    "k_nlse_val",      "k_nlse_tg",       "k_nlse_gen",      "k_pwe_val",
    "k_pwe_sg32",      "k_pwe_tg64",      "k_pwe_gen",       "k_circ_val",
    "k_circ_ring",     "k_circ_kerr",     "k_circ_mzi_sg16", "k_circ_mzi_sg32",
    "k_circ_mzi_tg64",
};

typedef struct ph_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct ph_gpu_cache *next;
} ph_gpu_cache;

static pthread_mutex_t g_ph_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static ph_gpu_cache *g_ph_cache_head = NULL;

static ph_gpu_cache *get_ph_gpu_cache(id<MTLDevice> dev, char *msg,
                                      size_t msg_sz)
{
    uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_ph_cache_lock);
    for (ph_gpu_cache *c = g_ph_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == rid) {
            pthread_mutex_unlock(&g_ph_cache_lock);
            return c;
        }
    }
    pthread_mutex_unlock(&g_ph_cache_lock);

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:96000u];
        [src appendString:[NSString stringWithUTF8String:k_ph_msl_part1]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_ph_msl_part2]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_ph_msl_part3]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_ph_msl_part4]];

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            set_msg(msg, msg_sz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "Metal shader compile failed");
            return NULL;
        }
        ph_gpu_cache *nc = (ph_gpu_cache *)calloc(1u, sizeof(ph_gpu_cache));
        if (nc == NULL) {
            set_msg(msg, msg_sz, "out of memory");
            return NULL;
        }
        nc->registry_id = rid;
        for (int k = 0; k < K_COUNT; k++) {
            NSString *fn_name =
                [NSString stringWithUTF8String:k_ph_fn_names[k]];
            id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
            if (fn == nil) {
                set_msg(msg, msg_sz, "missing Metal kernel function");
                for (int j = 0; j < k; j++) nc->pso[j] = nil;
                free(nc);
                return NULL;
            }
            NSError *perr = nil;
            id<MTLComputePipelineState> pso =
                [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (pso == nil) {
                set_msg(msg, msg_sz,
                        perr != nil ? perr.localizedDescription.UTF8String
                                    : "Metal PSO compile failed");
                for (int j = 0; j < k; j++) nc->pso[j] = nil;
                free(nc);
                return NULL;
            }
            nc->pso[k] = pso;
        }

        pthread_mutex_lock(&g_ph_cache_lock);
        for (ph_gpu_cache *c = g_ph_cache_head; c != NULL; c = c->next) {
            if (c->registry_id == rid) {
                pthread_mutex_unlock(&g_ph_cache_lock);
                for (int j = 0; j < K_COUNT; j++) nc->pso[j] = nil;
                free(nc);
                return c;
            }
        }
        nc->next = g_ph_cache_head;
        g_ph_cache_head = nc;
        pthread_mutex_unlock(&g_ph_cache_lock);
        return nc;
    }
}

static inline int pso_fits(const ph_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const ph_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k].threadExecutionWidth == 32u &&
           c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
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
    SC_11,
    SC_12,
    SC_DUMMY,
    SC_PRIV_N
};
enum { SH_STAT = 0, SH_RAMAN, SH_N };

@interface BmPhScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_PRIV_N];
    id<MTLBuffer> _sh[SH_N];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmPhScratch
@end

typedef struct ph_need {
    size_t priv[SC_PRIV_N];
    size_t sh[SH_N];
} ph_need;

static int sc_prepare(BmPhScratch *sc, id<MTLDevice> dev, const ph_need *need)
{
    size_t tot = 0u;
    for (int i = 0; i < SC_PRIV_N; i++) {
        if (need->priv[i] > (size_t)UINT32_MAX) return 0;
        if (need->priv[i] > PH_SCRATCH_MAX_TOTAL - tot) return 0;
        tot += need->priv[i];
    }
    for (int i = 0; i < SH_N; i++) {
        if (need->sh[i] > (size_t)UINT32_MAX) return 0;
        if (need->sh[i] > PH_SCRATCH_MAX_TOTAL - tot) return 0;
        tot += need->sh[i];
    }
    for (int i = 0; i < SC_PRIV_N; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (sc->_priv[i] == nil || sc->_priv[i].length < req) {
            size_t len = req < 64u ? 64u : req;
            id<MTLBuffer> b =
                [dev newBufferWithLength:len
                                 options:MTLResourceStorageModePrivate];
            if (b == nil) return 0;
            sc->_priv[i] = b;
        }
    }
    for (int i = 0; i < SH_N; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (sc->_sh[i] == nil || sc->_sh[i].length < req) {
            size_t len = req < 64u ? 64u : req;
            id<MTLBuffer> b =
                [dev newBufferWithLength:len
                                 options:MTLResourceStorageModeShared];
            if (b == nil) return 0;
            sc->_sh[i] = b;
        }
    }
    return 1;
}

@interface BmPhScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPhScratch *> *_slots;
}
- (BmPhScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPhScratch *)slot;
@end

@implementation BmPhScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [NSMutableArray arrayWithCapacity:PH_POOL_KEEP];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmPhScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = 0u; i < _slots.count; i++) {
        BmPhScratch *s = _slots[i];
        if (s.doneEvent.signaledValue >= s.doneSig) {
            [_slots removeObjectAtIndex:i];
            pthread_mutex_unlock(&_lock);
            return s;
        }
    }
    pthread_mutex_unlock(&_lock);
    BmPhScratch *ns = [[BmPhScratch alloc] init];
    if (ns == nil) return nil;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    ns.doneEvent = ev;
    ns.doneSig = 0ull;
    return ns;
}
- (void)recycle:(BmPhScratch *)slot
{
    if (slot == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < PH_POOL_KEEP) {
        [_slots addObject:slot];
    } else {
        for (NSUInteger i = 0u; i < _slots.count; i++) {
            BmPhScratch *s = _slots[i];
            if (s.doneEvent.signaledValue >= s.doneSig) {
                [_slots replaceObjectAtIndex:i withObject:slot];
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

enum {
    PHOP_TMM = 0,
    PHOP_NLSE = 1,
    PHOP_PWE = 2,
    PHOP_CIRCUIT = 3,
    PHOP_COUNT = 4
};

#define PH_HETERO_SLOTS 8u

typedef struct ph_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} ph_hetero_track;

struct bm_gpu_photonics {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    ph_gpu_cache *cache;
    BmPhScratchPool *pool;
    bm_photonics_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    ph_hetero_track tracks[PHOP_COUNT][PH_HETERO_SLOTS];
    uint32_t next_evict[PHOP_COUNT];
};

static pthread_mutex_t g_photonics_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static ph_gpu_cache *lazy_cache_build(bm_gpu_photonics *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    ph_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_photonics_build_lock);
    if (c->cache == NULL) {
        ph_gpu_cache *built = get_ph_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    ph_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_photonics_build_lock);
    return out;
}

static ph_gpu_cache *lazy_cache_get(const bm_gpu_photonics *ctx_in)
{
    return lazy_cache_build((bm_gpu_photonics *)ctx_in, NULL, 0u);
}

static inline uint64_t ph_shape_key(uint32_t op, uint64_t a, uint64_t b,
                                    uint64_t c, uint64_t d)
{
    uint64_t h = ((uint64_t)op + 1ull) * 0x9E3779B97F4A7C15ull;
    h ^= a * 0xBF58476D1CE4E5B9ull;
    h ^= (b + 0x94D049BB133111EBull + (h << 6) + (h >> 2));
    h ^= (c + 0x517CC1B727220A95ull + (h << 6) + (h >> 2));
    h ^= (d + 0xD6E8FEB86659FD93ull + (h << 6) + (h >> 2));
    h ^= h >> 31;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static ph_hetero_track *hetero_find_locked(bm_gpu_photonics *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < PH_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % PH_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    ph_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_photonics *ctx, uint32_t op,
                                 uint64_t key, double init_frac,
                                 int *is_probe_out, int *force_int_out)
{
    *is_probe_out = 0;
    *force_int_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        *force_int_out = 1;
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    ph_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls == 0u || tr->calls == 1u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        f = init_frac;
    } else if (tr->calls == 2u && (f >= 0.20 || tr->gpu_alone_ns <= 0.0)) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 3u && tr->gpu_alone_ns > 0.0 &&
               tr->gpu_alone_ns < 2000000.0 &&
               tr->cpu_rate >= 0.35 * tr->gpu_rate && f < 0.70) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (tr->calls == 3u && tr->gpu_alone_ns <= 0.0 && f >= 0.50) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 3u && f > 0.0 && f < 1.0) {
        *is_probe_out = 1;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0) f = PH_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == PH_HETERO_ALONE_TICK && f >= 0.50 && f < 1.0) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_photonics *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac,
                          int gpu_shadowed)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    ph_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (PH_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
    // Ignore cold first-dispatch clock wake-up so cold GPU latency never poisons rates.
    if (tr->calls == 1u) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = (tr->calls <= PH_HETERO_CAL_CALLS ||
                            tr->gpu_rate <= 0.0)
                               ? r
                               : (1.0 - PH_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     PH_HETERO_RATE_ALPHA * r;
            if (tr->cpu_rate > 0.0 && tr->calls <= PH_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < PH_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > PH_HETERO_MAX_FRAC) nf = 1.0;
                tr->frac = nf;
            }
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
            tr->cpu_rate = (tr->calls <= PH_HETERO_CAL_CALLS ||
                            tr->cpu_rate <= 0.0)
                               ? r
                               : (1.0 - PH_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     PH_HETERO_RATE_ALPHA * r;
            if (tr->gpu_rate > 0.0 && tr->calls <= PH_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < PH_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > PH_HETERO_MAX_FRAC) nf = 1.0;
                tr->frac = nf;
            }
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (g_items > 0u && c_items > 0u && g_ns > 0.0 && c_ns > 0.0) {
        double gr = (double)g_items / g_ns;
        double cr = (double)c_items / c_ns;
        if (!gpu_shadowed) {
            if (tr->gpu_rate <= 0.0 || tr->calls <= PH_HETERO_CAL_CALLS ||
                gr > tr->gpu_rate * PH_HETERO_SNAP_RATIO ||
                tr->gpu_rate > gr * PH_HETERO_SNAP_RATIO) {
                tr->gpu_rate = gr;
            } else {
                tr->gpu_rate = (1.0 - PH_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               PH_HETERO_RATE_ALPHA * gr;
            }
        } else {
            // GPU finished before CPU and hardware timestamps were not yet
            // published, so true GPU rate is strictly above g_items / c_ns.
            double gr_lb = ((double)g_items / c_ns) * 1.25;
            if (gr_lb > tr->gpu_rate) tr->gpu_rate = gr_lb;
        }
        if (tr->cpu_rate <= 0.0 || tr->calls <= PH_HETERO_CAL_CALLS ||
            cr > tr->cpu_rate * PH_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * PH_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - PH_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           PH_HETERO_RATE_ALPHA * cr;
        }
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.05 &&
            nf > 0.70 && tr->calls >= 4u) {
            nf = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   wall_ns > tr->cpu_alone_ns * 1.05 && nf < 0.45 &&
                   tr->calls >= 4u) {
            nf = 0.0;
        } else {
            if (nf < PH_HETERO_MIN_FRAC) nf = 0.0;
            else if (nf > PH_HETERO_MAX_FRAC) nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= PH_HETERO_HYSTERESIS ||
            tr->calls <= PH_HETERO_CAL_CALLS || nf == 0.0 || nf == 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static uint32_t hetero_align_cut(uint32_t total, double frac, uint64_t step,
                                 int force_interior)
{
    if (step == 0ull || step >= (uint64_t)total) {
        return frac >= 0.5 ? total : 0u;
    }
    if (!force_interior) {
        if (frac <= 0.0) return 0u;
        if (frac >= 1.0) return total;
    }
    uint64_t raw = (uint64_t)llround(frac * (double)total);
    uint64_t cut = ((raw + step / 2ull) / step) * step;
    if (cut == 0ull && (force_interior || frac > 0.0)) cut = step;
    if (cut >= (uint64_t)total && (force_interior || frac < 1.0)) {
        cut = (((uint64_t)total - 1ull) / step) * step;
    }
    return (uint32_t)cut;
}

// ---------------------------------------------------------------------------
// Lifecycle & Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_photonics_create(void *device, void *queue,
                                  bm_photonics_mode mode,
                                  bm_gpu_photonics **out, char *message,
                                  size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid photonics create argument");
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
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
            set_msg(message, message_size, "failed to create command queue");
            return BM_ERR_METAL;
        }
    } else if (q.device != dev) {
        set_msg(message, message_size, "command queue device mismatch");
        return BM_ERR_ARG;
    }
    BmPhScratchPool *pool = [[BmPhScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "failed to allocate scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_photonics *ctx =
        (bm_gpu_photonics *)calloc(1u, sizeof(bm_gpu_photonics));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory");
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
    if (mode != BM_PHOTONICS_CPU && mode != BM_PHOTONICS_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_photonics_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_photonics_free(bm_gpu_photonics *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_photonics_set_split(bm_gpu_photonics *ctx, float gpu_frac)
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
// Pillar 1 Public GPU & HETERO API: tmm
// ---------------------------------------------------------------------------

static bm_status tmm_validate_bufs(
    id<MTLDevice> dev, bm_photonics_buf sweep_in, bm_photonics_buf layer_nk_in,
    bm_photonics_buf layer_d_in, bm_photonics_buf rta_out,
    bm_photonics_buf amp_out, bm_photonics_buf group_delay_out,
    bm_photonics_buf summary, const bm_photonics_tmm_params *params,
    int *any_priv_out)
{
    uint32_t B = params->n_sweeps, L = params->n_layers;
    int sh_nk = (params->flags & BM_PHOTONICS_TMM_FLAG_SHARED_STACK) != 0u;
    int per_d = (params->flags & BM_PHOTONICS_TMM_FLAG_PER_SWEEP_THICK) != 0u;
    size_t nk_len = L > 0u ? (sh_nk ? 1u : (size_t)B) * L * 8u : 0u;
    size_t d_len = L > 0u ? (per_d ? (size_t)B : 1u) * L * 4u : 0u;

    id<MTLBuffer> b_sw = (__bridge id<MTLBuffer>)sweep_in.buf;
    id<MTLBuffer> b_nk = (__bridge id<MTLBuffer>)layer_nk_in.buf;
    id<MTLBuffer> b_ld = (__bridge id<MTLBuffer>)layer_d_in.buf;
    id<MTLBuffer> b_rt = (__bridge id<MTLBuffer>)rta_out.buf;
    id<MTLBuffer> b_am = (__bridge id<MTLBuffer>)amp_out.buf;
    id<MTLBuffer> b_gd = (__bridge id<MTLBuffer>)group_delay_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_sw, sweep_in.off, (size_t)B * 16u) ||
        !check_range(dev, b_rt, rta_out.off, (size_t)B * 16u)) {
        return BM_ERR_ARG;
    }
    if (L > 0u && (!check_range(dev, b_nk, layer_nk_in.off, nk_len) ||
                   !check_range(dev, b_ld, layer_d_in.off, d_len))) {
        return BM_ERR_ARG;
    }
    if (b_am != nil && !check_range(dev, b_am, amp_out.off, (size_t)B * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_gd != nil &&
        !check_range(dev, b_gd, group_delay_out.off, (size_t)B * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, PH_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const ph_mtl_range outs[] = {
        {b_rt, rta_out.off, (size_t)B * 16u},
        {b_am, amp_out.off, b_am != nil ? (size_t)B * 16u : 0u},
        {b_gd, group_delay_out.off, b_gd != nil ? (size_t)B * 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? PH_SUM_BYTES : 0u},
    };
    const ph_mtl_range ins[] = {
        {b_sw, sweep_in.off, (size_t)B * 16u},
        {b_nk, layer_nk_in.off, nk_len},
        {b_ld, layer_d_in.off, d_len},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_sw) ||
                        (L > 0u && (is_private_buf(b_nk) || is_private_buf(b_ld))) ||
                        is_private_buf(b_rt) || is_private_buf(b_am) ||
                        is_private_buf(b_gd) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status tmm_encode_range(
    bm_gpu_photonics *ctx, id<MTLCommandBuffer> cb, BmPhScratch *sc,
    bm_photonics_buf sweep_in, bm_photonics_buf layer_nk_in,
    bm_photonics_buf layer_d_in, bm_photonics_buf rta_out,
    bm_photonics_buf amp_out, bm_photonics_buf group_delay_out,
    bm_photonics_buf summary, const bm_photonics_tmm_params *params,
    uint32_t b0, uint32_t b1, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0;
    ph_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PhStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const ph_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_TMM_VAL, 256u) || !pso_fits(c, K_TMM_SOLVE, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(PhStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    PhTmmP tp;
    memset(&tp, 0, sizeof tp);
    tp.b_start = b0; tp.b_end = b1; tp.L = params->n_layers;
    tp.mask =
        ((params->flags & BM_PHOTONICS_TMM_FLAG_SHARED_STACK) != 0u ? 1u : 0u) |
        ((params->flags & BM_PHOTONICS_TMM_FLAG_PER_SWEEP_THICK) != 0u ? 2u : 0u) |
        (amp_out.buf != NULL ? 4u : 0u) |
        (group_delay_out.buf != NULL ? 8u : 0u);
    tp.n_sub = params->n_sub;
    tp.k_sub = params->k_sub;

    uint32_t val_tgs = div_up(span > params->n_layers ? span : params->n_layers, 256u);
    if (val_tgs == 0u) val_tgs = 1u;
    if (val_tgs > 256u) val_tgs = 256u;

    [enc setComputePipelineState:c->pso[K_TMM_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)sweep_in.buf offset:sweep_in.off atIndex:0];
    [enc setBuffer:(params->n_layers > 0u ? (__bridge id<MTLBuffer>)layer_nk_in.buf : dummy)
            offset:(params->n_layers > 0u ? layer_nk_in.off : 0u) atIndex:1];
    [enc setBuffer:(params->n_layers > 0u ? (__bridge id<MTLBuffer>)layer_d_in.buf : dummy)
            offset:(params->n_layers > 0u ? layer_d_in.off : 0u) atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:&tp length:sizeof tp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_TMM_SOLVE]];
    [enc setBuffer:(__bridge id<MTLBuffer>)sweep_in.buf offset:sweep_in.off atIndex:0];
    [enc setBuffer:(params->n_layers > 0u ? (__bridge id<MTLBuffer>)layer_nk_in.buf : dummy)
            offset:(params->n_layers > 0u ? layer_nk_in.off : 0u) atIndex:1];
    [enc setBuffer:(params->n_layers > 0u ? (__bridge id<MTLBuffer>)layer_d_in.buf : dummy)
            offset:(params->n_layers > 0u ? layer_d_in.off : 0u) atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)rta_out.buf offset:rta_out.off atIndex:3];
    [enc setBuffer:(amp_out.buf ? (__bridge id<MTLBuffer>)amp_out.buf : dummy)
            offset:(amp_out.buf ? amp_out.off : 0u) atIndex:4];
    [enc setBuffer:(group_delay_out.buf ? (__bridge id<MTLBuffer>)group_delay_out.buf : dummy)
            offset:(group_delay_out.buf ? group_delay_out.off : 0u) atIndex:5];
    [enc setBuffer:stat_buf offset:0 atIndex:6];
    [enc setBytes:&tp length:sizeof tp atIndex:7];
    size_t tmm_tg_b = (((size_t)(params->n_layers > 0u ? params->n_layers : 1u) * 12u) + 15u) & ~15u;
    [enc setThreadgroupMemoryLength:tmm_tg_b atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)span * 4u), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)rta_out.buf
                offset:rta_out.off + (size_t)b0 * 16u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_photonics_tmm_f32_encode(
    bm_gpu_photonics *ctx, void *cb_ptr, bm_photonics_buf sweep_in,
    bm_photonics_buf layer_nk_in, bm_photonics_buf layer_d_in,
    bm_photonics_buf rta_out, bm_photonics_buf amp_out,
    bm_photonics_buf group_delay_out, bm_photonics_buf summary,
    const bm_photonics_tmm_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_photonics_tmm_params_check(params);
    if (st != BM_OK) return st;
    st = tmm_validate_bufs(ctx->dev, sweep_in, layer_nk_in, layer_d_in, rta_out,
                           amp_out, group_delay_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = tmm_encode_range(ctx, cb, sc, sweep_in, layer_nk_in, layer_d_in,
                          rta_out, amp_out, group_delay_out, summary, params,
                          0u, params->n_sweeps, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_photonics_tmm_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf sweep_in,
    bm_photonics_buf layer_nk_in, bm_photonics_buf layer_d_in,
    bm_photonics_buf rta_out, bm_photonics_buf amp_out,
    bm_photonics_buf group_delay_out, const bm_photonics_tmm_params *params,
    bm_photonics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_photonics_tmm_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_photonics_buf null_b = {NULL, 0u};
    st = tmm_validate_bufs(ctx->dev, sweep_in, layer_nk_in, layer_d_in, rta_out,
                           amp_out, group_delay_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_photonics_mode eff = ctx->mode;
    if ((eff == BM_PHOTONICS_CPU || eff == BM_PHOTONICS_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->n_sweeps, L = params->n_layers;
    if (eff == BM_PHOTONICS_AUTO) {
        if (any_priv) eff = BM_PHOTONICS_GPU;
        else if (B >= 4096u && L >= 8u) eff = BM_PHOTONICS_HETERO;
        else if (B >= 1024u) eff = BM_PHOTONICS_GPU;
        else eff = BM_PHOTONICS_CPU;
    }

    const float *p_sw = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sweep_in.buf).contents + sweep_in.off);
    const float *p_nk = (!any_priv && L > 0u) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)layer_nk_in.buf).contents + layer_nk_in.off) : NULL;
    const float *p_ld = (!any_priv && L > 0u) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)layer_d_in.buf).contents + layer_d_in.off) : NULL;
    float *p_rt = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)rta_out.buf).contents + rta_out.off);
    float *p_am = (!any_priv && amp_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)amp_out.buf).contents + amp_out.off) : NULL;
    float *p_gd = (!any_priv && group_delay_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)group_delay_out.buf).contents + group_delay_out.off) : NULL;

    if (eff == BM_PHOTONICS_CPU) {
        return bm_cpu_photonics_tmm_f32(p_sw, p_nk, p_ld, p_rt, p_am, p_gd,
                                        params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.85;
    if (eff == BM_PHOTONICS_HETERO) {
        uint64_t step = cacheline_step_u64(16ull);
        if (group_delay_out.buf) step = lcm_u64(step, cacheline_step_u64(8ull));
        key = ph_shape_key(PHOP_TMM, B, L, params->flags,
                           (group_delay_out.buf ? 1ull : 0ull));
        double frac = hetero_choose_frac(ctx, PHOP_TMM, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_photonics_tmm_f32(p_sw, p_nk, p_ld, p_rt, p_am, p_gd,
                                          params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, PHOP_TMM, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = tmm_encode_range(ctx, cb, sc, sweep_in, layer_nk_in, layer_d_in,
                          rta_out, amp_out, group_delay_out, null_b, params,
                          0u, g_cnt, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_photonics_cpu_tmm_range(
            p_sw, p_nk, p_ld, p_rt, p_am, p_gd, params, g_cnt, B,
            info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
            info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > PH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    int have_hw_gpu_ns = 0;
    if (info != NULL || (eff == BM_PHOTONICS_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        gpu_ns = have_hw_gpu_ns ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    PhStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_PHOTONICS_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, PHOP_TMM, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && !have_hw_gpu_ns);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_rt, (size_t)g_cnt * 4u, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * 4.0));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2 Public GPU API: mode (Single-CB 2D FDFD Waveguide Eigenmodes)
// ---------------------------------------------------------------------------

static bm_status mode_validate_bufs(
    id<MTLDevice> dev, bm_photonics_buf n_in, bm_photonics_buf neff_out,
    bm_photonics_buf modes_out, bm_photonics_buf metrics_out,
    bm_photonics_buf summary, const bm_photonics_mode_params *params,
    int *any_priv_out)
{
    size_t nn = (size_t)params->nx * params->ny;
    uint32_t K = params->n_modes;
    id<MTLBuffer> b_ni = (__bridge id<MTLBuffer>)n_in.buf;
    id<MTLBuffer> b_ne = (__bridge id<MTLBuffer>)neff_out.buf;
    id<MTLBuffer> b_mo = (__bridge id<MTLBuffer>)modes_out.buf;
    id<MTLBuffer> b_me = (__bridge id<MTLBuffer>)metrics_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_ni, n_in.off, nn * 4u) ||
        !check_range(dev, b_ne, neff_out.off, (size_t)K * 4u) ||
        !check_range(dev, b_mo, modes_out.off, (size_t)K * nn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_me != nil &&
        !check_range(dev, b_me, metrics_out.off, (size_t)K * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, PH_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const ph_mtl_range outs[] = {
        {b_ne, neff_out.off, (size_t)K * 4u},
        {b_mo, modes_out.off, (size_t)K * nn * 4u},
        {b_me, metrics_out.off, b_me != nil ? (size_t)K * 16u : 0u},
        {b_sm, summary.off, b_sm != nil ? PH_SUM_BYTES : 0u},
    };
    const ph_mtl_range ins[] = {{b_ni, n_in.off, nn * 4u}};
    if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_ni) || is_private_buf(b_ne) ||
                        is_private_buf(b_mo) || is_private_buf(b_me) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status mode_encode_core(
    bm_gpu_photonics *ctx, id<MTLCommandBuffer> cb, BmPhScratch *sc,
    bm_photonics_buf n_in, bm_photonics_buf neff_out,
    bm_photonics_buf modes_out, bm_photonics_buf metrics_out,
    bm_photonics_buf summary, const bm_photonics_mode_params *params,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t nx = params->nx, ny = params->ny, K = params->n_modes;
    size_t nn = (size_t)nx * ny;
    uint32_t P = K + 4u;
    if (P > 16u) P = K < 16u ? 16u : K;
    if ((uint64_t)2u * P > nn) P = (uint32_t)(nn / 2u);
    if (P < K) P = K;

    uint32_t max_it = params->max_iters == 0u ? 12u : params->max_iters;
    uint32_t cg_it = params->cg_iters == 0u ? 24u : params->cg_iters;
    uint32_t n_tgs = div_up((uint32_t)nn, 256u);
    if (n_tgs > 64u) n_tgs = 64u;
    uint32_t gx = div_up(nx, 16u), gy = div_up(ny, 16u);
    uint32_t n_ap_tgs = gx * gy;

    size_t p_nn_b = (size_t)P * nn * 4u;
    size_t part_gram_b = (size_t)3u * n_tgs * P * P * 8u;
    size_t part_ap_b = (size_t)n_ap_tgs * P * 8u;
    size_t part_pcg_b = (size_t)n_tgs * P * 3u * 8u;
    size_t part_b = part_gram_b > part_ap_b ? part_gram_b : part_ap_b;
    if (part_pcg_b > part_b) part_b = part_pcg_b;

    ph_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = nn * 4u;  // pml_d
    need.priv[SC_1] = nn * 4u;  // inv_md
    need.priv[SC_2] = p_nn_b;   // Q
    need.priv[SC_3] = p_nn_b;   // AQ
    need.priv[SC_4] = p_nn_b;   // W
    need.priv[SC_5] = p_nn_b;   // AW
    need.priv[SC_6] = p_nn_b;   // R (also TmpQ)
    need.priv[SC_7] = p_nn_b;   // Z (also TmpAQ)
    need.priv[SC_8] = p_nn_b;   // P_v
    need.priv[SC_9] = p_nn_b;   // MP
    need.priv[SC_10] = part_b;  // partials
    need.priv[SC_11] = sizeof(PhModeStateHost);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PhStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const ph_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_MODE_SCAN_N, 256u) || !pso_fits(c, K_MODE_SETUP, 256u) ||
        !pso_fits(c, K_MODE_INIT, 256u) || !pso_fits(c, K_MODE_BLOCK_AP, 256u) ||
        !pso_fits(c, K_MODE_GRAM, 256u) ||
        !pso_fits_sg32(c, K_MODE_GRAM_FACTOR, 32u) ||
        !pso_fits(c, K_MODE_LINCOMB, 256u) ||
        !pso_fits_sg32(c, K_MODE_RR_EIG, 32u) ||
        !pso_fits(c, K_MODE_ROTATE, 256u) ||
        !pso_fits(c, K_MODE_PCG_INIT, 256u) ||
        !pso_fits_sg32(c, K_MODE_PCG_CHECK, 32u) ||
        !pso_fits_sg32(c, K_MODE_PCG_ALPHA, 32u) ||
        !pso_fits(c, K_MODE_PCG_UPD, 256u) ||
        !pso_fits_sg32(c, K_MODE_PCG_BETA, 32u) ||
        !pso_fits(c, K_MODE_PCG_P, 256u) ||
        !pso_fits(c, K_MODE_FINALIZE, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> pml_buf = sc->_priv[SC_0];
    id<MTLBuffer> imd_buf = sc->_priv[SC_1];
    id<MTLBuffer> q_buf = sc->_priv[SC_2];
    id<MTLBuffer> aq_buf = sc->_priv[SC_3];
    id<MTLBuffer> w_buf = sc->_priv[SC_4];
    id<MTLBuffer> aw_buf = sc->_priv[SC_5];
    id<MTLBuffer> r_buf = sc->_priv[SC_6];
    id<MTLBuffer> z_buf = sc->_priv[SC_7];
    id<MTLBuffer> pv_buf = sc->_priv[SC_8];
    id<MTLBuffer> mp_buf = sc->_priv[SC_9];
    id<MTLBuffer> part_buf = sc->_priv[SC_10];
    id<MTLBuffer> ms_buf = sc->_priv[SC_11];

    uint32_t zcnt = (uint32_t)(sizeof(PhStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    double k0_d = (2.0 * M_PI) / (double)params->wavelength;
    PhModeP mp;
    memset(&mp, 0, sizeof mp);
    mp.nx = nx; mp.ny = ny; mp.K = K; mp.P = P;
    mp.pol = (uint32_t)params->pol;
    mp.pml_layers = params->pml_layers;
    mp.max_iters = max_it; mp.cg_iters = cg_it;
    mp.mask =
        ((params->flags & BM_PHOTONICS_MODE_FLAG_NEUMANN_X) != 0u ? 1u : 0u) |
        ((params->flags & BM_PHOTONICS_MODE_FLAG_NEUMANN_Y) != 0u ? 2u : 0u) |
        ((params->flags & BM_PHOTONICS_MODE_FLAG_FIXED_ITERS) != 0u ? 4u : 0u) |
        (metrics_out.buf != NULL ? 8u : 0u);
    mp.n_tgs = n_tgs;
    mp.dx = params->dx; mp.dy = params->dy;
    mp.k0 = (float)k0_d; mp.k0_2 = (float)(k0_d * k0_d);
    mp.inv_dx2 = (float)(1.0 / ((double)params->dx * (double)params->dx));
    mp.inv_dy2 = (float)(1.0 / ((double)params->dy * (double)params->dy));
    mp.n_core_thresh = params->n_core_thresh;
    mp.pml_sigma = params->pml_sigma;
    mp.tol = params->tol == 0.0f ? 1e-5f : params->tol;

    MTLSize tg256 = MTLSizeMake(256u, 1u, 1u);
    MTLSize tg32 = MTLSizeMake(32u, 1u, 1u);
    MTLSize tg16 = MTLSizeMake(16u, 16u, 1u);
    MTLSize grid_ap = MTLSizeMake(gx, gy, 1u);
    MTLSize grid_nn = MTLSizeMake(div_up((uint32_t)nn, 256u), 1u, 1u);
    MTLSize grid_red = MTLSizeMake(n_tgs, 1u, 1u);
    MTLSize grid1 = MTLSizeMake(1u, 1u, 1u);

    // 1. Validate n_in & find n_min, n_max, sigma
    [enc setComputePipelineState:c->pso[K_MODE_SCAN_N]];
    [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:0];
    [enc setBuffer:part_buf offset:0 atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

    [enc setComputePipelineState:c->pso[K_MODE_SETUP]];
    [enc setBuffer:part_buf offset:0 atIndex:0];
    [enc setBuffer:ms_buf offset:0 atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&mp length:sizeof mp atIndex:3];
    [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg256];

    [enc setComputePipelineState:c->pso[K_MODE_INIT]];
    [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:0];
    [enc setBuffer:pml_buf offset:0 atIndex:1];
    [enc setBuffer:imd_buf offset:0 atIndex:2];
    [enc setBuffer:q_buf offset:0 atIndex:3];
    [enc setBuffer:ms_buf offset:0 atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&mp length:sizeof mp atIndex:6];
    [enc dispatchThreadgroups:grid_nn threadsPerThreadgroup:tg256];

    // 2. Orthonormalize initial Q via 2-pass Cholesky-QR
    for (int pass = 0; pass < 2; pass++) {
        uint32_t op_g[4] = {1u, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_GRAM]];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:q_buf offset:0 atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:ms_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof mp atIndex:5];
        [enc setBytes:op_g length:sizeof op_g atIndex:6];
        [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

        uint32_t op_f[4] = {1u, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_GRAM_FACTOR]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:ms_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof mp atIndex:3];
        [enc setBytes:op_f length:sizeof op_f atIndex:4];
        [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg32];

        uint32_t op_l[4] = {1u, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_LINCOMB]];
        [enc setBuffer:dummy offset:0 atIndex:0];
        [enc setBuffer:q_buf offset:0 atIndex:1];
        [enc setBuffer:r_buf offset:0 atIndex:2];
        [enc setBuffer:ms_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof mp atIndex:5];
        [enc setBytes:op_l length:sizeof op_l atIndex:6];
        [enc dispatchThreadgroups:grid_nn threadsPerThreadgroup:tg256];
    }

    // 3. Initial AQ = A * Q and P x P Rayleigh-Ritz
    {
        uint32_t op_ap[4] = {0u, 0u, P, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_BLOCK_AP]];
        [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:0];
        [enc setBuffer:pml_buf offset:0 atIndex:1];
        [enc setBuffer:q_buf offset:0 atIndex:2];
        [enc setBuffer:aq_buf offset:0 atIndex:3];
        [enc setBuffer:part_buf offset:0 atIndex:4];
        [enc setBuffer:ms_buf offset:0 atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof mp atIndex:7];
        [enc setBytes:op_ap length:sizeof op_ap atIndex:8];
        [enc dispatchThreadgroups:grid_ap threadsPerThreadgroup:tg16];

        uint32_t op_g[4] = {1u, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_GRAM]];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:aq_buf offset:0 atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:ms_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof mp atIndex:5];
        [enc setBytes:op_g length:sizeof op_g atIndex:6];
        [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

        uint32_t op_rr[4] = {P, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_RR_EIG]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:ms_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof mp atIndex:3];
        [enc setBytes:op_rr length:sizeof op_rr atIndex:4];
        [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg32];

        uint32_t op_rot[4] = {P, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_ROTATE]];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:aq_buf offset:0 atIndex:1];
        [enc setBuffer:w_buf offset:0 atIndex:2];
        [enc setBuffer:aw_buf offset:0 atIndex:3];
        [enc setBuffer:r_buf offset:0 atIndex:4];
        [enc setBuffer:z_buf offset:0 atIndex:5];
        [enc setBuffer:ms_buf offset:0 atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&mp length:sizeof mp atIndex:8];
        [enc setBytes:op_rot length:sizeof op_rot atIndex:9];
        [enc dispatchThreadgroups:grid_nn threadsPerThreadgroup:tg256];
    }

    // 4. Outer Shift-Invert Block-Davidson Rayleigh-Ritz loop (zero CPU sync!)
    uint32_t blk_gram = n_tgs * P * P;
    for (uint32_t it = 0u; it < max_it; it++) {
        [enc setComputePipelineState:c->pso[K_MODE_PCG_INIT]];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:aq_buf offset:0 atIndex:1];
        [enc setBuffer:imd_buf offset:0 atIndex:2];
        [enc setBuffer:w_buf offset:0 atIndex:3];
        [enc setBuffer:r_buf offset:0 atIndex:4];
        [enc setBuffer:z_buf offset:0 atIndex:5];
        [enc setBuffer:pv_buf offset:0 atIndex:6];
        [enc setBuffer:part_buf offset:0 atIndex:7];
        [enc setBuffer:ms_buf offset:0 atIndex:8];
        [enc setBuffer:stat_buf offset:0 atIndex:9];
        [enc setBytes:&mp length:sizeof mp atIndex:10];
        [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

        [enc setComputePipelineState:c->pso[K_MODE_PCG_CHECK]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:ms_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof mp atIndex:3];
        [enc setBytes:&it length:sizeof it atIndex:4];
        [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg32];

        // Inner Block Jacobi-PCG solving M W = R
        if (nn <= 65536u && pso_fits(c, K_MODE_PCG_FUSED, 256u)) {
            [enc setComputePipelineState:c->pso[K_MODE_PCG_FUSED]];
            [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:0];
            [enc setBuffer:pml_buf offset:0 atIndex:1];
            [enc setBuffer:imd_buf offset:0 atIndex:2];
            [enc setBuffer:w_buf offset:0 atIndex:3];
            [enc setBuffer:r_buf offset:0 atIndex:4];
            [enc setBuffer:z_buf offset:0 atIndex:5];
            [enc setBuffer:pv_buf offset:0 atIndex:6];
            [enc setBuffer:mp_buf offset:0 atIndex:7];
            [enc setBuffer:ms_buf offset:0 atIndex:8];
            [enc setBuffer:stat_buf offset:0 atIndex:9];
            [enc setBytes:&mp length:sizeof mp atIndex:10];
            [enc setBytes:&cg_it length:sizeof cg_it atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(P, 1u, 1u)
                threadsPerThreadgroup:tg256];
        } else {
            for (uint32_t cg = 0u; cg < cg_it; cg++) {
                uint32_t op_ap[4] = {1u, 1u, P, 1u};
                [enc setComputePipelineState:c->pso[K_MODE_BLOCK_AP]];
                [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:0];
                [enc setBuffer:pml_buf offset:0 atIndex:1];
                [enc setBuffer:pv_buf offset:0 atIndex:2];
                [enc setBuffer:mp_buf offset:0 atIndex:3];
                [enc setBuffer:part_buf offset:0 atIndex:4];
                [enc setBuffer:ms_buf offset:0 atIndex:5];
                [enc setBuffer:stat_buf offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof mp atIndex:7];
                [enc setBytes:op_ap length:sizeof op_ap atIndex:8];
                [enc dispatchThreadgroups:grid_ap threadsPerThreadgroup:tg16];

                [enc setComputePipelineState:c->pso[K_MODE_PCG_ALPHA]];
                [enc setBuffer:part_buf offset:0 atIndex:0];
                [enc setBuffer:ms_buf offset:0 atIndex:1];
                [enc setBuffer:stat_buf offset:0 atIndex:2];
                [enc setBytes:&mp length:sizeof mp atIndex:3];
                [enc setBytes:&n_ap_tgs length:sizeof n_ap_tgs atIndex:4];
                [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg32];

                uint32_t need_rz = (cg + 1u < cg_it) ? 1u : 0u;
                [enc setComputePipelineState:c->pso[K_MODE_PCG_UPD]];
                [enc setBuffer:w_buf offset:0 atIndex:0];
                [enc setBuffer:r_buf offset:0 atIndex:1];
                [enc setBuffer:z_buf offset:0 atIndex:2];
                [enc setBuffer:pv_buf offset:0 atIndex:3];
                [enc setBuffer:mp_buf offset:0 atIndex:4];
                [enc setBuffer:imd_buf offset:0 atIndex:5];
                [enc setBuffer:part_buf offset:0 atIndex:6];
                [enc setBuffer:ms_buf offset:0 atIndex:7];
                [enc setBuffer:stat_buf offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof mp atIndex:9];
                [enc setBytes:&need_rz length:sizeof need_rz atIndex:10];
                [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

                if (need_rz != 0u) {
                    [enc setComputePipelineState:c->pso[K_MODE_PCG_BETA]];
                    [enc setBuffer:part_buf offset:0 atIndex:0];
                    [enc setBuffer:ms_buf offset:0 atIndex:1];
                    [enc setBuffer:stat_buf offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof mp atIndex:3];
                    [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg32];

                    [enc setComputePipelineState:c->pso[K_MODE_PCG_P]];
                    [enc setBuffer:pv_buf offset:0 atIndex:0];
                    [enc setBuffer:z_buf offset:0 atIndex:1];
                    [enc setBuffer:ms_buf offset:0 atIndex:2];
                    [enc setBuffer:stat_buf offset:0 atIndex:3];
                    [enc setBytes:&mp length:sizeof mp atIndex:4];
                    [enc dispatchThreadgroups:grid_nn threadsPerThreadgroup:tg256];
                }
            }
        }

        // 2-pass Block Cholesky-QR of W against Q and internally
        for (int pass = 0; pass < 2; pass++) {
            uint32_t op_qw[4] = {0u, 1u, 0u, 0u};
            [enc setComputePipelineState:c->pso[K_MODE_GRAM]];
            [enc setBuffer:q_buf offset:0 atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:part_buf offset:0 atIndex:2];
            [enc setBuffer:ms_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof mp atIndex:5];
            [enc setBytes:op_qw length:sizeof op_qw atIndex:6];
            [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

            uint32_t op_f0[4] = {0u, 1u, 0u, 0u};
            [enc setComputePipelineState:c->pso[K_MODE_GRAM_FACTOR]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:ms_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof mp atIndex:3];
            [enc setBytes:op_f0 length:sizeof op_f0 atIndex:4];
            [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg32];

            uint32_t op_l0[4] = {0u, 1u, 0u, 0u};
            [enc setComputePipelineState:c->pso[K_MODE_LINCOMB]];
            [enc setBuffer:q_buf offset:0 atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:r_buf offset:0 atIndex:2];
            [enc setBuffer:ms_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof mp atIndex:5];
            [enc setBytes:op_l0 length:sizeof op_l0 atIndex:6];
            [enc dispatchThreadgroups:grid_nn threadsPerThreadgroup:tg256];

            uint32_t op_ww[4] = {1u, 1u, 0u, 0u};
            [enc setComputePipelineState:c->pso[K_MODE_GRAM]];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:part_buf offset:0 atIndex:2];
            [enc setBuffer:ms_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof mp atIndex:5];
            [enc setBytes:op_ww length:sizeof op_ww atIndex:6];
            [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

            uint32_t op_f1[4] = {1u, 1u, 0u, 0u};
            [enc setComputePipelineState:c->pso[K_MODE_GRAM_FACTOR]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:ms_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof mp atIndex:3];
            [enc setBytes:op_f1 length:sizeof op_f1 atIndex:4];
            [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg32];

            uint32_t op_l1[4] = {1u, 1u, 0u, 0u};
            [enc setComputePipelineState:c->pso[K_MODE_LINCOMB]];
            [enc setBuffer:dummy offset:0 atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:r_buf offset:0 atIndex:2];
            [enc setBuffer:ms_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof mp atIndex:5];
            [enc setBytes:op_l1 length:sizeof op_l1 atIndex:6];
            [enc dispatchThreadgroups:grid_nn threadsPerThreadgroup:tg256];
        }

        // AW = A * W, then 2P x 2P Rayleigh-Ritz on [Q, W]
        uint32_t op_aw[4] = {0u, 0u, P, 1u};
        [enc setComputePipelineState:c->pso[K_MODE_BLOCK_AP]];
        [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:0];
        [enc setBuffer:pml_buf offset:0 atIndex:1];
        [enc setBuffer:w_buf offset:0 atIndex:2];
        [enc setBuffer:aw_buf offset:0 atIndex:3];
        [enc setBuffer:part_buf offset:0 atIndex:4];
        [enc setBuffer:ms_buf offset:0 atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof mp atIndex:7];
        [enc setBytes:op_aw length:sizeof op_aw atIndex:8];
        [enc dispatchThreadgroups:grid_ap threadsPerThreadgroup:tg16];

        uint32_t op_g0[4] = {1u, 1u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_GRAM]];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:aq_buf offset:0 atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:ms_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof mp atIndex:5];
        [enc setBytes:op_g0 length:sizeof op_g0 atIndex:6];
        [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

        uint32_t op_g1[4] = {0u, 1u, blk_gram, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_GRAM]];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:aw_buf offset:0 atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:ms_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof mp atIndex:5];
        [enc setBytes:op_g1 length:sizeof op_g1 atIndex:6];
        [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

        uint32_t op_g2[4] = {1u, 1u, 2u * blk_gram, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_GRAM]];
        [enc setBuffer:w_buf offset:0 atIndex:0];
        [enc setBuffer:aw_buf offset:0 atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:ms_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof mp atIndex:5];
        [enc setBytes:op_g2 length:sizeof op_g2 atIndex:6];
        [enc dispatchThreadgroups:grid_red threadsPerThreadgroup:tg256];

        uint32_t op_rr[4] = {2u * P, 1u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_RR_EIG]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:ms_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof mp atIndex:3];
        [enc setBytes:op_rr length:sizeof op_rr atIndex:4];
        [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg32];

        uint32_t op_rot[4] = {2u * P, 1u, 0u, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_ROTATE]];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:aq_buf offset:0 atIndex:1];
        [enc setBuffer:w_buf offset:0 atIndex:2];
        [enc setBuffer:aw_buf offset:0 atIndex:3];
        [enc setBuffer:r_buf offset:0 atIndex:4];
        [enc setBuffer:z_buf offset:0 atIndex:5];
        [enc setBuffer:ms_buf offset:0 atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&mp length:sizeof mp atIndex:8];
        [enc setBytes:op_rot length:sizeof op_rot atIndex:9];
        [enc dispatchThreadgroups:grid_nn threadsPerThreadgroup:tg256];
    }

    // 5. Final exact AQ = A * Q for top K modes and extraction
    {
        uint32_t op_fin[4] = {0u, 0u, K, 0u};
        [enc setComputePipelineState:c->pso[K_MODE_BLOCK_AP]];
        [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:0];
        [enc setBuffer:pml_buf offset:0 atIndex:1];
        [enc setBuffer:q_buf offset:0 atIndex:2];
        [enc setBuffer:aq_buf offset:0 atIndex:3];
        [enc setBuffer:part_buf offset:0 atIndex:4];
        [enc setBuffer:ms_buf offset:0 atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof mp atIndex:7];
        [enc setBytes:op_fin length:sizeof op_fin atIndex:8];
        [enc dispatchThreadgroups:grid_ap threadsPerThreadgroup:tg16];

        [enc setComputePipelineState:c->pso[K_MODE_FINALIZE]];
        [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:0];
        [enc setBuffer:q_buf offset:0 atIndex:1];
        [enc setBuffer:aq_buf offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)neff_out.buf offset:neff_out.off atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)modes_out.buf offset:modes_out.off atIndex:4];
        [enc setBuffer:(metrics_out.buf ? (__bridge id<MTLBuffer>)metrics_out.buf : dummy)
                offset:(metrics_out.buf ? metrics_out.off : 0u) atIndex:5];
        [enc setBuffer:ms_buf offset:0 atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&mp length:sizeof mp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(K, 1u, 1u) threadsPerThreadgroup:tg256];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {K, 1u, (uint32_t)nn, (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)neff_out.buf offset:neff_out.off atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:grid1 threadsPerThreadgroup:tg256];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_photonics_mode_f32_encode(
    bm_gpu_photonics *ctx, void *cb_ptr, bm_photonics_buf n_in,
    bm_photonics_buf neff_out, bm_photonics_buf modes_out,
    bm_photonics_buf metrics_out, bm_photonics_buf summary,
    const bm_photonics_mode_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_photonics_mode_params_check(params);
    if (st != BM_OK) return st;
    st = mode_validate_bufs(ctx->dev, n_in, neff_out, modes_out, metrics_out,
                            summary, params, NULL);
    if (st != BM_OK) return st;

    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = mode_encode_core(ctx, cb, sc, n_in, neff_out, modes_out, metrics_out,
                          summary, params, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_photonics_mode_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf n_in, bm_photonics_buf neff_out,
    bm_photonics_buf modes_out, bm_photonics_buf metrics_out,
    const bm_photonics_mode_params *params, bm_photonics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_photonics_mode_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_photonics_buf null_b = {NULL, 0u};
    st = mode_validate_bufs(ctx->dev, n_in, neff_out, modes_out, metrics_out,
                            null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_photonics_mode eff = ctx->mode;
    if ((eff == BM_PHOTONICS_CPU || eff == BM_PHOTONICS_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    size_t nn = (size_t)params->nx * params->ny;
    if (eff == BM_PHOTONICS_AUTO) {
        if (any_priv || nn >= 2048u) eff = BM_PHOTONICS_GPU;
        else eff = BM_PHOTONICS_CPU;
    } else if (eff == BM_PHOTONICS_HETERO) {
        eff = BM_PHOTONICS_GPU;
    }

    if (eff == BM_PHOTONICS_CPU) {
        const float *p_ni = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)n_in.buf).contents + n_in.off);
        float *p_ne = (float *)((uint8_t *)((__bridge id<MTLBuffer>)neff_out.buf).contents + neff_out.off);
        float *p_mo = (float *)((uint8_t *)((__bridge id<MTLBuffer>)modes_out.buf).contents + modes_out.off);
        float *p_me = metrics_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)metrics_out.buf).contents + metrics_out.off) : NULL;
        return bm_cpu_photonics_mode_f32(p_ni, p_ne, p_mo, p_me, params, info);
    }

    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = mode_encode_core(ctx, cb, sc, n_in, neff_out, modes_out, metrics_out,
                          null_b, params, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > PH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    PhStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;
    st = flags_to_status(st_out.status_flags);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            const float *p_ne = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)neff_out.buf).contents + neff_out.off);
            host_rms_peak_f32(p_ne, params->n_modes, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        float rel_f = 0.0f;
        memcpy(&rel_f, &st_out.aux_bits, sizeof rel_f);
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)nn;
        info->iters_used = st_out.max_iters;
        info->aux_count = params->n_modes;
        info->total_value = g_tot;
        info->aux_value = (double)rel_f;
        info->output_rms = g_sc * sqrt(g_ss / (double)params->n_modes);
        info->output_peak = g_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3 Public GPU API: bpm (Single-CB Wide-Angle Pade(1,1) BPM)
// ---------------------------------------------------------------------------

static bm_status bpm_validate_bufs(
    id<MTLDevice> dev, bm_photonics_buf psi_in, bm_photonics_buf n_in,
    bm_photonics_buf psi_out, bm_photonics_buf power_out,
    bm_photonics_buf waist_out, bm_photonics_buf summary,
    const bm_photonics_bpm_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, nx = params->nx, ns = params->n_steps;
    int z_inv = (params->flags & BM_PHOTONICS_BPM_FLAG_Z_INVARIANT) != 0u;
    int sh_n = (params->flags & BM_PHOTONICS_BPM_FLAG_SHARED_INDEX) != 0u;
    size_t n_bytes = (sh_n ? 1u : (size_t)B) * (z_inv ? 1u : (size_t)ns) * nx * 4u;

    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)psi_in.buf;
    id<MTLBuffer> b_ni = (__bridge id<MTLBuffer>)n_in.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)psi_out.buf;
    id<MTLBuffer> b_pw = (__bridge id<MTLBuffer>)power_out.buf;
    id<MTLBuffer> b_ws = (__bridge id<MTLBuffer>)waist_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_pi, psi_in.off, (size_t)B * nx * 8u) ||
        !check_range(dev, b_ni, n_in.off, n_bytes) ||
        !check_range(dev, b_po, psi_out.off, (size_t)B * nx * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_pw != nil && !check_range(dev, b_pw, power_out.off, (size_t)B * ns * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_ws != nil && !check_range(dev, b_ws, waist_out.off, (size_t)B * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, PH_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const ph_mtl_range outs[] = {
        {b_po, psi_out.off, (size_t)B * nx * 8u},
        {b_pw, power_out.off, b_pw != nil ? (size_t)B * ns * 4u : 0u},
        {b_ws, waist_out.off, b_ws != nil ? (size_t)B * 16u : 0u},
        {b_sm, summary.off, b_sm != nil ? PH_SUM_BYTES : 0u},
    };
    const ph_mtl_range ins[] = {
        {b_pi, psi_in.off, (size_t)B * nx * 8u},
        {b_ni, n_in.off, n_bytes},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_pi) || is_private_buf(b_ni) ||
                        is_private_buf(b_po) || is_private_buf(b_pw) ||
                        is_private_buf(b_ws) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status bpm_encode_core(
    bm_gpu_photonics *ctx, id<MTLCommandBuffer> cb, BmPhScratch *sc,
    bm_photonics_buf psi_in, bm_photonics_buf n_in, bm_photonics_buf psi_out,
    bm_photonics_buf power_out, bm_photonics_buf waist_out,
    bm_photonics_buf summary, const bm_photonics_bpm_params *params,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t B = params->batch, nx = params->nx, ns = params->n_steps;
    int tier = (nx >= 32u && nx <= 512u) ? 0
               : ((nx >= 513u && nx <= 1024u) ? 1 : 2);

    ph_need need;
    memset(&need, 0, sizeof need);
    if (tier == 2) {
        if ((size_t)B > ((size_t)UINT32_MAX / 24u) / nx) return BM_ERR_MEMORY;
        need.priv[SC_0] = (size_t)B * 3u * nx * 8u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PhStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const ph_gpu_cache *c = lazy_cache_get(ctx);
    int k_sol = (tier == 0) ? K_BPM_SG32 : (tier == 1 ? K_BPM_TG64 : K_BPM_GEN);
    uint32_t tg_sz = (tier == 0) ? 32u : (tier == 1 ? 64u : 64u);
    if (!pso_fits(c, K_BPM_VAL, 256u) ||
        (tier == 0 ? !pso_fits_sg32(c, k_sol, tg_sz) : !pso_fits(c, k_sol, tg_sz)) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(PhStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    double k0 = (2.0 * M_PI) / (double)params->wavelength;
    double b0_k = k0 * (double)params->n_ref;
    PhBpmP bp;
    memset(&bp, 0, sizeof bp);
    bp.b_start = 0u; bp.b_end = B; bp.nx = nx; bp.n_steps = ns;
    bp.pade_order = params->pade_order;
    bp.bc = (uint32_t)params->bc;
    bp.pml_cells = params->pml_cells;
    bp.mask =
        ((params->flags & BM_PHOTONICS_BPM_FLAG_Z_INVARIANT) != 0u ? 1u : 0u) |
        ((params->flags & BM_PHOTONICS_BPM_FLAG_SHARED_INDEX) != 0u ? 2u : 0u) |
        (power_out.buf != NULL ? 4u : 0u) |
        (waist_out.buf != NULL ? 8u : 0u);
    bp.dx = params->dx; bp.dz = params->dz;
    bp.k0_2 = (float)(k0 * k0);
    bp.n_ref2 = (float)((double)params->n_ref * (double)params->n_ref);
    bp.inv_dx2 = (float)(1.0 / ((double)params->dx * (double)params->dx));
    bp.xi_re = params->pade_order ? (float)(1.0 / (4.0 * b0_k * b0_k)) : 0.0f;
    bp.xi_im = (float)((double)params->dz / (4.0 * b0_k));
    bp.pml_sigma = params->pml_sigma;

    uint32_t val_tgs = div_up(B * nx, 128u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_BPM_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)psi_in.buf offset:psi_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&bp length:sizeof bp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_sol]];
    [enc setBuffer:(__bridge id<MTLBuffer>)psi_in.buf offset:psi_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)n_in.buf offset:n_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)psi_out.buf offset:psi_out.off atIndex:2];
    [enc setBuffer:(power_out.buf ? (__bridge id<MTLBuffer>)power_out.buf : dummy)
            offset:(power_out.buf ? power_out.off : 0u) atIndex:3];
    [enc setBuffer:(waist_out.buf ? (__bridge id<MTLBuffer>)waist_out.buf : dummy)
            offset:(waist_out.buf ? waist_out.off : 0u) atIndex:4];
    if (tier < 2) {
        [enc setBuffer:stat_buf offset:0 atIndex:5];
        [enc setBytes:&bp length:sizeof bp atIndex:6];
        size_t tg_b = (((size_t)(tier == 0 ? 3u : 2u) * nx * 8u) + 15u) & ~15u;
        [enc setThreadgroupMemoryLength:tg_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    } else {
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&bp length:sizeof bp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(B, 64u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)B * nx * 2u), 1u, B,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)psi_out.buf offset:psi_out.off atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_photonics_bpm_f32_encode(
    bm_gpu_photonics *ctx, void *cb_ptr, bm_photonics_buf psi_in,
    bm_photonics_buf n_in, bm_photonics_buf psi_out,
    bm_photonics_buf power_out, bm_photonics_buf waist_out,
    bm_photonics_buf summary, const bm_photonics_bpm_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_photonics_bpm_params_check(params);
    if (st != BM_OK) return st;
    st = bpm_validate_bufs(ctx->dev, psi_in, n_in, psi_out, power_out,
                           waist_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = bpm_encode_core(ctx, cb, sc, psi_in, n_in, psi_out, power_out,
                         waist_out, summary, params, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_photonics_bpm_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf psi_in, bm_photonics_buf n_in,
    bm_photonics_buf psi_out, bm_photonics_buf power_out,
    bm_photonics_buf waist_out, const bm_photonics_bpm_params *params,
    bm_photonics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_photonics_bpm_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_photonics_buf null_b = {NULL, 0u};
    st = bpm_validate_bufs(ctx->dev, psi_in, n_in, psi_out, power_out,
                           waist_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_photonics_mode eff = ctx->mode;
    if ((eff == BM_PHOTONICS_CPU || eff == BM_PHOTONICS_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (eff == BM_PHOTONICS_AUTO) {
        if (any_priv || (params->batch >= 16u && params->nx >= 64u)) {
            eff = BM_PHOTONICS_GPU;
        } else {
            eff = BM_PHOTONICS_CPU;
        }
    } else if (eff == BM_PHOTONICS_HETERO) {
        eff = BM_PHOTONICS_GPU;
    }

    if (eff == BM_PHOTONICS_CPU) {
        const float *p_pi = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)psi_in.buf).contents + psi_in.off);
        const float *p_ni = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)n_in.buf).contents + n_in.off);
        float *p_po = (float *)((uint8_t *)((__bridge id<MTLBuffer>)psi_out.buf).contents + psi_out.off);
        float *p_pw = power_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)power_out.buf).contents + power_out.off) : NULL;
        float *p_ws = waist_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)waist_out.buf).contents + waist_out.off) : NULL;
        return bm_cpu_photonics_bpm_f32(p_pi, p_ni, p_po, p_pw, p_ws, params,
                                        info);
    }

    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = bpm_encode_core(ctx, cb, sc, psi_in, n_in, psi_out, power_out,
                         waist_out, null_b, params,
                         (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > PH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    PhStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;
    st = flags_to_status(st_out.status_flags);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        size_t n_fl = (size_t)params->batch * params->nx * 2u;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            const float *p_po = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)psi_out.buf).contents + psi_out.off);
            host_rms_peak_f32(p_po, n_fl, 1u, &g_tot, &g_sc, &g_ss, &g_pk);
        }
        memset(info, 0, sizeof *info);
        info->gpu_items = params->batch;
        info->iters_used = params->n_steps;
        info->total_value = g_tot;
        info->output_rms = g_sc * sqrt(g_ss / (double)n_fl);
        info->output_peak = g_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4 Public GPU & HETERO API: nlse (Batched SSFM-GNLSE Fiber Optics)
// ---------------------------------------------------------------------------

static bm_status nlse_validate_bufs(
    id<MTLDevice> dev, bm_photonics_buf field_in, bm_photonics_buf fiber_in,
    bm_photonics_buf field_out, bm_photonics_buf spec_out,
    bm_photonics_buf metrics_out, bm_photonics_buf summary,
    const bm_photonics_nlse_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, N = params->n_fft;
    int sh_f = (params->flags & BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER) != 0u;
    size_t fb_bytes = (sh_f ? 1u : (size_t)B) * 24u;

    id<MTLBuffer> b_fi = (__bridge id<MTLBuffer>)field_in.buf;
    id<MTLBuffer> b_fb = (__bridge id<MTLBuffer>)fiber_in.buf;
    id<MTLBuffer> b_fo = (__bridge id<MTLBuffer>)field_out.buf;
    id<MTLBuffer> b_sp = (__bridge id<MTLBuffer>)spec_out.buf;
    id<MTLBuffer> b_mt = (__bridge id<MTLBuffer>)metrics_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_fi, field_in.off, (size_t)B * N * 8u) ||
        !check_range(dev, b_fb, fiber_in.off, fb_bytes) ||
        !check_range(dev, b_fo, field_out.off, (size_t)B * N * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_sp != nil && !check_range(dev, b_sp, spec_out.off, (size_t)B * N * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_mt != nil && !check_range(dev, b_mt, metrics_out.off, (size_t)B * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, PH_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const ph_mtl_range outs[] = {
        {b_fo, field_out.off, (size_t)B * N * 8u},
        {b_sp, spec_out.off, b_sp != nil ? (size_t)B * N * 8u : 0u},
        {b_mt, metrics_out.off, b_mt != nil ? (size_t)B * 16u : 0u},
        {b_sm, summary.off, b_sm != nil ? PH_SUM_BYTES : 0u},
    };
    const ph_mtl_range ins[] = {
        {b_fi, field_in.off, (size_t)B * N * 8u},
        {b_fb, fiber_in.off, fb_bytes},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_fi) || is_private_buf(b_fb) ||
                        is_private_buf(b_fo) || is_private_buf(b_sp) ||
                        is_private_buf(b_mt) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status nlse_encode_range(
    bm_gpu_photonics *ctx, id<MTLCommandBuffer> cb, BmPhScratch *sc,
    bm_photonics_buf field_in, bm_photonics_buf fiber_in,
    bm_photonics_buf field_out, bm_photonics_buf spec_out,
    bm_photonics_buf metrics_out, bm_photonics_buf summary,
    const bm_photonics_nlse_params *params, uint32_t b0, uint32_t b1,
    int want_diag, int is_sync)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, N = params->n_fft;
    uint32_t log2_n = 0u;
    for (uint32_t t = N; t > 1u; t >>= 1u) log2_n++;

    int sh_f = (params->flags & BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER) != 0u;
    id<MTLBuffer> b_fb = (__bridge id<MTLBuffer>)fiber_in.buf;
    int fb_priv = is_private_buf(b_fb);
    int use_tg = (is_sync && N <= 1024u && !fb_priv);
    int need_raman_tmp = 1;
    if (use_tg) {
        const float *p_fb = (const float *)((const uint8_t *)b_fb.contents + fiber_in.off);
        uint32_t cnt = sh_f ? 1u : span;
        uint32_t base = sh_f ? 0u : b0;
        need_raman_tmp = 0;
        for (uint32_t i = 0u; i < cnt; i++) {
            float fr = p_fb[(size_t)(base + i) * 6u + 4u];
            float ts = p_fb[(size_t)(base + i) * 6u + 5u];
            if (!isfinite(fr) || !isfinite(ts)) continue;
            if (ts > 0.0f) { use_tg = 0; break; }
            if (fr > 0.0f) need_raman_tmp = 1;
        }
    }

    ph_need need;
    memset(&need, 0, sizeof need);
    if (!use_tg) {
        if ((size_t)span > ((size_t)UINT32_MAX / 64u) / N) return BM_ERR_MEMORY;
        need.priv[SC_0] = (size_t)span * 8u * N * 8u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PhStatHost);
    need.sh[SH_RAMAN] = (size_t)N * 8u;
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    double tau1 = params->raman_tau1 == 0.0f ? 12.2e-15 : (double)params->raman_tau1;
    double tau2 = params->raman_tau2 == 0.0f ? 32.0e-15 : (double)params->raman_tau2;
    bm_photonics_build_raman_h(N, (double)params->dt, tau1, tau2,
                               (float *)sc->_sh[SH_RAMAN].contents);

    const ph_gpu_cache *c = lazy_cache_get(ctx);
    uint32_t tg_sz = (use_tg ? (N >> 2u) : (N >> 1u));
    if (tg_sz > 256u) tg_sz = 256u;
    if (tg_sz < 32u) tg_sz = 32u;
    int k_sol = use_tg ? K_NLSE_TG : K_NLSE_GEN;
    if (!pso_fits(c, K_NLSE_VAL, 256u) || !pso_fits(c, k_sol, tg_sz) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> raman_buf = sc->_sh[SH_RAMAN];
    uint32_t zcnt = (uint32_t)(sizeof(PhStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    PhNlseP np;
    memset(&np, 0, sizeof np);
    np.b_start = b0; np.b_end = b1; np.N = N; np.n_steps = params->n_steps;
    np.log2_n = log2_n;
    np.mask = (sh_f ? 1u : 0u) | (spec_out.buf != NULL ? 2u : 0u) |
              (metrics_out.buf != NULL ? 4u : 0u) |
              (need_raman_tmp ? 8u : 0u);
    np.dt = params->dt; np.dz = params->dz;
    np.dw = (float)((2.0 * M_PI) / ((double)N * (double)params->dt));

    uint32_t val_tgs = div_up(span * N, 128u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_NLSE_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)field_in.buf offset:field_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)fiber_in.buf offset:fiber_in.off atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof np atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_sol]];
    [enc setBuffer:(__bridge id<MTLBuffer>)field_in.buf offset:field_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)fiber_in.buf offset:fiber_in.off atIndex:1];
    [enc setBuffer:raman_buf offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)field_out.buf offset:field_out.off atIndex:3];
    [enc setBuffer:(spec_out.buf ? (__bridge id<MTLBuffer>)spec_out.buf : dummy)
            offset:(spec_out.buf ? spec_out.off : 0u) atIndex:4];
    [enc setBuffer:(metrics_out.buf ? (__bridge id<MTLBuffer>)metrics_out.buf : dummy)
            offset:(metrics_out.buf ? metrics_out.off : 0u) atIndex:5];
    if (use_tg) {
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&np length:sizeof np atIndex:7];
        size_t need_el = (size_t)(need_raman_tmp ? 3u : 2u) * N + (size_t)(N >> 1u);
        size_t min_met = (metrics_out.buf != NULL) ? ((size_t)tg_sz * 4u) : 0u;
        if (need_el < min_met) need_el = min_met;
        size_t tg_b = (need_el * 8u + 15u) & ~15u;
        [enc setThreadgroupMemoryLength:tg_b atIndex:0];
    } else {
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&np length:sizeof np atIndex:8];
    }
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)span * N * 2u), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)field_out.buf
                offset:field_out.off + (size_t)b0 * N * 8u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_photonics_nlse_f32_encode(
    bm_gpu_photonics *ctx, void *cb_ptr, bm_photonics_buf field_in,
    bm_photonics_buf fiber_in, bm_photonics_buf field_out,
    bm_photonics_buf spec_out, bm_photonics_buf metrics_out,
    bm_photonics_buf summary, const bm_photonics_nlse_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_photonics_nlse_params_check(params);
    if (st != BM_OK) return st;
    st = nlse_validate_bufs(ctx->dev, field_in, fiber_in, field_out, spec_out,
                            metrics_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = nlse_encode_range(ctx, cb, sc, field_in, fiber_in, field_out, spec_out,
                           metrics_out, summary, params, 0u, params->batch, 0,
                           0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_photonics_nlse_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf field_in, bm_photonics_buf fiber_in,
    bm_photonics_buf field_out, bm_photonics_buf spec_out,
    bm_photonics_buf metrics_out, const bm_photonics_nlse_params *params,
    bm_photonics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_photonics_nlse_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_photonics_buf null_b = {NULL, 0u};
    st = nlse_validate_bufs(ctx->dev, field_in, fiber_in, field_out, spec_out,
                            metrics_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_photonics_mode eff = ctx->mode;
    if ((eff == BM_PHOTONICS_CPU || eff == BM_PHOTONICS_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_fft;
    if (eff == BM_PHOTONICS_AUTO) {
        if (any_priv) eff = BM_PHOTONICS_GPU;
        else if (B >= 128u && N >= 128u) eff = BM_PHOTONICS_HETERO;
        else if (B >= 32u) eff = BM_PHOTONICS_GPU;
        else eff = BM_PHOTONICS_CPU;
    }

    const float *p_fi = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)field_in.buf).contents + field_in.off);
    const float *p_fb = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)fiber_in.buf).contents + fiber_in.off);
    float *p_fo = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)field_out.buf).contents + field_out.off);
    float *p_sp = (!any_priv && spec_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)spec_out.buf).contents + spec_out.off) : NULL;
    float *p_mt = (!any_priv && metrics_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)metrics_out.buf).contents + metrics_out.off) : NULL;

    if (eff == BM_PHOTONICS_CPU) {
        return bm_cpu_photonics_nlse_f32(p_fi, p_fb, p_fo, p_sp, p_mt, params,
                                         info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.85;
    if (eff == BM_PHOTONICS_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)N * 8ull);
        if (metrics_out.buf) step = lcm_u64(step, cacheline_step_u64(16ull));
        key = ph_shape_key(PHOP_NLSE, B, N, params->n_steps, params->flags);
        double frac = hetero_choose_frac(ctx, PHOP_NLSE, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_photonics_nlse_f32(p_fi, p_fb, p_fo, p_sp, p_mt, params,
                                           info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, PHOP_NLSE, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = nlse_encode_range(ctx, cb, sc, field_in, fiber_in, field_out, spec_out,
                           metrics_out, null_b, params, 0u, g_cnt,
                           (info != NULL && any_priv) ? 1 : 0, 1);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_photonics_cpu_nlse_range(
            p_fi, p_fb, p_fo, p_sp, p_mt, params, g_cnt, B,
            info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
            info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > PH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    int have_hw_gpu_ns = 0;
    if (info != NULL || (eff == BM_PHOTONICS_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        gpu_ns = have_hw_gpu_ns ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    PhStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_PHOTONICS_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, PHOP_NLSE, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && !have_hw_gpu_ns);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_fo, (size_t)g_cnt * N * 2u, 1u, &g_tot, &g_sc,
                              &g_ss, &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->iters_used = params->n_steps;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)N * 2.0));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5 Public GPU & HETERO API: pwe (2D Photonic-Crystal Bloch Bands)
// ---------------------------------------------------------------------------

static bm_status pwe_validate_bufs(
    id<MTLDevice> dev, bm_photonics_buf k_pts_in, bm_photonics_buf g_vecs_in,
    bm_photonics_buf eps_inv_in, bm_photonics_buf freq_out,
    bm_photonics_buf eigval_out, bm_photonics_buf modes_out,
    bm_photonics_buf summary, const bm_photonics_pwe_params *params,
    int *any_priv_out)
{
    uint32_t K = params->n_kpts, N = params->n_pw;
    uint32_t nb = params->n_bands == 0u ? N : params->n_bands;

    id<MTLBuffer> b_kp = (__bridge id<MTLBuffer>)k_pts_in.buf;
    id<MTLBuffer> b_gv = (__bridge id<MTLBuffer>)g_vecs_in.buf;
    id<MTLBuffer> b_ei = (__bridge id<MTLBuffer>)eps_inv_in.buf;
    id<MTLBuffer> b_fr = (__bridge id<MTLBuffer>)freq_out.buf;
    id<MTLBuffer> b_ev = (__bridge id<MTLBuffer>)eigval_out.buf;
    id<MTLBuffer> b_mo = (__bridge id<MTLBuffer>)modes_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_kp, k_pts_in.off, (size_t)K * 8u) ||
        !check_range(dev, b_gv, g_vecs_in.off, (size_t)N * 8u) ||
        !check_range(dev, b_ei, eps_inv_in.off, (size_t)N * N * 8u) ||
        !check_range(dev, b_fr, freq_out.off, (size_t)K * nb * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_ev != nil && !check_range(dev, b_ev, eigval_out.off, (size_t)K * nb * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_mo != nil &&
        !check_range(dev, b_mo, modes_out.off, (size_t)K * nb * N * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, PH_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const ph_mtl_range outs[] = {
        {b_fr, freq_out.off, (size_t)K * nb * 4u},
        {b_ev, eigval_out.off, b_ev != nil ? (size_t)K * nb * 4u : 0u},
        {b_mo, modes_out.off, b_mo != nil ? (size_t)K * nb * N * 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? PH_SUM_BYTES : 0u},
    };
    const ph_mtl_range ins[] = {
        {b_kp, k_pts_in.off, (size_t)K * 8u},
        {b_gv, g_vecs_in.off, (size_t)N * 8u},
        {b_ei, eps_inv_in.off, (size_t)N * N * 8u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_kp) || is_private_buf(b_gv) ||
                        is_private_buf(b_ei) || is_private_buf(b_fr) ||
                        is_private_buf(b_ev) || is_private_buf(b_mo) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status pwe_encode_range(
    bm_gpu_photonics *ctx, id<MTLCommandBuffer> cb, BmPhScratch *sc,
    bm_photonics_buf k_pts_in, bm_photonics_buf g_vecs_in,
    bm_photonics_buf eps_inv_in, bm_photonics_buf freq_out,
    bm_photonics_buf eigval_out, bm_photonics_buf modes_out,
    bm_photonics_buf summary, const bm_photonics_pwe_params *params,
    uint32_t b0, uint32_t b1, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, N = params->n_pw;
    uint32_t nb = params->n_bands == 0u ? N : params->n_bands;
    int tier = (N <= 32u) ? 0 : ((N <= 60u) ? 1 : 2);
    int want_vec = modes_out.buf != NULL;

    ph_need need;
    memset(&need, 0, sizeof need);
    size_t n2_8 = (size_t)N * N * 8u;
    if (tier == 2) {
        if ((size_t)span > (size_t)UINT32_MAX / n2_8) return BM_ERR_MEMORY;
        need.priv[SC_0] = (size_t)span * n2_8;
    }
    if (want_vec) {
        if ((size_t)span > (size_t)UINT32_MAX / n2_8) return BM_ERR_MEMORY;
        need.priv[SC_1] = (size_t)span * n2_8;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PhStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const ph_gpu_cache *c = lazy_cache_get(ctx);
    int k_sol = (tier == 0) ? K_PWE_SG32 : (tier == 1 ? K_PWE_TG64 : K_PWE_GEN);
    uint32_t tg_sz = (tier == 0) ? 32u : 64u;
    if (!pso_fits(c, K_PWE_VAL, 256u) ||
        (tier == 0 ? !pso_fits_sg32(c, k_sol, tg_sz) : !pso_fits(c, k_sol, tg_sz)) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(PhStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    PhPweP pp;
    memset(&pp, 0, sizeof pp);
    pp.b_start = b0; pp.b_end = b1; pp.N = N; pp.nb = nb;
    pp.pol = (uint32_t)params->pol;
    pp.mask = ((params->flags & BM_PHOTONICS_PWE_FLAG_REAL_SYM) != 0u ? 1u : 0u) |
              (eigval_out.buf != NULL ? 2u : 0u) |
              (want_vec ? 4u : 0u);
    pp.freq_fac = (float)((double)params->lattice_a / (2.0 * M_PI));

    uint32_t val_tgs = div_up(span > N * N ? span : N * N, 128u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_PWE_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_pts_in.buf offset:k_pts_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g_vecs_in.buf offset:g_vecs_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)eps_inv_in.buf offset:eps_inv_in.off atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:&pp length:sizeof pp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_sol]];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_pts_in.buf offset:k_pts_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g_vecs_in.buf offset:g_vecs_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)eps_inv_in.buf offset:eps_inv_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)freq_out.buf offset:freq_out.off atIndex:3];
    [enc setBuffer:(eigval_out.buf ? (__bridge id<MTLBuffer>)eigval_out.buf : dummy)
            offset:(eigval_out.buf ? eigval_out.off : 0u) atIndex:4];
    [enc setBuffer:(modes_out.buf ? (__bridge id<MTLBuffer>)modes_out.buf : dummy)
            offset:(modes_out.buf ? modes_out.off : 0u) atIndex:5];
    if (tier < 2) {
        [enc setBuffer:(want_vec ? sc->_priv[SC_1] : dummy) offset:0 atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&pp length:sizeof pp atIndex:8];
        size_t tri_el = ((size_t)N * (N + 1u)) >> 1u;
        size_t tg_b = (tri_el * 8u + 15u) & ~15u;
        [enc setThreadgroupMemoryLength:tg_b atIndex:0];
    } else {
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:6];
        [enc setBuffer:(want_vec ? sc->_priv[SC_1] : dummy) offset:0 atIndex:7];
        [enc setBuffer:stat_buf offset:0 atIndex:8];
        [enc setBytes:&pp length:sizeof pp atIndex:9];
    }
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)span * nb), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)freq_out.buf
                offset:freq_out.off + (size_t)b0 * nb * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_photonics_pwe_f32_encode(
    bm_gpu_photonics *ctx, void *cb_ptr, bm_photonics_buf k_pts_in,
    bm_photonics_buf g_vecs_in, bm_photonics_buf eps_inv_in,
    bm_photonics_buf freq_out, bm_photonics_buf eigval_out,
    bm_photonics_buf modes_out, bm_photonics_buf summary,
    const bm_photonics_pwe_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_photonics_pwe_params_check(params);
    if (st != BM_OK) return st;
    st = pwe_validate_bufs(ctx->dev, k_pts_in, g_vecs_in, eps_inv_in, freq_out,
                           eigval_out, modes_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = pwe_encode_range(ctx, cb, sc, k_pts_in, g_vecs_in, eps_inv_in,
                          freq_out, eigval_out, modes_out, summary, params, 0u,
                          params->n_kpts, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_photonics_pwe_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf k_pts_in,
    bm_photonics_buf g_vecs_in, bm_photonics_buf eps_inv_in,
    bm_photonics_buf freq_out, bm_photonics_buf eigval_out,
    bm_photonics_buf modes_out, const bm_photonics_pwe_params *params,
    bm_photonics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_photonics_pwe_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_photonics_buf null_b = {NULL, 0u};
    st = pwe_validate_bufs(ctx->dev, k_pts_in, g_vecs_in, eps_inv_in, freq_out,
                           eigval_out, modes_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_photonics_mode eff = ctx->mode;
    if ((eff == BM_PHOTONICS_CPU || eff == BM_PHOTONICS_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t K = params->n_kpts, N = params->n_pw;
    uint32_t nb = params->n_bands == 0u ? N : params->n_bands;
    if (eff == BM_PHOTONICS_AUTO) {
        if (any_priv) eff = BM_PHOTONICS_GPU;
        else if (K >= 256u && N >= 16u) eff = BM_PHOTONICS_HETERO;
        else if (K >= 64u) eff = BM_PHOTONICS_GPU;
        else eff = BM_PHOTONICS_CPU;
    }

    const float *p_kp = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)k_pts_in.buf).contents + k_pts_in.off);
    const float *p_gv = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)g_vecs_in.buf).contents + g_vecs_in.off);
    const float *p_ei = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)eps_inv_in.buf).contents + eps_inv_in.off);
    float *p_fr = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)freq_out.buf).contents + freq_out.off);
    float *p_ev = (!any_priv && eigval_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)eigval_out.buf).contents + eigval_out.off) : NULL;
    float *p_mo = (!any_priv && modes_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)modes_out.buf).contents + modes_out.off) : NULL;

    if (eff == BM_PHOTONICS_CPU) {
        return bm_cpu_photonics_pwe_f32(p_kp, p_gv, p_ei, p_fr, p_ev, p_mo,
                                        params, info);
    }

    uint32_t g_cnt = K;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_PHOTONICS_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)nb * 4ull);
        if (modes_out.buf) {
            step = lcm_u64(step, cacheline_step_u64((uint64_t)nb * N * 8ull));
        }
        key = ph_shape_key(PHOP_PWE, K, N, nb,
                           ((uint64_t)params->pol << 8) | params->flags |
                               (modes_out.buf ? 64ull : 0ull));
        double frac = hetero_choose_frac(ctx, PHOP_PWE, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(K, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_photonics_pwe_f32(p_kp, p_gv, p_ei, p_fr, p_ev, p_mo,
                                          params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, PHOP_PWE, key, 0u, K, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = K - g_cnt;
    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = pwe_encode_range(ctx, cb, sc, k_pts_in, g_vecs_in, eps_inv_in,
                          freq_out, eigval_out, modes_out, null_b, params, 0u,
                          g_cnt, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_photonics_cpu_pwe_range(
            p_kp, p_gv, p_ei, p_fr, p_ev, p_mo, params, g_cnt, K,
            info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
            info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > PH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    int have_hw_gpu_ns = 0;
    if (info != NULL || (eff == BM_PHOTONICS_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        gpu_ns = have_hw_gpu_ns ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    PhStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_PHOTONICS_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, PHOP_PWE, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && !have_hw_gpu_ns);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_fr, (size_t)g_cnt * nb, 1u, &g_tot, &g_sc,
                              &g_ss, &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->aux_count = nb;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)K * (double)nb));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6 Public GPU & HETERO API: circuit (Silicon PIC MZI + Ring + TCMT)
// ---------------------------------------------------------------------------

static bm_status circuit_validate_bufs(
    id<MTLDevice> dev, bm_photonics_buf sweep_in, bm_photonics_buf mzi_in,
    bm_photonics_buf drive_in, bm_photonics_buf ring_in,
    bm_photonics_buf smat_out, bm_photonics_buf power_out,
    bm_photonics_buf summary, const bm_photonics_circuit_params *params,
    int *any_priv_out)
{
    uint32_t B = params->n_sweeps, N = params->n_ports;
    uint32_t n_mzi = (N * (N - 1u)) / 2u;
    int sh_m = (params->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH) != 0u;
    int sh_r = (params->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS) != 0u;
    int need_mzi = (params->kind == BM_PHOTONICS_CIRCUIT_MZI ||
                    params->kind == BM_PHOTONICS_CIRCUIT_MZI_RING);
    int need_rng = (params->kind == BM_PHOTONICS_CIRCUIT_RING ||
                    params->kind == BM_PHOTONICS_CIRCUIT_MZI_RING);
    int is_kerr = (params->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT);

    size_t sw_bytes = is_kerr ? (size_t)B * 16u : (size_t)B * 4u;
    size_t mzi_bytes = need_mzi ? (sh_m ? 1u : (size_t)B) * n_mzi * 16u : 0u;
    size_t drv_bytes = is_kerr
                           ? (size_t)B * N * 16u
                           : (need_mzi && drive_in.buf != NULL
                                  ? (sh_m ? 1u : (size_t)B) * N * 4u
                                  : 0u);
    size_t rng_bytes = need_rng ? (sh_r ? 1u : (size_t)B) * N * 16u : 0u;
    size_t out_bytes =
        need_mzi ? (size_t)B * N * N * 8u : (size_t)B * N * 16u;

    id<MTLBuffer> b_sw = (__bridge id<MTLBuffer>)sweep_in.buf;
    id<MTLBuffer> b_mz = (__bridge id<MTLBuffer>)mzi_in.buf;
    id<MTLBuffer> b_dr = (__bridge id<MTLBuffer>)drive_in.buf;
    id<MTLBuffer> b_rg = (__bridge id<MTLBuffer>)ring_in.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)smat_out.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)power_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_sw, sweep_in.off, sw_bytes) ||
        !check_range(dev, b_so, smat_out.off, out_bytes)) {
        return BM_ERR_ARG;
    }
    if (need_mzi && !check_range(dev, b_mz, mzi_in.off, mzi_bytes)) {
        return BM_ERR_ARG;
    }
    if (is_kerr && !check_range(dev, b_dr, drive_in.off, drv_bytes)) {
        return BM_ERR_ARG;
    }
    if (need_mzi && b_dr != nil &&
        !check_range(dev, b_dr, drive_in.off, drv_bytes)) {
        return BM_ERR_ARG;
    }
    if (need_rng && !check_range(dev, b_rg, ring_in.off, rng_bytes)) {
        return BM_ERR_ARG;
    }
    if (b_po != nil &&
        !check_range(dev, b_po, power_out.off, (size_t)B * N * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, PH_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const ph_mtl_range outs[] = {
        {b_so, smat_out.off, out_bytes},
        {b_po, power_out.off, b_po != nil ? (size_t)B * N * 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? PH_SUM_BYTES : 0u},
    };
    const ph_mtl_range ins[] = {
        {b_sw, sweep_in.off, sw_bytes},
        {b_mz, mzi_in.off, mzi_bytes},
        {b_dr, drive_in.off, drv_bytes},
        {b_rg, ring_in.off, rng_bytes},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_sw) ||
                        (need_mzi && is_private_buf(b_mz)) ||
                        ((is_kerr || need_mzi) && is_private_buf(b_dr)) ||
                        (need_rng && is_private_buf(b_rg)) ||
                        is_private_buf(b_so) || is_private_buf(b_po) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status circuit_encode_range(
    bm_gpu_photonics *ctx, id<MTLCommandBuffer> cb, BmPhScratch *sc,
    bm_photonics_buf sweep_in, bm_photonics_buf mzi_in,
    bm_photonics_buf drive_in, bm_photonics_buf ring_in,
    bm_photonics_buf smat_out, bm_photonics_buf power_out,
    bm_photonics_buf summary, const bm_photonics_circuit_params *params,
    uint32_t b0, uint32_t b1, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, N = params->n_ports;
    uint32_t n_mzi = (N * (N - 1u)) / 2u;
    int need_mzi = (params->kind == BM_PHOTONICS_CIRCUIT_MZI ||
                    params->kind == BM_PHOTONICS_CIRCUIT_MZI_RING);

    ph_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PhStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const ph_gpu_cache *c = lazy_cache_get(ctx);
    int k_sol = K_CIRC_RING;
    uint32_t tg_sz = 256u;
    int need_sg32 = 0;
    if (params->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT) {
        k_sol = K_CIRC_KERR;
        tg_sz = 128u;
    } else if (need_mzi) {
        if (N <= 16u) { k_sol = K_CIRC_MZI_SG16; tg_sz = 128u; need_sg32 = 1; }
        else if (N <= 32u) { k_sol = K_CIRC_MZI_SG32; tg_sz = 32u; need_sg32 = 1; }
        else { k_sol = K_CIRC_MZI_TG64; tg_sz = 64u; }
    }
    if (!pso_fits(c, K_CIRC_VAL, 256u) ||
        (need_sg32 ? !pso_fits_sg32(c, k_sol, tg_sz) : !pso_fits(c, k_sol, tg_sz)) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(PhStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    PhCircP cp;
    memset(&cp, 0, sizeof cp);
    cp.b_start = b0; cp.b_end = b1; cp.N = N; cp.n_mzi = n_mzi;
    cp.kind = (uint32_t)params->kind;
    cp.n_steps = params->n_steps;
    cp.mask =
        ((params->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH) != 0u ? 1u : 0u) |
        ((params->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS) != 0u ? 2u : 0u) |
        ((params->flags & BM_PHOTONICS_CIRCUIT_FLAG_CASCADE_RINGS) != 0u ? 4u : 0u) |
        (drive_in.buf != NULL ? 8u : 0u) |
        (power_out.buf != NULL ? 16u : 0u);
    cp.dt = params->dt;
    cp.lambda_ref = params->lambda_ref;

    uint32_t val_tgs = div_up(span * (N > 4u ? N : 4u), 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_CIRC_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)sweep_in.buf offset:sweep_in.off atIndex:0];
    [enc setBuffer:(mzi_in.buf ? (__bridge id<MTLBuffer>)mzi_in.buf : dummy)
            offset:(mzi_in.buf ? mzi_in.off : 0u) atIndex:1];
    [enc setBuffer:(drive_in.buf ? (__bridge id<MTLBuffer>)drive_in.buf : dummy)
            offset:(drive_in.buf ? drive_in.off : 0u) atIndex:2];
    [enc setBuffer:(ring_in.buf ? (__bridge id<MTLBuffer>)ring_in.buf : dummy)
            offset:(ring_in.buf ? ring_in.off : 0u) atIndex:3];
    [enc setBuffer:stat_buf offset:0 atIndex:4];
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_sol]];
    if (params->kind == BM_PHOTONICS_CIRCUIT_RING) {
        [enc setBuffer:(__bridge id<MTLBuffer>)sweep_in.buf offset:sweep_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ring_in.buf offset:ring_in.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)smat_out.buf offset:smat_out.off atIndex:2];
        [enc setBuffer:(power_out.buf ? (__bridge id<MTLBuffer>)power_out.buf : dummy)
                offset:(power_out.buf ? power_out.off : 0u) atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else if (params->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT) {
        [enc setBuffer:(__bridge id<MTLBuffer>)sweep_in.buf offset:sweep_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)drive_in.buf offset:drive_in.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)smat_out.buf offset:smat_out.off atIndex:2];
        [enc setBuffer:(power_out.buf ? (__bridge id<MTLBuffer>)power_out.buf : dummy)
                offset:(power_out.buf ? power_out.off : 0u) atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(span * N, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setBuffer:(__bridge id<MTLBuffer>)sweep_in.buf offset:sweep_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)mzi_in.buf offset:mzi_in.off atIndex:1];
        [enc setBuffer:(drive_in.buf ? (__bridge id<MTLBuffer>)drive_in.buf : dummy)
                offset:(drive_in.buf ? drive_in.off : 0u) atIndex:2];
        [enc setBuffer:(ring_in.buf ? (__bridge id<MTLBuffer>)ring_in.buf : dummy)
                offset:(ring_in.buf ? ring_in.off : 0u) atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)smat_out.buf offset:smat_out.off atIndex:4];
        [enc setBuffer:(power_out.buf ? (__bridge id<MTLBuffer>)power_out.buf : dummy)
                offset:(power_out.buf ? power_out.off : 0u) atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&cp length:sizeof cp atIndex:7];
        uint32_t mzi_tgs = (k_sol == K_CIRC_MZI_SG16) ? div_up(span, 8u) : span;
        [enc dispatchThreadgroups:MTLSizeMake(mzi_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    }

    if (summary.buf != NULL || want_diag) {
        size_t per_b_fl = need_mzi ? ((size_t)N * N * 2u) : ((size_t)N * 4u);
        uint32_t cfg[4] = {(uint32_t)((size_t)span * per_b_fl), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)smat_out.buf
                offset:smat_out.off + (size_t)b0 * per_b_fl * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_photonics_circuit_f32_encode(
    bm_gpu_photonics *ctx, void *cb_ptr, bm_photonics_buf sweep_in,
    bm_photonics_buf mzi_in, bm_photonics_buf drive_in,
    bm_photonics_buf ring_in, bm_photonics_buf smat_out,
    bm_photonics_buf power_out, bm_photonics_buf summary,
    const bm_photonics_circuit_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_photonics_circuit_params_check(params);
    if (st != BM_OK) return st;
    st = circuit_validate_bufs(ctx->dev, sweep_in, mzi_in, drive_in, ring_in,
                               smat_out, power_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = circuit_encode_range(ctx, cb, sc, sweep_in, mzi_in, drive_in, ring_in,
                              smat_out, power_out, summary, params, 0u,
                              params->n_sweeps, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_photonics_circuit_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf sweep_in, bm_photonics_buf mzi_in,
    bm_photonics_buf drive_in, bm_photonics_buf ring_in,
    bm_photonics_buf smat_out, bm_photonics_buf power_out,
    const bm_photonics_circuit_params *params, bm_photonics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_photonics_circuit_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_photonics_buf null_b = {NULL, 0u};
    st = circuit_validate_bufs(ctx->dev, sweep_in, mzi_in, drive_in, ring_in,
                               smat_out, power_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_photonics_mode eff = ctx->mode;
    if ((eff == BM_PHOTONICS_CPU || eff == BM_PHOTONICS_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->n_sweeps, N = params->n_ports;
    int need_mzi = (params->kind == BM_PHOTONICS_CIRCUIT_MZI ||
                    params->kind == BM_PHOTONICS_CIRCUIT_MZI_RING);
    int is_kerr = (params->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT);
    if (eff == BM_PHOTONICS_AUTO) {
        if (any_priv) eff = BM_PHOTONICS_GPU;
        else if (B >= 512u) eff = BM_PHOTONICS_HETERO;
        else if (B >= 128u) eff = BM_PHOTONICS_GPU;
        else eff = BM_PHOTONICS_CPU;
    }

    const float *p_sw = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sweep_in.buf).contents + sweep_in.off);
    const float *p_mz = (!any_priv && mzi_in.buf) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)mzi_in.buf).contents + mzi_in.off) : NULL;
    const float *p_dr = (!any_priv && drive_in.buf) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)drive_in.buf).contents + drive_in.off) : NULL;
    const float *p_rg = (!any_priv && ring_in.buf) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)ring_in.buf).contents + ring_in.off) : NULL;
    float *p_so = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)smat_out.buf).contents + smat_out.off);
    float *p_po = (!any_priv && power_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)power_out.buf).contents + power_out.off) : NULL;

    if (eff == BM_PHOTONICS_CPU) {
        return bm_cpu_photonics_circuit_f32(p_sw, p_mz, p_dr, p_rg, p_so, p_po,
                                            params, info);
    }

    size_t per_b_fl = need_mzi ? ((size_t)N * N * 2u) : ((size_t)N * 4u);
    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.55;
    if (eff == BM_PHOTONICS_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)per_b_fl * 4ull);
        if (power_out.buf) {
            step = lcm_u64(step, cacheline_step_u64((uint64_t)N * 8ull));
        }
        key = ph_shape_key(PHOP_CIRCUIT, B, N,
                           ((uint64_t)params->kind << 16) | params->n_steps,
                           params->flags);
        double frac = hetero_choose_frac(ctx, PHOP_CIRCUIT, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_photonics_circuit_f32(p_sw, p_mz, p_dr, p_rg, p_so,
                                              p_po, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, PHOP_CIRCUIT, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmPhScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = circuit_encode_range(ctx, cb, sc, sweep_in, mzi_in, drive_in, ring_in,
                              smat_out, power_out, null_b, params, 0u, g_cnt,
                              (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_photonics_cpu_circuit_range(
            p_sw, p_mz, p_dr, p_rg, p_so, p_po, params, g_cnt, B,
            info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
            info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > PH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    int have_hw_gpu_ns = 0;
    if (info != NULL || (eff == BM_PHOTONICS_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        gpu_ns = have_hw_gpu_ns ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    PhStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_PHOTONICS_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, PHOP_CIRCUIT, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && !have_hw_gpu_ns);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_so, (size_t)g_cnt * per_b_fl, 1u, &g_tot,
                              &g_sc, &g_ss, &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->iters_used = is_kerr ? params->n_steps : 0u;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)per_b_fl));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}
