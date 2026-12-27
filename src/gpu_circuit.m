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

#include <baremetal/circuit.h>
#include <baremetal/timing.h>

// Hidden CPU workers from src/cpu_circuit.c for BM_CIRCUIT_HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_circuit_stats_f32(const float *v, size_t count, int cpx, double *rms_out,
                     double *peak_out);
__attribute__((visibility("hidden"))) bm_status
bm_circuit_cpu_device_eval_range(const uint32_t *types, const float *voltages,
                                 const float *model, float *out,
                                 const bm_circuit_device_params *p, uint32_t d0,
                                 uint32_t d1);
__attribute__((visibility("hidden"))) bm_status
bm_circuit_cpu_dc_solve_range(const float *g_lin, const float *i_src,
                              const bm_circuit_nl_topo *nl_topo,
                              const float *nl_params, const float *v_init,
                              float *v_out, const bm_circuit_dc_params *p,
                              uint32_t c0, uint32_t c1, uint32_t *max_iters_out,
                              uint32_t *conv_out, uint32_t *tot_iters_out,
                              double *max_res_out);
__attribute__((visibility("hidden"))) bm_status
bm_circuit_cpu_transient_range(
    const float *g_lin, const float *c_mat, const float *u_dc,
    const float *u_ac, const bm_circuit_nl_topo *nl_topo,
    const float *nl_params, const float *x0, float *x_out, float *probe_out,
    const bm_circuit_transient_params *p, uint32_t c0, uint32_t c1,
    uint32_t *max_iters_out, uint32_t *conv_out, uint32_t *tot_iters_out);
__attribute__((visibility("hidden"))) bm_status
bm_circuit_cpu_ac_sweep_range(const float *g_mat, const float *c_mat,
                              const float *i_rhs, const float *freqs_hz,
                              float *v_out, float *bode_out,
                              const bm_circuit_ac_params *p, uint32_t c0,
                              uint32_t c1, uint32_t k0, uint32_t k1);

#define CKT_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CKT_HETERO_CAL_CALLS 6u
#define CKT_HETERO_RATE_WEIGHT 0.35
#define CKT_HETERO_SNAP_RATIO 1.15
#define CKT_HETERO_OH_CAP_NS 150000ull
#define CKT_HETERO_HYSTERESIS 0.015
#define CKT_HETERO_MIN_FRAC 0.08
#define CKT_HETERO_MAX_FRAC 0.96
#define CKT_TG 256u
#define CKT_RED_MAX_TGS 256u
#define CKT_PDN_TILE_X 16u
#define CKT_PDN_TILE_Y 16u
#define CKT_PDN_ARG_U32 12u // 4 indirect slots * 3 uints

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_circuit_mode m)
{
    return m >= BM_CIRCUIT_AUTO && m <= BM_CIRCUIT_HETERO;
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

typedef struct ckt_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} ckt_mtl_range;

static inline int mtl_ranges_overlap(ckt_mtl_range a, ckt_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const ckt_mtl_range *outs, size_t n_outs,
                              const ckt_mtl_range *ins, size_t n_ins)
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

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     uint32_t want)
{
    if (pso == nil || (uint32_t)pso.maxTotalThreadsPerThreadgroup < want) {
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
    if (a == 0ull || b == 0ull) return a > b ? a : b;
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

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

// ---------------------------------------------------------------------------
// Host <-> MSL Layout-Matched State & Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_ckt_state {
    uint32_t err;          // bit0 = NONFINITE, bit1 = RANGE
    uint32_t iters;        // PDN iters or max NR iters
    uint32_t conv;         // converged circuits or PDN 0/1
    uint32_t tot_nr;       // total NR iterations
    uint32_t done;         // PDN early-exit / error halt
    uint32_t frozen;       // PDN fixed-iter freeze after tol hit
    uint32_t max_iters;
    uint32_t fixed;
    uint32_t use_cheb;
    uint32_t b_nz;
    uint32_t max_res_bits; // unsigned ordered float bits for atomic max
    uint32_t g_scale_bits; // unsigned ordered float bits for atomic max
    uint32_t b_scale_bits; // unsigned ordered float bits for atomic max
    uint32_t pad0;
    float rtol;
    float g_scale;
    float b_scale;
    float b2_hi, b2_lo;
    float r2_hi, r2_lo;
    float rz_hi, rz_lo;
    float pq_hi, pq_lo;
    float alpha, beta;
    float nrm_scale;
    float nrm_hi, nrm_lo;
    float nrm_pk;
    float nrm_root;
} gpu_ckt_state;

_Static_assert(sizeof(gpu_ckt_state) == 128u, "CktState layout");
_Static_assert(sizeof(bm_circuit_nl_topo) == 20u, "NlTopo layout");

typedef struct gpu_dev_p {
    uint32_t d0, count, use_pnjlim, pad0;
} gpu_dev_p;

typedef struct gpu_dc_p {
    uint32_t c0, count, n_mna, n_nl;
    uint32_t n_vnodes, max_iters, has_vinit, use_pnjlim;
    uint32_t use_gmin, shared_topo, pad0, pad1;
    float vtol, itol, vstep_max, pad2;
} gpu_dc_p;

typedef struct gpu_tr_p {
    uint32_t c0, count, n_mna, n_nl;
    uint32_t n_steps, integ, has_uac, has_probe;
    uint32_t max_nr, probe_node, use_pnjlim, shared_topo;
    float dt, omega_src, phi_src, vtol;
    float itol, vstep_max, pad0, pad1;
} gpu_tr_p;

typedef struct gpu_ac_p {
    uint32_t c0, n_ckt_slice, k0, n_freq_slice;
    uint32_t n_freq_tot, n_mna, has_bode, probe_node;
    uint32_t unwrap, pad0, pad1, pad2;
} gpu_ac_p;

typedef struct gpu_pdn_p {
    uint32_t ny, nx, max_iters, fixed;
    uint32_t use_cheb, is_tr, is_bdf2, n_tgs_1d;
    uint32_t n_tgs_2d, gx_2d, gy_2d, pad0;
    float rtol, alpha_c, b_c1, b_c2;
} gpu_pdn_p;

typedef struct gpu_red_p {
    uint32_t count, cpx, n_tgs, write_sum;
    uint32_t write_iters, check_only, pad0, pad1;
} gpu_red_p;

// ---------------------------------------------------------------------------
// MSL Part 1: State, TwoSum, Safe Math, Summary Reductions & Device Eval
// ---------------------------------------------------------------------------

static NSString *ckt_msl_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define CKT_TG 256u\n"
        "#define CKT_MAX_MNA 48u\n"
        "#define CKT_MIN_PIVOT 1.0e-30f\n"
        "#define CKT_PI 3.14159265358979323846f\n"
        "#define CKT_TWO_PI 6.28318530717958647692f\n"
        "#define CKT_SQRT2 1.41421356237309504880f\n"
        "#define CKT_TR_GAMMA 0.58578643762690495120f\n"
        "#define CKT_TR_ALPHA 3.41421356237309504880f\n"
        "#define CKT_TR_BG    4.12132034355964257320f\n"
        "#define CKT_TR_BN    0.70710678118654752440f\n"
        "#define CKT_CHEB_INV_C 0.97560975609756097561f\n"
        "#define CKT_CHEB_W2    1.82616420739405870000f\n"
        "#define CKT_CHEB_W3    1.70370623344303380000f\n"
        "#define CKT_DEV_DIODE 0u\n"
        "#define CKT_DEV_NMOS  1u\n"
        "#define CKT_DEV_PMOS  2u\n"
        "#define CKT_DEV_NPN   3u\n"
        "#define CKT_DEV_PNP   4u\n"
        "\n"
        "struct CktState {\n"
        "    atomic_uint err, iters, conv, tot_nr;\n"
        "    uint done, frozen, max_iters, fixed;\n"
        "    uint use_cheb, b_nz;\n"
        "    atomic_uint max_res_bits, g_scale_bits, b_scale_bits;\n"
        "    uint pad0;\n"
        "    float rtol, g_scale, b_scale;\n"
        "    float b2_hi, b2_lo, r2_hi, r2_lo;\n"
        "    float rz_hi, rz_lo, pq_hi, pq_lo;\n"
        "    float alpha, beta;\n"
        "    float nrm_scale, nrm_hi, nrm_lo, nrm_pk, nrm_root;\n"
        "};\n"
        "struct NlTopo { uint type; int n0, n1, n2, n3; };\n"
        "struct DevP { uint d0, count, use_pnjlim, pad0; };\n"
        "struct DcP {\n"
        "    uint c0, count, n_mna, n_nl;\n"
        "    uint n_vnodes, max_iters, has_vinit, use_pnjlim;\n"
        "    uint use_gmin, shared_topo, pad0, pad1;\n"
        "    float vtol, itol, vstep_max, pad2;\n"
        "};\n"
        "struct TrP {\n"
        "    uint c0, count, n_mna, n_nl;\n"
        "    uint n_steps, integ, has_uac, has_probe;\n"
        "    uint max_nr, probe_node, use_pnjlim, shared_topo;\n"
        "    float dt, omega_src, phi_src, vtol;\n"
        "    float itol, vstep_max, pad0, pad1;\n"
        "};\n"
        "struct AcP {\n"
        "    uint c0, n_ckt_slice, k0, n_freq_slice;\n"
        "    uint n_freq_tot, n_mna, has_bode, probe_node;\n"
        "    uint unwrap, pad0, pad1, pad2;\n"
        "};\n"
        "struct PdnP {\n"
        "    uint ny, nx, max_iters, fixed;\n"
        "    uint use_cheb, is_tr, is_bdf2, n_tgs_1d;\n"
        "    uint n_tgs_2d, gx_2d, gy_2d, pad0;\n"
        "    float rtol, alpha_c, b_c1, b_c2;\n"
        "};\n"
        "struct RedP {\n"
        "    uint count, cpx, n_tgs, write_sum;\n"
        "    uint write_iters, check_only, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline void mark_err(device CktState *st, uint eb) {\n"
        "    if (eb != 0u) atomic_fetch_or_explicit(&st->err, eb, memory_order_relaxed);\n"
        "}\n"
        "static inline void atomic_max_nonneg_f32(device atomic_uint *slot, float v) {\n"
        "    uint u = (v == 0.0f) ? 0u : as_type<uint>(v);\n"
        "    atomic_fetch_max_explicit(slot, u, memory_order_relaxed);\n"
        "}\n"
        "static inline float2 two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = two_sum(a.x, b.x);\n"
        "    float t = s.y + a.y + b.y;\n"
        "    return two_sum(s.x, t);\n"
        "}\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = two_sum(a.x, b);\n"
        "    return two_sum(s.x, s.y + a.y);\n"
        "}\n"
        "static inline float safe_hypot2(float a, float b) {\n"
        "    float aa = fabs(a), bb = fabs(b);\n"
        "    float mx = max(aa, bb);\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    if (mx > 1.0e18f || mx < 1.0e-18f) {\n"
        "        float ra = aa / mx, rb = bb / mx;\n"
        "        return mx * precise::sqrt(ra * ra + rb * rb);\n"
        "    }\n"
        "    return precise::sqrt(aa * aa + bb * bb);\n"
        "}\n"
        "static inline float2 cdiv_safe(float2 a, float2 b) {\n"
        "    float s = max(fabs(b.x), fabs(b.y));\n"
        "    if (!(s > 0.0f)) return float2(NAN, NAN);\n"
        "    float2 bs = b / s;\n"
        "    float m2 = bs.x * bs.x + bs.y * bs.y;\n"
        "    float2 as = a / s;\n"
        "    return float2((as.x * bs.x + as.y * bs.y) / m2,\n"
        "                  (as.y * bs.x - as.x * bs.y) / m2);\n"
        "}\n"
        "static inline float spice_pnjlim(float vnew, float vold, float nvt, float vcrit) {\n"
        "    if (vnew > vcrit && fabs(vnew - vold) > 2.0f * nvt) {\n"
        "        if (vold > 0.0f) {\n"
        "            float arg = 1.0f + (vnew - vold) / nvt;\n"
        "            if (arg > 0.0f) return vold + nvt * precise::log(arg);\n"
        "            return vcrit;\n"
        "        }\n"
        "        return nvt * precise::log(max(vnew / nvt, 1.0e-30f));\n"
        "    }\n"
        "    return vnew;\n"
        "}\n"
        "static inline void diode_exp_lin(float v, float isat, float nvt, float vmax,\n"
        "                                 thread float &i_out, thread float &g_out) {\n"
        "    float x_lim = min(vmax / nvt, 60.0f);\n"
        "    float x = v / nvt;\n"
        "    if (x <= -60.0f) {\n"
        "        i_out = -isat; g_out = 0.0f;\n"
        "    } else if (x <= x_lim) {\n"
        "        float ex, em1;\n"
        "        if (fabs(x) < 1.0e-3f) {\n"
        "            em1 = x * (1.0f + x * (0.5f + x * (0.16666667f + x * 0.041666668f)));\n"
        "            ex = 1.0f + em1;\n"
        "        } else {\n"
        "            ex = precise::exp(x);\n"
        "            em1 = ex - 1.0f;\n"
        "        }\n"
        "        i_out = isat * em1;\n"
        "        g_out = (isat / nvt) * ex;\n"
        "    } else {\n"
        "        float ex = precise::exp(x_lim);\n"
        "        i_out = isat * (ex * (1.0f + (x - x_lim)) - 1.0f);\n"
        "        g_out = (isat / nvt) * ex;\n"
        "    }\n"
        "}\n"
        "static inline void ekv_q_sig(float x, thread float &q_out, thread float &sig_out) {\n"
        "    if (x > 20.0f) {\n"
        "        q_out = x; sig_out = 1.0f;\n"
        "    } else if (x < -20.0f) {\n"
        "        float ex = (x < -80.0f) ? 0.0f : precise::exp(x);\n"
        "        q_out = ex; sig_out = ex;\n"
        "    } else {\n"
        "        float ex = precise::exp(x);\n"
        "        q_out = precise::log(1.0f + ex);\n"
        "        sig_out = ex / (1.0f + ex);\n"
        "    }\n"
        "}\n"
        "static inline float diode_dep_cap(float vd, float cj0, float vj, float mj) {\n"
        "    if (cj0 <= 0.0f) return 0.0f;\n"
        "    float u = vd / vj;\n"
        "    if (u <= 0.5f) return cj0 * precise::exp(-mj * precise::log(1.0f - u));\n"
        "    float f1 = precise::exp(-(1.0f + mj) * (-0.6931471805599453f));\n"
        "    return cj0 * f1 * (0.5f * (1.0f - mj) + mj * u);\n"
        "}\n"
        "static inline uint check_device_params(uint type, float4 p0, float4 p1) {\n"
        "    if (type == CKT_DEV_DIODE) {\n"
        "        return (!(p0.x > 0.0f) || !(p0.y > 0.0f) || !(p0.z >= 0.0f) || !(p0.w > 0.0f) ||\n"
        "                !(p1.x >= 0.0f) || !(p1.y > 0.0f) || !(p1.z > 0.0f) || !(p1.z <= 0.9f) || !(p1.w >= 0.0f)) ? 2u : 0u;\n"
        "    }\n"
        "    if (type == CKT_DEV_NMOS || type == CKT_DEV_PMOS) {\n"
        "        return (!(p0.x > 0.0f) || !(p0.y > 0.0f) || !(p0.z >= 0.0f) || !(p0.w >= 0.0f) ||\n"
        "                !(p1.x > 0.0f) || !(p1.y > 0.0f) || !(p1.z >= 0.0f) || !(p1.w >= 0.0f)) ? 2u : 0u;\n"
        "    }\n"
        "    if (type == CKT_DEV_NPN || type == CKT_DEV_PNP) {\n"
        "        return (!(p0.x > 0.0f) || !(p0.y > 0.0f) || !(p0.z > 0.0f) || !(p0.w > 0.0f) ||\n"
        "                !(p1.x >= 0.0f) || !(p1.y > 0.0f) || !(p1.z >= 0.0f) || !(p1.w >= 0.0f)) ? 2u : 0u;\n"
        "    }\n"
        "    return 2u;\n"
        "}\n"
        "static inline uint eval_one_device(uint type, float4 v, float4 p0, float4 p1,\n"
        "                                   uint use_pnjlim, thread float4 &o0, thread float4 &o1) {\n"
        "    bool nf = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w) ||\n"
        "              !isfinite(p0.x) || !isfinite(p0.y) || !isfinite(p0.z) || !isfinite(p0.w) ||\n"
        "              !isfinite(p1.x) || !isfinite(p1.y) || !isfinite(p1.z) || !isfinite(p1.w);\n"
        "    if (nf) return 1u;\n"
        "    if (type == CKT_DEV_DIODE) {\n"
        "        float isat = p0.x, nvt = p0.y, gmin = p0.z, vmax = p0.w;\n"
        "        float cj0 = p1.x, vj = p1.y, mj = p1.z, tau_t = p1.w;\n"
        "        if (!(isat > 0.0f) || !(nvt > 0.0f) || !(gmin >= 0.0f) || !(vmax > 0.0f) ||\n"
        "            !(cj0 >= 0.0f) || !(vj > 0.0f) || !(mj > 0.0f) || !(mj <= 0.9f) || !(tau_t >= 0.0f)) {\n"
        "            return 2u;\n"
        "        }\n"
        "        float vd = v.x;\n"
        "        if (use_pnjlim != 0u) {\n"
        "            float arg = nvt / (CKT_SQRT2 * isat);\n"
        "            float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "            vd = spice_pnjlim(vd, v.y, nvt, vcrit);\n"
        "        }\n"
        "        float id_e, gd_e;\n"
        "        diode_exp_lin(vd, isat, nvt, vmax, id_e, gd_e);\n"
        "        float id = id_e + gmin * vd;\n"
        "        float gd = gd_e + gmin;\n"
        "        float cj = diode_dep_cap(vd, cj0, vj, mj) + tau_t * gd;\n"
        "        if (!isfinite(id) || !isfinite(gd) || !isfinite(cj) || !isfinite(vd)) return 1u;\n"
        "        o0 = float4(id, gd, cj, vd);\n"
        "        o1 = float4(0.0f);\n"
        "        return 0u;\n"
        "    }\n"
        "    if (type == CKT_DEV_NMOS || type == CKT_DEV_PMOS) {\n"
        "        float kp = p0.x, vth0 = p0.y, lam = p0.z, gam = p0.w;\n"
        "        float phi2 = p1.x, u_sub = p1.y, cox = p1.z, gmin = p1.w;\n"
        "        if (!(kp > 0.0f) || !(vth0 > 0.0f) || !(lam >= 0.0f) || !(gam >= 0.0f) ||\n"
        "            !(phi2 > 0.0f) || !(u_sub > 0.0f) || !(cox >= 0.0f) || !(gmin >= 0.0f)) {\n"
        "            return 2u;\n"
        "        }\n"
        "        float s = (type == CKT_DEV_NMOS) ? 1.0f : -1.0f;\n"
        "        float vgs = s * (v.x - v.z);\n"
        "        float vds = s * (v.y - v.z);\n"
        "        float vbs = s * (v.w - v.z);\n"
        "        float cb = 0.1f * phi2;\n"
        "        float ub = phi2 - vbs;\n"
        "        float rb = safe_hypot2(ub, cb);\n"
        "        float sb = (ub >= 0.0f) ? (0.5f * (ub + rb)) : (0.5f * cb * cb / (rb - ub));\n"
        "        float dsb = 0.5f * (1.0f + ub / rb);\n"
        "        float rb0 = safe_hypot2(phi2, cb);\n"
        "        float sb0 = 0.5f * (phi2 + rb0);\n"
        "        float sq_sb = precise::sqrt(sb);\n"
        "        float sq_sb0 = precise::sqrt(sb0);\n"
        "        float vth = vth0 + gam * (sq_sb - sq_sb0);\n"
        "        float dvth_dvbs = -gam * dsb / (2.0f * sq_sb);\n"
        "        float inv_2u = 0.5f / u_sub;\n"
        "        float qf, sigf, qr, sigr;\n"
        "        ekv_q_sig((vgs - vth) * inv_2u, qf, sigf);\n"
        "        ekv_q_sig((vgs - vds - vth) * inv_2u, qr, sigr);\n"
        "        float if_n = qf * qf, ir_n = qr * qr;\n"
        "        float dif = 2.0f * qf * sigf, dir = 2.0f * qr * sigr;\n"
        "        float dc = 0.01f;\n"
        "        float rc = safe_hypot2(vds, dc);\n"
        "        float clm = 1.0f + lam * (rc - dc);\n"
        "        float dclm = lam * (vds / rc);\n"
        "        float ispec = 2.0f * kp * u_sub * u_sub;\n"
        "        float sc_g = kp * u_sub;\n"
        "        float id_diff = if_n - ir_n;\n"
        "        float ids = s * (ispec * id_diff * clm + gmin * vds);\n"
        "        float gm = sc_g * (dif - dir) * clm;\n"
        "        float gds = sc_g * dir * clm + ispec * id_diff * dclm + gmin;\n"
        "        float gmb = -gm * dvth_dvbs;\n"
        "        float qsum = qf + qr;\n"
        "        float w_ch = (qsum > 1.0e18f) ? 1.0f : ((qsum * qsum) / (qsum * qsum + 1.0f));\n"
        "        float ra = (qsum > 1.0e-30f) ? (qf / qsum) : 0.5f;\n"
        "        float rbm = (qsum > 1.0e-30f) ? (qr / qsum) : 0.5f;\n"
        "        float cgs = w_ch * (2.0f / 3.0f) * cox * (1.0f - rbm * rbm);\n"
        "        float cgd = w_ch * (2.0f / 3.0f) * cox * (1.0f - ra * ra);\n"
        "        float cgb = (1.0f - w_ch) * cox;\n"
        "        if (!isfinite(ids) || !isfinite(gm) || !isfinite(gds) || !isfinite(gmb) ||\n"
        "            !isfinite(cgs) || !isfinite(cgd) || !isfinite(cgb) || !isfinite(vth)) return 1u;\n"
        "        o0 = float4(ids, gm, gds, gmb);\n"
        "        o1 = float4(cgs, cgd, cgb, vth);\n"
        "        return 0u;\n"
        "    }\n"
        "    if (type == CKT_DEV_NPN || type == CKT_DEV_PNP) {\n"
        "        float isat = p0.x, bf = p0.y, br = p0.z, nvt = p0.w;\n"
        "        float vaf = p1.x, vmax = p1.y, gmin = p1.z, cje = p1.w;\n"
        "        if (!(isat > 0.0f) || !(bf > 0.0f) || !(br > 0.0f) || !(nvt > 0.0f) ||\n"
        "            !(vaf >= 0.0f) || !(vmax > 0.0f) || !(gmin >= 0.0f) || !(cje >= 0.0f)) {\n"
        "            return 2u;\n"
        "        }\n"
        "        float s = (type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "        float vbe = s * (v.y - v.z);\n"
        "        float vbc = s * (v.y - v.x);\n"
        "        float vce = vbe - vbc;\n"
        "        float i_f, g_f, i_r, g_r;\n"
        "        diode_exp_lin(vbe, isat, nvt, vmax, i_f, g_f);\n"
        "        diode_exp_lin(vbc, isat, nvt, vmax, i_r, g_r);\n"
        "        float early = 1.0f, dearly = 0.0f;\n"
        "        if (vaf > 0.0f) {\n"
        "            float t = (1.0f + vce / vaf) - 0.25f;\n"
        "            float r = safe_hypot2(t, 0.1f);\n"
        "            early = 0.25f + ((t >= 0.0f) ? (0.5f * (t + r)) : (0.005f / (r - t)));\n"
        "            dearly = 0.5f * (1.0f + t / r) / vaf;\n"
        "        }\n"
        "        float inv_bf = 1.0f / bf, inv_br = 1.0f / br;\n"
        "        float ic = s * ((i_f - i_r) * early - i_r * inv_br - gmin * vbc);\n"
        "        float ib = s * (i_f * inv_bf + i_r * inv_br + gmin * (vbe + vbc));\n"
        "        float ie = -(ic + ib);\n"
        "        float gm = (g_f - g_r) * early - g_r * inv_br - gmin;\n"
        "        float gpi = g_f * inv_bf + g_r * inv_br + 2.0f * gmin;\n"
        "        float go = g_r * early + (i_f - i_r) * dearly + g_r * inv_br + gmin;\n"
        "        float gmu = g_r * inv_br + gmin;\n"
        "        float cbe = (cje > 0.0f) ? diode_dep_cap(vbe, cje, 0.7f, 0.33333334f) : 0.0f;\n"
        "        if (!isfinite(ic) || !isfinite(ib) || !isfinite(gpi) || !isfinite(gm) ||\n"
        "            !isfinite(go) || !isfinite(gmu) || !isfinite(ie) || !isfinite(cbe)) return 1u;\n"
        "        o0 = float4(ic, ib, gpi, gm);\n"
        "        o1 = float4(go, gmu, ie, cbe);\n"
        "        return 0u;\n"
        "    }\n"
        "    return 2u;\n"
        "}\n"
        "\n"
        "kernel void ckt_zero_u32(device uint *dst [[buffer(0)]], constant uint &n [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) dst[gid] = 0u;\n"
        "}\n"
        "\n"
        "// Overflow-proof componentwise L_inf pass 1.\n"
        "kernel void ckt_red_max1(device const float *v [[buffer(0)]],\n"
        "                         device float *part_mx [[buffer(1)]],\n"
        "                         device CktState *st [[buffer(2)]],\n"
        "                         constant RedP &P [[buffer(3)]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]],\n"
        "                         uint ng [[threadgroups_per_grid]],\n"
        "                         uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sm[8];\n"
        "    ulong nf = (P.cpx != 0u) ? (2ul * ulong(P.count)) : ulong(P.count);\n"
        "    float mx = 0.0f;\n"
        "    bool nf_hit = false;\n"
        "    for (ulong i = ulong(tgid) * CKT_TG + lid; i < nf; i += ulong(ng) * CKT_TG) {\n"
        "        float x = v[i];\n"
        "        if (!isfinite(x)) nf_hit = true;\n"
        "        else mx = max(mx, fabs(x));\n"
        "    }\n"
        "    if (simd_any(nf_hit) && ((lid & 31u) == 0u)) mark_err(st, 1u);\n"
        "    mx = simd_max(mx);\n"
        "    if ((lid & 31u) == 0u) sm[lid >> 5u] = mx;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float m = sm[0];\n"
        "        for (uint s = 1u; s < 8u; s++) m = max(m, sm[s]);\n"
        "        part_mx[tgid] = m;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ckt_red_max2(device const float *part_mx [[buffer(0)]],\n"
        "                         device CktState *st [[buffer(1)]],\n"
        "                         constant RedP &P [[buffer(2)]],\n"
        "                         uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sm[8];\n"
        "    float mx = 0.0f;\n"
        "    for (uint i = lid; i < P.n_tgs; i += CKT_TG) mx = max(mx, part_mx[i]);\n"
        "    mx = simd_max(mx);\n"
        "    if ((lid & 31u) == 0u) sm[lid >> 5u] = mx;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float m = sm[0];\n"
        "        for (uint s = 1u; s < 8u; s++) m = max(m, sm[s]);\n"
        "        st->nrm_scale = m;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Scaled squared norm with direct /sc division and 48-bit Knuth TwoSum.\n"
        "kernel void ckt_red_sq1(device const float *v [[buffer(0)]],\n"
        "                        device float4 *part_sq [[buffer(1)]],\n"
        "                        device CktState *st [[buffer(2)]],\n"
        "                        constant RedP &P [[buffer(3)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint ng [[threadgroups_per_grid]],\n"
        "                        uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sm[8];\n"
        "    float sc = st->nrm_scale;\n"
        "    float2 acc = float2(0.0f);\n"
        "    float pk = 0.0f;\n"
        "    if (sc > 0.0f && P.check_only == 0u) {\n"
        "        for (ulong i = ulong(tgid) * CKT_TG + lid; i < ulong(P.count); i += ulong(ng) * CKT_TG) {\n"
        "            float m2;\n"
        "            if (P.cpx != 0u) {\n"
        "                float xr = v[2ul * i] / sc;\n"
        "                float xi = v[2ul * i + 1ul] / sc;\n"
        "                m2 = xr * xr + xi * xi;\n"
        "            } else {\n"
        "                float x = v[i] / sc;\n"
        "                m2 = x * x;\n"
        "            }\n"
        "            acc = df_add_f(acc, m2);\n"
        "            pk = max(pk, m2);\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        acc = df_add(acc, float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off)));\n"
        "    }\n"
        "    pk = simd_max(pk);\n"
        "    if ((lid & 31u) == 0u) sm[lid >> 5u] = float4(acc.x, acc.y, pk, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 a = sm[0].xy;\n"
        "        float pm = sm[0].z;\n"
        "        for (uint s = 1u; s < 8u; s++) {\n"
        "            a = df_add(a, sm[s].xy);\n"
        "            pm = max(pm, sm[s].z);\n"
        "        }\n"
        "        part_sq[tgid] = float4(a.x, a.y, pm, 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ckt_red_sq2(device const float4 *part_sq [[buffer(0)]],\n"
        "                        device CktState *st [[buffer(1)]],\n"
        "                        device float *summary [[buffer(2)]],\n"
        "                        constant RedP &P [[buffer(3)]],\n"
        "                        uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    float2 a = float2(0.0f);\n"
        "    float pm = 0.0f;\n"
        "    if (P.check_only == 0u) {\n"
        "        for (uint t = 0u; t < P.n_tgs; t++) {\n"
        "            float4 p = part_sq[t];\n"
        "            a = df_add(a, p.xy);\n"
        "            pm = max(pm, p.z);\n"
        "        }\n"
        "        st->nrm_hi = a.x;\n"
        "        st->nrm_lo = a.y;\n"
        "        st->nrm_pk = pm;\n"
        "        float s = a.x + a.y;\n"
        "        st->nrm_root = (s > 0.0f) ? precise::sqrt(s / float(P.count)) : 0.0f;\n"
        "    }\n"
        "    if (P.write_sum != 0u) {\n"
        "        uint eb = atomic_load_explicit(&st->err, memory_order_relaxed);\n"
        "        float code = ((eb & 1u) != 0u) ? 1.0f : (((eb & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "        float sc = st->nrm_scale;\n"
        "        float rms = (eb == 0u) ? (sc * st->nrm_root) : 0.0f;\n"
        "        float pk = (eb == 0u) ? (sc * precise::sqrt(st->nrm_pk)) : 0.0f;\n"
        "        summary[0] = isfinite(rms) ? rms : FLT_MAX;\n"
        "        summary[1] = isfinite(pk) ? pk : FLT_MAX;\n"
        "        summary[2] = (P.write_iters != 0u)\n"
        "                         ? float(atomic_load_explicit(&st->iters, memory_order_relaxed))\n"
        "                         : 0.0f;\n"
        "        summary[3] = code;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 1: Batched Nonlinear Semiconductor Device Evaluation.\n"
        "kernel void ckt_device_eval_f32(\n"
        "    device const uint *types [[buffer(0)]],\n"
        "    device const float *voltages [[buffer(1)]],\n"
        "    device const float *model [[buffer(2)]],\n"
        "    device float *out [[buffer(3)]],\n"
        "    device CktState *st [[buffer(4)]],\n"
        "    constant DevP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.count) return;\n"
        "    ulong i = ulong(P.d0) + ulong(gid);\n"
        "    device const float *vp = voltages + i * 4ul;\n"
        "    device const float *mp = model + i * 8ul;\n"
        "    float4 v = float4(vp[0], vp[1], vp[2], vp[3]);\n"
        "    float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]);\n"
        "    float4 p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "    float4 o0, o1;\n"
        "    uint eb = eval_one_device(types[i], v, p0, p1, P.use_pnjlim, o0, o1);\n"
        "    if (eb != 0u) {\n"
        "        mark_err(st, eb);\n"
        "        return;\n"
        "    }\n"
        "    device float *op = out + i * 8ul;\n"
        "    op[0] = o0.x; op[1] = o0.y; op[2] = o0.z; op[3] = o0.w;\n"
        "    op[4] = o1.x; op[5] = o1.y; op[6] = o1.z; op[7] = o1.w;\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// MSL Part 2: Batched Nonlinear DC Newton-Raphson MNA Solvers (SG16/SG32/TG48)
// ---------------------------------------------------------------------------

static NSString *ckt_msl_part2(void)
{
    return @
        "\n"
        "// Sub-simdgroup (16-thread) collective helpers.\n"
        "static inline float sub16_max(float v) {\n"
        "    v = max(v, simd_shuffle_xor(v, 1u));\n"
        "    v = max(v, simd_shuffle_xor(v, 2u));\n"
        "    v = max(v, simd_shuffle_xor(v, 4u));\n"
        "    v = max(v, simd_shuffle_xor(v, 8u));\n"
        "    return v;\n"
        "}\n"
        "static inline float sub16_min(float v) {\n"
        "    v = min(v, simd_shuffle_xor(v, 1u));\n"
        "    v = min(v, simd_shuffle_xor(v, 2u));\n"
        "    v = min(v, simd_shuffle_xor(v, 4u));\n"
        "    v = min(v, simd_shuffle_xor(v, 8u));\n"
        "    return v;\n"
        "}\n"
        "static inline uint sub16_or(uint v) {\n"
        "    v |= simd_shuffle_xor(v, 1u);\n"
        "    v |= simd_shuffle_xor(v, 2u);\n"
        "    v |= simd_shuffle_xor(v, 4u);\n"
        "    v |= simd_shuffle_xor(v, 8u);\n"
        "    return v;\n"
        "}\n"
        "static inline uint sub16_ballot(bool p, uint base) {\n"
        "    uint m = uint(simd_vote::vote_t(simd_ballot(p)));\n"
        "    return (m >> base) & 0xFFFFu;\n"
        "}\n"
        "\n"
        "// Register-resident 16x16 partial-pivoted LU macros (2 circuits / simdgroup).\n"
        "#define DC16_ADD(COL, VAL) do { \\\n"
        "    switch (COL) { \\\n"
        "        case 0: c0 += (VAL); break;  case 1: c1 += (VAL); break;  \\\n"
        "        case 2: c2 += (VAL); break;  case 3: c3 += (VAL); break;  \\\n"
        "        case 4: c4 += (VAL); break;  case 5: c5 += (VAL); break;  \\\n"
        "        case 6: c6 += (VAL); break;  case 7: c7 += (VAL); break;  \\\n"
        "        case 8: c8 += (VAL); break;  case 9: c9 += (VAL); break;  \\\n"
        "        case 10: c10 += (VAL); break; case 11: c11 += (VAL); break; \\\n"
        "        case 12: c12 += (VAL); break; case 13: c13 += (VAL); break; \\\n"
        "        case 14: c14 += (VAL); break; case 15: c15 += (VAL); break; \\\n"
        "    } \\\n"
        "} while (0)\n"
        "#define DC16_E(I) do { float _p = simd_shuffle(c##I, base + pv); if (elim) c##I = fma(-lrk, _p, c##I); } while (0)\n"
        "#define DC16_P(K) do { \\\n"
        "    float _rk = c##K; \\\n"
        "    uint _nf = sub16_ballot(active && !isfinite(_rk), base); \\\n"
        "    float _cd = (active && !row_used && isfinite(_rk)) ? fabs(_rk) : -1.0f; \\\n"
        "    float _mx = sub16_max(_cd); \\\n"
        "    uint _mp = sub16_ballot(active && !row_used && _cd == _mx && _mx >= 0.0f, base); \\\n"
        "    pv = (_mp != 0u) ? ctz(_mp) : 0u; \\\n"
        "    if (r == K##u) piv_for_k = pv; \\\n"
        "    float _pv = simd_shuffle(_rk, base + pv); \\\n"
        "    if (active && lu_err == 0u) { \\\n"
        "        if (_nf != 0u || !isfinite(_pv)) lu_err = 1u; \\\n"
        "        else if (fabs(_pv) <= CKT_MIN_PIVOT) lu_err = 2u; \\\n"
        "    } \\\n"
        "    if (r == pv) { row_used = true; my_rank = K##u; my_u = _pv; } \\\n"
        "    elim = (active && lu_err == 0u && !row_used); \\\n"
        "    lrk = elim ? (_rk / _pv) : 0.0f; \\\n"
        "    if (elim && !isfinite(lrk)) { lu_err = 1u; elim = false; lrk = 0.0f; } \\\n"
        "    if (elim) c##K = lrk; \\\n"
        "} while (0)\n"
        "#define DC16_R15 DC16_E(15)\n"
        "#define DC16_R14 DC16_E(14); DC16_R15\n"
        "#define DC16_R13 DC16_E(13); DC16_R14\n"
        "#define DC16_R12 DC16_E(12); DC16_R13\n"
        "#define DC16_R11 DC16_E(11); DC16_R12\n"
        "#define DC16_R10 DC16_E(10); DC16_R11\n"
        "#define DC16_R9  DC16_E(9);  DC16_R10\n"
        "#define DC16_R8  DC16_E(8);  DC16_R9\n"
        "#define DC16_R7  DC16_E(7);  DC16_R8\n"
        "#define DC16_R6  DC16_E(6);  DC16_R7\n"
        "#define DC16_R5  DC16_E(5);  DC16_R6\n"
        "#define DC16_R4  DC16_E(4);  DC16_R5\n"
        "#define DC16_R3  DC16_E(3);  DC16_R4\n"
        "#define DC16_R2  DC16_E(2);  DC16_R3\n"
        "#define DC16_R1  DC16_E(1);  DC16_R2\n"
        "#define DC16_FWD(K) do { \\\n"
        "    uint _pv = simd_shuffle(piv_for_k, base + K##u); \\\n"
        "    float _yp = simd_shuffle(rhs_r, base + _pv); \\\n"
        "    if (solve_ok && my_rank > K##u) rhs_r = fma(-c##K, _yp, rhs_r); \\\n"
        "} while (0)\n"
        "#define DC16_BWD(K) do { \\\n"
        "    uint _pv = simd_shuffle(piv_for_k, base + K##u); \\\n"
        "    float _yp = simd_shuffle(rhs_r, base + _pv); \\\n"
        "    float _uv = simd_shuffle(my_u, base + _pv); \\\n"
        "    float _xk = solve_ok ? (_yp / _uv) : 0.0f; \\\n"
        "    if (r == K##u) dv_r = _xk; \\\n"
        "    if (solve_ok && my_rank < K##u) rhs_r = fma(-c##K, _xk, rhs_r); \\\n"
        "} while (0)\n"
        "// N_mna <= 16: 8 circuits/TG (128 threads, 4 SGs), 8 KiB TG SRAM for G_lin, J in 16 regs.\n"
        "kernel void ckt_dc_sg16_f32(\n"
        "    device const float *g_lin [[buffer(0)]],\n"
        "    device const float *i_src [[buffer(1)]],\n"
        "    device const NlTopo *nl_topo [[buffer(2)]],\n"
        "    device const float *nl_params [[buffer(3)]],\n"
        "    device const float *v_init [[buffer(4)]],\n"
        "    device float *v_out [[buffer(5)]],\n"
        "    device CktState *st [[buffer(6)]],\n"
        "    constant DcP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float tg_g[8][16][16];\n"
        "    const uint base = sgl & 16u;\n"
        "    const uint r = sgl & 15u;\n"
        "    const uint slot = sgid * 2u + (sgl >> 4u);\n"
        "    const uint local_c = (tgid * nsg + sgid) * 2u + (sgl >> 4u);\n"
        "    const bool valid_c = (local_c < P.count);\n"
        "    const uint c = P.c0 + (valid_c ? local_c : 0u);\n"
        "    const uint n = P.n_mna;\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n) + ulong(r) * ulong(n);\n"
        "    const ulong voff = ulong(c) * ulong(n);\n"
        "    const bool in_n = valid_c && (r < n);\n"
        "    uint init_err = 0u;\n"
        "    for (uint j = 0u; j < 16u; j++) {\n"
        "        float gv = (in_n && j < n) ? g_lin[goff + j] : ((r == j && !in_n) ? 1.0f : 0.0f);\n"
        "        if (in_n && j < n && !isfinite(gv)) init_err |= 1u;\n"
        "        tg_g[slot][r][j] = gv;\n"
        "    }\n"
        "    float isrc_r = in_n ? i_src[voff + r] : 0.0f;\n"
        "    float v0_r = (in_n && P.has_vinit != 0u) ? v_init[voff + r] : 0.0f;\n"
        "    if (in_n && (!isfinite(isrc_r) || !isfinite(v0_r))) init_err |= 1u;\n"
        "    const ulong toff = (P.shared_topo != 0u) ? 0ul : (ulong(c) * ulong(P.n_nl));\n"
        "    const ulong poff = ulong(c) * ulong(P.n_nl) * 8ul;\n"
        "    for (uint d = r; valid_c && d < P.n_nl; d += 16u) {\n"
        "        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "        float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]);\n"
        "        float4 p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "        if (!isfinite(p0.x)||!isfinite(p0.y)||!isfinite(p0.z)||!isfinite(p0.w)||\n"
        "            !isfinite(p1.x)||!isfinite(p1.y)||!isfinite(p1.z)||!isfinite(p1.w)) {\n"
        "            init_err |= 1u;\n"
        "        } else {\n"
        "            NlTopo t = nl_topo[toff + d];\n"
        "            int lim = int(n);\n"
        "            if (t.type > CKT_DEV_PNP || t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||\n"
        "                t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) {\n"
        "                init_err |= 2u;\n"
        "            } else {\n"
        "                init_err |= check_device_params(t.type, p0, p1);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    init_err = sub16_or(init_err);\n"
        "    if (valid_c && init_err != 0u && r == 0u) mark_err(st, init_err);\n"
        "    bool ckt_done = !valid_c || (init_err != 0u);\n"
        "    if (!simd_any(!ckt_done)) return;\n"
        "    float vr = v0_r;\n"
        "    uint tot_it = 0u, conv = 0u, c_err = 0u;\n"
        "    float final_res = 0.0f;\n"
        "    const uint max_passes = (P.use_gmin != 0u) ? 5u : 1u;\n"
        "    const float gmin_tbl[5] = { 0.0f, 1.0e-2f, 1.0e-4f, 1.0e-6f, 0.0f };\n"
        "    for (uint pass = 0u; pass < max_passes; pass++) {\n"
        "        if (!simd_any(!ckt_done)) break;\n"
        "        if (pass == 1u && !ckt_done) { vr = v0_r; tot_it = 0u; c_err = 0u; }\n"
        "        float gshunt = gmin_tbl[pass];\n"
        "        bool p_active = !ckt_done;\n"
        "        bool step_ok = false;\n"
        "        uint p_it = 0u, p_conv = 0u, p_err = 0u;\n"
        "        for (uint it = 0u; it <= P.max_iters; it++) {\n"
        "            if (!simd_any(p_active)) break;\n"
        "            float c0=tg_g[slot][r][0], c1=tg_g[slot][r][1], c2=tg_g[slot][r][2], c3=tg_g[slot][r][3];\n"
        "            float c4=tg_g[slot][r][4], c5=tg_g[slot][r][5], c6=tg_g[slot][r][6], c7=tg_g[slot][r][7];\n"
        "            float c8=tg_g[slot][r][8], c9=tg_g[slot][r][9], c10=tg_g[slot][r][10], c11=tg_g[slot][r][11];\n"
        "            float c12=tg_g[slot][r][12], c13=tg_g[slot][r][13], c14=tg_g[slot][r][14], c15=tg_g[slot][r][15];\n"
        "            float fr = in_n ? (-isrc_r) : 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) {\n"
        "                float vj = simd_shuffle(vr, base + j);\n"
        "                if (in_n) fr = fma(tg_g[slot][r][j], vj, fr);\n"
        "            }\n"
        "            if (in_n && gshunt > 0.0f && r < P.n_vnodes) {\n"
        "                fr = fma(gshunt, vr, fr);\n"
        "                DC16_ADD(int(r), gshunt);\n"
        "            }\n"
        "            // Evaluate & stamp nonlinear devices in chunks of 16 in parallel.\n"
        "            uint dev_err = 0u;\n"
        "            for (uint d0 = 0u; d0 < P.n_nl; d0 += 16u) {\n"
        "                uint d = d0 + r;\n"
        "                bool has_d = p_active && (d < P.n_nl);\n"
        "                NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "                // Read terminal voltages via shuffle (all threads participate).\n"
        "                float vn0 = simd_shuffle(vr, base + uint(max(td.n0, 0)));\n"
        "                float vn1 = simd_shuffle(vr, base + uint(max(td.n1, 0)));\n"
        "                float vn2 = simd_shuffle(vr, base + uint(max(td.n2, 0)));\n"
        "                float vn3 = simd_shuffle(vr, base + uint(max(td.n3, 0)));\n"
        "                if (has_d) {\n"
        "                    float4 tv = float4(0.0f);\n"
        "                    if (td.type == CKT_DEV_DIODE) {\n"
        "                        tv.x = ((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f);\n"
        "                    } else {\n"
        "                        tv = float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                                    (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                    }\n"
        "                    device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                    dev_err |= eval_one_device(td.type, tv,\n"
        "                                               float4(mp[0], mp[1], mp[2], mp[3]),\n"
        "                                               float4(mp[4], mp[5], mp[6], mp[7]), 0u, o0, o1);\n"
        "                }\n"
        "                uint cnt = min(16u, P.n_nl - d0);\n"
        "                for (uint l = 0u; l < cnt; l++) {\n"
        "                    uint src_l = base + l;\n"
        "                    uint ty = simd_shuffle(td.type, src_l);\n"
        "                    int n0 = simd_shuffle(td.n0, src_l), n1 = simd_shuffle(td.n1, src_l);\n"
        "                    int n2 = simd_shuffle(td.n2, src_l), n3 = simd_shuffle(td.n3, src_l);\n"
        "                    float x0 = simd_shuffle(o0.x, src_l), x1 = simd_shuffle(o0.y, src_l);\n"
        "                    float x2 = simd_shuffle(o0.z, src_l), x3 = simd_shuffle(o0.w, src_l);\n"
        "                    float y0 = simd_shuffle(o1.x, src_l), y1 = simd_shuffle(o1.y, src_l);\n"
        "                    float y2 = simd_shuffle(o1.z, src_l);\n"
        "                    int ir = int(r);\n"
        "                    if (!p_active || !in_n || (ir != n0 && ir != n1 && ir != n2)) continue;\n"
        "                    float df = 0.0f, w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;\n"
        "                    if (ty == CKT_DEV_DIODE) {\n"
        "                        if (ir == n0) { df += x0; w0 += x1; w1 -= x1; }\n"
        "                        if (ir == n1) { df -= x0; w1 += x1; w0 -= x1; }\n"
        "                    } else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) {\n"
        "                        float gs = -(x1 + x2 + x3);\n"
        "                        if (ir == n1) { df += x0; w0 += x1; w1 += x2; w2 += gs; w3 += x3; }\n"
        "                        if (ir == n2) { df -= x0; w0 -= x1; w1 -= x2; w2 -= gs; w3 -= x3; }\n"
        "                    } else {\n"
        "                        if (ir == n0) { df += x0; w0 += y0; w1 += x3; w2 -= (x3 + y0); }\n"
        "                        if (ir == n1) { df += x1; w0 -= y1; w1 += x2; w2 -= (x2 - y1); }\n"
        "                        if (ir == n2) { df += y2; w0 -= (y0 - y1); w1 -= (x3 + x2); w2 += (x3 + y0 + x2 - y1); }\n"
        "                    }\n"
        "                    fr += df;\n"
        "                    if (w0 != 0.0f && n0 >= 0) DC16_ADD(n0, w0);\n"
        "                    if (w1 != 0.0f && n1 >= 0) DC16_ADD(n1, w1);\n"
        "                    if (w2 != 0.0f && n2 >= 0) DC16_ADD(n2, w2);\n"
        "                    if (w3 != 0.0f && n3 >= 0) DC16_ADD(n3, w3);\n"
        "                }\n"
        "            }\n"
        "            dev_err = sub16_or(dev_err);\n"
        "            uint nf_f = sub16_ballot(p_active && in_n && !isfinite(fr), base);\n"
        "            float res_inf = sub16_max((p_active && in_n) ? fabs(fr) : 0.0f);\n"
        "            if (p_active) {\n"
        "                final_res = res_inf;\n"
        "                if (dev_err != 0u || nf_f != 0u) {\n"
        "                    p_err = (nf_f != 0u || (dev_err & 1u) != 0u) ? 1u : 2u;\n"
        "                    p_active = false;\n"
        "                } else if (res_inf == 0.0f || (it > 0u && (step_ok || P.n_nl == 0u) && res_inf <= P.itol)) {\n"
        "                    p_conv = 1u; p_active = false;\n"
        "                } else if (it == P.max_iters) {\n"
        "                    p_active = false;\n"
        "                }\n"
        "            }\n"
        "            if (it == P.max_iters || !simd_any(p_active)) break;\n"
        "            bool active = p_active;\n"
        "            float rhs_r = (active && in_n) ? (-fr) : 0.0f;\n"
        "            bool row_used = false, elim = false;\n"
        "            uint my_rank = 16u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "            float my_u = 0.0f, lrk = 0.0f;\n"
        "            DC16_P(0);  DC16_R1;  DC16_P(1);  DC16_R2;  DC16_P(2);  DC16_R3;  DC16_P(3);  DC16_R4;\n"
        "            DC16_P(4);  DC16_R5;  DC16_P(5);  DC16_R6;  DC16_P(6);  DC16_R7;  DC16_P(7);  DC16_R8;\n"
        "            DC16_P(8);  DC16_R9;  DC16_P(9);  DC16_R10; DC16_P(10); DC16_R11; DC16_P(11); DC16_R12;\n"
        "            DC16_P(12); DC16_R13; DC16_P(13); DC16_R14; DC16_P(14); DC16_R15; DC16_P(15);\n"
        "            lu_err = sub16_or(lu_err);\n"
        "            bool solve_ok = active && (lu_err == 0u);\n"
        "            DC16_FWD(0);  DC16_FWD(1);  DC16_FWD(2);  DC16_FWD(3);\n"
        "            DC16_FWD(4);  DC16_FWD(5);  DC16_FWD(6);  DC16_FWD(7);\n"
        "            DC16_FWD(8);  DC16_FWD(9);  DC16_FWD(10); DC16_FWD(11);\n"
        "            DC16_FWD(12); DC16_FWD(13); DC16_FWD(14); DC16_FWD(15);\n"
        "            float dv_r = 0.0f;\n"
        "            DC16_BWD(15); DC16_BWD(14); DC16_BWD(13); DC16_BWD(12);\n"
        "            DC16_BWD(11); DC16_BWD(10); DC16_BWD(9);  DC16_BWD(8);\n"
        "            DC16_BWD(7);  DC16_BWD(6);  DC16_BWD(5);  DC16_BWD(4);\n"
        "            DC16_BWD(3);  DC16_BWD(2);  DC16_BWD(1);  DC16_BWD(0);\n"
        "            uint nf_dv = sub16_ballot(solve_ok && in_n && !isfinite(dv_r), base);\n"
        "            if (active && (lu_err != 0u || nf_dv != 0u)) {\n"
        "                p_err = (nf_dv != 0u || (lu_err & 1u) != 0u) ? 1u : 2u;\n"
        "                p_active = false;\n"
        "                solve_ok = false;\n"
        "            }\n"
        "            float dv_mx = sub16_max((solve_ok && in_n) ? fabs(dv_r) : 0.0f);\n"
        "            float alpha = (dv_mx > P.vstep_max && dv_mx > 0.0f) ? (P.vstep_max / dv_mx) : 1.0f;\n"
        "            if (P.use_pnjlim != 0u && P.n_nl > 0u) {\n"
        "                float a_loc = alpha;\n"
        "                for (uint d0 = 0u; d0 < P.n_nl; d0 += 16u) {\n"
        "                    uint d = d0 + r;\n"
        "                    bool has_d = solve_ok && (d < P.n_nl);\n"
        "                    NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                    float va = simd_shuffle(vr, base + uint(max(td.n0, 0)));\n"
        "                    float vb = simd_shuffle(vr, base + uint(max(td.n1, 0)));\n"
        "                    float vc = simd_shuffle(vr, base + uint(max(td.n2, 0)));\n"
        "                    float da = simd_shuffle(dv_r, base + uint(max(td.n0, 0)));\n"
        "                    float db = simd_shuffle(dv_r, base + uint(max(td.n1, 0)));\n"
        "                    float dc = simd_shuffle(dv_r, base + uint(max(td.n2, 0)));\n"
        "                    if (has_d && td.type == CKT_DEV_DIODE) {\n"
        "                        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                        float isat = mp[0], nvt = mp[1];\n"
        "                        float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                        float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                        float vd0 = ((td.n0 >= 0) ? va : 0.0f) - ((td.n1 >= 0) ? vb : 0.0f);\n"
        "                        float dvd = ((td.n0 >= 0) ? da : 0.0f) - ((td.n1 >= 0) ? db : 0.0f);\n"
        "                        float vt = vd0 + a_loc * dvd;\n"
        "                        float vl = spice_pnjlim(vt, vd0, nvt, vcrit);\n"
        "                        if (fabs(dvd) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                            float ad = (vl - vd0) / dvd;\n"
        "                            if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                        }\n"
        "                    } else if (has_d && (td.type == CKT_DEV_NPN || td.type == CKT_DEV_PNP)) {\n"
        "                        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                        float s = (td.type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "                        float isat = mp[0], nvt = mp[3];\n"
        "                        float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                        float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                        float vbe0 = s * (((td.n1 >= 0) ? vb : 0.0f) - ((td.n2 >= 0) ? vc : 0.0f));\n"
        "                        float dvbe = s * (((td.n1 >= 0) ? db : 0.0f) - ((td.n2 >= 0) ? dc : 0.0f));\n"
        "                        float vt = vbe0 + a_loc * dvbe;\n"
        "                        float vl = spice_pnjlim(vt, vbe0, nvt, vcrit);\n"
        "                        if (fabs(dvbe) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                            float ad = (vl - vbe0) / dvbe;\n"
        "                            if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                alpha = sub16_min(a_loc);\n"
        "            }\n"
        "            float step_r = (solve_ok && in_n) ? (alpha * dv_r) : 0.0f;\n"
        "            if (solve_ok && in_n) vr += step_r;\n"
        "            uint nf_v = sub16_ballot(solve_ok && in_n && !isfinite(vr), base);\n"
        "            float step_inf = sub16_max((solve_ok && in_n) ? fabs(step_r) : 0.0f);\n"
        "            float v_inf = sub16_max((solve_ok && in_n) ? fabs(vr) : 0.0f);\n"
        "            if (solve_ok) {\n"
        "                p_it++;\n"
        "                step_ok = (step_inf <= P.vtol * (1.0f + v_inf));\n"
        "                if (nf_v != 0u) { p_err = 1u; p_active = false; }\n"
        "                else if (step_ok && P.n_nl == 0u) {\n"
        "                    // Linear system solved in 1 step; certify now.\n"
        "                    float fr2 = in_n ? (-isrc_r) : 0.0f;\n"
        "                    for (uint j = 0u; j < n; j++) {\n"
        "                        float vj = simd_shuffle(vr, base + j);\n"
        "                        if (in_n) fr2 = fma(tg_g[slot][r][j], vj, fr2);\n"
        "                    }\n"
        "                    if (in_n && gshunt > 0.0f && r < P.n_vnodes) fr2 = fma(gshunt, vr, fr2);\n"
        "                    float rn = sub16_max(in_n ? fabs(fr2) : 0.0f);\n"
        "                    final_res = rn;\n"
        "                    if (rn <= P.itol) { p_conv = 1u; p_active = false; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (!ckt_done) {\n"
        "            tot_it += p_it;\n"
        "            c_err = p_err;\n"
        "            conv = p_conv;\n"
        "            if (pass == 0u) {\n"
        "                if (p_err == 1u || (p_err == 0u && (p_conv != 0u || P.use_gmin == 0u)) || (p_err == 2u && P.use_gmin == 0u)) {\n"
        "                    ckt_done = true;\n"
        "                }\n"
        "            } else if (p_err != 0u || pass == 4u) {\n"
        "                ckt_done = true;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (valid_c && init_err == 0u) {\n"
        "        if (c_err != 0u) {\n"
        "            if (r == 0u) mark_err(st, c_err);\n"
        "        } else {\n"
        "            if (in_n) v_out[voff + r] = vr;\n"
        "            if (r == 0u) {\n"
        "                atomic_fetch_max_explicit(&st->iters, tot_it, memory_order_relaxed);\n"
        "                if (conv != 0u) atomic_fetch_add_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "                atomic_fetch_add_explicit(&st->tot_nr, tot_it, memory_order_relaxed);\n"
        "                atomic_max_nonneg_f32(&st->max_res_bits, final_res);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 17 <= N_mna <= 24: 4 circuits/TG (128 threads, 4 SGs), 9 KiB TG SRAM for G_lin, J in 24 regs.\n"
        "#define DC24_ADD(COL, VAL) do { \\\n"
        "    switch (COL) { \\\n"
        "        case 0: c0+=(VAL); break; case 1: c1+=(VAL); break; case 2: c2+=(VAL); break; case 3: c3+=(VAL); break; \\\n"
        "        case 4: c4+=(VAL); break; case 5: c5+=(VAL); break; case 6: c6+=(VAL); break; case 7: c7+=(VAL); break; \\\n"
        "        case 8: c8+=(VAL); break; case 9: c9+=(VAL); break; case 10: c10+=(VAL); break; case 11: c11+=(VAL); break; \\\n"
        "        case 12: c12+=(VAL); break; case 13: c13+=(VAL); break; case 14: c14+=(VAL); break; case 15: c15+=(VAL); break; \\\n"
        "        case 16: c16+=(VAL); break; case 17: c17+=(VAL); break; case 18: c18+=(VAL); break; case 19: c19+=(VAL); break; \\\n"
        "        case 20: c20+=(VAL); break; case 21: c21+=(VAL); break; case 22: c22+=(VAL); break; case 23: c23+=(VAL); break; \\\n"
        "    } \\\n"
        "} while (0)\n"
        "#define DC24_E(I) do { float _p = simd_broadcast(c##I, pv); if (elim) c##I = fma(-lrk, _p, c##I); } while (0)\n"
        "#define DC24_P(K) do { \\\n"
        "    float _rk = c##K; \\\n"
        "    uint _nf = uint(simd_vote::vote_t(simd_ballot(active && sgl < 24u && !isfinite(_rk)))); \\\n"
        "    float _cd = (active && !row_used && isfinite(_rk)) ? fabs(_rk) : -1.0f; \\\n"
        "    float _mx = simd_max(_cd); \\\n"
        "    uint _mp = uint(simd_vote::vote_t(simd_ballot(active && !row_used && _cd == _mx && _mx >= 0.0f))); \\\n"
        "    pv = (_mp != 0u) ? ctz(_mp) : 0u; \\\n"
        "    if (sgl == K##u) piv_for_k = pv; \\\n"
        "    float _pv = simd_broadcast(_rk, pv); \\\n"
        "    if (active && lu_err == 0u) { \\\n"
        "        if (_nf != 0u || !isfinite(_pv)) lu_err = 1u; \\\n"
        "        else if (fabs(_pv) <= CKT_MIN_PIVOT) lu_err = 2u; \\\n"
        "    } \\\n"
        "    if (sgl == pv) { row_used = true; my_rank = K##u; my_u = _pv; } \\\n"
        "    elim = (active && lu_err == 0u && !row_used); \\\n"
        "    lrk = elim ? (_rk / _pv) : 0.0f; \\\n"
        "    if (elim && !isfinite(lrk)) { lu_err = 1u; elim = false; lrk = 0.0f; } \\\n"
        "    if (elim) c##K = lrk; \\\n"
        "} while (0)\n"
        "#define DC24_R23 DC24_E(23)\n"
        "#define DC24_R22 DC24_E(22); DC24_R23\n"
        "#define DC24_R21 DC24_E(21); DC24_R22\n"
        "#define DC24_R20 DC24_E(20); DC24_R21\n"
        "#define DC24_R19 DC24_E(19); DC24_R20\n"
        "#define DC24_R18 DC24_E(18); DC24_R19\n"
        "#define DC24_R17 DC24_E(17); DC24_R18\n"
        "#define DC24_R16 DC24_E(16); DC24_R17\n"
        "#define DC24_R15 DC24_E(15); DC24_R16\n"
        "#define DC24_R14 DC24_E(14); DC24_R15\n"
        "#define DC24_R13 DC24_E(13); DC24_R14\n"
        "#define DC24_R12 DC24_E(12); DC24_R13\n"
        "#define DC24_R11 DC24_E(11); DC24_R12\n"
        "#define DC24_R10 DC24_E(10); DC24_R11\n"
        "#define DC24_R9  DC24_E(9);  DC24_R10\n"
        "#define DC24_R8  DC24_E(8);  DC24_R9\n"
        "#define DC24_R7  DC24_E(7);  DC24_R8\n"
        "#define DC24_R6  DC24_E(6);  DC24_R7\n"
        "#define DC24_R5  DC24_E(5);  DC24_R6\n"
        "#define DC24_R4  DC24_E(4);  DC24_R5\n"
        "#define DC24_R3  DC24_E(3);  DC24_R4\n"
        "#define DC24_R2  DC24_E(2);  DC24_R3\n"
        "#define DC24_R1  DC24_E(1);  DC24_R2\n"
        "#define DC24_FWD(K) do { \\\n"
        "    uint _pv = simd_broadcast(piv_for_k, K##u); \\\n"
        "    float _yp = simd_broadcast(rhs_r, _pv); \\\n"
        "    if (solve_ok && sgl < 24u && my_rank > K##u) rhs_r = fma(-c##K, _yp, rhs_r); \\\n"
        "} while (0)\n"
        "#define DC24_BWD(K) do { \\\n"
        "    uint _pv = simd_broadcast(piv_for_k, K##u); \\\n"
        "    float _yp = simd_broadcast(rhs_r, _pv); \\\n"
        "    float _uv = simd_broadcast(my_u, _pv); \\\n"
        "    float _xk = solve_ok ? (_yp / _uv) : 0.0f; \\\n"
        "    if (sgl == K##u) dv_r = _xk; \\\n"
        "    if (solve_ok && sgl < 24u && my_rank < K##u) rhs_r = fma(-c##K, _xk, rhs_r); \\\n"
        "} while (0)\n"
        "\n"
        "kernel void ckt_dc_sg24_f32(\n"
        "    device const float *g_lin [[buffer(0)]],\n"
        "    device const float *i_src [[buffer(1)]],\n"
        "    device const NlTopo *nl_topo [[buffer(2)]],\n"
        "    device const float *nl_params [[buffer(3)]],\n"
        "    device const float *v_init [[buffer(4)]],\n"
        "    device float *v_out [[buffer(5)]],\n"
        "    device CktState *st [[buffer(6)]],\n"
        "    constant DcP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float tg_g[4][24][24];\n"
        "    const uint local_c = tgid * nsg + sgid;\n"
        "    if (local_c >= P.count) return;\n"
        "    const uint c = P.c0 + local_c;\n"
        "    const uint n = P.n_mna;\n"
        "    const bool in_24 = (sgl < 24u);\n"
        "    const bool in_n = (sgl < n);\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n) + ulong(sgl) * ulong(n);\n"
        "    const ulong voff = ulong(c) * ulong(n);\n"
        "    uint init_err = 0u;\n"
        "    if (in_24) {\n"
        "        for (uint j = 0u; j < 24u; j++) {\n"
        "            float gv = (in_n && j < n) ? g_lin[goff + j] : ((sgl == j && !in_n) ? 1.0f : 0.0f);\n"
        "            if (in_n && j < n && !isfinite(gv)) init_err |= 1u;\n"
        "            tg_g[sgid][sgl][j] = gv;\n"
        "        }\n"
        "    }\n"
        "    float isrc_r = in_n ? i_src[voff + sgl] : 0.0f;\n"
        "    float v0_r = (in_n && P.has_vinit != 0u) ? v_init[voff + sgl] : 0.0f;\n"
        "    if (in_n && (!isfinite(isrc_r) || !isfinite(v0_r))) init_err |= 1u;\n"
        "    const ulong toff = (P.shared_topo != 0u) ? 0ul : (ulong(c) * ulong(P.n_nl));\n"
        "    const ulong poff = ulong(c) * ulong(P.n_nl) * 8ul;\n"
        "    for (uint d = sgl; d < P.n_nl; d += 32u) {\n"
        "        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "        float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]);\n"
        "        float4 p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "        if (!isfinite(p0.x)||!isfinite(p0.y)||!isfinite(p0.z)||!isfinite(p0.w)||\n"
        "            !isfinite(p1.x)||!isfinite(p1.y)||!isfinite(p1.z)||!isfinite(p1.w)) {\n"
        "            init_err |= 1u;\n"
        "        } else {\n"
        "            NlTopo t = nl_topo[toff + d];\n"
        "            int lim = int(n);\n"
        "            if (t.type > CKT_DEV_PNP || t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||\n"
        "                t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) init_err |= 2u;\n"
        "            else init_err |= check_device_params(t.type, p0, p1);\n"
        "        }\n"
        "    }\n"
        "    init_err = simd_or(init_err);\n"
        "    if (init_err != 0u) { if (sgl == 0u) mark_err(st, init_err); return; }\n"
        "    float vr = v0_r;\n"
        "    uint tot_it = 0u, conv = 0u, c_err = 0u;\n"
        "    float final_res = 0.0f;\n"
        "    const uint max_passes = (P.use_gmin != 0u) ? 5u : 1u;\n"
        "    const float gmin_tbl[5] = { 0.0f, 1.0e-2f, 1.0e-4f, 1.0e-6f, 0.0f };\n"
        "    for (uint pass = 0u; pass < max_passes; pass++) {\n"
        "        if (pass == 1u) { vr = v0_r; tot_it = 0u; c_err = 0u; }\n"
        "        float gshunt = gmin_tbl[pass];\n"
        "        uint p_it = 0u, p_conv = 0u, p_err = 0u;\n"
        "        bool step_ok = false;\n"
        "        for (uint it = 0u; it <= P.max_iters; it++) {\n"
        "            float c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0,c8=0,c9=0,c10=0,c11=0;\n"
        "            float c12=0,c13=0,c14=0,c15=0,c16=0,c17=0,c18=0,c19=0,c20=0,c21=0,c22=0,c23=0;\n"
        "            if (in_24) {\n"
        "                c0=tg_g[sgid][sgl][0]; c1=tg_g[sgid][sgl][1]; c2=tg_g[sgid][sgl][2]; c3=tg_g[sgid][sgl][3];\n"
        "                c4=tg_g[sgid][sgl][4]; c5=tg_g[sgid][sgl][5]; c6=tg_g[sgid][sgl][6]; c7=tg_g[sgid][sgl][7];\n"
        "                c8=tg_g[sgid][sgl][8]; c9=tg_g[sgid][sgl][9]; c10=tg_g[sgid][sgl][10]; c11=tg_g[sgid][sgl][11];\n"
        "                c12=tg_g[sgid][sgl][12]; c13=tg_g[sgid][sgl][13]; c14=tg_g[sgid][sgl][14]; c15=tg_g[sgid][sgl][15];\n"
        "                c16=tg_g[sgid][sgl][16]; c17=tg_g[sgid][sgl][17]; c18=tg_g[sgid][sgl][18]; c19=tg_g[sgid][sgl][19];\n"
        "                c20=tg_g[sgid][sgl][20]; c21=tg_g[sgid][sgl][21]; c22=tg_g[sgid][sgl][22]; c23=tg_g[sgid][sgl][23];\n"
        "            }\n"
        "            float fr = in_n ? (-isrc_r) : 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) {\n"
        "                float vj = simd_broadcast(vr, j);\n"
        "                if (in_n) fr = fma(tg_g[sgid][sgl][j], vj, fr);\n"
        "            }\n"
        "            if (in_n && gshunt > 0.0f && sgl < P.n_vnodes) {\n"
        "                fr = fma(gshunt, vr, fr);\n"
        "                DC24_ADD(int(sgl), gshunt);\n"
        "            }\n"
        "            uint dev_err = 0u;\n"
        "            for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "                uint d = d0 + sgl;\n"
        "                bool has_d = (d < P.n_nl);\n"
        "                NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "                float vn0 = simd_shuffle(vr, uint(max(td.n0, 0)));\n"
        "                float vn1 = simd_shuffle(vr, uint(max(td.n1, 0)));\n"
        "                float vn2 = simd_shuffle(vr, uint(max(td.n2, 0)));\n"
        "                float vn3 = simd_shuffle(vr, uint(max(td.n3, 0)));\n"
        "                if (has_d) {\n"
        "                    float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                        ? float4(((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                        : float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                                 (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                    device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                    dev_err |= eval_one_device(td.type, tv,\n"
        "                                               float4(mp[0], mp[1], mp[2], mp[3]),\n"
        "                                               float4(mp[4], mp[5], mp[6], mp[7]), 0u, o0, o1);\n"
        "                }\n"
        "                uint cnt = min(32u, P.n_nl - d0);\n"
        "                for (uint l = 0u; l < cnt; l++) {\n"
        "                    uint ty = simd_broadcast(td.type, l);\n"
        "                    int n0 = simd_broadcast(td.n0, l), n1 = simd_broadcast(td.n1, l);\n"
        "                    int n2 = simd_broadcast(td.n2, l), n3 = simd_broadcast(td.n3, l);\n"
        "                    float x0 = simd_broadcast(o0.x, l), x1 = simd_broadcast(o0.y, l);\n"
        "                    float x2 = simd_broadcast(o0.z, l), x3 = simd_broadcast(o0.w, l);\n"
        "                    float y0 = simd_broadcast(o1.x, l), y1 = simd_broadcast(o1.y, l);\n"
        "                    float y2 = simd_broadcast(o1.z, l);\n"
        "                    int ir = int(sgl);\n"
        "                    if (!in_n || (ir != n0 && ir != n1 && ir != n2)) continue;\n"
        "                    float df = 0.0f, w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;\n"
        "                    if (ty == CKT_DEV_DIODE) {\n"
        "                        if (ir == n0) { df += x0; w0 += x1; w1 -= x1; }\n"
        "                        if (ir == n1) { df -= x0; w1 += x1; w0 -= x1; }\n"
        "                    } else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) {\n"
        "                        float gs = -(x1 + x2 + x3);\n"
        "                        if (ir == n1) { df += x0; w0 += x1; w1 += x2; w2 += gs; w3 += x3; }\n"
        "                        if (ir == n2) { df -= x0; w0 -= x1; w1 -= x2; w2 -= gs; w3 -= x3; }\n"
        "                    } else {\n"
        "                        if (ir == n0) { df += x0; w0 += y0; w1 += x3; w2 -= (x3 + y0); }\n"
        "                        if (ir == n1) { df += x1; w0 -= y1; w1 += x2; w2 -= (x2 - y1); }\n"
        "                        if (ir == n2) { df += y2; w0 -= (y0 - y1); w1 -= (x3 + x2); w2 += (x3 + y0 + x2 - y1); }\n"
        "                    }\n"
        "                    fr += df;\n"
        "                    if (w0 != 0.0f && n0 >= 0) DC24_ADD(n0, w0);\n"
        "                    if (w1 != 0.0f && n1 >= 0) DC24_ADD(n1, w1);\n"
        "                    if (w2 != 0.0f && n2 >= 0) DC24_ADD(n2, w2);\n"
        "                    if (w3 != 0.0f && n3 >= 0) DC24_ADD(n3, w3);\n"
        "                }\n"
        "            }\n"
        "            dev_err = simd_or(dev_err);\n"
        "            uint nf_f = uint(simd_vote::vote_t(simd_ballot(in_n && !isfinite(fr))));\n"
        "            float res_inf = simd_max(in_n ? fabs(fr) : 0.0f);\n"
        "            final_res = res_inf;\n"
        "            if (dev_err != 0u || nf_f != 0u) {\n"
        "                p_err = (nf_f != 0u || (dev_err & 1u) != 0u) ? 1u : 2u;\n"
        "                break;\n"
        "            }\n"
        "            if (res_inf == 0.0f || (it > 0u && (step_ok || P.n_nl == 0u) && res_inf <= P.itol)) { p_conv = 1u; break; }\n"
        "            if (it == P.max_iters) break;\n"
        "            bool active = true;\n"
        "            float rhs_r = in_n ? (-fr) : 0.0f;\n"
        "            bool row_used = !in_24, elim = false;\n"
        "            uint my_rank = 24u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "            float my_u = 0.0f, lrk = 0.0f;\n"
        "            DC24_P(0);  DC24_R1;  DC24_P(1);  DC24_R2;  DC24_P(2);  DC24_R3;  DC24_P(3);  DC24_R4;\n"
        "            DC24_P(4);  DC24_R5;  DC24_P(5);  DC24_R6;  DC24_P(6);  DC24_R7;  DC24_P(7);  DC24_R8;\n"
        "            DC24_P(8);  DC24_R9;  DC24_P(9);  DC24_R10; DC24_P(10); DC24_R11; DC24_P(11); DC24_R12;\n"
        "            DC24_P(12); DC24_R13; DC24_P(13); DC24_R14; DC24_P(14); DC24_R15; DC24_P(15); DC24_R16;\n"
        "            DC24_P(16); DC24_R17; DC24_P(17); DC24_R18; DC24_P(18); DC24_R19; DC24_P(19); DC24_R20;\n"
        "            DC24_P(20); DC24_R21; DC24_P(21); DC24_R22; DC24_P(22); DC24_R23; DC24_P(23);\n"
        "            lu_err = simd_or(lu_err);\n"
        "            if (lu_err != 0u) { p_err = ((lu_err & 1u) != 0u) ? 1u : 2u; break; }\n"
        "            bool solve_ok = true;\n"
        "            DC24_FWD(0);  DC24_FWD(1);  DC24_FWD(2);  DC24_FWD(3);  DC24_FWD(4);  DC24_FWD(5);  DC24_FWD(6);  DC24_FWD(7);\n"
        "            DC24_FWD(8);  DC24_FWD(9);  DC24_FWD(10); DC24_FWD(11); DC24_FWD(12); DC24_FWD(13); DC24_FWD(14); DC24_FWD(15);\n"
        "            DC24_FWD(16); DC24_FWD(17); DC24_FWD(18); DC24_FWD(19); DC24_FWD(20); DC24_FWD(21); DC24_FWD(22); DC24_FWD(23);\n"
        "            float dv_r = 0.0f;\n"
        "            DC24_BWD(23); DC24_BWD(22); DC24_BWD(21); DC24_BWD(20); DC24_BWD(19); DC24_BWD(18); DC24_BWD(17); DC24_BWD(16);\n"
        "            DC24_BWD(15); DC24_BWD(14); DC24_BWD(13); DC24_BWD(12); DC24_BWD(11); DC24_BWD(10); DC24_BWD(9);  DC24_BWD(8);\n"
        "            DC24_BWD(7);  DC24_BWD(6);  DC24_BWD(5);  DC24_BWD(4);  DC24_BWD(3);  DC24_BWD(2);  DC24_BWD(1);  DC24_BWD(0);\n"
        "            if (simd_any(in_n && !isfinite(dv_r))) { p_err = 1u; break; }\n"
        "            float dv_mx = simd_max(in_n ? fabs(dv_r) : 0.0f);\n"
        "            float alpha = (dv_mx > P.vstep_max && dv_mx > 0.0f) ? (P.vstep_max / dv_mx) : 1.0f;\n"
        "            if (P.use_pnjlim != 0u && P.n_nl > 0u) {\n"
        "                float a_loc = alpha;\n"
        "                for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "                    uint d = d0 + sgl;\n"
        "                    bool has_d = (d < P.n_nl);\n"
        "                    NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                    float va = simd_shuffle(vr, uint(max(td.n0, 0)));\n"
        "                    float vb = simd_shuffle(vr, uint(max(td.n1, 0)));\n"
        "                    float vc = simd_shuffle(vr, uint(max(td.n2, 0)));\n"
        "                    float da = simd_shuffle(dv_r, uint(max(td.n0, 0)));\n"
        "                    float db = simd_shuffle(dv_r, uint(max(td.n1, 0)));\n"
        "                    float dc = simd_shuffle(dv_r, uint(max(td.n2, 0)));\n"
        "                    if (has_d && td.type == CKT_DEV_DIODE) {\n"
        "                        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                        float isat = mp[0], nvt = mp[1];\n"
        "                        float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                        float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                        float vd0 = ((td.n0 >= 0) ? va : 0.0f) - ((td.n1 >= 0) ? vb : 0.0f);\n"
        "                        float dvd = ((td.n0 >= 0) ? da : 0.0f) - ((td.n1 >= 0) ? db : 0.0f);\n"
        "                        float vt = vd0 + a_loc * dvd;\n"
        "                        float vl = spice_pnjlim(vt, vd0, nvt, vcrit);\n"
        "                        if (fabs(dvd) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                            float ad = (vl - vd0) / dvd;\n"
        "                            if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                        }\n"
        "                    } else if (has_d && (td.type == CKT_DEV_NPN || td.type == CKT_DEV_PNP)) {\n"
        "                        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                        float s = (td.type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "                        float isat = mp[0], nvt = mp[3];\n"
        "                        float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                        float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                        float vbe0 = s * (((td.n1 >= 0) ? vb : 0.0f) - ((td.n2 >= 0) ? vc : 0.0f));\n"
        "                        float dvbe = s * (((td.n1 >= 0) ? db : 0.0f) - ((td.n2 >= 0) ? dc : 0.0f));\n"
        "                        float vt = vbe0 + a_loc * dvbe;\n"
        "                        float vl = spice_pnjlim(vt, vbe0, nvt, vcrit);\n"
        "                        if (fabs(dvbe) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                            float ad = (vl - vbe0) / dvbe;\n"
        "                            if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                alpha = simd_min(a_loc);\n"
        "            }\n"
        "            float step_r = in_n ? (alpha * dv_r) : 0.0f;\n"
        "            if (in_n) vr += step_r;\n"
        "            if (simd_any(in_n && !isfinite(vr))) { p_err = 1u; break; }\n"
        "            p_it++;\n"
        "            float step_inf = simd_max(in_n ? fabs(step_r) : 0.0f);\n"
        "            float v_inf = simd_max(in_n ? fabs(vr) : 0.0f);\n"
        "            step_ok = (step_inf <= P.vtol * (1.0f + v_inf));\n"
        "            if (step_ok && P.n_nl == 0u) {\n"
        "                float fr2 = in_n ? (-isrc_r) : 0.0f;\n"
        "                for (uint j = 0u; j < n; j++) {\n"
        "                    float vj = simd_broadcast(vr, j);\n"
        "                    if (in_n) fr2 = fma(tg_g[sgid][sgl][j], vj, fr2);\n"
        "                }\n"
        "                if (in_n && gshunt > 0.0f && sgl < P.n_vnodes) fr2 = fma(gshunt, vr, fr2);\n"
        "                float rn = simd_max(in_n ? fabs(fr2) : 0.0f);\n"
        "                final_res = rn;\n"
        "                if (rn <= P.itol) { p_conv = 1u; break; }\n"
        "            }\n"
        "        }\n"
        "        tot_it += p_it; c_err = p_err; conv = p_conv;\n"
        "        if (pass == 0u) {\n"
        "            if (p_err == 1u || (p_err == 0u && (p_conv != 0u || P.use_gmin == 0u)) || (p_err == 2u && P.use_gmin == 0u)) break;\n"
        "        } else if (p_err != 0u) break;\n"
        "    }\n"
        "    if (c_err != 0u) {\n"
        "        if (sgl == 0u) mark_err(st, c_err);\n"
        "    } else {\n"
        "        if (in_n) v_out[voff + sgl] = vr;\n"
        "        if (sgl == 0u) {\n"
        "            atomic_fetch_max_explicit(&st->iters, tot_it, memory_order_relaxed);\n"
        "            if (conv != 0u) atomic_fetch_add_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&st->tot_nr, tot_it, memory_order_relaxed);\n"
        "            atomic_max_nonneg_f32(&st->max_res_bits, final_res);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 25 <= N_mna <= 32: 1 simdgroup (32 threads) per circuit, G_lin in TG SRAM, J in 32 regs.\n"
        "#define DC32_ADD(COL, VAL) do { \\\n"
        "    switch (COL) { \\\n"
        "        case 0: c0+=(VAL); break; case 1: c1+=(VAL); break; case 2: c2+=(VAL); break; case 3: c3+=(VAL); break; \\\n"
        "        case 4: c4+=(VAL); break; case 5: c5+=(VAL); break; case 6: c6+=(VAL); break; case 7: c7+=(VAL); break; \\\n"
        "        case 8: c8+=(VAL); break; case 9: c9+=(VAL); break; case 10: c10+=(VAL); break; case 11: c11+=(VAL); break; \\\n"
        "        case 12: c12+=(VAL); break; case 13: c13+=(VAL); break; case 14: c14+=(VAL); break; case 15: c15+=(VAL); break; \\\n"
        "        case 16: c16+=(VAL); break; case 17: c17+=(VAL); break; case 18: c18+=(VAL); break; case 19: c19+=(VAL); break; \\\n"
        "        case 20: c20+=(VAL); break; case 21: c21+=(VAL); break; case 22: c22+=(VAL); break; case 23: c23+=(VAL); break; \\\n"
        "        case 24: c24+=(VAL); break; case 25: c25+=(VAL); break; case 26: c26+=(VAL); break; case 27: c27+=(VAL); break; \\\n"
        "        case 28: c28+=(VAL); break; case 29: c29+=(VAL); break; case 30: c30+=(VAL); break; case 31: c31+=(VAL); break; \\\n"
        "    } \\\n"
        "} while (0)\n"
        "#define DC32_E(I) do { float _p = simd_broadcast(c##I, pv); if (elim) c##I = fma(-lrk, _p, c##I); } while (0)\n"
        "#define DC32_P(K) do { \\\n"
        "    float _rk = c##K; \\\n"
        "    uint _nf = uint(simd_vote::vote_t(simd_ballot(active && !isfinite(_rk)))); \\\n"
        "    float _cd = (active && !row_used && isfinite(_rk)) ? fabs(_rk) : -1.0f; \\\n"
        "    float _mx = simd_max(_cd); \\\n"
        "    uint _mp = uint(simd_vote::vote_t(simd_ballot(active && !row_used && _cd == _mx && _mx >= 0.0f))); \\\n"
        "    pv = (_mp != 0u) ? ctz(_mp) : 0u; \\\n"
        "    if (sgl == K##u) piv_for_k = pv; \\\n"
        "    float _pv = simd_broadcast(_rk, pv); \\\n"
        "    if (active && lu_err == 0u) { \\\n"
        "        if (_nf != 0u || !isfinite(_pv)) lu_err = 1u; \\\n"
        "        else if (fabs(_pv) <= CKT_MIN_PIVOT) lu_err = 2u; \\\n"
        "    } \\\n"
        "    if (sgl == pv) { row_used = true; my_rank = K##u; my_u = _pv; } \\\n"
        "    elim = (active && lu_err == 0u && !row_used); \\\n"
        "    lrk = elim ? (_rk / _pv) : 0.0f; \\\n"
        "    if (elim && !isfinite(lrk)) { lu_err = 1u; elim = false; lrk = 0.0f; } \\\n"
        "    if (elim) c##K = lrk; \\\n"
        "} while (0)\n"
        "#define DC32_R31 DC32_E(31)\n"
        "#define DC32_R30 DC32_E(30); DC32_R31\n"
        "#define DC32_R29 DC32_E(29); DC32_R30\n"
        "#define DC32_R28 DC32_E(28); DC32_R29\n"
        "#define DC32_R27 DC32_E(27); DC32_R28\n"
        "#define DC32_R26 DC32_E(26); DC32_R27\n"
        "#define DC32_R25 DC32_E(25); DC32_R26\n"
        "#define DC32_R24 DC32_E(24); DC32_R25\n"
        "#define DC32_R23 DC32_E(23); DC32_R24\n"
        "#define DC32_R22 DC32_E(22); DC32_R23\n"
        "#define DC32_R21 DC32_E(21); DC32_R22\n"
        "#define DC32_R20 DC32_E(20); DC32_R21\n"
        "#define DC32_R19 DC32_E(19); DC32_R20\n"
        "#define DC32_R18 DC32_E(18); DC32_R19\n"
        "#define DC32_R17 DC32_E(17); DC32_R18\n"
        "#define DC32_R16 DC32_E(16); DC32_R17\n"
        "#define DC32_R15 DC32_E(15); DC32_R16\n"
        "#define DC32_R14 DC32_E(14); DC32_R15\n"
        "#define DC32_R13 DC32_E(13); DC32_R14\n"
        "#define DC32_R12 DC32_E(12); DC32_R13\n"
        "#define DC32_R11 DC32_E(11); DC32_R12\n"
        "#define DC32_R10 DC32_E(10); DC32_R11\n"
        "#define DC32_R9  DC32_E(9);  DC32_R10\n"
        "#define DC32_R8  DC32_E(8);  DC32_R9\n"
        "#define DC32_R7  DC32_E(7);  DC32_R8\n"
        "#define DC32_R6  DC32_E(6);  DC32_R7\n"
        "#define DC32_R5  DC32_E(5);  DC32_R6\n"
        "#define DC32_R4  DC32_E(4);  DC32_R5\n"
        "#define DC32_R3  DC32_E(3);  DC32_R4\n"
        "#define DC32_R2  DC32_E(2);  DC32_R3\n"
        "#define DC32_R1  DC32_E(1);  DC32_R2\n"
        "#define DC32_FWD(K) do { \\\n"
        "    uint _pv = simd_broadcast(piv_for_k, K##u); \\\n"
        "    float _yp = simd_broadcast(rhs_r, _pv); \\\n"
        "    if (solve_ok && my_rank > K##u) rhs_r = fma(-c##K, _yp, rhs_r); \\\n"
        "} while (0)\n"
        "#define DC32_BWD(K) do { \\\n"
        "    uint _pv = simd_broadcast(piv_for_k, K##u); \\\n"
        "    float _yp = simd_broadcast(rhs_r, _pv); \\\n"
        "    float _uv = simd_broadcast(my_u, _pv); \\\n"
        "    float _xk = solve_ok ? (_yp / _uv) : 0.0f; \\\n"
        "    if (sgl == K##u) dv_r = _xk; \\\n"
        "    if (solve_ok && my_rank < K##u) rhs_r = fma(-c##K, _xk, rhs_r); \\\n"
        "} while (0)\n"
        "\n"
        "kernel void ckt_dc_sg32_f32(\n"
        "    device const float *g_lin [[buffer(0)]],\n"
        "    device const float *i_src [[buffer(1)]],\n"
        "    device const NlTopo *nl_topo [[buffer(2)]],\n"
        "    device const float *nl_params [[buffer(3)]],\n"
        "    device const float *v_init [[buffer(4)]],\n"
        "    device float *v_out [[buffer(5)]],\n"
        "    device CktState *st [[buffer(6)]],\n"
        "    constant DcP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    // 2 simdgroups per TG -> 8 KiB TG SRAM caching G_lin for all NR iters.\n"
        "    threadgroup float tg_g[2][32][32];\n"
        "    const uint local_c = tgid * nsg + sgid;\n"
        "    if (local_c >= P.count) return;\n"
        "    const uint c = P.c0 + local_c;\n"
        "    const uint n = P.n_mna;\n"
        "    const bool in_n = (sgl < n);\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n) + ulong(sgl) * ulong(n);\n"
        "    const ulong voff = ulong(c) * ulong(n);\n"
        "    uint init_err = 0u;\n"
        "    for (uint j = 0u; j < 32u; j++) {\n"
        "        float gv = (in_n && j < n) ? g_lin[goff + j] : ((sgl == j && !in_n) ? 1.0f : 0.0f);\n"
        "        if (in_n && j < n && !isfinite(gv)) init_err |= 1u;\n"
        "        tg_g[sgid][sgl][j] = gv;\n"
        "    }\n"
        "    float isrc_r = in_n ? i_src[voff + sgl] : 0.0f;\n"
        "    float v0_r = (in_n && P.has_vinit != 0u) ? v_init[voff + sgl] : 0.0f;\n"
        "    if (in_n && (!isfinite(isrc_r) || !isfinite(v0_r))) init_err |= 1u;\n"
        "    const ulong toff = (P.shared_topo != 0u) ? 0ul : (ulong(c) * ulong(P.n_nl));\n"
        "    const ulong poff = ulong(c) * ulong(P.n_nl) * 8ul;\n"
        "    for (uint d = sgl; d < P.n_nl; d += 32u) {\n"
        "        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "        float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]);\n"
        "        float4 p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "        if (!isfinite(p0.x)||!isfinite(p0.y)||!isfinite(p0.z)||!isfinite(p0.w)||\n"
        "            !isfinite(p1.x)||!isfinite(p1.y)||!isfinite(p1.z)||!isfinite(p1.w)) {\n"
        "            init_err |= 1u;\n"
        "        } else {\n"
        "            NlTopo t = nl_topo[toff + d];\n"
        "            int lim = int(n);\n"
        "            if (t.type > CKT_DEV_PNP || t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||\n"
        "                t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) init_err |= 2u;\n"
        "            else init_err |= check_device_params(t.type, p0, p1);\n"
        "        }\n"
        "    }\n"
        "    init_err = simd_or(init_err);\n"
        "    if (init_err != 0u) { if (sgl == 0u) mark_err(st, init_err); return; }\n"
        "    float vr = v0_r;\n"
        "    uint tot_it = 0u, conv = 0u, c_err = 0u;\n"
        "    float final_res = 0.0f;\n"
        "    const uint max_passes = (P.use_gmin != 0u) ? 5u : 1u;\n"
        "    const float gmin_tbl[5] = { 0.0f, 1.0e-2f, 1.0e-4f, 1.0e-6f, 0.0f };\n"
        "    for (uint pass = 0u; pass < max_passes; pass++) {\n"
        "        if (pass == 1u) { vr = v0_r; tot_it = 0u; c_err = 0u; }\n"
        "        float gshunt = gmin_tbl[pass];\n"
        "        uint p_it = 0u, p_conv = 0u, p_err = 0u;\n"
        "        bool step_ok = false;\n"
        "        for (uint it = 0u; it <= P.max_iters; it++) {\n"
        "            float c0=tg_g[sgid][sgl][0], c1=tg_g[sgid][sgl][1], c2=tg_g[sgid][sgl][2], c3=tg_g[sgid][sgl][3];\n"
        "            float c4=tg_g[sgid][sgl][4], c5=tg_g[sgid][sgl][5], c6=tg_g[sgid][sgl][6], c7=tg_g[sgid][sgl][7];\n"
        "            float c8=tg_g[sgid][sgl][8], c9=tg_g[sgid][sgl][9], c10=tg_g[sgid][sgl][10], c11=tg_g[sgid][sgl][11];\n"
        "            float c12=tg_g[sgid][sgl][12], c13=tg_g[sgid][sgl][13], c14=tg_g[sgid][sgl][14], c15=tg_g[sgid][sgl][15];\n"
        "            float c16=tg_g[sgid][sgl][16], c17=tg_g[sgid][sgl][17], c18=tg_g[sgid][sgl][18], c19=tg_g[sgid][sgl][19];\n"
        "            float c20=tg_g[sgid][sgl][20], c21=tg_g[sgid][sgl][21], c22=tg_g[sgid][sgl][22], c23=tg_g[sgid][sgl][23];\n"
        "            float c24=tg_g[sgid][sgl][24], c25=tg_g[sgid][sgl][25], c26=tg_g[sgid][sgl][26], c27=tg_g[sgid][sgl][27];\n"
        "            float c28=tg_g[sgid][sgl][28], c29=tg_g[sgid][sgl][29], c30=tg_g[sgid][sgl][30], c31=tg_g[sgid][sgl][31];\n"
        "            float fr = in_n ? (-isrc_r) : 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) {\n"
        "                float vj = simd_broadcast(vr, j);\n"
        "                if (in_n) fr = fma(tg_g[sgid][sgl][j], vj, fr);\n"
        "            }\n"
        "            if (in_n && gshunt > 0.0f && sgl < P.n_vnodes) {\n"
        "                fr = fma(gshunt, vr, fr);\n"
        "                DC32_ADD(int(sgl), gshunt);\n"
        "            }\n"
        "            uint dev_err = 0u;\n"
        "            for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "                uint d = d0 + sgl;\n"
        "                bool has_d = (d < P.n_nl);\n"
        "                NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "                float vn0 = simd_shuffle(vr, uint(max(td.n0, 0)));\n"
        "                float vn1 = simd_shuffle(vr, uint(max(td.n1, 0)));\n"
        "                float vn2 = simd_shuffle(vr, uint(max(td.n2, 0)));\n"
        "                float vn3 = simd_shuffle(vr, uint(max(td.n3, 0)));\n"
        "                if (has_d) {\n"
        "                    float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                        ? float4(((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                        : float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                                 (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                    device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                    dev_err |= eval_one_device(td.type, tv,\n"
        "                                               float4(mp[0], mp[1], mp[2], mp[3]),\n"
        "                                               float4(mp[4], mp[5], mp[6], mp[7]), 0u, o0, o1);\n"
        "                }\n"
        "                uint cnt = min(32u, P.n_nl - d0);\n"
        "                for (uint l = 0u; l < cnt; l++) {\n"
        "                    uint ty = simd_broadcast(td.type, l);\n"
        "                    int n0 = simd_broadcast(td.n0, l), n1 = simd_broadcast(td.n1, l);\n"
        "                    int n2 = simd_broadcast(td.n2, l), n3 = simd_broadcast(td.n3, l);\n"
        "                    float x0 = simd_broadcast(o0.x, l), x1 = simd_broadcast(o0.y, l);\n"
        "                    float x2 = simd_broadcast(o0.z, l), x3 = simd_broadcast(o0.w, l);\n"
        "                    float y0 = simd_broadcast(o1.x, l), y1 = simd_broadcast(o1.y, l);\n"
        "                    float y2 = simd_broadcast(o1.z, l);\n"
        "                    int ir = int(sgl);\n"
        "                    if (!in_n || (ir != n0 && ir != n1 && ir != n2)) continue;\n"
        "                    float df = 0.0f, w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;\n"
        "                    if (ty == CKT_DEV_DIODE) {\n"
        "                        if (ir == n0) { df += x0; w0 += x1; w1 -= x1; }\n"
        "                        if (ir == n1) { df -= x0; w1 += x1; w0 -= x1; }\n"
        "                    } else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) {\n"
        "                        float gs = -(x1 + x2 + x3);\n"
        "                        if (ir == n1) { df += x0; w0 += x1; w1 += x2; w2 += gs; w3 += x3; }\n"
        "                        if (ir == n2) { df -= x0; w0 -= x1; w1 -= x2; w2 -= gs; w3 -= x3; }\n"
        "                    } else {\n"
        "                        if (ir == n0) { df += x0; w0 += y0; w1 += x3; w2 -= (x3 + y0); }\n"
        "                        if (ir == n1) { df += x1; w0 -= y1; w1 += x2; w2 -= (x2 - y1); }\n"
        "                        if (ir == n2) { df += y2; w0 -= (y0 - y1); w1 -= (x3 + x2); w2 += (x3 + y0 + x2 - y1); }\n"
        "                    }\n"
        "                    fr += df;\n"
        "                    if (w0 != 0.0f && n0 >= 0) DC32_ADD(n0, w0);\n"
        "                    if (w1 != 0.0f && n1 >= 0) DC32_ADD(n1, w1);\n"
        "                    if (w2 != 0.0f && n2 >= 0) DC32_ADD(n2, w2);\n"
        "                    if (w3 != 0.0f && n3 >= 0) DC32_ADD(n3, w3);\n"
        "                }\n"
        "            }\n"
        "            dev_err = simd_or(dev_err);\n"
        "            uint nf_f = uint(simd_vote::vote_t(simd_ballot(in_n && !isfinite(fr))));\n"
        "            float res_inf = simd_max(in_n ? fabs(fr) : 0.0f);\n"
        "            final_res = res_inf;\n"
        "            if (dev_err != 0u || nf_f != 0u) {\n"
        "                p_err = (nf_f != 0u || (dev_err & 1u) != 0u) ? 1u : 2u;\n"
        "                break;\n"
        "            }\n"
        "            if (res_inf == 0.0f || (it > 0u && (step_ok || P.n_nl == 0u) && res_inf <= P.itol)) { p_conv = 1u; break; }\n"
        "            if (it == P.max_iters) break;\n"
        "            bool active = true;\n"
        "            float rhs_r = in_n ? (-fr) : 0.0f;\n"
        "            bool row_used = false, elim = false;\n"
        "            uint my_rank = 32u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "            float my_u = 0.0f, lrk = 0.0f;\n"
        "            DC32_P(0);  DC32_R1;  DC32_P(1);  DC32_R2;  DC32_P(2);  DC32_R3;  DC32_P(3);  DC32_R4;\n"
        "            DC32_P(4);  DC32_R5;  DC32_P(5);  DC32_R6;  DC32_P(6);  DC32_R7;  DC32_P(7);  DC32_R8;\n"
        "            DC32_P(8);  DC32_R9;  DC32_P(9);  DC32_R10; DC32_P(10); DC32_R11; DC32_P(11); DC32_R12;\n"
        "            DC32_P(12); DC32_R13; DC32_P(13); DC32_R14; DC32_P(14); DC32_R15; DC32_P(15); DC32_R16;\n"
        "            DC32_P(16); DC32_R17; DC32_P(17); DC32_R18; DC32_P(18); DC32_R19; DC32_P(19); DC32_R20;\n"
        "            DC32_P(20); DC32_R21; DC32_P(21); DC32_R22; DC32_P(22); DC32_R23; DC32_P(23); DC32_R24;\n"
        "            DC32_P(24); DC32_R25; DC32_P(25); DC32_R26; DC32_P(26); DC32_R27; DC32_P(27); DC32_R28;\n"
        "            DC32_P(28); DC32_R29; DC32_P(29); DC32_R30; DC32_P(30); DC32_R31; DC32_P(31);\n"
        "            lu_err = simd_or(lu_err);\n"
        "            if (lu_err != 0u) { p_err = ((lu_err & 1u) != 0u) ? 1u : 2u; break; }\n"
        "            bool solve_ok = true;\n"
        "            DC32_FWD(0);  DC32_FWD(1);  DC32_FWD(2);  DC32_FWD(3);  DC32_FWD(4);  DC32_FWD(5);  DC32_FWD(6);  DC32_FWD(7);\n"
        "            DC32_FWD(8);  DC32_FWD(9);  DC32_FWD(10); DC32_FWD(11); DC32_FWD(12); DC32_FWD(13); DC32_FWD(14); DC32_FWD(15);\n"
        "            DC32_FWD(16); DC32_FWD(17); DC32_FWD(18); DC32_FWD(19); DC32_FWD(20); DC32_FWD(21); DC32_FWD(22); DC32_FWD(23);\n"
        "            DC32_FWD(24); DC32_FWD(25); DC32_FWD(26); DC32_FWD(27); DC32_FWD(28); DC32_FWD(29); DC32_FWD(30); DC32_FWD(31);\n"
        "            float dv_r = 0.0f;\n"
        "            DC32_BWD(31); DC32_BWD(30); DC32_BWD(29); DC32_BWD(28); DC32_BWD(27); DC32_BWD(26); DC32_BWD(25); DC32_BWD(24);\n"
        "            DC32_BWD(23); DC32_BWD(22); DC32_BWD(21); DC32_BWD(20); DC32_BWD(19); DC32_BWD(18); DC32_BWD(17); DC32_BWD(16);\n"
        "            DC32_BWD(15); DC32_BWD(14); DC32_BWD(13); DC32_BWD(12); DC32_BWD(11); DC32_BWD(10); DC32_BWD(9);  DC32_BWD(8);\n"
        "            DC32_BWD(7);  DC32_BWD(6);  DC32_BWD(5);  DC32_BWD(4);  DC32_BWD(3);  DC32_BWD(2);  DC32_BWD(1);  DC32_BWD(0);\n"
        "            if (simd_any(in_n && !isfinite(dv_r))) { p_err = 1u; break; }\n"
        "            float dv_mx = simd_max(in_n ? fabs(dv_r) : 0.0f);\n"
        "            float alpha = (dv_mx > P.vstep_max && dv_mx > 0.0f) ? (P.vstep_max / dv_mx) : 1.0f;\n"
        "            if (P.use_pnjlim != 0u && P.n_nl > 0u) {\n"
        "                float a_loc = alpha;\n"
        "                for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "                    uint d = d0 + sgl;\n"
        "                    bool has_d = (d < P.n_nl);\n"
        "                    NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                    float va = simd_shuffle(vr, uint(max(td.n0, 0)));\n"
        "                    float vb = simd_shuffle(vr, uint(max(td.n1, 0)));\n"
        "                    float vc = simd_shuffle(vr, uint(max(td.n2, 0)));\n"
        "                    float da = simd_shuffle(dv_r, uint(max(td.n0, 0)));\n"
        "                    float db = simd_shuffle(dv_r, uint(max(td.n1, 0)));\n"
        "                    float dc = simd_shuffle(dv_r, uint(max(td.n2, 0)));\n"
        "                    if (has_d && td.type == CKT_DEV_DIODE) {\n"
        "                        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                        float isat = mp[0], nvt = mp[1];\n"
        "                        float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                        float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                        float vd0 = ((td.n0 >= 0) ? va : 0.0f) - ((td.n1 >= 0) ? vb : 0.0f);\n"
        "                        float dvd = ((td.n0 >= 0) ? da : 0.0f) - ((td.n1 >= 0) ? db : 0.0f);\n"
        "                        float vt = vd0 + a_loc * dvd;\n"
        "                        float vl = spice_pnjlim(vt, vd0, nvt, vcrit);\n"
        "                        if (fabs(dvd) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                            float ad = (vl - vd0) / dvd;\n"
        "                            if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                        }\n"
        "                    } else if (has_d && (td.type == CKT_DEV_NPN || td.type == CKT_DEV_PNP)) {\n"
        "                        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                        float s = (td.type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "                        float isat = mp[0], nvt = mp[3];\n"
        "                        float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                        float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                        float vbe0 = s * (((td.n1 >= 0) ? vb : 0.0f) - ((td.n2 >= 0) ? vc : 0.0f));\n"
        "                        float dvbe = s * (((td.n1 >= 0) ? db : 0.0f) - ((td.n2 >= 0) ? dc : 0.0f));\n"
        "                        float vt = vbe0 + a_loc * dvbe;\n"
        "                        float vl = spice_pnjlim(vt, vbe0, nvt, vcrit);\n"
        "                        if (fabs(dvbe) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                            float ad = (vl - vbe0) / dvbe;\n"
        "                            if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                alpha = simd_min(a_loc);\n"
        "            }\n"
        "            float step_r = in_n ? (alpha * dv_r) : 0.0f;\n"
        "            if (in_n) vr += step_r;\n"
        "            if (simd_any(in_n && !isfinite(vr))) { p_err = 1u; break; }\n"
        "            p_it++;\n"
        "            float step_inf = simd_max(in_n ? fabs(step_r) : 0.0f);\n"
        "            float v_inf = simd_max(in_n ? fabs(vr) : 0.0f);\n"
        "            step_ok = (step_inf <= P.vtol * (1.0f + v_inf));\n"
        "            if (step_ok && P.n_nl == 0u) {\n"
        "                float fr2 = in_n ? (-isrc_r) : 0.0f;\n"
        "                for (uint j = 0u; j < n; j++) {\n"
        "                    float vj = simd_broadcast(vr, j);\n"
        "                    if (in_n) fr2 = fma(tg_g[sgid][sgl][j], vj, fr2);\n"
        "                }\n"
        "                if (in_n && gshunt > 0.0f && sgl < P.n_vnodes) fr2 = fma(gshunt, vr, fr2);\n"
        "                float rn = simd_max(in_n ? fabs(fr2) : 0.0f);\n"
        "                final_res = rn;\n"
        "                if (rn <= P.itol) { p_conv = 1u; break; }\n"
        "            }\n"
        "        }\n"
        "        tot_it += p_it; c_err = p_err; conv = p_conv;\n"
        "        if (pass == 0u) {\n"
        "            if (p_err == 1u || (p_err == 0u && (p_conv != 0u || P.use_gmin == 0u)) || (p_err == 2u && P.use_gmin == 0u)) break;\n"
        "        } else if (p_err != 0u) break;\n"
        "    }\n"
        "    if (c_err != 0u) {\n"
        "        if (sgl == 0u) mark_err(st, c_err);\n"
        "    } else {\n"
        "        if (in_n) v_out[voff + sgl] = vr;\n"
        "        if (sgl == 0u) {\n"
        "            atomic_fetch_max_explicit(&st->iters, tot_it, memory_order_relaxed);\n"
        "            if (conv != 0u) atomic_fetch_add_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&st->tot_nr, tot_it, memory_order_relaxed);\n"
        "            atomic_max_nonneg_f32(&st->max_res_bits, final_res);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 33 <= N_mna <= 48: 1 circuit per 64-thread TG using 9.4 KiB TG SRAM.\n"
        "kernel void ckt_dc_tg48_f32(\n"
        "    device const float *g_lin [[buffer(0)]],\n"
        "    device const float *i_src [[buffer(1)]],\n"
        "    device const NlTopo *nl_topo [[buffer(2)]],\n"
        "    device const float *nl_params [[buffer(3)]],\n"
        "    device const float *v_init [[buffer(4)]],\n"
        "    device float *v_out [[buffer(5)]],\n"
        "    device CktState *st [[buffer(6)]],\n"
        "    constant DcP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float J[48][49];\n"
        "    threadgroup float v[48], f[48], rhs[48], dv[48];\n"
        "    threadgroup float4 dev_o0[64], dev_o1[64];\n"
        "    threadgroup atomic_uint sh_err;\n"
        "    threadgroup uint sh_piv, sh_conv, sh_tot, sh_step_ok;\n"
        "    threadgroup float sh_alpha, sh_res;\n"
        "    if (tgid >= P.count) return;\n"
        "    const uint c = P.c0 + tgid;\n"
        "    const uint n = P.n_mna;\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n);\n"
        "    const ulong voff = ulong(c) * ulong(n);\n"
        "    const ulong toff = (P.shared_topo != 0u) ? 0ul : (ulong(c) * ulong(P.n_nl));\n"
        "    const ulong poff = ulong(c) * ulong(P.n_nl) * 8ul;\n"
        "    if (lid == 0u) { atomic_store_explicit(&sh_err, 0u, memory_order_relaxed); sh_conv = 0u; sh_tot = 0u; sh_res = 0.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint loc_err = 0u;\n"
        "    for (uint k = lid; k < n * n; k += 64u) {\n"
        "        if (!isfinite(g_lin[goff + k])) loc_err |= 1u;\n"
        "    }\n"
        "    if (lid < n) {\n"
        "        float vi = (P.has_vinit != 0u) ? v_init[voff + lid] : 0.0f;\n"
        "        float ii = i_src[voff + lid];\n"
        "        if (!isfinite(vi) || !isfinite(ii)) loc_err |= 1u;\n"
        "        v[lid] = vi;\n"
        "    }\n"
        "    if (lid < P.n_nl) {\n"
        "        device const float *mp = nl_params + poff + ulong(lid) * 8ul;\n"
        "        float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]);\n"
        "        float4 p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "        if (!isfinite(p0.x)||!isfinite(p0.y)||!isfinite(p0.z)||!isfinite(p0.w)||\n"
        "            !isfinite(p1.x)||!isfinite(p1.y)||!isfinite(p1.z)||!isfinite(p1.w)) {\n"
        "            loc_err |= 1u;\n"
        "        } else {\n"
        "            NlTopo t = nl_topo[toff + lid];\n"
        "            int lim = int(n);\n"
        "            if (t.type > CKT_DEV_PNP || t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||\n"
        "                t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) loc_err |= 2u;\n"
        "            else loc_err |= check_device_params(t.type, p0, p1);\n"
        "        }\n"
        "    }\n"
        "    loc_err = simd_or(loc_err);\n"
        "    if ((lid & 31u) == 0u) atomic_fetch_or_explicit(&sh_err, loc_err, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cur_err = atomic_load_explicit(&sh_err, memory_order_relaxed);\n"
        "    if (cur_err != 0u) { if (lid == 0u) mark_err(st, cur_err); return; }\n"
        "    const uint max_passes = (P.use_gmin != 0u) ? 5u : 1u;\n"
        "    const float gmin_tbl[5] = { 0.0f, 1.0e-2f, 1.0e-4f, 1.0e-6f, 0.0f };\n"
        "    for (uint pass = 0u; pass < max_passes; pass++) {\n"
        "        if (pass == 1u) {\n"
        "            if (lid < n) v[lid] = (P.has_vinit != 0u) ? v_init[voff + lid] : 0.0f;\n"
        "            if (lid == 0u) { sh_tot = 0u; atomic_store_explicit(&sh_err, 0u, memory_order_relaxed); }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float gshunt = gmin_tbl[pass];\n"
        "        if (lid == 0u) { sh_conv = 0u; sh_step_ok = 0u; atomic_store_explicit(&sh_err, 0u, memory_order_relaxed); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint it = 0u; it <= P.max_iters; it++) {\n"
        "            if (lid < n) {\n"
        "                float s = -i_src[voff + lid];\n"
        "                for (uint j = 0u; j < n; j++) {\n"
        "                    float gv = g_lin[goff + ulong(lid) * n + j];\n"
        "                    J[lid][j] = gv;\n"
        "                    s = fma(gv, v[j], s);\n"
        "                }\n"
        "                if (gshunt > 0.0f && lid < P.n_vnodes) {\n"
        "                    s = fma(gshunt, v[lid], s);\n"
        "                    J[lid][lid] += gshunt;\n"
        "                }\n"
        "                f[lid] = s;\n"
        "            }\n"
        "            uint de = 0u;\n"
        "            if (lid < P.n_nl) {\n"
        "                NlTopo td = nl_topo[toff + lid];\n"
        "                float4 tv = float4(0.0f);\n"
        "                if (td.type == CKT_DEV_DIODE) {\n"
        "                    tv.x = ((td.n0 >= 0) ? v[td.n0] : 0.0f) - ((td.n1 >= 0) ? v[td.n1] : 0.0f);\n"
        "                } else {\n"
        "                    tv = float4((td.n0 >= 0) ? v[td.n0] : 0.0f, (td.n1 >= 0) ? v[td.n1] : 0.0f,\n"
        "                                (td.n2 >= 0) ? v[td.n2] : 0.0f, (td.n3 >= 0) ? v[td.n3] : 0.0f);\n"
        "                }\n"
        "                device const float *mp = nl_params + poff + ulong(lid) * 8ul;\n"
        "                float4 o0, o1;\n"
        "                de = eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "                dev_o0[lid] = o0; dev_o1[lid] = o1;\n"
        "            }\n"
        "            de = simd_or(de);\n"
        "            if ((lid & 31u) == 0u) atomic_fetch_or_explicit(&sh_err, de, memory_order_relaxed);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "            if (lid < n) {\n"
        "                int ir = int(lid);\n"
        "                for (uint d = 0u; d < P.n_nl; d++) {\n"
        "                    NlTopo td = nl_topo[toff + d];\n"
        "                    float4 o0 = dev_o0[d], o1 = dev_o1[d];\n"
        "                    if (td.type == CKT_DEV_DIODE) {\n"
        "                        if (ir == td.n0) { f[lid] += o0.x; J[lid][td.n0] += o0.y; if (td.n1 >= 0) J[lid][td.n1] -= o0.y; }\n"
        "                        if (ir == td.n1) { f[lid] -= o0.x; J[lid][td.n1] += o0.y; if (td.n0 >= 0) J[lid][td.n0] -= o0.y; }\n"
        "                    } else if (td.type == CKT_DEV_NMOS || td.type == CKT_DEV_PMOS) {\n"
        "                        float gs = -(o0.y + o0.z + o0.w);\n"
        "                        if (ir == td.n1) {\n"
        "                            f[lid] += o0.x; if (td.n0 >= 0) J[lid][td.n0] += o0.y; J[lid][td.n1] += o0.z;\n"
        "                            if (td.n2 >= 0) J[lid][td.n2] += gs; if (td.n3 >= 0) J[lid][td.n3] += o0.w;\n"
        "                        }\n"
        "                        if (ir == td.n2) {\n"
        "                            f[lid] -= o0.x; if (td.n0 >= 0) J[lid][td.n0] -= o0.y; if (td.n1 >= 0) J[lid][td.n1] -= o0.z;\n"
        "                            J[lid][td.n2] -= gs; if (td.n3 >= 0) J[lid][td.n3] -= o0.w;\n"
        "                        }\n"
        "                    } else {\n"
        "                        if (ir == td.n0) {\n"
        "                            f[lid] += o0.x; J[lid][td.n0] += o1.x; if (td.n1 >= 0) J[lid][td.n1] += o0.w;\n"
        "                            if (td.n2 >= 0) J[lid][td.n2] -= (o0.w + o1.x);\n"
        "                        }\n"
        "                        if (ir == td.n1) {\n"
        "                            f[lid] += o0.y; if (td.n0 >= 0) J[lid][td.n0] -= o1.y; J[lid][td.n1] += o0.z;\n"
        "                            if (td.n2 >= 0) J[lid][td.n2] -= (o0.z - o1.y);\n"
        "                        }\n"
        "                        if (ir == td.n2) {\n"
        "                            f[lid] += o1.z; if (td.n0 >= 0) J[lid][td.n0] -= (o1.x - o1.y);\n"
        "                            if (td.n1 >= 0) J[lid][td.n1] -= (o0.w + o0.z); J[lid][td.n2] += (o0.w + o1.x + o0.z - o1.y);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                rhs[lid] = -f[lid];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == 0u) {\n"
        "                float rmx = 0.0f;\n"
        "                uint fe = 0u;\n"
        "                for (uint i = 0u; i < n; i++) {\n"
        "                    if (!isfinite(f[i])) { fe |= 1u; break; }\n"
        "                    rmx = max(rmx, fabs(f[i]));\n"
        "                }\n"
        "                if (fe != 0u) atomic_fetch_or_explicit(&sh_err, fe, memory_order_relaxed);\n"
        "                sh_res = rmx;\n"
        "                if (fe == 0u && (rmx == 0.0f || (it > 0u && (sh_step_ok != 0u || P.n_nl == 0u) && rmx <= P.itol))) sh_conv = 1u;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u || sh_conv != 0u || it == P.max_iters) break;\n"
        "            // Partial-pivoted LU in TG SRAM.\n"
        "            for (uint k = 0u; k < n; k++) {\n"
        "                if (lid == 0u) {\n"
        "                    uint pv = k; float mx = -1.0f; uint pe = 0u;\n"
        "                    for (uint i = k; i < n; i++) {\n"
        "                        float a = J[i][k];\n"
        "                        if (!isfinite(a)) { pe |= 1u; break; }\n"
        "                        if (fabs(a) > mx) { mx = fabs(a); pv = i; }\n"
        "                    }\n"
        "                    if (pe == 0u && !(mx > CKT_MIN_PIVOT)) pe |= 2u;\n"
        "                    if (pe != 0u) atomic_fetch_or_explicit(&sh_err, pe, memory_order_relaxed);\n"
        "                    sh_piv = pv;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "                uint pv = sh_piv;\n"
        "                if (pv != k) {\n"
        "                    if (lid < n) { float t = J[k][lid]; J[k][lid] = J[pv][lid]; J[pv][lid] = t; }\n"
        "                    if (lid == 0u) { float tb = rhs[k]; rhs[k] = rhs[pv]; rhs[pv] = tb; }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                float diag = J[k][k];\n"
        "                if (lid > k && lid < n) {\n"
        "                    float m = J[lid][k] / diag;\n"
        "                    if (!isfinite(m)) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "                    for (uint j = k + 1u; j < n; j++) J[lid][j] = fma(-m, J[k][j], J[lid][j]);\n"
        "                    rhs[lid] = fma(-m, rhs[k], rhs[lid]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "            }\n"
        "            if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "            if (lid == 0u) {\n"
        "                float dvmx = 0.0f; uint be = 0u;\n"
        "                for (int i = int(n) - 1; i >= 0; i--) {\n"
        "                    float s = rhs[i];\n"
        "                    for (uint j = uint(i) + 1u; j < n; j++) s = fma(-J[i][j], dv[j], s);\n"
        "                    float x = s / J[i][i];\n"
        "                    if (!isfinite(x)) { be |= 1u; break; }\n"
        "                    dv[i] = x;\n"
        "                    dvmx = max(dvmx, fabs(x));\n"
        "                }\n"
        "                if (be != 0u) atomic_fetch_or_explicit(&sh_err, be, memory_order_relaxed);\n"
        "                float a = (dvmx > P.vstep_max && dvmx > 0.0f) ? (P.vstep_max / dvmx) : 1.0f;\n"
        "                if (be == 0u && P.use_pnjlim != 0u && P.n_nl > 0u) {\n"
        "                    for (uint d = 0u; d < P.n_nl; d++) {\n"
        "                        NlTopo td = nl_topo[toff + d];\n"
        "                        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                        if (td.type == CKT_DEV_DIODE) {\n"
        "                            float isat = mp[0], nvt = mp[1];\n"
        "                            float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                            float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                            float vd0 = ((td.n0 >= 0) ? v[td.n0] : 0.0f) - ((td.n1 >= 0) ? v[td.n1] : 0.0f);\n"
        "                            float dvd = ((td.n0 >= 0) ? dv[td.n0] : 0.0f) - ((td.n1 >= 0) ? dv[td.n1] : 0.0f);\n"
        "                            float vt = vd0 + a * dvd, vl = spice_pnjlim(vt, vd0, nvt, vcrit);\n"
        "                            if (fabs(dvd) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                float ad = (vl - vd0) / dvd;\n"
        "                                if (ad > 0.01f && ad < a) a = ad;\n"
        "                            }\n"
        "                        } else if (td.type == CKT_DEV_NPN || td.type == CKT_DEV_PNP) {\n"
        "                            float s = (td.type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "                            float isat = mp[0], nvt = mp[3];\n"
        "                            float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                            float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                            float vbe0 = s * (((td.n1 >= 0) ? v[td.n1] : 0.0f) - ((td.n2 >= 0) ? v[td.n2] : 0.0f));\n"
        "                            float dvbe = s * (((td.n1 >= 0) ? dv[td.n1] : 0.0f) - ((td.n2 >= 0) ? dv[td.n2] : 0.0f));\n"
        "                            float vt = vbe0 + a * dvbe, vl = spice_pnjlim(vt, vbe0, nvt, vcrit);\n"
        "                            if (fabs(dvbe) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                float ad = (vl - vbe0) / dvbe;\n"
        "                                if (ad > 0.01f && ad < a) a = ad;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                sh_alpha = a;\n"
        "                sh_tot++;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "            if (lid < n) {\n"
        "                v[lid] += sh_alpha * dv[lid];\n"
        "                if (!isfinite(v[lid])) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == 0u) {\n"
        "                float sinf = 0.0f, vinf = 0.0f;\n"
        "                for (uint i = 0u; i < n; i++) { sinf = max(sinf, fabs(sh_alpha * dv[i])); vinf = max(vinf, fabs(v[i])); }\n"
        "                sh_step_ok = (sinf <= P.vtol * (1.0f + vinf)) ? 1u : 0u;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "        }\n"
        "        uint pe_end = atomic_load_explicit(&sh_err, memory_order_relaxed);\n"
        "        if (pass == 0u) {\n"
        "            if (pe_end == 1u || (pe_end == 0u && (sh_conv != 0u || P.use_gmin == 0u)) || (pe_end == 2u && P.use_gmin == 0u)) break;\n"
        "        } else if (pe_end != 0u) break;\n"
        "    }\n"
        "    uint fin_err = atomic_load_explicit(&sh_err, memory_order_relaxed);\n"
        "    if (fin_err != 0u) {\n"
        "        if (lid == 0u) mark_err(st, fin_err);\n"
        "    } else {\n"
        "        if (lid < n) v_out[voff + lid] = v[lid];\n"
        "        if (lid == 0u) {\n"
        "            atomic_fetch_max_explicit(&st->iters, sh_tot, memory_order_relaxed);\n"
        "            if (sh_conv != 0u) atomic_fetch_add_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&st->tot_nr, sh_tot, memory_order_relaxed);\n"
        "            atomic_max_nonneg_f32(&st->max_res_bits, sh_res);\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// MSL Part 3A: Multi-Step Nonlinear L-Stable TR-BDF2 & BE Transient Solvers
// ---------------------------------------------------------------------------

static NSString *ckt_msl_part3a(void)
{
    return @
        "\n"
        "// N_mna <= 16: 4 circuits/TG (64 threads, 2 SGs), 8 KiB TG SRAM for A=G+aC and C, J in 16 regs.\n"
        "kernel void ckt_tr_sg16_f32(\n"
        "    device const float *g_lin [[buffer(0)]],\n"
        "    device const float *c_mat [[buffer(1)]],\n"
        "    device const float *u_dc [[buffer(2)]],\n"
        "    device const float *u_ac [[buffer(3)]],\n"
        "    device const NlTopo *nl_topo [[buffer(4)]],\n"
        "    device const float *nl_params [[buffer(5)]],\n"
        "    device const float *x0_buf [[buffer(6)]],\n"
        "    device float *x_out [[buffer(7)]],\n"
        "    device float *probe_out [[buffer(8)]],\n"
        "    device CktState *st [[buffer(9)]],\n"
        "    constant TrP &P [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float tg_a[4][16][16];\n"
        "    threadgroup float tg_c[4][16][16];\n"
        "    const uint base = sgl & 16u;\n"
        "    const uint r = sgl & 15u;\n"
        "    const uint slot = sgid * 2u + (sgl >> 4u);\n"
        "    const uint local_c = (tgid * nsg + sgid) * 2u + (sgl >> 4u);\n"
        "    const bool valid_c = (local_c < P.count);\n"
        "    const uint c = P.c0 + (valid_c ? local_c : 0u);\n"
        "    const uint n = P.n_mna;\n"
        "    const bool in_n = valid_c && (r < n);\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n) + ulong(r) * ulong(n);\n"
        "    const ulong voff = ulong(c) * ulong(n);\n"
        "    const ulong toff = (P.shared_topo != 0u) ? 0ul : (ulong(c) * ulong(P.n_nl));\n"
        "    const ulong poff = ulong(c) * ulong(P.n_nl) * 8ul;\n"
        "    const float h = P.dt, inv_h = 1.0f / h;\n"
        "    const float alpha_c = (P.integ == 0u) ? (CKT_TR_ALPHA * inv_h) : inv_h;\n"
        "    const float bg = CKT_TR_BG * inv_h, bn = CKT_TR_BN * inv_h;\n"
        "    uint init_err = 0u;\n"
        "    bool dyn_r = false;\n"
        "    for (uint j = 0u; j < 16u; j++) {\n"
        "        float gv = (in_n && j < n) ? g_lin[goff + j] : ((r == j && !in_n) ? 1.0f : 0.0f);\n"
        "        float cv = (in_n && j < n) ? c_mat[goff + j] : 0.0f;\n"
        "        if (in_n && j < n && (!isfinite(gv) || !isfinite(cv))) init_err |= 1u;\n"
        "        if (in_n && j < n && cv != 0.0f) dyn_r = true;\n"
        "        tg_a[slot][r][j] = gv;\n"
        "        tg_c[slot][r][j] = cv;\n"
        "    }\n"
        "    float udc_r = in_n ? u_dc[voff + r] : 0.0f;\n"
        "    float uac_r = (in_n && P.has_uac != 0u) ? u_ac[voff + r] : 0.0f;\n"
        "    float xr = in_n ? x0_buf[voff + r] : 0.0f;\n"
        "    if (in_n && (!isfinite(udc_r) || !isfinite(uac_r) || !isfinite(xr))) init_err |= 1u;\n"
        "    for (uint d = r; valid_c && d < P.n_nl; d += 16u) {\n"
        "        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "        float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]);\n"
        "        float4 p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "        if (!isfinite(p0.x)||!isfinite(p0.y)||!isfinite(p0.z)||!isfinite(p0.w)||\n"
        "            !isfinite(p1.x)||!isfinite(p1.y)||!isfinite(p1.z)||!isfinite(p1.w)) {\n"
        "            init_err |= 1u;\n"
        "        } else {\n"
        "            NlTopo t = nl_topo[toff + d];\n"
        "            int lim = int(n);\n"
        "            if (t.type > CKT_DEV_PNP || t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||\n"
        "                t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) init_err |= 2u;\n"
        "            else init_err |= check_device_params(t.type, p0, p1);\n"
        "        }\n"
        "    }\n"
        "    init_err = sub16_or(init_err);\n"
        "    bool c_ok = valid_c && (init_err == 0u);\n"
        "    if (valid_c && init_err != 0u && r == 0u) mark_err(st, init_err);\n"
        "    if (!simd_any(c_ok)) return;\n"
        "    // Compute initial q = C * x0 and (for TR-BDF2) qd = -F(x0, 0) on dynamic rows.\n"
        "    float qr = 0.0f, qdr = 0.0f;\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        float xj = simd_shuffle(xr, base + j);\n"
        "        if (in_n) qr = fma(tg_c[slot][r][j], xj, qr);\n"
        "    }\n"
        "    if (P.integ == 0u) {\n"
        "        float s0 = (P.has_uac != 0u) ? precise::sin(P.phi_src) : 0.0f;\n"
        "        float f0r = in_n ? (-(udc_r + uac_r * s0)) : 0.0f;\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            float xj = simd_shuffle(xr, base + j);\n"
        "            if (in_n) f0r = fma(tg_a[slot][r][j], xj, f0r);\n"
        "        }\n"
        "        uint de0 = 0u;\n"
        "        for (uint d0 = 0u; d0 < P.n_nl; d0 += 16u) {\n"
        "            uint d = d0 + r;\n"
        "            bool has_d = c_ok && (d < P.n_nl);\n"
        "            NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "            float vn0 = simd_shuffle(xr, base + uint(max(td.n0, 0)));\n"
        "            float vn1 = simd_shuffle(xr, base + uint(max(td.n1, 0)));\n"
        "            float vn2 = simd_shuffle(xr, base + uint(max(td.n2, 0)));\n"
        "            float vn3 = simd_shuffle(xr, base + uint(max(td.n3, 0)));\n"
        "            float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "            if (has_d) {\n"
        "                float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                    ? float4(((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                    : float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                             (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                de0 |= eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "            }\n"
        "            uint cnt = min(16u, P.n_nl - d0);\n"
        "            for (uint l = 0u; l < cnt; l++) {\n"
        "                uint sl = base + l;\n"
        "                uint ty = simd_shuffle(td.type, sl);\n"
        "                int n0 = simd_shuffle(td.n0, sl), n1 = simd_shuffle(td.n1, sl), n2 = simd_shuffle(td.n2, sl);\n"
        "                float x0 = simd_shuffle(o0.x, sl), x1 = simd_shuffle(o0.y, sl), y2 = simd_shuffle(o1.z, sl);\n"
        "                if (!c_ok || !in_n) continue;\n"
        "                int ir = int(r);\n"
        "                if (ty == CKT_DEV_DIODE) { if (ir == n0) f0r += x0; if (ir == n1) f0r -= x0; }\n"
        "                else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) { if (ir == n1) f0r += x0; if (ir == n2) f0r -= x0; }\n"
        "                else { if (ir == n0) f0r += x0; if (ir == n1) f0r += x1; if (ir == n2) f0r += y2; }\n"
        "            }\n"
        "        }\n"
        "        de0 = sub16_or(de0);\n"
        "        qdr = (in_n && dyn_r) ? (-f0r) : 0.0f;\n"
        "        uint nf0 = sub16_ballot(c_ok && in_n && (!isfinite(qr) || !isfinite(qdr)), base);\n"
        "        if (c_ok && (de0 != 0u || nf0 != 0u)) {\n"
        "            if (r == 0u) mark_err(st, (nf0 != 0u || (de0 & 1u) != 0u) ? 1u : 2u);\n"
        "            c_ok = false;\n"
        "        }\n"
        "    }\n"
        "    // Overwrite tg_a with G + alpha_c * C (used on every stage of every step).\n"
        "    for (uint j = 0u; j < 16u; j++) {\n"
        "        if (in_n && j < n) tg_a[slot][r][j] = fma(alpha_c, tg_c[slot][r][j], tg_a[slot][r][j]);\n"
        "    }\n"
        "    uint c_err = 0u, all_conv = 1u, max_it = 0u, tot_it = 0u;\n"
        "    // Pre-factor linear system once into tg_a when n_nl == 0 (zero extra live regs).\n"
        "    uint l_rank = 16u, l_pivk = 0u; float l_u = 0.0f;\n"
        "    if (P.n_nl == 0u) {\n"
        "        float c0=tg_a[slot][r][0], c1=tg_a[slot][r][1], c2=tg_a[slot][r][2], c3=tg_a[slot][r][3];\n"
        "        float c4=tg_a[slot][r][4], c5=tg_a[slot][r][5], c6=tg_a[slot][r][6], c7=tg_a[slot][r][7];\n"
        "        float c8=tg_a[slot][r][8], c9=tg_a[slot][r][9], c10=tg_a[slot][r][10], c11=tg_a[slot][r][11];\n"
        "        float c12=tg_a[slot][r][12], c13=tg_a[slot][r][13], c14=tg_a[slot][r][14], c15=tg_a[slot][r][15];\n"
        "        bool active = c_ok, row_used = false, elim = false;\n"
        "        uint my_rank = 16u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "        float my_u = 0.0f, lrk = 0.0f;\n"
        "        DC16_P(0);  DC16_R1;  DC16_P(1);  DC16_R2;  DC16_P(2);  DC16_R3;  DC16_P(3);  DC16_R4;\n"
        "        DC16_P(4);  DC16_R5;  DC16_P(5);  DC16_R6;  DC16_P(6);  DC16_R7;  DC16_P(7);  DC16_R8;\n"
        "        DC16_P(8);  DC16_R9;  DC16_P(9);  DC16_R10; DC16_P(10); DC16_R11; DC16_P(11); DC16_R12;\n"
        "        DC16_P(12); DC16_R13; DC16_P(13); DC16_R14; DC16_P(14); DC16_R15; DC16_P(15);\n"
        "        lu_err = sub16_or(lu_err);\n"
        "        if (c_ok && lu_err != 0u) { c_err = ((lu_err & 1u) != 0u) ? 1u : 2u; c_ok = false; }\n"
        "        tg_a[slot][r][0]=c0;  tg_a[slot][r][1]=c1;  tg_a[slot][r][2]=c2;  tg_a[slot][r][3]=c3;\n"
        "        tg_a[slot][r][4]=c4;  tg_a[slot][r][5]=c5;  tg_a[slot][r][6]=c6;  tg_a[slot][r][7]=c7;\n"
        "        tg_a[slot][r][8]=c8;  tg_a[slot][r][9]=c9;  tg_a[slot][r][10]=c10; tg_a[slot][r][11]=c11;\n"
        "        tg_a[slot][r][12]=c12; tg_a[slot][r][13]=c13; tg_a[slot][r][14]=c14; tg_a[slot][r][15]=c15;\n"
        "        l_rank = my_rank; l_pivk = piv_for_k; l_u = my_u;\n"
        "    }\n"
        "    const uint n_stages = (P.integ == 0u) ? 2u : 1u;\n"
        "    for (uint step = 0u; step < P.n_steps; step++) {\n"
        "        if (!simd_any(c_ok)) break;\n"
        "        float qg_r = 0.0f;\n"
        "        for (uint stg = 0u; stg < n_stages; stg++) {\n"
        "            float t_ev = (P.integ == 0u && stg == 0u) ? ((float(step) + CKT_TR_GAMMA) * h) : (float(step + 1u) * h);\n"
        "            float sv = (P.has_uac != 0u) ? precise::sin(P.omega_src * t_ev + P.phi_src) : 0.0f;\n"
        "            float ui = in_n ? (udc_r + uac_r * sv) : 0.0f;\n"
        "            float rhs_eff = 0.0f;\n"
        "            if (in_n) {\n"
        "                if (P.integ == 0u) rhs_eff = (stg == 0u) ? (ui + alpha_c * qr + qdr) : (ui + bg * qg_r - bn * qr);\n"
        "                else rhs_eff = ui + inv_h * qr;\n"
        "            }\n"
        "            if (P.n_nl == 0u) {\n"
        "                float c0=tg_a[slot][r][0], c1=tg_a[slot][r][1], c2=tg_a[slot][r][2], c3=tg_a[slot][r][3];\n"
        "                float c4=tg_a[slot][r][4], c5=tg_a[slot][r][5], c6=tg_a[slot][r][6], c7=tg_a[slot][r][7];\n"
        "                float c8=tg_a[slot][r][8], c9=tg_a[slot][r][9], c10=tg_a[slot][r][10], c11=tg_a[slot][r][11];\n"
        "                float c12=tg_a[slot][r][12], c13=tg_a[slot][r][13], c14=tg_a[slot][r][14], c15=tg_a[slot][r][15];\n"
        "                uint my_rank = l_rank, piv_for_k = l_pivk; float my_u = l_u;\n"
        "                bool solve_ok = c_ok;\n"
        "                float rhs_r = (solve_ok && in_n) ? rhs_eff : 0.0f;\n"
        "                DC16_FWD(0);  DC16_FWD(1);  DC16_FWD(2);  DC16_FWD(3);\n"
        "                DC16_FWD(4);  DC16_FWD(5);  DC16_FWD(6);  DC16_FWD(7);\n"
        "                DC16_FWD(8);  DC16_FWD(9);  DC16_FWD(10); DC16_FWD(11);\n"
        "                DC16_FWD(12); DC16_FWD(13); DC16_FWD(14); DC16_FWD(15);\n"
        "                float dv_r = 0.0f;\n"
        "                DC16_BWD(15); DC16_BWD(14); DC16_BWD(13); DC16_BWD(12);\n"
        "                DC16_BWD(11); DC16_BWD(10); DC16_BWD(9);  DC16_BWD(8);\n"
        "                DC16_BWD(7);  DC16_BWD(6);  DC16_BWD(5);  DC16_BWD(4);\n"
        "                DC16_BWD(3);  DC16_BWD(2);  DC16_BWD(1);  DC16_BWD(0);\n"
        "                uint nf_x = sub16_ballot(c_ok && in_n && !isfinite(dv_r), base);\n"
        "                if (c_ok) {\n"
        "                    if (nf_x != 0u) { c_err = 1u; c_ok = false; }\n"
        "                    else { if (in_n) xr = dv_r; tot_it++; if (1u > max_it) max_it = 1u; }\n"
        "                }\n"
        "            } else {\n"
        "                bool nr_act = c_ok, step_ok = false;\n"
        "                uint nr_conv = 0u, nr_it = 0u, nr_err = 0u;\n"
        "                for (uint it = 0u; it <= P.max_nr; it++) {\n"
        "                    if (!simd_any(nr_act)) break;\n"
        "                    float c0=tg_a[slot][r][0], c1=tg_a[slot][r][1], c2=tg_a[slot][r][2], c3=tg_a[slot][r][3];\n"
        "                    float c4=tg_a[slot][r][4], c5=tg_a[slot][r][5], c6=tg_a[slot][r][6], c7=tg_a[slot][r][7];\n"
        "                    float c8=tg_a[slot][r][8], c9=tg_a[slot][r][9], c10=tg_a[slot][r][10], c11=tg_a[slot][r][11];\n"
        "                    float c12=tg_a[slot][r][12], c13=tg_a[slot][r][13], c14=tg_a[slot][r][14], c15=tg_a[slot][r][15];\n"
        "                    float fr = in_n ? (-rhs_eff) : 0.0f;\n"
        "                    for (uint j = 0u; j < n; j++) {\n"
        "                        float xj = simd_shuffle(xr, base + j);\n"
        "                        if (in_n) fr = fma(tg_a[slot][r][j], xj, fr);\n"
        "                    }\n"
        "                    uint de = 0u;\n"
        "                    for (uint d0 = 0u; d0 < P.n_nl; d0 += 16u) {\n"
        "                        uint d = d0 + r;\n"
        "                        bool has_d = nr_act && (d < P.n_nl);\n"
        "                        NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                        float vn0 = simd_shuffle(xr, base + uint(max(td.n0, 0)));\n"
        "                        float vn1 = simd_shuffle(xr, base + uint(max(td.n1, 0)));\n"
        "                        float vn2 = simd_shuffle(xr, base + uint(max(td.n2, 0)));\n"
        "                        float vn3 = simd_shuffle(xr, base + uint(max(td.n3, 0)));\n"
        "                        float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "                        if (has_d) {\n"
        "                            float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                                ? float4(((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                                : float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                                         (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                            device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                            de |= eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "                        }\n"
        "                        uint cnt = min(16u, P.n_nl - d0);\n"
        "                        for (uint l = 0u; l < cnt; l++) {\n"
        "                            uint sl = base + l;\n"
        "                            uint ty = simd_shuffle(td.type, sl);\n"
        "                            int n0 = simd_shuffle(td.n0, sl), n1 = simd_shuffle(td.n1, sl);\n"
        "                            int n2 = simd_shuffle(td.n2, sl), n3 = simd_shuffle(td.n3, sl);\n"
        "                            float x0 = simd_shuffle(o0.x, sl), x1 = simd_shuffle(o0.y, sl);\n"
        "                            float x2 = simd_shuffle(o0.z, sl), x3 = simd_shuffle(o0.w, sl);\n"
        "                            float y0 = simd_shuffle(o1.x, sl), y1 = simd_shuffle(o1.y, sl), y2 = simd_shuffle(o1.z, sl);\n"
        "                            int ir = int(r);\n"
        "                            if (!nr_act || !in_n || (ir != n0 && ir != n1 && ir != n2)) continue;\n"
        "                            float df = 0.0f, w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;\n"
        "                            if (ty == CKT_DEV_DIODE) {\n"
        "                                if (ir == n0) { df += x0; w0 += x1; w1 -= x1; }\n"
        "                                if (ir == n1) { df -= x0; w1 += x1; w0 -= x1; }\n"
        "                            } else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) {\n"
        "                                float gs = -(x1 + x2 + x3);\n"
        "                                if (ir == n1) { df += x0; w0 += x1; w1 += x2; w2 += gs; w3 += x3; }\n"
        "                                if (ir == n2) { df -= x0; w0 -= x1; w1 -= x2; w2 -= gs; w3 -= x3; }\n"
        "                            } else {\n"
        "                                if (ir == n0) { df += x0; w0 += y0; w1 += x3; w2 -= (x3 + y0); }\n"
        "                                if (ir == n1) { df += x1; w0 -= y1; w1 += x2; w2 -= (x2 - y1); }\n"
        "                                if (ir == n2) { df += y2; w0 -= (y0 - y1); w1 -= (x3 + x2); w2 += (x3 + y0 + x2 - y1); }\n"
        "                            }\n"
        "                            fr += df;\n"
        "                            if (w0 != 0.0f && n0 >= 0) DC16_ADD(n0, w0);\n"
        "                            if (w1 != 0.0f && n1 >= 0) DC16_ADD(n1, w1);\n"
        "                            if (w2 != 0.0f && n2 >= 0) DC16_ADD(n2, w2);\n"
        "                            if (w3 != 0.0f && n3 >= 0) DC16_ADD(n3, w3);\n"
        "                        }\n"
        "                    }\n"
        "                    de = sub16_or(de);\n"
        "                    uint nf_f = sub16_ballot(nr_act && in_n && !isfinite(fr), base);\n"
        "                    float rinf = sub16_max((nr_act && in_n) ? fabs(fr) : 0.0f);\n"
        "                    if (nr_act) {\n"
        "                        if (de != 0u || nf_f != 0u) { nr_err = (nf_f != 0u || (de & 1u) != 0u) ? 1u : 2u; nr_act = false; }\n"
        "                        else if (rinf == 0.0f || (it > 0u && step_ok && rinf <= P.itol)) { nr_conv = 1u; nr_act = false; }\n"
        "                        else if (it == P.max_nr) { nr_act = false; }\n"
        "                    }\n"
        "                    if (it == P.max_nr || !simd_any(nr_act)) break;\n"
        "                    bool active = nr_act;\n"
        "                    float rhs_r = (active && in_n) ? (-fr) : 0.0f;\n"
        "                    bool row_used = false, elim = false;\n"
        "                    uint my_rank = 16u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "                    float my_u = 0.0f, lrk = 0.0f;\n"
        "                    DC16_P(0);  DC16_R1;  DC16_P(1);  DC16_R2;  DC16_P(2);  DC16_R3;  DC16_P(3);  DC16_R4;\n"
        "                    DC16_P(4);  DC16_R5;  DC16_P(5);  DC16_R6;  DC16_P(6);  DC16_R7;  DC16_P(7);  DC16_R8;\n"
        "                    DC16_P(8);  DC16_R9;  DC16_P(9);  DC16_R10; DC16_P(10); DC16_R11; DC16_P(11); DC16_R12;\n"
        "                    DC16_P(12); DC16_R13; DC16_P(13); DC16_R14; DC16_P(14); DC16_R15; DC16_P(15);\n"
        "                    lu_err = sub16_or(lu_err);\n"
        "                    bool solve_ok = active && (lu_err == 0u);\n"
        "                    DC16_FWD(0);  DC16_FWD(1);  DC16_FWD(2);  DC16_FWD(3);\n"
        "                    DC16_FWD(4);  DC16_FWD(5);  DC16_FWD(6);  DC16_FWD(7);\n"
        "                    DC16_FWD(8);  DC16_FWD(9);  DC16_FWD(10); DC16_FWD(11);\n"
        "                    DC16_FWD(12); DC16_FWD(13); DC16_FWD(14); DC16_FWD(15);\n"
        "                    float dv_r = 0.0f;\n"
        "                    DC16_BWD(15); DC16_BWD(14); DC16_BWD(13); DC16_BWD(12);\n"
        "                    DC16_BWD(11); DC16_BWD(10); DC16_BWD(9);  DC16_BWD(8);\n"
        "                    DC16_BWD(7);  DC16_BWD(6);  DC16_BWD(5);  DC16_BWD(4);\n"
        "                    DC16_BWD(3);  DC16_BWD(2);  DC16_BWD(1);  DC16_BWD(0);\n"
        "                    uint nf_dv = sub16_ballot(solve_ok && in_n && !isfinite(dv_r), base);\n"
        "                    if (active && (lu_err != 0u || nf_dv != 0u)) {\n"
        "                        nr_err = (nf_dv != 0u || (lu_err & 1u) != 0u) ? 1u : 2u;\n"
        "                        nr_act = false; solve_ok = false;\n"
        "                    }\n"
        "                    float dvmx = sub16_max((solve_ok && in_n) ? fabs(dv_r) : 0.0f);\n"
        "                    float al = (dvmx > P.vstep_max && dvmx > 0.0f) ? (P.vstep_max / dvmx) : 1.0f;\n"
        "                    if (P.use_pnjlim != 0u) {\n"
        "                        float a_loc = al;\n"
        "                        for (uint d0 = 0u; d0 < P.n_nl; d0 += 16u) {\n"
        "                            uint d = d0 + r;\n"
        "                            bool has_d = solve_ok && (d < P.n_nl);\n"
        "                            NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                            float va = simd_shuffle(xr, base + uint(max(td.n0, 0)));\n"
        "                            float vb = simd_shuffle(xr, base + uint(max(td.n1, 0)));\n"
        "                            float vc = simd_shuffle(xr, base + uint(max(td.n2, 0)));\n"
        "                            float da = simd_shuffle(dv_r, base + uint(max(td.n0, 0)));\n"
        "                            float db = simd_shuffle(dv_r, base + uint(max(td.n1, 0)));\n"
        "                            float dc = simd_shuffle(dv_r, base + uint(max(td.n2, 0)));\n"
        "                            if (has_d && td.type == CKT_DEV_DIODE) {\n"
        "                                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                                float isat = mp[0], nvt = mp[1];\n"
        "                                float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                                float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                                float vd0 = ((td.n0 >= 0) ? va : 0.0f) - ((td.n1 >= 0) ? vb : 0.0f);\n"
        "                                float dvd = ((td.n0 >= 0) ? da : 0.0f) - ((td.n1 >= 0) ? db : 0.0f);\n"
        "                                float vt = vd0 + a_loc * dvd;\n"
        "                                float vl = spice_pnjlim(vt, vd0, nvt, vcrit);\n"
        "                                if (fabs(dvd) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                    float ad = (vl - vd0) / dvd;\n"
        "                                    if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                                }\n"
        "                            } else if (has_d && (td.type == CKT_DEV_NPN || td.type == CKT_DEV_PNP)) {\n"
        "                                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                                float s = (td.type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "                                float isat = mp[0], nvt = mp[3];\n"
        "                                float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                                float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                                float vbe0 = s * (((td.n1 >= 0) ? vb : 0.0f) - ((td.n2 >= 0) ? vc : 0.0f));\n"
        "                                float dvbe = s * (((td.n1 >= 0) ? db : 0.0f) - ((td.n2 >= 0) ? dc : 0.0f));\n"
        "                                float vt = vbe0 + a_loc * dvbe;\n"
        "                                float vl = spice_pnjlim(vt, vbe0, nvt, vcrit);\n"
        "                                if (fabs(dvbe) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                    float ad = (vl - vbe0) / dvbe;\n"
        "                                    if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                        al = sub16_min(a_loc);\n"
        "                    }\n"
        "                    float step_r = (solve_ok && in_n) ? (al * dv_r) : 0.0f;\n"
        "                    if (solve_ok && in_n) xr += step_r;\n"
        "                    uint nf_v = sub16_ballot(solve_ok && in_n && !isfinite(xr), base);\n"
        "                    float sinf = sub16_max((solve_ok && in_n) ? fabs(step_r) : 0.0f);\n"
        "                    float xinf = sub16_max((solve_ok && in_n) ? fabs(xr) : 0.0f);\n"
        "                    if (solve_ok) { nr_it++; step_ok = (sinf <= P.vtol * (1.0f + xinf)); if (nf_v != 0u) { nr_err = 1u; nr_act = false; } }\n"
        "                }\n"
        "                if (c_ok) {\n"
        "                    tot_it += nr_it;\n"
        "                    if (nr_it > max_it) max_it = nr_it;\n"
        "                    if (nr_conv == 0u) all_conv = 0u;\n"
        "                    if (nr_err != 0u) { c_err = nr_err; c_ok = false; }\n"
        "                }\n"
        "            }\n"
        "            float qnew = 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) {\n"
        "                float xj = simd_shuffle(xr, base + j);\n"
        "                if (in_n) qnew = fma(tg_c[slot][r][j], xj, qnew);\n"
        "            }\n"
        "            if (P.integ == 0u && stg == 0u) {\n"
        "                uint nfq = sub16_ballot(c_ok && in_n && !isfinite(qnew), base);\n"
        "                if (c_ok && nfq != 0u) { c_err = 1u; c_ok = false; }\n"
        "                else qg_r = qnew;\n"
        "            } else {\n"
        "                float qd_new = (P.integ == 0u && in_n && dyn_r) ? (alpha_c * qnew - bg * qg_r + bn * qr) : 0.0f;\n"
        "                uint nfq = sub16_ballot(c_ok && in_n && (!isfinite(qnew) || !isfinite(qd_new)), base);\n"
        "                if (c_ok && nfq != 0u) { c_err = 1u; c_ok = false; }\n"
        "                else if (c_ok) { qr = qnew; qdr = qd_new; }\n"
        "            }\n"
        "        }\n"
        "        if (c_ok && P.has_probe != 0u && r == P.probe_node) {\n"
        "            probe_out[ulong(c) * ulong(P.n_steps) + ulong(step)] = xr;\n"
        "        }\n"
        "    }\n"
        "    if (valid_c && init_err == 0u) {\n"
        "        if (c_err != 0u) { if (r == 0u) mark_err(st, c_err); }\n"
        "        else if (c_ok) {\n"
        "            if (in_n) x_out[voff + r] = xr;\n"
        "            if (r == 0u) {\n"
        "                atomic_fetch_max_explicit(&st->iters, max_it, memory_order_relaxed);\n"
        "                if (all_conv != 0u) atomic_fetch_add_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "                atomic_fetch_add_explicit(&st->tot_nr, tot_it, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 17 <= N_mna <= 24: 2 circuits/TG (64 threads, 2 SGs), 9 KiB TG SRAM for A=G+aC and C, J in 24 regs.\n"
        "kernel void ckt_tr_sg24_f32(\n"
        "    device const float *g_lin [[buffer(0)]],\n"
        "    device const float *c_mat [[buffer(1)]],\n"
        "    device const float *u_dc [[buffer(2)]],\n"
        "    device const float *u_ac [[buffer(3)]],\n"
        "    device const NlTopo *nl_topo [[buffer(4)]],\n"
        "    device const float *nl_params [[buffer(5)]],\n"
        "    device const float *x0_buf [[buffer(6)]],\n"
        "    device float *x_out [[buffer(7)]],\n"
        "    device float *probe_out [[buffer(8)]],\n"
        "    device CktState *st [[buffer(9)]],\n"
        "    constant TrP &P [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float tg_a[2][24][24];\n"
        "    threadgroup float tg_c[2][24][24];\n"
        "    const uint local_c = tgid * nsg + sgid;\n"
        "    if (local_c >= P.count) return;\n"
        "    const uint c = P.c0 + local_c;\n"
        "    const uint n = P.n_mna;\n"
        "    const bool in_24 = (sgl < 24u);\n"
        "    const bool in_n = (sgl < n);\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n) + ulong(sgl) * ulong(n);\n"
        "    const ulong voff = ulong(c) * ulong(n);\n"
        "    const ulong toff = (P.shared_topo != 0u) ? 0ul : (ulong(c) * ulong(P.n_nl));\n"
        "    const ulong poff = ulong(c) * ulong(P.n_nl) * 8ul;\n"
        "    const float h = P.dt, inv_h = 1.0f / h;\n"
        "    const float alpha_c = (P.integ == 0u) ? (CKT_TR_ALPHA * inv_h) : inv_h;\n"
        "    const float bg = CKT_TR_BG * inv_h, bn = CKT_TR_BN * inv_h;\n"
        "    uint init_err = 0u;\n"
        "    bool dyn_r = false;\n"
        "    if (in_24) {\n"
        "        for (uint j = 0u; j < 24u; j++) {\n"
        "            float gv = (in_n && j < n) ? g_lin[goff + j] : ((sgl == j && !in_n) ? 1.0f : 0.0f);\n"
        "            float cv = (in_n && j < n) ? c_mat[goff + j] : 0.0f;\n"
        "            if (in_n && j < n && (!isfinite(gv) || !isfinite(cv))) init_err |= 1u;\n"
        "            if (in_n && j < n && cv != 0.0f) dyn_r = true;\n"
        "            tg_a[sgid][sgl][j] = gv;\n"
        "            tg_c[sgid][sgl][j] = cv;\n"
        "        }\n"
        "    }\n"
        "    float udc_r = in_n ? u_dc[voff + sgl] : 0.0f;\n"
        "    float uac_r = (in_n && P.has_uac != 0u) ? u_ac[voff + sgl] : 0.0f;\n"
        "    float xr = in_n ? x0_buf[voff + sgl] : 0.0f;\n"
        "    if (in_n && (!isfinite(udc_r) || !isfinite(uac_r) || !isfinite(xr))) init_err |= 1u;\n"
        "    for (uint d = sgl; d < P.n_nl; d += 32u) {\n"
        "        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "        float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]);\n"
        "        float4 p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "        if (!isfinite(p0.x)||!isfinite(p0.y)||!isfinite(p0.z)||!isfinite(p0.w)||\n"
        "            !isfinite(p1.x)||!isfinite(p1.y)||!isfinite(p1.z)||!isfinite(p1.w)) {\n"
        "            init_err |= 1u;\n"
        "        } else {\n"
        "            NlTopo t = nl_topo[toff + d];\n"
        "            int lim = int(n);\n"
        "            if (t.type > CKT_DEV_PNP || t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||\n"
        "                t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) init_err |= 2u;\n"
        "            else init_err |= check_device_params(t.type, p0, p1);\n"
        "        }\n"
        "    }\n"
        "    init_err = simd_or(init_err);\n"
        "    if (init_err != 0u) { if (sgl == 0u) mark_err(st, init_err); return; }\n"
        "    float qr = 0.0f, qdr = 0.0f;\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        float xj = simd_broadcast(xr, j);\n"
        "        if (in_n) qr = fma(tg_c[sgid][sgl][j], xj, qr);\n"
        "    }\n"
        "    if (P.integ == 0u) {\n"
        "        float s0 = (P.has_uac != 0u) ? precise::sin(P.phi_src) : 0.0f;\n"
        "        float f0r = in_n ? (-(udc_r + uac_r * s0)) : 0.0f;\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            float xj = simd_broadcast(xr, j);\n"
        "            if (in_n) f0r = fma(tg_a[sgid][sgl][j], xj, f0r);\n"
        "        }\n"
        "        uint de0 = 0u;\n"
        "        for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "            uint d = d0 + sgl;\n"
        "            bool has_d = (d < P.n_nl);\n"
        "            NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "            float vn0 = simd_shuffle(xr, uint(max(td.n0, 0)));\n"
        "            float vn1 = simd_shuffle(xr, uint(max(td.n1, 0)));\n"
        "            float vn2 = simd_shuffle(xr, uint(max(td.n2, 0)));\n"
        "            float vn3 = simd_shuffle(xr, uint(max(td.n3, 0)));\n"
        "            float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "            if (has_d) {\n"
        "                float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                    ? float4(((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                    : float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                             (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                de0 |= eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "            }\n"
        "            uint cnt = min(32u, P.n_nl - d0);\n"
        "            for (uint l = 0u; l < cnt; l++) {\n"
        "                uint ty = simd_broadcast(td.type, l);\n"
        "                int n0 = simd_broadcast(td.n0, l), n1 = simd_broadcast(td.n1, l), n2 = simd_broadcast(td.n2, l);\n"
        "                float x0 = simd_broadcast(o0.x, l), x1 = simd_broadcast(o0.y, l), y2 = simd_broadcast(o1.z, l);\n"
        "                if (!in_n) continue;\n"
        "                int ir = int(sgl);\n"
        "                if (ty == CKT_DEV_DIODE) { if (ir == n0) f0r += x0; if (ir == n1) f0r -= x0; }\n"
        "                else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) { if (ir == n1) f0r += x0; if (ir == n2) f0r -= x0; }\n"
        "                else { if (ir == n0) f0r += x0; if (ir == n1) f0r += x1; if (ir == n2) f0r += y2; }\n"
        "            }\n"
        "        }\n"
        "        de0 = simd_or(de0);\n"
        "        qdr = (in_n && dyn_r) ? (-f0r) : 0.0f;\n"
        "        if (de0 != 0u || simd_any(in_n && (!isfinite(qr) || !isfinite(qdr)))) {\n"
        "            if (sgl == 0u) mark_err(st, (simd_any(in_n && (!isfinite(qr) || !isfinite(qdr))) || (de0 & 1u) != 0u) ? 1u : 2u);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "    if (in_24) {\n"
        "        for (uint j = 0u; j < 24u; j++) {\n"
        "            if (in_n && j < n) tg_a[sgid][sgl][j] = fma(alpha_c, tg_c[sgid][sgl][j], tg_a[sgid][sgl][j]);\n"
        "        }\n"
        "    }\n"
        "    uint c_err = 0u, all_conv = 1u, max_it = 0u, tot_it = 0u;\n"
        "    const uint n_stages = (P.integ == 0u) ? 2u : 1u;\n"
        "    for (uint step = 0u; step < P.n_steps && c_err == 0u; step++) {\n"
        "        float qg_r = 0.0f;\n"
        "        for (uint stg = 0u; stg < n_stages && c_err == 0u; stg++) {\n"
        "            float t_ev = (P.integ == 0u && stg == 0u) ? ((float(step) + CKT_TR_GAMMA) * h) : (float(step + 1u) * h);\n"
        "            float sv = (P.has_uac != 0u) ? precise::sin(P.omega_src * t_ev + P.phi_src) : 0.0f;\n"
        "            float ui = in_n ? (udc_r + uac_r * sv) : 0.0f;\n"
        "            float rhs_eff = 0.0f;\n"
        "            if (in_n) {\n"
        "                if (P.integ == 0u) rhs_eff = (stg == 0u) ? (ui + alpha_c * qr + qdr) : (ui + bg * qg_r - bn * qr);\n"
        "                else rhs_eff = ui + inv_h * qr;\n"
        "            }\n"
        "            uint nr_conv = 0u, nr_it = 0u;\n"
        "            bool step_ok = false;\n"
        "            const uint lim_nr = (P.n_nl == 0u) ? 1u : (P.max_nr + 1u);\n"
        "            for (uint it = 0u; it < lim_nr; it++) {\n"
        "                float c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0,c8=0,c9=0,c10=0,c11=0;\n"
        "                float c12=0,c13=0,c14=0,c15=0,c16=0,c17=0,c18=0,c19=0,c20=0,c21=0,c22=0,c23=0;\n"
        "                if (in_24) {\n"
        "                    c0=tg_a[sgid][sgl][0]; c1=tg_a[sgid][sgl][1]; c2=tg_a[sgid][sgl][2]; c3=tg_a[sgid][sgl][3];\n"
        "                    c4=tg_a[sgid][sgl][4]; c5=tg_a[sgid][sgl][5]; c6=tg_a[sgid][sgl][6]; c7=tg_a[sgid][sgl][7];\n"
        "                    c8=tg_a[sgid][sgl][8]; c9=tg_a[sgid][sgl][9]; c10=tg_a[sgid][sgl][10]; c11=tg_a[sgid][sgl][11];\n"
        "                    c12=tg_a[sgid][sgl][12]; c13=tg_a[sgid][sgl][13]; c14=tg_a[sgid][sgl][14]; c15=tg_a[sgid][sgl][15];\n"
        "                    c16=tg_a[sgid][sgl][16]; c17=tg_a[sgid][sgl][17]; c18=tg_a[sgid][sgl][18]; c19=tg_a[sgid][sgl][19];\n"
        "                    c20=tg_a[sgid][sgl][20]; c21=tg_a[sgid][sgl][21]; c22=tg_a[sgid][sgl][22]; c23=tg_a[sgid][sgl][23];\n"
        "                }\n"
        "                float fr = in_n ? (-rhs_eff) : 0.0f;\n"
        "                if (P.n_nl > 0u) {\n"
        "                    for (uint j = 0u; j < n; j++) {\n"
        "                        float xj = simd_broadcast(xr, j);\n"
        "                        if (in_n) fr = fma(tg_a[sgid][sgl][j], xj, fr);\n"
        "                    }\n"
        "                    uint de = 0u;\n"
        "                    for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "                        uint d = d0 + sgl;\n"
        "                        bool has_d = (d < P.n_nl);\n"
        "                        NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                        float vn0 = simd_shuffle(xr, uint(max(td.n0, 0)));\n"
        "                        float vn1 = simd_shuffle(xr, uint(max(td.n1, 0)));\n"
        "                        float vn2 = simd_shuffle(xr, uint(max(td.n2, 0)));\n"
        "                        float vn3 = simd_shuffle(xr, uint(max(td.n3, 0)));\n"
        "                        float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "                        if (has_d) {\n"
        "                            float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                                ? float4(((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                                : float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                                         (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                            device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                            de |= eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "                        }\n"
        "                        uint cnt = min(32u, P.n_nl - d0);\n"
        "                        for (uint l = 0u; l < cnt; l++) {\n"
        "                            uint ty = simd_broadcast(td.type, l);\n"
        "                            int n0 = simd_broadcast(td.n0, l), n1 = simd_broadcast(td.n1, l);\n"
        "                            int n2 = simd_broadcast(td.n2, l), n3 = simd_broadcast(td.n3, l);\n"
        "                            float x0 = simd_broadcast(o0.x, l), x1 = simd_broadcast(o0.y, l);\n"
        "                            float x2 = simd_broadcast(o0.z, l), x3 = simd_broadcast(o0.w, l);\n"
        "                            float y0 = simd_broadcast(o1.x, l), y1 = simd_broadcast(o1.y, l), y2 = simd_broadcast(o1.z, l);\n"
        "                            int ir = int(sgl);\n"
        "                            if (!in_n || (ir != n0 && ir != n1 && ir != n2)) continue;\n"
        "                            float df = 0.0f, w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;\n"
        "                            if (ty == CKT_DEV_DIODE) {\n"
        "                                if (ir == n0) { df += x0; w0 += x1; w1 -= x1; }\n"
        "                                if (ir == n1) { df -= x0; w1 += x1; w0 -= x1; }\n"
        "                            } else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) {\n"
        "                                float gs = -(x1 + x2 + x3);\n"
        "                                if (ir == n1) { df += x0; w0 += x1; w1 += x2; w2 += gs; w3 += x3; }\n"
        "                                if (ir == n2) { df -= x0; w0 -= x1; w1 -= x2; w2 -= gs; w3 -= x3; }\n"
        "                            } else {\n"
        "                                if (ir == n0) { df += x0; w0 += y0; w1 += x3; w2 -= (x3 + y0); }\n"
        "                                if (ir == n1) { df += x1; w0 -= y1; w1 += x2; w2 -= (x2 - y1); }\n"
        "                                if (ir == n2) { df += y2; w0 -= (y0 - y1); w1 -= (x3 + x2); w2 += (x3 + y0 + x2 - y1); }\n"
        "                            }\n"
        "                            fr += df;\n"
        "                            if (w0 != 0.0f && n0 >= 0) DC24_ADD(n0, w0);\n"
        "                            if (w1 != 0.0f && n1 >= 0) DC24_ADD(n1, w1);\n"
        "                            if (w2 != 0.0f && n2 >= 0) DC24_ADD(n2, w2);\n"
        "                            if (w3 != 0.0f && n3 >= 0) DC24_ADD(n3, w3);\n"
        "                        }\n"
        "                    }\n"
        "                    de = simd_or(de);\n"
        "                    if (de != 0u || simd_any(in_n && !isfinite(fr))) {\n"
        "                        c_err = (simd_any(in_n && !isfinite(fr)) || (de & 1u) != 0u) ? 1u : 2u;\n"
        "                        break;\n"
        "                    }\n"
        "                    float rinf = simd_max(in_n ? fabs(fr) : 0.0f);\n"
        "                    if (rinf == 0.0f || (it > 0u && step_ok && rinf <= P.itol)) { nr_conv = 1u; break; }\n"
        "                    if (it == P.max_nr) break;\n"
        "                }\n"
        "                bool active = true;\n"
        "                float rhs_r = in_n ? (-fr) : 0.0f;\n"
        "                bool row_used = !in_24, elim = false;\n"
        "                uint my_rank = 24u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "                float my_u = 0.0f, lrk = 0.0f;\n"
        "                DC24_P(0);  DC24_R1;  DC24_P(1);  DC24_R2;  DC24_P(2);  DC24_R3;  DC24_P(3);  DC24_R4;\n"
        "                DC24_P(4);  DC24_R5;  DC24_P(5);  DC24_R6;  DC24_P(6);  DC24_R7;  DC24_P(7);  DC24_R8;\n"
        "                DC24_P(8);  DC24_R9;  DC24_P(9);  DC24_R10; DC24_P(10); DC24_R11; DC24_P(11); DC24_R12;\n"
        "                DC24_P(12); DC24_R13; DC24_P(13); DC24_R14; DC24_P(14); DC24_R15; DC24_P(15); DC24_R16;\n"
        "                DC24_P(16); DC24_R17; DC24_P(17); DC24_R18; DC24_P(18); DC24_R19; DC24_P(19); DC24_R20;\n"
        "                DC24_P(20); DC24_R21; DC24_P(21); DC24_R22; DC24_P(22); DC24_R23; DC24_P(23);\n"
        "                lu_err = simd_or(lu_err);\n"
        "                if (lu_err != 0u) { c_err = ((lu_err & 1u) != 0u) ? 1u : 2u; break; }\n"
        "                bool solve_ok = true;\n"
        "                DC24_FWD(0);  DC24_FWD(1);  DC24_FWD(2);  DC24_FWD(3);  DC24_FWD(4);  DC24_FWD(5);  DC24_FWD(6);  DC24_FWD(7);\n"
        "                DC24_FWD(8);  DC24_FWD(9);  DC24_FWD(10); DC24_FWD(11); DC24_FWD(12); DC24_FWD(13); DC24_FWD(14); DC24_FWD(15);\n"
        "                DC24_FWD(16); DC24_FWD(17); DC24_FWD(18); DC24_FWD(19); DC24_FWD(20); DC24_FWD(21); DC24_FWD(22); DC24_FWD(23);\n"
        "                float dv_r = 0.0f;\n"
        "                DC24_BWD(23); DC24_BWD(22); DC24_BWD(21); DC24_BWD(20); DC24_BWD(19); DC24_BWD(18); DC24_BWD(17); DC24_BWD(16);\n"
        "                DC24_BWD(15); DC24_BWD(14); DC24_BWD(13); DC24_BWD(12); DC24_BWD(11); DC24_BWD(10); DC24_BWD(9);  DC24_BWD(8);\n"
        "                DC24_BWD(7);  DC24_BWD(6);  DC24_BWD(5);  DC24_BWD(4);  DC24_BWD(3);  DC24_BWD(2);  DC24_BWD(1);  DC24_BWD(0);\n"
        "                if (simd_any(in_n && !isfinite(dv_r))) { c_err = 1u; break; }\n"
        "                if (P.n_nl == 0u) {\n"
        "                    if (in_n) xr = dv_r;\n"
        "                    nr_it = 1u; nr_conv = 1u;\n"
        "                } else {\n"
        "                    float dvmx = simd_max(in_n ? fabs(dv_r) : 0.0f);\n"
        "                    float al = (dvmx > P.vstep_max && dvmx > 0.0f) ? (P.vstep_max / dvmx) : 1.0f;\n"
        "                    if (P.use_pnjlim != 0u) {\n"
        "                        float a_loc = al;\n"
        "                        for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "                            uint d = d0 + sgl;\n"
        "                            bool has_d = (d < P.n_nl);\n"
        "                            NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                            float va = simd_shuffle(xr, uint(max(td.n0, 0)));\n"
        "                            float vb = simd_shuffle(xr, uint(max(td.n1, 0)));\n"
        "                            float vc = simd_shuffle(xr, uint(max(td.n2, 0)));\n"
        "                            float da = simd_shuffle(dv_r, uint(max(td.n0, 0)));\n"
        "                            float db = simd_shuffle(dv_r, uint(max(td.n1, 0)));\n"
        "                            float dc = simd_shuffle(dv_r, uint(max(td.n2, 0)));\n"
        "                            if (has_d && td.type == CKT_DEV_DIODE) {\n"
        "                                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                                float isat = mp[0], nvt = mp[1];\n"
        "                                float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                                float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                                float vd0 = ((td.n0 >= 0) ? va : 0.0f) - ((td.n1 >= 0) ? vb : 0.0f);\n"
        "                                float dvd = ((td.n0 >= 0) ? da : 0.0f) - ((td.n1 >= 0) ? db : 0.0f);\n"
        "                                float vt = vd0 + a_loc * dvd;\n"
        "                                float vl = spice_pnjlim(vt, vd0, nvt, vcrit);\n"
        "                                if (fabs(dvd) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                    float ad = (vl - vd0) / dvd;\n"
        "                                    if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                                }\n"
        "                            } else if (has_d && (td.type == CKT_DEV_NPN || td.type == CKT_DEV_PNP)) {\n"
        "                                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                                float s = (td.type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "                                float isat = mp[0], nvt = mp[3];\n"
        "                                float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                                float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                                float vbe0 = s * (((td.n1 >= 0) ? vb : 0.0f) - ((td.n2 >= 0) ? vc : 0.0f));\n"
        "                                float dvbe = s * (((td.n1 >= 0) ? db : 0.0f) - ((td.n2 >= 0) ? dc : 0.0f));\n"
        "                                float vt = vbe0 + a_loc * dvbe;\n"
        "                                float vl = spice_pnjlim(vt, vbe0, nvt, vcrit);\n"
        "                                if (fabs(dvbe) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                    float ad = (vl - vbe0) / dvbe;\n"
        "                                    if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                        al = simd_min(a_loc);\n"
        "                    }\n"
        "                    float step_r = in_n ? (al * dv_r) : 0.0f;\n"
        "                    if (in_n) xr += step_r;\n"
        "                    if (simd_any(in_n && !isfinite(xr))) { c_err = 1u; break; }\n"
        "                    float sinf = simd_max(in_n ? fabs(step_r) : 0.0f);\n"
        "                    float xinf = simd_max(in_n ? fabs(xr) : 0.0f);\n"
        "                    step_ok = (sinf <= P.vtol * (1.0f + xinf));\n"
        "                    nr_it++;\n"
        "                }\n"
        "            }\n"
        "            tot_it += nr_it;\n"
        "            if (nr_it > max_it) max_it = nr_it;\n"
        "            if (nr_conv == 0u) all_conv = 0u;\n"
        "            if (c_err != 0u) break;\n"
        "            float qnew = 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) {\n"
        "                float xj = simd_broadcast(xr, j);\n"
        "                if (in_n) qnew = fma(tg_c[sgid][sgl][j], xj, qnew);\n"
        "            }\n"
        "            if (P.integ == 0u && stg == 0u) {\n"
        "                if (simd_any(in_n && !isfinite(qnew))) { c_err = 1u; break; }\n"
        "                qg_r = qnew;\n"
        "            } else {\n"
        "                float qd_new = (P.integ == 0u && in_n && dyn_r) ? (alpha_c * qnew - bg * qg_r + bn * qr) : 0.0f;\n"
        "                if (simd_any(in_n && (!isfinite(qnew) || !isfinite(qd_new)))) { c_err = 1u; break; }\n"
        "                qr = qnew; qdr = qd_new;\n"
        "            }\n"
        "        }\n"
        "        if (c_err == 0u && P.has_probe != 0u && sgl == P.probe_node) {\n"
        "            probe_out[ulong(c) * ulong(P.n_steps) + ulong(step)] = xr;\n"
        "        }\n"
        "    }\n"
        "    if (c_err != 0u) {\n"
        "        if (sgl == 0u) mark_err(st, c_err);\n"
        "    } else {\n"
        "        if (in_n) x_out[voff + sgl] = xr;\n"
        "        if (sgl == 0u) {\n"
        "            atomic_fetch_max_explicit(&st->iters, max_it, memory_order_relaxed);\n"
        "            if (all_conv != 0u) atomic_fetch_add_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&st->tot_nr, tot_it, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 25 <= N_mna <= 32: 2 circuits/TG (64 threads, 2 SGs), 16 KiB TG SRAM for A=G+aC and C, J in 32 regs.\n"
        "kernel void ckt_tr_sg32_f32(\n"
        "    device const float *g_lin [[buffer(0)]],\n"
        "    device const float *c_mat [[buffer(1)]],\n"
        "    device const float *u_dc [[buffer(2)]],\n"
        "    device const float *u_ac [[buffer(3)]],\n"
        "    device const NlTopo *nl_topo [[buffer(4)]],\n"
        "    device const float *nl_params [[buffer(5)]],\n"
        "    device const float *x0_buf [[buffer(6)]],\n"
        "    device float *x_out [[buffer(7)]],\n"
        "    device float *probe_out [[buffer(8)]],\n"
        "    device CktState *st [[buffer(9)]],\n"
        "    constant TrP &P [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float tg_a[2][32][32];\n"
        "    threadgroup float tg_c[2][32][32];\n"
        "    const uint local_c = tgid * nsg + sgid;\n"
        "    if (local_c >= P.count) return;\n"
        "    const uint c = P.c0 + local_c;\n"
        "    const uint n = P.n_mna;\n"
        "    const bool in_n = (sgl < n);\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n) + ulong(sgl) * ulong(n);\n"
        "    const ulong voff = ulong(c) * ulong(n);\n"
        "    const ulong toff = (P.shared_topo != 0u) ? 0ul : (ulong(c) * ulong(P.n_nl));\n"
        "    const ulong poff = ulong(c) * ulong(P.n_nl) * 8ul;\n"
        "    const float h = P.dt, inv_h = 1.0f / h;\n"
        "    const float alpha_c = (P.integ == 0u) ? (CKT_TR_ALPHA * inv_h) : inv_h;\n"
        "    const float bg = CKT_TR_BG * inv_h, bn = CKT_TR_BN * inv_h;\n"
        "    uint init_err = 0u;\n"
        "    bool dyn_r = false;\n"
        "    for (uint j = 0u; j < 32u; j++) {\n"
        "        float gv = (in_n && j < n) ? g_lin[goff + j] : ((sgl == j && !in_n) ? 1.0f : 0.0f);\n"
        "        float cv = (in_n && j < n) ? c_mat[goff + j] : 0.0f;\n"
        "        if (in_n && j < n && (!isfinite(gv) || !isfinite(cv))) init_err |= 1u;\n"
        "        if (in_n && j < n && cv != 0.0f) dyn_r = true;\n"
        "        tg_a[sgid][sgl][j] = gv;\n"
        "        tg_c[sgid][sgl][j] = cv;\n"
        "    }\n"
        "    float udc_r = in_n ? u_dc[voff + sgl] : 0.0f;\n"
        "    float uac_r = (in_n && P.has_uac != 0u) ? u_ac[voff + sgl] : 0.0f;\n"
        "    float xr = in_n ? x0_buf[voff + sgl] : 0.0f;\n"
        "    if (in_n && (!isfinite(udc_r) || !isfinite(uac_r) || !isfinite(xr))) init_err |= 1u;\n"
        "    for (uint d = sgl; d < P.n_nl; d += 32u) {\n"
        "        device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "        float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]);\n"
        "        float4 p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "        if (!isfinite(p0.x)||!isfinite(p0.y)||!isfinite(p0.z)||!isfinite(p0.w)||\n"
        "            !isfinite(p1.x)||!isfinite(p1.y)||!isfinite(p1.z)||!isfinite(p1.w)) {\n"
        "            init_err |= 1u;\n"
        "        } else {\n"
        "            NlTopo t = nl_topo[toff + d];\n"
        "            int lim = int(n);\n"
        "            if (t.type > CKT_DEV_PNP || t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||\n"
        "                t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) init_err |= 2u;\n"
        "            else init_err |= check_device_params(t.type, p0, p1);\n"
        "        }\n"
        "    }\n"
        "    init_err = simd_or(init_err);\n"
        "    if (init_err != 0u) { if (sgl == 0u) mark_err(st, init_err); return; }\n"
        "    float qr = 0.0f, qdr = 0.0f;\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        float xj = simd_broadcast(xr, j);\n"
        "        if (in_n) qr = fma(tg_c[sgid][sgl][j], xj, qr);\n"
        "    }\n"
        "    if (P.integ == 0u) {\n"
        "        float s0 = (P.has_uac != 0u) ? precise::sin(P.phi_src) : 0.0f;\n"
        "        float f0r = in_n ? (-(udc_r + uac_r * s0)) : 0.0f;\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            float xj = simd_broadcast(xr, j);\n"
        "            if (in_n) f0r = fma(tg_a[sgid][sgl][j], xj, f0r);\n"
        "        }\n"
        "        uint de0 = 0u;\n"
        "        for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "            uint d = d0 + sgl;\n"
        "            bool has_d = (d < P.n_nl);\n"
        "            NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "            float vn0 = simd_shuffle(xr, uint(max(td.n0, 0)));\n"
        "            float vn1 = simd_shuffle(xr, uint(max(td.n1, 0)));\n"
        "            float vn2 = simd_shuffle(xr, uint(max(td.n2, 0)));\n"
        "            float vn3 = simd_shuffle(xr, uint(max(td.n3, 0)));\n"
        "            float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "            if (has_d) {\n"
        "                float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                    ? float4(((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                    : float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                             (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                de0 |= eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "            }\n"
        "            uint cnt = min(32u, P.n_nl - d0);\n"
        "            for (uint l = 0u; l < cnt; l++) {\n"
        "                uint ty = simd_broadcast(td.type, l);\n"
        "                int n0 = simd_broadcast(td.n0, l), n1 = simd_broadcast(td.n1, l), n2 = simd_broadcast(td.n2, l);\n"
        "                float x0 = simd_broadcast(o0.x, l), x1 = simd_broadcast(o0.y, l), y2 = simd_broadcast(o1.z, l);\n"
        "                if (!in_n) continue;\n"
        "                int ir = int(sgl);\n"
        "                if (ty == CKT_DEV_DIODE) { if (ir == n0) f0r += x0; if (ir == n1) f0r -= x0; }\n"
        "                else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) { if (ir == n1) f0r += x0; if (ir == n2) f0r -= x0; }\n"
        "                else { if (ir == n0) f0r += x0; if (ir == n1) f0r += x1; if (ir == n2) f0r += y2; }\n"
        "            }\n"
        "        }\n"
        "        de0 = simd_or(de0);\n"
        "        qdr = (in_n && dyn_r) ? (-f0r) : 0.0f;\n"
        "        if (de0 != 0u || simd_any(in_n && (!isfinite(qr) || !isfinite(qdr)))) {\n"
        "            if (sgl == 0u) mark_err(st, (simd_any(in_n && (!isfinite(qr) || !isfinite(qdr))) || (de0 & 1u) != 0u) ? 1u : 2u);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "    for (uint j = 0u; j < 32u; j++) {\n"
        "        if (in_n && j < n) tg_a[sgid][sgl][j] = fma(alpha_c, tg_c[sgid][sgl][j], tg_a[sgid][sgl][j]);\n"
        "    }\n"
        "    uint c_err = 0u, all_conv = 1u, max_it = 0u, tot_it = 0u;\n"
        "    const uint n_stages = (P.integ == 0u) ? 2u : 1u;\n"
        "    for (uint step = 0u; step < P.n_steps && c_err == 0u; step++) {\n"
        "        float qg_r = 0.0f;\n"
        "        for (uint stg = 0u; stg < n_stages && c_err == 0u; stg++) {\n"
        "            float t_ev = (P.integ == 0u && stg == 0u) ? ((float(step) + CKT_TR_GAMMA) * h) : (float(step + 1u) * h);\n"
        "            float sv = (P.has_uac != 0u) ? precise::sin(P.omega_src * t_ev + P.phi_src) : 0.0f;\n"
        "            float ui = in_n ? (udc_r + uac_r * sv) : 0.0f;\n"
        "            float rhs_eff = 0.0f;\n"
        "            if (in_n) {\n"
        "                if (P.integ == 0u) rhs_eff = (stg == 0u) ? (ui + alpha_c * qr + qdr) : (ui + bg * qg_r - bn * qr);\n"
        "                else rhs_eff = ui + inv_h * qr;\n"
        "            }\n"
        "            uint nr_conv = 0u, nr_it = 0u;\n"
        "            bool step_ok = false;\n"
        "            const uint lim_nr = (P.n_nl == 0u) ? 1u : (P.max_nr + 1u);\n"
        "            for (uint it = 0u; it < lim_nr; it++) {\n"
        "                float c0=tg_a[sgid][sgl][0], c1=tg_a[sgid][sgl][1], c2=tg_a[sgid][sgl][2], c3=tg_a[sgid][sgl][3];\n"
        "                float c4=tg_a[sgid][sgl][4], c5=tg_a[sgid][sgl][5], c6=tg_a[sgid][sgl][6], c7=tg_a[sgid][sgl][7];\n"
        "                float c8=tg_a[sgid][sgl][8], c9=tg_a[sgid][sgl][9], c10=tg_a[sgid][sgl][10], c11=tg_a[sgid][sgl][11];\n"
        "                float c12=tg_a[sgid][sgl][12], c13=tg_a[sgid][sgl][13], c14=tg_a[sgid][sgl][14], c15=tg_a[sgid][sgl][15];\n"
        "                float c16=tg_a[sgid][sgl][16], c17=tg_a[sgid][sgl][17], c18=tg_a[sgid][sgl][18], c19=tg_a[sgid][sgl][19];\n"
        "                float c20=tg_a[sgid][sgl][20], c21=tg_a[sgid][sgl][21], c22=tg_a[sgid][sgl][22], c23=tg_a[sgid][sgl][23];\n"
        "                float c24=tg_a[sgid][sgl][24], c25=tg_a[sgid][sgl][25], c26=tg_a[sgid][sgl][26], c27=tg_a[sgid][sgl][27];\n"
        "                float c28=tg_a[sgid][sgl][28], c29=tg_a[sgid][sgl][29], c30=tg_a[sgid][sgl][30], c31=tg_a[sgid][sgl][31];\n"
        "                float fr = in_n ? (-rhs_eff) : 0.0f;\n"
        "                if (P.n_nl > 0u) {\n"
        "                    for (uint j = 0u; j < n; j++) {\n"
        "                        float xj = simd_broadcast(xr, j);\n"
        "                        if (in_n) fr = fma(tg_a[sgid][sgl][j], xj, fr);\n"
        "                    }\n"
        "                    uint de = 0u;\n"
        "                    for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "                        uint d = d0 + sgl;\n"
        "                        bool has_d = (d < P.n_nl);\n"
        "                        NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                        float vn0 = simd_shuffle(xr, uint(max(td.n0, 0)));\n"
        "                        float vn1 = simd_shuffle(xr, uint(max(td.n1, 0)));\n"
        "                        float vn2 = simd_shuffle(xr, uint(max(td.n2, 0)));\n"
        "                        float vn3 = simd_shuffle(xr, uint(max(td.n3, 0)));\n"
        "                        float4 o0 = float4(0.0f), o1 = float4(0.0f);\n"
        "                        if (has_d) {\n"
        "                            float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                                ? float4(((td.n0 >= 0) ? vn0 : 0.0f) - ((td.n1 >= 0) ? vn1 : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                                : float4((td.n0 >= 0) ? vn0 : 0.0f, (td.n1 >= 0) ? vn1 : 0.0f,\n"
        "                                         (td.n2 >= 0) ? vn2 : 0.0f, (td.n3 >= 0) ? vn3 : 0.0f);\n"
        "                            device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                            de |= eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "                        }\n"
        "                        uint cnt = min(32u, P.n_nl - d0);\n"
        "                        for (uint l = 0u; l < cnt; l++) {\n"
        "                            uint ty = simd_broadcast(td.type, l);\n"
        "                            int n0 = simd_broadcast(td.n0, l), n1 = simd_broadcast(td.n1, l);\n"
        "                            int n2 = simd_broadcast(td.n2, l), n3 = simd_broadcast(td.n3, l);\n"
        "                            float x0 = simd_broadcast(o0.x, l), x1 = simd_broadcast(o0.y, l);\n"
        "                            float x2 = simd_broadcast(o0.z, l), x3 = simd_broadcast(o0.w, l);\n"
        "                            float y0 = simd_broadcast(o1.x, l), y1 = simd_broadcast(o1.y, l), y2 = simd_broadcast(o1.z, l);\n"
        "                            int ir = int(sgl);\n"
        "                            if (!in_n || (ir != n0 && ir != n1 && ir != n2)) continue;\n"
        "                            float df = 0.0f, w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;\n"
        "                            if (ty == CKT_DEV_DIODE) {\n"
        "                                if (ir == n0) { df += x0; w0 += x1; w1 -= x1; }\n"
        "                                if (ir == n1) { df -= x0; w1 += x1; w0 -= x1; }\n"
        "                            } else if (ty == CKT_DEV_NMOS || ty == CKT_DEV_PMOS) {\n"
        "                                float gs = -(x1 + x2 + x3);\n"
        "                                if (ir == n1) { df += x0; w0 += x1; w1 += x2; w2 += gs; w3 += x3; }\n"
        "                                if (ir == n2) { df -= x0; w0 -= x1; w1 -= x2; w2 -= gs; w3 -= x3; }\n"
        "                            } else {\n"
        "                                if (ir == n0) { df += x0; w0 += y0; w1 += x3; w2 -= (x3 + y0); }\n"
        "                                if (ir == n1) { df += x1; w0 -= y1; w1 += x2; w2 -= (x2 - y1); }\n"
        "                                if (ir == n2) { df += y2; w0 -= (y0 - y1); w1 -= (x3 + x2); w2 += (x3 + y0 + x2 - y1); }\n"
        "                            }\n"
        "                            fr += df;\n"
        "                            if (w0 != 0.0f && n0 >= 0) DC32_ADD(n0, w0);\n"
        "                            if (w1 != 0.0f && n1 >= 0) DC32_ADD(n1, w1);\n"
        "                            if (w2 != 0.0f && n2 >= 0) DC32_ADD(n2, w2);\n"
        "                            if (w3 != 0.0f && n3 >= 0) DC32_ADD(n3, w3);\n"
        "                        }\n"
        "                    }\n"
        "                    de = simd_or(de);\n"
        "                    if (de != 0u || simd_any(in_n && !isfinite(fr))) {\n"
        "                        c_err = (simd_any(in_n && !isfinite(fr)) || (de & 1u) != 0u) ? 1u : 2u;\n"
        "                        break;\n"
        "                    }\n"
        "                    float rinf = simd_max(in_n ? fabs(fr) : 0.0f);\n"
        "                    if (rinf == 0.0f || (it > 0u && step_ok && rinf <= P.itol)) { nr_conv = 1u; break; }\n"
        "                    if (it == P.max_nr) break;\n"
        "                }\n"
        "                bool active = true;\n"
        "                float rhs_r = in_n ? (-fr) : 0.0f;\n"
        "                bool row_used = false, elim = false;\n"
        "                uint my_rank = 32u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "                float my_u = 0.0f, lrk = 0.0f;\n"
        "                DC32_P(0);  DC32_R1;  DC32_P(1);  DC32_R2;  DC32_P(2);  DC32_R3;  DC32_P(3);  DC32_R4;\n"
        "                DC32_P(4);  DC32_R5;  DC32_P(5);  DC32_R6;  DC32_P(6);  DC32_R7;  DC32_P(7);  DC32_R8;\n"
        "                DC32_P(8);  DC32_R9;  DC32_P(9);  DC32_R10; DC32_P(10); DC32_R11; DC32_P(11); DC32_R12;\n"
        "                DC32_P(12); DC32_R13; DC32_P(13); DC32_R14; DC32_P(14); DC32_R15; DC32_P(15); DC32_R16;\n"
        "                DC32_P(16); DC32_R17; DC32_P(17); DC32_R18; DC32_P(18); DC32_R19; DC32_P(19); DC32_R20;\n"
        "                DC32_P(20); DC32_R21; DC32_P(21); DC32_R22; DC32_P(22); DC32_R23; DC32_P(23); DC32_R24;\n"
        "                DC32_P(24); DC32_R25; DC32_P(25); DC32_R26; DC32_P(26); DC32_R27; DC32_P(27); DC32_R28;\n"
        "                DC32_P(28); DC32_R29; DC32_P(29); DC32_R30; DC32_P(30); DC32_R31; DC32_P(31);\n"
        "                lu_err = simd_or(lu_err);\n"
        "                if (lu_err != 0u) { c_err = ((lu_err & 1u) != 0u) ? 1u : 2u; break; }\n"
        "                bool solve_ok = true;\n"
        "                DC32_FWD(0);  DC32_FWD(1);  DC32_FWD(2);  DC32_FWD(3);  DC32_FWD(4);  DC32_FWD(5);  DC32_FWD(6);  DC32_FWD(7);\n"
        "                DC32_FWD(8);  DC32_FWD(9);  DC32_FWD(10); DC32_FWD(11); DC32_FWD(12); DC32_FWD(13); DC32_FWD(14); DC32_FWD(15);\n"
        "                DC32_FWD(16); DC32_FWD(17); DC32_FWD(18); DC32_FWD(19); DC32_FWD(20); DC32_FWD(21); DC32_FWD(22); DC32_FWD(23);\n"
        "                DC32_FWD(24); DC32_FWD(25); DC32_FWD(26); DC32_FWD(27); DC32_FWD(28); DC32_FWD(29); DC32_FWD(30); DC32_FWD(31);\n"
        "                float dv_r = 0.0f;\n"
        "                DC32_BWD(31); DC32_BWD(30); DC32_BWD(29); DC32_BWD(28); DC32_BWD(27); DC32_BWD(26); DC32_BWD(25); DC32_BWD(24);\n"
        "                DC32_BWD(23); DC32_BWD(22); DC32_BWD(21); DC32_BWD(20); DC32_BWD(19); DC32_BWD(18); DC32_BWD(17); DC32_BWD(16);\n"
        "                DC32_BWD(15); DC32_BWD(14); DC32_BWD(13); DC32_BWD(12); DC32_BWD(11); DC32_BWD(10); DC32_BWD(9);  DC32_BWD(8);\n"
        "                DC32_BWD(7);  DC32_BWD(6);  DC32_BWD(5);  DC32_BWD(4);  DC32_BWD(3);  DC32_BWD(2);  DC32_BWD(1);  DC32_BWD(0);\n"
        "                if (simd_any(in_n && !isfinite(dv_r))) { c_err = 1u; break; }\n"
        "                if (P.n_nl == 0u) {\n"
        "                    if (in_n) xr = dv_r;\n"
        "                    nr_it = 1u; nr_conv = 1u;\n"
        "                } else {\n"
        "                    float dvmx = simd_max(in_n ? fabs(dv_r) : 0.0f);\n"
        "                    float al = (dvmx > P.vstep_max && dvmx > 0.0f) ? (P.vstep_max / dvmx) : 1.0f;\n"
        "                    if (P.use_pnjlim != 0u) {\n"
        "                        float a_loc = al;\n"
        "                        for (uint d0 = 0u; d0 < P.n_nl; d0 += 32u) {\n"
        "                            uint d = d0 + sgl;\n"
        "                            bool has_d = (d < P.n_nl);\n"
        "                            NlTopo td = has_d ? nl_topo[toff + d] : NlTopo{0u, -1, -1, -1, -1};\n"
        "                            float va = simd_shuffle(xr, uint(max(td.n0, 0)));\n"
        "                            float vb = simd_shuffle(xr, uint(max(td.n1, 0)));\n"
        "                            float vc = simd_shuffle(xr, uint(max(td.n2, 0)));\n"
        "                            float da = simd_shuffle(dv_r, uint(max(td.n0, 0)));\n"
        "                            float db = simd_shuffle(dv_r, uint(max(td.n1, 0)));\n"
        "                            float dc = simd_shuffle(dv_r, uint(max(td.n2, 0)));\n"
        "                            if (has_d && td.type == CKT_DEV_DIODE) {\n"
        "                                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                                float isat = mp[0], nvt = mp[1];\n"
        "                                float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                                float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                                float vd0 = ((td.n0 >= 0) ? va : 0.0f) - ((td.n1 >= 0) ? vb : 0.0f);\n"
        "                                float dvd = ((td.n0 >= 0) ? da : 0.0f) - ((td.n1 >= 0) ? db : 0.0f);\n"
        "                                float vt = vd0 + a_loc * dvd;\n"
        "                                float vl = spice_pnjlim(vt, vd0, nvt, vcrit);\n"
        "                                if (fabs(dvd) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                    float ad = (vl - vd0) / dvd;\n"
        "                                    if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                                }\n"
        "                            } else if (has_d && (td.type == CKT_DEV_NPN || td.type == CKT_DEV_PNP)) {\n"
        "                                device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                                float s = (td.type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "                                float isat = mp[0], nvt = mp[3];\n"
        "                                float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                                float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                                float vbe0 = s * (((td.n1 >= 0) ? vb : 0.0f) - ((td.n2 >= 0) ? vc : 0.0f));\n"
        "                                float dvbe = s * (((td.n1 >= 0) ? db : 0.0f) - ((td.n2 >= 0) ? dc : 0.0f));\n"
        "                                float vt = vbe0 + a_loc * dvbe;\n"
        "                                float vl = spice_pnjlim(vt, vbe0, nvt, vcrit);\n"
        "                                if (fabs(dvbe) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                    float ad = (vl - vbe0) / dvbe;\n"
        "                                    if (ad > 0.01f && ad < a_loc) a_loc = ad;\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                        al = simd_min(a_loc);\n"
        "                    }\n"
        "                    float step_r = in_n ? (al * dv_r) : 0.0f;\n"
        "                    if (in_n) xr += step_r;\n"
        "                    if (simd_any(in_n && !isfinite(xr))) { c_err = 1u; break; }\n"
        "                    float sinf = simd_max(in_n ? fabs(step_r) : 0.0f);\n"
        "                    float xinf = simd_max(in_n ? fabs(xr) : 0.0f);\n"
        "                    step_ok = (sinf <= P.vtol * (1.0f + xinf));\n"
        "                    nr_it++;\n"
        "                }\n"
        "            }\n"
        "            tot_it += nr_it;\n"
        "            if (nr_it > max_it) max_it = nr_it;\n"
        "            if (nr_conv == 0u) all_conv = 0u;\n"
        "            if (c_err != 0u) break;\n"
        "            float qnew = 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) {\n"
        "                float xj = simd_broadcast(xr, j);\n"
        "                if (in_n) qnew = fma(tg_c[sgid][sgl][j], xj, qnew);\n"
        "            }\n"
        "            if (P.integ == 0u && stg == 0u) {\n"
        "                if (simd_any(in_n && !isfinite(qnew))) { c_err = 1u; break; }\n"
        "                qg_r = qnew;\n"
        "            } else {\n"
        "                float qd_new = (P.integ == 0u && in_n && dyn_r) ? (alpha_c * qnew - bg * qg_r + bn * qr) : 0.0f;\n"
        "                if (simd_any(in_n && (!isfinite(qnew) || !isfinite(qd_new)))) { c_err = 1u; break; }\n"
        "                qr = qnew; qdr = qd_new;\n"
        "            }\n"
        "        }\n"
        "        if (c_err == 0u && P.has_probe != 0u && sgl == P.probe_node) {\n"
        "            probe_out[ulong(c) * ulong(P.n_steps) + ulong(step)] = xr;\n"
        "        }\n"
        "    }\n"
        "    if (c_err != 0u) {\n"
        "        if (sgl == 0u) mark_err(st, c_err);\n"
        "    } else {\n"
        "        if (in_n) x_out[voff + sgl] = xr;\n"
        "        if (sgl == 0u) {\n"
        "            atomic_fetch_max_explicit(&st->iters, max_it, memory_order_relaxed);\n"
        "            if (all_conv != 0u) atomic_fetch_add_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&st->tot_nr, tot_it, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 33 <= N_mna <= 48: 1 circuit per 64-thread TG using TG SRAM.\n"
        "kernel void ckt_tr_tg48_f32(\n"
        "    device const float *g_lin [[buffer(0)]],\n"
        "    device const float *c_mat [[buffer(1)]],\n"
        "    device const float *u_dc [[buffer(2)]],\n"
        "    device const float *u_ac [[buffer(3)]],\n"
        "    device const NlTopo *nl_topo [[buffer(4)]],\n"
        "    device const float *nl_params [[buffer(5)]],\n"
        "    device const float *x0_buf [[buffer(6)]],\n"
        "    device float *x_out [[buffer(7)]],\n"
        "    device float *probe_out [[buffer(8)]],\n"
        "    device CktState *st [[buffer(9)]],\n"
        "    constant TrP &P [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float J[48][49];\n"
        "    threadgroup float x[48], q[48], qg[48], qd[48], rhs_e[48], f[48], rhs[48], dv[48];\n"
        "    threadgroup uchar dyn[48];\n"
        "    threadgroup float4 dev_o0[64], dev_o1[64];\n"
        "    threadgroup atomic_uint sh_err;\n"
        "    threadgroup uint sh_piv, sh_conv, sh_all_conv, sh_max_it, sh_tot_it, sh_step_ok;\n"
        "    threadgroup float sh_alpha;\n"
        "    if (tgid >= P.count) return;\n"
        "    const uint c = P.c0 + tgid;\n"
        "    const uint n = P.n_mna;\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n);\n"
        "    const ulong voff = ulong(c) * ulong(n);\n"
        "    const ulong toff = (P.shared_topo != 0u) ? 0ul : (ulong(c) * ulong(P.n_nl));\n"
        "    const ulong poff = ulong(c) * ulong(P.n_nl) * 8ul;\n"
        "    const float h = P.dt, inv_h = 1.0f / h;\n"
        "    const float alpha_c = (P.integ == 0u) ? (CKT_TR_ALPHA * inv_h) : inv_h;\n"
        "    const float bg = CKT_TR_BG * inv_h, bn = CKT_TR_BN * inv_h;\n"
        "    if (lid == 0u) {\n"
        "        atomic_store_explicit(&sh_err, 0u, memory_order_relaxed);\n"
        "        sh_all_conv = 1u; sh_max_it = 0u; sh_tot_it = 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint le = 0u;\n"
        "    for (uint k = lid; k < n * n; k += 64u) {\n"
        "        if (!isfinite(g_lin[goff + k]) || !isfinite(c_mat[goff + k])) le |= 1u;\n"
        "    }\n"
        "    if (lid < n) {\n"
        "        float xi = x0_buf[voff + lid], ud = u_dc[voff + lid];\n"
        "        float ua = (P.has_uac != 0u) ? u_ac[voff + lid] : 0.0f;\n"
        "        if (!isfinite(xi) || !isfinite(ud) || !isfinite(ua)) le |= 1u;\n"
        "        x[lid] = xi;\n"
        "        uchar dc = 0u;\n"
        "        for (uint j = 0u; j < n; j++) if (c_mat[goff + ulong(lid) * n + j] != 0.0f) { dc = 1u; break; }\n"
        "        dyn[lid] = dc;\n"
        "    }\n"
        "    if (lid < P.n_nl) {\n"
        "        device const float *mp = nl_params + poff + ulong(lid) * 8ul;\n"
        "        float4 p0 = float4(mp[0], mp[1], mp[2], mp[3]), p1 = float4(mp[4], mp[5], mp[6], mp[7]);\n"
        "        if (!isfinite(p0.x)||!isfinite(p0.y)||!isfinite(p0.z)||!isfinite(p0.w)||\n"
        "            !isfinite(p1.x)||!isfinite(p1.y)||!isfinite(p1.z)||!isfinite(p1.w)) le |= 1u;\n"
        "        else {\n"
        "            NlTopo t = nl_topo[toff + lid]; int lim = int(n);\n"
        "            if (t.type > CKT_DEV_PNP || t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||\n"
        "                t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) le |= 2u;\n"
        "            else le |= check_device_params(t.type, p0, p1);\n"
        "        }\n"
        "    }\n"
        "    le = simd_or(le);\n"
        "    if ((lid & 31u) == 0u) atomic_fetch_or_explicit(&sh_err, le, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ie = atomic_load_explicit(&sh_err, memory_order_relaxed);\n"
        "    if (ie != 0u) { if (lid == 0u) mark_err(st, ie); return; }\n"
        "    // Initial q = C * x0 and qd = -F(x0, 0).\n"
        "    if (lid < n) {\n"
        "        float sq = 0.0f, sf = -(u_dc[voff + lid] + ((P.has_uac != 0u) ? (u_ac[voff + lid] * precise::sin(P.phi_src)) : 0.0f));\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            sq = fma(c_mat[goff + ulong(lid) * n + j], x[j], sq);\n"
        "            sf = fma(g_lin[goff + ulong(lid) * n + j], x[j], sf);\n"
        "        }\n"
        "        q[lid] = sq; f[lid] = sf;\n"
        "    }\n"
        "    if (P.integ == 0u && P.n_nl > 0u) {\n"
        "        uint de = 0u;\n"
        "        if (lid < P.n_nl) {\n"
        "            NlTopo td = nl_topo[toff + lid];\n"
        "            float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                ? float4(((td.n0 >= 0) ? x[td.n0] : 0.0f) - ((td.n1 >= 0) ? x[td.n1] : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                : float4((td.n0 >= 0) ? x[td.n0] : 0.0f, (td.n1 >= 0) ? x[td.n1] : 0.0f,\n"
        "                         (td.n2 >= 0) ? x[td.n2] : 0.0f, (td.n3 >= 0) ? x[td.n3] : 0.0f);\n"
        "            device const float *mp = nl_params + poff + ulong(lid) * 8ul;\n"
        "            float4 o0, o1;\n"
        "            de = eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "            dev_o0[lid] = o0; dev_o1[lid] = o1;\n"
        "        }\n"
        "        de = simd_or(de);\n"
        "        if ((lid & 31u) == 0u) atomic_fetch_or_explicit(&sh_err, de, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < n && atomic_load_explicit(&sh_err, memory_order_relaxed) == 0u) {\n"
        "            int ir = int(lid);\n"
        "            for (uint d = 0u; d < P.n_nl; d++) {\n"
        "                NlTopo td = nl_topo[toff + d];\n"
        "                if (td.type == CKT_DEV_DIODE) { if (ir == td.n0) f[lid] += dev_o0[d].x; if (ir == td.n1) f[lid] -= dev_o0[d].x; }\n"
        "                else if (td.type == CKT_DEV_NMOS || td.type == CKT_DEV_PMOS) { if (ir == td.n1) f[lid] += dev_o0[d].x; if (ir == td.n2) f[lid] -= dev_o0[d].x; }\n"
        "                else { if (ir == td.n0) f[lid] += dev_o0[d].x; if (ir == td.n1) f[lid] += dev_o0[d].y; if (ir == td.n2) f[lid] += dev_o1[d].z; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lid < n) {\n"
        "        qd[lid] = (P.integ == 0u && dyn[lid] != 0u) ? (-f[lid]) : 0.0f;\n"
        "        if (!isfinite(q[lid]) || !isfinite(qd[lid])) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) {\n"
        "        if (lid == 0u) mark_err(st, atomic_load_explicit(&sh_err, memory_order_relaxed));\n"
        "        return;\n"
        "    }\n"
        "    const uint n_stages = (P.integ == 0u) ? 2u : 1u;\n"
        "    for (uint step = 0u; step < P.n_steps; step++) {\n"
        "        for (uint stg = 0u; stg < n_stages; stg++) {\n"
        "            if (lid < n) {\n"
        "                float t_ev = (P.integ == 0u && stg == 0u) ? ((float(step) + CKT_TR_GAMMA) * h) : (float(step + 1u) * h);\n"
        "                float sv = (P.has_uac != 0u) ? precise::sin(P.omega_src * t_ev + P.phi_src) : 0.0f;\n"
        "                float ui = u_dc[voff + lid] + ((P.has_uac != 0u) ? (u_ac[voff + lid] * sv) : 0.0f);\n"
        "                rhs_e[lid] = (P.integ == 0u) ? ((stg == 0u) ? (ui + alpha_c * q[lid] + qd[lid]) : (ui + bg * qg[lid] - bn * q[lid]))\n"
        "                                             : (ui + inv_h * q[lid]);\n"
        "            }\n"
        "            if (lid == 0u) { sh_conv = 0u; sh_step_ok = 0u; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            const uint lim_nr = (P.n_nl == 0u) ? 1u : (P.max_nr + 1u);\n"
        "            uint nr_it = 0u;\n"
        "            for (uint it = 0u; it < lim_nr; it++) {\n"
        "                if (lid < n) {\n"
        "                    float s = -rhs_e[lid];\n"
        "                    for (uint j = 0u; j < n; j++) {\n"
        "                        float aij = fma(alpha_c, c_mat[goff + ulong(lid) * n + j], g_lin[goff + ulong(lid) * n + j]);\n"
        "                        J[lid][j] = aij;\n"
        "                        if (P.n_nl > 0u) s = fma(aij, x[j], s);\n"
        "                    }\n"
        "                    f[lid] = s;\n"
        "                }\n"
        "                if (P.n_nl > 0u) {\n"
        "                    uint de = 0u;\n"
        "                    if (lid < P.n_nl) {\n"
        "                        NlTopo td = nl_topo[toff + lid];\n"
        "                        float4 tv = (td.type == CKT_DEV_DIODE)\n"
        "                            ? float4(((td.n0 >= 0) ? x[td.n0] : 0.0f) - ((td.n1 >= 0) ? x[td.n1] : 0.0f), 0.0f, 0.0f, 0.0f)\n"
        "                            : float4((td.n0 >= 0) ? x[td.n0] : 0.0f, (td.n1 >= 0) ? x[td.n1] : 0.0f,\n"
        "                                     (td.n2 >= 0) ? x[td.n2] : 0.0f, (td.n3 >= 0) ? x[td.n3] : 0.0f);\n"
        "                        device const float *mp = nl_params + poff + ulong(lid) * 8ul;\n"
        "                        float4 o0, o1;\n"
        "                        de = eval_one_device(td.type, tv, float4(mp[0],mp[1],mp[2],mp[3]), float4(mp[4],mp[5],mp[6],mp[7]), 0u, o0, o1);\n"
        "                        dev_o0[lid] = o0; dev_o1[lid] = o1;\n"
        "                    }\n"
        "                    de = simd_or(de);\n"
        "                    if ((lid & 31u) == 0u) atomic_fetch_or_explicit(&sh_err, de, memory_order_relaxed);\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "                    if (lid < n) {\n"
        "                        int ir = int(lid);\n"
        "                        for (uint d = 0u; d < P.n_nl; d++) {\n"
        "                            NlTopo td = nl_topo[toff + d];\n"
        "                            float4 o0 = dev_o0[d], o1 = dev_o1[d];\n"
        "                            if (td.type == CKT_DEV_DIODE) {\n"
        "                                if (ir == td.n0) { f[lid] += o0.x; J[lid][td.n0] += o0.y; if (td.n1 >= 0) J[lid][td.n1] -= o0.y; }\n"
        "                                if (ir == td.n1) { f[lid] -= o0.x; J[lid][td.n1] += o0.y; if (td.n0 >= 0) J[lid][td.n0] -= o0.y; }\n"
        "                            } else if (td.type == CKT_DEV_NMOS || td.type == CKT_DEV_PMOS) {\n"
        "                                float gs = -(o0.y + o0.z + o0.w);\n"
        "                                if (ir == td.n1) { f[lid] += o0.x; if (td.n0 >= 0) J[lid][td.n0] += o0.y; J[lid][td.n1] += o0.z; if (td.n2 >= 0) J[lid][td.n2] += gs; if (td.n3 >= 0) J[lid][td.n3] += o0.w; }\n"
        "                                if (ir == td.n2) { f[lid] -= o0.x; if (td.n0 >= 0) J[lid][td.n0] -= o0.y; if (td.n1 >= 0) J[lid][td.n1] -= o0.z; J[lid][td.n2] -= gs; if (td.n3 >= 0) J[lid][td.n3] -= o0.w; }\n"
        "                            } else {\n"
        "                                if (ir == td.n0) { f[lid] += o0.x; J[lid][td.n0] += o1.x; if (td.n1 >= 0) J[lid][td.n1] += o0.w; if (td.n2 >= 0) J[lid][td.n2] -= (o0.w + o1.x); }\n"
        "                                if (ir == td.n1) { f[lid] += o0.y; if (td.n0 >= 0) J[lid][td.n0] -= o1.y; J[lid][td.n1] += o0.z; if (td.n2 >= 0) J[lid][td.n2] -= (o0.z - o1.y); }\n"
        "                                if (ir == td.n2) { f[lid] += o1.z; if (td.n0 >= 0) J[lid][td.n0] -= (o1.x - o1.y); if (td.n1 >= 0) J[lid][td.n1] -= (o0.w + o0.z); J[lid][td.n2] += (o0.w + o1.x + o0.z - o1.y); }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (lid < n) rhs[lid] = -f[lid];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid == 0u && P.n_nl > 0u) {\n"
        "                    float rmx = 0.0f; uint fe = 0u;\n"
        "                    for (uint i = 0u; i < n; i++) { if (!isfinite(f[i])) { fe |= 1u; break; } rmx = max(rmx, fabs(f[i])); }\n"
        "                    if (fe != 0u) atomic_fetch_or_explicit(&sh_err, fe, memory_order_relaxed);\n"
        "                    if (fe == 0u && (rmx == 0.0f || (it > 0u && sh_step_ok != 0u && rmx <= P.itol))) sh_conv = 1u;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u || sh_conv != 0u || (P.n_nl > 0u && it == P.max_nr)) break;\n"
        "                for (uint k = 0u; k < n; k++) {\n"
        "                    if (lid == 0u) {\n"
        "                        uint pv = k; float mx = -1.0f; uint pe = 0u;\n"
        "                        for (uint i = k; i < n; i++) { float a = J[i][k]; if (!isfinite(a)) { pe |= 1u; break; } if (fabs(a) > mx) { mx = fabs(a); pv = i; } }\n"
        "                        if (pe == 0u && !(mx > CKT_MIN_PIVOT)) pe |= 2u;\n"
        "                        if (pe != 0u) atomic_fetch_or_explicit(&sh_err, pe, memory_order_relaxed);\n"
        "                        sh_piv = pv;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "                    uint pv = sh_piv;\n"
        "                    if (pv != k) {\n"
        "                        if (lid < n) { float t = J[k][lid]; J[k][lid] = J[pv][lid]; J[pv][lid] = t; }\n"
        "                        if (lid == 0u) { float tb = rhs[k]; rhs[k] = rhs[pv]; rhs[pv] = tb; }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                    float diag = J[k][k];\n"
        "                    if (lid > k && lid < n) {\n"
        "                        float m = J[lid][k] / diag;\n"
        "                        if (!isfinite(m)) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "                        for (uint j = k + 1u; j < n; j++) J[lid][j] = fma(-m, J[k][j], J[lid][j]);\n"
        "                        rhs[lid] = fma(-m, rhs[k], rhs[lid]);\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "                }\n"
        "                if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "                if (lid == 0u) {\n"
        "                    float dvmx = 0.0f; uint be = 0u;\n"
        "                    for (int i = int(n) - 1; i >= 0; i--) {\n"
        "                        float s = rhs[i];\n"
        "                        for (uint j = uint(i) + 1u; j < n; j++) s = fma(-J[i][j], dv[j], s);\n"
        "                        float xi = s / J[i][i];\n"
        "                        if (!isfinite(xi)) { be |= 1u; break; }\n"
        "                        dv[i] = xi; dvmx = max(dvmx, fabs(xi));\n"
        "                    }\n"
        "                    if (be != 0u) atomic_fetch_or_explicit(&sh_err, be, memory_order_relaxed);\n"
        "                    float a = (dvmx > P.vstep_max && dvmx > 0.0f) ? (P.vstep_max / dvmx) : 1.0f;\n"
        "                    if (be == 0u && P.use_pnjlim != 0u && P.n_nl > 0u) {\n"
        "                        for (uint d = 0u; d < P.n_nl; d++) {\n"
        "                            NlTopo td = nl_topo[toff + d];\n"
        "                            device const float *mp = nl_params + poff + ulong(d) * 8ul;\n"
        "                            if (td.type == CKT_DEV_DIODE) {\n"
        "                                float isat = mp[0], nvt = mp[1];\n"
        "                                float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                                float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                                float vd0 = ((td.n0 >= 0) ? x[td.n0] : 0.0f) - ((td.n1 >= 0) ? x[td.n1] : 0.0f);\n"
        "                                float dvd = ((td.n0 >= 0) ? dv[td.n0] : 0.0f) - ((td.n1 >= 0) ? dv[td.n1] : 0.0f);\n"
        "                                float vt = vd0 + a * dvd, vl = spice_pnjlim(vt, vd0, nvt, vcrit);\n"
        "                                if (fabs(dvd) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                    float ad = (vl - vd0) / dvd;\n"
        "                                    if (ad > 0.01f && ad < a) a = ad;\n"
        "                                }\n"
        "                            } else if (td.type == CKT_DEV_NPN || td.type == CKT_DEV_PNP) {\n"
        "                                float s = (td.type == CKT_DEV_NPN) ? 1.0f : -1.0f;\n"
        "                                float isat = mp[0], nvt = mp[3];\n"
        "                                float arg = nvt / (CKT_SQRT2 * isat);\n"
        "                                float vcrit = nvt * precise::log(arg > 1.0f ? arg : 1.0f);\n"
        "                                float vbe0 = s * (((td.n1 >= 0) ? x[td.n1] : 0.0f) - ((td.n2 >= 0) ? x[td.n2] : 0.0f));\n"
        "                                float dvbe = s * (((td.n1 >= 0) ? dv[td.n1] : 0.0f) - ((td.n2 >= 0) ? dv[td.n2] : 0.0f));\n"
        "                                float vt = vbe0 + a * dvbe, vl = spice_pnjlim(vt, vbe0, nvt, vcrit);\n"
        "                                if (fabs(dvbe) > 1.0e-12f && fabs(vl - vt) > 1.0e-9f) {\n"
        "                                    float ad = (vl - vbe0) / dvbe;\n"
        "                                    if (ad > 0.01f && ad < a) a = ad;\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    sh_alpha = a;\n"
        "                    if (P.n_nl == 0u) sh_conv = 1u;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "                if (lid < n) {\n"
        "                    if (P.n_nl == 0u) x[lid] = dv[lid];\n"
        "                    else x[lid] += sh_alpha * dv[lid];\n"
        "                    if (!isfinite(x[lid])) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "                }\n"
        "                nr_it++;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid == 0u && P.n_nl > 0u) {\n"
        "                    float sinf = 0.0f, xinf = 0.0f;\n"
        "                    for (uint i = 0u; i < n; i++) { sinf = max(sinf, fabs(sh_alpha * dv[i])); xinf = max(xinf, fabs(x[i])); }\n"
        "                    sh_step_ok = (sinf <= P.vtol * (1.0f + xinf)) ? 1u : 0u;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "            }\n"
        "            if (lid == 0u) {\n"
        "                sh_tot_it += nr_it;\n"
        "                if (nr_it > sh_max_it) sh_max_it = nr_it;\n"
        "                if (sh_conv == 0u) sh_all_conv = 0u;\n"
        "            }\n"
        "            if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "            if (lid < n) {\n"
        "                float qn = 0.0f;\n"
        "                for (uint j = 0u; j < n; j++) qn = fma(c_mat[goff + ulong(lid) * n + j], x[j], qn);\n"
        "                if (P.integ == 0u && stg == 0u) {\n"
        "                    if (!isfinite(qn)) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "                    qg[lid] = qn;\n"
        "                } else {\n"
        "                    float qdn = (P.integ == 0u && dyn[lid] != 0u) ? (alpha_c * qn - bg * qg[lid] + bn * q[lid]) : 0.0f;\n"
        "                    if (!isfinite(qn) || !isfinite(qdn)) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "                    q[lid] = qn; qd[lid] = qdn;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "        }\n"
        "        if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "        if (P.has_probe != 0u && lid == P.probe_node) {\n"
        "            probe_out[ulong(c) * ulong(P.n_steps) + ulong(step)] = x[lid];\n"
        "        }\n"
        "    }\n"
        "    uint fe = atomic_load_explicit(&sh_err, memory_order_relaxed);\n"
        "    if (fe != 0u) { if (lid == 0u) mark_err(st, fe); }\n"
        "    else {\n"
        "        if (lid < n) x_out[voff + lid] = x[lid];\n"
        "        if (lid == 0u) {\n"
        "            atomic_fetch_max_explicit(&st->iters, sh_max_it, memory_order_relaxed);\n"
        "            if (sh_all_conv != 0u) atomic_fetch_add_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&st->tot_nr, sh_tot_it, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// MSL Part 3B: Batched Complex AC MNA Sweep & 2D PDN Indirect-Dispatch PCG
// ---------------------------------------------------------------------------

static NSString *ckt_msl_part3b(void)
{
    return @
        "\n"
        "// Complex helper ops for AC MNA LU.\n"
        "static inline float2 cmul2(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 csub_mul(float2 c, float2 a, float2 b) {\n"
        "    return float2(fma(-a.x, b.x, fma(a.y, b.y, c.x)),\n"
        "                  fma(-a.x, b.y, fma(-a.y, b.x, c.y)));\n"
        "}\n"
        "#define AC16_E(I) do { \\\n"
        "    float2 _p = float2(simd_shuffle(c##I.x, base + pv), simd_shuffle(c##I.y, base + pv)); \\\n"
        "    if (elim) c##I = csub_mul(c##I, lrk, _p); \\\n"
        "} while (0)\n"
        "#define AC16_P(K) do { \\\n"
        "    float2 _rk = c##K; \\\n"
        "    bool _fin = isfinite(_rk.x) && isfinite(_rk.y); \\\n"
        "    uint _nf = sub16_ballot(active && !_fin, base); \\\n"
        "    float _cd = (active && !row_used && _fin) ? safe_hypot2(_rk.x, _rk.y) : -1.0f; \\\n"
        "    float _mx = sub16_max(_cd); \\\n"
        "    uint _mp = sub16_ballot(active && !row_used && _cd == _mx && _mx >= 0.0f, base); \\\n"
        "    pv = (_mp != 0u) ? ctz(_mp) : 0u; \\\n"
        "    if (r == K##u) piv_for_k = pv; \\\n"
        "    float2 _pv = float2(simd_shuffle(_rk.x, base + pv), simd_shuffle(_rk.y, base + pv)); \\\n"
        "    if (active && lu_err == 0u) { \\\n"
        "        if (_nf != 0u || !isfinite(_pv.x) || !isfinite(_pv.y)) lu_err = 1u; \\\n"
        "        else if (!(safe_hypot2(_pv.x, _pv.y) > CKT_MIN_PIVOT)) lu_err = 2u; \\\n"
        "    } \\\n"
        "    if (r == pv) { row_used = true; my_rank = K##u; my_diag = _pv; } \\\n"
        "    elim = (active && lu_err == 0u && !row_used); \\\n"
        "    lrk = elim ? cdiv_safe(_rk, _pv) : float2(0.0f); \\\n"
        "    if (elim && (!isfinite(lrk.x) || !isfinite(lrk.y))) lu_err = 1u; \\\n"
        "    if (elim) c##K = lrk; \\\n"
        "} while (0)\n"
        "#define AC16_R15 AC16_E(15)\n"
        "#define AC16_R14 AC16_E(14); AC16_R15\n"
        "#define AC16_R13 AC16_E(13); AC16_R14\n"
        "#define AC16_R12 AC16_E(12); AC16_R13\n"
        "#define AC16_R11 AC16_E(11); AC16_R12\n"
        "#define AC16_R10 AC16_E(10); AC16_R11\n"
        "#define AC16_R9  AC16_E(9);  AC16_R10\n"
        "#define AC16_R8  AC16_E(8);  AC16_R9\n"
        "#define AC16_R7  AC16_E(7);  AC16_R8\n"
        "#define AC16_R6  AC16_E(6);  AC16_R7\n"
        "#define AC16_R5  AC16_E(5);  AC16_R6\n"
        "#define AC16_R4  AC16_E(4);  AC16_R5\n"
        "#define AC16_R3  AC16_E(3);  AC16_R4\n"
        "#define AC16_R2  AC16_E(2);  AC16_R3\n"
        "#define AC16_R1  AC16_E(1);  AC16_R2\n"
        "#define AC16_FWD(K) do { \\\n"
        "    uint _pv = simd_shuffle(piv_for_k, base + K##u); \\\n"
        "    float2 _yp = float2(simd_shuffle(rhs_r.x, base + _pv), simd_shuffle(rhs_r.y, base + _pv)); \\\n"
        "    if (solve_ok && my_rank > K##u) rhs_r = csub_mul(rhs_r, c##K, _yp); \\\n"
        "} while (0)\n"
        "#define AC16_BWD(K) do { \\\n"
        "    uint _pv = simd_shuffle(piv_for_k, base + K##u); \\\n"
        "    float2 _yp = float2(simd_shuffle(rhs_r.x, base + _pv), simd_shuffle(rhs_r.y, base + _pv)); \\\n"
        "    float2 _dg = float2(simd_shuffle(my_diag.x, base + _pv), simd_shuffle(my_diag.y, base + _pv)); \\\n"
        "    float2 _xk = solve_ok ? cdiv_safe(_yp, _dg) : float2(0.0f); \\\n"
        "    if (r == K##u) x_r = _xk; \\\n"
        "    if (solve_ok && my_rank < K##u) rhs_r = csub_mul(rhs_r, c##K, _xk); \\\n"
        "} while (0)\n"
        "\n"
        "// Pillar 4 (N_mna <= 16): zero-TG-SRAM 16-thread register-resident complex LU.\n"
        "kernel void ckt_ac_sg16_f32(\n"
        "    device const float *g_mat [[buffer(0)]],\n"
        "    device const float *c_mat [[buffer(1)]],\n"
        "    device const float *i_rhs [[buffer(2)]],\n"
        "    device const float *freqs [[buffer(3)]],\n"
        "    device float *v_out [[buffer(4)]],\n"
        "    device float *bode_out [[buffer(5)]],\n"
        "    device CktState *st [[buffer(6)]],\n"
        "    constant AcP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    const uint base = sgl & 16u;\n"
        "    const uint r = sgl & 15u;\n"
        "    const ulong tot = ulong(P.n_ckt_slice) * ulong(P.n_freq_slice);\n"
        "    const ulong local_u = ulong((tgid * nsg + sgid) * 2u + (sgl >> 4u));\n"
        "    const bool valid_u = (local_u < tot);\n"
        "    const uint c = P.c0 + (valid_u ? uint(local_u / ulong(P.n_freq_slice)) : 0u);\n"
        "    const uint k = P.k0 + (valid_u ? uint(local_u % ulong(P.n_freq_slice)) : 0u);\n"
        "    const uint n = P.n_mna;\n"
        "    const bool in_n = valid_u && (r < n);\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n) + ulong(r) * ulong(n);\n"
        "    const ulong ioff = ulong(c) * ulong(n) * 2ul;\n"
        "    uint init_err = 0u;\n"
        "    float fhz = valid_u ? freqs[k] : 0.0f;\n"
        "    if (valid_u) {\n"
        "        if (!isfinite(fhz)) init_err |= 1u;\n"
        "        else if (fhz < 0.0f) init_err |= 2u;\n"
        "    }\n"
        "    float omega = (valid_u && isfinite(fhz) && fhz >= 0.0f) ? (CKT_TWO_PI * fhz) : 0.0f;\n"
        "    if (valid_u && isfinite(fhz) && !isfinite(omega)) init_err |= 1u;\n"
        "    float2 c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0,c8=0,c9=0,c10=0,c11=0,c12=0,c13=0,c14=0,c15=0;\n"
        "    #define AC16_LD(J) do { \\\n"
        "        if (in_n && J##u < n) { \\\n"
        "            float _g = g_mat[goff + J##u], _c = c_mat[goff + J##u]; \\\n"
        "            float _im = omega * _c; \\\n"
        "            if (!isfinite(_g) || !isfinite(_c) || !isfinite(_im)) init_err |= 1u; \\\n"
        "            c##J = float2(_g, _im); \\\n"
        "        } else if (valid_u && !in_n && r == J##u) { \\\n"
        "            c##J = float2(1.0f, 0.0f); \\\n"
        "        } \\\n"
        "    } while (0)\n"
        "    AC16_LD(0);  AC16_LD(1);  AC16_LD(2);  AC16_LD(3);\n"
        "    AC16_LD(4);  AC16_LD(5);  AC16_LD(6);  AC16_LD(7);\n"
        "    AC16_LD(8);  AC16_LD(9);  AC16_LD(10); AC16_LD(11);\n"
        "    AC16_LD(12); AC16_LD(13); AC16_LD(14); AC16_LD(15);\n"
        "    #undef AC16_LD\n"
        "    float2 rhs_r = in_n ? float2(i_rhs[ioff + 2ul * r], i_rhs[ioff + 2ul * r + 1ul]) : float2(0.0f);\n"
        "    if (in_n && (!isfinite(rhs_r.x) || !isfinite(rhs_r.y))) init_err |= 1u;\n"
        "    init_err = sub16_or(init_err);\n"
        "    bool active = valid_u && (init_err == 0u);\n"
        "    if (valid_u && init_err != 0u && r == 0u) mark_err(st, init_err);\n"
        "    bool row_used = false, elim = false;\n"
        "    uint my_rank = 16u, piv_for_k = 0u, lu_err = 0u, pv = 0u;\n"
        "    float2 my_diag = float2(1.0f, 0.0f), lrk = float2(0.0f);\n"
        "    AC16_P(0);  AC16_R1;  AC16_P(1);  AC16_R2;  AC16_P(2);  AC16_R3;  AC16_P(3);  AC16_R4;\n"
        "    AC16_P(4);  AC16_R5;  AC16_P(5);  AC16_R6;  AC16_P(6);  AC16_R7;  AC16_P(7);  AC16_R8;\n"
        "    AC16_P(8);  AC16_R9;  AC16_P(9);  AC16_R10; AC16_P(10); AC16_R11; AC16_P(11); AC16_R12;\n"
        "    AC16_P(12); AC16_R13; AC16_P(13); AC16_R14; AC16_P(14); AC16_R15; AC16_P(15);\n"
        "    lu_err = sub16_or(lu_err);\n"
        "    bool solve_ok = active && (lu_err == 0u);\n"
        "    AC16_FWD(0);  AC16_FWD(1);  AC16_FWD(2);  AC16_FWD(3);\n"
        "    AC16_FWD(4);  AC16_FWD(5);  AC16_FWD(6);  AC16_FWD(7);\n"
        "    AC16_FWD(8);  AC16_FWD(9);  AC16_FWD(10); AC16_FWD(11);\n"
        "    AC16_FWD(12); AC16_FWD(13); AC16_FWD(14); AC16_FWD(15);\n"
        "    float2 x_r = float2(0.0f);\n"
        "    AC16_BWD(15); AC16_BWD(14); AC16_BWD(13); AC16_BWD(12);\n"
        "    AC16_BWD(11); AC16_BWD(10); AC16_BWD(9);  AC16_BWD(8);\n"
        "    AC16_BWD(7);  AC16_BWD(6);  AC16_BWD(5);  AC16_BWD(4);\n"
        "    AC16_BWD(3);  AC16_BWD(2);  AC16_BWD(1);  AC16_BWD(0);\n"
        "    uint nf_x = sub16_ballot(solve_ok && in_n && (!isfinite(x_r.x) || !isfinite(x_r.y)), base);\n"
        "    if (active && (lu_err != 0u || nf_x != 0u)) {\n"
        "        if (r == 0u) mark_err(st, (nf_x != 0u || (lu_err & 1u) != 0u) ? 1u : 2u);\n"
        "        return;\n"
        "    }\n"
        "    if (solve_ok && in_n) {\n"
        "        ulong vo = ((ulong(c) * ulong(P.n_freq_tot) + ulong(k)) * ulong(n) + ulong(r)) * 2ul;\n"
        "        v_out[vo] = x_r.x;\n"
        "        v_out[vo + 1ul] = x_r.y;\n"
        "        if (P.has_bode != 0u && r == P.probe_node) {\n"
        "            float mag = safe_hypot2(x_r.x, x_r.y);\n"
        "            float db = 20.0f * precise::log10(mag > 1.0e-30f ? mag : 1.0e-30f);\n"
        "            float ph = precise::atan2(x_r.y, x_r.x);\n"
        "            if (!isfinite(db) || !isfinite(ph)) mark_err(st, 1u);\n"
        "            else {\n"
        "                ulong bo = (ulong(c) * ulong(P.n_freq_tot) + ulong(k)) * 2ul;\n"
        "                bode_out[bo] = db;\n"
        "                bode_out[bo + 1ul] = ph;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 4 (17 <= N_mna <= 32): 2 solves/TG (64 threads, 2 SGs), 16.9 KiB TG SRAM.\n"
        "kernel void ckt_ac_tg32_f32(\n"
        "    device const float *g_mat [[buffer(0)]],\n"
        "    device const float *c_mat [[buffer(1)]],\n"
        "    device const float *i_rhs [[buffer(2)]],\n"
        "    device const float *freqs [[buffer(3)]],\n"
        "    device float *v_out [[buffer(4)]],\n"
        "    device float *bode_out [[buffer(5)]],\n"
        "    device CktState *st [[buffer(6)]],\n"
        "    constant AcP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float2 A[2][32][33];\n"
        "    const ulong tot = ulong(P.n_ckt_slice) * ulong(P.n_freq_slice);\n"
        "    const ulong local_u = ulong(tgid * nsg + sgid);\n"
        "    if (local_u >= tot) return;\n"
        "    const uint c = P.c0 + uint(local_u / ulong(P.n_freq_slice));\n"
        "    const uint k = P.k0 + uint(local_u % ulong(P.n_freq_slice));\n"
        "    const uint n = P.n_mna;\n"
        "    const bool in_n = (sgl < n);\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n) + ulong(sgl) * ulong(n);\n"
        "    const ulong ioff = ulong(c) * ulong(n) * 2ul;\n"
        "    uint err = 0u;\n"
        "    float fhz = freqs[k];\n"
        "    if (!isfinite(fhz)) err |= 1u;\n"
        "    else if (fhz < 0.0f) err |= 2u;\n"
        "    float omega = (isfinite(fhz) && fhz >= 0.0f) ? (CKT_TWO_PI * fhz) : 0.0f;\n"
        "    if (isfinite(fhz) && !isfinite(omega)) err |= 1u;\n"
        "    if (in_n) {\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            float gv = g_mat[goff + j], cv = c_mat[goff + j];\n"
        "            float im = omega * cv;\n"
        "            if (!isfinite(gv) || !isfinite(cv) || !isfinite(im)) err |= 1u;\n"
        "            A[sgid][sgl][j] = float2(gv, im);\n"
        "        }\n"
        "        float2 bv = float2(i_rhs[ioff + 2ul * sgl], i_rhs[ioff + 2ul * sgl + 1ul]);\n"
        "        if (!isfinite(bv.x) || !isfinite(bv.y)) err |= 1u;\n"
        "        A[sgid][sgl][32] = bv;\n"
        "    }\n"
        "    err = simd_or(err);\n"
        "    if (err != 0u) { if (sgl == 0u) mark_err(st, err); return; }\n"
        "    // Simdgroup-synchronous partial-pivoted complex LU (zero TG barrier needed!).\n"
        "    for (uint kk = 0u; kk < n; kk++) {\n"
        "        float2 rk = (in_n && sgl >= kk) ? A[sgid][sgl][kk] : float2(0.0f);\n"
        "        bool fin = isfinite(rk.x) && isfinite(rk.y);\n"
        "        if (simd_any(in_n && sgl >= kk && !fin)) { if (sgl == 0u) mark_err(st, 1u); return; }\n"
        "        float cd = (in_n && sgl >= kk) ? safe_hypot2(rk.x, rk.y) : -1.0f;\n"
        "        float mx = simd_max(cd);\n"
        "        if (!(mx > CKT_MIN_PIVOT)) { if (sgl == 0u) mark_err(st, 2u); return; }\n"
        "        uint mp = uint(simd_vote::vote_t(simd_ballot(in_n && sgl >= kk && cd == mx)));\n"
        "        uint pv = ctz(mp);\n"
        "        if (pv != kk) {\n"
        "            if (sgl < n) { float2 t = A[sgid][kk][sgl]; A[sgid][kk][sgl] = A[sgid][pv][sgl]; A[sgid][pv][sgl] = t; }\n"
        "            if (sgl == 0u) { float2 tb = A[sgid][kk][32]; A[sgid][kk][32] = A[sgid][pv][32]; A[sgid][pv][32] = tb; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 diag = A[sgid][kk][kk];\n"
        "        if (in_n && sgl > kk) {\n"
        "            float2 m = cdiv_safe(A[sgid][sgl][kk], diag);\n"
        "            if (!isfinite(m.x) || !isfinite(m.y)) err |= 1u;\n"
        "            for (uint j = kk + 1u; j < n; j++) A[sgid][sgl][j] = csub_mul(A[sgid][sgl][j], m, A[sgid][kk][j]);\n"
        "            A[sgid][sgl][32] = csub_mul(A[sgid][sgl][32], m, A[sgid][kk][32]);\n"
        "        }\n"
        "        err = simd_or(err);\n"
        "        if (err != 0u) { if (sgl == 0u) mark_err(st, 1u); return; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Back substitution: thread i updates all rows < i in parallel.\n"
        "    float2 x_r = float2(0.0f);\n"
        "    for (int i = int(n) - 1; i >= 0; i--) {\n"
        "        uint ui = uint(i);\n"
        "        float2 xi = cdiv_safe(A[sgid][ui][32], A[sgid][ui][ui]);\n"
        "        if (!isfinite(xi.x) || !isfinite(xi.y)) { if (sgl == 0u) mark_err(st, 1u); return; }\n"
        "        if (sgl == ui) x_r = xi;\n"
        "        if (sgl < ui) A[sgid][sgl][32] = csub_mul(A[sgid][sgl][32], A[sgid][sgl][ui], xi);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (in_n) {\n"
        "        ulong vo = ((ulong(c) * ulong(P.n_freq_tot) + ulong(k)) * ulong(n) + ulong(sgl)) * 2ul;\n"
        "        v_out[vo] = x_r.x;\n"
        "        v_out[vo + 1ul] = x_r.y;\n"
        "        if (P.has_bode != 0u && sgl == P.probe_node) {\n"
        "            float mag = safe_hypot2(x_r.x, x_r.y);\n"
        "            float db = 20.0f * precise::log10(mag > 1.0e-30f ? mag : 1.0e-30f);\n"
        "            float ph = precise::atan2(x_r.y, x_r.x);\n"
        "            if (!isfinite(db) || !isfinite(ph)) mark_err(st, 1u);\n"
        "            else {\n"
        "                ulong bo = (ulong(c) * ulong(P.n_freq_tot) + ulong(k)) * 2ul;\n"
        "                bode_out[bo] = db;\n"
        "                bode_out[bo + 1ul] = ph;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 4 (33 <= N_mna <= 48): 1 solve/TG (64 threads), 18.8 KiB TG SRAM.\n"
        "kernel void ckt_ac_tg48_f32(\n"
        "    device const float *g_mat [[buffer(0)]],\n"
        "    device const float *c_mat [[buffer(1)]],\n"
        "    device const float *i_rhs [[buffer(2)]],\n"
        "    device const float *freqs [[buffer(3)]],\n"
        "    device float *v_out [[buffer(4)]],\n"
        "    device float *bode_out [[buffer(5)]],\n"
        "    device CktState *st [[buffer(6)]],\n"
        "    constant AcP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 A[48][49];\n"
        "    threadgroup atomic_uint sh_err;\n"
        "    threadgroup uint sh_piv;\n"
        "    threadgroup float2 sh_xi;\n"
        "    const ulong tot = ulong(P.n_ckt_slice) * ulong(P.n_freq_slice);\n"
        "    if (ulong(tgid) >= tot) return;\n"
        "    const uint c = P.c0 + uint(ulong(tgid) / ulong(P.n_freq_slice));\n"
        "    const uint k = P.k0 + uint(ulong(tgid) % ulong(P.n_freq_slice));\n"
        "    const uint n = P.n_mna;\n"
        "    const ulong goff = ulong(c) * ulong(n) * ulong(n);\n"
        "    const ulong ioff = ulong(c) * ulong(n) * 2ul;\n"
        "    if (lid == 0u) atomic_store_explicit(&sh_err, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint le = 0u;\n"
        "    float fhz = freqs[k];\n"
        "    if (!isfinite(fhz)) le |= 1u;\n"
        "    else if (fhz < 0.0f) le |= 2u;\n"
        "    float omega = (isfinite(fhz) && fhz >= 0.0f) ? (CKT_TWO_PI * fhz) : 0.0f;\n"
        "    if (isfinite(fhz) && !isfinite(omega)) le |= 1u;\n"
        "    if (lid < n) {\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            float gv = g_mat[goff + ulong(lid) * n + j], cv = c_mat[goff + ulong(lid) * n + j];\n"
        "            float im = omega * cv;\n"
        "            if (!isfinite(gv) || !isfinite(cv) || !isfinite(im)) le |= 1u;\n"
        "            A[lid][j] = float2(gv, im);\n"
        "        }\n"
        "        float2 bv = float2(i_rhs[ioff + 2ul * lid], i_rhs[ioff + 2ul * lid + 1ul]);\n"
        "        if (!isfinite(bv.x) || !isfinite(bv.y)) le |= 1u;\n"
        "        A[lid][48] = bv;\n"
        "    }\n"
        "    le = simd_or(le);\n"
        "    if ((lid & 31u) == 0u) atomic_fetch_or_explicit(&sh_err, le, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ce = atomic_load_explicit(&sh_err, memory_order_relaxed);\n"
        "    if (ce != 0u) { if (lid == 0u) mark_err(st, ce); return; }\n"
        "    for (uint kk = 0u; kk < n; kk++) {\n"
        "        if (lid == 0u) {\n"
        "            uint pv = kk; float mx = -1.0f; uint pe = 0u;\n"
        "            for (uint i = kk; i < n; i++) {\n"
        "                float2 v = A[i][kk];\n"
        "                if (!isfinite(v.x) || !isfinite(v.y)) { pe |= 1u; break; }\n"
        "                float m = safe_hypot2(v.x, v.y);\n"
        "                if (m > mx) { mx = m; pv = i; }\n"
        "            }\n"
        "            if (pe == 0u && !(mx > CKT_MIN_PIVOT)) pe |= 2u;\n"
        "            if (pe != 0u) atomic_fetch_or_explicit(&sh_err, pe, memory_order_relaxed);\n"
        "            sh_piv = pv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "        uint pv = sh_piv;\n"
        "        if (pv != kk) {\n"
        "            if (lid < n) { float2 t = A[kk][lid]; A[kk][lid] = A[pv][lid]; A[pv][lid] = t; }\n"
        "            if (lid == 0u) { float2 tb = A[kk][48]; A[kk][48] = A[pv][48]; A[pv][48] = tb; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float2 diag = A[kk][kk];\n"
        "        if (lid > kk && lid < n) {\n"
        "            float2 m = cdiv_safe(A[lid][kk], diag);\n"
        "            if (!isfinite(m.x) || !isfinite(m.y)) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "            for (uint j = kk + 1u; j < n; j++) A[lid][j] = csub_mul(A[lid][j], m, A[kk][j]);\n"
        "            A[lid][48] = csub_mul(A[lid][48], m, A[kk][48]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "    }\n"
        "    ce = atomic_load_explicit(&sh_err, memory_order_relaxed);\n"
        "    if (ce != 0u) { if (lid == 0u) mark_err(st, ce); return; }\n"
        "    float2 x_r = float2(0.0f);\n"
        "    for (int i = int(n) - 1; i >= 0; i--) {\n"
        "        uint ui = uint(i);\n"
        "        if (lid == 0u) {\n"
        "            float2 xi = cdiv_safe(A[ui][48], A[ui][ui]);\n"
        "            if (!isfinite(xi.x) || !isfinite(xi.y)) atomic_fetch_or_explicit(&sh_err, 1u, memory_order_relaxed);\n"
        "            sh_xi = xi;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&sh_err, memory_order_relaxed) != 0u) break;\n"
        "        float2 xi = sh_xi;\n"
        "        if (lid == ui) x_r = xi;\n"
        "        if (lid < ui) A[lid][48] = csub_mul(A[lid][48], A[lid][ui], xi);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    ce = atomic_load_explicit(&sh_err, memory_order_relaxed);\n"
        "    if (ce != 0u) { if (lid == 0u) mark_err(st, ce); return; }\n"
        "    if (lid < n) {\n"
        "        ulong vo = ((ulong(c) * ulong(P.n_freq_tot) + ulong(k)) * ulong(n) + ulong(lid)) * 2ul;\n"
        "        v_out[vo] = x_r.x;\n"
        "        v_out[vo + 1ul] = x_r.y;\n"
        "        if (P.has_bode != 0u && lid == P.probe_node) {\n"
        "            float mag = safe_hypot2(x_r.x, x_r.y);\n"
        "            float db = 20.0f * precise::log10(mag > 1.0e-30f ? mag : 1.0e-30f);\n"
        "            float ph = precise::atan2(x_r.y, x_r.x);\n"
        "            if (!isfinite(db) || !isfinite(ph)) mark_err(st, 1u);\n"
        "            else {\n"
        "                ulong bo = (ulong(c) * ulong(P.n_freq_tot) + ulong(k)) * 2ul;\n"
        "                bode_out[bo] = db;\n"
        "                bode_out[bo + 1ul] = ph;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ckt_ac_unwrap_f32(\n"
        "    device float *bode_out [[buffer(0)]],\n"
        "    device CktState *st [[buffer(1)]],\n"
        "    constant AcP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_ckt_slice) return;\n"
        "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
        "    uint c = P.c0 + gid;\n"
        "    float prev = bode_out[(ulong(c) * ulong(P.n_freq_tot) + ulong(P.k0)) * 2ul + 1ul];\n"
        "    float off = 0.0f;\n"
        "    for (uint k = 1u; k < P.n_freq_slice; k++) {\n"
        "        ulong idx = (ulong(c) * ulong(P.n_freq_tot) + ulong(P.k0 + k)) * 2ul + 1ul;\n"
        "        float ph = bode_out[idx];\n"
        "        float diff = ph - prev;\n"
        "        if (diff > CKT_PI) off -= CKT_TWO_PI;\n"
        "        else if (diff < -CKT_PI) off += CKT_TWO_PI;\n"
        "        prev = ph;\n"
        "        bode_out[idx] = ph + off;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 5: Single-CB Indirect-Dispatch 2D PDN RC-Grid PCG ----\n"
        "kernel void ckt_pdn_setup1(\n"
        "    device const float *gx [[buffer(0)]], device const float *gy [[buffer(1)]],\n"
        "    device const float *gtap [[buffer(2)]], device const float *vtap [[buffer(3)]],\n"
        "    device const float *iload [[buffer(4)]], device const float *cnode [[buffer(5)]],\n"
        "    device const float *vprev [[buffer(6)]], device const float *vprev2 [[buffer(7)]],\n"
        "    device float *d_raw [[buffer(8)]], device float *r_buf [[buffer(9)]],\n"
        "    device CktState *st [[buffer(10)]], constant PdnP &P [[buffer(11)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= P.nx || gid.y >= P.ny) return;\n"
        "    ulong i = ulong(gid.y) * ulong(P.nx) + ulong(gid.x);\n"
        "    float gxr = gx[i], gyd = gy[i], gt = gtap[i], vt = vtap[i], il = iload[i];\n"
        "    float cn = (P.is_tr != 0u) ? cnode[i] : 0.0f;\n"
        "    float vp = (P.is_tr != 0u) ? vprev[i] : 0.0f;\n"
        "    float vp2 = (P.is_bdf2 != 0u) ? vprev2[i] : 0.0f;\n"
        "    if (!isfinite(gxr) || !isfinite(gyd) || !isfinite(gt) || !isfinite(vt) || !isfinite(il) ||\n"
        "        !isfinite(cn) || !isfinite(vp) || !isfinite(vp2)) {\n"
        "        mark_err(st, 1u); return;\n"
        "    }\n"
        "    float gxl = (gid.x > 0u) ? gx[i - 1ul] : 0.0f;\n"
        "    float gyu = (gid.y > 0u) ? gy[i - ulong(P.nx)] : 0.0f;\n"
        "    if (!isfinite(gxl) || !isfinite(gyu)) { mark_err(st, 1u); return; }\n"
        "    if (gxr < 0.0f || gyd < 0.0f || gxl < 0.0f || gyu < 0.0f || gt < 0.0f || cn < 0.0f) {\n"
        "        mark_err(st, 2u); return;\n"
        "    }\n"
        "    float gxe = (gid.x + 1u < P.nx) ? gxr : 0.0f;\n"
        "    float gye = (gid.y + 1u < P.ny) ? gyd : 0.0f;\n"
        "    float d = gxl + gxe + gyu + gye + gt + P.alpha_c * cn;\n"
        "    float bi = gt * vt - il + ((P.is_tr != 0u) ? (cn * (P.b_c1 * vp + P.b_c2 * vp2)) : 0.0f);\n"
        "    if (!isfinite(d) || !isfinite(bi)) { mark_err(st, 1u); return; }\n"
        "    if (!(d > CKT_MIN_PIVOT)) { mark_err(st, 2u); return; }\n"
        "    d_raw[i] = d;\n"
        "    r_buf[i] = bi;\n"
        "    atomic_max_nonneg_f32(&st->g_scale_bits, d);\n"
        "    atomic_max_nonneg_f32(&st->b_scale_bits, fabs(bi));\n"
        "}\n"
        "\n"
        "kernel void ckt_pdn_setup2_ctrl(\n"
        "    device CktState *st [[buffer(0)]], device uint *args [[buffer(1)]],\n"
        "    constant PdnP &P [[buffer(2)]], uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    uint eb = atomic_load_explicit(&st->err, memory_order_relaxed);\n"
        "    float gs = as_type<float>(atomic_load_explicit(&st->g_scale_bits, memory_order_relaxed));\n"
        "    float bs = as_type<float>(atomic_load_explicit(&st->b_scale_bits, memory_order_relaxed));\n"
        "    if (eb == 0u && !(gs > CKT_MIN_PIVOT)) { mark_err(st, 2u); eb = 2u; }\n"
        "    st->g_scale = gs; st->b_scale = bs;\n"
        "    st->max_iters = P.max_iters; st->fixed = P.fixed; st->use_cheb = P.use_cheb; st->rtol = P.rtol;\n"
        "    bool run_pcg = (eb == 0u && bs > 0.0f);\n"
        "    st->b_nz = run_pcg ? 1u : 0u;\n"
        "    st->done = run_pcg ? 0u : 1u;\n"
        "    if (eb == 0u && bs == 0.0f) atomic_store_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "    args[0] = run_pcg ? P.gx_2d : 0u; args[1] = run_pcg ? P.gy_2d : 0u; args[2] = run_pcg ? 1u : 0u;\n"
        "    args[3] = run_pcg ? P.n_tgs_1d : 0u; args[4] = run_pcg ? 1u : 0u; args[5] = run_pcg ? 1u : 0u;\n"
        "    args[6] = run_pcg ? 1u : 0u; args[7] = run_pcg ? 1u : 0u; args[8] = run_pcg ? 1u : 0u;\n"
        "    bool run_fin = (eb == 0u);\n"
        "    args[9] = run_fin ? P.n_tgs_1d : 0u; args[10] = run_fin ? 1u : 0u; args[11] = run_fin ? 1u : 0u;\n"
        "}\n"
        "\n"
        "kernel void ckt_pdn_setup3(\n"
        "    device const float *gx [[buffer(0)]], device const float *gy [[buffer(1)]],\n"
        "    device const float *d_raw [[buffer(2)]], device float4 *grid4 [[buffer(3)]],\n"
        "    device float *x_buf [[buffer(4)]], device float *r_buf [[buffer(5)]],\n"
        "    device float *p_buf [[buffer(6)]], device float4 *part [[buffer(7)]],\n"
        "    device const CktState *st [[buffer(8)]], constant PdnP &P [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sm[8];\n"
        "    ulong n = ulong(P.ny) * ulong(P.nx);\n"
        "    float gs = st->g_scale, bs = st->b_scale;\n"
        "    float2 b2 = float2(0.0f), rz = float2(0.0f);\n"
        "    for (ulong i = ulong(tgid) * CKT_TG + lid; i < n; i += ulong(ng) * CKT_TG) {\n"
        "        uint x = uint(i % ulong(P.nx)), y = uint(i / ulong(P.nx));\n"
        "        float ds = d_raw[i] / gs;\n"
        "        float invd = 1.0f / ds;\n"
        "        float gxs = (x + 1u < P.nx) ? (gx[i] / gs) : 0.0f;\n"
        "        float gys = (y + 1u < P.ny) ? (gy[i] / gs) : 0.0f;\n"
        "        grid4[i] = float4(gxs, gys, ds, invd);\n"
        "        float ri = r_buf[i] / bs;\n"
        "        r_buf[i] = ri;\n"
        "        x_buf[i] = 0.0f;\n"
        "        float zi = invd * ri;\n"
        "        if (P.use_cheb == 0u) p_buf[i] = zi;\n"
        "        b2 = df_add_f(b2, ri * ri);\n"
        "        rz = df_add_f(rz, ri * zi);\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        b2 = df_add(b2, float2(simd_shuffle_down(b2.x, off), simd_shuffle_down(b2.y, off)));\n"
        "        rz = df_add(rz, float2(simd_shuffle_down(rz.x, off), simd_shuffle_down(rz.y, off)));\n"
        "    }\n"
        "    if ((lid & 31u) == 0u) sm[lid >> 5u] = float4(b2, rz);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 a = sm[0].xy, b = sm[0].zw;\n"
        "        for (uint s = 1u; s < 8u; s++) { a = df_add(a, sm[s].xy); b = df_add(b, sm[s].zw); }\n"
        "        part[tgid] = float4(a, b);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ckt_pdn_setup3_red(\n"
        "    device const float4 *part [[buffer(0)]], device CktState *st [[buffer(1)]],\n"
        "    device uint *args [[buffer(2)]], constant PdnP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    float2 b2 = float2(0.0f), rz = float2(0.0f);\n"
        "    for (uint t = 0u; t < P.n_tgs_1d; t++) {\n"
        "        float4 v = part[t]; b2 = df_add(b2, v.xy); rz = df_add(rz, v.zw);\n"
        "    }\n"
        "    if (!isfinite(b2.x + b2.y) || !isfinite(rz.x + rz.y)) {\n"
        "        mark_err(st, 1u);\n"
        "        for (uint j = 0u; j < 12u; j++) args[j] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    st->b2_hi = b2.x; st->b2_lo = b2.y;\n"
        "    st->r2_hi = b2.x; st->r2_lo = b2.y;\n"
        "    st->rz_hi = rz.x; st->rz_lo = rz.y;\n"
        "}\n"
        "\n"
        "// 16x16 TG-halo 5-point stencil SpMV fused with 48-bit TwoSum dot(p, q).\n"
        "kernel void ckt_pdn_spmv_pq(\n"
        "    device const float4 *grid4 [[buffer(0)]], device const float *p_buf [[buffer(1)]],\n"
        "    device float *q_buf [[buffer(2)]], device float2 *part_pq [[buffer(3)]],\n"
        "    constant PdnP &P [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sp[18][18];\n"
        "    threadgroup float sgx[16][17];\n"
        "    threadgroup float sgy[17][16];\n"
        "    threadgroup float2 sm[8];\n"
        "    uint x = tgid.x * 16u + lid2.x;\n"
        "    uint y = tgid.y * 16u + lid2.y;\n"
        "    bool in_g = (x < P.nx && y < P.ny);\n"
        "    ulong i = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    float4 g4 = in_g ? grid4[i] : float4(0.0f);\n"
        "    float pv = in_g ? p_buf[i] : 0.0f;\n"
        "    sp[lid2.y + 1u][lid2.x + 1u] = pv;\n"
        "    sgx[lid2.y][lid2.x + 1u] = g4.x;\n"
        "    sgy[lid2.y + 1u][lid2.x] = g4.y;\n"
        "    if (lid2.x == 0u) {\n"
        "        sp[lid2.y + 1u][0] = (in_g && x > 0u) ? p_buf[i - 1ul] : 0.0f;\n"
        "        sgx[lid2.y][0] = (in_g && x > 0u) ? grid4[i - 1ul].x : 0.0f;\n"
        "    }\n"
        "    if (lid2.x == 15u) {\n"
        "        sp[lid2.y + 1u][17] = (in_g && x + 1u < P.nx) ? p_buf[i + 1ul] : 0.0f;\n"
        "    }\n"
        "    if (lid2.y == 0u) {\n"
        "        sp[0][lid2.x + 1u] = (in_g && y > 0u) ? p_buf[i - ulong(P.nx)] : 0.0f;\n"
        "        sgy[0][lid2.x] = (in_g && y > 0u) ? grid4[i - ulong(P.nx)].y : 0.0f;\n"
        "    }\n"
        "    if (lid2.y == 15u) {\n"
        "        sp[17][lid2.x + 1u] = (in_g && y + 1u < P.ny) ? p_buf[i + ulong(P.nx)] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float pq_v = 0.0f;\n"
        "    if (in_g) {\n"
        "        float qv = g4.z * pv;\n"
        "        qv = fma(-sgx[lid2.y][lid2.x],      sp[lid2.y + 1u][lid2.x],      qv);\n"
        "        qv = fma(-g4.x,                     sp[lid2.y + 1u][lid2.x + 2u], qv);\n"
        "        qv = fma(-sgy[lid2.y][lid2.x],      sp[lid2.y][lid2.x + 1u],      qv);\n"
        "        qv = fma(-g4.y,                     sp[lid2.y + 2u][lid2.x + 1u], qv);\n"
        "        q_buf[i] = qv;\n"
        "        pq_v = pv * qv;\n"
        "    }\n"
        "    float2 acc = float2(pq_v, 0.0f);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        acc = df_add(acc, float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off)));\n"
        "    }\n"
        "    if ((lid & 31u) == 0u) sm[lid >> 5u] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 s = sm[0];\n"
        "        for (uint k = 1u; k < 8u; k++) s = df_add(s, sm[k]);\n"
        "        part_pq[tgid.y * P.gx_2d + tgid.x] = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ckt_pdn_ctrl_alpha(\n"
        "    device const float2 *part_pq [[buffer(0)]], device CktState *st [[buffer(1)]],\n"
        "    device uint *args [[buffer(2)]], constant PdnP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sm[8];\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_tgs_2d; i += CKT_TG) acc = df_add(acc, part_pq[i]);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        acc = df_add(acc, float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off)));\n"
        "    }\n"
        "    if ((lid & 31u) == 0u) sm[lid >> 5u] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid != 0u) return;\n"
        "    float2 pq2 = sm[0];\n"
        "    for (uint s = 1u; s < 8u; s++) pq2 = df_add(pq2, sm[s]);\n"
        "    float pq = pq2.x + pq2.y;\n"
        "    float rz = st->rz_hi + st->rz_lo;\n"
        "    if (!isfinite(pq) || !isfinite(rz)) {\n"
        "        mark_err(st, 1u); st->done = 1u;\n"
        "        for (uint j = 0u; j < 12u; j++) args[j] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    if (st->frozen != 0u) {\n"
        "        st->alpha = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    if (!(pq > 0.0f)) {\n"
        "        float b2 = st->b2_hi + st->b2_lo;\n"
        "        float r2 = st->r2_hi + st->r2_lo;\n"
        "        if (r2 <= st->rtol * st->rtol * b2) {\n"
        "            atomic_store_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "            st->frozen = 1u; st->alpha = 0.0f;\n"
        "            if (st->fixed == 0u) { st->done = 1u; for (uint j = 0u; j < 9u; j++) args[j] = 0u; }\n"
        "        } else {\n"
        "            mark_err(st, 2u); st->done = 1u;\n"
        "            for (uint j = 0u; j < 12u; j++) args[j] = 0u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float al = rz / pq;\n"
        "    if (!isfinite(al)) {\n"
        "        mark_err(st, 1u); st->done = 1u;\n"
        "        for (uint j = 0u; j < 12u; j++) args[j] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    st->alpha = al;\n"
        "}\n"
        "\n"
        "kernel void ckt_pdn_xr_rz(\n"
        "    device const float4 *grid4 [[buffer(0)]], device float *x_buf [[buffer(1)]],\n"
        "    device float *r_buf [[buffer(2)]], device const float *p_buf [[buffer(3)]],\n"
        "    device const float *q_buf [[buffer(4)]], device float4 *part [[buffer(5)]],\n"
        "    device const CktState *st [[buffer(6)]], constant PdnP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sm[8];\n"
        "    ulong n = ulong(P.ny) * ulong(P.nx);\n"
        "    float al = st->alpha;\n"
        "    float2 r2 = float2(0.0f), rz = float2(0.0f);\n"
        "    for (ulong i = ulong(tgid) * CKT_TG + lid; i < n; i += ulong(ng) * CKT_TG) {\n"
        "        float xi = fma(al, p_buf[i], x_buf[i]);\n"
        "        float ri = fma(-al, q_buf[i], r_buf[i]);\n"
        "        x_buf[i] = xi; r_buf[i] = ri;\n"
        "        r2 = df_add_f(r2, ri * ri);\n"
        "        if (P.use_cheb == 0u) rz = df_add_f(rz, ri * (grid4[i].w * ri));\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        r2 = df_add(r2, float2(simd_shuffle_down(r2.x, off), simd_shuffle_down(r2.y, off)));\n"
        "        rz = df_add(rz, float2(simd_shuffle_down(rz.x, off), simd_shuffle_down(rz.y, off)));\n"
        "    }\n"
        "    if ((lid & 31u) == 0u) sm[lid >> 5u] = float4(r2, rz);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 a = sm[0].xy, b = sm[0].zw;\n"
        "        for (uint s = 1u; s < 8u; s++) { a = df_add(a, sm[s].xy); b = df_add(b, sm[s].zw); }\n"
        "        part[tgid] = float4(a, b);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Chebyshev degree-3 polynomial preconditioner kernels.\n"
        "kernel void ckt_pdn_cheb1(\n"
        "    device const float4 *grid4 [[buffer(0)]], device const float *r_buf [[buffer(1)]],\n"
        "    device float *w1 [[buffer(2)]], constant PdnP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    ulong n = ulong(P.ny) * ulong(P.nx);\n"
        "    for (ulong i = ulong(tgid) * CKT_TG + lid; i < n; i += ulong(ng) * CKT_TG) {\n"
        "        w1[i] = CKT_CHEB_INV_C * grid4[i].w * r_buf[i];\n"
        "    }\n"
        "}\n"
        "kernel void ckt_pdn_cheb2(\n"
        "    device const float4 *grid4 [[buffer(0)]], device const float *r_buf [[buffer(1)]],\n"
        "    device const float *w1 [[buffer(2)]], device const float *q_buf [[buffer(3)]],\n"
        "    device float *w2 [[buffer(4)]], constant PdnP &P [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    ulong n = ulong(P.ny) * ulong(P.nx);\n"
        "    for (ulong i = ulong(tgid) * CKT_TG + lid; i < n; i += ulong(ng) * CKT_TG) {\n"
        "        w2[i] = CKT_CHEB_W2 * (w1[i] + CKT_CHEB_INV_C * grid4[i].w * (r_buf[i] - q_buf[i]));\n"
        "    }\n"
        "}\n"
        "kernel void ckt_pdn_cheb3(\n"
        "    device const float4 *grid4 [[buffer(0)]], device const float *r_buf [[buffer(1)]],\n"
        "    device const float *w1 [[buffer(2)]], device const float *w2 [[buffer(3)]],\n"
        "    device const float *q_buf [[buffer(4)]], device float *z_buf [[buffer(5)]],\n"
        "    device float *p_buf [[buffer(6)]], device float4 *part [[buffer(7)]],\n"
        "    constant PdnP &P [[buffer(8)]], constant uint &copy_p [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sm[8];\n"
        "    ulong n = ulong(P.ny) * ulong(P.nx);\n"
        "    float omw3 = 1.0f - CKT_CHEB_W3;\n"
        "    float2 rz = float2(0.0f);\n"
        "    for (ulong i = ulong(tgid) * CKT_TG + lid; i < n; i += ulong(ng) * CKT_TG) {\n"
        "        float ri = r_buf[i];\n"
        "        float zi = CKT_CHEB_W3 * (w2[i] + CKT_CHEB_INV_C * grid4[i].w * (ri - q_buf[i])) + omw3 * w1[i];\n"
        "        z_buf[i] = zi;\n"
        "        if (copy_p != 0u) p_buf[i] = zi;\n"
        "        rz = df_add_f(rz, ri * zi);\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        rz = df_add(rz, float2(simd_shuffle_down(rz.x, off), simd_shuffle_down(rz.y, off)));\n"
        "    }\n"
        "    if ((lid & 31u) == 0u) sm[lid >> 5u] = rz;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 a = sm[0];\n"
        "        for (uint s = 1u; s < 8u; s++) a = df_add(a, sm[s]);\n"
        "        float4 cur = part[tgid];\n"
        "        part[tgid] = float4(cur.xy, a);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ckt_pdn_ctrl_beta(\n"
        "    device const float4 *part [[buffer(0)]], device CktState *st [[buffer(1)]],\n"
        "    device uint *args [[buffer(2)]], constant PdnP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    float2 r2v = float2(0.0f), rzv = float2(0.0f);\n"
        "    for (uint t = 0u; t < P.n_tgs_1d; t++) {\n"
        "        float4 v = part[t]; r2v = df_add(r2v, v.xy); rzv = df_add(rzv, v.zw);\n"
        "    }\n"
        "    float r2 = r2v.x + r2v.y;\n"
        "    float rz_new = rzv.x + rzv.y;\n"
        "    if (!isfinite(r2) || !isfinite(rz_new)) {\n"
        "        mark_err(st, 1u); st->done = 1u;\n"
        "        for (uint j = 0u; j < 12u; j++) args[j] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    atomic_fetch_add_explicit(&st->iters, 1u, memory_order_relaxed);\n"
        "    if (st->frozen != 0u) {\n"
        "        st->beta = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    st->r2_hi = r2v.x; st->r2_lo = r2v.y;\n"
        "    float b2 = st->b2_hi + st->b2_lo;\n"
        "    if (r2 <= st->rtol * st->rtol * b2) {\n"
        "        atomic_store_explicit(&st->conv, 1u, memory_order_relaxed);\n"
        "        st->frozen = 1u; st->beta = 0.0f;\n"
        "        if (st->fixed == 0u) {\n"
        "            st->done = 1u;\n"
        "            for (uint j = 0u; j < 9u; j++) args[j] = 0u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float rz_old = st->rz_hi + st->rz_lo;\n"
        "    if (!(rz_new > 0.0f) || !(rz_old > 0.0f)) {\n"
        "        st->frozen = 1u; st->beta = 0.0f;\n"
        "        if (st->fixed == 0u) {\n"
        "            st->done = 1u;\n"
        "            for (uint j = 0u; j < 9u; j++) args[j] = 0u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float bt = rz_new / rz_old;\n"
        "    if (!isfinite(bt)) {\n"
        "        mark_err(st, 1u); st->done = 1u;\n"
        "        for (uint j = 0u; j < 12u; j++) args[j] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    st->beta = bt;\n"
        "    st->rz_hi = rzv.x; st->rz_lo = rzv.y;\n"
        "}\n"
        "\n"
        "kernel void ckt_pdn_updp(\n"
        "    device const float4 *grid4 [[buffer(0)]], device const float *r_buf [[buffer(1)]],\n"
        "    device const float *z_buf [[buffer(2)]], device float *p_buf [[buffer(3)]],\n"
        "    device const CktState *st [[buffer(4)]], constant PdnP &P [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->frozen != 0u) return;\n"
        "    ulong n = ulong(P.ny) * ulong(P.nx);\n"
        "    float bt = st->beta;\n"
        "    for (ulong i = ulong(tgid) * CKT_TG + lid; i < n; i += ulong(ng) * CKT_TG) {\n"
        "        float zi = (P.use_cheb != 0u) ? z_buf[i] : (grid4[i].w * r_buf[i]);\n"
        "        p_buf[i] = fma(bt, p_buf[i], zi);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ckt_pdn_final(\n"
        "    device const float *x_buf [[buffer(0)]], device float *v_out [[buffer(1)]],\n"
        "    device CktState *st [[buffer(2)]], constant PdnP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    ulong n = ulong(P.ny) * ulong(P.nx);\n"
        "    uint bnz = st->b_nz;\n"
        "    float bs = st->b_scale, gs = st->g_scale;\n"
        "    float ratio = bs / gs;\n"
        "    bool use_ratio = isfinite(ratio) && (ratio > 1.0e-35f);\n"
        "    bool nf = false;\n"
        "    for (ulong i = ulong(tgid) * CKT_TG + lid; i < n; i += ulong(ng) * CKT_TG) {\n"
        "        float v = 0.0f;\n"
        "        if (bnz != 0u) {\n"
        "            float xi = x_buf[i];\n"
        "            v = use_ratio ? (xi * ratio) : ((xi * bs) / gs);\n"
        "            if (!isfinite(v)) nf = true;\n"
        "        }\n"
        "        v_out[i] = v;\n"
        "    }\n"
        "    if (simd_any(nf) && ((lid & 31u) == 0u)) mark_err(st, 1u);\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Compute Pipelines (ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

enum {
    PSO_ZERO_U32 = 0,
    PSO_RED_MAX1,
    PSO_RED_MAX2,
    PSO_RED_SQ1,
    PSO_RED_SQ2,
    PSO_DEV_EVAL,
    PSO_DC_SG16,
    PSO_DC_SG24,
    PSO_DC_SG32,
    PSO_DC_TG48,
    PSO_TR_SG16,
    PSO_TR_SG24,
    PSO_TR_SG32,
    PSO_TR_TG48,
    PSO_AC_SG16,
    PSO_AC_TG32,
    PSO_AC_TG48,
    PSO_AC_UNWRAP,
    PSO_PDN_SETUP1,
    PSO_PDN_SETUP2_CTRL,
    PSO_PDN_SETUP3,
    PSO_PDN_SETUP3_RED,
    PSO_PDN_SPMV_PQ,
    PSO_PDN_CTRL_ALPHA,
    PSO_PDN_XR_RZ,
    PSO_PDN_CHEB1,
    PSO_PDN_CHEB2,
    PSO_PDN_CHEB3,
    PSO_PDN_CTRL_BETA,
    PSO_PDN_UPDP,
    PSO_PDN_FINAL,
    PSO_COUNT
};

static const char *const k_pso_names[PSO_COUNT] = {
    "ckt_zero_u32",      "ckt_red_max1",       "ckt_red_max2",
    "ckt_red_sq1",       "ckt_red_sq2",        "ckt_device_eval_f32",
    "ckt_dc_sg16_f32",   "ckt_dc_sg24_f32",    "ckt_dc_sg32_f32",
    "ckt_dc_tg48_f32",   "ckt_tr_sg16_f32",    "ckt_tr_sg24_f32",
    "ckt_tr_sg32_f32",   "ckt_tr_tg48_f32",    "ckt_ac_sg16_f32",
    "ckt_ac_tg32_f32",   "ckt_ac_tg48_f32",    "ckt_ac_unwrap_f32",
    "ckt_pdn_setup1",    "ckt_pdn_setup2_ctrl","ckt_pdn_setup3",
    "ckt_pdn_setup3_red","ckt_pdn_spmv_pq",    "ckt_pdn_ctrl_alpha",
    "ckt_pdn_xr_rz",     "ckt_pdn_cheb1",      "ckt_pdn_cheb2",
    "ckt_pdn_cheb3",     "ckt_pdn_ctrl_beta",  "ckt_pdn_updp",
    "ckt_pdn_final"};

static const uint32_t k_pso_tg[PSO_COUNT] = {
    CKT_TG, CKT_TG, CKT_TG, CKT_TG, 32u,    CKT_TG, 128u,   128u,   64u, 64u,
    64u,    64u,    64u,    64u,    128u,   64u,    64u,    64u,    256u, 32u,
    CKT_TG, 32u,    256u,   CKT_TG, CKT_TG, CKT_TG, CKT_TG, CKT_TG, 32u, CKT_TG,
    CKT_TG};

typedef struct ckt_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[PSO_COUNT];
} ckt_gpu_cache;

static pthread_mutex_t g_ckt_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static ckt_gpu_cache *g_ckt_caches[8];
static size_t g_ckt_cache_count = 0u;

static void free_ckt_cache(ckt_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < PSO_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static __attribute__((destructor)) void gpu_ckt_cache_cleanup(void)
{
    pthread_mutex_lock(&g_ckt_cache_lock);
    for (size_t i = 0u; i < g_ckt_cache_count; i++) {
        free_ckt_cache(g_ckt_caches[i]);
        g_ckt_caches[i] = NULL;
    }
    g_ckt_cache_count = 0u;
    pthread_mutex_unlock(&g_ckt_cache_lock);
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

static ckt_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msz)
{
    pthread_mutex_lock(&g_ckt_cache_lock);
    for (size_t i = 0u; i < g_ckt_cache_count; i++) {
        if (g_ckt_caches[i] != NULL && g_ckt_caches[i]->dev == dev) {
            ckt_gpu_cache *hit = g_ckt_caches[i];
            pthread_mutex_unlock(&g_ckt_cache_lock);
            return hit;
        }
    }
    if (g_ckt_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices for the circuit cache");
        pthread_mutex_unlock(&g_ckt_cache_lock);
        return NULL;
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@%@%@", ckt_msl_part1(),
                                               ckt_msl_part2(), ckt_msl_part3a(),
                                               ckt_msl_part3b()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_ckt_cache_lock);
        return NULL;
    }
    ckt_gpu_cache *c = (ckt_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for circuit GPU cache");
        pthread_mutex_unlock(&g_ckt_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < PSO_COUNT; i++) {
        c->pso[i] = make_pso(dev, lib, @(k_pso_names[i]), msg, msz);
        if (c->pso[i] == nil) {
            free_ckt_cache(c);
            pthread_mutex_unlock(&g_ckt_cache_lock);
            return NULL;
        }
    }
    g_ckt_caches[g_ckt_cache_count++] = c;
    pthread_mutex_unlock(&g_ckt_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent-Gated Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

enum {
    SC_RED_MX = 0,
    SC_RED_SQ,
    SC_ARGS,
    SC_DUMMY,
    SC_PDN_DRAW,
    SC_PDN_GRID4,
    SC_PDN_X,
    SC_PDN_R,
    SC_PDN_Z,
    SC_PDN_P,
    SC_PDN_Q,
    SC_PDN_W1,
    SC_PDN_W2,
    SC_PDN_PQ,
    SC_PDN_PART,
    SC_PRIV_CNT
};

enum {
    SC_SH_STATE = 0,
    SC_SH_CNT
};

@interface BmCktScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_PRIV_CNT];
    id<MTLBuffer> _sh[SC_SH_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmCktScratch
@end

static int ensure_priv(BmCktScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_sh(BmCktScratch *sc, id<MTLDevice> dev, int idx, size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) return 1;
    sc->_sh[idx] = nil;
    sc->_sh[idx] = [dev newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx] != nil;
}

@interface BmCktScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCktScratch *> *_slots;
}
- (BmCktScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCktScratch *)sc;
@end

@implementation BmCktScratchPool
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
- (BmCktScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmCktScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmCktScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmCktScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmCktScratch *)sc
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
    CKT_OP_DEV = 0,
    CKT_OP_DC = 1,
    CKT_OP_TR = 2,
    CKT_OP_AC = 3,
    CKT_OP_COUNT = 4
};

typedef struct ckt_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} ckt_hetero_state;

struct bm_gpu_circuit {
    bm_circuit_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    ckt_gpu_cache *cache;
    BmCktScratch *sync_scratch;
    BmCktScratchPool *encode_pool;
    float user_split_frac;
    ckt_hetero_state hetero[CKT_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_circuit_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static ckt_gpu_cache *lazy_cache_build(bm_gpu_circuit *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    ckt_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_circuit_build_lock);
    if (c->cache == NULL) {
        ckt_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    ckt_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_circuit_build_lock);
    return out;
}

static ckt_gpu_cache *lazy_cache_get(const bm_gpu_circuit *ctx_in)
{
    return lazy_cache_build((bm_gpu_circuit *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_circuit *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + CKT_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_circuit *eng,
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

static inline bm_status state_to_status(const gpu_ckt_state *s)
{
    if ((s->err & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((s->err & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status state_extract_stats(const gpu_ckt_state *s,
                                            size_t count, double *rms_out,
                                            double *pk_out)
{
    const double sc = (double)s->nrm_scale;
    if (!isfinite(sc)) return BM_ERR_NONFINITE;
    if (count == 0u || sc == 0.0) {
        if (rms_out != NULL) *rms_out = 0.0;
        if (pk_out != NULL) *pk_out = 0.0;
        return BM_OK;
    }
    const double sum_s = (double)s->nrm_hi + (double)s->nrm_lo;
    const double pk_s = (double)s->nrm_pk;
    if (!isfinite(sum_s) || !isfinite(pk_s) || sum_s < 0.0 || pk_s < 0.0) {
        return BM_ERR_NONFINITE;
    }
    const double rms = sc * sqrt(sum_s / (double)count);
    const double pk = sc * sqrt(pk_s);
    if (!isfinite(rms) || !isfinite(pk)) return BM_ERR_NONFINITE;
    if (rms_out != NULL) *rms_out = rms;
    if (pk_out != NULL) *pk_out = pk;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * CKT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = CKT_HETERO_RATE_WEIGHT * cur +
                (1.0 - CKT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > CKT_HETERO_OH_CAP_NS) ns = CKT_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_circuit *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    ckt_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < CKT_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_circuit *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    ckt_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = CKT_HETERO_MIN_FRAC;
                return CKT_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < CKT_HETERO_MIN_FRAC) f = CKT_HETERO_MIN_FRAC;
        if (f > CKT_HETERO_MAX_FRAC) f = CKT_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= CKT_HETERO_HYSTERESIS) tr->gpu_frac = f;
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
        if (d > 0.0 && d < (double)CKT_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 25000ull;
}

static void hetero_record(bm_gpu_circuit *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    ckt_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull && tr->calls >= 2u) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static void hetero_record_cpu_fallback(bm_gpu_circuit *eng, int op,
                                       uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    ckt_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint32_t choose_hetero_gpu_items(uint32_t total, double frac,
                                        uint64_t step, uint32_t min_cpu)
{
    if (step == 0ull) step = 1ull;
    if (frac <= 0.0 || (uint64_t)total < step + (uint64_t)min_cpu) return 0u;
    uint64_t max_gpu = ((uint64_t)total - (uint64_t)min_cpu) / step * step;
    if (max_gpu < step) return 0u;
    uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_circuit_mode resolve_sync_mode(bm_circuit_mode req, int any_priv,
                                         uint64_t work, uint64_t min_gpu_work,
                                         uint64_t min_hetero_work)
{
    if (req == BM_CIRCUIT_GPU) return BM_CIRCUIT_GPU;
    if (req == BM_CIRCUIT_CPU) return BM_CIRCUIT_CPU;
    if (req == BM_CIRCUIT_HETERO) return BM_CIRCUIT_HETERO;
    if (any_priv) return BM_CIRCUIT_GPU;
    if (work < min_gpu_work) return BM_CIRCUIT_CPU;
    if (work >= min_hetero_work) return BM_CIRCUIT_HETERO;
    return BM_CIRCUIT_GPU;
}

static void finish_encode_scratch(bm_gpu_circuit *eng, id<MTLCommandBuffer> cb,
                                  BmCktScratch *sc, bm_status st)
{
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        sc.doneSig = next_sig;
    }
    [eng->encode_pool recycle:sc];
}

bm_status bm_gpu_circuit_create(void *device, void *queue, bm_circuit_mode mode,
                                bm_gpu_circuit **out, char *message,
                                size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid bm_gpu_circuit_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue device does not match device");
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
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size,
                    "failed to create Metal shared event");
            return BM_ERR_METAL;
        }
        bm_gpu_circuit *eng = (bm_gpu_circuit *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_circuit");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->sync_scratch = [[BmCktScratch alloc] init];
        eng->encode_pool = [[BmCktScratchPool alloc] init];
        if (eng->sync_scratch == nil || eng->encode_pool == nil) {
            eng->sync_scratch = nil;
            eng->encode_pool = nil;
            eng->event = nil;
            eng->queue = nil;
            eng->dev = nil;
            free(eng);
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_CIRCUIT_CPU && mode != BM_CIRCUIT_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_circuit_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_circuit_free(bm_gpu_circuit *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        ctx->cache = NULL;
        free(ctx);
    }
}

bm_status bm_gpu_circuit_set_split(bm_gpu_circuit *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Metal Encoding Helpers
// ---------------------------------------------------------------------------

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, ckt_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[PSO_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&count length:sizeof count atIndex:1];
    const uint32_t ng = (count + CKT_TG - 1u) / CKT_TG;
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, ckt_gpu_cache *c,
                        BmCktScratch *sc, id<MTLBuffer> out_buf, size_t out_off,
                        uint32_t count, uint32_t cpx, id<MTLBuffer> sum_buf,
                        size_t sum_off, uint32_t write_iters,
                        uint32_t check_only)
{
    const uint64_t nf = cpx ? 2ull * (uint64_t)count : (uint64_t)count;
    uint32_t ng = (uint32_t)((nf + CKT_TG - 1ull) / CKT_TG);
    if (ng == 0u) ng = 1u;
    if (ng > CKT_RED_MAX_TGS) ng = CKT_RED_MAX_TGS;

    gpu_red_p rp = {count, cpx, ng, (sum_buf != nil) ? 1u : 0u,
                    write_iters, check_only, 0u, 0u};
    [enc setComputePipelineState:c->pso[PSO_RED_MAX1]];
    [enc setBuffer:out_buf offset:out_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_RED_MX] offset:0 atIndex:1];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof rp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

    if (!check_only || sum_buf != nil) {
        [enc setComputePipelineState:c->pso[PSO_RED_MAX2]];
        [enc setBuffer:sc->_priv[SC_RED_MX] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof rp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

        [enc setComputePipelineState:c->pso[PSO_RED_SQ1]];
        [enc setBuffer:out_buf offset:out_off atIndex:0];
        [enc setBuffer:sc->_priv[SC_RED_SQ] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof rp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

        [enc setComputePipelineState:c->pso[PSO_RED_SQ2]];
        [enc setBuffer:sc->_priv[SC_RED_SQ] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:1];
        [enc setBuffer:(sum_buf != nil ? sum_buf : sc->_priv[SC_DUMMY])
                offset:(sum_buf != nil ? sum_off : 0u)
               atIndex:2];
        [enc setBytes:&rp length:sizeof rp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

static bm_status ensure_common_scratch(BmCktScratch *sc, id<MTLDevice> dev)
{
    if (!ensure_sh(sc, dev, SC_SH_STATE, sizeof(gpu_ckt_state))) {
        return BM_ERR_MEMORY;
    }
    if (!ensure_priv(sc, dev, SC_RED_MX, CKT_RED_MAX_TGS * sizeof(float)) ||
        !ensure_priv(sc, dev, SC_RED_SQ, CKT_RED_MAX_TGS * 4u * sizeof(float)) ||
        !ensure_priv(sc, dev, SC_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    return BM_OK;
}

static bm_status encode_device_eval_core(
    bm_gpu_circuit *eng, id<MTLCommandBuffer> cb, BmCktScratch *sc,
    id<MTLBuffer> types_b, size_t types_off, id<MTLBuffer> volt_b,
    size_t volt_off, id<MTLBuffer> model_b, size_t model_off,
    id<MTLBuffer> out_b, size_t out_off, id<MTLBuffer> sum_b, size_t sum_off,
    const bm_circuit_device_params *p, uint32_t d0, uint32_t count,
    int do_summary)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    ckt_gpu_cache *c = lazy_cache_get(eng);
    bm_status st = check_pso_tg(c->pso[PSO_ZERO_U32], k_pso_tg[PSO_ZERO_U32]);
    if (st != BM_OK) return st;
    st = check_pso_tg(c->pso[PSO_DEV_EVAL], k_pso_tg[PSO_DEV_EVAL]);
    if (st != BM_OK) return st;
    if (do_summary || sum_b != nil) {
        for (int k = PSO_RED_MAX1; k <= PSO_RED_SQ2; k++) {
            st = check_pso_tg(c->pso[k], k_pso_tg[k]);
            if (st != BM_OK) return st;
        }
    }
    st = ensure_common_scratch(sc, eng->dev);
    if (st != BM_OK) return st;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_u32(enc, c, sc->_sh[SC_SH_STATE], 0u,
                 (uint32_t)(sizeof(gpu_ckt_state) / 4u));
    gpu_dev_p dp = {d0, count, (p->flags & BM_CIRCUIT_FLAG_PNJLIM) != 0u ? 1u : 0u,
                    0u};
    [enc setComputePipelineState:c->pso[PSO_DEV_EVAL]];
    [enc setBuffer:types_b offset:types_off atIndex:0];
    [enc setBuffer:volt_b offset:volt_off atIndex:1];
    [enc setBuffer:model_b offset:model_off atIndex:2];
    [enc setBuffer:out_b offset:out_off atIndex:3];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:4];
    [enc setBytes:&dp length:sizeof dp atIndex:5];
    const uint32_t ng = (count + CKT_TG - 1u) / CKT_TG;
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

    if (do_summary || sum_b != nil) {
        enc_summary(enc, c, sc, out_b, out_off + (size_t)d0 * 32u, count * 8u,
                    0u, sum_b, sum_off, 0u, 0u);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_dc_solve_core(
    bm_gpu_circuit *eng, id<MTLCommandBuffer> cb, BmCktScratch *sc,
    id<MTLBuffer> g_b, size_t g_off, id<MTLBuffer> i_b, size_t i_off,
    id<MTLBuffer> topo_b, size_t topo_off, id<MTLBuffer> nlp_b, size_t nlp_off,
    id<MTLBuffer> vi_b, size_t vi_off, id<MTLBuffer> vo_b, size_t vo_off,
    id<MTLBuffer> sum_b, size_t sum_off, const bm_circuit_dc_params *p,
    uint32_t c0, uint32_t count, int do_summary)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    ckt_gpu_cache *c = lazy_cache_get(eng);
    const int pso_id =
        (p->n_mna <= 16u)
            ? PSO_DC_SG16
            : ((p->n_mna <= 24u)
                   ? PSO_DC_SG24
                   : ((p->n_mna <= 32u) ? PSO_DC_SG32 : PSO_DC_TG48));
    bm_status st = check_pso_tg(c->pso[PSO_ZERO_U32], k_pso_tg[PSO_ZERO_U32]);
    if (st != BM_OK) return st;
    st = check_pso_tg(c->pso[pso_id], k_pso_tg[pso_id]);
    if (st != BM_OK) return st;
    if (do_summary || sum_b != nil) {
        for (int k = PSO_RED_MAX1; k <= PSO_RED_SQ2; k++) {
            st = check_pso_tg(c->pso[k], k_pso_tg[k]);
            if (st != BM_OK) return st;
        }
    }
    st = ensure_common_scratch(sc, eng->dev);
    if (st != BM_OK) return st;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_u32(enc, c, sc->_sh[SC_SH_STATE], 0u,
                 (uint32_t)(sizeof(gpu_ckt_state) / 4u));
    gpu_dc_p dp;
    memset(&dp, 0, sizeof dp);
    dp.c0 = c0;
    dp.count = count;
    dp.n_mna = p->n_mna;
    dp.n_nl = p->n_nl;
    dp.n_vnodes = p->n_vnodes == 0u ? p->n_mna : p->n_vnodes;
    dp.max_iters =
        p->max_iters == 0u ? BM_CIRCUIT_DEFAULT_NR_ITERS : p->max_iters;
    dp.has_vinit = (vi_b != nil) ? 1u : 0u;
    dp.use_pnjlim = (p->flags & BM_CIRCUIT_FLAG_PNJLIM) != 0u ? 1u : 0u;
    dp.use_gmin = (p->flags & BM_CIRCUIT_FLAG_GMIN_STEP) != 0u ? 1u : 0u;
    dp.shared_topo = (p->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u ? 1u : 0u;
    dp.vtol = p->vtol == 0.0f ? BM_CIRCUIT_DEFAULT_VTOL : p->vtol;
    dp.itol = p->itol == 0.0f ? BM_CIRCUIT_DEFAULT_ITOL : p->itol;
    dp.vstep_max =
        p->vstep_max == 0.0f ? BM_CIRCUIT_DEFAULT_VSTEP_MAX : p->vstep_max;

    [enc setComputePipelineState:c->pso[pso_id]];
    [enc setBuffer:g_b offset:g_off atIndex:0];
    [enc setBuffer:i_b offset:i_off atIndex:1];
    [enc setBuffer:(topo_b != nil ? topo_b : sc->_priv[SC_DUMMY])
            offset:(topo_b != nil ? topo_off : 0u)
           atIndex:2];
    [enc setBuffer:(nlp_b != nil ? nlp_b : sc->_priv[SC_DUMMY])
            offset:(nlp_b != nil ? nlp_off : 0u)
           atIndex:3];
    [enc setBuffer:(vi_b != nil ? vi_b : sc->_priv[SC_DUMMY])
            offset:(vi_b != nil ? vi_off : 0u)
           atIndex:4];
    [enc setBuffer:vo_b offset:vo_off atIndex:5];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:6];
    [enc setBytes:&dp length:sizeof dp atIndex:7];

    const uint32_t tg = k_pso_tg[pso_id];
    uint32_t c_per_tg =
        (pso_id == PSO_DC_SG16)
            ? (tg / 16u)
            : ((pso_id == PSO_DC_SG24 || pso_id == PSO_DC_SG32) ? (tg / 32u)
                                                                : 1u);
    const uint32_t ng = (count + c_per_tg - 1u) / c_per_tg;
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    if (do_summary || sum_b != nil) {
        enc_summary(enc, c, sc, vo_b, vo_off + (size_t)c0 * p->n_mna * 4u,
                    count * p->n_mna, 0u, sum_b, sum_off, 1u, 0u);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_transient_core(
    bm_gpu_circuit *eng, id<MTLCommandBuffer> cb, BmCktScratch *sc,
    id<MTLBuffer> g_b, size_t g_off, id<MTLBuffer> c_b, size_t c_off,
    id<MTLBuffer> udc_b, size_t udc_off, id<MTLBuffer> uac_b, size_t uac_off,
    id<MTLBuffer> topo_b, size_t topo_off, id<MTLBuffer> nlp_b, size_t nlp_off,
    id<MTLBuffer> x0_b, size_t x0_off, id<MTLBuffer> xo_b, size_t xo_off,
    id<MTLBuffer> pr_b, size_t pr_off, id<MTLBuffer> sum_b, size_t sum_off,
    const bm_circuit_transient_params *p, uint32_t c0, uint32_t count,
    int do_summary)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    ckt_gpu_cache *c = lazy_cache_get(eng);
    const int pso_id =
        (p->n_mna <= 16u)
            ? PSO_TR_SG16
            : ((p->n_mna <= 24u)
                   ? PSO_TR_SG24
                   : ((p->n_mna <= 32u) ? PSO_TR_SG32 : PSO_TR_TG48));
    bm_status st = check_pso_tg(c->pso[PSO_ZERO_U32], k_pso_tg[PSO_ZERO_U32]);
    if (st != BM_OK) return st;
    st = check_pso_tg(c->pso[pso_id], k_pso_tg[pso_id]);
    if (st != BM_OK) return st;
    if (do_summary || sum_b != nil) {
        for (int k = PSO_RED_MAX1; k <= PSO_RED_SQ2; k++) {
            st = check_pso_tg(c->pso[k], k_pso_tg[k]);
            if (st != BM_OK) return st;
        }
    }
    st = ensure_common_scratch(sc, eng->dev);
    if (st != BM_OK) return st;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_u32(enc, c, sc->_sh[SC_SH_STATE], 0u,
                 (uint32_t)(sizeof(gpu_ckt_state) / 4u));
    gpu_tr_p tp;
    memset(&tp, 0, sizeof tp);
    tp.c0 = c0;
    tp.count = count;
    tp.n_mna = p->n_mna;
    tp.n_nl = p->n_nl;
    tp.n_steps = p->n_steps;
    tp.integ = (uint32_t)p->integrator;
    tp.has_uac = (uac_b != nil) ? 1u : 0u;
    tp.has_probe = (pr_b != nil) ? 1u : 0u;
    tp.max_nr = p->max_nr_iters == 0u ? BM_CIRCUIT_DEFAULT_TR_NR_ITERS
                                      : p->max_nr_iters;
    tp.probe_node = p->probe_node;
    tp.use_pnjlim = (p->flags & BM_CIRCUIT_FLAG_PNJLIM) != 0u ? 1u : 0u;
    tp.shared_topo = (p->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u ? 1u : 0u;
    tp.dt = p->dt;
    tp.omega_src = p->omega_src;
    tp.phi_src = p->phi_src;
    tp.vtol = p->vtol == 0.0f ? BM_CIRCUIT_DEFAULT_VTOL : p->vtol;
    tp.itol = p->itol == 0.0f ? BM_CIRCUIT_DEFAULT_ITOL : p->itol;
    tp.vstep_max =
        p->vstep_max == 0.0f ? BM_CIRCUIT_DEFAULT_VSTEP_MAX : p->vstep_max;

    [enc setComputePipelineState:c->pso[pso_id]];
    [enc setBuffer:g_b offset:g_off atIndex:0];
    [enc setBuffer:c_b offset:c_off atIndex:1];
    [enc setBuffer:udc_b offset:udc_off atIndex:2];
    [enc setBuffer:(uac_b != nil ? uac_b : sc->_priv[SC_DUMMY])
            offset:(uac_b != nil ? uac_off : 0u)
           atIndex:3];
    [enc setBuffer:(topo_b != nil ? topo_b : sc->_priv[SC_DUMMY])
            offset:(topo_b != nil ? topo_off : 0u)
           atIndex:4];
    [enc setBuffer:(nlp_b != nil ? nlp_b : sc->_priv[SC_DUMMY])
            offset:(nlp_b != nil ? nlp_off : 0u)
           atIndex:5];
    [enc setBuffer:x0_b offset:x0_off atIndex:6];
    [enc setBuffer:xo_b offset:xo_off atIndex:7];
    [enc setBuffer:(pr_b != nil ? pr_b : sc->_priv[SC_DUMMY])
            offset:(pr_b != nil ? pr_off : 0u)
           atIndex:8];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:9];
    [enc setBytes:&tp length:sizeof tp atIndex:10];

    const uint32_t tg = k_pso_tg[pso_id];
    uint32_t c_per_tg =
        (pso_id == PSO_TR_SG16)
            ? (tg / 16u)
            : ((pso_id == PSO_TR_SG24 || pso_id == PSO_TR_SG32) ? (tg / 32u)
                                                                : 1u);
    const uint32_t ng = (count + c_per_tg - 1u) / c_per_tg;
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    if (do_summary || sum_b != nil) {
        if (pr_b != nil) {
            enc_summary(enc, c, sc, pr_b, pr_off + (size_t)c0 * p->n_steps * 4u,
                        count * p->n_steps, 0u, nil, 0u, 0u, 1u);
        }
        enc_summary(enc, c, sc, xo_b, xo_off + (size_t)c0 * p->n_mna * 4u,
                    count * p->n_mna, 0u, sum_b, sum_off, 1u, 0u);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_ac_sweep_core(
    bm_gpu_circuit *eng, id<MTLCommandBuffer> cb, BmCktScratch *sc,
    id<MTLBuffer> g_b, size_t g_off, id<MTLBuffer> c_b, size_t c_off,
    id<MTLBuffer> i_b, size_t i_off, id<MTLBuffer> f_b, size_t f_off,
    id<MTLBuffer> vo_b, size_t vo_off, id<MTLBuffer> bo_b, size_t bo_off,
    id<MTLBuffer> sum_b, size_t sum_off, const bm_circuit_ac_params *p,
    uint32_t c0, uint32_t nc_slice, uint32_t k0, uint32_t nf_slice,
    int do_summary)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    ckt_gpu_cache *c = lazy_cache_get(eng);
    const int pso_id =
        (p->n_mna <= 16u) ? PSO_AC_SG16
                          : ((p->n_mna <= 32u) ? PSO_AC_TG32 : PSO_AC_TG48);
    bm_status st = check_pso_tg(c->pso[PSO_ZERO_U32], k_pso_tg[PSO_ZERO_U32]);
    if (st != BM_OK) return st;
    st = check_pso_tg(c->pso[pso_id], k_pso_tg[pso_id]);
    if (st != BM_OK) return st;
    const int do_unwrap =
        (bo_b != nil && (p->flags & BM_CIRCUIT_FLAG_UNWRAP_PHASE) != 0u);
    if (do_unwrap) {
        st = check_pso_tg(c->pso[PSO_AC_UNWRAP], k_pso_tg[PSO_AC_UNWRAP]);
        if (st != BM_OK) return st;
    }
    if (do_summary || sum_b != nil) {
        for (int k = PSO_RED_MAX1; k <= PSO_RED_SQ2; k++) {
            st = check_pso_tg(c->pso[k], k_pso_tg[k]);
            if (st != BM_OK) return st;
        }
    }
    st = ensure_common_scratch(sc, eng->dev);
    if (st != BM_OK) return st;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_u32(enc, c, sc->_sh[SC_SH_STATE], 0u,
                 (uint32_t)(sizeof(gpu_ckt_state) / 4u));
    gpu_ac_p ap;
    memset(&ap, 0, sizeof ap);
    ap.c0 = c0;
    ap.n_ckt_slice = nc_slice;
    ap.k0 = k0;
    ap.n_freq_slice = nf_slice;
    ap.n_freq_tot = p->n_freq;
    ap.n_mna = p->n_mna;
    ap.has_bode = (bo_b != nil) ? 1u : 0u;
    ap.probe_node = p->probe_node;
    ap.unwrap = do_unwrap ? 1u : 0u;

    [enc setComputePipelineState:c->pso[pso_id]];
    [enc setBuffer:g_b offset:g_off atIndex:0];
    [enc setBuffer:c_b offset:c_off atIndex:1];
    [enc setBuffer:i_b offset:i_off atIndex:2];
    [enc setBuffer:f_b offset:f_off atIndex:3];
    [enc setBuffer:vo_b offset:vo_off atIndex:4];
    [enc setBuffer:(bo_b != nil ? bo_b : sc->_priv[SC_DUMMY])
            offset:(bo_b != nil ? bo_off : 0u)
           atIndex:5];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:6];
    [enc setBytes:&ap length:sizeof ap atIndex:7];

    const uint64_t tot = (uint64_t)nc_slice * (uint64_t)nf_slice;
    const uint32_t tg = k_pso_tg[pso_id];
    const uint32_t per_tg =
        (pso_id == PSO_AC_SG16) ? (tg / 16u)
                                : ((pso_id == PSO_AC_TG32) ? (tg / 32u) : 1u);
    const uint32_t ng = (uint32_t)((tot + per_tg - 1ull) / per_tg);
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    if (do_unwrap && nf_slice > 1u) {
        [enc setComputePipelineState:c->pso[PSO_AC_UNWRAP]];
        [enc setBuffer:bo_b offset:bo_off atIndex:0];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:1];
        [enc setBytes:&ap length:sizeof ap atIndex:2];
        const uint32_t ung =
            (nc_slice + k_pso_tg[PSO_AC_UNWRAP] - 1u) / k_pso_tg[PSO_AC_UNWRAP];
        [enc dispatchThreadgroups:MTLSizeMake(ung, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(k_pso_tg[PSO_AC_UNWRAP], 1, 1)];
    }

    if (do_summary || sum_b != nil) {
        if (k0 == 0u && nf_slice == p->n_freq) {
            if (bo_b != nil) {
                enc_summary(enc, c, sc, bo_b,
                            bo_off + (size_t)c0 * p->n_freq * 8u,
                            nc_slice * p->n_freq * 2u, 0u, nil, 0u, 0u, 1u);
            }
            enc_summary(enc, c, sc, vo_b,
                        vo_off + (size_t)c0 * p->n_freq * p->n_mna * 8u,
                        nc_slice * p->n_freq * p->n_mna, 1u, sum_b, sum_off, 0u,
                        0u);
        } else if (nc_slice == 1u) {
            if (bo_b != nil) {
                const size_t b_base =
                    bo_off + ((size_t)c0 * p->n_freq + k0) * 8u;
                enc_summary(enc, c, sc, bo_b, b_base, nf_slice * 2u, 0u, nil,
                            0u, 0u, 1u);
            }
            const size_t v_base =
                vo_off + ((size_t)c0 * p->n_freq + k0) * p->n_mna * 8u;
            enc_summary(enc, c, sc, vo_b, v_base, nf_slice * p->n_mna, 1u,
                        sum_b, sum_off, 0u, 0u);
        }
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_pdn_solve_core(
    bm_gpu_circuit *eng, id<MTLCommandBuffer> cb, BmCktScratch *sc,
    id<MTLBuffer> gx_b, size_t gx_off, id<MTLBuffer> gy_b, size_t gy_off,
    id<MTLBuffer> gt_b, size_t gt_off, id<MTLBuffer> vt_b, size_t vt_off,
    id<MTLBuffer> il_b, size_t il_off, id<MTLBuffer> cn_b, size_t cn_off,
    id<MTLBuffer> vp_b, size_t vp_off, id<MTLBuffer> vp2_b, size_t vp2_off,
    id<MTLBuffer> vo_b, size_t vo_off, id<MTLBuffer> sum_b, size_t sum_off,
    const bm_circuit_pdn_params *p, int do_summary)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    ckt_gpu_cache *c = lazy_cache_get(eng);
    for (int k = PSO_ZERO_U32; k <= PSO_RED_SQ2; k++) {
        bm_status st = check_pso_tg(c->pso[k], k_pso_tg[k]);
        if (st != BM_OK) return st;
    }
    for (int k = PSO_PDN_SETUP1; k <= PSO_PDN_FINAL; k++) {
        bm_status st = check_pso_tg(c->pso[k], k_pso_tg[k]);
        if (st != BM_OK) return st;
    }
    bm_status st = ensure_common_scratch(sc, eng->dev);
    if (st != BM_OK) return st;

    const size_t n = (size_t)p->ny * (size_t)p->nx;
    const size_t nb = n * sizeof(float);
    const uint32_t gx2d = (p->nx + CKT_PDN_TILE_X - 1u) / CKT_PDN_TILE_X;
    const uint32_t gy2d = (p->ny + CKT_PDN_TILE_Y - 1u) / CKT_PDN_TILE_Y;
    const uint32_t nt2d = gx2d * gy2d;
    uint32_t nt1d = (uint32_t)((n + CKT_TG - 1u) / CKT_TG);
    if (nt1d == 0u) nt1d = 1u;
    if (nt1d > CKT_RED_MAX_TGS) nt1d = CKT_RED_MAX_TGS;
    const int use_cheb = (p->flags & BM_CIRCUIT_FLAG_PDN_CHEBYSHEV) != 0u;

    if (!ensure_priv(sc, eng->dev, SC_ARGS, CKT_PDN_ARG_U32 * sizeof(uint32_t)) ||
        !ensure_priv(sc, eng->dev, SC_PDN_DRAW, nb) ||
        !ensure_priv(sc, eng->dev, SC_PDN_GRID4, n * 4u * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, SC_PDN_X, nb) ||
        !ensure_priv(sc, eng->dev, SC_PDN_R, nb) ||
        !ensure_priv(sc, eng->dev, SC_PDN_P, nb) ||
        !ensure_priv(sc, eng->dev, SC_PDN_Q, nb) ||
        !ensure_priv(sc, eng->dev, SC_PDN_PQ, nt2d * 2u * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, SC_PDN_PART, nt1d * 4u * sizeof(float))) {
        return BM_ERR_MEMORY;
    }
    if (use_cheb) {
        if (!ensure_priv(sc, eng->dev, SC_PDN_Z, nb) ||
            !ensure_priv(sc, eng->dev, SC_PDN_W1, nb) ||
            !ensure_priv(sc, eng->dev, SC_PDN_W2, nb)) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    // Zero state AND indirect args BEFORE setup so invalid inputs never leave
    // stale indirect counts!
    enc_zero_u32(enc, c, sc->_sh[SC_SH_STATE], 0u,
                 (uint32_t)(sizeof(gpu_ckt_state) / 4u));
    enc_zero_u32(enc, c, sc->_priv[SC_ARGS], 0u, CKT_PDN_ARG_U32);

    gpu_pdn_p pp;
    memset(&pp, 0, sizeof pp);
    pp.ny = p->ny;
    pp.nx = p->nx;
    pp.max_iters = p->max_iters;
    pp.fixed = (p->flags & BM_CIRCUIT_FLAG_FIXED_ITERS) != 0u ? 1u : 0u;
    pp.use_cheb = use_cheb ? 1u : 0u;
    pp.is_tr = (p->dt > 0.0f) ? 1u : 0u;
    pp.is_bdf2 = (p->dt > 0.0f && vp2_b != nil) ? 1u : 0u;
    pp.n_tgs_1d = nt1d;
    pp.n_tgs_2d = nt2d;
    pp.gx_2d = gx2d;
    pp.gy_2d = gy2d;
    pp.rtol = p->rtol == 0.0f ? BM_CIRCUIT_DEFAULT_PDN_RTOL : p->rtol;
    if (pp.is_tr) {
        if (pp.is_bdf2) {
            pp.alpha_c = 1.5f / p->dt;
            pp.b_c1 = 2.0f / p->dt;
            pp.b_c2 = -0.5f / p->dt;
        } else {
            pp.alpha_c = 1.0f / p->dt;
            pp.b_c1 = 1.0f / p->dt;
            pp.b_c2 = 0.0f;
        }
    }

    // Setup 1: validate inputs, build d_raw, b_raw, and find max scales.
    [enc setComputePipelineState:c->pso[PSO_PDN_SETUP1]];
    [enc setBuffer:gx_b offset:gx_off atIndex:0];
    [enc setBuffer:gy_b offset:gy_off atIndex:1];
    [enc setBuffer:gt_b offset:gt_off atIndex:2];
    [enc setBuffer:vt_b offset:vt_off atIndex:3];
    [enc setBuffer:il_b offset:il_off atIndex:4];
    [enc setBuffer:(cn_b != nil ? cn_b : sc->_priv[SC_DUMMY])
            offset:(cn_b != nil ? cn_off : 0u)
           atIndex:5];
    [enc setBuffer:(vp_b != nil ? vp_b : sc->_priv[SC_DUMMY])
            offset:(vp_b != nil ? vp_off : 0u)
           atIndex:6];
    [enc setBuffer:(vp2_b != nil ? vp2_b : sc->_priv[SC_DUMMY])
            offset:(vp2_b != nil ? vp2_off : 0u)
           atIndex:7];
    [enc setBuffer:sc->_priv[SC_PDN_DRAW] offset:0 atIndex:8];
    [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:9];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:10];
    [enc setBytes:&pp length:sizeof pp atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(gx2d, gy2d, 1)
        threadsPerThreadgroup:MTLSizeMake(CKT_PDN_TILE_X, CKT_PDN_TILE_Y, 1)];

    // Setup 2: write indirect dispatch args (0 on error or b == 0).
    [enc setComputePipelineState:c->pso[PSO_PDN_SETUP2_CTRL]];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_ARGS] offset:0 atIndex:1];
    [enc setBytes:&pp length:sizeof pp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    // Setup 3: normalize A_s, b_s, zero x, init p (Jacobi), compute b2, rz.
    [enc setComputePipelineState:c->pso[PSO_PDN_SETUP3]];
    [enc setBuffer:gx_b offset:gx_off atIndex:0];
    [enc setBuffer:gy_b offset:gy_off atIndex:1];
    [enc setBuffer:sc->_priv[SC_PDN_DRAW] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_PDN_X] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_PDN_P] offset:0 atIndex:6];
    [enc setBuffer:sc->_priv[SC_PDN_PART] offset:0 atIndex:7];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:8];
    [enc setBytes:&pp length:sizeof pp atIndex:9];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                           indirectBufferOffset:3u * sizeof(uint32_t)
                          threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

    if (use_cheb) {
        const uint32_t copy_p = 1u;
        [enc setComputePipelineState:c->pso[PSO_PDN_CHEB1]];
        [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_PDN_W1] offset:0 atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:3u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

        [enc setComputePipelineState:c->pso[PSO_PDN_SPMV_PQ]];
        [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PDN_W1] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_PDN_PQ] offset:0 atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(CKT_PDN_TILE_X,
                                                                CKT_PDN_TILE_Y,
                                                                1)];

        [enc setComputePipelineState:c->pso[PSO_PDN_CHEB2]];
        [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_PDN_W1] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_PDN_W2] offset:0 atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:3u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

        [enc setComputePipelineState:c->pso[PSO_PDN_SPMV_PQ]];
        [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PDN_W2] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_PDN_PQ] offset:0 atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(CKT_PDN_TILE_X,
                                                                CKT_PDN_TILE_Y,
                                                                1)];

        [enc setComputePipelineState:c->pso[PSO_PDN_CHEB3]];
        [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_PDN_W1] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_PDN_W2] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_PDN_Z] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_PDN_P] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_PDN_PART] offset:0 atIndex:7];
        [enc setBytes:&pp length:sizeof pp atIndex:8];
        [enc setBytes:&copy_p length:sizeof copy_p atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:3u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];
    }

    [enc setComputePipelineState:c->pso[PSO_PDN_SETUP3_RED]];
    [enc setBuffer:sc->_priv[SC_PDN_PART] offset:0 atIndex:0];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_ARGS] offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof pp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                           indirectBufferOffset:6u * sizeof(uint32_t)
                          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    // PCG iterations inside ONE command buffer via indirect early exit.
    for (uint32_t it = 0u; it < p->max_iters; it++) {
        [enc setComputePipelineState:c->pso[PSO_PDN_SPMV_PQ]];
        [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PDN_P] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_PDN_PQ] offset:0 atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(CKT_PDN_TILE_X,
                                                                CKT_PDN_TILE_Y,
                                                                1)];

        [enc setComputePipelineState:c->pso[PSO_PDN_CTRL_ALPHA]];
        [enc setBuffer:sc->_priv[SC_PDN_PQ] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_ARGS] offset:0 atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:6u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

        [enc setComputePipelineState:c->pso[PSO_PDN_XR_RZ]];
        [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PDN_X] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_PDN_P] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_PDN_PART] offset:0 atIndex:5];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:6];
        [enc setBytes:&pp length:sizeof pp atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:3u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

        if (use_cheb) {
            const uint32_t copy_p = 0u;
            [enc setComputePipelineState:c->pso[PSO_PDN_CHEB1]];
            [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_PDN_W1] offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                                   indirectBufferOffset:3u * sizeof(uint32_t)
                                  threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1,
                                                                    1)];

            [enc setComputePipelineState:c->pso[PSO_PDN_SPMV_PQ]];
            [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_PDN_W1] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_PDN_PQ] offset:0 atIndex:3];
            [enc setBytes:&pp length:sizeof pp atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(
                                                            CKT_PDN_TILE_X,
                                                            CKT_PDN_TILE_Y, 1)];

            [enc setComputePipelineState:c->pso[PSO_PDN_CHEB2]];
            [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_PDN_W1] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_PDN_W2] offset:0 atIndex:4];
            [enc setBytes:&pp length:sizeof pp atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                                   indirectBufferOffset:3u * sizeof(uint32_t)
                                  threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1,
                                                                    1)];

            [enc setComputePipelineState:c->pso[PSO_PDN_SPMV_PQ]];
            [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_PDN_W2] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_PDN_PQ] offset:0 atIndex:3];
            [enc setBytes:&pp length:sizeof pp atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(
                                                            CKT_PDN_TILE_X,
                                                            CKT_PDN_TILE_Y, 1)];

            [enc setComputePipelineState:c->pso[PSO_PDN_CHEB3]];
            [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_PDN_W1] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_PDN_W2] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_PDN_Q] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[SC_PDN_Z] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[SC_PDN_P] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[SC_PDN_PART] offset:0 atIndex:7];
            [enc setBytes:&pp length:sizeof pp atIndex:8];
            [enc setBytes:&copy_p length:sizeof copy_p atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                                   indirectBufferOffset:3u * sizeof(uint32_t)
                                  threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1,
                                                                    1)];
        }

        [enc setComputePipelineState:c->pso[PSO_PDN_CTRL_BETA]];
        [enc setBuffer:sc->_priv[SC_PDN_PART] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_ARGS] offset:0 atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:6u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:c->pso[PSO_PDN_UPDP]];
        [enc setBuffer:sc->_priv[SC_PDN_GRID4] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PDN_R] offset:0 atIndex:1];
        [enc setBuffer:(use_cheb ? sc->_priv[SC_PDN_Z] : sc->_priv[SC_DUMMY])
                offset:0
               atIndex:2];
        [enc setBuffer:sc->_priv[SC_PDN_P] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:3u * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];
    }

    // Final rescale x -> v_out (zero when b_nz == 0, skipped on error).
    [enc setComputePipelineState:c->pso[PSO_PDN_FINAL]];
    [enc setBuffer:sc->_priv[SC_PDN_X] offset:0 atIndex:0];
    [enc setBuffer:vo_b offset:vo_off atIndex:1];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof pp atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                           indirectBufferOffset:9u * sizeof(uint32_t)
                          threadsPerThreadgroup:MTLSizeMake(CKT_TG, 1, 1)];

    if (do_summary || sum_b != nil) {
        enc_summary(enc, c, sc, vo_b, vo_off, (uint32_t)n, 0u, sum_b, sum_off,
                    1u, 0u);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-Command-Buffer Metal _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_circuit_device_eval_f32_encode(
    bm_gpu_circuit *ctx, void *cb_ptr, void *types_buf, size_t types_off,
    void *voltages_buf, size_t voltages_off, void *model_buf, size_t model_off,
    void *out_buf, size_t out_off, void *summary_buf, size_t summary_off,
    const bm_circuit_device_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_device_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)types_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)voltages_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)model_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t n = params->n_dev;
        if (!check_range4(tb, types_off, n * 4u) ||
            !check_range4(vb, voltages_off, n * 16u) ||
            !check_range4(mb, model_off, n * 32u) ||
            !check_range4(ob, out_off, n * 32u)) {
            return BM_ERR_ARG;
        }
        if (sb != nil && !check_range4(sb, summary_off, 16u)) {
            return BM_ERR_ARG;
        }
        ckt_mtl_range outs[2] = {{ob, out_off, n * 32u},
                                 {sb, summary_off, sb != nil ? 16u : 0u}};
        ckt_mtl_range ins[3] = {{tb, types_off, n * 4u},
                                {vb, voltages_off, n * 16u},
                                {mb, model_off, n * 32u}};
        if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

        BmCktScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_device_eval_core(ctx, cb, sc, tb, types_off, vb,
                                     voltages_off, mb, model_off, ob, out_off,
                                     sb, summary_off, params, 0u, params->n_dev,
                                     sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_circuit_dc_solve_f32_encode(
    bm_gpu_circuit *ctx, void *cb_ptr, void *g_lin_buf, size_t g_lin_off,
    void *i_src_buf, size_t i_src_off, void *nl_topo_buf, size_t nl_topo_off,
    void *nl_params_buf, size_t nl_params_off, void *v_init_buf,
    size_t v_init_off, void *v_out_buf, size_t v_out_off, void *summary_buf,
    size_t summary_off, const bm_circuit_dc_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_dc_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_lin_buf;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)i_src_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)nl_topo_buf;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)nl_params_buf;
        id<MTLBuffer> vib = (__bridge id<MTLBuffer>)v_init_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t nc = params->n_ckt, n = params->n_mna;
        const size_t gbytes = nc * n * n * 4u;
        const size_t vbytes = nc * n * 4u;
        const size_t tbytes =
            ((params->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u
                 ? (size_t)params->n_nl
                 : nc * params->n_nl) *
            sizeof(bm_circuit_nl_topo);
        const size_t pbytes = nc * params->n_nl * 32u;

        if (!check_range4(gb, g_lin_off, gbytes) ||
            !check_range4(ib, i_src_off, vbytes) ||
            !check_range4(vob, v_out_off, vbytes)) {
            return BM_ERR_ARG;
        }
        if (params->n_nl > 0u) {
            if (!check_range4(tb, nl_topo_off, tbytes) ||
                !check_range4(pb, nl_params_off, pbytes)) {
                return BM_ERR_ARG;
            }
        }
        if (vib != nil && !check_range4(vib, v_init_off, vbytes)) {
            return BM_ERR_ARG;
        }
        if (sb != nil && !check_range4(sb, summary_off, 16u)) {
            return BM_ERR_ARG;
        }
        ckt_mtl_range outs[2] = {{vob, v_out_off, vbytes},
                                 {sb, summary_off, sb != nil ? 16u : 0u}};
        ckt_mtl_range ins[5] = {
            {gb, g_lin_off, gbytes},
            {ib, i_src_off, vbytes},
            {params->n_nl > 0u ? tb : nil, nl_topo_off,
             params->n_nl > 0u ? tbytes : 0u},
            {params->n_nl > 0u ? pb : nil, nl_params_off,
             params->n_nl > 0u ? pbytes : 0u},
            {vib, v_init_off, vib != nil ? vbytes : 0u}};
        if (check_mtl_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;

        BmCktScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_dc_solve_core(ctx, cb, sc, gb, g_lin_off, ib, i_src_off,
                                  params->n_nl > 0u ? tb : nil, nl_topo_off,
                                  params->n_nl > 0u ? pb : nil, nl_params_off,
                                  vib, v_init_off, vob, v_out_off, sb,
                                  summary_off, params, 0u, params->n_ckt,
                                  sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_circuit_transient_f32_encode(
    bm_gpu_circuit *ctx, void *cb_ptr, void *g_lin_buf, size_t g_lin_off,
    void *c_mat_buf, size_t c_mat_off, void *u_dc_buf, size_t u_dc_off,
    void *u_ac_buf, size_t u_ac_off, void *nl_topo_buf, size_t nl_topo_off,
    void *nl_params_buf, size_t nl_params_off, void *x0_buf, size_t x0_off,
    void *x_out_buf, size_t x_out_off, void *probe_out_buf,
    size_t probe_out_off, void *summary_buf, size_t summary_off,
    const bm_circuit_transient_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_transient_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_lin_buf;
        id<MTLBuffer> cb_m = (__bridge id<MTLBuffer>)c_mat_buf;
        id<MTLBuffer> udb = (__bridge id<MTLBuffer>)u_dc_buf;
        id<MTLBuffer> uab = (__bridge id<MTLBuffer>)u_ac_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)nl_topo_buf;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)nl_params_buf;
        id<MTLBuffer> x0b = (__bridge id<MTLBuffer>)x0_buf;
        id<MTLBuffer> xob = (__bridge id<MTLBuffer>)x_out_buf;
        id<MTLBuffer> prb = (__bridge id<MTLBuffer>)probe_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t nc = params->n_ckt, n = params->n_mna;
        const size_t gbytes = nc * n * n * 4u;
        const size_t xbytes = nc * n * 4u;
        const size_t prbytes = nc * params->n_steps * 4u;
        const size_t tbytes =
            ((params->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u
                 ? (size_t)params->n_nl
                 : nc * params->n_nl) *
            sizeof(bm_circuit_nl_topo);
        const size_t pbytes = nc * params->n_nl * 32u;

        if (!check_range4(gb, g_lin_off, gbytes) ||
            !check_range4(cb_m, c_mat_off, gbytes) ||
            !check_range4(udb, u_dc_off, xbytes) ||
            !check_range4(x0b, x0_off, xbytes) ||
            !check_range4(xob, x_out_off, xbytes)) {
            return BM_ERR_ARG;
        }
        if (uab != nil && !check_range4(uab, u_ac_off, xbytes)) {
            return BM_ERR_ARG;
        }
        if (params->n_nl > 0u) {
            if (!check_range4(tb, nl_topo_off, tbytes) ||
                !check_range4(pb, nl_params_off, pbytes)) {
                return BM_ERR_ARG;
            }
        }
        if (prb != nil && !check_range4(prb, probe_out_off, prbytes)) {
            return BM_ERR_ARG;
        }
        if (sb != nil && !check_range4(sb, summary_off, 16u)) {
            return BM_ERR_ARG;
        }
        ckt_mtl_range outs[3] = {
            {xob, x_out_off, xbytes},
            {prb, probe_out_off, prb != nil ? prbytes : 0u},
            {sb, summary_off, sb != nil ? 16u : 0u}};
        ckt_mtl_range ins[7] = {
            {gb, g_lin_off, gbytes},
            {cb_m, c_mat_off, gbytes},
            {udb, u_dc_off, xbytes},
            {uab, u_ac_off, uab != nil ? xbytes : 0u},
            {params->n_nl > 0u ? tb : nil, nl_topo_off,
             params->n_nl > 0u ? tbytes : 0u},
            {params->n_nl > 0u ? pb : nil, nl_params_off,
             params->n_nl > 0u ? pbytes : 0u},
            {x0b, x0_off, xbytes}};
        if (check_mtl_overlaps(outs, 3u, ins, 7u)) return BM_ERR_ARG;

        BmCktScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_transient_core(
            ctx, cb, sc, gb, g_lin_off, cb_m, c_mat_off, udb, u_dc_off, uab,
            u_ac_off, params->n_nl > 0u ? tb : nil, nl_topo_off,
            params->n_nl > 0u ? pb : nil, nl_params_off, x0b, x0_off, xob,
            x_out_off, prb, probe_out_off, sb, summary_off, params, 0u,
            params->n_ckt, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_circuit_ac_sweep_f32_encode(
    bm_gpu_circuit *ctx, void *cb_ptr, void *g_mat_buf, size_t g_mat_off,
    void *c_mat_buf, size_t c_mat_off, void *i_rhs_buf, size_t i_rhs_off,
    void *freqs_buf, size_t freqs_off, void *v_out_buf, size_t v_out_off,
    void *bode_out_buf, size_t bode_out_off, void *summary_buf,
    size_t summary_off, const bm_circuit_ac_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_ac_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_mat_buf;
        id<MTLBuffer> cb_m = (__bridge id<MTLBuffer>)c_mat_buf;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)i_rhs_buf;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)freqs_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> bob = (__bridge id<MTLBuffer>)bode_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t nc = params->n_ckt, nf = params->n_freq, n = params->n_mna;
        const size_t gbytes = nc * n * n * 4u;
        const size_t ibytes = nc * n * 8u;
        const size_t fbytes = nf * 4u;
        const size_t vbytes = nc * nf * n * 8u;
        const size_t bbytes = nc * nf * 8u;

        if (!check_range4(gb, g_mat_off, gbytes) ||
            !check_range4(cb_m, c_mat_off, gbytes) ||
            !check_range4(ib, i_rhs_off, ibytes) ||
            !check_range4(fb, freqs_off, fbytes) ||
            !check_range4(vob, v_out_off, vbytes)) {
            return BM_ERR_ARG;
        }
        if (bob != nil && !check_range4(bob, bode_out_off, bbytes)) {
            return BM_ERR_ARG;
        }
        if (sb != nil && !check_range4(sb, summary_off, 16u)) {
            return BM_ERR_ARG;
        }
        ckt_mtl_range outs[3] = {{vob, v_out_off, vbytes},
                                 {bob, bode_out_off, bob != nil ? bbytes : 0u},
                                 {sb, summary_off, sb != nil ? 16u : 0u}};
        ckt_mtl_range ins[4] = {{gb, g_mat_off, gbytes},
                                {cb_m, c_mat_off, gbytes},
                                {ib, i_rhs_off, ibytes},
                                {fb, freqs_off, fbytes}};
        if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

        BmCktScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_ac_sweep_core(ctx, cb, sc, gb, g_mat_off, cb_m, c_mat_off,
                                  ib, i_rhs_off, fb, freqs_off, vob, v_out_off,
                                  bob, bode_out_off, sb, summary_off, params,
                                  0u, params->n_ckt, 0u, params->n_freq,
                                  sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_circuit_pdn_solve_f32_encode(
    bm_gpu_circuit *ctx, void *cb_ptr, void *g_x_buf, size_t g_x_off,
    void *g_y_buf, size_t g_y_off, void *g_tap_buf, size_t g_tap_off,
    void *v_tap_buf, size_t v_tap_off, void *i_load_buf, size_t i_load_off,
    void *c_node_buf, size_t c_node_off, void *v_prev_buf, size_t v_prev_off,
    void *v_prev2_buf, size_t v_prev2_off, void *v_out_buf, size_t v_out_off,
    void *summary_buf, size_t summary_off, const bm_circuit_pdn_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_pdn_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> gxb = (__bridge id<MTLBuffer>)g_x_buf;
        id<MTLBuffer> gyb = (__bridge id<MTLBuffer>)g_y_buf;
        id<MTLBuffer> gtb = (__bridge id<MTLBuffer>)g_tap_buf;
        id<MTLBuffer> vtb = (__bridge id<MTLBuffer>)v_tap_buf;
        id<MTLBuffer> ilb = (__bridge id<MTLBuffer>)i_load_buf;
        id<MTLBuffer> cnb = (__bridge id<MTLBuffer>)c_node_buf;
        id<MTLBuffer> vpb = (__bridge id<MTLBuffer>)v_prev_buf;
        id<MTLBuffer> vp2b = (__bridge id<MTLBuffer>)v_prev2_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t nb = (size_t)params->ny * (size_t)params->nx * 4u;
        const int is_tr = (params->dt > 0.0f);

        if (!check_range4(gxb, g_x_off, nb) ||
            !check_range4(gyb, g_y_off, nb) ||
            !check_range4(gtb, g_tap_off, nb) ||
            !check_range4(vtb, v_tap_off, nb) ||
            !check_range4(ilb, i_load_off, nb) ||
            !check_range4(vob, v_out_off, nb)) {
            return BM_ERR_ARG;
        }
        if (is_tr) {
            if (!check_range4(cnb, c_node_off, nb) ||
                !check_range4(vpb, v_prev_off, nb)) {
                return BM_ERR_ARG;
            }
            if (vp2b != nil && !check_range4(vp2b, v_prev2_off, nb)) {
                return BM_ERR_ARG;
            }
        } else {
            if (cnb != nil || vpb != nil || vp2b != nil) return BM_ERR_ARG;
        }
        if (sb != nil && !check_range4(sb, summary_off, 16u)) {
            return BM_ERR_ARG;
        }
        ckt_mtl_range outs[2] = {{vob, v_out_off, nb},
                                 {sb, summary_off, sb != nil ? 16u : 0u}};
        ckt_mtl_range ins[8] = {
            {gxb, g_x_off, nb},
            {gyb, g_y_off, nb},
            {gtb, g_tap_off, nb},
            {vtb, v_tap_off, nb},
            {ilb, i_load_off, nb},
            {cnb, c_node_off, cnb != nil ? nb : 0u},
            {vpb, v_prev_off, vpb != nil ? nb : 0u},
            {vp2b, v_prev2_off, vp2b != nil ? nb : 0u}};
        if (check_mtl_overlaps(outs, 2u, ins, 8u)) return BM_ERR_ARG;

        BmCktScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_pdn_solve_core(ctx, cb, sc, gxb, g_x_off, gyb, g_y_off, gtb,
                                   g_tap_off, vtb, v_tap_off, ilb, i_load_off,
                                   cnb, c_node_off, vpb, v_prev_off, vp2b,
                                   v_prev2_off, vob, v_out_off, sb, summary_off,
                                   params, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / CPU / AUTO / HETERO APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_circuit_device_eval_f32(
    bm_gpu_circuit *ctx, void *types_buf, void *voltages_buf, void *model_buf,
    void *out_buf, const bm_circuit_device_params *params,
    bm_circuit_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_device_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)types_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)voltages_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)model_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t n = params->n_dev;
        if (!check_range4(tb, 0u, n * 4u) || !check_range4(vb, 0u, n * 16u) ||
            !check_range4(mb, 0u, n * 32u) || !check_range4(ob, 0u, n * 32u)) {
            return BM_ERR_ARG;
        }
        ckt_mtl_range outs[1] = {{ob, 0u, n * 32u}};
        ckt_mtl_range ins[3] = {
            {tb, 0u, n * 4u}, {vb, 0u, n * 16u}, {mb, 0u, n * 32u}};
        if (check_mtl_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(tb) || is_private_buf(vb) ||
                             is_private_buf(mb) || is_private_buf(ob);
        if (any_priv && (ctx->mode == BM_CIRCUIT_CPU ||
                         ctx->mode == BM_CIRCUIT_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_circuit_mode mode = resolve_sync_mode(
            ctx->mode, any_priv, (uint64_t)n, 8192ull, 65536ull);
        if (mode == BM_CIRCUIT_CPU) {
            return bm_cpu_circuit_device_eval_f32(
                (const uint32_t *)tb.contents, (const float *)vb.contents,
                (const float *)mb.contents, (float *)ob.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (mode == BM_CIRCUIT_HETERO) {
            const uint64_t key =
                mix_key(params->n_dev, params->flags, params->threads, 1u);
            const double frac = hetero_choose_frac(
                ctx, CKT_OP_DEV, key, (double)params->n_dev, 0.72);
            const uint32_t split = choose_hetero_gpu_items(
                params->n_dev, frac, cacheline_step_u64(32u), 4u);
            if (split == 0u) {
                bm_status cst = bm_cpu_circuit_device_eval_f32(
                    (const uint32_t *)tb.contents, (const float *)vb.contents,
                    (const float *)mb.contents, (float *)ob.contents, params,
                    info);
                if (cst == BM_OK) {
                    hetero_record_cpu_fallback(ctx, CKT_OP_DEV, key);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }
            const int cal_wait = want_hetero_cal_wait(ctx, CKT_OP_DEV, key);
            const int need_ts = (info != NULL || cal_wait);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_device_eval_core(ctx, cb, ctx->sync_scratch, tb, 0u, vb,
                                         0u, mb, 0u, ob, 0u, nil, 0u, params,
                                         0u, split, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t wall0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            const uint64_t cpu0 = bm_cpu_now_ns();
            bm_status cst = bm_circuit_cpu_device_eval_range(
                (const uint32_t *)tb.contents, (const float *)vb.contents,
                (const float *)mb.contents, (float *)ob.contents, params, split,
                params->n_dev);
            const uint64_t cpu_ns = bm_cpu_now_ns() - cpu0;

            bm_status wst = BM_OK;
            double gns = 0.0;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    wst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                wst = wait_event_spin(ctx, sig);
                if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    wst = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - wall0;
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const gpu_ckt_state *gst_s =
                (const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE]
                    .contents;
            const bm_status fst = merge_err(state_to_status(gst_s), cst);
            if (fst == BM_OK) {
                const uint64_t gns_u = gns > 0.0 ? (uint64_t)gns : 0ull;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall_ns, gns_u, cpu_ns)
                        : 0ull;
                hetero_record(ctx, CKT_OP_DEV, key, (double)split,
                              (double)(params->n_dev - split), gns_u, cpu_ns,
                              lns, sig == 0ull);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (fst != BM_OK) return fst;
            if (info != NULL) {
                double rms = 0.0, pk = 0.0;
                bm_status sst = bm_circuit_stats_f32((const float *)ob.contents,
                                                     n * 8u, 0, &rms, &pk);
                if (sst != BM_OK) return sst;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = params->n_dev - split;
                info->output_rms = rms;
                info->output_peak = pk;
                info->gpu_ns = gns;
            }
            return BM_OK;
        }

        // Pure GPU execution.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_device_eval_core(ctx, cb, ctx->sync_scratch, tb, 0u, vb, 0u,
                                     mb, 0u, ob, 0u, nil, 0u, params, 0u,
                                     params->n_dev, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const gpu_ckt_state st_copy =
            *(const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        pthread_mutex_unlock(&ctx->lock);
        st = state_to_status(&st_copy);
        if (st != BM_OK) return st;
        if (info != NULL) {
            double rms = 0.0, pk = 0.0;
            st = state_extract_stats(&st_copy, n * 8u, &rms, &pk);
            if (st != BM_OK) return st;
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_dev;
            info->output_rms = rms;
            info->output_peak = pk;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_circuit_dc_solve_f32(
    bm_gpu_circuit *ctx, void *g_lin_buf, void *i_src_buf, void *nl_topo_buf,
    void *nl_params_buf, void *v_init_buf, void *v_out_buf,
    const bm_circuit_dc_params *params, bm_circuit_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_dc_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_lin_buf;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)i_src_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)nl_topo_buf;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)nl_params_buf;
        id<MTLBuffer> vib = (__bridge id<MTLBuffer>)v_init_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)v_out_buf;
        const size_t nc = params->n_ckt, n = params->n_mna;
        const size_t gbytes = nc * n * n * 4u;
        const size_t vbytes = nc * n * 4u;
        const size_t tbytes =
            ((params->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u
                 ? (size_t)params->n_nl
                 : nc * params->n_nl) *
            sizeof(bm_circuit_nl_topo);
        const size_t pbytes = nc * params->n_nl * 32u;

        if (!check_range4(gb, 0u, gbytes) || !check_range4(ib, 0u, vbytes) ||
            !check_range4(vob, 0u, vbytes)) {
            return BM_ERR_ARG;
        }
        if (params->n_nl > 0u &&
            (!check_range4(tb, 0u, tbytes) || !check_range4(pb, 0u, pbytes))) {
            return BM_ERR_ARG;
        }
        if (vib != nil && !check_range4(vib, 0u, vbytes)) return BM_ERR_ARG;
        ckt_mtl_range outs[1] = {{vob, 0u, vbytes}};
        ckt_mtl_range ins[5] = {
            {gb, 0u, gbytes},
            {ib, 0u, vbytes},
            {params->n_nl > 0u ? tb : nil, 0u,
             params->n_nl > 0u ? tbytes : 0u},
            {params->n_nl > 0u ? pb : nil, 0u,
             params->n_nl > 0u ? pbytes : 0u},
            {vib, 0u, vib != nil ? vbytes : 0u}};
        if (check_mtl_overlaps(outs, 1u, ins, 5u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(gb) || is_private_buf(ib) || is_private_buf(vob) ||
            (params->n_nl > 0u && (is_private_buf(tb) || is_private_buf(pb))) ||
            is_private_buf(vib);
        if (any_priv && (ctx->mode == BM_CIRCUIT_CPU ||
                         ctx->mode == BM_CIRCUIT_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)nc * n * n;
        const bm_circuit_mode mode = resolve_sync_mode(
            ctx->mode, any_priv, work, 65536ull, 262144ull);
        if (mode == BM_CIRCUIT_CPU) {
            return bm_cpu_circuit_dc_solve_f32(
                (const float *)gb.contents, (const float *)ib.contents,
                params->n_nl > 0u ? (const bm_circuit_nl_topo *)tb.contents
                                  : NULL,
                params->n_nl > 0u ? (const float *)pb.contents : NULL,
                vib != nil ? (const float *)vib.contents : NULL,
                (float *)vob.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (mode == BM_CIRCUIT_HETERO) {
            const uint64_t key = mix_key(
                params->n_ckt, params->n_mna, params->n_nl,
                ((uint64_t)params->max_iters << 16) | params->flags);
            const double frac = hetero_choose_frac(
                ctx, CKT_OP_DC, key, (double)params->n_ckt, 0.72);
            const uint32_t split = choose_hetero_gpu_items(
                params->n_ckt, frac, cacheline_step_u64(n * 4u), 1u);
            if (split == 0u) {
                bm_status cst = bm_cpu_circuit_dc_solve_f32(
                    (const float *)gb.contents, (const float *)ib.contents,
                    params->n_nl > 0u ? (const bm_circuit_nl_topo *)tb.contents
                                      : NULL,
                    params->n_nl > 0u ? (const float *)pb.contents : NULL,
                    vib != nil ? (const float *)vib.contents : NULL,
                    (float *)vob.contents, params, info);
                if (cst == BM_OK) {
                    hetero_record_cpu_fallback(ctx, CKT_OP_DC, key);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }
            const int cal_wait = want_hetero_cal_wait(ctx, CKT_OP_DC, key);
            const int need_ts = (info != NULL || cal_wait);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_dc_solve_core(
                ctx, cb, ctx->sync_scratch, gb, 0u, ib, 0u,
                params->n_nl > 0u ? tb : nil, 0u, params->n_nl > 0u ? pb : nil,
                0u, vib, 0u, vob, 0u, nil, 0u, params, 0u, split, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t wall0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            const uint64_t cpu0 = bm_cpu_now_ns();
            uint32_t c_max_it = 0u, c_conv = 0u, c_tot_it = 0u;
            double c_max_res = 0.0;
            bm_status cst = bm_circuit_cpu_dc_solve_range(
                (const float *)gb.contents, (const float *)ib.contents,
                params->n_nl > 0u ? (const bm_circuit_nl_topo *)tb.contents
                                  : NULL,
                params->n_nl > 0u ? (const float *)pb.contents : NULL,
                vib != nil ? (const float *)vib.contents : NULL,
                (float *)vob.contents, params, split, params->n_ckt, &c_max_it,
                &c_conv, &c_tot_it, &c_max_res);
            const uint64_t cpu_ns = bm_cpu_now_ns() - cpu0;

            bm_status wst = BM_OK;
            double gns = 0.0;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    wst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                wst = wait_event_spin(ctx, sig);
                if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    wst = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - wall0;
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const gpu_ckt_state gst_copy =
                *(const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE]
                     .contents;
            const bm_status fst = merge_err(state_to_status(&gst_copy), cst);
            if (fst == BM_OK) {
                const uint64_t gns_u = gns > 0.0 ? (uint64_t)gns : 0ull;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall_ns, gns_u, cpu_ns)
                        : 0ull;
                hetero_record(ctx, CKT_OP_DC, key, (double)split,
                              (double)(params->n_ckt - split), gns_u, cpu_ns,
                              lns, sig == 0ull);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (fst != BM_OK) return fst;
            if (info != NULL) {
                double rms = 0.0, pk = 0.0;
                bm_status sst = bm_circuit_stats_f32(
                    (const float *)vob.contents, nc * n, 0, &rms, &pk);
                if (sst != BM_OK) return sst;
                float g_res_f = 0.0f;
                memcpy(&g_res_f, &gst_copy.max_res_bits, sizeof g_res_f);
                const double mres =
                    fmax((double)g_res_f, c_max_res);
                if (!isfinite(mres)) return BM_ERR_NONFINITE;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = params->n_ckt - split;
                info->iters_used =
                    gst_copy.iters > c_max_it ? gst_copy.iters : c_max_it;
                info->converged_count = gst_copy.conv + c_conv;
                info->total_nr_iters = gst_copy.tot_nr + c_tot_it;
                info->final_rel_res = mres;
                info->output_rms = rms;
                info->output_peak = pk;
                info->gpu_ns = gns;
            }
            return BM_OK;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_dc_solve_core(ctx, cb, ctx->sync_scratch, gb, 0u, ib, 0u,
                                  params->n_nl > 0u ? tb : nil, 0u,
                                  params->n_nl > 0u ? pb : nil, 0u, vib, 0u,
                                  vob, 0u, nil, 0u, params, 0u, params->n_ckt,
                                  info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const gpu_ckt_state st_copy =
            *(const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        pthread_mutex_unlock(&ctx->lock);
        st = state_to_status(&st_copy);
        if (st != BM_OK) return st;
        if (info != NULL) {
            double rms = 0.0, pk = 0.0;
            st = state_extract_stats(&st_copy, nc * n, &rms, &pk);
            if (st != BM_OK) return st;
            float g_res_f = 0.0f;
            memcpy(&g_res_f, &st_copy.max_res_bits, sizeof g_res_f);
            if (!isfinite(g_res_f)) return BM_ERR_NONFINITE;
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_ckt;
            info->iters_used = st_copy.iters;
            info->converged_count = st_copy.conv;
            info->total_nr_iters = st_copy.tot_nr;
            info->final_rel_res = (double)g_res_f;
            info->output_rms = rms;
            info->output_peak = pk;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_circuit_transient_f32(
    bm_gpu_circuit *ctx, void *g_lin_buf, void *c_mat_buf, void *u_dc_buf,
    void *u_ac_buf, void *nl_topo_buf, void *nl_params_buf, void *x0_buf,
    void *x_out_buf, void *probe_out_buf,
    const bm_circuit_transient_params *params, bm_circuit_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_transient_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_lin_buf;
        id<MTLBuffer> cb_m = (__bridge id<MTLBuffer>)c_mat_buf;
        id<MTLBuffer> udb = (__bridge id<MTLBuffer>)u_dc_buf;
        id<MTLBuffer> uab = (__bridge id<MTLBuffer>)u_ac_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)nl_topo_buf;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)nl_params_buf;
        id<MTLBuffer> x0b = (__bridge id<MTLBuffer>)x0_buf;
        id<MTLBuffer> xob = (__bridge id<MTLBuffer>)x_out_buf;
        id<MTLBuffer> prb = (__bridge id<MTLBuffer>)probe_out_buf;
        const size_t nc = params->n_ckt, n = params->n_mna;
        const size_t gbytes = nc * n * n * 4u;
        const size_t xbytes = nc * n * 4u;
        const size_t prbytes = nc * params->n_steps * 4u;
        const size_t tbytes =
            ((params->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u
                 ? (size_t)params->n_nl
                 : nc * params->n_nl) *
            sizeof(bm_circuit_nl_topo);
        const size_t pbytes = nc * params->n_nl * 32u;

        if (!check_range4(gb, 0u, gbytes) || !check_range4(cb_m, 0u, gbytes) ||
            !check_range4(udb, 0u, xbytes) || !check_range4(x0b, 0u, xbytes) ||
            !check_range4(xob, 0u, xbytes)) {
            return BM_ERR_ARG;
        }
        if (uab != nil && !check_range4(uab, 0u, xbytes)) return BM_ERR_ARG;
        if (params->n_nl > 0u &&
            (!check_range4(tb, 0u, tbytes) || !check_range4(pb, 0u, pbytes))) {
            return BM_ERR_ARG;
        }
        if (prb != nil && !check_range4(prb, 0u, prbytes)) return BM_ERR_ARG;
        ckt_mtl_range outs[2] = {{xob, 0u, xbytes},
                                 {prb, 0u, prb != nil ? prbytes : 0u}};
        ckt_mtl_range ins[7] = {
            {gb, 0u, gbytes},
            {cb_m, 0u, gbytes},
            {udb, 0u, xbytes},
            {uab, 0u, uab != nil ? xbytes : 0u},
            {params->n_nl > 0u ? tb : nil, 0u,
             params->n_nl > 0u ? tbytes : 0u},
            {params->n_nl > 0u ? pb : nil, 0u,
             params->n_nl > 0u ? pbytes : 0u},
            {x0b, 0u, xbytes}};
        if (check_mtl_overlaps(outs, 2u, ins, 7u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(gb) || is_private_buf(cb_m) || is_private_buf(udb) ||
            is_private_buf(uab) || is_private_buf(x0b) || is_private_buf(xob) ||
            is_private_buf(prb) ||
            (params->n_nl > 0u && (is_private_buf(tb) || is_private_buf(pb)));
        if (any_priv && (ctx->mode == BM_CIRCUIT_CPU ||
                         ctx->mode == BM_CIRCUIT_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)nc * n * n * params->n_steps;
        const bm_circuit_mode mode = resolve_sync_mode(
            ctx->mode, any_priv, work, 131072ull, 2097152ull);
        if (mode == BM_CIRCUIT_CPU) {
            return bm_cpu_circuit_transient_f32(
                (const float *)gb.contents, (const float *)cb_m.contents,
                (const float *)udb.contents,
                uab != nil ? (const float *)uab.contents : NULL,
                params->n_nl > 0u ? (const bm_circuit_nl_topo *)tb.contents
                                  : NULL,
                params->n_nl > 0u ? (const float *)pb.contents : NULL,
                (const float *)x0b.contents, (float *)xob.contents,
                prb != nil ? (float *)prb.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (mode == BM_CIRCUIT_HETERO) {
            const uint64_t key = mix_key(
                params->n_ckt, params->n_mna,
                ((uint64_t)params->n_nl << 32) | params->n_steps,
                ((uint64_t)params->integrator << 32) |
                    ((uint64_t)(uab != nil) << 16) | params->flags);
            const double frac = hetero_choose_frac(
                ctx, CKT_OP_TR, key, (double)params->n_ckt, 0.78);
            const uint64_t step = lcm_u64(
                cacheline_step_u64(n * 4u),
                prb != nil ? cacheline_step_u64((uint64_t)params->n_steps * 4u)
                           : 1ull);
            const uint32_t split =
                choose_hetero_gpu_items(params->n_ckt, frac, step, 1u);
            if (split == 0u) {
                bm_status cst = bm_cpu_circuit_transient_f32(
                    (const float *)gb.contents, (const float *)cb_m.contents,
                    (const float *)udb.contents,
                    uab != nil ? (const float *)uab.contents : NULL,
                    params->n_nl > 0u ? (const bm_circuit_nl_topo *)tb.contents
                                      : NULL,
                    params->n_nl > 0u ? (const float *)pb.contents : NULL,
                    (const float *)x0b.contents, (float *)xob.contents,
                    prb != nil ? (float *)prb.contents : NULL, params, info);
                if (cst == BM_OK) {
                    hetero_record_cpu_fallback(ctx, CKT_OP_TR, key);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }
            const int cal_wait = want_hetero_cal_wait(ctx, CKT_OP_TR, key);
            const int need_ts = (info != NULL || cal_wait);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_transient_core(
                ctx, cb, ctx->sync_scratch, gb, 0u, cb_m, 0u, udb, 0u, uab, 0u,
                params->n_nl > 0u ? tb : nil, 0u, params->n_nl > 0u ? pb : nil,
                0u, x0b, 0u, xob, 0u, prb, 0u, nil, 0u, params, 0u, split, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t wall0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            const uint64_t cpu0 = bm_cpu_now_ns();
            uint32_t c_max_it = 0u, c_conv = 0u, c_tot_it = 0u;
            bm_status cst = bm_circuit_cpu_transient_range(
                (const float *)gb.contents, (const float *)cb_m.contents,
                (const float *)udb.contents,
                uab != nil ? (const float *)uab.contents : NULL,
                params->n_nl > 0u ? (const bm_circuit_nl_topo *)tb.contents
                                  : NULL,
                params->n_nl > 0u ? (const float *)pb.contents : NULL,
                (const float *)x0b.contents, (float *)xob.contents,
                prb != nil ? (float *)prb.contents : NULL, params, split,
                params->n_ckt, &c_max_it, &c_conv, &c_tot_it);
            const uint64_t cpu_ns = bm_cpu_now_ns() - cpu0;

            bm_status wst = BM_OK;
            double gns = 0.0;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    wst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                wst = wait_event_spin(ctx, sig);
                if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    wst = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - wall0;
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const gpu_ckt_state gst_copy =
                *(const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE]
                     .contents;
            const bm_status fst = merge_err(state_to_status(&gst_copy), cst);
            if (fst == BM_OK) {
                const uint64_t gns_u = gns > 0.0 ? (uint64_t)gns : 0ull;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall_ns, gns_u, cpu_ns)
                        : 0ull;
                hetero_record(ctx, CKT_OP_TR, key, (double)split,
                              (double)(params->n_ckt - split), gns_u, cpu_ns,
                              lns, sig == 0ull);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (fst != BM_OK) return fst;
            if (info != NULL) {
                double rms = 0.0, pk = 0.0;
                bm_status sst = bm_circuit_stats_f32(
                    (const float *)xob.contents, nc * n, 0, &rms, &pk);
                if (sst != BM_OK) return sst;
                if (prb != nil) {
                    sst = bm_circuit_stats_f32((const float *)prb.contents,
                                               nc * params->n_steps, 0, NULL,
                                               NULL);
                    if (sst != BM_OK) return sst;
                }
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = params->n_ckt - split;
                info->iters_used =
                    gst_copy.iters > c_max_it ? gst_copy.iters : c_max_it;
                info->converged_count = gst_copy.conv + c_conv;
                info->total_nr_iters = gst_copy.tot_nr + c_tot_it;
                info->output_rms = rms;
                info->output_peak = pk;
                info->gpu_ns = gns;
            }
            return BM_OK;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_transient_core(ctx, cb, ctx->sync_scratch, gb, 0u, cb_m, 0u,
                                   udb, 0u, uab, 0u,
                                   params->n_nl > 0u ? tb : nil, 0u,
                                   params->n_nl > 0u ? pb : nil, 0u, x0b, 0u,
                                   xob, 0u, prb, 0u, nil, 0u, params, 0u,
                                   params->n_ckt, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const gpu_ckt_state st_copy =
            *(const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        pthread_mutex_unlock(&ctx->lock);
        st = state_to_status(&st_copy);
        if (st != BM_OK) return st;
        if (info != NULL) {
            double rms = 0.0, pk = 0.0;
            st = state_extract_stats(&st_copy, nc * n, &rms, &pk);
            if (st != BM_OK) return st;
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_ckt;
            info->iters_used = st_copy.iters;
            info->converged_count = st_copy.conv;
            info->total_nr_iters = st_copy.tot_nr;
            info->output_rms = rms;
            info->output_peak = pk;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_circuit_ac_sweep_f32(
    bm_gpu_circuit *ctx, void *g_mat_buf, void *c_mat_buf, void *i_rhs_buf,
    void *freqs_buf, void *v_out_buf, void *bode_out_buf,
    const bm_circuit_ac_params *params, bm_circuit_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_ac_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_mat_buf;
        id<MTLBuffer> cb_m = (__bridge id<MTLBuffer>)c_mat_buf;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)i_rhs_buf;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)freqs_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> bob = (__bridge id<MTLBuffer>)bode_out_buf;
        const size_t nc = params->n_ckt, nf = params->n_freq, n = params->n_mna;
        const size_t gbytes = nc * n * n * 4u;
        const size_t ibytes = nc * n * 8u;
        const size_t fbytes = nf * 4u;
        const size_t vbytes = nc * nf * n * 8u;
        const size_t bbytes = nc * nf * 8u;

        if (!check_range4(gb, 0u, gbytes) || !check_range4(cb_m, 0u, gbytes) ||
            !check_range4(ib, 0u, ibytes) || !check_range4(fb, 0u, fbytes) ||
            !check_range4(vob, 0u, vbytes)) {
            return BM_ERR_ARG;
        }
        if (bob != nil && !check_range4(bob, 0u, bbytes)) return BM_ERR_ARG;
        ckt_mtl_range outs[2] = {{vob, 0u, vbytes},
                                 {bob, 0u, bob != nil ? bbytes : 0u}};
        ckt_mtl_range ins[4] = {{gb, 0u, gbytes},
                                {cb_m, 0u, gbytes},
                                {ib, 0u, ibytes},
                                {fb, 0u, fbytes}};
        if (check_mtl_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(gb) || is_private_buf(cb_m) ||
                             is_private_buf(ib) || is_private_buf(fb) ||
                             is_private_buf(vob) || is_private_buf(bob);
        if (any_priv && (ctx->mode == BM_CIRCUIT_CPU ||
                         ctx->mode == BM_CIRCUIT_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint64_t tot_pts = (uint64_t)nc * nf;
        const bm_circuit_mode mode = resolve_sync_mode(
            ctx->mode, any_priv, tot_pts * n * n, 65536ull, 262144ull);
        if (mode == BM_CIRCUIT_CPU) {
            return bm_cpu_circuit_ac_sweep_f32(
                (const float *)gb.contents, (const float *)cb_m.contents,
                (const float *)ib.contents, (const float *)fb.contents,
                (float *)vob.contents,
                bob != nil ? (float *)bob.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (mode == BM_CIRCUIT_HETERO) {
            const int unwrap =
                (bob != nil && (params->flags & BM_CIRCUIT_FLAG_UNWRAP_PHASE) != 0u);
            const int split_by_ckt = (params->n_ckt >= 2u || unwrap);
            const uint64_t key =
                mix_key(params->n_ckt, params->n_freq, params->n_mna,
                        ((uint64_t)(bob != nil) << 16) | params->flags);
            const double frac = hetero_choose_frac(
                ctx, CKT_OP_AC, key, (double)tot_pts, 0.72);
            uint32_t split = 0u;
            if (split_by_ckt) {
                const uint64_t step = lcm_u64(
                    cacheline_step_u64((uint64_t)nf * n * 8u),
                    bob != nil ? cacheline_step_u64((uint64_t)nf * 8u) : 1ull);
                split = choose_hetero_gpu_items(params->n_ckt, frac, step, 1u);
            } else {
                const uint64_t step = lcm_u64(
                    cacheline_step_u64((uint64_t)n * 8u),
                    bob != nil ? cacheline_step_u64(8u) : 1ull);
                split = choose_hetero_gpu_items(params->n_freq, frac, step, 1u);
            }
            if (split == 0u) {
                bm_status cst = bm_cpu_circuit_ac_sweep_f32(
                    (const float *)gb.contents, (const float *)cb_m.contents,
                    (const float *)ib.contents, (const float *)fb.contents,
                    (float *)vob.contents,
                    bob != nil ? (float *)bob.contents : NULL, params, info);
                if (cst == BM_OK) {
                    hetero_record_cpu_fallback(ctx, CKT_OP_AC, key);
                }
                pthread_mutex_unlock(&ctx->lock);
                return cst;
            }
            const int cal_wait = want_hetero_cal_wait(ctx, CKT_OP_AC, key);
            const int need_ts = (info != NULL || cal_wait);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            if (split_by_ckt) {
                st = encode_ac_sweep_core(ctx, cb, ctx->sync_scratch, gb, 0u,
                                          cb_m, 0u, ib, 0u, fb, 0u, vob, 0u,
                                          bob, 0u, nil, 0u, params, 0u, split,
                                          0u, params->n_freq, 0);
            } else {
                st = encode_ac_sweep_core(ctx, cb, ctx->sync_scratch, gb, 0u,
                                          cb_m, 0u, ib, 0u, fb, 0u, vob, 0u,
                                          bob, 0u, nil, 0u, params, 0u,
                                          params->n_ckt, 0u, split, 0);
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t wall0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            const uint64_t cpu0 = bm_cpu_now_ns();
            bm_status cst;
            if (split_by_ckt) {
                cst = bm_circuit_cpu_ac_sweep_range(
                    (const float *)gb.contents, (const float *)cb_m.contents,
                    (const float *)ib.contents, (const float *)fb.contents,
                    (float *)vob.contents,
                    bob != nil ? (float *)bob.contents : NULL, params, split,
                    params->n_ckt, 0u, params->n_freq);
            } else {
                cst = bm_circuit_cpu_ac_sweep_range(
                    (const float *)gb.contents, (const float *)cb_m.contents,
                    (const float *)ib.contents, (const float *)fb.contents,
                    (float *)vob.contents,
                    bob != nil ? (float *)bob.contents : NULL, params, 0u,
                    params->n_ckt, split, params->n_freq);
            }
            const uint64_t cpu_ns = bm_cpu_now_ns() - cpu0;

            bm_status wst = BM_OK;
            double gns = 0.0;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    wst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                wst = wait_event_spin(ctx, sig);
                if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    wst = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - wall0;
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const gpu_ckt_state *gst_s =
                (const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE]
                    .contents;
            const bm_status fst = merge_err(state_to_status(gst_s), cst);
            const uint32_t gpu_pts =
                split_by_ckt ? (split * params->n_freq)
                             : (params->n_ckt * split);
            const uint32_t cpu_pts = (uint32_t)tot_pts - gpu_pts;
            if (fst == BM_OK) {
                const uint64_t gns_u = gns > 0.0 ? (uint64_t)gns : 0ull;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(cb, wall_ns, gns_u, cpu_ns)
                        : 0ull;
                hetero_record(ctx, CKT_OP_AC, key, (double)gpu_pts,
                              (double)cpu_pts, gns_u, cpu_ns, lns, sig == 0ull);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (fst != BM_OK) return fst;
            if (info != NULL) {
                double rms = 0.0, pk = 0.0;
                bm_status sst = bm_circuit_stats_f32(
                    (const float *)vob.contents, nc * nf * n, 1, &rms, &pk);
                if (sst != BM_OK) return sst;
                if (bob != nil) {
                    sst = bm_circuit_stats_f32((const float *)bob.contents,
                                               nc * nf * 2u, 0, NULL, NULL);
                    if (sst != BM_OK) return sst;
                }
                memset(info, 0, sizeof *info);
                info->gpu_items = gpu_pts;
                info->cpu_items = cpu_pts;
                info->output_rms = rms;
                info->output_peak = pk;
                info->gpu_ns = gns;
            }
            return BM_OK;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ac_sweep_core(ctx, cb, ctx->sync_scratch, gb, 0u, cb_m, 0u,
                                  ib, 0u, fb, 0u, vob, 0u, bob, 0u, nil, 0u,
                                  params, 0u, params->n_ckt, 0u, params->n_freq,
                                  info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const gpu_ckt_state st_copy =
            *(const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        pthread_mutex_unlock(&ctx->lock);
        st = state_to_status(&st_copy);
        if (st != BM_OK) return st;
        if (info != NULL) {
            double rms = 0.0, pk = 0.0;
            st = state_extract_stats(&st_copy, nc * nf * n, &rms, &pk);
            if (st != BM_OK) return st;
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)tot_pts;
            info->output_rms = rms;
            info->output_peak = pk;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_circuit_pdn_solve_f32(
    bm_gpu_circuit *ctx, void *g_x_buf, void *g_y_buf, void *g_tap_buf,
    void *v_tap_buf, void *i_load_buf, void *c_node_buf, void *v_prev_buf,
    void *v_prev2_buf, void *v_out_buf, const bm_circuit_pdn_params *params,
    bm_circuit_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_circuit_pdn_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> gxb = (__bridge id<MTLBuffer>)g_x_buf;
        id<MTLBuffer> gyb = (__bridge id<MTLBuffer>)g_y_buf;
        id<MTLBuffer> gtb = (__bridge id<MTLBuffer>)g_tap_buf;
        id<MTLBuffer> vtb = (__bridge id<MTLBuffer>)v_tap_buf;
        id<MTLBuffer> ilb = (__bridge id<MTLBuffer>)i_load_buf;
        id<MTLBuffer> cnb = (__bridge id<MTLBuffer>)c_node_buf;
        id<MTLBuffer> vpb = (__bridge id<MTLBuffer>)v_prev_buf;
        id<MTLBuffer> vp2b = (__bridge id<MTLBuffer>)v_prev2_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)v_out_buf;
        const size_t n = (size_t)params->ny * (size_t)params->nx;
        const size_t nb = n * 4u;
        const int is_tr = (params->dt > 0.0f);

        if (!check_range4(gxb, 0u, nb) || !check_range4(gyb, 0u, nb) ||
            !check_range4(gtb, 0u, nb) || !check_range4(vtb, 0u, nb) ||
            !check_range4(ilb, 0u, nb) || !check_range4(vob, 0u, nb)) {
            return BM_ERR_ARG;
        }
        if (is_tr) {
            if (!check_range4(cnb, 0u, nb) || !check_range4(vpb, 0u, nb)) {
                return BM_ERR_ARG;
            }
            if (vp2b != nil && !check_range4(vp2b, 0u, nb)) return BM_ERR_ARG;
        } else {
            if (cnb != nil || vpb != nil || vp2b != nil) return BM_ERR_ARG;
        }
        ckt_mtl_range outs[1] = {{vob, 0u, nb}};
        ckt_mtl_range ins[8] = {
            {gxb, 0u, nb},
            {gyb, 0u, nb},
            {gtb, 0u, nb},
            {vtb, 0u, nb},
            {ilb, 0u, nb},
            {cnb, 0u, cnb != nil ? nb : 0u},
            {vpb, 0u, vpb != nil ? nb : 0u},
            {vp2b, 0u, vp2b != nil ? nb : 0u}};
        if (check_mtl_overlaps(outs, 1u, ins, 8u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(gxb) || is_private_buf(gyb) || is_private_buf(gtb) ||
            is_private_buf(vtb) || is_private_buf(ilb) || is_private_buf(cnb) ||
            is_private_buf(vpb) || is_private_buf(vp2b) || is_private_buf(vob);
        if (any_priv && (ctx->mode == BM_CIRCUIT_CPU ||
                         ctx->mode == BM_CIRCUIT_HETERO)) {
            return BM_ERR_ARG;
        }
        if (ctx->mode == BM_CIRCUIT_CPU ||
            (ctx->mode == BM_CIRCUIT_AUTO && !any_priv && n < 4096u)) {
            return bm_cpu_circuit_pdn_solve_f32(
                (const float *)gxb.contents, (const float *)gyb.contents,
                (const float *)gtb.contents, (const float *)vtb.contents,
                (const float *)ilb.contents,
                cnb != nil ? (const float *)cnb.contents : NULL,
                vpb != nil ? (const float *)vpb.contents : NULL,
                vp2b != nil ? (const float *)vp2b.contents : NULL,
                (float *)vob.contents, params, info);
        }

        // PDN PCG executes on GPU inside one command buffer.
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_pdn_solve_core(ctx, cb, ctx->sync_scratch, gxb, 0u, gyb, 0u,
                                   gtb, 0u, vtb, 0u, ilb, 0u, cnb, 0u, vpb, 0u,
                                   vp2b, 0u, vob, 0u, nil, 0u, params,
                                   info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const gpu_ckt_state st_copy =
            *(const gpu_ckt_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        pthread_mutex_unlock(&ctx->lock);
        st = state_to_status(&st_copy);
        if (st != BM_OK) return st;
        if (info != NULL) {
            double rms = 0.0, pk = 0.0;
            st = state_extract_stats(&st_copy, n, &rms, &pk);
            if (st != BM_OK) return st;
            const double b2 = (double)st_copy.b2_hi + (double)st_copy.b2_lo;
            const double r2 = (double)st_copy.r2_hi + (double)st_copy.r2_lo;
            const double frel = (st_copy.b_nz != 0u && b2 > 0.0)
                                    ? sqrt(fmax(r2, 0.0) / b2)
                                    : 0.0;
            if (!isfinite(frel)) return BM_ERR_NONFINITE;
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)n;
            info->iters_used = st_copy.iters;
            info->converged_count = st_copy.conv;
            info->final_rel_res = frel;
            info->output_rms = rms;
            info->output_peak = pk;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}
