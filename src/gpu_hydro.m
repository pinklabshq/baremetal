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

#include <baremetal/hydro.h>
#include <baremetal/timing.h>

#define HYD_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_hydro.c for zero-copy concurrent HETERO
HYD_HIDDEN uint32_t bm_hydro_pcores(void);
HYD_HIDDEN bm_status bm_hydro_cpu_saint_venant_range(
    const float *y_in, const float *q_in, const float *reach_cfg_in,
    const float *s0_in, const float *manning_in, const float *b_width_in,
    const float *q_up_series_in, float *y_out, float *q_out,
    float *reach_stats_out, const bm_hydro_saint_venant_params *params,
    uint32_t r0, uint32_t r1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
HYD_HIDDEN bm_status bm_hydro_cpu_richards_range(
    const float *psi_in, const float *soil_cfg_in, const float *root_sink_in,
    float *psi_out, float *theta_out, float *col_balance_out,
    const bm_hydro_richards_params *params, uint32_t c0, uint32_t c1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *it_out);
HYD_HIDDEN bm_status bm_hydro_cpu_runoff_range(
    const float *precip_in, const float *temp_in, const float *basin_cfg_in,
    float *q_out, float *runoff_out, float *swe_out, float *basin_stats_out,
    const bm_hydro_runoff_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);

#define HYD_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define HYD_POOL_KEEP 8u
#define HYD_SCRATCH_BUFS 12u
#define HYD_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define HYD_SUM_BYTES ((size_t)BM_HYDRO_SUMMARY_WORDS * sizeof(uint32_t))
#define HYD_ST_NONFINITE 1u
#define HYD_ST_RANGE 2u

#define HYD_HETERO_WINDOW 64u
#define HYD_HETERO_ALONE_TICK 32u
#define HYD_HETERO_MIN_FRAC 0.10
#define HYD_HETERO_MAX_FRAC 0.98
#define HYD_HETERO_HYSTERESIS 0.03
#define HYD_HETERO_RATE_ALPHA 0.50
#define HYD_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_hydro_mode m)
{
    return m >= BM_HYDRO_AUTO && m <= BM_HYDRO_HETERO;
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

typedef struct hyd_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} hyd_mtl_range;

static inline int mtl_ranges_overlap(hyd_mtl_range a, hyd_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const hyd_mtl_range *outs, size_t n_outs,
                              const hyd_mtl_range *ins, size_t n_ins)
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

static inline uint32_t red_blocks(uint32_t n)
{
    uint32_t b = div_up(n, 256u);
    return b > 1024u ? 1024u : (b < 1u ? 1u : b);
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
    if ((f & HYD_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & HYD_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct hyd_out_stride {
    bm_hydro_buf buf;
    uint64_t item_bytes;
} hyd_out_stride;

static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const hyd_out_stride *outs,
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

static inline const float *shared_f32_ro(bm_hydro_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_hydro_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// ---------------------------------------------------------------------------
// Host / Device Shared Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct HydroStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t reserved0;
    float total_val;
    float aux_val;
    float ssq_sc;
    float ssq_ss;
    float peak_val;
    float pad[7];
} HydroStatHost;

_Static_assert(sizeof(HydroStatHost) == 64u, "HydroStatHost must be 64 bytes");

typedef struct HydroSweP {
    uint32_t nx, ny, n_steps, mask;
    // mask bits: 1=outflow, 2=periodic, 4=rusanov, 8=has_manning, 16=has_rain,
    //            32=has_sum, 64=need_met
    uint32_t stage_mode, pad0, pad1, pad2;
    float dx, dy, dt, g;
    float manning_c, rain_c, h_dry, pad3;
} HydroSweP;

typedef struct HydroSvP {
    uint32_t r0, r1, n_cells, n_steps;
    uint32_t bc_mode, mask, step_cur, pad0;
    // mask bits: 1=first_order, 2=rusanov, 4=has_s0, 8=has_manning,
    //            16=has_b, 32=has_qup, 64=has_stats, 128=need_met
    float dx, dt, g, y_dry;
} HydroSvP;

typedef struct HydroRichP {
    uint32_t c0, c1, n_layers, n_steps;
    uint32_t max_picard, top_bc, bot_bc, mask;
    // mask bits: 1=geom_mean, 2=fixed_picard, 4=has_root, 8=has_bal, 16=need_met
    float dz, dt, tol, storage_ss;
} HydroRichP;

typedef struct HydroAqP {
    uint32_t nx, ny, n_iters, mask;
    // mask bits: 1=unconfined, 2=steady, 4=fixed_it, 8=has_zb, 16=has_w,
    //            32=has_bc, 64=has_riv, 128=has_qx, 256=has_qy,
    //            512=has_sum, 1024=need_met
    uint32_t color, pad0, pad1, pad2;
    float dx, dy, idx2, idy2;
    float s_dt, h_min_sat, omega, tol;
} HydroAqP;

typedef struct HydroRunP {
    uint32_t b0, b1, n_steps, mask;
    // mask bits: 1=var_mc, 2=inst_res, 4=has_runoff, 8=has_swe,
    //            16=has_stats, 32=need_met
    float dt_hr, pad0, pad1, pad2;
} HydroRunP;

typedef struct HydroSedP {
    uint32_t nx, ny, n_steps, mask;
    // mask bits: 1=periodic, 2=first_order, 4=van_leer, 8=has_qbx,
    //            16=has_qby, 32=has_sum, 64=need_met
    uint32_t stage_mode, pad0, pad1, pad2;
    float dx, dy, dt, d_long;
    float d_trans, alpha_l, alpha_t, k_decay;
    float decay_fac, om_por, beta_slope, h_dry;
    float n2, mpm_scale, sh_den, theta_crit;
} HydroSedP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 1:
// Common Status/SSQ Helpers + Pillar 1 (SWE2D) + Pillar 2 (Saint-Venant)
// ---------------------------------------------------------------------------

static NSString *hydro_metal_source_part1(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "\n"
        "struct HydroStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint reserved0;\n"
        "    float total_val;\n"
        "    float aux_val;\n"
        "    float ssq_sc;\n"
        "    float ssq_ss;\n"
        "    float peak_val;\n"
        "    float pad[7];\n"
        "};\n"
        "\n"
        "struct HydroSweP {\n"
        "    uint nx, ny, n_steps, mask;\n"
        "    uint stage_mode, pad0, pad1, pad2;\n"
        "    float dx, dy, dt, g;\n"
        "    float manning_c, rain_c, h_dry, pad3;\n"
        "};\n"
        "\n"
        "struct HydroSvP {\n"
        "    uint r0, r1, n_cells, n_steps;\n"
        "    uint bc_mode, mask, step_cur, pad0;\n"
        "    float dx, dt, g, y_dry;\n"
        "};\n"
        "\n"
        "static inline void hyd_set_st(device HydroStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline bool hyd_has_err(device HydroStat *st) {\n"
        "    return atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u;\n"
        "}\n"
        "static inline bool hyd_pos_ok(float x) {\n"
        "    return isfinite(x) && (x >= 1.17549435e-38f) && isfinite(1.0f / x);\n"
        "}\n"
        "static inline void hyd_ssq_add(thread float &sc, thread float &ss, float v) {\n"
        "    float av = fabs(v);\n"
        "    if (av == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
        "    else if (av <= sc) { float r = av / sc; ss += r * r; }\n"
        "    else { float r = sc / av; ss = 1.0f + ss * (r * r); sc = av; }\n"
        "}\n"
        "static inline void hyd_ssq_merge(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc <= sc) { float r = bsc / sc; ss += bss * (r * r); }\n"
        "    else { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "}\n"
        "static inline float hyd_cbrt_pos(float v) {\n"
        "    if (v <= 0.0f) return 0.0f;\n"
        "    float y = exp(log(v) * 0.3333333432674408f);\n"
        "    if (y > 0.0f && isfinite(y * y)) {\n"
        "        y = (2.0f * y + v / (y * y)) * 0.3333333432674408f;\n"
        "    }\n"
        "    return y;\n"
        "}\n"
        "static inline float hyd_hypot(float a, float b) {\n"
        "    float ax = fabs(a), ay = fabs(b);\n"
        "    float mx = fmax(ax, ay), mn = fmin(ax, ay);\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float r = mn / mx;\n"
        "    return mx * sqrt(1.0f + r * r);\n"
        "}\n"
        "static inline float hyd_minmod(float a, float b) {\n"
        "    if (a * b <= 0.0f) return 0.0f;\n"
        "    return fabs(a) < fabs(b) ? a : b;\n"
        "}\n"
        "\n"
        "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(device HydroStat *st [[buffer(0)]],\n"
        "                            device uint *out [[buffer(1)]],\n"
        "                            constant uint2 &meta [[buffer(2)]],\n"
        "                            uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float code = (sf & ST_NONFINITE) != 0u ? 1.0f : ((sf & ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
        "    float rms = (meta.y > 0u && st->ssq_sc > 0.0f && isfinite(st->ssq_sc) && isfinite(st->ssq_ss))\n"
        "                    ? st->ssq_sc * sqrt(st->ssq_ss / float(meta.y))\n"
        "                    : 0.0f;\n"
        "    out[0]  = as_type<uint>(sf == 0u ? st->total_val : 0.0f);\n"
        "    out[1]  = as_type<uint>(sf == 0u ? st->aux_val : 0.0f);\n"
        "    out[2]  = as_type<uint>(sf == 0u ? st->peak_val : 0.0f);\n"
        "    out[3]  = as_type<uint>(code);\n"
        "    out[4]  = meta.x;\n"
        "    out[5]  = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "    out[6]  = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    out[7]  = 0u;\n"
        "    out[8]  = as_type<uint>(sf == 0u ? st->ssq_sc : 0.0f);\n"
        "    out[9]  = as_type<uint>(sf == 0u ? st->ssq_ss : 0.0f);\n"
        "    out[10] = as_type<uint>(sf == 0u ? rms : 0.0f);\n"
        "    out[11] = sf;\n"
        "}\n"
        "\n"
        "kernel void k_reduce_batch_met(device const float *part [[buffer(0)]],\n"
        "                               device HydroStat *st [[buffer(1)]],\n"
        "                               constant uint4 &meta [[buffer(2)]],\n"
        "                               uint slid [[thread_index_in_simdgroup]]) {\n"
        "    uint skip = simd_broadcast(hyd_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    uint ntg = meta.x;\n"
        "    float tot = 0.0f, aux = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = slid; i < ntg; i += 32u) {\n"
        "        uint o = i * 5u;\n"
        "        tot += part[o + 0u];\n"
        "        float a = part[o + 1u]; if (a > aux) aux = a;\n"
        "        hyd_ssq_merge(sc, ss, part[o + 2u], part[o + 3u]);\n"
        "        float p = part[o + 4u]; if (p > pk) pk = p;\n"
        "    }\n"
        "    tot = simd_sum(tot);\n"
        "    aux = simd_max(aux);\n"
        "    pk  = simd_max(pk);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float bsc = simd_shuffle_down(sc, off);\n"
        "        float bss = simd_shuffle_down(ss, off);\n"
        "        hyd_ssq_merge(sc, ss, bsc, bss);\n"
        "    }\n"
        "    if (slid == 0u) {\n"
        "        st->total_val = tot;\n"
        "        st->aux_val   = aux;\n"
        "        st->ssq_sc    = sc;\n"
        "        st->ssq_ss    = ss;\n"
        "        st->peak_val  = pk;\n"
        "        if (meta.y > 0u) atomic_store_explicit(&st->max_iters, meta.y, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 1: 2D Well-Balanced Shallow-Water Flood Hydraulics (SWE2D)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline float3 swe_flux1d(float hL, float uL, float vL,\n"
        "                                float hR, float uR, float vR,\n"
        "                                float g, bool use_rus) {\n"
        "    if (hL <= 0.0f && hR <= 0.0f) return float3(0.0f);\n"
        "    float cL = hL > 0.0f ? sqrt(g * hL) : 0.0f;\n"
        "    float cR = hR > 0.0f ? sqrt(g * hR) : 0.0f;\n"
        "    float qL = hL * uL, qR = hR * uR;\n"
        "    float fl_q = qL * uL + 0.5f * g * hL * hL;\n"
        "    float fr_q = qR * uR + 0.5f * g * hR * hR;\n"
        "    if (use_rus) {\n"
        "        float smax = fmax(fabs(uL) + cL, fabs(uR) + cR);\n"
        "        return float3(\n"
        "            0.5f * (qL + qR) - 0.5f * smax * (hR - hL),\n"
        "            0.5f * (fl_q + fr_q) - 0.5f * smax * (qR - qL),\n"
        "            0.5f * (qL * vL + qR * vR) - 0.5f * smax * (hR * vR - hL * vL));\n"
        "    }\n"
        "    float sL, sR;\n"
        "    if (hL <= 0.0f) { sL = uR - 2.0f * cR; sR = uR + cR; }\n"
        "    else if (hR <= 0.0f) { sL = uL - cL; sR = uL + 2.0f * cL; }\n"
        "    else {\n"
        "        float us = 0.5f * (uL + uR) + cL - cR;\n"
        "        float cs = 0.5f * (cL + cR) + 0.25f * (uL - uR);\n"
        "        sL = fmin(uL - cL, us - cs);\n"
        "        sR = fmax(uR + cR, us + cs);\n"
        "    }\n"
        "    float fh, fq;\n"
        "    if (sL >= 0.0f) { fh = qL; fq = fl_q; }\n"
        "    else if (sR <= 0.0f) { fh = qR; fq = fr_q; }\n"
        "    else {\n"
        "        float ds = sR - sL;\n"
        "        fh = (sR * qL - sL * qR + sL * sR * (hR - hL)) / ds;\n"
        "        fq = (sR * fl_q - sL * fr_q + sL * sR * (qR - qL)) / ds;\n"
        "    }\n"
        "    return float3(fh, fq, fh >= 0.0f ? fh * vL : fh * vR);\n"
        "}\n"
        "\n"
        "kernel void k_swe_val_pack(\n"
        "    device const float *h_in [[buffer(0)]],\n"
        "    device const float *qx_in [[buffer(1)]],\n"
        "    device const float *qy_in [[buffer(2)]],\n"
        "    device const float *zb_in [[buffer(3)]],\n"
        "    device const float *mn_in [[buffer(4)]],\n"
        "    device const float *rn_in [[buffer(5)]],\n"
        "    device float4 *st0 [[buffer(6)]],\n"
        "    device float2 *aux [[buffer(7)]],\n"
        "    device float2 *red_part [[buffer(8)]],\n"
        "    device HydroStat *st [[buffer(9)]],\n"
        "    constant HydroSweP &p [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    uint n = p.nx * p.ny;\n"
        "    uint stride = nbg * 256u;\n"
        "    uint lerr = 0u;\n"
        "    float vsum = 0.0f, rsum = 0.0f;\n"
        "    bool has_m = (p.mask & 8u) != 0u;\n"
        "    bool has_r = (p.mask & 16u) != 0u;\n"
        "    for (uint i = bid * 256u + tid; i < n; i += stride) {\n"
        "        float hv = h_in[i], qx = qx_in[i], qy = qy_in[i], zv = zb_in[i];\n"
        "        float mv = has_m ? mn_in[i] : p.manning_c;\n"
        "        float rv = has_r ? rn_in[i] : p.rain_c;\n"
        "        if (!isfinite(hv) || !isfinite(qx) || !isfinite(qy) || !isfinite(zv) ||\n"
        "            !isfinite(mv) || !isfinite(rv)) {\n"
        "            lerr |= ST_NONFINITE;\n"
        "        } else if (hv < 0.0f || mv < 0.0f || (mv > 0.0f && !isfinite(mv * mv))) {\n"
        "            lerr |= ST_RANGE;\n"
        "        } else {\n"
        "            st0[i] = float4(hv, qx, qy, zv);\n"
        "            aux[i] = float2(mv, rv);\n"
        "            vsum += hv;\n"
        "            rsum += rv;\n"
        "        }\n"
        "    }\n"
        "    if (lerr != 0u) hyd_set_st(st, lerr);\n"
        "    threadgroup float sv[8], sr[8];\n"
        "    float vs = simd_sum(vsum), rs = simd_sum(rsum);\n"
        "    if ((tid & 31u) == 0u) { sv[tid >> 5u] = vs; sr[tid >> 5u] = rs; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float tv = 0.0f, tr = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) { tv += sv[k]; tr += sr[k]; }\n"
        "        red_part[bid] = float2(tv, tr);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_swe_init_fin(device const float2 *red_part [[buffer(0)]],\n"
        "                           device float2 *init_out [[buffer(1)]],\n"
        "                           device HydroStat *st [[buffer(2)]],\n"
        "                           constant uint &n_blks [[buffer(3)]],\n"
        "                           uint slid [[thread_index_in_simdgroup]]) {\n"
        "    uint skip = simd_broadcast(hyd_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    float tv = 0.0f, tr = 0.0f;\n"
        "    for (uint i = slid; i < n_blks; i += 32u) {\n"
        "        float2 v = red_part[i];\n"
        "        tv += v.x; tr += v.y;\n"
        "    }\n"
        "    tv = simd_sum(tv); tr = simd_sum(tr);\n"
        "    if (slid == 0u) init_out[0] = float2(tv, tr);\n"
        "}\n"
        "\n"
        "kernel void k_swe_stage(\n"
        "    device const float4 *src [[buffer(0)]],\n"
        "    device const float4 *base_st [[buffer(1)]],\n"
        "    device const float2 *aux [[buffer(2)]],\n"
        "    device float4 *dst [[buffer(3)]],\n"
        "    device HydroStat *st [[buffer(4)]],\n"
        "    constant HydroSweP &p [[buffer(5)]],\n"
        "    uint2 tid2 [[thread_position_in_threadgroup]],\n"
        "    uint2 bid2 [[threadgroup_position_in_grid]]) {\n"
        "    uint tid = tid2.y * 16u + tid2.x;\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = hyd_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    threadgroup float4 tile[18][18];\n"
        "    const int nx = int(p.nx), ny = int(p.ny);\n"
        "    const bool bc_out = (p.mask & 1u) != 0u;\n"
        "    const bool bc_per = (p.mask & 2u) != 0u;\n"
        "    const bool use_rus = (p.mask & 4u) != 0u;\n"
        "    int bx = int(bid2.x) * 16 - 1, by = int(bid2.y) * 16 - 1;\n"
        "    for (uint k = tid; k < 324u; k += 256u) {\n"
        "        uint ly = k / 18u, lx = k - ly * 18u;\n"
        "        int gx = bx + int(lx), gy = by + int(ly);\n"
        "        if (bc_per) {\n"
        "            if (gx < 0) gx += nx; else if (gx >= nx) gx -= nx;\n"
        "            if (gy < 0) gy += ny; else if (gy >= ny) gy -= ny;\n"
        "        } else {\n"
        "            gx = clamp(gx, 0, nx - 1);\n"
        "            gy = clamp(gy, 0, ny - 1);\n"
        "        }\n"
        "        tile[ly][lx] = src[uint(gy) * p.nx + uint(gx)];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint gx = bid2.x * 16u + tid2.x, gy = bid2.y * 16u + tid2.y;\n"
        "    if (gx >= p.nx || gy >= p.ny) return;\n"
        "    uint lx = tid2.x + 1u, ly = tid2.y + 1u;\n"
        "    float4 cC = tile[ly][lx];\n"
        "    float hC = cC.x, qxC = cC.y, qyC = cC.z, zC = cC.w;\n"
        "    float uC = hC > p.h_dry ? qxC / hC : 0.0f;\n"
        "    float vC = hC > p.h_dry ? qyC / hC : 0.0f;\n"
        "\n"
        "    // Left face\n"
        "    float4 cL = tile[ly][lx - 1u];\n"
        "    float hL = cL.x, uL = hL > p.h_dry ? cL.y / hL : 0.0f, vL = hL > p.h_dry ? cL.z / hL : 0.0f, zL = cL.w;\n"
        "    if (!bc_per && gx == 0u) { hL = hC; uL = bc_out ? uC : -uC; vL = vC; zL = zC; }\n"
        "    float z_xm = fmax(zL, zC);\n"
        "    float hL_xm = fmax(0.0f, hL + zL - z_xm), hC_xm = fmax(0.0f, hC + zC - z_xm);\n"
        "    float3 fL = swe_flux1d(hL_xm, uL, vL, hC_xm, uC, vC, p.g, use_rus);\n"
        "\n"
        "    // Right face\n"
        "    float4 cR = tile[ly][lx + 1u];\n"
        "    float hR = cR.x, uR = hR > p.h_dry ? cR.y / hR : 0.0f, vR = hR > p.h_dry ? cR.z / hR : 0.0f, zR = cR.w;\n"
        "    if (!bc_per && gx + 1u == p.nx) { hR = hC; uR = bc_out ? uC : -uC; vR = vC; zR = zC; }\n"
        "    float z_xp = fmax(zC, zR);\n"
        "    float hC_xp = fmax(0.0f, hC + zC - z_xp), hR_xp = fmax(0.0f, hR + zR - z_xp);\n"
        "    float3 fR = swe_flux1d(hC_xp, uC, vC, hR_xp, uR, vR, p.g, use_rus);\n"
        "\n"
        "    // Bottom face (swap u <-> v)\n"
        "    float4 cB = tile[ly - 1u][lx];\n"
        "    float hB = cB.x, uB = hB > p.h_dry ? cB.y / hB : 0.0f, vB = hB > p.h_dry ? cB.z / hB : 0.0f, zB = cB.w;\n"
        "    if (!bc_per && gy == 0u) { hB = hC; uB = uC; vB = bc_out ? vC : -vC; zB = zC; }\n"
        "    float z_ym = fmax(zB, zC);\n"
        "    float hB_ym = fmax(0.0f, hB + zB - z_ym), hC_ym = fmax(0.0f, hC + zC - z_ym);\n"
        "    float3 gB = swe_flux1d(hB_ym, vB, uB, hC_ym, vC, uC, p.g, use_rus);\n"
        "\n"
        "    // Top face\n"
        "    float4 cT = tile[ly + 1u][lx];\n"
        "    float hT = cT.x, uT = hT > p.h_dry ? cT.y / hT : 0.0f, vT = hT > p.h_dry ? cT.z / hT : 0.0f, zT = cT.w;\n"
        "    if (!bc_per && gy + 1u == p.ny) { hT = hC; uT = uC; vT = bc_out ? vC : -vC; zT = zC; }\n"
        "    float z_yp = fmax(zC, zT);\n"
        "    float hC_yp = fmax(0.0f, hC + zC - z_yp), hT_yp = fmax(0.0f, hT + zT - z_yp);\n"
        "    float3 gT = swe_flux1d(hC_yp, vC, uC, hT_yp, vT, uT, p.g, use_rus);\n"
        "\n"
        "    uint idx = gy * p.nx + gx;\n"
        "    float2 av = aux[idx];\n"
        "    float dtdx = p.dt / p.dx, dtdy = p.dt / p.dy, half_g = 0.5f * p.g;\n"
        "    float hn  = hC - dtdx * (fR.x - fL.x) - dtdy * (gT.x - gB.x) + p.dt * av.y;\n"
        "    float qxn = qxC - dtdx * ((fR.y - half_g * hC_xp * hC_xp) - (fL.y - half_g * hC_xm * hC_xm))\n"
        "                    - dtdy * (gT.z - gB.z);\n"
        "    float qyn = qyC - dtdy * ((gT.y - half_g * hC_yp * hC_yp) - (gB.y - half_g * hC_ym * hC_ym))\n"
        "                    - dtdx * (fR.z - fL.z);\n"
        "\n"
        "    if (!isfinite(hn) || !isfinite(qxn) || !isfinite(qyn)) {\n"
        "        hyd_set_st(st, ST_NONFINITE);\n"
        "        dst[idx] = float4(0.0f, 0.0f, 0.0f, zC);\n"
        "        return;\n"
        "    }\n"
        "    if (hn <= 0.0f) { hn = 0.0f; qxn = 0.0f; qyn = 0.0f; }\n"
        "    if (p.stage_mode == 2u) {\n"
        "        float4 b0 = base_st[idx];\n"
        "        hn = 0.5f * (b0.x + hn); qxn = 0.5f * (b0.y + qxn); qyn = 0.5f * (b0.z + qyn);\n"
        "        if (!isfinite(hn) || !isfinite(qxn) || !isfinite(qyn)) {\n"
        "            hyd_set_st(st, ST_NONFINITE);\n"
        "            dst[idx] = float4(0.0f, 0.0f, 0.0f, zC);\n"
        "            return;\n"
        "        }\n"
        "        if (hn <= 0.0f) { hn = 0.0f; qxn = 0.0f; qyn = 0.0f; }\n"
        "    }\n"
        "    if (p.stage_mode == 0u || p.stage_mode == 2u) {\n"
        "        if (hn <= p.h_dry) { qxn = 0.0f; qyn = 0.0f; }\n"
        "        else if (av.x > 0.0f) {\n"
        "            float sp = hyd_hypot(qxn, qyn) / hn;\n"
        "            float h43 = hn * hyd_cbrt_pos(hn);\n"
        "            float cf = (p.dt * p.g) * (av.x * av.x);\n"
        "            float gam = h43 > 0.0f ? (cf * sp) / h43 : INFINITY;\n"
        "            if (!isfinite(gam) || gam > 1.0e30f) { qxn = 0.0f; qyn = 0.0f; }\n"
        "            else if (gam > 0.0f) { float dn = 1.0f + gam; qxn /= dn; qyn /= dn; }\n"
        "        }\n"
        "    }\n"
        "    dst[idx] = float4(hn, qxn, qyn, zC);\n"
        "}\n"
        "\n"
        "kernel void k_swe_unpack_red(\n"
        "    device const float4 *st_fin [[buffer(0)]],\n"
        "    device float *h_out [[buffer(1)]],\n"
        "    device float *qx_out [[buffer(2)]],\n"
        "    device float *qy_out [[buffer(3)]],\n"
        "    device float *red_part [[buffer(4)]],\n"
        "    device HydroStat *st [[buffer(5)]],\n"
        "    constant HydroSweP &p [[buffer(6)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = hyd_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint n = p.nx * p.ny;\n"
        "    uint stride = nbg * 256u;\n"
        "    float vsum = 0.0f, hmx = 0.0f, spmx = 0.0f, frmx = 0.0f;\n"
        "    float sc = 0.0f, ss = 0.0f;\n"
        "    uint wcnt = 0u;\n"
        "    bool want_r = (p.mask & (32u | 64u)) != 0u;\n"
        "    for (uint i = bid * 256u + tid; i < n; i += stride) {\n"
        "        float4 v = st_fin[i];\n"
        "        h_out[i] = v.x; qx_out[i] = v.y; qy_out[i] = v.z;\n"
        "        if (want_r) {\n"
        "            vsum += v.x;\n"
        "            if (v.x > hmx) hmx = v.x;\n"
        "            hyd_ssq_add(sc, ss, v.x);\n"
        "            if (v.x > p.h_dry) {\n"
        "                wcnt++;\n"
        "                float sp = hyd_hypot(v.y, v.z) / v.x;\n"
        "                float cc = sqrt(p.g * v.x);\n"
        "                float fr = cc > 0.0f ? sp / cc : 0.0f;\n"
        "                if (sp > spmx) spmx = sp;\n"
        "                if (fr > frmx) frmx = fr;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (!want_r) return;\n"
        "    threadgroup float s_v[8], s_h[8], s_sp[8], s_fr[8], s_sc[8], s_ss[8];\n"
        "    threadgroup uint s_w[8];\n"
        "    float vs = simd_sum(vsum), hm = simd_max(hmx), sm = simd_max(spmx), fm = simd_max(frmx);\n"
        "    uint ws = simd_sum(wcnt);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(sc, ss, simd_shuffle_down(sc, off), simd_shuffle_down(ss, off));\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) {\n"
        "        uint sg = tid >> 5u;\n"
        "        s_v[sg] = vs; s_h[sg] = hm; s_sp[sg] = sm; s_fr[sg] = fm;\n"
        "        s_sc[sg] = sc; s_ss[sg] = ss; s_w[sg] = ws;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float tv = 0.0f, th = 0.0f, tsp = 0.0f, tfr = 0.0f, tsc = 0.0f, tss = 0.0f;\n"
        "        uint tw = 0u;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            tv += s_v[k]; th = fmax(th, s_h[k]); tsp = fmax(tsp, s_sp[k]);\n"
        "            tfr = fmax(tfr, s_fr[k]); hyd_ssq_merge(tsc, tss, s_sc[k], s_ss[k]); tw += s_w[k];\n"
        "        }\n"
        "        uint o = bid * 8u;\n"
        "        red_part[o + 0u] = tv; red_part[o + 1u] = th; red_part[o + 2u] = tsp;\n"
        "        red_part[o + 3u] = tfr; red_part[o + 4u] = tsc; red_part[o + 5u] = tss;\n"
        "        red_part[o + 6u] = float(tw); red_part[o + 7u] = 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_swe_red_fin(\n"
        "    device const float *red_part [[buffer(0)]],\n"
        "    device const float2 *init_in [[buffer(1)]],\n"
        "    device float *sum_out [[buffer(2)]],\n"
        "    device HydroStat *st [[buffer(3)]],\n"
        "    constant HydroSweP &p [[buffer(4)]],\n"
        "    constant uint &n_blks [[buffer(5)]],\n"
        "    uint slid [[thread_index_in_simdgroup]]) {\n"
        "    uint skip = simd_broadcast(hyd_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    float tv = 0.0f, th = 0.0f, tsp = 0.0f, tfr = 0.0f, tsc = 0.0f, tss = 0.0f;\n"
        "    uint tw = 0u;\n"
        "    for (uint i = slid; i < n_blks; i += 32u) {\n"
        "        uint o = i * 8u;\n"
        "        tv += red_part[o + 0u]; th = fmax(th, red_part[o + 1u]);\n"
        "        tsp = fmax(tsp, red_part[o + 2u]); tfr = fmax(tfr, red_part[o + 3u]);\n"
        "        hyd_ssq_merge(tsc, tss, red_part[o + 4u], red_part[o + 5u]);\n"
        "        tw += uint(red_part[o + 6u] + 0.5f);\n"
        "    }\n"
        "    tv = simd_sum(tv); th = simd_max(th); tsp = simd_max(tsp);\n"
        "    tfr = simd_max(tfr); tw = simd_sum(tw);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(tsc, tss, simd_shuffle_down(tsc, off), simd_shuffle_down(tss, off));\n"
        "    }\n"
        "    if (slid == 0u) {\n"
        "        float ca = p.dx * p.dy;\n"
        "        float vi = init_in[0].x * ca;\n"
        "        float vr = init_in[0].y * ca * p.dt * float(p.n_steps);\n"
        "        float vf = tv * ca;\n"
        "        float ve = vi + vr;\n"
        "        float vrel = fabs(vf - ve) / (fabs(ve) + 1.0e-12f);\n"
        "        if ((p.mask & 32u) != 0u) {\n"
        "            sum_out[0] = vi; sum_out[1] = vf; sum_out[2] = vr; sum_out[3] = vrel;\n"
        "            sum_out[4] = th; sum_out[5] = tsp; sum_out[6] = tfr;\n"
        "            sum_out[7] = float(tw) / float(p.nx * p.ny);\n"
        "        }\n"
        "        st->total_val = vf; st->aux_val = vrel;\n"
        "        st->ssq_sc = tsc; st->ssq_ss = tss; st->peak_val = th;\n"
        "        atomic_store_explicit(&st->aux_count, tw, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->max_iters, p.n_steps, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 2: 1D Batched Open-Channel Saint-Venant River Hydraulics\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline float sv_depth(float area, float b, float m) {\n"
        "    if (area <= 0.0f) return 0.0f;\n"
        "    if (m <= 0.0f) return area / b;\n"
        "    if (b <= 1.0e18f && m * area <= 1.0e35f) {\n"
        "        return (2.0f * area) / (b + sqrt(b * b + 4.0f * m * area));\n"
        "    }\n"
        "    float disc = hyd_hypot(b, 2.0f * sqrt(m * area));\n"
        "    return (2.0f * area) / (b + disc);\n"
        "}\n"
        "static inline float2 sv_flux_1d(float yL, float uL, float bL,\n"
        "                                float yR, float uR, float bR,\n"
        "                                float m, float g, bool use_rus) {\n"
        "    if (yL <= 0.0f && yR <= 0.0f) return float2(0.0f);\n"
        "    float aL = (bL + m * yL) * yL, aR = (bR + m * yR) * yR;\n"
        "    float qL = aL * uL, qR = aR * uR;\n"
        "    float cL = yL > 0.0f ? sqrt((g * aL) / (bL + 2.0f * m * yL)) : 0.0f;\n"
        "    float cR = yR > 0.0f ? sqrt((g * aR) / (bR + 2.0f * m * yR)) : 0.0f;\n"
        "    float fl_q = qL * uL + g * yL * yL * (0.5f * bL + (1.0f / 3.0f) * m * yL);\n"
        "    float fr_q = qR * uR + g * yR * yR * (0.5f * bR + (1.0f / 3.0f) * m * yR);\n"
        "    if (use_rus) {\n"
        "        float smax = fmax(fabs(uL) + cL, fabs(uR) + cR);\n"
        "        return float2(0.5f * (qL + qR) - 0.5f * smax * (aR - aL),\n"
        "                      0.5f * (fl_q + fr_q) - 0.5f * smax * (qR - qL));\n"
        "    }\n"
        "    float sL, sR;\n"
        "    if (yL <= 0.0f) { sL = uR - 2.0f * cR; sR = uR + cR; }\n"
        "    else if (yR <= 0.0f) { sL = uL - cL; sR = uL + 2.0f * cL; }\n"
        "    else {\n"
        "        float us = 0.5f * (uL + uR) + cL - cR;\n"
        "        float cs = 0.5f * (cL + cR) + 0.25f * (uL - uR);\n"
        "        sL = fmin(uL - cL, us - cs);\n"
        "        sR = fmax(uR + cR, us + cs);\n"
        "    }\n"
        "    if (sL >= 0.0f) return float2(qL, fl_q);\n"
        "    if (sR <= 0.0f) return float2(qR, fr_q);\n"
        "    float ds = sR - sL;\n"
        "    return float2((sR * qL - sL * qR + sL * sR * (aR - aL)) / ds,\n"
        "                  (sR * fl_q - sL * fr_q + sL * sR * (qR - qL)) / ds);\n"
        "}\n"
        "\n"
        "// Persistent TG-SRAM Saint-Venant kernel (n_cells <= 1024, 1 TG/reach)\n"
        "kernel void k_sv_tgsram(\n"
        "    device const float *y_in [[buffer(0)]],\n"
        "    device const float *q_in [[buffer(1)]],\n"
        "    device const float *cfg_in [[buffer(2)]],\n"
        "    device const float *s0_in [[buffer(3)]],\n"
        "    device const float *mn_in [[buffer(4)]],\n"
        "    device const float *bw_in [[buffer(5)]],\n"
        "    device const float *qup_in [[buffer(6)]],\n"
        "    device float *y_out [[buffer(7)]],\n"
        "    device float *q_out [[buffer(8)]],\n"
        "    device float *stats_out [[buffer(9)]],\n"
        "    device float *met_part [[buffer(10)]],\n"
        "    device HydroStat *st [[buffer(11)]],\n"
        "    constant HydroSvP &p [[buffer(12)]],\n"
        "    threadgroup float *smem [[threadgroup(0)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    uint r = p.r0 + bid;\n"
        "    if (r >= p.r1) return;\n"
        "    uint N = p.n_cells, Nt = p.n_steps;\n"
        "    device const float *cfg = cfg_in + r * 8u;\n"
        "    float b_def = cfg[0], m_side = cfg[1], s0_def = cfg[2], n_def = cfg[3];\n"
        "    float qup_def = cfg[4], y_down = cfg[5], q_lat = cfg[6], y_up = cfg[7];\n"
        "    bool has_s0 = (p.mask & 4u) != 0u, has_mn = (p.mask & 8u) != 0u;\n"
        "    bool has_bw = (p.mask & 16u) != 0u, has_qup = (p.mask & 32u) != 0u;\n"
        "    bool first_ord = (p.mask & 1u) != 0u, use_rus = (p.mask & 2u) != 0u;\n"
        "\n"
        "    threadgroup atomic_uint tg_err;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_err, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint lerr = 0u;\n"
        "    if (tid == 0u) {\n"
        "        for (uint k = 0u; k < 8u; k++) if (!isfinite(cfg[k])) lerr |= ST_NONFINITE;\n"
        "        if (lerr == 0u) {\n"
        "            if (b_def <= 0.0f || m_side < 0.0f || n_def < 0.0f || y_down < 0.0f || y_up < 0.0f ||\n"
        "                !hyd_pos_ok(b_def) || !isfinite(1.0f + m_side * m_side) ||\n"
        "                (n_def > 0.0f && !isfinite(n_def * n_def))) lerr |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float *sa0 = smem;\n"
        "    threadgroup float *sq0 = sa0 + N;\n"
        "    threadgroup float *sa1 = sq0 + N;\n"
        "    threadgroup float *sq1 = sa1 + N;\n"
        "    threadgroup float *syv = sq1 + N;\n"
        "    threadgroup float *suv = syv + N;\n"
        "\n"
        "    uint base = r * N;\n"
        "    float vol_init_l = 0.0f;\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        float yi = y_in[base + i], qi = q_in[base + i];\n"
        "        float bi = has_bw ? bw_in[base + i] : b_def;\n"
        "        if (!isfinite(yi) || !isfinite(qi) || !isfinite(bi)) lerr |= ST_NONFINITE;\n"
        "        else if (yi < 0.0f || bi <= 0.0f || !hyd_pos_ok(bi)) lerr |= ST_RANGE;\n"
        "        if (has_s0 && !isfinite(s0_in[base + i])) lerr |= ST_NONFINITE;\n"
        "        if (has_mn) {\n"
        "            float mi = mn_in[base + i];\n"
        "            if (!isfinite(mi)) lerr |= ST_NONFINITE;\n"
        "            else if (mi < 0.0f || (mi > 0.0f && !isfinite(mi * mi))) lerr |= ST_RANGE;\n"
        "        }\n"
        "        float ai = (lerr == 0u) ? ((bi + m_side * yi) * yi) : 0.0f;\n"
        "        if (lerr == 0u && !isfinite(ai)) lerr |= ST_NONFINITE;\n"
        "        sa0[i] = ai; sq0[i] = qi;\n"
        "        vol_init_l += ai * p.dx;\n"
        "    }\n"
        "    if (has_qup) {\n"
        "        uint qbase = r * Nt;\n"
        "        for (uint s = tid; s < Nt; s += tg_sz) {\n"
        "            if (!isfinite(qup_in[qbase + s])) lerr |= ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    if (lerr != 0u) atomic_fetch_or_explicit(&tg_err, lerr, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint err_all = atomic_load_explicit(&tg_err, memory_order_relaxed);\n"
        "    if (err_all != 0u) {\n"
        "        if (tid == 0u) hyd_set_st(st, err_all);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    threadgroup float s_red[8];\n"
        "    float vsum_sg = simd_sum(vol_init_l);\n"
        "    if ((tid & 31u) == 0u) s_red[tid >> 5u] = vsum_sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float vol_init = 0.0f;\n"
        "    if (tid == 0u) {\n"
        "        uint nsg = (tg_sz + 31u) >> 5u;\n"
        "        for (uint k = 0u; k < nsg; k++) vol_init += s_red[k];\n"
        "    }\n"
        "\n"
        "    float side_hyp = sqrt(1.0f + m_side * m_side);\n"
        "    float dtdx = p.dt / p.dx;\n"
        "    float net_fvol = 0.0f;\n"
        "    threadgroup float *cur_a = sa0, *cur_q = sq0, *nxt_a = sa1, *nxt_q = sq1;\n"
        "\n"
        "    for (uint step = 0u; step < Nt; step++) {\n"
        "        float q_up = has_qup ? qup_in[r * Nt + step] : qup_def;\n"
        "        for (uint i = tid; i < N; i += tg_sz) {\n"
        "            float bi = has_bw ? bw_in[base + i] : b_def;\n"
        "            float ai = cur_a[i];\n"
        "            float yi = sv_depth(ai, bi, m_side);\n"
        "            syv[i] = yi;\n"
        "            suv[i] = (yi > p.y_dry && ai > 0.0f) ? (cur_q[i] / ai) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint serr = 0u;\n"
        "        if (N <= tg_sz) {\n"
        "            // Fast single-flux-per-face pass (zero extra SRAM; halves HLLC work!)\n"
        "            if (tid < N) {\n"
        "                uint i = tid;\n"
        "                float bi = has_bw ? bw_in[base + i] : b_def;\n"
        "                float yi = syv[i], ui = suv[i];\n"
        "                float2 fL;\n"
        "                if (i == 0u) {\n"
        "                    float y_gL, u_gL;\n"
        "                    if (p.bc_mode == 2u) { y_gL = yi; u_gL = -ui; }\n"
        "                    else {\n"
        "                        y_gL = (p.bc_mode == 1u && y_up > 0.0f) ? y_up : yi;\n"
        "                        float ag = (bi + m_side * y_gL) * y_gL;\n"
        "                        u_gL = (y_gL > p.y_dry && ag > 0.0f) ? (q_up / ag) : 0.0f;\n"
        "                    }\n"
        "                    fL = sv_flux_1d(y_gL, u_gL, bi, yi, ui, bi, m_side, p.g, use_rus);\n"
        "                    net_fvol += fL.x * p.dt;\n"
        "                } else {\n"
        "                    float bL = has_bw ? bw_in[base + i - 1u] : b_def;\n"
        "                    float yL = syv[i - 1u], uL = suv[i - 1u];\n"
        "                    float yR = yi, uR = ui;\n"
        "                    if (!first_ord) {\n"
        "                        if (i >= 2u) {\n"
        "                            yL = fmax(0.0f, yL + 0.5f * hyd_minmod(yL - syv[i - 2u], yi - yL));\n"
        "                            uL = uL + 0.5f * hyd_minmod(uL - suv[i - 2u], ui - uL);\n"
        "                        }\n"
        "                        if (i + 1u < N) {\n"
        "                            yR = fmax(0.0f, yR - 0.5f * hyd_minmod(yi - syv[i - 1u], syv[i + 1u] - yi));\n"
        "                            uR = uR - 0.5f * hyd_minmod(ui - suv[i - 1u], suv[i + 1u] - ui);\n"
        "                        }\n"
        "                    }\n"
        "                    fL = sv_flux_1d(yL, uL, bL, yR, uR, bi, m_side, p.g, use_rus);\n"
        "                }\n"
        "                nxt_a[i] = fL.x; nxt_q[i] = fL.y;\n"
        "                if (i + 1u == N) {\n"
        "                    float s0i = has_s0 ? s0_in[base + i] : s0_def;\n"
        "                    float nmi = has_mn ? mn_in[base + i] : n_def;\n"
        "                    float y_gR, u_gR;\n"
        "                    if (p.bc_mode == 2u) { y_gR = yi; u_gR = -ui; }\n"
        "                    else if (p.bc_mode == 3u) {\n"
        "                        y_gR = yi;\n"
        "                        float ae = (bi + m_side * y_gR) * y_gR;\n"
        "                        float pe = bi + 2.0f * y_gR * side_hyp;\n"
        "                        float rhe = pe > 0.0f ? ae / pe : 0.0f;\n"
        "                        if (nmi > 0.0f && s0i > 0.0f && rhe > 0.0f && y_gR > p.y_dry) {\n"
        "                            u_gR = (hyd_cbrt_pos(rhe * rhe) * sqrt(s0i)) / nmi;\n"
        "                        } else u_gR = ui;\n"
        "                    } else if (y_down > 0.0f) {\n"
        "                        y_gR = y_down;\n"
        "                        float ag = (bi + m_side * y_gR) * y_gR;\n"
        "                        u_gR = (y_gR > p.y_dry && ag > 0.0f) ? (cur_q[i] / ag) : 0.0f;\n"
        "                    } else { y_gR = yi; u_gR = ui; }\n"
        "                    float2 fR = sv_flux_1d(yi, ui, bi, y_gR, u_gR, bi, m_side, p.g, use_rus);\n"
        "                    s_red[0] = fR.x; s_red[1] = fR.y;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float an_reg = 0.0f, q_reg = 0.0f;\n"
        "            if (tid < N) {\n"
        "                uint i = tid;\n"
        "                float bi = has_bw ? bw_in[base + i] : b_def;\n"
        "                float s0i = has_s0 ? s0_in[base + i] : s0_def;\n"
        "                float nmi = has_mn ? mn_in[base + i] : n_def;\n"
        "                float yi = syv[i], ui = suv[i];\n"
        "                float2 fL = float2(nxt_a[i], nxt_q[i]);\n"
        "                float2 fR = (i + 1u < N) ? float2(nxt_a[i + 1u], nxt_q[i + 1u]) : float2(s_red[0], s_red[1]);\n"
        "                float an = cur_a[i] - dtdx * (fR.x - fL.x) + p.dt * q_lat;\n"
        "                float i2_src = 0.0f;\n"
        "                if (has_bw) {\n"
        "                    float bl = i > 0u ? bw_in[base + i - 1u] : bi;\n"
        "                    float br = i + 1u < N ? bw_in[base + i + 1u] : bi;\n"
        "                    float dbdx = (i > 0u && i + 1u < N) ? (br - bl) / (2.0f * p.dx) : (br - bl) / p.dx;\n"
        "                    i2_src = 0.5f * p.g * yi * yi * dbdx;\n"
        "                }\n"
        "                float q_adv = cur_q[i] - dtdx * (fR.y - fL.y) + p.dt * (p.g * cur_a[i] * s0i + i2_src);\n"
        "                if (!isfinite(an) || !isfinite(q_adv)) {\n"
        "                    serr |= ST_NONFINITE; an = 0.0f; q_adv = 0.0f;\n"
        "                } else if (an <= 0.0f) {\n"
        "                    an = 0.0f; q_adv = 0.0f;\n"
        "                } else {\n"
        "                    float yn = sv_depth(an, bi, m_side);\n"
        "                    if (yn <= p.y_dry) q_adv = 0.0f;\n"
        "                    else if (nmi > 0.0f) {\n"
        "                        float pn = bi + 2.0f * yn * side_hyp;\n"
        "                        float rh = an / pn;\n"
        "                        float rh43 = rh * hyd_cbrt_pos(rh);\n"
        "                        float gam = rh43 > 0.0f ? ((p.dt * p.g) * (nmi * nmi) * fabs(ui)) / rh43 : INFINITY;\n"
        "                        if (!isfinite(gam) || gam > 1.0e30f) q_adv = 0.0f;\n"
        "                        else if (gam > 0.0f) q_adv /= (1.0f + gam);\n"
        "                    }\n"
        "                }\n"
        "                an_reg = an; q_reg = q_adv;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < N) { nxt_a[tid] = an_reg; nxt_q[tid] = q_reg; }\n"
        "        } else {\n"
        "        for (uint i = tid; i < N; i += tg_sz) {\n"
        "            float bi = has_bw ? bw_in[base + i] : b_def;\n"
        "            float s0i = has_s0 ? s0_in[base + i] : s0_def;\n"
        "            float nmi = has_mn ? mn_in[base + i] : n_def;\n"
        "            float yi = syv[i], ui = suv[i];\n"
        "\n"
        "            // Left face (i - 1/2)\n"
        "            float2 fL;\n"
        "            if (i == 0u) {\n"
        "                float y_gL, u_gL;\n"
        "                if (p.bc_mode == 2u) { y_gL = yi; u_gL = -ui; }\n"
        "                else if (p.bc_mode == 1u) {\n"
        "                    y_gL = y_up > 0.0f ? y_up : yi;\n"
        "                    float ag = (bi + m_side * y_gL) * y_gL;\n"
        "                    u_gL = (y_gL > p.y_dry && ag > 0.0f) ? (q_up / ag) : 0.0f;\n"
        "                } else {\n"
        "                    y_gL = yi;\n"
        "                    float ag = (bi + m_side * y_gL) * y_gL;\n"
        "                    u_gL = (y_gL > p.y_dry && ag > 0.0f) ? (q_up / ag) : 0.0f;\n"
        "                }\n"
        "                fL = sv_flux_1d(y_gL, u_gL, bi, yi, ui, bi, m_side, p.g, use_rus);\n"
        "                if (tid == 0u) net_fvol += fL.x * p.dt;\n"
        "            } else {\n"
        "                float bL = has_bw ? bw_in[base + i - 1u] : b_def;\n"
        "                float yL = syv[i - 1u], uL = suv[i - 1u];\n"
        "                float yR = yi, uR = ui;\n"
        "                if (!first_ord) {\n"
        "                    if (i >= 2u) {\n"
        "                        yL = fmax(0.0f, yL + 0.5f * hyd_minmod(yL - syv[i - 2u], yi - yL));\n"
        "                        uL = uL + 0.5f * hyd_minmod(uL - suv[i - 2u], ui - uL);\n"
        "                    }\n"
        "                    if (i + 1u < N) {\n"
        "                        yR = fmax(0.0f, yR - 0.5f * hyd_minmod(yi - syv[i - 1u], syv[i + 1u] - yi));\n"
        "                        uR = uR - 0.5f * hyd_minmod(ui - suv[i - 1u], suv[i + 1u] - ui);\n"
        "                    }\n"
        "                }\n"
        "                fL = sv_flux_1d(yL, uL, bL, yR, uR, bi, m_side, p.g, use_rus);\n"
        "            }\n"
        "\n"
        "            // Right face (i + 1/2)\n"
        "            float2 fR;\n"
        "            if (i + 1u == N) {\n"
        "                float y_gR, u_gR;\n"
        "                if (p.bc_mode == 2u) { y_gR = yi; u_gR = -ui; }\n"
        "                else if (p.bc_mode == 3u) {\n"
        "                    y_gR = yi;\n"
        "                    float ae = (bi + m_side * y_gR) * y_gR;\n"
        "                    float pe = bi + 2.0f * y_gR * side_hyp;\n"
        "                    float rhe = pe > 0.0f ? ae / pe : 0.0f;\n"
        "                    if (nmi > 0.0f && s0i > 0.0f && rhe > 0.0f && y_gR > p.y_dry) {\n"
        "                        u_gR = (hyd_cbrt_pos(rhe * rhe) * sqrt(s0i)) / nmi;\n"
        "                    } else u_gR = ui;\n"
        "                } else if (y_down > 0.0f) {\n"
        "                    y_gR = y_down;\n"
        "                    float ag = (bi + m_side * y_gR) * y_gR;\n"
        "                    u_gR = (y_gR > p.y_dry && ag > 0.0f) ? (cur_q[i] / ag) : 0.0f;\n"
        "                } else { y_gR = yi; u_gR = ui; }\n"
        "                fR = sv_flux_1d(yi, ui, bi, y_gR, u_gR, bi, m_side, p.g, use_rus);\n"
        "            } else {\n"
        "                float bR = has_bw ? bw_in[base + i + 1u] : b_def;\n"
        "                float yL = yi, uL = ui;\n"
        "                float yR = syv[i + 1u], uR = suv[i + 1u];\n"
        "                if (!first_ord) {\n"
        "                    if (i >= 1u) {\n"
        "                        yL = fmax(0.0f, yL + 0.5f * hyd_minmod(yi - syv[i - 1u], yR - yi));\n"
        "                        uL = uL + 0.5f * hyd_minmod(ui - suv[i - 1u], uR - ui);\n"
        "                    }\n"
        "                    if (i + 2u < N) {\n"
        "                        yR = fmax(0.0f, yR - 0.5f * hyd_minmod(yR - yi, syv[i + 2u] - yR));\n"
        "                        uR = uR - 0.5f * hyd_minmod(uR - ui, suv[i + 2u] - uR);\n"
        "                    }\n"
        "                }\n"
        "                fR = sv_flux_1d(yL, uL, bi, yR, uR, bR, m_side, p.g, use_rus);\n"
        "            }\n"
        "            if (i + 1u == N) s_red[0] = fR.x;\n"
        "\n"
        "            float an = cur_a[i] - dtdx * (fR.x - fL.x) + p.dt * q_lat;\n"
        "            float i2_src = 0.0f;\n"
        "            if (has_bw) {\n"
        "                float bl = i > 0u ? bw_in[base + i - 1u] : bi;\n"
        "                float br = i + 1u < N ? bw_in[base + i + 1u] : bi;\n"
        "                float dbdx = (i > 0u && i + 1u < N) ? (br - bl) / (2.0f * p.dx) : (br - bl) / p.dx;\n"
        "                i2_src = 0.5f * p.g * yi * yi * dbdx;\n"
        "            }\n"
        "            float q_adv = cur_q[i] - dtdx * (fR.y - fL.y) + p.dt * (p.g * cur_a[i] * s0i + i2_src);\n"
        "            if (!isfinite(an) || !isfinite(q_adv)) {\n"
        "                serr |= ST_NONFINITE; an = 0.0f; q_adv = 0.0f;\n"
        "            } else if (an <= 0.0f) {\n"
        "                an = 0.0f; q_adv = 0.0f;\n"
        "            } else {\n"
        "                float yn = sv_depth(an, bi, m_side);\n"
        "                if (yn <= p.y_dry) q_adv = 0.0f;\n"
        "                else if (nmi > 0.0f) {\n"
        "                    float pn = bi + 2.0f * yn * side_hyp;\n"
        "                    float rh = an / pn;\n"
        "                    float rh43 = rh * hyd_cbrt_pos(rh);\n"
        "                    float gam = rh43 > 0.0f ? ((p.dt * p.g) * (nmi * nmi) * fabs(ui)) / rh43 : INFINITY;\n"
        "                    if (!isfinite(gam) || gam > 1.0e30f) q_adv = 0.0f;\n"
        "                    else if (gam > 0.0f) q_adv /= (1.0f + gam);\n"
        "                }\n"
        "            }\n"
        "            nxt_a[i] = an; nxt_q[i] = q_adv;\n"
        "        }\n"
        "        }\n"
        "        if (serr != 0u) atomic_fetch_or_explicit(&tg_err, serr, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&tg_err, memory_order_relaxed) != 0u) {\n"
        "            if (tid == 0u) hyd_set_st(st, ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        if (tid == 0u) net_fvol += (-s_red[0] + q_lat * float(N) * p.dx) * p.dt;\n"
        "        threadgroup float *ta = cur_a; cur_a = nxt_a; nxt_a = ta;\n"
        "        threadgroup float *tq = cur_q; cur_q = nxt_q; nxt_q = tq;\n"
        "    }\n"
        "\n"
        "    bool need_st = (p.mask & 64u) != 0u, need_m = (p.mask & 128u) != 0u;\n"
        "    float vf_l = 0.0f, ym_l = 0.0f, frm_l = 0.0f, cm_l = 0.0f, sc = 0.0f, ss = 0.0f;\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        float bi = has_bw ? bw_in[base + i] : b_def;\n"
        "        float ai = cur_a[i], qi = cur_q[i];\n"
        "        float yi = sv_depth(ai, bi, m_side);\n"
        "        y_out[base + i] = yi; q_out[base + i] = qi;\n"
        "        if (need_st || need_m) {\n"
        "            vf_l += ai * p.dx;\n"
        "            if (yi > ym_l) ym_l = yi;\n"
        "            if (yi > p.y_dry && ai > 0.0f) {\n"
        "                float cc = sqrt((p.g * ai) / (bi + 2.0f * m_side * yi));\n"
        "                float fr = cc > 0.0f ? fabs(qi / ai) / cc : 0.0f;\n"
        "                if (cc > cm_l) cm_l = cc;\n"
        "                if (fr > frm_l) frm_l = fr;\n"
        "            }\n"
        "            hyd_ssq_add(sc, ss, yi);\n"
        "        }\n"
        "    }\n"
        "    if (!need_st && !need_m) return;\n"
        "    threadgroup float svf[8], sym[8], sfr[8], scm[8], ssc[8], sss[8];\n"
        "    float vfs = simd_sum(vf_l), yms = simd_max(ym_l), frs = simd_max(frm_l), cms = simd_max(cm_l);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(sc, ss, simd_shuffle_down(sc, off), simd_shuffle_down(ss, off));\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) {\n"
        "        uint sg = tid >> 5u;\n"
        "        svf[sg] = vfs; sym[sg] = yms; sfr[sg] = frs; scm[sg] = cms; ssc[sg] = sc; sss[sg] = ss;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint nsg = (tg_sz + 31u) >> 5u;\n"
        "        float vf = 0.0f, ym = 0.0f, frm = 0.0f, cm = 0.0f, tsc = 0.0f, tss = 0.0f;\n"
        "        for (uint k = 0u; k < nsg; k++) {\n"
        "            vf += svf[k]; ym = fmax(ym, sym[k]); frm = fmax(frm, sfr[k]); cm = fmax(cm, scm[k]);\n"
        "            hyd_ssq_merge(tsc, tss, ssc[k], sss[k]);\n"
        "        }\n"
        "        float ve = vol_init + net_fvol;\n"
        "        float mrel = fabs(vf - ve) / (fabs(ve) + 1.0e-12f);\n"
        "        if (need_st) {\n"
        "            device float *so = stats_out + r * 8u;\n"
        "            so[0] = vol_init; so[1] = vf; so[2] = cur_q[N - 1u]; so[3] = ym;\n"
        "            so[4] = frm; so[5] = cm; so[6] = mrel; so[7] = 0.0f;\n"
        "        }\n"
        "        if (need_m) {\n"
        "            uint o = bid * 5u;\n"
        "            met_part[o + 0u] = vf; met_part[o + 1u] = mrel;\n"
        "            met_part[o + 2u] = tsc; met_part[o + 3u] = tss; met_part[o + 4u] = ym;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General global-memory Saint-Venant fallback (n_cells > 1024)\n"
        "kernel void k_sv_gen_init(\n"
        "    device const float *y_in [[buffer(0)]],\n"
        "    device const float *q_in [[buffer(1)]],\n"
        "    device const float *cfg_in [[buffer(2)]],\n"
        "    device const float *s0_in [[buffer(3)]],\n"
        "    device const float *mn_in [[buffer(4)]],\n"
        "    device const float *bw_in [[buffer(5)]],\n"
        "    device const float *qup_in [[buffer(6)]],\n"
        "    device float *a_buf [[buffer(7)]],\n"
        "    device float *q_buf [[buffer(8)]],\n"
        "    device float *r_vol [[buffer(9)]],\n"
        "    device HydroStat *st [[buffer(10)]],\n"
        "    constant HydroSvP &p [[buffer(11)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    uint r = p.r0 + bid;\n"
        "    if (r >= p.r1) return;\n"
        "    uint N = p.n_cells, Nt = p.n_steps;\n"
        "    device const float *cfg = cfg_in + r * 8u;\n"
        "    float b_def = cfg[0], m_side = cfg[1], n_def = cfg[3], y_down = cfg[5], y_up = cfg[7];\n"
        "    bool has_s0 = (p.mask & 4u) != 0u, has_mn = (p.mask & 8u) != 0u;\n"
        "    bool has_bw = (p.mask & 16u) != 0u, has_qup = (p.mask & 32u) != 0u;\n"
        "    uint lerr = 0u;\n"
        "    if (tid == 0u) {\n"
        "        for (uint k = 0u; k < 8u; k++) if (!isfinite(cfg[k])) lerr |= ST_NONFINITE;\n"
        "        if (lerr == 0u) {\n"
        "            if (b_def <= 0.0f || m_side < 0.0f || n_def < 0.0f || y_down < 0.0f || y_up < 0.0f ||\n"
        "                !hyd_pos_ok(b_def) || !isfinite(1.0f + m_side * m_side) ||\n"
        "                (n_def > 0.0f && !isfinite(n_def * n_def))) lerr |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    uint base = r * N, lbase = bid * N;\n"
        "    float vi = 0.0f;\n"
        "    for (uint i = tid; i < N; i += 256u) {\n"
        "        float yi = y_in[base + i], qi = q_in[base + i];\n"
        "        float bi = has_bw ? bw_in[base + i] : b_def;\n"
        "        if (!isfinite(yi) || !isfinite(qi) || !isfinite(bi)) lerr |= ST_NONFINITE;\n"
        "        else if (yi < 0.0f || bi <= 0.0f || !hyd_pos_ok(bi)) lerr |= ST_RANGE;\n"
        "        if (has_s0 && !isfinite(s0_in[base + i])) lerr |= ST_NONFINITE;\n"
        "        if (has_mn) {\n"
        "            float mi = mn_in[base + i];\n"
        "            if (!isfinite(mi)) lerr |= ST_NONFINITE;\n"
        "            else if (mi < 0.0f || (mi > 0.0f && !isfinite(mi * mi))) lerr |= ST_RANGE;\n"
        "        }\n"
        "        float ai = (lerr == 0u) ? ((bi + m_side * yi) * yi) : 0.0f;\n"
        "        if (lerr == 0u && !isfinite(ai)) lerr |= ST_NONFINITE;\n"
        "        a_buf[lbase + i] = ai; q_buf[lbase + i] = qi;\n"
        "        vi += ai * p.dx;\n"
        "    }\n"
        "    if (has_qup) {\n"
        "        for (uint s = tid; s < Nt; s += 256u) if (!isfinite(qup_in[r * Nt + s])) lerr |= ST_NONFINITE;\n"
        "    }\n"
        "    if (lerr != 0u) hyd_set_st(st, lerr);\n"
        "    threadgroup float sv[8];\n"
        "    float s = simd_sum(vi);\n"
        "    if ((tid & 31u) == 0u) sv[tid >> 5u] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float t = 0.0f; for (uint k = 0u; k < 8u; k++) t += sv[k];\n"
        "        r_vol[bid * 3u + 0u] = t; r_vol[bid * 3u + 1u] = 0.0f; r_vol[bid * 3u + 2u] = 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void sv_gen_get_yu(device const float *a_src, device const float *q_src,\n"
        "                                 device const float *bw_in, uint base, uint lbase,\n"
        "                                 uint N, bool has_bw, float b_def, float m_side, float y_dry,\n"
        "                                 int idx_i, thread float &yo, thread float &uo, thread float &bo) {\n"
        "    uint j = uint(clamp(idx_i, 0, int(N) - 1));\n"
        "    bo = has_bw ? bw_in[base + j] : b_def;\n"
        "    float aj = a_src[lbase + j];\n"
        "    yo = sv_depth(aj, bo, m_side);\n"
        "    uo = (yo > y_dry && aj > 0.0f) ? (q_src[lbase + j] / aj) : 0.0f;\n"
        "}\n"
        "\n"
        "kernel void k_sv_gen_step(\n"
        "    device const float *a_src [[buffer(0)]],\n"
        "    device const float *q_src [[buffer(1)]],\n"
        "    device const float *cfg_in [[buffer(2)]],\n"
        "    device const float *s0_in [[buffer(3)]],\n"
        "    device const float *mn_in [[buffer(4)]],\n"
        "    device const float *bw_in [[buffer(5)]],\n"
        "    device const float *qup_in [[buffer(6)]],\n"
        "    device float *a_dst [[buffer(7)]],\n"
        "    device float *q_dst [[buffer(8)]],\n"
        "    device float *r_vol [[buffer(9)]],\n"
        "    device HydroStat *st [[buffer(10)]],\n"
        "    constant HydroSvP &p [[buffer(11)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint bid = gid.y, i = gid.x;\n"
        "    uint r = p.r0 + bid;\n"
        "    if (r >= p.r1 || i >= p.n_cells || hyd_has_err(st)) return;\n"
        "    uint N = p.n_cells;\n"
        "    device const float *cfg = cfg_in + r * 8u;\n"
        "    float b_def = cfg[0], m_side = cfg[1], s0_def = cfg[2], n_def = cfg[3];\n"
        "    float q_up = (p.mask & 32u) != 0u ? qup_in[r * p.n_steps + p.step_cur] : cfg[4];\n"
        "    float y_down = cfg[5], q_lat = cfg[6], y_up = cfg[7];\n"
        "    bool has_s0 = (p.mask & 4u) != 0u, has_mn = (p.mask & 8u) != 0u;\n"
        "    bool has_bw = (p.mask & 16u) != 0u;\n"
        "    bool first_ord = (p.mask & 1u) != 0u, use_rus = (p.mask & 2u) != 0u;\n"
        "    uint base = r * N, lbase = bid * N;\n"
        "    float yi, ui, bi;\n"
        "    sv_gen_get_yu(a_src, q_src, bw_in, base, lbase, N, has_bw, b_def, m_side, p.y_dry, int(i), yi, ui, bi);\n"
        "    float ym1, um1, bm1, ym2, um2, bm2, yp1, up1, bp1, yp2, up2, bp2;\n"
        "    sv_gen_get_yu(a_src, q_src, bw_in, base, lbase, N, has_bw, b_def, m_side, p.y_dry, int(i) - 1, ym1, um1, bm1);\n"
        "    sv_gen_get_yu(a_src, q_src, bw_in, base, lbase, N, has_bw, b_def, m_side, p.y_dry, int(i) - 2, ym2, um2, bm2);\n"
        "    sv_gen_get_yu(a_src, q_src, bw_in, base, lbase, N, has_bw, b_def, m_side, p.y_dry, int(i) + 1, yp1, up1, bp1);\n"
        "    sv_gen_get_yu(a_src, q_src, bw_in, base, lbase, N, has_bw, b_def, m_side, p.y_dry, int(i) + 2, yp2, up2, bp2);\n"
        "    float side_hyp = sqrt(1.0f + m_side * m_side);\n"
        "    float s0i = has_s0 ? s0_in[base + i] : s0_def;\n"
        "    float nmi = has_mn ? mn_in[base + i] : n_def;\n"
        "    float2 fL, fR;\n"
        "    if (i == 0u) {\n"
        "        float yg, ug;\n"
        "        if (p.bc_mode == 2u) { yg = yi; ug = -ui; }\n"
        "        else {\n"
        "            yg = (p.bc_mode == 1u && y_up > 0.0f) ? y_up : yi;\n"
        "            float ag = (bi + m_side * yg) * yg;\n"
        "            ug = (yg > p.y_dry && ag > 0.0f) ? (q_up / ag) : 0.0f;\n"
        "        }\n"
        "        fL = sv_flux_1d(yg, ug, bi, yi, ui, bi, m_side, p.g, use_rus);\n"
        "        r_vol[bid * 3u + 1u] += (fL.x + q_lat * float(N) * p.dx) * p.dt;\n"
        "    } else {\n"
        "        float yL = ym1, uL = um1, yR = yi, uR = ui;\n"
        "        if (!first_ord) {\n"
        "            if (i >= 2u) { yL = fmax(0.0f, yL + 0.5f * hyd_minmod(ym1 - ym2, yi - ym1)); uL += 0.5f * hyd_minmod(um1 - um2, ui - um1); }\n"
        "            if (i + 1u < N) { yR = fmax(0.0f, yR - 0.5f * hyd_minmod(yi - ym1, yp1 - yi)); uR -= 0.5f * hyd_minmod(ui - um1, up1 - ui); }\n"
        "        }\n"
        "        fL = sv_flux_1d(yL, uL, bm1, yR, uR, bi, m_side, p.g, use_rus);\n"
        "    }\n"
        "    if (i + 1u == N) {\n"
        "        float yg, ug;\n"
        "        if (p.bc_mode == 2u) { yg = yi; ug = -ui; }\n"
        "        else if (p.bc_mode == 3u) {\n"
        "            yg = yi; float ae = (bi + m_side * yg) * yg, pe = bi + 2.0f * yg * side_hyp;\n"
        "            float rhe = pe > 0.0f ? ae / pe : 0.0f;\n"
        "            ug = (nmi > 0.0f && s0i > 0.0f && rhe > 0.0f && yg > p.y_dry) ? (hyd_cbrt_pos(rhe * rhe) * sqrt(s0i)) / nmi : ui;\n"
        "        } else if (y_down > 0.0f) {\n"
        "            yg = y_down; float ag = (bi + m_side * yg) * yg;\n"
        "            ug = (yg > p.y_dry && ag > 0.0f) ? (q_src[lbase + i] / ag) : 0.0f;\n"
        "        } else { yg = yi; ug = ui; }\n"
        "        fR = sv_flux_1d(yi, ui, bi, yg, ug, bi, m_side, p.g, use_rus);\n"
        "        r_vol[bid * 3u + 2u] += fR.x * p.dt;\n"
        "    } else {\n"
        "        float yL = yi, uL = ui, yR = yp1, uR = up1;\n"
        "        if (!first_ord) {\n"
        "            if (i >= 1u) { yL = fmax(0.0f, yL + 0.5f * hyd_minmod(yi - ym1, yp1 - yi)); uL += 0.5f * hyd_minmod(ui - um1, up1 - ui); }\n"
        "            if (i + 2u < N) { yR = fmax(0.0f, yR - 0.5f * hyd_minmod(yp1 - yi, yp2 - yp1)); uR -= 0.5f * hyd_minmod(up1 - ui, up2 - up1); }\n"
        "        }\n"
        "        fR = sv_flux_1d(yL, uL, bi, yR, uR, bp1, m_side, p.g, use_rus);\n"
        "    }\n"
        "    float dtdx = p.dt / p.dx;\n"
        "    float an = a_src[lbase + i] - dtdx * (fR.x - fL.x) + p.dt * q_lat;\n"
        "    float i2 = has_bw ? (0.5f * p.g * yi * yi * ((i > 0u && i + 1u < N) ? (bp1 - bm1) / (2.0f * p.dx) : (bp1 - bm1) / p.dx)) : 0.0f;\n"
        "    float qa = q_src[lbase + i] - dtdx * (fR.y - fL.y) + p.dt * (p.g * a_src[lbase + i] * s0i + i2);\n"
        "    if (!isfinite(an) || !isfinite(qa)) { hyd_set_st(st, ST_NONFINITE); an = 0.0f; qa = 0.0f; }\n"
        "    else if (an <= 0.0f) { an = 0.0f; qa = 0.0f; }\n"
        "    else {\n"
        "        float yn = sv_depth(an, bi, m_side);\n"
        "        if (yn <= p.y_dry) qa = 0.0f;\n"
        "        else if (nmi > 0.0f) {\n"
        "            float pn = bi + 2.0f * yn * side_hyp, rh = an / pn, rh43 = rh * hyd_cbrt_pos(rh);\n"
        "            float gam = rh43 > 0.0f ? ((p.dt * p.g) * (nmi * nmi) * fabs(ui)) / rh43 : INFINITY;\n"
        "            if (!isfinite(gam) || gam > 1.0e30f) qa = 0.0f; else if (gam > 0.0f) qa /= (1.0f + gam);\n"
        "        }\n"
        "    }\n"
        "    a_dst[lbase + i] = an; q_dst[lbase + i] = qa;\n"
        "}\n"
        "\n"
        "kernel void k_sv_gen_fin(\n"
        "    device const float *a_buf [[buffer(0)]],\n"
        "    device const float *q_buf [[buffer(1)]],\n"
        "    device const float *cfg_in [[buffer(2)]],\n"
        "    device const float *bw_in [[buffer(3)]],\n"
        "    device const float *r_vol [[buffer(4)]],\n"
        "    device float *y_out [[buffer(5)]],\n"
        "    device float *q_out [[buffer(6)]],\n"
        "    device float *stats_out [[buffer(7)]],\n"
        "    device float *met_part [[buffer(8)]],\n"
        "    device HydroStat *st [[buffer(9)]],\n"
        "    constant HydroSvP &p [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = hyd_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint r = p.r0 + bid;\n"
        "    if (r >= p.r1) return;\n"
        "    uint N = p.n_cells, base = r * N, lbase = bid * N;\n"
        "    float b_def = cfg_in[r * 8u + 0u], m_side = cfg_in[r * 8u + 1u];\n"
        "    bool has_bw = (p.mask & 16u) != 0u, need_st = (p.mask & 64u) != 0u, need_m = (p.mask & 128u) != 0u;\n"
        "    float vf_l = 0.0f, ym_l = 0.0f, frm_l = 0.0f, cm_l = 0.0f, sc = 0.0f, ss = 0.0f;\n"
        "    for (uint i = tid; i < N; i += 256u) {\n"
        "        float bi = has_bw ? bw_in[base + i] : b_def;\n"
        "        float ai = a_buf[lbase + i], qi = q_buf[lbase + i];\n"
        "        float yi = sv_depth(ai, bi, m_side);\n"
        "        y_out[base + i] = yi; q_out[base + i] = qi;\n"
        "        if (need_st || need_m) {\n"
        "            vf_l += ai * p.dx; if (yi > ym_l) ym_l = yi;\n"
        "            if (yi > p.y_dry && ai > 0.0f) {\n"
        "                float cc = sqrt((p.g * ai) / (bi + 2.0f * m_side * yi));\n"
        "                float fr = cc > 0.0f ? fabs(qi / ai) / cc : 0.0f;\n"
        "                if (cc > cm_l) cm_l = cc; if (fr > frm_l) frm_l = fr;\n"
        "            }\n"
        "            hyd_ssq_add(sc, ss, yi);\n"
        "        }\n"
        "    }\n"
        "    if (!need_st && !need_m) return;\n"
        "    threadgroup float svf[8], sym[8], sfr[8], scm[8], ssc[8], sss[8];\n"
        "    float vfs = simd_sum(vf_l), yms = simd_max(ym_l), frs = simd_max(frm_l), cms = simd_max(cm_l);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(sc, ss, simd_shuffle_down(sc, off), simd_shuffle_down(ss, off));\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) {\n"
        "        uint sg = tid >> 5u;\n"
        "        svf[sg] = vfs; sym[sg] = yms; sfr[sg] = frs; scm[sg] = cms; ssc[sg] = sc; sss[sg] = ss;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float vf = 0.0f, ym = 0.0f, frm = 0.0f, cm = 0.0f, tsc = 0.0f, tss = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            vf += svf[k]; ym = fmax(ym, sym[k]); frm = fmax(frm, sfr[k]); cm = fmax(cm, scm[k]);\n"
        "            hyd_ssq_merge(tsc, tss, ssc[k], sss[k]);\n"
        "        }\n"
        "        float vi = r_vol[bid * 3u + 0u], nf = r_vol[bid * 3u + 1u] - r_vol[bid * 3u + 2u];\n"
        "        float ve = vi + nf, mrel = fabs(vf - ve) / (fabs(ve) + 1.0e-12f);\n"
        "        if (need_st) {\n"
        "            device float *so = stats_out + r * 8u;\n"
        "            so[0] = vi; so[1] = vf; so[2] = q_buf[lbase + N - 1u]; so[3] = ym;\n"
        "            so[4] = frm; so[5] = cm; so[6] = mrel; so[7] = 0.0f;\n"
        "        }\n"
        "        if (need_m) {\n"
        "            uint o = bid * 5u;\n"
        "            met_part[o + 0u] = vf; met_part[o + 1u] = mrel;\n"
        "            met_part[o + 2u] = tsc; met_part[o + 3u] = tss; met_part[o + 4u] = ym;\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 2:
// Pillar 3 (Richards SG32-PCR + General) & Pillar 4 (Aquifer PCG + RB-SOR)
// ---------------------------------------------------------------------------

static NSString *hydro_metal_source_part2(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "\n"
        "struct HydroStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint reserved0;\n"
        "    float total_val;\n"
        "    float aux_val;\n"
        "    float ssq_sc;\n"
        "    float ssq_ss;\n"
        "    float peak_val;\n"
        "    float pad[7];\n"
        "};\n"
        "\n"
        "struct HydroRichP {\n"
        "    uint c0, c1, n_layers, n_steps;\n"
        "    uint max_picard, top_bc, bot_bc, mask;\n"
        "    float dz, dt, tol, storage_ss;\n"
        "};\n"
        "\n"
        "struct HydroAqP {\n"
        "    uint nx, ny, n_iters, mask;\n"
        "    uint color, pad0, pad1, pad2;\n"
        "    float dx, dy, idx2, idy2;\n"
        "    float s_dt, h_min_sat, omega, tol;\n"
        "};\n"
        "\n"
        "struct AqPcgSt {\n"
        "    float rz_old, rhs_norm2, tol2, alpha;\n"
        "    float beta, rr, pad0, pad1;\n"
        "    uint done, iters_used, pad2, pad3;\n"
        "};\n"
        "\n"
        "static inline void hyd_set_st(device HydroStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline bool hyd_has_err(device HydroStat *st) {\n"
        "    return atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u;\n"
        "}\n"
        "static inline bool hyd_pos_ok(float x) {\n"
        "    return isfinite(x) && (x >= 1.17549435e-38f) && isfinite(1.0f / x);\n"
        "}\n"
        "static inline void hyd_ssq_add(thread float &sc, thread float &ss, float v) {\n"
        "    float av = fabs(v);\n"
        "    if (av == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
        "    else if (av <= sc) { float r = av / sc; ss += r * r; }\n"
        "    else { float r = sc / av; ss = 1.0f + ss * (r * r); sc = av; }\n"
        "}\n"
        "static inline void hyd_ssq_merge(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc <= sc) { float r = bsc / sc; ss += bss * (r * r); }\n"
        "    else { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "}\n"
        "static inline float hyd_harm2(float a, float b) {\n"
        "    float mn = fmin(a, b);\n"
        "    if (mn <= 0.0f) return 0.0f;\n"
        "    return (2.0f * mn) / ((mn / a) + (mn / b));\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 3: Batched 1D Vertical Richards Equation (SG32 TG-SRAM PCR)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline float3 vgm_eval_gpu(float psi, float th_r, float th_s,\n"
        "                                  float alpha, float n_vg, float m_vg, float k_sat) {\n"
        "    if (psi >= 0.0f) return float3(th_s, 0.0f, k_sat);\n"
        "    float a = alpha * (-psi);\n"
        "    if (a <= 0.0f) return float3(th_s, 0.0f, k_sat);\n"
        "    float lna = log(a);\n"
        "    float u_log = n_vg * lna;\n"
        "    float se, cap, k_rel;\n"
        "    if (u_log > 60.0f) {\n"
        "        float se_log = -m_vg * u_log;\n"
        "        se = se_log < -85.0f ? 0.0f : exp(se_log);\n"
        "        float c_log = se_log - lna;\n"
        "        cap = c_log < -85.0f ? 0.0f : (th_s - th_r) * alpha * (n_vg - 1.0f) * exp(c_log);\n"
        "        float v = u_log > 85.0f ? 0.0f : exp(-u_log);\n"
        "        float br = m_vg * v * (1.0f + 0.5f * (1.0f - m_vg) * v);\n"
        "        k_rel = sqrt(se) * br * br;\n"
        "    } else if (u_log < -30.0f) {\n"
        "        float u = exp(u_log);\n"
        "        se = 1.0f - m_vg * u;\n"
        "        float anm1_log = (n_vg - 1.0f) * lna;\n"
        "        float anm1 = anm1_log < -85.0f ? 0.0f : exp(anm1_log);\n"
        "        cap = (th_s - th_r) * alpha * (n_vg - 1.0f) * se * anm1;\n"
        "        float br = 1.0f - exp(m_vg * u_log);\n"
        "        k_rel = sqrt(se) * br * br;\n"
        "    } else {\n"
        "        float u = exp(u_log);\n"
        "        float opu = 1.0f + u;\n"
        "        float log_opu = log(opu);\n"
        "        se = exp(-m_vg * log_opu);\n"
        "        float anm1 = u / a;\n"
        "        cap = ((th_s - th_r) * alpha * (n_vg - 1.0f) * se * anm1) / opu;\n"
        "        float br;\n"
        "        if (u > 1.0e4f) {\n"
        "            float v = 1.0f / opu;\n"
        "            float ml = m_vg * log(1.0f - v);\n"
        "            br = -(fabs(ml) < 1.0e-4f ? ml * (1.0f + 0.5f * ml) : (exp(ml) - 1.0f));\n"
        "        } else {\n"
        "            br = 1.0f - exp(m_vg * (u_log - log_opu));\n"
        "        }\n"
        "        k_rel = sqrt(se) * br * br;\n"
        "    }\n"
        "    se = clamp(se, 0.0f, 1.0f);\n"
        "    cap = fmax(cap, 0.0f);\n"
        "    k_rel = clamp(k_rel, 0.0f, 1.0f);\n"
        "    return float3(th_r + (th_s - th_r) * se, cap, k_sat * k_rel);\n"
        "}\n"
        "\n"
        "static inline float rich_fk(float k0, float k1, bool geom) {\n"
        "    if (geom) return (k0 <= 0.0f || k1 <= 0.0f) ? 0.0f : (sqrt(k0) * sqrt(k1));\n"
        "    return 0.5f * (k0 + k1);\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per soil column; 1..4 columns per TG.\n"
        "// Supports n_layers <= 256 (up to 8 layers/slid) completely in TG-SRAM!\n"
        "kernel void k_rich_sg32(\n"
        "    device const float *psi_in [[buffer(0)]],\n"
        "    device const float *cfg_in [[buffer(1)]],\n"
        "    device const float *root_in [[buffer(2)]],\n"
        "    device float *psi_out [[buffer(3)]],\n"
        "    device float *th_out [[buffer(4)]],\n"
        "    device float *bal_out [[buffer(5)]],\n"
        "    device float *met_part [[buffer(6)]],\n"
        "    device HydroStat *st [[buffer(7)]],\n"
        "    constant HydroRichP &p [[buffer(8)]],\n"
        "    threadgroup float *smem [[threadgroup(0)]],\n"
        "    uint slid [[thread_index_in_simdgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint n_sg [[simdgroups_per_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    uint col = p.c0 + bid * n_sg + sg_id;\n"
        "    if (col >= p.c1) return;\n"
        "    uint N = p.n_layers, Nt = p.n_steps;\n"
        "    float dz = p.dz, dt = p.dt, dz2 = dz * dz;\n"
        "    bool geom = (p.mask & 1u) != 0u, fixed_pic = (p.mask & 2u) != 0u;\n"
        "    bool has_root = (p.mask & 4u) != 0u, has_bal = (p.mask & 8u) != 0u;\n"
        "    bool need_m = (p.mask & 16u) != 0u;\n"
        "\n"
        "    device const float *cfg = cfg_in + col * 8u;\n"
        "    float th_r = cfg[0], th_s = cfg[1], alpha = cfg[2], n_vg = cfg[3];\n"
        "    float k_sat = cfg[4], psi_top = cfg[5], psi_bot = cfg[6], q_top = cfg[7];\n"
        "    uint lerr = 0u;\n"
        "    if (slid == 0u) {\n"
        "        for (uint k = 0u; k < 8u; k++) if (!isfinite(cfg[k])) lerr |= ST_NONFINITE;\n"
        "        if (lerr == 0u) {\n"
        "            if (th_r < 0.0f || th_s <= th_r || th_s > 1.0f || alpha <= 0.0f ||\n"
        "                n_vg <= 1.01f || n_vg > 20.0f || k_sat <= 0.0f ||\n"
        "                !hyd_pos_ok(alpha) || !hyd_pos_ok(k_sat) || !isfinite(k_sat / dz2)) {\n"
        "                lerr |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    threadgroup float *base_s = smem + sg_id * (6u * N);\n"
        "    threadgroup float *s_psi  = base_s;\n"
        "    threadgroup float *s_psin = s_psi + N;\n"
        "    threadgroup float *s_thn  = s_psin + N;\n"
        "    threadgroup float *s_a    = s_thn + N; // doubles as th\n"
        "    threadgroup float *s_c    = s_a + N;   // doubles as cap\n"
        "    threadgroup float *s_r    = s_c + N;   // doubles as kv & dpsi\n"
        "\n"
        "    uint gbase = col * N;\n"
        "    for (uint k = slid; k < N; k += 32u) {\n"
        "        float pv = psi_in[gbase + k];\n"
        "        if (!isfinite(pv)) lerr |= ST_NONFINITE;\n"
        "        if (has_root) {\n"
        "            float rv = root_in[gbase + k];\n"
        "            if (!isfinite(rv)) lerr |= ST_NONFINITE;\n"
        "            else if (rv < 0.0f) lerr |= ST_RANGE;\n"
        "        }\n"
        "        s_psi[k] = pv;\n"
        "    }\n"
        "    uint sg_err = simd_or(lerr);\n"
        "    if (sg_err != 0u) {\n"
        "        if (slid == 0u) hyd_set_st(st, sg_err);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float m_vg = 1.0f - (1.0f / n_vg);\n"
        "    float k_top_bc = (p.top_bc == 0u) ? vgm_eval_gpu(psi_top, th_r, th_s, alpha, n_vg, m_vg, k_sat).z : k_sat;\n"
        "    float k_bot_bc = (p.bot_bc == 0u) ? vgm_eval_gpu(psi_bot, th_r, th_s, alpha, n_vg, m_vg, k_sat).z : k_sat;\n"
        "\n"
        "    float stor_init_l = 0.0f;\n"
        "    for (uint k = slid; k < N; k += 32u) {\n"
        "        float3 v = vgm_eval_gpu(s_psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat);\n"
        "        s_a[k] = v.x;\n"
        "        stor_init_l += v.x * dz;\n"
        "    }\n"
        "    float stor_init = simd_sum(stor_init_l);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float cum_infil = 0.0f, cum_drain = 0.0f, cum_root = 0.0f;\n"
        "    uint col_pic_tot = 0u;\n"
        "    float ra[8], rc[8], rr[8];\n"
        "\n"
        "    for (uint step = 0u; step < Nt; step++) {\n"
        "        for (uint k = slid; k < N; k += 32u) {\n"
        "            s_psin[k] = s_psi[k];\n"
        "            s_thn[k]  = s_a[k];\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint it_done = 0u;\n"
        "        for (uint it = 0u; it < p.max_picard; it++) {\n"
        "            it_done = it + 1u;\n"
        "            for (uint k = slid; k < N; k += 32u) {\n"
        "                float3 v = vgm_eval_gpu(s_psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat);\n"
        "                s_a[k] = v.x; s_c[k] = v.y; s_r[k] = v.z;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            uint m_cnt = 0u;\n"
        "            for (uint k = slid; k < N; k += 32u, m_cnt++) {\n"
        "                float psik = s_psi[k], thk = s_a[k], capk = s_c[k], kvk = s_r[k];\n"
        "                float a_k = 0.0f, c_k = 0.0f, d_k = (capk + p.storage_ss) / dt;\n"
        "                float qb = 0.0f, qt = 0.0f;\n"
        "                if (k == 0u) {\n"
        "                    if (p.bot_bc == 0u) {\n"
        "                        float kb = rich_fk(k_bot_bc, kvk, geom);\n"
        "                        qb = kb * ((psik - psi_bot) / (0.5f * dz) + 1.0f);\n"
        "                        d_k += (2.0f * kb) / dz2;\n"
        "                    } else if (p.bot_bc == 1u) qb = kvk;\n"
        "                } else {\n"
        "                    float km = rich_fk(s_r[k - 1u], kvk, geom);\n"
        "                    qb = km * ((psik - s_psi[k - 1u]) / dz + 1.0f);\n"
        "                    a_k = -km / dz2; d_k += km / dz2;\n"
        "                }\n"
        "                if (k + 1u == N) {\n"
        "                    if (p.top_bc == 0u) {\n"
        "                        float kt = rich_fk(kvk, k_top_bc, geom);\n"
        "                        qt = kt * ((psi_top - psik) / (0.5f * dz) + 1.0f);\n"
        "                        d_k += (2.0f * kt) / dz2;\n"
        "                    } else qt = q_top;\n"
        "                } else {\n"
        "                    float kp = rich_fk(kvk, s_r[k + 1u], geom);\n"
        "                    qt = kp * ((s_psi[k + 1u] - psik) / dz + 1.0f);\n"
        "                    c_k = -kp / dz2; d_k += kp / dz2;\n"
        "                }\n"
        "                float sk = has_root ? root_in[gbase + k] : 0.0f;\n"
        "                float res = (qt - qb) / dz - (thk - s_thn[k]) / dt\n"
        "                            - (p.storage_ss * (psik - s_psin[k])) / dt - sk;\n"
        "                if (d_k <= 0.0f) d_k = 1.0e-20f;\n"
        "                ra[m_cnt] = a_k / d_k; rc[m_cnt] = c_k / d_k; rr[m_cnt] = res / d_k;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint j = 0u, k = slid; k < N; k += 32u, j++) {\n"
        "                s_a[k] = ra[j]; s_c[k] = rc[j]; s_r[k] = rr[j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            // Lockstep Parallel Cyclic Reduction across N layers\n"
        "            for (uint s = 1u; s < N; s <<= 1u) {\n"
        "                for (uint j = 0u, k = slid; k < N; k += 32u, j++) {\n"
        "                    float al = s_a[k], cr = s_c[k], rl = s_r[k];\n"
        "                    float an = 0.0f, cn = 0.0f, dn = 1.0f, rn = rl;\n"
        "                    if (k >= s && al != 0.0f) {\n"
        "                        uint kl = k - s;\n"
        "                        an = -al * s_a[kl]; dn -= al * s_c[kl]; rn -= al * s_r[kl];\n"
        "                    }\n"
        "                    if (k + s < N && cr != 0.0f) {\n"
        "                        uint kr = k + s;\n"
        "                        cn = -cr * s_c[kr]; dn -= cr * s_a[kr]; rn -= cr * s_r[kr];\n"
        "                    }\n"
        "                    if (dn <= 0.0f) dn = 1.0e-20f;\n"
        "                    ra[j] = an / dn; rc[j] = cn / dn; rr[j] = rn / dn;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint j = 0u, k = slid; k < N; k += 32u, j++) {\n"
        "                    s_a[k] = ra[j]; s_c[k] = rc[j]; s_r[k] = rr[j];\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "\n"
        "            float lmax = 0.0f;\n"
        "            uint bad = 0u;\n"
        "            for (uint k = slid; k < N; k += 32u) {\n"
        "                float dp = s_r[k];\n"
        "                float np = s_psi[k] + dp;\n"
        "                if (!isfinite(np)) { bad = 1u; }\n"
        "                else { s_psi[k] = np; float adp = fabs(dp); if (adp > lmax) lmax = adp; }\n"
        "            }\n"
        "            if (simd_or(bad) != 0u) {\n"
        "                if (slid == 0u) hyd_set_st(st, ST_NONFINITE);\n"
        "                return;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float mx_dp = simd_max(lmax);\n"
        "            if (!fixed_pic && mx_dp <= p.tol) break;\n"
        "        }\n"
        "        col_pic_tot += it_done;\n"
        "\n"
        "        float rt_l = 0.0f;\n"
        "        for (uint k = slid; k < N; k += 32u) {\n"
        "            float3 v = vgm_eval_gpu(s_psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat);\n"
        "            s_a[k] = v.x; s_r[k] = v.z;\n"
        "            if (has_root) rt_l += root_in[gbase + k] * dz * dt;\n"
        "        }\n"
        "        float rt_s = simd_sum(rt_l);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (slid == 0u) {\n"
        "            float qt_e = (p.top_bc == 0u)\n"
        "                ? rich_fk(s_r[N - 1u], k_top_bc, geom) * ((psi_top - s_psi[N - 1u]) / (0.5f * dz) + 1.0f)\n"
        "                : q_top;\n"
        "            float qb_e = (p.bot_bc == 0u)\n"
        "                ? rich_fk(k_bot_bc, s_r[0], geom) * ((s_psi[0] - psi_bot) / (0.5f * dz) + 1.0f)\n"
        "                : (p.bot_bc == 1u ? s_r[0] : 0.0f);\n"
        "            cum_infil += qt_e * dt; cum_drain += qb_e * dt; cum_root += rt_s;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float sf_l = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint k = slid; k < N; k += 32u) {\n"
        "        float pv = s_psi[k], tv = s_a[k];\n"
        "        psi_out[gbase + k] = pv; th_out[gbase + k] = tv;\n"
        "        if (has_bal || need_m) {\n"
        "            sf_l += tv * dz;\n"
        "            hyd_ssq_add(sc, ss, tv);\n"
        "            if (tv > pk) pk = tv;\n"
        "        }\n"
        "    }\n"
        "    if (!has_bal && !need_m) return;\n"
        "    float stor_fin = simd_sum(sf_l);\n"
        "    float pk_s = simd_max(pk);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(sc, ss, simd_shuffle_down(sc, off), simd_shuffle_down(ss, off));\n"
        "    }\n"
        "    if (slid == 0u) {\n"
        "        float merr = (stor_fin - stor_init) - (cum_infil - cum_drain - cum_root);\n"
        "        float mrel = fabs(merr) / (fabs(stor_init) + fabs(cum_infil) + fabs(cum_drain) + 1.0e-12f);\n"
        "        if (has_bal) {\n"
        "            device float *bo = bal_out + col * 8u;\n"
        "            bo[0] = stor_init; bo[1] = stor_fin; bo[2] = cum_infil; bo[3] = cum_drain;\n"
        "            bo[4] = cum_root; bo[5] = merr; bo[6] = mrel; bo[7] = float(col_pic_tot);\n"
        "        }\n"
        "        if (need_m) {\n"
        "            uint o = (col - p.c0) * 5u;\n"
        "            met_part[o + 0u] = stor_fin; met_part[o + 1u] = mrel;\n"
        "            met_part[o + 2u] = sc; met_part[o + 3u] = ss; met_part[o + 4u] = pk_s;\n"
        "            atomic_fetch_max_explicit(&st->max_iters, col_pic_tot, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General global-scratch Richards fallback for n_layers > 256 (1 SG/column)\n"
        "kernel void k_rich_gen(\n"
        "    device const float *psi_in [[buffer(0)]],\n"
        "    device const float *cfg_in [[buffer(1)]],\n"
        "    device const float *root_in [[buffer(2)]],\n"
        "    device float *psi_out [[buffer(3)]],\n"
        "    device float *th_out [[buffer(4)]],\n"
        "    device float *bal_out [[buffer(5)]],\n"
        "    device float *ws [[buffer(6)]],\n"
        "    device float *met_part [[buffer(7)]],\n"
        "    device HydroStat *st [[buffer(8)]],\n"
        "    constant HydroRichP &p [[buffer(9)]],\n"
        "    uint slid [[thread_index_in_simdgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    uint col = p.c0 + bid;\n"
        "    if (col >= p.c1) return;\n"
        "    uint N = p.n_layers, Nt = p.n_steps;\n"
        "    float dz = p.dz, dt = p.dt, dz2 = dz * dz;\n"
        "    bool geom = (p.mask & 1u) != 0u, fixed_pic = (p.mask & 2u) != 0u;\n"
        "    bool has_root = (p.mask & 4u) != 0u, has_bal = (p.mask & 8u) != 0u;\n"
        "    bool need_m = (p.mask & 16u) != 0u;\n"
        "\n"
        "    device const float *cfg = cfg_in + col * 8u;\n"
        "    float th_r = cfg[0], th_s = cfg[1], alpha = cfg[2], n_vg = cfg[3];\n"
        "    float k_sat = cfg[4], psi_top = cfg[5], psi_bot = cfg[6], q_top = cfg[7];\n"
        "    uint lerr = 0u;\n"
        "    if (slid == 0u) {\n"
        "        for (uint k = 0u; k < 8u; k++) if (!isfinite(cfg[k])) lerr |= ST_NONFINITE;\n"
        "        if (lerr == 0u) {\n"
        "            if (th_r < 0.0f || th_s <= th_r || th_s > 1.0f || alpha <= 0.0f ||\n"
        "                n_vg <= 1.01f || n_vg > 20.0f || k_sat <= 0.0f ||\n"
        "                !hyd_pos_ok(alpha) || !hyd_pos_ok(k_sat) || !isfinite(k_sat / dz2)) {\n"
        "                lerr |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    device float *w = ws + bid * (8u * N);\n"
        "    device float *s_psi = w, *s_psin = w + N, *s_thn = w + 2u * N;\n"
        "    device float *s_th = w + 3u * N, *s_cap = w + 4u * N, *s_kv = w + 5u * N;\n"
        "    device float *s_cp = w + 6u * N, *s_rp = w + 7u * N;\n"
        "\n"
        "    uint gbase = col * N;\n"
        "    for (uint k = slid; k < N; k += 32u) {\n"
        "        float pv = psi_in[gbase + k];\n"
        "        if (!isfinite(pv)) lerr |= ST_NONFINITE;\n"
        "        if (has_root) {\n"
        "            float rv = root_in[gbase + k];\n"
        "            if (!isfinite(rv)) lerr |= ST_NONFINITE;\n"
        "            else if (rv < 0.0f) lerr |= ST_RANGE;\n"
        "        }\n"
        "        s_psi[k] = pv;\n"
        "    }\n"
        "    uint sg_err = simd_or(lerr);\n"
        "    if (sg_err != 0u) {\n"
        "        if (slid == 0u) hyd_set_st(st, sg_err);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float m_vg = 1.0f - (1.0f / n_vg);\n"
        "    float k_top_bc = (p.top_bc == 0u) ? vgm_eval_gpu(psi_top, th_r, th_s, alpha, n_vg, m_vg, k_sat).z : k_sat;\n"
        "    float k_bot_bc = (p.bot_bc == 0u) ? vgm_eval_gpu(psi_bot, th_r, th_s, alpha, n_vg, m_vg, k_sat).z : k_sat;\n"
        "    float stor_init_l = 0.0f;\n"
        "    for (uint k = slid; k < N; k += 32u) {\n"
        "        float3 v = vgm_eval_gpu(s_psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat);\n"
        "        s_th[k] = v.x; stor_init_l += v.x * dz;\n"
        "    }\n"
        "    float stor_init = simd_sum(stor_init_l);\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    float cum_infil = 0.0f, cum_drain = 0.0f, cum_root = 0.0f;\n"
        "    uint col_pic_tot = 0u;\n"
        "    for (uint step = 0u; step < Nt; step++) {\n"
        "        for (uint k = slid; k < N; k += 32u) { s_psin[k] = s_psi[k]; s_thn[k] = s_th[k]; }\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "        uint it_done = 0u;\n"
        "        for (uint it = 0u; it < p.max_picard; it++) {\n"
        "            it_done = it + 1u;\n"
        "            for (uint k = slid; k < N; k += 32u) {\n"
        "                float3 v = vgm_eval_gpu(s_psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat);\n"
        "                s_th[k] = v.x; s_cap[k] = v.y; s_kv[k] = v.z;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            uint bad_f = 0u;\n"
        "            float mx_dp = 0.0f;\n"
        "            if (slid == 0u) {\n"
        "                float pc = 0.0f, pr = 0.0f;\n"
        "                for (uint k = 0u; k < N; k++) {\n"
        "                    float psik = s_psi[k], kvk = s_kv[k];\n"
        "                    float a_k = 0.0f, c_k = 0.0f, d_k = (s_cap[k] + p.storage_ss) / dt;\n"
        "                    float qb = 0.0f, qt = 0.0f;\n"
        "                    if (k == 0u) {\n"
        "                        if (p.bot_bc == 0u) { float kb = rich_fk(k_bot_bc, kvk, geom); qb = kb * ((psik - psi_bot) / (0.5f * dz) + 1.0f); d_k += (2.0f * kb) / dz2; }\n"
        "                        else if (p.bot_bc == 1u) qb = kvk;\n"
        "                    } else { float km = rich_fk(s_kv[k - 1u], kvk, geom); qb = km * ((psik - s_psi[k - 1u]) / dz + 1.0f); a_k = -km / dz2; d_k += km / dz2; }\n"
        "                    if (k + 1u == N) {\n"
        "                        if (p.top_bc == 0u) { float kt = rich_fk(kvk, k_top_bc, geom); qt = kt * ((psi_top - psik) / (0.5f * dz) + 1.0f); d_k += (2.0f * kt) / dz2; }\n"
        "                        else qt = q_top;\n"
        "                    } else { float kp = rich_fk(kvk, s_kv[k + 1u], geom); qt = kp * ((s_psi[k + 1u] - psik) / dz + 1.0f); c_k = -kp / dz2; d_k += kp / dz2; }\n"
        "                    float sk = has_root ? root_in[gbase + k] : 0.0f;\n"
        "                    float res = (qt - qb) / dz - (s_th[k] - s_thn[k]) / dt - (p.storage_ss * (psik - s_psin[k])) / dt - sk;\n"
        "                    float dn = d_k - a_k * pc; if (dn <= 0.0f) dn = 1.0e-20f;\n"
        "                    pc = c_k / dn; pr = (res - a_k * pr) / dn;\n"
        "                    s_cp[k] = pc; s_rp[k] = pr;\n"
        "                }\n"
        "                float d_nxt = 0.0f;\n"
        "                for (int ki = int(N) - 1; ki >= 0; ki--) {\n"
        "                    uint k = uint(ki);\n"
        "                    float dp = s_rp[k] - s_cp[k] * d_nxt; d_nxt = dp;\n"
        "                    float np = s_psi[k] + dp;\n"
        "                    if (!isfinite(np)) { bad_f = 1u; break; }\n"
        "                    s_psi[k] = np; float adp = fabs(dp); if (adp > mx_dp) mx_dp = adp;\n"
        "                }\n"
        "            }\n"
        "            uint bad_all = simd_broadcast(bad_f, 0);\n"
        "            float mx_all = simd_broadcast(mx_dp, 0);\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            if (bad_all != 0u) {\n"
        "                if (slid == 0u) hyd_set_st(st, ST_NONFINITE);\n"
        "                return;\n"
        "            }\n"
        "            if (!fixed_pic && mx_all <= p.tol) break;\n"
        "        }\n"
        "        col_pic_tot += it_done;\n"
        "        float rt_l = 0.0f;\n"
        "        for (uint k = slid; k < N; k += 32u) {\n"
        "            float3 v = vgm_eval_gpu(s_psi[k], th_r, th_s, alpha, n_vg, m_vg, k_sat);\n"
        "            s_th[k] = v.x; s_kv[k] = v.z;\n"
        "            if (has_root) rt_l += root_in[gbase + k] * dz * dt;\n"
        "        }\n"
        "        float rt_s = simd_sum(rt_l);\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "        if (slid == 0u) {\n"
        "            float qt_e = (p.top_bc == 0u) ? rich_fk(s_kv[N - 1u], k_top_bc, geom) * ((psi_top - s_psi[N - 1u]) / (0.5f * dz) + 1.0f) : q_top;\n"
        "            float qb_e = (p.bot_bc == 0u) ? rich_fk(k_bot_bc, s_kv[0], geom) * ((s_psi[0] - psi_bot) / (0.5f * dz) + 1.0f) : (p.bot_bc == 1u ? s_kv[0] : 0.0f);\n"
        "            cum_infil += qt_e * dt; cum_drain += qb_e * dt; cum_root += rt_s;\n"
        "        }\n"
        "    }\n"
        "    float sf_l = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint k = slid; k < N; k += 32u) {\n"
        "        float pv = s_psi[k], tv = s_th[k];\n"
        "        psi_out[gbase + k] = pv; th_out[gbase + k] = tv;\n"
        "        if (has_bal || need_m) { sf_l += tv * dz; hyd_ssq_add(sc, ss, tv); if (tv > pk) pk = tv; }\n"
        "    }\n"
        "    if (!has_bal && !need_m) return;\n"
        "    float stor_fin = simd_sum(sf_l), pk_s = simd_max(pk);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(sc, ss, simd_shuffle_down(sc, off), simd_shuffle_down(ss, off));\n"
        "    }\n"
        "    if (slid == 0u) {\n"
        "        float merr = (stor_fin - stor_init) - (cum_infil - cum_drain - cum_root);\n"
        "        float mrel = fabs(merr) / (fabs(stor_init) + fabs(cum_infil) + fabs(cum_drain) + 1.0e-12f);\n"
        "        if (has_bal) {\n"
        "            device float *bo = bal_out + col * 8u;\n"
        "            bo[0] = stor_init; bo[1] = stor_fin; bo[2] = cum_infil; bo[3] = cum_drain;\n"
        "            bo[4] = cum_root; bo[5] = merr; bo[6] = mrel; bo[7] = float(col_pic_tot);\n"
        "        }\n"
        "        if (need_m) {\n"
        "            uint o = bid * 5u;\n"
        "            met_part[o + 0u] = stor_fin; met_part[o + 1u] = mrel;\n"
        "            met_part[o + 2u] = sc; met_part[o + 3u] = ss; met_part[o + 4u] = pk_s;\n"
        "            atomic_fetch_max_explicit(&st->max_iters, col_pic_tot, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 4: 2D Unconfined/Confined Aquifer Groundwater Solver\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void k_aq_val_init(\n"
        "    device const float *h_in [[buffer(0)]],\n"
        "    device const float *tk_in [[buffer(1)]],\n"
        "    device const float *zb_in [[buffer(2)]],\n"
        "    device const float *w_in [[buffer(3)]],\n"
        "    device const float *bc_in [[buffer(4)]],\n"
        "    device const float *rc_in [[buffer(5)]],\n"
        "    device const float *rs_in [[buffer(6)]],\n"
        "    device float *h_out [[buffer(7)]],\n"
        "    device float *h_prev [[buffer(8)]],\n"
        "    device HydroStat *st [[buffer(9)]],\n"
        "    constant HydroAqP &p [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = p.nx * p.ny;\n"
        "    if (gid >= n) return;\n"
        "    float hv = h_in[gid], kv = tk_in[gid];\n"
        "    uint lerr = 0u;\n"
        "    if (!isfinite(hv) || !isfinite(kv)) lerr |= ST_NONFINITE;\n"
        "    else if (kv <= 0.0f || !hyd_pos_ok(kv)) lerr |= ST_RANGE;\n"
        "    if ((p.mask & 8u) != 0u && !isfinite(zb_in[gid])) lerr |= ST_NONFINITE;\n"
        "    if ((p.mask & 16u) != 0u && !isfinite(w_in[gid])) lerr |= ST_NONFINITE;\n"
        "    if ((p.mask & 32u) != 0u && !isfinite(bc_in[gid])) lerr |= ST_NONFINITE;\n"
        "    if ((p.mask & 64u) != 0u) {\n"
        "        float rc = rc_in[gid], rs = rs_in[gid];\n"
        "        if (!isfinite(rc) || !isfinite(rs)) lerr |= ST_NONFINITE;\n"
        "        else if (rc < 0.0f) lerr |= ST_RANGE;\n"
        "    }\n"
        "    if (lerr != 0u) { hyd_set_st(st, lerr); return; }\n"
        "    h_out[gid] = hv; h_prev[gid] = hv;\n"
        "}\n"
        "\n"
        "kernel void k_aq_copy_h(device const float *src [[buffer(0)]],\n"
        "                        device float *dst [[buffer(1)]],\n"
        "                        device HydroStat *st [[buffer(2)]],\n"
        "                        constant uint &n [[buffer(3)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n && !hyd_has_err(st)) dst[gid] = src[gid];\n"
        "}\n"
        "\n"
        "kernel void k_aq_build_t(\n"
        "    device const float *tk [[buffer(0)]],\n"
        "    device const float *h [[buffer(1)]],\n"
        "    device const float *zb [[buffer(2)]],\n"
        "    device float *tx [[buffer(3)]],\n"
        "    device float *ty [[buffer(4)]],\n"
        "    device HydroStat *st [[buffer(5)]],\n"
        "    constant HydroAqP &p [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= p.nx || gid.y >= p.ny || hyd_has_err(st)) return;\n"
        "    uint idx = gid.y * p.nx + gid.x;\n"
        "    bool unc = (p.mask & 1u) != 0u, has_zb = (p.mask & 8u) != 0u;\n"
        "    float kc = tk[idx];\n"
        "    float bc_s = unc ? fmax(h[idx] - (has_zb ? zb[idx] : 0.0f), p.h_min_sat) : 1.0f;\n"
        "    if (gid.x + 1u < p.nx) {\n"
        "        float kh = hyd_harm2(kc, tk[idx + 1u]);\n"
        "        float br = unc ? fmax(h[idx + 1u] - (has_zb ? zb[idx + 1u] : 0.0f), p.h_min_sat) : 1.0f;\n"
        "        float tv = kh * (unc ? 0.5f * (bc_s + br) : 1.0f) * p.idx2;\n"
        "        if (!isfinite(tv)) { hyd_set_st(st, ST_NONFINITE); tv = 0.0f; }\n"
        "        tx[idx] = tv;\n"
        "    } else tx[idx] = 0.0f;\n"
        "    if (gid.y + 1u < p.ny) {\n"
        "        uint tidx = idx + p.nx;\n"
        "        float kh = hyd_harm2(kc, tk[tidx]);\n"
        "        float bt = unc ? fmax(h[tidx] - (has_zb ? zb[tidx] : 0.0f), p.h_min_sat) : 1.0f;\n"
        "        float tv = kh * (unc ? 0.5f * (bc_s + bt) : 1.0f) * p.idy2;\n"
        "        if (!isfinite(tv)) { hyd_set_st(st, ST_NONFINITE); tv = 0.0f; }\n"
        "        ty[idx] = tv;\n"
        "    } else ty[idx] = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void k_aq_build_dr(\n"
        "    device const float *tx [[buffer(0)]],\n"
        "    device const float *ty [[buffer(1)]],\n"
        "    device const float *h_in [[buffer(2)]],\n"
        "    device const float *h_prev [[buffer(3)]],\n"
        "    device const float *w_in [[buffer(4)]],\n"
        "    device const float *bc_in [[buffer(5)]],\n"
        "    device const float *rc_in [[buffer(6)]],\n"
        "    device const float *rs_in [[buffer(7)]],\n"
        "    device float *diag [[buffer(8)]],\n"
        "    device float *inv_d [[buffer(9)]],\n"
        "    device float *rhs [[buffer(10)]],\n"
        "    device HydroStat *st [[buffer(11)]],\n"
        "    constant HydroAqP &p [[buffer(12)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= p.nx || gid.y >= p.ny || hyd_has_err(st)) return;\n"
        "    uint idx = gid.y * p.nx + gid.x;\n"
        "    bool has_w = (p.mask & 16u) != 0u, has_bc = (p.mask & 32u) != 0u, has_riv = (p.mask & 64u) != 0u;\n"
        "    if (has_bc && bc_in[idx] > 0.5f) {\n"
        "        diag[idx] = 1.0f; inv_d[idx] = 1.0f; rhs[idx] = h_in[idx];\n"
        "        return;\n"
        "    }\n"
        "    float tW = gid.x > 0u ? tx[idx - 1u] : 0.0f;\n"
        "    float tE = gid.x + 1u < p.nx ? tx[idx] : 0.0f;\n"
        "    float tS = gid.y > 0u ? ty[idx - p.nx] : 0.0f;\n"
        "    float tN = gid.y + 1u < p.ny ? ty[idx] : 0.0f;\n"
        "    float cr = has_riv ? rc_in[idx] : 0.0f;\n"
        "    float d = tW + tE + tS + tN + p.s_dt + cr;\n"
        "    if (d <= 0.0f) d = 1.0e-20f;\n"
        "    float idv = 1.0f / d;\n"
        "    if (!isfinite(d) || !(idv >= 1.17549435e-38f) || !isfinite(idv)) {\n"
        "        hyd_set_st(st, ST_NONFINITE);\n"
        "        diag[idx] = 1.0f; inv_d[idx] = 1.0f; rhs[idx] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    diag[idx] = d; inv_d[idx] = idv;\n"
        "    float b = (has_w ? w_in[idx] : 0.0f) + p.s_dt * h_prev[idx] + (cr > 0.0f ? cr * rs_in[idx] : 0.0f);\n"
        "    if (has_bc) {\n"
        "        if (gid.x > 0u && bc_in[idx - 1u] > 0.5f) b += tW * h_in[idx - 1u];\n"
        "        if (gid.x + 1u < p.nx && bc_in[idx + 1u] > 0.5f) b += tE * h_in[idx + 1u];\n"
        "        if (gid.y > 0u && bc_in[idx - p.nx] > 0.5f) b += tS * h_in[idx - p.nx];\n"
        "        if (gid.y + 1u < p.ny && bc_in[idx + p.nx] > 0.5f) b += tN * h_in[idx + p.nx];\n"
        "    }\n"
        "    if (!isfinite(b)) { hyd_set_st(st, ST_NONFINITE); b = 0.0f; }\n"
        "    rhs[idx] = b;\n"
        "}\n"
        "\n"
        "kernel void k_aq_pcg_init(\n"
        "    device const float *tx [[buffer(0)]],\n"
        "    device const float *ty [[buffer(1)]],\n"
        "    device const float *diag [[buffer(2)]],\n"
        "    device const float *inv_d [[buffer(3)]],\n"
        "    device const float *rhs [[buffer(4)]],\n"
        "    device const float *bc_in [[buffer(5)]],\n"
        "    device const float *h_in [[buffer(6)]],\n"
        "    device float *h [[buffer(7)]],\n"
        "    device float *r_v [[buffer(8)]],\n"
        "    device float *z_v [[buffer(9)]],\n"
        "    device float *p_v [[buffer(10)]],\n"
        "    device float4 *red_part [[buffer(11)]],\n"
        "    device HydroStat *st [[buffer(12)]],\n"
        "    constant HydroAqP &p [[buffer(13)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = hyd_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint n = p.nx * p.ny, stride = nbg * 256u;\n"
        "    bool has_bc = (p.mask & 32u) != 0u;\n"
        "    float rz = 0.0f, rr = 0.0f, bb = 0.0f;\n"
        "    for (uint idx = bid * 256u + tid; idx < n; idx += stride) {\n"
        "        uint j = idx / p.nx, i = idx - j * p.nx;\n"
        "        if (has_bc && bc_in[idx] > 0.5f) {\n"
        "            h[idx] = h_in[idx]; r_v[idx] = 0.0f; z_v[idx] = 0.0f; p_v[idx] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float ah = diag[idx] * h[idx];\n"
        "        if (i > 0u && !(has_bc && bc_in[idx - 1u] > 0.5f)) ah -= tx[idx - 1u] * h[idx - 1u];\n"
        "        if (i + 1u < p.nx && !(has_bc && bc_in[idx + 1u] > 0.5f)) ah -= tx[idx] * h[idx + 1u];\n"
        "        if (j > 0u && !(has_bc && bc_in[idx - p.nx] > 0.5f)) ah -= ty[idx - p.nx] * h[idx - p.nx];\n"
        "        if (j + 1u < p.ny && !(has_bc && bc_in[idx + p.nx] > 0.5f)) ah -= ty[idx] * h[idx + p.nx];\n"
        "        float rv = rhs[idx] - ah, zv = rv * inv_d[idx];\n"
        "        r_v[idx] = rv; z_v[idx] = zv; p_v[idx] = zv;\n"
        "        rz += rv * zv; rr += rv * rv; bb += rhs[idx] * rhs[idx];\n"
        "    }\n"
        "    threadgroup float sh0[8], sh1[8], sh2[8];\n"
        "    float r0 = simd_sum(rz), r1 = simd_sum(rr), r2 = simd_sum(bb);\n"
        "    if ((tid & 31u) == 0u) { uint sg = tid >> 5u; sh0[sg] = r0; sh1[sg] = r1; sh2[sg] = r2; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) { t0 += sh0[k]; t1 += sh1[k]; t2 += sh2[k]; }\n"
        "        red_part[bid] = float4(t0, t1, t2, 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_aq_pcg_init_fin(device const float4 *red_part [[buffer(0)]],\n"
        "                              device AqPcgSt *pst [[buffer(1)]],\n"
        "                              device HydroStat *st [[buffer(2)]],\n"
        "                              constant HydroAqP &p [[buffer(3)]],\n"
        "                              constant uint &n_blks [[buffer(4)]],\n"
        "                              uint slid [[thread_index_in_simdgroup]]) {\n"
        "    uint skip = simd_broadcast(hyd_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;\n"
        "    for (uint i = slid; i < n_blks; i += 32u) {\n"
        "        float4 v = red_part[i]; t0 += v.x; t1 += v.y; t2 += v.z;\n"
        "    }\n"
        "    t0 = simd_sum(t0); t1 = simd_sum(t1); t2 = simd_sum(t2);\n"
        "    if (slid == 0u) {\n"
        "        pst->rz_old = t0; pst->rr = t1; pst->rhs_norm2 = t2;\n"
        "        float tol2 = p.tol * p.tol * (t2 + 1.0e-24f);\n"
        "        pst->tol2 = tol2;\n"
        "        bool fixed_it = (p.mask & 4u) != 0u;\n"
        "        pst->done = ((!fixed_it && (t1 <= tol2 || t0 <= 1.0e-36f)) || t0 <= 0.0f || !isfinite(t0)) ? 1u : 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 32x16 halo-tiled SRAM SpMV + dot(p, Ap) (32x8 threads = 256T/TG)\n"
        "kernel void k_aq_spmv_dot(\n"
        "    device const float *p_v [[buffer(0)]],\n"
        "    device const float *tx [[buffer(1)]],\n"
        "    device const float *ty [[buffer(2)]],\n"
        "    device const float *diag [[buffer(3)]],\n"
        "    device const float *bc_in [[buffer(4)]],\n"
        "    device float *ap_v [[buffer(5)]],\n"
        "    device float *dot_part [[buffer(6)]],\n"
        "    device const AqPcgSt *pst [[buffer(7)]],\n"
        "    device HydroStat *st [[buffer(8)]],\n"
        "    constant HydroAqP &p [[buffer(9)]],\n"
        "    uint2 tid2 [[thread_position_in_threadgroup]],\n"
        "    uint2 bid2 [[threadgroup_position_in_grid]],\n"
        "    uint2 nbg2 [[threadgroups_per_grid]]) {\n"
        "    uint tid = tid2.y * 32u + tid2.x;\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (hyd_has_err(st) || pst->done != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    threadgroup float tile[18][34];\n"
        "    bool has_bc = (p.mask & 32u) != 0u;\n"
        "    int bx = int(bid2.x) * 32 - 1, by = int(bid2.y) * 16 - 1;\n"
        "    for (uint k = tid; k < 612u; k += 256u) {\n"
        "        uint ly = k / 34u, lx = k - ly * 34u;\n"
        "        int gx = bx + int(lx), gy = by + int(ly);\n"
        "        float pv = 0.0f;\n"
        "        if (gx >= 0 && gx < int(p.nx) && gy >= 0 && gy < int(p.ny)) {\n"
        "            uint gidx = uint(gy) * p.nx + uint(gx);\n"
        "            pv = (has_bc && bc_in[gidx] > 0.5f) ? 0.0f : p_v[gidx];\n"
        "        }\n"
        "        tile[ly][lx] = pv;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float lpap = 0.0f;\n"
        "    uint gx = bid2.x * 32u + tid2.x;\n"
        "    for (uint row_k = 0u; row_k < 2u; row_k++) {\n"
        "        uint gy = bid2.y * 16u + tid2.y + row_k * 8u;\n"
        "        if (gx < p.nx && gy < p.ny) {\n"
        "            uint idx = gy * p.nx + gx;\n"
        "            uint lx = tid2.x + 1u, ly = tid2.y + row_k * 8u + 1u;\n"
        "            float pc = tile[ly][lx];\n"
        "            float val;\n"
        "            if (has_bc && bc_in[idx] > 0.5f) {\n"
        "                val = p_v[idx];\n"
        "                lpap += val * val;\n"
        "            } else {\n"
        "                val = diag[idx] * pc;\n"
        "                if (gx > 0u) val -= tx[idx - 1u] * tile[ly][lx - 1u];\n"
        "                if (gx + 1u < p.nx) val -= tx[idx] * tile[ly][lx + 1u];\n"
        "                if (gy > 0u) val -= ty[idx - p.nx] * tile[ly - 1u][lx];\n"
        "                if (gy + 1u < p.ny) val -= ty[idx] * tile[ly + 1u][lx];\n"
        "                lpap += pc * val;\n"
        "            }\n"
        "            ap_v[idx] = val;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float s_p[8];\n"
        "    float sp = simd_sum(lpap);\n"
        "    if ((tid & 31u) == 0u) s_p[tid >> 5u] = sp;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float tot = 0.0f; for (uint k = 0u; k < 8u; k++) tot += s_p[k];\n"
        "        dot_part[bid2.y * nbg2.x + bid2.x] = tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_aq_alpha_fin(device const float *dot_part [[buffer(0)]],\n"
        "                           device AqPcgSt *pst [[buffer(1)]],\n"
        "                           device HydroStat *st [[buffer(2)]],\n"
        "                           constant uint &n_blks [[buffer(3)]],\n"
        "                           uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (hyd_has_err(st) || pst->done != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float sum = 0.0f;\n"
        "    for (uint i = tid; i < n_blks; i += 256u) sum += dot_part[i];\n"
        "    threadgroup float s_p[8];\n"
        "    float sp = simd_sum(sum);\n"
        "    if ((tid & 31u) == 0u) s_p[tid >> 5u] = sp;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float pap = 0.0f; for (uint k = 0u; k < 8u; k++) pap += s_p[k];\n"
        "        if (pap <= 1.0e-38f || !isfinite(pap)) { pst->done = 1u; pst->alpha = 0.0f; }\n"
        "        else {\n"
        "            float al = pst->rz_old / pap;\n"
        "            if (!isfinite(al)) { hyd_set_st(st, ST_NONFINITE); pst->done = 1u; }\n"
        "            else { pst->alpha = al; pst->iters_used += 1u; }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_aq_upd_dot(\n"
        "    device float *h [[buffer(0)]],\n"
        "    device const float *p_v [[buffer(1)]],\n"
        "    device float *r_v [[buffer(2)]],\n"
        "    device const float *ap_v [[buffer(3)]],\n"
        "    device const float *inv_d [[buffer(4)]],\n"
        "    device float *z_v [[buffer(5)]],\n"
        "    device float2 *red_part [[buffer(6)]],\n"
        "    device const AqPcgSt *pst [[buffer(7)]],\n"
        "    device HydroStat *st [[buffer(8)]],\n"
        "    constant uint &n [[buffer(9)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (hyd_has_err(st) || pst->done != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float al = pst->alpha;\n"
        "    uint stride = nbg * 256u;\n"
        "    float rz = 0.0f, rr = 0.0f;\n"
        "    for (uint i = bid * 256u + tid; i < n; i += stride) {\n"
        "        h[i] += al * p_v[i];\n"
        "        float rv = r_v[i] - al * ap_v[i];\n"
        "        float zv = rv * inv_d[i];\n"
        "        r_v[i] = rv; z_v[i] = zv;\n"
        "        rz += rv * zv; rr += rv * rv;\n"
        "    }\n"
        "    threadgroup float sh0[8], sh1[8];\n"
        "    float r0 = simd_sum(rz), r1 = simd_sum(rr);\n"
        "    if ((tid & 31u) == 0u) { uint sg = tid >> 5u; sh0[sg] = r0; sh1[sg] = r1; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float t0 = 0.0f, t1 = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) { t0 += sh0[k]; t1 += sh1[k]; }\n"
        "        red_part[bid] = float2(t0, t1);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_aq_beta_fin(device const float2 *red_part [[buffer(0)]],\n"
        "                          device AqPcgSt *pst [[buffer(1)]],\n"
        "                          device HydroStat *st [[buffer(2)]],\n"
        "                          constant uint2 &meta [[buffer(3)]],\n"
        "                          uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (hyd_has_err(st) || pst->done != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float sh0 = 0.0f, sh1 = 0.0f;\n"
        "    for (uint i = tid; i < meta.x; i += 256u) { float2 v = red_part[i]; sh0 += v.x; sh1 += v.y; }\n"
        "    threadgroup float t0[8], t1[8];\n"
        "    float r0 = simd_sum(sh0), r1 = simd_sum(sh1);\n"
        "    if ((tid & 31u) == 0u) { uint sg = tid >> 5u; t0[sg] = r0; t1[sg] = r1; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float rzn = 0.0f, rr = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) { rzn += t0[k]; rr += t1[k]; }\n"
        "        if (!isfinite(rzn) || !isfinite(rr)) { hyd_set_st(st, ST_NONFINITE); pst->done = 1u; }\n"
        "        else if ((meta.y == 0u && rr <= pst->tol2) || pst->rz_old <= 0.0f) { pst->done = 1u; pst->beta = 0.0f; }\n"
        "        else {\n"
        "            float be = rzn / pst->rz_old;\n"
        "            if (!isfinite(be)) { pst->done = 1u; pst->beta = 0.0f; }\n"
        "            else { pst->beta = be; pst->rz_old = rzn; pst->rr = rr; }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_aq_p_upd(device const float *z_v [[buffer(0)]],\n"
        "                       device float *p_v [[buffer(1)]],\n"
        "                       device const AqPcgSt *pst [[buffer(2)]],\n"
        "                       device HydroStat *st [[buffer(3)]],\n"
        "                       constant uint &n [[buffer(4)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= n || hyd_has_err(st) || pst->done != 0u) return;\n"
        "    p_v[gid] = z_v[gid] + pst->beta * p_v[gid];\n"
        "}\n"
        "\n"
        "kernel void k_aq_rbsor(\n"
        "    device const float *tx [[buffer(0)]],\n"
        "    device const float *ty [[buffer(1)]],\n"
        "    device const float *inv_d [[buffer(2)]],\n"
        "    device const float *rhs [[buffer(3)]],\n"
        "    device const float *bc_in [[buffer(4)]],\n"
        "    device const float *h_in [[buffer(5)]],\n"
        "    device float *h [[buffer(6)]],\n"
        "    device HydroStat *st [[buffer(7)]],\n"
        "    constant HydroAqP &p [[buffer(8)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint gy = gid.y, gx = gid.x * 2u + ((gy + p.color) & 1u);\n"
        "    if (gx >= p.nx || gy >= p.ny || hyd_has_err(st)) return;\n"
        "    uint idx = gy * p.nx + gx;\n"
        "    bool has_bc = (p.mask & 32u) != 0u;\n"
        "    if (has_bc && bc_in[idx] > 0.5f) { h[idx] = h_in[idx]; return; }\n"
        "    float num = rhs[idx];\n"
        "    if (gx > 0u && !(has_bc && bc_in[idx - 1u] > 0.5f)) num += tx[idx - 1u] * h[idx - 1u];\n"
        "    if (gx + 1u < p.nx && !(has_bc && bc_in[idx + 1u] > 0.5f)) num += tx[idx] * h[idx + 1u];\n"
        "    if (gy > 0u && !(has_bc && bc_in[idx - p.nx] > 0.5f)) num += ty[idx - p.nx] * h[idx - p.nx];\n"
        "    if (gy + 1u < p.ny && !(has_bc && bc_in[idx + p.nx] > 0.5f)) num += ty[idx] * h[idx + p.nx];\n"
        "    float gs = num * inv_d[idx];\n"
        "    h[idx] = h[idx] + p.omega * (gs - h[idx]);\n"
        "}\n"
        "\n"
        "kernel void k_aq_post_part(\n"
        "    device const float *h [[buffer(0)]],\n"
        "    device const float *tx [[buffer(1)]],\n"
        "    device const float *ty [[buffer(2)]],\n"
        "    device const float *diag [[buffer(3)]],\n"
        "    device const float *rhs [[buffer(4)]],\n"
        "    device const float *bc_in [[buffer(5)]],\n"
        "    device const float *w_in [[buffer(6)]],\n"
        "    device float *qx_out [[buffer(7)]],\n"
        "    device float *qy_out [[buffer(8)]],\n"
        "    device float *red_part [[buffer(9)]],\n"
        "    device HydroStat *st [[buffer(10)]],\n"
        "    constant HydroAqP &p [[buffer(11)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = hyd_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint n = p.nx * p.ny, stride = nbg * 256u;\n"
        "    bool has_w = (p.mask & 16u) != 0u, has_bc = (p.mask & 32u) != 0u;\n"
        "    bool has_qx = (p.mask & 128u) != 0u, has_qy = (p.mask & 256u) != 0u;\n"
        "    bool want_r = (p.mask & (512u | 1024u)) != 0u;\n"
        "    float hmn = 3.402823466e+38f, hmx = -3.402823466e+38f, hpk = 0.0f, hsum = 0.0f;\n"
        "    float sc = 0.0f, ss = 0.0f, rsq = 0.0f, bsq = 0.0f, fin = 0.0f, fout = 0.0f;\n"
        "    float ca = p.dx * p.dy;\n"
        "    uint bad = 0u;\n"
        "    for (uint idx = bid * 256u + tid; idx < n; idx += stride) {\n"
        "        uint j = idx / p.nx, i = idx - j * p.nx;\n"
        "        float hv = h[idx];\n"
        "        if (!isfinite(hv)) { bad = 1u; continue; }\n"
        "        if (has_qx) {\n"
        "            float qL = i > 0u ? -tx[idx - 1u] * p.dx * (hv - h[idx - 1u]) : 0.0f;\n"
        "            float qR = i + 1u < p.nx ? -tx[idx] * p.dx * (h[idx + 1u] - hv) : 0.0f;\n"
        "            qx_out[idx] = (i > 0u && i + 1u < p.nx) ? 0.5f * (qL + qR) : (i > 0u ? qL : qR);\n"
        "        }\n"
        "        if (has_qy) {\n"
        "            float qB = j > 0u ? -ty[idx - p.nx] * p.dy * (hv - h[idx - p.nx]) : 0.0f;\n"
        "            float qT = j + 1u < p.ny ? -ty[idx] * p.dy * (h[idx + p.nx] - hv) : 0.0f;\n"
        "            qy_out[idx] = (j > 0u && j + 1u < p.ny) ? 0.5f * (qB + qT) : (j > 0u ? qB : qT);\n"
        "        }\n"
        "        if (want_r) {\n"
        "            if (hv < hmn) hmn = hv; if (hv > hmx) hmx = hv;\n"
        "            float ahv = fabs(hv); if (ahv > hpk) hpk = ahv;\n"
        "            hsum += hv; hyd_ssq_add(sc, ss, hv);\n"
        "            if (!(has_bc && bc_in[idx] > 0.5f)) {\n"
        "                float ah = diag[idx] * hv;\n"
        "                if (i > 0u && !(has_bc && bc_in[idx - 1u] > 0.5f)) ah -= tx[idx - 1u] * h[idx - 1u];\n"
        "                if (i + 1u < p.nx && !(has_bc && bc_in[idx + 1u] > 0.5f)) ah -= tx[idx] * h[idx + 1u];\n"
        "                if (j > 0u && !(has_bc && bc_in[idx - p.nx] > 0.5f)) ah -= ty[idx - p.nx] * h[idx - p.nx];\n"
        "                if (j + 1u < p.ny && !(has_bc && bc_in[idx + p.nx] > 0.5f)) ah -= ty[idx] * h[idx + p.nx];\n"
        "                float rv = rhs[idx] - ah;\n"
        "                rsq += rv * rv; bsq += rhs[idx] * rhs[idx];\n"
        "                if (has_w) { float wv = w_in[idx] * ca; if (wv >= 0.0f) fin += wv; else fout -= wv; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (bad != 0u) hyd_set_st(st, ST_NONFINITE);\n"
        "    if (!want_r) return;\n"
        "    threadgroup float s[10][8];\n"
        "    float v0 = simd_min(hmn), v1 = simd_max(hmx), v2 = simd_max(hpk), v3 = simd_sum(hsum);\n"
        "    float v6 = simd_sum(rsq), v7 = simd_sum(bsq), v8 = simd_sum(fin), v9 = simd_sum(fout);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(sc, ss, simd_shuffle_down(sc, off), simd_shuffle_down(ss, off));\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) {\n"
        "        uint sg = tid >> 5u;\n"
        "        s[0][sg] = v0; s[1][sg] = v1; s[2][sg] = v2; s[3][sg] = v3; s[4][sg] = sc;\n"
        "        s[5][sg] = ss; s[6][sg] = v6; s[7][sg] = v7; s[8][sg] = v8; s[9][sg] = v9;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float o0 = 3.402823466e+38f, o1 = -3.402823466e+38f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f;\n"
        "        float o6 = 0.0f, o7 = 0.0f, o8 = 0.0f, o9 = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            o0 = fmin(o0, s[0][k]); o1 = fmax(o1, s[1][k]); o2 = fmax(o2, s[2][k]);\n"
        "            o3 += s[3][k]; hyd_ssq_merge(o4, o5, s[4][k], s[5][k]);\n"
        "            o6 += s[6][k]; o7 += s[7][k]; o8 += s[8][k]; o9 += s[9][k];\n"
        "        }\n"
        "        uint o = bid * 10u;\n"
        "        red_part[o+0]=o0; red_part[o+1]=o1; red_part[o+2]=o2; red_part[o+3]=o3; red_part[o+4]=o4;\n"
        "        red_part[o+5]=o5; red_part[o+6]=o6; red_part[o+7]=o7; red_part[o+8]=o8; red_part[o+9]=o9;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_aq_post_fin(\n"
        "    device const float *red_part [[buffer(0)]],\n"
        "    device const AqPcgSt *pst [[buffer(1)]],\n"
        "    device float *sum_out [[buffer(2)]],\n"
        "    device HydroStat *st [[buffer(3)]],\n"
        "    constant HydroAqP &p [[buffer(4)]],\n"
        "    constant uint2 &meta [[buffer(5)]],\n"
        "    uint slid [[thread_index_in_simdgroup]]) {\n"
        "    uint skip = simd_broadcast(hyd_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    float o0 = 3.402823466e+38f, o1 = -3.402823466e+38f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f;\n"
        "    float o6 = 0.0f, o7 = 0.0f, o8 = 0.0f, o9 = 0.0f;\n"
        "    for (uint i = slid; i < meta.x; i += 32u) {\n"
        "        uint o = i * 10u;\n"
        "        o0 = fmin(o0, red_part[o+0]); o1 = fmax(o1, red_part[o+1]); o2 = fmax(o2, red_part[o+2]);\n"
        "        o3 += red_part[o+3]; hyd_ssq_merge(o4, o5, red_part[o+4], red_part[o+5]);\n"
        "        o6 += red_part[o+6]; o7 += red_part[o+7]; o8 += red_part[o+8]; o9 += red_part[o+9];\n"
        "    }\n"
        "    o0 = simd_min(o0); o1 = simd_max(o1); o2 = simd_max(o2); o3 = simd_sum(o3);\n"
        "    o6 = simd_sum(o6); o7 = simd_sum(o7); o8 = simd_sum(o8); o9 = simd_sum(o9);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(o4, o5, simd_shuffle_down(o4, off), simd_shuffle_down(o5, off));\n"
        "    }\n"
        "    if (slid == 0u) {\n"
        "        uint n = p.nx * p.ny;\n"
        "        float rms = (n > 0u && o4 > 0.0f) ? o4 * sqrt(o5 / float(n)) : 0.0f;\n"
        "        float rrel = sqrt(o6) / (sqrt(o7) + 1.0e-12f);\n"
        "        uint iters = meta.y > 0u ? meta.y : pst->iters_used;\n"
        "        if ((p.mask & 512u) != 0u) {\n"
        "            sum_out[0] = o0; sum_out[1] = o1; sum_out[2] = rms; sum_out[3] = o8;\n"
        "            sum_out[4] = o9; sum_out[5] = rrel; sum_out[6] = float(iters); sum_out[7] = 0.0f;\n"
        "        }\n"
        "        st->total_val = o3; st->aux_val = rrel; st->ssq_sc = o4; st->ssq_ss = o5; st->peak_val = o2;\n"
        "        atomic_store_explicit(&st->max_iters, iters, memory_order_relaxed);\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 3:
// Pillar 5 (Runoff 32x32 TG-SRAM Tiled) & Pillar 6 (Sediment 20x20 Halo)
// ---------------------------------------------------------------------------

static NSString *hydro_metal_source_part3(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "\n"
        "struct HydroStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint reserved0;\n"
        "    float total_val;\n"
        "    float aux_val;\n"
        "    float ssq_sc;\n"
        "    float ssq_ss;\n"
        "    float peak_val;\n"
        "    float pad[7];\n"
        "};\n"
        "\n"
        "struct HydroRunP {\n"
        "    uint b0, b1, n_steps, mask;\n"
        "    float dt_hr, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct HydroSedP {\n"
        "    uint nx, ny, n_steps, mask;\n"
        "    uint stage_mode, pad0, pad1, pad2;\n"
        "    float dx, dy, dt, d_long;\n"
        "    float d_trans, alpha_l, alpha_t, k_decay;\n"
        "    float decay_fac, om_por, beta_slope, h_dry;\n"
        "    float n2, mpm_scale, sh_den, theta_crit;\n"
        "};\n"
        "\n"
        "static inline void hyd_set_st(device HydroStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline bool hyd_has_err(device HydroStat *st) {\n"
        "    return atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u;\n"
        "}\n"
        "static inline bool hyd_pos_ok(float x) {\n"
        "    return isfinite(x) && (x >= 1.17549435e-38f) && isfinite(1.0f / x);\n"
        "}\n"
        "static inline void hyd_ssq_add(thread float &sc, thread float &ss, float v) {\n"
        "    float av = fabs(v);\n"
        "    if (av == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
        "    else if (av <= sc) { float r = av / sc; ss += r * r; }\n"
        "    else { float r = sc / av; ss = 1.0f + ss * (r * r); sc = av; }\n"
        "}\n"
        "static inline void hyd_ssq_merge(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc <= sc) { float r = bsc / sc; ss += bss * (r * r); }\n"
        "    else { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "}\n"
        "static inline float hyd_cbrt_pos(float v) {\n"
        "    if (v <= 0.0f) return 0.0f;\n"
        "    float y = exp(log(v) * 0.3333333432674408f);\n"
        "    if (y > 0.0f && isfinite(y * y)) y = (2.0f * y + v / (y * y)) * 0.3333333432674408f;\n"
        "    return y;\n"
        "}\n"
        "static inline float hyd_hypot(float a, float b) {\n"
        "    float ax = fabs(a), ay = fabs(b);\n"
        "    float mx = fmax(ax, ay), mn = fmin(ax, ay);\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float r = mn / mx;\n"
        "    return mx * sqrt(1.0f + r * r);\n"
        "}\n"
        "static inline float hyd_minmod(float a, float b) {\n"
        "    if (a * b <= 0.0f) return 0.0f;\n"
        "    return fabs(a) < fabs(b) ? a : b;\n"
        "}\n"
        "static inline float hyd_vanleer(float a, float b) {\n"
        "    if (a * b <= 0.0f) return 0.0f;\n"
        "    float dn = a + b;\n"
        "    if (dn == 0.0f) return 0.0f;\n"
        "    float nm = 2.0f * a * b;\n"
        "    if (!isfinite(nm)) {\n"
        "        float mn = fabs(a) < fabs(b) ? a : b, mx = fabs(a) < fabs(b) ? b : a;\n"
        "        return (2.0f * mn) / (1.0f + mn / mx);\n"
        "    }\n"
        "    return nm / dn;\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 5: Batched Watershed Runoff, Snowmelt & Muskingum-Cunge\n"
        "// 32-basin x 32-step coalesced TG-SRAM staging tile per simdgroup!\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline float run_nonlin_q(float s, float kres, float beta) {\n"
        "    if (s <= 0.0f) return 0.0f;\n"
        "    float ratio = s / kres;\n"
        "    if (beta == 1.0f) return ratio;\n"
        "    float v = exp(beta * log(ratio));\n"
        "    return isfinite(v) ? v : ratio;\n"
        "}\n"
        "\n"
        "static inline float run_nash_stage(thread float &so, float infl, float dt,\n"
        "                                   float inv_dt, float k_res, float res_exp,\n"
        "                                   bool lin_res, float exp_res, float k_om,\n"
        "                                   bool use_inst) {\n"
        "    float sn, qa, qi;\n"
        "    if (lin_res) {\n"
        "        sn = so * exp_res + infl * k_om;\n"
        "        qa = infl + (so - sn) * inv_dt;\n"
        "        qi = sn / k_res;\n"
        "    } else {\n"
        "        float q0 = run_nonlin_q(so, k_res, res_exp);\n"
        "        float sm = fmax(0.0f, so + 0.5f * dt * (infl - q0));\n"
        "        float qm = run_nonlin_q(sm, k_res, res_exp);\n"
        "        sn = fmax(0.0f, so + dt * (infl - qm));\n"
        "        qa = infl + (so - sn) * inv_dt;\n"
        "        qi = run_nonlin_q(sn, k_res, res_exp);\n"
        "    }\n"
        "    if (qa < 0.0f) qa = 0.0f;\n"
        "    so = sn;\n"
        "    return use_inst ? qi : qa;\n"
        "}\n"
        "\n"
        "kernel void k_runoff_tiled32(\n"
        "    device const float *precip_in [[buffer(0)]],\n"
        "    device const float *temp_in [[buffer(1)]],\n"
        "    device const float *cfg_in [[buffer(2)]],\n"
        "    device float *q_out [[buffer(3)]],\n"
        "    device float *ro_out [[buffer(4)]],\n"
        "    device float *sw_out [[buffer(5)]],\n"
        "    device float *stats_out [[buffer(6)]],\n"
        "    device float *met_part [[buffer(7)]],\n"
        "    device HydroStat *st [[buffer(8)]],\n"
        "    constant HydroRunP &p [[buffer(9)]],\n"
        "    uint slid [[thread_index_in_simdgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    // 1 simdgroup (32 threads) per TG, 32-step 128B-coalesced staging (8.25 KiB TG-SRAM)\n"
        "    threadgroup float stg_p[32][33];\n"
        "    threadgroup float stg_t[32][33];\n"
        "    uint sg_global = bid;\n"
        "    uint b_start = p.b0 + sg_global * 32u;\n"
        "    if (b_start >= p.b1) return;\n"
        "    uint n_b = min(32u, p.b1 - b_start);\n"
        "    uint b = b_start + slid;\n"
        "    bool active = (slid < n_b);\n"
        "    uint Nt = p.n_steps;\n"
        "    float dt = p.dt_hr, inv_dt = 1.0f / dt;\n"
        "    bool var_mc = (p.mask & 1u) != 0u, inst_res = (p.mask & 2u) != 0u;\n"
        "    bool has_ro = (p.mask & 4u) != 0u, has_sw = (p.mask & 8u) != 0u;\n"
        "    bool has_st = (p.mask & 16u) != 0u, need_m = (p.mask & 32u) != 0u;\n"
        "    bool vec4_ok = (p.mask & 64u) != 0u;\n"
        "    uint grp = slid >> 3u, lane8 = slid & 7u;\n"
        "\n"
        "    uint berr = 0u;\n"
        "    float cn = 75.0f, ia_rat = 0.2f, t_snow = 0.0f, t_melt = 0.0f;\n"
        "    float ddf = 0.0f, swe_init = 0.0f, k_res = 0.0f, res_exp = 1.0f;\n"
        "    float s_init = 0.0f, mc_k = 0.0f, mc_x = 0.0f, q_init = 0.0f;\n"
        "    float area_km2 = 0.0f, cn_scale = 254.0f, q_ref0 = 1.0f;\n"
        "    uint n_nash = 1u;\n"
        "    if (active) {\n"
        "        device const float *cfg = cfg_in + b * 16u;\n"
        "        for (uint k = 0u; k < 16u; k++) if (!isfinite(cfg[k])) berr |= ST_NONFINITE;\n"
        "        cn = cfg[0]; ia_rat = cfg[1]; t_snow = cfg[2]; t_melt = cfg[3];\n"
        "        ddf = cfg[4]; swe_init = cfg[5]; k_res = cfg[6];\n"
        "        float nn_f = cfg[7];\n"
        "        res_exp = cfg[8] == 0.0f ? 1.0f : cfg[8];\n"
        "        s_init = cfg[9]; mc_k = cfg[10]; mc_x = cfg[11]; q_init = cfg[12];\n"
        "        area_km2 = cfg[13];\n"
        "        cn_scale = cfg[14] == 0.0f ? 254.0f : cfg[14];\n"
        "        q_ref0 = cfg[15] == 0.0f ? 1.0f : cfg[15];\n"
        "        if (berr == 0u) {\n"
        "            if (nn_f < 0.0f || nn_f > 8.0f) berr |= ST_RANGE;\n"
        "            else if (nn_f > 0.0f) n_nash = clamp(uint(nn_f + 0.5f), 1u, 8u);\n"
        "            if (cn <= 0.0f || cn > 100.0f || ia_rat < 0.0f || ddf < 0.0f ||\n"
        "                swe_init < 0.0f || k_res < 0.0f || res_exp <= 0.0f || res_exp > 10.0f ||\n"
        "                s_init < 0.0f || mc_k < 0.0f || mc_x < 0.0f || mc_x > 0.5f ||\n"
        "                q_init < 0.0f || area_km2 < 0.0f || cfg[14] < 0.0f || cfg[15] < 0.0f ||\n"
        "                !hyd_pos_ok(cn) || !hyd_pos_ok(cn_scale) || !hyd_pos_ok(q_ref0) ||\n"
        "                (k_res > 0.0f && !hyd_pos_ok(k_res)) || (mc_k > 0.0f && !hyd_pos_ok(mc_k))) {\n"
        "                berr |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float s_max = (berr == 0u && cn < 100.0f) ? cn_scale * (100.0f / cn - 1.0f) : 0.0f;\n"
        "    float ia = ia_rat * s_max;\n"
        "    float area_scale = area_km2 > 0.0f ? (area_km2 * (1000.0f / 3600.0f)) : 1.0f;\n"
        "    float ddf_dt = ddf * dt;\n"
        "    bool lin_res = (k_res > 0.0f && res_exp == 1.0f);\n"
        "    float exp_res = 0.0f, k_om = 0.0f;\n"
        "    if (lin_res && berr == 0u) {\n"
        "        float u = dt / k_res;\n"
        "        exp_res = u > 80.0f ? 0.0f : exp(-u);\n"
        "        float om = u < 1.0e-4f ? (u * (1.0f - 0.5f * u)) : (1.0f - exp_res);\n"
        "        k_om = k_res * om;\n"
        "    }\n"
        "    float mc_c0 = 1.0f, mc_c1 = 0.0f, mc_c2 = 0.0f;\n"
        "    if (mc_k > 0.0f && !var_mc && berr == 0u) {\n"
        "        float km = mc_k, xe = mc_x;\n"
        "        if (2.0f * km * xe > dt) xe = dt / (2.0f * km);\n"
        "        if (2.0f * km * (1.0f - xe) < dt) km = dt / (2.0f * (1.0f - xe));\n"
        "        float den = 2.0f * km * (1.0f - xe) + dt;\n"
        "        mc_c0 = fmax(0.0f, (dt - 2.0f * km * xe) / den);\n"
        "        mc_c1 = fmax(0.0f, (dt + 2.0f * km * xe) / den);\n"
        "        mc_c2 = fmax(0.0f, (2.0f * km * (1.0f - xe) - dt) / den);\n"
        "        float cs = mc_c0 + mc_c1 + mc_c2;\n"
        "        mc_c0 /= cs; mc_c1 /= cs; mc_c2 /= cs;\n"
        "    }\n"
        "\n"
        "    float swe = swe_init, p_cum = 0.0f, qc_prev = 0.0f;\n"
        "    float rs0 = s_init, rs1 = s_init, rs2 = s_init, rs3 = s_init;\n"
        "    float rs4 = s_init, rs5 = s_init, rs6 = s_init, rs7 = s_init;\n"
        "    float i_prev = q_init, q_prev = q_init, mc_s = 0.0f;\n"
        "    if (mc_k > 0.0f && var_mc && q_init > 0.0f && berr == 0u) {\n"
        "        float km0 = mc_k, xe0 = mc_x;\n"
        "        if (2.0f * km0 * xe0 > dt) xe0 = dt / (2.0f * km0);\n"
        "        if (2.0f * km0 * (1.0f - xe0) < dt) km0 = dt / (2.0f * (1.0f - xe0));\n"
        "        mc_s = km0 * q_init;\n"
        "    }\n"
        "    if (active && berr == 0u && (!isfinite(s_max) || !isfinite(ia) ||\n"
        "                                 !isfinite(ddf_dt) || !isfinite(mc_s))) {\n"
        "        berr |= ST_NONFINITE;\n"
        "    }\n"
        "    float p_tot = 0.0f, ps_tot = 0.0f, m_tot = 0.0f, pe_tot = 0.0f;\n"
        "    float r_tot = 0.0f, q_vol = 0.0f, q_pk = 0.0f, sc = 0.0f, ss = 0.0f;\n"
        "    uint pk_step = 0u;\n"
        "    bool fast1 = (n_nash == 1u) && lin_res && !var_mc && !has_ro && !has_sw && !has_st && !need_m;\n"
        "    bool fast_inst = inst_res && (mc_k <= 0.0f);\n"
        "\n"
        "    for (uint t0 = 0u; t0 < Nt; t0 += 32u) {\n"
        "        uint len = min(32u, Nt - t0);\n"
        "        if (vec4_ok) {\n"
        "            uint len4 = len >> 2u;\n"
        "            device const float4 *p4 = (device const float4 *)precip_in;\n"
        "            device const float4 *t4 = (device const float4 *)temp_in;\n"
        "            for (uint k0 = 0u; k0 < n_b; k0 += 4u) {\n"
        "                uint kb = k0 + grp;\n"
        "                if (kb < n_b && lane8 < len4) {\n"
        "                    uint o4 = (((b_start + kb) * Nt + t0) >> 2u) + lane8;\n"
        "                    float4 vp = p4[o4], vt = t4[o4];\n"
        "                    uint c4 = lane8 << 2u;\n"
        "                    stg_p[kb][c4 + 0u] = vp.x; stg_p[kb][c4 + 1u] = vp.y;\n"
        "                    stg_p[kb][c4 + 2u] = vp.z; stg_p[kb][c4 + 3u] = vp.w;\n"
        "                    stg_t[kb][c4 + 0u] = vt.x; stg_t[kb][c4 + 1u] = vt.y;\n"
        "                    stg_t[kb][c4 + 2u] = vt.z; stg_t[kb][c4 + 3u] = vt.w;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint k = 0u; k < n_b; k++) {\n"
        "                if (slid < len) {\n"
        "                    uint idx = (b_start + k) * Nt + t0 + slid;\n"
        "                    stg_p[k][slid] = precip_in[idx];\n"
        "                    stg_t[k][slid] = temp_in[idx];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (active) {\n"
        "            if (fast1) {\n"
        "                for (uint k = 0u; k < len; k++) {\n"
        "                    float pt = stg_p[slid][k], tt = stg_t[slid][k];\n"
        "                    if (!isfinite(pt) || !isfinite(tt)) { berr |= ST_NONFINITE; continue; }\n"
        "                    if (pt < 0.0f) { berr |= ST_RANGE; continue; }\n"
        "                    if (berr != 0u) continue;\n"
        "                    float p_liq = (tt <= t_snow) ? 0.0f : pt;\n"
        "                    if (tt <= t_snow) swe += pt;\n"
        "                    float melt = 0.0f;\n"
        "                    if (ddf > 0.0f && tt > t_melt && swe > 0.0f) {\n"
        "                        float mp = ddf_dt * (tt - t_melt);\n"
        "                        melt = mp < swe ? mp : swe;\n"
        "                        swe -= melt;\n"
        "                    }\n"
        "                    p_cum += p_liq + melt;\n"
        "                    float q_cum = 0.0f;\n"
        "                    if (s_max <= 0.0f) q_cum = p_cum;\n"
        "                    else if (p_cum > ia) { float ex = p_cum - ia; q_cum = ex * (ex / (ex + s_max)); }\n"
        "                    float dq = fmax(0.0f, q_cum - qc_prev); qc_prev = q_cum;\n"
        "                    float q_res = dq * inv_dt;\n"
        "                    float sn = rs0 * exp_res + q_res * k_om;\n"
        "                    float qa = fmax(0.0f, q_res + (rs0 - sn) * inv_dt);\n"
        "                    rs0 = sn;\n"
        "                    q_res = fast_inst ? (sn / k_res) : qa;\n"
        "                    float infl_q = q_res * area_scale;\n"
        "                    float q_cur = infl_q;\n"
        "                    if (mc_k > 0.0f) {\n"
        "                        q_cur = mc_c0 * infl_q + mc_c1 * i_prev + mc_c2 * q_prev;\n"
        "                        i_prev = infl_q; q_prev = q_cur;\n"
        "                    }\n"
        "                    if (!isfinite(q_cur) || !isfinite(swe)) { berr |= ST_NONFINITE; continue; }\n"
        "                    stg_p[slid][k] = q_cur;\n"
        "                }\n"
        "            } else {\n"
        "                for (uint k = 0u; k < len; k++) {\n"
        "                    float pt = stg_p[slid][k], tt = stg_t[slid][k];\n"
        "                    if (!isfinite(pt) || !isfinite(tt)) { berr |= ST_NONFINITE; continue; }\n"
        "                    if (pt < 0.0f) { berr |= ST_RANGE; continue; }\n"
        "                    if (berr != 0u) continue;\n"
        "                    p_tot += pt;\n"
        "                    float p_liq = 0.0f;\n"
        "                    if (tt <= t_snow) { swe += pt; ps_tot += pt; } else { p_liq = pt; }\n"
        "                    float melt = 0.0f;\n"
        "                    if (ddf > 0.0f && tt > t_melt && swe > 0.0f) {\n"
        "                        float mp = ddf_dt * (tt - t_melt);\n"
        "                        melt = mp < swe ? mp : swe;\n"
        "                        swe -= melt; m_tot += melt;\n"
        "                    }\n"
        "                    float p_eff = p_liq + melt; pe_tot += p_eff;\n"
        "                    p_cum += p_eff;\n"
        "                    float q_cum = 0.0f;\n"
        "                    if (s_max <= 0.0f) q_cum = p_cum;\n"
        "                    else if (p_cum > ia) { float ex = p_cum - ia; q_cum = ex * (ex / (ex + s_max)); }\n"
        "                    float dq = fmax(0.0f, q_cum - qc_prev); qc_prev = q_cum; r_tot += dq;\n"
        "                    float q_res = dq * inv_dt;\n"
        "                    if (k_res > 0.0f) {\n"
        "                        float infl = q_res;\n"
        "                        bool ui = inst_res && (mc_k <= 0.0f);\n"
        "                        if (n_nash >= 1u) infl = run_nash_stage(rs0, infl, dt, inv_dt, k_res, res_exp, lin_res, exp_res, k_om, ui && n_nash == 1u);\n"
        "                        if (n_nash >= 2u) infl = run_nash_stage(rs1, infl, dt, inv_dt, k_res, res_exp, lin_res, exp_res, k_om, ui && n_nash == 2u);\n"
        "                        if (n_nash >= 3u) infl = run_nash_stage(rs2, infl, dt, inv_dt, k_res, res_exp, lin_res, exp_res, k_om, ui && n_nash == 3u);\n"
        "                        if (n_nash >= 4u) infl = run_nash_stage(rs3, infl, dt, inv_dt, k_res, res_exp, lin_res, exp_res, k_om, ui && n_nash == 4u);\n"
        "                        if (n_nash >= 5u) infl = run_nash_stage(rs4, infl, dt, inv_dt, k_res, res_exp, lin_res, exp_res, k_om, ui && n_nash == 5u);\n"
        "                        if (n_nash >= 6u) infl = run_nash_stage(rs5, infl, dt, inv_dt, k_res, res_exp, lin_res, exp_res, k_om, ui && n_nash == 6u);\n"
        "                        if (n_nash >= 7u) infl = run_nash_stage(rs6, infl, dt, inv_dt, k_res, res_exp, lin_res, exp_res, k_om, ui && n_nash == 7u);\n"
        "                        if (n_nash >= 8u) infl = run_nash_stage(rs7, infl, dt, inv_dt, k_res, res_exp, lin_res, exp_res, k_om, ui && n_nash == 8u);\n"
        "                        q_res = infl;\n"
        "                    }\n"
        "                    float infl_q = q_res * area_scale;\n"
        "                    float q_cur = infl_q;\n"
        "                    if (mc_k > 0.0f) {\n"
        "                        if (var_mc) {\n"
        "                            float qref = fmax(fmax(infl_q, q_prev), 1.0e-6f);\n"
        "                            float fac = exp(-0.4f * log(qref / q_ref0));\n"
        "                            if (!isfinite(fac)) fac = 1.0f;\n"
        "                            fac = clamp(fac, 0.1f, 10.0f);\n"
        "                            float km = mc_k * fac, xe = mc_x;\n"
        "                            if (2.0f * km * xe > dt) xe = dt / (2.0f * km);\n"
        "                            if (2.0f * km * (1.0f - xe) < dt) km = dt / (2.0f * (1.0f - xe));\n"
        "                            float den = km * (1.0f - xe) + 0.5f * dt;\n"
        "                            float num = (0.5f * dt - km * xe) * infl_q + 0.5f * dt * i_prev + (mc_s - 0.5f * dt * q_prev);\n"
        "                            q_cur = fmax(0.0f, num / den);\n"
        "                            mc_s = fmax(0.0f, mc_s + 0.5f * dt * (infl_q + i_prev - q_cur - q_prev));\n"
        "                        } else {\n"
        "                            q_cur = mc_c0 * infl_q + mc_c1 * i_prev + mc_c2 * q_prev;\n"
        "                        }\n"
        "                        i_prev = infl_q; q_prev = q_cur;\n"
        "                    }\n"
        "                    if (!isfinite(q_cur) || !isfinite(swe)) { berr |= ST_NONFINITE; continue; }\n"
        "                    stg_p[slid][k] = q_cur;\n"
        "                    if (has_ro) stg_t[slid][k] = dq;\n"
        "                    else if (has_sw) stg_t[slid][k] = swe;\n"
        "                    q_vol += q_cur * dt;\n"
        "                    if (q_cur > q_pk) { q_pk = q_cur; pk_step = t0 + k; }\n"
        "                    if (need_m) hyd_ssq_add(sc, ss, q_cur);\n"
        "                    if (has_ro && has_sw) sw_out[b * Nt + t0 + k] = swe;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint sg_err_blk = simd_or(berr);\n"
        "        if (sg_err_blk == 0u) {\n"
        "            if (vec4_ok) {\n"
        "                uint len4 = len >> 2u;\n"
        "                device float4 *q4 = (device float4 *)q_out;\n"
        "                device float4 *ro4 = (device float4 *)ro_out;\n"
        "                device float4 *sw4 = (device float4 *)sw_out;\n"
        "                for (uint k0 = 0u; k0 < n_b; k0 += 4u) {\n"
        "                    uint kb = k0 + grp;\n"
        "                    if (kb < n_b && lane8 < len4) {\n"
        "                        uint o4 = (((b_start + kb) * Nt + t0) >> 2u) + lane8;\n"
        "                        uint c4 = lane8 << 2u;\n"
        "                        q4[o4] = float4(stg_p[kb][c4 + 0u], stg_p[kb][c4 + 1u],\n"
        "                                        stg_p[kb][c4 + 2u], stg_p[kb][c4 + 3u]);\n"
        "                        if (has_ro) {\n"
        "                            ro4[o4] = float4(stg_t[kb][c4 + 0u], stg_t[kb][c4 + 1u],\n"
        "                                             stg_t[kb][c4 + 2u], stg_t[kb][c4 + 3u]);\n"
        "                        } else if (has_sw) {\n"
        "                            sw4[o4] = float4(stg_t[kb][c4 + 0u], stg_t[kb][c4 + 1u],\n"
        "                                             stg_t[kb][c4 + 2u], stg_t[kb][c4 + 3u]);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                for (uint k = 0u; k < n_b; k++) {\n"
        "                    if (slid < len) {\n"
        "                        uint idx = (b_start + k) * Nt + t0 + slid;\n"
        "                        q_out[idx] = stg_p[k][slid];\n"
        "                        if (has_ro) ro_out[idx] = stg_t[k][slid];\n"
        "                        else if (has_sw) sw_out[idx] = stg_t[k][slid];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    uint sg_err = simd_or(berr);\n"
        "    if (sg_err != 0u) {\n"
        "        if (slid == 0u) hyd_set_st(st, sg_err);\n"
        "        return;\n"
        "    }\n"
        "    float sn_err = 0.0f;\n"
        "    if (active) {\n"
        "        float e1 = fabs((swe - swe_init) - (ps_tot - m_tot));\n"
        "        float e2 = fabs((p_tot + swe_init) - (pe_tot + swe));\n"
        "        sn_err = fmax(e1, e2);\n"
        "        if (has_st) {\n"
        "            device float *so = stats_out + b * 8u;\n"
        "            so[0] = p_tot; so[1] = m_tot; so[2] = swe; so[3] = r_tot;\n"
        "            so[4] = q_vol; so[5] = q_pk; so[6] = float(pk_step); so[7] = sn_err;\n"
        "        }\n"
        "    }\n"
        "    if (need_m) {\n"
        "        float v_tot = simd_sum(active ? q_vol : 0.0f);\n"
        "        float v_aux = simd_max(active ? sn_err : 0.0f);\n"
        "        float v_pk  = simd_max(active ? q_pk : 0.0f);\n"
        "        if (!active) { sc = 0.0f; ss = 0.0f; }\n"
        "        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "            hyd_ssq_merge(sc, ss, simd_shuffle_down(sc, off), simd_shuffle_down(ss, off));\n"
        "        }\n"
        "        if (slid == 0u) {\n"
        "            uint o = sg_global * 5u;\n"
        "            met_part[o + 0u] = v_tot; met_part[o + 1u] = v_aux;\n"
        "            met_part[o + 2u] = sc; met_part[o + 3u] = ss; met_part[o + 4u] = v_pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 6: 2D Solute Advection-Dispersion & Exner Bedload Sediment\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void k_sed_val_prep(\n"
        "    device const float *h_in [[buffer(0)]],\n"
        "    device const float *u_in [[buffer(1)]],\n"
        "    device const float *v_in [[buffer(2)]],\n"
        "    device const float *c_in [[buffer(3)]],\n"
        "    device const float *zb_in [[buffer(4)]],\n"
        "    device float4 *hyd0 [[buffer(5)]],\n"
        "    device float4 *hyd1 [[buffer(6)]],\n"
        "    device float2 *cz0 [[buffer(7)]],\n"
        "    device float *qbx_out [[buffer(8)]],\n"
        "    device float *qby_out [[buffer(9)]],\n"
        "    device float4 *red_part [[buffer(10)]],\n"
        "    device HydroStat *st [[buffer(11)]],\n"
        "    constant HydroSedP &p [[buffer(12)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    uint n = p.nx * p.ny, stride = nbg * 256u;\n"
        "    uint lerr = 0u;\n"
        "    float s_init = 0.0f, b_init = 0.0f, qbmx = 0.0f;\n"
        "    bool w_qbx = (p.mask & 8u) != 0u, w_qby = (p.mask & 16u) != 0u;\n"
        "    for (uint i = bid * 256u + tid; i < n; i += stride) {\n"
        "        float hv = h_in[i], uv = u_in[i], vv = v_in[i], cv = c_in[i], zv = zb_in[i];\n"
        "        if (!isfinite(hv) || !isfinite(uv) || !isfinite(vv) || !isfinite(cv) || !isfinite(zv)) {\n"
        "            lerr |= ST_NONFINITE; continue;\n"
        "        }\n"
        "        if (hv < 0.0f || cv < 0.0f) { lerr |= ST_RANGE; continue; }\n"
        "        float sp = hyd_hypot(uv, vv);\n"
        "        float dl = p.d_long + (p.alpha_l > 0.0f ? p.alpha_l * sp : 0.0f);\n"
        "        float dt_d = p.d_trans + (p.alpha_t > 0.0f ? p.alpha_t * sp : 0.0f);\n"
        "        float dxx = dl, dyy = dt_d, dxy = 0.0f;\n"
        "        if (sp > 1.0e-12f) {\n"
        "            float ex = uv / sp, ey = vv / sp;\n"
        "            dxx = dl * ex * ex + dt_d * ey * ey;\n"
        "            dyy = dl * ey * ey + dt_d * ex * ex;\n"
        "            dxy = (dl - dt_d) * ex * ey;\n"
        "        }\n"
        "        float qx = 0.0f, qy = 0.0f, qm = 0.0f;\n"
        "        if (hv > p.h_dry && sp > 1.0e-12f && p.n2 > 0.0f && p.mpm_scale > 0.0f) {\n"
        "            float h13 = hyd_cbrt_pos(hv);\n"
        "            float th_s = (p.n2 * (sp * sp)) / (p.sh_den * h13);\n"
        "            if (th_s > p.theta_crit) {\n"
        "                float ex = th_s - p.theta_crit;\n"
        "                qm = p.mpm_scale * ex * sqrt(ex);\n"
        "                qx = qm * (uv / sp); qy = qm * (vv / sp);\n"
        "            }\n"
        "        }\n"
        "        if (!isfinite(dl) || !isfinite(dt_d) || !isfinite(dxx) || !isfinite(dyy) ||\n"
        "            !isfinite(dxy) || !isfinite(qm) || !isfinite(qx) || !isfinite(qy)) {\n"
        "            lerr |= ST_NONFINITE; continue;\n"
        "        }\n"
        "        hyd0[i] = float4(hv, uv, vv, dxy);\n"
        "        hyd1[i] = float4(dxx, dyy, qx, qy);\n"
        "        cz0[i]  = float2(cv, zv);\n"
        "        if (w_qbx) qbx_out[i] = qx;\n"
        "        if (w_qby) qby_out[i] = qy;\n"
        "        s_init += hv * cv; b_init += zv;\n"
        "        if (qm > qbmx) qbmx = qm;\n"
        "    }\n"
        "    if (lerr != 0u) hyd_set_st(st, lerr);\n"
        "    threadgroup float sh0[8], sh1[8], sh2[8];\n"
        "    float r0 = simd_sum(s_init), r1 = simd_sum(b_init), r2 = simd_max(qbmx);\n"
        "    if ((tid & 31u) == 0u) { uint sg = tid >> 5u; sh0[sg] = r0; sh1[sg] = r1; sh2[sg] = r2; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) { t0 += sh0[k]; t1 += sh1[k]; t2 = fmax(t2, sh2[k]); }\n"
        "        red_part[bid] = float4(t0, t1, t2, 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_sed_init_fin(device const float4 *red_part [[buffer(0)]],\n"
        "                           device float4 *init_out [[buffer(1)]],\n"
        "                           device HydroStat *st [[buffer(2)]],\n"
        "                           constant uint &n_blks [[buffer(3)]],\n"
        "                           uint slid [[thread_index_in_simdgroup]]) {\n"
        "    uint skip = simd_broadcast(hyd_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;\n"
        "    for (uint i = slid; i < n_blks; i += 32u) {\n"
        "        float4 v = red_part[i]; t0 += v.x; t1 += v.y; t2 = fmax(t2, v.z);\n"
        "    }\n"
        "    t0 = simd_sum(t0); t1 = simd_sum(t1); t2 = simd_max(t2);\n"
        "    if (slid == 0u) init_out[0] = float4(t0, t1, t2, 0.0f);\n"
        "}\n"
        "\n"
        "static inline float sed_lim(float a, float b, bool vl) {\n"
        "    return vl ? hyd_vanleer(a, b) : hyd_minmod(a, b);\n"
        "}\n"
        "\n"
        "// 16x16 TG with 20x20 (2-cell halo) SRAM for TVD-MUSCL + anisotropic disp + Exner\n"
        "kernel void k_sed_stage(\n"
        "    device const float4 *hyd0 [[buffer(0)]],\n"
        "    device const float4 *hyd1 [[buffer(1)]],\n"
        "    device const float2 *cz_src [[buffer(2)]],\n"
        "    device const float2 *cz_base [[buffer(3)]],\n"
        "    device float2 *cz_dst [[buffer(4)]],\n"
        "    device HydroStat *st [[buffer(5)]],\n"
        "    constant HydroSedP &p [[buffer(6)]],\n"
        "    uint2 tid2 [[thread_position_in_threadgroup]],\n"
        "    uint2 bid2 [[threadgroup_position_in_grid]]) {\n"
        "    uint tid = tid2.y * 16u + tid2.x;\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = hyd_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    threadgroup float2 t_cz[20][20];\n"
        "    threadgroup float4 t_h0[18][18];\n"
        "    threadgroup float4 t_h1[18][18];\n"
        "    const int nx = int(p.nx), ny = int(p.ny);\n"
        "    const bool per = (p.mask & 1u) != 0u;\n"
        "    const bool fo  = (p.mask & 2u) != 0u;\n"
        "    const bool vl  = (p.mask & 4u) != 0u;\n"
        "    int bx2 = int(bid2.x) * 16 - 2, by2 = int(bid2.y) * 16 - 2;\n"
        "    for (uint k = tid; k < 400u; k += 256u) {\n"
        "        uint ly = k / 20u, lx = k - ly * 20u;\n"
        "        int gx = bx2 + int(lx), gy = by2 + int(ly);\n"
        "        if (per) { gx = ((gx % nx) + nx) % nx; gy = ((gy % ny) + ny) % ny; }\n"
        "        else { gx = clamp(gx, 0, nx - 1); gy = clamp(gy, 0, ny - 1); }\n"
        "        t_cz[ly][lx] = cz_src[uint(gy) * p.nx + uint(gx)];\n"
        "    }\n"
        "    int bx1 = int(bid2.x) * 16 - 1, by1 = int(bid2.y) * 16 - 1;\n"
        "    for (uint k = tid; k < 324u; k += 256u) {\n"
        "        uint ly = k / 18u, lx = k - ly * 18u;\n"
        "        int gx = bx1 + int(lx), gy = by1 + int(ly);\n"
        "        if (per) { gx = ((gx % nx) + nx) % nx; gy = ((gy % ny) + ny) % ny; }\n"
        "        else { gx = clamp(gx, 0, nx - 1); gy = clamp(gy, 0, ny - 1); }\n"
        "        uint gi = uint(gy) * p.nx + uint(gx);\n"
        "        t_h0[ly][lx] = hyd0[gi];\n"
        "        t_h1[ly][lx] = hyd1[gi];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint gx = bid2.x * 16u + tid2.x, gy = bid2.y * 16u + tid2.y;\n"
        "    if (gx >= p.nx || gy >= p.ny) return;\n"
        "    uint cx = tid2.x + 2u, cy = tid2.y + 2u;\n"
        "    uint hx = tid2.x + 1u, hy = tid2.y + 1u;\n"
        "    float4 h0C = t_h0[hy][hx], h1C = t_h1[hy][hx];\n"
        "    float2 czC = t_cz[cy][cx];\n"
        "    float hC = h0C.x, uC = h0C.y, vC = h0C.z, dxyC = h0C.w;\n"
        "    float dxxC = h1C.x, dyyC = h1C.y, qbxC = h1C.z, qbyC = h1C.w;\n"
        "    float qmC = hyd_hypot(qbxC, qbyC);\n"
        "    float cC = czC.x, zC = czC.y;\n"
        "\n"
        "    float fC_L = 0.0f, fC_R = 0.0f, fB_L = 0.0f, fB_R = 0.0f;\n"
        "    if (gx > 0u || per) {\n"
        "        float4 h0L = t_h0[hy][hx - 1u], h1L = t_h1[hy][hx - 1u];\n"
        "        float2 czL = t_cz[cy][cx - 1u];\n"
        "        if (h0L.x > p.h_dry && hC > p.h_dry) {\n"
        "            float qx = 0.5f * (h0L.x * h0L.y + hC * uC);\n"
        "            float cf = (qx >= 0.0f)\n"
        "                ? (czL.x + (fo ? 0.0f : 0.5f * sed_lim(czL.x - t_cz[cy][cx - 2u].x, cC - czL.x, vl)))\n"
        "                : (cC    - (fo ? 0.0f : 0.5f * sed_lim(cC - czL.x, t_cz[cy][cx + 1u].x - cC, vl)));\n"
        "            float hf = 0.5f * (h0L.x + hC), dxx_f = 0.5f * (h1L.x + dxxC), dxy_f = 0.5f * (h0L.w + dxyC);\n"
        "            float dcdx = (cC - czL.x) / p.dx;\n"
        "            float dcdy = (dxy_f != 0.0f) ? ((t_cz[cy+1u][cx].x + t_cz[cy+1u][cx-1u].x - t_cz[cy-1u][cx].x - t_cz[cy-1u][cx-1u].x) / (4.0f * p.dy)) : 0.0f;\n"
        "            fC_L = qx * cf - hf * (dxx_f * dcdx + dxy_f * dcdy);\n"
        "        }\n"
        "        float ua = 0.5f * (h0L.y + uC);\n"
        "        fB_L = ua >= 0.0f ? h1L.z : qbxC;\n"
        "        if (p.beta_slope > 0.0f) {\n"
        "            float qm = 0.5f * (hyd_hypot(h1L.z, h1L.w) + qmC);\n"
        "            if (qm > 0.0f) fB_L -= p.beta_slope * qm * ((zC - czL.y) / p.dx);\n"
        "        }\n"
        "    }\n"
        "    if (gx + 1u < p.nx || per) {\n"
        "        float4 h0R = t_h0[hy][hx + 1u], h1R = t_h1[hy][hx + 1u];\n"
        "        float2 czR = t_cz[cy][cx + 1u];\n"
        "        if (hC > p.h_dry && h0R.x > p.h_dry) {\n"
        "            float qx = 0.5f * (hC * uC + h0R.x * h0R.y);\n"
        "            float cf = (qx >= 0.0f)\n"
        "                ? (cC    + (fo ? 0.0f : 0.5f * sed_lim(cC - t_cz[cy][cx - 1u].x, czR.x - cC, vl)))\n"
        "                : (czR.x - (fo ? 0.0f : 0.5f * sed_lim(czR.x - cC, t_cz[cy][cx + 2u].x - czR.x, vl)));\n"
        "            float hf = 0.5f * (hC + h0R.x), dxx_f = 0.5f * (dxxC + h1R.x), dxy_f = 0.5f * (dxyC + h0R.w);\n"
        "            float dcdx = (czR.x - cC) / p.dx;\n"
        "            float dcdy = (dxy_f != 0.0f) ? ((t_cz[cy+1u][cx+1u].x + t_cz[cy+1u][cx].x - t_cz[cy-1u][cx+1u].x - t_cz[cy-1u][cx].x) / (4.0f * p.dy)) : 0.0f;\n"
        "            fC_R = qx * cf - hf * (dxx_f * dcdx + dxy_f * dcdy);\n"
        "        }\n"
        "        float ua = 0.5f * (uC + h0R.y);\n"
        "        fB_R = ua >= 0.0f ? qbxC : h1R.z;\n"
        "        if (p.beta_slope > 0.0f) {\n"
        "            float qm = 0.5f * (qmC + hyd_hypot(h1R.z, h1R.w));\n"
        "            if (qm > 0.0f) fB_R -= p.beta_slope * qm * ((czR.y - zC) / p.dx);\n"
        "        }\n"
        "    }\n"
        "    float gC_B = 0.0f, gC_T = 0.0f, gB_B = 0.0f, gB_T = 0.0f;\n"
        "    if (gy > 0u || per) {\n"
        "        float4 h0B = t_h0[hy - 1u][hx], h1B = t_h1[hy - 1u][hx];\n"
        "        float2 czB = t_cz[cy - 1u][cx];\n"
        "        if (h0B.x > p.h_dry && hC > p.h_dry) {\n"
        "            float qy = 0.5f * (h0B.x * h0B.z + hC * vC);\n"
        "            float cf = (qy >= 0.0f)\n"
        "                ? (czB.x + (fo ? 0.0f : 0.5f * sed_lim(czB.x - t_cz[cy - 2u][cx].x, cC - czB.x, vl)))\n"
        "                : (cC    - (fo ? 0.0f : 0.5f * sed_lim(cC - czB.x, t_cz[cy + 1u][cx].x - cC, vl)));\n"
        "            float hf = 0.5f * (h0B.x + hC), dyy_f = 0.5f * (h1B.y + dyyC), dxy_f = 0.5f * (h0B.w + dxyC);\n"
        "            float dcdy = (cC - czB.x) / p.dy;\n"
        "            float dcdx = (dxy_f != 0.0f) ? ((t_cz[cy][cx+1u].x + t_cz[cy-1u][cx+1u].x - t_cz[cy][cx-1u].x - t_cz[cy-1u][cx-1u].x) / (4.0f * p.dx)) : 0.0f;\n"
        "            gC_B = qy * cf - hf * (dyy_f * dcdy + dxy_f * dcdx);\n"
        "        }\n"
        "        float va = 0.5f * (h0B.z + vC);\n"
        "        gB_B = va >= 0.0f ? h1B.w : qbyC;\n"
        "        if (p.beta_slope > 0.0f) {\n"
        "            float qm = 0.5f * (hyd_hypot(h1B.z, h1B.w) + qmC);\n"
        "            if (qm > 0.0f) gB_B -= p.beta_slope * qm * ((zC - czB.y) / p.dy);\n"
        "        }\n"
        "    }\n"
        "    if (gy + 1u < p.ny || per) {\n"
        "        float4 h0T = t_h0[hy + 1u][hx], h1T = t_h1[hy + 1u][hx];\n"
        "        float2 czT = t_cz[cy + 1u][cx];\n"
        "        if (hC > p.h_dry && h0T.x > p.h_dry) {\n"
        "            float qy = 0.5f * (hC * vC + h0T.x * h0T.z);\n"
        "            float cf = (qy >= 0.0f)\n"
        "                ? (cC    + (fo ? 0.0f : 0.5f * sed_lim(cC - t_cz[cy - 1u][cx].x, czT.x - cC, vl)))\n"
        "                : (czT.x - (fo ? 0.0f : 0.5f * sed_lim(czT.x - cC, t_cz[cy + 2u][cx].x - czT.x, vl)));\n"
        "            float hf = 0.5f * (hC + h0T.x), dyy_f = 0.5f * (dyyC + h1T.y), dxy_f = 0.5f * (dxyC + h0T.w);\n"
        "            float dcdy = (czT.x - cC) / p.dy;\n"
        "            float dcdx = (dxy_f != 0.0f) ? ((t_cz[cy+1u][cx+1u].x + t_cz[cy][cx+1u].x - t_cz[cy+1u][cx-1u].x - t_cz[cy][cx-1u].x) / (4.0f * p.dx)) : 0.0f;\n"
        "            gC_T = qy * cf - hf * (dyy_f * dcdy + dxy_f * dcdx);\n"
        "        }\n"
        "        float va = 0.5f * (vC + h0T.z);\n"
        "        gB_T = va >= 0.0f ? qbyC : h1T.w;\n"
        "        if (p.beta_slope > 0.0f) {\n"
        "            float qm = 0.5f * (qmC + hyd_hypot(h1T.z, h1T.w));\n"
        "            if (qm > 0.0f) gB_T -= p.beta_slope * qm * ((czT.y - zC) / p.dy);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    uint idx = gy * p.nx + gx;\n"
        "    float dtdx = p.dt / p.dx, dtdy = p.dt / p.dy;\n"
        "    float cn = (hC > p.h_dry) ? ((hC * cC - dtdx * (fC_R - fC_L) - dtdy * (gC_T - gC_B)) / hC) : cC;\n"
        "    float zn = zC - (dtdx / p.om_por) * (fB_R - fB_L) - (dtdy / p.om_por) * (gB_T - gB_B);\n"
        "    if (!isfinite(cn) || !isfinite(zn)) { hyd_set_st(st, ST_NONFINITE); cz_dst[idx] = float2(0.0f, zC); return; }\n"
        "    if (p.stage_mode == 2u) {\n"
        "        float2 b0 = cz_base[idx];\n"
        "        cn = 0.5f * (b0.x + cn); zn = 0.5f * (b0.y + zn);\n"
        "        if (!isfinite(cn) || !isfinite(zn)) { hyd_set_st(st, ST_NONFINITE); cz_dst[idx] = float2(0.0f, zC); return; }\n"
        "    }\n"
        "    if ((p.stage_mode == 0u || p.stage_mode == 2u) && p.decay_fac != 1.0f) cn *= p.decay_fac;\n"
        "    cz_dst[idx] = float2(cn, zn);\n"
        "}\n"
        "\n"
        "kernel void k_sed_unpack_red(\n"
        "    device const float4 *hyd0 [[buffer(0)]],\n"
        "    device const float2 *cz_fin [[buffer(1)]],\n"
        "    device float *c_out [[buffer(2)]],\n"
        "    device float *zb_out [[buffer(3)]],\n"
        "    device float *red_part [[buffer(4)]],\n"
        "    device HydroStat *st [[buffer(5)]],\n"
        "    constant HydroSedP &p [[buffer(6)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = hyd_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint n = p.nx * p.ny, stride = nbg * 256u;\n"
        "    bool want_r = (p.mask & (32u | 64u)) != 0u;\n"
        "    float s_fin = 0.0f, b_fin = 0.0f, cmx = 0.0f, sc = 0.0f, ss = 0.0f;\n"
        "    for (uint i = bid * 256u + tid; i < n; i += stride) {\n"
        "        float2 cz = cz_fin[i];\n"
        "        c_out[i] = cz.x; zb_out[i] = cz.y;\n"
        "        if (want_r) {\n"
        "            s_fin += hyd0[i].x * cz.x; b_fin += cz.y;\n"
        "            if (cz.x > cmx) cmx = cz.x;\n"
        "            hyd_ssq_add(sc, ss, cz.x);\n"
        "        }\n"
        "    }\n"
        "    if (!want_r) return;\n"
        "    threadgroup float sh0[8], sh1[8], sh2[8], sh3[8], sh4[8];\n"
        "    float r0 = simd_sum(s_fin), r1 = simd_sum(b_fin), r2 = simd_max(cmx);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(sc, ss, simd_shuffle_down(sc, off), simd_shuffle_down(ss, off));\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) {\n"
        "        uint sg = tid >> 5u;\n"
        "        sh0[sg] = r0; sh1[sg] = r1; sh2[sg] = r2; sh3[sg] = sc; sh4[sg] = ss;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            t0 += sh0[k]; t1 += sh1[k]; t2 = fmax(t2, sh2[k]); hyd_ssq_merge(t3, t4, sh3[k], sh4[k]);\n"
        "        }\n"
        "        uint o = bid * 5u;\n"
        "        red_part[o+0]=t0; red_part[o+1]=t1; red_part[o+2]=t2; red_part[o+3]=t3; red_part[o+4]=t4;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_sed_red_fin(\n"
        "    device const float *red_part [[buffer(0)]],\n"
        "    device const float4 *init_in [[buffer(1)]],\n"
        "    device float *sum_out [[buffer(2)]],\n"
        "    device HydroStat *st [[buffer(3)]],\n"
        "    constant HydroSedP &p [[buffer(4)]],\n"
        "    constant uint &n_blks [[buffer(5)]],\n"
        "    uint slid [[thread_index_in_simdgroup]]) {\n"
        "    uint skip = simd_broadcast(hyd_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;\n"
        "    for (uint i = slid; i < n_blks; i += 32u) {\n"
        "        uint o = i * 5u;\n"
        "        t0 += red_part[o+0]; t1 += red_part[o+1]; t2 = fmax(t2, red_part[o+2]);\n"
        "        hyd_ssq_merge(t3, t4, red_part[o+3], red_part[o+4]);\n"
        "    }\n"
        "    t0 = simd_sum(t0); t1 = simd_sum(t1); t2 = simd_max(t2);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        hyd_ssq_merge(t3, t4, simd_shuffle_down(t3, off), simd_shuffle_down(t4, off));\n"
        "    }\n"
        "    if (slid == 0u) {\n"
        "        float ca = p.dx * p.dy;\n"
        "        float si = init_in[0].x * ca, bi = init_in[0].y * ca, qbmx = init_in[0].z;\n"
        "        float sf = t0 * ca, bf = t1 * ca;\n"
        "        float s_exp = si * exp(-p.k_decay * p.dt * float(p.n_steps));\n"
        "        float s_rel = fabs(sf - s_exp) / (fabs(s_exp) + 1.0e-12f);\n"
        "        float b_rel = fabs(bf - bi) / (fabs(bi) + 1.0e-12f);\n"
        "        if ((p.mask & 32u) != 0u) {\n"
        "            sum_out[0] = si; sum_out[1] = sf; sum_out[2] = s_rel;\n"
        "            sum_out[3] = bi; sum_out[4] = bf; sum_out[5] = b_rel;\n"
        "            sum_out[6] = t2; sum_out[7] = qbmx;\n"
        "        }\n"
        "        st->total_val = sf; st->aux_val = b_rel; st->ssq_sc = t3; st->ssq_ss = t4; st->peak_val = t2;\n"
        "        atomic_store_explicit(&st->max_iters, p.n_steps, memory_order_relaxed);\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// PSO Cache (Runtime-Compiled with MTLMathModeSafe, Keyed per MTLDevice)
// ---------------------------------------------------------------------------

typedef enum hyd_pso_id {
    PSO_ZERO_U32 = 0,
    PSO_WRITE_SUMMARY,
    PSO_REDUCE_BATCH_MET,
    PSO_SWE_VAL_PACK,
    PSO_SWE_INIT_FIN,
    PSO_SWE_STAGE,
    PSO_SWE_UNPACK_RED,
    PSO_SWE_RED_FIN,
    PSO_SV_TGSRAM,
    PSO_SV_GEN_INIT,
    PSO_SV_GEN_STEP,
    PSO_SV_GEN_FIN,
    PSO_RICH_SG32,
    PSO_RICH_GEN,
    PSO_AQ_VAL_INIT,
    PSO_AQ_COPY_H,
    PSO_AQ_BUILD_T,
    PSO_AQ_BUILD_DR,
    PSO_AQ_PCG_INIT,
    PSO_AQ_PCG_INIT_FIN,
    PSO_AQ_SPMV_DOT,
    PSO_AQ_ALPHA_FIN,
    PSO_AQ_UPD_DOT,
    PSO_AQ_BETA_FIN,
    PSO_AQ_P_UPD,
    PSO_AQ_RBSOR,
    PSO_AQ_POST_PART,
    PSO_AQ_POST_FIN,
    PSO_RUNOFF_TILED32,
    PSO_SED_VAL_PREP,
    PSO_SED_INIT_FIN,
    PSO_SED_STAGE,
    PSO_SED_UNPACK_RED,
    PSO_SED_RED_FIN,
    PSO_COUNT
} hyd_pso_id;

static const char *const k_hyd_fn_names[PSO_COUNT] = {
    "k_zero_u32",       "k_write_summary",   "k_reduce_batch_met",
    "k_swe_val_pack",   "k_swe_init_fin",    "k_swe_stage",
    "k_swe_unpack_red", "k_swe_red_fin",     "k_sv_tgsram",
    "k_sv_gen_init",    "k_sv_gen_step",     "k_sv_gen_fin",
    "k_rich_sg32",      "k_rich_gen",        "k_aq_val_init",
    "k_aq_copy_h",      "k_aq_build_t",      "k_aq_build_dr",
    "k_aq_pcg_init",    "k_aq_pcg_init_fin", "k_aq_spmv_dot",
    "k_aq_alpha_fin",   "k_aq_upd_dot",      "k_aq_beta_fin",
    "k_aq_p_upd",       "k_aq_rbsor",        "k_aq_post_part",
    "k_aq_post_fin",    "k_runoff_tiled32",  "k_sed_val_prep",
    "k_sed_init_fin",   "k_sed_stage",       "k_sed_unpack_red",
    "k_sed_red_fin",
};

static const int k_hyd_fn_part[PSO_COUNT] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3,
};

@interface BmHydPsoCache : NSObject {
  @public
    id<MTLDevice> dev;
    id<MTLComputePipelineState> pso[PSO_COUNT];
}
@end
@implementation BmHydPsoCache
@end

static pthread_mutex_t g_hyd_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<BmHydPsoCache *> *g_hyd_caches;

static BmHydPsoCache *hyd_get_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_hyd_cache_mu);
    if (g_hyd_caches == nil) g_hyd_caches = [NSMutableArray new];
    for (BmHydPsoCache *c in g_hyd_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_hyd_cache_mu);
            return c;
        }
    }
    pthread_mutex_unlock(&g_hyd_cache_mu);

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> libs[3];
    libs[0] = [dev newLibraryWithSource:hydro_metal_source_part1()
                                options:opts
                                  error:&err];
    if (libs[0] == nil) {
        set_msg(msg, msz,
                err ? err.localizedDescription.UTF8String
                    : "Failed to compile hydro Metal part 1");
        return nil;
    }
    libs[1] = [dev newLibraryWithSource:hydro_metal_source_part2()
                                options:opts
                                  error:&err];
    if (libs[1] == nil) {
        set_msg(msg, msz,
                err ? err.localizedDescription.UTF8String
                    : "Failed to compile hydro Metal part 2");
        return nil;
    }
    libs[2] = [dev newLibraryWithSource:hydro_metal_source_part3()
                                options:opts
                                  error:&err];
    if (libs[2] == nil) {
        set_msg(msg, msz,
                err ? err.localizedDescription.UTF8String
                    : "Failed to compile hydro Metal part 3");
        return nil;
    }

    BmHydPsoCache *nc = [BmHydPsoCache new];
    nc->dev = dev;
    for (int i = 0; i < PSO_COUNT; i++) {
        NSString *name = [NSString stringWithUTF8String:k_hyd_fn_names[i]];
        id<MTLFunction> fn = [libs[k_hyd_fn_part[i] - 1] newFunctionWithName:name];
        if (fn == nil) {
            char buf[128];
            snprintf(buf, sizeof buf, "Missing Metal kernel %s",
                     k_hyd_fn_names[i]);
            set_msg(msg, msz, buf);
            return nil;
        }
        nc->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (nc->pso[i] == nil) {
            set_msg(msg, msz,
                    err ? err.localizedDescription.UTF8String
                        : "Failed to create hydro PSO");
            return nil;
        }
    }

    pthread_mutex_lock(&g_hyd_cache_mu);
    for (BmHydPsoCache *c in g_hyd_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_hyd_cache_mu);
            return c;
        }
    }
    [g_hyd_caches addObject:nc];
    pthread_mutex_unlock(&g_hyd_cache_mu);
    return nc;
}

static inline int pso_fits_sg32(id<MTLComputePipelineState> ps, uint32_t tg)
{
    if (ps == nil) return 0;
    if (ps.threadExecutionWidth != 32u) return 0;
    return ps.maxTotalThreadsPerThreadgroup >= tg;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

@interface BmHydScratchSlot : NSObject {
  @public
    id<MTLSharedEvent> ev;
    uint64_t ev_val;
    id<MTLBuffer> st_buf;
    id<MTLBuffer> bufs[HYD_SCRATCH_BUFS];
    size_t caps[HYD_SCRATCH_BUFS];
}
@end
@implementation BmHydScratchSlot
@end

static inline int wait_shared_event(id<MTLSharedEvent> ev, uint64_t target)
{
    if (ev.signaledValue >= target) return 1;
    uint64_t t0 = bm_cpu_now_ns();
    uint32_t spins = 0u;
    while (ev.signaledValue < target) {
        if (++spins < 4096u) {
            __asm__ volatile("yield");
        } else {
            if (bm_cpu_now_ns() - t0 > HYD_GPU_SPIN_TIMEOUT_NS) return 0;
            struct timespec ts = {0, 10000};
            nanosleep(&ts, NULL);
        }
    }
    return 1;
}

static BmHydScratchSlot *pool_acquire(id<MTLDevice> dev,
                                      NSMutableArray<BmHydScratchSlot *> *pool,
                                      pthread_mutex_t *mu)
{
    pthread_mutex_lock(mu);
    for (NSUInteger i = 0; i < pool.count; i++) {
        BmHydScratchSlot *s = pool[i];
        if (s->ev.signaledValue >= s->ev_val) {
            [pool removeObjectAtIndex:i];
            pthread_mutex_unlock(mu);
            return s;
        }
    }
    pthread_mutex_unlock(mu);

    BmHydScratchSlot *ns = [BmHydScratchSlot new];
    ns->ev = [dev newSharedEvent];
    if (ns->ev == nil) return nil;
    ns->ev_val = 0ull;
    ns->st_buf = [dev newBufferWithLength:sizeof(HydroStatHost)
                                  options:MTLResourceStorageModeShared];
    if (ns->st_buf == nil) return nil;
    return ns;
}

static void pool_release(BmHydScratchSlot *slot,
                         NSMutableArray<BmHydScratchSlot *> *pool,
                         pthread_mutex_t *mu)
{
    if (slot == nil) return;
    pthread_mutex_lock(mu);
    if (pool.count < HYD_POOL_KEEP) [pool addObject:slot];
    pthread_mutex_unlock(mu);
}

static bm_status sc_prepare(id<MTLDevice> dev, BmHydScratchSlot *slot,
                            const size_t *needs, uint32_t count)
{
    if (count > HYD_SCRATCH_BUFS) return BM_ERR_ARG;
    size_t total = sizeof(HydroStatHost);
    for (uint32_t i = 0u; i < count; i++) {
        if (needs[i] > (size_t)UINT32_MAX) return BM_ERR_MEMORY;
        if (needs[i] > HYD_SCRATCH_MAX_TOTAL - total) return BM_ERR_MEMORY;
        total += needs[i];
    }
    for (uint32_t i = 0u; i < count; i++) {
        size_t req = needs[i];
        if (req == 0u) continue;
        if (slot->bufs[i] == nil || slot->caps[i] < req) {
            size_t alloc_sz = (req + 255u) & ~(size_t)255u;
            if (alloc_sz > (size_t)UINT32_MAX) alloc_sz = req;
            id<MTLBuffer> nb =
                [dev newBufferWithLength:alloc_sz
                                 options:MTLResourceStorageModePrivate];
            if (nb == nil) return BM_ERR_MEMORY;
            slot->bufs[i] = nb;
            slot->caps[i] = alloc_sz;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shape-Keyed Adaptive HETERO Calibration (Saint-Venant, Richards, Runoff)
// ---------------------------------------------------------------------------

#define HYD_HETERO_SLOTS 32u

typedef struct hyd_hetero_entry {
    uint64_t key;
    uint32_t used;
    uint32_t calls;
    uint32_t tick;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double split_ns;
    double gpu_solo_ns;
    double cpu_solo_ns;
    int alone_mode; // 0 = split, 1 = gpu_alone, 2 = cpu_alone
} hyd_hetero_entry;

struct bm_gpu_hydro {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    BmHydPsoCache *cache;
    bm_hydro_mode mode;
    pthread_mutex_t pool_lock;
    pthread_mutex_t cal_lock;
    NSMutableArray<BmHydScratchSlot *> *pool;
    float split_override; // guarded by cal_lock
    hyd_hetero_entry htab[HYD_HETERO_SLOTS];
    uint32_t hnext;
};

static pthread_mutex_t g_hydro_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static BmHydPsoCache *lazy_cache_build(bm_gpu_hydro *c, char *msg, size_t msg_sz)
{
    if (c == nil) return nil;
    void *raw = __atomic_load_n((void **)(void *)&c->cache, __ATOMIC_ACQUIRE);
    BmHydPsoCache *have = (__bridge BmHydPsoCache *)raw;
    if (have != nil) return have;
    pthread_mutex_lock(&g_hydro_build_lock);
    if (c->cache == nil) {
        BmHydPsoCache *built = hyd_get_cache(c->dev, msg, msg_sz);
        if (built != nil) {
            __atomic_store_n((void **)(void *)&c->cache, (__bridge void *)built,
                             __ATOMIC_RELEASE);
        }
    }
    BmHydPsoCache *out = (__bridge BmHydPsoCache *)__atomic_load_n((void **)(void *)&c->cache,
                                                   __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_hydro_build_lock);
    return out;
}

static BmHydPsoCache *lazy_cache_get(const bm_gpu_hydro *ctx_in)
{
    return lazy_cache_build((bm_gpu_hydro *)ctx_in, nil, 0u);
}

static inline uint64_t hyd_hetero_key(uint32_t pillar, uint32_t a, uint32_t b,
                                      uint32_t c)
{
    uint64_t k = ((uint64_t)pillar << 56) ^ ((uint64_t)a << 32) ^
                 ((uint64_t)b << 12) ^ (uint64_t)c;
    return k == 0ull ? 1ull : k;
}

static hyd_hetero_entry *hetero_find_locked(bm_gpu_hydro *ctx, uint64_t key)
{
    for (uint32_t i = 0u; i < HYD_HETERO_SLOTS; i++) {
        if (ctx->htab[i].used && ctx->htab[i].key == key) return &ctx->htab[i];
    }
    for (uint32_t i = 0u; i < HYD_HETERO_SLOTS; i++) {
        if (!ctx->htab[i].used) {
            memset(&ctx->htab[i], 0, sizeof ctx->htab[i]);
            ctx->htab[i].used = 1u;
            ctx->htab[i].key = key;
            ctx->htab[i].gpu_frac = 0.78;
            return &ctx->htab[i];
        }
    }
    uint32_t slot = ctx->hnext++ % HYD_HETERO_SLOTS;
    memset(&ctx->htab[slot], 0, sizeof ctx->htab[slot]);
    ctx->htab[slot].used = 1u;
    ctx->htab[slot].key = key;
    ctx->htab[slot].gpu_frac = 0.78;
    return &ctx->htab[slot];
}

static double hetero_choose_frac(bm_gpu_hydro *ctx, uint64_t key,
                                 int *probe_kind_out)
{
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f && ov < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        *probe_kind_out = 0;
        return (double)ov;
    }
    hyd_hetero_entry *e = hetero_find_locked(ctx, key);
    uint32_t call = e->calls++;
    double frac = e->gpu_frac;
    int probe = 0;
    if (call == 0u) {
        frac = 0.75;
        probe = 0;
    } else if (call == 1u) {
        frac = e->gpu_frac;
        probe = 0;
    } else if (call == 2u) {
        // Call-3 GPU-alone probe whenever frac >= 0.50
        if (e->gpu_frac >= 0.50) {
            frac = 1.0;
            probe = 1;
        } else {
            frac = 0.0;
            probe = 2;
        }
    } else if (call == 3u) {
        // Rate-gated CPU solo probe (cpu_rate >= 0.35*gpu_rate && gpu_frac < 0.70)
        if (e->alone_mode == 2) {
            frac = 0.0;
            probe = 0;
        } else if (e->gpu_rate > 0.0 && e->cpu_rate >= 0.35 * e->gpu_rate &&
                   e->gpu_frac < 0.70) {
            frac = 0.0;
            probe = 2;
        } else {
            frac = e->alone_mode == 1 ? 1.0 : e->gpu_frac;
            probe = 0;
        }
    } else {
        uint32_t tk = ++e->tick;
        if (tk % HYD_HETERO_WINDOW == 0u) {
            // 64-call periodic recalibration (even when alone_mode == 2 / frac <= 0)
            frac = e->gpu_frac;
            if (frac < HYD_HETERO_MIN_FRAC) frac = HYD_HETERO_MIN_FRAC;
            if (frac > HYD_HETERO_MAX_FRAC) frac = HYD_HETERO_MAX_FRAC;
            probe = 0;
        } else if (tk % HYD_HETERO_WINDOW == HYD_HETERO_ALONE_TICK &&
                   e->gpu_frac >= 0.85) {
            frac = 1.0;
            probe = 1;
        } else if (e->alone_mode == 1) {
            frac = 1.0;
        } else if (e->alone_mode == 2) {
            frac = 0.0;
        } else {
            frac = e->gpu_frac;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    *probe_kind_out = probe;
    return frac;
}

static void hetero_record(bm_gpu_hydro *ctx, uint64_t key, int probe_kind,
                          uint32_t g_items, uint64_t g_ns, uint32_t c_items,
                          uint64_t c_ns, int gpu_already_done)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f && ctx->split_override < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    hyd_hetero_entry *e = hetero_find_locked(ctx, key);
    if (g_items > 0u && g_ns > 0ull) {
        double r = (double)g_items / (double)g_ns;
        if (gpu_already_done && c_items > 0u) {
            if (e->gpu_rate <= 0.0 || r * 1.35 > e->gpu_rate) {
                e->gpu_rate = r * 1.35;
            }
        } else if (e->gpu_rate <= 0.0 || probe_kind == 1 || e->calls <= 2u ||
                   r > e->gpu_rate * HYD_HETERO_SNAP_RATIO ||
                   e->gpu_rate > r * HYD_HETERO_SNAP_RATIO) {
            e->gpu_rate = r;
        } else {
            e->gpu_rate = HYD_HETERO_RATE_ALPHA * r +
                          (1.0 - HYD_HETERO_RATE_ALPHA) * e->gpu_rate;
        }
    }
    if (c_items > 0u && c_ns > 0ull) {
        double r = (double)c_items / (double)c_ns;
        if (e->cpu_rate <= 0.0 || e->calls <= 2u ||
            r > e->cpu_rate * HYD_HETERO_SNAP_RATIO ||
            e->cpu_rate > r * HYD_HETERO_SNAP_RATIO) {
            e->cpu_rate = r;
        } else {
            e->cpu_rate = HYD_HETERO_RATE_ALPHA * r +
                          (1.0 - HYD_HETERO_RATE_ALPHA) * e->cpu_rate;
        }
    }
    if (g_items > 0u && c_items > 0u) {
        double w = (double)(g_ns > c_ns ? g_ns : c_ns);
        if (e->split_ns <= 0.0 || e->calls <= 2u ||
            w > e->split_ns * HYD_HETERO_SNAP_RATIO ||
            e->split_ns > w * HYD_HETERO_SNAP_RATIO) {
            e->split_ns = w;
        } else {
            e->split_ns = HYD_HETERO_RATE_ALPHA * w +
                          (1.0 - HYD_HETERO_RATE_ALPHA) * e->split_ns;
        }
    } else if (g_items > 0u && c_items == 0u && g_ns > 0ull) {
        double w = (double)g_ns;
        e->gpu_solo_ns = (e->gpu_solo_ns <= 0.0 || probe_kind == 1)
                             ? w
                             : (HYD_HETERO_RATE_ALPHA * w +
                                (1.0 - HYD_HETERO_RATE_ALPHA) * e->gpu_solo_ns);
    } else if (c_items > 0u && g_items == 0u && c_ns > 0ull) {
        double w = (double)c_ns;
        e->cpu_solo_ns = (e->cpu_solo_ns <= 0.0 || probe_kind == 2)
                             ? w
                             : (HYD_HETERO_RATE_ALPHA * w +
                                (1.0 - HYD_HETERO_RATE_ALPHA) * e->cpu_solo_ns);
    }
    if (e->gpu_rate > 0.0 && e->cpu_rate > 0.0) {
        double opt = e->gpu_rate / (e->gpu_rate + e->cpu_rate);
        if (opt < HYD_HETERO_MIN_FRAC) opt = HYD_HETERO_MIN_FRAC;
        if (opt > HYD_HETERO_MAX_FRAC) opt = HYD_HETERO_MAX_FRAC;
        if (fabs(opt - e->gpu_frac) > HYD_HETERO_HYSTERESIS) e->gpu_frac = opt;
        int dec = 0;
        int cpu_wins = (e->cpu_solo_ns > 0.0 && e->split_ns > 0.0 &&
                        e->cpu_solo_ns <= e->split_ns * 0.98);
        int gpu_wins = (e->gpu_solo_ns > 0.0 && e->split_ns > 0.0 &&
                        e->gpu_solo_ns <= e->split_ns * 0.98);
        if (cpu_wins && gpu_wins) {
            dec = (e->cpu_solo_ns <= e->gpu_solo_ns) ? 2 : 1;
        } else if (cpu_wins) {
            dec = 2;
        } else if (gpu_wins) {
            dec = 1;
        } else {
            uint32_t tot = g_items + c_items;
            double t_gpu = (double)tot / e->gpu_rate;
            double t_cpu = (double)tot / e->cpu_rate;
            double t_spl = (double)tot / (e->gpu_rate + e->cpu_rate);
            if (t_gpu <= t_spl * 1.015 && e->gpu_frac > 0.94) dec = 1;
            else if (t_cpu <= t_spl * 1.015 && e->gpu_frac < 0.12) dec = 2;
        }
        e->alone_mode = dec;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

// ---------------------------------------------------------------------------
// Context Lifecycle
// ---------------------------------------------------------------------------

bm_status bm_gpu_hydro_create(void *device, void *queue, bm_hydro_mode mode,
                              bm_gpu_hydro **out, char *message,
                              size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "Invalid bm_hydro_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev =
            device ? (__bridge id<MTLDevice>)device : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "No Metal device available");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q = queue ? (__bridge id<MTLCommandQueue>)queue
                                      : [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size, "Metal queue device mismatch");
            return BM_ERR_ARG;
        }

        bm_gpu_hydro *ctx = (bm_gpu_hydro *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "Out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->mode = mode;
        pthread_mutex_init(&ctx->pool_lock, NULL);
        pthread_mutex_init(&ctx->cal_lock, NULL);
        ctx->pool = [NSMutableArray new];
        ctx->split_override = 0.0f;
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_HYDRO_CPU && mode != BM_HYDRO_AUTO &&
        lazy_cache_build(ctx, message, message_size) == nil) {
        bm_gpu_hydro_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        set_msg(message, message_size, "ok");
        return BM_OK;
    }
}

void bm_gpu_hydro_free(bm_gpu_hydro *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->pool_lock);
        for (BmHydScratchSlot *s in ctx->pool) {
            wait_shared_event(s->ev, s->ev_val);
        }
        [ctx->pool removeAllObjects];
        ctx->pool = nil;
        pthread_mutex_unlock(&ctx->pool_lock);
        pthread_mutex_destroy(&ctx->pool_lock);
        pthread_mutex_destroy(&ctx->cal_lock);
        // The cache is owned by the device-keyed table, not by this
        // context, so clearing the field must not release it.
        __atomic_store_n((void **)(void *)&ctx->cache, NULL, __ATOMIC_RELEASE);
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_hydro_set_split(bm_gpu_hydro *ctx, float gpu_frac)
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
// Common Encoding & Commit Helpers
// ---------------------------------------------------------------------------

static void enc_zero_buf(id<MTLComputeCommandEncoder> enc, BmHydPsoCache *cache,
                         id<MTLBuffer> buf, size_t off, uint32_t n_u32)
{
    [enc setComputePipelineState:cache->pso[PSO_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n_u32 length:sizeof n_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_u32, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_write_summary_if_any(id<MTLComputeCommandEncoder> enc,
                                     BmHydPsoCache *cache,
                                     id<MTLBuffer> st_buf,
                                     bm_hydro_buf summary, uint32_t items,
                                     uint32_t rms_denom)
{
    if (summary.buf == NULL) return;
    uint32_t meta[2] = {items, rms_denom};
    [enc setComputePipelineState:cache->pso[PSO_WRITE_SUMMARY]];
    [enc setBuffer:st_buf offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)summary.buf
            offset:summary.off
           atIndex:1];
    [enc setBytes:meta length:sizeof meta atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static inline bm_status commit_and_wait(id<MTLCommandBuffer> cb,
                                        BmHydScratchSlot *slot,
                                        uint64_t *gpu_ns_out)
{
    uint64_t val = ++slot->ev_val;
    [cb encodeSignalEvent:slot->ev value:val];
    uint64_t t0 = bm_cpu_now_ns();
    [cb commit];
    if (!wait_shared_event(slot->ev, val)) return BM_ERR_METAL;
    uint64_t t1 = bm_cpu_now_ns();
    if (gpu_ns_out != NULL) *gpu_ns_out = t1 - t0;
    if (cb.status == MTLCommandBufferStatusError) return BM_ERR_METAL;
    HydroStatHost *hs = (HydroStatHost *)slot->st_buf.contents;
    return flags_to_status(hs->status_flags);
}

// ===========================================================================
// PILLAR 1: 2D Well-Balanced Shallow-Water Flood Hydraulics (GPU / AUTO / CPU)
// ===========================================================================

static bm_status validate_swe2d_bufs(
    id<MTLDevice> dev, bm_hydro_buf h_in, bm_hydro_buf qx_in,
    bm_hydro_buf qy_in, bm_hydro_buf zb_in, bm_hydro_buf manning_in,
    bm_hydro_buf rain_in, bm_hydro_buf h_out, bm_hydro_buf qx_out,
    bm_hydro_buf qy_out, bm_hydro_buf swe_summary_out, bm_hydro_buf summary,
    const bm_hydro_swe2d_params *params, int *any_priv_out)
{
    bm_status st = bm_hydro_swe2d_params_check(params);
    if (st != BM_OK) return st;
    const size_t nb = (size_t)params->nx * params->ny * 4u;
    id<MTLBuffer> b_hi = (__bridge id<MTLBuffer>)h_in.buf;
    id<MTLBuffer> b_qxi = (__bridge id<MTLBuffer>)qx_in.buf;
    id<MTLBuffer> b_qyi = (__bridge id<MTLBuffer>)qy_in.buf;
    id<MTLBuffer> b_zb = (__bridge id<MTLBuffer>)zb_in.buf;
    id<MTLBuffer> b_mn = (__bridge id<MTLBuffer>)manning_in.buf;
    id<MTLBuffer> b_rn = (__bridge id<MTLBuffer>)rain_in.buf;
    id<MTLBuffer> b_ho = (__bridge id<MTLBuffer>)h_out.buf;
    id<MTLBuffer> b_qxo = (__bridge id<MTLBuffer>)qx_out.buf;
    id<MTLBuffer> b_qyo = (__bridge id<MTLBuffer>)qy_out.buf;
    id<MTLBuffer> b_ss = (__bridge id<MTLBuffer>)swe_summary_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_hi, h_in.off, nb) ||
        !check_range(dev, b_qxi, qx_in.off, nb) ||
        !check_range(dev, b_qyi, qy_in.off, nb) ||
        !check_range(dev, b_zb, zb_in.off, nb) ||
        !check_range(dev, b_ho, h_out.off, nb) ||
        !check_range(dev, b_qxo, qx_out.off, nb) ||
        !check_range(dev, b_qyo, qy_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (b_mn != nil && !check_range(dev, b_mn, manning_in.off, nb)) return BM_ERR_ARG;
    if (b_rn != nil && !check_range(dev, b_rn, rain_in.off, nb)) return BM_ERR_ARG;
    if (b_ss != nil && !check_range(dev, b_ss, swe_summary_out.off,
                                    BM_HYDRO_SWE2D_SUM_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, HYD_SUM_BYTES)) return BM_ERR_ARG;

    hyd_mtl_range ins[6] = {
        {b_hi, h_in.off, nb},
        {b_qxi, qx_in.off, nb},
        {b_qyi, qy_in.off, nb},
        {b_zb, zb_in.off, nb},
        {b_mn, manning_in.off, b_mn ? nb : 0u},
        {b_rn, rain_in.off, b_rn ? nb : 0u},
    };
    hyd_mtl_range outs[5] = {
        {b_ho, h_out.off, nb},
        {b_qxo, qx_out.off, nb},
        {b_qyo, qy_out.off, nb},
        {b_ss, swe_summary_out.off, b_ss ? BM_HYDRO_SWE2D_SUM_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? HYD_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_hi) || is_private_buf(b_qxi) ||
            is_private_buf(b_qyi) || is_private_buf(b_zb) ||
            is_private_buf(b_mn) || is_private_buf(b_rn) ||
            is_private_buf(b_ho) || is_private_buf(b_qxo) ||
            is_private_buf(b_qyo) || is_private_buf(b_ss) ||
            is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status swe2d_encode_core(
    bm_gpu_hydro *ctx, id<MTLCommandBuffer> cb, BmHydScratchSlot *slot,
    bm_hydro_buf h_in, bm_hydro_buf qx_in, bm_hydro_buf qy_in,
    bm_hydro_buf zb_in, bm_hydro_buf manning_in, bm_hydro_buf rain_in,
    bm_hydro_buf h_out, bm_hydro_buf qx_out, bm_hydro_buf qy_out,
    bm_hydro_buf swe_summary_out, bm_hydro_buf summary,
    const bm_hydro_swe2d_params *params, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmHydPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_SWE_VAL_PACK], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SWE_INIT_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_SWE_STAGE], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SWE_UNPACK_RED], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SWE_RED_FIN], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nx = params->nx, ny = params->ny, n = nx * ny;
    const uint32_t n_blks = red_blocks(n);
    const int first_order =
        (params->flags & BM_HYDRO_SWE2D_FLAG_FIRST_ORDER) != 0u;
    size_t needs[6] = {
        (size_t)n * 16u,                         // 0: st0 (float4)
        (size_t)n * 16u,                         // 1: st1 (float4)
        first_order ? 64u : (size_t)n * 16u,     // 2: st_mid (float4)
        (size_t)n * 8u,                          // 3: aux (float2)
        (size_t)n_blks * 8u * 4u,                // 4: red_part
        64u,                                     // 5: init_out (float2)
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 6u);
    if (sc_st != BM_OK) return sc_st;

    HydroSweP sp;
    memset(&sp, 0, sizeof sp);
    sp.nx = nx;
    sp.ny = ny;
    sp.n_steps = params->n_steps;
    sp.mask = ((params->flags & BM_HYDRO_SWE2D_FLAG_OUTFLOW) ? 1u : 0u) |
              ((params->flags & BM_HYDRO_SWE2D_FLAG_PERIODIC) ? 2u : 0u) |
              ((params->flags & BM_HYDRO_SWE2D_FLAG_RUSANOV) ? 4u : 0u) |
              (manning_in.buf ? 8u : 0u) | (rain_in.buf ? 16u : 0u) |
              (swe_summary_out.buf ? 32u : 0u) |
              ((need_met || summary.buf != NULL) ? 64u : 0u);
    sp.dx = params->dx;
    sp.dy = params->dy;
    sp.dt = params->dt;
    sp.g = params->gravity == 0.0f ? 9.80665f : params->gravity;
    sp.manning_c = params->manning_const;
    sp.rain_c = params->rain_const;
    sp.h_dry = params->h_dry == 0.0f ? 1.0e-6f : params->h_dry;

    id<MTLBuffer> b_hi = (__bridge id<MTLBuffer>)h_in.buf;
    id<MTLBuffer> b_qxi = (__bridge id<MTLBuffer>)qx_in.buf;
    id<MTLBuffer> b_qyi = (__bridge id<MTLBuffer>)qy_in.buf;
    id<MTLBuffer> b_zb = (__bridge id<MTLBuffer>)zb_in.buf;
    id<MTLBuffer> b_mn = manning_in.buf ? (__bridge id<MTLBuffer>)manning_in.buf : b_hi;
    size_t mn_o = manning_in.buf ? manning_in.off : h_in.off;
    id<MTLBuffer> b_rn = rain_in.buf ? (__bridge id<MTLBuffer>)rain_in.buf : b_hi;
    size_t rn_o = rain_in.buf ? rain_in.off : h_in.off;
    id<MTLBuffer> b_ho = (__bridge id<MTLBuffer>)h_out.buf;
    id<MTLBuffer> b_qxo = (__bridge id<MTLBuffer>)qx_out.buf;
    id<MTLBuffer> b_qyo = (__bridge id<MTLBuffer>)qy_out.buf;
    id<MTLBuffer> b_ss = swe_summary_out.buf
                             ? (__bridge id<MTLBuffer>)swe_summary_out.buf
                             : slot->bufs[5];
    size_t ss_o = swe_summary_out.buf ? swe_summary_out.off : 0u;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(HydroStatHost) / 4u));

    [enc setComputePipelineState:cache->pso[PSO_SWE_VAL_PACK]];
    [enc setBuffer:b_hi offset:h_in.off atIndex:0];
    [enc setBuffer:b_qxi offset:qx_in.off atIndex:1];
    [enc setBuffer:b_qyi offset:qy_in.off atIndex:2];
    [enc setBuffer:b_zb offset:zb_in.off atIndex:3];
    [enc setBuffer:b_mn offset:mn_o atIndex:4];
    [enc setBuffer:b_rn offset:rn_o atIndex:5];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:6];
    [enc setBuffer:slot->bufs[3] offset:0 atIndex:7];
    [enc setBuffer:slot->bufs[4] offset:0 atIndex:8];
    [enc setBuffer:st_buf offset:0 atIndex:9];
    [enc setBytes:&sp length:sizeof sp atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if ((sp.mask & (32u | 64u)) != 0u) {
        [enc setComputePipelineState:cache->pso[PSO_SWE_INIT_FIN]];
        [enc setBuffer:slot->bufs[4] offset:0 atIndex:0];
        [enc setBuffer:slot->bufs[5] offset:0 atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:&n_blks length:sizeof n_blks atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    MTLSize g2 = MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), 1u);
    MTLSize t2 = MTLSizeMake(16u, 16u, 1u);
    id<MTLBuffer> cur = slot->bufs[0], nxt = slot->bufs[1], mid = slot->bufs[2];
    [enc setComputePipelineState:cache->pso[PSO_SWE_STAGE]];
    for (uint32_t step = 0u; step < params->n_steps; step++) {
        if (first_order) {
            sp.stage_mode = 0u;
            [enc setBuffer:cur offset:0 atIndex:0];
            [enc setBuffer:cur offset:0 atIndex:1];
            [enc setBuffer:slot->bufs[3] offset:0 atIndex:2];
            [enc setBuffer:nxt offset:0 atIndex:3];
            [enc setBuffer:st_buf offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof sp atIndex:5];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];
        } else {
            sp.stage_mode = 1u;
            [enc setBuffer:cur offset:0 atIndex:0];
            [enc setBuffer:cur offset:0 atIndex:1];
            [enc setBuffer:slot->bufs[3] offset:0 atIndex:2];
            [enc setBuffer:mid offset:0 atIndex:3];
            [enc setBuffer:st_buf offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof sp atIndex:5];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];

            sp.stage_mode = 2u;
            [enc setBuffer:mid offset:0 atIndex:0];
            [enc setBuffer:cur offset:0 atIndex:1];
            [enc setBuffer:slot->bufs[3] offset:0 atIndex:2];
            [enc setBuffer:nxt offset:0 atIndex:3];
            [enc setBuffer:st_buf offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof sp atIndex:5];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];
        }
        id<MTLBuffer> tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    [enc setComputePipelineState:cache->pso[PSO_SWE_UNPACK_RED]];
    [enc setBuffer:cur offset:0 atIndex:0];
    [enc setBuffer:b_ho offset:h_out.off atIndex:1];
    [enc setBuffer:b_qxo offset:qx_out.off atIndex:2];
    [enc setBuffer:b_qyo offset:qy_out.off atIndex:3];
    [enc setBuffer:slot->bufs[4] offset:0 atIndex:4];
    [enc setBuffer:st_buf offset:0 atIndex:5];
    [enc setBytes:&sp length:sizeof sp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if ((sp.mask & (32u | 64u)) != 0u) {
        [enc setComputePipelineState:cache->pso[PSO_SWE_RED_FIN]];
        [enc setBuffer:slot->bufs[4] offset:0 atIndex:0];
        [enc setBuffer:slot->bufs[5] offset:0 atIndex:1];
        [enc setBuffer:b_ss offset:ss_o atIndex:2];
        [enc setBuffer:st_buf offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc setBytes:&n_blks length:sizeof n_blks atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, n, n);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_hydro_swe2d_f32_encode(
    bm_gpu_hydro *ctx, void *cb_ptr, bm_hydro_buf h_in, bm_hydro_buf qx_in,
    bm_hydro_buf qy_in, bm_hydro_buf zb_in, bm_hydro_buf manning_in,
    bm_hydro_buf rain_in, bm_hydro_buf h_out, bm_hydro_buf qx_out,
    bm_hydro_buf qy_out, bm_hydro_buf swe_summary_out, bm_hydro_buf summary,
    const bm_hydro_swe2d_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_swe2d_bufs(
            ctx->dev, h_in, qx_in, qy_in, zb_in, manning_in, rain_in, h_out,
            qx_out, qy_out, swe_summary_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = swe2d_encode_core(ctx, cb, slot, h_in, qx_in, qy_in, zb_in,
                               manning_in, rain_in, h_out, qx_out, qy_out,
                               swe_summary_out, summary, params,
                               summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_hydro_swe2d_f32(bm_gpu_hydro *ctx, bm_hydro_buf h_in,
                                 bm_hydro_buf qx_in, bm_hydro_buf qy_in,
                                 bm_hydro_buf zb_in, bm_hydro_buf manning_in,
                                 bm_hydro_buf rain_in, bm_hydro_buf h_out,
                                 bm_hydro_buf qx_out, bm_hydro_buf qy_out,
                                 bm_hydro_buf swe_summary_out,
                                 const bm_hydro_swe2d_params *params,
                                 bm_hydro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_hydro_buf no_sum = {NULL, 0u};
        bm_status st = validate_swe2d_bufs(
            ctx->dev, h_in, qx_in, qy_in, zb_in, manning_in, rain_in, h_out,
            qx_out, qy_out, swe_summary_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_HYDRO_CPU || ctx->mode == BM_HYDRO_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->nx * params->ny;
        bm_hydro_mode eff = ctx->mode;
        if (eff == BM_HYDRO_AUTO) {
            eff = (!any_priv && n < 2048u) ? BM_HYDRO_CPU : BM_HYDRO_GPU;
        } else if (eff == BM_HYDRO_HETERO) {
            eff = BM_HYDRO_GPU;
        }
        if (eff == BM_HYDRO_CPU) {
            return bm_cpu_hydro_swe2d_f32(
                shared_f32_ro(h_in), shared_f32_ro(qx_in), shared_f32_ro(qy_in),
                shared_f32_ro(zb_in), shared_f32_ro(manning_in),
                shared_f32_ro(rain_in), shared_f32_rw(h_out),
                shared_f32_rw(qx_out), shared_f32_rw(qy_out),
                shared_f32_rw(swe_summary_out), params, info);
        }
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = swe2d_encode_core(ctx, cb, slot, h_in, qx_in, qy_in, zb_in,
                               manning_in, rain_in, h_out, qx_out, qy_out,
                               swe_summary_out, no_sum, params, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }
        uint64_t gns = 0ull;
        st = commit_and_wait(cb, slot, &gns);
        if (st == BM_OK && info != NULL) {
            HydroStatHost *hs = (HydroStatHost *)slot->st_buf.contents;
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iters_used = hs->max_iters;
            info->aux_count = hs->aux_count;
            info->total_value = (double)hs->total_val;
            info->aux_value = (double)hs->aux_val;
            info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, 0.0, 0.0, n);
            info->output_peak = (double)hs->peak_val;
            info->gpu_ns = (double)gns;
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

// ===========================================================================
// PILLAR 2: 1D Batched Saint-Venant River Hydraulics (GPU / CPU / HETERO)
// ===========================================================================

static bm_status validate_sv_bufs(
    id<MTLDevice> dev, bm_hydro_buf y_in, bm_hydro_buf q_in,
    bm_hydro_buf reach_cfg_in, bm_hydro_buf s0_in, bm_hydro_buf manning_in,
    bm_hydro_buf b_width_in, bm_hydro_buf q_up_series_in, bm_hydro_buf y_out,
    bm_hydro_buf q_out, bm_hydro_buf reach_stats_out, bm_hydro_buf summary,
    const bm_hydro_saint_venant_params *params, int *any_priv_out)
{
    bm_status st = bm_hydro_saint_venant_params_check(params);
    if (st != BM_OK) return st;
    const size_t nr = params->n_reaches, nc = params->n_cells, nt = params->n_steps;
    const size_t nb = nr * nc * 4u;
    id<MTLBuffer> b_yi = (__bridge id<MTLBuffer>)y_in.buf;
    id<MTLBuffer> b_qi = (__bridge id<MTLBuffer>)q_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)reach_cfg_in.buf;
    id<MTLBuffer> b_s0 = (__bridge id<MTLBuffer>)s0_in.buf;
    id<MTLBuffer> b_mn = (__bridge id<MTLBuffer>)manning_in.buf;
    id<MTLBuffer> b_bw = (__bridge id<MTLBuffer>)b_width_in.buf;
    id<MTLBuffer> b_qu = (__bridge id<MTLBuffer>)q_up_series_in.buf;
    id<MTLBuffer> b_yo = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> b_qo = (__bridge id<MTLBuffer>)q_out.buf;
    id<MTLBuffer> b_st = (__bridge id<MTLBuffer>)reach_stats_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_yi, y_in.off, nb) ||
        !check_range(dev, b_qi, q_in.off, nb) ||
        !check_range(dev, b_cf, reach_cfg_in.off, nr * BM_HYDRO_SV_CFG_STRIDE * 4u) ||
        !check_range(dev, b_yo, y_out.off, nb) ||
        !check_range(dev, b_qo, q_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (b_s0 != nil && !check_range(dev, b_s0, s0_in.off, nb)) return BM_ERR_ARG;
    if (b_mn != nil && !check_range(dev, b_mn, manning_in.off, nb)) return BM_ERR_ARG;
    if (b_bw != nil && !check_range(dev, b_bw, b_width_in.off, nb)) return BM_ERR_ARG;
    if (b_qu != nil && !check_range(dev, b_qu, q_up_series_in.off, nr * nt * 4u)) return BM_ERR_ARG;
    if (b_st != nil && !check_range(dev, b_st, reach_stats_out.off, nr * BM_HYDRO_SV_STATS_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, HYD_SUM_BYTES)) return BM_ERR_ARG;

    hyd_mtl_range ins[7] = {
        {b_yi, y_in.off, nb},
        {b_qi, q_in.off, nb},
        {b_cf, reach_cfg_in.off, nr * BM_HYDRO_SV_CFG_STRIDE * 4u},
        {b_s0, s0_in.off, b_s0 ? nb : 0u},
        {b_mn, manning_in.off, b_mn ? nb : 0u},
        {b_bw, b_width_in.off, b_bw ? nb : 0u},
        {b_qu, q_up_series_in.off, b_qu ? nr * nt * 4u : 0u},
    };
    hyd_mtl_range outs[4] = {
        {b_yo, y_out.off, nb},
        {b_qo, q_out.off, nb},
        {b_st, reach_stats_out.off, b_st ? nr * BM_HYDRO_SV_STATS_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? HYD_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 7u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_yi) || is_private_buf(b_qi) || is_private_buf(b_cf) ||
            is_private_buf(b_s0) || is_private_buf(b_mn) || is_private_buf(b_bw) ||
            is_private_buf(b_qu) || is_private_buf(b_yo) || is_private_buf(b_qo) ||
            is_private_buf(b_st) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status sv_encode_core(
    bm_gpu_hydro *ctx, id<MTLCommandBuffer> cb, BmHydScratchSlot *slot,
    bm_hydro_buf y_in, bm_hydro_buf q_in, bm_hydro_buf reach_cfg_in,
    bm_hydro_buf s0_in, bm_hydro_buf manning_in, bm_hydro_buf b_width_in,
    bm_hydro_buf q_up_series_in, bm_hydro_buf y_out, bm_hydro_buf q_out,
    bm_hydro_buf reach_stats_out, bm_hydro_buf summary,
    const bm_hydro_saint_venant_params *params, uint32_t r0, uint32_t r1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmHydPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_SV_TGSRAM], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SV_GEN_INIT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SV_GEN_STEP], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SV_GEN_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nr = r1 - r0, N = params->n_cells;
    const int use_sram = (N <= 1024u);
    const size_t met_sz = need_met ? (size_t)nr * 5u * 4u : 64u;
    const size_t gen_arr = use_sram ? 64u : (size_t)nr * N * 4u;
    size_t needs[6] = {
        met_sz,                                  // 0: met_part
        gen_arr,                                 // 1: a0
        gen_arr,                                 // 2: q0
        gen_arr,                                 // 3: a1
        gen_arr,                                 // 4: q1
        use_sram ? 64u : (size_t)nr * 3u * 4u,   // 5: r_vol
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 6u);
    if (sc_st != BM_OK) return sc_st;

    HydroSvP sp;
    memset(&sp, 0, sizeof sp);
    sp.r0 = r0;
    sp.r1 = r1;
    sp.n_cells = N;
    sp.n_steps = params->n_steps;
    sp.bc_mode = params->bc_mode;
    sp.mask = ((params->flags & BM_HYDRO_SV_FLAG_FIRST_ORDER) ? 1u : 0u) |
              ((params->flags & BM_HYDRO_SV_FLAG_RUSANOV) ? 2u : 0u) |
              (s0_in.buf ? 4u : 0u) | (manning_in.buf ? 8u : 0u) |
              (b_width_in.buf ? 16u : 0u) | (q_up_series_in.buf ? 32u : 0u) |
              (reach_stats_out.buf ? 64u : 0u) | (need_met ? 128u : 0u);
    sp.dx = params->dx;
    sp.dt = params->dt;
    sp.g = params->gravity == 0.0f ? 9.80665f : params->gravity;
    sp.y_dry = params->y_dry == 0.0f ? 1.0e-6f : params->y_dry;

    id<MTLBuffer> b_yi = (__bridge id<MTLBuffer>)y_in.buf;
    id<MTLBuffer> b_qi = (__bridge id<MTLBuffer>)q_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)reach_cfg_in.buf;
    id<MTLBuffer> b_s0 = s0_in.buf ? (__bridge id<MTLBuffer>)s0_in.buf : b_yi;
    size_t s0_o = s0_in.buf ? s0_in.off : y_in.off;
    id<MTLBuffer> b_mn = manning_in.buf ? (__bridge id<MTLBuffer>)manning_in.buf : b_yi;
    size_t mn_o = manning_in.buf ? manning_in.off : y_in.off;
    id<MTLBuffer> b_bw = b_width_in.buf ? (__bridge id<MTLBuffer>)b_width_in.buf : b_yi;
    size_t bw_o = b_width_in.buf ? b_width_in.off : y_in.off;
    id<MTLBuffer> b_qu = q_up_series_in.buf ? (__bridge id<MTLBuffer>)q_up_series_in.buf : b_yi;
    size_t qu_o = q_up_series_in.buf ? q_up_series_in.off : y_in.off;
    id<MTLBuffer> b_yo = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> b_qo = (__bridge id<MTLBuffer>)q_out.buf;
    id<MTLBuffer> b_rs = reach_stats_out.buf ? (__bridge id<MTLBuffer>)reach_stats_out.buf : b_yo;
    size_t rs_o = reach_stats_out.buf ? reach_stats_out.off : y_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(HydroStatHost) / 4u));

    if (use_sram) {
        uint32_t tg = ((N + 31u) & ~31u);
        if (tg > 256u) tg = 256u;
        if (tg < 32u) tg = 32u;
        [enc setComputePipelineState:cache->pso[PSO_SV_TGSRAM]];
        [enc setBuffer:b_yi offset:y_in.off atIndex:0];
        [enc setBuffer:b_qi offset:q_in.off atIndex:1];
        [enc setBuffer:b_cf offset:reach_cfg_in.off atIndex:2];
        [enc setBuffer:b_s0 offset:s0_o atIndex:3];
        [enc setBuffer:b_mn offset:mn_o atIndex:4];
        [enc setBuffer:b_bw offset:bw_o atIndex:5];
        [enc setBuffer:b_qu offset:qu_o atIndex:6];
        [enc setBuffer:b_yo offset:y_out.off atIndex:7];
        [enc setBuffer:b_qo offset:q_out.off atIndex:8];
        [enc setBuffer:b_rs offset:rs_o atIndex:9];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:10];
        [enc setBuffer:st_buf offset:0 atIndex:11];
        [enc setBytes:&sp length:sizeof sp atIndex:12];
        [enc setThreadgroupMemoryLength:(size_t)N * 6u * 4u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nr, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else {
        [enc setComputePipelineState:cache->pso[PSO_SV_GEN_INIT]];
        [enc setBuffer:b_yi offset:y_in.off atIndex:0];
        [enc setBuffer:b_qi offset:q_in.off atIndex:1];
        [enc setBuffer:b_cf offset:reach_cfg_in.off atIndex:2];
        [enc setBuffer:b_s0 offset:s0_o atIndex:3];
        [enc setBuffer:b_mn offset:mn_o atIndex:4];
        [enc setBuffer:b_bw offset:bw_o atIndex:5];
        [enc setBuffer:b_qu offset:qu_o atIndex:6];
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:7];
        [enc setBuffer:slot->bufs[2] offset:0 atIndex:8];
        [enc setBuffer:slot->bufs[5] offset:0 atIndex:9];
        [enc setBuffer:st_buf offset:0 atIndex:10];
        [enc setBytes:&sp length:sizeof sp atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(nr, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        id<MTLBuffer> ca = slot->bufs[1], cq = slot->bufs[2];
        id<MTLBuffer> na = slot->bufs[3], nq = slot->bufs[4];
        [enc setComputePipelineState:cache->pso[PSO_SV_GEN_STEP]];
        MTLSize sg = MTLSizeMake(div_up(N, 256u), nr, 1u);
        MTLSize stg = MTLSizeMake(256u, 1u, 1u);
        for (uint32_t step = 0u; step < params->n_steps; step++) {
            sp.step_cur = step;
            [enc setBuffer:ca offset:0 atIndex:0];
            [enc setBuffer:cq offset:0 atIndex:1];
            [enc setBuffer:b_cf offset:reach_cfg_in.off atIndex:2];
            [enc setBuffer:b_s0 offset:s0_o atIndex:3];
            [enc setBuffer:b_mn offset:mn_o atIndex:4];
            [enc setBuffer:b_bw offset:bw_o atIndex:5];
            [enc setBuffer:b_qu offset:qu_o atIndex:6];
            [enc setBuffer:na offset:0 atIndex:7];
            [enc setBuffer:nq offset:0 atIndex:8];
            [enc setBuffer:slot->bufs[5] offset:0 atIndex:9];
            [enc setBuffer:st_buf offset:0 atIndex:10];
            [enc setBytes:&sp length:sizeof sp atIndex:11];
            [enc dispatchThreadgroups:sg threadsPerThreadgroup:stg];
            id<MTLBuffer> t = ca; ca = na; na = t;
            t = cq; cq = nq; nq = t;
        }

        [enc setComputePipelineState:cache->pso[PSO_SV_GEN_FIN]];
        [enc setBuffer:ca offset:0 atIndex:0];
        [enc setBuffer:cq offset:0 atIndex:1];
        [enc setBuffer:b_cf offset:reach_cfg_in.off atIndex:2];
        [enc setBuffer:b_bw offset:bw_o atIndex:3];
        [enc setBuffer:slot->bufs[5] offset:0 atIndex:4];
        [enc setBuffer:b_yo offset:y_out.off atIndex:5];
        [enc setBuffer:b_qo offset:q_out.off atIndex:6];
        [enc setBuffer:b_rs offset:rs_o atIndex:7];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:8];
        [enc setBuffer:st_buf offset:0 atIndex:9];
        [enc setBytes:&sp length:sizeof sp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(nr, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (need_met) {
        uint32_t rmeta[4] = {nr, params->n_steps, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, nr, nr * N);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_hydro_saint_venant_f32_encode(
    bm_gpu_hydro *ctx, void *cb_ptr, bm_hydro_buf y_in, bm_hydro_buf q_in,
    bm_hydro_buf reach_cfg_in, bm_hydro_buf s0_in, bm_hydro_buf manning_in,
    bm_hydro_buf b_width_in, bm_hydro_buf q_up_series_in, bm_hydro_buf y_out,
    bm_hydro_buf q_out, bm_hydro_buf reach_stats_out, bm_hydro_buf summary,
    const bm_hydro_saint_venant_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_sv_bufs(
            ctx->dev, y_in, q_in, reach_cfg_in, s0_in, manning_in, b_width_in,
            q_up_series_in, y_out, q_out, reach_stats_out, summary, params,
            NULL);
        if (st != BM_OK) return st;
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = sv_encode_core(ctx, cb, slot, y_in, q_in, reach_cfg_in, s0_in,
                            manning_in, b_width_in, q_up_series_in, y_out,
                            q_out, reach_stats_out, summary, params, 0u,
                            params->n_reaches, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_hydro_saint_venant_f32(
    bm_gpu_hydro *ctx, bm_hydro_buf y_in, bm_hydro_buf q_in,
    bm_hydro_buf reach_cfg_in, bm_hydro_buf s0_in, bm_hydro_buf manning_in,
    bm_hydro_buf b_width_in, bm_hydro_buf q_up_series_in, bm_hydro_buf y_out,
    bm_hydro_buf q_out, bm_hydro_buf reach_stats_out,
    const bm_hydro_saint_venant_params *params, bm_hydro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_hydro_buf no_sum = {NULL, 0u};
        bm_status st = validate_sv_bufs(
            ctx->dev, y_in, q_in, reach_cfg_in, s0_in, manning_in, b_width_in,
            q_up_series_in, y_out, q_out, reach_stats_out, no_sum, params,
            &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_HYDRO_CPU || ctx->mode == BM_HYDRO_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nr = params->n_reaches, nc = params->n_cells;
        bm_hydro_mode eff = ctx->mode;
        if (eff == BM_HYDRO_AUTO) {
            if (any_priv) eff = BM_HYDRO_GPU;
            else if ((uint64_t)nr * nc * params->n_steps < 131072ull) eff = BM_HYDRO_CPU;
            else eff = BM_HYDRO_HETERO;
        }
        if (eff == BM_HYDRO_CPU) {
            return bm_cpu_hydro_saint_venant_f32(
                shared_f32_ro(y_in), shared_f32_ro(q_in),
                shared_f32_ro(reach_cfg_in), shared_f32_ro(s0_in),
                shared_f32_ro(manning_in), shared_f32_ro(b_width_in),
                shared_f32_ro(q_up_series_in), shared_f32_rw(y_out),
                shared_f32_rw(q_out), shared_f32_rw(reach_stats_out), params,
                info);
        }

        uint32_t split = nr;
        int probe = 0;
        uint64_t hkey = hyd_hetero_key(2u, nr, nc, params->n_steps ^ (params->flags << 16));
        if (eff == BM_HYDRO_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_hydro_saint_venant_f32(
                    shared_f32_ro(y_in), shared_f32_ro(q_in),
                    shared_f32_ro(reach_cfg_in), shared_f32_ro(s0_in),
                    shared_f32_ro(manning_in), shared_f32_ro(b_width_in),
                    shared_f32_ro(q_up_series_in), shared_f32_rw(y_out),
                    shared_f32_rw(q_out), shared_f32_rw(reach_stats_out),
                    params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nr, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                hyd_out_stride ostrs[3] = {
                    {y_out, (uint64_t)nc * 4u},
                    {q_out, (uint64_t)nc * 4u},
                    {reach_stats_out,
                     reach_stats_out.buf ? BM_HYDRO_SV_STATS_STRIDE * 4u : 0u},
                };
                uint32_t s = choose_aligned_split_multi(nr, frac, ostrs, 3u);
                if (s > 0u && s < nr) split = s;
            }
        }

        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = sv_encode_core(ctx, cb, slot, y_in, q_in, reach_cfg_in, s0_in,
                            manning_in, b_width_in, q_up_series_in, y_out,
                            q_out, reach_stats_out, no_sum, params, 0u, split,
                            info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < nr) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_hydro_cpu_saint_venant_range(
                shared_f32_ro(y_in), shared_f32_ro(q_in),
                shared_f32_ro(reach_cfg_in), shared_f32_ro(s0_in),
                shared_f32_ro(manning_in), shared_f32_ro(b_width_in),
                shared_f32_ro(q_up_series_in), shared_f32_rw(y_out),
                shared_f32_rw(q_out), shared_f32_rw(reach_stats_out), params,
                split, nr, info != NULL ? &c_tot : NULL,
                info != NULL ? &c_aux : NULL, info != NULL ? &c_sc : NULL,
                info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nr && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((HydroStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_HYDRO_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nr - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                HydroStatHost *hs = (HydroStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nr - split;
                info->iters_used = params->n_steps;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms =
                    merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, (size_t)nr * nc);
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 3: Batched 1D Vertical Richards Equation (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_richards_bufs(
    id<MTLDevice> dev, bm_hydro_buf psi_in, bm_hydro_buf soil_cfg_in,
    bm_hydro_buf root_sink_in, bm_hydro_buf psi_out, bm_hydro_buf theta_out,
    bm_hydro_buf col_balance_out, bm_hydro_buf summary,
    const bm_hydro_richards_params *params, int *any_priv_out)
{
    bm_status st = bm_hydro_richards_params_check(params);
    if (st != BM_OK) return st;
    const size_t nc = params->n_cols, nl = params->n_layers;
    const size_t nb = nc * nl * 4u;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)psi_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)soil_cfg_in.buf;
    id<MTLBuffer> b_rt = (__bridge id<MTLBuffer>)root_sink_in.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)psi_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)theta_out.buf;
    id<MTLBuffer> b_bl = (__bridge id<MTLBuffer>)col_balance_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_pi, psi_in.off, nb) ||
        !check_range(dev, b_cf, soil_cfg_in.off, nc * BM_HYDRO_RICHARDS_CFG_STRIDE * 4u) ||
        !check_range(dev, b_po, psi_out.off, nb) ||
        !check_range(dev, b_to, theta_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (b_rt != nil && !check_range(dev, b_rt, root_sink_in.off, nb)) return BM_ERR_ARG;
    if (b_bl != nil && !check_range(dev, b_bl, col_balance_out.off,
                                    nc * BM_HYDRO_RICHARDS_BAL_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, HYD_SUM_BYTES)) return BM_ERR_ARG;

    hyd_mtl_range ins[3] = {
        {b_pi, psi_in.off, nb},
        {b_cf, soil_cfg_in.off, nc * BM_HYDRO_RICHARDS_CFG_STRIDE * 4u},
        {b_rt, root_sink_in.off, b_rt ? nb : 0u},
    };
    hyd_mtl_range outs[4] = {
        {b_po, psi_out.off, nb},
        {b_to, theta_out.off, nb},
        {b_bl, col_balance_out.off, b_bl ? nc * BM_HYDRO_RICHARDS_BAL_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? HYD_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_pi) || is_private_buf(b_cf) || is_private_buf(b_rt) ||
            is_private_buf(b_po) || is_private_buf(b_to) || is_private_buf(b_bl) ||
            is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status richards_encode_core(
    bm_gpu_hydro *ctx, id<MTLCommandBuffer> cb, BmHydScratchSlot *slot,
    bm_hydro_buf psi_in, bm_hydro_buf soil_cfg_in, bm_hydro_buf root_sink_in,
    bm_hydro_buf psi_out, bm_hydro_buf theta_out, bm_hydro_buf col_balance_out,
    bm_hydro_buf summary, const bm_hydro_richards_params *params, uint32_t c0,
    uint32_t c1, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmHydPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_RICH_SG32], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_RICH_GEN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nc = c1 - c0, N = params->n_layers;
    const int use_sg32 = (N <= 256u);
    size_t needs[2] = {
        need_met ? (size_t)nc * 5u * 4u : 64u,
        use_sg32 ? 64u : (size_t)nc * 8u * (size_t)N * 4u,
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (sc_st != BM_OK) return sc_st;

    HydroRichP rp;
    memset(&rp, 0, sizeof rp);
    rp.c0 = c0;
    rp.c1 = c1;
    rp.n_layers = N;
    rp.n_steps = params->n_steps;
    rp.max_picard = params->max_picard == 0u ? 8u : params->max_picard;
    rp.top_bc = params->top_bc;
    rp.bot_bc = params->bot_bc;
    rp.mask = ((params->flags & BM_HYDRO_RICHARDS_FLAG_GEOM_MEAN) ? 1u : 0u) |
              ((params->flags & BM_HYDRO_RICHARDS_FLAG_FIXED_PICARD) ? 2u : 0u) |
              (root_sink_in.buf ? 4u : 0u) | (col_balance_out.buf ? 8u : 0u) |
              (need_met ? 16u : 0u);
    rp.dz = params->dz;
    rp.dt = params->dt;
    rp.tol = params->tol == 0.0f ? 1.0e-5f : params->tol;
    rp.storage_ss = params->storage_ss;

    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)psi_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)soil_cfg_in.buf;
    id<MTLBuffer> b_rt = root_sink_in.buf ? (__bridge id<MTLBuffer>)root_sink_in.buf : b_pi;
    size_t rt_o = root_sink_in.buf ? root_sink_in.off : psi_in.off;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)psi_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)theta_out.buf;
    id<MTLBuffer> b_bl = col_balance_out.buf ? (__bridge id<MTLBuffer>)col_balance_out.buf : b_po;
    size_t bl_o = col_balance_out.buf ? col_balance_out.off : psi_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(HydroStatHost) / 4u));

    if (use_sg32) {
        uint32_t n_sg = (N <= 128u) ? 4u : 2u;
        size_t smem_bytes = (size_t)n_sg * 6u * (size_t)N * 4u;
        [enc setComputePipelineState:cache->pso[PSO_RICH_SG32]];
        [enc setBuffer:b_pi offset:psi_in.off atIndex:0];
        [enc setBuffer:b_cf offset:soil_cfg_in.off atIndex:1];
        [enc setBuffer:b_rt offset:rt_o atIndex:2];
        [enc setBuffer:b_po offset:psi_out.off atIndex:3];
        [enc setBuffer:b_to offset:theta_out.off atIndex:4];
        [enc setBuffer:b_bl offset:bl_o atIndex:5];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:6];
        [enc setBuffer:st_buf offset:0 atIndex:7];
        [enc setBytes:&rp length:sizeof rp atIndex:8];
        [enc setThreadgroupMemoryLength:smem_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nc, n_sg), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(n_sg * 32u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:cache->pso[PSO_RICH_GEN]];
        [enc setBuffer:b_pi offset:psi_in.off atIndex:0];
        [enc setBuffer:b_cf offset:soil_cfg_in.off atIndex:1];
        [enc setBuffer:b_rt offset:rt_o atIndex:2];
        [enc setBuffer:b_po offset:psi_out.off atIndex:3];
        [enc setBuffer:b_to offset:theta_out.off atIndex:4];
        [enc setBuffer:b_bl offset:bl_o atIndex:5];
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:6];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:7];
        [enc setBuffer:st_buf offset:0 atIndex:8];
        [enc setBytes:&rp length:sizeof rp atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(nc, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    if (need_met) {
        uint32_t rmeta[4] = {nc, 0u, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, nc, nc * N);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_hydro_richards_f32_encode(
    bm_gpu_hydro *ctx, void *cb_ptr, bm_hydro_buf psi_in,
    bm_hydro_buf soil_cfg_in, bm_hydro_buf root_sink_in, bm_hydro_buf psi_out,
    bm_hydro_buf theta_out, bm_hydro_buf col_balance_out, bm_hydro_buf summary,
    const bm_hydro_richards_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_richards_bufs(
            ctx->dev, psi_in, soil_cfg_in, root_sink_in, psi_out, theta_out,
            col_balance_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = richards_encode_core(ctx, cb, slot, psi_in, soil_cfg_in,
                                  root_sink_in, psi_out, theta_out,
                                  col_balance_out, summary, params, 0u,
                                  params->n_cols, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_hydro_richards_f32(bm_gpu_hydro *ctx, bm_hydro_buf psi_in,
                                    bm_hydro_buf soil_cfg_in,
                                    bm_hydro_buf root_sink_in,
                                    bm_hydro_buf psi_out,
                                    bm_hydro_buf theta_out,
                                    bm_hydro_buf col_balance_out,
                                    const bm_hydro_richards_params *params,
                                    bm_hydro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_hydro_buf no_sum = {NULL, 0u};
        bm_status st = validate_richards_bufs(
            ctx->dev, psi_in, soil_cfg_in, root_sink_in, psi_out, theta_out,
            col_balance_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_HYDRO_CPU || ctx->mode == BM_HYDRO_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nc = params->n_cols, nl = params->n_layers;
        bm_hydro_mode eff = ctx->mode;
        if (eff == BM_HYDRO_AUTO) {
            if (any_priv) eff = BM_HYDRO_GPU;
            else if ((uint64_t)nc * nl * params->n_steps < 65536ull) eff = BM_HYDRO_CPU;
            else eff = BM_HYDRO_HETERO;
        }
        if (eff == BM_HYDRO_CPU) {
            return bm_cpu_hydro_richards_f32(
                shared_f32_ro(psi_in), shared_f32_ro(soil_cfg_in),
                shared_f32_ro(root_sink_in), shared_f32_rw(psi_out),
                shared_f32_rw(theta_out), shared_f32_rw(col_balance_out),
                params, info);
        }

        uint32_t split = nc;
        int probe = 0;
        uint64_t hkey = hyd_hetero_key(3u, nc, nl, params->n_steps ^ (params->flags << 16));
        if (eff == BM_HYDRO_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_hydro_richards_f32(
                    shared_f32_ro(psi_in), shared_f32_ro(soil_cfg_in),
                    shared_f32_ro(root_sink_in), shared_f32_rw(psi_out),
                    shared_f32_rw(theta_out), shared_f32_rw(col_balance_out),
                    params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nc, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                hyd_out_stride ostrs[3] = {
                    {psi_out, (uint64_t)nl * 4u},
                    {theta_out, (uint64_t)nl * 4u},
                    {col_balance_out,
                     col_balance_out.buf ? BM_HYDRO_RICHARDS_BAL_STRIDE * 4u : 0u},
                };
                uint32_t s = choose_aligned_split_multi(nc, frac, ostrs, 3u);
                if (s > 0u && s < nc) split = s;
            }
        }

        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = richards_encode_core(ctx, cb, slot, psi_in, soil_cfg_in,
                                  root_sink_in, psi_out, theta_out,
                                  col_balance_out, no_sum, params, 0u, split,
                                  info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;
        uint64_t c_ns = 0ull;
        if (split < nc) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_hydro_cpu_richards_range(
                shared_f32_ro(psi_in), shared_f32_ro(soil_cfg_in),
                shared_f32_ro(root_sink_in), shared_f32_rw(psi_out),
                shared_f32_rw(theta_out), shared_f32_rw(col_balance_out),
                params, split, nc, info != NULL ? &c_tot : NULL,
                info != NULL ? &c_aux : NULL, info != NULL ? &c_sc : NULL,
                info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL,
                info != NULL ? &c_it : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nc && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((HydroStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_HYDRO_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nc - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                HydroStatHost *hs = (HydroStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nc - split;
                info->iters_used = hs->max_iters > c_it ? hs->max_iters : c_it;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms =
                    merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, (size_t)nc * nl);
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 4: 2D Unconfined/Confined Aquifer Seepage Solver (GPU / AUTO / CPU)
// ===========================================================================

static bm_status validate_aquifer_bufs(
    id<MTLDevice> dev, bm_hydro_buf h_init_in, bm_hydro_buf trans_k_in,
    bm_hydro_buf zb_in, bm_hydro_buf source_w_in, bm_hydro_buf bc_mask_in,
    bm_hydro_buf riv_cond_in, bm_hydro_buf riv_stage_in, bm_hydro_buf h_out,
    bm_hydro_buf qx_out, bm_hydro_buf qy_out, bm_hydro_buf aq_summary_out,
    bm_hydro_buf summary, const bm_hydro_aquifer_params *params,
    int *any_priv_out)
{
    bm_status st = bm_hydro_aquifer_params_check(params);
    if (st != BM_OK) return st;
    if (riv_cond_in.buf != NULL && riv_stage_in.buf == NULL) return BM_ERR_ARG;
    const size_t nb = (size_t)params->nx * params->ny * 4u;
    id<MTLBuffer> b_hi = (__bridge id<MTLBuffer>)h_init_in.buf;
    id<MTLBuffer> b_tk = (__bridge id<MTLBuffer>)trans_k_in.buf;
    id<MTLBuffer> b_zb = (__bridge id<MTLBuffer>)zb_in.buf;
    id<MTLBuffer> b_sw = (__bridge id<MTLBuffer>)source_w_in.buf;
    id<MTLBuffer> b_bc = (__bridge id<MTLBuffer>)bc_mask_in.buf;
    id<MTLBuffer> b_rc = (__bridge id<MTLBuffer>)riv_cond_in.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)riv_stage_in.buf;
    id<MTLBuffer> b_ho = (__bridge id<MTLBuffer>)h_out.buf;
    id<MTLBuffer> b_qx = (__bridge id<MTLBuffer>)qx_out.buf;
    id<MTLBuffer> b_qy = (__bridge id<MTLBuffer>)qy_out.buf;
    id<MTLBuffer> b_as = (__bridge id<MTLBuffer>)aq_summary_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_hi, h_init_in.off, nb) ||
        !check_range(dev, b_tk, trans_k_in.off, nb) ||
        !check_range(dev, b_ho, h_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (b_zb != nil && !check_range(dev, b_zb, zb_in.off, nb)) return BM_ERR_ARG;
    if (b_sw != nil && !check_range(dev, b_sw, source_w_in.off, nb)) return BM_ERR_ARG;
    if (b_bc != nil && !check_range(dev, b_bc, bc_mask_in.off, nb)) return BM_ERR_ARG;
    if (b_rc != nil && !check_range(dev, b_rc, riv_cond_in.off, nb)) return BM_ERR_ARG;
    if (b_rs != nil && !check_range(dev, b_rs, riv_stage_in.off, nb)) return BM_ERR_ARG;
    if (b_qx != nil && !check_range(dev, b_qx, qx_out.off, nb)) return BM_ERR_ARG;
    if (b_qy != nil && !check_range(dev, b_qy, qy_out.off, nb)) return BM_ERR_ARG;
    if (b_as != nil && !check_range(dev, b_as, aq_summary_out.off,
                                    BM_HYDRO_AQUIFER_SUM_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, HYD_SUM_BYTES)) return BM_ERR_ARG;

    hyd_mtl_range ins[7] = {
        {b_hi, h_init_in.off, nb},
        {b_tk, trans_k_in.off, nb},
        {b_zb, zb_in.off, b_zb ? nb : 0u},
        {b_sw, source_w_in.off, b_sw ? nb : 0u},
        {b_bc, bc_mask_in.off, b_bc ? nb : 0u},
        {b_rc, riv_cond_in.off, b_rc ? nb : 0u},
        {b_rs, riv_stage_in.off, b_rs ? nb : 0u},
    };
    hyd_mtl_range outs[5] = {
        {b_ho, h_out.off, nb},
        {b_qx, qx_out.off, b_qx ? nb : 0u},
        {b_qy, qy_out.off, b_qy ? nb : 0u},
        {b_as, aq_summary_out.off, b_as ? BM_HYDRO_AQUIFER_SUM_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? HYD_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 7u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_hi) || is_private_buf(b_tk) || is_private_buf(b_zb) ||
            is_private_buf(b_sw) || is_private_buf(b_bc) || is_private_buf(b_rc) ||
            is_private_buf(b_rs) || is_private_buf(b_ho) || is_private_buf(b_qx) ||
            is_private_buf(b_qy) || is_private_buf(b_as) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status aquifer_encode_core(
    bm_gpu_hydro *ctx, id<MTLCommandBuffer> cb, BmHydScratchSlot *slot,
    bm_hydro_buf h_init_in, bm_hydro_buf trans_k_in, bm_hydro_buf zb_in,
    bm_hydro_buf source_w_in, bm_hydro_buf bc_mask_in, bm_hydro_buf riv_cond_in,
    bm_hydro_buf riv_stage_in, bm_hydro_buf h_out, bm_hydro_buf qx_out,
    bm_hydro_buf qy_out, bm_hydro_buf aq_summary_out, bm_hydro_buf summary,
    const bm_hydro_aquifer_params *params, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmHydPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_AQ_PCG_INIT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_AQ_PCG_INIT_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_AQ_SPMV_DOT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_AQ_ALPHA_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_AQ_UPD_DOT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_AQ_BETA_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_AQ_POST_PART], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_AQ_POST_FIN], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nx = params->nx, ny = params->ny, n = nx * ny;
    const size_t nb = (size_t)n * 4u;
    const int unc = (params->flags & BM_HYDRO_AQUIFER_FLAG_UNCONFINED) != 0u;
    const int steady = (params->flags & BM_HYDRO_AQUIFER_FLAG_STEADY) != 0u ||
                       params->storage_s == 0.0f || params->dt == 0.0f;
    const int use_sor = (params->flags & BM_HYDRO_AQUIFER_FLAG_RB_SOR) != 0u;
    const int fixed_it =
        (params->flags & BM_HYDRO_AQUIFER_FLAG_FIXED_ITERS) != 0u;
    const uint32_t n_steps = steady ? 1u : params->n_steps;
    const uint32_t max_it = params->n_iters == 0u ? 128u : params->n_iters;
    const uint32_t n_pic =
        unc ? (params->n_picard == 0u ? 8u : params->n_picard) : 1u;
    const uint32_t n_blks_1d = red_blocks(n);
    const uint32_t n_blks_2d = div_up(nx, 32u) * div_up(ny, 16u);
    const size_t red_sz = (size_t)n_blks_1d * 10u * 4u > (size_t)n_blks_2d * 4u
                              ? (size_t)n_blks_1d * 10u * 4u
                              : (size_t)n_blks_2d * 4u;

    size_t needs[12] = {
        64u,                      // 0: AqPcgSt
        red_sz,                   // 1: red_part / dot_part
        nb,                       // 2: tx
        nb,                       // 3: ty
        nb,                       // 4: diag
        nb,                       // 5: inv_d
        nb,                       // 6: rhs
        nb,                       // 7: h_prev
        use_sor ? 64u : nb,       // 8: r_v
        use_sor ? 64u : nb,       // 9: z_v
        use_sor ? 64u : nb,       // 10: p_v
        use_sor ? 64u : nb,       // 11: ap_v
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 12u);
    if (sc_st != BM_OK) return sc_st;

    HydroAqP ap;
    memset(&ap, 0, sizeof ap);
    ap.nx = nx;
    ap.ny = ny;
    ap.n_iters = max_it;
    ap.mask = (unc ? 1u : 0u) | (steady ? 2u : 0u) | (fixed_it ? 4u : 0u) |
              (zb_in.buf ? 8u : 0u) | (source_w_in.buf ? 16u : 0u) |
              (bc_mask_in.buf ? 32u : 0u) | (riv_cond_in.buf ? 64u : 0u) |
              (qx_out.buf ? 128u : 0u) | (qy_out.buf ? 256u : 0u) |
              (aq_summary_out.buf ? 512u : 0u) |
              ((need_met || summary.buf != NULL) ? 1024u : 0u);
    ap.dx = params->dx;
    ap.dy = params->dy;
    ap.idx2 = (1.0f / params->dx) / params->dx;
    ap.idy2 = (1.0f / params->dy) / params->dy;
    ap.s_dt = steady ? 0.0f : (params->storage_s / params->dt);
    ap.h_min_sat = params->h_min_sat == 0.0f ? 1.0e-3f : params->h_min_sat;
    ap.omega = params->omega_sor == 0.0f ? 1.65f : params->omega_sor;
    ap.tol = params->tol == 0.0f ? 1.0e-6f : params->tol;

    id<MTLBuffer> b_hi = (__bridge id<MTLBuffer>)h_init_in.buf;
    id<MTLBuffer> b_tk = (__bridge id<MTLBuffer>)trans_k_in.buf;
    id<MTLBuffer> b_zb = zb_in.buf ? (__bridge id<MTLBuffer>)zb_in.buf : b_hi;
    size_t zb_o = zb_in.buf ? zb_in.off : h_init_in.off;
    id<MTLBuffer> b_sw = source_w_in.buf ? (__bridge id<MTLBuffer>)source_w_in.buf : b_hi;
    size_t sw_o = source_w_in.buf ? source_w_in.off : h_init_in.off;
    id<MTLBuffer> b_bc = bc_mask_in.buf ? (__bridge id<MTLBuffer>)bc_mask_in.buf : b_hi;
    size_t bc_o = bc_mask_in.buf ? bc_mask_in.off : h_init_in.off;
    id<MTLBuffer> b_rc = riv_cond_in.buf ? (__bridge id<MTLBuffer>)riv_cond_in.buf : b_hi;
    size_t rc_o = riv_cond_in.buf ? riv_cond_in.off : h_init_in.off;
    id<MTLBuffer> b_rs = riv_stage_in.buf ? (__bridge id<MTLBuffer>)riv_stage_in.buf : b_hi;
    size_t rs_o = riv_stage_in.buf ? riv_stage_in.off : h_init_in.off;
    id<MTLBuffer> b_ho = (__bridge id<MTLBuffer>)h_out.buf;
    id<MTLBuffer> b_qx = qx_out.buf ? (__bridge id<MTLBuffer>)qx_out.buf : b_ho;
    size_t qx_o = qx_out.buf ? qx_out.off : h_out.off;
    id<MTLBuffer> b_qy = qy_out.buf ? (__bridge id<MTLBuffer>)qy_out.buf : b_ho;
    size_t qy_o = qy_out.buf ? qy_out.off : h_out.off;
    id<MTLBuffer> b_as = aq_summary_out.buf ? (__bridge id<MTLBuffer>)aq_summary_out.buf : slot->bufs[0];
    size_t as_o = aq_summary_out.buf ? aq_summary_out.off : 0u;
    id<MTLBuffer> st_buf = slot->st_buf;
    id<MTLBuffer> pst_b = slot->bufs[0], red_b = slot->bufs[1];
    id<MTLBuffer> tx_b = slot->bufs[2], ty_b = slot->bufs[3];
    id<MTLBuffer> diag_b = slot->bufs[4], invd_b = slot->bufs[5];
    id<MTLBuffer> rhs_b = slot->bufs[6], hprv_b = slot->bufs[7];
    id<MTLBuffer> rv_b = slot->bufs[8], zv_b = slot->bufs[9];
    id<MTLBuffer> pv_b = slot->bufs[10], apv_b = slot->bufs[11];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(HydroStatHost) / 4u));
    enc_zero_buf(enc, cache, pst_b, 0u, 16u);

    [enc setComputePipelineState:cache->pso[PSO_AQ_VAL_INIT]];
    [enc setBuffer:b_hi offset:h_init_in.off atIndex:0];
    [enc setBuffer:b_tk offset:trans_k_in.off atIndex:1];
    [enc setBuffer:b_zb offset:zb_o atIndex:2];
    [enc setBuffer:b_sw offset:sw_o atIndex:3];
    [enc setBuffer:b_bc offset:bc_o atIndex:4];
    [enc setBuffer:b_rc offset:rc_o atIndex:5];
    [enc setBuffer:b_rs offset:rs_o atIndex:6];
    [enc setBuffer:b_ho offset:h_out.off atIndex:7];
    [enc setBuffer:hprv_b offset:0 atIndex:8];
    [enc setBuffer:st_buf offset:0 atIndex:9];
    [enc setBytes:&ap length:sizeof ap atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    MTLSize g2 = MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), 1u);
    MTLSize t2 = MTLSizeMake(16u, 16u, 1u);
    MTLSize g_spmv = MTLSizeMake(div_up(nx, 32u), div_up(ny, 16u), 1u);
    MTLSize t_spmv = MTLSizeMake(32u, 8u, 1u);
    MTLSize g_sor = MTLSizeMake(div_up((nx + 1u) / 2u, 16u), div_up(ny, 16u), 1u);

    for (uint32_t step = 0u; step < n_steps; step++) {
        if (step > 0u) {
            [enc setComputePipelineState:cache->pso[PSO_AQ_COPY_H]];
            [enc setBuffer:b_ho offset:h_out.off atIndex:0];
            [enc setBuffer:hprv_b offset:0 atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof n atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(n, 256u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        for (uint32_t pic = 0u; pic < n_pic; pic++) {
            if (step == 0u || unc) {
                [enc setComputePipelineState:cache->pso[PSO_AQ_BUILD_T]];
                [enc setBuffer:b_tk offset:trans_k_in.off atIndex:0];
                [enc setBuffer:b_ho offset:h_out.off atIndex:1];
                [enc setBuffer:b_zb offset:zb_o atIndex:2];
                [enc setBuffer:tx_b offset:0 atIndex:3];
                [enc setBuffer:ty_b offset:0 atIndex:4];
                [enc setBuffer:st_buf offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof ap atIndex:6];
                [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];
            }
            [enc setComputePipelineState:cache->pso[PSO_AQ_BUILD_DR]];
            [enc setBuffer:tx_b offset:0 atIndex:0];
            [enc setBuffer:ty_b offset:0 atIndex:1];
            [enc setBuffer:b_hi offset:h_init_in.off atIndex:2];
            [enc setBuffer:hprv_b offset:0 atIndex:3];
            [enc setBuffer:b_sw offset:sw_o atIndex:4];
            [enc setBuffer:b_bc offset:bc_o atIndex:5];
            [enc setBuffer:b_rc offset:rc_o atIndex:6];
            [enc setBuffer:b_rs offset:rs_o atIndex:7];
            [enc setBuffer:diag_b offset:0 atIndex:8];
            [enc setBuffer:invd_b offset:0 atIndex:9];
            [enc setBuffer:rhs_b offset:0 atIndex:10];
            [enc setBuffer:st_buf offset:0 atIndex:11];
            [enc setBytes:&ap length:sizeof ap atIndex:12];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];

            if (use_sor) {
                [enc setComputePipelineState:cache->pso[PSO_AQ_RBSOR]];
                for (uint32_t it = 0u; it < max_it; it++) {
                    for (uint32_t col = 0u; col < 2u; col++) {
                        ap.color = col;
                        [enc setBuffer:tx_b offset:0 atIndex:0];
                        [enc setBuffer:ty_b offset:0 atIndex:1];
                        [enc setBuffer:invd_b offset:0 atIndex:2];
                        [enc setBuffer:rhs_b offset:0 atIndex:3];
                        [enc setBuffer:b_bc offset:bc_o atIndex:4];
                        [enc setBuffer:b_hi offset:h_init_in.off atIndex:5];
                        [enc setBuffer:b_ho offset:h_out.off atIndex:6];
                        [enc setBuffer:st_buf offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof ap atIndex:8];
                        [enc dispatchThreadgroups:g_sor threadsPerThreadgroup:t2];
                    }
                }
            } else {
                [enc setComputePipelineState:cache->pso[PSO_AQ_PCG_INIT]];
                [enc setBuffer:tx_b offset:0 atIndex:0];
                [enc setBuffer:ty_b offset:0 atIndex:1];
                [enc setBuffer:diag_b offset:0 atIndex:2];
                [enc setBuffer:invd_b offset:0 atIndex:3];
                [enc setBuffer:rhs_b offset:0 atIndex:4];
                [enc setBuffer:b_bc offset:bc_o atIndex:5];
                [enc setBuffer:b_hi offset:h_init_in.off atIndex:6];
                [enc setBuffer:b_ho offset:h_out.off atIndex:7];
                [enc setBuffer:rv_b offset:0 atIndex:8];
                [enc setBuffer:zv_b offset:0 atIndex:9];
                [enc setBuffer:pv_b offset:0 atIndex:10];
                [enc setBuffer:red_b offset:0 atIndex:11];
                [enc setBuffer:st_buf offset:0 atIndex:12];
                [enc setBytes:&ap length:sizeof ap atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(n_blks_1d, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                [enc setComputePipelineState:cache->pso[PSO_AQ_PCG_INIT_FIN]];
                [enc setBuffer:red_b offset:0 atIndex:0];
                [enc setBuffer:pst_b offset:0 atIndex:1];
                [enc setBuffer:st_buf offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof ap atIndex:3];
                [enc setBytes:&n_blks_1d length:sizeof n_blks_1d atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

                uint32_t bmeta[2] = {n_blks_1d, fixed_it ? 1u : 0u};
                for (uint32_t it = 0u; it < max_it; it++) {
                    [enc setComputePipelineState:cache->pso[PSO_AQ_SPMV_DOT]];
                    [enc setBuffer:pv_b offset:0 atIndex:0];
                    [enc setBuffer:tx_b offset:0 atIndex:1];
                    [enc setBuffer:ty_b offset:0 atIndex:2];
                    [enc setBuffer:diag_b offset:0 atIndex:3];
                    [enc setBuffer:b_bc offset:bc_o atIndex:4];
                    [enc setBuffer:apv_b offset:0 atIndex:5];
                    [enc setBuffer:red_b offset:0 atIndex:6];
                    [enc setBuffer:pst_b offset:0 atIndex:7];
                    [enc setBuffer:st_buf offset:0 atIndex:8];
                    [enc setBytes:&ap length:sizeof ap atIndex:9];
                    [enc dispatchThreadgroups:g_spmv threadsPerThreadgroup:t_spmv];

                    [enc setComputePipelineState:cache->pso[PSO_AQ_ALPHA_FIN]];
                    [enc setBuffer:red_b offset:0 atIndex:0];
                    [enc setBuffer:pst_b offset:0 atIndex:1];
                    [enc setBuffer:st_buf offset:0 atIndex:2];
                    [enc setBytes:&n_blks_2d length:sizeof n_blks_2d atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                    [enc setComputePipelineState:cache->pso[PSO_AQ_UPD_DOT]];
                    [enc setBuffer:b_ho offset:h_out.off atIndex:0];
                    [enc setBuffer:pv_b offset:0 atIndex:1];
                    [enc setBuffer:rv_b offset:0 atIndex:2];
                    [enc setBuffer:apv_b offset:0 atIndex:3];
                    [enc setBuffer:invd_b offset:0 atIndex:4];
                    [enc setBuffer:zv_b offset:0 atIndex:5];
                    [enc setBuffer:red_b offset:0 atIndex:6];
                    [enc setBuffer:pst_b offset:0 atIndex:7];
                    [enc setBuffer:st_buf offset:0 atIndex:8];
                    [enc setBytes:&n length:sizeof n atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blks_1d, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                    [enc setComputePipelineState:cache->pso[PSO_AQ_BETA_FIN]];
                    [enc setBuffer:red_b offset:0 atIndex:0];
                    [enc setBuffer:pst_b offset:0 atIndex:1];
                    [enc setBuffer:st_buf offset:0 atIndex:2];
                    [enc setBytes:bmeta length:sizeof bmeta atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                    [enc setComputePipelineState:cache->pso[PSO_AQ_P_UPD]];
                    [enc setBuffer:zv_b offset:0 atIndex:0];
                    [enc setBuffer:pv_b offset:0 atIndex:1];
                    [enc setBuffer:pst_b offset:0 atIndex:2];
                    [enc setBuffer:st_buf offset:0 atIndex:3];
                    [enc setBytes:&n length:sizeof n atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, 256u), 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
            }
        }
    }

    if (unc) {
        [enc setComputePipelineState:cache->pso[PSO_AQ_BUILD_T]];
        [enc setBuffer:b_tk offset:trans_k_in.off atIndex:0];
        [enc setBuffer:b_ho offset:h_out.off atIndex:1];
        [enc setBuffer:b_zb offset:zb_o atIndex:2];
        [enc setBuffer:tx_b offset:0 atIndex:3];
        [enc setBuffer:ty_b offset:0 atIndex:4];
        [enc setBuffer:st_buf offset:0 atIndex:5];
        [enc setBytes:&ap length:sizeof ap atIndex:6];
        [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];

        [enc setComputePipelineState:cache->pso[PSO_AQ_BUILD_DR]];
        [enc setBuffer:tx_b offset:0 atIndex:0];
        [enc setBuffer:ty_b offset:0 atIndex:1];
        [enc setBuffer:b_hi offset:h_init_in.off atIndex:2];
        [enc setBuffer:hprv_b offset:0 atIndex:3];
        [enc setBuffer:b_sw offset:sw_o atIndex:4];
        [enc setBuffer:b_bc offset:bc_o atIndex:5];
        [enc setBuffer:b_rc offset:rc_o atIndex:6];
        [enc setBuffer:b_rs offset:rs_o atIndex:7];
        [enc setBuffer:diag_b offset:0 atIndex:8];
        [enc setBuffer:invd_b offset:0 atIndex:9];
        [enc setBuffer:rhs_b offset:0 atIndex:10];
        [enc setBuffer:st_buf offset:0 atIndex:11];
        [enc setBytes:&ap length:sizeof ap atIndex:12];
        [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];
    }

    [enc setComputePipelineState:cache->pso[PSO_AQ_POST_PART]];
    [enc setBuffer:b_ho offset:h_out.off atIndex:0];
    [enc setBuffer:tx_b offset:0 atIndex:1];
    [enc setBuffer:ty_b offset:0 atIndex:2];
    [enc setBuffer:diag_b offset:0 atIndex:3];
    [enc setBuffer:rhs_b offset:0 atIndex:4];
    [enc setBuffer:b_bc offset:bc_o atIndex:5];
    [enc setBuffer:b_sw offset:sw_o atIndex:6];
    [enc setBuffer:b_qx offset:qx_o atIndex:7];
    [enc setBuffer:b_qy offset:qy_o atIndex:8];
    [enc setBuffer:red_b offset:0 atIndex:9];
    [enc setBuffer:st_buf offset:0 atIndex:10];
    [enc setBytes:&ap length:sizeof ap atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks_1d, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if ((ap.mask & (512u | 1024u)) != 0u) {
        uint32_t pmeta[2] = {n_blks_1d, use_sor ? (n_steps * n_pic * max_it) : 0u};
        [enc setComputePipelineState:cache->pso[PSO_AQ_POST_FIN]];
        [enc setBuffer:red_b offset:0 atIndex:0];
        [enc setBuffer:pst_b offset:0 atIndex:1];
        [enc setBuffer:b_as offset:as_o atIndex:2];
        [enc setBuffer:st_buf offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof ap atIndex:4];
        [enc setBytes:pmeta length:sizeof pmeta atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, n, n);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_hydro_aquifer_f32_encode(
    bm_gpu_hydro *ctx, void *cb_ptr, bm_hydro_buf h_init_in,
    bm_hydro_buf trans_k_in, bm_hydro_buf zb_in, bm_hydro_buf source_w_in,
    bm_hydro_buf bc_mask_in, bm_hydro_buf riv_cond_in,
    bm_hydro_buf riv_stage_in, bm_hydro_buf h_out, bm_hydro_buf qx_out,
    bm_hydro_buf qy_out, bm_hydro_buf aq_summary_out, bm_hydro_buf summary,
    const bm_hydro_aquifer_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_aquifer_bufs(
            ctx->dev, h_init_in, trans_k_in, zb_in, source_w_in, bc_mask_in,
            riv_cond_in, riv_stage_in, h_out, qx_out, qy_out, aq_summary_out,
            summary, params, NULL);
        if (st != BM_OK) return st;
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = aquifer_encode_core(ctx, cb, slot, h_init_in, trans_k_in, zb_in,
                                 source_w_in, bc_mask_in, riv_cond_in,
                                 riv_stage_in, h_out, qx_out, qy_out,
                                 aq_summary_out, summary, params,
                                 summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_hydro_aquifer_f32(
    bm_gpu_hydro *ctx, bm_hydro_buf h_init_in, bm_hydro_buf trans_k_in,
    bm_hydro_buf zb_in, bm_hydro_buf source_w_in, bm_hydro_buf bc_mask_in,
    bm_hydro_buf riv_cond_in, bm_hydro_buf riv_stage_in, bm_hydro_buf h_out,
    bm_hydro_buf qx_out, bm_hydro_buf qy_out, bm_hydro_buf aq_summary_out,
    const bm_hydro_aquifer_params *params, bm_hydro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_hydro_buf no_sum = {NULL, 0u};
        bm_status st = validate_aquifer_bufs(
            ctx->dev, h_init_in, trans_k_in, zb_in, source_w_in, bc_mask_in,
            riv_cond_in, riv_stage_in, h_out, qx_out, qy_out, aq_summary_out,
            no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_HYDRO_CPU || ctx->mode == BM_HYDRO_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->nx * params->ny;
        bm_hydro_mode eff = ctx->mode;
        if (eff == BM_HYDRO_AUTO) {
            eff = (!any_priv && n < 2048u) ? BM_HYDRO_CPU : BM_HYDRO_GPU;
        } else if (eff == BM_HYDRO_HETERO) {
            eff = BM_HYDRO_GPU;
        }
        if (eff == BM_HYDRO_CPU) {
            return bm_cpu_hydro_aquifer_f32(
                shared_f32_ro(h_init_in), shared_f32_ro(trans_k_in),
                shared_f32_ro(zb_in), shared_f32_ro(source_w_in),
                shared_f32_ro(bc_mask_in), shared_f32_ro(riv_cond_in),
                shared_f32_ro(riv_stage_in), shared_f32_rw(h_out),
                shared_f32_rw(qx_out), shared_f32_rw(qy_out),
                shared_f32_rw(aq_summary_out), params, info);
        }
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = aquifer_encode_core(ctx, cb, slot, h_init_in, trans_k_in, zb_in,
                                 source_w_in, bc_mask_in, riv_cond_in,
                                 riv_stage_in, h_out, qx_out, qy_out,
                                 aq_summary_out, no_sum, params, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }
        uint64_t gns = 0ull;
        st = commit_and_wait(cb, slot, &gns);
        if (st == BM_OK && info != NULL) {
            HydroStatHost *hs = (HydroStatHost *)slot->st_buf.contents;
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iters_used = hs->max_iters;
            info->total_value = (double)hs->total_val;
            info->aux_value = (double)hs->aux_val;
            info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, 0.0, 0.0, n);
            info->output_peak = (double)hs->peak_val;
            info->gpu_ns = (double)gns;
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

// ===========================================================================
// PILLAR 5: Batched Watershed Runoff, Snowmelt & Muskingum-Cunge (HETERO)
// ===========================================================================

static bm_status validate_runoff_bufs(
    id<MTLDevice> dev, bm_hydro_buf precip_in, bm_hydro_buf temp_in,
    bm_hydro_buf basin_cfg_in, bm_hydro_buf q_out, bm_hydro_buf runoff_out,
    bm_hydro_buf swe_out, bm_hydro_buf basin_stats_out, bm_hydro_buf summary,
    const bm_hydro_runoff_params *params, int *any_priv_out)
{
    bm_status st = bm_hydro_runoff_params_check(params);
    if (st != BM_OK) return st;
    const size_t nb = params->n_basins, nt = params->n_steps;
    const size_t bytes = nb * nt * 4u;
    id<MTLBuffer> b_pr = (__bridge id<MTLBuffer>)precip_in.buf;
    id<MTLBuffer> b_tp = (__bridge id<MTLBuffer>)temp_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)basin_cfg_in.buf;
    id<MTLBuffer> b_qo = (__bridge id<MTLBuffer>)q_out.buf;
    id<MTLBuffer> b_ro = (__bridge id<MTLBuffer>)runoff_out.buf;
    id<MTLBuffer> b_sw = (__bridge id<MTLBuffer>)swe_out.buf;
    id<MTLBuffer> b_st = (__bridge id<MTLBuffer>)basin_stats_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_pr, precip_in.off, bytes) ||
        !check_range(dev, b_tp, temp_in.off, bytes) ||
        !check_range(dev, b_cf, basin_cfg_in.off, nb * BM_HYDRO_RUNOFF_CFG_STRIDE * 4u) ||
        !check_range(dev, b_qo, q_out.off, bytes)) {
        return BM_ERR_ARG;
    }
    if (b_ro != nil && !check_range(dev, b_ro, runoff_out.off, bytes)) return BM_ERR_ARG;
    if (b_sw != nil && !check_range(dev, b_sw, swe_out.off, bytes)) return BM_ERR_ARG;
    if (b_st != nil && !check_range(dev, b_st, basin_stats_out.off,
                                    nb * BM_HYDRO_RUNOFF_STATS_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, HYD_SUM_BYTES)) return BM_ERR_ARG;

    hyd_mtl_range ins[3] = {
        {b_pr, precip_in.off, bytes},
        {b_tp, temp_in.off, bytes},
        {b_cf, basin_cfg_in.off, nb * BM_HYDRO_RUNOFF_CFG_STRIDE * 4u},
    };
    hyd_mtl_range outs[5] = {
        {b_qo, q_out.off, bytes},
        {b_ro, runoff_out.off, b_ro ? bytes : 0u},
        {b_sw, swe_out.off, b_sw ? bytes : 0u},
        {b_st, basin_stats_out.off, b_st ? nb * BM_HYDRO_RUNOFF_STATS_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? HYD_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_pr) || is_private_buf(b_tp) || is_private_buf(b_cf) ||
            is_private_buf(b_qo) || is_private_buf(b_ro) || is_private_buf(b_sw) ||
            is_private_buf(b_st) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status runoff_encode_core(
    bm_gpu_hydro *ctx, id<MTLCommandBuffer> cb, BmHydScratchSlot *slot,
    bm_hydro_buf precip_in, bm_hydro_buf temp_in, bm_hydro_buf basin_cfg_in,
    bm_hydro_buf q_out, bm_hydro_buf runoff_out, bm_hydro_buf swe_out,
    bm_hydro_buf basin_stats_out, bm_hydro_buf summary,
    const bm_hydro_runoff_params *params, uint32_t b0, uint32_t b1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmHydPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_RUNOFF_TILED32], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nb = b1 - b0;
    const uint32_t n_sgs = div_up(nb, 32u);
    const uint32_t n_tgs = n_sgs;
    size_t needs[1] = {need_met ? (size_t)n_sgs * 5u * 4u : 64u};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (sc_st != BM_OK) return sc_st;

    id<MTLBuffer> b_pr = (__bridge id<MTLBuffer>)precip_in.buf;
    id<MTLBuffer> b_tp = (__bridge id<MTLBuffer>)temp_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)basin_cfg_in.buf;
    id<MTLBuffer> b_qo = (__bridge id<MTLBuffer>)q_out.buf;
    id<MTLBuffer> b_ro = runoff_out.buf ? (__bridge id<MTLBuffer>)runoff_out.buf : b_qo;
    size_t ro_o = runoff_out.buf ? runoff_out.off : q_out.off;
    id<MTLBuffer> b_sw = swe_out.buf ? (__bridge id<MTLBuffer>)swe_out.buf : b_qo;
    size_t sw_o = swe_out.buf ? swe_out.off : q_out.off;
    id<MTLBuffer> b_st = basin_stats_out.buf ? (__bridge id<MTLBuffer>)basin_stats_out.buf : b_qo;
    size_t st_o = basin_stats_out.buf ? basin_stats_out.off : q_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    int vec4_ok = ((params->n_steps & 3u) == 0u) &&
                  ((precip_in.off & 15u) == 0u) &&
                  ((temp_in.off & 15u) == 0u) &&
                  ((q_out.off & 15u) == 0u) &&
                  ((ro_o & 15u) == 0u) && ((sw_o & 15u) == 0u);
    HydroRunP rp;
    memset(&rp, 0, sizeof rp);
    rp.b0 = b0;
    rp.b1 = b1;
    rp.n_steps = params->n_steps;
    rp.mask = ((params->flags & BM_HYDRO_RUNOFF_FLAG_VAR_MC) ? 1u : 0u) |
              ((params->flags & BM_HYDRO_RUNOFF_FLAG_INST_RES) ? 2u : 0u) |
              (runoff_out.buf ? 4u : 0u) | (swe_out.buf ? 8u : 0u) |
              (basin_stats_out.buf ? 16u : 0u) | (need_met ? 32u : 0u) |
              (vec4_ok ? 64u : 0u);
    rp.dt_hr = params->dt_hr;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(HydroStatHost) / 4u));

    [enc setComputePipelineState:cache->pso[PSO_RUNOFF_TILED32]];
    [enc setBuffer:b_pr offset:precip_in.off atIndex:0];
    [enc setBuffer:b_tp offset:temp_in.off atIndex:1];
    [enc setBuffer:b_cf offset:basin_cfg_in.off atIndex:2];
    [enc setBuffer:b_qo offset:q_out.off atIndex:3];
    [enc setBuffer:b_ro offset:ro_o atIndex:4];
    [enc setBuffer:b_sw offset:sw_o atIndex:5];
    [enc setBuffer:b_st offset:st_o atIndex:6];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:7];
    [enc setBuffer:st_buf offset:0 atIndex:8];
    [enc setBytes:&rp length:sizeof rp atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (need_met) {
        uint32_t rmeta[4] = {n_sgs, params->n_steps, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, nb, nb * params->n_steps);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_hydro_runoff_f32_encode(
    bm_gpu_hydro *ctx, void *cb_ptr, bm_hydro_buf precip_in,
    bm_hydro_buf temp_in, bm_hydro_buf basin_cfg_in, bm_hydro_buf q_out,
    bm_hydro_buf runoff_out, bm_hydro_buf swe_out, bm_hydro_buf basin_stats_out,
    bm_hydro_buf summary, const bm_hydro_runoff_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_runoff_bufs(
            ctx->dev, precip_in, temp_in, basin_cfg_in, q_out, runoff_out,
            swe_out, basin_stats_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = runoff_encode_core(ctx, cb, slot, precip_in, temp_in, basin_cfg_in,
                                q_out, runoff_out, swe_out, basin_stats_out,
                                summary, params, 0u, params->n_basins,
                                summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_hydro_runoff_f32(bm_gpu_hydro *ctx, bm_hydro_buf precip_in,
                                  bm_hydro_buf temp_in,
                                  bm_hydro_buf basin_cfg_in, bm_hydro_buf q_out,
                                  bm_hydro_buf runoff_out, bm_hydro_buf swe_out,
                                  bm_hydro_buf basin_stats_out,
                                  const bm_hydro_runoff_params *params,
                                  bm_hydro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_hydro_buf no_sum = {NULL, 0u};
        bm_status st = validate_runoff_bufs(
            ctx->dev, precip_in, temp_in, basin_cfg_in, q_out, runoff_out,
            swe_out, basin_stats_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_HYDRO_CPU || ctx->mode == BM_HYDRO_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nb = params->n_basins, nt = params->n_steps;
        bm_hydro_mode eff = ctx->mode;
        if (eff == BM_HYDRO_AUTO) {
            if (any_priv) eff = BM_HYDRO_GPU;
            else if ((uint64_t)nb * nt < 65536ull) eff = BM_HYDRO_CPU;
            else eff = BM_HYDRO_HETERO;
        }
        if (eff == BM_HYDRO_CPU) {
            return bm_cpu_hydro_runoff_f32(
                shared_f32_ro(precip_in), shared_f32_ro(temp_in),
                shared_f32_ro(basin_cfg_in), shared_f32_rw(q_out),
                shared_f32_rw(runoff_out), shared_f32_rw(swe_out),
                shared_f32_rw(basin_stats_out), params, info);
        }

        uint32_t split = nb;
        int probe = 0;
        uint64_t hkey = hyd_hetero_key(5u, nb, nt,
                                       params->flags | (runoff_out.buf ? 4u : 0u) |
                                           (swe_out.buf ? 8u : 0u));
        if (eff == BM_HYDRO_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_hydro_runoff_f32(
                    shared_f32_ro(precip_in), shared_f32_ro(temp_in),
                    shared_f32_ro(basin_cfg_in), shared_f32_rw(q_out),
                    shared_f32_rw(runoff_out), shared_f32_rw(swe_out),
                    shared_f32_rw(basin_stats_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nb, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                hyd_out_stride ostrs[4] = {
                    {q_out, (uint64_t)nt * 4u},
                    {runoff_out, runoff_out.buf ? (uint64_t)nt * 4u : 0u},
                    {swe_out, swe_out.buf ? (uint64_t)nt * 4u : 0u},
                    {basin_stats_out,
                     basin_stats_out.buf ? BM_HYDRO_RUNOFF_STATS_STRIDE * 4u : 0u},
                };
                uint32_t s = choose_aligned_split_multi(nb, frac, ostrs, 4u);
                if (s > 0u && s < nb) split = s;
            }
        }

        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = runoff_encode_core(ctx, cb, slot, precip_in, temp_in, basin_cfg_in,
                                q_out, runoff_out, swe_out, basin_stats_out,
                                no_sum, params, 0u, split, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < nb) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_hydro_cpu_runoff_range(
                shared_f32_ro(precip_in), shared_f32_ro(temp_in),
                shared_f32_ro(basin_cfg_in), shared_f32_rw(q_out),
                shared_f32_rw(runoff_out), shared_f32_rw(swe_out),
                shared_f32_rw(basin_stats_out), params, split, nb,
                info != NULL ? &c_tot : NULL, info != NULL ? &c_aux : NULL,
                info != NULL ? &c_sc : NULL, info != NULL ? &c_ss : NULL,
                info != NULL ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nb && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((HydroStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_HYDRO_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nb - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                HydroStatHost *hs = (HydroStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nb - split;
                info->iters_used = nt;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms =
                    merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, (size_t)nb * nt);
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 6: 2D Solute Advection-Dispersion & Exner Sediment (GPU / AUTO / CPU)
// ===========================================================================

static bm_status validate_sediment_bufs(
    id<MTLDevice> dev, bm_hydro_buf h_in, bm_hydro_buf u_in, bm_hydro_buf v_in,
    bm_hydro_buf c_in, bm_hydro_buf zb_in, bm_hydro_buf c_out,
    bm_hydro_buf zb_out, bm_hydro_buf qbx_out, bm_hydro_buf qby_out,
    bm_hydro_buf sed_summary_out, bm_hydro_buf summary,
    const bm_hydro_sediment_params *params, int *any_priv_out)
{
    bm_status st = bm_hydro_sediment_params_check(params);
    if (st != BM_OK) return st;
    const size_t nb = (size_t)params->nx * params->ny * 4u;
    id<MTLBuffer> b_hi = (__bridge id<MTLBuffer>)h_in.buf;
    id<MTLBuffer> b_ui = (__bridge id<MTLBuffer>)u_in.buf;
    id<MTLBuffer> b_vi = (__bridge id<MTLBuffer>)v_in.buf;
    id<MTLBuffer> b_ci = (__bridge id<MTLBuffer>)c_in.buf;
    id<MTLBuffer> b_zi = (__bridge id<MTLBuffer>)zb_in.buf;
    id<MTLBuffer> b_co = (__bridge id<MTLBuffer>)c_out.buf;
    id<MTLBuffer> b_zo = (__bridge id<MTLBuffer>)zb_out.buf;
    id<MTLBuffer> b_qx = (__bridge id<MTLBuffer>)qbx_out.buf;
    id<MTLBuffer> b_qy = (__bridge id<MTLBuffer>)qby_out.buf;
    id<MTLBuffer> b_ss = (__bridge id<MTLBuffer>)sed_summary_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_hi, h_in.off, nb) ||
        !check_range(dev, b_ui, u_in.off, nb) ||
        !check_range(dev, b_vi, v_in.off, nb) ||
        !check_range(dev, b_ci, c_in.off, nb) ||
        !check_range(dev, b_zi, zb_in.off, nb) ||
        !check_range(dev, b_co, c_out.off, nb) ||
        !check_range(dev, b_zo, zb_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (b_qx != nil && !check_range(dev, b_qx, qbx_out.off, nb)) return BM_ERR_ARG;
    if (b_qy != nil && !check_range(dev, b_qy, qby_out.off, nb)) return BM_ERR_ARG;
    if (b_ss != nil && !check_range(dev, b_ss, sed_summary_out.off,
                                    BM_HYDRO_SED_SUM_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, HYD_SUM_BYTES)) return BM_ERR_ARG;

    hyd_mtl_range ins[5] = {
        {b_hi, h_in.off, nb}, {b_ui, u_in.off, nb}, {b_vi, v_in.off, nb},
        {b_ci, c_in.off, nb}, {b_zi, zb_in.off, nb},
    };
    hyd_mtl_range outs[6] = {
        {b_co, c_out.off, nb},
        {b_zo, zb_out.off, nb},
        {b_qx, qbx_out.off, b_qx ? nb : 0u},
        {b_qy, qby_out.off, b_qy ? nb : 0u},
        {b_ss, sed_summary_out.off, b_ss ? BM_HYDRO_SED_SUM_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? HYD_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_hi) || is_private_buf(b_ui) || is_private_buf(b_vi) ||
            is_private_buf(b_ci) || is_private_buf(b_zi) || is_private_buf(b_co) ||
            is_private_buf(b_zo) || is_private_buf(b_qx) || is_private_buf(b_qy) ||
            is_private_buf(b_ss) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status sediment_encode_core(
    bm_gpu_hydro *ctx, id<MTLCommandBuffer> cb, BmHydScratchSlot *slot,
    bm_hydro_buf h_in, bm_hydro_buf u_in, bm_hydro_buf v_in, bm_hydro_buf c_in,
    bm_hydro_buf zb_in, bm_hydro_buf c_out, bm_hydro_buf zb_out,
    bm_hydro_buf qbx_out, bm_hydro_buf qby_out, bm_hydro_buf sed_summary_out,
    bm_hydro_buf summary, const bm_hydro_sediment_params *params, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmHydPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_SED_VAL_PREP], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SED_INIT_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_SED_STAGE], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SED_UNPACK_RED], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SED_RED_FIN], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nx = params->nx, ny = params->ny, n = nx * ny;
    const uint32_t n_blks = red_blocks(n);
    const int first_order =
        (params->flags & BM_HYDRO_SED_FLAG_FIRST_ORDER) != 0u;
    size_t needs[7] = {
        (size_t)n * 16u,                         // 0: hyd0 (float4)
        (size_t)n * 16u,                         // 1: hyd1 (float4)
        (size_t)n * 8u,                          // 2: cz0 (float2)
        (size_t)n * 8u,                          // 3: cz1 (float2)
        first_order ? 64u : (size_t)n * 8u,      // 4: cz_mid (float2)
        (size_t)n_blks * 5u * 4u,                // 5: red_part
        64u,                                     // 6: init_out (float4)
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 7u);
    if (sc_st != BM_OK) return sc_st;

    const float g = params->gravity == 0.0f ? 9.80665f : params->gravity;
    const float rw = params->rho_w == 0.0f ? 1000.0f : params->rho_w;
    const float rs = params->rho_s == 0.0f ? 2650.0f : params->rho_s;
    const float d50 = params->d50 == 0.0f ? 1.0e-3f : params->d50;
    const float s_sub = (rs - rw) / rw;

    HydroSedP sp;
    memset(&sp, 0, sizeof sp);
    sp.nx = nx;
    sp.ny = ny;
    sp.n_steps = params->n_steps;
    sp.mask = ((params->flags & BM_HYDRO_SED_FLAG_PERIODIC) ? 1u : 0u) |
              (first_order ? 2u : 0u) |
              ((params->flags & BM_HYDRO_SED_FLAG_VAN_LEER) ? 4u : 0u) |
              (qbx_out.buf ? 8u : 0u) | (qby_out.buf ? 16u : 0u) |
              (sed_summary_out.buf ? 32u : 0u) |
              ((need_met || summary.buf != NULL) ? 64u : 0u);
    sp.dx = params->dx;
    sp.dy = params->dy;
    sp.dt = params->dt;
    sp.d_long = params->d_long;
    sp.d_trans = params->d_trans;
    sp.alpha_l = params->alpha_l;
    sp.alpha_t = params->alpha_t;
    sp.k_decay = params->k_decay;
    sp.decay_fac = params->k_decay > 0.0f ? expf(-params->k_decay * params->dt) : 1.0f;
    sp.om_por = 1.0f - params->porosity;
    sp.beta_slope = params->beta_slope;
    sp.h_dry = params->h_dry == 0.0f ? 1.0e-6f : params->h_dry;
    sp.n2 = params->manning_n * params->manning_n;
    sp.mpm_scale =
        params->mpm_coeff > 0.0f
            ? params->mpm_coeff * sqrtf((s_sub * g) * (d50 * d50 * d50))
            : 0.0f;
    sp.sh_den = s_sub * d50;
    sp.theta_crit = params->theta_crit;

    id<MTLBuffer> b_hi = (__bridge id<MTLBuffer>)h_in.buf;
    id<MTLBuffer> b_ui = (__bridge id<MTLBuffer>)u_in.buf;
    id<MTLBuffer> b_vi = (__bridge id<MTLBuffer>)v_in.buf;
    id<MTLBuffer> b_ci = (__bridge id<MTLBuffer>)c_in.buf;
    id<MTLBuffer> b_zi = (__bridge id<MTLBuffer>)zb_in.buf;
    id<MTLBuffer> b_co = (__bridge id<MTLBuffer>)c_out.buf;
    id<MTLBuffer> b_zo = (__bridge id<MTLBuffer>)zb_out.buf;
    id<MTLBuffer> b_qx = qbx_out.buf ? (__bridge id<MTLBuffer>)qbx_out.buf : b_co;
    size_t qx_o = qbx_out.buf ? qbx_out.off : c_out.off;
    id<MTLBuffer> b_qy = qby_out.buf ? (__bridge id<MTLBuffer>)qby_out.buf : b_co;
    size_t qy_o = qby_out.buf ? qby_out.off : c_out.off;
    id<MTLBuffer> b_ss = sed_summary_out.buf
                             ? (__bridge id<MTLBuffer>)sed_summary_out.buf
                             : slot->bufs[6];
    size_t ss_o = sed_summary_out.buf ? sed_summary_out.off : 0u;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(HydroStatHost) / 4u));

    [enc setComputePipelineState:cache->pso[PSO_SED_VAL_PREP]];
    [enc setBuffer:b_hi offset:h_in.off atIndex:0];
    [enc setBuffer:b_ui offset:u_in.off atIndex:1];
    [enc setBuffer:b_vi offset:v_in.off atIndex:2];
    [enc setBuffer:b_ci offset:c_in.off atIndex:3];
    [enc setBuffer:b_zi offset:zb_in.off atIndex:4];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:5];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:6];
    [enc setBuffer:slot->bufs[2] offset:0 atIndex:7];
    [enc setBuffer:b_qx offset:qx_o atIndex:8];
    [enc setBuffer:b_qy offset:qy_o atIndex:9];
    [enc setBuffer:slot->bufs[5] offset:0 atIndex:10];
    [enc setBuffer:st_buf offset:0 atIndex:11];
    [enc setBytes:&sp length:sizeof sp atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if ((sp.mask & (32u | 64u)) != 0u) {
        [enc setComputePipelineState:cache->pso[PSO_SED_INIT_FIN]];
        [enc setBuffer:slot->bufs[5] offset:0 atIndex:0];
        [enc setBuffer:slot->bufs[6] offset:0 atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:&n_blks length:sizeof n_blks atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    MTLSize g2 = MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), 1u);
    MTLSize t2 = MTLSizeMake(16u, 16u, 1u);
    id<MTLBuffer> cur = slot->bufs[2], nxt = slot->bufs[3], mid = slot->bufs[4];
    [enc setComputePipelineState:cache->pso[PSO_SED_STAGE]];
    for (uint32_t step = 0u; step < params->n_steps; step++) {
        if (first_order) {
            sp.stage_mode = 0u;
            [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
            [enc setBuffer:slot->bufs[1] offset:0 atIndex:1];
            [enc setBuffer:cur offset:0 atIndex:2];
            [enc setBuffer:cur offset:0 atIndex:3];
            [enc setBuffer:nxt offset:0 atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof sp atIndex:6];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];
        } else {
            sp.stage_mode = 1u;
            [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
            [enc setBuffer:slot->bufs[1] offset:0 atIndex:1];
            [enc setBuffer:cur offset:0 atIndex:2];
            [enc setBuffer:cur offset:0 atIndex:3];
            [enc setBuffer:mid offset:0 atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof sp atIndex:6];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];

            sp.stage_mode = 2u;
            [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
            [enc setBuffer:slot->bufs[1] offset:0 atIndex:1];
            [enc setBuffer:mid offset:0 atIndex:2];
            [enc setBuffer:cur offset:0 atIndex:3];
            [enc setBuffer:nxt offset:0 atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof sp atIndex:6];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];
        }
        id<MTLBuffer> tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    [enc setComputePipelineState:cache->pso[PSO_SED_UNPACK_RED]];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
    [enc setBuffer:cur offset:0 atIndex:1];
    [enc setBuffer:b_co offset:c_out.off atIndex:2];
    [enc setBuffer:b_zo offset:zb_out.off atIndex:3];
    [enc setBuffer:slot->bufs[5] offset:0 atIndex:4];
    [enc setBuffer:st_buf offset:0 atIndex:5];
    [enc setBytes:&sp length:sizeof sp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if ((sp.mask & (32u | 64u)) != 0u) {
        [enc setComputePipelineState:cache->pso[PSO_SED_RED_FIN]];
        [enc setBuffer:slot->bufs[5] offset:0 atIndex:0];
        [enc setBuffer:slot->bufs[6] offset:0 atIndex:1];
        [enc setBuffer:b_ss offset:ss_o atIndex:2];
        [enc setBuffer:st_buf offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc setBytes:&n_blks length:sizeof n_blks atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, n, n);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_hydro_sediment_f32_encode(
    bm_gpu_hydro *ctx, void *cb_ptr, bm_hydro_buf h_in, bm_hydro_buf u_in,
    bm_hydro_buf v_in, bm_hydro_buf c_in, bm_hydro_buf zb_in,
    bm_hydro_buf c_out, bm_hydro_buf zb_out, bm_hydro_buf qbx_out,
    bm_hydro_buf qby_out, bm_hydro_buf sed_summary_out, bm_hydro_buf summary,
    const bm_hydro_sediment_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_sediment_bufs(
            ctx->dev, h_in, u_in, v_in, c_in, zb_in, c_out, zb_out, qbx_out,
            qby_out, sed_summary_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = sediment_encode_core(ctx, cb, slot, h_in, u_in, v_in, c_in, zb_in,
                                  c_out, zb_out, qbx_out, qby_out,
                                  sed_summary_out, summary, params,
                                  summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_hydro_sediment_f32(bm_gpu_hydro *ctx, bm_hydro_buf h_in,
                                    bm_hydro_buf u_in, bm_hydro_buf v_in,
                                    bm_hydro_buf c_in, bm_hydro_buf zb_in,
                                    bm_hydro_buf c_out, bm_hydro_buf zb_out,
                                    bm_hydro_buf qbx_out, bm_hydro_buf qby_out,
                                    bm_hydro_buf sed_summary_out,
                                    const bm_hydro_sediment_params *params,
                                    bm_hydro_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_hydro_buf no_sum = {NULL, 0u};
        bm_status st = validate_sediment_bufs(
            ctx->dev, h_in, u_in, v_in, c_in, zb_in, c_out, zb_out, qbx_out,
            qby_out, sed_summary_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_HYDRO_CPU || ctx->mode == BM_HYDRO_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->nx * params->ny;
        bm_hydro_mode eff = ctx->mode;
        if (eff == BM_HYDRO_AUTO) {
            eff = (!any_priv && n < 2048u) ? BM_HYDRO_CPU : BM_HYDRO_GPU;
        } else if (eff == BM_HYDRO_HETERO) {
            eff = BM_HYDRO_GPU;
        }
        if (eff == BM_HYDRO_CPU) {
            return bm_cpu_hydro_sediment_f32(
                shared_f32_ro(h_in), shared_f32_ro(u_in), shared_f32_ro(v_in),
                shared_f32_ro(c_in), shared_f32_ro(zb_in), shared_f32_rw(c_out),
                shared_f32_rw(zb_out), shared_f32_rw(qbx_out),
                shared_f32_rw(qby_out), shared_f32_rw(sed_summary_out), params,
                info);
        }
        BmHydScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = sediment_encode_core(ctx, cb, slot, h_in, u_in, v_in, c_in, zb_in,
                                  c_out, zb_out, qbx_out, qby_out,
                                  sed_summary_out, no_sum, params, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }
        uint64_t gns = 0ull;
        st = commit_and_wait(cb, slot, &gns);
        if (st == BM_OK && info != NULL) {
            HydroStatHost *hs = (HydroStatHost *)slot->st_buf.contents;
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iters_used = hs->max_iters;
            info->total_value = (double)hs->total_val;
            info->aux_value = (double)hs->aux_val;
            info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, 0.0, 0.0, n);
            info->output_peak = (double)hs->peak_val;
            info->gpu_ns = (double)gns;
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}
