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

#include <baremetal/battery.h>
#include <baremetal/timing.h>

#define BAT_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_battery.c for zero-copy concurrent HETERO
BAT_HIDDEN uint32_t bm_battery_pcores(void);
BAT_HIDDEN bm_status bm_battery_cpu_spme_range(
    const float *cell_cfg, const float *i_app_in, float *v_out, float *cs_n_out,
    float *cs_p_out, float *ce_out, float *summary_out,
    const bm_battery_spme_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
BAT_HIDDEN bm_status bm_battery_cpu_dfn_range(
    const float *cell_cfg, const float *i_app_in, float *v_out, float *ce_out,
    float *phi_e_out, float *phi_s_out, float *j_out, float *cs_surf_out,
    float *summary_out, const bm_battery_dfn_params *params, uint32_t b0,
    uint32_t b1, uint32_t *max_it_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out);
BAT_HIDDEN bm_status bm_battery_cpu_eis_range(
    const float *cell_eis_in, const float *freq_hz_in, float *z_re_out,
    float *z_im_out, float *features_out, const bm_battery_eis_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
BAT_HIDDEN bm_status bm_battery_cpu_aging_range(
    const float *cell_aging_in, float *state_out, float *soh_trace_out,
    const bm_battery_aging_params *params, uint32_t b0, uint32_t b1,
    uint32_t *eol_cnt_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
BAT_HIDDEN bm_status bm_battery_cpu_bms_ekf_range(
    const float *x0_in, const float *p0_in, const float *ecm_cfg_in,
    const float *i_meas_in, const float *v_meas_in, const float *ocv_table_in,
    float *soc_out, float *v_pred_out, float *nis_out, float *state_out,
    const bm_battery_bms_ekf_params *params, uint32_t b0, uint32_t b1,
    uint32_t *fault_cnt_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);

#define BAT_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define BAT_POOL_KEEP 8u
#define BAT_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define BAT_SUM_BYTES ((size_t)BM_BATTERY_SUMMARY_WORDS * sizeof(uint32_t))
#define BAT_ST_NONFINITE 1u
#define BAT_ST_RANGE 2u

#define BAT_F_CONST_F 96485.332f
#define BAT_R_CONST_F 8.3144626f

#define BAT_HETERO_CAL_CALLS 5u
#define BAT_HETERO_WINDOW 64u
#define BAT_HETERO_ALONE_TICK 32u
#define BAT_HETERO_MIN_FRAC 0.10
#define BAT_HETERO_MAX_FRAC 0.98
#define BAT_HETERO_HYSTERESIS 0.03
#define BAT_HETERO_RATE_ALPHA 0.50
#define BAT_HETERO_SNAP_RATIO 1.25
#define BAT_HETERO_OH_CAP_NS 80000ull

// AUTO CPU arms. The GPU arm of every pillar is latency-bound (roughly flat in batch),
// the CPU arm is roughly linear in batch, so each pillar has a batch crossover, measured
// with paired interleaved CPU/GPU runs at load 3-33 on an M4 Pro. The cuts are the
// crossover pulled in until the CPU arm still wins with the machine saturated: all of
// these arms dispatch through bm_sme_pool_run with 4-10 threads, and with 12 foreign
// spinners on the 10 P-cores a pooled arm loses 2-21x (bms_ekf) to 27-100x (thermal3d)
// while the GPU arm stays flat. A route therefore only survives saturation when its
// normal-load margin exceeds that collapse.
//   spme  batch <= 256   4-9x CPU at 64-256, still 1.4-9.5x with 12 spinners.
//   dfn   batch <= 8     2-4x CPU at 1-8; batch 16 is 1.1x on the GPU when saturated.
//   eis   work  <= 3200  5-8x CPU at work 3200 (32 x Nf 100), GPU ahead from 6400.
//   aging batch <= 512   3-6x CPU at 64-512; batch 1024 is a 1.1x tie when saturated.
//   ekf   batch <= 64    44x CPU at 64, but 3-21x collapse above it: batch 256 is 2.5x
//                        behind the GPU when saturated, and above 8192 the HETERO split
//                        beats both single engines (3558 us against 6673 us CPU at 65536),
//                        so the large batches stay on the split.
// EIS is the one exception to a batch rule: its GPU arm is flat in n_freqs (231 us at
// batch 256 with Nf=50 against 180 us at Nf=500) while the CPU arm is linear in
// batch*n_freqs, so its cut is a work cut. thermal3d has no AUTO CPU arm at all: every
// pack measured, down to 512 voxels, puts the 10-thread CPU arm 8.5-20.8x behind the GPU
// under saturation, so AUTO keeps its old GPU route there.
#define BAT_AUTO_CPU_MAX_BATCH_SPME 256u
#define BAT_AUTO_CPU_MAX_BATCH_DFN 8u
#define BAT_AUTO_CPU_MAX_BATCH_AGING 512u
#define BAT_AUTO_CPU_MAX_BATCH_EKF 64u
#define BAT_AUTO_CPU_MAX_WORK_EIS 3200ull

// AUTO placement for a batched pillar: CPU at or below the measured crossover,
// then the pillar's own HETERO/GPU cut.
static inline bm_battery_mode auto_batch_mode(uint32_t batch, uint32_t cpu_max,
                                              uint32_t hetero_min, int any_priv)
{
    if (any_priv) return BM_BATTERY_GPU;
    if (batch <= cpu_max) return BM_BATTERY_CPU;
    return batch >= hetero_min ? BM_BATTERY_HETERO : BM_BATTERY_GPU;
}

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_battery_mode m)
{
    return m >= BM_BATTERY_AUTO && m <= BM_BATTERY_HETERO;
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

typedef struct bat_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} bat_mtl_range;

static inline int mtl_ranges_overlap(bat_mtl_range a, bat_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const bat_mtl_range *outs, size_t n_outs,
                              const bat_mtl_range *ins, size_t n_ins)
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
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & BAT_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & BAT_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct bat_out_stride {
    bm_battery_buf buf;
    uint64_t item_bytes;
} bat_out_stride;

// Choose split in [1, total - 1] nearest frac * total such that EVERY active
// output buffer has a 128-byte cacheline-disjoint boundary at item `split`.
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const bat_out_stride *outs,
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

static inline const float *shared_f32_ro(bm_battery_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_battery_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// ---------------------------------------------------------------------------
// Host / Device Shared Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct BatStatHost {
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
} BatStatHost;

_Static_assert(sizeof(BatStatHost) == 64u, "BatStatHost must be 64 bytes");

typedef struct BatSpmeP {
    uint32_t b0, b1, nt, nr;
    uint32_t ne, nen, nes, nep;
    uint32_t mask, pad0, pad1, pad2;
    // mask bits: 1=shared_i, 2=has_csn, 4=has_csp, 8=has_ce, 16=need_met
    float dt, theta, cs_nm, cs_pm;
    float d_e, k_e, tp, een;
    float ees, eep, ke_n, ke_s;
    float ke_p, de_n, de_s, de_p;
} BatSpmeP;

typedef struct BatDfnP {
    uint32_t b0, b1, nt, nn;
    uint32_t ns, np, nr, max_nwt;
    uint32_t mask, pad0, pad1, pad2;
    // mask bits: 1=shared_i, 2=fixed_it, 4=has_ce, 8=has_phie,
    //            16=has_phis, 32=has_j, 64=has_css, 128=need_met
    float dt, tol, cs_nm, cs_pm;
    float d_e, k_e, tp, een;
    float ees, eep, sig_n_raw, sig_p_raw;
    float ke_n, ke_s, ke_p, de_n;
    float de_s, de_p, pad3, pad4;
} BatDfnP;

typedef struct BatEisP {
    uint32_t b0, b1, nf, model;
    uint32_t mask, pad0, pad1, pad2;
    // mask bits: 1=blocking, 2=do_kk, 4=need_met
} BatEisP;

typedef struct BatAgingP {
    uint32_t b0, b1, nc, stride;
    uint32_t n_samp, mask, pad0, pad1;
    // mask bits: 1=has_trace, 2=need_met
    float k_sei_ref, ea_sei_r, alpha_sei, k_pl_ref;
    float ea_pl_r, c_pl_crit, k_lam, sei_cap;
    float sei_res, inv_tref, eol_soh, pad2;
} BatAgingP;

typedef struct BatTh3dP {
    uint32_t nx, ny, nz, n_steps;
    uint32_t bc[6];
    uint32_t mask, record_q;
    // mask bits: 1=has_elec, 2=has_q_out, 4=has_pack_sum, 8=need_met, 16=last_step
    float dt, inv_rcp, cp, h_dt_rcp;
    float qu_dt_rcp, t_amb, t_run, rho_cp_inv_dt;
    float beta_lo[3], pad_b0;
    float beta_hi[3], pad_b1;
    float arrh_a[4];
    float arrh_ea_r[4];
    float arrh_dt[4];
    float arrh_dh[4];
} BatTh3dP;

typedef struct BatEkfP {
    uint32_t b0, b1, nt, n_ocv;
    uint32_t mask, pad0, pad1, pad2;
    // mask bits: 1=has_vp, 2=has_nis, 4=need_met
    float dt, nis_thr, r0_gain, soh_gain;
    float i_min, pad3, pad4, pad5;
} BatEkfP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 1:
// Common Status/Math/OCV + Pillars 1 (SPMe), 2 (DFN P2D), 3 (EIS)
// ---------------------------------------------------------------------------

static NSString *battery_metal_source_part1(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "constant float BAT_F       = 96485.332f;\n"
        "constant float BAT_R       = 8.3144626f;\n"
        "constant float BAT_PI      = 3.14159265358979323846f;\n"
        "constant float BAT_HALF_PI = 1.57079632679489661923f;\n"
        "constant float BAT_TWO_PI  = 6.28318530717958647692f;\n"
        "\n"
        "struct BatStat {\n"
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
        "struct BatSpmeP {\n"
        "    uint b0, b1, nt, nr;\n"
        "    uint ne, nen, nes, nep;\n"
        "    uint mask, pad0, pad1, pad2;\n"
        "    float dt, theta, cs_nm, cs_pm;\n"
        "    float d_e, k_e, tp, een;\n"
        "    float ees, eep, ke_n, ke_s;\n"
        "    float ke_p, de_n, de_s, de_p;\n"
        "};\n"
        "\n"
        "struct BatDfnP {\n"
        "    uint b0, b1, nt, nn;\n"
        "    uint ns, np, nr, max_nwt;\n"
        "    uint mask, pad0, pad1, pad2;\n"
        "    float dt, tol, cs_nm, cs_pm;\n"
        "    float d_e, k_e, tp, een;\n"
        "    float ees, eep, sig_n_raw, sig_p_raw;\n"
        "    float ke_n, ke_s, ke_p, de_n;\n"
        "    float de_s, de_p, pad3, pad4;\n"
        "};\n"
        "\n"
        "struct BatEisP {\n"
        "    uint b0, b1, nf, model;\n"
        "    uint mask, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct BatAgingP {\n"
        "    uint b0, b1, nc, stride;\n"
        "    uint n_samp, mask, pad0, pad1;\n"
        "    float k_sei_ref, ea_sei_r, alpha_sei, k_pl_ref;\n"
        "    float ea_pl_r, c_pl_crit, k_lam, sei_cap;\n"
        "    float sei_res, inv_tref, eol_soh, pad2;\n"
        "};\n"
        "\n"
        "struct BatTh3dP {\n"
        "    uint nx, ny, nz, n_steps;\n"
        "    uint bc[6];\n"
        "    uint mask, record_q;\n"
        "    float dt, inv_rcp, cp, h_dt_rcp;\n"
        "    float qu_dt_rcp, t_amb, t_run, rho_cp_inv_dt;\n"
        "    float beta_lo[3], pad_b0;\n"
        "    float beta_hi[3], pad_b1;\n"
        "    float arrh_a[4];\n"
        "    float arrh_ea_r[4];\n"
        "    float arrh_dt[4];\n"
        "    float arrh_dh[4];\n"
        "};\n"
        "\n"
        "struct BatEkfP {\n"
        "    uint b0, b1, nt, n_ocv;\n"
        "    uint mask, pad0, pad1, pad2;\n"
        "    float dt, nis_thr, r0_gain, soh_gain;\n"
        "    float i_min, pad3, pad4, pad5;\n"
        "};\n"
        "\n"
        "static inline void bat_set_st(device BatStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline bool bat_has_err(device BatStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (ST_NONFINITE | ST_RANGE)) != 0u;\n"
        "}\n"
        "static inline void bat_max_it(device BatStat *st, uint v) {\n"
        "    atomic_fetch_max_explicit(&st->max_iters, v, memory_order_relaxed);\n"
        "}\n"
        "static inline void bat_add_aux(device BatStat *st, uint v) {\n"
        "    if (v > 0u) atomic_fetch_add_explicit(&st->aux_count, v, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "static inline void ssq_add(thread float &sc, thread float &ss, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return;\n"
        "    if (!isfinite(ax)) { sc = ax; ss = 1.0f; return; }\n"
        "    if (!isfinite(sc)) return;\n"
        "    if (sc == 0.0f) { sc = ax; ss = 1.0f; }\n"
        "    else if (ax > sc) { float r = sc / ax; ss = 1.0f + ss * (r * r); sc = ax; }\n"
        "    else { float r = ax / sc; ss += r * r; }\n"
        "}\n"
        "static inline void ssq_merge(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (!isfinite(bsc) || !isfinite(bss)) { sc = bsc; ss = bss; return; }\n"
        "    if (!isfinite(sc)) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc >= sc) { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "    else { float r = bsc / sc; ss += bss * (r * r); }\n"
        "}\n"
        "static inline float hypot_safe(float a, float b) {\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float m = aa > ab ? aa : ab;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float sa = a / m, sb = b / m;\n"
        "    return m * sqrt(sa * sa + sb * sb);\n"
        "}\n"
        "static inline float gpu_expm1_pos(float u) {\n"
        "    if (u <= 0.0f) return 0.0f;\n"
        "    if (u < 1.0e-3f) return u * (1.0f + 0.5f * u + (1.0f / 6.0f) * u * u);\n"
        "    return exp(u) - 1.0f;\n"
        "}\n"
        "static inline float gpu_one_minus_exp_neg(float u) {\n"
        "    if (u <= 0.0f) return 0.0f;\n"
        "    if (u < 1.0e-3f) return u * (1.0f - 0.5f * u + (1.0f / 6.0f) * u * u);\n"
        "    if (u > 80.0f) return 1.0f;\n"
        "    return 1.0f - exp(-u);\n"
        "}\n"
        "static inline float gpu_tanh_safe(float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax > 18.0f) return x >= 0.0f ? 1.0f : -1.0f;\n"
        "    float e = exp(-2.0f * ax);\n"
        "    float t = (1.0f - e) / (1.0f + e);\n"
        "    return x >= 0.0f ? t : -t;\n"
        "}\n"
        "static inline float gpu_asinh_safe(float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax < 1.0e-3f) {\n"
        "        float x2 = ax * ax;\n"
        "        float t = ax * (1.0f + x2 * (-1.0f / 6.0f + x2 * (3.0f / 40.0f)));\n"
        "        return x >= 0.0f ? t : -t;\n"
        "    }\n"
        "    float m = ax > 1.0e18f ? (log(ax) + 0.69314718f) : log(ax + sqrt(ax * ax + 1.0f));\n"
        "    return x >= 0.0f ? m : -m;\n"
        "}\n"
        "static inline void ocv_cathode(float y, thread float &u, thread float &du) {\n"
        "    float yc = y < 1.0e-4f ? 1.0e-4f : (y > 0.9999f ? 0.9999f : y);\n"
        "    float th = gpu_tanh_safe(6.0f * (yc - 0.55f));\n"
        "    float e1 = exp(-12.0f * yc);\n"
        "    float e2 = exp(10.0f * (yc - 1.0f));\n"
        "    u = 4.35f - 0.85f * yc - 0.12f * th + 0.06f * e1 - 0.05f * e2;\n"
        "    float sech2 = 1.0f - th * th;\n"
        "    du = -0.85f - 0.72f * sech2 - 0.72f * e1 - 0.50f * e2;\n"
        "}\n"
        "static inline void ocv_anode(float x, thread float &u, thread float &du) {\n"
        "    float xc = x < 1.0e-4f ? 1.0e-4f : (x > 0.9999f ? 0.9999f : x);\n"
        "    float th = gpu_tanh_safe(8.0f * (xc - 0.20f));\n"
        "    float e1 = exp(-18.0f * xc);\n"
        "    float e2 = exp(12.0f * (xc - 1.0f));\n"
        "    u = 0.16f - 0.08f * th + 0.45f * e1 - 0.02f * e2;\n"
        "    float sech2 = 1.0f - th * th;\n"
        "    du = -0.64f * sech2 - 8.10f * e1 - 0.24f * e2;\n"
        "}\n"
        "static inline void ocv_ecm(float z, thread float &u, thread float &du) {\n"
        "    float zc = z < 0.0f ? 0.0f : (z > 1.0f ? 1.0f : z);\n"
        "    float th = gpu_tanh_safe(5.0f * (zc - 0.15f));\n"
        "    float e1 = exp(-15.0f * zc);\n"
        "    float e2 = exp(8.0f * (zc - 1.0f));\n"
        "    u = 3.00f + 1.15f * zc + 0.12f * th - 0.08f * e1 + 0.06f * e2;\n"
        "    float sech2 = 1.0f - th * th;\n"
        "    du = 1.15f + 0.60f * sech2 + 1.20f * e1 + 0.48f * e2;\n"
        "}\n"
        "\n"
        "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "// Single-SG (TG = 32) batch metrics reduction over [nb * 5] = {tot, aux, sc, ss, pk}\n"
        "kernel void k_reduce_batch_met(device const float *met [[buffer(0)]],\n"
        "                               device BatStat *st [[buffer(1)]],\n"
        "                               constant uint &nb [[buffer(2)]],\n"
        "                               uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint skip = simd_broadcast(bat_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    float tot = 0.0f, aux = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = tid; i < nb; i += 32u) {\n"
        "        tot += met[i * 5u + 0u];\n"
        "        aux += met[i * 5u + 1u];\n"
        "        ssq_merge(sc, ss, met[i * 5u + 2u], met[i * 5u + 3u]);\n"
        "        float pv = met[i * 5u + 4u];\n"
        "        if (pv > pk) pk = pv;\n"
        "    }\n"
        "    tot = simd_sum(tot);\n"
        "    aux = simd_sum(aux);\n"
        "    pk = simd_max(pk);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_down(sc, off);\n"
        "        float oss = simd_shuffle_down(ss, off);\n"
        "        ssq_merge(sc, ss, osc, oss);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total_val = tot;\n"
        "        st->aux_val = aux;\n"
        "        st->ssq_sc = sc;\n"
        "        st->ssq_ss = ss;\n"
        "        st->peak_val = pk;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(device const BatStat *st [[buffer(0)]],\n"
        "                            device uint *out [[buffer(1)]],\n"
        "                            constant uint2 &meta [[buffer(2)]]) {\n"
        "    // meta.x = items_processed, meta.y = rms_count\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    uint mit = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    uint auxc = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "    float scode = (fl & ST_NONFINITE) != 0u ? 1.0f : ((fl & ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
        "    float rms = (meta.y > 0u && st->ssq_sc > 0.0f && isfinite(st->ssq_sc) && isfinite(st->ssq_ss))\n"
        "                    ? (st->ssq_sc * sqrt(st->ssq_ss / float(meta.y))) : 0.0f;\n"
        "    out[0] = as_type<uint>(st->total_val);\n"
        "    out[1] = as_type<uint>(st->aux_val);\n"
        "    out[2] = as_type<uint>(st->peak_val);\n"
        "    out[3] = as_type<uint>(scode);\n"
        "    out[4] = meta.x;\n"
        "    out[5] = auxc;\n"
        "    out[6] = mit;\n"
        "    out[7] = 0u;\n"
        "    out[8] = as_type<uint>(st->ssq_sc);\n"
        "    out[9] = as_type<uint>(st->ssq_ss);\n"
        "    out[10] = as_type<uint>(rms);\n"
        "    out[11] = fl;\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 1: Batched SPMe (32x33 SRAM Transposed Coalesced Streaming)\n"
        "// -------------------------------------------------------------------\n"
        "kernel void k_val_finite_1d(device const float *arr [[buffer(0)]],\n"
        "                            device BatStat *st [[buffer(1)]],\n"
        "                            constant uint &n [[buffer(2)]],\n"
        "                            uint gid [[thread_position_in_grid]],\n"
        "                            uint gsz [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        if (!isfinite(arr[i])) bat_set_st(st, ST_NONFINITE);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline bool spme_val_cfg_gpu(device const float *cfg, float cs_nm,\n"
        "                                    float cs_pm, float dt, uint nr,\n"
        "                                    uint nen, uint nes, uint nep,\n"
        "                                    float d_e, float ke_n, float ke_s,\n"
        "                                    float ke_p, device BatStat *st) {\n"
        "    uint fl = 0u;\n"
        "    for (uint i = 0u; i < 16u; i++) {\n"
        "        if (!isfinite(cfg[i])) fl |= ST_NONFINITE;\n"
        "    }\n"
        "    if ((fl & ST_NONFINITE) != 0u) { bat_set_st(st, fl); return false; }\n"
        "    float cs_n0 = cfg[0], cs_p0 = cfg[1], ce0 = cfg[2], temp = cfg[3];\n"
        "    float r_pn = cfg[4], r_pp = cfg[5], d_sn = cfg[6], d_sp = cfg[7];\n"
        "    float k_n = cfg[8], k_p = cfg[9], l_n = cfg[10], l_s = cfg[11];\n"
        "    float l_p = cfg[12], eps_sn = cfg[13], eps_sp = cfg[14], r_ct = cfg[15];\n"
        "    if (cs_n0 <= 0.0f || cs_n0 >= cs_nm || cs_p0 <= 0.0f || cs_p0 >= cs_pm ||\n"
        "        ce0 <= 0.0f || temp <= 0.0f || r_pn <= 0.0f || r_pp <= 0.0f ||\n"
        "        d_sn <= 0.0f || d_sp <= 0.0f || k_n <= 0.0f || k_p <= 0.0f ||\n"
        "        l_n <= 0.0f || l_s <= 0.0f || l_p <= 0.0f || eps_sn <= 0.0f ||\n"
        "        eps_sn > 1.0f || eps_sp <= 0.0f || eps_sp > 1.0f || r_ct < 0.0f) {\n"
        "        bat_set_st(st, ST_RANGE); return false;\n"
        "    }\n"
        "    float dr_n = r_pn / float(nr), dr_p = r_pp / float(nr);\n"
        "    float lam_n = (d_sn * dt) / (dr_n * dr_n);\n"
        "    float lam_p = (d_sp * dt) / (dr_p * dr_p);\n"
        "    float jdn = (3.0f * eps_sn / r_pn) * BAT_F * l_n;\n"
        "    float jdp = (3.0f * eps_sp / r_pp) * BAT_F * l_p;\n"
        "    float nr3 = float(nr * nr * nr);\n"
        "    float sc_n = 3.0f * nr3 * dt / r_pn, sc_p = 3.0f * nr3 * dt / r_pp;\n"
        "    float rt_f = (2.0f * BAT_R * temp) / BAT_F;\n"
        "    float dx_n = l_n / float(nen), dx_s = l_s / float(nes), dx_p = l_p / float(nep);\n"
        "    float r_ohm = l_n / (3.0f * ke_n) + l_s / ke_s + l_p / (3.0f * ke_p);\n"
        "    if (!isfinite(lam_n) || !isfinite(lam_p) || lam_n <= 0.0f || lam_p <= 0.0f ||\n"
        "        lam_n > 1.0e20f || lam_p > 1.0e20f || !isfinite(jdn) || jdn <= 0.0f ||\n"
        "        !isfinite(jdp) || jdp <= 0.0f || !isfinite(sc_n) || sc_n <= 0.0f ||\n"
        "        !isfinite(sc_p) || sc_p <= 0.0f || !isfinite(rt_f) || rt_f <= 0.0f ||\n"
        "        !isfinite(dx_n) || dx_n <= 0.0f || !isfinite(dx_s) || dx_s <= 0.0f ||\n"
        "        !isfinite(dx_p) || dx_p <= 0.0f || !isfinite(r_ohm) ||\n"
        "        !isfinite(d_e * dt / (dx_n * dx_n)) || !isfinite(d_e * dt / (dx_s * dx_s)) ||\n"
        "        !isfinite(d_e * dt / (dx_p * dx_p)) || !isfinite(k_n * cs_nm) ||\n"
        "        (k_n * cs_nm) <= 0.0f || !isfinite(k_p * cs_pm) || (k_p * cs_pm) <= 0.0f) {\n"
        "        bat_set_st(st, ST_RANGE); return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "#define DEFINE_SPME_KERNEL(KNAME, MAX_NR, MAX_NE) \\\n"
        "kernel void KNAME(device const float *cell_cfg [[buffer(0)]], \\\n"
        "                  device const float *i_app_in [[buffer(1)]], \\\n"
        "                  device float *v_out [[buffer(2)]], \\\n"
        "                  device float *cs_n_out [[buffer(3)]], \\\n"
        "                  device float *cs_p_out [[buffer(4)]], \\\n"
        "                  device float *ce_out [[buffer(5)]], \\\n"
        "                  device float *summary_out [[buffer(6)]], \\\n"
        "                  device float *met_out [[buffer(7)]], \\\n"
        "                  device BatStat *st [[buffer(8)]], \\\n"
        "                  constant BatSpmeP &p [[buffer(9)]], \\\n"
        "                  uint tgid [[threadgroup_position_in_grid]], \\\n"
        "                  uint ln [[thread_index_in_threadgroup]]) { \\\n"
        "    threadgroup float tg_io[32][33]; \\\n"
        "    threadgroup uint tg_ok[32]; \\\n"
        "    const uint b_base = p.b0 + tgid * 32u; \\\n"
        "    const uint b = b_base + ln; \\\n"
        "    const bool in_b = (b < p.b1); \\\n"
        "    const bool shared_i = (p.mask & 1u) != 0u; \\\n"
        "    const uint nt = p.nt, nr = p.nr, ne = p.ne; \\\n"
        "    const uint nen = p.nen, nes = p.nes, nep = p.nep; \\\n"
        "    bool ok = false; \\\n"
        "    float csn[MAX_NR], csp[MAX_NR], rhs_r[MAX_NR]; \\\n"
        "    float thn_cp[MAX_NR], thn_id[MAX_NR], thp_cp[MAX_NR], thp_id[MAX_NR]; \\\n"
        "    float ce[MAX_NE], cer[MAX_NE], cesub[MAX_NE], cecp[MAX_NE]; \\\n"
        "    float ceid[MAX_NE], cecap[MAX_NE], cefl[MAX_NE]; \\\n"
        "    float lam_n = 0.0f, lam_p = 0.0f, jdn = 1.0f, jdp = 1.0f; \\\n"
        "    float sc_n = 0.0f, sc_p = 0.0f, rt2 = 0.0f, cpref = 0.0f, rohm = 0.0f; \\\n"
        "    float j0np = 0.0f, j0pp = 0.0f; \\\n"
        "    if (in_b) { \\\n"
        "        device const float *cfg = cell_cfg + b * 16u; \\\n"
        "        ok = spme_val_cfg_gpu(cfg, p.cs_nm, p.cs_pm, p.dt, nr, nen, nes, nep, \\\n"
        "                              p.d_e, p.ke_n, p.ke_s, p.ke_p, st); \\\n"
        "        if (ok) { \\\n"
        "            float cs_n0 = cfg[0], cs_p0 = cfg[1], ce0 = cfg[2], temp = cfg[3]; \\\n"
        "            float r_pn = cfg[4], r_pp = cfg[5], d_sn = cfg[6], d_sp = cfg[7]; \\\n"
        "            float k_n = cfg[8], k_p = cfg[9], l_n = cfg[10], l_s = cfg[11]; \\\n"
        "            float l_p = cfg[12], eps_sn = cfg[13], eps_sp = cfg[14]; \\\n"
        "            float dr_n = r_pn / float(nr), dr_p = r_pp / float(nr); \\\n"
        "            lam_n = (d_sn * p.dt) / (dr_n * dr_n); \\\n"
        "            lam_p = (d_sp * p.dt) / (dr_p * dr_p); \\\n"
        "            jdn = (3.0f * eps_sn / r_pn) * BAT_F * l_n; \\\n"
        "            jdp = (3.0f * eps_sp / r_pp) * BAT_F * l_p; \\\n"
        "            float nr3 = float(nr * nr * nr); \\\n"
        "            sc_n = 3.0f * nr3 * p.dt / r_pn; \\\n"
        "            sc_p = 3.0f * nr3 * p.dt / r_pp; \\\n"
        "            rt2 = (2.0f * BAT_R * temp) / BAT_F; \\\n"
        "            cpref = rt2 * (1.0f - p.tp); \\\n"
        "            rohm = l_n / (3.0f * p.ke_n) + l_s / p.ke_s + l_p / (3.0f * p.ke_p) + cfg[15]; \\\n"
        "            j0np = k_n * p.cs_nm; j0pp = k_p * p.cs_pm; \\\n"
        "            float pn = 0.0f, pp = 0.0f; \\\n"
        "            for (uint k = 0u; k < nr; k++) { \\\n"
        "                float vk = float(3u * k * k + 3u * k + 1u); \\\n"
        "                float alo = k > 0u ? float(3u * k * k) : 0.0f; \\\n"
        "                float ahi = (k + 1u < nr) ? float(3u * (k + 1u) * (k + 1u)) : 0.0f; \\\n"
        "                float dn = (vk + p.theta * lam_n * (alo + ahi)) + p.theta * lam_n * alo * pn; \\\n"
        "                float dp = (vk + p.theta * lam_p * (alo + ahi)) + p.theta * lam_p * alo * pp; \\\n"
        "                if (!isfinite(dn) || dn <= 0.0f || !isfinite(dp) || dp <= 0.0f) { \\\n"
        "                    bat_set_st(st, ST_RANGE); ok = false; break; \\\n"
        "                } \\\n"
        "                thn_id[k] = 1.0f / dn; pn = (-p.theta * lam_n * ahi) * thn_id[k]; thn_cp[k] = pn; \\\n"
        "                thp_id[k] = 1.0f / dp; pp = (-p.theta * lam_p * ahi) * thp_id[k]; thp_cp[k] = pp; \\\n"
        "                csn[k] = cs_n0; csp[k] = cs_p0; \\\n"
        "            } \\\n"
        "            if (ok) { \\\n"
        "                float dx_n = l_n / float(nen), dx_s = l_s / float(nes), dx_p = l_p / float(nep); \\\n"
        "                for (uint i = 0u; i < ne; i++) { \\\n"
        "                    float ei = i < nen ? p.een : (i < nen + nes ? p.ees : p.eep); \\\n"
        "                    float di = i < nen ? dx_n : (i < nen + nes ? dx_s : dx_p); \\\n"
        "                    cecap[i] = ei * di / p.dt; ce[i] = ce0; \\\n"
        "                } \\\n"
        "                for (uint i = 0u; i + 1u < ne; i++) { \\\n"
        "                    float d0 = i < nen ? p.de_n : (i < nen + nes ? p.de_s : p.de_p); \\\n"
        "                    float d1 = (i + 1u) < nen ? p.de_n : ((i + 1u) < nen + nes ? p.de_s : p.de_p); \\\n"
        "                    float dx0 = i < nen ? dx_n : (i < nen + nes ? dx_s : dx_p); \\\n"
        "                    float dx1 = (i + 1u) < nen ? dx_n : ((i + 1u) < nen + nes ? dx_s : dx_p); \\\n"
        "                    cefl[i] = 1.0f / (0.5f * (dx0 / d0 + dx1 / d1)); \\\n"
        "                } \\\n"
        "                cefl[ne - 1u] = 0.0f; \\\n"
        "                float pe = 0.0f; \\\n"
        "                for (uint i = 0u; i < ne; i++) { \\\n"
        "                    float flo = i > 0u ? cefl[i - 1u] : 0.0f; \\\n"
        "                    float fhi = cefl[i]; \\\n"
        "                    float sub = -p.theta * flo; \\\n"
        "                    float den = (cecap[i] + p.theta * (flo + fhi)) - sub * pe; \\\n"
        "                    if (!isfinite(den) || den <= 0.0f) { bat_set_st(st, ST_RANGE); ok = false; break; } \\\n"
        "                    cesub[i] = sub; ceid[i] = 1.0f / den; pe = (-p.theta * fhi) * ceid[i]; cecp[i] = pe; \\\n"
        "                } \\\n"
        "            } \\\n"
        "        } \\\n"
        "    } \\\n"
        "    uint has_e = simd_broadcast(bat_has_err(st) ? 1u : 0u, 0); \\\n"
        "    if (has_e != 0u && shared_i) return; \\\n"
        "    tg_ok[ln] = ok ? 1u : 0u; \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "    const uint n_valid = (b_base < p.b1) ? min(32u, p.b1 - b_base) : 0u; \\\n"
        "    const float src_n_fac = (1.0f - p.tp) / (BAT_F * float(nen)); \\\n"
        "    const float src_p_fac = -(1.0f - p.tp) / (BAT_F * float(nep)); \\\n"
        "    float v_last = 0.0f, eta_n_last = 0.0f, eta_p_last = 0.0f; \\\n"
        "    float sc = 0.0f, ss = 0.0f, pk = 0.0f; \\\n"
        "    for (uint t0 = 0u; t0 < nt; t0 += 32u) { \\\n"
        "        uint chunk = min(32u, nt - t0); \\\n"
        "        if (!shared_i) { \\\n"
        "            for (uint r = 0u; r < n_valid; r++) { \\\n"
        "                uint bad_i = 0u; \\\n"
        "                if (ln < chunk) { \\\n"
        "                    float iv = i_app_in[(b_base + r) * nt + (t0 + ln)]; \\\n"
        "                    if (!isfinite(iv)) { bad_i = 1u; iv = 0.0f; } \\\n"
        "                    tg_io[r][ln] = iv; \\\n"
        "                } \\\n"
        "                if (simd_or(bad_i) != 0u && ln == 0u) { \\\n"
        "                    bat_set_st(st, ST_NONFINITE); tg_ok[r] = 0u; \\\n"
        "                } \\\n"
        "            } \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "        } \\\n"
        "        if (ok && tg_ok[ln] != 0u) { \\\n"
        "            for (uint s = 0u; s < chunk; s++) { \\\n"
        "                float i_app = shared_i ? i_app_in[t0 + s] : tg_io[ln][s]; \\\n"
        "                float j_n = i_app / jdn, j_p = -i_app / jdp; \\\n"
        "                for (uint k = 0u; k < nr; k++) { \\\n"
        "                    float ck = csn[k]; float r = 0.0f; \\\n"
        "                    if (k + 1u < nr) r += lam_n * float(3u * (k + 1u) * (k + 1u)) * (csn[k + 1u] - ck); \\\n"
        "                    if (k > 0u) r -= lam_n * float(3u * k * k) * (ck - csn[k - 1u]); \\\n"
        "                    if (k + 1u == nr) r -= sc_n * j_n; \\\n"
        "                    rhs_r[k] = r; \\\n"
        "                } \\\n"
        "                rhs_r[0] *= thn_id[0]; \\\n"
        "                for (uint k = 1u; k < nr; k++) rhs_r[k] = (rhs_r[k] + p.theta * lam_n * float(3u * k * k) * rhs_r[k - 1u]) * thn_id[k]; \\\n"
        "                csn[nr - 1u] += rhs_r[nr - 1u]; \\\n"
        "                for (uint k = nr - 1u; k > 0u; k--) { rhs_r[k - 1u] -= thn_cp[k - 1u] * rhs_r[k]; csn[k - 1u] += rhs_r[k - 1u]; } \\\n"
        "                for (uint k = 0u; k < nr; k++) { \\\n"
        "                    float ck = csp[k]; float r = 0.0f; \\\n"
        "                    if (k + 1u < nr) r += lam_p * float(3u * (k + 1u) * (k + 1u)) * (csp[k + 1u] - ck); \\\n"
        "                    if (k > 0u) r -= lam_p * float(3u * k * k) * (ck - csp[k - 1u]); \\\n"
        "                    if (k + 1u == nr) r -= sc_p * j_p; \\\n"
        "                    rhs_r[k] = r; \\\n"
        "                } \\\n"
        "                rhs_r[0] *= thp_id[0]; \\\n"
        "                for (uint k = 1u; k < nr; k++) rhs_r[k] = (rhs_r[k] + p.theta * lam_p * float(3u * k * k) * rhs_r[k - 1u]) * thp_id[k]; \\\n"
        "                csp[nr - 1u] += rhs_r[nr - 1u]; \\\n"
        "                for (uint k = nr - 1u; k > 0u; k--) { rhs_r[k - 1u] -= thp_cp[k - 1u] * rhs_r[k]; csp[k - 1u] += rhs_r[k - 1u]; } \\\n"
        "                for (uint i = 0u; i < ne; i++) { \\\n"
        "                    float r = 0.0f; \\\n"
        "                    if (i + 1u < ne) r += cefl[i] * (ce[i + 1u] - ce[i]); \\\n"
        "                    if (i > 0u) r -= cefl[i - 1u] * (ce[i] - ce[i - 1u]); \\\n"
        "                    if (i < nen) r += i_app * src_n_fac; \\\n"
        "                    else if (i >= nen + nes) r += i_app * src_p_fac; \\\n"
        "                    cer[i] = r; \\\n"
        "                } \\\n"
        "                cer[0] *= ceid[0]; \\\n"
        "                for (uint i = 1u; i < ne; i++) cer[i] = (cer[i] - cesub[i] * cer[i - 1u]) * ceid[i]; \\\n"
        "                ce[ne - 1u] += cer[ne - 1u]; \\\n"
        "                for (uint i = ne - 1u; i > 0u; i--) { cer[i - 1u] -= cecp[i - 1u] * cer[i]; ce[i - 1u] += cer[i - 1u]; } \\\n"
        "                float cen = 0.0f, cep = 0.0f; \\\n"
        "                for (uint i = 0u; i < nen; i++) cen += ce[i]; \\\n"
        "                for (uint i = nen + nes; i < ne; i++) cep += ce[i]; \\\n"
        "                cen /= float(nen); cep /= float(nep); \\\n"
        "                if (!isfinite(cen) || !isfinite(cep) || !isfinite(csn[nr - 1u]) || !isfinite(csp[nr - 1u])) { \\\n"
        "                    bat_set_st(st, ST_NONFINITE); ok = false; break; \\\n"
        "                } \\\n"
        "                float cen_p = cen > 1.0f ? cen : 1.0f; \\\n"
        "                float cep_p = cep > 1.0f ? cep : 1.0f; \\\n"
        "                float xs = csn[nr - 1u] / p.cs_nm, ys = csp[nr - 1u] / p.cs_pm; \\\n"
        "                float xsc = xs < 1.0e-4f ? 1.0e-4f : (xs > 0.9999f ? 0.9999f : xs); \\\n"
        "                float ysc = ys < 1.0e-4f ? 1.0e-4f : (ys > 0.9999f ? 0.9999f : ys); \\\n"
        "                float un, dun, up, dup; \\\n"
        "                ocv_anode(xsc, un, dun); ocv_cathode(ysc, up, dup); \\\n"
        "                float j0n = j0np * sqrt(cen_p) * sqrt(xsc * (1.0f - xsc)); \\\n"
        "                float j0p = j0pp * sqrt(cep_p) * sqrt(ysc * (1.0f - ysc)); \\\n"
        "                float eta_n = (j_n == 0.0f) ? 0.0f : (rt2 * gpu_asinh_safe(j_n / (2.0f * j0n))); \\\n"
        "                float eta_p = (j_p == 0.0f) ? 0.0f : (rt2 * gpu_asinh_safe(j_p / (2.0f * j0p))); \\\n"
        "                float v = (up - un) + (eta_p - eta_n) + cpref * log(cep_p / cen_p) - i_app * rohm; \\\n"
        "                if (!isfinite(v)) { bat_set_st(st, ST_NONFINITE); ok = false; break; } \\\n"
        "                tg_io[ln][s] = v; \\\n"
        "                v_last = v; eta_n_last = eta_n; eta_p_last = eta_p; \\\n"
        "                if ((p.mask & 16u) != 0u) { ssq_add(sc, ss, v); float av = fabs(v); if (av > pk) pk = av; } \\\n"
        "            } \\\n"
        "        } \\\n"
        "        tg_ok[ln] = ok ? 1u : 0u; \\\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "        for (uint r = 0u; r < n_valid; r++) { \\\n"
        "            if (ln < chunk && tg_ok[r] != 0u) { \\\n"
        "                v_out[(b_base + r) * nt + (t0 + ln)] = tg_io[r][ln]; \\\n"
        "            } \\\n"
        "        } \\\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "    } \\\n"
        "    if (in_b && ok) { \\\n"
        "        float wn = 0.0f, wp = 0.0f; \\\n"
        "        for (uint k = 0u; k < nr; k++) { \\\n"
        "            float vk = float(3u * k * k + 3u * k + 1u); \\\n"
        "            wn += vk * csn[k]; wp += vk * csp[k]; \\\n"
        "            if ((p.mask & 2u) != 0u) cs_n_out[b * nr + k] = csn[k]; \\\n"
        "            if ((p.mask & 4u) != 0u) cs_p_out[b * nr + k] = csp[k]; \\\n"
        "        } \\\n"
        "        float cet = 0.0f; \\\n"
        "        for (uint i = 0u; i < ne; i++) { \\\n"
        "            cet += ce[i]; \\\n"
        "            if ((p.mask & 8u) != 0u) ce_out[b * ne + i] = ce[i]; \\\n"
        "        } \\\n"
        "        float inv_nr3 = 1.0f / float(nr * nr * nr); \\\n"
        "        float x_avg = (wn * inv_nr3) / p.cs_nm; \\\n"
        "        float y_avg = (wp * inv_nr3) / p.cs_pm; \\\n"
        "        if ((p.mask & 32u) != 0u) { \\\n"
        "            device float *sr = summary_out + b * 8u; \\\n"
        "            sr[0] = v_last; sr[1] = csn[nr - 1u] / p.cs_nm; sr[2] = csp[nr - 1u] / p.cs_pm; \\\n"
        "            sr[3] = x_avg; sr[4] = y_avg; sr[5] = eta_n_last; sr[6] = eta_p_last; \\\n"
        "            sr[7] = cet / float(ne); \\\n"
        "        } \\\n"
        "        if ((p.mask & 16u) != 0u) { \\\n"
        "            uint loc = b - p.b0; \\\n"
        "            met_out[loc * 5u + 0u] = v_last; \\\n"
        "            met_out[loc * 5u + 1u] = x_avg; \\\n"
        "            met_out[loc * 5u + 2u] = sc; \\\n"
        "            met_out[loc * 5u + 3u] = ss; \\\n"
        "            met_out[loc * 5u + 4u] = pk; \\\n"
        "        } \\\n"
        "    } \\\n"
        "}\n"
        "DEFINE_SPME_KERNEL(k_spme_fast, 24, 18)\n"
        "DEFINE_SPME_KERNEL(k_spme_gen, 64, 48)\n"
        "\n"
        "kernel void k_spme_sram(device const float *cell_cfg [[buffer(0)]],\n"
        "                        device const float *i_app_in [[buffer(1)]],\n"
        "                        device float *v_out [[buffer(2)]],\n"
        "                        device float *cs_n_out [[buffer(3)]],\n"
        "                        device float *cs_p_out [[buffer(4)]],\n"
        "                        device float *ce_out [[buffer(5)]],\n"
        "                        device float *summary_out [[buffer(6)]],\n"
        "                        device float *met_out [[buffer(7)]],\n"
        "                        device BatStat *st [[buffer(8)]],\n"
        "                        constant BatSpmeP &p [[buffer(9)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint ln [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float tg_io[32][17];\n"
        "    threadgroup uint tg_ok[32];\n"
        "    threadgroup float csn[16][32];\n"
        "    threadgroup float csp[16][32];\n"
        "    threadgroup float rhs_r[16][32];\n"
        "    threadgroup float thn_id[16][32];\n"
        "    threadgroup float thp_id[16][32];\n"
        "    threadgroup float ce[12][32];\n"
        "    threadgroup float ceid[12][32];\n"
        "    const uint b_base = p.b0 + tgid * 32u;\n"
        "    const uint b = b_base + ln;\n"
        "    const bool in_b = (b < p.b1);\n"
        "    const bool shared_i = (p.mask & 1u) != 0u;\n"
        "    const uint nt = p.nt, nr = p.nr, ne = p.ne;\n"
        "    const uint nen = p.nen, nes = p.nes, nep = p.nep;\n"
        "    bool ok = false;\n"
        "    float lam_n = 0.0f, lam_p = 0.0f, jdn = 1.0f, jdp = 1.0f;\n"
        "    float sc_n = 0.0f, sc_p = 0.0f, rt2 = 0.0f, cpref = 0.0f, rohm = 0.0f;\n"
        "    float j0np = 0.0f, j0pp = 0.0f;\n"
        "    float fl_nn = 0.0f, fl_ns = 0.0f, fl_ss = 0.0f, fl_sp = 0.0f, fl_pp = 0.0f;\n"
        "    if (in_b) {\n"
        "        device const float *cfg = cell_cfg + b * 16u;\n"
        "        ok = spme_val_cfg_gpu(cfg, p.cs_nm, p.cs_pm, p.dt, nr, nen, nes, nep,\n"
        "                              p.d_e, p.ke_n, p.ke_s, p.ke_p, st);\n"
        "        if (ok) {\n"
        "            float cs_n0 = cfg[0], cs_p0 = cfg[1], ce0 = cfg[2], temp = cfg[3];\n"
        "            float r_pn = cfg[4], r_pp = cfg[5], d_sn = cfg[6], d_sp = cfg[7];\n"
        "            float k_n = cfg[8], k_p = cfg[9], l_n = cfg[10], l_s = cfg[11];\n"
        "            float l_p = cfg[12], eps_sn = cfg[13], eps_sp = cfg[14];\n"
        "            float dr_n = r_pn / float(nr), dr_p = r_pp / float(nr);\n"
        "            lam_n = (d_sn * p.dt) / (dr_n * dr_n);\n"
        "            lam_p = (d_sp * p.dt) / (dr_p * dr_p);\n"
        "            jdn = (3.0f * eps_sn / r_pn) * BAT_F * l_n;\n"
        "            jdp = (3.0f * eps_sp / r_pp) * BAT_F * l_p;\n"
        "            float nr3 = float(nr * nr * nr);\n"
        "            sc_n = 3.0f * nr3 * p.dt / r_pn;\n"
        "            sc_p = 3.0f * nr3 * p.dt / r_pp;\n"
        "            rt2 = (2.0f * BAT_R * temp) / BAT_F;\n"
        "            cpref = rt2 * (1.0f - p.tp);\n"
        "            rohm = l_n / (3.0f * p.ke_n) + l_s / p.ke_s + l_p / (3.0f * p.ke_p) + cfg[15];\n"
        "            j0np = k_n * p.cs_nm; j0pp = k_p * p.cs_pm;\n"
        "            float pn = 0.0f, pp = 0.0f;\n"
        "            for (uint k = 0u; k < nr; k++) {\n"
        "                float vk = float(3u * k * k + 3u * k + 1u);\n"
        "                float alo = k > 0u ? float(3u * k * k) : 0.0f;\n"
        "                float ahi = (k + 1u < nr) ? float(3u * (k + 1u) * (k + 1u)) : 0.0f;\n"
        "                float dn = (vk + p.theta * lam_n * (alo + ahi)) + p.theta * lam_n * alo * pn;\n"
        "                float dp = (vk + p.theta * lam_p * (alo + ahi)) + p.theta * lam_p * alo * pp;\n"
        "                if (!isfinite(dn) || dn <= 0.0f || !isfinite(dp) || dp <= 0.0f) {\n"
        "                    bat_set_st(st, ST_RANGE); ok = false; break;\n"
        "                }\n"
        "                float idn = 1.0f / dn, idp = 1.0f / dp;\n"
        "                thn_id[k][ln] = idn; pn = (-p.theta * lam_n * ahi) * idn;\n"
        "                thp_id[k][ln] = idp; pp = (-p.theta * lam_p * ahi) * idp;\n"
        "                csn[k][ln] = cs_n0; csp[k][ln] = cs_p0;\n"
        "            }\n"
        "            if (ok) {\n"
        "                float dx_n = l_n / float(nen), dx_s = l_s / float(nes), dx_p = l_p / float(nep);\n"
        "                float cap_n = p.een * dx_n / p.dt, cap_s = p.ees * dx_s / p.dt, cap_p = p.eep * dx_p / p.dt;\n"
        "                fl_nn = p.de_n / dx_n;\n"
        "                fl_ns = 1.0f / (0.5f * (dx_n / p.de_n + dx_s / p.de_s));\n"
        "                fl_ss = p.de_s / dx_s;\n"
        "                fl_sp = 1.0f / (0.5f * (dx_s / p.de_s + dx_p / p.de_p));\n"
        "                fl_pp = p.de_p / dx_p;\n"
        "                float pe = 0.0f;\n"
        "                for (uint i = 0u; i < ne; i++) {\n"
        "                    ce[i][ln] = ce0;\n"
        "                    float flo = 0.0f;\n"
        "                    if (i > 0u) {\n"
        "                        uint m = i - 1u;\n"
        "                        flo = (m + 1u < nen) ? fl_nn : ((m + 1u == nen) ? fl_ns : ((m + 1u < nen + nes) ? fl_ss : ((m + 1u == nen + nes) ? fl_sp : fl_pp)));\n"
        "                    }\n"
        "                    float fhi = 0.0f;\n"
        "                    if (i + 1u < ne) {\n"
        "                        fhi = (i + 1u < nen) ? fl_nn : ((i + 1u == nen) ? fl_ns : ((i + 1u < nen + nes) ? fl_ss : ((i + 1u == nen + nes) ? fl_sp : fl_pp)));\n"
        "                    }\n"
        "                    float capi = i < nen ? cap_n : (i < nen + nes ? cap_s : cap_p);\n"
        "                    float sub = -p.theta * flo;\n"
        "                    float den = (capi + p.theta * (flo + fhi)) - sub * pe;\n"
        "                    if (!isfinite(den) || den <= 0.0f) { bat_set_st(st, ST_RANGE); ok = false; break; }\n"
        "                    float ide = 1.0f / den;\n"
        "                    ceid[i][ln] = ide; pe = (-p.theta * fhi) * ide;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint has_e = simd_broadcast(bat_has_err(st) ? 1u : 0u, 0);\n"
        "    if (has_e != 0u && shared_i) return;\n"
        "    tg_ok[ln] = ok ? 1u : 0u;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint n_valid = (b_base < p.b1) ? min(32u, p.b1 - b_base) : 0u;\n"
        "    const float src_n_fac = (1.0f - p.tp) / (BAT_F * float(nen));\n"
        "    const float src_p_fac = -(1.0f - p.tp) / (BAT_F * float(nep));\n"
        "    const float inv_nen = 1.0f / float(nen), inv_nep = 1.0f / float(nep);\n"
        "    const float t_lam_n = p.theta * lam_n, t_lam_p = p.theta * lam_p;\n"
        "    float v_last = 0.0f, eta_n_last = 0.0f, eta_p_last = 0.0f;\n"
        "    float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint t0 = 0u; t0 < nt; t0 += 16u) {\n"
        "        uint chunk = min(16u, nt - t0);\n"
        "        if (!shared_i) {\n"
        "            for (uint r = 0u; r < n_valid; r++) {\n"
        "                uint bad_i = 0u;\n"
        "                if (ln < chunk) {\n"
        "                    float iv = i_app_in[(b_base + r) * nt + (t0 + ln)];\n"
        "                    if (!isfinite(iv)) { bad_i = 1u; iv = 0.0f; }\n"
        "                    tg_io[r][ln] = iv;\n"
        "                }\n"
        "                if (simd_or(bad_i) != 0u && ln == 0u) {\n"
        "                    bat_set_st(st, ST_NONFINITE); tg_ok[r] = 0u;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (ok && tg_ok[ln] != 0u) {\n"
        "            for (uint s = 0u; s < chunk; s++) {\n"
        "                float i_app = shared_i ? i_app_in[t0 + s] : tg_io[ln][s];\n"
        "                float j_n = i_app / jdn, j_p = -i_app / jdp;\n"
        "                float prev_r = 0.0f;\n"
        "                float cm = csn[0][ln], cc = cm;\n"
        "                for (uint k = 0u; k < nr; k++) {\n"
        "                    float cp = (k + 1u < nr) ? csn[k + 1u][ln] : cc;\n"
        "                    float r = 0.0f;\n"
        "                    if (k + 1u < nr) r += lam_n * float(3u * (k + 1u) * (k + 1u)) * (cp - cc);\n"
        "                    if (k > 0u) r -= lam_n * float(3u * k * k) * (cc - cm);\n"
        "                    if (k + 1u == nr) r -= sc_n * j_n;\n"
        "                    prev_r = (r + (k > 0u ? (t_lam_n * float(3u * k * k) * prev_r) : 0.0f)) * thn_id[k][ln];\n"
        "                    rhs_r[k][ln] = prev_r;\n"
        "                    cm = cc; cc = cp;\n"
        "                }\n"
        "                float dcv = prev_r;\n"
        "                float csn_s = csn[nr - 1u][ln] + dcv;\n"
        "                csn[nr - 1u][ln] = csn_s;\n"
        "                for (uint k = nr - 1u; k > 0u; k--) {\n"
        "                    float cpk = (-t_lam_n * float(3u * k * k)) * thn_id[k - 1u][ln];\n"
        "                    dcv = rhs_r[k - 1u][ln] - cpk * dcv;\n"
        "                    csn[k - 1u][ln] += dcv;\n"
        "                }\n"
        "                prev_r = 0.0f;\n"
        "                cm = csp[0][ln]; cc = cm;\n"
        "                for (uint k = 0u; k < nr; k++) {\n"
        "                    float cp = (k + 1u < nr) ? csp[k + 1u][ln] : cc;\n"
        "                    float r = 0.0f;\n"
        "                    if (k + 1u < nr) r += lam_p * float(3u * (k + 1u) * (k + 1u)) * (cp - cc);\n"
        "                    if (k > 0u) r -= lam_p * float(3u * k * k) * (cc - cm);\n"
        "                    if (k + 1u == nr) r -= sc_p * j_p;\n"
        "                    prev_r = (r + (k > 0u ? (t_lam_p * float(3u * k * k) * prev_r) : 0.0f)) * thp_id[k][ln];\n"
        "                    rhs_r[k][ln] = prev_r;\n"
        "                    cm = cc; cc = cp;\n"
        "                }\n"
        "                dcv = prev_r;\n"
        "                float csp_s = csp[nr - 1u][ln] + dcv;\n"
        "                csp[nr - 1u][ln] = csp_s;\n"
        "                for (uint k = nr - 1u; k > 0u; k--) {\n"
        "                    float cpk = (-t_lam_p * float(3u * k * k)) * thp_id[k - 1u][ln];\n"
        "                    dcv = rhs_r[k - 1u][ln] - cpk * dcv;\n"
        "                    csp[k - 1u][ln] += dcv;\n"
        "                }\n"
        "                prev_r = 0.0f;\n"
        "                cm = ce[0][ln]; cc = cm;\n"
        "                float flo = 0.0f;\n"
        "                for (uint i = 0u; i < ne; i++) {\n"
        "                    float cp = (i + 1u < ne) ? ce[i + 1u][ln] : cc;\n"
        "                    float fhi = (i + 1u < ne) ? ((i + 1u < nen) ? fl_nn : ((i + 1u == nen) ? fl_ns : ((i + 1u < nen + nes) ? fl_ss : ((i + 1u == nen + nes) ? fl_sp : fl_pp)))) : 0.0f;\n"
        "                    float r = fhi * (cp - cc) - flo * (cc - cm);\n"
        "                    if (i < nen) r += i_app * src_n_fac;\n"
        "                    else if (i >= nen + nes) r += i_app * src_p_fac;\n"
        "                    prev_r = (r + p.theta * flo * prev_r) * ceid[i][ln];\n"
        "                    rhs_r[i][ln] = prev_r;\n"
        "                    flo = fhi; cm = cc; cc = cp;\n"
        "                }\n"
        "                dcv = prev_r;\n"
        "                float cen = 0.0f, cep = 0.0f;\n"
        "                float cev = ce[ne - 1u][ln] + dcv;\n"
        "                ce[ne - 1u][ln] = cev;\n"
        "                cep += cev;\n"
        "                for (uint i = ne - 1u; i > 0u; i--) {\n"
        "                    uint k = i - 1u;\n"
        "                    float fhi = (i < nen) ? fl_nn : ((i == nen) ? fl_ns : ((i < nen + nes) ? fl_ss : ((i == nen + nes) ? fl_sp : fl_pp)));\n"
        "                    float cpk = (-p.theta * fhi) * ceid[k][ln];\n"
        "                    dcv = rhs_r[k][ln] - cpk * dcv;\n"
        "                    cev = ce[k][ln] + dcv;\n"
        "                    ce[k][ln] = cev;\n"
        "                    if (k < nen) cen += cev;\n"
        "                    else if (k >= nen + nes) cep += cev;\n"
        "                }\n"
        "                cen *= inv_nen; cep *= inv_nep;\n"
        "                if (!isfinite(cen) || !isfinite(cep) || !isfinite(csn_s) || !isfinite(csp_s)) {\n"
        "                    bat_set_st(st, ST_NONFINITE); ok = false; break;\n"
        "                }\n"
        "                float cen_p = cen > 1.0f ? cen : 1.0f;\n"
        "                float cep_p = cep > 1.0f ? cep : 1.0f;\n"
        "                float xs = csn_s / p.cs_nm, ys = csp_s / p.cs_pm;\n"
        "                float xsc = xs < 1.0e-4f ? 1.0e-4f : (xs > 0.9999f ? 0.9999f : xs);\n"
        "                float ysc = ys < 1.0e-4f ? 1.0e-4f : (ys > 0.9999f ? 0.9999f : ys);\n"
        "                float un, dun, up, dup;\n"
        "                ocv_anode(xsc, un, dun); ocv_cathode(ysc, up, dup);\n"
        "                float j0n = j0np * sqrt(cen_p) * sqrt(xsc * (1.0f - xsc));\n"
        "                float j0p = j0pp * sqrt(cep_p) * sqrt(ysc * (1.0f - ysc));\n"
        "                float eta_n = (j_n == 0.0f) ? 0.0f : (rt2 * gpu_asinh_safe(j_n / (2.0f * j0n)));\n"
        "                float eta_p = (j_p == 0.0f) ? 0.0f : (rt2 * gpu_asinh_safe(j_p / (2.0f * j0p)));\n"
        "                float v = (up - un) + (eta_p - eta_n) + cpref * log(cep_p / cen_p) - i_app * rohm;\n"
        "                if (!isfinite(v)) { bat_set_st(st, ST_NONFINITE); ok = false; break; }\n"
        "                tg_io[ln][s] = v;\n"
        "                v_last = v; eta_n_last = eta_n; eta_p_last = eta_p;\n"
        "                if ((p.mask & 16u) != 0u) { ssq_add(sc, ss, v); float av = fabs(v); if (av > pk) pk = av; }\n"
        "            }\n"
        "        }\n"
        "        tg_ok[ln] = ok ? 1u : 0u;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint r = 0u; r < n_valid; r++) {\n"
        "            if (ln < chunk && tg_ok[r] != 0u) {\n"
        "                v_out[(b_base + r) * nt + (t0 + ln)] = tg_io[r][ln];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (in_b && ok) {\n"
        "        float wn = 0.0f, wp = 0.0f;\n"
        "        for (uint k = 0u; k < nr; k++) {\n"
        "            float vk = float(3u * k * k + 3u * k + 1u);\n"
        "            float cn = csn[k][ln], cp = csp[k][ln];\n"
        "            wn += vk * cn; wp += vk * cp;\n"
        "            if ((p.mask & 2u) != 0u) cs_n_out[b * nr + k] = cn;\n"
        "            if ((p.mask & 4u) != 0u) cs_p_out[b * nr + k] = cp;\n"
        "        }\n"
        "        float cet = 0.0f;\n"
        "        for (uint i = 0u; i < ne; i++) {\n"
        "            float ev = ce[i][ln];\n"
        "            cet += ev;\n"
        "            if ((p.mask & 8u) != 0u) ce_out[b * ne + i] = ev;\n"
        "        }\n"
        "        float inv_nr3 = 1.0f / float(nr * nr * nr);\n"
        "        float x_avg = (wn * inv_nr3) / p.cs_nm;\n"
        "        float y_avg = (wp * inv_nr3) / p.cs_pm;\n"
        "        if ((p.mask & 32u) != 0u) {\n"
        "            device float *sr = summary_out + b * 8u;\n"
        "            sr[0] = v_last; sr[1] = csn[nr - 1u][ln] / p.cs_nm; sr[2] = csp[nr - 1u][ln] / p.cs_pm;\n"
        "            sr[3] = x_avg; sr[4] = y_avg; sr[5] = eta_n_last; sr[6] = eta_p_last;\n"
        "            sr[7] = cet / float(ne);\n"
        "        }\n"
        "        if ((p.mask & 16u) != 0u) {\n"
        "            uint loc = b - p.b0;\n"
        "            met_out[loc * 5u + 0u] = v_last;\n"
        "            met_out[loc * 5u + 1u] = x_avg;\n"
        "            met_out[loc * 5u + 2u] = sc;\n"
        "            met_out[loc * 5u + 3u] = ss;\n"
        "            met_out[loc * 5u + 4u] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 2: Single-CB DFN P2D Porous-Electrode (1 Simdgroup = 1 Cell)\n"
        "// -------------------------------------------------------------------\n"
        "static inline void dfn_bv_gpu(float dphi, float c_free, float alpha_s,\n"
        "                              float cs_max, float j0, float rt_f2,\n"
        "                              bool is_cat, thread float &j,\n"
        "                              thread float &dj_dphi, thread float &cs_s) {\n"
        "    float j0_2 = 2.0f * j0;\n"
        "    float c_lo = 1.0e-4f * cs_max, c_hi = 0.9999f * cs_max;\n"
        "    float j_max = alpha_s > 0.0f ? (c_free - c_lo) / alpha_s : 1.0e10f;\n"
        "    float j_min = alpha_s > 0.0f ? (c_free - c_hi) / alpha_s : -1.0e10f;\n"
        "    if (j > j_max) j = j_max;\n"
        "    if (j < j_min) j = j_min;\n"
        "    float dphi_dj = 1.0f;\n"
        "    for (int it = 0; it < 6; it++) {\n"
        "        cs_s = c_free - alpha_s * j;\n"
        "        float s = cs_s / cs_max;\n"
        "        if (s < 1.0e-4f) s = 1.0e-4f;\n"
        "        if (s > 0.9999f) s = 0.9999f;\n"
        "        float u, du;\n"
        "        if (is_cat) ocv_cathode(s, u, du);\n"
        "        else ocv_anode(s, u, du);\n"
        "        float eta = rt_f2 * gpu_asinh_safe(j / j0_2);\n"
        "        float f = (u + eta) - dphi;\n"
        "        dphi_dj = (rt_f2 / hypot_safe(j0_2, j)) - du * (alpha_s / cs_max);\n"
        "        if (!isfinite(dphi_dj) || dphi_dj <= 0.0f) { dphi_dj = 1.0f; break; }\n"
        "        float jn = j - f / dphi_dj;\n"
        "        if (!isfinite(jn)) break;\n"
        "        if (jn > j_max) jn = 0.5f * (j + j_max);\n"
        "        if (jn < j_min) jn = 0.5f * (j + j_min);\n"
        "        j = jn;\n"
        "        if (fabs(f) <= 1.0e-7f) break;\n"
        "    }\n"
        "    cs_s = c_free - alpha_s * j;\n"
        "    dj_dphi = (isfinite(dphi_dj) && dphi_dj > 0.0f) ? (1.0f / dphi_dj) : 0.0f;\n"
        "}\n"
        "\n"
        "#define DEFINE_DFN_KERNEL(KNAME, MAX_NX, MAX_NR, REG_CS) \\\n"
        "kernel void KNAME(device const float *cell_cfg [[buffer(0)]], \\\n"
        "                  device const float *i_app_in [[buffer(1)]], \\\n"
        "                  device float *v_out [[buffer(2)]], \\\n"
        "                  device float *ce_out [[buffer(3)]], \\\n"
        "                  device float *phi_e_out [[buffer(4)]], \\\n"
        "                  device float *phi_s_out [[buffer(5)]], \\\n"
        "                  device float *j_out [[buffer(6)]], \\\n"
        "                  device float *cs_surf_out [[buffer(7)]], \\\n"
        "                  device float *summary_out [[buffer(8)]], \\\n"
        "                  device float *met_out [[buffer(9)]], \\\n"
        "                  device BatStat *st [[buffer(10)]], \\\n"
        "                  constant BatDfnP &p [[buffer(11)]], \\\n"
        "                  uint tgid [[threadgroup_position_in_grid]], \\\n"
        "                  uint tid [[thread_index_in_threadgroup]]) { \\\n"
        "    const uint b = p.b0 + tgid; \\\n"
        "    if (b >= p.b1) return; \\\n"
        "    const uint nn = p.nn, ns = p.ns, np = p.np, nx = nn + ns + np, nr = p.nr, nt = p.nt; \\\n"
        "    const bool shared_i = (p.mask & 1u) != 0u; \\\n"
        "    const bool fixed_it = (p.mask & 2u) != 0u; \\\n"
        "    device const float *cfg = cell_cfg + b * 16u; \\\n"
        "    device const float *i_ptr = shared_i ? i_app_in : (i_app_in + b * nt); \\\n"
        "    uint loc_bad = 0u; \\\n"
        "    if (!shared_i) { \\\n"
        "        for (uint t = tid; t < nt; t += 32u) { \\\n"
        "            if (!isfinite(i_ptr[t])) loc_bad |= ST_NONFINITE; \\\n"
        "        } \\\n"
        "    } \\\n"
        "    if (tid == 0u) { \\\n"
        "        if (!spme_val_cfg_gpu(cfg, p.cs_nm, p.cs_pm, p.dt, nr, nn, ns, np, \\\n"
        "                              p.d_e, p.ke_n, p.ke_s, p.ke_p, st)) { \\\n"
        "            loc_bad |= ST_RANGE; \\\n"
        "        } \\\n"
        "    } \\\n"
        "    if (loc_bad != 0u) bat_set_st(st, loc_bad); \\\n"
        "    uint any_bad = simd_or(loc_bad) | simd_broadcast(bat_has_err(st) ? 1u : 0u, 0); \\\n"
        "    if (any_bad != 0u) return; \\\n"
        "    threadgroup float s_thn_cp[MAX_NR], s_thn_id[MAX_NR], s_thp_cp[MAX_NR], s_thp_id[MAX_NR]; \\\n"
        "    threadgroup float s_gi_n[MAX_NR], s_gi_p[MAX_NR]; \\\n"
        "    threadgroup float s_ce[MAX_NX], s_cep[MAX_NX], s_cer[MAX_NX]; \\\n"
        "    threadgroup float s_cesub[MAX_NX], s_cecp[MAX_NX], s_ceid[MAX_NX], s_cecap[MAX_NX]; \\\n"
        "    threadgroup float s_cefl[MAX_NX], s_kefl[MAX_NX], s_gsfl[MAX_NX]; \\\n"
        "    threadgroup float s_phis[MAX_NX], s_phie[MAX_NX], s_j[MAX_NX], s_dj[MAX_NX], s_css[MAX_NX]; \\\n"
        "    threadgroup float s_csf_surf[MAX_NX]; \\\n"
        "    threadgroup float s_ls[MAX_NX], s_le[MAX_NX], s_us[MAX_NX], s_ue[MAX_NX]; \\\n"
        "    threadgroup float s_d00[MAX_NX], s_d01[MAX_NX], s_d10[MAX_NX], s_d11[MAX_NX]; \\\n"
        "    threadgroup float s_r0[MAX_NX], s_r1[MAX_NX], s_dx0[MAX_NX], s_dx1[MAX_NX]; \\\n"
        "    threadgroup float s_cs_mem[REG_CS ? 1 : (MAX_NX * MAX_NR)]; \\\n"
        "    threadgroup float s_csf_mem[REG_CS ? 1 : (MAX_NX * MAX_NR)]; \\\n"
        "    threadgroup float s_scalars[8]; \\\n"
        "    float cs_reg[REG_CS ? MAX_NR : 1]; \\\n"
        "    float csf_reg[REG_CS ? MAX_NR : 1]; \\\n"
        "    const float cs_n0 = cfg[0], cs_p0 = cfg[1], ce0 = cfg[2], temp = cfg[3]; \\\n"
        "    const float r_pn = cfg[4], r_pp = cfg[5], d_sn = cfg[6], d_sp = cfg[7]; \\\n"
        "    const float k_n = cfg[8], k_p = cfg[9], l_n = cfg[10], l_s = cfg[11]; \\\n"
        "    const float l_p = cfg[12], eps_sn = cfg[13], eps_sp = cfg[14], r_contact = cfg[15]; \\\n"
        "    const float sig_n = p.sig_n_raw * pow(eps_sn, 1.5f); \\\n"
        "    const float sig_p = p.sig_p_raw * pow(eps_sp, 1.5f); \\\n"
        "    const float dr_n = r_pn / float(nr), dr_p = r_pp / float(nr); \\\n"
        "    const float lam_n = (d_sn * p.dt) / (dr_n * dr_n); \\\n"
        "    const float lam_p = (d_sp * p.dt) / (dr_p * dr_p); \\\n"
        "    const float an = 3.0f * eps_sn / r_pn, ap = 3.0f * eps_sp / r_pp; \\\n"
        "    const float nr3 = float(nr * nr * nr); \\\n"
        "    const float sc_n = 3.0f * nr3 * p.dt / r_pn, sc_p = 3.0f * nr3 * p.dt / r_pp; \\\n"
        "    const float rt2 = (2.0f * BAT_R * temp) / BAT_F; \\\n"
        "    const float kd_ratio = rt2 * (1.0f - p.tp); \\\n"
        "    const float dx_n = l_n / float(nn), dx_s = l_s / float(ns), dx_p = l_p / float(np); \\\n"
        "    const float g_tab_n = (2.0f * sig_n) / dx_n; \\\n"
        "    const float g_solid_n = sig_n / dx_n, g_solid_p = sig_p / dx_p; \\\n"
        "    uint pre_bad = 0u; \\\n"
        "    if (tid == 0u) { \\\n"
        "        if (!isfinite(g_tab_n) || g_tab_n <= 0.0f || !isfinite(g_solid_p) || g_solid_p <= 0.0f) pre_bad = ST_RANGE; \\\n"
        "        float pn = 0.0f, pp = 0.0f; \\\n"
        "        for (uint k = 0u; k < nr && pre_bad == 0u; k++) { \\\n"
        "            float vk = float(3u * k * k + 3u * k + 1u); \\\n"
        "            float alo = k > 0u ? float(3u * k * k) : 0.0f; \\\n"
        "            float ahi = (k + 1u < nr) ? float(3u * (k + 1u) * (k + 1u)) : 0.0f; \\\n"
        "            float dn = (vk + lam_n * (alo + ahi)) + lam_n * alo * pn; \\\n"
        "            float dp = (vk + lam_p * (alo + ahi)) + lam_p * alo * pp; \\\n"
        "            if (!isfinite(dn) || dn <= 0.0f || !isfinite(dp) || dp <= 0.0f) { pre_bad = ST_RANGE; break; } \\\n"
        "            s_thn_id[k] = 1.0f / dn; pn = (-lam_n * ahi) * s_thn_id[k]; s_thn_cp[k] = pn; \\\n"
        "            s_thp_id[k] = 1.0f / dp; pp = (-lam_p * ahi) * s_thp_id[k]; s_thp_cp[k] = pp; \\\n"
        "        } \\\n"
        "        if (pre_bad == 0u) { \\\n"
        "            for (uint k = 0u; k < nr; k++) { s_gi_n[k] = 0.0f; s_gi_p[k] = 0.0f; } \\\n"
        "            s_gi_n[nr - 1u] = sc_n * s_thn_id[nr - 1u]; \\\n"
        "            s_gi_p[nr - 1u] = sc_p * s_thp_id[nr - 1u]; \\\n"
        "            for (uint k = nr - 1u; k > 0u; k--) { \\\n"
        "                s_gi_n[k - 1u] = -s_thn_cp[k - 1u] * s_gi_n[k]; \\\n"
        "                s_gi_p[k - 1u] = -s_thp_cp[k - 1u] * s_gi_p[k]; \\\n"
        "            } \\\n"
        "            float salt0 = 0.0f; \\\n"
        "            for (uint i = 0u; i < nx; i++) { \\\n"
        "                float ei = i < nn ? p.een : (i < nn + ns ? p.ees : p.eep); \\\n"
        "                float di = i < nn ? dx_n : (i < nn + ns ? dx_s : dx_p); \\\n"
        "                s_cecap[i] = ei * di / p.dt; s_ce[i] = ce0; salt0 += ei * di * ce0; \\\n"
        "            } \\\n"
        "            s_scalars[0] = salt0; \\\n"
        "            for (uint i = 0u; i + 1u < nx; i++) { \\\n"
        "                float d0 = i < nn ? p.de_n : (i < nn + ns ? p.de_s : p.de_p); \\\n"
        "                float d1 = (i + 1u) < nn ? p.de_n : ((i + 1u) < nn + ns ? p.de_s : p.de_p); \\\n"
        "                float k0 = i < nn ? p.ke_n : (i < nn + ns ? p.ke_s : p.ke_p); \\\n"
        "                float k1 = (i + 1u) < nn ? p.ke_n : ((i + 1u) < nn + ns ? p.ke_s : p.ke_p); \\\n"
        "                float dx0 = i < nn ? dx_n : (i < nn + ns ? dx_s : dx_p); \\\n"
        "                float dx1 = (i + 1u) < nn ? dx_n : ((i + 1u) < nn + ns ? dx_s : dx_p); \\\n"
        "                s_cefl[i] = 1.0f / (0.5f * (dx0 / d0 + dx1 / d1)); \\\n"
        "                s_kefl[i] = 1.0f / (0.5f * (dx0 / k0 + dx1 / k1)); \\\n"
        "                s_gsfl[i] = (i + 1u < nn) ? g_solid_n : (i >= nn + ns ? g_solid_p : 0.0f); \\\n"
        "            } \\\n"
        "            s_cefl[nx - 1u] = 0.0f; s_kefl[nx - 1u] = 0.0f; s_gsfl[nx - 1u] = 0.0f; \\\n"
        "            float pe = 0.0f; \\\n"
        "            for (uint i = 0u; i < nx; i++) { \\\n"
        "                float flo = i > 0u ? s_cefl[i - 1u] : 0.0f, fhi = s_cefl[i]; \\\n"
        "                float sub = -flo; \\\n"
        "                float den = (s_cecap[i] + flo + fhi) - sub * pe; \\\n"
        "                if (!isfinite(den) || den <= 0.0f) { pre_bad = ST_RANGE; break; } \\\n"
        "                s_cesub[i] = sub; s_ceid[i] = 1.0f / den; pe = (-fhi) * s_ceid[i]; s_cecp[i] = pe; \\\n"
        "            } \\\n"
        "        } \\\n"
        "        if (pre_bad != 0u) bat_set_st(st, pre_bad); \\\n"
        "    } \\\n"
        "    if (simd_broadcast(pre_bad, 0) != 0u) return; \\\n"
        "    float u_n0, du_n0, u_p0, du_p0; \\\n"
        "    ocv_anode(cs_n0 / p.cs_nm, u_n0, du_n0); \\\n"
        "    ocv_cathode(cs_p0 / p.cs_pm, u_p0, du_p0); \\\n"
        "    for (uint i = tid; i < nx; i += 32u) { \\\n"
        "        if (i < nn) { \\\n"
        "            for (uint k = 0u; k < nr; k++) { if (REG_CS) cs_reg[k] = cs_n0; else s_cs_mem[i * nr + k] = cs_n0; } \\\n"
        "            s_phis[i] = 0.0f; s_phie[i] = -u_n0; s_css[i] = cs_n0; \\\n"
        "        } else if (i >= nn + ns) { \\\n"
        "            for (uint k = 0u; k < nr; k++) { if (REG_CS) cs_reg[k] = cs_p0; else s_cs_mem[i * nr + k] = cs_p0; } \\\n"
        "            s_phis[i] = u_p0 - u_n0; s_phie[i] = -u_n0; s_css[i] = cs_p0; \\\n"
        "        } else { \\\n"
        "            for (uint k = 0u; k < nr; k++) { if (REG_CS) cs_reg[k] = 0.0f; else s_cs_mem[i * nr + k] = 0.0f; } \\\n"
        "            s_phis[i] = 0.0f; s_phie[i] = -u_n0; s_css[i] = 0.0f; \\\n"
        "        } \\\n"
        "        s_j[i] = 0.0f; \\\n"
        "    } \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "    const float alpha_n = s_gi_n[nr - 1u], alpha_p = s_gi_p[nr - 1u]; \\\n"
        "    const float j0np = k_n * p.cs_nm, j0pp = k_p * p.cs_pm; \\\n"
        "    const float aFdx_n = an * BAT_F * dx_n, aFdx_p = ap * BAT_F * dx_p; \\\n"
        "    const float om_tp_an = (1.0f - p.tp) * an * dx_n, om_tp_ap = (1.0f - p.tp) * ap * dx_p; \\\n"
        "    float v_last = u_p0 - u_n0, max_res_last = 0.0f; \\\n"
        "    float sc = 0.0f, ss = 0.0f, pk = 0.0f; \\\n"
        "    uint total_it = 0u, max_it_b = 0u; \\\n"
        "    for (uint t = 0u; t < nt; t++) { \\\n"
        "        float i_app = i_ptr[t]; \\\n"
        "        for (uint i = tid; i < nx; i += 32u) { \\\n"
        "            s_cep[i] = s_ce[i]; \\\n"
        "            if (i < nn || i >= nn + ns) { \\\n"
        "                bool is_n = (i < nn); \\\n"
        "                float lam = is_n ? lam_n : lam_p; \\\n"
        "                float r0v = (REG_CS ? cs_reg[0] : s_cs_mem[i * nr + 0u]); \\\n"
        "                float prev_c = r0v * (is_n ? s_thn_id[0] : s_thp_id[0]); \\\n"
        "                if (REG_CS) csf_reg[0] = prev_c; else s_csf_mem[i * nr + 0u] = prev_c; \\\n"
        "                for (uint k = 1u; k < nr; k++) { \\\n"
        "                    float vk = float(3u * k * k + 3u * k + 1u); \\\n"
        "                    float ck = REG_CS ? cs_reg[k] : s_cs_mem[i * nr + k]; \\\n"
        "                    float id = is_n ? s_thn_id[k] : s_thp_id[k]; \\\n"
        "                    prev_c = (vk * ck + lam * float(3u * k * k) * prev_c) * id; \\\n"
        "                    if (REG_CS) csf_reg[k] = prev_c; else s_csf_mem[i * nr + k] = prev_c; \\\n"
        "                } \\\n"
        "                for (uint k = nr - 1u; k > 0u; k--) { \\\n"
        "                    float cp = is_n ? s_thn_cp[k - 1u] : s_thp_cp[k - 1u]; \\\n"
        "                    if (REG_CS) csf_reg[k - 1u] -= cp * csf_reg[k]; \\\n"
        "                    else s_csf_mem[i * nr + (k - 1u)] -= cp * s_csf_mem[i * nr + k]; \\\n"
        "                } \\\n"
        "                s_csf_surf[i] = REG_CS ? csf_reg[nr - 1u] : s_csf_mem[i * nr + (nr - 1u)]; \\\n"
        "            } else { \\\n"
        "                s_csf_surf[i] = 0.0f; \\\n"
        "            } \\\n"
        "        } \\\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "        uint it_used = 0u; \\\n"
        "        uint step_bad = 0u; \\\n"
        "        for (uint nwt = 0u; nwt < p.max_nwt; nwt++) { \\\n"
        "            it_used = nwt + 1u; \\\n"
        "            uint nf_bad = 0u; \\\n"
        "            for (uint i = tid; i < nx; i += 32u) { \\\n"
        "                if (!isfinite(s_ce[i]) || !isfinite(s_css[i]) || !isfinite(s_phis[i]) || !isfinite(s_phie[i])) { \\\n"
        "                    nf_bad = ST_NONFINITE; continue; \\\n"
        "                } \\\n"
        "                if (i < nn) { \\\n"
        "                    float ce_p = s_ce[i] > 1.0f ? s_ce[i] : 1.0f; \\\n"
        "                    float se = clamp(s_css[i] / p.cs_nm, 1.0e-4f, 0.9999f); \\\n"
        "                    float j0 = j0np * sqrt(ce_p) * sqrt(se * (1.0f - se)); \\\n"
        "                    float jv = s_j[i], djv, csv; \\\n"
        "                    dfn_bv_gpu(s_phis[i] - s_phie[i], s_csf_surf[i], alpha_n, p.cs_nm, j0, rt2, false, jv, djv, csv); \\\n"
        "                    s_j[i] = jv; s_dj[i] = djv; s_css[i] = csv; \\\n"
        "                } else if (i >= nn + ns) { \\\n"
        "                    float ce_p = s_ce[i] > 1.0f ? s_ce[i] : 1.0f; \\\n"
        "                    float se = clamp(s_css[i] / p.cs_pm, 1.0e-4f, 0.9999f); \\\n"
        "                    float j0 = j0pp * sqrt(ce_p) * sqrt(se * (1.0f - se)); \\\n"
        "                    float jv = s_j[i], djv, csv; \\\n"
        "                    dfn_bv_gpu(s_phis[i] - s_phie[i], s_csf_surf[i], alpha_p, p.cs_pm, j0, rt2, true, jv, djv, csv); \\\n"
        "                    s_j[i] = jv; s_dj[i] = djv; s_css[i] = csv; \\\n"
        "                } else { \\\n"
        "                    s_j[i] = 0.0f; s_dj[i] = 0.0f; s_css[i] = 0.0f; \\\n"
        "                } \\\n"
        "            } \\\n"
        "            step_bad = simd_or(nf_bad); \\\n"
        "            if (step_bad != 0u) { if (tid == 0u) bat_set_st(st, ST_NONFINITE); break; } \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            float loc_res = 0.0f; \\\n"
        "            for (uint i = tid; i < nx; i += 32u) { \\\n"
        "                float gls = i > 0u ? s_gsfl[i - 1u] : 0.0f, gus = s_gsfl[i]; \\\n"
        "                float gle = i > 0u ? s_kefl[i - 1u] : 0.0f, gue = s_kefl[i]; \\\n"
        "                float fs = 0.0f, fe = 0.0f; \\\n"
        "                float ce_i = s_ce[i] > 1.0f ? s_ce[i] : 1.0f; \\\n"
        "                if (i > 0u) { \\\n"
        "                    float ce_m = s_ce[i - 1u] > 1.0f ? s_ce[i - 1u] : 1.0f; \\\n"
        "                    fe += gle * ((s_phie[i] - s_phie[i - 1u]) - kd_ratio * log(ce_i / ce_m)); \\\n"
        "                } \\\n"
        "                if (i + 1u < nx) { \\\n"
        "                    float ce_p = s_ce[i + 1u] > 1.0f ? s_ce[i + 1u] : 1.0f; \\\n"
        "                    fe += gue * ((s_phie[i] - s_phie[i + 1u]) - kd_ratio * log(ce_i / ce_p)); \\\n"
        "                } \\\n"
        "                if (i < nn) { \\\n"
        "                    float tc = i == 0u ? g_tab_n : 0.0f; \\\n"
        "                    fs = tc * s_phis[i]; \\\n"
        "                    if (i > 0u) fs += gls * (s_phis[i] - s_phis[i - 1u]); \\\n"
        "                    if (i + 1u < nn) fs += gus * (s_phis[i] - s_phis[i + 1u]); \\\n"
        "                    float src = aFdx_n * s_j[i], dsrc = aFdx_n * s_dj[i]; \\\n"
        "                    fs += src; fe -= src; \\\n"
        "                    s_ls[i] = -gls; s_us[i] = -gus; s_le[i] = -gle; s_ue[i] = -gue; \\\n"
        "                    s_d00[i] = tc + gls + gus + dsrc; s_d01[i] = -dsrc; \\\n"
        "                    s_d10[i] = -dsrc; s_d11[i] = gle + gue + dsrc; \\\n"
        "                } else if (i >= nn + ns) { \\\n"
        "                    if (i > nn + ns) fs += gls * (s_phis[i] - s_phis[i - 1u]); \\\n"
        "                    if (i + 1u < nx) fs += gus * (s_phis[i] - s_phis[i + 1u]); \\\n"
        "                    if (i + 1u == nx) fs += i_app; \\\n"
        "                    float src = aFdx_p * s_j[i], dsrc = aFdx_p * s_dj[i]; \\\n"
        "                    fs += src; fe -= src; \\\n"
        "                    s_ls[i] = -gls; s_us[i] = -gus; s_le[i] = -gle; s_ue[i] = -gue; \\\n"
        "                    s_d00[i] = gls + gus + dsrc; s_d01[i] = -dsrc; \\\n"
        "                    s_d10[i] = -dsrc; s_d11[i] = gle + gue + dsrc; \\\n"
        "                } else { \\\n"
        "                    s_ls[i] = 0.0f; s_us[i] = 0.0f; s_le[i] = -gle; s_ue[i] = -gue; \\\n"
        "                    s_d00[i] = 1.0f; s_d01[i] = 0.0f; s_d10[i] = 0.0f; s_d11[i] = gle + gue; \\\n"
        "                } \\\n"
        "                s_r0[i] = -fs; s_r1[i] = -fe; \\\n"
        "                float m = fabs(fs) > fabs(fe) ? fabs(fs) : fabs(fe); \\\n"
        "                if (m > loc_res) loc_res = m; \\\n"
        "            } \\\n"
        "            float res_norm = simd_max(loc_res); \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            uint bt_bad = 0u; \\\n"
        "            if (tid == 0u) { \\\n"
        "                float c00[MAX_NX], c01[MAX_NX], c10[MAX_NX], c11[MAX_NX], y0[MAX_NX], y1[MAX_NX]; \\\n"
        "                for (uint i = 0u; i < nx; i++) { \\\n"
        "                    float m00 = s_d00[i], m01 = s_d01[i], m10 = s_d10[i], m11 = s_d11[i]; \\\n"
        "                    float b0v = s_r0[i], b1v = s_r1[i]; \\\n"
        "                    if (i > 0u) { \\\n"
        "                        float l0 = s_ls[i], l1 = s_le[i]; \\\n"
        "                        m00 -= l0 * c00[i - 1u]; m01 -= l0 * c01[i - 1u]; \\\n"
        "                        m10 -= l1 * c10[i - 1u]; m11 -= l1 * c11[i - 1u]; \\\n"
        "                        b0v -= l0 * y0[i - 1u]; b1v -= l1 * y1[i - 1u]; \\\n"
        "                    } \\\n"
        "                    float det = m00 * m11 - m01 * m10; \\\n"
        "                    if (!isfinite(det) || fabs(det) < 1.0e-30f) { bt_bad = ST_RANGE; break; } \\\n"
        "                    float iv00 = m11 / det, iv01 = -m01 / det, iv10 = -m10 / det, iv11 = m00 / det; \\\n"
        "                    y0[i] = iv00 * b0v + iv01 * b1v; y1[i] = iv10 * b0v + iv11 * b1v; \\\n"
        "                    float u0 = s_us[i], u1 = s_ue[i]; \\\n"
        "                    c00[i] = iv00 * u0; c01[i] = iv01 * u1; c10[i] = iv10 * u0; c11[i] = iv11 * u1; \\\n"
        "                } \\\n"
        "                if (bt_bad == 0u) { \\\n"
        "                    s_dx0[nx - 1u] = y0[nx - 1u]; s_dx1[nx - 1u] = y1[nx - 1u]; \\\n"
        "                    for (uint i = nx - 1u; i > 0u; i--) { \\\n"
        "                        uint k = i - 1u; \\\n"
        "                        s_dx0[k] = y0[k] - c00[k] * s_dx0[i] - c01[k] * s_dx1[i]; \\\n"
        "                        s_dx1[k] = y1[k] - c10[k] * s_dx0[i] - c11[k] * s_dx1[i]; \\\n"
        "                    } \\\n"
        "                } else { bat_set_st(st, bt_bad); } \\\n"
        "            } \\\n"
        "            step_bad = simd_broadcast(bt_bad, 0); \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            if (step_bad != 0u) break; \\\n"
        "            float loc_dp = 0.0f; \\\n"
        "            for (uint i = tid; i < nx; i += 32u) { \\\n"
        "                float a0 = fabs(s_dx0[i]), a1 = fabs(s_dx1[i]); \\\n"
        "                if (a0 > loc_dp) loc_dp = a0; if (a1 > loc_dp) loc_dp = a1; \\\n"
        "            } \\\n"
        "            float max_dp = simd_max(loc_dp); \\\n"
        "            float damp = max_dp > 0.25f ? (0.25f / max_dp) : 1.0f; \\\n"
        "            for (uint i = tid; i < nx; i += 32u) { \\\n"
        "                if (i < nn || i >= nn + ns) s_phis[i] += damp * s_dx0[i]; \\\n"
        "                s_phie[i] += damp * s_dx1[i]; \\\n"
        "            } \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            for (uint i = tid; i < nx; i += 32u) { \\\n"
        "                if (i < nn) { \\\n"
        "                    float ce_p = s_ce[i] > 1.0f ? s_ce[i] : 1.0f; \\\n"
        "                    float se = clamp(s_css[i] / p.cs_nm, 1.0e-4f, 0.9999f); \\\n"
        "                    float j0 = j0np * sqrt(ce_p) * sqrt(se * (1.0f - se)); \\\n"
        "                    float jv = s_j[i], djv, csv; \\\n"
        "                    dfn_bv_gpu(s_phis[i] - s_phie[i], s_csf_surf[i], alpha_n, p.cs_nm, j0, rt2, false, jv, djv, csv); \\\n"
        "                    s_j[i] = jv; s_dj[i] = djv; s_css[i] = csv; \\\n"
        "                    s_cer[i] = s_cecap[i] * s_cep[i] + om_tp_an * jv; \\\n"
        "                } else if (i >= nn + ns) { \\\n"
        "                    float ce_p = s_ce[i] > 1.0f ? s_ce[i] : 1.0f; \\\n"
        "                    float se = clamp(s_css[i] / p.cs_pm, 1.0e-4f, 0.9999f); \\\n"
        "                    float j0 = j0pp * sqrt(ce_p) * sqrt(se * (1.0f - se)); \\\n"
        "                    float jv = s_j[i], djv, csv; \\\n"
        "                    dfn_bv_gpu(s_phis[i] - s_phie[i], s_csf_surf[i], alpha_p, p.cs_pm, j0, rt2, true, jv, djv, csv); \\\n"
        "                    s_j[i] = jv; s_dj[i] = djv; s_css[i] = csv; \\\n"
        "                    s_cer[i] = s_cecap[i] * s_cep[i] + om_tp_ap * jv; \\\n"
        "                } else { \\\n"
        "                    s_cer[i] = s_cecap[i] * s_cep[i]; \\\n"
        "                } \\\n"
        "            } \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            if (tid == 0u) { \\\n"
        "                s_cer[0] *= s_ceid[0]; \\\n"
        "                for (uint i = 1u; i < nx; i++) s_cer[i] = (s_cer[i] - s_cesub[i] * s_cer[i - 1u]) * s_ceid[i]; \\\n"
        "                for (uint i = nx - 1u; i > 0u; i--) s_cer[i - 1u] -= s_cecp[i - 1u] * s_cer[i]; \\\n"
        "            } \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            float loc_dce = 0.0f; \\\n"
        "            for (uint i = tid; i < nx; i += 32u) { \\\n"
        "                float dc = fabs(s_cer[i] - s_ce[i]) / ce0; \\\n"
        "                if (dc > loc_dce) loc_dce = dc; \\\n"
        "                s_ce[i] = s_cer[i]; \\\n"
        "            } \\\n"
        "            float max_dce = simd_max(loc_dce); \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            max_res_last = res_norm; \\\n"
        "            float sc_r = fabs(i_app) > 1.0f ? fabs(i_app) : 1.0f; \\\n"
        "            if (!fixed_it && nwt >= 1u && max_dp <= p.tol && max_dce <= p.tol && (res_norm / sc_r) <= p.tol) break; \\\n"
        "        } \\\n"
        "        if (step_bad != 0u) return; \\\n"
        "        total_it += it_used; \\\n"
        "        if (it_used > max_it_b) max_it_b = it_used; \\\n"
        "        for (uint i = tid; i < nx; i += 32u) { \\\n"
        "            if (i < nn || i >= nn + ns) { \\\n"
        "                bool is_n = (i < nn); \\\n"
        "                float ji = s_j[i]; \\\n"
        "                for (uint k = 0u; k < nr; k++) { \\\n"
        "                    float gv = is_n ? s_gi_n[k] : s_gi_p[k]; \\\n"
        "                    if (REG_CS) cs_reg[k] = csf_reg[k] - ji * gv; \\\n"
        "                    else s_cs_mem[i * nr + k] = s_csf_mem[i * nr + k] - ji * gv; \\\n"
        "                } \\\n"
        "                s_css[i] = REG_CS ? cs_reg[nr - 1u] : s_cs_mem[i * nr + (nr - 1u)]; \\\n"
        "            } \\\n"
        "        } \\\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "        float v = s_phis[nx - 1u] - (0.5f * dx_p / sig_p) * i_app - i_app * r_contact; \\\n"
        "        uint vbad = simd_broadcast(isfinite(v) ? 0u : ST_NONFINITE, 0); \\\n"
        "        if (vbad != 0u) { if (tid == 0u) bat_set_st(st, ST_NONFINITE); return; } \\\n"
        "        if (tid == 0u) { \\\n"
        "            v_out[b * nt + t] = v; \\\n"
        "            v_last = v; \\\n"
        "            if ((p.mask & 128u) != 0u) { ssq_add(sc, ss, v); float av = fabs(v); if (av > pk) pk = av; } \\\n"
        "        } \\\n"
        "    } \\\n"
        "    uint fin_bad = 0u; \\\n"
        "    for (uint i = tid; i < nx; i += 32u) { \\\n"
        "        if (!isfinite(s_ce[i]) || !isfinite(s_phie[i]) || !isfinite(s_phis[i]) || \\\n"
        "            !isfinite(s_j[i]) || !isfinite(s_css[i])) fin_bad = ST_NONFINITE; \\\n"
        "    } \\\n"
        "    if (simd_or(fin_bad) != 0u) { if (tid == 0u) bat_set_st(st, ST_NONFINITE); return; } \\\n"
        "    float qn = 0.0f, qp = 0.0f, sfin = 0.0f, xns = 0.0f, yps = 0.0f; \\\n"
        "    float inv_nr3 = 1.0f / nr3; \\\n"
        "    for (uint i = tid; i < nx; i += 32u) { \\\n"
        "        if ((p.mask & 4u) != 0u) ce_out[b * nx + i] = s_ce[i]; \\\n"
        "        if ((p.mask & 8u) != 0u) phi_e_out[b * nx + i] = s_phie[i]; \\\n"
        "        if ((p.mask & 16u) != 0u) phi_s_out[b * nx + i] = s_phis[i]; \\\n"
        "        if ((p.mask & 32u) != 0u) j_out[b * nx + i] = s_j[i]; \\\n"
        "        if ((p.mask & 64u) != 0u) cs_surf_out[b * nx + i] = s_css[i]; \\\n"
        "        float ei = i < nn ? p.een : (i < nn + ns ? p.ees : p.eep); \\\n"
        "        float di = i < nn ? dx_n : (i < nn + ns ? dx_s : dx_p); \\\n"
        "        sfin += ei * di * s_ce[i]; \\\n"
        "        if (i < nn) { \\\n"
        "            qn += aFdx_n * s_j[i]; \\\n"
        "            float wn = 0.0f; \\\n"
        "            for (uint k = 0u; k < nr; k++) wn += float(3u * k * k + 3u * k + 1u) * (REG_CS ? cs_reg[k] : s_cs_mem[i * nr + k]); \\\n"
        "            xns += (wn * inv_nr3) / p.cs_nm; \\\n"
        "        } else if (i >= nn + ns) { \\\n"
        "            qp += aFdx_p * s_j[i]; \\\n"
        "            float wp = 0.0f; \\\n"
        "            for (uint k = 0u; k < nr; k++) wp += float(3u * k * k + 3u * k + 1u) * (REG_CS ? cs_reg[k] : s_cs_mem[i * nr + k]); \\\n"
        "            yps += (wp * inv_nr3) / p.cs_pm; \\\n"
        "        } \\\n"
        "    } \\\n"
        "    qn = simd_sum(qn); qp = simd_sum(qp); sfin = simd_sum(sfin); \\\n"
        "    xns = simd_sum(xns); yps = simd_sum(yps); \\\n"
        "    if (tid == 0u) { \\\n"
        "        bat_max_it(st, max_it_b); \\\n"
        "        float il = i_ptr[nt - 1u]; \\\n"
        "        float iden = fabs(il) > 1.0f ? fabs(il) : 1.0f; \\\n"
        "        float ce_err = (sfin - s_scalars[0]) / s_scalars[0]; \\\n"
        "        if ((p.mask & 256u) != 0u) { \\\n"
        "            device float *sr = summary_out + b * 8u; \\\n"
        "            sr[0] = v_last; sr[1] = (qn - il) / iden; sr[2] = (qp + il) / iden; \\\n"
        "            sr[3] = ce_err; sr[4] = xns / float(nn); sr[5] = yps / float(np); \\\n"
        "            sr[6] = max_res_last; sr[7] = float(total_it) / float(nt); \\\n"
        "        } \\\n"
        "        if ((p.mask & 128u) != 0u) { \\\n"
        "            uint loc = b - p.b0; \\\n"
        "            met_out[loc * 5u + 0u] = v_last; \\\n"
        "            met_out[loc * 5u + 1u] = fabs(ce_err); \\\n"
        "            met_out[loc * 5u + 2u] = sc; \\\n"
        "            met_out[loc * 5u + 3u] = ss; \\\n"
        "            met_out[loc * 5u + 4u] = pk; \\\n"
        "        } \\\n"
        "    } \\\n"
        "}\n"
        "DEFINE_DFN_KERNEL(k_dfn_gen, 64, 16, 0)\n"
        "\n"
        "// Zero-barrier 5-step simd_shuffle PCR DFN P2D kernel (1 SG = 1 cell, Nx <= 32, Nr <= 8)\n"
        "// 1,216 B threadgroup SRAM (max GPU occupancy), 2x2 Block-PCR + Scalar-PCR in registers\n"
        "kernel void k_dfn_fast(device const float *cell_cfg [[buffer(0)]],\n"
        "                       device const float *i_app_in [[buffer(1)]],\n"
        "                       device float *v_out [[buffer(2)]],\n"
        "                       device float *ce_out [[buffer(3)]],\n"
        "                       device float *phi_e_out [[buffer(4)]],\n"
        "                       device float *phi_s_out [[buffer(5)]],\n"
        "                       device float *j_out [[buffer(6)]],\n"
        "                       device float *cs_surf_out [[buffer(7)]],\n"
        "                       device float *summary_out [[buffer(8)]],\n"
        "                       device float *met_out [[buffer(9)]],\n"
        "                       device BatStat *st [[buffer(10)]],\n"
        "                       constant BatDfnP &p [[buffer(11)]],\n"
        "                       uint tgid [[threadgroup_position_in_grid]],\n"
        "                       uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint b = p.b0 + tgid;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint nn = p.nn, ns = p.ns, np = p.np, nx = nn + ns + np, nr = p.nr, nt = p.nt;\n"
        "    const bool active = (tid < nx);\n"
        "    const bool is_n = (tid < nn);\n"
        "    const bool is_p = (tid >= nn + ns && tid < nx);\n"
        "    const bool shared_i = (p.mask & 1u) != 0u;\n"
        "    const bool fixed_it = (p.mask & 2u) != 0u;\n"
        "    device const float *cfg = cell_cfg + b * 16u;\n"
        "    device const float *i_ptr = shared_i ? i_app_in : (i_app_in + b * nt);\n"
        "    uint loc_bad = 0u;\n"
        "    if (!shared_i) {\n"
        "        for (uint t = tid; t < nt; t += 32u) {\n"
        "            if (!isfinite(i_ptr[t])) loc_bad |= ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (!spme_val_cfg_gpu(cfg, p.cs_nm, p.cs_pm, p.dt, nr, nn, ns, np,\n"
        "                              p.d_e, p.ke_n, p.ke_s, p.ke_p, st)) {\n"
        "            loc_bad |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (loc_bad != 0u) bat_set_st(st, loc_bad);\n"
        "    uint any_bad = simd_or(loc_bad) | simd_broadcast(bat_has_err(st) ? 1u : 0u, 0);\n"
        "    if (any_bad != 0u) return;\n"
        "    threadgroup float s_cs[8][32];\n"
        "    threadgroup float s_thn_cp[8], s_thn_id[8], s_thp_cp[8], s_thp_id[8];\n"
        "    threadgroup float s_gi_n[8], s_gi_p[8];\n"
        "    const float cs_n0 = cfg[0], cs_p0 = cfg[1], ce0 = cfg[2], temp = cfg[3];\n"
        "    const float r_pn = cfg[4], r_pp = cfg[5], d_sn = cfg[6], d_sp = cfg[7];\n"
        "    const float k_n = cfg[8], k_p = cfg[9], l_n = cfg[10], l_s = cfg[11];\n"
        "    const float l_p = cfg[12], eps_sn = cfg[13], eps_sp = cfg[14], r_contact = cfg[15];\n"
        "    const float sig_n = p.sig_n_raw * pow(eps_sn, 1.5f);\n"
        "    const float sig_p = p.sig_p_raw * pow(eps_sp, 1.5f);\n"
        "    const float dr_n = r_pn / float(nr), dr_p = r_pp / float(nr);\n"
        "    const float lam_n = (d_sn * p.dt) / (dr_n * dr_n);\n"
        "    const float lam_p = (d_sp * p.dt) / (dr_p * dr_p);\n"
        "    const float an = 3.0f * eps_sn / r_pn, ap = 3.0f * eps_sp / r_pp;\n"
        "    const float nr3 = float(nr * nr * nr);\n"
        "    const float sc_n = 3.0f * nr3 * p.dt / r_pn, sc_p = 3.0f * nr3 * p.dt / r_pp;\n"
        "    const float rt2 = (2.0f * BAT_R * temp) / BAT_F;\n"
        "    const float kd_ratio = rt2 * (1.0f - p.tp);\n"
        "    const float dx_n = l_n / float(nn), dx_s = l_s / float(ns), dx_p = l_p / float(np);\n"
        "    const float g_tab_n = (2.0f * sig_n) / dx_n;\n"
        "    const float g_solid_n = sig_n / dx_n, g_solid_p = sig_p / dx_p;\n"
        "    uint pre_bad = 0u;\n"
        "    if (tid == 0u) {\n"
        "        if (!isfinite(g_tab_n) || g_tab_n <= 0.0f || !isfinite(g_solid_p) || g_solid_p <= 0.0f) pre_bad = ST_RANGE;\n"
        "        float pn = 0.0f, pp = 0.0f;\n"
        "        for (uint k = 0u; k < nr && pre_bad == 0u; k++) {\n"
        "            float vk = float(3u * k * k + 3u * k + 1u);\n"
        "            float alo = k > 0u ? float(3u * k * k) : 0.0f;\n"
        "            float ahi = (k + 1u < nr) ? float(3u * (k + 1u) * (k + 1u)) : 0.0f;\n"
        "            float dn = (vk + lam_n * (alo + ahi)) + lam_n * alo * pn;\n"
        "            float dp = (vk + lam_p * (alo + ahi)) + lam_p * alo * pp;\n"
        "            if (!isfinite(dn) || dn <= 0.0f || !isfinite(dp) || dp <= 0.0f) { pre_bad = ST_RANGE; break; }\n"
        "            float idn = 1.0f / dn, idp = 1.0f / dp;\n"
        "            s_thn_id[k] = idn; pn = (-lam_n * ahi) * idn; s_thn_cp[k] = pn;\n"
        "            s_thp_id[k] = idp; pp = (-lam_p * ahi) * idp; s_thp_cp[k] = pp;\n"
        "        }\n"
        "        if (pre_bad == 0u) {\n"
        "            float gn = sc_n * s_thn_id[nr - 1u], gp = sc_p * s_thp_id[nr - 1u];\n"
        "            s_gi_n[nr - 1u] = gn; s_gi_p[nr - 1u] = gp;\n"
        "            for (uint k = nr - 1u; k > 0u; k--) {\n"
        "                gn = -s_thn_cp[k - 1u] * gn; s_gi_n[k - 1u] = gn;\n"
        "                gp = -s_thp_cp[k - 1u] * gp; s_gi_p[k - 1u] = gp;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    const float fl_nn = p.de_n / dx_n;\n"
        "    const float fl_ns = 1.0f / (0.5f * (dx_n / p.de_n + dx_s / p.de_s));\n"
        "    const float fl_ss = p.de_s / dx_s;\n"
        "    const float fl_sp = 1.0f / (0.5f * (dx_s / p.de_s + dx_p / p.de_p));\n"
        "    const float fl_pp = p.de_p / dx_p;\n"
        "    const float ke_nn = p.ke_n / dx_n;\n"
        "    const float ke_ns = 1.0f / (0.5f * (dx_n / p.ke_n + dx_s / p.ke_s));\n"
        "    const float ke_ss = p.ke_s / dx_s;\n"
        "    const float ke_sp = 1.0f / (0.5f * (dx_s / p.ke_s + dx_p / p.ke_p));\n"
        "    const float ke_pp = p.ke_p / dx_p;\n"
        "    float flo = 0.0f, fhi = 0.0f, gle = 0.0f, gue = 0.0f, gls = 0.0f, gus = 0.0f, capi = 1.0f;\n"
        "    if (active) {\n"
        "        float ei = is_n ? p.een : (is_p ? p.eep : p.ees);\n"
        "        float di = is_n ? dx_n : (is_p ? dx_p : dx_s);\n"
        "        capi = ei * di / p.dt;\n"
        "        if (tid > 0u) {\n"
        "            uint m = tid - 1u;\n"
        "            flo = (m + 1u < nn) ? fl_nn : ((m + 1u == nn) ? fl_ns : ((m + 1u < nn + ns) ? fl_ss : ((m + 1u == nn + ns) ? fl_sp : fl_pp)));\n"
        "            gle = (m + 1u < nn) ? ke_nn : ((m + 1u == nn) ? ke_ns : ((m + 1u < nn + ns) ? ke_ss : ((m + 1u == nn + ns) ? ke_sp : ke_pp)));\n"
        "            gls = (m + 1u < nn) ? g_solid_n : (m >= nn + ns ? g_solid_p : 0.0f);\n"
        "        }\n"
        "        if (tid + 1u < nx) {\n"
        "            fhi = (tid + 1u < nn) ? fl_nn : ((tid + 1u == nn) ? fl_ns : ((tid + 1u < nn + ns) ? fl_ss : ((tid + 1u == nn + ns) ? fl_sp : fl_pp)));\n"
        "            gue = (tid + 1u < nn) ? ke_nn : ((tid + 1u == nn) ? ke_ns : ((tid + 1u < nn + ns) ? ke_ss : ((tid + 1u == nn + ns) ? ke_sp : ke_pp)));\n"
        "            gus = (tid + 1u < nn) ? g_solid_n : (tid >= nn + ns ? g_solid_p : 0.0f);\n"
        "        }\n"
        "        float be = capi + flo + fhi;\n"
        "        if (!isfinite(be) || be <= 0.0f) pre_bad = ST_RANGE;\n"
        "    }\n"
        "    if (simd_or(pre_bad) != 0u) { if (tid == 0u) bat_set_st(st, ST_RANGE); return; }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float inv_be = active ? (1.0f / (capi + flo + fhi)) : 1.0f;\n"
        "    const float ae0 = (active && tid > 0u) ? (-flo * inv_be) : 0.0f;\n"
        "    const float ce0_m = (active && tid + 1u < nx) ? (-fhi * inv_be) : 0.0f;\n"
        "    const float alpha_n = s_gi_n[nr - 1u], alpha_p = s_gi_p[nr - 1u];\n"
        "    const float salt0 = (p.een * l_n + p.ees * l_s + p.eep * l_p) * ce0;\n"
        "    float u_n0, du_n0, u_p0, du_p0;\n"
        "    ocv_anode(cs_n0 / p.cs_nm, u_n0, du_n0);\n"
        "    ocv_cathode(cs_p0 / p.cs_pm, u_p0, du_p0);\n"
        "    float ce = ce0, phis = is_p ? (u_p0 - u_n0) : 0.0f, phie = -u_n0;\n"
        "    float css = is_n ? cs_n0 : (is_p ? cs_p0 : 0.0f);\n"
        "    float jv = 0.0f, djv = 0.0f, csf_surf = 0.0f;\n"
        "    if (is_n) { for (uint k = 0u; k < nr; k++) s_cs[k][tid] = cs_n0; }\n"
        "    else if (is_p) { for (uint k = 0u; k < nr; k++) s_cs[k][tid] = cs_p0; }\n"
        "    const float j0np = k_n * p.cs_nm, j0pp = k_p * p.cs_pm;\n"
        "    const float aFdx_n = an * BAT_F * dx_n, aFdx_p = ap * BAT_F * dx_p;\n"
        "    const float om_tp_an = (1.0f - p.tp) * an * dx_n, om_tp_ap = (1.0f - p.tp) * ap * dx_p;\n"
        "    const float cs_max_i = is_n ? p.cs_nm : p.cs_pm;\n"
        "    const float alpha_i = is_n ? alpha_n : alpha_p;\n"
        "    const float j0p_i = is_n ? j0np : j0pp;\n"
        "    const float aFdx_i = is_n ? aFdx_n : (is_p ? aFdx_p : 0.0f);\n"
        "    const float om_tp_i = is_n ? om_tp_an : (is_p ? om_tp_ap : 0.0f);\n"
        "    const float lam_i = is_n ? lam_n : lam_p;\n"
        "    const float tc_i = (tid == 0u) ? g_tab_n : 0.0f;\n"
        "    const ushort last_tid = ushort(nx - 1u);\n"
        "    float v_last = u_p0 - u_n0, max_res_last = 0.0f;\n"
        "    float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    uint total_it = 0u, max_it_b = 0u;\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        float i_app = i_ptr[t];\n"
        "        float cep = ce;\n"
        "        if (is_n || is_p) {\n"
        "            threadgroup float *tid_p = is_n ? s_thn_id : s_thp_id;\n"
        "            threadgroup float *tcp_p = is_n ? s_thn_cp : s_thp_cp;\n"
        "            float prev_c = s_cs[0][tid] * tid_p[0];\n"
        "            s_cs[0][tid] = prev_c;\n"
        "            for (uint k = 1u; k < nr; k++) {\n"
        "                float vk = float(3u * k * k + 3u * k + 1u);\n"
        "                prev_c = (vk * s_cs[k][tid] + lam_i * float(3u * k * k) * prev_c) * tid_p[k];\n"
        "                s_cs[k][tid] = prev_c;\n"
        "            }\n"
        "            csf_surf = prev_c;\n"
        "            float nxt = prev_c;\n"
        "            for (uint k = nr - 1u; k > 0u; k--) {\n"
        "                nxt = s_cs[k - 1u][tid] - tcp_p[k - 1u] * nxt;\n"
        "                s_cs[k - 1u][tid] = nxt;\n"
        "            }\n"
        "        }\n"
        "        uint it_used = 0u, step_bad = 0u;\n"
        "        float sc_r = fabs(i_app) > 1.0f ? fabs(i_app) : 1.0f;\n"
        "        for (uint nwt = 0u; nwt < p.max_nwt; nwt++) {\n"
        "            it_used = nwt + 1u;\n"
        "            uint nf_bad = 0u;\n"
        "            if (active) {\n"
        "                if (!isfinite(ce) || !isfinite(css) || !isfinite(phis) || !isfinite(phie)) {\n"
        "                    nf_bad = ST_NONFINITE;\n"
        "                } else if (is_n || is_p) {\n"
        "                    float ce_p = ce > 1.0f ? ce : 1.0f;\n"
        "                    float se = clamp(css / cs_max_i, 1.0e-4f, 0.9999f);\n"
        "                    float j0 = j0p_i * sqrt(ce_p) * sqrt(se * (1.0f - se));\n"
        "                    dfn_bv_gpu(phis - phie, csf_surf, alpha_i, cs_max_i, j0, rt2, is_p, jv, djv, css);\n"
        "                }\n"
        "            }\n"
        "            step_bad = simd_or(nf_bad);\n"
        "            if (step_bad != 0u) { if (tid == 0u) bat_set_st(st, ST_NONFINITE); break; }\n"
        "            float lce = active ? log(ce > 1.0f ? ce : 1.0f) : 0.0f;\n"
        "            float lce_m = simd_shuffle_up(lce, 1), lce_p = simd_shuffle_down(lce, 1);\n"
        "            float phie_m = simd_shuffle_up(phie, 1), phie_p = simd_shuffle_down(phie, 1);\n"
        "            float phis_m = simd_shuffle_up(phis, 1), phis_p = simd_shuffle_down(phis, 1);\n"
        "            float fs = 0.0f, fe = 0.0f;\n"
        "            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;\n"
        "            float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;\n"
        "            float r0 = 0.0f, r1 = 0.0f;\n"
        "            uint bt_bad = 0u;\n"
        "            if (active) {\n"
        "                if (tid > 0u) fe += gle * ((phie - phie_m) - kd_ratio * (lce - lce_m));\n"
        "                if (tid + 1u < nx) fe += gue * ((phie - phie_p) - kd_ratio * (lce - lce_p));\n"
        "                float d00, d01, d10, d11, ls, us;\n"
        "                if (is_n) {\n"
        "                    fs = tc_i * phis;\n"
        "                    if (tid > 0u) fs += gls * (phis - phis_m);\n"
        "                    if (tid + 1u < nn) fs += gus * (phis - phis_p);\n"
        "                    float src = aFdx_i * jv, dsrc = aFdx_i * djv;\n"
        "                    fs += src; fe -= src;\n"
        "                    ls = -gls; us = -gus;\n"
        "                    d00 = tc_i + gls + gus + dsrc; d01 = -dsrc;\n"
        "                    d10 = -dsrc; d11 = gle + gue + dsrc;\n"
        "                } else if (is_p) {\n"
        "                    if (tid > nn + ns) fs += gls * (phis - phis_m);\n"
        "                    if (tid + 1u < nx) fs += gus * (phis - phis_p);\n"
        "                    if (tid + 1u == nx) fs += i_app;\n"
        "                    float src = aFdx_i * jv, dsrc = aFdx_i * djv;\n"
        "                    fs += src; fe -= src;\n"
        "                    ls = -gls; us = -gus;\n"
        "                    d00 = gls + gus + dsrc; d01 = -dsrc;\n"
        "                    d10 = -dsrc; d11 = gle + gue + dsrc;\n"
        "                } else {\n"
        "                    ls = 0.0f; us = 0.0f;\n"
        "                    d00 = 1.0f; d01 = 0.0f; d10 = 0.0f; d11 = gle + gue;\n"
        "                }\n"
        "                float det = d00 * d11 - d01 * d10;\n"
        "                if (!isfinite(det) || fabs(det) < 1.0e-30f) { bt_bad = ST_RANGE; det = 1.0f; }\n"
        "                float iv00 = d11 / det, iv01 = -d01 / det, iv10 = -d10 / det, iv11 = d00 / det;\n"
        "                float le = -gle, ue = -gue;\n"
        "                a00 = iv00 * ls; a01 = iv01 * le; a10 = iv10 * ls; a11 = iv11 * le;\n"
        "                c00 = iv00 * us; c01 = iv01 * ue; c10 = iv10 * us; c11 = iv11 * ue;\n"
        "                r0 = iv00 * (-fs) + iv01 * (-fe);\n"
        "                r1 = iv10 * (-fs) + iv11 * (-fe);\n"
        "            }\n"
        "            float loc_res = active ? (fabs(fs) > fabs(fe) ? fabs(fs) : fabs(fe)) : 0.0f;\n"
        "            float res_norm = simd_max(loc_res);\n"
        "            for (uint s = 1u; s < nx; s <<= 1u) {\n"
        "                bool hlo = active && (tid >= s);\n"
        "                bool hhi = (tid + s < nx);\n"
        "                float al00 = simd_shuffle_up(a00, s), al01 = simd_shuffle_up(a01, s);\n"
        "                float al10 = simd_shuffle_up(a10, s), al11 = simd_shuffle_up(a11, s);\n"
        "                float cl00 = simd_shuffle_up(c00, s), cl01 = simd_shuffle_up(c01, s);\n"
        "                float cl10 = simd_shuffle_up(c10, s), cl11 = simd_shuffle_up(c11, s);\n"
        "                float rl0 = simd_shuffle_up(r0, s), rl1 = simd_shuffle_up(r1, s);\n"
        "                float ah00 = simd_shuffle_down(a00, s), ah01 = simd_shuffle_down(a01, s);\n"
        "                float ah10 = simd_shuffle_down(a10, s), ah11 = simd_shuffle_down(a11, s);\n"
        "                float ch00 = simd_shuffle_down(c00, s), ch01 = simd_shuffle_down(c01, s);\n"
        "                float ch10 = simd_shuffle_down(c10, s), ch11 = simd_shuffle_down(c11, s);\n"
        "                float rh0 = simd_shuffle_down(r0, s), rh1 = simd_shuffle_down(r1, s);\n"
        "                if (!hlo) { al00 = al01 = al10 = al11 = cl00 = cl01 = cl10 = cl11 = rl0 = rl1 = 0.0f; }\n"
        "                if (!hhi) { ah00 = ah01 = ah10 = ah11 = ch00 = ch01 = ch10 = ch11 = rh0 = rh1 = 0.0f; }\n"
        "                float m00 = 1.0f - (a00 * cl00 + a01 * cl10) - (c00 * ah00 + c01 * ah10);\n"
        "                float m01 = -(a00 * cl01 + a01 * cl11) - (c00 * ah01 + c01 * ah11);\n"
        "                float m10 = -(a10 * cl00 + a11 * cl10) - (c10 * ah00 + c11 * ah10);\n"
        "                float m11 = 1.0f - (a10 * cl01 + a11 * cl11) - (c10 * ah01 + c11 * ah11);\n"
        "                float na00 = -(a00 * al00 + a01 * al10), na01 = -(a00 * al01 + a01 * al11);\n"
        "                float na10 = -(a10 * al00 + a11 * al10), na11 = -(a10 * al01 + a11 * al11);\n"
        "                float nc00 = -(c00 * ch00 + c01 * ch10), nc01 = -(c00 * ch01 + c01 * ch11);\n"
        "                float nc10 = -(c10 * ch00 + c11 * ch10), nc11 = -(c10 * ch01 + c11 * ch11);\n"
        "                float nr0 = r0 - (a00 * rl0 + a01 * rl1) - (c00 * rh0 + c01 * rh1);\n"
        "                float nr1 = r1 - (a10 * rl0 + a11 * rl1) - (c10 * rh0 + c11 * rh1);\n"
        "                float det = m00 * m11 - m01 * m10;\n"
        "                if (!isfinite(det) || fabs(det) < 1.0e-30f) { bt_bad = ST_RANGE; det = 1.0f; }\n"
        "                float iv00 = m11 / det, iv01 = -m01 / det, iv10 = -m10 / det, iv11 = m00 / det;\n"
        "                a00 = iv00 * na00 + iv01 * na10; a01 = iv00 * na01 + iv01 * na11;\n"
        "                a10 = iv10 * na00 + iv11 * na10; a11 = iv10 * na01 + iv11 * na11;\n"
        "                c00 = iv00 * nc00 + iv01 * nc10; c01 = iv00 * nc01 + iv01 * nc11;\n"
        "                c10 = iv10 * nc00 + iv11 * nc10; c11 = iv10 * nc01 + iv11 * nc11;\n"
        "                r0 = iv00 * nr0 + iv01 * nr1; r1 = iv10 * nr0 + iv11 * nr1;\n"
        "            }\n"
        "            step_bad = simd_or(bt_bad);\n"
        "            if (step_bad != 0u) { if (tid == 0u) bat_set_st(st, step_bad); break; }\n"
        "            float loc_dp = active ? (fabs(r0) > fabs(r1) ? fabs(r0) : fabs(r1)) : 0.0f;\n"
        "            float max_dp = simd_max(loc_dp);\n"
        "            float damp = max_dp > 0.25f ? (0.25f / max_dp) : 1.0f;\n"
        "            if (is_n || is_p) phis += damp * r0;\n"
        "            if (active) phie += damp * r1;\n"
        "            float cer = active ? (capi * cep) : 0.0f;\n"
        "            if (is_n || is_p) {\n"
        "                float ce_p = ce > 1.0f ? ce : 1.0f;\n"
        "                float se = clamp(css / cs_max_i, 1.0e-4f, 0.9999f);\n"
        "                float j0 = j0p_i * sqrt(ce_p) * sqrt(se * (1.0f - se));\n"
        "                dfn_bv_gpu(phis - phie, csf_surf, alpha_i, cs_max_i, j0, rt2, is_p, jv, djv, css);\n"
        "                cer += om_tp_i * jv;\n"
        "            }\n"
        "            float ea = ae0, ec = ce0_m, ed = active ? (cer * inv_be) : 0.0f;\n"
        "            uint ce_bad = 0u;\n"
        "            for (uint s = 1u; s < nx; s <<= 1u) {\n"
        "                bool hlo = active && (tid >= s);\n"
        "                bool hhi = (tid + s < nx);\n"
        "                float alo = simd_shuffle_up(ea, s), clo = simd_shuffle_up(ec, s), dlo = simd_shuffle_up(ed, s);\n"
        "                float ahi = simd_shuffle_down(ea, s), chi = simd_shuffle_down(ec, s), dhi = simd_shuffle_down(ed, s);\n"
        "                if (!hlo) { alo = clo = dlo = 0.0f; }\n"
        "                if (!hhi) { ahi = chi = dhi = 0.0f; }\n"
        "                float nb_den = 1.0f - ea * clo - ec * ahi;\n"
        "                if (active && (!isfinite(nb_den) || fabs(nb_den) < 1.0e-30f)) { ce_bad = ST_RANGE; nb_den = 1.0f; }\n"
        "                float inv_nb = 1.0f / nb_den;\n"
        "                float na = (-ea * alo) * inv_nb;\n"
        "                float nc = (-ec * chi) * inv_nb;\n"
        "                float nd = (ed - ea * dlo - ec * dhi) * inv_nb;\n"
        "                ea = na; ec = nc; ed = nd;\n"
        "            }\n"
        "            step_bad = simd_or(ce_bad);\n"
        "            if (step_bad != 0u) { if (tid == 0u) bat_set_st(st, step_bad); break; }\n"
        "            float loc_dce = active ? (fabs(ed - ce) / ce0) : 0.0f;\n"
        "            if (active) ce = ed;\n"
        "            float max_dce = simd_max(loc_dce);\n"
        "            max_res_last = res_norm;\n"
        "            if (!fixed_it && nwt >= 1u && max_dp <= p.tol && max_dce <= p.tol && (res_norm / sc_r) <= p.tol) break;\n"
        "        }\n"
        "        if (step_bad != 0u) return;\n"
        "        total_it += it_used;\n"
        "        if (it_used > max_it_b) max_it_b = it_used;\n"
        "        if (is_n || is_p) {\n"
        "            threadgroup float *gi_p = is_n ? s_gi_n : s_gi_p;\n"
        "            for (uint k = 0u; k < nr; k++) s_cs[k][tid] -= jv * gi_p[k];\n"
        "            css = s_cs[nr - 1u][tid];\n"
        "        }\n"
        "        float v = simd_broadcast(phis, last_tid) - (0.5f * dx_p / sig_p) * i_app - i_app * r_contact;\n"
        "        if (!isfinite(v)) { if (tid == 0u) bat_set_st(st, ST_NONFINITE); return; }\n"
        "        if (tid == 0u) {\n"
        "            v_out[b * nt + t] = v;\n"
        "            v_last = v;\n"
        "            if ((p.mask & 128u) != 0u) { ssq_add(sc, ss, v); float av = fabs(v); if (av > pk) pk = av; }\n"
        "        }\n"
        "    }\n"
        "    uint fin_bad = (active && (!isfinite(ce) || !isfinite(phie) || !isfinite(phis) ||\n"
        "                               !isfinite(jv) || !isfinite(css))) ? ST_NONFINITE : 0u;\n"
        "    if (simd_or(fin_bad) != 0u) { if (tid == 0u) bat_set_st(st, ST_NONFINITE); return; }\n"
        "    float qn = 0.0f, qp = 0.0f, sfin = 0.0f, xns = 0.0f, yps = 0.0f;\n"
        "    float inv_nr3 = 1.0f / nr3;\n"
        "    if (active) {\n"
        "        if ((p.mask & 4u) != 0u) ce_out[b * nx + tid] = ce;\n"
        "        if ((p.mask & 8u) != 0u) phi_e_out[b * nx + tid] = phie;\n"
        "        if ((p.mask & 16u) != 0u) phi_s_out[b * nx + tid] = phis;\n"
        "        if ((p.mask & 32u) != 0u) j_out[b * nx + tid] = jv;\n"
        "        if ((p.mask & 64u) != 0u) cs_surf_out[b * nx + tid] = css;\n"
        "        float ei = is_n ? p.een : (is_p ? p.eep : p.ees);\n"
        "        float di = is_n ? dx_n : (is_p ? dx_p : dx_s);\n"
        "        sfin = ei * di * ce;\n"
        "        if (is_n) {\n"
        "            qn = aFdx_n * jv;\n"
        "            float wn = 0.0f;\n"
        "            for (uint k = 0u; k < nr; k++) wn += float(3u * k * k + 3u * k + 1u) * s_cs[k][tid];\n"
        "            xns = (wn * inv_nr3) / p.cs_nm;\n"
        "        } else if (is_p) {\n"
        "            qp = aFdx_p * jv;\n"
        "            float wp = 0.0f;\n"
        "            for (uint k = 0u; k < nr; k++) wp += float(3u * k * k + 3u * k + 1u) * s_cs[k][tid];\n"
        "            yps = (wp * inv_nr3) / p.cs_pm;\n"
        "        }\n"
        "    }\n"
        "    qn = simd_sum(qn); qp = simd_sum(qp); sfin = simd_sum(sfin);\n"
        "    xns = simd_sum(xns); yps = simd_sum(yps);\n"
        "    if (tid == 0u) {\n"
        "        bat_max_it(st, max_it_b);\n"
        "        float il = i_ptr[nt - 1u];\n"
        "        float iden = fabs(il) > 1.0f ? fabs(il) : 1.0f;\n"
        "        float ce_err = (sfin - salt0) / salt0;\n"
        "        if ((p.mask & 256u) != 0u) {\n"
        "            device float *sr = summary_out + b * 8u;\n"
        "            sr[0] = v_last; sr[1] = (qn - il) / iden; sr[2] = (qp + il) / iden;\n"
        "            sr[3] = ce_err; sr[4] = xns / float(nn); sr[5] = yps / float(np);\n"
        "            sr[6] = max_res_last; sr[7] = float(total_it) / float(nt);\n"
        "        }\n"
        "        if ((p.mask & 128u) != 0u) {\n"
        "            uint loc = b - p.b0;\n"
        "            met_out[loc * 5u + 0u] = v_last;\n"
        "            met_out[loc * 5u + 1u] = fabs(ce_err);\n"
        "            met_out[loc * 5u + 2u] = sc;\n"
        "            met_out[loc * 5u + 3u] = ss;\n"
        "            met_out[loc * 5u + 4u] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 3: Batched Complex EIS Frequency-Domain Solver (1 SG = 1 Cell)\n"
        "// -------------------------------------------------------------------\n"
        "static inline float2 c_mul(float2 a, float2 b) {\n"
        "    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);\n"
        "}\n"
        "static inline float2 c_div(float2 a, float2 b) {\n"
        "    float br = fabs(b.x), bi = fabs(b.y);\n"
        "    if (br >= bi) {\n"
        "        float r = b.y / b.x, d = b.x + b.y * r;\n"
        "        return float2((a.x + a.y * r) / d, (a.y - a.x * r) / d);\n"
        "    }\n"
        "    float r = b.x / b.y, d = b.y + b.x * r;\n"
        "    return float2((a.x * r + a.y) / d, (a.y * r - a.x) / d);\n"
        "}\n"
        "static inline float2 c_inv(float2 b) { return c_div(float2(1.0f, 0.0f), b); }\n"
        "static inline float2 c_sqrt(float2 z) {\n"
        "    float r = hypot_safe(z.x, z.y);\n"
        "    if (r == 0.0f) return float2(0.0f, 0.0f);\n"
        "    if (z.x >= 0.0f) {\n"
        "        float u = sqrt(0.5f * (r + z.x));\n"
        "        return float2(u, 0.5f * z.y / u);\n"
        "    }\n"
        "    float v = sqrt(0.5f * (r - z.x));\n"
        "    return float2(0.5f * fabs(z.y) / v, z.y < 0.0f ? -v : v);\n"
        "}\n"
        "static inline float2 c_tanh_pos(float x, float y) {\n"
        "    if (x > 12.0f) return float2(1.0f, 0.0f);\n"
        "    float e2 = exp(-2.0f * x), e4 = e2 * e2;\n"
        "    float s2 = sin(2.0f * y), c2 = cos(2.0f * y);\n"
        "    float den = (1.0f + e4) + 2.0f * e2 * c2;\n"
        "    return float2((1.0f - e4) / den, (2.0f * e2 * s2) / den);\n"
        "}\n"
        "\n"
        "kernel void k_eis_val_freqs(device const float *freq_hz [[buffer(0)]],\n"
        "                            device BatStat *st [[buffer(1)]],\n"
        "                            constant uint &nf [[buffer(2)]],\n"
        "                            device float *log2_om [[buffer(3)]],\n"
        "                            uint gid [[thread_position_in_grid]],\n"
        "                            uint gsz [[threads_per_grid]]) {\n"
        "    for (uint k = gid; k < nf; k += gsz) {\n"
        "        float f = freq_hz[k];\n"
        "        if (!isfinite(f)) { bat_set_st(st, ST_NONFINITE); log2_om[k] = 0.0f; }\n"
        "        else if (f <= 0.0f || !isfinite(BAT_TWO_PI * f)) { bat_set_st(st, ST_RANGE); log2_om[k] = 0.0f; }\n"
        "        else { log2_om[k] = log2(BAT_TWO_PI * f); }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_eis_run(device const float *cell_eis [[buffer(0)]],\n"
        "                      device const float *freq_hz [[buffer(1)]],\n"
        "                      device float *z_re_out [[buffer(2)]],\n"
        "                      device float *z_im_out [[buffer(3)]],\n"
        "                      device float *feat_out [[buffer(4)]],\n"
        "                      device float *met_out [[buffer(5)]],\n"
        "                      device BatStat *st [[buffer(6)]],\n"
        "                      constant BatEisP &p [[buffer(7)]],\n"
        "                      device const float *log2_om [[buffer(8)]],\n"
        "                      uint tgid [[threadgroup_position_in_grid]],\n"
        "                      uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint b = p.b0 + tgid;\n"
        "    if (b >= p.b1) return;\n"
        "    device const float *cfg = cell_eis + b * 8u;\n"
        "    uint cbad = 0u;\n"
        "    if (tid == 0u) {\n"
        "        for (uint i = 0u; i < 8u; i++) if (!isfinite(cfg[i])) cbad |= ST_NONFINITE;\n"
        "        if (cbad == 0u) {\n"
        "            if (cfg[0] < 0.0f || cfg[1] <= 0.0f || cfg[2] < 0.0f || cfg[3] <= 0.0f ||\n"
        "                cfg[3] > 1.0f || cfg[4] < 0.0f || cfg[5] < 0.0f ||\n"
        "                (cfg[4] > 0.0f && cfg[5] <= 0.0f) || cfg[6] < 0.0f || cfg[7] < 0.0f) {\n"
        "                cbad |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        if (cbad != 0u) bat_set_st(st, cbad);\n"
        "    }\n"
        "    uint skip = simd_broadcast((cbad != 0u || bat_has_err(st)) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    const float r0 = cfg[0], r_ct = cfg[1], q_dl = cfg[2], alpha = cfg[3];\n"
        "    const float r_w = cfg[4], tau_w = cfg[5], r_ion = cfg[6], l_ind = cfg[7];\n"
        "    const float ang = BAT_HALF_PI * alpha;\n"
        "    const float c_ang = (alpha == 1.0f) ? 0.0f : cos(ang);\n"
        "    const float s_ang = (alpha == 1.0f) ? 1.0f : sin(ang);\n"
        "    const bool blocking = (p.mask & 1u) != 0u;\n"
        "    const bool do_kk = (p.mask & 2u) != 0u;\n"
        "    const uint nf = p.nf;\n"
        "    device float *zr = z_re_out + b * nf;\n"
        "    device float *zi = z_im_out + b * nf;\n"
        "    float l_fmax = -1.0f, l_zhf = 0.0f, l_fmin = FLT_MAX, l_zlf = 0.0f;\n"
        "    float l_imin = FLT_MAX, l_fpk = freq_hz[0], l_mmax = 0.0f, l_pmin = FLT_MAX;\n"
        "    float sc = 0.0f, ss = 0.0f;\n"
        "    uint kbad = 0u;\n"
        "    for (uint k = tid; k < nf; k += 32u) {\n"
        "        float fk = freq_hz[k], om = BAT_TWO_PI * fk;\n"
        "        if ((r_w > 0.0f && !isfinite(om * tau_w)) || (l_ind > 0.0f && !isfinite(om * l_ind))) {\n"
        "            kbad |= ST_RANGE; continue;\n"
        "        }\n"
        "        float wp = q_dl > 0.0f ? (alpha == 1.0f ? om : exp2(alpha * log2_om[k])) : 0.0f;\n"
        "        float2 y_cpe = float2(q_dl * wp * c_ang, q_dl * wp * s_ang);\n"
        "        float2 z_diff = float2(0.0f, 0.0f);\n"
        "        if (r_w > 0.0f) {\n"
        "            float wt = om * tau_w;\n"
        "            float2 wf;\n"
        "            if (p.model == 2u) {\n"
        "                if (wt < 1.0e-4f) wf = float2(0.2f, -3.0f / wt - wt / 175.0f);\n"
        "                else { float u = sqrt(0.5f * wt); float2 th = c_tanh_pos(u, u); wf = c_div(th, float2(u, u) - th); }\n"
        "            } else if (blocking) {\n"
        "                if (wt < 1.0e-5f) wf = float2(1.0f / 3.0f, -1.0f / wt - wt / 45.0f);\n"
        "                else { float u = sqrt(0.5f * wt); float2 th = c_tanh_pos(u, u); wf = c_inv(c_mul(th, float2(u, u))); }\n"
        "            } else {\n"
        "                if (wt < 1.0e-5f) wf = float2(1.0f - (2.0f / 15.0f) * wt * wt, -(1.0f / 3.0f) * wt);\n"
        "                else { float u = sqrt(0.5f * wt); float2 th = c_tanh_pos(u, u); wf = c_div(th, float2(u, u)); }\n"
        "            }\n"
        "            z_diff = r_w * wf;\n"
        "        }\n"
        "        float2 z_far = float2(r_ct + z_diff.x, z_diff.y);\n"
        "        float2 z_int = c_inv(y_cpe + c_inv(z_far));\n"
        "        float2 z_el = z_int;\n"
        "        if ((p.model == 1u || p.model == 2u) && r_ion > 0.0f) {\n"
        "            float2 ratio = c_div(float2(r_ion, 0.0f), z_int);\n"
        "            float2 gam = c_sqrt(ratio);\n"
        "            if (hypot_safe(gam.x, gam.y) < 1.0e-3f) z_el = z_int + float2(r_ion / 3.0f, 0.0f);\n"
        "            else {\n"
        "                float2 th = c_tanh_pos(gam.x, gam.y);\n"
        "                float2 z0 = c_sqrt(r_ion * z_int);\n"
        "                z_el = c_div(z0, th);\n"
        "            }\n"
        "        }\n"
        "        float2 z = float2(r0 + z_el.x, om * l_ind + z_el.y);\n"
        "        if (!isfinite(z.x) || !isfinite(z.y)) { kbad |= ST_RANGE; continue; }\n"
        "        zr[k] = z.x; zi[k] = z.y;\n"
        "        float mag = hypot_safe(z.x, z.y), ph = atan2(z.y, z.x);\n"
        "        if (fk > l_fmax) { l_fmax = fk; l_zhf = z.x; }\n"
        "        if (fk < l_fmin) { l_fmin = fk; l_zlf = z.x; }\n"
        "        if (z.y < l_imin) { l_imin = z.y; l_fpk = fk; }\n"
        "        if (mag > l_mmax) l_mmax = mag;\n"
        "        if (ph < l_pmin) l_pmin = ph;\n"
        "        if ((p.mask & 4u) != 0u) ssq_add(sc, ss, mag);\n"
        "    }\n"
        "    if (kbad != 0u) bat_set_st(st, kbad);\n"
        "    if (simd_or(kbad) != 0u) return;\n"
        "    // Reduce per-cell Nyquist features across 32 lanes\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float ofmax = simd_shuffle_down(l_fmax, off), ozhf = simd_shuffle_down(l_zhf, off);\n"
        "        if (ofmax > l_fmax) { l_fmax = ofmax; l_zhf = ozhf; }\n"
        "        float ofmin = simd_shuffle_down(l_fmin, off), ozlf = simd_shuffle_down(l_zlf, off);\n"
        "        if (ofmin < l_fmin) { l_fmin = ofmin; l_zlf = ozlf; }\n"
        "        float oimin = simd_shuffle_down(l_imin, off), ofpk = simd_shuffle_down(l_fpk, off);\n"
        "        if (oimin < l_imin) { l_imin = oimin; l_fpk = ofpk; }\n"
        "        float ommax = simd_shuffle_down(l_mmax, off); if (ommax > l_mmax) l_mmax = ommax;\n"
        "        float opmin = simd_shuffle_down(l_pmin, off); if (opmin < l_pmin) l_pmin = opmin;\n"
        "        float osc = simd_shuffle_down(sc, off), oss = simd_shuffle_down(ss, off);\n"
        "        ssq_merge(sc, ss, osc, oss);\n"
        "    }\n"
        "    float kk_res = 0.0f;\n"
        "    if (do_kk && nf >= 4u) {\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "        float lnum = 0.0f, lden = 0.0f;\n"
        "        for (uint k = 1u + tid; k + 1u < nf; k += 32u) {\n"
        "            float wk = BAT_TWO_PI * freq_hz[k], zrk = zr[k];\n"
        "            float integ = 0.0f;\n"
        "            float dlog_k = log(freq_hz[k + 1u] / freq_hz[k - 1u]);\n"
        "            float dzdu = fabs(dlog_k) > 1.0e-30f ? ((zr[k + 1u] - zr[k - 1u]) / dlog_k) : 0.0f;\n"
        "            for (uint m = 0u; m + 1u < nf; m++) {\n"
        "                float w0 = BAT_TWO_PI * freq_hz[m], w1 = BAT_TWO_PI * freq_hz[m + 1u];\n"
        "                float du = log(w1 / w0);\n"
        "                if (fabs(du) <= 1.0e-30f) continue;\n"
        "                float dw0 = w0 * w0 - wk * wk, dw1 = w1 * w1 - wk * wk;\n"
        "                float g0 = (m == k || fabs(dw0) <= 1.0e-30f * wk * wk) ? (0.5f * dzdu / wk) : (((zr[m] - zrk) * w0) / dw0);\n"
        "                float g1 = (m + 1u == k || fabs(dw1) <= 1.0e-30f * wk * wk) ? (0.5f * dzdu / wk) : (((zr[m + 1u] - zrk) * w1) / dw1);\n"
        "                integ += 0.5f * (g0 + g1) * du;\n"
        "            }\n"
        "            float zikk = (2.0f * wk / BAT_PI) * integ;\n"
        "            float d = zikk - zi[k];\n"
        "            lnum += d * d; lden += zr[k] * zr[k] + zi[k] * zi[k];\n"
        "        }\n"
        "        lnum = simd_sum(lnum); lden = simd_sum(lden);\n"
        "        kk_res = (lden > 1.0e-24f && isfinite(lnum) && isfinite(lden)) ? sqrt(lnum / lden) : 0.0f;\n"
        "        if (!isfinite(kk_res)) kk_res = 0.0f;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            device float *fr = feat_out + b * 8u;\n"
        "            fr[0] = l_zhf; fr[1] = l_zlf; fr[2] = l_imin; fr[3] = l_fpk;\n"
        "            fr[4] = l_mmax; fr[5] = l_pmin; fr[6] = l_zlf - l_zhf; fr[7] = kk_res;\n"
        "        }\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            uint loc = b - p.b0;\n"
        "            met_out[loc * 5u + 0u] = l_zlf;\n"
        "            met_out[loc * 5u + 1u] = -l_imin;\n"
        "            met_out[loc * 5u + 2u] = sc;\n"
        "            met_out[loc * 5u + 3u] = ss;\n"
        "            met_out[loc * 5u + 4u] = l_mmax;\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 2:
// Pillars 4 (Aging), 5 (3D Electro-Thermal Runaway), 6 (BMS EKF)
// ---------------------------------------------------------------------------

static NSString *battery_metal_source_part2(void)
{
    return
        @"// -------------------------------------------------------------------\n"
        "// PILLAR 4: Batched Calendar & Cycle Aging (SEI + Lithium Plating)\n"
        "// -------------------------------------------------------------------\n"
        "kernel void k_aging_run(device const float *cell_aging [[buffer(0)]],\n"
        "                        device float *state_out [[buffer(1)]],\n"
        "                        device float *trace_out [[buffer(2)]],\n"
        "                        device float *met_out [[buffer(3)]],\n"
        "                        device BatStat *st [[buffer(4)]],\n"
        "                        constant BatAgingP &p [[buffer(5)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    const uint b = p.b0 + gid;\n"
        "    if (b >= p.b1) return;\n"
        "    device const float *cfg = cell_aging + b * 12u;\n"
        "    uint cfl = 0u;\n"
        "    for (uint i = 0u; i < 12u; i++) {\n"
        "        if (!isfinite(cfg[i])) cfl |= ST_NONFINITE;\n"
        "    }\n"
        "    if (cfl != 0u) { bat_set_st(st, cfl); return; }\n"
        "    float l0 = cfg[0], q0 = cfg[1], r0 = cfg[2], temp = cfg[3];\n"
        "    float c_chg = cfg[4], c_dis = cfg[5], dod = cfg[6], soc_avg = cfg[7];\n"
        "    float dt_cyc = cfg[8], l_lim = cfg[9], eta_sei = cfg[10], km = cfg[11];\n"
        "    if (l0 < 0.0f || q0 <= 0.0f || r0 < 0.0f || temp <= 0.0f ||\n"
        "        c_chg < 0.0f || c_dis < 0.0f || dod < 0.0f || dod > 1.0f ||\n"
        "        soc_avg < 0.0f || soc_avg > 1.0f || dt_cyc <= 0.0f ||\n"
        "        l_lim < 0.0f || km <= 0.0f) {\n"
        "        bat_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float d_inv_t = (1.0f / temp) - p.inv_tref;\n"
        "    float es = -p.ea_sei_r * d_inv_t - (p.alpha_sei * BAT_F * eta_sei) / (BAT_R * temp);\n"
        "    float ep = -p.ea_pl_r * d_inv_t;\n"
        "    if (!isfinite(es) || es > 85.0f || !isfinite(ep) || ep > 85.0f) {\n"
        "        bat_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float keff = p.k_sei_ref * km * exp(es);\n"
        "    float two_k = 2.0f * keff * dt_cyc;\n"
        "    float c_onset = p.c_pl_crit * exp(ep);\n"
        "    if (!isfinite(keff) || !isfinite(two_k) || !isfinite(c_onset)) {\n"
        "        bat_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float c_sum = c_chg + c_dis;\n"
        "    float t_chg = (c_chg > 0.0f && dod > 0.0f) ? (dod * 3600.0f / c_chg) : 0.0f;\n"
        "    float d_lam = p.k_lam * pow(dod, 1.5f) * c_sum * (1.0f + 0.2f * soc_avg);\n"
        "    float pl_pref = p.k_pl_ref * t_chg;\n"
        "    float pl_frt = (0.5f * BAT_F) / (BAT_R * temp);\n"
        "    if (!isfinite(c_sum) || !isfinite(t_chg) || !isfinite(d_lam) ||\n"
        "        !isfinite(pl_pref) || !isfinite(pl_frt)) {\n"
        "        bat_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float r0s = r0 > 1.0e-6f ? r0 : 1.0e-6f;\n"
        "    bool fast_q0 = (q0 >= 1.0e-36f && q0 <= 1.0e36f);\n"
        "    float inv_q0 = fast_q0 ? (1.0f / q0) : 0.0f;\n"
        "    float s2k = sqrt(two_k);\n"
        "    float u_init = l0 + l_lim;\n"
        "    float u_est = u_init + sqrt(float(p.nc) * two_k);\n"
        "    bool fast_sq = isfinite(u_est) && u_est <= 1.0e16f && two_k <= 1.0e32f &&\n"
        "                   !((u_init > 0.0f && u_init < 1.0e-18f) && two_k < 1.0e-36f) &&\n"
        "                   !(u_init == 0.0f && two_k > 0.0f && two_k < 1.0e-36f);\n"
        "    float l_sei = l0, q_pl = 0.0f, lam = 0.0f, soh = 1.0f, r_int = r0, eol_c = 0.0f;\n"
        "    const bool has_tr = (p.mask & 1u) != 0u && p.stride > 0u;\n"
        "    device float *tr = has_tr ? (trace_out + b * p.n_samp) : nullptr;\n"
        "    for (uint c = 0u; c < p.nc; c++) {\n"
        "        float u = l_sei + l_lim;\n"
        "        float sq = fast_sq ? sqrt(u * u + two_k) : hypot_safe(u, s2k);\n"
        "        float dl = (sq + u > 0.0f) ? (two_k / (sq + u)) : 0.0f;\n"
        "        l_sei += dl;\n"
        "        if (pl_pref > 0.0f) {\n"
        "            float af = (1.0f - lam) > 0.2f ? (1.0f - lam) : 0.2f;\n"
        "            float ceff = c_chg / af;\n"
        "            float rm = 1.0f + 0.5f * (r_int / r0s - 1.0f);\n"
        "            float eta_pl = 0.05f * (c_onset - ceff * rm);\n"
        "            if (eta_pl < 0.0f) {\n"
        "                float arg = -pl_frt * eta_pl;\n"
        "                if (arg > 20.0f) arg = 20.0f;\n"
        "                q_pl += pl_pref * gpu_expm1_pos(arg);\n"
        "            }\n"
        "        }\n"
        "        lam += d_lam;\n"
        "        if (lam > 0.99f) lam = 0.99f;\n"
        "        float dl_tot = l_sei - l0;\n"
        "        float q_tot = p.sei_cap * dl_tot + q_pl;\n"
        "        float lli = fast_q0 ? (q_tot * inv_q0) : (q_tot / q0);\n"
        "        if (lli > 1.0f) lli = 1.0f;\n"
        "        float cf = (1.0f - lli) < (1.0f - lam) ? (1.0f - lli) : (1.0f - lam);\n"
        "        if (cf < 0.0f) cf = 0.0f;\n"
        "        float prev_s = soh;\n"
        "        soh = cf;\n"
        "        r_int = r0 + p.sei_res * dl_tot + 0.25f * r0 * lam;\n"
        "        if (eol_c == 0.0f && soh <= p.eol_soh) {\n"
        "            float frac = prev_s > soh ? ((prev_s - p.eol_soh) / (prev_s - soh)) : 1.0f;\n"
        "            eol_c = float(c) + frac;\n"
        "        }\n"
        "        if (has_tr && (c % p.stride) == 0u) tr[c / p.stride] = soh;\n"
        "    }\n"
        "    float q_tot_f = p.sei_cap * (l_sei - l0) + q_pl;\n"
        "    float q_rem = q0 * soh;\n"
        "    if (!isfinite(l_sei) || !isfinite(soh) || !isfinite(r_int) ||\n"
        "        !isfinite(q_pl) || !isfinite(q_tot_f) || !isfinite(q_rem)) {\n"
        "        bat_set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    float lli_f = fast_q0 ? (q_tot_f * inv_q0) : (q_tot_f / q0);\n"
        "    if (lli_f > 1.0f) lli_f = 1.0f;\n"
        "    if (eol_c > 0.0f) bat_add_aux(st, 1u);\n"
        "    device float *sr = state_out + b * 8u;\n"
        "    sr[0] = l_sei; sr[1] = soh; sr[2] = q_rem; sr[3] = r_int;\n"
        "    sr[4] = lli_f; sr[5] = lam; sr[6] = q_pl; sr[7] = eol_c;\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        uint loc = b - p.b0;\n"
        "        met_out[loc * 5u + 0u] = soh;\n"
        "        met_out[loc * 5u + 1u] = r_int;\n"
        "        met_out[loc * 5u + 2u] = soh;\n"
        "        met_out[loc * 5u + 3u] = 1.0f;\n"
        "        met_out[loc * 5u + 4u] = soh;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 5: Single-CB 3D Electro-Thermal Pack & 4-Stage Arrhenius ADI\n"
        "// -------------------------------------------------------------------\n"
        "kernel void k_th3d_val(device const float *t_in [[buffer(0)]],\n"
        "                       device const float *c_in [[buffer(1)]],\n"
        "                       device const float *elec_in [[buffer(2)]],\n"
        "                       device float *t_out [[buffer(3)]],\n"
        "                       device float *c_out [[buffer(4)]],\n"
        "                       device BatStat *st [[buffer(5)]],\n"
        "                       constant BatTh3dP &p [[buffer(6)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]]) {\n"
        "    const uint n = p.nx * p.ny * p.nz;\n"
        "    const bool has_el = (p.mask & 1u) != 0u;\n"
        "    uint fl = 0u;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        float tv = t_in[i];\n"
        "        if (!isfinite(tv)) fl |= ST_NONFINITE;\n"
        "        else if (tv <= 0.0f) fl |= ST_RANGE;\n"
        "        t_out[i] = tv;\n"
        "        for (uint s = 0u; s < 4u; s++) {\n"
        "            float cv = c_in[i * 4u + s];\n"
        "            if (!isfinite(cv)) fl |= ST_NONFINITE;\n"
        "            else if (cv < 0.0f || cv > 1.0f) fl |= ST_RANGE;\n"
        "            c_out[i * 4u + s] = cv;\n"
        "        }\n"
        "        if (has_el) {\n"
        "            for (uint s = 0u; s < 4u; s++) {\n"
        "                if (!isfinite(elec_in[i * 4u + s])) fl |= ST_NONFINITE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) bat_set_st(st, fl);\n"
        "}\n"
        "\n"
        "// th_coef layout per axis (3 * N floats): [sub[0..N-1], cp[0..N-1], inv_d[0..N-1]]\n"
        "kernel void k_th3d_z_fast(device const float *t_cur [[buffer(0)]],\n"
        "                          device float *t_tmp [[buffer(1)]],\n"
        "                          device float *c_cur [[buffer(2)]],\n"
        "                          device const float *elec_in [[buffer(3)]],\n"
        "                          device float *q_exo_out [[buffer(4)]],\n"
        "                          device const float *thz [[buffer(5)]],\n"
        "                          device BatStat *st [[buffer(6)]],\n"
        "                          constant BatTh3dP &p [[buffer(7)]],\n"
        "                          uint2 gid [[thread_position_in_grid]],\n"
        "                          uint ltid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (ltid == 0u) tg_skip = bat_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint x = gid.x, y = gid.y;\n"
        "    if (x >= p.nx || y >= p.ny) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, nxy = nx * ny;\n"
        "    const bool xy_dir = (x == 0u && p.bc[0] == 1u) || (x + 1u == nx && p.bc[1] == 1u) ||\n"
        "                        (y == 0u && p.bc[2] == 1u) || (y + 1u == ny && p.bc[3] == 1u);\n"
        "    const bool dir_z0 = (p.bc[4] == 1u), dir_z1 = (p.bc[5] == 1u);\n"
        "    const bool has_el = (p.mask & 1u) != 0u;\n"
        "    const bool rec_q = (p.record_q != 0u) && ((p.mask & 2u) != 0u);\n"
        "    const float t_amb = p.t_amb;\n"
        "    if (xy_dir) {\n"
        "        for (uint z = 0u; z < nz; z++) {\n"
        "            uint idx = z * nxy + y * nx + x;\n"
        "            t_tmp[idx] = t_amb;\n"
        "            if (rec_q) q_exo_out[idx] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float zb[64];\n"
        "    for (uint z = 0u; z < nz; z++) {\n"
        "        uint idx = z * nxy + y * nx + x;\n"
        "        if ((z == 0u && dir_z0) || (z + 1u == nz && dir_z1)) {\n"
        "            zb[z] = t_amb;\n"
        "            if (rec_q) q_exo_out[idx] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float tv = t_cur[idx];\n"
        "        float tp = tv > 1.0f ? tv : 1.0f;\n"
        "        float dt_exo = 0.0f;\n"
        "        for (uint s = 0u; s < 4u; s++) {\n"
        "            float cs = c_cur[idx * 4u + s];\n"
        "            if (cs > 0.0f && p.arrh_a[s] > 0.0f) {\n"
        "                float ex = -p.arrh_ea_r[s] / tp;\n"
        "                float k = ex < -85.0f ? 0.0f : (p.arrh_a[s] * exp(ex));\n"
        "                float rate = (s == 2u) ? (k * (1.0f - cs + 0.05f)) : k;\n"
        "                float dc = cs * gpu_one_minus_exp_neg(rate * p.dt);\n"
        "                c_cur[idx * 4u + s] = cs - dc;\n"
        "                dt_exo += p.arrh_dt[s] * dc;\n"
        "            }\n"
        "        }\n"
        "        float dt_el = p.qu_dt_rcp;\n"
        "        if (has_el) {\n"
        "            float iv = elec_in[idx * 4u + 0u], vd = elec_in[idx * 4u + 1u];\n"
        "            float du = elec_in[idx * 4u + 2u], qe = elec_in[idx * 4u + 3u];\n"
        "            dt_el += (iv * (vd - tv * du) + qe) * p.dt * p.inv_rcp;\n"
        "        }\n"
        "        float rhs = (tv + dt_exo + dt_el + p.h_dt_rcp * t_amb) / (1.0f + p.h_dt_rcp);\n"
        "        if (z == 0u && p.beta_lo[2] > 0.0f) rhs += p.beta_lo[2] * t_amb;\n"
        "        if (z + 1u == nz && p.beta_hi[2] > 0.0f) rhs += p.beta_hi[2] * t_amb;\n"
        "        zb[z] = rhs;\n"
        "        if (rec_q) {\n"
        "            float qv = dt_exo * p.rho_cp_inv_dt;\n"
        "            if (!isfinite(qv)) bat_set_st(st, ST_NONFINITE);\n"
        "            q_exo_out[idx] = qv;\n"
        "        }\n"
        "    }\n"
        "    device const float *sub = thz;\n"
        "    device const float *cp = thz + nz;\n"
        "    device const float *invd = thz + 2u * nz;\n"
        "    zb[0] *= invd[0];\n"
        "    for (uint z = 1u; z < nz; z++) zb[z] = (zb[z] - sub[z] * zb[z - 1u]) * invd[z];\n"
        "    for (uint z = nz - 1u; z > 0u; z--) zb[z - 1u] -= cp[z - 1u] * zb[z];\n"
        "    for (uint z = 0u; z < nz; z++) t_tmp[z * nxy + y * nx + x] = zb[z];\n"
        "}\n"
        "\n"
        "kernel void k_th3d_z_gen(device const float *t_cur [[buffer(0)]],\n"
        "                         device float *t_tmp [[buffer(1)]],\n"
        "                         device float *c_cur [[buffer(2)]],\n"
        "                         device const float *elec_in [[buffer(3)]],\n"
        "                         device float *q_exo_out [[buffer(4)]],\n"
        "                         device const float *thz [[buffer(5)]],\n"
        "                         device BatStat *st [[buffer(6)]],\n"
        "                         constant BatTh3dP &p [[buffer(7)]],\n"
        "                         uint2 gid [[thread_position_in_grid]],\n"
        "                         uint ltid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (ltid == 0u) tg_skip = bat_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint x = gid.x, y = gid.y;\n"
        "    if (x >= p.nx || y >= p.ny) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, nxy = nx * ny;\n"
        "    const bool xy_dir = (x == 0u && p.bc[0] == 1u) || (x + 1u == nx && p.bc[1] == 1u) ||\n"
        "                        (y == 0u && p.bc[2] == 1u) || (y + 1u == ny && p.bc[3] == 1u);\n"
        "    const bool dir_z0 = (p.bc[4] == 1u), dir_z1 = (p.bc[5] == 1u);\n"
        "    const bool has_el = (p.mask & 1u) != 0u;\n"
        "    const bool rec_q = (p.record_q != 0u) && ((p.mask & 2u) != 0u);\n"
        "    const float t_amb = p.t_amb;\n"
        "    if (xy_dir) {\n"
        "        for (uint z = 0u; z < nz; z++) {\n"
        "            uint idx = z * nxy + y * nx + x;\n"
        "            t_tmp[idx] = t_amb;\n"
        "            if (rec_q) q_exo_out[idx] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    device const float *sub = thz;\n"
        "    device const float *cp = thz + nz;\n"
        "    device const float *invd = thz + 2u * nz;\n"
        "    float prev = 0.0f;\n"
        "    for (uint z = 0u; z < nz; z++) {\n"
        "        uint idx = z * nxy + y * nx + x;\n"
        "        float rhs;\n"
        "        if ((z == 0u && dir_z0) || (z + 1u == nz && dir_z1)) {\n"
        "            rhs = t_amb;\n"
        "            if (rec_q) q_exo_out[idx] = 0.0f;\n"
        "        } else {\n"
        "            float tv = t_cur[idx], tp = tv > 1.0f ? tv : 1.0f, dt_exo = 0.0f;\n"
        "            for (uint s = 0u; s < 4u; s++) {\n"
        "                float cs = c_cur[idx * 4u + s];\n"
        "                if (cs > 0.0f && p.arrh_a[s] > 0.0f) {\n"
        "                    float ex = -p.arrh_ea_r[s] / tp;\n"
        "                    float k = ex < -85.0f ? 0.0f : (p.arrh_a[s] * exp(ex));\n"
        "                    float rate = (s == 2u) ? (k * (1.0f - cs + 0.05f)) : k;\n"
        "                    float dc = cs * gpu_one_minus_exp_neg(rate * p.dt);\n"
        "                    c_cur[idx * 4u + s] = cs - dc;\n"
        "                    dt_exo += p.arrh_dt[s] * dc;\n"
        "                }\n"
        "            }\n"
        "            float dt_el = p.qu_dt_rcp;\n"
        "            if (has_el) {\n"
        "                float iv = elec_in[idx * 4u + 0u], vd = elec_in[idx * 4u + 1u];\n"
        "                float du = elec_in[idx * 4u + 2u], qe = elec_in[idx * 4u + 3u];\n"
        "                dt_el += (iv * (vd - tv * du) + qe) * p.dt * p.inv_rcp;\n"
        "            }\n"
        "            rhs = (tv + dt_exo + dt_el + p.h_dt_rcp * t_amb) / (1.0f + p.h_dt_rcp);\n"
        "            if (z == 0u && p.beta_lo[2] > 0.0f) rhs += p.beta_lo[2] * t_amb;\n"
        "            if (z + 1u == nz && p.beta_hi[2] > 0.0f) rhs += p.beta_hi[2] * t_amb;\n"
        "            if (rec_q) {\n"
        "                float qv = dt_exo * p.rho_cp_inv_dt;\n"
        "                if (!isfinite(qv)) bat_set_st(st, ST_NONFINITE);\n"
        "                q_exo_out[idx] = qv;\n"
        "            }\n"
        "        }\n"
        "        prev = (z == 0u) ? (rhs * invd[0]) : ((rhs - sub[z] * prev) * invd[z]);\n"
        "        t_tmp[idx] = prev;\n"
        "    }\n"
        "    for (uint z = nz - 1u; z > 0u; z--) {\n"
        "        uint idx = (z - 1u) * nxy + y * nx + x;\n"
        "        prev = t_tmp[idx] - cp[z - 1u] * prev;\n"
        "        t_tmp[idx] = prev;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_th3d_y_fast(device const float *t_tmp [[buffer(0)]],\n"
        "                          device float *t_cur [[buffer(1)]],\n"
        "                          device const float *thy [[buffer(2)]],\n"
        "                          device BatStat *st [[buffer(3)]],\n"
        "                          constant BatTh3dP &p [[buffer(4)]],\n"
        "                          uint2 gid [[thread_position_in_grid]],\n"
        "                          uint ltid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (ltid == 0u) tg_skip = bat_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint x = gid.x, z = gid.y;\n"
        "    if (x >= p.nx || z >= p.nz) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, nxy = nx * ny;\n"
        "    const bool xz_dir = (x == 0u && p.bc[0] == 1u) || (x + 1u == nx && p.bc[1] == 1u) ||\n"
        "                        (z == 0u && p.bc[4] == 1u) || (z + 1u == nz && p.bc[5] == 1u);\n"
        "    const float t_amb = p.t_amb;\n"
        "    if (xz_dir) {\n"
        "        for (uint y = 0u; y < ny; y++) t_cur[z * nxy + y * nx + x] = t_amb;\n"
        "        return;\n"
        "    }\n"
        "    float yb[64];\n"
        "    for (uint y = 0u; y < ny; y++) {\n"
        "        float v = t_tmp[z * nxy + y * nx + x];\n"
        "        if (y == 0u) { if (p.bc[2] == 1u) v = t_amb; else if (p.beta_lo[1] > 0.0f) v += p.beta_lo[1] * t_amb; }\n"
        "        if (y + 1u == ny) { if (p.bc[3] == 1u) v = t_amb; else if (p.beta_hi[1] > 0.0f) v += p.beta_hi[1] * t_amb; }\n"
        "        yb[y] = v;\n"
        "    }\n"
        "    device const float *sub = thy, *cp = thy + ny, *invd = thy + 2u * ny;\n"
        "    yb[0] *= invd[0];\n"
        "    for (uint y = 1u; y < ny; y++) yb[y] = (yb[y] - sub[y] * yb[y - 1u]) * invd[y];\n"
        "    for (uint y = ny - 1u; y > 0u; y--) yb[y - 1u] -= cp[y - 1u] * yb[y];\n"
        "    for (uint y = 0u; y < ny; y++) t_cur[z * nxy + y * nx + x] = yb[y];\n"
        "}\n"
        "\n"
        "kernel void k_th3d_y_gen(device const float *t_tmp [[buffer(0)]],\n"
        "                         device float *t_cur [[buffer(1)]],\n"
        "                         device const float *thy [[buffer(2)]],\n"
        "                         device BatStat *st [[buffer(3)]],\n"
        "                         constant BatTh3dP &p [[buffer(4)]],\n"
        "                         uint2 gid [[thread_position_in_grid]],\n"
        "                         uint ltid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (ltid == 0u) tg_skip = bat_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint x = gid.x, z = gid.y;\n"
        "    if (x >= p.nx || z >= p.nz) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, nxy = nx * ny;\n"
        "    const bool xz_dir = (x == 0u && p.bc[0] == 1u) || (x + 1u == nx && p.bc[1] == 1u) ||\n"
        "                        (z == 0u && p.bc[4] == 1u) || (z + 1u == nz && p.bc[5] == 1u);\n"
        "    const float t_amb = p.t_amb;\n"
        "    if (xz_dir) {\n"
        "        for (uint y = 0u; y < ny; y++) t_cur[z * nxy + y * nx + x] = t_amb;\n"
        "        return;\n"
        "    }\n"
        "    device const float *sub = thy, *cp = thy + ny, *invd = thy + 2u * ny;\n"
        "    float prev = 0.0f;\n"
        "    for (uint y = 0u; y < ny; y++) {\n"
        "        uint idx = z * nxy + y * nx + x;\n"
        "        float v = t_tmp[idx];\n"
        "        if (y == 0u) { if (p.bc[2] == 1u) v = t_amb; else if (p.beta_lo[1] > 0.0f) v += p.beta_lo[1] * t_amb; }\n"
        "        if (y + 1u == ny) { if (p.bc[3] == 1u) v = t_amb; else if (p.beta_hi[1] > 0.0f) v += p.beta_hi[1] * t_amb; }\n"
        "        prev = (y == 0u) ? (v * invd[0]) : ((v - sub[y] * prev) * invd[y]);\n"
        "        t_cur[idx] = prev;\n"
        "    }\n"
        "    for (uint y = ny - 1u; y > 0u; y--) {\n"
        "        uint idx = z * nxy + (y - 1u) * nx + x;\n"
        "        prev = t_cur[idx] - cp[y - 1u] * prev;\n"
        "        t_cur[idx] = prev;\n"
        "    }\n"
        "}\n"
        "\n"
        "#define DEFINE_TH3D_X_KERNEL(KNAME, RBLK, MAX_NX) \\\n"
        "kernel void KNAME(device float *t_cur [[buffer(0)]], \\\n"
        "                  device const float *thx [[buffer(1)]], \\\n"
        "                  device BatStat *st [[buffer(2)]], \\\n"
        "                  constant BatTh3dP &p [[buffer(3)]], \\\n"
        "                  uint tgid [[threadgroup_position_in_grid]], \\\n"
        "                  uint ln [[thread_index_in_threadgroup]]) { \\\n"
        "    uint skip = simd_broadcast(bat_has_err(st) ? 1u : 0u, 0); \\\n"
        "    if (skip != 0u) return; \\\n"
        "    threadgroup float s_row[RBLK][MAX_NX + 1]; \\\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, n_rows = ny * nz; \\\n"
        "    const uint r_base = tgid * uint(RBLK); \\\n"
        "    const uint n_r = r_base < n_rows ? min(uint(RBLK), n_rows - r_base) : 0u; \\\n"
        "    for (uint r = 0u; r < n_r; r++) { \\\n"
        "        device const float *src = t_cur + (r_base + r) * nx; \\\n"
        "        for (uint x = ln; x < nx; x += 32u) s_row[r][x] = src[x]; \\\n"
        "    } \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "    const float t_amb = p.t_amb; \\\n"
        "    if (ln < n_r) { \\\n"
        "        uint gr = r_base + ln; \\\n"
        "        uint z = gr / ny, y = gr % ny; \\\n"
        "        bool yz_dir = (y == 0u && p.bc[2] == 1u) || (y + 1u == ny && p.bc[3] == 1u) || \\\n"
        "                      (z == 0u && p.bc[4] == 1u) || (z + 1u == nz && p.bc[5] == 1u); \\\n"
        "        if (yz_dir) { \\\n"
        "            for (uint x = 0u; x < nx; x++) s_row[ln][x] = t_amb; \\\n"
        "        } else { \\\n"
        "            if (p.bc[0] == 1u) s_row[ln][0] = t_amb; \\\n"
        "            else if (p.beta_lo[0] > 0.0f) s_row[ln][0] += p.beta_lo[0] * t_amb; \\\n"
        "            if (p.bc[1] == 1u) s_row[ln][nx - 1u] = t_amb; \\\n"
        "            else if (p.beta_hi[0] > 0.0f) s_row[ln][nx - 1u] += p.beta_hi[0] * t_amb; \\\n"
        "            device const float *sub = thx, *cp = thx + nx, *invd = thx + 2u * nx; \\\n"
        "            s_row[ln][0] *= invd[0]; \\\n"
        "            for (uint x = 1u; x < nx; x++) s_row[ln][x] = (s_row[ln][x] - sub[x] * s_row[ln][x - 1u]) * invd[x]; \\\n"
        "            for (uint x = nx - 1u; x > 0u; x--) s_row[ln][x - 1u] -= cp[x - 1u] * s_row[ln][x]; \\\n"
        "        } \\\n"
        "    } \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "    const bool check_nf = (p.mask & 16u) != 0u; \\\n"
        "    uint bad_nf = 0u; \\\n"
        "    for (uint r = 0u; r < n_r; r++) { \\\n"
        "        device float *dst = t_cur + (r_base + r) * nx; \\\n"
        "        for (uint x = ln; x < nx; x += 32u) { \\\n"
        "            float v = s_row[r][x]; \\\n"
        "            if (check_nf && !isfinite(v)) bad_nf = ST_NONFINITE; \\\n"
        "            dst[x] = v; \\\n"
        "        } \\\n"
        "    } \\\n"
        "    if (bad_nf != 0u) bat_set_st(st, ST_NONFINITE); \\\n"
        "}\n"
        "DEFINE_TH3D_X_KERNEL(k_th3d_x_128, 32, 128)\n"
        "DEFINE_TH3D_X_KERNEL(k_th3d_x_256, 16, 256)\n"
        "\n"
        "kernel void k_th3d_red_part(device const float *t_out [[buffer(0)]],\n"
        "                            device const float *c_in [[buffer(1)]],\n"
        "                            device const float *c_out [[buffer(2)]],\n"
        "                            device const float *q_out [[buffer(3)]],\n"
        "                            device float *part_out [[buffer(4)]],\n"
        "                            device BatStat *st [[buffer(5)]],\n"
        "                            constant BatTh3dP &p [[buffer(6)]],\n"
        "                            uint tgid [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint ntg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = bat_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint n = p.nx * p.ny * p.nz;\n"
        "    const bool has_q = (p.mask & 2u) != 0u;\n"
        "    float tsum = 0.0f, tmax = -FLT_MAX, tmin = FLT_MAX;\n"
        "    float exo = 0.0f, sc = 0.0f, ss = 0.0f, mq = 0.0f;\n"
        "    uint rcnt = 0u;\n"
        "    uint stride = ntg * 256u;\n"
        "    for (uint i = tgid * 256u + tid; i < n; i += stride) {\n"
        "        float tv = t_out[i];\n"
        "        tsum += tv;\n"
        "        if (tv > tmax) tmax = tv;\n"
        "        if (tv < tmin) tmin = tv;\n"
        "        if (tv >= p.t_run) rcnt++;\n"
        "        ssq_add(sc, ss, tv);\n"
        "        for (uint s = 0u; s < 4u; s++) {\n"
        "            exo += p.arrh_dh[s] * (c_in[i * 4u + s] - c_out[i * 4u + s]);\n"
        "        }\n"
        "        if (has_q) { float qv = q_out[i]; if (qv > mq) mq = qv; }\n"
        "    }\n"
        "    // Reduce 8 simdgroups -> TG scratch\n"
        "    threadgroup float s_tsum[8], s_tmax[8], s_tmin[8], s_exo[8], s_sc[8], s_ss[8], s_mq[8];\n"
        "    threadgroup uint s_rc[8];\n"
        "    tsum = simd_sum(tsum); tmax = simd_max(tmax); tmin = simd_min(tmin);\n"
        "    exo = simd_sum(exo); mq = simd_max(mq); rcnt = simd_sum(rcnt);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_down(sc, off), oss = simd_shuffle_down(ss, off);\n"
        "        ssq_merge(sc, ss, osc, oss);\n"
        "    }\n"
        "    uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    if (ln == 0u) {\n"
        "        s_tsum[sg] = tsum; s_tmax[sg] = tmax; s_tmin[sg] = tmin; s_exo[sg] = exo;\n"
        "        s_sc[sg] = sc; s_ss[sg] = ss; s_mq[sg] = mq; s_rc[sg] = rcnt;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float T = 0.0f, MX = -FLT_MAX, MN = FLT_MAX, E = 0.0f, SC = 0.0f, SS = 0.0f, MQ = 0.0f;\n"
        "        uint RC = 0u;\n"
        "        for (uint g = 0u; g < 8u; g++) {\n"
        "            T += s_tsum[g]; if (s_tmax[g] > MX) MX = s_tmax[g]; if (s_tmin[g] < MN) MN = s_tmin[g];\n"
        "            E += s_exo[g]; ssq_merge(SC, SS, s_sc[g], s_ss[g]); if (s_mq[g] > MQ) MQ = s_mq[g];\n"
        "            RC += s_rc[g];\n"
        "        }\n"
        "        device float *po = part_out + tgid * 8u;\n"
        "        po[0] = T; po[1] = MX; po[2] = MN; po[3] = E;\n"
        "        po[4] = SC; po[5] = SS; po[6] = MQ; po[7] = as_type<float>(RC);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_th3d_red_fin(device const float *part_in [[buffer(0)]],\n"
        "                           device float *pack_sum [[buffer(1)]],\n"
        "                           device BatStat *st [[buffer(2)]],\n"
        "                           constant BatTh3dP &p [[buffer(3)]],\n"
        "                           constant uint &n_blks [[buffer(4)]],\n"
        "                           uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint skip = simd_broadcast(bat_has_err(st) ? 1u : 0u, 0);\n"
        "    if (skip != 0u) return;\n"
        "    float T = 0.0f, MX = -FLT_MAX, MN = FLT_MAX, E = 0.0f, SC = 0.0f, SS = 0.0f, MQ = 0.0f;\n"
        "    uint RC = 0u;\n"
        "    for (uint i = tid; i < n_blks; i += 32u) {\n"
        "        device const float *pi = part_in + i * 8u;\n"
        "        T += pi[0]; if (pi[1] > MX) MX = pi[1]; if (pi[2] < MN) MN = pi[2];\n"
        "        E += pi[3]; ssq_merge(SC, SS, pi[4], pi[5]); if (pi[6] > MQ) MQ = pi[6];\n"
        "        RC += as_type<uint>(pi[7]);\n"
        "    }\n"
        "    T = simd_sum(T); MX = simd_max(MX); MN = simd_min(MN); E = simd_sum(E);\n"
        "    MQ = simd_max(MQ); RC = simd_sum(RC);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_down(SC, off), oss = simd_shuffle_down(SS, off);\n"
        "        ssq_merge(SC, SS, osc, oss);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float fn = float(p.nx * p.ny * p.nz);\n"
        "        float t_mean = T / fn, exo_mean = E / fn;\n"
        "        float cp = p.cp;\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            pack_sum[0] = t_mean; pack_sum[1] = MX; pack_sum[2] = MN;\n"
        "            pack_sum[3] = exo_mean; pack_sum[4] = t_mean * cp;\n"
        "            pack_sum[5] = float(RC) / fn; pack_sum[6] = float(RC); pack_sum[7] = MQ;\n"
        "        }\n"
        "        st->total_val = t_mean; st->aux_val = exo_mean;\n"
        "        st->ssq_sc = SC; st->ssq_ss = SS;\n"
        "        st->peak_val = fabs(MX) > fabs(MN) ? fabs(MX) : fabs(MN);\n"
        "        atomic_store_explicit(&st->aux_count, RC, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->max_iters, p.n_steps, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 6: Batched 2-RC Thevenin ECM + Joseph-Form EKF (32x33 SRAM)\n"
        "// -------------------------------------------------------------------\n"
        "kernel void k_ekf_val_ocv(device const float *tab [[buffer(0)]],\n"
        "                          device BatStat *st [[buffer(1)]],\n"
        "                          constant uint &n_ocv [[buffer(2)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    for (uint k = gid; k < n_ocv; k += gsz) {\n"
        "        float v = tab[k];\n"
        "        if (!isfinite(v)) fl |= ST_NONFINITE;\n"
        "        else if (k > 0u && isfinite(tab[k - 1u]) && v < tab[k - 1u]) fl |= ST_RANGE;\n"
        "    }\n"
        "    if (fl != 0u) bat_set_st(st, fl);\n"
        "}\n"
        "\n"
        "static inline bool ekf_psd_gpu(float p00, float p01, float p02,\n"
        "                               float p11, float p12, float p22) {\n"
        "    if (p00 < 0.0f || p11 < 0.0f || p22 < 0.0f) return false;\n"
        "    float sc = p00 > p11 ? p00 : p11;\n"
        "    if (p22 > sc) sc = p22;\n"
        "    if (1.0e-30f > sc) sc = 1.0e-30f;\n"
        "    float a00 = p00 / sc, a01 = p01 / sc, a02 = p02 / sc;\n"
        "    float a11 = p11 / sc, a12 = p12 / sc, a22 = p22 / sc;\n"
        "    float m01 = a00 * a11 - a01 * a01;\n"
        "    float m02 = a00 * a22 - a02 * a02;\n"
        "    float m12 = a11 * a22 - a12 * a12;\n"
        "    float det = a00 * m12 - a01 * (a01 * a22 - a12 * a02) + a02 * (a01 * a12 - a11 * a02);\n"
        "    return isfinite(det) && m01 >= -1.0e-5f && m02 >= -1.0e-5f && m12 >= -1.0e-5f && det >= -1.0e-5f;\n"
        "}\n"
        "\n"
        "kernel void k_ekf_run(device const float *x0_in [[buffer(0)]],\n"
        "                      device const float *p0_in [[buffer(1)]],\n"
        "                      device const float *cfg_in [[buffer(2)]],\n"
        "                      device const float *i_meas [[buffer(3)]],\n"
        "                      device const float *v_meas [[buffer(4)]],\n"
        "                      device const float *ocv_tab [[buffer(5)]],\n"
        "                      device float *soc_out [[buffer(6)]],\n"
        "                      device float *vp_out [[buffer(7)]],\n"
        "                      device float *nis_out [[buffer(8)]],\n"
        "                      device float *state_out [[buffer(9)]],\n"
        "                      device float *met_out [[buffer(10)]],\n"
        "                      device BatStat *st [[buffer(11)]],\n"
        "                      constant BatEkfP &p [[buffer(12)]],\n"
        "                      uint tgid [[threadgroup_position_in_grid]],\n"
        "                      uint ln [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float tg_i[32][33];\n"
        "    threadgroup float tg_v[32][33];\n"
        "    threadgroup float tg_n[32][33];\n"
        "    threadgroup uint tg_ok[32];\n"
        "    const uint b_base = p.b0 + tgid * 32u;\n"
        "    const uint b = b_base + ln;\n"
        "    const bool in_b = (b < p.b1);\n"
        "    const uint nt = p.nt;\n"
        "    const bool has_vp = (p.mask & 1u) != 0u;\n"
        "    const bool has_nis = (p.mask & 2u) != 0u;\n"
        "    const bool need_met = (p.mask & 4u) != 0u;\n"
        "    bool ok = false;\n"
        "    float soc = 0.0f, v1 = 0.0f, v2 = 0.0f;\n"
        "    float P00 = 0.0f, P01 = 0.0f, P02 = 0.0f, P11 = 0.0f, P12 = 0.0f, P22 = 0.0f;\n"
        "    float q_nom = 1.0f, r0_init = 0.0f, r0 = 0.0f, a1 = 1.0f, a2 = 1.0f;\n"
        "    float b1_rc = 0.0f, b2_rc = 0.0f, q_s = 0.0f, q_v1 = 0.0f, q_v2 = 0.0f;\n"
        "    float r_meas = 1.0f, eta_c = 1.0f, soh = 1.0f;\n"
        "    if (in_b) {\n"
        "        device const float *x0 = x0_in + b * 3u;\n"
        "        device const float *p0 = p0_in + b * 6u;\n"
        "        device const float *cf = cfg_in + b * 12u;\n"
        "        uint cfl = 0u;\n"
        "        for (uint i = 0u; i < 3u; i++) if (!isfinite(x0[i])) cfl |= ST_NONFINITE;\n"
        "        for (uint i = 0u; i < 6u; i++) if (!isfinite(p0[i])) cfl |= ST_NONFINITE;\n"
        "        for (uint i = 0u; i < 12u; i++) if (!isfinite(cf[i])) cfl |= ST_NONFINITE;\n"
        "        if (cfl != 0u) {\n"
        "            bat_set_st(st, cfl);\n"
        "        } else {\n"
        "            soc = x0[0]; v1 = x0[1]; v2 = x0[2];\n"
        "            P00 = p0[0]; P01 = p0[1]; P02 = p0[2]; P11 = p0[3]; P12 = p0[4]; P22 = p0[5];\n"
        "            q_nom = cf[0]; r0_init = cf[1]; float r1 = cf[2], c1v = cf[3];\n"
        "            float r2 = cf[4], c2v = cf[5]; q_s = cf[6]; q_v1 = cf[7]; q_v2 = cf[8];\n"
        "            r_meas = cf[9]; eta_c = cf[10]; soh = cf[11]; r0 = r0_init;\n"
        "            if (soc < 0.0f || soc > 1.0f || !ekf_psd_gpu(P00, P01, P02, P11, P12, P22) ||\n"
        "                q_nom <= 0.0f || r0_init < 0.0f || r1 <= 0.0f || c1v <= 0.0f ||\n"
        "                r2 <= 0.0f || c2v <= 0.0f || q_s < 0.0f || q_v1 < 0.0f ||\n"
        "                q_v2 < 0.0f || r_meas <= 0.0f || eta_c <= 0.0f || eta_c > 1.0f ||\n"
        "                soh <= 0.0f || soh > 2.0f) {\n"
        "                bat_set_st(st, ST_RANGE);\n"
        "            } else {\n"
        "                float tau1 = r1 * c1v, tau2 = r2 * c2v;\n"
        "                float dt1 = p.dt / tau1, dt2 = p.dt / tau2, qe0 = q_nom * soh;\n"
        "                if (!isfinite(tau1) || tau1 <= 0.0f || !isfinite(tau2) || tau2 <= 0.0f ||\n"
        "                    !isfinite(dt1) || !isfinite(dt2) || !isfinite(qe0) || qe0 <= 0.0f ||\n"
        "                    !isfinite(p.dt / qe0)) {\n"
        "                    bat_set_st(st, ST_RANGE);\n"
        "                } else {\n"
        "                    float om1 = gpu_one_minus_exp_neg(dt1), om2 = gpu_one_minus_exp_neg(dt2);\n"
        "                    a1 = 1.0f - om1; a2 = 1.0f - om2;\n"
        "                    b1_rc = r1 * om1; b2_rc = r2 * om2;\n"
        "                    ok = true;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (simd_broadcast(bat_has_err(st) ? 1u : 0u, 0) != 0u) ok = false;\n"
        "    tg_ok[ln] = ok ? 1u : 0u;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint n_valid = (b_base < p.b1) ? min(32u, p.b1 - b_base) : 0u;\n"
        "    float i_prev = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    uint faults = 0u;\n"
        "    for (uint t0 = 0u; t0 < nt; t0 += 32u) {\n"
        "        uint chunk = min(32u, nt - t0);\n"
        "        for (uint r = 0u; r < n_valid; r++) {\n"
        "            uint bad_iv = 0u;\n"
        "            if (ln < chunk) {\n"
        "                uint idx = (b_base + r) * nt + (t0 + ln);\n"
        "                float iv = i_meas[idx], vv = v_meas[idx];\n"
        "                if (!isfinite(iv) || !isfinite(vv)) { bad_iv = 1u; iv = 0.0f; vv = 0.0f; }\n"
        "                tg_i[r][ln] = iv; tg_v[r][ln] = vv;\n"
        "            }\n"
        "            if (simd_or(bad_iv) != 0u && ln == 0u) {\n"
        "                bat_set_st(st, ST_NONFINITE); tg_ok[r] = 0u;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ok && tg_ok[ln] != 0u) {\n"
        "            for (uint s = 0u; s < chunk; s++) {\n"
        "                float ik = tg_i[ln][s], vk = tg_v[ln][s];\n"
        "                float eff_e = ik < 0.0f ? eta_c : 1.0f;\n"
        "                float soc_m = soc - (eff_e * p.dt * ik) / (q_nom * soh);\n"
        "                if (!isfinite(soc_m)) { bat_set_st(st, ST_NONFINITE); ok = false; break; }\n"
        "                soc_m = soc_m < 0.0f ? 0.0f : (soc_m > 1.0f ? 1.0f : soc_m);\n"
        "                float v1_m = a1 * v1 + b1_rc * ik, v2_m = a2 * v2 + b2_rc * ik;\n"
        "                float M00 = P00 + q_s, M01 = a1 * P01, M02 = a2 * P02;\n"
        "                float M11 = a1 * a1 * P11 + q_v1, M12 = a1 * a2 * P12, M22 = a2 * a2 * P22 + q_v2;\n"
        "                float ocv, h0;\n"
        "                if (p.n_ocv >= 2u) {\n"
        "                    float pos = soc_m * float(p.n_ocv - 1u);\n"
        "                    uint ti = min(uint(pos), p.n_ocv - 2u);\n"
        "                    float fr = pos - float(ti);\n"
        "                    float u0 = ocv_tab[ti], u1 = ocv_tab[ti + 1u];\n"
        "                    ocv = u0 + fr * (u1 - u0); h0 = (u1 - u0) * float(p.n_ocv - 1u);\n"
        "                } else {\n"
        "                    ocv_ecm(soc_m, ocv, h0);\n"
        "                }\n"
        "                float v_hat = ocv - v1_m - v2_m - r0 * ik;\n"
        "                float inn = vk - v_hat;\n"
        "                float ph0 = M00 * h0 - M01 - M02;\n"
        "                float ph1 = M01 * h0 - M11 - M12;\n"
        "                float ph2 = M02 * h0 - M12 - M22;\n"
        "                float S = h0 * ph0 - ph1 - ph2 + r_meas;\n"
        "                if (!isfinite(S) || S <= 0.0f) { bat_set_st(st, ST_NONFINITE); ok = false; break; }\n"
        "                float K0 = ph0 / S, K1 = ph1 / S, K2 = ph2 / S;\n"
        "                float nis = (inn * inn) / S;\n"
        "                if (nis > p.nis_thr) faults++;\n"
        "                float soc_u = soc_m + K0 * inn;\n"
        "                if (!isfinite(soc_u)) { bat_set_st(st, ST_NONFINITE); ok = false; break; }\n"
        "                soc = soc_u < 0.0f ? 0.0f : (soc_u > 1.0f ? 1.0f : soc_u);\n"
        "                v1 = v1_m + K1 * inn; v2 = v2_m + K2 * inn;\n"
        "                float A00 = 1.0f - K0 * h0, A01 = K0, A02 = K0;\n"
        "                float A10 = -K1 * h0, A11 = 1.0f + K1, A12 = K1;\n"
        "                float A20 = -K2 * h0, A21 = K2, A22 = 1.0f + K2;\n"
        "                float T00 = A00 * M00 + A01 * M01 + A02 * M02;\n"
        "                float T01 = A00 * M01 + A01 * M11 + A02 * M12;\n"
        "                float T02 = A00 * M02 + A01 * M12 + A02 * M22;\n"
        "                float T10 = A10 * M00 + A11 * M01 + A12 * M02;\n"
        "                float T11 = A10 * M01 + A11 * M11 + A12 * M12;\n"
        "                float T12 = A10 * M02 + A11 * M12 + A12 * M22;\n"
        "                float T20 = A20 * M00 + A21 * M01 + A22 * M02;\n"
        "                float T21 = A20 * M01 + A21 * M11 + A22 * M12;\n"
        "                float T22 = A20 * M02 + A21 * M12 + A22 * M22;\n"
        "                P00 = T00 * A00 + T01 * A01 + T02 * A02 + r_meas * K0 * K0;\n"
        "                P01 = 0.5f * ((T00 * A10 + T01 * A11 + T02 * A12) + (T10 * A00 + T11 * A01 + T12 * A02)) + r_meas * K0 * K1;\n"
        "                P02 = 0.5f * ((T00 * A20 + T01 * A21 + T02 * A22) + (T20 * A00 + T21 * A01 + T22 * A02)) + r_meas * K0 * K2;\n"
        "                P11 = T10 * A10 + T11 * A11 + T12 * A12 + r_meas * K1 * K1;\n"
        "                P12 = 0.5f * ((T10 * A20 + T11 * A21 + T12 * A22) + (T20 * A10 + T21 * A11 + T22 * A12)) + r_meas * K1 * K2;\n"
        "                P22 = T20 * A20 + T21 * A21 + T22 * A22 + r_meas * K2 * K2;\n"
        "                if (p.r0_gain > 0.0f && fabs(ik - i_prev) > p.i_min) {\n"
        "                    float dr = (fabs(ik) > 1.0e18f) ? (p.r0_gain * (inn / ik)) : (p.r0_gain * (inn * ik) / (ik * ik + 1.0f));\n"
        "                    float rn = r0 - dr;\n"
        "                    if (!isfinite(rn)) { bat_set_st(st, ST_NONFINITE); ok = false; break; }\n"
        "                    float rl = 0.5f * r0_init, rh = 4.0f * r0_init + 1.0e-4f;\n"
        "                    r0 = rn < rl ? rl : (rn > rh ? rh : rn);\n"
        "                }\n"
        "                if (p.soh_gain > 0.0f && fabs(ik) > p.i_min) {\n"
        "                    float sg = ik > 0.0f ? 1.0f : -1.0f;\n"
        "                    float sn = soh - p.soh_gain * sg * K0 * inn;\n"
        "                    if (!isfinite(sn)) { bat_set_st(st, ST_NONFINITE); ok = false; break; }\n"
        "                    soh = sn < 0.3f ? 0.3f : (sn > 1.2f ? 1.2f : sn);\n"
        "                }\n"
        "                i_prev = ik;\n"
        "                tg_i[ln][s] = soc;\n"
        "                if (has_vp) tg_v[ln][s] = v_hat;\n"
        "                if (has_nis) tg_n[ln][s] = nis;\n"
        "                if (need_met) { ssq_add(sc, ss, soc); if (soc > pk) pk = soc; }\n"
        "            }\n"
        "        }\n"
        "        tg_ok[ln] = ok ? 1u : 0u;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint r = 0u; r < n_valid; r++) {\n"
        "            if (ln < chunk && tg_ok[r] != 0u) {\n"
        "                uint idx = (b_base + r) * nt + (t0 + ln);\n"
        "                soc_out[idx] = tg_i[r][ln];\n"
        "                if (has_vp) vp_out[idx] = tg_v[r][ln];\n"
        "                if (has_nis) nis_out[idx] = tg_n[r][ln];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (in_b && ok) {\n"
        "        if (!isfinite(soc) || !isfinite(v1) || !isfinite(v2) ||\n"
        "            !isfinite(P00) || !isfinite(P01) || !isfinite(P02) ||\n"
        "            !isfinite(P11) || !isfinite(P12) || !isfinite(P22) ||\n"
        "            !isfinite(r0) || !isfinite(soh)) {\n"
        "            bat_set_st(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        bat_add_aux(st, faults);\n"
        "        device float *sr = state_out + b * 12u;\n"
        "        sr[0] = soc; sr[1] = v1; sr[2] = v2;\n"
        "        sr[3] = P00; sr[4] = P01; sr[5] = P02; sr[6] = P11; sr[7] = P12; sr[8] = P22;\n"
        "        sr[9] = r0; sr[10] = soh; sr[11] = float(faults);\n"
        "        if (need_met) {\n"
        "            uint loc = b - p.b0;\n"
        "            met_out[loc * 5u + 0u] = soc;\n"
        "            met_out[loc * 5u + 1u] = soh;\n"
        "            met_out[loc * 5u + 2u] = sc;\n"
        "            met_out[loc * 5u + 3u] = ss;\n"
        "            met_out[loc * 5u + 4u] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Pipeline Cache (MTLMathModeSafe) & Per-Slot MTLSharedEvent Scratch Pool
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_REDUCE_BATCH_MET,
    K_WRITE_SUMMARY,
    K_VAL_FINITE_1D,
    K_SPME_SRAM,
    K_SPME_FAST,
    K_SPME_GEN,
    K_DFN_FAST,
    K_DFN_GEN,
    K_EIS_VAL_FREQS,
    K_EIS_RUN,
    K_AGING_RUN,
    K_TH3D_VAL,
    K_TH3D_Z_FAST,
    K_TH3D_Z_GEN,
    K_TH3D_Y_FAST,
    K_TH3D_Y_GEN,
    K_TH3D_X_128,
    K_TH3D_X_256,
    K_TH3D_RED_PART,
    K_TH3D_RED_FIN,
    K_EKF_VAL_OCV,
    K_EKF_RUN,
    K_COUNT
};

static const char *const k_bat_names[K_COUNT] = {
    "k_zero_u32",     "k_reduce_batch_met", "k_write_summary",
    "k_val_finite_1d","k_spme_sram",        "k_spme_fast",
    "k_spme_gen",     "k_dfn_fast",         "k_dfn_gen",
    "k_eis_val_freqs",
    "k_eis_run",      "k_aging_run",        "k_th3d_val",
    "k_th3d_z_fast",  "k_th3d_z_gen",       "k_th3d_y_fast",
    "k_th3d_y_gen",   "k_th3d_x_128",       "k_th3d_x_256",
    "k_th3d_red_part","k_th3d_red_fin",     "k_ekf_val_ocv",
    "k_ekf_run",
};

typedef struct bat_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct bat_gpu_cache *next;
} bat_gpu_cache;

static pthread_mutex_t g_bat_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static bat_gpu_cache *g_bat_caches = NULL;

static bat_gpu_cache *get_bat_cache(id<MTLDevice> dev, char *msg, size_t sz)
{
    pthread_mutex_lock(&g_bat_cache_lock);
    for (bat_gpu_cache *c = g_bat_caches; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_bat_cache_lock);
            return c;
        }
    }
    NSString *src = [battery_metal_source_part1()
        stringByAppendingString:battery_metal_source_part2()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile battery Metal library");
        pthread_mutex_unlock(&g_bat_cache_lock);
        return NULL;
    }
    bat_gpu_cache *nc = (bat_gpu_cache *)calloc(1u, sizeof(bat_gpu_cache));
    if (nc == NULL) {
        set_msg(msg, sz, "out of memory allocating battery pipeline cache");
        pthread_mutex_unlock(&g_bat_cache_lock);
        return NULL;
    }
    nc->dev = dev;
    nc->lib = lib;
    for (int i = 0; i < K_COUNT; i++) {
        id<MTLFunction> fn =
            [lib newFunctionWithName:[NSString stringWithUTF8String:k_bat_names[i]]];
        if (fn == nil) {
            set_msg(msg, sz, "missing battery Metal kernel function");
            free(nc);
            pthread_mutex_unlock(&g_bat_cache_lock);
            return NULL;
        }
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            set_msg(msg, sz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to create battery Metal PSO");
            free(nc);
            pthread_mutex_unlock(&g_bat_cache_lock);
            return NULL;
        }
        nc->pso[i] = pso;
    }
    nc->next = g_bat_caches;
    g_bat_caches = nc;
    pthread_mutex_unlock(&g_bat_cache_lock);
    return nc;
}

static inline int pso_fits_sg32(bat_gpu_cache *c, int k, uint32_t tg)
{
    id<MTLComputePipelineState> p = c->pso[k];
    return p != nil && p.threadExecutionWidth == 32u &&
           p.maxTotalThreadsPerThreadgroup >= tg;
}

enum { SC_0 = 0, SC_1, SC_2, SC_DUMMY, SC_PRIV_COUNT };
enum { SH_STAT = 0, SH_THX, SH_THY, SH_THZ, SH_COUNT };

typedef struct bat_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} bat_need;

@interface BmBatScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmBatScratch
@end

static int sc_prepare(BmBatScratch *sc, id<MTLDevice> dev, const bat_need *nd)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (nd->priv[i] > (size_t)UINT32_MAX) return 0;
        if (nd->priv[i] > BAT_SCRATCH_MAX_TOTAL - total) return 0;
        total += nd->priv[i];
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (nd->sh[i] > (size_t)UINT32_MAX) return 0;
        if (nd->sh[i] > BAT_SCRATCH_MAX_TOTAL - total) return 0;
        total += nd->sh[i];
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = nd->priv[i];
        if (req == 0u) continue;
        if (sc->_priv[i] == nil || sc->_priv[i].length < req) {
            size_t alloc_sz = req < 64u ? 64u : req;
            id<MTLBuffer> nb =
                [dev newBufferWithLength:alloc_sz
                                 options:MTLResourceStorageModePrivate];
            if (nb == nil) return 0;
            sc->_priv[i] = nb;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = nd->sh[i];
        if (req == 0u) continue;
        if (sc->_sh[i] == nil || sc->_sh[i].length < req) {
            size_t alloc_sz = req < 64u ? 64u : req;
            id<MTLBuffer> nb =
                [dev newBufferWithLength:alloc_sz
                                 options:MTLResourceStorageModeShared];
            if (nb == nil) return 0;
            sc->_sh[i] = nb;
        }
    }
    return 1;
}

@interface BmBatScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmBatScratch *> *_avail;
}
- (BmBatScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmBatScratch *)sc;
@end

@implementation BmBatScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _avail = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmBatScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmBatScratch *picked = nil;
    for (NSUInteger i = 0u; i < _avail.count; i++) {
        BmBatScratch *c = _avail[i];
        if (c.doneEvent.signaledValue >= c.doneSig) {
            picked = c;
            [_avail removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;

    BmBatScratch *ns = [[BmBatScratch alloc] init];
    if (ns == nil) return nil;
    ns.doneEvent = [dev newSharedEvent];
    if (ns.doneEvent == nil) return nil;
    ns.doneSig = 0ull;
    return ns;
}
- (void)recycle:(BmBatScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_avail.count < BAT_POOL_KEEP) {
        [_avail addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Shape-Keyed Warm-Clock EMA HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    BOP_SPME = 0,
    BOP_DFN = 1,
    BOP_EIS = 2,
    BOP_AGING = 3,
    BOP_EKF = 4,
    BOP_COUNT = 5
};
#define BAT_HETERO_SLOTS 8u

typedef struct bat_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
    double frac;
} bat_hetero_track;

struct bm_gpu_battery {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    bat_gpu_cache *cache;
    BmBatScratchPool *pool;
    bm_battery_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    bat_hetero_track tracks[BOP_COUNT][BAT_HETERO_SLOTS];
    uint32_t next_evict[BOP_COUNT];
};

static inline uint64_t bat_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static bat_hetero_track *hetero_find_locked(bm_gpu_battery *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < BAT_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % BAT_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    bat_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_battery *ctx, uint32_t op, uint64_t key,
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
    bat_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    int cpu_strong =
        (tr->gpu_rate > 0.0 && tr->cpu_rate >= 0.35 * tr->gpu_rate);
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
        } else if (tr->frac >= 0.50 || (!cpu_strong && tr->frac >= 0.40)) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac > 0.0 && tr->frac <= 0.30 && cpu_strong) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == BAT_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if (c == 8u) {
        // Warm-clock DVFS re-probe once GPU has ramped out of idle clocks
        *is_probe_out = 1;
        f = (tr->frac <= 0.0 || tr->frac >= 1.0) ? init_frac : tr->frac;
    } else if (c == 9u) {
        *is_probe_out = 1;
        f = (tr->frac <= 0.0) ? init_frac : tr->frac;
    } else if (c == 10u) {
        if (tr->frac >= 0.50 || (!cpu_strong && tr->frac >= 0.40)) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac > 0.0 && tr->frac <= 0.30 && cpu_strong) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if ((c & (BAT_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (tr->split_wall_ns <= 0.0) {
            f = (f <= 0.0) ? 1.0 : 0.0;
        } else if (f <= 0.0) {
            f = BAT_HETERO_MIN_FRAC;
        } else if (f >= 1.0) {
            f = init_frac;
        }
    } else if ((c & (BAT_HETERO_WINDOW - 1u)) == BAT_HETERO_ALONE_TICK) {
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

static void hetero_record(bm_gpu_battery *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    bat_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
                               : (1.0 - BAT_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     BAT_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            (tr->gpu_alone_ns <
                 tr->split_wall_ns * (1.0 - BAT_HETERO_HYSTERESIS) ||
             (tr->frac >= 0.90 && tr->gpu_alone_ns < tr->split_wall_ns))) {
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
                               : (1.0 - BAT_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     BAT_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - BAT_HETERO_HYSTERESIS)) {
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
    double oh = (double)BAT_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double extra = (wall_ns > c_ns * 1.05 && wall_ns > g_ns)
                           ? (wall_ns - g_ns)
                           : 0.0;
        if (extra > 2.0 * oh) extra = 2.0 * oh;
        double eff_g = g_ns + (extra > 0.5 * oh ? extra : 0.5 * oh);
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * BAT_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * BAT_HETERO_SNAP_RATIO) {
            if (tr->gpu_rate > 0.0 &&
                gr > tr->gpu_rate * BAT_HETERO_SNAP_RATIO) {
                // GPU ramped up from cold DVFS clock; drop stale cold baselines
                tr->gpu_alone_ns = 0.0;
                tr->split_wall_ns = wall_ns;
            }
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - BAT_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           BAT_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * BAT_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * BAT_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - BAT_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           BAT_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < BAT_HETERO_MIN_FRAC) nf = BAT_HETERO_MIN_FRAC;
        if (nf > BAT_HETERO_MAX_FRAC) nf = BAT_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - BAT_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - BAT_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= BAT_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static inline void bind_buf_or_dummy(id<MTLComputeCommandEncoder> enc,
                                     bm_battery_buf b, id<MTLBuffer> dummy,
                                     NSUInteger idx)
{
    if (b.buf != NULL) {
        [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off atIndex:idx];
    } else {
        [enc setBuffer:dummy offset:0u atIndex:idx];
    }
}

static int wait_cb_or_spin(id<MTLCommandBuffer> cb, BmBatScratch *sc,
                           uint64_t sig, int want_gpu_ns, double *gpu_ns_out)
{
    if (want_gpu_ns) {
        [cb waitUntilCompleted];
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1.0e9;
        *gpu_ns_out = dt > 0.0 ? dt : 0.0;
    } else {
        *gpu_ns_out = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        while (sc.doneEvent.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > BAT_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
    }
    return cb.status == MTLCommandBufferStatusError ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Context Create / Free / Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_battery_create(void *device, void *queue,
                                bm_battery_mode mode, bm_gpu_battery **out,
                                char *message, size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (device == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid device or battery mode");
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
    bat_gpu_cache *cache = get_bat_cache(dev, message, message_size);
    if (cache == NULL) return BM_ERR_METAL;

    BmBatScratchPool *pool = [[BmBatScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory creating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_battery *ctx = (bm_gpu_battery *)calloc(1u, sizeof(bm_gpu_battery));
    if (ctx == NULL) {
        set_msg(message, message_size,
                "out of memory allocating battery context");
        return BM_ERR_MEMORY;
    }
    ctx->dev = dev;
    ctx->queue = q;
    ctx->cache = cache;
    ctx->pool = pool;
    ctx->mode = mode;
    ctx->split_override = 0.0f;
    pthread_mutex_init(&ctx->cal_lock, NULL);
    *out = ctx;
    return BM_OK;
}

void bm_gpu_battery_free(bm_gpu_battery *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_battery_set_split(bm_gpu_battery *ctx, float gpu_frac)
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
// PILLAR 1 GPU & HETERO: Batched SPMe
// ===========================================================================

static bm_status validate_spme_bufs(
    bm_gpu_battery *ctx, bm_battery_buf cell_cfg, bm_battery_buf i_app_in,
    bm_battery_buf v_out, bm_battery_buf cs_n_out, bm_battery_buf cs_p_out,
    bm_battery_buf ce_out, bm_battery_buf summary_out, bm_battery_buf summary,
    const bm_battery_spme_params *params, int *any_priv_out)
{
    bm_status st = bm_battery_spme_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, Nt = params->n_steps;
    const uint64_t Nr = params->n_r == 0u ? 16u : params->n_r;
    const uint64_t Ne = params->n_e == 0u ? 12u : params->n_e;
    const int sh_i = (params->flags & BM_BATTERY_SPME_FLAG_SHARED_CURRENT) != 0u;
    const size_t sz_cfg = (size_t)(B * BM_BATTERY_SPME_CFG_STRIDE * 4ull);
    const size_t sz_i = (size_t)((sh_i ? Nt : B * Nt) * 4ull);
    const size_t sz_v = (size_t)(B * Nt * 4ull);
    const size_t sz_r = (size_t)(B * Nr * 4ull);
    const size_t sz_e = (size_t)(B * Ne * 4ull);
    const size_t sz_s = (size_t)(B * BM_BATTERY_SPME_SUM_STRIDE * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)cell_cfg.buf, cell_cfg.off, sz_cfg) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)i_app_in.buf, i_app_in.off, sz_i) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)v_out.buf, v_out.off, sz_v)) {
        return BM_ERR_ARG;
    }
    if (summary_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary_out.buf, summary_out.off, sz_s)) {
        return BM_ERR_ARG;
    }
    if (cs_n_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cs_n_out.buf, cs_n_out.off, sz_r)) {
        return BM_ERR_ARG;
    }
    if (cs_p_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cs_p_out.buf, cs_p_out.off, sz_r)) {
        return BM_ERR_ARG;
    }
    if (ce_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)ce_out.buf, ce_out.off, sz_e)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, BAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bat_mtl_range ins[2] = {
        {(__bridge id<MTLBuffer>)cell_cfg.buf, cell_cfg.off, sz_cfg},
        {(__bridge id<MTLBuffer>)i_app_in.buf, i_app_in.off, sz_i},
    };
    bat_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)v_out.buf, v_out.off, sz_v},
        {(__bridge id<MTLBuffer>)cs_n_out.buf, cs_n_out.off, cs_n_out.buf ? sz_r : 0u},
        {(__bridge id<MTLBuffer>)cs_p_out.buf, cs_p_out.off, cs_p_out.buf ? sz_r : 0u},
        {(__bridge id<MTLBuffer>)ce_out.buf, ce_out.off, ce_out.buf ? sz_e : 0u},
        {(__bridge id<MTLBuffer>)summary_out.buf, summary_out.off, summary_out.buf ? sz_s : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? BAT_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 2u; i++) if (is_private_buf(ins[i].buf)) priv = 1;
        for (size_t i = 0u; i < 6u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status spme_encode_core(
    bm_gpu_battery *ctx, id<MTLCommandBuffer> cb, BmBatScratch *sc,
    bm_battery_buf cell_cfg, bm_battery_buf i_app_in, bm_battery_buf v_out,
    bm_battery_buf cs_n_out, bm_battery_buf cs_p_out, bm_battery_buf ce_out,
    bm_battery_buf summary_out, bm_battery_buf summary,
    const bm_battery_spme_params *params, uint32_t b0, uint32_t b1,
    int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const uint32_t nr = params->n_r == 0u ? 16u : params->n_r;
    const uint32_t ne = params->n_e == 0u ? 12u : params->n_e;
    const int k_id = (nr <= 16u && ne <= 12u)
                         ? K_SPME_SRAM
                         : ((nr <= 24u && ne <= 18u) ? K_SPME_FAST : K_SPME_GEN);
    if (!pso_fits_sg32(ctx->cache, k_id, 32u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u) ||
        !pso_fits_sg32(ctx->cache, K_VAL_FINITE_1D, 128u)) {
        return BM_ERR_METAL;
    }

    bat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] =
        (need_metrics || summary.buf != NULL) ? (size_t)nb * 5u * sizeof(float) : 64u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(BatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(BatStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    const int sh_i = (params->flags & BM_BATTERY_SPME_FLAG_SHARED_CURRENT) != 0u;
    if (sh_i) {
        uint32_t nt = params->n_steps;
        uint32_t tgs = div_up(nt < 65536u ? nt : 65536u, 128u);
        [enc setComputePipelineState:ctx->cache->pso[K_VAL_FINITE_1D]];
        bind_buf_or_dummy(enc, i_app_in, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nt length:sizeof nt atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    const float d_e = params->d_e == 0.0f ? 7.5e-10f : params->d_e;
    const float k_e = params->kappa_e == 0.0f ? 1.1f : params->kappa_e;
    const float een = params->eps_en == 0.0f ? 0.30f : params->eps_en;
    const float ees = params->eps_es == 0.0f ? 0.40f : params->eps_es;
    const float eep = params->eps_ep == 0.0f ? 0.30f : params->eps_ep;
    BatSpmeP sp;
    memset(&sp, 0, sizeof sp);
    sp.b0 = b0;
    sp.b1 = b1;
    sp.nt = params->n_steps;
    sp.nr = nr;
    sp.ne = ne;
    sp.nen = ne / 3u;
    sp.nes = ne / 3u;
    sp.nep = ne - sp.nen - sp.nes;
    sp.mask = (sh_i ? 1u : 0u) | (cs_n_out.buf ? 2u : 0u) |
              (cs_p_out.buf ? 4u : 0u) | (ce_out.buf ? 8u : 0u) |
              ((need_metrics || summary.buf != NULL) ? 16u : 0u) |
              (summary_out.buf ? 32u : 0u);
    sp.dt = params->dt;
    sp.theta = (params->flags & BM_BATTERY_SPME_FLAG_BACKWARD_EULER) ? 1.0f : 0.5f;
    sp.cs_nm = params->cs_n_max == 0.0f ? 30555.0f : params->cs_n_max;
    sp.cs_pm = params->cs_p_max == 0.0f ? 51554.0f : params->cs_p_max;
    sp.d_e = d_e;
    sp.k_e = k_e;
    sp.tp = params->t_plus == 0.0f ? 0.363f : params->t_plus;
    sp.een = een;
    sp.ees = ees;
    sp.eep = eep;
    sp.ke_n = k_e * powf(een, 1.5f);
    sp.ke_s = k_e * powf(ees, 1.5f);
    sp.ke_p = k_e * powf(eep, 1.5f);
    sp.de_n = d_e * powf(een, 1.5f);
    sp.de_s = d_e * powf(ees, 1.5f);
    sp.de_p = d_e * powf(eep, 1.5f);

    [enc setComputePipelineState:ctx->cache->pso[k_id]];
    bind_buf_or_dummy(enc, cell_cfg, dummy, 0);
    bind_buf_or_dummy(enc, i_app_in, dummy, 1);
    bind_buf_or_dummy(enc, v_out, dummy, 2);
    bind_buf_or_dummy(enc, cs_n_out, dummy, 3);
    bind_buf_or_dummy(enc, cs_p_out, dummy, 4);
    bind_buf_or_dummy(enc, ce_out, dummy, 5);
    bind_buf_or_dummy(enc, summary_out, dummy, 6);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:7];
    [enc setBuffer:st_buf offset:0u atIndex:8];
    [enc setBytes:&sp length:sizeof sp atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nb, 32u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if ((sp.mask & 16u) != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t meta[2] = {nb, nb * params->n_steps};
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:meta length:sizeof meta atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_battery_spme_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf cell_cfg,
    bm_battery_buf i_app_in, bm_battery_buf v_out, bm_battery_buf cs_n_out,
    bm_battery_buf cs_p_out, bm_battery_buf ce_out, bm_battery_buf summary_out,
    bm_battery_buf summary, const bm_battery_spme_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_spme_bufs(ctx, cell_cfg, i_app_in, v_out, cs_n_out,
                                      cs_p_out, ce_out, summary_out, summary,
                                      params, NULL);
    if (st != BM_OK) return st;

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = spme_encode_core(ctx, mcb, sc, cell_cfg, i_app_in, v_out, cs_n_out,
                          cs_p_out, ce_out, summary_out, summary, params, 0u,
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

bm_status bm_gpu_battery_spme_f32(bm_gpu_battery *ctx, bm_battery_buf cell_cfg,
                                  bm_battery_buf i_app_in, bm_battery_buf v_out,
                                  bm_battery_buf cs_n_out,
                                  bm_battery_buf cs_p_out,
                                  bm_battery_buf ce_out,
                                  bm_battery_buf summary_out,
                                  const bm_battery_spme_params *params,
                                  bm_battery_info *info)
{
    int any_priv = 0;
    bm_battery_buf nb_null = {NULL, 0u};
    bm_status st = validate_spme_bufs(ctx, cell_cfg, i_app_in, v_out, cs_n_out,
                                      cs_p_out, ce_out, summary_out, nb_null,
                                      params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BATTERY_CPU || ctx->mode == BM_BATTERY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_battery_mode eff = ctx->mode;
    if (eff == BM_BATTERY_AUTO) {
        eff = auto_batch_mode(params->batch, BAT_AUTO_CPU_MAX_BATCH_SPME, 128u,
                              any_priv);
    }
    if (eff == BM_BATTERY_CPU) {
        return bm_cpu_battery_spme_f32(
            shared_f32_ro(cell_cfg), shared_f32_ro(i_app_in),
            shared_f32_rw(v_out), shared_f32_rw(cs_n_out),
            shared_f32_rw(cs_p_out), shared_f32_rw(ce_out),
            shared_f32_rw(summary_out), params, info);
    }

    const uint32_t B = params->batch, Nt = params->n_steps;
    const uint32_t Nr = params->n_r == 0u ? 16u : params->n_r;
    const uint32_t Ne = params->n_e == 0u ? 12u : params->n_e;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.55;
    if (eff == BM_BATTERY_HETERO) {
        key = bat_shape_key(BOP_SPME, B, Nt, ((uint64_t)Nr << 16) | Ne, params->flags);
        double frac = hetero_choose_frac(ctx, BOP_SPME, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_battery_spme_f32(
                shared_f32_ro(cell_cfg), shared_f32_ro(i_app_in),
                shared_f32_rw(v_out), shared_f32_rw(cs_n_out),
                shared_f32_rw(cs_p_out), shared_f32_rw(ce_out),
                shared_f32_rw(summary_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, BOP_SPME, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            bat_out_stride outs[5] = {
                {v_out, (uint64_t)Nt * 4ull},
                {cs_n_out, cs_n_out.buf ? (uint64_t)Nr * 4ull : 0ull},
                {cs_p_out, cs_p_out.buf ? (uint64_t)Nr * 4ull : 0ull},
                {ce_out, ce_out.buf ? (uint64_t)Ne * 4ull : 0ull},
                {summary_out, summary_out.buf ? BM_BATTERY_SPME_SUM_STRIDE * 4ull : 0ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 5u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = spme_encode_core(ctx, cb, sc, cell_cfg, i_app_in, v_out, cs_n_out,
                          cs_p_out, ce_out, summary_out, nb_null, params, 0u,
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
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_battery_cpu_spme_range(
            shared_f32_ro(cell_cfg), shared_f32_ro(i_app_in),
            shared_f32_rw(v_out), shared_f32_rw(cs_n_out),
            shared_f32_rw(cs_p_out), shared_f32_rw(ce_out),
            shared_f32_rw(summary_out), params, split, B, &c_tot, &c_aux, &c_sc,
            &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    int cb_ok = wait_cb_or_spin(cb, sc, sig,
                                info != NULL || (split < B && is_probe != 0),
                                &gpu_ns);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb_ok ? BM_OK : BM_ERR_GPU;
    BatStatHost sh = *(const BatStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_BATTERY_HETERO && is_probe != 0) {
        hetero_record(ctx, BOP_SPME, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iters_used = Nt;
        info->aux_count = Nr;
        info->total_value = (double)sh.total_val + c_tot;
        info->aux_value = (double)sh.aux_val + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq_sc, sh.ssq_ss, c_sc, c_ss, (size_t)B * Nt);
        info->output_peak =
            (double)sh.peak_val > c_pk ? (double)sh.peak_val : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}

// ===========================================================================
// PILLAR 2 GPU & HETERO: Doyle-Fuller-Newman P2D Porous-Electrode Solver
// ===========================================================================

static bm_status validate_dfn_bufs(
    bm_gpu_battery *ctx, bm_battery_buf cell_cfg, bm_battery_buf i_app_in,
    bm_battery_buf v_out, bm_battery_buf ce_out, bm_battery_buf phi_e_out,
    bm_battery_buf phi_s_out, bm_battery_buf j_out, bm_battery_buf cs_surf_out,
    bm_battery_buf summary_out, bm_battery_buf summary,
    const bm_battery_dfn_params *params, int *any_priv_out)
{
    bm_status st = bm_battery_dfn_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, Nt = params->n_steps;
    const uint64_t Nx = (params->n_n == 0u ? 10u : params->n_n) +
                        (params->n_s == 0u ? 6u : params->n_s) +
                        (params->n_p == 0u ? 10u : params->n_p);
    const int sh_i = (params->flags & BM_BATTERY_DFN_FLAG_SHARED_CURRENT) != 0u;
    const size_t sz_cfg = (size_t)(B * BM_BATTERY_DFN_CFG_STRIDE * 4ull);
    const size_t sz_i = (size_t)((sh_i ? Nt : B * Nt) * 4ull);
    const size_t sz_v = (size_t)(B * Nt * 4ull);
    const size_t sz_x = (size_t)(B * Nx * 4ull);
    const size_t sz_s = (size_t)(B * BM_BATTERY_DFN_SUM_STRIDE * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)cell_cfg.buf, cell_cfg.off, sz_cfg) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)i_app_in.buf, i_app_in.off, sz_i) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)v_out.buf, v_out.off, sz_v)) {
        return BM_ERR_ARG;
    }
    if (summary_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary_out.buf, summary_out.off, sz_s)) return BM_ERR_ARG;
    if (ce_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)ce_out.buf, ce_out.off, sz_x)) return BM_ERR_ARG;
    if (phi_e_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)phi_e_out.buf, phi_e_out.off, sz_x)) return BM_ERR_ARG;
    if (phi_s_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)phi_s_out.buf, phi_s_out.off, sz_x)) return BM_ERR_ARG;
    if (j_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)j_out.buf, j_out.off, sz_x)) return BM_ERR_ARG;
    if (cs_surf_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)cs_surf_out.buf, cs_surf_out.off, sz_x)) return BM_ERR_ARG;
    if (summary.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, BAT_SUM_BYTES)) return BM_ERR_ARG;

    bat_mtl_range ins[2] = {
        {(__bridge id<MTLBuffer>)cell_cfg.buf, cell_cfg.off, sz_cfg},
        {(__bridge id<MTLBuffer>)i_app_in.buf, i_app_in.off, sz_i},
    };
    bat_mtl_range outs[8] = {
        {(__bridge id<MTLBuffer>)v_out.buf, v_out.off, sz_v},
        {(__bridge id<MTLBuffer>)ce_out.buf, ce_out.off, ce_out.buf ? sz_x : 0u},
        {(__bridge id<MTLBuffer>)phi_e_out.buf, phi_e_out.off, phi_e_out.buf ? sz_x : 0u},
        {(__bridge id<MTLBuffer>)phi_s_out.buf, phi_s_out.off, phi_s_out.buf ? sz_x : 0u},
        {(__bridge id<MTLBuffer>)j_out.buf, j_out.off, j_out.buf ? sz_x : 0u},
        {(__bridge id<MTLBuffer>)cs_surf_out.buf, cs_surf_out.off, cs_surf_out.buf ? sz_x : 0u},
        {(__bridge id<MTLBuffer>)summary_out.buf, summary_out.off, summary_out.buf ? sz_s : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? BAT_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 8u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 2u; i++) if (is_private_buf(ins[i].buf)) priv = 1;
        for (size_t i = 0u; i < 8u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status dfn_encode_core(
    bm_gpu_battery *ctx, id<MTLCommandBuffer> cb, BmBatScratch *sc,
    bm_battery_buf cell_cfg, bm_battery_buf i_app_in, bm_battery_buf v_out,
    bm_battery_buf ce_out, bm_battery_buf phi_e_out, bm_battery_buf phi_s_out,
    bm_battery_buf j_out, bm_battery_buf cs_surf_out,
    bm_battery_buf summary_out, bm_battery_buf summary,
    const bm_battery_dfn_params *params, uint32_t b0, uint32_t b1,
    int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const uint32_t nn = params->n_n == 0u ? 10u : params->n_n;
    const uint32_t ns = params->n_s == 0u ? 6u : params->n_s;
    const uint32_t np = params->n_p == 0u ? 10u : params->n_p;
    const uint32_t nx = nn + ns + np;
    const uint32_t nr = params->n_r == 0u ? 8u : params->n_r;
    const int k_id = (nx <= 32u && nr <= 8u) ? K_DFN_FAST : K_DFN_GEN;
    if (!pso_fits_sg32(ctx->cache, k_id, 32u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u) ||
        !pso_fits_sg32(ctx->cache, K_VAL_FINITE_1D, 128u)) {
        return BM_ERR_METAL;
    }

    bat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] =
        (need_metrics || summary.buf != NULL) ? (size_t)nb * 5u * sizeof(float) : 64u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(BatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(BatStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    const int sh_i = (params->flags & BM_BATTERY_DFN_FLAG_SHARED_CURRENT) != 0u;
    if (sh_i) {
        uint32_t nt = params->n_steps;
        uint32_t tgs = div_up(nt < 65536u ? nt : 65536u, 128u);
        [enc setComputePipelineState:ctx->cache->pso[K_VAL_FINITE_1D]];
        bind_buf_or_dummy(enc, i_app_in, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nt length:sizeof nt atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    const float d_e = params->d_e == 0.0f ? 7.5e-10f : params->d_e;
    const float k_e = params->kappa_e == 0.0f ? 1.1f : params->kappa_e;
    const float een = params->eps_en == 0.0f ? 0.30f : params->eps_en;
    const float ees = params->eps_es == 0.0f ? 0.40f : params->eps_es;
    const float eep = params->eps_ep == 0.0f ? 0.30f : params->eps_ep;
    BatDfnP dp;
    memset(&dp, 0, sizeof dp);
    dp.b0 = b0;
    dp.b1 = b1;
    dp.nt = params->n_steps;
    dp.nn = nn;
    dp.ns = ns;
    dp.np = np;
    dp.nr = nr;
    dp.max_nwt = params->max_newton == 0u ? 12u : params->max_newton;
    dp.mask = (sh_i ? 1u : 0u) |
              ((params->flags & BM_BATTERY_DFN_FLAG_FIXED_ITERS) ? 2u : 0u) |
              (ce_out.buf ? 4u : 0u) | (phi_e_out.buf ? 8u : 0u) |
              (phi_s_out.buf ? 16u : 0u) | (j_out.buf ? 32u : 0u) |
              (cs_surf_out.buf ? 64u : 0u) |
              ((need_metrics || summary.buf != NULL) ? 128u : 0u) |
              (summary_out.buf ? 256u : 0u);
    dp.dt = params->dt;
    dp.tol = params->tol == 0.0f ? 1.0e-5f : params->tol;
    dp.cs_nm = params->cs_n_max == 0.0f ? 30555.0f : params->cs_n_max;
    dp.cs_pm = params->cs_p_max == 0.0f ? 51554.0f : params->cs_p_max;
    dp.d_e = d_e;
    dp.k_e = k_e;
    dp.tp = params->t_plus == 0.0f ? 0.363f : params->t_plus;
    dp.een = een;
    dp.ees = ees;
    dp.eep = eep;
    dp.sig_n_raw = params->sigma_n == 0.0f ? 100.0f : params->sigma_n;
    dp.sig_p_raw = params->sigma_p == 0.0f ? 10.0f : params->sigma_p;
    dp.ke_n = k_e * powf(een, 1.5f);
    dp.ke_s = k_e * powf(ees, 1.5f);
    dp.ke_p = k_e * powf(eep, 1.5f);
    dp.de_n = d_e * powf(een, 1.5f);
    dp.de_s = d_e * powf(ees, 1.5f);
    dp.de_p = d_e * powf(eep, 1.5f);

    [enc setComputePipelineState:ctx->cache->pso[k_id]];
    bind_buf_or_dummy(enc, cell_cfg, dummy, 0);
    bind_buf_or_dummy(enc, i_app_in, dummy, 1);
    bind_buf_or_dummy(enc, v_out, dummy, 2);
    bind_buf_or_dummy(enc, ce_out, dummy, 3);
    bind_buf_or_dummy(enc, phi_e_out, dummy, 4);
    bind_buf_or_dummy(enc, phi_s_out, dummy, 5);
    bind_buf_or_dummy(enc, j_out, dummy, 6);
    bind_buf_or_dummy(enc, cs_surf_out, dummy, 7);
    bind_buf_or_dummy(enc, summary_out, dummy, 8);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:9];
    [enc setBuffer:st_buf offset:0u atIndex:10];
    [enc setBytes:&dp length:sizeof dp atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if ((dp.mask & 128u) != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t meta[2] = {nb, nb * params->n_steps};
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:meta length:sizeof meta atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_battery_dfn_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf cell_cfg,
    bm_battery_buf i_app_in, bm_battery_buf v_out, bm_battery_buf ce_out,
    bm_battery_buf phi_e_out, bm_battery_buf phi_s_out, bm_battery_buf j_out,
    bm_battery_buf cs_surf_out, bm_battery_buf summary_out,
    bm_battery_buf summary, const bm_battery_dfn_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_dfn_bufs(ctx, cell_cfg, i_app_in, v_out, ce_out,
                                     phi_e_out, phi_s_out, j_out, cs_surf_out,
                                     summary_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = dfn_encode_core(ctx, mcb, sc, cell_cfg, i_app_in, v_out, ce_out,
                         phi_e_out, phi_s_out, j_out, cs_surf_out, summary_out,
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

bm_status bm_gpu_battery_dfn_f32(bm_gpu_battery *ctx, bm_battery_buf cell_cfg,
                                 bm_battery_buf i_app_in, bm_battery_buf v_out,
                                 bm_battery_buf ce_out,
                                 bm_battery_buf phi_e_out,
                                 bm_battery_buf phi_s_out, bm_battery_buf j_out,
                                 bm_battery_buf cs_surf_out,
                                 bm_battery_buf summary_out,
                                 const bm_battery_dfn_params *params,
                                 bm_battery_info *info)
{
    int any_priv = 0;
    bm_battery_buf nb_null = {NULL, 0u};
    bm_status st = validate_dfn_bufs(ctx, cell_cfg, i_app_in, v_out, ce_out,
                                     phi_e_out, phi_s_out, j_out, cs_surf_out,
                                     summary_out, nb_null, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BATTERY_CPU || ctx->mode == BM_BATTERY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_battery_mode eff = ctx->mode;
    if (eff == BM_BATTERY_AUTO) {
        eff = auto_batch_mode(params->batch, BAT_AUTO_CPU_MAX_BATCH_DFN, 32u,
                              any_priv);
    }
    if (eff == BM_BATTERY_CPU) {
        return bm_cpu_battery_dfn_f32(
            shared_f32_ro(cell_cfg), shared_f32_ro(i_app_in),
            shared_f32_rw(v_out), shared_f32_rw(ce_out),
            shared_f32_rw(phi_e_out), shared_f32_rw(phi_s_out),
            shared_f32_rw(j_out), shared_f32_rw(cs_surf_out),
            shared_f32_rw(summary_out), params, info);
    }

    const uint32_t B = params->batch, Nt = params->n_steps;
    const uint32_t Nx = (params->n_n == 0u ? 10u : params->n_n) +
                        (params->n_s == 0u ? 6u : params->n_s) +
                        (params->n_p == 0u ? 10u : params->n_p);
    const uint32_t Nr = params->n_r == 0u ? 8u : params->n_r;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.85;
    if (eff == BM_BATTERY_HETERO) {
        key = bat_shape_key(BOP_DFN, B, Nt, ((uint64_t)Nx << 16) | Nr, params->flags);
        double frac = hetero_choose_frac(ctx, BOP_DFN, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_battery_dfn_f32(
                shared_f32_ro(cell_cfg), shared_f32_ro(i_app_in),
                shared_f32_rw(v_out), shared_f32_rw(ce_out),
                shared_f32_rw(phi_e_out), shared_f32_rw(phi_s_out),
                shared_f32_rw(j_out), shared_f32_rw(cs_surf_out),
                shared_f32_rw(summary_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, BOP_DFN, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            bat_out_stride outs[7] = {
                {v_out, (uint64_t)Nt * 4ull},
                {ce_out, ce_out.buf ? (uint64_t)Nx * 4ull : 0ull},
                {phi_e_out, phi_e_out.buf ? (uint64_t)Nx * 4ull : 0ull},
                {phi_s_out, phi_s_out.buf ? (uint64_t)Nx * 4ull : 0ull},
                {j_out, j_out.buf ? (uint64_t)Nx * 4ull : 0ull},
                {cs_surf_out, cs_surf_out.buf ? (uint64_t)Nx * 4ull : 0ull},
                {summary_out, summary_out.buf ? BM_BATTERY_DFN_SUM_STRIDE * 4ull : 0ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 7u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = dfn_encode_core(ctx, cb, sc, cell_cfg, i_app_in, v_out, ce_out,
                         phi_e_out, phi_s_out, j_out, cs_surf_out, summary_out,
                         nb_null, params, 0u, split, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    uint32_t c_mit = 0u;
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_battery_cpu_dfn_range(
            shared_f32_ro(cell_cfg), shared_f32_ro(i_app_in),
            shared_f32_rw(v_out), shared_f32_rw(ce_out),
            shared_f32_rw(phi_e_out), shared_f32_rw(phi_s_out),
            shared_f32_rw(j_out), shared_f32_rw(cs_surf_out),
            shared_f32_rw(summary_out), params, split, B, &c_mit, &c_tot,
            &c_aux, &c_sc, &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    int cb_ok = wait_cb_or_spin(cb, sc, sig,
                                info != NULL || (split < B && is_probe != 0),
                                &gpu_ns);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb_ok ? BM_OK : BM_ERR_GPU;
    BatStatHost sh = *(const BatStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_BATTERY_HETERO && is_probe != 0) {
        hetero_record(ctx, BOP_DFN, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iters_used = sh.max_iters > c_mit ? sh.max_iters : c_mit;
        info->aux_count = Nx;
        info->total_value = (double)sh.total_val + c_tot;
        info->aux_value = (double)sh.aux_val + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq_sc, sh.ssq_ss, c_sc, c_ss, (size_t)B * Nt);
        info->output_peak =
            (double)sh.peak_val > c_pk ? (double)sh.peak_val : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}

// ===========================================================================
// PILLAR 3 GPU & HETERO: Batched Complex EIS Frequency-Domain Solver
// ===========================================================================

static bm_status validate_eis_bufs(
    bm_gpu_battery *ctx, bm_battery_buf cell_eis_in, bm_battery_buf freq_hz_in,
    bm_battery_buf z_re_out, bm_battery_buf z_im_out,
    bm_battery_buf features_out, bm_battery_buf summary,
    const bm_battery_eis_params *params, int *any_priv_out)
{
    bm_status st = bm_battery_eis_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, Nf = params->n_freqs;
    const size_t sz_cfg = (size_t)(B * BM_BATTERY_EIS_CFG_STRIDE * 4ull);
    const size_t sz_f = (size_t)(Nf * 4ull);
    const size_t sz_z = (size_t)(B * Nf * 4ull);
    const size_t sz_ft = (size_t)(B * BM_BATTERY_EIS_FEAT_STRIDE * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)cell_eis_in.buf, cell_eis_in.off, sz_cfg) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)freq_hz_in.buf, freq_hz_in.off, sz_f) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)z_re_out.buf, z_re_out.off, sz_z) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)z_im_out.buf, z_im_out.off, sz_z)) {
        return BM_ERR_ARG;
    }
    if (features_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)features_out.buf, features_out.off, sz_ft)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, BAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bat_mtl_range ins[2] = {
        {(__bridge id<MTLBuffer>)cell_eis_in.buf, cell_eis_in.off, sz_cfg},
        {(__bridge id<MTLBuffer>)freq_hz_in.buf, freq_hz_in.off, sz_f},
    };
    bat_mtl_range outs[4] = {
        {(__bridge id<MTLBuffer>)z_re_out.buf, z_re_out.off, sz_z},
        {(__bridge id<MTLBuffer>)z_im_out.buf, z_im_out.off, sz_z},
        {(__bridge id<MTLBuffer>)features_out.buf, features_out.off, features_out.buf ? sz_ft : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? BAT_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 2u; i++) if (is_private_buf(ins[i].buf)) priv = 1;
        for (size_t i = 0u; i < 4u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status eis_encode_core(
    bm_gpu_battery *ctx, id<MTLCommandBuffer> cb, BmBatScratch *sc,
    bm_battery_buf cell_eis_in, bm_battery_buf freq_hz_in,
    bm_battery_buf z_re_out, bm_battery_buf z_im_out,
    bm_battery_buf features_out, bm_battery_buf summary,
    const bm_battery_eis_params *params, uint32_t b0, uint32_t b1,
    int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    if (!pso_fits_sg32(ctx->cache, K_EIS_VAL_FREQS, 128u) ||
        !pso_fits_sg32(ctx->cache, K_EIS_RUN, 32u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    bat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] =
        (need_metrics || summary.buf != NULL) ? (size_t)nb * 5u * sizeof(float) : 64u;
    need.priv[SC_1] = (size_t)params->n_freqs * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(BatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(BatStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    uint32_t nf = params->n_freqs;
    [enc setComputePipelineState:ctx->cache->pso[K_EIS_VAL_FREQS]];
    bind_buf_or_dummy(enc, freq_hz_in, dummy, 0);
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&nf length:sizeof nf atIndex:2];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nf, 128u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    BatEisP ep;
    memset(&ep, 0, sizeof ep);
    ep.b0 = b0;
    ep.b1 = b1;
    ep.nf = nf;
    ep.model = (uint32_t)params->model;
    ep.mask = ((params->flags & BM_BATTERY_EIS_FLAG_BLOCKING_WARBURG) ? 1u : 0u) |
              ((params->flags & BM_BATTERY_EIS_FLAG_KRAMERS_KRONIG) ? 2u : 0u) |
              ((need_metrics || summary.buf != NULL) ? 4u : 0u) |
              (features_out.buf ? 8u : 0u);

    [enc setComputePipelineState:ctx->cache->pso[K_EIS_RUN]];
    bind_buf_or_dummy(enc, cell_eis_in, dummy, 0);
    bind_buf_or_dummy(enc, freq_hz_in, dummy, 1);
    bind_buf_or_dummy(enc, z_re_out, dummy, 2);
    bind_buf_or_dummy(enc, z_im_out, dummy, 3);
    bind_buf_or_dummy(enc, features_out, dummy, 4);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];
    [enc setBuffer:st_buf offset:0u atIndex:6];
    [enc setBytes:&ep length:sizeof ep atIndex:7];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if ((ep.mask & 4u) != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t meta[2] = {nb, nb * nf};
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:meta length:sizeof meta atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_battery_eis_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf cell_eis_in,
    bm_battery_buf freq_hz_in, bm_battery_buf z_re_out, bm_battery_buf z_im_out,
    bm_battery_buf features_out, bm_battery_buf summary,
    const bm_battery_eis_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_eis_bufs(ctx, cell_eis_in, freq_hz_in, z_re_out,
                                     z_im_out, features_out, summary, params,
                                     NULL);
    if (st != BM_OK) return st;

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = eis_encode_core(ctx, mcb, sc, cell_eis_in, freq_hz_in, z_re_out,
                         z_im_out, features_out, summary, params, 0u,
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

bm_status bm_gpu_battery_eis_f32(bm_gpu_battery *ctx,
                                 bm_battery_buf cell_eis_in,
                                 bm_battery_buf freq_hz_in,
                                 bm_battery_buf z_re_out,
                                 bm_battery_buf z_im_out,
                                 bm_battery_buf features_out,
                                 const bm_battery_eis_params *params,
                                 bm_battery_info *info)
{
    int any_priv = 0;
    bm_battery_buf nb_null = {NULL, 0u};
    bm_status st = validate_eis_bufs(ctx, cell_eis_in, freq_hz_in, z_re_out,
                                     z_im_out, features_out, nb_null, params,
                                     &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BATTERY_CPU || ctx->mode == BM_BATTERY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_battery_mode eff = ctx->mode;
    if (eff == BM_BATTERY_AUTO) {
        const uint64_t work =
            (uint64_t)params->batch * (params->n_freqs == 0u ? 1u : params->n_freqs);
        eff = any_priv ? BM_BATTERY_GPU
                       : (work <= BAT_AUTO_CPU_MAX_WORK_EIS
                              ? BM_BATTERY_CPU
                              : (params->batch >= 256u ? BM_BATTERY_HETERO
                                                       : BM_BATTERY_GPU));
    }
    if (eff == BM_BATTERY_CPU) {
        return bm_cpu_battery_eis_f32(
            shared_f32_ro(cell_eis_in), shared_f32_ro(freq_hz_in),
            shared_f32_rw(z_re_out), shared_f32_rw(z_im_out),
            shared_f32_rw(features_out), params, info);
    }

    const uint32_t B = params->batch, Nf = params->n_freqs;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.92;
    if (eff == BM_BATTERY_HETERO) {
        key = bat_shape_key(BOP_EIS, B, Nf, (uint64_t)params->model, params->flags);
        double frac = hetero_choose_frac(ctx, BOP_EIS, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_battery_eis_f32(
                shared_f32_ro(cell_eis_in), shared_f32_ro(freq_hz_in),
                shared_f32_rw(z_re_out), shared_f32_rw(z_im_out),
                shared_f32_rw(features_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, BOP_EIS, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            bat_out_stride outs[3] = {
                {z_re_out, (uint64_t)Nf * 4ull},
                {z_im_out, (uint64_t)Nf * 4ull},
                {features_out, features_out.buf ? BM_BATTERY_EIS_FEAT_STRIDE * 4ull : 0ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 3u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = eis_encode_core(ctx, cb, sc, cell_eis_in, freq_hz_in, z_re_out,
                         z_im_out, features_out, nb_null, params, 0u, split,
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
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_battery_cpu_eis_range(
            shared_f32_ro(cell_eis_in), shared_f32_ro(freq_hz_in),
            shared_f32_rw(z_re_out), shared_f32_rw(z_im_out),
            shared_f32_rw(features_out), params, split, B, &c_tot, &c_aux,
            &c_sc, &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    int cb_ok = wait_cb_or_spin(cb, sc, sig,
                                info != NULL || (split < B && is_probe != 0),
                                &gpu_ns);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb_ok ? BM_OK : BM_ERR_GPU;
    BatStatHost sh = *(const BatStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_BATTERY_HETERO && is_probe != 0) {
        hetero_record(ctx, BOP_EIS, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iters_used = Nf;
        info->aux_count = Nf;
        info->total_value = (double)sh.total_val + c_tot;
        info->aux_value = (double)sh.aux_val + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq_sc, sh.ssq_ss, c_sc, c_ss, (size_t)B * Nf);
        info->output_peak =
            (double)sh.peak_val > c_pk ? (double)sh.peak_val : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}

// ===========================================================================
// PILLAR 4 GPU & HETERO: Batched Calendar & Cycle Aging (SEI + Plating)
// ===========================================================================

static bm_status validate_aging_bufs(
    bm_gpu_battery *ctx, bm_battery_buf cell_aging_in, bm_battery_buf state_out,
    bm_battery_buf soh_trace_out, bm_battery_buf summary,
    const bm_battery_aging_params *params, int *any_priv_out)
{
    bm_status st = bm_battery_aging_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;
    if (params->sample_stride == 0u && soh_trace_out.buf != NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch;
    const uint64_t n_samp =
        params->sample_stride > 0u
            ? ((uint64_t)params->n_cycles + params->sample_stride - 1ull) /
                  params->sample_stride
            : 0ull;
    const size_t sz_in = (size_t)(B * BM_BATTERY_AGING_CFG_STRIDE * 4ull);
    const size_t sz_st = (size_t)(B * BM_BATTERY_AGING_STATE_STRIDE * 4ull);
    const size_t sz_tr = (size_t)(B * n_samp * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)cell_aging_in.buf, cell_aging_in.off, sz_in) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)state_out.buf, state_out.off, sz_st)) {
        return BM_ERR_ARG;
    }
    if (soh_trace_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)soh_trace_out.buf, soh_trace_out.off, sz_tr)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, BAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    bat_mtl_range ins[1] = {
        {(__bridge id<MTLBuffer>)cell_aging_in.buf, cell_aging_in.off, sz_in},
    };
    bat_mtl_range outs[3] = {
        {(__bridge id<MTLBuffer>)state_out.buf, state_out.off, sz_st},
        {(__bridge id<MTLBuffer>)soh_trace_out.buf, soh_trace_out.off, soh_trace_out.buf ? sz_tr : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? BAT_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = is_private_buf(ins[0].buf);
        for (size_t i = 0u; i < 3u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status aging_encode_core(
    bm_gpu_battery *ctx, id<MTLCommandBuffer> cb, BmBatScratch *sc,
    bm_battery_buf cell_aging_in, bm_battery_buf state_out,
    bm_battery_buf soh_trace_out, bm_battery_buf summary,
    const bm_battery_aging_params *params, uint32_t b0, uint32_t b1,
    int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    if (!pso_fits_sg32(ctx->cache, K_AGING_RUN, 128u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    bat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] =
        (need_metrics || summary.buf != NULL) ? (size_t)nb * 5u * sizeof(float) : 64u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(BatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(BatStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    const float t_ref = params->t_ref == 0.0f ? 298.15f : params->t_ref;
    BatAgingP ap;
    memset(&ap, 0, sizeof ap);
    ap.b0 = b0;
    ap.b1 = b1;
    ap.nc = params->n_cycles;
    ap.stride = params->sample_stride;
    ap.n_samp = params->sample_stride > 0u
                    ? ((params->n_cycles + params->sample_stride - 1u) /
                       params->sample_stride)
                    : 0u;
    ap.mask = (soh_trace_out.buf ? 1u : 0u) |
              ((need_metrics || summary.buf != NULL) ? 2u : 0u);
    ap.k_sei_ref = params->k_sei_ref;
    ap.ea_sei_r = params->ea_sei / BAT_R_CONST_F;
    ap.alpha_sei = params->alpha_sei;
    ap.k_pl_ref = params->k_pl_ref;
    ap.ea_pl_r = params->ea_pl / BAT_R_CONST_F;
    ap.c_pl_crit = params->c_pl_crit;
    ap.k_lam = params->k_lam;
    ap.sei_cap = params->sei_cap_factor;
    ap.sei_res = params->sei_res_factor;
    ap.inv_tref = 1.0f / t_ref;
    ap.eol_soh = params->eol_soh == 0.0f ? 0.80f : params->eol_soh;

    [enc setComputePipelineState:ctx->cache->pso[K_AGING_RUN]];
    bind_buf_or_dummy(enc, cell_aging_in, dummy, 0);
    bind_buf_or_dummy(enc, state_out, dummy, 1);
    bind_buf_or_dummy(enc, soh_trace_out, dummy, 2);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBytes:&ap length:sizeof ap atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nb, 128u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if ((ap.mask & 2u) != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t meta[2] = {nb, nb};
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:meta length:sizeof meta atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_battery_aging_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf cell_aging_in,
    bm_battery_buf state_out, bm_battery_buf soh_trace_out,
    bm_battery_buf summary, const bm_battery_aging_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_aging_bufs(ctx, cell_aging_in, state_out,
                                       soh_trace_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = aging_encode_core(ctx, mcb, sc, cell_aging_in, state_out,
                           soh_trace_out, summary, params, 0u, params->batch,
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

bm_status bm_gpu_battery_aging_f32(bm_gpu_battery *ctx,
                                   bm_battery_buf cell_aging_in,
                                   bm_battery_buf state_out,
                                   bm_battery_buf soh_trace_out,
                                   const bm_battery_aging_params *params,
                                   bm_battery_info *info)
{
    int any_priv = 0;
    bm_battery_buf nb_null = {NULL, 0u};
    bm_status st = validate_aging_bufs(ctx, cell_aging_in, state_out,
                                       soh_trace_out, nb_null, params,
                                       &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BATTERY_CPU || ctx->mode == BM_BATTERY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_battery_mode eff = ctx->mode;
    if (eff == BM_BATTERY_AUTO) {
        eff = auto_batch_mode(params->batch, BAT_AUTO_CPU_MAX_BATCH_AGING, 256u,
                              any_priv);
    }
    if (eff == BM_BATTERY_CPU) {
        return bm_cpu_battery_aging_f32(
            shared_f32_ro(cell_aging_in), shared_f32_rw(state_out),
            shared_f32_rw(soh_trace_out), params, info);
    }

    const uint32_t B = params->batch;
    const uint64_t n_samp =
        params->sample_stride > 0u
            ? ((uint64_t)params->n_cycles + params->sample_stride - 1ull) /
                  params->sample_stride
            : 0ull;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.92;
    if (eff == BM_BATTERY_HETERO) {
        key = bat_shape_key(BOP_AGING, B, params->n_cycles,
                            params->sample_stride, 0u);
        double frac = hetero_choose_frac(ctx, BOP_AGING, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_battery_aging_f32(
                shared_f32_ro(cell_aging_in), shared_f32_rw(state_out),
                shared_f32_rw(soh_trace_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, BOP_AGING, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            bat_out_stride outs[2] = {
                {state_out, BM_BATTERY_AGING_STATE_STRIDE * 4ull},
                {soh_trace_out, soh_trace_out.buf ? n_samp * 4ull : 0ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 2u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = aging_encode_core(ctx, cb, sc, cell_aging_in, state_out, soh_trace_out,
                           nb_null, params, 0u, split, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    uint32_t c_eol = 0u;
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_battery_cpu_aging_range(
            shared_f32_ro(cell_aging_in), shared_f32_rw(state_out),
            shared_f32_rw(soh_trace_out), params, split, B, &c_eol, &c_tot,
            &c_aux, &c_sc, &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    int cb_ok = wait_cb_or_spin(cb, sc, sig,
                                info != NULL || (split < B && is_probe != 0),
                                &gpu_ns);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb_ok ? BM_OK : BM_ERR_GPU;
    BatStatHost sh = *(const BatStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_BATTERY_HETERO && is_probe != 0) {
        hetero_record(ctx, BOP_AGING, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iters_used = params->n_cycles;
        info->aux_count = sh.aux_count + c_eol;
        info->total_value = (double)sh.total_val + c_tot;
        info->aux_value = (double)sh.aux_val + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq_sc, sh.ssq_ss, c_sc, c_ss, (size_t)B);
        info->output_peak =
            (double)sh.peak_val > c_pk ? (double)sh.peak_val : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}

// ===========================================================================
// PILLAR 5 GPU: Single-CB 3D Electro-Thermal Pack & 4-Stage Arrhenius ADI
// ===========================================================================

static int gpu_adi_prefactor_1d(uint32_t n, float alpha, uint32_t bc_lo,
                                uint32_t bc_hi, float beta_face, float *dst)
{
    float *sub_a = dst;
    float *cp_a = dst + n;
    float *id_a = dst + 2u * n;
    float blo = (bc_lo == BM_BATTERY_THERMAL_BC_CONVECTIVE) ? beta_face : 0.0f;
    float bhi = (bc_hi == BM_BATTERY_THERMAL_BC_CONVECTIVE) ? beta_face : 0.0f;
    float prev = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float sub = 0.0f, diag = 1.0f, sup = 0.0f;
        if (i == 0u) {
            if (bc_lo == BM_BATTERY_THERMAL_BC_DIRICHLET) diag = 1.0f;
            else { diag = 1.0f + alpha + blo; sup = -alpha; }
        } else if (i + 1u == n) {
            if (bc_hi == BM_BATTERY_THERMAL_BC_DIRICHLET) diag = 1.0f;
            else { sub = -alpha; diag = 1.0f + alpha + bhi; }
        } else {
            sub = -alpha; diag = 1.0f + 2.0f * alpha; sup = -alpha;
        }
        float den = diag - sub * prev;
        if (!isfinite(den) || den <= 0.0f) return 0;
        sub_a[i] = sub;
        id_a[i] = 1.0f / den;
        prev = sup * id_a[i];
        cp_a[i] = prev;
    }
    return 1;
}

static bm_status validate_thermal3d_bufs(
    bm_gpu_battery *ctx, bm_battery_buf t_in, bm_battery_buf c_react_in,
    bm_battery_buf elec_in, bm_battery_buf t_out, bm_battery_buf c_react_out,
    bm_battery_buf q_exo_out, bm_battery_buf pack_summary_out,
    bm_battery_buf summary, const bm_battery_thermal3d_params *params,
    int *any_priv_out)
{
    bm_status st = bm_battery_thermal3d_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t n = (size_t)params->nx * params->ny * params->nz;
    const size_t sz_n = n * 4u;
    const size_t sz_n4 = n * 16u;
    const size_t sz_ps = BM_BATTERY_THERMAL_SUM_STRIDE * 4u;

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)t_in.buf, t_in.off, sz_n) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)c_react_in.buf, c_react_in.off, sz_n4) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)t_out.buf, t_out.off, sz_n) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)c_react_out.buf, c_react_out.off, sz_n4)) {
        return BM_ERR_ARG;
    }
    if (elec_in.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)elec_in.buf, elec_in.off, sz_n4)) return BM_ERR_ARG;
    if (q_exo_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)q_exo_out.buf, q_exo_out.off, sz_n)) return BM_ERR_ARG;
    if (pack_summary_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)pack_summary_out.buf, pack_summary_out.off, sz_ps)) return BM_ERR_ARG;
    if (summary.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, BAT_SUM_BYTES)) return BM_ERR_ARG;

    bat_mtl_range ins[3] = {
        {(__bridge id<MTLBuffer>)t_in.buf, t_in.off, sz_n},
        {(__bridge id<MTLBuffer>)c_react_in.buf, c_react_in.off, sz_n4},
        {(__bridge id<MTLBuffer>)elec_in.buf, elec_in.off, elec_in.buf ? sz_n4 : 0u},
    };
    bat_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)t_out.buf, t_out.off, sz_n},
        {(__bridge id<MTLBuffer>)c_react_out.buf, c_react_out.off, sz_n4},
        {(__bridge id<MTLBuffer>)q_exo_out.buf, q_exo_out.off, q_exo_out.buf ? sz_n : 0u},
        {(__bridge id<MTLBuffer>)pack_summary_out.buf, pack_summary_out.off, pack_summary_out.buf ? sz_ps : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? BAT_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 3u; i++) if (is_private_buf(ins[i].buf)) priv = 1;
        for (size_t i = 0u; i < 5u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status thermal3d_encode_core(
    bm_gpu_battery *ctx, id<MTLCommandBuffer> cb, BmBatScratch *sc,
    bm_battery_buf t_in, bm_battery_buf c_react_in, bm_battery_buf elec_in,
    bm_battery_buf t_out, bm_battery_buf c_react_out, bm_battery_buf q_exo_out,
    bm_battery_buf pack_summary_out, bm_battery_buf summary,
    const bm_battery_thermal3d_params *params, int need_metrics)
{
    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t n = (size_t)nx * ny * nz;
    const int kz_id = nz <= 64u ? K_TH3D_Z_FAST : K_TH3D_Z_GEN;
    const int ky_id = ny <= 64u ? K_TH3D_Y_FAST : K_TH3D_Y_GEN;
    const int kx_id = nx <= 128u ? K_TH3D_X_128 : K_TH3D_X_256;
    const uint32_t xr_blk = nx <= 128u ? 32u : 16u;
    if (!pso_fits_sg32(ctx->cache, K_TH3D_VAL, 256u) ||
        !pso_fits_sg32(ctx->cache, kz_id, 128u) ||
        !pso_fits_sg32(ctx->cache, ky_id, 128u) ||
        !pso_fits_sg32(ctx->cache, kx_id, 32u) ||
        !pso_fits_sg32(ctx->cache, K_TH3D_RED_PART, 256u) ||
        !pso_fits_sg32(ctx->cache, K_TH3D_RED_FIN, 32u)) {
        return BM_ERR_METAL;
    }

    const uint32_t red_blks =
        div_up((uint32_t)n, 256u) > 256u ? 256u : div_up((uint32_t)n, 256u);
    bat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = n * sizeof(float); // t_tmp
    need.priv[SC_1] = (size_t)red_blks * 8u * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(BatStatHost);
    need.sh[SH_THX] = (size_t)nx * 3u * sizeof(float);
    need.sh[SH_THY] = (size_t)ny * 3u * sizeof(float);
    need.sh[SH_THZ] = (size_t)nz * 3u * sizeof(float);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const float rho = params->rho == 0.0f ? 2100.0f : params->rho;
    const float cp = params->cp == 0.0f ? 1000.0f : params->cp;
    const float kx = params->kx == 0.0f ? 20.0f : params->kx;
    const float ky = params->ky == 0.0f ? 20.0f : params->ky;
    const float kz = params->kz == 0.0f ? 1.5f : params->kz;
    const float rcp = rho * cp;
    const float ax = (kx * params->dt) / (rcp * params->dx * params->dx);
    const float ay = (ky * params->dt) / (rcp * params->dy * params->dy);
    const float az = (kz * params->dt) / (rcp * params->dz * params->dz);
    const float bx = (params->h_face * params->dt) / (rcp * params->dx);
    const float by = (params->h_face * params->dt) / (rcp * params->dy);
    const float bz = (params->h_face * params->dt) / (rcp * params->dz);
    if (!gpu_adi_prefactor_1d(nx, ax, params->bc_type[0], params->bc_type[1], bx,
                              (float *)sc->_sh[SH_THX].contents) ||
        !gpu_adi_prefactor_1d(ny, ay, params->bc_type[2], params->bc_type[3], by,
                              (float *)sc->_sh[SH_THY].contents) ||
        !gpu_adi_prefactor_1d(nz, az, params->bc_type[4], params->bc_type[5], bz,
                              (float *)sc->_sh[SH_THZ].contents)) {
        return BM_ERR_RANGE;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(BatStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    BatTh3dP tp;
    memset(&tp, 0, sizeof tp);
    tp.nx = nx;
    tp.ny = ny;
    tp.nz = nz;
    tp.n_steps = params->n_steps;
    for (int f = 0; f < 6; f++) tp.bc[f] = params->bc_type[f];
    const int do_red = (pack_summary_out.buf != NULL || need_metrics ||
                        summary.buf != NULL);
    tp.mask = (elec_in.buf ? 1u : 0u) | (q_exo_out.buf ? 2u : 0u) |
              (pack_summary_out.buf ? 4u : 0u) | (do_red ? 8u : 0u);
    tp.dt = params->dt;
    tp.inv_rcp = 1.0f / rcp;
    tp.cp = cp;
    tp.h_dt_rcp = (params->h_conv * params->dt) / rcp;
    tp.qu_dt_rcp = (params->q_uniform * params->dt) / rcp;
    tp.t_amb = params->t_amb == 0.0f ? 298.15f : params->t_amb;
    tp.t_run = params->t_runaway == 0.0f ? 450.0f : params->t_runaway;
    tp.rho_cp_inv_dt = rcp / params->dt;
    tp.beta_lo[0] = params->bc_type[0] == BM_BATTERY_THERMAL_BC_CONVECTIVE ? bx : 0.0f;
    tp.beta_hi[0] = params->bc_type[1] == BM_BATTERY_THERMAL_BC_CONVECTIVE ? bx : 0.0f;
    tp.beta_lo[1] = params->bc_type[2] == BM_BATTERY_THERMAL_BC_CONVECTIVE ? by : 0.0f;
    tp.beta_hi[1] = params->bc_type[3] == BM_BATTERY_THERMAL_BC_CONVECTIVE ? by : 0.0f;
    tp.beta_lo[2] = params->bc_type[4] == BM_BATTERY_THERMAL_BC_CONVECTIVE ? bz : 0.0f;
    tp.beta_hi[2] = params->bc_type[5] == BM_BATTERY_THERMAL_BC_CONVECTIVE ? bz : 0.0f;
    for (int s = 0; s < 4; s++) {
        tp.arrh_a[s] = params->arrh_a[s];
        tp.arrh_ea_r[s] = params->arrh_ea[s] / BAT_R_CONST_F;
        tp.arrh_dt[s] = params->arrh_dh[s] / cp;
        tp.arrh_dh[s] = params->arrh_dh[s];
    }

    uint32_t val_tgs = div_up((uint32_t)(n < 65536u ? n : 65536u), 256u);
    [enc setComputePipelineState:ctx->cache->pso[K_TH3D_VAL]];
    bind_buf_or_dummy(enc, t_in, dummy, 0);
    bind_buf_or_dummy(enc, c_react_in, dummy, 1);
    bind_buf_or_dummy(enc, elec_in, dummy, 2);
    bind_buf_or_dummy(enc, t_out, dummy, 3);
    bind_buf_or_dummy(enc, c_react_out, dummy, 4);
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&tp length:sizeof tp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    const MTLSize z_tgs = MTLSizeMake(div_up(nx, 32u), div_up(ny, 4u), 1);
    const MTLSize y_tgs = MTLSizeMake(div_up(nx, 32u), div_up(nz, 4u), 1);
    const MTLSize xy_tg = MTLSizeMake(32, 4, 1);
    const MTLSize x_tgs = MTLSizeMake(div_up(ny * nz, xr_blk), 1, 1);

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        const int is_last = (step + 1u == params->n_steps);
        BatTh3dP stp = tp;
        stp.record_q = is_last ? 1u : 0u;
        if (is_last) stp.mask |= 16u;

        [enc setComputePipelineState:ctx->cache->pso[kz_id]];
        bind_buf_or_dummy(enc, t_out, dummy, 0);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
        bind_buf_or_dummy(enc, c_react_out, dummy, 2);
        bind_buf_or_dummy(enc, elec_in, dummy, 3);
        bind_buf_or_dummy(enc, q_exo_out, dummy, 4);
        [enc setBuffer:sc->_sh[SH_THZ] offset:0u atIndex:5];
        [enc setBuffer:st_buf offset:0u atIndex:6];
        [enc setBytes:&stp length:sizeof stp atIndex:7];
        [enc dispatchThreadgroups:z_tgs threadsPerThreadgroup:xy_tg];

        [enc setComputePipelineState:ctx->cache->pso[ky_id]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        bind_buf_or_dummy(enc, t_out, dummy, 1);
        [enc setBuffer:sc->_sh[SH_THY] offset:0u atIndex:2];
        [enc setBuffer:st_buf offset:0u atIndex:3];
        [enc setBytes:&stp length:sizeof stp atIndex:4];
        [enc dispatchThreadgroups:y_tgs threadsPerThreadgroup:xy_tg];

        [enc setComputePipelineState:ctx->cache->pso[kx_id]];
        bind_buf_or_dummy(enc, t_out, dummy, 0);
        [enc setBuffer:sc->_sh[SH_THX] offset:0u atIndex:1];
        [enc setBuffer:st_buf offset:0u atIndex:2];
        [enc setBytes:&stp length:sizeof stp atIndex:3];
        [enc dispatchThreadgroups:x_tgs
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (do_red) {
        [enc setComputePipelineState:ctx->cache->pso[K_TH3D_RED_PART]];
        bind_buf_or_dummy(enc, t_out, dummy, 0);
        bind_buf_or_dummy(enc, c_react_in, dummy, 1);
        bind_buf_or_dummy(enc, c_react_out, dummy, 2);
        bind_buf_or_dummy(enc, q_exo_out, dummy, 3);
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&tp length:sizeof tp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(red_blks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx->cache->pso[K_TH3D_RED_FIN]];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
        bind_buf_or_dummy(enc, pack_summary_out, dummy, 1);
        [enc setBuffer:st_buf offset:0u atIndex:2];
        [enc setBytes:&tp length:sizeof tp atIndex:3];
        [enc setBytes:&red_blks length:sizeof red_blks atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t meta[2] = {(uint32_t)n, (uint32_t)n};
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:meta length:sizeof meta atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_battery_thermal3d_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf t_in,
    bm_battery_buf c_react_in, bm_battery_buf elec_in, bm_battery_buf t_out,
    bm_battery_buf c_react_out, bm_battery_buf q_exo_out,
    bm_battery_buf pack_summary_out, bm_battery_buf summary,
    const bm_battery_thermal3d_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_thermal3d_bufs(ctx, t_in, c_react_in, elec_in,
                                           t_out, c_react_out, q_exo_out,
                                           pack_summary_out, summary, params,
                                           NULL);
    if (st != BM_OK) return st;

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = thermal3d_encode_core(ctx, mcb, sc, t_in, c_react_in, elec_in, t_out,
                               c_react_out, q_exo_out, pack_summary_out,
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

bm_status bm_gpu_battery_thermal3d_f32(
    bm_gpu_battery *ctx, bm_battery_buf t_in, bm_battery_buf c_react_in,
    bm_battery_buf elec_in, bm_battery_buf t_out, bm_battery_buf c_react_out,
    bm_battery_buf q_exo_out, bm_battery_buf pack_summary_out,
    const bm_battery_thermal3d_params *params, bm_battery_info *info)
{
    int any_priv = 0;
    bm_battery_buf nb_null = {NULL, 0u};
    bm_status st = validate_thermal3d_bufs(ctx, t_in, c_react_in, elec_in,
                                           t_out, c_react_out, q_exo_out,
                                           pack_summary_out, nb_null, params,
                                           &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BATTERY_CPU || ctx->mode == BM_BATTERY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_battery_mode eff = ctx->mode;
    if (eff == BM_BATTERY_AUTO || eff == BM_BATTERY_HETERO) {
        // Coupled 3D ADI stencil executes in one single-CB GPU command buffer. No AUTO
        // CPU arm: with the machine saturated every pack measured, down to 512 voxels,
        // puts the pooled CPU arm 8.5-20.8x behind this one.
        eff = BM_BATTERY_GPU;
    }
    if (eff == BM_BATTERY_CPU) {
        return bm_cpu_battery_thermal3d_f32(
            shared_f32_ro(t_in), shared_f32_ro(c_react_in),
            shared_f32_ro(elec_in), shared_f32_rw(t_out),
            shared_f32_rw(c_react_out), shared_f32_rw(q_exo_out),
            shared_f32_rw(pack_summary_out), params, info);
    }

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    st = thermal3d_encode_core(ctx, cb, sc, t_in, c_react_in, elec_in, t_out,
                               c_react_out, q_exo_out, pack_summary_out,
                               nb_null, params, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    double gpu_ns = 0.0;
    int cb_ok = wait_cb_or_spin(cb, sc, sig, info != NULL, &gpu_ns);
    bm_status gst = cb_ok ? BM_OK : BM_ERR_GPU;
    BatStatHost sh = *(const BatStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    if (gst == BM_OK && info != NULL) {
        size_t n = (size_t)params->nx * params->ny * params->nz;
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)n;
        info->iters_used = params->n_steps;
        info->aux_count = sh.aux_count;
        info->total_value = (double)sh.total_val;
        info->aux_value = (double)sh.aux_val;
        info->output_rms = merge_ssq_rms(sh.ssq_sc, sh.ssq_ss, 0.0, 0.0, n);
        info->output_peak = (double)sh.peak_val;
        info->gpu_ns = gpu_ns;
    }
    return gst;
}

// ===========================================================================
// PILLAR 6 GPU & HETERO: Batched 2-RC Thevenin ECM + Joseph-Form EKF BMS
// ===========================================================================

static bm_status validate_ekf_bufs(
    bm_gpu_battery *ctx, bm_battery_buf x0_in, bm_battery_buf p0_in,
    bm_battery_buf ecm_cfg_in, bm_battery_buf i_meas_in,
    bm_battery_buf v_meas_in, bm_battery_buf ocv_table_in,
    bm_battery_buf soc_out, bm_battery_buf v_pred_out, bm_battery_buf nis_out,
    bm_battery_buf state_out, bm_battery_buf summary,
    const bm_battery_bms_ekf_params *params, int *any_priv_out)
{
    bm_status st = bm_battery_bms_ekf_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;
    if ((params->n_ocv >= 2u && ocv_table_in.buf == NULL) ||
        (params->n_ocv == 0u && ocv_table_in.buf != NULL)) {
        return BM_ERR_ARG;
    }

    const uint64_t B = params->batch, Nt = params->n_steps;
    const size_t sz_x0 = (size_t)(B * 3ull * 4ull);
    const size_t sz_p0 = (size_t)(B * 6ull * 4ull);
    const size_t sz_cfg = (size_t)(B * BM_BATTERY_EKF_CFG_STRIDE * 4ull);
    const size_t sz_bt = (size_t)(B * Nt * 4ull);
    const size_t sz_st = (size_t)(B * BM_BATTERY_EKF_STATE_STRIDE * 4ull);
    const size_t sz_ocv = (size_t)(params->n_ocv * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)x0_in.buf, x0_in.off, sz_x0) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)p0_in.buf, p0_in.off, sz_p0) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)ecm_cfg_in.buf, ecm_cfg_in.off, sz_cfg) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)i_meas_in.buf, i_meas_in.off, sz_bt) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)v_meas_in.buf, v_meas_in.off, sz_bt) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)soc_out.buf, soc_out.off, sz_bt) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)state_out.buf, state_out.off, sz_st)) {
        return BM_ERR_ARG;
    }
    if (ocv_table_in.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)ocv_table_in.buf, ocv_table_in.off, sz_ocv)) return BM_ERR_ARG;
    if (v_pred_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)v_pred_out.buf, v_pred_out.off, sz_bt)) return BM_ERR_ARG;
    if (nis_out.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)nis_out.buf, nis_out.off, sz_bt)) return BM_ERR_ARG;
    if (summary.buf && !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, BAT_SUM_BYTES)) return BM_ERR_ARG;

    bat_mtl_range ins[6] = {
        {(__bridge id<MTLBuffer>)x0_in.buf, x0_in.off, sz_x0},
        {(__bridge id<MTLBuffer>)p0_in.buf, p0_in.off, sz_p0},
        {(__bridge id<MTLBuffer>)ecm_cfg_in.buf, ecm_cfg_in.off, sz_cfg},
        {(__bridge id<MTLBuffer>)i_meas_in.buf, i_meas_in.off, sz_bt},
        {(__bridge id<MTLBuffer>)v_meas_in.buf, v_meas_in.off, sz_bt},
        {(__bridge id<MTLBuffer>)ocv_table_in.buf, ocv_table_in.off, ocv_table_in.buf ? sz_ocv : 0u},
    };
    bat_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)soc_out.buf, soc_out.off, sz_bt},
        {(__bridge id<MTLBuffer>)v_pred_out.buf, v_pred_out.off, v_pred_out.buf ? sz_bt : 0u},
        {(__bridge id<MTLBuffer>)nis_out.buf, nis_out.off, nis_out.buf ? sz_bt : 0u},
        {(__bridge id<MTLBuffer>)state_out.buf, state_out.off, sz_st},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? BAT_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 6u; i++) if (is_private_buf(ins[i].buf)) priv = 1;
        for (size_t i = 0u; i < 5u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status ekf_encode_core(
    bm_gpu_battery *ctx, id<MTLCommandBuffer> cb, BmBatScratch *sc,
    bm_battery_buf x0_in, bm_battery_buf p0_in, bm_battery_buf ecm_cfg_in,
    bm_battery_buf i_meas_in, bm_battery_buf v_meas_in,
    bm_battery_buf ocv_table_in, bm_battery_buf soc_out,
    bm_battery_buf v_pred_out, bm_battery_buf nis_out,
    bm_battery_buf state_out, bm_battery_buf summary,
    const bm_battery_bms_ekf_params *params, uint32_t b0, uint32_t b1,
    int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    if (!pso_fits_sg32(ctx->cache, K_EKF_VAL_OCV, 64u) ||
        !pso_fits_sg32(ctx->cache, K_EKF_RUN, 32u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    bat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] =
        (need_metrics || summary.buf != NULL) ? (size_t)nb * 5u * sizeof(float) : 64u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(BatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(BatStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    if (params->n_ocv >= 2u) {
        uint32_t no = params->n_ocv;
        [enc setComputePipelineState:ctx->cache->pso[K_EKF_VAL_OCV]];
        bind_buf_or_dummy(enc, ocv_table_in, dummy, 0);
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&no length:sizeof no atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(no, 64u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    BatEkfP ep;
    memset(&ep, 0, sizeof ep);
    ep.b0 = b0;
    ep.b1 = b1;
    ep.nt = params->n_steps;
    ep.n_ocv = params->n_ocv;
    ep.mask = (v_pred_out.buf ? 1u : 0u) | (nis_out.buf ? 2u : 0u) |
              ((need_metrics || summary.buf != NULL) ? 4u : 0u);
    ep.dt = params->dt;
    ep.nis_thr = params->nis_thresh == 0.0f ? 9.0f : params->nis_thresh;
    ep.r0_gain = params->r0_adapt_rate;
    ep.soh_gain = params->soh_adapt_rate;
    ep.i_min = params->i_adapt_min == 0.0f ? 0.5f : params->i_adapt_min;

    [enc setComputePipelineState:ctx->cache->pso[K_EKF_RUN]];
    bind_buf_or_dummy(enc, x0_in, dummy, 0);
    bind_buf_or_dummy(enc, p0_in, dummy, 1);
    bind_buf_or_dummy(enc, ecm_cfg_in, dummy, 2);
    bind_buf_or_dummy(enc, i_meas_in, dummy, 3);
    bind_buf_or_dummy(enc, v_meas_in, dummy, 4);
    bind_buf_or_dummy(enc, ocv_table_in, dummy, 5);
    bind_buf_or_dummy(enc, soc_out, dummy, 6);
    bind_buf_or_dummy(enc, v_pred_out, dummy, 7);
    bind_buf_or_dummy(enc, nis_out, dummy, 8);
    bind_buf_or_dummy(enc, state_out, dummy, 9);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:10];
    [enc setBuffer:st_buf offset:0u atIndex:11];
    [enc setBytes:&ep length:sizeof ep atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nb, 32u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if ((ep.mask & 4u) != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        uint32_t meta[2] = {nb, nb * params->n_steps};
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:meta length:sizeof meta atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_battery_bms_ekf_f32_encode(
    bm_gpu_battery *ctx, void *cb, bm_battery_buf x0_in, bm_battery_buf p0_in,
    bm_battery_buf ecm_cfg_in, bm_battery_buf i_meas_in,
    bm_battery_buf v_meas_in, bm_battery_buf ocv_table_in,
    bm_battery_buf soc_out, bm_battery_buf v_pred_out, bm_battery_buf nis_out,
    bm_battery_buf state_out, bm_battery_buf summary,
    const bm_battery_bms_ekf_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_ekf_bufs(
        ctx, x0_in, p0_in, ecm_cfg_in, i_meas_in, v_meas_in, ocv_table_in,
        soc_out, v_pred_out, nis_out, state_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = ekf_encode_core(ctx, mcb, sc, x0_in, p0_in, ecm_cfg_in, i_meas_in,
                         v_meas_in, ocv_table_in, soc_out, v_pred_out, nis_out,
                         state_out, summary, params, 0u, params->batch,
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

bm_status bm_gpu_battery_bms_ekf_f32(
    bm_gpu_battery *ctx, bm_battery_buf x0_in, bm_battery_buf p0_in,
    bm_battery_buf ecm_cfg_in, bm_battery_buf i_meas_in,
    bm_battery_buf v_meas_in, bm_battery_buf ocv_table_in,
    bm_battery_buf soc_out, bm_battery_buf v_pred_out, bm_battery_buf nis_out,
    bm_battery_buf state_out, const bm_battery_bms_ekf_params *params,
    bm_battery_info *info)
{
    int any_priv = 0;
    bm_battery_buf nb_null = {NULL, 0u};
    bm_status st = validate_ekf_bufs(
        ctx, x0_in, p0_in, ecm_cfg_in, i_meas_in, v_meas_in, ocv_table_in,
        soc_out, v_pred_out, nis_out, state_out, nb_null, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_BATTERY_CPU || ctx->mode == BM_BATTERY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_battery_mode eff = ctx->mode;
    if (eff == BM_BATTERY_AUTO) {
        eff = auto_batch_mode(params->batch, BAT_AUTO_CPU_MAX_BATCH_EKF, 256u,
                              any_priv);
    }
    if (eff == BM_BATTERY_CPU) {
        return bm_cpu_battery_bms_ekf_f32(
            shared_f32_ro(x0_in), shared_f32_ro(p0_in),
            shared_f32_ro(ecm_cfg_in), shared_f32_ro(i_meas_in),
            shared_f32_ro(v_meas_in), shared_f32_ro(ocv_table_in),
            shared_f32_rw(soc_out), shared_f32_rw(v_pred_out),
            shared_f32_rw(nis_out), shared_f32_rw(state_out), params, info);
    }

    const uint32_t B = params->batch, Nt = params->n_steps;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.88;
    if (eff == BM_BATTERY_HETERO) {
        key = bat_shape_key(BOP_EKF, B, Nt, params->n_ocv,
                            (params->r0_adapt_rate > 0.0f ? 1u : 0u) |
                                (params->soh_adapt_rate > 0.0f ? 2u : 0u));
        double frac = hetero_choose_frac(ctx, BOP_EKF, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_battery_bms_ekf_f32(
                shared_f32_ro(x0_in), shared_f32_ro(p0_in),
                shared_f32_ro(ecm_cfg_in), shared_f32_ro(i_meas_in),
                shared_f32_ro(v_meas_in), shared_f32_ro(ocv_table_in),
                shared_f32_rw(soc_out), shared_f32_rw(v_pred_out),
                shared_f32_rw(nis_out), shared_f32_rw(state_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, BOP_EKF, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            bat_out_stride outs[4] = {
                {soc_out, (uint64_t)Nt * 4ull},
                {v_pred_out, v_pred_out.buf ? (uint64_t)Nt * 4ull : 0ull},
                {nis_out, nis_out.buf ? (uint64_t)Nt * 4ull : 0ull},
                {state_out, BM_BATTERY_EKF_STATE_STRIDE * 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmBatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = ekf_encode_core(ctx, cb, sc, x0_in, p0_in, ecm_cfg_in, i_meas_in,
                         v_meas_in, ocv_table_in, soc_out, v_pred_out, nis_out,
                         state_out, nb_null, params, 0u, split, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    uint32_t c_flt = 0u;
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_battery_cpu_bms_ekf_range(
            shared_f32_ro(x0_in), shared_f32_ro(p0_in),
            shared_f32_ro(ecm_cfg_in), shared_f32_ro(i_meas_in),
            shared_f32_ro(v_meas_in), shared_f32_ro(ocv_table_in),
            shared_f32_rw(soc_out), shared_f32_rw(v_pred_out),
            shared_f32_rw(nis_out), shared_f32_rw(state_out), params, split, B,
            &c_flt, &c_tot, &c_aux, &c_sc, &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    int cb_ok = wait_cb_or_spin(cb, sc, sig,
                                info != NULL || (split < B && is_probe != 0),
                                &gpu_ns);
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb_ok ? BM_OK : BM_ERR_GPU;
    BatStatHost sh = *(const BatStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_BATTERY_HETERO && is_probe != 0) {
        hetero_record(ctx, BOP_EKF, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iters_used = Nt;
        info->aux_count = sh.aux_count + c_flt;
        info->total_value = (double)sh.total_val + c_tot;
        info->aux_value = (double)sh.aux_val + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq_sc, sh.ssq_ss, c_sc, c_ss, (size_t)B * Nt);
        info->output_peak =
            (double)sh.peak_val > c_pk ? (double)sh.peak_val : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}
