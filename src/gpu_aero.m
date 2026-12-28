// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/aero.h>
#include <baremetal/lapack.h>
#include <baremetal/timing.h>

#define AERO_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers from src/cpu_aero.c for zero-copy concurrent HETERO
AERO_HIDDEN uint32_t bm_aero_pcores(void);
AERO_HIDDEN bm_status bm_aero_cpu_vlm_validate(
    const float *v1_xyz, const float *v2_xyz, const float *cp_xyz,
    const float *nrm_xyz, const float *area, const float *cond, uint32_t N,
    uint32_t C);
AERO_HIDDEN bm_status bm_aero_cpu_vlm_asm_range(
    const float *v1_xyz, const float *v2_xyz, const float *cp_xyz,
    const float *nrm_xyz, float *A, float *LU, float *aic_out, float *T,
    uint32_t N, uint32_t r0, uint32_t r1, float eps2, uint32_t threads);
AERO_HIDDEN bm_status bm_aero_cpu_vlm_lu_factor(uint32_t N, float *LU,
                                                int32_t *ipiv, uint32_t threads);
AERO_HIDDEN bm_status bm_aero_cpu_vlm_cond_range(
    const float *v1_xyz, const float *v2_xyz, const float *cp_xyz,
    const float *nrm_xyz, const float *area, const float *cond, const float *A,
    const float *T, const float *LU, const int32_t *ipiv, float *gamma_out,
    float *dcp_out, float *coeffs_out, const bm_aero_vlm_params *params,
    uint32_t c0, uint32_t c1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
AERO_HIDDEN bm_status bm_aero_cpu_panel2d_range(
    const float *nodes_xy, const float *alpha_rad, const float *mach,
    float *gamma_out, float *vt_out, float *cp_out, float *coeffs_out,
    const bm_aero_panel2d_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
AERO_HIDDEN bm_status bm_aero_cpu_bl_range(
    const float *s_arc, const float *ue, const float *re_num, float *theta_out,
    float *h_out, float *cf_out, float *summary_out,
    const bm_aero_bl_params *params, uint32_t b0, uint32_t b1,
    uint32_t *turb_out, uint32_t *sep_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out);
AERO_HIDDEN bm_status bm_aero_cpu_ll_range(
    const float *chord, const float *twist, const float *wing_cfg,
    const float *polar_alpha, const float *polar_cl, const float *polar_cd,
    float *gamma_out, float *alpha_eff_out, float *cl_sec_out,
    float *cdi_sec_out, float *wing_out, const bm_aero_ll_params *params,
    uint32_t b0, uint32_t b1, uint32_t *max_it_out, uint32_t *conv_out,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
AERO_HIDDEN bm_status bm_aero_cpu_bemt_range(
    const float *blade, const float *polar_stall, const float *op,
    float *phi_out, float *a_out, float *ap_out, float *dt_out, float *dq_out,
    float *perf_out, const bm_aero_bemt_params *params, uint32_t b0,
    uint32_t b1, uint32_t *conv_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out);
AERO_HIDDEN bm_status bm_aero_cpu_flutter_range(
    const float *M, const float *C, const float *K, const float *Q0,
    const float *Q1, const float *Q2, const float *Qc, const float *Qc1,
    const float *flight, float *omega_out, float *damp_out, float *k_out,
    float *ck_out, const bm_aero_flutter_params *params, uint32_t b0,
    uint32_t b1, uint32_t *max_it_out, uint32_t *unst_out, double *tot_out,
    double *aux_out, double *sc_out, double *ss_out, double *pk_out);
AERO_HIDDEN void bm_aero_cpu_flutter_fill_summary(
    const float *flight, const float *omega_out, const float *damp_out,
    float *flutter_out, uint32_t B, uint32_t Nm, uint32_t n_speeds);

#define AERO_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define AERO_POOL_KEEP 8u
#define AERO_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define AERO_SUM_BYTES ((size_t)BM_AERO_SUMMARY_WORDS * sizeof(uint32_t))
#define AERO_ST_NONFINITE 1u
#define AERO_ST_RANGE 2u
#define AERO_ST_MEMORY 4u

#define AERO_HETERO_CAL_CALLS 5u
#define AERO_HETERO_WINDOW 64u
#define AERO_HETERO_ALONE_TICK 32u
#define AERO_HETERO_MIN_FRAC 0.15
#define AERO_HETERO_MAX_FRAC 0.98
#define AERO_HETERO_HYSTERESIS 0.03
#define AERO_HETERO_RATE_ALPHA 0.50
#define AERO_HETERO_SNAP_RATIO 1.25
#define AERO_HETERO_OH_CAP_NS 80000ull

// AUTO CPU cuts. Every pillar below pays a 110-500 us per-call GPU floor
// (command-buffer submit plus wait) while the CPU arm solves the same problem in
// 1-500 us, so AUTO could never reach the CPU and a one-item call cost 46-428x
// more than it had to. Each cut only replaces the *GPU* arm: the HETERO arm each
// pillar already had is kept exactly as it was, including its batch threshold,
// because HETERO beats the CPU on those rows by up to 2.5x (and by 9x on
// lifting line) - it runs both engines at once.
//
// Each value is the largest measured work for which the CPU arm beat the GPU
// arm. See reports/10wh/10wh-aerogr.md for the sweeps.
// The bounds are set by behaviour at load ~20, not at load ~4. The CPU arm
// fans out over the core pool, and at load 20 the pool has nothing free, so a
// wide fan-out waits: measured at load 20, lifting line (16,256) and bemt
// (128,4) both went from a 1.6-1.8x CPU win to a 1.2-1.6x CPU loss. Every cut
// below therefore only covers rows that still win on the CPU at that load.
#define AERO_AUTO_BL_BATCH_LIMIT 256u    // bl HETERO threshold, unchanged
#define AERO_AUTO_BL_BATCH 64u           // bl: batch <= this ...
#define AERO_AUTO_BL_STATIONS 1024u      //     ... while n_stations <= this,
#define AERO_AUTO_BL_SMALL_BATCH 16u     //     ... or batch <= this at any size
#define AERO_AUTO_P2D_BATCH_LIMIT 16u    // p2d HETERO threshold, unchanged
#define AERO_AUTO_P2D_WORK 1024ull       // p2d: batch * n_panels
#define AERO_AUTO_P2D_PANELS 32u         //      or n_panels <= this
#define AERO_AUTO_LL_BATCH_LIMIT 32u     // ll HETERO threshold, unchanged
#define AERO_AUTO_LL_WORK 2048ull        // ll: batch * n_stations
#define AERO_AUTO_BEMT_BATCH_LIMIT 256u  // bemt HETERO threshold, unchanged
#define AERO_AUTO_BEMT_WORK 256ull       // bemt: batch * n_stations
#define AERO_AUTO_FLUT_BATCH_LIMIT 64u   // flutter HETERO threshold, unchanged
#define AERO_AUTO_FLUT_WORK 262144ull    // flut: batch * n_modes^3
#define AERO_AUTO_FLUT_MODES 16u         //       or n_modes <= this

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_aero_mode m)
{
    return m >= BM_AERO_AUTO && m <= BM_AERO_HETERO;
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

typedef struct aero_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} aero_mtl_range;

static inline int mtl_ranges_overlap(aero_mtl_range a, aero_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const aero_mtl_range *outs, size_t n_outs,
                              const aero_mtl_range *ins, size_t n_ins)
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
    if ((f & AERO_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & AERO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & AERO_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct aero_out_stride {
    bm_aero_buf buf;
    uint64_t item_bytes;
} aero_out_stride;

// Choose split in [1, total - 1] nearest frac * total such that EVERY active
// output buffer has a 128-byte cacheline-disjoint boundary at item `split`.
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const aero_out_stride *outs,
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

static inline const float *shared_f32_ro(bm_aero_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_aero_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// Host/device shared status structure (64 bytes)
typedef struct AeroSsq {
    float sc;
    float ss;
} AeroSsq;

typedef struct AeroStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    uint32_t aux_u0;
    uint32_t aux_u1;
    float total;
    float aux;
    AeroSsq ssq;
    float peak;
    float pad0;
    float pad1;
    float pad2;
} AeroStatHost;

_Static_assert(sizeof(AeroSsq) == 8u, "AeroSsq size");
_Static_assert(sizeof(AeroStatHost) == 64u, "AeroStatHost size");

typedef struct AeroVlmP {
    uint32_t N, C, c0, c1;
    uint32_t r0, r1, has_dcp, has_aic;
    uint32_t has_sum, need_met, pad0, pad1;
    float s_ref, b_ref, c_ref, x_ref;
    float y_ref, z_ref, eps2, pad2;
} AeroVlmP;

typedef struct AeroLuStepP {
    uint32_t N, C, k, nb;
} AeroLuStepP;

typedef struct AeroP2dP {
    uint32_t b0, b1, N, comp;
    uint32_t shared_geom, has_mach, has_vt, need_met;
    float x_ref, y_ref;
    uint32_t n_slots, pad1;
} AeroP2dP;

typedef struct AeroBlP {
    uint32_t b0, b1, S, need_met;
    float h_sep_turb, x_tr_forced, pad0, pad1;
} AeroBlP;

typedef struct AeroLlP {
    uint32_t b0, b1, M, np;
    uint32_t max_iters, has_aeff, has_cl, has_cdi;
    uint32_t need_met, n_slots, pad1, pad2;
    float tol, pad3, pad4, pad5;
} AeroLlP;

typedef struct AeroBemtP {
    uint32_t b0, b1, Nr, nb;
    uint32_t regime, no_tip, has_ps, max_iters;
    uint32_t has_a, has_ap, has_dt, has_dq;
    uint32_t need_met, tg_size, pad1, pad2;
    float r_hub, r_tip, tol, pad3;
} AeroBemtP;

typedef struct AeroFlutP {
    uint32_t b0, b1, Nm, n_speeds;
    uint32_t shared_mats, max_iters, mat_mask, out_mask;
    uint32_t need_met, pad0, pad1, pad2;
    float tol, pad3, pad4, pad5;
} AeroFlutP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source (MTLMathModeSafe, Zero Apple Libs)
// ---------------------------------------------------------------------------

static NSString *aero_metal_source_part1(void)
{
    return
        @"#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint AERO_ST_NONFINITE = 1u;\n"
        "constant uint AERO_ST_RANGE = 2u;\n"
        "constant uint AERO_ST_MEMORY = 4u;\n"
        "constant float AERO_PI = 3.14159265358979323846f;\n"
        "constant float AERO_HALF_PI = 1.57079632679489661923f;\n"
        "constant float AERO_INV_2PI = 0.15915494309189533577f;\n"
        "constant float AERO_INV_4PI = 0.07957747154594766788f;\n"
        "\n"
        "struct AeroSsq { float sc; float ss; };\n"
        "struct AeroStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    uint aux_u0;\n"
        "    uint aux_u1;\n"
        "    float total;\n"
        "    float aux;\n"
        "    AeroSsq ssq;\n"
        "    float peak;\n"
        "    float pad0;\n"
        "    float pad1;\n"
        "    float pad2;\n"
        "};\n"
        "\n"
        "struct AeroVlmP {\n"
        "    uint N, C, c0, c1;\n"
        "    uint r0, r1, has_dcp, has_aic;\n"
        "    uint has_sum, need_met, pad0, pad1;\n"
        "    float s_ref, b_ref, c_ref, x_ref;\n"
        "    float y_ref, z_ref, eps2, pad2;\n"
        "};\n"
        "struct AeroLuStepP { uint N, C, k, nb; };\n"
        "struct AeroP2dP {\n"
        "    uint b0, b1, N, comp;\n"
        "    uint shared_geom, has_mach, has_vt, need_met;\n"
        "    float x_ref, y_ref;\n"
        "    uint n_slots, pad1;\n"
        "};\n"
        "struct AeroBlP {\n"
        "    uint b0, b1, S, need_met;\n"
        "    float h_sep_turb, x_tr_forced, pad0, pad1;\n"
        "};\n"
        "struct AeroLlP {\n"
        "    uint b0, b1, M, np;\n"
        "    uint max_iters, has_aeff, has_cl, has_cdi;\n"
        "    uint need_met, n_slots, pad1, pad2;\n"
        "    float tol, pad3, pad4, pad5;\n"
        "};\n"
        "struct AeroBemtP {\n"
        "    uint b0, b1, Nr, nb;\n"
        "    uint regime, no_tip, has_ps, max_iters;\n"
        "    uint has_a, has_ap, has_dt, has_dq;\n"
        "    uint need_met, tg_size, pad1, pad2;\n"
        "    float r_hub, r_tip, tol, pad3;\n"
        "};\n"
        "struct AeroFlutP {\n"
        "    uint b0, b1, Nm, n_speeds;\n"
        "    uint shared_mats, max_iters, mat_mask, out_mask;\n"
        "    uint need_met, pad0, pad1, pad2;\n"
        "    float tol, pad3, pad4, pad5;\n"
        "};\n"
        "\n"
        "static inline void aero_set_flag(device AeroStat *st, uint fl) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "static inline bool aero_has_err(device AeroStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (AERO_ST_NONFINITE | AERO_ST_RANGE)) != 0u;\n"
        "}\n"
        "static inline bool aero_has_nonfinite(device AeroStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            AERO_ST_NONFINITE) != 0u;\n"
        "}\n"
        "static inline float norm3_safe(float x, float y, float z) {\n"
        "    float ax = fabs(x), ay = fabs(y), az = fabs(z);\n"
        "    float m = ax > ay ? ax : ay;\n"
        "    if (az > m) m = az;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float sx = x / m, sy = y / m, sz = z / m;\n"
        "    return m * sqrt(sx * sx + sy * sy + sz * sz);\n"
        "}\n"
        "static inline float hypot_safe(float a, float b) {\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float m = aa > ab ? aa : ab;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float sa = a / m, sb = b / m;\n"
        "    return m * sqrt(sa * sa + sb * sb);\n"
        "}\n"
        "static inline void ssq_add_f(thread float &sc, thread float &ss, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return;\n"
        "    if (!isfinite(ax)) { sc = ax; ss = 1.0f; return; }\n"
        "    if (!isfinite(sc)) return;\n"
        "    if (sc == 0.0f) { sc = ax; ss = 1.0f; }\n"
        "    else if (ax > sc) { float r = sc / ax; ss = 1.0f + ss * (r * r); sc = ax; }\n"
        "    else { float r = ax / sc; ss += r * r; }\n"
        "}\n"
        "static inline void aero_theodorsen(float k, thread float &f_out, thread float &g_out) {\n"
        "    if (k <= 1.0e-7f) { f_out = 1.0f; g_out = 0.0f; return; }\n"
        "    if (k <= 3.0f) {\n"
        "        float t = k / 3.0f;\n"
        "        float t2 = t * t;\n"
        "        float j0 = 1.0f + t2 * (-2.2499997f + t2 * (1.2656208f +\n"
        "            t2 * (-0.3163866f + t2 * (0.0444479f + t2 * (-0.0039444f + t2 * 0.0002100f)))));\n"
        "        float j1 = k * (0.5f + t2 * (-0.56249985f + t2 * (0.21093573f +\n"
        "            t2 * (-0.03954289f + t2 * (0.00443319f + t2 * (-0.00031761f + t2 * 0.00001109f))))));\n"
        "        float ln = (2.0f / AERO_PI) * log(0.5f * k);\n"
        "        float y0 = ln * j0 + 0.36746691f + t2 * (0.60559366f + t2 * (-0.74350384f +\n"
        "            t2 * (0.25300117f + t2 * (-0.04261214f + t2 * (0.00427916f - t2 * 0.00024846f)))));\n"
        "        float ky1 = k * ln * j1 + (-0.6366198f + t2 * (0.2212091f + t2 * (2.1682709f +\n"
        "            t2 * (-1.3164827f + t2 * (0.3123951f + t2 * (-0.0400976f + t2 * 0.0027873f))))));\n"
        "        float kj1 = k * j1;\n"
        "        float dr = k * (j1 + y0);\n"
        "        float di = k * j0 - ky1;\n"
        "        float m = fabs(dr) > fabs(di) ? fabs(dr) : fabs(di);\n"
        "        float sr = dr / m, si = di / m;\n"
        "        float nr = kj1 / m, ni = -ky1 / m;\n"
        "        float den = sr * sr + si * si;\n"
        "        f_out = (nr * sr + ni * si) / den;\n"
        "        g_out = (ni * sr - nr * si) / den;\n"
        "        return;\n"
        "    }\n"
        "    float t = 3.0f / k;\n"
        "    float f0 = 0.79788456f + t * (-0.00000077f + t * (-0.00552740f +\n"
        "        t * (-0.00009512f + t * (0.00137237f + t * (-0.00072805f + t * 0.00014476f)))));\n"
        "    float f1 = 0.79788456f + t * (0.00000156f + t * (0.01659667f +\n"
        "        t * (0.00017105f + t * (-0.00249511f + t * (0.00113653f - t * 0.00020033f)))));\n"
        "    float p0 = t * (-0.04166397f + t * (-0.00003954f + t * (0.00262573f +\n"
        "        t * (-0.00054125f + t * (-0.00029333f + t * 0.00013558f)))));\n"
        "    float p1 = t * (0.12499612f + t * (0.00005650f + t * (-0.00637879f +\n"
        "        t * (0.00074348f + t * (0.00079824f - t * 0.00029166f)))));\n"
        "    float dphi = p1 - p0;\n"
        "    float r = f1 / f0;\n"
        "    float a = r * cos(dphi);\n"
        "    float b = r * sin(dphi);\n"
        "    float op = 1.0f + a;\n"
        "    float den = op * op + b * b;\n"
        "    f_out = (a * op + b * b) / den;\n"
        "    g_out = -b / den;\n"
        "}\n"
        "\n"
        "kernel void aero_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                          constant uint &n [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "// ---- PILLAR 1: 3D Horseshoe Vortex-Lattice Method (VLM) ----\n"
        "kernel void aero_vlm_validate(\n"
        "    device const float *v1 [[buffer(0)]], device const float *v2 [[buffer(1)]],\n"
        "    device const float *cp [[buffer(2)]], device const float *nrm [[buffer(3)]],\n"
        "    device const float *area [[buffer(4)]], device const float *cond [[buffer(5)]],\n"
        "    device AeroStat *st [[buffer(6)]], constant AeroVlmP &p [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    for (uint i = gid; i < p.N; i += gsz) {\n"
        "        float x1 = v1[i*3u+0u], y1 = v1[i*3u+1u], z1 = v1[i*3u+2u];\n"
        "        float x2 = v2[i*3u+0u], y2 = v2[i*3u+1u], z2 = v2[i*3u+2u];\n"
        "        float xc = cp[i*3u+0u], yc = cp[i*3u+1u], zc = cp[i*3u+2u];\n"
        "        float nx = nrm[i*3u+0u], ny = nrm[i*3u+1u], nz = nrm[i*3u+2u];\n"
        "        float ar = area[i];\n"
        "        if (!isfinite(x1)||!isfinite(y1)||!isfinite(z1)||!isfinite(x2)||!isfinite(y2)||!isfinite(z2)||\n"
        "            !isfinite(xc)||!isfinite(yc)||!isfinite(zc)||!isfinite(nx)||!isfinite(ny)||!isfinite(nz)||!isfinite(ar)) {\n"
        "            fl |= AERO_ST_NONFINITE;\n"
        "        } else {\n"
        "            float ln = norm3_safe(x2-x1, y2-y1, z2-z1);\n"
        "            float nn = norm3_safe(nx, ny, nz);\n"
        "            if (!(ar > 0.0f) || !(ln > 0.0f) || !(nn > 0.0f)) fl |= AERO_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    for (uint c = gid; c < p.C; c += gsz) {\n"
        "        float c0 = cond[c*6u+0u], c1 = cond[c*6u+1u], c2 = cond[c*6u+2u];\n"
        "        float c3 = cond[c*6u+3u], c4 = cond[c*6u+4u], c5 = cond[c*6u+5u];\n"
        "        if (!isfinite(c0)||!isfinite(c1)||!isfinite(c2)||!isfinite(c3)||!isfinite(c4)||!isfinite(c5)) {\n"
        "            fl |= AERO_ST_NONFINITE;\n"
        "        } else if (fabs(c0) >= AERO_HALF_PI || fabs(c1) >= AERO_HALF_PI || !(c5 > 0.0f)) {\n"
        "            fl |= AERO_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) aero_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "kernel void aero_vlm_asm(\n"
        "    device const float *v1 [[buffer(0)]], device const float *v2 [[buffer(1)]],\n"
        "    device const float *cp [[buffer(2)]], device const float *nrm [[buffer(3)]],\n"
        "    device float *A [[buffer(4)]], device float *LU [[buffer(5)]],\n"
        "    device float *T [[buffer(6)]], device float *aic_out [[buffer(7)]],\n"
        "    device AeroStat *st [[buffer(8)]], constant AeroVlmP &p [[buffer(9)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (lid.x == 0u && lid.y == 0u) tg_skip = aero_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    threadgroup float sv1[16*3], sv2[16*3], scp[16*3], snrm[16*3], syzi[16*4];\n"
        "    uint i = p.r0 + tgid.y * 16u + lid.y;\n"
        "    uint j = tgid.x * 16u + lid.x;\n"
        "    if (lid.y == 0u && j < p.N) {\n"
        "        sv1[lid.x*3u+0u] = v1[j*3u+0u]; sv1[lid.x*3u+1u] = v1[j*3u+1u]; sv1[lid.x*3u+2u] = v1[j*3u+2u];\n"
        "        sv2[lid.x*3u+0u] = v2[j*3u+0u]; sv2[lid.x*3u+1u] = v2[j*3u+1u]; sv2[lid.x*3u+2u] = v2[j*3u+2u];\n"
        "    }\n"
        "    if (lid.x == 0u && i < p.r1) {\n"
        "        scp[lid.y*3u+0u] = cp[i*3u+0u]; scp[lid.y*3u+1u] = cp[i*3u+1u]; scp[lid.y*3u+2u] = cp[i*3u+2u];\n"
        "        float nx = nrm[i*3u+0u], ny = nrm[i*3u+1u], nz = nrm[i*3u+2u];\n"
        "        float nn = norm3_safe(nx, ny, nz);\n"
        "        snrm[lid.y*3u+0u] = nx / nn; snrm[lid.y*3u+1u] = ny / nn; snrm[lid.y*3u+2u] = nz / nn;\n"
        "        float y1i = v1[i*3u+1u], z1i = v1[i*3u+2u];\n"
        "        float y2i = v2[i*3u+1u], z2i = v2[i*3u+2u];\n"
        "        syzi[lid.y*4u+0u] = 0.5f * (y1i + y2i);\n"
        "        syzi[lid.y*4u+1u] = 0.5f * (z1i + z2i);\n"
        "        syzi[lid.y*4u+2u] = y2i - y1i;\n"
        "        syzi[lid.y*4u+3u] = z2i - z1i;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (i >= p.r1 || j >= p.N) return;\n"
        "    float x1 = sv1[lid.x*3u+0u], y1 = sv1[lid.x*3u+1u], z1 = sv1[lid.x*3u+2u];\n"
        "    float x2 = sv2[lid.x*3u+0u], y2 = sv2[lid.x*3u+1u], z2 = sv2[lid.x*3u+2u];\n"
        "    ulong idx = (ulong)i * (ulong)p.N + (ulong)j;\n"
        "    if (p.pad0 != 2u) {\n"
        "        float xc = scp[lid.y*3u+0u], yc = scp[lid.y*3u+1u], zc = scp[lid.y*3u+2u];\n"
        "        float nx = snrm[lid.y*3u+0u], ny = snrm[lid.y*3u+1u], nz = snrm[lid.y*3u+2u];\n"
        "        float r1x = xc - x1, r1y = yc - y1, r1z = zc - z1;\n"
        "        float r2x = xc - x2, r2y = yc - y2, r2z = zc - z2;\n"
        "        float nr1 = sqrt(r1x*r1x + r1y*r1y + r1z*r1z);\n"
        "        float nr2 = sqrt(r2x*r2x + r2y*r2y + r2z*r2z);\n"
        "        float cx = r1y*r2z - r1z*r2y, cy = r1z*r2x - r1x*r2z, cz = r1x*r2y - r1y*r2x;\n"
        "        float r12 = nr1 * nr2, rsum = nr1 + nr2;\n"
        "        float dot12 = r1x*r2x + r1y*r2y + r1z*r2z;\n"
        "        float db = r12 * (r12 + dot12) + p.eps2 * (rsum * rsum);\n"
        "        float vx = 0.0f, vy = 0.0f, vz = 0.0f;\n"
        "        if (db > 0.0f) { float sb = (AERO_INV_4PI * rsum) / db; vx = sb*cx; vy = sb*cy; vz = sb*cz; }\n"
        "        float a2 = r2y*r2y + r2z*r2z;\n"
        "        float s2 = r2x > 0.0f ? (AERO_INV_4PI * (nr2 + r2x)) / (nr2 * a2 + p.eps2 * (nr2 + r2x))\n"
        "                              : AERO_INV_4PI / (nr2 * (nr2 - r2x) + p.eps2);\n"
        "        vy += s2 * (-r2z); vz += s2 * r2y;\n"
        "        float a1 = r1y*r1y + r1z*r1z;\n"
        "        float s1 = r1x > 0.0f ? (AERO_INV_4PI * (nr1 + r1x)) / (nr1 * a1 + p.eps2 * (nr1 + r1x))\n"
        "                              : AERO_INV_4PI / (nr1 * (nr1 - r1x) + p.eps2);\n"
        "        vy -= s1 * (-r1z); vz -= s1 * r1y;\n"
        "        float aij = vx*nx + vy*ny + vz*nz;\n"
        "        A[idx] = aij;\n"
        "        LU[idx] = aij;\n"
        "        if (p.has_aic != 0u) aic_out[idx] = aij;\n"
        "    }\n"
        "    if (p.pad0 != 1u) {\n"
        "        float ymi = syzi[lid.y*4u+0u], zmi = syzi[lid.y*4u+1u];\n"
        "        float dyi = syzi[lid.y*4u+2u], dzi = syzi[lid.y*4u+3u];\n"
        "        float dy2 = ymi - y2, dz2 = zmi - z2;\n"
        "        float dy1 = ymi - y1, dz1 = zmi - z1;\n"
        "        float t2 = (dy2*dyi + dz2*dzi) / (dy2*dy2 + dz2*dz2 + p.eps2);\n"
        "        float t1 = (dy1*dyi + dz1*dzi) / (dy1*dy1 + dz1*dz1 + p.eps2);\n"
        "        T[idx] = -(t2 - t1) * AERO_INV_2PI;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void aero_vlm_rhs(\n"
        "    device const float *cp [[buffer(0)]], device const float *nrm [[buffer(1)]],\n"
        "    device const float *cond [[buffer(2)]], device float *rhs [[buffer(3)]],\n"
        "    device float *xmat [[buffer(4)]], device AeroStat *st [[buffer(5)]],\n"
        "    constant AeroVlmP &p [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (aero_has_err(st)) return;\n"
        "    uint nc = p.c1 - p.c0;\n"
        "    uint i = gid.x, cc = gid.y;\n"
        "    if (cc >= nc || i >= p.N) return;\n"
        "    uint c = p.c0 + cc;\n"
        "    float nx = nrm[i*3u+0u], ny = nrm[i*3u+1u], nz = nrm[i*3u+2u];\n"
        "    float nn = norm3_safe(nx, ny, nz);\n"
        "    nx /= nn; ny /= nn; nz /= nn;\n"
        "    float rx = cp[i*3u+0u] - p.x_ref, ry = cp[i*3u+1u] - p.y_ref, rz = cp[i*3u+2u] - p.z_ref;\n"
        "    float al = cond[c*6u+0u], be = cond[c*6u+1u];\n"
        "    float ph = cond[c*6u+2u], qh = cond[c*6u+3u], rh = cond[c*6u+4u], vinf = cond[c*6u+5u];\n"
        "    float vx0 = vinf * cos(al) * cos(be), vy0 = -vinf * sin(be), vz0 = vinf * sin(al) * cos(be);\n"
        "    float ox = (2.0f * vinf * ph) / p.b_ref;\n"
        "    float oy = (2.0f * vinf * qh) / p.c_ref;\n"
        "    float oz = (2.0f * vinf * rh) / p.b_ref;\n"
        "    float vlx = vx0 - (oy*rz - oz*ry);\n"
        "    float vly = vy0 - (oz*rx - ox*rz);\n"
        "    float vlz = vz0 - (ox*ry - oy*rx);\n"
        "    float bval = -(vlx*nx + vly*ny + vlz*nz);\n"
        "    ulong idx = (ulong)cc * (ulong)p.N + (ulong)i;\n"
        "    rhs[idx] = bval;\n"
        "    xmat[idx] = bval;\n"
        "}\n"
        "\n"
        "// Blocked single-CB GPU LU (NB = 32) with simdgroup_float8x8 trailing GEMM\n"
        "kernel void aero_lu_panel32(\n"
        "    device float *LU [[buffer(0)]], device uint *ipiv [[buffer(1)]],\n"
        "    device AeroStat *st [[buffer(2)]], constant AeroLuStepP &s [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = aero_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    threadgroup float s_max[4];\n"
        "    threadgroup uint s_idx[4];\n"
        "    threadgroup float s_piv[32];\n"
        "    uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    uint N = s.N, k0 = s.k, nb = s.nb;\n"
        "    for (uint jj = 0u; jj < nb; jj++) {\n"
        "        uint col = k0 + jj;\n"
        "        float bval = -1.0f;\n"
        "        uint bidx = col;\n"
        "        uint bad = 0u;\n"
        "        for (uint i = col + tid; i < N; i += 128u) {\n"
        "            float v = fabs(LU[(ulong)i * N + col]);\n"
        "            if (!isfinite(v)) bad = 1u;\n"
        "            else if (v > bval) { bval = v; bidx = i; }\n"
        "        }\n"
        "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_xor(bval, off);\n"
        "            uint oi = simd_shuffle_xor(bidx, off);\n"
        "            uint ob = simd_shuffle_xor(bad, off);\n"
        "            bad |= ob;\n"
        "            if (ov > bval || (ov == bval && oi < bidx)) { bval = ov; bidx = oi; }\n"
        "        }\n"
        "        if (ln == 0u) { s_max[sg] = bad != 0u ? NAN : bval; s_idx[sg] = bidx; }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float fm = -1.0f; uint fi = col; uint fb = 0u;\n"
        "            for (uint q = 0u; q < 4u; q++) {\n"
        "                if (!isfinite(s_max[q])) fb = 1u;\n"
        "                else if (s_max[q] > fm || (s_max[q] == fm && s_idx[q] < fi)) {\n"
        "                    fm = s_max[q]; fi = s_idx[q];\n"
        "                }\n"
        "            }\n"
        "            if (fb != 0u) { aero_set_flag(st, AERO_ST_NONFINITE); s_max[0] = -1.0f; }\n"
        "            else if (fm <= 1.0e-30f) { aero_set_flag(st, AERO_ST_RANGE); s_max[0] = -1.0f; }\n"
        "            else { s_max[0] = fm; s_idx[0] = fi; ipiv[col] = fi; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (s_max[0] < 0.0f) return;\n"
        "        uint piv_r = s_idx[0];\n"
        "        if (piv_r != col && tid < nb) {\n"
        "            float tmp = LU[(ulong)col * N + (k0 + tid)];\n"
        "            LU[(ulong)col * N + (k0 + tid)] = LU[(ulong)piv_r * N + (k0 + tid)];\n"
        "            LU[(ulong)piv_r * N + (k0 + tid)] = tmp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (tid < nb) s_piv[tid] = LU[(ulong)col * N + (k0 + tid)];\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        float akk = s_piv[jj];\n"
        "        for (uint i = col + 1u + tid; i < N; i += 128u) {\n"
        "            float lik = LU[(ulong)i * N + col] / akk;\n"
        "            LU[(ulong)i * N + col] = lik;\n"
        "            for (uint c = jj + 1u; c < nb; c++) {\n"
        "                LU[(ulong)i * N + (k0 + c)] -= lik * s_piv[c];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void aero_lu_swap_trsm32(\n"
        "    device float *LU [[buffer(0)]], device const uint *ipiv [[buffer(1)]],\n"
        "    device AeroStat *st [[buffer(2)]], constant AeroLuStepP &s [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(aero_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    uint N = s.N, k0 = s.k, nb = s.nb;\n"
        "    uint col = tgid * 32u + tid;\n"
        "    if (col >= N || (col >= k0 && col < k0 + nb)) return;\n"
        "    for (uint jj = 0u; jj < nb; jj++) {\n"
        "        uint r0 = k0 + jj;\n"
        "        uint r1 = ipiv[r0];\n"
        "        if (r1 != r0) {\n"
        "            float t = LU[(ulong)r0 * N + col];\n"
        "            LU[(ulong)r0 * N + col] = LU[(ulong)r1 * N + col];\n"
        "            LU[(ulong)r1 * N + col] = t;\n"
        "        }\n"
        "    }\n"
        "    if (col >= k0 + nb) {\n"
        "        // Solve L11 * U12 = A12 for this column\n"
        "        float ucol[32];\n"
        "        for (uint i = 0u; i < nb; i++) ucol[i] = LU[(ulong)(k0 + i) * N + col];\n"
        "        for (uint i = 1u; i < nb; i++) {\n"
        "            float sum = ucol[i];\n"
        "            for (uint j = 0u; j < i; j++) {\n"
        "                sum -= LU[(ulong)(k0 + i) * N + (k0 + j)] * ucol[j];\n"
        "            }\n"
        "            ucol[i] = sum;\n"
        "        }\n"
        "        for (uint i = 0u; i < nb; i++) LU[(ulong)(k0 + i) * N + col] = ucol[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 32x32x32 hardware simdgroup_float8x8 trailing Schur update: A22 -= L21 * U12\n"
        "kernel void aero_lu_gemm32(\n"
        "    device float *LU [[buffer(0)]], device AeroStat *st [[buffer(1)]],\n"
        "    constant AeroLuStepP &s [[buffer(2)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = aero_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint N = s.N, k0 = s.k, nb = s.nb;\n"
        "    uint r0 = k0 + nb + tgid.y * 32u;\n"
        "    uint c0 = k0 + nb + tgid.x * 32u;\n"
        "    if (r0 >= N || c0 >= N) return;\n"
        "    threadgroup float sA[32 * 36];\n"
        "    threadgroup float sB[32 * 36];\n"
        "    threadgroup float sC[32 * 36];\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint r = idx >> 5u, c = idx & 31u;\n"
        "        sA[r * 36u + c] = (r0 + r < N && c < nb) ? LU[(ulong)(r0 + r) * N + (k0 + c)] : 0.0f;\n"
        "        sB[r * 36u + c] = (r < nb && c0 + c < N) ? LU[(ulong)(k0 + r) * N + (c0 + c)] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint sg = tid >> 5u;\n"
        "    uint sr = (sg >> 1u) * 16u;\n"
        "    uint sc = (sg & 1u) * 16u;\n"
        "    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    for (uint kk = 0u; kk < nb; kk += 8u) {\n"
        "        simdgroup_float8x8 a0, a1, b0, b1;\n"
        "        simdgroup_load(a0, sA + sr * 36u + kk, 36u);\n"
        "        simdgroup_load(a1, sA + (sr + 8u) * 36u + kk, 36u);\n"
        "        simdgroup_load(b0, sB + kk * 36u + sc, 36u);\n"
        "        simdgroup_load(b1, sB + kk * 36u + (sc + 8u), 36u);\n"
        "        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
        "        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
        "        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
        "        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
        "    }\n"
        "    simdgroup_store(acc00, sC + sr * 36u + sc, 36u);\n"
        "    simdgroup_store(acc01, sC + sr * 36u + (sc + 8u), 36u);\n"
        "    simdgroup_store(acc10, sC + (sr + 8u) * 36u + sc, 36u);\n"
        "    simdgroup_store(acc11, sC + (sr + 8u) * 36u + (sc + 8u), 36u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint r = idx >> 5u, c = idx & 31u;\n"
        "        if (r0 + r < N && c0 + c < N) {\n"
        "            LU[(ulong)(r0 + r) * N + (c0 + c)] -= sC[r * 36u + c];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Solve P * L * U * X^T = B^T in place in row-major X [nc x N] (1 simdgroup per condition)\n"
        "kernel void aero_lu_solve_rhs(\n"
        "    device const float *LU [[buffer(0)]], device const uint *ipiv [[buffer(1)]],\n"
        "    device float *X [[buffer(2)]], device AeroStat *st [[buffer(3)]],\n"
        "    constant AeroLuStepP &s [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(aero_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    uint N = s.N, nc = s.C;\n"
        "    if (tgid >= nc) return;\n"
        "    device float *Xc = X + (ulong)tgid * N;\n"
        "    if (tid == 0u) {\n"
        "        for (uint i = 0u; i < N; i++) {\n"
        "            uint r1 = ipiv[i];\n"
        "            if (r1 != i) { float t = Xc[i]; Xc[i] = Xc[r1]; Xc[r1] = t; }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint i = 1u; i < N; i++) {\n"
        "        device const float *ri = LU + (ulong)i * N;\n"
        "        float part = 0.0f;\n"
        "        for (uint j = tid; j < i; j += 32u) part += ri[j] * Xc[j];\n"
        "        float tot = simd_sum(part);\n"
        "        if (tid == 0u) Xc[i] -= tot;\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    for (uint ii = N; ii > 0u; ii--) {\n"
        "        uint i = ii - 1u;\n"
        "        device const float *ri = LU + (ulong)i * N;\n"
        "        float part = 0.0f;\n"
        "        for (uint j = i + 1u + tid; j < N; j += 32u) part += ri[j] * Xc[j];\n"
        "        float tot = simd_sum(part);\n"
        "        if (tid == 0u) {\n"
        "            float v = (Xc[i] - tot) / ri[i];\n"
        "            if (!isfinite(v)) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "            Xc[i] = v;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "}\n"
        "\n"
        "// VLM post-processing: copy coalesced X -> gamma_out, Trefftz T*gamma, residual, loads\n"
        "kernel void aero_vlm_post(\n"
        "    device const float *v1 [[buffer(0)]], device const float *v2 [[buffer(1)]],\n"
        "    device const float *nrm [[buffer(2)]], device const float *area [[buffer(3)]],\n"
        "    device const float *cond [[buffer(4)]], device const float *A [[buffer(5)]],\n"
        "    device const float *T [[buffer(6)]], device const float *rhs [[buffer(7)]],\n"
        "    device const float *X [[buffer(8)]], device float *gamma_out [[buffer(9)]],\n"
        "    device float *dcp_out [[buffer(10)]], device float *coeffs_out [[buffer(11)]],\n"
        "    device float *batch_met [[buffer(12)]], device AeroStat *st [[buffer(13)]],\n"
        "    constant AeroVlmP &p [[buffer(14)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = aero_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint nc = p.c1 - p.c0;\n"
        "    if (tgid >= nc) return;\n"
        "    uint c = p.c0 + tgid;\n"
        "    uint N = p.N;\n"
        "    float al = cond[c*6u+0u], be = cond[c*6u+1u];\n"
        "    float ph = cond[c*6u+2u], qh = cond[c*6u+3u], rh = cond[c*6u+4u], vinf = cond[c*6u+5u];\n"
        "    float ca = cos(al), sa = sin(al), cb = cos(be), sb = sin(be);\n"
        "    float vx0 = vinf*ca*cb, vy0 = -vinf*sb, vz0 = vinf*sa*cb;\n"
        "    float ox = (2.0f*vinf*ph)/p.b_ref, oy = (2.0f*vinf*qh)/p.c_ref, oz = (2.0f*vinf*rh)/p.b_ref;\n"
        "    float inv_v2 = 1.0f / (vinf * vinf);\n"
        "    device float *gout = gamma_out + (ulong)c * N;\n"
        "    device const float *Xc = X + (ulong)tgid * N;\n"
        "    device const float *Rc = rhs + (ulong)tgid * N;\n"
        "    for (uint i = tid; i < N; i += 128u) gout[i] = Xc[i];\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    float fx = 0.0f, fy = 0.0f, fz = 0.0f, mx = 0.0f, my = 0.0f, mz = 0.0f, di = 0.0f;\n"
        "    float rmax = 0.0f, bmax = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tid; i < N; i += 128u) {\n"
        "        float gi = gout[i];\n"
        "        if (!isfinite(gi)) bad = 1u;\n"
        "        ssq_add_f(sc, ss, gi);\n"
        "        float agi = fabs(gi); if (agi > pk) pk = agi;\n"
        "        float x1 = v1[i*3u+0u], y1 = v1[i*3u+1u], z1 = v1[i*3u+2u];\n"
        "        float x2 = v2[i*3u+0u], y2 = v2[i*3u+1u], z2 = v2[i*3u+2u];\n"
        "        float lx = x2-x1, ly = y2-y1, lz = z2-z1;\n"
        "        float bx = 0.5f*(x1+x2) - p.x_ref, by = 0.5f*(y1+y2) - p.y_ref, bz = 0.5f*(z1+z2) - p.z_ref;\n"
        "        float vlx = vx0 - (oy*bz - oz*by), vly = vy0 - (oz*bx - ox*bz), vlz = vz0 - (ox*by - oy*bx);\n"
        "        float fix = gi*(vly*lz - vlz*ly), fiy = gi*(vlz*lx - vlx*lz), fiz = gi*(vlx*ly - vly*lx);\n"
        "        fx += fix; fy += fiy; fz += fiz;\n"
        "        mx += by*fiz - bz*fiy; my += bz*fix - bx*fiz; mz += bx*fiy - by*fix;\n"
        "        if (p.has_dcp != 0u) {\n"
        "            float nx = nrm[i*3u+0u], ny = nrm[i*3u+1u], nz = nrm[i*3u+2u];\n"
        "            float nn = norm3_safe(nx, ny, nz);\n"
        "            float fn = (fix*nx + fiy*ny + fiz*nz) / nn;\n"
        "            dcp_out[(ulong)c * N + i] = (2.0f * fn * inv_v2) / area[i];\n"
        "        }\n"
        "        float wt = 0.0f, ag = 0.0f;\n"
        "        ulong row = (ulong)i * N;\n"
        "        for (uint j = 0u; j < N; j++) {\n"
        "            float gj = gout[j];\n"
        "            wt += T[row + j] * gj;\n"
        "            ag += A[row + j] * gj;\n"
        "        }\n"
        "        di += 0.5f * gi * wt;\n"
        "        float bi = Rc[i];\n"
        "        float re = fabs(ag - bi), ab = fabs(bi);\n"
        "        if (re > rmax) rmax = re;\n"
        "        if (ab > bmax) bmax = ab;\n"
        "    }\n"
        "    threadgroup float red[12 * 4];\n"
        "    uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    fx = simd_sum(fx); fy = simd_sum(fy); fz = simd_sum(fz);\n"
        "    mx = simd_sum(mx); my = simd_sum(my); mz = simd_sum(mz); di = simd_sum(di);\n"
        "    rmax = simd_max(rmax); bmax = simd_max(bmax); pk = simd_max(pk);\n"
        "    bad = simd_or(bad);\n"
        "    // Reduce ssq inside simdgroup\n"
        "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_xor(sc, off), oss = simd_shuffle_xor(ss, off);\n"
        "        if (osc > 0.0f) {\n"
        "            if (sc == 0.0f) { sc = osc; ss = oss; }\n"
        "            else if (osc >= sc) { float r = sc / osc; ss = oss + ss * (r * r); sc = osc; }\n"
        "            else { float r = osc / sc; ss += oss * (r * r); }\n"
        "        }\n"
        "    }\n"
        "    if (ln == 0u) {\n"
        "        red[0*4+sg]=fx; red[1*4+sg]=fy; red[2*4+sg]=fz; red[3*4+sg]=mx;\n"
        "        red[4*4+sg]=my; red[5*4+sg]=mz; red[6*4+sg]=di; red[7*4+sg]=rmax;\n"
        "        red[8*4+sg]=bmax; red[9*4+sg]=sc; red[10*4+sg]=ss; red[11*4+sg]=bad != 0u ? -1.0f : pk;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float FX=0,FY=0,FZ=0,MX=0,MY=0,MZ=0,DI=0,RM=0,BM=0,SC=0,SS=0,PK=0;\n"
        "        uint BD = 0u;\n"
        "        for (uint q = 0u; q < 4u; q++) {\n"
        "            FX+=red[0*4+q]; FY+=red[1*4+q]; FZ+=red[2*4+q]; MX+=red[3*4+q];\n"
        "            MY+=red[4*4+q]; MZ+=red[5*4+q]; DI+=red[6*4+q];\n"
        "            if (red[7*4+q] > RM) RM = red[7*4+q];\n"
        "            if (red[8*4+q] > BM) BM = red[8*4+q];\n"
        "            float qsc = red[9*4+q], qss = red[10*4+q];\n"
        "            if (qsc > 0.0f) {\n"
        "                if (SC == 0.0f) { SC = qsc; SS = qss; }\n"
        "                else if (qsc >= SC) { float r = SC/qsc; SS = qss + SS*(r*r); SC = qsc; }\n"
        "                else { float r = qsc/SC; SS += qss*(r*r); }\n"
        "            }\n"
        "            if (red[11*4+q] < 0.0f) BD = 1u; else if (red[11*4+q] > PK) PK = red[11*4+q];\n"
        "        }\n"
        "        float q_s = 0.5f * vinf * vinf * p.s_ref;\n"
        "        float cl = (-FX*sa + FZ*ca) / q_s;\n"
        "        float cdi = DI / q_s;\n"
        "        float cy = FY / q_s;\n"
        "        float cl_r = -MX / (q_s * p.b_ref);\n"
        "        float cm_p = MY / (q_s * p.c_ref);\n"
        "        float cn_y = -MZ / (q_s * p.b_ref);\n"
        "        float ar = (p.b_ref * p.b_ref) / p.s_ref;\n"
        "        float e_osw = (fabs(cdi) > 1.0e-12f && fabs(cl) > 1.0e-8f) ? (cl*cl)/(AERO_PI*ar*cdi) : 0.0f;\n"
        "        float resid = BM > 0.0f ? RM / BM : RM;\n"
        "        device float *co = coeffs_out + (ulong)c * 8u;\n"
        "        co[0]=cl; co[1]=cdi; co[2]=cy; co[3]=cl_r; co[4]=cm_p; co[5]=cn_y; co[6]=e_osw; co[7]=resid;\n"
        "        if (BD != 0u || !isfinite(cl) || !isfinite(cdi) || !isfinite(cy) || !isfinite(cl_r) || !isfinite(cm_p) || !isfinite(cn_y)) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "        if (p.need_met != 0u) {\n"
        "            batch_met[tgid*5u+0u]=cl; batch_met[tgid*5u+1u]=cdi;\n"
        "            batch_met[tgid*5u+2u]=SC; batch_met[tgid*5u+3u]=SS; batch_met[tgid*5u+4u]=PK;\n"
        "        }\n"
        "    }\n"
        "}\n";
}

static NSString *aero_metal_source_part2(void)
{
    return
        @"// ---- PILLAR 2: 2D Linear-Strength Airfoil Vortex-Panel Method ----\n"
        "static inline float compress_cp(float cp0, float mach, uint comp) {\n"
        "    if (comp == 0u || mach <= 0.0f) return cp0;\n"
        "    float m2 = mach * mach;\n"
        "    float beta = sqrt(1.0f - m2);\n"
        "    if (comp == 1u) return cp0 / beta;\n"
        "    float den = beta + (m2 / (1.0f + beta)) * (0.5f * cp0);\n"
        "    float fl = 0.05f * beta;\n"
        "    if (den < fl) den = fl;\n"
        "    return cp0 / den;\n"
        "}\n"
        "\n"
        "kernel void aero_p2d_val_geom(\n"
        "    device const float *nodes_xy [[buffer(0)]], device const float *alpha_rad [[buffer(1)]],\n"
        "    device const float *mach [[buffer(2)]], device float *geom [[buffer(3)]],\n"
        "    device AeroStat *st [[buffer(4)]], constant AeroP2dP &p [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint nb = p.b1 - p.b0;\n"
        "    if (tgid >= nb) return;\n"
        "    uint b = p.b0 + tgid;\n"
        "    uint N = p.N;\n"
        "    uint fl = 0u;\n"
        "    if (tid == 0u) {\n"
        "        float al = alpha_rad[b];\n"
        "        float mc = p.has_mach != 0u ? mach[b] : 0.0f;\n"
        "        if (!isfinite(al) || !isfinite(mc)) fl |= AERO_ST_NONFINITE;\n"
        "        else if (fabs(al) >= AERO_HALF_PI || mc < 0.0f || mc >= 0.7f) fl |= AERO_ST_RANGE;\n"
        "    }\n"
        "    uint do_geom = (p.shared_geom == 0u || tgid == 0u) ? 1u : 0u;\n"
        "    if (do_geom != 0u) {\n"
        "        uint g_idx = p.shared_geom != 0u ? 0u : tgid;\n"
        "        device const float *xy = nodes_xy + (p.shared_geom != 0u ? 0ul : (ulong)b * (N + 1u) * 2ul);\n"
        "        uint stride = 5u * N + 5u * (N + 1u) + 1u;\n"
        "        device float *g = geom + (ulong)g_idx * stride;\n"
        "        device float *dx = g, *dy = dx + N, *L = dy + N, *ct = L + N, *st_a = ct + N;\n"
        "        device float *px = st_a + N, *py = px + (N + 1u), *tx = py + (N + 1u);\n"
        "        device float *ty = tx + (N + 1u), *W = ty + (N + 1u);\n"
        "        for (uint k = tid; k < (N + 1u) * 2u; k += 128u) {\n"
        "            if (!isfinite(xy[k])) fl |= AERO_ST_NONFINITE;\n"
        "        }\n"
        "        threadgroup uint s_fl[4];\n"
        "        uint sg = tid >> 5u, ln = tid & 31u;\n"
        "        uint sf = simd_or(fl);\n"
        "        if (ln == 0u) s_fl[sg] = sf;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint all_fl = s_fl[0] | s_fl[1] | s_fl[2] | s_fl[3];\n"
        "        if ((all_fl & AERO_ST_NONFINITE) != 0u) {\n"
        "            if (tid == 0u) aero_set_flag(st, all_fl);\n"
        "            return;\n"
        "        }\n"
        "        float lxmin = xy[0], lxmax = xy[0];\n"
        "        for (uint j = tid; j < N; j += 128u) {\n"
        "            float x0 = xy[j*2u], y0 = xy[j*2u+1u];\n"
        "            float x1 = xy[(j+1u)*2u], y1 = xy[(j+1u)*2u+1u];\n"
        "            if (x0 < lxmin) lxmin = x0; if (x1 < lxmin) lxmin = x1;\n"
        "            if (x0 > lxmax) lxmax = x0; if (x1 > lxmax) lxmax = x1;\n"
        "            float d_x = x1 - x0, d_y = y1 - y0;\n"
        "            float lj = hypot_safe(d_x, d_y);\n"
        "            if (!(lj > 0.0f) || !isfinite(lj)) { fl |= AERO_ST_RANGE; lj = 1.0f; }\n"
        "            dx[j] = d_x; dy[j] = d_y; L[j] = lj; ct[j] = d_x / lj; st_a[j] = d_y / lj;\n"
        "        }\n"
        "        threadgroup float s_mn[4], s_mx[4];\n"
        "        float mn = simd_min(lxmin), mx = simd_max(lxmax);\n"
        "        if (ln == 0u) { s_mn[sg] = mn; s_mx[sg] = mx; }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float gmn = s_mn[0], gmx = s_mx[0];\n"
        "            for (uint q = 1u; q < 4u; q++) {\n"
        "                if (s_mn[q] < gmn) gmn = s_mn[q];\n"
        "                if (s_mx[q] > gmx) gmx = s_mx[q];\n"
        "            }\n"
        "            float ch = gmx - gmn;\n"
        "            if (!(ch > 0.0f) || !isfinite(ch)) { fl |= AERO_ST_RANGE; ch = 1.0f; }\n"
        "            W[N + 1u] = ch;\n"
        "        }\n"
        "        for (uint i = tid; i <= N; i += 128u) {\n"
        "            float Tx, Ty;\n"
        "            if (i == 0u) {\n"
        "                Tx = 0.5f * dx[0]; Ty = 0.5f * dy[0];\n"
        "                px[0] = xy[0] + 0.25f * dx[0]; py[0] = xy[1] + 0.25f * dy[0];\n"
        "            } else if (i == N) {\n"
        "                Tx = 0.5f * dx[N-1u]; Ty = 0.5f * dy[N-1u];\n"
        "                px[N] = xy[N*2u] - 0.25f * dx[N-1u]; py[N] = xy[N*2u+1u] - 0.25f * dy[N-1u];\n"
        "            } else {\n"
        "                Tx = 0.5f * (dx[i-1u] + dx[i]); Ty = 0.5f * (dy[i-1u] + dy[i]);\n"
        "                px[i] = xy[i*2u]; py[i] = xy[i*2u+1u];\n"
        "            }\n"
        "            float wi = hypot_safe(Tx, Ty);\n"
        "            if (!(wi > 0.0f) || !isfinite(wi)) { fl |= AERO_ST_RANGE; wi = 1.0f; }\n"
        "            W[i] = wi; tx[i] = Tx / wi; ty[i] = Ty / wi;\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) aero_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "// Blocked NB=16 simdgroup_float8x8 pivoted LU helper for M <= 516 in TG=128\n"
        "static inline bool aero_blocked_lu16(device float *LU, device uint *piv, uint M,\n"
        "                                     device AeroStat *st, uint tid,\n"
        "                                     threadgroup float *sA, threadgroup float *sB,\n"
        "                                     threadgroup float *sC, threadgroup float *s_max,\n"
        "                                     threadgroup uint *s_idx, threadgroup float *s_piv16) {\n"
        "    uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    uint sr = (sg >> 1u) * 16u, sc = (sg & 1u) * 16u;\n"
        "    for (uint k0 = 0u; k0 < M; k0 += 16u) {\n"
        "        uint kb = (M - k0) < 16u ? (M - k0) : 16u;\n"
        "        uint k1 = k0 + kb;\n"
        "        for (uint jj = 0u; jj < kb; jj++) {\n"
        "            uint col = k0 + jj;\n"
        "            float bv = -1.0f; uint bi = col, fb = 0u;\n"
        "            for (uint i = col + tid; i < M; i += 128u) {\n"
        "                float v = fabs(LU[(ulong)i * M + col]);\n"
        "                if (!isfinite(v)) fb = 1u;\n"
        "                else if (v > bv) { bv = v; bi = i; }\n"
        "            }\n"
        "            for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "                float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);\n"
        "                fb |= simd_shuffle_xor(fb, off);\n"
        "                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "            }\n"
        "            if (ln == 0u) { s_max[sg] = fb != 0u ? NAN : bv; s_idx[sg] = bi; }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float fm = -1.0f; uint fi = col, fbb = 0u;\n"
        "                for (uint q = 0u; q < 4u; q++) {\n"
        "                    if (!isfinite(s_max[q])) fbb = 1u;\n"
        "                    else if (s_max[q] > fm || (s_max[q] == fm && s_idx[q] < fi)) { fm = s_max[q]; fi = s_idx[q]; }\n"
        "                }\n"
        "                if (fbb != 0u) { aero_set_flag(st, AERO_ST_NONFINITE); s_max[0] = -1.0f; }\n"
        "                else if (fm <= 1.0e-30f) { aero_set_flag(st, AERO_ST_RANGE); s_max[0] = -1.0f; }\n"
        "                else { s_max[0] = fm; s_idx[0] = fi; uint tp = piv[col]; piv[col] = piv[fi]; piv[fi] = tp; }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (s_max[0] < 0.0f) return false;\n"
        "            uint pr = s_idx[0];\n"
        "            if (pr != col) {\n"
        "                for (uint j = tid; j < M; j += 128u) {\n"
        "                    float t = LU[(ulong)col * M + j];\n"
        "                    LU[(ulong)col * M + j] = LU[(ulong)pr * M + j];\n"
        "                    LU[(ulong)pr * M + j] = t;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid < kb) s_piv16[tid] = LU[(ulong)col * M + (k0 + tid)];\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            float akk = s_piv16[jj];\n"
        "            for (uint i = col + 1u + tid; i < M; i += 128u) {\n"
        "                device float *ri = LU + (ulong)i * M;\n"
        "                float lik = ri[col] / akk;\n"
        "                ri[col] = lik;\n"
        "                for (uint c = jj + 1u; c < kb; c++) ri[k0 + c] -= lik * s_piv16[c];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (k1 >= M) break;\n"
        "        for (uint idx = tid; idx < kb * kb; idx += 128u) {\n"
        "            uint r = idx / kb, c = idx % kb;\n"
        "            sA[r * 16u + c] = LU[(ulong)(k0 + r) * M + (k0 + c)];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint j = k1 + tid; j < M; j += 128u) {\n"
        "            float ucol[16];\n"
        "            for (uint r = 0u; r < kb; r++) ucol[r] = LU[(ulong)(k0 + r) * M + j];\n"
        "            for (uint r = 1u; r < kb; r++) {\n"
        "                float sum = ucol[r];\n"
        "                for (uint c = 0u; c < r; c++) sum -= sA[r * 16u + c] * ucol[c];\n"
        "                ucol[r] = sum;\n"
        "            }\n"
        "            for (uint r = 0u; r < kb; r++) LU[(ulong)(k0 + r) * M + j] = ucol[r];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint r0 = k1; r0 < M; r0 += 32u) {\n"
        "            for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "                uint r = idx >> 4u, c = idx & 15u;\n"
        "                sA[r * 16u + c] = (r0 + r < M) ? LU[(ulong)(r0 + r) * M + (k0 + c)] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint c0 = k1; c0 < M; c0 += 32u) {\n"
        "                for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "                    uint r = idx >> 5u, c = idx & 31u;\n"
        "                    sB[r * 32u + c] = (c0 + c < M) ? LU[(ulong)(k0 + r) * M + (c0 + c)] : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                    simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                    simdgroup_load(a0, sA + sr * 16u + kk, 16u);\n"
        "                    simdgroup_load(a1, sA + (sr + 8u) * 16u + kk, 16u);\n"
        "                    simdgroup_load(b0, sB + kk * 32u + sc, 32u);\n"
        "                    simdgroup_load(b1, sB + kk * 32u + (sc + 8u), 32u);\n"
        "                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
        "                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
        "                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
        "                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
        "                }\n"
        "                simdgroup_store(acc00, sC + sr * 32u + sc, 32u);\n"
        "                simdgroup_store(acc01, sC + sr * 32u + (sc + 8u), 32u);\n"
        "                simdgroup_store(acc10, sC + (sr + 8u) * 32u + sc, 32u);\n"
        "                simdgroup_store(acc11, sC + (sr + 8u) * 32u + (sc + 8u), 32u);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "                    uint r = idx >> 5u, c = idx & 31u;\n"
        "                    if (r0 + r < M && c0 + c < M) {\n"
        "                        LU[(ulong)(r0 + r) * M + (c0 + c)] -= sC[r * 32u + c];\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "kernel void aero_p2d_asm(\n"
        "    device const float *nodes_xy [[buffer(0)]], device const float *geom [[buffer(1)]],\n"
        "    device float *A_all [[buffer(2)]], device AeroStat *st [[buffer(3)]],\n"
        "    constant AeroP2dP &p [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = aero_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint N = p.N, M = N + 2u;\n"
        "    uint n_geom = p.shared_geom != 0u ? 1u : (p.b1 - p.b0);\n"
        "    if (tgid >= n_geom) return;\n"
        "    uint b = p.b0 + tgid;\n"
        "    device const float *xy = nodes_xy + (p.shared_geom != 0u ? 0ul : (ulong)b * (N + 1u) * 2ul);\n"
        "    uint stride = 5u * N + 5u * (N + 1u) + 1u;\n"
        "    device const float *g = geom + (ulong)tgid * stride;\n"
        "    device const float *L = g + 2u * N, *ct = L + N, *st_a = ct + N;\n"
        "    device const float *px = st_a + N, *py = px + (N + 1u), *tx = py + (N + 1u), *ty = tx + (N + 1u);\n"
        "    threadgroup float sxy[513 * 2], sL[512], sct[512], sst[512];\n"
        "    for (uint k = tid; k < (N + 1u) * 2u; k += 128u) sxy[k] = xy[k];\n"
        "    for (uint k = tid; k < N; k += 128u) { sL[k] = L[k]; sct[k] = ct[k]; sst[k] = st_a[k]; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = tid; i <= N; i += 128u) {\n"
        "        device float *Ai = A_all + ((ulong)tgid * M + i) * M;\n"
        "        for (uint k = 0u; k <= N; k++) Ai[k] = 0.0f;\n"
        "        float pxi = px[i], pyi = py[i], txi = tx[i], tyi = ty[i];\n"
        "        for (uint j = 0u; j < N; j++) {\n"
        "            if (i == 0u && j == 0u) { Ai[0] += -0.375f; Ai[1] += -0.125f; continue; }\n"
        "            if (i == N && j == N - 1u) { Ai[N-1u] += -0.125f; Ai[N] += -0.375f; continue; }\n"
        "            float ctj = sct[j], stj = sst[j], lj = sL[j];\n"
        "            float tj_ti = ctj * txi + stj * tyi;\n"
        "            float nj_ti = (-stj) * txi + ctj * tyi;\n"
        "            if (i >= 1u && i < N && (j == i || j == i - 1u)) {\n"
        "                float ua, ub, wa, wb;\n"
        "                if (j == i) { ua = -0.25f; ub = 0.0f; wa = (log(lj) - 1.0f) * AERO_INV_2PI; wb = AERO_INV_2PI; }\n"
        "                else { ua = 0.0f; ub = -0.25f; wa = -AERO_INV_2PI; wb = -(log(lj) - 1.0f) * AERO_INV_2PI; }\n"
        "                Ai[j] += ua * tj_ti + wa * nj_ti;\n"
        "                Ai[j+1u] += ub * tj_ti + wb * nj_ti;\n"
        "                continue;\n"
        "            }\n"
        "            float rx = pxi - sxy[j*2u], ry = pyi - sxy[j*2u+1u];\n"
        "            float xi = rx * ctj + ry * stj;\n"
        "            float eta = -rx * stj + ry * ctj;\n"
        "            float xim = xi - lj;\n"
        "            float r1sq = xi * xi + eta * eta;\n"
        "            float ua, ub, wa, wb;\n"
        "            if (r1sq > 9.0f * lj * lj) {\n"
        "                const float gp[3] = {0.112701665f, 0.5f, 0.887298335f};\n"
        "                const float gw[3] = {0.277777778f, 0.444444444f, 0.277777778f};\n"
        "                ua = 0.0f; ub = 0.0f; wa = 0.0f; wb = 0.0f;\n"
        "                for (uint q = 0u; q < 3u; q++) {\n"
        "                    float pq = gp[q], wq = gw[q], xq = xi - lj * pq;\n"
        "                    float ir2 = 1.0f / (xq * xq + eta * eta);\n"
        "                    float uq = eta * ir2, vq = -xq * ir2, om = 1.0f - pq;\n"
        "                    ua += wq * om * uq; ub += wq * pq * uq;\n"
        "                    wa += wq * om * vq; wb += wq * pq * vq;\n"
        "                }\n"
        "                float fac = lj * AERO_INV_2PI;\n"
        "                ua *= fac; ub *= fac; wa *= fac; wb *= fac;\n"
        "            } else {\n"
        "                float r2sq = xim * xim + eta * eta;\n"
        "                float ell = 0.5f * log(r2sq / r1sq);\n"
        "                float beta = atan2(eta * lj, xi * xim + eta * eta);\n"
        "                float inv2piL = AERO_INV_2PI / lj;\n"
        "                ub = (xi * beta + eta * ell) * inv2piL;\n"
        "                wb = (lj + xi * ell - eta * beta) * inv2piL;\n"
        "                ua = beta * AERO_INV_2PI - ub;\n"
        "                wa = ell * AERO_INV_2PI - wb;\n"
        "            }\n"
        "            Ai[j] += ua * tj_ti + wa * nj_ti;\n"
        "            Ai[j+1u] += ub * tj_ti + wb * nj_ti;\n"
        "        }\n"
        "        Ai[N + 1u] = 1.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Back-diagonal + Kutta + blocked NB=16 simdgroup_float8x8 LU factorization\n"
        "kernel void aero_p2d_factor(\n"
        "    device const float *geom [[buffer(0)]], device float *A_all [[buffer(1)]],\n"
        "    device float *LU_all [[buffer(2)]], device uint *piv_all [[buffer(3)]],\n"
        "    device AeroStat *st [[buffer(4)]], constant AeroP2dP &p [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = aero_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint N = p.N, M = N + 2u;\n"
        "    uint n_geom = p.shared_geom != 0u ? 1u : (p.b1 - p.b0);\n"
        "    if (tgid >= n_geom) return;\n"
        "    uint stride = 5u * N + 5u * (N + 1u) + 1u;\n"
        "    device const float *W = geom + (ulong)tgid * stride + 5u * N + 4u * (N + 1u);\n"
        "    device float *A = A_all + (ulong)tgid * M * M;\n"
        "    device float *LU = LU_all + (ulong)tgid * M * M;\n"
        "    device uint *piv = piv_all + (ulong)tgid * M;\n"
        "    for (uint k = tid; k <= N; k += 128u) {\n"
        "        float soff = 0.0f;\n"
        "        for (uint i = 0u; i <= N; i++) {\n"
        "            if (i != k) soff += W[i] * A[(ulong)i * M + k];\n"
        "        }\n"
        "        A[(ulong)k * M + k] = -soff / W[k];\n"
        "    }\n"
        "    for (uint k = tid; k < M; k += 128u) {\n"
        "        A[(ulong)(N + 1u) * M + k] = (k == 0u || k == N) ? 1.0f : 0.0f;\n"
        "        piv[k] = k;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < M * M; idx += 128u) LU[idx] = A[idx];\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    threadgroup float sA[32 * 16], sB[16 * 32], sC[32 * 32], s_max[4], s_piv16[16];\n"
        "    threadgroup uint s_idx[4];\n"
        "    aero_blocked_lu16(LU, piv, M, st, tid, sA, sB, sC, s_max, s_idx, s_piv16);\n"
        "}\n"
        "\n"
        "// Fused L2-resident persistent Panel2D kernel for unshared airfoils (TG=128, n_slots <= 60)\n"
        "kernel void aero_p2d_fused(\n"
        "    device const float *nodes_xy [[buffer(0)]], device const float *alpha_rad [[buffer(1)]],\n"
        "    device const float *mach [[buffer(2)]], device float *geom_all [[buffer(3)]],\n"
        "    device float *A_all [[buffer(4)]], device float *LU_all [[buffer(5)]],\n"
        "    device uint *piv_all [[buffer(6)]], device float *gamma_out [[buffer(7)]],\n"
        "    device float *vt_out [[buffer(8)]], device float *cp_out [[buffer(9)]],\n"
        "    device float *coeffs_out [[buffer(10)]], device float *batch_met [[buffer(11)]],\n"
        "    device AeroStat *st [[buffer(12)]], constant AeroP2dP &p [[buffer(13)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint nb = p.b1 - p.b0;\n"
        "    if (tgid >= p.n_slots) return;\n"
        "    uint N = p.N, M = N + 2u;\n"
        "    uint stride = 5u * N + 5u * (N + 1u) + 1u;\n"
        "    device float *g = geom_all + (ulong)tgid * stride;\n"
        "    device float *dx = g, *dy = dx + N, *L = dy + N, *ct = L + N, *st_a = ct + N;\n"
        "    device float *px = st_a + N, *py = px + (N + 1u), *tx = py + (N + 1u);\n"
        "    device float *ty = tx + (N + 1u), *W = ty + (N + 1u);\n"
        "    device float *A = A_all + (ulong)tgid * M * M;\n"
        "    device float *LU = LU_all + (ulong)tgid * M * M;\n"
        "    device uint *piv = piv_all + (ulong)tgid * M;\n"
        "    threadgroup float sxy[513 * 2], sL[512], sct[512], sst[512];\n"
        "    threadgroup float sA[32 * 16], sB[16 * 32], sC[32 * 32];\n"
        "    threadgroup float sRhs[516], sSol[516];\n"
        "    threadgroup float sRed[28], sPiv16[16];\n"
        "    threadgroup uint sFlg[4], tg_nf;\n"
        "    uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    for (uint loc = tgid; loc < nb; loc += p.n_slots) {\n"
        "        if (tid == 0u) tg_nf = aero_has_nonfinite(st) ? 1u : 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tg_nf != 0u) return;\n"
        "        uint b = p.b0 + loc;\n"
        "        device const float *xy = nodes_xy + (ulong)b * (N + 1u) * 2ul;\n"
        "        uint fl = 0u;\n"
        "        float al = alpha_rad[b], mc = p.has_mach != 0u ? mach[b] : 0.0f;\n"
        "        if (tid == 0u) {\n"
        "            if (!isfinite(al) || !isfinite(mc)) fl |= AERO_ST_NONFINITE;\n"
        "            else if (fabs(al) >= AERO_HALF_PI || mc < 0.0f || mc >= 0.7f) fl |= AERO_ST_RANGE;\n"
        "        }\n"
        "        for (uint k = tid; k < (N + 1u) * 2u; k += 128u) {\n"
        "            float v = xy[k]; sxy[k] = v; if (!isfinite(v)) fl |= AERO_ST_NONFINITE;\n"
        "        }\n"
        "        uint sf = simd_or(fl);\n"
        "        if (ln == 0u) sFlg[sg] = sf;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint all_fl = sFlg[0] | sFlg[1] | sFlg[2] | sFlg[3];\n"
        "        if ((all_fl & AERO_ST_NONFINITE) != 0u) { if (tid == 0u) aero_set_flag(st, all_fl); return; }\n"
        "        float lxmin = sxy[0], lxmax = sxy[0];\n"
        "        for (uint j = tid; j < N; j += 128u) {\n"
        "            float x0 = sxy[j*2u], y0 = sxy[j*2u+1u], x1 = sxy[(j+1u)*2u], y1 = sxy[(j+1u)*2u+1u];\n"
        "            if (x0 < lxmin) lxmin = x0; if (x1 < lxmin) lxmin = x1;\n"
        "            if (x0 > lxmax) lxmax = x0; if (x1 > lxmax) lxmax = x1;\n"
        "            float d_x = x1 - x0, d_y = y1 - y0, lj = hypot_safe(d_x, d_y);\n"
        "            if (!(lj > 0.0f) || !isfinite(lj)) { fl |= AERO_ST_RANGE; lj = 1.0f; }\n"
        "            dx[j] = d_x; dy[j] = d_y; L[j] = lj; sL[j] = lj;\n"
        "            float cj = d_x / lj, sj = d_y / lj;\n"
        "            ct[j] = cj; st_a[j] = sj; sct[j] = cj; sst[j] = sj;\n"
        "        }\n"
        "        float mn = simd_min(lxmin), mx = simd_max(lxmax);\n"
        "        if (ln == 0u) { sRed[sg] = mn; sRed[4u + sg] = mx; }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        float gmn = sRed[0], gmx = sRed[4];\n"
        "        for (uint q = 1u; q < 4u; q++) { if (sRed[q] < gmn) gmn = sRed[q]; if (sRed[4u+q] > gmx) gmx = sRed[4u+q]; }\n"
        "        float chord = gmx - gmn;\n"
        "        if (tid == 0u && (!(chord > 0.0f) || !isfinite(chord))) fl |= AERO_ST_RANGE;\n"
        "        for (uint i = tid; i <= N; i += 128u) {\n"
        "            float Tx, Ty;\n"
        "            if (i == 0u) { Tx = 0.5f * dx[0]; Ty = 0.5f * dy[0]; px[0] = sxy[0] + 0.25f * dx[0]; py[0] = sxy[1] + 0.25f * dy[0]; }\n"
        "            else if (i == N) { Tx = 0.5f * dx[N-1u]; Ty = 0.5f * dy[N-1u]; px[N] = sxy[N*2u] - 0.25f * dx[N-1u]; py[N] = sxy[N*2u+1u] - 0.25f * dy[N-1u]; }\n"
        "            else { Tx = 0.5f * (dx[i-1u] + dx[i]); Ty = 0.5f * (dy[i-1u] + dy[i]); px[i] = sxy[i*2u]; py[i] = sxy[i*2u+1u]; }\n"
        "            float wi = hypot_safe(Tx, Ty);\n"
        "            if (!(wi > 0.0f) || !isfinite(wi)) { fl |= AERO_ST_RANGE; wi = 1.0f; }\n"
        "            W[i] = wi; tx[i] = Tx / wi; ty[i] = Ty / wi;\n"
        "        }\n"
        "        sf = simd_or(fl);\n"
        "        if (ln == 0u) sFlg[sg] = sf;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        all_fl = sFlg[0] | sFlg[1] | sFlg[2] | sFlg[3];\n"
        "        if (all_fl != 0u) {\n"
        "            if (tid == 0u) aero_set_flag(st, all_fl);\n"
        "            if ((all_fl & AERO_ST_NONFINITE) != 0u) return;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            continue;\n"
        "        }\n"
        "        // Assemble A from SRAM sxy/sL/sct/sst into L2-hot A\n"
        "        for (uint i = tid; i <= N; i += 128u) {\n"
        "            device float *Ai = A + (ulong)i * M;\n"
        "            for (uint k = 0u; k <= N; k++) Ai[k] = 0.0f;\n"
        "            float pxi = px[i], pyi = py[i], txi = tx[i], tyi = ty[i];\n"
        "            for (uint j = 0u; j < N; j++) {\n"
        "                if (i == 0u && j == 0u) { Ai[0] += -0.375f; Ai[1] += -0.125f; continue; }\n"
        "                if (i == N && j == N - 1u) { Ai[N-1u] += -0.125f; Ai[N] += -0.375f; continue; }\n"
        "                float ctj = sct[j], stj = sst[j], lj = sL[j];\n"
        "                float tj_ti = ctj * txi + stj * tyi;\n"
        "                float nj_ti = (-stj) * txi + ctj * tyi;\n"
        "                if (i >= 1u && i < N && (j == i || j == i - 1u)) {\n"
        "                    float ua, ub, wa, wb;\n"
        "                    if (j == i) { ua = -0.25f; ub = 0.0f; wa = (log(lj) - 1.0f) * AERO_INV_2PI; wb = AERO_INV_2PI; }\n"
        "                    else { ua = 0.0f; ub = -0.25f; wa = -AERO_INV_2PI; wb = -(log(lj) - 1.0f) * AERO_INV_2PI; }\n"
        "                    Ai[j] += ua * tj_ti + wa * nj_ti; Ai[j+1u] += ub * tj_ti + wb * nj_ti; continue;\n"
        "                }\n"
        "                float rx = pxi - sxy[j*2u], ry = pyi - sxy[j*2u+1u];\n"
        "                float xi = rx * ctj + ry * stj, eta = -rx * stj + ry * ctj;\n"
        "                float xim = xi - lj, r1sq = xi * xi + eta * eta;\n"
        "                float ua, ub, wa, wb;\n"
        "                if (r1sq > 9.0f * lj * lj) {\n"
        "                    const float gp[3] = {0.112701665f, 0.5f, 0.887298335f};\n"
        "                    const float gw[3] = {0.277777778f, 0.444444444f, 0.277777778f};\n"
        "                    ua = 0.0f; ub = 0.0f; wa = 0.0f; wb = 0.0f;\n"
        "                    for (uint q = 0u; q < 3u; q++) {\n"
        "                        float pq = gp[q], wq = gw[q], xq = xi - lj * pq;\n"
        "                        float ir2 = 1.0f / (xq * xq + eta * eta);\n"
        "                        float uq = eta * ir2, vq = -xq * ir2, om = 1.0f - pq;\n"
        "                        ua += wq * om * uq; ub += wq * pq * uq; wa += wq * om * vq; wb += wq * pq * vq;\n"
        "                    }\n"
        "                    float fac = lj * AERO_INV_2PI;\n"
        "                    ua *= fac; ub *= fac; wa *= fac; wb *= fac;\n"
        "                } else {\n"
        "                    float r2sq = xim * xim + eta * eta;\n"
        "                    float ell = 0.5f * log(r2sq / r1sq);\n"
        "                    float beta = atan2(eta * lj, xi * xim + eta * eta);\n"
        "                    float inv2piL = AERO_INV_2PI / lj;\n"
        "                    ub = (xi * beta + eta * ell) * inv2piL;\n"
        "                    wb = (lj + xi * ell - eta * beta) * inv2piL;\n"
        "                    ua = beta * AERO_INV_2PI - ub; wa = ell * AERO_INV_2PI - wb;\n"
        "                }\n"
        "                Ai[j] += ua * tj_ti + wa * nj_ti; Ai[j+1u] += ub * tj_ti + wb * nj_ti;\n"
        "            }\n"
        "            Ai[N + 1u] = 1.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint k = tid; k <= N; k += 128u) {\n"
        "            float soff = 0.0f;\n"
        "            for (uint i = 0u; i <= N; i++) if (i != k) soff += W[i] * A[(ulong)i * M + k];\n"
        "            A[(ulong)k * M + k] = -soff / W[k];\n"
        "        }\n"
        "        for (uint k = tid; k < M; k += 128u) {\n"
        "            A[(ulong)(N + 1u) * M + k] = (k == 0u || k == N) ? 1.0f : 0.0f;\n"
        "            piv[k] = k;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < M * M; idx += 128u) LU[idx] = A[idx];\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (!aero_blocked_lu16(LU, piv, M, st, tid, sA, sB, sC, sRed, sFlg, sPiv16)) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            continue;\n"
        "        }\n"
        "        // Parallel forward/back-sub + residual + Cp/Cl/Cm\n"
        "        float ca = cos(al), sa = sin(al);\n"
        "        for (uint i = tid; i < M; i += 128u) sRhs[i] = i <= N ? -(ca * tx[i] + sa * ty[i]) : 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint i = tid; i < M; i += 128u) sSol[i] = sRhs[piv[i]];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            for (uint i = 1u; i < M; i++) {\n"
        "                float part = 0.0f;\n"
        "                device const float *ri = LU + (ulong)i * M;\n"
        "                for (uint j = ln; j < i; j += 32u) part += ri[j] * sSol[j];\n"
        "                float tot = simd_sum(part);\n"
        "                if (ln == 0u) sSol[i] -= tot;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint ii = M; ii > 0u; ii--) {\n"
        "                uint i = ii - 1u; float part = 0.0f;\n"
        "                device const float *ri = LU + (ulong)i * M;\n"
        "                for (uint j = i + 1u + ln; j < M; j += 32u) part += ri[j] * sSol[j];\n"
        "                float tot = simd_sum(part);\n"
        "                if (ln == 0u) sSol[i] = (sSol[i] - tot) / ri[i];\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint bad = 0u;\n"
        "        for (uint i = tid; i <= N; i += 128u) {\n"
        "            float v = sSol[i]; if (!isfinite(v)) bad = 1u;\n"
        "            gamma_out[(ulong)b * (N + 1u) + i] = v;\n"
        "        }\n"
        "        float rmax = 0.0f, bmax = 0.0f;\n"
        "        for (uint i = tid; i < M; i += 128u) {\n"
        "            float dot = 0.0f; device const float *Ai = A + (ulong)i * M;\n"
        "            for (uint j = 0u; j < M; j++) dot += Ai[j] * sSol[j];\n"
        "            float re = fabs(dot - sRhs[i]), ab = fabs(sRhs[i]);\n"
        "            if (re > rmax) rmax = re; if (ab > bmax) bmax = ab;\n"
        "        }\n"
        "        float gint = 0.0f, fx = 0.0f, fy = 0.0f, cm = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "        for (uint j = tid; j < N; j += 128u) {\n"
        "            float vt = 0.5f * (sSol[j] + sSol[j+1u]);\n"
        "            float cp0 = 1.0f - vt * vt, cp = compress_cp(cp0, mc, p.comp);\n"
        "            if (p.has_vt != 0u) vt_out[(ulong)b * N + j] = vt;\n"
        "            cp_out[(ulong)b * N + j] = cp;\n"
        "            if (!isfinite(cp)) bad = 1u;\n"
        "            ssq_add_f(sc, ss, cp);\n"
        "            float ac = fabs(cp); if (ac > pk) pk = ac;\n"
        "            gint += vt * sL[j];\n"
        "            float dfx = cp * dy[j], dfy = -cp * dx[j];\n"
        "            fx += dfx; fy += dfy;\n"
        "            float xm = 0.5f * (sxy[j*2u] + sxy[(j+1u)*2u]);\n"
        "            float ym = 0.5f * (sxy[j*2u+1u] + sxy[(j+1u)*2u+1u]);\n"
        "            cm += -(xm - p.x_ref) * dfy + (ym - p.y_ref) * dfx;\n"
        "        }\n"
        "        gint = simd_sum(gint); fx = simd_sum(fx); fy = simd_sum(fy); cm = simd_sum(cm);\n"
        "        rmax = simd_max(rmax); bmax = simd_max(bmax); pk = simd_max(pk); bad = simd_or(bad);\n"
        "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "            float osc = simd_shuffle_xor(sc, off), oss = simd_shuffle_xor(ss, off);\n"
        "            if (osc > 0.0f) {\n"
        "                if (sc == 0.0f) { sc = osc; ss = oss; }\n"
        "                else if (osc >= sc) { float r = sc/osc; ss = oss + ss*(r*r); sc = osc; }\n"
        "                else { float r = osc/sc; ss += oss*(r*r); }\n"
        "            }\n"
        "        }\n"
        "        if (ln == 0u) {\n"
        "            sRed[sg*7u+0u]=gint; sRed[sg*7u+1u]=fx; sRed[sg*7u+2u]=fy; sRed[sg*7u+3u]=cm;\n"
        "            sRed[sg*7u+4u]=rmax; sRed[sg*7u+5u]=bmax; sRed[sg*7u+6u]=pk;\n"
        "            sA[sg*2u+0u]=sc; sA[sg*2u+1u]=ss; sFlg[sg]=bad;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float G=0,FX=0,FY=0,CM=0,RM=0,BM=0,PK=0,SC=0,SS=0; uint BD=0;\n"
        "            for (uint q = 0u; q < 4u; q++) {\n"
        "                G+=sRed[q*7u+0u]; FX+=sRed[q*7u+1u]; FY+=sRed[q*7u+2u]; CM+=sRed[q*7u+3u];\n"
        "                if (sRed[q*7u+4u]>RM) RM=sRed[q*7u+4u]; if (sRed[q*7u+5u]>BM) BM=sRed[q*7u+5u];\n"
        "                if (sRed[q*7u+6u]>PK) PK=sRed[q*7u+6u]; BD |= sFlg[q];\n"
        "                float qsc=sA[q*2u+0u], qss=sA[q*2u+1u];\n"
        "                if (qsc > 0.0f) {\n"
        "                    if (SC == 0.0f) { SC = qsc; SS = qss; }\n"
        "                    else if (qsc >= SC) { float r = SC/qsc; SS = qss + SS*(r*r); SC = qsc; }\n"
        "                    else { float r = qsc/SC; SS += qss*(r*r); }\n"
        "                }\n"
        "            }\n"
        "            float cl_circ = (2.0f * G) / chord;\n"
        "            if (p.comp != 0u && mc > 0.0f) cl_circ /= sqrt(1.0f - mc * mc);\n"
        "            float cl_cp = (-FX * sa + FY * ca) / chord, cm_r = CM / (chord * chord);\n"
        "            float xs = sxy[0], ys = sxy[1];\n"
        "            for (uint j = 0u; j < N; j++) {\n"
        "                float g0 = sSol[j], g1 = sSol[j+1u];\n"
        "                if (g0 <= 0.0f && g1 >= 0.0f && (g1 - g0) > 1.0e-12f) {\n"
        "                    float fr = (-g0) / (g1 - g0);\n"
        "                    xs = sxy[j*2u] + fr * dx[j]; ys = sxy[j*2u+1u] + fr * dy[j]; break;\n"
        "                }\n"
        "            }\n"
        "            device float *co = coeffs_out + (ulong)b * 8u;\n"
        "            co[0]=cl_circ; co[1]=cl_cp; co[2]=cm_r; co[3]=xs; co[4]=ys;\n"
        "            co[5]=fabs(sSol[0] + sSol[N]); co[6]=(BM > 0.0f ? RM / BM : RM); co[7]=chord;\n"
        "            if (BD != 0u || !isfinite(cl_circ) || !isfinite(cl_cp) || !isfinite(cm_r)) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "            if (p.need_met != 0u) {\n"
        "                batch_met[loc*5u+0u]=cl_circ; batch_met[loc*5u+1u]=cm_r;\n"
        "                batch_met[loc*5u+2u]=SC; batch_met[loc*5u+3u]=SS; batch_met[loc*5u+4u]=PK;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void aero_p2d_solve_post(\n"
        "    device const float *nodes_xy [[buffer(0)]], device const float *alpha_rad [[buffer(1)]],\n"
        "    device const float *mach [[buffer(2)]], device const float *geom [[buffer(3)]],\n"
        "    device const float *A_all [[buffer(4)]], device const float *LU_all [[buffer(5)]],\n"
        "    device const uint *piv_all [[buffer(6)]], device float *gamma_out [[buffer(7)]],\n"
        "    device float *vt_out [[buffer(8)]], device float *cp_out [[buffer(9)]],\n"
        "    device float *coeffs_out [[buffer(10)]], device float *batch_met [[buffer(11)]],\n"
        "    device AeroStat *st [[buffer(12)]], constant AeroP2dP &p [[buffer(13)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(aero_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    uint nb = p.b1 - p.b0;\n"
        "    if (tgid >= nb) return;\n"
        "    uint b = p.b0 + tgid;\n"
        "    uint g_idx = p.shared_geom != 0u ? 0u : tgid;\n"
        "    uint N = p.N, M = N + 2u;\n"
        "    uint stride = 5u * N + 5u * (N + 1u) + 1u;\n"
        "    device const float *xy = nodes_xy + (p.shared_geom != 0u ? 0ul : (ulong)b * (N + 1u) * 2ul);\n"
        "    device const float *g = geom + (ulong)g_idx * stride;\n"
        "    device const float *dx = g, *dy = dx + N, *L = dy + N;\n"
        "    device const float *tx = g + 5u * N + 2u * (N + 1u), *ty = tx + (N + 1u);\n"
        "    float chord = g[5u * N + 5u * (N + 1u)];\n"
        "    device const float *A = A_all + (ulong)g_idx * M * M;\n"
        "    device const float *LU = LU_all + (ulong)g_idx * M * M;\n"
        "    device const uint *piv = piv_all + (ulong)g_idx * M;\n"
        "    float al = alpha_rad[b], mc = p.has_mach != 0u ? mach[b] : 0.0f;\n"
        "    float ca = cos(al), sa = sin(al);\n"
        "    threadgroup float s_rhs[516], s_sol[516];\n"
        "    for (uint i = tid; i < M; i += 32u) {\n"
        "        s_rhs[i] = i <= N ? -(ca * tx[i] + sa * ty[i]) : 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = tid; i < M; i += 32u) s_sol[i] = s_rhs[piv[i]];\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = 1u; i < M; i++) {\n"
        "        float part = 0.0f;\n"
        "        device const float *ri = LU + (ulong)i * M;\n"
        "        for (uint j = tid; j < i; j += 32u) part += ri[j] * s_sol[j];\n"
        "        float tot = simd_sum(part);\n"
        "        if (tid == 0u) s_sol[i] -= tot;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint ii = M; ii > 0u; ii--) {\n"
        "        uint i = ii - 1u;\n"
        "        float part = 0.0f;\n"
        "        device const float *ri = LU + (ulong)i * M;\n"
        "        for (uint j = i + 1u + tid; j < M; j += 32u) part += ri[j] * s_sol[j];\n"
        "        float tot = simd_sum(part);\n"
        "        if (tid == 0u) s_sol[i] = (s_sol[i] - tot) / ri[i];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tid; i <= N; i += 32u) {\n"
        "        float v = s_sol[i];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "        gamma_out[(ulong)b * (N + 1u) + i] = v;\n"
        "    }\n"
        "    // Residual\n"
        "    float rmax = 0.0f, bmax = 0.0f;\n"
        "    for (uint i = tid; i < M; i += 32u) {\n"
        "        float dot = 0.0f;\n"
        "        device const float *Ai = A + (ulong)i * M;\n"
        "        for (uint j = 0u; j < M; j++) dot += Ai[j] * s_sol[j];\n"
        "        float re = fabs(dot - s_rhs[i]), ab = fabs(s_rhs[i]);\n"
        "        if (re > rmax) rmax = re; if (ab > bmax) bmax = ab;\n"
        "    }\n"
        "    rmax = simd_max(rmax); bmax = simd_max(bmax);\n"
        "    // Cp, Cl_circ, Cl_cp, Cm_ref\n"
        "    float gint = 0.0f, fx = 0.0f, fy = 0.0f, cm = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint j = tid; j < N; j += 32u) {\n"
        "        float vt = 0.5f * (s_sol[j] + s_sol[j+1u]);\n"
        "        float cp0 = 1.0f - vt * vt;\n"
        "        float cp = compress_cp(cp0, mc, p.comp);\n"
        "        if (p.has_vt != 0u) vt_out[(ulong)b * N + j] = vt;\n"
        "        cp_out[(ulong)b * N + j] = cp;\n"
        "        if (!isfinite(cp)) bad = 1u;\n"
        "        ssq_add_f(sc, ss, cp);\n"
        "        float ac = fabs(cp); if (ac > pk) pk = ac;\n"
        "        gint += vt * L[j];\n"
        "        float dfx = cp * dy[j], dfy = -cp * dx[j];\n"
        "        fx += dfx; fy += dfy;\n"
        "        float xm = 0.5f * (xy[j*2u] + xy[(j+1u)*2u]);\n"
        "        float ym = 0.5f * (xy[j*2u+1u] + xy[(j+1u)*2u+1u]);\n"
        "        cm += -(xm - p.x_ref) * dfy + (ym - p.y_ref) * dfx;\n"
        "    }\n"
        "    gint = simd_sum(gint); fx = simd_sum(fx); fy = simd_sum(fy); cm = simd_sum(cm);\n"
        "    pk = simd_max(pk); bad = simd_or(bad);\n"
        "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_xor(sc, off), oss = simd_shuffle_xor(ss, off);\n"
        "        if (osc > 0.0f) {\n"
        "            if (sc == 0.0f) { sc = osc; ss = oss; }\n"
        "            else if (osc >= sc) { float r = sc/osc; ss = oss + ss*(r*r); sc = osc; }\n"
        "            else { float r = osc/sc; ss += oss*(r*r); }\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float cl_circ = (2.0f * gint) / chord;\n"
        "        if (p.comp != 0u && mc > 0.0f) cl_circ /= sqrt(1.0f - mc * mc);\n"
        "        float cl_cp = (-fx * sa + fy * ca) / chord;\n"
        "        float cm_r = cm / (chord * chord);\n"
        "        float xs = xy[0], ys = xy[1];\n"
        "        for (uint j = 0u; j < N; j++) {\n"
        "            float g0 = s_sol[j], g1 = s_sol[j+1u];\n"
        "            if (g0 <= 0.0f && g1 >= 0.0f && (g1 - g0) > 1.0e-12f) {\n"
        "                float fr = (-g0) / (g1 - g0);\n"
        "                xs = xy[j*2u] + fr * dx[j]; ys = xy[j*2u+1u] + fr * dy[j];\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "        device float *co = coeffs_out + (ulong)b * 8u;\n"
        "        co[0]=cl_circ; co[1]=cl_cp; co[2]=cm_r; co[3]=xs; co[4]=ys;\n"
        "        co[5]=fabs(s_sol[0] + s_sol[N]); co[6]=(bmax > 0.0f ? rmax / bmax : rmax); co[7]=chord;\n"
        "        if (bad != 0u || !isfinite(cl_circ) || !isfinite(cl_cp) || !isfinite(cm_r)) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "        if (p.need_met != 0u) {\n"
        "            batch_met[tgid*5u+0u]=cl_circ; batch_met[tgid*5u+1u]=cm_r;\n"
        "            batch_met[tgid*5u+2u]=sc; batch_met[tgid*5u+3u]=ss; batch_met[tgid*5u+4u]=pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- PILLAR 3: Integral Viscous Boundary Layer (32x32 Coalesced SRAM March) ----\n"
        "static inline float bl_thw_H(float l) {\n"
        "    return l >= 0.0f ? (2.591f - 3.75f*l + 5.24f*l*l) : (0.0731f/(0.14f + l) + 2.06885714f);\n"
        "}\n"
        "static inline float bl_thw_l(float l) {\n"
        "    return l >= 0.0f ? (0.2205f + 1.57f*l - 1.8f*l*l) : (0.2205f + 1.402f*l + (0.018f*l)/(0.107f + l));\n"
        "}\n"
        "static inline float bl_head_H1(float h) {\n"
        "    float hc = h < 1.12f ? 1.12f : h;\n"
        "    return hc <= 1.6f ? (3.3f + 0.8234f*pow(hc - 1.1f, -1.287f)) : (3.3f + 1.5501f*pow(hc - 0.6778f, -3.064f));\n"
        "}\n"
        "static inline float bl_head_H(float h1) {\n"
        "    float d = h1 - 3.3f; if (d < 0.05f) d = 0.05f;\n"
        "    return h1 >= 5.3085426f ? (1.1f + 0.8598916f*pow(d, -0.77700078f)) : (0.6778f + 1.1585850f*pow(d, -0.32637076f));\n"
        "}\n"
        "static inline float bl_head_F(float h1) {\n"
        "    float d = h1 - 3.0f; if (d < 0.05f) d = 0.05f;\n"
        "    return 0.0306f * pow(d, -0.6169f);\n"
        "}\n"
        "static inline float bl_lt_cf(float h, float rt) {\n"
        "    float r = rt < 10.0f ? 10.0f : rt;\n"
        "    return 0.246f * exp(-1.5611525f * h) * pow(r, -0.268f);\n"
        "}\n"
        "\n"
        "kernel void aero_bl_march(\n"
        "    device const float *s_arc [[buffer(0)]], device const float *ue [[buffer(1)]],\n"
        "    device const float *re_num [[buffer(2)]], device float *theta_out [[buffer(3)]],\n"
        "    device float *h_out [[buffer(4)]], device float *cf_out [[buffer(5)]],\n"
        "    device float *summary_out [[buffer(6)]], device float *batch_met [[buffer(7)]],\n"
        "    device AeroStat *st [[buffer(8)]], constant AeroBlP &p [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint b_base = p.b0 + tgid * 32u;\n"
        "    uint b_end = b_base + 32u < p.b1 ? b_base + 32u : p.b1;\n"
        "    uint n_act = b_end > b_base ? (b_end - b_base) : 0u;\n"
        "    uint S = p.S;\n"
        "    threadgroup float s_tile[32 * 33], u_tile[32 * 33];\n"
        "    threadgroup float th_tile[32 * 33], h_tile[32 * 33], cf_tile[32 * 33];\n"
        "\n"
        "    // Pass 1: Coalesced validation & u_max scan\n"
        "    uint fl = 0u;\n"
        "    float Re = tid < n_act ? re_num[b_base + tid] : 1.0f;\n"
        "    if (tid < n_act) {\n"
        "        if (!isfinite(Re)) fl |= AERO_ST_NONFINITE;\n"
        "        else if (!(Re > 0.0f)) fl |= AERO_ST_RANGE;\n"
        "    }\n"
        "    float u_max = 0.0f, prev_s = -1.0f;\n"
        "    float s_first = 0.0f, s_second = 1.0f, u_first = 0.0f, u_second = 1.0f;\n"
        "    for (uint k0 = 0u; k0 < S; k0 += 32u) {\n"
        "        uint kn = (S - k0) < 32u ? (S - k0) : 32u;\n"
        "        for (uint r = 0u; r < n_act; r++) {\n"
        "            if (tid < kn) {\n"
        "                ulong idx = (ulong)(b_base + r) * S + (k0 + tid);\n"
        "                s_tile[r * 33u + tid] = s_arc[idx];\n"
        "                u_tile[r * 33u + tid] = ue[idx];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < n_act) {\n"
        "            for (uint j = 0u; j < kn; j++) {\n"
        "                uint k = k0 + j;\n"
        "                float sv = s_tile[tid * 33u + j];\n"
        "                float uv = u_tile[tid * 33u + j];\n"
        "                if (!isfinite(sv) || !isfinite(uv)) fl |= AERO_ST_NONFINITE;\n"
        "                else {\n"
        "                    if (k == 0u) {\n"
        "                        if (sv < 0.0f || uv < 0.0f) fl |= AERO_ST_RANGE;\n"
        "                        s_first = sv; u_first = uv;\n"
        "                    } else {\n"
        "                        if (!(sv > prev_s) || !(uv > 0.0f)) fl |= AERO_ST_RANGE;\n"
        "                        if (k == 1u) { s_second = sv; u_second = uv; }\n"
        "                    }\n"
        "                    if (uv > u_max) u_max = uv;\n"
        "                }\n"
        "                prev_s = sv;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < n_act && (fl & AERO_ST_NONFINITE) == 0u && !(u_max > 0.0f)) fl |= AERO_ST_RANGE;\n"
        "    uint any_fl = simd_or(fl);\n"
        "    if (any_fl != 0u) {\n"
        "        if (tid == 0u) aero_set_flag(st, any_fl);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Pass 2: Coalesced 32x32 march with 48-bit TwoSum compensated Thwaites integral\n"
        "    float th = 0.0f, h = 0.0f, cf = 0.0f, y2 = 0.0f, integ_hi = 0.0f, integ_lo = 0.0f;\n"
        "    float prev_u = u_first, prev_cf = 0.0f, s_tr = prev_s, s_sep = prev_s, cf_int = 0.0f;\n"
        "    float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    uint turb = 0u, separated = 0u, lam_sep = 0u;\n"
        "    if (tid < n_act) {\n"
        "        float du0 = (u_second - u_first) / (s_second - s_first);\n"
        "        float th2;\n"
        "        if (u_first <= 1.0e-7f * u_max) {\n"
        "            float sl = du0 > 1.0e-6f ? du0 : 1.0e-6f;\n"
        "            th2 = 0.075f / (Re * sl);\n"
        "        } else {\n"
        "            float si = s_first > 1.0e-12f ? s_first : 1.0e-12f;\n"
        "            th2 = (0.44105f * si) / (Re * u_first);\n"
        "        }\n"
        "        if (th2 < 1.0e-24f) th2 = 1.0e-24f;\n"
        "        th = sqrt(th2);\n"
        "        float lam0 = Re * th2 * du0;\n"
        "        float lam0_c = lam0 < -0.09f ? -0.09f : (lam0 > 0.25f ? 0.25f : lam0);\n"
        "        h = bl_thw_H(lam0_c);\n"
        "        float rt0 = Re * u_first * th;\n"
        "        cf = u_first > 0.0f ? (2.0f * bl_thw_l(lam0_c)) / (rt0 > 1.0e-6f ? rt0 : 1.0e-6f) : 0.0f;\n"
        "        float u0h = u_first / u_max;\n"
        "        float u0h2 = u0h * u0h;\n"
        "        integ_hi = (th2 * Re * u_max * (u0h2 * u0h2 * u0h2)) / 0.44105f;\n"
        "        integ_lo = 0.0f;\n"
        "        prev_s = s_first; prev_u = u_first; prev_cf = cf;\n"
        "    }\n"
        "    for (uint k0 = 0u; k0 < S; k0 += 32u) {\n"
        "        uint kn = (S - k0) < 32u ? (S - k0) : 32u;\n"
        "        for (uint r = 0u; r < n_act; r++) {\n"
        "            if (tid < kn) {\n"
        "                ulong idx = (ulong)(b_base + r) * S + (k0 + tid);\n"
        "                s_tile[r * 33u + tid] = s_arc[idx];\n"
        "                u_tile[r * 33u + tid] = ue[idx];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < n_act) {\n"
        "            for (uint j = 0u; j < kn; j++) {\n"
        "                uint k = k0 + j;\n"
        "                float sk = s_tile[tid * 33u + j];\n"
        "                float ub = u_tile[tid * 33u + j];\n"
        "                if (k == 0u) {\n"
        "                    th_tile[tid * 33u + j] = th; h_tile[tid * 33u + j] = h; cf_tile[tid * 33u + j] = cf;\n"
        "                    ssq_add_f(sc, ss, th); if (th > pk) pk = th;\n"
        "                    if (!isfinite(th) || !isfinite(h) || !isfinite(cf)) fl |= AERO_ST_NONFINITE;\n"
        "                    continue;\n"
        "                }\n"
        "                float ds = sk - prev_s, ua = prev_u, du = (ub - ua) / ds;\n"
        "                if (turb == 0u) {\n"
        "                    float ha = ua / u_max, hb = ub / u_max;\n"
        "                    float ha2 = ha*ha, hb2 = hb*hb, ha3 = ha2*ha, hb3 = hb2*hb, ha4 = ha2*ha2, hb4 = hb2*hb2;\n"
        "                    float term = ds * (ha4*ha + ha4*hb + ha3*hb2 + ha2*hb3 + ha*hb4 + hb4*hb) / 6.0f;\n"
        "                    float isum = integ_hi + term;\n"
        "                    float iv = isum - integ_hi;\n"
        "                    float ierr = (integ_hi - (isum - iv)) + (term - iv);\n"
        "                    integ_hi = isum; integ_lo += ierr;\n"
        "                    float integ = integ_hi + integ_lo;\n"
        "                    float hb6 = hb3 * hb3; if (hb6 < 1.0e-30f) hb6 = 1.0e-30f;\n"
        "                    float th2 = (0.44105f * integ) / (Re * u_max * hb6);\n"
        "                    if (th2 < 1.0e-24f) th2 = 1.0e-24f;\n"
        "                    th = sqrt(th2);\n"
        "                    float lam = Re * th2 * du;\n"
        "                    if (lam <= -0.09f && separated == 0u) { separated = 1u; lam_sep = 1u; s_sep = sk; }\n"
        "                    float lam_c = lam < -0.09f ? -0.09f : (lam > 0.25f ? 0.25f : lam);\n"
        "                    h = bl_thw_H(lam_c);\n"
        "                    float re_th = Re * ub * th;\n"
        "                    cf = (2.0f * bl_thw_l(lam_c)) / (re_th > 1.0e-6f ? re_th : 1.0e-6f);\n"
        "                    float dst = sk - s_first;\n"
        "                    float re_s = Re * ub * (dst > 1.0e-12f ? dst : 1.0e-12f);\n"
        "                    float re_tr = 1.174f * (1.0f + 22400.0f / re_s) * pow(re_s, 0.46f);\n"
        "                    bool hit = (p.x_tr_forced > 0.0f) ? (sk >= p.x_tr_forced) : (re_th >= re_tr);\n"
        "                    if (hit) {\n"
        "                        turb = 1u; s_tr = sk;\n"
        "                        float ht = h - 1.1f; if (ht < 1.25f) ht = 1.25f; if (ht > 1.65f) ht = 1.65f;\n"
        "                        h = ht; y2 = ub * th * bl_head_H1(h); cf = bl_lt_cf(h, re_th);\n"
        "                    }\n"
        "                } else {\n"
        "                    float th0 = th, y20 = y2, um = 0.5f * (ua + ub);\n"
        "                    float tp = th0 > 1.0e-9f ? th0 : 1.0e-9f, uc = ua > 1.0e-9f ? ua : 1.0e-9f;\n"
        "                    float h1 = y20 / (uc * tp), hl = bl_head_H(h1), cfl = bl_lt_cf(hl, Re * uc * tp);\n"
        "                    float k1a = 0.5f * cfl - (hl + 2.0f) * (tp / uc) * du, k1b = uc * bl_head_F(h1);\n"
        "                    float t2 = th0 + 0.5f * ds * k1a; if (t2 < 1.0e-9f) t2 = 1.0e-9f;\n"
        "                    float umc = um > 1.0e-9f ? um : 1.0e-9f;\n"
        "                    h1 = (y20 + 0.5f * ds * k1b) / (umc * t2); hl = bl_head_H(h1); cfl = bl_lt_cf(hl, Re * umc * t2);\n"
        "                    float k2a = 0.5f * cfl - (hl + 2.0f) * (t2 / umc) * du, k2b = umc * bl_head_F(h1);\n"
        "                    float t3 = th0 + 0.5f * ds * k2a; if (t3 < 1.0e-9f) t3 = 1.0e-9f;\n"
        "                    h1 = (y20 + 0.5f * ds * k2b) / (umc * t3); hl = bl_head_H(h1); cfl = bl_lt_cf(hl, Re * umc * t3);\n"
        "                    float k3a = 0.5f * cfl - (hl + 2.0f) * (t3 / umc) * du, k3b = umc * bl_head_F(h1);\n"
        "                    float t4 = th0 + ds * k3a; if (t4 < 1.0e-9f) t4 = 1.0e-9f;\n"
        "                    float ubc = ub > 1.0e-9f ? ub : 1.0e-9f;\n"
        "                    h1 = (y20 + ds * k3b) / (ubc * t4); hl = bl_head_H(h1); cfl = bl_lt_cf(hl, Re * ubc * t4);\n"
        "                    float k4a = 0.5f * cfl - (hl + 2.0f) * (t4 / ubc) * du, k4b = ubc * bl_head_F(h1);\n"
        "                    th = th0 + (ds / 6.0f) * (k1a + 2.0f * k2a + 2.0f * k3a + k4a);\n"
        "                    if (th < 1.0e-9f) th = 1.0e-9f;\n"
        "                    y2 = y20 + (ds / 6.0f) * (k1b + 2.0f * k2b + 2.0f * k3b + k4b);\n"
        "                    float y2m = 3.05f * ubc * th; if (y2 < y2m) y2 = y2m;\n"
        "                    h = bl_head_H(y2 / (ubc * th)); cf = bl_lt_cf(h, Re * ubc * th);\n"
        "                    if (h >= p.h_sep_turb && separated == 0u) { separated = 1u; s_sep = sk; }\n"
        "                }\n"
        "                th_tile[tid * 33u + j] = th; h_tile[tid * 33u + j] = h; cf_tile[tid * 33u + j] = cf;\n"
        "                cf_int += 0.5f * (prev_cf + cf) * ds;\n"
        "                ssq_add_f(sc, ss, th); if (th > pk) pk = th;\n"
        "                if (!isfinite(th) || !isfinite(h) || !isfinite(cf)) fl |= AERO_ST_NONFINITE;\n"
        "                prev_s = sk; prev_u = ub; prev_cf = cf;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint r = 0u; r < n_act; r++) {\n"
        "            if (tid < kn) {\n"
        "                ulong idx = (ulong)(b_base + r) * S + (k0 + tid);\n"
        "                theta_out[idx] = th_tile[r * 33u + tid];\n"
        "                h_out[idx] = h_tile[r * 33u + tid];\n"
        "                cf_out[idx] = cf_tile[r * 33u + tid];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < n_act) {\n"
        "        uint b = b_base + tid;\n"
        "        float cd_sy = 2.0f * th * pow(prev_u, 0.5f * (h + 5.0f));\n"
        "        if (!isfinite(cd_sy)) fl |= AERO_ST_NONFINITE;\n"
        "        float reg = turb != 0u ? (separated != 0u ? 3.0f : 2.0f) : (lam_sep != 0u ? 1.0f : 0.0f);\n"
        "        device float *so = summary_out + (ulong)b * 8u;\n"
        "        so[0]=cd_sy; so[1]=s_tr; so[2]=s_sep; so[3]=cf_int;\n"
        "        so[4]=th; so[5]=h; so[6]=reg; so[7]=separated != 0u ? 1.0f : 0.0f;\n"
        "        if (p.need_met != 0u) {\n"
        "            uint loc = b - p.b0;\n"
        "            batch_met[loc*5u+0u]=cd_sy; batch_met[loc*5u+1u]=cf_int;\n"
        "            batch_met[loc*5u+2u]=sc; batch_met[loc*5u+3u]=ss; batch_met[loc*5u+4u]=pk;\n"
        "        }\n"
        "        if (turb != 0u) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        if (separated != 0u) atomic_fetch_add_explicit(&st->counts[2], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    if (fl != 0u) aero_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "// ---- PILLAR 4: Nonlinear Prandtl Lifting-Line Wing Aerodynamics ----\n"
        "static inline void ll_eval_polar_g(float ae, float a0, float al0, float sk, float cd0, float cd2,\n"
        "                                   device const float *pa, device const float *pcl, device const float *pcd,\n"
        "                                   uint np, thread float &cl_o, thread float &dcl_o, thread float &cd_o) {\n"
        "    if (np >= 2u) {\n"
        "        if (ae <= pa[0]) {\n"
        "            float sl = (pcl[1] - pcl[0]) / (pa[1] - pa[0]);\n"
        "            cl_o = pcl[0] + sl * (ae - pa[0]); dcl_o = sl; cd_o = pcd[0]; return;\n"
        "        }\n"
        "        if (ae >= pa[np - 1u]) {\n"
        "            float sl = (pcl[np - 1u] - pcl[np - 2u]) / (pa[np - 1u] - pa[np - 2u]);\n"
        "            cl_o = pcl[np - 1u] + sl * (ae - pa[np - 1u]); dcl_o = sl; cd_o = pcd[np - 1u]; return;\n"
        "        }\n"
        "        uint lo = 0u, hi = np - 1u;\n"
        "        while (hi - lo > 1u) { uint mid = (lo + hi) >> 1u; if (pa[mid] <= ae) lo = mid; else hi = mid; }\n"
        "        float da = pa[lo + 1u] - pa[lo];\n"
        "        float t = (ae - pa[lo]) / da, sl = (pcl[lo + 1u] - pcl[lo]) / da;\n"
        "        cl_o = pcl[lo] + t * (pcl[lo + 1u] - pcl[lo]); dcl_o = sl;\n"
        "        cd_o = pcd[lo] + t * (pcd[lo + 1u] - pcd[lo]);\n"
        "        return;\n"
        "    }\n"
        "    float da = ae - al0;\n"
        "    if (sk == 0.0f) { float cl = a0 * da; cl_o = cl; dcl_o = a0; cd_o = cd0 + cd2 * cl * cl; return; }\n"
        "    float inv_s2 = 1.0f / (0.22f * 0.22f);\n"
        "    float da2 = da * da, den = 1.0f + da2 * inv_s2;\n"
        "    float cl = a0 * da - sk * (da2 * da) / den;\n"
        "    float dcl = a0 - sk * ((3.0f * da2 * den - 2.0f * da2 * da2 * inv_s2) / (den * den));\n"
        "    cl_o = cl; dcl_o = dcl; cd_o = cd0 + cd2 * cl * cl;\n"
        "}\n"
        "\n"
        "kernel void aero_ll_init_s(\n"
        "    device const float *pa [[buffer(0)]], device const float *pcl [[buffer(1)]],\n"
        "    device const float *pcd [[buffer(2)]], device float *S_mat [[buffer(3)]],\n"
        "    device float *sin_th [[buffer(4)]], device AeroStat *st [[buffer(5)]],\n"
        "    constant AeroLlP &p [[buffer(6)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid == 0u && p.np >= 2u) {\n"
        "        uint fl = 0u;\n"
        "        for (uint i = 0u; i < p.np; i++) {\n"
        "            if (!isfinite(pa[i]) || !isfinite(pcl[i]) || !isfinite(pcd[i])) fl |= AERO_ST_NONFINITE;\n"
        "            else {\n"
        "                if (pcd[i] < 0.0f) fl |= AERO_ST_RANGE;\n"
        "                if (i > 0u && !(pa[i] > pa[i - 1u])) fl |= AERO_ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        if (fl != 0u) aero_set_flag(st, fl);\n"
        "    }\n"
        "    uint M = p.M;\n"
        "    for (uint k = tid; k < M; k += 128u) {\n"
        "        float th = (float(k + 1u) * AERO_PI) / float(M + 1u);\n"
        "        sin_th[k] = sin(th);\n"
        "        for (uint n = 0u; n < M; n++) S_mat[k * M + n] = sin(float(n + 1u) * th);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast SRAM Lifting-Line solver for M <= 64 (J[64x65] = 16.6 KB resident in TG SRAM)\n"
        "kernel void aero_ll_solve_m64(\n"
        "    device const float *chord [[buffer(0)]], device const float *twist [[buffer(1)]],\n"
        "    device const float *wing_cfg [[buffer(2)]], device const float *pa [[buffer(3)]],\n"
        "    device const float *pcl [[buffer(4)]], device const float *pcd [[buffer(5)]],\n"
        "    device const float *S_mat [[buffer(6)]], device const float *sin_th [[buffer(7)]],\n"
        "    device float *gamma_out [[buffer(8)]], device float *aeff_out [[buffer(9)]],\n"
        "    device float *cl_out [[buffer(10)]], device float *cdi_out [[buffer(11)]],\n"
        "    device float *wing_out [[buffer(12)]], device float *batch_met [[buffer(13)]],\n"
        "    device AeroStat *st [[buffer(14)]], constant AeroLlP &p [[buffer(15)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_err;\n"
        "    if (tid == 0u) tg_err = aero_has_nonfinite(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_err != 0u) return;\n"
        "    uint nb = p.b1 - p.b0;\n"
        "    if (tgid >= nb) return;\n"
        "    uint b = p.b0 + tgid, M = p.M;\n"
        "    threadgroup float sJ[64 * 65];\n"
        "    threadgroup float sAn[64], sTry[64], sF[64], sCh[64], sTw[64], sSt[64], sDcl[64];\n"
        "    threadgroup uint sPiv[64];\n"
        "    threadgroup float sRed[4];\n"
        "    threadgroup uint sFlg[4];\n"
        "    uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    device const float *cfg = wing_cfg + (ulong)b * 8u;\n"
        "    uint fl = 0u;\n"
        "    if (tid < 8u && !isfinite(cfg[tid])) fl |= AERO_ST_NONFINITE;\n"
        "    if (tid < M) {\n"
        "        float cv = chord[(ulong)b * M + tid], tv = twist[(ulong)b * M + tid];\n"
        "        if (!isfinite(cv) || !isfinite(tv)) fl |= AERO_ST_NONFINITE;\n"
        "        else if (!(cv > 0.0f)) fl |= AERO_ST_RANGE;\n"
        "        sCh[tid] = cv; sTw[tid] = tv; sSt[tid] = sin_th[tid];\n"
        "    }\n"
        "    float span = cfg[0], vinf = cfg[1], alpha = cfg[2], a0 = cfg[3];\n"
        "    float al0 = cfg[4], stall_k = cfg[5], cd0 = cfg[6], cd2 = cfg[7];\n"
        "    if (tid == 0u && (fl & AERO_ST_NONFINITE) == 0u) {\n"
        "        if (!(span > 0.0f) || !(vinf > 0.0f) || fabs(alpha) >= AERO_HALF_PI ||\n"
        "            !(a0 > 0.0f) || stall_k < 0.0f || cd0 < 0.0f || cd2 < 0.0f) fl |= AERO_ST_RANGE;\n"
        "    }\n"
        "    uint sfl = simd_or(fl);\n"
        "    if (ln == 0u) sFlg[sg] = sfl;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint all_fl = sFlg[0] | sFlg[1];\n"
        "    if (all_fl != 0u) { if (tid == 0u) aero_set_flag(st, all_fl); return; }\n"
        "    if (tid == 0u) tg_err = aero_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_err != 0u) return;\n"
        "\n"
        "    float sq_v = tid < M ? (sCh[tid] * sSt[tid]) : 0.0f;\n"
        "    float sq_sg = simd_sum(sq_v);\n"
        "    if (ln == 0u) sRed[sg] = sq_sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float s_ref = (AERO_PI * span / (2.0f * float(M + 1u))) * (sRed[0] + sRed[1]);\n"
        "    float ar = (span * span) / s_ref;\n"
        "    if (tid < M) sAn[tid] = (tid == 0u) ? ((a0 * (alpha - al0)) / (AERO_PI * ar + a0)) : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float max_res = 0.0f;\n"
        "    uint it_used = 0u;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        float af = 0.0f; uint bad = 0u;\n"
        "        if (tid < M) {\n"
        "            float sg_v = 0.0f, sai = 0.0f;\n"
        "            device const float *Sk = S_mat + tid * M;\n"
        "            for (uint n = 0u; n < M; n++) { float s_kn = Sk[n] * sAn[n]; sg_v += s_kn; sai += float(n + 1u) * s_kn; }\n"
        "            float cl_v, dcl_v, cd_v;\n"
        "            ll_eval_polar_g(alpha + sTw[tid] - sai / sSt[tid], a0, al0, stall_k, cd0, cd2, pa, pcl, pcd, p.np, cl_v, dcl_v, cd_v);\n"
        "            float fk = ((4.0f * span * sSt[tid]) / sCh[tid]) * sg_v - sSt[tid] * cl_v;\n"
        "            sF[tid] = fk; sDcl[tid] = dcl_v;\n"
        "            if (!isfinite(fk)) bad = 1u; else af = fabs(fk);\n"
        "        }\n"
        "        float rsg = simd_max(af); uint bsg = simd_or(bad);\n"
        "        if (ln == 0u) { sRed[sg] = rsg; sFlg[sg] = bsg; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if ((sFlg[0] | sFlg[1]) != 0u) { if (tid == 0u) aero_set_flag(st, AERO_ST_NONFINITE); return; }\n"
        "        max_res = sRed[0] > sRed[1] ? sRed[0] : sRed[1];\n"
        "        if (max_res <= p.tol) { it_used = it; break; }\n"
        "        if (tid < M) {\n"
        "            float mu = (4.0f * span * sSt[tid]) / sCh[tid], dk = sDcl[tid];\n"
        "            device const float *Sk = S_mat + tid * M;\n"
        "            for (uint n = 0u; n < M; n++) sJ[tid * 65u + n] = (mu + dk * float(n + 1u)) * Sk[n];\n"
        "            sF[tid] = -sF[tid]; sPiv[tid] = tid;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Parallel SRAM pivoted LU over M rows\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            float bv = (tid >= k && tid < M) ? fabs(sJ[tid * 65u + k]) : -1.0f;\n"
        "            uint bi = tid, fbad = (tid >= k && tid < M && !isfinite(bv)) ? 1u : 0u;\n"
        "            for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "                float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);\n"
        "                fbad |= simd_shuffle_xor(fbad, off);\n"
        "                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "            }\n"
        "            if (ln == 0u) { sRed[sg] = fbad != 0u ? NAN : bv; sFlg[sg] = bi; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                if (!isfinite(sRed[0]) || !isfinite(sRed[1])) { aero_set_flag(st, AERO_ST_NONFINITE); sRed[2] = -1.0f; }\n"
        "                else {\n"
        "                    uint fi = (sRed[1] > sRed[0] || (sRed[1] == sRed[0] && sFlg[1] < sFlg[0])) ? sFlg[1] : sFlg[0];\n"
        "                    float fm = sRed[1] > sRed[0] ? sRed[1] : sRed[0];\n"
        "                    if (fm <= 1.0e-30f) { aero_set_flag(st, AERO_ST_RANGE); sRed[2] = -1.0f; }\n"
        "                    else { sRed[2] = fm; sFlg[2] = fi; uint tp = sPiv[k]; sPiv[k] = sPiv[fi]; sPiv[fi] = tp; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (sRed[2] < 0.0f) return;\n"
        "            uint pr = sFlg[2];\n"
        "            if (pr != k && tid < M) {\n"
        "                float t = sJ[k * 65u + tid]; sJ[k * 65u + tid] = sJ[pr * 65u + tid]; sJ[pr * 65u + tid] = t;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float akk = sJ[k * 65u + k];\n"
        "            if (tid > k && tid < M) {\n"
        "                float lik = sJ[tid * 65u + k] / akk;\n"
        "                sJ[tid * 65u + k] = lik;\n"
        "                for (uint j = k + 1u; j < M; j++) sJ[tid * 65u + j] -= lik * sJ[k * 65u + j];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        // Parallel right-looking forward / back substitution in SRAM (64 steps vs 4096)\n"
        "        if (tid < M) sTry[tid] = sF[sPiv[tid]];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint j = 0u; j < M; j++) {\n"
        "            float xj = sTry[j];\n"
        "            if (tid > j && tid < M) sTry[tid] -= sJ[tid * 65u + j] * xj;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint jj = M; jj > 0u; jj--) {\n"
        "            uint j = jj - 1u;\n"
        "            if (tid == j) sTry[j] /= sJ[j * 65u + j];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float xj = sTry[j];\n"
        "            if (tid < j) sTry[tid] -= sJ[tid * 65u + j] * xj;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        // Backtracking line search (sTry holds dA, sF holds An_try)\n"
        "        float step = 1.0f; uint acc = 0u;\n"
        "        for (uint ls = 0u; ls < 5u; ls++) {\n"
        "            if (tid < M) sF[tid] = sAn[tid] + step * sTry[tid];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float taf = 0.0f; uint tbad = 0u;\n"
        "            if (tid < M) {\n"
        "                float sg_v = 0.0f, sai = 0.0f;\n"
        "                device const float *Sk = S_mat + tid * M;\n"
        "                for (uint n = 0u; n < M; n++) { float s_kn = Sk[n] * sF[n]; sg_v += s_kn; sai += float(n + 1u) * s_kn; }\n"
        "                float cl_t, dcl_t, cd_t;\n"
        "                ll_eval_polar_g(alpha + sTw[tid] - sai / sSt[tid], a0, al0, stall_k, cd0, cd2, pa, pcl, pcd, p.np, cl_t, dcl_t, cd_t);\n"
        "                float fk = ((4.0f * span * sSt[tid]) / sCh[tid]) * sg_v - sSt[tid] * cl_t;\n"
        "                if (!isfinite(fk)) tbad = 1u; else taf = fabs(fk);\n"
        "            }\n"
        "            float trsg = simd_max(taf); uint tbsg = simd_or(tbad);\n"
        "            if (ln == 0u) { sRed[sg] = trsg; sFlg[sg] = tbsg; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float tres = sRed[0] > sRed[1] ? sRed[0] : sRed[1];\n"
        "            if ((sFlg[0] | sFlg[1]) == 0u && (tres < max_res || ls == 4u)) {\n"
        "                if (tid < M) sAn[tid] = sF[tid];\n"
        "                max_res = tres; acc = 1u;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                break;\n"
        "            }\n"
        "            step *= 0.5f;\n"
        "        }\n"
        "        it_used = it + 1u;\n"
        "        if (acc == 0u || max_res <= p.tol) break;\n"
        "    }\n"
        "\n"
        "    float cdv_q = 0.0f, nA2 = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    uint obad = 0u;\n"
        "    if (tid < M) {\n"
        "        float sg_v = 0.0f, sai = 0.0f;\n"
        "        device const float *Sk = S_mat + tid * M;\n"
        "        for (uint n = 0u; n < M; n++) { float s_kn = Sk[n] * sAn[n]; sg_v += s_kn; sai += float(n + 1u) * s_kn; }\n"
        "        float aik = sai / sSt[tid], aek = alpha + sTw[tid] - aik;\n"
        "        float clk, dclk, cdk;\n"
        "        ll_eval_polar_g(aek, a0, al0, stall_k, cd0, cd2, pa, pcl, pcd, p.np, clk, dclk, cdk);\n"
        "        float gk = 2.0f * span * vinf * sg_v;\n"
        "        if (!isfinite(gk)) obad = 1u;\n"
        "        gamma_out[(ulong)b * M + tid] = gk;\n"
        "        if (p.has_aeff != 0u) aeff_out[(ulong)b * M + tid] = aek;\n"
        "        if (p.has_cl != 0u) cl_out[(ulong)b * M + tid] = clk;\n"
        "        if (p.has_cdi != 0u) cdi_out[(ulong)b * M + tid] = clk * aik;\n"
        "        cdv_q = cdk * sCh[tid] * sSt[tid];\n"
        "        nA2 = float(tid + 1u) * sAn[tid] * sAn[tid];\n"
        "        ssq_add_f(sc, ss, gk); pk = fabs(gk);\n"
        "    }\n"
        "    float cdv_sg = simd_sum(cdv_q), na2_sg = simd_sum(nA2), pk_sg = simd_max(pk);\n"
        "    uint ob_sg = simd_or(obad);\n"
        "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_xor(sc, off), oss = simd_shuffle_xor(ss, off);\n"
        "        if (osc > 0.0f) {\n"
        "            if (sc == 0.0f) { sc = osc; ss = oss; }\n"
        "            else if (osc >= sc) { float r = sc/osc; ss = oss + ss*(r*r); sc = osc; }\n"
        "            else { float r = osc/sc; ss += oss*(r*r); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sMet[10];\n"
        "    if (ln == 0u) {\n"
        "        sMet[sg*5u+0u]=cdv_sg; sMet[sg*5u+1u]=na2_sg; sMet[sg*5u+2u]=sc; sMet[sg*5u+3u]=ss; sMet[sg*5u+4u]=pk_sg;\n"
        "        sFlg[sg] = ob_sg;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float cdv_tot = sMet[0] + sMet[5], sum_nA2 = sMet[1] + sMet[6];\n"
        "        float CL = AERO_PI * ar * sAn[0], CDi = AERO_PI * ar * sum_nA2;\n"
        "        float CDv = (AERO_PI * span / (2.0f * float(M + 1u) * s_ref)) * cdv_tot;\n"
        "        float e_osw = sum_nA2 > 1.0e-18f ? (sAn[0] * sAn[0]) / sum_nA2 : 0.0f;\n"
        "        device float *wo = wing_out + (ulong)b * 8u;\n"
        "        wo[0]=CL; wo[1]=CDi; wo[2]=CDv; wo[3]=e_osw; wo[4]=ar; wo[5]=s_ref; wo[6]=max_res; wo[7]=float(it_used);\n"
        "        if ((sFlg[0] | sFlg[1]) != 0u || !isfinite(CL) || !isfinite(CDi) || !isfinite(CDv)) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_used, memory_order_relaxed);\n"
        "        if (max_res <= p.tol) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        if (p.need_met != 0u) {\n"
        "            float SC = sMet[2], SS = sMet[3], osc = sMet[7], oss = sMet[8];\n"
        "            if (osc > 0.0f) {\n"
        "                if (SC == 0.0f) { SC = osc; SS = oss; }\n"
        "                else if (osc >= SC) { float r = SC/osc; SS = oss + SS*(r*r); SC = osc; }\n"
        "                else { float r = osc/SC; SS += oss*(r*r); }\n"
        "            }\n"
        "            float PK = sMet[4] > sMet[9] ? sMet[4] : sMet[9];\n"
        "            batch_met[tgid*5u+0u]=CL; batch_met[tgid*5u+1u]=CDi;\n"
        "            batch_met[tgid*5u+2u]=SC; batch_met[tgid*5u+3u]=SS; batch_met[tgid*5u+4u]=PK;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Persistent L2-resident blocked NB=16 simdgroup_float8x8 Lifting-Line solver (M in [65, 256])\n"
        "kernel void aero_ll_solve_m256(\n"
        "    device const float *chord [[buffer(0)]], device const float *twist [[buffer(1)]],\n"
        "    device const float *wing_cfg [[buffer(2)]], device const float *pa [[buffer(3)]],\n"
        "    device const float *pcl [[buffer(4)]], device const float *pcd [[buffer(5)]],\n"
        "    device const float *S_mat [[buffer(6)]], device const float *sin_th [[buffer(7)]],\n"
        "    device float *J_all [[buffer(8)]], device float *gamma_out [[buffer(9)]],\n"
        "    device float *aeff_out [[buffer(10)]], device float *cl_out [[buffer(11)]],\n"
        "    device float *cdi_out [[buffer(12)]], device float *wing_out [[buffer(13)]],\n"
        "    device float *batch_met [[buffer(14)]], device AeroStat *st [[buffer(15)]],\n"
        "    constant AeroLlP &p [[buffer(16)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint nb = p.b1 - p.b0, M = p.M;\n"
        "    if (tgid >= p.n_slots) return;\n"
        "    device float *J = J_all + (ulong)tgid * M * M;\n"
        "    threadgroup float sAn[256], sTry[256], sF[256], sCh[256], sTw[256], sSt[256], sDcl[256];\n"
        "    threadgroup float sA[32 * 16], sB[16 * 32], sC[32 * 32], sPiv16[16];\n"
        "    threadgroup uint sPiv[256];\n"
        "    threadgroup float sRed[8], sMet[20];\n"
        "    threadgroup uint sFlg[8], tg_err;\n"
        "    uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    uint sr = (sg >> 1u) * 16u, sc_m = (sg & 1u) * 16u;\n"
        "    for (uint k = tid; k < M; k += 128u) sSt[k] = sin_th[k];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint loc = tgid; loc < nb; loc += p.n_slots) {\n"
        "        if (tid == 0u) tg_err = aero_has_nonfinite(st) ? 1u : 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tg_err != 0u) return;\n"
        "        uint b = p.b0 + loc;\n"
        "        device const float *cfg = wing_cfg + (ulong)b * 8u;\n"
        "        uint fl = 0u;\n"
        "        if (tid < 8u && !isfinite(cfg[tid])) fl |= AERO_ST_NONFINITE;\n"
        "        for (uint k = tid; k < M; k += 128u) {\n"
        "            float cv = chord[(ulong)b * M + k], tv = twist[(ulong)b * M + k];\n"
        "            if (!isfinite(cv) || !isfinite(tv)) fl |= AERO_ST_NONFINITE;\n"
        "            else if (!(cv > 0.0f)) fl |= AERO_ST_RANGE;\n"
        "            sCh[k] = cv; sTw[k] = tv;\n"
        "        }\n"
        "        float span = cfg[0], vinf = cfg[1], alpha = cfg[2], a0 = cfg[3];\n"
        "        float al0 = cfg[4], stall_k = cfg[5], cd0 = cfg[6], cd2 = cfg[7];\n"
        "        if (tid == 0u && (fl & AERO_ST_NONFINITE) == 0u) {\n"
        "            if (!(span > 0.0f) || !(vinf > 0.0f) || fabs(alpha) >= AERO_HALF_PI ||\n"
        "                !(a0 > 0.0f) || stall_k < 0.0f || cd0 < 0.0f || cd2 < 0.0f) fl |= AERO_ST_RANGE;\n"
        "        }\n"
        "        uint sfl = simd_or(fl);\n"
        "        if (ln == 0u) sFlg[sg] = sfl;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint all_fl = sFlg[0] | sFlg[1] | sFlg[2] | sFlg[3];\n"
        "        if (all_fl != 0u) {\n"
        "            if (tid == 0u) aero_set_flag(st, all_fl);\n"
        "            if ((all_fl & AERO_ST_NONFINITE) != 0u) return;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            continue;\n"
        "        }\n"
        "        if (tid == 0u) tg_err = aero_has_err(st) ? 1u : 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tg_err != 0u) continue;\n"
        "\n"
        "        float sq_v = 0.0f;\n"
        "        for (uint k = tid; k < M; k += 128u) sq_v += sCh[k] * sSt[k];\n"
        "        float sq_sg = simd_sum(sq_v);\n"
        "        if (ln == 0u) sRed[sg] = sq_sg;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float s_ref = (AERO_PI * span / (2.0f * float(M + 1u))) * (sRed[0] + sRed[1] + sRed[2] + sRed[3]);\n"
        "        float ar = (span * span) / s_ref;\n"
        "        for (uint k = tid; k < M; k += 128u) sAn[k] = (k == 0u) ? ((a0 * (alpha - al0)) / (AERO_PI * ar + a0)) : 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        float max_res = 0.0f;\n"
        "        uint it_used = 0u, lu_fail = 0u;\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            float af = 0.0f; uint bad = 0u;\n"
        "            for (uint k = tid; k < M; k += 128u) {\n"
        "                float sg_v = 0.0f, sai = 0.0f;\n"
        "                device const float *Sk = S_mat + k * M;\n"
        "                for (uint n = 0u; n < M; n++) { float s_kn = Sk[n] * sAn[n]; sg_v += s_kn; sai += float(n + 1u) * s_kn; }\n"
        "                float cl_v, dcl_v, cd_v;\n"
        "                ll_eval_polar_g(alpha + sTw[k] - sai / sSt[k], a0, al0, stall_k, cd0, cd2, pa, pcl, pcd, p.np, cl_v, dcl_v, cd_v);\n"
        "                float fk = ((4.0f * span * sSt[k]) / sCh[k]) * sg_v - sSt[k] * cl_v;\n"
        "                sF[k] = fk; sDcl[k] = dcl_v;\n"
        "                if (!isfinite(fk)) bad = 1u; else if (fabs(fk) > af) af = fabs(fk);\n"
        "            }\n"
        "            float rsg = simd_max(af); uint bsg = simd_or(bad);\n"
        "            if (ln == 0u) { sRed[sg] = rsg; sFlg[sg] = bsg; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if ((sFlg[0] | sFlg[1] | sFlg[2] | sFlg[3]) != 0u) { if (tid == 0u) aero_set_flag(st, AERO_ST_NONFINITE); return; }\n"
        "            max_res = sRed[0];\n"
        "            for (uint q = 1u; q < 4u; q++) if (sRed[q] > max_res) max_res = sRed[q];\n"
        "            if (max_res <= p.tol) { it_used = it; break; }\n"
        "            for (uint k = tid; k < M; k += 128u) {\n"
        "                float mu = (4.0f * span * sSt[k]) / sCh[k], dk = sDcl[k];\n"
        "                device const float *Sk = S_mat + k * M;\n"
        "                device float *Jk = J + k * M;\n"
        "                for (uint n = 0u; n < M; n++) Jk[n] = (mu + dk * float(n + 1u)) * Sk[n];\n"
        "                sF[k] = -sF[k]; sPiv[k] = k;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            // Blocked NB=16 simdgroup_float8x8 pivoted LU on L2-hot slot J[M x M]\n"
        "            for (uint k0 = 0u; k0 < M; k0 += 16u) {\n"
        "                uint kb = (M - k0) < 16u ? (M - k0) : 16u;\n"
        "                uint k1 = k0 + kb;\n"
        "                for (uint jj = 0u; jj < kb; jj++) {\n"
        "                    uint col = k0 + jj;\n"
        "                    float bv = -1.0f; uint bi = col, fbad = 0u;\n"
        "                    for (uint i = col + tid; i < M; i += 128u) {\n"
        "                        float v = fabs(J[i * M + col]);\n"
        "                        if (!isfinite(v)) fbad = 1u;\n"
        "                        else if (v > bv) { bv = v; bi = i; }\n"
        "                    }\n"
        "                    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "                        float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);\n"
        "                        fbad |= simd_shuffle_xor(fbad, off);\n"
        "                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "                    }\n"
        "                    if (ln == 0u) { sRed[sg] = fbad != 0u ? NAN : bv; sFlg[sg] = bi; }\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    if (tid == 0u) {\n"
        "                        float fm = -1.0f; uint fi = col, fb = 0u;\n"
        "                        for (uint q = 0u; q < 4u; q++) {\n"
        "                            if (!isfinite(sRed[q])) fb = 1u;\n"
        "                            else if (sRed[q] > fm || (sRed[q] == fm && sFlg[q] < fi)) { fm = sRed[q]; fi = sFlg[q]; }\n"
        "                        }\n"
        "                        if (fb != 0u) { aero_set_flag(st, AERO_ST_NONFINITE); sRed[4] = -1.0f; }\n"
        "                        else if (fm <= 1.0e-30f) { aero_set_flag(st, AERO_ST_RANGE); sRed[4] = -1.0f; }\n"
        "                        else { sRed[4] = fm; sFlg[4] = fi; uint tp = sPiv[col]; sPiv[col] = sPiv[fi]; sPiv[fi] = tp; }\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    if (sRed[4] < 0.0f) { lu_fail = 1u; break; }\n"
        "                    uint pr = sFlg[4];\n"
        "                    if (pr != col) {\n"
        "                        for (uint j = tid; j < M; j += 128u) {\n"
        "                            float t = J[col * M + j]; J[col * M + j] = J[pr * M + j]; J[pr * M + j] = t;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                    if (tid < kb) sPiv16[tid] = J[col * M + (k0 + tid)];\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    float akk = sPiv16[jj];\n"
        "                    for (uint i = col + 1u + tid; i < M; i += 128u) {\n"
        "                        device float *Ji = J + i * M;\n"
        "                        float lik = Ji[col] / akk;\n"
        "                        Ji[col] = lik;\n"
        "                        for (uint c = jj + 1u; c < kb; c++) Ji[k0 + c] -= lik * sPiv16[c];\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (lu_fail != 0u) break;\n"
        "                if (k1 >= M) break;\n"
        "                for (uint idx = tid; idx < kb * kb; idx += 128u) {\n"
        "                    uint r = idx / kb, c = idx % kb;\n"
        "                    sA[r * 16u + c] = J[(k0 + r) * M + (k0 + c)];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint j = k1 + tid; j < M; j += 128u) {\n"
        "                    float ucol[16];\n"
        "                    for (uint r = 0u; r < kb; r++) ucol[r] = J[(k0 + r) * M + j];\n"
        "                    for (uint r = 1u; r < kb; r++) {\n"
        "                        float sum = ucol[r];\n"
        "                        for (uint c = 0u; c < r; c++) sum -= sA[r * 16u + c] * ucol[c];\n"
        "                        ucol[r] = sum;\n"
        "                    }\n"
        "                    for (uint r = 0u; r < kb; r++) J[(k0 + r) * M + j] = ucol[r];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                for (uint r0 = k1; r0 < M; r0 += 32u) {\n"
        "                    for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "                        uint r = idx >> 4u, c = idx & 15u;\n"
        "                        sA[r * 16u + c] = (r0 + r < M) ? J[(r0 + r) * M + (k0 + c)] : 0.0f;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint c0 = k1; c0 < M; c0 += 32u) {\n"
        "                        for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "                            uint r = idx >> 5u, c = idx & 31u;\n"
        "                            sB[r * 32u + c] = (c0 + c < M) ? J[(k0 + r) * M + (c0 + c)] : 0.0f;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "                        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                            simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                            simdgroup_load(a0, sA + sr * 16u + kk, 16u);\n"
        "                            simdgroup_load(a1, sA + (sr + 8u) * 16u + kk, 16u);\n"
        "                            simdgroup_load(b0, sB + kk * 32u + sc_m, 32u);\n"
        "                            simdgroup_load(b1, sB + kk * 32u + (sc_m + 8u), 32u);\n"
        "                            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
        "                            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
        "                            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
        "                            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
        "                        }\n"
        "                        simdgroup_store(acc00, sC + sr * 32u + sc_m, 32u);\n"
        "                        simdgroup_store(acc01, sC + sr * 32u + (sc_m + 8u), 32u);\n"
        "                        simdgroup_store(acc10, sC + (sr + 8u) * 32u + sc_m, 32u);\n"
        "                        simdgroup_store(acc11, sC + (sr + 8u) * 32u + (sc_m + 8u), 32u);\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "                            uint r = idx >> 5u, c = idx & 31u;\n"
        "                            if (r0 + r < M && c0 + c < M) J[(r0 + r) * M + (c0 + c)] -= sC[r * 32u + c];\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (lu_fail != 0u) break;\n"
        "            // Parallel coalesced simd_sum forward / back substitution\n"
        "            for (uint k = tid; k < M; k += 128u) sTry[k] = sF[sPiv[k]];\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (sg == 0u) {\n"
        "                for (uint i = 1u; i < M; i++) {\n"
        "                    float part = 0.0f;\n"
        "                    device const float *Ji = J + i * M;\n"
        "                    for (uint j = ln; j < i; j += 32u) part += Ji[j] * sTry[j];\n"
        "                    float tot = simd_sum(part);\n"
        "                    if (ln == 0u) sTry[i] -= tot;\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                for (uint ii = M; ii > 0u; ii--) {\n"
        "                    uint i = ii - 1u; float part = 0.0f;\n"
        "                    device const float *Ji = J + i * M;\n"
        "                    for (uint j = i + 1u + ln; j < M; j += 32u) part += Ji[j] * sTry[j];\n"
        "                    float tot = simd_sum(part);\n"
        "                    if (ln == 0u) sTry[i] = (sTry[i] - tot) / Ji[i];\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float step = 1.0f; uint acc = 0u;\n"
        "            for (uint ls = 0u; ls < 5u; ls++) {\n"
        "                for (uint k = tid; k < M; k += 128u) sF[k] = sAn[k] + step * sTry[k];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float taf = 0.0f; uint tbad = 0u;\n"
        "                for (uint k = tid; k < M; k += 128u) {\n"
        "                    float sg_v = 0.0f, sai = 0.0f;\n"
        "                    device const float *Sk = S_mat + k * M;\n"
        "                    for (uint n = 0u; n < M; n++) { float s_kn = Sk[n] * sF[n]; sg_v += s_kn; sai += float(n + 1u) * s_kn; }\n"
        "                    float cl_t, dcl_t, cd_t;\n"
        "                    ll_eval_polar_g(alpha + sTw[k] - sai / sSt[k], a0, al0, stall_k, cd0, cd2, pa, pcl, pcd, p.np, cl_t, dcl_t, cd_t);\n"
        "                    float fk = ((4.0f * span * sSt[k]) / sCh[k]) * sg_v - sSt[k] * cl_t;\n"
        "                    if (!isfinite(fk)) tbad = 1u; else if (fabs(fk) > taf) taf = fabs(fk);\n"
        "                }\n"
        "                float trsg = simd_max(taf); uint tbsg = simd_or(tbad);\n"
        "                if (ln == 0u) { sRed[sg] = trsg; sFlg[sg] = tbsg; }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float tres = sRed[0];\n"
        "                for (uint q = 1u; q < 4u; q++) if (sRed[q] > tres) tres = sRed[q];\n"
        "                if ((sFlg[0] | sFlg[1] | sFlg[2] | sFlg[3]) == 0u && (tres < max_res || ls == 4u)) {\n"
        "                    for (uint k = tid; k < M; k += 128u) sAn[k] = sF[k];\n"
        "                    max_res = tres; acc = 1u;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    break;\n"
        "                }\n"
        "                step *= 0.5f;\n"
        "            }\n"
        "            it_used = it + 1u;\n"
        "            if (acc == 0u || max_res <= p.tol) break;\n"
        "        }\n"
        "        if (lu_fail != 0u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            continue;\n"
        "        }\n"
        "        float cdv_q = 0.0f, nA2 = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "        uint obad = 0u;\n"
        "        for (uint k = tid; k < M; k += 128u) {\n"
        "            float sg_v = 0.0f, sai = 0.0f;\n"
        "            device const float *Sk = S_mat + k * M;\n"
        "            for (uint n = 0u; n < M; n++) { float s_kn = Sk[n] * sAn[n]; sg_v += s_kn; sai += float(n + 1u) * s_kn; }\n"
        "            float aik = sai / sSt[k], aek = alpha + sTw[k] - aik;\n"
        "            float clk, dclk, cdk;\n"
        "            ll_eval_polar_g(aek, a0, al0, stall_k, cd0, cd2, pa, pcl, pcd, p.np, clk, dclk, cdk);\n"
        "            float gk = 2.0f * span * vinf * sg_v;\n"
        "            if (!isfinite(gk)) obad = 1u;\n"
        "            gamma_out[(ulong)b * M + k] = gk;\n"
        "            if (p.has_aeff != 0u) aeff_out[(ulong)b * M + k] = aek;\n"
        "            if (p.has_cl != 0u) cl_out[(ulong)b * M + k] = clk;\n"
        "            if (p.has_cdi != 0u) cdi_out[(ulong)b * M + k] = clk * aik;\n"
        "            cdv_q += cdk * sCh[k] * sSt[k];\n"
        "            nA2 += float(k + 1u) * sAn[k] * sAn[k];\n"
        "            ssq_add_f(sc, ss, gk); float ag = fabs(gk); if (ag > pk) pk = ag;\n"
        "        }\n"
        "        float cdv_sg = simd_sum(cdv_q), na2_sg = simd_sum(nA2), pk_sg = simd_max(pk);\n"
        "        uint ob_sg = simd_or(obad);\n"
        "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "            float osc = simd_shuffle_xor(sc, off), oss = simd_shuffle_xor(ss, off);\n"
        "            if (osc > 0.0f) {\n"
        "                if (sc == 0.0f) { sc = osc; ss = oss; }\n"
        "                else if (osc >= sc) { float r = sc/osc; ss = oss + ss*(r*r); sc = osc; }\n"
        "                else { float r = osc/sc; ss += oss*(r*r); }\n"
        "            }\n"
        "        }\n"
        "        if (ln == 0u) {\n"
        "            sMet[sg*5u+0u]=cdv_sg; sMet[sg*5u+1u]=na2_sg; sMet[sg*5u+2u]=sc; sMet[sg*5u+3u]=ss; sMet[sg*5u+4u]=pk_sg;\n"
        "            sFlg[sg] = ob_sg;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float cdv_tot = 0.0f, sum_nA2 = 0.0f, SC = 0.0f, SS = 0.0f, PK = 0.0f;\n"
        "            uint BD = 0u;\n"
        "            for (uint q = 0u; q < 4u; q++) {\n"
        "                cdv_tot += sMet[q*5u+0u]; sum_nA2 += sMet[q*5u+1u];\n"
        "                BD |= sFlg[q];\n"
        "                float qsc = sMet[q*5u+2u], qss = sMet[q*5u+3u];\n"
        "                if (qsc > 0.0f) {\n"
        "                    if (SC == 0.0f) { SC = qsc; SS = qss; }\n"
        "                    else if (qsc >= SC) { float r = SC/qsc; SS = qss + SS*(r*r); SC = qsc; }\n"
        "                    else { float r = qsc/SC; SS += qss*(r*r); }\n"
        "                }\n"
        "                if (sMet[q*5u+4u] > PK) PK = sMet[q*5u+4u];\n"
        "            }\n"
        "            float CL = AERO_PI * ar * sAn[0], CDi = AERO_PI * ar * sum_nA2;\n"
        "            float CDv = (AERO_PI * span / (2.0f * float(M + 1u) * s_ref)) * cdv_tot;\n"
        "            float e_osw = sum_nA2 > 1.0e-18f ? (sAn[0] * sAn[0]) / sum_nA2 : 0.0f;\n"
        "            device float *wo = wing_out + (ulong)b * 8u;\n"
        "            wo[0]=CL; wo[1]=CDi; wo[2]=CDv; wo[3]=e_osw; wo[4]=ar; wo[5]=s_ref; wo[6]=max_res; wo[7]=float(it_used);\n"
        "            if (BD != 0u || !isfinite(CL) || !isfinite(CDi) || !isfinite(CDv)) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "            atomic_fetch_max_explicit(&st->max_iters, it_used, memory_order_relaxed);\n"
        "            if (max_res <= p.tol) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "            if (p.need_met != 0u) {\n"
        "                batch_met[loc*5u+0u]=CL; batch_met[loc*5u+1u]=CDi;\n"
        "                batch_met[loc*5u+2u]=SC; batch_met[loc*5u+3u]=SS; batch_met[loc*5u+4u]=PK;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n";
}

static NSString *aero_metal_source_part3(void)
{
    return
        @"// ---- PILLAR 5: Rotor, Propeller & Wind-Turbine BEMT (Ning + Dekker-Brent) ----\n"
        "struct BemtEvalG { float R, a, ap, cn, ct; };\n"
        "static inline void bemt_polar_g(float alpha, float cl0, float cla, float cd0, float cd2,\n"
        "                                uint has_ps, float4 ps, thread float &cl_o, thread float &cd_o) {\n"
        "    float cl_att = cl0 + cla * alpha;\n"
        "    if (has_ps == 0u) {\n"
        "        cl_o = cl_att; float dc = cl_att - cl0; cd_o = cd0 + cd2 * dc * dc; return;\n"
        "    }\n"
        "    float z = (fabs(alpha) - ps.x) / ps.y;\n"
        "    float w = z > 30.0f ? 0.0f : (z < -30.0f ? 1.0f : (1.0f / (1.0f + exp(z))));\n"
        "    float cl = w * cl_att + (1.0f - w) * (ps.z * sin(2.0f * alpha));\n"
        "    float dc = cl - cl0, sa = sin(alpha);\n"
        "    cl_o = cl; cd_o = cd0 + cd2 * dc * dc + (1.0f - w) * ps.w * sa * sa;\n"
        "}\n"
        "static inline BemtEvalG bemt_eval_g(float phi, float r, float sig, float theta,\n"
        "                                    float cl0, float cla, float cd0, float cd2,\n"
        "                                    uint has_ps, float4 ps, float v_inf, float omega,\n"
        "                                    float r_hub, float r_tip, uint nb, uint regime, uint no_tip) {\n"
        "    BemtEvalG out;\n"
        "    float sp = sin(phi), cp = cos(phi);\n"
        "    float F = 1.0f;\n"
        "    if (no_tip == 0u) {\n"
        "        float ft = (0.5f * float(nb) * (r_tip - r)) / (r * sp);\n"
        "        if (ft > 50.0f) ft = 50.0f;\n"
        "        float et = exp(-ft); if (et > 1.0f) et = 1.0f;\n"
        "        float F_tip = (2.0f / AERO_PI) * acos(et);\n"
        "        float F_hub = 1.0f;\n"
        "        if (r_hub > 0.0f) {\n"
        "            float fh = (0.5f * float(nb) * (r - r_hub)) / (r_hub * sp);\n"
        "            if (fh > 50.0f) fh = 50.0f;\n"
        "            float eh = exp(-fh); if (eh > 1.0f) eh = 1.0f;\n"
        "            F_hub = (2.0f / AERO_PI) * acos(eh);\n"
        "        }\n"
        "        F = F_tip * F_hub; if (F < 1.0e-4f) F = 1.0e-4f;\n"
        "    }\n"
        "    float cl, cd;\n"
        "    if (regime == 0u) {\n"
        "        bemt_polar_g(phi - theta, cl0, cla, cd0, cd2, has_ps, ps, cl, cd);\n"
        "        float cn = cl * cp + cd * sp, ct = cl * sp - cd * cp;\n"
        "        float kap = (sig * cn) / (4.0f * F * sp * sp);\n"
        "        float kapp = (sig * ct) / (4.0f * F * sp * cp);\n"
        "        float a;\n"
        "        if (kap < 0.0f) a = kap / (1.0f - kap);\n"
        "        else if (kap <= (2.0f / 3.0f)) a = kap / (1.0f + kap);\n"
        "        else {\n"
        "            float g1 = 2.0f * F * kap - (10.0f / 9.0f - F);\n"
        "            float g2 = 2.0f * F * kap - F * (4.0f / 3.0f - F);\n"
        "            float g3 = 2.0f * F * kap - (25.0f / 9.0f - 2.0f * F);\n"
        "            float sq = sqrt(g2 > 0.0f ? g2 : 0.0f);\n"
        "            a = fabs(g3) < 1.0e-6f ? (1.0f - 1.0f / (2.0f * (sq > 1.0e-6f ? sq : 1.0e-6f))) : ((g1 - sq) / g3);\n"
        "            if (a > 0.999f) a = 0.999f;\n"
        "        }\n"
        "        float ap = kapp < 0.95f ? (kapp / (1.0f - kapp)) : 19.0f;\n"
        "        if (ap < -0.95f) ap = -0.95f;\n"
        "        float lr = (omega * r) / v_inf;\n"
        "        out.R = sp / (1.0f - a) - cp / (lr * (1.0f + ap));\n"
        "        out.a = a; out.ap = ap; out.cn = cn; out.ct = ct;\n"
        "    } else {\n"
        "        bemt_polar_g(theta - phi, cl0, cla, cd0, cd2, has_ps, ps, cl, cd);\n"
        "        float cn = cl * cp - cd * sp, ct = cl * sp + cd * cp;\n"
        "        float kap = (sig * cn) / (4.0f * F * sp * sp);\n"
        "        float kapp = (sig * ct) / (4.0f * F * sp * cp);\n"
        "        float om_R = omega * r_tip;\n"
        "        out.R = (r / r_tip) * (1.0f - kap) * sp - (v_inf / om_R) * (1.0f + kapp) * cp;\n"
        "        float ap = kapp > -0.95f ? (kapp / (1.0f + kapp)) : -19.0f;\n"
        "        if (ap > 0.95f) ap = 0.95f;\n"
        "        float a;\n"
        "        if (v_inf > 0.0f) {\n"
        "            a = kap < 0.95f ? (kap / (1.0f - kap)) : 19.0f;\n"
        "            if (a < -0.95f) a = -0.95f;\n"
        "        } else {\n"
        "            a = (r / r_tip) * (1.0f - ap) * (sp / cp);\n"
        "        }\n"
        "        out.a = a; out.ap = ap; out.cn = cn; out.ct = ct;\n"
        "    }\n"
        "    return out;\n"
        "}\n"
        "\n"
        "kernel void aero_bemt_val_blade(\n"
        "    device const float *blade [[buffer(0)]], device const float *polar_stall [[buffer(1)]],\n"
        "    device AeroStat *st [[buffer(2)]], constant AeroBemtP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint fl = 0u;\n"
        "    for (uint j = tid; j < p.Nr; j += 128u) {\n"
        "        float b0=blade[j*8u+0u], b1=blade[j*8u+1u], b2=blade[j*8u+2u], b3=blade[j*8u+3u];\n"
        "        float b4=blade[j*8u+4u], b5=blade[j*8u+5u], b6=blade[j*8u+6u], b7=blade[j*8u+7u];\n"
        "        if (!isfinite(b0)||!isfinite(b1)||!isfinite(b2)||!isfinite(b3)||\n"
        "            !isfinite(b4)||!isfinite(b5)||!isfinite(b6)||!isfinite(b7)) fl |= AERO_ST_NONFINITE;\n"
        "        else if (!(b0 > p.r_hub) || !(b0 < p.r_tip) || !(b1 > 0.0f) || !(b2 > 0.0f) ||\n"
        "                 !(b5 > 0.0f) || b6 < 0.0f || b7 < 0.0f) fl |= AERO_ST_RANGE;\n"
        "    }\n"
        "    if (tid == 0u && p.has_ps != 0u) {\n"
        "        float p0=polar_stall[0], p1=polar_stall[1], p2=polar_stall[2], p3=polar_stall[3];\n"
        "        if (!isfinite(p0)||!isfinite(p1)||!isfinite(p2)||!isfinite(p3)) fl |= AERO_ST_NONFINITE;\n"
        "        else if (!(p0 > 0.0f) || !(p1 > 0.0f) || p2 < 0.0f || p3 < 0.0f) fl |= AERO_ST_RANGE;\n"
        "    }\n"
        "    if (fl != 0u) aero_set_flag(st, fl);\n"
        "}\n"
        "\n"
        "kernel void aero_bemt_solve(\n"
        "    device const float *blade [[buffer(0)]], device const float *polar_stall [[buffer(1)]],\n"
        "    device const float *op [[buffer(2)]], device float *phi_out [[buffer(3)]],\n"
        "    device float *a_out [[buffer(4)]], device float *ap_out [[buffer(5)]],\n"
        "    device float *dt_out [[buffer(6)]], device float *dq_out [[buffer(7)]],\n"
        "    device float *perf_out [[buffer(8)]], device float *batch_met [[buffer(9)]],\n"
        "    device AeroStat *st [[buffer(10)]], constant AeroBemtP &p [[buffer(11)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_err;\n"
        "    if (tid == 0u) tg_err = aero_has_nonfinite(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_err != 0u) return;\n"
        "    uint nb_cases = p.b1 - p.b0;\n"
        "    if (tgid >= nb_cases) return;\n"
        "    uint b = p.b0 + tgid;\n"
        "    float v_inf = op[(ulong)b*4u+0u], omega = op[(ulong)b*4u+1u];\n"
        "    float pitch = op[(ulong)b*4u+2u], rho = op[(ulong)b*4u+3u];\n"
        "    if (!isfinite(v_inf)||!isfinite(omega)||!isfinite(pitch)||!isfinite(rho)) {\n"
        "        if (tid == 0u) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (!(omega > 0.0f) || !(rho > 0.0f) || (p.regime == 0u ? !(v_inf > 0.0f) : v_inf < 0.0f)) {\n"
        "        if (tid == 0u) aero_set_flag(st, AERO_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    if (tid == 0u) tg_err = aero_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_err != 0u) return;\n"
        "    float4 ps = p.has_ps != 0u ? float4(polar_stall[0], polar_stall[1], polar_stall[2], polar_stall[3]) : float4(0.0f);\n"
        "    float tsum = 0.0f, qsum = 0.0f, mres = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    uint bad = 0u, all_ok = 1u;\n"
        "    for (uint j = tid; j < p.Nr; j += p.tg_size) {\n"
        "        float r=blade[j*8u+0u], dr=blade[j*8u+1u], ch=blade[j*8u+2u], tw=blade[j*8u+3u];\n"
        "        float cl0=blade[j*8u+4u], cla=blade[j*8u+5u], cd0=blade[j*8u+6u], cd2=blade[j*8u+7u];\n"
        "        float sig = (float(p.nb) * ch) / (2.0f * AERO_PI * r);\n"
        "        float theta = tw + pitch;\n"
        "        float xa = 1.0e-4f, xb = AERO_HALF_PI - 1.0e-4f;\n"
        "        float fa = bemt_eval_g(xa, r, sig, theta, cl0, cla, cd0, cd2, p.has_ps, ps, v_inf, omega, p.r_hub, p.r_tip, p.nb, p.regime, p.no_tip).R;\n"
        "        float fb = bemt_eval_g(xb, r, sig, theta, cl0, cla, cd0, cd2, p.has_ps, ps, v_inf, omega, p.r_hub, p.r_tip, p.nb, p.regime, p.no_tip).R;\n"
        "        if ((fa < 0.0f && fb < 0.0f) || (fa > 0.0f && fb > 0.0f)) {\n"
        "            float px = xa, pf = fa;\n"
        "            for (uint s = 1u; s <= 16u; s++) {\n"
        "                float cx = xa + ((xb - xa) * float(s)) / 16.0f;\n"
        "                float cf = bemt_eval_g(cx, r, sig, theta, cl0, cla, cd0, cd2, p.has_ps, ps, v_inf, omega, p.r_hub, p.r_tip, p.nb, p.regime, p.no_tip).R;\n"
        "                if ((pf <= 0.0f && cf >= 0.0f) || (pf >= 0.0f && cf <= 0.0f)) {\n"
        "                    xa = px; fa = pf; xb = cx; fb = cf; break;\n"
        "                }\n"
        "                px = cx; pf = cf;\n"
        "            }\n"
        "        }\n"
        "        float xc = xa, fc = fa, d = xb - xa, e = d;\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            if ((fb > 0.0f && fc > 0.0f) || (fb < 0.0f && fc < 0.0f)) { xc = xa; fc = fa; d = xb - xa; e = d; }\n"
        "            if (fabs(fc) < fabs(fb)) { xa = xb; xb = xc; xc = xa; fa = fb; fb = fc; fc = fa; }\n"
        "            float xm = 0.5f * (xc - xb);\n"
        "            if (fabs(fb) <= p.tol || fabs(xm) <= 1.0e-7f) break;\n"
        "            if (fabs(e) >= 1.0e-7f && fabs(fa) > fabs(fb)) {\n"
        "                float s = fb / fa, pp, qq;\n"
        "                if (xa == xc) { pp = 2.0f * xm * s; qq = 1.0f - s; }\n"
        "                else {\n"
        "                    float q0 = fa / fc, r0 = fb / fc;\n"
        "                    pp = s * (2.0f * xm * q0 * (q0 - r0) - (xb - xa) * (r0 - 1.0f));\n"
        "                    qq = (q0 - 1.0f) * (r0 - 1.0f) * (s - 1.0f);\n"
        "                }\n"
        "                if (pp > 0.0f) qq = -qq;\n"
        "                pp = fabs(pp);\n"
        "                float m1 = 3.0f * xm * qq - fabs(1.0e-7f * qq), m2 = fabs(e * qq);\n"
        "                if (2.0f * pp < (m1 < m2 ? m1 : m2)) { e = d; d = pp / qq; }\n"
        "                else { d = xm; e = d; }\n"
        "            } else { d = xm; e = d; }\n"
        "            xa = xb; fa = fb;\n"
        "            xb += fabs(d) > 1.0e-7f ? d : (xm > 0.0f ? 1.0e-7f : -1.0e-7f);\n"
        "            fb = bemt_eval_g(xb, r, sig, theta, cl0, cla, cd0, cd2, p.has_ps, ps, v_inf, omega, p.r_hub, p.r_tip, p.nb, p.regime, p.no_tip).R;\n"
        "        }\n"
        "        float phi = xb;\n"
        "        BemtEvalG er = bemt_eval_g(phi, r, sig, theta, cl0, cla, cd0, cd2, p.has_ps, ps, v_inf, omega, p.r_hub, p.r_tip, p.nb, p.regime, p.no_tip);\n"
        "        float ar = fabs(er.R); if (ar > mres) mres = ar;\n"
        "        if (ar > p.tol * 10.0f) all_ok = 0u;\n"
        "        float W;\n"
        "        if (p.regime == 0u) W = hypot_safe(v_inf * (1.0f - er.a), omega * r * (1.0f + er.ap));\n"
        "        else {\n"
        "            float vt = omega * r * (1.0f - er.ap), cpv = cos(phi);\n"
        "            W = cpv > 1.0e-6f ? fabs(vt) / cpv : hypot_safe(v_inf * (1.0f + er.a), vt);\n"
        "        }\n"
        "        float qd = 0.5f * rho * W * W * float(p.nb) * ch * dr;\n"
        "        float dT = qd * er.cn, dQ = qd * er.ct * r;\n"
        "        ulong oidx = (ulong)b * p.Nr + j;\n"
        "        phi_out[oidx] = phi;\n"
        "        if (p.has_a != 0u) a_out[oidx] = er.a;\n"
        "        if (p.has_ap != 0u) ap_out[oidx] = er.ap;\n"
        "        if (p.has_dt != 0u) dt_out[oidx] = dT;\n"
        "        if (p.has_dq != 0u) dq_out[oidx] = dQ;\n"
        "        tsum += dT; qsum += dQ;\n"
        "        ssq_add_f(sc, ss, phi); if (phi > pk) pk = phi;\n"
        "        if (!isfinite(phi) || !isfinite(dT) || !isfinite(dQ)) bad = 1u;\n"
        "    }\n"
        "    threadgroup float red[28];\n"
        "    threadgroup uint ufl[4];\n"
        "    uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    tsum = simd_sum(tsum); qsum = simd_sum(qsum);\n"
        "    mres = simd_max(mres); pk = simd_max(pk);\n"
        "    uint sflg = (simd_or(bad) != 0u ? 1u : 0u) | (simd_min(all_ok) == 0u ? 2u : 0u);\n"
        "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_xor(sc, off), oss = simd_shuffle_xor(ss, off);\n"
        "        if (osc > 0.0f) {\n"
        "            if (sc == 0.0f) { sc = osc; ss = oss; }\n"
        "            else if (osc >= sc) { float r = sc/osc; ss = oss + ss*(r*r); sc = osc; }\n"
        "            else { float r = osc/sc; ss += oss*(r*r); }\n"
        "        }\n"
        "    }\n"
        "    if (ln == 0u) {\n"
        "        red[sg*6u+0u]=tsum; red[sg*6u+1u]=qsum; red[sg*6u+2u]=mres;\n"
        "        red[sg*6u+3u]=sc; red[sg*6u+4u]=ss; red[sg*6u+5u]=pk; ufl[sg]=sflg;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float T=0, Q=0, MR=0, SC=0, SS=0, PK=0; uint UF=0;\n"
        "        uint nsg = p.tg_size >> 5u;\n"
        "        for (uint q = 0u; q < nsg; q++) {\n"
        "            T += red[q*6u+0u]; Q += red[q*6u+1u];\n"
        "            if (red[q*6u+2u] > MR) MR = red[q*6u+2u];\n"
        "            float qsc = red[q*6u+3u], qss = red[q*6u+4u];\n"
        "            if (qsc > 0.0f) {\n"
        "                if (SC == 0.0f) { SC = qsc; SS = qss; }\n"
        "                else if (qsc >= SC) { float r = SC/qsc; SS = qss + SS*(r*r); SC = qsc; }\n"
        "                else { float r = qsc/SC; SS += qss*(r*r); }\n"
        "            }\n"
        "            if (red[q*6u+5u] > PK) PK = red[q*6u+5u];\n"
        "            UF |= ufl[q];\n"
        "        }\n"
        "        float P = omega * Q;\n"
        "        float CT, CQ, CP, eff;\n"
        "        if (p.regime == 0u) {\n"
        "            float ad = AERO_PI * p.r_tip * p.r_tip;\n"
        "            float qA = 0.5f * rho * v_inf * v_inf * ad;\n"
        "            CT = T / qA; CQ = Q / (qA * p.r_tip); CP = P / (qA * v_inf); eff = CP;\n"
        "        } else {\n"
        "            float nr = omega / (2.0f * AERO_PI), D = 2.0f * p.r_tip;\n"
        "            float D4 = (D * D) * (D * D), rn2 = rho * nr * nr;\n"
        "            CT = T / (rn2 * D4); CQ = Q / (rn2 * D4 * D); CP = P / (rn2 * nr * D4 * D);\n"
        "            if (v_inf > 0.0f) eff = fabs(P) > 1.0e-12f ? (T * v_inf) / P : 0.0f;\n"
        "            else {\n"
        "                float ann = AERO_PI * (p.r_tip * p.r_tip - p.r_hub * p.r_hub);\n"
        "                float pid = T > 0.0f ? (T * sqrt(T)) / sqrt(2.0f * rho * ann) : 0.0f;\n"
        "                eff = P > 1.0e-12f ? pid / P : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        device float *po = perf_out + (ulong)b * 8u;\n"
        "        po[0]=T; po[1]=Q; po[2]=P; po[3]=CT; po[4]=CQ; po[5]=CP; po[6]=eff; po[7]=MR;\n"
        "        if ((UF & 1u) != 0u || !isfinite(T) || !isfinite(P)) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "        if ((UF & 2u) == 0u) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        if (p.need_met != 0u) {\n"
        "            batch_met[tgid*5u+0u]=T; batch_met[tgid*5u+1u]=P;\n"
        "            batch_met[tgid*5u+2u]=SC; batch_met[tgid*5u+3u]=SS; batch_met[tgid*5u+4u]=PK;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- PILLAR 6: Unsteady Theodorsen & p-k Aeroelastic Flutter ----\n"
        "// Stage 1 (1 simdgroup = 32 threads per case): w_ref-scaled 2Nm x 2Nm Hessenberg + Francis QR\n"
        "kernel void aero_flutter_stage1(\n"
        "    device const float *M [[buffer(0)]], device const float *C [[buffer(1)]],\n"
        "    device const float *K [[buffer(2)]], device const float *Q0 [[buffer(3)]],\n"
        "    device const float *Q1 [[buffer(4)]], device const float *Q2 [[buffer(5)]],\n"
        "    device const float *Qc [[buffer(6)]], device const float *Qc1 [[buffer(7)]],\n"
        "    device const float *flight [[buffer(8)]], device float *H_dev [[buffer(9)]],\n"
        "    device float *stage_out [[buffer(10)]], device AeroStat *st [[buffer(11)]],\n"
        "    constant AeroFlutP &p [[buffer(12)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(aero_has_nonfinite(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    uint nb = p.b1 - p.b0;\n"
        "    if (tgid >= nb) return;\n"
        "    uint b = p.b0 + tgid, Nm = p.Nm, N2 = Nm * 2u, NN = Nm * Nm;\n"
        "    ulong moff = p.shared_mats != 0u ? 0ul : (ulong)b * NN;\n"
        "    uint fl = 0u;\n"
        "    if (tid < 4u && !isfinite(flight[(ulong)b * 4u + tid])) fl |= AERO_ST_NONFINITE;\n"
        "    for (uint i = tid; i < NN; i += 32u) {\n"
        "        if (!isfinite(M[moff+i]) || !isfinite(K[moff+i])) fl |= AERO_ST_NONFINITE;\n"
        "        if ((p.mat_mask & 1u) != 0u && !isfinite(C[moff+i])) fl |= AERO_ST_NONFINITE;\n"
        "        if ((p.mat_mask & 2u) != 0u && !isfinite(Q0[moff+i])) fl |= AERO_ST_NONFINITE;\n"
        "        if ((p.mat_mask & 4u) != 0u && !isfinite(Q1[moff+i])) fl |= AERO_ST_NONFINITE;\n"
        "        if ((p.mat_mask & 8u) != 0u && !isfinite(Q2[moff+i])) fl |= AERO_ST_NONFINITE;\n"
        "        if ((p.mat_mask & 16u) != 0u && !isfinite(Qc[moff+i])) fl |= AERO_ST_NONFINITE;\n"
        "        if ((p.mat_mask & 32u) != 0u && !isfinite(Qc1[moff+i])) fl |= AERO_ST_NONFINITE;\n"
        "    }\n"
        "    float U = flight[(ulong)b*4u+0u], rho = flight[(ulong)b*4u+1u], bs = flight[(ulong)b*4u+2u];\n"
        "    if (tid == 0u && (fl & AERO_ST_NONFINITE) == 0u) {\n"
        "        if (!(U > 0.0f) || rho < 0.0f || !(bs > 0.0f)) fl |= AERO_ST_RANGE;\n"
        "    }\n"
        "    uint any_fl = simd_or(fl);\n"
        "    if (any_fl != 0u) { if (tid == 0u) aero_set_flag(st, any_fl); return; }\n"
        "\n"
        "    threadgroup float sM[32*32], sKe[32*32], sCe[32*32], sH[32*33], sVec[64], sWr[64], sWi[64];\n"
        "    threadgroup uint sPiv[32];\n"
        "    float hrb2 = 0.5f * rho * bs * bs;\n"
        "    for (uint i = tid; i < NN; i += 32u) {\n"
        "        float q2v = (p.mat_mask & 8u) != 0u ? Q2[moff+i] : 0.0f;\n"
        "        sM[i] = M[moff+i] - hrb2 * q2v;\n"
        "    }\n"
        "    if (tid < Nm) sPiv[tid] = tid;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Factor sM (Nm x Nm) in SRAM with single-simdgroup partial pivoting\n"
        "    for (uint k = 0u; k < Nm; k++) {\n"
        "        float bv = (tid >= k && tid < Nm) ? fabs(sM[tid * Nm + k]) : -1.0f;\n"
        "        uint bi = tid, fb = (tid >= k && tid < Nm && !isfinite(bv)) ? 1u : 0u;\n"
        "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);\n"
        "            fb |= simd_shuffle_xor(fb, off);\n"
        "            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
        "        }\n"
        "        if (fb != 0u) { if (tid == 0u) aero_set_flag(st, AERO_ST_NONFINITE); return; }\n"
        "        if (bv <= 1.0e-30f) { if (tid == 0u) aero_set_flag(st, AERO_ST_RANGE); return; }\n"
        "        if (bi != k) {\n"
        "            if (tid == 0u) { uint tp = sPiv[k]; sPiv[k] = sPiv[bi]; sPiv[bi] = tp; }\n"
        "            if (tid < Nm) { float t = sM[k*Nm+tid]; sM[k*Nm+tid] = sM[bi*Nm+tid]; sM[bi*Nm+tid] = t; }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float akk = sM[k * Nm + k];\n"
        "        if (tid > k && tid < Nm) {\n"
        "            float lik = sM[tid * Nm + k] / akk;\n"
        "            sM[tid * Nm + k] = lik;\n"
        "            for (uint j = k + 1u; j < Nm; j++) sM[tid * Nm + j] -= lik * sM[k * Nm + j];\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Solve sM^-1 * K into sKe (1 column per thread tid < Nm!)\n"
        "    float diag_mk = 0.0f;\n"
        "    if (tid < Nm) {\n"
        "        float col[32];\n"
        "        for (uint i = 0u; i < Nm; i++) col[i] = K[moff + sPiv[i] * Nm + tid];\n"
        "        for (uint i = 1u; i < Nm; i++) {\n"
        "            float s = col[i]; for (uint j = 0u; j < i; j++) s -= sM[i*Nm+j] * col[j]; col[i] = s;\n"
        "        }\n"
        "        for (uint ii = Nm; ii > 0u; ii--) {\n"
        "            uint i = ii - 1u; float s = col[i];\n"
        "            for (uint j = i + 1u; j < Nm; j++) s -= sM[i*Nm+j] * col[j];\n"
        "            col[i] = s / sM[i*Nm+i];\n"
        "        }\n"
        "        diag_mk = col[tid];\n"
        "    }\n"
        "    float tr_mk = simd_sum(diag_mk);\n"
        "    float w_ref = sqrt(tr_mk > 1.0e-6f * float(Nm) ? (tr_mk / float(Nm)) : 1.0e-6f);\n"
        "    float k0 = (w_ref * bs) / U;\n"
        "    float F0 = 1.0f, G0 = 0.0f;\n"
        "    if (rho > 0.0f) aero_theodorsen(k0, F0, G0);\n"
        "    float qdyn = 0.5f * rho * U * U, hrub = 0.5f * rho * U * bs;\n"
        "    float g0k = (rho > 0.0f && k0 > 1.0e-6f) ? (G0 / k0) : 0.0f;\n"
        "    for (uint i = tid; i < NN; i += 32u) {\n"
        "        float q0v = (p.mat_mask & 2u) != 0u ? Q0[moff+i] : 0.0f;\n"
        "        float q1v = (p.mat_mask & 4u) != 0u ? Q1[moff+i] : 0.0f;\n"
        "        float qcv = (p.mat_mask & 16u) != 0u ? Qc[moff+i] : 0.0f;\n"
        "        float qc1v = (p.mat_mask & 32u) != 0u ? Qc1[moff+i] : 0.0f;\n"
        "        float cv = (p.mat_mask & 1u) != 0u ? C[moff+i] : 0.0f;\n"
        "        sKe[i] = K[moff+i] - qdyn * (q0v + F0 * qcv - k0 * G0 * qc1v);\n"
        "        sCe[i] = cv - hrub * (q1v + F0 * qc1v + g0k * qcv);\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (Nm <= 16u) {\n"
        "        // Fast SRAM-resident Hessenberg + 32-thread parallel Francis QR for Nm <= 16 (N2 <= 32)\n"
        "        const uint ld = 33u;\n"
        "        for (uint i = 0u; i < N2; i++) if (tid < N2) sH[i * ld + tid] = 0.0f;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < Nm) {\n"
        "            sH[tid * ld + (Nm + tid)] = 1.0f;\n"
        "            float colk[16], colc[16];\n"
        "            float inv_w = 1.0f / w_ref, inv_w2 = inv_w * inv_w;\n"
        "            for (uint i = 0u; i < Nm; i++) {\n"
        "                uint pi = sPiv[i];\n"
        "                colk[i] = -sKe[pi * Nm + tid] * inv_w2;\n"
        "                colc[i] = -sCe[pi * Nm + tid] * inv_w;\n"
        "            }\n"
        "            for (uint i = 1u; i < Nm; i++) {\n"
        "                float sk = colk[i], sc = colc[i];\n"
        "                for (uint j = 0u; j < i; j++) { float lij = sM[i*Nm+j]; sk -= lij*colk[j]; sc -= lij*colc[j]; }\n"
        "                colk[i] = sk; colc[i] = sc;\n"
        "            }\n"
        "            for (uint ii = Nm; ii > 0u; ii--) {\n"
        "                uint i = ii - 1u; float sk = colk[i], sc = colc[i];\n"
        "                for (uint j = i + 1u; j < Nm; j++) { float uij = sM[i*Nm+j]; sk -= uij*colk[j]; sc -= uij*colc[j]; }\n"
        "                float uii = sM[i*Nm+i];\n"
        "                colk[i] = sk / uii; colc[i] = sc / uii;\n"
        "            }\n"
        "            for (uint i = 0u; i < Nm; i++) {\n"
        "                sH[(Nm + i) * ld + tid] = colk[i];\n"
        "                sH[(Nm + i) * ld + (Nm + tid)] = colc[i];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k + 2u < N2; k++) {\n"
        "            float a = (tid > k && tid < N2) ? fabs(sH[tid * ld + k]) : 0.0f;\n"
        "            float scale = simd_max(a);\n"
        "            if (scale == 0.0f) continue;\n"
        "            float v = (tid > k && tid < N2) ? (sH[tid * ld + k] / scale) : 0.0f;\n"
        "            if (tid > k && tid < N2) sVec[tid] = v;\n"
        "            float sum = simd_sum(v * v);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float v0 = sVec[k + 1u];\n"
        "            float g = v0 >= 0.0f ? -sqrt(sum) : sqrt(sum);\n"
        "            float h = sum - v0 * g;\n"
        "            if (tid == 0u) sVec[k + 1u] = v0 - g;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid > k && tid < N2) {\n"
        "                float f = 0.0f;\n"
        "                for (uint i = k + 1u; i < N2; i++) f += sVec[i] * sH[i * ld + tid];\n"
        "                f /= h;\n"
        "                for (uint i = k + 1u; i < N2; i++) sH[i * ld + tid] -= f * sVec[i];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < N2) {\n"
        "                float f = 0.0f;\n"
        "                for (uint j = k + 1u; j < N2; j++) f += sH[tid * ld + j] * sVec[j];\n"
        "                f /= h;\n"
        "                for (uint j = k + 1u; j < N2; j++) sH[tid * ld + j] -= f * sVec[j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) sH[(k + 1u) * ld + k] = scale * g;\n"
        "            if (tid >= k + 2u && tid < N2) sH[tid * ld + k] = 0.0f;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        // Parallel 32-thread Francis double-shift QR in SRAM\n"
        "        float lnorm = 0.0f;\n"
        "        if (tid < N2) {\n"
        "            uint j0 = tid > 0u ? tid - 1u : 0u;\n"
        "            for (uint j = j0; j < N2; j++) lnorm += fabs(sH[tid * ld + j]);\n"
        "        }\n"
        "        float norm = simd_sum(lnorm);\n"
        "        if (norm == 0.0f) {\n"
        "            if (tid < N2) { sWr[tid] = 0.0f; sWi[tid] = 0.0f; }\n"
        "        } else {\n"
        "            const float eps = 1.1920929e-7f;\n"
        "            int nn = int(N2) - 1; float t = 0.0f; uint qfail = 0u;\n"
        "            while (nn >= 0 && qfail == 0u) {\n"
        "                int iter = 0, l = 0;\n"
        "                do {\n"
        "                    for (l = nn; l >= 1; l--) {\n"
        "                        float s = fabs(sH[(l-1)*int(ld)+(l-1)]) + fabs(sH[l*int(ld)+l]);\n"
        "                        if (s == 0.0f) s = norm;\n"
        "                        if (fabs(sH[l*int(ld)+(l-1)]) <= eps * s) {\n"
        "                            if (tid == 0u) sH[l*int(ld)+(l-1)] = 0.0f;\n"
        "                            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            break;\n"
        "                        }\n"
        "                    }\n"
        "                    float x = sH[nn*int(ld)+nn];\n"
        "                    if (l == nn) {\n"
        "                        if (tid == 0u) { sWr[nn] = x + t; sWi[nn] = 0.0f; }\n"
        "                        nn--;\n"
        "                    } else {\n"
        "                        float y = sH[(nn-1)*int(ld)+(nn-1)];\n"
        "                        float w = sH[nn*int(ld)+(nn-1)] * sH[(nn-1)*int(ld)+nn];\n"
        "                        if (l == nn - 1) {\n"
        "                            if (tid == 0u) {\n"
        "                                float pv = 0.5f * (y - x), qv = pv * pv + w, zz = sqrt(fabs(qv));\n"
        "                                x += t;\n"
        "                                if (qv >= 0.0f) {\n"
        "                                    zz = pv + (pv >= 0.0f ? zz : -zz);\n"
        "                                    sWr[nn-1] = x + zz; sWr[nn] = zz != 0.0f ? (x - w / zz) : (x + zz);\n"
        "                                    sWi[nn-1] = 0.0f; sWi[nn] = 0.0f;\n"
        "                                } else {\n"
        "                                    sWr[nn-1] = x + pv; sWr[nn] = x + pv;\n"
        "                                    sWi[nn-1] = zz; sWi[nn] = -zz;\n"
        "                                }\n"
        "                            }\n"
        "                            nn -= 2;\n"
        "                        } else {\n"
        "                            if (iter == 100) { qfail = 1u; break; }\n"
        "                            if (iter == 10 || iter == 20 || iter == 40 || iter == 70) {\n"
        "                                t += x;\n"
        "                                if (int(tid) <= nn) sH[tid*ld+tid] -= x;\n"
        "                                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                                float s = fabs(sH[nn*int(ld)+(nn-1)]) + fabs(sH[(nn-1)*int(ld)+(nn-2)]);\n"
        "                                x = 0.75f * s; y = 0.75f * s; w = -0.4375f * s * s;\n"
        "                            }\n"
        "                            iter++;\n"
        "                            int m = nn - 2; float pv=0, qv=0, rv=0;\n"
        "                            for (; m >= l; m--) {\n"
        "                                float zz = sH[m*int(ld)+m], r1 = x - zz, s1 = y - zz;\n"
        "                                pv = (r1*s1 - w) / sH[(m+1)*int(ld)+m] + sH[m*int(ld)+(m+1)];\n"
        "                                qv = sH[(m+1)*int(ld)+(m+1)] - zz - r1 - s1;\n"
        "                                rv = sH[(m+2)*int(ld)+(m+1)];\n"
        "                                float s = fabs(pv) + fabs(qv) + fabs(rv);\n"
        "                                pv /= s; qv /= s; rv /= s;\n"
        "                                if (m == l) break;\n"
        "                                float u = fabs(sH[m*int(ld)+(m-1)]) * (fabs(qv) + fabs(rv));\n"
        "                                float v = fabs(pv) * (fabs(sH[(m-1)*int(ld)+(m-1)]) + fabs(zz) + fabs(sH[(m+1)*int(ld)+(m+1)]));\n"
        "                                if (u <= eps * v) break;\n"
        "                            }\n"
        "                            int zi = m + 2 + int(tid);\n"
        "                            if (zi <= nn) {\n"
        "                                sH[zi*int(ld)+(zi-2)] = 0.0f;\n"
        "                                if (zi != m + 2) sH[zi*int(ld)+(zi-3)] = 0.0f;\n"
        "                            }\n"
        "                            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            for (int k = m; k <= nn - 1; k++) {\n"
        "                                float x1_n = 0.0f;\n"
        "                                if (k != m) {\n"
        "                                    pv = sH[k*int(ld)+(k-1)]; qv = sH[(k+1)*int(ld)+(k-1)];\n"
        "                                    rv = (k != nn - 1) ? sH[(k+2)*int(ld)+(k-1)] : 0.0f;\n"
        "                                    x1_n = fabs(pv) + fabs(qv) + fabs(rv);\n"
        "                                    if (x1_n == 0.0f) continue;\n"
        "                                    pv /= x1_n; qv /= x1_n; rv /= x1_n;\n"
        "                                }\n"
        "                                float s = sqrt(pv*pv + qv*qv + rv*rv);\n"
        "                                if (pv < 0.0f) s = -s;\n"
        "                                if (s != 0.0f) {\n"
        "                                    if (tid == 0u) {\n"
        "                                        if (k == m) { if (l != m) sH[k*int(ld)+(k-1)] = -sH[k*int(ld)+(k-1)]; }\n"
        "                                        else sH[k*int(ld)+(k-1)] = -s * x1_n;\n"
        "                                    }\n"
        "                                    pv += s;\n"
        "                                    float x1 = pv/s, y1 = qv/s, z1 = rv/s;\n"
        "                                    qv /= pv; rv /= pv;\n"
        "                                    int j = k + int(tid);\n"
        "                                    if (j <= nn) {\n"
        "                                        float pp = sH[k*int(ld)+j] + qv * sH[(k+1)*int(ld)+j];\n"
        "                                        if (k != nn - 1) { pp += rv * sH[(k+2)*int(ld)+j]; sH[(k+2)*int(ld)+j] -= pp * z1; }\n"
        "                                        sH[(k+1)*int(ld)+j] -= pp * y1; sH[k*int(ld)+j] -= pp * x1;\n"
        "                                    }\n"
        "                                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                                    int mmin = nn < k + 3 ? nn : k + 3;\n"
        "                                    int i = l + int(tid);\n"
        "                                    if (i <= mmin) {\n"
        "                                        float pp = x1 * sH[i*int(ld)+k] + y1 * sH[i*int(ld)+(k+1)];\n"
        "                                        if (k != nn - 1) { pp += z1 * sH[i*int(ld)+(k+2)]; sH[i*int(ld)+(k+2)] -= pp * rv; }\n"
        "                                        sH[i*int(ld)+(k+1)] -= pp * qv; sH[i*int(ld)+k] -= pp;\n"
        "                                    }\n"
        "                                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                } while (l < nn - 1);\n"
        "            }\n"
        "            if (qfail != 0u) { if (tid == 0u) aero_set_flag(st, AERO_ST_RANGE); return; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        device float *H = H_dev + (ulong)tgid * (ulong)N2 * N2;\n"
        "        for (uint i = tid; i < N2 * N2; i += 32u) H[i] = 0.0f;\n"
        "        if (tid < Nm) {\n"
        "            H[tid * N2 + (Nm + tid)] = 1.0f;\n"
        "            float colk[32], colc[32];\n"
        "            float inv_w = 1.0f / w_ref, inv_w2 = inv_w * inv_w;\n"
        "            for (uint i = 0u; i < Nm; i++) {\n"
        "                uint pi = sPiv[i];\n"
        "                colk[i] = -sKe[pi * Nm + tid] * inv_w2;\n"
        "                colc[i] = -sCe[pi * Nm + tid] * inv_w;\n"
        "            }\n"
        "            for (uint i = 1u; i < Nm; i++) {\n"
        "                float sk = colk[i], sc = colc[i];\n"
        "                for (uint j = 0u; j < i; j++) { float lij = sM[i*Nm+j]; sk -= lij*colk[j]; sc -= lij*colc[j]; }\n"
        "                colk[i] = sk; colc[i] = sc;\n"
        "            }\n"
        "            for (uint ii = Nm; ii > 0u; ii--) {\n"
        "                uint i = ii - 1u; float sk = colk[i], sc = colc[i];\n"
        "                for (uint j = i + 1u; j < Nm; j++) { float uij = sM[i*Nm+j]; sk -= uij*colk[j]; sc -= uij*colc[j]; }\n"
        "                float uii = sM[i*Nm+i];\n"
        "                colk[i] = sk / uii; colc[i] = sc / uii;\n"
        "            }\n"
        "            for (uint i = 0u; i < Nm; i++) {\n"
        "                H[(Nm + i) * N2 + tid] = colk[i];\n"
        "                H[(Nm + i) * N2 + (Nm + tid)] = colc[i];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k + 2u < N2; k++) {\n"
        "            float lsc = 0.0f;\n"
        "            for (uint i = k + 1u + tid; i < N2; i += 32u) {\n"
        "                float a = fabs(H[i * N2 + k]); if (a > lsc) lsc = a;\n"
        "            }\n"
        "            float scale = simd_max(lsc);\n"
        "            if (scale == 0.0f) continue;\n"
        "            float lsum = 0.0f;\n"
        "            for (uint i = k + 1u + tid; i < N2; i += 32u) {\n"
        "                float v = H[i * N2 + k] / scale;\n"
        "                sVec[i] = v; lsum += v * v;\n"
        "            }\n"
        "            float sum = simd_sum(lsum);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float v0 = sVec[k + 1u];\n"
        "            float g = v0 >= 0.0f ? -sqrt(sum) : sqrt(sum);\n"
        "            float h = sum - v0 * g;\n"
        "            if (tid == 0u) sVec[k + 1u] = v0 - g;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint j = k + 1u + tid; j < N2; j += 32u) {\n"
        "                float f = 0.0f;\n"
        "                for (uint i = k + 1u; i < N2; i++) f += sVec[i] * H[i * N2 + j];\n"
        "                f /= h;\n"
        "                for (uint i = k + 1u; i < N2; i++) H[i * N2 + j] -= f * sVec[i];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            for (uint i = tid; i < N2; i += 32u) {\n"
        "                float f = 0.0f;\n"
        "                for (uint j = k + 1u; j < N2; j++) f += H[i * N2 + j] * sVec[j];\n"
        "                f /= h;\n"
        "                for (uint j = k + 1u; j < N2; j++) H[i * N2 + j] -= f * sVec[j];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) H[(k + 1u) * N2 + k] = scale * g;\n"
        "            for (uint i = k + 2u + tid; i < N2; i += 32u) H[i * N2 + k] = 0.0f;\n"
        "            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        uint qfail = 0u;\n"
        "        if (tid == 0u) {\n"
        "            float norm = 0.0f;\n"
        "            for (uint i = 0u; i < N2; i++) {\n"
        "                uint j0 = i > 0u ? i - 1u : 0u;\n"
        "                for (uint j = j0; j < N2; j++) norm += fabs(H[i * N2 + j]);\n"
        "            }\n"
        "            if (norm == 0.0f) {\n"
        "                for (uint i = 0u; i < N2; i++) { sWr[i] = 0.0f; sWi[i] = 0.0f; }\n"
        "            } else {\n"
        "                const float eps = 1.1920929e-7f;\n"
        "                int nn = int(N2) - 1; float t = 0.0f;\n"
        "                while (nn >= 0 && qfail == 0u) {\n"
        "                    int iter = 0, l = 0;\n"
        "                    do {\n"
        "                        for (l = nn; l >= 1; l--) {\n"
        "                            float s = fabs(H[(l-1)*int(N2)+(l-1)]) + fabs(H[l*int(N2)+l]);\n"
        "                            if (s == 0.0f) s = norm;\n"
        "                            if (fabs(H[l*int(N2)+(l-1)]) <= eps * s) { H[l*int(N2)+(l-1)] = 0.0f; break; }\n"
        "                        }\n"
        "                        float x = H[nn*int(N2)+nn];\n"
        "                        if (l == nn) { sWr[nn] = x + t; sWi[nn] = 0.0f; nn--; }\n"
        "                        else {\n"
        "                            float y = H[(nn-1)*int(N2)+(nn-1)];\n"
        "                            float w = H[nn*int(N2)+(nn-1)] * H[(nn-1)*int(N2)+nn];\n"
        "                            if (l == nn - 1) {\n"
        "                                float pv = 0.5f * (y - x), qv = pv * pv + w, zz = sqrt(fabs(qv));\n"
        "                                x += t;\n"
        "                                if (qv >= 0.0f) {\n"
        "                                    zz = pv + (pv >= 0.0f ? zz : -zz);\n"
        "                                    sWr[nn-1] = x + zz; sWr[nn] = zz != 0.0f ? (x - w / zz) : (x + zz);\n"
        "                                    sWi[nn-1] = 0.0f; sWi[nn] = 0.0f;\n"
        "                                } else {\n"
        "                                    sWr[nn-1] = x + pv; sWr[nn] = x + pv;\n"
        "                                    sWi[nn-1] = zz; sWi[nn] = -zz;\n"
        "                                }\n"
        "                                nn -= 2;\n"
        "                            } else {\n"
        "                                if (iter == 100) { qfail = 1u; break; }\n"
        "                                if (iter == 10 || iter == 20 || iter == 40 || iter == 70) {\n"
        "                                    t += x;\n"
        "                                    for (int i = 0; i <= nn; i++) H[i*int(N2)+i] -= x;\n"
        "                                    float s = fabs(H[nn*int(N2)+(nn-1)]) + fabs(H[(nn-1)*int(N2)+(nn-2)]);\n"
        "                                    x = 0.75f * s; y = 0.75f * s; w = -0.4375f * s * s;\n"
        "                                }\n"
        "                                iter++;\n"
        "                                int m = nn - 2; float pv=0, qv=0, rv=0;\n"
        "                                for (; m >= l; m--) {\n"
        "                                    float zz = H[m*int(N2)+m], r1 = x - zz, s1 = y - zz;\n"
        "                                    pv = (r1*s1 - w) / H[(m+1)*int(N2)+m] + H[m*int(N2)+(m+1)];\n"
        "                                    qv = H[(m+1)*int(N2)+(m+1)] - zz - r1 - s1;\n"
        "                                    rv = H[(m+2)*int(N2)+(m+1)];\n"
        "                                    float s = fabs(pv) + fabs(qv) + fabs(rv);\n"
        "                                    pv /= s; qv /= s; rv /= s;\n"
        "                                    if (m == l) break;\n"
        "                                    float u = fabs(H[m*int(N2)+(m-1)]) * (fabs(qv) + fabs(rv));\n"
        "                                    float v = fabs(pv) * (fabs(H[(m-1)*int(N2)+(m-1)]) + fabs(zz) + fabs(H[(m+1)*int(N2)+(m+1)]));\n"
        "                                    if (u <= eps * v) break;\n"
        "                                }\n"
        "                                for (int i = m + 2; i <= nn; i++) {\n"
        "                                    H[i*int(N2)+(i-2)] = 0.0f;\n"
        "                                    if (i != m + 2) H[i*int(N2)+(i-3)] = 0.0f;\n"
        "                                }\n"
        "                                for (int k = m; k <= nn - 1; k++) {\n"
        "                                    if (k != m) {\n"
        "                                        pv = H[k*int(N2)+(k-1)]; qv = H[(k+1)*int(N2)+(k-1)];\n"
        "                                        rv = (k != nn - 1) ? H[(k+2)*int(N2)+(k-1)] : 0.0f;\n"
        "                                        float x1 = fabs(pv) + fabs(qv) + fabs(rv);\n"
        "                                        if (x1 == 0.0f) continue;\n"
        "                                        pv /= x1; qv /= x1; rv /= x1;\n"
        "                                    }\n"
        "                                    float s = sqrt(pv*pv + qv*qv + rv*rv);\n"
        "                                    if (pv < 0.0f) s = -s;\n"
        "                                    if (s != 0.0f) {\n"
        "                                        if (k == m) { if (l != m) H[k*int(N2)+(k-1)] = -H[k*int(N2)+(k-1)]; }\n"
        "                                        else {\n"
        "                                            float x1 = fabs(H[k*int(N2)+(k-1)]) + fabs(H[(k+1)*int(N2)+(k-1)]) +\n"
        "                                                       (k != nn - 1 ? fabs(H[(k+2)*int(N2)+(k-1)]) : 0.0f);\n"
        "                                            H[k*int(N2)+(k-1)] = -s * x1;\n"
        "                                        }\n"
        "                                        pv += s;\n"
        "                                        float x1 = pv/s, y1 = qv/s, z1 = rv/s;\n"
        "                                        qv /= pv; rv /= pv;\n"
        "                                        for (int j = k; j <= nn; j++) {\n"
        "                                            float pp = H[k*int(N2)+j] + qv * H[(k+1)*int(N2)+j];\n"
        "                                            if (k != nn - 1) { pp += rv * H[(k+2)*int(N2)+j]; H[(k+2)*int(N2)+j] -= pp * z1; }\n"
        "                                            H[(k+1)*int(N2)+j] -= pp * y1; H[k*int(N2)+j] -= pp * x1;\n"
        "                                        }\n"
        "                                        int mmin = nn < k + 3 ? nn : k + 3;\n"
        "                                        for (int i = l; i <= mmin; i++) {\n"
        "                                            float pp = x1 * H[i*int(N2)+k] + y1 * H[i*int(N2)+(k+1)];\n"
        "                                            if (k != nn - 1) { pp += z1 * H[i*int(N2)+(k+2)]; H[i*int(N2)+(k+2)] -= pp * rv; }\n"
        "                                            H[i*int(N2)+(k+1)] -= pp * qv; H[i*int(N2)+k] -= pp;\n"
        "                                        }\n"
        "                                    }\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    } while (l < nn - 1);\n"
        "                }\n"
        "                if (qfail != 0u) aero_set_flag(st, AERO_ST_RANGE);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (simd_broadcast(qfail, 0) != 0u) return;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        // Rescale eigenvalues by w_ref and extract Nm sorted upper-half-plane roots\n"
        "        float mr[32], mi[32], rbuf[64]; uint mcnt = 0u, rcnt = 0u;\n"
        "        for (uint i = 0u; i < N2; i++) {\n"
        "            float er = sWr[i] * w_ref, ei = sWi[i] * w_ref;\n"
        "            if (!isfinite(er) || !isfinite(ei)) { aero_set_flag(st, AERO_ST_NONFINITE); return; }\n"
        "            if (ei > 1.0e-7f * w_ref) { if (mcnt < Nm) { mr[mcnt] = er; mi[mcnt] = ei; mcnt++; } }\n"
        "            else if (ei >= -1.0e-7f * w_ref) { rbuf[rcnt++] = er; }\n"
        "        }\n"
        "        for (uint i = 0u; i < rcnt; i++) for (uint j = i + 1u; j < rcnt; j++) {\n"
        "            if (rbuf[j] > rbuf[i]) { float tv = rbuf[i]; rbuf[i] = rbuf[j]; rbuf[j] = tv; }\n"
        "        }\n"
        "        for (uint i = 0u; i < rcnt && mcnt < Nm; i += 2u) { mr[mcnt] = rbuf[i]; mi[mcnt] = 0.0f; mcnt++; }\n"
        "        while (mcnt < Nm) { mr[mcnt] = 0.0f; mi[mcnt] = 0.0f; mcnt++; }\n"
        "        for (uint i = 0u; i < Nm; i++) for (uint j = i + 1u; j < Nm; j++) {\n"
        "            if (mi[j] < mi[i] || (mi[j] == mi[i] && mr[j] < mr[i])) {\n"
        "                float tr = mr[i], ti = mi[i]; mr[i] = mr[j]; mi[i] = mi[j]; mr[j] = tr; mi[j] = ti;\n"
        "            }\n"
        "        }\n"
        "        // Store per-case stage_out: [w_ref, k0, mr[0..Nm-1], mi[0..Nm-1]] (stride 2 + 2*Nm)\n"
        "        uint sstr = 2u + 2u * Nm;\n"
        "        device float *so = stage_out + (ulong)tgid * sstr;\n"
        "        so[0] = w_ref; so[1] = k0;\n"
        "        for (uint m = 0u; m < Nm; m++) { so[2u + m] = mr[m]; so[2u + Nm + m] = mi[m]; }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stage 2 (1 simdgroup = 32 threads per (case, mode)): Complex Rayleigh-Newton p-k polish\n"
        "static inline int clu_solve_sg(threadgroup float *Ar, threadgroup float *Ai,\n"
        "                               threadgroup float *br, threadgroup float *bi,\n"
        "                               threadgroup float *xr, threadgroup float *xi,\n"
        "                               uint n, uint tid) {\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        float bv = -1.0f; uint bi_idx = k, fb = 0u;\n"
        "        if (tid >= k && tid < n) {\n"
        "            float r = Ar[tid * n + k], im = Ai[tid * n + k];\n"
        "            if (!isfinite(r) || !isfinite(im)) fb = 1u;\n"
        "            else { bv = fabs(r) + fabs(im); bi_idx = tid; }\n"
        "        }\n"
        "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi_idx, off);\n"
        "            fb |= simd_shuffle_xor(fb, off);\n"
        "            if (ov > bv || (ov == bv && oi < bi_idx)) { bv = ov; bi_idx = oi; }\n"
        "        }\n"
        "        if (fb != 0u) return -2;\n"
        "        if (bv <= 1.0e-30f) return -1;\n"
        "        if (bi_idx != k) {\n"
        "            if (tid >= k && tid < n) {\n"
        "                float tr = Ar[k*n+tid], ti = Ai[k*n+tid];\n"
        "                Ar[k*n+tid] = Ar[bi_idx*n+tid]; Ai[k*n+tid] = Ai[bi_idx*n+tid];\n"
        "                Ar[bi_idx*n+tid] = tr; Ai[bi_idx*n+tid] = ti;\n"
        "            }\n"
        "            if (tid == 0u) {\n"
        "                float tr = br[k], ti = bi[k]; br[k] = br[bi_idx]; bi[k] = bi[bi_idx];\n"
        "                br[bi_idx] = tr; bi[bi_idx] = ti;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float pr = Ar[k*n+k], pi_v = Ai[k*n+k];\n"
        "        float pm = fabs(pr) > fabs(pi_v) ? fabs(pr) : fabs(pi_v);\n"
        "        float sr = pr / pm, si = pi_v / pm, sden = sr*sr + si*si;\n"
        "        if (tid > k && tid < n) {\n"
        "            float ar = Ar[tid*n+k] / pm, ai = Ai[tid*n+k] / pm;\n"
        "            float lr = (ar*sr + ai*si) / sden, li = (ai*sr - ar*si) / sden;\n"
        "            for (uint j = k + 1u; j < n; j++) {\n"
        "                float kr = Ar[k*n+j], ki = Ai[k*n+j];\n"
        "                Ar[tid*n+j] -= lr*kr - li*ki; Ai[tid*n+j] -= lr*ki + li*kr;\n"
        "            }\n"
        "            br[tid] -= lr*br[k] - li*bi[k]; bi[tid] -= lr*bi[k] + li*br[k];\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    int rc0 = 0;\n"
        "    if (tid == 0u) {\n"
        "        for (uint ii = n; ii > 0u; ii--) {\n"
        "            uint i = ii - 1u; float sr = br[i], si = bi[i];\n"
        "            for (uint j = i + 1u; j < n; j++) {\n"
        "                float ar = Ar[i*n+j], ai = Ai[i*n+j];\n"
        "                sr -= ar*xr[j] - ai*xi[j]; si -= ar*xi[j] + ai*xr[j];\n"
        "            }\n"
        "            float dr = Ar[i*n+i], di = Ai[i*n+i];\n"
        "            float dm = fabs(dr) > fabs(di) ? fabs(dr) : fabs(di);\n"
        "            if (dm <= 1.0e-30f || !isfinite(dm)) { rc0 = -1; break; }\n"
        "            float cr = dr/dm, ci = di/dm, den = cr*cr + ci*ci;\n"
        "            float nr = sr/dm, ni = si/dm;\n"
        "            xr[i] = (nr*cr + ni*ci) / den; xi[i] = (ni*cr - nr*ci) / den;\n"
        "            if (!isfinite(xr[i]) || !isfinite(xi[i])) { rc0 = -2; break; }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return simd_broadcast(rc0, 0);\n"
        "}\n"
        "\n"
        "kernel void aero_flutter_stage2(\n"
        "    device const float *M [[buffer(0)]], device const float *C [[buffer(1)]],\n"
        "    device const float *K [[buffer(2)]], device const float *Q0 [[buffer(3)]],\n"
        "    device const float *Q1 [[buffer(4)]], device const float *Q2 [[buffer(5)]],\n"
        "    device const float *Qc [[buffer(6)]], device const float *Qc1 [[buffer(7)]],\n"
        "    device const float *flight [[buffer(8)]], device const float *stage_in [[buffer(9)]],\n"
        "    device float *omega_out [[buffer(10)]], device float *damp_out [[buffer(11)]],\n"
        "    device float *k_out [[buffer(12)]], device float *ck_out [[buffer(13)]],\n"
        "    device float *batch_met [[buffer(14)]], device AeroStat *st [[buffer(15)]],\n"
        "    constant AeroFlutP &p [[buffer(16)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(aero_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    uint nb = p.b1 - p.b0, Nm = p.Nm;\n"
        "    uint m = tgid.x, loc = tgid.y;\n"
        "    if (m >= Nm || loc >= nb) return;\n"
        "    uint b = p.b0 + loc, NN = Nm * Nm;\n"
        "    ulong moff = p.shared_mats != 0u ? 0ul : (ulong)b * NN;\n"
        "    float U = flight[(ulong)b*4u+0u], rho = flight[(ulong)b*4u+1u], bs = flight[(ulong)b*4u+2u];\n"
        "    uint sstr = 2u + 2u * Nm;\n"
        "    device const float *si_p = stage_in + (ulong)loc * sstr;\n"
        "    float w_ref = si_p[0], k0 = si_p[1];\n"
        "    float lr = si_p[2u + m], li = si_p[2u + Nm + m];\n"
        "    float w_floor = 1.0e-3f * w_ref;\n"
        "\n"
        "    threadgroup float sDr[32*32], sDi[32*32], sCe[32*32];\n"
        "    threadgroup float sQr[32], sQi[32], sBr[32], sBi[32], sWr[32], sWi[32];\n"
        "    uint it_used = 0u;\n"
        "    if (rho > 0.0f && li > w_floor) {\n"
        "        float hrb2 = 0.5f * rho * bs * bs, qdyn = 0.5f * rho * U * U, hrub = 0.5f * rho * U * bs;\n"
        "        // Seed eigenvector q\n"
        "        float qv_r = tid < Nm ? cos(float((m+1u)*(tid+1u)) * 1.137f) : 0.0f;\n"
        "        float qv_i = tid < Nm ? sin(float((m+1u)*(tid+2u)) * 0.713f) : 0.0f;\n"
        "        float qn = sqrt(simd_sum(qv_r*qv_r + qv_i*qv_i));\n"
        "        if (tid < Nm) { sQr[tid] = qv_r / qn; sQi[tid] = qv_i / qn; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float F0, G0; aero_theodorsen(k0, F0, G0);\n"
        "        float g0k = k0 > 1.0e-6f ? (G0 / k0) : 0.0f;\n"
        "        float l2r = lr*lr - li*li, l2i = 2.0f*lr*li;\n"
        "        float eps_sh = 1.0e-5f * (w_ref * w_ref + 1.0f);\n"
        "        for (uint iv = 0u; iv < 2u; iv++) {\n"
        "            for (uint i = tid; i < NN; i += 32u) {\n"
        "                float q2v = (p.mat_mask & 8u) != 0u ? Q2[moff+i] : 0.0f;\n"
        "                float q0v = (p.mat_mask & 2u) != 0u ? Q0[moff+i] : 0.0f;\n"
        "                float q1v = (p.mat_mask & 4u) != 0u ? Q1[moff+i] : 0.0f;\n"
        "                float qcv = (p.mat_mask & 16u) != 0u ? Qc[moff+i] : 0.0f;\n"
        "                float qc1v = (p.mat_mask & 32u) != 0u ? Qc1[moff+i] : 0.0f;\n"
        "                float cv = (p.mat_mask & 1u) != 0u ? C[moff+i] : 0.0f;\n"
        "                float me = M[moff+i] - hrb2 * q2v;\n"
        "                float ke = K[moff+i] - qdyn * (q0v + F0*qcv - k0*G0*qc1v);\n"
        "                float ce = cv - hrub * (q1v + F0*qc1v + g0k*qcv);\n"
        "                sDr[i] = l2r*me + lr*ce + ke + ((i / Nm == i % Nm) ? eps_sh : 0.0f);\n"
        "                sDi[i] = l2i*me + li*ce;\n"
        "            }\n"
        "            if (tid < Nm) { sBr[tid] = sQr[tid]; sBi[tid] = sQi[tid]; }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            int rc = clu_solve_sg(sDr, sDi, sBr, sBi, sWr, sWi, Nm, tid);\n"
        "            if (simd_min(rc) != 0) break;\n"
        "            float wrv = tid < Nm ? sWr[tid] : 0.0f, wiv = tid < Nm ? sWi[tid] : 0.0f;\n"
        "            float wn = sqrt(simd_sum(wrv*wrv + wiv*wiv));\n"
        "            if (!(wn > 0.0f) || !isfinite(wn)) break;\n"
        "            if (tid < Nm) { sQr[tid] = wrv / wn; sQi[tid] = wiv / wn; }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float best_lr = lr, best_li = li;\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            float km = (li * bs) / U; if (km < 1.0e-6f) km = 1.0e-6f;\n"
        "            float Fk, Gk; aero_theodorsen(km, Fk, Gk);\n"
        "            float gkk = Gk / km;\n"
        "            l2r = lr*lr - li*li; l2i = 2.0f*lr*li;\n"
        "            for (uint i = tid; i < NN; i += 32u) {\n"
        "                float q2v = (p.mat_mask & 8u) != 0u ? Q2[moff+i] : 0.0f;\n"
        "                float q0v = (p.mat_mask & 2u) != 0u ? Q0[moff+i] : 0.0f;\n"
        "                float q1v = (p.mat_mask & 4u) != 0u ? Q1[moff+i] : 0.0f;\n"
        "                float qcv = (p.mat_mask & 16u) != 0u ? Qc[moff+i] : 0.0f;\n"
        "                float qc1v = (p.mat_mask & 32u) != 0u ? Qc1[moff+i] : 0.0f;\n"
        "                float cv = (p.mat_mask & 1u) != 0u ? C[moff+i] : 0.0f;\n"
        "                float me = M[moff+i] - hrb2 * q2v;\n"
        "                float ke = K[moff+i] - qdyn * (q0v + Fk*qcv - km*Gk*qc1v);\n"
        "                float ce = cv - hrub * (q1v + Fk*qc1v + gkk*qcv);\n"
        "                sDr[i] = l2r*me + lr*ce + ke;\n"
        "                sDi[i] = l2i*me + li*ce;\n"
        "                sCe[i] = ce;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < Nm) {\n"
        "                float sr = 0.0f, si = 0.0f;\n"
        "                for (uint j = 0u; j < Nm; j++) {\n"
        "                    float q2v = (p.mat_mask & 8u) != 0u ? Q2[moff + tid*Nm + j] : 0.0f;\n"
        "                    float me = M[moff + tid*Nm + j] - hrb2 * q2v;\n"
        "                    float dpr = 2.0f * lr * me + sCe[tid*Nm+j], dpi = 2.0f * li * me;\n"
        "                    sr += dpr*sQr[j] - dpi*sQi[j]; si += dpr*sQi[j] + dpi*sQr[j];\n"
        "                }\n"
        "                sBr[tid] = sr; sBi[tid] = si;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            int rc = clu_solve_sg(sDr, sDi, sBr, sBi, sWr, sWi, Nm, tid);\n"
        "            if (simd_min(rc) != 0) break;\n"
        "            float hr_l = tid < Nm ? (sQr[tid]*sWr[tid] + sQi[tid]*sWi[tid]) : 0.0f;\n"
        "            float hi_l = tid < Nm ? (sQr[tid]*sWi[tid] - sQi[tid]*sWr[tid]) : 0.0f;\n"
        "            float hr = simd_sum(hr_l), hi = simd_sum(hi_l);\n"
        "            float hm = fabs(hr) > fabs(hi) ? fabs(hr) : fabs(hi);\n"
        "            if (!(hm > 1.0e-20f) || !isfinite(hm)) break;\n"
        "            float shr = hr/hm, shi = hi/hm, den = (shr*shr + shi*shi)*hm;\n"
        "            float dlr = -shr/den, dli = shi/den;\n"
        "            float lmag = hypot_safe(lr, li) + 1.0e-6f, dmag = hypot_safe(dlr, dli);\n"
        "            if (dmag > 0.35f * lmag) { float sd = (0.35f * lmag) / dmag; dlr *= sd; dli *= sd; }\n"
        "            float nlr = lr + dlr, nli = li + dli;\n"
        "            if (!isfinite(nlr) || !isfinite(nli) || nli < w_floor) break;\n"
        "            lr = nlr; li = nli; best_lr = lr; best_li = li;\n"
        "            float wrv = tid < Nm ? sWr[tid] : 0.0f, wiv = tid < Nm ? sWi[tid] : 0.0f;\n"
        "            float wn = sqrt(simd_sum(wrv*wrv + wiv*wiv));\n"
        "            if (wn > 0.0f && isfinite(wn) && tid < Nm) { sQr[tid] = wrv/wn; sQi[tid] = wiv/wn; }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            it_used = it + 1u;\n"
        "            float kn = (li * bs) / U;\n"
        "            if (dmag <= p.tol * (1.0f + lmag) && fabs(kn - km) <= p.tol * (1.0f + km)) break;\n"
        "        }\n"
        "        lr = best_lr; li = best_li;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float km = (li * bs) / U;\n"
        "        float Fk, Gk; aero_theodorsen(km, Fk, Gk);\n"
        "        float gm = (2.0f * lr) / (li > w_floor ? li : w_floor);\n"
        "        ulong oidx = (ulong)b * Nm + m;\n"
        "        omega_out[oidx] = li; damp_out[oidx] = gm;\n"
        "        if (!isfinite(li) || !isfinite(gm)) aero_set_flag(st, AERO_ST_NONFINITE);\n"
        "        if ((p.out_mask & 1u) != 0u) k_out[oidx] = km;\n"
        "        if ((p.out_mask & 2u) != 0u) { ck_out[oidx*2u+0u] = Fk; ck_out[oidx*2u+1u] = Gk; }\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_used, memory_order_relaxed);\n"
        "        if (p.need_met != 0u) {\n"
        "            ulong midx = (ulong)loc * Nm + m;\n"
        "            batch_met[midx*5u+0u] = li; batch_met[midx*5u+1u] = gm;\n"
        "            batch_met[midx*5u+2u] = fabs(li); batch_met[midx*5u+3u] = (li != 0.0f ? 1.0f : 0.0f);\n"
        "            batch_met[midx*5u+4u] = fabs(li);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void aero_flutter_summary(\n"
        "    device const float *flight [[buffer(0)]], device const float *omega_out [[buffer(1)]],\n"
        "    device const float *damp_out [[buffer(2)]], device float *flutter_out [[buffer(3)]],\n"
        "    device AeroStat *st [[buffer(4)]], constant AeroFlutP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (aero_has_err(st)) return;\n"
        "    uint ns = p.n_speeds == 0u ? 1u : p.n_speeds;\n"
        "    uint B = p.b1 - p.b0;\n"
        "    uint n_sweeps = B / ns;\n"
        "    if (gid >= n_sweeps) return;\n"
        "    uint Nm = p.Nm;\n"
        "    if (ns == 1u) {\n"
        "        uint b = p.b0 + gid;\n"
        "        float gmax = damp_out[(ulong)b * Nm]; uint cm = 0u;\n"
        "        for (uint m = 1u; m < Nm; m++) {\n"
        "            float gv = damp_out[(ulong)b * Nm + m];\n"
        "            if (gv > gmax) { gmax = gv; cm = m; }\n"
        "        }\n"
        "        if (gmax > 0.0f) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        if ((p.out_mask & 4u) != 0u) {\n"
        "            float U = flight[(ulong)b*4u+0u], bs = flight[(ulong)b*4u+2u];\n"
        "            float omc = omega_out[(ulong)b * Nm + cm];\n"
        "            flutter_out[(ulong)b*4u+0u] = gmax; flutter_out[(ulong)b*4u+1u] = omc;\n"
        "            flutter_out[(ulong)b*4u+2u] = (omc * bs) / U; flutter_out[(ulong)b*4u+3u] = float(cm);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    uint b_base = p.b0 + gid * ns;\n"
        "    float uf = -1.0f, omf = 0.0f, kf = 0.0f, cmf = -1.0f;\n"
        "    for (uint i = 0u; i < ns; i++) {\n"
        "        uint bi = b_base + i;\n"
        "        bool un = false;\n"
        "        for (uint m = 0u; m < Nm; m++) if (damp_out[(ulong)bi * Nm + m] > 0.0f) un = true;\n"
        "        if (un) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    if ((p.out_mask & 4u) == 0u) return;\n"
        "    for (uint i = 1u; i < ns && uf < 0.0f; i++) {\n"
        "        uint b0 = b_base + i - 1u, b1 = b_base + i;\n"
        "        float u0 = flight[(ulong)b0*4u+0u], u1 = flight[(ulong)b1*4u+0u], bs = flight[(ulong)b1*4u+2u];\n"
        "        for (uint m = 0u; m < Nm; m++) {\n"
        "            float g0 = damp_out[(ulong)b0*Nm+m], g1 = damp_out[(ulong)b1*Nm+m];\n"
        "            if (g0 < 0.0f && g1 >= 0.0f && (g1 - g0) > 1.0e-12f) {\n"
        "                float t = (-g0) / (g1 - g0);\n"
        "                float cu = u0 + t * (u1 - u0);\n"
        "                if (uf < 0.0f || cu < uf) {\n"
        "                    uf = cu;\n"
        "                    float o0 = omega_out[(ulong)b0*Nm+m], o1 = omega_out[(ulong)b1*Nm+m];\n"
        "                    omf = o0 + t * (o1 - o0); kf = (omf * bs) / uf; cmf = float(m);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint sw_idx = b_base / ns;\n"
        "    flutter_out[(ulong)sw_idx*4u+0u] = uf; flutter_out[(ulong)sw_idx*4u+1u] = omf;\n"
        "    flutter_out[(ulong)sw_idx*4u+2u] = kf; flutter_out[(ulong)sw_idx*4u+3u] = cmf;\n"
        "}\n"
        "\n"
        "// ---- Batch Metric Reduction & 48-Byte Summary Writer ----\n"
        "kernel void aero_reduce_batch_met(\n"
        "    device const float *met [[buffer(0)]], device AeroStat *st [[buffer(1)]],\n"
        "    constant uint &n [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    float tot = 0.0f, aux = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 32u) {\n"
        "        tot += met[i*5u+0u]; aux += met[i*5u+1u];\n"
        "        float qsc = met[i*5u+2u], qss = met[i*5u+3u], qpk = met[i*5u+4u];\n"
        "        if (qsc > 0.0f) {\n"
        "            if (sc == 0.0f) { sc = qsc; ss = qss; }\n"
        "            else if (qsc >= sc) { float r = sc/qsc; ss = qss + ss*(r*r); sc = qsc; }\n"
        "            else { float r = qsc/sc; ss += qss*(r*r); }\n"
        "        }\n"
        "        if (qpk > pk) pk = qpk;\n"
        "    }\n"
        "    tot = simd_sum(tot); aux = simd_sum(aux); pk = simd_max(pk);\n"
        "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_xor(sc, off), oss = simd_shuffle_xor(ss, off);\n"
        "        if (osc > 0.0f) {\n"
        "            if (sc == 0.0f) { sc = osc; ss = oss; }\n"
        "            else if (osc >= sc) { float r = sc/osc; ss = oss + ss*(r*r); sc = osc; }\n"
        "            else { float r = osc/sc; ss += oss*(r*r); }\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total = tot; st->aux = aux; st->ssq.sc = sc; st->ssq.ss = ss; st->peak = pk;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void aero_write_summary(\n"
        "    device AeroStat *st [[buffer(0)]], device uint *summary [[buffer(1)]],\n"
        "    constant uint &item_cnt [[buffer(2)]]) {\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float code = (fl & AERO_ST_MEMORY) != 0u ? 3.0f\n"
        "               : ((fl & AERO_ST_NONFINITE) != 0u ? 1.0f\n"
        "               : ((fl & AERO_ST_RANGE) != 0u ? 2.0f : 0.0f));\n"
        "    summary[0] = as_type<uint>(st->total);\n"
        "    summary[1] = as_type<uint>(st->aux);\n"
        "    summary[2] = as_type<uint>(st->peak);\n"
        "    summary[3] = as_type<uint>(code);\n"
        "    summary[4] = item_cnt;\n"
        "    summary[5] = atomic_load_explicit(&st->counts[1], memory_order_relaxed);\n"
        "    summary[6] = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "    summary[7] = atomic_load_explicit(&st->counts[3], memory_order_relaxed);\n"
        "    summary[8] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    summary[9] = as_type<uint>(st->ssq.sc);\n"
        "    summary[10] = as_type<uint>(st->ssq.ss);\n"
        "    summary[11] = fl;\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Pipeline Cache & MTLSharedEvent Scratch Pool
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_VLM_VAL,
    K_VLM_ASM,
    K_VLM_RHS,
    K_LU_PANEL32,
    K_LU_SWAP_TRSM32,
    K_LU_GEMM32,
    K_LU_SOLVE_RHS,
    K_VLM_POST,
    K_P2D_VAL_GEOM,
    K_P2D_ASM,
    K_P2D_FACTOR,
    K_P2D_FUSED,
    K_P2D_SOLVE_POST,
    K_BL_MARCH,
    K_LL_INIT_S,
    K_LL_SOLVE_M64,
    K_LL_SOLVE_M256,
    K_BEMT_VAL_BLADE,
    K_BEMT_SOLVE,
    K_FLUT_S1,
    K_FLUT_S2,
    K_FLUT_SUM,
    K_REDUCE_BATCH_MET,
    K_WRITE_SUMMARY,
    K_COUNT
};

static const char *const k_names[K_COUNT] = {
    "aero_zero_u32",       "aero_vlm_validate",    "aero_vlm_asm",
    "aero_vlm_rhs",        "aero_lu_panel32",      "aero_lu_swap_trsm32",
    "aero_lu_gemm32",      "aero_lu_solve_rhs",    "aero_vlm_post",
    "aero_p2d_val_geom",   "aero_p2d_asm",         "aero_p2d_factor",
    "aero_p2d_fused",      "aero_p2d_solve_post",  "aero_bl_march",        "aero_ll_init_s",
    "aero_ll_solve_m64",   "aero_ll_solve_m256",   "aero_bemt_val_blade",
    "aero_bemt_solve",     "aero_flutter_stage1",  "aero_flutter_stage2",
    "aero_flutter_summary","aero_reduce_batch_met","aero_write_summary",
};

typedef struct aero_gpu_cache {
    uint64_t dev_id;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct aero_gpu_cache *next;
} aero_gpu_cache;

static pthread_mutex_t g_aero_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static aero_gpu_cache *g_aero_caches = NULL;

static aero_gpu_cache *get_aero_cache(id<MTLDevice> dev, char *msg, size_t sz)
{
    uint64_t did = dev.registryID;
    pthread_mutex_lock(&g_aero_cache_lock);
    for (aero_gpu_cache *c = g_aero_caches; c != NULL; c = c->next) {
        if (c->dev_id == did) {
            pthread_mutex_unlock(&g_aero_cache_lock);
            return c;
        }
    }
    pthread_mutex_unlock(&g_aero_cache_lock);

    @autoreleasepool {
        NSString *src = [NSString
            stringWithFormat:@"%@\n%@\n%@", aero_metal_source_part1(),
                             aero_metal_source_part2(),
                             aero_metal_source_part3()];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            set_msg(msg, sz,
                    err ? err.localizedDescription.UTF8String
                        : "failed to compile aero Metal shaders");
            return NULL;
        }
        aero_gpu_cache *nc =
            (aero_gpu_cache *)calloc(1u, sizeof(aero_gpu_cache));
        if (nc == NULL) {
            set_msg(msg, sz, "out of memory creating aero pipeline cache");
            return NULL;
        }
        nc->dev_id = did;
        for (int i = 0; i < K_COUNT; i++) {
            NSString *fn_name = [NSString stringWithUTF8String:k_names[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
            if (fn == nil) {
                set_msg(msg, sz, "missing aero Metal kernel function");
                for (int j = 0; j < i; j++) nc->pso[j] = nil;
                free(nc);
                return NULL;
            }
            nc->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (nc->pso[i] == nil) {
                set_msg(msg, sz,
                        err ? err.localizedDescription.UTF8String
                            : "failed to create aero compute PSO");
                for (int j = 0; j < i; j++) nc->pso[j] = nil;
                free(nc);
                return NULL;
            }
        }
        pthread_mutex_lock(&g_aero_cache_lock);
        for (aero_gpu_cache *c = g_aero_caches; c != NULL; c = c->next) {
            if (c->dev_id == did) {
                pthread_mutex_unlock(&g_aero_cache_lock);
                for (int j = 0; j < K_COUNT; j++) nc->pso[j] = nil;
                free(nc);
                return c;
            }
        }
        nc->next = g_aero_caches;
        g_aero_caches = nc;
        pthread_mutex_unlock(&g_aero_cache_lock);
        return nc;
    }
}

static inline int pso_fits_sg32(const aero_gpu_cache *c, int k, uint32_t tg)
{
    id<MTLComputePipelineState> p = c->pso[k];
    return p != nil && p.threadExecutionWidth == 32u &&
           p.maxTotalThreadsPerThreadgroup >= tg;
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
    SC_DUMMY,
    SC_PRIV_COUNT
};
enum { SH_STAT = 0, SH_A, SH_LU, SH_T, SH_IPIV, SH_COUNT };

typedef struct aero_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} aero_need;

@interface BmAeroScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmAeroScratch
@end

static int sc_prepare(BmAeroScratch *sc, id<MTLDevice> dev,
                      const aero_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t nb = need->priv[i];
        if (nb > (size_t)UINT32_MAX) return 0;
        if (nb > AERO_SCRATCH_MAX_TOTAL - total) return 0;
        total += nb;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t nb = need->sh[i];
        if (nb > (size_t)UINT32_MAX) return 0;
        if (nb > AERO_SCRATCH_MAX_TOTAL - total) return 0;
        total += nb;
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t nb = need->priv[i];
        if (nb == 0u) continue;
        if (sc->_priv[i] == nil || sc->_priv[i].length < nb) {
            size_t cap = nb < 256u ? 256u : nb;
            id<MTLBuffer> b =
                [dev newBufferWithLength:cap
                                 options:MTLResourceStorageModePrivate];
            if (b == nil) return 0;
            sc->_priv[i] = b;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t nb = need->sh[i];
        if (nb == 0u) continue;
        if (sc->_sh[i] == nil || sc->_sh[i].length < nb) {
            size_t cap = nb < 256u ? 256u : nb;
            id<MTLBuffer> b =
                [dev newBufferWithLength:cap
                                 options:MTLResourceStorageModeShared];
            if (b == nil) return 0;
            sc->_sh[i] = b;
        }
    }
    return 1;
}

@interface BmAeroScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmAeroScratch *> *_slots;
}
- (BmAeroScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmAeroScratch *)sc;
@end

@implementation BmAeroScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmAeroScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = 0u; i < _slots.count; i++) {
        BmAeroScratch *sc = _slots[i];
        if (sc.doneEvent.signaledValue >= sc.doneSig) {
            [_slots removeObjectAtIndex:i];
            pthread_mutex_unlock(&_lock);
            return sc;
        }
    }
    pthread_mutex_unlock(&_lock);
    BmAeroScratch *nc = [[BmAeroScratch alloc] init];
    if (nc == nil) return nil;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    nc.doneEvent = ev;
    nc.doneSig = 0ull;
    return nc;
}
- (void)recycle:(BmAeroScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < AERO_POOL_KEEP) {
        [_slots addObject:sc];
    } else {
        for (NSUInteger i = 0u; i < _slots.count; i++) {
            if (_slots[i].doneEvent.signaledValue >= _slots[i].doneSig) {
                _slots[i] = sc;
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

static bm_status wait_cb_spin(id<MTLCommandBuffer> cb, BmAeroScratch *sc,
                              int want_gpu_ns, double *gpu_ns_out)
{
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    if (want_gpu_ns) {
        [cb waitUntilCompleted];
        if (gpu_ns_out != NULL) {
            double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1.0e9;
            *gpu_ns_out = dt > 0.0 ? dt : 0.0;
        }
    } else {
        uint64_t t0 = bm_cpu_now_ns();
        while (sc.doneEvent.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Shape-Keyed Adaptive HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    HOP_VLM = 0,
    HOP_P2D = 1,
    HOP_BL = 2,
    HOP_LL = 3,
    HOP_BEMT = 4,
    HOP_FLUT = 5,
    HOP_COUNT = 6
};
#define AERO_HETERO_SLOTS 8u

typedef struct aero_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
    double frac;
} aero_hetero_track;

struct bm_gpu_aero {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    aero_gpu_cache *cache;
    BmAeroScratchPool *pool;
    bm_gpu_lapack *lapack;
    bm_aero_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    aero_hetero_track tracks[HOP_COUNT][AERO_HETERO_SLOTS];
    uint32_t next_evict[HOP_COUNT];
};

static bm_gpu_lapack *aero_get_lapack(bm_gpu_aero *ctx)
{
    pthread_mutex_lock(&ctx->cal_lock);
    bm_gpu_lapack *lp = ctx->lapack;
    if (lp == NULL) {
        if (bm_gpu_lapack_create((__bridge void *)ctx->dev,
                                 (__bridge void *)ctx->queue, BM_LAPACK_HETERO,
                                 &lp, NULL, 0u) == BM_OK) {
            ctx->lapack = lp;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return lp;
}

static inline uint64_t aero_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static aero_hetero_track *hetero_find_locked(bm_gpu_aero *ctx, uint32_t op,
                                             uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < AERO_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % AERO_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    aero_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_aero *ctx, uint32_t op, uint64_t key,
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
    aero_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
    } else if (c == AERO_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (AERO_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (tr->split_wall_ns <= 0.0) {
            f = (f <= 0.0) ? 1.0 : 0.0;
        } else if (f <= 0.0) {
            f = AERO_HETERO_MIN_FRAC;
        } else if (f >= 1.0) {
            f = 0.85;
        }
    } else if ((c & (AERO_HETERO_WINDOW - 1u)) == AERO_HETERO_ALONE_TICK) {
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

static void hetero_record(bm_gpu_aero *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    aero_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
                               : (1.0 - AERO_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     AERO_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - AERO_HETERO_HYSTERESIS)) {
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
                               : (1.0 - AERO_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     AERO_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - AERO_HETERO_HYSTERESIS)) {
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
    double oh = (double)AERO_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns + 0.7 * oh;
        if (wall_ns > c_ns * 1.05 && wall_ns > eff_g) eff_g = wall_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * AERO_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * AERO_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - AERO_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           AERO_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * AERO_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * AERO_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - AERO_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           AERO_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < AERO_HETERO_MIN_FRAC) nf = AERO_HETERO_MIN_FRAC;
        if (nf > AERO_HETERO_MAX_FRAC) nf = AERO_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - AERO_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - AERO_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= AERO_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static inline void bind_buf_or_dummy(id<MTLComputeCommandEncoder> enc,
                                     bm_aero_buf b, id<MTLBuffer> dummy,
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

bm_status bm_gpu_aero_create(void *device, void *queue, bm_aero_mode mode,
                             bm_gpu_aero **out, char *message,
                             size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (device == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid device or aero mode");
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
    aero_gpu_cache *cache = get_aero_cache(dev, message, message_size);
    if (cache == NULL) return BM_ERR_METAL;

    BmAeroScratchPool *pool = [[BmAeroScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory creating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_aero *ctx = (bm_gpu_aero *)calloc(1u, sizeof(bm_gpu_aero));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating aero context");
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

void bm_gpu_aero_free(bm_gpu_aero *ctx)
{
    if (ctx == NULL) return;
    if (ctx->lapack != NULL) {
        bm_gpu_lapack_free(ctx->lapack);
        ctx->lapack = NULL;
    }
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_aero_set_split(bm_gpu_aero *ctx, float gpu_frac)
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
// PILLAR 1 GPU & HETERO: 3D Horseshoe Vortex-Lattice Method (VLM)
// ===========================================================================

static bm_status validate_vlm_bufs(
    bm_gpu_aero *ctx, bm_aero_buf v1, bm_aero_buf v2, bm_aero_buf cp,
    bm_aero_buf nrm, bm_aero_buf area, bm_aero_buf cond, bm_aero_buf gamma_out,
    bm_aero_buf dcp_out, bm_aero_buf coeffs_out, bm_aero_buf aic_out,
    bm_aero_buf summary, const bm_aero_vlm_params *params, int *any_priv_out)
{
    bm_status st = bm_aero_vlm_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t N = params->n_panels, C = params->n_conds;
    const size_t sz_n3 = (size_t)(N * 3ull * 4ull);
    const size_t sz_n = (size_t)(N * 4ull);
    const size_t sz_c6 = (size_t)(C * 6ull * 4ull);
    const size_t sz_cn = (size_t)(C * N * 4ull);
    const size_t sz_c8 = (size_t)(C * 8ull * 4ull);
    const size_t sz_nn = (size_t)(N * N * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)v1.buf, v1.off, sz_n3) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)v2.buf, v2.off, sz_n3) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cp.buf, cp.off, sz_n3) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)nrm.buf, nrm.off, sz_n3) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)area.buf, area.off, sz_n) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cond.buf, cond.off, sz_c6) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)gamma_out.buf, gamma_out.off, sz_cn) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)coeffs_out.buf, coeffs_out.off, sz_c8)) {
        return BM_ERR_ARG;
    }
    if (dcp_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)dcp_out.buf, dcp_out.off, sz_cn)) {
        return BM_ERR_ARG;
    }
    if (aic_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)aic_out.buf, aic_out.off, sz_nn)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, AERO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    aero_mtl_range ins[6] = {
        {(__bridge id<MTLBuffer>)v1.buf, v1.off, sz_n3},
        {(__bridge id<MTLBuffer>)v2.buf, v2.off, sz_n3},
        {(__bridge id<MTLBuffer>)cp.buf, cp.off, sz_n3},
        {(__bridge id<MTLBuffer>)nrm.buf, nrm.off, sz_n3},
        {(__bridge id<MTLBuffer>)area.buf, area.off, sz_n},
        {(__bridge id<MTLBuffer>)cond.buf, cond.off, sz_c6},
    };
    aero_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)gamma_out.buf, gamma_out.off, sz_cn},
        {(__bridge id<MTLBuffer>)dcp_out.buf, dcp_out.off, dcp_out.buf ? sz_cn : 0u},
        {(__bridge id<MTLBuffer>)coeffs_out.buf, coeffs_out.off, sz_c8},
        {(__bridge id<MTLBuffer>)aic_out.buf, aic_out.off, aic_out.buf ? sz_nn : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? AERO_SUM_BYTES : 0u},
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

static bm_status vlm_encode_core(
    bm_gpu_aero *ctx, id<MTLCommandBuffer> cb, BmAeroScratch *sc,
    bm_aero_buf v1, bm_aero_buf v2, bm_aero_buf cp, bm_aero_buf nrm,
    bm_aero_buf area, bm_aero_buf cond, bm_aero_buf gamma_out,
    bm_aero_buf dcp_out, bm_aero_buf coeffs_out, bm_aero_buf aic_out,
    bm_aero_buf summary, const bm_aero_vlm_params *params, uint32_t c0,
    uint32_t c1, int need_metrics)
{
    if (c0 >= c1) return BM_OK;
    const uint32_t N = params->n_panels, nc = c1 - c0;
    if (!pso_fits_sg32(ctx->cache, K_VLM_VAL, 128u) ||
        !pso_fits_sg32(ctx->cache, K_VLM_ASM, 256u) ||
        !pso_fits_sg32(ctx->cache, K_LU_PANEL32, 128u) ||
        !pso_fits_sg32(ctx->cache, K_LU_SWAP_TRSM32, 32u) ||
        !pso_fits_sg32(ctx->cache, K_LU_GEMM32, 128u) ||
        !pso_fits_sg32(ctx->cache, K_VLM_POST, 128u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    const size_t sz_nn = (size_t)N * N * sizeof(float);
    const size_t sz_nc = (size_t)N * nc * sizeof(float);
    aero_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = sz_nn;                        // A
    need.priv[SC_1] = sz_nn;                        // LU
    need.priv[SC_2] = sz_nn;                        // T
    need.priv[SC_3] = sz_nc;                        // rhs
    need.priv[SC_4] = sz_nc;                        // X
    need.priv[SC_5] = (size_t)N * sizeof(uint32_t); // ipiv
    need.priv[SC_6] = (size_t)nc * 5u * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(AeroStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t stat_words = (uint32_t)(sizeof(AeroStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_words length:sizeof stat_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(stat_words, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(stat_words, 1, 1)];

    const float rc = params->core_rad == 0.0f ? 1.0e-5f : params->core_rad;
    AeroVlmP vp;
    memset(&vp, 0, sizeof vp);
    vp.N = N;
    vp.C = params->n_conds;
    vp.c0 = c0;
    vp.c1 = c1;
    vp.r0 = 0u;
    vp.r1 = N;
    vp.has_dcp = dcp_out.buf != NULL ? 1u : 0u;
    vp.has_aic = aic_out.buf != NULL ? 1u : 0u;
    vp.has_sum = summary.buf != NULL ? 1u : 0u;
    vp.need_met = (need_metrics || summary.buf != NULL) ? 1u : 0u;
    vp.s_ref = params->s_ref;
    vp.b_ref = params->b_ref;
    vp.c_ref = params->c_ref;
    vp.x_ref = params->x_ref;
    vp.y_ref = params->y_ref;
    vp.z_ref = params->z_ref;
    vp.eps2 = fmaxf(rc * rc, 1.0e-20f);

    uint32_t vthr = N > params->n_conds ? N : params->n_conds;
    if (vthr > 65536u) vthr = 65536u;
    [enc setComputePipelineState:ctx->cache->pso[K_VLM_VAL]];
    bind_buf_or_dummy(enc, v1, dummy, 0);
    bind_buf_or_dummy(enc, v2, dummy, 1);
    bind_buf_or_dummy(enc, cp, dummy, 2);
    bind_buf_or_dummy(enc, nrm, dummy, 3);
    bind_buf_or_dummy(enc, area, dummy, 4);
    bind_buf_or_dummy(enc, cond, dummy, 5);
    [enc setBuffer:st_buf offset:0u atIndex:6];
    [enc setBytes:&vp length:sizeof vp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vthr, 128u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_VLM_ASM]];
    bind_buf_or_dummy(enc, v1, dummy, 0);
    bind_buf_or_dummy(enc, v2, dummy, 1);
    bind_buf_or_dummy(enc, cp, dummy, 2);
    bind_buf_or_dummy(enc, nrm, dummy, 3);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:6];
    bind_buf_or_dummy(enc, aic_out, dummy, 7);
    [enc setBuffer:st_buf offset:0u atIndex:8];
    [enc setBytes:&vp length:sizeof vp atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 16u), div_up(N, 16u), 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    // Blocked LU factorization (NB = 32)
    for (uint32_t k = 0u; k < N; k += 32u) {
        uint32_t nb = (N - k) < 32u ? (N - k) : 32u;
        AeroLuStepP ls = {N, nc, k, nb};
        [enc setComputePipelineState:ctx->cache->pso[K_LU_PANEL32]];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
        [enc setBuffer:st_buf offset:0u atIndex:2];
        [enc setBytes:&ls length:sizeof ls atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (k > 0u || k + nb < N) {
            [enc setComputePipelineState:ctx->cache->pso[K_LU_SWAP_TRSM32]];
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
            [enc setBuffer:st_buf offset:0u atIndex:2];
            [enc setBytes:&ls length:sizeof ls atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 32u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (k + nb < N) {
            uint32_t rem = N - (k + nb);
            [enc setComputePipelineState:ctx->cache->pso[K_LU_GEMM32]];
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
            [enc setBuffer:st_buf offset:0u atIndex:1];
            [enc setBytes:&ls length:sizeof ls atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(rem, 32u), div_up(rem, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // RHS + LU solve + VLM post-process (coalesced [nc x N] layout, 1 simdgroup/cond)
    [enc setComputePipelineState:ctx->cache->pso[K_VLM_RHS]];
    bind_buf_or_dummy(enc, cp, dummy, 0);
    bind_buf_or_dummy(enc, nrm, dummy, 1);
    bind_buf_or_dummy(enc, cond, dummy, 2);
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:4];
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&vp length:sizeof vp atIndex:6];
    [enc dispatchThreads:MTLSizeMake(N, nc, 1)
        threadsPerThreadgroup:MTLSizeMake(N < 16u ? N : 16u, nc < 16u ? nc : 16u, 1)];

    AeroLuStepP ls_sol = {N, nc, 0u, 0u};
    [enc setComputePipelineState:ctx->cache->pso[K_LU_SOLVE_RHS]];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:2];
    [enc setBuffer:st_buf offset:0u atIndex:3];
    [enc setBytes:&ls_sol length:sizeof ls_sol atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(nc, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_VLM_POST]];
    bind_buf_or_dummy(enc, v1, dummy, 0);
    bind_buf_or_dummy(enc, v2, dummy, 1);
    bind_buf_or_dummy(enc, nrm, dummy, 2);
    bind_buf_or_dummy(enc, area, dummy, 3);
    bind_buf_or_dummy(enc, cond, dummy, 4);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:8];
    bind_buf_or_dummy(enc, gamma_out, dummy, 9);
    bind_buf_or_dummy(enc, dcp_out, dummy, 10);
    bind_buf_or_dummy(enc, coeffs_out, dummy, 11);
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:12];
    [enc setBuffer:st_buf offset:0u atIndex:13];
    [enc setBytes:&vp length:sizeof vp atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(nc, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (vp.need_met != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nc length:sizeof nc atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&nc length:sizeof nc atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_aero_vlm_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf v1_xyz, bm_aero_buf v2_xyz,
    bm_aero_buf cp_xyz, bm_aero_buf nrm_xyz, bm_aero_buf area, bm_aero_buf cond,
    bm_aero_buf gamma_out, bm_aero_buf dcp_out, bm_aero_buf coeffs_out,
    bm_aero_buf aic_out, bm_aero_buf summary, const bm_aero_vlm_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_vlm_bufs(
        ctx, v1_xyz, v2_xyz, cp_xyz, nrm_xyz, area, cond, gamma_out, dcp_out,
        coeffs_out, aic_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = vlm_encode_core(ctx, mcb, sc, v1_xyz, v2_xyz, cp_xyz, nrm_xyz, area,
                         cond, gamma_out, dcp_out, coeffs_out, aic_out, summary,
                         params, 0u, params->n_conds, summary.buf != NULL);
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

bm_status bm_gpu_aero_vlm_f32(bm_gpu_aero *ctx, bm_aero_buf v1_xyz,
                              bm_aero_buf v2_xyz, bm_aero_buf cp_xyz,
                              bm_aero_buf nrm_xyz, bm_aero_buf area,
                              bm_aero_buf cond, bm_aero_buf gamma_out,
                              bm_aero_buf dcp_out, bm_aero_buf coeffs_out,
                              bm_aero_buf aic_out,
                              const bm_aero_vlm_params *params,
                              bm_aero_info *info)
{
    int any_priv = 0;
    bm_aero_buf null_buf = {NULL, 0u};
    bm_status st = validate_vlm_bufs(
        ctx, v1_xyz, v2_xyz, cp_xyz, nrm_xyz, area, cond, gamma_out, dcp_out,
        coeffs_out, aic_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_AERO_CPU || ctx->mode == BM_AERO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_aero_mode eff = ctx->mode;
    if (eff == BM_AERO_AUTO) {
        eff = any_priv ? BM_AERO_GPU
                       : (params->n_panels >= 256u ? BM_AERO_HETERO : BM_AERO_CPU);
    }
    if (eff == BM_AERO_CPU) {
        return bm_cpu_aero_vlm_f32(
            shared_f32_ro(v1_xyz), shared_f32_ro(v2_xyz), shared_f32_ro(cp_xyz),
            shared_f32_ro(nrm_xyz), shared_f32_ro(area), shared_f32_ro(cond),
            shared_f32_rw(gamma_out), shared_f32_rw(dcp_out),
            shared_f32_rw(coeffs_out), shared_f32_rw(aic_out), params, info);
    }

    const uint32_t N = params->n_panels, C = params->n_conds;
    if (eff == BM_AERO_GPU) {
        BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        st = vlm_encode_core(ctx, cb, sc, v1_xyz, v2_xyz, cp_xyz, nrm_xyz, area,
                             cond, gamma_out, dcp_out, coeffs_out, aic_out,
                             null_buf, params, 0u, C, info != NULL);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, info != NULL, &gpu_ns);
        AeroStatHost sh = *(const AeroStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        if (wst != BM_OK) return wst;
        st = flags_to_status(sh.status_flags);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = C;
            info->counts[0] = N;
            info->counts[1] = C;
            info->total_value = (double)sh.total;
            info->aux_value = (double)sh.aux;
            info->output_rms =
                merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, 0.0, 0.0, (size_t)C * N);
            info->output_peak = (double)sh.peak;
            info->gpu_ns = gpu_ns;
        }
        return st;
    }

    // Whole-Machine HETERO VLM:
    // 1. Validate inputs on CPU (strict NONFINITE > RANGE before output writes).
    // 2. Concurrent GPU [0, r_split) + 10-core NEON4 CPU [r_split, N) assembly
    //    into unified shared memory (adaptive split calibrated on assembly wall time).
    // 3. Baremetal SME2 LU factorization (bm_cpu_sgetrf) at 3.92 TF.
    // 4. Baremetal SME2 multi-RHS solve + Trefftz/residual GEMMs (or split if override).
    st = bm_aero_cpu_vlm_validate(
        shared_f32_ro(v1_xyz), shared_f32_ro(v2_xyz), shared_f32_ro(cp_xyz),
        shared_f32_ro(nrm_xyz), shared_f32_ro(area), shared_f32_ro(cond), N, C);
    if (st != BM_OK) return st;

    int is_probe = 0, has_ov = 0;
    const double init_frac = 0.65;
    uint64_t key = aero_shape_key(HOP_VLM, N, C, dcp_out.buf != NULL,
                                  aic_out.buf != NULL);
    double frac =
        hetero_choose_frac(ctx, HOP_VLM, key, init_frac, &is_probe, &has_ov);
    if (frac <= 0.0 && !has_ov) {
        // CPU-only assembly probe + SME2 LU/solve
        const size_t sz_nn = (size_t)N * N * sizeof(float);
        BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        aero_need need;
        memset(&need, 0, sizeof need);
        need.sh[SH_A] = sz_nn;
        need.sh[SH_LU] = sz_nn;
        need.sh[SH_T] = sz_nn;
        need.sh[SH_IPIV] = (size_t)N * sizeof(uint32_t);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        float *A_p = (float *)sc->_sh[SH_A].contents;
        float *LU_p = (float *)sc->_sh[SH_LU].contents;
        float *T_p = (float *)sc->_sh[SH_T].contents;
        int32_t *ipiv_p = (int32_t *)sc->_sh[SH_IPIV].contents;
        const float rc = params->core_rad == 0.0f ? 1.0e-5f : params->core_rad;
        const float eps2 = fmaxf(rc * rc, 1.0e-20f);
        uint64_t at0 = bm_cpu_now_ns();
        st = bm_aero_cpu_vlm_asm_range(shared_f32_ro(v1_xyz), shared_f32_ro(v2_xyz),
                                       shared_f32_ro(cp_xyz), shared_f32_ro(nrm_xyz),
                                       A_p, LU_p, shared_f32_rw(aic_out), T_p, N, 0u,
                                       N, eps2, params->threads);
        double c_asm_ns = (double)(bm_cpu_now_ns() - at0);
        if (st == BM_OK) {
            bm_gpu_lapack *lp =
                (params->threads == 0u && N > 1024u) ? aero_get_lapack(ctx) : NULL;
            if (lp != NULL) {
                int32_t lu_info = 0;
                st = bm_gpu_lapack_sgetrf(lp, N, N, (__bridge void *)sc->_sh[SH_LU],
                                          0u, N, ipiv_p, &lu_info);
                if (st == BM_OK && lu_info != 0) st = BM_ERR_RANGE;
            } else {
                st = bm_aero_cpu_vlm_lu_factor(N, LU_p, ipiv_p, params->threads);
            }
        }
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        if (st == BM_OK) {
            st = bm_aero_cpu_vlm_cond_range(
                shared_f32_ro(v1_xyz), shared_f32_ro(v2_xyz),
                shared_f32_ro(cp_xyz), shared_f32_ro(nrm_xyz),
                shared_f32_ro(area), shared_f32_ro(cond), A_p, T_p, LU_p,
                ipiv_p, shared_f32_rw(gamma_out), shared_f32_rw(dcp_out),
                shared_f32_rw(coeffs_out), params, 0u, C, &c_tot, &c_aux, &c_sc,
                &c_ss, &c_pk);
        }
        [ctx->pool recycle:sc];
        if (st == BM_OK && is_probe != 0) {
            hetero_record(ctx, HOP_VLM, key, 0u, N, 0.0, c_asm_ns, c_asm_ns,
                          init_frac);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = C;
            info->counts[0] = N;
            info->counts[1] = C;
            info->total_value = c_tot;
            info->aux_value = c_aux;
            info->output_rms =
                merge_ssq_rms(0.0f, 0.0f, c_sc, c_ss, (size_t)C * N);
            info->output_peak = c_pk;
        }
        return st;
    }

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;

    uint32_t c_split = 0u;
    if (has_ov) {
        aero_out_stride outs[3] = {
            {gamma_out, (uint64_t)N * 4ull},
            {dcp_out, dcp_out.buf != NULL ? (uint64_t)N * 4ull : 0ull},
            {coeffs_out, 8ull * 4ull},
        };
        uint32_t s = choose_aligned_split_multi(C, frac, outs, 3u);
        c_split = (s > 0u && s < C) ? s : C;
    }

    const size_t sz_nn = (size_t)N * N * sizeof(float);
    aero_need need;
    memset(&need, 0, sizeof need);
    if (c_split > 0u) {
        const size_t sz_nc = (size_t)N * c_split * sizeof(float);
        need.priv[SC_3] = sz_nc;
        need.priv[SC_4] = sz_nc;
        need.priv[SC_6] = (size_t)c_split * 5u * sizeof(float);
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(AeroStatHost);
    need.sh[SH_A] = sz_nn;
    need.sh[SH_LU] = sz_nn;
    need.sh[SH_T] = sz_nn;
    need.sh[SH_IPIV] = (size_t)N * sizeof(uint32_t);
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    uint32_t r_split = N;
    if (frac < 1.0) {
        bm_aero_buf ba = {(__bridge void *)sc->_sh[SH_A], 0u};
        bm_aero_buf bl = {(__bridge void *)sc->_sh[SH_LU], 0u};
        bm_aero_buf bt = {(__bridge void *)sc->_sh[SH_T], 0u};
        aero_out_stride aouts[4] = {
            {ba, (uint64_t)N * 4ull},
            {bl, (uint64_t)N * 4ull},
            {bt, (uint64_t)N * 4ull},
            {aic_out, aic_out.buf != NULL ? (uint64_t)N * 4ull : 0ull},
        };
        uint32_t rs = choose_aligned_split_multi(N, frac, aouts, 4u);
        r_split = (rs > 0u && rs < N) ? rs : N;
    }

    const float rc = params->core_rad == 0.0f ? 1.0e-5f : params->core_rad;
    AeroVlmP vp;
    memset(&vp, 0, sizeof vp);
    vp.N = N;
    vp.C = C;
    vp.c0 = 0u;
    vp.c1 = c_split;
    vp.r0 = 0u;
    vp.r1 = r_split;
    vp.has_dcp = dcp_out.buf != NULL ? 1u : 0u;
    vp.has_aic = aic_out.buf != NULL ? 1u : 0u;
    vp.need_met = info != NULL ? 1u : 0u;
    vp.s_ref = params->s_ref;
    vp.b_ref = params->b_ref;
    vp.c_ref = params->c_ref;
    vp.x_ref = params->x_ref;
    vp.y_ref = params->y_ref;
    vp.z_ref = params->z_ref;
    vp.eps2 = fmaxf(rc * rc, 1.0e-20f);

    // Phase 1: Assembly.
    // - N <= 512 (!has_ov): 10-core SoA NEON4 single-pass A+LU+T (~0.08 ms, zero CB overhead).
    // - 512 < N <= 1024: concurrent GPU+NEON4 builds A+LU only, while Phase 2 overlaps
    //   GPU T-only assembly asynchronously with CPU SME2 LU factorization (T = 0 ms wall!).
    // - N > 1024: concurrent GPU+NEON4 single-pass A+LU+T (~0.45 ms), then GPU+SME2 LP_HET LU.
    float *A_ptr = (float *)sc->_sh[SH_A].contents;
    float *lu_ptr = (float *)sc->_sh[SH_LU].contents;
    float *T_ptr = (float *)sc->_sh[SH_T].contents;
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    double gns1 = 0.0;
    const int overlap_t = (!has_ov && N > 512u && N <= 1024u) ? 1 : 0;
    if (!has_ov && N <= 512u) {
        r_split = 0u;
        st = bm_aero_cpu_vlm_asm_range(shared_f32_ro(v1_xyz), shared_f32_ro(v2_xyz),
                                       shared_f32_ro(cp_xyz), shared_f32_ro(nrm_xyz),
                                       A_ptr, lu_ptr, shared_f32_rw(aic_out), T_ptr,
                                       N, 0u, N, vp.eps2, params->threads);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
    } else {
        vp.pad0 = overlap_t ? 1u : 0u;
        memset(sc->_sh[SH_STAT].contents, 0, sizeof(AeroStatHost));
        id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
        if (cb1 == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
        if (e1 == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        [e1 setComputePipelineState:ctx->cache->pso[K_VLM_ASM]];
        bind_buf_or_dummy(e1, v1_xyz, dummy, 0);
        bind_buf_or_dummy(e1, v2_xyz, dummy, 1);
        bind_buf_or_dummy(e1, cp_xyz, dummy, 2);
        bind_buf_or_dummy(e1, nrm_xyz, dummy, 3);
        [e1 setBuffer:sc->_sh[SH_A] offset:0u atIndex:4];
        [e1 setBuffer:sc->_sh[SH_LU] offset:0u atIndex:5];
        [e1 setBuffer:sc->_sh[SH_T] offset:0u atIndex:6];
        bind_buf_or_dummy(e1, aic_out, dummy, 7);
        [e1 setBuffer:st_buf offset:0u atIndex:8];
        [e1 setBytes:&vp length:sizeof vp atIndex:9];
        [e1 dispatchThreadgroups:MTLSizeMake(div_up(N, 16u), div_up(r_split, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [e1 endEncoding];

        uint64_t at0 = bm_cpu_now_ns();
        uint64_t sig1 = sc.doneSig + 1ull;
        sc.doneSig = sig1;
        [cb1 encodeSignalEvent:sc.doneEvent value:sig1];
        [cb1 commit];

        double c_asm_ns = 0.0;
        bm_status asm_cst = BM_OK;
        if (r_split < N) {
            uint64_t ct0 = bm_cpu_now_ns();
            asm_cst = bm_aero_cpu_vlm_asm_range(
                shared_f32_ro(v1_xyz), shared_f32_ro(v2_xyz),
                shared_f32_ro(cp_xyz), shared_f32_ro(nrm_xyz),
                A_ptr, lu_ptr, shared_f32_rw(aic_out),
                overlap_t ? NULL : T_ptr,
                N, r_split, N, vp.eps2, params->threads);
            c_asm_ns = (double)(bm_cpu_now_ns() - ct0);
        }

        if (info != NULL || (r_split < N && is_probe != 0)) {
            [cb1 waitUntilCompleted];
            double dt = (cb1.GPUEndTime - cb1.GPUStartTime) * 1.0e9;
            gns1 = dt > 0.0 ? dt : 0.0;
        } else {
            uint64_t t0 = bm_cpu_now_ns();
            while (sc.doneEvent.signaledValue < sig1) {
                if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                    [cb1 waitUntilCompleted];
                    break;
                }
                __asm__ volatile("yield");
            }
        }
        double asm_wall_ns = (double)(bm_cpu_now_ns() - at0);
        if (cb1.status == MTLCommandBufferStatusError) {
            [ctx->pool recycle:sc];
            return BM_ERR_GPU;
        }
        if (asm_cst != BM_OK) {
            [ctx->pool recycle:sc];
            return asm_cst;
        }
        if (!has_ov && is_probe != 0) {
            hetero_record(ctx, HOP_VLM, key, r_split, N - r_split,
                          r_split == N ? asm_wall_ns : gns1, c_asm_ns,
                          asm_wall_ns, init_frac);
        }
    }

    // Phase 2: Whole-Machine LU Factorization (bm_cpu_sgetrf for N <= 1024 with
    // overlapped GPU T-only assembly; bm_gpu_lapack_sgetrf lookahead for N > 1024).
    int32_t *ipiv_ptr = (int32_t *)sc->_sh[SH_IPIV].contents;
    id<MTLCommandBuffer> cb_t = nil;
    uint64_t sig_t = 0ull;
    if (overlap_t) {
        AeroVlmP vp_t = vp;
        vp_t.r0 = 0u;
        vp_t.r1 = N;
        vp_t.pad0 = 2u; // T only
        cb_t = [ctx->queue commandBuffer];
        if (cb_t == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> e_t = [cb_t computeCommandEncoder];
        if (e_t == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        [e_t setComputePipelineState:ctx->cache->pso[K_VLM_ASM]];
        bind_buf_or_dummy(e_t, v1_xyz, dummy, 0);
        bind_buf_or_dummy(e_t, v2_xyz, dummy, 1);
        bind_buf_or_dummy(e_t, cp_xyz, dummy, 2);
        bind_buf_or_dummy(e_t, nrm_xyz, dummy, 3);
        [e_t setBuffer:sc->_sh[SH_A] offset:0u atIndex:4];
        [e_t setBuffer:sc->_sh[SH_LU] offset:0u atIndex:5];
        [e_t setBuffer:sc->_sh[SH_T] offset:0u atIndex:6];
        bind_buf_or_dummy(e_t, aic_out, dummy, 7);
        [e_t setBuffer:st_buf offset:0u atIndex:8];
        [e_t setBytes:&vp_t length:sizeof vp_t atIndex:9];
        [e_t dispatchThreadgroups:MTLSizeMake(div_up(N, 16u), div_up(N, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [e_t endEncoding];
        sig_t = sc.doneSig + 1ull;
        sc.doneSig = sig_t;
        [cb_t encodeSignalEvent:sc.doneEvent value:sig_t];
        [cb_t commit];
    }

    bm_gpu_lapack *lp =
        (params->threads == 0u && N > 1024u) ? aero_get_lapack(ctx) : NULL;
    if (lp != NULL) {
        int32_t lu_info = 0;
        st = bm_gpu_lapack_sgetrf(lp, N, N, (__bridge void *)sc->_sh[SH_LU],
                                  0u, N, ipiv_ptr, &lu_info);
        if (st == BM_OK && lu_info != 0) st = BM_ERR_RANGE;
    } else {
        st = bm_aero_cpu_vlm_lu_factor(N, lu_ptr, ipiv_ptr, params->threads);
    }

    if (cb_t != nil) {
        if (info != NULL) {
            [cb_t waitUntilCompleted];
            double dt = (cb_t.GPUEndTime - cb_t.GPUStartTime) * 1.0e9;
            if (dt > 0.0) gns1 += dt;
        } else {
            uint64_t t0 = bm_cpu_now_ns();
            while (sc.doneEvent.signaledValue < sig_t) {
                if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                    [cb_t waitUntilCompleted];
                    break;
                }
                __asm__ volatile("yield");
            }
        }
        if (cb_t.status == MTLCommandBufferStatusError) {
            [ctx->pool recycle:sc];
            return BM_ERR_GPU;
        }
    }
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    // Phase 3: Baremetal SME2 multi-RHS solve + Trefftz/residual GEMMs (or split if override)
    if (c_split == 0u) {
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        st = bm_aero_cpu_vlm_cond_range(
            shared_f32_ro(v1_xyz), shared_f32_ro(v2_xyz),
            shared_f32_ro(cp_xyz), shared_f32_ro(nrm_xyz), shared_f32_ro(area),
            shared_f32_ro(cond), A_ptr, T_ptr, lu_ptr, ipiv_ptr,
            shared_f32_rw(gamma_out), shared_f32_rw(dcp_out),
            shared_f32_rw(coeffs_out), params, 0u, C, &c_tot, &c_aux, &c_sc,
            &c_ss, &c_pk);
        [ctx->pool recycle:sc];
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = 0u;
            info->cpu_items = C;
            info->counts[0] = N;
            info->counts[1] = C;
            info->total_value = c_tot;
            info->aux_value = c_aux;
            info->output_rms =
                merge_ssq_rms(0.0f, 0.0f, c_sc, c_ss, (size_t)C * N);
            info->output_peak = c_pk;
            info->gpu_ns = gns1;
        }
        return st;
    }

    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
    if (cb2 == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
    if (e2 == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    [e2 setComputePipelineState:ctx->cache->pso[K_VLM_RHS]];
    bind_buf_or_dummy(e2, cp_xyz, dummy, 0);
    bind_buf_or_dummy(e2, nrm_xyz, dummy, 1);
    bind_buf_or_dummy(e2, cond, dummy, 2);
    [e2 setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
    [e2 setBuffer:sc->_priv[SC_4] offset:0u atIndex:4];
    [e2 setBuffer:st_buf offset:0u atIndex:5];
    [e2 setBytes:&vp length:sizeof vp atIndex:6];
    [e2 dispatchThreads:MTLSizeMake(N, c_split, 1)
        threadsPerThreadgroup:MTLSizeMake(N < 16u ? N : 16u, c_split < 16u ? c_split : 16u, 1)];

    AeroLuStepP ls_sol = {N, c_split, 0u, 0u};
    [e2 setComputePipelineState:ctx->cache->pso[K_LU_SOLVE_RHS]];
    [e2 setBuffer:sc->_sh[SH_LU] offset:0u atIndex:0];
    [e2 setBuffer:sc->_sh[SH_IPIV] offset:0u atIndex:1];
    [e2 setBuffer:sc->_priv[SC_4] offset:0u atIndex:2];
    [e2 setBuffer:st_buf offset:0u atIndex:3];
    [e2 setBytes:&ls_sol length:sizeof ls_sol atIndex:4];
    [e2 dispatchThreadgroups:MTLSizeMake(c_split, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [e2 setComputePipelineState:ctx->cache->pso[K_VLM_POST]];
    bind_buf_or_dummy(e2, v1_xyz, dummy, 0);
    bind_buf_or_dummy(e2, v2_xyz, dummy, 1);
    bind_buf_or_dummy(e2, nrm_xyz, dummy, 2);
    bind_buf_or_dummy(e2, area, dummy, 3);
    bind_buf_or_dummy(e2, cond, dummy, 4);
    [e2 setBuffer:sc->_sh[SH_A] offset:0u atIndex:5];
    [e2 setBuffer:sc->_sh[SH_T] offset:0u atIndex:6];
    [e2 setBuffer:sc->_priv[SC_3] offset:0u atIndex:7];
    [e2 setBuffer:sc->_priv[SC_4] offset:0u atIndex:8];
    bind_buf_or_dummy(e2, gamma_out, dummy, 9);
    bind_buf_or_dummy(e2, dcp_out, dummy, 10);
    bind_buf_or_dummy(e2, coeffs_out, dummy, 11);
    [e2 setBuffer:sc->_priv[SC_6] offset:0u atIndex:12];
    [e2 setBuffer:st_buf offset:0u atIndex:13];
    [e2 setBytes:&vp length:sizeof vp atIndex:14];
    [e2 dispatchThreadgroups:MTLSizeMake(c_split, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (info != NULL) {
        [e2 setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [e2 setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
        [e2 setBuffer:st_buf offset:0u atIndex:1];
        [e2 setBytes:&c_split length:sizeof c_split atIndex:2];
        [e2 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [e2 endEncoding];

    uint64_t sig2 = sc.doneSig + 1ull;
    sc.doneSig = sig2;
    [cb2 encodeSignalEvent:sc.doneEvent value:sig2];
    [cb2 commit];

    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    bm_status cst = BM_OK;
    if (c_split < C) {
        cst = bm_aero_cpu_vlm_cond_range(
            shared_f32_ro(v1_xyz), shared_f32_ro(v2_xyz),
            shared_f32_ro(cp_xyz), shared_f32_ro(nrm_xyz), shared_f32_ro(area),
            shared_f32_ro(cond), A_ptr, T_ptr, lu_ptr, ipiv_ptr,
            shared_f32_rw(gamma_out), shared_f32_rw(dcp_out),
            shared_f32_rw(coeffs_out), params, c_split, C, &c_tot, &c_aux,
            &c_sc, &c_ss, &c_pk);
    }

    double gns2 = 0.0;
    if (info != NULL) {
        [cb2 waitUntilCompleted];
        double dt = (cb2.GPUEndTime - cb2.GPUStartTime) * 1.0e9;
        gns2 = dt > 0.0 ? dt : 0.0;
    } else {
        uint64_t t0 = bm_cpu_now_ns();
        while (sc.doneEvent.signaledValue < sig2) {
            if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                [cb2 waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
    }
    bm_status gst = cb2.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AeroStatHost sh2 = *(const AeroStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh2.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = c_split;
        info->cpu_items = C - c_split;
        info->counts[0] = N;
        info->counts[1] = C;
        info->total_value = (double)sh2.total + c_tot;
        info->aux_value = (double)sh2.aux + c_aux;
        info->output_rms =
            merge_ssq_rms(sh2.ssq.sc, sh2.ssq.ss, c_sc, c_ss, (size_t)C * N);
        info->output_peak =
            (double)sh2.peak > c_pk ? (double)sh2.peak : c_pk;
        info->gpu_ns = gns1 + gns2;
    }
    return st;
}

// ===========================================================================
// PILLAR 2 GPU & HETERO: 2D Linear-Strength Airfoil Vortex-Panel Method
// ===========================================================================

static bm_status validate_p2d_bufs(
    bm_gpu_aero *ctx, bm_aero_buf nodes_xy, bm_aero_buf alpha_rad,
    bm_aero_buf mach, bm_aero_buf gamma_out, bm_aero_buf vt_out,
    bm_aero_buf cp_out, bm_aero_buf coeffs_out, bm_aero_buf summary,
    const bm_aero_panel2d_params *params, int *any_priv_out)
{
    bm_status st = bm_aero_panel2d_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, N = params->n_panels;
    const int shared_g = (params->flags & BM_AERO_PANEL2D_FLAG_SHARED_GEOM) != 0u;
    const size_t sz_xy = (size_t)((shared_g ? 1ull : B) * (N + 1ull) * 2ull * 4ull);
    const size_t sz_b = (size_t)(B * 4ull);
    const size_t sz_g = (size_t)(B * (N + 1ull) * 4ull);
    const size_t sz_bn = (size_t)(B * N * 4ull);
    const size_t sz_c8 = (size_t)(B * 8ull * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)nodes_xy.buf, nodes_xy.off, sz_xy) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)alpha_rad.buf, alpha_rad.off, sz_b) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)gamma_out.buf, gamma_out.off, sz_g) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cp_out.buf, cp_out.off, sz_bn) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)coeffs_out.buf, coeffs_out.off, sz_c8)) {
        return BM_ERR_ARG;
    }
    if (mach.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)mach.buf, mach.off, sz_b)) {
        return BM_ERR_ARG;
    }
    if (vt_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)vt_out.buf, vt_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, AERO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    aero_mtl_range ins[3] = {
        {(__bridge id<MTLBuffer>)nodes_xy.buf, nodes_xy.off, sz_xy},
        {(__bridge id<MTLBuffer>)alpha_rad.buf, alpha_rad.off, sz_b},
        {(__bridge id<MTLBuffer>)mach.buf, mach.off, mach.buf ? sz_b : 0u},
    };
    aero_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)gamma_out.buf, gamma_out.off, sz_g},
        {(__bridge id<MTLBuffer>)vt_out.buf, vt_out.off, vt_out.buf ? sz_bn : 0u},
        {(__bridge id<MTLBuffer>)cp_out.buf, cp_out.off, sz_bn},
        {(__bridge id<MTLBuffer>)coeffs_out.buf, coeffs_out.off, sz_c8},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? AERO_SUM_BYTES : 0u},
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

static bm_status p2d_encode_core(
    bm_gpu_aero *ctx, id<MTLCommandBuffer> cb, BmAeroScratch *sc,
    bm_aero_buf nodes_xy, bm_aero_buf alpha_rad, bm_aero_buf mach,
    bm_aero_buf gamma_out, bm_aero_buf vt_out, bm_aero_buf cp_out,
    bm_aero_buf coeffs_out, bm_aero_buf summary,
    const bm_aero_panel2d_params *params, uint32_t b0, uint32_t b1,
    int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0, N = params->n_panels, M = N + 2u;
    const int shared_g = (params->flags & BM_AERO_PANEL2D_FLAG_SHARED_GEOM) != 0u;
    const uint32_t max_slots = M <= 130u ? 80u : 60u;
    const uint32_t n_slots = shared_g ? 1u : (nb < max_slots ? nb : max_slots);
    if (!pso_fits_sg32(ctx->cache, K_P2D_VAL_GEOM, 128u) ||
        !pso_fits_sg32(ctx->cache, K_P2D_ASM, 128u) ||
        !pso_fits_sg32(ctx->cache, K_P2D_FACTOR, 128u) ||
        !pso_fits_sg32(ctx->cache, K_P2D_FUSED, 128u) ||
        !pso_fits_sg32(ctx->cache, K_P2D_SOLVE_POST, 32u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    const uint64_t g_stride = 5ull * N + 5ull * (N + 1ull) + 1ull;
    const uint64_t sz_geom = (uint64_t)n_slots * g_stride * 4ull;
    const uint64_t sz_mat = (uint64_t)n_slots * M * M * 4ull;
    const uint64_t sz_piv = (uint64_t)n_slots * M * 4ull;
    if (sz_geom > UINT32_MAX || sz_mat > UINT32_MAX) return BM_ERR_MEMORY;

    aero_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)sz_geom;
    need.priv[SC_1] = (size_t)sz_mat; // A_all (L2-resident persistent slots!)
    need.priv[SC_2] = (size_t)sz_mat; // LU_all
    need.priv[SC_3] = (size_t)sz_piv; // piv_all
    need.priv[SC_4] = (size_t)nb * 5u * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(AeroStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(AeroStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1) threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    AeroP2dP pp;
    memset(&pp, 0, sizeof pp);
    pp.b0 = b0;
    pp.b1 = b1;
    pp.N = N;
    pp.comp = (uint32_t)params->comp;
    pp.shared_geom = shared_g ? 1u : 0u;
    pp.has_mach = mach.buf != NULL ? 1u : 0u;
    pp.has_vt = vt_out.buf != NULL ? 1u : 0u;
    pp.need_met = (need_metrics || summary.buf != NULL) ? 1u : 0u;
    pp.x_ref = params->x_ref;
    pp.y_ref = params->y_ref;
    pp.n_slots = n_slots;

    if (!shared_g) {
        // Single fused persistent L2-resident kernel for unshared airfoils
        [enc setComputePipelineState:ctx->cache->pso[K_P2D_FUSED]];
        bind_buf_or_dummy(enc, nodes_xy, dummy, 0);
        bind_buf_or_dummy(enc, alpha_rad, dummy, 1);
        bind_buf_or_dummy(enc, mach, dummy, 2);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:6];
        bind_buf_or_dummy(enc, gamma_out, dummy, 7);
        bind_buf_or_dummy(enc, vt_out, dummy, 8);
        bind_buf_or_dummy(enc, cp_out, dummy, 9);
        bind_buf_or_dummy(enc, coeffs_out, dummy, 10);
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:11];
        [enc setBuffer:st_buf offset:0u atIndex:12];
        [enc setBytes:&pp length:sizeof pp atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(n_slots, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ctx->cache->pso[K_P2D_VAL_GEOM]];
        bind_buf_or_dummy(enc, nodes_xy, dummy, 0);
        bind_buf_or_dummy(enc, alpha_rad, dummy, 1);
        bind_buf_or_dummy(enc, mach, dummy, 2);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
        [enc setBuffer:st_buf offset:0u atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx->cache->pso[K_P2D_ASM]];
        bind_buf_or_dummy(enc, nodes_xy, dummy, 0);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
        [enc setBuffer:st_buf offset:0u atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx->cache->pso[K_P2D_FACTOR]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
        [enc setBuffer:st_buf offset:0u atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ctx->cache->pso[K_P2D_SOLVE_POST]];
        bind_buf_or_dummy(enc, nodes_xy, dummy, 0);
        bind_buf_or_dummy(enc, alpha_rad, dummy, 1);
        bind_buf_or_dummy(enc, mach, dummy, 2);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:6];
        bind_buf_or_dummy(enc, gamma_out, dummy, 7);
        bind_buf_or_dummy(enc, vt_out, dummy, 8);
        bind_buf_or_dummy(enc, cp_out, dummy, 9);
        bind_buf_or_dummy(enc, coeffs_out, dummy, 10);
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:11];
        [enc setBuffer:st_buf offset:0u atIndex:12];
        [enc setBytes:&pp length:sizeof pp atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (pp.need_met != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_aero_panel2d_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf nodes_xy, bm_aero_buf alpha_rad,
    bm_aero_buf mach, bm_aero_buf gamma_out, bm_aero_buf vt_out,
    bm_aero_buf cp_out, bm_aero_buf coeffs_out, bm_aero_buf summary,
    const bm_aero_panel2d_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_p2d_bufs(
        ctx, nodes_xy, alpha_rad, mach, gamma_out, vt_out, cp_out, coeffs_out,
        summary, params, NULL);
    if (st != BM_OK) return st;

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = p2d_encode_core(ctx, mcb, sc, nodes_xy, alpha_rad, mach, gamma_out,
                         vt_out, cp_out, coeffs_out, summary, params, 0u,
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

bm_status bm_gpu_aero_panel2d_f32(bm_gpu_aero *ctx, bm_aero_buf nodes_xy,
                                  bm_aero_buf alpha_rad, bm_aero_buf mach,
                                  bm_aero_buf gamma_out, bm_aero_buf vt_out,
                                  bm_aero_buf cp_out, bm_aero_buf coeffs_out,
                                  const bm_aero_panel2d_params *params,
                                  bm_aero_info *info)
{
    int any_priv = 0;
    bm_aero_buf null_buf = {NULL, 0u};
    bm_status st = validate_p2d_bufs(
        ctx, nodes_xy, alpha_rad, mach, gamma_out, vt_out, cp_out, coeffs_out,
        null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_AERO_CPU || ctx->mode == BM_AERO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_aero_mode eff = ctx->mode;
    if (eff == BM_AERO_AUTO) {
        const uint64_t work = (uint64_t)params->batch * params->n_panels;
        eff = any_priv
                  ? BM_AERO_GPU
                  : (params->batch >= AERO_AUTO_P2D_BATCH_LIMIT
                         ? BM_AERO_HETERO
                         : ((work <= AERO_AUTO_P2D_WORK ||
                             params->n_panels <= AERO_AUTO_P2D_PANELS)
                                ? BM_AERO_CPU
                                : BM_AERO_GPU));
    }
    if (eff == BM_AERO_CPU) {
        return bm_cpu_aero_panel2d_f32(
            shared_f32_ro(nodes_xy), shared_f32_ro(alpha_rad),
            shared_f32_ro(mach), shared_f32_rw(gamma_out),
            shared_f32_rw(vt_out), shared_f32_rw(cp_out),
            shared_f32_rw(coeffs_out), params, info);
    }

    const uint32_t B = params->batch, N = params->n_panels;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.80;
    if (eff == BM_AERO_HETERO) {
        key = aero_shape_key(HOP_P2D, B, N, (uint64_t)params->comp, params->flags);
        double frac = hetero_choose_frac(ctx, HOP_P2D, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_aero_panel2d_f32(
                shared_f32_ro(nodes_xy), shared_f32_ro(alpha_rad),
                shared_f32_ro(mach), shared_f32_rw(gamma_out),
                shared_f32_rw(vt_out), shared_f32_rw(cp_out),
                shared_f32_rw(coeffs_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_P2D, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            aero_out_stride outs[4] = {
                {gamma_out, (uint64_t)(N + 1u) * 4ull},
                {vt_out, vt_out.buf != NULL ? (uint64_t)N * 4ull : 0ull},
                {cp_out, (uint64_t)N * 4ull},
                {coeffs_out, 8ull * 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = p2d_encode_core(ctx, cb, sc, nodes_xy, alpha_rad, mach, gamma_out,
                         vt_out, cp_out, coeffs_out, null_buf, params, 0u,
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
        cst = bm_aero_cpu_panel2d_range(
            shared_f32_ro(nodes_xy), shared_f32_ro(alpha_rad),
            shared_f32_ro(mach), shared_f32_rw(gamma_out),
            shared_f32_rw(vt_out), shared_f32_rw(cp_out),
            shared_f32_rw(coeffs_out), params, split, B, &c_tot, &c_aux, &c_sc,
            &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    if (info != NULL || (split < B && is_probe != 0)) {
        [cb waitUntilCompleted];
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1.0e9;
        gpu_ns = dt > 0.0 ? dt : 0.0;
    } else {
        uint64_t t0 = bm_cpu_now_ns();
        while (sc.doneEvent.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AeroStatHost sh = *(const AeroStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_AERO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_P2D, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->counts[0] = B;
        info->counts[1] = N;
        info->total_value = (double)sh.total + c_tot;
        info->aux_value = (double)sh.aux + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss, (size_t)B * N);
        info->output_peak = (double)sh.peak > c_pk ? (double)sh.peak : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}

// ===========================================================================
// PILLAR 3 GPU & HETERO: Integral Viscous Boundary Layer
// ===========================================================================

static bm_status validate_bl_bufs(
    bm_gpu_aero *ctx, bm_aero_buf s_arc, bm_aero_buf ue, bm_aero_buf re_num,
    bm_aero_buf theta_out, bm_aero_buf h_out, bm_aero_buf cf_out,
    bm_aero_buf summary_out, bm_aero_buf summary,
    const bm_aero_bl_params *params, int *any_priv_out)
{
    bm_status st = bm_aero_bl_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, S = params->n_stations;
    const size_t sz_bs = (size_t)(B * S * 4ull);
    const size_t sz_b = (size_t)(B * 4ull);
    const size_t sz_b8 = (size_t)(B * 8ull * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)s_arc.buf, s_arc.off, sz_bs) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)ue.buf, ue.off, sz_bs) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)re_num.buf, re_num.off, sz_b) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)theta_out.buf, theta_out.off, sz_bs) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)h_out.buf, h_out.off, sz_bs) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cf_out.buf, cf_out.off, sz_bs) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary_out.buf, summary_out.off, sz_b8)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, AERO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    aero_mtl_range ins[3] = {
        {(__bridge id<MTLBuffer>)s_arc.buf, s_arc.off, sz_bs},
        {(__bridge id<MTLBuffer>)ue.buf, ue.off, sz_bs},
        {(__bridge id<MTLBuffer>)re_num.buf, re_num.off, sz_b},
    };
    aero_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)theta_out.buf, theta_out.off, sz_bs},
        {(__bridge id<MTLBuffer>)h_out.buf, h_out.off, sz_bs},
        {(__bridge id<MTLBuffer>)cf_out.buf, cf_out.off, sz_bs},
        {(__bridge id<MTLBuffer>)summary_out.buf, summary_out.off, sz_b8},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? AERO_SUM_BYTES : 0u},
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

static bm_status bl_encode_core(
    bm_gpu_aero *ctx, id<MTLCommandBuffer> cb, BmAeroScratch *sc,
    bm_aero_buf s_arc, bm_aero_buf ue, bm_aero_buf re_num,
    bm_aero_buf theta_out, bm_aero_buf h_out, bm_aero_buf cf_out,
    bm_aero_buf summary_out, bm_aero_buf summary,
    const bm_aero_bl_params *params, uint32_t b0, uint32_t b1, int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0, S = params->n_stations;
    if (!pso_fits_sg32(ctx->cache, K_BL_MARCH, 32u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    aero_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)nb * 5u * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(AeroStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(AeroStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1) threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    AeroBlP bp;
    memset(&bp, 0, sizeof bp);
    bp.b0 = b0;
    bp.b1 = b1;
    bp.S = S;
    bp.need_met = (need_metrics || summary.buf != NULL) ? 1u : 0u;
    bp.h_sep_turb = params->h_sep_turb == 0.0f ? 2.4f : params->h_sep_turb;
    bp.x_tr_forced = params->x_tr_forced;

    [enc setComputePipelineState:ctx->cache->pso[K_BL_MARCH]];
    bind_buf_or_dummy(enc, s_arc, dummy, 0);
    bind_buf_or_dummy(enc, ue, dummy, 1);
    bind_buf_or_dummy(enc, re_num, dummy, 2);
    bind_buf_or_dummy(enc, theta_out, dummy, 3);
    bind_buf_or_dummy(enc, h_out, dummy, 4);
    bind_buf_or_dummy(enc, cf_out, dummy, 5);
    bind_buf_or_dummy(enc, summary_out, dummy, 6);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:7];
    [enc setBuffer:st_buf offset:0u atIndex:8];
    [enc setBytes:&bp length:sizeof bp atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nb, 32u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (bp.need_met != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_aero_bl_f32_encode(bm_gpu_aero *ctx, void *cb,
                                    bm_aero_buf s_arc, bm_aero_buf ue,
                                    bm_aero_buf re_num, bm_aero_buf theta_out,
                                    bm_aero_buf h_out, bm_aero_buf cf_out,
                                    bm_aero_buf summary_out,
                                    bm_aero_buf summary,
                                    const bm_aero_bl_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_bl_bufs(
        ctx, s_arc, ue, re_num, theta_out, h_out, cf_out, summary_out, summary,
        params, NULL);
    if (st != BM_OK) return st;

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = bl_encode_core(ctx, mcb, sc, s_arc, ue, re_num, theta_out, h_out,
                        cf_out, summary_out, summary, params, 0u, params->batch,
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

bm_status bm_gpu_aero_bl_f32(bm_gpu_aero *ctx, bm_aero_buf s_arc,
                             bm_aero_buf ue, bm_aero_buf re_num,
                             bm_aero_buf theta_out, bm_aero_buf h_out,
                             bm_aero_buf cf_out, bm_aero_buf summary_out,
                             const bm_aero_bl_params *params,
                             bm_aero_info *info)
{
    int any_priv = 0;
    bm_aero_buf null_buf = {NULL, 0u};
    bm_status st = validate_bl_bufs(
        ctx, s_arc, ue, re_num, theta_out, h_out, cf_out, summary_out, null_buf,
        params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_AERO_CPU || ctx->mode == BM_AERO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_aero_mode eff = ctx->mode;
    if (eff == BM_AERO_AUTO) {
        if (any_priv) {
            eff = BM_AERO_GPU; // private buffers cannot be split (HETERO)
        } else if (params->batch >= AERO_AUTO_BL_BATCH_LIMIT) {
            eff = BM_AERO_HETERO;
        } else if (params->batch <= AERO_AUTO_BL_BATCH &&
                   (params->n_stations <= AERO_AUTO_BL_STATIONS ||
                    params->batch <= AERO_AUTO_BL_SMALL_BATCH)) {
            eff = BM_AERO_CPU;
        } else {
            eff = BM_AERO_GPU;
        }
    }
    if (eff == BM_AERO_CPU) {
        return bm_cpu_aero_bl_f32(
            shared_f32_ro(s_arc), shared_f32_ro(ue), shared_f32_ro(re_num),
            shared_f32_rw(theta_out), shared_f32_rw(h_out),
            shared_f32_rw(cf_out), shared_f32_rw(summary_out), params, info);
    }

    const uint32_t B = params->batch, S = params->n_stations;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.80;
    if (eff == BM_AERO_HETERO) {
        key = aero_shape_key(HOP_BL, B, S, params->x_tr_forced > 0.0f, 0u);
        double frac = hetero_choose_frac(ctx, HOP_BL, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_aero_bl_f32(
                shared_f32_ro(s_arc), shared_f32_ro(ue), shared_f32_ro(re_num),
                shared_f32_rw(theta_out), shared_f32_rw(h_out),
                shared_f32_rw(cf_out), shared_f32_rw(summary_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_BL, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            aero_out_stride outs[4] = {
                {theta_out, (uint64_t)S * 4ull},
                {h_out, (uint64_t)S * 4ull},
                {cf_out, (uint64_t)S * 4ull},
                {summary_out, 8ull * 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = bl_encode_core(ctx, cb, sc, s_arc, ue, re_num, theta_out, h_out,
                        cf_out, summary_out, null_buf, params, 0u, split,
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
    uint32_t c_turb = 0u, c_sep = 0u;
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_aero_cpu_bl_range(
            shared_f32_ro(s_arc), shared_f32_ro(ue), shared_f32_ro(re_num),
            shared_f32_rw(theta_out), shared_f32_rw(h_out),
            shared_f32_rw(cf_out), shared_f32_rw(summary_out), params, split, B,
            &c_turb, &c_sep, &c_tot, &c_aux, &c_sc, &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    if (info != NULL || (split < B && is_probe != 0)) {
        [cb waitUntilCompleted];
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1.0e9;
        gpu_ns = dt > 0.0 ? dt : 0.0;
    } else {
        uint64_t t0 = bm_cpu_now_ns();
        while (sc.doneEvent.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AeroStatHost sh = *(const AeroStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_AERO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_BL, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->counts[0] = B;
        info->counts[1] = sh.counts[1] + c_turb;
        info->counts[2] = sh.counts[2] + c_sep;
        info->total_value = (double)sh.total + c_tot;
        info->aux_value = (double)sh.aux + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss, (size_t)B * S);
        info->output_peak = (double)sh.peak > c_pk ? (double)sh.peak : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}


// ===========================================================================
// PILLAR 4 GPU & HETERO: Nonlinear Prandtl-Glauert Lifting-Line
// ===========================================================================

static bm_status validate_ll_bufs(
    bm_gpu_aero *ctx, bm_aero_buf chord, bm_aero_buf twist,
    bm_aero_buf wing_cfg, bm_aero_buf polar_alpha, bm_aero_buf polar_cl,
    bm_aero_buf polar_cd, bm_aero_buf gamma_out, bm_aero_buf alpha_eff_out,
    bm_aero_buf cl_sec_out, bm_aero_buf cdi_sec_out, bm_aero_buf wing_out,
    bm_aero_buf summary, const bm_aero_ll_params *params, int *any_priv_out)
{
    bm_status st = bm_aero_ll_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, M = params->n_stations;
    const uint64_t np = params->n_polar;
    const size_t sz_bm = (size_t)(B * M * 4ull);
    const size_t sz_b8 = (size_t)(B * 8ull * 4ull);
    const size_t sz_p = (size_t)(np * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)chord.buf, chord.off, sz_bm) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)twist.buf, twist.off, sz_bm) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)wing_cfg.buf, wing_cfg.off, sz_b8) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)gamma_out.buf, gamma_out.off, sz_bm) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)wing_out.buf, wing_out.off, sz_b8)) {
        return BM_ERR_ARG;
    }
    if (np > 0u) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)polar_alpha.buf, polar_alpha.off, sz_p) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)polar_cl.buf, polar_cl.off, sz_p) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)polar_cd.buf, polar_cd.off, sz_p)) {
            return BM_ERR_ARG;
        }
    }
    if (alpha_eff_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)alpha_eff_out.buf, alpha_eff_out.off, sz_bm)) {
        return BM_ERR_ARG;
    }
    if (cl_sec_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cl_sec_out.buf, cl_sec_out.off, sz_bm)) {
        return BM_ERR_ARG;
    }
    if (cdi_sec_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cdi_sec_out.buf, cdi_sec_out.off, sz_bm)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, AERO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    aero_mtl_range ins[6] = {
        {(__bridge id<MTLBuffer>)chord.buf, chord.off, sz_bm},
        {(__bridge id<MTLBuffer>)twist.buf, twist.off, sz_bm},
        {(__bridge id<MTLBuffer>)wing_cfg.buf, wing_cfg.off, sz_b8},
        {np > 0u ? (__bridge id<MTLBuffer>)polar_alpha.buf : nil, polar_alpha.off, np > 0u ? sz_p : 0u},
        {np > 0u ? (__bridge id<MTLBuffer>)polar_cl.buf : nil, polar_cl.off, np > 0u ? sz_p : 0u},
        {np > 0u ? (__bridge id<MTLBuffer>)polar_cd.buf : nil, polar_cd.off, np > 0u ? sz_p : 0u},
    };
    aero_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)gamma_out.buf, gamma_out.off, sz_bm},
        {(__bridge id<MTLBuffer>)alpha_eff_out.buf, alpha_eff_out.off, alpha_eff_out.buf ? sz_bm : 0u},
        {(__bridge id<MTLBuffer>)cl_sec_out.buf, cl_sec_out.off, cl_sec_out.buf ? sz_bm : 0u},
        {(__bridge id<MTLBuffer>)cdi_sec_out.buf, cdi_sec_out.off, cdi_sec_out.buf ? sz_bm : 0u},
        {(__bridge id<MTLBuffer>)wing_out.buf, wing_out.off, sz_b8},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? AERO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 6u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 6u; i++) if (is_private_buf(ins[i].buf)) priv = 1;
        for (size_t i = 0u; i < 6u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status ll_encode_core(
    bm_gpu_aero *ctx, id<MTLCommandBuffer> cb, BmAeroScratch *sc,
    bm_aero_buf chord, bm_aero_buf twist, bm_aero_buf wing_cfg,
    bm_aero_buf polar_alpha, bm_aero_buf polar_cl, bm_aero_buf polar_cd,
    bm_aero_buf gamma_out, bm_aero_buf alpha_eff_out, bm_aero_buf cl_sec_out,
    bm_aero_buf cdi_sec_out, bm_aero_buf wing_out, bm_aero_buf summary,
    const bm_aero_ll_params *params, uint32_t b0, uint32_t b1, int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0, M = params->n_stations;
    const int use_m64 = M <= 64u;
    const uint32_t max_slots = M <= 128u ? 120u : 60u;
    const uint32_t n_slots = nb < max_slots ? nb : max_slots;
    if (!pso_fits_sg32(ctx->cache, K_LL_INIT_S, 128u) ||
        !pso_fits_sg32(ctx->cache, use_m64 ? K_LL_SOLVE_M64 : K_LL_SOLVE_M256,
                       use_m64 ? 64u : 128u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }

    aero_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)M * M * sizeof(float);
    need.priv[SC_1] = (size_t)M * sizeof(float);
    need.priv[SC_2] = (size_t)nb * 5u * sizeof(float);
    if (!use_m64) {
        uint64_t jbytes = (uint64_t)n_slots * (uint64_t)M * (uint64_t)M * 4ull;
        if (jbytes > (uint64_t)UINT32_MAX) return BM_ERR_MEMORY;
        need.priv[SC_3] = (size_t)jbytes;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(AeroStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(AeroStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1) threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    AeroLlP lp;
    memset(&lp, 0, sizeof lp);
    lp.b0 = b0;
    lp.b1 = b1;
    lp.M = M;
    lp.np = params->n_polar;
    lp.max_iters = params->max_iters == 0u ? 40u : params->max_iters;
    lp.has_aeff = alpha_eff_out.buf != NULL ? 1u : 0u;
    lp.has_cl = cl_sec_out.buf != NULL ? 1u : 0u;
    lp.has_cdi = cdi_sec_out.buf != NULL ? 1u : 0u;
    lp.need_met = (need_metrics || summary.buf != NULL) ? 1u : 0u;
    lp.n_slots = n_slots;
    lp.tol = params->tol == 0.0f ? 1.0e-5f : params->tol;

    bm_aero_buf null_b = {NULL, 0u};
    bm_aero_buf pa_b = params->n_polar > 0u ? polar_alpha : null_b;
    bm_aero_buf pcl_b = params->n_polar > 0u ? polar_cl : null_b;
    bm_aero_buf pcd_b = params->n_polar > 0u ? polar_cd : null_b;

    [enc setComputePipelineState:ctx->cache->pso[K_LL_INIT_S]];
    bind_buf_or_dummy(enc, pa_b, dummy, 0);
    bind_buf_or_dummy(enc, pcl_b, dummy, 1);
    bind_buf_or_dummy(enc, pcd_b, dummy, 2);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&lp length:sizeof lp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (use_m64) {
        [enc setComputePipelineState:ctx->cache->pso[K_LL_SOLVE_M64]];
        bind_buf_or_dummy(enc, chord, dummy, 0);
        bind_buf_or_dummy(enc, twist, dummy, 1);
        bind_buf_or_dummy(enc, wing_cfg, dummy, 2);
        bind_buf_or_dummy(enc, pa_b, dummy, 3);
        bind_buf_or_dummy(enc, pcl_b, dummy, 4);
        bind_buf_or_dummy(enc, pcd_b, dummy, 5);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:7];
        bind_buf_or_dummy(enc, gamma_out, dummy, 8);
        bind_buf_or_dummy(enc, alpha_eff_out, dummy, 9);
        bind_buf_or_dummy(enc, cl_sec_out, dummy, 10);
        bind_buf_or_dummy(enc, cdi_sec_out, dummy, 11);
        bind_buf_or_dummy(enc, wing_out, dummy, 12);
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:13];
        [enc setBuffer:st_buf offset:0u atIndex:14];
        [enc setBytes:&lp length:sizeof lp atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        [enc setComputePipelineState:ctx->cache->pso[K_LL_SOLVE_M256]];
        bind_buf_or_dummy(enc, chord, dummy, 0);
        bind_buf_or_dummy(enc, twist, dummy, 1);
        bind_buf_or_dummy(enc, wing_cfg, dummy, 2);
        bind_buf_or_dummy(enc, pa_b, dummy, 3);
        bind_buf_or_dummy(enc, pcl_b, dummy, 4);
        bind_buf_or_dummy(enc, pcd_b, dummy, 5);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:8];
        bind_buf_or_dummy(enc, gamma_out, dummy, 9);
        bind_buf_or_dummy(enc, alpha_eff_out, dummy, 10);
        bind_buf_or_dummy(enc, cl_sec_out, dummy, 11);
        bind_buf_or_dummy(enc, cdi_sec_out, dummy, 12);
        bind_buf_or_dummy(enc, wing_out, dummy, 13);
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:14];
        [enc setBuffer:st_buf offset:0u atIndex:15];
        [enc setBytes:&lp length:sizeof lp atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(n_slots, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (lp.need_met != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_aero_lifting_line_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf chord, bm_aero_buf twist,
    bm_aero_buf wing_cfg, bm_aero_buf polar_alpha, bm_aero_buf polar_cl,
    bm_aero_buf polar_cd, bm_aero_buf gamma_out, bm_aero_buf alpha_eff_out,
    bm_aero_buf cl_sec_out, bm_aero_buf cdi_sec_out, bm_aero_buf wing_out,
    bm_aero_buf summary, const bm_aero_ll_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_ll_bufs(
        ctx, chord, twist, wing_cfg, polar_alpha, polar_cl, polar_cd, gamma_out,
        alpha_eff_out, cl_sec_out, cdi_sec_out, wing_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = ll_encode_core(ctx, mcb, sc, chord, twist, wing_cfg, polar_alpha,
                        polar_cl, polar_cd, gamma_out, alpha_eff_out,
                        cl_sec_out, cdi_sec_out, wing_out, summary, params, 0u,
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

bm_status bm_gpu_aero_lifting_line_f32(
    bm_gpu_aero *ctx, bm_aero_buf chord, bm_aero_buf twist,
    bm_aero_buf wing_cfg, bm_aero_buf polar_alpha, bm_aero_buf polar_cl,
    bm_aero_buf polar_cd, bm_aero_buf gamma_out, bm_aero_buf alpha_eff_out,
    bm_aero_buf cl_sec_out, bm_aero_buf cdi_sec_out, bm_aero_buf wing_out,
    const bm_aero_ll_params *params, bm_aero_info *info)
{
    int any_priv = 0;
    bm_aero_buf null_buf = {NULL, 0u};
    bm_status st = validate_ll_bufs(
        ctx, chord, twist, wing_cfg, polar_alpha, polar_cl, polar_cd, gamma_out,
        alpha_eff_out, cl_sec_out, cdi_sec_out, wing_out, null_buf, params,
        &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_AERO_CPU || ctx->mode == BM_AERO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_aero_mode eff = ctx->mode;
    if (eff == BM_AERO_AUTO) {
        const uint64_t work = (uint64_t)params->batch * params->n_stations;
        eff = any_priv
                  ? BM_AERO_GPU
                  : (params->batch >= AERO_AUTO_LL_BATCH_LIMIT
                         ? BM_AERO_HETERO
                         : (work <= AERO_AUTO_LL_WORK ? BM_AERO_CPU
                                                      : BM_AERO_GPU));
    }
    const float *pa_p = params->n_polar > 0u ? shared_f32_ro(polar_alpha) : NULL;
    const float *pcl_p = params->n_polar > 0u ? shared_f32_ro(polar_cl) : NULL;
    const float *pcd_p = params->n_polar > 0u ? shared_f32_ro(polar_cd) : NULL;
    if (eff == BM_AERO_CPU) {
        return bm_cpu_aero_lifting_line_f32(
            shared_f32_ro(chord), shared_f32_ro(twist), shared_f32_ro(wing_cfg),
            pa_p, pcl_p, pcd_p, shared_f32_rw(gamma_out),
            shared_f32_rw(alpha_eff_out), shared_f32_rw(cl_sec_out),
            shared_f32_rw(cdi_sec_out), shared_f32_rw(wing_out), params, info);
    }

    const uint32_t B = params->batch, M = params->n_stations;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = M <= 64u ? 0.80 : 0.70;
    if (eff == BM_AERO_HETERO) {
        key = aero_shape_key(HOP_LL, B, M, params->n_polar, params->max_iters);
        double frac = hetero_choose_frac(ctx, HOP_LL, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_aero_lifting_line_f32(
                shared_f32_ro(chord), shared_f32_ro(twist),
                shared_f32_ro(wing_cfg), pa_p, pcl_p, pcd_p,
                shared_f32_rw(gamma_out), shared_f32_rw(alpha_eff_out),
                shared_f32_rw(cl_sec_out), shared_f32_rw(cdi_sec_out),
                shared_f32_rw(wing_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_LL, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            aero_out_stride outs[5] = {
                {gamma_out, (uint64_t)M * 4ull},
                {alpha_eff_out, alpha_eff_out.buf ? (uint64_t)M * 4ull : 0ull},
                {cl_sec_out, cl_sec_out.buf ? (uint64_t)M * 4ull : 0ull},
                {cdi_sec_out, cdi_sec_out.buf ? (uint64_t)M * 4ull : 0ull},
                {wing_out, 8ull * 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 5u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = ll_encode_core(ctx, cb, sc, chord, twist, wing_cfg, polar_alpha,
                        polar_cl, polar_cd, gamma_out, alpha_eff_out,
                        cl_sec_out, cdi_sec_out, wing_out, null_buf, params, 0u,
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
    uint32_t c_mit = 0u, c_conv = 0u;
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_aero_cpu_ll_range(
            shared_f32_ro(chord), shared_f32_ro(twist), shared_f32_ro(wing_cfg),
            pa_p, pcl_p, pcd_p, shared_f32_rw(gamma_out),
            shared_f32_rw(alpha_eff_out), shared_f32_rw(cl_sec_out),
            shared_f32_rw(cdi_sec_out), shared_f32_rw(wing_out), params, split,
            B, &c_mit, &c_conv, &c_tot, &c_aux, &c_sc, &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    if (info != NULL || (split < B && is_probe != 0)) {
        [cb waitUntilCompleted];
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1.0e9;
        gpu_ns = dt > 0.0 ? dt : 0.0;
    } else {
        uint64_t t0 = bm_cpu_now_ns();
        while (sc.doneEvent.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AeroStatHost sh = *(const AeroStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_AERO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_LL, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = sh.max_iters > c_mit ? sh.max_iters : c_mit;
        info->counts[0] = B;
        info->counts[1] = sh.counts[1] + c_conv;
        info->total_value = (double)sh.total + c_tot;
        info->aux_value = (double)sh.aux + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss, (size_t)B * M);
        info->output_peak = (double)sh.peak > c_pk ? (double)sh.peak : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}

// ===========================================================================
// PILLAR 5 GPU & HETERO: Rotor, Propeller & Wind-Turbine BEMT
// ===========================================================================

static bm_status validate_bemt_bufs(
    bm_gpu_aero *ctx, bm_aero_buf blade, bm_aero_buf polar_stall,
    bm_aero_buf op, bm_aero_buf phi_out, bm_aero_buf a_out, bm_aero_buf ap_out,
    bm_aero_buf dt_out, bm_aero_buf dq_out, bm_aero_buf perf_out,
    bm_aero_buf summary, const bm_aero_bemt_params *params, int *any_priv_out)
{
    bm_status st = bm_aero_bemt_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, Nr = params->n_stations;
    const size_t sz_bl = (size_t)(Nr * 8ull * 4ull);
    const size_t sz_op = (size_t)(B * 4ull * 4ull);
    const size_t sz_bn = (size_t)(B * Nr * 4ull);
    const size_t sz_pf = (size_t)(B * 8ull * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)blade.buf, blade.off, sz_bl) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)op.buf, op.off, sz_op) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)phi_out.buf, phi_out.off, sz_bn) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)perf_out.buf, perf_out.off, sz_pf)) {
        return BM_ERR_ARG;
    }
    if (polar_stall.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)polar_stall.buf, polar_stall.off, 16u)) {
        return BM_ERR_ARG;
    }
    if (a_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)a_out.buf, a_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    if (ap_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)ap_out.buf, ap_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    if (dt_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)dt_out.buf, dt_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    if (dq_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)dq_out.buf, dq_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, AERO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    aero_mtl_range ins[3] = {
        {(__bridge id<MTLBuffer>)blade.buf, blade.off, sz_bl},
        {(__bridge id<MTLBuffer>)polar_stall.buf, polar_stall.off, polar_stall.buf ? 16u : 0u},
        {(__bridge id<MTLBuffer>)op.buf, op.off, sz_op},
    };
    aero_mtl_range outs[7] = {
        {(__bridge id<MTLBuffer>)phi_out.buf, phi_out.off, sz_bn},
        {(__bridge id<MTLBuffer>)a_out.buf, a_out.off, a_out.buf ? sz_bn : 0u},
        {(__bridge id<MTLBuffer>)ap_out.buf, ap_out.off, ap_out.buf ? sz_bn : 0u},
        {(__bridge id<MTLBuffer>)dt_out.buf, dt_out.off, dt_out.buf ? sz_bn : 0u},
        {(__bridge id<MTLBuffer>)dq_out.buf, dq_out.off, dq_out.buf ? sz_bn : 0u},
        {(__bridge id<MTLBuffer>)perf_out.buf, perf_out.off, sz_pf},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? AERO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 3u; i++) if (is_private_buf(ins[i].buf)) priv = 1;
        for (size_t i = 0u; i < 7u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status bemt_encode_core(
    bm_gpu_aero *ctx, id<MTLCommandBuffer> cb, BmAeroScratch *sc,
    bm_aero_buf blade, bm_aero_buf polar_stall, bm_aero_buf op,
    bm_aero_buf phi_out, bm_aero_buf a_out, bm_aero_buf ap_out,
    bm_aero_buf dt_out, bm_aero_buf dq_out, bm_aero_buf perf_out,
    bm_aero_buf summary, const bm_aero_bemt_params *params, uint32_t b0,
    uint32_t b1, int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    if (!pso_fits_sg32(ctx->cache, K_BEMT_VAL_BLADE, 128u) ||
        !pso_fits_sg32(ctx->cache, K_BEMT_SOLVE, 128u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    aero_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)nb * 5u * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(AeroStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(AeroStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1) threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    const uint32_t tg_sz = params->n_stations <= 32u ? 32u
                           : (params->n_stations <= 64u ? 64u : 128u);
    AeroBemtP bp;
    memset(&bp, 0, sizeof bp);
    bp.b0 = b0;
    bp.b1 = b1;
    bp.Nr = params->n_stations;
    bp.nb = params->n_blades;
    bp.regime = (uint32_t)params->regime;
    bp.no_tip = (params->flags & BM_AERO_BEMT_FLAG_NO_TIP_LOSS) != 0u ? 1u : 0u;
    bp.has_ps = polar_stall.buf != NULL ? 1u : 0u;
    bp.max_iters = params->max_iters == 0u ? 60u : params->max_iters;
    bp.has_a = a_out.buf != NULL ? 1u : 0u;
    bp.has_ap = ap_out.buf != NULL ? 1u : 0u;
    bp.has_dt = dt_out.buf != NULL ? 1u : 0u;
    bp.has_dq = dq_out.buf != NULL ? 1u : 0u;
    bp.need_met = (need_metrics || summary.buf != NULL) ? 1u : 0u;
    bp.tg_size = tg_sz;
    bp.r_hub = params->r_hub;
    bp.r_tip = params->r_tip;
    bp.tol = params->tol == 0.0f ? 1.0e-6f : params->tol;

    [enc setComputePipelineState:ctx->cache->pso[K_BEMT_VAL_BLADE]];
    bind_buf_or_dummy(enc, blade, dummy, 0);
    bind_buf_or_dummy(enc, polar_stall, dummy, 1);
    [enc setBuffer:st_buf offset:0u atIndex:2];
    [enc setBytes:&bp length:sizeof bp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_BEMT_SOLVE]];
    bind_buf_or_dummy(enc, blade, dummy, 0);
    bind_buf_or_dummy(enc, polar_stall, dummy, 1);
    bind_buf_or_dummy(enc, op, dummy, 2);
    bind_buf_or_dummy(enc, phi_out, dummy, 3);
    bind_buf_or_dummy(enc, a_out, dummy, 4);
    bind_buf_or_dummy(enc, ap_out, dummy, 5);
    bind_buf_or_dummy(enc, dt_out, dummy, 6);
    bind_buf_or_dummy(enc, dq_out, dummy, 7);
    bind_buf_or_dummy(enc, perf_out, dummy, 8);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:9];
    [enc setBuffer:st_buf offset:0u atIndex:10];
    [enc setBytes:&bp length:sizeof bp atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];

    if (bp.need_met != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_aero_bemt_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf blade, bm_aero_buf polar_stall,
    bm_aero_buf op, bm_aero_buf phi_out, bm_aero_buf a_out, bm_aero_buf ap_out,
    bm_aero_buf dt_out, bm_aero_buf dq_out, bm_aero_buf perf_out,
    bm_aero_buf summary, const bm_aero_bemt_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_bemt_bufs(
        ctx, blade, polar_stall, op, phi_out, a_out, ap_out, dt_out, dq_out,
        perf_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = bemt_encode_core(ctx, mcb, sc, blade, polar_stall, op, phi_out, a_out,
                          ap_out, dt_out, dq_out, perf_out, summary, params, 0u,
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

bm_status bm_gpu_aero_bemt_f32(bm_gpu_aero *ctx, bm_aero_buf blade,
                               bm_aero_buf polar_stall, bm_aero_buf op,
                               bm_aero_buf phi_out, bm_aero_buf a_out,
                               bm_aero_buf ap_out, bm_aero_buf dt_out,
                               bm_aero_buf dq_out, bm_aero_buf perf_out,
                               const bm_aero_bemt_params *params,
                               bm_aero_info *info)
{
    int any_priv = 0;
    bm_aero_buf null_buf = {NULL, 0u};
    bm_status st = validate_bemt_bufs(
        ctx, blade, polar_stall, op, phi_out, a_out, ap_out, dt_out, dq_out,
        perf_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_AERO_CPU || ctx->mode == BM_AERO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_aero_mode eff = ctx->mode;
    if (eff == BM_AERO_AUTO) {
        const uint64_t work = (uint64_t)params->batch * params->n_stations;
        eff = any_priv
                  ? BM_AERO_GPU
                  : (params->batch >= AERO_AUTO_BEMT_BATCH_LIMIT
                         ? BM_AERO_HETERO
                         : (work <= AERO_AUTO_BEMT_WORK ? BM_AERO_CPU
                                                        : BM_AERO_GPU));
    }
    if (eff == BM_AERO_CPU) {
        return bm_cpu_aero_bemt_f32(
            shared_f32_ro(blade), shared_f32_ro(polar_stall), shared_f32_ro(op),
            shared_f32_rw(phi_out), shared_f32_rw(a_out), shared_f32_rw(ap_out),
            shared_f32_rw(dt_out), shared_f32_rw(dq_out),
            shared_f32_rw(perf_out), params, info);
    }

    const uint32_t B = params->batch, Nr = params->n_stations;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.80;
    if (eff == BM_AERO_HETERO) {
        key = aero_shape_key(HOP_BEMT, B, Nr, (uint64_t)params->regime,
                             params->flags);
        double frac = hetero_choose_frac(ctx, HOP_BEMT, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_aero_bemt_f32(
                shared_f32_ro(blade), shared_f32_ro(polar_stall),
                shared_f32_ro(op), shared_f32_rw(phi_out), shared_f32_rw(a_out),
                shared_f32_rw(ap_out), shared_f32_rw(dt_out),
                shared_f32_rw(dq_out), shared_f32_rw(perf_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_BEMT, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            aero_out_stride outs[6] = {
                {phi_out, (uint64_t)Nr * 4ull},
                {a_out, a_out.buf ? (uint64_t)Nr * 4ull : 0ull},
                {ap_out, ap_out.buf ? (uint64_t)Nr * 4ull : 0ull},
                {dt_out, dt_out.buf ? (uint64_t)Nr * 4ull : 0ull},
                {dq_out, dq_out.buf ? (uint64_t)Nr * 4ull : 0ull},
                {perf_out, 8ull * 4ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 6u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = bemt_encode_core(ctx, cb, sc, blade, polar_stall, op, phi_out, a_out,
                          ap_out, dt_out, dq_out, perf_out, null_buf, params,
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
    uint32_t c_conv = 0u;
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_aero_cpu_bemt_range(
            shared_f32_ro(blade), shared_f32_ro(polar_stall), shared_f32_ro(op),
            shared_f32_rw(phi_out), shared_f32_rw(a_out), shared_f32_rw(ap_out),
            shared_f32_rw(dt_out), shared_f32_rw(dq_out),
            shared_f32_rw(perf_out), params, split, B, &c_conv, &c_tot, &c_aux,
            &c_sc, &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    if (info != NULL || (split < B && is_probe != 0)) {
        [cb waitUntilCompleted];
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1.0e9;
        gpu_ns = dt > 0.0 ? dt : 0.0;
    } else {
        uint64_t t0 = bm_cpu_now_ns();
        while (sc.doneEvent.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AeroStatHost sh = *(const AeroStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && eff == BM_AERO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_BEMT, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->counts[0] = B;
        info->counts[1] = sh.counts[1] + c_conv;
        info->total_value = (double)sh.total + c_tot;
        info->aux_value = (double)sh.aux + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss, (size_t)B * Nr);
        info->output_peak = (double)sh.peak > c_pk ? (double)sh.peak : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}

// ===========================================================================
// PILLAR 6 GPU & HETERO: Unsteady Theodorsen & p-k Aeroelastic Flutter
// ===========================================================================

static bm_status validate_flutter_bufs(
    bm_gpu_aero *ctx, bm_aero_buf M, bm_aero_buf C, bm_aero_buf K,
    bm_aero_buf Q0, bm_aero_buf Q1, bm_aero_buf Q2, bm_aero_buf Qc,
    bm_aero_buf Qc1, bm_aero_buf flight, bm_aero_buf omega_out,
    bm_aero_buf damp_out, bm_aero_buf k_out, bm_aero_buf ck_out,
    bm_aero_buf flutter_out, bm_aero_buf summary,
    const bm_aero_flutter_params *params, int *any_priv_out)
{
    bm_status st = bm_aero_flutter_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, Nm = params->n_modes;
    const uint64_t ns = params->n_speeds == 0u ? 1ull : (uint64_t)params->n_speeds;
    const uint64_t mat_b =
        (params->flags & BM_AERO_FLUTTER_FLAG_SHARED_MATS) ? 1ull : B;
    const size_t sz_m = (size_t)(mat_b * Nm * Nm * 4ull);
    const size_t sz_fl = (size_t)(B * 4ull * 4ull);
    const size_t sz_bn = (size_t)(B * Nm * 4ull);
    const size_t sz_ck = (size_t)(B * Nm * 2ull * 4ull);
    const size_t sz_fo = (size_t)((B / ns) * 4ull * 4ull);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)M.buf, M.off, sz_m) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)K.buf, K.off, sz_m) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)flight.buf, flight.off, sz_fl) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)omega_out.buf, omega_out.off, sz_bn) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)damp_out.buf, damp_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    const bm_aero_buf opt_m[6] = {C, Q0, Q1, Q2, Qc, Qc1};
    for (int i = 0; i < 6; i++) {
        if (opt_m[i].buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)opt_m[i].buf, opt_m[i].off, sz_m)) {
            return BM_ERR_ARG;
        }
    }
    if (k_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)k_out.buf, k_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    if (ck_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)ck_out.buf, ck_out.off, sz_ck)) {
        return BM_ERR_ARG;
    }
    if (flutter_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)flutter_out.buf, flutter_out.off, sz_fo)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off, AERO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    aero_mtl_range ins[9] = {
        {(__bridge id<MTLBuffer>)M.buf, M.off, sz_m},
        {(__bridge id<MTLBuffer>)C.buf, C.off, C.buf ? sz_m : 0u},
        {(__bridge id<MTLBuffer>)K.buf, K.off, sz_m},
        {(__bridge id<MTLBuffer>)Q0.buf, Q0.off, Q0.buf ? sz_m : 0u},
        {(__bridge id<MTLBuffer>)Q1.buf, Q1.off, Q1.buf ? sz_m : 0u},
        {(__bridge id<MTLBuffer>)Q2.buf, Q2.off, Q2.buf ? sz_m : 0u},
        {(__bridge id<MTLBuffer>)Qc.buf, Qc.off, Qc.buf ? sz_m : 0u},
        {(__bridge id<MTLBuffer>)Qc1.buf, Qc1.off, Qc1.buf ? sz_m : 0u},
        {(__bridge id<MTLBuffer>)flight.buf, flight.off, sz_fl},
    };
    aero_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)omega_out.buf, omega_out.off, sz_bn},
        {(__bridge id<MTLBuffer>)damp_out.buf, damp_out.off, sz_bn},
        {(__bridge id<MTLBuffer>)k_out.buf, k_out.off, k_out.buf ? sz_bn : 0u},
        {(__bridge id<MTLBuffer>)ck_out.buf, ck_out.off, ck_out.buf ? sz_ck : 0u},
        {(__bridge id<MTLBuffer>)flutter_out.buf, flutter_out.off, flutter_out.buf ? sz_fo : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, summary.buf ? AERO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 9u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 9u; i++) if (is_private_buf(ins[i].buf)) priv = 1;
        for (size_t i = 0u; i < 6u; i++) if (is_private_buf(outs[i].buf)) priv = 1;
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status flutter_encode_core(
    bm_gpu_aero *ctx, id<MTLCommandBuffer> cb, BmAeroScratch *sc,
    bm_aero_buf M, bm_aero_buf C, bm_aero_buf K, bm_aero_buf Q0, bm_aero_buf Q1,
    bm_aero_buf Q2, bm_aero_buf Qc, bm_aero_buf Qc1, bm_aero_buf flight,
    bm_aero_buf omega_out, bm_aero_buf damp_out, bm_aero_buf k_out,
    bm_aero_buf ck_out, bm_aero_buf flutter_out, bm_aero_buf summary,
    const bm_aero_flutter_params *params, uint32_t b0, uint32_t b1,
    int do_summary_kernel, int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0, Nm = params->n_modes;
    const uint32_t N2 = Nm * 2u;
    const uint32_t ns = params->n_speeds == 0u ? 1u : params->n_speeds;
    if (!pso_fits_sg32(ctx->cache, K_FLUT_S1, 32u) ||
        !pso_fits_sg32(ctx->cache, K_FLUT_S2, 32u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }

    aero_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] =
        Nm <= 16u ? 64u : ((size_t)nb * N2 * N2 * sizeof(float));
    need.priv[SC_1] = (size_t)nb * (2u + N2) * sizeof(float);
    need.priv[SC_2] = (size_t)nb * Nm * 5u * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(AeroStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t sw = (uint32_t)(sizeof(AeroStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&sw length:sizeof sw atIndex:1];
    [enc dispatchThreads:MTLSizeMake(sw, 1, 1) threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

    AeroFlutP fp;
    memset(&fp, 0, sizeof fp);
    fp.b0 = b0;
    fp.b1 = b1;
    fp.Nm = Nm;
    fp.n_speeds = ns;
    fp.shared_mats =
        (params->flags & BM_AERO_FLUTTER_FLAG_SHARED_MATS) != 0u ? 1u : 0u;
    fp.max_iters = params->max_iters == 0u ? 20u : params->max_iters;
    fp.mat_mask = (C.buf ? 1u : 0u) | (Q0.buf ? 2u : 0u) | (Q1.buf ? 4u : 0u) |
                  (Q2.buf ? 8u : 0u) | (Qc.buf ? 16u : 0u) |
                  (Qc1.buf ? 32u : 0u);
    fp.out_mask = (k_out.buf ? 1u : 0u) | (ck_out.buf ? 2u : 0u) |
                  (flutter_out.buf ? 4u : 0u);
    fp.need_met = (need_metrics || summary.buf != NULL) ? 1u : 0u;
    fp.tol = params->tol == 0.0f ? 1.0e-5f : params->tol;

    [enc setComputePipelineState:ctx->cache->pso[K_FLUT_S1]];
    bind_buf_or_dummy(enc, M, dummy, 0);
    bind_buf_or_dummy(enc, C, dummy, 1);
    bind_buf_or_dummy(enc, K, dummy, 2);
    bind_buf_or_dummy(enc, Q0, dummy, 3);
    bind_buf_or_dummy(enc, Q1, dummy, 4);
    bind_buf_or_dummy(enc, Q2, dummy, 5);
    bind_buf_or_dummy(enc, Qc, dummy, 6);
    bind_buf_or_dummy(enc, Qc1, dummy, 7);
    bind_buf_or_dummy(enc, flight, dummy, 8);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:9];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:10];
    [enc setBuffer:st_buf offset:0u atIndex:11];
    [enc setBytes:&fp length:sizeof fp atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_FLUT_S2]];
    bind_buf_or_dummy(enc, M, dummy, 0);
    bind_buf_or_dummy(enc, C, dummy, 1);
    bind_buf_or_dummy(enc, K, dummy, 2);
    bind_buf_or_dummy(enc, Q0, dummy, 3);
    bind_buf_or_dummy(enc, Q1, dummy, 4);
    bind_buf_or_dummy(enc, Q2, dummy, 5);
    bind_buf_or_dummy(enc, Qc, dummy, 6);
    bind_buf_or_dummy(enc, Qc1, dummy, 7);
    bind_buf_or_dummy(enc, flight, dummy, 8);
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:9];
    bind_buf_or_dummy(enc, omega_out, dummy, 10);
    bind_buf_or_dummy(enc, damp_out, dummy, 11);
    bind_buf_or_dummy(enc, k_out, dummy, 12);
    bind_buf_or_dummy(enc, ck_out, dummy, 13);
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:14];
    [enc setBuffer:st_buf offset:0u atIndex:15];
    [enc setBytes:&fp length:sizeof fp atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(Nm, nb, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (do_summary_kernel) {
        uint32_t n_sw = nb / ns;
        if (n_sw > 0u) {
            uint32_t tg = n_sw < 64u ? n_sw : 64u;
            [enc setComputePipelineState:ctx->cache->pso[K_FLUT_SUM]];
            bind_buf_or_dummy(enc, flight, dummy, 0);
            bind_buf_or_dummy(enc, omega_out, dummy, 1);
            bind_buf_or_dummy(enc, damp_out, dummy, 2);
            bind_buf_or_dummy(enc, flutter_out, dummy, 3);
            [enc setBuffer:st_buf offset:0u atIndex:4];
            [enc setBytes:&fp length:sizeof fp atIndex:5];
            [enc dispatchThreads:MTLSizeMake(n_sw, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }

    if (fp.need_met != 0u) {
        uint32_t n_met = nb * Nm;
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&n_met length:sizeof n_met atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (summary.buf != NULL) {
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_aero_flutter_pk_f32_encode(
    bm_gpu_aero *ctx, void *cb, bm_aero_buf M, bm_aero_buf C, bm_aero_buf K,
    bm_aero_buf Q0, bm_aero_buf Q1, bm_aero_buf Q2, bm_aero_buf Qc,
    bm_aero_buf Qc1, bm_aero_buf flight, bm_aero_buf omega_out,
    bm_aero_buf damp_out, bm_aero_buf k_out, bm_aero_buf ck_out,
    bm_aero_buf flutter_out, bm_aero_buf summary,
    const bm_aero_flutter_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = validate_flutter_bufs(
        ctx, M, C, K, Q0, Q1, Q2, Qc, Qc1, flight, omega_out, damp_out, k_out,
        ck_out, flutter_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = flutter_encode_core(ctx, mcb, sc, M, C, K, Q0, Q1, Q2, Qc, Qc1, flight,
                             omega_out, damp_out, k_out, ck_out, flutter_out,
                             summary, params, 0u, params->batch, 1,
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

bm_status bm_gpu_aero_flutter_pk_f32(
    bm_gpu_aero *ctx, bm_aero_buf M, bm_aero_buf C, bm_aero_buf K,
    bm_aero_buf Q0, bm_aero_buf Q1, bm_aero_buf Q2, bm_aero_buf Qc,
    bm_aero_buf Qc1, bm_aero_buf flight, bm_aero_buf omega_out,
    bm_aero_buf damp_out, bm_aero_buf k_out, bm_aero_buf ck_out,
    bm_aero_buf flutter_out, const bm_aero_flutter_params *params,
    bm_aero_info *info)
{
    int any_priv = 0;
    bm_aero_buf null_buf = {NULL, 0u};
    bm_status st = validate_flutter_bufs(
        ctx, M, C, K, Q0, Q1, Q2, Qc, Qc1, flight, omega_out, damp_out, k_out,
        ck_out, flutter_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_AERO_CPU || ctx->mode == BM_AERO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_aero_mode eff = ctx->mode;
    if (eff == BM_AERO_AUTO) {
        const uint64_t nm = params->n_modes;
        const uint64_t work = (uint64_t)params->batch * nm * nm * nm;
        eff = any_priv ? BM_AERO_GPU
                       : (params->batch >= AERO_AUTO_FLUT_BATCH_LIMIT
                              ? BM_AERO_HETERO
                              : ((nm <= AERO_AUTO_FLUT_MODES ||
                                  work <= AERO_AUTO_FLUT_WORK)
                                     ? BM_AERO_CPU
                                     : BM_AERO_GPU));
    }
    if (eff == BM_AERO_CPU) {
        return bm_cpu_aero_flutter_pk_f32(
            shared_f32_ro(M), shared_f32_ro(C), shared_f32_ro(K),
            shared_f32_ro(Q0), shared_f32_ro(Q1), shared_f32_ro(Q2),
            shared_f32_ro(Qc), shared_f32_ro(Qc1), shared_f32_ro(flight),
            shared_f32_rw(omega_out), shared_f32_rw(damp_out),
            shared_f32_rw(k_out), shared_f32_rw(ck_out),
            shared_f32_rw(flutter_out), params, info);
    }

    const uint32_t B = params->batch, Nm = params->n_modes;
    const uint32_t ns = params->n_speeds == 0u ? 1u : params->n_speeds;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.80;
    if (eff == BM_AERO_HETERO) {
        key = aero_shape_key(HOP_FLUT, B, Nm, ns, params->flags);
        double frac = hetero_choose_frac(ctx, HOP_FLUT, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_aero_flutter_pk_f32(
                shared_f32_ro(M), shared_f32_ro(C), shared_f32_ro(K),
                shared_f32_ro(Q0), shared_f32_ro(Q1), shared_f32_ro(Q2),
                shared_f32_ro(Qc), shared_f32_ro(Qc1), shared_f32_ro(flight),
                shared_f32_rw(omega_out), shared_f32_rw(damp_out),
                shared_f32_rw(k_out), shared_f32_rw(ck_out),
                shared_f32_rw(flutter_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_FLUT, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            aero_out_stride outs[4] = {
                {omega_out, (uint64_t)Nm * 4ull},
                {damp_out, (uint64_t)Nm * 4ull},
                {k_out, k_out.buf ? (uint64_t)Nm * 4ull : 0ull},
                {ck_out, ck_out.buf ? (uint64_t)Nm * 2ull * 4ull : 0ull},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmAeroScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = flutter_encode_core(ctx, cb, sc, M, C, K, Q0, Q1, Q2, Qc, Qc1, flight,
                             omega_out, damp_out, k_out, ck_out, flutter_out,
                             null_buf, params, 0u, split, split == B ? 1 : 0,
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
    uint32_t c_mit = 0u, c_unst = 0u;
    double c_ns = 0.0, c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_aero_cpu_flutter_range(
            shared_f32_ro(M), shared_f32_ro(C), shared_f32_ro(K),
            shared_f32_ro(Q0), shared_f32_ro(Q1), shared_f32_ro(Q2),
            shared_f32_ro(Qc), shared_f32_ro(Qc1), shared_f32_ro(flight),
            shared_f32_rw(omega_out), shared_f32_rw(damp_out),
            shared_f32_rw(k_out), shared_f32_rw(ck_out), params, split, B,
            &c_mit, &c_unst, &c_tot, &c_aux, &c_sc, &c_ss, &c_pk);
        c_ns = (double)(bm_cpu_now_ns() - ct0);
    }

    double gpu_ns = 0.0;
    if (info != NULL || (split < B && is_probe != 0)) {
        [cb waitUntilCompleted];
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1.0e9;
        gpu_ns = dt > 0.0 ? dt : 0.0;
    } else {
        uint64_t t0 = bm_cpu_now_ns();
        while (sc.doneEvent.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > AERO_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    bm_status gst = cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    AeroStatHost sh = *(const AeroStatHost *)sc->_sh[SH_STAT].contents;
    [ctx->pool recycle:sc];
    if (gst == BM_OK) gst = flags_to_status(sh.status_flags);
    st = merge_err(gst, cst);
    if (st == BM_OK && split < B) {
        bm_aero_cpu_flutter_fill_summary(
            shared_f32_ro(flight), shared_f32_rw(omega_out),
            shared_f32_rw(damp_out), shared_f32_rw(flutter_out), B, Nm, ns);
    }
    if (st == BM_OK && eff == BM_AERO_HETERO && is_probe != 0) {
        hetero_record(ctx, HOP_FLUT, key, split, B - split,
                      split == B ? wall_ns : gpu_ns, c_ns, wall_ns, init_frac);
    }
    if (st == BM_OK && info != NULL) {
        uint32_t unst_tot = sh.counts[1] + c_unst;
        if (split < B) {
            const float *dm = shared_f32_ro(damp_out);
            uint32_t g_unst = 0u;
            for (uint32_t b = 0u; b < split; b++) {
                for (uint32_t m = 0u; m < Nm; m++) {
                    if (dm[(size_t)b * Nm + m] > 0.0f) {
                        g_unst++;
                        break;
                    }
                }
            }
            unst_tot = g_unst + c_unst;
        }
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = sh.max_iters > c_mit ? sh.max_iters : c_mit;
        info->counts[0] = B;
        info->counts[1] = unst_tot;
        info->total_value = (double)sh.total + c_tot;
        info->aux_value = (double)sh.aux + c_aux;
        info->output_rms =
            merge_ssq_rms(sh.ssq.sc, sh.ssq.ss, c_sc, c_ss, (size_t)B * Nm);
        info->output_peak = (double)sh.peak > c_pk ? (double)sh.peak : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return st;
}
