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

#include <baremetal/timing.h>
#include <baremetal/xray.h>

#define BM_XRAY_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers and range workers from src/cpu_xray.c
BM_XRAY_HIDDEN uint32_t bm_xray_pcores(void);
BM_XRAY_HIDDEN bm_status bm_xray_cpu_sfac_range(
    const float *hkl_in, const float *atoms_in, const uint32_t *atom_types_in,
    const float *cm_in, const float *aniso_in, const float *f_obs_in,
    float *f_out, const bm_xray_sfac_params *p, uint32_t r0, uint32_t r1,
    double *tot_out, double *rf_num_out, double *rf_den_out, double *sc_out,
    double *ss_out, double *pk_out);
BM_XRAY_HIDDEN bm_status bm_xray_cpu_debye_qrange(
    const float *atoms_in, const uint32_t *atom_types_in, const float *cm_in,
    const float *q_in, float *iq_out, float *sq_out,
    const bm_xray_debye_params *p, uint32_t q0, uint32_t q1, double *tot_out,
    double *sc_out, double *ss_out, double *pk_out);
BM_XRAY_HIDDEN bm_status bm_xray_cpu_debye_gr(
    const float *q_in, const float *sq_in, const float *r_in, float *gr_out,
    uint32_t n_q, uint32_t n_r, uint32_t flags, double *gr_peak_out);
BM_XRAY_HIDDEN bm_status bm_xray_cpu_rietveld_range(
    const float *two_theta_in, const float *peaks_in,
    const float *init_params_in, const float *y_obs_in, const float *weights_in,
    float *y_calc_out, float *params_out, float *metrics_out, float *jac_out,
    const bm_xray_rietveld_params *p, uint32_t s0, uint32_t s1,
    uint32_t *max_it_out, uint32_t *conv_out, double *tot_out, double *rwp_out,
    double *sc_out, double *ss_out, double *pk_out);
BM_XRAY_HIDDEN bm_status bm_xray_cpu_bloch_range(
    const float *sg_in, const float *u_mat_in, const float *thick_in,
    float *psi_out, float *intensity_out, float *gamma_out,
    const bm_xray_bloch_params *p, uint32_t b0, uint32_t b1, double *tot_out,
    double *sc_out, double *ss_out, double *pk_out);
BM_XRAY_HIDDEN bm_status bm_xray_cpu_saxs_range(
    const float *q_in, const float *models_in, const float *i_exp_in,
    const float *sigma_exp_in, float *iq_out, float *metrics_out,
    const bm_xray_saxs_params *p, uint32_t m0, uint32_t m1, double *tot_out,
    double *chi2_out, double *sc_out, double *ss_out, double *pk_out);

#define XR_GPU_SPIN_LIMIT_NS 500000ull
#define XR_POOL_KEEP 8u
#define XR_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define XR_SUM_BYTES ((size_t)BM_XRAY_SUMMARY_WORDS * sizeof(uint32_t))
#define XR_ST_NONFINITE 1u
#define XR_ST_RANGE 2u
#define XR_ST_MEMORY 4u
#define XR_PI 3.14159265358979323846264338327950288
#define XR_TWO_PI 6.28318530717958647692528676655900577

// DVFS-aware HETERO calibration constants
#define XR_HETERO_SLOTS 16u
#define XR_HETERO_OPS 5u
#define XR_HETERO_CAL_CALLS 4u
#define XR_HETERO_WINDOW 64u
#define XR_HETERO_ALONE_TICK 32u
#define XR_HETERO_MIN_FRAC 0.05
#define XR_HETERO_MAX_FRAC 0.97
#define XR_HETERO_HYSTERESIS 0.02
#define XR_HETERO_RATE_ALPHA 0.50
#define XR_HETERO_SNAP_RATIO 1.25

enum {
    XOP_SFAC = 0,
    XOP_DEBYE = 1,
    XOP_RIET = 2,
    XOP_BLOCH = 3,
    XOP_SAXS = 4,
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_xray_mode m)
{
    return m >= BM_XRAY_AUTO && m <= BM_XRAY_HETERO;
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

typedef struct xr_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} xr_mtl_range;

static inline int mtl_ranges_overlap(xr_mtl_range a, xr_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const xr_mtl_range *outs, size_t n_outs,
                              const xr_mtl_range *ins, size_t n_ins)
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
    if ((f & XR_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & XR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & XR_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct xr_out_stride {
    bm_xray_buf buf;
    uint64_t item_bytes;
} xr_out_stride;

// Finds nearest 128B cache-line-aligned interior split across all writable
// output buffers; strictly rejects any unaligned writable buffer offset.
static uint32_t choose_aligned_split(uint32_t total, double frac,
                                     const xr_out_stride *outs, size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    for (size_t k = 0u; k < n_outs; k++) {
        if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) continue;
        if ((outs[k].buf.off & 127u) != 0u) return 0u;
    }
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

// Quantization-aware HETERO split selection: snaps to 100% GPU or 100% CPU
// when 128B alignment forces the slower side past the faster side's solo time.
static uint32_t choose_hetero_split(uint32_t total, double frac,
                                    const xr_out_stride *outs, size_t n_outs,
                                    int allow_snap)
{
    uint32_t split = choose_aligned_split(total, frac, outs, n_outs);
    if (split == 0u) return (frac >= 0.5) ? total : 0u;
    if (allow_snap && split < total) {
        if (frac >= 0.5 &&
            (double)(total - split) * frac >= (double)total * (1.0 - frac)) {
            return total;
        }
        if (frac < 0.5 &&
            (double)split * (1.0 - frac) >= (double)total * frac) {
            return 0u;
        }
    }
    return split;
}

static inline const float *shared_f32_ro(bm_xray_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_xray_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline const uint32_t *shared_u32_ro(bm_xray_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const uint32_t *)((const uint8_t *)mb.contents + b.off);
}

// ---------------------------------------------------------------------------
// Shared Host / Device Parameter & Status Structs (16B-aligned)
// ---------------------------------------------------------------------------

typedef struct XrSsq {
    float sc;
    float ss;
} XrSsq;

typedef struct XrStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t pad0;
    float total;
    float aux;
    float peak;
    float aux2;
    XrSsq ssq;
    uint32_t pad1;
    uint32_t pad2;
} XrStatHost;

typedef struct XrSfacP {
    uint32_t n_refl, n_atoms, n_types, r0;
    uint32_t r1, mask, want_stats, pad0;
    // mask: 1=has_aniso, 2=has_obs
    float g11, g22, g33, g12;
    float g13, g23, f_scale, pad1;
} XrSfacP;

typedef struct XrDebyeP {
    uint32_t n_atoms, n_types, n_q, n_r;
    uint32_t q0, q1, n_blocks, mask;
    // mask: 1=has_sq, 2=has_gr, 4=lorch, 8=want_stats
} XrDebyeP;

typedef struct XrRietP {
    uint32_t n_scans, n_pts, n_peaks, n_bg;
    uint32_t max_iters, refine_mask, s0, s1;
    uint32_t mask, want_stats, pad0, pad1;
    // mask: 1=has_yobs, 2=has_wt, 4=has_metrics, 8=has_jac, 16=fixed_iters
    float wavelength, damping, tol, pad2;
} XrRietP;

typedef struct XrCdiP {
    uint32_t nx, ny, nz, n_iters;
    uint32_t algo, iter_idx, inv, mask;
    // mask: 1=real_pos, 2=has_errors, 4=fuse_next_fftx
    float beta, inv_n, pad0, pad1;
} XrCdiP;

typedef struct XrBlochP {
    uint32_t n_tilts, n_beams, n_thick, inc_beam;
    uint32_t b0, b1, mask, want_stats;
    // mask: 1=has_intensity, 2=has_gamma
    float two_k, pad0, pad1, pad2;
} XrBlochP;

typedef struct XrSaxsP {
    uint32_t n_models, n_q, shape, pd_dist;
    uint32_t pd_pts, m0, m1, mask;
    // mask: 1=has_exp, 2=has_metrics, 4=want_stats
} XrSaxsP;

typedef struct XrRedP {
    uint32_t count, stride, offset_el, pad0;
} XrRedP;

typedef struct XrSumP {
    uint32_t items, iters_def, mode, pad0;
    // mode: 0=plain, 1=rfactor (aux/aux2), 2=div_items_tot, 3=div_items_both
    uint32_t div_tot, div_aux, rms_n, pad1;
} XrSumP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Helpers, df2, Stats, Pillar 1 (sfac), Pillar 2 (debye),
//             Pillar 3 (rietveld)
// ---------------------------------------------------------------------------

static NSString *xray_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define XR_ST_NONFINITE 1u\n"
        "#define XR_ST_RANGE 2u\n"
        "#define XR_ST_MEMORY 4u\n"
        "#define XR_PI 3.14159265358979323846f\n"
        "#define XR_TWO_PI 6.28318530717958647693f\n"
        "#define XR_RAD2DEG 57.2957795130823208768f\n"
        "#define XR_LN2 0.69314718055994530942f\n"
        "#define XR_SQRT_LN2_PI 0.46971863934982566689f\n"
        "#define XR_FLT_MIN 1.17549435e-38f\n"
        "\n"
        "struct XrSsq { float sc; float ss; };\n"
        "struct XrStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint pad0;\n"
        "    atomic_uint total_u;\n"
        "    atomic_uint aux_u;\n"
        "    atomic_uint peak_u;\n"
        "    atomic_uint aux2_u;\n"
        "    XrSsq ssq;\n"
        "    uint pad1;\n"
        "    uint pad2;\n"
        "};\n"
        "struct XrSfacP {\n"
        "    uint n_refl, n_atoms, n_types, r0;\n"
        "    uint r1, mask, want_stats, pad0;\n"
        "    float g11, g22, g33, g12;\n"
        "    float g13, g23, f_scale, pad1;\n"
        "};\n"
        "struct XrDebyeP {\n"
        "    uint n_atoms, n_types, n_q, n_r;\n"
        "    uint q0, q1, n_blocks, mask;\n"
        "};\n"
        "struct XrRietP {\n"
        "    uint n_scans, n_pts, n_peaks, n_bg;\n"
        "    uint max_iters, refine_mask, s0, s1;\n"
        "    uint mask, want_stats, pad0, pad1;\n"
        "    float wavelength, damping, tol, pad2;\n"
        "};\n"
        "struct XrCdiP {\n"
        "    uint nx, ny, nz, n_iters;\n"
        "    uint algo, iter_idx, inv, mask;\n"
        "    float beta, inv_n, pad0, pad1;\n"
        "};\n"
        "struct XrBlochP {\n"
        "    uint n_tilts, n_beams, n_thick, inc_beam;\n"
        "    uint b0, b1, mask, want_stats;\n"
        "    float two_k, pad0, pad1, pad2;\n"
        "};\n"
        "struct XrSaxsP {\n"
        "    uint n_models, n_q, shape, pd_dist;\n"
        "    uint pd_pts, m0, m1, mask;\n"
        "};\n"
        "struct XrRedP { uint count, stride, offset_el, mode; };\n"
        "struct XrSumP { uint items, iters_def, mode, pad0; uint div_tot, div_aux, rms_n, pad1; };\n"
        "\n"
        "static inline void xr_mark(device XrStat *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline bool xr_pos_f32(float v) {\n"
        "    if (!isfinite(v) || !(v >= XR_FLT_MIN)) return false;\n"
        "    float inv = 1.0f / v;\n"
        "    return isfinite(inv) && inv > 0.0f;\n"
        "}\n"
        "static inline bool xr_prod_pos_f32(float a, float b) {\n"
        "    if (!isfinite(a) || !isfinite(b)) return false;\n"
        "    return xr_pos_f32(a * b);\n"
        "}\n"
        "static inline float xr_hypot2(float a, float b) {\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float mx = aa > ab ? aa : ab;\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float ra = a / mx, rb = b / mx;\n"
        "    return mx * sqrt(ra * ra + rb * rb);\n"
        "}\n"
        "static inline float xr_hypot3(float a, float b, float c) {\n"
        "    float aa = fabs(a), ab = fabs(b), ac = fabs(c);\n"
        "    float mx = aa > ab ? aa : ab;\n"
        "    if (ac > mx) mx = ac;\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float ra = a / mx, rb = b / mx, rc = c / mx;\n"
        "    return mx * sqrt(ra * ra + rb * rb + rc * rc);\n"
        "}\n"
        "static inline void xr_atomic_add_f(device atomic_uint *dst, float val) {\n"
        "    if (val == 0.0f || !isfinite(val)) return;\n"
        "    uint old = atomic_load_explicit(dst, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float cur = as_type<float>(old);\n"
        "        uint nxt = as_type<uint>(cur + val);\n"
        "        if (atomic_compare_exchange_weak_explicit(dst, &old, nxt,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline void xr_atomic_max_f(device atomic_uint *dst, float val) {\n"
        "    if (!isfinite(val)) return;\n"
        "    uint old = atomic_load_explicit(dst, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float cur = as_type<float>(old);\n"
        "        if (val <= cur) break;\n"
        "        uint nxt = as_type<uint>(val);\n"
        "        if (atomic_compare_exchange_weak_explicit(dst, &old, nxt,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline float2 df2_ts(float a, float b) {\n"
        "    float s = a + b; float bb = s - a;\n"
        "    return float2(s, (a - (s - bb)) + (b - bb));\n"
        "}\n"
        "static inline float2 df2_add_f(float2 a, float b) {\n"
        "    float2 s = df2_ts(a.x, b);\n"
        "    return df2_ts(s.x, a.y + s.y);\n"
        "}\n"
        "static inline float2 df2_add(float2 a, float2 b) {\n"
        "    float2 s = df2_ts(a.x, b.x);\n"
        "    return df2_ts(s.x, a.y + b.y + s.y);\n"
        "}\n"
        "static inline XrSsq xr_ssq_add(XrSsq a, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return a;\n"
        "    if (!isfinite(ax)) return XrSsq{ax, 1.0f};\n"
        "    if (!isfinite(a.sc)) return a;\n"
        "    if (a.sc == 0.0f) return XrSsq{ax, 1.0f};\n"
        "    if (ax > a.sc) { float r = a.sc / ax; return XrSsq{ax, 1.0f + a.ss * r * r}; }\n"
        "    float r = ax / a.sc;\n"
        "    return XrSsq{a.sc, a.ss + r * r};\n"
        "}\n"
        "static inline XrSsq xr_ssq_merge(XrSsq a, XrSsq b) {\n"
        "    if (b.sc == 0.0f) return a;\n"
        "    if (!isfinite(b.sc) || !isfinite(b.ss)) return b;\n"
        "    if (!isfinite(a.sc)) return a;\n"
        "    if (a.sc == 0.0f) return b;\n"
        "    if (b.sc > a.sc) { float r = a.sc / b.sc; return XrSsq{b.sc, b.ss + a.ss * r * r}; }\n"
        "    float r = b.sc / a.sc;\n"
        "    return XrSsq{a.sc, a.ss + b.ss * r * r};\n"
        "}\n"
        "\n"
        "kernel void k_init_stat(device XrStat *st [[buffer(0)]]) {\n"
        "    atomic_store_explicit(&st->status_flags, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->max_iters, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->aux_count, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->total_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->aux_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->peak_u, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->aux2_u, 0u, memory_order_relaxed);\n"
        "    st->ssq = XrSsq{0.0f, 0.0f};\n"
        "}\n"
        "\n"
        "kernel void k_reduce_stats(\n"
        "    device const float *arr [[buffer(0)]],\n"
        "    device XrStat *st [[buffer(1)]],\n"
        "    constant XrRedP &rp [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    XrSsq acc = XrSsq{0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tid; i < rp.count; i += 256u) {\n"
        "        float v = 0.0f;\n"
        "        if (rp.mode == 0u) {\n"
        "            v = arr[ulong(i) * rp.stride + rp.offset_el];\n"
        "            if (!isfinite(v)) { bad = 1u; continue; }\n"
        "        } else {\n"
        "            float re = arr[ulong(i) * 2ul];\n"
        "            float im = arr[ulong(i) * 2ul + 1ul];\n"
        "            if (!isfinite(re) || !isfinite(im)) { bad = 1u; continue; }\n"
        "            float mag = xr_hypot2(re, im);\n"
        "            v = (rp.mode == 2u) ? (mag * mag) : mag;\n"
        "            if (!isfinite(v)) { bad = 1u; continue; }\n"
        "        }\n"
        "        float av = fabs(v);\n"
        "        if (av > pk) pk = av;\n"
        "        acc = xr_ssq_add(acc, v);\n"
        "    }\n"
        "    if (bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "    threadgroup XrSsq sh_ssq[256];\n"
        "    threadgroup float sh_pk[256];\n"
        "    sh_ssq[tid] = acc;\n"
        "    sh_pk[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_ssq[tid] = xr_ssq_merge(sh_ssq[tid], sh_ssq[tid + s]);\n"
        "            if (sh_pk[tid + s] > sh_pk[tid]) sh_pk[tid] = sh_pk[tid + s];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->ssq = sh_ssq[0];\n"
        "        xr_atomic_max_f(&st->peak_u, sh_pk[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(\n"
        "    device const XrStat *st [[buffer(0)]],\n"
        "    device uint *out [[buffer(1)]],\n"
        "    constant XrSumP &sp [[buffer(2)]]) {\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float scode = 0.0f;\n"
        "    if ((fl & XR_ST_MEMORY) != 0u) scode = 3.0f;\n"
        "    else if ((fl & XR_ST_NONFINITE) != 0u) scode = 1.0f;\n"
        "    else if ((fl & XR_ST_RANGE) != 0u) scode = 2.0f;\n"
        "    float tot = as_type<float>(atomic_load_explicit(&st->total_u, memory_order_relaxed));\n"
        "    float aux = as_type<float>(atomic_load_explicit(&st->aux_u, memory_order_relaxed));\n"
        "    float aux2 = as_type<float>(atomic_load_explicit(&st->aux2_u, memory_order_relaxed));\n"
        "    float pk = as_type<float>(atomic_load_explicit(&st->peak_u, memory_order_relaxed));\n"
        "    if (sp.mode == 1u) {\n"
        "        aux = (aux2 > 0.0f) ? (aux / aux2) : 0.0f;\n"
        "    } else if (sp.mode == 2u) {\n"
        "        if (sp.div_tot > 1u) tot = tot / float(sp.div_tot);\n"
        "    } else if (sp.mode == 3u) {\n"
        "        if (sp.div_tot > 1u) tot = tot / float(sp.div_tot);\n"
        "        if (sp.div_aux > 1u) aux = aux / float(sp.div_aux);\n"
        "    }\n"
        "    float rms = (sp.rms_n > 0u && st->ssq.sc > 0.0f) ? (st->ssq.sc * sqrt(st->ssq.ss / float(sp.rms_n))) : 0.0f;\n"
        "    uint it = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    out[0] = as_type<uint>(tot);\n"
        "    out[1] = as_type<uint>(aux);\n"
        "    out[2] = as_type<uint>(pk);\n"
        "    out[3] = as_type<uint>(scode);\n"
        "    out[4] = sp.items;\n"
        "    out[5] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "    out[6] = it > 0u ? it : sp.iters_def;\n"
        "    out[7] = 0u;\n"
        "    out[8] = as_type<uint>(st->ssq.sc);\n"
        "    out[9] = as_type<uint>(st->ssq.ss);\n"
        "    out[10] = as_type<uint>(rms);\n"
        "    out[11] = fl;\n"
        "}\n"
        "\n"
        "// -------------------- Pillar 1: Bragg Structure Factors (sfac) --------------------\n"
        "kernel void k_sfac_val(\n"
        "    device const float *hkl [[buffer(0)]],\n"
        "    device const float *atoms [[buffer(1)]],\n"
        "    device const uint *atypes [[buffer(2)]],\n"
        "    device const float *cm [[buffer(3)]],\n"
        "    device const float *aniso [[buffer(4)]],\n"
        "    device const float *fobs [[buffer(5)]],\n"
        "    device XrStat *st [[buffer(6)]],\n"
        "    constant XrSfacP &p [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    for (uint t = gid; t < p.n_types; t += gsz) {\n"
        "        ulong b = ulong(t) * 12ul;\n"
        "        for (uint m = 0u; m < 11u; m++) {\n"
        "            if (!isfinite(cm[b + m])) fl |= XR_ST_NONFINITE;\n"
        "        }\n"
        "        for (uint m = 4u; m < 8u; m++) {\n"
        "            if (isfinite(cm[b + m]) && cm[b + m] < 0.0f) fl |= XR_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    for (uint j = gid; j < p.n_atoms; j += gsz) {\n"
        "        ulong b = ulong(j) * 8ul;\n"
        "        float x = atoms[b], y = atoms[b+1], z = atoms[b+2], o = atoms[b+3], bi = atoms[b+4];\n"
        "        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(o) || !isfinite(bi)) {\n"
        "            fl |= XR_ST_NONFINITE;\n"
        "        } else if (o < 0.0f || bi < 0.0f) {\n"
        "            fl |= XR_ST_RANGE;\n"
        "        }\n"
        "        if (atypes[j] >= p.n_types) fl |= XR_ST_RANGE;\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            for (uint m = 0u; m < 6u; m++) {\n"
        "                if (!isfinite(aniso[b + m])) fl |= XR_ST_NONFINITE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint r = p.r0 + gid; r < p.r1; r += gsz) {\n"
        "        ulong b = ulong(r) * 4ul;\n"
        "        float h = hkl[b], k = hkl[b+1], l = hkl[b+2];\n"
        "        if (!isfinite(h) || !isfinite(k) || !isfinite(l)) fl |= XR_ST_NONFINITE;\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            float fo = fobs[r];\n"
        "            if (!isfinite(fo)) fl |= XR_ST_NONFINITE;\n"
        "            else if (fo < 0.0f) fl |= XR_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) xr_mark(st, fl);\n"
        "}\n"
        "\n"
        "kernel void k_sfac_eval(\n"
        "    device const float *hkl [[buffer(0)]],\n"
        "    device const float *atoms [[buffer(1)]],\n"
        "    device const uint *atypes [[buffer(2)]],\n"
        "    device const float *cm [[buffer(3)]],\n"
        "    device const float *aniso [[buffer(4)]],\n"
        "    device const float *fobs [[buffer(5)]],\n"
        "    device float *fout [[buffer(6)]],\n"
        "    device XrStat *st [[buffer(7)]],\n"
        "    constant XrSfacP &p [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    threadgroup float sh_cm[64 * 12];\n"
        "    for (uint i = tid; i < p.n_types * 12u; i += 128u) sh_cm[i] = cm[i];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint r = p.r0 + tgid * 128u + tid;\n"
        "    bool act = (r < p.r1);\n"
        "    float h = 0.0f, k = 0.0f, l = 0.0f, s2 = 0.0f;\n"
        "    float2 ft0 = float2(0.0f), ft1 = float2(0.0f), ft2 = float2(0.0f), ft3 = float2(0.0f);\n"
        "    bool use_reg_ft = (p.n_types <= 4u);\n"
        "    if (act) {\n"
        "        ulong b = ulong(r) * 4ul;\n"
        "        h = hkl[b]; k = hkl[b+1]; l = hkl[b+2];\n"
        "        float q2 = p.g11*h*h + p.g22*k*k + p.g33*l*l + 2.0f*(p.g12*h*k + p.g13*h*l + p.g23*k*l);\n"
        "        s2 = 0.25f * q2;\n"
        "        if (!isfinite(s2) || s2 < 0.0f) { xr_mark(st, XR_ST_NONFINITE); act = false; }\n"
        "        else if (use_reg_ft) {\n"
        "            for (uint t = 0u; t < p.n_types; t++) {\n"
        "                uint cb = t * 12u;\n"
        "                float fs = sh_cm[cb + 8u] + sh_cm[cb + 9u];\n"
        "                fs = fma(sh_cm[cb + 0u], exp(-sh_cm[cb + 4u] * s2), fs);\n"
        "                fs = fma(sh_cm[cb + 1u], exp(-sh_cm[cb + 5u] * s2), fs);\n"
        "                fs = fma(sh_cm[cb + 2u], exp(-sh_cm[cb + 6u] * s2), fs);\n"
        "                fs = fma(sh_cm[cb + 3u], exp(-sh_cm[cb + 7u] * s2), fs);\n"
        "                float2 v = float2(fs, sh_cm[cb + 10u]);\n"
        "                if (t == 0u) ft0 = v; else if (t == 1u) ft1 = v; else if (t == 2u) ft2 = v; else ft3 = v;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float h2 = h*h, k2 = k*k, l2 = l*l, hk2 = 2.0f*h*k, hl2 = 2.0f*h*l, kl2 = 2.0f*k*l;\n"
        "    float2 acc_re = float2(0.0f), acc_im = float2(0.0f);\n"
        "    const bool has_aniso = ((p.mask & 1u) != 0u);\n"
        "\n"
        "    threadgroup float sh_ax[64], sh_ay[64], sh_az[64], sh_ao[64], sh_ab[64];\n"
        "    threadgroup uint sh_at[64];\n"
        "    threadgroup float sh_an[64 * 6];\n"
        "    for (uint j0 = 0u; j0 < p.n_atoms; j0 += 64u) {\n"
        "        uint cnt = (p.n_atoms - j0) < 64u ? (p.n_atoms - j0) : 64u;\n"
        "        if (tid < cnt) {\n"
        "            ulong jb = ulong(j0 + tid) * 8ul;\n"
        "            sh_ax[tid] = atoms[jb];\n"
        "            sh_ay[tid] = atoms[jb + 1u];\n"
        "            sh_az[tid] = atoms[jb + 2u];\n"
        "            sh_ao[tid] = atoms[jb + 3u];\n"
        "            sh_ab[tid] = atoms[jb + 4u];\n"
        "            sh_at[tid] = atypes[j0 + tid];\n"
        "            if (has_aniso) {\n"
        "                for (uint m = 0u; m < 6u; m++) sh_an[tid * 6u + m] = aniso[jb + m];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (act) {\n"
        "            float tre = 0.0f, tim = 0.0f;\n"
        "            for (uint jj = 0u; jj < cnt; jj++) {\n"
        "                float u = fma(h, sh_ax[jj], fma(k, sh_ay[jj], l * sh_az[jj]));\n"
        "                float ang = XR_TWO_PI * (u - rint(u));\n"
        "                float sp, cp;\n"
        "                sp = sincos(ang, cp);\n"
        "                float dwe = -sh_ab[jj] * s2;\n"
        "                if (has_aniso) {\n"
        "                    uint ab = jj * 6u;\n"
        "                    dwe -= (sh_an[ab]*h2 + sh_an[ab+1]*k2 + sh_an[ab+2]*l2 +\n"
        "                            sh_an[ab+3]*hk2 + sh_an[ab+4]*hl2 + sh_an[ab+5]*kl2);\n"
        "                }\n"
        "                float dw = sh_ao[jj] * exp(dwe);\n"
        "                uint tj = sh_at[jj];\n"
        "                float2 ft;\n"
        "                if (use_reg_ft) ft = (tj == 0u) ? ft0 : ((tj == 1u) ? ft1 : ((tj == 2u) ? ft2 : ft3));\n"
        "                else {\n"
        "                    uint cb = tj * 12u;\n"
        "                    float fs = sh_cm[cb + 8u] + sh_cm[cb + 9u];\n"
        "                    fs = fma(sh_cm[cb + 0u], exp(-sh_cm[cb + 4u] * s2), fs);\n"
        "                    fs = fma(sh_cm[cb + 1u], exp(-sh_cm[cb + 5u] * s2), fs);\n"
        "                    fs = fma(sh_cm[cb + 2u], exp(-sh_cm[cb + 6u] * s2), fs);\n"
        "                    fs = fma(sh_cm[cb + 3u], exp(-sh_cm[cb + 7u] * s2), fs);\n"
        "                    ft = float2(fs, sh_cm[cb + 10u]);\n"
        "                }\n"
        "                float fr = ft.x * dw, fi = ft.y * dw;\n"
        "                tre = fma(fr, cp, fma(-fi, sp, tre));\n"
        "                tim = fma(fr, sp, fma(fi, cp, tim));\n"
        "            }\n"
        "            acc_re = df2_add_f(acc_re, tre);\n"
        "            acc_im = df2_add_f(acc_im, tim);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float my_tot = 0.0f, my_rfn = 0.0f, my_rfd = 0.0f;\n"
        "    if (act) {\n"
        "        float re = acc_re.x + acc_re.y;\n"
        "        float im = acc_im.x + acc_im.y;\n"
        "        if (!isfinite(re) || !isfinite(im)) {\n"
        "            xr_mark(st, XR_ST_NONFINITE);\n"
        "        } else {\n"
        "            float mag = xr_hypot2(re, im);\n"
        "            float inten = mag * mag;\n"
        "            if (!isfinite(inten)) {\n"
        "                xr_mark(st, XR_ST_NONFINITE);\n"
        "            } else {\n"
        "                if (re == 0.0f) re = 0.0f;\n"
        "                if (im == 0.0f) im = 0.0f;\n"
        "                float ph = (re == 0.0f && im == 0.0f) ? 0.0f : atan2(im, re);\n"
        "                ulong ob = ulong(r) * 4ul;\n"
        "                fout[ob] = re; fout[ob+1] = im; fout[ob+2] = inten; fout[ob+3] = ph;\n"
        "                my_tot = inten;\n"
        "                if ((p.mask & 2u) != 0u) {\n"
        "                    float fo = fobs[r];\n"
        "                    my_rfn = fabs(fo - p.f_scale * mag);\n"
        "                    my_rfd = fo;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (p.want_stats != 0u) {\n"
        "        float s_t = simd_sum(my_tot), s_n = simd_sum(my_rfn), s_d = simd_sum(my_rfd);\n"
        "        threadgroup float gt[4], gn[4], gd[4];\n"
        "        if (sg_l == 0u) { gt[sg_id] = s_t; gn[sg_id] = s_n; gd[sg_id] = s_d; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            xr_atomic_add_f(&st->total_u, gt[0]+gt[1]+gt[2]+gt[3]);\n"
        "            if ((p.mask & 2u) != 0u) {\n"
        "                xr_atomic_add_f(&st->aux_u, gn[0]+gn[1]+gn[2]+gn[3]);\n"
        "                xr_atomic_add_f(&st->aux2_u, gd[0]+gd[1]+gd[2]+gd[3]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------- Pillar 2: Debye I(Q) & G(r) --------------------\n"
        "// meta_buf[0] = has_dw, meta_buf[1] = single_type\n"
        "kernel void k_debye_prep(\n"
        "    device const float *atoms [[buffer(0)]],\n"
        "    device const uint *atypes [[buffer(1)]],\n"
        "    device const float *cm [[buffer(2)]],\n"
        "    device const float *q_in [[buffer(3)]],\n"
        "    device const float *r_in [[buffer(4)]],\n"
        "    device float *ft_tbl [[buffer(5)]],\n"
        "    device float *f_self [[buffer(6)]],\n"
        "    device float *f_mean [[buffer(7)]],\n"
        "    device uint *meta [[buffer(8)]],\n"
        "    device XrStat *st [[buffer(9)]],\n"
        "    constant XrDebyeP &p [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint sh_cnt[64];\n"
        "    threadgroup uint sh_fl, sh_dw, sh_st;\n"
        "    if (tid < 64u) sh_cnt[tid] = 0u;\n"
        "    if (tid == 0u) { sh_fl = 0u; sh_dw = 0u; sh_st = 1u; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint fl = 0u, ldw = 0u, lst = 1u;\n"
        "    uint t0 = atypes[0];\n"
        "    for (uint t = tid; t < p.n_types; t += 256u) {\n"
        "        ulong cb = ulong(t) * 12ul;\n"
        "        for (uint m = 0u; m < 11u; m++) if (!isfinite(cm[cb+m])) fl |= XR_ST_NONFINITE;\n"
        "        for (uint m = 4u; m < 8u; m++) if (isfinite(cm[cb+m]) && cm[cb+m] < 0.0f) fl |= XR_ST_RANGE;\n"
        "    }\n"
        "    for (uint i = tid; i < p.n_atoms; i += 256u) {\n"
        "        ulong ab = ulong(i) * 4ul;\n"
        "        float x = atoms[ab], y = atoms[ab+1], z = atoms[ab+2], sg = atoms[ab+3];\n"
        "        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(sg)) fl |= XR_ST_NONFINITE;\n"
        "        else if (sg < 0.0f) fl |= XR_ST_RANGE;\n"
        "        else if (sg > 0.0f) ldw = 1u;\n"
        "        uint ti = atypes[i];\n"
        "        if (ti >= p.n_types) fl |= XR_ST_RANGE;\n"
        "        else {\n"
        "            if (ti != t0) lst = 0u;\n"
        "            atomic_fetch_add_explicit((threadgroup atomic_uint *)&sh_cnt[ti], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    for (uint m = p.q0 + tid; m < p.q1; m += 256u) {\n"
        "        float q = q_in[m];\n"
        "        if (!isfinite(q)) fl |= XR_ST_NONFINITE;\n"
        "        else if (q < 0.0f) fl |= XR_ST_RANGE;\n"
        "    }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        for (uint k = tid; k < p.n_r; k += 256u) {\n"
        "            float rv = r_in[k];\n"
        "            if (!isfinite(rv)) fl |= XR_ST_NONFINITE;\n"
        "            else if (rv < 0.0f) fl |= XR_ST_RANGE;\n"
        "        }\n"
        "        if (p.n_q < 2u) fl |= XR_ST_RANGE;\n"
        "        else {\n"
        "            for (uint m = tid; m + 1u < p.n_q; m += 256u) {\n"
        "                float qa = q_in[m], qb = q_in[m + 1u];\n"
        "                if (!isfinite(qa) || !isfinite(qb)) fl |= XR_ST_NONFINITE;\n"
        "                else if (!(qb > qa)) fl |= XR_ST_RANGE;\n"
        "            }\n"
        "            if (tid == 0u) {\n"
        "                float qmx = q_in[p.n_q - 1u];\n"
        "                if (!isfinite(qmx)) fl |= XR_ST_NONFINITE;\n"
        "                else if (!xr_pos_f32(qmx)) fl |= XR_ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit((threadgroup atomic_uint *)&sh_fl, fl, memory_order_relaxed);\n"
        "    if (ldw != 0u) atomic_store_explicit((threadgroup atomic_uint *)&sh_dw, 1u, memory_order_relaxed);\n"
        "    if (lst == 0u) atomic_store_explicit((threadgroup atomic_uint *)&sh_st, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        if (sh_fl != 0u) xr_mark(st, sh_fl);\n"
        "        meta[0] = sh_dw;\n"
        "        meta[1] = sh_st;\n"
        "    }\n"
        "    if (sh_fl != 0u) return;\n"
        "    uint lnq = p.q1 - p.q0;\n"
        "    float inv_4pi = 1.0f / (4.0f * XR_PI);\n"
        "    for (uint m = tid; m < lnq; m += 256u) {\n"
        "        float q = q_in[p.q0 + m];\n"
        "        float s = q * inv_4pi;\n"
        "        float s2 = s * s;\n"
        "        float sf2 = 0.0f, sf = 0.0f;\n"
        "        for (uint t = 0u; t < p.n_types; t++) {\n"
        "            ulong cb = ulong(t) * 12ul;\n"
        "            float fv = cm[cb+8] + cm[cb+9];\n"
        "            fv = fma(cm[cb+0], exp(-cm[cb+4]*s2), fv);\n"
        "            fv = fma(cm[cb+1], exp(-cm[cb+5]*s2), fv);\n"
        "            fv = fma(cm[cb+2], exp(-cm[cb+6]*s2), fv);\n"
        "            fv = fma(cm[cb+3], exp(-cm[cb+7]*s2), fv);\n"
        "            ft_tbl[ulong(m) * p.n_types + t] = fv;\n"
        "            float cnt = float(sh_cnt[t]);\n"
        "            sf2 += cnt * fv * fv;\n"
        "            sf += cnt * fv;\n"
        "        }\n"
        "        f_self[m] = sf2;\n"
        "        f_mean[m] = sf / float(p.n_atoms);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float xr_sin_fast_safe(float x) {\n"
        "    if (!(fabs(x) <= 65536.0f)) return sin(x);\n"
        "    float qf = rint(x * 0.31830988618379067154f);\n"
        "    int qi = int(qf);\n"
        "    float r = fma(-qf, 3.141592502593994140625f, x);\n"
        "    r = fma(-qf, 1.50995788317231927067e-7f, r);\n"
        "    r = fma(-qf, 1.07806050599155295311e-14f, r);\n"
        "    float r2 = r * r;\n"
        "    float sv = fma(r * r2, fma(r2, fma(r2, fma(r2, 2.601903036e-6f, -1.980741872e-4f), 8.333025139e-3f), -1.666665668e-1f), r);\n"
        "    return ((qi & 1) != 0) ? -sv : sv;\n"
        "}\n"
        "static inline float xr_exp_neg_safe(float x) {\n"
        "    if (!isfinite(x) || x > 0.0f) return exp(x);\n"
        "    if (x <= -87.3f) return 0.0f;\n"
        "    float nf = rint(x * 1.44269504088896341f);\n"
        "    int ni = int(nf);\n"
        "    float r = fma(-nf, 0.693359375f, x);\n"
        "    r = fma(-nf, -2.12194440e-4f, r);\n"
        "    float p = fma(r, fma(r, fma(r, fma(r, fma(r, 1.9875691500e-4f, 1.3981999507e-3f), 8.3334519073e-3f), 4.1665795894e-2f), 1.6666665459e-1f), 5.0000001201e-1f);\n"
        "    p = fma(r * r, p, r) + 1.0f;\n"
        "    return p * as_type<float>((ni + 127) << 23);\n"
        "}\n"
        "\n"
        "// 2D-tiled threadgroup-broadcast pair summation: 128 threads = 128 Q-bins.\n"
        "// All 128 threads compute 128 pair distances cooperatively into SRAM, then\n"
        "// broadcast r_ij across all 128 Q-bins with zero sqrt redundancy and zero\n"
        "// local-memory register spilling.\n"
        "kernel void k_debye_pairs(\n"
        "    device const float *atoms [[buffer(0)]],\n"
        "    device const uint *atypes [[buffer(1)]],\n"
        "    device const float *q_in [[buffer(2)]],\n"
        "    device const float *ft_tbl [[buffer(3)]],\n"
        "    device const uint *meta [[buffer(4)]],\n"
        "    device float2 *partial [[buffer(5)]],\n"
        "    device XrStat *st [[buffer(6)]],\n"
        "    constant XrDebyeP &p [[buffer(7)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    uint lnq = p.q1 - p.q0;\n"
        "    uint lq = tgid.y * 128u + tid;\n"
        "    bool act = (lq < lnq);\n"
        "    float q = act ? q_in[p.q0 + lq] : 0.0f;\n"
        "    float qhs = -0.5f * q * q;\n"
        "    bool has_dw = (meta[0] != 0u);\n"
        "    bool single_t = (meta[1] != 0u);\n"
        "    float ft0 = 0.0f, ft1 = 0.0f, ft2 = 0.0f, ft3 = 0.0f;\n"
        "    bool use_reg = (!single_t && p.n_types <= 4u);\n"
        "    if (act && use_reg) {\n"
        "        ulong fb = ulong(lq) * p.n_types;\n"
        "        ft0 = ft_tbl[fb];\n"
        "        if (p.n_types > 1u) ft1 = ft_tbl[fb + 1u];\n"
        "        if (p.n_types > 2u) ft2 = ft_tbl[fb + 2u];\n"
        "        if (p.n_types > 3u) ft3 = ft_tbl[fb + 3u];\n"
        "    }\n"
        "\n"
        "    // Mirror-paired row assignment for exact triangle load balancing\n"
        "    uint n = p.n_atoms;\n"
        "    uint nb = p.n_blocks;\n"
        "    uint blk = tgid.x;\n"
        "    uint rows_per = (n + 2u * nb - 1u) / (2u * nb);\n"
        "    uint r_a0 = blk * rows_per;\n"
        "    uint r_a1 = min(r_a0 + rows_per, n);\n"
        "    uint m_blk = 2u * nb - 1u - blk;\n"
        "    uint r_b0 = m_blk * rows_per;\n"
        "    uint r_b1 = min(r_b0 + rows_per, n);\n"
        "\n"
        "    float2 acc = float2(0.0f);\n"
        "    threadgroup float sh_r[128], sh_s2[128];\n"
        "    threadgroup uint sh_ti[128], sh_tj[128];\n"
        "\n"
        "    for (uint pass = 0u; pass < 2u; pass++) {\n"
        "        uint i_beg = (pass == 0u) ? r_a0 : r_b0;\n"
        "        uint i_end = (pass == 0u) ? r_a1 : r_b1;\n"
        "        if (i_beg >= i_end) continue;\n"
        "        for (uint i0 = i_beg; i0 < i_end; i0 += 4u) {\n"
        "            uint icnt = min(4u, i_end - i0);\n"
        "            for (uint j0 = i0 + 1u; j0 < n; j0 += 32u) {\n"
        "                uint ii = tid >> 5;\n"
        "                uint jj = tid & 31u;\n"
        "                uint ia = i0 + ii;\n"
        "                uint ja = j0 + jj;\n"
        "                bool vp = (ii < icnt && ja < n && ja > ia);\n"
        "                if (vp) {\n"
        "                    float x0 = atoms[ulong(ia)*4ul], y0 = atoms[ulong(ia)*4ul+1], z0 = atoms[ulong(ia)*4ul+2], s0 = atoms[ulong(ia)*4ul+3];\n"
        "                    float x1 = atoms[ulong(ja)*4ul], y1 = atoms[ulong(ja)*4ul+1], z1 = atoms[ulong(ja)*4ul+2], s1 = atoms[ulong(ja)*4ul+3];\n"
        "                    float r = xr_hypot3(x0 - x1, y0 - y1, z0 - z1);\n"
        "                    if (!isfinite(r)) { xr_mark(st, XR_ST_NONFINITE); r = 0.0f; }\n"
        "                    sh_r[tid] = r;\n"
        "                    sh_s2[tid] = s0 * s0 + s1 * s1;\n"
        "                    sh_ti[tid] = atypes[ia];\n"
        "                    sh_tj[tid] = atypes[ja];\n"
        "                } else {\n"
        "                    sh_r[tid] = -1.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (act) {\n"
        "                    float tsum = 0.0f;\n"
        "                    bool full_t = (icnt == 4u && j0 >= i0 + 4u && j0 + 32u <= n);\n"
        "                    if (full_t && !has_dw && single_t) {\n"
        "                        for (uint k = 0u; k < 128u; k += 4u) {\n"
        "                            float x0 = q * sh_r[k], x1 = q * sh_r[k+1u], x2 = q * sh_r[k+2u], x3 = q * sh_r[k+3u];\n"
        "                            float s0 = (x0 < 1e-3f) ? fma(-x0*x0, 1.0f/6.0f, 1.0f) : (xr_sin_fast_safe(x0) / x0);\n"
        "                            float s1 = (x1 < 1e-3f) ? fma(-x1*x1, 1.0f/6.0f, 1.0f) : (xr_sin_fast_safe(x1) / x1);\n"
        "                            float s2 = (x2 < 1e-3f) ? fma(-x2*x2, 1.0f/6.0f, 1.0f) : (xr_sin_fast_safe(x2) / x2);\n"
        "                            float s3 = (x3 < 1e-3f) ? fma(-x3*x3, 1.0f/6.0f, 1.0f) : (xr_sin_fast_safe(x3) / x3);\n"
        "                            tsum += (s0 + s1) + (s2 + s3);\n"
        "                        }\n"
        "                    } else if (full_t && use_reg) {\n"
        "                        for (uint k = 0u; k < 128u; k++) {\n"
        "                            float x = q * sh_r[k];\n"
        "                            float sc = (x < 1e-3f) ? fma(-x*x, 1.0f/6.0f, 1.0f) : (xr_sin_fast_safe(x) / x);\n"
        "                            if (has_dw && q != 0.0f && sh_s2[k] != 0.0f) sc *= xr_exp_neg_safe(qhs * sh_s2[k]);\n"
        "                            uint ti = sh_ti[k], tj = sh_tj[k];\n"
        "                            float fi = (ti == 0u) ? ft0 : ((ti == 1u) ? ft1 : ((ti == 2u) ? ft2 : ft3));\n"
        "                            float fj = (tj == 0u) ? ft0 : ((tj == 1u) ? ft1 : ((tj == 2u) ? ft2 : ft3));\n"
        "                            tsum = fma(sc, fi * fj, tsum);\n"
        "                        }\n"
        "                    } else {\n"
        "                        for (uint k = 0u; k < 128u; k++) {\n"
        "                            float r = sh_r[k];\n"
        "                            if (r < 0.0f) continue;\n"
        "                            float x = q * r;\n"
        "                            float sc = (x < 1e-3f) ? fma(-x*x, 1.0f/6.0f, 1.0f) : (xr_sin_fast_safe(x) / x);\n"
        "                            if (has_dw && q != 0.0f && sh_s2[k] != 0.0f) sc *= xr_exp_neg_safe(qhs * sh_s2[k]);\n"
        "                            if (!single_t) {\n"
        "                                uint ti = sh_ti[k], tj = sh_tj[k];\n"
        "                                float fi = use_reg ? ((ti == 0u) ? ft0 : ((ti == 1u) ? ft1 : ((ti == 2u) ? ft2 : ft3)))\n"
        "                                                   : ft_tbl[ulong(lq)*p.n_types + ti];\n"
        "                                float fj = use_reg ? ((tj == 0u) ? ft0 : ((tj == 1u) ? ft1 : ((tj == 2u) ? ft2 : ft3)))\n"
        "                                                   : ft_tbl[ulong(lq)*p.n_types + tj];\n"
        "                                sc *= fi * fj;\n"
        "                            }\n"
        "                            tsum += sc;\n"
        "                        }\n"
        "                    }\n"
        "                    acc = df2_add_f(acc, tsum);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (act) partial[ulong(blk) * lnq + lq] = acc;\n"
        "}\n"
        "\n"
        "kernel void k_debye_reduce(\n"
        "    device const float2 *partial [[buffer(0)]],\n"
        "    device const float *ft_tbl [[buffer(1)]],\n"
        "    device const float *f_self [[buffer(2)]],\n"
        "    device const float *f_mean [[buffer(3)]],\n"
        "    device const uint *meta [[buffer(4)]],\n"
        "    device float *iq_out [[buffer(5)]],\n"
        "    device float *sq_out [[buffer(6)]],\n"
        "    device XrStat *st [[buffer(7)]],\n"
        "    constant XrDebyeP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint lnq = p.q1 - p.q0;\n"
        "    if (gid >= lnq) return;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint b = 0u; b < p.n_blocks; b++) {\n"
        "        acc = df2_add(acc, partial[ulong(b) * lnq + gid]);\n"
        "    }\n"
        "    float psum = acc.x + acc.y;\n"
        "    if (meta[1] != 0u) {\n"
        "        float f0 = ft_tbl[ulong(gid) * p.n_types];\n"
        "        psum *= f0 * f0;\n"
        "    }\n"
        "    float iq = f_self[gid] + 2.0f * psum;\n"
        "    if (!isfinite(iq)) { xr_mark(st, XR_ST_NONFINITE); return; }\n"
        "    iq_out[p.q0 + gid] = iq;\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        float fm = f_mean[gid];\n"
        "        float den = float(p.n_atoms) * fm * fm;\n"
        "        if (!xr_pos_f32(den)) { xr_mark(st, XR_ST_RANGE); return; }\n"
        "        float sq = 1.0f + (2.0f * psum) / den;\n"
        "        if (!isfinite(sq)) { xr_mark(st, XR_ST_NONFINITE); return; }\n"
        "        sq_out[p.q0 + gid] = sq;\n"
        "    }\n"
        "    if ((p.mask & 8u) != 0u) xr_atomic_add_f(&st->total_u, iq);\n"
        "}\n"
        "\n"
        "kernel void k_debye_gr(\n"
        "    device const float *q_in [[buffer(0)]],\n"
        "    device const float *sq_in [[buffer(1)]],\n"
        "    device const float *r_in [[buffer(2)]],\n"
        "    device float *gr_out [[buffer(3)]],\n"
        "    device XrStat *st [[buffer(4)]],\n"
        "    constant XrDebyeP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= p.n_r) return;\n"
        "    float r = r_in[gid];\n"
        "    float qmax = q_in[p.n_q - 1u];\n"
        "    bool lorch = ((p.mask & 4u) != 0u);\n"
        "    float2 integ = float2(0.0f);\n"
        "    float prev_f = 0.0f, prev_q = 0.0f;\n"
        "    for (uint m = 0u; m < p.n_q; m++) {\n"
        "        float q = q_in[m];\n"
        "        float wl = 1.0f;\n"
        "        if (lorch && q > 0.0f) {\n"
        "            float a = XR_PI * (q / qmax);\n"
        "            wl = sin(a) / a;\n"
        "        }\n"
        "        float fm = q * (sq_in[m] - 1.0f) * wl * sin(q * r);\n"
        "        if (m > 0u) integ = df2_add_f(integ, 0.5f * (q - prev_q) * (prev_f + fm));\n"
        "        prev_f = fm; prev_q = q;\n"
        "    }\n"
        "    float gr = (2.0f / XR_PI) * (integ.x + integ.y);\n"
        "    if (!isfinite(gr)) { xr_mark(st, XR_ST_NONFINITE); return; }\n"
        "    gr_out[gid] = gr;\n"
        "    if ((p.mask & 8u) != 0u) xr_atomic_max_f(&st->aux_u, fabs(gr));\n"
        "}\n"
        "\n"
        "// -------------------- Pillar 3: Powder XRD & Rietveld LM --------------------\n"
        "struct RietPk { float two_th, tan_th, lp, d_2th_da, d_lp_da, d_h_da, H, amp, mf2; };\n"
        "\n"
        "static inline bool riet_prep_pks(\n"
        "    device const float *peaks, uint n_peaks, float lam, const threadgroup float *prm,\n"
        "    threadgroup RietPk *pk_out) {\n"
        "    float S = prm[0], U = prm[2], V = prm[3], W = prm[4], eta = prm[5], a = prm[6];\n"
        "    if (!xr_pos_f32(S) || !xr_pos_f32(a) || eta < 0.0f || eta > 1.0f) return false;\n"
        "    for (uint k = 0u; k < n_peaks; k++) {\n"
        "        float q2 = peaks[ulong(k)*4ul], mf2 = peaks[ulong(k)*4ul + 1u];\n"
        "        float sth = (lam * sqrt(q2)) / (2.0f * a);\n"
        "        if (!isfinite(sth) || sth < XR_FLT_MIN || sth >= 0.9999f) return false;\n"
        "        float cth = sqrt(1.0f - sth * sth);\n"
        "        float th = asin(sth);\n"
        "        float ttr = 2.0f * th;\n"
        "        float tth = sth / cth;\n"
        "        float c2 = cos(ttr), s2 = sin(ttr);\n"
        "        float lp_den = sth * sth * cth;\n"
        "        if (!xr_pos_f32(lp_den)) return false;\n"
        "        float lp = (1.0f + c2 * c2) / lp_den;\n"
        "        float h2 = U * tth * tth + V * tth + W;\n"
        "        if (!isfinite(h2) || h2 < 1e-8f) return false;\n"
        "        float H = sqrt(h2);\n"
        "        float dth_da = -tth / a;\n"
        "        float dlp_dth = (-4.0f * c2 * s2) / lp_den - lp * (2.0f * cth / sth - sth / cth);\n"
        "        float sec2 = 1.0f + tth * tth;\n"
        "        pk_out[k] = RietPk{ttr * XR_RAD2DEG, tth, lp, 2.0f * XR_RAD2DEG * dth_da,\n"
        "                           dlp_dth * dth_da, ((2.0f * U * tth + V) * sec2 * dth_da) / (2.0f * H),\n"
        "                           H, S * mf2 * lp, mf2};\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline bool riet_solve_13_tg(uint n, threadgroup float *M, threadgroup float *x) {\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        uint piv = k; float best = fabs(M[k * 14u + k]);\n"
        "        for (uint i = k + 1u; i < n; i++) {\n"
        "            float v = fabs(M[i * 14u + k]);\n"
        "            if (v > best) { best = v; piv = i; }\n"
        "        }\n"
        "        if (!(best >= 1e-24f) || !isfinite(best)) return false;\n"
        "        if (piv != k) {\n"
        "            for (uint j = k; j <= n; j++) { float t = M[k * 14u + j]; M[k * 14u + j] = M[piv * 14u + j]; M[piv * 14u + j] = t; }\n"
        "        }\n"
        "        float diag = M[k * 14u + k];\n"
        "        for (uint i = k + 1u; i < n; i++) {\n"
        "            float f = M[i * 14u + k] / diag; M[i * 14u + k] = 0.0f;\n"
        "            for (uint j = k + 1u; j <= n; j++) M[i * 14u + j] -= f * M[k * 14u + j];\n"
        "        }\n"
        "    }\n"
        "    for (int i = int(n) - 1; i >= 0; i--) {\n"
        "        float s = M[uint(i) * 14u + n];\n"
        "        for (uint j = uint(i) + 1u; j < n; j++) s -= M[uint(i) * 14u + j] * x[j];\n"
        "        x[i] = s / M[uint(i) * 14u + uint(i)];\n"
        "        if (!isfinite(x[i])) return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "kernel void k_riet_val(\n"
        "    device const float *tt [[buffer(0)]],\n"
        "    device const float *peaks [[buffer(1)]],\n"
        "    device const float *pin [[buffer(2)]],\n"
        "    device const float *yobs [[buffer(3)]],\n"
        "    device const float *wt [[buffer(4)]],\n"
        "    device float *tt_meta [[buffer(5)]],\n"
        "    device XrStat *st [[buffer(6)]],\n"
        "    constant XrRietP &p [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint fl = 0u;\n"
        "    float lmin = 1e30f, lmax = -1e30f;\n"
        "    for (uint i = tid; i < p.n_pts; i += 256u) {\n"
        "        float t = tt[i];\n"
        "        if (!isfinite(t)) fl |= XR_ST_NONFINITE;\n"
        "        else if (!(t >= XR_FLT_MIN) || t >= 180.0f) fl |= XR_ST_RANGE;\n"
        "        else { if (t < lmin) lmin = t; if (t > lmax) lmax = t; }\n"
        "    }\n"
        "    for (uint k = tid; k < p.n_peaks; k += 256u) {\n"
        "        float q2 = peaks[ulong(k)*4ul], mf2 = peaks[ulong(k)*4ul + 1u];\n"
        "        if (!isfinite(q2) || !isfinite(mf2)) fl |= XR_ST_NONFINITE;\n"
        "        else if (!xr_pos_f32(q2) || mf2 < 0.0f) fl |= XR_ST_RANGE;\n"
        "    }\n"
        "    uint n_prm = 7u + p.n_bg;\n"
        "    for (uint s = p.s0 + tid; s < p.s1; s += 256u) {\n"
        "        ulong pb = ulong(s) * 16ul;\n"
        "        for (uint m = 0u; m < n_prm; m++) if (!isfinite(pin[pb + m])) fl |= XR_ST_NONFINITE;\n"
        "    }\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        ulong n_tot = ulong(p.s1 - p.s0) * p.n_pts;\n"
        "        ulong off = ulong(p.s0) * p.n_pts;\n"
        "        for (ulong i = tid; i < n_tot; i += 256u) {\n"
        "            if (!isfinite(yobs[off + i])) fl |= XR_ST_NONFINITE;\n"
        "            if ((p.mask & 2u) != 0u) {\n"
        "                float wv = wt[off + i];\n"
        "                if (!isfinite(wv)) fl |= XR_ST_NONFINITE;\n"
        "                else if (!xr_pos_f32(wv)) fl |= XR_ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float smin[256], smax[256];\n"
        "    smin[tid] = lmin; smax[tid] = lmax;\n"
        "    if (fl != 0u) xr_mark(st, fl);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            if (smin[tid + s] < smin[tid]) smin[tid] = smin[tid + s];\n"
        "            if (smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) { tt_meta[0] = smin[0]; tt_meta[1] = smax[0] - smin[0]; }\n"
        "}\n"
        "\n"
        "kernel void k_riet_solve(\n"
        "    device const float *tt [[buffer(0)]],\n"
        "    device const float *peaks [[buffer(1)]],\n"
        "    device const float *pin [[buffer(2)]],\n"
        "    device const float *yobs [[buffer(3)]],\n"
        "    device const float *wt [[buffer(4)]],\n"
        "    device const float *tt_meta [[buffer(5)]],\n"
        "    device float *ycalc [[buffer(6)]],\n"
        "    device float *pout [[buffer(7)]],\n"
        "    device float *mout [[buffer(8)]],\n"
        "    device float *jout [[buffer(9)]],\n"
        "    device XrStat *st [[buffer(10)]],\n"
        "    constant XrRietP &p [[buffer(11)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    uint s = p.s0 + tgid;\n"
        "    if (s >= p.s1) return;\n"
        "    const uint n_pts = p.n_pts, n_peaks = p.n_peaks, n_bg = p.n_bg, n_prm = 7u + n_bg;\n"
        "    const bool has_yo = ((p.mask & 1u) != 0u), has_wt = ((p.mask & 2u) != 0u);\n"
        "    const bool has_mo = ((p.mask & 4u) != 0u), has_jo = ((p.mask & 8u) != 0u);\n"
        "    const bool fixed_it = ((p.mask & 16u) != 0u);\n"
        "    const float tt_min = tt_meta[0], tt_span = tt_meta[1];\n"
        "    const float c_g0 = 2.0f * XR_SQRT_LN2_PI, c_l0 = 2.0f / XR_PI;\n"
        "    const float four_ln2 = 4.0f * XR_LN2, eight_ln2 = 8.0f * XR_LN2;\n"
        "\n"
        "    threadgroup float prm[13], prm_try[13], sh_dp[13];\n"
        "    threadgroup uint act_idx[13], tri_a[91], tri_b[91], n_free_sh, ok_sh, stop_sh, acc_sh, it_used_sh, conv_sh;\n"
        "    threadgroup float lm_lam_sh, phi_cur_sh;\n"
        "    threadgroup RietPk pks[256];\n"
        "    threadgroup float sh_jtj[91], sh_jtr[13], sh_M[13 * 14], sg_buf[4];\n"
        "    threadgroup float sh_J[128 * 13], sh_w[128], sh_r[128];\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        ulong pb = ulong(s) * 16ul;\n"
        "        for (uint m = 0u; m < 13u; m++) prm[m] = (m < n_prm) ? pin[pb + m] : 0.0f;\n"
        "        uint nf = 0u;\n"
        "        for (uint m = 0u; m < n_prm; m++) if ((p.refine_mask & (1u << m)) != 0u) act_idx[nf++] = m;\n"
        "        n_free_sh = nf;\n"
        "        uint t_k = 0u;\n"
        "        for (uint a = 0u; a < nf; a++) for (uint b = a; b < nf; b++) { tri_a[t_k] = a; tri_b[t_k] = b; t_k++; }\n"
        "        ok_sh = riet_prep_pks(peaks, n_peaks, p.wavelength, prm, pks) ? 1u : 0u;\n"
        "        if (ok_sh == 0u) xr_mark(st, XR_ST_RANGE);\n"
        "        lm_lam_sh = p.damping > 0.0f ? p.damping : 1e-3f;\n"
        "        stop_sh = 0u; it_used_sh = 0u;\n"
        "        conv_sh = (p.max_iters == 0u || nf == 0u) ? 1u : 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (ok_sh == 0u) return;\n"
        "\n"
        "    const uint nf = n_free_sh;\n"
        "    const uint n_tri = (nf * (nf + 1u)) / 2u;\n"
        "    const ulong y_off = ulong(s) * n_pts;\n"
        "    const float tol = p.tol > 0.0f ? p.tol : 1e-6f;\n"
        "\n"
        "    if (p.max_iters > 0u && nf > 0u && has_yo) {\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            if (tid == 0u) it_used_sh = it + 1u;\n"
        "            float my_jtj = 0.0f, my_jtr = 0.0f, l_phi = 0.0f;\n"
        "            uint my_a = (tid < n_tri) ? tri_a[tid] : 0u;\n"
        "            uint my_b = (tid < n_tri) ? tri_b[tid] : 0u;\n"
        "            float S = prm[0], z0 = prm[1], eta = prm[5];\n"
        "            // SRAM-tiled Jacobian & zero-spill parallel 91-thread normal-eq accumulation!\n"
        "            for (uint i0 = 0u; i0 < n_pts; i0 += 128u) {\n"
        "                uint cnt = min(128u, n_pts - i0);\n"
        "                uint i = i0 + tid;\n"
        "                if (tid < cnt) {\n"
        "                    float tti = tt[i];\n"
        "                    float u = tt_span > 0.0f ? (2.0f * (tti - tt_min) / tt_span - 1.0f) : 0.0f;\n"
        "                    float T[6];\n"
        "                    if (n_bg > 0u) T[0] = 1.0f;\n"
        "                    if (n_bg > 1u) T[1] = u;\n"
        "                    for (uint c = 2u; c < n_bg; c++) T[c] = 2.0f * u * T[c-1u] - T[c-2u];\n"
        "                    float y = 0.0f;\n"
        "                    float jf[13];\n"
        "                    for (uint m = 0u; m < 13u; m++) jf[m] = 0.0f;\n"
        "                    for (uint c = 0u; c < n_bg; c++) { y += prm[7u + c] * T[c]; jf[7u + c] = T[c]; }\n"
        "                    for (uint k = 0u; k < n_peaks; k++) {\n"
        "                        RietPk pk = pks[k];\n"
        "                        float x = tti - (pk.two_th + z0);\n"
        "                        float invH = 1.0f / pk.H, xh = x * invH, xh2 = xh * xh;\n"
        "                        float g = (c_g0 * invH) * xr_exp_neg_safe(-four_ln2 * xh2);\n"
        "                        float ld = 1.0f + 4.0f * xh2;\n"
        "                        float l = (c_l0 * invH) / ld;\n"
        "                        float pv = (1.0f - eta) * g + eta * l;\n"
        "                        float amp = pk.amp;\n"
        "                        y += amp * pv;\n"
        "                        float dpv_dx = (1.0f - eta) * (-g * (eight_ln2 * xh * invH)) +\n"
        "                                       eta * (-l * (8.0f * xh * invH / ld));\n"
        "                        float dpv_dh = (1.0f - eta) * (g * (eight_ln2 * xh2 - 1.0f) * invH) +\n"
        "                                       eta * (l * (4.0f * xh2 - 1.0f) * invH / ld);\n"
        "                        float fh = (amp * dpv_dh) * (0.5f * invH);\n"
        "                        jf[0] += pk.mf2 * pk.lp * pv;\n"
        "                        jf[1] += -amp * dpv_dx;\n"
        "                        jf[2] += fh * pk.tan_th * pk.tan_th;\n"
        "                        jf[3] += fh * pk.tan_th;\n"
        "                        jf[4] += fh;\n"
        "                        jf[5] += amp * (l - g);\n"
        "                        jf[6] += S * pk.mf2 * pk.d_lp_da * pv - amp * dpv_dx * pk.d_2th_da + amp * dpv_dh * pk.d_h_da;\n"
        "                    }\n"
        "                    float yo = yobs[y_off + i];\n"
        "                    float wi = has_wt ? wt[y_off + i] : (1.0f / (yo > 1.0f ? yo : 1.0f));\n"
        "                    float res = yo - y;\n"
        "                    l_phi += wi * res * res;\n"
        "                    sh_w[tid] = wi;\n"
        "                    sh_r[tid] = wi * res;\n"
        "                    for (uint a = 0u; a < nf; a++) sh_J[a * 128u + tid] = jf[act_idx[a]];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid < n_tri) {\n"
        "                    uint off_a = my_a * 128u, off_b = my_b * 128u;\n"
        "                    float acc = my_jtj;\n"
        "                    for (uint t = 0u; t < cnt; t++) acc = fma(sh_w[t] * sh_J[off_a + t], sh_J[off_b + t], acc);\n"
        "                    my_jtj = acc;\n"
        "                }\n"
        "                if (tid < nf) {\n"
        "                    uint off_a = tid * 128u;\n"
        "                    float acc = my_jtr;\n"
        "                    for (uint t = 0u; t < cnt; t++) acc = fma(sh_J[off_a + t], sh_r[t], acc);\n"
        "                    my_jtr = acc;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid < n_tri) sh_jtj[tid] = my_jtj;\n"
        "            if (tid < nf) sh_jtr[tid] = my_jtr;\n"
        "            float sphi = simd_sum(l_phi);\n"
        "            if (sg_l == 0u) sg_buf[sg_id] = sphi;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                phi_cur_sh = sg_buf[0]+sg_buf[1]+sg_buf[2]+sg_buf[3];\n"
        "                float gn = 0.0f;\n"
        "                for (uint a = 0u; a < nf; a++) if (fabs(sh_jtr[a]) > gn) gn = fabs(sh_jtr[a]);\n"
        "                if (!fixed_it && (phi_cur_sh <= tol * tol || gn <= 1e-12f)) {\n"
        "                    conv_sh = 1u; stop_sh = 1u;\n"
        "                }\n"
        "                acc_sh = 0u;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (stop_sh != 0u) break;\n"
        "\n"
        "            for (uint sub = 0u; sub < 6u; sub++) {\n"
        "                if (tid == 0u) {\n"
        "                    uint idx_t = 0u;\n"
        "                    for (uint a = 0u; a < nf; a++) {\n"
        "                        for (uint b = a; b < nf; b++) {\n"
        "                            float v = sh_jtj[idx_t++];\n"
        "                            sh_M[a * 14u + b] = v; sh_M[b * 14u + a] = v;\n"
        "                        }\n"
        "                        float dg = sh_M[a * 14u + a];\n"
        "                        sh_M[a * 14u + a] += lm_lam_sh * (dg > 1e-12f ? dg : 1.0f);\n"
        "                        sh_M[a * 14u + nf] = sh_jtr[a];\n"
        "                    }\n"
        "                    bool sol_ok = riet_solve_13_tg(nf, sh_M, sh_dp);\n"
        "                    if (sol_ok) {\n"
        "                        for (uint m = 0u; m < 13u; m++) prm_try[m] = prm[m];\n"
        "                        for (uint a = 0u; a < nf; a++) prm_try[act_idx[a]] += sh_dp[a];\n"
        "                        if (prm_try[5] < 0.0f) prm_try[5] = 0.0f;\n"
        "                        if (prm_try[5] > 1.0f) prm_try[5] = 1.0f;\n"
        "                        sol_ok = riet_prep_pks(peaks, n_peaks, p.wavelength, prm_try, pks);\n"
        "                    }\n"
        "                    ok_sh = sol_ok ? 1u : 0u;\n"
        "                    if (!sol_ok) {\n"
        "                        lm_lam_sh = min(lm_lam_sh * 10.0f, 1e9f);\n"
        "                        riet_prep_pks(peaks, n_peaks, p.wavelength, prm, pks);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint ok_v = ok_sh;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (ok_v == 0u) continue;\n"
        "                float z0t = prm_try[1], etat = prm_try[5], l_pt = 0.0f;\n"
        "                for (uint i = tid; i < n_pts; i += 128u) {\n"
        "                    float tti = tt[i];\n"
        "                    float u = tt_span > 0.0f ? (2.0f * (tti - tt_min) / tt_span - 1.0f) : 0.0f;\n"
        "                    float T[6];\n"
        "                    if (n_bg > 0u) T[0] = 1.0f;\n"
        "                    if (n_bg > 1u) T[1] = u;\n"
        "                    for (uint c = 2u; c < n_bg; c++) T[c] = 2.0f * u * T[c-1u] - T[c-2u];\n"
        "                    float y = 0.0f;\n"
        "                    for (uint c = 0u; c < n_bg; c++) y += prm_try[7u + c] * T[c];\n"
        "                    for (uint k = 0u; k < n_peaks; k++) {\n"
        "                        RietPk pk = pks[k];\n"
        "                        float invH = 1.0f / pk.H, xh = (tti - (pk.two_th + z0t)) * invH, xh2 = xh * xh;\n"
        "                        float g = (c_g0 * invH) * xr_exp_neg_safe(-four_ln2 * xh2);\n"
        "                        float l = (c_l0 * invH) / (1.0f + 4.0f * xh2);\n"
        "                        y += pk.amp * ((1.0f - etat) * g + etat * l);\n"
        "                    }\n"
        "                    float yo = yobs[y_off + i];\n"
        "                    float wi = has_wt ? wt[y_off + i] : (1.0f / (yo > 1.0f ? yo : 1.0f));\n"
        "                    float r = yo - y;\n"
        "                    l_pt += wi * r * r;\n"
        "                }\n"
        "                float spt = simd_sum(l_pt);\n"
        "                if (sg_l == 0u) sg_buf[sg_id] = spt;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid == 0u) {\n"
        "                    float pt = sg_buf[0]+sg_buf[1]+sg_buf[2]+sg_buf[3];\n"
        "                    if (isfinite(pt) && pt <= phi_cur_sh) {\n"
        "                        float srel = 0.0f;\n"
        "                        for (uint a = 0u; a < nf; a++) {\n"
        "                            uint idx = act_idx[a];\n"
        "                            float den = fabs(prm[idx]) > 1.0f ? fabs(prm[idx]) : 1.0f;\n"
        "                            float sr = fabs(prm_try[idx] - prm[idx]) / den;\n"
        "                            if (sr > srel) srel = sr;\n"
        "                        }\n"
        "                        float rimp = (phi_cur_sh - pt) / (phi_cur_sh > 1e-24f ? phi_cur_sh : 1.0f);\n"
        "                        for (uint m = 0u; m < 13u; m++) prm[m] = prm_try[m];\n"
        "                        phi_cur_sh = pt;\n"
        "                        lm_lam_sh = max(lm_lam_sh * 0.3f, 1e-7f);\n"
        "                        acc_sh = 1u;\n"
        "                        if (!fixed_it && (srel < tol || rimp < tol * 1e-2f)) conv_sh = 1u;\n"
        "                    } else {\n"
        "                        lm_lam_sh = min(lm_lam_sh * 10.0f, 1e9f);\n"
        "                        riet_prep_pks(peaks, n_peaks, p.wavelength, prm, pks);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint acc_v = acc_sh;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (acc_v != 0u) break;\n"
        "            }\n"
        "            if (!fixed_it && (conv_sh != 0u || acc_sh == 0u)) break;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Final profile (+ optional Jacobian) writeout\n"
        "    float S = prm[0], z0 = prm[1], eta = prm[5];\n"
        "    float l_tot = 0.0f, l_phi = 0.0f, l_y2 = 0.0f;\n"
        "    uint l_bad = 0u;\n"
        "    for (uint i = tid; i < n_pts; i += 128u) {\n"
        "        float tti = tt[i];\n"
        "        float u = tt_span > 0.0f ? (2.0f * (tti - tt_min) / tt_span - 1.0f) : 0.0f;\n"
        "        float T[6];\n"
        "        if (n_bg > 0u) T[0] = 1.0f;\n"
        "        if (n_bg > 1u) T[1] = u;\n"
        "        for (uint c = 2u; c < n_bg; c++) T[c] = 2.0f * u * T[c-1u] - T[c-2u];\n"
        "        float y = 0.0f;\n"
        "        float jf[13];\n"
        "        if (has_jo) for (uint m = 0u; m < 13u; m++) jf[m] = 0.0f;\n"
        "        for (uint c = 0u; c < n_bg; c++) {\n"
        "            y += prm[7u + c] * T[c];\n"
        "            if (has_jo) jf[7u + c] = T[c];\n"
        "        }\n"
        "        for (uint k = 0u; k < n_peaks; k++) {\n"
        "            RietPk pk = pks[k];\n"
        "            float xh = (tti - (pk.two_th + z0)) / pk.H, xh2 = xh * xh;\n"
        "            float g = (c_g0 / pk.H) * exp(-four_ln2 * xh2);\n"
        "            float ld = 1.0f + 4.0f * xh2;\n"
        "            float l = (c_l0 / pk.H) / ld;\n"
        "            float pv = (1.0f - eta) * g + eta * l;\n"
        "            float amp = pk.amp;\n"
        "            y += amp * pv;\n"
        "            if (has_jo) {\n"
        "                float dpv_dx = (1.0f - eta) * (-g * (eight_ln2 * xh / pk.H)) +\n"
        "                               eta * (-l * (8.0f * xh / (pk.H * ld)));\n"
        "                float dpv_dh = (1.0f - eta) * (g * (eight_ln2 * xh2 - 1.0f) / pk.H) +\n"
        "                               eta * (l * (4.0f * xh2 - 1.0f) / (pk.H * ld));\n"
        "                float fh = (amp * dpv_dh) / (2.0f * pk.H);\n"
        "                jf[0] += pk.mf2 * pk.lp * pv;\n"
        "                jf[1] += -amp * dpv_dx;\n"
        "                jf[2] += fh * pk.tan_th * pk.tan_th;\n"
        "                jf[3] += fh * pk.tan_th;\n"
        "                jf[4] += fh;\n"
        "                jf[5] += amp * (l - g);\n"
        "                jf[6] += S * pk.mf2 * pk.d_lp_da * pv - amp * dpv_dx * pk.d_2th_da + amp * dpv_dh * pk.d_h_da;\n"
        "            }\n"
        "        }\n"
        "        if (!isfinite(y)) l_bad = 1u;\n"
        "        ycalc[y_off + i] = y;\n"
        "        l_tot += y;\n"
        "        if (has_jo) {\n"
        "            ulong jb = (y_off + i) * 16ul;\n"
        "            for (uint m = 0u; m < 16u; m++) {\n"
        "                float jv = (m < n_prm) ? jf[m] : 0.0f;\n"
        "                if (!isfinite(jv)) l_bad = 1u;\n"
        "                jout[jb + m] = jv;\n"
        "            }\n"
        "        }\n"
        "        if (has_yo) {\n"
        "            float yo = yobs[y_off + i];\n"
        "            float wi = has_wt ? wt[y_off + i] : (1.0f / (yo > 1.0f ? yo : 1.0f));\n"
        "            float r = yo - y;\n"
        "            l_phi += wi * r * r;\n"
        "            l_y2 += wi * yo * yo;\n"
        "        }\n"
        "    }\n"
        "    if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "    float stot = simd_sum(l_tot), sphi = simd_sum(l_phi), sy2 = simd_sum(l_y2);\n"
        "    threadgroup float gt[4], gp[4], gy[4];\n"
        "    if (sg_l == 0u) { gt[sg_id] = stot; gp[sg_id] = sphi; gy[sg_id] = sy2; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        ulong pb = ulong(s) * 16ul;\n"
        "        for (uint m = 0u; m < 16u; m++) {\n"
        "            float v = (m < n_prm) ? prm[m] : 0.0f;\n"
        "            if (!isfinite(v)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            pout[pb + m] = v;\n"
        "        }\n"
        "        float f_phi = gp[0]+gp[1]+gp[2]+gp[3];\n"
        "        float f_y2 = gy[0]+gy[1]+gy[2]+gy[3];\n"
        "        float rwp = (has_yo && f_y2 > 0.0f) ? sqrt(f_phi / f_y2) : 0.0f;\n"
        "        uint dof = n_pts > nf ? (n_pts - nf) : 1u;\n"
        "        float chi2 = has_yo ? (f_phi / float(dof)) : 0.0f;\n"
        "        if (!isfinite(rwp) || !isfinite(chi2)) xr_mark(st, XR_ST_NONFINITE);\n"
        "        if (has_mo) {\n"
        "            ulong mb = ulong(s) * 4ul;\n"
        "            mout[mb] = rwp; mout[mb+1] = chi2;\n"
        "            mout[mb+2] = float(it_used_sh); mout[mb+3] = float(conv_sh);\n"
        "        }\n"
        "        if (p.want_stats != 0u) {\n"
        "            xr_atomic_add_f(&st->total_u, gt[0]+gt[1]+gt[2]+gt[3]);\n"
        "            xr_atomic_add_f(&st->aux_u, rwp);\n"
        "            atomic_fetch_max_explicit(&st->max_iters, it_used_sh, memory_order_relaxed);\n"
        "            if (conv_sh != 0u) atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 4 (3D CDI Phase Retrieval), Pillar 5 (N-Beam Bloch-Wave),
//             Pillar 6 (SAXS / SANS Form-Factor + Percus-Yevick)
// ---------------------------------------------------------------------------

static NSString *xray_msl_part2(void)
{
    static const char s[] =
        "// -------------------- Pillar 4: 3D CDI Phase Retrieval --------------------\n"
        "#define XR_SQRT1_2 0.70710678118654752440f\n"
        "static inline float2 xr_cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 xr_mul_i(float2 a, float sgn) {\n"
        "    return float2(-sgn * a.y, sgn * a.x);\n"
        "}\n"
        "static inline float2 xr_tw(device const float2 *tw, uint m, float sgn) {\n"
        "    float2 w = tw[m];\n"
        "    return float2(w.x, sgn * w.y);\n"
        "}\n"
        "static inline void xr_fft4(thread float2 &x0, thread float2 &x1,\n"
        "                           thread float2 &x2, thread float2 &x3, float sgn) {\n"
        "    float2 a0 = x0 + x2, a1 = x0 - x2;\n"
        "    float2 a2 = x1 + x3, a3 = xr_mul_i(x1 - x3, sgn);\n"
        "    x0 = a0 + a2; x1 = a1 + a3; x2 = a0 - a2; x3 = a1 - a3;\n"
        "}\n"
        "static inline void xr_fft8(thread float2 &x0, thread float2 &x1,\n"
        "                           thread float2 &x2, thread float2 &x3,\n"
        "                           thread float2 &x4, thread float2 &x5,\n"
        "                           thread float2 &x6, thread float2 &x7, float sgn) {\n"
        "    xr_fft4(x0, x2, x4, x6, sgn);\n"
        "    xr_fft4(x1, x3, x5, x7, sgn);\n"
        "    float2 o1 = xr_cmul(x3, float2(XR_SQRT1_2, sgn * XR_SQRT1_2));\n"
        "    float2 o2 = xr_mul_i(x5, sgn);\n"
        "    float2 o3 = xr_cmul(x7, float2(-XR_SQRT1_2, sgn * XR_SQRT1_2));\n"
        "    float2 e0 = x0, e1 = x2, e2 = x4, e3 = x6, o0 = x1;\n"
        "    x0 = e0 + o0; x1 = e1 + o1; x2 = e2 + o2; x3 = e3 + o3;\n"
        "    x4 = e0 - o0; x5 = e1 - o1; x6 = e2 - o2; x7 = e3 - o3;\n"
        "}\n"
        "static inline void xr_tw8(thread float2 &v1, thread float2 &v2, thread float2 &v3,\n"
        "                          thread float2 &v4, thread float2 &v5, thread float2 &v6,\n"
        "                          thread float2 &v7, device const float2 *tw, uint t, float sgn) {\n"
        "    if (t != 0u) {\n"
        "        v1 = xr_cmul(v1, xr_tw(tw, t, sgn));\n"
        "        v2 = xr_cmul(v2, xr_tw(tw, 2u * t, sgn));\n"
        "        v3 = xr_cmul(v3, xr_tw(tw, 3u * t, sgn));\n"
        "        v4 = xr_cmul(v4, xr_tw(tw, 4u * t, sgn));\n"
        "        v5 = xr_cmul(v5, xr_tw(tw, 5u * t, sgn));\n"
        "        v6 = xr_cmul(v6, xr_tw(tw, 6u * t, sgn));\n"
        "        v7 = xr_cmul(v7, xr_tw(tw, 7u * t, sgn));\n"
        "    }\n"
        "}\n"
        "static inline float2 xr_cdi_step(float2 pr, float2 cr, uint sv, uint algo,\n"
        "                                 bool real_pos, float beta) {\n"
        "    if (algo == 0u) {\n"
        "        return (sv != 0u && (!real_pos || pr.x >= 0.0f))\n"
        "                   ? float2(pr.x, real_pos ? 0.0f : pr.y) : float2(0.0f);\n"
        "    } else if (algo == 1u) {\n"
        "        return (sv != 0u && (!real_pos || pr.x >= 0.0f))\n"
        "                   ? float2(pr.x, real_pos ? 0.0f : pr.y) : (cr - beta * pr);\n"
        "    } else {\n"
        "        float2 y = 2.0f * pr - cr;\n"
        "        float2 psy = (sv != 0u && (!real_pos || y.x >= 0.0f))\n"
        "                         ? float2(y.x, real_pos ? 0.0f : y.y) : float2(0.0f);\n"
        "        return beta * psy + (1.0f - 2.0f * beta) * pr + beta * cr;\n"
        "    }\n"
        "}\n"
        "static inline uint xr_bitrev(uint x, uint log2n) {\n"
        "    return reverse_bits(x) >> (32u - log2n);\n"
        "}\n"
        "\n"
        "kernel void k_zero_f32(device float *buf [[buffer(0)]], constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < n; i += gsz) buf[i] = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void k_cdi_val(\n"
        "    device const float *amp [[buffer(0)]],\n"
        "    device const uint *sup [[buffer(1)]],\n"
        "    device const float2 *rho [[buffer(2)]],\n"
        "    device float *amp_sq_out [[buffer(3)]],\n"
        "    device XrStat *st [[buffer(4)]],\n"
        "    constant XrCdiP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    uint vol = p.nx * p.ny * p.nz;\n"
        "    uint fl = 0u;\n"
        "    float lsum = 0.0f;\n"
        "    for (uint i = gid; i < vol; i += gsz) {\n"
        "        float m = amp[i];\n"
        "        if (!isfinite(m)) fl |= XR_ST_NONFINITE;\n"
        "        else if (m < 0.0f) fl |= XR_ST_RANGE;\n"
        "        else lsum += m * m;\n"
        "        if (sup[i] > 1u) fl |= XR_ST_RANGE;\n"
        "        float2 r = rho[i];\n"
        "        if (!isfinite(r.x) || !isfinite(r.y)) fl |= XR_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) xr_mark(st, fl);\n"
        "    float ss = simd_sum(lsum);\n"
        "    threadgroup float sh[8];\n"
        "    if (sg_l == 0u) sh[sg_id] = ss;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float tot = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) tot += sh[k];\n"
        "        xr_atomic_add_f((device atomic_uint *)amp_sq_out, tot);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Preamble: copy rho_in -> rho_cur and run initial Forward FFT along X -> work\n"
        "// Register Radix-8x{4,8,16} Stockham fast path (N=32/64/128, 1 SG barrier) +\n"
        "// general Radix-2 fallback (N=4/8/16/256).\n"
        "kernel void k_cdi_init_fftx(\n"
        "    device const float2 *rho_in [[buffer(0)]],\n"
        "    device float2 *rho_cur [[buffer(1)]],\n"
        "    device float2 *work [[buffer(2)]],\n"
        "    device const float2 *tw_x [[buffer(3)]],\n"
        "    device XrStat *st [[buffer(4)]],\n"
        "    constant XrCdiP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm_all [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    uint has_err = simd_broadcast((sg_l == 0u && atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u, 0u);\n"
        "    if (has_err != 0u) return;\n"
        "    uint n = p.nx, n_rows = p.ny * p.nz;\n"
        "    if (n == 128u) {\n"
        "        uint sub = sg_l >> 4, t = sg_l & 15u;\n"
        "        uint row = tgid * 8u + sg_id * 2u + sub;\n"
        "        if (row >= n_rows) return;\n"
        "        ulong ro = ulong(row) * 128ul;\n"
        "        threadgroup float2 *sm = sm_all + (sg_id * 2u + sub) * 128u;\n"
        "        float2 v0 = rho_in[ro + t], v1 = rho_in[ro + 16u + t], v2 = rho_in[ro + 32u + t], v3 = rho_in[ro + 48u + t];\n"
        "        float2 v4 = rho_in[ro + 64u + t], v5 = rho_in[ro + 80u + t], v6 = rho_in[ro + 96u + t], v7 = rho_in[ro + 112u + t];\n"
        "        rho_cur[ro + t] = v0; rho_cur[ro + 16u + t] = v1; rho_cur[ro + 32u + t] = v2; rho_cur[ro + 48u + t] = v3;\n"
        "        rho_cur[ro + 64u + t] = v4; rho_cur[ro + 80u + t] = v5; rho_cur[ro + 96u + t] = v6; rho_cur[ro + 112u + t] = v7;\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "        sm[t] = v0; sm[16u + t] = v1; sm[32u + t] = v2; sm[48u + t] = v3;\n"
        "        sm[64u + t] = v4; sm[80u + t] = v5; sm[96u + t] = v6; sm[112u + t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint k1 = t >> 1, peo = t & 1u;\n"
        "        uint sb = k1 * 16u + peo;\n"
        "        float2 u0 = sm[sb], u1 = sm[sb + 2u], u2 = sm[sb + 4u], u3 = sm[sb + 6u];\n"
        "        float2 u4 = sm[sb + 8u], u5 = sm[sb + 10u], u6 = sm[sb + 12u], u7 = sm[sb + 14u];\n"
        "        xr_fft8(u0, u1, u2, u3, u4, u5, u6, u7, -1.0f);\n"
        "        if (peo != 0u) xr_tw8(u1, u2, u3, u4, u5, u6, u7, tw_x, 8u, -1.0f);\n"
        "        float2 p0 = simd_shuffle_xor(u0, 1u), p1 = simd_shuffle_xor(u1, 1u), p2 = simd_shuffle_xor(u2, 1u), p3 = simd_shuffle_xor(u3, 1u);\n"
        "        float2 p4 = simd_shuffle_xor(u4, 1u), p5 = simd_shuffle_xor(u5, 1u), p6 = simd_shuffle_xor(u6, 1u), p7 = simd_shuffle_xor(u7, 1u);\n"
        "        ulong wb = ro + (peo * 64u) + k1;\n"
        "        work[wb]       = peo == 0u ? (u0 + p0) : (p0 - u0); work[wb + 8u]  = peo == 0u ? (u1 + p1) : (p1 - u1);\n"
        "        work[wb + 16u] = peo == 0u ? (u2 + p2) : (p2 - u2); work[wb + 24u] = peo == 0u ? (u3 + p3) : (p3 - u3);\n"
        "        work[wb + 32u] = peo == 0u ? (u4 + p4) : (p4 - u4); work[wb + 40u] = peo == 0u ? (u5 + p5) : (p5 - u5);\n"
        "        work[wb + 48u] = peo == 0u ? (u6 + p6) : (p6 - u6); work[wb + 56u] = peo == 0u ? (u7 + p7) : (p7 - u7);\n"
        "        return;\n"
        "    }\n"
        "    if (n == 64u) {\n"
        "        uint sub = sg_l >> 3, t = sg_l & 7u;\n"
        "        uint row = tgid * 16u + sg_id * 4u + sub;\n"
        "        if (row >= n_rows) return;\n"
        "        ulong ro = ulong(row) * 64ul;\n"
        "        threadgroup float2 *sm = sm_all + (sg_id * 4u + sub) * 64u;\n"
        "        float2 v0 = rho_in[ro + t], v1 = rho_in[ro + 8u + t], v2 = rho_in[ro + 16u + t], v3 = rho_in[ro + 24u + t];\n"
        "        float2 v4 = rho_in[ro + 32u + t], v5 = rho_in[ro + 40u + t], v6 = rho_in[ro + 48u + t], v7 = rho_in[ro + 56u + t];\n"
        "        rho_cur[ro + t] = v0; rho_cur[ro + 8u + t] = v1; rho_cur[ro + 16u + t] = v2; rho_cur[ro + 24u + t] = v3;\n"
        "        rho_cur[ro + 32u + t] = v4; rho_cur[ro + 40u + t] = v5; rho_cur[ro + 48u + t] = v6; rho_cur[ro + 56u + t] = v7;\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "        sm[t] = v0; sm[8u + t] = v1; sm[16u + t] = v2; sm[24u + t] = v3;\n"
        "        sm[32u + t] = v4; sm[40u + t] = v5; sm[48u + t] = v6; sm[56u + t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sb = t * 8u;\n"
        "        v0 = sm[sb]; v1 = sm[sb + 1u]; v2 = sm[sb + 2u]; v3 = sm[sb + 3u];\n"
        "        v4 = sm[sb + 4u]; v5 = sm[sb + 5u]; v6 = sm[sb + 6u]; v7 = sm[sb + 7u];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        work[ro + t] = v0; work[ro + 8u + t] = v1; work[ro + 16u + t] = v2; work[ro + 24u + t] = v3;\n"
        "        work[ro + 32u + t] = v4; work[ro + 40u + t] = v5; work[ro + 48u + t] = v6; work[ro + 56u + t] = v7;\n"
        "        return;\n"
        "    }\n"
        "    if (n == 32u) {\n"
        "        uint sub = sg_l >> 2, t = sg_l & 3u;\n"
        "        uint row = tgid * 32u + sg_id * 8u + sub;\n"
        "        if (row >= n_rows) return;\n"
        "        ulong ro = ulong(row) * 32ul;\n"
        "        threadgroup float2 *sm = sm_all + (sg_id * 8u + sub) * 32u;\n"
        "        float2 v0 = rho_in[ro + t], v1 = rho_in[ro + 4u + t], v2 = rho_in[ro + 8u + t], v3 = rho_in[ro + 12u + t];\n"
        "        float2 v4 = rho_in[ro + 16u + t], v5 = rho_in[ro + 20u + t], v6 = rho_in[ro + 24u + t], v7 = rho_in[ro + 28u + t];\n"
        "        rho_cur[ro + t] = v0; rho_cur[ro + 4u + t] = v1; rho_cur[ro + 8u + t] = v2; rho_cur[ro + 12u + t] = v3;\n"
        "        rho_cur[ro + 16u + t] = v4; rho_cur[ro + 20u + t] = v5; rho_cur[ro + 24u + t] = v6; rho_cur[ro + 28u + t] = v7;\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "        sm[t] = v0; sm[4u + t] = v1; sm[8u + t] = v2; sm[12u + t] = v3;\n"
        "        sm[16u + t] = v4; sm[20u + t] = v5; sm[24u + t] = v6; sm[28u + t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sa = t * 4u, sb = (t + 4u) * 4u;\n"
        "        float2 a0 = sm[sa], a1 = sm[sa+1u], a2 = sm[sa+2u], a3 = sm[sa+3u];\n"
        "        float2 b0 = sm[sb], b1 = sm[sb+1u], b2 = sm[sb+2u], b3 = sm[sb+3u];\n"
        "        xr_fft4(a0, a1, a2, a3, -1.0f);\n"
        "        xr_fft4(b0, b1, b2, b3, -1.0f);\n"
        "        work[ro + t] = a0; work[ro + 8u + t] = a1; work[ro + 16u + t] = a2; work[ro + 24u + t] = a3;\n"
        "        work[ro + 4u + t] = b0; work[ro + 12u + t] = b1; work[ro + 20u + t] = b2; work[ro + 28u + t] = b3;\n"
        "        return;\n"
        "    }\n"
        "    uint row = tgid * 4u + sg_id;\n"
        "    if (row >= n_rows) return;\n"
        "    uint log2n = ctz(n);\n"
        "    ulong row_off = ulong(row) * n;\n"
        "    threadgroup float2 *sm = sm_all + sg_id * n;\n"
        "    for (uint i = sg_l; i < n; i += 32u) {\n"
        "        float2 v = rho_in[row_off + i];\n"
        "        rho_cur[row_off + i] = v;\n"
        "        sm[xr_bitrev(i, log2n)] = v;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint half_n = n >> 1;\n"
        "    for (uint len = 2u; len <= n; len <<= 1) {\n"
        "        uint h = len >> 1;\n"
        "        uint step = n / len;\n"
        "        for (uint b = sg_l; b < half_n; b += 32u) {\n"
        "            uint blk = b / h, k = b - blk * h;\n"
        "            uint i0 = blk * len + k, i1 = i0 + h;\n"
        "            float2 w = tw_x[k * step];\n"
        "            float2 u = sm[i0], v = xr_cmul(sm[i1], float2(w.x, -w.y));\n"
        "            sm[i0] = u + v; sm[i1] = u - v;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint i = sg_l; i < n; i += 32u) work[row_off + i] = sm[i];\n"
        "}\n"
        "\n"
        "// Coalesced X-tiled 1D FFT along Y: 1-barrier Register Radix-8x{4,8,16} Stockham\n"
        "// for N=32/64/128 + general Radix-2 fallback.\n"
        "kernel void k_cdi_fft_y(\n"
        "    device float2 *work [[buffer(0)]],\n"
        "    device const float2 *tw_y [[buffer(1)]],\n"
        "    device XrStat *st [[buffer(2)]],\n"
        "    constant XrCdiP &p [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint nx = p.nx, ny = p.ny;\n"
        "    float sgn = (p.inv != 0u) ? 1.0f : -1.0f;\n"
        "    uint z = tgid.y;\n"
        "    if (ny == 128u && nx >= 16u) {\n"
        "        uint sg_id = tid >> 5, sg_l = tid & 31u;\n"
        "        uint tx = sg_l & 15u, ty = (sg_id << 1) | (sg_l >> 4);\n"
        "        ulong zoff = ulong(z) * 128ul * nx + tgid.x * 16u + tx;\n"
        "        ulong s16 = ulong(nx) * 16ul;\n"
        "        ulong b0 = zoff + ulong(ty) * nx;\n"
        "        float2 v0 = work[b0], v1 = work[b0 + s16], v2 = work[b0 + 2ul*s16], v3 = work[b0 + 3ul*s16];\n"
        "        float2 v4 = work[b0 + 4ul*s16], v5 = work[b0 + 5ul*s16], v6 = work[b0 + 6ul*s16], v7 = work[b0 + 7ul*s16];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, sgn);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, sgn);\n"
        "        uint so = ty * 16u + tx;\n"
        "        sm[so] = v0; sm[so + 256u] = v1; sm[so + 512u] = v2; sm[so + 768u] = v3;\n"
        "        sm[so + 1024u] = v4; sm[so + 1280u] = v5; sm[so + 1536u] = v6; sm[so + 1792u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint k1 = ty >> 1, peo = ty & 1u;\n"
        "        uint sb = (k1 * 16u + peo) * 16u + tx;\n"
        "        float2 u0 = sm[sb], u1 = sm[sb + 32u], u2 = sm[sb + 64u], u3 = sm[sb + 96u];\n"
        "        float2 u4 = sm[sb + 128u], u5 = sm[sb + 160u], u6 = sm[sb + 192u], u7 = sm[sb + 224u];\n"
        "        xr_fft8(u0, u1, u2, u3, u4, u5, u6, u7, sgn);\n"
        "        if (peo != 0u) xr_tw8(u1, u2, u3, u4, u5, u6, u7, tw_y, 8u, sgn);\n"
        "        float2 p0 = simd_shuffle_xor(u0, 16u), p1 = simd_shuffle_xor(u1, 16u), p2 = simd_shuffle_xor(u2, 16u), p3 = simd_shuffle_xor(u3, 16u);\n"
        "        float2 p4 = simd_shuffle_xor(u4, 16u), p5 = simd_shuffle_xor(u5, 16u), p6 = simd_shuffle_xor(u6, 16u), p7 = simd_shuffle_xor(u7, 16u);\n"
        "        ulong wb = zoff + ulong(peo * 64u + k1) * nx;\n"
        "        ulong s8 = ulong(nx) * 8ul;\n"
        "        work[wb]        = peo == 0u ? (u0 + p0) : (p0 - u0); work[wb + s8]     = peo == 0u ? (u1 + p1) : (p1 - u1);\n"
        "        work[wb + 2*s8] = peo == 0u ? (u2 + p2) : (p2 - u2); work[wb + 3*s8]   = peo == 0u ? (u3 + p3) : (p3 - u3);\n"
        "        work[wb + 4*s8] = peo == 0u ? (u4 + p4) : (p4 - u4); work[wb + 5*s8]   = peo == 0u ? (u5 + p5) : (p5 - u5);\n"
        "        work[wb + 6*s8] = peo == 0u ? (u6 + p6) : (p6 - u6); work[wb + 7*s8]   = peo == 0u ? (u7 + p7) : (p7 - u7);\n"
        "        return;\n"
        "    }\n"
        "    if (ny == 64u && nx >= 32u) {\n"
        "        uint tx = tid & 31u, ty = tid >> 5;\n"
        "        ulong zoff = ulong(z) * 64ul * nx + tgid.x * 32u + tx;\n"
        "        ulong s8 = ulong(nx) * 8ul;\n"
        "        ulong b0 = zoff + ulong(ty) * nx;\n"
        "        float2 v0 = work[b0], v1 = work[b0 + s8], v2 = work[b0 + 2ul*s8], v3 = work[b0 + 3ul*s8];\n"
        "        float2 v4 = work[b0 + 4ul*s8], v5 = work[b0 + 5ul*s8], v6 = work[b0 + 6ul*s8], v7 = work[b0 + 7ul*s8];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, sgn);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, sgn);\n"
        "        uint so = ty * 32u + tx;\n"
        "        sm[so] = v0; sm[so + 256u] = v1; sm[so + 512u] = v2; sm[so + 768u] = v3;\n"
        "        sm[so + 1024u] = v4; sm[so + 1280u] = v5; sm[so + 1536u] = v6; sm[so + 1792u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sb = ty * 256u + tx;\n"
        "        v0 = sm[sb]; v1 = sm[sb + 32u]; v2 = sm[sb + 64u]; v3 = sm[sb + 96u];\n"
        "        v4 = sm[sb + 128u]; v5 = sm[sb + 160u]; v6 = sm[sb + 192u]; v7 = sm[sb + 224u];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, sgn);\n"
        "        work[b0] = v0; work[b0 + s8] = v1; work[b0 + 2ul*s8] = v2; work[b0 + 3ul*s8] = v3;\n"
        "        work[b0 + 4ul*s8] = v4; work[b0 + 5ul*s8] = v5; work[b0 + 6ul*s8] = v6; work[b0 + 7ul*s8] = v7;\n"
        "        return;\n"
        "    }\n"
        "    if (ny == 32u && nx >= 32u) {\n"
        "        if (tid >= 128u) return;\n"
        "        uint tx = tid & 31u, ty = tid >> 5;\n"
        "        ulong zoff = ulong(z) * 32ul * nx + tgid.x * 32u + tx;\n"
        "        ulong s4 = ulong(nx) * 4ul;\n"
        "        ulong b0 = zoff + ulong(ty) * nx;\n"
        "        float2 v0 = work[b0], v1 = work[b0 + s4], v2 = work[b0 + 2ul*s4], v3 = work[b0 + 3ul*s4];\n"
        "        float2 v4 = work[b0 + 4ul*s4], v5 = work[b0 + 5ul*s4], v6 = work[b0 + 6ul*s4], v7 = work[b0 + 7ul*s4];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, sgn);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, sgn);\n"
        "        uint so = ty * 32u + tx;\n"
        "        sm[so] = v0; sm[so + 128u] = v1; sm[so + 256u] = v2; sm[so + 384u] = v3;\n"
        "        sm[so + 512u] = v4; sm[so + 640u] = v5; sm[so + 768u] = v6; sm[so + 896u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sa = ty * 128u + tx, sb = (ty + 4u) * 128u + tx;\n"
        "        float2 a0 = sm[sa], a1 = sm[sa+32u], a2 = sm[sa+64u], a3 = sm[sa+96u];\n"
        "        float2 b0v = sm[sb], b1 = sm[sb+32u], b2 = sm[sb+64u], b3 = sm[sb+96u];\n"
        "        xr_fft4(a0, a1, a2, a3, sgn);\n"
        "        xr_fft4(b0v, b1, b2, b3, sgn);\n"
        "        ulong s8 = s4 * 2ul;\n"
        "        work[b0] = a0; work[b0 + s8] = a1; work[b0 + 2ul*s8] = a2; work[b0 + 3ul*s8] = a3;\n"
        "        work[b0 + s4] = b0v; work[b0 + s4 + s8] = b1; work[b0 + s4 + 2ul*s8] = b2; work[b0 + s4 + 3ul*s8] = b3;\n"
        "        return;\n"
        "    }\n"
        "    uint log2y = ctz(ny);\n"
        "    uint xt_max = (ny <= 64u) ? 32u : ((ny <= 128u) ? 16u : 8u);\n"
        "    uint xt = (nx < xt_max) ? nx : xt_max;\n"
        "    uint s_str = (xt >= 16u) ? xt : (xt + 1u);\n"
        "    uint x0 = tgid.x * xt;\n"
        "    uint tx = tid % xt;\n"
        "    uint ty = tid / xt;\n"
        "    uint nty = 256u / xt;\n"
        "    ulong zoff = ulong(z) * ny * nx + x0 + tx;\n"
        "    for (uint y = ty; y < ny; y += nty) {\n"
        "        sm[xr_bitrev(y, log2y) * s_str + tx] = work[zoff + ulong(y) * nx];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint half_y = ny >> 1;\n"
        "    for (uint len = 2u; len <= ny; len <<= 1) {\n"
        "        uint h = len >> 1;\n"
        "        uint step = ny / len;\n"
        "        for (uint b = ty; b < half_y; b += nty) {\n"
        "            uint blk = b / h, k = b - blk * h;\n"
        "            uint i0 = blk * len + k, i1 = i0 + h;\n"
        "            float2 w = tw_y[k * step];\n"
        "            float2 u = sm[i0 * s_str + tx];\n"
        "            float2 v = xr_cmul(sm[i1 * s_str + tx], float2(w.x, sgn * w.y));\n"
        "            sm[i0 * s_str + tx] = u + v;\n"
        "            sm[i1 * s_str + tx] = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint y = ty; y < ny; y += nty) {\n"
        "        work[zoff + ulong(y) * nx] = sm[y * s_str + tx];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Forward FFT-Z + Modulus Projection + E_F + Inverse FFT-Z in ONE pass!\n"
        "// Register Radix-8x{4,8,16} Stockham (ONLY 3 barriers for N=32/64!) + general Radix-2.\n"
        "kernel void k_cdi_z_proj_ifftz(\n"
        "    device float2 *work [[buffer(0)]],\n"
        "    device const float *amp [[buffer(1)]],\n"
        "    device const float2 *tw_z [[buffer(2)]],\n"
        "    device float *iter_err [[buffer(3)]],\n"
        "    device XrStat *st [[buffer(4)]],\n"
        "    constant XrCdiP &p [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    ulong plane = ulong(ny) * nx;\n"
        "    if (nz == 64u && nx >= 32u) {\n"
        "        uint tx = tid & 31u, tz = tid >> 5;\n"
        "        ulong base = ulong(tgid.y) * nx + tgid.x * 32u + tx;\n"
        "        ulong p8 = plane * 8ul, b0 = base + ulong(tz) * plane;\n"
        "        float2 v0 = work[b0], v1 = work[b0 + p8], v2 = work[b0 + 2ul*p8], v3 = work[b0 + 3ul*p8];\n"
        "        float2 v4 = work[b0 + 4ul*p8], v5 = work[b0 + 5ul*p8], v6 = work[b0 + 6ul*p8], v7 = work[b0 + 7ul*p8];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_z, tz, -1.0f);\n"
        "        uint so = tz * 32u + tx;\n"
        "        sm[so] = v0; sm[so + 256u] = v1; sm[so + 512u] = v2; sm[so + 768u] = v3;\n"
        "        sm[so + 1024u] = v4; sm[so + 1280u] = v5; sm[so + 1536u] = v6; sm[so + 1792u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sb = tz * 256u + tx;\n"
        "        v0 = sm[sb]; v1 = sm[sb + 32u]; v2 = sm[sb + 64u]; v3 = sm[sb + 96u];\n"
        "        v4 = sm[sb + 128u]; v5 = sm[sb + 160u]; v6 = sm[sb + 192u]; v7 = sm[sb + 224u];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        float l_ef = 0.0f; uint l_bad = 0u;\n"
        "        float2 vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            float2 h = vs[k];\n"
        "            if (!isfinite(h.x) || !isfinite(h.y)) { l_bad = 1u; vs[k] = float2(0.0f); continue; }\n"
        "            float mag = xr_hypot2(h.x, h.y);\n"
        "            float m = amp[b0 + ulong(k) * p8];\n"
        "            float df = mag - m; l_ef += df * df;\n"
        "            vs[k] = (mag > 0.0f) ? (h * (m / mag)) : float2(m, 0.0f);\n"
        "        }\n"
        "        if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "        v0 = vs[0]; v1 = vs[1]; v2 = vs[2]; v3 = vs[3]; v4 = vs[4]; v5 = vs[5]; v6 = vs[6]; v7 = vs[7];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_z, tz, 1.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[so] = v0; sm[so + 256u] = v1; sm[so + 512u] = v2; sm[so + 768u] = v3;\n"
        "        sm[so + 1024u] = v4; sm[so + 1280u] = v5; sm[so + 1536u] = v6; sm[so + 1792u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        v0 = sm[sb]; v1 = sm[sb + 32u]; v2 = sm[sb + 64u]; v3 = sm[sb + 96u];\n"
        "        v4 = sm[sb + 128u]; v5 = sm[sb + 160u]; v6 = sm[sb + 192u]; v7 = sm[sb + 224u];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        float inv_n = p.inv_n;\n"
        "        work[b0] = v0 * inv_n; work[b0 + p8] = v1 * inv_n; work[b0 + 2ul*p8] = v2 * inv_n; work[b0 + 3ul*p8] = v3 * inv_n;\n"
        "        work[b0 + 4ul*p8] = v4 * inv_n; work[b0 + 5ul*p8] = v5 * inv_n; work[b0 + 6ul*p8] = v6 * inv_n; work[b0 + 7ul*p8] = v7 * inv_n;\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            float sef = simd_sum(l_ef);\n"
        "            if (sg_l == 0u) xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 0u], sef);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (nz == 32u && nx >= 32u) {\n"
        "        uint tx = tid & 31u, tz = tid >> 5;\n"
        "        ulong base = ulong(tgid.y) * nx + tgid.x * 32u + tx;\n"
        "        ulong p4 = plane * 4ul, p8 = plane * 8ul, b0 = base + ulong(tz) * plane;\n"
        "        float2 v0 = work[b0], v1 = work[b0 + p4], v2 = work[b0 + 2ul*p4], v3 = work[b0 + 3ul*p4];\n"
        "        float2 v4 = work[b0 + 4ul*p4], v5 = work[b0 + 5ul*p4], v6 = work[b0 + 6ul*p4], v7 = work[b0 + 7ul*p4];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_z, tz, -1.0f);\n"
        "        uint so = tz * 32u + tx;\n"
        "        sm[so] = v0; sm[so + 128u] = v1; sm[so + 256u] = v2; sm[so + 384u] = v3;\n"
        "        sm[so + 512u] = v4; sm[so + 640u] = v5; sm[so + 768u] = v6; sm[so + 896u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sa = tz * 128u + tx, sb = (tz + 4u) * 128u + tx;\n"
        "        float2 a0 = sm[sa], a1 = sm[sa+32u], a2 = sm[sa+64u], a3 = sm[sa+96u];\n"
        "        float2 bv0 = sm[sb], bv1 = sm[sb+32u], bv2 = sm[sb+64u], bv3 = sm[sb+96u];\n"
        "        xr_fft4(a0, a1, a2, a3, -1.0f);\n"
        "        xr_fft4(bv0, bv1, bv2, bv3, -1.0f);\n"
        "        // Exact register layout match: (a0,bv0,a1,bv1,a2,bv2,a3,bv3) == P[0..7 * 4 + tz]!\n"
        "        float l_ef = 0.0f; uint l_bad = 0u;\n"
        "        float2 vs[8] = {a0, bv0, a1, bv1, a2, bv2, a3, bv3};\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            float2 h = vs[k];\n"
        "            if (!isfinite(h.x) || !isfinite(h.y)) { l_bad = 1u; vs[k] = float2(0.0f); continue; }\n"
        "            float mag = xr_hypot2(h.x, h.y);\n"
        "            float m = amp[b0 + ulong(k) * p4];\n"
        "            float df = mag - m; l_ef += df * df;\n"
        "            vs[k] = (mag > 0.0f) ? (h * (m / mag)) : float2(m, 0.0f);\n"
        "        }\n"
        "        if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "        v0 = vs[0]; v1 = vs[1]; v2 = vs[2]; v3 = vs[3]; v4 = vs[4]; v5 = vs[5]; v6 = vs[6]; v7 = vs[7];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_z, tz, 1.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[so] = v0; sm[so + 128u] = v1; sm[so + 256u] = v2; sm[so + 384u] = v3;\n"
        "        sm[so + 512u] = v4; sm[so + 640u] = v5; sm[so + 768u] = v6; sm[so + 896u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        a0 = sm[sa]; a1 = sm[sa+32u]; a2 = sm[sa+64u]; a3 = sm[sa+96u];\n"
        "        bv0 = sm[sb]; bv1 = sm[sb+32u]; bv2 = sm[sb+64u]; bv3 = sm[sb+96u];\n"
        "        xr_fft4(a0, a1, a2, a3, 1.0f);\n"
        "        xr_fft4(bv0, bv1, bv2, bv3, 1.0f);\n"
        "        float inv_n = p.inv_n;\n"
        "        work[b0] = a0 * inv_n; work[b0 + p8] = a1 * inv_n; work[b0 + 2ul*p8] = a2 * inv_n; work[b0 + 3ul*p8] = a3 * inv_n;\n"
        "        work[b0 + p4] = bv0 * inv_n; work[b0 + p4 + p8] = bv1 * inv_n; work[b0 + p4 + 2ul*p8] = bv2 * inv_n; work[b0 + p4 + 3ul*p8] = bv3 * inv_n;\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            float sef = simd_sum(l_ef);\n"
        "            if (sg_l == 0u) xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 0u], sef);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    uint log2z = ctz(nz);\n"
        "    uint xt_max = (nz <= 64u) ? 32u : ((nz <= 128u) ? 16u : 8u);\n"
        "    uint xt = (nx < xt_max) ? nx : xt_max;\n"
        "    uint s_str = (xt >= 16u) ? xt : (xt + 1u);\n"
        "    uint x0 = tgid.x * xt;\n"
        "    uint y = tgid.y;\n"
        "    uint tx = tid % xt;\n"
        "    uint tz = tid / xt;\n"
        "    uint ntz = 256u / xt;\n"
        "    ulong base_off = ulong(y) * nx + x0 + tx;\n"
        "    for (uint z = tz; z < nz; z += ntz) {\n"
        "        sm[xr_bitrev(z, log2z) * s_str + tx] = work[ulong(z) * plane + base_off];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint half_z = nz >> 1;\n"
        "    for (uint len = 2u; len <= nz; len <<= 1) {\n"
        "        uint h = len >> 1;\n"
        "        uint step = nz / len;\n"
        "        for (uint b = tz; b < half_z; b += ntz) {\n"
        "            uint blk = b / h, k = b - blk * h;\n"
        "            uint i0 = blk * len + k, i1 = i0 + h;\n"
        "            float2 w = tw_z[k * step];\n"
        "            float2 u = sm[i0 * s_str + tx];\n"
        "            float2 v = xr_cmul(sm[i1 * s_str + tx], float2(w.x, -w.y));\n"
        "            sm[i0 * s_str + tx] = u + v;\n"
        "            sm[i1 * s_str + tx] = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float2 staged[8];\n"
        "    uint n_st = 0u;\n"
        "    float l_ef = 0.0f;\n"
        "    uint l_bad = 0u;\n"
        "    for (uint z = tz; z < nz; z += ntz) {\n"
        "        float2 h = sm[z * s_str + tx];\n"
        "        if (!isfinite(h.x) || !isfinite(h.y)) { l_bad = 1u; staged[n_st++] = float2(0.0f); continue; }\n"
        "        float mag = xr_hypot2(h.x, h.y);\n"
        "        float m = amp[ulong(z) * plane + base_off];\n"
        "        float df = mag - m;\n"
        "        l_ef += df * df;\n"
        "        staged[n_st++] = (mag > 0.0f) ? (h * (m / mag)) : float2(m, 0.0f);\n"
        "    }\n"
        "    if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint k_st = 0u;\n"
        "    for (uint z = tz; z < nz; z += ntz) {\n"
        "        sm[xr_bitrev(z, log2z) * s_str + tx] = staged[k_st++];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint len = 2u; len <= nz; len <<= 1) {\n"
        "        uint h = len >> 1;\n"
        "        uint step = nz / len;\n"
        "        for (uint b = tz; b < half_z; b += ntz) {\n"
        "            uint blk = b / h, k = b - blk * h;\n"
        "            uint i0 = blk * len + k, i1 = i0 + h;\n"
        "            float2 w = tw_z[k * step];\n"
        "            float2 u = sm[i0 * s_str + tx];\n"
        "            float2 v = xr_cmul(sm[i1 * s_str + tx], float2(w.x, w.y));\n"
        "            sm[i0 * s_str + tx] = u + v;\n"
        "            sm[i1 * s_str + tx] = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float inv_n = p.inv_n;\n"
        "    for (uint z = tz; z < nz; z += ntz) {\n"
        "        work[ulong(z) * plane + base_off] = sm[z * s_str + tx] * inv_n;\n"
        "    }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        float sef = simd_sum(l_ef);\n"
        "        if (sg_l == 0u) xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 0u], sef);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2D-XY SRAM-Fused Preamble (32x32 & 64x64 Register Radix-8 + general fallback)\n"
        "kernel void k_cdi_xy_init(\n"
        "    device const float2 *rho_in [[buffer(0)]],\n"
        "    device float2 *rho_cur [[buffer(1)]],\n"
        "    device float2 *work [[buffer(2)]],\n"
        "    device const float2 *tw_x [[buffer(3)]],\n"
        "    device const float2 *tw_y [[buffer(4)]],\n"
        "    device XrStat *st [[buffer(5)]],\n"
        "    constant XrCdiP &p [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint nx = p.nx, ny = p.ny, nxy = nx * ny;\n"
        "    ulong zoff = ulong(tgid) * nxy;\n"
        "    if (nx == 64u && ny == 64u) {\n"
        "        uint sub = sg_l >> 3, t = sg_l & 7u;\n"
        "        for (uint y0 = 0u; y0 < 64u; y0 += 32u) {\n"
        "            uint y = y0 + sg_id * 4u + sub;\n"
        "            ulong ro = zoff + ulong(y) * 64ul;\n"
        "            threadgroup float2 *row = sm + y * 64u;\n"
        "            float2 v0 = rho_in[ro + t], v1 = rho_in[ro + 8u + t], v2 = rho_in[ro + 16u + t], v3 = rho_in[ro + 24u + t];\n"
        "            float2 v4 = rho_in[ro + 32u + t], v5 = rho_in[ro + 40u + t], v6 = rho_in[ro + 48u + t], v7 = rho_in[ro + 56u + t];\n"
        "            rho_cur[ro + t] = v0; rho_cur[ro + 8u + t] = v1; rho_cur[ro + 16u + t] = v2; rho_cur[ro + 24u + t] = v3;\n"
        "            rho_cur[ro + 32u + t] = v4; rho_cur[ro + 40u + t] = v5; rho_cur[ro + 48u + t] = v6; rho_cur[ro + 56u + t] = v7;\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "            xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "            row[t] = v0; row[8u + t] = v1; row[16u + t] = v2; row[24u + t] = v3;\n"
        "            row[32u + t] = v4; row[40u + t] = v5; row[48u + t] = v6; row[56u + t] = v7;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint sb = t * 8u;\n"
        "            v0 = row[sb]; v1 = row[sb+1u]; v2 = row[sb+2u]; v3 = row[sb+3u];\n"
        "            v4 = row[sb+4u]; v5 = row[sb+5u]; v6 = row[sb+6u]; v7 = row[sb+7u];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            row[t] = v0; row[8u + t] = v1; row[16u + t] = v2; row[24u + t] = v3;\n"
        "            row[32u + t] = v4; row[40u + t] = v5; row[48u + t] = v6; row[56u + t] = v7;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint tx0 = tid & 31u, ty = tid >> 5;\n"
        "        for (uint x0 = 0u; x0 < 64u; x0 += 32u) {\n"
        "            uint x = x0 + tx0;\n"
        "            uint so = ty * 64u + x;\n"
        "            float2 v0 = sm[so], v1 = sm[so + 512u], v2 = sm[so + 1024u], v3 = sm[so + 1536u];\n"
        "            float2 v4 = sm[so + 2048u], v5 = sm[so + 2560u], v6 = sm[so + 3072u], v7 = sm[so + 3584u];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "            xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, -1.0f);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sm[so] = v0; sm[so + 512u] = v1; sm[so + 1024u] = v2; sm[so + 1536u] = v3;\n"
        "            sm[so + 2048u] = v4; sm[so + 2560u] = v5; sm[so + 3072u] = v6; sm[so + 3584u] = v7;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint sb = ty * 512u + x;\n"
        "            v0 = sm[sb]; v1 = sm[sb + 64u]; v2 = sm[sb + 128u]; v3 = sm[sb + 192u];\n"
        "            v4 = sm[sb + 256u]; v5 = sm[sb + 320u]; v6 = sm[sb + 384u]; v7 = sm[sb + 448u];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "            ulong wb = zoff + ulong(so);\n"
        "            work[wb] = v0; work[wb + 512ul] = v1; work[wb + 1024ul] = v2; work[wb + 1536ul] = v3;\n"
        "            work[wb + 2048ul] = v4; work[wb + 2560ul] = v5; work[wb + 3072ul] = v6; work[wb + 3584ul] = v7;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (nx == 32u && ny == 32u) {\n"
        "        uint sub = sg_l >> 2, t = sg_l & 3u;\n"
        "        uint y = sg_id * 8u + sub;\n"
        "        ulong ro = zoff + ulong(y) * 32ul;\n"
        "        threadgroup float2 *row = sm + y * 32u;\n"
        "        float2 v0 = rho_in[ro + t], v1 = rho_in[ro + 4u + t], v2 = rho_in[ro + 8u + t], v3 = rho_in[ro + 12u + t];\n"
        "        float2 v4 = rho_in[ro + 16u + t], v5 = rho_in[ro + 20u + t], v6 = rho_in[ro + 24u + t], v7 = rho_in[ro + 28u + t];\n"
        "        rho_cur[ro + t] = v0; rho_cur[ro + 4u + t] = v1; rho_cur[ro + 8u + t] = v2; rho_cur[ro + 12u + t] = v3;\n"
        "        rho_cur[ro + 16u + t] = v4; rho_cur[ro + 20u + t] = v5; rho_cur[ro + 24u + t] = v6; rho_cur[ro + 28u + t] = v7;\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "        row[t] = v0; row[4u + t] = v1; row[8u + t] = v2; row[12u + t] = v3;\n"
        "        row[16u + t] = v4; row[20u + t] = v5; row[24u + t] = v6; row[28u + t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sa = t * 4u, sb = (t + 4u) * 4u;\n"
        "        float2 a0 = row[sa], a1 = row[sa+1u], a2 = row[sa+2u], a3 = row[sa+3u];\n"
        "        float2 bv0 = row[sb], bv1 = row[sb+1u], bv2 = row[sb+2u], bv3 = row[sb+3u];\n"
        "        xr_fft4(a0, a1, a2, a3, -1.0f); xr_fft4(bv0, bv1, bv2, bv3, -1.0f);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        row[t] = a0; row[8u + t] = a1; row[16u + t] = a2; row[24u + t] = a3;\n"
        "        row[4u + t] = bv0; row[12u + t] = bv1; row[20u + t] = bv2; row[28u + t] = bv3;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint x = tid & 31u, ty = tid >> 5;\n"
        "        uint so = ty * 32u + x;\n"
        "        v0 = sm[so]; v1 = sm[so + 128u]; v2 = sm[so + 256u]; v3 = sm[so + 384u];\n"
        "        v4 = sm[so + 512u]; v5 = sm[so + 640u]; v6 = sm[so + 768u]; v7 = sm[so + 896u];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, -1.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[so] = v0; sm[so + 128u] = v1; sm[so + 256u] = v2; sm[so + 384u] = v3;\n"
        "        sm[so + 512u] = v4; sm[so + 640u] = v5; sm[so + 768u] = v6; sm[so + 896u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint ya = ty * 128u + x, yb = (ty + 4u) * 128u + x;\n"
        "        a0 = sm[ya]; a1 = sm[ya+32u]; a2 = sm[ya+64u]; a3 = sm[ya+96u];\n"
        "        bv0 = sm[yb]; bv1 = sm[yb+32u]; bv2 = sm[yb+64u]; bv3 = sm[yb+96u];\n"
        "        xr_fft4(a0, a1, a2, a3, -1.0f); xr_fft4(bv0, bv1, bv2, bv3, -1.0f);\n"
        "        ulong wb = zoff + ulong(so);\n"
        "        work[wb] = a0; work[wb + 256ul] = a1; work[wb + 512ul] = a2; work[wb + 768ul] = a3;\n"
        "        work[wb + 128ul] = bv0; work[wb + 384ul] = bv1; work[wb + 640ul] = bv2; work[wb + 896ul] = bv3;\n"
        "        return;\n"
        "    }\n"
        "    uint log2x = ctz(nx), log2y = ctz(ny);\n"
        "    for (uint i = tid; i < nxy; i += 256u) {\n"
        "        float2 v = rho_in[zoff + i];\n"
        "        rho_cur[zoff + i] = v;\n"
        "        sm[i] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint hx = nx >> 1;\n"
        "    for (uint y = sg_id; y < ny; y += 8u) {\n"
        "        threadgroup float2 *row = sm + y * nx;\n"
        "        for (uint x = sg_l; x < nx; x += 32u) {\n"
        "            uint bx = xr_bitrev(x, log2x);\n"
        "            if (x < bx) { float2 t = row[x]; row[x] = row[bx]; row[bx] = t; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint len = 2u; len <= nx; len <<= 1) {\n"
        "            uint h = len >> 1, step = nx / len;\n"
        "            for (uint b = sg_l; b < hx; b += 32u) {\n"
        "                uint blk = b / h, k = b - blk * h, i0 = blk * len + k, i1 = i0 + h;\n"
        "                float2 w = tw_x[k * step], u = row[i0], v = xr_cmul(row[i1], float2(w.x, -w.y));\n"
        "                row[i0] = u + v; row[i1] = u - v;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < nxy; idx += 256u) {\n"
        "        uint y = idx / nx, x = idx - y * nx, by = xr_bitrev(y, log2y);\n"
        "        if (y < by) { float2 t = sm[idx]; sm[idx] = sm[by * nx + x]; sm[by * nx + x] = t; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint tot_by = nx * (ny >> 1);\n"
        "    for (uint len = 2u; len <= ny; len <<= 1) {\n"
        "        uint h = len >> 1, step = ny / len;\n"
        "        for (uint bt = tid; bt < tot_by; bt += 256u) {\n"
        "            uint b = bt / nx, x = bt - b * nx, blk = b / h, k = b - blk * h;\n"
        "            uint y0 = blk * len + k, y1 = y0 + h;\n"
        "            float2 w = tw_y[k * step], u = sm[y0 * nx + x], v = xr_cmul(sm[y1 * nx + x], float2(w.x, -w.y));\n"
        "            sm[y0 * nx + x] = u + v; sm[y1 * nx + x] = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint i = tid; i < nxy; i += 256u) work[zoff + i] = sm[i];\n"
        "}\n"
        "\n"
        "// 2D-XY SRAM-Fused Iteration Step (32x32 & 64x64 Register Radix-8 + general fallback):\n"
        "// Inv FFT-Y + Inv FFT-X + ER/HIO/RAAR + E_S + Next Fwd FFT-X + Next Fwd FFT-Y\n"
        "kernel void k_cdi_xy_upd(\n"
        "    device float2 *work [[buffer(0)]],\n"
        "    device float2 *rho_cur [[buffer(1)]],\n"
        "    device float2 *rho_out [[buffer(2)]],\n"
        "    device const uint *sup [[buffer(3)]],\n"
        "    device const float2 *tw_x [[buffer(4)]],\n"
        "    device const float2 *tw_y [[buffer(5)]],\n"
        "    device float *iter_err [[buffer(6)]],\n"
        "    device XrStat *st [[buffer(7)]],\n"
        "    constant XrCdiP &p [[buffer(8)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint nx = p.nx, ny = p.ny, nxy = nx * ny;\n"
        "    ulong zoff = ulong(tgid) * nxy;\n"
        "    bool real_pos = ((p.mask & 1u) != 0u);\n"
        "    bool want_err = ((p.mask & 2u) != 0u);\n"
        "    bool fuse_nxt = ((p.mask & 4u) != 0u);\n"
        "    float beta = p.beta;\n"
        "    if (nx == 64u && ny == 64u) {\n"
        "        uint tx0 = tid & 31u, ty = tid >> 5;\n"
        "        for (uint x0 = 0u; x0 < 64u; x0 += 32u) {\n"
        "            uint x = x0 + tx0, so = ty * 64u + x;\n"
        "            ulong wb = zoff + ulong(so);\n"
        "            float2 v0 = work[wb], v1 = work[wb + 512ul], v2 = work[wb + 1024ul], v3 = work[wb + 1536ul];\n"
        "            float2 v4 = work[wb + 2048ul], v5 = work[wb + 2560ul], v6 = work[wb + 3072ul], v7 = work[wb + 3584ul];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "            xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, 1.0f);\n"
        "            sm[so] = v0; sm[so + 512u] = v1; sm[so + 1024u] = v2; sm[so + 1536u] = v3;\n"
        "            sm[so + 2048u] = v4; sm[so + 2560u] = v5; sm[so + 3072u] = v6; sm[so + 3584u] = v7;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint sb = ty * 512u + x;\n"
        "            v0 = sm[sb]; v1 = sm[sb + 64u]; v2 = sm[sb + 128u]; v3 = sm[sb + 192u];\n"
        "            v4 = sm[sb + 256u]; v5 = sm[sb + 320u]; v6 = sm[sb + 384u]; v7 = sm[sb + 448u];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sm[so] = v0; sm[so + 512u] = v1; sm[so + 1024u] = v2; sm[so + 1536u] = v3;\n"
        "            sm[so + 2048u] = v4; sm[so + 2560u] = v5; sm[so + 3072u] = v6; sm[so + 3584u] = v7;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sub = sg_l >> 3, t = sg_l & 7u;\n"
        "        float l_esn = 0.0f, l_esd = 0.0f, l_etot = 0.0f;\n"
        "        uint l_bad = 0u;\n"
        "        for (uint y0 = 0u; y0 < 64u; y0 += 32u) {\n"
        "            uint y = y0 + sg_id * 4u + sub;\n"
        "            ulong ro = zoff + ulong(y) * 64ul;\n"
        "            threadgroup float2 *row = sm + y * 64u;\n"
        "            float2 v0 = row[t], v1 = row[8u+t], v2 = row[16u+t], v3 = row[24u+t];\n"
        "            float2 v4 = row[32u+t], v5 = row[40u+t], v6 = row[48u+t], v7 = row[56u+t];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "            xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, 1.0f);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            row[t] = v0; row[8u+t] = v1; row[16u+t] = v2; row[24u+t] = v3;\n"
        "            row[32u+t] = v4; row[40u+t] = v5; row[48u+t] = v6; row[56u+t] = v7;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint sb = t * 8u;\n"
        "            v0 = row[sb]; v1 = row[sb+1u]; v2 = row[sb+2u]; v3 = row[sb+3u];\n"
        "            v4 = row[sb+4u]; v5 = row[sb+5u]; v6 = row[sb+6u]; v7 = row[sb+7u];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "            float2 vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                ulong idx = ro + ulong(k * 8u + t);\n"
        "                float2 pr = vs[k], cr = rho_cur[idx];\n"
        "                uint sv = sup[idx];\n"
        "                float p2 = pr.x * pr.x + pr.y * pr.y;\n"
        "                l_esd += p2; if (sv == 0u) l_esn += p2;\n"
        "                float2 nxt = xr_cdi_step(pr, cr, sv, p.algo, real_pos, beta);\n"
        "                if (!isfinite(nxt.x) || !isfinite(nxt.y)) l_bad = 1u;\n"
        "                if (fuse_nxt) { rho_cur[idx] = nxt; vs[k] = nxt; }\n"
        "                else { rho_out[idx] = nxt; l_etot += nxt.x * nxt.x + nxt.y * nxt.y; }\n"
        "            }\n"
        "            if (fuse_nxt) {\n"
        "                v0 = vs[0]; v1 = vs[1]; v2 = vs[2]; v3 = vs[3]; v4 = vs[4]; v5 = vs[5]; v6 = vs[6]; v7 = vs[7];\n"
        "                xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "                xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                row[t] = v0; row[8u+t] = v1; row[16u+t] = v2; row[24u+t] = v3;\n"
        "                row[32u+t] = v4; row[40u+t] = v5; row[48u+t] = v6; row[56u+t] = v7;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                v0 = row[sb]; v1 = row[sb+1u]; v2 = row[sb+2u]; v3 = row[sb+3u];\n"
        "                v4 = row[sb+4u]; v5 = row[sb+5u]; v6 = row[sb+6u]; v7 = row[sb+7u];\n"
        "                xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                row[t] = v0; row[8u+t] = v1; row[16u+t] = v2; row[24u+t] = v3;\n"
        "                row[32u+t] = v4; row[40u+t] = v5; row[48u+t] = v6; row[56u+t] = v7;\n"
        "            }\n"
        "        }\n"
        "        if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "        if (want_err || !fuse_nxt) {\n"
        "            float sn = simd_sum(l_esn), sd = simd_sum(l_esd), se = simd_sum(l_etot);\n"
        "            if (sg_l == 0u) {\n"
        "                if (want_err) {\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 1u], sn);\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 2u], sd);\n"
        "                }\n"
        "                if (!fuse_nxt) xr_atomic_add_f(&st->total_u, se);\n"
        "            }\n"
        "        }\n"
        "        if (!fuse_nxt) return;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint x0 = 0u; x0 < 64u; x0 += 32u) {\n"
        "            uint x = x0 + tx0, so = ty * 64u + x;\n"
        "            float2 v0 = sm[so], v1 = sm[so + 512u], v2 = sm[so + 1024u], v3 = sm[so + 1536u];\n"
        "            float2 v4 = sm[so + 2048u], v5 = sm[so + 2560u], v6 = sm[so + 3072u], v7 = sm[so + 3584u];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "            xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, -1.0f);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sm[so] = v0; sm[so + 512u] = v1; sm[so + 1024u] = v2; sm[so + 1536u] = v3;\n"
        "            sm[so + 2048u] = v4; sm[so + 2560u] = v5; sm[so + 3072u] = v6; sm[so + 3584u] = v7;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint sb = ty * 512u + x;\n"
        "            v0 = sm[sb]; v1 = sm[sb + 64u]; v2 = sm[sb + 128u]; v3 = sm[sb + 192u];\n"
        "            v4 = sm[sb + 256u]; v5 = sm[sb + 320u]; v6 = sm[sb + 384u]; v7 = sm[sb + 448u];\n"
        "            xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "            ulong wb = zoff + ulong(so);\n"
        "            work[wb] = v0; work[wb + 512ul] = v1; work[wb + 1024ul] = v2; work[wb + 1536ul] = v3;\n"
        "            work[wb + 2048ul] = v4; work[wb + 2560ul] = v5; work[wb + 3072ul] = v6; work[wb + 3584ul] = v7;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (nx == 32u && ny == 32u) {\n"
        "        uint x = tid & 31u, ty = tid >> 5, so = ty * 32u + x;\n"
        "        ulong wb = zoff + ulong(so);\n"
        "        float2 v0 = work[wb], v1 = work[wb+128ul], v2 = work[wb+256ul], v3 = work[wb+384ul];\n"
        "        float2 v4 = work[wb+512ul], v5 = work[wb+640ul], v6 = work[wb+768ul], v7 = work[wb+896ul];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, 1.0f);\n"
        "        sm[so] = v0; sm[so+128u] = v1; sm[so+256u] = v2; sm[so+384u] = v3;\n"
        "        sm[so+512u] = v4; sm[so+640u] = v5; sm[so+768u] = v6; sm[so+896u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint ya = ty * 128u + x, yb = (ty + 4u) * 128u + x;\n"
        "        float2 a0 = sm[ya], a1 = sm[ya+32u], a2 = sm[ya+64u], a3 = sm[ya+96u];\n"
        "        float2 bv0 = sm[yb], bv1 = sm[yb+32u], bv2 = sm[yb+64u], bv3 = sm[yb+96u];\n"
        "        xr_fft4(a0, a1, a2, a3, 1.0f); xr_fft4(bv0, bv1, bv2, bv3, 1.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[so] = a0; sm[so+256u] = a1; sm[so+512u] = a2; sm[so+768u] = a3;\n"
        "        sm[so+128u] = bv0; sm[so+384u] = bv1; sm[so+640u] = bv2; sm[so+896u] = bv3;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sub = sg_l >> 2, t = sg_l & 3u, y = sg_id * 8u + sub;\n"
        "        ulong ro = zoff + ulong(y) * 32ul;\n"
        "        threadgroup float2 *row = sm + y * 32u;\n"
        "        v0 = row[t]; v1 = row[4u+t]; v2 = row[8u+t]; v3 = row[12u+t];\n"
        "        v4 = row[16u+t]; v5 = row[20u+t]; v6 = row[24u+t]; v7 = row[28u+t];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, 1.0f);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        row[t] = v0; row[4u+t] = v1; row[8u+t] = v2; row[12u+t] = v3;\n"
        "        row[16u+t] = v4; row[20u+t] = v5; row[24u+t] = v6; row[28u+t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sa = t * 4u, sb = (t + 4u) * 4u;\n"
        "        a0 = row[sa]; a1 = row[sa+1u]; a2 = row[sa+2u]; a3 = row[sa+3u];\n"
        "        bv0 = row[sb]; bv1 = row[sb+1u]; bv2 = row[sb+2u]; bv3 = row[sb+3u];\n"
        "        xr_fft4(a0, a1, a2, a3, 1.0f); xr_fft4(bv0, bv1, bv2, bv3, 1.0f);\n"
        "        float l_esn = 0.0f, l_esd = 0.0f, l_etot = 0.0f; uint l_bad = 0u;\n"
        "        float2 vs[8] = {a0, bv0, a1, bv1, a2, bv2, a3, bv3};\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            ulong idx = ro + ulong(k * 4u + t);\n"
        "            float2 pr = vs[k], cr = rho_cur[idx];\n"
        "            uint sv = sup[idx];\n"
        "            float p2 = pr.x * pr.x + pr.y * pr.y;\n"
        "            l_esd += p2; if (sv == 0u) l_esn += p2;\n"
        "            float2 nxt = xr_cdi_step(pr, cr, sv, p.algo, real_pos, beta);\n"
        "            if (!isfinite(nxt.x) || !isfinite(nxt.y)) l_bad = 1u;\n"
        "            if (fuse_nxt) { rho_cur[idx] = nxt; vs[k] = nxt; }\n"
        "            else { rho_out[idx] = nxt; l_etot += nxt.x * nxt.x + nxt.y * nxt.y; }\n"
        "        }\n"
        "        if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "        if (want_err || !fuse_nxt) {\n"
        "            float sn = simd_sum(l_esn), sd = simd_sum(l_esd), se = simd_sum(l_etot);\n"
        "            if (sg_l == 0u) {\n"
        "                if (want_err) {\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 1u], sn);\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 2u], sd);\n"
        "                }\n"
        "                if (!fuse_nxt) xr_atomic_add_f(&st->total_u, se);\n"
        "            }\n"
        "        }\n"
        "        if (!fuse_nxt) return;\n"
        "        v0 = vs[0]; v1 = vs[1]; v2 = vs[2]; v3 = vs[3]; v4 = vs[4]; v5 = vs[5]; v6 = vs[6]; v7 = vs[7];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        row[t] = v0; row[4u+t] = v1; row[8u+t] = v2; row[12u+t] = v3;\n"
        "        row[16u+t] = v4; row[20u+t] = v5; row[24u+t] = v6; row[28u+t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        a0 = row[sa]; a1 = row[sa+1u]; a2 = row[sa+2u]; a3 = row[sa+3u];\n"
        "        bv0 = row[sb]; bv1 = row[sb+1u]; bv2 = row[sb+2u]; bv3 = row[sb+3u];\n"
        "        xr_fft4(a0, a1, a2, a3, -1.0f); xr_fft4(bv0, bv1, bv2, bv3, -1.0f);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        row[t] = a0; row[8u+t] = a1; row[16u+t] = a2; row[24u+t] = a3;\n"
        "        row[4u+t] = bv0; row[12u+t] = bv1; row[20u+t] = bv2; row[28u+t] = bv3;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        v0 = sm[so]; v1 = sm[so+128u]; v2 = sm[so+256u]; v3 = sm[so+384u];\n"
        "        v4 = sm[so+512u]; v5 = sm[so+640u]; v6 = sm[so+768u]; v7 = sm[so+896u];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_y, ty, -1.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[so] = v0; sm[so+128u] = v1; sm[so+256u] = v2; sm[so+384u] = v3;\n"
        "        sm[so+512u] = v4; sm[so+640u] = v5; sm[so+768u] = v6; sm[so+896u] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        a0 = sm[ya]; a1 = sm[ya+32u]; a2 = sm[ya+64u]; a3 = sm[ya+96u];\n"
        "        bv0 = sm[yb]; bv1 = sm[yb+32u]; bv2 = sm[yb+64u]; bv3 = sm[yb+96u];\n"
        "        xr_fft4(a0, a1, a2, a3, -1.0f); xr_fft4(bv0, bv1, bv2, bv3, -1.0f);\n"
        "        work[wb] = a0; work[wb+256ul] = a1; work[wb+512ul] = a2; work[wb+768ul] = a3;\n"
        "        work[wb+128ul] = bv0; work[wb+384ul] = bv1; work[wb+640ul] = bv2; work[wb+896ul] = bv3;\n"
        "        return;\n"
        "    }\n"
        "    uint log2x = ctz(nx), log2y = ctz(ny);\n"
        "    for (uint i = tid; i < nxy; i += 256u) sm[i] = work[zoff + i];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < nxy; idx += 256u) {\n"
        "        uint y = idx / nx, x = idx - y * nx, by = xr_bitrev(y, log2y);\n"
        "        if (y < by) { float2 t = sm[idx]; sm[idx] = sm[by * nx + x]; sm[by * nx + x] = t; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint tot_by = nx * (ny >> 1);\n"
        "    for (uint len = 2u; len <= ny; len <<= 1) {\n"
        "        uint h = len >> 1, step = ny / len;\n"
        "        for (uint bt = tid; bt < tot_by; bt += 256u) {\n"
        "            uint b = bt / nx, x = bt - b * nx, blk = b / h, k = b - blk * h;\n"
        "            uint y0 = blk * len + k, y1 = y0 + h;\n"
        "            float2 w = tw_y[k * step], u = sm[y0 * nx + x], v = xr_cmul(sm[y1 * nx + x], float2(w.x, w.y));\n"
        "            sm[y0 * nx + x] = u + v; sm[y1 * nx + x] = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint hx = nx >> 1;\n"
        "    for (uint y = sg_id; y < ny; y += 8u) {\n"
        "        threadgroup float2 *row = sm + y * nx;\n"
        "        for (uint x = sg_l; x < nx; x += 32u) {\n"
        "            uint bx = xr_bitrev(x, log2x);\n"
        "            if (x < bx) { float2 t = row[x]; row[x] = row[bx]; row[bx] = t; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint len = 2u; len <= nx; len <<= 1) {\n"
        "            uint h = len >> 1, step = nx / len;\n"
        "            for (uint b = sg_l; b < hx; b += 32u) {\n"
        "                uint blk = b / h, k = b - blk * h, i0 = blk * len + k, i1 = i0 + h;\n"
        "                float2 w = tw_x[k * step], u = row[i0], v = xr_cmul(row[i1], float2(w.x, w.y));\n"
        "                row[i0] = u + v; row[i1] = u - v;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float l_esn = 0.0f, l_esd = 0.0f, l_etot = 0.0f;\n"
        "    uint l_bad = 0u;\n"
        "    for (uint i = tid; i < nxy; i += 256u) {\n"
        "        float2 pr = sm[i], cr = rho_cur[zoff + i];\n"
        "        uint sv = sup[zoff + i];\n"
        "        float p2 = pr.x * pr.x + pr.y * pr.y;\n"
        "        l_esd += p2; if (sv == 0u) l_esn += p2;\n"
        "        float2 nxt = xr_cdi_step(pr, cr, sv, p.algo, real_pos, beta);\n"
        "        if (!isfinite(nxt.x) || !isfinite(nxt.y)) l_bad = 1u;\n"
        "        if (fuse_nxt) { rho_cur[zoff + i] = nxt; sm[i] = nxt; }\n"
        "        else { rho_out[zoff + i] = nxt; l_etot += nxt.x * nxt.x + nxt.y * nxt.y; }\n"
        "    }\n"
        "    if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "    if (want_err || !fuse_nxt) {\n"
        "        float sn = simd_sum(l_esn), sd = simd_sum(l_esd), se = simd_sum(l_etot);\n"
        "        if (sg_l == 0u) {\n"
        "            if (want_err) {\n"
        "                xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 1u], sn);\n"
        "                xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 2u], sd);\n"
        "            }\n"
        "            if (!fuse_nxt) xr_atomic_add_f(&st->total_u, se);\n"
        "        }\n"
        "    }\n"
        "    if (!fuse_nxt) return;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint y = sg_id; y < ny; y += 8u) {\n"
        "        threadgroup float2 *row = sm + y * nx;\n"
        "        for (uint x = sg_l; x < nx; x += 32u) {\n"
        "            uint bx = xr_bitrev(x, log2x);\n"
        "            if (x < bx) { float2 t = row[x]; row[x] = row[bx]; row[bx] = t; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint len = 2u; len <= nx; len <<= 1) {\n"
        "            uint h = len >> 1, step = nx / len;\n"
        "            for (uint b = sg_l; b < hx; b += 32u) {\n"
        "                uint blk = b / h, k = b - blk * h, i0 = blk * len + k, i1 = i0 + h;\n"
        "                float2 w = tw_x[k * step], u = row[i0], v = xr_cmul(row[i1], float2(w.x, -w.y));\n"
        "                row[i0] = u + v; row[i1] = u - v;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < nxy; idx += 256u) {\n"
        "        uint y = idx / nx, x = idx - y * nx, by = xr_bitrev(y, log2y);\n"
        "        if (y < by) { float2 t = sm[idx]; sm[idx] = sm[by * nx + x]; sm[by * nx + x] = t; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint len = 2u; len <= ny; len <<= 1) {\n"
        "        uint h = len >> 1, step = ny / len;\n"
        "        for (uint bt = tid; bt < tot_by; bt += 256u) {\n"
        "            uint b = bt / nx, x = bt - b * nx, blk = b / h, k = b - blk * h;\n"
        "            uint y0 = blk * len + k, y1 = y0 + h;\n"
        "            float2 w = tw_y[k * step], u = sm[y0 * nx + x], v = xr_cmul(sm[y1 * nx + x], float2(w.x, -w.y));\n"
        "            sm[y0 * nx + x] = u + v; sm[y1 * nx + x] = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint i = tid; i < nxy; i += 256u) work[zoff + i] = sm[i];\n"
        "}\n"
        "\n"
        "// Fused Inverse FFT-X + ER/HIO/RAAR Real-Space Update + E_S + Next Forward FFT-X!\n"
        "// Register Radix-8x{4,8,16} Stockham fast path (N=32/64/128) + general Radix-2.\n"
        "kernel void k_cdi_ifftx_upd(\n"
        "    device float2 *work [[buffer(0)]],\n"
        "    device float2 *rho_cur [[buffer(1)]],\n"
        "    device float2 *rho_out [[buffer(2)]],\n"
        "    device const uint *sup [[buffer(3)]],\n"
        "    device const float2 *tw_x [[buffer(4)]],\n"
        "    device float *iter_err [[buffer(5)]],\n"
        "    device XrStat *st [[buffer(6)]],\n"
        "    constant XrCdiP &p [[buffer(7)]],\n"
        "    threadgroup float2 *sm_all [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    uint has_err = simd_broadcast((sg_l == 0u && atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u, 0u);\n"
        "    if (has_err != 0u) return;\n"
        "    uint n = p.nx, n_rows = p.ny * p.nz;\n"
        "    bool real_pos = ((p.mask & 1u) != 0u);\n"
        "    bool want_err = ((p.mask & 2u) != 0u);\n"
        "    bool fuse_nxt = ((p.mask & 4u) != 0u);\n"
        "    float beta = p.beta;\n"
        "    if (n == 128u) {\n"
        "        uint sub = sg_l >> 4, t = sg_l & 15u;\n"
        "        uint row = tgid * 8u + sg_id * 2u + sub;\n"
        "        if (row >= n_rows) return;\n"
        "        ulong ro = ulong(row) * 128ul;\n"
        "        threadgroup float2 *sm = sm_all + (sg_id * 2u + sub) * 128u;\n"
        "        float2 v0 = work[ro + t], v1 = work[ro + 16u + t], v2 = work[ro + 32u + t], v3 = work[ro + 48u + t];\n"
        "        float2 v4 = work[ro + 64u + t], v5 = work[ro + 80u + t], v6 = work[ro + 96u + t], v7 = work[ro + 112u + t];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, 1.0f);\n"
        "        sm[t] = v0; sm[16u+t] = v1; sm[32u+t] = v2; sm[48u+t] = v3;\n"
        "        sm[64u+t] = v4; sm[80u+t] = v5; sm[96u+t] = v6; sm[112u+t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint k1 = t >> 1, peo = t & 1u, sb = k1 * 16u + peo;\n"
        "        float2 u0 = sm[sb], u1 = sm[sb+2u], u2 = sm[sb+4u], u3 = sm[sb+6u];\n"
        "        float2 u4 = sm[sb+8u], u5 = sm[sb+10u], u6 = sm[sb+12u], u7 = sm[sb+14u];\n"
        "        xr_fft8(u0, u1, u2, u3, u4, u5, u6, u7, 1.0f);\n"
        "        if (peo != 0u) xr_tw8(u1, u2, u3, u4, u5, u6, u7, tw_x, 8u, 1.0f);\n"
        "        float2 p0 = simd_shuffle_xor(u0, 1u), p1 = simd_shuffle_xor(u1, 1u), p2 = simd_shuffle_xor(u2, 1u), p3 = simd_shuffle_xor(u3, 1u);\n"
        "        float2 p4 = simd_shuffle_xor(u4, 1u), p5 = simd_shuffle_xor(u5, 1u), p6 = simd_shuffle_xor(u6, 1u), p7 = simd_shuffle_xor(u7, 1u);\n"
        "        float2 vs[8] = {\n"
        "            peo == 0u ? (u0+p0) : (p0-u0), peo == 0u ? (u1+p1) : (p1-u1),\n"
        "            peo == 0u ? (u2+p2) : (p2-u2), peo == 0u ? (u3+p3) : (p3-u3),\n"
        "            peo == 0u ? (u4+p4) : (p4-u4), peo == 0u ? (u5+p5) : (p5-u5),\n"
        "            peo == 0u ? (u6+p6) : (p6-u6), peo == 0u ? (u7+p7) : (p7-u7)\n"
        "        };\n"
        "        float l_esn = 0.0f, l_esd = 0.0f, l_etot = 0.0f; uint l_bad = 0u;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            uint lx = peo * 64u + k * 8u + k1;\n"
        "            ulong idx = ro + ulong(lx);\n"
        "            float2 pr = vs[k], cr = rho_cur[idx];\n"
        "            uint sv = sup[idx];\n"
        "            float p2v = pr.x * pr.x + pr.y * pr.y;\n"
        "            l_esd += p2v; if (sv == 0u) l_esn += p2v;\n"
        "            float2 nxt = xr_cdi_step(pr, cr, sv, p.algo, real_pos, beta);\n"
        "            if (!isfinite(nxt.x) || !isfinite(nxt.y)) l_bad = 1u;\n"
        "            if (fuse_nxt) { rho_cur[idx] = nxt; sm[lx] = nxt; }\n"
        "            else { rho_out[idx] = nxt; l_etot += nxt.x * nxt.x + nxt.y * nxt.y; }\n"
        "        }\n"
        "        if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "        if (want_err || !fuse_nxt) {\n"
        "            float sn = simd_sum(l_esn), sd = simd_sum(l_esd), se = simd_sum(l_etot);\n"
        "            if (sg_l == 0u) {\n"
        "                if (want_err) {\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 1u], sn);\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 2u], sd);\n"
        "                }\n"
        "                if (!fuse_nxt) xr_atomic_add_f(&st->total_u, se);\n"
        "            }\n"
        "        }\n"
        "        if (!fuse_nxt) return;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        v0 = sm[t]; v1 = sm[16u+t]; v2 = sm[32u+t]; v3 = sm[48u+t];\n"
        "        v4 = sm[64u+t]; v5 = sm[80u+t]; v6 = sm[96u+t]; v7 = sm[112u+t];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[t] = v0; sm[16u+t] = v1; sm[32u+t] = v2; sm[48u+t] = v3;\n"
        "        sm[64u+t] = v4; sm[80u+t] = v5; sm[96u+t] = v6; sm[112u+t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        u0 = sm[sb]; u1 = sm[sb+2u]; u2 = sm[sb+4u]; u3 = sm[sb+6u];\n"
        "        u4 = sm[sb+8u]; u5 = sm[sb+10u]; u6 = sm[sb+12u]; u7 = sm[sb+14u];\n"
        "        xr_fft8(u0, u1, u2, u3, u4, u5, u6, u7, -1.0f);\n"
        "        if (peo != 0u) xr_tw8(u1, u2, u3, u4, u5, u6, u7, tw_x, 8u, -1.0f);\n"
        "        p0 = simd_shuffle_xor(u0, 1u); p1 = simd_shuffle_xor(u1, 1u); p2 = simd_shuffle_xor(u2, 1u); p3 = simd_shuffle_xor(u3, 1u);\n"
        "        p4 = simd_shuffle_xor(u4, 1u); p5 = simd_shuffle_xor(u5, 1u); p6 = simd_shuffle_xor(u6, 1u); p7 = simd_shuffle_xor(u7, 1u);\n"
        "        ulong wb = ro + (peo * 64u) + k1;\n"
        "        work[wb]       = peo == 0u ? (u0 + p0) : (p0 - u0); work[wb + 8u]  = peo == 0u ? (u1 + p1) : (p1 - u1);\n"
        "        work[wb + 16u] = peo == 0u ? (u2 + p2) : (p2 - u2); work[wb + 24u] = peo == 0u ? (u3 + p3) : (p3 - u3);\n"
        "        work[wb + 32u] = peo == 0u ? (u4 + p4) : (p4 - u4); work[wb + 40u] = peo == 0u ? (u5 + p5) : (p5 - u5);\n"
        "        work[wb + 48u] = peo == 0u ? (u6 + p6) : (p6 - u6); work[wb + 56u] = peo == 0u ? (u7 + p7) : (p7 - u7);\n"
        "        return;\n"
        "    }\n"
        "    if (n == 64u) {\n"
        "        uint sub = sg_l >> 3, t = sg_l & 7u;\n"
        "        uint row = tgid * 16u + sg_id * 4u + sub;\n"
        "        if (row >= n_rows) return;\n"
        "        ulong ro = ulong(row) * 64ul;\n"
        "        threadgroup float2 *sm = sm_all + (sg_id * 4u + sub) * 64u;\n"
        "        float2 v0 = work[ro + t], v1 = work[ro + 8u + t], v2 = work[ro + 16u + t], v3 = work[ro + 24u + t];\n"
        "        float2 v4 = work[ro + 32u + t], v5 = work[ro + 40u + t], v6 = work[ro + 48u + t], v7 = work[ro + 56u + t];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, 1.0f);\n"
        "        sm[t] = v0; sm[8u+t] = v1; sm[16u+t] = v2; sm[24u+t] = v3;\n"
        "        sm[32u+t] = v4; sm[40u+t] = v5; sm[48u+t] = v6; sm[56u+t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sb = t * 8u;\n"
        "        v0 = sm[sb]; v1 = sm[sb+1u]; v2 = sm[sb+2u]; v3 = sm[sb+3u];\n"
        "        v4 = sm[sb+4u]; v5 = sm[sb+5u]; v6 = sm[sb+6u]; v7 = sm[sb+7u];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        float l_esn = 0.0f, l_esd = 0.0f, l_etot = 0.0f; uint l_bad = 0u;\n"
        "        float2 vs[8] = {v0, v1, v2, v3, v4, v5, v6, v7};\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            ulong idx = ro + ulong(k * 8u + t);\n"
        "            float2 pr = vs[k], cr = rho_cur[idx];\n"
        "            uint sv = sup[idx];\n"
        "            float p2 = pr.x * pr.x + pr.y * pr.y;\n"
        "            l_esd += p2; if (sv == 0u) l_esn += p2;\n"
        "            float2 nxt = xr_cdi_step(pr, cr, sv, p.algo, real_pos, beta);\n"
        "            if (!isfinite(nxt.x) || !isfinite(nxt.y)) l_bad = 1u;\n"
        "            if (fuse_nxt) { rho_cur[idx] = nxt; vs[k] = nxt; }\n"
        "            else { rho_out[idx] = nxt; l_etot += nxt.x * nxt.x + nxt.y * nxt.y; }\n"
        "        }\n"
        "        if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "        if (want_err || !fuse_nxt) {\n"
        "            float sn = simd_sum(l_esn), sd = simd_sum(l_esd), se = simd_sum(l_etot);\n"
        "            if (sg_l == 0u) {\n"
        "                if (want_err) {\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 1u], sn);\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 2u], sd);\n"
        "                }\n"
        "                if (!fuse_nxt) xr_atomic_add_f(&st->total_u, se);\n"
        "            }\n"
        "        }\n"
        "        if (!fuse_nxt) return;\n"
        "        v0 = vs[0]; v1 = vs[1]; v2 = vs[2]; v3 = vs[3]; v4 = vs[4]; v5 = vs[5]; v6 = vs[6]; v7 = vs[7];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[t] = v0; sm[8u+t] = v1; sm[16u+t] = v2; sm[24u+t] = v3;\n"
        "        sm[32u+t] = v4; sm[40u+t] = v5; sm[48u+t] = v6; sm[56u+t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        v0 = sm[sb]; v1 = sm[sb+1u]; v2 = sm[sb+2u]; v3 = sm[sb+3u];\n"
        "        v4 = sm[sb+4u]; v5 = sm[sb+5u]; v6 = sm[sb+6u]; v7 = sm[sb+7u];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        work[ro + t] = v0; work[ro + 8u + t] = v1; work[ro + 16u + t] = v2; work[ro + 24u + t] = v3;\n"
        "        work[ro + 32u + t] = v4; work[ro + 40u + t] = v5; work[ro + 48u + t] = v6; work[ro + 56u + t] = v7;\n"
        "        return;\n"
        "    }\n"
        "    if (n == 32u) {\n"
        "        uint sub = sg_l >> 2, t = sg_l & 3u;\n"
        "        uint row = tgid * 32u + sg_id * 8u + sub;\n"
        "        if (row >= n_rows) return;\n"
        "        ulong ro = ulong(row) * 32ul;\n"
        "        threadgroup float2 *sm = sm_all + (sg_id * 8u + sub) * 32u;\n"
        "        float2 v0 = work[ro + t], v1 = work[ro + 4u + t], v2 = work[ro + 8u + t], v3 = work[ro + 12u + t];\n"
        "        float2 v4 = work[ro + 16u + t], v5 = work[ro + 20u + t], v6 = work[ro + 24u + t], v7 = work[ro + 28u + t];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, 1.0f);\n"
        "        sm[t] = v0; sm[4u+t] = v1; sm[8u+t] = v2; sm[12u+t] = v3;\n"
        "        sm[16u+t] = v4; sm[20u+t] = v5; sm[24u+t] = v6; sm[28u+t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sa = t * 4u, sb = (t + 4u) * 4u;\n"
        "        float2 a0 = sm[sa], a1 = sm[sa+1u], a2 = sm[sa+2u], a3 = sm[sa+3u];\n"
        "        float2 bv0 = sm[sb], bv1 = sm[sb+1u], bv2 = sm[sb+2u], bv3 = sm[sb+3u];\n"
        "        xr_fft4(a0, a1, a2, a3, 1.0f); xr_fft4(bv0, bv1, bv2, bv3, 1.0f);\n"
        "        float l_esn = 0.0f, l_esd = 0.0f, l_etot = 0.0f; uint l_bad = 0u;\n"
        "        float2 vs[8] = {a0, bv0, a1, bv1, a2, bv2, a3, bv3};\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            ulong idx = ro + ulong(k * 4u + t);\n"
        "            float2 pr = vs[k], cr = rho_cur[idx];\n"
        "            uint sv = sup[idx];\n"
        "            float p2 = pr.x * pr.x + pr.y * pr.y;\n"
        "            l_esd += p2; if (sv == 0u) l_esn += p2;\n"
        "            float2 nxt = xr_cdi_step(pr, cr, sv, p.algo, real_pos, beta);\n"
        "            if (!isfinite(nxt.x) || !isfinite(nxt.y)) l_bad = 1u;\n"
        "            if (fuse_nxt) { rho_cur[idx] = nxt; vs[k] = nxt; }\n"
        "            else { rho_out[idx] = nxt; l_etot += nxt.x * nxt.x + nxt.y * nxt.y; }\n"
        "        }\n"
        "        if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "        if (want_err || !fuse_nxt) {\n"
        "            float sn = simd_sum(l_esn), sd = simd_sum(l_esd), se = simd_sum(l_etot);\n"
        "            if (sg_l == 0u) {\n"
        "                if (want_err) {\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 1u], sn);\n"
        "                    xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 2u], sd);\n"
        "                }\n"
        "                if (!fuse_nxt) xr_atomic_add_f(&st->total_u, se);\n"
        "            }\n"
        "        }\n"
        "        if (!fuse_nxt) return;\n"
        "        v0 = vs[0]; v1 = vs[1]; v2 = vs[2]; v3 = vs[3]; v4 = vs[4]; v5 = vs[5]; v6 = vs[6]; v7 = vs[7];\n"
        "        xr_fft8(v0, v1, v2, v3, v4, v5, v6, v7, -1.0f);\n"
        "        xr_tw8(v1, v2, v3, v4, v5, v6, v7, tw_x, t, -1.0f);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[t] = v0; sm[4u+t] = v1; sm[8u+t] = v2; sm[12u+t] = v3;\n"
        "        sm[16u+t] = v4; sm[20u+t] = v5; sm[24u+t] = v6; sm[28u+t] = v7;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        a0 = sm[sa]; a1 = sm[sa+1u]; a2 = sm[sa+2u]; a3 = sm[sa+3u];\n"
        "        bv0 = sm[sb]; bv1 = sm[sb+1u]; bv2 = sm[sb+2u]; bv3 = sm[sb+3u];\n"
        "        xr_fft4(a0, a1, a2, a3, -1.0f); xr_fft4(bv0, bv1, bv2, bv3, -1.0f);\n"
        "        work[ro + t] = a0; work[ro + 8u + t] = a1; work[ro + 16u + t] = a2; work[ro + 24u + t] = a3;\n"
        "        work[ro + 4u + t] = bv0; work[ro + 12u + t] = bv1; work[ro + 20u + t] = bv2; work[ro + 28u + t] = bv3;\n"
        "        return;\n"
        "    }\n"
        "    uint row = tgid * 4u + sg_id;\n"
        "    if (row >= n_rows) return;\n"
        "    uint log2n = ctz(n);\n"
        "    ulong row_off = ulong(row) * n;\n"
        "    threadgroup float2 *sm = sm_all + sg_id * n;\n"
        "    for (uint i = sg_l; i < n; i += 32u) {\n"
        "        sm[xr_bitrev(i, log2n)] = work[row_off + i];\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint half_n = n >> 1;\n"
        "    for (uint len = 2u; len <= n; len <<= 1) {\n"
        "        uint h = len >> 1;\n"
        "        uint step = n / len;\n"
        "        for (uint b = sg_l; b < half_n; b += 32u) {\n"
        "            uint blk = b / h, k = b - blk * h;\n"
        "            uint i0 = blk * len + k, i1 = i0 + h;\n"
        "            float2 w = tw_x[k * step];\n"
        "            float2 u = sm[i0], v = xr_cmul(sm[i1], float2(w.x, w.y));\n"
        "            sm[i0] = u + v; sm[i1] = u - v;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float2 staged[8];\n"
        "    uint n_st = 0u;\n"
        "    float l_esn = 0.0f, l_esd = 0.0f, l_etot = 0.0f;\n"
        "    uint l_bad = 0u;\n"
        "    for (uint i = sg_l; i < n; i += 32u) {\n"
        "        float2 pr = sm[i], cr = rho_cur[row_off + i];\n"
        "        uint sv = sup[row_off + i];\n"
        "        float p2 = pr.x * pr.x + pr.y * pr.y;\n"
        "        l_esd += p2; if (sv == 0u) l_esn += p2;\n"
        "        float2 nxt = xr_cdi_step(pr, cr, sv, p.algo, real_pos, beta);\n"
        "        if (!isfinite(nxt.x) || !isfinite(nxt.y)) l_bad = 1u;\n"
        "        if (fuse_nxt) { rho_cur[row_off + i] = nxt; staged[n_st++] = nxt; }\n"
        "        else { rho_out[row_off + i] = nxt; l_etot += nxt.x * nxt.x + nxt.y * nxt.y; }\n"
        "    }\n"
        "    if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "    if (want_err || !fuse_nxt) {\n"
        "        float sn = simd_sum(l_esn), sd = simd_sum(l_esd), se = simd_sum(l_etot);\n"
        "        if (sg_l == 0u) {\n"
        "            if (want_err) {\n"
        "                xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 1u], sn);\n"
        "                xr_atomic_add_f((device atomic_uint *)&iter_err[p.iter_idx * 3u + 2u], sd);\n"
        "            }\n"
        "            if (!fuse_nxt) xr_atomic_add_f(&st->total_u, se);\n"
        "        }\n"
        "    }\n"
        "    if (fuse_nxt) {\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint k_st = 0u;\n"
        "        for (uint i = sg_l; i < n; i += 32u) sm[xr_bitrev(i, log2n)] = staged[k_st++];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint len = 2u; len <= n; len <<= 1) {\n"
        "            uint h = len >> 1;\n"
        "            uint step = n / len;\n"
        "            for (uint b = sg_l; b < half_n; b += 32u) {\n"
        "                uint blk = b / h, k = b - blk * h;\n"
        "                uint i0 = blk * len + k, i1 = i0 + h;\n"
        "                float2 w = tw_x[k * step];\n"
        "                float2 u = sm[i0], v = xr_cmul(sm[i1], float2(w.x, -w.y));\n"
        "                sm[i0] = u + v; sm[i1] = u - v;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint i = sg_l; i < n; i += 32u) work[row_off + i] = sm[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_cdi_fin_err(\n"
        "    device const float *iter_err [[buffer(0)]],\n"
        "    device const float *amp_sq [[buffer(1)]],\n"
        "    device float *errors_out [[buffer(2)]],\n"
        "    device XrStat *st [[buffer(3)]],\n"
        "    constant XrCdiP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= p.n_iters) return;\n"
        "    float ef_n = iter_err[gid * 3u + 0u];\n"
        "    float es_n = iter_err[gid * 3u + 1u];\n"
        "    float es_d = iter_err[gid * 3u + 2u];\n"
        "    float asq = amp_sq[0];\n"
        "    float ef = (asq > 0.0f) ? sqrt(ef_n / asq) : sqrt(ef_n);\n"
        "    float es = (es_d > 0.0f) ? sqrt(es_n / es_d) : 0.0f;\n"
        "    if (!isfinite(ef) || !isfinite(es)) { xr_mark(st, XR_ST_NONFINITE); return; }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        errors_out[gid * 2u + 0u] = ef;\n"
        "        errors_out[gid * 2u + 1u] = es;\n"
        "    }\n"
        "    if (gid + 1u == p.n_iters) {\n"
        "        atomic_store_explicit(&st->aux_u, as_type<uint>(ef), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------- Pillar 5: N-Beam Bloch-Wave --------------------\n"
        "static inline float2 xr_cmul_cb(float2 a, float2 b) {\n"
        "    return float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);\n"
        "}\n"
        "static inline float xr_copysign(float mag, float sgn) {\n"
        "    return sgn < 0.0f ? -fabs(mag) : fabs(mag);\n"
        "}\n"
        "\n"
        "kernel void k_bloch_val(\n"
        "    device const float *sg_in [[buffer(0)]],\n"
        "    device const float2 *umat [[buffer(1)]],\n"
        "    device const float *thick [[buffer(2)]],\n"
        "    device float2 *usym [[buffer(3)]],\n"
        "    device XrStat *st [[buffer(4)]],\n"
        "    constant XrBlochP &p [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint fl = 0u;\n"
        "    uint m = p.n_beams;\n"
        "    for (uint idx = tid; idx < m * m; idx += 256u) {\n"
        "        float2 v = umat[idx];\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) fl |= XR_ST_NONFINITE;\n"
        "    }\n"
        "    for (uint t = tid; t < p.n_thick; t += 256u) {\n"
        "        float tv = thick[t];\n"
        "        if (!isfinite(tv)) fl |= XR_ST_NONFINITE;\n"
        "        else if (tv < 0.0f) fl |= XR_ST_RANGE;\n"
        "    }\n"
        "    ulong n_sg = ulong(p.b1 - p.b0) * m;\n"
        "    ulong sg_off = ulong(p.b0) * m;\n"
        "    for (ulong i = tid; i < n_sg; i += 256u) {\n"
        "        if (!isfinite(sg_in[sg_off + i])) fl |= XR_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) xr_mark(st, fl);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if ((atomic_load_explicit(&st->status_flags, memory_order_relaxed) & XR_ST_NONFINITE) != 0u) return;\n"
        "    uint h_bad = 0u;\n"
        "    for (uint idx = tid; idx < m * m; idx += 256u) {\n"
        "        uint i = idx / m, j = idx % m;\n"
        "        float2 uij = umat[idx], uji = umat[j * m + i];\n"
        "        if (i == j) {\n"
        "            if (fabs(uij.y) > 1e-4f * (1.0f + fabs(uij.x))) h_bad = XR_ST_RANGE;\n"
        "            usym[idx] = float2(uij.x, 0.0f);\n"
        "        } else {\n"
        "            float sc = 1.0f + xr_hypot2(uij.x, uij.y);\n"
        "            if (fabs(uij.x - uji.x) > 1e-4f * sc || fabs(uij.y + uji.y) > 1e-4f * sc) h_bad = XR_ST_RANGE;\n"
        "            usym[idx] = float2(0.5f * (uij.x + uji.x), 0.5f * (uij.y - uji.y));\n"
        "        }\n"
        "    }\n"
        "    if (h_bad != 0u) xr_mark(st, h_bad);\n"
        "}\n"
        "\n"
        "// Tier 1: N <= 32 (1 simdgroup = 32 threads per tilt, 2 tilts per 64-thread TG)\n"
        "kernel void k_bloch_sg32(\n"
        "    device const float *sg_in [[buffer(0)]],\n"
        "    device const float2 *usym [[buffer(1)]],\n"
        "    device const float *thick [[buffer(2)]],\n"
        "    device float2 *psi_out [[buffer(3)]],\n"
        "    device float *inten_out [[buffer(4)]],\n"
        "    device float *gamma_out [[buffer(5)]],\n"
        "    device XrStat *st [[buffer(6)]],\n"
        "    constant XrBlochP &p [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    uint b = p.b0 + tgid * 2u + sg_id;\n"
        "    bool act = (b < p.b1);\n"
        "    uint m = p.n_beams;\n"
        "    const uint STR = 33u;\n"
        "    threadgroup float2 A_all[2][32 * 33];\n"
        "    threadgroup float Z_all[2][32 * 33];\n"
        "    threadgroup float d_all[2][32], e_all[2][32], bt_all[2][32];\n"
        "    threadgroup float2 sd_all[2][32], ph_all[2][32], tv_all[2][32], tw_all[2][32], q_all[2][32];\n"
        "    threadgroup float2 *A = A_all[sg_id];\n"
        "    threadgroup float *Z = Z_all[sg_id];\n"
        "    threadgroup float *d = d_all[sg_id], *e = e_all[sg_id], *betas = bt_all[sg_id];\n"
        "    threadgroup float2 *sub_d = sd_all[sg_id], *ph = ph_all[sg_id];\n"
        "    threadgroup float2 *tv = tv_all[sg_id], *tw = tw_all[sg_id], *qv = q_all[sg_id];\n"
        "\n"
        "    if (act && sg_l < m) {\n"
        "        float diag_add = p.two_k * sg_in[ulong(b) * m + sg_l];\n"
        "        if (!isfinite(diag_add)) { xr_mark(st, XR_ST_NONFINITE); diag_add = 0.0f; }\n"
        "        for (uint j = 0u; j < m; j++) {\n"
        "            float2 u = usym[sg_l * m + j];\n"
        "            if (j == sg_l) {\n"
        "                float dr = u.x + diag_add;\n"
        "                if (!isfinite(dr)) { xr_mark(st, XR_ST_NONFINITE); dr = 0.0f; }\n"
        "                u = float2(dr, 0.0f);\n"
        "            }\n"
        "            A[sg_l * STR + j] = u;\n"
        "            Z[j * STR + sg_l] = (j == sg_l) ? 1.0f : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Complex Hermitian Householder reduction (reflectors stored in-place in lower triangle of A)\n"
        "    for (uint k = 0u; k + 2u < m; k++) {\n"
        "        bool in_k = act && (sg_l > k && sg_l < m);\n"
        "        float2 x = in_k ? A[sg_l * STR + k] : float2(0.0f);\n"
        "        float mx = simd_max(in_k ? (fabs(x.x) > fabs(x.y) ? fabs(x.x) : fabs(x.y)) : 0.0f);\n"
        "        bool do_k = act && (mx > 0.0f);\n"
        "        if (act && !do_k && sg_l == 0u) { betas[k] = 0.0f; sub_d[k + 1u] = float2(0.0f); }\n"
        "        float2 xr = (do_k && in_k) ? (x / mx) : float2(0.0f);\n"
        "        float norm2 = simd_sum(dot(xr, xr));\n"
        "        float s = do_k ? sqrt(norm2) : 1.0f;\n"
        "        float2 x0 = float2(simd_shuffle(xr.x, k + 1u), simd_shuffle(xr.y, k + 1u));\n"
        "        float a0 = do_k ? xr_hypot2(x0.x, x0.y) : 0.0f;\n"
        "        float2 phr = (do_k && a0 > 0.0f) ? (x0 / a0) : float2(1.0f, 0.0f);\n"
        "        float ap = a0 + s;\n"
        "        float beta = do_k ? (1.0f / (s * ap)) : 0.0f;\n"
        "        float2 vi = (sg_l == k + 1u) ? (ap * phr) : xr;\n"
        "        if (do_k && in_k) { tv[sg_l] = vi; A[sg_l * STR + k] = vi; }\n"
        "        if (do_k && sg_l == 0u) { betas[k] = beta; sub_d[k + 1u] = (-mx * s) * phr; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 pi = float2(0.0f);\n"
        "        if (do_k && in_k) {\n"
        "            for (uint j = k + 1u; j < m; j++) pi += xr_cmul(A[sg_l * STR + j], tv[j]);\n"
        "            pi *= beta;\n"
        "        }\n"
        "        float dot_re = simd_sum((do_k && in_k) ? dot(vi, pi) : 0.0f);\n"
        "        if (do_k && in_k) tw[sg_l] = pi - (0.5f * beta * dot_re) * vi;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (do_k && in_k) {\n"
        "            float2 wi = tw[sg_l];\n"
        "            for (uint j = k + 1u; j < m; j++) {\n"
        "                float2 vj = tv[j], wj = tw[j];\n"
        "                float2 upd = xr_cmul_cb(vi, wj) + xr_cmul_cb(wi, vj);\n"
        "                A[sg_l * STR + j] -= upd;\n"
        "            }\n"
        "            A[sg_l * STR + sg_l].y = 0.0f;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (act && sg_l == 0u) {\n"
        "        sub_d[m - 1u] = A[(m - 1u) * STR + (m - 2u)];\n"
        "        for (uint i = 0u; i < m; i++) d[i] = A[i * STR + i].x;\n"
        "        ph[0] = float2(1.0f, 0.0f); e[0] = 0.0f;\n"
        "        for (uint k = 1u; k < m; k++) {\n"
        "            float mag = xr_hypot2(sub_d[k].x, sub_d[k].y);\n"
        "            e[k - 1u] = mag;\n"
        "            if (mag > 0.0f) ph[k] = xr_cmul(sub_d[k] / mag, ph[k - 1u]);\n"
        "            else ph[k] = ph[k - 1u];\n"
        "        }\n"
        "        e[m - 1u] = 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Real symmetric tridiagonal implicit QL (all 32 threads rotate Z rows in parallel)\n"
        "    threadgroup float rot_c[2][32], rot_s[2][32];\n"
        "    threadgroup uint ql_meta[2][2];\n"
        "    for (uint l = 0u; l < m; l++) {\n"
        "        for (uint iter = 0u; iter < 64u; iter++) {\n"
        "            if (act && sg_l == 0u) {\n"
        "                uint k = l;\n"
        "                for (; k + 1u < m; k++) {\n"
        "                    if (fabs(e[k]) <= 1e-7f * (fabs(d[k]) + fabs(d[k + 1u]))) break;\n"
        "                }\n"
        "                ql_meta[sg_id][0] = k;\n"
        "                ql_meta[sg_id][1] = 0u;\n"
        "                if (k != l) {\n"
        "                    float g = (d[l + 1u] - d[l]) / (2.0f * e[l]);\n"
        "                    float r = xr_hypot2(g, 1.0f);\n"
        "                    g = d[k] - d[l] + e[l] / (g + xr_copysign(r, g));\n"
        "                    float sv = 1.0f, cv = 1.0f, pv = 0.0f;\n"
        "                    uint i = k;\n"
        "                    uint cnt = 0u;\n"
        "                    bool brk = false;\n"
        "                    while (i > l) {\n"
        "                        i--;\n"
        "                        float f = sv * e[i], bv = cv * e[i];\n"
        "                        r = xr_hypot2(f, g);\n"
        "                        e[i + 1u] = r;\n"
        "                        if (r == 0.0f) { d[i + 1u] -= pv; e[k] = 0.0f; brk = true; break; }\n"
        "                        sv = f / r; cv = g / r;\n"
        "                        g = d[i + 1u] - pv;\n"
        "                        float rr = (d[i] - g) * sv + 2.0f * cv * bv;\n"
        "                        pv = sv * rr;\n"
        "                        d[i + 1u] = g + pv;\n"
        "                        g = cv * rr - bv;\n"
        "                        rot_c[sg_id][cnt] = cv; rot_s[sg_id][cnt] = sv; cnt++;\n"
        "                    }\n"
        "                    if (!brk) { d[l] -= pv; e[l] = g; e[k] = 0.0f; }\n"
        "                    ql_meta[sg_id][1] = cnt;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint k_cur = ql_meta[sg_id][0], cnt = ql_meta[sg_id][1];\n"
        "            if (!act || k_cur == l) break;\n"
        "            if (sg_l < m && cnt > 0u) {\n"
        "                for (uint r_i = 0u; r_i < cnt; r_i++) {\n"
        "                    uint col = k_cur - 1u - r_i;\n"
        "                    float cv = rot_c[sg_id][r_i], sv = rot_s[sg_id][r_i];\n"
        "                    float g0 = Z[col * STR + sg_l], f0 = Z[(col + 1u) * STR + sg_l];\n"
        "                    Z[(col + 1u) * STR + sg_l] = sv * g0 + cv * f0;\n"
        "                    Z[col * STR + sg_l] = cv * g0 - sv * f0;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Optional sorted gamma_out + unconditional finite eigenvalue check\n"
        "    if (act && sg_l < m && !isfinite(d[sg_l])) xr_mark(st, XR_ST_NONFINITE);\n"
        "    if (act && (p.mask & 2u) != 0u && sg_l == 0u) {\n"
        "        float ds[32];\n"
        "        for (uint i = 0u; i < m; i++) ds[i] = d[i];\n"
        "        for (uint i = 0u; i + 1u < m; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < m; j++) if (ds[j] < ds[best]) best = j;\n"
        "            if (best != i) { float t = ds[i]; ds[i] = ds[best]; ds[best] = t; }\n"
        "        }\n"
        "        ulong gb = ulong(b) * m;\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float gv = ds[i] / p.two_k;\n"
        "            if (!isfinite(gv)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            gamma_out[gb + i] = gv;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // O(N^2) Bloch propagation: q0 = D_ph^H Q_H^H e_inc, c0 = Z^T q0\n"
        "    if (act && sg_l < m) qv[sg_l] = (sg_l == p.inc_beam) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.inc_beam > 0u) {\n"
        "        for (uint k = 0u; k + 2u < m; k++) {\n"
        "            float beta = act ? betas[k] : 0.0f;\n"
        "            bool in_k = act && (beta != 0.0f) && (sg_l > k && sg_l < m);\n"
        "            float2 vi = in_k ? A[sg_l * STR + k] : float2(0.0f);\n"
        "            float2 qi = in_k ? qv[sg_l] : float2(0.0f);\n"
        "            float dr = simd_sum(in_k ? (vi.x * qi.x + vi.y * qi.y) : 0.0f) * beta;\n"
        "            float di = simd_sum(in_k ? (vi.x * qi.y - vi.y * qi.x) : 0.0f) * beta;\n"
        "            if (in_k) qv[sg_l] = qi - float2(vi.x * dr - vi.y * di, vi.x * di + vi.y * dr);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (act && sg_l < m) qv[sg_l] = xr_cmul_cb(qv[sg_l], ph[sg_l]);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float2 c0_j = float2(0.0f);\n"
        "    if (act && sg_l < m) {\n"
        "        if (p.inc_beam == 0u) c0_j = float2(Z[sg_l * STR + 0u], 0.0f);\n"
        "        else {\n"
        "            for (uint i = 0u; i < m; i++) c0_j += Z[sg_l * STR + i] * qv[i];\n"
        "        }\n"
        "        tv[sg_l] = c0_j;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float l_tot = 0.0f;\n"
        "    for (uint ti = 0u; ti < p.n_thick; ti++) {\n"
        "        float tang = thick[ti];\n"
        "        if (act && sg_l < m) {\n"
        "            float cyc = (d[sg_l] / p.two_k) * tang;\n"
        "            float ang = XR_TWO_PI * (cyc - rint(cyc));\n"
        "            float se, ce;\n"
        "            se = sincos(ang, ce);\n"
        "            tw[sg_l] = xr_cmul(tv[sg_l], float2(ce, se));\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (act && sg_l < m) {\n"
        "            float2 yi = float2(0.0f);\n"
        "            for (uint j = 0u; j < m; j++) yi += Z[j * STR + sg_l] * tw[j];\n"
        "            qv[sg_l] = xr_cmul(ph[sg_l], yi);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (int k = int(m) - 3; k >= 0; k--) {\n"
        "            float beta = act ? betas[k] : 0.0f;\n"
        "            bool in_k = act && (beta != 0.0f) && (sg_l > uint(k) && sg_l < m);\n"
        "            float2 vi = in_k ? A[sg_l * STR + uint(k)] : float2(0.0f);\n"
        "            float2 yi = in_k ? qv[sg_l] : float2(0.0f);\n"
        "            float dr = simd_sum(in_k ? (vi.x * yi.x + vi.y * yi.y) : 0.0f) * beta;\n"
        "            float di = simd_sum(in_k ? (vi.x * yi.y - vi.y * yi.x) : 0.0f) * beta;\n"
        "            if (in_k) qv[sg_l] = yi - float2(vi.x * dr - vi.y * di, vi.x * di + vi.y * dr);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (act && sg_l < m) {\n"
        "            float2 ps = qv[sg_l];\n"
        "            if (!isfinite(ps.x) || !isfinite(ps.y)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            ulong ob = (ulong(b) * p.n_thick + ti) * m + sg_l;\n"
        "            psi_out[ob] = ps;\n"
        "            float mag = xr_hypot2(ps.x, ps.y);\n"
        "            float inten = mag * mag;\n"
        "            if (!isfinite(inten)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            if ((p.mask & 1u) != 0u) inten_out[ob] = inten;\n"
        "            l_tot += inten;\n"
        "        }\n"
        "    }\n"
        "    if (p.want_stats != 0u) {\n"
        "        float stot = simd_sum(l_tot);\n"
        "        if (sg_l == 0u && act) xr_atomic_add_f(&st->total_u, stot);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Tier 2: 33 <= N <= 49 (64 threads = 2 simdgroups per tilt, 100% SRAM)\n"
        "kernel void k_bloch_tg49(\n"
        "    device const float *sg_in [[buffer(0)]],\n"
        "    device const float2 *usym [[buffer(1)]],\n"
        "    device const float *thick [[buffer(2)]],\n"
        "    device float2 *psi_out [[buffer(3)]],\n"
        "    device float *inten_out [[buffer(4)]],\n"
        "    device float *gamma_out [[buffer(5)]],\n"
        "    device XrStat *st [[buffer(6)]],\n"
        "    constant XrBlochP &p [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    uint b = p.b0 + tgid;\n"
        "    if (b >= p.b1) return;\n"
        "    uint m = p.n_beams;\n"
        "    const uint STR = 50u;\n"
        "    threadgroup float2 A[49 * 50];\n"
        "    threadgroup float Z[49 * 49];\n"
        "    threadgroup float d[49], e[49], betas[49], rot_c[49], rot_s[49], sg_tmp[2], sg_tmp2[2];\n"
        "    threadgroup float2 sub_d[49], ph[49], tv[49], tw[49], qv[49], x0_sh;\n"
        "    threadgroup uint ql_meta[2];\n"
        "\n"
        "    if (tid < m) {\n"
        "        float diag_add = p.two_k * sg_in[ulong(b) * m + tid];\n"
        "        if (!isfinite(diag_add)) { xr_mark(st, XR_ST_NONFINITE); diag_add = 0.0f; }\n"
        "        for (uint j = 0u; j < m; j++) {\n"
        "            float2 u = usym[tid * m + j];\n"
        "            if (j == tid) {\n"
        "                float dr = u.x + diag_add;\n"
        "                if (!isfinite(dr)) { xr_mark(st, XR_ST_NONFINITE); dr = 0.0f; }\n"
        "                u = float2(dr, 0.0f);\n"
        "            }\n"
        "            A[tid * STR + j] = u;\n"
        "            Z[j * 49u + tid] = (j == tid) ? 1.0f : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint k = 0u; k + 2u < m; k++) {\n"
        "        bool in_k = (tid > k && tid < m);\n"
        "        float2 x = in_k ? A[tid * STR + k] : float2(0.0f);\n"
        "        float smx = simd_max(in_k ? (fabs(x.x) > fabs(x.y) ? fabs(x.x) : fabs(x.y)) : 0.0f);\n"
        "        if (sg_l == 0u) sg_tmp[sg_id] = smx;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float mx = sg_tmp[0] > sg_tmp[1] ? sg_tmp[0] : sg_tmp[1];\n"
        "        bool do_k = (mx > 0.0f);\n"
        "        if (!do_k && tid == 0u) { betas[k] = 0.0f; sub_d[k + 1u] = float2(0.0f); }\n"
        "        float2 xr = (do_k && in_k) ? (x / mx) : float2(0.0f);\n"
        "        float sn2 = simd_sum(dot(xr, xr));\n"
        "        if (sg_l == 0u) sg_tmp2[sg_id] = sn2;\n"
        "        if (do_k && tid == k + 1u) x0_sh = xr;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float s = do_k ? sqrt(sg_tmp2[0] + sg_tmp2[1]) : 1.0f;\n"
        "        float2 x0 = do_k ? x0_sh : float2(0.0f);\n"
        "        float a0 = do_k ? xr_hypot2(x0.x, x0.y) : 0.0f;\n"
        "        float2 phr = (do_k && a0 > 0.0f) ? (x0 / a0) : float2(1.0f, 0.0f);\n"
        "        float ap = a0 + s;\n"
        "        float beta = do_k ? (1.0f / (s * ap)) : 0.0f;\n"
        "        float2 vi = (tid == k + 1u) ? (ap * phr) : xr;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (do_k && in_k) { tv[tid] = vi; A[tid * STR + k] = vi; }\n"
        "        if (do_k && tid == 0u) { betas[k] = beta; sub_d[k + 1u] = (-mx * s) * phr; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 pi = float2(0.0f);\n"
        "        if (do_k && in_k) {\n"
        "            for (uint j = k + 1u; j < m; j++) pi += xr_cmul(A[tid * STR + j], tv[j]);\n"
        "            pi *= beta;\n"
        "        }\n"
        "        float sd = simd_sum((do_k && in_k) ? dot(vi, pi) : 0.0f);\n"
        "        if (sg_l == 0u) sg_tmp[sg_id] = sd;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float dot_re = sg_tmp[0] + sg_tmp[1];\n"
        "        if (do_k && in_k) tw[tid] = pi - (0.5f * beta * dot_re) * vi;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (do_k && in_k) {\n"
        "            float2 wi = tw[tid];\n"
        "            for (uint j = k + 1u; j < m; j++) {\n"
        "                A[tid * STR + j] -= (xr_cmul_cb(vi, tw[j]) + xr_cmul_cb(wi, tv[j]));\n"
        "            }\n"
        "            A[tid * STR + tid].y = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        sub_d[m - 1u] = A[(m - 1u) * STR + (m - 2u)];\n"
        "        for (uint i = 0u; i < m; i++) d[i] = A[i * STR + i].x;\n"
        "        ph[0] = float2(1.0f, 0.0f); e[0] = 0.0f;\n"
        "        for (uint k = 1u; k < m; k++) {\n"
        "            float mag = xr_hypot2(sub_d[k].x, sub_d[k].y);\n"
        "            e[k - 1u] = mag;\n"
        "            ph[k] = (mag > 0.0f) ? xr_cmul(sub_d[k] / mag, ph[k - 1u]) : ph[k - 1u];\n"
        "        }\n"
        "        e[m - 1u] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint l = 0u; l < m; l++) {\n"
        "        for (uint iter = 0u; iter < 64u; iter++) {\n"
        "            if (tid == 0u) {\n"
        "                uint k = l;\n"
        "                for (; k + 1u < m; k++) {\n"
        "                    if (fabs(e[k]) <= 1e-7f * (fabs(d[k]) + fabs(d[k + 1u]))) break;\n"
        "                }\n"
        "                ql_meta[0] = k; ql_meta[1] = 0u;\n"
        "                if (k != l) {\n"
        "                    float g = (d[l + 1u] - d[l]) / (2.0f * e[l]);\n"
        "                    float r = xr_hypot2(g, 1.0f);\n"
        "                    g = d[k] - d[l] + e[l] / (g + xr_copysign(r, g));\n"
        "                    float sv = 1.0f, cv = 1.0f, pv = 0.0f;\n"
        "                    uint i = k, cnt = 0u; bool brk = false;\n"
        "                    while (i > l) {\n"
        "                        i--;\n"
        "                        float f = sv * e[i], bv = cv * e[i];\n"
        "                        r = xr_hypot2(f, g); e[i + 1u] = r;\n"
        "                        if (r == 0.0f) { d[i + 1u] -= pv; e[k] = 0.0f; brk = true; break; }\n"
        "                        sv = f / r; cv = g / r; g = d[i + 1u] - pv;\n"
        "                        float rr = (d[i] - g) * sv + 2.0f * cv * bv;\n"
        "                        pv = sv * rr; d[i + 1u] = g + pv; g = cv * rr - bv;\n"
        "                        rot_c[cnt] = cv; rot_s[cnt] = sv; cnt++;\n"
        "                    }\n"
        "                    if (!brk) { d[l] -= pv; e[l] = g; e[k] = 0.0f; }\n"
        "                    ql_meta[1] = cnt;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint k_cur = ql_meta[0], cnt = ql_meta[1];\n"
        "            if (k_cur == l) break;\n"
        "            if (tid < m && cnt > 0u) {\n"
        "                for (uint r_i = 0u; r_i < cnt; r_i++) {\n"
        "                    uint col = k_cur - 1u - r_i;\n"
        "                    float cv = rot_c[r_i], sv = rot_s[r_i];\n"
        "                    float g0 = Z[col * 49u + tid], f0 = Z[(col + 1u) * 49u + tid];\n"
        "                    Z[(col + 1u) * 49u + tid] = sv * g0 + cv * f0;\n"
        "                    Z[col * 49u + tid] = cv * g0 - sv * f0;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (tid < m && !isfinite(d[tid])) xr_mark(st, XR_ST_NONFINITE);\n"
        "    if ((p.mask & 2u) != 0u && tid == 0u) {\n"
        "        float ds[49];\n"
        "        for (uint i = 0u; i < m; i++) ds[i] = d[i];\n"
        "        for (uint i = 0u; i + 1u < m; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < m; j++) if (ds[j] < ds[best]) best = j;\n"
        "            if (best != i) { float t = ds[i]; ds[i] = ds[best]; ds[best] = t; }\n"
        "        }\n"
        "        ulong gb = ulong(b) * m;\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float gv = ds[i] / p.two_k;\n"
        "            if (!isfinite(gv)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            gamma_out[gb + i] = gv;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (tid < m) qv[tid] = (tid == p.inc_beam) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.inc_beam > 0u) {\n"
        "        for (uint k = 0u; k + 2u < m; k++) {\n"
        "            float beta = betas[k];\n"
        "            if (beta == 0.0f) continue;\n"
        "            bool in_k = (tid > k && tid < m);\n"
        "            float2 vi = in_k ? A[tid * STR + k] : float2(0.0f);\n"
        "            float2 qi = in_k ? qv[tid] : float2(0.0f);\n"
        "            float sdr = simd_sum(in_k ? (vi.x * qi.x + vi.y * qi.y) : 0.0f);\n"
        "            float sdi = simd_sum(in_k ? (vi.x * qi.y - vi.y * qi.x) : 0.0f);\n"
        "            if (sg_l == 0u) { tv[sg_id] = float2(sdr, sdi); }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float2 dsum = (tv[0] + tv[1]) * beta;\n"
        "            if (in_k) qv[tid] = qi - float2(vi.x * dsum.x - vi.y * dsum.y, vi.x * dsum.y + vi.y * dsum.x);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid < m) qv[tid] = xr_cmul_cb(qv[tid], ph[tid]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < m) {\n"
        "        float2 c0 = (p.inc_beam == 0u) ? float2(Z[tid * 49u], 0.0f) : float2(0.0f);\n"
        "        if (p.inc_beam != 0u) for (uint i = 0u; i < m; i++) c0 += Z[tid * 49u + i] * qv[i];\n"
        "        tv[tid] = c0;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float l_tot = 0.0f;\n"
        "    for (uint ti = 0u; ti < p.n_thick; ti++) {\n"
        "        float tang = thick[ti];\n"
        "        if (tid < m) {\n"
        "            float cyc = (d[tid] / p.two_k) * tang;\n"
        "            float ang = XR_TWO_PI * (cyc - rint(cyc));\n"
        "            float se, ce;\n"
        "            se = sincos(ang, ce);\n"
        "            tw[tid] = xr_cmul(tv[tid], float2(ce, se));\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < m) {\n"
        "            float2 yi = float2(0.0f);\n"
        "            for (uint j = 0u; j < m; j++) yi += Z[j * 49u + tid] * tw[j];\n"
        "            qv[tid] = xr_cmul(ph[tid], yi);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (int k = int(m) - 3; k >= 0; k--) {\n"
        "            float beta = betas[k];\n"
        "            if (beta == 0.0f) continue;\n"
        "            bool in_k = (tid > uint(k) && tid < m);\n"
        "            float2 vi = in_k ? A[tid * STR + uint(k)] : float2(0.0f);\n"
        "            float2 yi = in_k ? qv[tid] : float2(0.0f);\n"
        "            float sdr = simd_sum(in_k ? (vi.x * yi.x + vi.y * yi.y) : 0.0f);\n"
        "            float sdi = simd_sum(in_k ? (vi.x * yi.y - vi.y * yi.x) : 0.0f);\n"
        "            if (sg_l == 0u) { tw[sg_id] = float2(sdr, sdi); }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float2 dsum = (tw[0] + tw[1]) * beta;\n"
        "            if (in_k) qv[tid] = yi - float2(vi.x * dsum.x - vi.y * dsum.y, vi.x * dsum.y + vi.y * dsum.x);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid < m) {\n"
        "            float2 ps = qv[tid];\n"
        "            if (!isfinite(ps.x) || !isfinite(ps.y)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            ulong ob = (ulong(b) * p.n_thick + ti) * m + tid;\n"
        "            psi_out[ob] = ps;\n"
        "            float mag = xr_hypot2(ps.x, ps.y);\n"
        "            float inten = mag * mag;\n"
        "            if (!isfinite(inten)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            if ((p.mask & 1u) != 0u) inten_out[ob] = inten;\n"
        "            l_tot += inten;\n"
        "        }\n"
        "    }\n"
        "    if (p.want_stats != 0u) {\n"
        "        float stot = simd_sum(l_tot);\n"
        "        if (sg_l == 0u) sg_tmp[sg_id] = stot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) xr_atomic_add_f(&st->total_u, sg_tmp[0] + sg_tmp[1]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Tier 3: 50 <= N <= 64 (64 threads per tilt; A in private device scratch, Z in SRAM)\n"
        "kernel void k_bloch_tg64(\n"
        "    device const float *sg_in [[buffer(0)]],\n"
        "    device const float2 *usym [[buffer(1)]],\n"
        "    device const float *thick [[buffer(2)]],\n"
        "    device float2 *A_pool [[buffer(3)]],\n"
        "    device float2 *psi_out [[buffer(4)]],\n"
        "    device float *inten_out [[buffer(5)]],\n"
        "    device float *gamma_out [[buffer(6)]],\n"
        "    device XrStat *st [[buffer(7)]],\n"
        "    constant XrBlochP &p [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    uint b = p.b0 + tgid;\n"
        "    if (b >= p.b1) return;\n"
        "    uint m = p.n_beams;\n"
        "    device float2 *A = A_pool + ulong(tgid) * ulong(m) * ulong(m);\n"
        "    threadgroup float Z[64 * 64];\n"
        "    threadgroup float d[64], e[64], betas[64], rot_c[64], rot_s[64], sg_tmp[2], sg_tmp2[2];\n"
        "    threadgroup float2 sub_d[64], ph[64], tv[64], tw[64], qv[64], x0_sh;\n"
        "    threadgroup uint ql_meta[2];\n"
        "\n"
        "    if (tid < m) {\n"
        "        float diag_add = p.two_k * sg_in[ulong(b) * m + tid];\n"
        "        if (!isfinite(diag_add)) { xr_mark(st, XR_ST_NONFINITE); diag_add = 0.0f; }\n"
        "        for (uint j = 0u; j < m; j++) {\n"
        "            float2 u = usym[tid * m + j];\n"
        "            if (j == tid) {\n"
        "                float dr = u.x + diag_add;\n"
        "                if (!isfinite(dr)) { xr_mark(st, XR_ST_NONFINITE); dr = 0.0f; }\n"
        "                u = float2(dr, 0.0f);\n"
        "            }\n"
        "            A[tid * m + j] = u;\n"
        "            Z[j * 64u + tid] = (j == tid) ? 1.0f : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint k = 0u; k + 2u < m; k++) {\n"
        "        bool in_k = (tid > k && tid < m);\n"
        "        float2 x = in_k ? A[tid * m + k] : float2(0.0f);\n"
        "        float smx = simd_max(in_k ? (fabs(x.x) > fabs(x.y) ? fabs(x.x) : fabs(x.y)) : 0.0f);\n"
        "        if (sg_l == 0u) sg_tmp[sg_id] = smx;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float mx = sg_tmp[0] > sg_tmp[1] ? sg_tmp[0] : sg_tmp[1];\n"
        "        bool do_k = (mx > 0.0f);\n"
        "        if (!do_k && tid == 0u) { betas[k] = 0.0f; sub_d[k + 1u] = float2(0.0f); }\n"
        "        float2 xr = (do_k && in_k) ? (x / mx) : float2(0.0f);\n"
        "        float sn2 = simd_sum(dot(xr, xr));\n"
        "        if (sg_l == 0u) sg_tmp2[sg_id] = sn2;\n"
        "        if (do_k && tid == k + 1u) x0_sh = xr;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float s = do_k ? sqrt(sg_tmp2[0] + sg_tmp2[1]) : 1.0f;\n"
        "        float2 x0 = do_k ? x0_sh : float2(0.0f);\n"
        "        float a0 = do_k ? xr_hypot2(x0.x, x0.y) : 0.0f;\n"
        "        float2 phr = (do_k && a0 > 0.0f) ? (x0 / a0) : float2(1.0f, 0.0f);\n"
        "        float ap = a0 + s;\n"
        "        float beta = do_k ? (1.0f / (s * ap)) : 0.0f;\n"
        "        float2 vi = (tid == k + 1u) ? (ap * phr) : xr;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (do_k && in_k) { tv[tid] = vi; A[tid * m + k] = vi; }\n"
        "        if (do_k && tid == 0u) { betas[k] = beta; sub_d[k + 1u] = (-mx * s) * phr; }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        float2 pi = float2(0.0f);\n"
        "        if (do_k && in_k) {\n"
        "            for (uint j = k + 1u; j < m; j++) pi += xr_cmul(A[tid * m + j], tv[j]);\n"
        "            pi *= beta;\n"
        "        }\n"
        "        float sd = simd_sum((do_k && in_k) ? dot(vi, pi) : 0.0f);\n"
        "        if (sg_l == 0u) sg_tmp[sg_id] = sd;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float dot_re = sg_tmp[0] + sg_tmp[1];\n"
        "        if (do_k && in_k) tw[tid] = pi - (0.5f * beta * dot_re) * vi;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (do_k && in_k) {\n"
        "            float2 wi = tw[tid];\n"
        "            for (uint j = k + 1u; j < m; j++) {\n"
        "                A[tid * m + j] -= (xr_cmul_cb(vi, tw[j]) + xr_cmul_cb(wi, tv[j]));\n"
        "            }\n"
        "            A[tid * m + tid].y = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        sub_d[m - 1u] = A[(m - 1u) * m + (m - 2u)];\n"
        "        for (uint i = 0u; i < m; i++) d[i] = A[i * m + i].x;\n"
        "        ph[0] = float2(1.0f, 0.0f); e[0] = 0.0f;\n"
        "        for (uint k = 1u; k < m; k++) {\n"
        "            float mag = xr_hypot2(sub_d[k].x, sub_d[k].y);\n"
        "            e[k - 1u] = mag;\n"
        "            ph[k] = (mag > 0.0f) ? xr_cmul(sub_d[k] / mag, ph[k - 1u]) : ph[k - 1u];\n"
        "        }\n"
        "        e[m - 1u] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint l = 0u; l < m; l++) {\n"
        "        for (uint iter = 0u; iter < 64u; iter++) {\n"
        "            if (tid == 0u) {\n"
        "                uint k = l;\n"
        "                for (; k + 1u < m; k++) {\n"
        "                    if (fabs(e[k]) <= 1e-7f * (fabs(d[k]) + fabs(d[k + 1u]))) break;\n"
        "                }\n"
        "                ql_meta[0] = k; ql_meta[1] = 0u;\n"
        "                if (k != l) {\n"
        "                    float g = (d[l + 1u] - d[l]) / (2.0f * e[l]);\n"
        "                    float r = xr_hypot2(g, 1.0f);\n"
        "                    g = d[k] - d[l] + e[l] / (g + xr_copysign(r, g));\n"
        "                    float sv = 1.0f, cv = 1.0f, pv = 0.0f;\n"
        "                    uint i = k, cnt = 0u; bool brk = false;\n"
        "                    while (i > l) {\n"
        "                        i--;\n"
        "                        float f = sv * e[i], bv = cv * e[i];\n"
        "                        r = xr_hypot2(f, g); e[i + 1u] = r;\n"
        "                        if (r == 0.0f) { d[i + 1u] -= pv; e[k] = 0.0f; brk = true; break; }\n"
        "                        sv = f / r; cv = g / r; g = d[i + 1u] - pv;\n"
        "                        float rr = (d[i] - g) * sv + 2.0f * cv * bv;\n"
        "                        pv = sv * rr; d[i + 1u] = g + pv; g = cv * rr - bv;\n"
        "                        rot_c[cnt] = cv; rot_s[cnt] = sv; cnt++;\n"
        "                    }\n"
        "                    if (!brk) { d[l] -= pv; e[l] = g; e[k] = 0.0f; }\n"
        "                    ql_meta[1] = cnt;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint k_cur = ql_meta[0], cnt = ql_meta[1];\n"
        "            if (k_cur == l) break;\n"
        "            if (tid < m && cnt > 0u) {\n"
        "                for (uint r_i = 0u; r_i < cnt; r_i++) {\n"
        "                    uint col = k_cur - 1u - r_i;\n"
        "                    float cv = rot_c[r_i], sv = rot_s[r_i];\n"
        "                    float g0 = Z[col * 64u + tid], f0 = Z[(col + 1u) * 64u + tid];\n"
        "                    Z[(col + 1u) * 64u + tid] = sv * g0 + cv * f0;\n"
        "                    Z[col * 64u + tid] = cv * g0 - sv * f0;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (tid < m && !isfinite(d[tid])) xr_mark(st, XR_ST_NONFINITE);\n"
        "    if ((p.mask & 2u) != 0u && tid == 0u) {\n"
        "        float ds[64];\n"
        "        for (uint i = 0u; i < m; i++) ds[i] = d[i];\n"
        "        for (uint i = 0u; i + 1u < m; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < m; j++) if (ds[j] < ds[best]) best = j;\n"
        "            if (best != i) { float t = ds[i]; ds[i] = ds[best]; ds[best] = t; }\n"
        "        }\n"
        "        ulong gb = ulong(b) * m;\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float gv = ds[i] / p.two_k;\n"
        "            if (!isfinite(gv)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            gamma_out[gb + i] = gv;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (tid < m) qv[tid] = (tid == p.inc_beam) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.inc_beam > 0u) {\n"
        "        for (uint k = 0u; k + 2u < m; k++) {\n"
        "            float beta = betas[k];\n"
        "            if (beta == 0.0f) continue;\n"
        "            bool in_k = (tid > k && tid < m);\n"
        "            float2 vi = in_k ? A[tid * m + k] : float2(0.0f);\n"
        "            float2 qi = in_k ? qv[tid] : float2(0.0f);\n"
        "            float sdr = simd_sum(in_k ? (vi.x * qi.x + vi.y * qi.y) : 0.0f);\n"
        "            float sdi = simd_sum(in_k ? (vi.x * qi.y - vi.y * qi.x) : 0.0f);\n"
        "            if (sg_l == 0u) tv[sg_id] = float2(sdr, sdi);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float2 dsum = (tv[0] + tv[1]) * beta;\n"
        "            if (in_k) qv[tid] = qi - float2(vi.x * dsum.x - vi.y * dsum.y, vi.x * dsum.y + vi.y * dsum.x);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid < m) qv[tid] = xr_cmul_cb(qv[tid], ph[tid]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < m) {\n"
        "        float2 c0 = (p.inc_beam == 0u) ? float2(Z[tid * 64u], 0.0f) : float2(0.0f);\n"
        "        if (p.inc_beam != 0u) for (uint i = 0u; i < m; i++) c0 += Z[tid * 64u + i] * qv[i];\n"
        "        tv[tid] = c0;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float l_tot = 0.0f;\n"
        "    for (uint ti = 0u; ti < p.n_thick; ti++) {\n"
        "        float tang = thick[ti];\n"
        "        if (tid < m) {\n"
        "            float cyc = (d[tid] / p.two_k) * tang;\n"
        "            float ang = XR_TWO_PI * (cyc - rint(cyc));\n"
        "            float se, ce;\n"
        "            se = sincos(ang, ce);\n"
        "            tw[tid] = xr_cmul(tv[tid], float2(ce, se));\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < m) {\n"
        "            float2 yi = float2(0.0f);\n"
        "            for (uint j = 0u; j < m; j++) yi += Z[j * 64u + tid] * tw[j];\n"
        "            qv[tid] = xr_cmul(ph[tid], yi);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (int k = int(m) - 3; k >= 0; k--) {\n"
        "            float beta = betas[k];\n"
        "            if (beta == 0.0f) continue;\n"
        "            bool in_k = (tid > uint(k) && tid < m);\n"
        "            float2 vi = in_k ? A[tid * m + uint(k)] : float2(0.0f);\n"
        "            float2 yi = in_k ? qv[tid] : float2(0.0f);\n"
        "            float sdr = simd_sum(in_k ? (vi.x * yi.x + vi.y * yi.y) : 0.0f);\n"
        "            float sdi = simd_sum(in_k ? (vi.x * yi.y - vi.y * yi.x) : 0.0f);\n"
        "            if (sg_l == 0u) tw[sg_id] = float2(sdr, sdi);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float2 dsum = (tw[0] + tw[1]) * beta;\n"
        "            if (in_k) qv[tid] = yi - float2(vi.x * dsum.x - vi.y * dsum.y, vi.x * dsum.y + vi.y * dsum.x);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid < m) {\n"
        "            float2 ps = qv[tid];\n"
        "            if (!isfinite(ps.x) || !isfinite(ps.y)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            ulong ob = (ulong(b) * p.n_thick + ti) * m + tid;\n"
        "            psi_out[ob] = ps;\n"
        "            float mag = xr_hypot2(ps.x, ps.y);\n"
        "            float inten = mag * mag;\n"
        "            if (!isfinite(inten)) xr_mark(st, XR_ST_NONFINITE);\n"
        "            if ((p.mask & 1u) != 0u) inten_out[ob] = inten;\n"
        "            l_tot += inten;\n"
        "        }\n"
        "    }\n"
        "    if (p.want_stats != 0u) {\n"
        "        float stot = simd_sum(l_tot);\n"
        "        if (sg_l == 0u) sg_tmp[sg_id] = stot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) xr_atomic_add_f(&st->total_u, sg_tmp[0] + sg_tmp[1]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------- Pillar 6: SAXS / SANS Engine --------------------\n"
        "constant float k_gl16_x[16] = {\n"
        "    0.0052995325f, 0.0277124885f, 0.0671843988f, 0.1222977958f,\n"
        "    0.1910618778f, 0.2709916112f, 0.3591982246f, 0.4524937451f,\n"
        "    0.5475062549f, 0.6408017754f, 0.7290083888f, 0.8089381222f,\n"
        "    0.8777022042f, 0.9328156012f, 0.9722875115f, 0.9947004675f};\n"
        "constant float k_gl16_w[16] = {\n"
        "    0.0135762297f, 0.0311267620f, 0.0475792558f, 0.0623144856f,\n"
        "    0.0747979944f, 0.0845782597f, 0.0913017075f, 0.0947253052f,\n"
        "    0.0947253052f, 0.0913017075f, 0.0845782597f, 0.0747979944f,\n"
        "    0.0623144856f, 0.0475792558f, 0.0311267620f, 0.0135762297f};\n"
        "constant float k_gl8_x[8] = {\n"
        "    0.0198550718f, 0.1016667613f, 0.2372337950f, 0.4082826788f,\n"
        "    0.5917173212f, 0.7627662050f, 0.8983332387f, 0.9801449282f};\n"
        "constant float k_gl8_w[8] = {\n"
        "    0.0506142681f, 0.1111905172f, 0.1568533229f, 0.1813418917f,\n"
        "    0.1813418917f, 0.1568533229f, 0.1111905172f, 0.0506142681f};\n"
        "\n"
        "static inline float saxs_f1_g(float x) {\n"
        "    if (x < 0.5f) {\n"
        "        float x2 = x * x;\n"
        "        return 1.0f - x2 * (0.1f - x2 * ((1.0f / 280.0f) - x2 * ((1.0f / 15120.0f) - x2 * (1.0f / 1330560.0f))));\n"
        "    }\n"
        "    float sx, cx; sx = sincos(x, cx);\n"
        "    return 3.0f * (sx - x * cx) / (x * x * x);\n"
        "}\n"
        "static inline float saxs_sinc_g(float x) {\n"
        "    if (x < 1e-3f) { float x2 = x * x; return 1.0f - x2 * (1.0f/6.0f - x2 * (1.0f/120.0f)); }\n"
        "    return sin(x) / x;\n"
        "}\n"
        "static inline float saxs_2j1_g(float x) {\n"
        "    if (x < 0.25f) { float x2 = x*x; return 1.0f - x2*(0.125f - x2*(1.0f/192.0f - x2*(1.0f/9216.0f))); }\n"
        "    if (x <= 3.0f) {\n"
        "        float t = x / 3.0f, t2 = t * t;\n"
        "        return 2.0f * (0.5f + t2*(-0.56249985f + t2*(0.21093573f + t2*(-0.03954289f +\n"
        "               t2*(0.00443319f + t2*(-0.00031761f + t2*0.00001109f))))));\n"
        "    }\n"
        "    float t = 3.0f / x;\n"
        "    float f1 = 0.79788456f + t*(0.00000156f + t*(0.01659667f + t*(0.00017105f +\n"
        "               t*(-0.00249511f + t*(0.00113653f - t*0.00020033f)))));\n"
        "    float th1 = x - 2.35619449f + t*(0.12499612f + t*(0.00005650f + t*(-0.00637879f +\n"
        "                t*(0.00074348f + t*(0.00079824f - t*0.00029166f)))));\n"
        "    return 2.0f * f1 * cos(th1) / (x * sqrt(x));\n"
        "}\n"
        "static inline float saxs_py_g(float q, float eta, float r_hs) {\n"
        "    if (eta <= 0.0f) return 1.0f;\n"
        "    float d = 1.0f - eta, d4 = d*d*d*d;\n"
        "    float alpha = ((1.0f + 2.0f*eta)*(1.0f + 2.0f*eta)) / d4;\n"
        "    float beta = (-6.0f*eta*(1.0f + 0.5f*eta)*(1.0f + 0.5f*eta)) / d4;\n"
        "    float gamma = 0.5f * eta * alpha;\n"
        "    float A = 2.0f * q * r_hs;\n"
        "    float g_a;\n"
        "    if (A < 1.2f) {\n"
        "        float a2 = A * A;\n"
        "        float t1 = (1.0f/3.0f) + a2*(-1.0f/30.0f + a2*(1.0f/840.0f + a2*(-1.0f/45360.0f + a2*(1.0f/3991680.0f - a2/518918400.0f))));\n"
        "        float t2 = 0.25f + a2*(-1.0f/36.0f + a2*(1.0f/960.0f + a2*(-1.0f/50400.0f + a2*(1.0f/4354560.0f - a2/558835200.0f))));\n"
        "        float t3 = (1.0f/6.0f) + a2*(-1.0f/48.0f + a2*(1.0f/1200.0f + a2*(-1.0f/60480.0f + a2*(1.0f/5080320.0f - a2/638668800.0f))));\n"
        "        g_a = alpha * t1 + beta * t2 + gamma * t3;\n"
        "    } else {\n"
        "        float sA, cA; sA = sincos(A, cA);\n"
        "        float a2 = A*A, a3 = a2*A, a4 = a2*a2, a6 = a4*a2;\n"
        "        float t1 = (sA - A*cA) / a3;\n"
        "        float t2 = (2.0f*A*sA + (2.0f - a2)*cA - 2.0f) / a4;\n"
        "        float t3 = (-a4*cA + 4.0f*((3.0f*a2 - 6.0f)*cA + (a3 - 6.0f*A)*sA + 6.0f)) / a6;\n"
        "        g_a = alpha * t1 + beta * t2 + gamma * t3;\n"
        "    }\n"
        "    return 1.0f / (1.0f + 24.0f * eta * g_a);\n"
        "}\n"
        "\n"
        "kernel void k_saxs_val(\n"
        "    device const float *q_in [[buffer(0)]],\n"
        "    device const float *models [[buffer(1)]],\n"
        "    device const float *i_exp [[buffer(2)]],\n"
        "    device const float *s_exp [[buffer(3)]],\n"
        "    device XrStat *st [[buffer(4)]],\n"
        "    constant XrSaxsP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    for (uint i = gid; i < p.n_q; i += gsz) {\n"
        "        float q = q_in[i];\n"
        "        if (!isfinite(q)) fl |= XR_ST_NONFINITE;\n"
        "        else if (q < 0.0f) fl |= XR_ST_RANGE;\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            if (!isfinite(i_exp[i])) fl |= XR_ST_NONFINITE;\n"
        "            float sv = s_exp[i];\n"
        "            if (!isfinite(sv)) fl |= XR_ST_NONFINITE;\n"
        "            else if (!xr_pos_f32(sv)) fl |= XR_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    for (uint mi = p.m0 + gid; mi < p.m1; mi += gsz) {\n"
        "        ulong mb = ulong(mi) * 12ul;\n"
        "        bool fin = true;\n"
        "        for (uint k = 0u; k < 10u; k++) if (!isfinite(models[mb + k])) fin = false;\n"
        "        if (!fin) { fl |= XR_ST_NONFINITE; continue; }\n"
        "        float phi = models[mb], r1 = models[mb+2], r2 = models[mb+3], r3 = models[mb+4];\n"
        "        float pds = models[mb+6], eta = models[mb+7], rhs = models[mb+8];\n"
        "        if (phi < 0.0f || !xr_pos_f32(r1) || pds < 0.0f || pds > 0.8f ||\n"
        "            eta < 0.0f || eta > 0.68f || (eta > 0.0f && !xr_pos_f32(rhs))) fl |= XR_ST_RANGE;\n"
        "        if (p.shape == 1u && r2 < 0.0f) fl |= XR_ST_RANGE;\n"
        "        if (p.shape == 2u && (!xr_pos_f32(r2) || !xr_prod_pos_f32(r1, r2))) fl |= XR_ST_RANGE;\n"
        "        if (p.shape == 3u && (!xr_pos_f32(r2) || !xr_pos_f32(r3) || !xr_prod_pos_f32(r1, r2) || !xr_prod_pos_f32(r2, r3))) fl |= XR_ST_RANGE;\n"
        "    }\n"
        "    if (fl != 0u) xr_mark(st, fl);\n"
        "}\n"
        "\n"
        "kernel void k_saxs_eval(\n"
        "    device const float *q_in [[buffer(0)]],\n"
        "    device const float *models [[buffer(1)]],\n"
        "    device const float *i_exp [[buffer(2)]],\n"
        "    device const float *s_exp [[buffer(3)]],\n"
        "    device float *iq_out [[buffer(4)]],\n"
        "    device float *met_out [[buffer(5)]],\n"
        "    device XrStat *st [[buffer(6)]],\n"
        "    constant XrSaxsP &p [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_l [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "\n"
        "    uint mi = p.m0 + tgid;\n"
        "    if (mi >= p.m1) return;\n"
        "    threadgroup float rn[32], wn[32], vr2[32], ac[32], as_[32], msh[10], sc_sh[4];\n"
        "    threadgroup uint npd_sh, ok_sh;\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        ulong mb = ulong(mi) * 12ul;\n"
        "        for (uint k = 0u; k < 10u; k++) msh[k] = models[mb + k];\n"
        "        float r1 = msh[2], r2 = msh[3], r3 = msh[4], pds = msh[6];\n"
        "        uint npd = 1u;\n"
        "        if (p.pd_dist == 0u || pds <= 0.0f) {\n"
        "            rn[0] = r1; wn[0] = 1.0f;\n"
        "        } else {\n"
        "            npd = (p.pd_pts == 0u) ? 15u : p.pd_pts;\n"
        "            if (npd == 1u) { rn[0] = r1; wn[0] = 1.0f; }\n"
        "            else {\n"
        "                float wsum = 0.0f;\n"
        "                if (p.pd_dist == 1u) {\n"
        "                    float z = 1.0f / (pds * pds) - 1.0f;\n"
        "                    float rlo = max(1e-3f * r1, r1 * (1.0f - 4.0f * pds));\n"
        "                    float rhi = r1 * (1.0f + 5.0f * pds);\n"
        "                    float lpk = z * log(z > 0.0f ? (z / (z + 1.0f)) : 1e-6f) - (z > 0.0f ? z : 0.0f);\n"
        "                    for (uint k = 0u; k < npd; k++) {\n"
        "                        float rk = rlo + ((float(k) + 0.5f) / float(npd)) * (rhi - rlo);\n"
        "                        float x = rk / r1;\n"
        "                        float lw;\n"
        "                        if (z > 1e-3f) {\n"
        "                            float u = ((z + 1.0f) * x) / z - 1.0f;\n"
        "                            float lu = (fabs(u) < 0.125f)\n"
        "                                ? (u * (1.0f - u * (0.5f - u * ((1.0f/3.0f) - u * (0.25f - u * 0.2f)))))\n"
        "                                : log(1.0f + u);\n"
        "                            lw = z * (lu - u);\n"
        "                        } else {\n"
        "                            lw = z * log(x) - (z + 1.0f) * x - lpk;\n"
        "                        }\n"
        "                        float wk = exp(lw);\n"
        "                        rn[k] = rk; wn[k] = wk; wsum += wk;\n"
        "                    }\n"
        "                } else {\n"
        "                    float s2 = pds * pds;\n"
        "                    float lp = (s2 < 0.125f)\n"
        "                        ? (s2 * (1.0f - s2 * (0.5f - s2 * ((1.0f/3.0f) - s2 * (0.25f - s2 * 0.2f)))))\n"
        "                        : log(1.0f + s2);\n"
        "                    float sln = sqrt(lp);\n"
        "                    float mln = log(r1) - 0.5f * lp;\n"
        "                    for (uint k = 0u; k < npd; k++) {\n"
        "                        float t = -4.0f + 8.0f * ((float(k) + 0.5f) / float(npd));\n"
        "                        float rk = exp(mln + sln * t);\n"
        "                        float wk = exp(-0.5f * t * t);\n"
        "                        rn[k] = rk; wn[k] = wk; wsum += wk;\n"
        "                    }\n"
        "                }\n"
        "                if (wsum > 0.0f) for (uint k = 0u; k < npd; k++) wn[k] = wn[k] / wsum;\n"
        "                else { npd = 1u; rn[0] = r1; wn[0] = 1.0f; }\n"
        "            }\n"
        "        }\n"
        "        float fpi3 = (4.0f / 3.0f) * XR_PI;\n"
        "        float vk[32], vck[32], vmean = 0.0f;\n"
        "        for (uint k = 0u; k < npd; k++) {\n"
        "            float rk = rn[k];\n"
        "            if (p.shape == 0u) vk[k] = fpi3 * rk * rk * rk;\n"
        "            else if (p.shape == 1u) { float rs = rk + r2; vck[k] = fpi3*rk*rk*rk; vk[k] = fpi3*rs*rs*rs; }\n"
        "            else if (p.shape == 2u) vk[k] = XR_PI * rk * rk * r2;\n"
        "            else vk[k] = fpi3 * rk * r2 * r3;\n"
        "            vmean += wn[k] * vk[k];\n"
        "        }\n"
        "        ok_sh = xr_pos_f32(vmean) ? 1u : 0u;\n"
        "        if (ok_sh == 0u) xr_mark(st, XR_ST_RANGE);\n"
        "        else {\n"
        "            float drho = msh[1], sld_s = msh[5];\n"
        "            for (uint k = 0u; k < npd; k++) {\n"
        "                float vr = vk[k] / vmean;\n"
        "                vr2[k] = wn[k] * vr * vr;\n"
        "                if (p.shape == 1u) {\n"
        "                    ac[k] = (drho - sld_s) * (vck[k] / vmean);\n"
        "                    as_[k] = sld_s * vr;\n"
        "                }\n"
        "            }\n"
        "            float rg = 0.0f;\n"
        "            if (p.shape == 0u) rg = sqrt(0.6f) * r1;\n"
        "            else if (p.shape == 1u) {\n"
        "                float rs = r1 + r2, dc = drho - sld_s;\n"
        "                float q = r1 / rs, q3 = q * q * q, q5 = q3 * q * q;\n"
        "                float num = dc * q5 + sld_s;\n"
        "                float den = dc * q3 + sld_s;\n"
        "                float rg2 = fabs(den) > 1e-30f ? (0.6f * rs * rs * (num / den)) : 0.0f;\n"
        "                rg = rg2 > 0.0f ? sqrt(rg2) : 0.0f;\n"
        "            } else if (p.shape == 2u) rg = sqrt(0.5f * r1 * r1 + (r2 * r2) / 12.0f);\n"
        "            else rg = sqrt((r1*r1 + r2*r2 + r3*r3) * 0.2f);\n"
        "            sc_sh[0] = vmean;\n"
        "            sc_sh[1] = rg;\n"
        "            sc_sh[2] = saxs_py_g(0.0f, msh[7], msh[8]);\n"
        "            sc_sh[3] = (p.shape == 1u) ? (msh[0] * vmean) : (msh[0] * drho * drho * vmean);\n"
        "        }\n"
        "        npd_sh = npd;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (ok_sh == 0u) return;\n"
        "\n"
        "    uint npd = npd_sh;\n"
        "    float pre = sc_sh[3], r2 = msh[3], r3 = msh[4], eta = msh[7], rhs = msh[8], ibg = msh[9];\n"
        "    bool has_exp = ((p.mask & 1u) != 0u);\n"
        "    float l_tot = 0.0f, l_chi2 = 0.0f;\n"
        "    uint l_bad = 0u;\n"
        "    ulong out_b = ulong(mi) * p.n_q;\n"
        "    for (uint qi = tid; qi < p.n_q; qi += 128u) {\n"
        "        float q = q_in[qi];\n"
        "        float acc = 0.0f;\n"
        "        for (uint k = 0u; k < npd; k++) {\n"
        "            float rk = rn[k];\n"
        "            if (p.shape == 0u) {\n"
        "                float f1 = saxs_f1_g(q * rk);\n"
        "                acc += vr2[k] * f1 * f1;\n"
        "            } else if (p.shape == 1u) {\n"
        "                float amp = ac[k] * saxs_f1_g(q * rk) + as_[k] * saxs_f1_g(q * (rk + r2));\n"
        "                acc += wn[k] * amp * amp;\n"
        "            } else if (p.shape == 2u) {\n"
        "                float pq = 0.0f, qR = q * rk, qLh = 0.5f * q * r2;\n"
        "                for (uint g = 0u; g < 16u; g++) {\n"
        "                    float u = k_gl16_x[g];\n"
        "                    float a = saxs_2j1_g(qR * sqrt(1.0f - u * u)) * saxs_sinc_g(qLh * u);\n"
        "                    pq += k_gl16_w[g] * a * a;\n"
        "                }\n"
        "                acc += vr2[k] * pq;\n"
        "            } else {\n"
        "                float pq = 0.0f, ra2 = rk*rk, rb2 = r2*r2, rc2 = r3*r3;\n"
        "                for (uint iu = 0u; iu < 8u; iu++) {\n"
        "                    float u = k_gl8_x[iu], wu = k_gl8_w[iu], u2 = u*u, s2 = 1.0f - u2;\n"
        "                    for (uint ip = 0u; ip < 8u; ip++) {\n"
        "                        float ang = 0.5f * XR_PI * k_gl8_x[ip];\n"
        "                        float sp, cp; sp = sincos(ang, cp);\n"
        "                        float reff = sqrt((ra2*cp*cp + rb2*sp*sp) * s2 + rc2 * u2);\n"
        "                        float f1 = saxs_f1_g(q * reff);\n"
        "                        pq += wu * k_gl8_w[ip] * f1 * f1;\n"
        "                    }\n"
        "                }\n"
        "                acc += vr2[k] * pq;\n"
        "            }\n"
        "        }\n"
        "        float iq = pre * acc * saxs_py_g(q, eta, rhs) + ibg;\n"
        "        if (!isfinite(iq)) l_bad = 1u;\n"
        "        iq_out[out_b + qi] = iq;\n"
        "        l_tot += iq;\n"
        "        if (has_exp) {\n"
        "            float res = (iq - i_exp[qi]) / s_exp[qi];\n"
        "            l_chi2 += res * res;\n"
        "        }\n"
        "    }\n"
        "    if (l_bad != 0u) xr_mark(st, XR_ST_NONFINITE);\n"
        "    float stot = simd_sum(l_tot), schi = simd_sum(l_chi2);\n"
        "    threadgroup float gt[4], gc[4];\n"
        "    if (sg_l == 0u) { gt[sg_id] = stot; gc[sg_id] = schi; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float chi2_red = has_exp ? ((gc[0]+gc[1]+gc[2]+gc[3]) / float(p.n_q)) : 0.0f;\n"
        "        if (!isfinite(chi2_red) || !isfinite(sc_sh[1]) || !isfinite(sc_sh[2])) xr_mark(st, XR_ST_NONFINITE);\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            ulong ob = ulong(mi) * 4ul;\n"
        "            met_out[ob] = sc_sh[1]; met_out[ob+1] = sc_sh[0];\n"
        "            met_out[ob+2] = sc_sh[2]; met_out[ob+3] = chi2_red;\n"
        "        }\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            xr_atomic_add_f(&st->total_u, gt[0]+gt[1]+gt[2]+gt[3]);\n"
        "            xr_atomic_add_f(&st->aux_u, chi2_red);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Metal Pipeline Cache, Shared-Event Scratch Pool & Context
// ---------------------------------------------------------------------------

typedef enum xr_kp_id {
    KP_INIT_STAT = 0,
    KP_ZERO_F32,
    KP_REDUCE_STATS,
    KP_WRITE_SUMMARY,
    KP_SFAC_VAL,
    KP_SFAC_EVAL,
    KP_DEBYE_PREP,
    KP_DEBYE_PAIRS,
    KP_DEBYE_REDUCE,
    KP_DEBYE_GR,
    KP_RIET_VAL,
    KP_RIET_SOLVE,
    KP_CDI_VAL,
    KP_CDI_INIT_FFTX,
    KP_CDI_FFT_Y,
    KP_CDI_Z_PROJ_IFFTZ,
    KP_CDI_IFFTX_UPD,
    KP_CDI_XY_INIT,
    KP_CDI_XY_UPD,
    KP_CDI_FIN_ERR,
    KP_BLOCH_VAL,
    KP_BLOCH_SG32,
    KP_BLOCH_TG49,
    KP_BLOCH_TG64,
    KP_SAXS_VAL,
    KP_SAXS_EVAL,
    KP_COUNT
} xr_kp_id;

static const char *const k_xr_knames[KP_COUNT] = {
    "k_init_stat",       "k_zero_f32",       "k_reduce_stats",
    "k_write_summary",   "k_sfac_val",       "k_sfac_eval",
    "k_debye_prep",      "k_debye_pairs",    "k_debye_reduce",
    "k_debye_gr",        "k_riet_val",       "k_riet_solve",
    "k_cdi_val",         "k_cdi_init_fftx",  "k_cdi_fft_y",
    "k_cdi_z_proj_ifftz","k_cdi_ifftx_upd",  "k_cdi_xy_init",
    "k_cdi_xy_upd",      "k_cdi_fin_err",
    "k_bloch_val",       "k_bloch_sg32",     "k_bloch_tg49",
    "k_bloch_tg64",      "k_saxs_val",       "k_saxs_eval",
};

// Twiddle LUT indices: log2(N) in [2..8] -> slots 0..6 (N = 4, 8, 16, 32, 64, 128, 256)
#define XR_TW_SLOTS 7u

@interface BmXrayCache : NSObject {
  @public
    id<MTLDevice> dev;
    id<MTLComputePipelineState> pso[KP_COUNT];
    id<MTLBuffer> dummy_buf;
    id<MTLBuffer> tw_buf[XR_TW_SLOTS];
}
@end

@implementation BmXrayCache
@end

static pthread_mutex_t g_xr_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<BmXrayCache *> *g_xr_caches = nil;

static BmXrayCache *xray_get_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_xr_cache_lock);
    if (g_xr_caches == nil) g_xr_caches = [NSMutableArray new];
    for (BmXrayCache *c in g_xr_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_xr_cache_lock);
            return c;
        }
    }
    @autoreleasepool {
        NSString *src = [NSString stringWithFormat:@"%@\n%@",
                                                   xray_msl_part1(),
                                                   xray_msl_part2()];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            set_msg(msg, msg_sz,
                    err ? err.localizedDescription.UTF8String
                        : "Metal failed to compile xray shader library");
            pthread_mutex_unlock(&g_xr_cache_lock);
            return nil;
        }
        BmXrayCache *c = [BmXrayCache new];
        c->dev = dev;
        c->dummy_buf = [dev newBufferWithLength:64u
                                        options:MTLResourceStorageModeShared];
        if (c->dummy_buf == nil) {
            set_msg(msg, msg_sz, "Metal refused dummy buffer");
            pthread_mutex_unlock(&g_xr_cache_lock);
            return nil;
        }
        memset(c->dummy_buf.contents, 0, 64u);
        for (uint32_t s = 0u; s < XR_TW_SLOTS; s++) {
            uint32_t n = 1u << (s + 2u);
            id<MTLBuffer> tb = [dev newBufferWithLength:(NSUInteger)(n * 8u)
                                                options:MTLResourceStorageModeShared];
            if (tb == nil) {
                set_msg(msg, msg_sz, "Metal refused FFT twiddle buffer");
                pthread_mutex_unlock(&g_xr_cache_lock);
                return nil;
            }
            float *p = (float *)tb.contents;
            for (uint32_t k = 0u; k < n; k++) {
                double a = XR_TWO_PI * (double)k / (double)n;
                p[2u * k] = (float)cos(a);
                p[2u * k + 1u] = (float)sin(a);
            }
            c->tw_buf[s] = tb;
        }
        for (uint32_t i = 0u; i < KP_COUNT; i++) {
            NSString *kn = [NSString stringWithUTF8String:k_xr_knames[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:kn];
            if (fn == nil) {
                char buf[128];
                snprintf(buf, sizeof buf, "missing Metal kernel %s", k_xr_knames[i]);
                set_msg(msg, msg_sz, buf);
                pthread_mutex_unlock(&g_xr_cache_lock);
                return nil;
            }
            NSError *perr = nil;
            id<MTLComputePipelineState> pso =
                [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (pso == nil) {
                set_msg(msg, msg_sz,
                        perr ? perr.localizedDescription.UTF8String
                             : "Metal PSO creation failed");
                pthread_mutex_unlock(&g_xr_cache_lock);
                return nil;
            }
            c->pso[i] = pso;
        }
        [g_xr_caches addObject:c];
        pthread_mutex_unlock(&g_xr_cache_lock);
        return c;
    }
}

enum { PV_0 = 0, PV_1, PV_2, PV_3, PV_4, PV_5, PV_COUNT };
enum { SH_STAT = 0, SH_COUNT };

@interface BmXrayScratch : NSObject {
  @public
    id<MTLBuffer> _pv[PV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
- (BOOL)ensurePrivSlot:(int)slot device:(id<MTLDevice>)dev bytes:(size_t)bytes;
- (BOOL)ensureSharedSlot:(int)slot device:(id<MTLDevice>)dev bytes:(size_t)bytes;
@end

@implementation BmXrayScratch
- (BOOL)ensurePrivSlot:(int)slot device:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    if (bytes < 64u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX || bytes > XR_SCRATCH_MAX_TOTAL) return NO;
    if (_pv[slot] != nil && _pv[slot].length >= bytes) return YES;
    id<MTLBuffer> nb = [dev newBufferWithLength:(NSUInteger)bytes
                                        options:MTLResourceStorageModePrivate];
    if (nb == nil) return NO;
    _pv[slot] = nb;
    return YES;
}
- (BOOL)ensureSharedSlot:(int)slot device:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    if (bytes < 64u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    if (_sh[slot] != nil && _sh[slot].length >= bytes) return YES;
    id<MTLBuffer> nb = [dev newBufferWithLength:(NSUInteger)bytes
                                        options:MTLResourceStorageModeShared];
    if (nb == nil) return NO;
    _sh[slot] = nb;
    return YES;
}
@end

@interface BmXrayPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmXrayScratch *> *_free;
}
- (BmXrayScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmXrayScratch *)sc;
@end

@implementation BmXrayPool
- (instancetype)init
{
    self = [super init];
    if (self) {
        pthread_mutex_init(&_lock, NULL);
        _free = [NSMutableArray new];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmXrayScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmXrayScratch *picked = nil;
    for (NSUInteger i = 0; i < _free.count; i++) {
        BmXrayScratch *c = _free[i];
        if (c.doneEvent.signaledValue >= c.doneSig) {
            picked = c;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;
    BmXrayScratch *sc = [BmXrayScratch new];
    sc.doneEvent = [dev newSharedEvent];
    sc.doneSig = 0ull;
    if (sc.doneEvent == nil ||
        ![sc ensureSharedSlot:SH_STAT device:dev bytes:sizeof(XrStatHost)]) {
        return nil;
    }
    return sc;
}
- (void)recycle:(BmXrayScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < XR_POOL_KEEP) [_free addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

typedef struct xr_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
} xr_hetero_track;

struct bm_gpu_xray {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    bm_xray_mode mode;
    BmXrayCache *cache;
    BmXrayPool *pool;
    pthread_mutex_t cal_lock;
    float split_override;
    xr_hetero_track tracks[XR_HETERO_OPS][XR_HETERO_SLOTS];
    uint32_t next_evict[XR_HETERO_OPS];
};

static pthread_mutex_t g_xr_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built on the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// Two contexts on one device share the cache through the device-keyed lookup.
// Once it exists the read is one acquire load, so a running encode never takes
// the lock; the lock is only held to do the build itself.
static BmXrayCache *xr_cache_msg(bm_gpu_xray *ctx, char *msg, size_t msg_sz)
{
    if (ctx == nil) return nil;
    void *raw = __atomic_load_n((void **)(void *)&ctx->cache, __ATOMIC_ACQUIRE);
    BmXrayCache *have = (__bridge BmXrayCache *)raw;
    if (have != nil) return have;
    pthread_mutex_lock(&g_xr_build_lock);
    if (ctx->cache == nil) {
        BmXrayCache *built = xray_get_cache(ctx->dev, msg, msg_sz);
        if (built != nil) {
            __atomic_store_n((void **)(void *)&ctx->cache, (__bridge void *)built,
                             __ATOMIC_RELEASE);
        }
    }
    BmXrayCache *c = (__bridge BmXrayCache *)__atomic_load_n((void **)(void *)&ctx->cache,
                                                            __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_xr_build_lock);
    return c;
}

static BmXrayCache *xr_cache(bm_gpu_xray *ctx)
{
    return xr_cache_msg(ctx, NULL, 0u);
}

static uint64_t xr_shape_key(uint32_t op, uint64_t a, uint64_t b, uint64_t c,
                             uint64_t d)
{
    uint64_t h = (uint64_t)op * 0x9E3779B97F4A7C15ull;
    h ^= a + 0x517CC1B727220A95ull + (h << 6) + (h >> 2);
    h ^= b + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h ^= c + 0x2545F4914F6CDD1Dull + (h << 6) + (h >> 2);
    h ^= d + 0x94D049BB133111EBull + (h << 6) + (h >> 2);
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static xr_hetero_track *hetero_find_locked(bm_gpu_xray *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < XR_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % XR_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    xr_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

// DVFS-aware HETERO calibration:
//   call 0: warms both sides (frac >= 0.50)
//   call 1: holds >= 0.65 GPU share to ramp Apple G16 DVFS + measure warm CPU
//   call 2: probes warm GPU-alone when tr->frac >= 0.50 (or no gpu_alone yet)
//   call 3: runs calibrated split
//   call 4: probes CPU-alone ONLY if cpu_rate >= 2.0*gpu_rate && frac <= 0.35
static double hetero_choose_frac(bm_gpu_xray *ctx, uint32_t op, uint64_t key,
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
    xr_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls == 0u) {
        *is_probe_out = 1;
        f = init_frac >= 0.50 ? init_frac : 0.50;
    } else if (tr->calls == 1u) {
        *is_probe_out = 1;
        f = init_frac >= 0.65 ? init_frac : 0.65;
    } else if (tr->calls == 2u && (f >= 0.50 || tr->gpu_alone_ns <= 0.0)) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 3u && f > 0.0 && f < 1.0) {
        *is_probe_out = 1;
    } else if (tr->calls == 4u && tr->gpu_alone_ns > 0.0 &&
               tr->gpu_alone_ns < 2000000.0 &&
               tr->cpu_rate >= 2.0 * tr->gpu_rate && f <= 0.35) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        if (f <= 0.0) f = XR_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if ((tr->calls & (XR_HETERO_WINDOW - 1u)) == XR_HETERO_ALONE_TICK &&
               f >= 0.65 && f < 1.0) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_xray *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac,
                          int gpu_shadowed)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    xr_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (XR_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
    if (tr->calls == 1u) {
        // Call 0 warmed both sides; do not lock rates on cold clocks.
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
            if (tr->gpu_rate <= 0.0 || tr->calls <= XR_HETERO_CAL_CALLS ||
                r > tr->gpu_rate * XR_HETERO_SNAP_RATIO ||
                tr->gpu_rate > r * XR_HETERO_SNAP_RATIO) {
                tr->gpu_rate = r;
            } else {
                tr->gpu_rate = (1.0 - XR_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               XR_HETERO_RATE_ALPHA * r;
            }
            if (tr->cpu_rate > 0.0) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < XR_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > XR_HETERO_MAX_FRAC) nf = 1.0;
                if (tr->split_wall_ns > 0.0 &&
                    tr->gpu_alone_ns < tr->split_wall_ns * (1.0 - XR_HETERO_HYSTERESIS) &&
                    nf >= 0.72) {
                    tr->frac = 1.0;
                } else if (tr->calls <= XR_HETERO_CAL_CALLS ||
                           fabs(nf - tr->frac) >= XR_HETERO_HYSTERESIS) {
                    tr->frac = nf;
                }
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
            tr->cpu_rate = (tr->calls <= XR_HETERO_CAL_CALLS || tr->cpu_rate <= 0.0)
                               ? r
                               : (1.0 - XR_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     XR_HETERO_RATE_ALPHA * r;
            if (tr->gpu_alone_ns > 0.0 &&
                tr->cpu_alone_ns < tr->gpu_alone_ns * 0.90 &&
                tr->cpu_rate >= 2.0 * tr->gpu_rate) {
                tr->frac = 0.0;
            } else if (tr->gpu_rate > 0.0) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < XR_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > XR_HETERO_MAX_FRAC) nf = 1.0;
                tr->frac = nf;
            }
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (g_items > 0u && c_items > 0u && g_ns > 0.0 && c_ns > 0.0) {
        if (tr->split_wall_ns <= 0.0 || wall_ns < tr->split_wall_ns * 0.9) {
            tr->split_wall_ns = wall_ns;
        } else {
            tr->split_wall_ns = 0.5 * tr->split_wall_ns + 0.5 * wall_ns;
        }
        double gr = (double)g_items / g_ns;
        double cr = (double)c_items / c_ns;
        int gpu_dvfs_up = 0;
        if (!gpu_shadowed) {
            if (tr->gpu_rate > 0.0 && gr > tr->gpu_rate * XR_HETERO_SNAP_RATIO) {
                gpu_dvfs_up = 1;
                tr->gpu_alone_ns = 0.0;
            }
            if (tr->gpu_rate <= 0.0 || tr->calls <= XR_HETERO_CAL_CALLS ||
                gr > tr->gpu_rate * XR_HETERO_SNAP_RATIO ||
                tr->gpu_rate > gr * XR_HETERO_SNAP_RATIO) {
                tr->gpu_rate = gr;
            } else {
                tr->gpu_rate = (1.0 - XR_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               XR_HETERO_RATE_ALPHA * gr;
            }
        }
        if (tr->cpu_rate <= 0.0 || tr->calls <= XR_HETERO_CAL_CALLS ||
            cr > tr->cpu_rate * XR_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * XR_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - XR_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           XR_HETERO_RATE_ALPHA * cr;
        }
        if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
            double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
            if (!gpu_dvfs_up && tr->gpu_alone_ns > 0.0 &&
                tr->gpu_alone_ns < wall_ns * (1.0 - XR_HETERO_HYSTERESIS) &&
                nf >= 0.72) {
                tr->frac = 1.0;
            } else if (tr->cpu_alone_ns > 0.0 &&
                       tr->cpu_alone_ns < wall_ns * (1.0 - XR_HETERO_HYSTERESIS) &&
                       tr->cpu_rate >= 2.0 * tr->gpu_rate && nf <= 0.35) {
                tr->frac = 0.0;
            } else {
                if (nf > XR_HETERO_MAX_FRAC) {
                    nf = 1.0;
                } else if (nf < XR_HETERO_MIN_FRAC) {
                    nf = (tr->cpu_rate >= 2.0 * tr->gpu_rate) ? 0.0
                                                              : XR_HETERO_MIN_FRAC;
                }
                if (tr->calls <= XR_HETERO_CAL_CALLS || gpu_dvfs_up ||
                    fabs(nf - tr->frac) >= XR_HETERO_HYSTERESIS) {
                    tr->frac = nf;
                }
            }
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static bm_status wait_cb_spin(id<MTLCommandBuffer> cb, BmXrayScratch *sc,
                              uint64_t sig, double *gpu_ns_out)
{
    uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > XR_GPU_SPIN_LIMIT_NS) {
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

bm_status bm_gpu_xray_create(void *device, void *queue, bm_xray_mode mode,
                             bm_gpu_xray **out, char *message,
                             size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid xray context arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = device != NULL ? (__bridge id<MTLDevice>)device
                                           : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q = queue != NULL
                                    ? (__bridge id<MTLCommandQueue>)queue
                                    : [dev newCommandQueue];
        if (q == nil || q.device != dev) {
            set_msg(message, message_size, "Metal command queue mismatch");
            return queue != NULL ? BM_ERR_ARG : BM_ERR_METAL;
        }
        bm_gpu_xray *ctx = (bm_gpu_xray *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) return BM_ERR_MEMORY;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->mode = mode;
        ctx->pool = [BmXrayPool new];
        pthread_mutex_init(&ctx->cal_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_XRAY_CPU && mode != BM_XRAY_AUTO &&
        xr_cache_msg(ctx, message, message_size) == nil) {
        bm_gpu_xray_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_xray_free(bm_gpu_xray *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    // The cache is owned by the device-keyed table, not by this context,
    // so clearing the field must not release it.
    __atomic_store_n((void **)(void *)&ctx->cache, NULL, __ATOMIC_RELEASE);
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_xray_set_split(bm_gpu_xray *ctx, float gpu_frac)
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
// Buffer Validators (Strict Device, Alignment, 32-bit Wrap, Full Overlap)
// ---------------------------------------------------------------------------

static void encode_init_stat(id<MTLComputeCommandEncoder> enc, BmXrayCache *c,
                             id<MTLBuffer> stat_b)
{
    [enc setComputePipelineState:c->pso[KP_INIT_STAT]];
    [enc setBuffer:stat_b offset:0u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void encode_zero_f32(id<MTLComputeCommandEncoder> enc, BmXrayCache *c,
                            id<MTLBuffer> buf, uint32_t count)
{
    [enc setComputePipelineState:c->pso[KP_ZERO_F32]];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(count, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void encode_reduce_stats_mode(id<MTLComputeCommandEncoder> enc,
                                     BmXrayCache *c, id<MTLBuffer> arr,
                                     size_t off, uint32_t count,
                                     uint32_t stride, uint32_t offset_el,
                                     uint32_t mode, id<MTLBuffer> stat_b)
{
    XrRedP rp = {count, stride, offset_el, mode};
    [enc setComputePipelineState:c->pso[KP_REDUCE_STATS]];
    [enc setBuffer:arr offset:off atIndex:0u];
    [enc setBuffer:stat_b offset:0u atIndex:1u];
    [enc setBytes:&rp length:sizeof rp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void encode_reduce_stats(id<MTLComputeCommandEncoder> enc,
                                BmXrayCache *c, id<MTLBuffer> arr, size_t off,
                                uint32_t count, uint32_t stride,
                                uint32_t offset_el, id<MTLBuffer> stat_b)
{
    encode_reduce_stats_mode(enc, c, arr, off, count, stride, offset_el, 0u,
                             stat_b);
}

static void encode_write_summary(id<MTLComputeCommandEncoder> enc,
                                 BmXrayCache *c, id<MTLBuffer> stat_b,
                                 bm_xray_buf summary, const XrSumP *sp)
{
    [enc setComputePipelineState:c->pso[KP_WRITE_SUMMARY]];
    [enc setBuffer:stat_b offset:0u atIndex:0u];
    [enc setBuffer:(__bridge id<MTLBuffer>)summary.buf offset:summary.off atIndex:1u];
    [enc setBytes:sp length:sizeof *sp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static bm_status validate_sfac_bufs(
    bm_gpu_xray *ctx, bm_xray_buf hkl, bm_xray_buf atoms, bm_xray_buf atypes,
    bm_xray_buf cm, bm_xray_buf aniso, bm_xray_buf fobs, bm_xray_buf fout,
    bm_xray_buf summary, const bm_xray_sfac_params *p, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_xray_sfac_params_check(p);
    if (st != BM_OK) return st;
    id<MTLDevice> dev = ctx->dev;
    id<MTLBuffer> bh = (__bridge id<MTLBuffer>)hkl.buf;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)atoms.buf;
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)atypes.buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)cm.buf;
    id<MTLBuffer> bn = (__bridge id<MTLBuffer>)aniso.buf;
    id<MTLBuffer> bo = (__bridge id<MTLBuffer>)fobs.buf;
    id<MTLBuffer> bf = (__bridge id<MTLBuffer>)fout.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    const size_t nh = (size_t)p->n_refl * 16u;
    const size_t na = (size_t)p->n_atoms * 32u;
    const size_t nt = (size_t)p->n_atoms * 4u;
    const size_t nc = (size_t)p->n_types * 48u;
    const size_t no = (size_t)p->n_refl * 4u;
    if (!check_range(dev, bh, hkl.off, nh) ||
        !check_range(dev, ba, atoms.off, na) ||
        !check_range(dev, bt, atypes.off, nt) ||
        !check_range(dev, bc, cm.off, nc) ||
        !check_range(dev, bf, fout.off, nh)) {
        return BM_ERR_ARG;
    }
    if (bn != nil && !check_range(dev, bn, aniso.off, na)) return BM_ERR_ARG;
    if (bo != nil && !check_range(dev, bo, fobs.off, no)) return BM_ERR_ARG;
    if (bs != nil && !check_range(dev, bs, summary.off, XR_SUM_BYTES)) return BM_ERR_ARG;

    const xr_mtl_range outs[2] = {
        {bf, fout.off, nh},
        {bs, summary.off, bs ? XR_SUM_BYTES : 0u},
    };
    const xr_mtl_range ins[6] = {
        {bh, hkl.off, nh},
        {ba, atoms.off, na},
        {bt, atypes.off, nt},
        {bc, cm.off, nc},
        {bn, aniso.off, bn ? na : 0u},
        {bo, fobs.off, bo ? no : 0u},
    };
    if (check_mtl_overlaps(outs, 2u, ins, 6u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bh) || is_private_buf(ba) ||
                        is_private_buf(bt) || is_private_buf(bc) ||
                        is_private_buf(bn) || is_private_buf(bo) ||
                        is_private_buf(bf) || is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_debye_bufs(
    bm_gpu_xray *ctx, bm_xray_buf atoms, bm_xray_buf atypes, bm_xray_buf cm,
    bm_xray_buf q_in, bm_xray_buf r_in, bm_xray_buf iq_out, bm_xray_buf sq_out,
    bm_xray_buf gr_out, bm_xray_buf summary, const bm_xray_debye_params *p,
    int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_xray_debye_params_check(p);
    if (st != BM_OK) return st;
    if (gr_out.buf != NULL && (r_in.buf == NULL || p->n_r == 0u)) return BM_ERR_ARG;
    if (gr_out.buf == NULL && r_in.buf != NULL && p->n_r == 0u) return BM_ERR_ARG;

    id<MTLDevice> dev = ctx->dev;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)atoms.buf;
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)atypes.buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)cm.buf;
    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_in.buf;
    id<MTLBuffer> br = (__bridge id<MTLBuffer>)r_in.buf;
    id<MTLBuffer> biq = (__bridge id<MTLBuffer>)iq_out.buf;
    id<MTLBuffer> bsq = (__bridge id<MTLBuffer>)sq_out.buf;
    id<MTLBuffer> bgr = (__bridge id<MTLBuffer>)gr_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    const size_t na = (size_t)p->n_atoms * 16u;
    const size_t nt = (size_t)p->n_atoms * 4u;
    const size_t nc = (size_t)p->n_types * 48u;
    const size_t nq = (size_t)p->n_q * 4u;
    const size_t nr = (size_t)p->n_r * 4u;
    if (!check_range(dev, ba, atoms.off, na) ||
        !check_range(dev, bt, atypes.off, nt) ||
        !check_range(dev, bc, cm.off, nc) ||
        !check_range(dev, bq, q_in.off, nq) ||
        !check_range(dev, biq, iq_out.off, nq)) {
        return BM_ERR_ARG;
    }
    if (br != nil && nr > 0u && !check_range(dev, br, r_in.off, nr)) return BM_ERR_ARG;
    if (bsq != nil && !check_range(dev, bsq, sq_out.off, nq)) return BM_ERR_ARG;
    if (bgr != nil && !check_range(dev, bgr, gr_out.off, nr)) return BM_ERR_ARG;
    if (bs != nil && !check_range(dev, bs, summary.off, XR_SUM_BYTES)) return BM_ERR_ARG;

    const xr_mtl_range outs[4] = {
        {biq, iq_out.off, nq},
        {bsq, sq_out.off, bsq ? nq : 0u},
        {bgr, gr_out.off, bgr ? nr : 0u},
        {bs, summary.off, bs ? XR_SUM_BYTES : 0u},
    };
    const xr_mtl_range ins[5] = {
        {ba, atoms.off, na},
        {bt, atypes.off, nt},
        {bc, cm.off, nc},
        {bq, q_in.off, nq},
        {br, r_in.off, (br && nr > 0u) ? nr : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ba) || is_private_buf(bt) ||
                        is_private_buf(bc) || is_private_buf(bq) ||
                        is_private_buf(br) || is_private_buf(biq) ||
                        is_private_buf(bsq) || is_private_buf(bgr) ||
                        is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_riet_bufs(
    bm_gpu_xray *ctx, bm_xray_buf tt, bm_xray_buf pks, bm_xray_buf pin,
    bm_xray_buf yobs, bm_xray_buf wt, bm_xray_buf ycalc, bm_xray_buf pout,
    bm_xray_buf mout, bm_xray_buf jout, bm_xray_buf summary,
    const bm_xray_rietveld_params *p, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_xray_rietveld_params_check(p);
    if (st != BM_OK) return st;
    if (p->max_iters > 0u && yobs.buf == NULL) return BM_ERR_ARG;
    if (wt.buf != NULL && yobs.buf == NULL) return BM_ERR_ARG;
    if (jout.buf != NULL) {
        uint64_t jb = (uint64_t)p->n_scans * p->n_pts * 64ull;
        if (jb > (uint64_t)UINT32_MAX || jb > XR_SCRATCH_MAX_TOTAL) return BM_ERR_RANGE;
    }

    id<MTLDevice> dev = ctx->dev;
    id<MTLBuffer> btt = (__bridge id<MTLBuffer>)tt.buf;
    id<MTLBuffer> bpk = (__bridge id<MTLBuffer>)pks.buf;
    id<MTLBuffer> bpi = (__bridge id<MTLBuffer>)pin.buf;
    id<MTLBuffer> byo = (__bridge id<MTLBuffer>)yobs.buf;
    id<MTLBuffer> bwt = (__bridge id<MTLBuffer>)wt.buf;
    id<MTLBuffer> byc = (__bridge id<MTLBuffer>)ycalc.buf;
    id<MTLBuffer> bpo = (__bridge id<MTLBuffer>)pout.buf;
    id<MTLBuffer> bmo = (__bridge id<MTLBuffer>)mout.buf;
    id<MTLBuffer> bjo = (__bridge id<MTLBuffer>)jout.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    const size_t ntt = (size_t)p->n_pts * 4u;
    const size_t npk = (size_t)p->n_peaks * 16u;
    const size_t npb = (size_t)p->n_scans * 64u;
    const size_t nyb = (size_t)p->n_scans * p->n_pts * 4u;
    const size_t nmo = (size_t)p->n_scans * 16u;
    const size_t njo = (size_t)p->n_scans * p->n_pts * 64u;
    if (!check_range(dev, btt, tt.off, ntt) ||
        !check_range(dev, bpk, pks.off, npk) ||
        !check_range(dev, bpi, pin.off, npb) ||
        !check_range(dev, byc, ycalc.off, nyb) ||
        !check_range(dev, bpo, pout.off, npb)) {
        return BM_ERR_ARG;
    }
    if (byo != nil && !check_range(dev, byo, yobs.off, nyb)) return BM_ERR_ARG;
    if (bwt != nil && !check_range(dev, bwt, wt.off, nyb)) return BM_ERR_ARG;
    if (bmo != nil && !check_range(dev, bmo, mout.off, nmo)) return BM_ERR_ARG;
    if (bjo != nil && !check_range(dev, bjo, jout.off, njo)) return BM_ERR_ARG;
    if (bs != nil && !check_range(dev, bs, summary.off, XR_SUM_BYTES)) return BM_ERR_ARG;

    const xr_mtl_range outs[5] = {
        {byc, ycalc.off, nyb},
        {bpo, pout.off, npb},
        {bmo, mout.off, bmo ? nmo : 0u},
        {bjo, jout.off, bjo ? njo : 0u},
        {bs, summary.off, bs ? XR_SUM_BYTES : 0u},
    };
    const xr_mtl_range ins[5] = {
        {btt, tt.off, ntt},
        {bpk, pks.off, npk},
        {bpi, pin.off, npb},
        {byo, yobs.off, byo ? nyb : 0u},
        {bwt, wt.off, bwt ? nyb : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(btt) || is_private_buf(bpk) ||
                        is_private_buf(bpi) || is_private_buf(byo) ||
                        is_private_buf(bwt) || is_private_buf(byc) ||
                        is_private_buf(bpo) || is_private_buf(bmo) ||
                        is_private_buf(bjo) || is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_cdi_bufs(
    bm_gpu_xray *ctx, bm_xray_buf amp, bm_xray_buf sup, bm_xray_buf rho_in,
    bm_xray_buf rho_out, bm_xray_buf errors_out, bm_xray_buf summary,
    const bm_xray_cdi3d_params *p, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_xray_cdi3d_params_check(p);
    if (st != BM_OK) return st;
    id<MTLDevice> dev = ctx->dev;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)amp.buf;
    id<MTLBuffer> bp = (__bridge id<MTLBuffer>)sup.buf;
    id<MTLBuffer> bri = (__bridge id<MTLBuffer>)rho_in.buf;
    id<MTLBuffer> bro = (__bridge id<MTLBuffer>)rho_out.buf;
    id<MTLBuffer> ber = (__bridge id<MTLBuffer>)errors_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    const size_t vol = (size_t)p->nx * p->ny * p->nz;
    const size_t n4 = vol * 4u, n8 = vol * 8u;
    const size_t ner = (size_t)p->n_iters * 8u;
    if (!check_range(dev, ba, amp.off, n4) ||
        !check_range(dev, bp, sup.off, n4) ||
        !check_range(dev, bri, rho_in.off, n8) ||
        !check_range(dev, bro, rho_out.off, n8)) {
        return BM_ERR_ARG;
    }
    if (ber != nil && !check_range(dev, ber, errors_out.off, ner)) return BM_ERR_ARG;
    if (bs != nil && !check_range(dev, bs, summary.off, XR_SUM_BYTES)) return BM_ERR_ARG;

    const xr_mtl_range outs[3] = {
        {bro, rho_out.off, n8},
        {ber, errors_out.off, ber ? ner : 0u},
        {bs, summary.off, bs ? XR_SUM_BYTES : 0u},
    };
    const xr_mtl_range ins[3] = {
        {ba, amp.off, n4},
        {bp, sup.off, n4},
        {bri, rho_in.off, n8},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ba) || is_private_buf(bp) ||
                        is_private_buf(bri) || is_private_buf(bro) ||
                        is_private_buf(ber) || is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_bloch_bufs(
    bm_gpu_xray *ctx, bm_xray_buf sg, bm_xray_buf umat, bm_xray_buf thick,
    bm_xray_buf psi, bm_xray_buf inten, bm_xray_buf gamma, bm_xray_buf summary,
    const bm_xray_bloch_params *p, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_xray_bloch_params_check(p);
    if (st != BM_OK) return st;
    id<MTLDevice> dev = ctx->dev;
    id<MTLBuffer> bsg = (__bridge id<MTLBuffer>)sg.buf;
    id<MTLBuffer> bu = (__bridge id<MTLBuffer>)umat.buf;
    id<MTLBuffer> bth = (__bridge id<MTLBuffer>)thick.buf;
    id<MTLBuffer> bps = (__bridge id<MTLBuffer>)psi.buf;
    id<MTLBuffer> bin = (__bridge id<MTLBuffer>)inten.buf;
    id<MTLBuffer> bga = (__bridge id<MTLBuffer>)gamma.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    const size_t nsg = (size_t)p->n_tilts * p->n_beams * 4u;
    const size_t nu = (size_t)p->n_beams * p->n_beams * 8u;
    const size_t nth = (size_t)p->n_thick * 4u;
    const size_t nps = (size_t)p->n_tilts * p->n_thick * p->n_beams * 8u;
    const size_t nin = (size_t)p->n_tilts * p->n_thick * p->n_beams * 4u;
    if (!check_range(dev, bsg, sg.off, nsg) ||
        !check_range(dev, bu, umat.off, nu) ||
        !check_range(dev, bth, thick.off, nth) ||
        !check_range(dev, bps, psi.off, nps)) {
        return BM_ERR_ARG;
    }
    if (bin != nil && !check_range(dev, bin, inten.off, nin)) return BM_ERR_ARG;
    if (bga != nil && !check_range(dev, bga, gamma.off, nsg)) return BM_ERR_ARG;
    if (bs != nil && !check_range(dev, bs, summary.off, XR_SUM_BYTES)) return BM_ERR_ARG;

    const xr_mtl_range outs[4] = {
        {bps, psi.off, nps},
        {bin, inten.off, bin ? nin : 0u},
        {bga, gamma.off, bga ? nsg : 0u},
        {bs, summary.off, bs ? XR_SUM_BYTES : 0u},
    };
    const xr_mtl_range ins[3] = {
        {bsg, sg.off, nsg},
        {bu, umat.off, nu},
        {bth, thick.off, nth},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bsg) || is_private_buf(bu) ||
                        is_private_buf(bth) || is_private_buf(bps) ||
                        is_private_buf(bin) || is_private_buf(bga) ||
                        is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status validate_saxs_bufs(
    bm_gpu_xray *ctx, bm_xray_buf q_in, bm_xray_buf models, bm_xray_buf i_exp,
    bm_xray_buf s_exp, bm_xray_buf iq_out, bm_xray_buf met_out,
    bm_xray_buf summary, const bm_xray_saxs_params *p, int *any_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_xray_saxs_params_check(p);
    if (st != BM_OK) return st;
    if ((i_exp.buf != NULL) != (s_exp.buf != NULL)) return BM_ERR_ARG;

    id<MTLDevice> dev = ctx->dev;
    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_in.buf;
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)models.buf;
    id<MTLBuffer> bie = (__bridge id<MTLBuffer>)i_exp.buf;
    id<MTLBuffer> bse = (__bridge id<MTLBuffer>)s_exp.buf;
    id<MTLBuffer> biq = (__bridge id<MTLBuffer>)iq_out.buf;
    id<MTLBuffer> bmo = (__bridge id<MTLBuffer>)met_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    const size_t nq = (size_t)p->n_q * 4u;
    const size_t nmd = (size_t)p->n_models * 48u;
    const size_t niq = (size_t)p->n_models * p->n_q * 4u;
    const size_t nmo = (size_t)p->n_models * 16u;
    if (!check_range(dev, bq, q_in.off, nq) ||
        !check_range(dev, bm, models.off, nmd) ||
        !check_range(dev, biq, iq_out.off, niq)) {
        return BM_ERR_ARG;
    }
    if (bie != nil && !check_range(dev, bie, i_exp.off, nq)) return BM_ERR_ARG;
    if (bse != nil && !check_range(dev, bse, s_exp.off, nq)) return BM_ERR_ARG;
    if (bmo != nil && !check_range(dev, bmo, met_out.off, nmo)) return BM_ERR_ARG;
    if (bs != nil && !check_range(dev, bs, summary.off, XR_SUM_BYTES)) return BM_ERR_ARG;

    const xr_mtl_range outs[3] = {
        {biq, iq_out.off, niq},
        {bmo, met_out.off, bmo ? nmo : 0u},
        {bs, summary.off, bs ? XR_SUM_BYTES : 0u},
    };
    const xr_mtl_range ins[4] = {
        {bq, q_in.off, nq},
        {bm, models.off, nmd},
        {bie, i_exp.off, bie ? nq : 0u},
        {bse, s_exp.off, bse ? nq : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bq) || is_private_buf(bm) ||
                        is_private_buf(bie) || is_private_buf(bse) ||
                        is_private_buf(biq) || is_private_buf(bmo) ||
                        is_private_buf(bs);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Range Encoders (Pre-Allocate Scratch Before Encoder)
// ---------------------------------------------------------------------------

static bm_status encode_sfac_range(
    bm_gpu_xray *ctx, id<MTLCommandBuffer> mcb, BmXrayScratch *sc,
    bm_xray_buf hkl, bm_xray_buf atoms, bm_xray_buf atypes, bm_xray_buf cm,
    bm_xray_buf aniso, bm_xray_buf fobs, bm_xray_buf fout, bm_xray_buf summary,
    const bm_xray_sfac_params *p, uint32_t r0, uint32_t r1, int want_stats,
    int host_init_stat)
{
    if (xr_cache(ctx) == nil) return BM_ERR_METAL;
    uint32_t nr = r1 - r0;
    XrSfacP sp;
    memset(&sp, 0, sizeof sp);
    sp.n_refl = p->n_refl;
    sp.n_atoms = p->n_atoms;
    sp.n_types = p->n_types;
    sp.r0 = r0;
    sp.r1 = r1;
    sp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (aniso.buf != NULL) sp.mask |= 1u;
    if (fobs.buf != NULL) sp.mask |= 2u;
    sp.g11 = p->g_star[0]; sp.g22 = p->g_star[1]; sp.g33 = p->g_star[2];
    sp.g12 = p->g_star[3]; sp.g13 = p->g_star[4]; sp.g23 = p->g_star[5];
    sp.f_scale = p->f_scale > 0.0f ? p->f_scale : 1.0f;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = xr_cache(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> bh = (__bridge id<MTLBuffer>)hkl.buf;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)atoms.buf;
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)atypes.buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)cm.buf;
    id<MTLBuffer> bn = aniso.buf ? (__bridge id<MTLBuffer>)aniso.buf : dummy;
    id<MTLBuffer> bo = fobs.buf ? (__bridge id<MTLBuffer>)fobs.buf : dummy;
    id<MTLBuffer> bf = (__bridge id<MTLBuffer>)fout.buf;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(XrStatHost));
    else encode_init_stat(enc, xr_cache(ctx), stat_b);

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_SFAC_VAL]];
    [enc setBuffer:bh offset:hkl.off atIndex:0u];
    [enc setBuffer:ba offset:atoms.off atIndex:1u];
    [enc setBuffer:bt offset:atypes.off atIndex:2u];
    [enc setBuffer:bc offset:cm.off atIndex:3u];
    [enc setBuffer:bn offset:aniso.buf ? aniso.off : 0u atIndex:4u];
    [enc setBuffer:bo offset:fobs.buf ? fobs.off : 0u atIndex:5u];
    [enc setBuffer:stat_b offset:0u atIndex:6u];
    [enc setBytes:&sp length:sizeof sp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_SFAC_EVAL]];
    [enc setBuffer:bh offset:hkl.off atIndex:0u];
    [enc setBuffer:ba offset:atoms.off atIndex:1u];
    [enc setBuffer:bt offset:atypes.off atIndex:2u];
    [enc setBuffer:bc offset:cm.off atIndex:3u];
    [enc setBuffer:bn offset:aniso.buf ? aniso.off : 0u atIndex:4u];
    [enc setBuffer:bo offset:fobs.buf ? fobs.off : 0u atIndex:5u];
    [enc setBuffer:bf offset:fout.off atIndex:6u];
    [enc setBuffer:stat_b offset:0u atIndex:7u];
    [enc setBytes:&sp length:sizeof sp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nr, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (want_stats) {
        encode_reduce_stats(enc, xr_cache(ctx), bf,
                            fout.off + (size_t)r0 * 16u, nr, 4u, 2u, stat_b);
    }
    if (summary.buf != NULL) {
        XrSumP sum_p = {nr, p->n_atoms, fobs.buf ? 1u : 0u, 0u, 1u, 1u, nr, 0u};
        encode_write_summary(enc, xr_cache(ctx), stat_b, summary, &sum_p);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_debye_range(
    bm_gpu_xray *ctx, id<MTLCommandBuffer> mcb, BmXrayScratch *sc,
    bm_xray_buf atoms, bm_xray_buf atypes, bm_xray_buf cm, bm_xray_buf q_in,
    bm_xray_buf r_in, bm_xray_buf iq_out, bm_xray_buf sq_out,
    bm_xray_buf gr_out, bm_xray_buf summary, const bm_xray_debye_params *p,
    uint32_t q0, uint32_t q1, int do_gr, int want_stats, int host_init_stat)
{
    if (xr_cache(ctx) == nil) return BM_ERR_METAL;
    const uint32_t lnq = q1 - q0;
    const uint32_t n = p->n_atoms;
    uint32_t n_blocks = 1u;
    if (n >= 64u) {
        n_blocks = div_up(n, 32u);
        if (n_blocks > 128u) n_blocks = 128u;
    }
    const size_t ft_bytes = (size_t)lnq * p->n_types * sizeof(float);
    const size_t q_bytes = (size_t)lnq * sizeof(float);
    const size_t part_bytes = (size_t)n_blocks * lnq * 2u * sizeof(float);
    const int need_sq = (sq_out.buf != NULL || do_gr);
    const size_t sq_tmp_bytes = (need_sq && sq_out.buf == NULL)
                                    ? (size_t)p->n_q * sizeof(float)
                                    : 64u;
    if (![sc ensurePrivSlot:PV_0 device:ctx->dev bytes:ft_bytes] ||
        ![sc ensurePrivSlot:PV_1 device:ctx->dev bytes:q_bytes] ||
        ![sc ensurePrivSlot:PV_2 device:ctx->dev bytes:q_bytes] ||
        ![sc ensurePrivSlot:PV_3 device:ctx->dev bytes:part_bytes] ||
        ![sc ensurePrivSlot:PV_4 device:ctx->dev bytes:64u] ||
        ![sc ensurePrivSlot:PV_5 device:ctx->dev bytes:sq_tmp_bytes]) {
        return BM_ERR_MEMORY;
    }

    XrDebyeP dp;
    memset(&dp, 0, sizeof dp);
    dp.n_atoms = n;
    dp.n_types = p->n_types;
    dp.n_q = p->n_q;
    dp.n_r = p->n_r;
    dp.q0 = q0;
    dp.q1 = q1;
    dp.n_blocks = n_blocks;
    if (need_sq) dp.mask |= 1u;
    if (do_gr) dp.mask |= 2u;
    if ((p->flags & BM_XRAY_DEBYE_FLAG_LORCH) != 0u) dp.mask |= 4u;
    if (want_stats) dp.mask |= 8u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = xr_cache(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)atoms.buf;
    id<MTLBuffer> bt = (__bridge id<MTLBuffer>)atypes.buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)cm.buf;
    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_in.buf;
    id<MTLBuffer> br = (do_gr && r_in.buf) ? (__bridge id<MTLBuffer>)r_in.buf : dummy;
    id<MTLBuffer> biq = (__bridge id<MTLBuffer>)iq_out.buf;
    id<MTLBuffer> bsq = sq_out.buf ? (__bridge id<MTLBuffer>)sq_out.buf
                                   : (need_sq ? sc->_pv[PV_5] : dummy);
    size_t sq_off = sq_out.buf ? sq_out.off : 0u;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(XrStatHost));
    else encode_init_stat(enc, xr_cache(ctx), stat_b);

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_DEBYE_PREP]];
    [enc setBuffer:ba offset:atoms.off atIndex:0u];
    [enc setBuffer:bt offset:atypes.off atIndex:1u];
    [enc setBuffer:bc offset:cm.off atIndex:2u];
    [enc setBuffer:bq offset:q_in.off atIndex:3u];
    [enc setBuffer:br offset:(do_gr && r_in.buf) ? r_in.off : 0u atIndex:4u];
    [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:5u];
    [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:6u];
    [enc setBuffer:sc->_pv[PV_2] offset:0u atIndex:7u];
    [enc setBuffer:sc->_pv[PV_4] offset:0u atIndex:8u];
    [enc setBuffer:stat_b offset:0u atIndex:9u];
    [enc setBytes:&dp length:sizeof dp atIndex:10u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_DEBYE_PAIRS]];
    [enc setBuffer:ba offset:atoms.off atIndex:0u];
    [enc setBuffer:bt offset:atypes.off atIndex:1u];
    [enc setBuffer:bq offset:q_in.off atIndex:2u];
    [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:3u];
    [enc setBuffer:sc->_pv[PV_4] offset:0u atIndex:4u];
    [enc setBuffer:sc->_pv[PV_3] offset:0u atIndex:5u];
    [enc setBuffer:stat_b offset:0u atIndex:6u];
    [enc setBytes:&dp length:sizeof dp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, div_up(lnq, 128u), 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_DEBYE_REDUCE]];
    [enc setBuffer:sc->_pv[PV_3] offset:0u atIndex:0u];
    [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:1u];
    [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:2u];
    [enc setBuffer:sc->_pv[PV_2] offset:0u atIndex:3u];
    [enc setBuffer:sc->_pv[PV_4] offset:0u atIndex:4u];
    [enc setBuffer:biq offset:iq_out.off atIndex:5u];
    [enc setBuffer:bsq offset:sq_off atIndex:6u];
    [enc setBuffer:stat_b offset:0u atIndex:7u];
    [enc setBytes:&dp length:sizeof dp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(lnq, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (do_gr && gr_out.buf != NULL) {
        [enc setComputePipelineState:xr_cache(ctx)->pso[KP_DEBYE_GR]];
        [enc setBuffer:bq offset:q_in.off atIndex:0u];
        [enc setBuffer:bsq offset:sq_off atIndex:1u];
        [enc setBuffer:br offset:r_in.off atIndex:2u];
        [enc setBuffer:(__bridge id<MTLBuffer>)gr_out.buf offset:gr_out.off atIndex:3u];
        [enc setBuffer:stat_b offset:0u atIndex:4u];
        [enc setBytes:&dp length:sizeof dp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(p->n_r, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (want_stats) {
        encode_reduce_stats(enc, xr_cache(ctx), biq, iq_out.off + (size_t)q0 * 4u,
                            lnq, 1u, 0u, stat_b);
    }
    if (summary.buf != NULL) {
        XrSumP sum_p = {lnq, n, 0u, 0u, 1u, 1u, lnq, 0u};
        encode_write_summary(enc, xr_cache(ctx), stat_b, summary, &sum_p);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_riet_range(
    bm_gpu_xray *ctx, id<MTLCommandBuffer> mcb, BmXrayScratch *sc,
    bm_xray_buf tt, bm_xray_buf pks, bm_xray_buf pin, bm_xray_buf yobs,
    bm_xray_buf wt, bm_xray_buf ycalc, bm_xray_buf pout, bm_xray_buf mout,
    bm_xray_buf jout, bm_xray_buf summary, const bm_xray_rietveld_params *p,
    uint32_t s0, uint32_t s1, int want_stats, int host_init_stat)
{
    if (xr_cache(ctx) == nil) return BM_ERR_METAL;
    if (![sc ensurePrivSlot:PV_0 device:ctx->dev bytes:64u]) return BM_ERR_MEMORY;
    const uint32_t ns = s1 - s0;
    XrRietP rp;
    memset(&rp, 0, sizeof rp);
    rp.n_scans = p->n_scans;
    rp.n_pts = p->n_pts;
    rp.n_peaks = p->n_peaks;
    rp.n_bg = p->n_bg;
    rp.max_iters = p->max_iters;
    rp.refine_mask = p->refine_mask;
    rp.s0 = s0;
    rp.s1 = s1;
    rp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (yobs.buf != NULL) rp.mask |= 1u;
    if (wt.buf != NULL) rp.mask |= 2u;
    if (mout.buf != NULL) rp.mask |= 4u;
    if (jout.buf != NULL) rp.mask |= 8u;
    if ((p->flags & BM_XRAY_RIETVELD_FLAG_FIXED_ITERS) != 0u) rp.mask |= 16u;
    rp.wavelength = p->wavelength;
    rp.damping = p->damping;
    rp.tol = p->tol;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = xr_cache(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> btt = (__bridge id<MTLBuffer>)tt.buf;
    id<MTLBuffer> bpk = (__bridge id<MTLBuffer>)pks.buf;
    id<MTLBuffer> bpi = (__bridge id<MTLBuffer>)pin.buf;
    id<MTLBuffer> byo = yobs.buf ? (__bridge id<MTLBuffer>)yobs.buf : dummy;
    id<MTLBuffer> bwt = wt.buf ? (__bridge id<MTLBuffer>)wt.buf : dummy;
    id<MTLBuffer> byc = (__bridge id<MTLBuffer>)ycalc.buf;
    id<MTLBuffer> bpo = (__bridge id<MTLBuffer>)pout.buf;
    id<MTLBuffer> bmo = mout.buf ? (__bridge id<MTLBuffer>)mout.buf : dummy;
    id<MTLBuffer> bjo = jout.buf ? (__bridge id<MTLBuffer>)jout.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(XrStatHost));
    else encode_init_stat(enc, xr_cache(ctx), stat_b);

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_RIET_VAL]];
    [enc setBuffer:btt offset:tt.off atIndex:0u];
    [enc setBuffer:bpk offset:pks.off atIndex:1u];
    [enc setBuffer:bpi offset:pin.off atIndex:2u];
    [enc setBuffer:byo offset:yobs.buf ? yobs.off : 0u atIndex:3u];
    [enc setBuffer:bwt offset:wt.buf ? wt.off : 0u atIndex:4u];
    [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:5u];
    [enc setBuffer:stat_b offset:0u atIndex:6u];
    [enc setBytes:&rp length:sizeof rp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_RIET_SOLVE]];
    [enc setBuffer:btt offset:tt.off atIndex:0u];
    [enc setBuffer:bpk offset:pks.off atIndex:1u];
    [enc setBuffer:bpi offset:pin.off atIndex:2u];
    [enc setBuffer:byo offset:yobs.buf ? yobs.off : 0u atIndex:3u];
    [enc setBuffer:bwt offset:wt.buf ? wt.off : 0u atIndex:4u];
    [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:5u];
    [enc setBuffer:byc offset:ycalc.off atIndex:6u];
    [enc setBuffer:bpo offset:pout.off atIndex:7u];
    [enc setBuffer:bmo offset:mout.buf ? mout.off : 0u atIndex:8u];
    [enc setBuffer:bjo offset:jout.buf ? jout.off : 0u atIndex:9u];
    [enc setBuffer:stat_b offset:0u atIndex:10u];
    [enc setBytes:&rp length:sizeof rp atIndex:11u];
    [enc dispatchThreadgroups:MTLSizeMake(ns, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (want_stats) {
        encode_reduce_stats(enc, xr_cache(ctx), byc,
                            ycalc.off + (size_t)s0 * p->n_pts * 4u,
                            ns * p->n_pts, 1u, 0u, stat_b);
    }
    if (summary.buf != NULL) {
        XrSumP sum_p = {ns, p->max_iters, 3u, 0u, ns * p->n_pts, ns, ns * p->n_pts, 0u};
        encode_write_summary(enc, xr_cache(ctx), stat_b, summary, &sum_p);
    }
    [enc endEncoding];
    return BM_OK;
}

static inline uint32_t log2_pow2_u32(uint32_t n)
{
    uint32_t l = 0u;
    while ((1u << l) < n) l++;
    return l;
}

static bm_status encode_cdi_core(
    bm_gpu_xray *ctx, id<MTLCommandBuffer> mcb, BmXrayScratch *sc,
    bm_xray_buf amp, bm_xray_buf sup, bm_xray_buf rho_in, bm_xray_buf rho_out,
    bm_xray_buf errors_out, bm_xray_buf summary, const bm_xray_cdi3d_params *p,
    int want_stats, int host_init_stat)
{
    if (xr_cache(ctx) == nil) return BM_ERR_METAL;
    const size_t vol = (size_t)p->nx * p->ny * p->nz;
    const size_t cvol_bytes = vol * 8u;
    const size_t err_bytes = (size_t)p->n_iters * 12u;
    if (![sc ensurePrivSlot:PV_0 device:ctx->dev bytes:cvol_bytes] ||
        ![sc ensurePrivSlot:PV_1 device:ctx->dev bytes:cvol_bytes] ||
        ![sc ensurePrivSlot:PV_2 device:ctx->dev bytes:64u] ||
        ![sc ensurePrivSlot:PV_3 device:ctx->dev bytes:err_bytes]) {
        return BM_ERR_MEMORY;
    }

    uint32_t sx = log2_pow2_u32(p->nx) - 2u;
    uint32_t sy = log2_pow2_u32(p->ny) - 2u;
    uint32_t sz = log2_pow2_u32(p->nz) - 2u;
    id<MTLBuffer> tw_x = xr_cache(ctx)->tw_buf[sx];
    id<MTLBuffer> tw_y = xr_cache(ctx)->tw_buf[sy];
    id<MTLBuffer> tw_z = xr_cache(ctx)->tw_buf[sz];

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = xr_cache(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)amp.buf;
    id<MTLBuffer> bp = (__bridge id<MTLBuffer>)sup.buf;
    id<MTLBuffer> bri = (__bridge id<MTLBuffer>)rho_in.buf;
    id<MTLBuffer> bro = (__bridge id<MTLBuffer>)rho_out.buf;
    id<MTLBuffer> ber = errors_out.buf ? (__bridge id<MTLBuffer>)errors_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(XrStatHost));
    else encode_init_stat(enc, xr_cache(ctx), stat_b);
    encode_zero_f32(enc, xr_cache(ctx), sc->_pv[PV_2], 1u);
    encode_zero_f32(enc, xr_cache(ctx), sc->_pv[PV_3], p->n_iters * 3u);

    XrCdiP cp;
    memset(&cp, 0, sizeof cp);
    cp.nx = p->nx; cp.ny = p->ny; cp.nz = p->nz;
    cp.n_iters = p->n_iters;
    cp.algo = (uint32_t)p->algo;
    cp.beta = p->beta;
    cp.inv_n = 1.0f / (float)vol;
    if ((p->flags & BM_XRAY_CDI_FLAG_REAL_POS) != 0u) cp.mask |= 1u;
    if (errors_out.buf != NULL || want_stats) cp.mask |= 2u;

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_VAL]];
    [enc setBuffer:ba offset:amp.off atIndex:0u];
    [enc setBuffer:bp offset:sup.off atIndex:1u];
    [enc setBuffer:bri offset:rho_in.off atIndex:2u];
    [enc setBuffer:sc->_pv[PV_2] offset:0u atIndex:3u];
    [enc setBuffer:stat_b offset:0u atIndex:4u];
    [enc setBytes:&cp length:sizeof cp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    const uint32_t xt_z_max = (p->nz <= 64u) ? 32u : ((p->nz <= 128u) ? 16u : 8u);
    const uint32_t xt_z = p->nx < xt_z_max ? p->nx : xt_z_max;
    const uint32_t s_str_z = (xt_z >= 16u) ? xt_z : (xt_z + 1u);
    const uint32_t nx_tiles_z = p->nx / xt_z;
    const NSUInteger tg_z_bytes = (NSUInteger)(p->nz * s_str_z * 8u);
    const NSUInteger tg_z_threads = (p->nz == 32u && p->nx >= 32u) ? 128u : 256u;

    if ((size_t)p->nx * p->ny <= 4096u) {
        // 2-Pass 2D-XY SRAM-Fused CDI: ONLY 2 kernel dispatches & 2 DRAM passes per iter!
        const NSUInteger tg_xy_bytes = (NSUInteger)((size_t)p->nx * p->ny * 8u);
        const NSUInteger tg_xy_threads = (p->nx == 32u && p->ny == 32u) ? 128u : 256u;
        [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_XY_INIT]];
        [enc setBuffer:bri offset:rho_in.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:1u];
        [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:2u];
        [enc setBuffer:tw_x offset:0u atIndex:3u];
        [enc setBuffer:tw_y offset:0u atIndex:4u];
        [enc setBuffer:stat_b offset:0u atIndex:5u];
        [enc setBytes:&cp length:sizeof cp atIndex:6u];
        [enc setThreadgroupMemoryLength:tg_xy_bytes atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(p->nz, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_xy_threads, 1u, 1u)];

        for (uint32_t it = 0u; it < p->n_iters; it++) {
            cp.iter_idx = it;
            // Pass 1: Fused Forward FFT-Z + Modulus Projection + E_F + Inverse FFT-Z
            [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_Z_PROJ_IFFTZ]];
            [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:0u];
            [enc setBuffer:ba offset:amp.off atIndex:1u];
            [enc setBuffer:tw_z offset:0u atIndex:2u];
            [enc setBuffer:sc->_pv[PV_3] offset:0u atIndex:3u];
            [enc setBuffer:stat_b offset:0u atIndex:4u];
            [enc setBytes:&cp length:sizeof cp atIndex:5u];
            [enc setThreadgroupMemoryLength:tg_z_bytes atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(nx_tiles_z, p->ny, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_z_threads, 1u, 1u)];

            // Pass 2: Fused Inverse FFT-Y + Inverse FFT-X + ER/HIO/RAAR + E_S + Next FFT-X + Next FFT-Y
            uint32_t save_mask = cp.mask;
            if (it + 1u < p->n_iters) cp.mask |= 4u;
            else cp.mask &= ~4u;
            [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_XY_UPD]];
            [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:1u];
            [enc setBuffer:bro offset:rho_out.off atIndex:2u];
            [enc setBuffer:bp offset:sup.off atIndex:3u];
            [enc setBuffer:tw_x offset:0u atIndex:4u];
            [enc setBuffer:tw_y offset:0u atIndex:5u];
            [enc setBuffer:sc->_pv[PV_3] offset:0u atIndex:6u];
            [enc setBuffer:stat_b offset:0u atIndex:7u];
            [enc setBytes:&cp length:sizeof cp atIndex:8u];
            [enc setThreadgroupMemoryLength:tg_xy_bytes atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(p->nz, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_xy_threads, 1u, 1u)];
            cp.mask = save_mask;
        }
    } else {
        // Large-slice 4-Pass Coalesced Register Radix-8 CDI (nx * ny > 4096)
        const uint32_t n_rows = p->ny * p->nz;
        const uint32_t rows_per_tg_x =
            (p->nx == 32u) ? 32u : ((p->nx == 64u) ? 16u : ((p->nx == 128u) ? 8u : 4u));
        const uint32_t n_x_tgs = div_up(n_rows, rows_per_tg_x);
        const uint32_t xt_y_max = (p->ny <= 64u) ? 32u : ((p->ny <= 128u) ? 16u : 8u);
        const uint32_t xt_y = p->nx < xt_y_max ? p->nx : xt_y_max;
        const uint32_t s_str_y = (xt_y >= 16u) ? xt_y : (xt_y + 1u);
        const uint32_t nx_tiles_y = p->nx / xt_y;
        const NSUInteger tg_x_bytes = (NSUInteger)((size_t)rows_per_tg_x * p->nx * 8u);
        const NSUInteger tg_y_bytes = (NSUInteger)(p->ny * s_str_y * 8u);
        const NSUInteger tg_y_threads = (p->ny == 32u && p->nx >= 32u) ? 128u : 256u;

        [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_INIT_FFTX]];
        [enc setBuffer:bri offset:rho_in.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:1u];
        [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:2u];
        [enc setBuffer:tw_x offset:0u atIndex:3u];
        [enc setBuffer:stat_b offset:0u atIndex:4u];
        [enc setBytes:&cp length:sizeof cp atIndex:5u];
        [enc setThreadgroupMemoryLength:tg_x_bytes atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(n_x_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        for (uint32_t it = 0u; it < p->n_iters; it++) {
            cp.iter_idx = it;
            cp.inv = 0u;
            [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_FFT_Y]];
            [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:0u];
            [enc setBuffer:tw_y offset:0u atIndex:1u];
            [enc setBuffer:stat_b offset:0u atIndex:2u];
            [enc setBytes:&cp length:sizeof cp atIndex:3u];
            [enc setThreadgroupMemoryLength:tg_y_bytes atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(nx_tiles_y, p->nz, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_y_threads, 1u, 1u)];

            [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_Z_PROJ_IFFTZ]];
            [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:0u];
            [enc setBuffer:ba offset:amp.off atIndex:1u];
            [enc setBuffer:tw_z offset:0u atIndex:2u];
            [enc setBuffer:sc->_pv[PV_3] offset:0u atIndex:3u];
            [enc setBuffer:stat_b offset:0u atIndex:4u];
            [enc setBytes:&cp length:sizeof cp atIndex:5u];
            [enc setThreadgroupMemoryLength:tg_z_bytes atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(nx_tiles_z, p->ny, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_z_threads, 1u, 1u)];

            cp.inv = 1u;
            [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_FFT_Y]];
            [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:0u];
            [enc setBuffer:tw_y offset:0u atIndex:1u];
            [enc setBuffer:stat_b offset:0u atIndex:2u];
            [enc setBytes:&cp length:sizeof cp atIndex:3u];
            [enc setThreadgroupMemoryLength:tg_y_bytes atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(nx_tiles_y, p->nz, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_y_threads, 1u, 1u)];

            uint32_t save_mask = cp.mask;
            if (it + 1u < p->n_iters) cp.mask |= 4u;
            else cp.mask &= ~4u;
            [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_IFFTX_UPD]];
            [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:1u];
            [enc setBuffer:bro offset:rho_out.off atIndex:2u];
            [enc setBuffer:bp offset:sup.off atIndex:3u];
            [enc setBuffer:tw_x offset:0u atIndex:4u];
            [enc setBuffer:sc->_pv[PV_3] offset:0u atIndex:5u];
            [enc setBuffer:stat_b offset:0u atIndex:6u];
            [enc setBytes:&cp length:sizeof cp atIndex:7u];
            [enc setThreadgroupMemoryLength:tg_x_bytes atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(n_x_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            cp.mask = save_mask;
        }
    }

    if (errors_out.buf != NULL || want_stats) {
        XrCdiP ep = cp;
        ep.mask = errors_out.buf != NULL ? 2u : 0u;
        [enc setComputePipelineState:xr_cache(ctx)->pso[KP_CDI_FIN_ERR]];
        [enc setBuffer:sc->_pv[PV_3] offset:0u atIndex:0u];
        [enc setBuffer:sc->_pv[PV_2] offset:0u atIndex:1u];
        [enc setBuffer:ber offset:errors_out.buf ? errors_out.off : 0u atIndex:2u];
        [enc setBuffer:stat_b offset:0u atIndex:3u];
        [enc setBytes:&ep length:sizeof ep atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(p->n_iters, 64u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (want_stats) {
        encode_reduce_stats_mode(enc, xr_cache(ctx), bro, rho_out.off,
                                 (uint32_t)vol, 2u, 0u, 1u, stat_b);
    }
    if (summary.buf != NULL) {
        XrSumP sum_p = {(uint32_t)vol, p->n_iters, 0u, 0u, 1u, 1u, (uint32_t)vol, 0u};
        encode_write_summary(enc, xr_cache(ctx), stat_b, summary, &sum_p);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_bloch_range(
    bm_gpu_xray *ctx, id<MTLCommandBuffer> mcb, BmXrayScratch *sc,
    bm_xray_buf sg, bm_xray_buf umat, bm_xray_buf thick, bm_xray_buf psi,
    bm_xray_buf inten, bm_xray_buf gamma, bm_xray_buf summary,
    const bm_xray_bloch_params *p, uint32_t b0, uint32_t b1, int want_stats,
    int host_init_stat)
{
    if (xr_cache(ctx) == nil) return BM_ERR_METAL;
    const uint32_t nb = b1 - b0;
    const uint32_t m = p->n_beams;
    const size_t u_bytes = (size_t)m * m * 8u;
    const size_t a_bytes = (m >= 50u) ? ((size_t)nb * m * m * 8u) : 64u;
    if (![sc ensurePrivSlot:PV_0 device:ctx->dev bytes:u_bytes] ||
        ![sc ensurePrivSlot:PV_1 device:ctx->dev bytes:a_bytes]) {
        return BM_ERR_MEMORY;
    }

    XrBlochP bp;
    memset(&bp, 0, sizeof bp);
    bp.n_tilts = p->n_tilts;
    bp.n_beams = m;
    bp.n_thick = p->n_thick;
    bp.inc_beam = p->incident_beam;
    bp.b0 = b0;
    bp.b1 = b1;
    bp.want_stats = (uint32_t)(want_stats ? 1u : 0u);
    if (inten.buf != NULL) bp.mask |= 1u;
    if (gamma.buf != NULL) bp.mask |= 2u;
    bp.two_k = 2.0f * p->k_mag;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = xr_cache(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> bsg = (__bridge id<MTLBuffer>)sg.buf;
    id<MTLBuffer> bu = (__bridge id<MTLBuffer>)umat.buf;
    id<MTLBuffer> bth = (__bridge id<MTLBuffer>)thick.buf;
    id<MTLBuffer> bps = (__bridge id<MTLBuffer>)psi.buf;
    id<MTLBuffer> bin = inten.buf ? (__bridge id<MTLBuffer>)inten.buf : dummy;
    id<MTLBuffer> bga = gamma.buf ? (__bridge id<MTLBuffer>)gamma.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(XrStatHost));
    else encode_init_stat(enc, xr_cache(ctx), stat_b);

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_BLOCH_VAL]];
    [enc setBuffer:bsg offset:sg.off atIndex:0u];
    [enc setBuffer:bu offset:umat.off atIndex:1u];
    [enc setBuffer:bth offset:thick.off atIndex:2u];
    [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:3u];
    [enc setBuffer:stat_b offset:0u atIndex:4u];
    [enc setBytes:&bp length:sizeof bp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (m <= 32u) {
        [enc setComputePipelineState:xr_cache(ctx)->pso[KP_BLOCH_SG32]];
        [enc setBuffer:bsg offset:sg.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:1u];
        [enc setBuffer:bth offset:thick.off atIndex:2u];
        [enc setBuffer:bps offset:psi.off atIndex:3u];
        [enc setBuffer:bin offset:inten.buf ? inten.off : 0u atIndex:4u];
        [enc setBuffer:bga offset:gamma.buf ? gamma.off : 0u atIndex:5u];
        [enc setBuffer:stat_b offset:0u atIndex:6u];
        [enc setBytes:&bp length:sizeof bp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nb, 2u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else if (m <= 49u) {
        [enc setComputePipelineState:xr_cache(ctx)->pso[KP_BLOCH_TG49]];
        [enc setBuffer:bsg offset:sg.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:1u];
        [enc setBuffer:bth offset:thick.off atIndex:2u];
        [enc setBuffer:bps offset:psi.off atIndex:3u];
        [enc setBuffer:bin offset:inten.buf ? inten.off : 0u atIndex:4u];
        [enc setBuffer:bga offset:gamma.buf ? gamma.off : 0u atIndex:5u];
        [enc setBuffer:stat_b offset:0u atIndex:6u];
        [enc setBytes:&bp length:sizeof bp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:xr_cache(ctx)->pso[KP_BLOCH_TG64]];
        [enc setBuffer:bsg offset:sg.off atIndex:0u];
        [enc setBuffer:sc->_pv[PV_0] offset:0u atIndex:1u];
        [enc setBuffer:bth offset:thick.off atIndex:2u];
        [enc setBuffer:sc->_pv[PV_1] offset:0u atIndex:3u];
        [enc setBuffer:bps offset:psi.off atIndex:4u];
        [enc setBuffer:bin offset:inten.buf ? inten.off : 0u atIndex:5u];
        [enc setBuffer:bga offset:gamma.buf ? gamma.off : 0u atIndex:6u];
        [enc setBuffer:stat_b offset:0u atIndex:7u];
        [enc setBytes:&bp length:sizeof bp atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (want_stats) {
        if (inten.buf != NULL) {
            encode_reduce_stats(enc, xr_cache(ctx), bin,
                                inten.off + (size_t)b0 * p->n_thick * m * 4u,
                                nb * p->n_thick * m, 1u, 0u, stat_b);
        } else {
            encode_reduce_stats_mode(enc, xr_cache(ctx), bps,
                                     psi.off + (size_t)b0 * p->n_thick * m * 8u,
                                     nb * p->n_thick * m, 2u, 0u, 2u, stat_b);
        }
    }
    if (summary.buf != NULL) {
        XrSumP sum_p = {nb, m, 2u, 0u, nb * p->n_thick, 1u, nb * p->n_thick * m, 0u};
        encode_write_summary(enc, xr_cache(ctx), stat_b, summary, &sum_p);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_saxs_range(
    bm_gpu_xray *ctx, id<MTLCommandBuffer> mcb, BmXrayScratch *sc,
    bm_xray_buf q_in, bm_xray_buf models, bm_xray_buf i_exp, bm_xray_buf s_exp,
    bm_xray_buf iq_out, bm_xray_buf met_out, bm_xray_buf summary,
    const bm_xray_saxs_params *p, uint32_t m0, uint32_t m1, int want_stats,
    int host_init_stat)
{
    if (xr_cache(ctx) == nil) return BM_ERR_METAL;
    const uint32_t nm = m1 - m0;
    XrSaxsP sp;
    memset(&sp, 0, sizeof sp);
    sp.n_models = p->n_models;
    sp.n_q = p->n_q;
    sp.shape = (uint32_t)p->shape;
    sp.pd_dist = (uint32_t)p->pd_dist;
    sp.pd_pts = p->pd_pts;
    sp.m0 = m0;
    sp.m1 = m1;
    if (i_exp.buf != NULL && s_exp.buf != NULL) sp.mask |= 1u;
    if (met_out.buf != NULL) sp.mask |= 2u;
    if (want_stats) sp.mask |= 4u;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = xr_cache(ctx)->dummy_buf;
    id<MTLBuffer> stat_b = sc->_sh[SH_STAT];
    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_in.buf;
    id<MTLBuffer> bmd = (__bridge id<MTLBuffer>)models.buf;
    id<MTLBuffer> bie = i_exp.buf ? (__bridge id<MTLBuffer>)i_exp.buf : dummy;
    id<MTLBuffer> bse = s_exp.buf ? (__bridge id<MTLBuffer>)s_exp.buf : dummy;
    id<MTLBuffer> biq = (__bridge id<MTLBuffer>)iq_out.buf;
    id<MTLBuffer> bmo = met_out.buf ? (__bridge id<MTLBuffer>)met_out.buf : dummy;

    if (host_init_stat) memset(stat_b.contents, 0, sizeof(XrStatHost));
    else encode_init_stat(enc, xr_cache(ctx), stat_b);

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_SAXS_VAL]];
    [enc setBuffer:bq offset:q_in.off atIndex:0u];
    [enc setBuffer:bmd offset:models.off atIndex:1u];
    [enc setBuffer:bie offset:i_exp.buf ? i_exp.off : 0u atIndex:2u];
    [enc setBuffer:bse offset:s_exp.buf ? s_exp.off : 0u atIndex:3u];
    [enc setBuffer:stat_b offset:0u atIndex:4u];
    [enc setBytes:&sp length:sizeof sp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:xr_cache(ctx)->pso[KP_SAXS_EVAL]];
    [enc setBuffer:bq offset:q_in.off atIndex:0u];
    [enc setBuffer:bmd offset:models.off atIndex:1u];
    [enc setBuffer:bie offset:i_exp.buf ? i_exp.off : 0u atIndex:2u];
    [enc setBuffer:bse offset:s_exp.buf ? s_exp.off : 0u atIndex:3u];
    [enc setBuffer:biq offset:iq_out.off atIndex:4u];
    [enc setBuffer:bmo offset:met_out.buf ? met_out.off : 0u atIndex:5u];
    [enc setBuffer:stat_b offset:0u atIndex:6u];
    [enc setBytes:&sp length:sizeof sp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(nm, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (want_stats) {
        encode_reduce_stats(enc, xr_cache(ctx), biq,
                            iq_out.off + (size_t)m0 * p->n_q * 4u,
                            nm * p->n_q, 1u, 0u, stat_b);
    }
    if (summary.buf != NULL) {
        XrSumP sum_p = {nm, p->n_q, 3u, 0u, nm * p->n_q, nm, nm * p->n_q, 0u};
        encode_write_summary(enc, xr_cache(ctx), stat_b, summary, &sum_p);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_xray_sfac_f32_encode(bm_gpu_xray *ctx, void *cb,
                                      bm_xray_buf hkl_in, bm_xray_buf atoms_in,
                                      bm_xray_buf atom_types_in,
                                      bm_xray_buf cm_in, bm_xray_buf aniso_in,
                                      bm_xray_buf f_obs_in, bm_xray_buf f_out,
                                      bm_xray_buf summary,
                                      const bm_xray_sfac_params *params)
{
    bm_status st = validate_sfac_bufs(ctx, hkl_in, atoms_in, atom_types_in,
                                      cm_in, aniso_in, f_obs_in, f_out, summary,
                                      params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_sfac_range(ctx, mcb, sc, hkl_in, atoms_in, atom_types_in,
                               cm_in, aniso_in, f_obs_in, f_out, summary,
                               params, 0u, params->n_refl,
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

bm_status bm_gpu_xray_debye_f32_encode(bm_gpu_xray *ctx, void *cb,
                                       bm_xray_buf atoms_in,
                                       bm_xray_buf atom_types_in,
                                       bm_xray_buf cm_in, bm_xray_buf q_in,
                                       bm_xray_buf r_in, bm_xray_buf iq_out,
                                       bm_xray_buf sq_out, bm_xray_buf gr_out,
                                       bm_xray_buf summary,
                                       const bm_xray_debye_params *params)
{
    bm_status st = validate_debye_bufs(ctx, atoms_in, atom_types_in, cm_in,
                                       q_in, r_in, iq_out, sq_out, gr_out,
                                       summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_debye_range(ctx, mcb, sc, atoms_in, atom_types_in, cm_in,
                                q_in, r_in, iq_out, sq_out, gr_out, summary,
                                params, 0u, params->n_q,
                                gr_out.buf != NULL ? 1 : 0,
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

bm_status bm_gpu_xray_rietveld_f32_encode(
    bm_gpu_xray *ctx, void *cb, bm_xray_buf two_theta_in, bm_xray_buf peaks_in,
    bm_xray_buf init_params_in, bm_xray_buf y_obs_in, bm_xray_buf weights_in,
    bm_xray_buf y_calc_out, bm_xray_buf params_out, bm_xray_buf metrics_out,
    bm_xray_buf jac_out, bm_xray_buf summary,
    const bm_xray_rietveld_params *params)
{
    bm_status st = validate_riet_bufs(ctx, two_theta_in, peaks_in,
                                      init_params_in, y_obs_in, weights_in,
                                      y_calc_out, params_out, metrics_out,
                                      jac_out, summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_riet_range(ctx, mcb, sc, two_theta_in, peaks_in,
                               init_params_in, y_obs_in, weights_in, y_calc_out,
                               params_out, metrics_out, jac_out, summary,
                               params, 0u, params->n_scans,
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

bm_status bm_gpu_xray_cdi3d_f32_encode(bm_gpu_xray *ctx, void *cb,
                                       bm_xray_buf amp_in,
                                       bm_xray_buf support_in,
                                       bm_xray_buf rho_in, bm_xray_buf rho_out,
                                       bm_xray_buf errors_out,
                                       bm_xray_buf summary,
                                       const bm_xray_cdi3d_params *params)
{
    bm_status st = validate_cdi_bufs(ctx, amp_in, support_in, rho_in, rho_out,
                                     errors_out, summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_cdi_core(ctx, mcb, sc, amp_in, support_in, rho_in, rho_out,
                             errors_out, summary, params,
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

bm_status bm_gpu_xray_bloch_f32_encode(bm_gpu_xray *ctx, void *cb,
                                       bm_xray_buf sg_in, bm_xray_buf u_mat_in,
                                       bm_xray_buf thick_in,
                                       bm_xray_buf psi_out,
                                       bm_xray_buf intensity_out,
                                       bm_xray_buf gamma_out,
                                       bm_xray_buf summary,
                                       const bm_xray_bloch_params *params)
{
    bm_status st = validate_bloch_bufs(ctx, sg_in, u_mat_in, thick_in, psi_out,
                                       intensity_out, gamma_out, summary,
                                       params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_bloch_range(ctx, mcb, sc, sg_in, u_mat_in, thick_in,
                                psi_out, intensity_out, gamma_out, summary,
                                params, 0u, params->n_tilts,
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

bm_status bm_gpu_xray_saxs_f32_encode(bm_gpu_xray *ctx, void *cb,
                                      bm_xray_buf q_in, bm_xray_buf models_in,
                                      bm_xray_buf i_exp_in,
                                      bm_xray_buf sigma_exp_in,
                                      bm_xray_buf iq_out,
                                      bm_xray_buf metrics_out,
                                      bm_xray_buf summary,
                                      const bm_xray_saxs_params *params)
{
    bm_status st = validate_saxs_bufs(ctx, q_in, models_in, i_exp_in,
                                      sigma_exp_in, iq_out, metrics_out,
                                      summary, params, NULL);
    if (st != BM_OK) return st;
    if (cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;
    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_saxs_range(ctx, mcb, sc, q_in, models_in, i_exp_in,
                               sigma_exp_in, iq_out, metrics_out, summary,
                               params, 0u, params->n_models,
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

static bm_status check_info_finite(const bm_xray_info *info)
{
    if (!isfinite(info->total_value) || !isfinite(info->aux_value) ||
        !isfinite(info->output_rms) || !isfinite(info->output_peak) ||
        !isfinite(info->gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_gpu_xray_sfac_f32(bm_gpu_xray *ctx, bm_xray_buf hkl_in,
                               bm_xray_buf atoms_in, bm_xray_buf atom_types_in,
                               bm_xray_buf cm_in, bm_xray_buf aniso_in,
                               bm_xray_buf f_obs_in, bm_xray_buf f_out,
                               const bm_xray_sfac_params *params,
                               bm_xray_info *info)
{
    const bm_xray_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_sfac_bufs(ctx, hkl_in, atoms_in, atom_types_in,
                                      cm_in, aniso_in, f_obs_in, f_out, nil_buf,
                                      params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_XRAY_CPU || ctx->mode == BM_XRAY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t nr = params->n_refl;
    bm_xray_mode eff = ctx->mode;
    if (eff == BM_XRAY_AUTO) {
        if (any_priv) eff = BM_XRAY_GPU;
        else if ((uint64_t)nr * params->n_atoms <= 16384ull) eff = BM_XRAY_CPU;
        else eff = BM_XRAY_HETERO;
    }
    if (eff == BM_XRAY_CPU) {
        return bm_cpu_xray_sfac_f32(
            shared_f32_ro(hkl_in), shared_f32_ro(atoms_in),
            shared_u32_ro(atom_types_in), shared_f32_ro(cm_in),
            shared_f32_ro(aniso_in), shared_f32_ro(f_obs_in),
            shared_f32_rw(f_out), params, info);
    }

    const double init_frac = 0.80;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = nr;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_XRAY_HETERO) {
        key = xr_shape_key(XOP_SFAC, nr, params->n_atoms, params->n_types,
                           (aniso_in.buf ? 1u : 0u) | (f_obs_in.buf ? 2u : 0u));
        frac = hetero_choose_frac(ctx, XOP_SFAC, key, init_frac, &is_probe,
                                  &has_ov);
        if (!has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = nr;
        } else {
            const xr_out_stride outs[1] = {{f_out, 16ull}};
            split = choose_hetero_split(nr, frac, outs, 1u,
                                        (!has_ov && is_probe == 0));
        }
    }

    if (split == 0u) {
        st = bm_cpu_xray_sfac_f32(
            shared_f32_ro(hkl_in), shared_f32_ro(atoms_in),
            shared_u32_ro(atom_types_in), shared_f32_ro(cm_in),
            shared_f32_ro(aniso_in), shared_f32_ro(f_obs_in),
            shared_f32_rw(f_out), params, info);
        if (st == BM_OK && eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, XOP_SFAC, key, 0u, nr, 0.0, w_ns, w_ns,
                          init_frac, 0);
        }
        return st;
    }

    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) || (eff == BM_XRAY_HETERO && !has_ov && is_probe != 0);
        st = encode_sfac_range(ctx, cb, sc, hkl_in, atoms_in, atom_types_in,
                               cm_in, aniso_in, f_obs_in, f_out, nil_buf,
                               params, 0u, split, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_rfn = 0.0, c_rfd = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        double c_ns = 0.0;
        int gpu_done_early = 0;
        if (split < nr) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_xray_cpu_sfac_range(
                shared_f32_ro(hkl_in), shared_f32_ro(atoms_in),
                shared_u32_ro(atom_types_in), shared_f32_ro(cm_in),
                shared_f32_ro(aniso_in), shared_f32_ro(f_obs_in),
                shared_f32_rw(f_out), params, split, nr,
                want_stats ? &c_tot : NULL, want_stats ? &c_rfn : NULL,
                want_stats ? &c_rfd : NULL, want_stats ? &c_sc : NULL,
                want_stats ? &c_ss : NULL, want_stats ? &c_pk : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
            gpu_done_early = (sc.doneEvent.signaledValue >= sig) ? 1 : 0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        XrStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            double g_meas = gpu_ns > 0.0 ? gpu_ns : w_ns;
            int shadowed = (split < nr && gpu_done_early && gpu_ns <= 0.0);
            hetero_record(ctx, XOP_SFAC, key, split, nr - split, g_meas, c_ns,
                          w_ns, init_frac, shadowed);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = nr - split;
            info->iters_used = params->n_atoms;
            info->total_value = (double)hs.total + c_tot;
            double rfn = (double)hs.aux + c_rfn;
            double rfd = (double)hs.aux2 + c_rfd;
            info->aux_value = (f_obs_in.buf != NULL && rfd > 0.0) ? (rfn / rfd) : 0.0;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, nr);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_xray_debye_f32(bm_gpu_xray *ctx, bm_xray_buf atoms_in,
                                bm_xray_buf atom_types_in, bm_xray_buf cm_in,
                                bm_xray_buf q_in, bm_xray_buf r_in,
                                bm_xray_buf iq_out, bm_xray_buf sq_out,
                                bm_xray_buf gr_out,
                                const bm_xray_debye_params *params,
                                bm_xray_info *info)
{
    const bm_xray_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_debye_bufs(ctx, atoms_in, atom_types_in, cm_in,
                                       q_in, r_in, iq_out, sq_out, gr_out,
                                       nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_XRAY_CPU || ctx->mode == BM_XRAY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t nq = params->n_q;
    bm_xray_mode eff = ctx->mode;
    if (eff == BM_XRAY_AUTO) {
        if (any_priv) eff = BM_XRAY_GPU;
        else if ((uint64_t)params->n_atoms * params->n_atoms * nq <= 262144ull) eff = BM_XRAY_CPU;
        else eff = BM_XRAY_HETERO;
    }
    if (eff == BM_XRAY_CPU) {
        return bm_cpu_xray_debye_f32(
            shared_f32_ro(atoms_in), shared_u32_ro(atom_types_in),
            shared_f32_ro(cm_in), shared_f32_ro(q_in), shared_f32_ro(r_in),
            shared_f32_rw(iq_out), shared_f32_rw(sq_out), shared_f32_rw(gr_out),
            params, info);
    }

    const double init_frac = 0.80;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = nq;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_XRAY_HETERO) {
        key = xr_shape_key(XOP_DEBYE, params->n_atoms, nq, params->n_types,
                           (sq_out.buf ? 1u : 0u) | (gr_out.buf ? 2u : 0u));
        frac = hetero_choose_frac(ctx, XOP_DEBYE, key, init_frac, &is_probe,
                                  &has_ov);
        if (!has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0 || (gr_out.buf != NULL && sq_out.buf == NULL)) {
            split = nq;
        } else {
            const xr_out_stride outs[2] = {
                {iq_out, 4ull},
                {sq_out, sq_out.buf ? 4ull : 0ull},
            };
            split = choose_hetero_split(nq, frac, outs, 2u,
                                        (!has_ov && is_probe == 0));
        }
    }

    if (split == 0u) {
        st = bm_cpu_xray_debye_f32(
            shared_f32_ro(atoms_in), shared_u32_ro(atom_types_in),
            shared_f32_ro(cm_in), shared_f32_ro(q_in), shared_f32_ro(r_in),
            shared_f32_rw(iq_out), shared_f32_rw(sq_out), shared_f32_rw(gr_out),
            params, info);
        if (st == BM_OK && eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, XOP_DEBYE, key, 0u, nq, 0.0, w_ns, w_ns,
                          init_frac, 0);
        }
        return st;
    }

    // If splitting across GPU+CPU and gr_out is requested, pre-check r_in finiteness
    // so NONFINITE beats RANGE globally.
    if (split < nq && gr_out.buf != NULL) {
        const float *rp = shared_f32_ro(r_in);
        for (uint32_t k = 0u; k < params->n_r; k++) {
            if (!isfinite(rp[k])) return BM_ERR_NONFINITE;
        }
    }

    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) || (eff == BM_XRAY_HETERO && !has_ov && is_probe != 0);
        int gpu_do_gr = (split == nq && gr_out.buf != NULL) ? 1 : 0;
        st = encode_debye_range(ctx, cb, sc, atoms_in, atom_types_in, cm_in,
                                q_in, r_in, iq_out, sq_out, gr_out, nil_buf,
                                params, 0u, split, gpu_do_gr, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        double c_ns = 0.0;
        int gpu_done_early = 0;
        if (split < nq) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_xray_cpu_debye_qrange(
                shared_f32_ro(atoms_in), shared_u32_ro(atom_types_in),
                shared_f32_ro(cm_in), shared_f32_ro(q_in),
                shared_f32_rw(iq_out), shared_f32_rw(sq_out), params, split, nq,
                want_stats ? &c_tot : NULL, want_stats ? &c_sc : NULL,
                want_stats ? &c_ss : NULL, want_stats ? &c_pk : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
            gpu_done_early = (sc.doneEvent.signaledValue >= sig) ? 1 : 0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        XrStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        double gr_pk = (double)hs.aux;
        if (split < nq && gr_out.buf != NULL) {
            st = bm_xray_cpu_debye_gr(shared_f32_ro(q_in), shared_f32_ro(sq_out),
                                      shared_f32_ro(r_in), shared_f32_rw(gr_out),
                                      nq, params->n_r, params->flags, &gr_pk);
            if (st != BM_OK) return st;
        }

        if (eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            double g_meas = gpu_ns > 0.0 ? gpu_ns : w_ns;
            int shadowed = (split < nq && gpu_done_early && gpu_ns <= 0.0);
            hetero_record(ctx, XOP_DEBYE, key, split, nq - split, g_meas, c_ns,
                          w_ns, init_frac, shadowed);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = nq - split;
            info->iters_used = params->n_atoms;
            info->total_value = (double)hs.total + c_tot;
            info->aux_value = gr_pk;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, nq);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_xray_rietveld_f32(
    bm_gpu_xray *ctx, bm_xray_buf two_theta_in, bm_xray_buf peaks_in,
    bm_xray_buf init_params_in, bm_xray_buf y_obs_in, bm_xray_buf weights_in,
    bm_xray_buf y_calc_out, bm_xray_buf params_out, bm_xray_buf metrics_out,
    bm_xray_buf jac_out, const bm_xray_rietveld_params *params,
    bm_xray_info *info)
{
    const bm_xray_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_riet_bufs(ctx, two_theta_in, peaks_in,
                                      init_params_in, y_obs_in, weights_in,
                                      y_calc_out, params_out, metrics_out,
                                      jac_out, nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_XRAY_CPU || ctx->mode == BM_XRAY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t ns = params->n_scans;
    bm_xray_mode eff = ctx->mode;
    if (eff == BM_XRAY_AUTO) {
        if (any_priv) eff = BM_XRAY_GPU;
        else if (ns <= 4u && params->n_pts <= 256u) eff = BM_XRAY_CPU;
        else eff = BM_XRAY_HETERO;
    }
    if (eff == BM_XRAY_CPU) {
        return bm_cpu_xray_rietveld_f32(
            shared_f32_ro(two_theta_in), shared_f32_ro(peaks_in),
            shared_f32_ro(init_params_in), shared_f32_ro(y_obs_in),
            shared_f32_ro(weights_in), shared_f32_rw(y_calc_out),
            shared_f32_rw(params_out), shared_f32_rw(metrics_out),
            shared_f32_rw(jac_out), params, info);
    }

    const double init_frac = 0.90;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = ns;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_XRAY_HETERO) {
        key = xr_shape_key(XOP_RIET, ns, params->n_pts, params->n_peaks,
                           ((uint64_t)params->max_iters << 8) | params->n_bg);
        frac = hetero_choose_frac(ctx, XOP_RIET, key, init_frac, &is_probe,
                                  &has_ov);
        if (!has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = ns;
        } else {
            const xr_out_stride outs[4] = {
                {y_calc_out, (uint64_t)params->n_pts * 4ull},
                {params_out, 64ull},
                {metrics_out, metrics_out.buf ? 16ull : 0ull},
                {jac_out, jac_out.buf ? (uint64_t)params->n_pts * 64ull : 0ull},
            };
            split = choose_hetero_split(ns, frac, outs, 4u,
                                        (!has_ov && is_probe == 0));
        }
    }

    if (split == 0u) {
        st = bm_cpu_xray_rietveld_f32(
            shared_f32_ro(two_theta_in), shared_f32_ro(peaks_in),
            shared_f32_ro(init_params_in), shared_f32_ro(y_obs_in),
            shared_f32_ro(weights_in), shared_f32_rw(y_calc_out),
            shared_f32_rw(params_out), shared_f32_rw(metrics_out),
            shared_f32_rw(jac_out), params, info);
        if (st == BM_OK && eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, XOP_RIET, key, 0u, ns, 0.0, w_ns, w_ns,
                          init_frac, 0);
        }
        return st;
    }

    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) || (eff == BM_XRAY_HETERO && !has_ov && is_probe != 0);
        st = encode_riet_range(ctx, cb, sc, two_theta_in, peaks_in,
                               init_params_in, y_obs_in, weights_in, y_calc_out,
                               params_out, metrics_out, jac_out, nil_buf,
                               params, 0u, split, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        uint32_t c_it = 0u, c_conv = 0u;
        double c_tot = 0.0, c_rwp = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        double c_ns = 0.0;
        int gpu_done_early = 0;
        if (split < ns) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_xray_cpu_rietveld_range(
                shared_f32_ro(two_theta_in), shared_f32_ro(peaks_in),
                shared_f32_ro(init_params_in), shared_f32_ro(y_obs_in),
                shared_f32_ro(weights_in), shared_f32_rw(y_calc_out),
                shared_f32_rw(params_out), shared_f32_rw(metrics_out),
                shared_f32_rw(jac_out), params, split, ns,
                want_stats ? &c_it : NULL, want_stats ? &c_conv : NULL,
                want_stats ? &c_tot : NULL, want_stats ? &c_rwp : NULL,
                want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
                want_stats ? &c_pk : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
            gpu_done_early = (sc.doneEvent.signaledValue >= sig) ? 1 : 0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        XrStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            double g_meas = gpu_ns > 0.0 ? gpu_ns : w_ns;
            int shadowed = (split < ns && gpu_done_early && gpu_ns <= 0.0);
            hetero_record(ctx, XOP_RIET, key, split, ns - split, g_meas, c_ns,
                          w_ns, init_frac, shadowed);
        }
        if (info != NULL) {
            size_t total_pts = (size_t)ns * params->n_pts;
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = ns - split;
            info->iters_used = hs.max_iters > c_it ? hs.max_iters : c_it;
            info->aux_count = hs.aux_count + c_conv;
            info->total_value = ((double)hs.total + c_tot) / (double)total_pts;
            info->aux_value = ((double)hs.aux + c_rwp) / (double)ns;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, total_pts);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_xray_cdi3d_f32(bm_gpu_xray *ctx, bm_xray_buf amp_in,
                                bm_xray_buf support_in, bm_xray_buf rho_in,
                                bm_xray_buf rho_out, bm_xray_buf errors_out,
                                const bm_xray_cdi3d_params *params,
                                bm_xray_info *info)
{
    const bm_xray_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_cdi_bufs(ctx, amp_in, support_in, rho_in, rho_out,
                                     errors_out, nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_XRAY_CPU || ctx->mode == BM_XRAY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const size_t vol = (size_t)params->nx * params->ny * params->nz;
    bm_xray_mode eff = ctx->mode;
    if (eff == BM_XRAY_AUTO) {
        if (any_priv) eff = BM_XRAY_GPU;
        else if (vol <= 512u) eff = BM_XRAY_CPU;
        else eff = BM_XRAY_GPU;
    }
    if (eff == BM_XRAY_CPU) {
        return bm_cpu_xray_cdi3d_f32(
            shared_f32_ro(amp_in), shared_u32_ro(support_in),
            shared_f32_ro(rho_in), shared_f32_rw(rho_out),
            shared_f32_rw(errors_out), params, info);
    }

    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        st = encode_cdi_core(ctx, cb, sc, amp_in, support_in, rho_in, rho_out,
                             errors_out, nil_buf, params, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_stats ? &gpu_ns : NULL);
        XrStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        if (gst != BM_OK) return gst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)vol;
            info->iters_used = params->n_iters;
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, vol);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_xray_bloch_f32(bm_gpu_xray *ctx, bm_xray_buf sg_in,
                                bm_xray_buf u_mat_in, bm_xray_buf thick_in,
                                bm_xray_buf psi_out, bm_xray_buf intensity_out,
                                bm_xray_buf gamma_out,
                                const bm_xray_bloch_params *params,
                                bm_xray_info *info)
{
    const bm_xray_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_bloch_bufs(ctx, sg_in, u_mat_in, thick_in, psi_out,
                                       intensity_out, gamma_out, nil_buf,
                                       params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_XRAY_CPU || ctx->mode == BM_XRAY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t nb = params->n_tilts;
    const uint32_t m = params->n_beams;
    const uint32_t nt = params->n_thick;
    bm_xray_mode eff = ctx->mode;
    if (eff == BM_XRAY_AUTO) {
        if (any_priv) eff = BM_XRAY_GPU;
        else if (nb <= 16u) eff = BM_XRAY_CPU;
        else eff = BM_XRAY_HETERO;
    }
    if (eff == BM_XRAY_CPU) {
        return bm_cpu_xray_bloch_f32(
            shared_f32_ro(sg_in), shared_f32_ro(u_mat_in),
            shared_f32_ro(thick_in), shared_f32_rw(psi_out),
            shared_f32_rw(intensity_out), shared_f32_rw(gamma_out), params,
            info);
    }

    const double init_frac = 0.80;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = nb;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_XRAY_HETERO) {
        key = xr_shape_key(XOP_BLOCH, nb, m, nt,
                           (intensity_out.buf ? 1u : 0u) | (gamma_out.buf ? 2u : 0u));
        frac = hetero_choose_frac(ctx, XOP_BLOCH, key, init_frac, &is_probe,
                                  &has_ov);
        if (!has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = nb;
        } else {
            const xr_out_stride outs[3] = {
                {psi_out, (uint64_t)nt * m * 8ull},
                {intensity_out, intensity_out.buf ? (uint64_t)nt * m * 4ull : 0ull},
                {gamma_out, gamma_out.buf ? (uint64_t)m * 4ull : 0ull},
            };
            split = choose_hetero_split(nb, frac, outs, 3u,
                                        (!has_ov && is_probe == 0));
        }
    }

    if (split == 0u) {
        st = bm_cpu_xray_bloch_f32(
            shared_f32_ro(sg_in), shared_f32_ro(u_mat_in),
            shared_f32_ro(thick_in), shared_f32_rw(psi_out),
            shared_f32_rw(intensity_out), shared_f32_rw(gamma_out), params,
            info);
        if (st == BM_OK && eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, XOP_BLOCH, key, 0u, nb, 0.0, w_ns, w_ns,
                          init_frac, 0);
        }
        return st;
    }

    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) || (eff == BM_XRAY_HETERO && !has_ov && is_probe != 0);
        st = encode_bloch_range(ctx, cb, sc, sg_in, u_mat_in, thick_in, psi_out,
                                intensity_out, gamma_out, nil_buf, params, 0u,
                                split, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        double c_ns = 0.0;
        int gpu_done_early = 0;
        if (split < nb) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_xray_cpu_bloch_range(
                shared_f32_ro(sg_in), shared_f32_ro(u_mat_in),
                shared_f32_ro(thick_in), shared_f32_rw(psi_out),
                shared_f32_rw(intensity_out), shared_f32_rw(gamma_out), params,
                split, nb, want_stats ? &c_tot : NULL,
                want_stats ? &c_sc : NULL, want_stats ? &c_ss : NULL,
                want_stats ? &c_pk : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
            gpu_done_early = (sc.doneEvent.signaledValue >= sig) ? 1 : 0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        XrStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            double g_meas = gpu_ns > 0.0 ? gpu_ns : w_ns;
            int shadowed = (split < nb && gpu_done_early && gpu_ns <= 0.0);
            hetero_record(ctx, XOP_BLOCH, key, split, nb - split, g_meas, c_ns,
                          w_ns, init_frac, shadowed);
        }
        if (info != NULL) {
            size_t total_el = (size_t)nb * nt * m;
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = nb - split;
            info->iters_used = m;
            info->total_value = ((double)hs.total + c_tot) / (double)((size_t)nb * nt);
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, total_el);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_xray_saxs_f32(bm_gpu_xray *ctx, bm_xray_buf q_in,
                               bm_xray_buf models_in, bm_xray_buf i_exp_in,
                               bm_xray_buf sigma_exp_in, bm_xray_buf iq_out,
                               bm_xray_buf metrics_out,
                               const bm_xray_saxs_params *params,
                               bm_xray_info *info)
{
    const bm_xray_buf nil_buf = {NULL, 0u};
    int any_priv = 0;
    bm_status st = validate_saxs_bufs(ctx, q_in, models_in, i_exp_in,
                                      sigma_exp_in, iq_out, metrics_out,
                                      nil_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_XRAY_CPU || ctx->mode == BM_XRAY_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    const uint32_t nm = params->n_models;
    const uint32_t nq = params->n_q;
    bm_xray_mode eff = ctx->mode;
    if (eff == BM_XRAY_AUTO) {
        if (any_priv) eff = BM_XRAY_GPU;
        else if ((uint64_t)nm * nq <= 4096ull) eff = BM_XRAY_CPU;
        else eff = BM_XRAY_HETERO;
    }
    if (eff == BM_XRAY_CPU) {
        return bm_cpu_xray_saxs_f32(
            shared_f32_ro(q_in), shared_f32_ro(models_in),
            shared_f32_ro(i_exp_in), shared_f32_ro(sigma_exp_in),
            shared_f32_rw(iq_out), shared_f32_rw(metrics_out), params, info);
    }

    const double init_frac = 0.80;
    uint64_t key = 0ull;
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t split = nm;
    uint64_t t_wall0 = 0ull;

    if (eff == BM_XRAY_HETERO) {
        key = xr_shape_key(XOP_SAXS, nm, nq,
                           ((uint64_t)params->shape << 8) | params->pd_dist,
                           params->pd_pts);
        frac = hetero_choose_frac(ctx, XOP_SAXS, key, init_frac, &is_probe,
                                  &has_ov);
        if (!has_ov) t_wall0 = bm_cpu_now_ns();
        if (frac <= 0.0) {
            split = 0u;
        } else if (frac >= 1.0) {
            split = nm;
        } else {
            const xr_out_stride outs[2] = {
                {iq_out, (uint64_t)nq * 4ull},
                {metrics_out, metrics_out.buf ? 16ull : 0ull},
            };
            split = choose_hetero_split(nm, frac, outs, 2u,
                                        (!has_ov && is_probe == 0));
        }
    }

    if (split == 0u) {
        st = bm_cpu_xray_saxs_f32(
            shared_f32_ro(q_in), shared_f32_ro(models_in),
            shared_f32_ro(i_exp_in), shared_f32_ro(sigma_exp_in),
            shared_f32_rw(iq_out), shared_f32_rw(metrics_out), params, info);
        if (st == BM_OK && eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            hetero_record(ctx, XOP_SAXS, key, 0u, nm, 0.0, w_ns, w_ns,
                          init_frac, 0);
        }
        return st;
    }

    @autoreleasepool {
        BmXrayScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        int want_stats = (info != NULL) ? 1 : 0;
        int want_gtime = (info != NULL) || (eff == BM_XRAY_HETERO && !has_ov && is_probe != 0);
        st = encode_saxs_range(ctx, cb, sc, q_in, models_in, i_exp_in,
                               sigma_exp_in, iq_out, metrics_out, nil_buf,
                               params, 0u, split, want_stats, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_chi2 = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        double c_ns = 0.0;
        int gpu_done_early = 0;
        if (split < nm) {
            uint64_t tc0 = want_gtime ? bm_cpu_now_ns() : 0ull;
            cst = bm_xray_cpu_saxs_range(
                shared_f32_ro(q_in), shared_f32_ro(models_in),
                shared_f32_ro(i_exp_in), shared_f32_ro(sigma_exp_in),
                shared_f32_rw(iq_out), shared_f32_rw(metrics_out), params,
                split, nm, want_stats ? &c_tot : NULL,
                want_stats ? &c_chi2 : NULL, want_stats ? &c_sc : NULL,
                want_stats ? &c_ss : NULL, want_stats ? &c_pk : NULL);
            if (want_gtime) c_ns = (double)(bm_cpu_now_ns() - tc0);
            gpu_done_early = (sc.doneEvent.signaledValue >= sig) ? 1 : 0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_spin(cb, sc, sig, want_gtime ? &gpu_ns : NULL);
        XrStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        bm_status gst = (wst != BM_OK) ? wst : flags_to_status(hs.status_flags);
        bm_status mst = merge_err(gst, cst);
        if (mst != BM_OK) return mst;

        if (eff == BM_XRAY_HETERO && !has_ov) {
            double w_ns = (double)(bm_cpu_now_ns() - t_wall0);
            double g_meas = gpu_ns > 0.0 ? gpu_ns : w_ns;
            int shadowed = (split < nm && gpu_done_early && gpu_ns <= 0.0);
            hetero_record(ctx, XOP_SAXS, key, split, nm - split, g_meas, c_ns,
                          w_ns, init_frac, shadowed);
        }
        if (info != NULL) {
            size_t total_el = (size_t)nm * nq;
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = nm - split;
            info->iters_used = nq;
            info->total_value = ((double)hs.total + c_tot) / (double)total_el;
            info->aux_value = ((double)hs.aux + c_chi2) / (double)nm;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, total_el);
            info->output_peak = fmax((double)hs.peak, c_pk);
            info->gpu_ns = gpu_ns;
            return check_info_finite(info);
        }
        return BM_OK;
    }
}
