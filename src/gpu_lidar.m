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

#include <baremetal/lidar.h>
#include <baremetal/timing.h>

#define LIDAR_HIDDEN __attribute__((visibility("hidden")))

typedef struct bm_lidar_met {
    double tot, aux, sc, ss, pk;
    uint32_t it, cnt;
} bm_lidar_met;

// Hidden validators and CPU range engines from src/cpu_lidar.c.
LIDAR_HIDDEN uint32_t bm_lidar_pcores(void);
LIDAR_HIDDEN bm_status bm_lidar_ground_check_struct(const bm_lidar_ground_params *p);
LIDAR_HIDDEN bm_status bm_lidar_ground_check_vals(const bm_lidar_ground_params *p);
LIDAR_HIDDEN bm_status bm_lidar_fpfh_check_struct(const bm_lidar_fpfh_params *p);
LIDAR_HIDDEN bm_status bm_lidar_fpfh_check_vals(const bm_lidar_fpfh_params *p);
LIDAR_HIDDEN bm_status bm_lidar_ndt_check_struct(const bm_lidar_ndt_params *p);
LIDAR_HIDDEN bm_status bm_lidar_ndt_check_vals(const bm_lidar_ndt_params *p);
LIDAR_HIDDEN bm_status bm_lidar_gicp_check_struct(const bm_lidar_gicp_params *p);
LIDAR_HIDDEN bm_status bm_lidar_gicp_check_vals(const bm_lidar_gicp_params *p);
LIDAR_HIDDEN bm_status bm_lidar_pillar_check_struct(const bm_lidar_pillar_params *p);
LIDAR_HIDDEN bm_status bm_lidar_pillar_check_vals(const bm_lidar_pillar_params *p);
LIDAR_HIDDEN bm_status bm_lidar_waveform_check_struct(const bm_lidar_waveform_params *p);
LIDAR_HIDDEN bm_status bm_lidar_waveform_check_vals(const bm_lidar_waveform_params *p);

LIDAR_HIDDEN bm_status bm_lidar_cpu_ground_range(
    const float *points, float *plane, float *height, uint32_t *label,
    float *diag, const bm_lidar_ground_params *p, uint32_t s0, uint32_t s1,
    bm_lidar_met *met);
LIDAR_HIDDEN bm_status bm_lidar_cpu_fpfh_validate_range(
    const float *points, const uint32_t *nbr, const bm_lidar_fpfh_params *p,
    uint32_t i0, uint32_t i1);
LIDAR_HIDDEN bm_status bm_lidar_cpu_fpfh_normals_range(
    const float *points, const uint32_t *nbr, float *normal, float *diag,
    const bm_lidar_fpfh_params *p, uint32_t i0, uint32_t i1);
LIDAR_HIDDEN bm_status bm_lidar_cpu_fpfh_spfh_range(
    const float *points, const uint32_t *nbr, const float *normal, float *spfh,
    float *diag, const bm_lidar_fpfh_params *p, uint32_t i0, uint32_t i1,
    uint32_t *skipped);
LIDAR_HIDDEN bm_status bm_lidar_cpu_fpfh_final_range(
    const float *points, const uint32_t *nbr, const float *normal,
    const float *spfh, float *fpfh, const bm_lidar_fpfh_params *p,
    uint32_t i0, uint32_t i1, bm_lidar_met *met);
LIDAR_HIDDEN bm_status bm_lidar_cpu_ndt_range(
    const float *points, const float *voxels, const float *init, float *pose,
    float *diag, const bm_lidar_ndt_params *p, uint32_t s0, uint32_t s1,
    bm_lidar_met *met, int check_map);
LIDAR_HIDDEN bm_status bm_lidar_cpu_gicp_range(
    const float *src, const float *tgt, const float *cov_a, const float *cov_b,
    const float *init, float *pose, float *diag, const bm_lidar_gicp_params *p,
    uint32_t s0, uint32_t s1, bm_lidar_met *met);
LIDAR_HIDDEN void bm_lidar_pillar_fold(const float *weight, const float *bn,
                                       const bm_lidar_pillar_params *p,
                                       float *wf, float *bf);
LIDAR_HIDDEN bm_status bm_lidar_pillar_check_weights(
    const float *weight, const float *bn, const bm_lidar_pillar_params *p);
LIDAR_HIDDEN bm_status bm_lidar_cpu_pillar_range(
    const float *points, const float *wf, const float *bf, float *bev,
    uint32_t *count, float *feat, const bm_lidar_pillar_params *p, uint32_t s0,
    uint32_t s1, bm_lidar_met *met);
LIDAR_HIDDEN bm_status bm_lidar_cpu_waveform_range(
    const float *wave, const float *init, float *out, float *diag,
    const bm_lidar_waveform_params *p, uint32_t i0, uint32_t i1,
    bm_lidar_met *met);

#define LIDAR_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define LIDAR_POOL_KEEP 8u
#define LIDAR_SCRATCH_BUFS 6u
#define LIDAR_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define LIDAR_SUM_BYTES ((size_t)BM_LIDAR_SUMMARY_WORDS * sizeof(uint32_t))
#define LIDAR_ST_NONFINITE 1u
#define LIDAR_ST_RANGE 2u
#define LIDAR_ST_ARG 4u
#define LIDAR_CHECK_GRID 65536u

#define LIDAR_HETERO_WINDOW 64u
#define LIDAR_HETERO_ALONE_TICK 32u
#define LIDAR_HETERO_GPU_BURST 3u
#define LIDAR_HETERO_MIN_FRAC 0.10
#define LIDAR_HETERO_MAX_FRAC 0.98
#define LIDAR_HETERO_HYSTERESIS 0.03
#define LIDAR_HETERO_RATE_ALPHA 0.50
#define LIDAR_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_lidar_mode m)
{
    return m >= BM_LIDAR_AUTO && m <= BM_LIDAR_HETERO;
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

static inline int check_opt(id<MTLDevice> dev, bm_lidar_buf b, size_t need)
{
    if (b.buf == NULL) return 1;
    return check_range(dev, (__bridge id<MTLBuffer>)b.buf, b.off, need);
}

typedef struct lidar_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} lidar_mtl_range;

static inline lidar_mtl_range mrange(bm_lidar_buf b, size_t len)
{
    lidar_mtl_range r;
    r.buf = (__bridge id<MTLBuffer>)b.buf;
    r.off = b.off;
    r.len = b.buf ? len : 0u;
    return r;
}

static inline int mtl_ranges_overlap(lidar_mtl_range a, lidar_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const lidar_mtl_range *outs, size_t n_outs,
                              const lidar_mtl_range *ins, size_t n_ins)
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

static inline int any_private(const bm_lidar_buf *b, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (b[i].buf != NULL && is_private_buf((__bridge id<MTLBuffer>)b[i].buf)) {
            return 1;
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
    if (a == BM_ERR_METAL || b == BM_ERR_METAL) return BM_ERR_METAL;
    if (a == BM_ERR_ARG || b == BM_ERR_ARG) return BM_ERR_ARG;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & LIDAR_ST_ARG) != 0u) return BM_ERR_ARG;
    if ((f & LIDAR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & LIDAR_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct lidar_out_stride {
    bm_lidar_buf buf;
    uint64_t item_bytes;
} lidar_out_stride;

// Finds the closest interior split s in [1, total - 1] such that every active
// writable output starts on a 128-byte cache line at item s. Returns 0 when no
// aligned interior split exists (the caller then runs GPU-only).
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const lidar_out_stride *outs,
                                           size_t n_outs)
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
        if (nc == 0u) break;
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

static inline const float *sf_ro(bm_lidar_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline const uint32_t *su_ro(bm_lidar_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const uint32_t *)((const uint8_t *)mb.contents + b.off);
}

static inline float *sf_rw(bm_lidar_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline uint32_t *su_rw(bm_lidar_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint32_t *)((uint8_t *)mb.contents + b.off);
}

// ---------------------------------------------------------------------------
// Host / Device Shared Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct LidarStatHost {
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
} LidarStatHost;

_Static_assert(sizeof(LidarStatHost) == 64u, "LidarStatHost must be 64 B");

typedef struct GroundP {
    uint32_t s0, s1, n_points, n_hyps;
    uint32_t n_refine, seed, mask, slab;
    // mask bits: 1=height, 2=label, 4=diag, 8=need_met
    float tau, min_nz, pad0, pad1;
} GroundP;

typedef struct FpfhP {
    uint32_t p0, p1, n_points, k;
    uint32_t mask, pad0, pad1, pad2;
    // mask bits: 1=diag, 2=need_met
    float vx, vy, vz, pad3;
} FpfhP;

typedef struct NdtP {
    uint32_t s0, s1, n_points, n_iters;
    uint32_t gx, gy, gz, mask;
    // mask bits: 1=init, 2=diag, 4=need_met
    float vs, ox, oy, oz;
    float d1, d2, damping, tol;
} NdtP;

typedef struct GicpP {
    uint32_t s0, s1, n_pairs, n_iters;
    uint32_t robust, mask, pad0, pad1;
    // mask bits: 1=cov_src, 2=cov_tgt, 4=init, 8=diag, 16=need_met
    float k, eps, lambda0, tol;
} GicpP;

typedef struct PilP {
    uint32_t s0, s1, n_points, C;
    uint32_t W, H, cap, mask;
    // mask bits: 1=count, 2=feat, 4=need_met
    float x_min, y_min, size, z_min;
    float z_max, eps, pad0, pad1;
} PilP;

typedef struct WaveP {
    uint32_t i0, i1, S, K;
    uint32_t n_iters, mask, pad0, pad1;
    // mask bits: 1=init, 2=diag, 4=need_met
    float sig0, sig_min, lambda0, tol;
} WaveP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute Metal Shader Source (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *lidar_metal_source_part1(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "constant uint DROP         = 0xFFFFFFFFu;\n"
        "constant float F_FLT_MIN   = 1.17549435e-38f;\n"
        "constant float PI_F        = 3.14159265358979323846f;\n"
        "constant float PI_2_F      = 1.57079632679489661923f;\n"
        "constant float PI_4_F      = 0.78539816339744830962f;\n"
        "\n"
        "struct StatDev {\n"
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
        "struct GroundP {\n"
        "    uint s0, s1, n_points, n_hyps;\n"
        "    uint n_refine, seed, mask, slab;\n"
        "    float tau, min_nz, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct FpfhP {\n"
        "    uint p0, p1, n_points, k;\n"
        "    uint mask, pad0, pad1, pad2;\n"
        "    float vx, vy, vz, pad3;\n"
        "};\n"
        "\n"
        "struct NdtP {\n"
        "    uint s0, s1, n_points, n_iters;\n"
        "    uint gx, gy, gz, mask;\n"
        "    float vs, ox, oy, oz;\n"
        "    float d1, d2, damping, tol;\n"
        "};\n"
        "\n"
        "struct GicpP {\n"
        "    uint s0, s1, n_pairs, n_iters;\n"
        "    uint robust, mask, pad0, pad1;\n"
        "    float k, eps, lambda0, tol;\n"
        "};\n"
        "\n"
        "struct PilP {\n"
        "    uint s0, s1, n_points, C;\n"
        "    uint W, H, cap, mask;\n"
        "    float x_min, y_min, size, z_min;\n"
        "    float z_max, eps, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct WaveP {\n"
        "    uint i0, i1, S, K;\n"
        "    uint n_iters, mask, pad0, pad1;\n"
        "    float sig0, sig_min, lambda0, tol;\n"
        "};\n"
        "\n"
        "inline void st_flag(device StatDev *st, uint b) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, b, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "inline uint st_get(device StatDev *st) {\n"
        "    return atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "inline void ssq_add_f(thread float &sc, thread float &ss, float v) {\n"
        "    float av = fabs(v);\n"
        "    if (av == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
        "    else if (av <= sc) { float r = av / sc; ss += r * r; }\n"
        "    else { float r = sc / av; ss = 1.0f + ss * (r * r); sc = av; }\n"
        "}\n"
        "\n"
        "inline void ssq_merge_f(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc <= sc) { float r = bsc / sc; ss += bss * (r * r); }\n"
        "    else { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "}\n"
        "\n"
        "inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "\n"
        "inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 t = df_two_sum(a.x, b);\n"
        "    return df_two_sum(t.x, a.y + t.y);\n"
        "}\n"
        "\n"
        "inline float2 df_add_df(float2 a, float2 b) {\n"
        "    float2 t = df_two_sum(a.x, b.x);\n"
        "    return df_two_sum(t.x, t.y + a.y + b.y);\n"
        "}\n"
        "\n"
        "inline float2 sg_df_sum(float2 v) {\n"
        "    for (ushort o = 16; o > 0; o >>= 1) {\n"
        "        float2 w = float2(simd_shuffle_xor(v.x, o), simd_shuffle_xor(v.y, o));\n"
        "        v = df_add_df(v, w);\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "\n"
        "inline void sg_ssq_merge(thread float &sc, thread float &ss) {\n"
        "    for (ushort o = 16; o > 0; o >>= 1) {\n"
        "        float bsc = simd_shuffle_xor(sc, o);\n"
        "        float bss = simd_shuffle_xor(ss, o);\n"
        "        ssq_merge_f(sc, ss, bsc, bss);\n"
        "    }\n"
        "}\n"
        "\n"
        "inline uint hash32(uint x) {\n"
        "    x ^= x >> 16;\n"
        "    x *= 0x85EBCA6Bu;\n"
        "    x ^= x >> 13;\n"
        "    x *= 0xC2B2AE35u;\n"
        "    x ^= x >> 16;\n"
        "    return x;\n"
        "}\n"
        "\n"
        "inline float dot3f(float ax, float ay, float az, float bx, float by, float bz) {\n"
        "    return fma(ax, bx, fma(ay, by, az * bz));\n"
        "}\n"
        "\n"
        "inline void jac_rot(thread float &app, thread float &aqq, thread float &apq,\n"
        "                    thread float &apr, thread float &aqr,\n"
        "                    thread float &vp0, thread float &vp1, thread float &vp2,\n"
        "                    thread float &vq0, thread float &vq1, thread float &vq2) {\n"
        "    float a = apq;\n"
        "    if (a == 0.0f) return;\n"
        "    float theta = (aqq - app) / (2.0f * a);\n"
        "    float t;\n"
        "    if (fabs(theta) > 1.0e18f) {\n"
        "        t = 0.5f / theta;\n"
        "    } else {\n"
        "        t = 1.0f / (fabs(theta) + precise::sqrt(fma(theta, theta, 1.0f)));\n"
        "        if (theta < 0.0f) t = -t;\n"
        "    }\n"
        "    float c = 1.0f / precise::sqrt(fma(t, t, 1.0f));\n"
        "    float s = t * c;\n"
        "    app = fma(-t, a, app);\n"
        "    aqq = fma(t, a, aqq);\n"
        "    apq = 0.0f;\n"
        "    float pr = apr, qr = aqr;\n"
        "    apr = fma(c, pr, -(s * qr));\n"
        "    aqr = fma(s, pr, c * qr);\n"
        "    float p0 = vp0, p1 = vp1, p2 = vp2, q0 = vq0, q1 = vq1, q2 = vq2;\n"
        "    vp0 = fma(c, p0, -(s * q0));\n"
        "    vp1 = fma(c, p1, -(s * q1));\n"
        "    vp2 = fma(c, p2, -(s * q2));\n"
        "    vq0 = fma(s, p0, c * q0);\n"
        "    vq1 = fma(s, p1, c * q1);\n"
        "    vq2 = fma(s, p2, c * q2);\n"
        "}\n"
        "\n"
        "inline float3 sym3_eig_min(float a00, float a01, float a02, float a11, float a12,\n"
        "                           float a22, thread float3 &w) {\n"
        "    float v00 = 1.0f, v01 = 0.0f, v02 = 0.0f;\n"
        "    float v10 = 0.0f, v11 = 1.0f, v12 = 0.0f;\n"
        "    float v20 = 0.0f, v21 = 0.0f, v22 = 1.0f;\n"
        "    for (int sweep = 0; sweep < 6; sweep++) {\n"
        "        jac_rot(a00, a11, a01, a02, a12, v00, v10, v20, v01, v11, v21);\n"
        "        jac_rot(a00, a22, a02, a01, a12, v00, v10, v20, v02, v12, v22);\n"
        "        jac_rot(a11, a22, a12, a01, a02, v01, v11, v21, v02, v12, v22);\n"
        "    }\n"
        "    float l0 = a00, l1 = a11, l2 = a22;\n"
        "    float x = v00, y = v10, z = v20;\n"
        "    if (l1 < l0) { l0 = a11; l1 = a00; x = v01; y = v11; z = v21; }\n"
        "    if (l2 < l0) { float tmp = l0; l0 = l2; l2 = tmp; x = v02; y = v12; z = v22; }\n"
        "    if (l2 < l1) { float tmp = l1; l1 = l2; l2 = tmp; }\n"
        "    float len = precise::sqrt(dot3f(x, y, z, x, y, z));\n"
        "    if (len > 0.0f) { x = x / len; y = y / len; z = z / len; }\n"
        "    w = float3(l0, l1, l2);\n"
        "    return float3(x, y, z);\n"
        "}\n"
        "\n"
        "inline float atan_pos_f(float x) {\n"
        "    float y0 = 0.0f, xr = x;\n"
        "    if (x > 2.414213562373095f) { y0 = PI_2_F; xr = -1.0f / x; }\n"
        "    else if (x > 0.4142135623730950f) { y0 = PI_4_F; xr = (x - 1.0f) / (x + 1.0f); }\n"
        "    float z = xr * xr;\n"
        "    float p = fma(fma(fma(8.05374449538e-2f, z, -1.38776856032e-1f), z,\n"
        "                      1.99777106478e-1f), z, -3.33329491539e-1f);\n"
        "    return y0 + fma(p * z, xr, xr);\n"
        "}\n"
        "\n"
        "inline float atan2_det_f(float y, float x) {\n"
        "    float ax = fabs(x), ay = fabs(y);\n"
        "    if (ax == 0.0f && ay == 0.0f) return 0.0f;\n"
        "    float r;\n"
        "    if (ax >= ay) r = atan_pos_f(ay / ax);\n"
        "    else r = PI_2_F - atan_pos_f(ax / ay);\n"
        "    if (x < 0.0f) r = PI_F - r;\n"
        "    if (y < 0.0f) r = -r;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < n; i += gsz) buf[i] = 0u;\n"
        "}\n"
        "\n"
        "// One 256-thread threadgroup folds per-slot metric records\n"
        "// {tot, aux, ssq_sc, ssq_ss, peak} into the status block.\n"
        "kernel void k_reduce_met(device const float *met [[buffer(0)]],\n"
        "                         device StatDev *st [[buffer(1)]],\n"
        "                         constant uint &cnt [[buffer(2)]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint li [[thread_index_in_simdgroup]],\n"
        "                         uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 tot = float2(0.0f);\n"
        "    float aux = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = tid; i < cnt; i += 256u) {\n"
        "        tot = df_add_f(tot, met[i * 5u + 0u]);\n"
        "        float ax = met[i * 5u + 1u];\n"
        "        if (ax > aux) aux = ax;\n"
        "        ssq_merge_f(sc, ss, met[i * 5u + 2u], met[i * 5u + 3u]);\n"
        "        float pv = met[i * 5u + 4u];\n"
        "        if (pv > pk) pk = pv;\n"
        "    }\n"
        "    tot = sg_df_sum(tot);\n"
        "    aux = simd_max(aux);\n"
        "    pk = simd_max(pk);\n"
        "    sg_ssq_merge(sc, ss);\n"
        "    threadgroup float s_t[16], s_a[8], s_sc[8], s_ss[8], s_pk[8];\n"
        "    if (li == 0u) {\n"
        "        s_t[sg * 2u] = tot.x; s_t[sg * 2u + 1u] = tot.y;\n"
        "        s_a[sg] = aux; s_sc[sg] = sc; s_ss[sg] = ss; s_pk[sg] = pk;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 ft = float2(0.0f);\n"
        "        float fa = 0.0f, fsc = 0.0f, fss = 0.0f, fp = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            ft = df_add_df(ft, float2(s_t[k * 2u], s_t[k * 2u + 1u]));\n"
        "            if (s_a[k] > fa) fa = s_a[k];\n"
        "            ssq_merge_f(fsc, fss, s_sc[k], s_ss[k]);\n"
        "            if (s_pk[k] > fp) fp = s_pk[k];\n"
        "        }\n"
        "        st->total_val = ft.x + ft.y;\n"
        "        st->aux_val = fa;\n"
        "        st->ssq_sc = fsc;\n"
        "        st->ssq_ss = fss;\n"
        "        st->peak_val = fp;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(device StatDev *st [[buffer(0)]],\n"
        "                            device uint *summary [[buffer(1)]],\n"
        "                            constant uint2 &meta [[buffer(2)]]) {\n"
        "    uint fl = st_get(st);\n"
        "    float scode = ((fl & ST_NONFINITE) != 0u) ? 1.0f : (((fl & ST_RANGE) != 0u) ? 2.0f : 0.0f);\n"
        "    float rms = 0.0f;\n"
        "    if (meta.y > 0u && st->ssq_sc > 0.0f && isfinite(st->ssq_sc) && isfinite(st->ssq_ss)) {\n"
        "        rms = st->ssq_sc * precise::sqrt(st->ssq_ss / float(meta.y));\n"
        "    }\n"
        "    summary[0] = as_type<uint>(st->total_val);\n"
        "    summary[1] = as_type<uint>(st->aux_val);\n"
        "    summary[2] = as_type<uint>(st->peak_val);\n"
        "    summary[3] = as_type<uint>(scode);\n"
        "    summary[4] = meta.x;\n"
        "    summary[5] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "    summary[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    summary[7] = 0u;\n"
        "    summary[8] = as_type<uint>(st->ssq_sc);\n"
        "    summary[9] = as_type<uint>(st->ssq_ss);\n"
        "    summary[10] = as_type<uint>(rms);\n"
        "    summary[11] = fl;\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Input validation (grid-stride, never float4 casts: offsets may be 4 B)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void k_check_f32(device const float *buf [[buffer(0)]],\n"
        "                        device StatDev *st [[buffer(1)]],\n"
        "                        constant uint &n [[buffer(2)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]]) {\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        if (!isfinite(buf[i])) bad = true;\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_NONFINITE);\n"
        "}\n"
        "\n"
        "// Voxel valid flags must be exactly 0 or 1.\n"
        "kernel void k_check_vox(device const float *vox [[buffer(0)]],\n"
        "                        device StatDev *st [[buffer(1)]],\n"
        "                        constant uint &n [[buffer(2)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]]) {\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        float f = vox[i * 12u + 3u];\n"
        "        if (isfinite(f) && f != 0.0f && f != 1.0f) bad = true;\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_RANGE);\n"
        "}\n"
        "\n"
        "// Neighbour indices must be below meta.y.\n"
        "kernel void k_check_idx(device const uint *idx [[buffer(0)]],\n"
        "                        device StatDev *st [[buffer(1)]],\n"
        "                        constant uint2 &meta [[buffer(2)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]]) {\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < meta.x; i += gsz) {\n"
        "        if (idx[i] >= meta.y) bad = true;\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_RANGE);\n"
        "}\n"
        "\n"
        "// BatchNorm variances must be >= 0 with var + eps >= FLT_MIN.\n"
        "kernel void k_check_bn(device const float *bn [[buffer(0)]],\n"
        "                       device StatDev *st [[buffer(1)]],\n"
        "                       constant float2 &meta [[buffer(2)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    uint c = gid;\n"
        "    if (c >= uint(meta.x)) return;\n"
        "    float v = bn[c * 5u + 4u];\n"
        "    if (isfinite(v) && (v < 0.0f || !(v + meta.y >= F_FLT_MIN))) st_flag(st, ST_RANGE);\n"
        "}\n"
        "\n"
        "// Waveform initial amplitudes and widths must be positive.\n"
        "kernel void k_check_wave_init(device const float *th [[buffer(0)]],\n"
        "                              device StatDev *st [[buffer(1)]],\n"
        "                              constant uint2 &meta [[buffer(2)]],\n"
        "                              uint gid [[thread_position_in_grid]],\n"
        "                              uint gsz [[threads_per_grid]]) {\n"
        "    uint np = 1u + 3u * meta.y;\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < meta.x; i += gsz) {\n"
        "        for (uint k = 0u; k < meta.y; k++) {\n"
        "            float A = th[i * np + 1u + 3u * k];\n"
        "            float sg = th[i * np + 3u + 3u * k];\n"
        "            if ((isfinite(A) && !(A > 0.0f)) || (isfinite(sg) && !(sg > 0.0f))) bad = true;\n"
        "        }\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_RANGE);\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 1: Ground-plane RANSAC + PCA refinement\n"
        "// ===========================================================================\n"
        "\n"
        "inline bool ground_hyp(device const float *P, uint n, uint seed, uint s, uint h,\n"
        "                       float min_nz, thread float4 &pl) {\n"
        "    uint base = seed ^ (s * 0x9E3779B1u) ^ (h * 0x85EBCA77u);\n"
        "    uint i0 = hash32(base ^ 0x27D4EB2Fu) % n;\n"
        "    uint i1 = hash32(base ^ 0x165667B1u) % n;\n"
        "    uint i2 = hash32(base ^ 0xD3A2646Cu) % n;\n"
        "    if (i1 == i0) i1 = (i1 + 1u) % n;\n"
        "    while (i2 == i0 || i2 == i1) i2 = (i2 + 1u) % n;\n"
        "    float ax = P[i0 * 4u], ay = P[i0 * 4u + 1u], az = P[i0 * 4u + 2u];\n"
        "    float ux = P[i1 * 4u] - ax, uy = P[i1 * 4u + 1u] - ay, uz = P[i1 * 4u + 2u] - az;\n"
        "    float vx = P[i2 * 4u] - ax, vy = P[i2 * 4u + 1u] - ay, vz = P[i2 * 4u + 2u] - az;\n"
        "    float nx = fma(uy, vz, -(uz * vy));\n"
        "    float ny = fma(uz, vx, -(ux * vz));\n"
        "    float nz = fma(ux, vy, -(uy * vx));\n"
        "    float len = precise::sqrt(dot3f(nx, ny, nz, nx, ny, nz));\n"
        "    if (!isfinite(len) || !(len >= F_FLT_MIN)) return false;\n"
        "    nx = nx / len; ny = ny / len; nz = nz / len;\n"
        "    if (!(fabs(nz) >= min_nz)) return false;\n"
        "    if (nz < 0.0f || (nz == 0.0f && (ny < 0.0f || (ny == 0.0f && nx < 0.0f)))) {\n"
        "        nx = -nx; ny = -ny; nz = -nz;\n"
        "    }\n"
        "    float d = -dot3f(nx, ny, nz, ax, ay, az);\n"
        "    if (!isfinite(d)) return false;\n"
        "    pl = float4(nx, ny, nz, d);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "inline float ground_res(float4 pl, float x, float y, float z) {\n"
        "    return fma(pl.x, x, fma(pl.y, y, fma(pl.z, z, pl.w)));\n"
        "}\n"
        "\n"
        "// Grid (slab, hypothesis group of 256, scan). Each simdgroup thread owns one hypothesis;\n"
        "// the simdgroup streams the slab 32 points at a time through broadcasts.\n"
        "kernel void k_ground_score(device const float *pts [[buffer(0)]],\n"
        "                           device atomic_uint *counts [[buffer(1)]],\n"
        "                           device StatDev *st [[buffer(2)]],\n"
        "                           constant GroundP &p [[buffer(3)]],\n"
        "                           uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_index_in_threadgroup]],\n"
        "                           uint li [[thread_index_in_simdgroup]],\n"
        "                           uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint ls = tgp.z, s = p.s0 + ls;\n"
        "    uint n = p.n_points;\n"
        "    uint h = tgp.y * 256u + sg * 32u + li;\n"
        "    device const float *P = pts + s * n * 4u;\n"
        "    float4 pl = float4(0.0f);\n"
        "    bool ok = false;\n"
        "    if (h < p.n_hyps) ok = ground_hyp(P, n, p.seed, s, h, p.min_nz, pl);\n"
        "    if (tgp.x == 0u && h < p.n_hyps && !ok) {\n"
        "        atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    uint b0 = tgp.x * p.slab;\n"
        "    uint b1 = min(n, b0 + p.slab);\n"
        "    uint cnt = 0u;\n"
        "    for (uint base = b0; base < b1; base += 32u) {\n"
        "        uint i = base + li;\n"
        "        float x = 0.0f, y = 0.0f, z = 0.0f;\n"
        "        if (i < b1) { x = P[i * 4u]; y = P[i * 4u + 1u]; z = P[i * 4u + 2u]; }\n"
        "        uint m = min(32u, b1 - base);\n"
        "        for (uint j = 0u; j < m; j++) {\n"
        "            float px = simd_broadcast(x, ushort(j));\n"
        "            float py = simd_broadcast(y, ushort(j));\n"
        "            float pz = simd_broadcast(z, ushort(j));\n"
        "            float r = ground_res(pl, px, py, pz);\n"
        "            cnt += (ok && fabs(r) <= p.tau) ? 1u : 0u;\n"
        "        }\n"
        "    }\n"
        "    if (ok && cnt > 0u) {\n"
        "        atomic_fetch_add_explicit(&counts[ls * p.n_hyps + h], cnt, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "inline uint tg_sum_u(uint v, threadgroup uint *s_u, uint li, uint sg, uint tid) {\n"
        "    v = simd_sum(v);\n"
        "    if (li == 0u) s_u[sg] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint t = 0u;\n"
        "    for (uint k = 0u; k < 8u; k++) t += s_u[k];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return t;\n"
        "}\n"
        "\n"
        "// One 256-thread threadgroup per scan: best hypothesis, least-squares PCA\n"
        "// refinement on the inlier band, then heights, labels and diagnostics.\n"
        "kernel void k_ground_refine(device const float *pts [[buffer(0)]],\n"
        "                            device const uint *counts [[buffer(1)]],\n"
        "                            device float *plane_out [[buffer(2)]],\n"
        "                            device float *height_out [[buffer(3)]],\n"
        "                            device uint *label_out [[buffer(4)]],\n"
        "                            device float *diag_out [[buffer(5)]],\n"
        "                            device float *met [[buffer(6)]],\n"
        "                            device StatDev *st [[buffer(7)]],\n"
        "                            constant GroundP &p [[buffer(8)]],\n"
        "                            uint tgi [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint li [[thread_index_in_simdgroup]],\n"
        "                            uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup uint s_u[8];\n"
        "    threadgroup float s_f[8 * 8];\n"
        "    threadgroup float4 tg_pl;\n"
        "    threadgroup float tg_mean[4];\n"
        "    threadgroup float tg_curv;\n"
        "    threadgroup uint tg_ctl;\n"
        "    if (tid == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint ls = tgi, s = p.s0 + ls;\n"
        "    uint n = p.n_points;\n"
        "    float tau = p.tau;\n"
        "    device const float *P = pts + s * n * 4u;\n"
        "    device const uint *cn = counts + ls * p.n_hyps;\n"
        "    uint cmax = 0u;\n"
        "    for (uint h = tid; h < p.n_hyps; h += 256u) cmax = max(cmax, cn[h]);\n"
        "    cmax = simd_max(cmax);\n"
        "    if (li == 0u) s_u[sg] = cmax;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint best_cnt = 0u;\n"
        "    for (uint k = 0u; k < 8u; k++) best_cnt = max(best_cnt, s_u[k]);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (best_cnt == 0u) {\n"
        "        if (tid == 0u) st_flag(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    uint hmin = 0xFFFFFFFFu;\n"
        "    for (uint h = tid; h < p.n_hyps; h += 256u) {\n"
        "        if (cn[h] == best_cnt) hmin = min(hmin, h);\n"
        "    }\n"
        "    hmin = simd_min(hmin);\n"
        "    if (li == 0u) s_u[sg] = hmin;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint best_h = 0xFFFFFFFFu;\n"
        "        for (uint k = 0u; k < 8u; k++) best_h = min(best_h, s_u[k]);\n"
        "        float4 pl = float4(0.0f, 0.0f, 1.0f, 0.0f);\n"
        "        ground_hyp(P, n, p.seed, s, best_h, p.min_nz, pl);\n"
        "        tg_pl = pl;\n"
        "        tg_curv = 0.0f;\n"
        "        tg_ctl = 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint it = 0u; it < p.n_refine; it++) {\n"
        "        float4 pl = tg_pl;\n"
        "        float2 sx = float2(0.0f), sy = float2(0.0f), sz = float2(0.0f);\n"
        "        uint m = 0u;\n"
        "        for (uint i = tid; i < n; i += 256u) {\n"
        "            float x = P[i * 4u], y = P[i * 4u + 1u], z = P[i * 4u + 2u];\n"
        "            if (fabs(ground_res(pl, x, y, z)) <= tau) {\n"
        "                sx = df_add_f(sx, x); sy = df_add_f(sy, y); sz = df_add_f(sz, z);\n"
        "                m++;\n"
        "            }\n"
        "        }\n"
        "        sx = sg_df_sum(sx); sy = sg_df_sum(sy); sz = sg_df_sum(sz);\n"
        "        if (li == 0u) {\n"
        "            s_f[sg * 8u + 0u] = sx.x; s_f[sg * 8u + 1u] = sx.y;\n"
        "            s_f[sg * 8u + 2u] = sy.x; s_f[sg * 8u + 3u] = sy.y;\n"
        "            s_f[sg * 8u + 4u] = sz.x; s_f[sg * 8u + 5u] = sz.y;\n"
        "        }\n"
        "        uint mt = tg_sum_u(m, s_u, li, sg, tid);\n"
        "        if (mt < 3u) break;\n"
        "        if (tid == 0u) {\n"
        "            float2 ax = float2(0.0f), ay = float2(0.0f), az = float2(0.0f);\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                ax = df_add_df(ax, float2(s_f[k * 8u + 0u], s_f[k * 8u + 1u]));\n"
        "                ay = df_add_df(ay, float2(s_f[k * 8u + 2u], s_f[k * 8u + 3u]));\n"
        "                az = df_add_df(az, float2(s_f[k * 8u + 4u], s_f[k * 8u + 5u]));\n"
        "            }\n"
        "            float mf = float(mt);\n"
        "            tg_mean[0] = (ax.x + ax.y) / mf;\n"
        "            tg_mean[1] = (ay.x + ay.y) / mf;\n"
        "            tg_mean[2] = (az.x + az.y) / mf;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float mx = tg_mean[0], my = tg_mean[1], mz = tg_mean[2];\n"
        "        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c11 = 0.0f, c12 = 0.0f, c22 = 0.0f;\n"
        "        for (uint i = tid; i < n; i += 256u) {\n"
        "            float x = P[i * 4u], y = P[i * 4u + 1u], z = P[i * 4u + 2u];\n"
        "            if (fabs(ground_res(pl, x, y, z)) <= tau) {\n"
        "                float dx = x - mx, dy = y - my, dz = z - mz;\n"
        "                c00 = fma(dx, dx, c00); c01 = fma(dx, dy, c01); c02 = fma(dx, dz, c02);\n"
        "                c11 = fma(dy, dy, c11); c12 = fma(dy, dz, c12); c22 = fma(dz, dz, c22);\n"
        "            }\n"
        "        }\n"
        "        c00 = simd_sum(c00); c01 = simd_sum(c01); c02 = simd_sum(c02);\n"
        "        c11 = simd_sum(c11); c12 = simd_sum(c12); c22 = simd_sum(c22);\n"
        "        if (li == 0u) {\n"
        "            s_f[sg * 8u + 0u] = c00; s_f[sg * 8u + 1u] = c01; s_f[sg * 8u + 2u] = c02;\n"
        "            s_f[sg * 8u + 3u] = c11; s_f[sg * 8u + 4u] = c12; s_f[sg * 8u + 5u] = c22;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a11 = 0.0f, a12 = 0.0f, a22 = 0.0f;\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                a00 += s_f[k * 8u + 0u]; a01 += s_f[k * 8u + 1u]; a02 += s_f[k * 8u + 2u];\n"
        "                a11 += s_f[k * 8u + 3u]; a12 += s_f[k * 8u + 4u]; a22 += s_f[k * 8u + 5u];\n"
        "            }\n"
        "            float mf = float(mt);\n"
        "            a00 = a00 / mf; a01 = a01 / mf; a02 = a02 / mf;\n"
        "            a11 = a11 / mf; a12 = a12 / mf; a22 = a22 / mf;\n"
        "            if (!isfinite(a00) || !isfinite(a01) || !isfinite(a02) ||\n"
        "                !isfinite(a11) || !isfinite(a12) || !isfinite(a22)) {\n"
        "                st_flag(st, ST_RANGE);\n"
        "                tg_ctl = 1u;\n"
        "            } else {\n"
        "                float3 w;\n"
        "                float3 nv = sym3_eig_min(a00, a01, a02, a11, a12, a22, w);\n"
        "                float nx = nv.x, ny = nv.y, nz = nv.z;\n"
        "                if (nz < 0.0f || (nz == 0.0f && (ny < 0.0f || (ny == 0.0f && nx < 0.0f)))) {\n"
        "                    nx = -nx; ny = -ny; nz = -nz;\n"
        "                }\n"
        "                float d = -dot3f(nx, ny, nz, mx, my, mz);\n"
        "                if (!isfinite(d)) { st_flag(st, ST_RANGE); tg_ctl = 1u; }\n"
        "                tg_pl = float4(nx, ny, nz, d);\n"
        "                float l0 = w.x > 0.0f ? w.x : 0.0f;\n"
        "                float l1 = w.y > 0.0f ? w.y : 0.0f;\n"
        "                float l2 = w.z > 0.0f ? w.z : 0.0f;\n"
        "                float lmax = max(l0, max(l1, l2));\n"
        "                tg_curv = lmax > 0.0f ? (l0 / lmax) / ((l0 / lmax) + (l1 / lmax) + (l2 / lmax)) : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tg_ctl != 0u) return;\n"
        "    }\n"
        "    float4 pl = tg_pl;\n"
        "    uint inl = 0u;\n"
        "    float isc = 0.0f, iss = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    bool bad = false;\n"
        "    uint has_h = p.mask & 1u, has_l = p.mask & 2u, need_met = p.mask & 8u;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float hv = ground_res(pl, P[i * 4u], P[i * 4u + 1u], P[i * 4u + 2u]);\n"
        "        if (!isfinite(hv)) { bad = true; continue; }\n"
        "        uint g = fabs(hv) <= tau ? 1u : 0u;\n"
        "        if (g != 0u) { inl++; ssq_add_f(isc, iss, hv); }\n"
        "        if (has_h != 0u) height_out[s * n + i] = hv;\n"
        "        if (has_l != 0u) label_out[s * n + i] = g;\n"
        "        if (need_met != 0u) { ssq_add_f(sc, ss, hv); pk = max(pk, fabs(hv)); }\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_RANGE);\n"
        "    sg_ssq_merge(isc, iss);\n"
        "    pk = simd_max(pk);\n"
        "    sg_ssq_merge(sc, ss);\n"
        "    if (li == 0u) {\n"
        "        s_f[sg * 8u + 0u] = isc; s_f[sg * 8u + 1u] = iss;\n"
        "        s_f[sg * 8u + 2u] = sc; s_f[sg * 8u + 3u] = ss; s_f[sg * 8u + 4u] = pk;\n"
        "    }\n"
        "    uint it_total = tg_sum_u(inl, s_u, li, sg, tid);\n"
        "    if (tid == 0u) {\n"
        "        float fisc = 0.0f, fiss = 0.0f, fsc = 0.0f, fss = 0.0f, fpk = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            ssq_merge_f(fisc, fiss, s_f[k * 8u + 0u], s_f[k * 8u + 1u]);\n"
        "            ssq_merge_f(fsc, fss, s_f[k * 8u + 2u], s_f[k * 8u + 3u]);\n"
        "            fpk = max(fpk, s_f[k * 8u + 4u]);\n"
        "        }\n"
        "        float rms = (it_total > 0u && fisc > 0.0f) ? fisc * precise::sqrt(fiss / float(it_total)) : 0.0f;\n"
        "        if (!isfinite(rms)) st_flag(st, ST_RANGE);\n"
        "        plane_out[s * 4u + 0u] = pl.x;\n"
        "        plane_out[s * 4u + 1u] = pl.y;\n"
        "        plane_out[s * 4u + 2u] = pl.z;\n"
        "        plane_out[s * 4u + 3u] = pl.w;\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            diag_out[s * 4u + 0u] = float(it_total);\n"
        "            diag_out[s * 4u + 1u] = float(it_total) / float(n);\n"
        "            diag_out[s * 4u + 2u] = rms;\n"
        "            diag_out[s * 4u + 3u] = tg_curv;\n"
        "        }\n"
        "        if (need_met != 0u) {\n"
        "            met[ls * 5u + 0u] = float(it_total);\n"
        "            met[ls * 5u + 1u] = rms;\n"
        "            met[ls * 5u + 2u] = fsc;\n"
        "            met[ls * 5u + 3u] = fss;\n"
        "            met[ls * 5u + 4u] = fpk;\n"
        "        }\n"
        "        atomic_fetch_max_explicit(&st->max_iters, p.n_refine, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 2: PCA normals, SPFH and FPFH (one thread per point, 64 per group)\n"
        "// ===========================================================================\n"
        "\n"
        "kernel void k_fpfh_normals(device const float *pts [[buffer(0)]],\n"
        "                           device const uint *nbr [[buffer(1)]],\n"
        "                           device float *normal_out [[buffer(2)]],\n"
        "                           device float *diag_out [[buffer(3)]],\n"
        "                           device StatDev *st [[buffer(4)]],\n"
        "                           constant FpfhP &p [[buffer(5)]],\n"
        "                           uint gid [[thread_position_in_grid]],\n"
        "                           uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup uint sidx[64 * 65];\n"
        "    if (tid == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint i = p.p0 + gid;\n"
        "    if (i >= p.p1) return;\n"
        "    uint K = p.k, nl = p.n_points - 1u;\n"
        "    float px = pts[i * 4u], py = pts[i * 4u + 1u], pz = pts[i * 4u + 2u];\n"
        "    threadgroup uint *ix = sidx + tid * 65u;\n"
        "    ix[0] = i;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        uint v = min(nbr[i * K + k], nl), m = k + 1u;\n"
        "        while (m > 0u && ix[m - 1u] > v) { ix[m] = ix[m - 1u]; m--; }\n"
        "        ix[m] = v;\n"
        "    }\n"
        "    float sx = 0.0f, sy = 0.0f, sz = 0.0f;\n"
        "    for (uint k = 0u; k <= K; k++) {\n"
        "        uint j = ix[k];\n"
        "        sx = sx + pts[j * 4u]; sy = sy + pts[j * 4u + 1u]; sz = sz + pts[j * 4u + 2u];\n"
        "    }\n"
        "    float cntf = float(K + 1u);\n"
        "    float mx = sx / cntf, my = sy / cntf, mz = sz / cntf;\n"
        "    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a11 = 0.0f, a12 = 0.0f, a22 = 0.0f;\n"
        "    for (uint k = 0u; k <= K; k++) {\n"
        "        uint j = ix[k];\n"
        "        float dx = pts[j * 4u] - mx, dy = pts[j * 4u + 1u] - my, dz = pts[j * 4u + 2u] - mz;\n"
        "        a00 = fma(dx, dx, a00); a01 = fma(dx, dy, a01); a02 = fma(dx, dz, a02);\n"
        "        a11 = fma(dy, dy, a11); a12 = fma(dy, dz, a12); a22 = fma(dz, dz, a22);\n"
        "    }\n"
        "    a00 = a00 / cntf; a01 = a01 / cntf; a02 = a02 / cntf;\n"
        "    a11 = a11 / cntf; a12 = a12 / cntf; a22 = a22 / cntf;\n"
        "    if (!isfinite(a00) || !isfinite(a01) || !isfinite(a02) ||\n"
        "        !isfinite(a11) || !isfinite(a12) || !isfinite(a22)) {\n"
        "        st_flag(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float3 w;\n"
        "    float3 nv = sym3_eig_min(a00, a01, a02, a11, a12, a22, w);\n"
        "    float vd = dot3f(nv.x, nv.y, nv.z, p.vx - px, p.vy - py, p.vz - pz);\n"
        "    if (vd < 0.0f) nv = -nv;\n"
        "    float l0 = w.x > 0.0f ? w.x : 0.0f;\n"
        "    float l1 = w.y > 0.0f ? w.y : 0.0f;\n"
        "    float l2 = w.z > 0.0f ? w.z : 0.0f;\n"
        "    float lmax = max(l0, max(l1, l2));\n"
        "    normal_out[i * 4u + 0u] = nv.x;\n"
        "    normal_out[i * 4u + 1u] = nv.y;\n"
        "    normal_out[i * 4u + 2u] = nv.z;\n"
        "    normal_out[i * 4u + 3u] = lmax > 0.0f ? (l0 / lmax) / ((l0 / lmax) + (l1 / lmax) + (l2 / lmax)) : 0.0f;\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        diag_out[i * 4u + 0u] = w.x;\n"
        "        diag_out[i * 4u + 1u] = w.y;\n"
        "        diag_out[i * 4u + 2u] = w.z;\n"
        "    }\n"
        "}\n"
        "\n"
        "inline bool pair_bins(float3 p1, float3 n1, float3 p2, float3 n2,\n"
        "                      thread uint &b1, thread uint &b2, thread uint &b3) {\n"
        "    float dx = p2.x - p1.x, dy = p2.y - p1.y, dz = p2.z - p1.z;\n"
        "    float f4 = precise::sqrt(dot3f(dx, dy, dz, dx, dy, dz));\n"
        "    if (!(f4 > 0.0f)) return false;\n"
        "    float a1 = dot3f(n1.x, n1.y, n1.z, dx, dy, dz) / f4;\n"
        "    float a2 = dot3f(n2.x, n2.y, n2.z, dx, dy, dz) / f4;\n"
        "    float sx = n1.x, sy = n1.y, sz = n1.z;\n"
        "    float tx = n2.x, ty = n2.y, tz = n2.z;\n"
        "    float f3;\n"
        "    if (fabs(a1) < fabs(a2)) {\n"
        "        sx = n2.x; sy = n2.y; sz = n2.z;\n"
        "        tx = n1.x; ty = n1.y; tz = n1.z;\n"
        "        dx = -dx; dy = -dy; dz = -dz;\n"
        "        f3 = -a2;\n"
        "    } else {\n"
        "        f3 = a1;\n"
        "    }\n"
        "    float vx = fma(dy, sz, -(dz * sy));\n"
        "    float vy = fma(dz, sx, -(dx * sz));\n"
        "    float vz = fma(dx, sy, -(dy * sx));\n"
        "    float vn = precise::sqrt(dot3f(vx, vy, vz, vx, vy, vz));\n"
        "    if (!(vn > 0.0f)) return false;\n"
        "    vx = vx / vn; vy = vy / vn; vz = vz / vn;\n"
        "    float wx = fma(sy, vz, -(sz * vy));\n"
        "    float wy = fma(sz, vx, -(sx * vz));\n"
        "    float wz = fma(sx, vy, -(sy * vx));\n"
        "    float f2 = dot3f(vx, vy, vz, tx, ty, tz);\n"
        "    float f1 = atan2_det_f(dot3f(wx, wy, wz, tx, ty, tz), dot3f(sx, sy, sz, tx, ty, tz));\n"
        "    float t1 = ((f1 + PI_F) / (2.0f * PI_F)) * 11.0f;\n"
        "    float t2 = ((f2 + 1.0f) * 0.5f) * 11.0f;\n"
        "    float t3 = ((f3 + 1.0f) * 0.5f) * 11.0f;\n"
        "    int i1 = int(floor(t1)), i2 = int(floor(t2)), i3 = int(floor(t3));\n"
        "    i1 = i1 < 0 ? 0 : (i1 > 10 ? 10 : i1);\n"
        "    i2 = i2 < 0 ? 0 : (i2 > 10 ? 10 : i2);\n"
        "    i3 = i3 < 0 ? 0 : (i3 > 10 ? 10 : i3);\n"
        "    b1 = uint(i1); b2 = uint(i2) + 11u; b3 = uint(i3) + 22u;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "kernel void k_fpfh_spfh(device const float *pts [[buffer(0)]],\n"
        "                        device const uint *nbr [[buffer(1)]],\n"
        "                        device const float *normal [[buffer(2)]],\n"
        "                        device float *spfh [[buffer(3)]],\n"
        "                        device float *diag_out [[buffer(4)]],\n"
        "                        device StatDev *st [[buffer(5)]],\n"
        "                        constant FpfhP &p [[buffer(6)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup uint hist[64 * 33];\n"
        "    if (tid == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint i = p.p0 + gid;\n"
        "    if (i >= p.p1) return;\n"
        "    threadgroup uint *hh = hist + tid * 33u;\n"
        "    for (uint b = 0u; b < 33u; b++) hh[b] = 0u;\n"
        "    uint K = p.k, nl = p.n_points - 1u;\n"
        "    float3 pi = float3(pts[i * 4u], pts[i * 4u + 1u], pts[i * 4u + 2u]);\n"
        "    float3 ni = float3(normal[i * 4u], normal[i * 4u + 1u], normal[i * 4u + 2u]);\n"
        "    uint valid = 0u, skipped = 0u;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        uint j = min(nbr[i * K + k], nl);\n"
        "        uint b1 = 0u, b2 = 0u, b3 = 0u;\n"
        "        float3 pj = float3(pts[j * 4u], pts[j * 4u + 1u], pts[j * 4u + 2u]);\n"
        "        float3 nj = float3(normal[j * 4u], normal[j * 4u + 1u], normal[j * 4u + 2u]);\n"
        "        if (j == i || !pair_bins(pi, ni, pj, nj, b1, b2, b3)) { skipped++; continue; }\n"
        "        hh[b1]++; hh[b2]++; hh[b3]++;\n"
        "        valid++;\n"
        "    }\n"
        "    float inc = valid > 0u ? 100.0f / float(valid) : 0.0f;\n"
        "    for (uint b = 0u; b < 33u; b++) spfh[i * 33u + b] = float(hh[b]) * inc;\n"
        "    if ((p.mask & 1u) != 0u) diag_out[i * 4u + 3u] = float(valid);\n"
        "    if (skipped > 0u) atomic_fetch_add_explicit(&st->aux_count, skipped, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void k_fpfh_final(device const float *pts [[buffer(0)]],\n"
        "                         device const uint *nbr [[buffer(1)]],\n"
        "                         device const float *normal [[buffer(2)]],\n"
        "                         device const float *spfh [[buffer(3)]],\n"
        "                         device float *fpfh_out [[buffer(4)]],\n"
        "                         device float *met [[buffer(5)]],\n"
        "                         device StatDev *st [[buffer(6)]],\n"
        "                         constant FpfhP &p [[buffer(7)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint tgi [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint li [[thread_index_in_simdgroup]],\n"
        "                         uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup float acc[64 * 33];\n"
        "    threadgroup float s_m[2 * 5];\n"
        "    if (tid == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint i = p.p0 + gid;\n"
        "    bool active = i < p.p1;\n"
        "    float tot = 0.0f, aux = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    if (active) {\n"
        "        threadgroup float *h = acc + tid * 33u;\n"
        "        for (uint b = 0u; b < 33u; b++) h[b] = 0.0f;\n"
        "        uint K = p.k, nl = p.n_points - 1u;\n"
        "        float px = pts[i * 4u], py = pts[i * 4u + 1u], pz = pts[i * 4u + 2u];\n"
        "        uint valid = 0u;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            uint j = min(nbr[i * K + k], nl);\n"
        "            if (j == i) continue;\n"
        "            float dx = pts[j * 4u] - px, dy = pts[j * 4u + 1u] - py, dz = pts[j * 4u + 2u] - pz;\n"
        "            float d = precise::sqrt(dot3f(dx, dy, dz, dx, dy, dz));\n"
        "            if (!(d > 0.0f)) continue;\n"
        "            for (uint b = 0u; b < 33u; b++) h[b] = h[b] + spfh[j * 33u + b] / d;\n"
        "            valid++;\n"
        "        }\n"
        "        float vf = float(valid);\n"
        "        for (uint b = 0u; b < 33u; b++) {\n"
        "            float si = spfh[i * 33u + b];\n"
        "            h[b] = valid > 0u ? si + h[b] / vf : si;\n"
        "        }\n"
        "        for (uint g = 0u; g < 3u; g++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint b = 0u; b < 11u; b++) s = s + h[g * 11u + b];\n"
        "            if (s > 0.0f) {\n"
        "                for (uint b = 0u; b < 11u; b++) h[g * 11u + b] = (h[g * 11u + b] / s) * 100.0f;\n"
        "            }\n"
        "        }\n"
        "        bool bad = false;\n"
        "        for (uint b = 0u; b < 33u; b++) {\n"
        "            float v = h[b];\n"
        "            if (!isfinite(v)) { bad = true; v = 0.0f; }\n"
        "            fpfh_out[i * 33u + b] = v;\n"
        "            if ((p.mask & 2u) != 0u) { ssq_add_f(sc, ss, v); pk = max(pk, fabs(v)); }\n"
        "        }\n"
        "        if (bad) st_flag(st, ST_RANGE);\n"
        "        float curv = normal[i * 4u + 3u];\n"
        "        tot = curv;\n"
        "        aux = curv;\n"
        "    }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        tot = simd_sum(tot);\n"
        "        aux = simd_max(aux);\n"
        "        pk = simd_max(pk);\n"
        "        sg_ssq_merge(sc, ss);\n"
        "        if (li == 0u) {\n"
        "            s_m[sg * 5u + 0u] = tot; s_m[sg * 5u + 1u] = aux;\n"
        "            s_m[sg * 5u + 2u] = sc; s_m[sg * 5u + 3u] = ss; s_m[sg * 5u + 4u] = pk;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float fsc = s_m[2], fss = s_m[3];\n"
        "            ssq_merge_f(fsc, fss, s_m[7], s_m[8]);\n"
        "            met[tgi * 5u + 0u] = s_m[0] + s_m[5];\n"
        "            met[tgi * 5u + 1u] = max(s_m[1], s_m[6]);\n"
        "            met[tgi * 5u + 2u] = fsc;\n"
        "            met[tgi * 5u + 3u] = fss;\n"
        "            met[tgi * 5u + 4u] = max(s_m[4], s_m[9]);\n"
        "        }\n"
        "    }\n"
        "}\n";
}

static NSString *lidar_metal_source_part2(void)
{
    return @""
        "// ===========================================================================\n"
        "// Shared SE(3) helpers (poses live in threadgroup memory as row-major 3x4)\n"
        "// ===========================================================================\n"
        "\n"
        "inline void so3_coeffs_f(float th2, thread float &A, thread float &B, thread float &C) {\n"
        "    if (th2 < 1.0e-2f) {\n"
        "        A = 1.0f - th2 / 6.0f + th2 * th2 / 120.0f;\n"
        "        B = 0.5f - th2 / 24.0f + th2 * th2 / 720.0f;\n"
        "        C = 1.0f / 6.0f - th2 / 120.0f + th2 * th2 / 5040.0f;\n"
        "    } else {\n"
        "        float th = precise::sqrt(th2);\n"
        "        float s = sin(th), hs = sin(0.5f * th);\n"
        "        A = s / th;\n"
        "        B = 2.0f * (hs * hs) / th2;\n"
        "        C = (th - s) / (th2 * th);\n"
        "    }\n"
        "}\n"
        "\n"
        "inline void so3_rows(float3 w, float a, float b, thread float3 &e0, thread float3 &e1,\n"
        "                     thread float3 &e2) {\n"
        "    float th2 = dot(w, w);\n"
        "    e0 = float3(1.0f + b * (w.x * w.x - th2), -a * w.z + b * w.x * w.y, a * w.y + b * w.x * w.z);\n"
        "    e1 = float3(a * w.z + b * w.x * w.y, 1.0f + b * (w.y * w.y - th2), -a * w.x + b * w.y * w.z);\n"
        "    e2 = float3(-a * w.y + b * w.x * w.z, a * w.x + b * w.y * w.z, 1.0f + b * (w.z * w.z - th2));\n"
        "}\n"
        "\n"
        "inline void ortho_rows(thread float3 &r0, thread float3 &r1, thread float3 &r2) {\n"
        "    float n0 = precise::sqrt(dot(r0, r0));\n"
        "    if (n0 > 0.0f) r0 = r0 / n0;\n"
        "    r1 = r1 - dot(r0, r1) * r0;\n"
        "    float n1 = precise::sqrt(dot(r1, r1));\n"
        "    if (n1 > 0.0f) r1 = r1 / n1;\n"
        "    r2 = cross(r0, r1);\n"
        "}\n"
        "\n"
        "inline void pose_store(threadgroup float *tp, float3 r0, float3 r1, float3 r2, float3 t) {\n"
        "    tp[0] = r0.x; tp[1] = r0.y; tp[2] = r0.z; tp[3] = t.x;\n"
        "    tp[4] = r1.x; tp[5] = r1.y; tp[6] = r1.z; tp[7] = t.y;\n"
        "    tp[8] = r2.x; tp[9] = r2.y; tp[10] = r2.z; tp[11] = t.z;\n"
        "}\n"
        "\n"
        "inline void pose_init_tg(threadgroup float *tp, device const float *init, uint s, bool has) {\n"
        "    float3 r0 = float3(1.0f, 0.0f, 0.0f), r1 = float3(0.0f, 1.0f, 0.0f), r2 = float3(0.0f, 0.0f, 1.0f);\n"
        "    float3 t = float3(0.0f);\n"
        "    if (has) {\n"
        "        float3 w = float3(init[s * 6u], init[s * 6u + 1u], init[s * 6u + 2u]);\n"
        "        float A, B, C;\n"
        "        so3_coeffs_f(dot(w, w), A, B, C);\n"
        "        so3_rows(w, A, B, r0, r1, r2);\n"
        "        ortho_rows(r0, r1, r2);\n"
        "        t = float3(init[s * 6u + 3u], init[s * 6u + 4u], init[s * 6u + 5u]);\n"
        "    }\n"
        "    pose_store(tp, r0, r1, r2, t);\n"
        "}\n"
        "\n"
        "// T <- exp(xi) T with xi = (w, nu) in se(3).\n"
        "inline void se3_update_tg(threadgroup float *tp, float3 w, float3 nu) {\n"
        "    float A, B, C;\n"
        "    so3_coeffs_f(dot(w, w), A, B, C);\n"
        "    float3 e0, e1, e2, v0, v1, v2;\n"
        "    so3_rows(w, A, B, e0, e1, e2);\n"
        "    so3_rows(w, B, C, v0, v1, v2);\n"
        "    float3 r0 = float3(tp[0], tp[1], tp[2]);\n"
        "    float3 r1 = float3(tp[4], tp[5], tp[6]);\n"
        "    float3 r2 = float3(tp[8], tp[9], tp[10]);\n"
        "    float3 t = float3(tp[3], tp[7], tp[11]);\n"
        "    float3 n0 = e0.x * r0 + e0.y * r1 + e0.z * r2;\n"
        "    float3 n1 = e1.x * r0 + e1.y * r1 + e1.z * r2;\n"
        "    float3 n2 = e2.x * r0 + e2.y * r1 + e2.z * r2;\n"
        "    float3 tn = float3(dot(e0, t) + dot(v0, nu), dot(e1, t) + dot(v1, nu), dot(e2, t) + dot(v2, nu));\n"
        "    ortho_rows(n0, n1, n2);\n"
        "    pose_store(tp, n0, n1, n2, tn);\n"
        "}\n"
        "\n"
        "// Solves (H + lam diag H) x = -g (n x n, threadgroup scratch) by Cholesky.\n"
        "inline bool chol_solve_tg(threadgroup const float *H, threadgroup const float *g, float lam,\n"
        "                          uint n, threadgroup float *L, threadgroup float *x) {\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        for (uint j = 0u; j < n; j++) L[i * n + j] = H[i * n + j];\n"
        "        L[i * n + i] = H[i * n + i] * (1.0f + lam);\n"
        "    }\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        float d = L[j * n + j];\n"
        "        for (uint k = 0u; k < j; k++) d -= L[j * n + k] * L[j * n + k];\n"
        "        if (!(d > 0.0f) || !isfinite(d)) return false;\n"
        "        float ljj = precise::sqrt(d);\n"
        "        L[j * n + j] = ljj;\n"
        "        for (uint i = j + 1u; i < n; i++) {\n"
        "            float s = L[i * n + j];\n"
        "            for (uint k = 0u; k < j; k++) s -= L[i * n + k] * L[j * n + k];\n"
        "            L[i * n + j] = s / ljj;\n"
        "        }\n"
        "    }\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        float s = -g[i];\n"
        "        for (uint k = 0u; k < i; k++) s -= L[i * n + k] * x[k];\n"
        "        x[i] = s / L[i * n + i];\n"
        "    }\n"
        "    for (uint ii = n; ii > 0u; ii--) {\n"
        "        uint i = ii - 1u;\n"
        "        float s = x[i];\n"
        "        for (uint k = i + 1u; k < n; k++) s -= L[k * n + i] * x[k];\n"
        "        x[i] = s / L[i * n + i];\n"
        "    }\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        if (!isfinite(x[i])) return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "inline float3 sym_mul(float s00, float s01, float s02, float s11, float s12, float s22, float3 r) {\n"
        "    return float3(s00 * r.x + s01 * r.y + s02 * r.z,\n"
        "                  s01 * r.x + s11 * r.y + s12 * r.z,\n"
        "                  s02 * r.x + s12 * r.y + s22 * r.z);\n"
        "}\n"
        "\n"
        "// Per-thread Gauss-Newton accumulators for J = [-[q]x | I] and weight matrix c S.\n"
        "struct RegAcc {\n"
        "    float3 gr, gt, hd, ho, h0, h1, h2, sd, so;\n"
        "};\n"
        "\n"
        "inline void reg_acc_zero(thread RegAcc &a) {\n"
        "    a.gr = float3(0.0f); a.gt = float3(0.0f); a.hd = float3(0.0f); a.ho = float3(0.0f);\n"
        "    a.h0 = float3(0.0f); a.h1 = float3(0.0f); a.h2 = float3(0.0f);\n"
        "    a.sd = float3(0.0f); a.so = float3(0.0f);\n"
        "}\n"
        "\n"
        "inline void reg_acc_add(thread RegAcc &a, float c, float3 q, float3 u,\n"
        "                        float s00, float s01, float s02, float s11, float s12, float s22) {\n"
        "    a.gr += c * cross(q, u);\n"
        "    a.gt += c * u;\n"
        "    float3 a0 = float3(0.0f, -q.z, q.y);\n"
        "    float3 a1 = float3(q.z, 0.0f, -q.x);\n"
        "    float3 a2 = float3(-q.y, q.x, 0.0f);\n"
        "    float3 sa0 = sym_mul(s00, s01, s02, s11, s12, s22, a0);\n"
        "    float3 sa1 = sym_mul(s00, s01, s02, s11, s12, s22, a1);\n"
        "    float3 sa2 = sym_mul(s00, s01, s02, s11, s12, s22, a2);\n"
        "    a.hd += c * float3(dot(a0, sa0), dot(a1, sa1), dot(a2, sa2));\n"
        "    a.ho += c * float3(dot(a0, sa1), dot(a0, sa2), dot(a1, sa2));\n"
        "    a.h0 += c * sa0;\n"
        "    a.h1 += c * sa1;\n"
        "    a.h2 += c * sa2;\n"
        "    a.sd += c * float3(s00, s11, s22);\n"
        "    a.so += c * float3(s01, s02, s12);\n"
        "}\n"
        "\n"
        "// Reduces the 27 accumulator floats plus `extra` scalars across a 256-thread\n"
        "// group into red[0..31] (summed over simdgroups by thread 0).\n"
        "inline void reg_reduce(thread RegAcc &a, float x0, float x1, float x2, float x3,\n"
        "                       threadgroup float *red, uint li, uint sg, uint tid) {\n"
        "    float3 gr = simd_sum(a.gr), gt = simd_sum(a.gt), hd = simd_sum(a.hd), ho = simd_sum(a.ho);\n"
        "    float3 h0 = simd_sum(a.h0), h1 = simd_sum(a.h1), h2 = simd_sum(a.h2);\n"
        "    float3 sd = simd_sum(a.sd), so = simd_sum(a.so);\n"
        "    x0 = simd_sum(x0); x1 = simd_sum(x1); x2 = simd_sum(x2); x3 = simd_sum(x3);\n"
        "    if (li == 0u) {\n"
        "        threadgroup float *r = red + sg * 32u;\n"
        "        r[0] = gr.x; r[1] = gr.y; r[2] = gr.z; r[3] = gt.x; r[4] = gt.y; r[5] = gt.z;\n"
        "        r[6] = hd.x; r[7] = hd.y; r[8] = hd.z; r[9] = ho.x; r[10] = ho.y; r[11] = ho.z;\n"
        "        r[12] = h0.x; r[13] = h0.y; r[14] = h0.z; r[15] = h1.x; r[16] = h1.y; r[17] = h1.z;\n"
        "        r[18] = h2.x; r[19] = h2.y; r[20] = h2.z; r[21] = sd.x; r[22] = sd.y; r[23] = sd.z;\n"
        "        r[24] = so.x; r[25] = so.y; r[26] = so.z;\n"
        "        r[27] = x0; r[28] = x1; r[29] = x2; r[30] = x3;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        for (uint k = 1u; k < 8u; k++) {\n"
        "            for (uint e = 0u; e < 31u; e++) red[e] += red[k * 32u + e];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "inline void reg_build(threadgroup const float *r, threadgroup float *H, threadgroup float *g) {\n"
        "    for (uint e = 0u; e < 6u; e++) g[e] = r[e];\n"
        "    H[0] = r[6]; H[7] = r[7]; H[14] = r[8];\n"
        "    H[1] = r[9]; H[6] = r[9]; H[2] = r[10]; H[12] = r[10]; H[8] = r[11]; H[13] = r[11];\n"
        "    for (uint l = 0u; l < 3u; l++) {\n"
        "        H[0 * 6u + 3u + l] = r[12u + l]; H[(3u + l) * 6u + 0u] = r[12u + l];\n"
        "        H[1 * 6u + 3u + l] = r[15u + l]; H[(3u + l) * 6u + 1u] = r[15u + l];\n"
        "        H[2 * 6u + 3u + l] = r[18u + l]; H[(3u + l) * 6u + 2u] = r[18u + l];\n"
        "    }\n"
        "    H[21] = r[21]; H[28] = r[22]; H[35] = r[23];\n"
        "    H[22] = r[24]; H[27] = r[24]; H[23] = r[25]; H[33] = r[25]; H[29] = r[26]; H[34] = r[26];\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 3: NDT (one 256-thread threadgroup per scan)\n"
        "// ===========================================================================\n"
        "\n"
        "kernel void k_ndt(device const float *pts [[buffer(0)]],\n"
        "                  device const float *vox [[buffer(1)]],\n"
        "                  device const float *init [[buffer(2)]],\n"
        "                  device float *pose_out [[buffer(3)]],\n"
        "                  device float *diag_out [[buffer(4)]],\n"
        "                  device float *met [[buffer(5)]],\n"
        "                  device StatDev *st [[buffer(6)]],\n"
        "                  constant NdtP &p [[buffer(7)]],\n"
        "                  uint tgi [[threadgroup_position_in_grid]],\n"
        "                  uint tid [[thread_index_in_threadgroup]],\n"
        "                  uint li [[thread_index_in_simdgroup]],\n"
        "                  uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup float tp[12];\n"
        "    threadgroup float red[8 * 32];\n"
        "    threadgroup float H[36], g[6], L[36], x[6];\n"
        "    threadgroup float tg_f[4];\n"
        "    threadgroup uint tg_u[4];\n"
        "    if (tid == 0u) {\n"
        "        tg_skip = st_get(st);\n"
        "        pose_init_tg(tp, init, p.s0 + tgi, (p.mask & 1u) != 0u);\n"
        "        tg_u[0] = 0u; tg_u[1] = 0u; tg_u[2] = 0u; tg_u[3] = 0u;\n"
        "        tg_f[0] = 0.0f; tg_f[1] = 0.0f; tg_f[2] = 0.0f; tg_f[3] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint s = p.s0 + tgi, n = p.n_points;\n"
        "    device const float *P = pts + s * n * 4u;\n"
        "    float d1 = p.d1, d2 = p.d2;\n"
        "    float lam = p.damping;\n"
        "    bool bad = false;\n"
        "    for (uint it = 0u; it < p.n_iters; it++) {\n"
        "        float3 r0 = float3(tp[0], tp[1], tp[2]);\n"
        "        float3 r1 = float3(tp[4], tp[5], tp[6]);\n"
        "        float3 r2 = float3(tp[8], tp[9], tp[10]);\n"
        "        float3 t = float3(tp[3], tp[7], tp[11]);\n"
        "        RegAcc a;\n"
        "        reg_acc_zero(a);\n"
        "        float score = 0.0f, matched = 0.0f;\n"
        "        for (uint i = tid; i < n; i += 256u) {\n"
        "            float3 pp = float3(P[i * 4u], P[i * 4u + 1u], P[i * 4u + 2u]);\n"
        "            float3 q = float3(dot(r0, pp) + t.x, dot(r1, pp) + t.y, dot(r2, pp) + t.z);\n"
        "            float fx = (q.x - p.ox) / p.vs, fy = (q.y - p.oy) / p.vs, fz = (q.z - p.oz) / p.vs;\n"
        "            if (!(fx >= 0.0f && fx < float(p.gx) && fy >= 0.0f && fy < float(p.gy) &&\n"
        "                  fz >= 0.0f && fz < float(p.gz))) continue;\n"
        "            uint ix = min(uint(fx), p.gx - 1u), iy = min(uint(fy), p.gy - 1u), iz = min(uint(fz), p.gz - 1u);\n"
        "            device const float *v = vox + ((iz * p.gy + iy) * p.gx + ix) * 12u;\n"
        "            if (v[3] == 0.0f) continue;\n"
        "            float s00 = v[4], s01 = v[5], s02 = v[6], s11 = v[7], s12 = v[8], s22 = v[9];\n"
        "            float3 r = q - float3(v[0], v[1], v[2]);\n"
        "            float3 u = sym_mul(s00, s01, s02, s11, s12, s22, r);\n"
        "            float m = dot(r, u);\n"
        "            if (!isfinite(m)) continue;\n"
        "            float ex = -0.5f * d2 * m;\n"
        "            if (ex > 80.0f) { bad = true; continue; }\n"
        "            if (ex < -87.0f) continue;\n"
        "            float e = exp(ex);\n"
        "            score -= d1 * e;\n"
        "            matched += 1.0f;\n"
        "            reg_acc_add(a, d1 * d2 * e, q, u, s00, s01, s02, s11, s12, s22);\n"
        "        }\n"
        "        reg_reduce(a, score, matched, 0.0f, 0.0f, red, li, sg, tid);\n"
        "        if (tid == 0u) {\n"
        "            tg_f[0] = red[27];\n"
        "            tg_f[1] = red[28];\n"
        "            tg_u[1] = it + 1u;\n"
        "            if (red[28] < 6.0f) {\n"
        "                tg_u[0] = 1u;\n"
        "            } else {\n"
        "                reg_build(red, H, g);\n"
        "                if (!chol_solve_tg(H, g, lam, 6u, L, x)) {\n"
        "                    tg_u[0] = 1u;\n"
        "                } else {\n"
        "                    float stp = precise::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] +\n"
        "                                     x[3] * x[3] + x[4] * x[4] + x[5] * x[5]);\n"
        "                    tg_f[2] = stp;\n"
        "                    se3_update_tg(tp, float3(x[0], x[1], x[2]), float3(x[3], x[4], x[5]));\n"
        "                    if (p.tol > 0.0f && stp < p.tol) { tg_u[0] = 1u; tg_u[2] = 1u; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tg_u[0] != 0u) break;\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_RANGE);\n"
        "    if (tid == 0u) {\n"
        "        float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "        bool okp = true;\n"
        "        for (uint k = 0u; k < 12u; k++) {\n"
        "            float v = tp[k];\n"
        "            if (!isfinite(v)) okp = false;\n"
        "            pose_out[s * 12u + k] = v;\n"
        "            ssq_add_f(sc, ss, v);\n"
        "            pk = max(pk, fabs(v));\n"
        "        }\n"
        "        if (!okp || !isfinite(tg_f[0]) || !isfinite(tg_f[2])) st_flag(st, ST_RANGE);\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            diag_out[s * 4u + 0u] = tg_f[0];\n"
        "            diag_out[s * 4u + 1u] = tg_f[1];\n"
        "            diag_out[s * 4u + 2u] = float(tg_u[1]);\n"
        "            diag_out[s * 4u + 3u] = tg_f[2];\n"
        "        }\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            met[tgi * 5u + 0u] = tg_f[0];\n"
        "            met[tgi * 5u + 1u] = tg_f[2];\n"
        "            met[tgi * 5u + 2u] = sc;\n"
        "            met[tgi * 5u + 3u] = ss;\n"
        "            met[tgi * 5u + 4u] = pk;\n"
        "        }\n"
        "        atomic_fetch_max_explicit(&st->max_iters, tg_u[1], memory_order_relaxed);\n"
        "        if (tg_u[2] != 0u) atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 4: GICP Levenberg-Marquardt (one 256-thread threadgroup per scan)\n"
        "// ===========================================================================\n"
        "\n"
        "// Inverse of M = C_B + R C_A R^T + eps I for pair j (R given by its rows).\n"
        "inline bool gicp_w(device const float *cova, device const float *covb, uint j,\n"
        "                   bool has_a, bool has_b, float3 r0, float3 r1, float3 r2, float eps,\n"
        "                   thread float &w00, thread float &w01, thread float &w02,\n"
        "                   thread float &w11, thread float &w12, thread float &w22) {\n"
        "    float m00 = 1.0f, m01 = 0.0f, m02 = 0.0f, m11 = 1.0f, m12 = 0.0f, m22 = 1.0f;\n"
        "    if (has_b) {\n"
        "        m00 = covb[j * 6u]; m01 = covb[j * 6u + 1u]; m02 = covb[j * 6u + 2u];\n"
        "        m11 = covb[j * 6u + 3u]; m12 = covb[j * 6u + 4u]; m22 = covb[j * 6u + 5u];\n"
        "    }\n"
        "    if (has_a) {\n"
        "        float c00 = cova[j * 6u], c01 = cova[j * 6u + 1u], c02 = cova[j * 6u + 2u];\n"
        "        float c11 = cova[j * 6u + 3u], c12 = cova[j * 6u + 4u], c22 = cova[j * 6u + 5u];\n"
        "        float3 k0 = float3(c00, c01, c02), k1 = float3(c01, c11, c12), k2 = float3(c02, c12, c22);\n"
        "        float3 rc0 = r0.x * k0 + r0.y * k1 + r0.z * k2;\n"
        "        float3 rc1 = r1.x * k0 + r1.y * k1 + r1.z * k2;\n"
        "        float3 rc2 = r2.x * k0 + r2.y * k1 + r2.z * k2;\n"
        "        m00 += dot(rc0, r0); m01 += dot(rc0, r1); m02 += dot(rc0, r2);\n"
        "        m11 += dot(rc1, r1); m12 += dot(rc1, r2); m22 += dot(rc2, r2);\n"
        "    }\n"
        "    m00 += eps; m11 += eps; m22 += eps;\n"
        "    float i00 = m11 * m22 - m12 * m12, i01 = m02 * m12 - m01 * m22, i02 = m01 * m12 - m02 * m11;\n"
        "    float i11 = m00 * m22 - m02 * m02, i12 = m01 * m02 - m00 * m12, i22 = m00 * m11 - m01 * m01;\n"
        "    float det = m00 * i00 + m01 * i01 + m02 * i02;\n"
        "    if (!(det >= F_FLT_MIN) || !isfinite(det)) return false;\n"
        "    w00 = i00 / det; w01 = i01 / det; w02 = i02 / det;\n"
        "    w11 = i11 / det; w12 = i12 / det; w22 = i22 / det;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "inline float gicp_rho(uint robust, float e2, float kk, thread float &wt) {\n"
        "    float e = precise::sqrt(e2);\n"
        "    if (robust == 1u) {\n"
        "        if (e <= kk) { wt = 1.0f; return 0.5f * e2; }\n"
        "        wt = kk / e;\n"
        "        return kk * (e - 0.5f * kk);\n"
        "    }\n"
        "    if (robust == 2u) {\n"
        "        if (e <= kk) {\n"
        "            float r = e / kk;\n"
        "            float u = r * r;\n"
        "            float z = 1.0f - u;\n"
        "            wt = z * z;\n"
        "            return 0.5f * e2 * (1.0f - u + (u * u) / 3.0f);\n"
        "        }\n"
        "        wt = 0.0f;\n"
        "        return (kk / 6.0f) * kk;\n"
        "    }\n"
        "    wt = 1.0f;\n"
        "    return 0.5f * e2;\n"
        "}\n"
        "\n"
        "// The accept test compares the trial cost with covariances frozen at the\n"
        "// best rotation against the best cost, so every Levenberg-Marquardt step is\n"
        "// judged on the objective its gradient describes.\n"
        "kernel void k_gicp(device const float *src [[buffer(0)]],\n"
        "                   device const float *tgt [[buffer(1)]],\n"
        "                   device const float *cova [[buffer(2)]],\n"
        "                   device const float *covb [[buffer(3)]],\n"
        "                   device const float *init [[buffer(4)]],\n"
        "                   device float *pose_out [[buffer(5)]],\n"
        "                   device float *diag_out [[buffer(6)]],\n"
        "                   device float *met [[buffer(7)]],\n"
        "                   device StatDev *st [[buffer(8)]],\n"
        "                   constant GicpP &p [[buffer(9)]],\n"
        "                   uint tgi [[threadgroup_position_in_grid]],\n"
        "                   uint tid [[thread_index_in_threadgroup]],\n"
        "                   uint li [[thread_index_in_simdgroup]],\n"
        "                   uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup float tp[12], tb[12];\n"
        "    threadgroup float red[8 * 32];\n"
        "    threadgroup float Hb[36], gb[6], L[36], x[6];\n"
        "    threadgroup float tg_f[8];\n"
        "    threadgroup uint tg_u[8];\n"
        "    threadgroup float2 cst[8], csd[8];\n"
        "    threadgroup float2 cost_best;\n"
        "    if (tid == 0u) {\n"
        "        tg_skip = st_get(st);\n"
        "        cost_best = float2(0.0f);\n"
        "        pose_init_tg(tp, init, p.s0 + tgi, (p.mask & 4u) != 0u);\n"
        "        for (uint k = 0u; k < 12u; k++) tb[k] = tp[k];\n"
        "        for (uint k = 0u; k < 8u; k++) { tg_u[k] = 0u; tg_f[k] = 0.0f; }\n"
        "        tg_f[3] = p.lambda0;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint s = p.s0 + tgi, n = p.n_pairs;\n"
        "    uint base = s * n;\n"
        "    float kk = p.k;\n"
        "    bool has_a = (p.mask & 1u) != 0u, has_b = (p.mask & 2u) != 0u;\n"
        "    for (uint it = 0u; it < p.n_iters; it++) {\n"
        "        float3 r0 = float3(tp[0], tp[1], tp[2]);\n"
        "        float3 r1 = float3(tp[4], tp[5], tp[6]);\n"
        "        float3 r2 = float3(tp[8], tp[9], tp[10]);\n"
        "        float3 t = float3(tp[3], tp[7], tp[11]);\n"
        "        float3 b0 = float3(tb[0], tb[1], tb[2]);\n"
        "        float3 b1 = float3(tb[4], tb[5], tb[6]);\n"
        "        float3 b2 = float3(tb[8], tb[9], tb[10]);\n"
        "        bool frozen = has_a && tg_u[3] != 0u;\n"
        "        RegAcc a;\n"
        "        reg_acc_zero(a);\n"
        "        float2 cost = float2(0.0f), cdec = float2(0.0f);\n"
        "        float e2s = 0.0f, used = 0.0f;\n"
        "        for (uint i = tid; i < n; i += 256u) {\n"
        "            uint j = base + i;\n"
        "            float3 ps = float3(src[j * 4u], src[j * 4u + 1u], src[j * 4u + 2u]);\n"
        "            float3 qt = float3(tgt[j * 4u], tgt[j * 4u + 1u], tgt[j * 4u + 2u]);\n"
        "            float3 q = float3(dot(r0, ps) + t.x, dot(r1, ps) + t.y, dot(r2, ps) + t.z);\n"
        "            float3 r = q - qt;\n"
        "            float w00, w01, w02, w11, w12, w22;\n"
        "            if (!gicp_w(cova, covb, j, has_a, has_b, r0, r1, r2, p.eps, w00, w01, w02, w11, w12, w22)) continue;\n"
        "            float3 u = sym_mul(w00, w01, w02, w11, w12, w22, r);\n"
        "            float e2 = dot(r, u);\n"
        "            if (!isfinite(e2)) continue;\n"
        "            e2 = e2 < 0.0f ? 0.0f : e2;\n"
        "            float wt;\n"
        "            float rho = gicp_rho(p.robust, e2, kk, wt);\n"
        "            if (frozen) {\n"
        "                float v00, v01, v02, v11, v12, v22, wb;\n"
        "                if (gicp_w(cova, covb, j, has_a, has_b, b0, b1, b2, p.eps, v00, v01, v02, v11, v12, v22)) {\n"
        "                    float eb = dot(r, sym_mul(v00, v01, v02, v11, v12, v22, r));\n"
        "                    if (isfinite(eb)) cdec = df_add_f(cdec, gicp_rho(p.robust, eb < 0.0f ? 0.0f : eb, kk, wb));\n"
        "                }\n"
        "            } else {\n"
        "                cdec = df_add_f(cdec, rho);\n"
        "            }\n"
        "            cost = df_add_f(cost, rho);\n"
        "            e2s += e2;\n"
        "            used += 1.0f;\n"
        "            if (wt > 0.0f) reg_acc_add(a, wt, q, u, w00, w01, w02, w11, w12, w22);\n"
        "        }\n"
        "        cost = sg_df_sum(cost);\n"
        "        cdec = sg_df_sum(cdec);\n"
        "        if (li == 0u) { cst[sg] = cost; csd[sg] = cdec; }\n"
        "        reg_reduce(a, 0.0f, e2s, used, 0.0f, red, li, sg, tid);\n"
        "        if (tid == 0u) {\n"
        "            float2 c = float2(0.0f), cd = float2(0.0f);\n"
        "            for (uint k = 0u; k < 8u; k++) { c = df_add_df(c, cst[k]); cd = df_add_df(cd, csd[k]); }\n"
        "            float lmb = tg_f[3];\n"
        "            tg_u[1] = it + 1u;\n"
        "            if (tg_u[3] == 0u || (cd.x - cost_best.x) + (cd.y - cost_best.y) <= 0.0f) {\n"
        "                cost_best = c;\n"
        "                tg_f[0] = c.x + c.y; tg_f[1] = red[28]; tg_f[2] = red[29];\n"
        "                for (uint k = 0u; k < 12u; k++) tb[k] = tp[k];\n"
        "                reg_build(red, Hb, gb);\n"
        "                tg_u[3] = 1u;\n"
        "                tg_u[4] += 1u;\n"
        "                lmb = max(lmb / 3.0f, 1.0e-12f);\n"
        "                if (it > 0u && p.tol > 0.0f && tg_f[4] < p.tol) { tg_u[0] = 1u; tg_u[2] = 1u; }\n"
        "            } else {\n"
        "                lmb = min(lmb * 4.0f, 1.0e12f);\n"
        "            }\n"
        "            tg_f[3] = lmb;\n"
        "            if (tg_u[0] == 0u) {\n"
        "                if (it + 1u == p.n_iters || tg_f[2] < 3.0f) {\n"
        "                    tg_u[0] = 1u;\n"
        "                } else if (!chol_solve_tg(Hb, gb, lmb, 6u, L, x)) {\n"
        "                    tg_u[0] = 1u;\n"
        "                } else {\n"
        "                    tg_f[4] = precise::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] +\n"
        "                                            x[3] * x[3] + x[4] * x[4] + x[5] * x[5]);\n"
        "                    for (uint k = 0u; k < 12u; k++) tp[k] = tb[k];\n"
        "                    se3_update_tg(tp, float3(x[0], x[1], x[2]), float3(x[3], x[4], x[5]));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tg_u[0] != 0u) break;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "        bool okp = true;\n"
        "        for (uint k = 0u; k < 12u; k++) {\n"
        "            float v = tb[k];\n"
        "            if (!isfinite(v)) okp = false;\n"
        "            pose_out[s * 12u + k] = v;\n"
        "            ssq_add_f(sc, ss, v);\n"
        "            pk = max(pk, fabs(v));\n"
        "        }\n"
        "        float rms = tg_f[2] > 0.0f ? precise::sqrt(tg_f[1] / tg_f[2]) : 0.0f;\n"
        "        if (!okp || !isfinite(tg_f[0]) || !isfinite(rms)) st_flag(st, ST_RANGE);\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            diag_out[s * 4u + 0u] = tg_f[0];\n"
        "            diag_out[s * 4u + 1u] = rms;\n"
        "            diag_out[s * 4u + 2u] = float(tg_u[1]);\n"
        "            diag_out[s * 4u + 3u] = float(tg_u[4]);\n"
        "        }\n"
        "        if ((p.mask & 16u) != 0u) {\n"
        "            met[tgi * 5u + 0u] = tg_f[0];\n"
        "            met[tgi * 5u + 1u] = rms;\n"
        "            met[tgi * 5u + 2u] = sc;\n"
        "            met[tgi * 5u + 3u] = ss;\n"
        "            met[tgi * 5u + 4u] = pk;\n"
        "        }\n"
        "        atomic_fetch_max_explicit(&st->max_iters, tg_u[1], memory_order_relaxed);\n"
        "        if (tg_u[2] != 0u) atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n";
}

static NSString *lidar_metal_source_part3(void)
{
    return @""
        "// ===========================================================================\n"
        "// PILLAR 5: PointPillars BEV (index-ordered rank, prefix, scatter, encode)\n"
        "// ===========================================================================\n"
        "\n"
        "inline uint pil_cell(constant PilP &p, float x, float y, float z) {\n"
        "    if (!(z >= p.z_min && z <= p.z_max)) return DROP;\n"
        "    float fx = (x - p.x_min) / p.size;\n"
        "    float fy = (y - p.y_min) / p.size;\n"
        "    if (!(fx >= 0.0f && fx < float(p.W) && fy >= 0.0f && fy < float(p.H))) return DROP;\n"
        "    uint cx = min(uint(fx), p.W - 1u), cy = min(uint(fy), p.H - 1u);\n"
        "    return cy * p.W + cx;\n"
        "}\n"
        "\n"
        "// One simdgroup per scan walks the points in index order, 32 at a time, so\n"
        "// each kept point's rank inside its pillar equals its rank by index.\n"
        "kernel void k_pil_rank(device const float *pts [[buffer(0)]],\n"
        "                       device uint *cnt [[buffer(1)]],\n"
        "                       device uint *pinfo [[buffer(2)]],\n"
        "                       device uint *prank [[buffer(3)]],\n"
        "                       device StatDev *st [[buffer(4)]],\n"
        "                       constant PilP &p [[buffer(5)]],\n"
        "                       uint tgi [[threadgroup_position_in_grid]],\n"
        "                       uint li [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (li == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint ls = tgi, s = p.s0 + ls, N = p.n_points, HW = p.W * p.H;\n"
        "    device uint *cn = cnt + ls * HW;\n"
        "    device const float *P = pts + s * N * 4u;\n"
        "    uint dropped = 0u;\n"
        "    for (uint base = 0u; base < N; base += 32u) {\n"
        "        uint i = base + li;\n"
        "        bool valid = i < N;\n"
        "        uint cell = DROP;\n"
        "        if (valid) cell = pil_cell(p, P[i * 4u], P[i * 4u + 1u], P[i * 4u + 2u]);\n"
        "        uint r = 0u, tot = 0u;\n"
        "        for (ushort j = 0; j < 32; j++) {\n"
        "            uint o = simd_shuffle(cell, j);\n"
        "            if (o == cell) { tot++; if (j < li) r++; }\n"
        "        }\n"
        "        uint bc = 0u;\n"
        "        if (cell != DROP) bc = cn[cell];\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (cell != DROP && r == 0u) cn[cell] = bc + tot;\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        bool kept = cell != DROP && (bc + r) < p.cap;\n"
        "        if (valid) {\n"
        "            pinfo[ls * N + i] = kept ? cell : DROP;\n"
        "            prank[ls * N + i] = bc + r;\n"
        "            if (!kept) dropped++;\n"
        "        }\n"
        "    }\n"
        "    dropped = simd_sum(dropped);\n"
        "    if (li == 0u && dropped > 0u) {\n"
        "        atomic_fetch_add_explicit(&st->aux_count, dropped, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Exclusive prefix of min(count, cap) over the pillars of each scan.\n"
        "kernel void k_pil_scan(device const uint *cnt [[buffer(0)]],\n"
        "                       device uint *off [[buffer(1)]],\n"
        "                       device StatDev *st [[buffer(2)]],\n"
        "                       constant PilP &p [[buffer(3)]],\n"
        "                       uint tgi [[threadgroup_position_in_grid]],\n"
        "                       uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup uint part[256];\n"
        "    if (tid == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint ls = tgi, HW = p.W * p.H;\n"
        "    device const uint *cn = cnt + ls * HW;\n"
        "    device uint *of = off + ls * (HW + 1u);\n"
        "    uint per = (HW + 255u) / 256u;\n"
        "    uint c0 = min(HW, tid * per), c1 = min(HW, c0 + per);\n"
        "    uint local = 0u;\n"
        "    for (uint c = c0; c < c1; c++) local += min(cn[c], p.cap);\n"
        "    part[tid] = local;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint run = 0u;\n"
        "        for (uint k = 0u; k < 256u; k++) { uint v = part[k]; part[k] = run; run += v; }\n"
        "        of[HW] = run;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint run = part[tid];\n"
        "    for (uint c = c0; c < c1; c++) { of[c] = run; run += min(cn[c], p.cap); }\n"
        "}\n"
        "\n"
        "kernel void k_pil_scatter(device const uint *pinfo [[buffer(0)]],\n"
        "                          device const uint *prank [[buffer(1)]],\n"
        "                          device const uint *off [[buffer(2)]],\n"
        "                          device uint *list [[buffer(3)]],\n"
        "                          device StatDev *st [[buffer(4)]],\n"
        "                          constant PilP &p [[buffer(5)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint N = p.n_points, HW = p.W * p.H;\n"
        "    if (gid >= (p.s1 - p.s0) * N) return;\n"
        "    uint cell = pinfo[gid];\n"
        "    if (cell == DROP) return;\n"
        "    uint ls = gid / N, i = gid % N;\n"
        "    list[ls * N + off[ls * (HW + 1u) + cell] + prank[gid]] = i;\n"
        "}\n"
        "\n"
        "// Thread per (pillar, channel, scan): centroid in index order, fused\n"
        "// linear + BatchNorm + ReLU, max-pool, dense write.\n"
        "kernel void k_pil_encode(device const float *pts [[buffer(0)]],\n"
        "                         device const float *wt [[buffer(1)]],\n"
        "                         device const float *bn [[buffer(2)]],\n"
        "                         device const uint *off [[buffer(3)]],\n"
        "                         device const uint *list [[buffer(4)]],\n"
        "                         device float *bev [[buffer(5)]],\n"
        "                         device uint *count_out [[buffer(6)]],\n"
        "                         device float *feat_out [[buffer(7)]],\n"
        "                         device float *met [[buffer(8)]],\n"
        "                         device StatDev *st [[buffer(9)]],\n"
        "                         constant PilP &p [[buffer(10)]],\n"
        "                         uint3 tgp [[threadgroup_position_in_grid]],\n"
        "                         uint3 ntg [[threadgroups_per_grid]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint li [[thread_index_in_simdgroup]],\n"
        "                         uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup float s_m[8 * 5];\n"
        "    if (tid == 0u) tg_skip = st_get(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint ls = tgp.z, s = p.s0 + ls, c = tgp.y;\n"
        "    uint N = p.n_points, HW = p.W * p.H;\n"
        "    uint hw = tgp.x * 256u + tid;\n"
        "    float v = 0.0f;\n"
        "    uint nk = 0u;\n"
        "    bool bad = false;\n"
        "    if (hw < HW) {\n"
        "        uint o0 = off[ls * (HW + 1u) + hw];\n"
        "        nk = off[ls * (HW + 1u) + hw + 1u] - o0;\n"
        "        if (nk > 0u) {\n"
        "            device const uint *lst = list + ls * N + o0;\n"
        "            device const float *P = pts + s * N * 4u;\n"
        "            float sx = 0.0f, sy = 0.0f, sz = 0.0f;\n"
        "            for (uint k = 0u; k < nk; k++) {\n"
        "                uint i = lst[k];\n"
        "                sx = sx + P[i * 4u]; sy = sy + P[i * 4u + 1u]; sz = sz + P[i * 4u + 2u];\n"
        "            }\n"
        "            float nf = float(nk);\n"
        "            float cx = sx / nf, cy = sy / nf, cz = sz / nf;\n"
        "            float xp = fma(float(hw % p.W) + 0.5f, p.size, p.x_min);\n"
        "            float yp = fma(float(hw / p.W) + 0.5f, p.size, p.y_min);\n"
        "            float sf = bn[c * 5u + 1u] / precise::sqrt(bn[c * 5u + 4u] + p.eps);\n"
        "            float w0 = wt[c * 9u + 0u] * sf, w1 = wt[c * 9u + 1u] * sf, w2 = wt[c * 9u + 2u] * sf;\n"
        "            float w3 = wt[c * 9u + 3u] * sf, w4 = wt[c * 9u + 4u] * sf, w5 = wt[c * 9u + 5u] * sf;\n"
        "            float w6 = wt[c * 9u + 6u] * sf, w7 = wt[c * 9u + 7u] * sf, w8 = wt[c * 9u + 8u] * sf;\n"
        "            float b = fma(bn[c * 5u] - bn[c * 5u + 3u], sf, bn[c * 5u + 2u]);\n"
        "            bool wf = (c == 0u) && ((p.mask & 2u) != 0u);\n"
        "            for (uint k = 0u; k < nk; k++) {\n"
        "                uint i = lst[k];\n"
        "                float x = P[i * 4u], y = P[i * 4u + 1u], z = P[i * 4u + 2u], it = P[i * 4u + 3u];\n"
        "                float f4 = x - cx, f5 = y - cy, f6 = z - cz, f7 = x - xp, f8 = y - yp;\n"
        "                float a = b;\n"
        "                a = fma(w0, x, a); a = fma(w1, y, a); a = fma(w2, z, a);\n"
        "                a = fma(w3, it, a); a = fma(w4, f4, a); a = fma(w5, f5, a);\n"
        "                a = fma(w6, f6, a); a = fma(w7, f7, a); a = fma(w8, f8, a);\n"
        "                if (!isfinite(a)) { bad = true; continue; }\n"
        "                a = a > 0.0f ? a : 0.0f;\n"
        "                if (a > v) v = a;\n"
        "                if (wf) {\n"
        "                    device float *fr = feat_out + (s * N + i) * 9u;\n"
        "                    fr[0] = x; fr[1] = y; fr[2] = z; fr[3] = it; fr[4] = f4;\n"
        "                    fr[5] = f5; fr[6] = f6; fr[7] = f7; fr[8] = f8;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        bev[(s * p.C + c) * HW + hw] = v;\n"
        "        if (c == 0u && (p.mask & 1u) != 0u) count_out[s * HW + hw] = nk;\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_RANGE);\n"
        "    if ((p.mask & 4u) != 0u) {\n"
        "        float tot = (c == 0u) ? float(nk) : 0.0f;\n"
        "        float aux = tot;\n"
        "        float sc = 0.0f, ss = 0.0f, pk = v;\n"
        "        if (v != 0.0f) ssq_add_f(sc, ss, v);\n"
        "        tot = simd_sum(tot);\n"
        "        aux = simd_max(aux);\n"
        "        pk = simd_max(pk);\n"
        "        sg_ssq_merge(sc, ss);\n"
        "        if (li == 0u) {\n"
        "            s_m[sg * 5u + 0u] = tot; s_m[sg * 5u + 1u] = aux;\n"
        "            s_m[sg * 5u + 2u] = sc; s_m[sg * 5u + 3u] = ss; s_m[sg * 5u + 4u] = pk;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float ft = 0.0f, fa = 0.0f, fsc = 0.0f, fss = 0.0f, fp = 0.0f;\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                ft += s_m[k * 5u + 0u];\n"
        "                fa = max(fa, s_m[k * 5u + 1u]);\n"
        "                ssq_merge_f(fsc, fss, s_m[k * 5u + 2u], s_m[k * 5u + 3u]);\n"
        "                fp = max(fp, s_m[k * 5u + 4u]);\n"
        "            }\n"
        "            uint slot = (tgp.z * ntg.y + tgp.y) * ntg.x + tgp.x;\n"
        "            met[slot * 5u + 0u] = ft;\n"
        "            met[slot * 5u + 1u] = fa;\n"
        "            met[slot * 5u + 2u] = fsc;\n"
        "            met[slot * 5u + 3u] = fss;\n"
        "            met[slot * 5u + 4u] = fp;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 6: Full-waveform Gaussian LM (one simdgroup per pulse, 4 per group)\n"
        "// ===========================================================================\n"
        "\n"
        "inline float wave_smooth(device const float *y, uint S, uint t) {\n"
        "    uint a = t > 0u ? t - 1u : 0u, c = t + 1u < S ? t + 1u : S - 1u;\n"
        "    return 0.25f * y[a] + 0.5f * y[t] + 0.25f * y[c];\n"
        "}\n"
        "\n"
        "inline uint wave_pidx(uint i, uint j, uint nn) {\n"
        "    return i * nn - (i * (i - 1u)) / 2u + (j - i);\n"
        "}\n"
        "\n"
        "kernel void k_wave(device const float *wave [[buffer(0)]],\n"
        "                   device const float *init [[buffer(1)]],\n"
        "                   device float *out [[buffer(2)]],\n"
        "                   device float *diag_out [[buffer(3)]],\n"
        "                   device float *met [[buffer(4)]],\n"
        "                   device StatDev *st [[buffer(5)]],\n"
        "                   constant WaveP &p [[buffer(6)]],\n"
        "                   uint tgi [[threadgroup_position_in_grid]],\n"
        "                   uint tid [[thread_index_in_threadgroup]],\n"
        "                   uint li [[thread_index_in_simdgroup]],\n"
        "                   uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup uchar2 pairs[105];\n"
        "    threadgroup float work[4 * 1024];\n"
        "    threadgroup float Hc[4 * 105], Hbest[4 * 105];\n"
        "    threadgroup float Hm[4 * 169], Lm[4 * 169];\n"
        "    threadgroup float gv[4 * 13], xv[4 * 13];\n"
        "    threadgroup float thb[4 * 13], tht[4 * 13];\n"
        "    threadgroup uint ctl[4];\n"
        "    const uint S = p.S, K = p.K, np = 1u + 3u * K, nn = np + 1u;\n"
        "    const uint npairs = nn * (nn + 1u) / 2u;\n"
        "    if (tid == 0u) {\n"
        "        tg_skip = st_get(st);\n"
        "        uint q = 0u;\n"
        "        for (uint i = 0u; i < nn; i++) {\n"
        "            for (uint j = i; j < nn; j++) { pairs[q] = uchar2(uchar(i), uchar(j)); q++; }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint g = p.i0 + tgi * 4u + sg;\n"
        "    if (g >= p.i1) return;\n"
        "    threadgroup float *wk = work + sg * 1024u;\n"
        "    threadgroup float *hc = Hc + sg * 105u;\n"
        "    threadgroup float *hb = Hbest + sg * 105u;\n"
        "    threadgroup float *hm = Hm + sg * 169u;\n"
        "    threadgroup float *lm = Lm + sg * 169u;\n"
        "    threadgroup float *gg = gv + sg * 13u;\n"
        "    threadgroup float *xx = xv + sg * 13u;\n"
        "    threadgroup float *tb = thb + sg * 13u;\n"
        "    threadgroup float *tt = tht + sg * 13u;\n"
        "    device const float *y = wave + g * S;\n"
        "    const float sig_min = p.sig_min;\n"
        "    if ((p.mask & 1u) != 0u) {\n"
        "        if (li == 0u) {\n"
        "            for (uint a = 0u; a < np; a++) tt[a] = init[g * np + a];\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                if (tt[3u + 3u * k] < sig_min) tt[3u + 3u * k] = sig_min;\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        if (li == 0u) {\n"
        "            float h = 0.25f * y[0] + 0.25f * y[1] + 0.25f * y[2] + 0.25f * y[3];\n"
        "            float tl = 0.25f * y[S - 4u] + 0.25f * y[S - 3u] + 0.25f * y[S - 2u] + 0.25f * y[S - 1u];\n"
        "            tt[0] = h < tl ? h : tl;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float b0 = tt[0];\n"
        "        for (uint t = li; t < S; t += 32u) wk[t] = y[t] - b0;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float cv = -INFINITY;\n"
        "            uint ci = DROP;\n"
        "            for (uint t = li; t < S; t += 32u) {\n"
        "                if (t == 0u || t + 1u >= S) continue;\n"
        "                float sm = wave_smooth(y, S, t);\n"
        "                if (!(sm > wave_smooth(y, S, t - 1u) && sm >= wave_smooth(y, S, t + 1u))) continue;\n"
        "                bool taken = false;\n"
        "                for (uint q = 0u; q < k; q++) taken = taken || (tt[2u + 3u * q] == float(t));\n"
        "                if (taken) continue;\n"
        "                float v = sm - b0;\n"
        "                if (v > cv) { cv = v; ci = t; }\n"
        "            }\n"
        "            float cmax = simd_max(cv);\n"
        "            uint imin = simd_min(cv == cmax ? ci : DROP);\n"
        "            if (imin == DROP) {\n"
        "                float bv = -INFINITY;\n"
        "                uint bi = DROP;\n"
        "                for (uint t = li; t < S; t += 32u) {\n"
        "                    if (wk[t] > bv) { bv = wk[t]; bi = t; }\n"
        "                }\n"
        "                float vmax = simd_max(bv);\n"
        "                imin = simd_min(bv == vmax ? bi : DROP);\n"
        "            }\n"
        "            if (imin == DROP) imin = 0u;\n"
        "            float rv = wk[imin];\n"
        "            float A = rv > 1.0e-6f ? rv : 1.0e-6f;\n"
        "            float mu = float(imin);\n"
        "            float sg0 = p.sig0;\n"
        "            if (li == 0u) { tt[1u + 3u * k] = A; tt[2u + 3u * k] = mu; tt[3u + 3u * k] = sg0; }\n"
        "            for (uint t = li; t < S; t += 32u) {\n"
        "                float u = (float(t) - mu) / sg0;\n"
        "                float q = u * u;\n"
        "                float e = q > 200.0f ? 0.0f : exp(-0.5f * q);\n"
        "                wk[t] = fma(-A, e, wk[t]);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float lam = p.lambda0, costb = INFINITY;\n"
        "    uint have = 0u, conv = 0u, iters = 0u;\n"
        "    for (uint it = 0u; it < p.n_iters; it++) {\n"
        "        bool ok = isfinite(tt[0]);\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float A = tt[1u + 3u * k], mu = tt[2u + 3u * k], sgv = tt[3u + 3u * k];\n"
        "            if (!isfinite(A) || !isfinite(mu) || !isfinite(sgv) || !(A > 0.0f) || !(sgv >= sig_min)) ok = false;\n"
        "        }\n"
        "        if (ok) {\n"
        "            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
        "            for (uint base = 0u; base < S; base += 32u) {\n"
        "                uint t = base + li;\n"
        "                threadgroup float *row = wk + li * 16u;\n"
        "                if (t < S) {\n"
        "                    float tf = float(t);\n"
        "                    float m = tt[0];\n"
        "                    row[0] = 1.0f;\n"
        "                    for (uint k = 0u; k < K; k++) {\n"
        "                        float A = tt[1u + 3u * k], mu = tt[2u + 3u * k], sgv = tt[3u + 3u * k];\n"
        "                        float u = (tf - mu) / sgv;\n"
        "                        float q = u * u;\n"
        "                        float e = q > 200.0f ? 0.0f : exp(-0.5f * q);\n"
        "                        float ae = A * e;\n"
        "                        m = fma(A, e, m);\n"
        "                        row[1u + 3u * k] = e;\n"
        "                        row[2u + 3u * k] = (ae * u) / sgv;\n"
        "                        row[3u + 3u * k] = (ae * q) / sgv;\n"
        "                    }\n"
        "                    row[np] = m - y[t];\n"
        "                } else {\n"
        "                    for (uint cc = 0u; cc < nn; cc++) row[cc] = 0.0f;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint q0 = li, q1 = li + 32u, q2 = li + 64u, q3 = li + 96u;\n"
        "                if (q0 < npairs) { uchar2 ij = pairs[q0]; for (uint l = 0u; l < 32u; l++) a0 = fma(wk[l * 16u + ij.x], wk[l * 16u + ij.y], a0); }\n"
        "                if (q1 < npairs) { uchar2 ij = pairs[q1]; for (uint l = 0u; l < 32u; l++) a1 = fma(wk[l * 16u + ij.x], wk[l * 16u + ij.y], a1); }\n"
        "                if (q2 < npairs) { uchar2 ij = pairs[q2]; for (uint l = 0u; l < 32u; l++) a2 = fma(wk[l * 16u + ij.x], wk[l * 16u + ij.y], a2); }\n"
        "                if (q3 < npairs) { uchar2 ij = pairs[q3]; for (uint l = 0u; l < 32u; l++) a3 = fma(wk[l * 16u + ij.x], wk[l * 16u + ij.y], a3); }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (li < npairs) hc[li] = a0;\n"
        "            if (li + 32u < npairs) hc[li + 32u] = a1;\n"
        "            if (li + 64u < npairs) hc[li + 64u] = a2;\n"
        "            if (li + 96u < npairs) hc[li + 96u] = a3;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint stop = 0u;\n"
        "        if (li == 0u) {\n"
        "            iters = it + 1u;\n"
        "            float cost = ok ? hc[wave_pidx(np, np, nn)] : INFINITY;\n"
        "            if (ok && isfinite(cost) && (have == 0u || cost <= costb)) {\n"
        "                float prev = costb;\n"
        "                costb = cost;\n"
        "                for (uint a = 0u; a < np; a++) tb[a] = tt[a];\n"
        "                for (uint q = 0u; q < npairs; q++) hb[q] = hc[q];\n"
        "                lam = max(lam / 3.0f, 1.0e-12f);\n"
        "                if (have != 0u && p.tol > 0.0f && (costb == 0.0f || (prev - costb) < p.tol * prev)) {\n"
        "                    conv = 1u;\n"
        "                    stop = 1u;\n"
        "                }\n"
        "                have = 1u;\n"
        "            } else {\n"
        "                lam = min(lam * 4.0f, 1.0e12f);\n"
        "            }\n"
        "            if (stop == 0u) {\n"
        "                if (it + 1u == p.n_iters || have == 0u) {\n"
        "                    stop = 1u;\n"
        "                } else {\n"
        "                    for (uint i = 0u; i < np; i++) {\n"
        "                        for (uint j = i; j < np; j++) {\n"
        "                            float hv = hb[wave_pidx(i, j, nn)];\n"
        "                            hm[i * np + j] = hv;\n"
        "                            hm[j * np + i] = hv;\n"
        "                        }\n"
        "                        gg[i] = hb[wave_pidx(i, np, nn)];\n"
        "                    }\n"
        "                    if (!chol_solve_tg(hm, gg, lam, np, lm, xx)) {\n"
        "                        stop = 1u;\n"
        "                    } else {\n"
        "                        for (uint a = 0u; a < np; a++) tt[a] = tb[a] + xx[a];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            ctl[sg] = stop;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ctl[sg] != 0u) break;\n"
        "    }\n"
        "    if (li == 0u) {\n"
        "        if (have == 0u) {\n"
        "            st_flag(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        for (uint a = 1u; a < K; a++) {\n"
        "            for (uint b = a; b > 0u; b--) {\n"
        "                uint e1 = 1u + 3u * (b - 1u), e2 = 1u + 3u * b;\n"
        "                if (tb[e2 + 1u] < tb[e1 + 1u]) {\n"
        "                    float t0 = tb[e1], t1 = tb[e1 + 1u], t2 = tb[e1 + 2u];\n"
        "                    tb[e1] = tb[e2]; tb[e1 + 1u] = tb[e2 + 1u]; tb[e1 + 2u] = tb[e2 + 2u];\n"
        "                    tb[e2] = t0; tb[e2 + 1u] = t1; tb[e2 + 2u] = t2;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float area = 0.0f;\n"
        "        for (uint k = 0u; k < K; k++) area += tb[1u + 3u * k] * tb[3u + 3u * k] * 2.50662827463100050242f;\n"
        "        float rms = precise::sqrt(costb / float(S));\n"
        "        float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "        bool okv = isfinite(area) && isfinite(rms);\n"
        "        for (uint a = 0u; a < np; a++) {\n"
        "            float v = tb[a];\n"
        "            if (!isfinite(v)) okv = false;\n"
        "            out[g * np + a] = v;\n"
        "            ssq_add_f(sc, ss, v);\n"
        "            pk = max(pk, fabs(v));\n"
        "        }\n"
        "        if (!okv) st_flag(st, ST_RANGE);\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            float darea = 0.0f;\n"
        "            for (uint t = 0u; t < S; t++) darea += y[t] - tb[0];\n"
        "            if (!isfinite(darea)) st_flag(st, ST_RANGE);\n"
        "            diag_out[g * 4u + 0u] = rms;\n"
        "            diag_out[g * 4u + 1u] = float(iters);\n"
        "            diag_out[g * 4u + 2u] = area;\n"
        "            diag_out[g * 4u + 3u] = darea;\n"
        "        }\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            uint slot = g - p.i0;\n"
        "            met[slot * 5u + 0u] = area;\n"
        "            met[slot * 5u + 1u] = rms;\n"
        "            met[slot * 5u + 2u] = sc;\n"
        "            met[slot * 5u + 3u] = ss;\n"
        "            met[slot * 5u + 4u] = pk;\n"
        "        }\n"
        "        atomic_fetch_max_explicit(&st->max_iters, iters, memory_order_relaxed);\n"
        "        if (conv != 0u) atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached Compute Pipeline State Table (MTLMathModeSafe)
// ---------------------------------------------------------------------------

enum {
    PSO_ZERO_U32 = 0,
    PSO_REDUCE_MET,
    PSO_WRITE_SUMMARY,
    PSO_CHECK_F32,
    PSO_CHECK_VOX,
    PSO_CHECK_IDX,
    PSO_CHECK_BN,
    PSO_CHECK_WAVE_INIT,
    PSO_GROUND_SCORE,
    PSO_GROUND_REFINE,
    PSO_FPFH_NORMALS,
    PSO_FPFH_SPFH,
    PSO_FPFH_FINAL,
    PSO_NDT,
    PSO_GICP,
    PSO_PIL_RANK,
    PSO_PIL_SCAN,
    PSO_PIL_SCATTER,
    PSO_PIL_ENCODE,
    PSO_WAVE,
    PSO_COUNT
};

static const char *const k_lidar_fn_names[PSO_COUNT] = {
    "k_zero_u32",      "k_reduce_met",      "k_write_summary",
    "k_check_f32",     "k_check_vox",       "k_check_idx",
    "k_check_bn",      "k_check_wave_init", "k_ground_score",
    "k_ground_refine", "k_fpfh_normals",    "k_fpfh_spfh",
    "k_fpfh_final",    "k_ndt",             "k_gicp",
    "k_pil_rank",      "k_pil_scan",        "k_pil_scatter",
    "k_pil_encode",    "k_wave",
};

@interface BmLidarPsoCache : NSObject {
  @public
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLComputePipelineState> pso[PSO_COUNT];
}
@end
@implementation BmLidarPsoCache
@end

static pthread_mutex_t g_lidar_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<BmLidarPsoCache *> *g_lidar_caches;

static BmLidarPsoCache *lidar_get_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_lidar_cache_mu);
    if (g_lidar_caches == nil) g_lidar_caches = [NSMutableArray new];
    for (BmLidarPsoCache *c in g_lidar_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_lidar_cache_mu);
            return c;
        }
    }
    pthread_mutex_unlock(&g_lidar_cache_mu);

    NSString *src = [NSString stringWithFormat:@"%@\n%@\n%@",
                                               lidar_metal_source_part1(),
                                               lidar_metal_source_part2(),
                                               lidar_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err ? err.localizedDescription.UTF8String
                    : "Failed to compile lidar Metal library");
        return nil;
    }
    BmLidarPsoCache *nc = [BmLidarPsoCache new];
    nc->dev = dev;
    for (int i = 0; i < PSO_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_lidar_fn_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            char buf[128];
            snprintf(buf, sizeof buf, "Missing Metal kernel %s",
                     k_lidar_fn_names[i]);
            set_msg(msg, msz, buf);
            return nil;
        }
        nc->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (nc->pso[i] == nil) {
            set_msg(msg, msz,
                    err ? err.localizedDescription.UTF8String
                        : "Failed to create lidar PSO");
            return nil;
        }
    }
    pthread_mutex_lock(&g_lidar_cache_mu);
    for (BmLidarPsoCache *c in g_lidar_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_lidar_cache_mu);
            return c;
        }
    }
    [g_lidar_caches addObject:nc];
    pthread_mutex_unlock(&g_lidar_cache_mu);
    return nc;
}

// Fixed-stride kernels assume their exact threadgroup width; refuse rather
// than clamp.
static inline int pso_fits(id<MTLComputePipelineState> ps, uint32_t tg)
{
    if (ps == nil) return 0;
    if (ps.threadExecutionWidth != 32u) return 0;
    return ps.maxTotalThreadsPerThreadgroup >= tg;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

@interface BmLidarScratchSlot : NSObject {
  @public
    id<MTLSharedEvent> ev;
    uint64_t ev_val;
    id<MTLBuffer> st_buf;
    id<MTLBuffer> bufs[LIDAR_SCRATCH_BUFS];
    size_t caps[LIDAR_SCRATCH_BUFS];
    int shared[LIDAR_SCRATCH_BUFS];
}
@end
@implementation BmLidarScratchSlot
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
            if (bm_cpu_now_ns() - t0 > LIDAR_GPU_SPIN_TIMEOUT_NS) return 0;
            struct timespec ts = {0, 10000};
            nanosleep(&ts, NULL);
        }
    }
    return 1;
}

static BmLidarScratchSlot *pool_acquire(id<MTLDevice> dev,
                                        NSMutableArray<BmLidarScratchSlot *> *pool,
                                        pthread_mutex_t *mu)
{
    pthread_mutex_lock(mu);
    for (NSUInteger i = 0; i < pool.count; i++) {
        BmLidarScratchSlot *s = pool[i];
        if (s->ev.signaledValue >= s->ev_val) {
            [pool removeObjectAtIndex:i];
            pthread_mutex_unlock(mu);
            return s;
        }
    }
    pthread_mutex_unlock(mu);
    BmLidarScratchSlot *ns = [BmLidarScratchSlot new];
    ns->ev = [dev newSharedEvent];
    if (ns->ev == nil) return nil;
    ns->ev_val = 0ull;
    ns->st_buf = [dev newBufferWithLength:sizeof(LidarStatHost)
                                  options:MTLResourceStorageModeShared];
    if (ns->st_buf == nil) return nil;
    return ns;
}

static void pool_release(BmLidarScratchSlot *slot,
                         NSMutableArray<BmLidarScratchSlot *> *pool,
                         pthread_mutex_t *mu)
{
    if (slot == nil) return;
    pthread_mutex_lock(mu);
    [pool addObject:slot];
    for (NSUInteger i = pool.count; i > 0 && pool.count > LIDAR_POOL_KEEP;) {
        i--;
        BmLidarScratchSlot *s = pool[i];
        if (s->ev.signaledValue >= s->ev_val) [pool removeObjectAtIndex:i];
    }
    pthread_mutex_unlock(mu);
}

// Allocates every scratch buffer (bit i of shared_mask -> CPU-visible) before
// any encoder opens. Each buffer stays <= UINT32_MAX and the sum <= 4 GiB.
static bm_status sc_prepare(id<MTLDevice> dev, BmLidarScratchSlot *slot,
                            const size_t *needs, uint32_t count,
                            uint32_t shared_mask)
{
    if (count > LIDAR_SCRATCH_BUFS) return BM_ERR_ARG;
    size_t total = sizeof(LidarStatHost);
    for (uint32_t i = 0u; i < count; i++) {
        if (needs[i] > (size_t)UINT32_MAX) return BM_ERR_MEMORY;
        if (needs[i] > LIDAR_SCRATCH_MAX_TOTAL - total) return BM_ERR_MEMORY;
        total += needs[i];
    }
    for (uint32_t i = 0u; i < count; i++) {
        size_t req = needs[i] > 0u ? needs[i] : 64u;
        int want_shared = (shared_mask >> i) & 1u;
        if (slot->bufs[i] == nil || slot->caps[i] < req ||
            slot->shared[i] != want_shared) {
            size_t alloc_sz = (req + 255u) & ~(size_t)255u;
            if (alloc_sz > (size_t)UINT32_MAX) alloc_sz = req;
            MTLResourceOptions o = want_shared ? MTLResourceStorageModeShared
                                               : MTLResourceStorageModePrivate;
            id<MTLBuffer> nb = [dev newBufferWithLength:alloc_sz options:o];
            if (nb == nil) return BM_ERR_MEMORY;
            slot->bufs[i] = nb;
            slot->caps[i] = alloc_sz;
            slot->shared[i] = want_shared;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shape-Keyed Adaptive DVFS-Ramp HETERO Calibration (32-slot EMA + solo probe)
// ---------------------------------------------------------------------------

#define LIDAR_HETERO_SLOTS 32u

typedef struct lidar_hetero_entry {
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
    uint32_t burst; // GPU-alone probe calls still to run back to back
    int alone_mode; // 0 = split, 1 = gpu_alone, 2 = cpu_alone
} lidar_hetero_entry;

struct bm_gpu_lidar {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    BmLidarPsoCache *cache;
    bm_lidar_mode mode;
    pthread_mutex_t pool_lock;
    pthread_mutex_t cal_lock;
    NSMutableArray<BmLidarScratchSlot *> *pool;
    float split_override; // read and written only under cal_lock
    lidar_hetero_entry htab[LIDAR_HETERO_SLOTS];
    uint32_t hnext;
    // The last HETERO call, recorded once its command buffers report GPU
    // timestamps (they lag the shared-event signal by tens of microseconds).
    id<MTLCommandBuffer> pend_cb[3];
    uint32_t pend_ncb;
    int pend_valid;
    int pend_probe;
    uint64_t pend_key;
    uint32_t pend_g, pend_c;
    uint64_t pend_c_ns, pend_wall;
};

static inline uint64_t lidar_hetero_key(uint32_t pillar, uint32_t a, uint32_t b,
                                        uint32_t c)
{
    uint64_t k = ((uint64_t)pillar << 56) ^ ((uint64_t)a << 32) ^
                 ((uint64_t)b << 12) ^ (uint64_t)c;
    return k == 0ull ? 1ull : k;
}

static lidar_hetero_entry *hetero_find_locked(bm_gpu_lidar *ctx, uint64_t key)
{
    for (uint32_t i = 0u; i < LIDAR_HETERO_SLOTS; i++) {
        if (ctx->htab[i].used && ctx->htab[i].key == key) return &ctx->htab[i];
    }
    uint32_t slot = LIDAR_HETERO_SLOTS;
    for (uint32_t i = 0u; i < LIDAR_HETERO_SLOTS; i++) {
        if (!ctx->htab[i].used) {
            slot = i;
            break;
        }
    }
    if (slot == LIDAR_HETERO_SLOTS) slot = ctx->hnext++ % LIDAR_HETERO_SLOTS;
    memset(&ctx->htab[slot], 0, sizeof ctx->htab[slot]);
    ctx->htab[slot].used = 1u;
    ctx->htab[slot].key = key;
    ctx->htab[slot].gpu_frac = 0.78;
    return &ctx->htab[slot];
}

static double hetero_choose_frac(bm_gpu_lidar *ctx, uint64_t key,
                                 int *probe_kind_out)
{
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f && ov < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        *probe_kind_out = 0;
        return (double)ov;
    }
    lidar_hetero_entry *e = hetero_find_locked(ctx, key);
    uint32_t call = e->calls++;
    double frac = e->gpu_frac;
    int probe = 0;
    if (e->burst > 0u) {
        // A GPU-alone probe runs several calls back to back so the GPU clock
        // ramps to the level a GPU-alone run would hold; the last one counts.
        e->burst--;
        pthread_mutex_unlock(&ctx->cal_lock);
        *probe_kind_out = 1;
        return 1.0;
    }
    if (call == 0u) {
        // Call 0 warms the Metal pipeline and the CPU pool together.
        frac = 0.75;
    } else if (call == 1u) {
        // Call 1 keeps >= 65% on the GPU to ramp its DVFS while the CPU tail
        // measures the warm CPU rate.
        frac = e->gpu_frac;
        if (frac < 0.65) frac = 0.65;
        if (frac > 0.92) frac = 0.92;
    } else if (call == 2u) {
        // Call 2 probes the warm GPU alone right after call 1.
        frac = 1.0;
        probe = 1;
        e->burst = LIDAR_HETERO_GPU_BURST - 1u;
    } else if (call == 3u) {
        // Call 3 runs the calibrated split.
        frac = e->gpu_frac;
    } else if (call == 4u && e->gpu_rate > 0.0 &&
               e->cpu_rate >= 2.0 * e->gpu_rate && e->gpu_frac <= 0.35) {
        // Call 4 probes the CPU alone only when the CPU clearly dominates.
        frac = 0.0;
        probe = 2;
    } else {
        uint32_t tk = ++e->tick;
        if (e->gpu_solo_ns <= 0.0 && e->gpu_frac >= 0.50 && e->alone_mode != 2) {
            // The GPU-alone time is unknown or went stale with a DVFS snap:
            // measure it again before trusting the split.
            frac = 1.0;
            probe = 1;
            e->burst = LIDAR_HETERO_GPU_BURST - 1u;
        } else if (tk % LIDAR_HETERO_WINDOW == 0u) {
            frac = e->gpu_frac;
            if (frac < LIDAR_HETERO_MIN_FRAC) frac = LIDAR_HETERO_MIN_FRAC;
            if (frac > LIDAR_HETERO_MAX_FRAC) frac = LIDAR_HETERO_MAX_FRAC;
        } else if (tk % LIDAR_HETERO_WINDOW == LIDAR_HETERO_ALONE_TICK &&
                   (e->gpu_frac >= 0.50 || e->alone_mode == 1)) {
            frac = 1.0;
            probe = 1;
            if (e->alone_mode != 1) e->burst = LIDAR_HETERO_GPU_BURST - 1u;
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

// Records one call: gpu_exec_ns is the GPU's own execution time (command
// buffer GPUStartTime..GPUEndTime), c_ns the CPU share's time, and wall_ns the
// whole call. Rates come from the first two, solo / split comparisons from the
// wall times, so a GPU that waits on a slower CPU tail is never mistaken for a
// slow GPU.
static void hetero_record_locked(bm_gpu_lidar *ctx, uint64_t key,
                                 int probe_kind, uint32_t g_items,
                                 uint64_t gpu_exec_ns, uint32_t c_items,
                                 uint64_t c_ns, uint64_t wall_ns)
{
    if (ctx->split_override > 0.0f && ctx->split_override < 1.0f) return;
    lidar_hetero_entry *e = hetero_find_locked(ctx, key);
    int snapped = 0;
    if (g_items > 0u && gpu_exec_ns > 0ull) {
        double r = (double)g_items / (double)gpu_exec_ns;
        if (e->gpu_rate <= 0.0 || probe_kind == 1 || e->calls <= 2u ||
            r > e->gpu_rate * LIDAR_HETERO_SNAP_RATIO ||
            e->gpu_rate > r * LIDAR_HETERO_SNAP_RATIO) {
            if (e->gpu_rate > 0.0 && r > e->gpu_rate * LIDAR_HETERO_SNAP_RATIO) {
                snapped = 1;
            }
            e->gpu_rate = r;
        } else {
            e->gpu_rate = LIDAR_HETERO_RATE_ALPHA * r +
                          (1.0 - LIDAR_HETERO_RATE_ALPHA) * e->gpu_rate;
        }
    }
    if (c_items > 0u && c_ns > 0ull) {
        double r = (double)c_items / (double)c_ns;
        if (e->cpu_rate <= 0.0 || e->calls <= 4u ||
            r > e->cpu_rate * LIDAR_HETERO_SNAP_RATIO ||
            e->cpu_rate > r * LIDAR_HETERO_SNAP_RATIO) {
            e->cpu_rate = r;
        } else {
            e->cpu_rate = LIDAR_HETERO_RATE_ALPHA * r +
                          (1.0 - LIDAR_HETERO_RATE_ALPHA) * e->cpu_rate;
        }
    }
    const double w = (double)wall_ns;
    if (g_items > 0u && c_items > 0u && wall_ns > 0ull) {
        if (e->split_ns <= 0.0 || e->calls <= 4u || snapped ||
            w > e->split_ns * LIDAR_HETERO_SNAP_RATIO ||
            e->split_ns > w * LIDAR_HETERO_SNAP_RATIO) {
            e->split_ns = w;
        } else {
            e->split_ns = LIDAR_HETERO_RATE_ALPHA * w +
                          (1.0 - LIDAR_HETERO_RATE_ALPHA) * e->split_ns;
        }
        // An upward DVFS snap makes the GPU-alone time from a colder clock
        // stale.
        if (snapped) e->gpu_solo_ns = 0.0;
    } else if (g_items > 0u && c_items == 0u && wall_ns > 0ull) {
        e->gpu_solo_ns = (e->gpu_solo_ns <= 0.0 || probe_kind == 1)
                             ? w
                             : (LIDAR_HETERO_RATE_ALPHA * w +
                                (1.0 - LIDAR_HETERO_RATE_ALPHA) * e->gpu_solo_ns);
    } else if (c_items > 0u && g_items == 0u && wall_ns > 0ull) {
        e->cpu_solo_ns = (e->cpu_solo_ns <= 0.0 || probe_kind == 2)
                             ? w
                             : (LIDAR_HETERO_RATE_ALPHA * w +
                                (1.0 - LIDAR_HETERO_RATE_ALPHA) * e->cpu_solo_ns);
    }
    if (e->gpu_rate > 0.0 && e->cpu_rate > 0.0) {
        double opt = e->gpu_rate / (e->gpu_rate + e->cpu_rate);
        if (opt < LIDAR_HETERO_MIN_FRAC) opt = LIDAR_HETERO_MIN_FRAC;
        if (opt > LIDAR_HETERO_MAX_FRAC) opt = LIDAR_HETERO_MAX_FRAC;
        if (e->calls <= 4u || snapped ||
            fabs(opt - e->gpu_frac) > LIDAR_HETERO_HYSTERESIS) {
            e->gpu_frac = opt;
        }
        if (e->calls >= 4u) {
            int dec = 0;
            int gpu_wins = e->gpu_frac > 0.30 && e->gpu_solo_ns > 0.0 &&
                           e->split_ns > 0.0 &&
                           e->gpu_solo_ns <= e->split_ns * 0.96;
            int cpu_wins = e->gpu_frac < 0.70 && e->cpu_solo_ns > 0.0 &&
                           e->split_ns > 0.0 &&
                           e->cpu_solo_ns <= e->split_ns * 0.95 &&
                           (e->gpu_solo_ns <= 0.0 ||
                            e->cpu_solo_ns <= e->gpu_solo_ns * 0.95);
            if (gpu_wins) {
                dec = 1;
            } else if (cpu_wins) {
                dec = 2;
            } else {
                uint32_t tot = g_items + c_items;
                double t_gpu = (double)tot / e->gpu_rate;
                double t_cpu = (double)tot / e->cpu_rate;
                double t_spl = (double)tot / (e->gpu_rate + e->cpu_rate);
                if (t_gpu <= t_spl * 1.015 && e->gpu_frac > 0.93) dec = 1;
                else if (t_cpu <= t_spl * 1.015 && e->gpu_frac < 0.12) dec = 2;
            }
            e->alone_mode = dec;
        }
    }
}

static inline uint64_t cb_exec_ns(id<MTLCommandBuffer> cb)
{
    if (cb == nil || cb.status < MTLCommandBufferStatusCompleted) return 0ull;
    CFTimeInterval a = cb.GPUStartTime, b = cb.GPUEndTime;
    if (!(b > a) || !(a > 0.0)) return 0ull;
    return (uint64_t)((b - a) * 1.0e9);
}

// Records the previous HETERO call (its command buffers have completed by
// now), then parks this one. CPU-alone calls carry no command buffer.
static void hetero_record(bm_gpu_lidar *ctx, uint64_t key, int probe_kind,
                          uint32_t g_items, __unsafe_unretained id<MTLCommandBuffer> const *cbs,
                          uint32_t ncb, uint32_t c_items, uint64_t c_ns,
                          uint64_t wall_ns)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->pend_valid) {
        uint64_t exec = 0ull;
        for (uint32_t i = 0u; i < ctx->pend_ncb; i++) {
            uint64_t x = cb_exec_ns(ctx->pend_cb[i]);
            if (x == 0ull) {
                exec = 0ull;
                break;
            }
            exec += x;
        }
        hetero_record_locked(ctx, ctx->pend_key, ctx->pend_probe, ctx->pend_g,
                             exec, ctx->pend_c, ctx->pend_c_ns, ctx->pend_wall);
        ctx->pend_valid = 0;
    }
    for (uint32_t i = 0u; i < 3u; i++) ctx->pend_cb[i] = nil;
    if (ncb == 0u) {
        hetero_record_locked(ctx, key, probe_kind, g_items, 0ull, c_items, c_ns,
                             wall_ns);
    } else {
        for (uint32_t i = 0u; i < ncb && i < 3u; i++) ctx->pend_cb[i] = cbs[i];
        ctx->pend_ncb = ncb < 3u ? ncb : 3u;
        ctx->pend_valid = 1;
        ctx->pend_probe = probe_kind;
        ctx->pend_key = key;
        ctx->pend_g = g_items;
        ctx->pend_c = c_items;
        ctx->pend_c_ns = c_ns;
        ctx->pend_wall = wall_ns;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

// ---------------------------------------------------------------------------
// Context Lifecycle & Common Encoder Helpers
// ---------------------------------------------------------------------------

bm_status bm_gpu_lidar_create(void *device, void *queue, bm_lidar_mode mode,
                              bm_gpu_lidar **out, char *message,
                              size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "Invalid bm_lidar_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = device ? (__bridge id<MTLDevice>)device
                                   : MTLCreateSystemDefaultDevice();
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
        BmLidarPsoCache *cache = lidar_get_cache(dev, message, message_size);
        if (cache == nil) return BM_ERR_METAL;
        bm_gpu_lidar *ctx = (bm_gpu_lidar *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "Out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->cache = cache;
        ctx->mode = mode;
        pthread_mutex_init(&ctx->pool_lock, NULL);
        pthread_mutex_init(&ctx->cal_lock, NULL);
        ctx->pool = [NSMutableArray new];
        ctx->split_override = 0.0f;
        *out = ctx;
        set_msg(message, message_size, "ok");
        return BM_OK;
    }
}

void bm_gpu_lidar_free(bm_gpu_lidar *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->pool_lock);
        for (BmLidarScratchSlot *s in ctx->pool) {
            wait_shared_event(s->ev, s->ev_val);
        }
        [ctx->pool removeAllObjects];
        ctx->pool = nil;
        pthread_mutex_unlock(&ctx->pool_lock);
        pthread_mutex_destroy(&ctx->pool_lock);
        pthread_mutex_destroy(&ctx->cal_lock);
        for (uint32_t i = 0u; i < 3u; i++) ctx->pend_cb[i] = nil;
        ctx->cache = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_lidar_set_split(bm_gpu_lidar *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static void enc_zero(id<MTLComputeCommandEncoder> enc, BmLidarPsoCache *cache,
                     id<MTLBuffer> buf, size_t off, uint32_t n_u32)
{
    if (n_u32 == 0u) return;
    uint32_t threads = n_u32 < LIDAR_CHECK_GRID ? n_u32 : LIDAR_CHECK_GRID;
    [enc setComputePipelineState:cache->pso[PSO_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n_u32 length:sizeof n_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(threads, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_check_f32(id<MTLComputeCommandEncoder> enc,
                          BmLidarPsoCache *cache, bm_lidar_buf b, size_t off,
                          uint32_t n, id<MTLBuffer> st_buf)
{
    if (b.buf == NULL || n == 0u) return;
    uint32_t threads = n < LIDAR_CHECK_GRID ? n : LIDAR_CHECK_GRID;
    [enc setComputePipelineState:cache->pso[PSO_CHECK_F32]];
    [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off + off atIndex:0];
    [enc setBuffer:st_buf offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof n atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(threads, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_check_meta(id<MTLComputeCommandEncoder> enc,
                           BmLidarPsoCache *cache, int pso, bm_lidar_buf b,
                           size_t off, const void *meta, size_t meta_len,
                           uint32_t n, id<MTLBuffer> st_buf)
{
    if (b.buf == NULL || n == 0u) return;
    uint32_t threads = n < LIDAR_CHECK_GRID ? n : LIDAR_CHECK_GRID;
    [enc setComputePipelineState:cache->pso[pso]];
    [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off + off atIndex:0];
    [enc setBuffer:st_buf offset:0 atIndex:1];
    [enc setBytes:meta length:meta_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(threads, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_reduce_and_summary(id<MTLComputeCommandEncoder> enc,
                                   BmLidarPsoCache *cache,
                                   id<MTLBuffer> met_buf, id<MTLBuffer> st_buf,
                                   bm_lidar_buf summary, uint32_t slots,
                                   uint32_t items, uint32_t rms_denom,
                                   int need_met)
{
    if (need_met) {
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_MET]];
        [enc setBuffer:met_buf offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:&slots length:sizeof slots atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    if (summary.buf != NULL) {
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
}

static inline void bind_opt(id<MTLComputeCommandEncoder> enc, bm_lidar_buf b,
                            id<MTLBuffer> fallback, NSUInteger idx)
{
    if (b.buf != NULL) {
        [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off atIndex:idx];
    } else {
        [enc setBuffer:fallback offset:0 atIndex:idx];
    }
}

static inline LidarStatHost *slot_stat(BmLidarScratchSlot *slot)
{
    return (LidarStatHost *)slot->st_buf.contents;
}

// Fills info from the GPU status block plus a CPU partial.
static void fill_info(bm_lidar_info *info, BmLidarScratchSlot *slot,
                      uint32_t g_items, uint32_t c_items,
                      const bm_lidar_met *cm, size_t rms_n, uint64_t g_ns)
{
    if (info == NULL) return;
    LidarStatHost *hs = slot_stat(slot);
    memset(info, 0, sizeof *info);
    info->gpu_items = g_items;
    info->cpu_items = c_items;
    uint32_t git = g_items > 0u ? hs->max_iters : 0u;
    uint32_t gcnt = g_items > 0u ? hs->aux_count : 0u;
    double gtot = g_items > 0u ? (double)hs->total_val : 0.0;
    double gaux = g_items > 0u ? (double)hs->aux_val : 0.0;
    double gpk = g_items > 0u ? (double)hs->peak_val : 0.0;
    float gsc = g_items > 0u ? hs->ssq_sc : 0.0f;
    float gss = g_items > 0u ? hs->ssq_ss : 0.0f;
    info->iters_used = git > cm->it ? git : cm->it;
    info->aux_count = gcnt + cm->cnt;
    info->total_value = gtot + cm->tot;
    info->aux_value = gaux > cm->aux ? gaux : cm->aux;
    info->output_rms = merge_ssq_rms(gsc, gss, cm->sc, cm->ss, rms_n);
    info->output_peak = gpk > cm->pk ? gpk : cm->pk;
    info->gpu_ns = (double)g_ns;
}

static void met_to_info_cpu(bm_lidar_info *info, const bm_lidar_met *m,
                            uint32_t items, size_t rms_n)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->cpu_items = items;
    info->iters_used = m->it;
    info->aux_count = m->cnt;
    info->total_value = m->tot;
    info->aux_value = m->aux;
    info->output_rms = (rms_n > 0u && m->sc > 0.0 && isfinite(m->sc) &&
                        isfinite(m->ss))
                           ? m->sc * sqrt(m->ss / (double)rms_n)
                           : 0.0;
    info->output_peak = m->pk;
}

// ---------------------------------------------------------------------------
// Shared Synchronous GPU / CPU / HETERO Driver
// ---------------------------------------------------------------------------

typedef bm_status (*lidar_encode_fn)(void *job, id<MTLCommandBuffer> cb,
                                     BmLidarScratchSlot *slot, uint32_t i0,
                                     uint32_t i1, int need_met,
                                     bm_lidar_buf summary);
typedef bm_status (*lidar_cpu_range_fn)(void *job, uint32_t i0, uint32_t i1,
                                        bm_lidar_met *met);

typedef struct lidar_driver {
    bm_gpu_lidar *ctx;
    void *job;
    lidar_encode_fn encode;
    lidar_cpu_range_fn cpu_range;
    uint32_t total;
    size_t rms_per_item;
    const lidar_out_stride *outs;
    size_t n_outs;
    uint64_t hkey;
} lidar_driver;

static bm_status run_sync(const lidar_driver *d, bm_lidar_mode eff,
                          bm_lidar_info *info)
{
    bm_gpu_lidar *ctx = d->ctx;
    const uint32_t n = d->total;
    bm_lidar_met cm;
    memset(&cm, 0, sizeof cm);
    if (eff == BM_LIDAR_CPU) {
        bm_status st = d->cpu_range(d->job, 0u, n, info ? &cm : NULL);
        if (st == BM_OK) met_to_info_cpu(info, &cm, n, (size_t)n * d->rms_per_item);
        return st;
    }
    uint32_t split = n;
    int probe = 0;
    if (eff == BM_LIDAR_HETERO) {
        double frac = hetero_choose_frac(ctx, d->hkey, &probe);
        if (frac <= 0.0) {
            uint64_t c0 = bm_cpu_now_ns();
            bm_status st = d->cpu_range(d->job, 0u, n, info ? &cm : NULL);
            uint64_t c1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, d->hkey, probe, 0u, NULL, 0u, n, c1 - c0, c1 - c0);
                met_to_info_cpu(info, &cm, n, (size_t)n * d->rms_per_item);
            }
            return st;
        } else if (frac < 1.0) {
            uint32_t s = choose_aligned_split_multi(n, frac, d->outs, d->n_outs);
            if (s > 0u && s < n) split = s;
        }
    }
    BmLidarScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
    if (slot == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
    if (cb == nil) {
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return BM_ERR_METAL;
    }
    bm_lidar_buf no_sum = {NULL, 0u};
    bm_status st = d->encode(d->job, cb, slot, 0u, split, info != NULL, no_sum);
    if (st != BM_OK) {
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
    uint64_t ev_val = ++slot->ev_val;
    [cb encodeSignalEvent:slot->ev value:ev_val];
    uint64_t g0_t = bm_cpu_now_ns();
    [cb commit];
    bm_status cst = BM_OK;
    uint64_t c_ns = 0ull;
    if (split < n) {
        uint64_t c0 = bm_cpu_now_ns();
        cst = d->cpu_range(d->job, split, n, info ? &cm : NULL);
        c_ns = bm_cpu_now_ns() - c0;
    }
    int waited = wait_shared_event(slot->ev, ev_val);
    uint64_t g_ns = bm_cpu_now_ns() - g0_t;
    bm_status gst = (!waited || cb.status == MTLCommandBufferStatusError)
                        ? BM_ERR_METAL
                        : flags_to_status(slot_stat(slot)->status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st == BM_OK) {
        if (eff == BM_LIDAR_HETERO) {
            __unsafe_unretained id<MTLCommandBuffer> cbs[1] = {cb};
            hetero_record(ctx, d->hkey, probe, split, cbs, 1u, n - split, c_ns,
                          g_ns);
        }
        fill_info(info, slot, split, n - split, &cm,
                  (size_t)n * d->rms_per_item, g_ns);
    }
    pool_release(slot, ctx->pool, &ctx->pool_lock);
    return final_st;
}

static bm_status run_encode(bm_gpu_lidar *ctx, void *cb_ptr, void *job,
                            lidar_encode_fn encode, uint32_t n,
                            bm_lidar_buf summary)
{
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    BmLidarScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
    if (slot == nil) return BM_ERR_MEMORY;
    bm_status st = encode(job, cb, slot, 0u, n, summary.buf != NULL, summary);
    if (st == BM_OK) {
        uint64_t v = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:v];
    }
    pool_release(slot, ctx->pool, &ctx->pool_lock);
    return st;
}

static bm_lidar_mode resolve_mode(bm_gpu_lidar *ctx, int any_priv,
                                  uint64_t work, uint64_t cpu_below)
{
    bm_lidar_mode eff = ctx->mode;
    if (eff == BM_LIDAR_AUTO) {
        if (any_priv) eff = BM_LIDAR_GPU;
        else if (work < cpu_below) eff = BM_LIDAR_CPU;
        else eff = BM_LIDAR_HETERO;
    }
    return eff;
}

// ===========================================================================
// PILLAR 1: Ground plane (GPU / CPU / HETERO / AUTO)
// ===========================================================================

typedef struct ground_job {
    bm_gpu_lidar *ctx;
    bm_lidar_buf pts, plane, height, label, diag;
    const bm_lidar_ground_params *p;
} ground_job;

static bm_status validate_ground(id<MTLDevice> dev, const ground_job *j,
                                 bm_lidar_buf summary, int *any_priv_out)
{
    bm_status st = bm_lidar_ground_check_struct(j->p);
    if (st != BM_OK) return st;
    const size_t ns = j->p->n_scans, np = j->p->n_points;
    if (j->pts.buf == NULL || j->plane.buf == NULL ||
        !check_opt(dev, j->pts, ns * np * 16u) ||
        !check_opt(dev, j->plane, ns * 16u) ||
        !check_opt(dev, j->height, ns * np * 4u) ||
        !check_opt(dev, j->label, ns * np * 4u) ||
        !check_opt(dev, j->diag, ns * 16u) ||
        !check_opt(dev, summary, LIDAR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    lidar_mtl_range ins[1] = {mrange(j->pts, ns * np * 16u)};
    lidar_mtl_range outs[5] = {
        mrange(j->plane, ns * 16u), mrange(j->height, ns * np * 4u),
        mrange(j->label, ns * np * 4u), mrange(j->diag, ns * 16u),
        mrange(summary, LIDAR_SUM_BYTES)};
    if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;
    if (any_priv_out) {
        bm_lidar_buf all[6] = {j->pts, j->plane, j->height, j->label, j->diag,
                               summary};
        *any_priv_out = any_private(all, 6u);
    }
    return bm_lidar_ground_check_vals(j->p);
}

#define GROUND_SLAB 4096u

static bm_status ground_encode(void *vjob, id<MTLCommandBuffer> cb,
                               BmLidarScratchSlot *slot, uint32_t s0,
                               uint32_t s1, int need_met, bm_lidar_buf summary)
{
    ground_job *j = (ground_job *)vjob;
    BmLidarPsoCache *cache = j->ctx->cache;
    const bm_lidar_ground_params *p = j->p;
    const uint32_t cnt = s1 - s0, np = p->n_points, nh = p->n_hyps;
    if (!pso_fits(cache->pso[PSO_GROUND_SCORE], 256u) ||
        !pso_fits(cache->pso[PSO_GROUND_REFINE], 256u) ||
        !pso_fits(cache->pso[PSO_REDUCE_MET], 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    size_t needs[2] = {(size_t)cnt * nh * 4u, need_met ? (size_t)cnt * 20u : 64u};
    bm_status st = sc_prepare(j->ctx->dev, slot, needs, 2u, 0u);
    if (st != BM_OK) return st;
    GroundP gp;
    memset(&gp, 0, sizeof gp);
    gp.s0 = s0;
    gp.s1 = s1;
    gp.n_points = np;
    gp.n_hyps = nh;
    gp.n_refine = p->n_refine;
    gp.seed = p->seed;
    gp.mask = (j->height.buf ? 1u : 0u) | (j->label.buf ? 2u : 0u) |
              (j->diag.buf ? 4u : 0u) | (need_met ? 8u : 0u);
    gp.slab = GROUND_SLAB;
    gp.tau = p->dist_thresh;
    gp.min_nz = p->min_nz;
    id<MTLBuffer> stb = slot->st_buf;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, stb, 0u, (uint32_t)(sizeof(LidarStatHost) / 4u));
    enc_check_f32(enc, cache, j->pts, (size_t)s0 * np * 16u, cnt * np * 4u, stb);
    enc_zero(enc, cache, slot->bufs[0], 0u, cnt * nh);
    [enc setComputePipelineState:cache->pso[PSO_GROUND_SCORE]];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->pts.buf offset:j->pts.off atIndex:0];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:1];
    [enc setBuffer:stb offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof gp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(np, GROUND_SLAB),
                                          div_up(nh, 256u), cnt)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc setComputePipelineState:cache->pso[PSO_GROUND_REFINE]];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->pts.buf offset:j->pts.off atIndex:0];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->plane.buf offset:j->plane.off atIndex:2];
    bind_opt(enc, j->height, stb, 3);
    bind_opt(enc, j->label, stb, 4);
    bind_opt(enc, j->diag, stb, 5);
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:6];
    [enc setBuffer:stb offset:0 atIndex:7];
    [enc setBytes:&gp length:sizeof gp atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[1], stb, summary, cnt, cnt,
                           cnt * np, need_met);
    [enc endEncoding];
    return BM_OK;
}

static bm_status ground_cpu_range(void *vjob, uint32_t s0, uint32_t s1,
                                  bm_lidar_met *met)
{
    ground_job *j = (ground_job *)vjob;
    return bm_lidar_cpu_ground_range(sf_ro(j->pts), sf_rw(j->plane),
                                     sf_rw(j->height), su_rw(j->label),
                                     sf_rw(j->diag), j->p, s0, s1, met);
}

bm_status bm_gpu_lidar_ground_f32_encode(bm_gpu_lidar *ctx, void *cb,
                                         bm_lidar_buf points_in,
                                         bm_lidar_buf plane_out,
                                         bm_lidar_buf height_out,
                                         bm_lidar_buf label_out,
                                         bm_lidar_buf diag_out,
                                         bm_lidar_buf summary,
                                         const bm_lidar_ground_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        ground_job j = {ctx, points_in, plane_out, height_out, label_out,
                        diag_out, params};
        bm_status st = validate_ground(ctx->dev, &j, summary, NULL);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &j, ground_encode, params->n_scans, summary);
    }
}

bm_status bm_gpu_lidar_ground_f32(bm_gpu_lidar *ctx, bm_lidar_buf points_in,
                                  bm_lidar_buf plane_out,
                                  bm_lidar_buf height_out,
                                  bm_lidar_buf label_out,
                                  bm_lidar_buf diag_out,
                                  const bm_lidar_ground_params *params,
                                  bm_lidar_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        ground_job j = {ctx, points_in, plane_out, height_out, label_out,
                        diag_out, params};
        bm_lidar_buf no_sum = {NULL, 0u};
        int any_priv = 0;
        bm_status st = validate_ground(ctx->dev, &j, no_sum, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_LIDAR_CPU || ctx->mode == BM_LIDAR_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ns = params->n_scans, np = params->n_points;
        bm_lidar_mode eff = resolve_mode(
            ctx, any_priv, (uint64_t)ns * np * params->n_hyps, 1ull << 22);
        lidar_out_stride outs[4] = {
            {plane_out, 16ull},
            {height_out, height_out.buf ? (uint64_t)np * 4ull : 0ull},
            {label_out, label_out.buf ? (uint64_t)np * 4ull : 0ull},
            {diag_out, diag_out.buf ? 16ull : 0ull},
        };
        lidar_driver d = {ctx, &j, ground_encode, ground_cpu_range, ns,
                          np, outs, 4u,
                          lidar_hetero_key(1u, ns, np, params->n_hyps)};
        return run_sync(&d, eff, info);
    }
}

// ===========================================================================
// PILLAR 2: Normals + FPFH (single command buffer, or three phase-synchronous
// GPU / CPU splits over point ranges in HETERO)
// ===========================================================================

typedef struct fpfh_job {
    bm_gpu_lidar *ctx;
    bm_lidar_buf pts, nbr, normal, fpfh, diag;
    const bm_lidar_fpfh_params *p;
} fpfh_job;

static bm_status validate_fpfh(id<MTLDevice> dev, const fpfh_job *j,
                               bm_lidar_buf summary, int *any_priv_out)
{
    bm_status st = bm_lidar_fpfh_check_struct(j->p);
    if (st != BM_OK) return st;
    const size_t n = j->p->n_points, K = j->p->k;
    if (j->pts.buf == NULL || j->nbr.buf == NULL || j->normal.buf == NULL ||
        j->fpfh.buf == NULL || !check_opt(dev, j->pts, n * 16u) ||
        !check_opt(dev, j->nbr, n * K * 4u) ||
        !check_opt(dev, j->normal, n * 16u) ||
        !check_opt(dev, j->fpfh, n * BM_LIDAR_FPFH_DIM * 4u) ||
        !check_opt(dev, j->diag, n * 16u) ||
        !check_opt(dev, summary, LIDAR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    lidar_mtl_range ins[2] = {mrange(j->pts, n * 16u), mrange(j->nbr, n * K * 4u)};
    lidar_mtl_range outs[4] = {mrange(j->normal, n * 16u),
                               mrange(j->fpfh, n * BM_LIDAR_FPFH_DIM * 4u),
                               mrange(j->diag, n * 16u),
                               mrange(summary, LIDAR_SUM_BYTES)};
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out) {
        bm_lidar_buf all[6] = {j->pts, j->nbr, j->normal, j->fpfh, j->diag, summary};
        *any_priv_out = any_private(all, 6u);
    }
    return bm_lidar_fpfh_check_vals(j->p);
}

#define FPFH_TG 64u

// phases: bit 0 = zero status + validate + normals, bit 1 = SPFH, bit 2 =
// FPFH + reductions. spfh is the slot's shared scratch buffer bufs[0].
static bm_status fpfh_encode_phases(fpfh_job *j, id<MTLCommandBuffer> cb,
                                    BmLidarScratchSlot *slot, uint32_t p0,
                                    uint32_t p1, uint32_t phases, int need_met,
                                    bm_lidar_buf summary)
{
    BmLidarPsoCache *cache = j->ctx->cache;
    const bm_lidar_fpfh_params *p = j->p;
    const uint32_t cnt = p1 - p0, n = p->n_points, K = p->k;
    FpfhP fp;
    memset(&fp, 0, sizeof fp);
    fp.p0 = p0;
    fp.p1 = p1;
    fp.n_points = n;
    fp.k = K;
    fp.mask = (j->diag.buf ? 1u : 0u) | (need_met ? 2u : 0u);
    fp.vx = p->view_x;
    fp.vy = p->view_y;
    fp.vz = p->view_z;
    id<MTLBuffer> stb = slot->st_buf;
    uint32_t ntg = div_up(cnt > 0u ? cnt : 1u, FPFH_TG);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (phases & 1u) {
        enc_zero(enc, cache, stb, 0u, (uint32_t)(sizeof(LidarStatHost) / 4u));
        enc_check_f32(enc, cache, j->pts, (size_t)p0 * 16u, cnt * 4u, stb);
        uint32_t meta[2] = {cnt * K, n};
        enc_check_meta(enc, cache, PSO_CHECK_IDX, j->nbr, (size_t)p0 * K * 4u,
                       meta, sizeof meta, cnt * K, stb);
        [enc setComputePipelineState:cache->pso[PSO_FPFH_NORMALS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->pts.buf offset:j->pts.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->nbr.buf offset:j->nbr.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->normal.buf offset:j->normal.off atIndex:2];
        bind_opt(enc, j->diag, stb, 3);
        [enc setBuffer:stb offset:0 atIndex:4];
        [enc setBytes:&fp length:sizeof fp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(FPFH_TG, 1u, 1u)];
    }
    if (phases & 2u) {
        [enc setComputePipelineState:cache->pso[PSO_FPFH_SPFH]];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->pts.buf offset:j->pts.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->nbr.buf offset:j->nbr.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->normal.buf offset:j->normal.off atIndex:2];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:3];
        bind_opt(enc, j->diag, stb, 4);
        [enc setBuffer:stb offset:0 atIndex:5];
        [enc setBytes:&fp length:sizeof fp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(FPFH_TG, 1u, 1u)];
    }
    if (phases & 4u) {
        [enc setComputePipelineState:cache->pso[PSO_FPFH_FINAL]];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->pts.buf offset:j->pts.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->nbr.buf offset:j->nbr.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->normal.buf offset:j->normal.off atIndex:2];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->fpfh.buf offset:j->fpfh.off atIndex:4];
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:5];
        [enc setBuffer:stb offset:0 atIndex:6];
        [enc setBytes:&fp length:sizeof fp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(FPFH_TG, 1u, 1u)];
        enc_reduce_and_summary(enc, cache, slot->bufs[1], stb, summary, ntg,
                               cnt, cnt * BM_LIDAR_FPFH_DIM, need_met);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status fpfh_prepare(fpfh_job *j, BmLidarScratchSlot *slot,
                              uint32_t cnt, int need_met, int shared_spfh)
{
    BmLidarPsoCache *cache = j->ctx->cache;
    if (!pso_fits(cache->pso[PSO_FPFH_NORMALS], FPFH_TG) ||
        !pso_fits(cache->pso[PSO_FPFH_SPFH], FPFH_TG) ||
        !pso_fits(cache->pso[PSO_FPFH_FINAL], FPFH_TG) ||
        !pso_fits(cache->pso[PSO_REDUCE_MET], 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    size_t needs[2] = {(size_t)j->p->n_points * BM_LIDAR_FPFH_DIM * 4u,
                       need_met ? (size_t)div_up(cnt, FPFH_TG) * 20u : 64u};
    return sc_prepare(j->ctx->dev, slot, needs, 2u, shared_spfh ? 1u : 0u);
}

bm_status bm_gpu_lidar_fpfh_f32_encode(bm_gpu_lidar *ctx, void *cb,
                                       bm_lidar_buf points_in,
                                       bm_lidar_buf nbr_in,
                                       bm_lidar_buf normal_out,
                                       bm_lidar_buf fpfh_out,
                                       bm_lidar_buf diag_out,
                                       bm_lidar_buf summary,
                                       const bm_lidar_fpfh_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        fpfh_job j = {ctx, points_in, nbr_in, normal_out, fpfh_out, diag_out, params};
        bm_status st = validate_fpfh(ctx->dev, &j, summary, NULL);
        if (st != BM_OK) return st;
        BmLidarScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        const uint32_t n = params->n_points;
        int need_met = summary.buf != NULL;
        st = fpfh_prepare(&j, slot, n, need_met, 0);
        if (st == BM_OK) {
            st = fpfh_encode_phases(&j, mcb, slot, 0u, n, 7u, need_met, summary);
        }
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [mcb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

static bm_status fpfh_cpu_all(fpfh_job *j, uint32_t i0, uint32_t i1,
                              float *spfh, bm_lidar_met *met, uint32_t *skipped)
{
    const float *P = sf_ro(j->pts);
    const uint32_t *N = su_ro(j->nbr);
    bm_status st = bm_lidar_cpu_fpfh_validate_range(P, N, j->p, i0, i1);
    if (st == BM_OK) {
        st = bm_lidar_cpu_fpfh_normals_range(P, N, sf_rw(j->normal),
                                             sf_rw(j->diag), j->p, i0, i1);
    }
    if (st == BM_OK) {
        st = bm_lidar_cpu_fpfh_spfh_range(P, N, sf_ro(j->normal), spfh,
                                          sf_rw(j->diag), j->p, i0, i1, skipped);
    }
    if (st == BM_OK) {
        st = bm_lidar_cpu_fpfh_final_range(P, N, sf_ro(j->normal), spfh,
                                           sf_rw(j->fpfh), j->p, i0, i1, met);
    }
    return st;
}

bm_status bm_gpu_lidar_fpfh_f32(bm_gpu_lidar *ctx, bm_lidar_buf points_in,
                                bm_lidar_buf nbr_in, bm_lidar_buf normal_out,
                                bm_lidar_buf fpfh_out, bm_lidar_buf diag_out,
                                const bm_lidar_fpfh_params *params,
                                bm_lidar_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        fpfh_job j = {ctx, points_in, nbr_in, normal_out, fpfh_out, diag_out, params};
        bm_lidar_buf no_sum = {NULL, 0u};
        int any_priv = 0;
        bm_status st = validate_fpfh(ctx->dev, &j, no_sum, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_LIDAR_CPU || ctx->mode == BM_LIDAR_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->n_points;
        const size_t rms_n = (size_t)n * BM_LIDAR_FPFH_DIM;
        bm_lidar_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)n * params->k, 1ull << 15);
        bm_lidar_met cm;
        memset(&cm, 0, sizeof cm);
        if (eff == BM_LIDAR_CPU) {
            uint32_t skipped = 0u;
            float *spfh = (float *)malloc((size_t)n * BM_LIDAR_FPFH_DIM * 4u);
            if (spfh == NULL) return BM_ERR_MEMORY;
            st = fpfh_cpu_all(&j, 0u, n, spfh, info ? &cm : NULL, &skipped);
            free(spfh);
            if (st == BM_OK) {
                cm.cnt = skipped;
                met_to_info_cpu(info, &cm, n, rms_n);
            }
            return st;
        }
        uint32_t split = n;
        int probe = 0;
        uint64_t hkey = lidar_hetero_key(2u, n, params->k, 0u);
        BmLidarScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        if (eff == BM_LIDAR_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                split = 0u;
            } else if (frac < 1.0) {
                st = fpfh_prepare(&j, slot, n, info != NULL, 1);
                if (st != BM_OK) {
                    pool_release(slot, ctx->pool, &ctx->pool_lock);
                    return st;
                }
                bm_lidar_buf spb = {(__bridge void *)slot->bufs[0], 0u};
                lidar_out_stride outs[4] = {
                    {normal_out, 16ull},
                    {fpfh_out, (uint64_t)BM_LIDAR_FPFH_DIM * 4ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                    {spb, (uint64_t)BM_LIDAR_FPFH_DIM * 4ull},
                };
                uint32_t s = choose_aligned_split_multi(n, frac, outs, 4u);
                if (s > 0u && s < n) split = s;
            }
        }
        if (split == 0u) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            uint32_t skipped = 0u;
            float *spfh = (float *)malloc((size_t)n * BM_LIDAR_FPFH_DIM * 4u);
            if (spfh == NULL) return BM_ERR_MEMORY;
            uint64_t c0 = bm_cpu_now_ns();
            st = fpfh_cpu_all(&j, 0u, n, spfh, info ? &cm : NULL, &skipped);
            uint64_t c1 = bm_cpu_now_ns();
            free(spfh);
            if (st == BM_OK) {
                hetero_record(ctx, hkey, probe, 0u, NULL, 0u, n, c1 - c0, c1 - c0);
                cm.cnt = skipped;
                met_to_info_cpu(info, &cm, n, rms_n);
            }
            return st;
        }
        // HETERO keeps the SPFH scratch CPU-visible for split and GPU-alone
        // calls alike, so switching between them never reallocates it.
        st = fpfh_prepare(&j, slot, split, info != NULL, eff == BM_LIDAR_HETERO);
        if (st != BM_OK) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return st;
        }
        uint64_t g_ns = 0ull, c_ns = 0ull;
        id<MTLCommandBuffer> cbs[3] = {nil, nil, nil};
        bm_status cst = BM_OK, gst = BM_OK;
        uint32_t skipped = 0u;
        float *spfh_host = split < n ? (float *)slot->bufs[0].contents : NULL;
        const uint32_t phase_sets[3] = {1u, 2u, 4u};
        const uint32_t n_cb = split < n ? 3u : 1u;
        for (uint32_t ph = 0u; ph < n_cb && gst == BM_OK && cst == BM_OK; ph++) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                gst = BM_ERR_METAL;
                break;
            }
            uint32_t phases = split < n ? phase_sets[ph] : 7u;
            cbs[ph] = cb;
            gst = fpfh_encode_phases(&j, cb, slot, 0u, split, phases,
                                     info != NULL, no_sum);
            if (gst != BM_OK) break;
            uint64_t ev = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:ev];
            uint64_t g0 = bm_cpu_now_ns();
            [cb commit];
            if (split < n) {
                uint64_t c0 = bm_cpu_now_ns();
                const float *P = sf_ro(points_in);
                const uint32_t *N = su_ro(nbr_in);
                if (ph == 0u) {
                    cst = bm_lidar_cpu_fpfh_validate_range(P, N, params, split, n);
                    if (cst == BM_OK) {
                        cst = bm_lidar_cpu_fpfh_normals_range(
                            P, N, sf_rw(normal_out), sf_rw(diag_out), params,
                            split, n);
                    }
                } else if (ph == 1u) {
                    cst = bm_lidar_cpu_fpfh_spfh_range(
                        P, N, sf_ro(normal_out), spfh_host, sf_rw(diag_out),
                        params, split, n, &skipped);
                } else {
                    cst = bm_lidar_cpu_fpfh_final_range(
                        P, N, sf_ro(normal_out), spfh_host, sf_rw(fpfh_out),
                        params, split, n, info ? &cm : NULL);
                }
                c_ns += bm_cpu_now_ns() - c0;
            }
            int waited = wait_shared_event(slot->ev, ev);
            g_ns += bm_cpu_now_ns() - g0;
            if (!waited || cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_METAL;
            } else {
                gst = flags_to_status(slot_stat(slot)->status_flags);
            }
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_LIDAR_HETERO) {
                __unsafe_unretained id<MTLCommandBuffer> rcb[3] = {cbs[0], cbs[1], cbs[2]};
                hetero_record(ctx, hkey, probe, split, rcb, n_cb, n - split, c_ns, g_ns);
            }
            cm.cnt = skipped;
            fill_info(info, slot, split, n - split, &cm, rms_n, g_ns);
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 3: NDT (GPU / CPU / HETERO / AUTO)
// ===========================================================================

typedef struct ndt_job {
    bm_gpu_lidar *ctx;
    bm_lidar_buf pts, vox, init, pose, diag;
    const bm_lidar_ndt_params *p;
} ndt_job;

static inline size_t ndt_vox_count(const bm_lidar_ndt_params *p)
{
    return (size_t)p->grid_x * p->grid_y * p->grid_z;
}

static bm_status validate_ndt(id<MTLDevice> dev, const ndt_job *j,
                              bm_lidar_buf summary, int *any_priv_out)
{
    bm_status st = bm_lidar_ndt_check_struct(j->p);
    if (st != BM_OK) return st;
    const size_t ns = j->p->n_scans, np = j->p->n_points;
    const size_t vb = ndt_vox_count(j->p) * BM_LIDAR_NDT_VOXEL_STRIDE * 4u;
    if (j->pts.buf == NULL || j->vox.buf == NULL || j->pose.buf == NULL ||
        !check_opt(dev, j->pts, ns * np * 16u) || !check_opt(dev, j->vox, vb) ||
        !check_opt(dev, j->init, ns * 24u) ||
        !check_opt(dev, j->pose, ns * BM_LIDAR_POSE_STRIDE * 4u) ||
        !check_opt(dev, j->diag, ns * 16u) ||
        !check_opt(dev, summary, LIDAR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    lidar_mtl_range ins[3] = {mrange(j->pts, ns * np * 16u), mrange(j->vox, vb),
                              mrange(j->init, ns * 24u)};
    lidar_mtl_range outs[3] = {mrange(j->pose, ns * BM_LIDAR_POSE_STRIDE * 4u),
                               mrange(j->diag, ns * 16u),
                               mrange(summary, LIDAR_SUM_BYTES)};
    if (check_mtl_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out) {
        bm_lidar_buf all[6] = {j->pts, j->vox, j->init, j->pose, j->diag, summary};
        *any_priv_out = any_private(all, 6u);
    }
    return bm_lidar_ndt_check_vals(j->p);
}

static bm_status ndt_encode(void *vjob, id<MTLCommandBuffer> cb,
                            BmLidarScratchSlot *slot, uint32_t s0, uint32_t s1,
                            int need_met, bm_lidar_buf summary)
{
    ndt_job *j = (ndt_job *)vjob;
    BmLidarPsoCache *cache = j->ctx->cache;
    const bm_lidar_ndt_params *p = j->p;
    const uint32_t cnt = s1 - s0, np = p->n_points;
    if (!pso_fits(cache->pso[PSO_NDT], 256u) ||
        !pso_fits(cache->pso[PSO_REDUCE_MET], 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    size_t needs[1] = {need_met ? (size_t)cnt * 20u : 64u};
    bm_status st = sc_prepare(j->ctx->dev, slot, needs, 1u, 0u);
    if (st != BM_OK) return st;
    NdtP q;
    memset(&q, 0, sizeof q);
    q.s0 = s0;
    q.s1 = s1;
    q.n_points = np;
    q.n_iters = p->n_iters;
    q.gx = p->grid_x;
    q.gy = p->grid_y;
    q.gz = p->grid_z;
    q.mask = (j->init.buf ? 1u : 0u) | (j->diag.buf ? 2u : 0u) | (need_met ? 4u : 0u);
    q.vs = p->voxel_size;
    q.ox = p->origin_x;
    q.oy = p->origin_y;
    q.oz = p->origin_z;
    q.d1 = p->d1 == 0.0f ? 1.0f : p->d1;
    q.d2 = p->d2 == 0.0f ? 1.0f : p->d2;
    q.damping = p->damping == 0.0f ? 1.0e-4f : p->damping;
    q.tol = p->tol;
    id<MTLBuffer> stb = slot->st_buf;
    const uint32_t nv = (uint32_t)ndt_vox_count(p);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, stb, 0u, (uint32_t)(sizeof(LidarStatHost) / 4u));
    enc_check_f32(enc, cache, j->pts, (size_t)s0 * np * 16u, cnt * np * 4u, stb);
    enc_check_f32(enc, cache, j->vox, 0u, nv * BM_LIDAR_NDT_VOXEL_STRIDE, stb);
    enc_check_meta(enc, cache, PSO_CHECK_VOX, j->vox, 0u, &nv, sizeof nv, nv, stb);
    enc_check_f32(enc, cache, j->init, (size_t)s0 * 24u, cnt * 6u, stb);
    [enc setComputePipelineState:cache->pso[PSO_NDT]];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->pts.buf offset:j->pts.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->vox.buf offset:j->vox.off atIndex:1];
    bind_opt(enc, j->init, stb, 2);
    [enc setBuffer:(__bridge id<MTLBuffer>)j->pose.buf offset:j->pose.off atIndex:3];
    bind_opt(enc, j->diag, stb, 4);
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:5];
    [enc setBuffer:stb offset:0 atIndex:6];
    [enc setBytes:&q length:sizeof q atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[0], stb, summary, cnt, cnt,
                           cnt * BM_LIDAR_POSE_STRIDE, need_met);
    [enc endEncoding];
    return BM_OK;
}

static bm_status ndt_cpu_range(void *vjob, uint32_t s0, uint32_t s1,
                               bm_lidar_met *met)
{
    ndt_job *j = (ndt_job *)vjob;
    int check_map = (s0 == 0u && s1 == j->p->n_scans);
    return bm_lidar_cpu_ndt_range(sf_ro(j->pts), sf_ro(j->vox), sf_ro(j->init),
                                  sf_rw(j->pose), sf_rw(j->diag), j->p, s0, s1,
                                  met, check_map);
}

bm_status bm_gpu_lidar_ndt_f32_encode(bm_gpu_lidar *ctx, void *cb,
                                      bm_lidar_buf points_in,
                                      bm_lidar_buf voxels_in,
                                      bm_lidar_buf init_in,
                                      bm_lidar_buf pose_out,
                                      bm_lidar_buf diag_out,
                                      bm_lidar_buf summary,
                                      const bm_lidar_ndt_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        ndt_job j = {ctx, points_in, voxels_in, init_in, pose_out, diag_out, params};
        bm_status st = validate_ndt(ctx->dev, &j, summary, NULL);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &j, ndt_encode, params->n_scans, summary);
    }
}

bm_status bm_gpu_lidar_ndt_f32(bm_gpu_lidar *ctx, bm_lidar_buf points_in,
                               bm_lidar_buf voxels_in, bm_lidar_buf init_in,
                               bm_lidar_buf pose_out, bm_lidar_buf diag_out,
                               const bm_lidar_ndt_params *params,
                               bm_lidar_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        ndt_job j = {ctx, points_in, voxels_in, init_in, pose_out, diag_out, params};
        bm_lidar_buf no_sum = {NULL, 0u};
        int any_priv = 0;
        bm_status st = validate_ndt(ctx->dev, &j, no_sum, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_LIDAR_CPU || ctx->mode == BM_LIDAR_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ns = params->n_scans, np = params->n_points;
        bm_lidar_mode eff = resolve_mode(
            ctx, any_priv, (uint64_t)ns * np * params->n_iters, 1ull << 18);
        lidar_out_stride outs[2] = {
            {pose_out, (uint64_t)BM_LIDAR_POSE_STRIDE * 4ull},
            {diag_out, diag_out.buf ? 16ull : 0ull},
        };
        lidar_driver d = {ctx, &j, ndt_encode, ndt_cpu_range, ns,
                          BM_LIDAR_POSE_STRIDE, outs, 2u,
                          lidar_hetero_key(3u, ns, np, params->n_iters)};
        return run_sync(&d, eff, info);
    }
}

// ===========================================================================
// PILLAR 4: GICP (GPU / CPU / HETERO / AUTO)
// ===========================================================================

typedef struct gicp_job {
    bm_gpu_lidar *ctx;
    bm_lidar_buf src, tgt, cova, covb, init, pose, diag;
    const bm_lidar_gicp_params *p;
} gicp_job;

static bm_status validate_gicp(id<MTLDevice> dev, const gicp_job *j,
                               bm_lidar_buf summary, int *any_priv_out)
{
    bm_status st = bm_lidar_gicp_check_struct(j->p);
    if (st != BM_OK) return st;
    const size_t ns = j->p->n_scans, np = j->p->n_pairs;
    if (j->src.buf == NULL || j->tgt.buf == NULL || j->pose.buf == NULL ||
        !check_opt(dev, j->src, ns * np * 16u) ||
        !check_opt(dev, j->tgt, ns * np * 16u) ||
        !check_opt(dev, j->cova, ns * np * 24u) ||
        !check_opt(dev, j->covb, ns * np * 24u) ||
        !check_opt(dev, j->init, ns * 24u) ||
        !check_opt(dev, j->pose, ns * BM_LIDAR_POSE_STRIDE * 4u) ||
        !check_opt(dev, j->diag, ns * 16u) ||
        !check_opt(dev, summary, LIDAR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    lidar_mtl_range ins[5] = {mrange(j->src, ns * np * 16u),
                              mrange(j->tgt, ns * np * 16u),
                              mrange(j->cova, ns * np * 24u),
                              mrange(j->covb, ns * np * 24u),
                              mrange(j->init, ns * 24u)};
    lidar_mtl_range outs[3] = {mrange(j->pose, ns * BM_LIDAR_POSE_STRIDE * 4u),
                               mrange(j->diag, ns * 16u),
                               mrange(summary, LIDAR_SUM_BYTES)};
    if (check_mtl_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;
    if (any_priv_out) {
        bm_lidar_buf all[8] = {j->src, j->tgt, j->cova, j->covb,
                               j->init, j->pose, j->diag, summary};
        *any_priv_out = any_private(all, 8u);
    }
    return bm_lidar_gicp_check_vals(j->p);
}

static bm_status gicp_encode(void *vjob, id<MTLCommandBuffer> cb,
                             BmLidarScratchSlot *slot, uint32_t s0, uint32_t s1,
                             int need_met, bm_lidar_buf summary)
{
    gicp_job *j = (gicp_job *)vjob;
    BmLidarPsoCache *cache = j->ctx->cache;
    const bm_lidar_gicp_params *p = j->p;
    const uint32_t cnt = s1 - s0, np = p->n_pairs;
    if (!pso_fits(cache->pso[PSO_GICP], 256u) ||
        !pso_fits(cache->pso[PSO_REDUCE_MET], 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    size_t needs[1] = {need_met ? (size_t)cnt * 20u : 64u};
    bm_status st = sc_prepare(j->ctx->dev, slot, needs, 1u, 0u);
    if (st != BM_OK) return st;
    GicpP q;
    memset(&q, 0, sizeof q);
    q.s0 = s0;
    q.s1 = s1;
    q.n_pairs = np;
    q.n_iters = p->n_iters;
    q.robust = p->robust;
    q.mask = (j->cova.buf ? 1u : 0u) | (j->covb.buf ? 2u : 0u) |
             (j->init.buf ? 4u : 0u) | (j->diag.buf ? 8u : 0u) |
             (need_met ? 16u : 0u);
    q.k = p->robust_k == 0.0f ? 1.0f : p->robust_k;
    q.eps = p->cov_eps;
    q.lambda0 = p->lambda0 == 0.0f ? 1.0e-4f : p->lambda0;
    q.tol = p->tol;
    id<MTLBuffer> stb = slot->st_buf;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, stb, 0u, (uint32_t)(sizeof(LidarStatHost) / 4u));
    size_t o4 = (size_t)s0 * np * 16u, o6 = (size_t)s0 * np * 24u;
    enc_check_f32(enc, cache, j->src, o4, cnt * np * 4u, stb);
    enc_check_f32(enc, cache, j->tgt, o4, cnt * np * 4u, stb);
    enc_check_f32(enc, cache, j->cova, o6, cnt * np * 6u, stb);
    enc_check_f32(enc, cache, j->covb, o6, cnt * np * 6u, stb);
    enc_check_f32(enc, cache, j->init, (size_t)s0 * 24u, cnt * 6u, stb);
    [enc setComputePipelineState:cache->pso[PSO_GICP]];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->src.buf offset:j->src.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->tgt.buf offset:j->tgt.off atIndex:1];
    bind_opt(enc, j->cova, stb, 2);
    bind_opt(enc, j->covb, stb, 3);
    bind_opt(enc, j->init, stb, 4);
    [enc setBuffer:(__bridge id<MTLBuffer>)j->pose.buf offset:j->pose.off atIndex:5];
    bind_opt(enc, j->diag, stb, 6);
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:7];
    [enc setBuffer:stb offset:0 atIndex:8];
    [enc setBytes:&q length:sizeof q atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[0], stb, summary, cnt, cnt,
                           cnt * BM_LIDAR_POSE_STRIDE, need_met);
    [enc endEncoding];
    return BM_OK;
}

static bm_status gicp_cpu_range(void *vjob, uint32_t s0, uint32_t s1,
                                bm_lidar_met *met)
{
    gicp_job *j = (gicp_job *)vjob;
    return bm_lidar_cpu_gicp_range(sf_ro(j->src), sf_ro(j->tgt), sf_ro(j->cova),
                                   sf_ro(j->covb), sf_ro(j->init),
                                   sf_rw(j->pose), sf_rw(j->diag), j->p, s0, s1,
                                   met);
}

bm_status bm_gpu_lidar_gicp_f32_encode(
    bm_gpu_lidar *ctx, void *cb, bm_lidar_buf src_in, bm_lidar_buf tgt_in,
    bm_lidar_buf cov_src_in, bm_lidar_buf cov_tgt_in, bm_lidar_buf init_in,
    bm_lidar_buf pose_out, bm_lidar_buf diag_out, bm_lidar_buf summary,
    const bm_lidar_gicp_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        gicp_job j = {ctx, src_in, tgt_in, cov_src_in, cov_tgt_in, init_in,
                      pose_out, diag_out, params};
        bm_status st = validate_gicp(ctx->dev, &j, summary, NULL);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &j, gicp_encode, params->n_scans, summary);
    }
}

bm_status bm_gpu_lidar_gicp_f32(bm_gpu_lidar *ctx, bm_lidar_buf src_in,
                                bm_lidar_buf tgt_in, bm_lidar_buf cov_src_in,
                                bm_lidar_buf cov_tgt_in, bm_lidar_buf init_in,
                                bm_lidar_buf pose_out, bm_lidar_buf diag_out,
                                const bm_lidar_gicp_params *params,
                                bm_lidar_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        gicp_job j = {ctx, src_in, tgt_in, cov_src_in, cov_tgt_in, init_in,
                      pose_out, diag_out, params};
        bm_lidar_buf no_sum = {NULL, 0u};
        int any_priv = 0;
        bm_status st = validate_gicp(ctx->dev, &j, no_sum, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_LIDAR_CPU || ctx->mode == BM_LIDAR_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ns = params->n_scans, np = params->n_pairs;
        bm_lidar_mode eff = resolve_mode(
            ctx, any_priv, (uint64_t)ns * np * params->n_iters, 1ull << 18);
        lidar_out_stride outs[2] = {
            {pose_out, (uint64_t)BM_LIDAR_POSE_STRIDE * 4ull},
            {diag_out, diag_out.buf ? 16ull : 0ull},
        };
        lidar_driver d = {ctx, &j, gicp_encode, gicp_cpu_range, ns,
                          BM_LIDAR_POSE_STRIDE, outs, 2u,
                          lidar_hetero_key(4u, ns, np, params->n_iters | (params->robust << 16))};
        return run_sync(&d, eff, info);
    }
}

// ===========================================================================
// PILLAR 5: PointPillars BEV (GPU / CPU / HETERO / AUTO)
// ===========================================================================

typedef struct pillar_job {
    bm_gpu_lidar *ctx;
    bm_lidar_buf pts, wt, bn, bev, count, feat;
    const bm_lidar_pillar_params *p;
    const float *wf, *bf;
} pillar_job;

static bm_status validate_pillar(id<MTLDevice> dev, const pillar_job *j,
                                 bm_lidar_buf summary, int *any_priv_out)
{
    bm_status st = bm_lidar_pillar_check_struct(j->p);
    if (st != BM_OK) return st;
    const size_t ns = j->p->n_scans, np = j->p->n_points, C = j->p->n_channels;
    const size_t HW = (size_t)j->p->grid_w * j->p->grid_h;
    if (j->pts.buf == NULL || j->wt.buf == NULL || j->bn.buf == NULL ||
        j->bev.buf == NULL || !check_opt(dev, j->pts, ns * np * 16u) ||
        !check_opt(dev, j->wt, C * 36u) ||
        !check_opt(dev, j->bn, C * BM_LIDAR_PILLAR_BN_STRIDE * 4u) ||
        !check_opt(dev, j->bev, ns * C * HW * 4u) ||
        !check_opt(dev, j->count, ns * HW * 4u) ||
        !check_opt(dev, j->feat, ns * np * 36u) ||
        !check_opt(dev, summary, LIDAR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    lidar_mtl_range ins[3] = {mrange(j->pts, ns * np * 16u), mrange(j->wt, C * 36u),
                              mrange(j->bn, C * BM_LIDAR_PILLAR_BN_STRIDE * 4u)};
    lidar_mtl_range outs[4] = {mrange(j->bev, ns * C * HW * 4u),
                               mrange(j->count, ns * HW * 4u),
                               mrange(j->feat, ns * np * 36u),
                               mrange(summary, LIDAR_SUM_BYTES)};
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out) {
        bm_lidar_buf all[7] = {j->pts, j->wt, j->bn, j->bev, j->count, j->feat, summary};
        *any_priv_out = any_private(all, 7u);
    }
    return bm_lidar_pillar_check_vals(j->p);
}

static bm_status pillar_encode(void *vjob, id<MTLCommandBuffer> cb,
                               BmLidarScratchSlot *slot, uint32_t s0,
                               uint32_t s1, int need_met, bm_lidar_buf summary)
{
    pillar_job *j = (pillar_job *)vjob;
    BmLidarPsoCache *cache = j->ctx->cache;
    const bm_lidar_pillar_params *p = j->p;
    const uint32_t cnt = s1 - s0, np = p->n_points, C = p->n_channels;
    const uint32_t HW = p->grid_w * p->grid_h;
    if (!pso_fits(cache->pso[PSO_PIL_RANK], 32u) ||
        !pso_fits(cache->pso[PSO_PIL_SCAN], 256u) ||
        !pso_fits(cache->pso[PSO_PIL_SCATTER], 256u) ||
        !pso_fits(cache->pso[PSO_PIL_ENCODE], 256u) ||
        !pso_fits(cache->pso[PSO_REDUCE_MET], 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t gx = div_up(HW, 256u);
    const uint64_t slots = (uint64_t)gx * C * cnt;
    size_t needs[6] = {(size_t)cnt * HW * 4u,        (size_t)cnt * np * 4u,
                       (size_t)cnt * np * 4u,        (size_t)cnt * (HW + 1u) * 4u,
                       (size_t)cnt * np * 4u,
                       need_met ? (size_t)slots * 20u : 64u};
    bm_status st = sc_prepare(j->ctx->dev, slot, needs, 6u, 0u);
    if (st != BM_OK) return st;
    PilP q;
    memset(&q, 0, sizeof q);
    q.s0 = s0;
    q.s1 = s1;
    q.n_points = np;
    q.C = C;
    q.W = p->grid_w;
    q.H = p->grid_h;
    q.cap = p->max_per_pillar;
    q.mask = (j->count.buf ? 1u : 0u) | (j->feat.buf ? 2u : 0u) | (need_met ? 4u : 0u);
    q.x_min = p->x_min;
    q.y_min = p->y_min;
    q.size = p->pillar_size;
    q.z_min = p->z_min;
    q.z_max = p->z_max;
    q.eps = p->bn_eps == 0.0f ? 1.0e-3f : p->bn_eps;
    id<MTLBuffer> stb = slot->st_buf;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, stb, 0u, (uint32_t)(sizeof(LidarStatHost) / 4u));
    enc_check_f32(enc, cache, j->pts, (size_t)s0 * np * 16u, cnt * np * 4u, stb);
    enc_check_f32(enc, cache, j->wt, 0u, C * 9u, stb);
    enc_check_f32(enc, cache, j->bn, 0u, C * BM_LIDAR_PILLAR_BN_STRIDE, stb);
    float bmeta[2] = {(float)C, q.eps};
    if (j->bn.buf != NULL) {
        [enc setComputePipelineState:cache->pso[PSO_CHECK_BN]];
        [enc setBuffer:(__bridge id<MTLBuffer>)j->bn.buf offset:j->bn.off atIndex:0];
        [enc setBuffer:stb offset:0 atIndex:1];
        [enc setBytes:bmeta length:sizeof bmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    enc_zero(enc, cache, slot->bufs[0], 0u, cnt * HW);
    if (j->feat.buf != NULL) {
        enc_zero(enc, cache, (__bridge id<MTLBuffer>)j->feat.buf,
                 j->feat.off + (size_t)s0 * np * 36u, cnt * np * 9u);
    }
    [enc setComputePipelineState:cache->pso[PSO_PIL_RANK]];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->pts.buf offset:j->pts.off atIndex:0];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:1];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:2];
    [enc setBuffer:slot->bufs[2] offset:0 atIndex:3];
    [enc setBuffer:stb offset:0 atIndex:4];
    [enc setBytes:&q length:sizeof q atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    [enc setComputePipelineState:cache->pso[PSO_PIL_SCAN]];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
    [enc setBuffer:slot->bufs[3] offset:0 atIndex:1];
    [enc setBuffer:stb offset:0 atIndex:2];
    [enc setBytes:&q length:sizeof q atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc setComputePipelineState:cache->pso[PSO_PIL_SCATTER]];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:0];
    [enc setBuffer:slot->bufs[2] offset:0 atIndex:1];
    [enc setBuffer:slot->bufs[3] offset:0 atIndex:2];
    [enc setBuffer:slot->bufs[4] offset:0 atIndex:3];
    [enc setBuffer:stb offset:0 atIndex:4];
    [enc setBytes:&q length:sizeof q atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt * np, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc setComputePipelineState:cache->pso[PSO_PIL_ENCODE]];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->pts.buf offset:j->pts.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->wt.buf offset:j->wt.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->bn.buf offset:j->bn.off atIndex:2];
    [enc setBuffer:slot->bufs[3] offset:0 atIndex:3];
    [enc setBuffer:slot->bufs[4] offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->bev.buf offset:j->bev.off atIndex:5];
    bind_opt(enc, j->count, stb, 6);
    bind_opt(enc, j->feat, stb, 7);
    [enc setBuffer:slot->bufs[5] offset:0 atIndex:8];
    [enc setBuffer:stb offset:0 atIndex:9];
    [enc setBytes:&q length:sizeof q atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(gx, C, cnt)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[5], stb, summary,
                           (uint32_t)slots, cnt, cnt * C * HW, need_met);
    [enc endEncoding];
    return BM_OK;
}

static bm_status pillar_cpu_range(void *vjob, uint32_t s0, uint32_t s1,
                                  bm_lidar_met *met)
{
    pillar_job *j = (pillar_job *)vjob;
    return bm_lidar_cpu_pillar_range(sf_ro(j->pts), j->wf, j->bf, sf_rw(j->bev),
                                     su_rw(j->count), sf_rw(j->feat), j->p, s0,
                                     s1, met);
}

bm_status bm_gpu_lidar_pillar_f32_encode(
    bm_gpu_lidar *ctx, void *cb, bm_lidar_buf points_in,
    bm_lidar_buf weight_in, bm_lidar_buf bn_in, bm_lidar_buf bev_out,
    bm_lidar_buf count_out, bm_lidar_buf feat_out, bm_lidar_buf summary,
    const bm_lidar_pillar_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        pillar_job j = {ctx, points_in, weight_in, bn_in, bev_out, count_out,
                        feat_out, params, NULL, NULL};
        bm_status st = validate_pillar(ctx->dev, &j, summary, NULL);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &j, pillar_encode, params->n_scans, summary);
    }
}

bm_status bm_gpu_lidar_pillar_f32(bm_gpu_lidar *ctx, bm_lidar_buf points_in,
                                  bm_lidar_buf weight_in, bm_lidar_buf bn_in,
                                  bm_lidar_buf bev_out, bm_lidar_buf count_out,
                                  bm_lidar_buf feat_out,
                                  const bm_lidar_pillar_params *params,
                                  bm_lidar_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        pillar_job j = {ctx, points_in, weight_in, bn_in, bev_out, count_out,
                        feat_out, params, NULL, NULL};
        bm_lidar_buf no_sum = {NULL, 0u};
        int any_priv = 0;
        bm_status st = validate_pillar(ctx->dev, &j, no_sum, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_LIDAR_CPU || ctx->mode == BM_LIDAR_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ns = params->n_scans, np = params->n_points;
        const uint32_t C = params->n_channels;
        const size_t HW = (size_t)params->grid_w * params->grid_h;
        bm_lidar_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)ns * np * C, 1ull << 20);
        float *wf = NULL;
        if (eff != BM_LIDAR_GPU) {
            // The CPU side folds BatchNorm on the host; inputs it cannot fold
            // go to the GPU, whose validation orders NONFINITE before RANGE.
            if (bm_lidar_pillar_check_weights(sf_ro(weight_in), sf_ro(bn_in),
                                              params) != BM_OK) {
                eff = BM_LIDAR_GPU;
            } else {
                wf = (float *)malloc((size_t)C * 10u * sizeof(float));
                if (wf == NULL) return BM_ERR_MEMORY;
                bm_lidar_pillar_fold(sf_ro(weight_in), sf_ro(bn_in), params, wf,
                                     wf + (size_t)C * 9u);
                j.wf = wf;
                j.bf = wf + (size_t)C * 9u;
            }
        }
        lidar_out_stride outs[3] = {
            {bev_out, (uint64_t)C * HW * 4ull},
            {count_out, count_out.buf ? (uint64_t)HW * 4ull : 0ull},
            {feat_out, feat_out.buf ? (uint64_t)np * 36ull : 0ull},
        };
        lidar_driver d = {ctx, &j, pillar_encode, pillar_cpu_range, ns,
                          (size_t)C * HW, outs, 3u,
                          lidar_hetero_key(5u, ns, np, C | ((uint32_t)HW << 8))};
        st = run_sync(&d, eff, info);
        free(wf);
        return st;
    }
}

// ===========================================================================
// PILLAR 6: Full waveform (GPU / CPU / HETERO / AUTO)
// ===========================================================================

typedef struct wave_job {
    bm_gpu_lidar *ctx;
    bm_lidar_buf wave, init, out, diag;
    const bm_lidar_waveform_params *p;
} wave_job;

static bm_status validate_wave(id<MTLDevice> dev, const wave_job *j,
                               bm_lidar_buf summary, int *any_priv_out)
{
    bm_status st = bm_lidar_waveform_check_struct(j->p);
    if (st != BM_OK) return st;
    const size_t n = j->p->n_pulses, S = j->p->n_samples;
    const size_t np = 1u + 3u * j->p->n_echoes;
    if (j->wave.buf == NULL || j->out.buf == NULL ||
        !check_opt(dev, j->wave, n * S * 4u) ||
        !check_opt(dev, j->init, n * np * 4u) ||
        !check_opt(dev, j->out, n * np * 4u) ||
        !check_opt(dev, j->diag, n * 16u) ||
        !check_opt(dev, summary, LIDAR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    lidar_mtl_range ins[2] = {mrange(j->wave, n * S * 4u), mrange(j->init, n * np * 4u)};
    lidar_mtl_range outs[3] = {mrange(j->out, n * np * 4u), mrange(j->diag, n * 16u),
                               mrange(summary, LIDAR_SUM_BYTES)};
    if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out) {
        bm_lidar_buf all[5] = {j->wave, j->init, j->out, j->diag, summary};
        *any_priv_out = any_private(all, 5u);
    }
    return bm_lidar_waveform_check_vals(j->p);
}

static bm_status wave_encode(void *vjob, id<MTLCommandBuffer> cb,
                             BmLidarScratchSlot *slot, uint32_t i0, uint32_t i1,
                             int need_met, bm_lidar_buf summary)
{
    wave_job *j = (wave_job *)vjob;
    BmLidarPsoCache *cache = j->ctx->cache;
    const bm_lidar_waveform_params *p = j->p;
    const uint32_t cnt = i1 - i0, S = p->n_samples, K = p->n_echoes;
    const uint32_t np = 1u + 3u * K;
    if (!pso_fits(cache->pso[PSO_WAVE], 128u) ||
        !pso_fits(cache->pso[PSO_REDUCE_MET], 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    size_t needs[1] = {need_met ? (size_t)cnt * 20u : 64u};
    bm_status st = sc_prepare(j->ctx->dev, slot, needs, 1u, 0u);
    if (st != BM_OK) return st;
    WaveP q;
    memset(&q, 0, sizeof q);
    q.i0 = i0;
    q.i1 = i1;
    q.S = S;
    q.K = K;
    q.n_iters = p->n_iters;
    q.mask = (j->init.buf ? 1u : 0u) | (j->diag.buf ? 2u : 0u) | (need_met ? 4u : 0u);
    q.sig0 = p->sigma_init == 0.0f ? 2.0f : p->sigma_init;
    q.sig_min = p->sigma_min == 0.0f ? 0.25f : p->sigma_min;
    q.lambda0 = p->lambda0 == 0.0f ? 1.0e-3f : p->lambda0;
    q.tol = p->tol;
    id<MTLBuffer> stb = slot->st_buf;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, stb, 0u, (uint32_t)(sizeof(LidarStatHost) / 4u));
    enc_check_f32(enc, cache, j->wave, (size_t)i0 * S * 4u, cnt * S, stb);
    enc_check_f32(enc, cache, j->init, (size_t)i0 * np * 4u, cnt * np, stb);
    uint32_t imeta[2] = {cnt, K};
    enc_check_meta(enc, cache, PSO_CHECK_WAVE_INIT, j->init, (size_t)i0 * np * 4u,
                   imeta, sizeof imeta, cnt, stb);
    [enc setComputePipelineState:cache->pso[PSO_WAVE]];
    [enc setBuffer:(__bridge id<MTLBuffer>)j->wave.buf offset:j->wave.off atIndex:0];
    bind_opt(enc, j->init, stb, 1);
    [enc setBuffer:(__bridge id<MTLBuffer>)j->out.buf offset:j->out.off atIndex:2];
    bind_opt(enc, j->diag, stb, 3);
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:4];
    [enc setBuffer:stb offset:0 atIndex:5];
    [enc setBytes:&q length:sizeof q atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 4u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[0], stb, summary, cnt, cnt,
                           cnt * np, need_met);
    [enc endEncoding];
    return BM_OK;
}

static bm_status wave_cpu_range(void *vjob, uint32_t i0, uint32_t i1,
                                bm_lidar_met *met)
{
    wave_job *j = (wave_job *)vjob;
    return bm_lidar_cpu_waveform_range(sf_ro(j->wave), sf_ro(j->init),
                                       sf_rw(j->out), sf_rw(j->diag), j->p, i0,
                                       i1, met);
}

bm_status bm_gpu_lidar_waveform_f32_encode(
    bm_gpu_lidar *ctx, void *cb, bm_lidar_buf wave_in, bm_lidar_buf init_in,
    bm_lidar_buf params_out, bm_lidar_buf diag_out, bm_lidar_buf summary,
    const bm_lidar_waveform_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        wave_job j = {ctx, wave_in, init_in, params_out, diag_out, params};
        bm_status st = validate_wave(ctx->dev, &j, summary, NULL);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &j, wave_encode, params->n_pulses, summary);
    }
}

bm_status bm_gpu_lidar_waveform_f32(bm_gpu_lidar *ctx, bm_lidar_buf wave_in,
                                    bm_lidar_buf init_in,
                                    bm_lidar_buf params_out,
                                    bm_lidar_buf diag_out,
                                    const bm_lidar_waveform_params *params,
                                    bm_lidar_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        wave_job j = {ctx, wave_in, init_in, params_out, diag_out, params};
        bm_lidar_buf no_sum = {NULL, 0u};
        int any_priv = 0;
        bm_status st = validate_wave(ctx->dev, &j, no_sum, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_LIDAR_CPU || ctx->mode == BM_LIDAR_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->n_pulses, S = params->n_samples;
        const uint32_t np = 1u + 3u * params->n_echoes;
        bm_lidar_mode eff = resolve_mode(
            ctx, any_priv, (uint64_t)n * S * params->n_iters, 1ull << 18);
        lidar_out_stride outs[2] = {
            {params_out, (uint64_t)np * 4ull},
            {diag_out, diag_out.buf ? 16ull : 0ull},
        };
        lidar_driver d = {ctx, &j, wave_encode, wave_cpu_range, n, np, outs, 2u,
                          lidar_hetero_key(6u, n, S, params->n_echoes | (params->n_iters << 8))};
        return run_sync(&d, eff, info);
    }
}
