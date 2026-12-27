// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/slam.h>
#include <baremetal/timing.h>

// Hidden CPU range-sliced helpers from src/cpu_slam.c for unified-memory HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_imu_preint_range_f32(
    const bm_slam_imu_desc *desc, uint32_t b_start, uint32_t b_end,
    const float *gyro, const float *accel, const float *dt_arr,
    const float *bias_g, const float *bias_a, float *delta_r_out,
    float *delta_v_out, float *delta_p_out, float *cov_out, float *jac_out,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_reproj_jac_range_f32(
    const bm_slam_reproj_desc *desc, uint32_t o_start, uint32_t o_end,
    const float *poses, const float *points, const uint32_t *obs_cam,
    const uint32_t *obs_pt, const float *obs_uv, float *res_out,
    float *j_cam_out, float *j_pt_out, float *weight_out, uint32_t threads,
    double *cost_out, double *sq_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_ba_lin_pts_f32(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *pt_off, const uint32_t *obs_cam, const float *obs_uv,
    uint32_t p_start, uint32_t p_end, float *obs_jac, float *u_blk, float *g_c,
    float *v_blk, float *g_p, double *cost_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_ba_pt_op_f32(
    uint32_t mode, uint32_t n_cams, uint32_t n_fixed, uint32_t p_start,
    uint32_t p_end, float lambda, const float *poses, const float *points,
    const uint32_t *pt_off, const uint32_t *obs_cam, const float *obs_jac,
    const float *v_blk, float *v_inv, const float *g_p, const float *x_cam,
    float *q_accum, float *pts_trial, double *pred_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_ba_cost_pts_f32(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *pt_off, const uint32_t *obs_cam, const float *obs_uv,
    uint32_t p_start, uint32_t p_end, double *cost_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_ba_build_pt_csr_f32(
    uint32_t n_cams, uint32_t n_pts, uint32_t n_obs, uint32_t g_pts,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    uint32_t *c_pt_off, uint32_t *c_pt_cur, uint32_t *c_obs_cam,
    float *c_obs_uv, uint32_t *c_obs_out, uint32_t threads);

#define SLAM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SLAM_HETERO_CAL_CALLS 6u
#define SLAM_HETERO_RATE_WEIGHT 0.25
#define SLAM_HETERO_SNAP_RATIO 1.35
#define SLAM_HETERO_OH_CAP_NS 250000ull
#define SLAM_HETERO_MIN_FRAC 0.20
#define SLAM_HETERO_MAX_FRAC 0.96
#define SLAM_HETERO_HYSTERESIS 0.015
#define SLAM_RED_TG 256u
#define SLAM_MAX_RED_GROUPS 1024u
#define SLAM_BA_CAM_TG 128u
#define SLAM_BA_PT_TG 128u
#define SLAM_PGO_TG 128u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_slam_mode m)
{
    return m >= BM_SLAM_AUTO && m <= BM_SLAM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) {
        return 0;
    }
    if (off > buf.length || bytes > buf.length - off) {
        return 0;
    }
    return 1;
}

typedef struct mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mtl_range;

static inline int mtl_ranges_overlap(mtl_range a, mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) {
        return (b.off - a.off) < a.len;
    }
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mtl_range *outs, size_t n_outs,
                              const mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) {
            continue;
        }
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) {
                return 1;
            }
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
    if (r == 0ull) {
        return 1ull;
    }
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) {
        return 1ull;
    }
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return (s > 0.0) ? (uint64_t)(s * 1e9) : 0ull;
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

static inline uint32_t red_groups_for(uint32_t n)
{
    uint32_t g = (n + SLAM_RED_TG * 4u - 1u) / (SLAM_RED_TG * 4u);
    if (g < 1u) g = 1u;
    if (g > SLAM_MAX_RED_GROUPS) g = SLAM_MAX_RED_GROUPS;
    return g;
}

// ---------------------------------------------------------------------------
// Host <-> MSL Exact Parameter & State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_imu_p {
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n_samples;
    uint32_t flags; // bit0=dt_arr, bit1=bias_g, bit2=bias_a, bit3=cov, bit4=jac
    float dt_const;
    float sigma_g;
    float sigma_a;
    uint32_t pad0;
} gpu_imu_p;

typedef struct gpu_reproj_p {
    uint32_t o_start;
    uint32_t o_end;
    uint32_t n_cams;
    uint32_t n_pts;
    uint32_t flags; // bit0=j_cam, bit1=j_pt, bit2=weight, bit3=want_sum
    uint32_t loss;
    uint32_t n_groups;
    uint32_t pad0;
    float fx, fy, cx, cy;
    float k1, k2, p1, p2;
    float hdelta;
    float min_depth;
    float pad1, pad2;
} gpu_reproj_p;

typedef struct gpu_ba_p {
    uint32_t n_cams;
    uint32_t n_pts;
    uint32_t n_obs;
    uint32_t n_fixed;
    uint32_t loss;
    uint32_t fixed_iters;
    uint32_t n_red_obs;
    uint32_t total_pts;
    uint32_t n_red_cam;
    uint32_t pt_groups;
    uint32_t cam_groups;
    uint32_t iter_idx;
    float fx, fy, cx, cy;
    float k1, k2, p1, p2;
    float hdelta;
    float min_depth;
    float lambda_init;
    float lambda_min;
    float lambda_max;
    float pcg_rtol2;
    float cost_rtol;
    float grad_tol;
} gpu_ba_p;

typedef struct gpu_ba_state {
    float cost_init_hi, cost_init_lo;
    float cost_cur_hi, cost_cur_lo;
    float lambda;
    float nu;
    float rz_hi, rz_lo;
    float pq_hi, pq_lo;
    float r2_hi, r2_lo;
    float tol2;
    float alpha;
    float beta;
    uint32_t err_flags;      // bit0=nonfinite, bit1=range/oob/depth
    uint32_t trial_err;      // per-trial error bitmask
    uint32_t lm_converged;   // 0=running, 1=converged, 2=breakdown
    uint32_t pcg_converged;  // 0=running, 1=converged, 2=breakdown
    uint32_t need_lin;       // 1=run linearize, 0=skip
    uint32_t accepted_step;  // 1=accepted trial, 0=rejected
    uint32_t lm_iters;
    uint32_t lm_accepted;
    uint32_t pcg_total_iters;
    uint32_t pad0, pad1, pad2, pad3;
    // Indirect dispatch buffers (16B aligned, starting at byte offset 112):
    uint32_t ind_lin_cam[4];  // off 112
    uint32_t ind_lin_pt[4];   // off 128
    uint32_t ind_lin_1[4];    // off 144
    uint32_t ind_damp_pt[4];  // off 160
    uint32_t ind_damp_cam[4]; // off 176
    uint32_t ind_damp_1[4];   // off 192
    uint32_t ind_pcg_pt[4];   // off 208
    uint32_t ind_pcg_cam[4];  // off 224
    uint32_t ind_pcg_vec[4];  // off 240
    uint32_t ind_pcg_1[4];    // off 256
    uint32_t ind_trial_obs[4];// off 272
    uint32_t ind_commit_c[4]; // off 288
    uint32_t ind_commit_p[4]; // off 304
    uint32_t ind_retract_c[4];// off 320
} gpu_ba_state;

typedef struct gpu_pgo_p {
    uint32_t n_poses;
    uint32_t n_edges;
    uint32_t n_fixed;
    uint32_t loss;
    uint32_t has_info;
    uint32_t fixed_iters;
    uint32_t edge_groups;
    uint32_t pose_groups;
    uint32_t iter_idx;
    uint32_t pad0;
    float hdelta;
    float lambda_init;
    float lambda_min;
    float lambda_max;
    float pcg_rtol2;
    float cost_rtol;
    float grad_tol;
    float pad1;
} gpu_pgo_p;

typedef struct gpu_pgo_state {
    float cost_init_hi, cost_init_lo;
    float cost_cur_hi, cost_cur_lo;
    float lambda;
    float nu;
    float rz_hi, rz_lo;
    float pq_hi, pq_lo;
    float r2_hi, r2_lo;
    float tol2;
    float alpha;
    float beta;
    uint32_t err_flags;
    uint32_t trial_err;
    uint32_t lm_converged;
    uint32_t pcg_converged;
    uint32_t need_lin;
    uint32_t accepted_step;
    uint32_t lm_iters;
    uint32_t lm_accepted;
    uint32_t pcg_total_iters;
    uint32_t pad0, pad1, pad2, pad3;
    // Indirect dispatch buffers (16B aligned, starting at byte offset 112):
    uint32_t ind_lin_e[4];   // off 112
    uint32_t ind_lin_p[4];   // off 128
    uint32_t ind_lin_1[4];   // off 144
    uint32_t ind_damp_p[4];  // off 160
    uint32_t ind_damp_e[4];  // off 176
    uint32_t ind_damp_1[4];  // off 192
    uint32_t ind_pcg_p[4];   // off 208
    uint32_t ind_pcg_1[4];   // off 224
    uint32_t ind_commit_p[4];// off 240
} gpu_pgo_state;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal 3.1 Shaders (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *slam_metal_source(void)
{
    static const char src_part1[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define SLAM_DAMP_FLOOR 1e-6f\n"
        "#define SLAM_RED_TG 256u\n"
        "#define SLAM_BA_CAM_TG 128u\n"
        "#define SLAM_BA_PT_TG 128u\n"
        "#define SLAM_PGO_TG 128u\n"
        "\n"
        "struct ImuP {\n"
        "    uint b_start; uint b_end; uint n_samples; uint flags;\n"
        "    float dt_const; float sigma_g; float sigma_a; uint pad0;\n"
        "};\n"
        "struct ReprojP {\n"
        "    uint o_start; uint o_end; uint n_cams; uint n_pts;\n"
        "    uint flags; uint loss; uint n_groups; uint pad0;\n"
        "    float fx; float fy; float cx; float cy;\n"
        "    float k1; float k2; float p1; float p2;\n"
        "    float hdelta; float min_depth; float pad1; float pad2;\n"
        "};\n"
        "struct BaP {\n"
        "    uint n_cams; uint n_pts; uint n_obs; uint n_fixed;\n"
        "    uint loss; uint fixed_iters; uint n_red_obs; uint total_pts;\n"
        "    uint n_red_cam; uint pt_groups; uint cam_groups; uint iter_idx;\n"
        "    float fx; float fy; float cx; float cy;\n"
        "    float k1; float k2; float p1; float p2;\n"
        "    float hdelta; float min_depth; float lambda_init; float lambda_min;\n"
        "    float lambda_max; float pcg_rtol2; float cost_rtol; float grad_tol;\n"
        "};\n"
        "struct BaState {\n"
        "    float cost_init_hi; float cost_init_lo;\n"
        "    float cost_cur_hi; float cost_cur_lo;\n"
        "    float lambda; float nu;\n"
        "    float rz_hi; float rz_lo; float pq_hi; float pq_lo;\n"
        "    float r2_hi; float r2_lo; float tol2; float alpha; float beta;\n"
        "    uint err_flags; uint trial_err; uint lm_converged; uint pcg_converged;\n"
        "    uint need_lin; uint accepted_step; uint lm_iters; uint lm_accepted;\n"
        "    uint pcg_total_iters; uint pad0; uint pad1; uint pad2; uint pad3;\n"
        "    uint ind_lin_cam[4]; uint ind_lin_pt[4]; uint ind_lin_1[4];\n"
        "    uint ind_damp_pt[4]; uint ind_damp_cam[4]; uint ind_damp_1[4];\n"
        "    uint ind_pcg_pt[4]; uint ind_pcg_cam[4]; uint ind_pcg_vec[4];\n"
        "    uint ind_pcg_1[4]; uint ind_trial_obs[4];\n"
        "    uint ind_commit_c[4]; uint ind_commit_p[4];\n"
        "    uint ind_retract_c[4];\n"
        "};\n"
        "struct PgoP {\n"
        "    uint n_poses; uint n_edges; uint n_fixed; uint loss;\n"
        "    uint has_info; uint fixed_iters; uint edge_groups; uint pose_groups;\n"
        "    uint iter_idx; uint pad0;\n"
        "    float hdelta; float lambda_init; float lambda_min; float lambda_max;\n"
        "    float pcg_rtol2; float cost_rtol; float grad_tol; float pad1;\n"
        "};\n"
        "struct PgoState {\n"
        "    float cost_init_hi; float cost_init_lo;\n"
        "    float cost_cur_hi; float cost_cur_lo;\n"
        "    float lambda; float nu;\n"
        "    float rz_hi; float rz_lo; float pq_hi; float pq_lo;\n"
        "    float r2_hi; float r2_lo; float tol2; float alpha; float beta;\n"
        "    uint err_flags; uint trial_err; uint lm_converged; uint pcg_converged;\n"
        "    uint need_lin; uint accepted_step; uint lm_iters; uint lm_accepted;\n"
        "    uint pcg_total_iters; uint pad0; uint pad1; uint pad2; uint pad3;\n"
        "    uint ind_lin_e[4]; uint ind_lin_p[4]; uint ind_lin_1[4];\n"
        "    uint ind_damp_p[4]; uint ind_damp_e[4]; uint ind_damp_1[4];\n"
        "    uint ind_pcg_p[4]; uint ind_pcg_1[4]; uint ind_commit_p[4];\n"
        "};\n"
        "\n"
        "// ---- 48-bit Knuth TwoSum compensated float2 reductions ----\n"
        "static inline float2 dd_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 dd_add(float2 a, float2 b) {\n"
        "    float2 t = dd_two_sum(a.x, b.x);\n"
        "    float2 u = dd_two_sum(t.x, t.y + a.y + b.y);\n"
        "    return u;\n"
        "}\n"
        "static inline float2 dd_add_f(float2 a, float b) {\n"
        "    float2 t = dd_two_sum(a.x, b);\n"
        "    return dd_two_sum(t.x, t.y + a.y);\n"
        "}\n"
        "static inline float2 dd_sub(float2 a, float2 b) {\n"
        "    return dd_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 dd_simd_sum(float2 v) {\n"
        "    for (ushort off = 16; off > 0; off >>= 1) {\n"
        "        float x = simd_shuffle_down(v.x, off);\n"
        "        float y = simd_shuffle_down(v.y, off);\n"
        "        v = dd_add(v, float2(x, y));\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "static inline float2 dd_tg_sum(float2 v, uint lid, uint sgl,\n"
        "                               uint sgid, uint nsg,\n"
        "                               threadgroup float2 *sg_buf) {\n"
        "    v = dd_simd_sum(v);\n"
        "    if (sgl == 0u) sg_buf[sgid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 res = float2(0.0f, 0.0f);\n"
        "    if (sgid == 0u) {\n"
        "        float2 x = (sgl < nsg) ? sg_buf[sgl] : float2(0.0f, 0.0f);\n"
        "        res = dd_simd_sum(x);\n"
        "    }\n"
        "    (void)lid;\n"
        "    return res;\n"
        "}\n"
        "static inline float2 eval_loss(uint loss, float delta, float s) {\n"
        "    if (loss == 0u) return float2(s, 1.0f);\n"
        "    if (loss == 1u) {\n"
        "        float r = sqrt(s);\n"
        "        if (r <= delta) return float2(s, 1.0f);\n"
        "        return float2(2.0f * delta * r - delta * delta, sqrt(delta / r));\n"
        "    }\n"
        "    float c2 = delta * delta;\n"
        "    float rat = s / c2;\n"
        "    return float2(c2 * log(1.0f + rat), rsqrt(1.0f + rat));\n"
        "}\n"
        "\n"
        "// ---- Exact SO(3) / SE(3) Lie-Group Algebra ----\n"
        "static inline void m3_mul(const thread float a[9], const thread float b[9],\n"
        "                          thread float o[9]) {\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        float a0 = a[r * 3 + 0], a1 = a[r * 3 + 1], a2 = a[r * 3 + 2];\n"
        "        o[r * 3 + 0] = a0 * b[0] + a1 * b[3] + a2 * b[6];\n"
        "        o[r * 3 + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];\n"
        "        o[r * 3 + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];\n"
        "    }\n"
        "}\n"
        "static inline void m3_mul_bt(const thread float a[9], const thread float b[9],\n"
        "                             thread float o[9]) {\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        float a0 = a[r * 3 + 0], a1 = a[r * 3 + 1], a2 = a[r * 3 + 2];\n"
        "        o[r * 3 + 0] = a0 * b[0] + a1 * b[1] + a2 * b[2];\n"
        "        o[r * 3 + 1] = a0 * b[3] + a1 * b[4] + a2 * b[5];\n"
        "        o[r * 3 + 2] = a0 * b[6] + a1 * b[7] + a2 * b[8];\n"
        "    }\n"
        "}\n"
        "static inline void m3_mul_at(const thread float a[9], const thread float b[9],\n"
        "                             thread float o[9]) {\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        float a0 = a[r], a1 = a[3 + r], a2 = a[6 + r];\n"
        "        o[r * 3 + 0] = a0 * b[0] + a1 * b[3] + a2 * b[6];\n"
        "        o[r * 3 + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];\n"
        "        o[r * 3 + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];\n"
        "    }\n"
        "}\n"
        "static inline float3 m3_v(const thread float a[9], float3 v) {\n"
        "    return float3(a[0]*v.x + a[1]*v.y + a[2]*v.z,\n"
        "                  a[3]*v.x + a[4]*v.y + a[5]*v.z,\n"
        "                  a[6]*v.x + a[7]*v.y + a[8]*v.z);\n"
        "}\n"
        "static inline void m3_skew(float3 w, thread float o[9]) {\n"
        "    o[0]=0.0f; o[1]=-w.z; o[2]=w.y;\n"
        "    o[3]=w.z;  o[4]=0.0f; o[5]=-w.x;\n"
        "    o[6]=-w.y; o[7]=w.x;  o[8]=0.0f;\n"
        "}\n"
        "static inline void so3_exp(float3 p, thread float r[9]) {\n"
        "    float th2 = dot(p, p);\n"
        "    float ca, cb;\n"
        "    if (th2 < 4e-2f) {\n"
        "        float th4 = th2 * th2, th6 = th4 * th2;\n"
        "        ca = 1.0f - th2*(1.0f/6.0f) + th4*(1.0f/120.0f) - th6*(1.0f/5040.0f);\n"
        "        cb = 0.5f - th2*(1.0f/24.0f) + th4*(1.0f/720.0f) - th6*(1.0f/40320.0f);\n"
        "    } else {\n"
        "        float th = sqrt(th2);\n"
        "        float sh = sin(0.5f * th);\n"
        "        ca = sin(th) / th;\n"
        "        cb = (2.0f * sh * sh) / th2;\n"
        "    }\n"
        "    float xx=p.x*p.x, yy=p.y*p.y, zz=p.z*p.z;\n"
        "    float xy=p.x*p.y, xz=p.x*p.z, yz=p.y*p.z;\n"
        "    r[0]=1.0f-cb*(yy+zz); r[1]=cb*xy-ca*p.z;    r[2]=cb*xz+ca*p.y;\n"
        "    r[3]=cb*xy+ca*p.z;    r[4]=1.0f-cb*(xx+zz); r[5]=cb*yz-ca*p.x;\n"
        "    r[6]=cb*xz-ca*p.y;    r[7]=cb*yz+ca*p.x;    r[8]=1.0f-cb*(xx+yy);\n"
        "}\n"
        "static inline float3 so3_log(const thread float r[9]) {\n"
        "    float3 v = 0.5f * float3(r[7]-r[5], r[2]-r[6], r[3]-r[1]);\n"
        "    float s = length(v);\n"
        "    float c = 0.5f * ((r[0] + r[4] + r[8]) - 1.0f);\n"
        "    float th = atan2(s, c);\n"
        "    if (th < 1e-4f) {\n"
        "        float th2 = th * th;\n"
        "        return (1.0f + th2*(1.0f/6.0f) + th2*th2*(7.0f/360.0f)) * v;\n"
        "    }\n"
        "    if (th < 3.14059265f) {\n"
        "        return (th / s) * v;\n"
        "    }\n"
        "    float omc = max(1.0f - c, 1e-12f);\n"
        "    float3 u = float3(0.0f);\n"
        "    if (r[0] >= r[4] && r[0] >= r[8]) {\n"
        "        float uk = sqrt(max((r[0] - c) / omc, 0.0f));\n"
        "        float inv = uk > 1e-12f ? (1.0f / (2.0f * omc * uk)) : 0.0f;\n"
        "        u = float3(uk, (r[1]+r[3])*inv, (r[2]+r[6])*inv);\n"
        "    } else if (r[4] >= r[8]) {\n"
        "        float uk = sqrt(max((r[4] - c) / omc, 0.0f));\n"
        "        float inv = uk > 1e-12f ? (1.0f / (2.0f * omc * uk)) : 0.0f;\n"
        "        u = float3((r[1]+r[3])*inv, uk, (r[5]+r[7])*inv);\n"
        "    } else {\n"
        "        float uk = sqrt(max((r[8] - c) / omc, 0.0f));\n"
        "        float inv = uk > 1e-12f ? (1.0f / (2.0f * omc * uk)) : 0.0f;\n"
        "        u = float3((r[2]+r[6])*inv, (r[5]+r[7])*inv, uk);\n"
        "    }\n"
        "    float un = length(u);\n"
        "    if (un > 1e-12f) u /= un;\n"
        "    if (s > 1e-12f && dot(u, v) < 0.0f) u = -u;\n"
        "    return th * u;\n"
        "}\n"
        "static inline void so3_jr(float3 p, thread float jr[9]) {\n"
        "    float th2 = dot(p, p);\n"
        "    float cb, cc;\n"
        "    if (th2 < 4e-2f) {\n"
        "        float th4 = th2 * th2, th6 = th4 * th2;\n"
        "        cb = 0.5f - th2*(1.0f/24.0f) + th4*(1.0f/720.0f) - th6*(1.0f/40320.0f);\n"
        "        cc = (1.0f/6.0f) - th2*(1.0f/120.0f) + th4*(1.0f/5040.0f) - th6*(1.0f/362880.0f);\n"
        "    } else {\n"
        "        float th = sqrt(th2);\n"
        "        float sh = sin(0.5f * th);\n"
        "        cb = (2.0f * sh * sh) / th2;\n"
        "        cc = (th - sin(th)) / (th2 * th);\n"
        "    }\n"
        "    float xx=p.x*p.x, yy=p.y*p.y, zz=p.z*p.z;\n"
        "    float xy=p.x*p.y, xz=p.x*p.z, yz=p.y*p.z;\n"
        "    jr[0]=1.0f-cc*(yy+zz); jr[1]=cc*xy+cb*p.z;    jr[2]=cc*xz-cb*p.y;\n"
        "    jr[3]=cc*xy-cb*p.z;    jr[4]=1.0f-cc*(xx+zz); jr[5]=cc*yz+cb*p.x;\n"
        "    jr[6]=cc*xz+cb*p.y;    jr[7]=cc*yz-cb*p.x;    jr[8]=1.0f-cc*(xx+yy);\n"
        "}\n"
        "static inline void so3_jr_inv(float3 p, thread float jri[9]) {\n"
        "    float th2 = dot(p, p);\n"
        "    float cd;\n"
        "    if (th2 < 4e-2f) {\n"
        "        float th4 = th2 * th2, th6 = th4 * th2;\n"
        "        cd = (1.0f/12.0f) + th2*(1.0f/720.0f) + th4*(1.0f/30240.0f) + th6*(1.0f/1209600.0f);\n"
        "    } else {\n"
        "        float th = sqrt(th2);\n"
        "        float h = 0.5f * th;\n"
        "        float sh = sin(h), ch = cos(h);\n"
        "        float coth = abs(sh) > 1e-12f ? (ch / sh) : 0.0f;\n"
        "        cd = (1.0f - h * coth) / th2;\n"
        "    }\n"
        "    float xx=p.x*p.x, yy=p.y*p.y, zz=p.z*p.z;\n"
        "    float xy=p.x*p.y, xz=p.x*p.z, yz=p.y*p.z;\n"
        "    jri[0]=1.0f-cd*(yy+zz); jri[1]=cd*xy-0.5f*p.z;  jri[2]=cd*xz+0.5f*p.y;\n"
        "    jri[3]=cd*xy+0.5f*p.z;  jri[4]=1.0f-cd*(xx+zz); jri[5]=cd*yz-0.5f*p.x;\n"
        "    jri[6]=cd*xz-0.5f*p.y;  jri[7]=cd*yz+0.5f*p.x;  jri[8]=1.0f-cd*(xx+yy);\n"
        "}\n"
        "static inline void se3_exp(const thread float xi[6], thread float T[12]) {\n"
        "    float3 phi = float3(xi[0], xi[1], xi[2]);\n"
        "    float3 rho = float3(xi[3], xi[4], xi[5]);\n"
        "    float jl[9];\n"
        "    so3_exp(phi, T);\n"
        "    so3_jr(-phi, jl);\n"
        "    float3 t = m3_v(jl, rho);\n"
        "    T[9]=t.x; T[10]=t.y; T[11]=t.z;\n"
        "}\n"
        "static inline void se3_log(const thread float T[12], thread float xi[6]) {\n"
        "    float3 phi = so3_log(T);\n"
        "    float jli[9];\n"
        "    so3_jr_inv(-phi, jli);\n"
        "    float3 rho = m3_v(jli, float3(T[9], T[10], T[11]));\n"
        "    xi[0]=phi.x; xi[1]=phi.y; xi[2]=phi.z;\n"
        "    xi[3]=rho.x; xi[4]=rho.y; xi[5]=rho.z;\n"
        "}\n"
        "static inline void se3_compose(const thread float a[12], const thread float b[12],\n"
        "                               thread float o[12]) {\n"
        "    float rr[9];\n"
        "    m3_mul(a, b, rr);\n"
        "    float3 tt = m3_v(a, float3(b[9], b[10], b[11])) + float3(a[9], a[10], a[11]);\n"
        "    for (int i = 0; i < 9; i++) o[i] = rr[i];\n"
        "    o[9]=tt.x; o[10]=tt.y; o[11]=tt.z;\n"
        "}\n"
        "static inline void se3_inv(const thread float a[12], thread float o[12]) {\n"
        "    float rt[9];\n"
        "    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) rt[r*3+c] = a[c*3+r];\n"
        "    float3 ti = -m3_v(rt, float3(a[9], a[10], a[11]));\n"
        "    for (int i = 0; i < 9; i++) o[i] = rt[i];\n"
        "    o[9]=ti.x; o[10]=ti.y; o[11]=ti.z;\n"
        "}\n"
        "static inline void chol3_inv(const thread float a[6], thread float inv[6]) {\n"
        "    float l00 = sqrt(max(a[0], 1e-30f));\n"
        "    float l10 = a[1] / l00;\n"
        "    float l20 = a[2] / l00;\n"
        "    float l11 = sqrt(max(a[3] - l10*l10, 1e-30f));\n"
        "    float l21 = (a[4] - l20*l10) / l11;\n"
        "    float l22 = sqrt(max(a[5] - l20*l20 - l21*l21, 1e-30f));\n"
        "    float m00 = 1.0f/l00, m11 = 1.0f/l11, m22 = 1.0f/l22;\n"
        "    float m10 = -l10*m00*m11;\n"
        "    float m21 = -l21*m11*m22;\n"
        "    float m20 = -(l20*m00 + l21*m10)*m22;\n"
        "    inv[0] = m00*m00 + m10*m10 + m20*m20;\n"
        "    inv[1] = m10*m11 + m20*m21;\n"
        "    inv[2] = m20*m22;\n"
        "    inv[3] = m11*m11 + m21*m21;\n"
        "    inv[4] = m21*m22;\n"
        "    inv[5] = m22*m22;\n"
        "}\n"
        "static inline int s6_idx(int r, int c) {\n"
        "    if (r > c) { int t = r; r = c; c = t; }\n"
        "    return r * 6 - (r * (r - 1)) / 2 + (c - r);\n"
        "}\n"
        "static inline void chol6_inv(const thread float a[21], thread float inv[21]) {\n"
        "    float l[36];\n"
        "    for (int i = 0; i < 36; i++) l[i] = 0.0f;\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        for (int j = 0; j <= i; j++) {\n"
        "            float s = a[s6_idx(j, i)];\n"
        "            for (int k = 0; k < j; k++) s -= l[i*6+k]*l[j*6+k];\n"
        "            l[i*6+j] = (i == j) ? sqrt(max(s, 1e-30f)) : (s / l[j*6+j]);\n"
        "        }\n"
        "    }\n"
        "    float m[36];\n"
        "    for (int i = 0; i < 36; i++) m[i] = 0.0f;\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        m[i*6+i] = 1.0f / l[i*6+i];\n"
        "        for (int j = 0; j < i; j++) {\n"
        "            float s = 0.0f;\n"
        "            for (int k = j; k < i; k++) s += l[i*6+k]*m[k*6+j];\n"
        "            m[i*6+j] = -s * m[i*6+i];\n"
        "        }\n"
        "    }\n"
        "    int idx = 0;\n"
        "    for (int r = 0; r < 6; r++) {\n"
        "        for (int c = r; c < 6; c++) {\n"
        "            float s = 0.0f;\n"
        "            for (int k = c; k < 6; k++) s += m[k*6+r]*m[k*6+c];\n"
        "            inv[idx++] = s;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "static inline void s6_mv(const device float *m, const thread float v[6],\n"
        "                         thread float o[6]) {\n"
        "    o[0] = m[0]*v[0]+m[1]*v[1]+m[2]*v[2]+m[3]*v[3]+m[4]*v[4]+m[5]*v[5];\n"
        "    o[1] = m[1]*v[0]+m[6]*v[1]+m[7]*v[2]+m[8]*v[3]+m[9]*v[4]+m[10]*v[5];\n"
        "    o[2] = m[2]*v[0]+m[7]*v[1]+m[11]*v[2]+m[12]*v[3]+m[13]*v[4]+m[14]*v[5];\n"
        "    o[3] = m[3]*v[0]+m[8]*v[1]+m[12]*v[2]+m[15]*v[3]+m[16]*v[4]+m[17]*v[5];\n"
        "    o[4] = m[4]*v[0]+m[9]*v[1]+m[13]*v[2]+m[16]*v[3]+m[18]*v[4]+m[19]*v[5];\n"
        "    o[5] = m[5]*v[0]+m[10]*v[1]+m[14]*v[2]+m[17]*v[3]+m[19]*v[4]+m[20]*v[5];\n"
        "}\n"
        "\n"
        "// ---- Utility kernels ----\n"
        "kernel void slam_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                          constant uint &n [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) dst[gid] = 0u;\n"
        "}\n"
        "kernel void slam_scan_blocks(const device uint *src [[buffer(0)]],\n"
        "                             device uint *dst [[buffer(1)]],\n"
        "                             device uint *blk_sums [[buffer(2)]],\n"
        "                             constant uint &n [[buffer(3)]],\n"
        "                             uint gid [[thread_position_in_grid]],\n"
        "                             uint lid [[thread_position_in_threadgroup]],\n"
        "                             uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint sm[256];\n"
        "    uint val = (gid < n) ? src[gid] : 0u;\n"
        "    sm[lid] = val;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 1u; off < 256u; off <<= 1u) {\n"
        "        uint t = (lid >= off) ? sm[lid - off] : 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[lid] += t;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (gid < n) dst[gid] = sm[lid] - val;\n"
        "    if (lid == 255u) blk_sums[tgid] = sm[255];\n"
        "}\n"
        "kernel void slam_scan_top(device uint *blk_sums [[buffer(0)]],\n"
        "                          device uint *total_out [[buffer(1)]],\n"
        "                          constant uint &nb [[buffer(2)]],\n"
        "                          uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint carry;\n"
        "    if (lid == 0u) carry = 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup uint sm[256];\n"
        "    for (uint base = 0u; base < nb; base += 256u) {\n"
        "        uint idx = base + lid;\n"
        "        uint val = (idx < nb) ? blk_sums[idx] : 0u;\n"
        "        sm[lid] = val;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = 1u; off < 256u; off <<= 1u) {\n"
        "            uint t = (lid >= off) ? sm[lid - off] : 0u;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sm[lid] += t;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (idx < nb) blk_sums[idx] = carry + (sm[lid] - val);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) carry += sm[255];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) total_out[0] = carry;\n"
        "}\n"
        "kernel void slam_scan_add(device uint *dst [[buffer(0)]],\n"
        "                          device uint *cur_out [[buffer(1)]],\n"
        "                          const device uint *blk_sums [[buffer(2)]],\n"
        "                          const device uint *total_in [[buffer(3)]],\n"
        "                          constant uint &n [[buffer(4)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    if (gid < n) {\n"
        "        uint v = dst[gid] + blk_sums[tgid];\n"
        "        dst[gid] = v;\n"
        "        cur_out[gid] = v;\n"
        "    }\n"
        "    if (gid == 0u) dst[n] = total_in[0];\n"
        "}\n"
        "\n"
        "// ---- Pillar 1: Batched On-Manifold Forster IMU Preintegration ----\n"
        "// 1 simdgroup (32 threads) = 32 intervals; TG SRAM holds cov[45][32] &\n"
        "// jac[45][32] bank-conflict-free (11.25 KiB) + 4-sample coalesced staging.\n"
        "kernel void slam_imu_preint_f32(\n"
        "    const device float *gyro [[buffer(0)]],\n"
        "    const device float *accel [[buffer(1)]],\n"
        "    const device float *dt_arr [[buffer(2)]],\n"
        "    const device float *bias_g [[buffer(3)]],\n"
        "    const device float *bias_a [[buffer(4)]],\n"
        "    device float *dr_out [[buffer(5)]],\n"
        "    device float *dv_out [[buffer(6)]],\n"
        "    device float *dp_out [[buffer(7)]],\n"
        "    device float *cov_out [[buffer(8)]],\n"
        "    device float *jac_out [[buffer(9)]],\n"
        "    device atomic_uint *err_buf [[buffer(10)]],\n"
        "    constant ImuP &P [[buffer(11)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint b0 = P.b_start + tgid * 32u;\n"
        "    const uint b = b0 + lid;\n"
        "    const bool active = (b < P.b_end);\n"
        "    const uint ns = P.n_samples;\n"
        "    const bool has_dt = (P.flags & 1u) != 0u;\n"
        "    const bool has_bg = (P.flags & 2u) != 0u;\n"
        "    const bool has_ba = (P.flags & 4u) != 0u;\n"
        "    const bool want_cov = (P.flags & 8u) != 0u;\n"
        "    const bool want_jac = (P.flags & 16u) != 0u;\n"
        "\n"
        "    threadgroup float tg_cov[45][32];\n"
        "    threadgroup float tg_jac[45][32];\n"
        "    threadgroup float tg_g[32][12];\n"
        "    threadgroup float tg_a[32][12];\n"
        "\n"
        "    if (want_cov) {\n"
        "        for (uint i = 0u; i < 45u; i++) tg_cov[i][lid] = 0.0f;\n"
        "    }\n"
        "    if (want_jac) {\n"
        "        for (uint i = 0u; i < 45u; i++) tg_jac[i][lid] = 0.0f;\n"
        "    }\n"
        "    float3 bg = float3(0.0f), ba = float3(0.0f);\n"
        "    uint lerr = 0u;\n"
        "    if (active) {\n"
        "        if (has_bg) {\n"
        "            bg = float3(bias_g[3u*b], bias_g[3u*b+1u], bias_g[3u*b+2u]);\n"
        "            if (!all(isfinite(bg))) lerr |= 1u;\n"
        "        }\n"
        "        if (has_ba) {\n"
        "            ba = float3(bias_a[3u*b], bias_a[3u*b+1u], bias_a[3u*b+2u]);\n"
        "            if (!all(isfinite(ba))) lerr |= 1u;\n"
        "        }\n"
        "    }\n"
        "    float dR[9] = {1,0,0, 0,1,0, 0,0,1};\n"
        "    float3 dv = float3(0.0f), dp = float3(0.0f);\n"
        "    const float sg2 = P.sigma_g * P.sigma_g;\n"
        "    const float sa2 = P.sigma_a * P.sigma_a;\n"
        "    const uint b_cnt = (b0 < P.b_end) ? min(32u, P.b_end - b0) : 0u;\n"
        "\n"
        "    for (uint k0 = 0u; k0 < ns; k0 += 4u) {\n"
        "        const uint ch = min(4u, ns - k0);\n"
        "        const uint ch3 = ch * 3u;\n"
        "        for (uint s = 0u; s < b_cnt; s++) {\n"
        "            const ulong base = ((ulong)(b0 + s) * (ulong)ns + (ulong)k0) * 3ul;\n"
        "            if (lid < ch3) tg_g[s][lid] = gyro[base + lid];\n"
        "            if (lid >= 16u && (lid - 16u) < ch3) tg_a[s][lid - 16u] = accel[base + (lid - 16u)];\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (active && lerr == 0u) {\n"
        "            for (uint q = 0u; q < ch; q++) {\n"
        "                const uint k = k0 + q;\n"
        "                float dt = has_dt ? dt_arr[(ulong)b * (ulong)ns + (ulong)k] : P.dt_const;\n"
        "                if (!isfinite(dt)) { lerr |= 1u; break; }\n"
        "                if (dt <= 0.0f || dt > 1e6f || dt < 1e-12f) { lerr |= 2u; break; }\n"
        "                float3 gv = float3(tg_g[lid][3u*q], tg_g[lid][3u*q+1u], tg_g[lid][3u*q+2u]);\n"
        "                float3 av = float3(tg_a[lid][3u*q], tg_a[lid][3u*q+1u], tg_a[lid][3u*q+2u]);\n"
        "                if (!all(isfinite(gv)) || !all(isfinite(av))) { lerr |= 1u; break; }\n"
        "                float3 w = gv - bg;\n"
        "                float3 a = av - ba;\n"
        "                float3 phi = w * dt;\n"
        "                if (!all(isfinite(phi)) || !all(isfinite(a))) { lerr |= 1u; break; }\n"
        "                float dR_step[9], jr_step[9];\n"
        "                so3_exp(phi, dR_step);\n"
        "                if (want_cov || want_jac) so3_jr(phi, jr_step);\n"
        "                float hdt = 0.5f * dt;\n"
        "                float hdt2 = hdt * dt;\n"
        "                float f_vr[9], f_pr[9];\n"
        "                if (want_cov || want_jac) {\n"
        "                    float ax_sk[9], dR_ax[9];\n"
        "                    m3_skew(a, ax_sk);\n"
        "                    m3_mul(dR, ax_sk, dR_ax);\n"
        "                    for (int i = 0; i < 9; i++) {\n"
        "                        f_vr[i] = -dR_ax[i] * dt;\n"
        "                        f_pr[i] = -dR_ax[i] * hdt2;\n"
        "                    }\n"
        "                }\n"
        "                if (want_jac) {\n"
        "                    float jr_bg[9], a_bg[9], njr[9];\n"
        "                    for (int i = 0; i < 9; i++) jr_bg[i] = tg_jac[i][lid];\n"
        "                    m3_mul(f_vr, jr_bg, a_bg);\n"
        "                    for (int i = 0; i < 9; i++) {\n"
        "                        float jvbg = tg_jac[9+i][lid];\n"
        "                        float jvba = tg_jac[18+i][lid];\n"
        "                        tg_jac[27+i][lid] += jvbg * dt + a_bg[i] * hdt;\n"
        "                        tg_jac[36+i][lid] += jvba * dt - dR[i] * hdt2;\n"
        "                        tg_jac[9+i][lid] = jvbg + a_bg[i];\n"
        "                        tg_jac[18+i][lid] = jvba - dR[i] * dt;\n"
        "                    }\n"
        "                    m3_mul_at(dR_step, jr_bg, njr);\n"
        "                    for (int i = 0; i < 9; i++) tg_jac[i][lid] = njr[i] - jr_step[i] * dt;\n"
        "                }\n"
        "                if (want_cov) {\n"
        "                    // Unpack symmetric blocks c00(0..5), c01(6..14), c02(15..23),\n"
        "                    // c11(24..29), c12(30..38), c22(39..44)\n"
        "                    float c00[9], c01[9], c02[9], c11[9], c12[9], c22[9];\n"
        "                    c00[0]=tg_cov[0][lid]; c00[1]=tg_cov[1][lid]; c00[2]=tg_cov[2][lid];\n"
        "                    c00[3]=c00[1];         c00[4]=tg_cov[3][lid]; c00[5]=tg_cov[4][lid];\n"
        "                    c00[6]=c00[2];         c00[7]=c00[5];         c00[8]=tg_cov[5][lid];\n"
        "                    for (int i = 0; i < 9; i++) {\n"
        "                        c01[i] = tg_cov[6+i][lid];\n"
        "                        c02[i] = tg_cov[15+i][lid];\n"
        "                        c12[i] = tg_cov[30+i][lid];\n"
        "                    }\n"
        "                    c11[0]=tg_cov[24][lid]; c11[1]=tg_cov[25][lid]; c11[2]=tg_cov[26][lid];\n"
        "                    c11[3]=c11[1];          c11[4]=tg_cov[27][lid]; c11[5]=tg_cov[28][lid];\n"
        "                    c11[6]=c11[2];          c11[7]=c11[5];          c11[8]=tg_cov[29][lid];\n"
        "                    c22[0]=tg_cov[39][lid]; c22[1]=tg_cov[40][lid]; c22[2]=tg_cov[41][lid];\n"
        "                    c22[3]=c22[1];          c22[4]=tg_cov[42][lid]; c22[5]=tg_cov[43][lid];\n"
        "                    c22[6]=c22[2];          c22[7]=c22[5];          c22[8]=tg_cov[44][lid];\n"
        "                    float f_rr[9];\n"
        "                    for (int r=0; r<3; r++) for (int c=0; c<3; c++) f_rr[r*3+c] = dR_step[c*3+r];\n"
        "                    float vr_c00[9], vr_c01[9], vr_c02[9], c00_vrt[9], tmp0[9], tmp1[9];\n"
        "                    m3_mul(f_vr, c00, vr_c00);\n"
        "                    m3_mul(f_vr, c01, vr_c01);\n"
        "                    m3_mul(f_vr, c02, vr_c02);\n"
        "                    m3_mul_bt(c00, f_vr, c00_vrt);\n"
        "                    // n00\n"
        "                    m3_mul(f_rr, c00, tmp0); m3_mul_bt(tmp0, f_rr, tmp1);\n"
        "                    float q_rr[9]; m3_mul_bt(jr_step, jr_step, q_rr);\n"
        "                    float sg2_dt = sg2 * dt;\n"
        "                    for (int i=0; i<9; i++) tmp1[i] += sg2_dt * q_rr[i];\n"
        "                    tg_cov[0][lid] = tmp1[0];\n"
        "                    tg_cov[1][lid] = 0.5f*(tmp1[1]+tmp1[3]);\n"
        "                    tg_cov[2][lid] = 0.5f*(tmp1[2]+tmp1[6]);\n"
        "                    tg_cov[3][lid] = tmp1[4];\n"
        "                    tg_cov[4][lid] = 0.5f*(tmp1[5]+tmp1[7]);\n"
        "                    tg_cov[5][lid] = tmp1[8];\n"
        "                    // n01\n"
        "                    for (int i=0; i<9; i++) tmp0[i] = c00_vrt[i] + c01[i];\n"
        "                    m3_mul(f_rr, tmp0, tmp1);\n"
        "                    for (int i=0; i<9; i++) tg_cov[6+i][lid] = tmp1[i];\n"
        "                    // n02\n"
        "                    for (int i=0; i<9; i++) tmp0[i] = c00_vrt[i]*hdt + dt*c01[i] + c02[i];\n"
        "                    m3_mul(f_rr, tmp0, tmp1);\n"
        "                    for (int i=0; i<9; i++) tg_cov[15+i][lid] = tmp1[i];\n"
        "                    // n11\n"
        "                    m3_mul_bt(vr_c00, f_vr, tmp0);\n"
        "                    float sa2_dt = sa2 * dt;\n"
        "                    for (int r=0; r<3; r++) for (int c=0; c<3; c++) {\n"
        "                        int rc=r*3+c, cr=c*3+r;\n"
        "                        tmp1[rc] = tmp0[rc] + vr_c01[rc] + vr_c01[cr] + c11[rc] + (r==c ? sa2_dt : 0.0f);\n"
        "                    }\n"
        "                    tg_cov[24][lid] = tmp1[0];\n"
        "                    tg_cov[25][lid] = 0.5f*(tmp1[1]+tmp1[3]);\n"
        "                    tg_cov[26][lid] = 0.5f*(tmp1[2]+tmp1[6]);\n"
        "                    tg_cov[27][lid] = tmp1[4];\n"
        "                    tg_cov[28][lid] = 0.5f*(tmp1[5]+tmp1[7]);\n"
        "                    tg_cov[29][lid] = tmp1[8];\n"
        "                    // n12\n"
        "                    m3_mul_bt(vr_c00, f_pr, tmp0);\n"
        "                    float c01t[9], c01t_prt[9];\n"
        "                    for (int r=0; r<3; r++) for (int c=0; c<3; c++) c01t[r*3+c] = c01[c*3+r];\n"
        "                    m3_mul_bt(c01t, f_pr, c01t_prt);\n"
        "                    float q_vp = 0.5f * sa2_dt * dt;\n"
        "                    for (int r=0; r<3; r++) for (int c=0; c<3; c++) {\n"
        "                        int rc=r*3+c;\n"
        "                        tg_cov[30+rc][lid] = tmp0[rc] + c01t_prt[rc] + dt*(vr_c01[rc]+c11[rc]) + vr_c02[rc] + c12[rc] + (r==c ? q_vp : 0.0f);\n"
        "                    }\n"
        "                    // n22\n"
        "                    for (int i=0; i<9; i++) tmp0[i] = vr_c00[i] * hdt;\n"
        "                    m3_mul_bt(tmp0, f_pr, tmp1);\n"
        "                    float dt2 = dt * dt, q_pp = 0.25f * sa2_dt * dt2;\n"
        "                    float n22[9];\n"
        "                    for (int r=0; r<3; r++) for (int c=0; c<3; c++) {\n"
        "                        int rc=r*3+c, cr=c*3+r;\n"
        "                        n22[rc] = tmp1[rc] + hdt2*(vr_c01[rc]+vr_c01[cr]) + hdt*(vr_c02[rc]+vr_c02[cr]) + dt2*c11[rc] + dt*(c12[rc]+c12[cr]) + c22[rc] + (r==c ? q_pp : 0.0f);\n"
        "                    }\n"
        "                    tg_cov[39][lid] = n22[0];\n"
        "                    tg_cov[40][lid] = 0.5f*(n22[1]+n22[3]);\n"
        "                    tg_cov[41][lid] = 0.5f*(n22[2]+n22[6]);\n"
        "                    tg_cov[42][lid] = n22[4];\n"
        "                    tg_cov[43][lid] = 0.5f*(n22[5]+n22[7]);\n"
        "                    tg_cov[44][lid] = n22[8];\n"
        "                }\n"
        "                float3 dRa = m3_v(dR, a);\n"
        "                dp += dv * dt + dRa * hdt2;\n"
        "                dv += dRa * dt;\n"
        "                float dRn[9];\n"
        "                m3_mul(dR, dR_step, dRn);\n"
        "                for (int i = 0; i < 9; i++) dR[i] = dRn[i];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        if (lerr == 0u && (!all(isfinite(dp)) || !all(isfinite(dv)))) lerr |= 1u;\n"
        "        if (lerr == 0u && want_cov &&\n"
        "            (!isfinite(tg_cov[0][lid]) || !isfinite(tg_cov[24][lid]) || !isfinite(tg_cov[39][lid]))) {\n"
        "            lerr |= 1u;\n"
        "        }\n"
        "        if (lerr != 0u) {\n"
        "            atomic_fetch_or_explicit(err_buf, lerr, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        for (int i = 0; i < 9; i++) dr_out[(ulong)b * 9ul + i] = dR[i];\n"
        "        dv_out[(ulong)b*3ul+0ul] = dv.x; dv_out[(ulong)b*3ul+1ul] = dv.y; dv_out[(ulong)b*3ul+2ul] = dv.z;\n"
        "        dp_out[(ulong)b*3ul+0ul] = dp.x; dp_out[(ulong)b*3ul+1ul] = dp.y; dp_out[(ulong)b*3ul+2ul] = dp.z;\n"
        "        if (want_cov) {\n"
        "            device float *co = cov_out + (ulong)b * 81ul;\n"
        "            float c00[9] = {tg_cov[0][lid], tg_cov[1][lid], tg_cov[2][lid],\n"
        "                            tg_cov[1][lid], tg_cov[3][lid], tg_cov[4][lid],\n"
        "                            tg_cov[2][lid], tg_cov[4][lid], tg_cov[5][lid]};\n"
        "            float c11[9] = {tg_cov[24][lid], tg_cov[25][lid], tg_cov[26][lid],\n"
        "                            tg_cov[25][lid], tg_cov[27][lid], tg_cov[28][lid],\n"
        "                            tg_cov[26][lid], tg_cov[28][lid], tg_cov[29][lid]};\n"
        "            float c22[9] = {tg_cov[39][lid], tg_cov[40][lid], tg_cov[41][lid],\n"
        "                            tg_cov[40][lid], tg_cov[42][lid], tg_cov[43][lid],\n"
        "                            tg_cov[41][lid], tg_cov[43][lid], tg_cov[44][lid]};\n"
        "            for (int r = 0; r < 3; r++) {\n"
        "                for (int c = 0; c < 3; c++) {\n"
        "                    co[r*9 + c] = c00[r*3+c];\n"
        "                    co[r*9 + (c+3)] = tg_cov[6 + r*3 + c][lid];\n"
        "                    co[r*9 + (c+6)] = tg_cov[15 + r*3 + c][lid];\n"
        "                    co[(r+3)*9 + c] = tg_cov[6 + c*3 + r][lid];\n"
        "                    co[(r+3)*9 + (c+3)] = c11[r*3+c];\n"
        "                    co[(r+3)*9 + (c+6)] = tg_cov[30 + r*3 + c][lid];\n"
        "                    co[(r+6)*9 + c] = tg_cov[15 + c*3 + r][lid];\n"
        "                    co[(r+6)*9 + (c+3)] = tg_cov[30 + c*3 + r][lid];\n"
        "                    co[(r+6)*9 + (c+6)] = c22[r*3+c];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (want_jac) {\n"
        "            device float *jo = jac_out + (ulong)b * 45ul;\n"
        "            for (uint i = 0u; i < 45u; i++) jo[i] = tg_jac[i][lid];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void slam_imu_summary_f32(\n"
        "    const device uint *err_buf [[buffer(0)]],\n"
        "    device float *sum_out [[buffer(1)]],\n"
        "    constant uint &batch [[buffer(2)]],\n"
        "    constant float &dt_tot [[buffer(3)]]) {\n"
        "    uint ef = err_buf[0];\n"
        "    sum_out[0] = dt_tot;\n"
        "    sum_out[1] = 0.0f;\n"
        "    sum_out[2] = float(batch);\n"
        "    sum_out[3] = (ef & 1u) != 0u ? 1.0f : ((ef & 2u) != 0u ? 2.0f : 0.0f);\n"
        "}\n"
        "\n"
        "// ---- Pillar 2: Batched Brown-Conrady Reprojection + Robust Loss + 2x6/2x3 Jacs ----\n"
        "kernel void slam_reproj_jac_f32(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device float *points [[buffer(1)]],\n"
        "    const device uint *obs_cam [[buffer(2)]],\n"
        "    const device uint *obs_pt [[buffer(3)]],\n"
        "    const device float *obs_uv [[buffer(4)]],\n"
        "    device float *res_out [[buffer(5)]],\n"
        "    device float *jc_out [[buffer(6)]],\n"
        "    device float *jp_out [[buffer(7)]],\n"
        "    device float *w_out [[buffer(8)]],\n"
        "    device float2 *part_cost [[buffer(9)]],\n"
        "    device float2 *part_sq [[buffer(10)]],\n"
        "    device atomic_uint *err_buf [[buffer(11)]],\n"
        "    constant ReprojP &P [[buffer(12)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const bool want_jc = (P.flags & 1u) != 0u;\n"
        "    const bool want_jp = (P.flags & 2u) != 0u;\n"
        "    const bool want_w = (P.flags & 4u) != 0u;\n"
        "    const bool want_sum = (P.flags & 8u) != 0u;\n"
        "    const uint stride = P.n_groups * SLAM_RED_TG;\n"
        "    float2 lc = float2(0.0f), lsq = float2(0.0f);\n"
        "    uint lerr = 0u;\n"
        "\n"
        "    for (uint k = P.o_start + tgid * SLAM_RED_TG + lid; k < P.o_end; k += stride) {\n"
        "        uint ci = obs_cam[k];\n"
        "        uint pi = obs_pt[k];\n"
        "        if (ci >= P.n_cams || pi >= P.n_pts) { lerr |= 2u; continue; }\n"
        "        const device float *T = poses + (ulong)ci * 12ul;\n"
        "        const device float *pt = points + (ulong)pi * 3ul;\n"
        "        float px = pt[0], py = pt[1], pz = pt[2];\n"
        "        float r0=T[0], r1=T[1], r2=T[2], r3=T[3], r4=T[4], r5=T[5], r6=T[6], r7=T[7], r8=T[8];\n"
        "        float X = r0*px + r1*py + r2*pz + T[9];\n"
        "        float Y = r3*px + r4*py + r5*pz + T[10];\n"
        "        float Z = r6*px + r7*py + r8*pz + T[11];\n"
        "        float uo = obs_uv[2ul*k], vo = obs_uv[2ul*k+1ul];\n"
        "        if (!isfinite(X) || !isfinite(Y) || !isfinite(Z) || !isfinite(uo) || !isfinite(vo)) {\n"
        "            lerr |= 1u; continue;\n"
        "        }\n"
        "        if (Z < P.min_depth) { lerr |= 2u; continue; }\n"
        "        float iz = 1.0f / Z;\n"
        "        float x = X * iz, y = Y * iz;\n"
        "        float x2 = x*x, y2 = y*y, xy = x*y, r2v = x2 + y2;\n"
        "        float rad = fma(r2v, fma(P.k2, r2v, P.k1), 1.0f);\n"
        "        float xd = fma(x, rad, fma(2.0f*P.p1, xy, P.p2*(r2v + 2.0f*x2)));\n"
        "        float yd = fma(y, rad, fma(P.p1, r2v + 2.0f*y2, 2.0f*P.p2*xy));\n"
        "        float eu = fma(P.fx, xd, P.cx) - uo;\n"
        "        float ev = fma(P.fy, yd, P.cy) - vo;\n"
        "        float s = eu*eu + ev*ev;\n"
        "        if (!isfinite(s)) { lerr |= 1u; continue; }\n"
        "        float2 lw = eval_loss(P.loss, P.hdelta, s);\n"
        "        float w = lw.y;\n"
        "        if (want_sum) {\n"
        "            lc = dd_add_f(lc, 0.5f * lw.x);\n"
        "            lsq = dd_add_f(lsq, s);\n"
        "        }\n"
        "        res_out[2ul*k] = w * eu;\n"
        "        res_out[2ul*k+1ul] = w * ev;\n"
        "        if (want_w) w_out[k] = w;\n"
        "        if (want_jc || want_jp) {\n"
        "            float dr = fma(2.0f*P.k2, r2v, P.k1);\n"
        "            float d00 = rad + 2.0f*x2*dr + 2.0f*P.p1*y + 6.0f*P.p2*x;\n"
        "            float d01 = 2.0f*xy*dr + 2.0f*P.p1*x + 2.0f*P.p2*y;\n"
        "            float d11 = rad + 2.0f*y2*dr + 6.0f*P.p1*y + 2.0f*P.p2*x;\n"
        "            float fx_iz = w * P.fx * iz;\n"
        "            float fy_iz = w * P.fy * iz;\n"
        "            float j00 = fx_iz * d00, j01 = fx_iz * d01;\n"
        "            float j02 = -(j00*x + j01*y);\n"
        "            float j10 = fy_iz * d01, j11 = fy_iz * d11;\n"
        "            float j12 = -(j10*x + j11*y);\n"
        "            if (want_jc) {\n"
        "                device float *jc = jc_out + (ulong)k * 12ul;\n"
        "                jc[0] = -j01*Z + j02*Y; jc[1] = j00*Z - j02*X; jc[2] = -j00*Y + j01*X;\n"
        "                jc[3] = j00; jc[4] = j01; jc[5] = j02;\n"
        "                jc[6] = -j11*Z + j12*Y; jc[7] = j10*Z - j12*X; jc[8] = -j10*Y + j11*X;\n"
        "                jc[9] = j10; jc[10] = j11; jc[11] = j12;\n"
        "            }\n"
        "            if (want_jp) {\n"
        "                device float *jp = jp_out + (ulong)k * 6ul;\n"
        "                jp[0] = j00*r0 + j01*r3 + j02*r6;\n"
        "                jp[1] = j00*r1 + j01*r4 + j02*r7;\n"
        "                jp[2] = j00*r2 + j01*r5 + j02*r8;\n"
        "                jp[3] = j10*r0 + j11*r3 + j12*r6;\n"
        "                jp[4] = j10*r1 + j11*r4 + j12*r7;\n"
        "                jp[5] = j10*r2 + j11*r5 + j12*r8;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lerr != 0u) atomic_fetch_or_explicit(err_buf, lerr, memory_order_relaxed);\n"
        "    if (want_sum) {\n"
        "        threadgroup float2 sg_c[8];\n"
        "        threadgroup float2 sg_s[8];\n"
        "        float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 8u, sg_c);\n"
        "        float2 ts = dd_tg_sum(lsq, lid, sgl, sgid, 8u, sg_s);\n"
        "        if (lid == 0u) { part_cost[tgid] = tc; part_sq[tgid] = ts; }\n"
        "    }\n"
        "}\n"
        "kernel void slam_reproj_reduce_f32(\n"
        "    const device float2 *part_cost [[buffer(0)]],\n"
        "    const device float2 *part_sq [[buffer(1)]],\n"
        "    const device uint *err_buf [[buffer(2)]],\n"
        "    device float *sum_out [[buffer(3)]],\n"
        "    constant uint &ng [[buffer(4)]],\n"
        "    constant uint &n_obs [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lc = float2(0.0f), ls = float2(0.0f);\n"
        "    for (uint i = lid; i < ng; i += SLAM_RED_TG) {\n"
        "        lc = dd_add(lc, part_cost[i]);\n"
        "        ls = dd_add(ls, part_sq[i]);\n"
        "    }\n"
        "    threadgroup float2 sg_c[8];\n"
        "    threadgroup float2 sg_s[8];\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 8u, sg_c);\n"
        "    float2 ts = dd_tg_sum(ls, lid, sgl, sgid, 8u, sg_s);\n"
        "    if (lid == 0u) {\n"
        "        uint ef = err_buf[0];\n"
        "        sum_out[0] = tc.x + tc.y;\n"
        "        sum_out[1] = sqrt(max(ts.x + ts.y, 0.0f) / float(max(n_obs, 1u)));\n"
        "        sum_out[2] = ts.x + ts.y;\n"
        "        sum_out[3] = (ef & 1u) != 0u ? 1.0f : ((ef & 2u) != 0u ? 2.0f : 0.0f);\n"
        "    }\n"
        "}\n";

    static const char src_part2[] =
        "\n"
        "// ---- Pillar 3: Single-CB Matrix-Free Schur-Complement LM Bundle Adjustment ----\n"
        "static inline void ba_zero_all_ind(device BaState *st) {\n"
        "    st->ind_lin_cam[0] = 0u; st->ind_lin_pt[0] = 0u; st->ind_lin_1[0] = 0u;\n"
        "    st->ind_damp_pt[0] = 0u; st->ind_damp_cam[0] = 0u; st->ind_damp_1[0] = 0u;\n"
        "    st->ind_pcg_pt[0] = 0u; st->ind_pcg_cam[0] = 0u;\n"
        "    st->ind_pcg_vec[0] = 0u; st->ind_pcg_1[0] = 0u;\n"
        "    st->ind_trial_obs[0] = 0u;\n"
        "    st->ind_commit_c[0] = 0u; st->ind_commit_p[0] = 0u;\n"
        "    st->ind_retract_c[0] = 0u;\n"
        "}\n"
        "static inline void ba_set_pcg_ind(device BaState *st, constant BaP &P, bool en) {\n"
        "    uint cvec = (P.n_cams + SLAM_RED_TG - 1u) / SLAM_RED_TG;\n"
        "    st->ind_pcg_pt[0] = en ? P.pt_groups : 0u;\n"
        "    st->ind_pcg_cam[0] = en ? P.cam_groups : 0u;\n"
        "    st->ind_pcg_vec[0] = en ? cvec : 0u;\n"
        "    st->ind_pcg_1[0] = en ? 1u : 0u;\n"
        "}\n"
        "static inline void ba_set_iter_ind(device BaState *st, constant BaP &P, bool active, bool lin) {\n"
        "    st->ind_lin_cam[0] = (active && lin) ? P.cam_groups : 0u;\n"
        "    st->ind_lin_pt[0] = (active && lin) ? P.pt_groups : 0u;\n"
        "    st->ind_lin_1[0] = (active && lin) ? 1u : 0u;\n"
        "    st->ind_damp_pt[0] = active ? P.pt_groups : 0u;\n"
        "    st->ind_damp_cam[0] = active ? P.cam_groups : 0u;\n"
        "    st->ind_damp_1[0] = active ? 1u : 0u;\n"
        "    st->ind_trial_obs[0] = active ? P.n_red_obs : 0u;\n"
        "    st->ind_commit_c[0] = active ? ((P.n_cams + 255u) / 256u) : 0u;\n"
        "    st->ind_commit_p[0] = active ? ((P.n_pts + 255u) / 256u) : 0u;\n"
        "    st->ind_retract_c[0] = active ? ((P.n_cams + 255u) / 256u) : 0u;\n"
        "    ba_set_pcg_ind(st, P, false);\n"
        "}\n"
        "kernel void slam_ba_init_state(device BaState *st [[buffer(0)]],\n"
        "                               constant BaP &P [[buffer(1)]]) {\n"
        "    st->cost_init_hi = 0.0f; st->cost_init_lo = 0.0f;\n"
        "    st->cost_cur_hi = 0.0f; st->cost_cur_lo = 0.0f;\n"
        "    st->lambda = P.lambda_init; st->nu = 2.0f;\n"
        "    st->rz_hi = 0.0f; st->rz_lo = 0.0f; st->pq_hi = 0.0f; st->pq_lo = 0.0f;\n"
        "    st->r2_hi = 0.0f; st->r2_lo = 0.0f; st->tol2 = 0.0f;\n"
        "    st->alpha = 0.0f; st->beta = 0.0f;\n"
        "    st->err_flags = 0u; st->trial_err = 0u;\n"
        "    st->lm_converged = 0u; st->pcg_converged = 0u;\n"
        "    st->need_lin = 1u; st->accepted_step = 0u;\n"
        "    st->lm_iters = 0u; st->lm_accepted = 0u; st->pcg_total_iters = 0u;\n"
        "    st->ind_lin_cam[1]=1u; st->ind_lin_cam[2]=1u; st->ind_lin_cam[3]=0u;\n"
        "    st->ind_lin_pt[1]=1u; st->ind_lin_pt[2]=1u; st->ind_lin_pt[3]=0u;\n"
        "    st->ind_lin_1[1]=1u; st->ind_lin_1[2]=1u; st->ind_lin_1[3]=0u;\n"
        "    st->ind_damp_pt[1]=1u; st->ind_damp_pt[2]=1u; st->ind_damp_pt[3]=0u;\n"
        "    st->ind_damp_cam[1]=1u; st->ind_damp_cam[2]=1u; st->ind_damp_cam[3]=0u;\n"
        "    st->ind_damp_1[1]=1u; st->ind_damp_1[2]=1u; st->ind_damp_1[3]=0u;\n"
        "    st->ind_pcg_pt[1]=1u; st->ind_pcg_pt[2]=1u; st->ind_pcg_pt[3]=0u;\n"
        "    st->ind_pcg_cam[1]=1u; st->ind_pcg_cam[2]=1u; st->ind_pcg_cam[3]=0u;\n"
        "    st->ind_pcg_vec[1]=1u; st->ind_pcg_vec[2]=1u; st->ind_pcg_vec[3]=0u;\n"
        "    st->ind_pcg_1[1]=1u; st->ind_pcg_1[2]=1u; st->ind_pcg_1[3]=0u;\n"
        "    st->ind_trial_obs[1]=1u; st->ind_trial_obs[2]=1u; st->ind_trial_obs[3]=0u;\n"
        "    st->ind_commit_c[1]=1u; st->ind_commit_c[2]=1u; st->ind_commit_c[3]=0u;\n"
        "    st->ind_commit_p[1]=1u; st->ind_commit_p[2]=1u; st->ind_commit_p[3]=0u;\n"
        "    st->ind_retract_c[1]=1u; st->ind_retract_c[2]=1u; st->ind_retract_c[3]=0u;\n"
        "    ba_set_iter_ind(st, P, true, true);\n"
        "}\n"
        "kernel void slam_ba_copy_check_f32(\n"
        "    const device float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device atomic_uint *err_ptr [[buffer(2)]],\n"
        "    constant uint &n [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) {\n"
        "        float v = src[gid];\n"
        "        if (!isfinite(v)) atomic_fetch_or_explicit(err_ptr, 1u, memory_order_relaxed);\n"
        "        dst[gid] = v;\n"
        "    }\n"
        "}\n"
        "kernel void slam_ba_count_csr(\n"
        "    const device uint *obs_cam [[buffer(0)]],\n"
        "    const device uint *obs_pt [[buffer(1)]],\n"
        "    device atomic_uint *cam_deg [[buffer(2)]],\n"
        "    device atomic_uint *pt_deg [[buffer(3)]],\n"
        "    device atomic_uint *err_ptr [[buffer(4)]],\n"
        "    constant BaP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_obs) return;\n"
        "    uint c = obs_cam[gid], p = obs_pt[gid];\n"
        "    if (c >= P.n_cams || p >= P.total_pts) {\n"
        "        atomic_fetch_or_explicit(err_ptr, 2u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (p >= P.n_pts) return;\n"
        "    atomic_fetch_add_explicit(&cam_deg[c], 1u, memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&pt_deg[p], 1u, memory_order_relaxed);\n"
        "}\n"
        "kernel void slam_ba_scatter_csr(\n"
        "    const device uint *obs_cam [[buffer(0)]],\n"
        "    const device uint *obs_pt [[buffer(1)]],\n"
        "    const device float *obs_uv [[buffer(2)]],\n"
        "    device atomic_uint *cam_cur [[buffer(3)]],\n"
        "    device atomic_uint *pt_cur [[buffer(4)]],\n"
        "    device uint *cam_obs_pt [[buffer(5)]],\n"
        "    device float2 *cam_obs_uv [[buffer(6)]],\n"
        "    device uint *cam_to_ptpos [[buffer(7)]],\n"
        "    device uint *pt_obs_cam [[buffer(8)]],\n"
        "    const device BaState *st [[buffer(9)]],\n"
        "    constant BaP &P [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_obs || st->err_flags != 0u) return;\n"
        "    uint c = obs_cam[gid], p = obs_pt[gid];\n"
        "    if (c >= P.n_cams || p >= P.n_pts) return;\n"
        "    uint pc = atomic_fetch_add_explicit(&cam_cur[c], 1u, memory_order_relaxed);\n"
        "    uint pp = atomic_fetch_add_explicit(&pt_cur[p], 1u, memory_order_relaxed);\n"
        "    cam_obs_pt[pc] = p;\n"
        "    cam_obs_uv[pc] = float2(obs_uv[2ul*gid], obs_uv[2ul*gid+1ul]);\n"
        "    cam_to_ptpos[pc] = pp;\n"
        "    pt_obs_cam[pp] = c;\n"
        "}\n"
        "kernel void slam_ba_check_setup(device BaState *st [[buffer(0)]],\n"
        "                                constant BaP &P [[buffer(1)]]) {\n"
        "    if (st->err_flags != 0u) {\n"
        "        st->lm_converged = 2u;\n"
        "        ba_zero_all_ind(st);\n"
        "    } else {\n"
        "        ba_set_iter_ind(st, P, true, true);\n"
        "    }\n"
        "}\n"
        "// 1 TG (128 threads = 4 simdgroups) per camera: zero atomics, coalesced!\n"
        "kernel void slam_ba_lin_cam(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device float *points [[buffer(1)]],\n"
        "    const device uint *cam_off [[buffer(2)]],\n"
        "    const device uint *cam_obs_pt [[buffer(3)]],\n"
        "    const device float2 *cam_obs_uv [[buffer(4)]],\n"
        "    const device uint *cam_to_ptpos [[buffer(5)]],\n"
        "    device float4 *obs_jac_cam [[buffer(6)]],\n"
        "    device float4 *obs_jac_pt [[buffer(7)]],\n"
        "    device float2 *pt_res [[buffer(8)]],\n"
        "    device float *u_blk [[buffer(9)]],\n"
        "    device float *g_c [[buffer(10)]],\n"
        "    device float2 *cost_cam [[buffer(11)]],\n"
        "    device atomic_uint *err_ptr [[buffer(12)]],\n"
        "    constant BaP &P [[buffer(13)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint c = tgid;\n"
        "    if (c >= P.n_cams) return;\n"
        "    const device float *T = poses + (ulong)c * 12ul;\n"
        "    float r0=T[0], r1=T[1], r2=T[2], r3=T[3], r4=T[4], r5=T[5], r6=T[6], r7=T[7], r8=T[8];\n"
        "    float tx=T[9], ty=T[10], tz=T[11];\n"
        "    const uint m0 = cam_off[c], m1 = cam_off[c + 1u];\n"
        "    const bool is_free = (c >= P.n_fixed);\n"
        "    float uu[21]; for (int i = 0; i < 21; i++) uu[i] = 0.0f;\n"
        "    float gg[6];  for (int i = 0; i < 6; i++) gg[i] = 0.0f;\n"
        "    float2 lc = float2(0.0f);\n"
        "    uint lerr = 0u;\n"
        "    for (uint m = m0 + lid; m < m1; m += SLAM_BA_CAM_TG) {\n"
        "        uint pi = cam_obs_pt[m];\n"
        "        const device float *pt = points + (ulong)pi * 3ul;\n"
        "        float px = pt[0], py = pt[1], pz = pt[2];\n"
        "        float X = r0*px + r1*py + r2*pz + tx;\n"
        "        float Y = r3*px + r4*py + r5*pz + ty;\n"
        "        float Z = r6*px + r7*py + r8*pz + tz;\n"
        "        float2 uv = cam_obs_uv[m];\n"
        "        if (!isfinite(X) || !isfinite(Y) || !isfinite(Z) || !all(isfinite(uv))) {\n"
        "            lerr |= 1u;\n"
        "            obs_jac_cam[2ul*m] = float4(0.0f); obs_jac_cam[2ul*m+1ul] = float4(0.0f);\n"
        "            uint pp = cam_to_ptpos[m];\n"
        "            obs_jac_pt[2ul*pp] = float4(0.0f); obs_jac_pt[2ul*pp+1ul] = float4(0.0f);\n"
        "            pt_res[pp] = float2(0.0f);\n"
        "            continue;\n"
        "        }\n"
        "        if (Z < P.min_depth) {\n"
        "            lerr |= 2u;\n"
        "            obs_jac_cam[2ul*m] = float4(0.0f); obs_jac_cam[2ul*m+1ul] = float4(0.0f);\n"
        "            uint pp = cam_to_ptpos[m];\n"
        "            obs_jac_pt[2ul*pp] = float4(0.0f); obs_jac_pt[2ul*pp+1ul] = float4(0.0f);\n"
        "            pt_res[pp] = float2(0.0f);\n"
        "            continue;\n"
        "        }\n"
        "        float iz = 1.0f / Z;\n"
        "        float x = X * iz, y = Y * iz;\n"
        "        float x2 = x*x, y2 = y*y, xy = x*y, r2v = x2 + y2;\n"
        "        float rad = fma(r2v, fma(P.k2, r2v, P.k1), 1.0f);\n"
        "        float xd = fma(x, rad, fma(2.0f*P.p1, xy, P.p2*(r2v + 2.0f*x2)));\n"
        "        float yd = fma(y, rad, fma(P.p1, r2v + 2.0f*y2, 2.0f*P.p2*xy));\n"
        "        float eu = fma(P.fx, xd, P.cx) - uv.x;\n"
        "        float ev = fma(P.fy, yd, P.cy) - uv.y;\n"
        "        float s = eu*eu + ev*ev;\n"
        "        if (!isfinite(s)) {\n"
        "            lerr |= 1u;\n"
        "            obs_jac_cam[2ul*m] = float4(0.0f); obs_jac_cam[2ul*m+1ul] = float4(0.0f);\n"
        "            uint pp = cam_to_ptpos[m];\n"
        "            obs_jac_pt[2ul*pp] = float4(0.0f); obs_jac_pt[2ul*pp+1ul] = float4(0.0f);\n"
        "            pt_res[pp] = float2(0.0f);\n"
        "            continue;\n"
        "        }\n"
        "        float2 lw = eval_loss(P.loss, P.hdelta, s);\n"
        "        float w = lw.y;\n"
        "        lc = dd_add_f(lc, 0.5f * lw.x);\n"
        "        float dr = fma(2.0f*P.k2, r2v, P.k1);\n"
        "        float d00 = rad + 2.0f*x2*dr + 2.0f*P.p1*y + 6.0f*P.p2*x;\n"
        "        float d01 = 2.0f*xy*dr + 2.0f*P.p1*x + 2.0f*P.p2*y;\n"
        "        float d11 = rad + 2.0f*y2*dr + 6.0f*P.p1*y + 2.0f*P.p2*x;\n"
        "        float fx_iz = w * P.fx * iz;\n"
        "        float fy_iz = w * P.fy * iz;\n"
        "        float j00 = fx_iz * d00, j01 = fx_iz * d01;\n"
        "        float j02 = -(j00*x + j01*y);\n"
        "        float j10 = fy_iz * d01, j11 = fy_iz * d11;\n"
        "        float j12 = -(j10*x + j11*y);\n"
        "        float ru = w * eu, rv = w * ev;\n"
        "        float4 f0 = float4(j00, j01, j10, j11);\n"
        "        float4 f1 = float4(X, Y, Z, iz);\n"
        "        obs_jac_cam[2ul*m] = f0;\n"
        "        obs_jac_cam[2ul*m+1ul] = f1;\n"
        "        uint pp = cam_to_ptpos[m];\n"
        "        obs_jac_pt[2ul*pp] = f0;\n"
        "        obs_jac_pt[2ul*pp+1ul] = f1;\n"
        "        pt_res[pp] = float2(ru, rv);\n"
        "        if (is_free) {\n"
        "            float a0[6] = {-j01*Z + j02*Y, j00*Z - j02*X, -j00*Y + j01*X, j00, j01, j02};\n"
        "            float a1[6] = {-j11*Z + j12*Y, j10*Z - j12*X, -j10*Y + j11*X, j10, j11, j12};\n"
        "            int idx = 0;\n"
        "            for (int r = 0; r < 6; r++) {\n"
        "                gg[r] -= a0[r]*ru + a1[r]*rv;\n"
        "                for (int cc = r; cc < 6; cc++) {\n"
        "                    uu[idx++] += a0[r]*a0[cc] + a1[r]*a1[cc];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lerr != 0u) atomic_fetch_or_explicit(err_ptr, lerr, memory_order_relaxed);\n"
        "    // Fixed-stride TG accumulator: zero ALL 4*32 = 128 entries!\n"
        "    threadgroup float sg_acc[4 * 32];\n"
        "    threadgroup float2 sg_c[4];\n"
        "    sg_acc[lid] = 0.0f;\n"
        "    if (lid < 4u) sg_c[lid] = float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (int i = 0; i < 21; i++) {\n"
        "        float s = simd_sum(uu[i]);\n"
        "        if (sgl == 0u) sg_acc[sgid * 32u + uint(i)] = s;\n"
        "    }\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        float s = simd_sum(gg[i]);\n"
        "        if (sgl == 0u) sg_acc[sgid * 32u + 21u + uint(i)] = s;\n"
        "    }\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 4u, sg_c);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < 21u) {\n"
        "        float sum = sg_acc[lid] + sg_acc[32u + lid] + sg_acc[64u + lid] + sg_acc[96u + lid];\n"
        "        u_blk[(ulong)c * 21ul + lid] = is_free ? sum : 0.0f;\n"
        "    } else if (lid < 27u) {\n"
        "        uint k = lid - 21u;\n"
        "        float sum = sg_acc[lid] + sg_acc[32u + lid] + sg_acc[64u + lid] + sg_acc[96u + lid];\n"
        "        g_c[(ulong)c * 6ul + k] = is_free ? sum : 0.0f;\n"
        "    }\n"
        "    if (lid == 0u) cost_cam[c] = tc;\n"
        "}\n"
        "// Point-CSR sub8 (8 threads/point, 16 points/TG, 0 atomics, uniform simd ops).\n"
        "kernel void slam_ba_lin_pt(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device uint *pt_off [[buffer(1)]],\n"
        "    const device uint *pt_obs_cam [[buffer(2)]],\n"
        "    const device float4 *obs_jac_pt [[buffer(3)]],\n"
        "    const device float2 *pt_res [[buffer(4)]],\n"
        "    device float *v_blk [[buffer(5)]],\n"
        "    device float *g_p [[buffer(6)]],\n"
        "    constant BaP &P [[buffer(7)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint pt = tgid * 16u + (lid >> 3u);\n"
        "    const uint sub = lid & 7u;\n"
        "    const bool act = (pt < P.n_pts);\n"
        "    const uint m0 = act ? pt_off[pt] : 0u;\n"
        "    const uint m1 = act ? pt_off[pt + 1u] : 0u;\n"
        "    float v00=0, v01=0, v02=0, v11=0, v12=0, v22=0;\n"
        "    float gp0=0, gp1=0, gp2=0;\n"
        "    for (uint m = m0 + sub; m < m1; m += 8u) {\n"
        "        uint ci = pt_obs_cam[m];\n"
        "        const device float *T = poses + (ulong)ci * 12ul;\n"
        "        float4 f0 = obs_jac_pt[2ul*m];\n"
        "        float4 f1 = obs_jac_pt[2ul*m+1ul]; // (X, Y, Z, iz)\n"
        "        float2 rv2 = pt_res[m];\n"
        "        float j00=f0.x, j01=f0.y, j10=f0.z, j11=f0.w;\n"
        "        float x = f1.x * f1.w, y = f1.y * f1.w;\n"
        "        float ru = rv2.x, rv = rv2.y;\n"
        "        float j02 = -(j00*x + j01*y);\n"
        "        float j12 = -(j10*x + j11*y);\n"
        "        float b00 = j00*T[0] + j01*T[3] + j02*T[6];\n"
        "        float b01 = j00*T[1] + j01*T[4] + j02*T[7];\n"
        "        float b02 = j00*T[2] + j01*T[5] + j02*T[8];\n"
        "        float b10 = j10*T[0] + j11*T[3] + j12*T[6];\n"
        "        float b11 = j10*T[1] + j11*T[4] + j12*T[7];\n"
        "        float b12 = j10*T[2] + j11*T[5] + j12*T[8];\n"
        "        v00 += b00*b00 + b10*b10; v01 += b00*b01 + b10*b11; v02 += b00*b02 + b10*b12;\n"
        "        v11 += b01*b01 + b11*b11; v12 += b01*b02 + b11*b12; v22 += b02*b02 + b12*b12;\n"
        "        gp0 -= b00*ru + b10*rv; gp1 -= b01*ru + b11*rv; gp2 -= b02*ru + b12*rv;\n"
        "    }\n"
        "    for (ushort d = 4; d > 0; d >>= 1) {\n"
        "        v00 += simd_shuffle_xor(v00, d); v01 += simd_shuffle_xor(v01, d);\n"
        "        v02 += simd_shuffle_xor(v02, d); v11 += simd_shuffle_xor(v11, d);\n"
        "        v12 += simd_shuffle_xor(v12, d); v22 += simd_shuffle_xor(v22, d);\n"
        "        gp0 += simd_shuffle_xor(gp0, d); gp1 += simd_shuffle_xor(gp1, d);\n"
        "        gp2 += simd_shuffle_xor(gp2, d);\n"
        "    }\n"
        "    if (act && sub == 0u) {\n"
        "        device float *vo = v_blk + (ulong)pt * 6ul;\n"
        "        vo[0]=v00; vo[1]=v01; vo[2]=v02; vo[3]=v11; vo[4]=v12; vo[5]=v22;\n"
        "        device float *go = g_p + (ulong)pt * 3ul;\n"
        "        go[0]=gp0; go[1]=gp1; go[2]=gp2;\n"
        "    }\n"
        "}\n"
        "kernel void slam_ba_lin_finish(\n"
        "    const device float2 *cost_cam [[buffer(0)]],\n"
        "    const device float *g_c [[buffer(1)]],\n"
        "    const device float *g_p [[buffer(2)]],\n"
        "    device BaState *st [[buffer(3)]],\n"
        "    constant BaP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lc = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_cams; i += SLAM_RED_TG) lc = dd_add(lc, cost_cam[i]);\n"
        "    float gmax = 0.0f;\n"
        "    for (uint i = P.n_fixed * 6u + lid; i < P.n_cams * 6u; i += SLAM_RED_TG) {\n"
        "        gmax = max(gmax, abs(g_c[i]));\n"
        "    }\n"
        "    for (uint i = lid; i < P.n_pts * 3u; i += SLAM_RED_TG) {\n"
        "        gmax = max(gmax, abs(g_p[i]));\n"
        "    }\n"
        "    threadgroup float2 sg_c[8];\n"
        "    threadgroup float sg_g[8];\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 8u, sg_c);\n"
        "    float gm = simd_max(gmax);\n"
        "    if (sgl == 0u) sg_g[sgid] = gm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float g_all = 0.0f;\n"
        "    if (sgid == 0u) {\n"
        "        float x = (sgl < 8u) ? sg_g[sgl] : 0.0f;\n"
        "        g_all = simd_max(x);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        st->cost_cur_hi = tc.x; st->cost_cur_lo = tc.y;\n"
        "        if (P.iter_idx == 0u) { st->cost_init_hi = tc.x; st->cost_init_lo = tc.y; }\n"
        "        st->need_lin = 0u;\n"
        "        if (st->err_flags != 0u || !isfinite(tc.x + tc.y)) {\n"
        "            if (!isfinite(tc.x + tc.y)) st->err_flags |= 1u;\n"
        "            st->lm_converged = 2u;\n"
        "            ba_zero_all_ind(st);\n"
        "        } else if (P.fixed_iters == 0u && g_all <= P.grad_tol) {\n"
        "            st->lm_converged = 1u;\n"
        "            ba_zero_all_ind(st);\n"
        "        } else {\n"
        "            ba_set_iter_ind(st, P, true, false);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void slam_ba_damp_pt(\n"
        "    const device float *v_blk [[buffer(0)]],\n"
        "    const device float *g_p [[buffer(1)]],\n"
        "    device float *v_inv [[buffer(2)]],\n"
        "    device float *q_p [[buffer(3)]],\n"
        "    const device BaState *st [[buffer(4)]],\n"
        "    constant BaP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_pts) return;\n"
        "    float lam = st->lambda;\n"
        "    const device float *vb = v_blk + (ulong)gid * 6ul;\n"
        "    float vd[6] = {vb[0], vb[1], vb[2], vb[3], vb[4], vb[5]};\n"
        "    vd[0] += lam * max(vb[0], SLAM_DAMP_FLOOR);\n"
        "    vd[3] += lam * max(vb[3], SLAM_DAMP_FLOOR);\n"
        "    vd[5] += lam * max(vb[5], SLAM_DAMP_FLOOR);\n"
        "    float vi[6];\n"
        "    chol3_inv(vd, vi);\n"
        "    device float *vo = v_inv + (ulong)gid * 6ul;\n"
        "    for (int i = 0; i < 6; i++) vo[i] = vi[i];\n"
        "    const device float *gp = g_p + (ulong)gid * 3ul;\n"
        "    float g0=gp[0], g1=gp[1], g2=gp[2];\n"
        "    device float *qo = q_p + (ulong)gid * 3ul;\n"
        "    qo[0] = vi[0]*g0 + vi[1]*g1 + vi[2]*g2;\n"
        "    qo[1] = vi[1]*g0 + vi[3]*g1 + vi[4]*g2;\n"
        "    qo[2] = vi[2]*g0 + vi[4]*g1 + vi[5]*g2;\n"
        "}\n"
        "kernel void slam_ba_damp_cam_rhs(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device uint *cam_off [[buffer(1)]],\n"
        "    const device uint *cam_obs_pt [[buffer(2)]],\n"
        "    const device float4 *obs_jac_cam [[buffer(3)]],\n"
        "    const device float *u_blk [[buffer(4)]],\n"
        "    const device float *g_c [[buffer(5)]],\n"
        "    const device float *q_p [[buffer(6)]],\n"
        "    device float *ud_blk [[buffer(7)]],\n"
        "    device float *m_inv [[buffer(8)]],\n"
        "    device float *dc [[buffer(9)]],\n"
        "    device float *r_v [[buffer(10)]],\n"
        "    device float *z_v [[buffer(11)]],\n"
        "    device float *p_v [[buffer(12)]],\n"
        "    device float2 *b2_cam [[buffer(13)]],\n"
        "    device float2 *rz_cam [[buffer(14)]],\n"
        "    const device BaState *st [[buffer(15)]],\n"
        "    constant BaP &P [[buffer(16)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint c = tgid;\n"
        "    if (c >= P.n_cams) return;\n"
        "    const bool is_free = (c >= P.n_fixed);\n"
        "    float acc[6] = {0,0,0,0,0,0};\n"
        "    if (is_free) {\n"
        "        const device float *T = poses + (ulong)c * 12ul;\n"
        "        float r0=T[0], r1=T[1], r2=T[2], r3=T[3], r4=T[4], r5=T[5], r6=T[6], r7=T[7], r8=T[8];\n"
        "        const uint m0 = cam_off[c], m1 = cam_off[c + 1u];\n"
        "        for (uint m = m0 + lid; m < m1; m += SLAM_BA_CAM_TG) {\n"
        "            uint pi = cam_obs_pt[m];\n"
        "            const device float *qp = q_p + (ulong)pi * 3ul;\n"
        "            float q0=qp[0], q1=qp[1], q2=qp[2];\n"
        "            float qcx = r0*q0 + r1*q1 + r2*q2;\n"
        "            float qcy = r3*q0 + r4*q1 + r5*q2;\n"
        "            float qcz = r6*q0 + r7*q1 + r8*q2;\n"
        "            float4 f0 = obs_jac_cam[2ul*m];\n"
        "            float4 f1 = obs_jac_cam[2ul*m+1ul];\n"
        "            float j00=f0.x, j01=f0.y, j10=f0.z, j11=f0.w;\n"
        "            float X=f1.x, Y=f1.y, Z=f1.z, iz=f1.w;\n"
        "            float x = X*iz, y = Y*iz;\n"
        "            float j02 = -(j00*x + j01*y);\n"
        "            float j12 = -(j10*x + j11*y);\n"
        "            float v0 = j00*qcx + j01*qcy + j02*qcz;\n"
        "            float v1 = j10*qcx + j11*qcy + j12*qcz;\n"
        "            float g0 = j00*v0 + j10*v1;\n"
        "            float g1 = j01*v0 + j11*v1;\n"
        "            float g2 = j02*v0 + j12*v1;\n"
        "            acc[0] += Y*g2 - Z*g1; acc[1] += Z*g0 - X*g2; acc[2] += X*g1 - Y*g0;\n"
        "            acc[3] += g0; acc[4] += g1; acc[5] += g2;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sg_v[4 * 8];\n"
        "    if (lid < 32u) sg_v[lid] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        float s = simd_sum(acc[i]);\n"
        "        if (sgl == 0u) sg_v[sgid * 8u + uint(i)] = s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        device float *ud = ud_blk + (ulong)c * 21ul;\n"
        "        device float *mi = m_inv + (ulong)c * 21ul;\n"
        "        device float *dcc = dc + (ulong)c * 6ul;\n"
        "        device float *rc = r_v + (ulong)c * 6ul;\n"
        "        device float *zc = z_v + (ulong)c * 6ul;\n"
        "        device float *pc = p_v + (ulong)c * 6ul;\n"
        "        if (!is_free) {\n"
        "            for (int i = 0; i < 21; i++) { ud[i] = 0.0f; mi[i] = 0.0f; }\n"
        "            for (int i = 0; i < 6; i++) { dcc[i]=0; rc[i]=0; zc[i]=0; pc[i]=0; }\n"
        "            b2_cam[c] = float2(0.0f); rz_cam[c] = float2(0.0f);\n"
        "            return;\n"
        "        }\n"
        "        const device float *ub = u_blk + (ulong)c * 21ul;\n"
        "        float udl[21], mil[21];\n"
        "        for (int i = 0; i < 21; i++) udl[i] = ub[i];\n"
        "        float lam = st->lambda;\n"
        "        const int d6[6] = {0, 6, 11, 15, 18, 20};\n"
        "        for (int d = 0; d < 6; d++) { int di = d6[d]; udl[di] += lam * max(ub[di], SLAM_DAMP_FLOOR); }\n"
        "        chol6_inv(udl, mil);\n"
        "        for (int i = 0; i < 21; i++) { ud[i] = udl[i]; mi[i] = mil[i]; }\n"
        "        float bs[6], zl[6];\n"
        "        const device float *gc = g_c + (ulong)c * 6ul;\n"
        "        for (int i = 0; i < 6; i++) {\n"
        "            float sub = sg_v[i] + sg_v[8+i] + sg_v[16+i] + sg_v[24+i];\n"
        "            bs[i] = gc[i] - sub;\n"
        "            dcc[i] = 0.0f; rc[i] = bs[i];\n"
        "        }\n"
        "        s6_mv(mi, bs, zl);\n"
        "        float2 b2 = float2(0.0f), rz = float2(0.0f);\n"
        "        for (int i = 0; i < 6; i++) {\n"
        "            zc[i] = zl[i]; pc[i] = zl[i];\n"
        "            b2 = dd_add_f(b2, bs[i] * bs[i]);\n"
        "            rz = dd_add_f(rz, bs[i] * zl[i]);\n"
        "        }\n"
        "        b2_cam[c] = b2; rz_cam[c] = rz;\n"
        "    }\n"
        "}\n"
        "kernel void slam_ba_pcg_init(\n"
        "    const device float2 *b2_cam [[buffer(0)]],\n"
        "    const device float2 *rz_cam [[buffer(1)]],\n"
        "    device BaState *st [[buffer(2)]],\n"
        "    constant BaP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lb = float2(0.0f), lrz = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_cams; i += SLAM_RED_TG) {\n"
        "        lb = dd_add(lb, b2_cam[i]);\n"
        "        lrz = dd_add(lrz, rz_cam[i]);\n"
        "    }\n"
        "    threadgroup float2 sg_a[8], sg_b[8];\n"
        "    float2 tb = dd_tg_sum(lb, lid, sgl, sgid, 8u, sg_a);\n"
        "    float2 trz = dd_tg_sum(lrz, lid, sgl, sgid, 8u, sg_b);\n"
        "    if (lid == 0u) {\n"
        "        st->lm_iters++;\n"
        "        float b2 = tb.x + tb.y;\n"
        "        float rz = trz.x + trz.y;\n"
        "        st->rz_hi = trz.x; st->rz_lo = trz.y;\n"
        "        st->tol2 = P.pcg_rtol2 * b2;\n"
        "        if (b2 == 0.0f) {\n"
        "            st->pcg_converged = 1u;\n"
        "            ba_set_pcg_ind(st, P, false);\n"
        "        } else if (!isfinite(rz) || rz <= 0.0f) {\n"
        "            st->pcg_converged = 2u;\n"
        "            ba_set_pcg_ind(st, P, false);\n"
        "        } else {\n"
        "            st->pcg_converged = 0u;\n"
        "            ba_set_pcg_ind(st, P, true);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// Schur matvec Pass 1 (sub8): v_p[j] = V_inv[j] * sum W_k^T * p[c]\n"
        "kernel void slam_ba_schur_pt(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device uint *pt_off [[buffer(1)]],\n"
        "    const device uint *pt_obs_cam [[buffer(2)]],\n"
        "    const device float4 *obs_jac_pt [[buffer(3)]],\n"
        "    const device float *v_inv [[buffer(4)]],\n"
        "    const device float *p_v [[buffer(5)]],\n"
        "    device float *v_p [[buffer(6)]],\n"
        "    constant BaP &P [[buffer(7)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint pt = tgid * 16u + (lid >> 3u);\n"
        "    const uint sub = lid & 7u;\n"
        "    const bool act = (pt < P.n_pts);\n"
        "    const uint m0 = act ? pt_off[pt] : 0u;\n"
        "    const uint m1 = act ? pt_off[pt + 1u] : 0u;\n"
        "    float tp0 = 0.0f, tp1 = 0.0f, tp2 = 0.0f;\n"
        "    for (uint m = m0 + sub; m < m1; m += 8u) {\n"
        "        uint ci = pt_obs_cam[m];\n"
        "        if (ci < P.n_fixed) continue;\n"
        "        const device float *T = poses + (ulong)ci * 12ul;\n"
        "        const device float *pc = p_v + (ulong)ci * 6ul;\n"
        "        float4 f0 = obs_jac_pt[2ul*m];\n"
        "        float4 f1 = obs_jac_pt[2ul*m+1ul]; // (X, Y, Z, iz)\n"
        "        float j00=f0.x, j01=f0.y, j10=f0.z, j11=f0.w;\n"
        "        float X=f1.x, Y=f1.y, Z=f1.z, iz=f1.w;\n"
        "        float x = X*iz, y = Y*iz;\n"
        "        float j02 = -(j00*x + j01*y);\n"
        "        float j12 = -(j10*x + j11*y);\n"
        "        float dpx = pc[1]*Z - pc[2]*Y + pc[3];\n"
        "        float dpy = pc[2]*X - pc[0]*Z + pc[4];\n"
        "        float dpz = pc[0]*Y - pc[1]*X + pc[5];\n"
        "        float u0 = j00*dpx + j01*dpy + j02*dpz;\n"
        "        float u1 = j10*dpx + j11*dpy + j12*dpz;\n"
        "        float qcx = j00*u0 + j10*u1;\n"
        "        float qcy = j01*u0 + j11*u1;\n"
        "        float qcz = j02*u0 + j12*u1;\n"
        "        tp0 += T[0]*qcx + T[3]*qcy + T[6]*qcz;\n"
        "        tp1 += T[1]*qcx + T[4]*qcy + T[7]*qcz;\n"
        "        tp2 += T[2]*qcx + T[5]*qcy + T[8]*qcz;\n"
        "    }\n"
        "    for (ushort d = 4; d > 0; d >>= 1) {\n"
        "        tp0 += simd_shuffle_xor(tp0, d);\n"
        "        tp1 += simd_shuffle_xor(tp1, d);\n"
        "        tp2 += simd_shuffle_xor(tp2, d);\n"
        "    }\n"
        "    if (act && sub == 0u) {\n"
        "        const device float *vi = v_inv + (ulong)pt * 6ul;\n"
        "        device float *vo = v_p + (ulong)pt * 3ul;\n"
        "        vo[0] = vi[0]*tp0 + vi[1]*tp1 + vi[2]*tp2;\n"
        "        vo[1] = vi[1]*tp0 + vi[3]*tp1 + vi[4]*tp2;\n"
        "        vo[2] = vi[2]*tp0 + vi[4]*tp1 + vi[5]*tp2;\n"
        "    }\n"
        "}\n"
        "// Schur matvec Pass 2 (1 TG/cam): q[c] = U_d[c]*p[c] - sum W_k*v_p[pt]\n"
        "kernel void slam_ba_schur_cam(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device uint *cam_off [[buffer(1)]],\n"
        "    const device uint *cam_obs_pt [[buffer(2)]],\n"
        "    const device float4 *obs_jac_cam [[buffer(3)]],\n"
        "    const device float *ud_blk [[buffer(4)]],\n"
        "    const device float *p_v [[buffer(5)]],\n"
        "    const device float *v_p [[buffer(6)]],\n"
        "    device float *q_v [[buffer(7)]],\n"
        "    device float2 *pq_cam [[buffer(8)]],\n"
        "    constant BaP &P [[buffer(9)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint c = tgid;\n"
        "    if (c >= P.n_cams) return;\n"
        "    const bool is_free = (c >= P.n_fixed);\n"
        "    float acc[6] = {0,0,0,0,0,0};\n"
        "    if (is_free) {\n"
        "        const device float *T = poses + (ulong)c * 12ul;\n"
        "        float r0=T[0], r1=T[1], r2=T[2], r3=T[3], r4=T[4], r5=T[5], r6=T[6], r7=T[7], r8=T[8];\n"
        "        const uint m0 = cam_off[c], m1 = cam_off[c + 1u];\n"
        "        for (uint m = m0 + lid; m < m1; m += SLAM_BA_CAM_TG) {\n"
        "            uint pi = cam_obs_pt[m];\n"
        "            const device float *vp = v_p + (ulong)pi * 3ul;\n"
        "            float q0=vp[0], q1=vp[1], q2=vp[2];\n"
        "            float qcx = r0*q0 + r1*q1 + r2*q2;\n"
        "            float qcy = r3*q0 + r4*q1 + r5*q2;\n"
        "            float qcz = r6*q0 + r7*q1 + r8*q2;\n"
        "            float4 f0 = obs_jac_cam[2ul*m];\n"
        "            float4 f1 = obs_jac_cam[2ul*m+1ul];\n"
        "            float j00=f0.x, j01=f0.y, j10=f0.z, j11=f0.w;\n"
        "            float X=f1.x, Y=f1.y, Z=f1.z, iz=f1.w;\n"
        "            float x = X*iz, y = Y*iz;\n"
        "            float j02 = -(j00*x + j01*y);\n"
        "            float j12 = -(j10*x + j11*y);\n"
        "            float v0 = j00*qcx + j01*qcy + j02*qcz;\n"
        "            float v1 = j10*qcx + j11*qcy + j12*qcz;\n"
        "            float g0 = j00*v0 + j10*v1;\n"
        "            float g1 = j01*v0 + j11*v1;\n"
        "            float g2 = j02*v0 + j12*v1;\n"
        "            acc[0] += Y*g2 - Z*g1; acc[1] += Z*g0 - X*g2; acc[2] += X*g1 - Y*g0;\n"
        "            acc[3] += g0; acc[4] += g1; acc[5] += g2;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sg_v[4 * 8];\n"
        "    if (lid < 32u) sg_v[lid] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        float s = simd_sum(acc[i]);\n"
        "        if (sgl == 0u) sg_v[sgid * 8u + uint(i)] = s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        device float *qc = q_v + (ulong)c * 6ul;\n"
        "        if (!is_free) {\n"
        "            for (int i = 0; i < 6; i++) qc[i] = 0.0f;\n"
        "            pq_cam[c] = float2(0.0f);\n"
        "            return;\n"
        "        }\n"
        "        const device float *pc = p_v + (ulong)c * 6ul;\n"
        "        float pl[6] = {pc[0], pc[1], pc[2], pc[3], pc[4], pc[5]};\n"
        "        float up[6];\n"
        "        s6_mv(ud_blk + (ulong)c * 21ul, pl, up);\n"
        "        float2 pq = float2(0.0f);\n"
        "        for (int i = 0; i < 6; i++) {\n"
        "            float sub = sg_v[i] + sg_v[8+i] + sg_v[16+i] + sg_v[24+i];\n"
        "            float qval = up[i] - sub;\n"
        "            qc[i] = qval;\n"
        "            pq = dd_add_f(pq, pl[i] * qval);\n"
        "        }\n"
        "        pq_cam[c] = pq;\n"
        "    }\n"
        "}\n"
        "kernel void slam_ba_pcg_alpha(\n"
        "    const device float2 *pq_cam [[buffer(0)]],\n"
        "    device BaState *st [[buffer(1)]],\n"
        "    constant BaP &P [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lp = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_cams; i += SLAM_RED_TG) lp = dd_add(lp, pq_cam[i]);\n"
        "    threadgroup float2 sg_a[8];\n"
        "    float2 tp = dd_tg_sum(lp, lid, sgl, sgid, 8u, sg_a);\n"
        "    if (lid == 0u) {\n"
        "        st->pcg_total_iters++;\n"
        "        float pq = tp.x + tp.y;\n"
        "        float rz = st->rz_hi + st->rz_lo;\n"
        "        if (!isfinite(pq) || pq <= 0.0f) {\n"
        "            st->pcg_converged = 2u;\n"
        "            ba_set_pcg_ind(st, P, false);\n"
        "            return;\n"
        "        }\n"
        "        float a = rz / pq;\n"
        "        if (!isfinite(a)) {\n"
        "            st->pcg_converged = 2u;\n"
        "            ba_set_pcg_ind(st, P, false);\n"
        "            return;\n"
        "        }\n"
        "        st->alpha = a;\n"
        "    }\n"
        "}\n"
        "kernel void slam_ba_pcg_update(\n"
        "    const device float *m_inv [[buffer(0)]],\n"
        "    const device float *p_v [[buffer(1)]],\n"
        "    const device float *q_v [[buffer(2)]],\n"
        "    device float *dc [[buffer(3)]],\n"
        "    device float *r_v [[buffer(4)]],\n"
        "    device float *z_v [[buffer(5)]],\n"
        "    device float2 *r2_cam [[buffer(6)]],\n"
        "    device float2 *rz_cam [[buffer(7)]],\n"
        "    const device BaState *st [[buffer(8)]],\n"
        "    constant BaP &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_cams) return;\n"
        "    if (gid < P.n_fixed) {\n"
        "        r2_cam[gid] = float2(0.0f); rz_cam[gid] = float2(0.0f);\n"
        "        return;\n"
        "    }\n"
        "    float a = st->alpha;\n"
        "    device float *dcc = dc + (ulong)gid * 6ul;\n"
        "    device float *rc = r_v + (ulong)gid * 6ul;\n"
        "    const device float *pc = p_v + (ulong)gid * 6ul;\n"
        "    const device float *qc = q_v + (ulong)gid * 6ul;\n"
        "    float rl[6], zl[6];\n"
        "    float2 r2 = float2(0.0f), rz = float2(0.0f);\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        dcc[i] += a * pc[i];\n"
        "        rl[i] = rc[i] - a * qc[i];\n"
        "        rc[i] = rl[i];\n"
        "        r2 = dd_add_f(r2, rl[i] * rl[i]);\n"
        "    }\n"
        "    s6_mv(m_inv + (ulong)gid * 21ul, rl, zl);\n"
        "    device float *zc = z_v + (ulong)gid * 6ul;\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        zc[i] = zl[i];\n"
        "        rz = dd_add_f(rz, rl[i] * zl[i]);\n"
        "    }\n"
        "    r2_cam[gid] = r2; rz_cam[gid] = rz;\n"
        "}\n"
        "kernel void slam_ba_pcg_beta(\n"
        "    const device float2 *r2_cam [[buffer(0)]],\n"
        "    const device float2 *rz_cam [[buffer(1)]],\n"
        "    device BaState *st [[buffer(2)]],\n"
        "    constant BaP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lr2 = float2(0.0f), lrz = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_cams; i += SLAM_RED_TG) {\n"
        "        lr2 = dd_add(lr2, r2_cam[i]);\n"
        "        lrz = dd_add(lrz, rz_cam[i]);\n"
        "    }\n"
        "    threadgroup float2 sg_a[8], sg_b[8];\n"
        "    float2 tr2 = dd_tg_sum(lr2, lid, sgl, sgid, 8u, sg_a);\n"
        "    float2 trz = dd_tg_sum(lrz, lid, sgl, sgid, 8u, sg_b);\n"
        "    if (lid == 0u) {\n"
        "        float r2 = tr2.x + tr2.y;\n"
        "        float rz_new = trz.x + trz.y;\n"
        "        float rz_old = st->rz_hi + st->rz_lo;\n"
        "        if (!isfinite(r2) || !isfinite(rz_new)) {\n"
        "            st->pcg_converged = 2u;\n"
        "            ba_set_pcg_ind(st, P, false);\n"
        "        } else if (r2 <= st->tol2) {\n"
        "            st->pcg_converged = 1u;\n"
        "            ba_set_pcg_ind(st, P, false);\n"
        "        } else if (rz_new <= 0.0f || rz_old <= 0.0f) {\n"
        "            st->pcg_converged = 2u;\n"
        "            ba_set_pcg_ind(st, P, false);\n"
        "        } else {\n"
        "            st->beta = rz_new / rz_old;\n"
        "            st->rz_hi = trz.x; st->rz_lo = trz.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void slam_ba_pcg_upd_p(\n"
        "    const device float *z_v [[buffer(0)]],\n"
        "    device float *p_v [[buffer(1)]],\n"
        "    const device BaState *st [[buffer(2)]],\n"
        "    constant BaP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_cams || gid < P.n_fixed) return;\n"
        "    float b = st->beta;\n"
        "    const device float *zc = z_v + (ulong)gid * 6ul;\n"
        "    device float *pc = p_v + (ulong)gid * 6ul;\n"
        "    for (int i = 0; i < 6; i++) pc[i] = zc[i] + b * pc[i];\n"
        "}\n"
        "// Back-substitute delta_p = V_inv * (g_p - W^T * dc), write pts_trial & pred_p\n"
        "kernel void slam_ba_backsub_pt(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device float *points [[buffer(1)]],\n"
        "    const device uint *pt_off [[buffer(2)]],\n"
        "    const device uint *pt_obs_cam [[buffer(3)]],\n"
        "    const device float4 *obs_jac_pt [[buffer(4)]],\n"
        "    const device float *v_blk [[buffer(5)]],\n"
        "    const device float *v_inv [[buffer(6)]],\n"
        "    const device float *g_p [[buffer(7)]],\n"
        "    const device float *dc [[buffer(8)]],\n"
        "    device float *pts_trial [[buffer(9)]],\n"
        "    device float2 *pred_pt [[buffer(10)]],\n"
        "    const device BaState *st [[buffer(11)]],\n"
        "    constant BaP &P [[buffer(12)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint pt = tgid * 16u + (lid >> 3u);\n"
        "    const uint sub = lid & 7u;\n"
        "    const bool act = (pt < P.n_pts);\n"
        "    const uint m0 = act ? pt_off[pt] : 0u;\n"
        "    const uint m1 = act ? pt_off[pt + 1u] : 0u;\n"
        "    float tp0 = 0.0f, tp1 = 0.0f, tp2 = 0.0f;\n"
        "    for (uint m = m0 + sub; m < m1; m += 8u) {\n"
        "        uint ci = pt_obs_cam[m];\n"
        "        if (ci < P.n_fixed) continue;\n"
        "        const device float *T = poses + (ulong)ci * 12ul;\n"
        "        const device float *xc = dc + (ulong)ci * 6ul;\n"
        "        float4 f0 = obs_jac_pt[2ul*m];\n"
        "        float4 f1 = obs_jac_pt[2ul*m+1ul];\n"
        "        float j00=f0.x, j01=f0.y, j10=f0.z, j11=f0.w;\n"
        "        float X=f1.x, Y=f1.y, Z=f1.z, iz=f1.w;\n"
        "        float x = X*iz, y = Y*iz;\n"
        "        float j02 = -(j00*x + j01*y);\n"
        "        float j12 = -(j10*x + j11*y);\n"
        "        float dpx = xc[1]*Z - xc[2]*Y + xc[3];\n"
        "        float dpy = xc[2]*X - xc[0]*Z + xc[4];\n"
        "        float dpz = xc[0]*Y - xc[1]*X + xc[5];\n"
        "        float u0 = j00*dpx + j01*dpy + j02*dpz;\n"
        "        float u1 = j10*dpx + j11*dpy + j12*dpz;\n"
        "        float qcx = j00*u0 + j10*u1;\n"
        "        float qcy = j01*u0 + j11*u1;\n"
        "        float qcz = j02*u0 + j12*u1;\n"
        "        tp0 += T[0]*qcx + T[3]*qcy + T[6]*qcz;\n"
        "        tp1 += T[1]*qcx + T[4]*qcy + T[7]*qcz;\n"
        "        tp2 += T[2]*qcx + T[5]*qcy + T[8]*qcz;\n"
        "    }\n"
        "    for (ushort d = 4; d > 0; d >>= 1) {\n"
        "        tp0 += simd_shuffle_xor(tp0, d);\n"
        "        tp1 += simd_shuffle_xor(tp1, d);\n"
        "        tp2 += simd_shuffle_xor(tp2, d);\n"
        "    }\n"
        "    float lpred = 0.0f;\n"
        "    if (act && sub == 0u) {\n"
        "        const device float *gp = g_p + (ulong)pt * 3ul;\n"
        "        const device float *vi = v_inv + (ulong)pt * 6ul;\n"
        "        const device float *vb = v_blk + (ulong)pt * 6ul;\n"
        "        float r0 = gp[0] - tp0, r1 = gp[1] - tp1, r2 = gp[2] - tp2;\n"
        "        float dp0 = vi[0]*r0 + vi[1]*r1 + vi[2]*r2;\n"
        "        float dp1 = vi[1]*r0 + vi[3]*r1 + vi[4]*r2;\n"
        "        float dp2 = vi[2]*r0 + vi[4]*r1 + vi[5]*r2;\n"
        "        float lam = st->lambda;\n"
        "        float d0 = lam * max(vb[0], SLAM_DAMP_FLOOR);\n"
        "        float d1 = lam * max(vb[3], SLAM_DAMP_FLOOR);\n"
        "        float d2 = lam * max(vb[5], SLAM_DAMP_FLOOR);\n"
        "        lpred = 0.5f * (dp0*(gp[0]+d0*dp0) + dp1*(gp[1]+d1*dp1) + dp2*(gp[2]+d2*dp2));\n"
        "        const device float *pin = points + (ulong)pt * 3ul;\n"
        "        device float *po = pts_trial + (ulong)pt * 3ul;\n"
        "        po[0] = pin[0] + dp0; po[1] = pin[1] + dp1; po[2] = pin[2] + dp2;\n"
        "    }\n"
        "    threadgroup float2 sg_p[4];\n"
        "    float2 tp = dd_tg_sum(float2(lpred, 0.0f), lid, sgl, sgid, 4u, sg_p);\n"
        "    if (lid == 0u) pred_pt[tgid] = tp;\n"
        "}\n"
        "kernel void slam_ba_retract_cam(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device float *u_blk [[buffer(1)]],\n"
        "    const device float *g_c [[buffer(2)]],\n"
        "    const device float *dc [[buffer(3)]],\n"
        "    const device float *r_v [[buffer(4)]],\n"
        "    device float *poses_trial [[buffer(5)]],\n"
        "    device float2 *pred_cam [[buffer(6)]],\n"
        "    device BaState *st [[buffer(7)]],\n"
        "    constant BaP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->lm_converged != 0u) return;\n"
        "    if (gid == 0u) st->trial_err = 0u;\n"
        "    if (gid >= P.n_cams) return;\n"
        "    const device float *po = poses + (ulong)gid * 12ul;\n"
        "    device float *pt = poses_trial + (ulong)gid * 12ul;\n"
        "    if (gid < P.n_fixed) {\n"
        "        for (int i = 0; i < 12; i++) pt[i] = po[i];\n"
        "        pred_cam[gid] = float2(0.0f);\n"
        "        return;\n"
        "    }\n"
        "    const device float *dcc = dc + (ulong)gid * 6ul;\n"
        "    const device float *gc = g_c + (ulong)gid * 6ul;\n"
        "    const device float *rc = r_v + (ulong)gid * 6ul;\n"
        "    const device float *ub = u_blk + (ulong)gid * 21ul;\n"
        "    float xi[6] = {dcc[0], dcc[1], dcc[2], dcc[3], dcc[4], dcc[5]};\n"
        "    float lam = st->lambda;\n"
        "    const int d6[6] = {0, 6, 11, 15, 18, 20};\n"
        "    float2 pc = float2(0.0f);\n"
        "    for (int d = 0; d < 6; d++) {\n"
        "        float da = lam * max(ub[d6[d]], SLAM_DAMP_FLOOR);\n"
        "        pc = dd_add_f(pc, 0.5f * xi[d] * (gc[d] + da * xi[d] + rc[d]));\n"
        "    }\n"
        "    float dT[12], Tcur[12], Tnew[12];\n"
        "    for (int i = 0; i < 12; i++) Tcur[i] = po[i];\n"
        "    se3_exp(xi, dT);\n"
        "    se3_compose(dT, Tcur, Tnew);\n"
        "    for (int i = 0; i < 12; i++) pt[i] = Tnew[i];\n"
        "    pred_cam[gid] = pc;\n"
        "}\n"
        "kernel void slam_ba_trial_cost(\n"
        "    const device float *poses_tr [[buffer(0)]],\n"
        "    const device float *pts_tr [[buffer(1)]],\n"
        "    const device uint *obs_cam [[buffer(2)]],\n"
        "    const device uint *obs_pt [[buffer(3)]],\n"
        "    const device float *obs_uv [[buffer(4)]],\n"
        "    device float2 *cost_part [[buffer(5)]],\n"
        "    device atomic_uint *trial_err [[buffer(6)]],\n"
        "    constant BaP &P [[buffer(7)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint stride = P.n_red_obs * SLAM_RED_TG;\n"
        "    float2 lc = float2(0.0f);\n"
        "    uint lerr = 0u;\n"
        "    for (uint k = tgid * SLAM_RED_TG + lid; k < P.n_obs; k += stride) {\n"
        "        uint ci = obs_cam[k], pi = obs_pt[k];\n"
        "        if (pi >= P.n_pts) continue;\n"
        "        const device float *T = poses_tr + (ulong)ci * 12ul;\n"
        "        const device float *pt = pts_tr + (ulong)pi * 3ul;\n"
        "        float px=pt[0], py=pt[1], pz=pt[2];\n"
        "        float X = T[0]*px + T[1]*py + T[2]*pz + T[9];\n"
        "        float Y = T[3]*px + T[4]*py + T[5]*pz + T[10];\n"
        "        float Z = T[6]*px + T[7]*py + T[8]*pz + T[11];\n"
        "        if (!isfinite(X) || !isfinite(Y) || !isfinite(Z)) { lerr |= 1u; continue; }\n"
        "        if (Z < P.min_depth) { lerr |= 2u; continue; }\n"
        "        float iz = 1.0f / Z, x = X*iz, y = Y*iz;\n"
        "        float x2 = x*x, y2 = y*y, xy = x*y, r2v = x2 + y2;\n"
        "        float rad = fma(r2v, fma(P.k2, r2v, P.k1), 1.0f);\n"
        "        float xd = fma(x, rad, fma(2.0f*P.p1, xy, P.p2*(r2v + 2.0f*x2)));\n"
        "        float yd = fma(y, rad, fma(P.p1, r2v + 2.0f*y2, 2.0f*P.p2*xy));\n"
        "        float eu = fma(P.fx, xd, P.cx) - obs_uv[2ul*k];\n"
        "        float ev = fma(P.fy, yd, P.cy) - obs_uv[2ul*k+1ul];\n"
        "        float s = eu*eu + ev*ev;\n"
        "        if (!isfinite(s)) { lerr |= 1u; continue; }\n"
        "        float2 lw = eval_loss(P.loss, P.hdelta, s);\n"
        "        lc = dd_add_f(lc, 0.5f * lw.x);\n"
        "    }\n"
        "    if (lerr != 0u) atomic_fetch_or_explicit(trial_err, lerr, memory_order_relaxed);\n"
        "    threadgroup float2 sg_c[8];\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 8u, sg_c);\n"
        "    if (lid == 0u) cost_part[tgid] = tc;\n"
        "}\n"
        "kernel void slam_ba_lm_decide(\n"
        "    const device float2 *cost_part [[buffer(0)]],\n"
        "    const device float2 *pred_cam [[buffer(1)]],\n"
        "    const device float2 *pred_pt [[buffer(2)]],\n"
        "    device BaState *st [[buffer(3)]],\n"
        "    constant BaP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lc = float2(0.0f), lpc = float2(0.0f), lpp = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_red_obs; i += SLAM_RED_TG) lc = dd_add(lc, cost_part[i]);\n"
        "    for (uint i = lid; i < P.n_cams; i += SLAM_RED_TG) lpc = dd_add(lpc, pred_cam[i]);\n"
        "    for (uint i = lid; i < P.pt_groups; i += SLAM_RED_TG) lpp = dd_add(lpp, pred_pt[i]);\n"
        "    threadgroup float2 sg0[8], sg1[8], sg2[8];\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 8u, sg0);\n"
        "    float2 tpc = dd_tg_sum(lpc, lid, sgl, sgid, 8u, sg1);\n"
        "    float2 tpp = dd_tg_sum(lpp, lid, sgl, sgid, 8u, sg2);\n"
        "    if (lid == 0u) {\n"
        "        float cost_cur = st->cost_cur_hi + st->cost_cur_lo;\n"
        "        float cost_tr = tc.x + tc.y;\n"
        "        float pred = (tpc.x + tpc.y) + (tpp.x + tpp.y);\n"
        "        bool ok = (st->trial_err == 0u && isfinite(cost_tr) && pred > 0.0f && cost_tr <= cost_cur);\n"
        "        float rho = ok ? ((cost_cur - cost_tr) / pred) : -1.0f;\n"
        "        if (ok && rho > 0.0f) {\n"
        "            float rel_dec = (cost_cur - cost_tr) / (cost_cur + 1e-12f);\n"
        "            st->cost_cur_hi = tc.x; st->cost_cur_lo = tc.y;\n"
        "            st->accepted_step = 1u;\n"
        "            st->lm_accepted++;\n"
        "            st->need_lin = 1u;\n"
        "            float t = 2.0f * rho - 1.0f;\n"
        "            float fac = max(1.0f / 3.0f, 1.0f - t * t * t);\n"
        "            st->lambda = max(P.lambda_min, st->lambda * fac);\n"
        "            st->nu = 2.0f;\n"
        "            if (P.fixed_iters == 0u && rel_dec <= P.cost_rtol) {\n"
        "                st->lm_converged = 1u;\n"
        "                ba_set_iter_ind(st, P, false, false);\n"
        "                st->ind_commit_c[0] = (P.n_cams + 255u) / 256u;\n"
        "                st->ind_commit_p[0] = (P.n_pts + 255u) / 256u;\n"
        "            } else {\n"
        "                ba_set_iter_ind(st, P, true, true);\n"
        "            }\n"
        "        } else {\n"
        "            st->accepted_step = 0u;\n"
        "            st->need_lin = 0u;\n"
        "            float nl = st->lambda * st->nu;\n"
        "            st->nu = min(st->nu * 2.0f, 1e6f);\n"
        "            if (nl > P.lambda_max) {\n"
        "                st->lambda = P.lambda_max;\n"
        "                if (P.fixed_iters == 0u) {\n"
        "                    ba_zero_all_ind(st);\n"
        "                } else {\n"
        "                    ba_set_iter_ind(st, P, true, false);\n"
        "                }\n"
        "            } else {\n"
        "                st->lambda = nl;\n"
        "                ba_set_iter_ind(st, P, true, false);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void slam_ba_commit_f32(\n"
        "    const device float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    const device BaState *st [[buffer(2)]],\n"
        "    constant uint &n_items [[buffer(3)]],\n"
        "    constant uint &stride [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= n_items || st->accepted_step == 0u) return;\n"
        "    ulong base = (ulong)gid * (ulong)stride;\n"
        "    for (uint i = 0u; i < stride; i++) dst[base + i] = src[base + i];\n"
        "}\n"
        "kernel void slam_ba_finalize(\n"
        "    const device BaState *st [[buffer(0)]],\n"
        "    device float *sum_out [[buffer(1)]]) {\n"
        "    uint ef = st->err_flags;\n"
        "    sum_out[0] = st->cost_init_hi + st->cost_init_lo;\n"
        "    sum_out[1] = st->cost_cur_hi + st->cost_cur_lo;\n"
        "    sum_out[2] = float(st->lm_iters);\n"
        "    sum_out[3] = (ef & 1u) != 0u ? 1.0f : ((ef & 2u) != 0u ? 2.0f : 0.0f);\n"
        "    sum_out[4] = float(st->lm_accepted);\n"
        "    sum_out[5] = float(st->pcg_total_iters);\n"
        "    sum_out[6] = (st->lm_converged == 1u) ? 1.0f : 0.0f;\n"
        "    sum_out[7] = st->lambda;\n"
        "}\n";

    static const char src_part3[] =
        "\n"
        "// Hetero BA helper: computes w_vp[c] = sum_{m in cam_g[c]} W_m * v_p[pt]\n"
        "kernel void slam_ba_w_vp_only(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device uint *cam_off [[buffer(1)]],\n"
        "    const device uint *cam_obs_pt [[buffer(2)]],\n"
        "    const device float4 *obs_jac_cam [[buffer(3)]],\n"
        "    const device float *v_p [[buffer(4)]],\n"
        "    device float *w_vp_out [[buffer(5)]],\n"
        "    constant BaP &P [[buffer(6)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint c = tgid;\n"
        "    if (c >= P.n_cams) return;\n"
        "    const bool is_free = (c >= P.n_fixed);\n"
        "    float acc[6] = {0,0,0,0,0,0};\n"
        "    if (is_free) {\n"
        "        const device float *T = poses + (ulong)c * 12ul;\n"
        "        float r0=T[0], r1=T[1], r2=T[2], r3=T[3], r4=T[4], r5=T[5], r6=T[6], r7=T[7], r8=T[8];\n"
        "        const uint m0 = cam_off[c], m1 = cam_off[c + 1u];\n"
        "        for (uint m = m0 + lid; m < m1; m += SLAM_BA_CAM_TG) {\n"
        "            uint pi = cam_obs_pt[m];\n"
        "            const device float *vp = v_p + (ulong)pi * 3ul;\n"
        "            float q0=vp[0], q1=vp[1], q2=vp[2];\n"
        "            float qcx = r0*q0 + r1*q1 + r2*q2;\n"
        "            float qcy = r3*q0 + r4*q1 + r5*q2;\n"
        "            float qcz = r6*q0 + r7*q1 + r8*q2;\n"
        "            float4 f0 = obs_jac_cam[2ul*m];\n"
        "            float4 f1 = obs_jac_cam[2ul*m+1ul];\n"
        "            float j00=f0.x, j01=f0.y, j10=f0.z, j11=f0.w;\n"
        "            float X=f1.x, Y=f1.y, Z=f1.z, iz=f1.w;\n"
        "            float x = X*iz, y = Y*iz;\n"
        "            float j02 = -(j00*x + j01*y);\n"
        "            float j12 = -(j10*x + j11*y);\n"
        "            float v0 = j00*qcx + j01*qcy + j02*qcz;\n"
        "            float v1 = j10*qcx + j11*qcy + j12*qcz;\n"
        "            float g0 = j00*v0 + j10*v1;\n"
        "            float g1 = j01*v0 + j11*v1;\n"
        "            float g2 = j02*v0 + j12*v1;\n"
        "            acc[0] += Y*g2 - Z*g1; acc[1] += Z*g0 - X*g2; acc[2] += X*g1 - Y*g0;\n"
        "            acc[3] += g0; acc[4] += g1; acc[5] += g2;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sg_v[4 * 8];\n"
        "    if (lid < 32u) sg_v[lid] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        float s = simd_sum(acc[i]);\n"
        "        if (sgl == 0u) sg_v[sgid * 8u + uint(i)] = s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < 6u) {\n"
        "        float sum = sg_v[lid] + sg_v[8u+lid] + sg_v[16u+lid] + sg_v[24u+lid];\n"
        "        w_vp_out[(ulong)c * 6ul + lid] = is_free ? sum : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 4: Single-CB SE(3) Pose-Graph Optimization ----\n"
        "static inline void se3_ql_m(float3 phi, float3 rho, thread float q[9]) {\n"
        "    float px[9], rx[9], px2[9], pr[9], rp[9], prp[9], p2r[9], rp2[9], prp2[9], p2rp[9];\n"
        "    m3_skew(phi, px); m3_skew(rho, rx);\n"
        "    m3_mul(px, px, px2); m3_mul(px, rx, pr); m3_mul(rx, px, rp);\n"
        "    m3_mul(pr, px, prp); m3_mul(px2, rx, p2r); m3_mul(rx, px2, rp2);\n"
        "    m3_mul(pr, px2, prp2); m3_mul(p2r, px, p2rp);\n"
        "    float th2 = dot(phi, phi);\n"
        "    float c1, c2, c3;\n"
        "    if (th2 < 1e-2f) {\n"
        "        float th4 = th2 * th2;\n"
        "        c1 = (1.0f/6.0f) - th2*(1.0f/120.0f) + th4*(1.0f/5040.0f);\n"
        "        c2 = (1.0f/24.0f) - th2*(1.0f/720.0f) + th4*(1.0f/40320.0f);\n"
        "        c3 = (1.0f/120.0f) - th2*(1.0f/2520.0f) + th4*(1.0f/120960.0f);\n"
        "    } else {\n"
        "        float th = sqrt(th2);\n"
        "        float st = sin(th), ct = cos(th);\n"
        "        float t3 = th2 * th, t4 = th2 * th2, t5 = t4 * th;\n"
        "        c1 = (th - st) / t3;\n"
        "        c2 = (th2 + 2.0f*ct - 2.0f) / (2.0f * t4);\n"
        "        c3 = (2.0f*th - 3.0f*st + th*ct) / (2.0f * t5);\n"
        "    }\n"
        "    for (int i = 0; i < 9; i++) {\n"
        "        q[i] = 0.5f*rx[i] + c1*(pr[i]+rp[i]+prp[i]) + c2*(p2r[i]+rp2[i]-3.0f*prp[i]) + c3*(prp2[i]+p2rp[i]);\n"
        "    }\n"
        "}\n"
        "static inline void se3_jr_inv_m(const thread float xi[6], thread float out[36]) {\n"
        "    float3 phi = float3(xi[0], xi[1], xi[2]);\n"
        "    float3 rho = float3(xi[3], xi[4], xi[5]);\n"
        "    float jri[9], qr[9], tmp[9], ll[9];\n"
        "    so3_jr_inv(phi, jri);\n"
        "    se3_ql_m(-phi, -rho, qr);\n"
        "    m3_mul(jri, qr, tmp);\n"
        "    m3_mul(tmp, jri, ll);\n"
        "    for (int i = 0; i < 36; i++) out[i] = 0.0f;\n"
        "    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {\n"
        "        out[r*6+c] = jri[r*3+c];\n"
        "        out[(r+3)*6+c] = -ll[r*3+c];\n"
        "        out[(r+3)*6+(c+3)] = jri[r*3+c];\n"
        "    }\n"
        "}\n"
        "static inline void se3_adj_m(const thread float T[12], thread float ad[36]) {\n"
        "    float tx[9], txr[9];\n"
        "    m3_skew(float3(T[9], T[10], T[11]), tx);\n"
        "    m3_mul(tx, T, txr);\n"
        "    for (int i = 0; i < 36; i++) ad[i] = 0.0f;\n"
        "    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {\n"
        "        ad[r*6+c] = T[r*3+c];\n"
        "        ad[(r+3)*6+c] = txr[r*3+c];\n"
        "        ad[(r+3)*6+(c+3)] = T[r*3+c];\n"
        "    }\n"
        "}\n"
        "static inline void m6_mul(const thread float a[36], const thread float b[36], thread float o[36]) {\n"
        "    for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) {\n"
        "        float s = 0.0f;\n"
        "        for (int k = 0; k < 6; k++) s += a[r*6+k]*b[k*6+c];\n"
        "        o[r*6+c] = s;\n"
        "    }\n"
        "}\n"
        "static inline void m6_at_b(const thread float a[36], const thread float b[36], thread float o[36]) {\n"
        "    for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) {\n"
        "        float s = 0.0f;\n"
        "        for (int k = 0; k < 6; k++) s += a[k*6+r]*b[k*6+c];\n"
        "        o[r*6+c] = s;\n"
        "    }\n"
        "}\n"
        "static inline void pgo_zero_all_ind(device PgoState *st) {\n"
        "    st->ind_lin_e[0]=0u; st->ind_lin_p[0]=0u; st->ind_lin_1[0]=0u;\n"
        "    st->ind_damp_p[0]=0u; st->ind_damp_e[0]=0u; st->ind_damp_1[0]=0u;\n"
        "    st->ind_pcg_p[0]=0u; st->ind_pcg_1[0]=0u; st->ind_commit_p[0]=0u;\n"
        "}\n"
        "static inline void pgo_set_pcg_ind(device PgoState *st, constant PgoP &P, bool en) {\n"
        "    st->ind_pcg_p[0] = en ? P.pose_groups : 0u;\n"
        "    st->ind_pcg_1[0] = en ? 1u : 0u;\n"
        "}\n"
        "static inline void pgo_set_iter_ind(device PgoState *st, constant PgoP &P, bool act, bool lin) {\n"
        "    st->ind_lin_e[0] = (act && lin) ? P.edge_groups : 0u;\n"
        "    st->ind_lin_p[0] = (act && lin) ? P.pose_groups : 0u;\n"
        "    st->ind_lin_1[0] = (act && lin) ? 1u : 0u;\n"
        "    st->ind_damp_p[0] = act ? P.pose_groups : 0u;\n"
        "    st->ind_damp_e[0] = act ? P.edge_groups : 0u;\n"
        "    st->ind_damp_1[0] = act ? 1u : 0u;\n"
        "    st->ind_commit_p[0] = act ? P.pose_groups : 0u;\n"
        "    pgo_set_pcg_ind(st, P, false);\n"
        "}\n"
        "kernel void slam_pgo_init_state(device PgoState *st [[buffer(0)]],\n"
        "                                constant PgoP &P [[buffer(1)]]) {\n"
        "    st->cost_init_hi=0; st->cost_init_lo=0; st->cost_cur_hi=0; st->cost_cur_lo=0;\n"
        "    st->lambda=P.lambda_init; st->nu=2.0f;\n"
        "    st->rz_hi=0; st->rz_lo=0; st->pq_hi=0; st->pq_lo=0; st->r2_hi=0; st->r2_lo=0;\n"
        "    st->tol2=0; st->alpha=0; st->beta=0;\n"
        "    st->err_flags=0u; st->trial_err=0u; st->lm_converged=0u; st->pcg_converged=0u;\n"
        "    st->need_lin=1u; st->accepted_step=0u; st->lm_iters=0u; st->lm_accepted=0u; st->pcg_total_iters=0u;\n"
        "    st->ind_lin_e[1]=1u; st->ind_lin_e[2]=1u; st->ind_lin_e[3]=0u;\n"
        "    st->ind_lin_p[1]=1u; st->ind_lin_p[2]=1u; st->ind_lin_p[3]=0u;\n"
        "    st->ind_lin_1[1]=1u; st->ind_lin_1[2]=1u; st->ind_lin_1[3]=0u;\n"
        "    st->ind_damp_p[1]=1u; st->ind_damp_p[2]=1u; st->ind_damp_p[3]=0u;\n"
        "    st->ind_damp_e[1]=1u; st->ind_damp_e[2]=1u; st->ind_damp_e[3]=0u;\n"
        "    st->ind_damp_1[1]=1u; st->ind_damp_1[2]=1u; st->ind_damp_1[3]=0u;\n"
        "    st->ind_pcg_p[1]=1u; st->ind_pcg_p[2]=1u; st->ind_pcg_p[3]=0u;\n"
        "    st->ind_pcg_1[1]=1u; st->ind_pcg_1[2]=1u; st->ind_pcg_1[3]=0u;\n"
        "    st->ind_commit_p[1]=1u; st->ind_commit_p[2]=1u; st->ind_commit_p[3]=0u;\n"
        "    pgo_set_iter_ind(st, P, true, true);\n"
        "}\n"
        "kernel void slam_pgo_check_arr(\n"
        "    const device float *arr [[buffer(0)]],\n"
        "    device atomic_uint *err_ptr [[buffer(1)]],\n"
        "    constant uint &n [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n && !isfinite(arr[gid])) {\n"
        "        atomic_fetch_or_explicit(err_ptr, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "kernel void slam_pgo_count_csr(\n"
        "    const device uint *ei [[buffer(0)]],\n"
        "    const device uint *ej [[buffer(1)]],\n"
        "    device atomic_uint *deg [[buffer(2)]],\n"
        "    device atomic_uint *err_ptr [[buffer(3)]],\n"
        "    constant PgoP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_edges) return;\n"
        "    uint u = ei[gid], v = ej[gid];\n"
        "    if (u >= P.n_poses || v >= P.n_poses) {\n"
        "        atomic_fetch_or_explicit(err_ptr, 2u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    atomic_fetch_add_explicit(&deg[u], 1u, memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&deg[v], 1u, memory_order_relaxed);\n"
        "}\n"
        "kernel void slam_pgo_scatter_csr(\n"
        "    const device uint *ei [[buffer(0)]],\n"
        "    const device uint *ej [[buffer(1)]],\n"
        "    device atomic_uint *cur [[buffer(2)]],\n"
        "    device uint *adj_e [[buffer(3)]],\n"
        "    device uint *adj_n [[buffer(4)]],\n"
        "    const device PgoState *st [[buffer(5)]],\n"
        "    constant PgoP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_edges || st->err_flags != 0u) return;\n"
        "    uint u = ei[gid], v = ej[gid];\n"
        "    if (u >= P.n_poses || v >= P.n_poses) return;\n"
        "    uint pu = atomic_fetch_add_explicit(&cur[u], 1u, memory_order_relaxed);\n"
        "    adj_e[pu] = (gid << 1u) | 0u; adj_n[pu] = v;\n"
        "    uint pv = atomic_fetch_add_explicit(&cur[v], 1u, memory_order_relaxed);\n"
        "    adj_e[pv] = (gid << 1u) | 1u; adj_n[pv] = u;\n"
        "}\n"
        "kernel void slam_pgo_check_setup(device PgoState *st [[buffer(0)]],\n"
        "                                 constant PgoP &P [[buffer(1)]]) {\n"
        "    if (st->err_flags != 0u) {\n"
        "        st->lm_converged = 2u;\n"
        "        pgo_zero_all_ind(st);\n"
        "    } else {\n"
        "        pgo_set_iter_ind(st, P, true, true);\n"
        "    }\n"
        "}\n"
        "kernel void slam_pgo_edge_lin(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device uint *ei [[buffer(1)]],\n"
        "    const device uint *ej [[buffer(2)]],\n"
        "    const device float *emeas [[buffer(3)]],\n"
        "    const device float *einfo [[buffer(4)]],\n"
        "    device float *h_ii [[buffer(5)]],\n"
        "    device float *h_jj [[buffer(6)]],\n"
        "    device float *h_ij [[buffer(7)]],\n"
        "    device float *g_i [[buffer(8)]],\n"
        "    device float *g_j [[buffer(9)]],\n"
        "    device float2 *cost_part [[buffer(10)]],\n"
        "    device atomic_uint *err_ptr [[buffer(11)]],\n"
        "    constant PgoP &P [[buffer(12)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint e = tgid * SLAM_PGO_TG + lid;\n"
        "    float2 lc = float2(0.0f);\n"
        "    if (e < P.n_edges) {\n"
        "        uint u = ei[e], v = ej[e];\n"
        "        float tu[12], tv[12], zm[12];\n"
        "        for (int i = 0; i < 12; i++) {\n"
        "            tu[i] = poses[(ulong)u*12ul + i];\n"
        "            tv[i] = poses[(ulong)v*12ul + i];\n"
        "            zm[i] = emeas[(ulong)e*12ul + i];\n"
        "        }\n"
        "        float tui[12], trel[12], zmi[12], et[12], ev[6];\n"
        "        se3_inv(tu, tui); se3_compose(tui, tv, trel);\n"
        "        se3_inv(zm, zmi); se3_compose(zmi, trel, et);\n"
        "        se3_log(et, ev);\n"
        "        bool ok = true;\n"
        "        for (int d = 0; d < 6; d++) if (!isfinite(ev[d])) ok = false;\n"
        "        float om[36], ome[6];\n"
        "        if (P.has_info != 0u) {\n"
        "            const device float *pk = einfo + (ulong)e * 21ul;\n"
        "            int idx = 0;\n"
        "            for (int r = 0; r < 6; r++) for (int c = r; c < 6; c++) {\n"
        "                float val = pk[idx++]; om[r*6+c]=val; om[c*6+r]=val;\n"
        "            }\n"
        "        } else {\n"
        "            for (int i = 0; i < 36; i++) om[i] = 0.0f;\n"
        "            for (int i = 0; i < 6; i++) om[i*6+i] = 1.0f;\n"
        "        }\n"
        "        float s = 0.0f;\n"
        "        for (int r = 0; r < 6; r++) {\n"
        "            float sum = 0.0f;\n"
        "            for (int c = 0; c < 6; c++) sum += om[r*6+c]*ev[c];\n"
        "            ome[r] = sum; s += ev[r]*sum;\n"
        "        }\n"
        "        if (!ok || !isfinite(s)) {\n"
        "            atomic_fetch_or_explicit(err_ptr, 1u, memory_order_relaxed);\n"
        "        } else {\n"
        "            s = max(s, 0.0f);\n"
        "            float2 lw = eval_loss(P.loss, P.hdelta, s);\n"
        "            lc = float2(0.5f * lw.x, 0.0f);\n"
        "            float w2 = lw.y * lw.y;\n"
        "            for (int k = 0; k < 36; k++) om[k] *= w2;\n"
        "            for (int d = 0; d < 6; d++) ome[d] *= w2;\n"
        "            if (u == v) {\n"
        "                for (int k = 0; k < 21; k++) { h_ii[(ulong)e*21ul+k]=0; h_jj[(ulong)e*21ul+k]=0; }\n"
        "                for (int k = 0; k < 36; k++) h_ij[(ulong)e*36ul+k]=0;\n"
        "                for (int k = 0; k < 6; k++) { g_i[(ulong)e*6ul+k]=0; g_j[(ulong)e*6ul+k]=0; }\n"
        "            } else {\n"
        "                float jj[36], tji[12], adj[36], ji[36];\n"
        "                se3_jr_inv_m(ev, jj);\n"
        "                se3_inv(trel, tji);\n"
        "                se3_adj_m(tji, adj);\n"
        "                m6_mul(jj, adj, ji);\n"
        "                for (int k = 0; k < 36; k++) ji[k] = -ji[k];\n"
        "                float om_ji[36], om_jj[36], hii[36], hjj[36], hij[36];\n"
        "                m6_mul(om, ji, om_ji); m6_mul(om, jj, om_jj);\n"
        "                m6_at_b(ji, om_ji, hii); m6_at_b(jj, om_jj, hjj); m6_at_b(ji, om_jj, hij);\n"
        "                int idx = 0;\n"
        "                for (int r = 0; r < 6; r++) for (int c = r; c < 6; c++) {\n"
        "                    h_ii[(ulong)e*21ul+idx] = 0.5f*(hii[r*6+c]+hii[c*6+r]);\n"
        "                    h_jj[(ulong)e*21ul+idx] = 0.5f*(hjj[r*6+c]+hjj[c*6+r]);\n"
        "                    idx++;\n"
        "                }\n"
        "                for (int k = 0; k < 36; k++) h_ij[(ulong)e*36ul+k] = hij[k];\n"
        "                for (int r = 0; r < 6; r++) {\n"
        "                    float si = 0.0f, sj = 0.0f;\n"
        "                    for (int k = 0; k < 6; k++) { si += ji[k*6+r]*ome[k]; sj += jj[k*6+r]*ome[k]; }\n"
        "                    g_i[(ulong)e*6ul+r] = -si; g_j[(ulong)e*6ul+r] = -sj;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_c[4];\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 4u, sg_c);\n"
        "    if (lid == 0u) cost_part[tgid] = tc;\n"
        "}\n"
        "kernel void slam_pgo_node_assemble(\n"
        "    const device uint *off [[buffer(0)]],\n"
        "    const device uint *adj_e [[buffer(1)]],\n"
        "    const device float *h_ii [[buffer(2)]],\n"
        "    const device float *h_jj [[buffer(3)]],\n"
        "    const device float *g_i [[buffer(4)]],\n"
        "    const device float *g_j [[buffer(5)]],\n"
        "    device float *h_diag [[buffer(6)]],\n"
        "    device float *grad [[buffer(7)]],\n"
        "    constant PgoP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_poses) return;\n"
        "    float hd[21]; for (int i = 0; i < 21; i++) hd[i] = 0.0f;\n"
        "    float gv[6];  for (int i = 0; i < 6; i++) gv[i] = 0.0f;\n"
        "    if (gid >= P.n_fixed) {\n"
        "        uint a0 = off[gid], a1 = off[gid + 1u];\n"
        "        for (uint a = a0; a < a1; a++) {\n"
        "            uint code = adj_e[a], e = code >> 1u, dir = code & 1u;\n"
        "            const device float *hb = (dir == 0u ? h_ii : h_jj) + (ulong)e * 21ul;\n"
        "            const device float *gb = (dir == 0u ? g_i : g_j) + (ulong)e * 6ul;\n"
        "            for (int k = 0; k < 21; k++) hd[k] += hb[k];\n"
        "            for (int k = 0; k < 6; k++) gv[k] += gb[k];\n"
        "        }\n"
        "    }\n"
        "    for (int k = 0; k < 21; k++) h_diag[(ulong)gid*21ul+k] = hd[k];\n"
        "    for (int k = 0; k < 6; k++) grad[(ulong)gid*6ul+k] = gv[k];\n"
        "}\n"
        "kernel void slam_pgo_lin_finish(\n"
        "    const device float2 *cost_part [[buffer(0)]],\n"
        "    const device float *grad [[buffer(1)]],\n"
        "    device PgoState *st [[buffer(2)]],\n"
        "    constant PgoP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lc = float2(0.0f);\n"
        "    for (uint i = lid; i < P.edge_groups; i += SLAM_RED_TG) lc = dd_add(lc, cost_part[i]);\n"
        "    float gmax = 0.0f;\n"
        "    for (uint i = P.n_fixed * 6u + lid; i < P.n_poses * 6u; i += SLAM_RED_TG) gmax = max(gmax, abs(grad[i]));\n"
        "    threadgroup float2 sg_c[8];\n"
        "    threadgroup float sg_g[8];\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 8u, sg_c);\n"
        "    float gm = simd_max(gmax);\n"
        "    if (sgl == 0u) sg_g[sgid] = gm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float g_all = 0.0f;\n"
        "    if (sgid == 0u) { float x = (sgl < 8u) ? sg_g[sgl] : 0.0f; g_all = simd_max(x); }\n"
        "    if (lid == 0u) {\n"
        "        st->cost_cur_hi = tc.x; st->cost_cur_lo = tc.y;\n"
        "        if (P.iter_idx == 0u) { st->cost_init_hi = tc.x; st->cost_init_lo = tc.y; }\n"
        "        st->need_lin = 0u;\n"
        "        if (st->err_flags != 0u || !isfinite(tc.x + tc.y)) {\n"
        "            if (!isfinite(tc.x + tc.y)) st->err_flags |= 1u;\n"
        "            st->lm_converged = 2u;\n"
        "            pgo_zero_all_ind(st);\n"
        "        } else if (P.fixed_iters == 0u && g_all <= P.grad_tol) {\n"
        "            st->lm_converged = 1u;\n"
        "            pgo_zero_all_ind(st);\n"
        "        } else {\n"
        "            pgo_set_iter_ind(st, P, true, false);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void slam_pgo_damp_inv(\n"
        "    const device float *h_diag [[buffer(0)]],\n"
        "    const device float *grad [[buffer(1)]],\n"
        "    device float *h_damp [[buffer(2)]],\n"
        "    device float *m_inv [[buffer(3)]],\n"
        "    device float *dx [[buffer(4)]],\n"
        "    device float *r_v [[buffer(5)]],\n"
        "    device float *z_v [[buffer(6)]],\n"
        "    device float *p_v [[buffer(7)]],\n"
        "    device float2 *b2_part [[buffer(8)]],\n"
        "    device float2 *rz_part [[buffer(9)]],\n"
        "    const device PgoState *st [[buffer(10)]],\n"
        "    constant PgoP &P [[buffer(11)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint p = tgid * SLAM_PGO_TG + lid;\n"
        "    float2 lb = float2(0.0f), lrz = float2(0.0f);\n"
        "    if (p < P.n_poses) {\n"
        "        device float *hd = h_damp + (ulong)p * 21ul;\n"
        "        device float *mi = m_inv + (ulong)p * 21ul;\n"
        "        device float *dxp = dx + (ulong)p * 6ul;\n"
        "        device float *rp = r_v + (ulong)p * 6ul;\n"
        "        device float *zp = z_v + (ulong)p * 6ul;\n"
        "        device float *pp = p_v + (ulong)p * 6ul;\n"
        "        if (p < P.n_fixed) {\n"
        "            for (int i = 0; i < 21; i++) { hd[i]=0; mi[i]=0; }\n"
        "            for (int i = 0; i < 6; i++) { dxp[i]=0; rp[i]=0; zp[i]=0; pp[i]=0; }\n"
        "        } else {\n"
        "            const device float *hb = h_diag + (ulong)p * 21ul;\n"
        "            float hdl[21], mil[21];\n"
        "            for (int i = 0; i < 21; i++) hdl[i] = hb[i];\n"
        "            float lam = st->lambda;\n"
        "            const int d6[6] = {0, 6, 11, 15, 18, 20};\n"
        "            for (int d = 0; d < 6; d++) { int di = d6[d]; hdl[di] += lam * max(hb[di], SLAM_DAMP_FLOOR); }\n"
        "            chol6_inv(hdl, mil);\n"
        "            for (int i = 0; i < 21; i++) { hd[i]=hdl[i]; mi[i]=mil[i]; }\n"
        "            float gp[6], zl[6];\n"
        "            const device float *g0 = grad + (ulong)p * 6ul;\n"
        "            for (int i = 0; i < 6; i++) { gp[i]=g0[i]; dxp[i]=0; rp[i]=gp[i]; }\n"
        "            s6_mv(mi, gp, zl);\n"
        "            for (int i = 0; i < 6; i++) {\n"
        "                zp[i]=zl[i]; pp[i]=zl[i];\n"
        "                lb = dd_add_f(lb, gp[i]*gp[i]);\n"
        "                lrz = dd_add_f(lrz, gp[i]*zl[i]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg0[4], sg1[4];\n"
        "    float2 tb = dd_tg_sum(lb, lid, sgl, sgid, 4u, sg0);\n"
        "    float2 trz = dd_tg_sum(lrz, lid, sgl, sgid, 4u, sg1);\n"
        "    if (lid == 0u) { b2_part[tgid] = tb; rz_part[tgid] = trz; }\n"
        "}\n"
        "kernel void slam_pgo_pcg_init(\n"
        "    const device float2 *b2_part [[buffer(0)]],\n"
        "    const device float2 *rz_part [[buffer(1)]],\n"
        "    device PgoState *st [[buffer(2)]],\n"
        "    constant PgoP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lb = float2(0.0f), lrz = float2(0.0f);\n"
        "    for (uint i = lid; i < P.pose_groups; i += SLAM_RED_TG) {\n"
        "        lb = dd_add(lb, b2_part[i]); lrz = dd_add(lrz, rz_part[i]);\n"
        "    }\n"
        "    threadgroup float2 sg0[8], sg1[8];\n"
        "    float2 tb = dd_tg_sum(lb, lid, sgl, sgid, 8u, sg0);\n"
        "    float2 trz = dd_tg_sum(lrz, lid, sgl, sgid, 8u, sg1);\n"
        "    if (lid == 0u) {\n"
        "        st->lm_iters++;\n"
        "        float b2 = tb.x + tb.y, rz = trz.x + trz.y;\n"
        "        st->rz_hi = trz.x; st->rz_lo = trz.y;\n"
        "        st->tol2 = P.pcg_rtol2 * b2;\n"
        "        if (b2 == 0.0f) { st->pcg_converged = 1u; pgo_set_pcg_ind(st, P, false); }\n"
        "        else if (!isfinite(rz) || rz <= 0.0f) { st->pcg_converged = 2u; pgo_set_pcg_ind(st, P, false); }\n"
        "        else { st->pcg_converged = 0u; pgo_set_pcg_ind(st, P, true); }\n"
        "    }\n"
        "}\n"
        "kernel void slam_pgo_spmv(\n"
        "    const device uint *off [[buffer(0)]],\n"
        "    const device uint *adj_e [[buffer(1)]],\n"
        "    const device uint *adj_n [[buffer(2)]],\n"
        "    const device float *h_damp [[buffer(3)]],\n"
        "    const device float *h_ij [[buffer(4)]],\n"
        "    const device float *p_v [[buffer(5)]],\n"
        "    device float *q_v [[buffer(6)]],\n"
        "    device float2 *pq_part [[buffer(7)]],\n"
        "    constant PgoP &P [[buffer(8)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint p = tgid * SLAM_PGO_TG + lid;\n"
        "    float2 lpq = float2(0.0f);\n"
        "    if (p < P.n_poses) {\n"
        "        device float *qo = q_v + (ulong)p * 6ul;\n"
        "        if (p < P.n_fixed) {\n"
        "            for (int i = 0; i < 6; i++) qo[i] = 0.0f;\n"
        "        } else {\n"
        "            const device float *pp = p_v + (ulong)p * 6ul;\n"
        "            float pl[6] = {pp[0], pp[1], pp[2], pp[3], pp[4], pp[5]};\n"
        "            float acc[6];\n"
        "            s6_mv(h_damp + (ulong)p * 21ul, pl, acc);\n"
        "            uint a0 = off[p], a1 = off[p + 1u];\n"
        "            for (uint a = a0; a < a1; a++) {\n"
        "                uint nbr = adj_n[a];\n"
        "                if (nbr < P.n_fixed) continue;\n"
        "                uint code = adj_e[a], e = code >> 1u, dir = code & 1u;\n"
        "                const device float *he = h_ij + (ulong)e * 36ul;\n"
        "                const device float *pn = p_v + (ulong)nbr * 6ul;\n"
        "                float n0=pn[0], n1=pn[1], n2=pn[2], n3=pn[3], n4=pn[4], n5=pn[5];\n"
        "                if (dir == 0u) {\n"
        "                    for (int r = 0; r < 6; r++) {\n"
        "                        acc[r] += he[r*6+0]*n0 + he[r*6+1]*n1 + he[r*6+2]*n2 + he[r*6+3]*n3 + he[r*6+4]*n4 + he[r*6+5]*n5;\n"
        "                    }\n"
        "                } else {\n"
        "                    for (int r = 0; r < 6; r++) {\n"
        "                        acc[r] += he[0*6+r]*n0 + he[1*6+r]*n1 + he[2*6+r]*n2 + he[3*6+r]*n3 + he[4*6+r]*n4 + he[5*6+r]*n5;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            for (int i = 0; i < 6; i++) { qo[i] = acc[i]; lpq = dd_add_f(lpq, pl[i]*acc[i]); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg0[4];\n"
        "    float2 tp = dd_tg_sum(lpq, lid, sgl, sgid, 4u, sg0);\n"
        "    if (lid == 0u) pq_part[tgid] = tp;\n"
        "}\n"
        "kernel void slam_pgo_pcg_alpha(\n"
        "    const device float2 *pq_part [[buffer(0)]],\n"
        "    device PgoState *st [[buffer(1)]],\n"
        "    constant PgoP &P [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lp = float2(0.0f);\n"
        "    for (uint i = lid; i < P.pose_groups; i += SLAM_RED_TG) lp = dd_add(lp, pq_part[i]);\n"
        "    threadgroup float2 sg0[8];\n"
        "    float2 tp = dd_tg_sum(lp, lid, sgl, sgid, 8u, sg0);\n"
        "    if (lid == 0u) {\n"
        "        st->pcg_total_iters++;\n"
        "        float pq = tp.x + tp.y, rz = st->rz_hi + st->rz_lo;\n"
        "        if (!isfinite(pq) || pq <= 0.0f) { st->pcg_converged = 2u; pgo_set_pcg_ind(st, P, false); return; }\n"
        "        float a = rz / pq;\n"
        "        if (!isfinite(a)) { st->pcg_converged = 2u; pgo_set_pcg_ind(st, P, false); return; }\n"
        "        st->alpha = a;\n"
        "    }\n"
        "}\n"
        "kernel void slam_pgo_pcg_update(\n"
        "    const device float *m_inv [[buffer(0)]],\n"
        "    const device float *p_v [[buffer(1)]],\n"
        "    const device float *q_v [[buffer(2)]],\n"
        "    device float *dx [[buffer(3)]],\n"
        "    device float *r_v [[buffer(4)]],\n"
        "    device float *z_v [[buffer(5)]],\n"
        "    device float2 *r2_part [[buffer(6)]],\n"
        "    device float2 *rz_part [[buffer(7)]],\n"
        "    const device PgoState *st [[buffer(8)]],\n"
        "    constant PgoP &P [[buffer(9)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint p = tgid * SLAM_PGO_TG + lid;\n"
        "    float2 lr2 = float2(0.0f), lrz = float2(0.0f);\n"
        "    if (p < P.n_poses && p >= P.n_fixed) {\n"
        "        float a = st->alpha;\n"
        "        device float *dxp = dx + (ulong)p * 6ul;\n"
        "        device float *rp = r_v + (ulong)p * 6ul;\n"
        "        const device float *pp = p_v + (ulong)p * 6ul;\n"
        "        const device float *qp = q_v + (ulong)p * 6ul;\n"
        "        float rl[6], zl[6];\n"
        "        for (int i = 0; i < 6; i++) {\n"
        "            dxp[i] += a * pp[i];\n"
        "            rl[i] = rp[i] - a * qp[i];\n"
        "            rp[i] = rl[i];\n"
        "            lr2 = dd_add_f(lr2, rl[i]*rl[i]);\n"
        "        }\n"
        "        s6_mv(m_inv + (ulong)p * 21ul, rl, zl);\n"
        "        device float *zp = z_v + (ulong)p * 6ul;\n"
        "        for (int i = 0; i < 6; i++) { zp[i]=zl[i]; lrz = dd_add_f(lrz, rl[i]*zl[i]); }\n"
        "    }\n"
        "    threadgroup float2 sg0[4], sg1[4];\n"
        "    float2 tr2 = dd_tg_sum(lr2, lid, sgl, sgid, 4u, sg0);\n"
        "    float2 trz = dd_tg_sum(lrz, lid, sgl, sgid, 4u, sg1);\n"
        "    if (lid == 0u) { r2_part[tgid] = tr2; rz_part[tgid] = trz; }\n"
        "}\n"
        "kernel void slam_pgo_pcg_beta(\n"
        "    const device float2 *r2_part [[buffer(0)]],\n"
        "    const device float2 *rz_part [[buffer(1)]],\n"
        "    device PgoState *st [[buffer(2)]],\n"
        "    constant PgoP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lr2 = float2(0.0f), lrz = float2(0.0f);\n"
        "    for (uint i = lid; i < P.pose_groups; i += SLAM_RED_TG) {\n"
        "        lr2 = dd_add(lr2, r2_part[i]); lrz = dd_add(lrz, rz_part[i]);\n"
        "    }\n"
        "    threadgroup float2 sg0[8], sg1[8];\n"
        "    float2 tr2 = dd_tg_sum(lr2, lid, sgl, sgid, 8u, sg0);\n"
        "    float2 trz = dd_tg_sum(lrz, lid, sgl, sgid, 8u, sg1);\n"
        "    if (lid == 0u) {\n"
        "        float r2 = tr2.x + tr2.y, rz_new = trz.x + trz.y, rz_old = st->rz_hi + st->rz_lo;\n"
        "        if (!isfinite(r2) || !isfinite(rz_new)) { st->pcg_converged = 2u; pgo_set_pcg_ind(st, P, false); }\n"
        "        else if (r2 <= st->tol2) { st->pcg_converged = 1u; pgo_set_pcg_ind(st, P, false); }\n"
        "        else if (rz_new <= 0.0f || rz_old <= 0.0f) { st->pcg_converged = 2u; pgo_set_pcg_ind(st, P, false); }\n"
        "        else { st->beta = rz_new / rz_old; st->rz_hi = trz.x; st->rz_lo = trz.y; }\n"
        "    }\n"
        "}\n"
        "kernel void slam_pgo_pcg_upd_p(\n"
        "    const device float *z_v [[buffer(0)]],\n"
        "    device float *p_v [[buffer(1)]],\n"
        "    const device PgoState *st [[buffer(2)]],\n"
        "    constant PgoP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_poses || gid < P.n_fixed) return;\n"
        "    float b = st->beta;\n"
        "    const device float *zp = z_v + (ulong)gid * 6ul;\n"
        "    device float *pp = p_v + (ulong)gid * 6ul;\n"
        "    for (int i = 0; i < 6; i++) pp[i] = zp[i] + b * pp[i];\n"
        "}\n"
        "kernel void slam_pgo_retract(\n"
        "    const device float *poses [[buffer(0)]],\n"
        "    const device float *h_diag [[buffer(1)]],\n"
        "    const device float *grad [[buffer(2)]],\n"
        "    const device float *dx [[buffer(3)]],\n"
        "    const device float *r_v [[buffer(4)]],\n"
        "    device float *poses_tr [[buffer(5)]],\n"
        "    device float2 *pred_part [[buffer(6)]],\n"
        "    device PgoState *st [[buffer(7)]],\n"
        "    constant PgoP &P [[buffer(8)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint p = tgid * SLAM_PGO_TG + lid;\n"
        "    if (p == 0u) st->trial_err = 0u;\n"
        "    float2 lpr = float2(0.0f);\n"
        "    if (p < P.n_poses) {\n"
        "        const device float *po = poses + (ulong)p * 12ul;\n"
        "        device float *pt = poses_tr + (ulong)p * 12ul;\n"
        "        if (p < P.n_fixed) {\n"
        "            for (int i = 0; i < 12; i++) pt[i] = po[i];\n"
        "        } else {\n"
        "            const device float *dxp = dx + (ulong)p * 6ul;\n"
        "            const device float *gp = grad + (ulong)p * 6ul;\n"
        "            const device float *rp = r_v + (ulong)p * 6ul;\n"
        "            const device float *hb = h_diag + (ulong)p * 21ul;\n"
        "            float xi[6] = {dxp[0], dxp[1], dxp[2], dxp[3], dxp[4], dxp[5]};\n"
        "            float lam = st->lambda;\n"
        "            const int d6[6] = {0, 6, 11, 15, 18, 20};\n"
        "            for (int d = 0; d < 6; d++) {\n"
        "                float da = lam * max(hb[d6[d]], SLAM_DAMP_FLOOR);\n"
        "                lpr = dd_add_f(lpr, 0.5f * xi[d] * (gp[d] + da * xi[d] + rp[d]));\n"
        "            }\n"
        "            float dT[12], Tcur[12], Tnew[12];\n"
        "            for (int i = 0; i < 12; i++) Tcur[i] = po[i];\n"
        "            se3_exp(xi, dT);\n"
        "            se3_compose(Tcur, dT, Tnew);\n"
        "            for (int i = 0; i < 12; i++) pt[i] = Tnew[i];\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg0[4];\n"
        "    float2 tp = dd_tg_sum(lpr, lid, sgl, sgid, 4u, sg0);\n"
        "    if (lid == 0u) pred_part[tgid] = tp;\n"
        "}\n"
        "kernel void slam_pgo_edge_cost(\n"
        "    const device float *poses_tr [[buffer(0)]],\n"
        "    const device uint *ei [[buffer(1)]],\n"
        "    const device uint *ej [[buffer(2)]],\n"
        "    const device float *emeas [[buffer(3)]],\n"
        "    const device float *einfo [[buffer(4)]],\n"
        "    device float2 *cost_part [[buffer(5)]],\n"
        "    device atomic_uint *trial_err [[buffer(6)]],\n"
        "    constant PgoP &P [[buffer(7)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint e = tgid * SLAM_PGO_TG + lid;\n"
        "    float2 lc = float2(0.0f);\n"
        "    if (e < P.n_edges) {\n"
        "        uint u = ei[e], v = ej[e];\n"
        "        float tu[12], tv[12], zm[12];\n"
        "        for (int i = 0; i < 12; i++) {\n"
        "            tu[i] = poses_tr[(ulong)u*12ul+i];\n"
        "            tv[i] = poses_tr[(ulong)v*12ul+i];\n"
        "            zm[i] = emeas[(ulong)e*12ul+i];\n"
        "        }\n"
        "        float tui[12], trel[12], zmi[12], et[12], ev[6];\n"
        "        se3_inv(tu, tui); se3_compose(tui, tv, trel);\n"
        "        se3_inv(zm, zmi); se3_compose(zmi, trel, et);\n"
        "        se3_log(et, ev);\n"
        "        bool ok = true;\n"
        "        for (int d = 0; d < 6; d++) if (!isfinite(ev[d])) ok = false;\n"
        "        float s = 0.0f;\n"
        "        if (P.has_info != 0u) {\n"
        "            const device float *pk = einfo + (ulong)e * 21ul;\n"
        "            int idx = 0;\n"
        "            for (int r = 0; r < 6; r++) for (int c = r; c < 6; c++) {\n"
        "                float val = pk[idx++];\n"
        "                s += (r == c ? 1.0f : 2.0f) * val * ev[r] * ev[c];\n"
        "            }\n"
        "        } else {\n"
        "            for (int d = 0; d < 6; d++) s += ev[d]*ev[d];\n"
        "        }\n"
        "        if (!ok || !isfinite(s)) atomic_fetch_or_explicit(trial_err, 1u, memory_order_relaxed);\n"
        "        else { s = max(s, 0.0f); float2 lw = eval_loss(P.loss, P.hdelta, s); lc = float2(0.5f*lw.x, 0.0f); }\n"
        "    }\n"
        "    threadgroup float2 sg0[4];\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 4u, sg0);\n"
        "    if (lid == 0u) cost_part[tgid] = tc;\n"
        "}\n"
        "kernel void slam_pgo_lm_decide(\n"
        "    const device float2 *cost_part [[buffer(0)]],\n"
        "    const device float2 *pred_part [[buffer(1)]],\n"
        "    device PgoState *st [[buffer(2)]],\n"
        "    constant PgoP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lc = float2(0.0f), lp = float2(0.0f);\n"
        "    for (uint i = lid; i < P.edge_groups; i += SLAM_RED_TG) lc = dd_add(lc, cost_part[i]);\n"
        "    for (uint i = lid; i < P.pose_groups; i += SLAM_RED_TG) lp = dd_add(lp, pred_part[i]);\n"
        "    threadgroup float2 sg0[8], sg1[8];\n"
        "    float2 tc = dd_tg_sum(lc, lid, sgl, sgid, 8u, sg0);\n"
        "    float2 tp = dd_tg_sum(lp, lid, sgl, sgid, 8u, sg1);\n"
        "    if (lid == 0u) {\n"
        "        float cost_cur = st->cost_cur_hi + st->cost_cur_lo;\n"
        "        float cost_tr = tc.x + tc.y;\n"
        "        float pred = tp.x + tp.y;\n"
        "        bool ok = (st->trial_err == 0u && isfinite(cost_tr) && pred > 0.0f && cost_tr <= cost_cur);\n"
        "        float rho = ok ? ((cost_cur - cost_tr) / pred) : -1.0f;\n"
        "        if (ok && rho > 0.0f) {\n"
        "            float rel_dec = (cost_cur - cost_tr) / (cost_cur + 1e-12f);\n"
        "            st->cost_cur_hi = tc.x; st->cost_cur_lo = tc.y;\n"
        "            st->accepted_step = 1u; st->lm_accepted++; st->need_lin = 1u;\n"
        "            float t = 2.0f * rho - 1.0f;\n"
        "            float fac = max(1.0f / 3.0f, 1.0f - t * t * t);\n"
        "            st->lambda = max(P.lambda_min, st->lambda * fac);\n"
        "            st->nu = 2.0f;\n"
        "            if (P.fixed_iters == 0u && rel_dec <= P.cost_rtol) {\n"
        "                st->lm_converged = 1u;\n"
        "                pgo_set_iter_ind(st, P, false, false);\n"
        "                st->ind_commit_p[0] = P.pose_groups;\n"
        "            } else {\n"
        "                pgo_set_iter_ind(st, P, true, true);\n"
        "            }\n"
        "        } else {\n"
        "            st->accepted_step = 0u; st->need_lin = 0u;\n"
        "            float nl = st->lambda * st->nu;\n"
        "            st->nu = min(st->nu * 2.0f, 1e6f);\n"
        "            if (nl > P.lambda_max) {\n"
        "                st->lambda = P.lambda_max;\n"
        "                if (P.fixed_iters == 0u) pgo_zero_all_ind(st);\n"
        "                else pgo_set_iter_ind(st, P, true, false);\n"
        "            } else {\n"
        "                st->lambda = nl;\n"
        "                pgo_set_iter_ind(st, P, true, false);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void slam_pgo_commit(\n"
        "    const device float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    const device PgoState *st [[buffer(2)]],\n"
        "    constant PgoP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_poses || gid < P.n_fixed || st->accepted_step == 0u) return;\n"
        "    ulong base = (ulong)gid * 12ul;\n"
        "    for (uint i = 0u; i < 12u; i++) dst[base + i] = src[base + i];\n"
        "}\n"
        "kernel void slam_pgo_finalize(\n"
        "    const device PgoState *st [[buffer(0)]],\n"
        "    device float *sum_out [[buffer(1)]]) {\n"
        "    uint ef = st->err_flags;\n"
        "    sum_out[0] = st->cost_init_hi + st->cost_init_lo;\n"
        "    sum_out[1] = st->cost_cur_hi + st->cost_cur_lo;\n"
        "    sum_out[2] = float(st->lm_iters);\n"
        "    sum_out[3] = (ef & 1u) != 0u ? 1.0f : ((ef & 2u) != 0u ? 2.0f : 0.0f);\n"
        "    sum_out[4] = float(st->lm_accepted);\n"
        "    sum_out[5] = float(st->pcg_total_iters);\n"
        "    sum_out[6] = (st->lm_converged == 1u) ? 1.0f : 0.0f;\n"
        "    sum_out[7] = st->lambda;\n"
        "}\n";

    NSMutableString *s = [[NSMutableString alloc] initWithCapacity:48000u];
    [s appendString:[NSString stringWithUTF8String:src_part1]];
    [s appendString:[NSString stringWithUTF8String:src_part2]];
    [s appendString:[NSString stringWithUTF8String:src_part3]];
    return s;
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Library & Pipelines (ARC Cleanup on Failure)
// ---------------------------------------------------------------------------

typedef struct slam_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    // Utility
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> scan_blocks;
    id<MTLComputePipelineState> scan_top;
    id<MTLComputePipelineState> scan_add;
    // Pillar 1: IMU
    id<MTLComputePipelineState> imu_preint;
    id<MTLComputePipelineState> imu_summary;
    // Pillar 2: Reprojection
    id<MTLComputePipelineState> reproj_jac;
    id<MTLComputePipelineState> reproj_reduce;
    // Pillar 3: BA
    id<MTLComputePipelineState> ba_init_state;
    id<MTLComputePipelineState> ba_copy_check;
    id<MTLComputePipelineState> ba_count_csr;
    id<MTLComputePipelineState> ba_scatter_csr;
    id<MTLComputePipelineState> ba_check_setup;
    id<MTLComputePipelineState> ba_lin_cam;
    id<MTLComputePipelineState> ba_lin_pt;
    id<MTLComputePipelineState> ba_lin_finish;
    id<MTLComputePipelineState> ba_damp_pt;
    id<MTLComputePipelineState> ba_damp_cam_rhs;
    id<MTLComputePipelineState> ba_pcg_init;
    id<MTLComputePipelineState> ba_schur_pt;
    id<MTLComputePipelineState> ba_schur_cam;
    id<MTLComputePipelineState> ba_pcg_alpha;
    id<MTLComputePipelineState> ba_pcg_update;
    id<MTLComputePipelineState> ba_pcg_beta;
    id<MTLComputePipelineState> ba_pcg_upd_p;
    id<MTLComputePipelineState> ba_backsub_pt;
    id<MTLComputePipelineState> ba_retract_cam;
    id<MTLComputePipelineState> ba_trial_cost;
    id<MTLComputePipelineState> ba_lm_decide;
    id<MTLComputePipelineState> ba_commit;
    id<MTLComputePipelineState> ba_finalize;
    id<MTLComputePipelineState> ba_w_vp_only;
    // Pillar 4: PGO
    id<MTLComputePipelineState> pgo_init_state;
    id<MTLComputePipelineState> pgo_check_arr;
    id<MTLComputePipelineState> pgo_count_csr;
    id<MTLComputePipelineState> pgo_scatter_csr;
    id<MTLComputePipelineState> pgo_check_setup;
    id<MTLComputePipelineState> pgo_edge_lin;
    id<MTLComputePipelineState> pgo_node_assemble;
    id<MTLComputePipelineState> pgo_lin_finish;
    id<MTLComputePipelineState> pgo_damp_inv;
    id<MTLComputePipelineState> pgo_pcg_init;
    id<MTLComputePipelineState> pgo_spmv;
    id<MTLComputePipelineState> pgo_pcg_alpha;
    id<MTLComputePipelineState> pgo_pcg_update;
    id<MTLComputePipelineState> pgo_pcg_beta;
    id<MTLComputePipelineState> pgo_pcg_upd_p;
    id<MTLComputePipelineState> pgo_retract;
    id<MTLComputePipelineState> pgo_edge_cost;
    id<MTLComputePipelineState> pgo_lm_decide;
    id<MTLComputePipelineState> pgo_commit;
    id<MTLComputePipelineState> pgo_finalize;
    struct slam_gpu_cache *next;
} slam_gpu_cache;

static pthread_mutex_t g_slam_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static slam_gpu_cache *g_slam_cache_head = NULL;

static void clear_slam_cache(slam_gpu_cache *n)
{
    if (n == NULL) {
        return;
    }
    n->zero_u32 = nil; n->scan_blocks = nil; n->scan_top = nil; n->scan_add = nil;
    n->imu_preint = nil; n->imu_summary = nil;
    n->reproj_jac = nil; n->reproj_reduce = nil;
    n->ba_init_state = nil; n->ba_copy_check = nil; n->ba_count_csr = nil;
    n->ba_scatter_csr = nil; n->ba_check_setup = nil; n->ba_lin_cam = nil;
    n->ba_lin_pt = nil; n->ba_lin_finish = nil; n->ba_damp_pt = nil;
    n->ba_damp_cam_rhs = nil; n->ba_pcg_init = nil; n->ba_schur_pt = nil;
    n->ba_schur_cam = nil; n->ba_pcg_alpha = nil; n->ba_pcg_update = nil;
    n->ba_pcg_beta = nil; n->ba_pcg_upd_p = nil; n->ba_backsub_pt = nil;
    n->ba_retract_cam = nil; n->ba_trial_cost = nil; n->ba_lm_decide = nil;
    n->ba_commit = nil; n->ba_finalize = nil; n->ba_w_vp_only = nil;
    n->pgo_init_state = nil; n->pgo_check_arr = nil; n->pgo_count_csr = nil;
    n->pgo_scatter_csr = nil; n->pgo_check_setup = nil; n->pgo_edge_lin = nil;
    n->pgo_node_assemble = nil; n->pgo_lin_finish = nil; n->pgo_damp_inv = nil;
    n->pgo_pcg_init = nil; n->pgo_spmv = nil; n->pgo_pcg_alpha = nil;
    n->pgo_pcg_update = nil; n->pgo_pcg_beta = nil; n->pgo_pcg_upd_p = nil;
    n->pgo_retract = nil; n->pgo_edge_cost = nil; n->pgo_lm_decide = nil;
    n->pgo_commit = nil; n->pgo_finalize = nil;
    n->ro_dummy = nil;
    n->lib = nil;
    n->dev = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msz, "missing SLAM Metal function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to build SLAM compute pipeline");
    }
    return pso;
}

static slam_gpu_cache *get_slam_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_slam_cache_lock);
    for (slam_gpu_cache *p = g_slam_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_slam_cache_lock);
            return p;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    id<MTLLibrary> lib =
        [dev newLibraryWithSource:slam_metal_source() options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile SLAM Metal library");
        pthread_mutex_unlock(&g_slam_cache_lock);
        return NULL;
    }
    slam_gpu_cache *n = (slam_gpu_cache *)calloc(1u, sizeof(slam_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating SLAM GPU cache");
        pthread_mutex_unlock(&g_slam_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) {
        memset(n->ro_dummy.contents, 0, 256u);
    }
    n->zero_u32 = make_pso(dev, lib, @"slam_zero_u32", msg, msz);
    n->scan_blocks = make_pso(dev, lib, @"slam_scan_blocks", msg, msz);
    n->scan_top = make_pso(dev, lib, @"slam_scan_top", msg, msz);
    n->scan_add = make_pso(dev, lib, @"slam_scan_add", msg, msz);
    n->imu_preint = make_pso(dev, lib, @"slam_imu_preint_f32", msg, msz);
    n->imu_summary = make_pso(dev, lib, @"slam_imu_summary_f32", msg, msz);
    n->reproj_jac = make_pso(dev, lib, @"slam_reproj_jac_f32", msg, msz);
    n->reproj_reduce = make_pso(dev, lib, @"slam_reproj_reduce_f32", msg, msz);
    n->ba_init_state = make_pso(dev, lib, @"slam_ba_init_state", msg, msz);
    n->ba_copy_check = make_pso(dev, lib, @"slam_ba_copy_check_f32", msg, msz);
    n->ba_count_csr = make_pso(dev, lib, @"slam_ba_count_csr", msg, msz);
    n->ba_scatter_csr = make_pso(dev, lib, @"slam_ba_scatter_csr", msg, msz);
    n->ba_check_setup = make_pso(dev, lib, @"slam_ba_check_setup", msg, msz);
    n->ba_lin_cam = make_pso(dev, lib, @"slam_ba_lin_cam", msg, msz);
    n->ba_lin_pt = make_pso(dev, lib, @"slam_ba_lin_pt", msg, msz);
    n->ba_lin_finish = make_pso(dev, lib, @"slam_ba_lin_finish", msg, msz);
    n->ba_damp_pt = make_pso(dev, lib, @"slam_ba_damp_pt", msg, msz);
    n->ba_damp_cam_rhs = make_pso(dev, lib, @"slam_ba_damp_cam_rhs", msg, msz);
    n->ba_pcg_init = make_pso(dev, lib, @"slam_ba_pcg_init", msg, msz);
    n->ba_schur_pt = make_pso(dev, lib, @"slam_ba_schur_pt", msg, msz);
    n->ba_schur_cam = make_pso(dev, lib, @"slam_ba_schur_cam", msg, msz);
    n->ba_pcg_alpha = make_pso(dev, lib, @"slam_ba_pcg_alpha", msg, msz);
    n->ba_pcg_update = make_pso(dev, lib, @"slam_ba_pcg_update", msg, msz);
    n->ba_pcg_beta = make_pso(dev, lib, @"slam_ba_pcg_beta", msg, msz);
    n->ba_pcg_upd_p = make_pso(dev, lib, @"slam_ba_pcg_upd_p", msg, msz);
    n->ba_backsub_pt = make_pso(dev, lib, @"slam_ba_backsub_pt", msg, msz);
    n->ba_retract_cam = make_pso(dev, lib, @"slam_ba_retract_cam", msg, msz);
    n->ba_trial_cost = make_pso(dev, lib, @"slam_ba_trial_cost", msg, msz);
    n->ba_lm_decide = make_pso(dev, lib, @"slam_ba_lm_decide", msg, msz);
    n->ba_commit = make_pso(dev, lib, @"slam_ba_commit_f32", msg, msz);
    n->ba_finalize = make_pso(dev, lib, @"slam_ba_finalize", msg, msz);
    n->ba_w_vp_only = make_pso(dev, lib, @"slam_ba_w_vp_only", msg, msz);
    n->pgo_init_state = make_pso(dev, lib, @"slam_pgo_init_state", msg, msz);
    n->pgo_check_arr = make_pso(dev, lib, @"slam_pgo_check_arr", msg, msz);
    n->pgo_count_csr = make_pso(dev, lib, @"slam_pgo_count_csr", msg, msz);
    n->pgo_scatter_csr = make_pso(dev, lib, @"slam_pgo_scatter_csr", msg, msz);
    n->pgo_check_setup = make_pso(dev, lib, @"slam_pgo_check_setup", msg, msz);
    n->pgo_edge_lin = make_pso(dev, lib, @"slam_pgo_edge_lin", msg, msz);
    n->pgo_node_assemble =
        make_pso(dev, lib, @"slam_pgo_node_assemble", msg, msz);
    n->pgo_lin_finish = make_pso(dev, lib, @"slam_pgo_lin_finish", msg, msz);
    n->pgo_damp_inv = make_pso(dev, lib, @"slam_pgo_damp_inv", msg, msz);
    n->pgo_pcg_init = make_pso(dev, lib, @"slam_pgo_pcg_init", msg, msz);
    n->pgo_spmv = make_pso(dev, lib, @"slam_pgo_spmv", msg, msz);
    n->pgo_pcg_alpha = make_pso(dev, lib, @"slam_pgo_pcg_alpha", msg, msz);
    n->pgo_pcg_update = make_pso(dev, lib, @"slam_pgo_pcg_update", msg, msz);
    n->pgo_pcg_beta = make_pso(dev, lib, @"slam_pgo_pcg_beta", msg, msz);
    n->pgo_pcg_upd_p = make_pso(dev, lib, @"slam_pgo_pcg_upd_p", msg, msz);
    n->pgo_retract = make_pso(dev, lib, @"slam_pgo_retract", msg, msz);
    n->pgo_edge_cost = make_pso(dev, lib, @"slam_pgo_edge_cost", msg, msz);
    n->pgo_lm_decide = make_pso(dev, lib, @"slam_pgo_lm_decide", msg, msz);
    n->pgo_commit = make_pso(dev, lib, @"slam_pgo_commit", msg, msz);
    n->pgo_finalize = make_pso(dev, lib, @"slam_pgo_finalize", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->zero_u32 != nil && n->scan_blocks != nil &&
         n->scan_top != nil && n->scan_add != nil && n->imu_preint != nil &&
         n->imu_summary != nil && n->reproj_jac != nil &&
         n->reproj_reduce != nil && n->ba_init_state != nil &&
         n->ba_copy_check != nil && n->ba_count_csr != nil &&
         n->ba_scatter_csr != nil && n->ba_check_setup != nil &&
         n->ba_lin_cam != nil && n->ba_lin_pt != nil &&
         n->ba_lin_finish != nil && n->ba_damp_pt != nil &&
         n->ba_damp_cam_rhs != nil && n->ba_pcg_init != nil &&
         n->ba_schur_pt != nil && n->ba_schur_cam != nil &&
         n->ba_pcg_alpha != nil && n->ba_pcg_update != nil &&
         n->ba_pcg_beta != nil && n->ba_pcg_upd_p != nil &&
         n->ba_backsub_pt != nil && n->ba_retract_cam != nil &&
         n->ba_trial_cost != nil && n->ba_lm_decide != nil &&
         n->ba_commit != nil && n->ba_finalize != nil &&
         n->ba_w_vp_only != nil && n->pgo_init_state != nil &&
         n->pgo_check_arr != nil && n->pgo_count_csr != nil &&
         n->pgo_scatter_csr != nil && n->pgo_check_setup != nil &&
         n->pgo_edge_lin != nil && n->pgo_node_assemble != nil &&
         n->pgo_lin_finish != nil && n->pgo_damp_inv != nil &&
         n->pgo_pcg_init != nil && n->pgo_spmv != nil &&
         n->pgo_pcg_alpha != nil && n->pgo_pcg_update != nil &&
         n->pgo_pcg_beta != nil && n->pgo_pcg_upd_p != nil &&
         n->pgo_retract != nil && n->pgo_edge_cost != nil &&
         n->pgo_lm_decide != nil && n->pgo_commit != nil &&
         n->pgo_finalize != nil);
    if (!ok) {
        clear_slam_cache(n);
        free(n);
        pthread_mutex_unlock(&g_slam_cache_lock);
        return NULL;
    }
    n->next = g_slam_cache_head;
    g_slam_cache_head = n;
    pthread_mutex_unlock(&g_slam_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    SLAM_SC_PRIV_0 = 0,  // obs_jac_cam / h_ii_e / part_cost
    SLAM_SC_PRIV_1 = 1,  // obs_jac_pt / h_jj_e / part_sq
    SLAM_SC_PRIV_2 = 2,  // pt_res / h_ij_e
    SLAM_SC_PRIV_3 = 3,  // cam_off / node_off
    SLAM_SC_PRIV_4 = 4,  // cam_cur / node_cur / scan_blk
    SLAM_SC_PRIV_5 = 5,  // cam_obs_pt / adj_e
    SLAM_SC_PRIV_6 = 6,  // cam_obs_uv / adj_n
    SLAM_SC_PRIV_7 = 7,  // cam_to_ptpos / g_i_e
    SLAM_SC_PRIV_8 = 8,  // pt_off / g_j_e
    SLAM_SC_PRIV_9 = 9,  // pt_cur / h_diag
    SLAM_SC_PRIV_10 = 10,// pt_obs_cam / h_damp
    SLAM_SC_PRIV_11 = 11,// u_blk / m_inv
    SLAM_SC_PRIV_12 = 12,// ud_blk / grad
    SLAM_SC_PRIV_13 = 13,// m_inv / dx
    SLAM_SC_PRIV_14 = 14,// g_c / r_v
    SLAM_SC_PRIV_15 = 15,// v_blk / z_v
    SLAM_SC_PRIV_16 = 16,// v_inv / p_v
    SLAM_SC_PRIV_17 = 17,// g_p / q_v
    SLAM_SC_PRIV_18 = 18,// q_p / v_p / poses_tr
    SLAM_SC_PRIV_19 = 19,// dc / r_v / z_v / p_v / q_v (packed or separate)
    SLAM_SC_PRIV_20 = 20,// poses_tr (BA)
    SLAM_SC_PRIV_21 = 21,// pts_tr (BA)
    SLAM_SC_PRIV_22 = 22,// red_a (float2 partials: max(n_cams, n_red_obs, pose_groups, edge_groups))
    SLAM_SC_PRIV_23 = 23,// red_b (float2 partials: max(n_cams, pt_groups, pose_groups))
    SLAM_SC_PRIV_24 = 24,// red_c (float2 partials: max(n_cams, pt_groups))
    SLAM_SC_PRIV_25 = 25,// scan_blk_b / scan_tot
    SLAM_SC_PRIV_COUNT = 26
};

enum {
    SLAM_SC_SH_STATE = 0, // BaState / PgoState / err_buf + summary readback
    SLAM_SC_SH_HET0 = 1,  // Hetero shared staging (p_v / q_gpu / u_gpu / gc_gpu)
    SLAM_SC_SH_HET1 = 2,  // Hetero shared staging (v_blk / g_p / v_inv / q_p)
    SLAM_SC_SH_HET2 = 3,  // Hetero shared staging (obs_cam_g / obs_pt_g / obs_uv_g)
    SLAM_SC_SH_HET3 = 4,  // Hetero shared staging (poses_sh / pts_sh)
    SLAM_SC_SH_COUNT = 5
};

@interface BmSlamScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SLAM_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SLAM_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmSlamScratch
- (void)dealloc
{
    for (int i = 0; i < SLAM_SC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    for (int i = 0; i < SLAM_SC_SH_COUNT; i++) {
        _sh[i] = nil;
    }
}
@end

static int ensure_priv(BmSlamScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmSlamScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmSlamScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSlamScratch *> *_slots;
}
- (BmSlamScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmSlamScratch *)sc;
@end

@implementation BmSlamScratchPool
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
- (BmSlamScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmSlamScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmSlamScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmSlamScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmSlamScratch *)sc
{
    if (sc == nil) {
        return;
    }
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine Handle, Sync, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    SLAM_OP_IMU = 0,
    SLAM_OP_REPROJ = 1,
    SLAM_OP_BA = 2,
    SLAM_OP_COUNT = 3
};

typedef struct slam_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t recal_done;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} slam_hetero_state;

typedef struct slam_ba_het_host {
    uint32_t cap_cams;
    uint32_t cap_pts;
    uint32_t cap_obs;
    uint32_t *c_pt_off;
    uint32_t *c_pt_cur;
    uint32_t *c_obs_cam;
    float *c_obs_uv;
    float *c_obs_jac;
    float *c_v_blk;
    float *c_v_inv;
    float *c_g_p;
    float *u_cpu;
    float *gc_cpu;
    float *u_tot;
    float *ud_tot;
    float *m_inv;
    float *gc_tot;
    float *b_s;
    float *r_v;
    float *z_v;
    float *q_cpu;
} slam_ba_het_host;

static void ba_het_host_free(slam_ba_het_host *h)
{
    free(h->c_pt_off); free(h->c_pt_cur); free(h->c_obs_cam);
    free(h->c_obs_uv); free(h->c_obs_jac); free(h->c_v_blk);
    free(h->c_v_inv); free(h->c_g_p); free(h->u_cpu); free(h->gc_cpu);
    free(h->u_tot); free(h->ud_tot); free(h->m_inv); free(h->gc_tot);
    free(h->b_s); free(h->r_v); free(h->z_v); free(h->q_cpu);
    memset(h, 0, sizeof *h);
}

static int ba_het_host_ensure(slam_ba_het_host *h, uint32_t nc, uint32_t c_pts,
                              uint32_t max_c_obs)
{
    if (nc > h->cap_cams) {
        uint32_t nnc = nc < 64u ? 64u : nc;
        float *p0 = (float *)realloc(h->u_cpu, (size_t)nnc * 21u * 4u);
        float *p1 = (float *)realloc(h->gc_cpu, (size_t)nnc * 6u * 4u);
        float *p2 = (float *)realloc(h->u_tot, (size_t)nnc * 21u * 4u);
        float *p3 = (float *)realloc(h->ud_tot, (size_t)nnc * 21u * 4u);
        float *p4 = (float *)realloc(h->m_inv, (size_t)nnc * 21u * 4u);
        float *p5 = (float *)realloc(h->gc_tot, (size_t)nnc * 6u * 4u);
        float *p6 = (float *)realloc(h->b_s, (size_t)nnc * 6u * 4u);
        float *p7 = (float *)realloc(h->r_v, (size_t)nnc * 6u * 4u);
        float *p8 = (float *)realloc(h->z_v, (size_t)nnc * 6u * 4u);
        float *p9 = (float *)realloc(h->q_cpu, (size_t)nnc * 6u * 4u);
        if (p0) h->u_cpu = p0; if (p1) h->gc_cpu = p1; if (p2) h->u_tot = p2;
        if (p3) h->ud_tot = p3; if (p4) h->m_inv = p4; if (p5) h->gc_tot = p5;
        if (p6) h->b_s = p6; if (p7) h->r_v = p7; if (p8) h->z_v = p8;
        if (p9) h->q_cpu = p9;
        if (!p0 || !p1 || !p2 || !p3 || !p4 || !p5 || !p6 || !p7 || !p8 || !p9)
            return 0;
        h->cap_cams = nnc;
    }
    if (c_pts > h->cap_pts) {
        uint32_t nnp = c_pts < 256u ? 256u : c_pts;
        uint32_t *q0 = (uint32_t *)realloc(h->c_pt_off, ((size_t)nnp + 1u) * 4u);
        uint32_t *q1 = (uint32_t *)realloc(h->c_pt_cur, (size_t)nnp * 4u);
        float *q2 = (float *)realloc(h->c_v_blk, (size_t)nnp * 6u * 4u);
        float *q3 = (float *)realloc(h->c_v_inv, (size_t)nnp * 6u * 4u);
        float *q4 = (float *)realloc(h->c_g_p, (size_t)nnp * 3u * 4u);
        if (q0) h->c_pt_off = q0; if (q1) h->c_pt_cur = q1;
        if (q2) h->c_v_blk = q2; if (q3) h->c_v_inv = q3; if (q4) h->c_g_p = q4;
        if (!q0 || !q1 || !q2 || !q3 || !q4) return 0;
        h->cap_pts = nnp;
    }
    if (max_c_obs > h->cap_obs) {
        uint32_t nno = max_c_obs < 1024u ? 1024u : max_c_obs;
        uint32_t *r0 = (uint32_t *)realloc(h->c_obs_cam, (size_t)nno * 4u);
        float *r1 = (float *)realloc(h->c_obs_uv, (size_t)nno * 2u * 4u);
        float *r2 = (float *)realloc(h->c_obs_jac, (size_t)nno * 8u * 4u);
        if (r0) h->c_obs_cam = r0; if (r1) h->c_obs_uv = r1;
        if (r2) h->c_obs_jac = r2;
        if (!r0 || !r1 || !r2) return 0;
        h->cap_obs = nno;
    }
    return 1;
}

struct bm_gpu_slam {
    bm_slam_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    slam_gpu_cache *cache;
    BmSlamScratch *sync_scratch;
    BmSlamScratchPool *encode_pool;
    float user_split_frac;
    slam_hetero_state hetero[SLAM_OP_COUNT];
    slam_ba_het_host ba_het;
    pthread_mutex_t lock;
};

static pthread_mutex_t g_slam_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static slam_gpu_cache *lazy_cache_build(bm_gpu_slam *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    slam_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_slam_build_lock);
    if (c->cache == NULL) {
        slam_gpu_cache *built = get_slam_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    slam_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_slam_build_lock);
    return out;
}

static slam_gpu_cache *lazy_cache_get(const bm_gpu_slam *ctx_in)
{
    return lazy_cache_build((bm_gpu_slam *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_slam *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + SLAM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_slam *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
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

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * SLAM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = SLAM_HETERO_RATE_WEIGHT * cur +
                (1.0 - SLAM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > SLAM_HETERO_OH_CAP_NS) {
        ns = SLAM_HETERO_OH_CAP_NS;
    }
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_slam *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    slam_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < SLAM_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_slam *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    slam_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->recal_done = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        double min_f = (op == SLAM_OP_BA) ? 0.62 : SLAM_HETERO_MIN_FRAC;
        if (f <= 0.0 && op != SLAM_OP_BA) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < min_f) f = min_f;
        if (f > SLAM_HETERO_MAX_FRAC) f = SLAM_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > SLAM_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_slam *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    slam_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) {
        return;
    }
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            const uint64_t gpu_exec_ns = ge - gs;
            update_rate(&tr->gpu_rate, gpu_work, gpu_exec_ns);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < SLAM_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u && tr->early_streak >= 2u) {
                tr->recal = 1u;
                tr->recal_done = 1u;
                tr->early_streak = 0u;
                double nf = tr->gpu_frac + 0.08;
                if (nf > SLAM_HETERO_MAX_FRAC) nf = SLAM_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
            } else {
                double nf = tr->gpu_frac + 0.05;
                if (nf > SLAM_HETERO_MAX_FRAC) nf = SLAM_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double min_f = (op == SLAM_OP_BA) ? 0.62 : SLAM_HETERO_MIN_FRAC;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (op != SLAM_OP_BA && tr->gpu_frac <= min_f + 1e-6 &&
            tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.15 * (diff / scale);
            if (step < -0.06) step = -0.06;
            double nf = tr->gpu_frac + step;
            if (nf < min_f) nf = min_f;
            tr->gpu_frac = nf;
        }
    }
}

static uint32_t plan_hetero_split(uint32_t total, uint64_t step, double frac)
{
    if (frac <= 0.0 || frac >= 1.0 || step == 0ull ||
        (uint64_t)total < 2ull * step) {
        return 0u;
    }
    const uint64_t max_gpu = (((uint64_t)total - step) / step) * step;
    if (max_gpu < step) {
        return 0u;
    }
    uint64_t raw = (uint64_t)(frac * (double)total + 0.5);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

bm_status bm_gpu_slam_create(void *device, void *queue, bm_slam_mode mode,
                             bm_gpu_slam **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_slam_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "queue.device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) {
            dev = q.device;
        }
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
        BmSlamScratch *sync_sc = [[BmSlamScratch alloc] init];
        BmSlamScratchPool *pool = [[BmSlamScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal synchronization resources");
            return BM_ERR_METAL;
        }
        bm_gpu_slam *eng = (bm_gpu_slam *)calloc(1u, sizeof(bm_gpu_slam));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory allocating handle");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_SLAM_CPU && mode != BM_SLAM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_slam_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_slam_free(bm_gpu_slam *ctx)
{
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ba_het_host_free(&ctx->ba_het);
        ctx->encode_pool = nil;
        ctx->sync_scratch = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
    }
    free(ctx);
}

bm_status bm_gpu_slam_set_split(bm_gpu_slam *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Core Metal Encoding Helpers & Composable Single-CB _encode APIs
// ---------------------------------------------------------------------------

static inline size_t align256(size_t x)
{
    return (x + 255u) & ~(size_t)255u;
}

static size_t ba_cam_vec_layout(uint32_t n_cams, size_t off[5])
{
    const size_t blk = align256((size_t)n_cams * 6u * sizeof(float));
    for (int i = 0; i < 5; i++) {
        off[i] = (size_t)i * blk;
    }
    return 5u * blk;
}

static void encode_zero_u32(id<MTLComputeCommandEncoder> enc,
                            slam_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                            uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    NSUInteger tg = 256u;
    if (tg > c->zero_u32.maxTotalThreadsPerThreadgroup) {
        tg = c->zero_u32.maxTotalThreadsPerThreadgroup;
    }
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_prefix_scan(id<MTLComputeCommandEncoder> enc,
                               slam_gpu_cache *c, id<MTLBuffer> deg_b,
                               id<MTLBuffer> off_b, id<MTLBuffer> cur_b,
                               id<MTLBuffer> blk_b, id<MTLBuffer> tot_b,
                               uint32_t n)
{
    const uint32_t nb = (n + 255u) / 256u;
    [enc setComputePipelineState:c->scan_blocks];
    [enc setBuffer:deg_b offset:0u atIndex:0];
    [enc setBuffer:off_b offset:0u atIndex:1];
    [enc setBuffer:blk_b offset:0u atIndex:2];
    [enc setBytes:&n length:sizeof n atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->scan_top];
    [enc setBuffer:blk_b offset:0u atIndex:0];
    [enc setBuffer:tot_b offset:0u atIndex:1];
    [enc setBytes:&nb length:sizeof nb atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->scan_add];
    [enc setBuffer:off_b offset:0u atIndex:0];
    [enc setBuffer:cur_b offset:0u atIndex:1];
    [enc setBuffer:blk_b offset:0u atIndex:2];
    [enc setBuffer:tot_b offset:0u atIndex:3];
    [enc setBytes:&n length:sizeof n atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static bm_status check_imu_psos(slam_gpu_cache *c)
{
    bm_status st = check_pso_tg(c->zero_u32, 1u);
    if (st == BM_OK) st = check_pso_tg(c->imu_preint, 32u);
    if (st == BM_OK) st = check_pso_tg(c->imu_summary, 1u);
    return st;
}

static bm_status check_reproj_psos(slam_gpu_cache *c)
{
    bm_status st = check_pso_tg(c->zero_u32, 1u);
    if (st == BM_OK) st = check_pso_tg(c->reproj_jac, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->reproj_reduce, SLAM_RED_TG);
    return st;
}

static bm_status check_ba_psos(slam_gpu_cache *c)
{
    bm_status st = check_pso_tg(c->zero_u32, 1u);
    if (st == BM_OK) st = check_pso_tg(c->scan_blocks, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_top, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_add, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ba_init_state, 1u);
    if (st == BM_OK) st = check_pso_tg(c->ba_copy_check, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ba_count_csr, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ba_scatter_csr, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ba_check_setup, 1u);
    if (st == BM_OK) st = check_pso_tg(c->ba_lin_cam, SLAM_BA_CAM_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_lin_pt, SLAM_BA_PT_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_lin_finish, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_damp_pt, SLAM_BA_PT_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_damp_cam_rhs, SLAM_BA_CAM_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_pcg_init, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_schur_pt, SLAM_BA_PT_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_schur_cam, SLAM_BA_CAM_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_pcg_alpha, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_pcg_update, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_pcg_beta, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_pcg_upd_p, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_backsub_pt, SLAM_BA_PT_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_retract_cam, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ba_trial_cost, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_lm_decide, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->ba_commit, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ba_finalize, 1u);
    if (st == BM_OK) st = check_pso_tg(c->ba_w_vp_only, SLAM_BA_CAM_TG);
    return st;
}

static bm_status check_pgo_psos(slam_gpu_cache *c)
{
    bm_status st = check_pso_tg(c->zero_u32, 1u);
    if (st == BM_OK) st = check_pso_tg(c->scan_blocks, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_top, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_add, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ba_copy_check, 256u);
    if (st == BM_OK) st = check_pso_tg(c->pgo_init_state, 1u);
    if (st == BM_OK) st = check_pso_tg(c->pgo_check_arr, 256u);
    if (st == BM_OK) st = check_pso_tg(c->pgo_count_csr, 256u);
    if (st == BM_OK) st = check_pso_tg(c->pgo_scatter_csr, 256u);
    if (st == BM_OK) st = check_pso_tg(c->pgo_check_setup, 1u);
    if (st == BM_OK) st = check_pso_tg(c->pgo_edge_lin, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_node_assemble, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_lin_finish, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_damp_inv, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_pcg_init, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_spmv, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_pcg_alpha, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_pcg_update, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_pcg_beta, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_pcg_upd_p, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_retract, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_edge_cost, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_lm_decide, SLAM_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_commit, SLAM_PGO_TG);
    if (st == BM_OK) st = check_pso_tg(c->pgo_finalize, 1u);
    return st;
}

static void encode_imu_core(
    id<MTLComputeCommandEncoder> enc, slam_gpu_cache *c, BmSlamScratch *sc,
    const bm_slam_imu_desc *desc, uint32_t b_start, uint32_t b_end,
    id<MTLBuffer> gyro_b, size_t gyro_off, id<MTLBuffer> accel_b,
    size_t accel_off, id<MTLBuffer> dt_b, size_t dt_off, id<MTLBuffer> bg_b,
    size_t bg_off, id<MTLBuffer> ba_b, size_t ba_off, id<MTLBuffer> dr_b,
    size_t dr_off, id<MTLBuffer> dv_b, size_t dv_off, id<MTLBuffer> dp_b,
    size_t dp_off, id<MTLBuffer> cov_b, size_t cov_off, id<MTLBuffer> jac_b,
    size_t jac_off, id<MTLBuffer> sum_b, size_t sum_off, int write_summary)
{
    encode_zero_u32(enc, c, sc->_sh[SLAM_SC_SH_STATE], 0u, 4u);
    const uint32_t cnt = b_end - b_start;
    const uint32_t ng = (cnt + 31u) / 32u;
    uint32_t fl = 0u;
    if (dt_b != nil) fl |= 1u;
    if (bg_b != nil) fl |= 2u;
    if (ba_b != nil) fl |= 4u;
    if (cov_b != nil) fl |= 8u;
    if (jac_b != nil) fl |= 16u;
    gpu_imu_p p = {b_start, b_end, desc->n_samples, fl,
                   desc->dt, desc->sigma_g, desc->sigma_a, 0u};
    [enc setComputePipelineState:c->imu_preint];
    [enc setBuffer:gyro_b offset:gyro_off atIndex:0];
    [enc setBuffer:accel_b offset:accel_off atIndex:1];
    [enc setBuffer:(dt_b != nil ? dt_b : c->ro_dummy)
            offset:(dt_b != nil ? dt_off : 0u) atIndex:2];
    [enc setBuffer:(bg_b != nil ? bg_b : c->ro_dummy)
            offset:(bg_b != nil ? bg_off : 0u) atIndex:3];
    [enc setBuffer:(ba_b != nil ? ba_b : c->ro_dummy)
            offset:(ba_b != nil ? ba_off : 0u) atIndex:4];
    [enc setBuffer:dr_b offset:dr_off atIndex:5];
    [enc setBuffer:dv_b offset:dv_off atIndex:6];
    [enc setBuffer:dp_b offset:dp_off atIndex:7];
    [enc setBuffer:(cov_b != nil ? cov_b : sc->_priv[SLAM_SC_PRIV_0])
            offset:(cov_b != nil ? cov_off : 0u) atIndex:8];
    [enc setBuffer:(jac_b != nil ? jac_b : sc->_priv[SLAM_SC_PRIV_0])
            offset:(jac_b != nil ? jac_off : 0u) atIndex:9];
    [enc setBuffer:sc->_sh[SLAM_SC_SH_STATE] offset:0u atIndex:10];
    [enc setBytes:&p length:sizeof p atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (write_summary) {
        const float dt_tot =
            dt_b == nil ? (desc->dt * (float)desc->n_samples) : 0.0f;
        [enc setComputePipelineState:c->imu_summary];
        [enc setBuffer:sc->_sh[SLAM_SC_SH_STATE] offset:0u atIndex:0];
        [enc setBuffer:sum_b offset:sum_off atIndex:1];
        [enc setBytes:&cnt length:sizeof cnt atIndex:2];
        [enc setBytes:&dt_tot length:sizeof dt_tot atIndex:3];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

static void encode_reproj_core(
    id<MTLComputeCommandEncoder> enc, slam_gpu_cache *c, BmSlamScratch *sc,
    const bm_slam_reproj_desc *desc, uint32_t o_start, uint32_t o_end,
    id<MTLBuffer> poses_b, size_t poses_off, id<MTLBuffer> pts_b,
    size_t pts_off, id<MTLBuffer> oc_b, size_t oc_off, id<MTLBuffer> op_b,
    size_t op_off, id<MTLBuffer> uv_b, size_t uv_off, id<MTLBuffer> res_b,
    size_t res_off, id<MTLBuffer> jc_b, size_t jc_off, id<MTLBuffer> jp_b,
    size_t jp_off, id<MTLBuffer> w_b, size_t w_off, id<MTLBuffer> sum_b,
    size_t sum_off, int want_sum)
{
    encode_zero_u32(enc, c, sc->_sh[SLAM_SC_SH_STATE], 0u, 4u);
    const uint32_t cnt = o_end - o_start;
    const uint32_t ng = red_groups_for(cnt);
    const float md = desc->min_depth > 0.0f ? desc->min_depth : 1e-4f;
    uint32_t fl = 0u;
    if (jc_b != nil) fl |= 1u;
    if (jp_b != nil) fl |= 2u;
    if (w_b != nil) fl |= 4u;
    if (want_sum) fl |= 8u;
    gpu_reproj_p p = {o_start, o_end, desc->n_cams, desc->n_pts, fl,
                      (uint32_t)desc->loss, ng, 0u,
                      desc->intr.fx, desc->intr.fy, desc->intr.cx, desc->intr.cy,
                      desc->intr.k1, desc->intr.k2, desc->intr.p1, desc->intr.p2,
                      desc->huber_delta, md, 0.0f, 0.0f};
    [enc setComputePipelineState:c->reproj_jac];
    [enc setBuffer:poses_b offset:poses_off atIndex:0];
    [enc setBuffer:pts_b offset:pts_off atIndex:1];
    [enc setBuffer:oc_b offset:oc_off atIndex:2];
    [enc setBuffer:op_b offset:op_off atIndex:3];
    [enc setBuffer:uv_b offset:uv_off atIndex:4];
    [enc setBuffer:res_b offset:res_off atIndex:5];
    [enc setBuffer:(jc_b != nil ? jc_b : sc->_priv[SLAM_SC_PRIV_0])
            offset:(jc_b != nil ? jc_off : 0u) atIndex:6];
    [enc setBuffer:(jp_b != nil ? jp_b : sc->_priv[SLAM_SC_PRIV_0])
            offset:(jp_b != nil ? jp_off : 0u) atIndex:7];
    [enc setBuffer:(w_b != nil ? w_b : sc->_priv[SLAM_SC_PRIV_0])
            offset:(w_b != nil ? w_off : 0u) atIndex:8];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:9];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:10];
    [enc setBuffer:sc->_sh[SLAM_SC_SH_STATE] offset:0u atIndex:11];
    [enc setBytes:&p length:sizeof p atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

    if (want_sum) {
        [enc setComputePipelineState:c->reproj_reduce];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:1];
        [enc setBuffer:sc->_sh[SLAM_SC_SH_STATE] offset:0u atIndex:2];
        [enc setBuffer:sum_b offset:sum_off atIndex:3];
        [enc setBytes:&ng length:sizeof ng atIndex:4];
        [enc setBytes:&cnt length:sizeof cnt atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];
    }
}

static int alloc_ba_scratch(BmSlamScratch *sc, id<MTLDevice> dev, uint32_t nc,
                            uint32_t np, uint32_t no)
{
    const uint32_t n_red_obs = red_groups_for(no);
    const uint32_t pt_groups = (np + 15u) / 16u;
    const uint32_t nb_max =
        ((nc > np ? nc : np) + 255u) / 256u;
    size_t max_red = nc;
    if (n_red_obs > max_red) max_red = n_red_obs;
    if (pt_groups > max_red) max_red = pt_groups;
    size_t vec_off[5];
    const size_t vec_bytes = ba_cam_vec_layout(nc, vec_off);
    return ensure_sh(sc, dev, SLAM_SC_SH_STATE, sizeof(gpu_ba_state) + 64u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_0, (size_t)no * 32u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_1, (size_t)no * 32u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_2, (size_t)no * 8u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_3, ((size_t)nc + 1u) * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_4, ((size_t)nc + 1u) * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_5, (size_t)no * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_6, (size_t)no * 8u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_7, (size_t)no * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_8, ((size_t)np + 1u) * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_9, ((size_t)np + 1u) * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_10, (size_t)no * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_11, (size_t)nc * 21u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_12, (size_t)nc * 21u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_13, (size_t)nc * 21u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_14, (size_t)nc * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_15, (size_t)np * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_16, (size_t)np * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_17, (size_t)np * 3u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_18, (size_t)np * 3u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_19, vec_bytes) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_20, (size_t)nc * 12u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_21, (size_t)np * 3u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_22, max_red * 8u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_23, max_red * 8u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_24, max_red * 8u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_25,
                       ((size_t)nb_max + 16u) * 4u);
}

static void encode_ba_core(
    id<MTLComputeCommandEncoder> enc, slam_gpu_cache *c, BmSlamScratch *sc,
    const bm_slam_ba_desc *desc, uint32_t extra_flags, id<MTLBuffer> pin_b,
    size_t pin_off, id<MTLBuffer> xin_b, size_t xin_off, id<MTLBuffer> oc_b,
    size_t oc_off, id<MTLBuffer> op_b, size_t op_off, id<MTLBuffer> uv_b,
    size_t uv_off, id<MTLBuffer> pout_b, size_t pout_off, id<MTLBuffer> xout_b,
    size_t xout_off, id<MTLBuffer> sum_b, size_t sum_off, int write_summary)
{
    const uint32_t nc = desc->n_cams, np = desc->n_pts, no = desc->n_obs;
    const uint32_t max_lm = desc->max_lm_iters > 0u ? desc->max_lm_iters : 10u;
    const uint32_t max_pcg =
        desc->max_pcg_iters > 0u ? desc->max_pcg_iters : 32u;
    const float md = desc->min_depth > 0.0f ? desc->min_depth : 1e-4f;
    const float linit = desc->lambda_init > 0.0f ? desc->lambda_init : 1e-3f;
    const float lmin = desc->lambda_min > 0.0f ? desc->lambda_min : 1e-7f;
    const float lmax = desc->lambda_max > 0.0f ? desc->lambda_max : 1e7f;
    const float pcg_rt = desc->pcg_rtol > 0.0f ? desc->pcg_rtol : 1e-3f;
    const float cost_rt = desc->cost_rtol > 0.0f ? desc->cost_rtol : 1e-6f;
    const float gtol = desc->grad_tol > 0.0f ? desc->grad_tol : 1e-6f;
    const uint32_t fixed_it =
        (((desc->flags | extra_flags) & BM_SLAM_BA_FIXED_ITERS) != 0u) ? 1u : 0u;
    const uint32_t n_red_obs = red_groups_for(no);
    const uint32_t pt_groups = (np + 15u) / 16u;

    gpu_ba_p bp = {nc, np, no, desc->n_fixed_cams, (uint32_t)desc->loss,
                   fixed_it, n_red_obs, np, nc, pt_groups, nc, 0u,
                   desc->intr.fx, desc->intr.fy, desc->intr.cx, desc->intr.cy,
                   desc->intr.k1, desc->intr.k2, desc->intr.p1, desc->intr.p2,
                   desc->huber_delta, md, linit, lmin, lmax,
                   pcg_rt * pcg_rt, cost_rt, gtol};

    id<MTLBuffer> st_b = sc->_sh[SLAM_SC_SH_STATE];
    const size_t err_off = offsetof(gpu_ba_state, err_flags);
    const size_t terr_off = offsetof(gpu_ba_state, trial_err);
    size_t voff[5];
    ba_cam_vec_layout(nc, voff);
    id<MTLBuffer> vbuf = sc->_priv[SLAM_SC_PRIV_19]; // dc, r, z, p, q

    // 1. Initialize state, copy & validate poses_in/points_in, build CSRs.
    [enc setComputePipelineState:c->ba_init_state];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&bp length:sizeof bp atIndex:1];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    const uint32_t nc12 = nc * 12u;
    [enc setComputePipelineState:c->ba_copy_check];
    [enc setBuffer:pin_b offset:pin_off atIndex:0];
    [enc setBuffer:pout_b offset:pout_off atIndex:1];
    [enc setBuffer:st_b offset:err_off atIndex:2];
    [enc setBytes:&nc12 length:sizeof nc12 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(nc12, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(
            nc12 < 256u ? nc12 : 256u, 1u, 1u)];

    const uint32_t np3 = np * 3u;
    [enc setComputePipelineState:c->ba_copy_check];
    [enc setBuffer:xin_b offset:xin_off atIndex:0];
    [enc setBuffer:xout_b offset:xout_off atIndex:1];
    [enc setBuffer:st_b offset:err_off atIndex:2];
    [enc setBytes:&np3 length:sizeof np3 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(np3, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(np3 < 256u ? np3 : 256u, 1u, 1u)];

    encode_zero_u32(enc, c, sc->_priv[SLAM_SC_PRIV_4], 0u, nc); // cam_deg
    encode_zero_u32(enc, c, sc->_priv[SLAM_SC_PRIV_9], 0u, np); // pt_deg

    [enc setComputePipelineState:c->ba_count_csr];
    [enc setBuffer:oc_b offset:oc_off atIndex:0];
    [enc setBuffer:op_b offset:op_off atIndex:1];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_4] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_9] offset:0u atIndex:3];
    [enc setBuffer:st_b offset:err_off atIndex:4];
    [enc setBytes:&bp length:sizeof bp atIndex:5];
    [enc dispatchThreads:MTLSizeMake(no, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(no < 256u ? no : 256u, 1u, 1u)];

    // Prefix scan cam_deg -> cam_off (PRIV_3) & cam_cur (PRIV_4)
    encode_prefix_scan(enc, c, sc->_priv[SLAM_SC_PRIV_4],
                       sc->_priv[SLAM_SC_PRIV_3], sc->_priv[SLAM_SC_PRIV_4],
                       sc->_priv[SLAM_SC_PRIV_25],
                       sc->_priv[SLAM_SC_PRIV_22], nc);
    // Prefix scan pt_deg -> pt_off (PRIV_8) & pt_cur (PRIV_9)
    encode_prefix_scan(enc, c, sc->_priv[SLAM_SC_PRIV_9],
                       sc->_priv[SLAM_SC_PRIV_8], sc->_priv[SLAM_SC_PRIV_9],
                       sc->_priv[SLAM_SC_PRIV_25],
                       sc->_priv[SLAM_SC_PRIV_22], np);

    [enc setComputePipelineState:c->ba_scatter_csr];
    [enc setBuffer:oc_b offset:oc_off atIndex:0];
    [enc setBuffer:op_b offset:op_off atIndex:1];
    [enc setBuffer:uv_b offset:uv_off atIndex:2];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_4] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_9] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_6] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_7] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:8];
    [enc setBuffer:st_b offset:0u atIndex:9];
    [enc setBytes:&bp length:sizeof bp atIndex:10];
    [enc dispatchThreads:MTLSizeMake(no, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(no < 256u ? no : 256u, 1u, 1u)];

    [enc setComputePipelineState:c->ba_check_setup];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&bp length:sizeof bp atIndex:1];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    // 2. Indirect-dispatched LM outer iterations inside ONE command buffer.
    for (uint32_t it = 0u; it < max_lm; it++) {
        bp.iter_idx = it;
        // Linearize (skipped via 0-TG indirect dispatch on rejected LM step!)
        [enc setComputePipelineState:c->ba_lin_cam];
        [enc setBuffer:pout_b offset:pout_off atIndex:0];
        [enc setBuffer:xout_b offset:xout_off atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_3] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_6] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_7] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_2] offset:0u atIndex:8];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_11] offset:0u atIndex:9];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_14] offset:0u atIndex:10];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:11];
        [enc setBuffer:st_b offset:err_off atIndex:12];
        [enc setBytes:&bp length:sizeof bp atIndex:13];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_lin_cam)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_BA_CAM_TG, 1u, 1u)];

        [enc setComputePipelineState:c->ba_lin_pt];
        [enc setBuffer:pout_b offset:pout_off atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_8] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_2] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_17] offset:0u atIndex:6];
        [enc setBytes:&bp length:sizeof bp atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_lin_pt)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_BA_PT_TG, 1u, 1u)];

        [enc setComputePipelineState:c->ba_lin_finish];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_14] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_17] offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&bp length:sizeof bp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_lin_1)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

        // Damping + reduced RHS b_s = g_c - W V_d^{-1} g_p
        [enc setComputePipelineState:c->ba_damp_pt];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_17] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&bp length:sizeof bp atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_damp_pt)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_BA_PT_TG, 1u, 1u)];

        [enc setComputePipelineState:c->ba_damp_cam_rhs];
        [enc setBuffer:pout_b offset:pout_off atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_3] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_11] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_14] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_12] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_13] offset:0u atIndex:8];
        [enc setBuffer:vbuf offset:voff[0] atIndex:9];
        [enc setBuffer:vbuf offset:voff[1] atIndex:10];
        [enc setBuffer:vbuf offset:voff[2] atIndex:11];
        [enc setBuffer:vbuf offset:voff[3] atIndex:12];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:13];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:14];
        [enc setBuffer:st_b offset:0u atIndex:15];
        [enc setBytes:&bp length:sizeof bp atIndex:16];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_damp_cam)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_BA_CAM_TG, 1u, 1u)];

        [enc setComputePipelineState:c->ba_pcg_init];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&bp length:sizeof bp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_damp_1)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

        // Matrix-Free Block-Jacobi PCG inner loop (indirect-dispatched!)
        for (uint32_t pit = 0u; pit < max_pcg; pit++) {
            [enc setComputePipelineState:c->ba_schur_pt];
            [enc setBuffer:pout_b offset:pout_off atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_8] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:4];
            [enc setBuffer:vbuf offset:voff[3] atIndex:5];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:6];
            [enc setBytes:&bp length:sizeof bp atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_ba_state, ind_pcg_pt)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_BA_PT_TG, 1u, 1u)];

            [enc setComputePipelineState:c->ba_schur_cam];
            [enc setBuffer:pout_b offset:pout_off atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_3] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_12] offset:0u atIndex:4];
            [enc setBuffer:vbuf offset:voff[3] atIndex:5];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:6];
            [enc setBuffer:vbuf offset:voff[4] atIndex:7];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:8];
            [enc setBytes:&bp length:sizeof bp atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_ba_state, ind_pcg_cam)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_BA_CAM_TG, 1u, 1u)];

            [enc setComputePipelineState:c->ba_pcg_alpha];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&bp length:sizeof bp atIndex:2];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_ba_state, ind_pcg_1)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->ba_pcg_update];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_13] offset:0u atIndex:0];
            [enc setBuffer:vbuf offset:voff[3] atIndex:1];
            [enc setBuffer:vbuf offset:voff[4] atIndex:2];
            [enc setBuffer:vbuf offset:voff[0] atIndex:3];
            [enc setBuffer:vbuf offset:voff[1] atIndex:4];
            [enc setBuffer:vbuf offset:voff[2] atIndex:5];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:6];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:7];
            [enc setBuffer:st_b offset:0u atIndex:8];
            [enc setBytes:&bp length:sizeof bp atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_ba_state, ind_pcg_vec)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->ba_pcg_beta];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&bp length:sizeof bp atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_ba_state, ind_pcg_1)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->ba_pcg_upd_p];
            [enc setBuffer:vbuf offset:voff[2] atIndex:0];
            [enc setBuffer:vbuf offset:voff[3] atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&bp length:sizeof bp atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_ba_state, ind_pcg_vec)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];
        }

        // Back-substitution, retraction, trial cost, LM decision, commit
        [enc setComputePipelineState:c->ba_backsub_pt];
        [enc setBuffer:pout_b offset:pout_off atIndex:0];
        [enc setBuffer:xout_b offset:xout_off atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_8] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_17] offset:0u atIndex:7];
        [enc setBuffer:vbuf offset:voff[0] atIndex:8];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_21] offset:0u atIndex:9];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_24] offset:0u atIndex:10];
        [enc setBuffer:st_b offset:0u atIndex:11];
        [enc setBytes:&bp length:sizeof bp atIndex:12];
        // ind_damp_1 != 0 iff LM iter active -> dispatch pt_groups indirectly!
        // Note: use ind_lin_pt? No, ind_lin_pt may be 0 on rejected step!
        // Reuse ind_damp_pt? ind_damp_pt has ceil(np/128), while backsub needs ceil(np/16)!
        // Fix cleanly: guard backsub inside kernel or store pt_groups in ind_damp_pt?
        // Wait: slam_ba_damp_pt uses gid < P.n_pts, so launching pt_groups = ceil(np/16) >= ceil(np/128)
        // works for BOTH slam_ba_damp_pt AND slam_ba_backsub_pt!
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_damp_pt)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_BA_PT_TG, 1u, 1u)];

        [enc setComputePipelineState:c->ba_retract_cam];
        [enc setBuffer:pout_b offset:pout_off atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_11] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_14] offset:0u atIndex:2];
        [enc setBuffer:vbuf offset:voff[0] atIndex:3];
        [enc setBuffer:vbuf offset:voff[1] atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_20] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:6];
        [enc setBuffer:st_b offset:0u atIndex:7];
        [enc setBytes:&bp length:sizeof bp atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_retract_c)
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->ba_trial_cost];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_20] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_21] offset:0u atIndex:1];
        [enc setBuffer:oc_b offset:oc_off atIndex:2];
        [enc setBuffer:op_b offset:op_off atIndex:3];
        [enc setBuffer:uv_b offset:uv_off atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:5];
        [enc setBuffer:st_b offset:terr_off atIndex:6];
        [enc setBytes:&bp length:sizeof bp atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_trial_obs)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

        [enc setComputePipelineState:c->ba_lm_decide];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_24] offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&bp length:sizeof bp atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_damp_1)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

        const uint32_t s12 = 12u, s3 = 3u;
        [enc setComputePipelineState:c->ba_commit];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_20] offset:0u atIndex:0];
        [enc setBuffer:pout_b offset:pout_off atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&nc length:sizeof nc atIndex:3];
        [enc setBytes:&s12 length:sizeof s12 atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_commit_c)
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->ba_commit];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_21] offset:0u atIndex:0];
        [enc setBuffer:xout_b offset:xout_off atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&np length:sizeof np atIndex:3];
        [enc setBytes:&s3 length:sizeof s3 atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_ba_state, ind_commit_p)
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (write_summary) {
        [enc setComputePipelineState:c->ba_finalize];
        [enc setBuffer:st_b offset:0u atIndex:0];
        [enc setBuffer:sum_b offset:sum_off atIndex:1];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

static int alloc_pgo_scratch(BmSlamScratch *sc, id<MTLDevice> dev, uint32_t np,
                             uint32_t ne)
{
    const uint32_t eg = (ne + SLAM_PGO_TG - 1u) / SLAM_PGO_TG;
    const uint32_t pg = (np + SLAM_PGO_TG - 1u) / SLAM_PGO_TG;
    const uint32_t nb = (np + 255u) / 256u;
    const size_t max_red = eg > pg ? eg : pg;
    return ensure_sh(sc, dev, SLAM_SC_SH_STATE, sizeof(gpu_pgo_state) + 64u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_0, (size_t)ne * 21u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_1, (size_t)ne * 21u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_2, (size_t)ne * 36u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_3, ((size_t)np + 1u) * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_4, ((size_t)np + 1u) * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_5, (size_t)ne * 2u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_6, (size_t)ne * 2u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_7, (size_t)ne * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_8, (size_t)ne * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_9, (size_t)np * 21u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_10, (size_t)np * 21u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_11, (size_t)np * 21u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_12, (size_t)np * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_13, (size_t)np * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_14, (size_t)np * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_15, (size_t)np * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_16, (size_t)np * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_17, (size_t)np * 6u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_18, (size_t)np * 12u * 4u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_22, max_red * 8u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_23, max_red * 8u) &&
           ensure_priv(sc, dev, SLAM_SC_PRIV_25, ((size_t)nb + 16u) * 4u);
}

static void encode_pgo_core(
    id<MTLComputeCommandEncoder> enc, slam_gpu_cache *c, BmSlamScratch *sc,
    const bm_slam_pgo_desc *desc, uint32_t extra_flags, id<MTLBuffer> pin_b,
    size_t pin_off, id<MTLBuffer> ei_b, size_t ei_off, id<MTLBuffer> ej_b,
    size_t ej_off, id<MTLBuffer> em_b, size_t em_off, id<MTLBuffer> info_b,
    size_t info_off, id<MTLBuffer> pout_b, size_t pout_off, id<MTLBuffer> sum_b,
    size_t sum_off, int write_summary)
{
    const uint32_t np = desc->n_poses, ne = desc->n_edges;
    const uint32_t max_lm = desc->max_lm_iters > 0u ? desc->max_lm_iters : 15u;
    const uint32_t max_pcg =
        desc->max_pcg_iters > 0u ? desc->max_pcg_iters : 40u;
    const float linit = desc->lambda_init > 0.0f ? desc->lambda_init : 1e-3f;
    const float lmin = desc->lambda_min > 0.0f ? desc->lambda_min : 1e-7f;
    const float lmax = desc->lambda_max > 0.0f ? desc->lambda_max : 1e7f;
    const float pcg_rt = desc->pcg_rtol > 0.0f ? desc->pcg_rtol : 1e-4f;
    const float cost_rt = desc->cost_rtol > 0.0f ? desc->cost_rtol : 1e-7f;
    const float gtol = desc->grad_tol > 0.0f ? desc->grad_tol : 1e-6f;
    const uint32_t fixed_it =
        (((desc->flags | extra_flags) & BM_SLAM_PGO_FIXED_ITERS) != 0u) ? 1u : 0u;
    const uint32_t eg = (ne + SLAM_PGO_TG - 1u) / SLAM_PGO_TG;
    const uint32_t pg = (np + SLAM_PGO_TG - 1u) / SLAM_PGO_TG;

    gpu_pgo_p pp = {np, ne, desc->n_fixed_poses, (uint32_t)desc->loss,
                    info_b != nil ? 1u : 0u, fixed_it, eg, pg, 0u, 0u,
                    desc->huber_delta, linit, lmin, lmax,
                    pcg_rt * pcg_rt, cost_rt, gtol, 0.0f};

    id<MTLBuffer> st_b = sc->_sh[SLAM_SC_SH_STATE];
    id<MTLBuffer> inf_bind = info_b != nil ? info_b : c->ro_dummy;
    const size_t inf_off = info_b != nil ? info_off : 0u;
    const size_t err_off = offsetof(gpu_pgo_state, err_flags);
    const size_t terr_off = offsetof(gpu_pgo_state, trial_err);

    [enc setComputePipelineState:c->pgo_init_state];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&pp length:sizeof pp atIndex:1];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    const uint32_t np12 = np * 12u, ne12 = ne * 12u, ne21 = ne * 21u;
    [enc setComputePipelineState:c->ba_copy_check];
    [enc setBuffer:pin_b offset:pin_off atIndex:0];
    [enc setBuffer:pout_b offset:pout_off atIndex:1];
    [enc setBuffer:st_b offset:err_off atIndex:2];
    [enc setBytes:&np12 length:sizeof np12 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(np12, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(np12 < 256u ? np12 : 256u, 1u, 1u)];

    [enc setComputePipelineState:c->pgo_check_arr];
    [enc setBuffer:em_b offset:em_off atIndex:0];
    [enc setBuffer:st_b offset:err_off atIndex:1];
    [enc setBytes:&ne12 length:sizeof ne12 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(ne12, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ne12 < 256u ? ne12 : 256u, 1u, 1u)];

    if (info_b != nil) {
        [enc setComputePipelineState:c->pgo_check_arr];
        [enc setBuffer:info_b offset:info_off atIndex:0];
        [enc setBuffer:st_b offset:err_off atIndex:1];
        [enc setBytes:&ne21 length:sizeof ne21 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(ne21, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ne21 < 256u ? ne21 : 256u, 1u, 1u)];
    }

    encode_zero_u32(enc, c, sc->_priv[SLAM_SC_PRIV_4], 0u, np);
    [enc setComputePipelineState:c->pgo_count_csr];
    [enc setBuffer:ei_b offset:ei_off atIndex:0];
    [enc setBuffer:ej_b offset:ej_off atIndex:1];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_4] offset:0u atIndex:2];
    [enc setBuffer:st_b offset:err_off atIndex:3];
    [enc setBytes:&pp length:sizeof pp atIndex:4];
    [enc dispatchThreads:MTLSizeMake(ne, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ne < 256u ? ne : 256u, 1u, 1u)];

    encode_prefix_scan(enc, c, sc->_priv[SLAM_SC_PRIV_4],
                       sc->_priv[SLAM_SC_PRIV_3], sc->_priv[SLAM_SC_PRIV_4],
                       sc->_priv[SLAM_SC_PRIV_25],
                       sc->_priv[SLAM_SC_PRIV_22], np);

    [enc setComputePipelineState:c->pgo_scatter_csr];
    [enc setBuffer:ei_b offset:ei_off atIndex:0];
    [enc setBuffer:ej_b offset:ej_off atIndex:1];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_4] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SLAM_SC_PRIV_6] offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&pp length:sizeof pp atIndex:6];
    [enc dispatchThreads:MTLSizeMake(ne, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ne < 256u ? ne : 256u, 1u, 1u)];

    [enc setComputePipelineState:c->pgo_check_setup];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&pp length:sizeof pp atIndex:1];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    for (uint32_t it = 0u; it < max_lm; it++) {
        pp.iter_idx = it;
        [enc setComputePipelineState:c->pgo_edge_lin];
        [enc setBuffer:pout_b offset:pout_off atIndex:0];
        [enc setBuffer:ei_b offset:ei_off atIndex:1];
        [enc setBuffer:ej_b offset:ej_off atIndex:2];
        [enc setBuffer:em_b offset:em_off atIndex:3];
        [enc setBuffer:inf_bind offset:inf_off atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_2] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_7] offset:0u atIndex:8];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_8] offset:0u atIndex:9];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:10];
        [enc setBuffer:st_b offset:err_off atIndex:11];
        [enc setBytes:&pp length:sizeof pp atIndex:12];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_lin_e)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pgo_node_assemble];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_3] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_7] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_8] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_9] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_12] offset:0u atIndex:7];
        [enc setBytes:&pp length:sizeof pp atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_lin_p)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pgo_lin_finish];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_12] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_lin_1)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pgo_damp_inv];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_9] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_12] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_11] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_13] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_14] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:8];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:9];
        [enc setBuffer:st_b offset:0u atIndex:10];
        [enc setBytes:&pp length:sizeof pp atIndex:11];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_damp_p)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pgo_pcg_init];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_damp_1)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

        for (uint32_t pit = 0u; pit < max_pcg; pit++) {
            [enc setComputePipelineState:c->pgo_spmv];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_3] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_6] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_2] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:5];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_17] offset:0u atIndex:6];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:7];
            [enc setBytes:&pp length:sizeof pp atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_pgo_state, ind_pcg_p)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pgo_pcg_alpha];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&pp length:sizeof pp atIndex:2];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_pgo_state, ind_pcg_1)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pgo_pcg_update];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_11] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_17] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_13] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_14] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:5];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:6];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:7];
            [enc setBuffer:st_b offset:0u atIndex:8];
            [enc setBytes:&pp length:sizeof pp atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_pgo_state, ind_pcg_p)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pgo_pcg_beta];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_pgo_state, ind_pcg_1)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pgo_pcg_upd_p];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:offsetof(gpu_pgo_state, ind_pcg_p)
                                  threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];
        }

        [enc setComputePipelineState:c->pgo_retract];
        [enc setBuffer:pout_b offset:pout_off atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_9] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_12] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_13] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_14] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:6];
        [enc setBuffer:st_b offset:0u atIndex:7];
        [enc setBytes:&pp length:sizeof pp atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_damp_p)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pgo_edge_cost];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:0];
        [enc setBuffer:ei_b offset:ei_off atIndex:1];
        [enc setBuffer:ej_b offset:ej_off atIndex:2];
        [enc setBuffer:em_b offset:em_off atIndex:3];
        [enc setBuffer:inf_bind offset:inf_off atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:5];
        [enc setBuffer:st_b offset:terr_off atIndex:6];
        [enc setBytes:&pp length:sizeof pp atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_damp_e)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pgo_lm_decide];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_22] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_23] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_damp_1)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pgo_commit];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:0];
        [enc setBuffer:pout_b offset:pout_off atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:offsetof(gpu_pgo_state, ind_commit_p)
                              threadsPerThreadgroup:MTLSizeMake(SLAM_PGO_TG, 1u, 1u)];
    }

    if (write_summary) {
        [enc setComputePipelineState:c->pgo_finalize];
        [enc setBuffer:st_b offset:0u atIndex:0];
        [enc setBuffer:sum_b offset:sum_off atIndex:1];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

// ---- Public Composable Single-CB _encode APIs ----

bm_status bm_gpu_slam_imu_preint_f32_encode(
    bm_gpu_slam *ctx, void *cb, const bm_slam_imu_desc *desc, void *gyro_buf,
    size_t gyro_off, void *accel_buf, size_t accel_off, void *dt_buf,
    size_t dt_off, void *bias_g_buf, size_t bias_g_off, void *bias_a_buf,
    size_t bias_a_off, void *delta_r_buf, size_t delta_r_off,
    void *delta_v_buf, size_t delta_v_off, void *delta_p_buf,
    size_t delta_p_off, void *cov_buf, size_t cov_off, void *jac_buf,
    size_t jac_off, void *summary_buf, size_t summary_off,
    const bm_slam_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_slam_imu_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_slam_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (dt_buf == NULL && desc->dt <= 0.0f) return BM_ERR_RANGE;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gyro_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)accel_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dt_buf;
        id<MTLBuffer> bgb = (__bridge id<MTLBuffer>)bias_g_buf;
        id<MTLBuffer> bab = (__bridge id<MTLBuffer>)bias_a_buf;
        id<MTLBuffer> drb = (__bridge id<MTLBuffer>)delta_r_buf;
        id<MTLBuffer> dvb = (__bridge id<MTLBuffer>)delta_v_buf;
        id<MTLBuffer> dpb = (__bridge id<MTLBuffer>)delta_p_buf;
        id<MTLBuffer> cb_out = (__bridge id<MTLBuffer>)cov_buf;
        id<MTLBuffer> jb_out = (__bridge id<MTLBuffer>)jac_buf;
        id<MTLBuffer> sb_out = (__bridge id<MTLBuffer>)summary_buf;

        const size_t bn = (size_t)desc->batch * (size_t)desc->n_samples;
        const size_t g_bytes = bn * 3u * 4u;
        const size_t dt_bytes = bn * 4u;
        const size_t b3_bytes = (size_t)desc->batch * 3u * 4u;
        const size_t b9_bytes = (size_t)desc->batch * 9u * 4u;
        const size_t cov_bytes =
            (size_t)desc->batch * BM_SLAM_IMU_COV_FLOATS * 4u;
        const size_t jac_bytes =
            (size_t)desc->batch * BM_SLAM_IMU_JAC_FLOATS * 4u;
        const size_t sum_bytes = BM_SLAM_IMU_SUMMARY_FLOATS * 4u;

        if (!check_range4(gb, gyro_off, g_bytes) ||
            !check_range4(ab, accel_off, g_bytes) ||
            (db != nil && !check_range4(db, dt_off, dt_bytes)) ||
            (bgb != nil && !check_range4(bgb, bias_g_off, b3_bytes)) ||
            (bab != nil && !check_range4(bab, bias_a_off, b3_bytes)) ||
            !check_range4(drb, delta_r_off, b9_bytes) ||
            !check_range4(dvb, delta_v_off, b3_bytes) ||
            !check_range4(dpb, delta_p_off, b3_bytes) ||
            (cb_out != nil && !check_range4(cb_out, cov_off, cov_bytes)) ||
            (jb_out != nil && !check_range4(jb_out, jac_off, jac_bytes)) ||
            (sb_out != nil && !check_range4(sb_out, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[6] = {
            {drb, delta_r_off, b9_bytes},
            {dvb, delta_v_off, b3_bytes},
            {dpb, delta_p_off, b3_bytes},
            {cb_out, cov_off, cb_out != nil ? cov_bytes : 0u},
            {jb_out, jac_off, jb_out != nil ? jac_bytes : 0u},
            {sb_out, summary_off, sb_out != nil ? sum_bytes : 0u},
        };
        const mtl_range ins[5] = {
            {gb, gyro_off, g_bytes},
            {ab, accel_off, g_bytes},
            {db, dt_off, db != nil ? dt_bytes : 0u},
            {bgb, bias_g_off, bgb != nil ? b3_bytes : 0u},
            {bab, bias_a_off, bab != nil ? b3_bytes : 0u},
        };
        if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;
        st = check_imu_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmSlamScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!ensure_sh(sc, ctx->dev, SLAM_SC_SH_STATE, 64u) ||
            !ensure_priv(sc, ctx->dev, SLAM_SC_PRIV_0, 64u)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_imu_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, gb,
                        gyro_off, ab, accel_off, db, dt_off, bgb, bias_g_off,
                        bab, bias_a_off, drb, delta_r_off, dvb, delta_v_off,
                        dpb, delta_p_off, cb_out, cov_off, jb_out, jac_off,
                        sb_out, summary_off, sb_out != nil);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_slam_reproj_jac_f32_encode(
    bm_gpu_slam *ctx, void *cb, const bm_slam_reproj_desc *desc,
    void *poses_buf, size_t poses_off, void *points_buf, size_t points_off,
    void *obs_cam_buf, size_t obs_cam_off, void *obs_pt_buf, size_t obs_pt_off,
    void *obs_uv_buf, size_t obs_uv_off, void *res_buf, size_t res_off,
    void *j_cam_buf, size_t j_cam_off, void *j_pt_buf, size_t j_pt_off,
    void *weight_buf, size_t weight_off, void *summary_buf, size_t summary_off,
    const bm_slam_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_slam_reproj_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_slam_params_check(params, 0u);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)poses_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)points_buf;
        id<MTLBuffer> ocb = (__bridge id<MTLBuffer>)obs_cam_buf;
        id<MTLBuffer> opb = (__bridge id<MTLBuffer>)obs_pt_buf;
        id<MTLBuffer> uvb = (__bridge id<MTLBuffer>)obs_uv_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)res_buf;
        id<MTLBuffer> jcb = (__bridge id<MTLBuffer>)j_cam_buf;
        id<MTLBuffer> jpb = (__bridge id<MTLBuffer>)j_pt_buf;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weight_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t p_bytes = (size_t)desc->n_cams * 12u * 4u;
        const size_t x_bytes = (size_t)desc->n_pts * 3u * 4u;
        const size_t idx_bytes = (size_t)desc->n_obs * 4u;
        const size_t uv_bytes = (size_t)desc->n_obs * 2u * 4u;
        const size_t jc_bytes = (size_t)desc->n_obs * 12u * 4u;
        const size_t jp_bytes = (size_t)desc->n_obs * 6u * 4u;
        const size_t sum_bytes = BM_SLAM_REPROJ_SUMMARY_FLOATS * 4u;

        if (!check_range4(pb, poses_off, p_bytes) ||
            !check_range4(xb, points_off, x_bytes) ||
            !check_range4(ocb, obs_cam_off, idx_bytes) ||
            !check_range4(opb, obs_pt_off, idx_bytes) ||
            !check_range4(uvb, obs_uv_off, uv_bytes) ||
            !check_range4(rb, res_off, uv_bytes) ||
            (jcb != nil && !check_range4(jcb, j_cam_off, jc_bytes)) ||
            (jpb != nil && !check_range4(jpb, j_pt_off, jp_bytes)) ||
            (wb != nil && !check_range4(wb, weight_off, idx_bytes)) ||
            (sb != nil && !check_range4(sb, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[5] = {
            {rb, res_off, uv_bytes},
            {jcb, j_cam_off, jcb != nil ? jc_bytes : 0u},
            {jpb, j_pt_off, jpb != nil ? jp_bytes : 0u},
            {wb, weight_off, wb != nil ? idx_bytes : 0u},
            {sb, summary_off, sb != nil ? sum_bytes : 0u},
        };
        const mtl_range ins[5] = {
            {pb, poses_off, p_bytes},
            {xb, points_off, x_bytes},
            {ocb, obs_cam_off, idx_bytes},
            {opb, obs_pt_off, idx_bytes},
            {uvb, obs_uv_off, uv_bytes},
        };
        if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;
        st = check_reproj_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        const uint32_t ng = red_groups_for(desc->n_obs);
        BmSlamScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!ensure_sh(sc, ctx->dev, SLAM_SC_SH_STATE, 64u) ||
            !ensure_priv(sc, ctx->dev, SLAM_SC_PRIV_0, (size_t)ng * 8u) ||
            !ensure_priv(sc, ctx->dev, SLAM_SC_PRIV_1, (size_t)ng * 8u)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_reproj_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->n_obs, pb,
                           poses_off, xb, points_off, ocb, obs_cam_off, opb,
                           obs_pt_off, uvb, obs_uv_off, rb, res_off, jcb,
                           j_cam_off, jpb, j_pt_off, wb, weight_off, sb,
                           summary_off, sb != nil);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_slam_ba_lm_f32_encode(
    bm_gpu_slam *ctx, void *cb, const bm_slam_ba_desc *desc, void *poses_in_buf,
    size_t poses_in_off, void *points_in_buf, size_t points_in_off,
    void *obs_cam_buf, size_t obs_cam_off, void *obs_pt_buf, size_t obs_pt_off,
    void *obs_uv_buf, size_t obs_uv_off, void *poses_out_buf,
    size_t poses_out_off, void *points_out_buf, size_t points_out_off,
    void *summary_buf, size_t summary_off, const bm_slam_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_slam_ba_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_slam_params_check(params, BM_SLAM_BA_FIXED_ITERS);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)poses_in_buf;
        id<MTLBuffer> xin = (__bridge id<MTLBuffer>)points_in_buf;
        id<MTLBuffer> ocb = (__bridge id<MTLBuffer>)obs_cam_buf;
        id<MTLBuffer> opb = (__bridge id<MTLBuffer>)obs_pt_buf;
        id<MTLBuffer> uvb = (__bridge id<MTLBuffer>)obs_uv_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)poses_out_buf;
        id<MTLBuffer> xout = (__bridge id<MTLBuffer>)points_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t p_bytes = (size_t)desc->n_cams * 12u * 4u;
        const size_t x_bytes = (size_t)desc->n_pts * 3u * 4u;
        const size_t idx_bytes = (size_t)desc->n_obs * 4u;
        const size_t uv_bytes = (size_t)desc->n_obs * 2u * 4u;
        const size_t sum_bytes = BM_SLAM_BA_SUMMARY_FLOATS * 4u;

        if (!check_range4(pin, poses_in_off, p_bytes) ||
            !check_range4(xin, points_in_off, x_bytes) ||
            !check_range4(ocb, obs_cam_off, idx_bytes) ||
            !check_range4(opb, obs_pt_off, idx_bytes) ||
            !check_range4(uvb, obs_uv_off, uv_bytes) ||
            !check_range4(pout, poses_out_off, p_bytes) ||
            !check_range4(xout, points_out_off, x_bytes) ||
            (sb != nil && !check_range4(sb, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[3] = {
            {pout, poses_out_off, p_bytes},
            {xout, points_out_off, x_bytes},
            {sb, summary_off, sb != nil ? sum_bytes : 0u},
        };
        const mtl_range ins[5] = {
            {pin, poses_in_off, p_bytes},
            {xin, points_in_off, x_bytes},
            {ocb, obs_cam_off, idx_bytes},
            {opb, obs_pt_off, idx_bytes},
            {uvb, obs_uv_off, uv_bytes},
        };
        if (check_mtl_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;
        st = check_ba_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmSlamScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!alloc_ba_scratch(sc, ctx->dev, desc->n_cams, desc->n_pts,
                              desc->n_obs)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_ba_core(enc, lazy_cache_get(ctx), sc, desc,
                       params != NULL ? params->flags : 0u, pin, poses_in_off,
                       xin, points_in_off, ocb, obs_cam_off, opb, obs_pt_off,
                       uvb, obs_uv_off, pout, poses_out_off, xout,
                       points_out_off, sb, summary_off, sb != nil);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_slam_pgo_lm_f32_encode(
    bm_gpu_slam *ctx, void *cb, const bm_slam_pgo_desc *desc,
    void *poses_in_buf, size_t poses_in_off, void *edge_i_buf,
    size_t edge_i_off, void *edge_j_buf, size_t edge_j_off,
    void *edge_meas_buf, size_t edge_meas_off, void *edge_info_buf,
    size_t edge_info_off, void *poses_out_buf, size_t poses_out_off,
    void *summary_buf, size_t summary_off, const bm_slam_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_slam_pgo_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_slam_params_check(params, BM_SLAM_PGO_FIXED_ITERS);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)poses_in_buf;
        id<MTLBuffer> eib = (__bridge id<MTLBuffer>)edge_i_buf;
        id<MTLBuffer> ejb = (__bridge id<MTLBuffer>)edge_j_buf;
        id<MTLBuffer> emb = (__bridge id<MTLBuffer>)edge_meas_buf;
        id<MTLBuffer> infb = (__bridge id<MTLBuffer>)edge_info_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)poses_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t p_bytes = (size_t)desc->n_poses * 12u * 4u;
        const size_t idx_bytes = (size_t)desc->n_edges * 4u;
        const size_t em_bytes = (size_t)desc->n_edges * 12u * 4u;
        const size_t inf_bytes = (size_t)desc->n_edges * 21u * 4u;
        const size_t sum_bytes = BM_SLAM_PGO_SUMMARY_FLOATS * 4u;

        if (!check_range4(pin, poses_in_off, p_bytes) ||
            !check_range4(eib, edge_i_off, idx_bytes) ||
            !check_range4(ejb, edge_j_off, idx_bytes) ||
            !check_range4(emb, edge_meas_off, em_bytes) ||
            (infb != nil && !check_range4(infb, edge_info_off, inf_bytes)) ||
            !check_range4(pout, poses_out_off, p_bytes) ||
            (sb != nil && !check_range4(sb, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[2] = {
            {pout, poses_out_off, p_bytes},
            {sb, summary_off, sb != nil ? sum_bytes : 0u},
        };
        const mtl_range ins[5] = {
            {pin, poses_in_off, p_bytes},
            {eib, edge_i_off, idx_bytes},
            {ejb, edge_j_off, idx_bytes},
            {emb, edge_meas_off, em_bytes},
            {infb, edge_info_off, infb != nil ? inf_bytes : 0u},
        };
        if (check_mtl_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;
        st = check_pgo_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmSlamScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!alloc_pgo_scratch(sc, ctx->dev, desc->n_poses, desc->n_edges)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_pgo_core(enc, lazy_cache_get(ctx), sc, desc,
                        params != NULL ? params->flags : 0u, pin, poses_in_off,
                        eib, edge_i_off, ejb, edge_j_off, emb, edge_meas_off,
                        infb, edge_info_off, pout, poses_out_off, sb,
                        summary_off, sb != nil);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Synchronous GPU / AUTO / CPU / HETERO APIs
// ---------------------------------------------------------------------------

static inline bm_slam_mode resolve_mode(bm_slam_mode req, int any_priv,
                                        uint64_t work_items, uint64_t cpu_cut)
{
    if (req == BM_SLAM_CPU) return BM_SLAM_CPU;
    if (req == BM_SLAM_GPU) return BM_SLAM_GPU;
    if (req == BM_SLAM_HETERO) return BM_SLAM_HETERO;
    // BM_SLAM_AUTO: never shortcut MTLStorageModePrivate onto CPU!
    if (any_priv) return BM_SLAM_GPU;
    if (work_items < cpu_cut) return BM_SLAM_CPU;
    return BM_SLAM_GPU;
}

bm_status bm_gpu_slam_imu_preint_f32(
    bm_gpu_slam *ctx, const bm_slam_imu_desc *desc, void *gyro_buf,
    void *accel_buf, void *dt_buf, void *bias_g_buf, void *bias_a_buf,
    void *delta_r_buf, void *delta_v_buf, void *delta_p_buf, void *cov_buf,
    void *jac_buf, const bm_slam_params *params, bm_slam_imu_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_slam_imu_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_slam_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (dt_buf == NULL && desc->dt <= 0.0f) return BM_ERR_RANGE;
    if (info != NULL) info->gpu_ns = 0.0;

    @autoreleasepool {
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gyro_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)accel_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dt_buf;
        id<MTLBuffer> bgb = (__bridge id<MTLBuffer>)bias_g_buf;
        id<MTLBuffer> bab = (__bridge id<MTLBuffer>)bias_a_buf;
        id<MTLBuffer> drb = (__bridge id<MTLBuffer>)delta_r_buf;
        id<MTLBuffer> dvb = (__bridge id<MTLBuffer>)delta_v_buf;
        id<MTLBuffer> dpb = (__bridge id<MTLBuffer>)delta_p_buf;
        id<MTLBuffer> cb_out = (__bridge id<MTLBuffer>)cov_buf;
        id<MTLBuffer> jb_out = (__bridge id<MTLBuffer>)jac_buf;

        const size_t bn = (size_t)desc->batch * (size_t)desc->n_samples;
        const size_t g_bytes = bn * 3u * 4u;
        const size_t dt_bytes = bn * 4u;
        const size_t b3_bytes = (size_t)desc->batch * 3u * 4u;
        const size_t b9_bytes = (size_t)desc->batch * 9u * 4u;
        const size_t cov_bytes =
            (size_t)desc->batch * BM_SLAM_IMU_COV_FLOATS * 4u;
        const size_t jac_bytes =
            (size_t)desc->batch * BM_SLAM_IMU_JAC_FLOATS * 4u;

        if (!check_range4(gb, 0u, g_bytes) ||
            !check_range4(ab, 0u, g_bytes) ||
            (db != nil && !check_range4(db, 0u, dt_bytes)) ||
            (bgb != nil && !check_range4(bgb, 0u, b3_bytes)) ||
            (bab != nil && !check_range4(bab, 0u, b3_bytes)) ||
            !check_range4(drb, 0u, b9_bytes) ||
            !check_range4(dvb, 0u, b3_bytes) ||
            !check_range4(dpb, 0u, b3_bytes) ||
            (cb_out != nil && !check_range4(cb_out, 0u, cov_bytes)) ||
            (jb_out != nil && !check_range4(jb_out, 0u, jac_bytes))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[5] = {
            {drb, 0u, b9_bytes},
            {dvb, 0u, b3_bytes},
            {dpb, 0u, b3_bytes},
            {cb_out, 0u, cb_out != nil ? cov_bytes : 0u},
            {jb_out, 0u, jb_out != nil ? jac_bytes : 0u},
        };
        const mtl_range ins[5] = {
            {gb, 0u, g_bytes},
            {ab, 0u, g_bytes},
            {db, 0u, db != nil ? dt_bytes : 0u},
            {bgb, 0u, bgb != nil ? b3_bytes : 0u},
            {bab, 0u, bab != nil ? b3_bytes : 0u},
        };
        if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(gb) || is_private_buf(ab) || is_private_buf(db) ||
            is_private_buf(bgb) || is_private_buf(bab) || is_private_buf(drb) ||
            is_private_buf(dvb) || is_private_buf(dpb) ||
            is_private_buf(cb_out) || is_private_buf(jb_out);

        if ((ctx->mode == BM_SLAM_CPU || ctx->mode == BM_SLAM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_slam_mode eff = resolve_mode(
            ctx->mode, any_priv, (uint64_t)desc->batch * desc->n_samples,
            4096ull);
        if (eff == BM_SLAM_CPU) {
            return bm_cpu_slam_imu_preint_f32(
                desc, (const float *)gb.contents, (const float *)ab.contents,
                db != nil ? (const float *)db.contents : NULL,
                bgb != nil ? (const float *)bgb.contents : NULL,
                bab != nil ? (const float *)bab.contents : NULL,
                (float *)drb.contents, (float *)dvb.contents,
                (float *)dpb.contents,
                cb_out != nil ? (float *)cb_out.contents : NULL,
                jb_out != nil ? (float *)jb_out.contents : NULL, params, info);
        }

        st = check_imu_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmSlamScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, SLAM_SC_SH_STATE, 64u) ||
            !ensure_priv(sc, ctx->dev, SLAM_SC_PRIV_0, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_SLAM_HETERO) {
            const uint64_t key = mix_key(desc->batch, desc->n_samples,
                                         cb_out != nil ? 1u : 0u,
                                         jb_out != nil ? 1u : 0u);
            const double frac = hetero_choose_frac(
                ctx, SLAM_OP_IMU, key, (double)desc->batch, 0.78);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_slam_imu_preint_f32(
                    desc, (const float *)gb.contents,
                    (const float *)ab.contents,
                    db != nil ? (const float *)db.contents : NULL,
                    bgb != nil ? (const float *)bgb.contents : NULL,
                    bab != nil ? (const float *)bab.contents : NULL,
                    (float *)drb.contents, (float *)dvb.contents,
                    (float *)dpb.contents,
                    cb_out != nil ? (float *)cb_out.contents : NULL,
                    jb_out != nil ? (float *)jb_out.contents : NULL, params,
                    info);
            }
            uint64_t step = cacheline_step_u64(9u * 4u);
            step = lcm_u64(step, cacheline_step_u64(3u * 4u));
            if (cb_out != nil)
                step = lcm_u64(step, cacheline_step_u64(BM_SLAM_IMU_COV_FLOATS * 4u));
            if (jb_out != nil)
                step = lcm_u64(step, cacheline_step_u64(BM_SLAM_IMU_JAC_FLOATS * 4u));
            const uint32_t g_b = plan_hetero_split(desc->batch, step, frac);
            if (g_b > 0u && g_b < desc->batch) {
                const int cal_wait = want_hetero_cal_wait(ctx, SLAM_OP_IMU, key) ||
                                     (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_imu_core(enc, lazy_cache_get(ctx), sc, desc, 0u, g_b, gb, 0u, ab,
                                0u, db, 0u, bgb, 0u, bab, 0u, drb, 0u, dvb, 0u,
                                dpb, 0u, cb_out, 0u, jb_out, 0u, nil, 0u, 0);
                [enc endEncoding];
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t t_commit_up = host_uptime_ns();
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];

                bm_status cst = bm_cpu_slam_imu_preint_range_f32(
                    desc, g_b, desc->batch, (const float *)gb.contents,
                    (const float *)ab.contents,
                    db != nil ? (const float *)db.contents : NULL,
                    bgb != nil ? (const float *)bgb.contents : NULL,
                    bab != nil ? (const float *)bab.contents : NULL,
                    (float *)drb.contents, (float *)dvb.contents,
                    (float *)dpb.contents,
                    cb_out != nil ? (float *)cb_out.contents : NULL,
                    jb_out != nil ? (float *)jb_out.contents : NULL,
                    params != NULL ? params->threads : 0u);
                const uint64_t t_cpu = bm_cpu_now_ns();
                const uint64_t cpu_dur = t_cpu - t0;

                int gpu_early = 0;
                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        const CFTimeInterval gs = cb.GPUStartTime;
                        const CFTimeInterval ge = cb.GPUEndTime;
                        info->gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t gpu_wall = bm_cpu_now_ns() - t0;
                const uint32_t gef =
                    gst == BM_OK
                        ? *(const uint32_t *)sc->_sh[SLAM_SC_SH_STATE].contents
                        : 0u;
                if (gst == BM_OK && cst == BM_OK && gef == 0u) {
                    hetero_record(ctx, SLAM_OP_IMU, key, (double)g_b,
                                  (double)(desc->batch - g_b), t_commit_up, cb,
                                  cpu_dur, gpu_wall, cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if ((gef & 1u) != 0u || cst == BM_ERR_NONFINITE)
                    return BM_ERR_NONFINITE;
                if ((gef & 2u) != 0u || cst == BM_ERR_RANGE)
                    return BM_ERR_RANGE;
                return cst;
            }
        }

        // Pure GPU execution path (also handles private buffers and tiny shapes).
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_imu_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, gb, 0u, ab,
                        0u, db, 0u, bgb, 0u, bab, 0u, drb, 0u, dvb, 0u, dpb, 0u,
                        cb_out, 0u, jb_out, 0u, nil, 0u, 0);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gns : NULL);
        const uint32_t ef =
            st == BM_OK ? *(const uint32_t *)sc->_sh[SLAM_SC_SH_STATE].contents
                        : 0u;
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if ((ef & 1u) != 0u) return BM_ERR_NONFINITE;
        if ((ef & 2u) != 0u) return BM_ERR_RANGE;
        if (info != NULL) info->gpu_ns = gns;
        return BM_OK;
    }
}

bm_status bm_gpu_slam_reproj_jac_f32(
    bm_gpu_slam *ctx, const bm_slam_reproj_desc *desc, void *poses_buf,
    void *points_buf, void *obs_cam_buf, void *obs_pt_buf, void *obs_uv_buf,
    void *res_buf, void *j_cam_buf, void *j_pt_buf, void *weight_buf,
    const bm_slam_params *params, bm_slam_reproj_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_slam_reproj_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_slam_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->total_cost = 0.0;
        info->rmse_px = 0.0;
        info->gpu_ns = 0.0;
    }

    @autoreleasepool {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)poses_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)points_buf;
        id<MTLBuffer> ocb = (__bridge id<MTLBuffer>)obs_cam_buf;
        id<MTLBuffer> opb = (__bridge id<MTLBuffer>)obs_pt_buf;
        id<MTLBuffer> uvb = (__bridge id<MTLBuffer>)obs_uv_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)res_buf;
        id<MTLBuffer> jcb = (__bridge id<MTLBuffer>)j_cam_buf;
        id<MTLBuffer> jpb = (__bridge id<MTLBuffer>)j_pt_buf;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weight_buf;

        const size_t p_bytes = (size_t)desc->n_cams * 12u * 4u;
        const size_t x_bytes = (size_t)desc->n_pts * 3u * 4u;
        const size_t idx_bytes = (size_t)desc->n_obs * 4u;
        const size_t uv_bytes = (size_t)desc->n_obs * 2u * 4u;
        const size_t jc_bytes = (size_t)desc->n_obs * 12u * 4u;
        const size_t jp_bytes = (size_t)desc->n_obs * 6u * 4u;

        if (!check_range4(pb, 0u, p_bytes) ||
            !check_range4(xb, 0u, x_bytes) ||
            !check_range4(ocb, 0u, idx_bytes) ||
            !check_range4(opb, 0u, idx_bytes) ||
            !check_range4(uvb, 0u, uv_bytes) ||
            !check_range4(rb, 0u, uv_bytes) ||
            (jcb != nil && !check_range4(jcb, 0u, jc_bytes)) ||
            (jpb != nil && !check_range4(jpb, 0u, jp_bytes)) ||
            (wb != nil && !check_range4(wb, 0u, idx_bytes))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[4] = {
            {rb, 0u, uv_bytes},
            {jcb, 0u, jcb != nil ? jc_bytes : 0u},
            {jpb, 0u, jpb != nil ? jp_bytes : 0u},
            {wb, 0u, wb != nil ? idx_bytes : 0u},
        };
        const mtl_range ins[5] = {
            {pb, 0u, p_bytes},
            {xb, 0u, x_bytes},
            {ocb, 0u, idx_bytes},
            {opb, 0u, idx_bytes},
            {uvb, 0u, uv_bytes},
        };
        if (check_mtl_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(pb) || is_private_buf(xb) || is_private_buf(ocb) ||
            is_private_buf(opb) || is_private_buf(uvb) || is_private_buf(rb) ||
            is_private_buf(jcb) || is_private_buf(jpb) || is_private_buf(wb);

        if ((ctx->mode == BM_SLAM_CPU || ctx->mode == BM_SLAM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_slam_mode eff =
            resolve_mode(ctx->mode, any_priv, (uint64_t)desc->n_obs, 8192ull);
        if (eff == BM_SLAM_CPU) {
            return bm_cpu_slam_reproj_jac_f32(
                desc, (const float *)pb.contents, (const float *)xb.contents,
                (const uint32_t *)ocb.contents, (const uint32_t *)opb.contents,
                (const float *)uvb.contents, (float *)rb.contents,
                jcb != nil ? (float *)jcb.contents : NULL,
                jpb != nil ? (float *)jpb.contents : NULL,
                wb != nil ? (float *)wb.contents : NULL, params, info);
        }

        st = check_reproj_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        const uint32_t ng = red_groups_for(desc->n_obs);
        const int want_sum = (info != NULL);
        pthread_mutex_lock(&ctx->lock);
        BmSlamScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, SLAM_SC_SH_STATE, 64u) ||
            !ensure_priv(sc, ctx->dev, SLAM_SC_PRIV_0, (size_t)ng * 8u) ||
            !ensure_priv(sc, ctx->dev, SLAM_SC_PRIV_1, (size_t)ng * 8u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_SLAM_HETERO) {
            const uint64_t key = mix_key(desc->n_obs, desc->n_cams,
                                         jcb != nil ? 1u : 0u,
                                         jpb != nil ? 1u : 0u);
            const double frac = hetero_choose_frac(
                ctx, SLAM_OP_REPROJ, key, (double)desc->n_obs, 0.70);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_slam_reproj_jac_f32(
                    desc, (const float *)pb.contents,
                    (const float *)xb.contents,
                    (const uint32_t *)ocb.contents,
                    (const uint32_t *)opb.contents,
                    (const float *)uvb.contents, (float *)rb.contents,
                    jcb != nil ? (float *)jcb.contents : NULL,
                    jpb != nil ? (float *)jpb.contents : NULL,
                    wb != nil ? (float *)wb.contents : NULL, params, info);
            }
            uint64_t step = cacheline_step_u64(2u * 4u);
            if (jcb != nil) step = lcm_u64(step, cacheline_step_u64(12u * 4u));
            if (jpb != nil) step = lcm_u64(step, cacheline_step_u64(6u * 4u));
            if (wb != nil) step = lcm_u64(step, cacheline_step_u64(4u));
            const uint32_t g_o = plan_hetero_split(desc->n_obs, step, frac);
            if (g_o > 0u && g_o < desc->n_obs) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, SLAM_OP_REPROJ, key) || want_sum;
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_reproj_core(enc, lazy_cache_get(ctx), sc, desc, 0u, g_o, pb, 0u,
                                   xb, 0u, ocb, 0u, opb, 0u, uvb, 0u, rb, 0u,
                                   jcb, 0u, jpb, 0u, wb, 0u,
                                   sc->_sh[SLAM_SC_SH_STATE], 16u, want_sum);
                [enc endEncoding];
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t t_commit_up = host_uptime_ns();
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];

                double cpu_cost = 0.0, cpu_sq = 0.0;
                bm_status cst = bm_cpu_slam_reproj_jac_range_f32(
                    desc, g_o, desc->n_obs, (const float *)pb.contents,
                    (const float *)xb.contents,
                    (const uint32_t *)ocb.contents,
                    (const uint32_t *)opb.contents,
                    (const float *)uvb.contents, (float *)rb.contents,
                    jcb != nil ? (float *)jcb.contents : NULL,
                    jpb != nil ? (float *)jpb.contents : NULL,
                    wb != nil ? (float *)wb.contents : NULL,
                    params != NULL ? params->threads : 0u, &cpu_cost, &cpu_sq);
                const uint64_t cpu_dur = bm_cpu_now_ns() - t0;

                int gpu_early = 0;
                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        const CFTimeInterval gs = cb.GPUStartTime;
                        const CFTimeInterval ge = cb.GPUEndTime;
                        info->gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t gpu_wall = bm_cpu_now_ns() - t0;
                const uint32_t gef =
                    gst == BM_OK
                        ? *(const uint32_t *)sc->_sh[SLAM_SC_SH_STATE].contents
                        : 0u;
                const float *gsum =
                    gst == BM_OK
                        ? (const float *)((const uint8_t *)
                                              sc->_sh[SLAM_SC_SH_STATE].contents +
                                          16u)
                        : NULL;
                if (gst == BM_OK && cst == BM_OK && gef == 0u) {
                    hetero_record(ctx, SLAM_OP_REPROJ, key, (double)g_o,
                                  (double)(desc->n_obs - g_o), t_commit_up, cb,
                                  cpu_dur, gpu_wall, cal_wait, gpu_early);
                    if (info != NULL) {
                        info->total_cost = (double)gsum[0] + cpu_cost;
                        info->rmse_px = sqrt(
                            ((double)gsum[2] + cpu_sq) / (double)desc->n_obs);
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if ((gef & 1u) != 0u || cst == BM_ERR_NONFINITE)
                    return BM_ERR_NONFINITE;
                if ((gef & 2u) != 0u || cst == BM_ERR_RANGE)
                    return BM_ERR_RANGE;
                return cst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_reproj_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->n_obs, pb, 0u,
                           xb, 0u, ocb, 0u, opb, 0u, uvb, 0u, rb, 0u, jcb, 0u,
                           jpb, 0u, wb, 0u, sc->_sh[SLAM_SC_SH_STATE], 16u,
                           want_sum);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, want_sum, want_sum ? &gns : NULL);
        const uint32_t ef =
            st == BM_OK ? *(const uint32_t *)sc->_sh[SLAM_SC_SH_STATE].contents
                        : 0u;
        float sum_copy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (st == BM_OK && want_sum) {
            memcpy(sum_copy,
                   (const uint8_t *)sc->_sh[SLAM_SC_SH_STATE].contents + 16u,
                   sizeof sum_copy);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if ((ef & 1u) != 0u) return BM_ERR_NONFINITE;
        if ((ef & 2u) != 0u) return BM_ERR_RANGE;
        if (info != NULL) {
            info->total_cost = (double)sum_copy[0];
            info->rmse_px = (double)sum_copy[1];
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

// Host 6x6 symmetric Cholesky inverse for HETERO BA outer PCG vector ops.
static inline int h_sym6_idx(int r, int c)
{
    if (r > c) { int t = r; r = c; c = t; }
    return r * 6 - (r * (r - 1)) / 2 + (c - r);
}
static void h_chol6_inv(const float a[21], float inv_out[21])
{
    float l[6][6];
    memset(l, 0, sizeof l);
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            float s = a[h_sym6_idx(j, i)];
            for (int k = 0; k < j; k++) s -= l[i][k] * l[j][k];
            l[i][j] = (i == j) ? sqrtf(fmaxf(s, 1e-30f)) : (s / l[j][j]);
        }
    }
    float m[6][6];
    memset(m, 0, sizeof m);
    for (int i = 0; i < 6; i++) {
        m[i][i] = 1.0f / l[i][i];
        for (int j = 0; j < i; j++) {
            float s = 0.0f;
            for (int k = j; k < i; k++) s += l[i][k] * m[k][j];
            m[i][j] = -s * m[i][i];
        }
    }
    int idx = 0;
    for (int r = 0; r < 6; r++) {
        for (int c = r; c < 6; c++) {
            float s = 0.0f;
            for (int k = c; k < 6; k++) s += m[k][r] * m[k][c];
            inv_out[idx++] = s;
        }
    }
}
static inline void h_sym6_mv(const float m[21], const float v[6], float o[6])
{
    o[0]=m[0]*v[0]+m[1]*v[1]+m[2]*v[2]+m[3]*v[3]+m[4]*v[4]+m[5]*v[5];
    o[1]=m[1]*v[0]+m[6]*v[1]+m[7]*v[2]+m[8]*v[3]+m[9]*v[4]+m[10]*v[5];
    o[2]=m[2]*v[0]+m[7]*v[1]+m[11]*v[2]+m[12]*v[3]+m[13]*v[4]+m[14]*v[5];
    o[3]=m[3]*v[0]+m[8]*v[1]+m[12]*v[2]+m[15]*v[3]+m[16]*v[4]+m[17]*v[5];
    o[4]=m[4]*v[0]+m[9]*v[1]+m[13]*v[2]+m[16]*v[3]+m[18]*v[4]+m[19]*v[5];
    o[5]=m[5]*v[0]+m[10]*v[1]+m[14]*v[2]+m[17]*v[3]+m[19]*v[4]+m[20]*v[5];
}

// Whole-machine HETERO BA: splits landmarks [0, g_pts) on Metal GPU and
// [g_pts, n_pts) on 10-core NEON CPU on strict 128B boundaries (step = 32 pts).
// Uses additive Schur separability:
//   S_d = U_d - W_gpu V_gpu^{-1} W_gpu^T - W_cpu V_cpu^{-1} W_cpu^T.
static bm_status ba_lm_hetero_locked(
    bm_gpu_slam *ctx, const bm_slam_ba_desc *desc, id<MTLBuffer> pin,
    id<MTLBuffer> xin, id<MTLBuffer> ocb, id<MTLBuffer> opb, id<MTLBuffer> uvb,
    id<MTLBuffer> pout, id<MTLBuffer> xout, const bm_slam_params *params,
    bm_slam_ba_info *info, uint32_t g_pts, uint64_t key, int *fallback_out)
{
    *fallback_out = 0;
    const uint32_t nc = desc->n_cams, np = desc->n_pts, no = desc->n_obs;
    const uint32_t nf = desc->n_fixed_cams;
    const float *poses_in_p = (const float *)pin.contents;
    const float *pts_in_p = (const float *)xin.contents;
    const uint32_t *oc_p = (const uint32_t *)ocb.contents;
    const uint32_t *op_p = (const uint32_t *)opb.contents;
    const float *uv_p = (const float *)uvb.contents;
    float *poses_out_p = (float *)pout.contents;
    float *pts_out_p = (float *)xout.contents;

    // Pre-validate poses/points finiteness before encoding any command buffer.
    for (size_t i = 0u; i < (size_t)nc * 12u; i++) {
        if (!isfinite(poses_in_p[i])) return BM_ERR_NONFINITE;
    }
    for (size_t i = 0u; i < (size_t)np * 3u; i++) {
        if (!isfinite(pts_in_p[i])) return BM_ERR_NONFINITE;
    }

    // Ensure persistent cached host & GPU scratch BEFORE encoding any CB.
    const uint32_t c_pts = np - g_pts;
    const uint32_t g_pt_groups = (g_pts + 15u) / 16u;
    const uint32_t g_red_obs = red_groups_for(no);
    const uint32_t cost_g_slots = nc > g_red_obs ? nc : g_red_obs;
    const uint32_t threads = params != NULL ? params->threads : 0u;

    BmSlamScratch *sc = ctx->sync_scratch;
    const size_t het0_bytes =
        align256((size_t)nc * 21u * 4u) + align256((size_t)nc * 6u * 4u) * 4u +
        align256((size_t)cost_g_slots * 8u) +
        align256((size_t)g_pt_groups * 8u);
    const size_t het3_bytes =
        align256((size_t)nc * 12u * 4u) + align256((size_t)np * 3u * 4u);

    if (!ba_het_host_ensure(&ctx->ba_het, nc, c_pts, no) ||
        !alloc_ba_scratch(sc, ctx->dev, nc, g_pts, no) ||
        !ensure_sh(sc, ctx->dev, SLAM_SC_SH_HET0, het0_bytes) ||
        !ensure_sh(sc, ctx->dev, SLAM_SC_SH_HET1, (size_t)g_pts * 3u * 4u) ||
        !ensure_sh(sc, ctx->dev, SLAM_SC_SH_HET3, het3_bytes)) {
        return BM_ERR_MEMORY;
    }
    slam_ba_het_host *hh = &ctx->ba_het;
    uint32_t *c_pt_off = hh->c_pt_off;
    uint32_t *c_pt_cur = hh->c_pt_cur;
    uint32_t *c_obs_cam = hh->c_obs_cam;
    float *c_obs_uv = hh->c_obs_uv;
    float *c_obs_jac = hh->c_obs_jac;
    float *c_v_blk = hh->c_v_blk;
    float *c_v_inv = hh->c_v_inv;
    float *c_g_p = hh->c_g_p;
    float *u_cpu = hh->u_cpu;
    float *gc_cpu = hh->gc_cpu;
    float *u_tot = hh->u_tot;
    float *ud_tot = hh->ud_tot;
    float *m_inv = hh->m_inv;
    float *gc_tot = hh->gc_tot;
    float *b_s = hh->b_s;
    float *r_v = hh->r_v;
    float *z_v = hh->z_v;
    float *q_cpu = hh->q_cpu;

    // Shared layout inside HET0 and HET3:
    const size_t off_u_g = 0u;
    const size_t off_gc_g = align256((size_t)nc * 21u * 4u);
    const size_t off_p_sh = off_gc_g + align256((size_t)nc * 6u * 4u);
    const size_t off_dc_sh = off_p_sh + align256((size_t)nc * 6u * 4u);
    const size_t off_q_g = off_dc_sh + align256((size_t)nc * 6u * 4u);
    const size_t off_cost_g = off_q_g + align256((size_t)nc * 6u * 4u);
    const size_t off_pred_g = off_cost_g + align256((size_t)cost_g_slots * 8u);
    uint8_t *het0_p = (uint8_t *)sc->_sh[SLAM_SC_SH_HET0].contents;
    float *u_gpu_p = (float *)(het0_p + off_u_g);
    float *gc_gpu_p = (float *)(het0_p + off_gc_g);
    float *p_sh_p = (float *)(het0_p + off_p_sh);
    float *dc_sh_p = (float *)(het0_p + off_dc_sh);
    float *q_gpu_p = (float *)(het0_p + off_q_g);
    float *cost_g_p = (float *)(het0_p + off_cost_g);
    float *pred_g_p = (float *)(het0_p + off_pred_g);

    const size_t off_poses_tr = 0u;
    const size_t off_pts_tr = align256((size_t)nc * 12u * 4u);
    uint8_t *het3_p = (uint8_t *)sc->_sh[SLAM_SC_SH_HET3].contents;
    float *poses_tr_p = (float *)(het3_p + off_poses_tr);
    float *pts_tr_p = (float *)(het3_p + off_pts_tr);
    id<MTLBuffer> het1_b = sc->_sh[SLAM_SC_SH_HET1];
    const float *g_p_gpu = (const float *)het1_b.contents;

    memcpy(poses_out_p, poses_in_p, (size_t)nc * 12u * sizeof(float));
    memcpy(pts_out_p, pts_in_p, (size_t)np * 3u * sizeof(float));

    // Overlapped GPU CSR build [0, g_pts) directly on ocb/opb/uvb (zero copy!)
    // + 10-core parallel CPU Point-CSR build [g_pts, n_pts)!
    const float md = desc->min_depth > 0.0f ? desc->min_depth : 1e-4f;
    gpu_ba_p bp = {nc, g_pts, no, nf, (uint32_t)desc->loss, 0u,
                   g_red_obs, np, nc, g_pt_groups, nc, 0u,
                   desc->intr.fx, desc->intr.fy, desc->intr.cx, desc->intr.cy,
                   desc->intr.k1, desc->intr.k2, desc->intr.p1, desc->intr.p2,
                   desc->huber_delta, md, 1e-3f, 1e-7f, 1e7f, 1e-6f, 1e-6f, 1e-6f};
    id<MTLBuffer> st_b = sc->_sh[SLAM_SC_SH_STATE];
    id<MTLBuffer> het0_b = sc->_sh[SLAM_SC_SH_HET0];
    id<MTLBuffer> het3_b = sc->_sh[SLAM_SC_SH_HET3];
    const size_t err_off = offsetof(gpu_ba_state, err_flags);
    const size_t terr_off = offsetof(gpu_ba_state, trial_err);
    slam_gpu_cache *c = lazy_cache_get(ctx);

    double gpu_ns_acc = 0.0;
    uint32_t c_obs = 0u;
    {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:c->ba_init_state];
        [enc setBuffer:st_b offset:0u atIndex:0];
        [enc setBytes:&bp length:sizeof bp atIndex:1];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        encode_zero_u32(enc, c, sc->_priv[SLAM_SC_PRIV_4], 0u, nc);
        encode_zero_u32(enc, c, sc->_priv[SLAM_SC_PRIV_9], 0u, g_pts);
        [enc setComputePipelineState:c->ba_count_csr];
        [enc setBuffer:ocb offset:0u atIndex:0];
        [enc setBuffer:opb offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_4] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_9] offset:0u atIndex:3];
        [enc setBuffer:st_b offset:err_off atIndex:4];
        [enc setBytes:&bp length:sizeof bp atIndex:5];
        [enc dispatchThreads:MTLSizeMake(no, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(no < 256u ? no : 256u, 1u, 1u)];
        encode_prefix_scan(enc, c, sc->_priv[SLAM_SC_PRIV_4],
                           sc->_priv[SLAM_SC_PRIV_3], sc->_priv[SLAM_SC_PRIV_4],
                           sc->_priv[SLAM_SC_PRIV_25],
                           sc->_priv[SLAM_SC_PRIV_22], nc);
        encode_prefix_scan(enc, c, sc->_priv[SLAM_SC_PRIV_9],
                           sc->_priv[SLAM_SC_PRIV_8], sc->_priv[SLAM_SC_PRIV_9],
                           sc->_priv[SLAM_SC_PRIV_25],
                           sc->_priv[SLAM_SC_PRIV_22], g_pts);
        [enc setComputePipelineState:c->ba_scatter_csr];
        [enc setBuffer:ocb offset:0u atIndex:0];
        [enc setBuffer:opb offset:0u atIndex:1];
        [enc setBuffer:uvb offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_4] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_9] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_6] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_7] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:8];
        [enc setBuffer:st_b offset:0u atIndex:9];
        [enc setBytes:&bp length:sizeof bp atIndex:10];
        [enc dispatchThreads:MTLSizeMake(no, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(no < 256u ? no : 256u, 1u, 1u)];
        [enc endEncoding];
        uint64_t sig = 0ull;
        if (info == NULL) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];

        bm_status cst = bm_cpu_slam_ba_build_pt_csr_f32(
            nc, np, no, g_pts, oc_p, op_p, uv_p, c_pt_off, c_pt_cur, c_obs_cam,
            c_obs_uv, &c_obs, threads);

        bm_status gst = BM_OK;
        if (info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
            else {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs && gs > 0.0) gpu_ns_acc += (ge - gs) * 1e9;
            }
        } else {
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError)
                gst = BM_ERR_GPU;
        }
        if (gst != BM_OK) return gst;
        if (cst != BM_OK) return cst;
        if ((((gpu_ba_state *)st_b.contents)->err_flags & 2u) != 0u)
            return BM_ERR_RANGE;
    }
    if (c_obs == no) {
        *fallback_out = 1; // all observations belong to CPU slice
        return BM_ERR_EMPTY;
    }
    if (c_obs == 0u) {
        *fallback_out = 2; // all observations belong to GPU slice
        return BM_ERR_EMPTY;
    }

    const uint32_t max_lm = desc->max_lm_iters > 0u ? desc->max_lm_iters : 10u;
    const uint32_t max_pcg =
        desc->max_pcg_iters > 0u ? desc->max_pcg_iters : 32u;
    float lambda = desc->lambda_init > 0.0f ? desc->lambda_init : 1e-3f;
    const float lmin = desc->lambda_min > 0.0f ? desc->lambda_min : 1e-7f;
    const float lmax = desc->lambda_max > 0.0f ? desc->lambda_max : 1e7f;
    const double pcg_rtol = desc->pcg_rtol > 0.0f ? (double)desc->pcg_rtol : 1e-3;
    const double cost_rtol =
        desc->cost_rtol > 0.0f ? (double)desc->cost_rtol : 1e-6;
    const double grad_tol =
        desc->grad_tol > 0.0f ? (double)desc->grad_tol : 1e-6;
    const int fixed_it =
        (((desc->flags | (params != NULL ? params->flags : 0u)) &
          BM_SLAM_BA_FIXED_ITERS) != 0u);
    float nu = 2.0f;
    double cost_cur = 0.0, cost_init = 0.0;
    uint32_t lm_iters = 0u, lm_acc = 0u, pcg_tot = 0u;
    int converged = 0, need_lin = 1;
    static const int kDiag6[6] = {0, 6, 11, 15, 18, 20};
    bm_status ret_st = BM_OK;
    uint64_t tot_cpu_ns = 0ull, tot_gpu_wall_ns = 0ull;
    uint32_t n_early = 0u, n_stages = 0u;

    for (uint32_t it = 0u; it < max_lm; it++) {
        if (need_lin) {
            // Concurrent Linearization: GPU on [0, g_pts) + CPU on [g_pts, n_pts)!
            gpu_ba_state *st_p = (gpu_ba_state *)st_b.contents;
            st_p->err_flags = 0u;
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (cb == nil || enc == nil) { ret_st = BM_ERR_METAL; break; }
            [enc setComputePipelineState:c->ba_lin_cam];
            [enc setBuffer:pout offset:0u atIndex:0];
            [enc setBuffer:xout offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_3] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_6] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_7] offset:0u atIndex:5];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:6];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:7];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_2] offset:0u atIndex:8];
            [enc setBuffer:het0_b offset:off_u_g atIndex:9];
            [enc setBuffer:het0_b offset:off_gc_g atIndex:10];
            [enc setBuffer:het0_b offset:off_cost_g atIndex:11];
            [enc setBuffer:st_b offset:err_off atIndex:12];
            [enc setBytes:&bp length:sizeof bp atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(nc, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SLAM_BA_CAM_TG, 1u, 1u)];

            [enc setComputePipelineState:c->ba_lin_pt];
            [enc setBuffer:pout offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_8] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_2] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:5];
            [enc setBuffer:het1_b offset:0u atIndex:6];
            [enc setBytes:&bp length:sizeof bp atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(g_pt_groups, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SLAM_BA_PT_TG, 1u, 1u)];
            [enc endEncoding];

            uint64_t sig = 0ull;
            if (info == NULL) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t t0 = bm_cpu_now_ns();
            [cb commit];

            double cpu_cost = 0.0;
            bm_status cst = bm_cpu_slam_ba_lin_pts_f32(
                desc, poses_out_p, pts_out_p + (size_t)g_pts * 3u, c_pt_off,
                c_obs_cam, c_obs_uv, 0u, c_pts, c_obs_jac, u_cpu, gc_cpu,
                c_v_blk, c_g_p, &cpu_cost, threads);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t0;

            int gpu_early = 0;
            bm_status gst = BM_OK;
            if (info != NULL) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    if (ge > gs && gs > 0.0) gpu_ns_acc += (ge - gs) * 1e9;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError)
                    gst = BM_ERR_GPU;
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t0;
            tot_cpu_ns += cpu_dur;
            tot_gpu_wall_ns += gpu_wall;
            if (gpu_early) n_early++;
            n_stages++;
            if (gst != BM_OK) { ret_st = gst; break; }
            const uint32_t gef = st_p->err_flags;
            if ((gef & 1u) != 0u || cst == BM_ERR_NONFINITE) {
                ret_st = BM_ERR_NONFINITE; break;
            }
            if ((gef & 2u) != 0u || cst == BM_ERR_RANGE) {
                ret_st = BM_ERR_RANGE; break;
            }
            if (cst != BM_OK) { ret_st = cst; break; }
            double gpu_cost = 0.0;
            for (uint32_t i = 0u; i < nc; i++) {
                gpu_cost += (double)cost_g_p[2u * i] + (double)cost_g_p[2u * i + 1u];
            }
            cost_cur = gpu_cost + cpu_cost;
            if (it == 0u) cost_init = cost_cur;
            for (size_t i = 0u; i < (size_t)nc * 21u; i++)
                u_tot[i] = u_gpu_p[i] + u_cpu[i];
            for (size_t i = 0u; i < (size_t)nc * 6u; i++)
                gc_tot[i] = gc_gpu_p[i] + gc_cpu[i];
            need_lin = 0;
            if (!fixed_it) {
                double ginf = 0.0;
                for (size_t i = (size_t)nf * 6u; i < (size_t)nc * 6u; i++) {
                    double a = fabs((double)gc_tot[i]);
                    if (a > ginf) ginf = a;
                }
                for (size_t i = 0u; i < (size_t)g_pts * 3u; i++) {
                    double a = fabs((double)g_p_gpu[i]);
                    if (a > ginf) ginf = a;
                }
                for (size_t i = 0u; i < (size_t)c_pts * 3u; i++) {
                    double a = fabs((double)c_g_p[i]);
                    if (a > ginf) ginf = a;
                }
                if (ginf <= grad_tol) {
                    converged = 1; break;
                }
            }
        }
        lm_iters++;

        // Concurrent Damping & Reduced RHS b_s = g_c - W_g V_g^{-1} g_pg - W_c V_c^{-1} g_pc
        ((gpu_ba_state *)st_b.contents)->lambda = lambda;
        {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (cb == nil || enc == nil) { ret_st = BM_ERR_METAL; break; }
            [enc setComputePipelineState:c->ba_damp_pt];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:0];
            [enc setBuffer:het1_b offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&bp length:sizeof bp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(g_pt_groups, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SLAM_BA_PT_TG, 1u, 1u)];
            [enc setComputePipelineState:c->ba_w_vp_only];
            [enc setBuffer:pout offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_3] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:4];
            [enc setBuffer:het0_b offset:off_q_g atIndex:5];
            [enc setBytes:&bp length:sizeof bp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(nc, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SLAM_BA_CAM_TG, 1u, 1u)];
            [enc endEncoding];
            uint64_t sig = 0ull;
            if (info == NULL) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            for (uint32_t ci = 0u; ci < nc; ci++) {
                float *ud = ud_tot + (size_t)ci * 21u;
                float *mi = m_inv + (size_t)ci * 21u;
                if (ci < nf) {
                    memset(ud, 0, 21u * sizeof(float));
                    memset(mi, 0, 21u * sizeof(float));
                    memset(b_s + (size_t)ci * 6u, 0, 6u * sizeof(float));
                } else {
                    const float *ub = u_tot + (size_t)ci * 21u;
                    memcpy(ud, ub, 21u * sizeof(float));
                    for (int d = 0; d < 6; d++) {
                        const int di = kDiag6[d];
                        ud[di] += lambda * fmaxf(ub[di], 1e-6f);
                    }
                    h_chol6_inv(ud, mi);
                    memcpy(b_s + (size_t)ci * 6u, gc_tot + (size_t)ci * 6u,
                           6u * sizeof(float));
                }
            }
            bm_status cst = bm_cpu_slam_ba_pt_op_f32(
                0u, nc, nf, 0u, c_pts, lambda, poses_out_p,
                pts_out_p + (size_t)g_pts * 3u, c_pt_off, c_obs_cam, c_obs_jac,
                c_v_blk, c_v_inv, c_g_p, NULL, b_s, NULL, NULL, threads);

            bm_status gst = BM_OK;
            if (info != NULL) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    if (ge > gs && gs > 0.0) gpu_ns_acc += (ge - gs) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError)
                    gst = BM_ERR_GPU;
            }
            if (gst != BM_OK) { ret_st = gst; break; }
            if (cst != BM_OK) { ret_st = cst; break; }
            for (size_t i = (size_t)nf * 6u; i < (size_t)nc * 6u; i++) {
                b_s[i] -= q_gpu_p[i];
            }
        }

        // Concurrent Schur-Complement Block-Jacobi PCG!
        const size_t n6 = (size_t)nc * 6u;
        memset(dc_sh_p, 0, n6 * sizeof(float));
        memcpy(r_v, b_s, n6 * sizeof(float));
        double b2 = 0.0, rz = 0.0;
        for (uint32_t ci = 0u; ci < nc; ci++) {
            if (ci < nf) {
                memset(z_v + (size_t)ci * 6u, 0, 6u * sizeof(float));
                memset(p_sh_p + (size_t)ci * 6u, 0, 6u * sizeof(float));
                continue;
            }
            const float *rc = r_v + (size_t)ci * 6u;
            float *zc = z_v + (size_t)ci * 6u;
            h_sym6_mv(m_inv + (size_t)ci * 21u, rc, zc);
            memcpy(p_sh_p + (size_t)ci * 6u, zc, 6u * sizeof(float));
            for (int d = 0; d < 6; d++) {
                b2 += (double)rc[d] * (double)rc[d];
                rz += (double)rc[d] * (double)zc[d];
            }
        }
        const double tol2 = pcg_rtol * pcg_rtol * b2;
        if (b2 > 0.0 && isfinite(rz) && rz > 0.0) {
            for (uint32_t pit = 0u; pit < max_pcg; pit++) {
                pcg_tot++;
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) { ret_st = BM_ERR_METAL; break; }
                [enc setComputePipelineState:c->ba_schur_pt];
                [enc setBuffer:pout offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_8] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:3];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:4];
                [enc setBuffer:het0_b offset:off_p_sh atIndex:5];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:6];
                [enc setBytes:&bp length:sizeof bp atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(g_pt_groups, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(SLAM_BA_PT_TG, 1u, 1u)];
                [enc setComputePipelineState:c->ba_w_vp_only];
                [enc setBuffer:pout offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_3] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_5] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_0] offset:0u atIndex:3];
                [enc setBuffer:sc->_priv[SLAM_SC_PRIV_18] offset:0u atIndex:4];
                [enc setBuffer:het0_b offset:off_q_g atIndex:5];
                [enc setBytes:&bp length:sizeof bp atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(nc, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(SLAM_BA_CAM_TG, 1u, 1u)];
                [enc endEncoding];
                uint64_t sig = 0ull;
                if (info == NULL) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t pt0 = bm_cpu_now_ns();
                [cb commit];

                for (uint32_t ci = 0u; ci < nc; ci++) {
                    float *qc = q_cpu + (size_t)ci * 6u;
                    if (ci < nf) memset(qc, 0, 6u * sizeof(float));
                    else h_sym6_mv(ud_tot + (size_t)ci * 21u,
                                   p_sh_p + (size_t)ci * 6u, qc);
                }
                bm_status cst = bm_cpu_slam_ba_pt_op_f32(
                    1u, nc, nf, 0u, c_pts, lambda, poses_out_p,
                    pts_out_p + (size_t)g_pts * 3u, c_pt_off, c_obs_cam,
                    c_obs_jac, c_v_blk, c_v_inv, c_g_p, p_sh_p, q_cpu, NULL,
                    NULL, threads);
                const uint64_t p_cpu = bm_cpu_now_ns() - pt0;

                int p_early = 0;
                bm_status gst = BM_OK;
                if (info != NULL) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                    else {
                        const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        if (ge > gs && gs > 0.0) gpu_ns_acc += (ge - gs) * 1e9;
                    }
                } else {
                    p_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError)
                        gst = BM_ERR_GPU;
                }
                tot_cpu_ns += p_cpu;
                tot_gpu_wall_ns += (bm_cpu_now_ns() - pt0);
                if (p_early) n_early++;
                n_stages++;
                if (gst != BM_OK) { ret_st = gst; break; }
                if (cst != BM_OK) { ret_st = cst; break; }

                double pq = 0.0;
                for (size_t i = (size_t)nf * 6u; i < n6; i++) {
                    q_cpu[i] -= q_gpu_p[i];
                    pq += (double)p_sh_p[i] * (double)q_cpu[i];
                }
                if (!isfinite(pq) || pq <= 0.0) break;
                const float alpha = (float)(rz / pq);
                if (!isfinite(alpha)) break;
                double r2 = 0.0, rz_new = 0.0;
                for (uint32_t ci = nf; ci < nc; ci++) {
                    float *dcc = dc_sh_p + (size_t)ci * 6u;
                    float *rc = r_v + (size_t)ci * 6u;
                    const float *pc = p_sh_p + (size_t)ci * 6u;
                    const float *qc = q_cpu + (size_t)ci * 6u;
                    for (int d = 0; d < 6; d++) {
                        dcc[d] += alpha * pc[d];
                        rc[d] -= alpha * qc[d];
                        r2 += (double)rc[d] * (double)rc[d];
                    }
                    float *zc = z_v + (size_t)ci * 6u;
                    h_sym6_mv(m_inv + (size_t)ci * 21u, rc, zc);
                    for (int d = 0; d < 6; d++)
                        rz_new += (double)rc[d] * (double)zc[d];
                }
                if (!isfinite(r2) || r2 <= tol2 || !isfinite(rz_new) ||
                    rz_new <= 0.0) {
                    break;
                }
                const float beta = (float)(rz_new / rz);
                for (size_t i = (size_t)nf * 6u; i < n6; i++) {
                    p_sh_p[i] = z_v[i] + beta * p_sh_p[i];
                }
                rz = rz_new;
            }
        }
        if (ret_st != BM_OK) break;

        // Retract cameras on CPU (< 20 us), then concurrent GPU+CPU Backsub + Trial Cost!
        double pred_c = 0.0;
        for (uint32_t ci = 0u; ci < nc; ci++) {
            float *pt = poses_tr_p + (size_t)ci * 12u;
            const float *po = poses_out_p + (size_t)ci * 12u;
            if (ci < nf) {
                memcpy(pt, po, 12u * sizeof(float));
                continue;
            }
            const float *dcc = dc_sh_p + (size_t)ci * 6u;
            const float *gc = gc_tot + (size_t)ci * 6u;
            const float *rc = r_v + (size_t)ci * 6u;
            const float *ub = u_tot + (size_t)ci * 21u;
            for (int d = 0; d < 6; d++) {
                const float da = lambda * fmaxf(ub[kDiag6[d]], 1e-6f);
                pred_c += 0.5 * (double)dcc[d] *
                          (double)(gc[d] + da * dcc[d] + rc[d]);
            }
            float dT[12];
            bm_slam_se3_exp_f32(dcc, dT);
            bm_slam_se3_compose_f32(dT, po, pt);
        }

        gpu_ba_state *st_p = (gpu_ba_state *)st_b.contents;
        st_p->trial_err = 0u;
        st_p->lambda = lambda;
        {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (cb == nil || enc == nil) { ret_st = BM_ERR_METAL; break; }
            // GPU back-substitutes [0, g_pts) directly into pts_tr[0..g_pts)
            // (128B cache-line disjoint from CPU's pts_tr[g_pts..n_pts)!)
            [enc setComputePipelineState:c->ba_backsub_pt];
            [enc setBuffer:pout offset:0u atIndex:0];
            [enc setBuffer:xout offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_8] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_10] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_1] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_15] offset:0u atIndex:5];
            [enc setBuffer:sc->_priv[SLAM_SC_PRIV_16] offset:0u atIndex:6];
            [enc setBuffer:het1_b offset:0u atIndex:7];
            [enc setBuffer:het0_b offset:off_dc_sh atIndex:8];
            [enc setBuffer:het3_b offset:off_pts_tr atIndex:9];
            [enc setBuffer:het0_b offset:off_pred_g atIndex:10];
            [enc setBuffer:st_b offset:0u atIndex:11];
            [enc setBytes:&bp length:sizeof bp atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(g_pt_groups, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SLAM_BA_PT_TG, 1u, 1u)];

            [enc setComputePipelineState:c->ba_trial_cost];
            [enc setBuffer:het3_b offset:off_poses_tr atIndex:0];
            [enc setBuffer:het3_b offset:off_pts_tr atIndex:1];
            [enc setBuffer:ocb offset:0u atIndex:2];
            [enc setBuffer:opb offset:0u atIndex:3];
            [enc setBuffer:uvb offset:0u atIndex:4];
            [enc setBuffer:het0_b offset:off_cost_g atIndex:5];
            [enc setBuffer:st_b offset:terr_off atIndex:6];
            [enc setBytes:&bp length:sizeof bp atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(g_red_obs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SLAM_RED_TG, 1u, 1u)];
            [enc endEncoding];
            uint64_t sig = 0ull;
            if (info == NULL) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            double pred_p_cpu = 0.0, cpu_cost_tr = 0.0;
            bm_status cst1 = bm_cpu_slam_ba_pt_op_f32(
                2u, nc, nf, 0u, c_pts, lambda, poses_out_p,
                pts_out_p + (size_t)g_pts * 3u, c_pt_off, c_obs_cam, c_obs_jac,
                c_v_blk, c_v_inv, c_g_p, dc_sh_p, NULL,
                pts_tr_p + (size_t)g_pts * 3u, &pred_p_cpu, threads);
            bm_status cst2 =
                cst1 == BM_OK
                    ? bm_cpu_slam_ba_cost_pts_f32(
                          desc, poses_tr_p, pts_tr_p + (size_t)g_pts * 3u,
                          c_pt_off, c_obs_cam, c_obs_uv, 0u, c_pts,
                          &cpu_cost_tr, threads)
                    : cst1;

            bm_status gst = BM_OK;
            if (info != NULL) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    if (ge > gs && gs > 0.0) gpu_ns_acc += (ge - gs) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError)
                    gst = BM_ERR_GPU;
            }
            if (gst != BM_OK) { ret_st = gst; break; }

            double gpu_cost_tr = 0.0, pred_p_gpu = 0.0;
            for (uint32_t i = 0u; i < g_red_obs; i++) {
                gpu_cost_tr +=
                    (double)cost_g_p[2u * i] + (double)cost_g_p[2u * i + 1u];
            }
            for (uint32_t i = 0u; i < g_pt_groups; i++) {
                pred_p_gpu +=
                    (double)pred_g_p[2u * i] + (double)pred_g_p[2u * i + 1u];
            }
            const double cost_tr = gpu_cost_tr + cpu_cost_tr;
            const double pred_red = pred_c + pred_p_gpu + pred_p_cpu;
            int accept = 0;
            double rho_lm = -1.0;
            if (st_p->trial_err == 0u && cst2 == BM_OK && isfinite(cost_tr) &&
                pred_red > 0.0 && cost_tr <= cost_cur) {
                rho_lm = (cost_cur - cost_tr) / pred_red;
                if (rho_lm > 0.0) accept = 1;
            }
            if (accept) {
                const double rel_dec = (cost_cur - cost_tr) / (cost_cur + 1e-12);
                memcpy(poses_out_p, poses_tr_p, (size_t)nc * 12u * sizeof(float));
                memcpy(pts_out_p, pts_tr_p, (size_t)np * 3u * sizeof(float));
                cost_cur = cost_tr;
                lm_acc++;
                need_lin = 1;
                const double t = 2.0 * fmin(rho_lm, 1.0) - 1.0;
                const double fac = fmax(1.0 / 3.0, 1.0 - t * t * t);
                lambda = fmaxf(lmin, (float)((double)lambda * fac));
                nu = 2.0f;
                if (!fixed_it && rel_dec <= cost_rtol) {
                    converged = 1; break;
                }
            } else {
                const double nl = (double)lambda * (double)nu;
                nu = fminf(nu * 2.0f, 1e6f);
                if (nl > (double)lmax) {
                    lambda = lmax;
                    if (!fixed_it) break;
                } else {
                    lambda = (float)nl;
                }
            }
        }
    }

    if (ret_st == BM_OK && n_stages > 0u) {
        const int mostly_early = (n_early * 2u >= n_stages) ? 1 : 0;
        hetero_record(ctx, SLAM_OP_BA, key, (double)g_pts, (double)c_pts, 0ull,
                      nil, tot_cpu_ns, tot_gpu_wall_ns, 0, mostly_early);
    }

    if (ret_st == BM_OK && info != NULL) {
        info->cost_init = cost_init;
        info->cost_final = cost_cur;
        info->final_lambda = (double)lambda;
        info->lm_iters = lm_iters;
        info->lm_accepted = lm_acc;
        info->pcg_iters = pcg_tot;
        info->converged = converged;
        info->gpu_ns = gpu_ns_acc;
    }
    return ret_st;
}

bm_status bm_gpu_slam_ba_lm_f32(
    bm_gpu_slam *ctx, const bm_slam_ba_desc *desc, void *poses_in_buf,
    void *points_in_buf, void *obs_cam_buf, void *obs_pt_buf, void *obs_uv_buf,
    void *poses_out_buf, void *points_out_buf, const bm_slam_params *params,
    bm_slam_ba_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_slam_ba_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_slam_params_check(params, BM_SLAM_BA_FIXED_ITERS);
    if (st != BM_OK) return st;
    if (info != NULL) memset(info, 0, sizeof *info);

    @autoreleasepool {
        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)poses_in_buf;
        id<MTLBuffer> xin = (__bridge id<MTLBuffer>)points_in_buf;
        id<MTLBuffer> ocb = (__bridge id<MTLBuffer>)obs_cam_buf;
        id<MTLBuffer> opb = (__bridge id<MTLBuffer>)obs_pt_buf;
        id<MTLBuffer> uvb = (__bridge id<MTLBuffer>)obs_uv_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)poses_out_buf;
        id<MTLBuffer> xout = (__bridge id<MTLBuffer>)points_out_buf;

        const size_t p_bytes = (size_t)desc->n_cams * 12u * 4u;
        const size_t x_bytes = (size_t)desc->n_pts * 3u * 4u;
        const size_t idx_bytes = (size_t)desc->n_obs * 4u;
        const size_t uv_bytes = (size_t)desc->n_obs * 2u * 4u;

        if (!check_range4(pin, 0u, p_bytes) ||
            !check_range4(xin, 0u, x_bytes) ||
            !check_range4(ocb, 0u, idx_bytes) ||
            !check_range4(opb, 0u, idx_bytes) ||
            !check_range4(uvb, 0u, uv_bytes) ||
            !check_range4(pout, 0u, p_bytes) ||
            !check_range4(xout, 0u, x_bytes)) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[2] = {{pout, 0u, p_bytes}, {xout, 0u, x_bytes}};
        const mtl_range ins[5] = {
            {pin, 0u, p_bytes}, {xin, 0u, x_bytes}, {ocb, 0u, idx_bytes},
            {opb, 0u, idx_bytes}, {uvb, 0u, uv_bytes},
        };
        if (check_mtl_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(pin) || is_private_buf(xin) || is_private_buf(ocb) ||
            is_private_buf(opb) || is_private_buf(uvb) ||
            is_private_buf(pout) || is_private_buf(xout);

        if ((ctx->mode == BM_SLAM_CPU || ctx->mode == BM_SLAM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_slam_mode eff =
            resolve_mode(ctx->mode, any_priv, (uint64_t)desc->n_obs, 4096ull);
        if (eff == BM_SLAM_CPU) {
            return bm_cpu_slam_ba_lm_f32(
                desc, (const float *)pin.contents, (const float *)xin.contents,
                (const uint32_t *)ocb.contents, (const uint32_t *)opb.contents,
                (const float *)uvb.contents, (float *)pout.contents,
                (float *)xout.contents, params, info);
        }

        st = check_ba_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_SLAM_HETERO) {
            const uint64_t key =
                mix_key(desc->n_cams, desc->n_pts, desc->n_obs, desc->loss);
            const double frac = hetero_choose_frac(
                ctx, SLAM_OP_BA, key, (double)desc->n_pts, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_slam_ba_lm_f32(
                    desc, (const float *)pin.contents,
                    (const float *)xin.contents,
                    (const uint32_t *)ocb.contents,
                    (const uint32_t *)opb.contents,
                    (const float *)uvb.contents, (float *)pout.contents,
                    (float *)xout.contents, params, info);
            }
            const uint64_t step = cacheline_step_u64(3u * 4u); // 32 points = 384B
            const uint32_t g_pts = plan_hetero_split(desc->n_pts, step, frac);
            if (g_pts > 0u && g_pts < desc->n_pts &&
                (ctx->user_split_frac > 0.0f || desc->n_obs >= 1500000u)) {
                int fallback = 0;
                bm_status hst = ba_lm_hetero_locked(
                    ctx, desc, pin, xin, ocb, opb, uvb, pout, xout, params,
                    info, g_pts, key, &fallback);
                if (fallback == 1) {
                    pthread_mutex_unlock(&ctx->lock);
                    return bm_cpu_slam_ba_lm_f32(
                        desc, (const float *)pin.contents,
                        (const float *)xin.contents,
                        (const uint32_t *)ocb.contents,
                        (const uint32_t *)opb.contents,
                        (const float *)uvb.contents, (float *)pout.contents,
                        (float *)xout.contents, params, info);
                }
                if (fallback == 0) {
                    pthread_mutex_unlock(&ctx->lock);
                    return hst;
                }
            }
        }

        BmSlamScratch *sc = ctx->sync_scratch;
        if (!alloc_ba_scratch(sc, ctx->dev, desc->n_cams, desc->n_pts,
                              desc->n_obs)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_ba_core(enc, lazy_cache_get(ctx), sc, desc,
                       params != NULL ? params->flags : 0u, pin, 0u, xin, 0u,
                       ocb, 0u, opb, 0u, uvb, 0u, pout, 0u, xout, 0u, nil, 0u,
                       0);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gns : NULL);
        gpu_ba_state snap;
        memset(&snap, 0, sizeof snap);
        if (st == BM_OK) {
            memcpy(&snap, sc->_sh[SLAM_SC_SH_STATE].contents, sizeof snap);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if ((snap.err_flags & 1u) != 0u) return BM_ERR_NONFINITE;
        if ((snap.err_flags & 2u) != 0u) return BM_ERR_RANGE;
        if (info != NULL) {
            info->cost_init = (double)snap.cost_init_hi + (double)snap.cost_init_lo;
            info->cost_final = (double)snap.cost_cur_hi + (double)snap.cost_cur_lo;
            info->final_lambda = (double)snap.lambda;
            info->lm_iters = snap.lm_iters;
            info->lm_accepted = snap.lm_accepted;
            info->pcg_iters = snap.pcg_total_iters;
            info->converged = (snap.lm_converged == 1u) ? 1 : 0;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_slam_pgo_lm_f32(
    bm_gpu_slam *ctx, const bm_slam_pgo_desc *desc, void *poses_in_buf,
    void *edge_i_buf, void *edge_j_buf, void *edge_meas_buf,
    void *edge_info_buf, void *poses_out_buf, const bm_slam_params *params,
    bm_slam_pgo_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_slam_pgo_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_slam_params_check(params, BM_SLAM_PGO_FIXED_ITERS);
    if (st != BM_OK) return st;
    if (info != NULL) memset(info, 0, sizeof *info);

    @autoreleasepool {
        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)poses_in_buf;
        id<MTLBuffer> eib = (__bridge id<MTLBuffer>)edge_i_buf;
        id<MTLBuffer> ejb = (__bridge id<MTLBuffer>)edge_j_buf;
        id<MTLBuffer> emb = (__bridge id<MTLBuffer>)edge_meas_buf;
        id<MTLBuffer> infb = (__bridge id<MTLBuffer>)edge_info_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)poses_out_buf;

        const size_t p_bytes = (size_t)desc->n_poses * 12u * 4u;
        const size_t idx_bytes = (size_t)desc->n_edges * 4u;
        const size_t em_bytes = (size_t)desc->n_edges * 12u * 4u;
        const size_t inf_bytes = (size_t)desc->n_edges * 21u * 4u;

        if (!check_range4(pin, 0u, p_bytes) ||
            !check_range4(eib, 0u, idx_bytes) ||
            !check_range4(ejb, 0u, idx_bytes) ||
            !check_range4(emb, 0u, em_bytes) ||
            (infb != nil && !check_range4(infb, 0u, inf_bytes)) ||
            !check_range4(pout, 0u, p_bytes)) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[1] = {{pout, 0u, p_bytes}};
        const mtl_range ins[5] = {
            {pin, 0u, p_bytes}, {eib, 0u, idx_bytes}, {ejb, 0u, idx_bytes},
            {emb, 0u, em_bytes}, {infb, 0u, infb != nil ? inf_bytes : 0u},
        };
        if (check_mtl_overlaps(outs, 1u, ins, 5u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(pin) || is_private_buf(eib) || is_private_buf(ejb) ||
            is_private_buf(emb) || is_private_buf(infb) || is_private_buf(pout);

        if ((ctx->mode == BM_SLAM_CPU || ctx->mode == BM_SLAM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_slam_mode eff =
            resolve_mode(ctx->mode, any_priv, (uint64_t)desc->n_edges, 256ull);
        if (eff == BM_SLAM_CPU) {
            return bm_cpu_slam_pgo_lm_f32(
                desc, (const float *)pin.contents,
                (const uint32_t *)eib.contents, (const uint32_t *)ejb.contents,
                (const float *)emb.contents,
                infb != nil ? (const float *)infb.contents : NULL,
                (float *)pout.contents, params, info);
        }

        st = check_pgo_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmSlamScratch *sc = ctx->sync_scratch;
        if (!alloc_pgo_scratch(sc, ctx->dev, desc->n_poses, desc->n_edges)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_pgo_core(enc, lazy_cache_get(ctx), sc, desc,
                        params != NULL ? params->flags : 0u, pin, 0u, eib, 0u,
                        ejb, 0u, emb, 0u, infb, 0u, pout, 0u, nil, 0u, 0);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gns : NULL);
        gpu_pgo_state snap;
        memset(&snap, 0, sizeof snap);
        if (st == BM_OK) {
            memcpy(&snap, sc->_sh[SLAM_SC_SH_STATE].contents, sizeof snap);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if ((snap.err_flags & 1u) != 0u) return BM_ERR_NONFINITE;
        if ((snap.err_flags & 2u) != 0u) return BM_ERR_RANGE;
        if (info != NULL) {
            info->cost_init = (double)snap.cost_init_hi + (double)snap.cost_init_lo;
            info->cost_final = (double)snap.cost_cur_hi + (double)snap.cost_cur_lo;
            info->final_lambda = (double)snap.lambda;
            info->lm_iters = snap.lm_iters;
            info->lm_accepted = snap.lm_accepted;
            info->pcg_iters = snap.pcg_total_iters;
            info->converged = (snap.lm_converged == 1u) ? 1 : 0;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}
