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
#include <time.h>

#include <baremetal/timing.h>
#include <baremetal/vision.h>

// Hidden CPU range-sliced helpers from src/cpu_vision.c for unified-memory HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_lk_track_pyr_range_f32(
    const bm_vision_lk_desc *desc,
    const float *const pyr0[BM_VISION_MAX_PYR_LEVELS],
    const float *const pyr1[BM_VISION_MAX_PYR_LEVELS], const float *pts0,
    const float *pts1_init, uint32_t p_start, uint32_t p_end, float *pts1_out,
    uint32_t *status_out, float *err_out, uint32_t *tracked_out,
    double *err_sum_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_flow_tvl1_batch_range_f32(
    const bm_vision_flow_tvl1_desc *desc, const float *img0, const float *img1,
    uint32_t b_start, uint32_t b_end, float *flow_u_out, float *flow_v_out,
    double *mag_sum_out, double *max_mag_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_stereo_sgm_batch_range_f32(
    const bm_vision_stereo_sgm_desc *desc, const float *img_left,
    const float *img_right, uint32_t b_start, uint32_t b_end, float *disp_out,
    uint32_t *valid_out, double *disp_sum_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_ransac_hyp_range_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    int is_fundamental, uint32_t h_start, uint32_t h_end, int *valid_out,
    uint32_t *best_inl_out, float *best_cost_out, uint32_t *best_hyp_out,
    float best_model_out[9], uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_ransac_homography_lm_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    const float h_init[9], float h_out[9], uint32_t *inlier_mask_out,
    uint32_t *n_inliers_out, uint32_t *lm_iters_out, double *refined_cost_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_vision_ransac_fundamental_lm_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    const float f_init[9], float f_out[9], uint32_t *inlier_mask_out,
    uint32_t *n_inliers_out, uint32_t *lm_iters_out, double *refined_cost_out);

#define VISION_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define VISION_HETERO_CAL_CALLS 6u
#define VISION_HETERO_RATE_WEIGHT 0.25
#define VISION_HETERO_SNAP_RATIO 1.35
#define VISION_HETERO_OH_CAP_NS 250000ull
#define VISION_HETERO_MIN_FRAC 0.10
#define VISION_HETERO_MAX_FRAC 0.96
#define VISION_HETERO_HYSTERESIS 0.015
#define VISION_RED_TG 256u
#define VISION_MAX_RED_GROUPS 1024u
#define VISION_DEFAULT_LM_LAMBDA 1e-3f

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_vision_mode m)
{
    return m >= BM_VISION_AUTO && m <= BM_VISION_HETERO;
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
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mtl_range *outs, size_t n_outs,
                              const mtl_range *ins, size_t n_ins)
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

static inline uint32_t red_groups_for(uint32_t n)
{
    uint32_t g = (n + VISION_RED_TG * 4u - 1u) / (VISION_RED_TG * 4u);
    if (g < 1u) g = 1u;
    if (g > VISION_MAX_RED_GROUPS) g = VISION_MAX_RED_GROUPS;
    return g;
}

static void pyr_dims_u32(uint32_t w0, uint32_t h0, uint32_t levels,
                         uint32_t *ws, uint32_t *hs)
{
    ws[0] = w0;
    hs[0] = h0;
    for (uint32_t l = 1u; l < levels; l++) {
        ws[l] = (ws[l - 1u] + 1u) >> 1u;
        hs[l] = (hs[l - 1u] + 1u) >> 1u;
    }
}

static size_t pyr_extra_floats(uint32_t w0, uint32_t h0, uint32_t levels)
{
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
    pyr_dims_u32(w0, h0, levels, ws, hs);
    size_t tot = 0u;
    for (uint32_t l = 1u; l < levels; l++) tot += (size_t)ws[l] * hs[l];
    return tot;
}

// ---------------------------------------------------------------------------
// Host <-> MSL Parameter & Shared State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_vision_state {
    uint32_t err_flags;  // bit0=nonfinite, bit1=range/degenerate
    uint32_t u32_count;  // exact uint32: n_tracked / n_valid / n_inliers
    uint32_t u32_aux0;   // exact uint32: best_hyp
    uint32_t u32_aux1;   // exact uint32: lm_iters_done
    float s0_hi, s0_lo;  // double-float summary 0 (err_sum/mag_sum/disp_sum/best_cost)
    float s1_hi, s1_lo;  // double-float summary 1 (max_mag/refined_cost)
} gpu_vision_state;

typedef struct gpu_pyr_p {
    uint32_t w_src, h_src, w_dst, h_dst;
} gpu_pyr_p;

typedef struct gpu_lk_p {
    uint32_t p_start, p_end, n_pts, pyr_levels;
    uint32_t win_radius, max_iters, flags, has_init;
    uint32_t has_err, pad0;
    float eps2, min_eig_thresh, fb2, pad1;
    uint32_t ws[6];
    uint32_t hs[6];
    uint32_t off[6]; // float offset inside pyr_extra for levels 1..5 (off[0]=0)
} gpu_lk_p;

typedef struct gpu_tvl1_p {
    uint32_t w, h, sw, sh;
    float lt, theta, taut, pad0;
} gpu_tvl1_p;

typedef struct gpu_sgm_p {
    uint32_t w, h, d, d_pad;
    uint32_t m_per_th, p1, p2, max_bits;
    int32_t dy, dx;
    uint32_t n_lines, mode; // 0=wr_u8, 1=merge3_wr_s, 2=merge3_add_s, 3=wr_s_first, 4=add_s, 5=merge1_add_s
    uint32_t census_7x9, subpixel, lr_check, lr_max_diff;
    float uniq_ratio, pad0;
} gpu_sgm_p;

typedef struct gpu_ransac_p {
    uint32_t n_corr, h_start, h_end, n_slots;
    uint32_t n_chunks, is_fundamental, is_7pt, has_mask;
    uint32_t k0, k1, ng, lm_max_iters;
    float t2, lm_lambda_init, pad0, pad1;
} gpu_ransac_p;

typedef struct gpu_ransac_state {
    uint32_t err_flags;
    uint32_t valid;
    uint32_t best_inl;
    uint32_t best_hyp;
    float best_cost;
    uint32_t final_inl;
    uint32_t lm_iters_done;
    uint32_t lm_done;
    uint32_t k_fix;
    uint32_t cand_valid;
    uint32_t n_init_inl;
    uint32_t pad0;
    float final_cost_hi, final_cost_lo;
    float cur_cost_hi, cur_cost_lo;
    float cand_cost_hi, cand_cost_lo;
    float lambda;
    float dnorm2;
    float phi;
    float cand_phi;
    float h_cx0, h_cy0, h_s0, h_cx1, h_cy1, h_s1;
    float cur_model[9];
    float cand_model[9];
    float U[9];
    float V[9];
    float cand_U[9];
    float cand_V[9];
    float basis_B[7 * 9]; // 63 floats for 7-DOF rank-2 F tangent basis
    float pad_tail;
} gpu_ransac_state;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Primitives, 5-Tap Gaussian Pyramid, & Pillar 1 LK
// ---------------------------------------------------------------------------

static NSString *vision_msl_part1(void)
{
    static const char *s =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint VIS_RED_TG = 256u;\n"
        "constant uint VIS_PHILOX_MAGIC = 0x5649534Eu;\n"
        "constant float VIS_DISP_INVALID = -1.0f;\n"
        "\n"
        "struct VisionState {\n"
        "    uint err_flags, u32_count, u32_aux0, u32_aux1;\n"
        "    float s0_hi, s0_lo, s1_hi, s1_lo;\n"
        "};\n"
        "struct PPyr { uint w_src, h_src, w_dst, h_dst; };\n"
        "struct PLk {\n"
        "    uint p_start, p_end, n_pts, pyr_levels;\n"
        "    uint win_radius, max_iters, flags, has_init;\n"
        "    uint has_err, pad0;\n"
        "    float eps2, min_eig_thresh, fb2, pad1;\n"
        "    uint ws[6];\n"
        "    uint hs[6];\n"
        "    uint off[6];\n"
        "};\n"
        "struct PTvl1 {\n"
        "    uint w, h, sw, sh;\n"
        "    float lt, theta, taut, pad0;\n"
        "};\n"
        "struct PSgm {\n"
        "    uint w, h, d, d_pad;\n"
        "    uint m_per_th, pen1, pen2, max_bits;\n"
        "    int dy, dx;\n"
        "    uint n_lines, mode;\n"
        "    uint census_7x9, subpixel, lr_check, lr_max_diff;\n"
        "    float uniq_ratio, pad0;\n"
        "};\n"
        "struct PRansac {\n"
        "    uint n_corr, h_start, h_end, n_slots;\n"
        "    uint n_chunks, is_fundamental, is_7pt, has_mask;\n"
        "    uint k0, k1, ng, lm_max_iters;\n"
        "    float t2, lm_lambda_init, pad0, pad1;\n"
        "};\n"
        "struct RansacState {\n"
        "    uint err_flags, valid, best_inl, best_hyp;\n"
        "    float best_cost;\n"
        "    uint final_inl, lm_iters_done, lm_done;\n"
        "    uint k_fix, cand_valid, n_init_inl, pad0;\n"
        "    float final_cost_hi, final_cost_lo;\n"
        "    float cur_cost_hi, cur_cost_lo;\n"
        "    float cand_cost_hi, cand_cost_lo;\n"
        "    float lambda, dnorm2, phi, cand_phi;\n"
        "    float h_cx0, h_cy0, h_s0, h_cx1, h_cy1, h_s1;\n"
        "    float cur_model[9];\n"
        "    float cand_model[9];\n"
        "    float U[9];\n"
        "    float V[9];\n"
        "    float cand_U[9];\n"
        "    float cand_V[9];\n"
        "    float basis_B[63];\n"
        "    float pad_tail;\n"
        "};\n"
        "\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    float2 u = df_two_sum(s.x, s.y);\n"
        "    u.y += t.y;\n"
        "    return df_two_sum(u.x, u.y);\n"
        "}\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    return df_two_sum(s.x, s.y + a.y);\n"
        "}\n"
        "\n"
        "static inline float vis_bilinear(device const float *img, uint w, uint h,\n"
        "                                 float x, float y) {\n"
        "    float cx = clamp(x, 0.0f, float(w - 1u));\n"
        "    float cy = clamp(y, 0.0f, float(h - 1u));\n"
        "    float fx = floor(cx), fy = floor(cy);\n"
        "    uint x0 = uint(fx), y0 = uint(fy);\n"
        "    uint x1 = (x0 + 1u < w) ? (x0 + 1u) : x0;\n"
        "    uint y1 = (y0 + 1u < h) ? (y0 + 1u) : y0;\n"
        "    float wx = cx - fx, wy = cy - fy;\n"
        "    ulong r0 = ulong(y0) * w, r1 = ulong(y1) * w;\n"
        "    float v00 = img[r0 + x0], v10 = img[r0 + x1];\n"
        "    float v01 = img[r1 + x0], v11 = img[r1 + x1];\n"
        "    float top = fma(wx, v10 - v00, v00);\n"
        "    float bot = fma(wx, v11 - v01, v01);\n"
        "    return fma(wy, bot - top, top);\n"
        "}\n"
        "\n"
        "kernel void vision_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                            constant uint &cnt [[buffer(1)]],\n"
        "                            uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt) dst[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void vision_check_finite(device const float *src [[buffer(0)]],\n"
        "                                device atomic_uint *err_p [[buffer(1)]],\n"
        "                                constant uint &cnt [[buffer(2)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt && !isfinite(src[gid])) {\n"
        "        atomic_fetch_or_explicit(err_p, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-pass 5-tap Burt-Adelson Gaussian downsample (16x16 output tile\n"
        "// staging 36x36 input in 5.2 KiB TG SRAM -> zero intermediate device write).\n"
        "kernel void vision_pyr_down_5tap(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device const uint *err_p [[buffer(2)]],\n"
        "    constant PPyr &p [[buffer(3)]],\n"
        "    uint2 gid [[threadgroup_position_in_grid]],\n"
        "    uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "    if (err_p[0] != 0u) return;\n"
        "    threadgroup float s_in[36 * 36];\n"
        "    threadgroup float s_h[36 * 16];\n"
        "    const int x_base = int(gid.x * 16u) * 2 - 2;\n"
        "    const int y_base = int(gid.y * 16u) * 2 - 2;\n"
        "    const uint tid = lid.y * 16u + lid.x;\n"
        "    for (uint idx = tid; idx < 36u * 36u; idx += 256u) {\n"
        "        uint ly = idx / 36u, lx = idx - ly * 36u;\n"
        "        int sy = clamp(y_base + int(ly), 0, int(p.h_src) - 1);\n"
        "        int sx = clamp(x_base + int(lx), 0, int(p.w_src) - 1);\n"
        "        s_in[idx] = src[ulong(sy) * p.w_src + uint(sx)];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < 36u * 16u; idx += 256u) {\n"
        "        uint ly = idx / 16u, ox = idx - ly * 16u;\n"
        "        uint b = ly * 36u + ox * 2u;\n"
        "        s_h[idx] = 0.0625f * s_in[b] + 0.25f * s_in[b + 1u] +\n"
        "                   0.375f * s_in[b + 2u] + 0.25f * s_in[b + 3u] +\n"
        "                   0.0625f * s_in[b + 4u];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint dx = gid.x * 16u + lid.x;\n"
        "    uint dy = gid.y * 16u + lid.y;\n"
        "    if (dx < p.w_dst && dy < p.h_dst) {\n"
        "        uint b = lid.y * 2u;\n"
        "        float v = 0.0625f * s_h[(b + 0u) * 16u + lid.x] +\n"
        "                  0.25f   * s_h[(b + 1u) * 16u + lid.x] +\n"
        "                  0.375f  * s_h[(b + 2u) * 16u + lid.x] +\n"
        "                  0.25f   * s_h[(b + 3u) * 16u + lid.x] +\n"
        "                  0.0625f * s_h[(b + 4u) * 16u + lid.x];\n"
        "        dst[ulong(dy) * p.w_dst + dx] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 1A: Fast 1-simdgroup-per-keypoint 2-DOF Pyramidal LK (win_radius <= 7)\n"
        "// 128 threads/TG = 4 simdgroups = 4 keypoints/TG; 4.6 KiB TG SRAM stages the\n"
        "// (win+2)x(win+2) template patch once per level (7x fewer global loads).\n"
        "static inline float lk_sample_pyr(device const float *img_l0,\n"
        "                                  device const float *pyr_ex, constant PLk &p,\n"
        "                                  uint lvl, float x, float y) {\n"
        "    device const float *im = (lvl == 0u) ? img_l0 : (pyr_ex + p.off[lvl]);\n"
        "    return vis_bilinear(im, p.ws[lvl], p.hs[lvl], x, y);\n"
        "}\n"
        "\n"
        "static int lk_track_fast_one(device const float *i0_l0,\n"
        "                             device const float *p0_ex,\n"
        "                             device const float *i1_l0,\n"
        "                             device const float *p1_ex, constant PLk &p,\n"
        "                             uint sl, threadgroup float *s_pat,\n"
        "                             float x0, float y0, float ix, float iy,\n"
        "                             thread float &x1_out, thread float &y1_out,\n"
        "                             thread float &err_out) {\n"
        "    const uint w0 = p.ws[0], h0 = p.hs[0];\n"
        "    if (x0 < 0.0f || x0 > float(w0 - 1u) || y0 < 0.0f || y0 > float(h0 - 1u) ||\n"
        "        ix < 0.0f || ix > float(w0 - 1u) || iy < 0.0f || iy > float(h0 - 1u)) {\n"
        "        x1_out = ix; y1_out = iy; err_out = 0.0f;\n"
        "        return 0;\n"
        "    }\n"
        "    const int rad = int(p.win_radius);\n"
        "    const uint win = 2u * p.win_radius + 1u;\n"
        "    const uint npix = win * win;\n"
        "    const uint w_pad = win + 2u;\n"
        "    const uint n_pad = w_pad * w_pad;\n"
        "    const float inv_npix = 1.0f / float(npix);\n"
        "    const bool use_central = (p.flags & 1u) != 0u;\n"
        "    const uint top_l = p.pyr_levels - 1u;\n"
        "    const float top_sc = 1.0f / float(1u << top_l);\n"
        "    float vx = (ix - x0) * top_sc;\n"
        "    float vy = (iy - y0) * top_sc;\n"
        "    float T[8], GX[8], GY[8];\n"
        "    int ok = 1;\n"
        "    for (int l = int(top_l); l >= 0; l--) {\n"
        "        const uint wl = p.ws[l], hl = p.hs[l];\n"
        "        const float sc = 1.0f / float(1u << uint(l));\n"
        "        const float px = x0 * sc, py = y0 * sc;\n"
        "        if (l < int(top_l)) { vx *= 2.0f; vy *= 2.0f; }\n"
        "        if (px < 0.0f || px > float(wl - 1u) || py < 0.0f || py > float(hl - 1u) ||\n"
        "            px + vx < 0.0f || px + vx > float(wl - 1u) ||\n"
        "            py + vy < 0.0f || py + vy > float(hl - 1u)) {\n"
        "            ok = 0; break;\n"
        "        }\n"
        "        for (uint idx = sl; idx < n_pad; idx += 32u) {\n"
        "            uint r2 = idx / w_pad, c2 = idx - r2 * w_pad;\n"
        "            float sx = px + float(int(c2) - (rad + 1));\n"
        "            float sy = py + float(int(r2) - (rad + 1));\n"
        "            s_pat[idx] = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx, sy);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float l_gxx = 0.0f, l_gxy = 0.0f, l_gyy = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            uint idx = sl + k * 32u;\n"
        "            if (idx < npix) {\n"
        "                uint r = idx / win, c = idx - r * win;\n"
        "                uint b = (r + 1u) * w_pad + (c + 1u);\n"
        "                float v11 = s_pat[b];\n"
        "                float v10 = s_pat[b - 1u];\n"
        "                float v12 = s_pat[b + 1u];\n"
        "                float v01 = s_pat[b - w_pad];\n"
        "                float v21 = s_pat[b + w_pad];\n"
        "                float gx, gy;\n"
        "                if (use_central) {\n"
        "                    gx = 0.5f * (v12 - v10);\n"
        "                    gy = 0.5f * (v21 - v01);\n"
        "                } else {\n"
        "                    float v00 = s_pat[b - w_pad - 1u];\n"
        "                    float v02 = s_pat[b - w_pad + 1u];\n"
        "                    float v20 = s_pat[b + w_pad - 1u];\n"
        "                    float v22 = s_pat[b + w_pad + 1u];\n"
        "                    gx = (3.0f * (v02 - v00) + 10.0f * (v12 - v10) + 3.0f * (v22 - v20)) * 0.03125f;\n"
        "                    gy = (3.0f * (v20 - v00) + 10.0f * (v21 - v01) + 3.0f * (v22 - v02)) * 0.03125f;\n"
        "                }\n"
        "                T[k] = v11; GX[k] = gx; GY[k] = gy;\n"
        "                l_gxx = fma(gx, gx, l_gxx);\n"
        "                l_gxy = fma(gx, gy, l_gxy);\n"
        "                l_gyy = fma(gy, gy, l_gyy);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float gxx = simd_sum(l_gxx);\n"
        "        float gxy = simd_sum(l_gxy);\n"
        "        float gyy = simd_sum(l_gyy);\n"
        "        float det = gxx * gyy - gxy * gxy;\n"
        "        float dg = gxx - gyy;\n"
        "        float disc = sqrt(max(0.0f, dg * dg + 4.0f * gxy * gxy));\n"
        "        float min_eig = 0.5f * ((gxx + gyy) - disc) * inv_npix;\n"
        "        if (!isfinite(det) || det <= 1e-12f || min_eig < p.min_eig_thresh) {\n"
        "            ok = 0; break;\n"
        "        }\n"
        "        float inv_det = 1.0f / det;\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            float l_bx = 0.0f, l_by = 0.0f;\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                uint idx = sl + k * 32u;\n"
        "                if (idx < npix) {\n"
        "                    uint r = idx / win, c = idx - r * win;\n"
        "                    float dx = float(int(c) - rad), dy = float(int(r) - rad);\n"
        "                    float wv = lk_sample_pyr(i1_l0, p1_ex, p, uint(l), px + vx + dx, py + vy + dy);\n"
        "                    float diff = T[k] - wv;\n"
        "                    l_bx = fma(GX[k], diff, l_bx);\n"
        "                    l_by = fma(GY[k], diff, l_by);\n"
        "                }\n"
        "            }\n"
        "            float bx = simd_sum(l_bx);\n"
        "            float by = simd_sum(l_by);\n"
        "            float dvx = (gyy * bx - gxy * by) * inv_det;\n"
        "            float dvy = (-gxy * bx + gxx * by) * inv_det;\n"
        "            if (!isfinite(dvx) || !isfinite(dvy)) { ok = 0; break; }\n"
        "            vx += dvx; vy += dvy;\n"
        "            if (px + vx < 0.0f || px + vx > float(wl - 1u) ||\n"
        "                py + vy < 0.0f || py + vy > float(hl - 1u)) {\n"
        "                ok = 0; break;\n"
        "            }\n"
        "            if (dvx * dvx + dvy * dvy <= p.eps2) break;\n"
        "        }\n"
        "        if (ok == 0) break;\n"
        "    }\n"
        "    if (ok == 0) {\n"
        "        x1_out = ix; y1_out = iy; err_out = 0.0f;\n"
        "        return 0;\n"
        "    }\n"
        "    x1_out = x0 + vx; y1_out = y0 + vy;\n"
        "    float l_abs = 0.0f;\n"
        "    if (p.has_err != 0u) {\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            uint idx = sl + k * 32u;\n"
        "            if (idx < npix) {\n"
        "                uint r = idx / win, c = idx - r * win;\n"
        "                float dx = float(int(c) - rad), dy = float(int(r) - rad);\n"
        "                float wv = vis_bilinear(i1_l0, w0, h0, x1_out + dx, y1_out + dy);\n"
        "                l_abs += fabs(T[k] - wv);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    err_out = simd_sum(l_abs) * inv_npix;\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "kernel void vision_lk_track_fast(\n"
        "    device const float *i0_l0 [[buffer(0)]],\n"
        "    device const float *p0_ex [[buffer(1)]],\n"
        "    device const float *i1_l0 [[buffer(2)]],\n"
        "    device const float *p1_ex [[buffer(3)]],\n"
        "    device const float *pts0 [[buffer(4)]],\n"
        "    device const float *pts1_init [[buffer(5)]],\n"
        "    device float *pts1_out [[buffer(6)]],\n"
        "    device uint *status_out [[buffer(7)]],\n"
        "    device float *err_out [[buffer(8)]],\n"
        "    device const VisionState *st [[buffer(9)]],\n"
        "    constant PLk &p [[buffer(10)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    ushort sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    ushort sl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint pt_i = p.p_start + tg_id * 4u + uint(sg_id);\n"
        "    if (pt_i >= p.p_end) return;\n"
        "    threadgroup float tg_p[4 * 289];\n"
        "    threadgroup float *s_pat = tg_p + uint(sg_id) * 289u;\n"
        "    const float x0 = pts0[ulong(pt_i) * 2u];\n"
        "    const float y0 = pts0[ulong(pt_i) * 2u + 1u];\n"
        "    const float ix = (p.has_init != 0u) ? pts1_init[ulong(pt_i) * 2u] : x0;\n"
        "    const float iy = (p.has_init != 0u) ? pts1_init[ulong(pt_i) * 2u + 1u] : y0;\n"
        "    float x1 = ix, y1 = iy, err = 0.0f;\n"
        "    int ok = lk_track_fast_one(i0_l0, p0_ex, i1_l0, p1_ex, p, uint(sl), s_pat,\n"
        "                               x0, y0, ix, iy, x1, y1, err);\n"
        "    if (ok != 0 && (p.flags & 2u) != 0u) {\n"
        "        float bx = x1, by = y1, berr = 0.0f;\n"
        "        int bok = lk_track_fast_one(i1_l0, p1_ex, i0_l0, p0_ex, p, uint(sl), s_pat,\n"
        "                                    x1, y1, x1, y1, bx, by, berr);\n"
        "        float dx = bx - x0, dy = by - y0;\n"
        "        if (bok == 0 || !isfinite(dx) || !isfinite(dy) || dx * dx + dy * dy > p.fb2) {\n"
        "            ok = 0; x1 = ix; y1 = iy; err = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (sl == 0u) {\n"
        "        pts1_out[ulong(pt_i) * 2u] = x1;\n"
        "        pts1_out[ulong(pt_i) * 2u + 1u] = y1;\n"
        "        status_out[pt_i] = (ok != 0) ? 1u : 0u;\n"
        "        if (p.has_err != 0u) err_out[pt_i] = err;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 1B: General 1-thread-per-keypoint LK for win_radius > 7 or 6-DOF Affine\n"
        "static bool lk_solve_spd6(thread const float H[21], thread const float b[6],\n"
        "                          thread float x[6]) {\n"
        "    float L[36];\n"
        "    for (int i = 0; i < 36; i++) L[i] = 0.0f;\n"
        "    int k = 0;\n"
        "    for (int i = 0; i < 6; i++)\n"
        "        for (int j = i; j < 6; j++) L[j * 6 + i] = H[k++];\n"
        "    for (int j = 0; j < 6; j++) {\n"
        "        float s = L[j * 6 + j];\n"
        "        for (int m = 0; m < j; m++) s -= L[j * 6 + m] * L[j * 6 + m];\n"
        "        if (!(s > 1e-12f) || !isfinite(s)) return false;\n"
        "        float d = sqrt(s);\n"
        "        L[j * 6 + j] = d;\n"
        "        for (int i = j + 1; i < 6; i++) {\n"
        "            float t = L[i * 6 + j];\n"
        "            for (int m = 0; m < j; m++) t -= L[i * 6 + m] * L[j * 6 + m];\n"
        "            L[i * 6 + j] = t / d;\n"
        "        }\n"
        "    }\n"
        "    float y[6];\n"
        "    for (int i = 0; i < 6; i++) {\n"
        "        float s = b[i];\n"
        "        for (int m = 0; m < i; m++) s -= L[i * 6 + m] * y[m];\n"
        "        y[i] = s / L[i * 6 + i];\n"
        "    }\n"
        "    for (int i = 5; i >= 0; i--) {\n"
        "        float s = y[i];\n"
        "        for (int m = i + 1; m < 6; m++) s -= L[m * 6 + i] * x[m];\n"
        "        x[i] = s / L[i * 6 + i];\n"
        "        if (!isfinite(x[i])) return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static int lk_track_gen_one(device const float *i0_l0,\n"
        "                            device const float *p0_ex,\n"
        "                            device const float *i1_l0,\n"
        "                            device const float *p1_ex, constant PLk &p,\n"
        "                            float x0, float y0, float ix, float iy,\n"
        "                            thread float &x1_out, thread float &y1_out,\n"
        "                            thread float &err_out) {\n"
        "    const uint w0 = p.ws[0], h0 = p.hs[0];\n"
        "    if (x0 < 0.0f || x0 > float(w0 - 1u) || y0 < 0.0f || y0 > float(h0 - 1u) ||\n"
        "        ix < 0.0f || ix > float(w0 - 1u) || iy < 0.0f || iy > float(h0 - 1u)) {\n"
        "        x1_out = ix; y1_out = iy; err_out = 0.0f;\n"
        "        return 0;\n"
        "    }\n"
        "    const int rad = int(p.win_radius);\n"
        "    const uint win = 2u * p.win_radius + 1u;\n"
        "    const float inv_npix = 1.0f / float(win * win);\n"
        "    const bool use_central = (p.flags & 1u) != 0u;\n"
        "    const bool use_affine = (p.flags & 4u) != 0u;\n"
        "    const uint top_l = p.pyr_levels - 1u;\n"
        "    const float top_sc = 1.0f / float(1u << top_l);\n"
        "    float vx = (ix - x0) * top_sc, vy = (iy - y0) * top_sc;\n"
        "    float a00 = 1.0f, a01 = 0.0f, a10 = 0.0f, a11 = 1.0f;\n"
        "    int ok = 1;\n"
        "    for (int l = int(top_l); l >= 0; l--) {\n"
        "        const uint wl = p.ws[l], hl = p.hs[l];\n"
        "        const float sc = 1.0f / float(1u << uint(l));\n"
        "        const float px = x0 * sc, py = y0 * sc;\n"
        "        if (l < int(top_l)) { vx *= 2.0f; vy *= 2.0f; }\n"
        "        if (px < 0.0f || px > float(wl - 1u) || py < 0.0f || py > float(hl - 1u) ||\n"
        "            px + vx < 0.0f || px + vx > float(wl - 1u) ||\n"
        "            py + vy < 0.0f || py + vy > float(hl - 1u)) {\n"
        "            ok = 0; break;\n"
        "        }\n"
        "        float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f;\n"
        "        float H6[21];\n"
        "        if (use_affine) for (int k = 0; k < 21; k++) H6[k] = 0.0f;\n"
        "        for (uint r = 0u; r < win; r++) {\n"
        "            float dy = float(int(r) - rad);\n"
        "            for (uint c = 0u; c < win; c++) {\n"
        "                float dx = float(int(c) - rad);\n"
        "                float sx = px + dx, sy = py + dy;\n"
        "                float v10 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx - 1.0f, sy);\n"
        "                float v12 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx + 1.0f, sy);\n"
        "                float v01 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx, sy - 1.0f);\n"
        "                float v21 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx, sy + 1.0f);\n"
        "                float gx, gy;\n"
        "                if (use_central) {\n"
        "                    gx = 0.5f * (v12 - v10); gy = 0.5f * (v21 - v01);\n"
        "                } else {\n"
        "                    float v00 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx - 1.0f, sy - 1.0f);\n"
        "                    float v02 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx + 1.0f, sy - 1.0f);\n"
        "                    float v20 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx - 1.0f, sy + 1.0f);\n"
        "                    float v22 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx + 1.0f, sy + 1.0f);\n"
        "                    gx = (3.0f * (v02 - v00) + 10.0f * (v12 - v10) + 3.0f * (v22 - v20)) * 0.03125f;\n"
        "                    gy = (3.0f * (v20 - v00) + 10.0f * (v21 - v01) + 3.0f * (v22 - v02)) * 0.03125f;\n"
        "                }\n"
        "                gxx = fma(gx, gx, gxx); gxy = fma(gx, gy, gxy); gyy = fma(gy, gy, gyy);\n"
        "                if (use_affine) {\n"
        "                    float inv_rad = 1.0f / float(p.win_radius);\n"
        "                    float dxn = dx * inv_rad, dyn = dy * inv_rad;\n"
        "                    float J[6] = {dxn * gx, dyn * gx, dxn * gy, dyn * gy, gx, gy};\n"
        "                    int idx = 0;\n"
        "                    for (int a = 0; a < 6; a++)\n"
        "                        for (int b = a; b < 6; b++) { H6[idx] = fma(J[a], J[b], H6[idx]); idx++; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float det = gxx * gyy - gxy * gxy;\n"
        "        float dg = gxx - gyy;\n"
        "        float disc = sqrt(max(0.0f, dg * dg + 4.0f * gxy * gxy));\n"
        "        float min_eig = 0.5f * ((gxx + gyy) - disc) * inv_npix;\n"
        "        if (!isfinite(det) || det <= 1e-12f || min_eig < p.min_eig_thresh) { ok = 0; break; }\n"
        "        float inv_det = 1.0f / det;\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            float bx = 0.0f, by = 0.0f;\n"
        "            float b6[6] = {0, 0, 0, 0, 0, 0};\n"
        "            for (uint r = 0u; r < win; r++) {\n"
        "                float dy = float(int(r) - rad);\n"
        "                for (uint c = 0u; c < win; c++) {\n"
        "                    float dx = float(int(c) - rad);\n"
        "                    float sx = px + dx, sy = py + dy;\n"
        "                    float v11 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx, sy);\n"
        "                    float v10 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx - 1.0f, sy);\n"
        "                    float v12 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx + 1.0f, sy);\n"
        "                    float v01 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx, sy - 1.0f);\n"
        "                    float v21 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx, sy + 1.0f);\n"
        "                    float gx, gy;\n"
        "                    if (use_central) {\n"
        "                        gx = 0.5f * (v12 - v10); gy = 0.5f * (v21 - v01);\n"
        "                    } else {\n"
        "                        float v00 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx - 1.0f, sy - 1.0f);\n"
        "                        float v02 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx + 1.0f, sy - 1.0f);\n"
        "                        float v20 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx - 1.0f, sy + 1.0f);\n"
        "                        float v22 = lk_sample_pyr(i0_l0, p0_ex, p, uint(l), sx + 1.0f, sy + 1.0f);\n"
        "                        gx = (3.0f * (v02 - v00) + 10.0f * (v12 - v10) + 3.0f * (v22 - v20)) * 0.03125f;\n"
        "                        gy = (3.0f * (v20 - v00) + 10.0f * (v21 - v01) + 3.0f * (v22 - v02)) * 0.03125f;\n"
        "                    }\n"
        "                    float wx = use_affine ? (px + a00 * dx + a01 * dy + vx) : (px + vx + dx);\n"
        "                    float wy = use_affine ? (py + a10 * dx + a11 * dy + vy) : (py + vy + dy);\n"
        "                    float diff = v11 - lk_sample_pyr(i1_l0, p1_ex, p, uint(l), wx, wy);\n"
        "                    if (!use_affine) {\n"
        "                        bx = fma(gx, diff, bx); by = fma(gy, diff, by);\n"
        "                    } else {\n"
        "                        float inv_rad = 1.0f / float(p.win_radius);\n"
        "                        float dxn = dx * inv_rad, dyn = dy * inv_rad;\n"
        "                        b6[0] = fma(dxn * gx, diff, b6[0]);\n"
        "                        b6[1] = fma(dyn * gx, diff, b6[1]);\n"
        "                        b6[2] = fma(dxn * gy, diff, b6[2]);\n"
        "                        b6[3] = fma(dyn * gy, diff, b6[3]);\n"
        "                        b6[4] = fma(gx, diff, b6[4]);\n"
        "                        b6[5] = fma(gy, diff, b6[5]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (!use_affine) {\n"
        "                float dvx = (gyy * bx - gxy * by) * inv_det;\n"
        "                float dvy = (-gxy * bx + gxx * by) * inv_det;\n"
        "                if (!isfinite(dvx) || !isfinite(dvy)) { ok = 0; break; }\n"
        "                vx += dvx; vy += dvy;\n"
        "                if (px + vx < 0.0f || px + vx > float(wl - 1u) ||\n"
        "                    py + vy < 0.0f || py + vy > float(hl - 1u)) { ok = 0; break; }\n"
        "                if (dvx * dvx + dvy * dvy <= p.eps2) break;\n"
        "            } else {\n"
        "                float dp[6];\n"
        "                if (!lk_solve_spd6(H6, b6, dp)) { ok = 0; break; }\n"
        "                float inv_rad = 1.0f / float(p.win_radius);\n"
        "                dp[0] *= inv_rad; dp[1] *= inv_rad;\n"
        "                dp[2] *= inv_rad; dp[3] *= inv_rad;\n"
        "                float d_det = (1.0f - dp[0]) * (1.0f - dp[3]) - dp[1] * dp[2];\n"
        "                if (!isfinite(d_det) || fabs(d_det) <= 1e-12f) { ok = 0; break; }\n"
        "                float inv_d = 1.0f / d_det;\n"
        "                float i00 = (1.0f - dp[3]) * inv_d, i01 = dp[1] * inv_d;\n"
        "                float i10 = dp[2] * inv_d,          i11 = (1.0f - dp[0]) * inv_d;\n"
        "                float itx = i00 * dp[4] + i01 * dp[5];\n"
        "                float ity = i10 * dp[4] + i11 * dp[5];\n"
        "                float na00 = a00 * i00 + a01 * i10;\n"
        "                float na01 = a00 * i01 + a01 * i11;\n"
        "                float na10 = a10 * i00 + a11 * i10;\n"
        "                float na11 = a10 * i01 + a11 * i11;\n"
        "                float nvx = vx + a00 * itx + a01 * ity;\n"
        "                float nvy = vy + a10 * itx + a11 * ity;\n"
        "                if (!isfinite(na00) || !isfinite(na01) || !isfinite(na10) ||\n"
        "                    !isfinite(na11) || !isfinite(nvx) || !isfinite(nvy)) {\n"
        "                    ok = 0; break;\n"
        "                }\n"
        "                a00 = na00; a01 = na01; a10 = na10; a11 = na11; vx = nvx; vy = nvy;\n"
        "                if (px + vx < 0.0f || px + vx > float(wl - 1u) ||\n"
        "                    py + vy < 0.0f || py + vy > float(hl - 1u)) { ok = 0; break; }\n"
        "                float r2 = float(rad * rad);\n"
        "                float step2 = dp[4]*dp[4] + dp[5]*dp[5] +\n"
        "                              (dp[0]*dp[0] + dp[1]*dp[1] + dp[2]*dp[2] + dp[3]*dp[3]) * r2;\n"
        "                if (step2 <= p.eps2) break;\n"
        "            }\n"
        "        }\n"
        "        if (ok == 0) break;\n"
        "    }\n"
        "    if (ok == 0) { x1_out = ix; y1_out = iy; err_out = 0.0f; return 0; }\n"
        "    x1_out = x0 + vx; y1_out = y0 + vy;\n"
        "    float sum_abs = 0.0f;\n"
        "    if (p.has_err != 0u) {\n"
        "        for (uint r = 0u; r < win; r++) {\n"
        "            float dy = float(int(r) - rad);\n"
        "            for (uint c = 0u; c < win; c++) {\n"
        "                float dx = float(int(c) - rad);\n"
        "                float t0 = vis_bilinear(i0_l0, w0, h0, x0 + dx, y0 + dy);\n"
        "                float wx = use_affine ? (x1_out + a00 * dx + a01 * dy) : (x1_out + dx);\n"
        "                float wy = use_affine ? (y1_out + a10 * dx + a11 * dy) : (y1_out + dy);\n"
        "                sum_abs += fabs(t0 - vis_bilinear(i1_l0, w0, h0, wx, wy));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    err_out = sum_abs * inv_npix;\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "kernel void vision_lk_track_gen(\n"
        "    device const float *i0_l0 [[buffer(0)]],\n"
        "    device const float *p0_ex [[buffer(1)]],\n"
        "    device const float *i1_l0 [[buffer(2)]],\n"
        "    device const float *p1_ex [[buffer(3)]],\n"
        "    device const float *pts0 [[buffer(4)]],\n"
        "    device const float *pts1_init [[buffer(5)]],\n"
        "    device float *pts1_out [[buffer(6)]],\n"
        "    device uint *status_out [[buffer(7)]],\n"
        "    device float *err_out [[buffer(8)]],\n"
        "    device const VisionState *st [[buffer(9)]],\n"
        "    constant PLk &p [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint pt_i = p.p_start + gid;\n"
        "    if (pt_i >= p.p_end) return;\n"
        "    const float x0 = pts0[ulong(pt_i) * 2u];\n"
        "    const float y0 = pts0[ulong(pt_i) * 2u + 1u];\n"
        "    const float ix = (p.has_init != 0u) ? pts1_init[ulong(pt_i) * 2u] : x0;\n"
        "    const float iy = (p.has_init != 0u) ? pts1_init[ulong(pt_i) * 2u + 1u] : y0;\n"
        "    float x1 = ix, y1 = iy, err = 0.0f;\n"
        "    int ok = lk_track_gen_one(i0_l0, p0_ex, i1_l0, p1_ex, p, x0, y0, ix, iy, x1, y1, err);\n"
        "    if (ok != 0 && (p.flags & 2u) != 0u) {\n"
        "        float bx = x1, by = y1, berr = 0.0f;\n"
        "        int bok = lk_track_gen_one(i1_l0, p1_ex, i0_l0, p0_ex, p, x1, y1, x1, y1, bx, by, berr);\n"
        "        float dx = bx - x0, dy = by - y0;\n"
        "        if (bok == 0 || !isfinite(dx) || !isfinite(dy) || dx * dx + dy * dy > p.fb2) {\n"
        "            ok = 0; x1 = ix; y1 = iy; err = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    pts1_out[ulong(pt_i) * 2u] = x1;\n"
        "    pts1_out[ulong(pt_i) * 2u + 1u] = y1;\n"
        "    status_out[pt_i] = (ok != 0) ? 1u : 0u;\n"
        "    if (p.has_err != 0u) err_out[pt_i] = err;\n"
        "}\n"
        "\n"
        "kernel void vision_lk_summary(\n"
        "    device const uint *status_out [[buffer(0)]],\n"
        "    device const float *err_out [[buffer(1)]],\n"
        "    device VisionState *st [[buffer(2)]],\n"
        "    device float *summary_out [[buffer(3)]],\n"
        "    constant uint4 &cfg [[buffer(4)]], // x=p_start, y=p_end, z=has_err, w=has_sum\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_cnt[VIS_RED_TG];\n"
        "    threadgroup float2 tg_err[VIS_RED_TG];\n"
        "    uint c = 0u;\n"
        "    float2 es = float2(0.0f, 0.0f);\n"
        "    if (st->err_flags == 0u) {\n"
        "        for (uint i = cfg.x + tid; i < cfg.y; i += VIS_RED_TG) {\n"
        "            uint s = status_out[i];\n"
        "            if (s != 0u) {\n"
        "                c += 1u;\n"
        "                if (cfg.z != 0u) es = df_add_f(es, err_out[i]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    tg_cnt[tid] = c;\n"
        "    tg_err[tid] = es;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = VIS_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            tg_cnt[tid] += tg_cnt[tid + s];\n"
        "            tg_err[tid] = df_add(tg_err[tid], tg_err[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->u32_count = tg_cnt[0];\n"
        "        st->s0_hi = tg_err[0].x;\n"
        "        st->s0_lo = tg_err[0].y;\n"
        "        if (cfg.w != 0u) {\n"
        "            float ef = (st->err_flags & 1u) != 0u ? 1.0f\n"
        "                       : ((st->err_flags & 2u) != 0u ? 2.0f : 0.0f);\n"
        "            summary_out[0] = float(tg_cnt[0]);\n"
        "            summary_out[1] = (tg_cnt[0] > 0u) ? ((tg_err[0].x + tg_err[0].y) / float(tg_cnt[0])) : 0.0f;\n"
        "            summary_out[2] = 0.0f;\n"
        "            summary_out[3] = ef;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 2 TV-L1 Optical Flow & Pillar 3 Census + 8-Path SGM
// ---------------------------------------------------------------------------

static NSString *vision_msl_part2(void)
{
    static const char *s =
        "// Pillar 2: Coarse-to-Fine Dense TV-L1 Optical Flow\n"
        "kernel void vision_tvl1_zero(\n"
        "    device float2 *flow [[buffer(0)]],\n"
        "    device float4 *dual [[buffer(1)]],\n"
        "    device const VisionState *st [[buffer(2)]],\n"
        "    constant uint &cnt [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid >= cnt) return;\n"
        "    flow[gid] = float2(0.0f, 0.0f);\n"
        "    dual[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
        "}\n"
        "\n"
        "kernel void vision_tvl1_upsample(\n"
        "    device const float2 *flow_in [[buffer(0)]],\n"
        "    device const float4 *dual_in [[buffer(1)]],\n"
        "    device float2 *flow_out [[buffer(2)]],\n"
        "    device float4 *dual_out [[buffer(3)]],\n"
        "    device const VisionState *st [[buffer(4)]],\n"
        "    constant PTvl1 &p [[buffer(5)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid.x >= p.w || gid.y >= p.h) return;\n"
        "    float cx = clamp(0.5f * float(gid.x), 0.0f, float(p.sw - 1u));\n"
        "    float cy = clamp(0.5f * float(gid.y), 0.0f, float(p.sh - 1u));\n"
        "    float fx = floor(cx), fy = floor(cy);\n"
        "    uint x0 = uint(fx), y0 = uint(fy);\n"
        "    uint x1 = (x0 + 1u < p.sw) ? (x0 + 1u) : x0;\n"
        "    uint y1 = (y0 + 1u < p.sh) ? (y0 + 1u) : y0;\n"
        "    float wx = cx - fx, wy = cy - fy;\n"
        "    ulong r0 = ulong(y0) * p.sw, r1 = ulong(y1) * p.sw;\n"
        "    float2 f_top = mix(flow_in[r0 + x0], flow_in[r0 + x1], wx);\n"
        "    float2 f_bot = mix(flow_in[r1 + x0], flow_in[r1 + x1], wx);\n"
        "    float4 d_top = mix(dual_in[r0 + x0], dual_in[r0 + x1], wx);\n"
        "    float4 d_bot = mix(dual_in[r1 + x0], dual_in[r1 + x1], wx);\n"
        "    ulong di = ulong(gid.y) * p.w + gid.x;\n"
        "    flow_out[di] = 2.0f * mix(f_top, f_bot, wy);\n"
        "    dual_out[di] = mix(d_top, d_bot, wy);\n"
        "}\n"
        "\n"
        "kernel void vision_tvl1_grad(\n"
        "    device const float *img [[buffer(0)]],\n"
        "    device float2 *grad_out [[buffer(1)]],\n"
        "    device const VisionState *st [[buffer(2)]],\n"
        "    constant PTvl1 &p [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid.x >= p.w || gid.y >= p.h) return;\n"
        "    uint xm = (gid.x > 0u) ? (gid.x - 1u) : 0u;\n"
        "    uint xp = (gid.x + 1u < p.w) ? (gid.x + 1u) : (p.w - 1u);\n"
        "    uint ym = (gid.y > 0u) ? (gid.y - 1u) : 0u;\n"
        "    uint yp = (gid.y + 1u < p.h) ? (gid.y + 1u) : (p.h - 1u);\n"
        "    ulong row = ulong(gid.y) * p.w;\n"
        "    float gx = 0.5f * (img[row + xp] - img[row + xm]);\n"
        "    float gy = 0.5f * (img[ulong(yp) * p.w + gid.x] - img[ulong(ym) * p.w + gid.x]);\n"
        "    grad_out[row + gid.x] = float2(gx, gy);\n"
        "}\n"
        "\n"
        "kernel void vision_tvl1_warp(\n"
        "    device const float *i0 [[buffer(0)]],\n"
        "    device const float *i1 [[buffer(1)]],\n"
        "    device const float2 *i1_g [[buffer(2)]],\n"
        "    device const float2 *flow [[buffer(3)]],\n"
        "    device float4 *warp_out [[buffer(4)]],\n"
        "    device const VisionState *st [[buffer(5)]],\n"
        "    constant PTvl1 &p [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid.x >= p.w || gid.y >= p.h) return;\n"
        "    ulong idx = ulong(gid.y) * p.w + gid.x;\n"
        "    float2 uv = flow[idx];\n"
        "    float wx = float(gid.x) + uv.x;\n"
        "    float wy = float(gid.y) + uv.y;\n"
        "    if (!isfinite(wx) || !isfinite(wy) || wx < 0.0f || wx > float(p.w - 1u) ||\n"
        "        wy < 0.0f || wy > float(p.h - 1u)) {\n"
        "        warp_out[idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
        "        return;\n"
        "    }\n"
        "    float fx = floor(wx), fy = floor(wy);\n"
        "    uint x0 = uint(fx), y0 = uint(fy);\n"
        "    uint x1 = (x0 + 1u < p.w) ? (x0 + 1u) : x0;\n"
        "    uint y1 = (y0 + 1u < p.h) ? (y0 + 1u) : y0;\n"
        "    float tx = wx - fx, ty = wy - fy;\n"
        "    ulong r0 = ulong(y0) * p.w, r1 = ulong(y1) * p.w;\n"
        "    float i1w = mix(mix(i1[r0 + x0], i1[r0 + x1], tx),\n"
        "                    mix(i1[r1 + x0], i1[r1 + x1], tx), ty);\n"
        "    float2 g = mix(mix(i1_g[r0 + x0], i1_g[r0 + x1], tx),\n"
        "                   mix(i1_g[r1 + x0], i1_g[r1 + x1], tx), ty);\n"
        "    float rho_c = i1w - g.x * uv.x - g.y * uv.y - i0[idx];\n"
        "    float g2 = g.x * g.x + g.y * g.y;\n"
        "    warp_out[idx] = float4(g.x, g.y, rho_c, g2);\n"
        "}\n"
        "\n"
        "// Fused 4-iteration primal-dual TV-L1 tile (16x16 valid output inside 24x24\n"
        "// halo tile in 22.5 KiB TG SRAM -> 3.1x DRAM reduction, bit-identical).\n"
        "kernel void vision_tvl1_pd_fused4(\n"
        "    device const float2 *flow_in [[buffer(0)]],\n"
        "    device const float4 *dual_in [[buffer(1)]],\n"
        "    device const float4 *warp_in [[buffer(2)]],\n"
        "    device float2 *flow_out [[buffer(3)]],\n"
        "    device float4 *dual_out [[buffer(4)]],\n"
        "    device const VisionState *st [[buffer(5)]],\n"
        "    constant PTvl1 &p [[buffer(6)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup float2 s_f[24 * 24];\n"
        "    threadgroup float4 s_d[24 * 24];\n"
        "    threadgroup float4 s_w[24 * 24];\n"
        "    const int x0 = int(tgid.x * 16u) - 4;\n"
        "    const int y0 = int(tgid.y * 16u) - 4;\n"
        "    const uint tid = lid.y * 16u + lid.x;\n"
        "    const int W = int(p.w), H = int(p.h);\n"
        "    for (uint idx = tid; idx < 576u; idx += 256u) {\n"
        "        uint ly = idx / 24u, lx = idx - ly * 24u;\n"
        "        int gx = x0 + int(lx), gy = y0 + int(ly);\n"
        "        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {\n"
        "            ulong gi = ulong(gy) * p.w + uint(gx);\n"
        "            s_f[idx] = flow_in[gi];\n"
        "            s_d[idx] = dual_in[gi];\n"
        "            s_w[idx] = warp_in[gi];\n"
        "        } else {\n"
        "            s_f[idx] = float2(0.0f);\n"
        "            s_d[idx] = float4(0.0f);\n"
        "            s_w[idx] = float4(0.0f);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint step = 0u; step < 4u; step++) {\n"
        "        const uint lo = step + 1u;\n"
        "        const uint hi_p = 23u - step;\n"
        "        const uint span_p = hi_p - lo + 1u;\n"
        "        for (uint k = tid; k < span_p * span_p; k += 256u) {\n"
        "            uint ly = lo + k / span_p;\n"
        "            uint lx = lo + (k % span_p);\n"
        "            int gx = x0 + int(lx), gy = y0 + int(ly);\n"
        "            if (gx >= 0 && gx < W && gy >= 0 && gy < H) {\n"
        "                uint ci = ly * 24u + lx;\n"
        "                float2 uv = s_f[ci];\n"
        "                float4 wp = s_w[ci];\n"
        "                float rho = wp.z + wp.x * uv.x + wp.y * uv.y;\n"
        "                float thr = p.lt * wp.w;\n"
        "                float sc = (rho < -thr) ? p.lt\n"
        "                           : ((rho > thr) ? -p.lt\n"
        "                              : ((wp.w > 1e-10f) ? (-rho / wp.w) : 0.0f));\n"
        "                float2 vv = uv + sc * wp.xy;\n"
        "                float4 dc = s_d[ci];\n"
        "                float4 dl = (gx > 0) ? s_d[ci - 1u] : float4(0.0f);\n"
        "                float4 du = (gy > 0) ? s_d[ci - 24u] : float4(0.0f);\n"
        "                float rx = (gx + 1 < W) ? 1.0f : 0.0f;\n"
        "                float ry = (gy + 1 < H) ? 1.0f : 0.0f;\n"
        "                float d1 = dc.x * rx - dl.x + dc.y * ry - du.y;\n"
        "                float d2 = dc.z * rx - dl.z + dc.w * ry - du.w;\n"
        "                s_f[ci] = vv + p.theta * float2(d1, d2);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        const uint hi_d = 22u - step;\n"
        "        const uint span_d = hi_d - lo + 1u;\n"
        "        for (uint k = tid; k < span_d * span_d; k += 256u) {\n"
        "            uint ly = lo + k / span_d;\n"
        "            uint lx = lo + (k % span_d);\n"
        "            int gx = x0 + int(lx), gy = y0 + int(ly);\n"
        "            if (gx >= 0 && gx < W && gy >= 0 && gy < H) {\n"
        "                uint ci = ly * 24u + lx;\n"
        "                float2 fc = s_f[ci];\n"
        "                float2 fx = (gx + 1 < W) ? (s_f[ci + 1u] - fc) : float2(0.0f);\n"
        "                float2 fy = (gy + 1 < H) ? (s_f[ci + 24u] - fc) : float2(0.0f);\n"
        "                float g1 = sqrt(fx.x * fx.x + fy.x * fy.x);\n"
        "                float g2 = sqrt(fx.y * fx.y + fy.y * fy.y);\n"
        "                float inv1 = 1.0f / (1.0f + p.taut * g1);\n"
        "                float inv2 = 1.0f / (1.0f + p.taut * g2);\n"
        "                float4 dc = s_d[ci];\n"
        "                s_d[ci] = float4((dc.x + p.taut * fx.x) * inv1,\n"
        "                                 (dc.y + p.taut * fy.x) * inv1,\n"
        "                                 (dc.z + p.taut * fx.y) * inv2,\n"
        "                                 (dc.w + p.taut * fy.y) * inv2);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint ox = tgid.x * 16u + lid.x;\n"
        "    uint oy = tgid.y * 16u + lid.y;\n"
        "    if (ox < p.w && oy < p.h) {\n"
        "        uint ci = (lid.y + 4u) * 24u + (lid.x + 4u);\n"
        "        ulong gi = ulong(oy) * p.w + ox;\n"
        "        flow_out[gi] = s_f[ci];\n"
        "        dual_out[gi] = s_d[ci];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vision_tvl1_primal(\n"
        "    device float2 *flow [[buffer(0)]],\n"
        "    device const float4 *dual [[buffer(1)]],\n"
        "    device const float4 *warp [[buffer(2)]],\n"
        "    device const VisionState *st [[buffer(3)]],\n"
        "    constant PTvl1 &p [[buffer(4)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid.x >= p.w || gid.y >= p.h) return;\n"
        "    ulong idx = ulong(gid.y) * p.w + gid.x;\n"
        "    float2 uv = flow[idx];\n"
        "    float4 wp = warp[idx];\n"
        "    float rho = wp.z + wp.x * uv.x + wp.y * uv.y;\n"
        "    float thr = p.lt * wp.w;\n"
        "    float sc = (rho < -thr) ? p.lt\n"
        "               : ((rho > thr) ? -p.lt\n"
        "                  : ((wp.w > 1e-10f) ? (-rho / wp.w) : 0.0f));\n"
        "    float2 vv = uv + sc * wp.xy;\n"
        "    float4 dc = dual[idx];\n"
        "    float4 dl = (gid.x > 0u) ? dual[idx - 1u] : float4(0.0f);\n"
        "    float4 du = (gid.y > 0u) ? dual[idx - p.w] : float4(0.0f);\n"
        "    float rx = (gid.x + 1u < p.w) ? 1.0f : 0.0f;\n"
        "    float ry = (gid.y + 1u < p.h) ? 1.0f : 0.0f;\n"
        "    float d1 = dc.x * rx - dl.x + dc.y * ry - du.y;\n"
        "    float d2 = dc.z * rx - dl.z + dc.w * ry - du.w;\n"
        "    flow[idx] = vv + p.theta * float2(d1, d2);\n"
        "}\n"
        "\n"
        "kernel void vision_tvl1_dual(\n"
        "    device const float2 *flow [[buffer(0)]],\n"
        "    device float4 *dual [[buffer(1)]],\n"
        "    device const VisionState *st [[buffer(2)]],\n"
        "    constant PTvl1 &p [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid.x >= p.w || gid.y >= p.h) return;\n"
        "    ulong idx = ulong(gid.y) * p.w + gid.x;\n"
        "    float2 fc = flow[idx];\n"
        "    float2 fx = (gid.x + 1u < p.w) ? (flow[idx + 1u] - fc) : float2(0.0f);\n"
        "    float2 fy = (gid.y + 1u < p.h) ? (flow[idx + p.w] - fc) : float2(0.0f);\n"
        "    float g1 = sqrt(fx.x * fx.x + fy.x * fy.x);\n"
        "    float g2 = sqrt(fx.y * fx.y + fy.y * fy.y);\n"
        "    float inv1 = 1.0f / (1.0f + p.taut * g1);\n"
        "    float inv2 = 1.0f / (1.0f + p.taut * g2);\n"
        "    float4 dc = dual[idx];\n"
        "    dual[idx] = float4((dc.x + p.taut * fx.x) * inv1,\n"
        "                       (dc.y + p.taut * fy.x) * inv1,\n"
        "                       (dc.z + p.taut * fx.y) * inv2,\n"
        "                       (dc.w + p.taut * fy.y) * inv2);\n"
        "}\n"
        "\n"
        "static inline float2 vis_med9_f2(thread float2 a[9]) {\n"
        "#define MSWAP2(i, j) { float2 lo = min(a[i], a[j]); float2 hi = max(a[i], a[j]); a[i] = lo; a[j] = hi; }\n"
        "    MSWAP2(0, 1); MSWAP2(1, 2); MSWAP2(0, 1);\n"
        "    MSWAP2(3, 4); MSWAP2(4, 5); MSWAP2(3, 4);\n"
        "    MSWAP2(6, 7); MSWAP2(7, 8); MSWAP2(6, 7);\n"
        "    MSWAP2(0, 3); MSWAP2(3, 6);\n"
        "    MSWAP2(5, 8); MSWAP2(2, 5);\n"
        "    MSWAP2(1, 4); MSWAP2(4, 7); MSWAP2(1, 4);\n"
        "    MSWAP2(2, 4); MSWAP2(4, 6); MSWAP2(2, 4);\n"
        "#undef MSWAP2\n"
        "    return a[4];\n"
        "}\n"
        "\n"
        "kernel void vision_tvl1_median(\n"
        "    device const float2 *src [[buffer(0)]],\n"
        "    device float2 *dst [[buffer(1)]],\n"
        "    device const VisionState *st [[buffer(2)]],\n"
        "    constant PTvl1 &p [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid.x >= p.w || gid.y >= p.h) return;\n"
        "    uint xm = (gid.x > 0u) ? (gid.x - 1u) : 0u;\n"
        "    uint xp = (gid.x + 1u < p.w) ? (gid.x + 1u) : (p.w - 1u);\n"
        "    uint ym = (gid.y > 0u) ? (gid.y - 1u) : 0u;\n"
        "    uint yp = (gid.y + 1u < p.h) ? (gid.y + 1u) : (p.h - 1u);\n"
        "    ulong r0 = ulong(ym) * p.w, r1 = ulong(gid.y) * p.w, r2 = ulong(yp) * p.w;\n"
        "    float2 a[9] = {src[r0 + xm], src[r0 + gid.x], src[r0 + xp],\n"
        "                   src[r1 + xm], src[r1 + gid.x], src[r1 + xp],\n"
        "                   src[r2 + xm], src[r2 + gid.x], src[r2 + xp]};\n"
        "    dst[r1 + gid.x] = vis_med9_f2(a);\n"
        "}\n"
        "\n"
        "kernel void vision_tvl1_unpack(\n"
        "    device const float2 *flow [[buffer(0)]],\n"
        "    device float *u_out [[buffer(1)]],\n"
        "    device float *v_out [[buffer(2)]],\n"
        "    device atomic_uint *err_p [[buffer(3)]],\n"
        "    constant uint &cnt [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= cnt) return;\n"
        "    if (atomic_load_explicit(err_p, memory_order_relaxed) != 0u) return;\n"
        "    float2 uv = flow[gid];\n"
        "    if (!isfinite(uv.x) || !isfinite(uv.y)) {\n"
        "        atomic_fetch_or_explicit(err_p, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    u_out[gid] = uv.x;\n"
        "    v_out[gid] = uv.y;\n"
        "}\n"
        "\n"
        "kernel void vision_tvl1_summary(\n"
        "    device const float *u_out [[buffer(0)]],\n"
        "    device const float *v_out [[buffer(1)]],\n"
        "    device VisionState *st [[buffer(2)]],\n"
        "    device float *summary_out [[buffer(3)]],\n"
        "    constant uint2 &cfg [[buffer(4)]], // x=tot_pix, y=has_sum\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 tg_sum[VIS_RED_TG];\n"
        "    threadgroup float tg_max[VIS_RED_TG];\n"
        "    float2 sm = float2(0.0f, 0.0f);\n"
        "    float mx = 0.0f;\n"
        "    if (st->err_flags == 0u) {\n"
        "        for (uint i = tid; i < cfg.x; i += VIS_RED_TG) {\n"
        "            float u = u_out[i], v = v_out[i];\n"
        "            float ax = fabs(u), ay = fabs(v), am = max(ax, ay);\n"
        "            float m = 0.0f;\n"
        "            if (am > 0.0f) {\n"
        "                float rx = ax / am, ry = ay / am;\n"
        "                m = am * sqrt(rx * rx + ry * ry);\n"
        "            }\n"
        "            sm = df_add_f(sm, m);\n"
        "            mx = max(mx, m);\n"
        "        }\n"
        "    }\n"
        "    tg_sum[tid] = sm; tg_max[tid] = mx;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = VIS_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            tg_sum[tid] = df_add(tg_sum[tid], tg_sum[tid + s]);\n"
        "            tg_max[tid] = max(tg_max[tid], tg_max[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->s0_hi = tg_sum[0].x; st->s0_lo = tg_sum[0].y;\n"
        "        st->s1_hi = tg_max[0];   st->s1_lo = 0.0f;\n"
        "        if (cfg.y != 0u) {\n"
        "            float ef = (st->err_flags & 1u) != 0u ? 1.0f\n"
        "                       : ((st->err_flags & 2u) != 0u ? 2.0f : 0.0f);\n"
        "            summary_out[0] = (cfg.x > 0u) ? ((tg_sum[0].x + tg_sum[0].y) / float(cfg.x)) : 0.0f;\n"
        "            summary_out[1] = tg_max[0];\n"
        "            summary_out[2] = 0.0f;\n"
        "            summary_out[3] = ef;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 3: Census Transform + 4/8-Path Simdgroup-Register SGM + WTA\n"
        "kernel void vision_sgm_census(\n"
        "    device const float *img [[buffer(0)]],\n"
        "    device ulong *out [[buffer(1)]],\n"
        "    device const VisionState *st [[buffer(2)]],\n"
        "    constant PSgm &p [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    // Stage 24x22 halo tile in 2.1 KiB TG SRAM (covers both 5x5 and 7x9!)\n"
        "    threadgroup float tile[22 * 24];\n"
        "    const int x0 = int(tgid.x * 16u) - 4;\n"
        "    const int y0 = int(tgid.y * 16u) - 3;\n"
        "    const uint tid = lid.y * 16u + lid.x;\n"
        "    for (uint idx = tid; idx < 22u * 24u; idx += 256u) {\n"
        "        uint ly = idx / 24u, lx = idx - ly * 24u;\n"
        "        int sy = clamp(y0 + int(ly), 0, int(p.h) - 1);\n"
        "        int sx = clamp(x0 + int(lx), 0, int(p.w) - 1);\n"
        "        tile[idx] = img[ulong(sy) * p.w + uint(sx)];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint gx = tgid.x * 16u + lid.x;\n"
        "    uint gy = tgid.y * 16u + lid.y;\n"
        "    if (gx >= p.w || gy >= p.h) return;\n"
        "    const int ry = (p.census_7x9 != 0u) ? 3 : 2;\n"
        "    const int rx = (p.census_7x9 != 0u) ? 4 : 2;\n"
        "    const int cy = int(lid.y) + 3, cx = int(lid.x) + 4;\n"
        "    const float center = tile[uint(cy) * 24u + uint(cx)];\n"
        "    ulong bits = 0ul;\n"
        "    uint b = 0u;\n"
        "    for (int dy = -ry; dy <= ry; dy++) {\n"
        "        uint row_off = uint(cy + dy) * 24u;\n"
        "        for (int dx = -rx; dx <= rx; dx++) {\n"
        "            if (dy == 0 && dx == 0) continue;\n"
        "            if (tile[row_off + uint(cx + dx)] < center) bits |= (1ul << b);\n"
        "            b++;\n"
        "        }\n"
        "    }\n"
        "    out[ulong(gy) * p.w + gx] = bits;\n"
        "}\n"
        "\n"
        "// One 32-thread simdgroup per scanline (128 threads/TG = 4 scanlines/TG).\n"
        "// Contiguous M = d_pad / 32 disparities per thread in scalar registers.\n"
        "static inline ulong vis_shuf_up_u64(ulong v, bool c5x5) {\n"
        "    uint lo = simd_shuffle_up(uint(v), 1u);\n"
        "    uint hi = c5x5 ? 0u : simd_shuffle_up(uint(v >> 32ul), 1u);\n"
        "    return ulong(lo) | (ulong(hi) << 32ul);\n"
        "}\n"
        "\n"
        "static inline ulong vis_shuf_dn_u64(ulong v, bool c5x5) {\n"
        "    uint lo = simd_shuffle_down(uint(v), 1u);\n"
        "    uint hi = c5x5 ? 0u : simd_shuffle_down(uint(v >> 32ul), 1u);\n"
        "    return ulong(lo) | (ulong(hi) << 32ul);\n"
        "}\n"
        "\n"
        "kernel void vision_sgm_path(\n"
        "    device const ulong *c_l [[buffer(0)]],\n"
        "    device const ulong *c_r [[buffer(1)]],\n"
        "    device ushort *s_vol [[buffer(2)]],\n"
        "    device uchar *tmp0 [[buffer(3)]],\n"
        "    device uchar *tmp1 [[buffer(4)]],\n"
        "    device uchar *tmp2 [[buffer(5)]],\n"
        "    device const VisionState *st [[buffer(6)]],\n"
        "    constant PSgm &p [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    ushort sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    ushort sl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint li = tgid * 4u + uint(sg_id);\n"
        "    if (li >= p.n_lines) return;\n"
        "    const int W = int(p.w), H = int(p.h);\n"
        "    int sy = 0, sx = 0;\n"
        "    if (p.dy == 0 && p.dx == 1)       { sy = int(li); sx = 0; }\n"
        "    else if (p.dy == 0 && p.dx == -1) { sy = int(li); sx = W - 1; }\n"
        "    else if (p.dy == 1 && p.dx == 0)  { sy = 0;       sx = int(li); }\n"
        "    else if (p.dy == -1 && p.dx == 0) { sy = H - 1;   sx = int(li); }\n"
        "    else if (p.dy == 1 && p.dx == 1) {\n"
        "        if (li < p.w) { sy = 0; sx = int(li); }\n"
        "        else          { sy = int(li - p.w + 1u); sx = 0; }\n"
        "    } else if (p.dy == -1 && p.dx == -1) {\n"
        "        if (li < p.w) { sy = H - 1; sx = int(li); }\n"
        "        else          { sy = int(p.h - 1u - (li - p.w + 1u)); sx = W - 1; }\n"
        "    } else if (p.dy == 1 && p.dx == -1) {\n"
        "        if (li < p.w) { sy = 0; sx = int(li); }\n"
        "        else          { sy = int(li - p.w + 1u); sx = W - 1; }\n"
        "    } else {\n"
        "        if (li < p.w) { sy = H - 1; sx = int(li); }\n"
        "        else          { sy = int(p.h - 1u - (li - p.w + 1u)); sx = 0; }\n"
        "    }\n"
        "    const uint m = p.m_per_th;\n"
        "    const uint d_base = uint(sl) * m;\n"
        "    const bool is_lr = (p.dy == 0 && p.dx == 1);\n"
        "    const bool is_rl = (p.dy == 0 && p.dx == -1);\n"
        "    const bool c5x5 = (p.census_7x9 == 0u);\n"
        "    const bool vec4 = (m == 4u) && ((p.d & 3u) == 0u) && (d_base < p.d);\n"
        "    const bool vec2 = (m == 2u) && ((p.d & 1u) == 0u) && (d_base < p.d);\n"
        "    ushort L[8];\n"
        "    ulong cr_win[8];\n"
        "    for (uint k = 0u; k < 8u; k++) { L[k] = 0xFFFFu; cr_win[k] = 0ul; }\n"
        "    bool is_start = true;\n"
        "    while (sy >= 0 && sy < H && sx >= 0 && sx < W) {\n"
        "        const ulong row_pix = ulong(sy) * p.w;\n"
        "        const ulong cl = c_l[row_pix + uint(sx)];\n"
        "        device const ulong *cr_row = c_r + row_pix;\n"
        "        if (is_lr) {\n"
        "            ulong carry = vis_shuf_up_u64(cr_win[m - 1u], c5x5);\n"
        "            for (int k = int(m) - 1; k > 0; k--) cr_win[k] = cr_win[k - 1];\n"
        "            cr_win[0] = (sl == 0u) ? cr_row[uint(sx)] : carry;\n"
        "        } else if (is_rl) {\n"
        "            if (is_start) {\n"
        "                for (uint k = 0u; k < m; k++) {\n"
        "                    uint dk = d_base + k;\n"
        "                    cr_win[k] = (uint(sx) >= dk) ? cr_row[uint(sx) - dk] : 0ul;\n"
        "                }\n"
        "            } else {\n"
        "                ulong carry = vis_shuf_dn_u64(cr_win[0], c5x5);\n"
        "                for (uint k = 0u; k + 1u < m; k++) cr_win[k] = cr_win[k + 1u];\n"
        "                uint dhi = d_base + m - 1u;\n"
        "                cr_win[m - 1u] = (sl == 31u) ? ((uint(sx) >= dhi) ? cr_row[uint(sx) - dhi] : 0ul) : carry;\n"
        "            }\n"
        "        }\n"
        "        if (is_start) {\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                uint dk = d_base + k;\n"
        "                if (dk < p.d) {\n"
        "                    uint cost = p.max_bits;\n"
        "                    if (uint(sx) >= dk) {\n"
        "                        ulong crv = (is_lr || is_rl) ? cr_win[k] : cr_row[uint(sx) - dk];\n"
        "                        cost = c5x5 ? uint(popcount(uint(cl) ^ uint(crv))) : uint(popcount(cl ^ crv));\n"
        "                    }\n"
        "                    L[k] = ushort(cost);\n"
        "                } else {\n"
        "                    L[k] = 0xFFFFu;\n"
        "                }\n"
        "            }\n"
        "            is_start = false;\n"
        "        } else {\n"
        "            ushort my_min = 0xFFFFu;\n"
        "            for (uint k = 0u; k < m; k++) my_min = min(my_min, L[k]);\n"
        "            ushort min_prev = simd_min(my_min);\n"
        "            ushort sh_up = simd_shuffle_up(L[m - 1u], 1u);\n"
        "            ushort sh_dn = simd_shuffle_down(L[0], 1u);\n"
        "            ushort prev_m1 = (sl > 0u) ? sh_up : 0xFFFFu;\n"
        "            ushort next_p1 = (sl < 31u) ? sh_dn : 0xFFFFu;\n"
        "            ushort Ln[8];\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                uint dk = d_base + k;\n"
        "                if (dk < p.d) {\n"
        "                    ushort lm1 = (k == 0u) ? prev_m1 : L[k - 1u];\n"
        "                    ushort lp1 = (k + 1u == m) ? next_p1 : L[k + 1u];\n"
        "                    uint bp = min(min(uint(L[k]), uint(lm1) + p.pen1),\n"
        "                                  min(uint(lp1) + p.pen1, uint(min_prev) + p.pen2));\n"
        "                    uint cost = p.max_bits;\n"
        "                    if (uint(sx) >= dk) {\n"
        "                        ulong crv = (is_lr || is_rl) ? cr_win[k] : cr_row[uint(sx) - dk];\n"
        "                        cost = c5x5 ? uint(popcount(uint(cl) ^ uint(crv))) : uint(popcount(cl ^ crv));\n"
        "                    }\n"
        "                    Ln[k] = ushort(cost + bp - uint(min_prev));\n"
        "                } else {\n"
        "                    Ln[k] = 0xFFFFu;\n"
        "                }\n"
        "            }\n"
        "            for (uint k = 0u; k < m; k++) L[k] = Ln[k];\n"
        "        }\n"
        "        const ulong base_off = (row_pix + uint(sx)) * p.d;\n"
        "        if (vec4) {\n"
        "            if (p.mode == 0u) {\n"
        "                ((device uchar4 *)(tmp0 + base_off))[sl] = uchar4(L[0], L[1], L[2], L[3]);\n"
        "            } else if (p.mode == 1u) {\n"
        "                uchar4 a = ((device const uchar4 *)(tmp0 + base_off))[sl];\n"
        "                uchar4 b = ((device const uchar4 *)(tmp1 + base_off))[sl];\n"
        "                uchar4 c = ((device const uchar4 *)(tmp2 + base_off))[sl];\n"
        "                ((device ushort4 *)(s_vol + base_off))[sl] = ushort4(a) + ushort4(b) + ushort4(c) + ushort4(L[0], L[1], L[2], L[3]);\n"
        "            } else if (p.mode == 2u) {\n"
        "                uchar4 a = ((device const uchar4 *)(tmp0 + base_off))[sl];\n"
        "                uchar4 b = ((device const uchar4 *)(tmp1 + base_off))[sl];\n"
        "                uchar4 c = ((device const uchar4 *)(tmp2 + base_off))[sl];\n"
        "                device ushort4 *sp = (device ushort4 *)(s_vol + base_off);\n"
        "                sp[sl] = sp[sl] + ushort4(a) + ushort4(b) + ushort4(c) + ushort4(L[0], L[1], L[2], L[3]);\n"
        "            } else if (p.mode == 3u) {\n"
        "                ((device ushort4 *)(s_vol + base_off))[sl] = ushort4(L[0], L[1], L[2], L[3]);\n"
        "            } else {\n"
        "                ((device ushort4 *)(s_vol + base_off))[sl] += ushort4(L[0], L[1], L[2], L[3]);\n"
        "            }\n"
        "        } else if (vec2) {\n"
        "            if (p.mode == 0u) {\n"
        "                ((device uchar2 *)(tmp0 + base_off))[sl] = uchar2(L[0], L[1]);\n"
        "            } else if (p.mode == 1u) {\n"
        "                uchar2 a = ((device const uchar2 *)(tmp0 + base_off))[sl];\n"
        "                uchar2 b = ((device const uchar2 *)(tmp1 + base_off))[sl];\n"
        "                uchar2 c = ((device const uchar2 *)(tmp2 + base_off))[sl];\n"
        "                ((device ushort2 *)(s_vol + base_off))[sl] = ushort2(a) + ushort2(b) + ushort2(c) + ushort2(L[0], L[1]);\n"
        "            } else if (p.mode == 2u) {\n"
        "                uchar2 a = ((device const uchar2 *)(tmp0 + base_off))[sl];\n"
        "                uchar2 b = ((device const uchar2 *)(tmp1 + base_off))[sl];\n"
        "                uchar2 c = ((device const uchar2 *)(tmp2 + base_off))[sl];\n"
        "                device ushort2 *sp = (device ushort2 *)(s_vol + base_off);\n"
        "                sp[sl] = sp[sl] + ushort2(a) + ushort2(b) + ushort2(c) + ushort2(L[0], L[1]);\n"
        "            } else if (p.mode == 3u) {\n"
        "                ((device ushort2 *)(s_vol + base_off))[sl] = ushort2(L[0], L[1]);\n"
        "            } else {\n"
        "                ((device ushort2 *)(s_vol + base_off))[sl] += ushort2(L[0], L[1]);\n"
        "            }\n"
        "        } else if (p.mode == 0u) {\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                uint dk = d_base + k;\n"
        "                if (dk < p.d) tmp0[base_off + dk] = uchar(L[k]);\n"
        "            }\n"
        "        } else if (p.mode == 1u) {\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                uint dk = d_base + k;\n"
        "                if (dk < p.d) {\n"
        "                    ulong oi = base_off + dk;\n"
        "                    s_vol[oi] = ushort(tmp0[oi]) + ushort(tmp1[oi]) + ushort(tmp2[oi]) + L[k];\n"
        "                }\n"
        "            }\n"
        "        } else if (p.mode == 2u) {\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                uint dk = d_base + k;\n"
        "                if (dk < p.d) {\n"
        "                    ulong oi = base_off + dk;\n"
        "                    s_vol[oi] = s_vol[oi] + ushort(tmp0[oi]) + ushort(tmp1[oi]) + ushort(tmp2[oi]) + L[k];\n"
        "                }\n"
        "            }\n"
        "        } else if (p.mode == 3u) {\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                uint dk = d_base + k;\n"
        "                if (dk < p.d) s_vol[base_off + dk] = L[k];\n"
        "            }\n"
        "        } else {\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                uint dk = d_base + k;\n"
        "                if (dk < p.d) s_vol[base_off + dk] += L[k];\n"
        "            }\n"
        "        }\n"
        "        sy += p.dy; sx += p.dx;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vision_sgm_wta_r(\n"
        "    device const ushort *s_vol [[buffer(0)]],\n"
        "    device ushort *disp_r [[buffer(1)]],\n"
        "    device const VisionState *st [[buffer(2)]],\n"
        "    constant PSgm &p [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    ushort sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    ushort sl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint pix = tgid * 4u + uint(sg_id);\n"
        "    const uint tot = p.w * p.h;\n"
        "    if (pix >= tot) return;\n"
        "    const uint y = pix / p.w, xr = pix - y * p.w;\n"
        "    const uint d_lim = min(p.d, p.w - xr);\n"
        "    const ulong row_base = ulong(y) * p.w * p.d;\n"
        "    uint best_pack = 0xFFFFFFFFu;\n"
        "    for (uint dk = uint(sl); dk < d_lim; dk += 32u) {\n"
        "        uint c = uint(s_vol[row_base + ulong(xr + dk) * p.d + dk]);\n"
        "        uint pk = (c << 16u) | dk;\n"
        "        best_pack = min(best_pack, pk);\n"
        "    }\n"
        "    uint win_pk = simd_min(best_pack);\n"
        "    if (sl == 0u) disp_r[pix] = ushort(win_pk & 0xFFFFu);\n"
        "}\n"
        "\n"
        "kernel void vision_sgm_wta_l(\n"
        "    device const ushort *s_vol [[buffer(0)]],\n"
        "    device const ushort *disp_r [[buffer(1)]],\n"
        "    device float *disp_out [[buffer(2)]],\n"
        "    device const VisionState *st [[buffer(3)]],\n"
        "    constant PSgm &p [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    ushort sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    ushort sl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint pix = tgid * 4u + uint(sg_id);\n"
        "    const uint tot = p.w * p.h;\n"
        "    if (pix >= tot) return;\n"
        "    const uint y = pix / p.w, x = pix - y * p.w;\n"
        "    const ulong base_off = ulong(pix) * p.d;\n"
        "    uint best_pack = 0xFFFFFFFFu;\n"
        "    for (uint dk = uint(sl); dk < p.d; dk += 32u) {\n"
        "        uint c = uint(s_vol[base_off + dk]);\n"
        "        best_pack = min(best_pack, (c << 16u) | dk);\n"
        "    }\n"
        "    uint win_pk = simd_min(best_pack);\n"
        "    uint best_c = win_pk >> 16u;\n"
        "    uint best_d = win_pk & 0xFFFFu;\n"
        "    uint sec_c = 0xFFFFu;\n"
        "    if (p.uniq_ratio > 0.0f && p.d > 2u) {\n"
        "        for (uint dk = uint(sl); dk < p.d; dk += 32u) {\n"
        "            uint diff = (dk >= best_d) ? (dk - best_d) : (best_d - dk);\n"
        "            if (diff > 1u) sec_c = min(sec_c, uint(s_vol[base_off + dk]));\n"
        "        }\n"
        "    }\n"
        "    uint g_sec = simd_min(sec_c);\n"
        "    if (sl == 0u) {\n"
        "        bool valid = true;\n"
        "        if (p.uniq_ratio > 0.0f && p.d > 2u && g_sec != 0xFFFFu) {\n"
        "            float bc = float(best_c);\n"
        "            if (float(g_sec) < bc + bc * p.uniq_ratio) valid = false;\n"
        "        }\n"
        "        if (valid && p.lr_check != 0u) {\n"
        "            if (x < best_d) {\n"
        "                valid = false;\n"
        "            } else {\n"
        "                uint dr = uint(disp_r[ulong(y) * p.w + (x - best_d)]);\n"
        "                uint ad = (best_d >= dr) ? (best_d - dr) : (dr - best_d);\n"
        "                if (ad > p.lr_max_diff) valid = false;\n"
        "            }\n"
        "        }\n"
        "        if (!valid) {\n"
        "            disp_out[pix] = VIS_DISP_INVALID;\n"
        "        } else {\n"
        "            float disp = float(best_d);\n"
        "            if (p.subpixel != 0u && best_d > 0u && best_d + 1u < p.d) {\n"
        "                float cp = float(s_vol[base_off + best_d - 1u]);\n"
        "                float cc = float(best_c);\n"
        "                float cn = float(s_vol[base_off + best_d + 1u]);\n"
        "                float denom = 2.0f * (cp - 2.0f * cc + cn);\n"
        "                if (denom > 0.0f) disp += (cp - cn) / denom;\n"
        "            }\n"
        "            disp_out[pix] = disp;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vision_sgm_summary(\n"
        "    device const float *disp_out [[buffer(0)]],\n"
        "    device VisionState *st [[buffer(1)]],\n"
        "    device float *summary_out [[buffer(2)]],\n"
        "    constant uint2 &cfg [[buffer(3)]], // x=tot_pix, y=has_sum\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_cnt[VIS_RED_TG];\n"
        "    threadgroup float2 tg_sum[VIS_RED_TG];\n"
        "    uint c = 0u;\n"
        "    float2 ds = float2(0.0f, 0.0f);\n"
        "    if (st->err_flags == 0u) {\n"
        "        for (uint i = tid; i < cfg.x; i += VIS_RED_TG) {\n"
        "            float v = disp_out[i];\n"
        "            if (v >= 0.0f) {\n"
        "                c += 1u;\n"
        "                ds = df_add_f(ds, v);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    tg_cnt[tid] = c; tg_sum[tid] = ds;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = VIS_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            tg_cnt[tid] += tg_cnt[tid + s];\n"
        "            tg_sum[tid] = df_add(tg_sum[tid], tg_sum[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->u32_count = tg_cnt[0];\n"
        "        st->s0_hi = tg_sum[0].x; st->s0_lo = tg_sum[0].y;\n"
        "        if (cfg.y != 0u) {\n"
        "            float ef = (st->err_flags & 1u) != 0u ? 1.0f\n"
        "                       : ((st->err_flags & 2u) != 0u ? 2.0f : 0.0f);\n"
        "            summary_out[0] = float(tg_cnt[0]);\n"
        "            summary_out[1] = (tg_cnt[0] > 0u) ? ((tg_sum[0].x + tg_sum[0].y) / float(tg_cnt[0])) : 0.0f;\n"
        "            summary_out[2] = 0.0f;\n"
        "            summary_out[3] = ef;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 4 Batched Homography & Fundamental RANSAC + Single-CB LM
// ---------------------------------------------------------------------------

static NSString *vision_msl_part3(void)
{
    static const char *s =
        "static inline void vis_philox4x32_10(uint c0, uint c1, uint c2, uint c3,\n"
        "                                     uint k0, uint k1, thread uint out[4]) {\n"
        "    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;\n"
        "    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;\n"
        "    for (int step = 0; step < 10; step++) {\n"
        "        ulong pr0 = ulong(M0) * ulong(c0);\n"
        "        ulong pr1 = ulong(M1) * ulong(c2);\n"
        "        uint nc0 = uint(pr1 >> 32u) ^ c1 ^ k0;\n"
        "        uint nc1 = uint(pr1);\n"
        "        uint nc2 = uint(pr0 >> 32u) ^ c3 ^ k1;\n"
        "        uint nc3 = uint(pr0);\n"
        "        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;\n"
        "        k0 += W0; k1 += W1;\n"
        "    }\n"
        "    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;\n"
        "}\n"
        "\n"
        "static inline void vis_sample_distinct(uint hyp_idx, uint tag, uint k0,\n"
        "                                       uint k1, uint n_corr, uint k,\n"
        "                                       thread uint idx_out[8]) {\n"
        "    uint r0[4], r1[4];\n"
        "    vis_philox4x32_10(hyp_idx, 0u, VIS_PHILOX_MAGIC, tag, k0, k1, r0);\n"
        "    if (k > 4u) vis_philox4x32_10(hyp_idx, 1u, VIS_PHILOX_MAGIC, tag, k0, k1, r1);\n"
        "    for (uint i = 0u; i < k; i++) {\n"
        "        uint raw = (i < 4u) ? r0[i] : r1[i - 4u];\n"
        "        uint cand = raw % n_corr;\n"
        "        for (uint probe = 0u; probe < k; probe++) {\n"
        "            bool dup = false;\n"
        "            for (uint j = 0u; j < i; j++) {\n"
        "                if (idx_out[j] == cand) { dup = true; break; }\n"
        "            }\n"
        "            if (!dup) break;\n"
        "            cand = (cand + 1u < n_corr) ? (cand + 1u) : 0u;\n"
        "        }\n"
        "        idx_out[i] = cand;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void vis_canonicalize_m3(thread float m[9]) {\n"
        "    float n2 = 0.0f, amax = -1.0f;\n"
        "    uint kmax = 0u;\n"
        "    for (uint i = 0u; i < 9u; i++) {\n"
        "        n2 = fma(m[i], m[i], n2);\n"
        "        float a = fabs(m[i]);\n"
        "        if (a > amax) { amax = a; kmax = i; }\n"
        "    }\n"
        "    if (!(n2 > 0.0f) || !isfinite(n2)) return;\n"
        "    float inv_n = 1.0f / sqrt(n2);\n"
        "    if (m[kmax] < 0.0f) inv_n = -inv_n;\n"
        "    for (uint i = 0u; i < 9u; i++) m[i] *= inv_n;\n"
        "}\n"
        "\n"
        "static inline float vis_det_3x3(thread const float m[9]) {\n"
        "    return m[0] * (m[4] * m[8] - m[5] * m[7]) -\n"
        "           m[1] * (m[3] * m[8] - m[5] * m[6]) +\n"
        "           m[2] * (m[3] * m[7] - m[4] * m[6]);\n"
        "}\n"
        "\n"
        "static inline bool vis_invert_3x3(thread const float m[9], thread float inv[9]) {\n"
        "    float c00 = m[4] * m[8] - m[5] * m[7];\n"
        "    float c01 = -(m[3] * m[8] - m[5] * m[6]);\n"
        "    float c02 = m[3] * m[7] - m[4] * m[6];\n"
        "    float det = m[0] * c00 + m[1] * c01 + m[2] * c02;\n"
        "    if (!isfinite(det) || fabs(det) < 1e-12f) return false;\n"
        "    float id = 1.0f / det;\n"
        "    inv[0] = c00 * id;\n"
        "    inv[1] = -(m[1] * m[8] - m[2] * m[7]) * id;\n"
        "    inv[2] = (m[1] * m[5] - m[2] * m[4]) * id;\n"
        "    inv[3] = c01 * id;\n"
        "    inv[4] = (m[0] * m[8] - m[2] * m[6]) * id;\n"
        "    inv[5] = -(m[0] * m[5] - m[2] * m[3]) * id;\n"
        "    inv[6] = c02 * id;\n"
        "    inv[7] = -(m[0] * m[7] - m[1] * m[6]) * id;\n"
        "    inv[8] = (m[0] * m[4] - m[1] * m[3]) * id;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline bool vis_hartley_norm(thread const float *xs, thread const float *ys,\n"
        "                                    int n, thread float *u, thread float *v,\n"
        "                                    thread float &cx_o, thread float &cy_o,\n"
        "                                    thread float &s_o) {\n"
        "    float cx = 0.0f, cy = 0.0f;\n"
        "    for (int i = 0; i < n; i++) { cx += xs[i]; cy += ys[i]; }\n"
        "    cx /= float(n); cy /= float(n);\n"
        "    float md = 0.0f;\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        float dx = xs[i] - cx, dy = ys[i] - cy;\n"
        "        md += sqrt(dx * dx + dy * dy);\n"
        "    }\n"
        "    md /= float(n);\n"
        "    if (!(md > 1e-8f) || !isfinite(md)) return false;\n"
        "    float sc = 1.4142135623730950488f / md;\n"
        "    for (int i = 0; i < n; i++) { u[i] = (xs[i] - cx) * sc; v[i] = (ys[i] - cy) * sc; }\n"
        "    cx_o = cx; cy_o = cy; s_o = sc;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline bool vis_nullspace_nx9(thread float A[72], int nrows,\n"
        "                                     thread float nv0[9], thread float nv1[9],\n"
        "                                     bool want_two) {\n"
        "    int perm[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};\n"
        "    for (int k = 0; k < nrows; k++) {\n"
        "        int pr = k, pc = k;\n"
        "        float best = -1.0f;\n"
        "        for (int r = k; r < nrows; r++) {\n"
        "            for (int c = k; c < 9; c++) {\n"
        "                float a = fabs(A[r * 9 + c]);\n"
        "                if (a > best) { best = a; pr = r; pc = c; }\n"
        "            }\n"
        "        }\n"
        "        if (!(best > 1e-10f) || !isfinite(best)) return false;\n"
        "        if (pr != k) {\n"
        "            for (int c = 0; c < 9; c++) {\n"
        "                float t = A[k * 9 + c]; A[k * 9 + c] = A[pr * 9 + c]; A[pr * 9 + c] = t;\n"
        "            }\n"
        "        }\n"
        "        if (pc != k) {\n"
        "            for (int r = 0; r < nrows; r++) {\n"
        "                float t = A[r * 9 + k]; A[r * 9 + k] = A[r * 9 + pc]; A[r * 9 + pc] = t;\n"
        "            }\n"
        "            int tc = perm[k]; perm[k] = perm[pc]; perm[pc] = tc;\n"
        "        }\n"
        "        float inv_p = 1.0f / A[k * 9 + k];\n"
        "        for (int c = k; c < 9; c++) A[k * 9 + c] *= inv_p;\n"
        "        for (int r = 0; r < nrows; r++) {\n"
        "            if (r == k) continue;\n"
        "            float f = A[r * 9 + k];\n"
        "            if (f == 0.0f) continue;\n"
        "            for (int c = k; c < 9; c++) A[r * 9 + c] -= f * A[k * 9 + c];\n"
        "        }\n"
        "    }\n"
        "    for (int i = 0; i < 9; i++) nv0[i] = 0.0f;\n"
        "    nv0[perm[8]] = 1.0f;\n"
        "    for (int r = 0; r < nrows; r++) nv0[perm[r]] = -A[r * 9 + 8];\n"
        "    vis_canonicalize_m3(nv0);\n"
        "    if (want_two) {\n"
        "        for (int i = 0; i < 9; i++) nv1[i] = 0.0f;\n"
        "        nv1[perm[7]] = 1.0f;\n"
        "        for (int r = 0; r < nrows; r++) nv1[perm[r]] = -A[r * 9 + 7];\n"
        "        vis_canonicalize_m3(nv1);\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline void vis_sym_eig_3x3(thread const float a_in[6],\n"
        "                                   thread float eval[3], thread float V[9]) {\n"
        "    float A[9] = {a_in[0], a_in[1], a_in[2],\n"
        "                  a_in[1], a_in[3], a_in[4],\n"
        "                  a_in[2], a_in[4], a_in[5]};\n"
        "    float Q[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};\n"
        "    const int pq0[3] = {0, 0, 1};\n"
        "    const int pq1[3] = {1, 2, 2};\n"
        "    for (int sw = 0; sw < 15; sw++) {\n"
        "        for (int k = 0; k < 3; k++) {\n"
        "            int p = pq0[k], q = pq1[k];\n"
        "            float apq = A[p * 3 + q];\n"
        "            if (fabs(apq) <= 1e-15f) continue;\n"
        "            float tau = (A[q * 3 + q] - A[p * 3 + p]) / (2.0f * apq);\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                    : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = 1.0f / sqrt(1.0f + t * t);\n"
        "            float s = t * c;\n"
        "            A[p * 3 + p] -= t * apq;\n"
        "            A[q * 3 + q] += t * apq;\n"
        "            A[p * 3 + q] = 0.0f; A[q * 3 + p] = 0.0f;\n"
        "            int r = 3 - p - q;\n"
        "            float arp = A[r * 3 + p], arq = A[r * 3 + q];\n"
        "            A[r * 3 + p] = A[p * 3 + r] = c * arp - s * arq;\n"
        "            A[r * 3 + q] = A[q * 3 + r] = s * arp + c * arq;\n"
        "            for (int i = 0; i < 3; i++) {\n"
        "                float qip = Q[i * 3 + p], qiq = Q[i * 3 + q];\n"
        "                Q[i * 3 + p] = c * qip - s * qiq;\n"
        "                Q[i * 3 + q] = s * qip + c * qiq;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    int ord[3] = {0, 1, 2};\n"
        "    float ev[3] = {A[0], A[4], A[8]};\n"
        "    if (ev[ord[0]] < ev[ord[1]]) { int t = ord[0]; ord[0] = ord[1]; ord[1] = t; }\n"
        "    if (ev[ord[1]] < ev[ord[2]]) { int t = ord[1]; ord[1] = ord[2]; ord[2] = t; }\n"
        "    if (ev[ord[0]] < ev[ord[1]]) { int t = ord[0]; ord[0] = ord[1]; ord[1] = t; }\n"
        "    for (int j = 0; j < 3; j++) {\n"
        "        eval[j] = max(ev[ord[j]], 0.0f);\n"
        "        for (int i = 0; i < 3; i++) V[i * 3 + j] = Q[i * 3 + ord[j]];\n"
        "    }\n"
        "    if (vis_det_3x3(V) < 0.0f) { V[2] = -V[2]; V[5] = -V[5]; V[8] = -V[8]; }\n"
        "}\n"
        "\n"
        "static inline bool vis_enforce_rank2(thread float F[9]) {\n"
        "    float ft_f[6];\n"
        "    ft_f[0] = F[0]*F[0] + F[3]*F[3] + F[6]*F[6];\n"
        "    ft_f[1] = F[0]*F[1] + F[3]*F[4] + F[6]*F[7];\n"
        "    ft_f[2] = F[0]*F[2] + F[3]*F[5] + F[6]*F[8];\n"
        "    ft_f[3] = F[1]*F[1] + F[4]*F[4] + F[7]*F[7];\n"
        "    ft_f[4] = F[1]*F[2] + F[4]*F[5] + F[7]*F[8];\n"
        "    ft_f[5] = F[2]*F[2] + F[5]*F[5] + F[8]*F[8];\n"
        "    float ev[3], V[9];\n"
        "    vis_sym_eig_3x3(ft_f, ev, V);\n"
        "    if (!(ev[0] > 1e-18f) || !(ev[1] > 1e-18f)) return false;\n"
        "    float v2[3] = {V[2], V[5], V[8]};\n"
        "    float fv2[3] = {F[0]*v2[0] + F[1]*v2[1] + F[2]*v2[2],\n"
        "                    F[3]*v2[0] + F[4]*v2[1] + F[5]*v2[2],\n"
        "                    F[6]*v2[0] + F[7]*v2[1] + F[8]*v2[2]};\n"
        "    for (int i = 0; i < 3; i++)\n"
        "        for (int j = 0; j < 3; j++) F[i * 3 + j] -= fv2[i] * v2[j];\n"
        "    vis_canonicalize_m3(F);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline void vis_denorm_f(thread const float Fn[9], float cx0, float cy0,\n"
        "                                float s0, float cx1, float cy1, float s1,\n"
        "                                thread float F_out[9]) {\n"
        "    float M[9];\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        float f0 = Fn[r*3], f1 = Fn[r*3+1], f2 = Fn[r*3+2];\n"
        "        M[r*3] = f0 * s0; M[r*3+1] = f1 * s0;\n"
        "        M[r*3+2] = -f0 * s0 * cx0 - f1 * s0 * cy0 + f2;\n"
        "    }\n"
        "    for (int c = 0; c < 3; c++) {\n"
        "        float m0 = M[c], m1 = M[3+c], m2 = M[6+c];\n"
        "        F_out[c] = s1 * m0; F_out[3+c] = s1 * m1;\n"
        "        F_out[6+c] = -s1 * cx1 * m0 - s1 * cy1 * m1 + m2;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float vis_cbrt(float x) {\n"
        "    return (x >= 0.0f) ? pow(x, 1.0f / 3.0f) : -pow(-x, 1.0f / 3.0f);\n"
        "}\n"
        "\n"
        "static inline int vis_solve_cubic(float a, float b, float c, float d,\n"
        "                                  thread float roots[3]) {\n"
        "    if (fabs(a) < 1e-10f) {\n"
        "        if (fabs(b) < 1e-10f) {\n"
        "            if (fabs(c) < 1e-10f) return 0;\n"
        "            roots[0] = -d / c; return 1;\n"
        "        }\n"
        "        float disc = c * c - 4.0f * b * d;\n"
        "        if (disc < 0.0f) return 0;\n"
        "        float sd = sqrt(disc);\n"
        "        roots[0] = (-c - sd) / (2.0f * b);\n"
        "        roots[1] = (-c + sd) / (2.0f * b);\n"
        "        return (disc > 0.0f) ? 2 : 1;\n"
        "    }\n"
        "    float p = b / a, q = c / a, r = d / a, pd3 = p / 3.0f;\n"
        "    float Q = (p * p - 3.0f * q) / 9.0f;\n"
        "    float R = (2.0f * p * p * p - 9.0f * p * q + 27.0f * r) / 54.0f;\n"
        "    float D = R * R - Q * Q * Q;\n"
        "    if (D <= 0.0f && Q > 0.0f) {\n"
        "        float sq = sqrt(Q);\n"
        "        float arg = clamp(R / (sq * sq * sq), -1.0f, 1.0f);\n"
        "        float th = acos(arg);\n"
        "        const float two_pi = 6.28318530717958647692f;\n"
        "        roots[0] = -2.0f * sq * cos(th / 3.0f) - pd3;\n"
        "        roots[1] = -2.0f * sq * cos((th + two_pi) / 3.0f) - pd3;\n"
        "        roots[2] = -2.0f * sq * cos((th - two_pi) / 3.0f) - pd3;\n"
        "        return 3;\n"
        "    }\n"
        "    float sd = sqrt(max(D, 0.0f));\n"
        "    roots[0] = vis_cbrt(-R + sd) + vis_cbrt(-R - sd) - pd3;\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_gen_h(\n"
        "    device const float *pts0 [[buffer(0)]],\n"
        "    device const float *pts1 [[buffer(1)]],\n"
        "    device float *models_out [[buffer(2)]], // 18 floats/slot (H[9], Hi[9])\n"
        "    device uchar *valid_out [[buffer(3)]],\n"
        "    device const RansacState *st [[buffer(4)]],\n"
        "    constant PRansac &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u || gid >= p.n_slots) return;\n"
        "    uint h = p.h_start + gid;\n"
        "    uint idx[8];\n"
        "    vis_sample_distinct(h, 1u, p.k0, p.k1, p.n_corr, 4u, idx);\n"
        "    float x0[4], y0[4], x1[4], y1[4], u0[4], v0[4], u1[4], v1[4];\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        x0[i] = pts0[ulong(idx[i])*2u];     y0[i] = pts0[ulong(idx[i])*2u+1u];\n"
        "        x1[i] = pts1[ulong(idx[i])*2u];     y1[i] = pts1[ulong(idx[i])*2u+1u];\n"
        "    }\n"
        "    float cx0, cy0, s0, cx1, cy1, s1;\n"
        "    if (!vis_hartley_norm(x0, y0, 4, u0, v0, cx0, cy0, s0) ||\n"
        "        !vis_hartley_norm(x1, y1, 4, u1, v1, cx1, cy1, s1)) {\n"
        "        valid_out[gid] = 0u; return;\n"
        "    }\n"
        "    const int t0[4] = {0, 0, 0, 1}, t1[4] = {1, 1, 2, 2}, t2[4] = {2, 3, 3, 3};\n"
        "    for (int t = 0; t < 4; t++) {\n"
        "        int a = t0[t], b = t1[t], c = t2[t];\n"
        "        float ar0 = fabs((u0[b]-u0[a])*(v0[c]-v0[a]) - (v0[b]-v0[a])*(u0[c]-u0[a]));\n"
        "        float ar1 = fabs((u1[b]-u1[a])*(v1[c]-v1[a]) - (v1[b]-v1[a])*(u1[c]-u1[a]));\n"
        "        if (ar0 < 1e-4f || ar1 < 1e-4f) { valid_out[gid] = 0u; return; }\n"
        "    }\n"
        "    float A[72];\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        int r0 = (2*i)*9, r1 = (2*i+1)*9;\n"
        "        A[r0+0] = -u0[i]; A[r0+1] = -v0[i]; A[r0+2] = -1.0f;\n"
        "        A[r0+3] = 0.0f;   A[r0+4] = 0.0f;   A[r0+5] = 0.0f;\n"
        "        A[r0+6] = u1[i]*u0[i]; A[r0+7] = u1[i]*v0[i]; A[r0+8] = u1[i];\n"
        "        A[r1+0] = 0.0f;   A[r1+1] = 0.0f;   A[r1+2] = 0.0f;\n"
        "        A[r1+3] = -u0[i]; A[r1+4] = -v0[i]; A[r1+5] = -1.0f;\n"
        "        A[r1+6] = v1[i]*u0[i]; A[r1+7] = v1[i]*v0[i]; A[r1+8] = v1[i];\n"
        "    }\n"
        "    float Hn[9], dum[9];\n"
        "    if (!vis_nullspace_nx9(A, 8, Hn, dum, false)) { valid_out[gid] = 0u; return; }\n"
        "    float inv_s1 = 1.0f / s1, M[9], H[9], Hi[9];\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        float h0 = Hn[r*3], h1 = Hn[r*3+1], h2 = Hn[r*3+2];\n"
        "        M[r*3] = h0*s0; M[r*3+1] = h1*s0;\n"
        "        M[r*3+2] = -h0*s0*cx0 - h1*s0*cy0 + h2;\n"
        "    }\n"
        "    for (int c = 0; c < 3; c++) {\n"
        "        float m0 = M[c], m1 = M[3+c], m2 = M[6+c];\n"
        "        H[c] = m0*inv_s1 + cx1*m2; H[3+c] = m1*inv_s1 + cy1*m2; H[6+c] = m2;\n"
        "    }\n"
        "    vis_canonicalize_m3(H);\n"
        "    if (!vis_invert_3x3(H, Hi)) { valid_out[gid] = 0u; return; }\n"
        "    device float *dst = models_out + ulong(gid) * 18u;\n"
        "    for (int i = 0; i < 9; i++) { dst[i] = H[i]; dst[9 + i] = Hi[i]; }\n"
        "    valid_out[gid] = 1u;\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_gen_f(\n"
        "    device const float *pts0 [[buffer(0)]],\n"
        "    device const float *pts1 [[buffer(1)]],\n"
        "    device float *models_out [[buffer(2)]], // 9 floats/slot\n"
        "    device uchar *valid_out [[buffer(3)]],\n"
        "    device const RansacState *st [[buffer(4)]],\n"
        "    constant PRansac &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint n_hyps = p.h_end - p.h_start;\n"
        "    if (gid >= n_hyps) return;\n"
        "    const uint h = p.h_start + gid;\n"
        "    if (p.is_7pt == 0u) {\n"
        "        uint idx[8];\n"
        "        vis_sample_distinct(h, 2u, p.k0, p.k1, p.n_corr, 8u, idx);\n"
        "        float x0[8], y0[8], x1[8], y1[8], u0[8], v0[8], u1[8], v1[8];\n"
        "        for (int i = 0; i < 8; i++) {\n"
        "            x0[i] = pts0[ulong(idx[i])*2u]; y0[i] = pts0[ulong(idx[i])*2u+1u];\n"
        "            x1[i] = pts1[ulong(idx[i])*2u]; y1[i] = pts1[ulong(idx[i])*2u+1u];\n"
        "        }\n"
        "        float cx0, cy0, s0, cx1, cy1, s1;\n"
        "        if (!vis_hartley_norm(x0, y0, 8, u0, v0, cx0, cy0, s0) ||\n"
        "            !vis_hartley_norm(x1, y1, 8, u1, v1, cx1, cy1, s1)) {\n"
        "            valid_out[gid] = 0u; return;\n"
        "        }\n"
        "        float A[72];\n"
        "        for (int i = 0; i < 8; i++) {\n"
        "            int r = i * 9;\n"
        "            A[r+0] = u1[i]*u0[i]; A[r+1] = u1[i]*v0[i]; A[r+2] = u1[i];\n"
        "            A[r+3] = v1[i]*u0[i]; A[r+4] = v1[i]*v0[i]; A[r+5] = v1[i];\n"
        "            A[r+6] = u0[i];       A[r+7] = v0[i];       A[r+8] = 1.0f;\n"
        "        }\n"
        "        float Fn[9], F[9], dum[9];\n"
        "        if (!vis_nullspace_nx9(A, 8, Fn, dum, false) || !vis_enforce_rank2(Fn)) {\n"
        "            valid_out[gid] = 0u; return;\n"
        "        }\n"
        "        vis_denorm_f(Fn, cx0, cy0, s0, cx1, cy1, s1, F);\n"
        "        vis_canonicalize_m3(F);\n"
        "        device float *dst = models_out + ulong(gid) * 9u;\n"
        "        for (int i = 0; i < 9; i++) dst[i] = F[i];\n"
        "        valid_out[gid] = 1u;\n"
        "    } else {\n"
        "        const uint base = gid * 3u;\n"
        "        valid_out[base] = 0u; valid_out[base + 1u] = 0u; valid_out[base + 2u] = 0u;\n"
        "        uint idx[8];\n"
        "        vis_sample_distinct(h, 3u, p.k0, p.k1, p.n_corr, 7u, idx);\n"
        "        float x0[7], y0[7], x1[7], y1[7], u0[7], v0[7], u1[7], v1[7];\n"
        "        for (int i = 0; i < 7; i++) {\n"
        "            x0[i] = pts0[ulong(idx[i])*2u]; y0[i] = pts0[ulong(idx[i])*2u+1u];\n"
        "            x1[i] = pts1[ulong(idx[i])*2u]; y1[i] = pts1[ulong(idx[i])*2u+1u];\n"
        "        }\n"
        "        float cx0, cy0, s0, cx1, cy1, s1;\n"
        "        if (!vis_hartley_norm(x0, y0, 7, u0, v0, cx0, cy0, s0) ||\n"
        "            !vis_hartley_norm(x1, y1, 7, u1, v1, cx1, cy1, s1)) return;\n"
        "        float A[72];\n"
        "        for (int i = 0; i < 72; i++) A[i] = 0.0f;\n"
        "        for (int i = 0; i < 7; i++) {\n"
        "            int r = i * 9;\n"
        "            A[r+0] = u1[i]*u0[i]; A[r+1] = u1[i]*v0[i]; A[r+2] = u1[i];\n"
        "            A[r+3] = v1[i]*u0[i]; A[r+4] = v1[i]*v0[i]; A[r+5] = v1[i];\n"
        "            A[r+6] = u0[i];       A[r+7] = v0[i];       A[r+8] = 1.0f;\n"
        "        }\n"
        "        float F1[9], F2[9];\n"
        "        if (!vis_nullspace_nx9(A, 7, F1, F2, true)) return;\n"
        "        const float ts[4] = {0.0f, 1.0f, -1.0f, 2.0f};\n"
        "        float vals[4];\n"
        "        for (int k = 0; k < 4; k++) {\n"
        "            float M[9], tf = ts[k], om = 1.0f - tf;\n"
        "            for (int i = 0; i < 9; i++) M[i] = tf * F1[i] + om * F2[i];\n"
        "            vals[k] = vis_det_3x3(M);\n"
        "        }\n"
        "        float c0 = vals[0];\n"
        "        float c2 = 0.5f * (vals[1] + vals[2]) - c0;\n"
        "        float c3 = ((vals[3] - c0) - 2.0f * (vals[1] - c0) - 2.0f * c2) / 6.0f;\n"
        "        float c1 = (vals[1] - c0) - c3 - c2;\n"
        "        float roots[3];\n"
        "        int nr = vis_solve_cubic(c3, c2, c1, c0, roots);\n"
        "        for (int r = 0; r < nr; r++) {\n"
        "            if (!isfinite(roots[r])) continue;\n"
        "            float tf = roots[r], om = 1.0f - tf, Fn[9], F[9];\n"
        "            for (int i = 0; i < 9; i++) Fn[i] = tf * F1[i] + om * F2[i];\n"
        "            if (!vis_enforce_rank2(Fn)) continue;\n"
        "            vis_denorm_f(Fn, cx0, cy0, s0, cx1, cy1, s1, F);\n"
        "            vis_canonicalize_m3(F);\n"
        "            device float *dst = models_out + ulong(base + uint(r)) * 9u;\n"
        "            for (int i = 0; i < 9; i++) dst[i] = F[i];\n"
        "            valid_out[base + uint(r)] = 1u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// TG-staged Split-N hypothesis scoring: 64 hypotheses/TG x 64 points in\n"
        "// 1 KiB TG SRAM -> 16 evals/byte, 100% ALU-bound across all 20 GPU cores.\n"
        "kernel void vision_ransac_score_h(\n"
        "    device const float *pts0 [[buffer(0)]],\n"
        "    device const float *pts1 [[buffer(1)]],\n"
        "    device const float *models [[buffer(2)]],\n"
        "    device const uchar *valid [[buffer(3)]],\n"
        "    device uint *part_inl [[buffer(4)]],\n"
        "    device float *part_cost [[buffer(5)]],\n"
        "    device const RansacState *st [[buffer(6)]],\n"
        "    constant PRansac &p [[buffer(7)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint slot = tgid.x * 64u + uint(tid);\n"
        "    const uint ch = tgid.y;\n"
        "    const uint c_beg = uint((ulong(p.n_corr) * ch) / p.n_chunks);\n"
        "    const uint c_end = uint((ulong(p.n_corr) * (ch + 1u)) / p.n_chunks);\n"
        "    const bool active = (slot < p.n_slots) && (valid[slot] != 0u);\n"
        "    float h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0,h7=0,h8=1;\n"
        "    float i0=0,i1=0,i2=0,i3=0,i4=0,i5=0,i6=0,i7=0,i8=1;\n"
        "    if (active) {\n"
        "        device const float *m = models + ulong(slot) * 18u;\n"
        "        h0=m[0]; h1=m[1]; h2=m[2]; h3=m[3]; h4=m[4]; h5=m[5]; h6=m[6]; h7=m[7]; h8=m[8];\n"
        "        i0=m[9]; i1=m[10]; i2=m[11]; i3=m[12]; i4=m[13]; i5=m[14]; i6=m[15]; i7=m[16]; i8=m[17];\n"
        "    }\n"
        "    threadgroup float4 tg_pts[64];\n"
        "    uint inl = 0u;\n"
        "    float cost = 0.0f;\n"
        "    const float t2 = p.t2;\n"
        "    for (uint base = c_beg; base < c_end; base += 64u) {\n"
        "        uint cnt = min(64u, c_end - base);\n"
        "        if (uint(tid) < cnt) {\n"
        "            ulong pi = ulong(base + uint(tid)) * 2u;\n"
        "            tg_pts[tid] = float4(pts0[pi], pts0[pi + 1u], pts1[pi], pts1[pi + 1u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint j = 0u; j < cnt; j++) {\n"
        "                float4 q = tg_pts[j];\n"
        "                float w1 = fma(h6, q.x, fma(h7, q.y, h8));\n"
        "                float w0 = fma(i6, q.z, fma(i7, q.w, i8));\n"
        "                bool ok = (fabs(w1) > 1e-8f) && (fabs(w0) > 1e-8f);\n"
        "                float iw1 = ok ? (1.0f / w1) : 1.0f;\n"
        "                float iw0 = ok ? (1.0f / w0) : 1.0f;\n"
        "                float dx1 = fma(fma(h0, q.x, fma(h1, q.y, h2)), iw1, -q.z);\n"
        "                float dy1 = fma(fma(h3, q.x, fma(h4, q.y, h5)), iw1, -q.w);\n"
        "                float dx0 = fma(fma(i0, q.z, fma(i1, q.w, i2)), iw0, -q.x);\n"
        "                float dy0 = fma(fma(i3, q.z, fma(i4, q.w, i5)), iw0, -q.y);\n"
        "                float e2 = fma(dx1, dx1, fma(dy1, dy1, fma(dx0, dx0, dy0 * dy0)));\n"
        "                bool is_in = ok && (e2 <= t2);\n"
        "                inl += is_in ? 1u : 0u;\n"
        "                cost += is_in ? e2 : t2;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (slot < p.n_slots) {\n"
        "        ulong oi = ulong(ch) * p.n_slots + slot;\n"
        "        part_inl[oi] = inl;\n"
        "        part_cost[oi] = cost;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_score_f(\n"
        "    device const float *pts0 [[buffer(0)]],\n"
        "    device const float *pts1 [[buffer(1)]],\n"
        "    device const float *models [[buffer(2)]],\n"
        "    device const uchar *valid [[buffer(3)]],\n"
        "    device uint *part_inl [[buffer(4)]],\n"
        "    device float *part_cost [[buffer(5)]],\n"
        "    device const RansacState *st [[buffer(6)]],\n"
        "    constant PRansac &p [[buffer(7)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    const uint slot = tgid.x * 64u + uint(tid);\n"
        "    const uint ch = tgid.y;\n"
        "    const uint c_beg = uint((ulong(p.n_corr) * ch) / p.n_chunks);\n"
        "    const uint c_end = uint((ulong(p.n_corr) * (ch + 1u)) / p.n_chunks);\n"
        "    const bool active = (slot < p.n_slots) && (valid[slot] != 0u);\n"
        "    float f0=0,f1=0,f2=0,f3=0,f4=0,f5=0,f6=0,f7=0,f8=0;\n"
        "    if (active) {\n"
        "        device const float *m = models + ulong(slot) * 9u;\n"
        "        f0=m[0]; f1=m[1]; f2=m[2]; f3=m[3]; f4=m[4]; f5=m[5]; f6=m[6]; f7=m[7]; f8=m[8];\n"
        "    }\n"
        "    threadgroup float4 tg_pts[64];\n"
        "    uint inl = 0u;\n"
        "    float cost = 0.0f;\n"
        "    const float t2 = p.t2;\n"
        "    for (uint base = c_beg; base < c_end; base += 64u) {\n"
        "        uint cnt = min(64u, c_end - base);\n"
        "        if (uint(tid) < cnt) {\n"
        "            ulong pi = ulong(base + uint(tid)) * 2u;\n"
        "            tg_pts[tid] = float4(pts0[pi], pts0[pi + 1u], pts1[pi], pts1[pi + 1u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint j = 0u; j < cnt; j++) {\n"
        "                float4 q = tg_pts[j];\n"
        "                float fx0 = fma(f0, q.x, fma(f1, q.y, f2));\n"
        "                float fx1 = fma(f3, q.x, fma(f4, q.y, f5));\n"
        "                float fx2 = fma(f6, q.x, fma(f7, q.y, f8));\n"
        "                float ftx0 = fma(f0, q.z, fma(f3, q.w, f6));\n"
        "                float ftx1 = fma(f1, q.z, fma(f4, q.w, f7));\n"
        "                float num = fma(q.z, fx0, fma(q.w, fx1, fx2));\n"
        "                float den = fma(fx0, fx0, fma(fx1, fx1, fma(ftx0, ftx0, ftx1 * ftx1)));\n"
        "                bool ok = (den > 1e-18f);\n"
        "                float e2 = (num * num) / (ok ? den : 1.0f);\n"
        "                bool is_in = ok && (e2 <= t2);\n"
        "                inl += is_in ? 1u : 0u;\n"
        "                cost += is_in ? e2 : t2;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (slot < p.n_slots) {\n"
        "        ulong oi = ulong(ch) * p.n_slots + slot;\n"
        "        part_inl[oi] = inl;\n"
        "        part_cost[oi] = cost;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline bool vis_cand_better(uint va, uint ia, float ca, uint ha,\n"
        "                                   uint vb, uint ib, float cb, uint hb) {\n"
        "    if (va == 0u) return false;\n"
        "    if (vb == 0u) return true;\n"
        "    if (ca != cb) return ca < cb;\n"
        "    if (ia != ib) return ia > ib;\n"
        "    return ha < hb;\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_red_best(\n"
        "    device const uchar *valid [[buffer(0)]],\n"
        "    device const uint *part_inl [[buffer(1)]],\n"
        "    device const float *part_cost [[buffer(2)]],\n"
        "    device const float *models [[buffer(3)]],\n"
        "    device RansacState *st [[buffer(4)]],\n"
        "    constant PRansac &p [[buffer(5)]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u) return;\n"
        "    threadgroup uint tg_v[VIS_RED_TG], tg_i[VIS_RED_TG], tg_h[VIS_RED_TG], tg_s[VIS_RED_TG];\n"
        "    threadgroup float tg_c[VIS_RED_TG];\n"
        "    uint bv = 0u, bi = 0u, bh = 0u, bs = 0u;\n"
        "    float bc = FLT_MAX;\n"
        "    for (uint s = tid; s < p.n_slots; s += VIS_RED_TG) {\n"
        "        if (valid[s] == 0u) continue;\n"
        "        uint inl = 0u;\n"
        "        float cost = 0.0f;\n"
        "        for (uint ch = 0u; ch < p.n_chunks; ch++) {\n"
        "            ulong oi = ulong(ch) * p.n_slots + s;\n"
        "            inl += part_inl[oi];\n"
        "            cost += part_cost[oi];\n"
        "        }\n"
        "        uint hyp = p.h_start + ((p.is_7pt != 0u) ? (s / 3u) : s);\n"
        "        if (vis_cand_better(1u, inl, cost, hyp, bv, bi, bc, bh)) {\n"
        "            bv = 1u; bi = inl; bc = cost; bh = hyp; bs = s;\n"
        "        }\n"
        "    }\n"
        "    tg_v[tid] = bv; tg_i[tid] = bi; tg_c[tid] = bc; tg_h[tid] = bh; tg_s[tid] = bs;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint stride = VIS_RED_TG >> 1u; stride > 0u; stride >>= 1u) {\n"
        "        if (tid < stride) {\n"
        "            if (vis_cand_better(tg_v[tid+stride], tg_i[tid+stride], tg_c[tid+stride], tg_h[tid+stride],\n"
        "                                tg_v[tid], tg_i[tid], tg_c[tid], tg_h[tid])) {\n"
        "                tg_v[tid] = tg_v[tid+stride]; tg_i[tid] = tg_i[tid+stride];\n"
        "                tg_c[tid] = tg_c[tid+stride]; tg_h[tid] = tg_h[tid+stride];\n"
        "                tg_s[tid] = tg_s[tid+stride];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->valid = tg_v[0];\n"
        "        st->best_inl = tg_i[0];\n"
        "        st->best_cost = tg_c[0];\n"
        "        st->best_hyp = tg_h[0];\n"
        "        if (tg_v[0] == 0u) {\n"
        "            st->err_flags |= 2u;\n"
        "        } else {\n"
        "            uint stride_m = (p.is_fundamental != 0u) ? 9u : 18u;\n"
        "            device const float *m = models + ulong(tg_s[0]) * stride_m;\n"
        "            for (int i = 0; i < 9; i++) st->cur_model[i] = m[i];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-CB GPU Levenberg-Marquardt Refinement (H: 8-DOF chart, F: 7-DOF SO(3)xSO(3)xS^1)\n"
        "static inline void vis_mat3_mul(thread const float A[9], thread const float B[9], thread float C[9]) {\n"
        "    for (int i = 0; i < 3; i++)\n"
        "        for (int j = 0; j < 3; j++)\n"
        "            C[i*3+j] = A[i*3]*B[j] + A[i*3+1]*B[3+j] + A[i*3+2]*B[6+j];\n"
        "}\n"
        "\n"
        "static inline void vis_rodrigues(thread const float w[3], thread float R[9]) {\n"
        "    float th2 = w[0]*w[0] + w[1]*w[1] + w[2]*w[2];\n"
        "    float sc, cc;\n"
        "    if (th2 < 1e-8f) { sc = 1.0f - th2 / 6.0f; cc = 0.5f - th2 / 24.0f; }\n"
        "    else { float th = sqrt(th2); sc = sin(th) / th; cc = (1.0f - cos(th)) / th2; }\n"
        "    float wx = w[0], wy = w[1], wz = w[2];\n"
        "    R[0] = 1.0f - cc*(wy*wy + wz*wz); R[1] = -sc*wz + cc*wx*wy; R[2] = sc*wy + cc*wx*wz;\n"
        "    R[3] = sc*wz + cc*wx*wy; R[4] = 1.0f - cc*(wx*wx + wz*wz); R[5] = -sc*wx + cc*wy*wz;\n"
        "    R[6] = -sc*wy + cc*wx*wz; R[7] = sc*wx + cc*wy*wz; R[8] = 1.0f - cc*(wx*wx + wy*wy);\n"
        "}\n"
        "\n"
        "static inline void vis_norm_f(thread const float F[9], float cx0, float cy0, float s0,\n"
        "                              float cx1, float cy1, float s1, thread float Fn[9]) {\n"
        "    float is0 = 1.0f / s0, is1 = 1.0f / s1, M[9];\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        float f0 = F[r*3], f1 = F[r*3+1], f2 = F[r*3+2];\n"
        "        M[r*3] = f0 * is0; M[r*3+1] = f1 * is0; M[r*3+2] = f0*cx0 + f1*cy0 + f2;\n"
        "    }\n"
        "    for (int c = 0; c < 3; c++) {\n"
        "        float m0 = M[c], m1 = M[3+c], m2 = M[6+c];\n"
        "        Fn[c] = m0 * is1; Fn[3+c] = m1 * is1; Fn[6+c] = cx1*m0 + cy1*m1 + m2;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void vis_build_f_basis(thread const float U[9], thread const float V[9],\n"
        "                                     float phi, float cx0, float cy0, float s0,\n"
        "                                     float cx1, float cy1, float s1, device float *B_out) {\n"
        "    const float E[3][9] = {\n"
        "        {0, 0, 0, 0, 0, -1, 0, 1, 0},\n"
        "        {0, 0, 1, 0, 0, 0, -1, 0, 0},\n"
        "        {0, -1, 0, 1, 0, 0, 0, 0, 0}};\n"
        "    float cs0 = cos(phi), cs1 = sin(phi);\n"
        "    float D[9] = {cs0, 0, 0, 0, cs1, 0, 0, 0, 0};\n"
        "    float Vt[9], DVt[9], UD[9];\n"
        "    for (int r = 0; r < 3; r++)\n"
        "        for (int c = 0; c < 3; c++) Vt[r*3+c] = V[c*3+r];\n"
        "    vis_mat3_mul(D, Vt, DVt);\n"
        "    vis_mat3_mul(U, D, UD);\n"
        "    for (int k = 0; k < 3; k++) {\n"
        "        float Ek[9]; for (int j = 0; j < 9; j++) Ek[j] = E[k][j];\n"
        "        float UE[9], Bn[9], Bp[9];\n"
        "        vis_mat3_mul(U, Ek, UE);\n"
        "        vis_mat3_mul(UE, DVt, Bn);\n"
        "        vis_denorm_f(Bn, cx0, cy0, s0, cx1, cy1, s1, Bp);\n"
        "        for (int j = 0; j < 9; j++) B_out[k*9 + j] = Bp[j];\n"
        "        float EVt[9];\n"
        "        vis_mat3_mul(Ek, Vt, EVt);\n"
        "        vis_mat3_mul(UD, EVt, Bn);\n"
        "        for (int j = 0; j < 9; j++) Bn[j] = -Bn[j];\n"
        "        vis_denorm_f(Bn, cx0, cy0, s0, cx1, cy1, s1, Bp);\n"
        "        for (int j = 0; j < 9; j++) B_out[(3+k)*9 + j] = Bp[j];\n"
        "    }\n"
        "    float Bn6[9], Bp6[9];\n"
        "    for (int r = 0; r < 3; r++)\n"
        "        for (int c = 0; c < 3; c++)\n"
        "            Bn6[r*3 + c] = -cs1 * U[r*3] * V[c*3] + cs0 * U[r*3+1] * V[c*3+1];\n"
        "    vis_denorm_f(Bn6, cx0, cy0, s0, cx1, cy1, s1, Bp6);\n"
        "    for (int j = 0; j < 9; j++) B_out[6*9 + j] = Bp6[j];\n"
        "}\n"
        "\n"
        "static inline bool vis_solve_damped_chol(int dim, thread const float *A_in,\n"
        "                                         thread const float *b, float lam,\n"
        "                                         thread float *x) {\n"
        "    float L[64];\n"
        "    for (int i = 0; i < 64; i++) L[i] = 0.0f;\n"
        "    int idx = 0;\n"
        "    for (int i = 0; i < dim; i++) {\n"
        "        for (int j = i; j < dim; j++) {\n"
        "            float v = A_in[idx++];\n"
        "            if (i == j) v += lam * max(v, 1e-6f);\n"
        "            L[j * dim + i] = v;\n"
        "        }\n"
        "    }\n"
        "    for (int j = 0; j < dim; j++) {\n"
        "        float s = L[j * dim + j];\n"
        "        for (int k = 0; k < j; k++) s -= L[j * dim + k] * L[j * dim + k];\n"
        "        if (!(s > 1e-18f) || !isfinite(s)) return false;\n"
        "        float d = sqrt(s);\n"
        "        L[j * dim + j] = d;\n"
        "        for (int i = j + 1; i < dim; i++) {\n"
        "            float t = L[i * dim + j];\n"
        "            for (int k = 0; k < j; k++) t -= L[i * dim + k] * L[j * dim + k];\n"
        "            L[i * dim + j] = t / d;\n"
        "        }\n"
        "    }\n"
        "    float y[8];\n"
        "    for (int i = 0; i < dim; i++) {\n"
        "        float s = b[i];\n"
        "        for (int k = 0; k < i; k++) s -= L[i * dim + k] * y[k];\n"
        "        y[i] = s / L[i * dim + i];\n"
        "    }\n"
        "    for (int i = dim - 1; i >= 0; i--) {\n"
        "        float s = y[i];\n"
        "        for (int k = i + 1; k < dim; k++) s -= L[k * dim + i] * x[k];\n"
        "        x[i] = s / L[i * dim + i];\n"
        "        if (!isfinite(x[i])) return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_lm_init_part(\n"
        "    device const float *pts0 [[buffer(0)]],\n"
        "    device const float *pts1 [[buffer(1)]],\n"
        "    device uchar *inl_flag [[buffer(2)]],\n"
        "    device uint *part_cnt [[buffer(3)]],\n"
        "    device float2 *part_cost [[buffer(4)]],\n"
        "    device const RansacState *st [[buffer(5)]],\n"
        "    constant PRansac &p [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u || st->valid == 0u) return;\n"
        "    float M[9], Hi[9];\n"
        "    for (int i = 0; i < 9; i++) M[i] = st->cur_model[i];\n"
        "    bool h_ok = (p.is_fundamental != 0u) ? true : vis_invert_3x3(M, Hi);\n"
        "    threadgroup uint tg_c[VIS_RED_TG];\n"
        "    threadgroup float2 tg_s[VIS_RED_TG];\n"
        "    uint cnt = 0u;\n"
        "    float2 cs = float2(0.0f, 0.0f);\n"
        "    const uint stride = p.ng * VIS_RED_TG;\n"
        "    for (uint i = tgid * VIS_RED_TG + tid; i < p.n_corr; i += stride) {\n"
        "        float x = pts0[ulong(i)*2u], y = pts0[ulong(i)*2u+1u];\n"
        "        float xp = pts1[ulong(i)*2u], yp = pts1[ulong(i)*2u+1u];\n"
        "        uchar ok = 0u;\n"
        "        if (p.is_fundamental == 0u) {\n"
        "            if (h_ok) {\n"
        "                float w1 = M[6]*x + M[7]*y + M[8];\n"
        "                float w0 = Hi[6]*xp + Hi[7]*yp + Hi[8];\n"
        "                if (fabs(w1) > 1e-8f && fabs(w0) > 1e-8f) {\n"
        "                    float dx1 = (M[0]*x + M[1]*y + M[2]) / w1 - xp;\n"
        "                    float dy1 = (M[3]*x + M[4]*y + M[5]) / w1 - yp;\n"
        "                    float dx0 = (Hi[0]*xp + Hi[1]*yp + Hi[2]) / w0 - x;\n"
        "                    float dy0 = (Hi[3]*xp + Hi[4]*yp + Hi[5]) / w0 - y;\n"
        "                    if (dx1*dx1 + dy1*dy1 + dx0*dx0 + dy0*dy0 <= p.t2) {\n"
        "                        ok = 1u;\n"
        "                        cs = df_add_f(cs, 0.5f * (dx1*dx1 + dy1*dy1));\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            float fx0 = M[0]*x + M[1]*y + M[2];\n"
        "            float fx1 = M[3]*x + M[4]*y + M[5];\n"
        "            float fx2 = M[6]*x + M[7]*y + M[8];\n"
        "            float ftx0 = M[0]*xp + M[3]*yp + M[6];\n"
        "            float ftx1 = M[1]*xp + M[4]*yp + M[7];\n"
        "            float num = xp*fx0 + yp*fx1 + fx2;\n"
        "            float den = fx0*fx0 + fx1*fx1 + ftx0*ftx0 + ftx1*ftx1;\n"
        "            if (den > 1e-18f) {\n"
        "                float e2 = (num * num) / den;\n"
        "                if (e2 <= p.t2) { ok = 1u; cs = df_add_f(cs, 0.5f * e2); }\n"
        "            }\n"
        "        }\n"
        "        inl_flag[i] = ok;\n"
        "        cnt += uint(ok);\n"
        "    }\n"
        "    tg_c[tid] = cnt; tg_s[tid] = cs;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = VIS_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            tg_c[tid] += tg_c[tid + s];\n"
        "            tg_s[tid] = df_add(tg_s[tid], tg_s[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) { part_cnt[tgid] = tg_c[0]; part_cost[tgid] = tg_s[0]; }\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_lm_init_fin(\n"
        "    device const uint *part_cnt [[buffer(0)]],\n"
        "    device const float2 *part_cost [[buffer(1)]],\n"
        "    device RansacState *st [[buffer(2)]],\n"
        "    device const float *pts0 [[buffer(3)]],\n"
        "    device const float *pts1 [[buffer(4)]],\n"
        "    device const uchar *inl_flag [[buffer(5)]],\n"
        "    constant PRansac &p [[buffer(6)]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_go;\n"
        "    threadgroup float4 tg_s4[VIS_RED_TG];\n"
        "    threadgroup float2 tg_m2[VIS_RED_TG];\n"
        "    if (tid == 0u) {\n"
        "        tg_go = 0u;\n"
        "        st->lm_iters_done = 0u;\n"
        "        st->lm_done = 1u;\n"
        "        if (st->err_flags == 0u && st->valid != 0u) {\n"
        "            uint tot = 0u;\n"
        "            float2 cs = float2(0.0f, 0.0f);\n"
        "            for (uint g = 0u; g < p.ng; g++) {\n"
        "                tot += part_cnt[g];\n"
        "                cs = df_add(cs, part_cost[g]);\n"
        "            }\n"
        "            st->n_init_inl = tot;\n"
        "            st->cur_cost_hi = cs.x; st->cur_cost_lo = cs.y;\n"
        "            st->lambda = p.lm_lambda_init;\n"
        "            uint min_inl = (p.is_fundamental != 0u) ? 7u : 4u;\n"
        "            if (p.lm_max_iters > 0u && tot >= min_inl) {\n"
        "                if (p.is_fundamental == 0u) {\n"
        "                    uint kf = 0u;\n"
        "                    for (uint i = 1u; i < 9u; i++) {\n"
        "                        if (fabs(st->cur_model[i]) > fabs(st->cur_model[kf])) kf = i;\n"
        "                    }\n"
        "                    st->k_fix = kf;\n"
        "                    st->lm_done = 0u;\n"
        "                } else {\n"
        "                    tg_go = 1u;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_go == 0u) return;\n"
        "    float4 acc_c = float4(0.0f);\n"
        "    for (uint i = tid; i < p.n_corr; i += VIS_RED_TG) {\n"
        "        if (inl_flag[i] != 0u) {\n"
        "            ulong pi = ulong(i) * 2u;\n"
        "            acc_c += float4(pts0[pi], pts0[pi + 1u], pts1[pi], pts1[pi + 1u]);\n"
        "        }\n"
        "    }\n"
        "    tg_s4[tid] = acc_c;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = VIS_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) tg_s4[tid] += tg_s4[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float inv_n = 1.0f / float(st->n_init_inl);\n"
        "    float4 cen = tg_s4[0] * inv_n;\n"
        "    float2 acc_d = float2(0.0f);\n"
        "    for (uint i = tid; i < p.n_corr; i += VIS_RED_TG) {\n"
        "        if (inl_flag[i] != 0u) {\n"
        "            ulong pi = ulong(i) * 2u;\n"
        "            float dx0 = pts0[pi] - cen.x, dy0 = pts0[pi + 1u] - cen.y;\n"
        "            float dx1 = pts1[pi] - cen.z, dy1 = pts1[pi + 1u] - cen.w;\n"
        "            acc_d += float2(sqrt(dx0*dx0 + dy0*dy0), sqrt(dx1*dx1 + dy1*dy1));\n"
        "        }\n"
        "    }\n"
        "    tg_m2[tid] = acc_d;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = VIS_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) tg_m2[tid] += tg_m2[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid != 0u) return;\n"
        "    float md0 = tg_m2[0].x * inv_n, md1 = tg_m2[0].y * inv_n;\n"
        "    if (!(md0 > 1e-8f) || !(md1 > 1e-8f) || !isfinite(md0) || !isfinite(md1)) return;\n"
        "    float hs0 = 1.4142135623730950488f / md0;\n"
        "    float hs1 = 1.4142135623730950488f / md1;\n"
        "    st->h_cx0 = cen.x; st->h_cy0 = cen.y; st->h_s0 = hs0;\n"
        "    st->h_cx1 = cen.z; st->h_cy1 = cen.w; st->h_s1 = hs1;\n"
        "    float Fp[9], Fn[9];\n"
        "    for (int i = 0; i < 9; i++) Fp[i] = st->cur_model[i];\n"
        "    vis_norm_f(Fp, cen.x, cen.y, hs0, cen.z, cen.w, hs1, Fn);\n"
        "    vis_canonicalize_m3(Fn);\n"
        "    float ft_f[6] = {\n"
        "        Fn[0]*Fn[0]+Fn[3]*Fn[3]+Fn[6]*Fn[6], Fn[0]*Fn[1]+Fn[3]*Fn[4]+Fn[6]*Fn[7],\n"
        "        Fn[0]*Fn[2]+Fn[3]*Fn[5]+Fn[6]*Fn[8], Fn[1]*Fn[1]+Fn[4]*Fn[4]+Fn[7]*Fn[7],\n"
        "        Fn[1]*Fn[2]+Fn[4]*Fn[5]+Fn[7]*Fn[8], Fn[2]*Fn[2]+Fn[5]*Fn[5]+Fn[8]*Fn[8]};\n"
        "    float ev[3], V[9];\n"
        "    vis_sym_eig_3x3(ft_f, ev, V);\n"
        "    if (!(ev[0] > 1e-18f) || !(ev[1] > 1e-18f)) return;\n"
        "    float u0[3] = {0,0,0}, u1[3] = {0,0,0};\n"
        "    for (int i = 0; i < 3; i++)\n"
        "        for (int j = 0; j < 3; j++) {\n"
        "            u0[i] += Fn[i*3+j]*V[j*3+0]; u1[i] += Fn[i*3+j]*V[j*3+1];\n"
        "        }\n"
        "    float s0 = sqrt(u0[0]*u0[0]+u0[1]*u0[1]+u0[2]*u0[2]);\n"
        "    if (!(s0 > 1e-12f)) return;\n"
        "    for (int i = 0; i < 3; i++) u0[i] /= s0;\n"
        "    float d01 = u0[0]*u1[0]+u0[1]*u1[1]+u0[2]*u1[2];\n"
        "    for (int i = 0; i < 3; i++) u1[i] -= d01*u0[i];\n"
        "    float s1 = sqrt(u1[0]*u1[0]+u1[1]*u1[1]+u1[2]*u1[2]);\n"
        "    if (!(s1 > 1e-12f)) return;\n"
        "    for (int i = 0; i < 3; i++) u1[i] /= s1;\n"
        "    float u2[3] = {u0[1]*u1[2]-u0[2]*u1[1], u0[2]*u1[0]-u0[0]*u1[2], u0[0]*u1[1]-u0[1]*u1[0]};\n"
        "    float U[9];\n"
        "    for (int i = 0; i < 3; i++) { U[i*3]=u0[i]; U[i*3+1]=u1[i]; U[i*3+2]=u2[i]; }\n"
        "    float phi = atan2(s1, s0);\n"
        "    for (int i = 0; i < 9; i++) { st->U[i] = U[i]; st->V[i] = V[i]; }\n"
        "    st->phi = phi;\n"
        "    float cs0 = cos(phi), cs1 = sin(phi), Fnr[9], Fr[9];\n"
        "    for (int r = 0; r < 3; r++)\n"
        "        for (int c = 0; c < 3; c++)\n"
        "            Fnr[r*3+c] = cs0*U[r*3]*V[c*3] + cs1*U[r*3+1]*V[c*3+1];\n"
        "    vis_denorm_f(Fnr, cen.x, cen.y, hs0, cen.z, cen.w, hs1, Fr);\n"
        "    for (int i = 0; i < 9; i++) st->cur_model[i] = Fr[i];\n"
        "    vis_build_f_basis(U, V, phi, cen.x, cen.y, hs0, cen.z, cen.w, hs1, st->basis_B);\n"
        "    st->lm_done = 0u;\n"
        "}\n"
        "\n"
        "// Each TG accumulates 44 float2 entries (36 JtJ + 8 neg_g for H; 28 + 7 for F)\n"
        "kernel void vision_ransac_lm_accum(\n"
        "    device const float *pts0 [[buffer(0)]],\n"
        "    device const float *pts1 [[buffer(1)]],\n"
        "    device const uchar *inl_flag [[buffer(2)]],\n"
        "    device float2 *part_sys [[buffer(3)]], // ng * 44 float2\n"
        "    device const RansacState *st [[buffer(4)]],\n"
        "    constant PRansac &p [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]],\n"
        "    ushort sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    ushort sl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->err_flags != 0u || st->lm_done != 0u) return;\n"
        "    float acc[44];\n"
        "    for (int k = 0; k < 44; k++) acc[k] = 0.0f;\n"
        "    const uint stride = p.ng * VIS_RED_TG;\n"
        "    if (p.is_fundamental == 0u) {\n"
        "        float H[9]; for (int i = 0; i < 9; i++) H[i] = st->cur_model[i];\n"
        "        int fi[8];\n"
        "        for (int i = 0, q = 0; i < 9; i++) if (uint(i) != st->k_fix) fi[q++] = i;\n"
        "        for (uint i = tgid * VIS_RED_TG + tid; i < p.n_corr; i += stride) {\n"
        "            if (inl_flag[i] == 0u) continue;\n"
        "            float x = pts0[ulong(i)*2u], y = pts0[ulong(i)*2u+1u];\n"
        "            float xp = pts1[ulong(i)*2u], yp = pts1[ulong(i)*2u+1u];\n"
        "            float w = H[6]*x + H[7]*y + H[8];\n"
        "            if (fabs(w) <= 1e-12f) continue;\n"
        "            float iw = 1.0f / w;\n"
        "            float xh = (H[0]*x + H[1]*y + H[2]) * iw;\n"
        "            float yh = (H[3]*x + H[4]*y + H[5]) * iw;\n"
        "            float rx = xh - xp, ry = yh - yp;\n"
        "            float jx9[9] = {x*iw, y*iw, iw, 0, 0, 0, -xh*x*iw, -xh*y*iw, -xh*iw};\n"
        "            float jy9[9] = {0, 0, 0, x*iw, y*iw, iw, -yh*x*iw, -yh*y*iw, -yh*iw};\n"
        "            float jx[8], jy[8];\n"
        "            for (int a = 0; a < 8; a++) {\n"
        "                jx[a] = jx9[fi[a]]; jy[a] = jy9[fi[a]];\n"
        "                acc[36 + a] -= (jx[a]*rx + jy[a]*ry);\n"
        "            }\n"
        "            int q = 0;\n"
        "            for (int a = 0; a < 8; a++)\n"
        "                for (int b = a; b < 8; b++) acc[q++] += jx[a]*jx[b] + jy[a]*jy[b];\n"
        "        }\n"
        "    } else {\n"
        "        float F[9]; for (int i = 0; i < 9; i++) F[i] = st->cur_model[i];\n"
        "        float B[63]; for (int i = 0; i < 63; i++) B[i] = st->basis_B[i];\n"
        "        for (uint i = tgid * VIS_RED_TG + tid; i < p.n_corr; i += stride) {\n"
        "            if (inl_flag[i] == 0u) continue;\n"
        "            float x = pts0[ulong(i)*2u], y = pts0[ulong(i)*2u+1u];\n"
        "            float xp = pts1[ulong(i)*2u], yp = pts1[ulong(i)*2u+1u];\n"
        "            float fx0 = F[0]*x + F[1]*y + F[2];\n"
        "            float fx1 = F[3]*x + F[4]*y + F[5];\n"
        "            float fx2 = F[6]*x + F[7]*y + F[8];\n"
        "            float ftx0 = F[0]*xp + F[3]*yp + F[6];\n"
        "            float ftx1 = F[1]*xp + F[4]*yp + F[7];\n"
        "            float num = xp*fx0 + yp*fx1 + fx2;\n"
        "            float den = fx0*fx0 + fx1*fx1 + ftx0*ftx0 + ftx1*ftx1;\n"
        "            if (den <= 1e-18f) continue;\n"
        "            float sden = sqrt(den), inv_s = 1.0f / sden;\n"
        "            float rv = num * inv_s, coef = -num / (den * sden);\n"
        "            float dr[9] = {\n"
        "                inv_s*xp*x + coef*(fx0*x + ftx0*xp),\n"
        "                inv_s*xp*y + coef*(fx0*y + ftx1*xp),\n"
        "                inv_s*xp + coef*fx0,\n"
        "                inv_s*yp*x + coef*(fx1*x + ftx0*yp),\n"
        "                inv_s*yp*y + coef*(fx1*y + ftx1*yp),\n"
        "                inv_s*yp + coef*fx1,\n"
        "                inv_s*x + coef*ftx0,\n"
        "                inv_s*y + coef*ftx1,\n"
        "                inv_s};\n"
        "            float J[7];\n"
        "            for (int k = 0; k < 7; k++) {\n"
        "                float s = 0.0f;\n"
        "                for (int m = 0; m < 9; m++) s = fma(dr[m], B[k*9 + m], s);\n"
        "                J[k] = s;\n"
        "                acc[28 + k] -= s * rv;\n"
        "            }\n"
        "            int q = 0;\n"
        "            for (int a = 0; a < 7; a++)\n"
        "                for (int b = a; b < 7; b++) { acc[q] = fma(J[a], J[b], acc[q]); q++; }\n"
        "        }\n"
        "    }\n"
        "    // Reduce 44 values across 8 simdgroups (256 threads) -> 8 * 44 * 4 = 1,408 B TG\n"
        "    threadgroup float sg_buf[8 * 44];\n"
        "    const uint n_el = (p.is_fundamental == 0u) ? 44u : 35u;\n"
        "    for (uint k = 0u; k < n_el; k++) {\n"
        "        float s = simd_sum(acc[k]);\n"
        "        if (sl == 0u) sg_buf[uint(sg_id) * 44u + k] = s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < n_el) {\n"
        "        float2 tot = float2(0.0f, 0.0f);\n"
        "        for (uint g = 0u; g < 8u; g++) tot = df_add_f(tot, sg_buf[g * 44u + tid]);\n"
        "        part_sys[ulong(tgid) * 44u + tid] = tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_lm_step(\n"
        "    device const float2 *part_sys [[buffer(0)]],\n"
        "    device RansacState *st [[buffer(1)]],\n"
        "    constant PRansac &p [[buffer(2)]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid != 0u || st->err_flags != 0u || st->lm_done != 0u) return;\n"
        "    const uint n_el = (p.is_fundamental == 0u) ? 44u : 35u;\n"
        "    float sys[44];\n"
        "    for (uint k = 0u; k < n_el; k++) {\n"
        "        float2 s = float2(0.0f, 0.0f);\n"
        "        for (uint g = 0u; g < p.ng; g++) s = df_add(s, part_sys[ulong(g)*44u + k]);\n"
        "        sys[k] = s.x + s.y;\n"
        "    }\n"
        "    st->cand_valid = 0u;\n"
        "    if (p.is_fundamental == 0u) {\n"
        "        float delta[8];\n"
        "        if (!vis_solve_damped_chol(8, sys, sys + 36, st->lambda, delta)) return;\n"
        "        float Hc[9]; for (int i = 0; i < 9; i++) Hc[i] = st->cur_model[i];\n"
        "        float dn2 = 0.0f;\n"
        "        for (int i = 0, q = 0; i < 9; i++) {\n"
        "            if (uint(i) != st->k_fix) {\n"
        "                Hc[i] += delta[q]; dn2 += delta[q]*delta[q]; q++;\n"
        "            }\n"
        "        }\n"
        "        float Hi_chk[9];\n"
        "        if (!vis_invert_3x3(Hc, Hi_chk)) return;\n"
        "        for (int i = 0; i < 9; i++) st->cand_model[i] = Hc[i];\n"
        "        st->dnorm2 = dn2; st->cand_valid = 1u;\n"
        "    } else {\n"
        "        float delta[7];\n"
        "        if (!vis_solve_damped_chol(7, sys, sys + 28, st->lambda, delta)) return;\n"
        "        float U[9], V[9];\n"
        "        for (int i = 0; i < 9; i++) { U[i] = st->U[i]; V[i] = st->V[i]; }\n"
        "        float wu[3] = {delta[0], delta[1], delta[2]};\n"
        "        float wv[3] = {delta[3], delta[4], delta[5]};\n"
        "        float Ru[9], Rv[9], Uc[9], Vc[9];\n"
        "        vis_rodrigues(wu, Ru); vis_rodrigues(wv, Rv);\n"
        "        vis_mat3_mul(U, Ru, Uc); vis_mat3_mul(V, Rv, Vc);\n"
        "        float phic = st->phi + delta[6];\n"
        "        float s0 = cos(phic), s1 = sin(phic), Fnc[9], Fc[9];\n"
        "        for (int r = 0; r < 3; r++)\n"
        "            for (int c = 0; c < 3; c++)\n"
        "                Fnc[r*3+c] = s0*Uc[r*3]*Vc[c*3] + s1*Uc[r*3+1]*Vc[c*3+1];\n"
        "        vis_denorm_f(Fnc, st->h_cx0, st->h_cy0, st->h_s0, st->h_cx1, st->h_cy1, st->h_s1, Fc);\n"
        "        for (int i = 0; i < 9; i++) st->cand_model[i] = Fc[i];\n"
        "        for (int i = 0; i < 9; i++) { st->cand_U[i] = Uc[i]; st->cand_V[i] = Vc[i]; }\n"
        "        st->cand_phi = phic;\n"
        "        float dn2 = 0.0f; for (int k = 0; k < 7; k++) dn2 += delta[k]*delta[k];\n"
        "        st->dnorm2 = dn2; st->cand_valid = 1u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_lm_eval(\n"
        "    device const float *pts0 [[buffer(0)]],\n"
        "    device const float *pts1 [[buffer(1)]],\n"
        "    device const uchar *inl_flag [[buffer(2)]],\n"
        "    device float2 *part_cost [[buffer(3)]],\n"
        "    device uint *part_bad [[buffer(4)]],\n"
        "    device const RansacState *st [[buffer(5)]],\n"
        "    constant PRansac &p [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u || st->lm_done != 0u || st->cand_valid == 0u) return;\n"
        "    float M[9]; for (int i = 0; i < 9; i++) M[i] = st->cand_model[i];\n"
        "    threadgroup float2 tg_s[VIS_RED_TG];\n"
        "    threadgroup uint tg_b[VIS_RED_TG];\n"
        "    float2 cs = float2(0.0f, 0.0f);\n"
        "    uint bad = 0u;\n"
        "    const uint stride = p.ng * VIS_RED_TG;\n"
        "    for (uint i = tgid * VIS_RED_TG + tid; i < p.n_corr; i += stride) {\n"
        "        if (inl_flag[i] == 0u) continue;\n"
        "        float x = pts0[ulong(i)*2u], y = pts0[ulong(i)*2u+1u];\n"
        "        float xp = pts1[ulong(i)*2u], yp = pts1[ulong(i)*2u+1u];\n"
        "        if (p.is_fundamental == 0u) {\n"
        "            float w = M[6]*x + M[7]*y + M[8];\n"
        "            if (fabs(w) <= 1e-12f || !isfinite(w)) { bad = 1u; continue; }\n"
        "            float rx = (M[0]*x + M[1]*y + M[2]) / w - xp;\n"
        "            float ry = (M[3]*x + M[4]*y + M[5]) / w - yp;\n"
        "            cs = df_add_f(cs, 0.5f * (rx*rx + ry*ry));\n"
        "        } else {\n"
        "            float fx0 = M[0]*x + M[1]*y + M[2];\n"
        "            float fx1 = M[3]*x + M[4]*y + M[5];\n"
        "            float fx2 = M[6]*x + M[7]*y + M[8];\n"
        "            float ftx0 = M[0]*xp + M[3]*yp + M[6];\n"
        "            float ftx1 = M[1]*xp + M[4]*yp + M[7];\n"
        "            float num = xp*fx0 + yp*fx1 + fx2;\n"
        "            float den = fx0*fx0 + fx1*fx1 + ftx0*ftx0 + ftx1*ftx1;\n"
        "            if (den > 1e-18f) cs = df_add_f(cs, 0.5f * (num * num) / den);\n"
        "        }\n"
        "    }\n"
        "    tg_s[tid] = cs; tg_b[tid] = bad;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = VIS_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            tg_s[tid] = df_add(tg_s[tid], tg_s[tid + s]);\n"
        "            tg_b[tid] |= tg_b[tid + s];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) { part_cost[tgid] = tg_s[0]; part_bad[tgid] = tg_b[0]; }\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_lm_accept(\n"
        "    device const float2 *part_cost [[buffer(0)]],\n"
        "    device const uint *part_bad [[buffer(1)]],\n"
        "    device RansacState *st [[buffer(2)]],\n"
        "    constant PRansac &p [[buffer(3)]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid != 0u || st->err_flags != 0u || st->lm_done != 0u) return;\n"
        "    if (st->cand_valid == 0u) {\n"
        "        st->lambda *= 10.0f;\n"
        "        if (st->lambda > 1e12f) st->lm_done = 1u;\n"
        "        return;\n"
        "    }\n"
        "    float2 cc = float2(0.0f, 0.0f);\n"
        "    uint bad = 0u;\n"
        "    for (uint g = 0u; g < p.ng; g++) {\n"
        "        cc = df_add(cc, part_cost[g]);\n"
        "        bad |= part_bad[g];\n"
        "    }\n"
        "    st->lm_iters_done += 1u;\n"
        "    float cur_v = st->cur_cost_hi + st->cur_cost_lo;\n"
        "    float cand_v = cc.x + cc.y;\n"
        "    if (bad == 0u && isfinite(cand_v) && cand_v < cur_v) {\n"
        "        for (int i = 0; i < 9; i++) st->cur_model[i] = st->cand_model[i];\n"
        "        if (p.is_fundamental != 0u) {\n"
        "            float U[9], V[9];\n"
        "            for (int i = 0; i < 9; i++) {\n"
        "                U[i] = st->cand_U[i]; V[i] = st->cand_V[i];\n"
        "                st->U[i] = U[i]; st->V[i] = V[i];\n"
        "            }\n"
        "            st->phi = st->cand_phi;\n"
        "            vis_build_f_basis(U, V, st->phi, st->h_cx0, st->h_cy0, st->h_s0,\n"
        "                              st->h_cx1, st->h_cy1, st->h_s1, st->basis_B);\n"
        "        }\n"
        "        float rel = (cur_v - cand_v) / (cur_v + 1e-12f);\n"
        "        st->cur_cost_hi = cc.x; st->cur_cost_lo = cc.y;\n"
        "        st->lambda = max(st->lambda * 0.3f, 1e-12f);\n"
        "        if (rel < 1e-7f || st->dnorm2 < 1e-14f) st->lm_done = 1u;\n"
        "    } else {\n"
        "        st->lambda *= 5.0f;\n"
        "        if (st->lambda > 1e12f) st->lm_done = 1u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_fin_model(\n"
        "    device RansacState *st [[buffer(0)]],\n"
        "    device float *model_out [[buffer(1)]],\n"
        "    constant PRansac &p [[buffer(2)]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid != 0u || st->err_flags != 0u || st->valid == 0u) return;\n"
        "    float M[9]; for (int i = 0; i < 9; i++) M[i] = st->cur_model[i];\n"
        "    vis_canonicalize_m3(M);\n"
        "    for (int i = 0; i < 9; i++) { st->cur_model[i] = M[i]; model_out[i] = M[i]; }\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_fin_mask(\n"
        "    device const float *pts0 [[buffer(0)]],\n"
        "    device const float *pts1 [[buffer(1)]],\n"
        "    device uint *mask_out [[buffer(2)]],\n"
        "    device uint *part_inl [[buffer(3)]],\n"
        "    device float2 *part_cost [[buffer(4)]],\n"
        "    device const RansacState *st [[buffer(5)]],\n"
        "    constant PRansac &p [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st->err_flags != 0u || st->valid == 0u) return;\n"
        "    float M[9], Hi[9];\n"
        "    for (int i = 0; i < 9; i++) M[i] = st->cur_model[i];\n"
        "    bool h_ok = (p.is_fundamental != 0u) ? true : vis_invert_3x3(M, Hi);\n"
        "    threadgroup uint tg_i[VIS_RED_TG];\n"
        "    threadgroup float2 tg_c[VIS_RED_TG];\n"
        "    uint inl = 0u;\n"
        "    float2 cs = float2(0.0f, 0.0f);\n"
        "    const uint stride = p.ng * VIS_RED_TG;\n"
        "    for (uint i = tgid * VIS_RED_TG + tid; i < p.n_corr; i += stride) {\n"
        "        float x = pts0[ulong(i)*2u], y = pts0[ulong(i)*2u+1u];\n"
        "        float xp = pts1[ulong(i)*2u], yp = pts1[ulong(i)*2u+1u];\n"
        "        uint ok = 0u;\n"
        "        float e2 = p.t2;\n"
        "        if (p.is_fundamental == 0u) {\n"
        "            if (h_ok) {\n"
        "                float w1 = M[6]*x + M[7]*y + M[8];\n"
        "                float w0 = Hi[6]*xp + Hi[7]*yp + Hi[8];\n"
        "                if (fabs(w1) > 1e-8f && fabs(w0) > 1e-8f) {\n"
        "                    float dx1 = (M[0]*x + M[1]*y + M[2]) / w1 - xp;\n"
        "                    float dy1 = (M[3]*x + M[4]*y + M[5]) / w1 - yp;\n"
        "                    float dx0 = (Hi[0]*xp + Hi[1]*yp + Hi[2]) / w0 - x;\n"
        "                    float dy0 = (Hi[3]*xp + Hi[4]*yp + Hi[5]) / w0 - y;\n"
        "                    float cand = dx1*dx1 + dy1*dy1 + dx0*dx0 + dy0*dy0;\n"
        "                    if (cand <= p.t2) { ok = 1u; e2 = cand; }\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            float fx0 = M[0]*x + M[1]*y + M[2];\n"
        "            float fx1 = M[3]*x + M[4]*y + M[5];\n"
        "            float fx2 = M[6]*x + M[7]*y + M[8];\n"
        "            float ftx0 = M[0]*xp + M[3]*yp + M[6];\n"
        "            float ftx1 = M[1]*xp + M[4]*yp + M[7];\n"
        "            float num = xp*fx0 + yp*fx1 + fx2;\n"
        "            float den = fx0*fx0 + fx1*fx1 + ftx0*ftx0 + ftx1*ftx1;\n"
        "            if (den > 1e-18f) {\n"
        "                float cand = (num * num) / den;\n"
        "                if (cand <= p.t2) { ok = 1u; e2 = cand; }\n"
        "            }\n"
        "        }\n"
        "        if (p.has_mask != 0u) mask_out[i] = ok;\n"
        "        inl += ok;\n"
        "        cs = df_add_f(cs, ok != 0u ? e2 : p.t2);\n"
        "    }\n"
        "    tg_i[tid] = inl; tg_c[tid] = cs;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = VIS_RED_TG >> 1u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            tg_i[tid] += tg_i[tid + s];\n"
        "            tg_c[tid] = df_add(tg_c[tid], tg_c[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) { part_inl[tgid] = tg_i[0]; part_cost[tgid] = tg_c[0]; }\n"
        "}\n"
        "\n"
        "kernel void vision_ransac_summary(\n"
        "    device const uint *part_inl [[buffer(0)]],\n"
        "    device const float2 *part_cost [[buffer(1)]],\n"
        "    device RansacState *st [[buffer(2)]],\n"
        "    device float *summary_out [[buffer(3)]],\n"
        "    constant uint2 &cfg [[buffer(4)]], // x=ng, y=has_sum\n"
        "    ushort tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid != 0u) return;\n"
        "    uint inl = 0u;\n"
        "    float2 cs = float2(0.0f, 0.0f);\n"
        "    if (st->err_flags == 0u && st->valid != 0u) {\n"
        "        for (uint g = 0u; g < cfg.x; g++) {\n"
        "            inl += part_inl[g];\n"
        "            cs = df_add(cs, part_cost[g]);\n"
        "        }\n"
        "        if (!isfinite(st->best_cost) || !isfinite(cs.x + cs.y)) {\n"
        "            st->err_flags |= 1u;\n"
        "        }\n"
        "    }\n"
        "    st->final_inl = inl;\n"
        "    st->final_cost_hi = cs.x; st->final_cost_lo = cs.y;\n"
        "    if (cfg.y != 0u) {\n"
        "        float ef = (st->err_flags & 1u) != 0u ? 1.0f\n"
        "                   : ((st->err_flags & 2u) != 0u ? 2.0f : 0.0f);\n"
        "        summary_out[0] = float(inl);\n"
        "        summary_out[1] = cs.x + cs.y;\n"
        "        summary_out[2] = float(st->lm_iters_done);\n"
        "        summary_out[3] = ef;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

static NSString *build_vision_msl_source(void)
{
    return [NSString stringWithFormat:@"%@%@%@", vision_msl_part1(),
                                      vision_msl_part2(), vision_msl_part3()];
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary (MTLMathModeSafe) & ARC Cleanup
// ---------------------------------------------------------------------------

typedef struct vision_gpu_cache {
    uint64_t registry_id;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> check_finite;
    id<MTLComputePipelineState> pyr_down;
    // Pillar 1: LK
    id<MTLComputePipelineState> lk_fast;
    id<MTLComputePipelineState> lk_gen;
    id<MTLComputePipelineState> lk_summary;
    // Pillar 2: TV-L1
    id<MTLComputePipelineState> tvl1_zero;
    id<MTLComputePipelineState> tvl1_upsample;
    id<MTLComputePipelineState> tvl1_grad;
    id<MTLComputePipelineState> tvl1_warp;
    id<MTLComputePipelineState> tvl1_pd_fused4;
    id<MTLComputePipelineState> tvl1_primal;
    id<MTLComputePipelineState> tvl1_dual;
    id<MTLComputePipelineState> tvl1_median;
    id<MTLComputePipelineState> tvl1_unpack;
    id<MTLComputePipelineState> tvl1_summary;
    // Pillar 3: SGM
    id<MTLComputePipelineState> sgm_census;
    id<MTLComputePipelineState> sgm_path;
    id<MTLComputePipelineState> sgm_wta_r;
    id<MTLComputePipelineState> sgm_wta_l;
    id<MTLComputePipelineState> sgm_summary;
    // Pillar 4: RANSAC + LM
    id<MTLComputePipelineState> ransac_gen_h;
    id<MTLComputePipelineState> ransac_gen_f;
    id<MTLComputePipelineState> ransac_score_h;
    id<MTLComputePipelineState> ransac_score_f;
    id<MTLComputePipelineState> ransac_red_best;
    id<MTLComputePipelineState> ransac_lm_init_part;
    id<MTLComputePipelineState> ransac_lm_init_fin;
    id<MTLComputePipelineState> ransac_lm_accum;
    id<MTLComputePipelineState> ransac_lm_step;
    id<MTLComputePipelineState> ransac_lm_eval;
    id<MTLComputePipelineState> ransac_lm_accept;
    id<MTLComputePipelineState> ransac_fin_model;
    id<MTLComputePipelineState> ransac_fin_mask;
    id<MTLComputePipelineState> ransac_summary;
    struct vision_gpu_cache *next;
} vision_gpu_cache;

static pthread_mutex_t g_vision_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static vision_gpu_cache *g_vision_cache_head = NULL;

static void clear_vision_cache(vision_gpu_cache *c)
{
    if (c == NULL) return;
    c->ro_dummy = nil;
    c->zero_u32 = nil;
    c->check_finite = nil;
    c->pyr_down = nil;
    c->lk_fast = nil;
    c->lk_gen = nil;
    c->lk_summary = nil;
    c->tvl1_zero = nil;
    c->tvl1_upsample = nil;
    c->tvl1_grad = nil;
    c->tvl1_warp = nil;
    c->tvl1_pd_fused4 = nil;
    c->tvl1_primal = nil;
    c->tvl1_dual = nil;
    c->tvl1_median = nil;
    c->tvl1_unpack = nil;
    c->tvl1_summary = nil;
    c->sgm_census = nil;
    c->sgm_path = nil;
    c->sgm_wta_r = nil;
    c->sgm_wta_l = nil;
    c->sgm_summary = nil;
    c->ransac_gen_h = nil;
    c->ransac_gen_f = nil;
    c->ransac_score_h = nil;
    c->ransac_score_f = nil;
    c->ransac_red_best = nil;
    c->ransac_lm_init_part = nil;
    c->ransac_lm_init_fin = nil;
    c->ransac_lm_accum = nil;
    c->ransac_lm_step = nil;
    c->ransac_lm_eval = nil;
    c->ransac_lm_accept = nil;
    c->ransac_fin_model = nil;
    c->ransac_fin_mask = nil;
    c->ransac_summary = nil;
}

static __attribute__((destructor)) void vision_gpu_cache_teardown(void)
{
    @autoreleasepool {
        pthread_mutex_lock(&g_vision_cache_lock);
        vision_gpu_cache *cur = g_vision_cache_head;
        g_vision_cache_head = NULL;
        while (cur != NULL) {
            vision_gpu_cache *nxt = cur->next;
            clear_vision_cache(cur);
            free(cur);
            cur = nxt;
        }
        pthread_mutex_unlock(&g_vision_cache_lock);
    }
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static vision_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                            size_t msz)
{
    const uint64_t rid = (uint64_t)dev.registryID;
    pthread_mutex_lock(&g_vision_cache_lock);
    for (vision_gpu_cache *c = g_vision_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == rid) {
            pthread_mutex_unlock(&g_vision_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    NSString *src = build_vision_msl_source();
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile vision Metal library");
        pthread_mutex_unlock(&g_vision_cache_lock);
        return NULL;
    }
    vision_gpu_cache *n = (vision_gpu_cache *)calloc(1u, sizeof *n);
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating vision pipeline cache");
        pthread_mutex_unlock(&g_vision_cache_lock);
        return NULL;
    }
    n->registry_id = rid;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModePrivate];
    n->zero_u32 = make_pso(dev, lib, @"vision_zero_u32", msg, msz);
    n->check_finite = make_pso(dev, lib, @"vision_check_finite", msg, msz);
    n->pyr_down = make_pso(dev, lib, @"vision_pyr_down_5tap", msg, msz);
    n->lk_fast = make_pso(dev, lib, @"vision_lk_track_fast", msg, msz);
    n->lk_gen = make_pso(dev, lib, @"vision_lk_track_gen", msg, msz);
    n->lk_summary = make_pso(dev, lib, @"vision_lk_summary", msg, msz);
    n->tvl1_zero = make_pso(dev, lib, @"vision_tvl1_zero", msg, msz);
    n->tvl1_upsample = make_pso(dev, lib, @"vision_tvl1_upsample", msg, msz);
    n->tvl1_grad = make_pso(dev, lib, @"vision_tvl1_grad", msg, msz);
    n->tvl1_warp = make_pso(dev, lib, @"vision_tvl1_warp", msg, msz);
    n->tvl1_pd_fused4 = make_pso(dev, lib, @"vision_tvl1_pd_fused4", msg, msz);
    n->tvl1_primal = make_pso(dev, lib, @"vision_tvl1_primal", msg, msz);
    n->tvl1_dual = make_pso(dev, lib, @"vision_tvl1_dual", msg, msz);
    n->tvl1_median = make_pso(dev, lib, @"vision_tvl1_median", msg, msz);
    n->tvl1_unpack = make_pso(dev, lib, @"vision_tvl1_unpack", msg, msz);
    n->tvl1_summary = make_pso(dev, lib, @"vision_tvl1_summary", msg, msz);
    n->sgm_census = make_pso(dev, lib, @"vision_sgm_census", msg, msz);
    n->sgm_path = make_pso(dev, lib, @"vision_sgm_path", msg, msz);
    n->sgm_wta_r = make_pso(dev, lib, @"vision_sgm_wta_r", msg, msz);
    n->sgm_wta_l = make_pso(dev, lib, @"vision_sgm_wta_l", msg, msz);
    n->sgm_summary = make_pso(dev, lib, @"vision_sgm_summary", msg, msz);
    n->ransac_gen_h = make_pso(dev, lib, @"vision_ransac_gen_h", msg, msz);
    n->ransac_gen_f = make_pso(dev, lib, @"vision_ransac_gen_f", msg, msz);
    n->ransac_score_h = make_pso(dev, lib, @"vision_ransac_score_h", msg, msz);
    n->ransac_score_f = make_pso(dev, lib, @"vision_ransac_score_f", msg, msz);
    n->ransac_red_best =
        make_pso(dev, lib, @"vision_ransac_red_best", msg, msz);
    n->ransac_lm_init_part =
        make_pso(dev, lib, @"vision_ransac_lm_init_part", msg, msz);
    n->ransac_lm_init_fin =
        make_pso(dev, lib, @"vision_ransac_lm_init_fin", msg, msz);
    n->ransac_lm_accum =
        make_pso(dev, lib, @"vision_ransac_lm_accum", msg, msz);
    n->ransac_lm_step = make_pso(dev, lib, @"vision_ransac_lm_step", msg, msz);
    n->ransac_lm_eval = make_pso(dev, lib, @"vision_ransac_lm_eval", msg, msz);
    n->ransac_lm_accept =
        make_pso(dev, lib, @"vision_ransac_lm_accept", msg, msz);
    n->ransac_fin_model =
        make_pso(dev, lib, @"vision_ransac_fin_model", msg, msz);
    n->ransac_fin_mask =
        make_pso(dev, lib, @"vision_ransac_fin_mask", msg, msz);
    n->ransac_summary = make_pso(dev, lib, @"vision_ransac_summary", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->zero_u32 != nil && n->check_finite != nil &&
         n->pyr_down != nil && n->lk_fast != nil && n->lk_gen != nil &&
         n->lk_summary != nil && n->tvl1_zero != nil &&
         n->tvl1_upsample != nil && n->tvl1_grad != nil &&
         n->tvl1_warp != nil && n->tvl1_pd_fused4 != nil &&
         n->tvl1_primal != nil && n->tvl1_dual != nil &&
         n->tvl1_median != nil && n->tvl1_unpack != nil &&
         n->tvl1_summary != nil && n->sgm_census != nil &&
         n->sgm_path != nil && n->sgm_wta_r != nil && n->sgm_wta_l != nil &&
         n->sgm_summary != nil && n->ransac_gen_h != nil &&
         n->ransac_gen_f != nil && n->ransac_score_h != nil &&
         n->ransac_score_f != nil && n->ransac_red_best != nil &&
         n->ransac_lm_init_part != nil && n->ransac_lm_init_fin != nil &&
         n->ransac_lm_accum != nil && n->ransac_lm_step != nil &&
         n->ransac_lm_eval != nil && n->ransac_lm_accept != nil &&
         n->ransac_fin_model != nil && n->ransac_fin_mask != nil &&
         n->ransac_summary != nil);
    if (!ok) {
        clear_vision_cache(n);
        free(n);
        pthread_mutex_unlock(&g_vision_cache_lock);
        return NULL;
    }
    n->next = g_vision_cache_head;
    g_vision_cache_head = n;
    pthread_mutex_unlock(&g_vision_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    VIS_SC_A0 = 0,     // pyr0 / flow_a / census_l / models
    VIS_SC_A1 = 1,     // pyr1 / flow_b / census_r / valid
    VIS_SC_A2 = 2,     // err_tmp / dual_a / s_vol / part_inl
    VIS_SC_A3 = 3,     // dual_b / tmp0 / part_cost
    VIS_SC_A4 = 4,     // grad / tmp1 / inl_flag
    VIS_SC_A5 = 5,     // warp / tmp2 / lm_part_sys
    VIS_SC_A6 = 6,     // disp_r / lm_part_cost
    VIS_SC_A7 = 7,     // lm_part_bad / lm_part_cnt
    VIS_SC_DUMMY_W = 8,// per-scratch private write sink (never ro_dummy!)
    VIS_SC_PRIV_COUNT = 9
};

enum {
    VIS_SC_SH_STATE = 0, // VisionState or RansacState (exact uint32 readbacks!)
    VIS_SC_SH_PYR0 = 1,  // shared pyr0 extra levels for HETERO LK
    VIS_SC_SH_PYR1 = 2,  // shared pyr1 extra levels for HETERO LK
    VIS_SC_SH_COUNT = 3
};

@interface BmVisionScratch : NSObject {
  @public
    id<MTLBuffer> _priv[VIS_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[VIS_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmVisionScratch
- (void)dealloc
{
    for (int i = 0; i < VIS_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < VIS_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmVisionScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmVisionScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmVisionScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmVisionScratch *> *_slots;
}
- (BmVisionScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmVisionScratch *)sc;
@end

@implementation BmVisionScratchPool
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
- (BmVisionScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmVisionScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmVisionScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmVisionScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmVisionScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    VIS_OP_LK = 0,
    VIS_OP_FLOW = 1,
    VIS_OP_SGM = 2,
    VIS_OP_RANSAC_H = 3,
    VIS_OP_RANSAC_F = 4,
    VIS_OP_COUNT = 5
};

typedef struct vision_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} vision_hetero_state;

struct bm_gpu_vision {
    bm_vision_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    vision_gpu_cache *cache;
    BmVisionScratch *sync_scratch;
    BmVisionScratchPool *encode_pool;
    float user_split_frac;
    vision_hetero_state hetero[VIS_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_vision_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static vision_gpu_cache *lazy_cache_build(bm_gpu_vision *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    vision_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_vision_build_lock);
    if (c->cache == NULL) {
        vision_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    vision_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_vision_build_lock);
    return out;
}

static vision_gpu_cache *lazy_cache_get(const bm_gpu_vision *ctx_in)
{
    return lazy_cache_build((bm_gpu_vision *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_vision *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + VISION_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_vision *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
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

static inline bm_status state_err_to_status(uint32_t ef)
{
    if ((ef & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((ef & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * VISION_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = VISION_HETERO_RATE_WEIGHT * cur +
                (1.0 - VISION_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > VISION_HETERO_OH_CAP_NS) ns = VISION_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_vision *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    vision_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < VISION_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_vision *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    vision_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = VISION_HETERO_MIN_FRAC;
                return VISION_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < VISION_HETERO_MIN_FRAC) f = VISION_HETERO_MIN_FRAC;
        if (f > VISION_HETERO_MAX_FRAC) f = VISION_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= VISION_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)VISION_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_vision *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    vision_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static void hetero_record_cpu_fallback(bm_gpu_vision *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    vision_hetero_state *tr = &eng->hetero[op];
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

static void finish_encode_scratch(bm_gpu_vision *eng, id<MTLCommandBuffer> cb,
                                  BmVisionScratch *sc, bm_status st)
{
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        sc.doneSig = next_sig;
    }
    [eng->encode_pool recycle:sc];
}

bm_status bm_gpu_vision_create(void *device, void *queue, bm_vision_mode mode,
                               bm_gpu_vision **out, char *message,
                               size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_vision_create arguments");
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
        bm_gpu_vision *eng = (bm_gpu_vision *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_vision");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->sync_scratch = [[BmVisionScratch alloc] init];
        eng->encode_pool = [[BmVisionScratchPool alloc] init];
        eng->user_split_frac = 0.0f;
        if (eng->sync_scratch == nil || eng->encode_pool == nil) {
            eng->dev = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->sync_scratch = nil;
            eng->encode_pool = nil;
            free(eng);
            set_msg(message, message_size,
                    "out of memory for vision scratch pool");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_VISION_CPU && mode != BM_VISION_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_vision_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_vision_free(bm_gpu_vision *ctx)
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

bm_status bm_gpu_vision_set_split(bm_gpu_vision *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Exact Dispatched Threadgroup-Width Guards (Checked BEFORE Any Encoder!)
// ---------------------------------------------------------------------------

static bm_status check_lk_psos(vision_gpu_cache *c)
{
    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->check_finite, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->pyr_down, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->lk_fast, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->lk_gen, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->lk_summary, VISION_RED_TG)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_tvl1_psos(vision_gpu_cache *c)
{
    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->check_finite, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->pyr_down, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_zero, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_upsample, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_grad, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_warp, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_pd_fused4, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_primal, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_dual, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_median, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_unpack, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->tvl1_summary, VISION_RED_TG)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_sgm_psos(vision_gpu_cache *c)
{
    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->check_finite, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgm_census, 256u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgm_path, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgm_wta_r, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgm_wta_l, 128u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sgm_summary, VISION_RED_TG)) != BM_OK) return st;
    return BM_OK;
}

static bm_status check_ransac_psos(vision_gpu_cache *c)
{
    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->check_finite, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ransac_gen_h, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ransac_gen_f, VISION_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ransac_score_h, 64u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ransac_score_f, 64u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ransac_red_best, VISION_RED_TG)) != BM_OK)
        return st;
    if ((st = check_pso_tg(c->ransac_lm_init_part, VISION_RED_TG)) != BM_OK)
        return st;
    if ((st = check_pso_tg(c->ransac_lm_init_fin, VISION_RED_TG)) != BM_OK)
        return st;
    if ((st = check_pso_tg(c->ransac_lm_accum, VISION_RED_TG)) != BM_OK)
        return st;
    if ((st = check_pso_tg(c->ransac_lm_step, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ransac_lm_eval, VISION_RED_TG)) != BM_OK)
        return st;
    if ((st = check_pso_tg(c->ransac_lm_accept, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ransac_fin_model, 1u)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ransac_fin_mask, VISION_RED_TG)) != BM_OK)
        return st;
    if ((st = check_pso_tg(c->ransac_summary, 1u)) != BM_OK) return st;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Core Encoders
// ---------------------------------------------------------------------------

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, vision_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t cnt)
{
    if (cnt == 0u) return;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&cnt length:sizeof cnt atIndex:1];
    [enc dispatchThreads:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];
}

static void enc_check_finite(id<MTLComputeCommandEncoder> enc,
                             vision_gpu_cache *c, id<MTLBuffer> src, size_t off,
                             id<MTLBuffer> st_buf, uint32_t cnt)
{
    if (cnt == 0u) return;
    [enc setComputePipelineState:c->check_finite];
    [enc setBuffer:src offset:off atIndex:0];
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&cnt length:sizeof cnt atIndex:2];
    [enc dispatchThreads:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];
}

static void enc_build_pyramid(id<MTLComputeCommandEncoder> enc,
                              vision_gpu_cache *c, id<MTLBuffer> img_l0,
                              size_t img_off, id<MTLBuffer> pyr_ex,
                              id<MTLBuffer> st_buf, uint32_t w0, uint32_t h0,
                              uint32_t levels, uint32_t off_out[6])
{
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
    pyr_dims_u32(w0, h0, levels, ws, hs);
    off_out[0] = 0u;
    size_t cur_f = 0u;
    for (uint32_t l = 1u; l < levels; l++) {
        off_out[l] = (uint32_t)cur_f;
        gpu_pyr_p pp = {ws[l - 1u], hs[l - 1u], ws[l], hs[l]};
        [enc setComputePipelineState:c->pyr_down];
        if (l == 1u) {
            [enc setBuffer:img_l0 offset:img_off atIndex:0];
        } else {
            [enc setBuffer:pyr_ex
                    offset:(size_t)off_out[l - 1u] * sizeof(float)
                   atIndex:0];
        }
        [enc setBuffer:pyr_ex offset:cur_f * sizeof(float) atIndex:1];
        [enc setBuffer:st_buf offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((ws[l] + 15u) / 16u,
                                              (hs[l] + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        cur_f += (size_t)ws[l] * hs[l];
    }
}

static bm_status encode_lk_pyr_only_impl(
    bm_gpu_vision *eng, id<MTLCommandBuffer> cb, BmVisionScratch *sc,
    const bm_vision_lk_desc *desc, id<MTLBuffer> i0_b, size_t i0_off,
    id<MTLBuffer> i1_b, size_t i1_off, int shared_pyr)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_lk_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const size_t ex_b =
        pyr_extra_floats(desc->width, desc->height, desc->pyr_levels) *
        sizeof(float);
    if (!ensure_sh(sc, eng->dev, VIS_SC_SH_STATE, sizeof(gpu_vision_state))) {
        return BM_ERR_MEMORY;
    }
    if (shared_pyr) {
        if (!ensure_sh(sc, eng->dev, VIS_SC_SH_PYR0, ex_b) ||
            !ensure_sh(sc, eng->dev, VIS_SC_SH_PYR1, ex_b)) {
            return BM_ERR_MEMORY;
        }
    } else {
        if (!ensure_priv(sc, eng->dev, VIS_SC_A0, ex_b) ||
            !ensure_priv(sc, eng->dev, VIS_SC_A1, ex_b)) {
            return BM_ERR_MEMORY;
        }
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    vision_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[VIS_SC_SH_STATE];
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_vision_state) / sizeof(uint32_t)));
    const uint32_t hw = desc->width * desc->height;
    enc_check_finite(enc, c, i0_b, i0_off, st_b, hw);
    enc_check_finite(enc, c, i1_b, i1_off, st_b, hw);

    id<MTLBuffer> p0 = shared_pyr ? sc->_sh[VIS_SC_SH_PYR0] : sc->_priv[VIS_SC_A0];
    id<MTLBuffer> p1 = shared_pyr ? sc->_sh[VIS_SC_SH_PYR1] : sc->_priv[VIS_SC_A1];
    uint32_t offs[6] = {0};
    enc_build_pyramid(enc, c, i0_b, i0_off, p0, st_b, desc->width, desc->height,
                      desc->pyr_levels, offs);
    enc_build_pyramid(enc, c, i1_b, i1_off, p1, st_b, desc->width, desc->height,
                      desc->pyr_levels, offs);
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_lk_impl(
    bm_gpu_vision *eng, id<MTLCommandBuffer> cb, BmVisionScratch *sc,
    const bm_vision_lk_desc *desc, id<MTLBuffer> i0_b, size_t i0_off,
    id<MTLBuffer> i1_b, size_t i1_off, id<MTLBuffer> pts0_b, size_t pts0_off,
    id<MTLBuffer> pinit_b, size_t pinit_off, id<MTLBuffer> pts1_b,
    size_t pts1_off, id<MTLBuffer> stat_b, size_t stat_off, id<MTLBuffer> err_b,
    size_t err_off, id<MTLBuffer> sum_b, size_t sum_off, uint32_t p_start,
    uint32_t p_end, int prebuilt_shared_pyr, int need_err_stats)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_lk_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const size_t ex_b =
        pyr_extra_floats(desc->width, desc->height, desc->pyr_levels) *
        sizeof(float);
    const int use_tmp_err = (err_b == nil && need_err_stats);
    if (!ensure_sh(sc, eng->dev, VIS_SC_SH_STATE, sizeof(gpu_vision_state)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_DUMMY_W, 64u) ||
        (!prebuilt_shared_pyr &&
         (!ensure_priv(sc, eng->dev, VIS_SC_A0, ex_b) ||
          !ensure_priv(sc, eng->dev, VIS_SC_A1, ex_b))) ||
        (use_tmp_err &&
         !ensure_priv(sc, eng->dev, VIS_SC_A2,
                      (size_t)desc->n_pts * sizeof(float)))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    vision_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[VIS_SC_SH_STATE];
    id<MTLBuffer> p0 = prebuilt_shared_pyr ? sc->_sh[VIS_SC_SH_PYR0]
                                           : sc->_priv[VIS_SC_A0];
    id<MTLBuffer> p1 = prebuilt_shared_pyr ? sc->_sh[VIS_SC_SH_PYR1]
                                           : sc->_priv[VIS_SC_A1];
    uint32_t offs[6] = {0};
    if (!prebuilt_shared_pyr) {
        enc_zero_u32(enc, c, st_b, 0u,
                     (uint32_t)(sizeof(gpu_vision_state) / sizeof(uint32_t)));
        const uint32_t hw = desc->width * desc->height;
        enc_check_finite(enc, c, i0_b, i0_off, st_b, hw);
        enc_check_finite(enc, c, i1_b, i1_off, st_b, hw);
        enc_build_pyramid(enc, c, i0_b, i0_off, p0, st_b, desc->width,
                          desc->height, desc->pyr_levels, offs);
        enc_build_pyramid(enc, c, i1_b, i1_off, p1, st_b, desc->width,
                          desc->height, desc->pyr_levels, offs);
    } else {
        uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
        pyr_dims_u32(desc->width, desc->height, desc->pyr_levels, ws, hs);
        size_t cur_f = 0u;
        for (uint32_t l = 1u; l < desc->pyr_levels; l++) {
            offs[l] = (uint32_t)cur_f;
            cur_f += (size_t)ws[l] * hs[l];
        }
    }

    const uint32_t count = p_end - p_start;
    enc_check_finite(enc, c, pts0_b,
                     pts0_off + (size_t)p_start * 2u * sizeof(float), st_b,
                     2u * count);
    if (pinit_b != nil) {
        enc_check_finite(enc, c, pinit_b,
                         pinit_off + (size_t)p_start * 2u * sizeof(float), st_b,
                         2u * count);
    }

    gpu_lk_p lp;
    memset(&lp, 0, sizeof lp);
    lp.p_start = p_start;
    lp.p_end = p_end;
    lp.n_pts = desc->n_pts;
    lp.pyr_levels = desc->pyr_levels;
    lp.win_radius = desc->win_radius;
    lp.max_iters = desc->max_iters;
    lp.flags = desc->flags;
    lp.has_init = (pinit_b != nil) ? 1u : 0u;
    lp.has_err = (err_b != nil || use_tmp_err) ? 1u : 0u;
    lp.eps2 = desc->eps * desc->eps;
    lp.min_eig_thresh = desc->min_eig_thresh;
    lp.fb2 = desc->fb_max_err * desc->fb_max_err;
    pyr_dims_u32(desc->width, desc->height, desc->pyr_levels, lp.ws, lp.hs);
    for (uint32_t l = 0u; l < desc->pyr_levels; l++) lp.off[l] = offs[l];

    id<MTLBuffer> err_use =
        (err_b != nil) ? err_b
                       : (use_tmp_err ? sc->_priv[VIS_SC_A2]
                                      : sc->_priv[VIS_SC_DUMMY_W]);
    size_t err_use_off = (err_b != nil) ? err_off : 0u;

    const int use_fast = (desc->win_radius <= 7u) &&
                         ((desc->flags & BM_VISION_LK_AFFINE) == 0u);
    [enc setComputePipelineState:(use_fast ? c->lk_fast : c->lk_gen)];
    [enc setBuffer:i0_b offset:i0_off atIndex:0];
    [enc setBuffer:(p0 != nil ? p0 : c->ro_dummy) offset:0u atIndex:1];
    [enc setBuffer:i1_b offset:i1_off atIndex:2];
    [enc setBuffer:(p1 != nil ? p1 : c->ro_dummy) offset:0u atIndex:3];
    [enc setBuffer:pts0_b offset:pts0_off atIndex:4];
    [enc setBuffer:(pinit_b != nil ? pinit_b : c->ro_dummy)
            offset:(pinit_b != nil ? pinit_off : 0u)
           atIndex:5];
    [enc setBuffer:pts1_b offset:pts1_off atIndex:6];
    [enc setBuffer:stat_b offset:stat_off atIndex:7];
    [enc setBuffer:err_use offset:err_use_off atIndex:8];
    [enc setBuffer:st_b offset:0u atIndex:9];
    [enc setBytes:&lp length:sizeof lp atIndex:10];
    if (use_fast) {
        [enc dispatchThreadgroups:MTLSizeMake((count + 3u) / 4u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (need_err_stats || sum_b != nil) {
        uint32_t cfg[4] = {p_start, p_end, lp.has_err, sum_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->lk_summary];
        [enc setBuffer:stat_b offset:stat_off atIndex:0];
        [enc setBuffer:err_use offset:err_use_off atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[VIS_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:3];
        [enc setBytes:cfg length:sizeof cfg atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_tvl1_impl(
    bm_gpu_vision *eng, id<MTLCommandBuffer> cb, BmVisionScratch *sc,
    const bm_vision_flow_tvl1_desc *desc, id<MTLBuffer> i0_b, size_t i0_off,
    id<MTLBuffer> i1_b, size_t i1_off, id<MTLBuffer> fu_b, size_t fu_off,
    id<MTLBuffer> fv_b, size_t fv_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t b_start, uint32_t b_end, int need_stats)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_tvl1_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t w0 = desc->width, h0 = desc->height;
    const size_t hw = (size_t)w0 * h0;
    const size_t ex_b =
        pyr_extra_floats(w0, h0, desc->n_scales) * sizeof(float);
    if (!ensure_sh(sc, eng->dev, VIS_SC_SH_STATE, sizeof(gpu_vision_state)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A0, hw * 2u * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A1, hw * 2u * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A2, hw * 4u * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A3, hw * 4u * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A4, hw * 2u * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A5, hw * 4u * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A6, ex_b) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A7, ex_b) ||
        !ensure_priv(sc, eng->dev, VIS_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    vision_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[VIS_SC_SH_STATE];
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_vision_state) / sizeof(uint32_t)));

    const uint32_t slice_pix = (uint32_t)((size_t)(b_end - b_start) * hw);
    const size_t b0_off = (size_t)b_start * hw * sizeof(float);
    enc_check_finite(enc, c, i0_b, i0_off + b0_off, st_b, slice_pix);
    enc_check_finite(enc, c, i1_b, i1_off + b0_off, st_b, slice_pix);

    uint32_t ws[BM_VISION_MAX_TVL1_SCALES], hs[BM_VISION_MAX_TVL1_SCALES];
    pyr_dims_u32(w0, h0, desc->n_scales, ws, hs);
    const float lt = desc->lambda * desc->theta;
    const float taut = desc->tau / desc->theta;
    const int do_med = (desc->flags & BM_VISION_FLOW_MEDIAN_FILTER) != 0u;

    for (uint32_t b = b_start; b < b_end; b++) {
        const size_t f_off = (size_t)b * hw * sizeof(float);
        uint32_t offs[6] = {0};
        enc_build_pyramid(enc, c, i0_b, i0_off + f_off, sc->_priv[VIS_SC_A6],
                          st_b, w0, h0, desc->n_scales, offs);
        enc_build_pyramid(enc, c, i1_b, i1_off + f_off, sc->_priv[VIS_SC_A7],
                          st_b, w0, h0, desc->n_scales, offs);

        id<MTLBuffer> flow_cur = sc->_priv[VIS_SC_A0];
        id<MTLBuffer> flow_alt = sc->_priv[VIS_SC_A1];
        id<MTLBuffer> dual_cur = sc->_priv[VIS_SC_A2];
        id<MTLBuffer> dual_alt = sc->_priv[VIS_SC_A3];

        for (int s = (int)desc->n_scales - 1; s >= 0; s--) {
            const uint32_t sw = ws[s], sh = hs[s];
            const uint32_t sn = sw * sh;
            gpu_tvl1_p tp = {sw,
                             sh,
                             (s + 1 < (int)desc->n_scales) ? ws[s + 1] : sw,
                             (s + 1 < (int)desc->n_scales) ? hs[s + 1] : sh,
                             lt,
                             desc->theta,
                             taut,
                             0.0f};
            if (s == (int)desc->n_scales - 1) {
                [enc setComputePipelineState:c->tvl1_zero];
                [enc setBuffer:flow_cur offset:0u atIndex:0];
                [enc setBuffer:dual_cur offset:0u atIndex:1];
                [enc setBuffer:st_b offset:0u atIndex:2];
                [enc setBytes:&sn length:sizeof sn atIndex:3];
                [enc dispatchThreads:MTLSizeMake(sn, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];
            } else {
                [enc setComputePipelineState:c->tvl1_upsample];
                [enc setBuffer:flow_cur offset:0u atIndex:0];
                [enc setBuffer:dual_cur offset:0u atIndex:1];
                [enc setBuffer:flow_alt offset:0u atIndex:2];
                [enc setBuffer:dual_alt offset:0u atIndex:3];
                [enc setBuffer:st_b offset:0u atIndex:4];
                [enc setBytes:&tp length:sizeof tp atIndex:5];
                [enc dispatchThreads:MTLSizeMake(sw, sh, 1u)
                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                id<MTLBuffer> tf = flow_cur; flow_cur = flow_alt; flow_alt = tf;
                id<MTLBuffer> td = dual_cur; dual_cur = dual_alt; dual_alt = td;
            }

            id<MTLBuffer> i0_s = (s == 0) ? i0_b : sc->_priv[VIS_SC_A6];
            size_t i0_s_off =
                (s == 0) ? (i0_off + f_off) : ((size_t)offs[s] * sizeof(float));
            id<MTLBuffer> i1_s = (s == 0) ? i1_b : sc->_priv[VIS_SC_A7];
            size_t i1_s_off =
                (s == 0) ? (i1_off + f_off) : ((size_t)offs[s] * sizeof(float));

            [enc setComputePipelineState:c->tvl1_grad];
            [enc setBuffer:i1_s offset:i1_s_off atIndex:0];
            [enc setBuffer:sc->_priv[VIS_SC_A4] offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&tp length:sizeof tp atIndex:3];
            [enc dispatchThreads:MTLSizeMake(sw, sh, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

            const MTLSize tg16 = MTLSizeMake(16u, 16u, 1u);
            const MTLSize grid16 =
                MTLSizeMake((sw + 15u) / 16u, (sh + 15u) / 16u, 1u);

            for (uint32_t warp = 0u; warp < desc->n_warps; warp++) {
                [enc setComputePipelineState:c->tvl1_warp];
                [enc setBuffer:i0_s offset:i0_s_off atIndex:0];
                [enc setBuffer:i1_s offset:i1_s_off atIndex:1];
                [enc setBuffer:sc->_priv[VIS_SC_A4] offset:0u atIndex:2];
                [enc setBuffer:flow_cur offset:0u atIndex:3];
                [enc setBuffer:sc->_priv[VIS_SC_A5] offset:0u atIndex:4];
                [enc setBuffer:st_b offset:0u atIndex:5];
                [enc setBytes:&tp length:sizeof tp atIndex:6];
                [enc dispatchThreads:MTLSizeMake(sw, sh, 1u)
                    threadsPerThreadgroup:tg16];

                uint32_t rem = desc->n_iters;
                while (rem >= 4u) {
                    [enc setComputePipelineState:c->tvl1_pd_fused4];
                    [enc setBuffer:flow_cur offset:0u atIndex:0];
                    [enc setBuffer:dual_cur offset:0u atIndex:1];
                    [enc setBuffer:sc->_priv[VIS_SC_A5] offset:0u atIndex:2];
                    [enc setBuffer:flow_alt offset:0u atIndex:3];
                    [enc setBuffer:dual_alt offset:0u atIndex:4];
                    [enc setBuffer:st_b offset:0u atIndex:5];
                    [enc setBytes:&tp length:sizeof tp atIndex:6];
                    [enc dispatchThreadgroups:grid16 threadsPerThreadgroup:tg16];
                    id<MTLBuffer> tf = flow_cur; flow_cur = flow_alt; flow_alt = tf;
                    id<MTLBuffer> td = dual_cur; dual_cur = dual_alt; dual_alt = td;
                    rem -= 4u;
                }
                while (rem > 0u) {
                    [enc setComputePipelineState:c->tvl1_primal];
                    [enc setBuffer:flow_cur offset:0u atIndex:0];
                    [enc setBuffer:dual_cur offset:0u atIndex:1];
                    [enc setBuffer:sc->_priv[VIS_SC_A5] offset:0u atIndex:2];
                    [enc setBuffer:st_b offset:0u atIndex:3];
                    [enc setBytes:&tp length:sizeof tp atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(sw, sh, 1u)
                        threadsPerThreadgroup:tg16];

                    [enc setComputePipelineState:c->tvl1_dual];
                    [enc setBuffer:flow_cur offset:0u atIndex:0];
                    [enc setBuffer:dual_cur offset:0u atIndex:1];
                    [enc setBuffer:st_b offset:0u atIndex:2];
                    [enc setBytes:&tp length:sizeof tp atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(sw, sh, 1u)
                        threadsPerThreadgroup:tg16];
                    rem--;
                }
                if (do_med) {
                    [enc setComputePipelineState:c->tvl1_median];
                    [enc setBuffer:flow_cur offset:0u atIndex:0];
                    [enc setBuffer:flow_alt offset:0u atIndex:1];
                    [enc setBuffer:st_b offset:0u atIndex:2];
                    [enc setBytes:&tp length:sizeof tp atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(sw, sh, 1u)
                        threadsPerThreadgroup:tg16];
                    id<MTLBuffer> tf = flow_cur; flow_cur = flow_alt; flow_alt = tf;
                }
            }
        }

        const uint32_t hw32 = (uint32_t)hw;
        [enc setComputePipelineState:c->tvl1_unpack];
        [enc setBuffer:flow_cur offset:0u atIndex:0];
        [enc setBuffer:fu_b offset:fu_off + f_off atIndex:1];
        [enc setBuffer:fv_b offset:fv_off + f_off atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&hw32 length:sizeof hw32 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(hw32, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];
    }

    if (need_stats || sum_b != nil) {
        uint32_t cfg[2] = {slice_pix, sum_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->tvl1_summary];
        [enc setBuffer:fu_b offset:fu_off + b0_off atIndex:0];
        [enc setBuffer:fv_b offset:fv_off + b0_off atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[VIS_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:3];
        [enc setBytes:cfg length:sizeof cfg atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sgm_impl(
    bm_gpu_vision *eng, id<MTLCommandBuffer> cb, BmVisionScratch *sc,
    const bm_vision_stereo_sgm_desc *desc, id<MTLBuffer> il_b, size_t il_off,
    id<MTLBuffer> ir_b, size_t ir_off, id<MTLBuffer> d_b, size_t d_off,
    id<MTLBuffer> sum_b, size_t sum_off, uint32_t b_start, uint32_t b_end,
    int need_stats)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_sgm_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t w = desc->width, h = desc->height;
    const uint32_t d = desc->num_disparities;
    const uint32_t d_pad = ((d + 31u) / 32u) * 32u;
    const uint32_t max_bits =
        (desc->census == BM_VISION_CENSUS_5X5) ? 24u : 62u;
    const int fast_u8 = (max_bits + desc->p2 <= 255u);
    const size_t hw = (size_t)w * h;
    const size_t c_bytes = hw * sizeof(uint64_t);
    const size_t s_bytes = hw * d * sizeof(uint16_t);
    const size_t t_bytes = fast_u8 ? (hw * d * sizeof(uint8_t)) : 64u;
    const size_t dr_bytes =
        ((desc->flags & BM_VISION_SGM_LR_CHECK) != 0u) ? (hw * sizeof(uint16_t))
                                                       : 64u;

    if (!ensure_sh(sc, eng->dev, VIS_SC_SH_STATE, sizeof(gpu_vision_state)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A0, c_bytes) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A1, c_bytes) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A2, s_bytes) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A3, t_bytes) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A4, t_bytes) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A5, t_bytes) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A6, dr_bytes) ||
        !ensure_priv(sc, eng->dev, VIS_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    vision_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[VIS_SC_SH_STATE];
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_vision_state) / sizeof(uint32_t)));
    const uint32_t slice_pix = (uint32_t)((size_t)(b_end - b_start) * hw);
    const size_t b0_off = (size_t)b_start * hw * sizeof(float);
    enc_check_finite(enc, c, il_b, il_off + b0_off, st_b, slice_pix);
    enc_check_finite(enc, c, ir_b, ir_off + b0_off, st_b, slice_pix);

    static const int32_t dirs[8][2] = {{0, 1},  {0, -1},  {1, 0},  {-1, 0},
                                       {1, 1},  {-1, -1}, {1, -1}, {-1, 1}};
    gpu_sgm_p sp;
    memset(&sp, 0, sizeof sp);
    sp.w = w;
    sp.h = h;
    sp.d = d;
    sp.d_pad = d_pad;
    sp.m_per_th = d_pad / 32u;
    sp.p1 = desc->p1;
    sp.p2 = desc->p2;
    sp.max_bits = max_bits;
    sp.census_7x9 = (desc->census == BM_VISION_CENSUS_7X9) ? 1u : 0u;
    sp.subpixel = (desc->flags & BM_VISION_SGM_NO_SUBPIXEL) == 0u ? 1u : 0u;
    sp.lr_check = (desc->flags & BM_VISION_SGM_LR_CHECK) != 0u ? 1u : 0u;
    sp.lr_max_diff = desc->lr_max_diff;
    sp.uniq_ratio = desc->uniqueness_ratio;

    const MTLSize cen_grid = MTLSizeMake((w + 15u) / 16u, (h + 15u) / 16u, 1u);
    const MTLSize cen_tg = MTLSizeMake(16u, 16u, 1u);
    const uint32_t wta_tgs = (uint32_t)((hw + 3u) / 4u);

    for (uint32_t b = b_start; b < b_end; b++) {
        const size_t f_off = (size_t)b * hw * sizeof(float);
        [enc setComputePipelineState:c->sgm_census];
        [enc setBuffer:il_b offset:il_off + f_off atIndex:0];
        [enc setBuffer:sc->_priv[VIS_SC_A0] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:cen_grid threadsPerThreadgroup:cen_tg];

        [enc setComputePipelineState:c->sgm_census];
        [enc setBuffer:ir_b offset:ir_off + f_off atIndex:0];
        [enc setBuffer:sc->_priv[VIS_SC_A1] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:cen_grid threadsPerThreadgroup:cen_tg];

        for (uint32_t pi = 0u; pi < desc->num_paths; pi++) {
            sp.dy = dirs[pi][0];
            sp.dx = dirs[pi][1];
            sp.n_lines = (sp.dy == 0) ? h : ((sp.dx == 0) ? w : (w + h - 1u));
            id<MTLBuffer> t0 = sc->_priv[VIS_SC_A3];
            id<MTLBuffer> t1 = sc->_priv[VIS_SC_A4];
            id<MTLBuffer> t2 = sc->_priv[VIS_SC_A5];
            if (fast_u8) {
                uint32_t grp_idx = pi & 3u;
                if (grp_idx < 3u) {
                    sp.mode = 0u;
                    t0 = (grp_idx == 0u) ? sc->_priv[VIS_SC_A3]
                                         : ((grp_idx == 1u)
                                                ? sc->_priv[VIS_SC_A4]
                                                : sc->_priv[VIS_SC_A5]);
                } else {
                    sp.mode = (pi == 3u) ? 1u : 2u;
                }
            } else {
                sp.mode = (pi == 0u) ? 3u : 4u;
            }
            [enc setComputePipelineState:c->sgm_path];
            [enc setBuffer:sc->_priv[VIS_SC_A0] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[VIS_SC_A1] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[VIS_SC_A2] offset:0u atIndex:2];
            [enc setBuffer:t0 offset:0u atIndex:3];
            [enc setBuffer:t1 offset:0u atIndex:4];
            [enc setBuffer:t2 offset:0u atIndex:5];
            [enc setBuffer:st_b offset:0u atIndex:6];
            [enc setBytes:&sp length:sizeof sp atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((sp.n_lines + 3u) / 4u, 1u,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }

        if (sp.lr_check != 0u) {
            [enc setComputePipelineState:c->sgm_wta_r];
            [enc setBuffer:sc->_priv[VIS_SC_A2] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[VIS_SC_A6] offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&sp length:sizeof sp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(wta_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        [enc setComputePipelineState:c->sgm_wta_l];
        [enc setBuffer:sc->_priv[VIS_SC_A2] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[VIS_SC_A6] offset:0u atIndex:1];
        [enc setBuffer:d_b offset:d_off + f_off atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(wta_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (need_stats || sum_b != nil) {
        uint32_t cfg[2] = {slice_pix, sum_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->sgm_summary];
        [enc setBuffer:d_b offset:d_off + b0_off atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[VIS_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_ransac_impl(
    bm_gpu_vision *eng, id<MTLCommandBuffer> cb, BmVisionScratch *sc,
    const bm_vision_ransac_desc *desc, int is_fundamental, id<MTLBuffer> p0_b,
    size_t p0_off, id<MTLBuffer> p1_b, size_t p1_off, id<MTLBuffer> mod_b,
    size_t mod_off, id<MTLBuffer> mask_b, size_t mask_off, id<MTLBuffer> sum_b,
    size_t sum_off, uint32_t h_start, uint32_t h_end, int run_lm_and_fin)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    bm_status st = check_ransac_psos(lazy_cache_get(eng));
    if (st != BM_OK) return st;
    const uint32_t n_hyps = h_end - h_start;
    const uint32_t is_7pt =
        (is_fundamental && ((desc->flags & BM_VISION_RANSAC_F_7PT) != 0u)) ? 1u
                                                                           : 0u;
    const uint32_t n_slots = is_7pt ? (n_hyps * 3u) : n_hyps;
    const uint32_t n_chunks =
        (desc->n_corr >= 1024u)
            ? ((n_slots <= 4096u) ? 16u : ((n_slots <= 16384u) ? 8u : 4u))
            : 1u;
    const uint32_t ng = red_groups_for(desc->n_corr);
    const size_t mod_floats = is_fundamental ? 9u : 18u;

    if (!ensure_sh(sc, eng->dev, VIS_SC_SH_STATE, sizeof(gpu_ransac_state)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A0,
                     (size_t)n_slots * mod_floats * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A1, (size_t)n_slots) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A2,
                     (size_t)n_chunks * n_slots * sizeof(uint32_t)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_A3,
                     (size_t)n_chunks * n_slots * sizeof(float)) ||
        !ensure_priv(sc, eng->dev, VIS_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (run_lm_and_fin) {
        if (!ensure_priv(sc, eng->dev, VIS_SC_A4, (size_t)desc->n_corr) ||
            !ensure_priv(sc, eng->dev, VIS_SC_A5, (size_t)ng * 44u * 8u) ||
            !ensure_priv(sc, eng->dev, VIS_SC_A6, (size_t)ng * 8u) ||
            !ensure_priv(sc, eng->dev, VIS_SC_A7,
                         (size_t)ng * sizeof(uint32_t))) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    vision_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> st_b = sc->_sh[VIS_SC_SH_STATE];
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_ransac_state) / sizeof(uint32_t)));
    enc_check_finite(enc, c, p0_b, p0_off, st_b, 2u * desc->n_corr);
    enc_check_finite(enc, c, p1_b, p1_off, st_b, 2u * desc->n_corr);

    gpu_ransac_p rp;
    memset(&rp, 0, sizeof rp);
    rp.n_corr = desc->n_corr;
    rp.h_start = h_start;
    rp.h_end = h_end;
    rp.n_slots = n_slots;
    rp.n_chunks = n_chunks;
    rp.is_fundamental = is_fundamental ? 1u : 0u;
    rp.is_7pt = is_7pt;
    rp.has_mask = (mask_b != nil) ? 1u : 0u;
    rp.k0 = (uint32_t)(desc->seed & 0xFFFFFFFFull);
    rp.k1 = (uint32_t)(desc->seed >> 32);
    rp.ng = ng;
    rp.lm_max_iters = desc->lm_max_iters;
    rp.t2 = desc->inlier_thresh * desc->inlier_thresh;
    rp.lm_lambda_init =
        (desc->lm_lambda > 0.0f) ? desc->lm_lambda : VISION_DEFAULT_LM_LAMBDA;

    // 1. Minimal sample model generation
    [enc setComputePipelineState:(is_fundamental ? c->ransac_gen_f
                                                 : c->ransac_gen_h)];
    [enc setBuffer:p0_b offset:p0_off atIndex:0];
    [enc setBuffer:p1_b offset:p1_off atIndex:1];
    [enc setBuffer:sc->_priv[VIS_SC_A0] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[VIS_SC_A1] offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&rp length:sizeof rp atIndex:5];
    [enc dispatchThreads:MTLSizeMake(n_hyps, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];

    // 2. Massively parallel TG-staged Split-N inlier scoring
    [enc setComputePipelineState:(is_fundamental ? c->ransac_score_f
                                                 : c->ransac_score_h)];
    [enc setBuffer:p0_b offset:p0_off atIndex:0];
    [enc setBuffer:p1_b offset:p1_off atIndex:1];
    [enc setBuffer:sc->_priv[VIS_SC_A0] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[VIS_SC_A1] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[VIS_SC_A2] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[VIS_SC_A3] offset:0u atIndex:5];
    [enc setBuffer:st_b offset:0u atIndex:6];
    [enc setBytes:&rp length:sizeof rp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((n_slots + 63u) / 64u, n_chunks, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    // 3. Deterministic tie-broken best hypothesis reduction
    [enc setComputePipelineState:c->ransac_red_best];
    [enc setBuffer:sc->_priv[VIS_SC_A1] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[VIS_SC_A2] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[VIS_SC_A3] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[VIS_SC_A0] offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&rp length:sizeof rp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];

    if (run_lm_and_fin) {
        // 4. Exact single-CB Levenberg-Marquardt nonlinear refinement
        if (desc->lm_max_iters > 0u) {
            [enc setComputePipelineState:c->ransac_lm_init_part];
            [enc setBuffer:p0_b offset:p0_off atIndex:0];
            [enc setBuffer:p1_b offset:p1_off atIndex:1];
            [enc setBuffer:sc->_priv[VIS_SC_A4] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[VIS_SC_A7] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[VIS_SC_A6] offset:0u atIndex:4];
            [enc setBuffer:st_b offset:0u atIndex:5];
            [enc setBytes:&rp length:sizeof rp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];

            [enc setComputePipelineState:c->ransac_lm_init_fin];
            [enc setBuffer:sc->_priv[VIS_SC_A7] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[VIS_SC_A6] offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBuffer:p0_b offset:p0_off atIndex:3];
            [enc setBuffer:p1_b offset:p1_off atIndex:4];
            [enc setBuffer:sc->_priv[VIS_SC_A4] offset:0u atIndex:5];
            [enc setBytes:&rp length:sizeof rp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];

            for (uint32_t it = 0u; it < desc->lm_max_iters; it++) {
                [enc setComputePipelineState:c->ransac_lm_accum];
                [enc setBuffer:p0_b offset:p0_off atIndex:0];
                [enc setBuffer:p1_b offset:p1_off atIndex:1];
                [enc setBuffer:sc->_priv[VIS_SC_A4] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[VIS_SC_A5] offset:0u atIndex:3];
                [enc setBuffer:st_b offset:0u atIndex:4];
                [enc setBytes:&rp length:sizeof rp atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];

                [enc setComputePipelineState:c->ransac_lm_step];
                [enc setBuffer:sc->_priv[VIS_SC_A5] offset:0u atIndex:0];
                [enc setBuffer:st_b offset:0u atIndex:1];
                [enc setBytes:&rp length:sizeof rp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

                [enc setComputePipelineState:c->ransac_lm_eval];
                [enc setBuffer:p0_b offset:p0_off atIndex:0];
                [enc setBuffer:p1_b offset:p1_off atIndex:1];
                [enc setBuffer:sc->_priv[VIS_SC_A4] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[VIS_SC_A6] offset:0u atIndex:3];
                [enc setBuffer:sc->_priv[VIS_SC_A7] offset:0u atIndex:4];
                [enc setBuffer:st_b offset:0u atIndex:5];
                [enc setBytes:&rp length:sizeof rp atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];

                [enc setComputePipelineState:c->ransac_lm_accept];
                [enc setBuffer:sc->_priv[VIS_SC_A6] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[VIS_SC_A7] offset:0u atIndex:1];
                [enc setBuffer:st_b offset:0u atIndex:2];
                [enc setBytes:&rp length:sizeof rp atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
            }
        }

        // 5. Canonicalize output model + final inlier mask + exact summary
        [enc setComputePipelineState:c->ransac_fin_model];
        [enc setBuffer:st_b offset:0u atIndex:0];
        [enc setBuffer:mod_b offset:mod_off atIndex:1];
        [enc setBytes:&rp length:sizeof rp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        [enc setComputePipelineState:c->ransac_fin_mask];
        [enc setBuffer:p0_b offset:p0_off atIndex:0];
        [enc setBuffer:p1_b offset:p1_off atIndex:1];
        [enc setBuffer:(mask_b != nil ? mask_b : sc->_priv[VIS_SC_DUMMY_W])
                offset:(mask_b != nil ? mask_off : 0u)
               atIndex:2];
        [enc setBuffer:sc->_priv[VIS_SC_A7] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[VIS_SC_A6] offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&rp length:sizeof rp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(VISION_RED_TG, 1u, 1u)];

        uint32_t cfg[2] = {ng, sum_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->ransac_summary];
        [enc setBuffer:sc->_priv[VIS_SC_A7] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[VIS_SC_A6] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[VIS_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:3];
        [enc setBytes:cfg length:sizeof cfg atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-Command-Buffer _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_vision_lk_track_f32_encode(
    bm_gpu_vision *ctx, void *cb_ptr, const bm_vision_lk_desc *desc,
    void *img0_buf, size_t img0_off, void *img1_buf, size_t img1_off,
    void *pts0_buf, size_t pts0_off, void *pts1_init_buf, size_t pts1_init_off,
    void *pts1_out_buf, size_t pts1_out_off, void *status_out_buf,
    size_t status_out_off, void *err_out_buf, size_t err_out_off,
    void *summary_buf, size_t summary_off, const bm_vision_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_vision_lk_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> i0b = (__bridge id<MTLBuffer>)img0_buf;
        id<MTLBuffer> i1b = (__bridge id<MTLBuffer>)img1_buf;
        id<MTLBuffer> p0b = (__bridge id<MTLBuffer>)pts0_buf;
        id<MTLBuffer> pib = (__bridge id<MTLBuffer>)pts1_init_buf;
        id<MTLBuffer> p1b = (__bridge id<MTLBuffer>)pts1_out_buf;
        id<MTLBuffer> stb = (__bridge id<MTLBuffer>)status_out_buf;
        id<MTLBuffer> erb = (__bridge id<MTLBuffer>)err_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t img_b = (size_t)desc->height * desc->width * sizeof(float);
        const size_t pts_b = (size_t)desc->n_pts * 2u * sizeof(float);
        const size_t st_b = (size_t)desc->n_pts * sizeof(uint32_t);
        const size_t er_b = (size_t)desc->n_pts * sizeof(float);
        const size_t sum_b = BM_VISION_LK_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(i0b, img0_off, img_b) ||
            !check_range4(i1b, img1_off, img_b) ||
            !check_range4(p0b, pts0_off, pts_b) ||
            (pib != nil && !check_range4(pib, pts1_init_off, pts_b)) ||
            !check_range4(p1b, pts1_out_off, pts_b) ||
            !check_range4(stb, status_out_off, st_b) ||
            (erb != nil && !check_range4(erb, err_out_off, er_b)) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[4] = {{p1b, pts1_out_off, pts_b},
                             {stb, status_out_off, st_b},
                             {erb, err_out_off, erb != nil ? er_b : 0u},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[4] = {{i0b, img0_off, img_b},
                            {i1b, img1_off, img_b},
                            {p0b, pts0_off, pts_b},
                            {pib, pts1_init_off, pib != nil ? pts_b : 0u}};
        if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

        BmVisionScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_lk_impl(ctx, cb, sc, desc, i0b, img0_off, i1b, img1_off,
                            p0b, pts0_off, pib, pts1_init_off, p1b,
                            pts1_out_off, stb, status_out_off, erb, err_out_off,
                            sb, summary_off, 0u, desc->n_pts, 0, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_vision_flow_tvl1_f32_encode(
    bm_gpu_vision *ctx, void *cb_ptr, const bm_vision_flow_tvl1_desc *desc,
    void *img0_buf, size_t img0_off, void *img1_buf, size_t img1_off,
    void *flow_u_out_buf, size_t flow_u_out_off, void *flow_v_out_buf,
    size_t flow_v_out_off, void *summary_buf, size_t summary_off,
    const bm_vision_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_vision_flow_tvl1_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> i0b = (__bridge id<MTLBuffer>)img0_buf;
        id<MTLBuffer> i1b = (__bridge id<MTLBuffer>)img1_buf;
        id<MTLBuffer> fub = (__bridge id<MTLBuffer>)flow_u_out_buf;
        id<MTLBuffer> fvb = (__bridge id<MTLBuffer>)flow_v_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t tot_b =
            (size_t)desc->batch * desc->height * desc->width * sizeof(float);
        const size_t sum_b = BM_VISION_FLOW_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(i0b, img0_off, tot_b) ||
            !check_range4(i1b, img1_off, tot_b) ||
            !check_range4(fub, flow_u_out_off, tot_b) ||
            !check_range4(fvb, flow_v_out_off, tot_b) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {{fub, flow_u_out_off, tot_b},
                             {fvb, flow_v_out_off, tot_b},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[2] = {{i0b, img0_off, tot_b}, {i1b, img1_off, tot_b}};
        if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

        BmVisionScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_tvl1_impl(ctx, cb, sc, desc, i0b, img0_off, i1b, img1_off,
                              fub, flow_u_out_off, fvb, flow_v_out_off, sb,
                              summary_off, 0u, desc->batch, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_vision_stereo_sgm_f32_encode(
    bm_gpu_vision *ctx, void *cb_ptr, const bm_vision_stereo_sgm_desc *desc,
    void *img_left_buf, size_t img_left_off, void *img_right_buf,
    size_t img_right_off, void *disp_out_buf, size_t disp_out_off,
    void *summary_buf, size_t summary_off, const bm_vision_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_vision_stereo_sgm_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ilb = (__bridge id<MTLBuffer>)img_left_buf;
        id<MTLBuffer> irb = (__bridge id<MTLBuffer>)img_right_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)disp_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t tot_b =
            (size_t)desc->batch * desc->height * desc->width * sizeof(float);
        const size_t sum_b = BM_VISION_SGM_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(ilb, img_left_off, tot_b) ||
            !check_range4(irb, img_right_off, tot_b) ||
            !check_range4(db, disp_out_off, tot_b) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{db, disp_out_off, tot_b},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[2] = {{ilb, img_left_off, tot_b},
                            {irb, img_right_off, tot_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        BmVisionScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_sgm_impl(ctx, cb, sc, desc, ilb, img_left_off, irb,
                             img_right_off, db, disp_out_off, sb, summary_off,
                             0u, desc->batch, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

static bm_status ransac_encode_common(
    bm_gpu_vision *ctx, void *cb_ptr, const bm_vision_ransac_desc *desc,
    int is_fundamental, void *pts0_buf, size_t pts0_off, void *pts1_buf,
    size_t pts1_off, void *mod_out_buf, size_t mod_out_off,
    void *inlier_mask_out_buf, size_t inlier_mask_out_off, void *summary_buf,
    size_t summary_off, const bm_vision_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = is_fundamental
                       ? bm_vision_ransac_fundamental_desc_check(desc)
                       : bm_vision_ransac_homography_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> p0b = (__bridge id<MTLBuffer>)pts0_buf;
        id<MTLBuffer> p1b = (__bridge id<MTLBuffer>)pts1_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mod_out_buf;
        id<MTLBuffer> mkb = (__bridge id<MTLBuffer>)inlier_mask_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t pts_b = (size_t)desc->n_corr * 2u * sizeof(float);
        const size_t mod_b = 9u * sizeof(float);
        const size_t msk_b = (size_t)desc->n_corr * sizeof(uint32_t);
        const size_t sum_b = BM_VISION_RANSAC_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(p0b, pts0_off, pts_b) ||
            !check_range4(p1b, pts1_off, pts_b) ||
            !check_range4(mb, mod_out_off, mod_b) ||
            (mkb != nil && !check_range4(mkb, inlier_mask_out_off, msk_b)) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {{mb, mod_out_off, mod_b},
                             {mkb, inlier_mask_out_off,
                              mkb != nil ? msk_b : 0u},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[2] = {{p0b, pts0_off, pts_b}, {p1b, pts1_off, pts_b}};
        if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

        BmVisionScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_ransac_impl(ctx, cb, sc, desc, is_fundamental, p0b,
                                pts0_off, p1b, pts1_off, mb, mod_out_off, mkb,
                                inlier_mask_out_off, sb, summary_off, 0u,
                                desc->n_hyp, 1);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_vision_ransac_homography_f32_encode(
    bm_gpu_vision *ctx, void *cb, const bm_vision_ransac_desc *desc,
    void *pts0_buf, size_t pts0_off, void *pts1_buf, size_t pts1_off,
    void *h_out_buf, size_t h_out_off, void *inlier_mask_out_buf,
    size_t inlier_mask_out_off, void *summary_buf, size_t summary_off,
    const bm_vision_params *params)
{
    return ransac_encode_common(ctx, cb, desc, 0, pts0_buf, pts0_off, pts1_buf,
                                pts1_off, h_out_buf, h_out_off,
                                inlier_mask_out_buf, inlier_mask_out_off,
                                summary_buf, summary_off, params);
}

bm_status bm_gpu_vision_ransac_fundamental_f32_encode(
    bm_gpu_vision *ctx, void *cb, const bm_vision_ransac_desc *desc,
    void *pts0_buf, size_t pts0_off, void *pts1_buf, size_t pts1_off,
    void *f_out_buf, size_t f_out_off, void *inlier_mask_out_buf,
    size_t inlier_mask_out_off, void *summary_buf, size_t summary_off,
    const bm_vision_params *params)
{
    return ransac_encode_common(ctx, cb, desc, 1, pts0_buf, pts0_off, pts1_buf,
                                pts1_off, f_out_buf, f_out_off,
                                inlier_mask_out_buf, inlier_mask_out_off,
                                summary_buf, summary_off, params);
}

// ---------------------------------------------------------------------------
// Synchronous Mode Resolution & Public Synchronous APIs
// ---------------------------------------------------------------------------

static bm_vision_mode resolve_sync_mode(bm_vision_mode cfg, int any_priv,
                                        uint64_t work_score,
                                        uint64_t gpu_thresh,
                                        uint64_t hetero_thresh)
{
    if (cfg == BM_VISION_CPU) return BM_VISION_CPU;
    if (cfg == BM_VISION_GPU) return BM_VISION_GPU;
    if (cfg == BM_VISION_HETERO) return BM_VISION_HETERO;
    // BM_VISION_AUTO: never route private buffers to CPU or HETERO!
    if (any_priv) return BM_VISION_GPU;
    if (hetero_thresh != UINT64_MAX && work_score >= hetero_thresh) {
        return BM_VISION_HETERO;
    }
    if (work_score >= gpu_thresh) return BM_VISION_GPU;
    return BM_VISION_CPU;
}

bm_status bm_gpu_vision_lk_track_f32(
    bm_gpu_vision *ctx, const bm_vision_lk_desc *desc, void *img0_buf,
    void *img1_buf, void *pts0_buf, void *pts1_init_buf, void *pts1_out_buf,
    void *status_out_buf, void *err_out_buf, const bm_vision_params *params,
    bm_vision_lk_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_vision_lk_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> i0b = (__bridge id<MTLBuffer>)img0_buf;
        id<MTLBuffer> i1b = (__bridge id<MTLBuffer>)img1_buf;
        id<MTLBuffer> p0b = (__bridge id<MTLBuffer>)pts0_buf;
        id<MTLBuffer> pib = (__bridge id<MTLBuffer>)pts1_init_buf;
        id<MTLBuffer> p1b = (__bridge id<MTLBuffer>)pts1_out_buf;
        id<MTLBuffer> stb = (__bridge id<MTLBuffer>)status_out_buf;
        id<MTLBuffer> erb = (__bridge id<MTLBuffer>)err_out_buf;

        const size_t img_b = (size_t)desc->height * desc->width * sizeof(float);
        const size_t pts_b = (size_t)desc->n_pts * 2u * sizeof(float);
        const size_t st_b = (size_t)desc->n_pts * sizeof(uint32_t);
        const size_t er_b = (size_t)desc->n_pts * sizeof(float);
        if (!check_range4(i0b, 0u, img_b) || !check_range4(i1b, 0u, img_b) ||
            !check_range4(p0b, 0u, pts_b) ||
            (pib != nil && !check_range4(pib, 0u, pts_b)) ||
            !check_range4(p1b, 0u, pts_b) || !check_range4(stb, 0u, st_b) ||
            (erb != nil && !check_range4(erb, 0u, er_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {{p1b, 0u, pts_b},
                             {stb, 0u, st_b},
                             {erb, 0u, erb != nil ? er_b : 0u}};
        mtl_range ins[4] = {{i0b, 0u, img_b},
                            {i1b, 0u, img_b},
                            {p0b, 0u, pts_b},
                            {pib, 0u, pib != nil ? pts_b : 0u}};
        if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(i0b) || is_private_buf(i1b) ||
                             is_private_buf(p0b) || is_private_buf(pib) ||
                             is_private_buf(p1b) || is_private_buf(stb) ||
                             is_private_buf(erb);
        if ((ctx->mode == BM_VISION_CPU || ctx->mode == BM_VISION_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint32_t win = 2u * desc->win_radius + 1u;
        const uint64_t work = (uint64_t)desc->n_pts * win * win *
                              desc->pyr_levels * desc->max_iters;
        const bm_vision_mode eff = resolve_sync_mode(
            ctx->mode, any_priv, work, 2000000ull, 16000000ull);
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_VISION_CPU) {
            return bm_cpu_vision_lk_track_f32(
                desc, (const float *)i0b.contents, (const float *)i1b.contents,
                (const float *)p0b.contents,
                pib != nil ? (const float *)pib.contents : NULL,
                (float *)p1b.contents, (uint32_t *)stb.contents,
                erb != nil ? (float *)erb.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmVisionScratch *sc = ctx->sync_scratch;

        if (eff == BM_VISION_HETERO) {
            const uint64_t step_p = cacheline_step_u64(2u * sizeof(float));
            const uint64_t step_s = cacheline_step_u64(sizeof(uint32_t));
            const uint64_t step = (step_s > step_p) ? step_s : step_p;
            const uint64_t key = mix_key(
                (uint64_t)desc->width | ((uint64_t)desc->height << 32),
                (uint64_t)desc->n_pts | ((uint64_t)desc->pyr_levels << 32),
                (uint64_t)desc->win_radius | ((uint64_t)desc->max_iters << 16) |
                    ((uint64_t)desc->flags << 32),
                (uint64_t)f32_bits(desc->eps) |
                    ((uint64_t)f32_bits(desc->min_eig_thresh) << 32));
            const double frac = hetero_choose_frac(ctx, VIS_OP_LK, key,
                                                   (double)work, 0.72);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, VIS_OP_LK, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_vision_lk_track_f32(
                    desc, (const float *)i0b.contents,
                    (const float *)i1b.contents, (const float *)p0b.contents,
                    pib != nil ? (const float *)pib.contents : NULL,
                    (float *)p1b.contents, (uint32_t *)stb.contents,
                    erb != nil ? (float *)erb.contents : NULL, params, info);
            }
            const uint32_t g_pts =
                choose_hetero_gpu_items(desc->n_pts, frac, step, 1u);
            if (g_pts > 0u && g_pts < desc->n_pts) {
                const int cal_wait = want_hetero_cal_wait(ctx, VIS_OP_LK, key);
                const uint64_t sig_mode =
                    (cal_wait || info != NULL) ? 0ull : 1ull;
                double d1_ns = 0.0;
                const int has_pyr = (desc->pyr_levels > 1u);
                if (has_pyr) {
                    id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                    if (cb1 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    st = encode_lk_pyr_only_impl(ctx, cb1, sc, desc, i0b, 0u,
                                                 i1b, 0u, 1);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                    bm_status g1 = commit_and_wait_locked(
                        ctx, cb1, sig_mode == 0ull,
                        (sig_mode == 0ull) ? &d1_ns : NULL);
                    if (g1 != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return g1;
                    }
                    const gpu_vision_state *vst1 =
                        (const gpu_vision_state *)sc->_sh[VIS_SC_SH_STATE]
                            .contents;
                    bm_status e1 = state_err_to_status(vst1->err_flags);
                    if (e1 != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return e1;
                    }
                }

                // Assemble CPU pyramid pointers over unified-memory shared buffers
                const float *pyr0[BM_VISION_MAX_PYR_LEVELS];
                const float *pyr1[BM_VISION_MAX_PYR_LEVELS];
                pyr0[0] = (const float *)i0b.contents;
                pyr1[0] = (const float *)i1b.contents;
                if (has_pyr) {
                    uint32_t ws[6], hs[6];
                    pyr_dims_u32(desc->width, desc->height, desc->pyr_levels,
                                 ws, hs);
                    const float *p0_base =
                        (const float *)sc->_sh[VIS_SC_SH_PYR0].contents;
                    const float *p1_base =
                        (const float *)sc->_sh[VIS_SC_SH_PYR1].contents;
                    size_t off = 0u;
                    for (uint32_t l = 1u; l < desc->pyr_levels; l++) {
                        pyr0[l] = p0_base + off;
                        pyr1[l] = p1_base + off;
                        off += (size_t)ws[l] * hs[l];
                    }
                }

                id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                if (cb2 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_lk_impl(ctx, cb2, sc, desc, i0b, 0u, i1b, 0u, p0b,
                                    0u, pib, 0u, p1b, 0u, stb, 0u, erb, 0u, nil,
                                    0u, 0u, g_pts, has_pyr, info != NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t sig = (sig_mode == 0ull) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb2 encodeSignalEvent:ctx->event value:sig];
                [cb2 commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                uint32_t c_tracked = 0u;
                double c_err_sum = 0.0;
                bm_status cst = bm_cpu_vision_lk_track_pyr_range_f32(
                    desc, pyr0, pyr1, (const float *)p0b.contents,
                    pib != nil ? (const float *)pib.contents : NULL, g_pts,
                    desc->n_pts, (float *)p1b.contents,
                    (uint32_t *)stb.contents,
                    erb != nil ? (float *)erb.contents : NULL, &c_tracked,
                    &c_err_sum, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double d2_ns = 0.0;
                if (sig == 0ull) {
                    [cb2 waitUntilCompleted];
                    if (cb2.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb2.GPUStartTime,
                                       ge = cb2.GPUEndTime;
                        d2_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb2.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                uint32_t g_tracked = 0u;
                double g_err_sum = 0.0;
                if (gst == BM_OK) {
                    const gpu_vision_state *vst =
                        (const gpu_vision_state *)sc->_sh[VIS_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(vst->err_flags);
                    g_tracked = vst->u32_count;
                    g_err_sum = (double)vst->s0_hi + (double)vst->s0_lo;
                }
                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst == BM_OK) {
                    const double tot_err = g_err_sum + c_err_sum;
                    if (!isfinite(tot_err)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_NONFINITE;
                    }
                    const double per_pt =
                        (double)win * win * desc->pyr_levels * desc->max_iters;
                    const uint64_t gns_u = (uint64_t)d2_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb2, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, VIS_OP_LK, key, (double)g_pts * per_pt,
                                  (double)(desc->n_pts - g_pts) * per_pt, gns_u,
                                  cns_u, lns, sig == 0ull);
                    if (info != NULL) {
                        uint32_t tot_tr = g_tracked + c_tracked;
                        info->n_tracked = tot_tr;
                        info->mean_err =
                            tot_tr > 0u ? (tot_err / (double)tot_tr) : 0.0;
                        info->gpu_ns = d1_ns + d2_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        // Pure GPU path (handles BM_VISION_GPU, BM_VISION_AUTO, & private buffers)
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_lk_impl(ctx, cb, sc, desc, i0b, 0u, i1b, 0u, p0b, 0u, pib,
                            0u, p1b, 0u, stb, 0u, erb, 0u, nil, 0u, 0u,
                            desc->n_pts, 0, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_vision_state *vst =
                (const gpu_vision_state *)sc->_sh[VIS_SC_SH_STATE].contents;
            est = state_err_to_status(vst->err_flags);
            if (est == BM_OK && info != NULL) {
                const uint32_t tr = vst->u32_count;
                const double es = (double)vst->s0_hi + (double)vst->s0_lo;
                info->n_tracked = tr;
                info->mean_err = tr > 0u ? (es / (double)tr) : 0.0;
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_vision_flow_tvl1_f32(
    bm_gpu_vision *ctx, const bm_vision_flow_tvl1_desc *desc, void *img0_buf,
    void *img1_buf, void *flow_u_out_buf, void *flow_v_out_buf,
    const bm_vision_params *params, bm_vision_flow_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_vision_flow_tvl1_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> i0b = (__bridge id<MTLBuffer>)img0_buf;
        id<MTLBuffer> i1b = (__bridge id<MTLBuffer>)img1_buf;
        id<MTLBuffer> fub = (__bridge id<MTLBuffer>)flow_u_out_buf;
        id<MTLBuffer> fvb = (__bridge id<MTLBuffer>)flow_v_out_buf;

        const size_t hw = (size_t)desc->height * desc->width;
        const size_t tot = (size_t)desc->batch * hw;
        const size_t tot_b = tot * sizeof(float);
        if (!check_range4(i0b, 0u, tot_b) || !check_range4(i1b, 0u, tot_b) ||
            !check_range4(fub, 0u, tot_b) || !check_range4(fvb, 0u, tot_b)) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{fub, 0u, tot_b}, {fvb, 0u, tot_b}};
        mtl_range ins[2] = {{i0b, 0u, tot_b}, {i1b, 0u, tot_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(i0b) || is_private_buf(i1b) ||
                             is_private_buf(fub) || is_private_buf(fvb);
        if ((ctx->mode == BM_VISION_CPU || ctx->mode == BM_VISION_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t per_frame =
            (uint64_t)hw * desc->n_warps * desc->n_iters;
        const uint64_t work = (uint64_t)desc->batch * per_frame;
        const bm_vision_mode eff = resolve_sync_mode(
            ctx->mode, any_priv, work, 500000ull,
            desc->batch >= 2u ? 8000000ull : UINT64_MAX);
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_VISION_CPU) {
            return bm_cpu_vision_flow_tvl1_f32(
                desc, (const float *)i0b.contents, (const float *)i1b.contents,
                (float *)fub.contents, (float *)fvb.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmVisionScratch *sc = ctx->sync_scratch;

        if (eff == BM_VISION_HETERO) {
            const uint64_t frame_bytes = (uint64_t)hw * sizeof(float);
            const uint64_t step = cacheline_step_u64(frame_bytes);
            const uint64_t key = mix_key(
                (uint64_t)desc->batch | ((uint64_t)desc->n_scales << 32),
                (uint64_t)desc->width | ((uint64_t)desc->height << 32),
                (uint64_t)desc->n_warps | ((uint64_t)desc->n_iters << 16) |
                    ((uint64_t)desc->flags << 32),
                (uint64_t)f32_bits(desc->tau) ^
                    ((uint64_t)f32_bits(desc->lambda) << 16) ^
                    ((uint64_t)f32_bits(desc->theta) << 32));
            const double frac = hetero_choose_frac(ctx, VIS_OP_FLOW, key,
                                                   (double)work, 0.80);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, VIS_OP_FLOW, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_vision_flow_tvl1_f32(
                    desc, (const float *)i0b.contents,
                    (const float *)i1b.contents, (float *)fub.contents,
                    (float *)fvb.contents, params, info);
            }
            const uint32_t g_b =
                choose_hetero_gpu_items(desc->batch, frac, step, 1u);
            if (g_b > 0u && g_b < desc->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_tvl1_impl(ctx, cb, sc, desc, i0b, 0u, i1b, 0u, fub,
                                      0u, fvb, 0u, nil, 0u, 0u, g_b,
                                      info != NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, VIS_OP_FLOW, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                double c_mag_sum = 0.0, c_max_mag = 0.0;
                bm_status cst = bm_cpu_vision_flow_tvl1_batch_range_f32(
                    desc, (const float *)i0b.contents,
                    (const float *)i1b.contents, g_b, desc->batch,
                    (float *)fub.contents, (float *)fvb.contents, &c_mag_sum,
                    &c_max_mag, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                double g_mag_sum = 0.0, g_max_mag = 0.0;
                if (gst == BM_OK) {
                    const gpu_vision_state *vst =
                        (const gpu_vision_state *)sc->_sh[VIS_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(vst->err_flags);
                    g_mag_sum = (double)vst->s0_hi + (double)vst->s0_lo;
                    g_max_mag = (double)vst->s1_hi;
                }
                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst == BM_OK) {
                    const double tot_mag = g_mag_sum + c_mag_sum;
                    const double tot_max =
                        (g_max_mag > c_max_mag) ? g_max_mag : c_max_mag;
                    if (!isfinite(tot_mag) || !isfinite(tot_max)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_NONFINITE;
                    }
                    const uint64_t gns_u = (uint64_t)gpu_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, VIS_OP_FLOW, key,
                                  (double)g_b * (double)per_frame,
                                  (double)(desc->batch - g_b) *
                                      (double)per_frame,
                                  gns_u, cns_u, lns, sig == 0ull);
                    if (info != NULL) {
                        info->mean_mag = tot_mag / (double)tot;
                        info->max_mag = tot_max;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_tvl1_impl(ctx, cb, sc, desc, i0b, 0u, i1b, 0u, fub, 0u, fvb,
                              0u, nil, 0u, 0u, desc->batch, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_vision_state *vst =
                (const gpu_vision_state *)sc->_sh[VIS_SC_SH_STATE].contents;
            est = state_err_to_status(vst->err_flags);
            if (est == BM_OK && info != NULL) {
                info->mean_mag =
                    ((double)vst->s0_hi + (double)vst->s0_lo) / (double)tot;
                info->max_mag = (double)vst->s1_hi;
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_vision_stereo_sgm_f32(
    bm_gpu_vision *ctx, const bm_vision_stereo_sgm_desc *desc,
    void *img_left_buf, void *img_right_buf, void *disp_out_buf,
    const bm_vision_params *params, bm_vision_sgm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_vision_stereo_sgm_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> ilb = (__bridge id<MTLBuffer>)img_left_buf;
        id<MTLBuffer> irb = (__bridge id<MTLBuffer>)img_right_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)disp_out_buf;

        const size_t hw = (size_t)desc->height * desc->width;
        const size_t tot_b = (size_t)desc->batch * hw * sizeof(float);
        if (!check_range4(ilb, 0u, tot_b) || !check_range4(irb, 0u, tot_b) ||
            !check_range4(db, 0u, tot_b)) {
            return BM_ERR_ARG;
        }
        mtl_range outs[1] = {{db, 0u, tot_b}};
        mtl_range ins[2] = {{ilb, 0u, tot_b}, {irb, 0u, tot_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(ilb) || is_private_buf(irb) || is_private_buf(db);
        if ((ctx->mode == BM_VISION_CPU || ctx->mode == BM_VISION_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t per_frame =
            (uint64_t)hw * desc->num_disparities * desc->num_paths;
        const uint64_t work = (uint64_t)desc->batch * per_frame;
        const bm_vision_mode eff = resolve_sync_mode(
            ctx->mode, any_priv, work, 2000000ull,
            desc->batch >= 2u ? 16000000ull : UINT64_MAX);
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_VISION_CPU) {
            return bm_cpu_vision_stereo_sgm_f32(
                desc, (const float *)ilb.contents, (const float *)irb.contents,
                (float *)db.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmVisionScratch *sc = ctx->sync_scratch;

        if (eff == BM_VISION_HETERO) {
            const uint64_t frame_bytes = (uint64_t)hw * sizeof(float);
            const uint64_t step = cacheline_step_u64(frame_bytes);
            const uint64_t key = mix_key(
                (uint64_t)desc->batch | ((uint64_t)desc->num_disparities << 32),
                (uint64_t)desc->width | ((uint64_t)desc->height << 32),
                (uint64_t)desc->census | ((uint64_t)desc->num_paths << 8) |
                    ((uint64_t)desc->flags << 16) | ((uint64_t)desc->p1 << 32),
                (uint64_t)desc->p2 | ((uint64_t)desc->lr_max_diff << 16) |
                    ((uint64_t)f32_bits(desc->uniqueness_ratio) << 32));
            const double frac = hetero_choose_frac(ctx, VIS_OP_SGM, key,
                                                   (double)work, 0.78);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, VIS_OP_SGM, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_vision_stereo_sgm_f32(
                    desc, (const float *)ilb.contents,
                    (const float *)irb.contents, (float *)db.contents, params,
                    info);
            }
            const uint32_t g_b =
                choose_hetero_gpu_items(desc->batch, frac, step, 1u);
            if (g_b > 0u && g_b < desc->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_sgm_impl(ctx, cb, sc, desc, ilb, 0u, irb, 0u, db,
                                     0u, nil, 0u, 0u, g_b, info != NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait = want_hetero_cal_wait(ctx, VIS_OP_SGM, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                uint32_t c_val = 0u;
                double c_dsum = 0.0;
                bm_status cst = bm_cpu_vision_stereo_sgm_batch_range_f32(
                    desc, (const float *)ilb.contents,
                    (const float *)irb.contents, g_b, desc->batch,
                    (float *)db.contents, &c_val, &c_dsum, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();
                bm_status est = BM_OK;
                uint32_t g_val = 0u;
                double g_dsum = 0.0;
                if (gst == BM_OK) {
                    const gpu_vision_state *vst =
                        (const gpu_vision_state *)sc->_sh[VIS_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(vst->err_flags);
                    g_val = vst->u32_count;
                    g_dsum = (double)vst->s0_hi + (double)vst->s0_lo;
                }
                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst == BM_OK) {
                    const double tot_dsum = g_dsum + c_dsum;
                    if (!isfinite(tot_dsum)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_NONFINITE;
                    }
                    const uint64_t gns_u = (uint64_t)gpu_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, VIS_OP_SGM, key,
                                  (double)g_b * (double)per_frame,
                                  (double)(desc->batch - g_b) *
                                      (double)per_frame,
                                  gns_u, cns_u, lns, sig == 0ull);
                    if (info != NULL) {
                        uint32_t tot_v = g_val + c_val;
                        info->n_valid = tot_v;
                        info->mean_disp =
                            tot_v > 0u ? (tot_dsum / (double)tot_v) : 0.0;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_sgm_impl(ctx, cb, sc, desc, ilb, 0u, irb, 0u, db, 0u, nil,
                             0u, 0u, desc->batch, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_vision_state *vst =
                (const gpu_vision_state *)sc->_sh[VIS_SC_SH_STATE].contents;
            est = state_err_to_status(vst->err_flags);
            if (est == BM_OK && info != NULL) {
                uint32_t nv = vst->u32_count;
                double ds = (double)vst->s0_hi + (double)vst->s0_lo;
                info->n_valid = nv;
                info->mean_disp = nv > 0u ? (ds / (double)nv) : 0.0;
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

static bm_status ransac_sync_common(
    bm_gpu_vision *ctx, const bm_vision_ransac_desc *desc, int is_fundamental,
    void *pts0_buf, void *pts1_buf, void *mod_out_buf,
    void *inlier_mask_out_buf, const bm_vision_params *params,
    bm_vision_ransac_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = is_fundamental
                       ? bm_vision_ransac_fundamental_desc_check(desc)
                       : bm_vision_ransac_homography_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_vision_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> p0b = (__bridge id<MTLBuffer>)pts0_buf;
        id<MTLBuffer> p1b = (__bridge id<MTLBuffer>)pts1_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mod_out_buf;
        id<MTLBuffer> mkb = (__bridge id<MTLBuffer>)inlier_mask_out_buf;

        const size_t pts_b = (size_t)desc->n_corr * 2u * sizeof(float);
        const size_t mod_b = 9u * sizeof(float);
        const size_t msk_b = (size_t)desc->n_corr * sizeof(uint32_t);
        if (!check_range4(p0b, 0u, pts_b) || !check_range4(p1b, 0u, pts_b) ||
            !check_range4(mb, 0u, mod_b) ||
            (mkb != nil && !check_range4(mkb, 0u, msk_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{mb, 0u, mod_b},
                             {mkb, 0u, mkb != nil ? msk_b : 0u}};
        mtl_range ins[2] = {{p0b, 0u, pts_b}, {p1b, 0u, pts_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(p0b) || is_private_buf(p1b) ||
                             is_private_buf(mb) || is_private_buf(mkb);
        if ((ctx->mode == BM_VISION_CPU || ctx->mode == BM_VISION_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->n_corr * desc->n_hyp;
        const bm_vision_mode eff = resolve_sync_mode(
            ctx->mode, any_priv, work, 1000000ull, 8000000ull);
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_VISION_CPU) {
            return is_fundamental
                       ? bm_cpu_vision_ransac_fundamental_f32(
                             desc, (const float *)p0b.contents,
                             (const float *)p1b.contents, (float *)mb.contents,
                             mkb != nil ? (uint32_t *)mkb.contents : NULL,
                             params, info)
                       : bm_cpu_vision_ransac_homography_f32(
                             desc, (const float *)p0b.contents,
                             (const float *)p1b.contents, (float *)mb.contents,
                             mkb != nil ? (uint32_t *)mkb.contents : NULL,
                             params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmVisionScratch *sc = ctx->sync_scratch;

        if (eff == BM_VISION_HETERO) {
            const int op = is_fundamental ? VIS_OP_RANSAC_F : VIS_OP_RANSAC_H;
            const uint64_t step = cacheline_step_u64(sizeof(uint32_t));
            const uint64_t key = mix_key(
                desc->n_corr, desc->n_hyp,
                ((uint64_t)is_fundamental) | ((uint64_t)desc->flags << 8) |
                    ((uint64_t)desc->lm_max_iters << 16),
                (uint64_t)f32_bits(desc->inlier_thresh) |
                    ((uint64_t)f32_bits(desc->lm_lambda) << 32));
            const double frac =
                hetero_choose_frac(ctx, op, key, (double)work, 0.78);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, op, key);
                pthread_mutex_unlock(&ctx->lock);
                return is_fundamental
                           ? bm_cpu_vision_ransac_fundamental_f32(
                                 desc, (const float *)p0b.contents,
                                 (const float *)p1b.contents,
                                 (float *)mb.contents,
                                 mkb != nil ? (uint32_t *)mkb.contents : NULL,
                                 params, info)
                           : bm_cpu_vision_ransac_homography_f32(
                                 desc, (const float *)p0b.contents,
                                 (const float *)p1b.contents,
                                 (float *)mb.contents,
                                 mkb != nil ? (uint32_t *)mkb.contents : NULL,
                                 params, info);
            }
            const uint32_t g_hyp =
                choose_hetero_gpu_items(desc->n_hyp, frac, step, 1u);
            if (g_hyp > 0u && g_hyp < desc->n_hyp) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_ransac_impl(ctx, cb, sc, desc, is_fundamental, p0b,
                                        0u, p1b, 0u, mb, 0u, mkb, 0u, nil, 0u,
                                        0u, g_hyp, 0);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait = want_hetero_cal_wait(ctx, op, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                int c_valid = 0;
                uint32_t c_inl = 0u, c_hyp = 0u;
                float c_cost = FLT_MAX;
                float c_mod[9] = {0};
                bm_status cst = bm_cpu_vision_ransac_hyp_range_f32(
                    desc, (const float *)p0b.contents,
                    (const float *)p1b.contents, is_fundamental, g_hyp,
                    desc->n_hyp, &c_valid, &c_inl, &c_cost, &c_hyp, c_mod,
                    threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();

                bm_status est = BM_OK;
                int g_valid = 0;
                uint32_t g_inl = 0u, g_hyp_best = 0u;
                float g_cost = FLT_MAX;
                float g_mod[9] = {0};
                if (gst == BM_OK) {
                    const gpu_ransac_state *rst =
                        (const gpu_ransac_state *)sc->_sh[VIS_SC_SH_STATE]
                            .contents;
                    if ((rst->err_flags & 1u) != 0u) est = BM_ERR_NONFINITE;
                    g_valid = rst->valid != 0u ? 1 : 0;
                    g_inl = rst->best_inl;
                    g_cost = rst->best_cost;
                    g_hyp_best = rst->best_hyp;
                    memcpy(g_mod, rst->cur_model, 9u * sizeof(float));
                }

                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return fst;
                }
                if (!g_valid && !c_valid) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_RANGE;
                }

                // Deterministic tie-broken winner selection across GPU + CPU
                int pick_gpu = 0;
                if (g_valid && !c_valid) {
                    pick_gpu = 1;
                } else if (g_valid && c_valid) {
                    if (g_cost != c_cost) pick_gpu = (g_cost < c_cost);
                    else if (g_inl != c_inl) pick_gpu = (g_inl > c_inl);
                    else pick_gpu = (g_hyp_best < c_hyp);
                }
                const float *win_mod = pick_gpu ? g_mod : c_mod;
                const uint32_t win_hyp = pick_gpu ? g_hyp_best : c_hyp;
                const float win_cost = pick_gpu ? g_cost : c_cost;
                if (!isfinite(win_cost)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_NONFINITE;
                }
                for (int i = 0; i < 9; i++) {
                    if (!isfinite(win_mod[i])) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_NONFINITE;
                    }
                }

                uint32_t final_inl = 0u, lm_iters = 0u;
                double refined_cost = 0.0;
                bm_status lst =
                    is_fundamental
                        ? bm_cpu_vision_ransac_fundamental_lm_f32(
                              desc, (const float *)p0b.contents,
                              (const float *)p1b.contents, win_mod,
                              (float *)mb.contents,
                              mkb != nil ? (uint32_t *)mkb.contents : NULL,
                              &final_inl, &lm_iters, &refined_cost)
                        : bm_cpu_vision_ransac_homography_lm_f32(
                              desc, (const float *)p0b.contents,
                              (const float *)p1b.contents, win_mod,
                              (float *)mb.contents,
                              mkb != nil ? (uint32_t *)mkb.contents : NULL,
                              &final_inl, &lm_iters, &refined_cost);
                if (lst == BM_OK) {
                    const float *mout = (const float *)mb.contents;
                    for (int i = 0; i < 9; i++) {
                        if (!isfinite(mout[i])) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_NONFINITE;
                        }
                    }
                    if (!isfinite(refined_cost)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_NONFINITE;
                    }
                    const uint64_t gns_u = (uint64_t)gpu_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, op, key, (double)g_hyp * desc->n_corr,
                                  (double)(desc->n_hyp - g_hyp) * desc->n_corr,
                                  gns_u, cns_u, lns, sig == 0ull);
                    if (info != NULL) {
                        info->n_inliers = final_inl;
                        info->best_hyp = win_hyp;
                        info->lm_iters_done = lm_iters;
                        info->best_cost = (double)win_cost;
                        info->refined_cost = refined_cost;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return lst;
            }
        }

        // Pure single-CB GPU path (BM_VISION_GPU, BM_VISION_AUTO, & private bufs)
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ransac_impl(ctx, cb, sc, desc, is_fundamental, p0b, 0u, p1b,
                                0u, mb, 0u, mkb, 0u, nil, 0u, 0u, desc->n_hyp,
                                1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_ransac_state *rst =
                (const gpu_ransac_state *)sc->_sh[VIS_SC_SH_STATE].contents;
            est = state_err_to_status(rst->err_flags);
            if (est == BM_OK && info != NULL) {
                info->n_inliers = rst->final_inl;
                info->best_hyp = rst->best_hyp;
                info->lm_iters_done = rst->lm_iters_done;
                info->best_cost = (double)rst->best_cost;
                info->refined_cost =
                    (double)rst->final_cost_hi + (double)rst->final_cost_lo;
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_vision_ransac_homography_f32(
    bm_gpu_vision *ctx, const bm_vision_ransac_desc *desc, void *pts0_buf,
    void *pts1_buf, void *h_out_buf, void *inlier_mask_out_buf,
    const bm_vision_params *params, bm_vision_ransac_info *info)
{
    return ransac_sync_common(ctx, desc, 0, pts0_buf, pts1_buf, h_out_buf,
                              inlier_mask_out_buf, params, info);
}

bm_status bm_gpu_vision_ransac_fundamental_f32(
    bm_gpu_vision *ctx, const bm_vision_ransac_desc *desc, void *pts0_buf,
    void *pts1_buf, void *f_out_buf, void *inlier_mask_out_buf,
    const bm_vision_params *params, bm_vision_ransac_info *info)
{
    return ransac_sync_common(ctx, desc, 1, pts0_buf, pts1_buf, f_out_buf,
                              inlier_mask_out_buf, params, info);
}
