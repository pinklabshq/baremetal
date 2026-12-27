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
#include <baremetal/wavelet.h>

// Hidden CPU range-sliced helpers from src/cpu_wavelet.c for unified-memory HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_1d_range_f32(const bm_wavelet_1d_desc *desc, uint32_t b_start,
                            uint32_t b_end, const float *in, float *out,
                            int inverse, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_2d_range_f32(const bm_wavelet_2d_desc *desc, uint32_t b_start,
                            uint32_t b_end, const float *in, float *out,
                            int inverse, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_3d_xy_range_f32(const bm_wavelet_3d_desc *desc,
                               uint32_t z_start, uint32_t z_end,
                               uint32_t cur_h, uint32_t cur_w,
                               size_t in_row_stride, size_t in_plane_stride,
                               size_t out_row_stride, size_t out_plane_stride,
                               const float *in, float *out, int inverse,
                               uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_3d_z_range_f32(const bm_wavelet_3d_desc *desc, uint32_t y_start,
                              uint32_t y_end, uint32_t cur_d, uint32_t cur_w,
                              size_t in_row_stride, size_t in_plane_stride,
                              size_t out_row_stride, size_t out_plane_stride,
                              const float *in, float *out, int inverse,
                              uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_3d_batch_range_f32(const bm_wavelet_3d_desc *desc,
                                  uint32_t b_start, uint32_t b_end,
                                  const float *in, float *out, int inverse,
                                  uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_denoise_2d_range_f32(const bm_wavelet_denoise_2d_desc *desc,
                                    uint32_t b_start, uint32_t b_end,
                                    const float *in, float *out,
                                    uint32_t threads, double *sigma_sum_out,
                                    double *thresh_sum_out,
                                    double *zfrac_sum_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_wavelet_cs_mri_range_f32(const bm_wavelet_cs_mri_desc *desc,
                                uint32_t b_start, uint32_t b_end,
                                const float *kspace_in, const float *mask,
                                const float *x_init, float *x_out,
                                uint32_t threads, int want_obj,
                                double *obj_init_out, double *obj_final_out);

#define WAV_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define WAV_HETERO_CAL_CALLS 6u
#define WAV_HETERO_RATE_WEIGHT 0.25
#define WAV_HETERO_SNAP_RATIO 1.35
#define WAV_HETERO_OH_CAP_NS 250000ull
#define WAV_HETERO_MIN_FRAC 0.15
#define WAV_HETERO_MAX_FRAC 0.96
#define WAV_HETERO_HYSTERESIS 0.015
#define WAV_RED_TG 256u
#define WAV_MAX_RED_GROUPS 1024u
#define WAV_CS_MRI_DEFAULT_TV_ITERS 4u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_wavelet_mode m)
{
    return m >= BM_WAVELET_AUTO && m <= BM_WAVELET_HETERO;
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

static inline int mtl_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                      id<MTLBuffer> b, size_t b_off,
                                      size_t len)
{
    if (a == b && a_off == b_off) {
        return 0;
    }
    mtl_range ra = {a, a_off, len};
    mtl_range rb = {b, b_off, len};
    return mtl_ranges_overlap(ra, rb);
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
    uint32_t g = (n + WAV_RED_TG * 4u - 1u) / (WAV_RED_TG * 4u);
    if (g < 1u) g = 1u;
    if (g > WAV_MAX_RED_GROUPS) g = WAV_MAX_RED_GROUPS;
    return g;
}

static inline int can_use_tile_1d(uint32_t n, bm_wavelet_family fam,
                                  bm_wavelet_boundary bnd)
{
    if (fam == BM_WAVELET_HAAR) {
        return n >= 2u;
    }
    if (n < 12u) {
        return 0;
    }
    if (bnd == BM_WAVELET_SYMMETRIC) {
        return fam == BM_WAVELET_CDF53 || fam == BM_WAVELET_CDF97;
    }
    // PERIODIC requires even length so wrap preserves polyphase parity.
    return (n & 1u) == 0u;
}

static inline int can_use_tile_2d(uint32_t h, uint32_t w,
                                  bm_wavelet_family fam,
                                  bm_wavelet_boundary bnd)
{
    return can_use_tile_1d(h, fam, bnd) && can_use_tile_1d(w, fam, bnd);
}

// ---------------------------------------------------------------------------
// Host <-> MSL Exact Parameter & State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_1d_p {
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n;
    uint32_t cur_n;
    uint32_t levels;
    uint32_t fam;
    uint32_t bnd;
    uint32_t in_stride;
    uint32_t out_stride;
    uint32_t flags; // bit0=first_level_in_from_src
    float coeff;
    float scale_l;
    float scale_h;
    uint32_t pad0;
} gpu_1d_p;

typedef struct gpu_2d_p {
    uint32_t z_start;
    uint32_t z_end;
    uint32_t cur_h;
    uint32_t cur_w;
    uint32_t in_row_s;
    uint32_t in_plane_s;
    uint32_t out_row_s;
    uint32_t out_plane_s;
    uint32_t fam;
    uint32_t bnd;
    uint32_t thresh_mode;
    uint32_t flags; // bit0=apply_shrink, bit1=want_zcount, bit2=fuse_nesterov,
                    // bit3=real_proj, bit4=thresh_ll_buf
    uint32_t sb_idx_base; // index into thresh_buf for (LH, HL, HH)
    float t_ll;
    float t_lh;
    float t_hl;
    float t_hh;
    float beta;
    uint32_t pad0;
    uint32_t pad1;
} gpu_2d_p;

typedef struct gpu_3d_z_p {
    uint32_t y_start;
    uint32_t y_end;
    uint32_t cur_d;
    uint32_t cur_w;
    uint32_t in_row_s;
    uint32_t in_plane_s;
    uint32_t out_row_s;
    uint32_t out_plane_s;
    uint32_t fam;
    uint32_t bnd;
    uint32_t b_idx;
    uint32_t vol_in_s;
    uint32_t vol_out_s;
    uint32_t pad0;
} gpu_3d_z_p;

typedef struct gpu_denoise_p {
    uint32_t b_idx;
    uint32_t height;
    uint32_t width;
    uint32_t levels;
    uint32_t rule;
    uint32_t thresh_mode;
    uint32_t r0;
    uint32_t r1;
    uint32_t c0;
    uint32_t c1;
    uint32_t sb_idx;
    uint32_t n_groups;
    float fixed_thr;
    float sigma_override;
    uint32_t total_detail;
    uint32_t pad0;
} gpu_denoise_p;

typedef struct gpu_denoise_state {
    uint32_t err_flags;  // bit0=nonfinite, bit1=range
    uint32_t pref_lo;
    uint32_t pref_hi;
    uint32_t pad0;
    uint64_t rem_lo;
    uint64_t rem_hi;
    float sigma;
    float mean_thr;
    uint32_t zero_count;
    uint32_t total_detail;
    float thr_table[BM_WAVELET_MAX_LEVELS * 3u]; // 60 floats
    float acc_sigma;
    float acc_thr;
    float acc_zfrac;
    uint32_t pad1;
} gpu_denoise_state;

typedef struct gpu_csmri_p {
    uint32_t batch;
    uint32_t h;
    uint32_t w;
    uint32_t log2_h;
    uint32_t log2_w;
    uint32_t levels;
    uint32_t max_iters;
    uint32_t ll_h;
    uint32_t ll_w;
    uint32_t flags; // bit0=thresh_ll, bit1=real_proj, bit2=has_x_init
    uint32_t n_groups;
    uint32_t pad0;
    float inv_sqrt_hw;
    float step;
    float thr_w;
    float tau_tv;
    float inv_tau_tv;
    float lambda_w;
    float lambda_tv;
    float beta;
} gpu_csmri_p;

typedef struct gpu_csmri_state {
    uint32_t err_flags; // bit0=nonfinite, bit1=range
    uint32_t iters_done;
    float obj_init_hi;
    float obj_init_lo;
    float obj_final_hi;
    float obj_final_lo;
    uint32_t pad0;
    uint32_t pad1;
} gpu_csmri_state;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal 3.1 Shaders (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *wavelet_metal_source(void)
{
    static const char src_part1[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define W_HAAR_SQRT2     1.4142135623730950488f\n"
        "#define W_HAAR_INV_SQRT2 0.7071067811865475244f\n"
        "#define W_CDF53_ALPHA   (-0.5f)\n"
        "#define W_CDF53_BETA      0.25f\n"
        "#define W_CDF97_ALPHA   (-1.586134342059924f)\n"
        "#define W_CDF97_BETA    (-0.052980118572961f)\n"
        "#define W_CDF97_GAMMA     0.882911075530934f\n"
        "#define W_CDF97_DELTA     0.443506852043971f\n"
        "#define W_CDF97_KL        1.1496043988602418f\n"
        "#define W_CDF97_KH        0.8698644516247808f\n"
        "#define W_DB4_C0          1.7320508075688772935f\n"
        "#define W_DB4_C1          0.4330127018922193234f\n"
        "#define W_DB4_C2        (-0.0669872981077806766f)\n"
        "#define W_DB4_KL          0.5176380902050415247f\n"
        "#define W_DB4_KH          1.9318516525781365735f\n"
        "#define W_MAD_CONST       0.6745f\n"
        "#define W_PI              3.14159265358979323846f\n"
        "#define WAV_RED_TG        256u\n"
        "#define WAV_MAX_LEVELS    20u\n"
        "\n"
        "struct P1D {\n"
        "    uint b_start; uint b_end; uint n; uint cur_n;\n"
        "    uint levels; uint fam; uint bnd; uint in_stride;\n"
        "    uint out_stride; uint flags;\n"
        "    float coeff; float scale_l; float scale_h; uint pad0;\n"
        "};\n"
        "struct P2D {\n"
        "    uint z_start; uint z_end; uint cur_h; uint cur_w;\n"
        "    uint in_row_s; uint in_plane_s; uint out_row_s; uint out_plane_s;\n"
        "    uint fam; uint bnd; uint thresh_mode; uint flags;\n"
        "    uint sb_idx_base;\n"
        "    float t_ll; float t_lh; float t_hl; float t_hh; float beta;\n"
        "    uint pad0; uint pad1;\n"
        "};\n"
        "struct P3DZ {\n"
        "    uint y_start; uint y_end; uint cur_d; uint cur_w;\n"
        "    uint in_row_s; uint in_plane_s; uint out_row_s; uint out_plane_s;\n"
        "    uint fam; uint bnd; uint b_idx; uint vol_in_s;\n"
        "    uint vol_out_s; uint pad0;\n"
        "};\n"
        "struct PDenoise {\n"
        "    uint b_idx; uint height; uint width; uint levels;\n"
        "    uint rule; uint thresh_mode; uint r0; uint r1;\n"
        "    uint c0; uint c1; uint sb_idx; uint n_groups;\n"
        "    float fixed_thr; float sigma_override; uint total_detail; uint pad0;\n"
        "};\n"
        "struct DenoiseState {\n"
        "    uint err_flags; uint pref_lo; uint pref_hi; uint pad0;\n"
        "    ulong rem_lo; ulong rem_hi;\n"
        "    float sigma; float mean_thr; uint zero_count; uint total_detail;\n"
        "    float thr_table[60];\n"
        "    float acc_sigma; float acc_thr; float acc_zfrac; uint pad1;\n"
        "};\n"
        "struct PCsMri {\n"
        "    uint batch; uint h; uint w; uint log2_h; uint log2_w;\n"
        "    uint levels; uint max_iters; uint ll_h; uint ll_w;\n"
        "    uint flags; uint n_groups; uint pad0;\n"
        "    float inv_sqrt_hw; float step; float thr_w; float tau_tv;\n"
        "    float inv_tau_tv; float lambda_w; float lambda_tv; float beta;\n"
        "};\n"
        "struct CsMriState {\n"
        "    uint err_flags; uint iters_done;\n"
        "    float obj_init_hi; float obj_init_lo;\n"
        "    float obj_final_hi; float obj_final_lo;\n"
        "    uint pad0; uint pad1;\n"
        "};\n"
        "\n"
        "// ---- Exact 48-bit Knuth TwoSum Double-Float & u32 Conversion ----\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 t = df_two_sum(a.x, b.x);\n"
        "    return df_two_sum(t.x, t.y + a.y + b.y);\n"
        "}\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 t = df_two_sum(a.x, b);\n"
        "    return df_two_sum(t.x, t.y + a.y);\n"
        "}\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    float hi = float(v & 0xFFFF0000u);\n"
        "    float lo = float(v & 0x0000FFFFu);\n"
        "    return df_two_sum(hi, lo);\n"
        "}\n"
        "static inline float df_div_u32(float2 num, uint den) {\n"
        "    float2 d = df_from_u32(den);\n"
        "    if (d.x == 0.0f) return 0.0f;\n"
        "    float q0 = num.x / d.x;\n"
        "    float2 r = df_add(num, float2(-q0 * d.x, -q0 * d.y));\n"
        "    return q0 + (r.x + r.y) / d.x;\n"
        "}\n"
        "static inline float2 df_simd_sum(float2 v) {\n"
        "    for (ushort off = 16; off > 0; off >>= 1) {\n"
        "        float x = simd_shuffle_down(v.x, off);\n"
        "        float y = simd_shuffle_down(v.y, off);\n"
        "        v = df_add(v, float2(x, y));\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "static inline uint is_nf_f(float v) {\n"
        "    return ((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;\n"
        "}\n"
        "static inline int bnd_idx(int i, int n, uint bnd) {\n"
        "    if (bnd == 1u) {\n"
        "        if (i < 0) i += n;\n"
        "        if (i >= n) i -= n;\n"
        "        return clamp(i, 0, n - 1);\n"
        "    }\n"
        "    if (i < 0) i = -i;\n"
        "    if (i >= n) i = 2 * n - 2 - i;\n"
        "    return clamp(i, 0, n - 1);\n"
        "}\n"
        "static inline int bnd_idx_s(int k, int nL, int n_odd, uint bnd) {\n"
        "    if (bnd == 1u) {\n"
        "        if (k < 0) k += nL;\n"
        "        if (k >= nL) k -= nL;\n"
        "        return clamp(k, 0, nL - 1);\n"
        "    }\n"
        "    if (k < 0) k = -k;\n"
        "    if (k >= nL) k = n_odd ? (2 * nL - 2 - k) : (2 * nL - 1 - k);\n"
        "    return clamp(k, 0, nL - 1);\n"
        "}\n"
        "static inline int bnd_idx_d(int k, int nH, int n_odd, uint bnd) {\n"
        "    if (bnd == 1u) {\n"
        "        if (k < 0) k += nH;\n"
        "        if (k >= nH) k -= nH;\n"
        "        return clamp(k, 0, nH - 1);\n"
        "    }\n"
        "    if (k < 0) k = -1 - k;\n"
        "    if (k >= nH) k = n_odd ? (2 * nH - 1 - k) : (2 * nH - 2 - k);\n"
        "    return clamp(k, 0, nH - 1);\n"
        "}\n"
        "static inline float apply_shrink_f(float w, float thr, uint mode,\n"
        "                                   thread uint &zcnt) {\n"
        "    if (thr <= 0.0f) {\n"
        "        if (w == 0.0f) zcnt++;\n"
        "        return w;\n"
        "    }\n"
        "    if (!isfinite(thr) || thr >= 3.402823466e38f) {\n"
        "        zcnt++;\n"
        "        return 0.0f;\n"
        "    }\n"
        "    float aw = fabs(w);\n"
        "    if (aw <= thr) {\n"
        "        zcnt++;\n"
        "        return 0.0f;\n"
        "    }\n"
        "    if (mode == 0u) return copysign(aw - thr, w);\n"
        "    if (mode == 1u) return w;\n"
        "    return w - (thr * thr) / w;\n"
        "}\n"
        "\n"
        "kernel void wav_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &n [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void wav_copy_f32(device const float *src [[buffer(0)]],\n"
        "                         device float *dst [[buffer(1)]],\n"
        "                         device atomic_uint *err [[buffer(2)]],\n"
        "                         constant uint &n [[buffer(3)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) {\n"
        "        float v = src[gid];\n"
        "        if (is_nf_f(v) != 0u) {\n"
        "            atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "        }\n"
        "        dst[gid] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Generic Energy & Error Summary Reduction ----\n"
        "kernel void wav_energy_part(device const float *x [[buffer(0)]],\n"
        "                            device float2 *part [[buffer(1)]],\n"
        "                            device atomic_uint *err [[buffer(2)]],\n"
        "                            constant uint &n [[buffer(3)]],\n"
        "                            constant uint &ng [[buffer(4)]],\n"
        "                            uint lid [[thread_index_in_threadgroup]],\n"
        "                            uint tid_g [[threadgroup_position_in_grid]],\n"
        "                            uint sgl [[thread_index_in_simdgroup]],\n"
        "                            uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    uint nf = 0u;\n"
        "    uint stride = ng * WAV_RED_TG;\n"
        "    for (uint i = tid_g * WAV_RED_TG + lid; i < n; i += stride) {\n"
        "        float v = x[i];\n"
        "        if (is_nf_f(v) != 0u) { nf = 1u; }\n"
        "        else { acc = df_add_f(acc, v * v); }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f, 0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) part[tid_g] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_dwt_summary(device const float2 *part [[buffer(0)]],\n"
        "                            device const uint *err [[buffer(1)]],\n"
        "                            device float *summary_out [[buffer(2)]],\n"
        "                            constant uint &ng [[buffer(3)]],\n"
        "                            constant uint &total_elems [[buffer(4)]],\n"
        "                            uint lid [[thread_index_in_threadgroup]],\n"
        "                            uint sgl [[thread_index_in_simdgroup]],\n"
        "                            uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = lid; i < ng; i += WAV_RED_TG) {\n"
        "        acc = df_add(acc, part[i]);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f, 0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            uint ef = err[0];\n"
        "            float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "            float2 cnt = df_from_u32(total_elems);\n"
        "            summary_out[0] = (ef == 0u) ? (v.x + v.y) : 0.0f;\n"
        "            summary_out[1] = cnt.x + cnt.y;\n"
        "            summary_out[2] = 0.0f;\n"
        "            summary_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Helper: In-TG Single-Level 1D Lifting on Split (s[nL], d[nH]) ----\n"
        "static inline void tg_lift1d_fwd(threadgroup float *s,\n"
        "                                 threadgroup float *d,\n"
        "                                 uint nL, uint nH, uint fam, uint bnd,\n"
        "                                 uint lid, uint tg_sz) {\n"
        "    if (fam == 0u) {\n"
        "        for (uint k = lid; k < nH; k += tg_sz) {\n"
        "            float x0 = s[k], x1 = d[k];\n"
        "            s[k] = (x0 + x1) * W_HAAR_INV_SQRT2;\n"
        "            d[k] = (x1 - x0) * W_HAAR_INV_SQRT2;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    if (fam == 1u || fam == 2u) {\n"
        "        const float a = (fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b = (fam == 1u) ? W_CDF53_BETA  : W_CDF97_BETA;\n"
        "        for (uint k = lid; k < nH; k += tg_sz) {\n"
        "            float sr = (k + 1u < nL) ? s[k + 1u] : (bnd == 0u ? s[nL - 1u] : s[0u]);\n"
        "            d[k] += a * (s[k] + sr);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid; k < nL; k += tg_sz) {\n"
        "            float dl = (k > 0u) ? d[k - 1u] : (bnd == 0u ? d[0u] : d[nH - 1u]);\n"
        "            float dr = (k < nH) ? d[k] : (bnd == 0u ? d[nH - 1u] : d[0u]);\n"
        "            s[k] += b * (dl + dr);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (fam == 2u) {\n"
        "            for (uint k = lid; k < nH; k += tg_sz) {\n"
        "                float sr = (k + 1u < nL) ? s[k + 1u] : (bnd == 0u ? s[nL - 1u] : s[0u]);\n"
        "                d[k] += W_CDF97_GAMMA * (s[k] + sr);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = lid; k < nL; k += tg_sz) {\n"
        "                float dl = (k > 0u) ? d[k - 1u] : (bnd == 0u ? d[0u] : d[nH - 1u]);\n"
        "                float dr = (k < nH) ? d[k] : (bnd == 0u ? d[nH - 1u] : d[0u]);\n"
        "                s[k] = (s[k] + W_CDF97_DELTA * (dl + dr)) * W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = lid; k < nH; k += tg_sz) {\n"
        "                d[k] *= W_CDF97_KH;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // DB4\n"
        "    for (uint k = lid; k < nH; k += tg_sz) {\n"
        "        s[k] += W_DB4_C0 * d[k];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = lid; k < nH; k += tg_sz) {\n"
        "        float sp = (k > 0u) ? s[k - 1u] : (bnd == 0u ? s[0u] : s[nH - 1u]);\n"
        "        d[k] -= W_DB4_C1 * s[k] + W_DB4_C2 * sp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = lid; k < nH; k += tg_sz) {\n"
        "        float dn = (k + 1u < nH) ? d[k + 1u] : (bnd == 0u ? d[nH - 1u] : d[0u]);\n"
        "        s[k] = (s[k] - dn) * W_DB4_KL;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = lid; k < nH; k += tg_sz) {\n"
        "        d[k] *= W_DB4_KH;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "static inline void tg_lift1d_inv(threadgroup float *s,\n"
        "                                 threadgroup float *d,\n"
        "                                 uint nL, uint nH, uint fam, uint bnd,\n"
        "                                 uint lid, uint tg_sz) {\n"
        "    if (fam == 0u) {\n"
        "        for (uint k = lid; k < nH; k += tg_sz) {\n"
        "            float sv = s[k], dv = d[k];\n"
        "            s[k] = (sv - dv) * W_HAAR_INV_SQRT2;\n"
        "            d[k] = (sv + dv) * W_HAAR_INV_SQRT2;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    if (fam == 1u || fam == 2u) {\n"
        "        if (fam == 2u) {\n"
        "            for (uint k = lid; k < nL; k += tg_sz) s[k] *= W_CDF97_KH;\n"
        "            for (uint k = lid; k < nH; k += tg_sz) d[k] *= W_CDF97_KL;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = lid; k < nL; k += tg_sz) {\n"
        "                float dl = (k > 0u) ? d[k - 1u] : (bnd == 0u ? d[0u] : d[nH - 1u]);\n"
        "                float dr = (k < nH) ? d[k] : (bnd == 0u ? d[nH - 1u] : d[0u]);\n"
        "                s[k] -= W_CDF97_DELTA * (dl + dr);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = lid; k < nH; k += tg_sz) {\n"
        "                float sr = (k + 1u < nL) ? s[k + 1u] : (bnd == 0u ? s[nL - 1u] : s[0u]);\n"
        "                d[k] -= W_CDF97_GAMMA * (s[k] + sr);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        const float a = (fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b = (fam == 1u) ? W_CDF53_BETA  : W_CDF97_BETA;\n"
        "        for (uint k = lid; k < nL; k += tg_sz) {\n"
        "            float dl = (k > 0u) ? d[k - 1u] : (bnd == 0u ? d[0u] : d[nH - 1u]);\n"
        "            float dr = (k < nH) ? d[k] : (bnd == 0u ? d[nH - 1u] : d[0u]);\n"
        "            s[k] -= b * (dl + dr);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid; k < nH; k += tg_sz) {\n"
        "            float sr = (k + 1u < nL) ? s[k + 1u] : (bnd == 0u ? s[nL - 1u] : s[0u]);\n"
        "            d[k] -= a * (s[k] + sr);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    // DB4 inverse\n"
        "    for (uint k = lid; k < nH; k += tg_sz) {\n"
        "        s[k] *= W_DB4_KH;\n"
        "        d[k] *= W_DB4_KL;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = lid; k < nH; k += tg_sz) {\n"
        "        float dn = (k + 1u < nH) ? d[k + 1u] : (bnd == 0u ? d[nH - 1u] : d[0u]);\n"
        "        s[k] += dn;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = lid; k < nH; k += tg_sz) {\n"
        "        float sp = (k > 0u) ? s[k - 1u] : (bnd == 0u ? s[0u] : s[nH - 1u]);\n"
        "        d[k] += W_DB4_C1 * s[k] + W_DB4_C2 * sp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = lid; k < nH; k += tg_sz) {\n"
        "        s[k] -= W_DB4_C0 * d[k];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "// ---- Tier A: Single-TG Full Multi-Level 1D DWT (cur_n <= 4096) ----\n"
        "kernel void wav_dwt1d_tg_f32(device const float *in [[buffer(0)]],\n"
        "                             device float *out [[buffer(1)]],\n"
        "                             device atomic_uint *err [[buffer(2)]],\n"
        "                             constant P1D &P [[buffer(3)]],\n"
        "                             uint tg_id [[threadgroup_position_in_grid]],\n"
        "                             uint lid [[thread_index_in_threadgroup]],\n"
        "                             uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint b = P.b_start + tg_id;\n"
        "    if (b >= P.b_end) return;\n"
        "    threadgroup float sm[4098];\n"
        "    device const float *xin = in + ulong(b) * ulong(P.in_stride);\n"
        "    device float *xout = out + ulong(b) * ulong(P.out_stride);\n"
        "    uint cur = P.cur_n;\n"
        "    uint nL = (cur + 1u) >> 1u;\n"
        "    uint nH = cur >> 1u;\n"
        "    uint nf = 0u;\n"
        "    // Load Level 0 directly deinterleaved into sm[0..nL-1], sm[nL..cur-1].\n"
        "    for (uint i = lid; i < cur; i += 256u) {\n"
        "        float v = xin[i];\n"
        "        nf |= is_nf_f(v);\n"
        "        if ((i & 1u) == 0u) sm[i >> 1u] = v;\n"
        "        else sm[nL + (i >> 1u)] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_lift1d_fwd(sm, sm + nL, nL, nH, P.fam, P.bnd, lid, 256u);\n"
        "    // Write Level 0 H1 to DRAM.\n"
        "    for (uint k = lid; k < nH; k += 256u) {\n"
        "        float v = sm[nL + k];\n"
        "        nf |= is_nf_f(v);\n"
        "        xout[nL + k] = v;\n"
        "    }\n"
        "    uint src_base = 0u;\n"
        "    cur = nL;\n"
        "    for (uint l = 1u; l < P.levels; l++) {\n"
        "        uint dst_base = (src_base == 0u) ? 2049u : 0u;\n"
        "        uint cL = (cur + 1u) >> 1u;\n"
        "        uint cH = cur >> 1u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint i = lid; i < cur; i += 256u) {\n"
        "            float v = sm[src_base + i];\n"
        "            if ((i & 1u) == 0u) sm[dst_base + (i >> 1u)] = v;\n"
        "            else sm[dst_base + cL + (i >> 1u)] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_lift1d_fwd(sm + dst_base, sm + dst_base + cL, cL, cH,\n"
        "                      P.fam, P.bnd, lid, 256u);\n"
        "        for (uint k = lid; k < cH; k += 256u) {\n"
        "            float v = sm[dst_base + cL + k];\n"
        "            nf |= is_nf_f(v);\n"
        "            xout[cL + k] = v;\n"
        "        }\n"
        "        src_base = dst_base;\n"
        "        cur = cL;\n"
        "    }\n"
        "    for (uint k = lid; k < cur; k += 256u) {\n"
        "        float v = sm[src_base + k];\n"
        "        nf |= is_nf_f(v);\n"
        "        xout[k] = v;\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Tier A: Single-TG Full Multi-Level 1D IDWT (cur_n <= 4096) ----\n"
        "kernel void wav_idwt1d_tg_f32(device const float *in [[buffer(0)]],\n"
        "                              device float *out [[buffer(1)]],\n"
        "                              device atomic_uint *err [[buffer(2)]],\n"
        "                              constant P1D &P [[buffer(3)]],\n"
        "                              uint tg_id [[threadgroup_position_in_grid]],\n"
        "                              uint lid [[thread_index_in_threadgroup]],\n"
        "                              uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint b = P.b_start + tg_id;\n"
        "    if (b >= P.b_end) return;\n"
        "    threadgroup float sm[4098];\n"
        "    device const float *xin = in + ulong(b) * ulong(P.in_stride);\n"
        "    device float *xout = out + ulong(b) * ulong(P.out_stride);\n"
        "    uint lens[WAV_MAX_LEVELS];\n"
        "    uint cur = P.cur_n;\n"
        "    for (uint l = 0u; l < P.levels; l++) {\n"
        "        lens[l] = cur;\n"
        "        cur = (cur + 1u) >> 1u;\n"
        "    }\n"
        "    uint nf = 0u;\n"
        "    uint src_base = 0u;\n"
        "    // Load coarsest LL into sm[0..cur-1].\n"
        "    for (uint k = lid; k < cur; k += 256u) {\n"
        "        float v = xin[k];\n"
        "        nf |= is_nf_f(v);\n"
        "        sm[k] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint step = 0u; step + 1u < P.levels; step++) {\n"
        "        uint l = P.levels - 1u - step;\n"
        "        uint len = lens[l];\n"
        "        uint cL = (len + 1u) >> 1u;\n"
        "        uint cH = len >> 1u;\n"
        "        for (uint k = lid; k < cH; k += 256u) {\n"
        "            float v = xin[cL + k];\n"
        "            nf |= is_nf_f(v);\n"
        "            sm[src_base + cL + k] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_lift1d_inv(sm + src_base, sm + src_base + cL, cL, cH,\n"
        "                      P.fam, P.bnd, lid, 256u);\n"
        "        uint dst_base = (src_base == 0u) ? 2049u : 0u;\n"
        "        for (uint k = lid; k < cH; k += 256u) {\n"
        "            sm[dst_base + 2u * k] = sm[src_base + k];\n"
        "            sm[dst_base + 2u * k + 1u] = sm[src_base + cL + k];\n"
        "        }\n"
        "        if (cL > cH && lid == 0u) {\n"
        "            sm[dst_base + 2u * cH] = sm[src_base + cH];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        src_base = dst_base;\n"
        "    }\n"
        "    // Final Level 0: move L1 to sm[0..nL-1] if needed, load H1 to sm[nL..n-1].\n"
        "    uint n0 = lens[0];\n"
        "    uint nL = (n0 + 1u) >> 1u;\n"
        "    uint nH = n0 >> 1u;\n"
        "    if (src_base != 0u) {\n"
        "        for (uint k = lid; k < nL; k += 256u) sm[k] = sm[src_base + k];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint k = lid; k < nH; k += 256u) {\n"
        "        float v = xin[nL + k];\n"
        "        nf |= is_nf_f(v);\n"
        "        sm[nL + k] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_lift1d_inv(sm, sm + nL, nL, nH, P.fam, P.bnd, lid, 256u);\n"
        "    for (uint k = lid; k < nH; k += 256u) {\n"
        "        float v0 = sm[k], v1 = sm[nL + k];\n"
        "        nf |= is_nf_f(v0) | is_nf_f(v1);\n"
        "        xout[2u * k] = v0;\n"
        "        xout[2u * k + 1u] = v1;\n"
        "    }\n"
        "    if (nL > nH && lid == 0u) {\n"
        "        float vl = sm[nH];\n"
        "        nf |= is_nf_f(vl);\n"
        "        xout[2u * nH] = vl;\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Tier B: Tiled Single-Level 1D Lifting (cur_n > 4096, TILE=1024) ----\n"
        "kernel void wav_dwt1d_tile_f32(device const float *in [[buffer(0)]],\n"
        "                               device float *out [[buffer(1)]],\n"
        "                               device atomic_uint *err [[buffer(2)]],\n"
        "                               constant P1D &P [[buffer(3)]],\n"
        "                               uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                               uint lid [[thread_index_in_threadgroup]],\n"
        "                               uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint b = P.b_start + tg_id.y;\n"
        "    if (b >= P.b_end) return;\n"
        "    const int cur = int(P.cur_n);\n"
        "    const uint nL = (P.cur_n + 1u) >> 1u;\n"
        "    const uint nH = P.cur_n >> 1u;\n"
        "    const int base = int(tg_id.x * 1024u) - 4;\n"
        "    threadgroup float sm[1032];\n"
        "    device const float *xin = in + ulong(b) * ulong(P.in_stride);\n"
        "    device float *xout = out + ulong(b) * ulong(P.out_stride);\n"
        "    uint nf = 0u;\n"
        "    for (uint i = lid; i < 1032u; i += 256u) {\n"
        "        int gi = bnd_idx(base + int(i), cur, P.bnd);\n"
        "        float v = xin[gi];\n"
        "        nf |= is_nf_f(v);\n"
        "        sm[i] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.fam == 0u) {\n"
        "        for (uint k = lid; k < 512u; k += 256u) {\n"
        "            uint gp = tg_id.x * 512u + k;\n"
        "            float x0 = sm[4u + 2u * k], x1 = sm[5u + 2u * k];\n"
        "            if (gp < nH) {\n"
        "                float s0 = (x0 + x1) * W_HAAR_INV_SQRT2;\n"
        "                float d0 = (x1 - x0) * W_HAAR_INV_SQRT2;\n"
        "                nf |= is_nf_f(s0) | is_nf_f(d0);\n"
        "                xout[gp] = s0;\n"
        "                xout[nL + gp] = d0;\n"
        "            } else if (gp < nL) {\n"
        "                xout[gp] = x0;\n"
        "            }\n"
        "        }\n"
        "    } else if (P.fam == 1u || P.fam == 2u) {\n"
        "        const float a = (P.fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b_c = (P.fam == 1u) ? W_CDF53_BETA : W_CDF97_BETA;\n"
        "        for (uint k = lid; k < 515u; k += 256u) {\n"
        "            sm[2u * k + 1u] += a * (sm[2u * k] + sm[2u * k + 2u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid + 1u; k < 515u; k += 256u) {\n"
        "            sm[2u * k] += b_c * (sm[2u * k - 1u] + sm[2u * k + 1u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (P.fam == 2u) {\n"
        "            for (uint k = lid + 1u; k < 514u; k += 256u) {\n"
        "                sm[2u * k + 1u] += W_CDF97_GAMMA * (sm[2u * k] + sm[2u * k + 2u]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = lid + 2u; k < 514u; k += 256u) {\n"
        "                sm[2u * k] = (sm[2u * k] + W_CDF97_DELTA * (sm[2u * k - 1u] + sm[2u * k + 1u])) * W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = lid + 2u; k < 514u; k += 256u) {\n"
        "                sm[2u * k + 1u] *= W_CDF97_KH;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint k = lid; k < 512u; k += 256u) {\n"
        "            uint gp = tg_id.x * 512u + k;\n"
        "            if (gp < nL) {\n"
        "                float sv = sm[4u + 2u * k];\n"
        "                nf |= is_nf_f(sv);\n"
        "                xout[gp] = sv;\n"
        "            }\n"
        "            if (gp < nH) {\n"
        "                float dv = sm[5u + 2u * k];\n"
        "                nf |= is_nf_f(dv);\n"
        "                xout[nL + gp] = dv;\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        // DB4 periodic even\n"
        "        for (uint k = lid; k < 516u; k += 256u) sm[2u * k] += W_DB4_C0 * sm[2u * k + 1u];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid + 1u; k < 516u; k += 256u) {\n"
        "            sm[2u * k + 1u] -= W_DB4_C1 * sm[2u * k] + W_DB4_C2 * sm[2u * k - 2u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid + 1u; k < 515u; k += 256u) {\n"
        "            sm[2u * k] -= sm[2u * k + 3u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid; k < 512u; k += 256u) {\n"
        "            uint gp = tg_id.x * 512u + k;\n"
        "            if (gp < nH) {\n"
        "                float sv = sm[4u + 2u * k] * W_DB4_KL;\n"
        "                float dv = sm[5u + 2u * k] * W_DB4_KH;\n"
        "                nf |= is_nf_f(sv) | is_nf_f(dv);\n"
        "                xout[gp] = sv;\n"
        "                xout[nL + gp] = dv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_idwt1d_tile_f32(device const float *in [[buffer(0)]],\n"
        "                                device float *out [[buffer(1)]],\n"
        "                                device atomic_uint *err [[buffer(2)]],\n"
        "                                constant P1D &P [[buffer(3)]],\n"
        "                                uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                                uint lid [[thread_index_in_threadgroup]],\n"
        "                                uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint b = P.b_start + tg_id.y;\n"
        "    if (b >= P.b_end) return;\n"
        "    const int nL = int((P.cur_n + 1u) >> 1u);\n"
        "    const int nH = int(P.cur_n >> 1u);\n"
        "    const int n_odd = int(P.cur_n & 1u);\n"
        "    const int p0 = int(tg_id.x * 512u) - 2;\n"
        "    threadgroup float sm[1032];\n"
        "    device const float *xin = in + ulong(b) * ulong(P.in_stride);\n"
        "    device float *xout = out + ulong(b) * ulong(P.out_stride);\n"
        "    uint nf = 0u;\n"
        "    for (uint k = lid; k < 516u; k += 256u) {\n"
        "        int ks = bnd_idx_s(p0 + int(k), nL, n_odd, P.bnd);\n"
        "        int kd = bnd_idx_d(p0 + int(k), nH, n_odd, P.bnd);\n"
        "        float sv = xin[ks];\n"
        "        float dv = xin[nL + kd];\n"
        "        nf |= is_nf_f(sv) | is_nf_f(dv);\n"
        "        sm[2u * k] = sv;\n"
        "        sm[2u * k + 1u] = dv;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.fam == 0u) {\n"
        "        for (uint k = lid; k < 512u; k += 256u) {\n"
        "            uint gp = tg_id.x * 512u + k;\n"
        "            float sv = sm[4u + 2u * k], dv = sm[5u + 2u * k];\n"
        "            if (gp < uint(nH)) {\n"
        "                float x0 = (sv - dv) * W_HAAR_INV_SQRT2;\n"
        "                float x1 = (sv + dv) * W_HAAR_INV_SQRT2;\n"
        "                nf |= is_nf_f(x0) | is_nf_f(x1);\n"
        "                xout[2u * gp] = x0;\n"
        "                xout[2u * gp + 1u] = x1;\n"
        "            } else if (gp < uint(nL)) {\n"
        "                xout[2u * gp] = sv;\n"
        "            }\n"
        "        }\n"
        "    } else if (P.fam == 1u || P.fam == 2u) {\n"
        "        if (P.fam == 2u) {\n"
        "            for (uint k = lid; k < 516u; k += 256u) {\n"
        "                sm[2u * k] *= W_CDF97_KH;\n"
        "                sm[2u * k + 1u] *= W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = lid + 1u; k < 516u; k += 256u) {\n"
        "                sm[2u * k] -= W_CDF97_DELTA * (sm[2u * k - 1u] + sm[2u * k + 1u]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = lid + 1u; k < 515u; k += 256u) {\n"
        "                sm[2u * k + 1u] -= W_CDF97_GAMMA * (sm[2u * k] + sm[2u * k + 2u]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        const float a = (P.fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b_c = (P.fam == 1u) ? W_CDF53_BETA : W_CDF97_BETA;\n"
        "        for (uint k = lid + 2u; k < 515u; k += 256u) {\n"
        "            sm[2u * k] -= b_c * (sm[2u * k - 1u] + sm[2u * k + 1u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid + 2u; k < 514u; k += 256u) {\n"
        "            sm[2u * k + 1u] -= a * (sm[2u * k] + sm[2u * k + 2u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid; k < 512u; k += 256u) {\n"
        "            uint gp = tg_id.x * 512u + k;\n"
        "            if (gp < uint(nH)) {\n"
        "                float x0 = sm[4u + 2u * k], x1 = sm[5u + 2u * k];\n"
        "                nf |= is_nf_f(x0) | is_nf_f(x1);\n"
        "                xout[2u * gp] = x0;\n"
        "                xout[2u * gp + 1u] = x1;\n"
        "            } else if (gp < uint(nL)) {\n"
        "                float x0 = sm[4u + 2u * k];\n"
        "                nf |= is_nf_f(x0);\n"
        "                xout[2u * gp] = x0;\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        for (uint k = lid; k < 516u; k += 256u) {\n"
        "            sm[2u * k] *= W_DB4_KH;\n"
        "            sm[2u * k + 1u] *= W_DB4_KL;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid; k < 515u; k += 256u) sm[2u * k] += sm[2u * k + 3u];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid + 1u; k < 515u; k += 256u) {\n"
        "            sm[2u * k + 1u] += W_DB4_C1 * sm[2u * k] + W_DB4_C2 * sm[2u * k - 2u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid + 2u; k < 514u; k += 256u) {\n"
        "            sm[2u * k] -= W_DB4_C0 * sm[2u * k + 1u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = lid; k < 512u; k += 256u) {\n"
        "            uint gp = tg_id.x * 512u + k;\n"
        "            if (gp < uint(nH)) {\n"
        "                float x0 = sm[4u + 2u * k], x1 = sm[5u + 2u * k];\n"
        "                nf |= is_nf_f(x0) | is_nf_f(x1);\n"
        "                xout[2u * gp] = x0;\n"
        "                xout[2u * gp + 1u] = x1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Exact Global Polyphase 1D Fallback (n > 4096 DB4+SYM / PER+odd) ----\n"
        "kernel void wav_poly1d_split(device const float *in [[buffer(0)]],\n"
        "                             device float *out [[buffer(1)]],\n"
        "                             device atomic_uint *err [[buffer(2)]],\n"
        "                             constant P1D &P [[buffer(3)]],\n"
        "                             uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid.y;\n"
        "    if (b >= P.b_end || gid.x >= P.cur_n) return;\n"
        "    uint nL = (P.cur_n + 1u) >> 1u;\n"
        "    float v = in[ulong(b) * ulong(P.in_stride) + gid.x];\n"
        "    if (is_nf_f(v) != 0u) atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    uint dst_i = ((gid.x & 1u) == 0u) ? (gid.x >> 1u) : (nL + (gid.x >> 1u));\n"
        "    out[ulong(b) * ulong(P.out_stride) + dst_i] = v;\n"
        "}\n"
        "kernel void wav_poly1d_pred(device float *buf [[buffer(0)]],\n"
        "                            constant P1D &P [[buffer(1)]],\n"
        "                            uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid.y;\n"
        "    uint nL = (P.cur_n + 1u) >> 1u;\n"
        "    uint nH = P.cur_n >> 1u;\n"
        "    if (b >= P.b_end || gid.x >= nH) return;\n"
        "    device float *s = buf + ulong(b) * ulong(P.out_stride);\n"
        "    device float *d = s + nL;\n"
        "    uint k = gid.x;\n"
        "    float sr = (k + 1u < nL) ? s[k + 1u] : (P.bnd == 0u ? s[nL - 1u] : s[0u]);\n"
        "    d[k] += P.coeff * (s[k] + sr);\n"
        "}\n"
        "kernel void wav_poly1d_upd(device float *buf [[buffer(0)]],\n"
        "                           constant P1D &P [[buffer(1)]],\n"
        "                           uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid.y;\n"
        "    uint nL = (P.cur_n + 1u) >> 1u;\n"
        "    uint nH = P.cur_n >> 1u;\n"
        "    if (b >= P.b_end || gid.x >= nL) return;\n"
        "    device float *s = buf + ulong(b) * ulong(P.out_stride);\n"
        "    device float *d = s + nL;\n"
        "    uint k = gid.x;\n"
        "    float dl = (k > 0u) ? d[k - 1u] : (P.bnd == 0u ? d[0u] : d[nH - 1u]);\n"
        "    float dr = (k < nH) ? d[k] : (P.bnd == 0u ? d[nH - 1u] : d[0u]);\n"
        "    s[k] += P.coeff * (dl + dr);\n"
        "}\n"
        "kernel void wav_poly1d_scale(device float *buf [[buffer(0)]],\n"
        "                             device atomic_uint *err [[buffer(1)]],\n"
        "                             constant P1D &P [[buffer(2)]],\n"
        "                             uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid.y;\n"
        "    uint nL = (P.cur_n + 1u) >> 1u;\n"
        "    uint nH = P.cur_n >> 1u;\n"
        "    if (b >= P.b_end || gid.x >= P.cur_n) return;\n"
        "    device float *x = buf + ulong(b) * ulong(P.out_stride);\n"
        "    float v = x[gid.x];\n"
        "    uint lim_l = (P.fam == 3u) ? nH : nL;\n"
        "    if (gid.x < lim_l) v *= P.scale_l;\n"
        "    else if (gid.x >= nL) v *= P.scale_h;\n"
        "    if (is_nf_f(v) != 0u) atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    x[gid.x] = v;\n"
        "}\n"
        "kernel void wav_poly1d_db4_s1(device float *buf [[buffer(0)]],\n"
        "                              constant P1D &P [[buffer(1)]],\n"
        "                              uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid.y;\n"
        "    uint nL = (P.cur_n + 1u) >> 1u, nH = P.cur_n >> 1u;\n"
        "    if (b >= P.b_end || gid.x >= nH) return;\n"
        "    device float *s = buf + ulong(b) * ulong(P.out_stride);\n"
        "    s[gid.x] += P.coeff * s[nL + gid.x];\n"
        "}\n"
        "kernel void wav_poly1d_db4_s2(device float *buf [[buffer(0)]],\n"
        "                              constant P1D &P [[buffer(1)]],\n"
        "                              uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid.y;\n"
        "    uint nL = (P.cur_n + 1u) >> 1u, nH = P.cur_n >> 1u;\n"
        "    if (b >= P.b_end || gid.x >= nH) return;\n"
        "    device float *s = buf + ulong(b) * ulong(P.out_stride);\n"
        "    uint k = gid.x;\n"
        "    float sp = (k > 0u) ? s[k - 1u] : (P.bnd == 0u ? s[0u] : s[nH - 1u]);\n"
        "    s[nL + k] += P.coeff * (W_DB4_C1 * s[k] + W_DB4_C2 * sp);\n"
        "}\n"
        "kernel void wav_poly1d_db4_s3(device float *buf [[buffer(0)]],\n"
        "                              constant P1D &P [[buffer(1)]],\n"
        "                              uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid.y;\n"
        "    uint nL = (P.cur_n + 1u) >> 1u, nH = P.cur_n >> 1u;\n"
        "    if (b >= P.b_end || gid.x >= nH) return;\n"
        "    device float *s = buf + ulong(b) * ulong(P.out_stride);\n"
        "    uint k = gid.x;\n"
        "    float dn = (k + 1u < nH) ? s[nL + k + 1u] : (P.bnd == 0u ? s[nL + nH - 1u] : s[nL]);\n"
        "    s[k] += P.coeff * dn;\n"
        "}\n"
        "kernel void wav_poly1d_merge(device const float *in [[buffer(0)]],\n"
        "                             device float *out [[buffer(1)]],\n"
        "                             device atomic_uint *err [[buffer(2)]],\n"
        "                             constant P1D &P [[buffer(3)]],\n"
        "                             uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid.y;\n"
        "    uint nL = (P.cur_n + 1u) >> 1u, nH = P.cur_n >> 1u;\n"
        "    if (b >= P.b_end || gid.x >= nL) return;\n"
        "    device const float *s = in + ulong(b) * ulong(P.in_stride);\n"
        "    device float *dst = out + ulong(b) * ulong(P.out_stride);\n"
        "    float v0 = s[gid.x];\n"
        "    if (is_nf_f(v0) != 0u) atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    dst[2u * gid.x] = v0;\n"
        "    if (gid.x < nH) {\n"
        "        float v1 = s[nL + gid.x];\n"
        "        if (is_nf_f(v1) != 0u) atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "        dst[2u * gid.x + 1u] = v1;\n"
        "    }\n"
        "}\n";

    static const char src_part2[] =
        "// ---- Fused Single-Pass 2D Forward Tile Lifting (32x64, HALO=4, 11.4 KiB) ----\n"
        "kernel void wav_dwt2d_tile_f32(device const float *in [[buffer(0)]],\n"
        "                               device float *out [[buffer(1)]],\n"
        "                               device atomic_uint *err [[buffer(2)]],\n"
        "                               constant P2D &P [[buffer(3)]],\n"
        "                               uint3 tg_id [[threadgroup_position_in_grid]],\n"
        "                               uint lid [[thread_index_in_threadgroup]],\n"
        "                               uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint z = P.z_start + tg_id.z;\n"
        "    if (z >= P.z_end) return;\n"
        "    const int curH = int(P.cur_h), curW = int(P.cur_w);\n"
        "    const uint nL_h = (P.cur_h + 1u) >> 1u, nH_h = P.cur_h >> 1u;\n"
        "    const uint nL_w = (P.cur_w + 1u) >> 1u, nH_w = P.cur_w >> 1u;\n"
        "    const int r0 = int(tg_id.y * 32u);\n"
        "    const int c0 = int(tg_id.x * 64u);\n"
        "    threadgroup float sm[40 * 73];\n"
        "    device const float *pin = in + ulong(z) * ulong(P.in_plane_s);\n"
        "    device float *pout = out + ulong(z) * ulong(P.out_plane_s);\n"
        "    uint nf = 0u;\n"
        "    for (uint idx = lid; idx < 40u * 72u; idx += 256u) {\n"
        "        uint tr = idx / 72u;\n"
        "        uint tc = idx - tr * 72u;\n"
        "        int gr = bnd_idx(r0 - 4 + int(tr), curH, P.bnd);\n"
        "        int gc = bnd_idx(c0 - 4 + int(tc), curW, P.bnd);\n"
        "        float v = pin[ulong(gr) * ulong(P.in_row_s) + ulong(gc)];\n"
        "        nf |= is_nf_f(v);\n"
        "        sm[tr * 73u + tc] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Stage 1: Horizontal lifting on all 40 rows.\n"
        "    if (P.fam == 0u) {\n"
        "        for (uint idx = lid; idx < 40u * 32u; idx += 256u) {\n"
        "            uint tr = idx >> 5u;\n"
        "            uint k = idx & 31u;\n"
        "            uint gp = (uint(c0) >> 1u) + k;\n"
        "            uint off = tr * 73u + 4u + 2u * k;\n"
        "            float x0 = sm[off], x1 = sm[off + 1u];\n"
        "            if (gp < nH_w) {\n"
        "                sm[off] = (x0 + x1) * W_HAAR_INV_SQRT2;\n"
        "                sm[off + 1u] = (x1 - x0) * W_HAAR_INV_SQRT2;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else if (P.fam == 1u || P.fam == 2u) {\n"
        "        const float a = (P.fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b = (P.fam == 1u) ? W_CDF53_BETA  : W_CDF97_BETA;\n"
        "        for (uint idx = lid; idx < 40u * 35u; idx += 256u) {\n"
        "            uint tr = idx / 35u, k = idx - tr * 35u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off + 1u] += a * (sm[off] + sm[off + 2u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 40u * 34u; idx += 256u) {\n"
        "            uint tr = idx / 34u, k = (idx - tr * 34u) + 1u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off] += b * (sm[off - 1u] + sm[off + 1u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (P.fam == 2u) {\n"
        "            for (uint idx = lid; idx < 40u * 33u; idx += 256u) {\n"
        "                uint tr = idx / 33u, k = (idx - tr * 33u) + 1u;\n"
        "                uint off = tr * 73u + 2u * k;\n"
        "                sm[off + 1u] += W_CDF97_GAMMA * (sm[off] + sm[off + 2u]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 40u * 32u; idx += 256u) {\n"
        "                uint tr = idx >> 5u, k = (idx & 31u) + 2u;\n"
        "                uint off = tr * 73u + 2u * k;\n"
        "                sm[off] = (sm[off] + W_CDF97_DELTA * (sm[off - 1u] + sm[off + 1u])) * W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 40u * 32u; idx += 256u) {\n"
        "                uint tr = idx >> 5u, k = (idx & 31u) + 2u;\n"
        "                uint off = tr * 73u + 2u * k;\n"
        "                sm[off + 1u] *= W_CDF97_KH;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint idx = lid; idx < 40u * 36u; idx += 256u) {\n"
        "            uint tr = idx / 36u, k = idx - tr * 36u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off] += W_DB4_C0 * sm[off + 1u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 40u * 35u; idx += 256u) {\n"
        "            uint tr = idx / 35u, k = (idx - tr * 35u) + 1u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off + 1u] -= W_DB4_C1 * sm[off] + W_DB4_C2 * sm[off - 2u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 40u * 34u; idx += 256u) {\n"
        "            uint tr = idx / 34u, k = (idx - tr * 34u) + 1u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off] -= sm[off + 3u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 40u * 32u; idx += 256u) {\n"
        "            uint tr = idx >> 5u, k = (idx & 31u) + 2u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off] *= W_DB4_KL;\n"
        "            sm[off + 1u] *= W_DB4_KH;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Stage 2: Vertical lifting on all 64 valid cols (tc = 4..67).\n"
        "    if (P.fam == 0u) {\n"
        "        for (uint idx = lid; idx < 16u * 64u; idx += 256u) {\n"
        "            uint m = idx >> 6u, tc = 4u + (idx & 63u);\n"
        "            uint gp = (uint(r0) >> 1u) + m;\n"
        "            uint r_ev = 4u + 2u * m;\n"
        "            float x0 = sm[r_ev * 73u + tc], x1 = sm[(r_ev + 1u) * 73u + tc];\n"
        "            if (gp < nH_h) {\n"
        "                sm[r_ev * 73u + tc] = (x0 + x1) * W_HAAR_INV_SQRT2;\n"
        "                sm[(r_ev + 1u) * 73u + tc] = (x1 - x0) * W_HAAR_INV_SQRT2;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else if (P.fam == 1u || P.fam == 2u) {\n"
        "        const float a = (P.fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b = (P.fam == 1u) ? W_CDF53_BETA  : W_CDF97_BETA;\n"
        "        for (uint idx = lid; idx < 19u * 64u; idx += 256u) {\n"
        "            uint m = idx >> 6u, tc = 4u + (idx & 63u);\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[(r_ev + 1u) * 73u + tc] += a * (sm[r_ev * 73u + tc] + sm[(r_ev + 2u) * 73u + tc]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 18u * 64u; idx += 256u) {\n"
        "            uint m = (idx >> 6u) + 1u, tc = 4u + (idx & 63u);\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[r_ev * 73u + tc] += b * (sm[(r_ev - 1u) * 73u + tc] + sm[(r_ev + 1u) * 73u + tc]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (P.fam == 2u) {\n"
        "            for (uint idx = lid; idx < 17u * 64u; idx += 256u) {\n"
        "                uint m = (idx >> 6u) + 1u, tc = 4u + (idx & 63u);\n"
        "                uint r_ev = 2u * m;\n"
        "                sm[(r_ev + 1u) * 73u + tc] += W_CDF97_GAMMA * (sm[r_ev * 73u + tc] + sm[(r_ev + 2u) * 73u + tc]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 16u * 64u; idx += 256u) {\n"
        "                uint m = (idx >> 6u) + 2u, tc = 4u + (idx & 63u);\n"
        "                uint r_ev = 2u * m;\n"
        "                sm[r_ev * 73u + tc] = (sm[r_ev * 73u + tc] + W_CDF97_DELTA * (sm[(r_ev - 1u) * 73u + tc] + sm[(r_ev + 1u) * 73u + tc])) * W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 16u * 64u; idx += 256u) {\n"
        "                uint m = (idx >> 6u) + 2u, tc = 4u + (idx & 63u);\n"
        "                uint r_ev = 2u * m;\n"
        "                sm[(r_ev + 1u) * 73u + tc] *= W_CDF97_KH;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint idx = lid; idx < 20u * 64u; idx += 256u) {\n"
        "            uint m = idx >> 6u, tc = 4u + (idx & 63u);\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[r_ev * 73u + tc] += W_DB4_C0 * sm[(r_ev + 1u) * 73u + tc];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 19u * 64u; idx += 256u) {\n"
        "            uint m = (idx >> 6u) + 1u, tc = 4u + (idx & 63u);\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[(r_ev + 1u) * 73u + tc] -= W_DB4_C1 * sm[r_ev * 73u + tc] + W_DB4_C2 * sm[(r_ev - 2u) * 73u + tc];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 18u * 64u; idx += 256u) {\n"
        "            uint m = (idx >> 6u) + 1u, tc = 4u + (idx & 63u);\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[r_ev * 73u + tc] -= sm[(r_ev + 3u) * 73u + tc];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 16u * 64u; idx += 256u) {\n"
        "            uint m = (idx >> 6u) + 2u, tc = 4u + (idx & 63u);\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[r_ev * 73u + tc] *= W_DB4_KL;\n"
        "            sm[(r_ev + 1u) * 73u + tc] *= W_DB4_KH;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Stage 3: Coalesced subband scatter (LL, LH, HL, HH).\n"
        "    const uint rp0 = uint(r0) >> 1u, cp0 = uint(c0) >> 1u;\n"
        "    for (uint idx = lid; idx < 16u * 32u; idx += 256u) {\n"
        "        uint r = idx >> 5u, c = idx & 31u;\n"
        "        uint gr = rp0 + r, gc = cp0 + c;\n"
        "        uint r_ev = 4u + 2u * r, c_ev = 4u + 2u * c;\n"
        "        if (gr < nL_h && gc < nL_w) {\n"
        "            float v = sm[r_ev * 73u + c_ev]; nf |= is_nf_f(v);\n"
        "            pout[ulong(gr) * ulong(P.out_row_s) + ulong(gc)] = v;\n"
        "        }\n"
        "        if (gr < nL_h && gc < nH_w) {\n"
        "            float v = sm[r_ev * 73u + c_ev + 1u]; nf |= is_nf_f(v);\n"
        "            pout[ulong(gr) * ulong(P.out_row_s) + ulong(nL_w + gc)] = v;\n"
        "        }\n"
        "        if (gr < nH_h && gc < nL_w) {\n"
        "            float v = sm[(r_ev + 1u) * 73u + c_ev]; nf |= is_nf_f(v);\n"
        "            pout[ulong(nL_h + gr) * ulong(P.out_row_s) + ulong(gc)] = v;\n"
        "        }\n"
        "        if (gr < nH_h && gc < nH_w) {\n"
        "            float v = sm[(r_ev + 1u) * 73u + c_ev + 1u]; nf |= is_nf_f(v);\n"
        "            pout[ulong(nL_h + gr) * ulong(P.out_row_s) + ulong(nL_w + gc)] = v;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Fused Single-Pass 2D Inverse Tile (+ Optional Shrinkage) ----\n"
        "kernel void wav_idwt2d_tile_f32(device const float *in [[buffer(0)]],\n"
        "                                device float *out [[buffer(1)]],\n"
        "                                device const float *thr_buf [[buffer(2)]],\n"
        "                                device atomic_uint *zcnt_buf [[buffer(3)]],\n"
        "                                device atomic_uint *err [[buffer(4)]],\n"
        "                                constant P2D &P [[buffer(5)]],\n"
        "                                uint3 tg_id [[threadgroup_position_in_grid]],\n"
        "                                uint lid [[thread_index_in_threadgroup]],\n"
        "                                uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint z = P.z_start + tg_id.z;\n"
        "    if (z >= P.z_end) return;\n"
        "    const int nL_h = int((P.cur_h + 1u) >> 1u), nH_h = int(P.cur_h >> 1u);\n"
        "    const int nL_w = int((P.cur_w + 1u) >> 1u), nH_w = int(P.cur_w >> 1u);\n"
        "    const int h_odd = int(P.cur_h & 1u), w_odd = int(P.cur_w & 1u);\n"
        "    const int r0 = int(tg_id.y * 32u), c0 = int(tg_id.x * 64u);\n"
        "    const int rp0 = r0 >> 1, cp0 = c0 >> 1;\n"
        "    threadgroup float sm[40 * 73];\n"
        "    device const float *pin = in + ulong(z) * ulong(P.in_plane_s);\n"
        "    device float *pout = out + ulong(z) * ulong(P.out_plane_s);\n"
        "    const bool do_sh = (P.flags & 1u) != 0u;\n"
        "    const bool do_zc = (P.flags & 2u) != 0u;\n"
        "    const bool use_tb = (P.flags & 16u) != 0u;\n"
        "    const float t_ll = P.t_ll;\n"
        "    const float t_lh = use_tb ? thr_buf[P.sb_idx_base + 0u] : P.t_lh;\n"
        "    const float t_hl = use_tb ? thr_buf[P.sb_idx_base + 1u] : P.t_hl;\n"
        "    const float t_hh = use_tb ? thr_buf[P.sb_idx_base + 2u] : P.t_hh;\n"
        "    uint nf = 0u, zc = 0u;\n"
        "    for (uint idx = lid; idx < 20u * 36u; idx += 256u) {\n"
        "        uint m = idx / 36u, k = idx - m * 36u;\n"
        "        int gr = rp0 - 2 + int(m), gc = cp0 - 2 + int(k);\n"
        "        int rs = bnd_idx_s(gr, nL_h, h_odd, P.bnd);\n"
        "        int rd = bnd_idx_d(gr, nH_h, h_odd, P.bnd);\n"
        "        int cs = bnd_idx_s(gc, nL_w, w_odd, P.bnd);\n"
        "        int cd = bnd_idx_d(gc, nH_w, w_odd, P.bnd);\n"
        "        float v_ll = pin[ulong(rs) * ulong(P.in_row_s) + ulong(cs)];\n"
        "        float v_lh = pin[ulong(rs) * ulong(P.in_row_s) + ulong(nL_w + cd)];\n"
        "        float v_hl = pin[ulong(nL_h + rd) * ulong(P.in_row_s) + ulong(cs)];\n"
        "        float v_hh = pin[ulong(nL_h + rd) * ulong(P.in_row_s) + ulong(nL_w + cd)];\n"
        "        nf |= is_nf_f(v_ll) | is_nf_f(v_lh) | is_nf_f(v_hl) | is_nf_f(v_hh);\n"
        "        if (do_sh) {\n"
        "            const bool in_core = (m >= 2u && m < 18u && k >= 2u && k < 34u);\n"
        "            uint dummy = 0u;\n"
        "            if (t_ll > 0.0f) v_ll = apply_shrink_f(v_ll, t_ll, P.thresh_mode, dummy);\n"
        "            uint zl = 0u, zh = 0u, zhh = 0u;\n"
        "            v_lh = apply_shrink_f(v_lh, t_lh, P.thresh_mode, zl);\n"
        "            v_hl = apply_shrink_f(v_hl, t_hl, P.thresh_mode, zh);\n"
        "            v_hh = apply_shrink_f(v_hh, t_hh, P.thresh_mode, zhh);\n"
        "            if (do_zc && in_core) {\n"
        "                if (gr < nL_h && gc < nH_w) zc += zl;\n"
        "                if (gr < nH_h && gc < nL_w) zc += zh;\n"
        "                if (gr < nH_h && gc < nH_w) zc += zhh;\n"
        "            }\n"
        "        }\n"
        "        uint r_ev = 2u * m, c_ev = 2u * k;\n"
        "        sm[r_ev * 73u + c_ev] = v_ll;\n"
        "        sm[r_ev * 73u + c_ev + 1u] = v_lh;\n"
        "        sm[(r_ev + 1u) * 73u + c_ev] = v_hl;\n"
        "        sm[(r_ev + 1u) * 73u + c_ev + 1u] = v_hh;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (do_zc) {\n"
        "        uint sz = simd_sum(zc);\n"
        "        if (sgl == 0u && sz != 0u) {\n"
        "            atomic_fetch_add_explicit(zcnt_buf, sz, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    // Stage 1: Vertical inverse lifting on all 72 cols (tc = 0..71).\n"
        "    if (P.fam == 0u) {\n"
        "        for (uint idx = lid; idx < 16u * 72u; idx += 256u) {\n"
        "            uint m = idx / 72u, tc = idx - m * 72u;\n"
        "            uint gp = uint(rp0) + m;\n"
        "            uint r_ev = 4u + 2u * m;\n"
        "            float sv = sm[r_ev * 73u + tc], dv = sm[(r_ev + 1u) * 73u + tc];\n"
        "            if (gp < uint(nH_h)) {\n"
        "                sm[r_ev * 73u + tc] = (sv - dv) * W_HAAR_INV_SQRT2;\n"
        "                sm[(r_ev + 1u) * 73u + tc] = (sv + dv) * W_HAAR_INV_SQRT2;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else if (P.fam == 1u || P.fam == 2u) {\n"
        "        if (P.fam == 2u) {\n"
        "            for (uint idx = lid; idx < 20u * 72u; idx += 256u) {\n"
        "                uint m = idx / 72u, tc = idx - m * 72u;\n"
        "                sm[(2u * m) * 73u + tc] *= W_CDF97_KH;\n"
        "                sm[(2u * m + 1u) * 73u + tc] *= W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 19u * 72u; idx += 256u) {\n"
        "                uint m = (idx / 72u) + 1u, tc = idx - (m - 1u) * 72u;\n"
        "                uint r_ev = 2u * m;\n"
        "                sm[r_ev * 73u + tc] -= W_CDF97_DELTA * (sm[(r_ev - 1u) * 73u + tc] + sm[(r_ev + 1u) * 73u + tc]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 18u * 72u; idx += 256u) {\n"
        "                uint m = (idx / 72u) + 1u, tc = idx - (m - 1u) * 72u;\n"
        "                uint r_ev = 2u * m;\n"
        "                sm[(r_ev + 1u) * 73u + tc] -= W_CDF97_GAMMA * (sm[r_ev * 73u + tc] + sm[(r_ev + 2u) * 73u + tc]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        const float a = (P.fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b = (P.fam == 1u) ? W_CDF53_BETA  : W_CDF97_BETA;\n"
        "        for (uint idx = lid; idx < 17u * 72u; idx += 256u) {\n"
        "            uint m = (idx / 72u) + 2u, tc = idx - (m - 2u) * 72u;\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[r_ev * 73u + tc] -= b * (sm[(r_ev - 1u) * 73u + tc] + sm[(r_ev + 1u) * 73u + tc]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 16u * 72u; idx += 256u) {\n"
        "            uint m = (idx / 72u) + 2u, tc = idx - (m - 2u) * 72u;\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[(r_ev + 1u) * 73u + tc] -= a * (sm[r_ev * 73u + tc] + sm[(r_ev + 2u) * 73u + tc]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        for (uint idx = lid; idx < 20u * 72u; idx += 256u) {\n"
        "            uint m = idx / 72u, tc = idx - m * 72u;\n"
        "            sm[(2u * m) * 73u + tc] *= W_DB4_KH;\n"
        "            sm[(2u * m + 1u) * 73u + tc] *= W_DB4_KL;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 19u * 72u; idx += 256u) {\n"
        "            uint m = idx / 72u, tc = idx - m * 72u;\n"
        "            sm[(2u * m) * 73u + tc] += sm[(2u * m + 3u) * 73u + tc];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 18u * 72u; idx += 256u) {\n"
        "            uint m = (idx / 72u) + 1u, tc = idx - (m - 1u) * 72u;\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[(r_ev + 1u) * 73u + tc] += W_DB4_C1 * sm[r_ev * 73u + tc] + W_DB4_C2 * sm[(r_ev - 2u) * 73u + tc];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 16u * 72u; idx += 256u) {\n"
        "            uint m = (idx / 72u) + 2u, tc = idx - (m - 2u) * 72u;\n"
        "            uint r_ev = 2u * m;\n"
        "            sm[r_ev * 73u + tc] -= W_DB4_C0 * sm[(r_ev + 1u) * 73u + tc];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Stage 2: Horizontal inverse lifting on valid 32 rows (tr = 4..35).\n"
        "    if (P.fam == 0u) {\n"
        "        for (uint idx = lid; idx < 32u * 32u; idx += 256u) {\n"
        "            uint tr = 4u + (idx >> 5u), k = idx & 31u;\n"
        "            uint gp = uint(cp0) + k;\n"
        "            uint off = tr * 73u + 4u + 2u * k;\n"
        "            float sv = sm[off], dv = sm[off + 1u];\n"
        "            if (gp < uint(nH_w)) {\n"
        "                sm[off] = (sv - dv) * W_HAAR_INV_SQRT2;\n"
        "                sm[off + 1u] = (sv + dv) * W_HAAR_INV_SQRT2;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else if (P.fam == 1u || P.fam == 2u) {\n"
        "        if (P.fam == 2u) {\n"
        "            for (uint idx = lid; idx < 32u * 36u; idx += 256u) {\n"
        "                uint tr = 4u + (idx / 36u), k = idx % 36u;\n"
        "                uint off = tr * 73u + 2u * k;\n"
        "                sm[off] *= W_CDF97_KH;\n"
        "                sm[off + 1u] *= W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 32u * 35u; idx += 256u) {\n"
        "                uint tr = 4u + (idx / 35u), k = (idx % 35u) + 1u;\n"
        "                uint off = tr * 73u + 2u * k;\n"
        "                sm[off] -= W_CDF97_DELTA * (sm[off - 1u] + sm[off + 1u]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 32u * 34u; idx += 256u) {\n"
        "                uint tr = 4u + (idx / 34u), k = (idx % 34u) + 1u;\n"
        "                uint off = tr * 73u + 2u * k;\n"
        "                sm[off + 1u] -= W_CDF97_GAMMA * (sm[off] + sm[off + 2u]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        const float a = (P.fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b = (P.fam == 1u) ? W_CDF53_BETA  : W_CDF97_BETA;\n"
        "        for (uint idx = lid; idx < 32u * 33u; idx += 256u) {\n"
        "            uint tr = 4u + (idx / 33u), k = (idx % 33u) + 2u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off] -= b * (sm[off - 1u] + sm[off + 1u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 32u * 32u; idx += 256u) {\n"
        "            uint tr = 4u + (idx >> 5u), k = (idx & 31u) + 2u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off + 1u] -= a * (sm[off] + sm[off + 2u]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        for (uint idx = lid; idx < 32u * 36u; idx += 256u) {\n"
        "            uint tr = 4u + (idx / 36u), k = idx % 36u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off] *= W_DB4_KH;\n"
        "            sm[off + 1u] *= W_DB4_KL;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 32u * 35u; idx += 256u) {\n"
        "            uint tr = 4u + (idx / 35u), k = idx % 35u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off] += sm[off + 3u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 32u * 34u; idx += 256u) {\n"
        "            uint tr = 4u + (idx / 34u), k = (idx % 34u) + 1u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off + 1u] += W_DB4_C1 * sm[off] + W_DB4_C2 * sm[off - 2u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 32u * 32u; idx += 256u) {\n"
        "            uint tr = 4u + (idx >> 5u), k = (idx & 31u) + 2u;\n"
        "            uint off = tr * 73u + 2u * k;\n"
        "            sm[off] -= W_DB4_C0 * sm[off + 1u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Stage 3: Coalesced write of 32x64 tile.\n"
        "    for (uint idx = lid; idx < 32u * 64u; idx += 256u) {\n"
        "        uint r = idx >> 6u, c = idx & 63u;\n"
        "        uint gr = uint(r0) + r, gc = uint(c0) + c;\n"
        "        if (gr < P.cur_h && gc < P.cur_w) {\n"
        "            float v = sm[(4u + r) * 73u + (4u + c)];\n"
        "            nf |= is_nf_f(v);\n"
        "            pout[ulong(gr) * ulong(P.out_row_s) + ulong(gc)] = v;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Exact 2D Polyphase Row/Col Fallback (Small, Odd-PER, DB4+SYM) ----\n"
        "// 1 TG per row (cur_w <= 4096) or 1 thread per row/col for tiny/arbitrary sizes.\n"
        "kernel void wav_2d_row_poly_f32(device const float *in [[buffer(0)]],\n"
        "                                device float *out [[buffer(1)]],\n"
        "                                device atomic_uint *err [[buffer(2)]],\n"
        "                                constant P2D &P [[buffer(3)]],\n"
        "                                constant uint &is_inv [[buffer(4)]],\n"
        "                                uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                                uint lid [[thread_index_in_threadgroup]],\n"
        "                                uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint r = tg_id.x;\n"
        "    uint z = P.z_start + tg_id.y;\n"
        "    if (r >= P.cur_h || z >= P.z_end) return;\n"
        "    threadgroup float sm[4096];\n"
        "    const uint n = P.cur_w;\n"
        "    const uint nL = (n + 1u) >> 1u, nH = n >> 1u;\n"
        "    device const float *rin = in + ulong(z) * ulong(P.in_plane_s) + ulong(r) * ulong(P.in_row_s);\n"
        "    device float *rout = out + ulong(z) * ulong(P.out_plane_s) + ulong(r) * ulong(P.out_row_s);\n"
        "    uint nf = 0u;\n"
        "    if (is_inv == 0u) {\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            float v = rin[i]; nf |= is_nf_f(v);\n"
        "            if ((i & 1u) == 0u) sm[i >> 1u] = v;\n"
        "            else sm[nL + (i >> 1u)] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_lift1d_fwd(sm, sm + nL, nL, nH, P.fam, P.bnd, lid, 256u);\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            float v = sm[i]; nf |= is_nf_f(v);\n"
        "            rout[i] = v;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            float v = rin[i]; nf |= is_nf_f(v);\n"
        "            sm[i] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_lift1d_inv(sm, sm + nL, nL, nH, P.fam, P.bnd, lid, 256u);\n"
        "        for (uint k = lid; k < nH; k += 256u) {\n"
        "            float v0 = sm[k], v1 = sm[nL + k];\n"
        "            nf |= is_nf_f(v0) | is_nf_f(v1);\n"
        "            rout[2u * k] = v0;\n"
        "            rout[2u * k + 1u] = v1;\n"
        "        }\n"
        "        if (nL > nH && lid == 0u) {\n"
        "            float vl = sm[nH]; nf |= is_nf_f(vl);\n"
        "            rout[2u * nH] = vl;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_2d_col_poly_f32(device const float *in [[buffer(0)]],\n"
        "                                device float *out [[buffer(1)]],\n"
        "                                device atomic_uint *err [[buffer(2)]],\n"
        "                                constant P2D &P [[buffer(3)]],\n"
        "                                constant uint &is_inv [[buffer(4)]],\n"
        "                                uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                                uint lid [[thread_index_in_threadgroup]],\n"
        "                                uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint c = tg_id.x;\n"
        "    uint z = P.z_start + tg_id.y;\n"
        "    if (c >= P.cur_w || z >= P.z_end) return;\n"
        "    threadgroup float sm[4096];\n"
        "    const uint n = P.cur_h;\n"
        "    const uint nL = (n + 1u) >> 1u, nH = n >> 1u;\n"
        "    device const float *cin = in + ulong(z) * ulong(P.in_plane_s) + ulong(c);\n"
        "    device float *cout = out + ulong(z) * ulong(P.out_plane_s) + ulong(c);\n"
        "    uint nf = 0u;\n"
        "    if (is_inv == 0u) {\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            float v = cin[ulong(i) * ulong(P.in_row_s)]; nf |= is_nf_f(v);\n"
        "            if ((i & 1u) == 0u) sm[i >> 1u] = v;\n"
        "            else sm[nL + (i >> 1u)] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_lift1d_fwd(sm, sm + nL, nL, nH, P.fam, P.bnd, lid, 256u);\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            float v = sm[i]; nf |= is_nf_f(v);\n"
        "            cout[ulong(i) * ulong(P.out_row_s)] = v;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            float v = cin[ulong(i) * ulong(P.in_row_s)]; nf |= is_nf_f(v);\n"
        "            sm[i] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_lift1d_inv(sm, sm + nL, nL, nH, P.fam, P.bnd, lid, 256u);\n"
        "        for (uint k = lid; k < nH; k += 256u) {\n"
        "            float v0 = sm[k], v1 = sm[nL + k];\n"
        "            nf |= is_nf_f(v0) | is_nf_f(v1);\n"
        "            cout[ulong(2u * k) * ulong(P.out_row_s)] = v0;\n"
        "            cout[ulong(2u * k + 1u) * ulong(P.out_row_s)] = v1;\n"
        "        }\n"
        "        if (nL > nH && lid == 0u) {\n"
        "            float vl = sm[nH]; nf |= is_nf_f(vl);\n"
        "            cout[ulong(2u * nH) * ulong(P.out_row_s)] = vl;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Coalesced 3D Z-Pencil Tiled Forward & Inverse Lifting (32Z x 32X) ----\n"
        "kernel void wav_dwt3d_z_tile_f32(device const float *in [[buffer(0)]],\n"
        "                                 device float *out [[buffer(1)]],\n"
        "                                 device atomic_uint *err [[buffer(2)]],\n"
        "                                 constant P3DZ &P [[buffer(3)]],\n"
        "                                 uint3 tg_id [[threadgroup_position_in_grid]],\n"
        "                                 uint lid [[thread_index_in_threadgroup]],\n"
        "                                 uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint y = P.y_start + tg_id.y;\n"
        "    if (y >= P.y_end) return;\n"
        "    const int curD = int(P.cur_d);\n"
        "    const uint nL = (P.cur_d + 1u) >> 1u, nH = P.cur_d >> 1u;\n"
        "    const int z0 = int(tg_id.z * 32u);\n"
        "    const uint x0 = tg_id.x * 32u;\n"
        "    threadgroup float sm[40 * 33];\n"
        "    device const float *vin = in + ulong(P.b_idx) * ulong(P.vol_in_s) + ulong(y) * ulong(P.in_row_s);\n"
        "    device float *vout = out + ulong(P.b_idx) * ulong(P.vol_out_s) + ulong(y) * ulong(P.out_row_s);\n"
        "    uint nf = 0u;\n"
        "    for (uint idx = lid; idx < 40u * 32u; idx += 128u) {\n"
        "        uint tz = idx >> 5u, tx = idx & 31u;\n"
        "        uint gx = x0 + tx;\n"
        "        int gz = bnd_idx(z0 - 4 + int(tz), curD, P.bnd);\n"
        "        float v = (gx < P.cur_w) ? vin[ulong(gz) * ulong(P.in_plane_s) + ulong(gx)] : 0.0f;\n"
        "        nf |= is_nf_f(v);\n"
        "        sm[tz * 33u + tx] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.fam == 0u) {\n"
        "        for (uint idx = lid; idx < 16u * 32u; idx += 128u) {\n"
        "            uint m = idx >> 5u, tx = idx & 31u;\n"
        "            uint gp = (uint(z0) >> 1u) + m;\n"
        "            uint ze = 4u + 2u * m;\n"
        "            float x0v = sm[ze * 33u + tx], x1v = sm[(ze + 1u) * 33u + tx];\n"
        "            if (gp < nH) {\n"
        "                sm[ze * 33u + tx] = (x0v + x1v) * W_HAAR_INV_SQRT2;\n"
        "                sm[(ze + 1u) * 33u + tx] = (x1v - x0v) * W_HAAR_INV_SQRT2;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else if (P.fam == 1u || P.fam == 2u) {\n"
        "        const float a = (P.fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b = (P.fam == 1u) ? W_CDF53_BETA  : W_CDF97_BETA;\n"
        "        for (uint idx = lid; idx < 19u * 32u; idx += 128u) {\n"
        "            uint m = idx >> 5u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[(ze + 1u) * 33u + tx] += a * (sm[ze * 33u + tx] + sm[(ze + 2u) * 33u + tx]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 18u * 32u; idx += 128u) {\n"
        "            uint m = (idx >> 5u) + 1u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[ze * 33u + tx] += b * (sm[(ze - 1u) * 33u + tx] + sm[(ze + 1u) * 33u + tx]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (P.fam == 2u) {\n"
        "            for (uint idx = lid; idx < 17u * 32u; idx += 128u) {\n"
        "                uint m = (idx >> 5u) + 1u, tx = idx & 31u, ze = 2u * m;\n"
        "                sm[(ze + 1u) * 33u + tx] += W_CDF97_GAMMA * (sm[ze * 33u + tx] + sm[(ze + 2u) * 33u + tx]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 16u * 32u; idx += 128u) {\n"
        "                uint m = (idx >> 5u) + 2u, tx = idx & 31u, ze = 2u * m;\n"
        "                sm[ze * 33u + tx] = (sm[ze * 33u + tx] + W_CDF97_DELTA * (sm[(ze - 1u) * 33u + tx] + sm[(ze + 1u) * 33u + tx])) * W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 16u * 32u; idx += 128u) {\n"
        "                uint m = (idx >> 5u) + 2u, tx = idx & 31u, ze = 2u * m;\n"
        "                sm[(ze + 1u) * 33u + tx] *= W_CDF97_KH;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint idx = lid; idx < 20u * 32u; idx += 128u) {\n"
        "            uint m = idx >> 5u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[ze * 33u + tx] += W_DB4_C0 * sm[(ze + 1u) * 33u + tx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 19u * 32u; idx += 128u) {\n"
        "            uint m = (idx >> 5u) + 1u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[(ze + 1u) * 33u + tx] -= W_DB4_C1 * sm[ze * 33u + tx] + W_DB4_C2 * sm[(ze - 2u) * 33u + tx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 18u * 32u; idx += 128u) {\n"
        "            uint m = (idx >> 5u) + 1u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[ze * 33u + tx] -= sm[(ze + 3u) * 33u + tx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 16u * 32u; idx += 128u) {\n"
        "            uint m = (idx >> 5u) + 2u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[ze * 33u + tx] *= W_DB4_KL;\n"
        "            sm[(ze + 1u) * 33u + tx] *= W_DB4_KH;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    const uint zp0 = uint(z0) >> 1u;\n"
        "    for (uint idx = lid; idx < 16u * 32u; idx += 128u) {\n"
        "        uint m = idx >> 5u, tx = idx & 31u;\n"
        "        uint gx = x0 + tx;\n"
        "        if (gx >= P.cur_w) continue;\n"
        "        uint gz = zp0 + m;\n"
        "        uint ze = 4u + 2u * m;\n"
        "        if (gz < nL) {\n"
        "            float sv = sm[ze * 33u + tx]; nf |= is_nf_f(sv);\n"
        "            vout[ulong(gz) * ulong(P.out_plane_s) + ulong(gx)] = sv;\n"
        "        }\n"
        "        if (gz < nH) {\n"
        "            float dv = sm[(ze + 1u) * 33u + tx]; nf |= is_nf_f(dv);\n"
        "            vout[ulong(nL + gz) * ulong(P.out_plane_s) + ulong(gx)] = dv;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_idwt3d_z_tile_f32(device const float *in [[buffer(0)]],\n"
        "                                  device float *out [[buffer(1)]],\n"
        "                                  device atomic_uint *err [[buffer(2)]],\n"
        "                                  constant P3DZ &P [[buffer(3)]],\n"
        "                                  uint3 tg_id [[threadgroup_position_in_grid]],\n"
        "                                  uint lid [[thread_index_in_threadgroup]],\n"
        "                                  uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint y = P.y_start + tg_id.y;\n"
        "    if (y >= P.y_end) return;\n"
        "    const int nL = int((P.cur_d + 1u) >> 1u), nH = int(P.cur_d >> 1u);\n"
        "    const int d_odd = int(P.cur_d & 1u);\n"
        "    const int z0 = int(tg_id.z * 32u), zp0 = z0 >> 1;\n"
        "    const uint x0 = tg_id.x * 32u;\n"
        "    threadgroup float sm[40 * 33];\n"
        "    device const float *vin = in + ulong(P.b_idx) * ulong(P.vol_in_s) + ulong(y) * ulong(P.in_row_s);\n"
        "    device float *vout = out + ulong(P.b_idx) * ulong(P.vol_out_s) + ulong(y) * ulong(P.out_row_s);\n"
        "    uint nf = 0u;\n"
        "    for (uint idx = lid; idx < 20u * 32u; idx += 128u) {\n"
        "        uint m = idx >> 5u, tx = idx & 31u;\n"
        "        uint gx = x0 + tx;\n"
        "        int gz = zp0 - 2 + int(m);\n"
        "        int zs = bnd_idx_s(gz, nL, d_odd, P.bnd);\n"
        "        int zd = bnd_idx_d(gz, nH, d_odd, P.bnd);\n"
        "        float sv = (gx < P.cur_w) ? vin[ulong(zs) * ulong(P.in_plane_s) + ulong(gx)] : 0.0f;\n"
        "        float dv = (gx < P.cur_w) ? vin[ulong(nL + zd) * ulong(P.in_plane_s) + ulong(gx)] : 0.0f;\n"
        "        nf |= is_nf_f(sv) | is_nf_f(dv);\n"
        "        sm[(2u * m) * 33u + tx] = sv;\n"
        "        sm[(2u * m + 1u) * 33u + tx] = dv;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.fam == 0u) {\n"
        "        for (uint idx = lid; idx < 16u * 32u; idx += 128u) {\n"
        "            uint m = idx >> 5u, tx = idx & 31u;\n"
        "            uint gp = uint(zp0) + m, ze = 4u + 2u * m;\n"
        "            float sv = sm[ze * 33u + tx], dv = sm[(ze + 1u) * 33u + tx];\n"
        "            if (gp < uint(nH)) {\n"
        "                sm[ze * 33u + tx] = (sv - dv) * W_HAAR_INV_SQRT2;\n"
        "                sm[(ze + 1u) * 33u + tx] = (sv + dv) * W_HAAR_INV_SQRT2;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else if (P.fam == 1u || P.fam == 2u) {\n"
        "        if (P.fam == 2u) {\n"
        "            for (uint idx = lid; idx < 20u * 32u; idx += 128u) {\n"
        "                uint m = idx >> 5u, tx = idx & 31u;\n"
        "                sm[(2u * m) * 33u + tx] *= W_CDF97_KH;\n"
        "                sm[(2u * m + 1u) * 33u + tx] *= W_CDF97_KL;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 19u * 32u; idx += 128u) {\n"
        "                uint m = (idx >> 5u) + 1u, tx = idx & 31u, ze = 2u * m;\n"
        "                sm[ze * 33u + tx] -= W_CDF97_DELTA * (sm[(ze - 1u) * 33u + tx] + sm[(ze + 1u) * 33u + tx]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = lid; idx < 18u * 32u; idx += 128u) {\n"
        "                uint m = (idx >> 5u) + 1u, tx = idx & 31u, ze = 2u * m;\n"
        "                sm[(ze + 1u) * 33u + tx] -= W_CDF97_GAMMA * (sm[ze * 33u + tx] + sm[(ze + 2u) * 33u + tx]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        const float a = (P.fam == 1u) ? W_CDF53_ALPHA : W_CDF97_ALPHA;\n"
        "        const float b = (P.fam == 1u) ? W_CDF53_BETA  : W_CDF97_BETA;\n"
        "        for (uint idx = lid; idx < 17u * 32u; idx += 128u) {\n"
        "            uint m = (idx >> 5u) + 2u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[ze * 33u + tx] -= b * (sm[(ze - 1u) * 33u + tx] + sm[(ze + 1u) * 33u + tx]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 16u * 32u; idx += 128u) {\n"
        "            uint m = (idx >> 5u) + 2u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[(ze + 1u) * 33u + tx] -= a * (sm[ze * 33u + tx] + sm[(ze + 2u) * 33u + tx]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        for (uint idx = lid; idx < 20u * 32u; idx += 128u) {\n"
        "            uint m = idx >> 5u, tx = idx & 31u;\n"
        "            sm[(2u * m) * 33u + tx] *= W_DB4_KH;\n"
        "            sm[(2u * m + 1u) * 33u + tx] *= W_DB4_KL;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 19u * 32u; idx += 128u) {\n"
        "            uint m = idx >> 5u, tx = idx & 31u;\n"
        "            sm[(2u * m) * 33u + tx] += sm[(2u * m + 3u) * 33u + tx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 18u * 32u; idx += 128u) {\n"
        "            uint m = (idx >> 5u) + 1u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[(ze + 1u) * 33u + tx] += W_DB4_C1 * sm[ze * 33u + tx] + W_DB4_C2 * sm[(ze - 2u) * 33u + tx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = lid; idx < 16u * 32u; idx += 128u) {\n"
        "            uint m = (idx >> 5u) + 2u, tx = idx & 31u, ze = 2u * m;\n"
        "            sm[ze * 33u + tx] -= W_DB4_C0 * sm[(ze + 1u) * 33u + tx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint idx = lid; idx < 32u * 32u; idx += 128u) {\n"
        "        uint tz = idx >> 5u, tx = idx & 31u;\n"
        "        uint gz = uint(z0) + tz, gx = x0 + tx;\n"
        "        if (gz < P.cur_d && gx < P.cur_w) {\n"
        "            float v = sm[(4u + tz) * 33u + tx]; nf |= is_nf_f(v);\n"
        "            vout[ulong(gz) * ulong(P.out_plane_s) + ulong(gx)] = v;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Exact 3D Z-Pencil Polyphase Fallback (Small, Odd-PER, DB4+SYM) ----\n"
        "kernel void wav_3d_z_poly_f32(device const float *in [[buffer(0)]],\n"
        "                              device float *out [[buffer(1)]],\n"
        "                              device atomic_uint *err [[buffer(2)]],\n"
        "                              constant P3DZ &P [[buffer(3)]],\n"
        "                              constant uint &is_inv [[buffer(4)]],\n"
        "                              uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                              uint lid [[thread_index_in_threadgroup]],\n"
        "                              uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint x = tg_id.x;\n"
        "    uint y = P.y_start + tg_id.y;\n"
        "    if (x >= P.cur_w || y >= P.y_end) return;\n"
        "    threadgroup float sm[2048];\n"
        "    const uint n = P.cur_d, nL = (n + 1u) >> 1u, nH = n >> 1u;\n"
        "    device const float *vin = in + ulong(P.b_idx) * ulong(P.vol_in_s) + ulong(y) * ulong(P.in_row_s) + ulong(x);\n"
        "    device float *vout = out + ulong(P.b_idx) * ulong(P.vol_out_s) + ulong(y) * ulong(P.out_row_s) + ulong(x);\n"
        "    uint nf = 0u;\n"
        "    if (is_inv == 0u) {\n"
        "        for (uint i = lid; i < n; i += 128u) {\n"
        "            float v = vin[ulong(i) * ulong(P.in_plane_s)]; nf |= is_nf_f(v);\n"
        "            if ((i & 1u) == 0u) sm[i >> 1u] = v;\n"
        "            else sm[nL + (i >> 1u)] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_lift1d_fwd(sm, sm + nL, nL, nH, P.fam, P.bnd, lid, 128u);\n"
        "        for (uint i = lid; i < n; i += 128u) {\n"
        "            float v = sm[i]; nf |= is_nf_f(v);\n"
        "            vout[ulong(i) * ulong(P.out_plane_s)] = v;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = lid; i < n; i += 128u) {\n"
        "            float v = vin[ulong(i) * ulong(P.in_plane_s)]; nf |= is_nf_f(v);\n"
        "            sm[i] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_lift1d_inv(sm, sm + nL, nL, nH, P.fam, P.bnd, lid, 128u);\n"
        "        for (uint k = lid; k < nH; k += 128u) {\n"
        "            float v0 = sm[k], v1 = sm[nL + k];\n"
        "            nf |= is_nf_f(v0) | is_nf_f(v1);\n"
        "            vout[ulong(2u * k) * ulong(P.out_plane_s)] = v0;\n"
        "            vout[ulong(2u * k + 1u) * ulong(P.out_plane_s)] = v1;\n"
        "        }\n"
        "        if (nL > nH && lid == 0u) {\n"
        "            float vl = sm[nH]; nf |= is_nf_f(vl);\n"
        "            vout[ulong(2u * nH) * ulong(P.out_plane_s)] = vl;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf != 0u) && sgl == 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n";

    static const char src_part3[] =
        "// ---- Single-CB Exact 3-Pass Radix-Select MAD + Bayes/SureShrink ----\n"
        "kernel void wav_denoise_init(device DenoiseState *st [[buffer(0)]],\n"
        "                             constant PDenoise &P [[buffer(1)]]) {\n"
        "    st->pref_lo = 0u; st->pref_hi = 0u;\n"
        "    st->rem_lo = 0ull; st->rem_hi = 0ull;\n"
        "    st->sigma = (P.rule == 0u) ? 0.0f : P.sigma_override;\n"
        "    st->mean_thr = 0.0f;\n"
        "    st->zero_count = 0u;\n"
        "    st->total_detail = P.total_detail;\n"
        "    for (uint i = 0u; i < 60u; i++) st->thr_table[i] = P.fixed_thr;\n"
        "}\n"
        "\n"
        "kernel void wav_hh1_hist0(device const float *plane [[buffer(0)]],\n"
        "                          device atomic_uint *g_hist [[buffer(1)]],\n"
        "                          constant PDenoise &P [[buffer(2)]],\n"
        "                          uint tid_g [[threadgroup_position_in_grid]],\n"
        "                          uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup atomic_uint th[2048];\n"
        "    for (uint i = lid; i < 2048u; i += 256u) {\n"
        "        atomic_store_explicit(&th[i], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint r0 = (P.height + 1u) >> 1u, c0 = (P.width + 1u) >> 1u;\n"
        "    const uint hh_h = P.height >> 1u, hh_w = P.width >> 1u;\n"
        "    const ulong n = ulong(hh_h) * ulong(hh_w);\n"
        "    const ulong stride = ulong(P.n_groups) * 256ull;\n"
        "    device const float *base = plane + ulong(P.b_idx) * ulong(P.height) * ulong(P.width);\n"
        "    for (ulong idx = ulong(tid_g) * 256ull + ulong(lid); idx < n; idx += stride) {\n"
        "        uint r = uint(idx / ulong(hh_w));\n"
        "        uint c = uint(idx - ulong(r) * ulong(hh_w));\n"
        "        uint u = as_type<uint>(base[ulong(r0 + r) * ulong(P.width) + ulong(c0 + c)]) & 0x7FFFFFFFu;\n"
        "        atomic_fetch_add_explicit(&th[u >> 20u], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = lid; i < 2048u; i += 256u) {\n"
        "        uint v = atomic_load_explicit(&th[i], memory_order_relaxed);\n"
        "        if (v != 0u) atomic_fetch_add_explicit(&g_hist[i], v, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_hh1_scan0(device const uint *g_hist [[buffer(0)]],\n"
        "                          device DenoiseState *st [[buffer(1)]],\n"
        "                          constant PDenoise &P [[buffer(2)]]) {\n"
        "    const ulong n = ulong(P.height >> 1u) * ulong(P.width >> 1u);\n"
        "    if (n == 0ull) { st->sigma = 0.0f; return; }\n"
        "    const ulong k_lo = (n - 1ull) >> 1u;\n"
        "    const ulong k_hi = n >> 1u;\n"
        "    ulong acc = 0ull;\n"
        "    bool fl = false, fh = false;\n"
        "    for (uint b = 0u; b < 2048u; b++) {\n"
        "        ulong nxt = acc + ulong(g_hist[b]);\n"
        "        if (!fl && nxt > k_lo) { st->pref_lo = b << 20u; st->rem_lo = k_lo - acc; fl = true; }\n"
        "        if (!fh && nxt > k_hi) { st->pref_hi = b << 20u; st->rem_hi = k_hi - acc; fh = true; break; }\n"
        "        acc = nxt;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_hh1_hist12(device const float *plane [[buffer(0)]],\n"
        "                           device const DenoiseState *st [[buffer(1)]],\n"
        "                           device atomic_uint *g_hist [[buffer(2)]],\n"
        "                           constant PDenoise &P [[buffer(3)]],\n"
        "                           constant uint &pass [[buffer(4)]],\n"
        "                           uint tid_g [[threadgroup_position_in_grid]],\n"
        "                           uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup atomic_uint th[2048];\n"
        "    for (uint i = lid; i < 2048u; i += 256u) {\n"
        "        atomic_store_explicit(&th[i], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint pl = st->pref_lo, ph = st->pref_hi;\n"
        "    const bool same = (pl == ph);\n"
        "    const uint mask = (pass == 1u) ? 0x7FF00000u : 0x7FFFFC00u;\n"
        "    const uint sh = (pass == 1u) ? 10u : 0u;\n"
        "    const uint r0 = (P.height + 1u) >> 1u, c0 = (P.width + 1u) >> 1u;\n"
        "    const uint hh_h = P.height >> 1u, hh_w = P.width >> 1u;\n"
        "    const ulong n = ulong(hh_h) * ulong(hh_w);\n"
        "    const ulong stride = ulong(P.n_groups) * 256ull;\n"
        "    device const float *base = plane + ulong(P.b_idx) * ulong(P.height) * ulong(P.width);\n"
        "    for (ulong idx = ulong(tid_g) * 256ull + ulong(lid); idx < n; idx += stride) {\n"
        "        uint r = uint(idx / ulong(hh_w));\n"
        "        uint c = uint(idx - ulong(r) * ulong(hh_w));\n"
        "        uint u = as_type<uint>(base[ulong(r0 + r) * ulong(P.width) + ulong(c0 + c)]) & 0x7FFFFFFFu;\n"
        "        uint pm = u & mask;\n"
        "        if (pm == pl) atomic_fetch_add_explicit(&th[(u >> sh) & 1023u], 1u, memory_order_relaxed);\n"
        "        if (!same && pm == ph) atomic_fetch_add_explicit(&th[1024u + ((u >> sh) & 1023u)], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint lim = same ? 1024u : 2048u;\n"
        "    for (uint i = lid; i < lim; i += 256u) {\n"
        "        uint v = atomic_load_explicit(&th[i], memory_order_relaxed);\n"
        "        if (v != 0u) atomic_fetch_add_explicit(&g_hist[i], v, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_hh1_scan12(device const uint *g_hist [[buffer(0)]],\n"
        "                           device DenoiseState *st [[buffer(1)]],\n"
        "                           constant uint &pass [[buffer(2)]]) {\n"
        "    const uint sh = (pass == 1u) ? 10u : 0u;\n"
        "    const bool same = (st->pref_lo == st->pref_hi);\n"
        "    ulong acc = 0ull;\n"
        "    uint vlo = st->pref_lo, vhi = st->pref_hi;\n"
        "    for (uint b = 0u; b < 1024u; b++) {\n"
        "        ulong nxt = acc + ulong(g_hist[b]);\n"
        "        if (nxt > st->rem_lo) { vlo |= (b << sh); st->rem_lo -= acc; break; }\n"
        "        acc = nxt;\n"
        "    }\n"
        "    acc = 0ull;\n"
        "    const uint off = same ? 0u : 1024u;\n"
        "    for (uint b = 0u; b < 1024u; b++) {\n"
        "        ulong nxt = acc + ulong(g_hist[off + b]);\n"
        "        if (nxt > st->rem_hi) { vhi |= (b << sh); st->rem_hi -= acc; break; }\n"
        "        acc = nxt;\n"
        "    }\n"
        "    st->pref_lo = vlo; st->pref_hi = vhi;\n"
        "    if (pass == 2u) {\n"
        "        float med = 0.5f * (as_type<float>(vlo) + as_type<float>(vhi));\n"
        "        float sig = med / W_MAD_CONST;\n"
        "        if (!isfinite(sig) || (sig > 0.0f && (!isfinite(sig * sig) || !isfinite(1.0f / sig)))) {\n"
        "            st->err_flags |= 2u;\n"
        "            st->sigma = 0.0f;\n"
        "        } else {\n"
        "            st->sigma = sig;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_denoise_set_visu(device DenoiseState *st [[buffer(0)]],\n"
        "                                 constant PDenoise &P [[buffer(1)]]) {\n"
        "    float sig = st->sigma;\n"
        "    float hw = float(P.height) * float(P.width);\n"
        "    float thr = (P.rule == 0u) ? P.fixed_thr : (sig * sqrt(2.0f * log(hw)));\n"
        "    if (!isfinite(thr)) { st->err_flags |= 2u; thr = 0.0f; }\n"
        "    uint n_sb = P.levels * 3u;\n"
        "    for (uint i = 0u; i < n_sb; i++) st->thr_table[i] = thr;\n"
        "    st->mean_thr = thr;\n"
        "}\n"
        "\n"
        "// Subband variance reduction for BayesShrink / SureShrink.\n"
        "kernel void wav_sb_var_part(device const float *plane [[buffer(0)]],\n"
        "                            device float2 *part [[buffer(1)]],\n"
        "                            constant PDenoise &P [[buffer(2)]],\n"
        "                            uint tid_g [[threadgroup_position_in_grid]],\n"
        "                            uint lid [[thread_index_in_threadgroup]],\n"
        "                            uint sgl [[thread_index_in_simdgroup]],\n"
        "                            uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint rh = P.r1 - P.r0, rw = P.c1 - P.c0;\n"
        "    const ulong n = ulong(rh) * ulong(rw);\n"
        "    const ulong stride = ulong(P.n_groups) * WAV_RED_TG;\n"
        "    device const float *base = plane + ulong(P.b_idx) * ulong(P.height) * ulong(P.width);\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (ulong idx = ulong(tid_g) * WAV_RED_TG + ulong(lid); idx < n; idx += stride) {\n"
        "        uint r = uint(idx / ulong(rw));\n"
        "        uint c = uint(idx - ulong(r) * ulong(rw));\n"
        "        float v = base[ulong(P.r0 + r) * ulong(P.width) + ulong(P.c0 + c)];\n"
        "        if (isfinite(v)) acc = df_add_f(acc, v * v);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f, 0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) part[tid_g] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_sb_bayes_fin(device const float2 *part [[buffer(0)]],\n"
        "                             device DenoiseState *st [[buffer(1)]],\n"
        "                             constant PDenoise &P [[buffer(2)]],\n"
        "                             uint lid [[thread_index_in_threadgroup]],\n"
        "                             uint sgl [[thread_index_in_simdgroup]],\n"
        "                             uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = lid; i < P.n_groups; i += WAV_RED_TG) acc = df_add(acc, part[i]);\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f, 0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            float sig = st->sigma;\n"
        "            uint n_sb = (P.r1 - P.r0) * (P.c1 - P.c0);\n"
        "            float thr = 0.0f;\n"
        "            if (sig > 0.0f && n_sb > 0u) {\n"
        "                float var_y = df_div_u32(v, n_sb);\n"
        "                float sig2 = sig * sig;\n"
        "                float vx = var_y - sig2;\n"
        "                if (vx <= 0.0f) {\n"
        "                    thr = 3.402823466e38f;\n"
        "                } else {\n"
        "                    float sx = sqrt(vx);\n"
        "                    thr = (sx <= 1e-12f * sig) ? 3.402823466e38f : (sig2 / sx);\n"
        "                }\n"
        "            }\n"
        "            st->thr_table[P.sb_idx] = thr;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_sb_sure_hist(device const float *plane [[buffer(0)]],\n"
        "                             device const DenoiseState *st [[buffer(1)]],\n"
        "                             device atomic_uint *g_cnt [[buffer(2)]],\n"
        "                             device float2 *g_s2_part [[buffer(3)]],\n"
        "                             device float2 *g_tot_part [[buffer(4)]],\n"
        "                             constant PDenoise &P [[buffer(5)]],\n"
        "                             uint tid_g [[threadgroup_position_in_grid]],\n"
        "                             uint lid [[thread_index_in_threadgroup]],\n"
        "                             uint sgl [[thread_index_in_simdgroup]],\n"
        "                             uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup atomic_uint tc[256];\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    atomic_store_explicit(&tc[lid], 0u, memory_order_relaxed);\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float sig = st->sigma;\n"
        "    const uint rh = P.r1 - P.r0, rw = P.c1 - P.c0;\n"
        "    const uint n_sb = rh * rw;\n"
        "    const float t_u = (n_sb >= 2u) ? sqrt(2.0f * log(float(n_sb))) : 0.0f;\n"
        "    const float inv_sig = (sig > 0.0f) ? (1.0f / sig) : 0.0f;\n"
        "    const float inv_tu_256 = (t_u > 0.0f) ? (256.0f / t_u) : 0.0f;\n"
        "    device const float *base = plane + ulong(P.b_idx) * ulong(P.height) * ulong(P.width);\n"
        "    const ulong stride = ulong(P.n_groups) * 256ull;\n"
        "    float2 tot_u2 = float2(0.0f, 0.0f);\n"
        "    for (ulong idx = ulong(tid_g) * 256ull + ulong(lid); idx < ulong(n_sb); idx += stride) {\n"
        "        uint r = uint(idx / ulong(rw));\n"
        "        uint c = uint(idx - ulong(r) * ulong(rw));\n"
        "        float v = base[ulong(P.r0 + r) * ulong(P.width) + ulong(P.c0 + c)];\n"
        "        float u = isfinite(v) ? (fabs(v) * inv_sig) : 0.0f;\n"
        "        float u2 = u * u;\n"
        "        tot_u2 = df_add_f(tot_u2, u2);\n"
        "        if (sig > 0.0f && t_u > 0.0f && u < t_u) {\n"
        "            uint b = uint(clamp(floor(u * inv_tu_256), 0.0f, 255.0f));\n"
        "            atomic_fetch_add_explicit(&tc[b], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cval = atomic_load_explicit(&tc[lid], memory_order_relaxed);\n"
        "    if (cval != 0u) atomic_fetch_add_explicit(&g_cnt[lid], cval, memory_order_relaxed);\n"
        "    // Approximate bin sum2 using exact bin midpoint? No, compute exact per-bin sum via 2nd fast loop or exact bin sum!\n"
        "    // Actually: each bin b has [b/256*t_u, (b+1)/256*t_u); let's compute EXACT bin u^2 sum cleanly via atomic float CAS in TG!\n"
        "    tot_u2 = df_simd_sum(tot_u2);\n"
        "    if (sgl == 0u) sg_buf[sgid] = tot_u2;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f, 0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) g_tot_part[tid_g] = v;\n"
        "    }\n"
        "    (void)g_s2_part;\n"
        "}\n"
        "\n"
        "// Exact atomic float add helper in TG SRAM for exact SureShrink bin sum(u^2).\n"
        "static inline void tg_atomic_add_f(threadgroup atomic_uint *addr, float val) {\n"
        "    uint expected = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float nxt = as_type<float>(expected) + val;\n"
        "        if (atomic_compare_exchange_weak_explicit(\n"
        "                addr, &expected, as_type<uint>(nxt),\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "kernel void wav_sb_sure_s2(device const float *plane [[buffer(0)]],\n"
        "                           device const DenoiseState *st [[buffer(1)]],\n"
        "                           device float *g_s2_part [[buffer(2)]],\n"
        "                           constant PDenoise &P [[buffer(3)]],\n"
        "                           uint tid_g [[threadgroup_position_in_grid]],\n"
        "                           uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup atomic_uint ts2[256];\n"
        "    atomic_store_explicit(&ts2[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float sig = st->sigma;\n"
        "    const uint rh = P.r1 - P.r0, rw = P.c1 - P.c0;\n"
        "    const uint n_sb = rh * rw;\n"
        "    const float t_u = (n_sb >= 2u) ? sqrt(2.0f * log(float(n_sb))) : 0.0f;\n"
        "    const float inv_sig = (sig > 0.0f) ? (1.0f / sig) : 0.0f;\n"
        "    const float inv_tu_256 = (t_u > 0.0f) ? (256.0f / t_u) : 0.0f;\n"
        "    device const float *base = plane + ulong(P.b_idx) * ulong(P.height) * ulong(P.width);\n"
        "    const ulong stride = ulong(P.n_groups) * 256ull;\n"
        "    for (ulong idx = ulong(tid_g) * 256ull + ulong(lid); idx < ulong(n_sb); idx += stride) {\n"
        "        uint r = uint(idx / ulong(rw));\n"
        "        uint c = uint(idx - ulong(r) * ulong(rw));\n"
        "        float v = base[ulong(P.r0 + r) * ulong(P.width) + ulong(P.c0 + c)];\n"
        "        float u = isfinite(v) ? (fabs(v) * inv_sig) : 0.0f;\n"
        "        if (sig > 0.0f && t_u > 0.0f && u < t_u) {\n"
        "            uint b = uint(clamp(floor(u * inv_tu_256), 0.0f, 255.0f));\n"
        "            tg_atomic_add_f(&ts2[b], u * u);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    g_s2_part[tid_g * 256u + lid] = as_type<float>(atomic_load_explicit(&ts2[lid], memory_order_relaxed));\n"
        "}\n"
        "\n"
        "kernel void wav_sb_sure_fin(device const uint *g_cnt [[buffer(0)]],\n"
        "                            device const float *g_s2_part [[buffer(1)]],\n"
        "                            device const float2 *g_tot_part [[buffer(2)]],\n"
        "                            device DenoiseState *st [[buffer(3)]],\n"
        "                            constant PDenoise &P [[buffer(4)]],\n"
        "                            uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float bin_s2[256];\n"
        "    float2 s2_acc = float2(0.0f, 0.0f);\n"
        "    for (uint g = 0u; g < P.n_groups; g++) {\n"
        "        s2_acc = df_add_f(s2_acc, g_s2_part[g * 256u + lid]);\n"
        "    }\n"
        "    bin_s2[lid] = s2_acc.x + s2_acc.y;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        const float sig = st->sigma;\n"
        "        const uint n_sb = (P.r1 - P.r0) * (P.c1 - P.c0);\n"
        "        if (sig <= 0.0f || n_sb < 2u) { st->thr_table[P.sb_idx] = 0.0f; return; }\n"
        "        float2 tot = float2(0.0f, 0.0f);\n"
        "        for (uint g = 0u; g < P.n_groups; g++) tot = df_add(tot, g_tot_part[g]);\n"
        "        const float t_u = sqrt(2.0f * log(float(n_sb)));\n"
        "        const float s2 = df_div_u32(tot, n_sb) - 1.0f;\n"
        "        const float lg2 = log2(float(n_sb));\n"
        "        const float crit = (lg2 * sqrt(lg2)) / sqrt(float(n_sb));\n"
        "        if (s2 <= crit || t_u <= 0.0f) {\n"
        "            st->thr_table[P.sb_idx] = sig * t_u;\n"
        "            return;\n"
        "        }\n"
        "        float2 fn = df_from_u32(n_sb);\n"
        "        float best_risk = fn.x + fn.y;\n"
        "        uint best_k = 0u;\n"
        "        uint cum_c = 0u;\n"
        "        float2 cum_s2 = float2(0.0f, 0.0f);\n"
        "        for (uint k = 1u; k <= 256u; k++) {\n"
        "            cum_c += g_cnt[k - 1u];\n"
        "            cum_s2 = df_add_f(cum_s2, bin_s2[k - 1u]);\n"
        "            float tk = (float(k) * (1.0f / 256.0f)) * t_u;\n"
        "            float2 rem_f = df_from_u32(n_sb - cum_c);\n"
        "            float2 c_f = df_from_u32(cum_c);\n"
        "            float risk = (fn.x + fn.y) - 2.0f * (c_f.x + c_f.y) +\n"
        "                         (cum_s2.x + cum_s2.y) + (rem_f.x + rem_f.y) * (tk * tk);\n"
        "            if (risk < best_risk) { best_risk = risk; best_k = k; }\n"
        "        }\n"
        "        st->thr_table[P.sb_idx] = sig * (float(best_k) * (1.0f / 256.0f)) * t_u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Apply thresholding explicitly when polyphase IDWT fallback is used.\n"
        "kernel void wav_apply_shrink_rect(device float *plane [[buffer(0)]],\n"
        "                                  device const DenoiseState *st [[buffer(1)]],\n"
        "                                  device atomic_uint *zcnt_buf [[buffer(2)]],\n"
        "                                  constant PDenoise &P [[buffer(3)]],\n"
        "                                  uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint r = P.r0 + gid.y, c = P.c0 + gid.x;\n"
        "    if (r >= P.r1 || c >= P.c1) return;\n"
        "    device float *base = plane + ulong(P.b_idx) * ulong(P.height) * ulong(P.width);\n"
        "    float thr = st->thr_table[P.sb_idx];\n"
        "    uint zc = 0u;\n"
        "    base[ulong(r) * ulong(P.width) + ulong(c)] =\n"
        "        apply_shrink_f(base[ulong(r) * ulong(P.width) + ulong(c)], thr, P.thresh_mode, zc);\n"
        "    if (zc != 0u) atomic_fetch_add_explicit(zcnt_buf, 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void wav_denoise_acc_batch(device DenoiseState *st [[buffer(0)]],\n"
        "                                  constant PDenoise &P [[buffer(1)]]) {\n"
        "    uint n_sb = P.levels * 3u;\n"
        "    float tsum = 0.0f;\n"
        "    uint tcnt = 0u;\n"
        "    for (uint i = 0u; i < n_sb; i++) {\n"
        "        float t = st->thr_table[i];\n"
        "        if (isfinite(t) && t < 3.402823466e38f) { tsum += t; tcnt++; }\n"
        "    }\n"
        "    float mthr = (tcnt > 0u) ? (tsum / float(tcnt)) : 0.0f;\n"
        "    float2 zf_n = df_from_u32(st->zero_count);\n"
        "    float zfrac = (P.total_detail > 0u) ? df_div_u32(zf_n, P.total_detail) : 0.0f;\n"
        "    st->acc_sigma += st->sigma;\n"
        "    st->acc_thr += mthr;\n"
        "    st->acc_zfrac += zfrac;\n"
        "}\n"
        "\n"
        "kernel void wav_denoise_summary(device const DenoiseState *st [[buffer(0)]],\n"
        "                                device float *summary_out [[buffer(1)]],\n"
        "                                constant uint &batch [[buffer(2)]]) {\n"
        "    uint ef = st->err_flags;\n"
        "    float inv_b = 1.0f / float(batch);\n"
        "    float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "    summary_out[0] = (ef == 0u) ? (st->acc_sigma * inv_b) : 0.0f;\n"
        "    summary_out[1] = (ef == 0u) ? (st->acc_thr * inv_b) : 0.0f;\n"
        "    summary_out[2] = (ef == 0u) ? (st->acc_zfrac * inv_b) : 0.0f;\n"
        "    summary_out[3] = code;\n"
        "}\n"
        "\n"
        "// ---- CS-MRI Single-CB Fused Radix-2/4 Cooley-Tukey 2D FFT + FISTA ----\n"
        "static inline float2 cmul_f2(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 tw_f2(float ang) {\n"
        "    float c;\n"
        "    float s = precise::sincos(ang, c);\n"
        "    return float2(c, s);\n"
        "}\n"
        "static inline uint bitrev_u(uint x, uint log2n) {\n"
        "    return reverse_bits(x) >> (32u - log2n);\n"
        "}\n"
        "static inline void fft1d_tg_inplace(threadgroup float2 *sm, uint n,\n"
        "                                    uint log2n, float dir_sign,\n"
        "                                    uint lid, uint tg_sz) {\n"
        "    uint s = 0u;\n"
        "    while (s + 2u <= log2n) {\n"
        "        uint m = 1u << s;\n"
        "        uint q = n >> 2u;\n"
        "        float step_ang = (dir_sign * 2.0f * W_PI) / float(m << 2u);\n"
        "        for (uint id = lid; id < q; id += tg_sz) {\n"
        "            uint j = id & (m - 1u);\n"
        "            uint blk = (id >> s) << (s + 2u);\n"
        "            uint i0 = blk + j;\n"
        "            float2 x0 = sm[i0];\n"
        "            float2 x1 = sm[i0 + m];\n"
        "            float2 x2 = sm[i0 + 2u * m];\n"
        "            float2 x3 = sm[i0 + 3u * m];\n"
        "            float2 w1 = float2(1.0f, 0.0f);\n"
        "            if (j != 0u) {\n"
        "                w1 = tw_f2(step_ang * float(j));\n"
        "                float2 w2 = cmul_f2(w1, w1);\n"
        "                x1 = cmul_f2(x1, w2);\n"
        "                x3 = cmul_f2(x3, w2);\n"
        "            }\n"
        "            float2 u0 = x0 + x1, u1 = x0 - x1;\n"
        "            float2 u2 = x2 + x3, u3 = x2 - x3;\n"
        "            if (j != 0u) {\n"
        "                u2 = cmul_f2(u2, w1);\n"
        "                u3 = cmul_f2(u3, w1);\n"
        "            }\n"
        "            float2 j3 = (dir_sign < 0.0f) ? float2(u3.y, -u3.x) : float2(-u3.y, u3.x);\n"
        "            sm[i0]          = u0 + u2;\n"
        "            sm[i0 + m]      = u1 + j3;\n"
        "            sm[i0 + 2u * m] = u0 - u2;\n"
        "            sm[i0 + 3u * m] = u1 - j3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        s += 2u;\n"
        "    }\n"
        "    if (s < log2n) {\n"
        "        uint m = 1u << s;\n"
        "        uint h = n >> 1u;\n"
        "        float step_ang = (dir_sign * 2.0f * W_PI) / float(n);\n"
        "        for (uint id = lid; id < h; id += tg_sz) {\n"
        "            uint j = id & (m - 1u);\n"
        "            uint blk = (id >> s) << (s + 1u);\n"
        "            uint i0 = blk + j;\n"
        "            float2 u = sm[i0];\n"
        "            float2 v = sm[i0 + m];\n"
        "            if (j != 0u) v = cmul_f2(v, tw_f2(step_ang * float(j)));\n"
        "            sm[i0]     = u + v;\n"
        "            sm[i0 + m] = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_prep_mask(device const float *mask [[buffer(0)]],\n"
        "                                device float *mask_tr [[buffer(1)]],\n"
        "                                device atomic_uint *err [[buffer(2)]],\n"
        "                                constant PCsMri &P [[buffer(3)]],\n"
        "                                uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= P.h || gid.x >= P.w) return;\n"
        "    float m = mask[ulong(gid.y) * ulong(P.w) + ulong(gid.x)];\n"
        "    if (!isfinite(m)) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "        m = 0.0f;\n"
        "    } else if (m < 0.0f || m > 1.0f) {\n"
        "        atomic_fetch_or_explicit(err, 2u, memory_order_relaxed);\n"
        "        m = 0.0f;\n"
        "    }\n"
        "    mask_tr[ulong(gid.x) * ulong(P.h) + ulong(gid.y)] = m;\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_prep_y_tr(device const float2 *y [[buffer(0)]],\n"
        "                                device float2 *y_tr [[buffer(1)]],\n"
        "                                device atomic_uint *err [[buffer(2)]],\n"
        "                                constant PCsMri &P [[buffer(3)]],\n"
        "                                uint3 tg_id [[threadgroup_position_in_grid]],\n"
        "                                uint3 lid2 [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float2 tile[16][17];\n"
        "    uint b = tg_id.z;\n"
        "    if (b >= P.batch) return;\n"
        "    uint r = tg_id.y * 16u + lid2.y;\n"
        "    uint c = tg_id.x * 16u + lid2.x;\n"
        "    const ulong hw = ulong(P.h) * ulong(P.w);\n"
        "    float2 v = float2(0.0f, 0.0f);\n"
        "    if (r < P.h && c < P.w) {\n"
        "        v = y[ulong(b) * hw + ulong(r) * ulong(P.w) + ulong(c)];\n"
        "        if (is_nf_f(v.x) != 0u || is_nf_f(v.y) != 0u) {\n"
        "            atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "            v = float2(0.0f, 0.0f);\n"
        "        }\n"
        "    }\n"
        "    tile[lid2.y][lid2.x] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint or_ = tg_id.x * 16u + lid2.y;\n"
        "    uint oc_ = tg_id.y * 16u + lid2.x;\n"
        "    if (or_ < P.w && oc_ < P.h) {\n"
        "        y_tr[ulong(b) * hw + ulong(or_) * ulong(P.h) + ulong(oc_)] = tile[lid2.x][lid2.y];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_tr_f2(device const float2 *src [[buffer(0)]],\n"
        "                            device float2 *dst [[buffer(1)]],\n"
        "                            constant uint &batch [[buffer(2)]],\n"
        "                            constant uint &rows [[buffer(3)]],\n"
        "                            constant uint &cols [[buffer(4)]],\n"
        "                            uint3 tg_id [[threadgroup_position_in_grid]],\n"
        "                            uint3 lid2 [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float2 tile[16][17];\n"
        "    uint b = tg_id.z;\n"
        "    if (b >= batch) return;\n"
        "    uint r = tg_id.y * 16u + lid2.y;\n"
        "    uint c = tg_id.x * 16u + lid2.x;\n"
        "    const ulong rc = ulong(rows) * ulong(cols);\n"
        "    tile[lid2.y][lid2.x] = (r < rows && c < cols)\n"
        "        ? src[ulong(b) * rc + ulong(r) * ulong(cols) + ulong(c)] : float2(0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint or_ = tg_id.x * 16u + lid2.y;\n"
        "    uint oc_ = tg_id.y * 16u + lid2.x;\n"
        "    if (or_ < cols && oc_ < rows) {\n"
        "        dst[ulong(b) * rc + ulong(or_) * ulong(rows) + ulong(oc_)] = tile[lid2.x][lid2.y];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Initialize x_0 & z_0 from x_init (planar) or zero-filled adjoint F^*(M*y).\n"
        "kernel void wav_csmri_copy_init(device const float2 *x_init [[buffer(0)]],\n"
        "                                device float *x_re [[buffer(1)]],\n"
        "                                device float *x_im [[buffer(2)]],\n"
        "                                device float *z_re [[buffer(3)]],\n"
        "                                device float *z_im [[buffer(4)]],\n"
        "                                device atomic_uint *err [[buffer(5)]],\n"
        "                                constant PCsMri &P [[buffer(6)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    const ulong tot = ulong(P.batch) * ulong(P.h) * ulong(P.w);\n"
        "    if (ulong(gid) >= tot) return;\n"
        "    float2 v = x_init[gid];\n"
        "    if (is_nf_f(v.x) != 0u || is_nf_f(v.y) != 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "        v = float2(0.0f);\n"
        "    }\n"
        "    float im = ((P.flags & 2u) != 0u) ? 0.0f : v.y;\n"
        "    x_re[gid] = v.x; x_im[gid] = im;\n"
        "    z_re[gid] = v.x; z_im[gid] = im;\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_mul_my(device const float2 *y [[buffer(0)]],\n"
        "                             device const float *mask [[buffer(1)]],\n"
        "                             device float2 *dst [[buffer(2)]],\n"
        "                             constant PCsMri &P [[buffer(3)]],\n"
        "                             uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.z >= P.batch || gid.y >= P.h || gid.x >= P.w) return;\n"
        "    const ulong hw = ulong(P.h) * ulong(P.w);\n"
        "    ulong idx = ulong(gid.y) * ulong(P.w) + ulong(gid.x);\n"
        "    float m = mask[idx];\n"
        "    if (!isfinite(m) || m < 0.0f || m > 1.0f) m = 0.0f;\n"
        "    dst[ulong(gid.z) * hw + idx] = y[ulong(gid.z) * hw + idx] * m;\n"
        "}\n"
        "\n"
        "// 1D FFT along rows (dir_sign = -1 fwd, +1 inv). Reads planar or interleaved.\n"
        "kernel void wav_csmri_fft_rows(device const float *z_re [[buffer(0)]],\n"
        "                               device const float *z_im [[buffer(1)]],\n"
        "                               device float2 *out_c [[buffer(2)]],\n"
        "                               constant PCsMri &P [[buffer(3)]],\n"
        "                               constant uint &mode [[buffer(4)]],\n"
        "                               threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                               uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                               uint lid [[thread_index_in_threadgroup]]) {\n"
        "    // mode: 0 = fwd from planar (z_re,z_im) -> out_c; 1 = inv from out_c -> out_c\n"
        "    uint b = tg_id.y;\n"
        "    uint r = tg_id.x;\n"
        "    if (b >= P.batch || r >= P.h) return;\n"
        "    const ulong off = (ulong(b) * ulong(P.h) + ulong(r)) * ulong(P.w);\n"
        "    const uint w = P.w, l2w = P.log2_w;\n"
        "    const uint tg_sz = min(256u, max(32u, w >> 2u));\n"
        "    if (mode == 0u) {\n"
        "        const bool rp = (P.flags & 2u) != 0u;\n"
        "        for (uint c = lid; c < w; c += tg_sz) {\n"
        "            sm[bitrev_u(c, l2w)] = float2(z_re[off + c], rp ? 0.0f : z_im[off + c]);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint c = lid; c < w; c += tg_sz) {\n"
        "            sm[bitrev_u(c, l2w)] = out_c[off + c];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft1d_tg_inplace(sm, w, l2w, (mode == 0u) ? -1.0f : 1.0f, lid, tg_sz);\n"
        "    for (uint c = lid; c < w; c += tg_sz) {\n"
        "        out_c[off + c] = sm[c];\n"
        "    }\n"
        "}\n"
        "\n"
        "// FUSED Col Forward FFT -> Mask Residual M*(M*K/sqrt(HW) - y) -> Col Inverse FFT\n"
        "// on transposed [batch, W, H] buffers (100% coalesced!).\n"
        "kernel void wav_csmri_col_res_tr(device float2 *buf_tr [[buffer(0)]],\n"
        "                                 device const float *mask_tr [[buffer(1)]],\n"
        "                                 device const float2 *y_tr [[buffer(2)]],\n"
        "                                 constant PCsMri &P [[buffer(3)]],\n"
        "                                 threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                                 uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                                 uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint b = tg_id.y;\n"
        "    uint c = tg_id.x;\n"
        "    if (b >= P.batch || c >= P.w) return;\n"
        "    const uint h = P.h, l2h = P.log2_h;\n"
        "    const uint tg_sz = min(256u, max(32u, h >> 2u));\n"
        "    const ulong col_off = (ulong(b) * ulong(P.w) + ulong(c)) * ulong(h);\n"
        "    const ulong m_off = ulong(c) * ulong(h);\n"
        "    for (uint r = lid; r < h; r += tg_sz) {\n"
        "        sm[bitrev_u(r, l2h)] = buf_tr[col_off + r];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft1d_tg_inplace(sm, h, l2h, -1.0f, lid, tg_sz);\n"
        "    // Apply mask residual in registers, then store bit-reversed back into sm!\n"
        "    float2 reg_r[8];\n"
        "    uint cnt = 0u;\n"
        "    for (uint r = lid; r < h; r += tg_sz) {\n"
        "        float m = mask_tr[m_off + r];\n"
        "        float2 k = sm[r] * P.inv_sqrt_hw;\n"
        "        float2 yv = y_tr[col_off + r];\n"
        "        reg_r[cnt++] = (k * m - yv) * m;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    cnt = 0u;\n"
        "    for (uint r = lid; r < h; r += tg_sz) {\n"
        "        sm[bitrev_u(r, l2h)] = reg_r[cnt++];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft1d_tg_inplace(sm, h, l2h, 1.0f, lid, tg_sz);\n"
        "    for (uint r = lid; r < h; r += tg_sz) {\n"
        "        buf_tr[col_off + r] = sm[r] * P.inv_sqrt_hw;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1D FFT along transposed columns (for init adjoint and objective eval).\n"
        "kernel void wav_csmri_fft_cols_tr(device float2 *buf_tr [[buffer(0)]],\n"
        "                                  constant PCsMri &P [[buffer(1)]],\n"
        "                                  constant float &dir_sign [[buffer(2)]],\n"
        "                                  constant float &scale [[buffer(3)]],\n"
        "                                  threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                                  uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                                  uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint b = tg_id.y, c = tg_id.x;\n"
        "    if (b >= P.batch || c >= P.w) return;\n"
        "    const uint h = P.h, l2h = P.log2_h;\n"
        "    const uint tg_sz = min(256u, max(32u, h >> 2u));\n"
        "    const ulong col_off = (ulong(b) * ulong(P.w) + ulong(c)) * ulong(h);\n"
        "    for (uint r = lid; r < h; r += tg_sz) sm[bitrev_u(r, l2h)] = buf_tr[col_off + r];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft1d_tg_inplace(sm, h, l2h, dir_sign, lid, tg_sz);\n"
        "    for (uint r = lid; r < h; r += tg_sz) buf_tr[col_off + r] = sm[r] * scale;\n"
        "}\n"
        "\n"
        "// FUSED Row Inverse FFT + Gradient Step u = z - step * G -> split planar (u_re, u_im).\n"
        "kernel void wav_csmri_ifft_rows_grad(device const float2 *in_c [[buffer(0)]],\n"
        "                                     device const float *z_re [[buffer(1)]],\n"
        "                                     device const float *z_im [[buffer(2)]],\n"
        "                                     device float *u_re [[buffer(3)]],\n"
        "                                     device float *u_im [[buffer(4)]],\n"
        "                                     constant PCsMri &P [[buffer(5)]],\n"
        "                                     threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                                     uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "                                     uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint b = tg_id.y, r = tg_id.x;\n"
        "    if (b >= P.batch || r >= P.h) return;\n"
        "    const uint w = P.w, l2w = P.log2_w;\n"
        "    const uint tg_sz = min(256u, max(32u, w >> 2u));\n"
        "    const ulong off = (ulong(b) * ulong(P.h) + ulong(r)) * ulong(w);\n"
        "    for (uint c = lid; c < w; c += tg_sz) sm[bitrev_u(c, l2w)] = in_c[off + c];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft1d_tg_inplace(sm, w, l2w, 1.0f, lid, tg_sz);\n"
        "    const bool rp = (P.flags & 2u) != 0u;\n"
        "    if (rp) {\n"
        "        for (uint c = lid; c < w; c += tg_sz) {\n"
        "            u_re[off + c] = z_re[off + c] - P.step * sm[c].x;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint c = lid; c < w; c += tg_sz) {\n"
        "            float2 g = sm[c];\n"
        "            u_re[off + c] = z_re[off + c] - P.step * g.x;\n"
        "            u_im[off + c] = z_im[off + c] - P.step * g.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Soft-threshold all CS-MRI wavelet detail subbands (and optional LL).\n"
        "kernel void wav_csmri_soft_thresh(device float *plane [[buffer(0)]],\n"
        "                                  constant PCsMri &P [[buffer(1)]],\n"
        "                                  uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.z >= P.batch || gid.y >= P.h || gid.x >= P.w) return;\n"
        "    if ((P.flags & 1u) == 0u && gid.y < P.ll_h && gid.x < P.ll_w) return;\n"
        "    const ulong idx = (ulong(gid.z) * ulong(P.h) + ulong(gid.y)) * ulong(P.w) + ulong(gid.x);\n"
        "    float w = plane[idx];\n"
        "    float aw = fabs(w);\n"
        "    plane[idx] = (aw <= P.thr_w) ? 0.0f : copysign(aw - P.thr_w, w);\n"
        "}\n"
        "\n"
        "// Chambolle dual TV proximal kernels.\n"
        "kernel void wav_csmri_tv_div(device const float *px [[buffer(0)]],\n"
        "                             device const float *py [[buffer(1)]],\n"
        "                             device const float *u [[buffer(2)]],\n"
        "                             device float *divw [[buffer(3)]],\n"
        "                             constant PCsMri &P [[buffer(4)]],\n"
        "                             uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.z >= P.batch || gid.y >= P.h || gid.x >= P.w) return;\n"
        "    const ulong hw = ulong(P.h) * ulong(P.w);\n"
        "    const ulong b0 = ulong(gid.z) * hw;\n"
        "    const uint r = gid.y, c = gid.x, w = P.w, h = P.h;\n"
        "    const ulong rb = b0 + ulong(r) * ulong(w);\n"
        "    float dx = (c == 0u) ? px[rb] : (c + 1u == w ? -px[rb + w - 2u] : (px[rb + c] - px[rb + c - 1u]));\n"
        "    float dy = (r == 0u) ? py[b0 + c] : (r + 1u == h ? -py[b0 + ulong(h - 2u) * ulong(w) + c] : (py[rb + c] - py[b0 + ulong(r - 1u) * ulong(w) + c]));\n"
        "    divw[rb + c] = (dx + dy) - u[rb + c] * P.inv_tau_tv;\n"
        "}\n"
        "kernel void wav_csmri_tv_dual(device const float *divw [[buffer(0)]],\n"
        "                              device float *px [[buffer(1)]],\n"
        "                              device float *py [[buffer(2)]],\n"
        "                              constant PCsMri &P [[buffer(3)]],\n"
        "                              uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.z >= P.batch || gid.y >= P.h || gid.x >= P.w) return;\n"
        "    const ulong hw = ulong(P.h) * ulong(P.w);\n"
        "    const ulong b0 = ulong(gid.z) * hw;\n"
        "    const uint r = gid.y, c = gid.x, w = P.w, h = P.h;\n"
        "    const ulong idx = b0 + ulong(r) * ulong(w) + ulong(c);\n"
        "    float w0 = divw[idx];\n"
        "    float gx = (c + 1u < w) ? (divw[idx + 1u] - w0) : 0.0f;\n"
        "    float gy = (r + 1u < h) ? (divw[idx + ulong(w)] - w0) : 0.0f;\n"
        "    float nx = px[idx] + 0.125f * gx;\n"
        "    float ny = py[idx] + 0.125f * gy;\n"
        "    float mag = sqrt(nx * nx + ny * ny);\n"
        "    float sc = (mag > 1.0f) ? (1.0f / mag) : 1.0f;\n"
        "    px[idx] = nx * sc; py[idx] = ny * sc;\n"
        "}\n"
        "kernel void wav_csmri_tv_primal(device const float *px [[buffer(0)]],\n"
        "                                device const float *py [[buffer(1)]],\n"
        "                                device float *u [[buffer(2)]],\n"
        "                                constant PCsMri &P [[buffer(3)]],\n"
        "                                uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.z >= P.batch || gid.y >= P.h || gid.x >= P.w) return;\n"
        "    const ulong hw = ulong(P.h) * ulong(P.w);\n"
        "    const ulong b0 = ulong(gid.z) * hw;\n"
        "    const uint r = gid.y, c = gid.x, w = P.w, h = P.h;\n"
        "    const ulong rb = b0 + ulong(r) * ulong(w);\n"
        "    float dx = (c == 0u) ? px[rb] : (c + 1u == w ? -px[rb + w - 2u] : (px[rb + c] - px[rb + c - 1u]));\n"
        "    float dy = (r == 0u) ? py[b0 + c] : (r + 1u == h ? -py[b0 + ulong(h - 2u) * ulong(w) + c] : (py[rb + c] - py[b0 + ulong(r - 1u) * ulong(w) + c]));\n"
        "    u[rb + c] -= P.tau_tv * (dx + dy);\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_nesterov(device const float *u_re [[buffer(0)]],\n"
        "                               device const float *u_im [[buffer(1)]],\n"
        "                               device float *x_re [[buffer(2)]],\n"
        "                               device float *x_im [[buffer(3)]],\n"
        "                               device float *z_re [[buffer(4)]],\n"
        "                               device float *z_im [[buffer(5)]],\n"
        "                               constant PCsMri &P [[buffer(6)]],\n"
        "                               uint gid [[thread_position_in_grid]]) {\n"
        "    const ulong tot = ulong(P.batch) * ulong(P.h) * ulong(P.w);\n"
        "    if (ulong(gid) >= tot) return;\n"
        "    float nr = u_re[gid], or_ = x_re[gid];\n"
        "    z_re[gid] = fma(P.beta, nr - or_, nr);\n"
        "    x_re[gid] = nr;\n"
        "    if ((P.flags & 2u) == 0u) {\n"
        "        float ni = u_im[gid], oi = x_im[gid];\n"
        "        z_im[gid] = fma(P.beta, ni - oi, ni);\n"
        "        x_im[gid] = ni;\n"
        "    } else {\n"
        "        z_im[gid] = 0.0f; x_im[gid] = 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_pack_out(device const float *x_re [[buffer(0)]],\n"
        "                               device const float *x_im [[buffer(1)]],\n"
        "                               device float2 *x_out [[buffer(2)]],\n"
        "                               device atomic_uint *err [[buffer(3)]],\n"
        "                               constant PCsMri &P [[buffer(4)]],\n"
        "                               uint gid [[thread_position_in_grid]]) {\n"
        "    const ulong tot = ulong(P.batch) * ulong(P.h) * ulong(P.w);\n"
        "    if (ulong(gid) >= tot) return;\n"
        "    float r = x_re[gid];\n"
        "    float i = ((P.flags & 2u) != 0u) ? 0.0f : x_im[gid];\n"
        "    if (is_nf_f(r) != 0u || is_nf_f(i) != 0u) {\n"
        "        atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    x_out[gid] = float2(r, i);\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_obj_part(device const float2 *k_tr [[buffer(0)]],\n"
        "                               device const float *mask_tr [[buffer(1)]],\n"
        "                               device const float2 *y_tr [[buffer(2)]],\n"
        "                               device const float *w_re [[buffer(3)]],\n"
        "                               device const float *w_im [[buffer(4)]],\n"
        "                               device const float *x_re [[buffer(5)]],\n"
        "                               device const float *x_im [[buffer(6)]],\n"
        "                               device float2 *part [[buffer(7)]],\n"
        "                               constant PCsMri &P [[buffer(8)]],\n"
        "                               uint tid_g [[threadgroup_position_in_grid]],\n"
        "                               uint lid [[thread_index_in_threadgroup]],\n"
        "                               uint sgl [[thread_index_in_simdgroup]],\n"
        "                               uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const ulong hw = ulong(P.h) * ulong(P.w);\n"
        "    const ulong tot = ulong(P.batch) * hw;\n"
        "    const ulong stride = ulong(P.n_groups) * WAV_RED_TG;\n"
        "    const bool rp = (P.flags & 2u) != 0u;\n"
        "    const bool tll = (P.flags & 1u) != 0u;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (ulong idx = ulong(tid_g) * WAV_RED_TG + ulong(lid); idx < tot; idx += stride) {\n"
        "        uint b = uint(idx / hw);\n"
        "        ulong rem = idx - ulong(b) * hw;\n"
        "        uint r = uint(rem / ulong(P.w));\n"
        "        uint c = uint(rem - ulong(r) * ulong(P.w));\n"
        "        // Data term (read from transposed k_tr, mask_tr, y_tr at [b, c, r])\n"
        "        ulong tidx = ulong(b) * hw + ulong(c) * ulong(P.h) + ulong(r);\n"
        "        float m = mask_tr[ulong(c) * ulong(P.h) + ulong(r)];\n"
        "        float2 kv = k_tr[tidx];\n"
        "        float2 yv = y_tr[tidx];\n"
        "        float2 diff = kv * m - yv;\n"
        "        float term = 0.5f * (diff.x * diff.x + diff.y * diff.y);\n"
        "        if (P.lambda_w > 0.0f && (tll || r >= P.ll_h || c >= P.ll_w)) {\n"
        "            term += P.lambda_w * (fabs(w_re[idx]) + (rp ? 0.0f : fabs(w_im[idx])));\n"
        "        }\n"
        "        if (P.lambda_tv > 0.0f) {\n"
        "            float xr0 = x_re[idx];\n"
        "            float gxr = (c + 1u < P.w) ? (x_re[idx + 1u] - xr0) : 0.0f;\n"
        "            float gyr = (r + 1u < P.h) ? (x_re[idx + ulong(P.w)] - xr0) : 0.0f;\n"
        "            float tv = sqrt(gxr * gxr + gyr * gyr);\n"
        "            if (!rp) {\n"
        "                float xi0 = x_im[idx];\n"
        "                float gxi = (c + 1u < P.w) ? (x_im[idx + 1u] - xi0) : 0.0f;\n"
        "                float gyi = (r + 1u < P.h) ? (x_im[idx + ulong(P.w)] - xi0) : 0.0f;\n"
        "                tv += sqrt(gxi * gxi + gyi * gyi);\n"
        "            }\n"
        "            term += P.lambda_tv * tv;\n"
        "        }\n"
        "        if (isfinite(term)) acc = df_add_f(acc, term);\n"
        "    }\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f, 0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) part[tid_g] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_obj_fin(device const float2 *part [[buffer(0)]],\n"
        "                              device CsMriState *st [[buffer(1)]],\n"
        "                              constant uint &ng [[buffer(2)]],\n"
        "                              constant uint &is_final [[buffer(3)]],\n"
        "                              uint lid [[thread_index_in_threadgroup]],\n"
        "                              uint sgl [[thread_index_in_simdgroup]],\n"
        "                              uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sg_buf[8];\n"
        "    if (lid < 8u) sg_buf[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = lid; i < ng; i += WAV_RED_TG) acc = df_add(acc, part[i]);\n"
        "    acc = df_simd_sum(acc);\n"
        "    if (sgl == 0u) sg_buf[sgid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        float2 v = (sgl < 8u) ? sg_buf[sgl] : float2(0.0f, 0.0f);\n"
        "        v = df_simd_sum(v);\n"
        "        if (sgl == 0u) {\n"
        "            if (is_final == 0u) { st->obj_init_hi = v.x; st->obj_init_lo = v.y; }\n"
        "            else { st->obj_final_hi = v.x; st->obj_final_lo = v.y; }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void wav_csmri_summary(device const CsMriState *st [[buffer(0)]],\n"
        "                              device float *summary_out [[buffer(1)]],\n"
        "                              constant uint &max_iters [[buffer(2)]]) {\n"
        "    uint ef = st->err_flags;\n"
        "    float code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
        "    summary_out[0] = (ef == 0u) ? (st->obj_init_hi + st->obj_init_lo) : 0.0f;\n"
        "    summary_out[1] = (ef == 0u) ? (st->obj_final_hi + st->obj_final_lo) : 0.0f;\n"
        "    summary_out[2] = (ef == 0u) ? float(max_iters) : 0.0f;\n"
        "    summary_out[3] = code;\n"
        "}\n"
        "\n"
        "kernel void wav_copy_rect_f32(device const float *src [[buffer(0)]],\n"
        "                              device float *dst [[buffer(1)]],\n"
        "                              constant P2D &P [[buffer(2)]],\n"
        "                              uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint z = P.z_start + gid.z;\n"
        "    if (z >= P.z_end || gid.y >= P.cur_h || gid.x >= P.cur_w) return;\n"
        "    ulong si = ulong(z) * ulong(P.in_plane_s) + ulong(gid.y) * ulong(P.in_row_s) + ulong(gid.x);\n"
        "    ulong di = ulong(z) * ulong(P.out_plane_s) + ulong(gid.y) * ulong(P.out_row_s) + ulong(gid.x);\n"
        "    dst[di] = src[si];\n"
        "}\n";

    NSMutableString *full = [[NSMutableString alloc] initWithCapacity:49152];
    [full appendString:[NSString stringWithUTF8String:src_part1]];
    [full appendString:[NSString stringWithUTF8String:src_part2]];
    [full appendString:[NSString stringWithUTF8String:src_part3]];
    return full;
}

// ---------------------------------------------------------------------------
// Per-Device Runtime-Compiled Metal Library & Pipeline Cache (ARC-Safe)
// ---------------------------------------------------------------------------

typedef struct wavelet_gpu_cache {
    uint64_t registry_id;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> copy_f32;
    id<MTLComputePipelineState> copy_rect_f32;
    id<MTLComputePipelineState> energy_part;
    id<MTLComputePipelineState> dwt_summary;
    id<MTLComputePipelineState> dwt1d_tg;
    id<MTLComputePipelineState> idwt1d_tg;
    id<MTLComputePipelineState> dwt1d_tile;
    id<MTLComputePipelineState> idwt1d_tile;
    id<MTLComputePipelineState> poly1d_split;
    id<MTLComputePipelineState> poly1d_pred;
    id<MTLComputePipelineState> poly1d_upd;
    id<MTLComputePipelineState> poly1d_scale;
    id<MTLComputePipelineState> poly1d_db4_s1;
    id<MTLComputePipelineState> poly1d_db4_s2;
    id<MTLComputePipelineState> poly1d_db4_s3;
    id<MTLComputePipelineState> poly1d_merge;
    id<MTLComputePipelineState> dwt2d_tile;
    id<MTLComputePipelineState> idwt2d_tile;
    id<MTLComputePipelineState> row2d_poly;
    id<MTLComputePipelineState> col2d_poly;
    id<MTLComputePipelineState> dwt3d_z_tile;
    id<MTLComputePipelineState> idwt3d_z_tile;
    id<MTLComputePipelineState> z3d_poly;
    id<MTLComputePipelineState> denoise_init;
    id<MTLComputePipelineState> hh1_hist0;
    id<MTLComputePipelineState> hh1_scan0;
    id<MTLComputePipelineState> hh1_hist12;
    id<MTLComputePipelineState> hh1_scan12;
    id<MTLComputePipelineState> denoise_set_visu;
    id<MTLComputePipelineState> sb_var_part;
    id<MTLComputePipelineState> sb_bayes_fin;
    id<MTLComputePipelineState> sb_sure_hist;
    id<MTLComputePipelineState> sb_sure_s2;
    id<MTLComputePipelineState> sb_sure_fin;
    id<MTLComputePipelineState> apply_shrink_rect;
    id<MTLComputePipelineState> denoise_acc_batch;
    id<MTLComputePipelineState> denoise_summary;
    id<MTLComputePipelineState> csmri_prep_mask;
    id<MTLComputePipelineState> csmri_prep_y_tr;
    id<MTLComputePipelineState> csmri_tr_f2;
    id<MTLComputePipelineState> csmri_copy_init;
    id<MTLComputePipelineState> csmri_mul_my;
    id<MTLComputePipelineState> csmri_fft_rows;
    id<MTLComputePipelineState> csmri_col_res_tr;
    id<MTLComputePipelineState> csmri_fft_cols_tr;
    id<MTLComputePipelineState> csmri_ifft_rows_grad;
    id<MTLComputePipelineState> csmri_soft_thresh;
    id<MTLComputePipelineState> csmri_tv_div;
    id<MTLComputePipelineState> csmri_tv_dual;
    id<MTLComputePipelineState> csmri_tv_primal;
    id<MTLComputePipelineState> csmri_nesterov;
    id<MTLComputePipelineState> csmri_pack_out;
    id<MTLComputePipelineState> csmri_obj_part;
    id<MTLComputePipelineState> csmri_obj_fin;
    id<MTLComputePipelineState> csmri_summary;
    struct wavelet_gpu_cache *next;
} wavelet_gpu_cache;

static pthread_mutex_t g_wav_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static wavelet_gpu_cache *g_wav_cache_head = NULL;

static void clear_wavelet_cache(wavelet_gpu_cache *c)
{
    if (c == NULL) return;
    c->ro_dummy = nil;
    c->zero_u32 = nil;
    c->copy_f32 = nil;
    c->copy_rect_f32 = nil;
    c->energy_part = nil;
    c->dwt_summary = nil;
    c->dwt1d_tg = nil;
    c->idwt1d_tg = nil;
    c->dwt1d_tile = nil;
    c->idwt1d_tile = nil;
    c->poly1d_split = nil;
    c->poly1d_pred = nil;
    c->poly1d_upd = nil;
    c->poly1d_scale = nil;
    c->poly1d_db4_s1 = nil;
    c->poly1d_db4_s2 = nil;
    c->poly1d_db4_s3 = nil;
    c->poly1d_merge = nil;
    c->dwt2d_tile = nil;
    c->idwt2d_tile = nil;
    c->row2d_poly = nil;
    c->col2d_poly = nil;
    c->dwt3d_z_tile = nil;
    c->idwt3d_z_tile = nil;
    c->z3d_poly = nil;
    c->denoise_init = nil;
    c->hh1_hist0 = nil;
    c->hh1_scan0 = nil;
    c->hh1_hist12 = nil;
    c->hh1_scan12 = nil;
    c->denoise_set_visu = nil;
    c->sb_var_part = nil;
    c->sb_bayes_fin = nil;
    c->sb_sure_hist = nil;
    c->sb_sure_s2 = nil;
    c->sb_sure_fin = nil;
    c->apply_shrink_rect = nil;
    c->denoise_acc_batch = nil;
    c->denoise_summary = nil;
    c->csmri_prep_mask = nil;
    c->csmri_prep_y_tr = nil;
    c->csmri_tr_f2 = nil;
    c->csmri_copy_init = nil;
    c->csmri_mul_my = nil;
    c->csmri_fft_rows = nil;
    c->csmri_col_res_tr = nil;
    c->csmri_fft_cols_tr = nil;
    c->csmri_ifft_rows_grad = nil;
    c->csmri_soft_thresh = nil;
    c->csmri_tv_div = nil;
    c->csmri_tv_dual = nil;
    c->csmri_tv_primal = nil;
    c->csmri_nesterov = nil;
    c->csmri_pack_out = nil;
    c->csmri_obj_part = nil;
    c->csmri_obj_fin = nil;
    c->csmri_summary = nil;
}

static __attribute__((destructor)) void destroy_wavelet_gpu_caches(void)
{
    pthread_mutex_lock(&g_wav_cache_lock);
    wavelet_gpu_cache *cur = g_wav_cache_head;
    g_wav_cache_head = NULL;
    while (cur != NULL) {
        wavelet_gpu_cache *nxt = cur->next;
        clear_wavelet_cache(cur);
        free(cur);
        cur = nxt;
    }
    pthread_mutex_unlock(&g_wav_cache_lock);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msz, [[NSString stringWithFormat:@"missing MSL fn %@", name] UTF8String]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msz, err != nil ? [[err localizedDescription] UTF8String]
                                     : "failed to compile Metal pipeline");
    }
    return pso;
}

static wavelet_gpu_cache *get_wavelet_gpu_cache(id<MTLDevice> dev, char *msg,
                                                size_t msz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_wav_cache_lock);
    for (wavelet_gpu_cache *c = g_wav_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == rid) {
            pthread_mutex_unlock(&g_wav_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    opts.mathMode = MTLMathModeSafe;
#else
    opts.fastMathEnabled = NO;
#endif
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:wavelet_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        set_msg(msg, msz, err != nil ? [[err localizedDescription] UTF8String]
                                     : "failed to compile wavelet Metal library");
        pthread_mutex_unlock(&g_wav_cache_lock);
        return NULL;
    }
    wavelet_gpu_cache *n =
        (wavelet_gpu_cache *)calloc(1u, sizeof(wavelet_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating wavelet cache");
        pthread_mutex_unlock(&g_wav_cache_lock);
        return NULL;
    }
    n->registry_id = rid;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) {
        memset(n->ro_dummy.contents, 0, 256u);
    }
    n->zero_u32 = make_pso(dev, lib, @"wav_zero_u32", msg, msz);
    n->copy_f32 = make_pso(dev, lib, @"wav_copy_f32", msg, msz);
    n->copy_rect_f32 = make_pso(dev, lib, @"wav_copy_rect_f32", msg, msz);
    n->energy_part = make_pso(dev, lib, @"wav_energy_part", msg, msz);
    n->dwt_summary = make_pso(dev, lib, @"wav_dwt_summary", msg, msz);
    n->dwt1d_tg = make_pso(dev, lib, @"wav_dwt1d_tg_f32", msg, msz);
    n->idwt1d_tg = make_pso(dev, lib, @"wav_idwt1d_tg_f32", msg, msz);
    n->dwt1d_tile = make_pso(dev, lib, @"wav_dwt1d_tile_f32", msg, msz);
    n->idwt1d_tile = make_pso(dev, lib, @"wav_idwt1d_tile_f32", msg, msz);
    n->poly1d_split = make_pso(dev, lib, @"wav_poly1d_split", msg, msz);
    n->poly1d_pred = make_pso(dev, lib, @"wav_poly1d_pred", msg, msz);
    n->poly1d_upd = make_pso(dev, lib, @"wav_poly1d_upd", msg, msz);
    n->poly1d_scale = make_pso(dev, lib, @"wav_poly1d_scale", msg, msz);
    n->poly1d_db4_s1 = make_pso(dev, lib, @"wav_poly1d_db4_s1", msg, msz);
    n->poly1d_db4_s2 = make_pso(dev, lib, @"wav_poly1d_db4_s2", msg, msz);
    n->poly1d_db4_s3 = make_pso(dev, lib, @"wav_poly1d_db4_s3", msg, msz);
    n->poly1d_merge = make_pso(dev, lib, @"wav_poly1d_merge", msg, msz);
    n->dwt2d_tile = make_pso(dev, lib, @"wav_dwt2d_tile_f32", msg, msz);
    n->idwt2d_tile = make_pso(dev, lib, @"wav_idwt2d_tile_f32", msg, msz);
    n->row2d_poly = make_pso(dev, lib, @"wav_2d_row_poly_f32", msg, msz);
    n->col2d_poly = make_pso(dev, lib, @"wav_2d_col_poly_f32", msg, msz);
    n->dwt3d_z_tile = make_pso(dev, lib, @"wav_dwt3d_z_tile_f32", msg, msz);
    n->idwt3d_z_tile = make_pso(dev, lib, @"wav_idwt3d_z_tile_f32", msg, msz);
    n->z3d_poly = make_pso(dev, lib, @"wav_3d_z_poly_f32", msg, msz);
    n->denoise_init = make_pso(dev, lib, @"wav_denoise_init", msg, msz);
    n->hh1_hist0 = make_pso(dev, lib, @"wav_hh1_hist0", msg, msz);
    n->hh1_scan0 = make_pso(dev, lib, @"wav_hh1_scan0", msg, msz);
    n->hh1_hist12 = make_pso(dev, lib, @"wav_hh1_hist12", msg, msz);
    n->hh1_scan12 = make_pso(dev, lib, @"wav_hh1_scan12", msg, msz);
    n->denoise_set_visu = make_pso(dev, lib, @"wav_denoise_set_visu", msg, msz);
    n->sb_var_part = make_pso(dev, lib, @"wav_sb_var_part", msg, msz);
    n->sb_bayes_fin = make_pso(dev, lib, @"wav_sb_bayes_fin", msg, msz);
    n->sb_sure_hist = make_pso(dev, lib, @"wav_sb_sure_hist", msg, msz);
    n->sb_sure_s2 = make_pso(dev, lib, @"wav_sb_sure_s2", msg, msz);
    n->sb_sure_fin = make_pso(dev, lib, @"wav_sb_sure_fin", msg, msz);
    n->apply_shrink_rect = make_pso(dev, lib, @"wav_apply_shrink_rect", msg, msz);
    n->denoise_acc_batch = make_pso(dev, lib, @"wav_denoise_acc_batch", msg, msz);
    n->denoise_summary = make_pso(dev, lib, @"wav_denoise_summary", msg, msz);
    n->csmri_prep_mask = make_pso(dev, lib, @"wav_csmri_prep_mask", msg, msz);
    n->csmri_prep_y_tr = make_pso(dev, lib, @"wav_csmri_prep_y_tr", msg, msz);
    n->csmri_tr_f2 = make_pso(dev, lib, @"wav_csmri_tr_f2", msg, msz);
    n->csmri_copy_init = make_pso(dev, lib, @"wav_csmri_copy_init", msg, msz);
    n->csmri_mul_my = make_pso(dev, lib, @"wav_csmri_mul_my", msg, msz);
    n->csmri_fft_rows = make_pso(dev, lib, @"wav_csmri_fft_rows", msg, msz);
    n->csmri_col_res_tr = make_pso(dev, lib, @"wav_csmri_col_res_tr", msg, msz);
    n->csmri_fft_cols_tr = make_pso(dev, lib, @"wav_csmri_fft_cols_tr", msg, msz);
    n->csmri_ifft_rows_grad = make_pso(dev, lib, @"wav_csmri_ifft_rows_grad", msg, msz);
    n->csmri_soft_thresh = make_pso(dev, lib, @"wav_csmri_soft_thresh", msg, msz);
    n->csmri_tv_div = make_pso(dev, lib, @"wav_csmri_tv_div", msg, msz);
    n->csmri_tv_dual = make_pso(dev, lib, @"wav_csmri_tv_dual", msg, msz);
    n->csmri_tv_primal = make_pso(dev, lib, @"wav_csmri_tv_primal", msg, msz);
    n->csmri_nesterov = make_pso(dev, lib, @"wav_csmri_nesterov", msg, msz);
    n->csmri_pack_out = make_pso(dev, lib, @"wav_csmri_pack_out", msg, msz);
    n->csmri_obj_part = make_pso(dev, lib, @"wav_csmri_obj_part", msg, msz);
    n->csmri_obj_fin = make_pso(dev, lib, @"wav_csmri_obj_fin", msg, msz);
    n->csmri_summary = make_pso(dev, lib, @"wav_csmri_summary", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->zero_u32 != nil && n->copy_f32 != nil &&
         n->copy_rect_f32 != nil && n->energy_part != nil &&
         n->dwt_summary != nil && n->dwt1d_tg != nil && n->idwt1d_tg != nil &&
         n->dwt1d_tile != nil && n->idwt1d_tile != nil &&
         n->poly1d_split != nil && n->poly1d_pred != nil &&
         n->poly1d_upd != nil && n->poly1d_scale != nil &&
         n->poly1d_db4_s1 != nil && n->poly1d_db4_s2 != nil &&
         n->poly1d_db4_s3 != nil && n->poly1d_merge != nil &&
         n->dwt2d_tile != nil && n->idwt2d_tile != nil &&
         n->row2d_poly != nil && n->col2d_poly != nil &&
         n->dwt3d_z_tile != nil && n->idwt3d_z_tile != nil &&
         n->z3d_poly != nil && n->denoise_init != nil &&
         n->hh1_hist0 != nil && n->hh1_scan0 != nil &&
         n->hh1_hist12 != nil && n->hh1_scan12 != nil &&
         n->denoise_set_visu != nil && n->sb_var_part != nil &&
         n->sb_bayes_fin != nil && n->sb_sure_hist != nil &&
         n->sb_sure_s2 != nil && n->sb_sure_fin != nil &&
         n->apply_shrink_rect != nil && n->denoise_acc_batch != nil &&
         n->denoise_summary != nil && n->csmri_prep_mask != nil &&
         n->csmri_prep_y_tr != nil && n->csmri_tr_f2 != nil &&
         n->csmri_copy_init != nil && n->csmri_mul_my != nil &&
         n->csmri_fft_rows != nil && n->csmri_col_res_tr != nil &&
         n->csmri_fft_cols_tr != nil && n->csmri_ifft_rows_grad != nil &&
         n->csmri_soft_thresh != nil && n->csmri_tv_div != nil &&
         n->csmri_tv_dual != nil && n->csmri_tv_primal != nil &&
         n->csmri_nesterov != nil && n->csmri_pack_out != nil &&
         n->csmri_obj_part != nil && n->csmri_obj_fin != nil &&
         n->csmri_summary != nil);
    if (!ok) {
        clear_wavelet_cache(n);
        free(n);
        pthread_mutex_unlock(&g_wav_cache_lock);
        return NULL;
    }
    n->next = g_wav_cache_head;
    g_wav_cache_head = n;
    pthread_mutex_unlock(&g_wav_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    WAV_SC_PRIV_0 = 0,  // ping-pong / coeff / tmp / dummy_zcnt
    WAV_SC_PRIV_1 = 1,  // ping-pong B / x_re
    WAV_SC_PRIV_2 = 2,  // x_im / red_part
    WAV_SC_PRIV_3 = 3,  // z_re / hist
    WAV_SC_PRIV_4 = 4,  // z_im / sure_s2
    WAV_SC_PRIV_5 = 5,  // u_re / sure_tot
    WAV_SC_PRIV_6 = 6,  // u_im
    WAV_SC_PRIV_7 = 7,  // c_tmp0 (complex)
    WAV_SC_PRIV_8 = 8,  // c_tmp1 (complex transposed)
    WAV_SC_PRIV_9 = 9,  // y_tr (complex transposed)
    WAV_SC_PRIV_10 = 10,// mask_tr
    WAV_SC_PRIV_11 = 11,// tv_px / w_re
    WAV_SC_PRIV_12 = 12,// tv_py / w_im
    WAV_SC_PRIV_13 = 13,// tv_divw / obj_part
    WAV_SC_PRIV_COUNT = 14
};

enum {
    WAV_SC_SH_STATE = 0, // err_flags / DenoiseState / CsMriState
    WAV_SC_SH_HET0 = 1,  // 3D HETERO shared intermediate volume
    WAV_SC_SH_COUNT = 2
};

@interface BmWaveletScratch : NSObject {
  @public
    id<MTLBuffer> _priv[WAV_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[WAV_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmWaveletScratch
- (void)dealloc
{
    for (int i = 0; i < WAV_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < WAV_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmWaveletScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmWaveletScratch *sc, id<MTLDevice> dev, int slot,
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

@interface BmWaveletScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmWaveletScratch *> *_slots;
}
- (BmWaveletScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmWaveletScratch *)sc;
@end

@implementation BmWaveletScratchPool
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
- (BmWaveletScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmWaveletScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmWaveletScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmWaveletScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmWaveletScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine Handle, Spin-Wait, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    WAV_OP_1D = 0,
    WAV_OP_2D = 1,
    WAV_OP_3D_BATCH = 2,
    WAV_OP_3D_XY = 3,
    WAV_OP_3D_Z = 4,
    WAV_OP_DENOISE = 5,
    WAV_OP_CS_MRI = 6,
    WAV_OP_COUNT = 7
};

typedef struct wav_hetero_state {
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
} wav_hetero_state;

struct bm_gpu_wavelet {
    bm_wavelet_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    wavelet_gpu_cache *cache;
    BmWaveletScratch *sync_scratch;
    BmWaveletScratchPool *encode_pool;
    float user_split_frac;
    wav_hetero_state hetero[WAV_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_wavelet_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static wavelet_gpu_cache *lazy_cache_build(bm_gpu_wavelet *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    wavelet_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_wavelet_build_lock);
    if (c->cache == NULL) {
        wavelet_gpu_cache *built = get_wavelet_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    wavelet_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_wavelet_build_lock);
    return out;
}

static wavelet_gpu_cache *lazy_cache_get(const bm_gpu_wavelet *ctx_in)
{
    return lazy_cache_build((bm_gpu_wavelet *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_wavelet *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + WAV_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_wavelet *eng,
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
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * WAV_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = WAV_HETERO_RATE_WEIGHT * cur +
                (1.0 - WAV_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > WAV_HETERO_OH_CAP_NS) ns = WAV_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_wavelet *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    wav_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < WAV_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_wavelet *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    wav_hetero_state *tr = &eng->hetero[op];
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
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < WAV_HETERO_MIN_FRAC) f = WAV_HETERO_MIN_FRAC;
        if (f > WAV_HETERO_MAX_FRAC) f = WAV_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > WAV_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_wavelet *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) return;
    wav_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) return;
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            update_rate(&tr->gpu_rate, gpu_work, ge - gs);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < WAV_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u && tr->early_streak >= 2u) {
                tr->recal = 1u;
                tr->recal_done = 1u;
                tr->early_streak = 0u;
                double nf = tr->gpu_frac + 0.08;
                if (nf > WAV_HETERO_MAX_FRAC) nf = WAV_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
            } else {
                double nf = tr->gpu_frac + 0.05;
                if (nf > WAV_HETERO_MAX_FRAC) nf = WAV_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= WAV_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.15 * (diff / scale);
            if (step < -0.06) step = -0.06;
            double nf = tr->gpu_frac + step;
            if (nf < WAV_HETERO_MIN_FRAC) nf = WAV_HETERO_MIN_FRAC;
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
    if (max_gpu < step) return 0u;
    uint64_t raw = (uint64_t)(frac * (double)total + 0.5);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

bm_status bm_gpu_wavelet_create(void *device, void *queue, bm_wavelet_mode mode,
                                bm_gpu_wavelet **out, char *message,
                                size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid argument to bm_gpu_wavelet_create");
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
        BmWaveletScratch *sync_sc = [[BmWaveletScratch alloc] init];
        BmWaveletScratchPool *pool = [[BmWaveletScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal synchronization resources");
            return BM_ERR_METAL;
        }
        bm_gpu_wavelet *eng =
            (bm_gpu_wavelet *)calloc(1u, sizeof(bm_gpu_wavelet));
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
    if (mode != BM_WAVELET_CPU && mode != BM_WAVELET_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_wavelet_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_wavelet_free(bm_gpu_wavelet *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->encode_pool = nil;
        ctx->sync_scratch = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
    }
    free(ctx);
}

bm_status bm_gpu_wavelet_set_split(bm_gpu_wavelet *ctx, float gpu_frac)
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
// Exact PSO Threadgroup-Width Guards & Core Metal Encoding Helpers
// ---------------------------------------------------------------------------

static bm_status check_1d_psos(wavelet_gpu_cache *c)
{
    bm_status st = check_pso_tg(c->zero_u32, 64u);
    if (st == BM_OK) st = check_pso_tg(c->copy_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->energy_part, WAV_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->dwt_summary, WAV_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->dwt1d_tg, 256u);
    if (st == BM_OK) st = check_pso_tg(c->idwt1d_tg, 256u);
    if (st == BM_OK) st = check_pso_tg(c->dwt1d_tile, 256u);
    if (st == BM_OK) st = check_pso_tg(c->idwt1d_tile, 256u);
    if (st == BM_OK) st = check_pso_tg(c->poly1d_split, 256u);
    if (st == BM_OK) st = check_pso_tg(c->poly1d_pred, 256u);
    if (st == BM_OK) st = check_pso_tg(c->poly1d_upd, 256u);
    if (st == BM_OK) st = check_pso_tg(c->poly1d_scale, 256u);
    if (st == BM_OK) st = check_pso_tg(c->poly1d_db4_s1, 256u);
    if (st == BM_OK) st = check_pso_tg(c->poly1d_db4_s2, 256u);
    if (st == BM_OK) st = check_pso_tg(c->poly1d_db4_s3, 256u);
    if (st == BM_OK) st = check_pso_tg(c->poly1d_merge, 256u);
    return st;
}

static bm_status check_2d_psos(wavelet_gpu_cache *c)
{
    bm_status st = check_pso_tg(c->zero_u32, 64u);
    if (st == BM_OK) st = check_pso_tg(c->copy_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->copy_rect_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->energy_part, WAV_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->dwt_summary, WAV_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->dwt2d_tile, 256u);
    if (st == BM_OK) st = check_pso_tg(c->idwt2d_tile, 256u);
    if (st == BM_OK) st = check_pso_tg(c->row2d_poly, 256u);
    if (st == BM_OK) st = check_pso_tg(c->col2d_poly, 256u);
    return st;
}

static bm_status check_3d_psos(wavelet_gpu_cache *c)
{
    bm_status st = check_2d_psos(c);
    if (st == BM_OK) st = check_pso_tg(c->dwt3d_z_tile, 128u);
    if (st == BM_OK) st = check_pso_tg(c->idwt3d_z_tile, 128u);
    if (st == BM_OK) st = check_pso_tg(c->z3d_poly, 128u);
    return st;
}

static bm_status check_denoise_psos(wavelet_gpu_cache *c)
{
    bm_status st = check_2d_psos(c);
    if (st == BM_OK) st = check_pso_tg(c->denoise_init, 1u);
    if (st == BM_OK) st = check_pso_tg(c->hh1_hist0, 256u);
    if (st == BM_OK) st = check_pso_tg(c->hh1_scan0, 1u);
    if (st == BM_OK) st = check_pso_tg(c->hh1_hist12, 256u);
    if (st == BM_OK) st = check_pso_tg(c->hh1_scan12, 1u);
    if (st == BM_OK) st = check_pso_tg(c->denoise_set_visu, 1u);
    if (st == BM_OK) st = check_pso_tg(c->sb_var_part, WAV_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->sb_bayes_fin, WAV_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->sb_sure_hist, 256u);
    if (st == BM_OK) st = check_pso_tg(c->sb_sure_s2, 256u);
    if (st == BM_OK) st = check_pso_tg(c->sb_sure_fin, 256u);
    if (st == BM_OK) st = check_pso_tg(c->apply_shrink_rect, 256u);
    if (st == BM_OK) st = check_pso_tg(c->denoise_acc_batch, 1u);
    if (st == BM_OK) st = check_pso_tg(c->denoise_summary, 1u);
    return st;
}

static bm_status check_csmri_psos(wavelet_gpu_cache *c)
{
    bm_status st = check_2d_psos(c);
    if (st == BM_OK) st = check_pso_tg(c->csmri_prep_mask, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_prep_y_tr, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_tr_f2, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_copy_init, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_mul_my, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_fft_rows, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_col_res_tr, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_fft_cols_tr, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_ifft_rows_grad, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_soft_thresh, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_tv_div, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_tv_dual, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_tv_primal, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_nesterov, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_pack_out, 256u);
    if (st == BM_OK) st = check_pso_tg(c->csmri_obj_part, WAV_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->csmri_obj_fin, WAV_RED_TG);
    if (st == BM_OK) st = check_pso_tg(c->csmri_summary, 1u);
    return st;
}

static void encode_zero_u32(id<MTLComputeCommandEncoder> enc,
                            wavelet_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                            uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    NSUInteger tg = n < 64u ? n : 64u;
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_copy_f32(id<MTLComputeCommandEncoder> enc,
                            wavelet_gpu_cache *c, id<MTLBuffer> src,
                            size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                            id<MTLBuffer> err_b, uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->copy_f32];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBuffer:err_b offset:0u atIndex:2];
    [enc setBytes:&n length:sizeof n atIndex:3];
    NSUInteger tg = n < 256u ? n : 256u;
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_copy_rect(id<MTLComputeCommandEncoder> enc,
                             wavelet_gpu_cache *c, id<MTLBuffer> src,
                             size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                             uint32_t z_start, uint32_t z_end, uint32_t h,
                             uint32_t w, uint32_t in_rs, uint32_t in_ps,
                             uint32_t out_rs, uint32_t out_ps)
{
    gpu_2d_p p = {0};
    p.z_start = z_start;
    p.z_end = z_end;
    p.cur_h = h;
    p.cur_w = w;
    p.in_row_s = in_rs;
    p.in_plane_s = in_ps;
    p.out_row_s = out_rs;
    p.out_plane_s = out_ps;
    [enc setComputePipelineState:c->copy_rect_f32];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    const uint32_t tx = w < 16u ? w : 16u;
    const uint32_t ty = h < 16u ? h : 16u;
    [enc dispatchThreads:MTLSizeMake(w, h, z_end - z_start)
        threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
}

static void encode_dwt_summary(id<MTLComputeCommandEncoder> enc,
                               wavelet_gpu_cache *c, BmWaveletScratch *sc,
                               id<MTLBuffer> out_b, size_t out_off,
                               uint32_t total_elems, id<MTLBuffer> sum_b,
                               size_t sum_off)
{
    const uint32_t ng = red_groups_for(total_elems);
    [enc setComputePipelineState:c->energy_part];
    [enc setBuffer:out_b offset:out_off atIndex:0];
    [enc setBuffer:sc->_priv[WAV_SC_PRIV_2] offset:0u atIndex:1];
    [enc setBuffer:sc->_sh[WAV_SC_SH_STATE] offset:0u atIndex:2];
    [enc setBytes:&total_elems length:sizeof total_elems atIndex:3];
    [enc setBytes:&ng length:sizeof ng atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(WAV_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->dwt_summary];
    [enc setBuffer:sc->_priv[WAV_SC_PRIV_2] offset:0u atIndex:0];
    [enc setBuffer:sc->_sh[WAV_SC_SH_STATE] offset:0u atIndex:1];
    [enc setBuffer:sum_b offset:sum_off atIndex:2];
    [enc setBytes:&ng length:sizeof ng atIndex:3];
    [enc setBytes:&total_elems length:sizeof total_elems atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(WAV_RED_TG, 1u, 1u)];
}

static void encode_poly1d_step(id<MTLComputeCommandEncoder> enc,
                               wavelet_gpu_cache *c, id<MTLBuffer> src,
                               size_t src_off, id<MTLBuffer> dst,
                               size_t dst_off, id<MTLBuffer> err_b,
                               uint32_t b_start, uint32_t b_end, uint32_t cur_n,
                               uint32_t in_s, uint32_t out_s,
                               bm_wavelet_family fam, bm_wavelet_boundary bnd,
                               int inverse)
{
    const uint32_t cnt = b_end - b_start;
    const uint32_t nL = (cur_n + 1u) >> 1u;
    const uint32_t nH = cur_n >> 1u;
    gpu_1d_p p = {b_start, b_end, cur_n, cur_n, 1u, (uint32_t)fam,
                  (uint32_t)bnd, in_s, out_s, 0u, 0.0f, 1.0f, 1.0f, 0u};
    const uint32_t tgx_n = cur_n < 256u ? cur_n : 256u;
    const uint32_t tgx_l = nL < 256u ? nL : 256u;
    const uint32_t tgx_h = nH < 256u ? nH : 256u;

    if (!inverse) {
        [enc setComputePipelineState:c->poly1d_split];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBuffer:err_b offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreads:MTLSizeMake(cur_n, cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgx_n, 1u, 1u)];
        p.in_stride = out_s;
        if (fam == BM_WAVELET_CDF53 || fam == BM_WAVELET_CDF97) {
            p.coeff = (fam == BM_WAVELET_CDF53) ? -0.5f : -1.586134342059924f;
            [enc setComputePipelineState:c->poly1d_pred];
            [enc setBuffer:dst offset:dst_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];

            p.coeff = (fam == BM_WAVELET_CDF53) ? 0.25f : -0.052980118572961f;
            [enc setComputePipelineState:c->poly1d_upd];
            [enc setBuffer:dst offset:dst_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nL, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_l, 1u, 1u)];

            if (fam == BM_WAVELET_CDF97) {
                p.coeff = 0.882911075530934f;
                [enc setComputePipelineState:c->poly1d_pred];
                [enc setBuffer:dst offset:dst_off atIndex:0];
                [enc setBytes:&p length:sizeof p atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                    threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];

                p.coeff = 0.443506852043971f;
                [enc setComputePipelineState:c->poly1d_upd];
                [enc setBuffer:dst offset:dst_off atIndex:0];
                [enc setBytes:&p length:sizeof p atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nL, cnt, 1u)
                    threadsPerThreadgroup:MTLSizeMake(tgx_l, 1u, 1u)];

                p.scale_l = 1.1496043988602418f;
                p.scale_h = 0.8698644516247808f;
            }
            [enc setComputePipelineState:c->poly1d_scale];
            [enc setBuffer:dst offset:dst_off atIndex:0];
            [enc setBuffer:err_b offset:0u atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc dispatchThreads:MTLSizeMake(cur_n, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_n, 1u, 1u)];
        } else {
            // DB4 forward
            p.coeff = 1.7320508075688772935f;
            [enc setComputePipelineState:c->poly1d_db4_s1];
            [enc setBuffer:dst offset:dst_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];

            p.coeff = -1.0f;
            [enc setComputePipelineState:c->poly1d_db4_s2];
            [enc setBuffer:dst offset:dst_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];

            p.coeff = -1.0f;
            [enc setComputePipelineState:c->poly1d_db4_s3];
            [enc setBuffer:dst offset:dst_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];

            p.scale_l = 0.5176380902050415247f;
            p.scale_h = 1.9318516525781365735f;
            [enc setComputePipelineState:c->poly1d_scale];
            [enc setBuffer:dst offset:dst_off atIndex:0];
            [enc setBuffer:err_b offset:0u atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc dispatchThreads:MTLSizeMake(cur_n, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_n, 1u, 1u)];
        }
    } else {
        // Inverse: copy src->dst (or operates on dst if copied), undo steps, merge dst->out
        // Note: caller supplies working buffer `src` (already holding split data) and disjoint `dst` for merged output!
        // Here `src` is mutated in-place (scratch buffer!) and merged to `dst`.
        p.out_stride = in_s;
        if (fam == BM_WAVELET_CDF53 || fam == BM_WAVELET_CDF97) {
            if (fam == BM_WAVELET_CDF97) {
                p.scale_l = 0.8698644516247808f;
                p.scale_h = 1.1496043988602418f;
                [enc setComputePipelineState:c->poly1d_scale];
                [enc setBuffer:src offset:src_off atIndex:0];
                [enc setBuffer:err_b offset:0u atIndex:1];
                [enc setBytes:&p length:sizeof p atIndex:2];
                [enc dispatchThreads:MTLSizeMake(cur_n, cnt, 1u)
                    threadsPerThreadgroup:MTLSizeMake(tgx_n, 1u, 1u)];

                p.coeff = -0.443506852043971f;
                [enc setComputePipelineState:c->poly1d_upd];
                [enc setBuffer:src offset:src_off atIndex:0];
                [enc setBytes:&p length:sizeof p atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nL, cnt, 1u)
                    threadsPerThreadgroup:MTLSizeMake(tgx_l, 1u, 1u)];

                p.coeff = -0.882911075530934f;
                [enc setComputePipelineState:c->poly1d_pred];
                [enc setBuffer:src offset:src_off atIndex:0];
                [enc setBytes:&p length:sizeof p atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                    threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];
            }
            p.coeff = (fam == BM_WAVELET_CDF53) ? -0.25f : 0.052980118572961f;
            [enc setComputePipelineState:c->poly1d_upd];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nL, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_l, 1u, 1u)];

            p.coeff = (fam == BM_WAVELET_CDF53) ? 0.5f : 1.586134342059924f;
            [enc setComputePipelineState:c->poly1d_pred];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];
        } else {
            p.scale_l = 1.9318516525781365735f;
            p.scale_h = 0.5176380902050415247f;
            [enc setComputePipelineState:c->poly1d_scale];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBuffer:err_b offset:0u atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc dispatchThreads:MTLSizeMake(cur_n, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_n, 1u, 1u)];

            p.coeff = 1.0f;
            [enc setComputePipelineState:c->poly1d_db4_s3];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];

            p.coeff = 1.0f;
            [enc setComputePipelineState:c->poly1d_db4_s2];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];

            p.coeff = -1.7320508075688772935f;
            [enc setComputePipelineState:c->poly1d_db4_s1];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nH, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgx_h, 1u, 1u)];
        }
        p.in_stride = in_s;
        p.out_stride = out_s;
        [enc setComputePipelineState:c->poly1d_merge];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBuffer:err_b offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreads:MTLSizeMake(nL, cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgx_l, 1u, 1u)];
    }
}

static void encode_1d_core(id<MTLComputeCommandEncoder> enc,
                           wavelet_gpu_cache *c, BmWaveletScratch *sc,
                           const bm_wavelet_1d_desc *desc, uint32_t b_start,
                           uint32_t b_end, id<MTLBuffer> in_b, size_t in_off,
                           id<MTLBuffer> out_b, size_t out_off,
                           id<MTLBuffer> sum_b, size_t sum_off, int inverse,
                           int write_summary)
{
    encode_zero_u32(enc, c, sc->_sh[WAV_SC_SH_STATE], 0u, 4u);
    const uint32_t cnt = b_end - b_start;
    id<MTLBuffer> err_b = sc->_sh[WAV_SC_SH_STATE];

    if (desc->n <= 4096u) {
        gpu_1d_p p = {b_start,          b_end,   desc->n, desc->n,
                      desc->levels,     (uint32_t)desc->family,
                      (uint32_t)desc->boundary, desc->n, desc->n,
                      0u, 0.0f, 1.0f, 1.0f, 0u};
        [enc setComputePipelineState:inverse ? c->idwt1d_tg : c->dwt1d_tg];
        [enc setBuffer:in_b offset:in_off atIndex:0];
        [enc setBuffer:out_b offset:out_off atIndex:1];
        [enc setBuffer:err_b offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        // Multi-level large-N (> 4096): tiled/polyphase for cur > 4096,
        // fused single-TG for remaining levels once cur <= 4096!
        uint32_t lens[BM_WAVELET_MAX_LEVELS];
        uint32_t cur = desc->n;
        for (uint32_t l = 0u; l < desc->levels; l++) {
            lens[l] = cur;
            cur = (cur + 1u) >> 1u;
        }
        id<MTLBuffer> tmp_b = sc->_priv[WAV_SC_PRIV_0];
        const int in_place = (in_b == out_b && in_off == out_off);
        if (!inverse) {
            uint32_t l = 0u;
            while (l < desc->levels && lens[l] > 4096u) {
                const uint32_t cl = lens[l];
                id<MTLBuffer> s_b = (l == 0u) ? in_b : out_b;
                size_t s_o = (l == 0u) ? in_off : out_off;
                const int need_tmp = (l > 0u) || in_place;
                id<MTLBuffer> d_b = need_tmp ? tmp_b : out_b;
                size_t d_o = need_tmp ? 0u : out_off;
                const uint32_t d_stride = need_tmp ? cl : desc->n;
                if (can_use_tile_1d(cl, desc->family, desc->boundary)) {
                    gpu_1d_p p = {b_start, b_end, desc->n, cl, 1u,
                                  (uint32_t)desc->family,
                                  (uint32_t)desc->boundary, desc->n, d_stride,
                                  0u, 0.0f, 1.0f, 1.0f, 0u};
                    const uint32_t nt = (cl + 1023u) / 1024u;
                    [enc setComputePipelineState:c->dwt1d_tile];
                    [enc setBuffer:s_b offset:s_o atIndex:0];
                    [enc setBuffer:d_b offset:d_o atIndex:1];
                    [enc setBuffer:err_b offset:0u atIndex:2];
                    [enc setBytes:&p length:sizeof p atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nt, cnt, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                } else {
                    encode_poly1d_step(enc, c, s_b, s_o, d_b, d_o, err_b,
                                       b_start, b_end, cl, desc->n, d_stride,
                                       desc->family, desc->boundary, 0);
                }
                if (need_tmp) {
                    // Copy tmp_b[0..cnt-1, 0..cl-1] -> out_b[b_start..b_end-1, 0..cl-1].
                    encode_copy_rect(enc, c, tmp_b, 0u, out_b, out_off,
                                     b_start, b_end, 1u, cl, cl, cl, desc->n,
                                     desc->n);
                }
                l++;
            }
            if (l < desc->levels) {
                gpu_1d_p p = {b_start, b_end, desc->n, lens[l],
                              desc->levels - l, (uint32_t)desc->family,
                              (uint32_t)desc->boundary, desc->n, desc->n,
                              0u, 0.0f, 1.0f, 1.0f, 0u};
                [enc setComputePipelineState:c->dwt1d_tg];
                [enc setBuffer:out_b offset:out_off atIndex:0];
                [enc setBuffer:out_b offset:out_off atIndex:1];
                [enc setBuffer:err_b offset:0u atIndex:2];
                [enc setBytes:&p length:sizeof p atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        } else {
            if (!in_place) {
                encode_copy_rect(enc, c, in_b, in_off, out_b, out_off, b_start,
                                 b_end, 1u, desc->n, desc->n, desc->n, desc->n,
                                 desc->n);
            }
            // Find first level <= 4096 (if any) and fuse all coarse levels in TG!
            uint32_t first_small = desc->levels;
            for (uint32_t l = 0u; l < desc->levels; l++) {
                if (lens[l] <= 4096u) {
                    first_small = l;
                    break;
                }
            }
            if (first_small < desc->levels) {
                gpu_1d_p p = {b_start, b_end, desc->n, lens[first_small],
                              desc->levels - first_small,
                              (uint32_t)desc->family, (uint32_t)desc->boundary,
                              desc->n, desc->n, 0u, 0.0f, 1.0f, 1.0f, 0u};
                [enc setComputePipelineState:c->idwt1d_tg];
                [enc setBuffer:out_b offset:out_off atIndex:0];
                [enc setBuffer:out_b offset:out_off atIndex:1];
                [enc setBuffer:err_b offset:0u atIndex:2];
                [enc setBytes:&p length:sizeof p atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            for (uint32_t step = first_small; step > 0u; step--) {
                const uint32_t cl = lens[step - 1u];
                if (can_use_tile_1d(cl, desc->family, desc->boundary)) {
                    gpu_1d_p p = {b_start, b_end, desc->n, cl, 1u,
                                  (uint32_t)desc->family,
                                  (uint32_t)desc->boundary, desc->n, cl,
                                  0u, 0.0f, 1.0f, 1.0f, 0u};
                    const uint32_t nt = (cl + 1023u) / 1024u;
                    [enc setComputePipelineState:c->idwt1d_tile];
                    [enc setBuffer:out_b offset:out_off atIndex:0];
                    [enc setBuffer:tmp_b offset:0u atIndex:1];
                    [enc setBuffer:err_b offset:0u atIndex:2];
                    [enc setBytes:&p length:sizeof p atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nt, cnt, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    encode_copy_rect(enc, c, tmp_b, 0u, out_b, out_off,
                                     b_start, b_end, 1u, cl, cl, cl, desc->n,
                                     desc->n);
                } else {
                    encode_copy_rect(enc, c, out_b, out_off, tmp_b, 0u,
                                     b_start, b_end, 1u, cl, desc->n, desc->n,
                                     cl, cl);
                    encode_poly1d_step(enc, c, tmp_b, 0u, out_b, out_off, err_b,
                                       b_start, b_end, cl, cl, desc->n,
                                       desc->family, desc->boundary, 1);
                }
            }
        }
    }
    if (write_summary) {
        encode_dwt_summary(enc, c, sc, out_b, out_off, desc->batch * desc->n,
                           sum_b, sum_off);
    }
}

// Single-level 2D lifting step from `src` (z in [z_start, z_end)) to DISJOINT `dst`.
static void encode_2d_level_step(
    id<MTLComputeCommandEncoder> enc, wavelet_gpu_cache *c, id<MTLBuffer> src,
    size_t src_off, id<MTLBuffer> dst, size_t dst_off, id<MTLBuffer> mid_tmp,
    id<MTLBuffer> thr_b, size_t thr_off, id<MTLBuffer> zcnt_b, size_t zcnt_off,
    id<MTLBuffer> err_b, uint32_t z_start, uint32_t z_end, uint32_t cur_h,
    uint32_t cur_w, uint32_t in_rs, uint32_t in_ps, uint32_t out_rs,
    uint32_t out_ps, bm_wavelet_family fam, bm_wavelet_boundary bnd,
    int inverse, uint32_t shrink_flags, uint32_t thresh_mode,
    uint32_t sb_idx_base, float t_ll, float t_lh, float t_hl, float t_hh)
{
    const uint32_t cnt = z_end - z_start;
    gpu_2d_p p = {z_start, z_end,  cur_h,  cur_w,       in_rs,   in_ps,
                  out_rs,  out_ps, (uint32_t)fam, (uint32_t)bnd, thresh_mode,
                  shrink_flags, sb_idx_base, t_ll, t_lh, t_hl, t_hh, 0.0f,
                  0u,      0u};
    if (can_use_tile_2d(cur_h, cur_w, fam, bnd)) {
        const uint32_t tx = (cur_w + 63u) / 64u;
        const uint32_t ty = (cur_h + 31u) / 32u;
        if (!inverse) {
            [enc setComputePipelineState:c->dwt2d_tile];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBuffer:dst offset:dst_off atIndex:1];
            [enc setBuffer:err_b offset:0u atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tx, ty, cnt)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->idwt2d_tile];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBuffer:dst offset:dst_off atIndex:1];
            [enc setBuffer:(thr_b != nil ? thr_b : c->ro_dummy)
                    offset:(thr_b != nil ? thr_off : 0u) atIndex:2];
            [enc setBuffer:zcnt_b offset:zcnt_off atIndex:3];
            [enc setBuffer:err_b offset:0u atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tx, ty, cnt)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    } else {
        // Exact 2-pass polyphase fallback using mid_tmp (cur_h * cur_w per plane).
        const uint32_t is_inv = inverse ? 1u : 0u;
        const uint32_t mid_ps = cur_h * cur_w;
        gpu_2d_p p1 = p, p2 = p;
        if (!inverse) {
            // Rows: src -> mid_tmp (compact cur_w stride, z mapped at z_start..z_end)
            p1.out_row_s = cur_w;
            p1.out_plane_s = mid_ps;
            [enc setComputePipelineState:c->row2d_poly];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBuffer:mid_tmp offset:0u atIndex:1];
            [enc setBuffer:err_b offset:0u atIndex:2];
            [enc setBytes:&p1 length:sizeof p1 atIndex:3];
            [enc setBytes:&is_inv length:sizeof is_inv atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cur_h, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            // Cols: mid_tmp -> dst
            p2.in_row_s = cur_w;
            p2.in_plane_s = mid_ps;
            [enc setComputePipelineState:c->col2d_poly];
            [enc setBuffer:mid_tmp offset:0u atIndex:0];
            [enc setBuffer:dst offset:dst_off atIndex:1];
            [enc setBuffer:err_b offset:0u atIndex:2];
            [enc setBytes:&p2 length:sizeof p2 atIndex:3];
            [enc setBytes:&is_inv length:sizeof is_inv atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cur_w, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            // Cols: src -> mid_tmp
            p1.out_row_s = cur_w;
            p1.out_plane_s = mid_ps;
            [enc setComputePipelineState:c->col2d_poly];
            [enc setBuffer:src offset:src_off atIndex:0];
            [enc setBuffer:mid_tmp offset:0u atIndex:1];
            [enc setBuffer:err_b offset:0u atIndex:2];
            [enc setBytes:&p1 length:sizeof p1 atIndex:3];
            [enc setBytes:&is_inv length:sizeof is_inv atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cur_w, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            // Rows: mid_tmp -> dst
            p2.in_row_s = cur_w;
            p2.in_plane_s = mid_ps;
            [enc setComputePipelineState:c->row2d_poly];
            [enc setBuffer:mid_tmp offset:0u atIndex:0];
            [enc setBuffer:dst offset:dst_off atIndex:1];
            [enc setBuffer:err_b offset:0u atIndex:2];
            [enc setBytes:&p2 length:sizeof p2 atIndex:3];
            [enc setBytes:&is_inv length:sizeof is_inv atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cur_h, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }
}

static void encode_2d_core(id<MTLComputeCommandEncoder> enc,
                           wavelet_gpu_cache *c, BmWaveletScratch *sc,
                           const bm_wavelet_2d_desc *desc, uint32_t b_start,
                           uint32_t b_end, id<MTLBuffer> in_b, size_t in_off,
                           id<MTLBuffer> out_b, size_t out_off,
                           id<MTLBuffer> sum_b, size_t sum_off, int inverse,
                           int write_summary, int zero_err)
{
    id<MTLBuffer> err_b = sc->_sh[WAV_SC_SH_STATE];
    if (zero_err) encode_zero_u32(enc, c, err_b, 0u, 4u);
    const uint32_t H = desc->height, W = desc->width, HW = H * W;
    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
    uint32_t ch = H, cw = W;
    for (uint32_t l = 0u; l < desc->levels; l++) {
        hs[l] = ch; ws[l] = cw;
        ch = (ch + 1u) >> 1u; cw = (cw + 1u) >> 1u;
    }
    id<MTLBuffer> tmp0 = sc->_priv[WAV_SC_PRIV_0];
    id<MTLBuffer> tmp1 = sc->_priv[WAV_SC_PRIV_1];
    const int in_place = (in_b == out_b && in_off == out_off);

    if (!inverse) {
        for (uint32_t l = 0u; l < desc->levels; l++) {
            const uint32_t lh = hs[l], lw = ws[l];
            id<MTLBuffer> s_b = (l == 0u) ? in_b : out_b;
            size_t s_o = (l == 0u) ? in_off : out_off;
            const int need_tmp = (l > 0u) || in_place;
            id<MTLBuffer> d_b = need_tmp ? tmp0 : out_b;
            size_t d_o = need_tmp ? 0u : out_off;
            const uint32_t d_rs = need_tmp ? lw : W;
            const uint32_t d_ps = need_tmp ? (lh * lw) : HW;
            encode_2d_level_step(enc, c, s_b, s_o, d_b, d_o, tmp1, nil, 0u,
                                 tmp1, 0u, err_b, b_start, b_end, lh, lw, W, HW,
                                 d_rs, d_ps, desc->family, desc->boundary, 0,
                                 0u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f);
            if (need_tmp) {
                encode_copy_rect(enc, c, tmp0, 0u, out_b, out_off, b_start,
                                 b_end, lh, lw, lw, lh * lw, W, HW);
            }
        }
    } else {
        if (!in_place && desc->levels > 1u) {
            encode_copy_rect(enc, c, in_b, in_off, out_b, out_off, b_start,
                             b_end, H, W, W, HW, W, HW);
        }
        for (uint32_t step = 0u; step < desc->levels; step++) {
            const uint32_t l = desc->levels - 1u - step;
            const uint32_t lh = hs[l], lw = ws[l];
            const int direct_out = (desc->levels == 1u && !in_place);
            id<MTLBuffer> s_b = direct_out ? in_b : out_b;
            size_t s_o = direct_out ? in_off : out_off;
            id<MTLBuffer> d_b = direct_out ? out_b : tmp0;
            size_t d_o = direct_out ? out_off : 0u;
            const uint32_t d_rs = direct_out ? W : lw;
            const uint32_t d_ps = direct_out ? HW : (lh * lw);
            encode_2d_level_step(enc, c, s_b, s_o, d_b, d_o, tmp1, nil, 0u,
                                 tmp1, 0u, err_b, b_start, b_end, lh, lw, W, HW,
                                 d_rs, d_ps, desc->family, desc->boundary, 1,
                                 0u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f);
            if (!direct_out) {
                encode_copy_rect(enc, c, tmp0, 0u, out_b, out_off, b_start,
                                 b_end, lh, lw, lw, lh * lw, W, HW);
            }
        }
    }
    if (write_summary) {
        encode_dwt_summary(enc, c, sc, out_b, out_off, desc->batch * HW, sum_b,
                           sum_off);
    }
}

static void encode_3d_z_step(id<MTLComputeCommandEncoder> enc,
                             wavelet_gpu_cache *c, id<MTLBuffer> src,
                             size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                             id<MTLBuffer> err_b, uint32_t b_idx,
                             uint32_t y_start, uint32_t y_end, uint32_t cur_d,
                             uint32_t cur_w, uint32_t in_rs, uint32_t in_ps,
                             uint32_t in_vs, uint32_t out_rs, uint32_t out_ps,
                             uint32_t out_vs, bm_wavelet_family fam,
                             bm_wavelet_boundary bnd, int inverse)
{
    const uint32_t ny = y_end - y_start;
    gpu_3d_z_p p = {y_start, y_end,  cur_d,  cur_w, in_rs,  in_ps,
                    out_rs,  out_ps, (uint32_t)fam, (uint32_t)bnd,
                    b_idx,   in_vs,  out_vs, 0u};
    if (can_use_tile_1d(cur_d, fam, bnd)) {
        const uint32_t nx = (cur_w + 31u) / 32u;
        const uint32_t nz = (cur_d + 31u) / 32u;
        [enc setComputePipelineState:inverse ? c->idwt3d_z_tile
                                             : c->dwt3d_z_tile];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBuffer:err_b offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nx, ny, nz)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        const uint32_t is_inv = inverse ? 1u : 0u;
        [enc setComputePipelineState:c->z3d_poly];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBuffer:err_b offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc setBytes:&is_inv length:sizeof is_inv atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cur_w, ny, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

static void encode_3d_levels_core(id<MTLComputeCommandEncoder> enc,
                                  wavelet_gpu_cache *c, BmWaveletScratch *sc,
                                  const bm_wavelet_3d_desc *desc,
                                  uint32_t b_start, uint32_t b_end,
                                  uint32_t start_level, id<MTLBuffer> in_b,
                                  size_t in_off, id<MTLBuffer> out_b,
                                  size_t out_off, id<MTLBuffer> sum_b,
                                  size_t sum_off, int inverse,
                                  int write_summary, int zero_err)
{
    id<MTLBuffer> err_b = sc->_sh[WAV_SC_SH_STATE];
    if (zero_err) encode_zero_u32(enc, c, err_b, 0u, 4u);
    const uint32_t D = desc->depth, H = desc->height, W = desc->width;
    const uint32_t HW = H * W, DHW = D * HW;
    uint32_t ds[BM_WAVELET_MAX_LEVELS], hs[BM_WAVELET_MAX_LEVELS],
        ws[BM_WAVELET_MAX_LEVELS];
    uint32_t cd = D, ch = H, cw = W;
    for (uint32_t l = 0u; l < desc->levels; l++) {
        ds[l] = cd; hs[l] = ch; ws[l] = cw;
        cd = (cd + 1u) >> 1u; ch = (ch + 1u) >> 1u; cw = (cw + 1u) >> 1u;
    }
    id<MTLBuffer> tmp0 = sc->_priv[WAV_SC_PRIV_0];
    id<MTLBuffer> tmp1 = sc->_priv[WAV_SC_PRIV_1];
    const int in_place = (in_b == out_b && in_off == out_off);

    for (uint32_t b = b_start; b < b_end; b++) {
        const size_t b_in_off = in_off + (size_t)b * DHW * sizeof(float);
        const size_t b_out_off = out_off + (size_t)b * DHW * sizeof(float);
        if (!inverse) {
            for (uint32_t l = start_level; l < desc->levels; l++) {
                const uint32_t ld = ds[l], lh = hs[l], lw = ws[l];
                id<MTLBuffer> s_b = (l == 0u && start_level == 0u) ? in_b : out_b;
                size_t s_o = (l == 0u && start_level == 0u) ? b_in_off : b_out_off;
                // XY: s_b -> tmp0 (compact lh*lw planes)
                encode_2d_level_step(enc, c, s_b, s_o, tmp0, 0u, tmp1, nil, 0u,
                                     tmp1, 0u, err_b, 0u, ld, lh, lw, W, HW, lw,
                                     lh * lw, desc->family, desc->boundary, 0,
                                     0u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f);
                // Z: tmp0 -> out_b (full strides W, HW)
                encode_3d_z_step(enc, c, tmp0, 0u, out_b, b_out_off, err_b, 0u,
                                 0u, lh, ld, lw, lw, lh * lw, ld * lh * lw, W,
                                 HW, DHW, desc->family, desc->boundary, 0);
            }
        } else {
            if (!in_place && start_level == 0u && desc->levels > 1u) {
                encode_copy_f32(enc, c, in_b, b_in_off, out_b, b_out_off, err_b,
                                DHW);
            }
            const uint32_t end_step = desc->levels - start_level;
            for (uint32_t step = 0u; step < end_step; step++) {
                const uint32_t l = desc->levels - 1u - step;
                const uint32_t ld = ds[l], lh = hs[l], lw = ws[l];
                const int read_in =
                    (desc->levels == 1u && start_level == 0u && !in_place);
                id<MTLBuffer> s_b = read_in ? in_b : out_b;
                size_t s_o = read_in ? b_in_off : b_out_off;
                // Z inv: s_b -> tmp0 (compact lw, lh*lw)
                encode_3d_z_step(enc, c, s_b, s_o, tmp0, 0u, err_b, 0u, 0u, lh,
                                 ld, lw, W, HW, DHW, lw, lh * lw, ld * lh * lw,
                                 desc->family, desc->boundary, 1);
                // XY inv: tmp0 -> out_b
                encode_2d_level_step(enc, c, tmp0, 0u, out_b, b_out_off, tmp1,
                                     nil, 0u, tmp1, 0u, err_b, 0u, ld, lh, lw,
                                     lw, lh * lw, W, HW, desc->family,
                                     desc->boundary, 1, 0u, 0u, 0u, 0.0f, 0.0f,
                                     0.0f, 0.0f);
            }
        }
    }
    if (write_summary) {
        encode_dwt_summary(enc, c, sc, out_b, out_off, desc->batch * DHW, sum_b,
                           sum_off);
    }
}

static void encode_denoise_core(id<MTLComputeCommandEncoder> enc,
                                wavelet_gpu_cache *c, BmWaveletScratch *sc,
                                const bm_wavelet_denoise_2d_desc *desc,
                                uint32_t b_start, uint32_t b_end,
                                id<MTLBuffer> in_b, size_t in_off,
                                id<MTLBuffer> out_b, size_t out_off,
                                id<MTLBuffer> sum_b, size_t sum_off,
                                int want_stats, int write_summary)
{
    id<MTLBuffer> st_b = sc->_sh[WAV_SC_SH_STATE];
    id<MTLBuffer> coeff_b = sc->_priv[WAV_SC_PRIV_0];
    id<MTLBuffer> tmp_b = sc->_priv[WAV_SC_PRIV_1];
    id<MTLBuffer> red_b = sc->_priv[WAV_SC_PRIV_2];
    id<MTLBuffer> hist_b = sc->_priv[WAV_SC_PRIV_3];
    id<MTLBuffer> s2_b = sc->_priv[WAV_SC_PRIV_4];
    id<MTLBuffer> tot_b = sc->_priv[WAV_SC_PRIV_5];

    encode_zero_u32(enc, c, st_b, 0u,
                    (uint32_t)((sizeof(gpu_denoise_state) + 3u) / 4u));

    const uint32_t H = desc->height, W = desc->width, HW = H * W;
    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
    uint32_t ch = H, cw = W;
    uint32_t total_detail = 0u;
    for (uint32_t l = 0u; l < desc->levels; l++) {
        hs[l] = ch; ws[l] = cw;
        const uint32_t nh = (ch + 1u) >> 1u, nw = (cw + 1u) >> 1u;
        total_detail += (ch * cw) - (nh * nw);
        ch = nh; cw = nw;
    }

    // Step 1: Forward multi-level 2D DWT for [b_start, b_end) into coeff_b.
    for (uint32_t l = 0u; l < desc->levels; l++) {
        const uint32_t lh = hs[l], lw = ws[l];
        id<MTLBuffer> s_b = (l == 0u) ? in_b : coeff_b;
        size_t s_o = (l == 0u) ? in_off : 0u;
        id<MTLBuffer> d_b = (l == 0u) ? coeff_b : tmp_b;
        const uint32_t d_rs = (l == 0u) ? W : lw;
        const uint32_t d_ps = (l == 0u) ? HW : (lh * lw);
        encode_2d_level_step(enc, c, s_b, s_o, d_b, 0u, sc->_priv[WAV_SC_PRIV_6],
                             nil, 0u, sc->_priv[WAV_SC_PRIV_6], 0u, st_b,
                             b_start, b_end, lh, lw, W, HW, d_rs, d_ps,
                             desc->family, desc->boundary, 0, 0u, 0u, 0u, 0.0f,
                             0.0f, 0.0f, 0.0f);
        if (l > 0u) {
            encode_copy_rect(enc, c, tmp_b, 0u, coeff_b, 0u, b_start, b_end,
                             lh, lw, lw, lh * lw, W, HW);
        }
    }

    // Step 2 + 3: Per-image noise estimation, threshold selection, and fused IDWT.
    const uint32_t hh_n = (H >> 1u) * (W >> 1u);
    const uint32_t ng_hh = red_groups_for(hh_n > 0u ? hh_n : 1u);
    for (uint32_t b = b_start; b < b_end; b++) {
        gpu_denoise_p dp = {b,
                            H,
                            W,
                            desc->levels,
                            (uint32_t)desc->rule,
                            (uint32_t)desc->thresh_mode,
                            0u,
                            0u,
                            0u,
                            0u,
                            0u,
                            ng_hh,
                            desc->threshold,
                            desc->sigma_override,
                            total_detail,
                            0u};
        [enc setComputePipelineState:c->denoise_init];
        [enc setBuffer:st_b offset:0u atIndex:0];
        [enc setBytes:&dp length:sizeof dp atIndex:1];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        if (desc->rule != BM_WAVELET_SHRINK_FIXED &&
            desc->sigma_override == 0.0f) {
            // Exact 3-pass IEEE-754 radix-select median(|HH1|)
            encode_zero_u32(enc, c, hist_b, 0u, 2048u);
            [enc setComputePipelineState:c->hh1_hist0];
            [enc setBuffer:coeff_b offset:0u atIndex:0];
            [enc setBuffer:hist_b offset:0u atIndex:1];
            [enc setBytes:&dp length:sizeof dp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ng_hh, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:c->hh1_scan0];
            [enc setBuffer:hist_b offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&dp length:sizeof dp atIndex:2];
            [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

            for (uint32_t pass = 1u; pass <= 2u; pass++) {
                encode_zero_u32(enc, c, hist_b, 0u, 2048u);
                [enc setComputePipelineState:c->hh1_hist12];
                [enc setBuffer:coeff_b offset:0u atIndex:0];
                [enc setBuffer:st_b offset:0u atIndex:1];
                [enc setBuffer:hist_b offset:0u atIndex:2];
                [enc setBytes:&dp length:sizeof dp atIndex:3];
                [enc setBytes:&pass length:sizeof pass atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ng_hh, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                [enc setComputePipelineState:c->hh1_scan12];
                [enc setBuffer:hist_b offset:0u atIndex:0];
                [enc setBuffer:st_b offset:0u atIndex:1];
                [enc setBytes:&pass length:sizeof pass atIndex:2];
                [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
            }
        }

        if (desc->rule == BM_WAVELET_SHRINK_FIXED ||
            desc->rule == BM_WAVELET_SHRINK_VISUSHRINK) {
            [enc setComputePipelineState:c->denoise_set_visu];
            [enc setBuffer:st_b offset:0u atIndex:0];
            [enc setBytes:&dp length:sizeof dp atIndex:1];
            [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        } else {
            for (uint32_t l = 0u; l < desc->levels; l++) {
                const uint32_t lh = hs[l], lw = ws[l];
                const uint32_t nh = (lh + 1u) >> 1u, nw = (lw + 1u) >> 1u;
                const uint32_t rects[3][4] = {
                    {0u, nh, nw, lw}, {nh, lh, 0u, nw}, {nh, lh, nw, lw}};
                for (uint32_t band = 0u; band < 3u; band++) {
                    dp.r0 = rects[band][0]; dp.r1 = rects[band][1];
                    dp.c0 = rects[band][2]; dp.c1 = rects[band][3];
                    dp.sb_idx = l * 3u + band;
                    const uint32_t n_sb = (dp.r1 - dp.r0) * (dp.c1 - dp.c0);
                    dp.n_groups = red_groups_for(n_sb > 0u ? n_sb : 1u);
                    if (desc->rule == BM_WAVELET_SHRINK_BAYESSHRINK) {
                        [enc setComputePipelineState:c->sb_var_part];
                        [enc setBuffer:coeff_b offset:0u atIndex:0];
                        [enc setBuffer:red_b offset:0u atIndex:1];
                        [enc setBytes:&dp length:sizeof dp atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(dp.n_groups, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(WAV_RED_TG, 1u, 1u)];

                        [enc setComputePipelineState:c->sb_bayes_fin];
                        [enc setBuffer:red_b offset:0u atIndex:0];
                        [enc setBuffer:st_b offset:0u atIndex:1];
                        [enc setBytes:&dp length:sizeof dp atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(WAV_RED_TG, 1u, 1u)];
                    } else {
                        // SureShrink
                        const uint32_t ng_s = dp.n_groups > 128u ? 128u : dp.n_groups;
                        dp.n_groups = ng_s;
                        encode_zero_u32(enc, c, hist_b, 0u, 256u);
                        [enc setComputePipelineState:c->sb_sure_hist];
                        [enc setBuffer:coeff_b offset:0u atIndex:0];
                        [enc setBuffer:st_b offset:0u atIndex:1];
                        [enc setBuffer:hist_b offset:0u atIndex:2];
                        [enc setBuffer:s2_b offset:0u atIndex:3];
                        [enc setBuffer:tot_b offset:0u atIndex:4];
                        [enc setBytes:&dp length:sizeof dp atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(ng_s, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                        [enc setComputePipelineState:c->sb_sure_s2];
                        [enc setBuffer:coeff_b offset:0u atIndex:0];
                        [enc setBuffer:st_b offset:0u atIndex:1];
                        [enc setBuffer:s2_b offset:0u atIndex:2];
                        [enc setBytes:&dp length:sizeof dp atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(ng_s, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                        [enc setComputePipelineState:c->sb_sure_fin];
                        [enc setBuffer:hist_b offset:0u atIndex:0];
                        [enc setBuffer:s2_b offset:0u atIndex:1];
                        [enc setBuffer:tot_b offset:0u atIndex:2];
                        [enc setBuffer:st_b offset:0u atIndex:3];
                        [enc setBytes:&dp length:sizeof dp atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    }
                }
            }
        }

        // Fused Shrink + Multi-Level 2D IDWT (or explicit shrink + polyphase fallback).
        const size_t thr_off = offsetof(gpu_denoise_state, thr_table);
        const size_t zc_off = offsetof(gpu_denoise_state, zero_count);
        for (uint32_t step = 0u; step < desc->levels; step++) {
            const uint32_t l = desc->levels - 1u - step;
            const uint32_t lh = hs[l], lw = ws[l];
            const int use_tile =
                can_use_tile_2d(lh, lw, desc->family, desc->boundary);
            if (!use_tile) {
                const uint32_t nh = (lh + 1u) >> 1u, nw = (lw + 1u) >> 1u;
                const uint32_t rects[3][4] = {
                    {0u, nh, nw, lw}, {nh, lh, 0u, nw}, {nh, lh, nw, lw}};
                for (uint32_t band = 0u; band < 3u; band++) {
                    dp.r0 = rects[band][0]; dp.r1 = rects[band][1];
                    dp.c0 = rects[band][2]; dp.c1 = rects[band][3];
                    dp.sb_idx = l * 3u + band;
                    const uint32_t rh = dp.r1 - dp.r0, rw = dp.c1 - dp.c0;
                    if (rh == 0u || rw == 0u) continue;
                    [enc setComputePipelineState:c->apply_shrink_rect];
                    [enc setBuffer:coeff_b offset:0u atIndex:0];
                    [enc setBuffer:st_b offset:0u atIndex:1];
                    [enc setBuffer:st_b offset:zc_off atIndex:2];
                    [enc setBytes:&dp length:sizeof dp atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(rw, rh, 1u)
                        threadsPerThreadgroup:MTLSizeMake(rw < 16u ? rw : 16u,
                                                          rh < 16u ? rh : 16u,
                                                          1u)];
                }
            }
            const int final_lvl = (l == 0u);
            id<MTLBuffer> d_b = final_lvl ? out_b : tmp_b;
            size_t d_o = final_lvl ? out_off : 0u;
            const uint32_t d_rs = final_lvl ? W : lw;
            const uint32_t d_ps = final_lvl ? HW : (lh * lw);
            const uint32_t sh_fl =
                use_tile ? (1u | 16u | (want_stats ? 2u : 0u)) : 0u;
            encode_2d_level_step(enc, c, coeff_b, 0u, d_b, d_o,
                                 sc->_priv[WAV_SC_PRIV_6], st_b, thr_off, st_b,
                                 zc_off, st_b, b, b + 1u, lh, lw, W, HW, d_rs,
                                 d_ps, desc->family, desc->boundary, 1, sh_fl,
                                 (uint32_t)desc->thresh_mode, l * 3u, 0.0f,
                                 0.0f, 0.0f, 0.0f);
            if (!final_lvl) {
                encode_copy_rect(enc, c, tmp_b, 0u, coeff_b, 0u, b, b + 1u, lh,
                                 lw, lw, lh * lw, W, HW);
            }
        }
        if (want_stats) {
            [enc setComputePipelineState:c->denoise_acc_batch];
            [enc setBuffer:st_b offset:0u atIndex:0];
            [enc setBytes:&dp length:sizeof dp atIndex:1];
            [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        }
    }

    if (write_summary) {
        const uint32_t cnt = b_end - b_start;
        [enc setComputePipelineState:c->denoise_summary];
        [enc setBuffer:st_b offset:0u atIndex:0];
        [enc setBuffer:sum_b offset:sum_off atIndex:1];
        [enc setBytes:&cnt length:sizeof cnt atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

static uint32_t u32_log2(uint32_t v)
{
    uint32_t r = 0u;
    while (v > 1u) {
        v >>= 1u;
        r++;
    }
    return r;
}

static inline uint32_t fft_tg_sz(uint32_t n)
{
    uint32_t t = n >> 2u;
    if (t < 32u) t = 32u;
    if (t > 256u) t = 256u;
    return t;
}

static void encode_csmri_eval_obj(id<MTLComputeCommandEncoder> enc,
                                  wavelet_gpu_cache *c, BmWaveletScratch *sc,
                                  const bm_wavelet_cs_mri_desc *desc,
                                  const gpu_csmri_p *cp, id<MTLBuffer> x_re,
                                  id<MTLBuffer> x_im, uint32_t is_final)
{
    const uint32_t B = cp->batch, H = cp->h, W = cp->w;
    const uint32_t tgw = fft_tg_sz(W), tgh = fft_tg_sz(H);
    const size_t smw = (size_t)W * 8u, smh = (size_t)H * 8u;
    id<MTLBuffer> c0 = sc->_priv[WAV_SC_PRIV_7];
    id<MTLBuffer> c1 = sc->_priv[WAV_SC_PRIV_8];
    id<MTLBuffer> y_tr = sc->_priv[WAV_SC_PRIV_9];
    id<MTLBuffer> m_tr = sc->_priv[WAV_SC_PRIV_10];
    id<MTLBuffer> w_re = sc->_priv[WAV_SC_PRIV_11];
    id<MTLBuffer> w_im = sc->_priv[WAV_SC_PRIV_12];
    id<MTLBuffer> part = sc->_priv[WAV_SC_PRIV_13];
    id<MTLBuffer> st_b = sc->_sh[WAV_SC_SH_STATE];

    // Forward 2D FFT of x -> c1 (transposed [B, W, H] scaled by 1/sqrt(HW))
    const uint32_t mode0 = 0u;
    [enc setComputePipelineState:c->csmri_fft_rows];
    [enc setThreadgroupMemoryLength:smw atIndex:0];
    [enc setBuffer:x_re offset:0u atIndex:0];
    [enc setBuffer:x_im offset:0u atIndex:1];
    [enc setBuffer:c0 offset:0u atIndex:2];
    [enc setBytes:cp length:sizeof *cp atIndex:3];
    [enc setBytes:&mode0 length:sizeof mode0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(H, B, 1u)
        threadsPerThreadgroup:MTLSizeMake(tgw, 1u, 1u)];

    [enc setComputePipelineState:c->csmri_tr_f2];
    [enc setBuffer:c0 offset:0u atIndex:0];
    [enc setBuffer:c1 offset:0u atIndex:1];
    [enc setBytes:&B length:sizeof B atIndex:2];
    [enc setBytes:&H length:sizeof H atIndex:3];
    [enc setBytes:&W length:sizeof W atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((W + 15u) / 16u, (H + 15u) / 16u, B)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    const float dir_f = -1.0f, sc_f = cp->inv_sqrt_hw;
    [enc setComputePipelineState:c->csmri_fft_cols_tr];
    [enc setThreadgroupMemoryLength:smh atIndex:0];
    [enc setBuffer:c1 offset:0u atIndex:0];
    [enc setBytes:cp length:sizeof *cp atIndex:1];
    [enc setBytes:&dir_f length:sizeof dir_f atIndex:2];
    [enc setBytes:&sc_f length:sizeof sc_f atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(W, B, 1u)
        threadsPerThreadgroup:MTLSizeMake(tgh, 1u, 1u)];

    if (desc->lambda_w > 0.0f) {
        id<MTLBuffer> wtmp0 = sc->_priv[WAV_SC_PRIV_0];
        uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
        uint32_t ch = H, cw = W;
        for (uint32_t l = 0u; l < desc->levels; l++) {
            hs[l] = ch; ws[l] = cw;
            ch = (ch + 1u) >> 1u; cw = (cw + 1u) >> 1u;
        }
        const uint32_t HW = H * W;
        const int n_ch = (desc->flags & BM_WAVELET_CS_MRI_REAL_PROJ) ? 1 : 2;
        for (int ch_i = 0; ch_i < n_ch; ch_i++) {
            id<MTLBuffer> src_p = (ch_i == 0) ? x_re : x_im;
            id<MTLBuffer> dst_p = (ch_i == 0) ? w_re : w_im;
            for (uint32_t l = 0u; l < desc->levels; l++) {
                const uint32_t lh = hs[l], lw = ws[l];
                id<MTLBuffer> sb = (l == 0u) ? src_p : dst_p;
                id<MTLBuffer> db = (l == 0u) ? dst_p : wtmp0;
                const uint32_t d_rs = (l == 0u) ? W : lw;
                const uint32_t d_ps = (l == 0u) ? HW : (lh * lw);
                encode_2d_level_step(enc, c, sb, 0u, db, 0u, c0, nil, 0u, c0,
                                     0u, st_b, 0u, B, lh, lw, W, HW, d_rs, d_ps,
                                     desc->family, desc->boundary, 0, 0u, 0u,
                                     0u, 0.0f, 0.0f, 0.0f, 0.0f);
                if (l > 0u) {
                    encode_copy_rect(enc, c, wtmp0, 0u, dst_p, 0u, 0u, B, lh,
                                     lw, lw, lh * lw, W, HW);
                }
            }
        }
    }

    [enc setComputePipelineState:c->csmri_obj_part];
    [enc setBuffer:c1 offset:0u atIndex:0];
    [enc setBuffer:m_tr offset:0u atIndex:1];
    [enc setBuffer:y_tr offset:0u atIndex:2];
    [enc setBuffer:(desc->lambda_w > 0.0f ? w_re : x_re) offset:0u atIndex:3];
    [enc setBuffer:(desc->lambda_w > 0.0f ? w_im : x_im) offset:0u atIndex:4];
    [enc setBuffer:x_re offset:0u atIndex:5];
    [enc setBuffer:x_im offset:0u atIndex:6];
    [enc setBuffer:part offset:0u atIndex:7];
    [enc setBytes:cp length:sizeof *cp atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(cp->n_groups, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(WAV_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->csmri_obj_fin];
    [enc setBuffer:part offset:0u atIndex:0];
    [enc setBuffer:st_b offset:0u atIndex:1];
    [enc setBytes:&cp->n_groups length:sizeof cp->n_groups atIndex:2];
    [enc setBytes:&is_final length:sizeof is_final atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(WAV_RED_TG, 1u, 1u)];
}

static void encode_csmri_core(
    id<MTLComputeCommandEncoder> enc, wavelet_gpu_cache *c,
    BmWaveletScratch *sc, const bm_wavelet_cs_mri_desc *desc, uint32_t b_start,
    uint32_t b_end, id<MTLBuffer> k_b, size_t k_off, id<MTLBuffer> m_b,
    size_t m_off, id<MTLBuffer> xi_b, size_t xi_off, id<MTLBuffer> xo_b,
    size_t xo_off, id<MTLBuffer> sum_b, size_t sum_off, int want_obj,
    int write_summary)
{
    const uint32_t B = b_end - b_start;
    const uint32_t H = desc->height, W = desc->width, HW = H * W;
    const size_t slice_bytes = (size_t)HW * 8u;
    const size_t sub_k_off = k_off + (size_t)b_start * slice_bytes;
    const size_t sub_xi_off = xi_b != nil ? (xi_off + (size_t)b_start * slice_bytes) : 0u;
    const size_t sub_xo_off = xo_off + (size_t)b_start * slice_bytes;

    const float step = desc->step_size > 0.0f ? desc->step_size : 1.0f;
    const float thr_w = step * desc->lambda_w;
    const uint32_t tv_iters =
        (desc->lambda_tv > 0.0f)
            ? (desc->tv_iters > 0u ? desc->tv_iters
                                   : WAV_CS_MRI_DEFAULT_TV_ITERS)
            : 0u;
    const float tau_tv = step * desc->lambda_tv;
    const float inv_tau_tv = (tau_tv > 0.0f) ? (1.0f / tau_tv) : 0.0f;
    uint32_t ll_h = H, ll_w = W;
    for (uint32_t l = 0u; l < desc->levels; l++) {
        ll_h = (ll_h + 1u) >> 1u;
        ll_w = (ll_w + 1u) >> 1u;
    }
    const uint32_t ng = red_groups_for(B * HW);
    gpu_csmri_p cp = {B,
                      H,
                      W,
                      u32_log2(H),
                      u32_log2(W),
                      desc->levels,
                      desc->max_iters,
                      ll_h,
                      ll_w,
                      desc->flags | (xi_b != nil ? 4u : 0u),
                      ng,
                      0u,
                      (float)(1.0 / sqrt((double)H * (double)W)),
                      step,
                      thr_w,
                      tau_tv,
                      inv_tau_tv,
                      desc->lambda_w,
                      desc->lambda_tv,
                      0.0f};

    id<MTLBuffer> st_b = sc->_sh[WAV_SC_SH_STATE];
    id<MTLBuffer> x_re = sc->_priv[WAV_SC_PRIV_1];
    id<MTLBuffer> x_im = sc->_priv[WAV_SC_PRIV_2];
    id<MTLBuffer> z_re = sc->_priv[WAV_SC_PRIV_3];
    id<MTLBuffer> z_im = sc->_priv[WAV_SC_PRIV_4];
    id<MTLBuffer> u_re = sc->_priv[WAV_SC_PRIV_5];
    id<MTLBuffer> u_im = sc->_priv[WAV_SC_PRIV_6];
    id<MTLBuffer> c0 = sc->_priv[WAV_SC_PRIV_7];
    id<MTLBuffer> c1 = sc->_priv[WAV_SC_PRIV_8];
    id<MTLBuffer> y_tr = sc->_priv[WAV_SC_PRIV_9];
    id<MTLBuffer> m_tr = sc->_priv[WAV_SC_PRIV_10];
    id<MTLBuffer> tv_px = sc->_priv[WAV_SC_PRIV_11];
    id<MTLBuffer> tv_py = sc->_priv[WAV_SC_PRIV_12];
    id<MTLBuffer> tv_dw = sc->_priv[WAV_SC_PRIV_13];

    encode_zero_u32(enc, c, st_b, 0u,
                    (uint32_t)((sizeof(gpu_csmri_state) + 3u) / 4u));

    // Validate & transpose mask + k-space y ONCE before iterations.
    [enc setComputePipelineState:c->csmri_prep_mask];
    [enc setBuffer:m_b offset:m_off atIndex:0];
    [enc setBuffer:m_tr offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&cp length:sizeof cp atIndex:3];
    [enc dispatchThreads:MTLSizeMake(W, H, 1u)
        threadsPerThreadgroup:MTLSizeMake(W < 16u ? W : 16u, H < 16u ? H : 16u,
                                          1u)];

    [enc setComputePipelineState:c->csmri_prep_y_tr];
    [enc setBuffer:k_b offset:sub_k_off atIndex:0];
    [enc setBuffer:y_tr offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&cp length:sizeof cp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((W + 15u) / 16u, (H + 15u) / 16u, B)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    // Initialize x_0 & z_0.
    const uint32_t tgw = fft_tg_sz(W), tgh = fft_tg_sz(H);
    const size_t smw = (size_t)W * 8u, smh = (size_t)H * 8u;
    const uint32_t tot = B * HW;
    const uint32_t tg1d = tot < 256u ? tot : 256u;
    if (xi_b != nil) {
        [enc setComputePipelineState:c->csmri_copy_init];
        [enc setBuffer:xi_b offset:sub_xi_off atIndex:0];
        [enc setBuffer:x_re offset:0u atIndex:1];
        [enc setBuffer:x_im offset:0u atIndex:2];
        [enc setBuffer:z_re offset:0u atIndex:3];
        [enc setBuffer:z_im offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
        [enc dispatchThreads:MTLSizeMake(tot, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg1d, 1u, 1u)];
    } else {
        // Zero-filled adjoint: x_0 = F^*(M * y)
        [enc setComputePipelineState:c->csmri_mul_my];
        [enc setBuffer:k_b offset:sub_k_off atIndex:0];
        [enc setBuffer:m_b offset:m_off atIndex:1];
        [enc setBuffer:c0 offset:0u atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreads:MTLSizeMake(W, H, B)
            threadsPerThreadgroup:MTLSizeMake(W < 16u ? W : 16u,
                                              H < 16u ? H : 16u, 1u)];

        const uint32_t mode1 = 1u;
        [enc setComputePipelineState:c->csmri_fft_rows];
        [enc setThreadgroupMemoryLength:smw atIndex:0];
        [enc setBuffer:x_re offset:0u atIndex:0];
        [enc setBuffer:x_im offset:0u atIndex:1];
        [enc setBuffer:c0 offset:0u atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc setBytes:&mode1 length:sizeof mode1 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H, B, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgw, 1u, 1u)];

        [enc setComputePipelineState:c->csmri_tr_f2];
        [enc setBuffer:c0 offset:0u atIndex:0];
        [enc setBuffer:c1 offset:0u atIndex:1];
        [enc setBytes:&B length:sizeof B atIndex:2];
        [enc setBytes:&H length:sizeof H atIndex:3];
        [enc setBytes:&W length:sizeof W atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((W + 15u) / 16u, (H + 15u) / 16u,
                                              B)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        const float dir_i = 1.0f, sc_i = cp.inv_sqrt_hw;
        [enc setComputePipelineState:c->csmri_fft_cols_tr];
        [enc setThreadgroupMemoryLength:smh atIndex:0];
        [enc setBuffer:c1 offset:0u atIndex:0];
        [enc setBytes:&cp length:sizeof cp atIndex:1];
        [enc setBytes:&dir_i length:sizeof dir_i atIndex:2];
        [enc setBytes:&sc_i length:sizeof sc_i atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(W, B, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgh, 1u, 1u)];

        [enc setComputePipelineState:c->csmri_tr_f2];
        [enc setBuffer:c1 offset:0u atIndex:0];
        [enc setBuffer:c0 offset:0u atIndex:1];
        [enc setBytes:&B length:sizeof B atIndex:2];
        [enc setBytes:&W length:sizeof W atIndex:3];
        [enc setBytes:&H length:sizeof H atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((H + 15u) / 16u, (W + 15u) / 16u,
                                              B)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->csmri_copy_init];
        [enc setBuffer:c0 offset:0u atIndex:0];
        [enc setBuffer:x_re offset:0u atIndex:1];
        [enc setBuffer:x_im offset:0u atIndex:2];
        [enc setBuffer:z_re offset:0u atIndex:3];
        [enc setBuffer:z_im offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
        [enc dispatchThreads:MTLSizeMake(tot, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg1d, 1u, 1u)];
    }

    if (want_obj) {
        encode_csmri_eval_obj(enc, c, sc, desc, &cp, x_re, x_im, 0u);
    }

    const int real_proj = (desc->flags & BM_WAVELET_CS_MRI_REAL_PROJ) != 0u;
    const int thresh_ll = (desc->flags & BM_WAVELET_CS_MRI_THRESH_LL) != 0u;
    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
    {
        uint32_t ch = H, cw = W;
        for (uint32_t l = 0u; l < desc->levels; l++) {
            hs[l] = ch; ws[l] = cw;
            ch = (ch + 1u) >> 1u; cw = (cw + 1u) >> 1u;
        }
    }

    // Note: in FISTA loop, use c0 (buffer 7) and c1 (buffer 8) as 2D wavelet
    // ping-pong scratch so x_re..u_im (buffers 1..6) stay untouched!
    id<MTLBuffer> wtmp0 = sc->_priv[WAV_SC_PRIV_0];
    id<MTLBuffer> wtmp1 = sc->_priv[WAV_SC_PRIV_7]; // safe: FFT already done for this iter!

    double t_k = 1.0;
    for (uint32_t it = 0u; it < desc->max_iters; it++) {
        const double t_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_k * t_k));
        cp.beta = (float)((t_k - 1.0) / t_next);
        t_k = t_next;

        // 1. Fused Data-Fidelity Gradient: Row FFT -> Tr -> Col(FFT+Res+IFFT) -> Tr -> Row(IFFT+Grad)
        const uint32_t mode0 = 0u;
        [enc setComputePipelineState:c->csmri_fft_rows];
        [enc setThreadgroupMemoryLength:smw atIndex:0];
        [enc setBuffer:z_re offset:0u atIndex:0];
        [enc setBuffer:z_im offset:0u atIndex:1];
        [enc setBuffer:c0 offset:0u atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc setBytes:&mode0 length:sizeof mode0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H, B, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgw, 1u, 1u)];

        [enc setComputePipelineState:c->csmri_tr_f2];
        [enc setBuffer:c0 offset:0u atIndex:0];
        [enc setBuffer:c1 offset:0u atIndex:1];
        [enc setBytes:&B length:sizeof B atIndex:2];
        [enc setBytes:&H length:sizeof H atIndex:3];
        [enc setBytes:&W length:sizeof W atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((W + 15u) / 16u, (H + 15u) / 16u,
                                              B)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->csmri_col_res_tr];
        [enc setThreadgroupMemoryLength:smh atIndex:0];
        [enc setBuffer:c1 offset:0u atIndex:0];
        [enc setBuffer:m_tr offset:0u atIndex:1];
        [enc setBuffer:y_tr offset:0u atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(W, B, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgh, 1u, 1u)];

        [enc setComputePipelineState:c->csmri_tr_f2];
        [enc setBuffer:c1 offset:0u atIndex:0];
        [enc setBuffer:c0 offset:0u atIndex:1];
        [enc setBytes:&B length:sizeof B atIndex:2];
        [enc setBytes:&W length:sizeof W atIndex:3];
        [enc setBytes:&H length:sizeof H atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((H + 15u) / 16u, (W + 15u) / 16u,
                                              B)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->csmri_ifft_rows_grad];
        [enc setThreadgroupMemoryLength:smw atIndex:0];
        [enc setBuffer:c0 offset:0u atIndex:0];
        [enc setBuffer:z_re offset:0u atIndex:1];
        [enc setBuffer:z_im offset:0u atIndex:2];
        [enc setBuffer:u_re offset:0u atIndex:3];
        [enc setBuffer:u_im offset:0u atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(H, B, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgw, 1u, 1u)];

        // 2. Wavelet L1 Proximal: u = W^{-1}(S_{thr_w}(W(u))) on u_re (and u_im)
        if (thr_w > 0.0f) {
            const int n_ch = real_proj ? 1 : 2;
            for (int ch_i = 0; ch_i < n_ch; ch_i++) {
                id<MTLBuffer> ub = (ch_i == 0) ? u_re : u_im;
                // Forward DWT: ub -> wtmp0 (level 0), levels >= 1 ping-pong in wtmp0
                for (uint32_t l = 0u; l < desc->levels; l++) {
                    const uint32_t lh = hs[l], lw = ws[l];
                    id<MTLBuffer> sb = (l == 0u) ? ub : wtmp0;
                    id<MTLBuffer> db = (l == 0u) ? wtmp0 : wtmp1;
                    const uint32_t d_rs = (l == 0u) ? W : lw;
                    const uint32_t d_ps = (l == 0u) ? HW : (lh * lw);
                    encode_2d_level_step(enc, c, sb, 0u, db, 0u, c1, nil, 0u,
                                         c1, 0u, st_b, 0u, B, lh, lw, W, HW,
                                         d_rs, d_ps, desc->family,
                                         desc->boundary, 0, 0u, 0u, 0u, 0.0f,
                                         0.0f, 0.0f, 0.0f);
                    if (l > 0u) {
                        encode_copy_rect(enc, c, wtmp1, 0u, wtmp0, 0u, 0u, B,
                                         lh, lw, lw, lh * lw, W, HW);
                    }
                }
                // Check if all levels use fused tile IDWT; if not, apply soft_thresh explicitly.
                int all_tile = 1;
                for (uint32_t l = 0u; l < desc->levels; l++) {
                    if (!can_use_tile_2d(hs[l], ws[l], desc->family,
                                         desc->boundary)) {
                        all_tile = 0;
                        break;
                    }
                }
                if (!all_tile) {
                    [enc setComputePipelineState:c->csmri_soft_thresh];
                    [enc setBuffer:wtmp0 offset:0u atIndex:0];
                    [enc setBytes:&cp length:sizeof cp atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(W, H, B)
                        threadsPerThreadgroup:MTLSizeMake(W < 16u ? W : 16u,
                                                          H < 16u ? H : 16u,
                                                          1u)];
                }
                // Inverse IDWT: wtmp0 -> ub (fusing soft-threshold into tile loads when all_tile!)
                for (uint32_t step_l = 0u; step_l < desc->levels; step_l++) {
                    const uint32_t l = desc->levels - 1u - step_l;
                    const uint32_t lh = hs[l], lw = ws[l];
                    const int final_l = (l == 0u);
                    id<MTLBuffer> db = final_l ? ub : wtmp1;
                    const uint32_t d_rs = final_l ? W : lw;
                    const uint32_t d_ps = final_l ? HW : (lh * lw);
                    const uint32_t sh_fl = all_tile ? 1u : 0u;
                    const float t_ll_v =
                        (all_tile && thresh_ll && step_l == 0u) ? thr_w : 0.0f;
                    encode_2d_level_step(enc, c, wtmp0, 0u, db, 0u, c1, nil, 0u,
                                         c1, 0u, st_b, 0u, B, lh, lw, W, HW,
                                         d_rs, d_ps, desc->family,
                                         desc->boundary, 1, sh_fl, 0u, 0u,
                                         t_ll_v, thr_w, thr_w, thr_w);
                    if (!final_l) {
                        encode_copy_rect(enc, c, wtmp1, 0u, wtmp0, 0u, 0u, B,
                                         lh, lw, lw, lh * lw, W, HW);
                    }
                }
            }
        }

        // 3. Optional Chambolle TV Proximal
        if (tv_iters > 0u) {
            const int n_ch = real_proj ? 1 : 2;
            const uint32_t tx = W < 16u ? W : 16u;
            const uint32_t ty = H < 16u ? H : 16u;
            for (int ch_i = 0; ch_i < n_ch; ch_i++) {
                id<MTLBuffer> ub = (ch_i == 0) ? u_re : u_im;
                encode_zero_u32(enc, c, tv_px, 0u, tot);
                encode_zero_u32(enc, c, tv_py, 0u, tot);
                for (uint32_t ti = 0u; ti < tv_iters; ti++) {
                    [enc setComputePipelineState:c->csmri_tv_div];
                    [enc setBuffer:tv_px offset:0u atIndex:0];
                    [enc setBuffer:tv_py offset:0u atIndex:1];
                    [enc setBuffer:ub offset:0u atIndex:2];
                    [enc setBuffer:tv_dw offset:0u atIndex:3];
                    [enc setBytes:&cp length:sizeof cp atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(W, H, B)
                        threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];

                    [enc setComputePipelineState:c->csmri_tv_dual];
                    [enc setBuffer:tv_dw offset:0u atIndex:0];
                    [enc setBuffer:tv_px offset:0u atIndex:1];
                    [enc setBuffer:tv_py offset:0u atIndex:2];
                    [enc setBytes:&cp length:sizeof cp atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(W, H, B)
                        threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
                }
                [enc setComputePipelineState:c->csmri_tv_primal];
                [enc setBuffer:tv_px offset:0u atIndex:0];
                [enc setBuffer:tv_py offset:0u atIndex:1];
                [enc setBuffer:ub offset:0u atIndex:2];
                [enc setBytes:&cp length:sizeof cp atIndex:3];
                [enc dispatchThreads:MTLSizeMake(W, H, B)
                    threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
            }
        }

        // 4. Nesterov Acceleration Update
        [enc setComputePipelineState:c->csmri_nesterov];
        [enc setBuffer:u_re offset:0u atIndex:0];
        [enc setBuffer:u_im offset:0u atIndex:1];
        [enc setBuffer:x_re offset:0u atIndex:2];
        [enc setBuffer:x_im offset:0u atIndex:3];
        [enc setBuffer:z_re offset:0u atIndex:4];
        [enc setBuffer:z_im offset:0u atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
        [enc dispatchThreads:MTLSizeMake(tot, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg1d, 1u, 1u)];
    }

    // Pack complex output x_out + finite check.
    [enc setComputePipelineState:c->csmri_pack_out];
    [enc setBuffer:x_re offset:0u atIndex:0];
    [enc setBuffer:x_im offset:0u atIndex:1];
    [enc setBuffer:xo_b offset:sub_xo_off atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&cp length:sizeof cp atIndex:4];
    [enc dispatchThreads:MTLSizeMake(tot, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg1d, 1u, 1u)];

    if (want_obj) {
        encode_csmri_eval_obj(enc, c, sc, desc, &cp, x_re, x_im, 1u);
    }
    if (write_summary) {
        [enc setComputePipelineState:c->csmri_summary];
        [enc setBuffer:st_b offset:0u atIndex:0];
        [enc setBuffer:sum_b offset:sum_off atIndex:1];
        [enc setBytes:&desc->max_iters length:sizeof desc->max_iters atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

// ---------------------------------------------------------------------------
// Pre-Encode Scratch Allocators & Polyphase TG Bounds Checks
// ---------------------------------------------------------------------------

static bm_status check_2d_poly_limits(uint32_t h, uint32_t w, uint32_t levels,
                                      bm_wavelet_family fam,
                                      bm_wavelet_boundary bnd)
{
    uint32_t ch = h, cw = w;
    for (uint32_t l = 0u; l < levels; l++) {
        if (!can_use_tile_2d(ch, cw, fam, bnd) && (ch > 4096u || cw > 4096u)) {
            return BM_ERR_UNSUPPORTED;
        }
        ch = (ch + 1u) >> 1u;
        cw = (cw + 1u) >> 1u;
    }
    return BM_OK;
}

static bm_status check_3d_poly_limits(uint32_t d, uint32_t h, uint32_t w,
                                      uint32_t levels, bm_wavelet_family fam,
                                      bm_wavelet_boundary bnd)
{
    uint32_t cd = d, ch = h, cw = w;
    for (uint32_t l = 0u; l < levels; l++) {
        if (!can_use_tile_2d(ch, cw, fam, bnd) && (ch > 4096u || cw > 4096u)) {
            return BM_ERR_UNSUPPORTED;
        }
        if (!can_use_tile_1d(cd, fam, bnd) && cd > 2048u) {
            return BM_ERR_UNSUPPORTED;
        }
        cd = (cd + 1u) >> 1u;
        ch = (ch + 1u) >> 1u;
        cw = (cw + 1u) >> 1u;
    }
    return BM_OK;
}

static int alloc_1d_scratch(BmWaveletScratch *sc, id<MTLDevice> dev,
                            uint32_t cnt, uint32_t n, int need_sum)
{
    const size_t tmp_bytes =
        (n > 4096u) ? ((size_t)cnt * (size_t)n * sizeof(float)) : 64u;
    const size_t red_bytes =
        need_sum ? ((size_t)red_groups_for(cnt * n) * 8u) : 64u;
    return ensure_sh(sc, dev, WAV_SC_SH_STATE, 64u) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_0, tmp_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_2, red_bytes);
}

static int alloc_2d_scratch(BmWaveletScratch *sc, id<MTLDevice> dev,
                            uint32_t cnt, uint32_t h, uint32_t w,
                            uint32_t levels, bm_wavelet_family fam,
                            bm_wavelet_boundary bnd, int in_place, int inverse,
                            int need_sum)
{
    const size_t full_bytes =
        (size_t)cnt * (size_t)h * (size_t)w * sizeof(float);
    const uint32_t h1 = (h + 1u) >> 1u, w1 = (w + 1u) >> 1u;
    const size_t sub_bytes =
        (size_t)cnt * (size_t)h1 * (size_t)w1 * sizeof(float);
    const int need_full_t0 = in_place || (inverse && levels > 1u);
    const size_t t0_bytes =
        need_full_t0 ? full_bytes : (levels > 1u ? sub_bytes : 64u);
    int need_poly = 0;
    uint32_t ch = h, cw = w;
    for (uint32_t l = 0u; l < levels; l++) {
        if (!can_use_tile_2d(ch, cw, fam, bnd)) {
            need_poly = 1;
            break;
        }
        ch = (ch + 1u) >> 1u;
        cw = (cw + 1u) >> 1u;
    }
    const size_t t1_bytes = need_poly ? full_bytes : 64u;
    const size_t red_bytes =
        need_sum ? ((size_t)red_groups_for(cnt * h * w) * 8u) : 64u;
    return ensure_sh(sc, dev, WAV_SC_SH_STATE, 64u) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_0, t0_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_1, t1_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_2, red_bytes);
}

static int alloc_3d_scratch(BmWaveletScratch *sc, id<MTLDevice> dev, uint32_t d,
                            uint32_t h, uint32_t w, uint32_t levels,
                            bm_wavelet_family fam, bm_wavelet_boundary bnd,
                            uint32_t total_elems, int need_sum)
{
    const size_t vol_bytes =
        (size_t)d * (size_t)h * (size_t)w * sizeof(float);
    int need_poly = 0;
    uint32_t ch = h, cw = w;
    for (uint32_t l = 0u; l < levels; l++) {
        if (!can_use_tile_2d(ch, cw, fam, bnd)) {
            need_poly = 1;
            break;
        }
        ch = (ch + 1u) >> 1u;
        cw = (cw + 1u) >> 1u;
    }
    const size_t t1_bytes = need_poly ? vol_bytes : 64u;
    const size_t red_bytes =
        need_sum ? ((size_t)red_groups_for(total_elems) * 8u) : 64u;
    return ensure_sh(sc, dev, WAV_SC_SH_STATE, 64u) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_0, vol_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_1, t1_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_2, red_bytes);
}

static int alloc_denoise_scratch(BmWaveletScratch *sc, id<MTLDevice> dev,
                                 const bm_wavelet_denoise_2d_desc *desc,
                                 uint32_t cnt)
{
    const size_t full_bytes = (size_t)cnt * (size_t)desc->height *
                              (size_t)desc->width * sizeof(float);
    const uint32_t ng_max = red_groups_for(desc->height * desc->width);
    const size_t s2_bytes =
        (desc->rule == BM_WAVELET_SHRINK_SURESHRINK) ? (128u * 256u * 4u) : 64u;
    const size_t tot_bytes =
        (desc->rule == BM_WAVELET_SHRINK_SURESHRINK) ? (128u * 8u) : 64u;
    int need_poly = 0;
    uint32_t ch = desc->height, cw = desc->width;
    for (uint32_t l = 0u; l < desc->levels; l++) {
        if (!can_use_tile_2d(ch, cw, desc->family, desc->boundary)) {
            need_poly = 1;
            break;
        }
        ch = (ch + 1u) >> 1u;
        cw = (cw + 1u) >> 1u;
    }
    return ensure_sh(sc, dev, WAV_SC_SH_STATE,
                     sizeof(gpu_denoise_state) + 64u) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_0, full_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_1, full_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_2, (size_t)ng_max * 8u) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_3, 2048u * 4u) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_4, s2_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_5, tot_bytes) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_6, need_poly ? full_bytes : 64u);
}

static int alloc_csmri_scratch(BmWaveletScratch *sc, id<MTLDevice> dev,
                               const bm_wavelet_cs_mri_desc *desc, uint32_t cnt)
{
    const size_t hw = (size_t)desc->height * (size_t)desc->width;
    const size_t real_b = (size_t)cnt * hw * sizeof(float);
    const size_t cplx_b = (size_t)cnt * hw * 2u * sizeof(float);
    const size_t mask_b = hw * sizeof(float);
    const size_t ng = red_groups_for(cnt * (uint32_t)hw);
    const int need_tv_or_w = (desc->lambda_tv > 0.0f || desc->lambda_w > 0.0f);
    const size_t aux_b = need_tv_or_w ? real_b : 64u;
    const size_t dw_b =
        (real_b > ng * 8u) ? real_b : (ng * 8u);
    return ensure_sh(sc, dev, WAV_SC_SH_STATE,
                     sizeof(gpu_csmri_state) + 64u) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_0, real_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_1, real_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_2, real_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_3, real_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_4, real_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_5, real_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_6, real_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_7, cplx_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_8, cplx_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_9, cplx_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_10, mask_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_11, aux_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_12, aux_b) &&
           ensure_priv(sc, dev, WAV_SC_PRIV_13, dw_b);
}

static bm_status err_bits_to_status(uint32_t ef)
{
    if ((ef & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((ef & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Zero Host Waits, Per-Slot Event)
// ---------------------------------------------------------------------------

static bm_status encode_1d_public(bm_gpu_wavelet *ctx, void *cb,
                                  const bm_wavelet_1d_desc *desc, void *in_buf,
                                  size_t in_off, void *out_buf, size_t out_off,
                                  void *summary_buf, size_t summary_off,
                                  const bm_wavelet_params *params, int inverse)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_1d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t bytes =
            (size_t)desc->batch * (size_t)desc->n * sizeof(float);
        const size_t sum_bytes = BM_WAVELET_DWT_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(ib, in_off, bytes) ||
            !check_range4(ob, out_off, bytes) ||
            (sb != nil && !check_range4(sb, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        if (mtl_partial_overlap(ib, in_off, ob, out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (sb != nil) {
            mtl_range rs = {sb, summary_off, sum_bytes};
            mtl_range ri = {ib, in_off, bytes};
            mtl_range ro = {ob, out_off, bytes};
            if (mtl_ranges_overlap(rs, ri) || mtl_ranges_overlap(rs, ro)) {
                return BM_ERR_ARG;
            }
        }
        st = check_1d_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmWaveletScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!alloc_1d_scratch(sc, ctx->dev, desc->batch, desc->n, sb != nil)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_1d_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, ib, in_off,
                       ob, out_off, sb, summary_off, inverse, sb != nil);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_wavelet_dwt_1d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_1d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params)
{
    return encode_1d_public(ctx, cb, desc, in_buf, in_off, out_buf, out_off,
                            summary_buf, summary_off, params, 0);
}

bm_status bm_gpu_wavelet_idwt_1d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_1d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params)
{
    return encode_1d_public(ctx, cb, desc, in_buf, in_off, out_buf, out_off,
                            summary_buf, summary_off, params, 1);
}

static bm_status encode_2d_public(bm_gpu_wavelet *ctx, void *cb,
                                  const bm_wavelet_2d_desc *desc, void *in_buf,
                                  size_t in_off, void *out_buf, size_t out_off,
                                  void *summary_buf, size_t summary_off,
                                  const bm_wavelet_params *params, int inverse)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    st = check_2d_poly_limits(desc->height, desc->width, desc->levels,
                              desc->family, desc->boundary);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t bytes = (size_t)desc->batch * (size_t)desc->height *
                             (size_t)desc->width * sizeof(float);
        const size_t sum_bytes = BM_WAVELET_DWT_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(ib, in_off, bytes) ||
            !check_range4(ob, out_off, bytes) ||
            (sb != nil && !check_range4(sb, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        if (mtl_partial_overlap(ib, in_off, ob, out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (sb != nil) {
            mtl_range rs = {sb, summary_off, sum_bytes};
            mtl_range ri = {ib, in_off, bytes};
            mtl_range ro = {ob, out_off, bytes};
            if (mtl_ranges_overlap(rs, ri) || mtl_ranges_overlap(rs, ro)) {
                return BM_ERR_ARG;
            }
        }
        st = check_2d_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmWaveletScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        const int ip = (ib == ob && in_off == out_off);
        if (!alloc_2d_scratch(sc, ctx->dev, desc->batch, desc->height,
                              desc->width, desc->levels, desc->family,
                              desc->boundary, ip, inverse, sb != nil)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_2d_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, ib, in_off,
                       ob, out_off, sb, summary_off, inverse, sb != nil, 1);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_wavelet_dwt_2d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_2d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params)
{
    return encode_2d_public(ctx, cb, desc, in_buf, in_off, out_buf, out_off,
                            summary_buf, summary_off, params, 0);
}

bm_status bm_gpu_wavelet_idwt_2d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_2d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params)
{
    return encode_2d_public(ctx, cb, desc, in_buf, in_off, out_buf, out_off,
                            summary_buf, summary_off, params, 1);
}

static bm_status encode_3d_public(bm_gpu_wavelet *ctx, void *cb,
                                  const bm_wavelet_3d_desc *desc, void *in_buf,
                                  size_t in_off, void *out_buf, size_t out_off,
                                  void *summary_buf, size_t summary_off,
                                  const bm_wavelet_params *params, int inverse)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_3d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    st = check_3d_poly_limits(desc->depth, desc->height, desc->width,
                              desc->levels, desc->family, desc->boundary);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const uint32_t total_elems =
            desc->batch * desc->depth * desc->height * desc->width;
        const size_t bytes = (size_t)total_elems * sizeof(float);
        const size_t sum_bytes = BM_WAVELET_DWT_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(ib, in_off, bytes) ||
            !check_range4(ob, out_off, bytes) ||
            (sb != nil && !check_range4(sb, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        if (mtl_partial_overlap(ib, in_off, ob, out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (sb != nil) {
            mtl_range rs = {sb, summary_off, sum_bytes};
            mtl_range ri = {ib, in_off, bytes};
            mtl_range ro = {ob, out_off, bytes};
            if (mtl_ranges_overlap(rs, ri) || mtl_ranges_overlap(rs, ro)) {
                return BM_ERR_ARG;
            }
        }
        st = check_3d_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmWaveletScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!alloc_3d_scratch(sc, ctx->dev, desc->depth, desc->height,
                              desc->width, desc->levels, desc->family,
                              desc->boundary, total_elems, sb != nil)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_3d_levels_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, 0u,
                              ib, in_off, ob, out_off, sb, summary_off, inverse,
                              sb != nil, 1);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_wavelet_dwt_3d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_3d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params)
{
    return encode_3d_public(ctx, cb, desc, in_buf, in_off, out_buf, out_off,
                            summary_buf, summary_off, params, 0);
}

bm_status bm_gpu_wavelet_idwt_3d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_3d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params)
{
    return encode_3d_public(ctx, cb, desc, in_buf, in_off, out_buf, out_off,
                            summary_buf, summary_off, params, 1);
}

bm_status bm_gpu_wavelet_denoise_2d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_denoise_2d_desc *desc,
    void *in_buf, size_t in_off, void *out_buf, size_t out_off,
    void *summary_buf, size_t summary_off, const bm_wavelet_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_denoise_2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    st = check_2d_poly_limits(desc->height, desc->width, desc->levels,
                              desc->family, desc->boundary);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t bytes = (size_t)desc->batch * (size_t)desc->height *
                             (size_t)desc->width * sizeof(float);
        const size_t sum_bytes =
            BM_WAVELET_DENOISE_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(ib, in_off, bytes) ||
            !check_range4(ob, out_off, bytes) ||
            (sb != nil && !check_range4(sb, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        if (mtl_partial_overlap(ib, in_off, ob, out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (sb != nil) {
            mtl_range rs = {sb, summary_off, sum_bytes};
            mtl_range ri = {ib, in_off, bytes};
            mtl_range ro = {ob, out_off, bytes};
            if (mtl_ranges_overlap(rs, ri) || mtl_ranges_overlap(rs, ro)) {
                return BM_ERR_ARG;
            }
        }
        st = check_denoise_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmWaveletScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!alloc_denoise_scratch(sc, ctx->dev, desc, desc->batch)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_denoise_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, ib,
                            in_off, ob, out_off, sb, summary_off, sb != nil,
                            sb != nil);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_wavelet_cs_mri_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_cs_mri_desc *desc,
    void *kspace_buf, size_t kspace_off, void *mask_buf, size_t mask_off,
    void *x_init_buf, size_t x_init_off, void *x_out_buf, size_t x_out_off,
    void *summary_buf, size_t summary_off, const bm_wavelet_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_cs_mri_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)kspace_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mask_buf;
        id<MTLBuffer> xib = (__bridge id<MTLBuffer>)x_init_buf;
        id<MTLBuffer> xob = (__bridge id<MTLBuffer>)x_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t hw = (size_t)desc->height * (size_t)desc->width;
        const size_t mask_bytes = hw * sizeof(float);
        const size_t cplx_bytes = (size_t)desc->batch * hw * 2u * sizeof(float);
        const size_t sum_bytes =
            BM_WAVELET_CS_MRI_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(kb, kspace_off, cplx_bytes) ||
            !check_range4(mb, mask_off, mask_bytes) ||
            (xib != nil && !check_range4(xib, x_init_off, cplx_bytes)) ||
            !check_range4(xob, x_out_off, cplx_bytes) ||
            (sb != nil && !check_range4(sb, summary_off, sum_bytes))) {
            return BM_ERR_ARG;
        }
        mtl_range rk = {kb, kspace_off, cplx_bytes};
        mtl_range rm = {mb, mask_off, mask_bytes};
        mtl_range rxo = {xob, x_out_off, cplx_bytes};
        if (mtl_ranges_overlap(rxo, rk) || mtl_ranges_overlap(rxo, rm) ||
            (xib != nil &&
             mtl_partial_overlap(xib, x_init_off, xob, x_out_off, cplx_bytes))) {
            return BM_ERR_ARG;
        }
        if (sb != nil) {
            mtl_range rs = {sb, summary_off, sum_bytes};
            mtl_range rxi = {xib, x_init_off, xib != nil ? cplx_bytes : 0u};
            if (mtl_ranges_overlap(rs, rk) || mtl_ranges_overlap(rs, rm) ||
                mtl_ranges_overlap(rs, rxi) || mtl_ranges_overlap(rs, rxo)) {
                return BM_ERR_ARG;
            }
        }
        st = check_csmri_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmWaveletScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!alloc_csmri_scratch(sc, ctx->dev, desc, desc->batch)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_csmri_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, kb,
                          kspace_off, mb, mask_off, xib, x_init_off, xob,
                          x_out_off, sb, summary_off, sb != nil, sb != nil);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Synchronous Execution (AUTO / GPU / CPU / Whole-Machine HETERO)
// ---------------------------------------------------------------------------

static bm_wavelet_mode resolve_exec_mode(bm_wavelet_mode req, int any_priv,
                                         size_t total_bytes, uint32_t batch,
                                         int allow_hetero_b1)
{
    if (req == BM_WAVELET_GPU) return BM_WAVELET_GPU;
    if (req == BM_WAVELET_CPU) return BM_WAVELET_CPU;
    if (req == BM_WAVELET_HETERO) return BM_WAVELET_HETERO;
    // AUTO: never send private buffers to CPU!
    if (any_priv) return BM_WAVELET_GPU;
    if (total_bytes < (512u << 10)) return BM_WAVELET_CPU;
    if ((batch >= 2u || allow_hetero_b1) && total_bytes >= (8u << 20)) {
        return BM_WAVELET_HETERO;
    }
    return BM_WAVELET_GPU;
}

static bm_status sync_1d(bm_gpu_wavelet *ctx, const bm_wavelet_1d_desc *desc,
                         void *in_buf, void *out_buf,
                         const bm_wavelet_params *params, bm_wavelet_info *info,
                         int inverse)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_1d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (info != NULL) info->gpu_ns = 0.0;
    @autoreleasepool {
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t bytes =
            (size_t)desc->batch * (size_t)desc->n * sizeof(float);
        if (!check_range4(ib, 0u, bytes) || !check_range4(ob, 0u, bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ib) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_WAVELET_CPU || ctx->mode == BM_WAVELET_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_wavelet_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, bytes, desc->batch, 0);
        const uint32_t threads = params != NULL ? params->threads : 0u;
        if (eff == BM_WAVELET_CPU) {
            return bm_cpu_wavelet_1d_range_f32(
                desc, 0u, desc->batch, (const float *)ib.contents,
                (float *)ob.contents, inverse, threads);
        }
        st = check_1d_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_WAVELET_HETERO && desc->batch >= 2u) {
            const uint64_t step =
                cacheline_step_u64((uint64_t)desc->n * sizeof(float));
            const uint64_t key =
                mix_key(desc->batch, desc->n, desc->levels,
                        ((uint64_t)desc->family << 8) |
                            ((uint64_t)desc->boundary << 4) | (uint64_t)inverse);
            const double frac = hetero_choose_frac(
                ctx, WAV_OP_1D, key, (double)bytes, 0.58);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_wavelet_1d_range_f32(
                    desc, 0u, desc->batch, (const float *)ib.contents,
                    (float *)ob.contents, inverse, threads);
            }
            const uint32_t g_b = plan_hetero_split(desc->batch, step, frac);
            if (g_b > 0u && g_b < desc->batch) {
                BmWaveletScratch *sc = ctx->sync_scratch;
                if (!alloc_1d_scratch(sc, ctx->dev, g_b, desc->n, 0)) {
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
                encode_1d_core(enc, lazy_cache_get(ctx), sc, desc, 0u, g_b, ib, 0u, ob,
                               0u, nil, 0u, inverse, 0);
                [enc endEncoding];
                const int cal_wait = want_hetero_cal_wait(ctx, WAV_OP_1D, key);
                const uint64_t sig = (cal_wait || info != NULL) ? 0ull
                                                                : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_up = host_uptime_ns();
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];
                bm_status cst = bm_cpu_wavelet_1d_range_f32(
                    desc, g_b, desc->batch, (const float *)ib.contents,
                    (float *)ob.contents, inverse, threads);
                const uint64_t t_cpu = bm_cpu_now_ns() - t0;
                int gpu_early = 0;
                bm_status gst = BM_OK;
                if (sig == 0ull) {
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
                const uint64_t t_gpu_wall = bm_cpu_now_ns() - t0;
                uint32_t ef = 0u;
                if (gst == BM_OK) {
                    ef = *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
                    hetero_record(ctx, WAV_OP_1D, key,
                                  (double)g_b * (double)desc->n * 4.0,
                                  (double)(desc->batch - g_b) * (double)desc->n *
                                      4.0,
                                  t_up, cb, t_cpu, t_gpu_wall, sig == 0ull,
                                  gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                bm_status est = err_bits_to_status(ef);
                if (est != BM_OK) return est;
                return cst;
            }
        }
        // Pure GPU execution
        BmWaveletScratch *sc = ctx->sync_scratch;
        if (!alloc_1d_scratch(sc, ctx->dev, desc->batch, desc->n, 0)) {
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
        encode_1d_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, ib, 0u, ob,
                       0u, nil, 0u, inverse, 0);
        [enc endEncoding];
        double gns = 0.0;
        bm_status gst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        uint32_t ef = 0u;
        if (gst == BM_OK) {
            ef = *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
            if (info != NULL) info->gpu_ns = gns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return gst != BM_OK ? gst : err_bits_to_status(ef);
    }
}

bm_status bm_gpu_wavelet_dwt_1d_f32(bm_gpu_wavelet *ctx,
                                    const bm_wavelet_1d_desc *desc,
                                    void *in_buf, void *out_buf,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info)
{
    return sync_1d(ctx, desc, in_buf, out_buf, params, info, 0);
}

bm_status bm_gpu_wavelet_idwt_1d_f32(bm_gpu_wavelet *ctx,
                                     const bm_wavelet_1d_desc *desc,
                                     void *in_buf, void *out_buf,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info)
{
    return sync_1d(ctx, desc, in_buf, out_buf, params, info, 1);
}

static bm_status sync_2d(bm_gpu_wavelet *ctx, const bm_wavelet_2d_desc *desc,
                         void *in_buf, void *out_buf,
                         const bm_wavelet_params *params, bm_wavelet_info *info,
                         int inverse)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (info != NULL) info->gpu_ns = 0.0;
    @autoreleasepool {
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t plane = (size_t)desc->height * (size_t)desc->width;
        const size_t bytes = (size_t)desc->batch * plane * sizeof(float);
        if (!check_range4(ib, 0u, bytes) || !check_range4(ob, 0u, bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ib) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_WAVELET_CPU || ctx->mode == BM_WAVELET_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_wavelet_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, bytes, desc->batch, 0);
        const uint32_t threads = params != NULL ? params->threads : 0u;
        if (eff == BM_WAVELET_CPU) {
            return bm_cpu_wavelet_2d_range_f32(
                desc, 0u, desc->batch, (const float *)ib.contents,
                (float *)ob.contents, inverse, threads);
        }
        st = check_2d_poly_limits(desc->height, desc->width, desc->levels,
                                  desc->family, desc->boundary);
        if (st != BM_OK) return st;
        st = check_2d_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_WAVELET_HETERO && desc->batch >= 2u) {
            const uint64_t step =
                cacheline_step_u64((uint64_t)plane * sizeof(float));
            const uint64_t key =
                mix_key(desc->batch, ((uint64_t)desc->height << 20) | desc->width,
                        desc->levels,
                        ((uint64_t)desc->family << 8) |
                            ((uint64_t)desc->boundary << 4) | (uint64_t)inverse);
            const double frac = hetero_choose_frac(
                ctx, WAV_OP_2D, key, (double)bytes, 0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_wavelet_2d_range_f32(
                    desc, 0u, desc->batch, (const float *)ib.contents,
                    (float *)ob.contents, inverse, threads);
            }
            const uint32_t g_b = plan_hetero_split(desc->batch, step, frac);
            if (g_b > 0u && g_b < desc->batch) {
                BmWaveletScratch *sc = ctx->sync_scratch;
                if (!alloc_2d_scratch(sc, ctx->dev, g_b, desc->height,
                                      desc->width, desc->levels, desc->family,
                                      desc->boundary, ib == ob, inverse, 0)) {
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
                encode_2d_core(enc, lazy_cache_get(ctx), sc, desc, 0u, g_b, ib, 0u, ob,
                               0u, nil, 0u, inverse, 0, 1);
                [enc endEncoding];
                const int cal_wait = want_hetero_cal_wait(ctx, WAV_OP_2D, key);
                const uint64_t sig = (cal_wait || info != NULL) ? 0ull
                                                                : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_up = host_uptime_ns();
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];
                bm_status cst = bm_cpu_wavelet_2d_range_f32(
                    desc, g_b, desc->batch, (const float *)ib.contents,
                    (float *)ob.contents, inverse, threads);
                const uint64_t t_cpu = bm_cpu_now_ns() - t0;
                int gpu_early = 0;
                bm_status gst = BM_OK;
                if (sig == 0ull) {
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
                const uint64_t t_gpu_wall = bm_cpu_now_ns() - t0;
                uint32_t ef = 0u;
                if (gst == BM_OK) {
                    ef = *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
                    hetero_record(ctx, WAV_OP_2D, key,
                                  (double)g_b * (double)plane * 4.0,
                                  (double)(desc->batch - g_b) * (double)plane *
                                      4.0,
                                  t_up, cb, t_cpu, t_gpu_wall, sig == 0ull,
                                  gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                bm_status est = err_bits_to_status(ef);
                if (est != BM_OK) return est;
                return cst;
            }
        }
        // Pure GPU
        BmWaveletScratch *sc = ctx->sync_scratch;
        if (!alloc_2d_scratch(sc, ctx->dev, desc->batch, desc->height,
                              desc->width, desc->levels, desc->family,
                              desc->boundary, ib == ob, inverse, 0)) {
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
        encode_2d_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, ib, 0u, ob,
                       0u, nil, 0u, inverse, 0, 1);
        [enc endEncoding];
        double gns = 0.0;
        bm_status gst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        uint32_t ef = 0u;
        if (gst == BM_OK) {
            ef = *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
            if (info != NULL) info->gpu_ns = gns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return gst != BM_OK ? gst : err_bits_to_status(ef);
    }
}

bm_status bm_gpu_wavelet_dwt_2d_f32(bm_gpu_wavelet *ctx,
                                    const bm_wavelet_2d_desc *desc,
                                    void *in_buf, void *out_buf,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info)
{
    return sync_2d(ctx, desc, in_buf, out_buf, params, info, 0);
}

bm_status bm_gpu_wavelet_idwt_2d_f32(bm_gpu_wavelet *ctx,
                                     const bm_wavelet_2d_desc *desc,
                                     void *in_buf, void *out_buf,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info)
{
    return sync_2d(ctx, desc, in_buf, out_buf, params, info, 1);
}

static bm_status sync_3d(bm_gpu_wavelet *ctx, const bm_wavelet_3d_desc *desc,
                         void *in_buf, void *out_buf,
                         const bm_wavelet_params *params, bm_wavelet_info *info,
                         int inverse)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_3d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (info != NULL) info->gpu_ns = 0.0;
    @autoreleasepool {
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const uint32_t D = desc->depth, H = desc->height, W = desc->width;
        const uint32_t HW = H * W, DHW = D * HW;
        const size_t vol_bytes = (size_t)DHW * sizeof(float);
        const size_t bytes = (size_t)desc->batch * vol_bytes;
        if (!check_range4(ib, 0u, bytes) || !check_range4(ob, 0u, bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ib) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_WAVELET_CPU || ctx->mode == BM_WAVELET_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_wavelet_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, bytes, desc->batch, 1);
        const uint32_t threads = params != NULL ? params->threads : 0u;
        if (eff == BM_WAVELET_CPU) {
            return bm_cpu_wavelet_3d_batch_range_f32(
                desc, 0u, desc->batch, (const float *)ib.contents,
                (float *)ob.contents, inverse, threads);
        }
        st = check_3d_poly_limits(D, H, W, desc->levels, desc->family,
                                  desc->boundary);
        if (st != BM_OK) return st;
        st = check_3d_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        // Case 1: Batched 3D HETERO (batch >= 2) splits across whole volumes.
        if (eff == BM_WAVELET_HETERO && desc->batch >= 2u) {
            const uint64_t step = cacheline_step_u64((uint64_t)vol_bytes);
            const uint64_t key =
                mix_key(desc->batch, ((uint64_t)D << 24) | ((uint64_t)H << 12) | W,
                        desc->levels,
                        ((uint64_t)desc->family << 8) |
                            ((uint64_t)desc->boundary << 4) | (uint64_t)inverse);
            const double frac = hetero_choose_frac(
                ctx, WAV_OP_3D_BATCH, key, (double)bytes, 0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_wavelet_3d_batch_range_f32(
                    desc, 0u, desc->batch, (const float *)ib.contents,
                    (float *)ob.contents, inverse, threads);
            }
            const uint32_t g_b = plan_hetero_split(desc->batch, step, frac);
            if (g_b > 0u && g_b < desc->batch) {
                BmWaveletScratch *sc = ctx->sync_scratch;
                if (!alloc_3d_scratch(sc, ctx->dev, D, H, W, desc->levels,
                                      desc->family, desc->boundary, g_b * DHW,
                                      0)) {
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
                encode_3d_levels_core(enc, lazy_cache_get(ctx), sc, desc, 0u, g_b, 0u,
                                      ib, 0u, ob, 0u, nil, 0u, inverse, 0, 1);
                [enc endEncoding];
                const int cal_wait =
                    want_hetero_cal_wait(ctx, WAV_OP_3D_BATCH, key);
                const uint64_t sig = (cal_wait || info != NULL) ? 0ull
                                                                : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_up = host_uptime_ns();
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];
                bm_status cst = bm_cpu_wavelet_3d_batch_range_f32(
                    desc, g_b, desc->batch, (const float *)ib.contents,
                    (float *)ob.contents, inverse, threads);
                const uint64_t t_cpu = bm_cpu_now_ns() - t0;
                int gpu_early = 0;
                bm_status gst = BM_OK;
                if (sig == 0ull) {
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
                const uint64_t t_gpu_wall = bm_cpu_now_ns() - t0;
                uint32_t ef = 0u;
                if (gst == BM_OK) {
                    ef = *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
                    hetero_record(ctx, WAV_OP_3D_BATCH, key,
                                  (double)g_b * (double)vol_bytes,
                                  (double)(desc->batch - g_b) * (double)vol_bytes,
                                  t_up, cb, t_cpu, t_gpu_wall, sig == 0ull,
                                  gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                bm_status est = err_bits_to_status(ef);
                if (est != BM_OK) return est;
                return cst;
            }
        }

        // Case 2: Single-volume 3D HETERO (batch == 1) splits Level-0 XY by
        // 128B-disjoint Z-slabs [0, g_z) vs [g_z, D), and Level-0 Z by
        // 128B-disjoint Y-slabs [0, g_y) vs [g_y, H) when plane bytes % 128 == 0!
        if (eff == BM_WAVELET_HETERO && desc->batch == 1u && !inverse) {
            const uint64_t step_z =
                cacheline_step_u64((uint64_t)HW * sizeof(float));
            const uint64_t key_xy =
                mix_key(D, ((uint64_t)H << 20) | W, desc->levels,
                        ((uint64_t)desc->family << 8) |
                            ((uint64_t)desc->boundary << 4) | 0x10ull);
            const double frac_xy = hetero_choose_frac(
                ctx, WAV_OP_3D_XY, key_xy, (double)vol_bytes, 0.65);
            if (frac_xy <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_wavelet_3d_batch_range_f32(
                    desc, 0u, 1u, (const float *)ib.contents,
                    (float *)ob.contents, 0, threads);
            }
            const uint32_t g_z = plan_hetero_split(D, step_z, frac_xy);
            if (g_z > 0u && g_z < D) {
                BmWaveletScratch *sc = ctx->sync_scratch;
                if (!alloc_3d_scratch(sc, ctx->dev, D, H, W, desc->levels,
                                      desc->family, desc->boundary, DHW, 0) ||
                    !ensure_sh(sc, ctx->dev, WAV_SC_SH_HET0, vol_bytes)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLBuffer> mid_sh = sc->_sh[WAV_SC_SH_HET0];
                double tot_gns = 0.0;

                // Stage 1: Level-0 XY concurrently on GPU [0, g_z) + CPU [g_z, D) -> mid_sh
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 =
                    cb1 != nil ? [cb1 computeCommandEncoder] : nil;
                if (cb1 == nil || enc1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_zero_u32(enc1, lazy_cache_get(ctx), sc->_sh[WAV_SC_SH_STATE], 0u,
                                4u);
                encode_2d_level_step(
                    enc1, lazy_cache_get(ctx), ib, 0u, mid_sh, 0u,
                    sc->_priv[WAV_SC_PRIV_1], nil, 0u, sc->_priv[WAV_SC_PRIV_1],
                    0u, sc->_sh[WAV_SC_SH_STATE], 0u, g_z, H, W, W, HW, W, HW,
                    desc->family, desc->boundary, 0, 0u, 0u, 0u, 0.0f, 0.0f,
                    0.0f, 0.0f);
                [enc1 endEncoding];
                const int cw1 = want_hetero_cal_wait(ctx, WAV_OP_3D_XY, key_xy);
                const uint64_t sig1 =
                    (cw1 || info != NULL) ? 0ull : ++ctx->signal;
                if (sig1 != 0ull) [cb1 encodeSignalEvent:ctx->event value:sig1];
                const uint64_t t_up1 = host_uptime_ns();
                const uint64_t t0_1 = bm_cpu_now_ns();
                [cb1 commit];
                bm_status cst1 = bm_cpu_wavelet_3d_xy_range_f32(
                    desc, g_z, D, H, W, W, HW, W, HW,
                    (const float *)ib.contents, (float *)mid_sh.contents, 0,
                    threads);
                const uint64_t t_cpu1 = bm_cpu_now_ns() - t0_1;
                int ge1 = 0;
                bm_status gst1 = BM_OK;
                if (sig1 == 0ull) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) {
                        gst1 = BM_ERR_GPU;
                    } else if (info != NULL) {
                        const CFTimeInterval gs = cb1.GPUStartTime;
                        const CFTimeInterval ge = cb1.GPUEndTime;
                        tot_gns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    ge1 = (ctx->event.signaledValue >= sig1) ? 1 : 0;
                    gst1 = wait_event_spin(ctx, sig1);
                    if (gst1 == BM_OK &&
                        cb1.status == MTLCommandBufferStatusError) {
                        gst1 = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gw1 = bm_cpu_now_ns() - t0_1;
                if (gst1 != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return gst1;
                }
                uint32_t ef1 =
                    *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
                hetero_record(ctx, WAV_OP_3D_XY, key_xy,
                              (double)g_z * (double)HW * 4.0,
                              (double)(D - g_z) * (double)HW * 4.0, t_up1, cb1,
                              t_cpu1, t_gw1, sig1 == 0ull, ge1);
                if (err_bits_to_status(ef1) != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return err_bits_to_status(ef1);
                }
                if (cst1 != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return cst1;
                }

                // Stage 2: Level-0 Z concurrently on GPU [0, g_y) + CPU [g_y, H)
                // when plane bytes is 128B-aligned (strict inter-plane disjointness!).
                const int can_split_y = (((size_t)HW * sizeof(float)) & 127u) == 0u;
                uint32_t g_y = 0u;
                uint64_t key_z = 0ull;
                if (can_split_y) {
                    const uint64_t step_y =
                        cacheline_step_u64((uint64_t)W * sizeof(float));
                    key_z = mix_key(D, ((uint64_t)H << 20) | W, desc->levels,
                                    ((uint64_t)desc->family << 8) |
                                        ((uint64_t)desc->boundary << 4) |
                                        0x20ull);
                    const double frac_z = hetero_choose_frac(
                        ctx, WAV_OP_3D_Z, key_z, (double)vol_bytes, 0.65);
                    if (frac_z > 0.0) {
                        g_y = plan_hetero_split(H, step_y, frac_z);
                    }
                }
                if (g_y > 0u && g_y < H) {
                    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 =
                        cb2 != nil ? [cb2 computeCommandEncoder] : nil;
                    if (cb2 == nil || enc2 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    encode_zero_u32(enc2, lazy_cache_get(ctx), sc->_sh[WAV_SC_SH_STATE],
                                    0u, 4u);
                    encode_3d_z_step(enc2, lazy_cache_get(ctx), mid_sh, 0u, ob, 0u,
                                     sc->_sh[WAV_SC_SH_STATE], 0u, 0u, g_y, D,
                                     W, W, HW, DHW, W, HW, DHW, desc->family,
                                     desc->boundary, 0);
                    [enc2 endEncoding];
                    const int cw2 =
                        want_hetero_cal_wait(ctx, WAV_OP_3D_Z, key_z);
                    const uint64_t sig2 =
                        (cw2 || info != NULL) ? 0ull : ++ctx->signal;
                    if (sig2 != 0ull)
                        [cb2 encodeSignalEvent:ctx->event value:sig2];
                    const uint64_t t_up2 = host_uptime_ns();
                    const uint64_t t0_2 = bm_cpu_now_ns();
                    [cb2 commit];
                    bm_status cst2 = bm_cpu_wavelet_3d_z_range_f32(
                        desc, g_y, H, D, W, W, HW, W, HW,
                        (const float *)mid_sh.contents, (float *)ob.contents, 0,
                        threads);
                    const uint64_t t_cpu2 = bm_cpu_now_ns() - t0_2;
                    int ge2 = 0;
                    bm_status gst2 = BM_OK;
                    if (sig2 == 0ull) {
                        [cb2 waitUntilCompleted];
                        if (cb2.status != MTLCommandBufferStatusCompleted) {
                            gst2 = BM_ERR_GPU;
                        } else if (info != NULL) {
                            const CFTimeInterval gs = cb2.GPUStartTime;
                            const CFTimeInterval ge = cb2.GPUEndTime;
                            tot_gns +=
                                (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                        }
                    } else {
                        ge2 = (ctx->event.signaledValue >= sig2) ? 1 : 0;
                        gst2 = wait_event_spin(ctx, sig2);
                        if (gst2 == BM_OK &&
                            cb2.status == MTLCommandBufferStatusError) {
                            gst2 = BM_ERR_GPU;
                        }
                    }
                    const uint64_t t_gw2 = bm_cpu_now_ns() - t0_2;
                    if (gst2 != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return gst2;
                    }
                    uint32_t ef2 =
                        *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
                    hetero_record(ctx, WAV_OP_3D_Z, key_z,
                                  (double)g_y * (double)D * (double)W * 4.0,
                                  (double)(H - g_y) * (double)D * (double)W *
                                      4.0,
                                  t_up2, cb2, t_cpu2, t_gw2, sig2 == 0ull, ge2);
                    if (err_bits_to_status(ef2) != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return err_bits_to_status(ef2);
                    }
                    if (cst2 != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return cst2;
                    }
                    // Stage 3: Coarse levels 1..L-1 (1/8 volume) on GPU!
                    if (desc->levels > 1u) {
                        id<MTLCommandBuffer> cb3 = [ctx->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc3 =
                            cb3 != nil ? [cb3 computeCommandEncoder] : nil;
                        if (cb3 == nil || enc3 == nil) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_METAL;
                        }
                        encode_3d_levels_core(enc3, lazy_cache_get(ctx), sc, desc, 0u,
                                              1u, 1u, ob, 0u, ob, 0u, nil, 0u,
                                              0, 0, 1);
                        [enc3 endEncoding];
                        bm_status gst3 = commit_and_wait_locked(
                            ctx, cb3, 0, info != NULL ? &tot_gns : NULL);
                        if (gst3 != BM_OK) {
                            pthread_mutex_unlock(&ctx->lock);
                            return gst3;
                        }
                        uint32_t ef3 =
                            *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE]
                                 .contents;
                        if (err_bits_to_status(ef3) != BM_OK) {
                            pthread_mutex_unlock(&ctx->lock);
                            return err_bits_to_status(ef3);
                        }
                    }
                } else {
                    // Non-128B-plane odd volume: run Level-0 Z + coarse levels on GPU in 1 CB!
                    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 =
                        cb2 != nil ? [cb2 computeCommandEncoder] : nil;
                    if (cb2 == nil || enc2 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    encode_zero_u32(enc2, lazy_cache_get(ctx), sc->_sh[WAV_SC_SH_STATE],
                                    0u, 4u);
                    encode_3d_z_step(enc2, lazy_cache_get(ctx), mid_sh, 0u, ob, 0u,
                                     sc->_sh[WAV_SC_SH_STATE], 0u, 0u, H, D, W,
                                     W, HW, DHW, W, HW, DHW, desc->family,
                                     desc->boundary, 0);
                    if (desc->levels > 1u) {
                        encode_3d_levels_core(enc2, lazy_cache_get(ctx), sc, desc, 0u,
                                              1u, 1u, ob, 0u, ob, 0u, nil, 0u,
                                              0, 0, 0);
                    }
                    [enc2 endEncoding];
                    bm_status gst2 = commit_and_wait_locked(
                        ctx, cb2, 0, info != NULL ? &tot_gns : NULL);
                    if (gst2 != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return gst2;
                    }
                    uint32_t ef2 =
                        *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
                    if (err_bits_to_status(ef2) != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return err_bits_to_status(ef2);
                    }
                }
                if (info != NULL) info->gpu_ns = tot_gns;
                pthread_mutex_unlock(&ctx->lock);
                return BM_OK;
            }
        }

        // Pure GPU 3D
        BmWaveletScratch *sc = ctx->sync_scratch;
        if (!alloc_3d_scratch(sc, ctx->dev, D, H, W, desc->levels, desc->family,
                              desc->boundary, desc->batch * DHW, 0)) {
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
        encode_3d_levels_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, 0u,
                              ib, 0u, ob, 0u, nil, 0u, inverse, 0, 1);
        [enc endEncoding];
        double gns = 0.0;
        bm_status gst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        uint32_t ef = 0u;
        if (gst == BM_OK) {
            ef = *(const uint32_t *)sc->_sh[WAV_SC_SH_STATE].contents;
            if (info != NULL) info->gpu_ns = gns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return gst != BM_OK ? gst : err_bits_to_status(ef);
    }
}

bm_status bm_gpu_wavelet_dwt_3d_f32(bm_gpu_wavelet *ctx,
                                    const bm_wavelet_3d_desc *desc,
                                    void *in_buf, void *out_buf,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info)
{
    return sync_3d(ctx, desc, in_buf, out_buf, params, info, 0);
}

bm_status bm_gpu_wavelet_idwt_3d_f32(bm_gpu_wavelet *ctx,
                                     const bm_wavelet_3d_desc *desc,
                                     void *in_buf, void *out_buf,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info)
{
    return sync_3d(ctx, desc, in_buf, out_buf, params, info, 1);
}

bm_status bm_gpu_wavelet_denoise_2d_f32(bm_gpu_wavelet *ctx,
                                        const bm_wavelet_denoise_2d_desc *desc,
                                        void *in_buf, void *out_buf,
                                        const bm_wavelet_params *params,
                                        bm_wavelet_denoise_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_denoise_2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (info != NULL) memset(info, 0, sizeof *info);
    @autoreleasepool {
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t plane = (size_t)desc->height * (size_t)desc->width;
        const size_t bytes = (size_t)desc->batch * plane * sizeof(float);
        if (!check_range4(ib, 0u, bytes) || !check_range4(ob, 0u, bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ib) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_WAVELET_CPU || ctx->mode == BM_WAVELET_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_wavelet_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, bytes, desc->batch, 0);
        const uint32_t threads = params != NULL ? params->threads : 0u;
        if (eff == BM_WAVELET_CPU) {
            return bm_cpu_wavelet_denoise_2d_f32(
                desc, (const float *)ib.contents, (float *)ob.contents, params,
                info);
        }
        st = check_2d_poly_limits(desc->height, desc->width, desc->levels,
                                  desc->family, desc->boundary);
        if (st != BM_OK) return st;
        st = check_denoise_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_WAVELET_HETERO && desc->batch >= 2u) {
            const uint64_t step =
                cacheline_step_u64((uint64_t)plane * sizeof(float));
            const uint64_t key =
                mix_key(desc->batch, ((uint64_t)desc->height << 20) | desc->width,
                        desc->levels,
                        ((uint64_t)desc->family << 8) |
                            ((uint64_t)desc->rule << 4) |
                            (uint64_t)desc->thresh_mode);
            const double frac = hetero_choose_frac(
                ctx, WAV_OP_DENOISE, key, (double)bytes, 0.70);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_wavelet_denoise_2d_f32(
                    desc, (const float *)ib.contents, (float *)ob.contents,
                    params, info);
            }
            const uint32_t g_b = plan_hetero_split(desc->batch, step, frac);
            if (g_b > 0u && g_b < desc->batch) {
                BmWaveletScratch *sc = ctx->sync_scratch;
                if (!alloc_denoise_scratch(sc, ctx->dev, desc, g_b)) {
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
                encode_denoise_core(enc, lazy_cache_get(ctx), sc, desc, 0u, g_b, ib, 0u,
                                    ob, 0u, nil, 0u, info != NULL, 0);
                [enc endEncoding];
                const int cw =
                    want_hetero_cal_wait(ctx, WAV_OP_DENOISE, key);
                const uint64_t sig =
                    (cw || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_up = host_uptime_ns();
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];
                double csig = 0.0, cthr = 0.0, czf = 0.0;
                bm_status cst = bm_cpu_wavelet_denoise_2d_range_f32(
                    desc, g_b, desc->batch, (const float *)ib.contents,
                    (float *)ob.contents, threads, &csig, &cthr, &czf);
                const uint64_t t_cpu = bm_cpu_now_ns() - t0;
                int ge = 0;
                bm_status gst = BM_OK;
                double gns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        const CFTimeInterval gs = cb.GPUStartTime;
                        const CFTimeInterval ge_t = cb.GPUEndTime;
                        gns = (ge_t > gs && gs > 0.0) ? (ge_t - gs) * 1e9 : 0.0;
                    }
                } else {
                    ge = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gw = bm_cpu_now_ns() - t0;
                gpu_denoise_state st_copy;
                memset(&st_copy, 0, sizeof st_copy);
                if (gst == BM_OK) {
                    memcpy(&st_copy, sc->_sh[WAV_SC_SH_STATE].contents,
                           sizeof st_copy);
                    hetero_record(ctx, WAV_OP_DENOISE, key,
                                  (double)g_b * (double)plane * 4.0,
                                  (double)(desc->batch - g_b) * (double)plane *
                                      4.0,
                                  t_up, cb, t_cpu, t_gw, sig == 0ull, ge);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                bm_status est = err_bits_to_status(st_copy.err_flags);
                if (est != BM_OK) return est;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    const double inv_b = 1.0 / (double)desc->batch;
                    info->sigma_est = ((double)st_copy.acc_sigma + csig) * inv_b;
                    info->mean_threshold =
                        ((double)st_copy.acc_thr + cthr) * inv_b;
                    info->zero_frac = ((double)st_copy.acc_zfrac + czf) * inv_b;
                    info->gpu_ns = gns;
                }
                return BM_OK;
            }
        }
        // Pure GPU denoise
        BmWaveletScratch *sc = ctx->sync_scratch;
        if (!alloc_denoise_scratch(sc, ctx->dev, desc, desc->batch)) {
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
        encode_denoise_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, ib, 0u,
                            ob, 0u, nil, 0u, info != NULL, 0);
        [enc endEncoding];
        double gns = 0.0;
        bm_status gst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        gpu_denoise_state st_copy;
        memset(&st_copy, 0, sizeof st_copy);
        if (gst == BM_OK) {
            memcpy(&st_copy, sc->_sh[WAV_SC_SH_STATE].contents, sizeof st_copy);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (gst != BM_OK) return gst;
        bm_status est = err_bits_to_status(st_copy.err_flags);
        if (est != BM_OK) return est;
        if (info != NULL) {
            const double inv_b = 1.0 / (double)desc->batch;
            info->sigma_est = (double)st_copy.acc_sigma * inv_b;
            info->mean_threshold = (double)st_copy.acc_thr * inv_b;
            info->zero_frac = (double)st_copy.acc_zfrac * inv_b;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_wavelet_cs_mri_f32(bm_gpu_wavelet *ctx,
                                    const bm_wavelet_cs_mri_desc *desc,
                                    void *kspace_buf, void *mask_buf,
                                    void *x_init_buf, void *x_out_buf,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_cs_mri_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_wavelet_cs_mri_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_wavelet_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (info != NULL) memset(info, 0, sizeof *info);
    @autoreleasepool {
        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)kspace_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mask_buf;
        id<MTLBuffer> xib = (__bridge id<MTLBuffer>)x_init_buf;
        id<MTLBuffer> xob = (__bridge id<MTLBuffer>)x_out_buf;
        const size_t hw = (size_t)desc->height * (size_t)desc->width;
        const size_t mask_bytes = hw * sizeof(float);
        const size_t cplx_bytes = (size_t)desc->batch * hw * 2u * sizeof(float);
        if (!check_range4(kb, 0u, cplx_bytes) ||
            !check_range4(mb, 0u, mask_bytes) ||
            (xib != nil && !check_range4(xib, 0u, cplx_bytes)) ||
            !check_range4(xob, 0u, cplx_bytes)) {
            return BM_ERR_ARG;
        }
        if (xob == kb || xob == mb) return BM_ERR_ARG;
        const int any_priv = is_private_buf(kb) || is_private_buf(mb) ||
                             (xib != nil && is_private_buf(xib)) ||
                             is_private_buf(xob);
        if (any_priv &&
            (ctx->mode == BM_WAVELET_CPU || ctx->mode == BM_WAVELET_HETERO)) {
            return BM_ERR_ARG;
        }
        // Validate non-private mask upfront for exact CPU/GPU/HETERO parity!
        if (!is_private_buf(mb)) {
            const float *mp = (const float *)mb.contents;
            for (size_t i = 0u; i < hw; i++) {
                if (!isfinite(mp[i])) return BM_ERR_NONFINITE;
                if (mp[i] < 0.0f || mp[i] > 1.0f) return BM_ERR_RANGE;
            }
        }
        const bm_wavelet_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, cplx_bytes, desc->batch, 0);
        const uint32_t threads = params != NULL ? params->threads : 0u;
        if (eff == BM_WAVELET_CPU) {
            return bm_cpu_wavelet_cs_mri_f32(
                desc, (const float *)kb.contents, (const float *)mb.contents,
                xib != nil ? (const float *)xib.contents : NULL,
                (float *)xob.contents, params, info);
        }
        st = check_csmri_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_WAVELET_HETERO && desc->batch >= 2u) {
            const uint64_t step = cacheline_step_u64((uint64_t)hw * 8ull);
            const uint64_t key = mix_key(
                desc->batch, ((uint64_t)desc->height << 20) | desc->width,
                desc->max_iters,
                ((uint64_t)desc->family << 8) | ((uint64_t)desc->levels << 2) |
                    (desc->lambda_tv > 0.0f ? 1ull : 0ull));
            const double frac = hetero_choose_frac(
                ctx, WAV_OP_CS_MRI, key, (double)cplx_bytes * desc->max_iters,
                0.78);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_wavelet_cs_mri_f32(
                    desc, (const float *)kb.contents, (const float *)mb.contents,
                    xib != nil ? (const float *)xib.contents : NULL,
                    (float *)xob.contents, params, info);
            }
            const uint32_t g_b = plan_hetero_split(desc->batch, step, frac);
            if (g_b > 0u && g_b < desc->batch) {
                BmWaveletScratch *sc = ctx->sync_scratch;
                if (!alloc_csmri_scratch(sc, ctx->dev, desc, g_b)) {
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
                encode_csmri_core(enc, lazy_cache_get(ctx), sc, desc, 0u, g_b, kb, 0u,
                                  mb, 0u, xib, 0u, xob, 0u, nil, 0u,
                                  info != NULL, 0);
                [enc endEncoding];
                const int cw =
                    want_hetero_cal_wait(ctx, WAV_OP_CS_MRI, key);
                const uint64_t sig =
                    (cw || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_up = host_uptime_ns();
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];
                double coi = 0.0, cof = 0.0;
                bm_status cst = bm_cpu_wavelet_cs_mri_range_f32(
                    desc, g_b, desc->batch, (const float *)kb.contents,
                    (const float *)mb.contents,
                    xib != nil ? (const float *)xib.contents : NULL,
                    (float *)xob.contents, threads, info != NULL, &coi, &cof);
                const uint64_t t_cpu = bm_cpu_now_ns() - t0;
                int ge = 0;
                bm_status gst = BM_OK;
                double gns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        const CFTimeInterval gs = cb.GPUStartTime;
                        const CFTimeInterval ge_t = cb.GPUEndTime;
                        gns = (ge_t > gs && gs > 0.0) ? (ge_t - gs) * 1e9 : 0.0;
                    }
                } else {
                    ge = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gw = bm_cpu_now_ns() - t0;
                gpu_csmri_state st_copy;
                memset(&st_copy, 0, sizeof st_copy);
                if (gst == BM_OK) {
                    memcpy(&st_copy, sc->_sh[WAV_SC_SH_STATE].contents,
                           sizeof st_copy);
                    hetero_record(
                        ctx, WAV_OP_CS_MRI, key,
                        (double)g_b * (double)hw * 8.0 * desc->max_iters,
                        (double)(desc->batch - g_b) * (double)hw * 8.0 *
                            desc->max_iters,
                        t_up, cb, t_cpu, t_gw, sig == 0ull, ge);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                bm_status est = err_bits_to_status(st_copy.err_flags);
                if (est != BM_OK) return est;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    info->obj_init =
                        ((double)st_copy.obj_init_hi + st_copy.obj_init_lo) +
                        coi;
                    info->obj_final =
                        ((double)st_copy.obj_final_hi + st_copy.obj_final_lo) +
                        cof;
                    info->iters_done = desc->max_iters;
                    info->gpu_ns = gns;
                }
                return BM_OK;
            }
        }
        // Pure GPU CS-MRI
        BmWaveletScratch *sc = ctx->sync_scratch;
        if (!alloc_csmri_scratch(sc, ctx->dev, desc, desc->batch)) {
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
        encode_csmri_core(enc, lazy_cache_get(ctx), sc, desc, 0u, desc->batch, kb, 0u,
                          mb, 0u, xib, 0u, xob, 0u, nil, 0u, info != NULL, 0);
        [enc endEncoding];
        double gns = 0.0;
        bm_status gst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        gpu_csmri_state st_copy;
        memset(&st_copy, 0, sizeof st_copy);
        if (gst == BM_OK) {
            memcpy(&st_copy, sc->_sh[WAV_SC_SH_STATE].contents, sizeof st_copy);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (gst != BM_OK) return gst;
        bm_status est = err_bits_to_status(st_copy.err_flags);
        if (est != BM_OK) return est;
        if (info != NULL) {
            info->obj_init = (double)st_copy.obj_init_hi + st_copy.obj_init_lo;
            info->obj_final =
                (double)st_copy.obj_final_hi + st_copy.obj_final_lo;
            info->iters_done = desc->max_iters;
            info->gpu_ns = gns;
        }
        return BM_OK;
    }
}
