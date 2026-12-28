// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/timing.h>
#include <baremetal/tomo.h>

// Hidden CPU range helpers from src/cpu_tomo.c.
__attribute__((visibility("hidden"))) void
bm_tomo_tv_resolve_steps(const bm_tomo_tv_desc *desc, float *tau0_out,
                         float *sigma0_out, float *theta0_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_radon2d_f32_range(const bm_tomo_radon2d_desc *desc,
                              const float *img, const float *theta,
                              float *sino_out, uint32_t b_start, uint32_t b_end,
                              uint32_t a_start, uint32_t a_end,
                              uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_backproj2d_f32_row_range(const bm_tomo_radon2d_desc *desc,
                                     const float *sino_ready,
                                     const float *theta, float *img_out,
                                     uint32_t b_start, uint32_t b_end,
                                     uint32_t y_start, uint32_t y_end,
                                     uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_fbp2d_bp_f32_row_range(const bm_tomo_fbp2d_desc *desc,
                                   const float *sino_filt, const float *theta,
                                   float *img_out, uint32_t b_start,
                                   uint32_t b_end, uint32_t y_start,
                                   uint32_t y_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_sirt2d_f32_batch_range(const bm_tomo_sirt2d_desc *desc,
                                   const float *sino, const float *theta,
                                   float *img_io, uint32_t b_start,
                                   uint32_t b_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_fdk3d_bp_f32_z_range(const bm_tomo_fdk3d_desc *desc,
                                 const float *proj_filt, const float *theta,
                                 float *vol_out, uint32_t z_start,
                                 uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tomo_tv_denoise_f32_batch_range(const bm_tomo_tv_desc *desc,
                                       const float *f_in, float *u_out,
                                       uint32_t b_start, uint32_t b_end,
                                       uint32_t threads);

#define TOMO_PI 3.14159265358979323846264338327950288
#define TOMO_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TOMO_FBP2D_AUTO_CPU_MAX_WORK 131072ull
#define TOMO_RADON2D_AUTO_CPU_MAX_WORK 32768ull
#define TOMO_TV_AUTO_CPU_MAX_WORK 163840ull
#define TOMO_HETERO_CAL_CALLS 4u
#define TOMO_HETERO_RATE_WEIGHT 0.5
#define TOMO_HETERO_SNAP_RATIO 1.35
#define TOMO_HETERO_OH_CAP_NS 250000ull
#define TOMO_HETERO_HYSTERESIS 0.004
#define TOMO_HETERO_MIN_FRAC 0.15
#define TOMO_HETERO_MAX_FRAC 0.985
#define TOMO_MAX_SCRATCH_BYTES ((size_t)4u << 30)

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_tomo_mode m)
{
    return m >= BM_TOMO_AUTO && m <= BM_TOMO_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t a = stride_bytes & 127ull;
    uint64_t b = 128ull;
    while (a != 0ull) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 128ull / b;
}

static inline uint64_t shape_key_6(uint32_t a, uint32_t b, uint32_t c,
                                   uint32_t d, uint32_t e, uint32_t f)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0x517CC1B727220A95ull;
    h ^= (uint64_t)e * 0x2545F4914F6CDD1Dull;
    h ^= (uint64_t)f * 0x6A09E667F3BCC909ull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_fft_params {
    uint32_t n_rows;
    uint32_t n_det;
    uint32_t n_fft;
    uint32_t m;
    uint32_t log2_m;
    uint32_t filter;
    uint32_t fdk_cos;
    uint32_t det_v;
    float eff_pitch;
    float cutoff;
    float sdd;
    float du_pitch;
    float dv_pitch;
    float cu;
    float cv;
    uint32_t stage_s;
    uint32_t stage_inv;
    uint32_t pad0;
} gpu_fft_params;

typedef struct gpu_radon_params {
    uint32_t batch;
    uint32_t height;
    uint32_t width;
    uint32_t n_angles;
    uint32_t n_det;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t a_start;
    uint32_t a_count;
    uint32_t a_stride;
    uint32_t y_start;
    uint32_t y_count;
    float pix_size;
    float det_pitch;
    float det_offset;
    float ds;
    float bp_scale;
    float omega;
    float box_lo;
    float box_hi;
} gpu_radon_params;

typedef struct gpu_fdk_params {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_angles;
    uint32_t det_u;
    uint32_t det_v;
    uint32_t z_start;
    uint32_t z_count;
    float sid;
    float sdd;
    float det_u_pitch;
    float det_v_pitch;
    float det_u_offset;
    float det_v_offset;
    float vox_x;
    float vox_y;
    float vox_z;
    float bp_scale;
} gpu_fdk_params;

typedef struct gpu_tv_params {
    uint32_t batch;
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t first_iter;
    uint32_t last_iter;
    float lambda;
    float sigma;
    float tau;
    float inv_1pt;
    float theta;
    uint32_t align_flags;
    uint32_t pad0;
    uint32_t pad1;
} gpu_tv_params;

// ---------------------------------------------------------------------------
// MSL Shader Source 1: Trig, Baremetal FFT Ramp Filter, Radon2D, Backproj/FBP,
// SIRT
// ---------------------------------------------------------------------------

static NSString *tomo_2d_metal_source(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant float TOMO_PI_F = 3.14159265358979323846f;\n"
        "\n"
        "struct FftP {\n"
        "    uint n_rows, n_det, n_fft, m, log2_m, filter, fdk_cos, det_v;\n"
        "    float eff_pitch, cutoff, sdd, du_pitch, dv_pitch, cu, cv;\n"
        "    uint stage_s, stage_inv, pad0;\n"
        "};\n"
        "\n"
        "struct RadonP {\n"
        "    uint batch, height, width, n_angles, n_det;\n"
        "    uint b_start, b_count, a_start, a_count, a_stride;\n"
        "    uint y_start, y_count;\n"
        "    float pix_size, det_pitch, det_offset, ds;\n"
        "    float bp_scale, omega, box_lo, box_hi;\n"
        "};\n"
        "\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "\n"
        "static inline float2 twiddle_f(float ang) {\n"
        "    float c;\n"
        "    float s = precise::sincos(ang, c);\n"
        "    return float2(c, s);\n"
        "}\n"
        "\n"
        "static inline uint swz16(uint i) {\n"
        "    return i ^ (((i >> 4) ^ (i >> 8)) & 15u);\n"
        "}\n"
        "\n"
        "static inline uint bitrev_u(uint x, uint bits) {\n"
        "    return reverse_bits(x) >> (32u - bits);\n"
        "}\n"
        "\n"
        "static inline float ramp_weight(uint filter, uint k, uint n_fft, float eff_pitch, float cutoff) {\n"
        "    if (filter == 0u) return 1.0f;\n"
        "    if (k == 0u) return 0.0f;\n"
        "    float u = (2.0f * float(k)) / float(n_fft);\n"
        "    if (u > cutoff) return 0.0f;\n"
        "    float ramp = float(k) / (float(n_fft) * eff_pitch);\n"
        "    float v = u / cutoff;\n"
        "    float w = 1.0f;\n"
        "    if (filter == 2u) {\n"
        "        float x = 0.5f * TOMO_PI_F * v;\n"
        "        w = (x > 1e-6f) ? (precise::sin(x) / x) : 1.0f;\n"
        "    } else if (filter == 3u) {\n"
        "        w = precise::cos(0.5f * TOMO_PI_F * v);\n"
        "    } else if (filter == 4u) {\n"
        "        w = fma(0.46f, precise::cos(TOMO_PI_F * v), 0.54f);\n"
        "    } else if (filter == 5u) {\n"
        "        w = 0.5f * (1.0f + precise::cos(TOMO_PI_F * v));\n"
        "    }\n"
        "    return ramp * w;\n"
        "}\n"
        "\n"
        "kernel void tomo_precomp_trig(\n"
        "    device const float *theta [[buffer(0)]],\n"
        "    device float2 *trig [[buffer(1)]],\n"
        "    constant uint &n_angles [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= n_angles) return;\n"
        "    float c;\n"
        "    float s = precise::sincos(theta[gid], c);\n"
        "    trig[gid] = float2(c, s);\n"
        "}\n"
        "\n"
        "kernel void tomo_copy_f32(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    constant ulong &n [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    ulong idx = ulong(gid);\n"
        "    if (idx < n) dst[idx] = src[idx];\n"
        "}\n"
        "\n"
        "kernel void tomo_fill_const(\n"
        "    device float *dst [[buffer(0)]],\n"
        "    constant ulong &n [[buffer(1)]],\n"
        "    constant float &val [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    ulong idx = ulong(gid);\n"
        "    if (idx < n) dst[idx] = val;\n"
        "}\n"
        "\n"
        "// Direct FDK cosine cone-weighting when filter == BM_TOMO_FILTER_NONE.\n"
        "kernel void tomo_fdk_cos_only(\n"
        "    device const float *in_p [[buffer(0)]],\n"
        "    device float *out_p [[buffer(1)]],\n"
        "    constant FftP &P [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint iu = gid.x;\n"
        "    uint r = gid.y;\n"
        "    if (iu >= P.n_det || r >= P.n_rows) return;\n"
        "    uint iv = r % P.det_v;\n"
        "    float up = (float(iu) - P.cu) * P.du_pitch;\n"
        "    float vp = (float(iv) - P.cv) * P.dv_pitch;\n"
        "    float cw = P.sdd / precise::sqrt(fma(up, up, fma(vp, vp, P.sdd * P.sdd)));\n"
        "    ulong idx = ulong(r) * P.n_det + iu;\n"
        "    out_p[idx] = in_p[idx] * cw;\n"
        "}\n"
        "\n"
        "// Single-TG baremetal fused R2C FFT + ramp filter + C2R IFFT (n_fft <= 8192, M <= 4096).\n"
        "// Uses in-place bit-reversed DIT forward -> natural Hermitian multiply -> in-place DIF inverse.\n"
        "kernel void tomo_fft_filter_tg(\n"
        "    device const float *in_p [[buffer(0)]],\n"
        "    device float *out_p [[buffer(1)]],\n"
        "    constant FftP &P [[buffer(2)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint nt [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.n_rows) return;\n"
        "    const uint M = P.m;\n"
        "    const uint log2M = P.log2_m;\n"
        "    const uint n_det = P.n_det;\n"
        "    device const float *src = in_p + ulong(tgid) * n_det;\n"
        "    device float *dst = out_p + ulong(tgid) * n_det;\n"
        "\n"
        "    float base2 = 0.0f;\n"
        "    if (P.fdk_cos != 0u) {\n"
        "        uint iv = tgid % P.det_v;\n"
        "        float vp = (float(iv) - P.cv) * P.dv_pitch;\n"
        "        base2 = fma(P.sdd, P.sdd, vp * vp);\n"
        "    }\n"
        "\n"
        "    // 1. Load real pairs into bit-reversed XOR-swizzled TG memory.\n"
        "    for (uint i = lid; i < M; i += nt) {\n"
        "        uint e = i << 1u;\n"
        "        uint o = e + 1u;\n"
        "        float ve = 0.0f, vo = 0.0f;\n"
        "        if (e < n_det) {\n"
        "            ve = src[e];\n"
        "            if (P.fdk_cos != 0u) {\n"
        "                float up = (float(e) - P.cu) * P.du_pitch;\n"
        "                ve *= P.sdd / precise::sqrt(fma(up, up, base2));\n"
        "            }\n"
        "        }\n"
        "        if (o < n_det) {\n"
        "            vo = src[o];\n"
        "            if (P.fdk_cos != 0u) {\n"
        "                float up = (float(o) - P.cu) * P.du_pitch;\n"
        "                vo *= P.sdd / precise::sqrt(fma(up, up, base2));\n"
        "            }\n"
        "        }\n"
        "        sm[swz16(bitrev_u(i, log2M))] = float2(ve, vo);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // 2. Forward in-place DIT M-point complex FFT (radix-4 + optional radix-2).\n"
        "    uint step = 1u;\n"
        "    while (step * 4u <= M) {\n"
        "        uint q_cnt = M >> 2u;\n"
        "        float ang_step = -0.5f * TOMO_PI_F / float(step);\n"
        "        for (uint b = lid; b < q_cnt; b += nt) {\n"
        "            uint j = b & (step - 1u);\n"
        "            uint grp = b >> ctz(step);\n"
        "            uint base = (grp * step) << 2u;\n"
        "            uint i0 = swz16(base + j);\n"
        "            uint i1 = swz16(base + j + step);\n"
        "            uint i2 = swz16(base + j + (step << 1u));\n"
        "            uint i3 = swz16(base + j + 3u * step);\n"
        "            float2 x0 = sm[i0];\n"
        "            float2 x2 = sm[i1];\n"
        "            float2 x1 = sm[i2];\n"
        "            float2 x3 = sm[i3];\n"
        "            if (j > 0u) {\n"
        "                float ang = ang_step * float(j);\n"
        "                float2 w1 = twiddle_f(ang);\n"
        "                float2 w2 = twiddle_f(2.0f * ang);\n"
        "                float2 w3 = twiddle_f(3.0f * ang);\n"
        "                x1 = cmul(x1, w1);\n"
        "                x2 = cmul(x2, w2);\n"
        "                x3 = cmul(x3, w3);\n"
        "            }\n"
        "            float2 a0 = x0 + x2;\n"
        "            float2 a1 = x0 - x2;\n"
        "            float2 a2 = x1 + x3;\n"
        "            float2 a3 = x1 - x3;\n"
        "            sm[i0] = a0 + a2;\n"
        "            sm[i2] = a0 - a2;\n"
        "            sm[i1] = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "            sm[i3] = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        step <<= 2u;\n"
        "    }\n"
        "    if (step < M) {\n"
        "        uint half_m = M >> 1u;\n"
        "        float ang_step = -TOMO_PI_F / float(step);\n"
        "        for (uint b = lid; b < half_m; b += nt) {\n"
        "            uint j = b & (step - 1u);\n"
        "            uint grp = b >> ctz(step);\n"
        "            uint base = (grp * step) << 1u;\n"
        "            uint i0 = swz16(base + j);\n"
        "            uint i1 = swz16(base + j + step);\n"
        "            float2 x0 = sm[i0];\n"
        "            float2 x1 = sm[i1];\n"
        "            if (j > 0u) {\n"
        "                x1 = cmul(x1, twiddle_f(ang_step * float(j)));\n"
        "            }\n"
        "            sm[i0] = x0 + x1;\n"
        "            sm[i1] = x0 - x1;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // 3. Natural-order Hermitian real unpack -> ramp filter -> repack.\n"
        "    uint half_m = M >> 1u;\n"
        "    float rp_step = -2.0f * TOMO_PI_F / float(P.n_fft);\n"
        "    for (uint k = lid; k <= half_m; k += nt) {\n"
        "        if (k == 0u) {\n"
        "            uint i0 = swz16(0u);\n"
        "            float2 z0 = sm[i0];\n"
        "            float y0 = (z0.x + z0.y) * ramp_weight(P.filter, 0u, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "            float ym = (z0.x - z0.y) * ramp_weight(P.filter, M, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "            sm[i0] = float2(0.5f * (y0 + ym), 0.5f * (y0 - ym));\n"
        "        } else if (k == half_m) {\n"
        "            uint ih = swz16(half_m);\n"
        "            float hh = ramp_weight(P.filter, half_m, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "            sm[ih] = sm[ih] * hh;\n"
        "        } else {\n"
        "            uint mk = M - k;\n"
        "            uint ik = swz16(k);\n"
        "            uint imk = swz16(mk);\n"
        "            float2 a = sm[ik];\n"
        "            float2 b = sm[imk];\n"
        "            float2 bc = float2(b.x, -b.y);\n"
        "            float2 E = 0.5f * (a + bc);\n"
        "            float2 O = float2(0.5f * (a.y - bc.y), 0.5f * (bc.x - a.x));\n"
        "            float2 w = twiddle_f(rp_step * float(k));\n"
        "            float2 wO = cmul(w, O);\n"
        "            float2 Xk = E + wO;\n"
        "            float2 Xmk = E - wO;\n"
        "            float hk = ramp_weight(P.filter, k, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "            float hmk = ramp_weight(P.filter, mk, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "            float2 Yk = Xk * hk;\n"
        "            float2 Ymk = Xmk * hmk;\n"
        "            float2 Ey = 0.5f * (Yk + Ymk);\n"
        "            float2 d = 0.5f * (Yk - Ymk);\n"
        "            float2 Oy = cmul(float2(w.x, -w.y), d);\n"
        "            sm[ik] = float2(Ey.x - Oy.y, Ey.y + Oy.x);\n"
        "            sm[imk] = float2(Ey.x + Oy.y, Oy.x - Ey.y);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // 4. Inverse in-place DIF M-point complex FFT -> bit-reversed output.\n"
        "    uint rem = M;\n"
        "    while (rem >= 4u) {\n"
        "        uint q_step = rem >> 2u;\n"
        "        uint q_cnt = M >> 2u;\n"
        "        float ang_step = 0.5f * TOMO_PI_F / float(q_step);\n"
        "        for (uint b = lid; b < q_cnt; b += nt) {\n"
        "            uint j = b & (q_step - 1u);\n"
        "            uint grp = b >> ctz(q_step);\n"
        "            uint base = (grp * q_step) << 2u;\n"
        "            uint i0 = swz16(base + j);\n"
        "            uint i1 = swz16(base + j + q_step);\n"
        "            uint i2 = swz16(base + j + (q_step << 1u));\n"
        "            uint i3 = swz16(base + j + 3u * q_step);\n"
        "            float2 x0 = sm[i0];\n"
        "            float2 x1 = sm[i1];\n"
        "            float2 x2 = sm[i2];\n"
        "            float2 x3 = sm[i3];\n"
        "            float2 a0 = x0 + x2;\n"
        "            float2 a1 = x0 - x2;\n"
        "            float2 a2 = x1 + x3;\n"
        "            float2 a3 = x1 - x3;\n"
        "            float2 y0 = a0 + a2;\n"
        "            float2 y2 = a0 - a2;\n"
        "            float2 y1 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "            float2 y3 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "            if (j > 0u) {\n"
        "                float ang = ang_step * float(j);\n"
        "                y1 = cmul(y1, twiddle_f(ang));\n"
        "                y2 = cmul(y2, twiddle_f(2.0f * ang));\n"
        "                y3 = cmul(y3, twiddle_f(3.0f * ang));\n"
        "            }\n"
        "            sm[i0] = y0;\n"
        "            sm[i1] = y2;\n"
        "            sm[i2] = y1;\n"
        "            sm[i3] = y3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        rem >>= 2u;\n"
        "    }\n"
        "    if (rem == 2u) {\n"
        "        uint half_m2 = M >> 1u;\n"
        "        for (uint b = lid; b < half_m2; b += nt) {\n"
        "            uint base = b << 1u;\n"
        "            uint i0 = swz16(base);\n"
        "            uint i1 = swz16(base + 1u);\n"
        "            float2 x0 = sm[i0];\n"
        "            float2 x1 = sm[i1];\n"
        "            sm[i0] = x0 + x1;\n"
        "            sm[i1] = x0 - x1;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // 5. Store filtered real row (reading bit-reversed indices) scaled by 1/M.\n"
        "    float inv_m = 1.0f / float(M);\n"
        "    uint pairs = (n_det + 1u) >> 1u;\n"
        "    for (uint i = lid; i < pairs; i += nt) {\n"
        "        float2 v = sm[swz16(bitrev_u(i, log2M))] * inv_m;\n"
        "        uint e = i << 1u;\n"
        "        dst[e] = v.x;\n"
        "        if (e + 1u < n_det) dst[e + 1u] = v.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Global-memory Stockham radix-2 fallback for n_fft > 8192 (n_det > 4096).\n"
        "kernel void tomo_fft_pack_global(\n"
        "    device const float *in_p [[buffer(0)]],\n"
        "    device float2 *buf_a [[buffer(1)]],\n"
        "    constant FftP &P [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint i = gid.x;\n"
        "    uint r = gid.y;\n"
        "    if (i >= P.m || r >= P.n_rows) return;\n"
        "    device const float *src = in_p + ulong(r) * P.n_det;\n"
        "    float base2 = 0.0f;\n"
        "    if (P.fdk_cos != 0u) {\n"
        "        uint iv = r % P.det_v;\n"
        "        float vp = (float(iv) - P.cv) * P.dv_pitch;\n"
        "        base2 = fma(P.sdd, P.sdd, vp * vp);\n"
        "    }\n"
        "    uint e = i << 1u;\n"
        "    uint o = e + 1u;\n"
        "    float ve = 0.0f, vo = 0.0f;\n"
        "    if (e < P.n_det) {\n"
        "        ve = src[e];\n"
        "        if (P.fdk_cos != 0u) {\n"
        "            float up = (float(e) - P.cu) * P.du_pitch;\n"
        "            ve *= P.sdd / precise::sqrt(fma(up, up, base2));\n"
        "        }\n"
        "    }\n"
        "    if (o < P.n_det) {\n"
        "        vo = src[o];\n"
        "        if (P.fdk_cos != 0u) {\n"
        "            float up = (float(o) - P.cu) * P.du_pitch;\n"
        "            vo *= P.sdd / precise::sqrt(fma(up, up, base2));\n"
        "        }\n"
        "    }\n"
        "    buf_a[ulong(r) * P.m + i] = float2(ve, vo);\n"
        "}\n"
        "\n"
        "kernel void tomo_fft_stage_r2_global(\n"
        "    device const float2 *src [[buffer(0)]],\n"
        "    device float2 *dst [[buffer(1)]],\n"
        "    constant FftP &P [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint half_m = P.m >> 1u;\n"
        "    uint idx = gid.x;\n"
        "    uint r = gid.y;\n"
        "    if (idx >= half_m || r >= P.n_rows) return;\n"
        "    uint s = P.stage_s;\n"
        "    uint m_blk = half_m / s;\n"
        "    uint p = idx / s;\n"
        "    uint j = idx - p * s;\n"
        "    ulong row_off = ulong(r) * P.m;\n"
        "    float2 x0 = src[row_off + ulong(p) * s + j];\n"
        "    float2 x1 = src[row_off + ulong(p + m_blk) * s + j];\n"
        "    if (j > 0u) {\n"
        "        float sgn = (P.stage_inv != 0u) ? 1.0f : -1.0f;\n"
        "        x1 = cmul(x1, twiddle_f(sgn * TOMO_PI_F * float(j) / float(s)));\n"
        "    }\n"
        "    dst[row_off + ulong(2u * p) * s + j] = x0 + x1;\n"
        "    dst[row_off + ulong(2u * p + 1u) * s + j] = x0 - x1;\n"
        "}\n"
        "\n"
        "kernel void tomo_fft_herm_global(\n"
        "    device float2 *zbuf [[buffer(0)]],\n"
        "    constant FftP &P [[buffer(1)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint half_m = P.m >> 1u;\n"
        "    uint k = gid.x;\n"
        "    uint r = gid.y;\n"
        "    if (k > half_m || r >= P.n_rows) return;\n"
        "    ulong row_off = ulong(r) * P.m;\n"
        "    if (k == 0u) {\n"
        "        float2 z0 = zbuf[row_off];\n"
        "        float y0 = (z0.x + z0.y) * ramp_weight(P.filter, 0u, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "        float ym = (z0.x - z0.y) * ramp_weight(P.filter, P.m, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "        zbuf[row_off] = float2(0.5f * (y0 + ym), 0.5f * (y0 - ym));\n"
        "    } else if (k == half_m) {\n"
        "        float hh = ramp_weight(P.filter, half_m, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "        zbuf[row_off + half_m] = zbuf[row_off + half_m] * hh;\n"
        "    } else {\n"
        "        uint mk = P.m - k;\n"
        "        float2 a = zbuf[row_off + k];\n"
        "        float2 b = zbuf[row_off + mk];\n"
        "        float2 bc = float2(b.x, -b.y);\n"
        "        float2 E = 0.5f * (a + bc);\n"
        "        float2 O = float2(0.5f * (a.y - bc.y), 0.5f * (bc.x - a.x));\n"
        "        float2 w = twiddle_f(-2.0f * TOMO_PI_F * float(k) / float(P.n_fft));\n"
        "        float2 wO = cmul(w, O);\n"
        "        float hk = ramp_weight(P.filter, k, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "        float hmk = ramp_weight(P.filter, mk, P.n_fft, P.eff_pitch, P.cutoff);\n"
        "        float2 Yk = (E + wO) * hk;\n"
        "        float2 Ymk = (E - wO) * hmk;\n"
        "        float2 Ey = 0.5f * (Yk + Ymk);\n"
        "        float2 d = 0.5f * (Yk - Ymk);\n"
        "        float2 Oy = cmul(float2(w.x, -w.y), d);\n"
        "        zbuf[row_off + k] = float2(Ey.x - Oy.y, Ey.y + Oy.x);\n"
        "        zbuf[row_off + mk] = float2(Ey.x + Oy.y, Oy.x - Ey.y);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tomo_fft_unpack_global(\n"
        "    device const float2 *zbuf [[buffer(0)]],\n"
        "    device float *out_p [[buffer(1)]],\n"
        "    constant FftP &P [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint pairs = (P.n_det + 1u) >> 1u;\n"
        "    uint i = gid.x;\n"
        "    uint r = gid.y;\n"
        "    if (i >= pairs || r >= P.n_rows) return;\n"
        "    float2 v = zbuf[ulong(r) * P.m + i] * (1.0f / float(P.m));\n"
        "    device float *dst = out_p + ulong(r) * P.n_det;\n"
        "    uint e = i << 1u;\n"
        "    dst[e] = v.x;\n"
        "    if (e + 1u < P.n_det) dst[e + 1u] = v.y;\n"
        "}\n"
        "\n"
        "// ==================== 2D Radon, Exact Adjoint, FBP, SIRT ====================\n"
        "\n"
        "static inline bool clip_ray_box_g(float px0, float py0, float dx, float dy,\n"
        "                                  float lo_x, float hi_x, float lo_y, float hi_y,\n"
        "                                  thread float &s_lo, thread float &s_hi) {\n"
        "    float lo = -1e30f;\n"
        "    float hi = 1e30f;\n"
        "    if (fabs(dx) > 1e-12f) {\n"
        "        float inv = 1.0f / dx;\n"
        "        float t0 = (lo_x - px0) * inv;\n"
        "        float t1 = (hi_x - px0) * inv;\n"
        "        lo = max(lo, min(t0, t1));\n"
        "        hi = min(hi, max(t0, t1));\n"
        "    } else if (px0 <= lo_x || px0 >= hi_x) {\n"
        "        return false;\n"
        "    }\n"
        "    if (fabs(dy) > 1e-12f) {\n"
        "        float inv = 1.0f / dy;\n"
        "        float t0 = (lo_y - py0) * inv;\n"
        "        float t1 = (hi_y - py0) * inv;\n"
        "        lo = max(lo, min(t0, t1));\n"
        "        hi = min(hi, max(t0, t1));\n"
        "    } else if (py0 <= lo_y || py0 >= hi_y) {\n"
        "        return false;\n"
        "    }\n"
        "    if (lo > hi) return false;\n"
        "    s_lo = lo; s_hi = hi;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline float bilinear_img_zero_g(device const float *im, uint W, uint H,\n"
        "                                        float px, float py, bool ones_only) {\n"
        "    if (px <= -1.0f || px >= float(W) || py <= -1.0f || py >= float(H)) return 0.0f;\n"
        "    int x0 = int(clamp(floor(px), -1.0f, float(int(W) - 1)));\n"
        "    int y0 = int(clamp(floor(py), -1.0f, float(int(H) - 1)));\n"
        "    float fx = px - float(x0);\n"
        "    float fy = py - float(y0);\n"
        "    int x1 = x0 + 1;\n"
        "    int y1 = y0 + 1;\n"
        "    bool x0_ok = (x0 >= 0 && x0 < int(W));\n"
        "    bool x1_ok = (x1 >= 0 && x1 < int(W));\n"
        "    bool y0_ok = (y0 >= 0 && y0 < int(H));\n"
        "    bool y1_ok = (y1 >= 0 && y1 < int(H));\n"
        "    if (ones_only) {\n"
        "        float wx = (x0_ok ? (1.0f - fx) : 0.0f) + (x1_ok ? fx : 0.0f);\n"
        "        float wy = (y0_ok ? (1.0f - fy) : 0.0f) + (y1_ok ? fy : 0.0f);\n"
        "        return wx * wy;\n"
        "    }\n"
        "    float v0 = 0.0f;\n"
        "    if (y0_ok) {\n"
        "        ulong r0 = ulong(uint(y0)) * W;\n"
        "        float p00 = x0_ok ? im[r0 + uint(x0)] : 0.0f;\n"
        "        float p10 = x1_ok ? im[r0 + uint(x1)] : 0.0f;\n"
        "        v0 = fma(fx, p10 - p00, p00);\n"
        "    }\n"
        "    float v1 = 0.0f;\n"
        "    if (y1_ok) {\n"
        "        ulong r1 = ulong(uint(y1)) * W;\n"
        "        float p01 = x0_ok ? im[r1 + uint(x0)] : 0.0f;\n"
        "        float p11 = x1_ok ? im[r1 + uint(x1)] : 0.0f;\n"
        "        v1 = fma(fx, p11 - p01, p01);\n"
        "    }\n"
        "    return fma(fy, v1 - v0, v0);\n"
        "}\n"
        "\n"
        "static inline float eval_radon_ray_g(device const float *im, uint W, uint H,\n"
        "                                     float cx, float cy, float c, float sn, float t,\n"
        "                                     float ds_p, float ds, bool ones_only) {\n"
        "    float px0 = fma(t, c, cx);\n"
        "    float py0 = fma(t, sn, cy);\n"
        "    float dx = -sn;\n"
        "    float dy = c;\n"
        "    float s_lo = 0.0f, s_hi = 0.0f;\n"
        "    if (!clip_ray_box_g(px0, py0, dx, dy, -1.0f, float(W), -1.0f, float(H), s_lo, s_hi)) return 0.0f;\n"
        "    int k_lo = int(clamp(floor(s_lo / ds_p), -262144.0f, 262144.0f)) - 1;\n"
        "    int k_hi = int(clamp(ceil(s_hi / ds_p), -262144.0f, 262144.0f)) + 1;\n"
        "    float acc = 0.0f;\n"
        "    if (!ones_only && W >= 2u && H >= 2u) {\n"
        "        float in_lo = 0.0f, in_hi = 0.0f;\n"
        "        float max_x = float(W - 1u), max_y = float(H - 1u);\n"
        "        int k = k_lo;\n"
        "        if (clip_ray_box_g(px0, py0, dx, dy, 0.0f, max_x, 0.0f, max_y, in_lo, in_hi)) {\n"
        "            int ki_lo = max(k_lo, int(clamp(ceil(in_lo / ds_p), -262144.0f, 262144.0f)) + 1);\n"
        "            int ki_hi = min(k_hi, int(clamp(floor(in_hi / ds_p), -262144.0f, 262144.0f)) - 1);\n"
        "            if (ki_lo <= ki_hi) {\n"
        "                float step_x = ds_p * dx;\n"
        "                float step_y = ds_p * dy;\n"
        "                float px_a = fma(float(ki_lo), step_x, px0);\n"
        "                float py_a = fma(float(ki_lo), step_y, py0);\n"
        "                float px_b = fma(float(ki_hi), step_x, px0);\n"
        "                float py_b = fma(float(ki_hi), step_y, py0);\n"
        "                if (px_a >= 0.0f && px_a < max_x && py_a >= 0.0f && py_a < max_y &&\n"
        "                    px_b >= 0.0f && px_b < max_x && py_b >= 0.0f && py_b < max_y) {\n"
        "                    for (; k < ki_lo; k++) {\n"
        "                        float s = float(k) * ds_p;\n"
        "                        acc += bilinear_img_zero_g(im, W, H, fma(s, dx, px0), fma(s, dy, py0), false);\n"
        "                    }\n"
        "                    float max_x0 = float(W - 2u);\n"
        "                    float max_y0 = float(H - 2u);\n"
        "                    for (; k <= ki_hi; k++) {\n"
        "                        float fk = float(k);\n"
        "                        float px = fma(fk, step_x, px0);\n"
        "                        float py = fma(fk, step_y, py0);\n"
        "                        uint x0 = uint(clamp(floor(px), 0.0f, max_x0));\n"
        "                        uint y0 = uint(clamp(floor(py), 0.0f, max_y0));\n"
        "                        float fx = px - float(x0);\n"
        "                        float fy = py - float(y0);\n"
        "                        ulong r0 = ulong(y0) * W;\n"
        "                        ulong r1 = r0 + W;\n"
        "                        float p00 = im[r0 + x0];\n"
        "                        float v0 = fma(fx, im[r0 + x0 + 1u] - p00, p00);\n"
        "                        float p01 = im[r1 + x0];\n"
        "                        float v1 = fma(fx, im[r1 + x0 + 1u] - p01, p01);\n"
        "                        acc += fma(fy, v1 - v0, v0);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        for (; k <= k_hi; k++) {\n"
        "            float s = float(k) * ds_p;\n"
        "            acc += bilinear_img_zero_g(im, W, H, fma(s, dx, px0), fma(s, dy, py0), false);\n"
        "        }\n"
        "        return ds * acc;\n"
        "    }\n"
        "    for (int k = k_lo; k <= k_hi; k++) {\n"
        "        float s = float(k) * ds_p;\n"
        "        acc += bilinear_img_zero_g(im, W, H, fma(s, dx, px0), fma(s, dy, py0), ones_only);\n"
        "    }\n"
        "    return ds * acc;\n"
        "}\n"
        "\n"
        "kernel void tomo_radon2d(\n"
        "    device const float *img [[buffer(0)]],\n"
        "    device const float2 *trig [[buffer(1)]],\n"
        "    device float *sino [[buffer(2)]],\n"
        "    constant RadonP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint u = gid.x;\n"
        "    uint aloc = gid.y;\n"
        "    uint bloc = gid.z;\n"
        "    if (u >= P.n_det || aloc >= P.a_count || bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint a = P.a_start + aloc * P.a_stride;\n"
        "    if (a >= P.n_angles) return;\n"
        "    float2 cs = trig[a];\n"
        "    float cx = 0.5f * float(P.width - 1u);\n"
        "    float cy = 0.5f * float(P.height - 1u);\n"
        "    float cd = 0.5f * float(P.n_det - 1u) + P.det_offset;\n"
        "    float t = (float(u) - cd) * (P.det_pitch / P.pix_size);\n"
        "    float ds_p = P.ds / P.pix_size;\n"
        "    device const float *im = img + ulong(b) * P.height * P.width;\n"
        "    float val = eval_radon_ray_g(im, P.width, P.height, cx, cy, cs.x, cs.y, t, ds_p, P.ds, false);\n"
        "    sino[(ulong(b) * P.n_angles + a) * P.n_det + u] = val;\n"
        "}\n"
        "\n"
        "kernel void tomo_sirt_drow(\n"
        "    device const float2 *trig [[buffer(0)]],\n"
        "    device float *d_row [[buffer(1)]],\n"
        "    constant RadonP &P [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint u = gid.x;\n"
        "    uint a = gid.y;\n"
        "    if (u >= P.n_det || a >= P.n_angles) return;\n"
        "    float2 cs = trig[a];\n"
        "    float cx = 0.5f * float(P.width - 1u);\n"
        "    float cy = 0.5f * float(P.height - 1u);\n"
        "    float cd = 0.5f * float(P.n_det - 1u) + P.det_offset;\n"
        "    float t = (float(u) - cd) * (P.det_pitch / P.pix_size);\n"
        "    float ds_p = P.ds / P.pix_size;\n"
        "    float r1 = eval_radon_ray_g(d_row, P.width, P.height, cx, cy, cs.x, cs.y, t, ds_p, P.ds, true);\n"
        "    d_row[ulong(a) * P.n_det + u] = 1.0f / max(r1, 0.05f * P.ds);\n"
        "}\n"
        "\n"
        "kernel void tomo_sirt_res(\n"
        "    device const float *img [[buffer(0)]],\n"
        "    device const float *sino [[buffer(1)]],\n"
        "    device const float *d_row [[buffer(2)]],\n"
        "    device const float2 *trig [[buffer(3)]],\n"
        "    device float *res [[buffer(4)]],\n"
        "    constant RadonP &P [[buffer(5)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint u = gid.x;\n"
        "    uint aloc = gid.y;\n"
        "    uint bloc = gid.z;\n"
        "    if (u >= P.n_det || aloc >= P.a_count || bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint a = P.a_start + aloc * P.a_stride;\n"
        "    if (a >= P.n_angles) return;\n"
        "    float2 cs = trig[a];\n"
        "    float cx = 0.5f * float(P.width - 1u);\n"
        "    float cy = 0.5f * float(P.height - 1u);\n"
        "    float cd = 0.5f * float(P.n_det - 1u) + P.det_offset;\n"
        "    float t = (float(u) - cd) * (P.det_pitch / P.pix_size);\n"
        "    float ds_p = P.ds / P.pix_size;\n"
        "    device const float *im = img + ulong(b) * P.height * P.width;\n"
        "    float rx = eval_radon_ray_g(im, P.width, P.height, cx, cy, cs.x, cs.y, t, ds_p, P.ds, false);\n"
        "    ulong sidx = (ulong(b) * P.n_angles + a) * P.n_det + u;\n"
        "    ulong ridx = (ulong(bloc) * P.n_angles + a) * P.n_det + u;\n"
        "    res[ridx] = d_row[ulong(a) * P.n_det + u] * (sino[sidx] - rx);\n"
        "}\n"
        "\n"
        "static inline float adjoint_weight_fast_g(float dx_c, float dy_c,\n"
        "                                          float c, float sn, float t,\n"
        "                                          float step_x, float step_y,\n"
        "                                          int k0, int k1) {\n"
        "    float px0_rel = fma(t, c, -dx_c);\n"
        "    float py0_rel = fma(t, sn, -dy_c);\n"
        "    float w_sum = 0.0f;\n"
        "    for (int k = k0; k <= k1; k++) {\n"
        "        float fk = float(k);\n"
        "        float wx = max(0.0f, 1.0f - fabs(fma(fk, step_x, px0_rel)));\n"
        "        float wy = max(0.0f, 1.0f - fabs(fma(fk, step_y, py0_rel)));\n"
        "        w_sum = fma(wx, wy, w_sum);\n"
        "    }\n"
        "    return w_sum;\n"
        "}\n"
        "\n"
        "kernel void tomo_backproj2d_adj(\n"
        "    device const float *sino [[buffer(0)]],\n"
        "    device const float2 *trig [[buffer(1)]],\n"
        "    device float *img_out [[buffer(2)]],\n"
        "    constant RadonP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_cs[64];\n"
        "    uint x = gid.x;\n"
        "    uint yloc = gid.y;\n"
        "    uint bloc = gid.z;\n"
        "    bool active = (x < P.width && yloc < P.y_count && bloc < P.b_count);\n"
        "    uint y = P.y_start + yloc;\n"
        "    uint b = P.b_start + bloc;\n"
        "    float dx_c = float(x) - 0.5f * float(P.width - 1u);\n"
        "    float dy_c = float(y) - 0.5f * float(P.height - 1u);\n"
        "    float cd = 0.5f * float(P.n_det - 1u) + P.det_offset;\n"
        "    float pitch_p = P.det_pitch / P.pix_size;\n"
        "    float inv_pitch_p = 1.0f / pitch_p;\n"
        "    float ds_p = P.ds / P.pix_size;\n"
        "    float inv_ds_p = 1.0f / ds_p;\n"
        "    device const float *sb = sino + ulong(b) * P.n_angles * P.n_det;\n"
        "    uint n_sub = (P.n_angles - 1u - P.a_start) / P.a_stride + 1u;\n"
        "    float acc = 0.0f;\n"
        "    for (uint ai0 = 0u; ai0 < n_sub; ai0 += 64u) {\n"
        "        uint cnt = min(64u, n_sub - ai0);\n"
        "        if (lid < cnt) {\n"
        "            s_cs[lid] = trig[P.a_start + (ai0 + lid) * P.a_stride];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint kk = 0u; kk < cnt; kk++) {\n"
        "                uint a = P.a_start + (ai0 + kk) * P.a_stride;\n"
        "                float2 cs = s_cs[kk];\n"
        "                float c = cs.x, sn = cs.y;\n"
        "                float t_xy = fma(dx_c, c, dy_c * sn);\n"
        "                float s_xy = fma(-dx_c, sn, dy_c * c);\n"
        "                float r_th = fabs(c) + fabs(sn);\n"
        "                float r_pad = r_th + 1e-3f;\n"
        "                int u0 = max(0, int(clamp(floor(fma(t_xy - r_pad, inv_pitch_p, cd)), -1.0f, float(P.n_det))));\n"
        "                int u1 = min(int(P.n_det) - 1, int(clamp(ceil(fma(t_xy + r_pad, inv_pitch_p, cd)), -1.0f, float(P.n_det))));\n"
        "                int k0 = int(clamp(floor((s_xy - r_pad) * inv_ds_p), -262144.0f, 262144.0f));\n"
        "                int k1 = int(clamp(ceil((s_xy + r_pad) * inv_ds_p), -262144.0f, 262144.0f));\n"
        "                float step_x = -sn * ds_p;\n"
        "                float step_y = c * ds_p;\n"
        "                device const float *srow = sb + ulong(a) * P.n_det;\n"
        "                for (int u = u0; u <= u1; u++) {\n"
        "                    float t_u = (float(u) - cd) * pitch_p;\n"
        "                    float w = adjoint_weight_fast_g(dx_c, dy_c, c, sn, t_u, step_x, step_y, k0, k1);\n"
        "                    acc = fma(w, srow[u], acc);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        img_out[(ulong(b) * P.height + y) * P.width + x] = P.ds * acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tomo_sirt_dcol(\n"
        "    device const float2 *trig [[buffer(0)]],\n"
        "    device float *d_col [[buffer(1)]],\n"
        "    constant RadonP &P [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_cs[64];\n"
        "    uint x = gid.x;\n"
        "    uint y = gid.y;\n"
        "    bool active = (x < P.width && y < P.height);\n"
        "    float dx_c = float(x) - 0.5f * float(P.width - 1u);\n"
        "    float dy_c = float(y) - 0.5f * float(P.height - 1u);\n"
        "    float cd = 0.5f * float(P.n_det - 1u) + P.det_offset;\n"
        "    float pitch_p = P.det_pitch / P.pix_size;\n"
        "    float inv_pitch_p = 1.0f / pitch_p;\n"
        "    float ds_p = P.ds / P.pix_size;\n"
        "    float inv_ds_p = 1.0f / ds_p;\n"
        "    uint n_sub = (P.n_angles - 1u - P.a_start) / P.a_stride + 1u;\n"
        "    float acc = 0.0f;\n"
        "    for (uint ai0 = 0u; ai0 < n_sub; ai0 += 64u) {\n"
        "        uint cnt = min(64u, n_sub - ai0);\n"
        "        if (lid < cnt) {\n"
        "            s_cs[lid] = trig[P.a_start + (ai0 + lid) * P.a_stride];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint kk = 0u; kk < cnt; kk++) {\n"
        "                float2 cs = s_cs[kk];\n"
        "                float c = cs.x, sn = cs.y;\n"
        "                float t_xy = fma(dx_c, c, dy_c * sn);\n"
        "                float s_xy = fma(-dx_c, sn, dy_c * c);\n"
        "                float r_th = fabs(c) + fabs(sn);\n"
        "                float r_pad = r_th + 1e-3f;\n"
        "                int u0 = max(0, int(clamp(floor(fma(t_xy - r_pad, inv_pitch_p, cd)), -1.0f, float(P.n_det))));\n"
        "                int u1 = min(int(P.n_det) - 1, int(clamp(ceil(fma(t_xy + r_pad, inv_pitch_p, cd)), -1.0f, float(P.n_det))));\n"
        "                int k0 = int(clamp(floor((s_xy - r_pad) * inv_ds_p), -262144.0f, 262144.0f));\n"
        "                int k1 = int(clamp(ceil((s_xy + r_pad) * inv_ds_p), -262144.0f, 262144.0f));\n"
        "                float step_x = -sn * ds_p;\n"
        "                float step_y = c * ds_p;\n"
        "                for (int u = u0; u <= u1; u++) {\n"
        "                    float t_u = (float(u) - cd) * pitch_p;\n"
        "                    acc += adjoint_weight_fast_g(dx_c, dy_c, c, sn, t_u, step_x, step_y, k0, k1);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        float c1 = P.ds * acc;\n"
        "        d_col[ulong(y) * P.width + x] = 1.0f / max(c1, 0.05f * P.ds);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tomo_sirt_upd(\n"
        "    device const float *res [[buffer(0)]],\n"
        "    device const float *d_col [[buffer(1)]],\n"
        "    device const float2 *trig [[buffer(2)]],\n"
        "    device float *img_io [[buffer(3)]],\n"
        "    constant RadonP &P [[buffer(4)]],\n"
        "    uint3 gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_cs[64];\n"
        "    uint x = gid.x;\n"
        "    uint y = gid.y;\n"
        "    uint bloc = gid.z;\n"
        "    bool active = (x < P.width && y < P.height && bloc < P.b_count);\n"
        "    uint b = P.b_start + bloc;\n"
        "    float dx_c = float(x) - 0.5f * float(P.width - 1u);\n"
        "    float dy_c = float(y) - 0.5f * float(P.height - 1u);\n"
        "    float cd = 0.5f * float(P.n_det - 1u) + P.det_offset;\n"
        "    float pitch_p = P.det_pitch / P.pix_size;\n"
        "    float inv_pitch_p = 1.0f / pitch_p;\n"
        "    float ds_p = P.ds / P.pix_size;\n"
        "    float inv_ds_p = 1.0f / ds_p;\n"
        "    device const float *rb = res + ulong(bloc) * P.n_angles * P.n_det;\n"
        "    uint n_sub = (P.n_angles - 1u - P.a_start) / P.a_stride + 1u;\n"
        "    float acc = 0.0f;\n"
        "    for (uint ai0 = 0u; ai0 < n_sub; ai0 += 64u) {\n"
        "        uint cnt = min(64u, n_sub - ai0);\n"
        "        if (lid < cnt) {\n"
        "            s_cs[lid] = trig[P.a_start + (ai0 + lid) * P.a_stride];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint kk = 0u; kk < cnt; kk++) {\n"
        "                uint a = P.a_start + (ai0 + kk) * P.a_stride;\n"
        "                float2 cs = s_cs[kk];\n"
        "                float c = cs.x, sn = cs.y;\n"
        "                float t_xy = fma(dx_c, c, dy_c * sn);\n"
        "                float s_xy = fma(-dx_c, sn, dy_c * c);\n"
        "                float r_th = fabs(c) + fabs(sn);\n"
        "                float r_pad = r_th + 1e-3f;\n"
        "                int u0 = max(0, int(clamp(floor(fma(t_xy - r_pad, inv_pitch_p, cd)), -1.0f, float(P.n_det))));\n"
        "                int u1 = min(int(P.n_det) - 1, int(clamp(ceil(fma(t_xy + r_pad, inv_pitch_p, cd)), -1.0f, float(P.n_det))));\n"
        "                int k0 = int(clamp(floor((s_xy - r_pad) * inv_ds_p), -262144.0f, 262144.0f));\n"
        "                int k1 = int(clamp(ceil((s_xy + r_pad) * inv_ds_p), -262144.0f, 262144.0f));\n"
        "                float step_x = -sn * ds_p;\n"
        "                float step_y = c * ds_p;\n"
        "                device const float *rrow = rb + ulong(a) * P.n_det;\n"
        "                for (int u = u0; u <= u1; u++) {\n"
        "                    float t_u = (float(u) - cd) * pitch_p;\n"
        "                    float w = adjoint_weight_fast_g(dx_c, dy_c, c, sn, t_u, step_x, step_y, k0, k1);\n"
        "                    acc = fma(w, rrow[u], acc);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        ulong idx = (ulong(b) * P.height + y) * P.width + x;\n"
        "        float dc = d_col[ulong(y) * P.width + x];\n"
        "        float upd = fma(P.omega * dc, P.ds * acc, img_io[idx]);\n"
        "        img_io[idx] = clamp(upd, P.box_lo, P.box_hi);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast 2D FBP pixel-driven linear backprojection: 4 X-pixels per thread, TG-tiled trig.\n"
        "kernel void tomo_fbp2d_bp(\n"
        "    device const float *sino_filt [[buffer(0)]],\n"
        "    device const float2 *trig [[buffer(1)]],\n"
        "    device float *img_out [[buffer(2)]],\n"
        "    constant RadonP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_cs[64];\n"
        "    uint x0 = gid.x << 2u;\n"
        "    uint yloc = gid.y;\n"
        "    uint bloc = gid.z;\n"
        "    bool active = (x0 < P.width && yloc < P.y_count && bloc < P.b_count);\n"
        "    uint y = P.y_start + yloc;\n"
        "    uint b = P.b_start + bloc;\n"
        "    float inv_p = P.pix_size / P.det_pitch;\n"
        "    float cx = 0.5f * float(P.width - 1u);\n"
        "    float cy = 0.5f * float(P.height - 1u);\n"
        "    float cd = 0.5f * float(P.n_det - 1u) + P.det_offset;\n"
        "    float max_u = float(P.n_det - 1u);\n"
        "    float max_u0 = (P.n_det > 1u) ? float(P.n_det - 2u) : 0.0f;\n"
        "    float dx0 = float(x0) - cx;\n"
        "    float dy = float(y) - cy;\n"
        "    device const float *sb = sino_filt + ulong(b) * P.n_angles * P.n_det;\n"
        "\n"
        "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "    bool ok1 = (x0 + 1u < P.width);\n"
        "    bool ok2 = (x0 + 2u < P.width);\n"
        "    bool ok3 = (x0 + 3u < P.width);\n"
        "\n"
        "    for (uint a0 = 0u; a0 < P.n_angles; a0 += 64u) {\n"
        "        uint cnt = min(64u, P.n_angles - a0);\n"
        "        if (lid < cnt) {\n"
        "            s_cs[lid] = trig[a0 + lid] * inv_p;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint k = 0u; k < cnt; k++) {\n"
        "                float2 cs = s_cs[k];\n"
        "                device const float *sr = sb + ulong(a0 + k) * P.n_det;\n"
        "                float u0f = fma(dx0, cs.x, fma(dy, cs.y, cd));\n"
        "                float u1f = u0f + cs.x;\n"
        "                float u2f = u1f + cs.x;\n"
        "                float u3f = u2f + cs.x;\n"
        "                if (P.n_det == 1u) {\n"
        "                    float v = sr[0];\n"
        "                    if (u0f >= 0.0f && u0f <= 0.0f) acc0 += v;\n"
        "                    if (ok1 && u1f >= 0.0f && u1f <= 0.0f) acc1 += v;\n"
        "                    if (ok2 && u2f >= 0.0f && u2f <= 0.0f) acc2 += v;\n"
        "                    if (ok3 && u3f >= 0.0f && u3f <= 0.0f) acc3 += v;\n"
        "                } else {\n"
        "                    if (u0f >= 0.0f && u0f <= max_u) {\n"
        "                        uint iu = uint(min(floor(u0f), max_u0));\n"
        "                        float fu = u0f - float(iu);\n"
        "                        float s0 = sr[iu];\n"
        "                        acc0 += fma(fu, sr[iu + 1u] - s0, s0);\n"
        "                    }\n"
        "                    if (ok1 && u1f >= 0.0f && u1f <= max_u) {\n"
        "                        uint iu = uint(min(floor(u1f), max_u0));\n"
        "                        float fu = u1f - float(iu);\n"
        "                        float s0 = sr[iu];\n"
        "                        acc1 += fma(fu, sr[iu + 1u] - s0, s0);\n"
        "                    }\n"
        "                    if (ok2 && u2f >= 0.0f && u2f <= max_u) {\n"
        "                        uint iu = uint(min(floor(u2f), max_u0));\n"
        "                        float fu = u2f - float(iu);\n"
        "                        float s0 = sr[iu];\n"
        "                        acc2 += fma(fu, sr[iu + 1u] - s0, s0);\n"
        "                    }\n"
        "                    if (ok3 && u3f >= 0.0f && u3f <= max_u) {\n"
        "                        uint iu = uint(min(floor(u3f), max_u0));\n"
        "                        float fu = u3f - float(iu);\n"
        "                        float s0 = sr[iu];\n"
        "                        acc3 += fma(fu, sr[iu + 1u] - s0, s0);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        ulong base = (ulong(b) * P.height + y) * P.width + x0;\n"
        "        img_out[base] = acc0 * P.bp_scale;\n"
        "        if (ok1) img_out[base + 1u] = acc1 * P.bp_scale;\n"
        "        if (ok2) img_out[base + 2u] = acc2 * P.bp_scale;\n"
        "        if (ok3) img_out[base + 3u] = acc3 * P.bp_scale;\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// MSL Shader Source 2: 3D Cone-Beam FDK Backprojection & 2D/3D TV Denoising
// ---------------------------------------------------------------------------

static NSString *tomo_3d_metal_source(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct FdkP {\n"
        "    uint nx, ny, nz, n_angles, det_u, det_v, z_start, z_count;\n"
        "    float sid, sdd, det_u_pitch, det_v_pitch, det_u_offset, det_v_offset;\n"
        "    float vox_x, vox_y, vox_z, bp_scale;\n"
        "};\n"
        "\n"
        "struct TvP {\n"
        "    uint batch, nz, ny, nx, b_start, b_count, first_iter, last_iter;\n"
        "    float lambda, sigma, tau, inv_1pt, theta;\n"
        "    uint align_flags, pad0, pad1;\n"
        "};\n"
        "\n"
        "// 3D Cone-Beam FDK backprojection: 8 Z-slices per thread in named registers (0 spills).\n"
        "kernel void tomo_fdk3d_bp(\n"
        "    device const float *proj_filt [[buffer(0)]],\n"
        "    device const float2 *trig [[buffer(1)]],\n"
        "    device float *vol_out [[buffer(2)]],\n"
        "    constant FdkP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_cs[64];\n"
        "    uint ix = gid.x;\n"
        "    uint iy = gid.y;\n"
        "    uint z_blk = gid.z;\n"
        "    uint z_rel = z_blk << 3u;\n"
        "    bool active = (ix < P.nx && iy < P.ny && z_rel < P.z_count);\n"
        "    uint iz0 = P.z_start + z_rel;\n"
        "    uint z_end = P.z_start + P.z_count;\n"
        "    uint zc = active ? min(8u, z_end - iz0) : 0u;\n"
        "\n"
        "    float X = (float(ix) - 0.5f * float(P.nx - 1u)) * P.vox_x;\n"
        "    float Y = (float(iy) - 0.5f * float(P.ny - 1u)) * P.vox_y;\n"
        "    float Z0 = (float(iz0) - 0.5f * float(P.nz - 1u)) * P.vox_z;\n"
        "    float cu = 0.5f * float(P.det_u - 1u) + P.det_u_offset;\n"
        "    float cv = 0.5f * float(P.det_v - 1u) + P.det_v_offset;\n"
        "    float max_u = float(P.det_u - 1u);\n"
        "    float max_v = float(P.det_v - 1u);\n"
        "    float max_u0 = (P.det_u > 1u) ? float(P.det_u - 2u) : 0.0f;\n"
        "    float max_v0 = (P.det_v > 1u) ? float(P.det_v - 2u) : 0.0f;\n"
        "    float inv_sid = 1.0f / P.sid;\n"
        "    float mag_u = (P.sdd / P.sid) / P.det_u_pitch;\n"
        "    float mag_v = (P.sdd / P.sid) / P.det_v_pitch;\n"
        "    ulong proj_plane = ulong(P.det_u) * P.det_v;\n"
        "\n"
        "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;\n"
        "\n"
        "    for (uint a0 = 0u; a0 < P.n_angles; a0 += 64u) {\n"
        "        uint cnt = min(64u, P.n_angles - a0);\n"
        "        if (lid < cnt) {\n"
        "            s_cs[lid] = trig[a0 + lid];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint k = 0u; k < cnt; k++) {\n"
        "                float2 cs = s_cs[k];\n"
        "                float U = 1.0f - fma(X, cs.x, Y * cs.y) * inv_sid;\n"
        "                if (U <= 1e-6f) continue;\n"
        "                float invU = 1.0f / U;\n"
        "                float su = fma(-X, cs.y, Y * cs.x);\n"
        "                float uf = fma(su * invU, mag_u, cu);\n"
        "                if (uf < 0.0f || uf > max_u) continue;\n"
        "                float w_u = invU * invU;\n"
        "                uint u0 = (P.det_u > 1u) ? uint(min(floor(uf), max_u0)) : 0u;\n"
        "                uint u1 = (P.det_u > 1u) ? (u0 + 1u) : 0u;\n"
        "                float fu = (P.det_u > 1u) ? (uf - float(u0)) : 0.0f;\n"
        "                float mv_invU = invU * mag_v;\n"
        "                float vf = fma(Z0, mv_invU, cv);\n"
        "                float dv_dz = mv_invU * P.vox_z;\n"
        "                device const float *pa = proj_filt + ulong(a0 + k) * proj_plane;\n"
        "\n"
        "#define FDK_TAP(ACC, IDX) do { \\\n"
        "    if ((IDX) < zc && vf >= 0.0f && vf <= max_v) { \\\n"
        "        uint v0 = (P.det_v > 1u) ? uint(min(floor(vf), max_v0)) : 0u; \\\n"
        "        uint v1 = (P.det_v > 1u) ? (v0 + 1u) : 0u; \\\n"
        "        float fv = (P.det_v > 1u) ? (vf - float(v0)) : 0.0f; \\\n"
        "        ulong r0 = ulong(v0) * P.det_u; \\\n"
        "        ulong r1 = ulong(v1) * P.det_u; \\\n"
        "        float p00 = pa[r0 + u0]; \\\n"
        "        float s0 = fma(fu, pa[r0 + u1] - p00, p00); \\\n"
        "        float p01 = pa[r1 + u0]; \\\n"
        "        float s1 = fma(fu, pa[r1 + u1] - p01, p01); \\\n"
        "        (ACC) = fma(w_u, fma(fv, s1 - s0, s0), (ACC)); \\\n"
        "    } \\\n"
        "    vf += dv_dz; \\\n"
        "} while (0)\n"
        "                FDK_TAP(acc0, 0u); FDK_TAP(acc1, 1u);\n"
        "                FDK_TAP(acc2, 2u); FDK_TAP(acc3, 3u);\n"
        "                FDK_TAP(acc4, 4u); FDK_TAP(acc5, 5u);\n"
        "                FDK_TAP(acc6, 6u); FDK_TAP(acc7, 7u);\n"
        "#undef FDK_TAP\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        ulong plane = ulong(P.nx) * P.ny;\n"
        "        ulong yx = ulong(iy) * P.nx + ix;\n"
        "        if (zc > 0u) vol_out[ulong(iz0 + 0u) * plane + yx] = acc0 * P.bp_scale;\n"
        "        if (zc > 1u) vol_out[ulong(iz0 + 1u) * plane + yx] = acc1 * P.bp_scale;\n"
        "        if (zc > 2u) vol_out[ulong(iz0 + 2u) * plane + yx] = acc2 * P.bp_scale;\n"
        "        if (zc > 3u) vol_out[ulong(iz0 + 3u) * plane + yx] = acc3 * P.bp_scale;\n"
        "        if (zc > 4u) vol_out[ulong(iz0 + 4u) * plane + yx] = acc4 * P.bp_scale;\n"
        "        if (zc > 5u) vol_out[ulong(iz0 + 5u) * plane + yx] = acc5 * P.bp_scale;\n"
        "        if (zc > 6u) vol_out[ulong(iz0 + 6u) * plane + yx] = acc6 * P.bp_scale;\n"
        "        if (zc > 7u) vol_out[ulong(iz0 + 7u) * plane + yx] = acc7 * P.bp_scale;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ==================== 2D/3D Chambolle-Pock TV Denoising ====================\n"
        "\n"
        "// Fast 2.5D Z-streaming float4 dual update: gated on (nx & 3)==0, nx>=8, 16B aligned.\n"
        "kernel void tomo_tv_dual_f4(\n"
        "    device const float *u_bar [[buffer(0)]],\n"
        "    device float *px [[buffer(1)]],\n"
        "    device float *py [[buffer(2)]],\n"
        "    device float *pz [[buffer(3)]],\n"
        "    constant TvP &P [[buffer(4)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x4 = gid.x;\n"
        "    uint y = gid.y;\n"
        "    uint bloc = gid.z;\n"
        "    uint nx4 = P.nx >> 2u;\n"
        "    if (x4 >= nx4 || y >= P.ny || bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    ulong plane4 = ulong(nx4) * P.ny;\n"
        "    ulong vol4 = plane4 * P.nz;\n"
        "    ulong u_vol4 = vol4;\n"
        "    ulong u_base4 = ((P.first_iter != 0u) ? ulong(b) : ulong(bloc)) * u_vol4 + ulong(y) * nx4 + x4;\n"
        "    ulong p_base4 = ulong(bloc) * vol4 + ulong(y) * nx4 + x4;\n"
        "    device const float4 *ub4 = (device const float4 *)u_bar;\n"
        "    device float4 *px4 = (device float4 *)px;\n"
        "    device float4 *py4 = (device float4 *)py;\n"
        "    device float4 *pz4 = (device float4 *)pz;\n"
        "    bool has_xnext = (x4 + 1u < nx4);\n"
        "    bool has_ynext = (y + 1u < P.ny);\n"
        "    bool is_3d = (P.nz > 1u);\n"
        "    float4 uc = ub4[u_base4];\n"
        "    for (uint z = 0u; z < P.nz; z++) {\n"
        "        ulong uo = u_base4 + ulong(z) * plane4;\n"
        "        ulong po = p_base4 + ulong(z) * plane4;\n"
        "        float4 un = (is_3d && z + 1u < P.nz) ? ub4[uo + plane4] : uc;\n"
        "        float xr = has_xnext ? u_bar[(uo << 2u) + 4u] : uc.w;\n"
        "        float4 gx = float4(uc.y - uc.x, uc.z - uc.y, uc.w - uc.z, xr - uc.w);\n"
        "        float4 gy = has_ynext ? (ub4[uo + nx4] - uc) : float4(0.0f);\n"
        "        float4 gz = (is_3d && z + 1u < P.nz) ? (un - uc) : float4(0.0f);\n"
        "        float4 qx = (P.first_iter != 0u) ? (P.sigma * gx) : fma(P.sigma, gx, px4[po]);\n"
        "        float4 qy = (P.first_iter != 0u) ? (P.sigma * gy) : fma(P.sigma, gy, py4[po]);\n"
        "        float4 qz = float4(0.0f);\n"
        "        float4 n2 = fma(qx, qx, qy * qy);\n"
        "        if (is_3d) {\n"
        "            qz = (P.first_iter != 0u) ? (P.sigma * gz) : fma(P.sigma, gz, pz4[po]);\n"
        "            n2 = fma(qz, qz, n2);\n"
        "        }\n"
        "        float4 norm = precise::sqrt(n2);\n"
        "        float4 safe_n = select(float4(1.0f), norm, norm > P.lambda);\n"
        "        float4 sc = select(float4(1.0f), P.lambda / safe_n, norm > P.lambda);\n"
        "        px4[po] = qx * sc;\n"
        "        py4[po] = qy * sc;\n"
        "        if (is_3d) pz4[po] = qz * sc;\n"
        "        uc = un;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast 2.5D Z-streaming float4 primal + extrapolation update.\n"
        "kernel void tomo_tv_primal_f4(\n"
        "    device const float *f_in [[buffer(0)]],\n"
        "    device const float *px [[buffer(1)]],\n"
        "    device const float *py [[buffer(2)]],\n"
        "    device const float *pz [[buffer(3)]],\n"
        "    device float *u_io [[buffer(4)]],\n"
        "    device float *u_bar [[buffer(5)]],\n"
        "    constant TvP &P [[buffer(6)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x4 = gid.x;\n"
        "    uint y = gid.y;\n"
        "    uint bloc = gid.z;\n"
        "    uint nx4 = P.nx >> 2u;\n"
        "    if (x4 >= nx4 || y >= P.ny || bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    ulong plane4 = ulong(nx4) * P.ny;\n"
        "    ulong vol4 = plane4 * P.nz;\n"
        "    ulong f_base4 = ulong(b) * vol4 + ulong(y) * nx4 + x4;\n"
        "    ulong p_base4 = ulong(bloc) * vol4 + ulong(y) * nx4 + x4;\n"
        "    device const float4 *f4 = (device const float4 *)f_in;\n"
        "    device const float4 *px4 = (device const float4 *)px;\n"
        "    device const float4 *py4 = (device const float4 *)py;\n"
        "    device const float4 *pz4 = (device const float4 *)pz;\n"
        "    device float4 *u4 = (device float4 *)u_io;\n"
        "    device float4 *ub4 = (device float4 *)u_bar;\n"
        "    bool is_3d = (P.nz > 1u);\n"
        "    bool is_last_x4 = (x4 + 1u == nx4);\n"
        "    float4 pz_prev = float4(0.0f);\n"
        "    for (uint z = 0u; z < P.nz; z++) {\n"
        "        ulong fo = f_base4 + ulong(z) * plane4;\n"
        "        ulong po = p_base4 + ulong(z) * plane4;\n"
        "        float4 px_c = px4[po];\n"
        "        float px_l = (x4 > 0u) ? px[(po << 2u) - 1u] : 0.0f;\n"
        "        float4 div = float4(px_c.x - px_l, px_c.y - px_c.x, px_c.z - px_c.y,\n"
        "                            is_last_x4 ? (-px_c.z) : (px_c.w - px_c.z));\n"
        "        if (P.ny > 1u) {\n"
        "            float4 dy = float4(0.0f);\n"
        "            if (y == 0u) dy = py4[po];\n"
        "            else if (y + 1u < P.ny) dy = py4[po] - py4[po - nx4];\n"
        "            else dy = -py4[po - nx4];\n"
        "            div += dy;\n"
        "        }\n"
        "        if (is_3d) {\n"
        "            float4 pz_c = (z + 1u < P.nz) ? pz4[po] : float4(0.0f);\n"
        "            div += pz_c - pz_prev;\n"
        "            pz_prev = pz_c;\n"
        "        }\n"
        "        float4 fv = f4[fo];\n"
        "        float4 uo = (P.first_iter != 0u) ? fv : u4[fo];\n"
        "        float4 un = fma(P.tau, div + fv, uo) * P.inv_1pt;\n"
        "        u4[fo] = un;\n"
        "        if (P.last_iter == 0u) {\n"
        "            ub4[po] = fma(P.theta, un - uo, un);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General scalar 2D/3D TV kernels (handles odd nx and 4-byte-aligned offsets).\n"
        "kernel void tomo_tv_dual_gen(\n"
        "    device const float *u_bar [[buffer(0)]],\n"
        "    device float *px [[buffer(1)]],\n"
        "    device float *py [[buffer(2)]],\n"
        "    device float *pz [[buffer(3)]],\n"
        "    constant TvP &P [[buffer(4)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x;\n"
        "    uint y = gid.y;\n"
        "    uint z_b = gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z_b >= P.nz * P.b_count) return;\n"
        "    uint bloc = z_b / P.nz;\n"
        "    uint z = z_b - bloc * P.nz;\n"
        "    uint b = P.b_start + bloc;\n"
        "    ulong plane = ulong(P.nx) * P.ny;\n"
        "    ulong vol = plane * P.nz;\n"
        "    ulong uo = ((P.first_iter != 0u) ? ulong(b) : ulong(bloc)) * vol + ulong(z) * plane + ulong(y) * P.nx + x;\n"
        "    ulong po = ulong(bloc) * vol + ulong(z) * plane + ulong(y) * P.nx + x;\n"
        "    bool is_3d = (P.nz > 1u);\n"
        "    float uc = u_bar[uo];\n"
        "    float gx = (x + 1u < P.nx) ? (u_bar[uo + 1u] - uc) : 0.0f;\n"
        "    float gy = (y + 1u < P.ny) ? (u_bar[uo + P.nx] - uc) : 0.0f;\n"
        "    float gz = (is_3d && z + 1u < P.nz) ? (u_bar[uo + plane] - uc) : 0.0f;\n"
        "    float qx = (P.first_iter != 0u) ? (P.sigma * gx) : fma(P.sigma, gx, px[po]);\n"
        "    float qy = (P.first_iter != 0u) ? (P.sigma * gy) : fma(P.sigma, gy, py[po]);\n"
        "    float qz = 0.0f;\n"
        "    float n2 = fma(qx, qx, qy * qy);\n"
        "    if (is_3d) {\n"
        "        qz = (P.first_iter != 0u) ? (P.sigma * gz) : fma(P.sigma, gz, pz[po]);\n"
        "        n2 = fma(qz, qz, n2);\n"
        "    }\n"
        "    float norm = precise::sqrt(n2);\n"
        "    float sc = (norm > P.lambda) ? (P.lambda / norm) : 1.0f;\n"
        "    px[po] = qx * sc;\n"
        "    py[po] = qy * sc;\n"
        "    if (is_3d) pz[po] = qz * sc;\n"
        "}\n"
        "\n"
        "kernel void tomo_tv_primal_gen(\n"
        "    device const float *f_in [[buffer(0)]],\n"
        "    device const float *px [[buffer(1)]],\n"
        "    device const float *py [[buffer(2)]],\n"
        "    device const float *pz [[buffer(3)]],\n"
        "    device float *u_io [[buffer(4)]],\n"
        "    device float *u_bar [[buffer(5)]],\n"
        "    constant TvP &P [[buffer(6)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x;\n"
        "    uint y = gid.y;\n"
        "    uint z_b = gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z_b >= P.nz * P.b_count) return;\n"
        "    uint bloc = z_b / P.nz;\n"
        "    uint z = z_b - bloc * P.nz;\n"
        "    uint b = P.b_start + bloc;\n"
        "    ulong plane = ulong(P.nx) * P.ny;\n"
        "    ulong vol = plane * P.nz;\n"
        "    ulong fo = ulong(b) * vol + ulong(z) * plane + ulong(y) * P.nx + x;\n"
        "    ulong po = ulong(bloc) * vol + ulong(z) * plane + ulong(y) * P.nx + x;\n"
        "    bool is_3d = (P.nz > 1u);\n"
        "    float dx = (P.nx == 1u) ? 0.0f : ((x == 0u) ? px[po] : ((x + 1u < P.nx) ? (px[po] - px[po - 1u]) : (-px[po - 1u])));\n"
        "    float dy = (P.ny == 1u) ? 0.0f : ((y == 0u) ? py[po] : ((y + 1u < P.ny) ? (py[po] - py[po - P.nx]) : (-py[po - P.nx])));\n"
        "    float dz = (!is_3d) ? 0.0f : ((z == 0u) ? pz[po] : ((z + 1u < P.nz) ? (pz[po] - pz[po - plane]) : (-pz[po - plane])));\n"
        "    float fv = f_in[fo];\n"
        "    float uo = (P.first_iter != 0u) ? fv : u_io[fo];\n"
        "    float un = fma(P.tau, dx + dy + dz + fv, uo) * P.inv_1pt;\n"
        "    u_io[fo] = un;\n"
        "    if (P.last_iter == 0u) {\n"
        "        u_bar[po] = fma(P.theta, un - uo, un);\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device PSO Cache (ARC-safe partial-init cleanup)
// ---------------------------------------------------------------------------

typedef struct tomo_gpu_cache {
    uint64_t registry_id;
    int ready;
    id<MTLComputePipelineState> pso_precomp_trig;
    id<MTLComputePipelineState> pso_copy_f32;
    id<MTLComputePipelineState> pso_fill_const;
    id<MTLComputePipelineState> pso_fdk_cos_only;
    id<MTLComputePipelineState> pso_fft_filter_tg;
    id<MTLComputePipelineState> pso_fft_pack_global;
    id<MTLComputePipelineState> pso_fft_stage_r2_global;
    id<MTLComputePipelineState> pso_fft_herm_global;
    id<MTLComputePipelineState> pso_fft_unpack_global;
    id<MTLComputePipelineState> pso_radon2d;
    id<MTLComputePipelineState> pso_backproj2d_adj;
    id<MTLComputePipelineState> pso_fbp2d_bp;
    id<MTLComputePipelineState> pso_sirt_drow;
    id<MTLComputePipelineState> pso_sirt_dcol;
    id<MTLComputePipelineState> pso_sirt_res;
    id<MTLComputePipelineState> pso_sirt_upd;
    id<MTLComputePipelineState> pso_fdk3d_bp;
    id<MTLComputePipelineState> pso_tv_dual_f4;
    id<MTLComputePipelineState> pso_tv_primal_f4;
    id<MTLComputePipelineState> pso_tv_dual_gen;
    id<MTLComputePipelineState> pso_tv_primal_gen;
} tomo_gpu_cache;

static pthread_mutex_t g_tomo_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static tomo_gpu_cache g_tomo_caches[4];
static uint32_t g_tomo_cache_count = 0u;

static void clear_tomo_cache(tomo_gpu_cache *c)
{
    c->registry_id = 0ull;
    c->ready = 0;
    c->pso_precomp_trig = nil;
    c->pso_copy_f32 = nil;
    c->pso_fill_const = nil;
    c->pso_fdk_cos_only = nil;
    c->pso_fft_filter_tg = nil;
    c->pso_fft_pack_global = nil;
    c->pso_fft_stage_r2_global = nil;
    c->pso_fft_herm_global = nil;
    c->pso_fft_unpack_global = nil;
    c->pso_radon2d = nil;
    c->pso_backproj2d_adj = nil;
    c->pso_fbp2d_bp = nil;
    c->pso_sirt_drow = nil;
    c->pso_sirt_dcol = nil;
    c->pso_sirt_res = nil;
    c->pso_sirt_upd = nil;
    c->pso_fdk3d_bp = nil;
    c->pso_tv_dual_f4 = nil;
    c->pso_tv_primal_f4 = nil;
    c->pso_tv_dual_gen = nil;
    c->pso_tv_primal_gen = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *fn_name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "tomo Metal function missing");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "tomo Metal PSO creation failed");
        return nil;
    }
    return pso;
}

static bm_status get_or_build_cache(id<MTLDevice> dev, tomo_gpu_cache **out,
                                    char *msg, size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_tomo_cache_lock);
    for (uint32_t i = 0u; i < g_tomo_cache_count; i++) {
        if (g_tomo_caches[i].ready && g_tomo_caches[i].registry_id == rid) {
            *out = &g_tomo_caches[i];
            pthread_mutex_unlock(&g_tomo_cache_lock);
            return BM_OK;
        }
    }
    if (g_tomo_cache_count >= 4u) {
        pthread_mutex_unlock(&g_tomo_cache_lock);
        set_msg(msg, msg_sz, "tomo device cache full");
        return BM_ERR_MEMORY;
    }
    tomo_gpu_cache *c = &g_tomo_caches[g_tomo_cache_count];
    clear_tomo_cache(c);
    c->registry_id = rid;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib1 = [dev newLibraryWithSource:tomo_2d_metal_source()
                                            options:opts
                                              error:&err];
    if (lib1 == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "tomo 2D Metal compile failed");
        clear_tomo_cache(c);
        pthread_mutex_unlock(&g_tomo_cache_lock);
        return BM_ERR_METAL;
    }
    id<MTLLibrary> lib2 = [dev newLibraryWithSource:tomo_3d_metal_source()
                                            options:opts
                                              error:&err];
    if (lib2 == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "tomo 3D Metal compile failed");
        clear_tomo_cache(c);
        pthread_mutex_unlock(&g_tomo_cache_lock);
        return BM_ERR_METAL;
    }

    c->pso_precomp_trig = make_pso(dev, lib1, @"tomo_precomp_trig", msg, msg_sz);
    c->pso_copy_f32 = make_pso(dev, lib1, @"tomo_copy_f32", msg, msg_sz);
    c->pso_fill_const = make_pso(dev, lib1, @"tomo_fill_const", msg, msg_sz);
    c->pso_fdk_cos_only = make_pso(dev, lib1, @"tomo_fdk_cos_only", msg, msg_sz);
    c->pso_fft_filter_tg =
        make_pso(dev, lib1, @"tomo_fft_filter_tg", msg, msg_sz);
    c->pso_fft_pack_global =
        make_pso(dev, lib1, @"tomo_fft_pack_global", msg, msg_sz);
    c->pso_fft_stage_r2_global =
        make_pso(dev, lib1, @"tomo_fft_stage_r2_global", msg, msg_sz);
    c->pso_fft_herm_global =
        make_pso(dev, lib1, @"tomo_fft_herm_global", msg, msg_sz);
    c->pso_fft_unpack_global =
        make_pso(dev, lib1, @"tomo_fft_unpack_global", msg, msg_sz);
    c->pso_radon2d = make_pso(dev, lib1, @"tomo_radon2d", msg, msg_sz);
    c->pso_backproj2d_adj =
        make_pso(dev, lib1, @"tomo_backproj2d_adj", msg, msg_sz);
    c->pso_fbp2d_bp = make_pso(dev, lib1, @"tomo_fbp2d_bp", msg, msg_sz);
    c->pso_sirt_drow = make_pso(dev, lib1, @"tomo_sirt_drow", msg, msg_sz);
    c->pso_sirt_dcol = make_pso(dev, lib1, @"tomo_sirt_dcol", msg, msg_sz);
    c->pso_sirt_res = make_pso(dev, lib1, @"tomo_sirt_res", msg, msg_sz);
    c->pso_sirt_upd = make_pso(dev, lib1, @"tomo_sirt_upd", msg, msg_sz);
    c->pso_fdk3d_bp = make_pso(dev, lib2, @"tomo_fdk3d_bp", msg, msg_sz);
    c->pso_tv_dual_f4 = make_pso(dev, lib2, @"tomo_tv_dual_f4", msg, msg_sz);
    c->pso_tv_primal_f4 =
        make_pso(dev, lib2, @"tomo_tv_primal_f4", msg, msg_sz);
    c->pso_tv_dual_gen = make_pso(dev, lib2, @"tomo_tv_dual_gen", msg, msg_sz);
    c->pso_tv_primal_gen =
        make_pso(dev, lib2, @"tomo_tv_primal_gen", msg, msg_sz);

    if (c->pso_precomp_trig == nil || c->pso_copy_f32 == nil ||
        c->pso_fill_const == nil || c->pso_fdk_cos_only == nil ||
        c->pso_fft_filter_tg == nil || c->pso_fft_pack_global == nil ||
        c->pso_fft_stage_r2_global == nil || c->pso_fft_herm_global == nil ||
        c->pso_fft_unpack_global == nil || c->pso_radon2d == nil ||
        c->pso_backproj2d_adj == nil || c->pso_fbp2d_bp == nil ||
        c->pso_sirt_drow == nil || c->pso_sirt_dcol == nil ||
        c->pso_sirt_res == nil || c->pso_sirt_upd == nil ||
        c->pso_fdk3d_bp == nil || c->pso_tv_dual_f4 == nil ||
        c->pso_tv_primal_f4 == nil || c->pso_tv_dual_gen == nil ||
        c->pso_tv_primal_gen == nil) {
        clear_tomo_cache(c);
        pthread_mutex_unlock(&g_tomo_cache_lock);
        return BM_ERR_METAL;
    }

    c->ready = 1;
    g_tomo_cache_count++;
    *out = c;
    pthread_mutex_unlock(&g_tomo_cache_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler!)
// ---------------------------------------------------------------------------

#define TOMO_PRIV_SLOTS 8

@interface BmTomoScratch : NSObject {
  @public
    id<MTLBuffer> _priv[TOMO_PRIV_SLOTS];
    id<MTLBuffer> _shared_filt;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmTomoScratch
@end

static int ensure_priv(BmTomoScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    if (bytes > TOMO_MAX_SCRATCH_BYTES) {
        return 0;
    }
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_shared_filt(BmTomoScratch *sc, id<MTLDevice> dev,
                              size_t bytes)
{
    if (bytes > TOMO_MAX_SCRATCH_BYTES) {
        return 0;
    }
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_shared_filt == nil || sc->_shared_filt.length < need) {
        sc->_shared_filt =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_shared_filt != nil;
}

@interface BmTomoScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmTomoScratch *> *_slots;
}
- (BmTomoScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmTomoScratch *)sc;
@end

@implementation BmTomoScratchPool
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
- (BmTomoScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmTomoScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmTomoScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmTomoScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmTomoScratch *)sc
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
    TOMO_OP_RADON2D = 0,
    TOMO_OP_BACKPROJ2D = 1,
    TOMO_OP_FBP2D = 2,
    TOMO_OP_SIRT2D = 3,
    TOMO_OP_FDK3D = 4,
    TOMO_OP_TV = 5,
    TOMO_OP_COUNT = 6
};

typedef struct tomo_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} tomo_hetero_state;

struct bm_gpu_tomo {
    bm_tomo_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    tomo_gpu_cache *cache;
    BmTomoScratch *sync_scratch;
    BmTomoScratchPool *encode_pool;
    float user_split_frac;
    tomo_hetero_state hetero[TOMO_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_tomo *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + TOMO_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_tomo *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        pthread_mutex_unlock(&eng->lock);
        [cb waitUntilCompleted];
        pthread_mutex_lock(&eng->lock);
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
    pthread_mutex_unlock(&eng->lock);
    bm_status st = wait_event_spin(eng, sig);
    pthread_mutex_lock(&eng->lock);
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
    if (*slot <= 0.0 || cur > (*slot) * TOMO_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = TOMO_HETERO_RATE_WEIGHT * cur +
                (1.0 - TOMO_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > TOMO_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * TOMO_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = TOMO_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - TOMO_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_tomo *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    tomo_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < TOMO_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_tomo *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) {
            f = 0.001;
        }
        if (f > 0.999) {
            f = 0.999;
        }
        return f;
    }
    tomo_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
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
        if (f < TOMO_HETERO_MIN_FRAC) {
            f = TOMO_HETERO_MIN_FRAC;
        }
        if (f > TOMO_HETERO_MAX_FRAC) {
            f = TOMO_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > TOMO_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_tomo *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    tomo_hetero_state *tr = &eng->hetero[op];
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
        if (tr->gpu_frac < TOMO_HETERO_MAX_FRAC - 0.002) {
            double step = 0.25 * (1.0 - tr->gpu_frac);
            if (step < 0.004) {
                step = 0.004;
            }
            if (step > 0.04) {
                step = 0.04;
            }
            double nf = tr->gpu_frac + step;
            if (nf > TOMO_HETERO_MAX_FRAC) {
                nf = TOMO_HETERO_MAX_FRAC;
            }
            tr->gpu_frac = nf;
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= TOMO_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double rem = 1.0 - tr->gpu_frac;
            if (rem < 0.015) {
                rem = 0.015;
            }
            double step = -0.35 * rem * (diff / scale);
            if (step < -0.06) {
                step = -0.06;
            }
            double nf = tr->gpu_frac + step;
            if (nf < TOMO_HETERO_MIN_FRAC) {
                nf = TOMO_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

typedef struct tomo_split_plan {
    int can_split;
    uint32_t gpu_count;
} tomo_split_plan;

// Strict 128B cache-line-disjoint split with aligned max_gpu clamp.
static tomo_split_plan plan_disjoint_split(uint32_t total, uint64_t step,
                                           double frac)
{
    tomo_split_plan sp = {0, 0u};
    if (total < 2u || frac <= 0.0 || frac >= 1.0 || step == 0ull) {
        return sp;
    }
    if ((uint64_t)total < 2ull * step) {
        return sp;
    }
    const uint64_t max_gpu = (((uint64_t)total - step) / step) * step;
    if (max_gpu < step) {
        return sp;
    }
    uint64_t raw = (uint64_t)llround(frac * (double)total);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) {
        g = step;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    sp.can_split = 1;
    sp.gpu_count = (uint32_t)g;
    return sp;
}

// ---------------------------------------------------------------------------
// Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_tomo_create(void *device, void *queue, bm_tomo_mode mode,
                             bm_gpu_tomo **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_tomo_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        tomo_gpu_cache *cache = NULL;
        bm_status st = get_or_build_cache(dev, &cache, message, message_size);
        if (st != BM_OK) {
            return st;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmTomoScratch *sync_sc = [[BmTomoScratch alloc] init];
        BmTomoScratchPool *pool = [[BmTomoScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal sync state");
            return BM_ERR_METAL;
        }
        bm_gpu_tomo *eng = (bm_gpu_tomo *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of host memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->cache = cache;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_tomo_free(bm_gpu_tomo *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->dev = nil;
        eng->queue = nil;
        eng->event = nil;
        eng->sync_scratch = nil;
        eng->encode_pool = nil;
        free(eng);
    }
}

bm_status bm_gpu_tomo_set_split(bm_gpu_tomo *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Encode Primitives (All Validation & Pre-Alloc BEFORE Encoder!)
// ---------------------------------------------------------------------------

static inline uint32_t ctz_pow2(uint32_t v)
{
    uint32_t c = 0u;
    while ((v >> c) > 1u) {
        c++;
    }
    return c;
}

static bm_status prealloc_fft_scratch(id<MTLDevice> dev, BmTomoScratch *sc,
                                      uint32_t n_rows, uint32_t n_det,
                                      bm_tomo_filter filter, int fdk_cos,
                                      int out_slot, int tmp_a_slot,
                                      int tmp_b_slot)
{
    if (filter == BM_TOMO_FILTER_NONE && !fdk_cos) {
        return BM_OK;
    }
    size_t out_bytes = 0u;
    if (mul_sz_ovf((size_t)n_rows, (size_t)n_det * sizeof(float), &out_bytes)) {
        return BM_ERR_RANGE;
    }
    if (out_slot >= 0 && !ensure_priv(sc, dev, out_slot, out_bytes)) {
        return BM_ERR_MEMORY;
    }
    if (filter == BM_TOMO_FILTER_NONE) {
        return BM_OK;
    }
    uint32_t n_fft = bm_tomo_filter_fft_len(n_det);
    if (n_fft > 8192u) {
        size_t c_bytes = 0u;
        if (mul_sz_ovf((size_t)n_rows, (size_t)(n_fft >> 1u) * 8u, &c_bytes)) {
            return BM_ERR_RANGE;
        }
        if (!ensure_priv(sc, dev, tmp_a_slot, c_bytes) ||
            !ensure_priv(sc, dev, tmp_b_slot, c_bytes)) {
            return BM_ERR_MEMORY;
        }
    }
    return BM_OK;
}

static bm_status check_fft_pso_limits(tomo_gpu_cache *c, uint32_t n_det,
                                      bm_tomo_filter filter, int fdk_cos,
                                      uint32_t *tg_out)
{
    if (filter == BM_TOMO_FILTER_NONE) {
        if (fdk_cos && c->pso_fdk_cos_only.maxTotalThreadsPerThreadgroup < 64u) {
            return BM_ERR_UNSUPPORTED;
        }
        *tg_out = 64u;
        return BM_OK;
    }
    uint32_t n_fft = bm_tomo_filter_fft_len(n_det);
    uint32_t m = n_fft >> 1u;
    if (n_fft <= 8192u) {
        uint32_t want = m <= 256u ? m : (m == 4096u ? 512u : 256u);
        if (want < 32u) {
            want = 32u;
        }
        if (c->pso_fft_filter_tg.maxTotalThreadsPerThreadgroup < want) {
            return BM_ERR_UNSUPPORTED;
        }
        *tg_out = want;
        return BM_OK;
    }
    if (c->pso_fft_pack_global.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_fft_stage_r2_global.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_fft_herm_global.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_fft_unpack_global.maxTotalThreadsPerThreadgroup < 64u) {
        return BM_ERR_UNSUPPORTED;
    }
    *tg_out = 64u;
    return BM_OK;
}

static void encode_fft_filter_locked(id<MTLComputeCommandEncoder> enc,
                                     tomo_gpu_cache *c, id<MTLBuffer> in_buf,
                                     size_t in_off, id<MTLBuffer> out_buf,
                                     size_t out_off, id<MTLBuffer> tmp_a,
                                     id<MTLBuffer> tmp_b, uint32_t n_rows,
                                     uint32_t n_det, bm_tomo_filter filter,
                                     double eff_pitch, float cutoff,
                                     int fdk_cos, uint32_t det_v, float sdd,
                                     float du_pitch, float dv_pitch, float cu,
                                     float cv, uint32_t tg_fft)
{
    uint32_t n_fft = bm_tomo_filter_fft_len(n_det);
    uint32_t m = n_fft >> 1u;
    gpu_fft_params fp = {
        .n_rows = n_rows,
        .n_det = n_det,
        .n_fft = n_fft,
        .m = m,
        .log2_m = ctz_pow2(m),
        .filter = (uint32_t)filter,
        .fdk_cos = (uint32_t)(fdk_cos ? 1u : 0u),
        .det_v = det_v,
        .eff_pitch = (float)eff_pitch,
        .cutoff = cutoff == 0.0f ? 1.0f : cutoff,
        .sdd = sdd,
        .du_pitch = du_pitch,
        .dv_pitch = dv_pitch,
        .cu = cu,
        .cv = cv,
        .stage_s = 1u,
        .stage_inv = 0u,
        .pad0 = 0u,
    };

    if (filter == BM_TOMO_FILTER_NONE) {
        if (fdk_cos) {
            [enc setComputePipelineState:c->pso_fdk_cos_only];
            [enc setBuffer:in_buf offset:in_off atIndex:0];
            [enc setBuffer:out_buf offset:out_off atIndex:1];
            [enc setBytes:&fp length:sizeof fp atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_det, n_rows, 1u)
                threadsPerThreadgroup:MTLSizeMake(
                                          n_det < 64u ? n_det : 64u, 1u, 1u)];
        }
        return;
    }

    if (n_fft <= 8192u) {
        [enc setComputePipelineState:c->pso_fft_filter_tg];
        [enc setBuffer:in_buf offset:in_off atIndex:0];
        [enc setBuffer:out_buf offset:out_off atIndex:1];
        [enc setBytes:&fp length:sizeof fp atIndex:2];
        [enc setThreadgroupMemoryLength:(NSUInteger)m * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_fft, 1u, 1u)];
        return;
    }

    // Global Stockham radix-2 fallback for n_fft > 8192.
    [enc setComputePipelineState:c->pso_fft_pack_global];
    [enc setBuffer:in_buf offset:in_off atIndex:0];
    [enc setBuffer:tmp_a offset:0u atIndex:1];
    [enc setBytes:&fp length:sizeof fp atIndex:2];
    [enc dispatchThreads:MTLSizeMake(m, n_rows, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    id<MTLBuffer> cur = tmp_a;
    id<MTLBuffer> nxt = tmp_b;
    uint32_t half_m = m >> 1u;
    [enc setComputePipelineState:c->pso_fft_stage_r2_global];
    for (uint32_t s = 1u; s < m; s <<= 1u) {
        fp.stage_s = s;
        fp.stage_inv = 0u;
        [enc setBuffer:cur offset:0u atIndex:0];
        [enc setBuffer:nxt offset:0u atIndex:1];
        [enc setBytes:&fp length:sizeof fp atIndex:2];
        [enc dispatchThreads:MTLSizeMake(half_m, n_rows, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        id<MTLBuffer> t = cur;
        cur = nxt;
        nxt = t;
    }

    [enc setComputePipelineState:c->pso_fft_herm_global];
    [enc setBuffer:cur offset:0u atIndex:0];
    [enc setBytes:&fp length:sizeof fp atIndex:1];
    [enc dispatchThreads:MTLSizeMake(half_m + 1u, n_rows, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    [enc setComputePipelineState:c->pso_fft_stage_r2_global];
    for (uint32_t s = 1u; s < m; s <<= 1u) {
        fp.stage_s = s;
        fp.stage_inv = 1u;
        [enc setBuffer:cur offset:0u atIndex:0];
        [enc setBuffer:nxt offset:0u atIndex:1];
        [enc setBytes:&fp length:sizeof fp atIndex:2];
        [enc dispatchThreads:MTLSizeMake(half_m, n_rows, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        id<MTLBuffer> t = cur;
        cur = nxt;
        nxt = t;
    }

    uint32_t pairs = (n_det + 1u) >> 1u;
    [enc setComputePipelineState:c->pso_fft_unpack_global];
    [enc setBuffer:cur offset:0u atIndex:0];
    [enc setBuffer:out_buf offset:out_off atIndex:1];
    [enc setBytes:&fp length:sizeof fp atIndex:2];
    [enc dispatchThreads:MTLSizeMake(pairs, n_rows, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
}

static void encode_precomp_trig(id<MTLComputeCommandEncoder> enc,
                                tomo_gpu_cache *c, id<MTLBuffer> theta_buf,
                                size_t theta_off, id<MTLBuffer> trig_buf,
                                uint32_t n_angles)
{
    [enc setComputePipelineState:c->pso_precomp_trig];
    [enc setBuffer:theta_buf offset:theta_off atIndex:0];
    [enc setBuffer:trig_buf offset:0u atIndex:1];
    [enc setBytes:&n_angles length:sizeof n_angles atIndex:2];
    uint32_t tg = n_angles < 64u ? n_angles : 64u;
    [enc dispatchThreads:MTLSizeMake(n_angles, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// 1. Radon2D: _encode & Blocking (GPU / CPU / HETERO / AUTO)
// ---------------------------------------------------------------------------

static bm_status validate_radon2d_bufs(const bm_tomo_radon2d_desc *desc,
                                       id<MTLBuffer> img_b, size_t img_off,
                                       id<MTLBuffer> th_b, size_t th_off,
                                       id<MTLBuffer> sino_b, size_t sino_off)
{
    bm_status st = bm_tomo_radon2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    size_t img_bytes = (size_t)desc->batch * (size_t)desc->height *
                       (size_t)desc->width * sizeof(float);
    size_t th_bytes = (size_t)desc->n_angles * sizeof(float);
    size_t sino_bytes = (size_t)desc->batch * (size_t)desc->n_angles *
                        (size_t)desc->n_det * sizeof(float);
    if (!check_range(img_b, img_off, img_bytes, 4u) ||
        !check_range(th_b, th_off, th_bytes, 4u) ||
        !check_range(sino_b, sino_off, sino_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(img_b, img_off, img_bytes, sino_b, sino_off, sino_bytes) ||
        bufs_overlap(th_b, th_off, th_bytes, sino_b, sino_off, sino_bytes)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static bm_status encode_radon2d_sub(bm_gpu_tomo *eng, id<MTLCommandBuffer> cb,
                                    BmTomoScratch *sc,
                                    const bm_tomo_radon2d_desc *desc,
                                    id<MTLBuffer> img_b, size_t img_off,
                                    id<MTLBuffer> th_b, size_t th_off,
                                    id<MTLBuffer> sino_b, size_t sino_off,
                                    uint32_t b_start, uint32_t b_count,
                                    uint32_t a_start, uint32_t a_count)
{
    tomo_gpu_cache *c = eng->cache;
    if (c->pso_precomp_trig.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_radon2d.maxTotalThreadsPerThreadgroup < 64u) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, 0, (size_t)desc->n_angles * 8u)) {
        return BM_ERR_MEMORY;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_precomp_trig(enc, c, th_b, th_off, sc->_priv[0], desc->n_angles);
    gpu_radon_params rp = {
        .batch = desc->batch,
        .height = desc->height,
        .width = desc->width,
        .n_angles = desc->n_angles,
        .n_det = desc->n_det,
        .b_start = b_start,
        .b_count = b_count,
        .a_start = a_start,
        .a_count = a_count,
        .a_stride = 1u,
        .y_start = 0u,
        .y_count = desc->height,
        .pix_size = desc->pix_size,
        .det_pitch = desc->det_pitch,
        .det_offset = desc->det_offset,
        .ds = desc->ds,
        .bp_scale = 0.0f,
        .omega = 0.0f,
        .box_lo = 0.0f,
        .box_hi = 0.0f,
    };
    [enc setComputePipelineState:c->pso_radon2d];
    [enc setBuffer:img_b offset:img_off atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0u atIndex:1];
    [enc setBuffer:sino_b offset:sino_off atIndex:2];
    [enc setBytes:&rp length:sizeof rp atIndex:3];
    uint32_t tgx = desc->n_det < 64u ? desc->n_det : 64u;
    [enc dispatchThreads:MTLSizeMake(desc->n_det, a_count, b_count)
        threadsPerThreadgroup:MTLSizeMake(tgx, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_tomo_radon2d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_radon2d_desc *desc,
    void *img_buf, size_t img_off, void *theta_buf, size_t theta_off,
    void *sino_buf, size_t sino_off)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> img_b = (__bridge id<MTLBuffer>)img_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> sino_b = (__bridge id<MTLBuffer>)sino_buf;
        bm_status st = validate_radon2d_bufs(desc, img_b, img_off, th_b,
                                             theta_off, sino_b, sino_off);
        if (st != BM_OK) {
            return st;
        }
        BmTomoScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_radon2d_sub(eng, cb, sc, desc, img_b, img_off, th_b,
                                theta_off, sino_b, sino_off, 0u, desc->batch,
                                0u, desc->n_angles);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_tomo_radon2d_f32(bm_gpu_tomo *eng,
                                  const bm_tomo_radon2d_desc *desc,
                                  void *img_buf, void *theta_buf,
                                  void *sino_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> img_b = (__bridge id<MTLBuffer>)img_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> sino_b = (__bridge id<MTLBuffer>)sino_buf;
        bm_status st =
            validate_radon2d_bufs(desc, img_b, 0u, th_b, 0u, sino_b, 0u);
        if (st != BM_OK) {
            return st;
        }
        int any_priv = is_private_buf(img_b) || is_private_buf(th_b) ||
                       is_private_buf(sino_b);
        if (eng->mode == BM_TOMO_CPU || eng->mode == BM_TOMO_HETERO) {
            if (any_priv) {
                return BM_ERR_ARG;
            }
        }
        if (eng->mode == BM_TOMO_CPU) {
            return bm_cpu_tomo_radon2d_f32(
                desc, (const float *)img_b.contents,
                (const float *)th_b.contents, (float *)sino_b.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        bm_tomo_mode eff = eng->mode;
        if (eff == BM_TOMO_AUTO) {
            // A small 2D Radon is CPU work, and it runs on one thread: the
            // pool collapses 17-26x when the machine is saturated (a 64x64/32
            // call goes 42 -> 738 us at load 13) while one thread stays flat,
            // so the cut is where one thread still beats the GPU: 53 us
            // against 232 at 40x40/12, 158 against 120 at 64x64/16, which
            // leaves the crossing just above 32768.
            const uint64_t work = (uint64_t)desc->batch *
                                  (uint64_t)desc->height *
                                  (uint64_t)desc->width *
                                  (uint64_t)desc->n_angles;
            if (any_priv || work > TOMO_RADON2D_AUTO_CPU_MAX_WORK) {
                eff = BM_TOMO_GPU;
            } else {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_radon2d_f32(
                    desc, (const float *)img_b.contents,
                    (const float *)th_b.contents, (float *)sino_b.contents, 1u);
            }
        }

        if (eff == BM_TOMO_HETERO) {
            const uint64_t key =
                shape_key_6(desc->batch, desc->height, desc->width,
                            desc->n_angles, desc->n_det, 1u);
            const double total_work = (double)desc->batch *
                                      (double)desc->n_angles *
                                      (double)desc->n_det *
                                      hypot((double)desc->width,
                                            (double)desc->height);
            const double frac = hetero_choose_frac(eng, TOMO_OP_RADON2D, key,
                                                   total_work, 0.85);
            if (eng->user_split_frac == 0.0f && frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_radon2d_f32(
                    desc, (const float *)img_b.contents,
                    (const float *)th_b.contents, (float *)sino_b.contents, 0u);
            }
            int split_batch = (desc->batch > 1u);
            uint64_t step = split_batch
                                ? cacheline_step_u64((uint64_t)desc->n_angles *
                                                     (uint64_t)desc->n_det * 4u)
                                : cacheline_step_u64((uint64_t)desc->n_det * 4u);
            uint32_t total_u = split_batch ? desc->batch : desc->n_angles;
            tomo_split_plan sp = plan_disjoint_split(total_u, step, frac);
            if (sp.can_split) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                uint32_t gb = split_batch ? sp.gpu_count : desc->batch;
                uint32_t ga = split_batch ? desc->n_angles : sp.gpu_count;
                st = encode_radon2d_sub(eng, cb, eng->sync_scratch, desc, img_b,
                                        0u, th_b, 0u, sino_b, 0u, 0u, gb, 0u,
                                        ga);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                int cal_wait =
                    want_hetero_cal_wait(eng, TOMO_OP_RADON2D, key) ||
                    (gpu_ns_out != NULL);
                uint64_t sig = 0ull;
                uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                uint64_t t_commit = bm_cpu_now_ns();
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                [cb commit];

                uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_tomo_radon2d_f32_range(
                    desc, (const float *)img_b.contents,
                    (const float *)th_b.contents, (float *)sino_b.contents,
                    split_batch ? sp.gpu_count : 0u, desc->batch,
                    split_batch ? 0u : sp.gpu_count, desc->n_angles, 0u);
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;

                int gpu_early = 0;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime;
                        CFTimeInterval ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (eng->event.signaledValue >= sig) ? 1 : 0;
                    st = wait_event_spin(eng, sig);
                    if (st == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
                if (st == BM_OK && cst == BM_OK) {
                    double gw = total_work * ((double)sp.gpu_count /
                                              (double)total_u);
                    hetero_record(eng, TOMO_OP_RADON2D, key, gw,
                                  total_work - gw, t_commit_up, cb, cpu_dur,
                                  gpu_wall, cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&eng->lock);
                return st != BM_OK ? st : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_radon2d_sub(eng, cb, eng->sync_scratch, desc, img_b, 0u,
                                th_b, 0u, sino_b, 0u, 0u, desc->batch, 0u,
                                desc->n_angles);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 2A. Exact Adjoint Backproj2D: _encode & Blocking
// ---------------------------------------------------------------------------

static bm_status validate_bp2d_bufs(const bm_tomo_radon2d_desc *g,
                                    id<MTLBuffer> sino_b, size_t sino_off,
                                    id<MTLBuffer> th_b, size_t th_off,
                                    id<MTLBuffer> img_b, size_t img_off)
{
    size_t img_bytes =
        (size_t)g->batch * (size_t)g->height * (size_t)g->width * sizeof(float);
    size_t th_bytes = (size_t)g->n_angles * sizeof(float);
    size_t sino_bytes = (size_t)g->batch * (size_t)g->n_angles *
                        (size_t)g->n_det * sizeof(float);
    if (!check_range(sino_b, sino_off, sino_bytes, 4u) ||
        !check_range(th_b, th_off, th_bytes, 4u) ||
        !check_range(img_b, img_off, img_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(sino_b, sino_off, sino_bytes, img_b, img_off, img_bytes) ||
        bufs_overlap(th_b, th_off, th_bytes, img_b, img_off, img_bytes)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static bm_status encode_backproj2d_sub(bm_gpu_tomo *eng,
                                       id<MTLCommandBuffer> cb,
                                       BmTomoScratch *sc,
                                       const bm_tomo_backproj2d_desc *desc,
                                       id<MTLBuffer> sino_b, size_t sino_off,
                                       id<MTLBuffer> th_b, size_t th_off,
                                       id<MTLBuffer> img_b, size_t img_off,
                                       uint32_t b_start, uint32_t b_count,
                                       uint32_t y_start, uint32_t y_count,
                                       int skip_filter)
{
    const bm_tomo_radon2d_desc *g = &desc->geom;
    tomo_gpu_cache *c = eng->cache;
    uint32_t tg_fft = 64u;
    bm_tomo_filter eff_f = skip_filter ? BM_TOMO_FILTER_NONE : desc->filter;
    bm_status st = check_fft_pso_limits(c, g->n_det, eff_f, 0, &tg_fft);
    if (st != BM_OK) {
        return st;
    }
    if (c->pso_precomp_trig.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_backproj2d_adj.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, 0, (size_t)g->n_angles * 8u)) {
        return BM_ERR_MEMORY;
    }
    st = prealloc_fft_scratch(eng->dev, sc, g->batch * g->n_angles, g->n_det,
                              eff_f, 0, 1, 2, 3);
    if (st != BM_OK) {
        return st;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_precomp_trig(enc, c, th_b, th_off, sc->_priv[0], g->n_angles);
    id<MTLBuffer> s_use = sino_b;
    size_t s_off = sino_off;
    if (eff_f != BM_TOMO_FILTER_NONE) {
        encode_fft_filter_locked(enc, c, sino_b, sino_off, sc->_priv[1], 0u,
                                 sc->_priv[2], sc->_priv[3],
                                 g->batch * g->n_angles, g->n_det, eff_f,
                                 (double)g->det_pitch, desc->cutoff, 0, 1u,
                                 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, tg_fft);
        s_use = sc->_priv[1];
        s_off = 0u;
    }
    gpu_radon_params rp = {
        .batch = g->batch,
        .height = g->height,
        .width = g->width,
        .n_angles = g->n_angles,
        .n_det = g->n_det,
        .b_start = b_start,
        .b_count = b_count,
        .a_start = 0u,
        .a_count = g->n_angles,
        .a_stride = 1u,
        .y_start = y_start,
        .y_count = y_count,
        .pix_size = g->pix_size,
        .det_pitch = g->det_pitch,
        .det_offset = g->det_offset,
        .ds = g->ds,
        .bp_scale = 0.0f,
        .omega = 0.0f,
        .box_lo = 0.0f,
        .box_hi = 0.0f,
    };
    [enc setComputePipelineState:c->pso_backproj2d_adj];
    [enc setBuffer:s_use offset:s_off atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0u atIndex:1];
    [enc setBuffer:img_b offset:img_off atIndex:2];
    [enc setBytes:&rp length:sizeof rp atIndex:3];
    uint32_t gx_bp = (g->width + 15u) >> 4u;
    uint32_t gy_bp = (y_count + 7u) >> 3u;
    [enc dispatchThreadgroups:MTLSizeMake(gx_bp, gy_bp, b_count)
        threadsPerThreadgroup:MTLSizeMake(16u, 8u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_tomo_backproj2d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_backproj2d_desc *desc,
    void *sino_buf, size_t sino_off, void *theta_buf, size_t theta_off,
    void *img_buf, size_t img_off)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_backproj2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sino_b = (__bridge id<MTLBuffer>)sino_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> img_b = (__bridge id<MTLBuffer>)img_buf;
        st = validate_bp2d_bufs(&desc->geom, sino_b, sino_off, th_b, theta_off,
                                img_b, img_off);
        if (st != BM_OK) {
            return st;
        }
        BmTomoScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_backproj2d_sub(eng, cb, sc, desc, sino_b, sino_off, th_b,
                                   theta_off, img_b, img_off, 0u,
                                   desc->geom.batch, 0u, desc->geom.height, 0);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_tomo_backproj2d_f32(bm_gpu_tomo *eng,
                                     const bm_tomo_backproj2d_desc *desc,
                                     void *sino_buf, void *theta_buf,
                                     void *img_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_backproj2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    const bm_tomo_radon2d_desc *g = &desc->geom;
    @autoreleasepool {
        id<MTLBuffer> sino_b = (__bridge id<MTLBuffer>)sino_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> img_b = (__bridge id<MTLBuffer>)img_buf;
        st = validate_bp2d_bufs(g, sino_b, 0u, th_b, 0u, img_b, 0u);
        if (st != BM_OK) {
            return st;
        }
        int any_priv = is_private_buf(sino_b) || is_private_buf(th_b) ||
                       is_private_buf(img_b);
        if (eng->mode == BM_TOMO_CPU || eng->mode == BM_TOMO_HETERO) {
            if (any_priv) {
                return BM_ERR_ARG;
            }
        }
        if (eng->mode == BM_TOMO_CPU) {
            return bm_cpu_tomo_backproj2d_f32(
                desc, (const float *)sino_b.contents,
                (const float *)th_b.contents, (float *)img_b.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        bm_tomo_mode eff = eng->mode;
        if (eff == BM_TOMO_AUTO) {
            eff = BM_TOMO_GPU;
        }

        if (eff == BM_TOMO_HETERO) {
            const uint64_t key = shape_key_6(g->batch, g->height, g->width,
                                             g->n_angles, g->n_det,
                                             (uint32_t)desc->filter + 10u);
            const double total_work = (double)g->batch * (double)g->height *
                                      (double)g->width * (double)g->n_angles;
            const double frac = hetero_choose_frac(eng, TOMO_OP_BACKPROJ2D, key,
                                                   total_work, 0.85);
            if (eng->user_split_frac == 0.0f && frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_backproj2d_f32(
                    desc, (const float *)sino_b.contents,
                    (const float *)th_b.contents, (float *)img_b.contents, 0u);
            }
            int split_batch = (g->batch > 1u);
            uint64_t step = split_batch
                                ? cacheline_step_u64((uint64_t)g->height *
                                                     (uint64_t)g->width * 4u)
                                : cacheline_step_u64((uint64_t)g->width * 4u);
            uint32_t total_u = split_batch ? g->batch : g->height;
            tomo_split_plan sp = plan_disjoint_split(total_u, step, frac);
            if (sp.can_split) {
                id<MTLBuffer> s_ready = sino_b;
                id<MTLCommandBuffer> cb1 = nil;
                uint64_t filt_sig = 0ull;
                int has_cb1 = (desc->filter != BM_TOMO_FILTER_NONE);
                if (has_cb1) {
                    size_t sb = (size_t)g->batch * (size_t)g->n_angles *
                                (size_t)g->n_det * sizeof(float);
                    uint32_t tg_fft = 64u;
                    st = check_fft_pso_limits(eng->cache, g->n_det,
                                              desc->filter, 0, &tg_fft);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&eng->lock);
                        return st;
                    }
                    if (!ensure_shared_filt(eng->sync_scratch, eng->dev, sb) ||
                        prealloc_fft_scratch(eng->dev, eng->sync_scratch,
                                             g->batch * g->n_angles, g->n_det,
                                             desc->filter, 0, -1, 2, 3) !=
                            BM_OK) {
                        pthread_mutex_unlock(&eng->lock);
                        return BM_ERR_MEMORY;
                    }
                    cb1 = [eng->queue commandBuffer];
                    if (cb1 == nil) {
                        pthread_mutex_unlock(&eng->lock);
                        return BM_ERR_METAL;
                    }
                    id<MTLComputeCommandEncoder> e1 =
                        [cb1 computeCommandEncoder];
                    if (e1 == nil) {
                        pthread_mutex_unlock(&eng->lock);
                        return BM_ERR_METAL;
                    }
                    encode_fft_filter_locked(
                        e1, eng->cache, sino_b, 0u,
                        eng->sync_scratch->_shared_filt, 0u,
                        eng->sync_scratch->_priv[2],
                        eng->sync_scratch->_priv[3], g->batch * g->n_angles,
                        g->n_det, desc->filter, (double)g->det_pitch,
                        desc->cutoff, 0, 1u, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f,
                        tg_fft);
                    [e1 endEncoding];
                    s_ready = eng->sync_scratch->_shared_filt;
                }

                id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
                if (cb2 == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                uint32_t gb = split_batch ? sp.gpu_count : g->batch;
                uint32_t gy = split_batch ? g->height : sp.gpu_count;
                st = encode_backproj2d_sub(eng, cb2, eng->sync_scratch, desc,
                                           s_ready, 0u, th_b, 0u, img_b, 0u, 0u,
                                           gb, 0u, gy, 1);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                if (has_cb1) {
                    filt_sig = ++eng->signal;
                    [cb1 encodeSignalEvent:eng->event value:filt_sig];
                }
                int cal_wait =
                    want_hetero_cal_wait(eng, TOMO_OP_BACKPROJ2D, key) ||
                    (gpu_ns_out != NULL);
                uint64_t done_sig = 0ull;
                if (!cal_wait) {
                    done_sig = ++eng->signal;
                    [cb2 encodeSignalEvent:eng->event value:done_sig];
                }
                if (has_cb1) {
                    [cb1 commit];
                }
                uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                uint64_t t_commit = bm_cpu_now_ns();
                [cb2 commit];

                bm_status cst = BM_OK;
                if (has_cb1) {
                    cst = wait_event_spin(eng, filt_sig);
                    if (cst == BM_OK &&
                        cb1.status == MTLCommandBufferStatusError) {
                        cst = BM_ERR_GPU;
                    }
                }
                uint64_t t_c0_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                uint64_t t_c0 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    cst = bm_cpu_tomo_backproj2d_f32_row_range(
                        g, (const float *)s_ready.contents,
                        (const float *)th_b.contents, (float *)img_b.contents,
                        split_batch ? sp.gpu_count : 0u, g->batch,
                        split_batch ? 0u : sp.gpu_count, g->height, 0u);
                }
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;

                int gpu_early = 0;
                if (cal_wait) {
                    if (has_cb1) {
                        [cb1 waitUntilCompleted];
                    }
                    [cb2 waitUntilCompleted];
                    if ((has_cb1 &&
                         cb1.status != MTLCommandBufferStatusCompleted) ||
                        cb2.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        double d1 = 0.0;
                        if (has_cb1) {
                            CFTimeInterval gs1 = cb1.GPUStartTime;
                            CFTimeInterval ge1 = cb1.GPUEndTime;
                            d1 = (ge1 > gs1 && gs1 > 0.0) ? (ge1 - gs1) * 1e9
                                                          : 0.0;
                        }
                        CFTimeInterval gs2 = cb2.GPUStartTime;
                        CFTimeInterval ge2 = cb2.GPUEndTime;
                        double d2 = (ge2 > gs2 && gs2 > 0.0) ? (ge2 - gs2) * 1e9
                                                             : 0.0;
                        *gpu_ns_out = d1 + d2;
                    }
                } else {
                    gpu_early = (eng->event.signaledValue >= done_sig) ? 1 : 0;
                    st = wait_event_spin(eng, done_sig);
                    if (st == BM_OK &&
                        cb2.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                uint64_t gpu_wall =
                    bm_cpu_now_ns() - (has_cb1 ? t_c0 : t_commit);
                if (st == BM_OK && cst == BM_OK) {
                    double gw = total_work * ((double)sp.gpu_count /
                                              (double)total_u);
                    hetero_record(eng, TOMO_OP_BACKPROJ2D, key, gw,
                                  total_work - gw,
                                  has_cb1 ? t_c0_up : t_commit_up, cb2, cpu_dur,
                                  gpu_wall, cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&eng->lock);
                return st != BM_OK ? st : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_backproj2d_sub(eng, cb, eng->sync_scratch, desc, sino_b, 0u,
                                   th_b, 0u, img_b, 0u, 0u, g->batch, 0u,
                                   g->height, 0);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 2B. 2D Filtered Back-Projection (FBP): _encode & Blocking
// ---------------------------------------------------------------------------

static bm_status encode_fbp2d_sub(bm_gpu_tomo *eng, id<MTLCommandBuffer> cb,
                                  BmTomoScratch *sc,
                                  const bm_tomo_fbp2d_desc *desc,
                                  id<MTLBuffer> sino_b, size_t sino_off,
                                  id<MTLBuffer> th_b, size_t th_off,
                                  id<MTLBuffer> img_b, size_t img_off,
                                  uint32_t b_start, uint32_t b_count,
                                  uint32_t y_start, uint32_t y_count,
                                  int skip_filter)
{
    const bm_tomo_radon2d_desc *g = &desc->geom;
    tomo_gpu_cache *c = eng->cache;
    uint32_t tg_fft = 64u;
    bm_tomo_filter eff_f = skip_filter ? BM_TOMO_FILTER_NONE : desc->filter;
    bm_status st = check_fft_pso_limits(c, g->n_det, eff_f, 0, &tg_fft);
    if (st != BM_OK) {
        return st;
    }
    if (c->pso_precomp_trig.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_fbp2d_bp.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, 0, (size_t)g->n_angles * 8u)) {
        return BM_ERR_MEMORY;
    }
    st = prealloc_fft_scratch(eng->dev, sc, g->batch * g->n_angles, g->n_det,
                              eff_f, 0, 1, 2, 3);
    if (st != BM_OK) {
        return st;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_precomp_trig(enc, c, th_b, th_off, sc->_priv[0], g->n_angles);
    id<MTLBuffer> s_use = sino_b;
    size_t s_off = sino_off;
    if (eff_f != BM_TOMO_FILTER_NONE) {
        encode_fft_filter_locked(enc, c, sino_b, sino_off, sc->_priv[1], 0u,
                                 sc->_priv[2], sc->_priv[3],
                                 g->batch * g->n_angles, g->n_det, eff_f,
                                 (double)g->det_pitch, desc->cutoff, 0, 1u,
                                 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, tg_fft);
        s_use = sc->_priv[1];
        s_off = 0u;
    }
    float scale = desc->bp_scale > 0.0f
                      ? desc->bp_scale
                      : (float)(TOMO_PI / (double)g->n_angles);
    gpu_radon_params rp = {
        .batch = g->batch,
        .height = g->height,
        .width = g->width,
        .n_angles = g->n_angles,
        .n_det = g->n_det,
        .b_start = b_start,
        .b_count = b_count,
        .a_start = 0u,
        .a_count = g->n_angles,
        .a_stride = 1u,
        .y_start = y_start,
        .y_count = y_count,
        .pix_size = g->pix_size,
        .det_pitch = g->det_pitch,
        .det_offset = g->det_offset,
        .ds = g->ds,
        .bp_scale = scale,
        .omega = 0.0f,
        .box_lo = 0.0f,
        .box_hi = 0.0f,
    };
    [enc setComputePipelineState:c->pso_fbp2d_bp];
    [enc setBuffer:s_use offset:s_off atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0u atIndex:1];
    [enc setBuffer:img_b offset:img_off atIndex:2];
    [enc setBytes:&rp length:sizeof rp atIndex:3];
    uint32_t w4 = (g->width + 3u) >> 2u;
    uint32_t gx = (w4 + 15u) >> 4u;
    uint32_t gy = (y_count + 7u) >> 3u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, b_count)
        threadsPerThreadgroup:MTLSizeMake(16u, 8u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_tomo_fbp2d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_fbp2d_desc *desc,
    void *sino_buf, size_t sino_off, void *theta_buf, size_t theta_off,
    void *img_buf, size_t img_off)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_fbp2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sino_b = (__bridge id<MTLBuffer>)sino_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> img_b = (__bridge id<MTLBuffer>)img_buf;
        st = validate_bp2d_bufs(&desc->geom, sino_b, sino_off, th_b, theta_off,
                                img_b, img_off);
        if (st != BM_OK) {
            return st;
        }
        BmTomoScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_fbp2d_sub(eng, cb, sc, desc, sino_b, sino_off, th_b,
                              theta_off, img_b, img_off, 0u, desc->geom.batch,
                              0u, desc->geom.height, 0);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_tomo_fbp2d_f32(bm_gpu_tomo *eng,
                                const bm_tomo_fbp2d_desc *desc, void *sino_buf,
                                void *theta_buf, void *img_buf,
                                double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_fbp2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    const bm_tomo_radon2d_desc *g = &desc->geom;
    @autoreleasepool {
        id<MTLBuffer> sino_b = (__bridge id<MTLBuffer>)sino_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> img_b = (__bridge id<MTLBuffer>)img_buf;
        st = validate_bp2d_bufs(g, sino_b, 0u, th_b, 0u, img_b, 0u);
        if (st != BM_OK) {
            return st;
        }
        int any_priv = is_private_buf(sino_b) || is_private_buf(th_b) ||
                       is_private_buf(img_b);
        if (eng->mode == BM_TOMO_CPU || eng->mode == BM_TOMO_HETERO) {
            if (any_priv) {
                return BM_ERR_ARG;
            }
        }
        if (eng->mode == BM_TOMO_CPU) {
            return bm_cpu_tomo_fbp2d_f32(
                desc, (const float *)sino_b.contents,
                (const float *)th_b.contents, (float *)img_b.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        bm_tomo_mode eff = eng->mode;
        if (eff == BM_TOMO_AUTO) {
            // A small 2D FBP is all fixed cost on the GPU: 93-604 us of
            // per-call floor against 7 us of CPU arithmetic. The cut is
            // angle-weighted pixels because the crossover follows n_angles,
            // not the image size (64x64/16 loses 16x, 64x64/48 loses 5x).
            const uint64_t work = (uint64_t)g->batch * (uint64_t)g->height *
                                  (uint64_t)g->width * (uint64_t)g->n_angles;
            if (any_priv || work > TOMO_FBP2D_AUTO_CPU_MAX_WORK) {
                eff = BM_TOMO_GPU;
            } else {
                // One thread for every size this arm moves, at a cost of
                // 1.5-6x against the pool at load ~10, because the pool is
                // where the whole arm collapses under saturation: 32x32/32 is
                // 6 us pooled and 908 us saturated, against 21 and 22 us on
                // one thread. One thread is still under the GPU everywhere it
                // is chosen: 77 us against 179 at 64x64/32.
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_fbp2d_f32(
                    desc, (const float *)sino_b.contents,
                    (const float *)th_b.contents, (float *)img_b.contents, 1u);
            }
        }

        if (eff == BM_TOMO_HETERO) {
            const uint64_t key = shape_key_6(g->batch, g->height, g->width,
                                             g->n_angles, g->n_det,
                                             (uint32_t)desc->filter + 20u);
            const double total_work = (double)g->batch * (double)g->height *
                                      (double)g->width * (double)g->n_angles;
            const double frac = hetero_choose_frac(eng, TOMO_OP_FBP2D, key,
                                                   total_work, 0.85);
            if (eng->user_split_frac == 0.0f && frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_fbp2d_f32(
                    desc, (const float *)sino_b.contents,
                    (const float *)th_b.contents, (float *)img_b.contents, 0u);
            }
            int split_batch = (g->batch > 1u);
            uint64_t step = split_batch
                                ? cacheline_step_u64((uint64_t)g->height *
                                                     (uint64_t)g->width * 4u)
                                : cacheline_step_u64((uint64_t)g->width * 4u);
            uint32_t total_u = split_batch ? g->batch : g->height;
            tomo_split_plan sp = plan_disjoint_split(total_u, step, frac);
            if (sp.can_split) {
                id<MTLBuffer> s_ready = sino_b;
                id<MTLCommandBuffer> cb1 = nil;
                uint64_t filt_sig = 0ull;
                int has_cb1 = (desc->filter != BM_TOMO_FILTER_NONE);
                if (has_cb1) {
                    size_t sb = (size_t)g->batch * (size_t)g->n_angles *
                                (size_t)g->n_det * sizeof(float);
                    uint32_t tg_fft = 64u;
                    st = check_fft_pso_limits(eng->cache, g->n_det,
                                              desc->filter, 0, &tg_fft);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&eng->lock);
                        return st;
                    }
                    if (!ensure_shared_filt(eng->sync_scratch, eng->dev, sb) ||
                        prealloc_fft_scratch(eng->dev, eng->sync_scratch,
                                             g->batch * g->n_angles, g->n_det,
                                             desc->filter, 0, -1, 2, 3) !=
                            BM_OK) {
                        pthread_mutex_unlock(&eng->lock);
                        return BM_ERR_MEMORY;
                    }
                    cb1 = [eng->queue commandBuffer];
                    if (cb1 == nil) {
                        pthread_mutex_unlock(&eng->lock);
                        return BM_ERR_METAL;
                    }
                    id<MTLComputeCommandEncoder> e1 =
                        [cb1 computeCommandEncoder];
                    if (e1 == nil) {
                        pthread_mutex_unlock(&eng->lock);
                        return BM_ERR_METAL;
                    }
                    encode_fft_filter_locked(
                        e1, eng->cache, sino_b, 0u,
                        eng->sync_scratch->_shared_filt, 0u,
                        eng->sync_scratch->_priv[2],
                        eng->sync_scratch->_priv[3], g->batch * g->n_angles,
                        g->n_det, desc->filter, (double)g->det_pitch,
                        desc->cutoff, 0, 1u, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f,
                        tg_fft);
                    [e1 endEncoding];
                    s_ready = eng->sync_scratch->_shared_filt;
                }

                id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
                if (cb2 == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                uint32_t gb = split_batch ? sp.gpu_count : g->batch;
                uint32_t gy = split_batch ? g->height : sp.gpu_count;
                st = encode_fbp2d_sub(eng, cb2, eng->sync_scratch, desc,
                                      s_ready, 0u, th_b, 0u, img_b, 0u, 0u, gb,
                                      0u, gy, 1);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                if (has_cb1) {
                    filt_sig = ++eng->signal;
                    [cb1 encodeSignalEvent:eng->event value:filt_sig];
                }
                int cal_wait = want_hetero_cal_wait(eng, TOMO_OP_FBP2D, key) ||
                               (gpu_ns_out != NULL);
                uint64_t done_sig = 0ull;
                if (!cal_wait) {
                    done_sig = ++eng->signal;
                    [cb2 encodeSignalEvent:eng->event value:done_sig];
                }
                if (has_cb1) {
                    [cb1 commit];
                }
                uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                uint64_t t_commit = bm_cpu_now_ns();
                [cb2 commit];

                bm_status cst = BM_OK;
                if (has_cb1) {
                    cst = wait_event_spin(eng, filt_sig);
                    if (cst == BM_OK &&
                        cb1.status == MTLCommandBufferStatusError) {
                        cst = BM_ERR_GPU;
                    }
                }
                uint64_t t_c0_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                uint64_t t_c0 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    cst = bm_cpu_tomo_fbp2d_bp_f32_row_range(
                        desc, (const float *)s_ready.contents,
                        (const float *)th_b.contents, (float *)img_b.contents,
                        split_batch ? sp.gpu_count : 0u, g->batch,
                        split_batch ? 0u : sp.gpu_count, g->height, 0u);
                }
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;

                int gpu_early = 0;
                if (cal_wait) {
                    if (has_cb1) {
                        [cb1 waitUntilCompleted];
                    }
                    [cb2 waitUntilCompleted];
                    if ((has_cb1 &&
                         cb1.status != MTLCommandBufferStatusCompleted) ||
                        cb2.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        double d1 = 0.0;
                        if (has_cb1) {
                            CFTimeInterval gs1 = cb1.GPUStartTime;
                            CFTimeInterval ge1 = cb1.GPUEndTime;
                            d1 = (ge1 > gs1 && gs1 > 0.0) ? (ge1 - gs1) * 1e9
                                                          : 0.0;
                        }
                        CFTimeInterval gs2 = cb2.GPUStartTime;
                        CFTimeInterval ge2 = cb2.GPUEndTime;
                        double d2 = (ge2 > gs2 && gs2 > 0.0) ? (ge2 - gs2) * 1e9
                                                             : 0.0;
                        *gpu_ns_out = d1 + d2;
                    }
                } else {
                    gpu_early = (eng->event.signaledValue >= done_sig) ? 1 : 0;
                    st = wait_event_spin(eng, done_sig);
                    if (st == BM_OK &&
                        cb2.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                uint64_t gpu_wall =
                    bm_cpu_now_ns() - (has_cb1 ? t_c0 : t_commit);
                if (st == BM_OK && cst == BM_OK) {
                    double gw = total_work * ((double)sp.gpu_count /
                                              (double)total_u);
                    hetero_record(eng, TOMO_OP_FBP2D, key, gw, total_work - gw,
                                  has_cb1 ? t_c0_up : t_commit_up, cb2, cpu_dur,
                                  gpu_wall, cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&eng->lock);
                return st != BM_OK ? st : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_fbp2d_sub(eng, cb, eng->sync_scratch, desc, sino_b, 0u,
                              th_b, 0u, img_b, 0u, 0u, g->batch, 0u, g->height,
                              0);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 3. Single-Command-Buffer SIRT / OS-SART: _encode & Blocking
// ---------------------------------------------------------------------------

static bm_status encode_sirt2d_sub(bm_gpu_tomo *eng, id<MTLCommandBuffer> cb,
                                   BmTomoScratch *sc,
                                   const bm_tomo_sirt2d_desc *desc,
                                   id<MTLBuffer> sino_b, size_t sino_off,
                                   id<MTLBuffer> th_b, size_t th_off,
                                   id<MTLBuffer> img_b, size_t img_off,
                                   uint32_t b_start, uint32_t b_count)
{
    const bm_tomo_radon2d_desc *g = &desc->geom;
    tomo_gpu_cache *c = eng->cache;
    if (c->pso_precomp_trig.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_fill_const.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_sirt_drow.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_sirt_dcol.maxTotalThreadsPerThreadgroup < 128u ||
        c->pso_sirt_res.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_sirt_upd.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    const size_t hw = (size_t)g->height * (size_t)g->width;
    const size_t ad = (size_t)g->n_angles * (size_t)g->n_det;
    const size_t drow_bytes = ad * sizeof(float);
    const size_t dcol_bytes = (size_t)desc->n_subsets * hw * sizeof(float);
    const size_t res_bytes = (size_t)b_count * ad * sizeof(float);
    if (!ensure_priv(sc, eng->dev, 0, (size_t)g->n_angles * 8u) ||
        !ensure_priv(sc, eng->dev, 1, drow_bytes) ||
        !ensure_priv(sc, eng->dev, 2, dcol_bytes) ||
        !ensure_priv(sc, eng->dev, 3, res_bytes)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_precomp_trig(enc, c, th_b, th_off, sc->_priv[0], g->n_angles);

    if (desc->init_zero != 0u) {
        float x0 = 0.0f;
        if (x0 < desc->box_lo) {
            x0 = desc->box_lo;
        }
        if (x0 > desc->box_hi) {
            x0 = desc->box_hi;
        }
        uint64_t n_el = (uint64_t)b_count * (uint64_t)hw;
        size_t fill_off = img_off + (size_t)b_start * hw * sizeof(float);
        [enc setComputePipelineState:c->pso_fill_const];
        [enc setBuffer:img_b offset:fill_off atIndex:0];
        [enc setBytes:&n_el length:sizeof n_el atIndex:1];
        [enc setBytes:&x0 length:sizeof x0 atIndex:2];
        uint32_t tg = n_el < 64u ? (uint32_t)n_el : 64u;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }

    gpu_radon_params rp = {
        .batch = g->batch,
        .height = g->height,
        .width = g->width,
        .n_angles = g->n_angles,
        .n_det = g->n_det,
        .b_start = b_start,
        .b_count = b_count,
        .a_start = 0u,
        .a_count = g->n_angles,
        .a_stride = desc->n_subsets,
        .y_start = 0u,
        .y_count = g->height,
        .pix_size = g->pix_size,
        .det_pitch = g->det_pitch,
        .det_offset = g->det_offset,
        .ds = g->ds,
        .bp_scale = 0.0f,
        .omega = desc->omega,
        .box_lo = desc->box_lo,
        .box_hi = desc->box_hi,
    };

    // Precompute D_row = 1 / (R * 1).
    [enc setComputePipelineState:c->pso_sirt_drow];
    [enc setBuffer:sc->_priv[0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[1] offset:0u atIndex:1];
    [enc setBytes:&rp length:sizeof rp atIndex:2];
    uint32_t tg_d = g->n_det < 64u ? g->n_det : 64u;
    [enc dispatchThreads:MTLSizeMake(g->n_det, g->n_angles, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_d, 1u, 1u)];

    // Precompute D_col[s] = 1 / max((R_s^T * 1), 0.05 * ds) for each subset s.
    uint32_t gx_s = (g->width + 15u) >> 4u;
    uint32_t gy_s = (g->height + 7u) >> 3u;
    [enc setComputePipelineState:c->pso_sirt_dcol];
    for (uint32_t s = 0u; s < desc->n_subsets; s++) {
        rp.a_start = s;
        [enc setBuffer:sc->_priv[0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[2]
                offset:(size_t)s * hw * sizeof(float)
               atIndex:1];
        [enc setBytes:&rp length:sizeof rp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx_s, gy_s, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 8u, 1u)];
    }

    // Chain all K * n_subsets SIRT / OS-SART iterations inside ONE encoder!
    for (uint32_t it = 0u; it < desc->n_iters; it++) {
        for (uint32_t s = 0u; s < desc->n_subsets; s++) {
            uint32_t n_sub_ang =
                (g->n_angles - 1u - s) / desc->n_subsets + 1u;
            rp.a_start = s;
            rp.a_count = n_sub_ang;
            [enc setComputePipelineState:c->pso_sirt_res];
            [enc setBuffer:img_b offset:img_off atIndex:0];
            [enc setBuffer:sino_b offset:sino_off atIndex:1];
            [enc setBuffer:sc->_priv[1] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[0] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[3] offset:0u atIndex:4];
            [enc setBytes:&rp length:sizeof rp atIndex:5];
            [enc dispatchThreads:MTLSizeMake(g->n_det, n_sub_ang, b_count)
                threadsPerThreadgroup:MTLSizeMake(tg_d, 1u, 1u)];

            [enc setComputePipelineState:c->pso_sirt_upd];
            [enc setBuffer:sc->_priv[3] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[2]
                    offset:(size_t)s * hw * sizeof(float)
                   atIndex:1];
            [enc setBuffer:sc->_priv[0] offset:0u atIndex:2];
            [enc setBuffer:img_b offset:img_off atIndex:3];
            [enc setBytes:&rp length:sizeof rp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(gx_s, gy_s, b_count)
                threadsPerThreadgroup:MTLSizeMake(16u, 8u, 1u)];
        }
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_tomo_sirt2d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_sirt2d_desc *desc,
    void *sino_buf, size_t sino_off, void *theta_buf, size_t theta_off,
    void *img_io_buf, size_t img_io_off)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_sirt2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sino_b = (__bridge id<MTLBuffer>)sino_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> img_b = (__bridge id<MTLBuffer>)img_io_buf;
        st = validate_bp2d_bufs(&desc->geom, sino_b, sino_off, th_b, theta_off,
                                img_b, img_io_off);
        if (st != BM_OK) {
            return st;
        }
        BmTomoScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_sirt2d_sub(eng, cb, sc, desc, sino_b, sino_off, th_b,
                               theta_off, img_b, img_io_off, 0u,
                               desc->geom.batch);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_tomo_sirt2d_f32(bm_gpu_tomo *eng,
                                 const bm_tomo_sirt2d_desc *desc,
                                 void *sino_buf, void *theta_buf,
                                 void *img_io_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_tomo_sirt2d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    const bm_tomo_radon2d_desc *g = &desc->geom;
    @autoreleasepool {
        id<MTLBuffer> sino_b = (__bridge id<MTLBuffer>)sino_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> img_b = (__bridge id<MTLBuffer>)img_io_buf;
        st = validate_bp2d_bufs(g, sino_b, 0u, th_b, 0u, img_b, 0u);
        if (st != BM_OK) {
            return st;
        }
        int any_priv = is_private_buf(sino_b) || is_private_buf(th_b) ||
                       is_private_buf(img_b);
        if (eng->mode == BM_TOMO_CPU || eng->mode == BM_TOMO_HETERO) {
            if (any_priv) {
                return BM_ERR_ARG;
            }
        }
        if (eng->mode == BM_TOMO_CPU) {
            return bm_cpu_tomo_sirt2d_f32(
                desc, (const float *)sino_b.contents,
                (const float *)th_b.contents, (float *)img_b.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        bm_tomo_mode eff = eng->mode;
        if (eff == BM_TOMO_AUTO) {
            eff = BM_TOMO_GPU;
        }

        if (eff == BM_TOMO_HETERO && g->batch >= 2u) {
            const uint64_t key = shape_key_6(g->batch, g->height, g->width,
                                             g->n_angles, desc->n_iters,
                                             desc->n_subsets + 30u);
            const double total_work = (double)g->batch * (double)g->height *
                                      (double)g->width * (double)g->n_angles *
                                      (double)desc->n_iters;
            const double frac = hetero_choose_frac(eng, TOMO_OP_SIRT2D, key,
                                                   total_work, 0.85);
            if (eng->user_split_frac == 0.0f && frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_sirt2d_f32(
                    desc, (const float *)sino_b.contents,
                    (const float *)th_b.contents, (float *)img_b.contents, 0u);
            }
            uint64_t step =
                cacheline_step_u64((uint64_t)g->height * (uint64_t)g->width * 4u);
            tomo_split_plan sp = plan_disjoint_split(g->batch, step, frac);
            if (sp.can_split) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_sirt2d_sub(eng, cb, eng->sync_scratch, desc, sino_b,
                                       0u, th_b, 0u, img_b, 0u, 0u,
                                       sp.gpu_count);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                int cal_wait = want_hetero_cal_wait(eng, TOMO_OP_SIRT2D, key) ||
                               (gpu_ns_out != NULL);
                uint64_t sig = 0ull;
                uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                uint64_t t_commit = bm_cpu_now_ns();
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                [cb commit];

                uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_tomo_sirt2d_f32_batch_range(
                    desc, (const float *)sino_b.contents,
                    (const float *)th_b.contents, (float *)img_b.contents,
                    sp.gpu_count, g->batch, 0u);
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;

                int gpu_early = 0;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime;
                        CFTimeInterval ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (eng->event.signaledValue >= sig) ? 1 : 0;
                    st = wait_event_spin(eng, sig);
                    if (st == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
                if (st == BM_OK && cst == BM_OK) {
                    double gw = total_work * ((double)sp.gpu_count /
                                              (double)g->batch);
                    hetero_record(eng, TOMO_OP_SIRT2D, key, gw, total_work - gw,
                                  t_commit_up, cb, cpu_dur, gpu_wall, cal_wait,
                                  gpu_early);
                }
                pthread_mutex_unlock(&eng->lock);
                return st != BM_OK ? st : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_sirt2d_sub(eng, cb, eng->sync_scratch, desc, sino_b, 0u,
                               th_b, 0u, img_b, 0u, 0u, g->batch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 4. 3D Circular Cone-Beam FDK: _encode & Blocking (+ Whole-Machine HETERO)
// ---------------------------------------------------------------------------

static bm_status validate_fdk3d_bufs(const bm_tomo_fdk3d_desc *desc,
                                     id<MTLBuffer> proj_b, size_t proj_off,
                                     id<MTLBuffer> th_b, size_t th_off,
                                     id<MTLBuffer> vol_b, size_t vol_off)
{
    bm_status st = bm_tomo_fdk3d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    size_t proj_bytes = (size_t)desc->n_angles * (size_t)desc->det_v *
                        (size_t)desc->det_u * sizeof(float);
    size_t th_bytes = (size_t)desc->n_angles * sizeof(float);
    size_t vol_bytes =
        (size_t)desc->nz * (size_t)desc->ny * (size_t)desc->nx * sizeof(float);
    if (!check_range(proj_b, proj_off, proj_bytes, 4u) ||
        !check_range(th_b, th_off, th_bytes, 4u) ||
        !check_range(vol_b, vol_off, vol_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(proj_b, proj_off, proj_bytes, vol_b, vol_off, vol_bytes) ||
        bufs_overlap(th_b, th_off, th_bytes, vol_b, vol_off, vol_bytes)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static bm_status encode_fdk3d_sub(bm_gpu_tomo *eng, id<MTLCommandBuffer> cb,
                                  BmTomoScratch *sc,
                                  const bm_tomo_fdk3d_desc *desc,
                                  id<MTLBuffer> proj_b, size_t proj_off,
                                  id<MTLBuffer> th_b, size_t th_off,
                                  id<MTLBuffer> vol_b, size_t vol_off,
                                  uint32_t z_start, uint32_t z_count,
                                  int skip_filter)
{
    tomo_gpu_cache *c = eng->cache;
    uint32_t tg_fft = 64u;
    if (!skip_filter) {
        bm_status st = check_fft_pso_limits(c, desc->det_u, desc->filter, 1,
                                            &tg_fft);
        if (st != BM_OK) {
            return st;
        }
    }
    if (c->pso_precomp_trig.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_fdk3d_bp.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, 0, (size_t)desc->n_angles * 8u)) {
        return BM_ERR_MEMORY;
    }
    if (!skip_filter) {
        bm_status st = prealloc_fft_scratch(eng->dev, sc,
                                            desc->n_angles * desc->det_v,
                                            desc->det_u, desc->filter, 1, 1, 2,
                                            3);
        if (st != BM_OK) {
            return st;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    encode_precomp_trig(enc, c, th_b, th_off, sc->_priv[0], desc->n_angles);
    id<MTLBuffer> p_use = proj_b;
    size_t p_off = proj_off;
    if (!skip_filter) {
        double eff_pitch =
            (double)desc->det_u_pitch * ((double)desc->sid / (double)desc->sdd);
        float cu = 0.5f * (float)(desc->det_u - 1u) + desc->det_u_offset;
        float cv = 0.5f * (float)(desc->det_v - 1u) + desc->det_v_offset;
        encode_fft_filter_locked(
            enc, c, proj_b, proj_off, sc->_priv[1], 0u, sc->_priv[2],
            sc->_priv[3], desc->n_angles * desc->det_v, desc->det_u,
            desc->filter, eff_pitch, desc->cutoff, 1, desc->det_v, desc->sdd,
            desc->det_u_pitch, desc->det_v_pitch, cu, cv, tg_fft);
        p_use = sc->_priv[1];
        p_off = 0u;
    }

    float scale = desc->bp_scale > 0.0f
                      ? desc->bp_scale
                      : (float)(TOMO_PI / (double)desc->n_angles);
    gpu_fdk_params fp = {
        .nx = desc->nx,
        .ny = desc->ny,
        .nz = desc->nz,
        .n_angles = desc->n_angles,
        .det_u = desc->det_u,
        .det_v = desc->det_v,
        .z_start = z_start,
        .z_count = z_count,
        .sid = desc->sid,
        .sdd = desc->sdd,
        .det_u_pitch = desc->det_u_pitch,
        .det_v_pitch = desc->det_v_pitch,
        .det_u_offset = desc->det_u_offset,
        .det_v_offset = desc->det_v_offset,
        .vox_x = desc->vox_x,
        .vox_y = desc->vox_y,
        .vox_z = desc->vox_z,
        .bp_scale = scale,
    };
    [enc setComputePipelineState:c->pso_fdk3d_bp];
    [enc setBuffer:p_use offset:p_off atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0u atIndex:1];
    [enc setBuffer:vol_b offset:vol_off atIndex:2];
    [enc setBytes:&fp length:sizeof fp atIndex:3];
    uint32_t gx = (desc->nx + 15u) >> 4u;
    uint32_t gy = (desc->ny + 7u) >> 3u;
    uint32_t gz = (z_count + 7u) >> 3u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(16u, 8u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_tomo_fdk3d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_fdk3d_desc *desc,
    void *proj_buf, size_t proj_off, void *theta_buf, size_t theta_off,
    void *vol_buf, size_t vol_off)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> proj_b = (__bridge id<MTLBuffer>)proj_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> vol_b = (__bridge id<MTLBuffer>)vol_buf;
        bm_status st = validate_fdk3d_bufs(desc, proj_b, proj_off, th_b,
                                           theta_off, vol_b, vol_off);
        if (st != BM_OK) {
            return st;
        }
        BmTomoScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_fdk3d_sub(eng, cb, sc, desc, proj_b, proj_off, th_b,
                              theta_off, vol_b, vol_off, 0u, desc->nz, 0);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_tomo_fdk3d_f32(bm_gpu_tomo *eng,
                                const bm_tomo_fdk3d_desc *desc, void *proj_buf,
                                void *theta_buf, void *vol_buf,
                                double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> proj_b = (__bridge id<MTLBuffer>)proj_buf;
        id<MTLBuffer> th_b = (__bridge id<MTLBuffer>)theta_buf;
        id<MTLBuffer> vol_b = (__bridge id<MTLBuffer>)vol_buf;
        bm_status st =
            validate_fdk3d_bufs(desc, proj_b, 0u, th_b, 0u, vol_b, 0u);
        if (st != BM_OK) {
            return st;
        }
        int any_priv = is_private_buf(proj_b) || is_private_buf(th_b) ||
                       is_private_buf(vol_b);
        if (eng->mode == BM_TOMO_CPU || eng->mode == BM_TOMO_HETERO) {
            if (any_priv) {
                return BM_ERR_ARG;
            }
        }
        if (eng->mode == BM_TOMO_CPU) {
            return bm_cpu_tomo_fdk3d_f32(
                desc, (const float *)proj_b.contents,
                (const float *)th_b.contents, (float *)vol_b.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        bm_tomo_mode eff = eng->mode;
        if (eff == BM_TOMO_AUTO) {
            if (!any_priv && desc->nz >= 128u &&
                (uint64_t)desc->nx * (uint64_t)desc->ny * (uint64_t)desc->nz >=
                    16777216ull) {
                eff = BM_TOMO_HETERO;
            } else {
                eff = BM_TOMO_GPU;
            }
        }

        if (eff == BM_TOMO_HETERO) {
            const uint64_t key =
                shape_key_6(desc->nx, desc->ny, desc->nz, desc->n_angles,
                            desc->det_u, desc->det_v);
            const double total_work = (double)desc->nx * (double)desc->ny *
                                      (double)desc->nz * (double)desc->n_angles;
            const double frac = hetero_choose_frac(eng, TOMO_OP_FDK3D, key,
                                                   total_work, 0.92);
            if (eng->user_split_frac == 0.0f && frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_fdk3d_f32(
                    desc, (const float *)proj_b.contents,
                    (const float *)th_b.contents, (float *)vol_b.contents, 0u);
            }
            const uint64_t z_step =
                cacheline_step_u64((uint64_t)desc->ny * (uint64_t)desc->nx * 4u);
            tomo_split_plan sp = plan_disjoint_split(desc->nz, z_step, frac);
            if (sp.can_split) {
                uint32_t tg_fft = 64u;
                st = check_fft_pso_limits(eng->cache, desc->det_u, desc->filter,
                                          1, &tg_fft);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                size_t proj_bytes = (size_t)desc->n_angles *
                                    (size_t)desc->det_v * (size_t)desc->det_u *
                                    sizeof(float);
                if (!ensure_shared_filt(eng->sync_scratch, eng->dev,
                                        proj_bytes) ||
                    prealloc_fft_scratch(eng->dev, eng->sync_scratch,
                                         desc->n_angles * desc->det_v,
                                         desc->det_u, desc->filter, 1, -1, 2,
                                         3) != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_MEMORY;
                }
                // CB1: GPU cosine-weight + FFT ramp filter -> shared_filt.
                id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
                id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
                if (cb1 == nil || cb2 == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
                if (e1 == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                double eff_pitch = (double)desc->det_u_pitch *
                                   ((double)desc->sid / (double)desc->sdd);
                float cu =
                    0.5f * (float)(desc->det_u - 1u) + desc->det_u_offset;
                float cv =
                    0.5f * (float)(desc->det_v - 1u) + desc->det_v_offset;
                encode_fft_filter_locked(
                    e1, eng->cache, proj_b, 0u,
                    eng->sync_scratch->_shared_filt, 0u,
                    eng->sync_scratch->_priv[2], eng->sync_scratch->_priv[3],
                    desc->n_angles * desc->det_v, desc->det_u, desc->filter,
                    eff_pitch, desc->cutoff, 1, desc->det_v, desc->sdd,
                    desc->det_u_pitch, desc->det_v_pitch, cu, cv, tg_fft);
                [e1 endEncoding];
                uint64_t filt_sig = ++eng->signal;
                [cb1 encodeSignalEvent:eng->event value:filt_sig];

                // CB2: GPU Z-slices [0, sp.gpu_count) queued immediately behind CB1.
                st = encode_fdk3d_sub(eng, cb2, eng->sync_scratch, desc,
                                      eng->sync_scratch->_shared_filt, 0u, th_b,
                                      0u, vol_b, 0u, 0u, sp.gpu_count, 1);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                int cal_wait = want_hetero_cal_wait(eng, TOMO_OP_FDK3D, key) ||
                               (gpu_ns_out != NULL);
                uint64_t done_sig = 0ull;
                if (!cal_wait) {
                    done_sig = ++eng->signal;
                    [cb2 encodeSignalEvent:eng->event value:done_sig];
                }
                [cb1 commit];
                [cb2 commit];

                bm_status cst = wait_event_spin(eng, filt_sig);
                if (cst == BM_OK &&
                    cb1.status == MTLCommandBufferStatusError) {
                    cst = BM_ERR_GPU;
                }
                uint64_t t_c0_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                uint64_t t_c0 = bm_cpu_now_ns();
                if (cst == BM_OK) {
                    cst = bm_cpu_tomo_fdk3d_bp_f32_z_range(
                        desc,
                        (const float *)eng->sync_scratch->_shared_filt.contents,
                        (const float *)th_b.contents, (float *)vol_b.contents,
                        sp.gpu_count, desc->nz, 0u);
                }
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;

                int gpu_early = 0;
                if (cal_wait) {
                    [cb1 waitUntilCompleted];
                    [cb2 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted ||
                        cb2.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs1 = cb1.GPUStartTime;
                        CFTimeInterval ge1 = cb1.GPUEndTime;
                        CFTimeInterval gs2 = cb2.GPUStartTime;
                        CFTimeInterval ge2 = cb2.GPUEndTime;
                        double d1 =
                            (ge1 > gs1 && gs1 > 0.0) ? (ge1 - gs1) * 1e9 : 0.0;
                        double d2 =
                            (ge2 > gs2 && gs2 > 0.0) ? (ge2 - gs2) * 1e9 : 0.0;
                        *gpu_ns_out = d1 + d2;
                    }
                } else {
                    gpu_early = (eng->event.signaledValue >= done_sig) ? 1 : 0;
                    st = wait_event_spin(eng, done_sig);
                    if (st == BM_OK &&
                        cb2.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                uint64_t gpu_wall = bm_cpu_now_ns() - t_c0;
                if (st == BM_OK && cst == BM_OK) {
                    double gw = total_work * ((double)sp.gpu_count /
                                              (double)desc->nz);
                    hetero_record(eng, TOMO_OP_FDK3D, key, gw, total_work - gw,
                                  t_c0_up, cb2, cpu_dur, gpu_wall, cal_wait,
                                  gpu_early);
                }
                pthread_mutex_unlock(&eng->lock);
                return st != BM_OK ? st : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_fdk3d_sub(eng, cb, eng->sync_scratch, desc, proj_b, 0u,
                              th_b, 0u, vol_b, 0u, 0u, desc->nz, 0);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 5. 2D/3D Chambolle-Pock TV Denoising: _encode & Blocking
// ---------------------------------------------------------------------------

static bm_status validate_tv_bufs(const bm_tomo_tv_desc *desc,
                                  id<MTLBuffer> f_b, size_t f_off,
                                  id<MTLBuffer> u_b, size_t u_off)
{
    bm_status st = bm_tomo_tv_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    size_t tot_bytes = (size_t)desc->batch * (size_t)desc->nz *
                       (size_t)desc->ny * (size_t)desc->nx * sizeof(float);
    if (!check_range(f_b, f_off, tot_bytes, 4u) ||
        !check_range(u_b, u_off, tot_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(f_b, f_off, tot_bytes, u_b, u_off, tot_bytes)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static bm_status encode_tv_sub(bm_gpu_tomo *eng, id<MTLCommandBuffer> cb,
                               BmTomoScratch *sc, const bm_tomo_tv_desc *desc,
                               id<MTLBuffer> f_b, size_t f_off,
                               id<MTLBuffer> u_b, size_t u_off,
                               uint32_t b_start, uint32_t b_count)
{
    tomo_gpu_cache *c = eng->cache;
    const size_t vol = (size_t)desc->nz * (size_t)desc->ny * (size_t)desc->nx;
    const uint32_t d_act = (desc->nx > 1u ? 1u : 0u) +
                           (desc->ny > 1u ? 1u : 0u) +
                           (desc->nz > 1u ? 1u : 0u);
    if (desc->lambda == 0.0f || d_act == 0u) {
        if (c->pso_copy_f32.maxTotalThreadsPerThreadgroup < 64u) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        uint64_t n_el = (uint64_t)b_count * (uint64_t)vol;
        size_t boff = (size_t)b_start * vol * sizeof(float);
        [enc setComputePipelineState:c->pso_copy_f32];
        [enc setBuffer:f_b offset:f_off + boff atIndex:0];
        [enc setBuffer:u_b offset:u_off + boff atIndex:1];
        [enc setBytes:&n_el length:sizeof n_el atIndex:2];
        uint32_t tg = n_el < 64u ? (uint32_t)n_el : 64u;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    int use_f4 = ((desc->nx & 3u) == 0u && desc->nx >= 8u &&
                  (f_off & 15u) == 0u && (u_off & 15u) == 0u);
    if (use_f4) {
        if (c->pso_tv_dual_f4.maxTotalThreadsPerThreadgroup < 64u ||
            c->pso_tv_primal_f4.maxTotalThreadsPerThreadgroup < 64u) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (c->pso_tv_dual_gen.maxTotalThreadsPerThreadgroup < 64u ||
            c->pso_tv_primal_gen.maxTotalThreadsPerThreadgroup < 64u) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    const size_t sub_bytes = (size_t)b_count * vol * sizeof(float);
    const int is_3d = (desc->nz > 1u);
    if (!ensure_priv(sc, eng->dev, 0, sub_bytes) ||
        !ensure_priv(sc, eng->dev, 1, sub_bytes) ||
        !ensure_priv(sc, eng->dev, 2, sub_bytes) ||
        !ensure_priv(sc, eng->dev, 3, is_3d ? sub_bytes : 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    float tau = 0.0f, sigma = 0.0f, theta = 0.0f;
    bm_tomo_tv_resolve_steps(desc, &tau, &sigma, &theta);

    for (uint32_t k = 0u; k < desc->n_iters; k++) {
        float th_k = theta;
        if (desc->accelerated != 0u) {
            th_k = 1.0f / sqrtf(1.0f + 2.0f * tau);
        }
        gpu_tv_params tp = {
            .batch = desc->batch,
            .nz = desc->nz,
            .ny = desc->ny,
            .nx = desc->nx,
            .b_start = b_start,
            .b_count = b_count,
            .first_iter = (k == 0u) ? 1u : 0u,
            .last_iter = (k + 1u == desc->n_iters) ? 1u : 0u,
            .lambda = desc->lambda,
            .sigma = sigma,
            .tau = tau,
            .inv_1pt = 1.0f / (1.0f + tau),
            .theta = th_k,
            .align_flags = use_f4 ? 3u : 0u,
            .pad0 = 0u,
            .pad1 = 0u,
        };

        if (use_f4) {
            uint32_t nx4 = desc->nx >> 2u;
            uint32_t tgx = nx4 < 16u ? nx4 : 16u;
            uint32_t tgy = desc->ny < 4u ? desc->ny : 4u;
            [enc setComputePipelineState:c->pso_tv_dual_f4];
            if (k == 0u) {
                [enc setBuffer:f_b offset:f_off atIndex:0];
            } else {
                [enc setBuffer:sc->_priv[0] offset:0u atIndex:0];
            }
            [enc setBuffer:sc->_priv[1] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[2] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[3] offset:0u atIndex:3];
            [enc setBytes:&tp length:sizeof tp atIndex:4];
            [enc dispatchThreads:MTLSizeMake(nx4, desc->ny, b_count)
                threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1u)];

            [enc setComputePipelineState:c->pso_tv_primal_f4];
            [enc setBuffer:f_b offset:f_off atIndex:0];
            [enc setBuffer:sc->_priv[1] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[2] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[3] offset:0u atIndex:3];
            [enc setBuffer:u_b offset:u_off atIndex:4];
            [enc setBuffer:sc->_priv[0] offset:0u atIndex:5];
            [enc setBytes:&tp length:sizeof tp atIndex:6];
            [enc dispatchThreads:MTLSizeMake(nx4, desc->ny, b_count)
                threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1u)];
        } else {
            uint32_t tgx = desc->nx < 8u ? desc->nx : 8u;
            uint32_t tgy = desc->ny < 8u ? desc->ny : 8u;
            uint32_t gz = desc->nz * b_count;
            [enc setComputePipelineState:c->pso_tv_dual_gen];
            if (k == 0u) {
                [enc setBuffer:f_b offset:f_off atIndex:0];
            } else {
                [enc setBuffer:sc->_priv[0] offset:0u atIndex:0];
            }
            [enc setBuffer:sc->_priv[1] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[2] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[3] offset:0u atIndex:3];
            [enc setBytes:&tp length:sizeof tp atIndex:4];
            [enc dispatchThreads:MTLSizeMake(desc->nx, desc->ny, gz)
                threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1u)];

            [enc setComputePipelineState:c->pso_tv_primal_gen];
            [enc setBuffer:f_b offset:f_off atIndex:0];
            [enc setBuffer:sc->_priv[1] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[2] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[3] offset:0u atIndex:3];
            [enc setBuffer:u_b offset:u_off atIndex:4];
            [enc setBuffer:sc->_priv[0] offset:0u atIndex:5];
            [enc setBytes:&tp length:sizeof tp atIndex:6];
            [enc dispatchThreads:MTLSizeMake(desc->nx, desc->ny, gz)
                threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1u)];
        }

        if (desc->accelerated != 0u) {
            tau = th_k * tau;
            sigma = sigma / th_k;
        }
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_tomo_tv_denoise_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_tv_desc *desc,
    void *f_buf, size_t f_off, void *u_buf, size_t u_off)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> f_b = (__bridge id<MTLBuffer>)f_buf;
        id<MTLBuffer> u_b = (__bridge id<MTLBuffer>)u_buf;
        bm_status st = validate_tv_bufs(desc, f_b, f_off, u_b, u_off);
        if (st != BM_OK) {
            return st;
        }
        BmTomoScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_tv_sub(eng, cb, sc, desc, f_b, f_off, u_b, u_off, 0u,
                           desc->batch);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_tomo_tv_denoise_f32(bm_gpu_tomo *eng,
                                     const bm_tomo_tv_desc *desc, void *f_buf,
                                     void *u_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> f_b = (__bridge id<MTLBuffer>)f_buf;
        id<MTLBuffer> u_b = (__bridge id<MTLBuffer>)u_buf;
        bm_status st = validate_tv_bufs(desc, f_b, 0u, u_b, 0u);
        if (st != BM_OK) {
            return st;
        }
        int any_priv = is_private_buf(f_b) || is_private_buf(u_b);
        if (eng->mode == BM_TOMO_CPU || eng->mode == BM_TOMO_HETERO) {
            if (any_priv) {
                return BM_ERR_ARG;
            }
        }
        if (eng->mode == BM_TOMO_CPU) {
            return bm_cpu_tomo_tv_denoise_f32(
                desc, (const float *)f_b.contents, (float *)u_b.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        bm_tomo_mode eff = eng->mode;
        if (eff == BM_TOMO_AUTO) {
            // A small 2D denoise is CPU work; the 3D volume stays on the GPU
            // (64^3 is 9x cheaper there), so the arm is 2D-only. Both engines
            // pay for the iteration count, so it is in the work measure.
            const uint64_t work = (uint64_t)desc->batch * (uint64_t)desc->nz *
                                  (uint64_t)desc->ny * (uint64_t)desc->nx *
                                  (uint64_t)desc->n_iters;
            if (any_priv || desc->nz != 1u || work > TOMO_TV_AUTO_CPU_MAX_WORK) {
                eff = BM_TOMO_GPU;
            } else {
                // One thread, for the same reason as fbp2d: 1x1x128x128 is
                // 30 us pooled and 3031 us saturated, 118 and 125 on one
                // thread, against 142 and 295 for the GPU.
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_tv_denoise_f32(
                    desc, (const float *)f_b.contents, (float *)u_b.contents,
                    1u);
            }
        }

        if (eff == BM_TOMO_HETERO && desc->batch >= 2u) {
            const uint64_t key =
                shape_key_6(desc->batch, desc->nz, desc->ny, desc->nx,
                            desc->n_iters, desc->accelerated + 40u);
            const double total_work = (double)desc->batch * (double)desc->nz *
                                      (double)desc->ny * (double)desc->nx *
                                      (double)desc->n_iters;
            const double frac = hetero_choose_frac(eng, TOMO_OP_TV, key,
                                                   total_work, 0.85);
            if (eng->user_split_frac == 0.0f && frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_tomo_tv_denoise_f32(
                    desc, (const float *)f_b.contents, (float *)u_b.contents,
                    0u);
            }
            const uint64_t vol_bytes = (uint64_t)desc->nz * (uint64_t)desc->ny *
                                       (uint64_t)desc->nx * 4u;
            const uint64_t step = cacheline_step_u64(vol_bytes);
            tomo_split_plan sp = plan_disjoint_split(desc->batch, step, frac);
            if (sp.can_split) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_tv_sub(eng, cb, eng->sync_scratch, desc, f_b, 0u,
                                   u_b, 0u, 0u, sp.gpu_count);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                int cal_wait = want_hetero_cal_wait(eng, TOMO_OP_TV, key) ||
                               (gpu_ns_out != NULL);
                uint64_t sig = 0ull;
                uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                uint64_t t_commit = bm_cpu_now_ns();
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                [cb commit];

                uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_tomo_tv_denoise_f32_batch_range(
                    desc, (const float *)f_b.contents, (float *)u_b.contents,
                    sp.gpu_count, desc->batch, 0u);
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;

                int gpu_early = 0;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime;
                        CFTimeInterval ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (eng->event.signaledValue >= sig) ? 1 : 0;
                    st = wait_event_spin(eng, sig);
                    if (st == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
                if (st == BM_OK && cst == BM_OK) {
                    double gw = total_work * ((double)sp.gpu_count /
                                              (double)desc->batch);
                    hetero_record(eng, TOMO_OP_TV, key, gw, total_work - gw,
                                  t_commit_up, cb, cpu_dur, gpu_wall, cal_wait,
                                  gpu_early);
                }
                pthread_mutex_unlock(&eng->lock);
                return st != BM_OK ? st : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_tv_sub(eng, cb, eng->sync_scratch, desc, f_b, 0u, u_b, 0u,
                           0u, desc->batch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}
