// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/img.h>
#include <baremetal/timing.h>

// Hidden CPU helpers defined in src/cpu_img.c for zero-copy whole-machine
// row-band execution.
__attribute__((visibility("hidden"))) void
bm_img_build_gaussian_kernel(uint32_t radius, float sigma, float *out_k);

__attribute__((visibility("hidden"))) void
bm_img_build_equalize_lut(uint32_t channels, uint64_t total_pixels,
                          const uint32_t *hist, uint8_t lut[4][256]);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_sep_conv2d_rows(const bm_img_desc *src_desc, const void *src,
                           const bm_img_desc *dst_desc, void *dst,
                           uint32_t radius, const float *kx, const float *ky,
                           bm_img_border border, uint32_t threads,
                           uint32_t row_start, uint32_t row_end);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_bilateral_rows(const bm_img_desc *src_desc, const void *src,
                          const bm_img_desc *dst_desc, void *dst,
                          uint32_t radius, float sigma_space, float sigma_range,
                          bm_img_border border, uint32_t threads,
                          uint32_t row_start, uint32_t row_end);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_resize_rows(const bm_img_desc *src_desc, const void *src,
                       const bm_img_desc *dst_desc, void *dst,
                       bm_img_interp interp, uint32_t threads,
                       uint32_t row_start, uint32_t row_end);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_sobel_rows(const bm_img_desc *src_desc, const void *src,
                      const bm_img_desc *dst_desc, void *dst,
                      bm_img_border border, uint32_t threads,
                      uint32_t row_start, uint32_t row_end);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_histogram_rows(const bm_img_desc *src_desc, const void *src,
                          uint32_t *hist_out, uint32_t threads,
                          uint32_t row_start, uint32_t row_end);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_equalize_lut_rows(const bm_img_desc *src_desc, const void *src,
                             const bm_img_desc *dst_desc, void *dst,
                             const uint8_t lut[4][256], uint32_t threads,
                             uint32_t row_start, uint32_t row_end);

#define IMG_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define IMG_HETERO_RATE_WEIGHT 0.5
#define IMG_HETERO_SNAP_RATIO 1.35
#define IMG_HETERO_OH_CAP_NS 2000000ull
#define IMG_HETERO_HYSTERESIS 0.02
#define IMG_HETERO_MIN_FRAC 0.25
#define IMG_HETERO_MAX_FRAC 0.94
#define IMG_HIST_NTG 160u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline size_t img_eb(bm_img_dtype dt)
{
    switch (dt) {
    case BM_IMG_U8:
        return 1u;
    case BM_IMG_F16:
        return 2u;
    case BM_IMG_F32:
        return 4u;
    default:
        return 0u;
    }
}

static inline uint32_t img_stride(const bm_img_desc *d)
{
    return d->stride_elems == 0u ? (d->width * d->channels) : d->stride_elems;
}

static inline size_t img_bytes(const bm_img_desc *d)
{
    return (size_t)d->height * (size_t)img_stride(d) * img_eb(d->dtype);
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
    if (a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static inline int valid_border(bm_img_border b)
{
    return b == BM_IMG_BORDER_CLAMP || b == BM_IMG_BORDER_ZERO;
}

static inline int valid_interp(bm_img_interp m)
{
    return m == BM_IMG_INTERP_BILINEAR || m == BM_IMG_INTERP_BICUBIC ||
           m == BM_IMG_INTERP_LANCZOS3;
}

static inline int valid_mode(bm_img_mode m)
{
    return m >= BM_IMG_AUTO && m <= BM_IMG_HETERO;
}

// ---------------------------------------------------------------------------
// Shared MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_sep_params {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride; // elements (or pixels for _c4 aligned)
    uint32_t dst_stride; // elements (or pixels for _c4 aligned)
    uint32_t channels;
    uint32_t dtype;      // 0=U8, 1=F32, 2=F16
    uint32_t border;     // 0=CLAMP, 1=ZERO
    uint32_t radius;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t tmp_y0;
    uint32_t tmp_h;
    uint32_t strip_h;
    uint32_t ring_h;
    uint32_t sym_x;
    uint32_t sym_y;
    float kx[64];
    float ky[64];
} gpu_sep_params;

typedef struct gpu_bilat_params {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride;
    uint32_t dst_stride;
    uint32_t channels;
    uint32_t dtype;
    uint32_t border;
    uint32_t radius;
    uint32_t row_start;
    uint32_t row_end;
    float neg_inv2ss;
    float neg_inv2sr;
    float neg_inv2ss_l2e;
    float neg_inv2sr_l2e;
    uint32_t pad0;
    uint32_t pad1;
} gpu_bilat_params;

typedef struct gpu_res_lut_params {
    uint32_t src_d;
    uint32_t dst_d;
    uint32_t interp; // 0=bilinear, 1=bicubic, 2=lanczos3
    uint32_t pad0;
} gpu_res_lut_params;

typedef struct gpu_res_lut16 {
    int32_t start;
    uint32_t count;
    float w[16];
} gpu_res_lut16;

typedef struct gpu_res_params {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t src_stride;
    uint32_t dst_stride;
    uint32_t channels;
    uint32_t dtype;
    uint32_t interp;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t tmp_y0;
    uint32_t tmp_h;
    uint32_t pad0;
} gpu_res_params;

typedef struct gpu_sobel_params {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride;
    uint32_t dst_stride;
    uint32_t channels;
    uint32_t dtype;
    uint32_t border;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t pad0;
} gpu_sobel_params;

typedef struct gpu_hist_params {
    uint32_t width;
    uint32_t height;
    uint32_t src_stride;
    uint32_t dst_stride;
    uint32_t channels;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t npix4;
    uint32_t ntg;
    uint32_t pad0;
} gpu_hist_params;

// ---------------------------------------------------------------------------
// Metal Shading Language Kernels (MTLMathModeSafe, strict float32 acc)
// ---------------------------------------------------------------------------

static NSString *img_metal_source(void)
{
    return @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct SepP {\n"
    "    uint width, height, src_stride, dst_stride;\n"
    "    uint channels, dtype, border, radius;\n"
    "    uint row_start, row_end, tmp_y0, tmp_h;\n"
    "    uint strip_h, ring_h, sym_x, sym_y;\n"
    "    float kx[64];\n"
    "    float ky[64];\n"
    "};\n"
    "\n"
    "struct BilatP {\n"
    "    uint width, height, src_stride, dst_stride;\n"
    "    uint channels, dtype, border, radius;\n"
    "    uint row_start, row_end;\n"
    "    float neg_inv2ss, neg_inv2sr;\n"
    "    float neg_inv2ss_l2e, neg_inv2sr_l2e;\n"
    "    uint pad0, pad1;\n"
    "};\n"
    "\n"
    "struct ResLutP { uint src_d, dst_d, interp, pad0; };\n"
    "struct ResLut16 { int start; uint count; float w[16]; };\n"
    "struct ResP {\n"
    "    uint src_w, src_h, dst_w, dst_h;\n"
    "    uint src_stride, dst_stride, channels, dtype;\n"
    "    uint interp, row_start, row_end, tmp_y0, tmp_h, pad0;\n"
    "};\n"
    "struct SobelP {\n"
    "    uint width, height, src_stride, dst_stride;\n"
    "    uint channels, dtype, border, row_start, row_end, pad0;\n"
    "};\n"
    "struct HistP {\n"
    "    uint width, height, src_stride, dst_stride;\n"
    "    uint channels, row_start, row_end, npix4, ntg, pad0;\n"
    "};\n"
    "\n"
    "static inline uchar quant_u8(float v) {\n"
    "    return uchar(clamp(floor(v + 0.5f), 0.0f, 255.0f));\n"
    "}\n"
    "static inline uchar4 quant_u8_4(float4 v) {\n"
    "    return uchar4(clamp(floor(v + 0.5f), 0.0f, 255.0f));\n"
    "}\n"
    "static inline uint w_add(uint a, uint b, uint m) { uint s = a + b; return s >= m ? s - m : s; }\n"
    "static inline uint w_sub(uint a, uint b, uint m) { return a >= b ? a - b : a + m - b; }\n"
    "\n"
    "static inline float fast_exp_neg(float x) {\n"
    "    if (x <= -87.3f) return 0.0f;\n"
    "    float k = rint(x * 1.4426950408889634f);\n"
    "    float r = fma(-k, 0.693145751953125f, x);\n"
    "    r = fma(-k, 1.428606765330187045e-6f, r);\n"
    "    float r2 = r * r;\n"
    "    float p23 = fma(0x1.5554dep-3f, r, 0x1.000000p-1f);\n"
    "    float p45 = fma(0x1.120b66p-7f, r, 0x1.5554b8p-5f);\n"
    "    float poly = fma(r2, fma(r2, fma(0x1.6d7580p-10f, r2, p45), p23), r);\n"
    "    float s = as_type<float>((int(k) + 127) << 23);\n"
    "    return fma(poly, s, s);\n"
    "}\n"
    "\n"
    "static inline float ld_gen(const device uchar *src, uint dtype, ulong idx) {\n"
    "    if (dtype == 0u) return float(src[idx]);\n"
    "    if (dtype == 2u) return float(((const device half *)src)[idx]);\n"
    "    return ((const device float *)src)[idx];\n"
    "}\n"
    "static inline void st_gen(device uchar *dst, uint dtype, ulong idx, float v) {\n"
    "    if (dtype == 0u) dst[idx] = quant_u8(v);\n"
    "    else if (dtype == 2u) ((device half *)dst)[idx] = half(v);\n"
    "    else ((device float *)dst)[idx] = v;\n"
    "}\n"
    "\n"
    "// ---- 1. Single-pass streaming ring-buffer 2D separable conv (aligned C=4, r<=12) ----\n"
    "static inline float4 hrow_u8_c4(const device uchar4 *src, int sy, int gx, int wm1, int hm1,\n"
    "                                uint sst, uint r, uint border, uint sym_x, constant float *kx) {\n"
    "    if ((sy < 0 || sy > hm1) && border == 1u) return float4(0.0f);\n"
    "    const device uchar4 *rp = src + (ulong)clamp(sy, 0, hm1) * sst;\n"
    "    bool int_x = (gx >= int(r) && gx + int(r) <= wm1);\n"
    "    if (sym_x != 0u) {\n"
    "        float4 a = float4(rp[gx]) * kx[r];\n"
    "        if (int_x) {\n"
    "            for (uint d = 1u; d <= r; d++)\n"
    "                a = fma(float4(rp[gx - int(d)]) + float4(rp[gx + int(d)]), kx[r - d], a);\n"
    "        } else {\n"
    "            for (uint d = 1u; d <= r; d++) {\n"
    "                int xl = gx - int(d), xr = gx + int(d);\n"
    "                float4 vl = (xl < 0 && border == 1u) ? float4(0.0f) : float4(rp[clamp(xl, 0, wm1)]);\n"
    "                float4 vr = (xr > wm1 && border == 1u) ? float4(0.0f) : float4(rp[clamp(xr, 0, wm1)]);\n"
    "                a = fma(vl + vr, kx[r - d], a);\n"
    "            }\n"
    "        }\n"
    "        return a;\n"
    "    }\n"
    "    uint klen = 2u * r + 1u;\n"
    "    float4 a = float4(0.0f);\n"
    "    if (int_x) {\n"
    "        const device uchar4 *p = rp + (gx - int(r));\n"
    "        for (uint j = 0u; j < klen; j++) a = fma(float4(p[j]), kx[j], a);\n"
    "    } else {\n"
    "        for (uint j = 0u; j < klen; j++) {\n"
    "            int sx = gx - int(r) + int(j);\n"
    "            if (sx >= 0 && sx <= wm1) a = fma(float4(rp[sx]), kx[j], a);\n"
    "            else if (border == 0u) a = fma(float4(rp[clamp(sx, 0, wm1)]), kx[j], a);\n"
    "        }\n"
    "    }\n"
    "    return a;\n"
    "}\n"
    "\n"
    "// Fast U8 single-pass ring-buffer using half4 horizontal row staging (exact for 0..255!)\n"
    "kernel void sep_ring_u8_c4(const device uchar4 *src [[buffer(0)]],\n"
    "                           device uchar4 *dst [[buffer(1)]],\n"
    "                           constant SepP &P [[buffer(2)]],\n"
    "                           threadgroup float4 *ring [[threadgroup(0)]],\n"
    "                           threadgroup half4 *srow [[threadgroup(1)]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint2 tid [[thread_position_in_threadgroup]]) {\n"
    "    constexpr uint TW = 32u, TY = 4u, RS = 33u;\n"
    "    const uint r = P.radius, rh = P.ring_h, bw = TW + 2u * r;\n"
    "    const int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    const int ox = int(tgid.x * TW) - int(r);\n"
    "    const int gx = int(tgid.x * TW + tid.x);\n"
    "    const int y0 = int(P.row_start + tgid.y * P.strip_h);\n"
    "    if (y0 >= int(P.row_end)) return;\n"
    "    const int y_end = min(int(P.row_end), y0 + int(P.strip_h));\n"
    "    const bool in_x = (gx < int(P.width));\n"
    "    const uint klen = 2u * r + 1u;\n"
    "    const uint pre = 2u * r;\n"
    "    threadgroup half4 *my_s = srow + tid.y * bw;\n"
    "    for (uint t = 0u; t < pre; t += TY) {\n"
    "        uint tt = t + tid.y;\n"
    "        if (tt < pre) {\n"
    "            int sy = y0 - int(r) + int(tt);\n"
    "            bool yz = ((sy < 0 || sy > hm1) && P.border == 1u);\n"
    "            const device uchar4 *rp = src + (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "            for (uint tx = tid.x; tx < bw; tx += TW) {\n"
    "                int sx = ox + int(tx);\n"
    "                bool xz = yz || ((sx < 0 || sx > wm1) && P.border == 1u);\n"
    "                my_s[tx] = xz ? half4(0.0h) : half4(rp[clamp(sx, 0, wm1)]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tt < pre && in_x) {\n"
    "            uint c = tid.x + r;\n"
    "            float4 a;\n"
    "            if (P.sym_x != 0u) {\n"
    "                a = float4(my_s[c]) * P.kx[r];\n"
    "                for (uint d = 1u; d <= r; d++)\n"
    "                    a = fma(float4(my_s[c - d] + my_s[c + d]), P.kx[r - d], a);\n"
    "            } else {\n"
    "                a = float4(0.0f);\n"
    "                for (uint j = 0u; j < klen; j++) a = fma(float4(my_s[tid.x + j]), P.kx[j], a);\n"
    "            }\n"
    "            ring[tt * RS + tid.x] = a;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    uint sb = pre; if (sb >= rh) sb -= rh;\n"
    "    for (int yb = y0; yb < y_end; yb += int(TY)) {\n"
    "        int sy = yb + int(r) + int(tid.y);\n"
    "        bool yz = ((sy < 0 || sy > hm1) && P.border == 1u);\n"
    "        const device uchar4 *rp = src + (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "        for (uint tx = tid.x; tx < bw; tx += TW) {\n"
    "            int sx = ox + int(tx);\n"
    "            bool xz = yz || ((sx < 0 || sx > wm1) && P.border == 1u);\n"
    "            my_s[tx] = xz ? half4(0.0h) : half4(rp[clamp(sx, 0, wm1)]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (in_x) {\n"
    "            uint c = tid.x + r;\n"
    "            float4 a;\n"
    "            if (P.sym_x != 0u) {\n"
    "                a = float4(my_s[c]) * P.kx[r];\n"
    "                for (uint d = 1u; d <= r; d++)\n"
    "                    a = fma(float4(my_s[c - d] + my_s[c + d]), P.kx[r - d], a);\n"
    "            } else {\n"
    "                a = float4(0.0f);\n"
    "                for (uint j = 0u; j < klen; j++) a = fma(float4(my_s[tid.x + j]), P.kx[j], a);\n"
    "            }\n"
    "            ring[w_add(sb, tid.y, rh) * RS + tid.x] = a;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        int gy = yb + int(tid.y);\n"
    "        if (in_x && gy < y_end) {\n"
    "            uint c = w_add(w_sub(sb, r, rh), tid.y, rh);\n"
    "            float4 a;\n"
    "            if (P.sym_y != 0u) {\n"
    "                a = ring[c * RS + tid.x] * P.ky[r];\n"
    "                for (uint d = 1u; d <= r; d++)\n"
    "                    a = fma(ring[w_sub(c, d, rh) * RS + tid.x] + ring[w_add(c, d, rh) * RS + tid.x], P.ky[r - d], a);\n"
    "            } else {\n"
    "                a = float4(0.0f);\n"
    "                uint s0 = w_sub(c, r, rh);\n"
    "                for (uint j = 0u; j < klen; j++) {\n"
    "                    a = fma(ring[s0 * RS + tid.x], P.ky[j], a);\n"
    "                    s0++; if (s0 == rh) s0 = 0u;\n"
    "                }\n"
    "            }\n"
    "            dst[(ulong)gy * P.dst_stride + (ulong)gx] = quant_u8_4(a);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        sb = w_add(sb, TY, rh);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Fast 2px/thread 16x16 symmetric normalized U8 single-pass streaming ring\n"
    "// (strict float32 acc, hardware unpack_unorm4x8_to_half & pack_float_to_unorm4x8)\n"
    "kernel void sep_ring_u8_sym2_c4(const device uint *src [[buffer(0)]],\n"
    "                                device uint *dst [[buffer(1)]],\n"
    "                                constant SepP &P [[buffer(2)]],\n"
    "                                threadgroup half4 *ring [[threadgroup(0)]],\n"
    "                                uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                                uint2 tid [[thread_position_in_threadgroup]],\n"
    "                                uint2 tgsz [[threads_per_threadgroup]]) {\n"
    "    constexpr uint PX = 2u, W = 32u, RS = 32u;\n"
    "    const uint TY = tgsz.y, r = P.radius, rh = P.ring_h;\n"
    "    const int ir = int(r), wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    const int gx0 = int(tgid.x * W + tid.x * PX);\n"
    "    const int y0 = int(P.row_start + tgid.y * P.strip_h);\n"
    "    if (y0 >= int(P.row_end)) return;\n"
    "    const int y_end = min(int(P.row_end), y0 + int(P.strip_h));\n"
    "    const bool in_x = (gx0 < int(P.width));\n"
    "    const bool int_x = (gx0 >= ir && gx0 + 1 + ir <= wm1);\n"
    "    const uint col = tid.x * PX;\n"
    "    auto hrow2 = [&](int sy, uint slot) {\n"
    "        threadgroup half4 *out = ring + slot * RS + col;\n"
    "        if (!in_x || ((sy < 0 || sy > hm1) && P.border == 1u)) {\n"
    "            out[0] = half4(0.0h); out[1] = half4(0.0h);\n"
    "            return;\n"
    "        }\n"
    "        const device uint *rp = src + (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "        float4 a0 = float4(0.0f), a1 = float4(0.0f);\n"
    "        if (int_x) {\n"
    "            const device uint *base = rp + gx0;\n"
    "            half4 prev_l = unpack_unorm4x8_to_half(base[0]);\n"
    "            half4 prev_r = unpack_unorm4x8_to_half(base[1]);\n"
    "            a0 = float4(prev_l) * P.kx[r];\n"
    "            a1 = float4(prev_r) * P.kx[r];\n"
    "            for (int d = 1; d <= ir; d++) {\n"
    "                half4 vl = unpack_unorm4x8_to_half(base[-d]);\n"
    "                half4 vr = unpack_unorm4x8_to_half(base[1 + d]);\n"
    "                float kw = P.kx[r - uint(d)];\n"
    "                a0 = fma(float4(vl) + float4(prev_r), kw, a0);\n"
    "                a1 = fma(float4(prev_l) + float4(vr), kw, a1);\n"
    "                prev_l = vl; prev_r = vr;\n"
    "            }\n"
    "        } else {\n"
    "            for (int t = -ir; t <= ir + 1; t++) {\n"
    "                int sx = gx0 + t;\n"
    "                half4 v = ((sx < 0 || sx > wm1) && P.border == 1u)\n"
    "                              ? half4(0.0h)\n"
    "                              : unpack_unorm4x8_to_half(rp[clamp(sx, 0, wm1)]);\n"
    "                if (t <= ir) a0 = fma(float4(v), P.kx[t + ir], a0);\n"
    "                if (t >= 1 - ir) a1 = fma(float4(v), P.kx[t - 1 + ir], a1);\n"
    "            }\n"
    "        }\n"
    "        out[0] = half4(a0); out[1] = half4(a1);\n"
    "    };\n"
    "    const uint pre = 2u * r;\n"
    "    for (uint t = tid.y; t < pre; t += TY) hrow2(y0 - ir + int(t), t);\n"
    "    uint sb = pre; if (sb >= rh) sb -= rh;\n"
    "    for (int yb = y0; yb < y_end; yb += int(TY)) {\n"
    "        hrow2(yb + ir + int(tid.y), w_add(sb, tid.y, rh));\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        int gy = yb + int(tid.y);\n"
    "        if (in_x && gy < y_end) {\n"
    "            uint c = w_add(w_sub(sb, r, rh), tid.y, rh);\n"
    "            threadgroup half4 *rc = ring + c * RS + col;\n"
    "            float4 a0 = float4(rc[0]) * P.ky[r];\n"
    "            float4 a1 = float4(rc[1]) * P.ky[r];\n"
    "            for (uint d = 1u; d <= r; d++) {\n"
    "                threadgroup half4 *r0 = ring + w_sub(c, d, rh) * RS + col;\n"
    "                threadgroup half4 *r1 = ring + w_add(c, d, rh) * RS + col;\n"
    "                float kw = P.ky[r - d];\n"
    "                a0 = fma(float4(r0[0]) + float4(r1[0]), kw, a0);\n"
    "                a1 = fma(float4(r0[1]) + float4(r1[1]), kw, a1);\n"
    "            }\n"
    "            ulong bd = (ulong)gy * P.dst_stride + (ulong)gx0;\n"
    "            uint p0 = pack_float_to_unorm4x8(a0);\n"
    "            if (gx0 + 1 < int(P.width)) {\n"
    "                uint p1 = pack_float_to_unorm4x8(a1);\n"
    "                if (P.sym_x == 2u) {\n"
    "                    *(device uint2 *)(dst + bd) = uint2(p0, p1);\n"
    "                } else {\n"
    "                    dst[bd] = p0; dst[bd + 1u] = p1;\n"
    "                }\n"
    "            } else {\n"
    "                dst[bd] = p0;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        sb = w_add(sb, TY, rh);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline float4 hrow_f32_c4(const device float4 *src, int sy, int gx, int wm1, int hm1,\n"
    "                                 uint sst, uint r, uint border, uint sym_x, constant float *kx) {\n"
    "    if ((sy < 0 || sy > hm1) && border == 1u) return float4(0.0f);\n"
    "    const device float4 *rp = src + (ulong)clamp(sy, 0, hm1) * sst;\n"
    "    bool int_x = (gx >= int(r) && gx + int(r) <= wm1);\n"
    "    if (sym_x != 0u) {\n"
    "        float4 a = rp[gx] * kx[r];\n"
    "        if (int_x) {\n"
    "            for (uint d = 1u; d <= r; d++) a = fma(rp[gx - int(d)] + rp[gx + int(d)], kx[r - d], a);\n"
    "        } else {\n"
    "            for (uint d = 1u; d <= r; d++) {\n"
    "                int xl = gx - int(d), xr = gx + int(d);\n"
    "                float4 vl = (xl < 0 && border == 1u) ? float4(0.0f) : rp[clamp(xl, 0, wm1)];\n"
    "                float4 vr = (xr > wm1 && border == 1u) ? float4(0.0f) : rp[clamp(xr, 0, wm1)];\n"
    "                a = fma(vl + vr, kx[r - d], a);\n"
    "            }\n"
    "        }\n"
    "        return a;\n"
    "    }\n"
    "    uint klen = 2u * r + 1u;\n"
    "    float4 a = float4(0.0f);\n"
    "    if (int_x) {\n"
    "        const device float4 *p = rp + (gx - int(r));\n"
    "        for (uint j = 0u; j < klen; j++) a = fma(p[j], kx[j], a);\n"
    "    } else {\n"
    "        for (uint j = 0u; j < klen; j++) {\n"
    "            int sx = gx - int(r) + int(j);\n"
    "            if (sx >= 0 && sx <= wm1) a = fma(rp[sx], kx[j], a);\n"
    "            else if (border == 0u) a = fma(rp[clamp(sx, 0, wm1)], kx[j], a);\n"
    "        }\n"
    "    }\n"
    "    return a;\n"
    "}\n"
    "\n"
    "static inline float4 hrow_f16_c4(const device half4 *src, int sy, int gx, int wm1, int hm1,\n"
    "                                 uint sst, uint r, uint border, uint sym_x, constant float *kx) {\n"
    "    if ((sy < 0 || sy > hm1) && border == 1u) return float4(0.0f);\n"
    "    const device half4 *rp = src + (ulong)clamp(sy, 0, hm1) * sst;\n"
    "    bool int_x = (gx >= int(r) && gx + int(r) <= wm1);\n"
    "    if (sym_x != 0u) {\n"
    "        float4 a = float4(rp[gx]) * kx[r];\n"
    "        if (int_x) {\n"
    "            for (uint d = 1u; d <= r; d++)\n"
    "                a = fma(float4(rp[gx - int(d)]) + float4(rp[gx + int(d)]), kx[r - d], a);\n"
    "        } else {\n"
    "            for (uint d = 1u; d <= r; d++) {\n"
    "                int xl = gx - int(d), xr = gx + int(d);\n"
    "                float4 vl = (xl < 0 && border == 1u) ? float4(0.0f) : float4(rp[clamp(xl, 0, wm1)]);\n"
    "                float4 vr = (xr > wm1 && border == 1u) ? float4(0.0f) : float4(rp[clamp(xr, 0, wm1)]);\n"
    "                a = fma(vl + vr, kx[r - d], a);\n"
    "            }\n"
    "        }\n"
    "        return a;\n"
    "    }\n"
    "    uint klen = 2u * r + 1u;\n"
    "    float4 a = float4(0.0f);\n"
    "    if (int_x) {\n"
    "        const device half4 *p = rp + (gx - int(r));\n"
    "        for (uint j = 0u; j < klen; j++) a = fma(float4(p[j]), kx[j], a);\n"
    "    } else {\n"
    "        for (uint j = 0u; j < klen; j++) {\n"
    "            int sx = gx - int(r) + int(j);\n"
    "            if (sx >= 0 && sx <= wm1) a = fma(float4(rp[sx]), kx[j], a);\n"
    "            else if (border == 0u) a = fma(float4(rp[clamp(sx, 0, wm1)]), kx[j], a);\n"
    "        }\n"
    "    }\n"
    "    return a;\n"
    "}\n"
    "\n"
    "// F32/F16/U8 single-pass streaming ring-buffer (32x8 for r<=6, 32x4 for 7<=r<=12)\n"
    "kernel void sep_ring_f32_c4(const device float4 *src [[buffer(0)]],\n"
    "                            device float4 *dst [[buffer(1)]],\n"
    "                            constant SepP &P [[buffer(2)]],\n"
    "                            threadgroup float4 *ring [[threadgroup(0)]],\n"
    "                            uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                            uint2 tid [[thread_position_in_threadgroup]],\n"
    "                            uint2 tgsz [[threads_per_threadgroup]]) {\n"
    "    constexpr uint TW = 32u, RS = 33u;\n"
    "    const uint TY = tgsz.y, r = P.radius, rh = P.ring_h, klen = 2u * r + 1u;\n"
    "    const int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    const int gx = int(tgid.x * TW + tid.x);\n"
    "    const int y0 = int(P.row_start + tgid.y * P.strip_h);\n"
    "    if (y0 >= int(P.row_end)) return;\n"
    "    const int y_end = min(int(P.row_end), y0 + int(P.strip_h));\n"
    "    const bool in_x = (gx < int(P.width));\n"
    "    const uint pre = 2u * r;\n"
    "    if (in_x) {\n"
    "        for (uint t = tid.y; t < pre; t += TY) {\n"
    "            ring[t * RS + tid.x] = hrow_f32_c4(src, y0 - int(r) + int(t), gx, wm1, hm1,\n"
    "                                               P.src_stride, r, P.border, P.sym_x, P.kx);\n"
    "        }\n"
    "    }\n"
    "    uint sb = pre; if (sb >= rh) sb -= rh;\n"
    "    for (int yb = y0; yb < y_end; yb += int(TY)) {\n"
    "        if (in_x) {\n"
    "            ring[w_add(sb, tid.y, rh) * RS + tid.x] =\n"
    "                hrow_f32_c4(src, yb + int(r) + int(tid.y), gx, wm1, hm1,\n"
    "                            P.src_stride, r, P.border, P.sym_x, P.kx);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        int gy = yb + int(tid.y);\n"
    "        if (in_x && gy < y_end) {\n"
    "            uint c = w_add(w_sub(sb, r, rh), tid.y, rh);\n"
    "            float4 a;\n"
    "            if (P.sym_y != 0u) {\n"
    "                a = ring[c * RS + tid.x] * P.ky[r];\n"
    "                for (uint d = 1u; d <= r; d++)\n"
    "                    a = fma(ring[w_sub(c, d, rh) * RS + tid.x] + ring[w_add(c, d, rh) * RS + tid.x], P.ky[r - d], a);\n"
    "            } else {\n"
    "                a = float4(0.0f);\n"
    "                uint s0 = w_sub(c, r, rh);\n"
    "                for (uint j = 0u; j < klen; j++) {\n"
    "                    a = fma(ring[s0 * RS + tid.x], P.ky[j], a);\n"
    "                    s0++; if (s0 == rh) s0 = 0u;\n"
    "                }\n"
    "            }\n"
    "            dst[(ulong)gy * P.dst_stride + (ulong)gx] = a;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        sb = w_add(sb, TY, rh);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void sep_ring_f16_c4(const device half4 *src [[buffer(0)]],\n"
    "                            device half4 *dst [[buffer(1)]],\n"
    "                            constant SepP &P [[buffer(2)]],\n"
    "                            threadgroup float4 *ring [[threadgroup(0)]],\n"
    "                            uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                            uint2 tid [[thread_position_in_threadgroup]],\n"
    "                            uint2 tgsz [[threads_per_threadgroup]]) {\n"
    "    constexpr uint TW = 32u, RS = 33u;\n"
    "    const uint TY = tgsz.y, r = P.radius, rh = P.ring_h, klen = 2u * r + 1u;\n"
    "    const int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    const int gx = int(tgid.x * TW + tid.x);\n"
    "    const int y0 = int(P.row_start + tgid.y * P.strip_h);\n"
    "    if (y0 >= int(P.row_end)) return;\n"
    "    const int y_end = min(int(P.row_end), y0 + int(P.strip_h));\n"
    "    const bool in_x = (gx < int(P.width));\n"
    "    const uint pre = 2u * r;\n"
    "    if (in_x) {\n"
    "        for (uint t = tid.y; t < pre; t += TY) {\n"
    "            ring[t * RS + tid.x] = hrow_f16_c4(src, y0 - int(r) + int(t), gx, wm1, hm1,\n"
    "                                               P.src_stride, r, P.border, P.sym_x, P.kx);\n"
    "        }\n"
    "    }\n"
    "    uint sb = pre; if (sb >= rh) sb -= rh;\n"
    "    for (int yb = y0; yb < y_end; yb += int(TY)) {\n"
    "        if (in_x) {\n"
    "            ring[w_add(sb, tid.y, rh) * RS + tid.x] =\n"
    "                hrow_f16_c4(src, yb + int(r) + int(tid.y), gx, wm1, hm1,\n"
    "                            P.src_stride, r, P.border, P.sym_x, P.kx);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        int gy = yb + int(tid.y);\n"
    "        if (in_x && gy < y_end) {\n"
    "            uint c = w_add(w_sub(sb, r, rh), tid.y, rh);\n"
    "            float4 a;\n"
    "            if (P.sym_y != 0u) {\n"
    "                a = ring[c * RS + tid.x] * P.ky[r];\n"
    "                for (uint d = 1u; d <= r; d++)\n"
    "                    a = fma(ring[w_sub(c, d, rh) * RS + tid.x] + ring[w_add(c, d, rh) * RS + tid.x], P.ky[r - d], a);\n"
    "            } else {\n"
    "                a = float4(0.0f);\n"
    "                uint s0 = w_sub(c, r, rh);\n"
    "                for (uint j = 0u; j < klen; j++) {\n"
    "                    a = fma(ring[s0 * RS + tid.x], P.ky[j], a);\n"
    "                    s0++; if (s0 == rh) s0 = 0u;\n"
    "                }\n"
    "            }\n"
    "            dst[(ulong)gy * P.dst_stride + (ulong)gx] = half4(a);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        sb = w_add(sb, TY, rh);\n"
    "    }\n"
    "}\n"
    "\n"
    "// General 2-pass separable (handles r=13..31, C=1, and unaligned C=4 strides)\n"
    "kernel void sep_2p_h_gen(const device uchar *src [[buffer(0)]],\n"
    "                         device float *tmp [[buffer(1)]],\n"
    "                         constant SepP &P [[buffer(2)]],\n"
    "                         uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.width || gid.y >= P.tmp_h) return;\n"
    "    uint sy = P.tmp_y0 + gid.y;\n"
    "    uint r = P.radius, klen = 2u * r + 1u, ch = P.channels;\n"
    "    int wm1 = int(P.width) - 1, gx = int(gid.x);\n"
    "    ulong srow = (ulong)sy * P.src_stride;\n"
    "    ulong trow = (ulong)gid.y * ((ulong)P.width * ch) + (ulong)gid.x * ch;\n"
    "    for (uint c = 0u; c < ch; c++) {\n"
    "        float acc = 0.0f;\n"
    "        for (uint j = 0u; j < klen; j++) {\n"
    "            int sx = gx - int(r) + int(j);\n"
    "            if (sx >= 0 && sx <= wm1) acc = fma(ld_gen(src, P.dtype, srow + (ulong)sx * ch + c), P.kx[j], acc);\n"
    "            else if (P.border == 0u) acc = fma(ld_gen(src, P.dtype, srow + (ulong)clamp(sx, 0, wm1) * ch + c), P.kx[j], acc);\n"
    "        }\n"
    "        tmp[trow + c] = acc;\n"
    "    }\n"
    "}\n"
    "kernel void sep_2p_v_gen(const device float *tmp [[buffer(0)]],\n"
    "                         device uchar *dst [[buffer(1)]],\n"
    "                         constant SepP &P [[buffer(2)]],\n"
    "                         uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint gy = P.row_start + gid.y;\n"
    "    if (gid.x >= P.width || gy >= P.row_end) return;\n"
    "    uint r = P.radius, klen = 2u * r + 1u, ch = P.channels;\n"
    "    int hm1 = int(P.height) - 1;\n"
    "    ulong tw = (ulong)P.width * ch;\n"
    "    ulong drow = (ulong)gy * P.dst_stride + (ulong)gid.x * ch;\n"
    "    for (uint c = 0u; c < ch; c++) {\n"
    "        float acc = 0.0f;\n"
    "        for (uint j = 0u; j < klen; j++) {\n"
    "            int sy = int(gy) - int(r) + int(j);\n"
    "            if (sy >= 0 && sy <= hm1) {\n"
    "                acc = fma(tmp[(ulong)(uint(sy) - P.tmp_y0) * tw + (ulong)gid.x * ch + c], P.ky[j], acc);\n"
    "            } else if (P.border == 0u) {\n"
    "                int csy = clamp(sy, 0, hm1);\n"
    "                acc = fma(tmp[(ulong)(uint(csy) - P.tmp_y0) * tw + (ulong)gid.x * ch + c], P.ky[j], acc);\n"
    "            }\n"
    "        }\n"
    "        st_gen(dst, P.dtype, drow + c, acc);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Fast aligned C=4 2-pass for r=13..31\n"
    "kernel void sep_2p_h_c4(const device uchar *src [[buffer(0)]],\n"
    "                        device float4 *tmp [[buffer(1)]],\n"
    "                        constant SepP &P [[buffer(2)]],\n"
    "                        uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.width || gid.y >= P.tmp_h) return;\n"
    "    int sy = int(P.tmp_y0 + gid.y);\n"
    "    int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    float4 a;\n"
    "    if (P.dtype == 0u) a = hrow_u8_c4((const device uchar4 *)src, sy, int(gid.x), wm1, hm1, P.src_stride, P.radius, P.border, P.sym_x, P.kx);\n"
    "    else if (P.dtype == 2u) a = hrow_f16_c4((const device half4 *)src, sy, int(gid.x), wm1, hm1, P.src_stride, P.radius, P.border, P.sym_x, P.kx);\n"
    "    else a = hrow_f32_c4((const device float4 *)src, sy, int(gid.x), wm1, hm1, P.src_stride, P.radius, P.border, P.sym_x, P.kx);\n"
    "    tmp[(ulong)gid.y * P.width + gid.x] = a;\n"
    "}\n"
    "kernel void sep_2p_v_c4(const device float4 *tmp [[buffer(0)]],\n"
    "                        device uchar *dst [[buffer(1)]],\n"
    "                        constant SepP &P [[buffer(2)]],\n"
    "                        uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint gy = P.row_start + gid.y;\n"
    "    if (gid.x >= P.width || gy >= P.row_end) return;\n"
    "    uint r = P.radius, klen = 2u * r + 1u;\n"
    "    int hm1 = int(P.height) - 1;\n"
    "    float4 acc = float4(0.0f);\n"
    "    for (uint j = 0u; j < klen; j++) {\n"
    "        int sy = int(gy) - int(r) + int(j);\n"
    "        if (sy >= 0 && sy <= hm1) acc = fma(tmp[(ulong)(uint(sy) - P.tmp_y0) * P.width + gid.x], P.ky[j], acc);\n"
    "        else if (P.border == 0u) acc = fma(tmp[(ulong)(uint(clamp(sy, 0, hm1)) - P.tmp_y0) * P.width + gid.x], P.ky[j], acc);\n"
    "    }\n"
    "    ulong didx = (ulong)gy * P.dst_stride + gid.x;\n"
    "    if (P.dtype == 0u) ((device uchar4 *)dst)[didx] = quant_u8_4(acc);\n"
    "    else if (P.dtype == 2u) ((device half4 *)dst)[didx] = half4(acc);\n"
    "    else ((device float4 *)dst)[didx] = acc;\n"
    "}\n"
    "\n"
    "// ---- 2. Edge-preserving 2D Bilateral Filter ----\n"
    "kernel void bilat_u8_c4(const device uchar4 *src [[buffer(0)]],\n"
    "                        device uchar4 *dst [[buffer(1)]],\n"
    "                        constant BilatP &P [[buffer(2)]],\n"
    "                        threadgroup half4 *tile [[threadgroup(0)]],\n"
    "                        uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                        uint2 tid [[thread_position_in_threadgroup]]) {\n"
    "    constexpr uint TW = 16u, TH = 16u;\n"
    "    const uint r = P.radius, bw = TW + 2u * r, bh = TH + 2u * r;\n"
    "    const int ox = int(tgid.x * TW) - int(r);\n"
    "    const int oy = int(P.row_start + tgid.y * TH) - int(r);\n"
    "    const int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    for (uint ty = tid.y; ty < bh; ty += TH) {\n"
    "        int sy = oy + int(ty);\n"
    "        bool yz = ((sy < 0 || sy > hm1) && P.border == 1u);\n"
    "        const device uchar4 *rp = src + (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "        for (uint tx = tid.x; tx < bw; tx += TW) {\n"
    "            int sx = ox + int(tx);\n"
    "            bool xz = yz || ((sx < 0 || sx > wm1) && P.border == 1u);\n"
    "            tile[ty * bw + tx] = xz ? half4(0.0h) : half4(rp[clamp(sx, 0, wm1)]);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint gx = tgid.x * TW + tid.x, gy = P.row_start + tgid.y * TH + tid.y;\n"
    "    if (gx >= P.width || gy >= P.row_end) return;\n"
    "    half4 c0 = tile[(tid.y + r) * bw + (tid.x + r)];\n"
    "    half3 ch = c0.xyz;\n"
    "    float3 sum = float3(0.0f);\n"
    "    float wsum = 0.0f;\n"
    "    const int ir = int(r);\n"
    "    const float nss = P.neg_inv2ss_l2e, nsr = P.neg_inv2sr_l2e;\n"
    "    for (int dy = -ir; dy <= ir; dy++) {\n"
    "        float sy2 = float(dy * dy) * nss;\n"
    "        uint roff = uint(int(tid.y) + ir + dy) * bw + tid.x;\n"
    "        for (int dx = -ir; dx <= ir; dx++) {\n"
    "            half3 qh = tile[roff + uint(dx + ir)].xyz;\n"
    "            float3 d = float3(qh - ch);\n"
    "            float dr2 = fma(d.x, d.x, fma(d.y, d.y, d.z * d.z));\n"
    "            float w = exp2(fma(dr2, nsr, fma(float(dx * dx), nss, sy2)));\n"
    "            sum = fma(float3(qh), w, sum);\n"
    "            wsum += w;\n"
    "        }\n"
    "    }\n"
    "    float3 outf = clamp(floor(sum / wsum + 0.5f), 0.0f, 255.0f);\n"
    "    dst[(ulong)gy * P.dst_stride + gx] = uchar4(uchar(outf.x), uchar(outf.y), uchar(outf.z), uchar(c0.w));\n"
    "}\n"
    "\n"
    "kernel void bilat_f32_c4(const device float4 *src [[buffer(0)]],\n"
    "                         device float4 *dst [[buffer(1)]],\n"
    "                         constant BilatP &P [[buffer(2)]],\n"
    "                         threadgroup float4 *tile [[threadgroup(0)]],\n"
    "                         uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                         uint2 tid [[thread_position_in_threadgroup]],\n"
    "                         uint2 tgsz [[threads_per_threadgroup]]) {\n"
    "    const uint TW = tgsz.x, TH = tgsz.y;\n"
    "    const uint r = P.radius, bw = TW + 2u * r, bh = TH + 2u * r;\n"
    "    const int ox = int(tgid.x * TW) - int(r);\n"
    "    const int oy = int(P.row_start + tgid.y * TH) - int(r);\n"
    "    const int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    for (uint ty = tid.y; ty < bh; ty += TH) {\n"
    "        int sy = oy + int(ty);\n"
    "        bool yz = ((sy < 0 || sy > hm1) && P.border == 1u);\n"
    "        const device float4 *rp = src + (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "        for (uint tx = tid.x; tx < bw; tx += TW) {\n"
    "            int sx = ox + int(tx);\n"
    "            bool xz = yz || ((sx < 0 || sx > wm1) && P.border == 1u);\n"
    "            tile[ty * bw + tx] = xz ? float4(0.0f) : rp[clamp(sx, 0, wm1)];\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint gx = tgid.x * TW + tid.x, gy = P.row_start + tgid.y * TH + tid.y;\n"
    "    if (gx >= P.width || gy >= P.row_end) return;\n"
    "    float4 c0 = tile[(tid.y + r) * bw + (tid.x + r)];\n"
    "    float3 cf = c0.xyz;\n"
    "    float3 sum = float3(0.0f);\n"
    "    float wsum = 0.0f;\n"
    "    const int ir = int(r);\n"
    "    const float nss = P.neg_inv2ss, nsr = P.neg_inv2sr;\n"
    "    for (int dy = -ir; dy <= ir; dy++) {\n"
    "        float sy2 = float(dy * dy) * nss;\n"
    "        uint roff = uint(int(tid.y) + ir + dy) * bw + tid.x;\n"
    "        for (int dx = -ir; dx <= ir; dx++) {\n"
    "            float3 qf = tile[roff + uint(dx + ir)].xyz;\n"
    "            float3 d = qf - cf;\n"
    "            float dr2 = fma(d.x, d.x, fma(d.y, d.y, d.z * d.z));\n"
    "            float w = fast_exp_neg(fma(dr2, nsr, fma(float(dx * dx), nss, sy2)));\n"
    "            sum = fma(qf, w, sum);\n"
    "            wsum += w;\n"
    "        }\n"
    "    }\n"
    "    dst[(ulong)gy * P.dst_stride + gx] = float4(sum / wsum, c0.w);\n"
    "}\n"
    "\n"
    "kernel void bilat_gen(const device uchar *src [[buffer(0)]],\n"
    "                      device uchar *dst [[buffer(1)]],\n"
    "                      constant BilatP &P [[buffer(2)]],\n"
    "                      uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint gy = P.row_start + gid.y;\n"
    "    if (gid.x >= P.width || gy >= P.row_end) return;\n"
    "    int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1, ir = int(P.radius);\n"
    "    uint ch = P.channels;\n"
    "    ulong cidx = (ulong)gy * P.src_stride + (ulong)gid.x * ch;\n"
    "    ulong didx = (ulong)gy * P.dst_stride + (ulong)gid.x * ch;\n"
    "    float nss = P.neg_inv2ss, nsr = P.neg_inv2sr;\n"
    "    if (ch == 1u) {\n"
    "        float c0 = ld_gen(src, P.dtype, cidx);\n"
    "        float sum = 0.0f, wsum = 0.0f;\n"
    "        for (int dy = -ir; dy <= ir; dy++) {\n"
    "            int sy = int(gy) + dy;\n"
    "            bool yz = ((sy < 0 || sy > hm1) && P.border == 1u);\n"
    "            ulong srow = (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "            float sy2 = float(dy * dy) * nss;\n"
    "            for (int dx = -ir; dx <= ir; dx++) {\n"
    "                int sx = int(gid.x) + dx;\n"
    "                bool xz = yz || ((sx < 0 || sx > wm1) && P.border == 1u);\n"
    "                float q = xz ? 0.0f : ld_gen(src, P.dtype, srow + (ulong)clamp(sx, 0, wm1));\n"
    "                float d = q - c0;\n"
    "                float w = fast_exp_neg(fma(d * d, nsr, fma(float(dx * dx), nss, sy2)));\n"
    "                sum = fma(q, w, sum); wsum += w;\n"
    "            }\n"
    "        }\n"
    "        st_gen(dst, P.dtype, didx, wsum > 0.0f ? (sum / wsum) : 0.0f);\n"
    "    } else {\n"
    "        float3 cf = float3(ld_gen(src, P.dtype, cidx), ld_gen(src, P.dtype, cidx + 1u), ld_gen(src, P.dtype, cidx + 2u));\n"
    "        float ca = ld_gen(src, P.dtype, cidx + 3u);\n"
    "        float3 sum = float3(0.0f); float wsum = 0.0f;\n"
    "        for (int dy = -ir; dy <= ir; dy++) {\n"
    "            int sy = int(gy) + dy;\n"
    "            bool yz = ((sy < 0 || sy > hm1) && P.border == 1u);\n"
    "            ulong srow = (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "            float sy2 = float(dy * dy) * nss;\n"
    "            for (int dx = -ir; dx <= ir; dx++) {\n"
    "                int sx = int(gid.x) + dx;\n"
    "                bool xz = yz || ((sx < 0 || sx > wm1) && P.border == 1u);\n"
    "                ulong qoff = srow + (ulong)clamp(sx, 0, wm1) * 4u;\n"
    "                float3 qf = xz ? float3(0.0f) : float3(ld_gen(src, P.dtype, qoff), ld_gen(src, P.dtype, qoff + 1u), ld_gen(src, P.dtype, qoff + 2u));\n"
    "                float3 d = qf - cf;\n"
    "                float dr2 = fma(d.x, d.x, fma(d.y, d.y, d.z * d.z));\n"
    "                float w = fast_exp_neg(fma(dr2, nsr, fma(float(dx * dx), nss, sy2)));\n"
    "                sum = fma(qf, w, sum); wsum += w;\n"
    "            }\n"
    "        }\n"
    "        float3 o = wsum > 0.0f ? (sum / wsum) : float3(0.0f);\n"
    "        st_gen(dst, P.dtype, didx + 0u, o.x);\n"
    "        st_gen(dst, P.dtype, didx + 1u, o.y);\n"
    "        st_gen(dst, P.dtype, didx + 2u, o.z);\n"
    "        st_gen(dst, P.dtype, didx + 3u, ca);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---- 3. High-Quality Image Resize (Bilinear, Bicubic, AA Lanczos-3) ----\n"
    "static inline float res_w_eval(float u, uint interp) {\n"
    "    float au = fabs(u);\n"
    "    if (interp == 1u) {\n"
    "        if (au < 1.0f) return fma(fma(1.5f, au, -2.5f), au * au, 1.0f);\n"
    "        if (au < 2.0f) return fma(fma(fma(-0.5f, au, 2.5f), au, -4.0f), au, 2.0f);\n"
    "        return 0.0f;\n"
    "    }\n"
    "    if (au < 1e-6f) return 1.0f;\n"
    "    if (au >= 3.0f) return 0.0f;\n"
    "    float px = 3.14159265358979323846f * au;\n"
    "    float px3 = px * (1.0f / 3.0f);\n"
    "    return (sin(px) * sin(px3)) / (px * px3);\n"
    "}\n"
    "\n"
    "kernel void res_build_lut16(device ResLut16 *lut [[buffer(0)]],\n"
    "                            constant ResLutP &P [[buffer(1)]],\n"
    "                            uint i [[thread_position_in_grid]]) {\n"
    "    if (i >= P.dst_d) return;\n"
    "    float ratio = float(P.src_d) / float(P.dst_d);\n"
    "    float s = (float(i) + 0.5f) * ratio - 0.5f;\n"
    "    if (P.interp == 0u) {\n"
    "        int t0 = int(floor(s));\n"
    "        float frac = s - float(t0);\n"
    "        lut[i].start = t0;\n"
    "        lut[i].count = 2u;\n"
    "        lut[i].w[0] = 1.0f - frac;\n"
    "        lut[i].w[1] = frac;\n"
    "        return;\n"
    "    }\n"
    "    float fscale = (P.src_d > P.dst_d) ? ratio : 1.0f;\n"
    "    float base_a = (P.interp == 1u) ? 2.0f : 3.0f;\n"
    "    float sup = base_a * fscale;\n"
    "    int t0 = int(ceil(s - sup)), t1 = int(floor(s + sup));\n"
    "    if (t1 < t0) { t0 = int(floor(s + 0.5f)); t1 = t0; }\n"
    "    uint cnt = min(16u, uint(t1 - t0 + 1));\n"
    "    float ws = 0.0f;\n"
    "    float tmp[16];\n"
    "    for (uint k = 0u; k < cnt; k++) {\n"
    "        float w = res_w_eval((s - float(t0 + int(k))) / fscale, P.interp);\n"
    "        tmp[k] = w; ws += w;\n"
    "    }\n"
    "    lut[i].start = t0; lut[i].count = cnt;\n"
    "    if (fabs(ws) > 1e-12f) {\n"
    "        float inv = 1.0f / ws;\n"
    "        for (uint k = 0u; k < cnt; k++) lut[i].w[k] = tmp[k] * inv;\n"
    "    } else {\n"
    "        for (uint k = 0u; k < cnt; k++) lut[i].w[k] = (k == cnt / 2u) ? 1.0f : 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline float4 ld_c4(const device uchar *src, uint dtype, ulong idx) {\n"
    "    if (dtype == 0u) return float4(((const device uchar4 *)src)[idx]);\n"
    "    if (dtype == 2u) return float4(((const device half4 *)src)[idx]);\n"
    "    return ((const device float4 *)src)[idx];\n"
    "}\n"
    "static inline void st_c4(device uchar *dst, uint dtype, ulong idx, float4 v) {\n"
    "    if (dtype == 0u) ((device uchar4 *)dst)[idx] = quant_u8_4(v);\n"
    "    else if (dtype == 2u) ((device half4 *)dst)[idx] = half4(v);\n"
    "    else ((device float4 *)dst)[idx] = v;\n"
    "}\n"
    "\n"
    "kernel void res_up_1p_c4(const device uchar *src [[buffer(0)]],\n"
    "                         device uchar *dst [[buffer(1)]],\n"
    "                         const device ResLut16 *lx [[buffer(2)]],\n"
    "                         const device ResLut16 *ly [[buffer(3)]],\n"
    "                         constant ResP &P [[buffer(4)]],\n"
    "                         uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                         uint2 tid [[thread_position_in_threadgroup]]) {\n"
    "    constexpr uint TW = 32u, TH = 16u, TY = 8u, RS = 33u;\n"
    "    threadgroup float4 sh[24u * RS];\n"
    "    uint gx = tgid.x * TW + tid.x;\n"
    "    uint y0 = P.row_start + tgid.y * TH;\n"
    "    if (y0 >= P.row_end) return;\n"
    "    uint y_last = min(P.row_end - 1u, y0 + TH - 1u);\n"
    "    int sy_min = ly[y0].start;\n"
    "    int sy_max = ly[y_last].start + int(ly[y_last].count) - 1;\n"
    "    uint nsy = uint(sy_max - sy_min + 1);\n"
    "    int wm1 = int(P.src_w) - 1, hm1 = int(P.src_h) - 1;\n"
    "    if (gx < P.dst_w) {\n"
    "        ResLut16 ex = lx[gx];\n"
    "        bool inx = (ex.start >= 0 && ex.start + int(ex.count) - 1 <= wm1);\n"
    "        for (uint k = tid.y; k < nsy; k += TY) {\n"
    "            ulong srow = (ulong)clamp(sy_min + int(k), 0, hm1) * P.src_stride;\n"
    "            float4 h = float4(0.0f);\n"
    "            if (inx) {\n"
    "                for (uint t = 0u; t < ex.count; t++)\n"
    "                    h = fma(ld_c4(src, P.dtype, srow + uint(ex.start + int(t))), ex.w[t], h);\n"
    "            } else {\n"
    "                for (uint t = 0u; t < ex.count; t++)\n"
    "                    h = fma(ld_c4(src, P.dtype, srow + uint(clamp(ex.start + int(t), 0, wm1))), ex.w[t], h);\n"
    "            }\n"
    "            sh[k * RS + tid.x] = h;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (gx < P.dst_w) {\n"
    "        for (uint row = tid.y; row < TH; row += TY) {\n"
    "            uint gy = y0 + row;\n"
    "            if (gy < P.row_end) {\n"
    "                ResLut16 ey = ly[gy];\n"
    "                uint k0 = uint(ey.start - sy_min);\n"
    "                float4 acc = sh[k0 * RS + tid.x] * ey.w[0];\n"
    "                for (uint t = 1u; t < ey.count; t++)\n"
    "                    acc = fma(sh[(k0 + t) * RS + tid.x], ey.w[t], acc);\n"
    "                st_c4(dst, P.dtype, (ulong)gy * P.dst_stride + gx, acc);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void res_2p_h_c4(const device uchar *src [[buffer(0)]],\n"
    "                        device float4 *tmp [[buffer(1)]],\n"
    "                        const device ResLut16 *lx [[buffer(2)]],\n"
    "                        constant ResP &P [[buffer(3)]],\n"
    "                        uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.dst_w || gid.y >= P.tmp_h) return;\n"
    "    ResLut16 ex = lx[gid.x];\n"
    "    int wm1 = int(P.src_w) - 1;\n"
    "    ulong srow = (ulong)(P.tmp_y0 + gid.y) * P.src_stride;\n"
    "    float4 acc = float4(0.0f);\n"
    "    if (ex.start >= 0 && ex.start + int(ex.count) - 1 <= wm1) {\n"
    "        for (uint t = 0u; t < ex.count; t++)\n"
    "            acc = fma(ld_c4(src, P.dtype, srow + uint(ex.start + int(t))), ex.w[t], acc);\n"
    "    } else {\n"
    "        for (uint t = 0u; t < ex.count; t++)\n"
    "            acc = fma(ld_c4(src, P.dtype, srow + uint(clamp(ex.start + int(t), 0, wm1))), ex.w[t], acc);\n"
    "    }\n"
    "    tmp[(ulong)gid.y * P.dst_w + gid.x] = acc;\n"
    "}\n"
    "kernel void res_2p_v_c4(const device float4 *tmp [[buffer(0)]],\n"
    "                        device uchar *dst [[buffer(1)]],\n"
    "                        const device ResLut16 *ly [[buffer(2)]],\n"
    "                        constant ResP &P [[buffer(3)]],\n"
    "                        uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint gy = P.row_start + gid.y;\n"
    "    if (gid.x >= P.dst_w || gy >= P.row_end) return;\n"
    "    ResLut16 ey = ly[gy];\n"
    "    int hm1 = int(P.src_h) - 1;\n"
    "    float4 acc = float4(0.0f);\n"
    "    for (uint t = 0u; t < ey.count; t++) {\n"
    "        uint sy = uint(clamp(ey.start + int(t), 0, hm1));\n"
    "        acc = fma(tmp[(ulong)(sy - P.tmp_y0) * P.dst_w + gid.x], ey.w[t], acc);\n"
    "    }\n"
    "    st_c4(dst, P.dtype, (ulong)gy * P.dst_stride + gid.x, acc);\n"
    "}\n"
    "\n"
    "// General arbitrary-ratio / C=1 / unaligned 2-pass resize\n"
    "kernel void res_2p_h_gen(const device uchar *src [[buffer(0)]],\n"
    "                         device float *tmp [[buffer(1)]],\n"
    "                         constant ResP &P [[buffer(2)]],\n"
    "                         uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.dst_w || gid.y >= P.tmp_h) return;\n"
    "    float ratio = float(P.src_w) / float(P.dst_w);\n"
    "    float s = (float(gid.x) + 0.5f) * ratio - 0.5f;\n"
    "    int wm1 = int(P.src_w) - 1;\n"
    "    uint ch = P.channels;\n"
    "    ulong srow = (ulong)(P.tmp_y0 + gid.y) * P.src_stride;\n"
    "    ulong toff = (ulong)gid.y * ((ulong)P.dst_w * ch) + (ulong)gid.x * ch;\n"
    "    if (P.interp == 0u) {\n"
    "        int t0 = int(floor(s));\n"
    "        float frac = s - float(t0);\n"
    "        int i0 = clamp(t0, 0, wm1), i1 = clamp(t0 + 1, 0, wm1);\n"
    "        for (uint c = 0u; c < ch; c++)\n"
    "            tmp[toff + c] = fma(ld_gen(src, P.dtype, srow + (ulong)i1 * ch + c), frac,\n"
    "                                ld_gen(src, P.dtype, srow + (ulong)i0 * ch + c) * (1.0f - frac));\n"
    "        return;\n"
    "    }\n"
    "    float fscale = (P.src_w > P.dst_w) ? ratio : 1.0f;\n"
    "    float sup = ((P.interp == 1u) ? 2.0f : 3.0f) * fscale;\n"
    "    int t0 = int(ceil(s - sup)), t1 = int(floor(s + sup));\n"
    "    if (t1 < t0) { t0 = int(floor(s + 0.5f)); t1 = t0; }\n"
    "    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; float ws = 0.0f;\n"
    "    for (int t = t0; t <= t1; t++) {\n"
    "        float w = res_w_eval((s - float(t)) / fscale, P.interp);\n"
    "        ws += w;\n"
    "        ulong xoff = srow + (ulong)clamp(t, 0, wm1) * ch;\n"
    "        for (uint c = 0u; c < ch; c++) acc[c] = fma(ld_gen(src, P.dtype, xoff + c), w, acc[c]);\n"
    "    }\n"
    "    float inv = fabs(ws) > 1e-12f ? (1.0f / ws) : 0.0f;\n"
    "    for (uint c = 0u; c < ch; c++) tmp[toff + c] = acc[c] * inv;\n"
    "}\n"
    "kernel void res_2p_v_gen(const device float *tmp [[buffer(0)]],\n"
    "                         device uchar *dst [[buffer(1)]],\n"
    "                         constant ResP &P [[buffer(2)]],\n"
    "                         uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint gy = P.row_start + gid.y;\n"
    "    if (gid.x >= P.dst_w || gy >= P.row_end) return;\n"
    "    float ratio = float(P.src_h) / float(P.dst_h);\n"
    "    float s = (float(gy) + 0.5f) * ratio - 0.5f;\n"
    "    int hm1 = int(P.src_h) - 1;\n"
    "    uint ch = P.channels;\n"
    "    ulong tw = (ulong)P.dst_w * ch;\n"
    "    ulong doff = (ulong)gy * P.dst_stride + (ulong)gid.x * ch;\n"
    "    if (P.interp == 0u) {\n"
    "        int t0 = int(floor(s));\n"
    "        float frac = s - float(t0);\n"
    "        uint i0 = uint(clamp(t0, 0, hm1)) - P.tmp_y0;\n"
    "        uint i1 = uint(clamp(t0 + 1, 0, hm1)) - P.tmp_y0;\n"
    "        for (uint c = 0u; c < ch; c++) {\n"
    "            float v = fma(tmp[(ulong)i1 * tw + (ulong)gid.x * ch + c], frac,\n"
    "                          tmp[(ulong)i0 * tw + (ulong)gid.x * ch + c] * (1.0f - frac));\n"
    "            st_gen(dst, P.dtype, doff + c, v);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    float fscale = (P.src_h > P.dst_h) ? ratio : 1.0f;\n"
    "    float sup = ((P.interp == 1u) ? 2.0f : 3.0f) * fscale;\n"
    "    int t0 = int(ceil(s - sup)), t1 = int(floor(s + sup));\n"
    "    if (t1 < t0) { t0 = int(floor(s + 0.5f)); t1 = t0; }\n"
    "    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; float ws = 0.0f;\n"
    "    for (int t = t0; t <= t1; t++) {\n"
    "        float w = res_w_eval((s - float(t)) / fscale, P.interp);\n"
    "        ws += w;\n"
    "        ulong yoff = (ulong)(uint(clamp(t, 0, hm1)) - P.tmp_y0) * tw + (ulong)gid.x * ch;\n"
    "        for (uint c = 0u; c < ch; c++) acc[c] = fma(tmp[yoff + c], w, acc[c]);\n"
    "    }\n"
    "    float inv = fabs(ws) > 1e-12f ? (1.0f / ws) : 0.0f;\n"
    "    for (uint c = 0u; c < ch; c++) st_gen(dst, P.dtype, doff + c, acc[c] * inv);\n"
    "}\n"
    "\n"
    "// ---- 4. Fused 3x3 Sobel Gradient Magnitude ----\n"
    "kernel void sobel_c4(const device uchar *src [[buffer(0)]],\n"
    "                     device uchar *dst [[buffer(1)]],\n"
    "                     constant SobelP &P [[buffer(2)]],\n"
    "                     uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                     uint2 tid [[thread_position_in_threadgroup]]) {\n"
    "    constexpr uint TW = 16u, TH = 16u, BW = 18u, BH = 18u;\n"
    "    threadgroup float4 tile[BH * BW];\n"
    "    int ox = int(tgid.x * TW) - 1, oy = int(P.row_start + tgid.y * TH) - 1;\n"
    "    int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    for (uint ty = tid.y; ty < BH; ty += TH) {\n"
    "        int sy = oy + int(ty);\n"
    "        bool yz = ((sy < 0 || sy > hm1) && P.border == 1u);\n"
    "        ulong srow = (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "        for (uint tx = tid.x; tx < BW; tx += TW) {\n"
    "            int sx = ox + int(tx);\n"
    "            bool xz = yz || ((sx < 0 || sx > wm1) && P.border == 1u);\n"
    "            tile[ty * BW + tx] = xz ? float4(0.0f) : ld_c4(src, P.dtype, srow + uint(clamp(sx, 0, wm1)));\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint gx = tgid.x * TW + tid.x, gy = P.row_start + tgid.y * TH + tid.y;\n"
    "    if (gx >= P.width || gy >= P.row_end) return;\n"
    "    uint r0 = tid.y * BW + tid.x, r1 = r0 + BW, r2 = r1 + BW;\n"
    "    float4 p00 = tile[r0], p01 = tile[r0 + 1u], p02 = tile[r0 + 2u];\n"
    "    float4 p10 = tile[r1], p12 = tile[r1 + 2u];\n"
    "    float4 p20 = tile[r2], p21 = tile[r2 + 1u], p22 = tile[r2 + 2u];\n"
    "    float4 gx4 = fma(2.0f, p12 - p10, (p02 - p00) + (p22 - p20));\n"
    "    float4 gy4 = fma(2.0f, p21 - p01, (p20 - p00) + (p22 - p02));\n"
    "    float4 mag = sqrt(fma(gx4, gx4, gy4 * gy4));\n"
    "    st_c4(dst, P.dtype, (ulong)gy * P.dst_stride + gx, mag);\n"
    "}\n"
    "kernel void sobel_gen(const device uchar *src [[buffer(0)]],\n"
    "                      device uchar *dst [[buffer(1)]],\n"
    "                      constant SobelP &P [[buffer(2)]],\n"
    "                      uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint gy = P.row_start + gid.y;\n"
    "    if (gid.x >= P.width || gy >= P.row_end) return;\n"
    "    int wm1 = int(P.width) - 1, hm1 = int(P.height) - 1;\n"
    "    uint ch = P.channels;\n"
    "    ulong doff = (ulong)gy * P.dst_stride + (ulong)gid.x * ch;\n"
    "    for (uint c = 0u; c < ch; c++) {\n"
    "        float p[3][3];\n"
    "        for (int dy = -1; dy <= 1; dy++) {\n"
    "            int sy = int(gy) + dy;\n"
    "            bool yz = ((sy < 0 || sy > hm1) && P.border == 1u);\n"
    "            ulong sr = (ulong)clamp(sy, 0, hm1) * P.src_stride;\n"
    "            for (int dx = -1; dx <= 1; dx++) {\n"
    "                int sx = int(gid.x) + dx;\n"
    "                bool xz = yz || ((sx < 0 || sx > wm1) && P.border == 1u);\n"
    "                p[dy + 1][dx + 1] = xz ? 0.0f : ld_gen(src, P.dtype, sr + (ulong)clamp(sx, 0, wm1) * ch + c);\n"
    "            }\n"
    "        }\n"
    "        float gx = fma(2.0f, p[1][2] - p[1][0], (p[0][2] - p[0][0]) + (p[2][2] - p[2][0]));\n"
    "        float gyv = fma(2.0f, p[2][1] - p[0][1], (p[2][0] - p[0][0]) + (p[2][2] - p[0][2]));\n"
    "        st_gen(dst, P.dtype, doff + c, sqrt(fma(gx, gx, gyv * gyv)));\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---- 5. 256-Bin Per-Channel Histogram & Exact Equalization (U8) ----\n"
    "// 1 private 4 KB bank per SIMDgroup (4 SIMDgroups = 128 threads, 16 KB TG):\n"
    "// preserves G16 intra-SIMDgroup hardware atomic coalescing with zero cross-SIMD contention!\n"
    "kernel void hist_ch2_part_c4(const device uint4 *src [[buffer(0)]],\n"
    "                             device uint *parts [[buffer(1)]],\n"
    "                             constant HistP &P [[buffer(2)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint lid [[thread_index_in_threadgroup]],\n"
    "                             uint tgsz [[threads_per_threadgroup]]) {\n"
    "    threadgroup atomic_uint sh[4096];\n"
    "    for (uint i = lid; i < 4096u; i += tgsz) atomic_store_explicit(&sh[i], 0u, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint chunk = (P.npix4 + P.ntg - 1u) / P.ntg;\n"
    "    uint lo = tgid * chunk, hi = min(lo + chunk, P.npix4);\n"
    "    uint bank = ((lid >> 5) & 3u) * 1024u;\n"
    "    ulong base4 = ((ulong)P.row_start * P.src_stride) >> 4;\n"
    "    for (uint i = lo + lid; i < hi; i += tgsz) {\n"
    "        uint4 v = src[base4 + i];\n"
    "        uint p0 = v.x, p1 = v.y, p2 = v.z, p3 = v.w;\n"
    "        atomic_fetch_add_explicit(&sh[bank + (p0 & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 256u + ((p0 >> 8) & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 512u + ((p0 >> 16) & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 768u + (p0 >> 24)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + (p1 & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 256u + ((p1 >> 8) & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 512u + ((p1 >> 16) & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 768u + (p1 >> 24)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + (p2 & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 256u + ((p2 >> 8) & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 512u + ((p2 >> 16) & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 768u + (p2 >> 24)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + (p3 & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 256u + ((p3 >> 8) & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 512u + ((p3 >> 16) & 255u)], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&sh[bank + 768u + (p3 >> 24)], 1u, memory_order_relaxed);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    device uint *dst = parts + tgid * 1024u;\n"
    "    for (uint i = lid; i < 1024u; i += tgsz)\n"
    "        dst[i] = atomic_load_explicit(&sh[i], memory_order_relaxed) + atomic_load_explicit(&sh[1024u + i], memory_order_relaxed) +\n"
    "                 atomic_load_explicit(&sh[2048u + i], memory_order_relaxed) + atomic_load_explicit(&sh[3072u + i], memory_order_relaxed);\n"
    "}\n"
    "kernel void hist_row_part_gen(const device uchar *src [[buffer(0)]],\n"
    "                              device uint *parts [[buffer(1)]],\n"
    "                              constant HistP &P [[buffer(2)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint lid [[thread_index_in_threadgroup]],\n"
    "                              uint tgsz [[threads_per_threadgroup]]) {\n"
    "    uint bins = P.channels * 256u;\n"
    "    threadgroup atomic_uint sh[2048];\n"
    "    for (uint i = lid; i < 2u * bins; i += tgsz) atomic_store_explicit(&sh[i], 0u, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint nrows = P.row_end - P.row_start;\n"
    "    uint rchunk = (nrows + P.ntg - 1u) / P.ntg;\n"
    "    uint y0 = P.row_start + tgid * rchunk;\n"
    "    uint y1 = min(P.row_end, y0 + rchunk);\n"
    "    uint bank = ((lid >> 5) & 1u) * bins;\n"
    "    for (uint y = y0; y < y1; y++) {\n"
    "        const device uchar *rp = src + (ulong)y * P.src_stride;\n"
    "        if (P.channels == 4u) {\n"
    "            for (uint x = lid; x < P.width; x += tgsz) {\n"
    "                ulong o = (ulong)x * 4u;\n"
    "                atomic_fetch_add_explicit(&sh[bank + rp[o]], 1u, memory_order_relaxed);\n"
    "                atomic_fetch_add_explicit(&sh[bank + 256u + rp[o + 1u]], 1u, memory_order_relaxed);\n"
    "                atomic_fetch_add_explicit(&sh[bank + 512u + rp[o + 2u]], 1u, memory_order_relaxed);\n"
    "                atomic_fetch_add_explicit(&sh[bank + 768u + rp[o + 3u]], 1u, memory_order_relaxed);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint x = lid; x < P.width; x += tgsz)\n"
    "                atomic_fetch_add_explicit(&sh[bank + rp[x]], 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    device uint *dst = parts + tgid * bins;\n"
    "    for (uint i = lid; i < bins; i += tgsz)\n"
    "        dst[i] = atomic_load_explicit(&sh[i], memory_order_relaxed) + atomic_load_explicit(&sh[bins + i], memory_order_relaxed);\n"
    "}\n"
    "kernel void hist_reduce(const device uint *parts [[buffer(0)]],\n"
    "                        device uint *out [[buffer(1)]],\n"
    "                        constant HistP &P [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    uint bins = P.channels * 256u;\n"
    "    if (gid >= bins) return;\n"
    "    uint sum = 0u;\n"
    "    for (uint t = 0u; t < P.ntg; t++) sum += parts[t * bins + gid];\n"
    "    out[gid] = sum;\n"
    "}\n"
    "kernel void eq_build_lut(const device uint *hist [[buffer(0)]],\n"
    "                         device uchar *lut [[buffer(1)]],\n"
    "                         constant HistP &P [[buffer(2)]],\n"
    "                         uint c [[thread_position_in_grid]]) {\n"
    "    if (c >= P.channels) return;\n"
    "    device uchar *dst = lut + c * 256u;\n"
    "    if (P.channels == 4u && c == 3u) {\n"
    "        for (uint v = 0u; v < 256u; v++) dst[v] = uchar(v);\n"
    "        return;\n"
    "    }\n"
    "    const device uint *h = hist + c * 256u;\n"
    "    ulong total = (ulong)P.width * (ulong)P.height;\n"
    "    ulong cdf_min = 0ul, acc = 0ul;\n"
    "    bool found = false;\n"
    "    ulong cdf[256];\n"
    "    for (uint v = 0u; v < 256u; v++) {\n"
    "        acc += ulong(h[v]);\n"
    "        cdf[v] = acc;\n"
    "        if (!found && acc > 0ul) { cdf_min = acc; found = true; }\n"
    "    }\n"
    "    if (!found || total <= cdf_min) {\n"
    "        for (uint v = 0u; v < 256u; v++) dst[v] = uchar(v);\n"
    "        return;\n"
    "    }\n"
    "    ulong denom = total - cdf_min;\n"
    "    for (uint v = 0u; v < 256u; v++) {\n"
    "        if (cdf[v] <= cdf_min) dst[v] = 0u;\n"
    "        else {\n"
    "            ulong num = (cdf[v] - cdf_min) * 255ul;\n"
    "            ulong q = num / denom;\n"
    "            ulong rem = num - q * denom;\n"
    "            if (rem * 2ul >= denom) q++;\n"
    "            dst[v] = uchar(min(q, 255ul));\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void eq_apply(const device uchar *src [[buffer(0)]],\n"
    "                     device uchar *dst [[buffer(1)]],\n"
    "                     const device uchar *lut [[buffer(2)]],\n"
    "                     constant HistP &P [[buffer(3)]],\n"
    "                     uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint gy = P.row_start + gid.y;\n"
    "    if (gid.x >= P.width || gy >= P.row_end) return;\n"
    "    uint ch = P.channels;\n"
    "    ulong so = (ulong)gy * P.src_stride + (ulong)gid.x * ch;\n"
    "    ulong doff = (ulong)gy * P.dst_stride + (ulong)gid.x * ch;\n"
    "    if (ch == 4u) {\n"
    "        dst[doff + 0u] = lut[src[so + 0u]];\n"
    "        dst[doff + 1u] = lut[256u + src[so + 1u]];\n"
    "        dst[doff + 2u] = lut[512u + src[so + 2u]];\n"
    "        dst[doff + 3u] = src[so + 3u];\n"
    "    } else {\n"
    "        dst[doff] = lut[src[so]];\n"
    "    }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Pipelines (MTLMathModeSafe)
// ---------------------------------------------------------------------------

typedef struct img_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> sep_ring_u8_c4;
    id<MTLComputePipelineState> sep_ring_u8_sym2_c4;
    id<MTLComputePipelineState> sep_ring_f32_c4;
    id<MTLComputePipelineState> sep_ring_f16_c4;
    id<MTLComputePipelineState> sep_2p_h_c4;
    id<MTLComputePipelineState> sep_2p_v_c4;
    id<MTLComputePipelineState> sep_2p_h_gen;
    id<MTLComputePipelineState> sep_2p_v_gen;
    id<MTLComputePipelineState> bilat_u8_c4;
    id<MTLComputePipelineState> bilat_f32_c4;
    id<MTLComputePipelineState> bilat_gen;
    id<MTLComputePipelineState> res_build_lut16;
    id<MTLComputePipelineState> res_up_1p_c4;
    id<MTLComputePipelineState> res_2p_h_c4;
    id<MTLComputePipelineState> res_2p_v_c4;
    id<MTLComputePipelineState> res_2p_h_gen;
    id<MTLComputePipelineState> res_2p_v_gen;
    id<MTLComputePipelineState> sobel_c4;
    id<MTLComputePipelineState> sobel_gen;
    id<MTLComputePipelineState> hist_ch2_part_c4;
    id<MTLComputePipelineState> hist_row_part_gen;
    id<MTLComputePipelineState> hist_reduce;
    id<MTLComputePipelineState> eq_build_lut;
    id<MTLComputePipelineState> eq_apply;
    struct img_gpu_cache *next;
} img_gpu_cache;

static pthread_mutex_t g_img_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static img_gpu_cache *g_img_cache_head = NULL;

static id<MTLComputePipelineState>
make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, char *msg,
         size_t msg_sz)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal function %s",
                     name.UTF8String);
        }
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "Metal pipeline %s failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static void clear_gpu_cache_node(img_gpu_cache *node)
{
    node->dev = nil;
    node->lib = nil;
    node->sep_ring_u8_c4 = nil;
    node->sep_ring_u8_sym2_c4 = nil;
    node->sep_ring_f32_c4 = nil;
    node->sep_ring_f16_c4 = nil;
    node->sep_2p_h_c4 = nil;
    node->sep_2p_v_c4 = nil;
    node->sep_2p_h_gen = nil;
    node->sep_2p_v_gen = nil;
    node->bilat_u8_c4 = nil;
    node->bilat_f32_c4 = nil;
    node->bilat_gen = nil;
    node->res_build_lut16 = nil;
    node->res_up_1p_c4 = nil;
    node->res_2p_h_c4 = nil;
    node->res_2p_v_c4 = nil;
    node->res_2p_h_gen = nil;
    node->res_2p_v_gen = nil;
    node->sobel_c4 = nil;
    node->sobel_gen = nil;
    node->hist_ch2_part_c4 = nil;
    node->hist_row_part_gen = nil;
    node->hist_reduce = nil;
    node->eq_build_lut = nil;
    node->eq_apply = nil;
}

static img_gpu_cache *get_gpu_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_img_cache_lock);
    for (img_gpu_cache *c = g_img_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_img_cache_lock);
            return c;
        }
    }

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:img_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal image shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_img_cache_lock);
        return NULL;
    }

    img_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory for GPU image cache");
        pthread_mutex_unlock(&g_img_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;

    int ok = 1;
#define LOAD_PSO(field, fn_name)                                               \
    do {                                                                       \
        if (ok) {                                                              \
            node->field = make_pso(dev, lib, @(fn_name), msg, msg_sz);         \
            if (node->field == nil) {                                          \
                ok = 0;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

    LOAD_PSO(sep_ring_u8_c4, "sep_ring_u8_c4");
    LOAD_PSO(sep_ring_u8_sym2_c4, "sep_ring_u8_sym2_c4");
    LOAD_PSO(sep_ring_f32_c4, "sep_ring_f32_c4");
    LOAD_PSO(sep_ring_f16_c4, "sep_ring_f16_c4");
    LOAD_PSO(sep_2p_h_c4, "sep_2p_h_c4");
    LOAD_PSO(sep_2p_v_c4, "sep_2p_v_c4");
    LOAD_PSO(sep_2p_h_gen, "sep_2p_h_gen");
    LOAD_PSO(sep_2p_v_gen, "sep_2p_v_gen");
    LOAD_PSO(bilat_u8_c4, "bilat_u8_c4");
    LOAD_PSO(bilat_f32_c4, "bilat_f32_c4");
    LOAD_PSO(bilat_gen, "bilat_gen");
    LOAD_PSO(res_build_lut16, "res_build_lut16");
    LOAD_PSO(res_up_1p_c4, "res_up_1p_c4");
    LOAD_PSO(res_2p_h_c4, "res_2p_h_c4");
    LOAD_PSO(res_2p_v_c4, "res_2p_v_c4");
    LOAD_PSO(res_2p_h_gen, "res_2p_h_gen");
    LOAD_PSO(res_2p_v_gen, "res_2p_v_gen");
    LOAD_PSO(sobel_c4, "sobel_c4");
    LOAD_PSO(sobel_gen, "sobel_gen");
    LOAD_PSO(hist_ch2_part_c4, "hist_ch2_part_c4");
    LOAD_PSO(hist_row_part_gen, "hist_row_part_gen");
    LOAD_PSO(hist_reduce, "hist_reduce");
    LOAD_PSO(eq_build_lut, "eq_build_lut");
    LOAD_PSO(eq_apply, "eq_apply");
#undef LOAD_PSO

    if (!ok) {
        clear_gpu_cache_node(node);
        free(node);
        pthread_mutex_unlock(&g_img_cache_lock);
        return NULL;
    }

    node->next = g_img_cache_head;
    g_img_cache_head = node;
    pthread_mutex_unlock(&g_img_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler, Zero Races)
// ---------------------------------------------------------------------------

@interface BmImgScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> tmpBuf;
@property(nonatomic, strong) id<MTLBuffer> auxBuf;
@property(nonatomic, strong) id<MTLBuffer> lutBuf;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmImgScratch
@end

@interface BmImgScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmImgScratch *> *_slots;
}
- (instancetype)init;
- (BmImgScratch *)borrowForDevice:(id<MTLDevice>)dev
                         tmpBytes:(size_t)tmpBytes
                         auxBytes:(size_t)auxBytes
                         lutBytes:(size_t)lutBytes;
- (void)recycle:(BmImgScratch *)sc;
@end

@implementation BmImgScratchPool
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

- (BmImgScratch *)borrowForDevice:(id<MTLDevice>)dev
                         tmpBytes:(size_t)tmpBytes
                         auxBytes:(size_t)auxBytes
                         lutBytes:(size_t)lutBytes
{
    BmImgScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmImgScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmImgScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }

    if (tmpBytes > 0u && (sc.tmpBuf == nil || sc.tmpBuf.length < tmpBytes)) {
        sc.tmpBuf = [dev newBufferWithLength:tmpBytes
                                     options:MTLResourceStorageModePrivate];
        if (sc.tmpBuf == nil) {
            return nil;
        }
    }
    if (auxBytes > 0u && (sc.auxBuf == nil || sc.auxBuf.length < auxBytes)) {
        sc.auxBuf = [dev newBufferWithLength:auxBytes
                                     options:MTLResourceStorageModePrivate];
        if (sc.auxBuf == nil) {
            return nil;
        }
    }
    if (lutBytes > 0u && (sc.lutBuf == nil || sc.lutBuf.length < lutBytes)) {
        sc.lutBuf = [dev newBufferWithLength:lutBytes
                                     options:MTLResourceStorageModePrivate];
        if (sc.lutBuf == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmImgScratch *)sc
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
// bm_gpu_img Handle & Adaptive Whole-Machine Split State
// ---------------------------------------------------------------------------

typedef struct img_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} img_hetero_track;

struct bm_gpu_img {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bm_img_mode mode;
    float pinned_split; // 0.0f = auto, (0, 1) = fixed

    img_gpu_cache *cache;
    BmImgScratch *exec_scratch;
    BmImgScratchPool *encode_pool;

    id<MTLBuffer> hetero_hist_gpu; // 1024 * uint32_t Shared
    id<MTLBuffer> hetero_lut_buf;  // 1024 * uint8_t Shared

    img_hetero_track track[6]; // 0=sep, 1=bilat, 2=resize, 3=sobel, 4=hist, 5=eq
    pthread_mutex_t lock;
};

static pthread_mutex_t g_img_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static img_gpu_cache *lazy_cache_build(bm_gpu_img *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    img_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_img_build_lock);
    if (c->cache == NULL) {
        img_gpu_cache *built = get_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    img_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_img_build_lock);
    return out;
}

static img_gpu_cache *lazy_cache_get(const bm_gpu_img *ctx_in)
{
    return lazy_cache_build((bm_gpu_img *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_img *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + IMG_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status ensure_exec_scratch_locked(bm_gpu_img *eng, size_t tmp_bytes,
                                            size_t aux_bytes, size_t lut_bytes)
{
    if (eng->exec_scratch == nil) {
        eng->exec_scratch = [[BmImgScratch alloc] init];
    }
    BmImgScratch *sc = eng->exec_scratch;
    if (tmp_bytes > 0u && (sc.tmpBuf == nil || sc.tmpBuf.length < tmp_bytes)) {
        sc.tmpBuf = [eng->dev newBufferWithLength:tmp_bytes
                                          options:MTLResourceStorageModePrivate];
        if (sc.tmpBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    if (aux_bytes > 0u && (sc.auxBuf == nil || sc.auxBuf.length < aux_bytes)) {
        sc.auxBuf = [eng->dev newBufferWithLength:aux_bytes
                                          options:MTLResourceStorageModePrivate];
        if (sc.auxBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    if (lut_bytes > 0u && (sc.lutBuf == nil || sc.lutBuf.length < lut_bytes)) {
        sc.lutBuf = [eng->dev newBufferWithLength:lut_bytes
                                          options:MTLResourceStorageModePrivate];
        if (sc.lutBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * IMG_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = IMG_HETERO_RATE_WEIGHT * cur +
                (1.0 - IMG_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > IMG_HETERO_OH_CAP_NS) {
        return;
    }
    const double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / IMG_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = IMG_HETERO_RATE_WEIGHT * cur +
                (1.0 - IMG_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double default_hetero_frac(int kind)
{
    // Measured M4 Pro ratios: GPU ~254 GB/s vs CPU ~55 GB/s on hist (0.84),
    // GPU ~1.5 ms vs CPU ~3.2 ms on 4K F32 gaussian (0.70).
    switch (kind) {
    case 0:
        return 0.70; // sep/gaussian
    case 1:
        return 0.85; // bilateral (GPU ALU dominates)
    case 2:
        return 0.72; // resize
    case 3:
        return 0.65; // sobel
    case 4:
        return 0.84; // histogram
    default:
        return 0.75; // equalize
    }
}

static uint32_t choose_split_row(const bm_gpu_img *eng, int kind, uint64_t key,
                                 uint32_t height, size_t row_bytes,
                                 uint32_t min_align_rows)
{
    double frac = (eng->pinned_split > 0.0f)
                      ? (double)eng->pinned_split
                      : ((eng->track[kind].key == key &&
                          eng->track[kind].gpu_frac > 0.0)
                             ? eng->track[kind].gpu_frac
                             : default_hetero_frac(kind));
    uint32_t gpu_h = (uint32_t)llround(frac * (double)height);
    // Align split row to 128-byte cacheline boundary on dst when possible.
    uint32_t step = min_align_rows > 0u ? min_align_rows : 1u;
    if (row_bytes > 0u) {
        size_t g = row_bytes;
        size_t b = 128u;
        while (b != 0u) {
            size_t t = g % b;
            g = b;
            b = t;
        }
        uint32_t cl_rows = (uint32_t)(128u / g);
        if (cl_rows > step && cl_rows < height / 2u) {
            step = cl_rows;
        }
    }
    if (step > 1u && height >= 2u * step) {
        gpu_h = ((gpu_h + step / 2u) / step) * step;
    }
    if (gpu_h < 1u) {
        gpu_h = 1u;
    }
    if (gpu_h >= height) {
        gpu_h = height - 1u;
    }
    return gpu_h;
}

static void record_hetero_timing(bm_gpu_img *eng, int kind, uint64_t key,
                                 uint32_t total_rows, uint32_t gpu_rows,
                                 uint32_t cpu_rows, int had_ts,
                                 id<MTLCommandBuffer> cb, uint64_t t_commit,
                                 uint64_t t_cpu0, uint64_t t_cpu1,
                                 uint64_t t_wake, double *gpu_ns_out)
{
    img_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_frac = default_hetero_frac(kind);
    }
    if (had_ts) {
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        if (ge > gs && gs > 0.0) {
            uint64_t gs_ns = host_sec_ns(gs);
            uint64_t ge_ns = host_sec_ns(ge);
            uint64_t g_dur = ge_ns > gs_ns ? (ge_ns - gs_ns) : 0ull;
            if (gpu_ns_out != NULL) {
                *gpu_ns_out = (double)g_dur;
            }
            if (tr->calls >= 1u && g_dur > 0ull) {
                update_rate(&tr->gpu_rate, (double)gpu_rows, g_dur);
                if (gs_ns > t_commit) {
                    update_latency(&tr->gpu_launch_ns, gs_ns - t_commit);
                }
                if (t_wake > ge_ns && t_wake > t_cpu1 + 5000ull) {
                    update_latency(&tr->gpu_wake_ns, t_wake - ge_ns);
                }
            }
        }
    } else if (tr->calls >= 1u && t_wake > t_cpu1 + 5000ull &&
               t_wake > t_commit) {
        uint64_t wall_g = t_wake - t_commit;
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        uint64_t est = (double)wall_g > oh ? (wall_g - (uint64_t)oh) : wall_g;
        if (est > 0ull) {
            update_rate(&tr->gpu_rate, (double)gpu_rows, est);
        }
    }
    if (tr->calls >= 1u && t_cpu1 > t_cpu0) {
        update_rate(&tr->cpu_rate, (double)cpu_rows, t_cpu1 - t_cpu0);
    }
    tr->calls++;
    if (eng->pinned_split == 0.0f && tr->calls >= 2u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0) {
        // Steady-state MTLSharedEvent launch+wake overhead is ~45 us (never
        // allow cold call-1 wakeup or waitUntilCompleted Mach IPC to collapse
        // GPU fraction on fast 4K/1080p kernels).
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        if (oh < 20000.0) {
            oh = 40000.0;
        }
        if (oh > 50000.0) {
            oh = 50000.0;
        }
        double t_cpu_all = (double)total_rows / tr->cpu_rate;
        double t_gpu_all = (double)total_rows / tr->gpu_rate;
        if (oh > 0.25 * t_cpu_all) {
            oh = 0.25 * t_cpu_all;
        }
        double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
        if (f < IMG_HETERO_MIN_FRAC) {
            f = IMG_HETERO_MIN_FRAC;
        }
        if (f > IMG_HETERO_MAX_FRAC) {
            f = IMG_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) >= IMG_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
}

// ---------------------------------------------------------------------------
// Internal GPU Encoding Primitives (support arbitrary row band [y0, y1))
// ---------------------------------------------------------------------------

static inline int is_aligned_c4(const bm_img_desc *src_desc, size_t soff,
                                const bm_img_desc *dst_desc, size_t doff)
{
    if (src_desc->channels != 4u) {
        return 0;
    }
    uint32_t sst = img_stride(src_desc);
    uint32_t dst = img_stride(dst_desc);
    if ((sst & 3u) != 0u || (dst & 3u) != 0u) {
        return 0;
    }
    size_t align_mask = (size_t)img_eb(src_desc->dtype) * 4u - 1u;
    return ((soff & align_mask) == 0u) && ((doff & align_mask) == 0u);
}

static int sep_can_ring_c4(const bm_img_desc *src_desc, size_t soff,
                           const bm_img_desc *dst_desc, size_t doff,
                           uint32_t radius)
{
    return radius <= 12u && is_aligned_c4(src_desc, soff, dst_desc, doff);
}

static void sep_scratch_need(const bm_img_desc *src_desc, size_t soff,
                             const bm_img_desc *dst_desc, size_t doff,
                             uint32_t radius, uint32_t row_start,
                             uint32_t row_end, size_t *tmp_out)
{
    if (sep_can_ring_c4(src_desc, soff, dst_desc, doff, radius)) {
        *tmp_out = 0u;
        return;
    }
    uint32_t y0 = row_start > radius ? (row_start - radius) : 0u;
    uint32_t y1 = row_end + radius;
    if (y1 > src_desc->height) {
        y1 = src_desc->height;
    }
    uint32_t th = y1 - y0;
    *tmp_out =
        (size_t)th * (size_t)src_desc->width * src_desc->channels * sizeof(float);
}

static bm_status encode_sep_range(const bm_gpu_img *eng, id<MTLCommandBuffer> cb,
                                  BmImgScratch *sc, const bm_img_desc *src_desc,
                                  id<MTLBuffer> sb, size_t soff,
                                  const bm_img_desc *dst_desc, id<MTLBuffer> db,
                                  size_t doff, uint32_t radius, const float *kx,
                                  const float *ky, bm_img_border border,
                                  uint32_t row_start, uint32_t row_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (row_start >= row_end) {
        return BM_OK;
    }
    const uint32_t sst = img_stride(src_desc);
    const uint32_t dst = img_stride(dst_desc);
    const uint32_t klen = 2u * radius + 1u;
    uint32_t sym_x = 1u, sym_y = 1u;
    int nonneg_unit = 1;
    double sum_x = 0.0, sum_y = 0.0;
    for (uint32_t i = 0u; i < klen; i++) {
        if (kx[i] < 0.0f || ky[i] < 0.0f) {
            nonneg_unit = 0;
        }
        sum_x += (double)kx[i];
        sum_y += (double)ky[i];
    }
    if (fabs(sum_x - 1.0) > 1e-4 || fabs(sum_y - 1.0) > 1e-4) {
        nonneg_unit = 0;
    }
    for (uint32_t d = 1u; d <= radius; d++) {
        if (kx[radius - d] != kx[radius + d]) {
            sym_x = 0u;
        }
        if (ky[radius - d] != ky[radius + d]) {
            sym_y = 0u;
        }
    }

    const int aligned_c4 = is_aligned_c4(src_desc, soff, dst_desc, doff);
    const int use_ring = sep_can_ring_c4(src_desc, soff, dst_desc, doff, radius);
    const int use_u8_sym2 =
        use_ring && (src_desc->dtype == BM_IMG_U8) && sym_x && sym_y &&
        nonneg_unit;
    const uint32_t nrows = row_end - row_start;

    uint32_t tmp_y0 = row_start > radius ? (row_start - radius) : 0u;
    uint32_t tmp_y1 = row_end + radius;
    if (tmp_y1 > src_desc->height) {
        tmp_y1 = src_desc->height;
    }
    uint32_t tmp_h = tmp_y1 - tmp_y0;

    uint32_t strip_h = 128u;
    uint32_t ty = 8u;
    if (use_u8_sym2) {
        strip_h = 256u;
        ty = 16u;
    } else if (src_desc->dtype == BM_IMG_U8 || radius > 6u) {
        strip_h = 64u;
        ty = 4u;
    }
    uint32_t ring_h = 2u * radius + ty;
    uint32_t dst_st_p = aligned_c4 ? (dst >> 2) : dst;
    uint32_t sym_x_param =
        (use_u8_sym2 && ((dst_st_p & 1u) == 0u) && ((doff & 7u) == 0u)) ? 2u
                                                                        : sym_x;

    gpu_sep_params p = {
        .width = src_desc->width,
        .height = src_desc->height,
        .src_stride = aligned_c4 ? (sst >> 2) : sst,
        .dst_stride = dst_st_p,
        .channels = src_desc->channels,
        .dtype = (uint32_t)src_desc->dtype,
        .border = (uint32_t)border,
        .radius = radius,
        .row_start = row_start,
        .row_end = row_end,
        .tmp_y0 = tmp_y0,
        .tmp_h = tmp_h,
        .strip_h = strip_h,
        .ring_h = ring_h,
        .sym_x = sym_x_param,
        .sym_y = sym_y,
    };
    memcpy(p.kx, kx, (size_t)klen * sizeof(float));
    memcpy(p.ky, ky, (size_t)klen * sizeof(float));

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const img_gpu_cache *c = lazy_cache_get(eng);

    if (use_u8_sym2) {
        [enc setComputePipelineState:c->sep_ring_u8_sym2_c4];
        [enc setBuffer:sb offset:soff atIndex:0];
        [enc setBuffer:db offset:doff atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc setThreadgroupMemoryLength:(size_t)ring_h * 32u * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((p.width + 31u) / 32u,
                                              (nrows + strip_h - 1u) / strip_h,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(16u, ty, 1u)];
    } else if (use_ring) {
        if (src_desc->dtype == BM_IMG_U8) {
            [enc setComputePipelineState:c->sep_ring_u8_c4];
            [enc setBuffer:sb offset:soff atIndex:0];
            [enc setBuffer:db offset:doff atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc setThreadgroupMemoryLength:(size_t)ring_h * 33u * 16u
                                    atIndex:0];
            [enc setThreadgroupMemoryLength:(size_t)4u * (32u + 2u * radius) * 8u
                                    atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((p.width + 31u) / 32u,
                                                  (nrows + strip_h - 1u) / strip_h,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
        } else {
            id<MTLComputePipelineState> pso =
                (src_desc->dtype == BM_IMG_F16) ? c->sep_ring_f16_c4
                                                : c->sep_ring_f32_c4;
            [enc setComputePipelineState:pso];
            [enc setBuffer:sb offset:soff atIndex:0];
            [enc setBuffer:db offset:doff atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc setThreadgroupMemoryLength:(size_t)ring_h * 33u * 16u
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((p.width + 31u) / 32u,
                                                  (nrows + strip_h - 1u) / strip_h,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(32u, ty, 1u)];
        }
    } else if (aligned_c4) {
        [enc setComputePipelineState:c->sep_2p_h_c4];
        [enc setBuffer:sb offset:soff atIndex:0];
        [enc setBuffer:sc.tmpBuf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                              (tmp_h + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->sep_2p_v_c4];
        [enc setBuffer:sc.tmpBuf offset:0 atIndex:0];
        [enc setBuffer:db offset:doff atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                              (nrows + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    } else {
        [enc setComputePipelineState:c->sep_2p_h_gen];
        [enc setBuffer:sb offset:soff atIndex:0];
        [enc setBuffer:sc.tmpBuf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                              (tmp_h + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->sep_2p_v_gen];
        [enc setBuffer:sc.tmpBuf offset:0 atIndex:0];
        [enc setBuffer:db offset:doff atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                              (nrows + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_bilat_range(const bm_gpu_img *eng,
                                    id<MTLCommandBuffer> cb,
                                    const bm_img_desc *src_desc,
                                    id<MTLBuffer> sb, size_t soff,
                                    const bm_img_desc *dst_desc,
                                    id<MTLBuffer> db, size_t doff,
                                    uint32_t radius, float sigma_space,
                                    float sigma_range, bm_img_border border,
                                    uint32_t row_start, uint32_t row_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (row_start >= row_end) {
        return BM_OK;
    }
    const uint32_t sst = img_stride(src_desc);
    const uint32_t dst = img_stride(dst_desc);
    const int aligned_c4 = is_aligned_c4(src_desc, soff, dst_desc, doff);
    const uint32_t nrows = row_end - row_start;
    const double nss = -1.0 / (2.0 * (double)sigma_space * (double)sigma_space);
    const double nsr = -1.0 / (2.0 * (double)sigma_range * (double)sigma_range);
    const double l2e = 1.44269504088896340736;

    gpu_bilat_params p = {
        .width = src_desc->width,
        .height = src_desc->height,
        .src_stride = aligned_c4 ? (sst >> 2) : sst,
        .dst_stride = aligned_c4 ? (dst >> 2) : dst,
        .channels = src_desc->channels,
        .dtype = (uint32_t)src_desc->dtype,
        .border = (uint32_t)border,
        .radius = radius,
        .row_start = row_start,
        .row_end = row_end,
        .neg_inv2ss = (float)nss,
        .neg_inv2sr = (float)nsr,
        .neg_inv2ss_l2e = (float)(nss * l2e),
        .neg_inv2sr_l2e = (float)(nsr * l2e),
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const img_gpu_cache *c = lazy_cache_get(eng);
    if (aligned_c4 && src_desc->dtype == BM_IMG_U8) {
        size_t tg_b = (size_t)(16u + 2u * radius) * (16u + 2u * radius) * 8u;
        [enc setComputePipelineState:c->bilat_u8_c4];
        [enc setBuffer:sb offset:soff atIndex:0];
        [enc setBuffer:db offset:doff atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc setThreadgroupMemoryLength:tg_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                              (nrows + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    } else if (aligned_c4 && src_desc->dtype == BM_IMG_F32) {
        uint32_t th = (radius <= 12u) ? 16u : 8u;
        size_t tg_b = (size_t)(16u + 2u * radius) * (th + 2u * radius) * 16u;
        [enc setComputePipelineState:c->bilat_f32_c4];
        [enc setBuffer:sb offset:soff atIndex:0];
        [enc setBuffer:db offset:doff atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc setThreadgroupMemoryLength:tg_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                              (nrows + th - 1u) / th, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, th, 1u)];
    } else {
        [enc setComputePipelineState:c->bilat_gen];
        [enc setBuffer:sb offset:soff atIndex:0];
        [enc setBuffer:db offset:doff atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                              (nrows + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static uint32_t res_max_taps_bound(uint32_t src_d, uint32_t dst_d,
                                   bm_img_interp interp)
{
    if (interp == BM_IMG_INTERP_BILINEAR) {
        return 2u;
    }
    double a = (interp == BM_IMG_INTERP_BICUBIC) ? 2.0 : 3.0;
    double ratio = (src_d > dst_d) ? ((double)src_d / (double)dst_d) : 1.0;
    return (uint32_t)ceil(2.0 * a * ratio) + 2u;
}

static void res_src_row_span(uint32_t src_h, uint32_t dst_h,
                             bm_img_interp interp, uint32_t row_start,
                             uint32_t row_end, uint32_t *y0_out,
                             uint32_t *th_out)
{
    double ratio = (double)src_h / (double)dst_h;
    double fscale =
        (interp == BM_IMG_INTERP_BILINEAR || ratio <= 1.0) ? 1.0 : ratio;
    double a = (interp == BM_IMG_INTERP_BILINEAR)  ? 1.0
               : (interp == BM_IMG_INTERP_BICUBIC) ? 2.0
                                                   : 3.0;
    double sup = a * fscale;
    double s0 = ((double)row_start + 0.5) * ratio - 0.5;
    double s1 = ((double)(row_end - 1u) + 0.5) * ratio - 0.5;
    int32_t lo = (int32_t)floor(s0 - sup) - 1;
    int32_t hi = (int32_t)ceil(s1 + sup) + 1;
    if (lo < 0) {
        lo = 0;
    }
    if (hi >= (int32_t)src_h) {
        hi = (int32_t)src_h - 1;
    }
    *y0_out = (uint32_t)lo;
    *th_out = (uint32_t)(hi - lo + 1);
}

static void res_scratch_need(const bm_img_desc *src_desc, size_t soff,
                             const bm_img_desc *dst_desc, size_t doff,
                             bm_img_interp interp, uint32_t row_start,
                             uint32_t row_end, size_t *tmp_out, size_t *aux_out)
{
    int aligned_c4 = is_aligned_c4(src_desc, soff, dst_desc, doff);
    uint32_t mtx = res_max_taps_bound(src_desc->width, dst_desc->width, interp);
    uint32_t mty =
        res_max_taps_bound(src_desc->height, dst_desc->height, interp);
    int can_lut16 = aligned_c4 && (mtx <= 16u) && (mty <= 16u);
    int use_1p_up =
        can_lut16 && (src_desc->height <= dst_desc->height) && (mty <= 8u);

    size_t lut_bytes =
        can_lut16
            ? (((size_t)dst_desc->width + (size_t)dst_desc->height + 4u) *
               sizeof(gpu_res_lut16))
            : 0u;
    *aux_out = lut_bytes;

    if (use_1p_up) {
        *tmp_out = 0u;
    } else {
        uint32_t y0 = 0u, th = 0u;
        res_src_row_span(src_desc->height, dst_desc->height, interp, row_start,
                         row_end, &y0, &th);
        *tmp_out = (size_t)th * (size_t)dst_desc->width * dst_desc->channels *
                   sizeof(float);
    }
}

static bm_status encode_resize_range(const bm_gpu_img *eng,
                                     id<MTLCommandBuffer> cb, BmImgScratch *sc,
                                     const bm_img_desc *src_desc,
                                     id<MTLBuffer> sb, size_t soff,
                                     const bm_img_desc *dst_desc,
                                     id<MTLBuffer> db, size_t doff,
                                     bm_img_interp interp, uint32_t row_start,
                                     uint32_t row_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (row_start >= row_end) {
        return BM_OK;
    }
    uint32_t sst = img_stride(src_desc);
    uint32_t dst = img_stride(dst_desc);
    int aligned_c4 = is_aligned_c4(src_desc, soff, dst_desc, doff);
    uint32_t mtx = res_max_taps_bound(src_desc->width, dst_desc->width, interp);
    uint32_t mty =
        res_max_taps_bound(src_desc->height, dst_desc->height, interp);
    int can_lut16 = aligned_c4 && (mtx <= 16u) && (mty <= 16u);
    int use_1p_up =
        can_lut16 && (src_desc->height <= dst_desc->height) && (mty <= 8u);
    uint32_t nrows = row_end - row_start;
    uint32_t tmp_y0 = 0u, tmp_h = 0u;
    res_src_row_span(src_desc->height, dst_desc->height, interp, row_start,
                     row_end, &tmp_y0, &tmp_h);

    gpu_res_params p = {
        .src_w = src_desc->width,
        .src_h = src_desc->height,
        .dst_w = dst_desc->width,
        .dst_h = dst_desc->height,
        .src_stride = can_lut16 ? (sst >> 2) : sst,
        .dst_stride = can_lut16 ? (dst >> 2) : dst,
        .channels = src_desc->channels,
        .dtype = (uint32_t)src_desc->dtype,
        .interp = (uint32_t)interp,
        .row_start = row_start,
        .row_end = row_end,
        .tmp_y0 = tmp_y0,
        .tmp_h = tmp_h,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const img_gpu_cache *c = lazy_cache_get(eng);
    if (can_lut16) {
        size_t ly_off =
            (((size_t)dst_desc->width * sizeof(gpu_res_lut16) + 15u) &
             ~(size_t)15u);
        gpu_res_lut_params lxp = {src_desc->width, dst_desc->width,
                                  (uint32_t)interp, 0u};
        gpu_res_lut_params lyp = {src_desc->height, dst_desc->height,
                                  (uint32_t)interp, 0u};
        [enc setComputePipelineState:c->res_build_lut16];
        [enc setBuffer:sc.auxBuf offset:0 atIndex:0];
        [enc setBytes:&lxp length:sizeof lxp atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((dst_desc->width + 255u) / 256u,
                                              1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc setBuffer:sc.auxBuf offset:ly_off atIndex:0];
        [enc setBytes:&lyp length:sizeof lyp atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((dst_desc->height + 255u) / 256u,
                                              1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (use_1p_up) {
            [enc setComputePipelineState:c->res_up_1p_c4];
            [enc setBuffer:sb offset:soff atIndex:0];
            [enc setBuffer:db offset:doff atIndex:1];
            [enc setBuffer:sc.auxBuf offset:0 atIndex:2];
            [enc setBuffer:sc.auxBuf offset:ly_off atIndex:3];
            [enc setBytes:&p length:sizeof p atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((dst_desc->width + 31u) / 32u,
                                                  (nrows + 15u) / 16u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
        } else {
            [enc setComputePipelineState:c->res_2p_h_c4];
            [enc setBuffer:sb offset:soff atIndex:0];
            [enc setBuffer:sc.tmpBuf offset:0 atIndex:1];
            [enc setBuffer:sc.auxBuf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((dst_desc->width + 15u) / 16u,
                                                  (tmp_h + 15u) / 16u, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

            [enc setComputePipelineState:c->res_2p_v_c4];
            [enc setBuffer:sc.tmpBuf offset:0 atIndex:0];
            [enc setBuffer:db offset:doff atIndex:1];
            [enc setBuffer:sc.auxBuf offset:ly_off atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((dst_desc->width + 15u) / 16u,
                                                  (nrows + 15u) / 16u, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }
    } else {
        [enc setComputePipelineState:c->res_2p_h_gen];
        [enc setBuffer:sb offset:soff atIndex:0];
        [enc setBuffer:sc.tmpBuf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((dst_desc->width + 15u) / 16u,
                                              (tmp_h + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->res_2p_v_gen];
        [enc setBuffer:sc.tmpBuf offset:0 atIndex:0];
        [enc setBuffer:db offset:doff atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((dst_desc->width + 15u) / 16u,
                                              (nrows + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sobel_range(const bm_gpu_img *eng,
                                    id<MTLCommandBuffer> cb,
                                    const bm_img_desc *src_desc,
                                    id<MTLBuffer> sb, size_t soff,
                                    const bm_img_desc *dst_desc,
                                    id<MTLBuffer> db, size_t doff,
                                    bm_img_border border, uint32_t row_start,
                                    uint32_t row_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (row_start >= row_end) {
        return BM_OK;
    }
    uint32_t sst = img_stride(src_desc);
    uint32_t dst = img_stride(dst_desc);
    int aligned_c4 = is_aligned_c4(src_desc, soff, dst_desc, doff);
    uint32_t nrows = row_end - row_start;
    gpu_sobel_params p = {
        .width = src_desc->width,
        .height = src_desc->height,
        .src_stride = aligned_c4 ? (sst >> 2) : sst,
        .dst_stride = aligned_c4 ? (dst >> 2) : dst,
        .channels = src_desc->channels,
        .dtype = (uint32_t)src_desc->dtype,
        .border = (uint32_t)border,
        .row_start = row_start,
        .row_end = row_end,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:aligned_c4 ? lazy_cache_get(eng)->sobel_c4
                                            : lazy_cache_get(eng)->sobel_gen];
    [enc setBuffer:sb offset:soff atIndex:0];
    [enc setBuffer:db offset:doff atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                          (nrows + 15u) / 16u, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static uint32_t hist_choose_ntg(uint32_t width, uint32_t nrows)
{
    uint64_t npix = (uint64_t)width * nrows;
    if (npix < 65536ull) {
        return 8u;
    }
    if (npix < 524288ull) {
        return 20u;
    }
    if (npix < 3000000ull) {
        return 60u;
    }
    return IMG_HIST_NTG;
}

static bm_status encode_hist_range(const bm_gpu_img *eng,
                                   id<MTLCommandBuffer> cb, BmImgScratch *sc,
                                   const bm_img_desc *src_desc,
                                   id<MTLBuffer> sb, size_t soff,
                                   id<MTLBuffer> hb, size_t hoff,
                                   uint32_t row_start, uint32_t row_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    uint32_t sst = img_stride(src_desc);
    uint32_t nrows = row_end - row_start;
    uint32_t ntg = hist_choose_ntg(src_desc->width, nrows);
    uint64_t band_bytes = (uint64_t)nrows * (uint64_t)sst;
    uint64_t start_bytes = (uint64_t)row_start * (uint64_t)sst;
    int fast_c4 = (src_desc->channels == 4u) &&
                  (sst == src_desc->width * 4u) && ((soff & 15u) == 0u) &&
                  ((start_bytes & 15ull) == 0ull) &&
                  ((band_bytes & 15ull) == 0ull) &&
                  ((band_bytes >> 4) <= UINT32_MAX);
    if (!fast_c4 && ntg > nrows) {
        ntg = nrows > 0u ? nrows : 1u;
    }

    gpu_hist_params p = {
        .width = src_desc->width,
        .height = src_desc->height,
        .src_stride = sst,
        .dst_stride = 0u,
        .channels = src_desc->channels,
        .row_start = row_start,
        .row_end = row_end,
        .npix4 = fast_c4 ? (uint32_t)(band_bytes >> 4) : 0u,
        .ntg = ntg,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const img_gpu_cache *c = lazy_cache_get(eng);
    [enc setComputePipelineState:fast_c4 ? c->hist_ch2_part_c4
                                         : c->hist_row_part_gen];
    [enc setBuffer:sb offset:soff atIndex:0];
    [enc setBuffer:sc.auxBuf offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(fast_c4 ? 128u : 64u, 1u, 1u)];

    uint32_t bins = src_desc->channels * 256u;
    [enc setComputePipelineState:c->hist_reduce];
    [enc setBuffer:sc.auxBuf offset:0 atIndex:0];
    [enc setBuffer:hb offset:hoff atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((bins + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_eq_apply_range(const bm_gpu_img *eng,
                                       id<MTLCommandBuffer> cb,
                                       const bm_img_desc *src_desc,
                                       id<MTLBuffer> sb, size_t soff,
                                       const bm_img_desc *dst_desc,
                                       id<MTLBuffer> db, size_t doff,
                                       id<MTLBuffer> lut_buf, size_t lut_off,
                                       uint32_t row_start, uint32_t row_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (row_start >= row_end) {
        return BM_OK;
    }
    uint32_t nrows = row_end - row_start;
    gpu_hist_params p = {
        .width = src_desc->width,
        .height = src_desc->height,
        .src_stride = img_stride(src_desc),
        .dst_stride = img_stride(dst_desc),
        .channels = src_desc->channels,
        .row_start = row_start,
        .row_end = row_end,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:lazy_cache_get(eng)->eq_apply];
    [enc setBuffer:sb offset:soff atIndex:0];
    [enc setBuffer:db offset:doff atIndex:1];
    [enc setBuffer:lut_buf offset:lut_off atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((p.width + 15u) / 16u,
                                          (nrows + 15u) / 16u, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_img_create(void *device, void *queue, bm_img_mode mode,
                            bm_gpu_img **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_img_create");
        return BM_ERR_ARG;
    }
    *out = NULL;

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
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
        }
        if (q == nil) {
            set_msg(message, message_size,
                    "failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size,
                    "Metal queue does not belong to device");
            return BM_ERR_ARG;
        }


        bm_gpu_img *eng = calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        eng->dev = dev;
        eng->queue = q;
        eng->event = [dev newSharedEvent];
        eng->mode = mode;
        eng->encode_pool = [[BmImgScratchPool alloc] init];
        eng->hetero_hist_gpu =
            [dev newBufferWithLength:4u * 256u * sizeof(uint32_t)
                             options:MTLResourceStorageModeShared];
        eng->hetero_lut_buf =
            [dev newBufferWithLength:4u * 256u
                             options:MTLResourceStorageModeShared];
        if (eng->event == nil || eng->encode_pool == nil ||
            eng->hetero_hist_gpu == nil || eng->hetero_lut_buf == nil) {
            bm_gpu_img_free(eng);
            set_msg(message, message_size, "Metal refused image engine state");
            return BM_ERR_METAL;
        }
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_IMG_CPU && mode != BM_IMG_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_img_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_img_free(bm_gpu_img *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->dev = nil;
        eng->queue = nil;
        eng->event = nil;
        eng->exec_scratch = nil;
        eng->encode_pool = nil;
        eng->hetero_hist_gpu = nil;
        eng->hetero_lut_buf = nil;
        free(eng);
    }
}

bm_status bm_gpu_img_set_split(bm_gpu_img *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->pinned_split = (gpu_frac == 1.0f) ? 0.999999f : gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared Buffer Validation Helpers
// ---------------------------------------------------------------------------

static bm_status validate_encode_pair(const bm_gpu_img *eng,
                                      void *command_buffer,
                                      const bm_img_desc *src_desc,
                                      void *src_buf, size_t src_off,
                                      const bm_img_desc *dst_desc,
                                      void *dst_buf, size_t dst_off,
                                      int same_dims)
{
    if (eng == NULL || command_buffer == NULL || src_buf == NULL ||
        dst_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_img_desc_check(src_desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_img_desc_check(dst_desc);
    if (st != BM_OK) {
        return st;
    }
    if (src_desc->dtype != dst_desc->dtype ||
        src_desc->channels != dst_desc->channels) {
        return BM_ERR_ARG;
    }
    if (same_dims && (src_desc->width != dst_desc->width ||
                      src_desc->height != dst_desc->height)) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
    id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
    if (cb.device != eng->dev || sb.device != eng->dev ||
        db.device != eng->dev) {
        return BM_ERR_ARG;
    }
    size_t sbytes = img_bytes(src_desc);
    size_t dbytes = img_bytes(dst_desc);
    if (!check_range(sb, src_off, sbytes, 4u) ||
        !check_range(db, dst_off, dbytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(sb, src_off, sbytes, db, dst_off, dbytes)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static bm_status validate_exec_pair(const bm_gpu_img *eng,
                                    const bm_img_desc *src_desc, void *src_buf,
                                    const bm_img_desc *dst_desc, void *dst_buf,
                                    int same_dims, int *any_priv_out)
{
    if (eng == NULL || src_buf == NULL || dst_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_img_desc_check(src_desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_img_desc_check(dst_desc);
    if (st != BM_OK) {
        return st;
    }
    if (src_desc->dtype != dst_desc->dtype ||
        src_desc->channels != dst_desc->channels) {
        return BM_ERR_ARG;
    }
    if (same_dims && (src_desc->width != dst_desc->width ||
                      src_desc->height != dst_desc->height)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
    id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
    if (sb.device != eng->dev || db.device != eng->dev) {
        return BM_ERR_ARG;
    }
    size_t sbytes = img_bytes(src_desc);
    size_t dbytes = img_bytes(dst_desc);
    if (!check_range(sb, 0u, sbytes, 1u) || !check_range(db, 0u, dbytes, 1u)) {
        return BM_ERR_ARG;
    }
    if (sb == db) {
        return BM_ERR_ARG;
    }
    int priv = is_private_buf(sb) || is_private_buf(db);
    if ((eng->mode == BM_IMG_CPU || eng->mode == BM_IMG_HETERO) && priv) {
        return BM_ERR_ARG;
    }
    *any_priv_out = priv;
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_img *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return wait_event_spin(eng, sig);
}

// ---------------------------------------------------------------------------
// Public Composable _encode APIs (Per-Slot MTLSharedEvent Scratch Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_img_sep_conv2d_encode(bm_gpu_img *eng, void *command_buffer,
                                       const bm_img_desc *src_desc,
                                       void *src_buf, size_t src_off,
                                       const bm_img_desc *dst_desc,
                                       void *dst_buf, size_t dst_off,
                                       uint32_t radius, const float *kx,
                                       const float *ky, bm_img_border border)
{
    @autoreleasepool {
        bm_status st =
            validate_encode_pair(eng, command_buffer, src_desc, src_buf,
                                 src_off, dst_desc, dst_buf, dst_off, 1);
        if (st != BM_OK) {
            return st;
        }
        if (radius == 0u || radius > BM_IMG_MAX_RADIUS || kx == NULL ||
            ky == NULL || !valid_border(border)) {
            return BM_ERR_ARG;
        }
        uint32_t klen = 2u * radius + 1u;
        for (uint32_t i = 0u; i < klen; i++) {
            if (!isfinite(kx[i]) || !isfinite(ky[i])) {
                return BM_ERR_ARG;
            }
        }

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;

        size_t tmp_need = 0u;
        sep_scratch_need(src_desc, src_off, dst_desc, dst_off, radius, 0u,
                         src_desc->height, &tmp_need);
        BmImgScratch *sc = nil;
        if (tmp_need > 0u) {
            sc = [eng->encode_pool borrowForDevice:eng->dev
                                          tmpBytes:tmp_need
                                          auxBytes:0u
                                          lutBytes:0u];
            if (sc == nil) {
                return BM_ERR_METAL;
            }
        }

        st = encode_sep_range(eng, cb, sc, src_desc, sb, src_off, dst_desc, db,
                              dst_off, radius, kx, ky, border, 0u,
                              src_desc->height);
        if (sc != nil) {
            if (st == BM_OK) {
                uint64_t next_sig = sc.doneSig + 1u;
                sc.doneSig = next_sig;
                [cb encodeSignalEvent:sc.doneEvent value:next_sig];
            }
            [eng->encode_pool recycle:sc];
        }
        return st;
    }
}

bm_status bm_gpu_img_gaussian_encode(bm_gpu_img *eng, void *command_buffer,
                                     const bm_img_desc *src_desc,
                                     void *src_buf, size_t src_off,
                                     const bm_img_desc *dst_desc,
                                     void *dst_buf, size_t dst_off,
                                     uint32_t radius, float sigma,
                                     bm_img_border border)
{
    if (radius == 0u || radius > BM_IMG_MAX_RADIUS || !isfinite(sigma) ||
        sigma <= 0.0f || !valid_border(border)) {
        return BM_ERR_ARG;
    }
    float k[2u * BM_IMG_MAX_RADIUS + 1u];
    bm_img_build_gaussian_kernel(radius, sigma, k);
    return bm_gpu_img_sep_conv2d_encode(eng, command_buffer, src_desc, src_buf,
                                        src_off, dst_desc, dst_buf, dst_off,
                                        radius, k, k, border);
}

bm_status bm_gpu_img_bilateral_encode(bm_gpu_img *eng, void *command_buffer,
                                      const bm_img_desc *src_desc,
                                      void *src_buf, size_t src_off,
                                      const bm_img_desc *dst_desc,
                                      void *dst_buf, size_t dst_off,
                                      uint32_t radius, float sigma_space,
                                      float sigma_range, bm_img_border border)
{
    @autoreleasepool {
        bm_status st =
            validate_encode_pair(eng, command_buffer, src_desc, src_buf,
                                 src_off, dst_desc, dst_buf, dst_off, 1);
        if (st != BM_OK) {
            return st;
        }
        if ((src_desc->dtype != BM_IMG_U8 && src_desc->dtype != BM_IMG_F32) ||
            radius == 0u || radius > BM_IMG_MAX_BILATERAL_RADIUS ||
            !isfinite(sigma_space) || sigma_space <= 0.0f ||
            !isfinite(sigma_range) || sigma_range <= 0.0f ||
            !valid_border(border)) {
            return BM_ERR_ARG;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        return encode_bilat_range(eng, cb, src_desc, sb, src_off, dst_desc, db,
                                  dst_off, radius, sigma_space, sigma_range,
                                  border, 0u, src_desc->height);
    }
}

bm_status bm_gpu_img_resize_encode(bm_gpu_img *eng, void *command_buffer,
                                   const bm_img_desc *src_desc, void *src_buf,
                                   size_t src_off, const bm_img_desc *dst_desc,
                                   void *dst_buf, size_t dst_off,
                                   bm_img_interp interp)
{
    @autoreleasepool {
        bm_status st =
            validate_encode_pair(eng, command_buffer, src_desc, src_buf,
                                 src_off, dst_desc, dst_buf, dst_off, 0);
        if (st != BM_OK) {
            return st;
        }
        if (!valid_interp(interp)) {
            return BM_ERR_ARG;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;

        size_t tmp_need = 0u, aux_need = 0u;
        res_scratch_need(src_desc, src_off, dst_desc, dst_off, interp, 0u,
                         dst_desc->height, &tmp_need, &aux_need);
        BmImgScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                    tmpBytes:tmp_need
                                                    auxBytes:aux_need
                                                    lutBytes:0u];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_resize_range(eng, cb, sc, src_desc, sb, src_off, dst_desc,
                                 db, dst_off, interp, 0u, dst_desc->height);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_img_sobel_encode(bm_gpu_img *eng, void *command_buffer,
                                  const bm_img_desc *src_desc, void *src_buf,
                                  size_t src_off, const bm_img_desc *dst_desc,
                                  void *dst_buf, size_t dst_off,
                                  bm_img_border border)
{
    @autoreleasepool {
        bm_status st =
            validate_encode_pair(eng, command_buffer, src_desc, src_buf,
                                 src_off, dst_desc, dst_buf, dst_off, 1);
        if (st != BM_OK) {
            return st;
        }
        if ((src_desc->dtype != BM_IMG_U8 && src_desc->dtype != BM_IMG_F32) ||
            !valid_border(border)) {
            return BM_ERR_ARG;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        return encode_sobel_range(eng, cb, src_desc, sb, src_off, dst_desc, db,
                                  dst_off, border, 0u, src_desc->height);
    }
}

bm_status bm_gpu_img_histogram_encode(bm_gpu_img *eng, void *command_buffer,
                                      const bm_img_desc *src_desc,
                                      void *src_buf, size_t src_off,
                                      void *hist_buf, size_t hist_off)
{
    @autoreleasepool {
        if (eng == NULL || command_buffer == NULL || src_buf == NULL ||
            hist_buf == NULL) {
            return BM_ERR_ARG;
        }
        bm_status st = bm_img_desc_check(src_desc);
        if (st != BM_OK) {
            return st;
        }
        if (src_desc->dtype != BM_IMG_U8) {
            return BM_ERR_ARG;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)hist_buf;
        if (cb.device != eng->dev || sb.device != eng->dev ||
            hb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        size_t sbytes = img_bytes(src_desc);
        size_t hbytes = (size_t)src_desc->channels * 256u * sizeof(uint32_t);
        if (!check_range(sb, src_off, sbytes, 4u) ||
            !check_range(hb, hist_off, hbytes, 4u) ||
            bufs_overlap(sb, src_off, sbytes, hb, hist_off, hbytes)) {
            return BM_ERR_ARG;
        }
        uint32_t ntg = hist_choose_ntg(src_desc->width, src_desc->height);
        size_t aux_need =
            (size_t)ntg * src_desc->channels * 256u * sizeof(uint32_t);
        BmImgScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                    tmpBytes:0u
                                                    auxBytes:aux_need
                                                    lutBytes:0u];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_hist_range(eng, cb, sc, src_desc, sb, src_off, hb, hist_off,
                               0u, src_desc->height);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_img_equalize_encode(bm_gpu_img *eng, void *command_buffer,
                                     const bm_img_desc *src_desc,
                                     void *src_buf, size_t src_off,
                                     const bm_img_desc *dst_desc,
                                     void *dst_buf, size_t dst_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    @autoreleasepool {
        bm_status st =
            validate_encode_pair(eng, command_buffer, src_desc, src_buf,
                                 src_off, dst_desc, dst_buf, dst_off, 1);
        if (st != BM_OK) {
            return st;
        }
        if (src_desc->dtype != BM_IMG_U8) {
            return BM_ERR_ARG;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;

        uint32_t ntg = hist_choose_ntg(src_desc->width, src_desc->height);
        size_t hbytes = (size_t)src_desc->channels * 256u * sizeof(uint32_t);
        size_t aux_need = (size_t)ntg * hbytes;
        BmImgScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                    tmpBytes:hbytes
                                                    auxBytes:aux_need
                                                    lutBytes:1024u];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        // Pass 1+2: exact histogram into sc.tmpBuf
        st = encode_hist_range(eng, cb, sc, src_desc, sb, src_off, sc.tmpBuf,
                               0u, 0u, src_desc->height);
        if (st == BM_OK) {
            // Pass 3: exact 64-bit integer CDF LUT into sc.lutBuf
            gpu_hist_params p = {
                .width = src_desc->width,
                .height = src_desc->height,
                .src_stride = img_stride(src_desc),
                .dst_stride = img_stride(dst_desc),
                .channels = src_desc->channels,
                .row_start = 0u,
                .row_end = src_desc->height,
            };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                st = BM_ERR_METAL;
            } else {
                [enc setComputePipelineState:lazy_cache_get(eng)->eq_build_lut];
                [enc setBuffer:sc.tmpBuf offset:0 atIndex:0];
                [enc setBuffer:sc.lutBuf offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof p atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(src_desc->channels, 1u,
                                                      1u)];
                [enc endEncoding];
            }
        }
        if (st == BM_OK) {
            // Pass 4: LUT apply preserving alpha on RGBA8
            st = encode_eq_apply_range(eng, cb, src_desc, sb, src_off, dst_desc,
                                       db, dst_off, sc.lutBuf, 0u, 0u,
                                       src_desc->height);
        }
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Blocking + Whole-Machine BM_IMG_HETERO Execution APIs
// ---------------------------------------------------------------------------

static bm_img_mode resolve_mode(bm_img_mode mode, int any_priv, uint32_t height,
                                size_t total_bytes, size_t hetero_min_bytes)
{
    if (mode != BM_IMG_AUTO) {
        if (mode == BM_IMG_HETERO && height < 2u) {
            return BM_IMG_GPU;
        }
        return mode;
    }
    if (any_priv) {
        return BM_IMG_GPU;
    }
    if (total_bytes < 65536u) {
        return BM_IMG_CPU;
    }
    if (height >= 16u && total_bytes >= hetero_min_bytes) {
        return BM_IMG_HETERO;
    }
    return BM_IMG_GPU;
}

bm_status bm_gpu_img_sep_conv2d(bm_gpu_img *eng, const bm_img_desc *src_desc,
                                void *src_buf, const bm_img_desc *dst_desc,
                                void *dst_buf, uint32_t radius,
                                const float *kx, const float *ky,
                                bm_img_border border, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_exec_pair(eng, src_desc, src_buf, dst_desc,
                                          dst_buf, 1, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (radius == 0u || radius > BM_IMG_MAX_RADIUS || kx == NULL ||
            ky == NULL || !valid_border(border)) {
            return BM_ERR_ARG;
        }
        uint32_t klen = 2u * radius + 1u;
        for (uint32_t i = 0u; i < klen; i++) {
            if (!isfinite(kx[i]) || !isfinite(ky[i])) {
                return BM_ERR_ARG;
            }
        }

        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        bm_img_mode eff = resolve_mode(eng->mode, any_priv, src_desc->height,
                                       img_bytes(src_desc), 16u * 1024u * 1024u);
        if (eff == BM_IMG_CPU) {
            return bm_cpu_img_sep_conv2d_rows(src_desc, sb.contents, dst_desc,
                                              db.contents, radius, kx, ky,
                                              border, 0u, 0u, src_desc->height);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_IMG_GPU) {
            size_t tmp_need = 0u;
            sep_scratch_need(src_desc, 0u, dst_desc, 0u, radius, 0u,
                             src_desc->height, &tmp_need);
            st = ensure_exec_scratch_locked(eng, tmp_need, 0u, 0u);
            if (st == BM_OK) {
                id<MTLCommandBuffer> cb =
                    [eng->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    st = encode_sep_range(eng, cb, eng->exec_scratch, src_desc,
                                          sb, 0u, dst_desc, db, 0u, radius, kx,
                                          ky, border, 0u, src_desc->height);
                    if (st == BM_OK) {
                        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
                    }
                }
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Whole-machine BM_IMG_HETERO: zero-copy disjoint row bands!
        uint64_t key = ((uint64_t)src_desc->width << 32) ^
                       ((uint64_t)src_desc->height << 16) ^
                       ((uint64_t)radius << 4) ^ (uint64_t)src_desc->dtype;
        size_t dst_row_bytes =
            (size_t)img_stride(dst_desc) * img_eb(dst_desc->dtype);
        uint32_t gpu_h = choose_split_row(eng, 0, key, src_desc->height,
                                          dst_row_bytes, 1u);
        uint32_t cpu_h = src_desc->height - gpu_h;

        size_t tmp_need = 0u;
        sep_scratch_need(src_desc, 0u, dst_desc, 0u, radius, 0u, gpu_h,
                         &tmp_need);
        st = ensure_exec_scratch_locked(eng, tmp_need, 0u, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_sep_range(eng, cb, eng->exec_scratch, src_desc, sb, 0u,
                              dst_desc, db, 0u, radius, kx, ky, border, 0u,
                              gpu_h);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const uint32_t calls =
            (eng->track[0].key == key) ? eng->track[0].calls : 0u;
        const int need_ts =
            (gpu_ns_out != NULL) || (calls == 2u) || (calls == 4u) ||
            (calls == 8u) || (calls == 16u) ||
            (calls >= 32u && (calls & 63u) == 0u);
        uint64_t sig = 0ull;
        const uint64_t t_commit = bm_cpu_now_ns();
        if (!need_ts) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_img_sep_conv2d_rows(
            src_desc, sb.contents, dst_desc, db.contents, radius, kx, ky,
            border, 0u, gpu_h, src_desc->height);
        const uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        if (need_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
        }
        const uint64_t t_wake = bm_cpu_now_ns();

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            record_hetero_timing(eng, 0, key, src_desc->height, gpu_h, cpu_h,
                                 need_ts, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_img_gaussian(bm_gpu_img *eng, const bm_img_desc *src_desc,
                              void *src_buf, const bm_img_desc *dst_desc,
                              void *dst_buf, uint32_t radius, float sigma,
                              bm_img_border border, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (radius == 0u || radius > BM_IMG_MAX_RADIUS || !isfinite(sigma) ||
        sigma <= 0.0f || !valid_border(border)) {
        return BM_ERR_ARG;
    }
    float k[2u * BM_IMG_MAX_RADIUS + 1u];
    bm_img_build_gaussian_kernel(radius, sigma, k);
    return bm_gpu_img_sep_conv2d(eng, src_desc, src_buf, dst_desc, dst_buf,
                                 radius, k, k, border, gpu_ns_out);
}

bm_status bm_gpu_img_bilateral(bm_gpu_img *eng, const bm_img_desc *src_desc,
                               void *src_buf, const bm_img_desc *dst_desc,
                               void *dst_buf, uint32_t radius,
                               float sigma_space, float sigma_range,
                               bm_img_border border, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_exec_pair(eng, src_desc, src_buf, dst_desc,
                                          dst_buf, 1, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((src_desc->dtype != BM_IMG_U8 && src_desc->dtype != BM_IMG_F32) ||
            radius == 0u || radius > BM_IMG_MAX_BILATERAL_RADIUS ||
            !isfinite(sigma_space) || sigma_space <= 0.0f ||
            !isfinite(sigma_range) || sigma_range <= 0.0f ||
            !valid_border(border)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        bm_img_mode eff = resolve_mode(eng->mode, any_priv, src_desc->height,
                                       img_bytes(src_desc), 16u * 1024u * 1024u);
        if (eff == BM_IMG_CPU) {
            return bm_cpu_img_bilateral_rows(
                src_desc, sb.contents, dst_desc, db.contents, radius,
                sigma_space, sigma_range, border, 0u, 0u, src_desc->height);
        }
        pthread_mutex_lock(&eng->lock);
        if (eff == BM_IMG_GPU) {
            id<MTLCommandBuffer> cb =
                [eng->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = encode_bilat_range(eng, cb, src_desc, sb, 0u, dst_desc, db,
                                        0u, radius, sigma_space, sigma_range,
                                        border, 0u, src_desc->height);
                if (st == BM_OK) {
                    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
                }
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = ((uint64_t)src_desc->width << 32) ^
                       ((uint64_t)src_desc->height << 16) ^
                       ((uint64_t)radius << 4) ^ (uint64_t)src_desc->dtype;
        size_t dst_row_bytes =
            (size_t)img_stride(dst_desc) * img_eb(dst_desc->dtype);
        uint32_t gpu_h = choose_split_row(eng, 1, key, src_desc->height,
                                          dst_row_bytes, 1u);
        uint32_t cpu_h = src_desc->height - gpu_h;

        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_bilat_range(eng, cb, src_desc, sb, 0u, dst_desc, db, 0u,
                                radius, sigma_space, sigma_range, border, 0u,
                                gpu_h);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        const uint32_t calls =
            (eng->track[1].key == key) ? eng->track[1].calls : 0u;
        const int need_ts =
            (gpu_ns_out != NULL) || (calls == 2u) || (calls == 4u) ||
            (calls == 8u) || (calls == 16u) ||
            (calls >= 32u && (calls & 63u) == 0u);
        uint64_t sig = 0ull;
        const uint64_t t_commit = bm_cpu_now_ns();
        if (!need_ts) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_img_bilateral_rows(
            src_desc, sb.contents, dst_desc, db.contents, radius, sigma_space,
            sigma_range, border, 0u, gpu_h, src_desc->height);
        const uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        if (need_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
        }
        const uint64_t t_wake = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            record_hetero_timing(eng, 1, key, src_desc->height, gpu_h, cpu_h,
                                 need_ts, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_img_resize(bm_gpu_img *eng, const bm_img_desc *src_desc,
                            void *src_buf, const bm_img_desc *dst_desc,
                            void *dst_buf, bm_img_interp interp,
                            double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_exec_pair(eng, src_desc, src_buf, dst_desc,
                                          dst_buf, 0, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (!valid_interp(interp)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        size_t max_b = img_bytes(src_desc);
        if (img_bytes(dst_desc) > max_b) {
            max_b = img_bytes(dst_desc);
        }
        bm_img_mode eff = resolve_mode(eng->mode, any_priv, dst_desc->height,
                                       max_b, 32u * 1024u * 1024u);
        if (eff == BM_IMG_CPU) {
            return bm_cpu_img_resize_rows(src_desc, sb.contents, dst_desc,
                                          db.contents, interp, 0u, 0u,
                                          dst_desc->height);
        }
        pthread_mutex_lock(&eng->lock);
        if (eff == BM_IMG_GPU) {
            size_t tmp_need = 0u, aux_need = 0u;
            res_scratch_need(src_desc, 0u, dst_desc, 0u, interp, 0u,
                             dst_desc->height, &tmp_need, &aux_need);
            st = ensure_exec_scratch_locked(eng, tmp_need, aux_need, 0u);
            if (st == BM_OK) {
                id<MTLCommandBuffer> cb =
                    [eng->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    st = encode_resize_range(eng, cb, eng->exec_scratch,
                                             src_desc, sb, 0u, dst_desc, db, 0u,
                                             interp, 0u, dst_desc->height);
                    if (st == BM_OK) {
                        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
                    }
                }
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = ((uint64_t)src_desc->width << 40) ^
                       ((uint64_t)dst_desc->width << 20) ^
                       ((uint64_t)dst_desc->height << 4) ^ (uint64_t)interp;
        size_t dst_row_bytes =
            (size_t)img_stride(dst_desc) * img_eb(dst_desc->dtype);
        uint32_t gpu_h = choose_split_row(eng, 2, key, dst_desc->height,
                                          dst_row_bytes, 1u);
        uint32_t cpu_h = dst_desc->height - gpu_h;

        size_t tmp_need = 0u, aux_need = 0u;
        res_scratch_need(src_desc, 0u, dst_desc, 0u, interp, 0u, gpu_h,
                         &tmp_need, &aux_need);
        st = ensure_exec_scratch_locked(eng, tmp_need, aux_need, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_resize_range(eng, cb, eng->exec_scratch, src_desc, sb, 0u,
                                 dst_desc, db, 0u, interp, 0u, gpu_h);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        const uint32_t calls =
            (eng->track[2].key == key) ? eng->track[2].calls : 0u;
        const int need_ts =
            (gpu_ns_out != NULL) || (calls == 2u) || (calls == 4u) ||
            (calls == 8u) || (calls == 16u) ||
            (calls >= 32u && (calls & 63u) == 0u);
        uint64_t sig = 0ull;
        const uint64_t t_commit = bm_cpu_now_ns();
        if (!need_ts) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_img_resize_rows(
            src_desc, sb.contents, dst_desc, db.contents, interp, 0u, gpu_h,
            dst_desc->height);
        const uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        if (need_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
        }
        const uint64_t t_wake = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            record_hetero_timing(eng, 2, key, dst_desc->height, gpu_h, cpu_h,
                                 need_ts, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_img_sobel(bm_gpu_img *eng, const bm_img_desc *src_desc,
                           void *src_buf, const bm_img_desc *dst_desc,
                           void *dst_buf, bm_img_border border,
                           double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_exec_pair(eng, src_desc, src_buf, dst_desc,
                                          dst_buf, 1, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((src_desc->dtype != BM_IMG_U8 && src_desc->dtype != BM_IMG_F32) ||
            !valid_border(border)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        bm_img_mode eff = resolve_mode(eng->mode, any_priv, src_desc->height,
                                       img_bytes(src_desc), 16u * 1024u * 1024u);
        if (eff == BM_IMG_CPU) {
            return bm_cpu_img_sobel_rows(src_desc, sb.contents, dst_desc,
                                         db.contents, border, 0u, 0u,
                                         src_desc->height);
        }
        pthread_mutex_lock(&eng->lock);
        if (eff == BM_IMG_GPU) {
            id<MTLCommandBuffer> cb =
                [eng->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = encode_sobel_range(eng, cb, src_desc, sb, 0u, dst_desc, db,
                                        0u, border, 0u, src_desc->height);
                if (st == BM_OK) {
                    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
                }
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = ((uint64_t)src_desc->width << 32) ^
                       ((uint64_t)src_desc->height << 8) ^
                       (uint64_t)src_desc->dtype;
        size_t dst_row_bytes =
            (size_t)img_stride(dst_desc) * img_eb(dst_desc->dtype);
        uint32_t gpu_h = choose_split_row(eng, 3, key, src_desc->height,
                                          dst_row_bytes, 1u);
        uint32_t cpu_h = src_desc->height - gpu_h;

        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_sobel_range(eng, cb, src_desc, sb, 0u, dst_desc, db, 0u,
                                border, 0u, gpu_h);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        const uint32_t calls =
            (eng->track[3].key == key) ? eng->track[3].calls : 0u;
        const int need_ts =
            (gpu_ns_out != NULL) || (calls == 2u) || (calls == 4u) ||
            (calls == 8u) || (calls == 16u) ||
            (calls >= 32u && (calls & 63u) == 0u);
        uint64_t sig = 0ull;
        const uint64_t t_commit = bm_cpu_now_ns();
        if (!need_ts) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_img_sobel_rows(
            src_desc, sb.contents, dst_desc, db.contents, border, 0u, gpu_h,
            src_desc->height);
        const uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        if (need_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
        }
        const uint64_t t_wake = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            record_hetero_timing(eng, 3, key, src_desc->height, gpu_h, cpu_h,
                                 need_ts, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_img_histogram(bm_gpu_img *eng, const bm_img_desc *src_desc,
                               void *src_buf, void *hist_buf,
                               double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        if (eng == NULL || src_buf == NULL || hist_buf == NULL) {
            return BM_ERR_ARG;
        }
        bm_status st = bm_img_desc_check(src_desc);
        if (st != BM_OK) {
            return st;
        }
        if (src_desc->dtype != BM_IMG_U8) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)hist_buf;
        if (sb.device != eng->dev || hb.device != eng->dev || sb == hb) {
            return BM_ERR_ARG;
        }
        size_t sbytes = img_bytes(src_desc);
        size_t hbytes = (size_t)src_desc->channels * 256u * sizeof(uint32_t);
        if (!check_range(sb, 0u, sbytes, 1u) ||
            !check_range(hb, 0u, hbytes, 4u)) {
            return BM_ERR_ARG;
        }
        int any_priv = is_private_buf(sb) || is_private_buf(hb);
        if ((eng->mode == BM_IMG_CPU || eng->mode == BM_IMG_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_img_mode eff = resolve_mode(eng->mode, any_priv, src_desc->height,
                                       sbytes, 8u * 1024u * 1024u);
        if (eff == BM_IMG_CPU) {
            return bm_cpu_img_histogram_rows(
                src_desc, sb.contents, (uint32_t *)hb.contents, 0u, 0u,
                src_desc->height);
        }

        pthread_mutex_lock(&eng->lock);
        uint32_t ntg = hist_choose_ntg(src_desc->width, src_desc->height);
        st = ensure_exec_scratch_locked(eng, 0u, (size_t)ntg * hbytes, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        if (eff == BM_IMG_GPU) {
            id<MTLCommandBuffer> cb =
                [eng->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = encode_hist_range(eng, cb, eng->exec_scratch, src_desc, sb,
                                       0u, hb, 0u, 0u, src_desc->height);
                if (st == BM_OK) {
                    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
                }
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Whole-machine BM_IMG_HETERO histogram: GPU [0, gpu_h) + CPU [gpu_h, H)
        uint64_t key = ((uint64_t)src_desc->width << 32) ^
                       ((uint64_t)src_desc->height << 4) ^ src_desc->channels;
        uint32_t align_r = ((img_stride(src_desc) & 15u) == 0u) ? 1u : 4u;
        uint32_t gpu_h = choose_split_row(eng, 4, key, src_desc->height,
                                          img_stride(src_desc), align_r);
        uint32_t cpu_h = src_desc->height - gpu_h;

        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_hist_range(eng, cb, eng->exec_scratch, src_desc, sb, 0u,
                               eng->hetero_hist_gpu, 0u, 0u, gpu_h);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const uint32_t calls =
            (eng->track[4].key == key) ? eng->track[4].calls : 0u;
        const int need_ts =
            (gpu_ns_out != NULL) || (calls == 2u) || (calls == 4u) ||
            (calls == 8u) || (calls == 16u) ||
            (calls >= 32u && (calls & 63u) == 0u);
        uint64_t sig = 0ull;
        const uint64_t t_commit = bm_cpu_now_ns();
        if (!need_ts) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        [cb commit];

        uint32_t cpu_hist[4u * 256u];
        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_img_histogram_rows(
            src_desc, sb.contents, cpu_hist, 0u, gpu_h, src_desc->height);
        const uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        if (need_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
        }
        const uint64_t t_wake = bm_cpu_now_ns();

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            const uint32_t *gh = (const uint32_t *)eng->hetero_hist_gpu.contents;
            uint32_t *out_h = (uint32_t *)hb.contents;
            uint32_t bins = src_desc->channels * 256u;
            for (uint32_t i = 0u; i < bins; i++) {
                out_h[i] = gh[i] + cpu_hist[i];
            }
            record_hetero_timing(eng, 4, key, src_desc->height, gpu_h, cpu_h,
                                 need_ts, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_img_equalize(bm_gpu_img *eng, const bm_img_desc *src_desc,
                              void *src_buf, const bm_img_desc *dst_desc,
                              void *dst_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_exec_pair(eng, src_desc, src_buf, dst_desc,
                                          dst_buf, 1, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (src_desc->dtype != BM_IMG_U8) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst_buf;
        bm_img_mode eff = resolve_mode(eng->mode, any_priv, src_desc->height,
                                       img_bytes(src_desc), 16u * 1024u * 1024u);
        if (eff == BM_IMG_CPU) {
            uint32_t hist[4u * 256u];
            st = bm_cpu_img_histogram_rows(src_desc, sb.contents, hist, 0u, 0u,
                                           src_desc->height);
            if (st != BM_OK) {
                return st;
            }
            uint8_t lut[4][256];
            bm_img_build_equalize_lut(
                src_desc->channels,
                (uint64_t)src_desc->width * src_desc->height, hist, lut);
            return bm_cpu_img_equalize_lut_rows(src_desc, sb.contents, dst_desc,
                                                db.contents, lut, 0u, 0u,
                                                src_desc->height);
        }

        pthread_mutex_lock(&eng->lock);
        uint32_t ntg = hist_choose_ntg(src_desc->width, src_desc->height);
        size_t hbytes = (size_t)src_desc->channels * 256u * sizeof(uint32_t);
        st = ensure_exec_scratch_locked(eng, hbytes, (size_t)ntg * hbytes,
                                        1024u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        if (eff == BM_IMG_GPU) {
            id<MTLCommandBuffer> cb =
                [eng->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = encode_hist_range(eng, cb, eng->exec_scratch, src_desc, sb,
                                       0u, eng->exec_scratch.tmpBuf, 0u, 0u,
                                       src_desc->height);
                if (st == BM_OK) {
                    gpu_hist_params p = {
                        .width = src_desc->width,
                        .height = src_desc->height,
                        .src_stride = img_stride(src_desc),
                        .dst_stride = img_stride(dst_desc),
                        .channels = src_desc->channels,
                        .row_start = 0u,
                        .row_end = src_desc->height,
                    };
                    id<MTLComputeCommandEncoder> enc =
                        [cb computeCommandEncoder];
                    if (enc == nil) {
                        st = BM_ERR_METAL;
                    } else {
                        [enc setComputePipelineState:lazy_cache_get(eng)->eq_build_lut];
                        [enc setBuffer:eng->exec_scratch.tmpBuf
                                offset:0
                               atIndex:0];
                        [enc setBuffer:eng->exec_scratch.lutBuf
                                offset:0
                               atIndex:1];
                        [enc setBytes:&p length:sizeof p atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(
                                                      src_desc->channels, 1u,
                                                      1u)];
                        [enc endEncoding];
                    }
                }
                if (st == BM_OK) {
                    st = encode_eq_apply_range(
                        eng, cb, src_desc, sb, 0u, dst_desc, db, 0u,
                        eng->exec_scratch.lutBuf, 0u, 0u, src_desc->height);
                }
                if (st == BM_OK) {
                    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
                }
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Whole-machine BM_IMG_HETERO equalize: concurrent hist -> LUT -> concurrent apply!
        uint64_t key = ((uint64_t)src_desc->width << 32) ^
                       ((uint64_t)src_desc->height << 4) ^ src_desc->channels;
        uint32_t gpu_h = choose_split_row(eng, 5, key, src_desc->height,
                                          img_stride(dst_desc), 1u);

        // Stage 1: concurrent histogram
        id<MTLCommandBuffer> cb1 =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb1 == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_hist_range(eng, cb1, eng->exec_scratch, src_desc, sb, 0u,
                               eng->hetero_hist_gpu, 0u, 0u, gpu_h);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        uint64_t sig1 = 0ull;
        if (gpu_ns_out == NULL) {
            sig1 = ++eng->signal;
            [cb1 encodeSignalEvent:eng->event value:sig1];
        }
        [cb1 commit];

        uint32_t cpu_hist[4u * 256u];
        bm_status cpu_st = bm_cpu_img_histogram_rows(
            src_desc, sb.contents, cpu_hist, 0u, gpu_h, src_desc->height);
        bm_status gpu_st = BM_OK;
        double g1_ns = 0.0;
        if (gpu_ns_out != NULL) {
            [cb1 waitUntilCompleted];
            if (cb1.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                CFTimeInterval gs = cb1.GPUStartTime, ge = cb1.GPUEndTime;
                g1_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig1);
        }
        if (gpu_st != BM_OK || cpu_st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return gpu_st != BM_OK ? gpu_st : cpu_st;
        }

        uint32_t tot_hist[4u * 256u];
        const uint32_t *gh = (const uint32_t *)eng->hetero_hist_gpu.contents;
        uint32_t bins = src_desc->channels * 256u;
        for (uint32_t i = 0u; i < bins; i++) {
            tot_hist[i] = gh[i] + cpu_hist[i];
        }
        uint8_t lut[4][256];
        bm_img_build_equalize_lut(src_desc->channels,
                                  (uint64_t)src_desc->width * src_desc->height,
                                  tot_hist, lut);
        memcpy(eng->hetero_lut_buf.contents, lut, sizeof lut);

        // Stage 2: concurrent LUT apply
        id<MTLCommandBuffer> cb2 =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb2 == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_eq_apply_range(eng, cb2, src_desc, sb, 0u, dst_desc, db, 0u,
                                   eng->hetero_lut_buf, 0u, 0u, gpu_h);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        uint64_t sig2 = 0ull;
        if (gpu_ns_out == NULL) {
            sig2 = ++eng->signal;
            [cb2 encodeSignalEvent:eng->event value:sig2];
        }
        [cb2 commit];

        cpu_st = bm_cpu_img_equalize_lut_rows(src_desc, sb.contents, dst_desc,
                                              db.contents, lut, 0u, gpu_h,
                                              src_desc->height);
        double g2_ns = 0.0;
        if (gpu_ns_out != NULL) {
            [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                CFTimeInterval gs = cb2.GPUStartTime, ge = cb2.GPUEndTime;
                g2_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                *gpu_ns_out = g1_ns + g2_ns;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig2);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}
